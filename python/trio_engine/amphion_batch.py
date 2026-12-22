"""Batch the 80 ms microphone side of AmphionLive before the first GPU operation."""

import copy
import time

import numpy as np
import torch


def speech_batch(records):
    """Silero 6.2.1 has a shared ONNX session and per-stream recurrent state.

    1280 samples complete either two or three 512-sample windows. Group by
    residual length. Pack the recurrent state on its batch dimension even
    when the previous tick had different rows. Commit only after inference.
    """
    streams = [s.speech for s, _ in records]
    signals = torch.stack([pcm.reshape(-1) for _, pcm in records])
    model = copy.copy(streams[0].model)
    model._state = torch.cat([st.model._state for st in streams], dim=1)
    model._context = torch.cat(
        [st.model._context if st.model._context.numel() else signals.new_zeros(1, 64) for st in streams]
    )
    model._last_sr = 16000
    model._last_batch_size = len(streams)
    samples = signals
    if streams[0].window.size:
        samples = torch.cat([torch.from_numpy(np.stack([st.window for st in streams])), signals], dim=1)
    whole = samples.size(1) // 512 * 512
    probs = torch.stack([model(x.contiguous(), 16000).flatten() for x in samples[:, :whole].split(512, dim=1)])
    maxima = probs.amax(0).tolist()
    levels = signals.square().mean(1).sqrt().tolist()
    for i, (s, _) in enumerate(records):
        st = streams[i]
        st.model._state = model._state[:, i : i + 1].clone()
        st.model._context = model._context[i : i + 1].clone()
        st.model._last_sr = 16000
        st.model._last_batch_size = 1
        st.window = samples[i, whole:].numpy().copy()
        s.block_rms.append(levels[i])
        s.spoken_turns.observe([(maxima[i], levels[i])], len(s.block_prob) + s.model.user_lag, s.reply is not None)
        s.block_prob.append(maxima[i])


class Ingress:
    """Group arrivals on the engine thread within one bounded wait per tick."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.wait_s, self.coalesce = self.coalesce, 0.0
        self.pending_audio = {}
        if self.encoder.cuda_graph:
            from amphionlive1.live_encoder import HALF_WINDOW, HOP

            self.encoder.run = MelBatch(self.encoder, HOP, HALF_WINDOW)

    def _admit(self, s):
        super()._admit(s)
        if s.idle is None and self.long is None:

            def observe(pcm):
                # Keep a second packet for the same stream strictly sequential.
                if s.sid in self.pending_audio:
                    self._flush_voice()
                self.pending_audio[s.sid] = (s, pcm)

            s.observe_voice = observe

    def _flush_voice(self):
        groups = {}
        for s, pcm in self.pending_audio.values():
            if s.closed:
                continue
            if pcm.numel() != 1280 or s.audio_tail.numel() or s.speech.tail.size:
                self._one_voice(s, pcm)
            else:
                groups.setdefault(s.speech.window.size, []).append((s, pcm))
        self.pending_audio.clear()
        for group in groups.values():
            if len(group) == 1:
                self._one_voice(*group[0])
            else:
                speech_batch(group)

    def _one_voice(self, s, pcm):
        try:
            s._observe_voice(pcm)
        except Exception as error:  # noqa: BLE001 - isolate a failed upstream session
            self._fail(s, error)

    def _drain(self, timeout):
        super()._drain(timeout)
        if not self.pending_audio:
            return
        # Do not hold late packets another full window. An overdue cohort
        # runs immediately, as does a complete one or a pending tool step.
        if self.wait_s and len(self.pending_audio) < len(self.rows):
            due = min(s.last_audio_at for s, _ in self.pending_audio.values()) + self.wait_s
            while (left := due - time.time()) > 0:
                if any(s.tool is not None or s.f < len(s.block_rms) for s in self.rows):
                    break
                if all(not s.ready or s.sid in self.pending_audio for s in self.rows):
                    break
                super()._drain(left)
        self._flush_voice()


class MelBatch:
    """Stage one contiguous PCM transfer per active NeMo chunk cohort.

    The upstream encoder already batches the Conformer. Fill its mel
    history before next_chunk so that the STFT is also one graph per
    batch. Keep the native path for startup, singleton and partial chunks.
    """

    def __init__(self, pool, hop, half_window):
        self.run = pool.run
        self.hop = hop
        self.width = (pool.chunk_mel + 3) * hop + half_window
        self.chunk = pool.chunk_mel
        self.buckets = pool.row_buckets
        self.graphs = {}
        self.pool = pool

    def capture(self, b):
        device = self.pool.device
        signal = torch.zeros(b, self.width, device=device)
        length = torch.full((b,), self.width, device=device)
        side = torch.cuda.Stream(device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):
            for _ in range(3):
                self.pool.pre(input_signal=signal, length=length)
        torch.cuda.current_stream(device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            feats, _ = self.pool.pre(input_signal=signal, length=length)
        self.graphs[b] = (graph, signal, length, feats)

    @torch.no_grad()
    def __call__(self, sessions):
        rows = []
        segments = []
        for s in sessions:
            if s.row is None or not s.chunk_ready or s.mel_used < 4:
                continue
            if s.mel_base + s.mel.size(1) != s.mel_used:
                continue
            start = (s.mel_used - 4) * self.hop - s.audio_base
            if start < 0 or start + self.width > s.audio.numel():
                continue
            rows.append((s, start + self.chunk * self.hop))
            segments.append(s.audio[start : start + self.width])
        if len(rows) > 1:
            b = next(b for b in self.buckets if b >= len(rows))
            with torch.autocast(device_type="cuda", enabled=False):
                if b not in self.graphs:
                    self.capture(b)
                graph, signal, _, feats = self.graphs[b]
                signal[: len(rows)].copy_(torch.stack(segments), non_blocking=True)
                graph.replay()
                for i, (s, drop) in enumerate(rows):
                    new = feats[i, :, 4 : 4 + self.chunk].float()
                    s.mel = torch.cat([s.mel.to(signal.device), new], dim=1)
                    s.audio = s.audio[drop:]
                    s.audio_base += drop
        return self.run(sessions)
