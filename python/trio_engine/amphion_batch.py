"""Batch the 80 ms microphone side of AmphionLive before the first GPU operation."""

import copy
import os
import time
from collections import deque
from contextlib import contextmanager
from queue import Empty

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
        self.vad_batches = self.vad_rows = 0
        if self.encoder.cuda_graph:
            from amphionlive1.live_encoder import HALF_WINDOW, HOP

            self.encoder.run = MelBatch(self.encoder, HOP, HALF_WINDOW)

    def _admit(self, s):
        super()._admit(s)
        # BatchedServer always installs BatchedLongSessions, even without
        # ASR. Its continuation checks run after _drain has committed VAD.
        if s.mode == "qa" and s.idle is None and (self.long is None or self.long.transcriber is None):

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
                try:
                    speech_batch(group)
                    self.vad_batches += 1
                    self.vad_rows += len(group)
                except Exception as error:  # noqa: BLE001 - isolate the affected cohort
                    for session, _ in group:
                        self._fail(session, error)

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


class TalkerRounds:
    """Let one frame per live stream enter the upstream Dots batch.

    The worker drains until Empty, then publishes its audio. A second frame
    from the same stream otherwise forces an early GPU flush and all outputs
    wait for the entire backlog. Never advance past a pool control barrier.
    """

    def __init__(self, inbox):
        self.inbox = inbox
        self.pending = {}
        self.round = deque()
        self.barrier = None
        self.boundary = False

    def _add(self, msg):
        if msg[0] not in ("open", "msg", "close"):
            self.barrier = msg
            return
        sid = msg[1]
        lane = self.pending.setdefault(sid, deque())
        if msg[0] == "close":
            # The session no longer has a receiver. Still release any GPU row.
            lane.clear()
        lane.append(msg)

    def get(self, timeout=0):
        self.boundary = False
        if self.round:
            return self.round.popleft()
        if not self.pending and self.barrier is None:
            self._add(self.inbox.get(timeout=timeout))
        for _ in range(512):
            if self.barrier is not None:
                break
            try:
                self._add(self.inbox.get_nowait())
            except Empty:
                break
        if not self.pending:
            msg, self.barrier = self.barrier, None
            return msg
        for sid, lane in list(self.pending.items()):
            while lane:
                msg = lane.popleft()
                self.round.append(msg)
                if msg[0] == "msg" and msg[2][0] == "frame":
                    break
            if not lane:
                del self.pending[sid]
        self.boundary = True
        return self.round.popleft()

    def get_nowait(self):
        if self.round:
            return self.round.popleft()
        if self.boundary:
            self.boundary = False
            raise Empty
        return self.get()


def round_worker(original):
    def worker(
        cfg, checkpoint, voice_ref, eos_threshold, optimize, warmup_patches, inbox, outbox, cpu_threads, device, options
    ):
        if options.get("batched_dots"):
            inbox = TalkerRounds(inbox)
            # Only the thread worker has a pause event. Its low-priority
            # CUDA stream already yields to the Thinker.
            # A 200 ms CPU pause per cycle can starve all speakers.
            options = dict(options, max_pause=0.0)
        return original(
            cfg,
            checkpoint,
            voice_ref,
            eos_threshold,
            optimize,
            warmup_patches,
            inbox,
            outbox,
            cpu_threads,
            device,
            options,
        )

    return worker


class VocoderFront:
    """Run the Dots streaming LSTM once per batch, before its cached decoder."""

    def __init__(self, decoder):
        self.decoder = decoder
        self.BUCKETS = decoder.BUCKETS
        self.graphs = {}

    @staticmethod
    def _capture(inf, x, n):
        pcm = x.new_zeros((n, *x.shape[1:]))
        state = inf._init_lstm_stream_state(n)
        side = torch.cuda.Stream(x.device)
        side.wait_stream(torch.cuda.current_stream(x.device))
        with torch.cuda.stream(side):
            for _ in range(2):
                inf._decode_stream_latents(pcm, state)
        torch.cuda.current_stream(x.device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side, capture_error_mode="thread_local"):
            y, updated = inf._decode_stream_latents(pcm, state)
        return graph, pcm, state, y, updated

    @torch.no_grad()
    def run(self, items):
        decoded = []
        with torch.autocast(device_type="cuda", enabled=False):
            for start in range(0, len(items), self.BUCKETS[-1]):
                block = items[start : start + self.BUCKETS[-1]]
                streams, patches = zip(*block, strict=True)
                inf = streams[0].inf
                x = torch.cat(patches).transpose(1, 2)
                hidden = tuple(torch.cat(parts, dim=1) for parts in zip(*(s.lstm for s in streams), strict=True))
                if x.is_cuda:
                    n = next(n for n in self.BUCKETS if n >= len(block))
                    if n not in self.graphs:
                        self.graphs[n] = self._capture(inf, x, n)
                    graph, buf, state, y, updated = self.graphs[n]
                    buf[: len(block)].copy_(x)
                    for dst, src in zip(state, hidden, strict=True):
                        dst[:, : len(block)].copy_(src)
                    graph.replay()
                else:
                    y, updated = inf._decode_stream_latents(x, hidden)
                for i, sv in enumerate(streams):
                    # The next replay can overwrite both output and hidden state.
                    sv.lstm = tuple(h[:, i : i + 1].clone() for h in updated)
                    decoded.append((sv, y[i : i + 1].clone()))
        audio = self.decoder.run(decoded)
        # The pool immediately converts every patch to flat fp32 on CPU.
        # Share one synchronization across streams, retaining the patch shapes.
        if len(audio) > 1 and audio[0].is_cuda and all(x.shape == audio[0].shape for x in audio):
            return torch.stack(audio).float().cpu().unbind()
        return audio


def batched_vocoder(turn, step):
    from amphionlive1.stream_vocoder import BatchVocoder

    class Turn(turn):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # The upstream turn queues front(patch) for its paired stepper.
            # Pass the raw denormalized patch so the whole batch runs together.
            self.svoc.front = lambda patch: patch

        def _embed(self, ids):
            # In cached-prefix mode each text slot is one token. A view of
            # a frozen embedding avoids a synchronous token upload per reply.
            if len(ids) == 1 and (self.started or not self.prefix):
                table = self.dots.core.llm.get_input_embeddings()
                token = ids[0]
                if type(table) is torch.nn.Embedding and table.max_norm is None and 0 <= token < table.num_embeddings:
                    self.started = True
                    return table.weight[None, token : token + 1]
            return super()._embed(ids)

    class Step(step):
        def __init__(self, llm, vocoder_batch=None, **kwargs):
            super().__init__(llm, vocoder_batch=VocoderFront(vocoder_batch or BatchVocoder()), **kwargs)

    return Turn, Step


class PatchClock:
    """Align 160 ms Dots patches to every other 80 ms microphone frame.

    Only for the no-run-ahead worker. Defer a ready patch by at most
    one tick. Never defer an interruption or issue a future patch.
    """

    def plan_frame(self, f, lag=None):
        plan, events = super().plan_frame(f, lag)
        if plan is not None and not self.run_ahead_frames and f % 2:
            return None, events
        return plan, events


@contextmanager
def talker_kernels():
    """Install the paired Turn and Step in the interpreter that runs Dots."""
    from amphionlive1 import batched_dit, batched_dots, talker

    from .amphion_dit import packed_dit

    worker, body = talker.TalkerWorker, talker._pool_body
    dit = batched_dit.BatchedDiT
    dots = batched_dots.BatchedTurn, batched_dots.BatchedDotsStep
    try:
        if os.environ.get("TRIO_AMPHION_PATCH_CLOCK") == "1":

            class ClockedTalker(PatchClock, worker):
                pass

            talker.TalkerWorker = ClockedTalker
        if os.environ.get("TRIO_AMPHION_PACKED_DIT") == "1":
            batched_dit.BatchedDiT = packed_dit(dit)
        batched_dots.BatchedTurn, batched_dots.BatchedDotsStep = batched_vocoder(*dots)
        talker._pool_body = round_worker(body)
        yield
    finally:
        talker.TalkerWorker, talker._pool_body = worker, body
        batched_dit.BatchedDiT = dit
        batched_dots.BatchedTurn, batched_dots.BatchedDotsStep = dots


def spawned_talker(*args):
    # A spawn target must be importable by name. The child imports the
    # original upstream entry point, including its parent-death guard.
    from amphionlive1 import talker

    with talker_kernels():
        return talker._pool_main(*args)
