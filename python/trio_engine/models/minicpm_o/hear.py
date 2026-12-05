"""MiniCPM-o's ear: a second of the microphone as the ten vectors the backbone reads of it.

A window of ten positions of the microphone, a tenth of a second of PCM16 at 16 kHz each.  What it does to a
second is the vendor's `streaming_prefill`: log-mel frames, a hundred of them with two either side for the
convolutions; Whisper's encoder over the fifty positions they make, attending to every position of the call
before them (up to thirty seconds: then it begins again); a projection to the backbone's width; and a mean over
every five.  Three things of it are a call's own and are kept between its seconds:

  the samples it has heard and not yet read, a twentieth of a second: the vendor pads a call's first second on
  the left, and reads 5 ms behind the microphone ever after;
  the loudest it has heard, frame by frame: a frame is clipped that far below the loudest in the last thirty
  seconds (below a fixed floor in a call's first five), so the same sound is a different vector in a louder
  call;
  the encoder's keys and values, in the call's slot.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ...stepper import Binding, Manifest, Stepper
from .. import loader
from ..snac import adopt

RATE = 16000
#: Samples a position of the microphone is, and positions a second.
SLICE, SECOND = RATE // 10, 10
N_FFT, HOP = 400, 160
#: Frames of mel a second is, and those either side of it that the convolutions see and no position keeps.
FRAMES, AROUND = 100, 2
#: Zeros before a call's first sample, and the samples of its first second's read: the vendor's 1035 ms, cut to
#: whole frames.  What is left of the padded second, 80 samples, is read with the next.
BEFORE, FIRST = 560, 16480
#: A call's first five seconds are clipped at a fixed floor; after them, eight below the loudest in what is
#: kept of it, which is thirty seconds, let go ten at a time.
FLOOR, QUIET, RANGE = -10.0, 5 * RATE, 8.0
KEPT, LET_GO = 30 * RATE, 10 * RATE


class _Attention(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.q_proj, self.v_proj, self.out_proj = (
            nn.Linear(width, width),
            nn.Linear(width, width),
            nn.Linear(width, width),
        )
        self.k_proj = nn.Linear(width, width, bias=False)


class _Layer(nn.Module):
    def __init__(self, width: int, inner: int):
        super().__init__()
        self.self_attn = _Attention(width)
        self.self_attn_layer_norm, self.final_layer_norm = nn.LayerNorm(width), nn.LayerNorm(width)
        self.fc1, self.fc2 = nn.Linear(width, inner), nn.Linear(inner, width)

    def rest(self, x: torch.Tensor, attended: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn.out_proj(attended)
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))


class _Whisper(nn.Module):
    """Whisper's encoder, named as the checkpoint names it under `apm.`."""

    def __init__(self, c: dict):
        super().__init__()
        width = c["d_model"]
        self.heads, self.most = c["encoder_attention_heads"], c["max_source_positions"]
        self.conv1 = nn.Conv1d(c["num_mel_bins"], width, 3, padding=1)
        self.conv2 = nn.Conv1d(width, width, 3, stride=2, padding=1)
        self.embed_positions = nn.Embedding(self.most, width)
        self.layers = nn.ModuleList(_Layer(width, c["encoder_ffn_dim"]) for _ in range(c["encoder_layers"]))
        self.layer_norm = nn.LayerNorm(width)

    def positions(self, mel: torch.Tensor) -> torch.Tensor:
        """Frames [B, bins, T] to positions [B, (T + 1) // 2, width], before they are told where they are."""
        return F.gelu(self.conv2(F.gelu(self.conv1(mel)))).transpose(1, 2)

    def attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """q [B, T, width] over k, v [B, S, width], where `mask` [B, 1, T or 1, S] lets it."""
        split = lambda x: x.view(x.shape[0], x.shape[1], self.heads, -1).transpose(1, 2)  # noqa: E731
        out = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=mask)
        return out.transpose(1, 2).reshape(q.shape)


class _Projector(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.linear1, self.linear2 = nn.Linear(width, hidden), nn.Linear(hidden, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(F.relu(self.linear1(x)))


class _Call:
    """What a call's ear keeps between its seconds."""

    def __init__(self, slot: int):
        self.slot = slot
        self.seconds = 0  # read so far
        self.wave = np.zeros(BEFORE, dtype=np.float32)  # heard and not yet behind every frame to come
        self.start = 0  # the call's sample `wave` begins at, counted from the padding
        self.base = 0  # the frame what is kept of the call begins at
        self.peaks = np.zeros(0, dtype=np.float32)  # the loudest bin of every frame from `base` on
        self.edges: dict[
            int, np.ndarray
        ] = {}  # of a frame the kept may come to begin at: it and the next, as its first two
        self.past = 0  # positions of the encoder's the slot holds


class Hear(Stepper):
    def __init__(self, model: str, dtype: torch.dtype | None = None, name: str = "hear", slots: int = 64):
        """`slots`: calls it hears at once; each holds thirty seconds of the encoder's keys and values."""
        from transformers.audio_utils import mel_filter_bank

        self.path = loader.resolve(model)
        c = loader.config(self.path)
        self.audio, self.hidden, self.pool = c["audio_config"], c["hidden_size"], c["audio_pool_step"]
        self.dtype = dtype or torch.bfloat16
        bins = self.audio["num_mel_bins"]
        filters = mel_filter_bank(N_FFT // 2 + 1, bins, 0.0, RATE / 2, RATE, norm="slaney", mel_scale="slaney")
        self.filters = torch.from_numpy(filters).float().T.contiguous()  # [bins, N_FFT // 2 + 1]
        self.per_second = FRAMES // 2  # positions of the encoder's
        self.manifest = Manifest(
            name=name,
            stride=SECOND,
            max_num_batched_tokens=1 << 20,
            max_batch_size=slots,
            emit=self.hidden * torch.empty(0, dtype=self.dtype).element_size(),
            slots=slots,
        )
        self.calls: dict[int, _Call] = {}
        #: Calls whose ear begins as another call's is (`fork`), by session: that call.
        self.forks: dict[int, int] = {}

    def fork(self, session: int, source: int) -> None:
        """A call's ear begins as `source`'s is when it first hears, and goes on apart from it: a branch of a call
        hears what comes after as the call would have (the vendor's `capture_input_audio_state(clone=True)`).  An
        ear `source` no longer has begins afresh."""
        self.forks[session] = source

    def bind(self, b: Binding) -> None:
        self.device = b.device
        self.apm = _Whisper(self.audio).to(self.dtype)
        self.project = _Projector(self.audio["d_model"], self.hidden).to(self.dtype)
        wanted = {f"apm.{k}": v for k, v in self.apm.state_dict().items()}
        wanted |= {f"audio_projection_layer.{k}": v for k, v in self.project.state_dict().items()}
        missing = set(wanted)
        for name, tensor in loader.tensors(self.path, wanted):
            wanted[name].copy_(tensor)
            missing.discard(name)
        if missing:
            raise ValueError(f"the checkpoint has no {sorted(missing)[:3]}")
        self.runs = [adopt(self.apm, b.arena), adopt(self.project, b.arena)]
        slots, width = self.manifest.max_batch_size, self.audio["d_model"]
        item = torch.empty(0, dtype=self.dtype).element_size()
        shape = (slots, len(self.apm.layers), 2, self.apm.most, width)
        self.kept = b.arena.reserve(math.prod(shape) * item)
        #: Every slot's keys and values, by layer: [slots, layers, 2, positions, width].
        self.state = self.kept.tensor(shape, self.dtype)
        self.free = list(range(slots))[::-1]
        self.filters = self.filters.to(b.device)
        self.window = torch.hann_window(N_FFT, device=b.device)
        self.emit_class = b.emit_class
        self.pages = b.arena.pages(b.emit_class, (self.hidden,), self.dtype)

    def end(self, session: int) -> None:
        self.forks.pop(session, None)
        call = self.calls.pop(session, None)
        if call is not None:
            self.free.append(call.slot)

    def _begin(self, session: int) -> _Call:
        call = _Call(self.free.pop())
        source = self.calls.get(self.forks.pop(session, -1))
        if source is not None:
            slot, call.__dict__ = call.slot, copy.deepcopy(source.__dict__)
            call.slot = slot
            self.state[slot] = self.state[source.slot]
        return call

    def _mel(self, wave: torch.Tensor) -> torch.Tensor:
        """Log-mel frames [B, bins, T] of samples [B, n]: a frame every `HOP`, the first over the first `N_FFT`."""
        spectrum = torch.stft(wave, N_FFT, HOP, window=self.window, center=False, return_complex=True)
        return (self.filters @ spectrum.abs().square()).clamp_min(1e-10).log10()

    def _frames(self, calls: list[_Call], heard: list[np.ndarray]) -> torch.Tensor:
        """The frames of each call's next second [B, bins, T], clipped and scaled as the vendor's: T is the second's
        hundred and those around it.  The calls are all at their first second, or none is."""
        first = calls[0].seconds == 0
        waves = []
        for call, new in zip(calls, heard):
            call.wave = np.concatenate([call.wave, new])
            # What is read reaches `FIRST` samples into the padded call, and a second more for every second since;
            # what is heard past that waits.
            end = FIRST + call.seconds * RATE - call.start
            waves.append(call.wave[:end])
        wave = torch.from_numpy(np.stack(waves)).to(self.device)
        # The frames are centred, as a whole buffer's would be: before a call's first sample and after its last
        # read, what is there mirrored.
        logm = self._mel(F.pad(wave, (N_FFT // 2 if first else 0, N_FFT // 2), mode="reflect"))[:, :, :-1]
        peaks = logm.amax(dim=1).cpu().numpy()
        floors = []
        for call, read_now, peak in zip(calls, waves, peaks):
            # The last frame is the buffer's last, half of it mirrored: it counts for how loud the call is now,
            # and is not kept, nor a frame of this second.
            at = max(0, call.seconds * FRAMES - AROUND)  # the frame the first of these is
            call.peaks = np.concatenate([call.peaks[: at - call.base], peak[:-1]])
            read = FIRST + call.seconds * RATE
            if read - call.base * HOP >= KEPT:
                # Thirty seconds are kept: the oldest ten go, and what is kept begins at a frame that had sound
                # before it and now has its own mirrored.
                call.base += LET_GO // HOP
                call.peaks = call.peaks[LET_GO // HOP :]
                call.peaks[:2] = call.edges.pop(call.base)
            if call.seconds and call.seconds % (LET_GO // RATE) == 0:
                # The frame this second begins at is where the kept will begin, twenty seconds on.
                skip = (AROUND * HOP + N_FFT // 2) if not first else 0
                edge = torch.from_numpy(read_now[skip : skip + HOP + N_FFT // 2 + 1])[None]
                edge = self._mel(F.pad(edge.to(self.device), (N_FFT // 2, 0), mode="reflect"))
                call.edges[call.seconds * FRAMES] = edge.amax(dim=1)[0, :2].cpu().numpy()
            loud = read - call.base * HOP >= QUIET
            floors.append(max(call.peaks.max(), peak[-1]) - RANGE if loud else FLOOR)
            # What the next second's frames need of this one: from half a frame before its first.
            keep = (call.seconds + 1) * FRAMES * HOP - AROUND * HOP - N_FFT // 2 - call.start
            call.wave, call.start = call.wave[keep:], call.start + keep
        floors = torch.tensor(floors, device=self.device, dtype=logm.dtype)[:, None, None]
        return (torch.maximum(logm[:, :, :-1], floors) + 4.0) / 4.0

    def _encode(self, calls: list[_Call], mel: torch.Tensor) -> torch.Tensor:
        """A second's frames [B, bins, T] to the backbone's vectors of it [B, per second, hidden]."""
        apm, n = self.apm, self.per_second
        first = calls[0].seconds == 0
        x = apm.positions(mel.to(self.dtype))
        for call in calls:
            # The encoder has positions for thirty seconds; a second that would pass them begins it again.
            if call.past + x.shape[1] >= apm.most:
                call.past = 0
        # The positions of the frames around the second are the convolutions' only.
        x = x[:, (0 if first else 1) : -1]
        slots = torch.tensor([c.slot for c in calls], device=self.device)[:, None]
        past = torch.tensor([c.past for c in calls], device=self.device)[:, None]
        mine = past + torch.arange(n, device=self.device)
        x = x + apm.embed_positions.weight[mine]
        reach = int(past.max()) + n
        # A position attends to every one of its second and of the call before it.
        seen = (torch.arange(reach, device=self.device) < past + n)[:, None, None, :]
        for i, layer in enumerate(apm.layers):
            a = layer.self_attn_layer_norm(x)
            attention = layer.self_attn
            self.state[slots, i, 0, mine] = attention.k_proj(a)
            self.state[slots, i, 1, mine] = attention.v_proj(a)
            kept = self.state[slots[:, 0], i, :, :reach]
            x = layer.rest(x, apm.attend(attention.q_proj(a), kept[:, 0], kept[:, 1], seen))
        for call in calls:
            call.past += n
        y = self.project(apm.layer_norm(x))
        return y.view(len(calls), n // self.pool, self.pool, -1).mean(dim=2)

    @torch.inference_mode()
    def voice(self, wave: np.ndarray) -> torch.Tensor:
        """A reference voice, samples at 16 kHz in [-1, 1], as the backbone reads it in a prompt: ten vectors a
        second [n, hidden].  The vendor's `get_audio_embedding`: the clip whole, each second attending to itself
        and those before it."""
        if len(wave) > KEPT:
            raise ValueError(f"a reference voice of {len(wave) / RATE:.0f} s: thirty at most")
        apm = self.apm
        padded = torch.zeros(1, KEPT, device=self.device)
        padded[0, : len(wave)] = torch.from_numpy(np.asarray(wave, dtype=np.float32))
        logm = self._mel(F.pad(padded, (N_FFT // 2, N_FFT // 2), mode="reflect"))[:, :, :-1]
        mel = (torch.maximum(logm, logm.max() - RANGE) + 4.0) / 4.0
        x = apm.positions(mel[:, :, : math.ceil(len(wave) / HOP)].to(self.dtype))
        T = x.shape[1]
        x = x + apm.embed_positions.weight[:T]
        at = torch.arange(T, device=self.device)
        seen = (at[None, :] < (at[:, None] // self.per_second + 1) * self.per_second)[None, None]
        for layer in apm.layers:
            a = layer.self_attn_layer_norm(x)
            attention = layer.self_attn
            x = layer.rest(x, apm.attend(attention.q_proj(a), attention.k_proj(a), attention.v_proj(a), seen))
        y = self.project(apm.layer_norm(x))[0]
        n = (T - self.pool) // self.pool + 1
        return y[: n * self.pool].view(n, self.pool, -1).mean(dim=1)

    def _microphone(self, r) -> bytes:
        """The second of microphone a step is given, PCM16: its tenths, in order."""
        return b"".join(bytes(v) for pos, _, (_, v) in r.elements if pos >= r.to_pos - r.fresh)

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        outs: list = [[] for _ in steps]
        groups: dict[bool, list[tuple[int, _Call, np.ndarray]]] = {}
        for i, r in enumerate(steps):
            if r.fresh < SECOND:
                continue  # a microphone that closed inside a second: the backbone reads whole seconds
            pcm = self._microphone(r)
            call = self.calls.get(r.session)
            if call is None:
                call = self.calls[r.session] = self._begin(r.session)
            heard = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
            groups.setdefault(call.seconds == 0, []).append((i, call, heard))
        for rows in groups.values():
            calls = [call for _, call, _ in rows]
            vectors = self._encode(calls, self._frames(calls, [heard for _, _, heard in rows]))
            for call in calls:
                call.seconds += 1
            emit = [list(steps[i].emit[: vectors.shape[1]]) for i, _, _ in rows]
            idx = torch.tensor(emit, device=self.pages.device)
            self.pages[idx // self.pages.shape[1], idx % self.pages.shape[1]] = vectors.to(self.pages.device)
            for (i, _, _), mine in zip(rows, emit):
                outs[i] = [(("pages", self.emit_class, mine), len(mine))]
        return outs
