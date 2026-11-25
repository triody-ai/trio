"""MiniCPM-o's vocoder: frames of mel, fifty a second, as the waveform they are at 24 kHz.

HiFT, as the vendor's token2wav runs it (`HiFTGenerator`): a source and a filter.  The source is the pitch read
off the mel, a frame at a time, and nine harmonics of it as sines with a little noise, merged to one excitation
the length of the waveform.  The filter takes the mel up 120 times in three stages, the source's spectrum added
at each, to the magnitude and phase of a spectrum of nine bins, whose inverse transform is the waveform: 480
samples a frame.

A turn is spoken a chunk of mel at a time (the vocoder's half of the vendor's `Token2wav.stream`), and three
things of a chunk are kept for the next so that the seam between them is not heard (`Tail`): its last eight
frames of mel, which the next chunk's are run after; the source of those frames, which the next chunk's source
begins with in place of its own; and the waveform of them, held back, which the next chunk's is faded in over.
A turn's first chunk has as much silence put before it as it holds back, so every chunk but the last hands over
as many samples as it has frames of its own; the last holds nothing back.

The vendor draws three times a call, and one draw reaches the waveform: the sines' noise.  The harmonics'
initial phases are added to a sample no later step reads (the phase is integrated a frame at a time, from the
middle of each), and the third is a noise its caller throws away.

Chunks of any lengths are spoken as one batch, a row each, as long as the longest.  The convolutions read both
ways, and what a short row's read past its end has to be what they read past the end of the row alone:
nothing.  So a row is nothing past its own length before every convolution; the source's spectrum is taken
about each row's own end, mirrored there as it would be alone; and where frames are added back to a waveform,
a row's last samples are over the windows of its own frames only.  On a card `capture` makes the vocoder a
CUDA graph a batch size, with room for the longest chunk, and a batch that fits one is replayed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ...graph import Captured

RATE = 24000
#: Bins of a frame of mel, and the samples it is spoken in.
BINS, FRAME = 80, 480
#: Frames of a chunk a turn keeps for the next, and the samples they are.
KEPT = 8
TAIL = KEPT * FRAME
HARMONICS = 9
#: The pitch above which a frame is voiced, in Hz; how loud a sine is, and the noise on a voiced frame.
VOICED, SINE, NOISE = 10.0, 0.1, 0.003
N_FFT, HOP = 16, 4
WIDTH = 512
#: A stage of the filter: how many times it takes the mel up, and with what kernel.
UPS = ((8, 16), (5, 11), (3, 7))
#: What brings the source's spectrum to each stage's rate: kernel, stride, padding.
DOWNS = ((30, 15, 7), (6, 3, 1), (1, 1, 0))
DILATIONS = (1, 3, 5)


class Tail(NamedTuple):
    """What a turn keeps of a chunk for its next, a row a call."""

    mel: torch.Tensor  # [B, bins, KEPT]
    source: torch.Tensor  # [B, 1, TAIL]
    speech: torch.Tensor  # [B, TAIL], held back

    @classmethod
    def start(cls, rows: int, device: torch.device | str | None = None) -> Tail:
        """A turn's start: nothing is kept."""
        z = torch.zeros
        return cls(z(rows, BINS, 0, device=device), z(rows, 1, 0, device=device), z(rows, 0, device=device))


def _own(n: torch.Tensor, size: int, like: torch.Tensor) -> torch.Tensor:
    """Which of `size` places are each row's own, its first `n` [B]: [B, 1, size], one there and nothing past."""
    return (torch.arange(size, device=n.device) < n[:, None])[:, None].to(like.dtype)


class _Snake(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha[:, None]
        return x + (1.0 / (alpha + 1e-9)) * torch.sin(x * alpha).pow(2)


class _ResBlock(nn.Module):
    def __init__(self, channels: int, kernel: int):
        super().__init__()
        conv = lambda d: nn.Conv1d(channels, channels, kernel, dilation=d, padding=(kernel - 1) * d // 2)  # noqa: E731
        self.convs1 = nn.ModuleList(conv(d) for d in DILATIONS)
        self.convs2 = nn.ModuleList(conv(1) for _ in DILATIONS)
        self.activations1 = nn.ModuleList(_Snake(channels) for _ in DILATIONS)
        self.activations2 = nn.ModuleList(_Snake(channels) for _ in DILATIONS)

    def forward(self, x: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
        """x [B, channels, T], nothing past a row's own, and left so: the activation of nothing is nothing,
        and a convolution's is taken away again."""
        for a1, c1, a2, c2 in zip(self.activations1, self.convs1, self.activations2, self.convs2):
            x = x + c2(a2(c1(a1(x)) * own)) * own
        return x


class _Pitch(nn.Module):
    """The pitch of every frame, named as the checkpoint names it under `f0_predictor.`."""

    def __init__(self):
        super().__init__()
        layers: list[nn.Module] = []
        for i in range(5):
            layers += [nn.Conv1d(WIDTH if i else BINS, WIDTH, 3, padding=1), nn.ELU()]
        self.condnet = nn.Sequential(*layers)
        self.classifier = nn.Linear(WIDTH, 1)

    def forward(self, mel: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
        """Frames [B, bins, T] to Hz [B, T]: no pitch past a row's own frames."""
        x = mel
        for layer in self.condnet:
            x = layer(x * own) if isinstance(layer, nn.Conv1d) else layer(x)
        return self.classifier(x.transpose(1, 2)).squeeze(-1).abs() * own[:, 0]


class _Source(nn.Module):
    """The excitation of a pitch: the vendor's `SourceModuleHnNSF2`, named as the checkpoint names it under
    `m_source.`."""

    def __init__(self):
        super().__init__()
        self.l_linear = nn.Linear(HARMONICS, 1)

    def forward(self, f0: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Hz [B, T] and the sines' noise [B, T * FRAME, harmonics] to the source [B, 1, T * FRAME]."""
        harmonics = torch.arange(1, HARMONICS + 1, device=f0.device, dtype=f0.dtype)
        # A harmonic's phase is its turns a sample summed over the frames so far, and a line from the middle of
        # one frame to the middle of the next.  It is thousands of radians by a chunk's end, in floats: a pitch's
        # last bit is heard in it, and two machines (or a row alone and batched) agree on a waveform to 1e-4.
        # Past a row's frames there is no pitch and the phase stays where it was, which is what the line
        # after a chunk's last frame is when the row is alone.
        turns = (f0[:, :, None] * harmonics / RATE) % 1
        phase = (torch.cumsum(turns, dim=1) * 2 * math.pi).transpose(1, 2) * FRAME
        phase = F.interpolate(phase, scale_factor=float(FRAME), mode="linear").transpose(1, 2)
        voiced = (f0 > VOICED).to(f0.dtype).repeat_interleave(FRAME, dim=1)[:, :, None]
        # A frame with no pitch is noise alone, as loud as a sine would be.
        level = voiced * NOISE + (1 - voiced) * SINE / 3
        sines = torch.sin(phase) * SINE * voiced + level * noise
        return torch.tanh(self.l_linear(sines)).transpose(1, 2)


class HiFT(nn.Module):
    """The vocoder, named as `hift.pt` names it, its convolutions plain."""

    def __init__(self, generator: torch.Generator | None = None):
        """`generator`: what the sines' noise is drawn from when a caller gives none; torch's own if None."""
        super().__init__()
        self.generator = generator
        self.m_source = _Source()
        self.f0_predictor = _Pitch()
        self.conv_pre = nn.Conv1d(BINS, WIDTH, 7, padding=3)
        self.ups = nn.ModuleList(
            nn.ConvTranspose1d(WIDTH >> i, WIDTH >> (i + 1), kernel, rate, padding=(kernel - rate) // 2)
            for i, (rate, kernel) in enumerate(UPS)
        )
        self.source_downs = nn.ModuleList(
            nn.Conv1d(N_FFT + 2, WIDTH >> (i + 1), kernel, stride, padding=padding)
            for i, (kernel, stride, padding) in enumerate(DOWNS)
        )
        self.source_resblocks = nn.ModuleList(_ResBlock(WIDTH >> (i + 1), k) for i, k in enumerate((7, 7, 11)))
        self.resblocks = nn.ModuleList(_ResBlock(WIDTH >> (i + 1), k) for i in range(len(UPS)) for k in (3, 7, 11))
        self.conv_post = nn.Conv1d(WIDTH >> len(UPS), N_FFT + 2, 7, padding=3)
        self.register_buffer("window", torch.hann_window(N_FFT, dtype=torch.float64).float(), persistent=False)
        # In doubles, as the vendor's is: a seam is faded in them and handed over in the waveform's own.
        self.register_buffer("fade", torch.from_numpy(np.hamming(2 * TAIL)), persistent=False)
        #: The vocoder's graphs, by the batch each holds: rows, and frames a row (`capture`).
        self.captured: dict[tuple[int, int], Captured] = {}

    @classmethod
    def load(cls, path: str, generator: torch.Generator | None = None) -> HiFT:
        """The vocoder of a `hift.pt`.  A convolution is stored there as a direction and a length a channel
        (weight norm): its weight is their product."""
        stored = torch.load(path, map_location="cpu", weights_only=True)
        stored = {name.removeprefix("generator."): tensor for name, tensor in stored.items()}
        state = {}
        for name, tensor in stored.items():
            stem, _, part = name.partition(".parametrizations.weight.")
            if part == "original0":
                continue
            if part == "original1":
                length = stored[f"{stem}.parametrizations.weight.original0"]
                name, tensor = f"{stem}.weight", tensor * (length / tensor.norm(dim=(1, 2), keepdim=True))
            state[name] = tensor
        model = cls(generator)
        model.load_state_dict(state)
        return model.eval()

    def _filter(self, mel: torch.Tensor, source: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        """Frames [B, bins, T], a row's own its first `frames` [B], and their source [B, 1, T * FRAME] to the
        waveform [B, T * FRAME]."""
        half, samples = N_FFT // 2, frames * FRAME
        # The source's spectrum, a frame every `HOP` samples about each: torch's `stft`, written out, with
        # the source mirrored about each row's own end.
        at = torch.arange(-half, source.shape[2] + half, device=source.device)
        end = samples[:, None]
        mirrored = torch.where(at < 0, -at, torch.where(at < end, at, 2 * (end - 1) - at))
        around = source.squeeze(1).gather(1, mirrored.clamp(0, source.shape[2] - 1))
        spectrum = torch.fft.rfft(around.unfold(1, N_FFT, HOP) * self.window, dim=2).transpose(1, 2)
        whole = _own(samples // HOP + 1, spectrum.shape[2], mel)
        spectrum = torch.cat([spectrum.real, spectrum.imag], dim=1) * whole
        x, rate = self.conv_pre(mel * _own(frames, mel.shape[2], mel)), 1
        for i, up in enumerate(self.ups):
            x = up(F.leaky_relu(x * _own(frames * rate, x.shape[2], mel), 0.1))
            rate *= UPS[i][0]
            own = _own(frames * rate, x.shape[2], mel)
            if i == len(self.ups) - 1:
                x, own = F.pad(x * own, (1, 0), mode="reflect"), whole  # the source's spectrum has a frame more
            x = x * own + self.source_resblocks[i](self.source_downs[i](spectrum) * own, own)
            x = sum(block(x, own) for block in self.resblocks[3 * i : 3 * i + 3]) / 3
        x = self.conv_post(F.leaky_relu(x))
        bins = N_FFT // 2 + 1
        magnitude, phase = x[:, :bins].exp().clamp(max=100.0) * whole, x[:, bins:].sin()
        spectrum = torch.complex(magnitude * phase.cos(), magnitude * phase.sin())
        # And back: torch's `istft`, written out, since that one stops to look at its window.  Every frame's
        # samples under the window, added where they overlap, over the sum there of the windows of the row's
        # own frames.
        made = torch.fft.irfft(spectrum, n=N_FFT, dim=1) * self.window[:, None]
        size = N_FFT + HOP * (made.shape[2] - 1)
        add = lambda x: F.fold(x, (1, size), (1, N_FFT), stride=(1, HOP))[:, 0, 0]  # noqa: E731
        wave = add(made) / add((self.window**2)[None, :, None] * whole).clamp(min=1e-8)
        return wave[:, half : size - half].clamp(-0.99, 0.99)

    def _noise(self, rows: int, frames: int, like: torch.Tensor) -> torch.Tensor:
        """The sines' noise for as many frames, from `generator`."""
        at = self.generator.device if self.generator is not None else like.device
        shape = (rows, frames * FRAME, HARMONICS)
        return torch.randn(shape, generator=self.generator, device=at, dtype=like.dtype).to(like.device)

    def speak(
        self,
        mel: torch.Tensor,
        frames: torch.Tensor,
        before: torch.Tensor,
        kept: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Frames [B, bins, T], a row's own its first `frames` [B], to their waveform [B, T * FRAME] and its
        source [B, 1, T * FRAME]; past a row's own both are nothing.

        `before` [B, 1, S] is the source a row's first S samples were given when they were last spoken, which
        they are given again where `kept` [B] says the row has one.  `noise` is the sines'
        [B, T * FRAME, harmonics]; without it, it is drawn where the frames are from torch's own generator
        there, which a graph may draw from."""
        if noise is None:
            noise = torch.randn((mel.shape[0], mel.shape[2] * FRAME, HARMONICS), device=mel.device, dtype=mel.dtype)
        own = _own(frames, mel.shape[2], mel)
        source = self.m_source(self.f0_predictor(mel, own), noise) * _own(frames * FRAME, noise.shape[1], mel)
        first = source[:, :, : before.shape[2]]
        source[:, :, : before.shape[2]] = torch.where(kept[:, None, None], before, first)
        return self._filter(mel, source, frames), source

    @torch.inference_mode()
    def forward(
        self,
        mel: torch.Tensor,
        source_before: torch.Tensor,
        draws: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Frames [B, bins, T], every row as long, to their waveform [B, T * FRAME] and its source
        [B, 1, T * FRAME].

        `source_before` [B, 1, S] is the source the first S samples were given when they were last spoken, which
        they are given again; S is 0 where nothing was.  `draws` is what the vendor would have drawn for the
        call, in its order: the initial phases [B, harmonics], the sines' noise [B, T * FRAME, harmonics] and a
        noise [B, T * FRAME, 1].  Only the second is read, and only it is drawn when none are given."""
        rows, _, frames = mel.shape
        noise = self._noise(rows, frames, mel) if draws is None else draws[1]
        every = torch.ones(rows, dtype=torch.bool, device=mel.device)
        return self.speak(mel, every * frames, source_before, every, noise)

    @torch.inference_mode()
    def capture(self, rows: Sequence[int], frames: int, zeros=None) -> None:
        """Capture the vocoder for batches of up to each of `rows` chunks of at most `frames` frames; other
        batches are run as they come.  The graphs are over one set of tensors, as large as the largest of
        `rows`, from `zeros(shape, dtype)` when they are not torch's own to give; the noise of a replay is
        torch's own on the card, whatever `generator` is."""
        device, dtype = self.window.device, self.window.dtype
        zeros = zeros or (lambda shape, dtype: torch.zeros(shape, dtype=dtype, device=device))
        most, pool = max(rows), torch.cuda.graph_pool_handle()
        mel = zeros((most, BINS, frames), dtype)
        own = zeros((most,), torch.long).fill_(1)  # a row no chunk is put in is one frame
        before = zeros((most, 1, TAIL), dtype)
        kept = zeros((most,), torch.bool)
        self.captured = {}
        for n in sorted(rows, reverse=True):
            self.captured[n, frames] = Captured(self.speak, (mel[:n], own[:n], before[:n], kept[:n]), pool)
        self.captured = dict(sorted(self.captured.items()))

    @torch.inference_mode()
    def chunks(
        self,
        rows: Sequence[tuple[torch.Tensor, Tail, bool]],
        draws: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> list[tuple[torch.Tensor, Tail]]:
        """The next chunk of each of as many turns, whatever their lengths: a turn's frames [bins, F], what it
        kept of the chunk before (a `Tail` of one row; a turn's first has kept nothing), and whether the
        chunk is its last.  For each, the waveform handed over [n] and what is kept for the chunk after: n is
        F * FRAME, and `TAIL` more of a turn's last chunk.  `draws` as `forward`'s, for the batch."""
        device = self.window.device
        mels = [torch.cat([tail.mel[0], mel], dim=1) for mel, tail, _ in rows]
        frames = torch.tensor([m.shape[1] for m in mels], device=device)
        has = torch.tensor([tail.source.shape[2] > 0 for _, tail, _ in rows], device=device)
        fits = (g for (most, room), g in self.captured.items() if len(rows) <= most and int(frames.max()) <= room)
        graph = next(fits, None) if draws is None else None
        if graph is None:
            mel = mels[0].new_zeros(len(rows), BINS, int(frames.max()))
            before = mels[0].new_zeros(len(rows), 1, TAIL)
        else:
            mel, own, before, kept = graph.inputs
            own[: len(rows)], own[len(rows) :] = frames, 1
            kept[: len(rows)], kept[len(rows) :] = has, False
        for i, (m, (_, tail, _)) in enumerate(zip(mels, rows)):
            mel[i, :, : m.shape[1]] = m
            if tail.source.shape[2]:
                before[i] = tail.source[0]
        if graph is None:
            noise = self._noise(len(rows), mel.shape[2], mel) if draws is None else draws[1]
            speech, source = self.speak(mel, frames, before, has, noise)
        else:
            speech, source = graph()
        out = []
        for i, (m, (_, tail, last)) in enumerate(zip(mels, rows)):
            n = m.shape[1] * FRAME
            wave = speech[i, :n].clone()
            first = tail.speech.shape[1] == 0
            if not first:
                # What was held back falls as this chunk's own waveform of the same frames rises.
                seam = wave[:TAIL].double() * self.fade[:TAIL] + tail.speech[0].double() * self.fade[TAIL:]
                wave[:TAIL] = seam.to(wave.dtype)
            kept_after = Tail(
                m[None, :, -KEPT:], source[i : i + 1, :, n - TAIL : n].clone(), wave[None, -TAIL:].clone()
            )
            if not last:
                wave = wave[:-TAIL]
                if first:
                    wave = torch.cat([wave.new_zeros(TAIL), wave])
            out.append((wave, kept_after))
        return out

    def stream(
        self,
        mel: torch.Tensor,
        tail: Tail,
        last: bool,
        draws: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, Tail]:
        """`chunks` of turns that are alike: frames [B, bins, F] and a `Tail` of B rows, all at their turn's
        first chunk or none, to the waveforms handed over [B, n] and the `Tail` kept."""
        rows = [(mel[i], Tail(*(part[i : i + 1] for part in tail)), last) for i in range(len(mel))]
        made = self.chunks(rows, draws)
        return torch.stack([wave for wave, _ in made]), Tail(*(torch.cat(part) for part in zip(*(t for _, t in made))))
