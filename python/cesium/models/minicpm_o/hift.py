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

Its convolutions read both ways, so frames of one length are a batch and frames of another are not: a batch
that is not alike is a call of some three hundred launches a length.  On a card `capture` makes the vocoder a
CUDA graph for each shape it is told, and frames of such a shape are replayed.
"""

from __future__ import annotations

import math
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for a1, c1, a2, c2 in zip(self.activations1, self.convs1, self.activations2, self.convs2):
            x = x + c2(a2(c1(a1(x))))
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

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """Frames [B, bins, T] to Hz [B, T]."""
        return self.classifier(self.condnet(mel).transpose(1, 2)).squeeze(-1).abs()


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
        #: The vocoder's graphs, by what each speaks: rows, frames, and the samples of source kept (`capture`).
        self.captured: dict[tuple[int, int, int], Captured] = {}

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

    def _filter(self, mel: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        """Frames [B, bins, T] and their source [B, 1, T * FRAME] to the waveform [B, T * FRAME]."""
        # The source's spectrum, a frame every `HOP` samples about each: torch's `stft`, written out.
        around = F.pad(source, (N_FFT // 2, N_FFT // 2), mode="reflect").squeeze(1)
        spectrum = torch.fft.rfft(around.unfold(1, N_FFT, HOP) * self.window, dim=2).transpose(1, 2)
        spectrum = torch.cat([spectrum.real, spectrum.imag], dim=1)
        x = self.conv_pre(mel)
        for i, up in enumerate(self.ups):
            x = up(F.leaky_relu(x, 0.1))
            if i == len(self.ups) - 1:
                x = F.pad(x, (1, 0), mode="reflect")  # the source's spectrum has a frame more
            x = x + self.source_resblocks[i](self.source_downs[i](spectrum))
            x = sum(block(x) for block in self.resblocks[3 * i : 3 * i + 3]) / 3
        x = self.conv_post(F.leaky_relu(x))
        bins = N_FFT // 2 + 1
        magnitude, phase = x[:, :bins].exp().clamp(max=100.0), x[:, bins:].sin()
        spectrum = torch.complex(magnitude * phase.cos(), magnitude * phase.sin())
        # And back: torch's `istft`, written out, since that one stops to look at its window.  Every frame's
        # samples under the window, added where they overlap, over the windows' own sum there.
        frames = torch.fft.irfft(spectrum, n=N_FFT, dim=1) * self.window[:, None]
        size = N_FFT + HOP * (frames.shape[2] - 1)
        add = lambda x: F.fold(x, (1, size), (1, N_FFT), stride=(1, HOP))[:, 0, 0]  # noqa: E731
        wave = add(frames) / add((self.window**2)[None, :, None].expand(1, -1, frames.shape[2]))
        return wave[:, N_FFT // 2 : size - N_FFT // 2].clamp(-0.99, 0.99)

    @torch.inference_mode()
    def forward(
        self,
        mel: torch.Tensor,
        source_before: torch.Tensor,
        draws: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Frames [B, bins, T] to their waveform [B, T * FRAME] and its source [B, 1, T * FRAME].

        `source_before` [B, 1, S] is the source the first S samples were given when they were last spoken, which
        they are given again; S is 0 where nothing was.  `draws` is what the vendor would have drawn for the
        call, in its order: the initial phases [B, harmonics], the sines' noise [B, T * FRAME, harmonics] and a
        noise [B, T * FRAME, 1].  Only the second is read, and only it is drawn when none are given."""
        rows, _, frames = mel.shape
        if draws is None and (1, frames, source_before.shape[2]) in self.captured:
            return self._replay(mel, source_before)
        if draws is None:
            shape = (rows, frames * FRAME, HARMONICS)
            at = self.generator.device if self.generator is not None else mel.device
            noise = torch.randn(shape, generator=self.generator, device=at, dtype=mel.dtype).to(mel.device)
        else:
            noise = draws[1]
        return self._speak(mel, source_before, noise)

    def _speak(
        self, mel: torch.Tensor, source_before: torch.Tensor, noise: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`forward`, of frames and the sines' noise; without it the noise is drawn where the frames are, from
        torch's own generator there, which a graph may draw from."""
        if noise is None:
            noise = torch.randn((mel.shape[0], mel.shape[2] * FRAME, HARMONICS), device=mel.device, dtype=mel.dtype)
        source = self.m_source(self.f0_predictor(mel), noise)
        source[:, :, : source_before.shape[2]] = source_before
        return self._filter(mel, source), source

    @torch.inference_mode()
    def capture(self, shapes) -> None:
        """Capture the vocoder for frames of each of `shapes`: rows, frames, and the samples of source kept
        from the chunk before.  The noise of a replay is torch's own on the card, whatever `generator` is."""
        pool, (device, dtype) = torch.cuda.graph_pool_handle(), (self.window.device, self.window.dtype)
        for rows, frames, kept in sorted(set(shapes), reverse=True):
            inputs = (
                torch.zeros(rows, BINS, frames, device=device, dtype=dtype),
                torch.zeros(rows, 1, kept, device=device, dtype=dtype),
            )
            self.captured[rows, frames, kept] = Captured(self._speak, inputs, pool)

    def _replay(self, mel: torch.Tensor, source_before: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`forward` through the graphs: the rows together where there is a graph of as many, and one at a
        time where there is not."""
        rows, _, frames = mel.shape
        whole = self.captured.get((rows, frames, source_before.shape[2]))
        speech, source = [], []
        for at in [slice(None)] if whole else [slice(i, i + 1) for i in range(rows)]:
            graph = whole or self.captured[1, frames, source_before.shape[2]]
            graph.inputs[0].copy_(mel[at])
            graph.inputs[1].copy_(source_before[at])
            made = graph()
            speech.append(made[0].clone())
            source.append(made[1].clone())
        return torch.cat(speech), torch.cat(source)

    @torch.inference_mode()
    def stream(
        self,
        mel: torch.Tensor,
        tail: Tail,
        last: bool,
        draws: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, Tail]:
        """A turn's next chunk of frames [B, bins, F] to the waveform handed over for it [B, n] and what is kept
        for the chunk after.  n is F * FRAME, and `TAIL` more of the turn's last chunk.  The rows are all at
        their turn's first chunk, or none is."""
        first = tail.speech.shape[1] == 0
        mel = torch.cat([tail.mel, mel], dim=2)
        speech, source = self(mel, tail.source, draws)
        if not first:
            # What was held back falls as this chunk's own waveform of the same frames rises.
            seam = speech[:, :TAIL].double() * self.fade[:TAIL] + tail.speech.double() * self.fade[TAIL:]
            speech[:, :TAIL] = seam.to(speech.dtype)
        tail = Tail(mel[:, :, -KEPT:].clone(), source[:, :, -TAIL:].clone(), speech[:, -TAIL:].clone())
        if not last:
            speech = speech[:, :-TAIL]
            if first:
                speech = torch.cat([speech.new_zeros(speech.shape[0], TAIL), speech], dim=1)
        return speech, tail
