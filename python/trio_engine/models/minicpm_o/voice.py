"""A voice: a reference recording, as MiniCPM-o's flow reads one.

A turn is spoken in the voice of a recording.  Three things are made of the recording once, when the voice is
loaded, and every turn in that voice starts from them:

  codes     what the speech decoder would have said of it, twenty-five a second: the checkpoint's speech
            tokenizer (an ONNX model) over Whisper's log-mel, 128 bins
  speaker   who is speaking, 192 numbers: CAM++ (an ONNX model) over 80 filterbanks less their mean
  mel       how it sounds, a frame for every half code: the flow's own mel of it at 24 kHz

The two ONNX models run on the CPU, once a voice; nothing of them is on a call's path.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

#: The recording's rate, the flow's, and the frames of its mel to a code.
RATE, FLOW_RATE, FRAMES_A_CODE = 16000, 24000, 2
#: The longest recording the tokenizer takes whole.
LONGEST = 30 * RATE


@dataclass(frozen=True)
class Voice:
    codes: torch.Tensor  # [1, n], int64
    speaker: torch.Tensor  # [1, 192]
    mel: torch.Tensor  # [1, 2 n, 80]


def _filters(bins: int, n_fft: int, rate: int) -> torch.Tensor:
    from transformers.audio_utils import mel_filter_bank

    bank = mel_filter_bank(n_fft // 2 + 1, bins, 0.0, 8000.0, rate, norm="slaney", mel_scale="slaney")
    return torch.from_numpy(bank).float().T


def whisper_mel(wave: torch.Tensor, bins: int = 128) -> torch.Tensor:
    """Whisper's log-mel [bins, T] of samples at 16 kHz: clipped eight below its loudest, and scaled."""
    spectrum = torch.stft(wave, 400, 160, window=torch.hann_window(400), return_complex=True)[..., :-1]
    mel = (_filters(bins, 400, RATE) @ spectrum.abs().square()).clamp_min(1e-10).log10()
    return (torch.maximum(mel, mel.max() - 8.0) + 4.0) / 4.0


def flow_mel(wave: torch.Tensor) -> torch.Tensor:
    """The flow's log-mel [T, 80] of samples at 24 kHz: a frame every 480, over 1920."""
    n_fft, hop = 1920, 480
    padded = F.pad(wave[None], ((n_fft - hop) // 2, (n_fft - hop) // 2), mode="reflect")
    spectrum = torch.stft(padded, n_fft, hop, window=torch.hann_window(n_fft), center=False, return_complex=True)
    magnitude = (spectrum.real.square() + spectrum.imag.square() + 1e-9).sqrt()
    return (_filters(80, n_fft, FLOW_RATE) @ magnitude).clamp_min(1e-5).log()[0].T


def _session(path: Path):
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    return onnxruntime.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


@torch.no_grad()
def read(wave: np.ndarray, models: Path) -> Voice:
    """The voice of `wave`, samples at 16 kHz in [-1, 1].  `models`: the checkpoint's `assets/token2wav`."""
    import torchaudio
    import torchaudio.compliance.kaldi as kaldi

    if len(wave) > LONGEST:
        raise ValueError(f"a reference voice of {len(wave) / RATE:.0f} s: thirty at most")
    wave = torch.from_numpy(np.asarray(wave, dtype=np.float32))
    feats = whisper_mel(wave)[None].numpy()
    tokenizer = _session(models / "speech_tokenizer_v2_25hz.onnx")
    (codes,) = tokenizer.run(None, {"feats": feats, "feats_length": np.array([feats.shape[2]], dtype=np.int32)})
    codes = torch.from_numpy(codes.astype(np.int64)).view(1, -1)
    bank = kaldi.fbank(wave[None], num_mel_bins=80, dither=0, sample_frequency=RATE)
    bank = bank - bank.mean(dim=0, keepdim=True)
    campplus = _session(models / "campplus.onnx")
    (speaker,) = campplus.run(None, {campplus.get_inputs()[0].name: bank[None].numpy()})
    mel = flow_mel(torchaudio.functional.resample(wave[None], RATE, FLOW_RATE)[0])[None]
    # A frame for every half code, whatever the recording's length made of it: its last frame held, or cut.
    frames = codes.shape[1] * FRAMES_A_CODE
    mel = F.pad(mel.transpose(1, 2), (0, frames - mel.shape[1]), mode="replicate").transpose(1, 2)
    return Voice(codes, torch.from_numpy(speaker), mel)
