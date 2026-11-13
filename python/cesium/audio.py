"""Audio in: a client's WAV to samples at the rate the encoder hears."""

from __future__ import annotations

import io
import math
import wave

import numpy as np
import torch
import torch.nn.functional as F


def decode_wav(data: bytes) -> tuple[np.ndarray, int]:
    """PCM WAV bytes to float32 mono in [-1, 1] and its sample rate."""
    try:
        with wave.open(io.BytesIO(data)) as w:
            channels, width, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            raw = w.readframes(n)
    except (wave.Error, EOFError) as e:
        raise ValueError(f"not a PCM WAV: {e}") from None
    if rate < 1:
        raise ValueError(f"not a PCM WAV: a sample rate of {rate}")
    if width == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768
    elif width == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128
    elif width == 4:
        x = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / np.float32(2147483648)
    else:
        raise ValueError(f"{width * 8}-bit WAV is not supported")
    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1)
    return x, rate


def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    """Rate conversion by a Hann-windowed sinc: one filter phase per output sample of the common grid.

    The filter bank is [dst, 2 * taps + src] over the rates reduced by
    their gcd, so rates that share little with the target (44101 Hz) would
    need gigabytes; those are refused.  Every common rate reduces to a few
    hundred at most (44100 -> 16000 is 441 -> 160).
    """
    if src == dst:
        return x
    g = math.gcd(src, dst)
    src, dst = src // g, dst // g
    if src + dst > 2000:
        raise ValueError(f"a sample rate of {src * g} Hz is not one this server converts from")
    width = 6  # zero crossings of the sinc on each side
    cutoff = min(src, dst) * 0.99  # below both Nyquist rates, in units of the common grid
    taps = math.ceil(width * src / cutoff)
    idx = torch.arange(-taps, taps + src, dtype=torch.float64)[None] / src
    t = torch.arange(0, -dst, -1, dtype=torch.float64)[:, None] / dst + idx
    t = (t * cutoff).clamp(-width, width)
    window = torch.cos(t * math.pi / width / 2) ** 2
    t = t * math.pi
    kernel = torch.where(t == 0, torch.ones_like(t), torch.sin(t) / t) * window * (cutoff / src)
    signal = torch.from_numpy(x).double()[None, None]
    y = F.conv1d(F.pad(signal, (taps, taps + src)), kernel[:, None, :], stride=src)[0]  # [dst, blocks]
    return y.t().reshape(-1)[: math.ceil(len(x) * dst / src)].float().numpy()
