"""WAV in: decoding and rate conversion."""

import io
import math
import wave

import numpy as np
import pytest

from cesium.audio import decode_wav, resample


def tone(rate: int, seconds: float = 0.5, hz: float = 440.0) -> np.ndarray:
    return np.sin(2 * math.pi * hz * np.arange(int(rate * seconds)) / rate).astype(np.float32)


@pytest.mark.parametrize("src", [8000, 22050, 24000, 44100, 48000])
def test_resample_keeps_the_tone(src):
    x = tone(src)
    y = resample(x, src, 16000)
    assert len(y) == math.ceil(len(x) * 16000 / src)
    inner = y[800:-800]  # away from the edges, where the sinc runs out of signal
    spectrum = np.abs(np.fft.rfft(inner * np.hanning(len(inner))))
    bin_hz = 16000 / len(inner)
    assert abs(np.argmax(spectrum) * bin_hz - 440) <= bin_hz
    assert abs(np.abs(inner).max() - 1) < 0.02


def test_resample_to_the_same_rate_is_the_signal():
    x = tone(16000)
    assert resample(x, 16000, 16000) is x


def wav_bytes(channels: list[np.ndarray], rate: int, width: int) -> bytes:
    x = np.stack(channels, axis=1).reshape(-1).astype(np.float64)
    if width == 1:
        raw = (x * 127 + 128).round().astype(np.uint8).tobytes()
    elif width == 2:
        raw = (x * 32767).round().astype(np.int16).tobytes()
    else:
        raw = (x * 2147483647).round().astype(np.int32).tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(len(channels))
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(raw)
    return buf.getvalue()


@pytest.mark.parametrize("width", [1, 2, 4])
def test_decode_wav_mixes_channels_down(width):
    left, right = tone(8000), tone(8000, hz=100.0) * 0.5
    x, rate = decode_wav(wav_bytes([left, right], 8000, width))
    assert rate == 8000 and x.dtype == np.float32
    np.testing.assert_allclose(x, (left + right) / 2, atol=2 / 127 if width == 1 else 1e-4)


def test_decode_wav_rejects_what_is_not_wav():
    with pytest.raises(ValueError, match="WAV"):
        decode_wav(b"ID3\x03\x00\x00\x00\x00\x00\x00 not a wav")
    # A header that says 0 Hz.
    data = bytearray(wav_bytes([tone(8000)[:4]], 8000, 2))
    data[24:28] = (0).to_bytes(4, "little")
    with pytest.raises(ValueError, match="sample rate of 0"):
        decode_wav(bytes(data))


@pytest.mark.parametrize("src", [44101, 48003, 16001])
def test_resample_refuses_rates_whose_filter_bank_would_be_huge(src):
    with pytest.raises(ValueError, match=f"{src} Hz"):
        resample(tone(src, 0.01), src, 16000)
