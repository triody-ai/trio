"""An element's payload: frames or a sound, as the bytes a request hands the vision tower and the VAEs."""

from __future__ import annotations

import struct

import numpy as np
import torch

#: An element's payload for the vision tower or the VAE, as a kind byte says: b"p", frames (frames, height, width,
#: then RGB uint8 [frames, height, width, 3]); b"s", a sound (channels, samples, then float32 [channels, samples]).
FRAMES, SOUND = struct.Struct("<cIII"), struct.Struct("<cII")


def picture(rgb: np.ndarray) -> bytes:
    """Frames as an element's payload: RGB uint8 [height, width, 3], or [frames, height, width, 3]."""
    rgb = rgb[None] if rgb.ndim == 3 else rgb
    return FRAMES.pack(b"p", *rgb.shape[:3]) + np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()


def sound(wave: np.ndarray) -> bytes:
    """A sound as an element's payload: float32 [channels, samples]."""
    return SOUND.pack(b"s", *wave.shape) + np.ascontiguousarray(wave, dtype=np.float32).tobytes()


def unpack(data: bytes) -> tuple[str, torch.Tensor]:
    """("frames", uint8 [frames, height, width, 3]) or ("sound", float32 [channels, samples])."""
    if data[:1] == b"p":
        _, f, h, w = FRAMES.unpack_from(data)
        return "frames", torch.frombuffer(bytearray(memoryview(data)[FRAMES.size :]), dtype=torch.uint8).view(
            f, h, w, 3
        )
    _, c, n = SOUND.unpack_from(data)
    return "sound", torch.frombuffer(bytearray(memoryview(data)[SOUND.size :]), dtype=torch.float32).view(c, n)
