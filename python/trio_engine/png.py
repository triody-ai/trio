"""The smallest PNG writer that produces a valid file."""

from __future__ import annotations

import struct
import zlib


def encode(rgb) -> bytes:
    """rgb: uint8 array [H, W, 3] (numpy or torch on CPU)."""
    h, w, c = rgb.shape
    assert c == 3

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    rows = b"".join(b"\x00" + bytes(memoryview(rgb[y]).tobytes()) for y in range(h))
    return b"".join(
        [
            b"\x89PNG\r\n\x1a\n",
            chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)),
            chunk(b"IDAT", zlib.compress(rows, 6)),
            chunk(b"IEND", b""),
        ]
    )
