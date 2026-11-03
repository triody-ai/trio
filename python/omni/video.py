"""MP4: frames and a soundtrack, muxed into one file in memory."""

from __future__ import annotations

import io

import numpy as np


def encode(frames: np.ndarray, fps: int, audio: np.ndarray, rate: int, crf: int = 18, preset: str = "veryfast") -> bytes:
    """frames [F, H, W, 3] uint8 RGB at `fps`, and audio [channels, samples] float in [-1, 1] at `rate` Hz, as an
    mp4: H.264 (yuv420p, so H and W even) and AAC.  `preset`: x264's, how hard it works for the same quality; on
    H3's 124 frames of 1344x768, veryfast writes the same 18 MiB as medium in half the time (1.65 s, 3.1)."""
    import av

    F, H, W, _ = frames.shape
    out = io.BytesIO()
    with av.open(out, "w", format="mp4") as box:
        v = box.add_stream("libx264", rate=fps)
        v.width, v.height, v.pix_fmt = W, H, "yuv420p"
        v.options = {"crf": str(crf), "preset": preset}
        a = box.add_stream("aac", rate=rate, layout={1: "mono", 2: "stereo"}[audio.shape[0]])
        for f in frames:
            box.mux(v.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")))
        box.mux(v.encode())
        sound = av.AudioFrame.from_ndarray(np.ascontiguousarray(audio, dtype=np.float32), format="fltp",
                                           layout=a.layout.name)
        sound.sample_rate = rate
        box.mux(a.encode(sound))
        box.mux(a.encode())
    return out.getvalue()
