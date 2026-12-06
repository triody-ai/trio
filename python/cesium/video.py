"""MP4: frames and perhaps a soundtrack, muxed into one file in memory, a piece at a time.

The file is fragmented (an empty moov, then a moof and mdat a fragment): every chunk `Writer` hands back plays
after the ones before it, so a client can start before the last frame is made.  Its sound goes in with the first
frames, whole.
"""

from __future__ import annotations

import io

import numpy as np


class Writer:
    """An mp4 written as its frames come: `frames` takes the next frames and gives the bytes they completed,
    `close` the rest.  H.264 (yuv420p, so height and width even) and, with `audio`, AAC; a keyframe every `gop`
    frames, which is where a fragment may end.  `preset`: x264's, how hard it works for the same quality; on H3's
    124 frames of 1344x768, veryfast writes the same 18 MiB as medium in half the time (1.65 s, 3.1).

    `live`: a video watched as it is made, whose frames are worth sending the moment they are.  x264 then holds
    no frame back to look ahead (zerolatency), and every frame is a fragment of its own, where a fragment would
    otherwise end only at the next keyframe, `gop` frames later.  A fragment is written when the next frame comes
    (the muxer learns a frame's duration from it): the last frame given waits for the next, or for `close`."""

    def __init__(
        self,
        width: int,
        height: int,
        fps: int,
        audio: np.ndarray | None = None,
        rate: int | None = None,
        gop: int = 24,
        crf: int = 18,
        preset: str = "veryfast",
        live: bool = False,
    ):
        import av

        self.out = io.BytesIO()
        self.sent = 0
        flags = "frag_every_frame" if live else "frag_keyframe"
        self.box = av.open(self.out, "w", format="mp4", options={"movflags": f"{flags}+empty_moov+default_base_moof"})
        self.v = self.box.add_stream("libx264", rate=fps)
        self.v.width, self.v.height, self.v.pix_fmt = width, height, "yuv420p"
        self.v.codec_context.gop_size = gop
        self.v.options = {"crf": str(crf), "preset": preset, **({"tune": "zerolatency"} if live else {})}
        if audio is None:
            return
        self.a = self.box.add_stream("aac", rate=rate, layout={1: "mono", 2: "stereo"}[audio.shape[0]])
        sound = av.AudioFrame.from_ndarray(
            np.ascontiguousarray(audio, dtype=np.float32), format="fltp", layout=self.a.layout.name
        )
        sound.sample_rate = rate
        self.box.mux(self.a.encode(sound))
        self.box.mux(self.a.encode())

    def frames(self, frames: np.ndarray) -> bytes:
        """frames [F, H, W, 3] uint8 RGB: the bytes of the file they completed, perhaps none yet."""
        import av

        for f in frames:
            self.box.mux(self.v.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")))
        return self._new()

    def close(self) -> bytes:
        self.box.mux(self.v.encode())
        self.box.close()
        return self._new()

    def _new(self) -> bytes:
        data = self.out.getbuffer()[self.sent :].tobytes()
        self.sent += len(data)
        return data


class Behind:
    """A writer kept a clip behind, on a thread of its own: `frames` starts writing a clip and returns the bytes of
    the clip before it, waiting for them only if they are not done; `close` returns the rest.  Whoever makes the
    frames makes the next clip meanwhile.  The first clip is the exception, written at once: its bytes are what a
    viewer waits on to start, so they go now, not a clip later.  The file is the writer's, byte for byte.
    `frames` may be a callable that gives them, called on that thread (to wait there for a copy from the
    device)."""

    def __init__(self, writer):
        from concurrent.futures import ThreadPoolExecutor

        self.writer, self.pending, self.started = writer, None, False
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="mp4")

    def frames(self, frames) -> bytes:
        if not self.started:
            self.started = True
            return self.pool.submit(self._write, frames).result()
        before, self.pending = self.pending, self.pool.submit(self._write, frames)
        return before.result() if before is not None else b""

    def close(self) -> bytes:
        rest = self.pending.result() if self.pending is not None else b""
        self.pending = None
        rest += self.writer.close()
        self.pool.shutdown()
        return rest

    def _write(self, frames) -> bytes:
        return self.writer.frames(frames() if callable(frames) else frames)


def encode(
    frames: np.ndarray, fps: int, audio: np.ndarray, rate: int, crf: int = 18, preset: str = "veryfast"
) -> bytes:
    """frames [F, H, W, 3] uint8 RGB at `fps`, and audio [channels, samples] float in [-1, 1] at `rate` Hz, as an
    mp4, whole."""
    F, H, W, _ = frames.shape
    w = Writer(W, H, fps, audio, rate, crf=crf, preset=preset)
    return w.frames(frames) + w.close()
