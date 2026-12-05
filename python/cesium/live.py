"""Videos played as they are made: Self-Forcing behind OpenAI's Videos API, and a prompt that steers one.

    POST   /v1/videos               a video: prompt, seconds, seed (and size, if said, the server's: 832x480 unless
                                    `cesium serve --size` says another).  It starts playing as soon as its first
                                    block is made.
    GET    /v1/videos/{id}          the video: its status and progress, a block at a time.
    GET    /v1/videos/{id}/content  its mp4 as it plays: fragmented, a frame a fragment, that plays from its first
                                    bytes on.
    POST   /v1/videos/{id}/prompt   a new prompt for it: the blocks made after it are made of it.
    DELETE /v1/videos/{id}          stops it.

A video is a session whose frames are on a clock: each block is due when it plays.  So the door lets a video in
only if every video's blocks are still made in time with it there, and refuses it (503, late) when they would not be:
a server that is full says so, rather than stall every video it has.
"""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from . import front
from . import pipeline as pipelines
from .models import self_forcing as sf


@dataclass
class Video:
    id: str
    prompt: str
    blocks: int
    seed: int
    frames: int  # it plays for frames / FPS seconds
    size: str
    created_at: int = field(default_factory=lambda: int(time.time()))
    status: str = "queued"  # queued | in_progress | completed | failed | cancelled
    made: int = 0  # blocks of frames made
    prompts: int = 1  # prompts it was given
    error: str | None = None
    chunks: list = field(default_factory=list)  # the mp4 so far
    session: int | None = None
    finished: threading.Event = field(default_factory=threading.Event)
    more: threading.Condition = field(default_factory=threading.Condition)
    #: The mp4 is written here, a block at a time and in order, off the engine's thread.
    writing: ThreadPoolExecutor = field(default_factory=lambda: ThreadPoolExecutor(1, thread_name_prefix="mp4"))
    model = sf.CHECKPOINT

    def chunk(self, i: int) -> bytes | None:
        """The mp4's i-th chunk, waiting for it; None once there will be none."""
        with self.more:
            self.more.wait_for(lambda: len(self.chunks) > i or self.finished.is_set())
            return self.chunks[i] if len(self.chunks) > i else None

    def json(self) -> dict:
        out = {
            "id": self.id,
            "object": "video",
            "model": self.model,
            "status": self.status,
            "progress": round(100 * self.made / self.blocks),
            "created_at": self.created_at,
            "seconds": f"{self.frames / sf.FPS:.3f}",
            "size": self.size,
            "prompts": self.prompts,
        }
        if self.error:
            out["error"] = {"message": self.error}
        return out


class Live:
    """An engine making Self-Forcing videos on its own thread, and the videos asked of it.  `words`: a prompt's
    tokens, as the encoder reads them.  `lead`: how long after it is asked a video starts playing."""

    def __init__(self, engine, words: Callable[[str], list[int]], decoder: sf.VideoDecoder, lead: float):
        from .engine import Clock
        from .video import Writer

        self.engine, self.words, self.decoder, self.lead, self.Clock = engine, words, decoder, lead, Clock
        # The encoder's library loads with the server: loaded with its first video, it held that video's first
        # frames back 0.3 s.
        w = Writer(decoder.width, decoder.height, sf.FPS, gop=sf.FPS, live=True)
        w.frames(np.zeros((2, decoder.height, decoder.width, 3), np.uint8))
        w.close()
        self.frames = f"{decoder.manifest.name}.frames"
        self.videos: dict[str, Video] = {}
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=engine.run, args=(self._stop,), name="cesium-live", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10)

    def make(self, prompt: str, seconds: float | None = None, seed: int = 0, size: str | None = None) -> Video:
        """A video asked for: checked (a ValueError says what is wrong), then opened, and playing from when its
        first block is due.  Refused, if the door does not let it in."""
        H, W = self.decoder.height, self.decoder.width
        if size and size.lower() != f"{W}x{H}":
            raise ValueError(f"this server makes {W}x{H}")
        seconds = 5.0 if seconds is None else seconds
        if seconds <= 0:
            raise ValueError("a video is longer than no time")
        blocks = sf.blocks(seconds, self.decoder.temporal)
        ids = self.words(prompt)
        frames = sum(self.decoder.frames(k) for k in range(blocks))
        video = Video(uuid.uuid4().hex, prompt, blocks, seed, frames, f"{W}x{H}")
        start, rate = sf.playing(time.monotonic() + self.lead, self.decoder.temporal)
        with self.lock:
            # The prompt stays open: a session the world still feeds is let in only if its blocks, and every
            # other video's, are still made in time.
            video.session = self.engine.open(
                pipelines.self_forcing(),
                {"generator": ("tokens", [0])},
                {"generator": {"max_new": blocks, "seed": seed}},
                # A frame's fragment of the mp4 is written when the next frame comes, so a block's last frame
                # goes out with the next block's first: a block is due a frame before it plays.
                clocks={self.frames: self.Clock(start, rate, 1 / sf.FPS)},
                on_event=lambda e: self._event(video, e),
            )
            self.engine.append(video.session, "prompt", [(("tokens", ids), 1)])
            self.videos[video.id] = video
        return video

    def steer(self, video: Video, prompt: str) -> None:
        """A new prompt for a video: the blocks made after it are made of it."""
        if video.finished.is_set() or video.made == video.blocks:
            raise ValueError(f"video {video.id} is {video.status}: nothing of it is left to steer")
        self.engine.append(video.session, "prompt", [(("tokens", self.words(prompt)), 1)])
        video.prompts += 1

    def cancel(self, video: Video) -> None:
        if not video.finished.is_set():
            self.engine.abort(video.session)
            video.writing.submit(self._end, video, "cancelled", None)

    def _event(self, video: Video, e) -> None:
        if e.kind == "output" and e.stream == self.frames:
            video.status, video.made = "in_progress", video.made + e.len
            video.writing.submit(self._write, video, e.data, time.monotonic() if video.made == e.len else None)
            if video.made == video.blocks:  # nothing more is made of a prompt
                video.writing.submit(self.engine.close, video.session, "prompt")
        elif e.kind in ("finished", "failed", "closed"):
            status = "completed" if e.kind == "finished" else "failed"
            video.writing.submit(self._end, video, status, getattr(e, "reason", None))

    def _write(self, video: Video, frames: bytes, made: float | None = None) -> None:
        from .video import Writer

        if not hasattr(video, "writer"):
            video.writer = Writer(self.decoder.width, self.decoder.height, sf.FPS, gop=sf.FPS, live=True)
        rgb = np.frombuffer(frames, np.uint8).reshape(-1, self.decoder.height, self.decoder.width, 3)
        self._send(video, video.writer.frames(rgb))
        if made is not None:
            # It plays from when its first block is sent, not from when it was due: a block after it that waits
            # until it has to start (to be steered by what is said until then) waits for that.  A block is due
            # a frame before it plays (its last frame goes out with the next block's first) and as long before
            # that as the first took to write.
            sent = time.monotonic()
            start, rate = sf.playing(sent, self.decoder.temporal)
            self.engine.clock(video.session, self.frames, self.Clock(start, rate, 1 / sf.FPS + sent - made))

    def _end(self, video: Video, status: str, why) -> None:
        if video.finished.is_set():
            return
        if hasattr(video, "writer"):  # what was made of it plays, whole or not
            self._send(video, video.writer.close())
        with video.more:
            video.status, video.error = status, None if why is None else str(why)
            video.finished.set()
            video.more.notify_all()
        video.writing.shutdown(wait=False)

    @staticmethod
    def _send(video: Video, data: bytes) -> None:
        if data:
            with video.more:
                video.chunks.append(data)
                video.more.notify_all()


@contextmanager
def engine(a, base: str = sf.BASE, **shape) -> Iterator[tuple]:
    """An engine with Self-Forcing's steppers bound, as `cesium serve` runs it: (engine, (encoder, generator,
    decoder)).  `shape`: the video's, and the prompt's length, where they are not the model's."""
    import torch

    from . import recipe
    from .assembly import device, memory
    from .engine import Engine, chunk_for

    devices = device(a.device)
    dtype = torch.float32 if devices.startswith("cpu") else torch.bfloat16
    sessions = getattr(a, "sessions", None)
    text_len = {"text_len": shape["text_len"]} if "text_len" in shape else {}
    encoder = sf.TextEncoder(base, dtype, **text_len)
    generator = sf.Generator(a.model, base, dtype, **shape)
    picture = {k: v for k, v in shape.items() if k in ("height", "width")}
    decoder = sf.VideoDecoder(base, dtype, **picture)
    with Engine(
        recipe.find("self-forcing", recipe.card(devices), sessions), devices, memory(a.memory), chunk_for([generator])
    ) as e:
        for s in (generator, encoder, decoder):
            e.add(s)
        yield e, (encoder, generator, decoder)


def first_block(engine, words: Callable[[str], list[int]], decoder: sf.VideoDecoder) -> float:
    """Seconds from a video's asking to its first block of frames, on an engine with nothing else to do: a video
    of two blocks made, which leaves the cost model a sample of every stepper."""
    seen: list[float] = []
    start = time.monotonic()
    engine.open(
        pipelines.self_forcing(),
        {"generator": ("tokens", [0])},
        {"generator": {"max_new": 2}},
        inputs={"prompt": [(("tokens", words("A first video.")), 1)]},
        on_event=lambda e: (
            e.kind == "output" and e.stream.startswith(decoder.manifest.name) and seen.append(time.monotonic())
        ),
    )
    while engine.step():
        pass
    return seen[0] - start


@contextmanager
def serving(a) -> Iterator[tuple]:
    """Self-Forcing as `cesium serve` serves it: (the app, its engine).  A video's first block is due a block's
    period after it would be made on an idle engine: a round of every other video's steps may be under way when it
    comes, and the door holds a round to a period.  It plays from when that block is sent (`Live._write`)."""
    shape = {}
    if getattr(a, "size", None):
        width, height = (int(n) for n in a.size.lower().split("x"))
        shape = {"width": width, "height": height}
    with engine(a, **shape) as (e, (_, _, decoder)):
        words = sf.Prompts(sf.BASE)
        _, rate = sf.playing(0.0, decoder.temporal)
        live = Live(e, words, decoder, first_block(e, words, decoder) + 1 / rate)
        try:
            yield app(live, a.api_key), e
        finally:
            live.close()


def app(live: Live, api_key: str | None = None):
    def missing(vid: str):
        return JSONResponse({"error": {"message": f"no video {vid}"}}, status_code=404)

    async def create(request: Request):
        body = await front.body(request)
        try:
            if not body.get("prompt"):
                raise ValueError("a video needs a prompt")
            video = live.make(
                str(body["prompt"]),
                float(body["seconds"]) if body.get("seconds") else None,
                int(body.get("seed", 0)),
                body.get("size") or None,
            )
        except ValueError as e:
            return front.refuse(str(e))
        return JSONResponse(video.json())

    async def retrieve(request: Request):
        video = live.videos.get(request.path_params["id"])
        return missing(request.path_params["id"]) if video is None else JSONResponse(video.json())

    async def steer(request: Request):
        video = live.videos.get(request.path_params["id"])
        if video is None:
            return missing(request.path_params["id"])
        body = await front.body(request)
        try:
            if not body.get("prompt"):
                raise ValueError("a prompt is what steers a video")
            live.steer(video, str(body["prompt"]))
        except ValueError as e:
            return front.refuse(str(e), 409 if body.get("prompt") else 400)
        return JSONResponse(video.json())

    async def content(request: Request):
        video = live.videos.get(request.path_params["id"])
        if video is None:
            return missing(request.path_params["id"])
        loop = asyncio.get_running_loop()
        first = await loop.run_in_executor(None, video.chunk, 0)
        if first is None:
            return front.refuse(f"video {video.id} is {video.status}", 409)

        async def chunks():
            yield first
            i = 1
            while (data := await loop.run_in_executor(None, video.chunk, i)) is not None:
                yield data
                i += 1

        return StreamingResponse(chunks(), media_type="video/mp4")

    async def delete(request: Request):
        video = live.videos.get(request.path_params["id"])
        if video is None:
            return missing(request.path_params["id"])
        live.cancel(video)
        await asyncio.get_running_loop().run_in_executor(None, video.finished.wait)
        return JSONResponse(video.json())

    async def models(_: Request):
        model = {"id": Video.model, "object": "model", "owned_by": "cesium", "pipelines": ["video"]}
        return JSONResponse({"object": "list", "data": [{**model, "inputs": ["text"], "voices": []}]})

    return front.app(
        live.engine,
        [
            Route("/v1/models", models),
            Route("/v1/videos", create, methods=["POST"]),
            Route("/v1/videos/{id}", retrieve, methods=["GET"]),
            Route("/v1/videos/{id}", delete, methods=["DELETE"]),
            Route("/v1/videos/{id}/content", content, methods=["GET"]),
            Route("/v1/videos/{id}/prompt", steer, methods=["POST"]),
        ],
        api_key,
    )
