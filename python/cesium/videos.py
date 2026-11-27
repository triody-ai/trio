"""Videos over HTTP: MiniMax-H3 behind OpenAI's Videos API.

    POST   /v1/videos               a video: prompt, seconds, size, seed, and perhaps image and last_image (fl2va)
                                    or references (ref2va: files, in the order the prompt names them), and a
                                    deadline; a form, or JSON with pictures in base64.  Returns the video; with n,
                                    n draws of it, draw i of seed + i, as a list: the prompt is read once.
    GET    /v1/videos/{id}          the video: its status and progress, a step at a time.
    GET    /v1/videos/{id}/content  its mp4, as it is made: a fragmented mp4, a clip at a time, that plays from its
                                    first bytes on.
    DELETE /v1/videos/{id}          cancels it (and the draws it was made with): its steps stop at the next one.

Everything a request may get wrong is refused when it is posted, before anything runs.  A video with a deadline
(seconds from now) is scheduled earliest deadline first, a step at a time, ahead of the ones without: it waits a
step behind the others, not a video.
"""

from __future__ import annotations

import asyncio
import base64
import io
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from . import front

REF2VA = "h3_ref"  # ref2va's transformer, as cesium.models.h3 names it
MAX_DRAWS = 8  # draws a request may ask for (cesium.models.h3.ROWS: as many as a batch takes side by side)


@dataclass
class Video:
    id: str
    prompt: str
    seconds: float
    size: str
    task: str
    steps: int
    created_at: int = field(default_factory=lambda: int(time.time()))
    status: str = "queued"  # queued | in_progress | completed | failed | cancelled
    done_steps: int = 0
    error: str | None = None
    chunks: list = field(default_factory=list)  # the mp4 so far, a clip's bytes each
    session: int | None = None
    stream: str = "decoder.av"  # its mp4's stream: a draw's own
    draws: int = 1  # how many were made with it, of one session
    finished: threading.Event = field(default_factory=threading.Event)
    more: threading.Condition = field(default_factory=threading.Condition)
    model = "MiniMaxAI/MiniMax-H3"  # every video's: not a field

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
            "progress": round(100 * min(1.0, self.done_steps / (self.steps * self.draws))),
            "created_at": self.created_at,
            "seconds": f"{self.seconds:.3f}",
            "size": self.size,
            "task": self.task,
        }
        if self.error:
            out["error"] = {"message": self.error}
        return out


class Videos:
    """An engine making MiniMax-H3 videos on its own thread, and the videos asked of it."""

    def __init__(self, engine, requests, steps: int, transformer: str = "h3"):
        from .engine import Clock

        self.engine, self.requests, self.steps, self.transformer = engine, requests, steps, transformer
        self.Clock = Clock
        self.videos: dict[str, Video] = {}
        self.by_session: dict[int, list[Video]] = {}  # a session's draws
        self.lock = threading.Lock()
        engine.on_batch.append(self._batch)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=engine.run, args=(self._stop,), name="cesium-videos", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10)

    def make(
        self,
        prompt: str,
        seconds: float | None = None,
        size: str | None = None,
        seed: int = 0,
        image=None,
        last_image=None,
        deadline: float | None = None,
        references: list | None = None,
        n: int = 1,
    ) -> list[Video]:
        """A video asked for, or `n` draws of it: resolved and checked (a ValueError says what is wrong), then
        opened, one session, a video a draw."""
        hw = None
        if size:
            w, _, h = size.lower().partition("x")
            hw = (int(h), int(w))
        task = "ref2va" if references else "fl2va" if image is not None or last_image is not None else "t2va"
        if (task == "ref2va") != (self.transformer == REF2VA):
            raise ValueError(
                "this server makes ref2va: give references"
                if task != "ref2va"
                else "this server makes t2va and fl2va; ref2va is served by `cesium serve --ref2va`"
            )
        if not 1 <= n <= MAX_DRAWS:
            raise ValueError(f"n is 1 to {MAX_DRAWS} draws, not {n}")
        from .pipeline import draw_names

        r = self.requests.make(prompt, seed, seconds, None, hw, image, last_image, references, draws=n)
        cv = r.canvas
        made = [
            Video(
                uuid.uuid4().hex,
                prompt,
                cv.seconds,
                f"{cv.width}x{cv.height}",
                task,
                self.steps,
                stream=f"decoder{d}.av",
                draws=n,
            )
            for d in draw_names(n)
        ]
        clocks = (
            {v.stream: self.Clock(time.monotonic() + deadline, 1.0) for v in made} if deadline is not None else None
        )
        with self.lock:
            session = r.open(self.engine, clocks=clocks, on_event=lambda e, vs=made: self._event(vs, e))
            for v in made:
                v.session = session
                self.videos[v.id] = v
            self.by_session[session] = made
        return made

    def cancel(self, video: Video) -> None:
        """A video's session stops, and with it every draw it was made with."""
        if not video.finished.is_set():
            self.engine.abort(video.session)
            for v in self.by_session.get(video.session, [video]):
                if not v.finished.is_set():
                    self._end(v, "cancelled")

    def _event(self, made: list[Video], e) -> None:
        if e.kind == "output":
            video = next(v for v in made if v.stream == e.stream)
            with video.more:
                video.chunks.append(e.data)
                video.more.notify_all()
        elif e.kind in ("finished", "failed"):
            for video in made:
                if e.kind == "failed":
                    video.error = str(e.reason)
                self._end(video, "completed" if e.kind == "finished" else "failed")

    @staticmethod
    def _end(video: Video, status: str) -> None:
        with video.more:
            video.status = status
            video.finished.set()
            video.more.notify_all()

    def _batch(self, stepper: str, sessions: list[int], seconds: float) -> None:
        """A batch landed: a step done for each of the transformer's videos in it; every step of every draw
        counts toward each of its session's videos."""
        if stepper != self.transformer:
            return
        with self.lock:
            for session in sessions:
                for v in self.by_session.get(session, ()):
                    if v.status in ("queued", "in_progress"):
                        v.status, v.done_steps = "in_progress", min(v.done_steps + 1, v.steps * v.draws)


@contextmanager
def serving(a) -> Iterator[tuple]:
    """MiniMax-H3 as `cesium serve` serves it, from its arguments: (the app, its engine).  t2va and fl2va, or with
    --ref2va ref2va, its own transformer; 5 to 15 seconds at any aspect the model takes.  Its pages are sized for
    the largest video; it warms at the most common one, five seconds of 16:9."""
    from .assembly import h3_engine  # the engine `cesium generate` makes its video on
    from .models import h3

    g = h3.Geometry.load(a.model)
    largest = g.largest()
    with h3_engine(a, g.canvas(), keyframes=True, largest=largest, ref2va=a.ref2va) as (engine, steppers):
        videos = Videos(
            engine, h3.Requests(a.model, largest), steppers[1].manifest.num_inference_steps, steppers[1].manifest.name
        )
        try:
            yield app(videos, a.api_key), engine
        finally:
            videos.close()


async def _picture(value):
    """A picture a client sent: an uploaded file, or base64 (a data URL or bare); None for none."""
    from PIL import Image

    if not value:
        return None
    if hasattr(value, "read"):
        return Image.open(io.BytesIO(await value.read()))
    return Image.open(io.BytesIO(base64.b64decode(value.split(",", 1)[-1])))


async def _reference(upload):
    """An uploaded reference file as diffusers' MiniMaxH3*Reference, its kind told by its name's extension."""
    import os
    import tempfile

    from .models import h3

    suffix = os.path.splitext(upload.filename or "")[1] or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix) as f:
        f.write(await upload.read())
        f.flush()
        return h3.reference(f.name)


def app(videos: Videos, api_key: str | None = None) -> Starlette:
    def missing(vid: str):
        return JSONResponse({"error": {"message": f"no video {vid}"}}, status_code=404)

    async def create(request: Request):
        try:
            form = request.headers.get("content-type", "").startswith(("multipart/", "application/x-www-form"))
            data = await request.form() if form else None
            body = dict(data) if form else await front.body(request)
            images = {k: await _picture(body.get(k)) for k in ("image", "last_image")}
            refs = [await _reference(f) for f in data.getlist("references")] if form else []
            if not body.get("prompt"):
                raise ValueError("a video needs a prompt")
            n = int(body.get("n", 1))
            made = videos.make(
                str(body["prompt"]),
                float(body["seconds"]) if body.get("seconds") else None,
                body.get("size") or None,
                int(body.get("seed", 0)),
                images["image"],
                images["last_image"],
                float(body["deadline"]) if body.get("deadline") else None,
                refs,
                n,
            )
        except (ValueError, KeyError, OSError) as e:
            return JSONResponse({"error": {"message": str(e)}}, status_code=400)
        if n == 1:
            return JSONResponse(made[0].json())
        return JSONResponse({"object": "list", "data": [v.json() for v in made]})

    async def retrieve(request: Request):
        video = videos.videos.get(request.path_params["id"])
        return missing(request.path_params["id"]) if video is None else JSONResponse(video.json())

    async def content(request: Request):
        video = videos.videos.get(request.path_params["id"])
        if video is None:
            return missing(request.path_params["id"])
        loop = asyncio.get_running_loop()
        first = await loop.run_in_executor(None, video.chunk, 0)
        if first is None or video.status in ("failed", "cancelled"):
            return JSONResponse({"error": {"message": f"video {video.id} is {video.status}"}}, status_code=409)

        async def chunks():
            yield first
            i = 1
            while (data := await loop.run_in_executor(None, video.chunk, i)) is not None:
                yield data
                i += 1

        return StreamingResponse(chunks(), media_type="video/mp4")

    async def delete(request: Request):
        video = videos.videos.get(request.path_params["id"])
        if video is None:
            return missing(request.path_params["id"])
        videos.cancel(video)
        return JSONResponse(video.json())

    async def models(_: Request):
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {
                        "id": Video.model,
                        "object": "model",
                        "owned_by": "cesium",
                        "pipelines": ["video"],
                        "inputs": ["text", "image"],
                        "voices": [],
                    }
                ],
            }
        )

    return front.app(
        videos.engine,
        [
            Route("/v1/models", models),
            Route("/v1/videos", create, methods=["POST"]),
            Route("/v1/videos/{id}", retrieve, methods=["GET"]),
            Route("/v1/videos/{id}", delete, methods=["DELETE"]),
            Route("/v1/videos/{id}/content", content, methods=["GET"]),
        ],
        api_key,
    )
