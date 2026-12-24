"""One GPU, one live stream. The page can also run locally with a forwarded model port."""

import argparse
import asyncio
import io
import struct
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import WSMsgType, web
from PIL import Image

ROOT = Path(__file__).resolve().parent
VIDEO_END = "[Video ended]"
ANSWER_AT_END = VIDEO_END + " Please answer the opening question now."
SYSTEM = (
    "You are watching a live video. Follow the user's request. Output <|silence|> while waiting. "
    "Answer follow-up questions briefly. [Video ended] is a playback event."
)


def load(checkpoint):
    from trio_engine.moss import MossVL, Stream

    # 40 seconds at 30 FPS: 60 merged patches plus one separator per frame.
    # Include timestamp tokens and leave text space for commentary and follow-ups.
    stream = Stream(MossVL.load(checkpoint, text=24576, vision=76800))
    # Capture common graph shapes outside the viewer's session.
    try:
        stream.start(SYSTEM, "Watch silently.")
        # Timestamp strings grow at 10, 100 and 1000. Each length can
        # trigger a separate CUDA graph capture during real playback.
        image = Image.new("RGB", (320, 192))
        for timestamp in (0, 10, 100, 1000):
            stream.step(image, timestamp=timestamp)
        step(stream, dict(type="end", text=ANSWER_AT_END, answer=True), listen=False)
        stream.step()  # First text decode, even when the warm-up preferred silence.
    finally:
        stream.close()
    return stream


def step(stream, event, listen):
    start = time.perf_counter()
    if event is None:
        token = stream.step()
    elif event["type"] == "start":
        system = (
            "You watch a live video. Stay silent unless the requested event happens." if event.get("lights") else SYSTEM
        )
        token = stream.start(system, event["text"])
    elif event["type"] == "frame":
        with Image.open(io.BytesIO(event["jpeg"]), formats=["JPEG"]) as image:
            if image.size != (320, 192):
                raise ValueError("Expected a 320 × 192 frame")
            token = stream.step(image, timestamp=event["time"])
    else:
        token = stream.step(prompt=event["text"])
    if listen:
        # Turn-taking only. Commit a silence token instead of starting an
        # unsolicited utterance. Never substitute an answer or alter a frame.
        token = stream.model.pending = stream.model.silence
    elif event and event.get("answer") and token == stream.model.silence:
        # Reply at end requests an explicit speaking turn. This is a control
        # token only. The checkpoint still generates every word of the reply.
        token = stream.model.pending = stream.model.tokenizer.convert_tokens_to_ids("<|response|>")
    return token, round((time.perf_counter() - start) * 1000, 2)


def parse(msg):
    if msg.type == WSMsgType.BINARY:
        seq, timestamp = struct.unpack_from(">Id", msg.data)
        return dict(type="frame", id=seq, time=timestamp, jpeg=msg.data[12:])
    data = msg.json()
    kind = data["type"]
    if kind == "end":
        return dict(type=kind, text=VIDEO_END)
    if kind not in ("start", "ask") or not 0 < len(data["text"].strip()) <= 1000:
        raise ValueError("Send a prompt of 1–1000 characters")
    event = dict(type=kind, text=data["text"].strip())
    if kind == "start":
        mode = data.get("timeMode", "media")
        if mode not in ("media", "index"):
            raise ValueError("Unknown model time mode")
        event.update(
            lights=data.get("lights") is True,
            wait=data.get("wait") is True,
            timeMode=mode,
            commentary=data.get("commentary") is True,
        )
    return event


async def session(ws, stream, call):
    queue = deque()
    awake = asyncio.Event()

    async def receive():
        try:
            async for msg in ws:
                event = parse(msg)
                # Bound staleness, without moving a question ahead of an earlier frame.
                if event["type"] == "frame" and len(queue) >= 4 and queue[-1]["type"] == "frame":
                    await ws.send_json(dict(type="drop", id=queue.pop()["id"]))
                if len(queue) >= 24:
                    raise ValueError("Too many pending messages")
                queue.append(event)
                awake.set()
        finally:
            awake.set()

    opening = parse(await ws.receive(timeout=15))
    if opening["type"] != "start":
        raise ValueError("Send an opening prompt first")
    queue.append(opening)
    reader = asyncio.create_task(receive())
    ids = []
    turn = 0
    turn_frame = None
    frame_number = 0
    next_comment = 0.0
    try:
        while not reader.done():
            if not queue and not ids:
                awake.clear()
                await asyncio.wait_for(awake.wait(), timeout=180)
                continue
            # Finish a short phrase before changing the visual context. Interleaving a
            # frame between every two tokens at 26 Hz can repeatedly restart a word.
            decode = ids and len(ids) % 16 and queue and queue[0]["type"] == "frame"
            event = queue.popleft() if queue and not decode else None
            frame_time = event["time"] if event and event["type"] == "frame" else None
            if frame_time is not None and opening["timeMode"] == "index":
                # Number only frames about to enter the model, after any queue drops.
                frame_number += 1
                event["time"] = frame_number
            if event and event["type"] == "end" and opening["wait"]:
                event["text"] = ANSWER_AT_END
                event["answer"] = True
            if event and event["type"] in ("ask", "start", "end"):
                ids.clear()
            # Pace spontaneous comments on the playback clock, never user questions.
            idle_frame = frame_time is not None and not ids
            listen = (event is not None and event["type"] == "start" and opening["wait"]) or (
                idle_frame and (opening["wait"] or frame_time < next_comment)
            )
            token, ms = await call(step, stream, event, listen)
            if idle_frame and opening["commentary"] and token != stream.model.silence:
                next_comment = frame_time + 2.5
            if event:
                await ws.send_json(dict(type=event["type"], id=event.get("id"), ms=ms))
            if token == stream.model.silence:
                ids.clear()
            else:
                if not ids:
                    turn += 1
                    turn_frame = event.get("id") if event else None
                ids.append(token)
                if len(ids) > 512:
                    raise ValueError("Reply limit reached. Start a new session.")
                text = stream.model.tokenizer.decode(ids, skip_special_tokens=True).rstrip("\ufffd")
                if text:
                    await ws.send_json(dict(type="reply", turn=turn, text=text, frame=turn_frame))
        await reader
    finally:
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)


def application(checkpoint, model_port):
    pool = ThreadPoolExecutor(max_workers=1)
    stream = None
    busy = False

    async def call(fn, *args):
        return await asyncio.get_running_loop().run_in_executor(pool, fn, *args)

    async def startup(app):
        nonlocal stream
        if checkpoint:
            stream = await call(load, checkpoint)

    async def cleanup(app):
        pool.shutdown()

    async def live(request):
        nonlocal busy
        origin = urlsplit(request.headers.get("Origin", ""))
        if origin.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(max_msg_size=128 * 1024, heartbeat=25)
        await ws.prepare(request)
        if stream is None or busy:
            await ws.send_json(dict(type="error", text="Model busy." if busy else "Model offline."))
            await ws.close()
            return ws
        busy = True
        try:
            await session(ws, stream, call)
        except ConnectionError:
            pass
        except (
            TimeoutError,
            asyncio.TimeoutError,
            ValueError,
            RuntimeError,
            OverflowError,
            OSError,
            KeyError,
            TypeError,
            AttributeError,
            struct.error,
        ) as exc:
            if not ws.closed:
                await ws.send_json(dict(type="error", text=str(exc) or "Session expired."))
        finally:
            await call(stream.close)
            busy = False
            await ws.close()
        return ws

    async def asset(request):
        name = request.match_info["file"] or "index.html"
        if name not in {
            "index.html",
            "live.js",
            "brand.js",
            "style.css",
            "lights.html",
            "lights.css",
            "lights.js",
            "results.js",
            "starts.json",
            "grid.wav",
            "cups.mp4",
            "reveal.mp4",
            "durant.mp4",
        }:
            raise web.HTTPNotFound()
        return web.FileResponse(ROOT / name)

    async def config(request):
        return web.json_response(
            dict(
                port=model_port,
                model=stream is not None,
                cases=[s for s in ("cups", "durant") if (ROOT / f"{s}.mp4").is_file()],
            )
        )

    app = web.Application()
    app.on_startup.append(startup)
    app.on_cleanup.append(cleanup)
    app.router.add_get("/live", live)
    app.router.add_get("/config", config)
    app.router.add_get("/{file:.*}", asset)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", help="Trusted local checkpoint. Omit for a separate frontend.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model-port", type=int, help="Forwarded localhost WebSocket port")
    args = parser.parse_args()
    web.run_app(application(args.checkpoint, args.model_port), host="127.0.0.1", port=args.port)
