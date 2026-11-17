"""The playground: a cesium server tried from a browser, by a program that is not the server.

    python playground/app.py --api-base http://localhost:8000      # then open http://localhost:7860

It is a client like any other.  It serves the pages in `frontend/` and passes what they ask (`/v1/...`,
`/health`, the `/v1/realtime` WebSocket) to the server at `--api-base`, over HTTP, as a program on another
machine would.  A call over WebRTC is set up through it (`POST /v1/realtime/calls`, passed on as any request
is) and then goes between the page and the server, around it.  Nothing here imports cesium, and nothing of it is in the wheel: what a page shows is what the
API gives a stranger.

There is one page.  It asks the server what it makes (`/v1/models`) and becomes that: a call for a full-duplex
model, a conversation, one that answers aloud, speech, an image or a video.  Beside it is the room (`room.py`):
the other sessions the server holds meanwhile, as many as the page asks for, opened here over the same API and
timed as they run.  `/playground/room` is the WebSocket the page hears of them on.

It needs `starlette`, `uvicorn`, `httpx` and `websockets` (`pip install -r playground/requirements.txt`; an
environment with cesium in it has them already).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import anyio
import httpx
import uvicorn
import websockets
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

sys.path.insert(0, str(Path(__file__).parent))  # a program, not a package: its other file is beside it
from room import Room, bearer

FRONTEND = Path(__file__).parent / "frontend"
#: Headers that belong to one connection, not to the message: they are not passed on.
HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}


class Pages(StaticFiles):
    """The pages, which a browser asks after every time it opens them (an answer of 304 when they have not
    changed): one that kept a module from before a change ran it against a server that had changed under it."""

    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


#: The STUN server a page finds its own public address through, for a call over WebRTC: without one, a server
#: reached through a TURN relay has no address of the page's to let through it.
STUN = "stun:stun.cloudflare.com:3478"


def create_app(
    api_base: str,
    client: httpx.AsyncClient | None = None,
    api_key: str | None = None,
    ice_servers: list[str] | None = None,
) -> Starlette:
    """The playground of the server at `api_base`.  `client` is how that server is reached, when it is not over
    the network (a test's).  `api_key`: the server's, if it asks for one; the pages never see it.  `ice_servers`:
    the STUN servers a page's call over WebRTC looks for its own address through (`STUN` unless said)."""
    api_base = api_base.rstrip("/")
    # No read timeout: an answer takes as long as it takes, and a video is minutes.
    http = client or httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10), headers=bearer(api_key))

    def unreachable(err: Exception) -> str:
        return f"no cesium server answers at {api_base} ({type(err).__name__}: {err})"

    room = Room(api_base, api_key)
    watching: set[WebSocket] = set()

    async def watch(ws: WebSocket):
        """A page watching the room: it is told how every session is doing ten times a second, and what the
        one it listens to makes as it is made (audio: a byte for the side, then PCM16); it says how many seats there are, whether the room runs, which session it listens to, and
        when all are to start over.  The
        room is the server's, so every page sees the same one, and it empties when the last page leaves."""
        await ws.accept()
        await room.describe(http)
        watching.add(ws)
        one = asyncio.Lock()  # a WebSocket takes one message at a time

        async def say(send, message) -> None:
            async with one:
                await send(message)

        async def tell():
            while True:
                await say(ws.send_text, json.dumps(room.snapshot()))
                await asyncio.sleep(0.1)

        async def relay():
            while True:
                side, piece = await room.listening.get()  # 0: the session listened to; 1: the call it talks to
                if isinstance(piece, bytes):
                    await say(ws.send_bytes, bytes([side]) + piece)
                else:
                    await say(ws.send_text, json.dumps({"text": piece, "side": side}))

        tasks = [asyncio.ensure_future(tell()), asyncio.ensure_future(relay())]
        try:
            while True:
                asked = json.loads(await ws.receive_text())
                if "want" in asked:
                    room.set(asked["want"])
                if "run" in asked:
                    room.run(asked["run"])
                if "listen" in asked:
                    room.listen(asked["listen"])
                if asked.get("again"):
                    room.again()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            for t in tasks:
                t.cancel()
            watching.discard(ws)
            if not watching:
                room.listen(None)
                room.run(False)
                room.set(0)

    async def forward(request: Request):
        """One request passed on and its answer passed back as it arrives: a stream stays a stream, and a
        browser that stops listening closes the request to the server too."""
        url = f"{api_base}{request.url.path}" + (f"?{request.url.query}" if request.url.query else "")
        headers = [(k, v) for k, v in request.headers.items() if k.lower() not in HOP]
        try:
            answer = await http.send(
                http.build_request(request.method, url, headers=headers, content=await request.body()), stream=True
            )
        except httpx.HTTPError as err:
            return JSONResponse({"error": {"message": unreachable(err), "type": "playground_error"}}, status_code=502)

        async def body():
            try:
                async for chunk in answer.aiter_raw():
                    yield chunk
            finally:
                with anyio.CancelScope(shield=True):
                    await answer.aclose()

        passed = {k: v for k, v in answer.headers.items() if k.lower() not in HOP - {"content-length"}}
        return StreamingResponse(body(), status_code=answer.status_code, headers=passed)

    async def realtime(ws: WebSocket):
        """A call: every message either side sends goes to the other, in order, untouched."""
        await ws.accept()
        url = "ws" + api_base[4:] + ws.url.path + (f"?{ws.url.query}" if ws.url.query else "")
        try:
            # No compression, as the server has none: what a call sends is PCM.
            keyed = {"additional_headers": bearer(api_key)} if api_key else {}
            server = await websockets.connect(url, compression=None, max_size=None, **keyed)
        except Exception as err:  # noqa: BLE001  (whatever kept it from the server is said to the page)
            await ws.send_text(json.dumps({"type": "error", "error": {"message": unreachable(err)}}))
            return await ws.close()

        async def down():
            try:
                async for message in server:
                    await (ws.send_text(message) if isinstance(message, str) else ws.send_bytes(message))
            except websockets.ConnectionClosed:
                pass
            try:
                await ws.close()
            except RuntimeError:  # the browser hung up first
                pass

        async def up():
            try:
                while True:
                    message = await ws.receive()
                    if message["type"] == "websocket.disconnect":
                        break
                    await server.send(message["text"] if message.get("text") is not None else message["bytes"])
            except websockets.ConnectionClosed:
                pass
            finally:
                await server.close()

        await asyncio.gather(down(), up())

    async def ice(_: Request) -> JSONResponse:
        """What a page's peer connection is configured with: the STUN servers it is to ask."""
        return JSONResponse([{"urls": url} for url in (ice_servers if ice_servers is not None else [STUN])])

    methods = ["GET", "POST", "DELETE"]
    return Starlette(
        routes=[
            WebSocketRoute("/v1/realtime", realtime),
            Route("/playground/ice", ice),
            Route("/v1/{path:path}", forward, methods=methods),
            Route("/health", forward),
            WebSocketRoute("/playground/room", watch),
            Mount("/", Pages(directory=FRONTEND, html=True)),
        ]
    )


def main() -> None:
    p = argparse.ArgumentParser(description="The cesium playground: a server tried from a browser.")
    p.add_argument(
        "--api-base",
        default=os.environ.get("CESIUM_API_BASE", "http://localhost:8000"),
        help="the cesium server (default: $CESIUM_API_BASE, or http://localhost:8000)",
    )
    p.add_argument(
        "--api-key",
        default=os.environ.get("CESIUM_API_KEY"),
        help="the server's key, if it asks for one (cesium serve --api-key): $CESIUM_API_KEY unless said",
    )
    p.add_argument(
        "--ice-server",
        action="append",
        metavar="URL",
        help=f"a STUN server a page's call over WebRTC finds its public address through; may be given again "
        f"(default: {STUN})",
    )
    p.add_argument("--host", default="127.0.0.1", help="the address the pages are served on")
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()
    if not a.api_base.startswith(("http://", "https://")):
        sys.exit(f"--api-base is a URL, like http://localhost:8000; got {a.api_base!r}")
    host = "localhost" if a.host in ("0.0.0.0", "::") else a.host
    print(f"\n  cesium playground\n\n  open     http://{host}:{a.port}\n  server   {a.api_base}\n", file=sys.stderr)
    uvicorn.run(
        create_app(a.api_base, api_key=a.api_key, ice_servers=a.ice_server),
        host=a.host,
        port=a.port,
        log_level="warning",
        ws_per_message_deflate=False,
    )


if __name__ == "__main__":
    main()
