"""The playground: a cesium server tried from a browser, by a program that is not the server.

    python playground/app.py --api-base http://localhost:8000      # then open http://localhost:7860

It is a client like any other.  It serves the pages in `frontend/` and passes what they ask (`/v1/...`,
`/health`, the `/v1/realtime` WebSocket) to the server at `--api-base`, over HTTP, as a program on another
machine would.  Nothing here imports cesium, and nothing of it is in the wheel: what a page shows is what the
API gives a stranger.

Which page: the server is asked what it makes (`/v1/models`).  A full-duplex one gets the call
(`frontend/realtime.html`); every other gets `frontend/index.html`, which asks the same question and becomes a
conversation, one that answers aloud, speech, an image or a video.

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
from starlette.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket

FRONTEND = Path(__file__).parent / "frontend"
#: Headers that belong to one connection, not to the message: they are not passed on.
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
       "transfer-encoding", "upgrade", "host", "content-length"}


def create_app(api_base: str, client: httpx.AsyncClient | None = None) -> Starlette:
    """The playground of the server at `api_base`.  `client` is how that server is reached, when it is not over
    the network (a test's)."""
    api_base = api_base.rstrip("/")
    # No read timeout: an answer takes as long as it takes, and a video is minutes.
    http = client or httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10))

    def unreachable(err: Exception) -> str:
        return f"no cesium server answers at {api_base} ({type(err).__name__}: {err})"

    async def page(_: Request):
        made: list[str] = []
        try:
            made = (await http.get(f"{api_base}/v1/models")).json()["data"][0].get("pipelines") or []
        except Exception:  # no server yet: the page says so itself, and a reload asks again
            pass
        return FileResponse(FRONTEND / ("realtime.html" if "realtime" in made else "index.html"),
                            headers={"Cache-Control": "no-store"})

    async def forward(request: Request):
        """One request passed on and its answer passed back as it arrives: a stream stays a stream, and a
        browser that stops listening closes the request to the server too."""
        url = f"{api_base}{request.url.path}" + (f"?{request.url.query}" if request.url.query else "")
        headers = [(k, v) for k, v in request.headers.items() if k.lower() not in HOP]
        try:
            answer = await http.send(http.build_request(request.method, url, headers=headers, content=await request.body()),
                                     stream=True)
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
            server = await websockets.connect(url, compression=None, max_size=None)
        except Exception as err:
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

    methods = ["GET", "POST", "DELETE"]
    return Starlette(routes=[
        Route("/", page),
        WebSocketRoute("/v1/realtime", realtime),
        Route("/v1/{path:path}", forward, methods=methods),
        Route("/health", forward),
    ])


def main() -> None:
    p = argparse.ArgumentParser(description="The cesium playground: a server tried from a browser.")
    p.add_argument("--api-base", default=os.environ.get("CESIUM_API_BASE", "http://localhost:8000"),
                   help="the cesium server (default: $CESIUM_API_BASE, or http://localhost:8000)")
    p.add_argument("--host", default="127.0.0.1", help="the address the pages are served on")
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()
    if not a.api_base.startswith(("http://", "https://")):
        sys.exit(f"--api-base is a URL, like http://localhost:8000; got {a.api_base!r}")
    host = "localhost" if a.host in ("0.0.0.0", "::") else a.host
    print(f"\n  cesium playground\n\n  open     http://{host}:{a.port}\n  server   {a.api_base}\n", file=sys.stderr)
    uvicorn.run(create_app(a.api_base), host=a.host, port=a.port, log_level="warning", ws_per_message_deflate=False)


if __name__ == "__main__":
    main()
