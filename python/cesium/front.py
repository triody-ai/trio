"""The front of a server: what every one has, whatever it serves.

A server makes text, speech, pictures, calls or videos, and each of those has its endpoints (server.py,
videos.py).  Between the engine behind them and the layers outside it (a gateway, a load balancer, whoever
restarts the process) stands the same thing every time, and it is here: what a session refused at the door
is told, the two questions a process is asked from outside, whether it is alive and whether it takes
sessions, and how it leaves.
"""

from __future__ import annotations

import asyncio
import sys
import time

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .engine import Engine, Refused

#: The door's reasons (`Engine.open`), as said to whoever it refused.  None is the client's doing: the answer
#: to each is another server, or this one a little later.
REFUSALS = {
    "closing": "the server is shutting down and opens no more sessions",
    "broken": "the server's engine has stopped",
    "sessions": "the server holds as many sessions as it was told to, and all are taken (cesium serve --sessions)",
    "memory": "the server has no memory for another session beside the ones that are open",
    "late": "with another session the ones that are open would be late",
}


def refusal(why: str) -> dict:
    """One of the door's reasons, as OpenAI's error object: `code` is the reason in a word, for a program;
    `message` the same for a person."""
    return {"message": REFUSALS[why], "type": "server_error", "code": why}


async def _refused(_: Request, refused: Refused) -> JSONResponse:
    # 503, as vLLM and SGLang answer a full queue: the client, or the balancer before it, tries another server.
    return JSONResponse({"error": refusal(refused.args[0])}, status_code=503)


def app(engine: Engine, routes: list) -> Starlette:
    """The app a server is: its own `routes`, and what every server has.

    `GET /health`: whether the process is worth keeping.  200 while the engine runs; 503, and why, once it
    cannot go on, and then nothing will mend it but a new process (a liveness probe).
    `GET /ready`: whether the door is open.  200 while a session that came now might be let in; 503 when none
    would be, whoever came: the server is full, or leaving, or broken.  A balancer sends new sessions elsewhere
    meanwhile (a readiness probe), and the ones that are open are not its concern.  It is the door seen from
    outside and promises no more than the door does: a call may still be refused for its memory or its time.
    """

    async def health(_: Request) -> JSONResponse:
        if engine.broken:
            return JSONResponse({"status": "broken", "reason": engine.broken}, status_code=503)
        return JSONResponse({"status": "ok", "sessions": len(engine)})

    async def ready(_: Request) -> JSONResponse:
        room = engine.room()
        status = "broken" if engine.broken else "closing" if engine.closing else "full" if room == 0 else "ready"
        return JSONResponse({"status": status, "sessions": len(engine), "room": room},
                            status_code=200 if status == "ready" else 503)

    return Starlette(routes=[Route("/health", health), Route("/ready", ready), *routes],
                     exception_handlers={Refused: _refused})


#: Seconds a server that is going gives what is still being written, once it has waited for its sessions.
GRACE = 2.0


class Leaving(uvicorn.Server):
    """uvicorn, leaving as a server of sessions leaves.

    Told to go (SIGTERM, SIGINT), uvicorn stops at once: a call is a socket to it, and it closes sockets.  A
    session is not over because the process was asked to stop, so this one shuts the door first, and waits:
    the engine opens nothing more (`Engine.shut`: a refusal says "closing", and /ready is a 503, so a balancer
    sends no one), every call is told how long it has (`app.state.closing`, if the app has one: seconds, then
    0.0 when they are up), and the sessions that are open run to their end.  When the last has ended, or after
    `timeout` seconds, uvicorn goes as it always did.  Told twice, it goes now.

    An engine that is broken leaves the same way without the wait: no session of its will ever end.
    """

    def __init__(self, config: uvicorn.Config, engine: Engine, timeout: float):
        super().__init__(config)
        self.engine, self.timeout = engine, timeout
        self.asked = False
        self.leaving: asyncio.Task | None = None

    def handle_exit(self, sig, frame) -> None:
        if self.asked:
            super().handle_exit(sig, frame)
        self.asked = True

    async def on_tick(self, counter: int) -> bool:
        # uvicorn looks ten times a second whether it was told to go; so does this, and whether the engine broke.
        if (self.asked or self.engine.broken) and self.leaving is None:
            self.leaving = asyncio.ensure_future(self.leave())
        return await super().on_tick(counter)

    async def leave(self) -> None:
        engine, tell = self.engine, getattr(self.config.app.state, "closing", lambda seconds: None)
        engine.shut()
        left = 0.0 if engine.broken else self.timeout
        print(f"cesium: leaving: {engine.broken}" if engine.broken else
              f"cesium: leaving: {len(engine)} sessions open, {left:g} s for them to end", file=sys.stderr)
        if left:
            tell(left)
        until = time.monotonic() + left
        while len(engine) and not engine.broken and time.monotonic() < until:
            await asyncio.sleep(0.05)
        tell(0.0)
        self.should_exit = True


def serve(app: Starlette, engine: Engine, host: str, port: int, shutdown_timeout: float = 30.0) -> None:
    """Serve `app` until the process is told to go or its engine breaks, and leave as `Leaving` does.  A server
    whose engine broke ends with a status that is not 0, and says why: whoever restarts processes restarts it."""
    # No compression on WebSockets: what a call sends is PCM, which deflate spends a core on for nothing.
    config = uvicorn.Config(app, host=host, port=port, log_level="info", ws_per_message_deflate=False,
                            timeout_graceful_shutdown=GRACE)
    Leaving(config, engine, shutdown_timeout).run()
    if engine.broken:
        raise SystemExit(f"cesium: {engine.broken}")
