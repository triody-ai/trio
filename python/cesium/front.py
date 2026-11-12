"""The front of a server: what every one has, whatever it serves.

A server makes text, speech, pictures, calls or videos, and each of those has its endpoints (server.py,
videos.py).  Between the engine behind them and the layers outside it (a gateway, a load balancer, whoever
restarts the process) stands the same thing every time, and it is here: what a session refused at the door
is told, and the two questions a process is asked from outside, whether it is alive and whether it takes
sessions.
"""

from __future__ import annotations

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


def refusal(refused: Refused) -> dict:
    """What the door said, as OpenAI's error object: `code` is the reason in a word, for a program; `message`
    the same for a person."""
    why = refused.args[0]
    return {"message": REFUSALS[why], "type": "server_error", "code": why}


async def _refused(_: Request, refused: Refused) -> JSONResponse:
    # 503, as vLLM and SGLang answer a full queue: the client, or the balancer before it, tries another server.
    return JSONResponse({"error": refusal(refused)}, status_code=503)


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
