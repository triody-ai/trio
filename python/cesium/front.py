"""The front of a server: what every one has, whatever it serves.

A server makes text, speech, pictures, calls or videos, and each of those has its endpoints (api.py,
calls.py, videos.py).  Between the engine behind them and the layers outside it (a gateway, a load balancer, whoever
restarts the process) stands the same thing every time, and it is here: what a session refused at the door
is told, the two questions a process is asked from outside, whether it is alive and whether it takes
sessions, what it has to show for itself, and how it leaves.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import sys
import time
import uuid
from contextvars import ContextVar

import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse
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


def refuse(message: str, status: int = 400) -> JSONResponse:
    """A request refused for what it asked, in OpenAI's shape: its clients show the message."""
    return JSONResponse({"error": {"message": message, "type": "invalid_request_error"}}, status_code=status)


class Invalid(ValueError):
    """What a request asked cannot be done as it was asked: a 400, with why."""


async def body(request: Request) -> dict:
    """A request's JSON object.  A body that is not one is the client's mistake, and is told so: `Invalid`."""
    try:
        said = await request.json()
    except ValueError:
        raise Invalid("the body is not JSON") from None
    if not isinstance(said, dict):
        raise Invalid("the body is a JSON object")
    return said


async def _invalid(_: Request, invalid: Invalid) -> JSONResponse:
    return refuse(str(invalid))


async def _refused(_: Request, refused: Refused) -> JSONResponse:
    # 503, as vLLM and SGLang answer a full queue: the client, or the balancer before it, tries another server.
    return JSONResponse({"error": refusal(refused.args[0])}, status_code=503)


#: The request being answered, by name: its client's (the X-Request-Id it sent) or one given it here.  What a
#: request's sessions are logged under, and what its answer carries back.
request: ContextVar[str | None] = ContextVar("request", default=None)


class _Named:
    """Every request has a name, so that what a client saw and what the server wrote down can be put together:
    the X-Request-Id it came with, or one made for it, is the request's (`request`) and goes back on its answer."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        name = dict(scope["headers"]).get(b"x-request-id", b"").decode("latin-1") or uuid.uuid4().hex
        request.set(name)

        async def named(message) -> None:
            if message["type"] in ("http.response.start", "websocket.accept"):
                message = {
                    **message,
                    "headers": [*message.get("headers", []), (b"x-request-id", name.encode("latin-1"))],
                }
            await send(message)

        await self.app(scope, receive, named)


async def hang_up(receive, send, reason: str) -> None:
    """A socket that is not to be a call is taken up and closed at once, with 1008 and why.  Closed before it
    is taken up it is an HTTP 403 with no body: a client is told nothing, and a browser cannot tell it from a
    server that is not there."""
    await receive()
    await send({"type": "websocket.accept"})
    await send({"type": "websocket.close", "code": 1008, "reason": reason})


class _Keyed:
    """One key for the whole server, as vLLM and SGLang have one: what is under /v1 is asked for with it
    (`Authorization: Bearer <key>`), or is a 401; a call's socket is hung up on with the reason (`hang_up`).  The probes
    and the metrics are not under /v1 and ask for none: what watches a server is not what uses it.

    It is a lock on a door that is not on the open internet.  Who may come in, how often, and what each may do
    there are a gateway's to say, which knows who is asking."""

    def __init__(self, app, key: str):
        self.app, self.asked = app, f"Bearer {key}".encode()

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] in ("http", "websocket") and scope["path"].startswith("/v1/"):
            if not secrets.compare_digest(dict(scope["headers"]).get(b"authorization", b""), self.asked):
                if scope["type"] == "websocket":
                    return await hang_up(receive, send, "this server asks for its key: Authorization: Bearer <key>")
                denied = JSONResponse(
                    {
                        "error": {
                            "message": "this server asks for its key: Authorization: Bearer <key>",
                            "type": "invalid_request_error",
                            "code": "invalid_api_key",
                        }
                    },
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
                return await denied(scope, receive, send)
        await self.app(scope, receive, send)


def exposition(counts: dict) -> str:
    """`Engine.counts()` as Prometheus reads it.  One number is what a server is for, and the one to alarm
    on: `cesium:positions_late_total`, what it handed over after its time.  The rest say why."""
    lines: list[str] = []

    def label(**labels) -> str:
        return "{" + ",".join(f"{k}={json.dumps(str(v))}" for k, v in labels.items()) + "}"  # quoted as JSON quotes

    def metric(name: str, kind: str, says: str, samples: list[tuple[str, float]]) -> None:
        lines.extend([f"# HELP cesium:{name} {says}", f"# TYPE cesium:{name} {kind}"])
        lines.extend(f"cesium:{name}{labels} {value}" for labels, value in samples)

    def histogram(name: str, says: str, by: str, each: dict, key: str) -> None:
        lines.extend([f"# HELP cesium:{name} {says}", f"# TYPE cesium:{name} histogram"])
        for who, counted in each.items():
            h, under = counted[key], 0
            for bound, n in zip([*h["bounds"], "+Inf"], h["counts"]):
                under += n
                lines.append(f"cesium:{name}_bucket{label(**{by: who}, le=bound)} {under}")
            lines.extend(
                [
                    f"cesium:{name}_sum{label(**{by: who})} {h['sum']}",
                    f"cesium:{name}_count{label(**{by: who})} {under}",
                ]
            )

    streams, steppers = counts["streams"], counts["steppers"]
    metric("sessions", "gauge", "Sessions open now.", [("", counts["sessions"])])
    if counts["room"] is not None:
        metric(
            "sessions_free",
            "gauge",
            "Sessions the door would still let in by their number: what to scale on.",
            [("", counts["room"])],
        )
    metric("sessions_opened_total", "counter", "Sessions the door let in.", [("", counts["opened"])])
    metric(
        "sessions_refused_total",
        "counter",
        "Sessions the door did not let in, by its reason.",
        [(label(reason=why), n) for why, n in counts["refused"].items()],
    )
    metric(
        "sessions_closed_total",
        "counter",
        "Sessions over, by how they ended.",
        [(label(how=how), n) for how, n in counts["closed"].items()],
    )
    metric(
        "positions_total",
        "counter",
        "Elements handed over, by the stream a client reads them on.",
        [(label(stream=name), s["positions"]) for name, s in streams.items()],
    )
    metric(
        "positions_late_total",
        "counter",
        "Elements handed over after their time by their stream's clock.",
        [(label(stream=name), s["late"]) for name, s in streams.items()],
    )
    histogram(
        "lateness_seconds",
        "How long after its time an element was handed over: 0 for one on time.",
        "stream",
        streams,
        "lateness",
    )
    histogram(
        "first_position_seconds",
        "From a session's opening to its first element on a stream.",
        "stream",
        streams,
        "first",
    )
    histogram("step_seconds", "What a batch took.", "stepper", steppers, "seconds")
    histogram("batch_size", "Steps in a batch.", "stepper", steppers, "rows")
    metric(
        "preemptions_total",
        "counter",
        "Running sessions whose pages were taken for an older one.",
        [("", counts["preemptions"])],
    )
    metric(
        "arena_bytes",
        "gauge",
        "A device's arena.",
        [(label(device=d), size) for d, (size, _) in counts["devices"].items()],
    )
    metric(
        "arena_used_bytes",
        "gauge",
        "What of a device's arena is held: weights, and the sessions' pages.",
        [(label(device=d), size - free) for d, (size, free) in counts["devices"].items()],
    )
    return "\n".join(lines) + "\n"


def app(engine: Engine, routes: list, api_key: str | None = None) -> Starlette:
    """The app a server is: its own `routes`, and what every server has.  With `api_key`, what is under /v1
    asks for it (`_Keyed`).

    `GET /health`: whether the process is worth keeping.  200 while the engine runs; 503, and why, once it
    cannot go on, and then nothing will mend it but a new process (a liveness probe).
    `GET /ready`: whether the door is open.  200 while a session that came now might be let in; 503 when none
    would be, whoever came: the server is full, or leaving, or broken.  A balancer sends new sessions elsewhere
    meanwhile (a readiness probe), and the ones that are open are not its concern.  It is the door seen from
    outside and promises no more than the door does: a call may still be refused for its memory or its time.
    `GET /metrics`: what the engine has seen (`exposition`), for Prometheus.  It is counted where the
    scheduler already is and read here in one call: a scrape costs the sessions nothing.
    """

    async def health(_: Request) -> JSONResponse:
        if engine.broken:
            return JSONResponse({"status": "broken", "reason": engine.broken}, status_code=503)
        return JSONResponse({"status": "ok", "sessions": len(engine)})

    async def ready(_: Request) -> JSONResponse:
        room = engine.room()
        status = "broken" if engine.broken else "closing" if engine.closing else "full" if room == 0 else "ready"
        return JSONResponse(
            {"status": status, "sessions": len(engine), "room": room}, status_code=200 if status == "ready" else 503
        )

    async def metrics(_: Request) -> PlainTextResponse:
        return PlainTextResponse(exposition(engine.counts()), media_type="text/plain; version=0.0.4; charset=utf-8")

    return Starlette(
        routes=[Route("/health", health), Route("/ready", ready), Route("/metrics", metrics), *routes],
        exception_handlers={Refused: _refused, Invalid: _invalid},
        middleware=[Middleware(_Named), *([Middleware(_Keyed, key=api_key)] if api_key else [])],
    )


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
        print(
            f"cesium: leaving: {engine.broken}"
            if engine.broken
            else f"cesium: leaving: {len(engine)} sessions open, {left:g} s for them to end",
            file=sys.stderr,
        )
        try:
            if left:
                tell(left)
            until = time.monotonic() + left
            while len(engine) and not engine.broken and time.monotonic() < until:
                await asyncio.sleep(0.05)
            tell(0.0)
        finally:
            self.should_exit = True  # whatever went wrong in the telling, a server told to go goes


def serve(
    app: Starlette,
    engine: Engine,
    host: str,
    port: int,
    shutdown_timeout: float = 30.0,
    ssl_keyfile: str | None = None,
    ssl_certfile: str | None = None,
) -> None:
    """Serve `app` until the process is told to go or its engine breaks, and leave as `Leaving` does.  A server
    whose engine broke ends with a status that is not 0, and says why: whoever restarts processes restarts it.
    With `ssl_keyfile` and `ssl_certfile`, over TLS."""
    # A line a session, as each is let go of, beside the line a request uvicorn writes.
    sessions = logging.getLogger("cesium.sessions")
    if not sessions.handlers:
        sessions.addHandler(logging.StreamHandler(sys.stderr))
    sessions.setLevel(logging.INFO)
    # No compression on WebSockets: what a call sends is PCM, which deflate spends a core on for nothing.
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="info",
        ws_per_message_deflate=False,
        timeout_graceful_shutdown=GRACE,
        ssl_keyfile=ssl_keyfile,
        ssl_certfile=ssl_certfile,
    )
    Leaving(config, engine, shutdown_timeout).run()
    if engine.broken:
        raise SystemExit(f"cesium: {engine.broken}")
