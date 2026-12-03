"""What every server has, whatever it serves (cesium/front.py), over an engine whose steppers do no math."""

import asyncio
import re
import shutil
import signal
import socket
import ssl
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import replace

import httpx
import pytest
import torch
import uvicorn
from starlette.responses import JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from cesium import front, pipeline
from cesium.engine import Clock, Engine, Refused
from cesium.recipe import START
from cesium.stepper import Binding, Manifest, Stepper

MB = 1 << 20
#: Seconds a thread is waited for before it is taken never to end: so that a hang fails, and says nothing else.
HANG = 60.0


class Counter(Stepper):
    """Autoregressive: the next token is the last token plus one."""

    manifest = Manifest(
        name="count",
        autoregressive=True,
        max_num_batched_tokens=8,
        max_batch_size=4,
        kv_page_bytes=1024,
        tokens_per_page=4,
    )

    def bind(self, binding: Binding) -> None:
        self.kv = binding.arena.pages(binding.kv_class, (4, 256), torch.uint8)

    def step(self, steps):
        return [r.tokens[-1] + 1 if r.sample else None for r in steps]


class Liar(Counter):
    """A stepper that answers for fewer steps than it was given: the engine's own books no longer add up."""

    def step(self, steps):
        return []


def served(stepper: Stepper, sessions: int | None = None) -> tuple[Engine, TestClient]:
    engine = Engine(replace(START, sessions=sessions), "cpu", memory=8 * MB)
    engine.add(stepper)
    return engine, TestClient(front.app(engine, []))


def knock(engine: Engine, max_new: int = 2) -> int:
    return engine.open(pipeline.llm("count"), {"count": ("tokens", [1, 2])}, {"count": {"max_new": max_new, "eos": []}})


def samples(text: str) -> dict[str, float]:
    """What a scrape said: every sample by its name and labels, as written."""
    lines = text.splitlines()
    said = [line for line in lines if not line.startswith("#")]
    assert all(re.fullmatch(r'cesium:[a-z_]+(\{[a-z]+="[^"]*"(,[a-z]+="[^"]*")*\})? \S+', line) for line in said), text
    # Every metric says what it is and what kind, once, before its samples.
    names = {line.split("{")[0].split(" ")[0] for line in said}
    kinds = dict(line.split()[2:4] for line in lines if line.startswith("# TYPE"))
    helped = {line.split()[2] for line in lines if line.startswith("# HELP")}
    assert set(kinds) == helped
    assert all(any(name in (k, f"{k}_bucket", f"{k}_sum", f"{k}_count") for k in kinds) for name in names)
    return {name: float(value) for name, value in (line.rsplit(" ", 1) for line in said)}


def test_metrics_say_what_the_engine_has_seen():
    engine, client = served(Counter(), sessions=2)
    now = time.monotonic()

    def ask(due: float | None = None) -> int:
        """An answer of three tokens; with `due`, to a listener whose first is due then, ten a second."""
        clocks = {"count.text": Clock(due, 10.0)} if due is not None else None
        return engine.open(
            pipeline.llm("count"), {"count": ("tokens", [1, 2])}, {"count": {"max_new": 3, "eos": []}}, clocks
        )

    ask(now + 60)  # a listener a minute away: every token on time
    ask(now - 10)  # one whose time passed ten seconds ago: every token late, by more than the last bound
    with pytest.raises(Refused):
        ask()
    while engine.step():
        pass
    scrape = client.get("/metrics")
    assert scrape.headers["content-type"].startswith("text/plain; version=0.0.4")
    m = samples(scrape.text)
    assert (m["cesium:sessions"], m["cesium:sessions_free"], m["cesium:sessions_opened_total"]) == (0, 2, 2)
    assert m['cesium:sessions_refused_total{reason="sessions"}'] == 1
    assert m['cesium:sessions_refused_total{reason="late"}'] == 0  # every reason is there from the start, at 0
    assert m['cesium:sessions_closed_total{how="finished"}'] == 2
    # The one number: of six tokens handed over, three came after their time.
    assert m['cesium:positions_total{stream="count.text"}'] == 6
    assert m['cesium:positions_late_total{stream="count.text"}'] == 3
    # On time is 0, the first bucket; ten seconds late is under no bound but the last, which has none; a bucket
    # holds all under it.
    assert m['cesium:lateness_seconds_bucket{stream="count.text",le="0.0"}'] == 3
    assert m['cesium:lateness_seconds_bucket{stream="count.text",le="2.56"}'] == 3
    assert (
        m['cesium:lateness_seconds_bucket{stream="count.text",le="+Inf"}']
        == m['cesium:lateness_seconds_count{stream="count.text"}']
        == 6
    )
    assert m['cesium:first_position_seconds_count{stream="count.text"}'] == 2
    # Three batches of the two answers' rows.
    assert m['cesium:step_seconds_count{stepper="count"}'] == m['cesium:batch_size_count{stepper="count"}'] == 3
    assert m['cesium:batch_size_sum{stepper="count"}'] == 6
    assert m['cesium:arena_bytes{device="cpu"}'] == 8 * MB >= m['cesium:arena_used_bytes{device="cpu"}'] >= 0
    assert m["cesium:preemptions_total"] == 0
    # A session ended from outside is counted over by the word it was ended with.
    engine.abort(ask(), "idle")
    assert samples(client.get("/metrics").text)['cesium:sessions_closed_total{how="idle"}'] == 1


def test_a_server_with_no_bound_exports_no_room():
    _, client = served(Counter())
    assert "cesium:sessions_free" not in samples(client.get("/metrics").text)


def test_ready_is_the_door_seen_from_outside():
    engine, client = served(Counter(), sessions=1)
    assert client.get("/health").json() == {"status": "ok", "sessions": 0}
    assert client.get("/ready").json() == {"status": "ready", "sessions": 0, "room": 1}
    session = knock(engine)
    # Full: alive, and not to be sent anyone.  The session that is open is nobody's concern but its own.
    assert client.get("/health").status_code == 200
    r = client.get("/ready")
    assert (r.status_code, r.json()) == (503, {"status": "full", "sessions": 1, "room": 0})
    engine.abort(session)
    assert client.get("/ready").status_code == 200
    # Leaving: the door has shut for good, and what is open runs out.
    session = knock(engine)
    engine.shut()
    r = client.get("/ready")
    assert (r.status_code, r.json()) == (503, {"status": "closing", "sessions": 1, "room": 0})
    assert client.get("/health").json() == {"status": "ok", "sessions": 1}


def test_a_server_that_holds_as_many_as_come_is_ready_while_it_runs():
    engine, client = served(Counter())
    for _ in range(3):
        knock(engine)
    assert client.get("/ready").json() == {"status": "ready", "sessions": 3, "room": None}


@pytest.mark.filterwarnings(
    "ignore::pytest.PytestUnhandledThreadExceptionWarning"
)  # the loop's death, which is the test
def test_an_engine_whose_loop_died_says_so_and_opens_nothing():
    """The worst a server can do is die and go on answering.  The loop's death is the engine's state from then
    on: /health is a 503 that says why, the door refuses, and whoever restarts processes has something to see."""
    engine, client = served(Liar())
    stop = threading.Event()
    loop = threading.Thread(target=engine.run, args=(stop,), daemon=True)
    loop.start()
    assert client.get("/health").status_code == 200
    knock(engine)
    loop.join(HANG)
    assert not loop.is_alive() and engine.broken.startswith("the engine's loop died: ")
    r = client.get("/health")
    assert (r.status_code, r.json()) == (503, {"status": "broken", "reason": engine.broken})
    r = client.get("/ready")
    assert (r.status_code, r.json()["status"]) == (503, "broken")
    with pytest.raises(Refused) as refused:
        knock(engine)
    assert refused.value.args == ("broken",)
    # The first reason stands: what broke it, not what came of that.  A loop started again dies of it in its turn.
    why = engine.broken
    with pytest.raises(RuntimeError):
        engine.run(stop)
    assert engine.broken == why


class Gated(Counter):
    """A step waits at a gate: a session is open until the gate is, however long that is."""

    def __init__(self):
        self.gate = threading.Event()

    def step(self, steps):
        self.gate.wait()
        return super().step(steps)


#: Seconds no run of these tests lasts: a server that waits this long for its sessions waits for them, not for it.
HOURS = 3600.0


@contextmanager
def leaving(timeout: float, stepper: Stepper):
    """A server on a port of its own over a running engine of `stepper`, as `front.serve` runs one: the engine,
    the server, the thread it runs on, its address, and what its calls were told as it left."""
    engine = Engine(START, "cpu", memory=8 * MB)
    engine.add(stepper)
    stop = threading.Event()
    threading.Thread(target=engine.run, args=(stop,), daemon=True).start()
    app, told = front.app(engine, []), []
    app.state.closing = told.append
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    config = uvicorn.Config(
        app, host="127.0.0.1", port=port, log_level="warning", timeout_graceful_shutdown=front.GRACE
    )
    server = front.Leaving(config, engine, timeout)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    up = time.monotonic() + HANG
    while not server.started:
        assert time.monotonic() < up, "the server did not come up"
        time.sleep(0.01)
    try:
        yield engine, server, thread, f"http://127.0.0.1:{port}", told
    finally:
        server.should_exit = True
        thread.join(HANG)
        stop.set()
        if isinstance(stepper, Gated):
            stepper.gate.set()  # the engine's thread, if it waits there, goes on to see it was stopped


def test_a_server_told_to_go_shuts_its_door_and_waits_for_its_sessions():
    held = Gated()
    with leaving(HOURS, held) as (engine, server, thread, url, told):
        knock(engine)  # open until the gate is
        server.handle_exit(signal.SIGTERM, None)
        shut = time.monotonic() + HANG
        while httpx.get(f"{url}/ready").status_code == 200:
            assert time.monotonic() < shut, "the door did not shut"
        # The door has shut, and says so to whoever asks and whoever comes; the session that is open runs on.
        assert httpx.get(f"{url}/ready").json()["status"] == "closing"
        assert httpx.get(f"{url}/health").status_code == 200
        with pytest.raises(Refused) as refused:
            knock(engine)
        assert refused.value.args == ("closing",)
        assert thread.is_alive() and len(engine) == 1 and told == [HOURS]
        held.gate.set()
        thread.join(HANG)
        # It went when its last session ended, not when its time was up: and its calls were told both.
        assert not thread.is_alive() and len(engine) == 0
        assert told == [HOURS, 0.0]


def test_a_server_told_to_go_does_not_wait_for_ever():
    with leaving(0.3, Gated()) as (engine, server, thread, url, told):
        knock(engine)  # open for good: the gate stays shut
        began = time.monotonic()
        server.handle_exit(signal.SIGTERM, None)
        thread.join(HANG)
        assert not thread.is_alive() and time.monotonic() - began >= 0.3  # not before its time was up
        assert told == [0.3, 0.0] and len(engine) == 1  # cut off, having been told


def test_a_server_told_twice_goes_now():
    with leaving(HOURS, Gated()) as (engine, server, thread, url, told):
        knock(engine)
        server.handle_exit(signal.SIGTERM, None)
        server.handle_exit(signal.SIGTERM, None)
        thread.join(HANG)
        assert not thread.is_alive() and len(engine) == 1  # with its session open, and hours of its time left


@pytest.mark.filterwarnings(
    "ignore::pytest.PytestUnhandledThreadExceptionWarning"
)  # the engine's loop, which says why and ends
def test_a_server_whose_engine_broke_goes_at_once():
    """No session of a broken engine will ever end: there is nothing to wait for, and nothing to tell a call
    but that it is over."""
    with leaving(HOURS, Liar()) as (engine, server, thread, url, told):
        knock(engine)  # the engine's loop dies of its first step
        thread.join(HANG)
        assert not thread.is_alive() and engine.broken
        assert told == [0.0]


@pytest.mark.filterwarnings(
    "ignore::pytest.PytestUnhandledThreadExceptionWarning"
)  # the engine's loop, which says why and ends
def test_a_server_whose_engine_broke_ends_with_a_status_that_says_so():
    engine, _ = served(Liar())
    loop = threading.Thread(target=engine.run, args=(threading.Event(),), daemon=True)
    loop.start()
    knock(engine)
    loop.join(HANG)
    assert not loop.is_alive() and engine.broken
    with pytest.raises(SystemExit) as status:
        front.serve(front.app(engine, []), engine, "127.0.0.1", 0)
    assert status.value.code == f"cesium: {engine.broken}"  # a message is status 1: restarted by whoever restarts


def test_a_server_with_a_key_asks_for_it_under_v1_and_nowhere_else():
    """One key for the whole server, as vLLM and SGLang have one: what uses the server carries it, and what
    watches the server (the probes, the metrics) is not asked."""
    engine = Engine(START, "cpu", memory=8 * MB)
    engine.add(Counter())

    async def models(_):
        return JSONResponse({"object": "list"})

    async def line(ws):
        await ws.accept()
        await ws.send_text("hello")
        await ws.close()

    routes = [Route("/v1/models", models), WebSocketRoute("/v1/realtime", line)]
    client = TestClient(front.app(engine, routes, api_key="sesame"))
    for watched in ("/health", "/ready", "/metrics"):
        assert client.get(watched).status_code == 200
    for sent in ({}, {"Authorization": "Bearer mellon"}, {"Authorization": "sesame"}):
        denied = client.get("/v1/models", headers=sent)
        assert denied.status_code == 401 and denied.headers["www-authenticate"] == "Bearer"
        assert denied.json()["error"]["code"] == "invalid_api_key" and "x-request-id" in denied.headers
    assert client.get("/v1/models", headers={"Authorization": "Bearer sesame"}).json() == {"object": "list"}
    # A call's socket without the key is taken up only to be told why it is hung up on; with it, it is a call.
    with client.websocket_connect("/v1/realtime") as ws:
        with pytest.raises(WebSocketDisconnect) as refused:
            ws.receive_text()
    assert refused.value.code == 1008 and "asks for its key" in refused.value.reason
    with client.websocket_connect("/v1/realtime", headers={"Authorization": "Bearer sesame"}) as ws:
        assert ws.receive_text() == "hello"
    # A server that was given no key asks for none.
    assert TestClient(front.app(engine, routes)).get("/v1/models").status_code == 200


def test_a_socket_hung_up_on_is_told_why_over_a_real_socket():
    """Over a real socket a client reads the code and the reason: closed before it was taken up, all it saw
    was a failed handshake (an HTTP 403), which a test client does not show."""
    websockets = pytest.importorskip("websockets")
    engine = Engine(START, "cpu", memory=8 * MB)
    engine.add(Counter())

    async def line(ws):
        await ws.accept()
        await ws.send_text("hello")
        await ws.close()

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    app = front.app(engine, [WebSocketRoute("/v1/realtime", line)], api_key="sesame")
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    up = time.monotonic() + HANG
    while not server.started:
        assert time.monotonic() < up, "the server did not come up"
        time.sleep(0.01)

    async def dial(headers):
        async with websockets.connect(f"ws://127.0.0.1:{port}/v1/realtime", additional_headers=headers) as ws:
            try:
                return await ws.recv()
            except websockets.ConnectionClosed as closed:
                return closed.rcvd.code, closed.rcvd.reason

    try:
        assert asyncio.run(dial({})) == (1008, "this server asks for its key: Authorization: Bearer <key>")
        assert asyncio.run(dial({"Authorization": "Bearer sesame"})) == "hello"
    finally:
        server.should_exit = True
        thread.join(HANG)


@pytest.mark.filterwarnings(
    "ignore::pytest.PytestUnhandledThreadExceptionWarning"
)  # the engine's loop, broken to end the test
def test_a_server_given_a_certificate_speaks_tls(tmp_path):
    """--ssl-keyfile and --ssl-certfile, with a certificate made for the test: the probes, a request under the
    key and a call's socket all go over TLS, to a client that checks the certificate, and plain HTTP gets no
    answer."""
    websockets = pytest.importorskip("websockets")
    if shutil.which("openssl") is None:
        pytest.skip("no openssl to make a certificate with")
    key, cert = tmp_path / "key.pem", tmp_path / "cert.pem"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(key),
            "-out",
            str(cert),
            "-days",
            "1",
            "-subj",
            "/CN=localhost",
            "-addext",
            "subjectAltName=DNS:localhost,IP:127.0.0.1",
        ],
        check=True,
        capture_output=True,
    )
    engine = Engine(START, "cpu", memory=8 * MB)
    engine.add(Liar())  # an engine that runs until a session is opened on it: that is how the test ends
    stop = threading.Event()
    threading.Thread(target=engine.run, args=(stop,), daemon=True).start()

    async def models(_):
        return JSONResponse({"object": "list"})

    async def line(ws):
        await ws.accept()
        await ws.send_text("hello")
        await ws.close()

    app = front.app(engine, [Route("/v1/models", models), WebSocketRoute("/v1/realtime", line)], api_key="sesame")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ended = []

    def serve():
        try:
            front.serve(app, engine, "127.0.0.1", port, 0.0, str(key), str(cert))
        except SystemExit as status:
            ended.append(status.code)

    serving = threading.Thread(target=serve, daemon=True)
    serving.start()
    trusted = ssl.create_default_context(cafile=str(cert))  # a client that trusts this certificate and no other
    url, sesame = f"https://localhost:{port}", {"Authorization": "Bearer sesame"}
    try:
        with httpx.Client(verify=trusted) as client:
            up = time.monotonic() + HANG
            while time.monotonic() < up:
                try:
                    if client.get(f"{url}/health").status_code == 200:
                        break
                except httpx.TransportError:
                    time.sleep(0.02)
            assert client.get(f"{url}/ready").json()["status"] == "ready"
            assert client.get(f"{url}/v1/models").status_code == 401
            assert client.get(f"{url}/v1/models", headers=sesame).json() == {"object": "list"}
        with pytest.raises(httpx.TransportError):  # it speaks TLS and nothing else
            httpx.get(f"http://localhost:{port}/health", timeout=2)
        with pytest.raises(httpx.ConnectError):  # and a client that does not know the certificate does not trust it
            httpx.get(f"{url}/health", timeout=2)

        async def dial():
            async with websockets.connect(
                f"wss://localhost:{port}/v1/realtime", ssl=trusted, additional_headers=sesame
            ) as ws:
                return await ws.recv()

        assert asyncio.run(dial()) == "hello"
    finally:
        knock(engine)
        serving.join(HANG)
        stop.set()
    assert engine.broken and ended == [f"cesium: {engine.broken}"]
