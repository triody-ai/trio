"""What every server has, whatever it serves (cesium/front.py), over an engine whose steppers do no math."""

import signal
import socket
import threading
import time
from contextlib import contextmanager

import httpx
import pytest
import torch
import uvicorn
from starlette.testclient import TestClient

from cesium import front, pipeline
from cesium.engine import Engine, Refused
from cesium.stepper import Binding, Manifest, Stepper

MB = 1 << 20


class Counter(Stepper):
    """Autoregressive: the next token is the last token plus one."""

    manifest = Manifest(name="count", autoregressive=True, max_num_batched_tokens=8, max_batch_size=4, kv_page_bytes=1024, tokens_per_page=4)

    def bind(self, binding: Binding) -> None:
        self.kv = binding.arena.pages(binding.kv_class, (4, 256), torch.uint8)

    def step(self, steps):
        return [r.tokens[-1] + 1 if r.sample else None for r in steps]


class Liar(Counter):
    """A stepper that answers for fewer steps than it was given: the engine's own books no longer add up."""

    def step(self, steps):
        return []


def served(stepper: Stepper, sessions: int | None = None) -> tuple[Engine, TestClient]:
    engine = Engine("cpu", memory=8 * MB, sessions=sessions)
    engine.add(stepper)
    return engine, TestClient(front.app(engine, []))


def knock(engine: Engine, max_new: int = 2) -> int:
    return engine.open(pipeline.llm("count"), {"count": ("tokens", [1, 2])}, {"count": {"max_new": max_new, "eos": []}})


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


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")  # the loop's death, which is the test
def test_an_engine_whose_loop_died_says_so_and_opens_nothing():
    """The worst a server can do is die and go on answering.  The loop's death is the engine's state from then
    on: /health is a 503 that says why, the door refuses, and whoever restarts processes has something to see."""
    engine, client = served(Liar())
    stop = threading.Event()
    loop = threading.Thread(target=engine.run, args=(stop,), daemon=True)
    loop.start()
    assert client.get("/health").status_code == 200
    knock(engine)
    loop.join(5)
    assert not loop.is_alive() and engine.broken.startswith("the engine's loop died: ")
    r = client.get("/health")
    assert (r.status_code, r.json()) == (503, {"status": "broken", "reason": engine.broken})
    r = client.get("/ready")
    assert (r.status_code, r.json()["status"]) == (503, "broken")
    with pytest.raises(Refused) as refused:
        knock(engine)
    assert refused.value.args == ("broken",)
    # The first reason stands: what broke it, not what came of that.
    why = engine.broken
    engine._break("something later")
    assert engine.broken == why


class Slow(Counter):
    """A step takes a moment: a session of some tokens is open for a while."""

    def step(self, steps):
        time.sleep(0.02)
        return super().step(steps)


@contextmanager
def leaving(timeout: float):
    """A server on a port of its own over a running engine, as `front.serve` runs one: the engine, the server,
    the thread it runs on, its address, and what its calls were told as it left."""
    engine = Engine("cpu", memory=8 * MB)
    engine.add(Slow())
    stop = threading.Event()
    threading.Thread(target=engine.run, args=(stop,), daemon=True).start()
    app, told = front.app(engine, []), []
    app.state.closing = told.append
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", timeout_graceful_shutdown=front.GRACE)
    server = front.Leaving(config, engine, timeout)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    try:
        yield engine, server, thread, f"http://127.0.0.1:{port}", told
    finally:
        server.should_exit = True
        thread.join(5)
        stop.set()


def test_a_server_told_to_go_shuts_its_door_and_waits_for_its_sessions():
    with leaving(timeout=10.0) as (engine, server, thread, url, told):
        knock(engine, max_new=25)  # half a second of steps
        began = time.monotonic()
        server.handle_exit(signal.SIGTERM, None)
        while httpx.get(f"{url}/ready").status_code == 200:
            assert time.monotonic() - began < 1
        # The door has shut, and says so to whoever asks and whoever comes; the session that is open runs on.
        assert httpx.get(f"{url}/ready").json()["status"] == "closing"
        assert httpx.get(f"{url}/health").status_code == 200
        with pytest.raises(Refused) as refused:
            knock(engine)
        assert refused.value.args == ("closing",)
        assert thread.is_alive() and len(engine) == 1 and told == [10.0]
        thread.join(5)
        # It went when its last session ended, not when its time was up: and its calls were told both.
        assert not thread.is_alive() and len(engine) == 0 and time.monotonic() - began < 5
        assert told == [10.0, 0.0]


def test_a_server_told_to_go_does_not_wait_for_ever():
    with leaving(timeout=0.3) as (engine, server, thread, url, told):
        knock(engine, max_new=1 << 20)  # hours
        began = time.monotonic()
        server.handle_exit(signal.SIGTERM, None)
        thread.join(5)
        assert not thread.is_alive() and 0.3 <= time.monotonic() - began < 3
        assert told == [0.3, 0.0] and len(engine) == 1  # cut off, having been told


def test_a_server_told_twice_goes_now():
    with leaving(timeout=60.0) as (engine, server, thread, url, told):
        knock(engine, max_new=1 << 20)
        began = time.monotonic()
        server.handle_exit(signal.SIGTERM, None)
        server.handle_exit(signal.SIGTERM, None)
        thread.join(5)
        assert not thread.is_alive() and time.monotonic() - began < 3


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")  # the engine's loop, which says why and ends
def test_a_server_whose_engine_broke_goes_at_once():
    """No session of a broken engine will ever end: there is nothing to wait for, and nothing to tell a call
    but that it is over."""
    with leaving(timeout=60.0) as (engine, server, thread, url, told):
        knock(engine, max_new=1 << 20)
        began = time.monotonic()
        engine._break("a worker died")
        thread.join(5)
        assert not thread.is_alive() and time.monotonic() - began < 3
        assert told == [0.0]


def test_a_server_whose_engine_broke_ends_with_a_status_that_says_so():
    engine, _ = served(Counter())
    engine._break("a worker died")
    with pytest.raises(SystemExit) as status:
        front.serve(front.app(engine, []), engine, "127.0.0.1", 0)
    assert status.value.code == "cesium: a worker died"  # a message is status 1: restarted by whoever restarts
