"""What every server has, whatever it serves (cesium/front.py), over an engine whose steppers do no math."""

import threading

import pytest
import torch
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
