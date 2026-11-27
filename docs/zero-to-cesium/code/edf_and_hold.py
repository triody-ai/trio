"""Earliest deadline first and holding a batch, on the real cesium scheduler (a CPU is enough).

    pip install cesium-engine
    python edf_and_hold.py

First experiment: two sessions; the one that comes first has no clock, the one that comes second has one.
A batch holds one row, so the order they run in is plain to see.
Second experiment: two "calls", each with a microphone that gives a frame at a time, all due in an hour.
The first call's frame comes first and its step is held; when the second call's frame comes, both steps go
together. It is the setting of cesium's own test
tests/engine/test_engine.py::test_input_that_comes_while_a_batch_is_held_is_ticked_for_at_once.
"""

import threading
import time

import torch

from cesium import pipeline
from cesium.engine import Clock, Engine
from cesium.stepper import Binding, Manifest, Stepper

MB = 1 << 20


class Counter(Stepper):
    manifest = Manifest(
        name="count",
        autoregressive=True,
        max_num_batched_tokens=8,
        max_batch_size=1,  # one row a batch: which goes first is plain to see
        kv_page_bytes=1024,
        tokens_per_page=4,
    )

    def bind(self, binding: Binding) -> None:
        self.kv = binding.arena.pages(binding.kv_class, (4, 256), torch.uint8)

    def step(self, steps):
        print(f"  count runs session {[r.session for r in steps]}")
        return [r.tokens[-1] + 1 if r.sample else None for r in steps]


print("== Earliest deadline first ==")
engine = Engine("cpu", memory=8 * MB)
engine.add(Counter())
p = pipeline.llm("count")
first = engine.open(p, {"count": ("tokens", [1, 2])}, {"count": {"max_new": 2, "eos": []}})
second = engine.open(
    p,
    {"count": ("tokens", [3, 4])},
    {"count": {"max_new": 2, "eos": []}},
    clocks={"count.text": Clock(time.monotonic() + 1.0, 10.0)},  # the first token is due in a second
)
print(f"session {first} comes first, with no clock; session {second} comes second, with a clock")
while engine.step():
    pass


class Frame(Stepper):
    """A window, one frame a step. `period` is the step time it promises; while the cost model has no samples,
    holding a batch predicts from it."""

    manifest = Manifest(name="frame", stride=1, max_num_batched_tokens=64, max_batch_size=4, period=0.001)

    def bind(self, binding: Binding) -> None:
        self.stepped = threading.Event()

    def step(self, steps):
        print(f"  {time.monotonic() - t0:5.2f} s  frame runs sessions {[r.session for r in steps]}")
        self.stepped.set()
        return [[(("bytes", b"\0"), 1)] for _ in steps]


print("\n== Holding a batch ==")
p = pipeline.Pipeline()
p.output(p.add("frame", p.input("mic", 8), outputs=("out",), buffer=8))
engine = Engine("cpu", memory=8 * MB, overlap=True)
frame = Frame()
engine.add(frame)
a, b = engine.open(p, {}), engine.open(p, {})
clock = Clock(time.monotonic() + 3600, 10.0)  # due in an hour
for s in (a, b):
    engine.clock(s, "mic", clock)
    engine.clock(s, "frame.out", clock)
t0 = time.monotonic()
engine.append(a, "mic", [(("bytes", b"\0"), 1)])
print(f"  {time.monotonic() - t0:5.2f} s  a frame of session {a} comes")
stop = threading.Event()
threading.Thread(target=engine.run, args=(stop,), daemon=True).start()
time.sleep(1.0)
print(f"  {time.monotonic() - t0:5.2f} s  a second has passed and frame has not run: session {a}'s step is held")
engine.append(b, "mic", [(("bytes", b"\0"), 1)])
print(f"  {time.monotonic() - t0:5.2f} s  a frame of session {b} comes")
frame.stepped.wait(10)
stop.set()
