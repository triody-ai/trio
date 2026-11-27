"""Two steppers that do no math, joined into a pipeline and run on the real cesium engine (a CPU is enough).

    pip install cesium-engine
    python two_nodes.py

count is autoregressive: the next token is the last one plus one. tenfold is a window: a step every two
positions, multiplying the tokens it reads by ten. They are the same pair as Counter and Tenfold in cesium's
own tests (tests/engine/test_engine.py).
"""

import torch

from cesium import pipeline
from cesium.engine import Engine
from cesium.stepper import Binding, Manifest, Stepper

MB = 1 << 20
tick = 0


class Counter(Stepper):
    manifest = Manifest(
        name="count",
        autoregressive=True,
        max_num_batched_tokens=8,
        max_batch_size=4,
        kv_page_bytes=1024,
        tokens_per_page=4,
    )

    def bind(self, binding: Binding) -> None:
        # A KV page of 1024 bytes, seen as 4 positions x 256 bytes: a view of the arena, not memory of its own
        self.kv = binding.arena.pages(binding.kv_class, (4, 256), torch.uint8)

    def step(self, steps):
        for r in steps:
            print(f"tick {tick}  count    tokens={r.tokens} start={r.start} pages={list(r.pages)}")
        return [r.tokens[-1] + 1 if r.sample else None for r in steps]


class Tenfold(Stepper):
    manifest = Manifest(name="tenfold", stride=2, max_num_batched_tokens=64, max_batch_size=4)

    def bind(self, binding: Binding) -> None:
        pass

    def step(self, steps):
        outs = []
        for r in steps:
            got = [t for pos, n, (kind, v) in r.elements for t in v if pos >= r.from_pos]
            print(f"tick {tick}  tenfold  [{r.from_pos}, {r.to_pos}) reads {got} last={r.last}")
            outs.append([(("tokens", [10 * t for t in got]), r.to_pos - r.from_pos)])
        return outs


engine = Engine("cpu", memory=8 * MB)
engine.add(Counter())
engine.add(Tenfold())
p = pipeline.speech("count", "tenfold", buffer=2)  # count.text runs at most two positions ahead of tenfold
print(engine.explain(p), end="\n\n")

events = []
engine.open(p, {"count": ("tokens", [1, 2, 3])}, {"count": {"max_new": 5, "eos": []}}, on_event=events.append)
while True:
    tick += 1
    if not engine.step():
        break
print()
for e in events:
    print(e)
