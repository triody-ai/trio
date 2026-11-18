"""两个不做数学的 stepper，接成一条流水线，跑在真实的 cesium 引擎上（CPU 即可）。

    pip install cesium-engine
    python two_nodes.py

count 是自回归的：下一个 token 是上一个加一。tenfold 是一个窗口：每两个位置一步，把读到的 token 乘十。
它们和 cesium 自己的测试（tests/engine/test_engine.py）里的 Counter、Tenfold 是同一对。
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
        # 一页 KV 1024 字节，看成 4 个位置 x 256 字节：stepper 从 arena 拿到的是视图，不是自己分配的显存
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
p = pipeline.speech("count", "tenfold", buffer=2)  # count.text 最多领先 tenfold 两个位置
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
