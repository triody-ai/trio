"""页的三件事，跑在真实的 cesium 引擎上（CPU 即可）：前缀缓存、抢占、一页一页还回去。

    pip install cesium-engine
    python pages.py

count 和 two_nodes.py 里的是同一个：下一个 token 是上一个加一，一页 KV 装 4 个位置。
arena 只有 2 个 chunk，一个 chunk 4 页，一共 8 页，小到一眼数得清。
"""

import torch

from cesium import pipeline
from cesium.engine import Engine
from cesium.stepper import Binding, Manifest, Stepper

PAGE = 1024


class Counter(Stepper):
    manifest = Manifest(
        name="count",
        autoregressive=True,
        max_num_batched_tokens=16,
        max_batch_size=4,
        kv_page_bytes=PAGE,
        tokens_per_page=4,
    )

    def bind(self, binding: Binding) -> None:
        self.kv = binding.arena.pages(binding.kv_class, (4, PAGE // 4), torch.uint8)
        self.cls = binding.kv_class

    def step(self, steps):
        for r in steps:
            print(f"  会话 {r.session}  算 {len(r.tokens):>2} 个位置，从 {r.start:>2} 开始，页 {list(r.pages)}")
        return [r.tokens[-1] + 1 if r.sample else None for r in steps]


def engine() -> tuple[Engine, Counter]:
    e = Engine("cpu", memory=2 * 4 * PAGE, chunk_bytes=4 * PAGE)
    counter = Counter()
    e.add(counter)
    return e, counter


def run(e: Engine) -> None:
    while e.step():
        pass


print("== 前缀缓存：第二个会话前 8 个 token 和第一个一样 ==")
e, counter = engine()
p = pipeline.llm("count")
e.open(p, {"count": ("tokens", [1, 2, 3, 4, 5, 6, 7, 8, 9])}, {"count": {"max_new": 1, "eos": []}})
run(e)
print(f"  第一个会话结束，空闲页 {e.core.available(counter.cls)} / 8：两页留在索引里")
e.open(p, {"count": ("tokens", [1, 2, 3, 4, 5, 6, 7, 8, 42])}, {"count": {"max_new": 1, "eos": []}})
run(e)

print("\n== 抢占：会话 1 要第 5 页，8 页全在用 ==")
e, counter = engine()
for first in (0, 100):
    e.open(p, {"count": ("tokens", list(range(first, first + 12)))}, {"count": {"max_new": 6, "eos": []}})
run(e)
print(f"  抢占了 {e.counts()['preemptions']} 次；空闲页 {e.core.available(counter.cls)} / 8")
