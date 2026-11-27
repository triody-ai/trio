"""Three things about pages, on the real cesium engine (a CPU will do): the prefix cache, preemption, and pages
going back one by one.

    pip install cesium-engine
    python pages.py

count is the same as in two_nodes.py: the next token is the last one plus one, and a page of KV holds 4 positions.
The arena has only 2 chunks of 4 pages each, 8 pages in all, few enough to count at a glance.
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
            n = len(r.tokens)
            positions = f"{n:>2} position{'s' if n > 1 else ' '}"
            print(f"  session {r.session}  computes {positions} from {r.start:>2}, pages {list(r.pages)}")
        return [r.tokens[-1] + 1 if r.sample else None for r in steps]


def engine() -> tuple[Engine, Counter]:
    e = Engine("cpu", memory=2 * 4 * PAGE, chunk_bytes=4 * PAGE)
    counter = Counter()
    e.add(counter)
    return e, counter


def run(e: Engine) -> None:
    while e.step():
        pass


print("== prefix cache: the second session's first 8 tokens are the first's ==")
e, counter = engine()
p = pipeline.llm("count")
e.open(p, {"count": ("tokens", [1, 2, 3, 4, 5, 6, 7, 8, 9])}, {"count": {"max_new": 1, "eos": []}})
run(e)
print(f"  the first session is over, free pages {e.core.available(counter.cls)} / 8: two stay in the index")
e.open(p, {"count": ("tokens", [1, 2, 3, 4, 5, 6, 7, 8, 42])}, {"count": {"max_new": 1, "eos": []}})
run(e)

print("\n== preemption: session 1 needs a 5th page, and all 8 are in use ==")
e, counter = engine()
for first in (0, 100):
    e.open(p, {"count": ("tokens", list(range(first, first + 12)))}, {"count": {"max_new": 6, "eos": []}})
run(e)
print(f"  preemptions {e.counts()['preemptions']}; free pages {e.core.available(counter.cls)} / 8")
