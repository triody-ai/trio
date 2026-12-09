"""Offline engine throughput: N sessions, fixed prompt and output lengths, no HTTP.

    python bench/engine_bench.py Qwen/Qwen2.5-1.5B-Instruct --sessions 64 --prompt 170 --new 128

Prints output tokens per second and a per-step breakdown by batch shape,
which is where scheduling and kernel problems show up first.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from collections import defaultdict

from trio_engine import pipeline
from trio_engine.engine import Engine, chunk_for
from trio_engine.models import decoder
from trio_engine.recipe import START


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--sessions", type=int, default=64)
    p.add_argument("--prompt", type=int, default=170, help="prompt tokens")
    p.add_argument("--new", type=int, default=128, help="output tokens")
    p.add_argument("--device", default="cuda")
    p.add_argument("--memory", default="0.9")
    p.add_argument("--no-graphs", action="store_true")
    a = p.parse_args()

    lm = decoder(a.model)
    engine = Engine(START, a.device, float(a.memory) if "." in a.memory else int(a.memory), chunk_for([lm]))
    engine.add(lm)
    if a.no_graphs:
        lm.graphs = None
    vocab = lm.cfg.vocab
    rng = random.Random(0)
    done = 0

    def on_event(e):
        nonlocal done
        if e[0] != "output":
            done += 1
            if e[0] == "failed":
                print("FAILED:", e[2], file=sys.stderr)

    for _ in range(a.sessions):
        prompt = [rng.randrange(1, min(vocab, 30000)) for _ in range(a.prompt)]
        engine.open(
            pipeline.llm("lm"),
            {"lm": ("tokens", prompt)},
            {"lm": {"max_new": a.new, "eos": [], "temperature": 0.0}},
            on_event=on_event,
        )

    steps: dict[tuple[int, int], list[float]] = defaultdict(list)
    t0 = time.perf_counter()
    while done < a.sessions:
        with engine.lock:
            batches = engine.core.schedule(time.monotonic_ns())
        if not batches:
            break
        for batch in batches:
            steps = batch.steps
            shape = (len(steps), sum(len(r.tokens) for r in steps))
            t1 = time.perf_counter()
            outputs = engine.steppers[batch.stepper].step(steps)
            engine._sync()
            dt = time.perf_counter() - t1
            steps[shape].append(dt)
            with engine.lock:
                engine.core.complete(batch.id, outputs, dt)
                events = engine.core.events()
            engine._dispatch(events)
    wall = time.perf_counter() - t0
    out_tokens = a.sessions * a.new
    print(f"{a.sessions} sessions, {a.prompt}+{a.new} tokens: {out_tokens / wall:.1f} output tok/s, {wall:.1f}s wall")
    print(f"{'rows':>5} {'tokens':>7} {'steps':>6} {'ms/step':>8}")
    for (rows, tokens), times in sorted(steps.items(), key=lambda kv: -len(kv[1]))[:12]:
        print(f"{rows:>5} {tokens:>7} {len(times):>6} {1000 * sum(times) / len(times):>8.2f}")


if __name__ == "__main__":
    main()
