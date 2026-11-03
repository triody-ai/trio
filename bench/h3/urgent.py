"""An urgent video behind a long one: what scheduling a step at a time buys.

Two MiniMax-H3 videos on the same devices.  The first comes in with no deadline; `--after` seconds later the
second comes in wanting its mp4 within `--within` seconds (a clock on its output).  omni's scheduler picks what
runs one step at a time, earliest deadline first, so from the next step on the urgent video's steps run ahead
of the long one's: it waits out a step, not a video.  A server that runs each request to its end before it
starts the next makes it wait out the first.

    python bench/h3/urgent.py MODEL --prompt "$(cat bench/h3/violinist.txt)" --device cuda:0,cuda:1,cuda:2,cuda:3

First one video alone (prompt to mp4 with nothing else to do, and where its time went), then the two.  A line a
video; with --json, every number and every launch: which stepper, which requests, when, how long.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from pathlib import Path

from omni import cli, plan
from omni.engine import Clock
from omni.models import loader
from omni.tokenizer import Tokenizer


class Launches(logging.Handler):
    """Every launch the engine reports: (seconds since `t0`, stepper, requests, seconds it took)."""

    def __init__(self):
        super().__init__()
        self.t0, self.seen = time.monotonic(), []

    def emit(self, r: logging.LogRecord) -> None:
        if r.msg.startswith("%s: %d rows"):
            name, _, ms, requests = r.args
            self.seen.append((round(time.monotonic() - self.t0, 3), name, requests, round(ms / 1e3, 4)))


def videos(engine, tokens: list[int], arrivals: list[tuple[str, float, int, float | None]], out: Path) -> dict:
    """Videos coming in at (name, seconds from now, seed, seconds they are wanted within or None); run until every
    one is out.  When each came in, when its mp4's first bytes and its last were out, by name."""
    t0 = time.monotonic()
    came, rids, done, chunks, first, lock = {}, {}, {}, {}, {}, threading.Lock()

    def submit(name: str, seed: int, within: float | None) -> None:
        chunks[name] = []

        def on_event(e) -> None:
            if e[0] == "output":
                first.setdefault(name, time.monotonic() - t0)
                chunks[name].append(e[5][1])
            elif e[0] in ("finished", "failed"):
                done[name] = time.monotonic() - t0, e

        clocks = {"decoder.av": Clock(time.monotonic() + within, 1.0)} if within is not None else None
        with lock:
            came[name] = time.monotonic() - t0
            rids[name] = engine.submit(plan.h3(), {"encoder": ("tokens", tokens)}, {"encoder": {"max_new": 0}},
                                       clocks=clocks, conds={"h3": ("tokens", [seed])}, on_event=on_event)

    timers = [threading.Timer(at, submit, (name, seed, within)) for name, at, seed, within in arrivals]
    for t in timers:
        t.start()
    while len(done) < len(arrivals):
        if not engine.step():
            time.sleep(0.01)  # nothing in flight: the next video has yet to come in
    for t in timers:
        t.join()

    report = {}
    for name, _, _, within in arrivals:
        t, event = done[name]
        if event[0] == "failed":
            sys.exit(f"{name} failed: {event[2]}")
        (out / f"{name}.mp4").write_bytes(b"".join(chunks[name]))
        report[name] = {"request": rids[name], "came": round(came[name], 2), "first_bytes": round(first[name], 2),
                        "out": round(t, 2), "latency": round(t - came[name], 2), "within": within}
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("model")
    p.add_argument("--prompt", required=True)
    p.add_argument("--device", default="cuda:0,cuda:1,cuda:2,cuda:3")
    p.add_argument("--memory", default="0.9")
    p.add_argument("--frames", type=int, default=124)
    p.add_argument("--seconds", type=float, help="5 to 15, in place of --frames")
    p.add_argument("--height", type=int, default=768)
    p.add_argument("--width", type=int, default=1344)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--after", type=float, default=15.0, help="seconds into the long video the urgent one comes in")
    p.add_argument("--within", type=float, default=90.0, help="seconds the urgent video is wanted within")
    p.add_argument("--out", default=".", help="where the mp4s go")
    p.add_argument("--json", help="write every number here")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    with cli.h3_engine(a) as (engine, steppers):
        tokens = Tokenizer(loader.resolve(a.model) / "tokenizer").encode(a.prompt)
        loaded = time.perf_counter() - t0
        print(f"loaded in {loaded:.1f}s\n{engine.explain(plan.h3())}", file=sys.stderr)
        log = logging.getLogger("omni")
        log.setLevel(logging.DEBUG)
        launches = Launches()
        log.addHandler(launches)

        alone = videos(engine, tokens, [("alone", 0.0, 0, None)], out)["alone"]
        ran = [(name, s) for _, name, _, s in launches.seen]
        steps = [s for name, s in ran if name == "h3"]
        stages = {"encoder": sum(s for name, s in ran if name == "encoder"), "h3 step": sum(steps) / len(steps),
                  "h3 steps": len(steps), "decoder": sum(s for name, s in ran if name == "decoder")}  # every clip
        print(f"alone:  encoder {stages['encoder']:.2f}s · h3 {len(steps)} steps × {stages['h3 step']:.3f}s · "
              f"decoder {stages['decoder']:.2f}s · {alone['latency']:.1f}s from prompt to mp4", file=sys.stderr)

        first = len(launches.seen)
        both = videos(engine, tokens, [("long", 0.0, 1, None), ("urgent", a.after, 2, a.within)], out)
        timeline = launches.seen[first:]
        start = timeline[0][0] - timeline[0][3]  # the long video's first launch began then
        timeline = [(round(t - start, 3), name, requests, s) for t, name, requests, s in timeline]
        urgent, long = both["urgent"], both["long"]
        first_step = next(t - s for t, name, requests, s in timeline if name == "h3" and urgent["request"] in requests)
        urgent["waited"] = round(first_step - urgent["came"], 2)
        # A server that runs a request to its end starts the urgent video when the long one is out: one video's
        # time after it, the one measured alone.
        fifo = {"out": round(alone["latency"] * 2, 2), "latency": round(alone["latency"] * 2 - urgent["came"], 2),
                "waited": round(alone["latency"] - urgent["came"], 2)}
        for name, v in both.items():
            print(f"{name + ':':8}came at {v['came']:.1f}s · out at {v['out']:.1f}s · {v['latency']:.1f}s", file=sys.stderr)
        print(f"urgent: its first step {urgent['waited']:.1f}s after it came in, within {a.within:.0f}s: "
              f"{'met' if urgent['latency'] <= a.within else 'missed'}; run to the end one at a time, it would wait "
              f"{fifo['waited']:.1f}s and be out at {fifo['out']:.1f}s ({fifo['latency']:.1f}s)", file=sys.stderr)

    if a.json:
        Path(a.json).write_text(json.dumps({"loaded": round(loaded, 1), "alone": alone, "stages": stages, **both,
                                            "one at a time": fifo, "timeline": timeline}, indent=1))


if __name__ == "__main__":
    main()
