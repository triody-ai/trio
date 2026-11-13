"""Short videos behind a long one: what a deadline a step buys them.

A long video comes in, then short ones, one every `--every` seconds.  Run twice on the same engine:

  one at a time   no deadlines: each stage takes the oldest session's step first, so a short video's steps wait
                  for the long one's, as on a server that runs sessions in the order they came;
  deadlines       each video is wanted within `--within` times its own length: the scheduler takes the step of
                  the one due first, so a short video goes ahead of the long one, a step at a time.

    python bench/h3/mixed.py MODEL --prompt "$(cat bench/h3/violinist.txt)" --device cuda:0,cuda:1,cuda:2,cuda:3

A video wanted within W has a clock: its first clip due W after it came in, each next one a second later.  Without
deadlines each is held to the clock it would have had.  A line a video (how long until it plays, until it is whole,
on time or late) and one a run; with --json, every number, every clip and every batch.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from cesium import cli
from cesium.models import h3

sys.path.insert(0, str(Path(__file__).parent))
from urgent import Batches, videos  # noqa: E402  (beside this file)

from cesium.bench import ruler  # noqa: E402
from cesium.bench.ruler import Record  # noqa: E402


def on_time(v: dict) -> bool:
    """Whether every clip of a video was out by its clock: the first `wanted_within` after it came in, each next one
    a second later (`Clock(came + within, 1.0)`, what a deadline makes of it).  The ruler's reading (plan/BENCH.md):
    a clip is a position, and late means here what it means everywhere."""
    records = [Record(0, "decoder.av", k, t - v["came"]) for k, t in enumerate(v["clips"])]
    return ruler.on_time(records, {"decoder.av": ruler.Clock(v["wanted_within"], 1.0, (0.0, 0.0, 0.0))}, 1)[0] == 1


def run(engine, requests, a, deadlines: bool, out: Path) -> dict:
    """The long video, then the short ones, with or without deadlines: every video's numbers and the run's.  Without
    deadlines each is still held to the clock it would have had, so the two runs are judged alike."""
    long = ("long", 0.0, requests.make(a.prompt, 1, a.long, size=(a.height, a.width)), a.within * a.long)
    shorts = [
        (
            f"short{i + 1}",
            a.every * (i + 1),
            requests.make(a.prompt, 2 + i, a.short, size=(a.height, a.width)),
            a.within * a.short,
        )
        for i in range(a.count)
    ]
    arrivals = [(name, at, r, within if deadlines else None) for name, at, r, within in [long, *shorts]]
    got = videos(engine, arrivals, out / ("deadlines" if deadlines else "one-at-a-time"))
    return summary(got, {name: within for name, *_, within in [long, *shorts]})


def summary(got: dict, wanted: dict) -> dict:
    """A run's videos, each with the time it was wanted within, and what they add up to."""
    for name, v in got.items():
        v["wanted_within"] = round(wanted[name], 2)
        v["waited"] = round(v["first_bytes"] - v["came"], 2)
        v["on_time"] = on_time(v)
    shorts = [v for name, v in got.items() if name != "long"]
    return {
        "videos": got,
        "on_time": sum(v["on_time"] for v in got.values()),
        "short_waited": round(statistics.mean(v["waited"] for v in shorts), 2),
        "short_latency": round(statistics.mean(v["latency"] for v in shorts), 2),
        "mean_latency": round(statistics.mean(v["latency"] for v in got.values()), 2),
        "last_out": max(v["out"] for v in got.values()),
    }


def bench(engine, requests, a, out: Path) -> dict:
    """Both runs on `engine`, a line a video and one a run as they finish: their numbers, and every batch."""
    results = {}
    for deadlines in (False, True):
        name = "deadlines" if deadlines else "one at a time"
        batches = Batches()
        engine.on_batch.append(batches)
        try:
            r = results[name] = run(engine, requests, a, deadlines, out)
        finally:
            engine.on_batch.remove(batches)
        r["timeline"] = batches.seen
        for who, v in r["videos"].items():
            print(
                f"{name}: {who:7} {v['seconds']:4.1f} s, came at {v['came']:4.1f} s: playing after {v['waited']:4.1f} s, "
                f"whole after {v['latency']:4.1f} s, {'on time' if v['on_time'] else 'late'} (wanted within "
                f"{v['wanted_within']:.0f} s)",
                file=sys.stderr,
            )
        print(
            f"{name}: the short ones playing after {r['short_waited']:.1f} s, whole after {r['short_latency']:.1f}; "
            f"{r['on_time']} of {a.count + 1} on time; the last out at {r['last_out']:.1f} s",
            file=sys.stderr,
        )
    return results


def args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("model")
    p.add_argument("--prompt", required=True)
    p.add_argument("--device", default="cuda:0,cuda:1,cuda:2,cuda:3")
    p.add_argument("--memory", default="0.9")
    p.add_argument("--height", type=int, default=768)
    p.add_argument("--width", type=int, default=1344)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--long", type=float, default=10.0, help="seconds of the long video")
    p.add_argument("--short", type=float, default=5.0, help="seconds of each short one")
    p.add_argument("--count", type=int, default=2, help="short videos")
    p.add_argument("--every", type=float, default=5.0, help="seconds between the videos coming in")
    p.add_argument("--within", type=float, default=6.0, help="a video is wanted within this many times its length")
    p.add_argument("--out", default=".", help="where the mp4s go")
    p.add_argument("--json", help="write every number here")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    a = args(argv)
    out = Path(a.out)
    g = h3.Geometry.load(a.model)
    short, long = (g.canvas(g.frames(s), a.height, a.width) for s in (a.short, a.long))
    t0 = time.perf_counter()
    with cli.h3_engine(a, short, largest=long) as (engine, _):
        loaded = time.perf_counter() - t0
        results = {"loaded": round(loaded, 1), "steps": a.steps, **bench(engine, h3.Requests(a.model, long), a, out)}
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
