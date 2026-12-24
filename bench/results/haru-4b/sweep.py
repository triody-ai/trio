"""Recreate the caller inputs and score complete runs with Trio's existing reader."""

import argparse
import gzip
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from trio_engine.bench import arrivals, goodcall

CARD = "You are Haru, a friendly English speaker."


def schedule(load):
    if load == 0:
        return arrivals.table(arrivals.serial(3, 10, 1), kind="serial")
    if load < 0:
        calls = [arrivals.Call(0, 10, True) for _ in range(-load)]
        return arrivals.table(calls, kind="cohort", load=-load)
    times = arrivals.Durations(10, 0.25, 7, 14)
    return arrivals.table(arrivals.poisson(load, times, warm=12, window=24, seed=71), kind="poisson", load=load)


def drive(wire, name, load, root):
    port = 9000 if wire == "trio-haru" else 8000
    path = root / f"{wire}-{name}-{load}"
    table = path.with_suffix(".json")
    root.mkdir(exist_ok=True, parents=True)
    if table.exists() or path.exists():
        raise FileExistsError(f"pick a fresh root for {path}")
    table.write_text(json.dumps(schedule(load)) + "\n")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "trio_engine.bench.caller",
            "--wire",
            wire,
            "--table",
            str(table),
            "--url",
            f"ws://127.0.0.1:{port}/v1/realtime",
            "--clip",
            "jfk.wav",
            "--out",
            str(path),
            "--drain",
            "2",
            "--lead",
            "2",
            "--per-worker",
            "18",
            "--persona",
            CARD,
            "--note",
            f"config={name}",
        ],
        check=True,
    )


def compare(runs, bound):
    """Print the reader's per-configuration crossing before display rounding."""
    points = defaultdict(list)
    for run in runs:
        table = run["meta"]["table"]
        if run["caller"]["ok"] and table["kind"] == "poisson":
            key = goodcall.system(run), run["meta"]["note"]["config"]
            points[key].append((table["load"], goodcall.attainment(run, bound)))
    best = defaultdict(float)
    for (wire, _), samples in points.items():
        value, bracket = goodcall.capacity(samples, 0.99)
        if bracket.startswith("at least"):
            # One side has no failing point yet. A ratio would misrepresent a lower bound.
            return
        best[wire] = max(best[wire], value)
    if "trio-haru" in best and "vllm-omni-haru" in best:
        t, v = best["trio-haru"], best["vllm-omni-haru"]
        ratio = f"{t / v:.1f}x" if t and v else "unbracketed"
        print(f"p99 <= {bound * 1000:.3f} ms: Trio {t:.3f}, vLLM-Omni {v:.3f}, {ratio}")


def diagnose(directory):
    """Include the unscored background calls when checking total wire traffic."""
    incoming = 0
    outgoing = []
    for path in directory.glob("calls-*.jsonl*"):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as records:
            for line in records:
                call = json.loads(line)
                incoming += sum(12 <= at < 36 for _, _, at in call["sends"])
                outgoing.extend(at for at, _ in call["audio"] if 12 <= at < 50)
    outgoing.sort()
    gap = max((b - a for a, b in zip(outgoing, outgoing[1:])), default=0.0)
    sent = sum(at < 36 for at in outgoing)
    print(f"  mic/s={incoming / 24:.1f} audio/s={sent / 24:.1f} max aggregate gap={gap * 1000:.1f} ms")


def report(root):
    runs = []
    points = defaultdict(list)
    for p in sorted(root.glob("*/run.json")):
        run = goodcall.read_run(p.parent)
        table = run["meta"]["table"]
        source = p.parent.with_suffix(".json")
        load = table.get("load", 0) * (-1 if table["kind"] == "cohort" else 1)
        if json.loads(source.read_text()) != schedule(load):
            raise ValueError(f"unexpected workload: {source}")
        runs.append(run)
        n = table["measured"]
        valid = "ok" if run["caller"]["ok"] else "INVALID"
        count = round(n * goodcall.attainment(run, 1 / 7.5))
        print(p.parent.name, valid, f"{count}/{n}", f"missing={run['missing']}")
        if table["kind"] == "poisson" and run["caller"]["ok"]:
            key = goodcall.system(run), run["meta"]["note"]["config"]
            points[key].append((load, count / n))
            diagnose(p.parent)
    for (wire, config), curve in sorted(points.items()):
        if len({load for load, _ in curve}) != len(curve):
            raise ValueError("expected one schedule per load and configuration")
        capacity, bracket = goodcall.capacity(curve, 0.99)
        print(wire, config, "one frame", f"{capacity:.3f}", bracket)
    floor = goodcall.floor(runs)
    if floor is not None:
        print("serial floor (s)", floor)
        for budget in goodcall.BUDGETS:
            compare(runs, floor + budget / 1000)
    compare(runs, 1 / 7.5)
    print("99% capacity at one frame", goodcall.curves(runs, 0, 0.99, [1000 / 7.5]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--wire", choices=["trio-haru", "vllm-omni-haru"])
    parser.add_argument("--config", default="main")
    parser.add_argument("load", nargs="*", type=int, help="Erlangs, zero for serial or negative for simultaneous calls")
    args = parser.parse_args()
    if args.load and not args.wire:
        parser.error("--wire is required for load tests")
    for i, load in enumerate(args.load):
        if i:
            time.sleep(1)
        drive(args.wire, args.config, load, args.root)
    report(args.root)
