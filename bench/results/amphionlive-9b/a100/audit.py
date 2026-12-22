"""Report decision budgets alongside pickup time and actual audio delivery."""

import gzip
import json
import sys
from pathlib import Path

from trio_engine.bench import goodcall as gc


def median(values):
    value = gc.pct(list(values), 0.5)
    return "-" if value is None else f"{value * 1000:.1f}"


def main(paths):
    runs = [gc.read_run(path) for path in paths]
    floor = gc.floor(runs)
    if floor is None:
        raise SystemExit("Include the serial runs")
    print(f"Shared floor {1000 * floor:.2f} ms")
    print(
        "config load pacing measured whole audio pickup_ms p99_ms first_audio_ms output_ms good(+100/150/200/300/400/500)"
    )
    for path, run in zip(paths, runs, strict=True):
        measured = run["meta"]["table"]["measured"]
        calls = [c for c in run["calls"] if c["measured"]]
        speech = []
        for f in path.glob("calls-*.jsonl*"):
            opener = gzip.open if f.suffix == ".gz" else open
            with opener(f, "rt") as inp:
                speech.extend(x for x in map(json.loads, inp) if x["measured"] and x["audio"])
        print(
            run["meta"]["note"]["config"],
            run["meta"]["table"].get("load", "serial"),
            run["caller"]["ok"],
            measured,
            sum(c["whole"] for c in calls),
            len(speech),
            median(c["rang"] for c in calls if c["in"]),
            median(c["p99"] for c in calls if c["p99"] is not None),
            median(x["audio"][0][0] - x["picked"] for x in speech),
            median(sum(n for _, n in x["audio"]) / 48000 for x in speech),
            *(round(gc.attainment(run, floor + budget / 1000) * measured) for budget in (100, 150, 200, 300, 400, 500)),
        )

    # The reader rounds C(B) to one decimal. Expose the same interpolation
    # before rounding so a ratio close to a boundary can be reproduced.
    configs = sorted({r["meta"]["note"]["config"] for r in runs})
    print("budget_ms", *configs)
    for b in gc.BUDGETS:
        row = []
        for cfg in configs:
            points = [
                (r["meta"]["table"]["load"], gc.attainment(r, floor + b / 1000))
                for r in runs
                if r["meta"]["note"]["config"] == cfg and r["caller"]["ok"] and r["meta"]["table"]["kind"] == "poisson"
            ]
            if len({load for load, _ in points}) != len(points):
                raise ValueError("Expected a single seed per configuration and load")
            c, how = gc.capacity(points, 0.99)
            row.append(f"{c:.5f}" if ".." in how else how.replace(" ", "_"))
        print(b, *row)


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]])
