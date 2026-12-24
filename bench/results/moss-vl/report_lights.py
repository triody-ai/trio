"""Verify five-light runs and export the browser benchmarks. No GPU required."""

import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import median

from report import check, fixed, load


def verify(run, fps, off, latest, prompt):
    assert run["blackout"] == off and run["latest"] == latest and run["fps"] == fps
    assert run["prompt"] == prompt
    rows = run["rows"]
    assert rows[0]["i"] == -1 and len(rows) == run["processed"] + 1
    assert run["offered"] == math.ceil(fps * (7.5 if off is None else off + 0.85))
    assert rows[-1]["i"] == run["offered"] - 1
    for prev, frame in zip(rows, rows[1:]):
        i, t, sent = frame["i"], frame["t"], frame["sent"]
        assert sent >= t == i / fps and prev["done"] <= sent <= frame["done"]
        assert i > prev["i"] and (latest or i == prev["i"] + 1)
        assert frame["lamps"] == (0 if off is not None and t >= off else min(5, 1 + int(t)))
    for row in rows:
        assert row["ids"][-1] == 151671
        assert row["text"] in ("", "GO"), "review unexpected response before publishing"
        assert (row["go"] is not None) == bool(row["text"])
        if row["go"] is not None:
            assert row["go"] <= row["done"] and (row["i"] == -1 or row["sent"] <= row["go"])
    calls = [r for r in rows if r["go"] is not None]
    status = "quiet" if off is None else "miss"
    ms = None
    timing = {}
    if calls:
        first = calls[0]
        status = "early"
        if off is not None and first["lamps"] == 0:
            status = "go"
            ms = (first["go"] - off) * 1000
            timing = dict(
                frame=round((first["t"] - off) * 1000, 3),
                queue=round((first["sent"] - first["t"]) * 1000, 3),
                infer=round((first["go"] - first["sent"]) * 1000, 3),
            )
    assert (status, ms, len(calls)) == (run["status"], run["ms"], run["calls"])
    return dict(
        status=status,
        ms=None if ms is None else round(ms, 3),
        calls=len(calls),
        processed=run["processed"],
        offered=run["offered"],
        **timing,
    )


def charts(runs, sweep_dir):
    sweep = {name: load(sweep_dir / f"{name}.json.gz") for name in ("trio", "so")}
    check(sweep["so"], sweep["trio"])
    fixed_runs = dict(sweep)
    if "hf" in runs:
        fixed_runs["hf"] = runs["hf"]
    signature = sweep["trio"]["fixed"][0]["signature"]
    frame_ms = {}
    for name, run in fixed_runs.items():
        assert run["environment"]["gpu"] == runs["trio"]["environment"]["gpu"]
        assert all(r["signature"] == signature for r in run["fixed"])
        frame = fixed(run["fixed"])["frame_seconds"]
        assert frame["n"] == 40
        frame_ms[name] = round(frame["mean_ms"], 2)
    p95 = []
    for fps in sweep["trio"]["environment"]["args"]["fps"]:
        point = {"fps": fps}
        for name, run in sweep.items():
            assert run["environment"]["args"]["trials"] == 3
            point[name] = round(1000 * median(run[f"pulse-{fps}-{i}"]["p95"] for i in range(3)), 2)
        p95.append(point)
    return dict(frameMs=frame_ms, p95=p95)


def replay(trio, so, hf=None):
    engines = dict(trio=trio, so=so)
    if hf is not None:
        engines["hf"] = hf
    a = trio["environment"]
    for name, run in engines.items():
        env = run["environment"]
        assert env["args"]["backend"] == name
        for key in ("gpu", "torch"):
            assert a[key] == env[key]
        for key in ("checkpoint", "trials", "fps", "lights", "latest"):
            assert a["args"][key] == env["args"][key]
    assert a["args"]["lights"] and a["args"]["latest"]
    n = a["args"]["trials"]
    prompt = trio["start-10-0"]["prompt"]
    starts = [trio[f"start-10-{i}"]["blackout"] for i in range(n)]
    assert all(t > 4 for t in starts)
    data = {"prompt": prompt, "all": {}, "latest": {}}
    for policy, prefix in (("all", "start"), ("latest", "latest")):
        for fps in (10, 26):
            pairs = []
            for i, off in enumerate([*starts, None]):
                key = f"{prefix}-{fps}-{i}"
                pair = {"blackout": off}
                for name, runs in engines.items():
                    pair[name] = verify(runs[key], fps, off, policy == "latest", prompt)
                pairs.append(pair)
            control = pairs.pop()
            data[policy][fps] = dict(trials=pairs, control=control)
            for name in engines:
                valid = [p[name]["ms"] for p in pairs if p[name]["status"] == "go"]
                kept = sum(p[name]["processed"] for p in pairs)
                offered = sum(p[name]["offered"] for p in pairs)
                print(
                    policy,
                    fps,
                    name,
                    f"{len(valid)}/{n}",
                    median(valid) if valid else "-",
                    "ms",
                    f"{kept}/{offered} frames",
                    "control",
                    control[name]["status"],
                )
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("trio", type=Path)
    cli.add_argument("so", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--archive", type=Path)
    cli.add_argument("--hf", type=Path)
    cli.add_argument("--sweep-dir", type=Path)
    args = cli.parse_args()
    runs = {"trio": load(args.trio), "so": load(args.so)}
    if args.hf:
        runs["hf"] = load(args.hf)
    summary = replay(**runs)
    if args.sweep_dir:
        summary.update(charts(runs, args.sweep_dir))
    if args.archive:
        args.archive.mkdir(parents=True, exist_ok=True)
        for backend, run in runs.items():
            (args.archive / f"{backend}.json.gz").write_bytes(gzip.compress(json.dumps(run).encode(), mtime=0))
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
