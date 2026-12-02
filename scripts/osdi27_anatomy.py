"""Where a beat's GPU time goes in a cesium run (plan/OSDI27-EVAL.md, 第三版).

    python scripts/osdi27_anatomy.py RAW_RUN_DIR... [--beat-ms 80]

For each run (a directory holding `run.journal.zst`, as `scripts/hpc_osdi27.sh` leaves under osdi27-raw), over the
steady window (2 s after the last call opened to 1 s before the first closed): by stepper, the batches a beat (k),
the rows a batch, the milliseconds a batch and the busy milliseconds a beat; and the run's readings beside them
(`summary.json`).  How often a beat pays a stepper's fixed cost is k: the mechanism every variant of `ablate`
changes, read off what ran.  A vLLM-Omni run has no journal: its iterations by stage, from /metrics.  One line
of JSON a run.
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np


def journal(run: Path) -> dict:
    p = subprocess.Popen(["zstd", "-dc", str(run / "run.journal.zst")], stdout=subprocess.PIPE)
    d = pickle.load(p.stdout)
    p.wait()
    return d


def readings(run: Path) -> dict:
    """The run's readings: they sit in the repository where its raw records sit in osdi27-raw, the same path below."""
    rel = run.resolve().as_posix().split("/osdi27-raw/", 1)[-1]
    read = Path(__file__).resolve().parent.parent / "bench/results/osdi27" / rel / "summary.json"
    summary = json.loads(read.read_text()) if read.exists() else {}
    return {k: summary.get(k) for k in ("n", "real", "refused", "stalled")}


def counters(run: Path) -> list[tuple[float, dict]]:
    """The server's /metrics a second (metrics-1s.txt.gz): each reading's time and its iteration counters by stage."""
    out = []
    for line in gzip.open(run / "metrics-1s.txt.gz", "rt"):
        if re.fullmatch(r"\d{10}\.\d+\n", line):
            out.append((float(line), {}))
        elif m := re.match(r'vllm:iteration_tokens_total_(count|sum)\{.*stage="(\d+)"\} (\S+)', line):
            out[-1][1][(m[2], m[1])] = float(m[3])
    return out


def anatomy_vllm(run: Path, beat_ns: float) -> dict:
    """vLLM-Omni has no journal: its batches a beat, by stage, are its iterations counted in /metrics over the
    window every call is talking, which by the steady load is 12 s to 29 s after the first iteration of the run
    (calls of 30 s, all picked up in the first 10)."""
    seen = counters(run)
    total = lambda r: sum(v for (_, what), v in r.items() if what == "count")  # noqa: E731
    t0 = next(t for (t, r), (_, before) in zip(seen[1:], seen) if total(r) > total(before))
    inside = [(t, r) for t, r in seen if t0 + 12 <= t <= t0 + 29]
    (ta, a), (tb, b) = inside[0], inside[-1]
    beats = (tb - ta) * 1e9 / beat_ns
    stages = sorted({stage for stage, _ in b})
    out = {}
    for s in stages:
        runs = b[(s, "count")] - a[(s, "count")]
        out[f"stage{s}"] = {
            "k": round(runs / beats, 2),
            "rows": round((b[(s, "sum")] - a[(s, "sum")]) / max(runs, 1), 1),
        }
    return {"run": str(run), "system": "vllm-omni", "beats": round(beats), "steppers": out, **readings(run)}


def anatomy(run: Path, beat_ns: float) -> dict:
    if not (run / "run.journal.zst").exists():
        return anatomy_vllm(run, beat_ns)
    d = journal(run)
    names = [a[0].name for name, a, _ in d["setup"] if name == "register"]
    opens = sorted(ns for ns, name, a, _ in d["inputs"] if name == "open")
    closes = sorted(ns for ns, name, a, _ in d["inputs"] if name == "close")
    lo, hi = opens[-1] + 2e9, (closes[0] - 1e9) if closes else opens[-1] + 12e9
    if hi - lo < 5e9:
        lo, hi = opens[-1] + 1e9, opens[-1] + 11e9
    beats = (hi - lo) / beat_ns
    live = sum(1 for o in opens if o <= lo) - sum(1 for c in closes if c <= lo)
    by = defaultdict(list)
    for stepper, sessions, _, start, end, _ in d["steps"]:
        if lo <= start < hi:
            by[names[stepper]].append((len(sessions), (end - start) / 1e6))
    out = {}
    for name, rows_ms in sorted(by.items()):
        m = np.array(rows_ms)
        out[name] = {
            "k": round(len(m) / beats, 2),
            "rows": round(float(m[:, 0].mean()), 1),
            "ms": round(float(np.median(m[:, 1])), 2),
            "busy_ms": round(float(m[:, 1].sum()) / beats, 1),
        }
    return {
        "run": str(run),
        "policy": d.get("policy"),
        "live": live,
        "beats": round(beats),
        "steppers": out,
        "busy_ms": round(sum(s["busy_ms"] for s in out.values()), 1),
        **readings(run),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--beat-ms", type=float, default=80)
    a = p.parse_args()
    for run in a.runs:
        print(json.dumps(anatomy(run, a.beat_ms * 1e6)))


if __name__ == "__main__":
    main()
