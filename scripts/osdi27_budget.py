"""How many calls a system holds under a latency budget, read from runs already made (plan/OSDI27-EVAL.md).

    python scripts/osdi27_budget.py a RAW_RUN_DIR...      # line A: dirs holding load-result.json, named .../<system>/n<N>-r<k>
    python scripts/osdi27_budget.py b RESULT_JSON...      # line B: minicpm_o_calls.py / sglang_omni_calls.py outputs
    python scripts/osdi27_budget.py good a|b PATH...      # good calls a run, under 150 and 400 ms and the line's own bar

A good call is one a user would call fine: let in, real time by its line's bar, and 99% of its frames (A) or units
(B) back within the budget.  Good calls are to calls what goodput is to throughput; a system's figure is the most
good calls any level gives, the mean of its repetitions.

Each line keeps its own bar and only tightens the time in it:

* A (PersonaPlex, 80 ms frames): a call counts under budget B when it is real time by the driver's bar
  (osdi27_level.py) and its frames' latency p99 is at most B.  A level holds when at least 90% of its N calls count,
  in every repetition; a system holds the largest N whose every lower level held too.
* B (MiniCPM-o, 1 s units): a unit is late under B when its lag is over B or it was never answered.  A run holds
  when at most 1% of its units are late; what it holds is the calls it let in.
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

from osdi27_level import frames, pct

A_BUDGETS = [80, 100, 120, 140, 150, 160, 180, 200, 300, 500, 600, 650, 700, 1000]
B_BUDGETS = [200, 300, 400, 500, 600, 700, 800, 1000]


def real(s: dict) -> bool:
    rtf, drift, dry = s.get("server_stream_rtf"), s.get("stream_lag_drift_ms"), s.get("steady_playout_stall_ms")
    more = (s.get("frame_deficit") or 0) < 0
    return isinstance(rtf, float) and rtf <= 1.01 and abs(drift or 0) <= 200 and dry == 0 and bool(s.get("ok") or more)


def calls_a(d: Path) -> tuple[str, int, list[tuple[bool, float]]]:
    """A run's system, its N, and each call let in as (real time, frame latency p99 ms)."""
    result = json.loads((d / "load-result.json").read_text())
    calls = []
    for s in result["sessions"]:
        raw = s.get("raw") or {}
        if raw.get("sends"):
            f = frames(raw)
            calls.append((real(s), 1000 * pct(f, 0.99) if f else float("inf")))
    return d.parent.name, result["requested_sessions"], calls


def calls_b(f: Path) -> tuple[str, int, list[tuple[bool, float]]]:
    """The same for line B: a call is whole when every unit was answered; its p99 is over its units' lag."""
    d = json.loads(f.read_text())
    calls = []
    for c in d["calls"]:
        if c.get("accepted"):
            lags = c.get("lag_ms") or []
            calls.append((len(lags) == c["units"], pct(lags, 0.99) if lags else float("inf")))
    return d["engine"], d["workload"]["sessions"], calls


def line_a(dirs: list[Path]) -> None:
    runs = collections.defaultdict(lambda: collections.defaultdict(list))  # system -> N -> [per-call (real, p99 ms)]
    for d in dirs:
        system, n, calls = calls_a(d)
        runs[system][n].append(calls)
    print("budget ms", *A_BUDGETS, sep="\t")
    for system, levels in runs.items():
        held = []
        for b in A_BUDGETS:
            most = 0
            for n in sorted(levels):
                if not all(sum(ok and p99 <= b for ok, p99 in calls) >= 0.9 * n for calls in levels[n]):
                    break
                most = n
            held.append(most)
        print(system, *held, sep="\t")


def line_b(files: list[Path]) -> None:
    print("run", "offered", "let in", *(f"late% {b}" for b in B_BUDGETS), sep="\t")
    for f in files:
        d = json.loads(f.read_text())
        calls = [c for c in d["calls"] if c.get("accepted")]
        lags = [x for c in calls for x in c.get("lag_ms") or []]
        expected = d["units"]["expected"]
        late = [100 * (expected - len(lags) + sum(x > b for x in lags)) / max(1, expected) for b in B_BUDGETS]
        print(f, d["workload"]["sessions"], len(calls), *(f"{x:.1f}" for x in late), sep="\t")


GOOD = {"a": [150, 400, float("inf")], "b": [150, 400, 1000]}  # the last: each line's headline bar


def good(paths: list[Path], read, budgets: list[float]) -> None:
    runs = collections.defaultdict(lambda: collections.defaultdict(list))  # system -> N -> [good calls per budget]
    for p in paths:
        system, n, calls = read(p)
        runs[system][n].append([sum(ok and p99 <= b for ok, p99 in calls) for b in budgets])
    print("system", "N", "runs", *(f"good {b} ms" for b in budgets), sep="\t")
    for system, levels in runs.items():
        best = [0.0] * len(budgets)
        for n in sorted(levels):
            mean = [sum(r[i] for r in levels[n]) / len(levels[n]) for i in range(len(budgets))]
            best = [max(x, y) for x, y in zip(best, mean)]
            print(system, n, len(levels[n]), *("/".join(str(r[i]) for r in levels[n]) for i in range(len(budgets))), sep="\t")
        print(system, "most", "", *(f"{x:.0f}" for x in best), sep="\t")


if __name__ == "__main__":
    if sys.argv[1] == "good":
        good([Path(p) for p in sys.argv[3:]], {"a": calls_a, "b": calls_b}[sys.argv[2]], GOOD[sys.argv[2]])
    else:
        {"a": line_a, "b": line_b}[sys.argv[1]]([Path(p) for p in sys.argv[2:]])
