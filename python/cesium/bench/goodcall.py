"""Good calls: how much random load a server carries with 99% of calls fine, budget by budget (plan/GOODCALL.md).

    python -m cesium.bench.goodcall RUN...                       # each run's calls, and every system's curve
    python -m cesium.bench.goodcall RUN... --floor 250 --plot curve.svg

A call is good under a budget B when it was let in, kept real time, said nothing went wrong, and the p99 of its
latency is at most F + B: F is the model's own floor (what one call alone waits, on the best engine), so B is
what the engine adds.  Latency is a paced wire's frame (its input frame's send completing to the packet that
completes its output frame) or a unit's (its last packet's send completing to the server saying it is done).
Real time, for a paced call, is vLLM-Omni's own bar (personaplex_realtime_duplex.py at e9f3873): stream RTF at
most 1.01 and drift at most 200 ms over the middle 80% of its frames, a player started 120 ms after the second
packet never dry, and at most 4 frames owed at the end.  A unit call is whole when every unit was answered.

A run's attainment under B is its measured calls that were good, over its measured calls: a call refused,
failed or never written down counts against it.  A system's capacity C(B) is the load (Erlangs) at which its
attainment falls through `--target`, read between the two runs that bracket it.  A run whose caller was late
(its sends' p99 over 5 ms, or p99.9 over 20 ms) measured the caller and is left out.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
from pathlib import Path

import numpy as np

from .caller import WIRES

BUDGETS = (25, 50, 75, 100, 150, 200, 300, 400, 500, 750, 1000)  # ms the engine may add
PLAYER_S, DEFICIT, CALLER_P99, CALLER_P999 = 0.120, 4, 0.005, 0.020


def pct(xs, q: float) -> float | None:
    """The smallest x with at least q of xs at or under it."""
    if not len(xs):
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, math.ceil(q * len(xs)) - 1))]


def stall(times: list[float], samples: list[int], rate: int, first: int) -> float:
    """Seconds a player started PLAYER_S after packet `first` arrived waits for packets that are not there."""
    start = times[min(first, len(times) - 1)] + PLAYER_S
    stalled, played = 0.0, 0
    for at, n in zip(times, samples):
        stalled += max(0.0, at - (start + stalled + played / rate))
        played += n
    return stalled


def last_packet(k: int, span: int, shifts: list, t: float, rate: int, packet: int) -> int:
    """The call's packet holding the last sample of the server's k-th span of `span` samples, as the server counted
    them when it answered at `t`.  A server that put silence before the call's audio (`shifts`: the latest said by
    `t`, in ms, silence negative) counts its spans that much earlier in the call's own audio, and one that let
    audio go, that much later."""
    silence = next((-ms for when, ms in reversed(shifts) if when <= t), 0)
    return ((k + 1) * span - 1 - round(silence * rate / 1000)) // packet


def paced(rec: dict, frame: int, rate: int) -> dict:
    sends, audio, shifts = rec["sends"], rec["audio"], rec.get("shifts") or []
    done, edges, total = [], [], 0
    for at, n in audio:  # output frame k is complete when the samples reach (k + 1) frames
        total += n
        whole = min(total // frame, len(sends))
        if whole > len(done):
            done += [at] * (whole - len(done))
            edges.append(whole - 1)
    answers = {k: j for k, d in enumerate(done) if 0 <= (j := last_packet(k, frame, shifts, d, rate, frame)) < len(sends)}
    lat = [done[k] - sends[j][2] for k, j in answers.items()]
    ref = {k: sends[j][2] + frame / rate for k, j in answers.items()}
    lo, hi = int(len(done) * 0.1), math.ceil(len(done) * 0.9)
    window = [k for k in edges if lo <= k < hi and k in ref]
    rtf = drift = None
    if len(window) >= 2:
        x = np.array([ref[k] for k in window]) - ref[window[0]]
        y = np.array([done[k] for k in window]) - done[window[0]]
        dx = x - x.mean()
        if (spread := float(np.sum(dx**2))) > 0:
            rtf = float(np.sum(dx * (y - y.mean())) / spread)
            drift = (rtf - 1) * float(x[-1])
    dry = stall([a for a, _ in audio], [n for _, n in audio], rate, 1) if audio else None
    owed = len(sends) - len(done)
    # At hang-up a server may still owe what it had not yet stepped (vLLM-Omni's bar: DEFICIT frames), or the one
    # packet it was filling: a server that sends five frames a packet owes five without missing a beat.
    allowed = max(DEFICIT, math.ceil(max((n for _, n in audio), default=0) / frame))
    real = rtf is not None and rtf <= 1.01 and abs(drift) <= 0.2 and dry == 0 and 0 <= owed <= allowed
    return {"lat": lat, "whole": real, "rtf": rtf, "drift": drift, "dry": dry, "owed": owed}


def united(rec: dict, unit: float, rate: int, packet: int) -> dict:
    """A unit call's lag, unit by unit: the server saying unit k is answered, less the send completing of the
    packet that holds its last sample.  A server that put silence before the call's audio (`shifts`, the latest
    said before the unit was answered) cut its units that much earlier in the call's own audio."""
    sends, per = rec["sends"], round(unit * rate)
    shifts = rec.get("shifts") or []
    at = {}
    for k, t in rec["units"]:
        at.setdefault(int(k), t)
    lat, expected = [], 0
    for k in range(len(sends) * packet // per + 1):
        last = last_packet(k, per, shifts, at.get(k, math.inf), rate, packet)
        if last >= len(sends):
            break  # the call ended inside it
        expected += 1
        if k in at:
            lat.append(at[k] - sends[last][2])
    return {"lat": lat, "whole": expected > 0 and len(lat) == expected, "units": expected, "answered": len(lat)}


def read_call(rec: dict, wire: str) -> dict:
    """One call: let in or not, whole or not, and its latency's p99 in seconds."""
    w = WIRES[wire]
    out = {"call": rec["call"], "measured": rec["measured"], "in": "picked" in rec and bool(rec["sends"])}
    out["refused"] = rec.get("refused")
    out["error"] = rec.get("error") or (rec["errors"][0][1] if rec.get("errors") else None)
    if rec.get("cut"):
        out["error"] = out["error"] or "hung up on at the table's end"
    if not out["in"]:
        return out | {"whole": False, "p99": None}
    r = paced(rec, w.frame, w.rate) if w.paced else united(rec, w.unit, w.rate, w.packet)
    lat = r.pop("lat")
    return out | r | {"p50": pct(lat, 0.5), "p99": pct(lat, 0.99), "n": len(lat)}


def read_run(d: Path) -> dict:
    """A run's calls, read; and whether its caller kept time."""
    meta = json.loads((d / "run.json").read_text())
    recs = []
    for f in sorted([*d.glob("calls-*.jsonl"), *d.glob("calls-*.jsonl.gz")]):
        opener = gzip.open if f.suffix == ".gz" else open
        with opener(f, "rt") as fh:
            recs += [json.loads(line) for line in fh if line.strip()]
    calls = [read_call(r, meta["wire"]) for r in recs]
    lateness = np.array([s[1] - s[0] for r in recs for s in r["sends"]] or [0.0])
    caller = {"p99_ms": round(1e3 * float(np.percentile(lateness, 99)), 2),
              "p999_ms": round(1e3 * float(np.percentile(lateness, 99.9)), 2)}  # fmt: skip
    caller["ok"] = caller["p99_ms"] <= 1e3 * CALLER_P99 and caller["p999_ms"] <= 1e3 * CALLER_P999
    loops = [json.loads(f.read_text()) for f in sorted(d.glob("loop-*.json"))]
    caller["loop_p99_ms"] = max((x["p99"] for x in loops), default=None)  # the worst worker's: how late it woke
    if any(meta.get("exit") or []):
        caller["ok"] = False
        caller["why"] = f"a worker exited {meta['exit']}"
    # A measured call with no record is lost; calls due after `until` are never dialled, by design.
    missing = meta["table"]["measured"] - sum(r["measured"] for r in recs)
    return {"dir": str(d), "meta": meta, "calls": calls, "caller": caller, "missing": missing}


def system(run: dict) -> str:
    return run["meta"]["note"].get("system") or run["meta"]["wire"]


def attainment(run: dict, budget_s: float) -> float:
    """Good measured calls over the measured calls of the table: a call not written down failed."""
    measured = run["meta"]["table"]["measured"]
    good = sum(c["measured"] and c["in"] and c["whole"] and not c["error"] and c["p99"] <= budget_s
               for c in run["calls"])  # fmt: skip
    return good / measured if measured else 0.0


def capacity(points: list[tuple[float, float]], target: float) -> tuple[float, str]:
    """The load at which attainment falls through `target`, between the two loads that bracket it: (load, how)."""
    points = sorted(points)
    if not points or points[0][1] < target:
        return 0.0, f"below {points[0][0]:g}" if points else "no runs"
    for (l0, a0), (l1, a1) in zip(points, points[1:]):
        if a1 < target:
            return l0 + (l1 - l0) * (a0 - target) / (a0 - a1), f"{l0:g}..{l1:g}"
    return points[-1][0], f"at least {points[-1][0]:g}"


def floor(runs: list[dict]) -> float | None:
    """F: one call alone on the fastest of the systems' configurations, as the median of its serial calls' p99."""
    by = collections.defaultdict(list)
    for r in runs:
        if r["caller"]["ok"] and r["meta"]["table"]["kind"] == "serial":
            by[system(r), r["meta"]["note"].get("config", "-")] += [c["p99"] for c in r["calls"] if c["measured"] and c["whole"] and c["p99"] is not None]
    return min((pct(v, 0.5) for v in by.values() if v), default=None)


def curves(runs: list[dict], floor_s: float, target: float, budgets=BUDGETS) -> dict:
    """Every system's C(B).  Several runs at one load are averaged; a system with several configurations (its
    `note` says `config`) is given, at each budget, the best of them."""
    by = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    for r in runs:
        if r["caller"]["ok"] and r["meta"]["table"]["kind"] == "poisson":
            cfg = r["meta"]["note"].get("config", "-")
            for b in budgets:
                by[system(r)][cfg][b].append((r["meta"]["table"]["load"], attainment(r, floor_s + b / 1e3)))
    out = {}
    for s, cfgs in by.items():
        out[s] = {}
        for b in budgets:
            best = (0.0, "no runs", "-")
            for cfg, at in cfgs.items():
                mean = collections.defaultdict(list)
                for load, a in at[b]:
                    mean[load].append(a)
                c, how = capacity([(load, sum(v) / len(v)) for load, v in mean.items()], target)
                if c > best[0] or best[1] == "no runs":
                    best = (c, how, cfg)
            out[s][b] = {"capacity": round(best[0], 1), "between": best[1], "config": best[2]}
    return out


def plot(table: dict, path: str, floor_s: float, target: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.6))
    for s, row in table.items():
        b = [x for x in sorted(row) if not row[x]["between"].startswith("below")]  # unmeasured is not drawn as 0
        ax.plot(b, [row[x]["capacity"] for x in b], marker="o", label=s)
    ax.set_xscale("log")
    ax.set_xticks(BUDGETS)
    ax.set_xticklabels([str(x) for x in BUDGETS])
    ax.set_xlabel(f"engine latency budget B (ms over the model's floor F = {1e3 * floor_s:.0f} ms)")
    ax.set_ylabel(f"calls carried, {100 * target:g}% good (Erlangs)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--floor", type=float, help="F, ms: the model's own latency, one call alone.  Unless said, the "
                   "least over the systems of the median per-call p99 of their serial runs among RUNS")
    p.add_argument("--target", type=float, default=0.99, help="share of calls that must be good")
    p.add_argument("--plot", help="write the curves here (.svg, .png)")
    p.add_argument("--json", help="write every run's reading and the curves here")
    a = p.parse_args(argv)
    runs = [read_run(d) for d in a.runs]
    if a.floor is None:
        a.floor = 1e3 * (floor(runs) or 0.0)
    f = a.floor / 1e3
    for r in runs:
        cs, m = r["calls"], r["meta"]
        inn = [c for c in cs if c["measured"] and c["in"]]
        p99 = [c["p99"] for c in inn if c["p99"] is not None]
        print(
            f"{system(r)} {m['note'].get('config', '-')} load {m['table'].get('load')}: "
            f"{m['table']['measured']} measured, {len(inn)} in, {sum(c['whole'] for c in inn)} whole, "
            f"{sum(bool(c['refused']) for c in cs if c['measured'])} refused, "
            f"{sum(bool(c['error']) for c in cs if c['measured'])} failed, {r['missing']} missing; "
            f"per-call p99 median {1e3 * (pct(p99, 0.5) or 0):.0f} ms; caller p99 {r['caller']['p99_ms']} ms"
            + ("" if r["caller"]["ok"] else " LATE CALLER, left out")
            + " | good " + " ".join(f"{b}:{attainment(r, f + b / 1e3):.3f}" for b in (50, 100, 150, 300, 500))
        )
    table = curves(runs, f, a.target)
    print("C(B), Erlangs carried with", f"{100 * a.target:g}% of calls good; B in ms over F = {a.floor:g} ms")
    print("system", *BUDGETS, sep="\t")
    for s, row in table.items():
        # Below the least load run is not none: it is unmeasured, and said so.
        print(s, *(f"<{row[b]['between'][6:]}" if row[b]["between"].startswith("below") else f"{row[b]['capacity']:g}"
                   for b in BUDGETS), sep="\t")  # fmt: skip
    if a.plot:
        plot(table, a.plot, f, a.target)
    if a.json:
        slim = [{k: v for k, v in r.items()} for r in runs]
        Path(a.json).write_text(json.dumps({"floor_ms": a.floor, "target": a.target, "curves": table, "runs": slim}))


if __name__ == "__main__":
    main()
