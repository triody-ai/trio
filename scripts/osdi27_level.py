"""One run of a PersonaPlex level for the OSDI '27 evaluation (plan/OSDI27-EVAL.md), read into what is kept in git.

    python scripts/osdi27_level.py RAW OUT --n 128     # RAW: the driver's output dir; OUT: the run's dir in git

RAW holds load-result.json as vLLM-Omni's driver wrote it, with every packet (`raw`, scripts/personaplex_load.py),
and stays out of git.  OUT gets `sessions.json` (the driver's rows without the packets) and `summary.json`, the
measures of the run:

* the driver's bar, a call at a time (`real`): stream RTF at most 1.01, drift at most 200 ms, the steady player
  never dry, accepted by the driver.  `refused` calls were never let in; `stalled` ran dry; `drift` drifted; `extra`
  were answered with more frames than they sent, the one check the bar is read without (README of
  bench/results/personaplex-vs-vllm-omni).
* a frame's latency (scripts/personaplex_compare.py): its input frame's send completing to the packet that
  completes its 1920 samples arriving; late past 80 ms.
* the driver's own lag (`lag_ms`): how long after its planned time each frame's send started, over every call.  A
  run whose driver is late measures the driver (the gate of L0).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

FRAME, PERIOD = 1920, 0.08


def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, math.ceil(q * len(xs)) - 1))]


def frames(raw: dict) -> list[float]:
    sends, out, total, k = raw["sends"], [], 0, 0
    for at, n in raw["packets"]:
        total += n
        while k < len(sends) and (k + 1) * FRAME <= total:
            out.append(at - sends[k][2])
            k += 1
    return out


def ms(x: float | None) -> float | None:
    return None if x is None else round(1000 * x, 1)


def summarize(rows: list[dict], n: int) -> dict:
    lat, ttfp, lag, real, stalled, drift, refused, extra = [], [], [], 0, 0, 0, 0, 0
    for r in rows:
        raw = r.get("raw") or {}
        sends = raw.get("sends") or []
        if not sends:
            refused += 1
            continue
        f = frames(raw)
        lat += f
        if f:
            ttfp.append(f[0])
        lag += [max(0.0, s[1] - s[0]) for s in sends]
        rtf, d = r.get("server_stream_rtf"), r.get("stream_lag_drift_ms")
        dry = r.get("steady_playout_stall_ms")
        if dry not in (0, 0.0, None):
            stalled += 1
        if d is not None and abs(d) > 200:
            drift += 1
        more = (r.get("frame_deficit") or 0) < 0  # the driver's acceptance: input frames less output frames
        extra += bool(more)
        on_time = isinstance(rtf, float) and rtf <= 1.01 and abs(d or 0) <= 200 and dry == 0
        real += on_time and (r.get("ok") or more)
    late = sum(x > PERIOD for x in lat)
    return {
        "n": n,
        "calls": len(rows),
        "real": real,
        "refused": refused + max(0, n - len(rows)),
        "stalled": stalled,
        "drift": drift,
        "extra": extra,
        "held": real >= 0.9 * n,
        "all": real == n,
        "frames": len(lat),
        "late_frames": late,
        "late_share": round(late / len(lat), 5) if lat else None,
        "latency_ms": {q: ms(pct(lat, p)) for q, p in (("p50", 0.5), ("p90", 0.9), ("p99", 0.99), ("max", 1.0))},
        "ttfp_ms_p50": ms(pct(ttfp, 0.5)),
        "lag_ms": {q: ms(pct(lag, p)) for q, p in (("p50", 0.5), ("p99", 0.99), ("max", 1.0))},
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--note", action="append", default=[], help="key=value, kept in summary.json")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    f = a.raw / "load-result.json"
    result = json.loads(f.read_text()) if f.exists() else {"sessions": []}
    rows = result.get("sessions", [])
    s = summarize(rows, a.n)
    s.update(dict(kv.split("=", 1) for kv in a.note))
    kept = {k: v for k, v in result.items() if k != "sessions"}
    kept["sessions"] = [{k: v for k, v in r.items() if k != "raw"} for r in rows]
    (a.out / "sessions.json").write_text(json.dumps(kept, indent=0))
    (a.out / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s))


if __name__ == "__main__":
    main()
