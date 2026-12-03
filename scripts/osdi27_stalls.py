"""When the calls of a run ran dry: in the settle of a table of real arrivals or after it (plan/OSDI27-EVAL.md, L4).

    python scripts/osdi27_stalls.py RAW_RUN_DIR... [--settle 5]

A table of real arrivals opens on a system already at its mean: the calls open when its window opens are let in
over its first `--settle` seconds (scripts/osdi27_arrivals.py), a burst of joins the Poisson process never makes
again.  A call that ran dry did so at its longest gap between two audio packets; that gap is dated from the first
audio of the run.  One line of JSON a run: the calls that ran dry in the settle (and a second after) and after it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--settle", type=float, default=5.0)
    a = p.parse_args()
    for run in a.runs:
        if not (run / "load-result.json").exists():
            continue
        d = json.loads((run / "load-result.json").read_text())
        rows = [r for v in d.values() if isinstance(v, list) and v and isinstance(v[0], dict) and "steady_playout_stalled" in v[0] for r in v]
        firsts = [r["audio_packet_timeline"][0]["received_at_s"] for r in rows if r.get("audio_packet_timeline")]
        if not firsts:
            print(json.dumps({"run": str(run), "audio": 0}))
            continue
        t0, early, late = min(firsts), [], []
        for r in rows:
            tl = [x["received_at_s"] for x in r.get("audio_packet_timeline") or []]
            if not r.get("steady_playout_stalled") or len(tl) < 2:
                continue
            i = max(range(1, len(tl)), key=lambda i: tl[i] - tl[i - 1])
            (early if tl[i - 1] - t0 < a.settle + 1.0 else late).append(round(tl[i - 1] - t0, 1))
        print(json.dumps({"run": str(run), "calls": len(rows), "dry": len(early) + len(late), "in_settle": len(early),
                          "after": len(late)}))


if __name__ == "__main__":
    main()
