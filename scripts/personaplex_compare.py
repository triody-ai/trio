"""The PersonaPlex runs of scripts/pod_personaplex_vs_vllm_omni.sh, in a table: vLLM-Omni's measures and cesium's.

    python scripts/personaplex_compare.py results > table.md     # the run's directory, or raw.tgz unpacked

A run is <dir>/<engine>/n<N>/, or <dir>/<engine>-split<N>/ where the N calls were driven by several drivers
at once, one a subdirectory: load-result.json (vLLM-Omni's driver, with `raw` kept by
scripts/personaplex_load.py), gpu.csv (nvidia-smi every 200 ms), cpu.json (CPU seconds of the server's
processes over the level) and, for cesium, journal.json (what the engine did: GET /journal).

vLLM-Omni's measures are the driver's own fields, as #8329 reports them: client RTF (p50 over sessions), the
fitted send-relative RTF and lag drift, playout stalls, and its strict real time (every session RTF <= 1.01, drift
<= 200 ms, no stall of the steady player).  Ours are taken from the same packets: a frame's latency is from the
microphone having given it (the send of input frame k completing) to the speaker having all of output frame k
(the packet that completes its 1920 samples arriving), and a frame is late when that is more than a frame, 80 ms:
the next frame was already there.  That is what a person on the call hears, frame by frame, and chunked output
is charged for the frames it holds back.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

FRAME, PERIOD = 1920, 0.08


def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, math.ceil(q * len(xs)) - 1))]


def frames(raw: dict) -> list[float]:
    """Each output frame's latency, seconds: its last sample arriving, less its input frame's send completing."""
    sends, out, total, k = raw["sends"], [], 0, 0
    for at, n in raw["packets"]:
        total += n
        while k < len(sends) and (k + 1) * FRAME <= total:
            out.append(at - sends[k][2])
            k += 1
    return out


def results(d: Path) -> list[Path]:
    return (
        [d / "load-result.json"]
        if (d / "load-result.json").exists()
        else sorted(f for f in d.glob("*/load-result.json") if f.parent.name != "warm")
    )


def level(d: Path) -> dict:
    rows = []
    for f in results(d):
        r = json.loads(f.read_text())
        rows += r["sessions"] if "sessions" in r else r["rows"]
    lat, ttfp, text = [], [], []
    for row in rows:
        raw = row.get("raw") or {}
        if raw.get("sends"):
            lat += frames(raw)
            if raw["text"]:
                text.append(raw["text"][0] - raw["sends"][0][1])
        if row.get("client_first_audio_after_stream_start_ms") is not None:
            ttfp.append(row["client_first_audio_after_stream_start_ms"])

    def field(key):
        return [row[key] for row in rows if isinstance(row.get(key), (int, float))]

    rtf, srtf, drift = field("client_stream_rtf"), field("server_stream_rtf"), field("stream_lag_drift_ms")
    steady, strict = field("steady_playout_stall_ms"), field("playout_stall_ms")
    strict_ok = sum(
        1
        for row in rows
        if row.get("ok")
        and isinstance(row.get("server_stream_rtf"), float)
        and row["server_stream_rtf"] <= 1.01
        and abs(row.get("stream_lag_drift_ms") or 0) <= 200
        and row.get("steady_playout_stall_ms") == 0
    )
    out = {
        "sessions": len(rows),
        "ok": sum(bool(row.get("ok")) for row in rows),
        "errors": sorted({str(row.get("error")) for row in rows if row.get("error")})[:4],
        "client_rtf_p50": pct(rtf, 0.5),
        "stream_rtf_p50": pct(srtf, 0.5),
        "stream_rtf_max": max(srtf, default=None),
        "drift_ms_max": max(drift, default=None),
        "steady_stalled": sum(s > 0 for s in steady),
        "steady_stall_ms": sum(steady),
        "strict_stalled": sum(s > 0 for s in strict),
        "realtime_sessions": strict_ok,
        "ttfp_ms_p50": pct(ttfp, 0.5),
        "ttfp_ms_max": max(ttfp, default=None),
        "first_text_ms_p50": None if not text else 1000 * pct(text, 0.5),
        "frames": len(lat),
        "latency_ms": {
            q: None if not lat else 1000 * pct(lat, v) for q, v in (("p50", 0.5), ("p90", 0.9), ("p99", 0.99))
        },
        "latency_ms_max": 1000 * max(lat) if lat else None,
        "late_frames": sum(x > PERIOD for x in lat),
    }
    if (g := d / "gpu.csv").exists():
        util, mem = [], []
        for line in g.read_text().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit():
                util.append(float(parts[0]))
                mem.append(float(parts[1]))
        out["gpu_util_mean"] = sum(util) / len(util) if util else None
        out["gpu_mem_gib_max"] = max(mem) / 1024 if mem else None
    if (c := d / "cpu.json").exists():
        out["cpu"] = json.loads(c.read_text())
    if (j := d / "journal.json").exists():
        out["journal"] = json.loads(j.read_text())
    return out


def fmt(x, nd=1) -> str:
    return "–" if x is None else f"{x:.{nd}f}"


def main(root: str) -> None:
    root_ = Path(root)
    runs = {}
    for engine in ("vllm-omni", "vllm-omni-again", "cesium", "cesium-again"):
        for d in sorted((root_ / engine).glob("n*"), key=lambda p: int(p.name[1:])):
            if results(d):
                runs.setdefault(engine, {})[int(d.name[1:])] = level(d)
        for d in sorted(root_.glob(f"{engine}-split[0-9]*"), key=lambda p: int(p.name.rsplit("split", 1)[1])):
            if results(d):
                n = int(d.name.rsplit("split", 1)[1])
                runs.setdefault(f"{engine}, {len(results(d))} drivers", {})[n] = level(d)
    (root_ / "summary.json").write_text(json.dumps(runs, indent=1))
    print("| engine | N | ok | client RTF p50 | stream RTF p50 / max | drift max ms | stalled (steady) | real time |")
    print("|---|---|---|---|---|---|---|---|")
    for engine, levels in runs.items():
        for n, s in levels.items():
            print(
                f"| {engine} | {n} | {s['ok']}/{s['sessions']} | {fmt(s['client_rtf_p50'], 3)} | "
                f"{fmt(s['stream_rtf_p50'], 3)} / {fmt(s['stream_rtf_max'], 3)} | {fmt(s['drift_ms_max'], 0)} | "
                f"{s['steady_stalled']} ({fmt(s['steady_stall_ms'], 0)} ms) | {s['realtime_sessions']}/{s['sessions']} |"
            )
    print()
    print(
        "| engine | N | TTFP p50 / max ms | frame latency p50 / p90 / p99 / max ms | late frames | GPU util | GPU mem GiB | server CPU s |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for engine, levels in runs.items():
        for n, s in levels.items():
            lat = s["latency_ms"]
            cpu = sum(s["cpu"]["procs"].values()) if s.get("cpu") else None
            late = f"{s['late_frames']} of {s['frames']} ({100 * s['late_frames'] / max(1, s['frames']):.2f} %)"
            print(
                f"| {engine} | {n} | {fmt(s['ttfp_ms_p50'], 0)} / {fmt(s['ttfp_ms_max'], 0)} | "
                f"{fmt(lat['p50'], 0)} / {fmt(lat['p90'], 0)} / {fmt(lat['p99'], 0)} / {fmt(s['latency_ms_max'], 0)} | "
                f"{late} | {fmt(s.get('gpu_util_mean'), 0)} % | {fmt(s.get('gpu_mem_gib_max'), 1)} | {fmt(cpu, 0)} |"
            )
    cesium = {(e, n): s for e, levels in runs.items() if e.startswith("cesium") for n, s in levels.items()}
    if any("journal" in s for s in cesium.values()):
        print()
        names = sorted({n for s in cesium.values() for n in (s.get("journal") or {}).get("steppers", {})})
        print(
            "| engine | N | "
            + " | ".join(f"{n} batch p50 / p99 ms (rows)" for n in names)
            + " | mic→PCM made p50 / p99 ms | slow steps | GC pauses (max ms) | server CPU s |"
        )
        print("|---|---|" + "---|" * (len(names) + 4))
        for (e, n), s in cesium.items():
            j = s.get("journal") or {}
            cells = []
            for name in names:
                st = j.get("steppers", {}).get(name)
                cells.append(
                    "–"
                    if not st
                    else f"{1e3 * st['seconds']['p50']:.1f} / {1e3 * st['seconds']['p99']:.1f} ({st['rows']['p50']:.0f})"
                )
            # The speaker's stream, not the text: a frame is heard when its PCM is made.
            made = next((v for k, v in j.get("given_to_made", {}).items() if k.endswith(".pcm")), None)
            made_s = "–" if not made else f"{1e3 * made['p50']:.1f} / {1e3 * made['p99']:.1f}"
            gc = j.get("collector", {})
            gc_s = f"{gc.get('pauses', '–')} ({fmt(1e3 * gc['seconds']['max'], 0) if gc.get('seconds') else '–'})"
            cpu = sum((s.get("cpu") or {}).get("procs", {}).values()) if s.get("cpu") else None
            print(
                f"| {e} | {n} | "
                + " | ".join(cells)
                + f" | {made_s} | {j.get('slow_steps', '–')} | {gc_s} | {fmt(cpu, 1)} |"
            )


if __name__ == "__main__":
    main(sys.argv[1])
