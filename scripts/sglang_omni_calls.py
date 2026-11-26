"""MiniCPM-o 4.5 calls against SGLang-Omni's /v1/realtime, with SGLang-Omni's own client, read as cesium's are.

Run by scripts/hpc_sglang_omni_minicpm.sh in SGLang-Omni's environment, from its repository root (the client is
its `benchmarks.duplex.client.run_session`, unchanged: 16 kHz PCM16 in packets of 80 ms, each sent when its
audio starts, and every frame either way written down with the client's clock).

A call is `--seconds` of microphone: every `--period` seconds a question (the clips in turn, speech shipped in
SGLang-Omni's own tests) and then silence, for the model to answer in.  Call i of N opens
floor(i * period / N) + i / N seconds after the first, so the calls' seconds begin all over the second and
their questions all over the period.

The model takes its input a second at a time (a unit) and answers each: it listens, or it says a second of
speech.  The server says `sglang.unit.done` when a unit's answer has been sent.  What is read:

  lag       receipt of a unit's `sglang.unit.done`, less when the client had sent the packet holding the unit's
            last audio (SGLang-Omni's own `unit lag`, by its `benchmarks.duplex.serving.score_session`)
  late      a unit whose lag is over a second, or that was never answered: the next second was already given
  response  end of a question (its last packet sent) to the first audio of the first reply that begins after it
  rtf       a reply's audio: (last arrival - first arrival) / seconds of audio before the last piece
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import gc
import json
import math
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

from benchmarks.duplex.client import PACKET_MS, SAMPLE_RATE, SEND_RECEIPTS_FILE, run_session
from benchmarks.duplex.serving import score_session

PROFILE = "minicpmo-native-pr2377"  # SGLang-Omni's name for MiniCPM-o's wire: units of 1000 ms, 24 kHz out
UNIT = 1.0
LEAD = 1.0  # seconds of silence before the question, every period


def clip(path: str) -> np.ndarray:
    """A mono PCM16 wav as 16 kHz int16."""
    with wave.open(path) as f:
        assert f.getnchannels() == 1 and f.getsampwidth() == 2, path
        rate, pcm = f.getframerate(), np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
    if rate != SAMPLE_RATE:
        import soxr

        pcm = soxr.resample(pcm, rate, SAMPLE_RATE).astype(np.int16)
    return pcm


def microphone(clips: list[str], seconds: float, period: float) -> tuple[bytes, list[tuple[float, float]]]:
    """A call's microphone, and where its questions are: (start, end) in seconds."""
    mic = np.zeros(int(seconds * SAMPLE_RATE), dtype=np.int16)
    voices, turns = [clip(c) for c in clips], []
    for k in range(int(seconds // period)):
        voice, at = voices[k % len(voices)], int((k * period + LEAD) * SAMPLE_RATE)
        mic[at : at + len(voice)] = voice[: len(mic) - at]
        turns.append((at / SAMPLE_RATE, min(len(mic), at + len(voice)) / SAMPLE_RATE))
    return mic.tobytes(), turns


def starts(n: int, period: float) -> list[float]:
    return [math.floor(i * period / n) + i / n for i in range(n)]


def quantiles(values: list[float], scale: float = 1e3) -> dict:
    if not values:
        return {"count": 0}
    v = np.asarray(values) * scale
    return {
        "count": len(values),
        **{f"p{p}": round(float(np.percentile(v, p)), 1) for p in (50, 90, 99)},
        "max": round(float(v.max()), 1),
    }


def read(session: Path, turns: list[tuple[float, float]], seconds: float) -> dict:
    """What one call's trace says."""
    events = [json.loads(line) for line in (session / "continuous.jsonl").read_text().splitlines()]
    receipts = json.loads((session / SEND_RECEIPTS_FILE).read_text())["appends"]
    got = [e for e in events if e["direction"] == "receive"]
    kinds = [e["event"]["type"] for e in got]
    out: dict = {
        "accepted": "session.updated" in kinds,
        "denied": sum(e["direction"] == "admission" for e in events),  # HTTP 503 at the door
        "errors": [json.dumps(e["event"])[:300] for e in events if e["direction"] == "error"]
        + [json.dumps(e["event"].get("error"))[:300] for e in got if e["event"]["type"] == "error"],
        "packets": len(receipts),
    }
    if not receipts:
        return out
    t0 = receipts[0]["start_s"]
    sent = {r["seq"]: r["completed_s"] for r in receipts}
    # How late this client itself was with a packet: SGLang-Omni calls more than a packet a pacing violation.
    out["pacing_ms"] = round(max(r["start_s"] - t0 - r["seq"] * PACKET_MS / 1e3 for r in receipts) * 1e3, 1)
    out["opened"] = t0
    try:
        theirs = score_session(session, PROFILE, PACKET_MS / 1e3)
    except Exception as e:  # noqa: BLE001  a call that broke off has no reading, and says why
        out["errors"].append(f"score_session: {type(e).__name__}: {e}"[:300])
        return out
    out["units_expected"], out["lags"] = theirs["units_expected"], theirs["unit_lag_s"]
    out["replies"] = theirs["replies"]
    # A unit's answer and when: its media time is the input's, so unit k is the one starting at k seconds.
    done = {}
    for e in got:
        if e["event"]["type"] == "sglang.unit.done":
            media = e["event"]["sglang"]["media_time"]
            if media["duration_ms"] > 0:
                done[round(media["t_start_ms"] / 1e3 / UNIT)] = e["time_s"] - t0
    out["records"] = [[k, round(t, 4)] for k, t in sorted(done.items())]
    audio: dict[str, list[tuple[float, float]]] = {}
    said: dict[str, list[str]] = {}
    for e in got:
        ev = e["event"]
        if ev["type"] == "response.output_audio.delta":
            audio.setdefault(ev["response_id"], []).append(
                (e["time_s"], len(base64.b64decode(ev["delta"])) / 2 / 24000)
            )
        elif ev["type"] in ("response.output_audio_transcript.delta", "response.output_text.delta"):
            said.setdefault(ev["response_id"], []).append(ev["delta"])
    out["audio_s"] = round(sum(n for pieces in audio.values() for _, n in pieces), 2)
    out["speaking_units"] = len(
        {ev["sglang"]["unit_id"] for e in got if (ev := e["event"])["type"] == "response.output_audio.delta"}
    )
    out["said"] = ["".join(v) for v in said.values()]
    first = sorted(pieces[0][0] for pieces in audio.values())
    delays = []
    for k, (_, end) in enumerate(turns):
        asked = sent[min(len(sent), math.ceil(end * 1e3 / PACKET_MS)) - 1]
        until = t0 + (turns[k + 1][0] if k + 1 < len(turns) else seconds)
        answer = next((t for t in first if asked < t <= until), None)
        delays.append(None if answer is None else round(answer - asked, 4))
    out["response_delays"] = delays
    return out


async def gpu(samples: list[tuple[float, int]], stop: asyncio.Event) -> None:
    """The card, a reading a second: utilisation and memory in use."""
    while not stop.is_set():
        try:
            p = await asyncio.create_subprocess_exec(
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            line = (await p.communicate())[0].decode().splitlines()[0]
            samples.append(tuple(float(x) for x in line.split(",")))
        except (OSError, IndexError, ValueError):
            return
        try:
            await asyncio.wait_for(stop.wait(), 1.0)
        except asyncio.TimeoutError:
            pass


async def drive(a, pcm: bytes) -> tuple[float, list[tuple[float, int]]]:
    samples: list[tuple[float, int]] = []
    stop = asyncio.Event()
    watching = asyncio.ensure_future(gpu(samples, stop))
    t0 = time.perf_counter()

    async def call(i: int, at: float) -> None:
        await asyncio.sleep(max(0.0, t0 + at - time.perf_counter()))
        await run_session(
            a.url, pcm, trace_path=a.traces / f"{i:03d}" / "continuous.jsonl", timeout_s=a.seconds + 60, profile=PROFILE
        )

    await asyncio.gather(*(call(i, at) for i, at in enumerate(starts(a.sessions, a.period))))
    stop.set()
    await watching
    return t0, samples


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--url", default="ws://127.0.0.1:8000/v1/realtime")
    p.add_argument("--sessions", type=int, required=True)
    p.add_argument("--seconds", type=float, default=90.0)
    p.add_argument("--period", type=float, default=15.0)
    p.add_argument("--clip", action="append", required=True, help="a question, a mono PCM16 wav; repeatable")
    p.add_argument("--traces", type=Path, required=True, help="a new directory for every call's frames")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--note", action="append", default=[], metavar="KEY=VALUE", help="written into the result as given")
    a = p.parse_args()
    pcm, turns = microphone(a.clip, a.seconds, a.period)
    for i in range(a.sessions):
        (a.traces / f"{i:03d}").mkdir(parents=True)
        (a.traces / f"{i:03d}" / "input.pcm").write_bytes(pcm)
    gc.disable()  # a pause of the client's own reads as every call late together
    t0, samples = asyncio.run(drive(a, pcm))
    gc.enable()
    time.sleep(1.0)  # the trace writer's last lines
    calls = [read(a.traces / f"{i:03d}", turns, a.seconds) for i in range(a.sessions)]
    at = starts(a.sessions, a.period)
    good = [c for c in calls if "lags" in c]
    lags = [lag for c in good for lag in c["lags"]]
    expected = sum(c.get("units_expected", math.ceil(a.seconds / UNIT)) for c in calls if c["accepted"])
    late = expected - len(lags) + sum(lag > UNIT for lag in lags)
    # The units given while every call was open: from the last call's opening to the first call's end.
    lo, hi = max(at), min(at) + a.seconds
    steady = [
        c["lags"][n]
        for c, s in zip(calls, at)
        if "lags" in c and len(c["lags"]) == len(c["records"])
        for n, (k, _) in enumerate(c["records"])
        if lo <= s + (k + 1) * UNIT <= hi
    ]
    replies = [r for c in good for r in c["replies"]]
    delays = [d for c in good for d in c["response_delays"]]
    out = {
        "engine": "sglang-omni",
        **dict(n.split("=", 1) for n in a.note),
        "workload": {
            "sessions": a.sessions,
            "seconds": a.seconds,
            "period": a.period,
            "lead": LEAD,
            "clips": [Path(c).name for c in a.clip],
            "questions": turns,
            "starts": at,
            "packet_ms": PACKET_MS,
            "unit_s": UNIT,
        },
        "accepted": sum(c["accepted"] for c in calls),
        "refused": sum(not c["accepted"] for c in calls),
        "failed": {i: c["errors"] for i, c in enumerate(calls) if c["errors"]},
        "units": {"expected": expected, "answered": len(lags), "late": late, "late_fraction": late / max(1, expected)},
        "lag_ms": quantiles(lags),
        "steady": {
            "window_s": [lo, hi],
            "units": len(steady),
            "late": sum(lag > UNIT for lag in steady),
            "lag_ms": quantiles(steady),
        },
        "response_delay_ms": quantiles([d for d in delays if d is not None])
        | {"questions": len(delays), "unanswered": sum(d is None for d in delays)},
        "first_audio_ms": quantiles([r["first_audio_latency_s"] for r in replies]),
        "buffer_needed_ms": quantiles([r["startup_buffer_needed_s"] for r in replies]),
        "rtf": quantiles([r["real_time_factor"] for r in replies if r["real_time_factor"] is not None], 1.0),
        "replies": len(replies),
        "audio_s": round(sum(c["audio_s"] for c in good), 1),
        "speaking_units_fraction": sum(c["speaking_units"] for c in good) / max(1, len(lags)),
        "pacing_ms_max": max((c.get("pacing_ms", 0.0) for c in calls), default=0.0),
        "gpu": {
            "samples": len(samples),
            "utilization_pct_mean": round(float(np.mean([s[0] for s in samples])), 1) if samples else None,
            "utilization_pct_max": max((s[0] for s in samples), default=None),
            "memory_used_mib_max": max((s[1] for s in samples), default=None),
        },
        "said": calls[0].get("said", []) if calls else [],
        "calls": [
            {
                "start": s,
                "accepted": c["accepted"],
                "denied": c["denied"],
                "units": len(c.get("lags", [])),
                "late": sum(lag > UNIT for lag in c.get("lags", [])),
                "lag_ms": [round(lag * 1e3, 1) for lag in c.get("lags", [])],
                "records": c.get("records", []),
                "response_delays": c.get("response_delays", []),
                "audio_s": c.get("audio_s"),
                "pacing_ms": c.get("pacing_ms"),
            }
            for c, s in zip(calls, at)
        ],
    }
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    brief = {k: out[k] for k in ("accepted", "refused", "units", "lag_ms", "steady", "response_delay_ms", "rtf", "gpu")}
    print(json.dumps({"sessions": a.sessions, **brief, "pacing_ms_max": out["pacing_ms_max"]}))


if __name__ == "__main__":
    main()
