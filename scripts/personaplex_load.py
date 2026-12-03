"""vLLM-Omni's PersonaPlex load driver, run as it is against either server, with every packet kept.

The driver is theirs, unchanged: `tests/e2e/online_serving/personaplex_realtime_duplex.py` at the head of
vllm-project/vllm-omni#8329 (e9f387327a0071d10195043860149030469b485a), the tool behind every number that pull
request publishes.  It is loaded from where vLLM-Omni is checked out and run in vLLM-Omni's environment.

    python scripts/personaplex_load.py --driver DRIVER --wire cesium -- --url ws://127.0.0.1:8000/v1/realtime \
        --model nvidia/personaplex-7b-v1 --input-wav clip.wav --sessions 16 --drain-s 20 ...

Two things are added, and nothing of its pacing, clocks or arithmetic is touched:

* `--wire cesium` speaks to cesium's /v1/realtime what the driver says to vLLM-Omni's.  The words differ, not
  what is said: cesium takes PCM16 where the driver sends float32 (the clip is PCM16, so the conversion is
  exact), names a voice without `.pt`, is told a call is over by `input_audio_buffer.commit` where vLLM-Omni has
  `session.close`, greets on connect and picks the call up (`session.updated`) once the model has read its
  prompt, which is when vLLM-Omni says `session.created`.  Its audio events carry no `response_id`,
  `sample_rate_hz` or vLLM-Omni's runtime metadata, and the driver's acceptance asks for all three: they are
  stamped on as they arrive.  The `scheduler_data_plane` check is vLLM-Omni's proof of its own data path and
  says nothing of cesium's; the stamp waives it.
* `--per-driver M` runs the N sessions as ceil(N / M) drivers at once, each a process of its own, and merges
  their rows into one load-result.json (each row says which `driver` it came from).  One driver is one asyncio
  loop in one Python process: past about 48 sessions on a 26-vCPU container its own sends start up to 0.4 s
  late against either server, and what it measures is itself.
* With several drivers, their calls start in one tick (`align`), and with `--jitter-ms` each frame is sent up
  to that late; `--arrivals` gives every call a time of its own to come and a length (scripts/osdi27_arrivals.py),
  counted from one start all the drivers share.
* A driver does not collect cycles while it runs.  What it keeps of a call grows with the call, and on calls
  of 200 s the collector's full passes stopped each driver for about 0.4 s at a time: every call it carried
  sent its frames that late, and was counted stalled against the server.
* Every session's row keeps `raw`: when each audio packet arrived and how many samples it held, when each
  text delta arrived, and the driver's own send times, so any measure can be taken afterwards from the run
  (scripts/personaplex_compare.py takes cesium's).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import gc
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

RATE = 24_000


def load(path: str):
    spec = importlib.util.spec_from_file_location("personaplex_realtime_duplex", path)
    driver = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = driver
    spec.loader.exec_module(driver)
    return driver


def keep_raw(driver) -> None:
    measured = driver._load_metrics

    def metrics(client, sends):
        out = measured(client, sends)
        packets, text = [], []
        for event, at in zip(client.events.events, client.events.event_received_at_s, strict=True):
            kind = event.get("type")
            if kind in driver.AUDIO_DELTA_EVENT_TYPES:
                try:
                    n = len(base64.b64decode(event.get("delta") or "")) // 2
                except ValueError:
                    continue
                if n:
                    packets.append([at, n])
            elif kind in driver.TEXT_DELTA_EVENT_TYPES and str(event.get("delta") or "").strip():
                text.append(at)
        out["raw"] = {"packets": packets, "text": text, "sends": [list(s) for s in sends]}
        return out

    driver._load_metrics = metrics


def lift_session_cap(driver) -> None:
    """The driver at that head refuses more than 64 sessions, and #8329 reports 80 to 128 with it: the cap is
    lifted here, and no other check is."""
    parse = driver.parse_args

    def parse_args(argv=None):
        argv = list(sys.argv[1:] if argv is None else argv)
        n = None
        if "--sessions" in argv:
            i = argv.index("--sessions") + 1
            n, argv[i] = int(argv[i]), str(min(int(argv[i]), 64))
        args = parse(argv)
        if n is not None:
            args.sessions = n
        return args

    driver.parse_args = parse_args


def cesium_wire(driver) -> None:
    probe = driver.RawRealtimeProbe
    send = probe.send

    async def said(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "session.update":
            asked = event.get("session", {})
            voice = str(asked.get("voice") or "").removesuffix(".pt")
            event = {
                "type": "session.update",
                "session": {"voice": voice, "instructions": asked.get("instructions", "")},
            }
        elif kind == "input_audio_buffer.append":
            f32 = np.frombuffer(base64.b64decode(event["audio"]), dtype="<f4")
            pcm = np.clip(np.round(f32 * 32768.0), -32768, 32767).astype("<i2")
            event = {"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm.tobytes()).decode()}
        elif kind == "session.close":
            await send(self, {"type": "input_audio_buffer.commit"})
            self.events.add({"type": "session.closed"})
            return
        await send(self, event)

    async def heard(self) -> None:
        call, period_ms = None, None
        try:
            while True:
                raw = await self._ws.recv()
                if not isinstance(raw, str):
                    continue
                event = json.loads(raw)
                if not isinstance(event, dict):
                    continue
                kind, session = event.get("type"), event.get("session") or {}
                if kind == "session.created":
                    heard = session.get("input_audio") or {}
                    period_ms = round(1000 * heard.get("frame", 0) / heard.get("rate", RATE))
                    event = {**event, "type": "cesium.session.greeted"}
                elif kind == "session.updated" and call is None and "voice" in session:
                    call = session["id"]
                    capabilities = {"chunk_period_ms": period_ms, "supports_multi_session_same_replica": True}
                    event = {"type": "session.created", "session": {**session, "capabilities": capabilities}}
                elif kind == "session.updated":
                    event = {**event, "type": "cesium.session.updated"}
                elif kind in driver.AUDIO_DELTA_EVENT_TYPES:
                    waived = {
                        "runtime_impl": "scheduler_data_plane",
                        "uses_model_runner_scheduler": True,
                        "runner_kv_backed": True,
                    }
                    event = {
                        **event,
                        "sample_rate_hz": RATE,
                        "response_id": f"cesium-{call}",
                        "metadata": {"vllm_omni": waived},
                    }
                self.events.add(event)
        except driver.ConnectionClosed:
            return

    probe.send = said
    probe._read_events = heard


def jitter(driver, most_ms: float, seed: int) -> None:
    """Every frame sent up to `most_ms` after its time, uniformly: the network between caller and server.  The
    grid is the driver's own and stays where it was, so the jitter does not add up; the lateness it reports is
    the jitter's."""
    paced = driver._paced_load_frames
    rng = random.Random(seed)

    async def sleep(seconds: float) -> None:
        await asyncio.sleep(seconds + rng.uniform(0.0, most_ms / 1000))

    async def jittered(*args, **kw):
        return await paced(*args, **{**kw, "sleep": sleep})

    driver._paced_load_frames = jittered


def arrivals(driver, rows: list[dict], sync: Path | None = None, drivers: int = 1) -> None:
    """Each call comes at a time of its own and lasts as long as it does (`rows`, scripts/osdi27_arrivals.py:
    `start_s` from the run's start, `seconds` of microphone): it is let in then, past the barrier the driver
    holds every call at, and starts its grid on its own, at a phase against the server's beat that is its own.
    With `sync`, the run's start is every driver's (`together`), so a call's phase is the table's."""
    run, shared = driver._run_load_session, {}

    async def session(args, pcm, index, ready, start):
        ready.set_result(None)  # the driver's barrier: this call does not wait for the others, nor they for it
        if sync is None:
            t0 = await asyncio.shield(start)
        else:
            if "start" not in shared:
                shared["start"] = asyncio.ensure_future(together(start, sync, drivers))
            t0 = await shared["start"]
        row = rows[index]
        await asyncio.sleep(max(0.0, t0 + row["start_s"] - time.monotonic()))
        mine = asyncio.get_running_loop().create_future()
        own: asyncio.Future = asyncio.get_running_loop().create_future()
        mine.add_done_callback(lambda _: own.done() or own.set_result(time.monotonic()))
        out = await run(args, pcm[: round(row["seconds"] * RATE)], index, mine, own)
        return {**out, "arrival": row}

    driver._run_load_session = session


async def together(start: asyncio.Future, sync: Path, drivers: int) -> float:
    """When every driver's calls start: each driver, its calls let in, says when in `sync` (CLOCK_MONOTONIC is
    the machine's, not a process's), and all start a little after the last of them."""
    mine = await asyncio.shield(start)
    tmp = sync / f".{os.getpid()}"
    tmp.write_text(repr(mine))
    tmp.rename(sync / str(os.getpid()))
    give_up = time.monotonic() + 120
    while len([f for f in sync.iterdir() if not f.name.startswith(".")]) < drivers:
        if time.monotonic() > give_up:  # a driver that never said: start alone, and say so
            print(f"driver {os.getpid()}: not every driver said it was ready; starting alone", file=sys.stderr)
            return mine
        await asyncio.sleep(0.005)
    at = max(float(f.read_text()) for f in sync.iterdir() if not f.name.startswith(".")) + 0.05
    await asyncio.sleep(max(0.0, at - time.monotonic()))
    return at


def align(driver, sync: Path, drivers: int) -> None:
    """The calls of every driver start in one tick, as the driver's own calls do (`together`).  Drivers started
    together otherwise start apart by however long each took to let its calls in, and a server that keeps one
    beat sees a cohort a phase of its own."""
    run, shared = driver._run_load_session, {}

    async def session(args, pcm, index, ready, start):
        if "start" not in shared:
            shared["start"] = asyncio.ensure_future(together(start, sync, drivers))
        out = await run(args, pcm, index, ready, shared["start"])
        # A driver all of whose calls were refused (the last ones of a level past the door) is done at once: it
        # says it is ready before it goes, or every other driver waits out `together` and starts alone, its
        # calls' lag counted from the wait and their time on the server run out.
        await shared["start"]
        return out

    driver._run_load_session = session


def drivers(a: argparse.Namespace, rest: list[str]) -> int:
    """The sessions split over drivers started together, their rows merged as one run's.  With `--arrivals`,
    each driver takes its own slice of the table's calls."""
    i, o = rest.index("--sessions") + 1, rest.index("--output-dir") + 1
    n, out = int(rest[i]), Path(rest[o])
    k = math.ceil(n / a.per_driver)
    procs, first = [], 0
    (out / "sync").mkdir(parents=True, exist_ok=True)
    for j in range(k):
        args = list(rest)
        mine = n // k + (j < n % k)
        args[i], args[o] = str(mine), str(out / f"driver{j}")
        extra = ["--jitter-ms", str(a.jitter_ms), "--seed", str(a.seed + j)] if a.jitter_ms else []
        if a.arrivals:
            extra += ["--arrivals", str(a.arrivals), "--arrivals-from", str(first)]
        extra += ["--sync", str(out / "sync"), "--sync-drivers", str(k)]
        first += mine
        cmd = [sys.executable, __file__, "--driver", a.driver, "--wire", a.wire, *extra, "--", *args]
        procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL))
    codes = [proc.wait() for proc in procs]
    merged, rows = None, []
    for j in range(k):
        f = out / f"driver{j}" / "load-result.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        merged = merged or r
        rows += [{**row, "driver": j} for row in r["sessions"]]
        f.unlink()
    if merged is None:
        return max(codes)
    passed = sum(bool(row.get("ok")) for row in rows)
    merged.update(sessions=rows, requested_sessions=n, passed_sessions=passed, ok=passed == n, drivers=k)
    (out / "load-result.json").write_text(json.dumps(merged))
    print(json.dumps({key: v for key, v in merged.items() if key != "sessions"}))
    return max(codes)


def main() -> None:
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True, help="vLLM-Omni's personaplex_realtime_duplex.py")
    p.add_argument("--wire", choices=("vllm-omni", "cesium"), default="vllm-omni")
    p.add_argument("--per-driver", type=int, default=0, help="sessions a driver process; 0: one driver for all")
    p.add_argument("--jitter-ms", type=float, default=0.0, help="each frame sent up to this late, uniformly")
    p.add_argument("--seed", type=int, default=0, help="of the jitter")
    p.add_argument("--arrivals", type=Path, help="when each call comes and how long it lasts (osdi27_arrivals.py)")
    p.add_argument("--arrivals-from", type=int, default=0, help="this driver's first row of the table")
    p.add_argument("--sync", type=Path, help="where the drivers of one run say they are ready (`align`)")
    p.add_argument("--sync-drivers", type=int, default=1, help="how many drivers start together")
    a = p.parse_args(argv[:cut])
    rest = argv[cut + 1 :]
    if a.per_driver and "--sessions" in rest and int(rest[rest.index("--sessions") + 1]) > a.per_driver:
        sys.exit(drivers(a, rest))
    driver = load(a.driver)
    keep_raw(driver)
    lift_session_cap(driver)
    if a.wire == "cesium":
        cesium_wire(driver)
    if a.jitter_ms:
        jitter(driver, a.jitter_ms, a.seed)
    if a.arrivals:
        n = int(rest[rest.index("--sessions") + 1])
        rows = json.loads(a.arrivals.read_text())["calls"][a.arrivals_from : a.arrivals_from + n]
        arrivals(driver, rows, a.sync, a.sync_drivers)
    elif a.sync:
        align(driver, a.sync, a.sync_drivers)
    sys.argv = [a.driver, *rest]
    gc.disable()  # a pause of the driver's is a frame sent late, and charged to the server
    driver.main()


if __name__ == "__main__":
    main()
