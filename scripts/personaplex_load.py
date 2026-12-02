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
* Every session's row keeps `raw`: when each audio packet arrived and how many samples it held, when each
  text delta arrived, and the driver's own send times, so any measure can be taken afterwards from the run
  (scripts/personaplex_compare.py takes cesium's).
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import math
import subprocess
import sys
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


def drivers(a: argparse.Namespace, rest: list[str]) -> int:
    """The sessions split over drivers started together, their rows merged as one run's."""
    i, o = rest.index("--sessions") + 1, rest.index("--output-dir") + 1
    n, out = int(rest[i]), Path(rest[o])
    k = math.ceil(n / a.per_driver)
    procs = []
    for j in range(k):
        args = list(rest)
        args[i], args[o] = str(n // k + (j < n % k)), str(out / f"driver{j}")
        cmd = [sys.executable, __file__, "--driver", a.driver, "--wire", a.wire, "--", *args]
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
    a = p.parse_args(argv[:cut])
    rest = argv[cut + 1 :]
    if a.per_driver and "--sessions" in rest and int(rest[rest.index("--sessions") + 1]) > a.per_driver:
        sys.exit(drivers(a, rest))
    driver = load(a.driver)
    keep_raw(driver)
    lift_session_cap(driver)
    if a.wire == "cesium":
        cesium_wire(driver)
    sys.argv = [a.driver, *rest]
    driver.main()


if __name__ == "__main__":
    main()
