"""PersonaPlex calls against vLLM-Omni's duplex endpoint, with vLLM-Omni's own client, timed as trio's are.

Run by scripts/modal_trio_compare.py::calls in vLLM-Omni's environment.  The workload is the ruler's `call`
(python/trio_engine/bench/workloads/call.json): the same clip a frame every 80 ms, the same persona with a mark of
its own, the same clock started `settle` seconds after the line opens, shared by calls that come in together.
What it writes are the ruler's records, [session, pos, t, n] a frame of audio back, and how late this client
itself was giving each frame; trio_engine.bench.ruler reads them.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import struct
import time
import wave

from vllm_omni.clients.duplex import DuplexClient
from vllm_omni.clients.personaplex import create_duplex_session_config

FRAME, RATE = 1920, 24000
PERIOD = FRAME / RATE


def microphone(clip: str, seconds: float) -> list[bytes]:
    """The clip as frames of float32, what vLLM-Omni's PersonaPlex takes."""
    n = int(seconds / PERIOD)
    with wave.open(clip) as f:
        pcm = f.readframes(n * FRAME)
    samples = struct.unpack(f"<{len(pcm) // 2}h", pcm) + (0,) * (n * FRAME - len(pcm) // 2)
    return [struct.pack(f"<{FRAME}f", *(s / 32768.0 for s in samples[k * FRAME : (k + 1) * FRAME])) for k in range(n)]


async def call(a, i: int, t0: float, mic: list[bytes], out: dict) -> None:
    # When this call opens: trio_engine.bench.workload.arrival, written out here since this runs without trio.
    at = i * a.stagger + a.within * int(hashlib.sha256(f"{a.nonce}/{i}/at".encode()).hexdigest()[:12], 16) / (1 << 48)
    await asyncio.sleep(at)
    mark = hashlib.sha256(f"{a.nonce}/{i}".encode()).hexdigest()[:12]
    config = create_duplex_session_config(voice="NATF2.pt", persona=f"[{mark}] {a.persona}")
    try:
        async with DuplexClient(
            a.url, model=a.model, config=config, reconnect=None, heartbeat_interval_s=None
        ) as client:
            opened = max(t0 + at + a.settle, time.perf_counter())

            async def hear() -> None:
                got = heard = 0
                async for event in client.events():
                    if event.type == "response.output_audio.delta":
                        got += len(event.audio or b"")
                        n = got // (2 * FRAME) - heard
                        if n:
                            out["records"].append([i, heard, time.perf_counter() - opened, n])
                            heard += n
                    elif event.type == "error":
                        out["failed"][i] = json.dumps(event.raw)[:300]

            hearing = asyncio.ensure_future(hear())
            await asyncio.sleep(0)
            for k, frame in enumerate(mic):
                await asyncio.sleep(max(0.0, opened + (k + 1) * PERIOD - time.perf_counter()))
                out["lag"].append(time.perf_counter() - opened - (k + 1) * PERIOD)
                await client.append_audio(frame)
            await asyncio.sleep(a.grace)
            hearing.cancel()
    except Exception as e:  # noqa: BLE001  (a call that fails is a result)
        out["failed"].setdefault(i, f"{type(e).__name__}: {e}"[:300])


async def main(a) -> dict:
    mic = microphone(a.clip, a.seconds)
    out = {"sessions": a.sessions, "records": [], "lag": [], "failed": {}}
    t0 = time.perf_counter()
    await asyncio.gather(*(call(a, i, t0, mic, out) for i in range(a.sessions)))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--sessions", type=int, required=True)
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--settle", type=float, default=15.0)
    p.add_argument("--grace", type=float, default=5.0)
    p.add_argument("--stagger", type=float, default=0.0, help="each call opens this long after the one before")
    p.add_argument("--within", type=float, default=0.0, help="and at a moment of its own in this long")
    p.add_argument("--clip", required=True)
    p.add_argument("--persona", required=True)
    p.add_argument("--nonce", default="0")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import gc

    gc.disable()  # as the ruler's own client runs: a pause of this process reads as every call late together
    with open(a.out, "w") as f:
        json.dump(asyncio.run(main(a)), f)
