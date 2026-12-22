"""Exercise native QA voice switching, sustained playback and repeated four-way hangups.

Run on the server host with the four 16 kHz mono PCM16 WAVs described in the README.
Only timings and counts are printed. No reply audio or transcripts are saved.
"""

import argparse
import asyncio
import json
import time
import urllib.request
import wave
from contextlib import AsyncExitStack
from pathlib import Path

from websockets.asyncio.client import connect

VOICES = ("serena", "ryan", "sohee", "vivian")
FRAME = 1280
SILENCE = bytes(FRAME * 2)


def read(path):
    with wave.open(str(path), "rb") as f:
        if f.getparams()[:3] != (1, 2, 16000):
            raise ValueError(f"expected mono 16 kHz PCM16: {path}")
        return [part.ljust(len(SILENCE), b"\0") for part in iter(lambda: f.readframes(FRAME), b"")]


def status(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/status", timeout=5) as response:
        return json.load(response)


async def drained(port):
    for _ in range(50):
        stats = await asyncio.to_thread(status, port)
        if stats["ready"] and stats["active_sessions"] == 0:
            return stats
        await asyncio.sleep(0.1)
    raise RuntimeError("sessions still occupied after hangup")


async def event(ws, expected):
    async with asyncio.timeout(15):
        while True:
            data = json.loads(await ws.recv())
            if data["type"] == "error":
                raise RuntimeError(data["message"])
            if data["type"] == expected:
                return data


async def admit(stack, port, name):
    ws = await stack.enter_async_context(connect(f"ws://127.0.0.1:{port}/", compression=None))
    await ws.send(json.dumps(dict(type="session.start", mode="qa", voice="serena")))
    ready = await event(ws, "session.ready")
    if name != "serena":
        await ws.send(json.dumps(dict(type="session.update", voice=name)))
        ready = await event(ws, "session.updated")
    if not ready["voice"].startswith(name):
        raise RuntimeError("wrong voice")
    return ws


async def listen(ws, result):
    current = 0
    async for data in ws:
        if isinstance(data, bytes):
            result["samples"] += len(data) // 2
            current += len(data) // 2
            result["longest_pcm"] = max(result["longest_pcm"], current)
            if data.strip(b"\0"):
                result["last_pcm"] = result["units"]
            continue
        ev = json.loads(data)
        kind = ev["type"]
        if kind == "error":
            raise RuntimeError(ev["message"])
        if kind == "trio.unit.done":
            if ev["unit"] != result["units"]:
                raise RuntimeError("out-of-order decision")
            result["units"] += 1
        if kind == "reply.started":
            current = 0
            result["turns"] += 1
        if kind == "yield":
            result["interruptions"] += 1


async def run(port, clips, seconds, cycle):
    before = await drained(port)
    results = {name: dict(units=0, turns=0, interruptions=0, samples=0, longest_pcm=0, last_pcm=-1) for name in VOICES}
    frames = round(seconds / 0.08)
    # Interleave short and long questions, including speech over a long answer.
    audio = [SILENCE] * frames
    for minute in range(0, seconds, 60):
        # Leave 25 seconds for the first story to cross the 64-patch pool.
        # Interrupt the next story after just eight seconds.
        for offset, which in [(0, 0), (10, 1), (35, 2), (42, 1), (50, 2), (55, 3)]:
            start = round((minute + offset) / 0.08) + 10
            if start < frames:
                clip = clips[which]
                audio[start : start + len(clip)] = clip
    async with AsyncExitStack() as stack:
        sockets = await asyncio.gather(*(admit(stack, port, name) for name in VOICES))
        async with asyncio.TaskGroup() as group:
            for ws, result in zip(sockets, results.values(), strict=True):
                group.create_task(listen(ws, result))
            origin = time.monotonic()
            for k, frame in enumerate(audio[:frames]):
                await asyncio.sleep(max(0, origin + k * 0.08 - time.monotonic()))
                await asyncio.gather(*(ws.send(frame) for ws in sockets))
            await asyncio.gather(*(ws.close() for ws in sockets))
    after = await drained(port)
    print(
        json.dumps(
            dict(
                cycle=cycle,
                frames=frames,
                voices=results,
                active=after["active_sessions"],
                errors=after["closed_with_error"] - before["closed_with_error"],
            )
        ),
        flush=True,
    )
    if after["closed_with_error"] != before["closed_with_error"]:
        raise RuntimeError("server reported failed sessions")
    for name, result in results.items():
        # The final decisions may still be in flight at an abrupt hangup.
        if result["units"] < frames - 25 or result["last_pcm"] < max(0, frames - 375):
            raise RuntimeError(f"{name}: missing recent decisions or audible reply")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", type=Path, nargs=4)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--seconds", type=int, default=180)
    parser.add_argument("--redials", type=int, default=4)
    args = parser.parse_args()
    clips = list(map(read, args.clips))
    await run(args.port, clips, args.seconds, 0)
    for cycle in range(1, args.redials + 1):
        await run(args.port, clips, 10, cycle)


if __name__ == "__main__":
    asyncio.run(main())
