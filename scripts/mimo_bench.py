"""Measure a single retained session on a local MiMo worker, without a desktop.

The optional WAV must be a synthetic 16 kHz mono PCM16 greeting. Every
measurement uses fresh content for the first turn so a warm process cannot
mistake a cached copy of the test for a new conversation. Decode rate excludes
the first text token and counts the interval through the stop token.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import secrets
import time
import wave
from pathlib import Path

from PIL import Image, ImageDraw
from websockets.asyncio.client import connect

from trio_engine.models.mimo_input import ANSWER, END, MODEL


def screen(i, variant):
    image = Image.new("RGB", (1024, 662), "white")
    ImageDraw.Draw(image).rectangle((160 + i % 100, 110 + variant % 55, 620, 500), fill="blue" if not i % 2 else "red")
    buf = io.BytesIO()
    image.save(buf, "JPEG")
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()},
    }


def text(s):
    return {"type": "text", "text": s}


def connection(address):
    key = os.getenv("TRIO_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    return connect(address, additional_headers=headers, compression=None, ping_timeout=180)


async def takeover(address):
    """Time a real cancellation. No old-generation event may cross the acknowledgement."""
    async with connection(address) as ws:
        await ws.send(
            json.dumps(
                dict(
                    type="start",
                    model=MODEL,
                    retain=True,
                    pause_on_eos=True,
                    max_tokens=1024,
                    messages=[{"role": "user", "content": "Write the numbers 1 to 300 in English words."}],
                )
            )
        )
        first = await ws.recv()
        if json.loads(first)["type"] != "input.accepted" or json.loads(await ws.recv())["type"] != "delta":
            raise RuntimeError("Missing initial decode")
        start = time.perf_counter()
        await ws.send(json.dumps(dict(type="interrupt", input_id=0)))
        posted = 1
        while True:
            event = json.loads(await ws.recv())
            if event["type"] == "interrupted":
                break
            if event["type"] != "delta" or event["input_id"] != 0:
                raise RuntimeError("No active decode at interrupt")
            posted += 1
        acknowledged = time.perf_counter()
        await ws.send(
            json.dumps(
                dict(
                    type="append",
                    input_id=1,
                    content=[
                        text(
                            END
                            + "<|im_start|>user\n"
                            + "Stop counting. Answer 6 times 7 with digits only."
                            + END
                            + ANSWER
                        )
                    ],
                )
            )
        )
        answer = []
        resumed = None
        while True:
            event = json.loads(await ws.recv())
            if event.get("input_id") != 1:
                raise RuntimeError("Old event crossed interruption fence")
            if event["type"] == "paused":
                break
            if event["type"] == "delta":
                resumed = resumed or time.perf_counter()
                answer.append(event["text"])
            elif event["type"] != "input.accepted":
                raise RuntimeError("Expected resumed decode")
        if resumed is None:
            raise RuntimeError("No response after interruption")
        print(
            json.dumps(
                dict(
                    turn="interrupt",
                    posted=posted,
                    interrupt_ms=round(1000 * (acknowledged - start), 2),
                    resume_ms=round(1000 * (resumed - acknowledged), 2),
                    correct="".join(answer).strip() == "42",
                )
            ),
            flush=True,
        )
        await ws.send(json.dumps(dict(type="finish", input_id=1)))
        if json.loads(await ws.recv())["type"] != "done":
            raise RuntimeError("Incomplete final turn")


async def session(address, index, audio, series):
    # Vary a *visible* edge, not just JPEG metadata. Retain that picture
    # within one session. Each voice clip has a distinct amount of silence.
    picture = screen(index, series)
    if audio:
        audio = audio + bytes(2 * ((series % 1600) + 320 * index))
    turns = [
        ("warm", [text(f"Test {series}-{index}. Reply only Hello.")]),
        ("decode", [text("Count from 1 through 35, writing each number as an English word, on one line.")]),
        ("screen", [picture, text("What color is the rectangle? Just name the color.")]),
    ]
    if audio:
        turns.append(("speech", [picture, {"type": "audio"}, text("Please answer the question you heard.")]))
    turns.append(("recall", [text("我上张图中的矩形是什么颜色？只写颜色。")]))
    async with connection(address) as ws:
        for i, (name, parts) in enumerate(turns):
            if i == 0:
                event = {
                    "type": "start",
                    "model": MODEL,
                    "retain": True,
                    "pause_on_eos": True,
                    "max_tokens": 2048,
                    "messages": [{"role": "user", "content": parts}],
                }
            else:
                event = {
                    "type": "append",
                    "input_id": i,
                    "content": [text("<|im_start|>user\n"), *parts, text(END + ANSWER)],
                }
            if name == "speech":
                event["stream_audio"] = True
            first = None
            first_pos = None
            start = None
            chunks = []
            t = time.perf_counter()
            await ws.send(json.dumps(event))
            while True:
                e = json.loads(await asyncio.wait_for(ws.recv(), timeout=240))
                elapsed = 1000 * (time.perf_counter() - t)
                if e["type"] == "audio.open":
                    await ws.send(audio)
                    await ws.send(json.dumps({"type": "audio.commit"}))
                elif e["type"] == "input.accepted":
                    start = e["first_position"]
                    used = e["context_used"]
                elif e["type"] == "delta":
                    if first is None:
                        first = elapsed
                        first_pos = e["position"]
                    chunks.append(e["text"])
                elif e["type"] == "paused":
                    if start is None or first is None or e["input_id"] != i:
                        raise ValueError("Missing response or wrong generation")
                    rate = (e["position"] - first_pos) * 1000 / (elapsed - first)
                    result = "".join(chunks).split("</think>")[-1]
                    print(
                        json.dumps(
                            dict(
                                index=index,
                                series=series,
                                turn=name,
                                first_ms=round(first, 1),
                                tokens=e["position"] - start,
                                context=used,
                                duration_ms=round(elapsed, 1),
                                tokens_s=round(rate, 2),
                                reply=result[:150] if "<think>" not in result else None,
                            ),
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
                    break
                else:
                    raise RuntimeError(e)
        await ws.send(json.dumps({"type": "finish", "input_id": len(turns) - 1}))
        if json.loads(await ws.recv())["type"] != "done":
            raise RuntimeError("Incomplete final turn")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://127.0.0.1:8000/v1/duplex")
    parser.add_argument("--interrupt", action="store_true", help="Measure takeover instead of five-turn dialogues")
    parser.add_argument("--wav", type=Path)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--series", type=int, help="Repeat inputs only across separate worker processes")
    args = parser.parse_args()
    if not 1 <= args.runs <= 100:
        parser.error("--runs must be between 1 and 100")
    series = args.series if args.series is not None else secrets.randbelow(900000) + 100000
    audio = None
    if args.wav:
        with wave.open(str(args.wav), "rb") as f:
            if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (1, 16000, 2):
                parser.error("expected mono PCM16 16 kHz")
            if not 0 < f.getnframes() <= 27 * 16000:
                parser.error("use a non-empty greeting of at most 27 s")
            audio = f.readframes(f.getnframes())
    for i in range(args.runs):
        if args.interrupt:
            await asyncio.wait_for(takeover(args.url), timeout=120)
        else:
            await session(args.url, i, audio, series)


if __name__ == "__main__":
    asyncio.run(main())
