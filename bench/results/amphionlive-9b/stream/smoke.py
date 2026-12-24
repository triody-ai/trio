"""End-to-end realtime checks without retaining speech."""

import asyncio
import base64
import json
import time
import wave

from websockets.asyncio.client import connect

URL = "ws://127.0.0.1:8765/v1/realtime"


async def smoke(mode):
    async with connect(URL, compression=None) as ws:

        async def send(typ, **kw):
            await ws.send(json.dumps(dict(type=typ, event_id=str(time.monotonic_ns()), **kw)))

        async def recv():
            ev = json.loads(await asyncio.wait_for(ws.recv(), 12))
            if ev["type"] == "error":
                raise ValueError(ev)
            return ev

        assert (await recv())["type"] == "session.created"
        cfg = dict(instructions="Answer in one short sentence.", trio=dict(drain_ms=6400))
        if mode == "tools":
            cfg.update(
                tools=[
                    dict(
                        type="function",
                        name="get_weather",
                        description="Use this to get the current weather for a city.",
                        parameters=dict(type="object", properties=dict(city=dict(type="string")), required=["city"]),
                    )
                ]
            )
            cfg["instructions"] = "Use the get_weather tool whenever asked about the weather."
        elif mode == "voice":
            cfg.update(sglang=dict(voice="serena"))
        await send("session.update", session=cfg)
        hello = await recv()
        assert hello["type"] == "session.updated"
        if mode == "voice":
            await send("session.update", session=dict(sglang=dict(voice="ryan")))
            changed = await recv()
            assert changed["type"] == "session.updated" and changed["session"]["voice"].startswith("ryan")
        if mode == "tools":
            await send(
                "conversation.item.create",
                item=dict(
                    type="message",
                    role="user",
                    content=[dict(type="input_text", text="Call get_weather to check the weather in Singapore.")],
                ),
            )
        with wave.open("mic.wav") as f:
            data = f.readframes(16000 * 6)
        n = 200 if mode == "tools" else 75

        async def pump():
            origin = time.monotonic()
            for seq in range(n):
                await asyncio.sleep(max(0, origin + 0.08 * seq - time.monotonic()))
                chunk = bytes(2560) if mode == "tools" else data[seq * 2560 : (seq + 1) * 2560].ljust(2560, b"\0")
                await send("input_audio_buffer.append", audio=base64.b64encode(chunk).decode(), sglang=dict(seq=seq))
            await send("sglang.input_audio.end")

        counts = {}
        audible = False
        answered = False
        task = asyncio.create_task(pump())
        while True:
            ev = await recv()
            k = ev["type"]
            counts[k] = counts.get(k, 0) + 1
            if k == "response.output_audio.delta":
                audible |= any(base64.b64decode(ev["delta"]))
            if k == "response.function_call_arguments.done":
                print("function", ev["name"], flush=True)
                if not task.done() and ev["name"] == "get_weather":
                    await send(
                        "conversation.item.create",
                        item=dict(
                            type="function_call_output",
                            call_id=ev["call_id"],
                            output="Sunny and 31 degrees in Singapore.",
                        ),
                    )
                    answered = True
            if k == "sglang.unit.done":
                assert ev["unit_id"] == f"unit_{counts[k] - 1}"
            if k == "sglang.input_audio.drained":
                assert ev["consumed_ms"] == 80 * n
                await send("session.close")
            if k == "session.closed":
                break
        await task
        print(json.dumps(dict(mode=mode, events=counts, audible=audible, answered=answered)), flush=True)
        assert counts["sglang.unit.done"] == n and counts["response.output_audio_transcript.delta"] > 0 and audible
        if mode == "tools":
            assert answered and counts["trio.input.read"] >= 2


async def main():
    for mode in ("voice", "tools"):
        await smoke(mode)


asyncio.run(main())
