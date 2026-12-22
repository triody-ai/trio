"""A server of known latency on any of the caller's wires: what the caller is checked against.

    python -m trio_engine.bench.fake --wire trio --port 9000 --delay-ms 20 [--most 64]

Every frame (a paced wire) or unit (one that answers units) is answered exactly `--delay-ms` after the packet
that completes it arrived, so a caller that reads anything but that delay is measuring itself.  `--most` calls
at once are picked up and the rest refused, as a door does.  With `--asks`, a server that answers units asks
each call a task as it answers the first, takes a result given back in `--delay-ms` later, and answers it with
sound `--delay-ms` after that: the loop round the caller times.  It speaks only what the caller says.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import json

import websockets

from .caller import WIRES


async def serve(
    wire_name: str, port: int, delay: float, most: int, stop: asyncio.Event | None = None, asks: bool = False
) -> None:
    wire = WIRES[wire_name]
    open_calls = [0]

    async def kyutai(ws) -> None:
        """kyutai's wire: binary, Ogg Opus both ways, the call's first frame let go as its server lets it go."""
        import numpy as np
        import sphn

        if open_calls[0] >= most:
            await ws.close(1013)
            return
        open_calls[0] += 1
        loop = asyncio.get_running_loop()
        reader, writer = sphn.OpusStreamReader(wire.rate), sphn.OpusStreamWriter(wire.rate)
        skip = wire.skips * wire.frame

        async def send(page: bytes) -> None:
            with contextlib.suppress(websockets.ConnectionClosed):  # the caller may hang up before it is answered
                await ws.send(b"\x01" + page)

        try:
            await ws.send(b"\x00")
            async for raw in ws:
                if raw[:1] != b"\x01":
                    continue
                n = int(reader.append_bytes(raw[1:]).shape[-1])
                gone = min(n, skip)
                skip -= gone
                if n - gone and len(page := writer.append_pcm(np.zeros(n - gone, dtype=np.float32))):
                    loop.call_later(delay, lambda page=page: asyncio.ensure_future(send(page)))
        except websockets.ConnectionClosed:
            pass
        finally:
            open_calls[0] -= 1

    async def call(ws) -> None:
        if not wire.text:
            return await kyutai(ws)
        loop = asyncio.get_running_loop()
        out: asyncio.Queue = asyncio.Queue()

        def later(msg: dict) -> None:
            loop.call_later(delay, out.put_nowait, json.dumps(msg))

        async def speak() -> None:
            while True:
                await ws.send(await out.get())

        if wire_name != "vllm-omni" and not wire_name.endswith("-haru"):
            await ws.send(json.dumps({"type": "session.created", "session": {}}))
        speaking = asyncio.ensure_future(speak())
        picked, heard, unit = False, 0, round(wire.unit * wire.rate)
        try:
            async for raw in ws:
                if not isinstance(raw, str):  # as every real server here: events are text frames, and only text
                    await ws.close(1003, "text frames only")
                    return
                ev = json.loads(raw)
                kind = ev["type"]
                if kind == "session.update":
                    if open_calls[0] >= most:
                        await ws.send(json.dumps({"type": "error", "error": {"code": "sessions"}}))
                        return
                    open_calls[0] += 1
                    picked = True
                    if wire_name == "vllm-omni" or wire_name.endswith("-haru"):
                        await ws.send(json.dumps({"type": "session.created", "session": {"id": "1"}}))
                    else:
                        await ws.send(json.dumps({"type": "session.updated", "session": {"id": "1", "voice": "v"}}))
                elif kind == "input_audio_buffer.append":
                    n = len(base64.b64decode(ev["audio"])) // (
                        4 if wire_name == "vllm-omni" or wire_name.endswith("-haru") else 2
                    )
                    if wire.paced:
                        pcm = base64.b64encode(bytes(2 * n)).decode()
                        later({"type": "response.output_audio.delta", "delta": pcm})
                    else:
                        for k in range(heard // unit, (heard + n) // unit):
                            if wire_name == "sglang-omni" or wire_name.endswith("-amphionlive"):
                                media = {"t_start_ms": 1000 * k * wire.unit, "duration_ms": 1000 * wire.unit}
                                later({"type": "sglang.unit.done", "sglang": {"media_time": media}})
                            else:
                                later({"type": "trio.unit.done", "unit": k})
                            if asks and k == 0:
                                item = {"type": "function_call", "call_id": "task-0", "name": "delegate"}
                                later({"type": "response.output_item.done", "item": item})
                        heard += n
                elif kind == "conversation.item.create":
                    item = {"type": "function_call_output", "call_id": ev["item"]["call_id"]}
                    later({"type": "conversation.item.created", "item": item})
                    pcm = base64.b64encode(bytes(2 * unit)).decode()
                    loop.call_later(
                        2 * delay, out.put_nowait, json.dumps({"type": "response.output_audio.delta", "delta": pcm})
                    )
                elif kind in ("session.close", "input_audio_buffer.commit"):
                    await asyncio.sleep(delay)
                    await ws.send(
                        json.dumps({"type": "session.closed" if kind == "session.close" else "response.done"})
                    )
        except websockets.ConnectionClosed:
            pass
        finally:
            speaking.cancel()
            if picked:
                open_calls[0] -= 1

    async with websockets.serve(call, "127.0.0.1", port, max_size=None, compression=None, ping_interval=None):
        await (stop or asyncio.Event()).wait()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--wire", choices=sorted(WIRES), required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--delay-ms", type=float, default=20.0)
    p.add_argument("--most", type=int, default=10**6)
    p.add_argument("--asks", action="store_true", help="ask each call a task, and answer its result")
    a = p.parse_args(argv)
    import uvloop

    uvloop.run(serve(a.wire, a.port, a.delay_ms / 1000, a.most, asks=a.asks))


if __name__ == "__main__":
    main()
