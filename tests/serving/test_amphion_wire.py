"""Receipt timing, speech and the last mic fragment on AmphionLive QA."""

import asyncio
import base64
import json

from trio_engine.amphion_wire import Realtime
from trio_engine.bench.caller import WIRES


class Socket:
    def __init__(self, frames):
        self.sent = []
        self.frames = frames

    async def recv(self):
        return WIRES["sglang-amphionlive"].hello("serena", "")[0]

    async def __aiter__(self):
        for seq, n in enumerate(self.frames):
            yield json.dumps(
                {
                    "type": "input_audio_buffer.append",
                    "event_id": f"p{seq}",
                    "sglang": {"seq": seq},
                    "audio": base64.b64encode(bytes(2 * n)).decode(),
                }
            )
        yield '{"type":"sglang.input_audio.end","event_id":"end"}'
        yield '{"type":"session.close","event_id":"close"}'

    async def send(self, text):
        self.sent.append(json.loads(text))


def test_native_input_receipt_and_output_lifecycle():
    async def run():
        ws = Socket([1280, 500])
        wire = Realtime(ws)
        assert json.loads(await wire.recv())["mode"] == "qa"
        await wire.send('{"type":"session.ready","voice":"serena"}')
        i = 0
        async for frame in wire:
            assert len(frame) == 2560
            assert not any(m.get("unit_id") == f"unit_{i}" for m in ws.sent)
            if not i:
                await wire.send('{"type":"reply.started","frame":0}')
                await wire.send(b"ab")
                await wire.send('{"type":"reply.done","reason":"yield"}')
            await wire.send(json.dumps({"type": "trio.unit.done", "unit": i}))
            i += 1
        answers = [m for m in ws.sent if m["type"] == "sglang.unit.done"]
        assert [m["sglang"]["media_time"]["duration_ms"] for m in answers] == [80, 31.25]
        for name in ("trio-amphionlive", "sglang-amphionlive"):
            assert [WIRES[name].heard(m) for m in answers] == [("unit", 0), ("unit", 1)]
        assert ws.sent[-2]["type"] == "sglang.input_audio.drained"
        assert ws.sent[-2]["padding_ms"] == 48.75
        assert ws.sent[-1]["type"] == "session.closed"
        assert next(m for m in ws.sent if m["type"] == "response.done")["response"]["status"] == "incomplete"

    asyncio.run(run())
