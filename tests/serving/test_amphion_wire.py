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


class Client(Socket):
    def __init__(self, session, *messages):
        super().__init__([])
        self.session = session
        self.messages = messages

    async def recv(self):
        return json.dumps(dict(type="session.update", event_id="s", session=self.session))

    async def __aiter__(self):
        for message in self.messages:
            yield json.dumps(message)

    async def close(self, **kwargs):
        self.closed = kwargs


def test_tool_results_belong_to_one_call_and_one_origin():
    async def run():
        tool = dict(type="function", name="weather", description="Forecast", parameters={"type": "object"})
        ws = Client(dict(tools=[tool], instructions="Keep it short.", trio={"prompt_language": "zh"}))
        wire = Realtime(ws)
        start = json.loads(await wire.recv())
        assert start["mode"] == "delegation" and start["session_tools"] == [tool]
        assert start["instructions"] == "Keep it short." and start["prompt_language"] == "zh"
        wire.frames = 7
        await wire.send(json.dumps(dict(type="tool_call", frame=6, arguments={"city": "南京"}, name="weather")))
        call = next(m for m in ws.sent if m["type"] == "response.function_call_arguments.done")
        assert json.loads(call["arguments"]) == {"city": "南京"}
        assert ws.sent[-1]["response"]["status_details"]["reason"] == "tool_call"
        item = dict(type="function_call_output", call_id=call["call_id"], output="Rain")
        msg = dict(type="conversation.item.create", item=item)
        foreign = Client({}, msg)
        assert [x async for x in Realtime(foreign)] == []
        assert foreign.closed["code"] == 1008
        ws.messages = [msg, msg]
        assert [json.loads(x) async for x in wire] == [
            dict(type="input.text", role="tool", text="result done\nRain", tool_call_frame=6)
        ]
        assert ws.sent[-1]["type"] == "error" and ws.closed["code"] == 1008

    asyncio.run(run())


def test_optional_silence_does_not_earn_microphone_receipts():
    async def run():
        ws = Socket([500])
        wire = Realtime(ws)
        await wire.recv()
        wire.drain_ms = 800
        ticks = 0
        async for packet in wire:
            assert packet == bytes(2560)
            if ticks == 1:
                await wire.send('{"type":"reply.started","frame":1}')
                await wire.send('{"type":"reply.text","frame":1,"delta":"yes"}')
            if ticks == 2:
                await wire.send(b"ab")
                await wire.send('{"type":"reply.done","reason":"eos"}')
            await wire.send(json.dumps({"type": "trio.unit.done", "unit": ticks}))
            ticks += 1
        assert ticks == 3
        kinds = [m["type"] for m in ws.sent]
        assert kinds.count("sglang.unit.done") == kinds.count("sglang.input_audio.accepted") == 1
        assert kinds[-5:] == [
            "response.output_audio_transcript.done",
            "response.output_audio.done",
            "response.done",
            "sglang.input_audio.drained",
            "session.closed",
        ]
        assert ws.sent[-5]["transcript"] == "yes"
        assert ws.sent[-3]["response"]["status"] == "completed"
        assert ws.sent[-2]["consumed_ms"] == 31.25
        await wire.send(b"late")
        assert len(kinds) == len(ws.sent)

    asyncio.run(run())


def test_text_only_and_barge_in_drop_late_audio():
    async def run():
        ws = Client(
            {"output_modalities": ["text"]},
            dict(
                type="conversation.item.create",
                item=dict(type="message", role="user", content=[dict(type="input_text", text="Hello")]),
            ),
        )
        wire = Realtime(ws)
        await wire.recv()
        assert [json.loads(x) async for x in wire] == [dict(type="input.text", role="user", text="Hello", respond=True)]
        wire.frames = 2
        await wire.send('{"type":"reply.started","frame":0}')
        await wire.send('{"type":"reply.text","frame":0,"delta":"Hello"}')
        await wire.send(b"ab")
        await wire.send('{"type":"yield","frame":1}')
        await wire.send(b"cd")
        await wire.send('{"type":"reply.done","reason":"yield"}')
        assert [m["type"] for m in ws.sent] == [
            "response.created",
            "response.output_text.delta",
            "sglang.output.stop",
            "response.output_text.done",
            "response.done",
        ]
        assert ws.sent[-2]["text"] == "Hello"

    asyncio.run(run())


def test_voice_wav_and_live_voice_switch():
    import io
    import wave

    async def run():
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(bytes(48000))
        reference = dict(media_type="audio/wav", data=base64.b64encode(buffer.getvalue()).decode())
        ws = Client(
            {"sglang": {"reference_audio": reference}},
            dict(type="session.update", event_id="v", session={"voice": "ryan"}),
        )
        wire = Realtime(ws)
        assert base64.b64decode(json.loads(await wire.recv())["voice_sample"]) == bytes(48000)
        assert [json.loads(x) async for x in wire] == [dict(type="session.update", voice="ryan")]
        assert not ws.sent
        await wire.send('{"type":"session.updated","voice":"ryan_ref_16k"}')
        assert ws.sent[-1]["client_event_id"] == "v"

    asyncio.run(run())


def test_invalid_audio_does_not_advance_the_input_clock():
    async def run():
        for seq, audio in ((1, "AAAA"), (False, "AAA="), (0, "invalid!"), (0, "AA==")):
            ws = Client({}, dict(type="input_audio_buffer.append", event_id="bad", sglang={"seq": seq}, audio=audio))
            wire = Realtime(ws)
            assert [packet async for packet in wire] == []
            assert wire.frames == 0
            assert [event["type"] for event in ws.sent] == ["error"]
            assert ws.closed["code"] == 1008

    asyncio.run(run())
