"""The LiveKit plugin (integrations/livekit/cesium_livekit.py), a program of its own, against a server as
`cesium serve` makes one for calls: what a room gives it goes up, what the model says comes down, and what the
server says of itself and of the call is what the agent hears."""

import asyncio
import importlib.util
import socket
import sys
import threading
import time
from pathlib import Path

import pytest
import uvicorn

pytest.importorskip("moshi")
pytest.importorskip("livekit.agents")
from livekit import rtc
from test_realtime import calls, emptied  # noqa: F401  (the server, and its fixture)

from cesium.server import create_app

spec = importlib.util.spec_from_file_location(
    "cesium_livekit", Path(__file__).parent.parent / "integrations" / "livekit" / "cesium_livekit.py"
)
plugin = sys.modules["cesium_livekit"] = importlib.util.module_from_spec(spec)  # its dataclasses look it up there
spec.loader.exec_module(plugin)

#: Ten milliseconds of a quiet room, as LiveKit hands a model its audio: 48 kHz.
ROOM = rtc.AudioFrame(data=bytes(2 * 480), sample_rate=48000, num_channels=1, samples_per_channel=480)


@pytest.fixture
def line(calls):  # noqa: F811
    """The server on a port of its own: (its address, the server)."""
    _, server = calls
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    http = uvicorn.Server(uvicorn.Config(create_app(server), host="127.0.0.1", port=port, log_level="warning"))
    serving = threading.Thread(target=http.run, daemon=True)
    serving.start()
    by = time.monotonic() + 60
    while not http.started:
        assert serving.is_alive() and time.monotonic() < by, "the server did not come up"
        time.sleep(0.01)
    yield f"http://127.0.0.1:{port}", server
    http.should_exit = True
    serving.join(10)


async def talking(session) -> None:
    """A room's microphone, for as long as it is left on."""
    while True:
        session.push_audio(ROOM)
        await asyncio.sleep(0.01)


def test_a_room_talks_with_the_model(line):
    url, server = line

    async def main():
        model = plugin.RealtimeModel(base_url=url, voice="TEST")
        session = model.session()
        begun = asyncio.get_running_loop().create_future()
        session.on("generation_created", lambda generation: begun.done() or begun.set_result(generation))
        # Before anything is said there is no call, and the session is what any full-duplex model is.
        assert session.capabilities == plugin.DUPLEX and len(server.engine) == 0
        await session.update_instructions("")  # an agent's own, as a session gives them before it starts
        microphone = asyncio.create_task(talking(session))
        try:
            generation = await asyncio.wait_for(begun, 10)
            message = await asyncio.wait_for(anext(aiter(generation.message_stream)), 5)
            heard = []
            async for frame in message.audio_stream:
                heard.append(frame)
                if len(heard) == 5:
                    break
        finally:
            microphone.cancel()
        # What comes down is the server's audio as it is: 80 ms at 24 kHz.  The room's 48 kHz went up as that.
        assert all((f.sample_rate, f.num_channels, f.samples_per_channel) == (24000, 1, 1920) for f in heard)
        assert message.message_id == generation.response_id and await message.modalities == ["audio", "text"]
        # Connected, the session is what the line said the model is.
        can = session.capabilities
        assert can.audio_output and can.supports_overlapping_speech
        assert not (can.turn_detection or can.user_transcription or can.mutable_instructions or can.message_truncation)
        assert len(server.engine) == 1
        # What a full-duplex model is not asked is refused here, or is nothing: the call goes on.
        with pytest.raises(plugin.llm.RealtimeError):
            session.generate_reply()
        session.interrupt()
        session.commit_audio()
        assert len(server.engine) == 1
        await session.aclose()
        await model.aclose()

    asyncio.run(asyncio.wait_for(main(), 30))
    assert emptied(server)


def test_a_call_the_server_refuses_is_made_again(line, monkeypatch):
    """A server that is full says so, and that another try is worth it: the agent hears the error, and the call
    is made again at the same address, where by then there may be room, or another server."""
    url, server = line
    monkeypatch.setattr(plugin, "RETRY_S", (0.05, 0.1))

    async def main():
        model = plugin.RealtimeModel(base_url=url, voice="TEST")
        session = model.session()
        errors, begun = [], asyncio.get_running_loop().create_future()
        session.on("error", errors.append)
        session.on("generation_created", lambda generation: begun.done() or begun.set_result(generation))
        with server.engine.lock:
            server.engine.core.hold(0)  # full, whoever calls
        microphone = asyncio.create_task(talking(session))
        try:
            while not errors:
                await asyncio.sleep(0.01)
            assert (errors[0].recoverable, errors[0].error.code) == (True, "sessions")
            assert not begun.done() and len(server.engine) == 0
            with server.engine.lock:
                server.engine.core.hold(2)  # and then there is room
            await asyncio.wait_for(begun, 10)
        finally:
            microphone.cancel()
            with server.engine.lock:
                server.engine.core.hold(2)
        await session.aclose()
        await model.aclose()

    asyncio.run(asyncio.wait_for(main(), 30))
    assert emptied(server)


def test_new_instructions_are_a_new_call(line):
    """Who the model is is said once, when a call begins.  An agent that changes its instructions while a call
    is open gets the call made again with them, and is told the session reconnected."""
    url, server = line

    async def main():
        model = plugin.RealtimeModel(base_url=url, voice="TEST")
        session = model.session()
        reconnected, generations = asyncio.Event(), []
        session.on("session_reconnected", lambda _: reconnected.set())
        session.on("generation_created", generations.append)
        microphone = asyncio.create_task(talking(session))
        try:
            while not generations:
                await asyncio.sleep(0.01)
            first = server.held and next(iter(server.held))
            # The same instructions change nothing; others do.  (This checkpoint has no tokenizer to read new
            # ones with, so the server is given the same again under another name.)
            await session.update_instructions("")
            assert not session._restart.is_set()
            session._opts.instructions = " "
            await session.update_instructions("")
            await asyncio.wait_for(reconnected.wait(), 10)
            while len(generations) < 2:
                await asyncio.sleep(0.01)
            assert next(iter(server.held)) != first  # another call, the first let go of
        finally:
            microphone.cancel()
        await session.aclose()
        await model.aclose()

    asyncio.run(asyncio.wait_for(main(), 30))
    assert emptied(server)
