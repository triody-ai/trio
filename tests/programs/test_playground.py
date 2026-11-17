"""The playground (playground/app.py): a program of its own that serves the pages and passes what they ask to a
server.  Here the server is a stub that answers as cesium's does, each on a port of its own, as in use."""

import asyncio
import importlib.util
import json
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route, WebSocketRoute

pytest.importorskip("websockets")
import websockets

spec = importlib.util.spec_from_file_location(
    "playground_app", Path(__file__).resolve().parents[2] / "playground" / "app.py"
)
playground = importlib.util.module_from_spec(spec)
spec.loader.exec_module(playground)


def stub(pipelines):
    """What a cesium server answers, as far as a page asks: what it makes, a stream, a refusal, a call."""
    seen = {}

    async def models(_):
        return JSONResponse(
            {"object": "list", "data": [{"id": "tiny", "pipelines": pipelines, "inputs": ["text"], "voices": []}]}
        )

    async def chat(request):
        seen["body"] = await request.json()
        seen["query"] = request.url.query
        first = seen.get("first")  # a test's, set when it has the first piece: nothing more is made until then

        async def pieces():
            for word in ("a", "b", "c"):
                yield f'data: {{"choices": [{{"delta": {{"content": "{word}"}}}}]}}\n\n'.encode()
                while first is not None and not first.is_set():
                    await asyncio.sleep(0.01)
                await asyncio.sleep(0.05)
            yield b"data: [DONE]\n\n"

        return StreamingResponse(pieces(), media_type="text/event-stream")

    async def refused(_):
        return JSONResponse({"error": {"message": "no such thing", "type": "invalid_request_error"}}, status_code=400)

    async def call(ws):
        await ws.accept()
        await ws.send_text(json.dumps({"type": "session.created"}))
        async for text in ws.iter_text():
            m = json.loads(text)
            if m["type"] == "input_audio_buffer.commit":
                break
            if m["type"] == "session.update":
                await ws.send_text(json.dumps({"type": "session.updated", "session": {"id": "1"}}))
            elif m.get("audio", "").isdigit():  # the test's own frames, said back
                await ws.send_text(text)
            else:  # a frame of microphone: a frame of voice, 30 ms after
                await asyncio.sleep(0.03)
                await ws.send_text(json.dumps({"type": "response.output_audio.delta", "delta": m["audio"]}))
        await ws.send_text(json.dumps({"type": "response.done"}))
        await ws.close()

    async def offer(request):  # a call over WebRTC: the offer, answered
        seen["offer"] = (request.headers["content-type"], (await request.body()).decode())
        return Response("v=0 answer", 201, media_type="application/sdp", headers={"Location": "/v1/realtime/calls/c1"})

    app = Starlette(
        routes=[
            Route("/v1/models", models),
            Route("/v1/realtime/calls", offer, methods=["POST"]),
            Route("/v1/chat/completions", chat, methods=["POST"]),
            Route("/v1/images/generations", refused, methods=["POST"]),
            WebSocketRoute("/v1/realtime", call),
        ]
    )
    return app, seen


def up(app):
    """`app` on a port of its own, in a thread: its address, and what stops it."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    by = time.monotonic() + 60
    while not server.started:
        assert thread.is_alive() and time.monotonic() < by, "the server did not come up"
        time.sleep(0.01)

    def stop():
        server.should_exit = True
        thread.join(60)
        assert not thread.is_alive(), "the server did not go"

    return f"http://127.0.0.1:{port}", stop


@pytest.fixture
def pair(request):
    """A stub server and its playground: (the playground's address, what the stub saw)."""
    app, seen = stub(getattr(request, "param", ["text"]))
    server, stop_server = up(app)
    url, stop = up(playground.create_app(server))
    yield url, seen
    stop()
    stop_server()


def test_a_server_that_asks_for_a_key_is_asked_with_it():
    """The key is the playground's to carry (`--api-key`): what a page asks goes on to the server with it, a
    request or a call, and the page never has it."""
    asked = []

    async def models(request):
        asked.append(request.headers.get("authorization"))
        return JSONResponse(
            {"object": "list", "data": [{"id": "tiny", "pipelines": ["realtime"], "inputs": [], "voices": []}]}
        )

    async def call(ws):
        asked.append(ws.headers.get("authorization"))
        await ws.accept()
        await ws.send_text(json.dumps({"type": "response.done"}))
        await ws.close()

    server, stop_server = up(Starlette(routes=[Route("/v1/models", models), WebSocketRoute("/v1/realtime", call)]))
    url, stop = up(playground.create_app(server, api_key="sesame"))

    async def dial():
        async with websockets.connect("ws" + url[4:] + "/v1/realtime") as ws:
            return json.loads(await ws.recv())

    try:
        assert httpx.get(url + "/v1/models").status_code == 200
        assert asyncio.run(dial()) == {"type": "response.done"}
    finally:
        stop()
        stop_server()
    assert asked == ["Bearer sesame", "Bearer sesame"]


def test_the_page_and_what_it_loads_are_served(pair):
    r = httpx.get(pair[0] + "/")
    assert r.status_code == 200 and "<html" in r.text
    for name in ("app.js", "ask.js", "call.js", "room.js", "audio.js", "voice.js", "style.css"):
        r = httpx.get(f"{pair[0]}/{name}")
        assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"  # asked after again, every time


def watch(url, ask, until, seconds=10.0):
    """Watch the room at `url`: say `ask`, and give back the first word of it for which `until` holds, with what
    was heard of the session listened to."""

    async def go():
        heard = []
        async with websockets.connect("ws" + url[4:] + "/playground/room") as ws:
            for a in ask:
                await ws.send(json.dumps(a))
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                m = await asyncio.wait_for(ws.recv(), seconds)
                if isinstance(m, bytes) or "text" in (m := json.loads(m)):
                    heard.append(m)
                    continue
                if until(m, heard):
                    return m, heard
        raise AssertionError("the room never got there")

    return asyncio.run(go())


def test_a_room_of_conversations(pair):
    """The page asks for others; the playground opens them against the server and says how they do."""
    room, heard = watch(
        pair[0],
        [{"want": 3, "run": True}, {"listen": 1}],
        lambda m, heard: m["live"] == 3 and m["rate"] and m["first"] is not None and heard,
    )
    assert room["kind"] == "chat" and room["want"] == 3 and room["delays"] is None  # text has no clock: no delays
    assert [s[0] for s in room["sessions"]] == [1, 2, 3] and room["heard"] == 1
    assert any(h.get("text") in ("a", "b", "c") for h in heard)  # what the one listened to makes, as it is made


@pytest.mark.parametrize("pair", [["realtime"]], indirect=True)
def test_a_room_of_calls_reads_each_frame_against_its_microphones(pair):
    """The stub answers each frame of microphone 30 ms after it has it (a loop's timer may be a millisecond
    short), so no frame of voice comes within 25 ms of its own frame of microphone being given, whatever the
    machine: a frame read against a later one would.  How much longer a frame takes is the machine's to say.
    The room keeps every delay, in bins, and passes no verdict: what is late is the reader's to say.  Calls come
    in pairs that hear each other, and to listen to one is to hear both: a byte for the side, then its audio."""
    sides = lambda heard: {h[0] for h in heard if isinstance(h, bytes)}  # noqa: E731
    room, _ = watch(
        pair[0],
        [{"want": 2, "run": True}, {"listen": 2}],
        lambda m, heard: m["live"] == 2 and sum(m["delays"]) >= 10 and sides(heard) == {0, 1},
    )
    assert room["kind"] == "call" and room["heard"] == 2 and room["heard_with"] == 1
    sooner = int(0.025 / room["bin"])
    assert sum(room["delays"][:sooner]) == 0 and room["p50"] >= 0.025


def test_a_room_is_set_up_and_then_started(pair):
    """The dial sets seats, numbered from 1 whatever went before, and nobody sits until the room is started;
    stopped, every session is hung up on and the seats stay; started over, nobody is listened to any more and
    the seats fill again.  What the room is said to be is read once it says what was asked of it."""
    room, _ = watch(pair[0], [{"want": 3}], lambda m, _: m["want"] == 3)
    assert (
        not room["running"]
        and room["live"] == 0
        and [s[:2] for s in room["sessions"]] == [[1, "waiting"], [2, "waiting"], [3, "waiting"]]
    )
    room, _ = watch(
        pair[0],
        [{"want": 5}, {"want": 3, "run": True}, {"listen": 1}, {"again": True}],
        lambda m, _: m["live"] == 3 and m["heard"] is None,
    )
    assert room["running"] and [s[0] for s in room["sessions"]] == [1, 2, 3]
    # The seats and the start come in one word, so three seats in a room that does not run is the room stopped.
    room, _ = watch(
        pair[0], [{"want": 3, "run": True}, {"run": False}], lambda m, _: m["want"] == 3 and not m["running"]
    )
    assert room["live"] == 0 and len(room["sessions"]) == 3


def test_the_room_empties_when_nobody_watches(pair):
    watch(pair[0], [{"want": 4, "run": True}], lambda m, _: len(m["sessions"]) == 4 and m["live"])
    room, _ = watch(pair[0], [], lambda m, _: m["want"] == 0)  # a page that comes later and asks for nothing
    assert room["sessions"] == [] and not room["running"] and room["rate"] is None


def test_what_a_page_asks_reaches_the_server(pair):
    url, _ = pair
    assert httpx.get(url + "/v1/models").json()["data"][0]["id"] == "tiny"
    r = httpx.post(url + "/v1/images/generations", json={"prompt": "207"})
    assert r.status_code == 400 and r.json()["error"]["message"] == "no such thing"  # a refusal is passed back as it is


def test_a_stream_arrives_as_it_is_made(pair):
    """The stub makes the rest of its answer only when the first piece of it has come out of the playground: one
    that held an answer back until it was whole would never give this one."""
    url, seen = pair
    seen["first"] = threading.Event()
    got = []
    try:
        with httpx.stream("POST", url + "/v1/chat/completions?x=1", json={"messages": [], "stream": True}) as r:
            assert r.headers["content-type"].startswith("text/event-stream")
            for line in r.iter_lines():
                if line.startswith("data: {"):
                    got.append(json.loads(line[6:])["choices"][0]["delta"]["content"])
                    seen["first"].set()
    finally:
        seen["first"].set()  # whatever came of it, the stub is not left waiting
    assert seen["body"] == {"messages": [], "stream": True} and seen["query"] == "x=1"
    assert got == ["a", "b", "c"]


def test_a_call_goes_both_ways(pair):
    async def call():
        async with websockets.connect("ws" + pair[0][4:] + "/v1/realtime") as ws:
            assert json.loads(await ws.recv())["type"] == "session.created"
            for i in range(3):
                await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": str(i)}))
                assert json.loads(await ws.recv())["audio"] == str(i)
            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
            assert json.loads(await ws.recv())["type"] == "response.done"
            with pytest.raises(websockets.ConnectionClosed):  # the server hung up, so the playground does
                await asyncio.wait_for(ws.recv(), 5)

    asyncio.run(call())


def test_a_call_over_webrtc_is_set_up_through_it(pair):
    """The offer and its answer pass through as they are; the call itself then goes between the page and the
    server, around the playground."""
    url, seen = pair
    r = httpx.post(url + "/v1/realtime/calls", content="v=0 offer", headers={"Content-Type": "application/sdp"})
    assert r.status_code == 201 and r.text == "v=0 answer"
    assert r.headers["content-type"].startswith("application/sdp") and r.headers["location"] == "/v1/realtime/calls/c1"
    assert seen["offer"] == ("application/sdp", "v=0 offer")


def test_a_page_is_told_the_stun_servers_it_is_to_ask(pair):
    assert httpx.get(pair[0] + "/playground/ice").json() == [{"urls": playground.STUN}]
    app = playground.create_app("http://127.0.0.1:1", ice_servers=["stun:stun.example:3478"])
    url, stop = up(app)
    try:
        assert httpx.get(url + "/playground/ice").json() == [{"urls": "stun:stun.example:3478"}]
    finally:
        stop()


def test_no_server_is_said_not_thrown():
    url, stop = up(playground.create_app("http://127.0.0.1:9"))  # nothing listens there
    try:
        assert httpx.get(url + "/").status_code == 200  # the page still comes, and says so itself
        r = httpx.get(url + "/v1/models")
        assert r.status_code == 502 and "no cesium server answers at http://127.0.0.1:9" in r.json()["error"]["message"]

        async def call():
            async with websockets.connect("ws" + url[4:] + "/v1/realtime") as ws:
                return json.loads(await ws.recv())

        assert "no cesium server answers" in asyncio.run(call())["error"]["message"]
    finally:
        stop()


def test_the_playground_is_not_cesium():
    """It is a client: none of its files names the package, an interpreter in which the package cannot be imported
    loads it all the same, `room.py` and whatever else it loads with it, and the package holds none of it."""
    program = Path(playground.__file__)
    for source in (f.read_text() for f in sorted(program.parent.glob("*.py"))):
        assert "import cesium" not in source and "from cesium" not in source
    load = (
        "import importlib.util, sys\n"
        "sys.modules['cesium'] = None\n"  # an import of it, or of anything in it, raises from here on
        f"spec = importlib.util.spec_from_file_location('playground_app', {str(program)!r})\n"
        "spec.loader.exec_module(importlib.util.module_from_spec(spec))\n"
        "assert 'room' in sys.modules\n"
    )
    fresh = subprocess.run([sys.executable, "-c", load], capture_output=True, text=True)
    assert fresh.returncode == 0, fresh.stderr
    assert not (Path(__file__).resolve().parents[2] / "python" / "cesium" / "static").exists()
