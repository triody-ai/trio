"""The playground (playground/app.py): a program of its own that serves the pages and passes what they ask to a
server.  Here the server is a stub that answers as cesium's does, each on a port of its own, as in use."""

import asyncio
import importlib.util
import json
import socket
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route, WebSocketRoute

pytest.importorskip("websockets")
import websockets  # noqa: E402

spec = importlib.util.spec_from_file_location("playground_app", Path(__file__).parent.parent / "playground" / "app.py")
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

        async def pieces():
            for word in ("a", "b", "c"):
                yield f'data: {{"choices": [{{"delta": {{"content": "{word}"}}}}]}}\n\n'.encode()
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
            else:  # a frame of microphone: a frame of voice
                await ws.send_text(json.dumps({"type": "response.output_audio.delta", "delta": m["audio"]}))
        await ws.send_text(json.dumps({"type": "response.done"}))
        await ws.close()

    app = Starlette(
        routes=[
            Route("/v1/models", models),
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
    while not server.started:
        time.sleep(0.01)

    def stop():
        server.should_exit = True
        thread.join()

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
        assert httpx.get(f"{pair[0]}/{name}").status_code == 200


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
    """The stub answers each frame of microphone at once, so every frame of voice comes a few ms after it was
    due.  The room keeps every delay, in bins, and passes no verdict: what is late is the reader's to say.
    Calls come in pairs that hear each other, and to listen to one is to hear both: a byte for the side, then
    its audio."""
    sides = lambda heard: {h[0] for h in heard if isinstance(h, bytes)}  # noqa: E731
    room, _ = watch(
        pair[0],
        [{"want": 2, "run": True}, {"listen": 2}],
        lambda m, heard: m["live"] == 2 and sum(m["delays"]) >= 10 and sides(heard) == {0, 1},
    )
    assert room["kind"] == "call" and 0 <= room["p50"] < 0.08
    assert room["heard"] == 2 and room["heard_with"] == 1
    within = int(0.08 / room["bin"])
    assert sum(room["delays"][within:]) == 0 and all(s[3] < 0.08 for s in room["sessions"])


def test_a_room_is_set_up_and_then_started(pair):
    """The dial sets seats, numbered from 1 whatever went before, and nobody sits until the room is started;
    stopped, every session is hung up on and the seats stay; started over, they fill again."""
    seen = []
    room, _ = watch(pair[0], [{"want": 3}], lambda m, _: seen.append(m) or len(seen) >= 5)
    assert (
        not room["running"]
        and room["live"] == 0
        and [s[:2] for s in room["sessions"]] == [[1, "waiting"], [2, "waiting"], [3, "waiting"]]
    )
    room, _ = watch(pair[0], [{"want": 5}, {"want": 3, "run": True}, {"again": True}], lambda m, _: m["live"] == 3)
    assert room["running"] and [s[0] for s in room["sessions"]] == [1, 2, 3] and room["heard"] is None
    seen.clear()
    room, _ = watch(pair[0], [{"want": 3, "run": True}, {"run": False}], lambda m, _: seen.append(m) or len(seen) >= 5)
    assert not room["running"] and room["live"] == 0 and len(room["sessions"]) == 3


def test_the_room_empties_when_nobody_watches(pair):
    watch(pair[0], [{"want": 4, "run": True}], lambda m, _: len(m["sessions"]) == 4 and m["live"])
    room, _ = watch(pair[0], [], lambda m, _: True)  # a page that comes later and asks for nothing
    assert room["want"] == 0 and room["sessions"] == [] and not room["running"] and room["rate"] is None


def test_what_a_page_asks_reaches_the_server(pair):
    url, seen = pair
    assert httpx.get(url + "/v1/models").json()["data"][0]["id"] == "tiny"
    r = httpx.post(url + "/v1/images/generations", json={"prompt": "207"})
    assert r.status_code == 400 and r.json()["error"]["message"] == "no such thing"  # a refusal is passed back as it is


def test_a_stream_arrives_as_it_is_made(pair):
    url, seen = pair
    at = []
    with httpx.stream("POST", url + "/v1/chat/completions?x=1", json={"messages": [], "stream": True}) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        for line in r.iter_lines():
            if line.startswith("data: {"):
                at.append(time.perf_counter())
    assert seen["body"] == {"messages": [], "stream": True} and seen["query"] == "x=1"
    assert len(at) == 3 and at[-1] - at[0] > 0.05  # not held back until the end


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
    """It is a client: it imports nothing of the package, and the package holds none of it."""
    source = (Path(playground.__file__)).read_text()
    assert "import cesium" not in source and "from cesium" not in source
    assert not (Path(__file__).parent.parent / "python" / "cesium" / "static").exists()
