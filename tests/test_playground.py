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
        return JSONResponse({"object": "list", "data": [{"id": "tiny", "pipelines": pipelines, "inputs": ["text"], "voices": []}]})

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
            if json.loads(text)["type"] == "input_audio_buffer.commit":
                break
            await ws.send_text(text)
        await ws.send_text(json.dumps({"type": "response.done"}))
        await ws.close()

    app = Starlette(routes=[Route("/v1/models", models), Route("/v1/chat/completions", chat, methods=["POST"]),
                            Route("/v1/images/generations", refused, methods=["POST"]), WebSocketRoute("/v1/realtime", call)])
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


def test_the_page_is_the_one_for_what_the_server_makes(pair):
    r = httpx.get(pair[0] + "/")
    assert r.status_code == 200 and "Ask it." in r.text and "Talk to it" not in r.text


@pytest.mark.parametrize("pair", [["realtime"]], indirect=True)
def test_a_full_duplex_server_gets_the_call(pair):
    assert "Talk to it. Interrupt it." in httpx.get(pair[0] + "/").text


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
