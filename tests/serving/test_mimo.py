"""Duplex contract independent of the CUDA executor."""

import asyncio
import base64
import io
import json
import threading
from types import SimpleNamespace

import pytest
from PIL import Image
from starlette.testclient import TestClient
from starlette.websockets import WebSocket

from trio_engine.mimo import Conversation, Live, application
from trio_engine.models.mimo_input import ANSWER, AUDIO, END, IMAGE, MODEL, Prompt, fragment, picture

BEGIN = "<|im_start|>user\n"


def jpeg():
    f = io.BytesIO()
    Image.new("RGB", (1024, 662), "orange").save(f, "JPEG")
    return {"url": "data:image/jpeg;base64," + base64.b64encode(f.getvalue()).decode()}


def start(*parts, **extras):
    return {
        "type": "start",
        "model": MODEL,
        "max_tokens": 256,
        "retain": True,
        "pause_on_eos": True,
        "messages": [{"role": "user", "content": list(parts)}],
        **extras,
    }


def text(value):
    return {"type": "text", "text": value}


class Worker:
    def __init__(self):
        self.stats = {}
        self.calls = []
        self.aborted = threading.Event()

    async def generate(self, prompt, media, uuids, *, limit, request_id, prefill_only):
        self.calls.append((prompt, media, uuids, prefill_only))
        if prefill_only:
            return
        if "pause_here" in prompt and "resume" not in prompt:
            try:
                yield "posted", 2
                await asyncio.sleep(20)
                yield "obsolete", 1
            finally:
                self.aborted.set()
        else:
            yield "你好", 2
            yield "", 1


@pytest.fixture
def engine():
    worker = Worker()
    tokenizer = SimpleNamespace(encode=lambda s, **kw: SimpleNamespace(ids=list(s)))
    with TestClient(application(Live(worker, tokenizer, 32768))) as http:
        yield http, worker


def test_media_positions_and_template():
    ref = jpeg()
    p, t = fragment(
        start({"type": "image_url", "image_url": ref}, {"type": "audio"}, text("ask"), stream_audio=True), True, False
    )
    assert p.text == BEGIN + IMAGE and t.text == "ask" + END + ANSWER
    assert p.items[0].positions == 32 * 21
    mini = picture(dict(ref, max_patches=64))
    assert mini.positions <= 64 and mini.key != p.items[0].key
    assert p.inputs()[1]["image"] == [picture(ref).key]
    for bad in ("http://other.host", "file:///tmp/something", "data:image/png;base64,???"):
        with pytest.raises(ValueError):
            picture({"url": bad})
    with pytest.raises(ValueError):
        Prompt().parts([text("<|audio_pad|>")])


def test_silent_then_speech_then_resume(engine):
    http, worker = engine
    with http.websocket_connect("/v1/duplex") as ws:
        ws.send_json(start(text("screen"), prefill_only=True))
        assert ws.receive_json()["prefill_only"]
        ws.send_json(
            {
                "type": "append",
                "input_id": 1,
                "stream_audio": True,
                "content": [text(BEGIN), {"type": "audio"}, text("ask" + END + ANSWER)],
            }
        )
        e = ws.receive_json()
        assert e["type"] == "audio.open" and not e["audio_flush"] and e["rate"] == 16000
        ws.send_bytes(bytes(512))
        ws.send_json({"type": "audio.image", "image_url": jpeg()})
        ws.send_bytes(bytes(998))
        ws.send_json({"type": "audio.commit"})
        assert ws.receive_json()["first_position"] == 0
        assert ws.receive_json() == dict(type="delta", text="你好", input_id=1, position=1)
        assert ws.receive_json() == dict(type="paused", input_id=1, position=2)
        p, media, keys, _ = worker.calls[-1]
        assert p == BEGIN + "screen" + END + BEGIN + IMAGE + AUDIO + "ask" + END + ANSWER
        assert len(media["audio"][0][0]) == 755
        ws.send_json(dict(type="append", input_id=2, content=[text(BEGIN + "more" + END + ANSWER)]))
        assert ws.receive_json()["first_position"] == 3
        assert ws.receive_json()["position"] == 4
        assert ws.receive_json()["position"] == 5
        assert worker.calls[-1][0] == p + "你好" + END + BEGIN + "more" + END + ANSWER
        assert worker.calls[-1][2] == keys
        ws.send_json({"type": "finish", "input_id": 2})
        assert ws.receive_json()["type"] == "done"
        assert ws.receive()["code"] == 1000


def test_interruption_discards_unpublished_tail(engine):
    http, worker = engine
    with http.websocket_connect("/v1/duplex") as ws:
        ws.send_json(start(text("pause_here")))
        assert ws.receive_json()["first_position"] == 0
        assert ws.receive_json()["text"] == "posted"
        ws.send_json(dict(type="interrupt", input_id=0))
        assert ws.receive_json() == dict(type="interrupted", input_id=0, needs_eos=True, first_position=2)
        assert worker.aborted.wait(timeout=1)
        ws.send_json(dict(type="append", input_id=1, content=[text(END + BEGIN + "resume" + END + ANSWER)]))
        assert ws.receive_json()["first_position"] == 2
        assert ws.receive_json()["text"] == "你好"
        assert "obsolete" not in worker.calls[-1][0]
        assert ws.receive_json()["type"] == "paused"
        ws.send_json(dict(type="append", input_id=1, content=[text("duplicate")]))
        assert ws.receive_json()["type"] == "error"


@pytest.mark.parametrize("finish", ["paused", "done", "interrupted"])
def test_terminal_event_reports_only_this_generations_numeric_metrics(finish):
    expected = dict(
        render_ms=4.25,
        first_token_ms=59,
        engine_queue_ms=2,
        engine_prefill_ms=49,
        decode_ms=10,
        engine_elapsed_ms=70,
        prompt_tokens=103,
        generated_tokens=2,
        cached_tokens=64,
    )

    class TimedWorker(Worker):
        async def generate(self, *args, request_id, **kwargs):
            try:
                yield "hello", 2
                if finish == "interrupted":
                    await asyncio.Event().wait()
            finally:
                self.stats[request_id] = dict(
                    expected, elapsed_ms=999, extra_stat=42, prompt="private", finish_reason="stop"
                )

    tokenizer = SimpleNamespace(encode=lambda s, **kw: SimpleNamespace(ids=list(s)))
    with TestClient(application(Live(TimedWorker(), tokenizer, 32768))) as http:
        with http.websocket_connect("/v1/duplex") as ws:
            ws.send_json(start(text("hello"), retain=finish != "done", pause_on_eos=finish != "done"))
            assert ws.receive_json()["type"] == "input.accepted"
            assert ws.receive_json() == dict(type="delta", input_id=0, text="hello", position=1)
            if finish == "interrupted":
                ws.send_json(dict(type="interrupt", input_id=0))
            terminal = {
                "interrupted": dict(first_position=2, needs_eos=True),
                "paused": dict(position=2),
                "done": dict(finish_reason="stop"),
            }[finish]
            assert ws.receive_json() == dict(type=finish, input_id=0, **terminal, **expected)
            if finish != "done":
                ws.send_json(dict(type="finish", input_id=0))
                assert ws.receive_json() == dict(type="done", input_id=0, finish_reason="stop")
            assert ws.receive()["code"] == 1000


def test_unknown_or_malformed_observability_values_do_not_change_the_wire():
    from trio_engine.mimo import generation_stats

    assert generation_stats(
        dict(
            first_token_ms=float("nan"),
            render_ms="secret",
            decode_ms=float("inf"),
            elapsed_ms=2.12345,
            generated_tokens=True,
            cached_tokens=-1,
            private_id=17,
        )
    ) == dict(engine_elapsed_ms=2.123)


@pytest.mark.parametrize("phase", ["decoding", "paused", "interrupted"])
def test_unframed_screen_is_a_complete_turn_on_both_sides_of_eos(engine, phase):
    http, worker = engine
    with http.websocket_connect("/v1/duplex") as ws:
        question = "ask" if phase == "paused" else "pause_here"
        ws.send_json(start(text(question)))
        assert ws.receive_json()["type"] == "input.accepted"
        posted = ws.receive_json()["text"]
        if phase == "paused":
            assert ws.receive_json()["type"] == "paused"
        elif phase == "interrupted":
            ws.send_json(dict(type="interrupt", input_id=0))
            assert ws.receive_json()["needs_eos"]

        image = {"type": "image_url", "image_url": jpeg()}
        ws.send_json(dict(type="append", input_id=1, content=[text("resume"), image]))
        assert ws.receive_json()["type"] == "input.accepted"
        assert ws.receive_json()["text"] == "你好"
        assert ws.receive_json()["type"] == "paused"
        assert worker.calls[-1][0] == worker.calls[0][0] + posted + END + BEGIN + "resume" + IMAGE + END + ANSWER


def test_fence_awaits_decoder_abort_even_at_a_full_send_queue():
    class FastWorker(Worker):
        async def generate(self, *args, **kwargs):
            try:
                for _ in range(128):
                    yield "pending", 1
            finally:
                await asyncio.sleep(0)
                self.aborted.set()

    async def run():
        worker = FastWorker()
        session = Conversation(Live(worker, None, 32768), None)
        session.job = asyncio.create_task(session.generate(Prompt("partial"), 128))
        await asyncio.sleep(0)
        assert session.pieces.full()
        await session.fence()
        assert worker.aborted.is_set()
        assert session.pieces.empty()

    asyncio.run(run())


def test_failed_abort_does_not_enqueue_an_exception_on_a_full_queue():
    class FailedAbort(Worker):
        async def generate(self, *args, **kwargs):
            try:
                for _ in range(128):
                    yield "pending", 1
            except GeneratorExit as exc:
                raise RuntimeError("abort failed") from exc

    async def run():
        session = Conversation(Live(FailedAbort(), None, 32768), None)
        session.job = asyncio.create_task(session.generate(Prompt("partial"), 128))
        await asyncio.sleep(0)
        assert session.pieces.full()
        with pytest.raises(RuntimeError, match="abort failed"):
            await asyncio.wait_for(session.fence(), 1)
        assert session.job.done()

    asyncio.run(run())


@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
def test_decoder_failure_wakes_reader_and_closes_socket(failure):
    class FailedDecoder(Worker):
        async def generate(self, *args, **kwargs):
            raise failure()
            yield

    async def run():
        incoming = asyncio.Queue()
        incoming.put_nowait({"type": "websocket.connect"})
        incoming.put_nowait({"type": "websocket.receive", "text": json.dumps(start(text("hello")))})
        outgoing = []

        async def send(packet):
            outgoing.append(packet)

        tokenizer = SimpleNamespace(encode=lambda s, **kw: SimpleNamespace(ids=list(s)))
        live = Live(FailedDecoder(), tokenizer, 32768)
        ws = WebSocket({"type": "websocket"}, incoming.get, send)
        await asyncio.wait_for(live.duplex(ws), 2)
        assert json.loads(outgoing[-2]["text"])["type"] == "error"
        assert outgoing[-1]["type"] == "websocket.close" and outgoing[-1]["code"] == 1011

    asyncio.run(run())


@pytest.mark.parametrize("audio", [True, False])
def test_client_cancel_closes_and_aborts_before_reply(engine, audio):
    http, worker = engine
    with http.websocket_connect("/v1/duplex") as ws:
        if audio:
            ws.send_json(start({"type": "audio"}, stream_audio=True))
            assert ws.receive_json()["type"] == "audio.open"
        else:
            ws.send_json(start(text("pause_here")))
            assert ws.receive_json()["type"] == "input.accepted"
            assert ws.receive_json()["text"] == "posted"
        ws.send_json({"type": "cancel"})
        assert ws.receive()["code"] == 1000
        assert worker.aborted.is_set() == (not audio)


@pytest.mark.parametrize("new_image", [True, False])
def test_new_screen_prefills_during_audio_after_completed_silent_prefill(new_image):
    class Socket:
        def __init__(self):
            self.opened = asyncio.Event()
            self.packets = asyncio.Queue()

        async def send_json(self, event):
            if event["type"] == "audio.open":
                self.opened.set()

        async def receive(self):
            return await self.packets.get()

    async def run():
        socket = Socket()
        worker = Worker()
        tokenizer = SimpleNamespace(encode=lambda s, **kw: SimpleNamespace(ids=list(s)))
        session = Conversation(Live(worker, tokenizer, 32768), socket)
        ref = jpeg()
        await session.admit(start({"type": "image_url", "image_url": dict(ref, max_patches=64)}, prefill_only=True))
        await session.prefetch
        assert len(worker.calls) == 1
        parts = [text(BEGIN)]
        if new_image:
            parts.append({"type": "image_url", "image_url": ref})
        parts += [{"type": "audio"}, text("ask" + END + ANSWER)]
        upload = asyncio.create_task(session.admit(dict(type="append", input_id=1, stream_audio=True, content=parts)))
        await asyncio.wait_for(socket.opened.wait(), 2)
        await session.prefetch
        assert len(worker.calls) == 1 + int(new_image)
        if new_image:
            prompt, _, keys, silent = worker.calls[-1]
            assert silent
            assert prompt == worker.calls[0][0] + BEGIN + IMAGE
            assert keys["image"][-1] == picture(ref).key
        await socket.packets.put({"type": "websocket.receive", "bytes": bytes(640)})
        await socket.packets.put({"type": "websocket.receive", "text": '{"type":"audio.commit"}'})
        await upload
        await session.job
        assert not worker.calls[-1][-1]
        assert worker.calls[-1][0].endswith(AUDIO + "ask" + END + ANSWER)

    asyncio.run(run())


def test_malformed_audio_never_reaches_decode(engine):
    http, worker = engine
    with http.websocket_connect("/v1/duplex") as ws:
        ws.send_json(start({"type": "audio"}, stream_audio=True))
        assert ws.receive_json()["type"] == "audio.open"
        ws.send_bytes(b"!")
        assert ws.receive_json()["type"] == "error"
        assert ws.receive()["code"] == 1008
        assert not worker.calls


def test_chat_and_discovery(engine):
    http, _ = engine
    assert http.get("/v1/models").json()["data"][0]["id"] == MODEL
    assert (
        http.post("/v1/chat/completions", json=start(text("hi"))).json()["choices"][0]["message"]["content"] == "你好"
    )
    assert "[DONE]" in http.post("/v1/chat/completions", json=start(text("hi"), stream=True)).text
    assert http.post("/v1/chat/completions", json=start(text("x" * 33000))).status_code == 400


def test_http_disconnect_at_send_aborts_decoder_while_response_is_alive():
    async def run():
        worker = Worker()
        tokenizer = SimpleNamespace(encode=lambda s, **kw: SimpleNamespace(ids=list(s)))
        live = Live(worker, tokenizer, 32768)

        async def body():
            return start(text("pause_here"), stream=True)

        response = await live.chat(SimpleNamespace(json=body))

        async def send(packet):
            if packet["type"] == "http.response.body":
                raise asyncio.CancelledError

        with pytest.raises(asyncio.CancelledError):
            await response({"type": "http", "asgi": {"spec_version": "2.4"}}, asyncio.Event().wait, send)
        assert worker.aborted.is_set()

    asyncio.run(run())


def test_eos_exactly_at_budget_remains_stop_on_both_transports():
    class ExactStop(Worker):
        async def generate(self, *args, request_id, **kwargs):
            yield "hi", 1
            yield "", 1
            self.stats[request_id] = dict(finish_reason="stop", first_token_ms=5, render_ms=2)

    tokenizer = SimpleNamespace(encode=lambda s, **kw: SimpleNamespace(ids=list(s)))
    with TestClient(application(Live(ExactStop(), tokenizer, 32768))) as http:
        body = start(text("hi"), max_tokens=2)
        assert http.post("/v1/chat/completions", json=body).json()["choices"][0]["finish_reason"] == "stop"
        with http.websocket_connect("/v1/duplex") as ws:
            ws.send_json(body)
            assert ws.receive_json()["type"] == "input.accepted"
            assert ws.receive_json()["text"] == "hi"
            assert ws.receive_json()["finish_reason"] == "stop"
            assert ws.receive()["code"] == 1000
        stats = http.get("/metrics/live").json()
        assert stats["first_token_ms"] == 10 and stats["render_ms"] == 4


def test_key_check_precedes_admission_and_keeps_probes_available():
    worker = Worker()
    tokenizer = SimpleNamespace(encode=lambda s, **kw: SimpleNamespace(ids=list(s)))
    live = Live(worker, tokenizer, 32768, sessions=1)
    headers = {"Authorization": "Bearer test-key"}
    with TestClient(application(live, api_key="test-key")) as http:
        assert http.get("/v1/models").status_code == 401
        assert http.post("/v1/chat/completions", json=start(text("hi"))).status_code == 401
        assert http.get("/v1/models", headers=headers).status_code == 200
        assert http.get("/ready").status_code == 200
        with http.websocket_connect("/v1/duplex", headers=headers) as ws:
            assert live.active == 1
            assert http.get("/ready").status_code == 503
            with http.websocket_connect("/v1/duplex") as unauthenticated:
                assert unauthenticated.receive()["code"] == 1008
            with http.websocket_connect("/v1/duplex", headers=headers) as refused:
                assert refused.receive()["code"] == 1013
            assert not worker.calls
            ws.send_json({"type": "cancel"})
            assert ws.receive()["code"] == 1000
        assert live.active == 0
        assert http.get("/health").status_code == 200
        worker.engine = SimpleNamespace(errored=True)
        assert http.get("/health").status_code == 503


@pytest.mark.parametrize("rate", [16_000, 24_000])
@pytest.mark.parametrize("seconds,expected", [(0.0001, 1), (0.1599, 1), (0.16, 2), (1, 7), (30, 188)])
def test_group_boundaries(rate, seconds, expected):
    from trio_engine.models.mimo_input import sound

    item = sound(bytes(int(seconds * rate) * 2), rate)
    assert item.positions == expected
    assert len(item.value[0]) > rate // 50


def test_wheel_only_cuda_link_is_private_and_scoped(tmp_path, monkeypatch):
    import os
    from pathlib import Path

    from trio_engine.mimo import cuda_toolkit

    monkeypatch.setenv("LIBRARY_PATH", "/other")
    monkeypatch.delenv("CUDA_HOME", raising=False)
    with cuda_toolkit(tmp_path):
        assert os.environ["LIBRARY_PATH"] == "/other"
    cuda = tmp_path / "nvidia/cu13"
    for name in ("lib/libcudart.so.13", "bin/nvcc"):
        (cuda / name).parent.mkdir(parents=True)
        (cuda / name).touch()
    with cuda_toolkit(tmp_path):
        assert os.environ["CUDA_HOME"] == str(cuda)
        link = Path(os.environ["LIBRARY_PATH"].split(os.pathsep)[0]) / "libcudart.so"
        assert link.resolve() == cuda / "lib/libcudart.so.13"
        assert link.is_symlink()
    assert not link.exists()
    assert os.environ["LIBRARY_PATH"] == "/other"
    assert "CUDA_HOME" not in os.environ


def test_cli_serves_the_pinned_model_on_only_the_requested_devices(tmp_path, monkeypatch):
    import os

    from trio_engine import catalog, cli, front, mimo

    path = tmp_path / MODEL
    path.mkdir(parents=True)
    (path / "config.json").write_text('{"model_type": "mimo_v2"}')
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
    monkeypatch.setenv("TRIO_API_KEY", "test-key")
    monkeypatch.setattr(catalog.Row, "check", lambda self: None)
    seen = []

    def build(model, **options):
        seen.append((model, os.environ["CUDA_VISIBLE_DEVICES"], options))
        return "application", "worker"

    def serve(app, worker, *args):
        assert app == "application" and worker == "worker"

    monkeypatch.setattr(mimo, "build", build)
    monkeypatch.setattr(front, "serve", serve)
    cli.main(["serve", str(path), "--device", "cuda:1,cuda:2", "--memory", "0.88", "--enforce-eager"])
    assert seen == [
        (
            str(path),
            "1,2",
            dict(tp=2, batch_tokens=4096, memory=0.88, context=32768, sessions=2, eager=True, api_key="test-key"),
        )
    ]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "4,5"
