"""Drive the ASR boundary without an Apple device, a microphone or model weights."""

import asyncio
import importlib.util
import json
from pathlib import Path

import httpx
import pytest

spec = importlib.util.spec_from_file_location(
    "screen", Path(__file__).resolve().parents[2] / "integrations/streaming_asr/screen.py"
)
screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen)


def reply(action="CLICK 25 800", reason="stop"):
    return httpx.Response(200, json={"choices": [{"finish_reason": reason, "message": {"content": action}}]})


def run(handle, updates, frame=lambda: b"screen"):
    async def collect():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle), base_url="http://local/v1/") as client:
            return [item async for item in screen.proposals(client, updates(), frame, delay=0)]

    return asyncio.run(asyncio.wait_for(collect(), 5))


def test_partial_and_matching_final_share_one_prediction():
    sent = asyncio.Event()
    calls = []

    async def handle(request):
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        calls.append(body["messages"][-1]["content"])
        sent.set()
        return reply()

    async def updates():
        yield "点击蓝色", False
        await sent.wait()
        yield "点击蓝色。", True

    assert run(handle, updates) == [("点击蓝色", "CLICK 25 800")]
    assert len(calls) == 1
    assert calls[0][0]["image_url"]["url"] == "data:image/jpeg;base64,c2NyZWVu"
    assert calls[0][1]["text"] == "点击蓝色"


@pytest.mark.parametrize("final", [False, True])
def test_correction_cancels_even_an_unanswered_final(final):
    sent = asyncio.Event()
    cancelled = asyncio.Event()

    async def handle(request):
        if not sent.is_set():
            sent.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()
        return reply()

    async def updates():
        yield "red", final
        await sent.wait()
        yield "blue", True

    assert run(handle, updates) == [("blue", "CLICK 25 800")]
    assert cancelled.is_set()


def test_new_frame_invalidates_partial_and_change_during_inference_holds_the_click():
    frames = iter([b"one", b"two", b"three"])
    sent = asyncio.Event()
    calls = []

    async def handle(request):
        calls.append(request.content)
        sent.set()
        return reply()

    async def updates():
        yield "red", False
        await sent.wait()
        yield "red", True

    assert run(handle, updates, lambda: next(frames)) == [("red", "WAIT")]
    assert len(calls) == 2 and calls[0] != calls[1]


@pytest.mark.parametrize(
    ("action", "reason"), [("CLICK 1 2", "length"), ("CLICK -1 3", "stop"), ("CLICK 1 1001", "stop")]
)
def test_bad_action_is_not_a_click(action, reason):
    async def updates():
        yield "red", True

    assert run(lambda _: reply(action, reason), updates) == [("red", "WAIT")]


def test_no_final_no_action():
    async def updates():
        yield "red", False
        yield "", True
        yield "blue", False

    assert run(lambda _: reply(), updates) == []


def test_normalize_a_single_pair_only():
    async def updates():
        yield "blue", True

    assert run(lambda _: reply("CLICK 582,371"), updates) == [("blue", "CLICK 582 371")]
    assert run(lambda _: reply("CLICK 582,371\nCLICK 2 3"), updates) == [("blue", "WAIT")]
