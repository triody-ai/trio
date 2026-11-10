"""The OpenAI-compatible server on a tiny random model with a word-level tokenizer."""

import json

import pytest
import torch
from starlette.testclient import TestClient
from tokenizers import Tokenizer, models, pre_tokenizers

from omni.server import Server, create_app

from test_llama import hf_generate, make

transformers = pytest.importorskip("transformers")

MB = 1 << 20


def make_tokenizer(path):
    tok = Tokenizer(models.WordLevel({f"t{i}": i for i in range(128)}, unk_token="t0"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(path / "tokenizer.json"))
    cfg = {"eos_token": "t1", "chat_template": "{% for m in messages %}{{ m['content'] }} {% endfor %}"}
    (path / "tokenizer_config.json").write_text(json.dumps(cfg))


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    path = tmp_path_factory.mktemp("model")
    model = make("llama", path)
    make_tokenizer(path)
    server = Server(str(path), device="cpu", memory=32 * MB, dtype=torch.float32)
    server.start()
    with TestClient(create_app(server)) as client:
        yield client, model
    server.close()


def words(ids):
    return " ".join(f"t{i}" for i in ids)


def test_completions(served):
    client, model = served
    prompt = [5, 17, 42, 9, 77, 3, 100]
    r = client.post("/v1/completions", json={"prompt": words(prompt), "max_tokens": 6, "temperature": 0, "ignore_eos": True})
    assert r.status_code == 200
    body = r.json()
    assert body["choices"][0]["text"].split() == words(hf_generate(model, prompt, 6)).split()
    assert body["choices"][0]["finish_reason"] == "length"


def test_streaming_matches_non_streaming(served):
    client, model = served
    prompt = words([5, 17, 42, 9, 77, 3, 100])
    whole = client.post("/v1/completions", json={"prompt": prompt, "max_tokens": 5, "temperature": 0, "ignore_eos": True})
    pieces = []
    with client.stream("POST", "/v1/completions", json={"prompt": prompt, "max_tokens": 5, "temperature": 0, "ignore_eos": True, "stream": True}) as r:
        for line in r.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                pieces.append(json.loads(line[6:])["choices"][0])
    assert "".join(p["text"] for p in pieces).split() == whole.json()["choices"][0]["text"].split()
    assert pieces[-1]["finish_reason"] == "length"


def test_stop_string_cuts_the_output(served):
    client, model = served
    prompt = [5, 17, 42, 9, 77, 3, 100]
    expected = words(hf_generate(model, prompt, 6)).split()
    stop = expected[3]
    r = client.post("/v1/completions", json={"prompt": words(prompt), "max_tokens": 6, "temperature": 0, "ignore_eos": True, "stop": stop})
    assert r.json()["choices"][0]["text"].split() == expected[:3]
    assert r.json()["choices"][0]["finish_reason"] == "stop"


def test_chat_completions(served):
    client, model = served
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "t5 t17 t42"}], "max_tokens": 4, "temperature": 0, "ignore_eos": True})
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["usage"] == {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}
    assert body["choices"][0]["message"]["content"].split() == words(hf_generate(model, [5, 17, 42], 4)).split()


def test_health_and_models(served):
    client, _ = served
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/v1/models").json()["data"][0]["pipelines"] == ["text"]


def test_too_long_is_rejected(served):
    client, _ = served
    r = client.post("/v1/completions", json={"prompt": words([5] * 200), "max_tokens": 100})
    assert r.status_code == 400 and "context" in r.json()["error"]


def test_a_text_server_takes_no_clips(served):
    client = served[0]
    part = {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": [part]}]})
    assert r.status_code == 400 and "no clips or images" in r.json()["error"]


def test_a_call_is_cut_to_the_servers_beat():
    """A call's microphone as the beat takes it.  20 ms at a time: the first frame is made up with silence and a
    message is left behind, after which every beat finds a frame.  A whole frame at a time: there is nothing to
    trim, and the call's frame waits for the beat.  Behind by more than two frames, the oldest is let go."""
    from omni.server import Mic

    frame, chunk = 3840, 960
    mic = Mic(frame)
    assert mic.take() == (None, 0)  # nothing has come: the beat goes without the call
    mic.push(b"\1" * chunk)
    mic.push(b"\2" * chunk)
    pcm, silence = mic.take()
    assert silence == frame - chunk and pcm == bytes(silence) + b"\1" * chunk and bytes(mic.pcm) == b"\2" * chunk
    for _ in range(3):
        for _ in range(4):
            mic.push(b"\3" * chunk)
        pcm, silence = mic.take()
        assert len(pcm) == frame and silence == 0 and len(mic.pcm) == chunk  # in step, a message in hand
    assert mic.take() == (None, 0)  # a beat with nothing new: missed, not made up
    whole = Mic(frame)
    whole.push(b"\4" * frame)
    pcm, silence = whole.take()
    assert silence == frame // 2 and len(whole.pcm) == frame // 2
    late = Mic(frame)
    late.push(b"\5" * frame)
    late.take()
    late.push(b"\6" * (4 * frame))
    assert late.take()[0] is not None and len(late.pcm) == frame // 2 + 2 * frame
    assert [len(f) for f in late.rest()] == [frame, frame] and not late.pcm


def test_calls_out_of_step_are_given_on_one_beat():
    """Three callers who picked up 23 ms apart and send 20 ms at a time.  Each is dated on its first beat, and
    from then on a beat gives the engine a frame from every one of them together, one append for all."""
    import asyncio
    import time
    from types import SimpleNamespace

    from omni.server import Mic, duplex_frame

    frame = 2 * duplex_frame()
    appends, clocks, said = [], [], []
    engine = SimpleNamespace(append_all=lambda given: appends.append((time.monotonic(), [s for s, _, _ in given])),
                             clock=lambda session, stream, clock: clocks.append((session, stream)))
    server = SimpleNamespace(mics={}, epoch=time.monotonic(), sample_rate=24000, engine=engine, beating=None)

    async def caller(session: int, after: float) -> None:
        await asyncio.sleep(after)

        async def say(event):
            said.append((session, event["session"]["audio_start_ms"]))

        mic = server.mics[session] = Mic(frame, say)
        for _ in range(20):  # 400 ms of microphone
            mic.push(bytes(960))
            await asyncio.sleep(0.02)

    async def run() -> None:
        callers = [asyncio.ensure_future(caller(s, 0.023 * s)) for s in (1, 2, 3)]
        await asyncio.sleep(0.03)
        beat = asyncio.ensure_future(Server.beat(server))
        await asyncio.gather(*callers)
        server.mics.clear()
        await beat

    asyncio.run(run())
    whole = [sessions for _, sessions in appends if len(sessions) == 3]
    assert len(whole) >= 3 and all(sorted(s) == [1, 2, 3] for s in whole)  # every beat, once all three have begun
    times = [t for t, sessions in appends if len(sessions) == 3]
    assert all(abs((b - a) - 0.08) < 0.02 for a, b in zip(times, times[1:]))  # a beat a frame time
    assert sorted(clocks) == sorted((s, stream) for s in (1, 2, 3) for stream in ("mic", "mimi_dec.pcm"))
    assert sorted(s for s, _ in said) == [1, 2, 3] and all(-80 <= ms <= 0 for _, ms in said)


def test_a_call_in_step_holds_nothing_back():
    """A call's last message came well before its first beat: all of it goes into the first frame, so the call
    waits for the beat by no more than its messages are apart.  Come only just before, it is kept for the next."""
    from omni.server import Mic

    frame, chunk = 3840, 960
    settled = Mic(frame)
    settled.push(bytes(chunk))
    settled.last = (chunk, settled.last[1] - 1.0)
    assert settled.take()[1] == frame - chunk and not settled.pcm
    fresh = Mic(frame)
    fresh.push(bytes(chunk))
    fresh.push(bytes(chunk))
    assert fresh.take()[1] == frame - chunk and len(fresh.pcm) == chunk
