"""Speech in chat completions: the qwen-omni pipeline on the tiny random model."""

import base64
import json

import pytest
import torch
from starlette.testclient import TestClient
from tokenizers import Tokenizer, models, pre_tokenizers

from omni.models.qwen_omni import SYSTEM_PROMPT
from omni.server import Server, create_app

from test_qwen_omni import hf_run, make

transformers = pytest.importorskip("transformers")

MB = 1 << 20


PROMPT = f"{SYSTEM_PROMPT} t5 t17 t42"


def make_tokenizer(path, eos):
    tok = Tokenizer(models.WordLevel({f"t{i}": i for i in range(256)}, unk_token="t0"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(path / "tokenizer.json"))
    cfg = {"eos_token": f"t{eos}", "chat_template": "{% for m in messages %}{{ m['content'] }} {% endfor %}"}
    (path / "tokenizer_config.json").write_text(json.dumps(cfg))
    return tok


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    path = tmp_path_factory.mktemp("model")
    model = make(path)
    # The end of text is whatever the thinker says third, so answers end the way real ones do.
    tok = make_tokenizer(path, 255)
    eos = hf_run(model, tok.encode(PROMPT).ids, thinker_new=5, talker_new=6)[0][2]
    tok = make_tokenizer(path, eos)
    server = Server(str(path), device="cpu", memory=64 * MB, dtype=torch.float32, pipeline="qwen-omni")
    server.talker.sampling.update(temperature=0.0, max_new=6)  # the model is random: greedy keeps it comparable
    server.start()
    with TestClient(create_app(server)) as client:
        yield client, model, tok, eos
    server.close()


def expected(model, tok, eos):
    """The transformers answer to the prompt the server builds: system prompt, then the user's words."""
    text, wav = hf_run(model, tok.encode(PROMPT).ids, thinker_new=5, talker_new=6, eos=eos)
    assert text[-1] == eos and len(text) == 3, "the answer ends with the end of text"
    return " ".join(f"t{t}" for t in text if t != eos), wav


def pcm(data: str, fmt: str) -> torch.Tensor:
    raw = base64.b64decode(data)
    if fmt == "wav":
        assert raw[:4] == b"RIFF" and raw[40:44] == (len(raw) - 44).to_bytes(4, "little")
        raw = raw[44:]
    return torch.frombuffer(bytearray(raw), dtype=torch.int16).float() / 32767


def test_chat_with_audio(served):
    client, model, tok, eos = served
    text, wav = expected(model, tok, eos)
    torch.manual_seed(1)
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "t5 t17 t42"}], "max_tokens": 5, "temperature": 0,
        "modalities": ["text", "audio"], "audio": {"voice": "Tiny", "format": "wav"},
    })
    assert r.status_code == 200, r.text
    message = r.json()["choices"][0]["message"]
    assert r.json()["choices"][0]["finish_reason"] == "stop"
    assert message["content"] is None
    assert message["audio"]["transcript"].split() == text.split()
    torch.testing.assert_close(pcm(message["audio"]["data"], "wav"), wav.float(), atol=2e-3, rtol=0)


def test_streamed_audio(served):
    client, model, tok, eos = served
    text, wav = expected(model, tok, eos)
    torch.manual_seed(1)
    transcript, data, finish = "", "", None
    with client.stream("POST", "/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "t5 t17 t42"}], "max_tokens": 5, "temperature": 0, "stream": True,
        "modalities": ["text", "audio"], "audio": {"format": "pcm16"},
    }) as r:
        for line in r.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                choice = json.loads(line[6:])["choices"][0]
                audio = choice["delta"].get("audio") or {}
                transcript += audio.get("transcript", "")
                data += audio.get("data", "")
                assert finish is None, "nothing after the finish"
                finish = choice["finish_reason"]
    assert transcript.split() == text.split() and finish == "stop"
    torch.testing.assert_close(pcm(data, "pcm16"), wav.float(), atol=2e-3, rtol=0)


def test_streamed_wav_is_one_file(served):
    client, model, tok, eos = served
    data = ""
    with client.stream("POST", "/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "t5 t17 t42"}], "max_tokens": 5, "temperature": 0, "stream": True,
        "modalities": ["text", "audio"], "audio": {"format": "wav"},
    }) as r:
        for line in r.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                data += (json.loads(line[6:])["choices"][0]["delta"].get("audio") or {}).get("data", "")
    raw = base64.b64decode(data)
    assert raw[:4] == b"RIFF" and raw.count(b"RIFF") == 1 and len(raw) > 44


def test_too_long_is_rejected_before_streaming(served):
    client, model, tok, eos = served
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": " ".join(["t5"] * 300)}],
                                                   "max_tokens": 300, "stream": True})
    assert r.status_code == 400 and "context" in r.json()["error"]


def test_text_only_and_errors(served):
    client, model, tok, eos = served
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "t5 t17"}], "max_tokens": 3, "temperature": 0})
    assert r.status_code == 200 and isinstance(r.json()["choices"][0]["message"]["content"], str)
    assert client.get("/v1/models").json()["data"][0]["pipelines"] == ["text", "omni"]
    bad = {"messages": [{"role": "user", "content": "t5"}], "modalities": ["text", "audio"], "audio": {"voice": "nobody"}}
    assert client.post("/v1/chat/completions", json=bad).status_code == 400
    bad = {"messages": [{"role": "user", "content": "t5"}], "modalities": ["text", "audio"], "stop": "t9"}
    assert client.post("/v1/chat/completions", json=bad).status_code == 400
