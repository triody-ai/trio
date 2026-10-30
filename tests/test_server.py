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
