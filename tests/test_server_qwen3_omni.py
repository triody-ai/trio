"""Spoken answers from Qwen3-Omni through the server, on the tiny random model."""

import base64
import json

import pytest
import torch
from starlette.testclient import TestClient
from tokenizers import Tokenizer, models, pre_tokenizers

from cesium.server import Server, create_app

from test_qwen3_omni import ASSISTANT, IM_END, IM_START, NEWLINE, SYSTEM, USER, chat, hf_run, make

transformers = pytest.importorskip("transformers")

MB = 1 << 20
TEMPLATE = (
    "{% for m in messages %}<|im_start|> {{ m['role'] }} nl {{ m['content'] }} <|im_end|> nl {% endfor %}"
    "{% if add_generation_prompt %}<|im_start|> assistant nl {% endif %}"
)


def make_tokenizer(path):
    vocab = {f"t{i}": i for i in range(256)}
    for name, i in {
        "<|im_start|>": IM_START,
        "<|im_end|>": IM_END,
        "user": USER,
        "assistant": ASSISTANT,
        "system": SYSTEM,
        "nl": NEWLINE,
    }.items():
        vocab.pop(f"t{i}")
        vocab[name] = i
    tok = Tokenizer(models.WordLevel(vocab, unk_token="t0"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens(["<|im_start|>", "<|im_end|>"])
    tok.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>", "chat_template": TEMPLATE}))


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    path = tmp_path_factory.mktemp("model")
    model = make(path)
    make_tokenizer(path)
    server = Server(str(path), device="cpu", memory=64 * MB, dtype=torch.float32, pipeline="qwen3-omni")
    server.talker.sampling.update(temperature=0.0, max_new=8)  # the model is random: greedy keeps it comparable
    server.start()
    server.warm(words=20)
    with TestClient(create_app(server)) as client:
        yield client, model
    server.close()


@pytest.mark.parametrize("stream", [False, True])
def test_a_spoken_answer_is_transformers(served, stream):
    client, model = served
    prompt = chat(("user", [17, 42, 9]))
    text, _, wav = hf_run(model, prompt, thinker_new=5, talker_new=8)
    body = {
        "messages": [{"role": "user", "content": "t17 t42 t9"}],
        "max_tokens": 5,
        "temperature": 0,
        "modalities": ["text", "audio"],
        "audio": {"voice": "Ethan", "format": "pcm16"},
        "stream": stream,
    }
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 200, r.text
    if stream:
        deltas = [
            json.loads(line[6:])["choices"][0]["delta"] for line in r.text.splitlines() if line.startswith("data: {")
        ]
        transcript = "".join(d.get("audio", {}).get("transcript", "") for d in deltas)
        pcm = b"".join(base64.b64decode(d["audio"]["data"]) for d in deltas if "data" in d.get("audio", {}))
    else:
        audio = r.json()["choices"][0]["message"]["audio"]
        transcript, pcm = audio["transcript"], base64.b64decode(audio["data"])
    assert transcript.split() == [f"t{t}" for t in text if t != IM_END]
    got = torch.frombuffer(bytearray(pcm), dtype=torch.int16).float() / 32767
    torch.testing.assert_close(got, wav.clamp(-1, 1), atol=2e-3, rtol=0)


def test_voices(served):
    client, _ = served
    body = {
        "messages": [{"role": "user", "content": "t5"}],
        "modalities": ["text", "audio"],
        "audio": {"voice": "nobody"},
    }
    r = client.post("/v1/chat/completions", json=body)
    assert (
        r.status_code == 400 and "Ethan" in r.json()["error"]["message"] and "Chelsie" in r.json()["error"]["message"]
    )
