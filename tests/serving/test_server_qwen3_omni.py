"""Spoken answers from Qwen3-Omni through the server, on the tiny random model."""

import base64
import gc
import json

import pytest
import torch
from starlette.testclient import TestClient
from tokenizers import Tokenizer, models, pre_tokenizers

from cesium import pipeline
from cesium.api import create_app
from cesium.engine import Engine, chunk_for
from cesium.models.qwen3_omni import Code2Wav, Talker, Thinker
from cesium.server import Server
from support.qwen3_omni import ASSISTANT, EOS, IM_END, IM_START, NEWLINE, SPEAKERS, SYSTEM, USER, chat, make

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
    make(path)
    make_tokenizer(path)
    server = Server(str(path), device="cpu", memory=64 * MB, dtype=torch.float32, pipeline="qwen3-omni")
    server.served.talker.sampling.update(temperature=0.0, max_new=8)  # the model is random: greedy keeps it comparable
    collecting = gc.isenabled()
    server.start()
    server.warm(words=20)
    with TestClient(create_app(server)) as client:
        yield client, path
    server.close()
    # A server that starts turns the collector off for the whole process, and keeps from it all there is:
    # afterwards it is on again, and has it all.
    if collecting:
        gc.unfreeze()
        gc.enable()


#: One user turn, answered in five tokens of text and in Ethan's voice.
ASK = {
    "messages": [{"role": "user", "content": "t17 t42 t9"}],
    "max_tokens": 5,
    "temperature": 0,
    "modalities": ["text", "audio"],
    "audio": {"voice": "Ethan", "format": "pcm16"},
}


def samples(pcm: bytes) -> torch.Tensor:
    return torch.frombuffer(bytearray(pcm), dtype=torch.int16).float() / 32767


def test_a_spoken_answer_is_the_engines(served):
    """The answer to a chat is what the engine gives for the request written out by hand: the chat as the template
    renders it, the talker hearing the user's turn (from its <|im_start|> to the assistant's) and the nine
    positions around the first token, and speaking as the voice that was named."""
    client, path = served
    steppers = [Thinker(str(path), dtype=torch.float32), Talker(str(path), dtype=torch.float32), Code2Wav(str(path))]
    engine = Engine("cpu", memory=64 * MB, chunk_bytes=chunk_for(steppers))
    for s in steppers:
        engine.add(s)
    prompt = chat(("user", [17, 42, 9]))
    turn = [0, prompt.index(IM_START, 1)]
    events = []
    engine.open(
        pipeline.qwen3_omni(),
        {"thinker": ("tokens", prompt), "talker": ("tokens", [-1] * (turn[1] - turn[0] + 9))},
        {
            "thinker": {"max_new": 5, "eos": [IM_END], "temperature": 0.0},
            "talker": {"max_new": 8, "eos": [EOS], "temperature": 0.0, "repetition_penalty": 1.05},
        },
        conds={"thinker": ("tokens", [*prompt[-3:], *turn]), "talker": ("tokens", [SPEAKERS["ethan"]])},
        on_event=events.append,
    )
    while engine.step():
        pass
    assert events[-1][0] == "finished", events[-1]
    text = [e[5][1][0] for e in events if e[0] == "output" and e[2] == "thinker.text"]
    wav = samples(b"".join(e[5][1] for e in events if e[0] == "output" and e[2] == "code2wav.audio"))

    r = client.post("/v1/chat/completions", json=ASK)
    assert r.status_code == 200, r.text
    audio = r.json()["choices"][0]["message"]["audio"]
    assert audio["transcript"].split() == [f"t{t}" for t in text if t != IM_END] != []
    torch.testing.assert_close(samples(base64.b64decode(audio["data"])), wav, atol=2e-3, rtol=0)


def test_a_spoken_answer_streamed_is_the_answer_whole(served):
    client, _ = served
    whole = client.post("/v1/chat/completions", json=ASK).json()["choices"][0]["message"]["audio"]
    r = client.post("/v1/chat/completions", json={**ASK, "stream": True})
    assert r.status_code == 200, r.text
    deltas = [json.loads(line[6:])["choices"][0]["delta"] for line in r.text.splitlines() if line.startswith("data: {")]
    transcript = "".join(d.get("audio", {}).get("transcript", "") for d in deltas)
    pcm = b"".join(base64.b64decode(d["audio"]["data"]) for d in deltas if "data" in d.get("audio", {}))
    assert transcript == whole["transcript"] != ""
    torch.testing.assert_close(samples(pcm), samples(base64.b64decode(whole["data"])), atol=2e-3, rtol=0)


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
