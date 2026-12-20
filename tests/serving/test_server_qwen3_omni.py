"""Spoken answers from Qwen3-Omni through the server, on the tiny random model."""

import base64
import io
import json
import wave

import numpy as np
import pytest
import torch
from starlette.testclient import TestClient
from tokenizers import Tokenizer, models, pre_tokenizers

from support.qwen3_omni import ASSISTANT, EOS, IM_END, IM_START, NEWLINE, SPEAKERS, SYSTEM, USER, chat, make, multimodal
from trio_engine import pipeline, png
from trio_engine.api import create_app
from trio_engine.engine import Engine, chunk_for
from trio_engine.models.qwen3_omni import Code2Wav, Talker, Thinker
from trio_engine.recipe import START
from trio_engine.server import Server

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
    server.start()
    server.warm(words=20)
    with TestClient(create_app(server)) as client:
        yield client, path
    server.close()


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
    engine = Engine(START, "cpu", memory=64 * MB, chunk_bytes=chunk_for(steppers))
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


def test_thinker_only_serves_audio_and_images_without_speech_weights(tmp_path):
    from safetensors.torch import load_file, save_file

    multimodal(tmp_path)
    make_tokenizer(tmp_path)
    # Even the projection the spoken pipeline loads into its thinker is absent.
    checkpoint = next(tmp_path.glob("*.safetensors"))
    save_file({k: v for k, v in load_file(checkpoint).items() if k.startswith("thinker.")}, checkpoint)
    template = TEMPLATE.replace(
        "{{ m['content'] }}",
        """
    {% for part in m.content %}
    {% if part.type == 'audio' %} t254 t250 t249
    {% elif part.type == 'image' %} t253 t251 t248
    {% else %} {{ part.text }}
    {% endif %}{% endfor %}
    """,
    )
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>", "chat_template": template}))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(6400))
    audio = base64.b64encode(buf.getvalue()).decode()
    image = base64.b64encode(png.encode(np.zeros((96, 128, 3), dtype=np.uint8))).decode()
    parts = [
        # The second request resumes past a full chunk before reading any embeddings.
        {"type": "text", "text": " ".join(["t5"] * 90)},
        {"type": "input_audio", "input_audio": {"data": audio}},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}},
        {"type": "text", "text": "t17 t42"},
    ]
    body = {"messages": [{"role": "user", "content": parts}], "max_tokens": 5, "temperature": 0}
    server = Server(str(tmp_path), device="cpu", memory=64 * MB, pipeline="qwen3-thinker", max_num_batched_tokens=16)
    server.start()
    try:
        with TestClient(create_app(server)) as client:
            model = client.get("/v1/models").json()["data"][0]
            assert model["voices"] == [] and model["inputs"] == ["text", "audio", "image"]
            path = "/v1/chat/completions"
            response = client.post(path, json=body)
            assert response.status_code == 200, response.text
            full = response.json()["choices"][0]["message"]["content"]
            stream = client.post(path, json={**body, "stream": True})
            deltas = [
                json.loads(line[6:])["choices"][0]["delta"]
                for line in stream.text.splitlines()
                if line.startswith("data: {")
            ]
            assert "".join(d.get("content", "") for d in deltas) == full != ""
            assert client.post(path, json={**body, "modalities": ["audio"]}).status_code == 400
    finally:
        server.close()
