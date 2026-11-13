"""Speech in chat completions, and clips in: the qwen-omni pipeline on the tiny random model."""

import base64
import io
import json
import wave

import pytest
import torch
from starlette.testclient import TestClient
from tokenizers import Tokenizer, models, pre_tokenizers

from cesium.models.qwen_omni import SYSTEM_PROMPT
from cesium.server import Server, create_app

from test_qwen_omni import AUDIO, AUDIO_BOS, AUDIO_EOS, IMAGE, VISION_BOS, VISION_EOS, features, hf_run, make, picture

transformers = pytest.importorskip("transformers")

MB = 1 << 20


PROMPT = f"{SYSTEM_PROMPT} t5 t17 t42"
HEARD = f"{SYSTEM_PROMPT} <|audio_bos|><|AUDIO|><|audio_eos|> t5 t17 t42"
SEEN = f"{SYSTEM_PROMPT} <|vision_bos|><|IMAGE|><|vision_eos|> t5 t17 t42"
# A clip's or a picture's part in a message renders as the real template renders it.
TEMPLATE = (
    "{% for m in messages %}{% if m['content'] is string %}{{ m['content'] }} {% else %}{% for c in m['content'] %}"
    "{% if c['type'] == 'audio' %}<|audio_bos|><|AUDIO|><|audio_eos|> {% elif c['type'] == 'image' %}"
    "<|vision_bos|><|IMAGE|><|vision_eos|> {% else %}{{ c['text'] }} {% endif %}"
    "{% endfor %}{% endif %}{% endfor %}"
)


def make_tokenizer(path, eos):
    vocab = {f"t{i}": i for i in range(256)}
    special = {
        "<|AUDIO|>": AUDIO,
        "<|audio_bos|>": AUDIO_BOS,
        "<|audio_eos|>": AUDIO_EOS,
        "<|IMAGE|>": IMAGE,
        "<|vision_bos|>": VISION_BOS,
        "<|vision_eos|>": VISION_EOS,
    }
    for name, i in special.items():
        del vocab[f"t{i}"]
        vocab[name] = i
    tok = Tokenizer(models.WordLevel(vocab, unk_token="t0"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens(list(special))
    tok.save(str(path / "tokenizer.json"))
    cfg = {"eos_token": f"t{eos}", "chat_template": TEMPLATE}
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
        yield client, model, tok, eos, path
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
    client, model, tok, eos, _ = served
    text, wav = expected(model, tok, eos)
    torch.manual_seed(1)
    r = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "t5 t17 t42"}],
            "max_tokens": 5,
            "temperature": 0,
            "modalities": ["text", "audio"],
            "audio": {"voice": "Tiny", "format": "wav"},
        },
    )
    assert r.status_code == 200, r.text
    message = r.json()["choices"][0]["message"]
    assert r.json()["choices"][0]["finish_reason"] == "stop"
    assert message["content"] is None
    assert message["audio"]["transcript"].split() == text.split()
    torch.testing.assert_close(pcm(message["audio"]["data"], "wav"), wav.float(), atol=2e-3, rtol=0)


def test_streamed_audio(served):
    client, model, tok, eos, _ = served
    text, wav = expected(model, tok, eos)
    torch.manual_seed(1)
    transcript, data, finish = "", "", None
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "t5 t17 t42"}],
            "max_tokens": 5,
            "temperature": 0,
            "stream": True,
            "modalities": ["text", "audio"],
            "audio": {"format": "pcm16"},
        },
    ) as r:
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


def test_streamed_wav_chunks_are_files(served):
    """Each streamed wav chunk is a file of its own, and every chunk says its modality (vLLM-Omni's client reads both)."""
    client, model, tok, eos, _ = served
    files, kinds = [], set()
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "t5 t17 t42"}],
            "max_tokens": 5,
            "temperature": 0,
            "stream": True,
            "modalities": ["text", "audio"],
            "audio": {"format": "wav"},
        },
    ) as r:
        for line in r.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                c = json.loads(line[6:])
                data = (c["choices"][0]["delta"].get("audio") or {}).get("data")
                if data:
                    files.append(base64.b64decode(data))
                    assert c["modality"] == "audio"
                kinds.add(c.get("modality"))
    assert files and all(f[:4] == b"RIFF" and f[40:44] == (len(f) - 44).to_bytes(4, "little") for f in files)
    assert {"text", "audio"} <= kinds


def test_too_long_is_rejected_before_streaming(served):
    client, model, tok, eos, _ = served
    r = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": " ".join(["t5"] * 300)}], "max_tokens": 300, "stream": True},
    )
    assert r.status_code == 400 and "context" in r.json()["error"]["message"]


def test_text_only_and_errors(served):
    client, model, tok, eos, _ = served
    r = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "t5 t17"}], "max_tokens": 3, "temperature": 0},
    )
    assert r.status_code == 200 and isinstance(r.json()["choices"][0]["message"]["content"], str)
    model_ = client.get("/v1/models").json()["data"][0]
    assert (model_["pipelines"], model_["inputs"]) == (["text", "omni"], ["text", "audio", "image"])
    bad = {
        "messages": [{"role": "user", "content": "t5"}],
        "modalities": ["text", "audio"],
        "audio": {"voice": "nobody"},
    }
    assert client.post("/v1/chat/completions", json=bad).status_code == 400
    bad = {"messages": [{"role": "user", "content": "t5"}], "modalities": ["text", "audio"], "stop": "t9"}
    assert client.post("/v1/chat/completions", json=bad).status_code == 400


def wav_bytes(x: torch.Tensor, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((x * 32768).round().clamp(-32768, 32767).to(torch.int16).numpy().tobytes())
    return buf.getvalue()


@pytest.mark.parametrize("speak", [True, False])
def test_chat_hears(served, speak):
    """A WAV clip in the user's message is heard: the answer is transformers' on the processor's features of it."""
    client, model, tok, eos, path = served
    torch.manual_seed(2)
    clip = ((torch.rand(5920) * 2 - 1) * 32767).round() / 32768  # 37 frames, as 16-bit PCM carries it
    mel, n = features(path, clip)
    ids = tok.encode(HEARD).ids
    assert ids.count(AUDIO) == 1
    i = ids.index(AUDIO)
    hf_text, hf_wav = hf_run(
        model, ids[:i] + [AUDIO] * n + ids[i + 1 :], thinker_new=5, talker_new=6, eos=eos, audio=mel
    )
    words = [
        f"t{t}" for t in hf_text if t not in (eos, AUDIO, AUDIO_BOS, AUDIO_EOS, IMAGE, VISION_BOS, VISION_EOS)
    ]  # a random model says those too
    part = {
        "type": "input_audio",
        "input_audio": {"data": base64.b64encode(wav_bytes(clip, 16000)).decode(), "format": "wav"},
    }
    body = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [part, {"type": "text", "text": "t5 t17 t42"}]},
        ],
        "max_tokens": 5,
        "temperature": 0,
    }
    if speak:
        body.update(modalities=["text", "audio"], audio={"voice": "Tiny", "format": "pcm16"})
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 200, r.text
    message = r.json()["choices"][0]["message"]
    assert r.json()["usage"]["prompt_tokens"] == len(ids) - 1 + n
    if speak:
        assert message["audio"]["transcript"].split() == words
        torch.testing.assert_close(pcm(message["audio"]["data"], "pcm16"), hf_wav.float(), atol=2e-3, rtol=0)
    else:
        assert message["content"].split() == words


def test_a_clip_must_be_wav(served):
    client = served[0]
    part = {"type": "input_audio", "input_audio": {"data": base64.b64encode(b"not a wav").decode(), "format": "wav"}}
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": [part]}]})
    assert r.status_code == 400 and "WAV" in r.json()["error"]["message"]
    part["input_audio"]["format"] = "mp3"
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": [part]}]})
    assert r.status_code == 400 and "wav" in r.json()["error"]["message"]


def png_bytes(rgb) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def test_chat_sees(served):
    """A picture in the user's message, as OpenAI's image_url data URL, is seen: the answer is transformers' on its patches."""
    client, model, tok, eos, path = served
    torch.manual_seed(3)
    rgb = torch.randint(0, 256, (56, 84, 3), dtype=torch.uint8).numpy()
    patches, grid = picture(path, rgb)
    ids = tok.encode(SEEN).ids
    i = ids.index(IMAGE)
    hf_text, _ = hf_run(
        model, ids[:i] + [IMAGE] * 6 + ids[i + 1 :], thinker_new=5, talker_new=6, eos=eos, image=(patches, grid)
    )
    words = [f"t{t}" for t in hf_text if t not in (eos, AUDIO, AUDIO_BOS, AUDIO_EOS, IMAGE, VISION_BOS, VISION_EOS)]
    url = "data:image/png;base64," + base64.b64encode(png_bytes(rgb)).decode()
    body = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "t5 t17 t42"}],
            },
        ],
        "max_tokens": 5,
        "temperature": 0,
    }
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["choices"][0]["message"]["content"].split() == words
    assert r.json()["usage"]["prompt_tokens"] == len(ids) - 1 + 6


def test_a_picture_must_be_an_image(served):
    client = served[0]
    part = {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + base64.b64encode(b"not a png").decode()},
    }
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": [part]}]})
    assert r.status_code == 400 and "image" in r.json()["error"]["message"]
    part["image_url"]["url"] = "https://example.com/a.png"
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": [part]}]})
    assert r.status_code == 400 and "data URL" in r.json()["error"]["message"]


@pytest.mark.parametrize(
    "content",
    [
        ["hello"],
        [{"type": "input_audio"}],
        [{"type": "input_audio", "input_audio": {"format": "wav"}}],
        [{"type": "input_audio", "input_audio": "AAAA"}],
        [{"type": "input_audio", "input_audio": {"data": 123}}],
        [{"type": "image_url"}],
        [{"type": "image_url", "image_url": {"url": 5}}],
        [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}],
        [{"type": "video", "video": "clip.mp4"}],
    ],
)
def test_malformed_parts_are_refused(served, content):
    r = served[0].post("/v1/chat/completions", json={"messages": [{"role": "user", "content": content}]})
    assert r.status_code == 400, r.text


def test_malformed_messages_are_refused(served):
    for messages in (None, "hi", ["hi"], [{"content": "no role"}]):
        r = served[0].post("/v1/chat/completions", json={"messages": messages})
        assert r.status_code == 400, (messages, r.text)


def test_odd_sample_rates_are_refused(served):
    part = {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav_bytes(torch.zeros(8), 44101)).decode()}}
    r = served[0].post("/v1/chat/completions", json={"messages": [{"role": "user", "content": [part]}]})
    assert r.status_code == 400 and "44101 Hz" in r.json()["error"]["message"]


def test_a_picture_is_turned_upright(served):
    """A camera JPEG's EXIF orientation is applied, as transformers' loader does: the grid is the upright one."""
    from PIL import Image

    from cesium.models.qwen_omni import Encoder
    from cesium.server import _image

    class Bare:  # what _image reads of a server
        encoder = Encoder(str(served[4]))

    rgb = torch.randint(0, 256, (56, 84, 3), dtype=torch.uint8).numpy()
    img = Image.fromarray(rgb)
    exif = img.getexif()
    exif[0x0112] = 6  # stored sideways: shown turned 90 degrees
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    upright = _image(Bare, {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()})
    plain = _image(Bare, {"url": "data:image/png;base64," + base64.b64encode(png_bytes(rgb)).decode()})
    assert (upright.grid, plain.grid) == ((3, 2), (2, 3))


def test_a_decompression_bomb_is_refused(served, monkeypatch):
    from PIL import Image

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    rgb = torch.randint(0, 256, (56, 84, 3), dtype=torch.uint8).numpy()
    url = "data:image/png;base64," + base64.b64encode(png_bytes(rgb)).decode()
    r = served[0].post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]},
    )
    assert r.status_code == 400 and "too large" in r.json()["error"]["message"]
