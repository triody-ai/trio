"""Speech in chat completions, and clips in: the qwen-omni pipeline on the tiny random model."""

import base64
import io
import json
import wave

import pytest
import torch
from starlette.testclient import TestClient

from support.qwen_omni import (
    AUDIO,
    AUDIO_BOS,
    AUDIO_EOS,
    CODEC_END,
    CODEC_PAD,
    IMAGE,
    TEXT_BOS,
    VISION_BOS,
    VISION_EOS,
    make,
    make_tokenizer,
)
from trio_engine import pipeline
from trio_engine.api import create_app
from trio_engine.engine import Engine, chunk_for
from trio_engine.models.qwen_omni import SYSTEM_PROMPT, Encoder, Talker, Thinker, Token2Wav
from trio_engine.recipe import START
from trio_engine.server import Server

MB = 1 << 20


PROMPT = f"{SYSTEM_PROMPT} t5 t17 t42"
HEARD = f"{SYSTEM_PROMPT} <|audio_bos|><|AUDIO|><|audio_eos|> t5 t17 t42"
SEEN = f"{SYSTEM_PROMPT} <|vision_bos|><|IMAGE|><|vision_eos|> t5 t17 t42"


SEED = 7  # of every spoken answer here: a vocoder's noise is its session's own unless the session names a seed


def engine_says(engine, prompt, eos, speak, media=()):
    """What the engine gives for a request, written out by hand as the models take one: the thinker's tokens, and
    the speech of an answer that is spoken, its draws those of `SEED`.  `prompt`: the thinker's, a clip's or a
    picture's positions standing open in it; `media`: their elements, in order.  Greedy everywhere, five tokens of
    text and six codes."""
    t, k, w = "thinker", "talker", "token2wav"
    grids = [d for m in media if m.grid for d in m.grid]
    thinker = {"max_new": 5, "eos": eos, "temperature": 0.0}
    inputs = {"media": [(("bytes", m.payload), m.tokens) for m in media]} if media else None
    encoder = "encoder" if media else None
    events = []
    if speak:
        engine.open(
            pipeline.qwen_omni(encoder=encoder),
            {t: ("tokens", prompt), k: ("tokens", [-1] * (len(prompt) + 2))},
            {
                t: {**thinker, "seed": SEED},
                k: {
                    "max_new": 6,
                    "eos": [CODEC_PAD, CODEC_END],
                    "temperature": 0.0,
                    "repetition_penalty": 1.05,
                    "seed": SEED,
                },
            },
            conds={t: ("tokens", [TEXT_BOS, *grids]), w: ("tokens", [0, SEED])},
            inputs=inputs,
            on_event=events.append,
        )
    else:
        engine.open(
            pipeline.llm(t, encoder=encoder),
            {t: ("tokens", prompt)},
            {t: thinker},
            conds={t: ("tokens", grids)} if grids else None,
            inputs=inputs,
            on_event=events.append,
        )
    while engine.step():
        pass
    assert events[-1][0] == "finished", events[-1]
    text = [e[5][1][0] for e in events if e[0] == "output" and e[2] == "thinker.text"]
    if not speak:
        return text, None
    speech = b"".join(e[5][1] for e in events if e[0] == "output" and e[2] == "token2wav.audio")
    return text, torch.frombuffer(bytearray(speech), dtype=torch.int16).float() / 32767


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    path = tmp_path_factory.mktemp("model")
    make(path)
    tok = make_tokenizer(path, 255)
    # An engine of the checkpoint's models beside the server's: what a request written out by hand is asked of.
    steppers = [
        Thinker(str(path), dtype=torch.float32),
        Talker(str(path), dtype=torch.float32),
        Token2Wav(str(path)),
        Encoder(str(path), dtype=torch.float32),
    ]
    engine = Engine(START, "cpu", memory=64 * MB, chunk_bytes=chunk_for(steppers))
    for s in steppers:
        engine.add(s)
    # The end of text is whatever the thinker says third, so answers end the way real ones do.
    eos = engine_says(engine, tok.encode(PROMPT).ids, [], speak=False)[0][2]
    tok = make_tokenizer(path, eos)
    server = Server(str(path), device="cpu", memory=64 * MB, dtype=torch.float32, pipeline="qwen-omni")
    server.served.talker.sampling.update(temperature=0.0, max_new=6)  # the model is random: greedy keeps it comparable
    server.start()
    with TestClient(create_app(server)) as client:
        yield client, engine, tok, eos, path
    server.close()


def expected(engine, tok, eos):
    """The engine's answer to the prompt the server builds: system prompt, then the user's words."""
    text, wav = engine_says(engine, tok.encode(PROMPT).ids, [eos], speak=True)
    assert text[-1] == eos and len(text) == 3, "the answer ends with the end of text"
    return " ".join(f"t{t}" for t in text if t != eos), wav


def pcm(data: str, fmt: str) -> torch.Tensor:
    raw = base64.b64decode(data)
    if fmt == "wav":
        assert raw[:4] == b"RIFF" and raw[40:44] == (len(raw) - 44).to_bytes(4, "little")
        raw = raw[44:]
    return torch.frombuffer(bytearray(raw), dtype=torch.int16).float() / 32767


def test_chat_with_audio(served):
    client, engine, tok, eos, _ = served
    text, wav = expected(engine, tok, eos)
    r = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "t5 t17 t42"}],
            "max_tokens": 5,
            "temperature": 0,
            "seed": SEED,
            "modalities": ["text", "audio"],
            "audio": {"voice": "Tiny", "format": "wav"},
        },
    )
    assert r.status_code == 200, r.text
    message = r.json()["choices"][0]["message"]
    assert r.json()["choices"][0]["finish_reason"] == "stop"
    assert message["content"] is None
    assert message["audio"]["transcript"].split() == text.split()
    torch.testing.assert_close(pcm(message["audio"]["data"], "wav"), wav, atol=2e-3, rtol=0)


def test_streamed_audio(served):
    """A spoken answer streamed is the answer whole: its words, its speech and how it ended, a piece at a time."""
    client = served[0]
    ask = {
        "messages": [{"role": "user", "content": "t5 t17 t42"}],
        "max_tokens": 5,
        "temperature": 0,
        "seed": SEED,
        "modalities": ["text", "audio"],
        "audio": {"format": "pcm16"},
    }
    whole = client.post("/v1/chat/completions", json=ask).json()["choices"][0]
    transcript, data, finish = "", "", None
    with client.stream("POST", "/v1/chat/completions", json={**ask, "stream": True}) as r:
        for line in r.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                choice = json.loads(line[6:])["choices"][0]
                audio = choice["delta"].get("audio") or {}
                transcript += audio.get("transcript", "")
                data += audio.get("data", "")
                assert finish is None, "nothing after the finish"
                finish = choice["finish_reason"]
    assert transcript == whole["message"]["audio"]["transcript"] != "" and finish == whole["finish_reason"] == "stop"
    torch.testing.assert_close(pcm(data, "pcm16"), pcm(whole["message"]["audio"]["data"], "pcm16"), atol=2e-3, rtol=0)


def test_streamed_wav_chunks_are_files(served):
    """Each streamed wav chunk is a file of its own, and every chunk says its modality (vLLM-Omni's client reads both)."""
    client = served[0]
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
    client = served[0]
    r = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": " ".join(["t5"] * 300)}], "max_tokens": 300, "stream": True},
    )
    assert r.status_code == 400 and "context" in r.json()["error"]["message"]


def test_text_only_and_errors(served):
    client = served[0]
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
    """A WAV clip in the user's message is heard: the answer is the engine's to the clip as the encoder takes one,
    its tokens standing open in the prompt where the template put the clip."""
    client, engine, tok, eos, path = served
    torch.manual_seed(2)
    clip = ((torch.rand(5920) * 2 - 1) * 32767).round() / 32768  # 37 frames, as 16-bit PCM carries it
    heard = Encoder(str(path)).clip(clip.numpy())
    n = heard.tokens
    ids = tok.encode(HEARD).ids
    assert ids.count(AUDIO) == 1
    i = ids.index(AUDIO)
    text, wav = engine_says(engine, ids[:i] + [-1] * n + ids[i + 1 :], [eos], speak, [heard])
    words = [
        f"t{t}" for t in text if t not in (eos, AUDIO, AUDIO_BOS, AUDIO_EOS, IMAGE, VISION_BOS, VISION_EOS)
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
        body.update(modalities=["text", "audio"], audio={"voice": "Tiny", "format": "pcm16"}, seed=SEED)
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 200, r.text
    message = r.json()["choices"][0]["message"]
    assert r.json()["usage"]["prompt_tokens"] == len(ids) - 1 + n
    if speak:
        assert message["audio"]["transcript"].split() == words
        torch.testing.assert_close(pcm(message["audio"]["data"], "pcm16"), wav, atol=2e-3, rtol=0)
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
    """A picture in the user's message, as OpenAI's image_url data URL, is seen: the answer is the engine's to the
    picture as the encoder takes one, its six tokens standing open in the prompt where the template put it."""
    client, engine, tok, eos, path = served
    torch.manual_seed(3)
    rgb = torch.randint(0, 256, (56, 84, 3), dtype=torch.uint8).numpy()
    ids = tok.encode(SEEN).ids
    i = ids.index(IMAGE)
    text, _ = engine_says(
        engine, ids[:i] + [-1] * 6 + ids[i + 1 :], [eos], speak=False, media=[Encoder(str(path)).image(rgb)]
    )
    words = [f"t{t}" for t in text if t not in (eos, AUDIO, AUDIO_BOS, AUDIO_EOS, IMAGE, VISION_BOS, VISION_EOS)]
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
    from types import SimpleNamespace

    from PIL import Image

    from trio_engine.api import _image
    from trio_engine.models.qwen_omni import Encoder

    # What _image reads of a server.
    bare = SimpleNamespace(served=SimpleNamespace(encoder=Encoder(str(served[4]))))

    rgb = torch.randint(0, 256, (56, 84, 3), dtype=torch.uint8).numpy()
    img = Image.fromarray(rgb)
    exif = img.getexif()
    exif[0x0112] = 6  # stored sideways: shown turned 90 degrees
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    upright = _image(bare, {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()})
    plain = _image(bare, {"url": "data:image/png;base64," + base64.b64encode(png_bytes(rgb)).decode()})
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


def test_retained_thinker_video_and_audio(tmp_path, monkeypatch):
    """Real CPU forward passes with a changing image grid after an actual sample."""
    import numpy as np
    from PIL import Image

    from trio_engine.models.qwen_omni import positions

    make(tmp_path)
    make_tokenizer(tmp_path, 255)
    monkeypatch.setenv("TRIO_QWEN_THINKER_ONLY", "1")
    server = Server(str(tmp_path), device="cpu", memory=64 * MB, dtype=torch.float32, max_num_batched_tokens=11)
    served = server.served
    assert served.omni_pipeline is None and served.talker is None and served.wav is None
    # Every greedy token is a stop, for deterministic one-sample pauses.
    served.eos = list(range(256))
    emitted, observed, axes = [], [], []
    run = served.lm.step

    def collect(steps):
        result = run(steps)
        for row, token in zip(steps, result):
            assert row.start == len(observed)
            observed.extend(row.tokens)
            p = served.lm._rope([row])
            if p is None:
                p = np.broadcast_to(np.arange(row.start, len(observed)), (3, len(row.tokens)))
            axes.append(p)
            if token is not None:
                emitted.append(token)
        return result

    served.lm.step = collect

    def image(h, w):
        f = io.BytesIO()
        Image.new("RGB", (w * 28, h * 28), "red").save(f, "PNG")
        return {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64," + base64.b64encode(f.getvalue()).decode(), "max_patches": 64},
        }

    def text(t):
        return {"type": "text", "text": f"t{t}"}

    media, snapshots = [], []
    waveform = (12000 * np.sin(np.arange(12000) * 0.125)).astype("<i2")

    def picture(h, w):
        media.append(served.encoder.image(np.full((h * 28, w * 28, 3), [255, 0, 0], dtype=np.uint8)))
        return [VISION_BOS] + [-1] * (h * w) + [VISION_EOS]

    def clip(n):
        samples = waveform[:n].astype(np.float32) / 32768
        media.append(served.encoder.clip(np.pad(samples, (0, max(0, served.encoder.min_live_samples - n)))))
        return [AUDIO_BOS] + [-1] * media[-1].tokens + [AUDIO_EOS]

    server.start()
    try:
        with TestClient(create_app(server)) as client, client.websocket_connect("/v1/duplex") as ws:
            ws.send_json(
                dict(
                    type="start",
                    messages=[{"role": "user", "content": [text(1), image(2, 4), text(2)]}],
                    prefill_only=True,
                    pause_on_eos=True,
                    retain=True,
                    max_tokens=5,
                    temperature=0,
                )
            )
            assert ws.receive_json()["prefill_only"]
            expected = [1, *picture(2, 4), 2]
            for i, (h, w) in enumerate([(3, 5), (4, 3)], 1):
                ws.send_json(
                    dict(type="append", input_id=i, stream_audio=True, content=[text(3), {"type": "audio"}, text(4)])
                )
                opening = ws.receive_json()
                assert opening["type"] == "audio.open" and opening["audio_flush"]
                ws.send_bytes(waveform.tobytes())
                ws.send_json({"type": "audio.flush"})
                ws.send_json({"type": "audio.image", "image_url": image(h, w)["image_url"]})
                tail = 3200 if i == 1 else 80
                ws.send_bytes(waveform[:tail].tobytes())
                ws.send_json({"type": "audio.commit"})
                ack = ws.receive_json()
                assert ack["type"] == "input.accepted" and ack["retain"], ack
                assert ack["first_position"] == i - 1
                assert ws.receive_json() == {"type": "paused", "position": i - 1, "input_id": i}
                expected.extend([3, *clip(12000), *picture(h, w), *clip(tail), 4])
                assert observed == expected
                snapshots.append((expected.copy(), media.copy()))
                expected.append(emitted[-1])
            ws.send_json({"type": "finish", "input_id": 2})
            assert ws.receive_json()["type"] == "done"
    finally:
        server.close()
    assert len(emitted) == 2
    assert np.array_equal(np.concatenate(axes, axis=1), positions(observed, [(2, 4), (3, 5), (4, 3)], VISION_BOS))
    # Check both actual greedy decisions against an independent full replay
    # using the original non-live pipeline and the exact same tiny weights.
    steppers = [Thinker(str(tmp_path), dtype=torch.float32), Encoder(str(tmp_path), dtype=torch.float32)]
    replay = Engine(START, "cpu", memory=64 * MB, chunk_bytes=chunk_for(steppers))
    for stepper in steppers:
        replay.add(stepper)
    for (prompt, elements), token in zip(snapshots, emitted, strict=True):
        assert engine_says(replay, prompt, [], speak=False, media=elements)[0][0] == token
