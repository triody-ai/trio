"""Calls of MiniCPM-o's on a CPU: the tiny checkpoint of the model's own tests, served as `cesium serve` serves
one, with a stand-in that does no math for the flow and the vocoder.  What is held here is the server's side of
a call of this model, which is not PersonaPlex's: it hears at one rate and speaks at another, tells three of
its steppers something when a call begins, and answers a second with a second of sound or with nothing."""

import base64
import time
import wave

import numpy as np
import pytest
import torch
from starlette.testclient import TestClient

from cesium.api import create_app
from cesium.calls import Duplex, Sees
from cesium.models import minicpm_o as mo
from cesium.models.minicpm_o import call as line
from cesium.server import Server
from cesium.stepper import Binding, Manifest, Stepper
from support.minicpm_o import make

MB = 1 << 20
SECOND = 24000


class Spoken(Stepper):
    """In place of the flow and the vocoder: a unit's codes are a second of silence, in whatever voice."""

    def __init__(self, model: str, slots: int = 64, **_):
        self.models, self.voices = None, {}
        self.manifest = Manifest(name="flow", stride=mo.RATE, max_num_batched_tokens=1 << 20, max_batch_size=slots)

    def bind(self, b: Binding) -> None:
        pass

    def voice(self, name: str, voice) -> None:
        self.voices[name] = voice

    def step(self, steps):
        return [[(("bytes", bytes(2 * SECOND)), SECOND)] if r.fresh else [] for r in steps]


class Words:
    """In place of the checkpoint's tokenizer, which the tiny one has none of: a text is three tokens."""

    def encode(self, text: str) -> list[int]:
        return [10, 11, 12]


@pytest.fixture(scope="module")
def calls(tmp_path_factory):
    """A server of the tiny MiniCPM-o that holds two calls, and a client of it."""
    path = tmp_path_factory.mktemp("minicpm-o")
    make(path)
    (path / "assets").mkdir()
    heard = (np.random.default_rng(0).standard_normal(line.HEARD) * 3000).astype(np.int16)
    with wave.open(str(path / "assets" / f"{line.VOICE}.wav"), "wb") as f:
        f.setparams((1, 2, line.HEARD, 0, "NONE", "NONE"))
        f.writeframes(heard.tobytes())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mo, "Wave", Spoken)
        patch.setattr(line.voices, "read", lambda wave, models: None)
        server = Server(str(path), device="cpu", memory=256 * MB, dtype=torch.float32, pipeline="minicpm-o", sessions=2)
        server.served.duplex._tokenizer = Words()
        server.served.duplex.words = lambda: lambda token: f" t{token}"
        server.start()
        try:
            with TestClient(create_app(server)) as client:
                yield client, server
        finally:
            server.close()


def test_a_line_says_the_two_rates_and_the_first_voice_is_read(calls):
    """Before it is asked anything a line says what the model hears at and speaks at, and the voices there
    are; the first of them was read when the server started, by the ear for the backbone and for what
    speaks."""
    client, server = calls
    # The model says all a line asks of one, and of one that sees (`calls.Duplex`, `calls.Sees`).
    assert isinstance(server.served.duplex, Duplex) and isinstance(server.served.duplex, Sees)
    with client.websocket_connect("/v1/realtime") as ws:
        session = ws.receive_json()["session"]
    assert session["input_audio"] == {"rate": 16000, "frame": 1600} and session["output_audio"] == {"rate": 24000}
    assert session["video"] == {"rate": 1.0} and session["cancel"] is True
    assert session["voices"] == [line.VOICE] == sorted(server.served.duplex.loaded)
    assert set(server.served.duplex.speak.voices) == {line.VOICE} == set(server.served.duplex.omni.voices)


def test_a_call_is_heard_a_tenth_of_a_second_a_beat_and_answered_a_second_at_a_time(calls):
    """A call: three seconds of microphone, a tenth of a second a message.  What comes back of a second the
    model speaks is a second of sound, whole, and its words; and the call ends when the caller hangs up."""
    client, server = calls
    slice_ = {"type": "input_audio_buffer.append", "audio": base64.b64encode(bytes(2 * line.SLICE)).decode()}
    with client.websocket_connect("/v1/realtime") as ws:
        assert ws.receive_json()["type"] == "session.created"
        ws.send_json({"type": "session.update", "session": {"instructions": "You are a patient guide."}})
        assert ws.receive_json()["type"] == "session.updated"
        for _ in range(30):  # as a microphone gives them: a server keeps no more of a call than it is behind by
            ws.send_json(slice_)
            time.sleep(line.SLICE / line.HEARD)
        sound, words = [], []
        while len(sound) < 1 or not words:
            event = ws.receive_json()
            assert event["type"] != "error", event
            if event["type"] == "response.output_audio.delta":
                sound.append(base64.b64decode(event["delta"]))
            elif event["type"] == "response.output_audio_transcript.delta":
                words.append(event["delta"])
        assert all(len(pcm) == 2 * SECOND for pcm in sound)
        ws.send_json({"type": "input_audio_buffer.commit"})
        while ws.receive_json()["type"] != "response.done":
            pass


def test_what_a_calls_camera_shows_is_seen_a_frame_a_second(calls, monkeypatch):
    """A call that sends images as well: more of them than one a second, of which the model is shown the latest
    with a second's microphone, and no more often.  What is no image is refused out loud and the call goes on."""
    import io

    from PIL import Image

    client, server = calls
    seen = []
    vectors = server.served.duplex.hear.eye.vectors
    monkeypatch.setattr(
        server.served.duplex.hear.eye, "vectors", lambda frames: seen.append(len(frames)) or vectors(frames)
    )
    picture = io.BytesIO()
    Image.new("RGB", (64, 48), (200, 30, 90)).save(picture, format="PNG")
    image = {"type": "input_image_buffer.append", "image": base64.b64encode(picture.getvalue()).decode()}
    slice_ = {"type": "input_audio_buffer.append", "audio": base64.b64encode(bytes(2 * line.SLICE)).decode()}
    with client.websocket_connect("/v1/realtime") as ws:
        assert ws.receive_json()["type"] == "session.created"
        ws.send_json({"type": "session.update", "session": {}})
        assert ws.receive_json()["type"] == "session.updated"
        ws.send_json({"type": "input_image_buffer.append", "image": "bm90IGFuIGltYWdl"})
        for k in range(30):
            if k % 3 == 0:
                ws.send_json(image)
            ws.send_json(slice_)
            time.sleep(line.SLICE / line.HEARD)
        refused = None
        while not seen or refused is None:
            event = ws.receive_json()
            if event["type"] == "error":
                refused = event
        assert refused["error"]["code"] == "invalid_event"
        # And a call may ask the model to stop speaking: it is told it was asked, and the call goes on.
        ws.send_json({"type": "response.cancel"})
        while ws.receive_json()["type"] != "response.cancelled":
            pass
        ws.send_json({"type": "input_audio_buffer.commit"})
        while ws.receive_json()["type"] != "response.done":
            pass
    # Ten images came in three seconds, and a second was shown one.
    assert 1 <= len(seen) <= 3 and set(seen) == {1}
