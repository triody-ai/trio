"""Calls of MiniCPM-o's on a CPU: the tiny checkpoint of the model's own tests, served as `trio serve` serves
one, with a stand-in that does no math for the flow and the vocoder.  What is held here is the server's side of
a call of this model, which is not PersonaPlex's: it hears at one rate and speaks at another, tells three of
its steppers something when a call begins, and answers a second with a second of sound or with nothing."""

import base64
import contextlib
import json
import random
import threading
import time
import types
import wave
from pathlib import Path

import numpy as np
import pytest
import torch
from starlette.testclient import TestClient

from support.minicpm_o import DELEGATE, DELEGATE_END, TASK, make
from trio_engine.api import create_app
from trio_engine.calls import Duplex, Sees
from trio_engine.models import minicpm_o as mo
from trio_engine.models.minicpm_o import call as line
from trio_engine.models.minicpm_o.layout import Tokens
from trio_engine.server import Server
from trio_engine.stepper import Binding, Manifest, Stepper

MB = 1 << 20
SECOND = 24000


class Spoken(Stepper):
    """In place of the flow and the vocoder: a unit's codes are a second of silence, in whatever voice, and a
    unit of no codes is no sound, handed over as `Wave` hands it."""

    def __init__(self, model: str, slots: int = 64, **_):
        self.models, self.voices = None, {}
        self.manifest = Manifest(name="flow", stride=mo.RATE, max_num_batched_tokens=1 << 20, max_batch_size=slots)

    def bind(self, b: Binding) -> None:
        pass

    def voice(self, name: str, voice) -> None:
        self.voices[name] = voice

    def step(self, steps):
        return [[(("bytes", bytes(2 * SECOND)), SECOND)] if r.fresh else [(("bytes", b""), 0)] for r in steps]


class Words:
    """In place of the checkpoint's tokenizer, which the tiny one has none of: a text is a token a word."""

    def encode(self, text: str) -> list[int]:
        return [10 + len(word) % 20 for word in text.split()]

    def decode(self, tokens: list[int]) -> str:
        return " ".join(f"t{t}" for t in tokens)


@pytest.fixture(scope="module")
def calls(tmp_path_factory):
    """A server of the tiny MiniCPM-o that holds two calls, and a client of it."""
    yield from serving(tmp_path_factory.mktemp("minicpm-o"), "minicpm-o")


@pytest.fixture(scope="module")
def four_calls(tmp_path_factory):
    """A server of the tiny MiniCPM-o that holds four calls, and a client of it."""
    yield from serving(tmp_path_factory.mktemp("minicpm-o-four"), "minicpm-o", sessions=4)


@pytest.fixture(scope="module")
def venus(tmp_path_factory):
    """A server of a tiny Realtime-Venus, one that hands tasks off as often as it speaks, and a client of it."""
    made = {"eager": 1.0, "delegating": 3.0, "worded": True}
    yield from serving(tmp_path_factory.mktemp("realtime-venus"), "realtime-venus", **made)


@pytest.fixture(scope="module")
def venus_listening(tmp_path_factory):
    """A tiny Realtime-Venus that hands tasks off, and also listens: one that is quiet now and then."""
    made = {"eager": 3.0, "delegating": 3.0, "worded": True}
    yield from serving(tmp_path_factory.mktemp("realtime-venus-listening"), "realtime-venus", **made)


@pytest.fixture(scope="module")
def sage(tmp_path_factory):
    """A tiny Sage-Interaction: MiniCPM-o's call, handing off with `<|delegate|>` as often as it speaks."""
    made = {"eager": 1.0, "sage": True, "worded": True}
    yield from serving(tmp_path_factory.mktemp("sage-interaction"), "sage-interaction", **made)


@pytest.fixture(scope="module")
def sage_listening(tmp_path_factory):
    """A tiny Sage-Interaction that hands tasks off, and also listens."""
    made = {"eager": 3.0, "sage": True, "worded": True}
    yield from serving(tmp_path_factory.mktemp("sage-interaction-listening"), "sage-interaction", **made)


@pytest.fixture(scope="module")
def remembering(tmp_path_factory):
    """A tiny Realtime-Venus that keeps a minute of each call on the host, and may be asked of it in words."""
    made = {"eager": 2.5, "delegating": 3.0, "worded": True}
    yield from serving(
        tmp_path_factory.mktemp("realtime-venus-remembering"), "realtime-venus", {"remember": 60.0}, **made
    )


def serving(path, pipeline: str, kept: dict | None = None, sessions: int = 2, **made):
    make(path, **made)
    (path / "assets").mkdir()
    heard = (np.random.default_rng(0).standard_normal(line.HEARD) * 3000).astype(np.int16)
    with wave.open(str(path / "assets" / f"{line.VOICE}.wav"), "wb") as f:
        f.setparams((1, 2, line.HEARD, 0, "NONE", "NONE"))
        f.writeframes(heard.tobytes())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mo, "Wave", Spoken)
        patch.setattr(line.voices, "read", lambda wave, models: None)
        server = Server(
            str(path),
            device="cpu",
            memory=256 * MB,
            dtype=torch.float32,
            pipeline=pipeline,
            sessions=sessions,
            **(kept or {}),
        )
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


def test_calls_that_pick_up_apart_are_heard_a_second_at_a_time_on_one_beat(four_calls):
    """Four calls, picking up at tenths of a second apart drawn at random: each is put in step with the server's
    beat, silence before its first tenth, so that the seconds of all end on the same beats and the ear hears
    them as one batch, not one call at a time (a batch each at a phase of its own, as many as there are
    calls)."""
    client, server = four_calls
    rows: list[int] = []

    def heard(name: str, sessions: list[int], took: float) -> None:
        if name == "hear":
            rows.append(len(sessions))

    server.engine.on_batch.append(heard)
    slice_ = {"type": "input_audio_buffer.append", "audio": base64.b64encode(bytes(2 * line.SLICE)).decode()}
    phases = [0, *sorted(random.Random(7).sample(range(1, 10), 3))]
    try:
        with contextlib.ExitStack() as stack:
            lines = [stack.enter_context(client.websocket_connect("/v1/realtime")) for _ in phases]
            for ws in lines:
                assert ws.receive_json()["type"] == "session.created"
                ws.send_json({"type": "session.update", "session": {"instructions": "You are a patient guide."}})
                assert ws.receive_json()["type"] == "session.updated"
            for k in range(40 + phases[-1]):
                for ws, phase in zip(lines, phases):
                    if phase <= k < phase + 40:
                        ws.send_json(slice_)
                time.sleep(line.SLICE / line.HEARD)
            for ws in lines:
                ws.send_json({"type": "input_audio_buffer.commit"})
                while ws.receive_json()["type"] != "response.done":
                    pass
    finally:
        server.engine.on_batch.remove(heard)
    # Three seconds of the four together, each a batch of all; a call's last tenths, alone or with fewer, when
    # it ends.
    assert rows.count(len(phases)) >= 3 and len(rows) - rows.count(len(phases)) <= len(phases), (phases, rows)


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


@pytest.mark.parametrize("model", ["calls", "venus"])
def test_a_call_asked_to_stop_has_every_second_answered_once(model, request):
    """The caller asks the model to stop while it speaks, and the call goes on.  What the speech decoder had of
    the turn is dropped, and the backbone says the rest of its unit to no one: the line counts by what the
    backbone did (`trio.unit.done`), so every second of the call is answered once, in order, none waiting
    on sound that is not coming."""
    client, _ = request.getfixturevalue(model)
    voice = (np.random.default_rng(2).standard_normal(100 * line.SLICE) * 3000).astype(np.int16).reshape(100, -1)
    with client.websocket_connect("/v1/realtime") as ws:
        assert ws.receive_json()["type"] == "session.created"
        ws.send_json({"type": "session.update", "session": {}})
        assert ws.receive_json()["type"] == "session.updated"
        for k, pcm in enumerate(voice):
            if k in (30, 60):
                ws.send_json({"type": "response.cancel"})
            ws.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm.tobytes()).decode()})
            time.sleep(line.SLICE / line.HEARD)
        ws.send_json({"type": "input_audio_buffer.commit"})
        answered, cancelled = [], 0
        while (event := ws.receive_json())["type"] != "response.done":
            assert event["type"] != "error", event
            cancelled += event["type"] == "response.cancelled"
            if event["type"] == "trio.unit.done":
                answered.append(event["unit"])
    assert cancelled == 2
    assert answered == list(range(len(answered))) and len(answered) >= 10


def test_a_line_of_a_model_that_hands_tasks_off_says_the_function_it_calls(venus):
    """Realtime-Venus on a line: the session says the one function the model calls (`delegate`, a task in words),
    and that it answers a result of its own accord; MiniCPM-o's line says none."""
    client, server = venus
    assert isinstance(server.served.duplex, line.Delegating)
    with client.websocket_connect("/v1/realtime") as ws:
        session = ws.receive_json()["session"]
    assert [tool["name"] for tool in session["tools"]] == ["delegate"]
    assert server.served.duplex.capabilities["auto_tool_reply_generation"] is True


def test_a_task_the_model_hands_off_is_asked_of_the_call(venus):
    """The model hands a task off as it speaks: the call is asked it as a function call, the task in words, and
    hears none of it."""
    client, _ = venus
    voice = (np.random.default_rng(1).standard_normal(100 * line.SLICE) * 3000).astype(np.int16).reshape(100, -1)
    with client.websocket_connect("/v1/realtime") as ws:
        assert ws.receive_json()["type"] == "session.created"
        ws.send_json({"type": "session.update", "session": {}})
        assert ws.receive_json()["type"] == "session.updated"
        for pcm in voice:
            ws.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm.tobytes()).decode()})
            time.sleep(line.SLICE / line.HEARD)
        ws.send_json({"type": "input_audio_buffer.commit"})
        asked, said = [], []
        while (event := ws.receive_json())["type"] != "response.done":
            assert event["type"] != "error", event
            if event["type"] == "response.output_item.done":
                asked.append(event["item"])
            elif event["type"] == "response.output_audio_transcript.delta":
                said += event["delta"].split()
    assert asked and all(item["type"] == "function_call" and item["name"] == "delegate" for item in asked)
    assert all(json.loads(item["arguments"])["task"] for item in asked)
    assert len({item["call_id"] for item in asked}) == len(asked)
    assert f"t{DELEGATE}" not in said and f"t{DELEGATE_END}" not in said


def test_sage_is_served_as_a_minicpm_o_call_that_hands_tasks_off(sage):
    """The catalog's row is MiniCPM-o's call: the same tool, `delegate` with the task in words, and the checkpoint's
    tokens say the handoff is `<|delegate|>` with no end token and no `<backend>`."""
    client, server = sage
    duplex = server.served.duplex
    assert isinstance(duplex, line.Delegating)
    assert duplex.omni.tokens.delegate == DELEGATE
    assert duplex.omni.tokens.delegate_end is None and duplex.omni.tokens.backend is None
    with client.websocket_connect("/v1/realtime") as ws:
        session = ws.receive_json()["session"]
    assert [tool["name"] for tool in session["tools"]] == ["delegate"]
    assert session["tools"][0]["parameters"]["required"] == ["task"]
    assert duplex.capabilities["auto_tool_reply_generation"] is True


def test_a_delegate_action_is_asked_of_the_call_and_not_spoken(sage):
    """`<|delegate|>` and the task it frames are not in the transcript.  The call is asked the task as a function
    call, the same event Realtime-Venus's line sends."""
    client, _ = sage
    voice = (np.random.default_rng(1).standard_normal(100 * line.SLICE) * 3000).astype(np.int16).reshape(100, -1)
    with client.websocket_connect("/v1/realtime") as ws:
        assert ws.receive_json()["type"] == "session.created"
        ws.send_json({"type": "session.update", "session": {}})
        assert ws.receive_json()["type"] == "session.updated"
        for pcm in voice:
            ws.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm.tobytes()).decode()})
            time.sleep(line.SLICE / line.HEARD)
        ws.send_json({"type": "input_audio_buffer.commit"})
        asked, said = [], []
        while (event := ws.receive_json())["type"] != "response.done":
            assert event["type"] != "error", event
            if event["type"] == "response.output_item.done":
                asked.append(event["item"])
            elif event["type"] == "response.output_audio_transcript.delta":
                said += event["delta"].split()
    assert asked and all(item["type"] == "function_call" and item["name"] == "delegate" for item in asked)
    assert all(json.loads(item["arguments"]) == {"task": f"t{TASK}"} for item in asked)
    assert f"t{DELEGATE}" not in said and f"t{TASK}" not in said


def test_a_result_the_call_tells_sage_is_the_tool_turn(sage, monkeypatch):
    """The call tells the model a task's result.  What is read, before any of the microphone, is the tool turn:
    `<|im_start|>tool`, the result, `<|im_end|>`.  Nothing to say, or more than the ear reads, is refused, and
    the call goes on."""
    client, server = sage
    senses = server.served.duplex.hear
    read, step = [], senses.step
    encoded = []
    encode = server.served.duplex.tokenizer.encode

    def stepped(steps):
        read.extend((r.fresh, len(r.beside[0][2][1]) // senses.hidden // 4) for r in steps if r.beside)
        return step(steps)

    monkeypatch.setattr(senses, "step", stepped)
    monkeypatch.setattr(server.served.duplex.tokenizer, "encode", lambda text: encoded.append(text) or encode(text))
    slice_ = {"type": "input_audio_buffer.append", "audio": base64.b64encode(bytes(2 * line.SLICE)).decode()}
    too_long = " ".join(["word"] * server.served.duplex.most)
    with client.websocket_connect("/v1/realtime") as ws:
        assert ws.receive_json()["type"] == "session.created"
        ws.send_json({"type": "session.update", "session": {}})
        assert ws.receive_json()["type"] == "session.updated"
        for n, output in enumerate(("   ", too_long)):
            item = {"type": "function_call_output", "output": output}
            ws.send_json({"type": "conversation.item.create", "event_id": f"told_{n}", "item": item})
            while (event := ws.receive_json())["type"] != "error":
                pass
            assert event["error"]["code"] == "invalid_event" and event["error"]["event_id"] == f"told_{n}"
        result = {"type": "function_call_output", "call_id": "call_1", "output": "It is sunny."}
        ws.send_json({"type": "conversation.item.create", "item": result})
        for _ in range(30):
            ws.send_json(slice_)
            time.sleep(line.SLICE / line.HEARD)
        ws.send_json({"type": "input_audio_buffer.commit"})
        while ws.receive_json()["type"] != "response.done":
            pass
    turn = next(text for text in encoded if '"content":"It is sunny."' in text)
    body = json.loads(turn.removeprefix("<|im_start|>tool\n").removesuffix("<|im_end|>"))
    assert body == {
        "type": "delegate_result",
        "task_id": "call_1",
        "status": "ok",
        "query": "",
        "content": "It is sunny.",
    }
    # In a step of no microphone: the tool turn, one token a word the stand-in tokenizer makes of it.
    assert read == [(0, len(encode(turn)))]


def test_a_mock_backend_result_is_told_into_the_open_session(sage_listening, monkeypatch):
    """The server does the task, by a mock of an OpenAI-compatible backend, and tells the result into the call
    that asked it: the client hears the function call and the result going in, and the model reads the tool turn."""
    from trio_engine.models.minicpm_o.backend import Backend

    client, server = sage_listening
    encoded = []
    encode = server.served.duplex.tokenizer.encode
    monkeypatch.setattr(server.served.duplex.tokenizer, "encode", lambda text: encoded.append(text) or encode(text))

    def post(url, body, headers, timeout):
        assert json.loads(body["messages"][0]["content"])["type"] == "delegate"
        return {"choices": [{"message": {"content": "It is sunny."}}]}

    monkeypatch.setattr(server.served.duplex, "harness", Backend("http://backend.test/v1", post=post))
    voice = (np.random.default_rng(1).standard_normal(50 * line.SLICE) * 3000).astype(np.int16).reshape(50, -1)
    voice = np.concatenate([voice, np.zeros((20, line.SLICE), np.int16)])
    events = []
    with client.websocket_connect("/v1/realtime") as ws:
        assert ws.receive_json()["type"] == "session.created"
        ws.send_json({"type": "session.update", "session": {}})
        assert ws.receive_json()["type"] == "session.updated"

        def hear():
            while (event := ws.receive_json())["type"] != "response.done":
                events.append(event)

        hearing = threading.Thread(target=hear)
        hearing.start()
        for pcm in voice:
            ws.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm.tobytes()).decode()})
            time.sleep(line.SLICE / line.HEARD)
        until = time.monotonic() + 60
        while time.monotonic() < until and not any(e["type"] == "conversation.item.created" for e in events):
            time.sleep(0.1)
        ws.send_json({"type": "input_audio_buffer.commit"})
        hearing.join()
    assert not [e for e in events if e["type"] == "error"]
    asked = [e["item"] for e in events if e["type"] == "response.output_item.done"]
    went_in = [e["item"]["call_id"] for e in events if e["type"] == "conversation.item.created"]
    assert asked and all(item["type"] == "function_call" and item["name"] == "delegate" for item in asked)
    assert went_in and set(went_in) <= {item["call_id"] for item in asked}
    said = " ".join(e["delta"] for e in events if e["type"] == "response.output_audio_transcript.delta")
    assert f"t{DELEGATE}" not in said.split()
    turn = next(text for text in encoded if text.startswith("<|im_start|>tool\n"))
    assert json.loads(turn.removeprefix("<|im_start|>tool\n").removesuffix("<|im_end|>"))["content"] == "It is sunny."


def test_a_result_the_call_tells_is_read_at_once(venus, monkeypatch):
    """The call tells the model a task's result, which the model reads as soon as it may: here at once, before
    any of the microphone, `<backend>`, the result, `</backend>`.  A result with nothing to say, or more than
    the ear reads, is refused out loud and the call goes on."""
    client, server = venus
    senses = server.served.duplex.hear
    read, step = [], senses.step

    def stepped(steps):
        read.extend((r.fresh, len(r.beside[0][2][1]) // senses.hidden // 4) for r in steps if r.beside)
        return step(steps)

    monkeypatch.setattr(senses, "step", stepped)
    slice_ = {"type": "input_audio_buffer.append", "audio": base64.b64encode(bytes(2 * line.SLICE)).decode()}
    too_long = " ".join(["word"] * (server.served.duplex.most - 1))
    with client.websocket_connect("/v1/realtime") as ws:
        assert ws.receive_json()["type"] == "session.created"
        ws.send_json({"type": "session.update", "session": {}})
        assert ws.receive_json()["type"] == "session.updated"
        for n, output in enumerate(("<delegate></delegate>  ", too_long)):
            item = {"type": "function_call_output", "output": output}
            ws.send_json({"type": "conversation.item.create", "event_id": f"told_{n}", "item": item})
            while (event := ws.receive_json())["type"] != "error":
                pass
            # Said of the event it refuses: a client that tells two results knows which was too long.
            assert event["error"]["code"] == "invalid_event" and event["error"]["event_id"] == f"told_{n}"
        result = {"type": "function_call_output", "call_id": "call_1", "output": "It is sunny."}
        ws.send_json({"type": "conversation.item.create", "item": result})
        for _ in range(30):
            ws.send_json(slice_)
            time.sleep(line.SLICE / line.HEARD)
        ws.send_json({"type": "input_audio_buffer.commit"})
        while ws.receive_json()["type"] != "response.done":
            pass
    # In a step of no microphone: `<backend>`, a token a word of the result, `</backend>`, in float32.
    assert read == [(0, 2 + 3)]


def test_the_last_seconds_of_a_call_are_answered_when_it_ends():
    """A second the speech decoder was given nothing of is answered by the `<unit>` that begins the next, and one
    it was given something of when its sound comes.  At the end of a call neither may come: the last second has
    no `<unit>` after it, and a stretch of speech the call never closed no sound.  Each is answered when the
    call ends (`Answers.end`), once, in order."""
    t = Tokens(unit=1, unit_end=2, image=3, image_end=4, listen=5, speak=6, tts_bos=7, chunk_eos=8,
               chunk_tts_eos=9, turn_eos=10)  # fmt: skip
    answers = line.Answers(t)
    assert answers.text([5, 2, 1]) == [0]  # listened; answered by the `<unit>` of the next
    assert answers.text([5, 2]) == []  # listened, and no second follows
    assert answers.end() == [1]
    answers = line.Answers(t)
    assert answers.text([5, 2, 1]) == [0] and answers.end() == []  # the second after it never began
    answers = line.Answers(t)
    assert answers.text([6, 42, 8, 2, 1, 6, 43, 8, 2]) == []  # two seconds spoken, the sound of neither come
    assert answers.audio() == [0]
    assert answers.end() == [1]


def test_a_stretch_of_speech_is_over_when_the_last_of_its_sound_is_out():
    """What says a stretch of the model's speech is over (`response.output_audio.done`): the unit that closes it
    has been read, and the speech decoder's step for every unit given something, and for that one, has been
    handed over as sound.  A unit of nothing but a task closes it early, and the end of the turn after it is
    then no step."""
    t = Tokens(unit=1, unit_end=2, image=3, image_end=4, listen=5, speak=6, tts_bos=7, chunk_eos=8,
               chunk_tts_eos=9, turn_eos=10, delegate=11, delegate_end=12)  # fmt: skip
    duplex = object.__new__(line.Duplex)
    duplex.omni = types.SimpleNamespace(tokens=t)
    read = duplex.turns()
    assert read("text", [5, 2, 1]) is False  # listened, and had said nothing
    assert read("text", [6, 42, 8, 2, 1, 6, 43, 10, 8, 2, 1]) is False  # two units spoken, the turn ends with them
    assert read("audio", b"") is False
    assert read("audio", b"") is True
    assert read("text", [5, 2, 1]) is False
    # A turn that ends with a unit of its own: the speech decoder's last step is that unit's.
    assert read("text", [6, 44, 8, 2, 1]) is False
    assert read("audio", b"") is False
    assert read("text", [10, 5, 2, 1]) is False
    assert read("audio", b"") is True
    # A unit that is nothing but a task: the decoder says what is left, and the turn's end has nothing to close.
    assert read("text", [6, 45, 8, 2, 1, 6, 11, 46, 12, 8, 2, 1, 10, 5, 2, 1]) is False
    assert read("audio", b"") is False
    assert read("audio", b"") is True
    assert read("text", [5, 2, 1]) is False


def test_a_server_given_the_vendors_harness_does_the_tasks_and_tells_the_call_their_results(
    venus_listening, monkeypatch, tmp_path
):
    """`trio serve --delegate`: the vendor's harness does each task the model hands off, by its own executor
    (here one that answers at once), and the call is told each result as a client would tell it, under the
    task's call id.  The client hears the task asked and the result go in, and answers nothing itself."""
    pytest.importorskip("harness")
    from harness.agents.contracts import AgentResult
    from harness.backends import codex_settings
    from harness.bridge.runtime import VenusOmniAgentHarness
    from harness.config import ModelCallConfig
    from harness.core.models import BackendResponse
    from harness.llm.planner import PlannerClient
    from harness.settings import load_setup

    from trio_engine.models.minicpm_o.harness import Harness

    class Executor:  # the vendor's General executor, in place of Codex
        async def run(self, request, emit):
            return AgentResult("completed", "It is sunny.")

        async def aclose(self):
            pass

    class Polish:  # the vendor's direct backend, which makes a result something to say: here as it is
        async def oralize(self, request, source):
            return BackendResponse(text=source.text, provider="test", model="test", latency_ms=0,
                                   work_id=request.work_id)  # fmt: skip

        async def aclose(self):
            pass

    config = json.loads((Path(harness_root()) / "config.json").read_text()) | {"workspace": str(tmp_path)}
    (tmp_path / "config.json").write_text(json.dumps(config))
    setup = load_setup(str(tmp_path / "config.json"))
    # The vendor's routing as its config.json has it: every task to its General executor, with no model asked.
    planner = PlannerClient(codex_settings(setup, ModelCallConfig()), backend=object(), router_backend=object(),
                            routing_mode=setup.routing.mode)  # fmt: skip
    agent = VenusOmniAgentHarness(Polish(), planner=planner, general_agent=Executor(), general_config=setup.general,
                                  feedback_config=setup.feedback, config=setup.harness)  # fmt: skip
    client, server = venus_listening
    monkeypatch.setattr(server.served.duplex, "harness", Harness(agent=agent))
    # Five seconds of a caller speaking and two of quiet, then nothing more until a result goes in (a minute at
    # most): the harness gives nothing back while the caller speaks (its own rule), nor is the model told
    # anything while it talks or has seconds still to answer (the vendor's server's), so when one goes in is the
    # tiny model's to say, and the server's, however slow the machine.
    voice = (np.random.default_rng(1).standard_normal(50 * line.SLICE) * 3000).astype(np.int16).reshape(50, -1)
    voice = np.concatenate([voice, np.zeros((20, line.SLICE), np.int16)])
    events = []
    with client.websocket_connect("/v1/realtime") as ws:
        assert ws.receive_json()["type"] == "session.created"
        ws.send_json({"type": "session.update", "session": {}})
        assert ws.receive_json()["type"] == "session.updated"

        def hear():
            while (event := ws.receive_json())["type"] != "response.done":
                events.append(event)

        hearing = threading.Thread(target=hear)
        hearing.start()
        for pcm in voice:
            ws.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm.tobytes()).decode()})
            time.sleep(line.SLICE / line.HEARD)
        until = time.monotonic() + 60
        while time.monotonic() < until and not any(e["type"] == "conversation.item.created" for e in events):
            time.sleep(0.1)
        ws.send_json({"type": "input_audio_buffer.commit"})
        hearing.join()
    assert not [e for e in events if e["type"] == "error"]
    asked = [e["item"]["call_id"] for e in events if e["type"] == "response.output_item.done"]
    went_in = [e["item"]["call_id"] for e in events if e["type"] == "conversation.item.created"]
    assert asked and went_in and set(went_in) <= set(asked)


def harness_root() -> str:
    import harness

    return str(Path(harness.__file__).parent)


def question(text: str, n: int = 0) -> dict:
    item = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}
    return {"type": "conversation.item.create", "event_id": f"asked_{n}", "item": item}


def test_a_server_that_keeps_nothing_of_its_calls_is_asked_nothing_and_the_call_goes_on(venus):
    client, server = venus
    with client.websocket_connect("/v1/realtime") as ws:
        assert ws.receive_json()["type"] == "session.created"
        ws.send_json({"type": "session.update", "session": {}})
        assert ws.receive_json()["type"] == "session.updated"
        ws.send_json(question("what did you see"))
        while (event := ws.receive_json())["type"] != "error":
            pass
        assert event["error"]["code"] == "invalid_event" and "--remember" in event["error"]["message"]
        ws.send_json({"type": "input_audio_buffer.commit"})
        while ws.receive_json()["type"] != "response.done":
            pass


def test_a_question_is_answered_on_a_branch_that_hears_the_call_and_is_let_go_of_when_given_up(
    remembering, monkeypatch
):
    """Three seconds of a call, and a question in words: what the question recalls of the call is a branch of
    it, a session of its own told the question, whose ear begins as the call's is and which hears what the call
    hears from then on; meanwhile what the call says is held back, and the branch's goes to the client.  A
    second question while one is answered is refused.  The caller gives the answer up (`response.cancel`): the
    branch is let go of, and what it was to read with it."""
    client, server = remembering
    duplex, senses = server.served.duplex, server.served.duplex.hear
    recalled, forked, heard, fork = [], [], [], senses.fork
    recall, step = duplex.omni.recall, senses.step
    monkeypatch.setattr(duplex.omni, "recall", lambda call, ids: recalled.append(recall(call, ids)) or recalled[-1])
    monkeypatch.setattr(senses, "fork", lambda branch, call: forked.append((branch, call)) or fork(branch, call))

    def stepped(steps):
        heard.extend((r.session, bool(r.beside)) for r in steps)
        return step(steps)

    monkeypatch.setattr(senses, "step", stepped)
    slice_ = {"type": "input_audio_buffer.append", "audio": base64.b64encode(bytes(2 * line.SLICE)).decode()}
    with client.websocket_connect("/v1/realtime") as ws:
        assert ws.receive_json()["type"] == "session.created"
        ws.send_json({"type": "session.update", "session": {}})
        call = int(ws.receive_json()["session"]["id"])
        for _ in range(30):
            ws.send_json(slice_)
            time.sleep(line.SLICE / line.HEARD)
        ws.send_json(question("what was on the table"))
        ws.send_json(question("and before that", 1))
        events = []
        while (event := ws.receive_json())["type"] != "conversation.item.created":
            events.append(event)
        refused = [e for e in events if e["type"] == "error"]
        assert [e["error"]["code"] for e in refused] == ["conversation_already_has_active_response"]
        assert refused[0]["error"]["event_id"] == "asked_1"
        assert event["item"]["content"][0]["text"] == "what was on the table"
        ((branch, of),) = forked
        assert of == call and server.echoes == {call: branch}
        units = [p.unit for p in recalled[0]]
        assert len(recalled) == 1 and units and units == list(range(len(units))), "a short call is recalled whole"
        for _ in range(20):
            ws.send_json(slice_)
            time.sleep(line.SLICE / line.HEARD)
        while ws.receive_json()["type"] != "response.output_audio.delta":
            pass
        ws.send_json({"type": "response.cancel"})
        while ws.receive_json()["type"] != "response.cancelled":
            pass
        assert server.echoes == {}
        ws.send_json({"type": "input_audio_buffer.commit"})
        while ws.receive_json()["type"] != "response.done":
            pass
    # The branch read the question beside its first step, and then heard seconds of the call's microphone.
    mine = [beside for session, beside in heard if session == branch]
    assert mine[0] and not any(mine[1:]) and len(mine) >= 2
    assert set(duplex.omni.voices) == {line.VOICE} and not duplex.omni.branches
