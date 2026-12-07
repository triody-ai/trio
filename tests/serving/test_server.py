"""The OpenAI-compatible server on a tiny random model with a word-level tokenizer."""

import json
import random
import time
from contextlib import contextmanager

import pytest
import torch
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from support.llama import make
from support.serving import make_tokenizer, session_log
from trio_engine import api, pipeline
from trio_engine.api import create_app
from trio_engine.engine import Engine
from trio_engine.events import Output
from trio_engine.front import REFUSALS
from trio_engine.models.llama import Llama
from trio_engine.recipe import START
from trio_engine.server import Server, Session

MB = 1 << 20


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    """The tiny random model and its tokenizer, as a checkpoint."""
    path = tmp_path_factory.mktemp("model")
    make("llama", path)
    make_tokenizer(path)
    return path


@contextmanager
def running(server):
    """`server`, started, and closed afterwards."""
    server.start()
    try:
        yield server
    finally:
        server.close()


@pytest.fixture(scope="module")
def server(path):
    with running(Server(str(path), device="cpu", memory=32 * MB, dtype=torch.float32)) as server:
        yield server


@pytest.fixture(scope="module")
def served(server):
    with TestClient(create_app(server)) as client:
        yield client


class Made:
    """In place of `Session`, for a route that only reads one out: what it was opened with, and one element."""

    opened: list = []

    def __init__(self, server, *asked):
        Made.opened.append(asked)
        self.left = [Output("output", 1, "out", 0, 1, ("bytes", b"\1\0\2\0"))]

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.left:
            raise StopAsyncIteration
        return self.left.pop()


def test_speech_and_pictures_are_asked_of_what_the_server_is_made_of(server, served, monkeypatch):
    """The speech and image routes name no model.  What a text and a voice open, and what a prompt and a seed
    open, is the row's to say (`Served.speak`, `Served.picture`); a server whose row made neither says so; a
    prompt the row cannot read is refused in the row's words; and n pictures are n sessions, a seed each."""
    for route, body in (("/v1/audio/speech", {"input": "hi"}), ("/v1/images/generations", {"prompt": "207"})):
        r = served.post(route, json=body)
        assert r.status_code == 400 and "server has no" in r.json()["error"]["message"]

    said, drawn = [], []

    def speak(text, voice, sampling):
        said.append((text, voice, sampling))
        return "speech", {"lm": ("tokens", [1])}, {"lm": sampling}, {}

    def picture(prompt, seed):
        if prompt != "207":
            raise ValueError("prompt must be an ImageNet class index")
        drawn.append(seed)
        return "pictures", {"dit": ("tokens", [207])}

    monkeypatch.setattr(api, "Session", Made)
    monkeypatch.setattr(Made, "opened", [])
    monkeypatch.setattr(server.served, "speak", speak)
    monkeypatch.setattr(server.served, "picture", picture)
    monkeypatch.setattr(server.served, "sample_rate", 16000)

    r = served.post("/v1/audio/speech", json={"input": "hi", "temperature": 0.2, "response_format": "pcm"})
    assert r.status_code == 200 and r.content == b"\1\0\2\0"
    assert said == [("hi", None, {"temperature": 0.2})] and Made.opened[-1][0] == "speech"
    r = served.post("/v1/audio/speech", json={"input": "hi", "voice": "leo"})
    assert r.content[:4] == b"RIFF" and int.from_bytes(r.content[24:28], "little") == 16000  # a WAV at the row's rate
    assert said[-1] == ("hi", "leo", {})
    assert served.post("/v1/audio/speech", json={"input": "hi", "response_format": "mp3"}).status_code == 400
    for body in ({}, {"input": 5}, {"input": "hi", "temperature": "warm"}):
        assert served.post("/v1/audio/speech", json=body).status_code == 400, body

    r = served.post("/v1/images/generations", json={"prompt": "207", "n": 2, "seed": 5})
    assert r.status_code == 200 and len(r.json()["data"]) == 2 and drawn == [5, 6]
    assert [asked[0] for asked in Made.opened[-2:]] == ["pictures", "pictures"]
    r = served.post("/v1/images/generations", json={"prompt": "a cat"})
    assert r.status_code == 400 and r.json()["error"]["message"] == "prompt must be an ImageNet class index"
    for body in ({"prompt": "207", "n": "many"}, {"prompt": "207", "seed": "x"}):
        assert served.post("/v1/images/generations", json=body).status_code == 400, body
    for route in ("/v1/audio/speech", "/v1/images/generations"):
        r = served.post(route, content=b"{not json", headers={"Content-Type": "application/json"})
        assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request_error", route


def test_what_a_row_makes_says_how_speech_and_a_picture_are_opened(server):
    """Orpheus is asked for speech with a prompt that names a voice, its own sampling under what the request
    names, and a clock on what is heard; a class-conditional DiT for a picture with a class's index, and a seed
    after it if there is one."""
    from trio_engine import assembly
    from trio_engine.models.snac import END_OF_PROMPT, END_OF_TEXT, ORPHEUS_SAMPLING, START

    lm, tok = server.served.lm, server.served.tok
    made = assembly.Served(lm=lm, tok=tok, speech_pipeline=pipeline.orpheus(lm=lm.manifest.name), sample_rate=24000)
    pipeline_, prompts, sampling, clocks = assembly._orpheus_request(made, "t5 t17", None, {"temperature": 0.1})
    name = lm.manifest.name
    assert pipeline_ is made.speech_pipeline
    assert prompts[name][1] == [START, *tok.encode("tara: t5 t17", special=True), END_OF_TEXT, END_OF_PROMPT]
    assert sampling[name] == {**ORPHEUS_SAMPLING, "temperature": 0.1}
    assert list(clocks) == ["snac.audio"] and clocks["snac.audio"].rate == 24000
    assert assembly._orpheus_request(made, "t5", "leo")[1][name][1][1:-2] == tok.encode("leo: t5", special=True)

    made = assembly.Served(image_pipeline=pipeline.diffusion("dit", decoder="vae"))
    assert assembly._dit_request(made, "207") == (made.image_pipeline, {"dit": ("tokens", [207])})
    assert assembly._dit_request(made, 207, 9)[1] == {"dit": ("tokens", [207, 9])}
    for unread in ("a cat", None):
        with pytest.raises(ValueError, match="ImageNet class index"):
            assembly._dit_request(made, unread)


def words(ids):
    return " ".join(f"t{i}" for i in ids)


def engine_says(path, prompt, n, **sampling):
    """What the engine gives for the request, written out by hand: the model alone on an engine of its own, the
    prompt's tokens to its node, greedy unless `sampling` says otherwise, `n` tokens and no end of text."""
    engine = Engine(START, "cpu", memory=32 * MB)
    engine.add(Llama(str(path), dtype=torch.float32))
    events = []
    engine.open(
        pipeline.llm("lm"),
        {"lm": ("tokens", prompt)},
        {"lm": {"max_new": n, "eos": [], "temperature": 0.0, **sampling}},
        on_event=events.append,
    )
    while engine.step():
        pass
    assert events[-1][0] == "finished", events[-1]
    return [e[5][1][0] for e in events if e[0] == "output"]


def test_completions(served, path):
    client = served
    prompt = [5, 17, 42, 9, 77, 3, 100]
    r = client.post(
        "/v1/completions", json={"prompt": words(prompt), "max_tokens": 6, "temperature": 0, "ignore_eos": True}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["choices"][0]["text"].split() == words(engine_says(path, prompt, 6)).split()
    assert body["choices"][0]["finish_reason"] == "length"


def test_streaming_matches_non_streaming(served):
    client = served
    prompt = words([5, 17, 42, 9, 77, 3, 100])
    whole = client.post(
        "/v1/completions", json={"prompt": prompt, "max_tokens": 5, "temperature": 0, "ignore_eos": True}
    )
    pieces = []
    with client.stream(
        "POST",
        "/v1/completions",
        json={"prompt": prompt, "max_tokens": 5, "temperature": 0, "ignore_eos": True, "stream": True},
    ) as r:
        for line in r.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                pieces.append(json.loads(line[6:])["choices"][0])
    assert "".join(p["text"] for p in pieces).split() == whole.json()["choices"][0]["text"].split()
    assert pieces[-1]["finish_reason"] == "length"


def test_stop_string_cuts_the_output(served):
    client = served
    ask = {"prompt": words([5, 17, 42, 9, 77, 3, 100]), "max_tokens": 6, "temperature": 0, "ignore_eos": True}
    expected = client.post("/v1/completions", json=ask).json()["choices"][0]["text"].split()  # the answer, uncut
    stop = expected[3]
    r = client.post("/v1/completions", json={**ask, "stop": stop})
    assert r.json()["choices"][0]["text"].split() == expected[:3]
    assert r.json()["choices"][0]["finish_reason"] == "stop"


def test_chat_completions(served, path):
    client = served
    r = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "t5 t17 t42"}],
            "max_tokens": 4,
            "temperature": 0,
            "ignore_eos": True,
        },
    )
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["usage"] == {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}
    # The template says each message's words, one after another: these three tokens are the prompt.
    assert body["choices"][0]["message"]["content"].split() == words(engine_says(path, [5, 17, 42], 4)).split()


def test_health_and_models(served):
    client = served
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/v1/models").json()["data"][0]["pipelines"] == ["text"]


def test_a_request_that_names_a_seed_draws_what_the_engine_draws_of_that_seed(served, path):
    """Sampled, an answer is its session's own; with a seed it is the seed's, whichever session the server gave it:
    the engine's, asked the same of a session of its own, and the same again when the request is."""
    client = served
    prompt = [5, 17, 42, 9, 77, 3, 100]
    ask = {"prompt": words(prompt), "max_tokens": 8, "temperature": 1, "ignore_eos": True}
    said = [client.post("/v1/completions", json={**ask, "seed": 11}).json()["choices"][0]["text"] for _ in range(2)]
    assert said[0] == said[1] == words(engine_says(path, prompt, 8, temperature=1.0, seed=11))
    assert client.post("/v1/completions", json={**ask, "seed": 12}).json()["choices"][0]["text"] != said[0]
    for seed in (-1, 1.5, "11", True, 1 << 63):
        r = client.post("/v1/completions", json={**ask, "seed": seed})
        assert r.status_code == 400 and "seed" in r.json()["error"]["message"], seed


def test_a_body_that_cannot_be_read_is_the_clients_mistake(served):
    """A body that is not a JSON object, or lacks what its route is asked with, is a 400 in OpenAI's shape: it
    was a 500, which a client retries."""
    for route in ("/v1/chat/completions", "/v1/completions"):
        for sent in (b"{not json", b"[1, 2]"):
            r = served.post(route, content=sent, headers={"Content-Type": "application/json"})
            assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request_error", (route, sent)
    r = served.post("/v1/completions", json={"max_tokens": 3})
    assert r.status_code == 400 and "prompt" in r.json()["error"]["message"]


def test_a_call_to_a_server_with_no_call_model_is_hung_up_on_and_told_why(served):
    with served.websocket_connect("/v1/realtime") as ws:
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_text()
    assert (closed.value.code, closed.value.reason) == (1008, "server has no full-duplex model")


def test_too_long_is_rejected(served):
    client = served
    r = client.post("/v1/completions", json={"prompt": words([5] * 200), "max_tokens": 100})
    assert r.status_code == 400 and "context" in r.json()["error"]["message"]


def test_an_answer_with_no_length_fits_the_context(served):
    """No max_tokens: what the context has room for, not a refusal for a length nobody asked for."""
    client = served
    r = client.post("/v1/completions", json={"prompt": words([5] * 200), "temperature": 0, "ignore_eos": True})
    assert r.status_code == 200 and len(r.json()["choices"][0]["text"].split()) == 56  # the tiny model's context is 256


def test_a_text_server_takes_no_clips(served):
    client = served
    part = {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": [part]}]})
    assert r.status_code == 400 and "no clips or images" in r.json()["error"]["message"]


def test_a_session_the_door_refuses_is_a_503_and_was_never_begun(path):
    """The door's refusal is the request's answer, whole or streamed: a 503 that says why, before a byte of an
    answer.  It is not the client's doing (a 400 is), and nothing of the session is left in the server."""
    ask = {"max_tokens": 4, "temperature": 0}
    asked = [
        ("/v1/completions", {"prompt": "t5 t17"}),
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "t5 t17"}]}),
    ]
    # A server told to hold no sessions: full, whoever comes.
    with running(Server(str(path), device="cpu", memory=32 * MB, dtype=torch.float32, sessions=0)) as full:
        with TestClient(create_app(full)) as client:
            for route, body in asked:
                for stream in (False, True):
                    r = client.post(route, json={**ask, **body, "stream": stream})
                    assert r.status_code == 503
                    assert r.json() == {
                        "error": {"message": REFUSALS["sessions"], "type": "server_error", "code": "sessions"}
                    }
            # What is wrong with a request is still said first: that one would be refused anywhere.
            r = client.post("/v1/completions", json={"prompt": words([5] * 200), "max_tokens": 100})
            assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request_error"
            assert len(full.engine) == 0


def test_a_session_leaves_a_line_under_its_requests_name(served):
    """What a client saw and what the server wrote down are put together by the request's name: the client's
    own (X-Request-Id), or one the server gave it, on the answer and in the line each of its sessions leaves."""
    client = served
    ask = {"prompt": words([5, 17, 42, 9, 77, 3, 100]), "max_tokens": 6, "temperature": 0, "ignore_eos": True}
    with session_log() as lines:
        named = client.post("/v1/completions", json=ask, headers={"X-Request-Id": "call-7"})
        fourth = named.json()["choices"][0]["text"].split()[3]  # a word of the answer, to cut the next one at
        unnamed = client.post("/v1/completions", json={**ask, "stop": fourth})
        assert (
            client.post("/v1/completions", json={**ask, "prompt": words([5] * 200), "max_tokens": 100}).status_code
            == 400
        )
    assert named.headers["x-request-id"] == "call-7"
    given = unnamed.headers["x-request-id"]
    assert len(given) == 32 and given != "call-7"
    # A line a session: none for the request that opened none.  Six tokens read, and no clock to be late by.
    whole, cut = lines
    assert whole == {
        "session": whole["session"],
        "request": "call-7",
        "pipeline": "llm",
        "seconds": whole["seconds"],
        "positions": 6,
        "late": 0,
        "slipped": 0,
        "ended": "finished",
    }
    assert whole["seconds"] >= 0 and isinstance(whole["session"], int)
    # An answer a stop string cut is finished too, at the string: the session was ended for it, not lost.
    assert (cut["request"], cut["ended"]) == (given, "finished") and cut["positions"] < 6
    # Every server's own answers carry the name as well.
    assert client.get("/health", headers={"X-Request-Id": "probe"}).headers["x-request-id"] == "probe"


def test_a_session_nobody_reads_is_let_go_of(server):
    """A session is opened before its answer is begun, so there is a moment when it is open and unread.  A
    client that goes away in that moment leaves nothing running: dropped, the session is stopped."""
    import asyncio

    prompt, sampling = {"lm": ("tokens", [5, 17, 42])}, {"lm": {"max_new": 64, "eos": []}}

    async def main():
        opened = server.engine.counts()["opened"]
        with session_log() as lines:
            session = Session(server, pipeline.llm("lm"), prompt, sampling)
            assert server.engine.counts()["opened"] == opened + 1  # by being made, with nobody to read it yet
            del session
            assert len(server.engine) == 0
            assert [(line["ended"], line["positions"]) for line in lines] == [("aborted", 0)]
            # Read to its end, it is let go of by its last event, and letting go of it again is nothing.
            session = Session(server, pipeline.llm("lm"), prompt, {"lm": {"max_new": 2, "eos": []}})
            events = [e async for e in session]
            assert events[-1] == ("finished", session.id)
            session.close()
        assert [(line["ended"], line["positions"]) for line in lines] == [("aborted", 0), ("finished", 2)]

    asyncio.run(main())


def test_a_session_left_unread_past_its_lag_is_let_go_of(server):
    """A session with no end of its own (a call) would be held, event after event, for as long as its other
    side goes on: one may hold only so many unread.  Past that it is stopped, and what its reader finds, if
    it comes back, is what was there and that the session was closed."""
    import asyncio

    async def main():
        with session_log() as lines:
            session = Session(
                server, pipeline.llm("lm"), {"lm": ("tokens", [5, 17, 42])}, {"lm": {"max_new": 64, "eos": []}}, lag=4
            )
            while len(server.engine):
                await asyncio.sleep(0.01)
            events = [e async for e in session]
        assert [e[0] for e in events] == ["output"] * 4 + ["closed"] and events[-1][2] == "slow"
        assert [line["ended"] for line in lines] == ["slow"]

    asyncio.run(asyncio.wait_for(main(), 10))


def test_a_call_to_a_model_of_a_second_a_step_is_put_in_step_with_every_other():
    """A model that takes ten frames a step (MiniCPM-o's second) batches the calls whose steps end on the same
    beat: a call's first beat puts the frames of silence before its first that end its steps where every
    call's do, on the beats one short of a multiple of ten.  A model of a frame a step puts none."""
    from trio_engine.calls import Mic

    frame, came = 3200, time.monotonic() - 1.0
    for first, silence in ((13, 3), (20, 0), (29, 9)):
        mic = Mic(frame, step=10)
        mic.push(b"\1" * frame, at=came)
        pcm, moved = mic.take(beat=first)
        assert pcm == bytes(silence * frame) + b"\1" * frame and moved == silence * frame
        assert (first + 10 - silence - 1) % 10 == 9  # its first step ends on the beat every call's does
        mic.push(b"\2" * frame, at=came)
        assert mic.take(beat=first + 1) == (b"\2" * frame, 0)  # and from then on, a frame a beat
    # A model of a frame a step (Moshi, Hibiki, PersonaPlex) is in step at whatever beat its call picks up.
    for first in random.Random(3).sample(range(1000), 20):
        one = Mic(frame)
        one.push(b"\3" * frame, at=came)
        assert one.take(beat=first) == (b"\3" * frame, 0)


def test_a_call_is_cut_to_the_servers_beat():
    """A call's microphone as the beat takes it.  20 ms at a time: the first frame is made up with silence, after
    which every beat finds a frame.  A whole frame at a time: there is nothing to trim, and the call's frame
    waits for the beat."""
    from trio_engine.calls import Mic

    frame, chunk = 3840, 960
    mic = Mic(frame)
    assert mic.take() == (None, 0)  # nothing has come: the beat goes without the call
    mic.push(b"\1" * chunk)
    mic.push(b"\2" * chunk)  # only just come: it could as well have come after the beat, and is left for the next
    pcm, moved = mic.take()
    assert moved == frame - chunk and pcm == bytes(moved) + b"\1" * chunk and bytes(mic.pcm) == b"\2" * chunk
    assert mic.margin == chunk
    for _ in range(3):
        for _ in range(4):
            mic.push(b"\3" * chunk)
        pcm, moved = mic.take()
        assert len(pcm) == frame and moved == 0 and len(mic.pcm) == chunk  # in step, a message in hand
    assert mic.take() == (None, 0)  # a beat with next to nothing new: missed, not made up
    whole = Mic(frame)
    whole.push(b"\4" * frame, at=time.monotonic() - 1.0)  # a whole frame, come well before the beat
    assert whole.take() == (b"\4" * frame, 0) and not whole.pcm
    late = Mic(frame)
    late.push(b"\5" * frame)
    late.take()
    assert [len(f) for f in (late.push(b"\6" * (2 * frame)), late.rest())[1]] == [frame, frame] and not late.pcm
    # Three and a half frames sent, the first made up with half a frame of silence: three frames heard, not four.
    sent = Mic(frame)
    sent.push(b"\7" * frame)
    sent.take()
    sent.push(b"\7" * (5 * frame // 2))
    assert sent.heard + len(sent.rest()) == 3 and not sent.pcm


def test_a_call_heard_as_it_comes_is_its_whole_frames():
    """Without the beat (`Server.ingress` "arrival", an ablation): each frame goes as soon as it is whole, none
    made up with silence, and what is short of a frame waits for the rest of it."""
    from trio_engine.calls import Mic

    frame = 3840
    mic = Mic(frame)
    mic.push(b"\1" * (frame // 2))
    assert mic.arrived() == [] and len(mic.pcm) == frame // 2
    mic.push(b"\2" * (2 * frame))
    assert mic.arrived() == [b"\1" * (frame // 2) + b"\2" * (frame // 2), b"\2" * frame]
    assert len(mic.pcm) == frame // 2 and mic.heard == 2 and mic.silence == 0


def test_a_call_keeps_step_through_packets_that_do_not():
    """What the beat does when the network is late.  Short by a message: the frame is made up with silence, the
    call does not miss the beat, and what was late is its margin from then on.  A burst after a missed beat: the
    frame the beat went without is kept, a frame in hand.  Held and never needed for a window: let go then, down
    to the margin and no further.  Every move is counted, for the client to be told."""
    from trio_engine.calls import Mic

    frame, chunk = 3840, 960
    mic = Mic(frame)
    mic.push(b"\1" * chunk, at=time.monotonic() - 1.0)
    assert mic.take()[1] == frame - chunk and mic.margin == 0  # in step, nothing in hand
    for _ in range(3):
        mic.push(b"\2" * chunk)  # the fourth message of the frame is late
    pcm, moved = mic.take()
    assert pcm == b"\2" * (3 * chunk) + bytes(chunk) and moved == chunk and mic.margin == chunk
    for _ in range(5):
        mic.push(b"\3" * chunk)  # it comes, and the next frame's four
    assert mic.take() == (b"\3" * frame, 0) and len(mic.pcm) == chunk  # the late message is in hand from here
    assert mic.silence == frame  # the first frame's silence, and the late message's
    assert mic.take() == (None, 0)  # a beat with only that in hand: the call is not there
    mic.push(b"\4" * (2 * frame))  # then two frames at once
    pcm, moved = mic.take()
    assert moved == 0 and len(mic.pcm) == frame + chunk  # the frame the beat went without is kept, in hand
    steady = Mic(frame)
    steady.push(bytes(chunk), at=time.monotonic() - 1.0)
    steady.take()
    steady.push(bytes(chunk // 2))  # 10 ms more than it needs, in hand at every beat
    moves, window = [], round(Mic.WINDOW_S / steady.period)  # five seconds of its beats
    for _ in range(window):
        steady.push(bytes(frame))
        moves.append(steady.take()[1])
    assert moves[:-1] == [0] * (window - 1) and moves[-1] == -(chunk // 2) and not steady.pcm


def test_a_beat_the_server_is_late_to_is_no_miss_of_the_calls():
    """A call whose frames come just after the beat, a whole frame a message.  The server is late to one beat
    by more than that, and when it looks the call's next frame has come.  That frame is the next beat's: the
    call gives this beat the frame that was its own, nothing is let go, and the next beat, on time, finds its
    frame.  Read by when the server looked, the call had a frame too many, was let go of one, and went without
    at the next beat: a gap in what it hears, for the server's lateness."""
    from trio_engine.calls import Mic

    frame = 3840
    mic = Mic(frame)

    def beat(k: int) -> float:
        return 10.0 + k * mic.period

    mic.push(b"\0" * frame, at=beat(0) - 0.05)
    assert mic.take(beat(0)) == (b"\0" * frame, 0)
    for k in (1, 2):
        mic.push(bytes([k]) * frame, at=beat(k - 1) + 0.002)  # 2 ms after the beat before
        assert mic.take(beat(k)) == (bytes([k]) * frame, 0)  # in step
    mic.push(b"\3" * frame, at=beat(2) + 0.002)
    mic.push(b"\4" * frame, at=beat(3) + 0.002)  # come before the server, late to beat 3, looks
    assert mic.take(beat(3)) == (b"\3" * frame, 0)  # beat 3's frame; the one after it is kept for beat 4
    assert mic.take(beat(4)) == (b"\4" * frame, 0) and not mic.pcm  # the next beat, on time, finds its frame
    assert (mic.misses, mic.silence, mic.margin) == (0, 0, 0)


def test_a_late_frame_is_kept_and_costs_the_call_one_beat_once():
    """A whole frame a message, and one of them comes after its beat, the next in time again: one late message.
    The beat goes without the call, and the late frame is kept, not let go: the model hears all the call said,
    and the frame is the call's in hand from then on.  The call is told to start its frames later.  Whether it
    does, and the beat its turning leaves without a frame takes the one in hand, or does not, and its next frame
    is as late, no beat goes without it again."""
    from trio_engine.calls import Mic

    frame = 3840
    mic = Mic(frame)
    mic.push(b"\1" * frame, at=time.monotonic() - 1.0)
    assert mic.take() == (b"\1" * frame, 0)  # in step
    assert mic.take() == (None, 0) and mic.misses == 1  # its frame is late: the beat goes without it
    mic.push(b"\2" * frame)  # and comes just after
    mic.push(b"\3" * frame)  # the next is in time: one late message
    assert mic.take() == (b"\2" * frame, 0) and mic.margin == frame  # heard, not let go; the next in hand
    assert mic.advice() > mic.period / 2  # start your frames most of a beat later
    assert mic.take() == (b"\3" * frame, 0)  # turning, or late again: the frame in hand, and no beat lost
    mic.push(b"\4" * frame)
    assert mic.take() == (b"\4" * frame, 0) and mic.misses == 1 and mic.silence == 0


def test_calls_out_of_step_are_given_on_one_beat():
    """Three callers who picked up 23 ms apart and send 20 ms at a time.  Once all three have begun, a beat gives
    the engine a frame from every one of them together, one append for all, at one reading of the clock: what
    the scheduler dates them by."""
    import asyncio
    import time
    from types import SimpleNamespace

    from trio_engine import pipeline
    from trio_engine.calls import Mic
    from trio_engine.models.moshi import FRAME

    frame = 2 * FRAME
    appends, said = [], []
    engine = SimpleNamespace(
        append_all=lambda given, at, quiet: appends.append((at, [s for s, _, _ in given])) or [],
    )
    server = SimpleNamespace(
        mics={},
        echoes={},
        held={},
        epoch=time.monotonic(),
        served=SimpleNamespace(
            sample_rate=24000,
            heard_rate=0,
            frame=FRAME,
            duplex=SimpleNamespace(paced=True),
            duplex_pipeline=pipeline.personaplex(),
        ),
        engine=engine,
        beating=None,
    )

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
    # Each is told where its audio starts when its clock does, and again whenever a late packet moves it.
    assert {s for s, _ in said} == {1, 2, 3} and all(-240 <= ms <= 80 for _, ms in said)


def test_a_call_that_listens_is_brought_to_the_beat():
    """Three callers who send a whole frame at a time, on paths of 5, 25 and 45 ms that jitter by 2, picking up
    at moments of their own.  Left alone each frame waits out its phase for the beat.  Told how early it is and
    starting its frames that much later, each comes just before the beat, whatever its path; and the telling
    stops once there is nothing to say."""
    import asyncio
    import random
    import time
    from types import SimpleNamespace

    from trio_engine import pipeline
    from trio_engine.calls import Mic
    from trio_engine.models.moshi import FRAME

    frame, period = 2 * FRAME, 0.08
    came, taken, told = {}, [], []
    start = time.monotonic()  # each caller's own clock: what the server makes its beat is not the callers' to see
    engine = SimpleNamespace(
        append_all=lambda given, at, quiet: taken.append((time.monotonic(), [s for s, _, _ in given])) or []
    )
    server = SimpleNamespace(
        mics={},
        echoes={},
        held={},
        epoch=time.monotonic(),
        served=SimpleNamespace(
            sample_rate=24000,
            heard_rate=0,
            frame=FRAME,
            duplex=SimpleNamespace(paced=True),
            duplex_pipeline=pipeline.personaplex(),
        ),
        engine=engine,
        beating=None,
    )

    async def caller(session: int, phase: float, path: float) -> None:
        jitter, later = random.Random(session), [0.0]

        async def say(event) -> None:
            if "frame_early_ms" in event["session"]:
                told.append(session)
                await asyncio.sleep(path)  # the word takes the path back
                later[0] += event["session"]["frame_early_ms"] / 1e3

        mic = server.mics[session] = Mic(frame, say)
        for k in range(60):
            await asyncio.sleep(
                max(
                    0.0,
                    start + phase + later[0] + k * period + path + jitter.uniform(-0.002, 0.002) - time.monotonic(),
                )
            )
            mic.push(bytes(frame))
            came.setdefault(session, []).append(time.monotonic())

    async def run() -> None:
        callers = [
            asyncio.ensure_future(caller(s, phase, path))
            for s, phase, path in ((1, 0.015, 0.005), (2, 0.040, 0.025), (3, 0.065, 0.045))
        ]
        await asyncio.sleep(0.03)
        beat = asyncio.ensure_future(Server.beat(server))
        await asyncio.gather(*callers)
        server.mics.clear()
        await beat

    asyncio.run(run())

    def waits(session: int, beats: slice) -> list[float]:
        """How long each of the call's frames was in before the beat that took it."""
        times = [t for t, sessions in taken if session in sessions][beats]
        return sorted(t - max(c for c in came[session] if c <= t) for t in times)

    before = {s: waits(s, slice(1, 7)) for s in (1, 2, 3)}
    after = {s: waits(s, slice(-15, None)) for s in (1, 2, 3)}
    assert max(w[len(w) // 2] for w in before.values()) > 0.03  # some call waited most of a frame time
    assert all(w[len(w) // 2] < 0.02 and w[-1] < 0.03 for w in after.values()), after  # none does once told
    assert all(
        len([t for t, sessions in taken if s in sessions]) >= 56 for s in (1, 2, 3)
    )  # and no beat was missed for it
    assert 1 <= len(told) <= 9  # told, and then left alone


def test_a_call_is_read_against_the_clocks_the_scheduler_gave_it():
    """When a call's frames are given is what the scheduler dates it by, and it says so: where the call's clocks
    start, at its first beat, and where they start now when a beat went without it.  The server reads the call
    against what it was told: the time each beat's frames were given at is one reading of the clock, and the
    call as the server holds it has the clocks, and the count of the beats it missed."""
    import asyncio
    import time
    from types import SimpleNamespace

    from trio_engine import pipeline
    from trio_engine.calls import Mic
    from trio_engine.models.moshi import FRAME

    frame, period = 2 * FRAME, FRAME / 24000
    given, told = [], []

    def append_all(frames, at, quiet):
        """The scheduler's part, as it would say it: dated at the first beat, moved a period at the sixth.  The
        beat says nothing comes before its next one."""
        assert 0 < quiet - at <= period
        given.append(at)
        return {1: [(7, (at + period, 0))], 6: [(7, (given[0] + 2 * period, 1))]}.get(len(given), [])

    call = SimpleNamespace(dated=lambda start, slipped: told.append((start, slipped)), paced=[], clocks={})
    server = SimpleNamespace(
        mics={},
        echoes={},
        held={7: call},
        epoch=time.monotonic(),
        served=SimpleNamespace(
            sample_rate=24000,
            heard_rate=0,
            frame=FRAME,
            duplex=SimpleNamespace(paced=True),
            duplex_pipeline=pipeline.personaplex(),
        ),
        engine=SimpleNamespace(append_all=append_all),
        beating=None,
    )

    async def said(event) -> None:
        pass

    async def run() -> None:
        mic = server.mics[7] = Mic(frame, said)
        beat = asyncio.ensure_future(Server.beat(server))
        for k in range(12):
            if k != 5:  # a frame that never comes: the beat after it goes without the call
                mic.push(bytes(frame))
            await asyncio.sleep(period)
        server.mics.clear()
        await beat

    asyncio.run(run())
    assert len(given) == 11 and given == sorted(given)  # eleven beats had a frame, each given at its own time
    assert told == [(given[0] + period, 0), (given[0] + 2 * period, 1)]


def test_the_beat_is_the_first_calls():
    """The calls' beat is set by the first of them, as the scheduler's is: half a frame time after its audio
    came, wherever the server's start put the beat before.  While a call the beat dated is still on, the
    beat keeps its phase, and a call that picks up then is given on it."""
    import asyncio
    import time
    from types import SimpleNamespace

    from trio_engine import pipeline
    from trio_engine.calls import Mic
    from trio_engine.engine import Clock
    from trio_engine.models.moshi import FRAME

    frame, period = 2 * FRAME, FRAME / 24000

    def server(held: dict) -> SimpleNamespace:
        given = []
        return SimpleNamespace(
            mics={},
            echoes={},
            held=held,
            epoch=time.monotonic() - 0.037,  # a beat the server's start put 37 ms before now, and every period
            served=SimpleNamespace(
                sample_rate=24000,
                heard_rate=0,
                frame=FRAME,
                duplex=SimpleNamespace(paced=True),
                duplex_pipeline=pipeline.personaplex(),
            ),
            engine=SimpleNamespace(append_all=lambda frames, at, quiet: given.append(at) or []),
            beating=None,
            given=given,
        )

    async def call(server) -> float:
        """A caller who sends a whole frame at a time: when its first came."""

        async def said(event) -> None:
            pass

        mic = server.mics[1] = Mic(frame, said)
        came = time.monotonic()
        beat = asyncio.ensure_future(Server.beat(server))
        for k in range(4):
            mic.push(bytes(frame))
            await asyncio.sleep(max(0.0, came + (k + 1) * period - time.monotonic()))
        server.mics.clear()
        await beat
        return came

    alone = server({})
    came = asyncio.run(call(alone))
    assert abs(alone.given[0] - came - period / 2) < 0.006  # its first frame, half a frame time after it came
    assert all(abs((b - a) - period) < 0.006 for a, b in zip(alone.given, alone.given[1:]))

    on = SimpleNamespace(paced=["mic"], clocks={"mic": Clock(time.monotonic(), 1 / period)})
    kept = server({2: on})
    epoch = kept.epoch
    asyncio.run(call(kept))
    assert kept.epoch == epoch
    assert all(min(x := (t - epoch) % period, period - x) < 0.006 for t in kept.given)  # on the beat there was


def test_a_beat_missed_is_made_good():
    """A call in step whose frame comes 10 ms after a beat, once.  The beat goes without it; it is told at once
    to start its frames later by what brings the next one before a beat with that much more to spare, and
    nothing of its audio is let go: it is to have a frame in hand from here."""
    import time

    from trio_engine.calls import Mic

    frame = 3840
    mic = Mic(frame)
    mic.push(bytes(frame), at=time.monotonic() - 1.0)
    assert mic.take()[0] is not None and mic.advice() == 0.0
    assert mic.take() == (None, 0) and mic.misses == 1  # the beat, and no frame
    time.sleep(0.01)
    mic.push(bytes(frame))  # 10 ms late
    assert 0.014 < mic.guard < 0.03  # its path allowed for from here: the 10 ms, and the 5 there was
    told = mic.advice()
    assert 0.04 < told < 0.08 - 0.010 - 0.014 + 0.002 and mic.advice() == 0.0  # said once
    assert mic.take() == (bytes(frame), 0) and not mic.pcm  # the late frame is the next beat's, whole
    assert mic.margin == frame
    assert mic.take() == (None, 0) and mic.misses == 2  # nothing come and nothing in hand: missed
    mic.push(bytes(frame))
    mic.push(bytes(frame))
    assert mic.take()[1] == 0 and len(mic.pcm) == frame  # two in hand and none let go: one is its margin
