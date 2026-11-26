"""The OpenAI-compatible server on a tiny random model with a word-level tokenizer."""

import gc
import json
from contextlib import contextmanager

import pytest
import torch
from starlette.testclient import TestClient

from cesium import pipeline
from cesium.api import create_app
from cesium.engine import Engine
from cesium.front import REFUSALS
from cesium.models.llama import Llama
from cesium.server import Server, Session
from support.llama import make
from support.serving import make_tokenizer, session_log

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
    """`server`, started, and closed afterwards.  A server that starts turns the collector off for the whole
    process, and keeps from it all there is: after the first of them to start, it is on again and has it all."""
    collecting = gc.isenabled()
    server.start()
    try:
        yield server
    finally:
        server.close()
        if collecting:
            gc.unfreeze()
            gc.enable()


@pytest.fixture(scope="module")
def server(path):
    with running(Server(str(path), device="cpu", memory=32 * MB, dtype=torch.float32)) as server:
        yield server


@pytest.fixture(scope="module")
def served(server):
    with TestClient(create_app(server)) as client:
        yield client


def words(ids):
    return " ".join(f"t{i}" for i in ids)


def engine_says(path, prompt, n, **sampling):
    """What the engine gives for the request, written out by hand: the model alone on an engine of its own, the
    prompt's tokens to its node, greedy unless `sampling` says otherwise, `n` tokens and no end of text."""
    engine = Engine("cpu", memory=32 * MB)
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
            while len(server.engine):  # until the engine has it no more
                await asyncio.sleep(0.01)
            events = [e async for e in session]
        assert [e[0] for e in events] == ["output"] * 4 + ["closed"] and events[-1][2] == "slow"
        assert [line["ended"] for line in lines] == ["slow"]

    asyncio.run(asyncio.wait_for(main(), 10))


def test_a_call_is_cut_to_the_servers_beat():
    """A call's microphone as the beat takes it.  20 ms at a time: the first frame is made up with silence, after
    which every beat finds a frame.  A whole frame at a time: there is nothing to trim, and the call's frame
    waits for the beat."""
    from cesium.calls import Mic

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
    whole.push(b"\4" * frame)
    whole.last = (frame, whole.last[1] - 1.0)  # a whole frame, come well before the beat
    assert whole.take() == (b"\4" * frame, 0) and not whole.pcm
    late = Mic(frame)
    late.push(b"\5" * frame)
    late.take()
    assert [len(f) for f in (late.push(b"\6" * (2 * frame)), late.rest())[1]] == [frame, frame] and not late.pcm


def test_a_call_keeps_step_through_packets_that_do_not():
    """What the beat does when the network is late.  Short by a message: the frame is made up with silence, the
    call does not miss the beat, and what was late is its margin from then on.  A burst after a missed beat: the
    frame it has no use for is let go at once.  Held and never needed for a window: let go then, down to the
    margin and no further.  Every move is counted, for the client to be told."""
    from cesium.calls import Mic

    frame, chunk = 3840, 960
    mic = Mic(frame)
    mic.push(b"\1" * chunk)
    mic.last = (chunk, mic.last[1] - 1.0)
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
    assert moved == -frame and len(mic.pcm) == chunk  # the frame it has no use for is let go; the margin stays
    steady = Mic(frame)
    steady.push(bytes(chunk))
    steady.last = (chunk, steady.last[1] - 1.0)
    steady.take()
    steady.push(bytes(chunk // 2))  # 10 ms more than it needs, in hand at every beat
    moves = []
    for _ in range(Mic.WINDOW):
        steady.push(bytes(frame))
        moves.append(steady.take()[1])
    assert moves[:-1] == [0] * (Mic.WINDOW - 1) and moves[-1] == -(chunk // 2) and not steady.pcm


def test_a_call_turning_as_it_was_told_has_not_missed_again():
    """A whole frame a message, and one of them comes after its beat, the next in time again: one late message.
    The beat goes without the call, and the call is told to start its frames later, to have more to spare.
    Doing so it gives one beat nothing.  That beat is the server's own asking and not a second miss: the call
    keeps no frame in hand.  A beat missed when nothing was asked is a miss as before, and the second of them
    costs the frame (so does the path grown longer of `test_a_beat_missed_is_made_good`, where turning costs no
    beat and one missed after it is the call's own)."""
    from cesium.calls import Mic

    frame = 3840

    def late_once() -> Mic:
        mic = Mic(frame)
        mic.push(b"\1" * frame)
        mic.last = (frame, mic.last[1] - 1.0)
        assert mic.take() == (b"\1" * frame, 0)  # in step
        assert mic.take() == (None, 0) and mic.misses == 1  # its frame is late: the beat goes without it
        mic.push(b"\2" * frame)  # and comes just after
        mic.push(b"\3" * frame)  # the next is in time: it was one late message, not a longer path
        assert mic.take() == (b"\3" * frame, -frame)  # two in hand: the one whose beat has gone is let go
        assert mic.advice() > mic.period / 2  # start your frames most of a beat later
        return mic

    mic = late_once()
    assert mic.take() == (None, 0)  # the beat its turning costs
    assert mic.misses == 1 and mic.missed is None
    mic.push(b"\4" * frame)
    assert mic.take() == (b"\4" * frame, 0) and mic.margin == 0 and not mic.pcm  # in step, nothing in hand
    assert mic.take() == (None, 0) and mic.misses == 2  # late again, and nobody asked: that is a miss
    mic.push(b"\5" * frame)
    assert mic.margin == frame

    deaf = late_once()
    deaf.turning = 0.0  # long after it was told, and it never turned
    assert deaf.take() == (None, 0) and deaf.misses == 2


def test_calls_out_of_step_are_given_on_one_beat():
    """Three callers who picked up 23 ms apart and send 20 ms at a time.  Each is dated on its first beat, and
    from then on a beat gives the engine a frame from every one of them together, one append for all."""
    import asyncio
    import time
    from types import SimpleNamespace

    from cesium import pipeline
    from cesium.calls import Mic
    from cesium.models.moshi import FRAME

    frame = 2 * FRAME
    appends, clocks, said = [], [], []
    engine = SimpleNamespace(
        append_all=lambda given: appends.append((time.monotonic(), [s for s, _, _ in given])),
        clock=lambda session, stream, clock: clocks.append((session, stream)),
    )
    server = SimpleNamespace(
        mics={},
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
    assert sorted(clocks) == sorted((s, stream) for s in (1, 2, 3) for stream in ("mic", "mimi_dec.pcm"))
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

    from cesium import pipeline
    from cesium.calls import Mic
    from cesium.models.moshi import FRAME

    frame, period = 2 * FRAME, 0.08
    came, taken, told = {}, [], []
    engine = SimpleNamespace(
        append_all=lambda given: taken.append((time.monotonic(), [s for s, _, _ in given])), clock=lambda *a: None
    )
    server = SimpleNamespace(
        mics={},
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
                    server.epoch
                    + phase
                    + later[0]
                    + k * period
                    + path
                    + jitter.uniform(-0.002, 0.002)
                    - time.monotonic(),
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


def test_a_call_that_misses_a_beat_takes_its_clock_with_it():
    """A call's clock says frame f is given at its start and f beats, and answered a beat later.  A beat that goes
    without the call (its frame came late) breaks that for the rest of the call: every frame after is given a
    beat later than the clock says, so each would be due before it could be answered.  The scheduler would take
    the call to be late for good and stop holding a batch for it, and what the wire was late by would be counted
    the engine's.  The clock moves with the call instead, by the beats that went without it."""
    import asyncio
    import time
    from types import SimpleNamespace

    from cesium import pipeline
    from cesium.calls import Mic
    from cesium.models.moshi import FRAME

    frame, period = 2 * FRAME, FRAME / 24000
    dated, given = [], []
    engine = SimpleNamespace(
        append_all=lambda frames: given.append(time.monotonic()),
        clock=lambda session, stream, clock: dated.append((stream, clock)),
    )
    call = SimpleNamespace(clocks={}, slipped=0)  # the call as the server holds it: what reads it is told too
    server = SimpleNamespace(
        mics={},
        held={7: call},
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
    clocks = [clock for stream, clock in dated if stream == "mimi_dec.pcm"]
    assert [stream for stream, _ in dated] == ["mic", "mimi_dec.pcm"] * 2  # dated once, and moved once
    assert abs(clocks[1].start - clocks[0].start - period) < 1e-9 and (clocks[1].rate, clocks[1].lead) == (
        clocks[0].rate,
        clocks[0].lead,
    )
    assert call.clocks["mimi_dec.pcm"] == clocks[1] and call.slipped == 1
    # By the clock it has now, every frame it gave since is answered a beat after it was given: frame f, given
    # at the f-th time anything was, is due within a beat's jitter of a frame time later.
    assert len(given) == 11
    assert all(abs(clocks[1].start + f * period - (at + period)) < 0.03 for f, at in enumerate(given) if f >= 5)


def test_a_beat_missed_is_made_good():
    """A call in step whose frame comes 10 ms after a beat, once.  The beat goes without it; it is told at once
    to start its frames later by what brings the next one before a beat with that much more to spare, and
    nothing of its audio is let go.  A call that misses again is not listening: it is kept a frame in hand."""
    import time

    from cesium.calls import Mic

    frame = 3840
    mic = Mic(frame)
    mic.push(bytes(frame))
    mic.last = (frame, mic.last[1] - 1.0)
    assert mic.take()[0] is not None and mic.advice() == 0.0
    assert mic.take() == (None, 0) and mic.misses == 1  # the beat, and no frame
    time.sleep(0.01)
    mic.push(bytes(frame))  # 10 ms late
    assert 0.014 < mic.guard < 0.03  # its path allowed for from here: the 10 ms, and the 5 there was
    told = mic.advice()
    assert 0.04 < told < 0.08 - 0.010 - 0.014 + 0.002 and mic.advice() == 0.0  # said once
    assert mic.take() == (bytes(frame), 0) and not mic.pcm  # the late frame is the next beat's, whole
    assert mic.take() == (None, 0) and mic.misses == 2
    mic.push(bytes(frame))
    assert mic.margin == frame
    mic.push(bytes(frame))
    assert mic.take()[1] == 0 and len(mic.pcm) == frame  # two in hand and none let go: one is its margin


def test_nothing_is_collected_while_a_session_is_open(served):
    """The collector stops every thread, so a server does not run it under a session: it is off once the server
    has started, and cycles are swept when the last session has gone."""
    import gc

    client = served
    assert not gc.isenabled()
    seen = []
    gc.callbacks.append(lambda phase, info: seen.append(phase))
    try:
        r = client.post(
            "/v1/completions", json={"prompt": "t5 t17 t42", "max_tokens": 4, "temperature": 0, "ignore_eos": True}
        )
        assert r.status_code == 200 and "start" in seen  # swept, after the session
    finally:
        gc.callbacks.pop()
