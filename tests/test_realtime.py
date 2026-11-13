"""Calls over /v1/realtime, on a server as `cesium serve` makes one: a tiny random PersonaPlex, and in place of
Mimi's two ends, which need its weights, a codec that does no math (a frame of microphone is eight codes, eight
codes are a frame of silence).  What is under test is the server: who is let in, what a call is told."""

import base64
import gc
import time
from contextlib import contextmanager

import pytest
import torch
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

pytest.importorskip("moshi")

from test_moshi import CARD, checkpoint, tiny_lm, voice
from test_server import session_log

from cesium.front import REFUSALS
from cesium.models import moshi as pp
from cesium.pipeline import Pipeline
from cesium.server import ENDS, Server, create_app
from cesium.stepper import Binding, Manifest, Stepper

MB = 1 << 20
FRAME = bytes(2 * pp.FRAME)  # 80 ms of silence, PCM16
PERIOD = pp.FRAME / pp.SAMPLE_RATE


class Heard(Stepper):
    """In place of Mimi's encoder: a frame of microphone is a page of eight codes, whatever was said."""

    def __init__(self, model: str, slots: int = 64):
        self.manifest = Manifest(
            name="mimi_enc", stride=1, max_num_batched_tokens=1 << 20, max_batch_size=slots, emit=pp.CODEBOOKS * 4
        )

    def bind(self, b: Binding) -> None:
        self.cls = b.emit_class
        self.pages = b.arena.pages(b.emit_class, (pp.CODEBOOKS,), torch.int32)
        self.ppc = self.pages.shape[1]

    def step(self, steps):
        outs = []
        for r in steps:
            if r.fresh:
                page = r.emit[0]
                self.pages[page // self.ppc, page % self.ppc] = 1
                outs.append([(("pages", self.cls, [page]), 1)])
            else:
                outs.append([])
        return outs


class Said(Stepper):
    """In place of Mimi's decoder: a frame of codes is a frame of silence."""

    def __init__(self, model: str, slots: int = 64):
        self.manifest = Manifest(name="mimi_dec", stride=1, max_num_batched_tokens=1 << 20, max_batch_size=slots)

    def bind(self, b: Binding) -> None:
        pass

    def step(self, steps):
        return [[(("bytes", FRAME), 1)] if r.fresh else [] for r in steps]


@contextmanager
def server_of(path: str, **limits):
    """A server of the checkpoint at `path` that holds two calls, and a client of it, while the codec that does no
    math stands in for Mimi's (`calls`).  `limits`: how long a call of its may be silent or may last, as
    `cesium serve` is told them."""
    server = Server(
        path, device="cpu", memory=64 * MB, dtype=torch.float32, pipeline="personaplex", sessions=2, **limits
    )
    server.duplex.piece = lambda token: f" t{token}"  # a word for every token: the checkpoint has no tokenizer
    collecting = gc.isenabled()
    server.start()
    try:
        with TestClient(create_app(server)) as client:
            yield client, server
    finally:
        server.close()
        # A server that starts turns the collector off for the whole process, and keeps from it all there is:
        # after the first of them to start, it is on again and has it all.
        if collecting:
            gc.unfreeze()
            gc.enable()


@pytest.fixture(scope="module")
def calls(tmp_path_factory):
    """A server that holds two calls, and a client of it."""
    path = tmp_path_factory.mktemp("personaplex")
    with pytest.MonkeyPatch.context() as patch:
        # The prompt's fixed frames are real Mimi codes; the tiny model's codebooks are smaller.
        patch.setattr(pp, "SINE", tuple(c % CARD for c in pp.SINE))
        patch.setattr(pp, "SILENCE", tuple(c % CARD for c in pp.SILENCE))
        patch.setattr(pp, "MimiEncoder", Heard)
        patch.setattr(pp, "MimiDecoder", Said)
        checkpoint(tiny_lm(), path)
        voice(path)
        with server_of(str(path)) as served:
            yield served


def call(ws, session: dict | None = None) -> dict:
    """Pick up: the line says what it is, the caller who is called, and the server answers."""
    assert ws.receive_json()["type"] == "session.created"
    ws.send_json({"type": "session.update", "session": session or {}})
    return ws.receive_json()


def talk(ws, frames: int = 3) -> list[dict]:
    """Give `frames` of microphone as a caller would, a frame time apart; what the model said by the last."""
    audio = base64.b64encode(FRAME).decode()
    for _ in range(frames):
        ws.send_json({"type": "input_audio_buffer.append", "audio": audio})
        time.sleep(PERIOD)
    heard = []
    while sum(e["type"] == "response.output_audio.delta" for e in heard) < frames - 1:
        heard.append(ws.receive_json())
    return heard


def until(ws, kind: str) -> tuple[dict, list[dict]]:
    """The next event of `kind` the call is sent, and the ones before it."""
    before = []
    while (event := ws.receive_json())["type"] != kind:
        before.append(event)
    return event, before


def hung_up_on(ws) -> int:
    """The code the server closes the call's socket with, whatever it still says first."""
    with pytest.raises(WebSocketDisconnect) as closed:
        while True:
            ws.receive_json()
    return closed.value.code


def emptied(server: Server, within: float = 60.0) -> bool:
    """Whether the server lets go of every call once they have hung up.  It is waited for as long as it takes:
    `within` is there so that a server that never does fails, and says nothing of how soon one does."""
    until = time.monotonic() + within
    while time.monotonic() < until and (server.held or len(server.engine)):
        time.sleep(0.01)
    return not server.held and len(server.engine) == 0 and not server.mics


def test_a_call_is_answered_frame_for_frame(calls):
    client, server = calls
    with client.websocket_connect("/v1/realtime") as ws:
        opened = call(ws)
        assert opened["type"] == "session.updated" and opened["session"]["voice"] == "TEST"
        heard = talk(ws, 4)
        frames = [e for e in heard if e["type"] == "response.output_audio.delta"]
        assert frames and all(base64.b64decode(e["delta"]) == FRAME for e in frames)
        # Hanging up as the protocol has it: the model is heard out, and the call is over.
        ws.send_json({"type": "input_audio_buffer.commit"})
        while ws.receive_json()["type"] != "response.done":
            pass
    assert emptied(server)


def test_a_call_is_named_by_its_pipeline(calls):
    """What a call is given, who is told who it is, what is heard and what is read: the server has the names
    from the pipeline, and knows none of its own.  The same steppers under other names are the same call."""
    client, server = calls

    def rested() -> None:  # no call, and no beat still running on the names of the last one
        assert emptied(server)
        while server.beating is not None:
            time.sleep(0.01)

    p = Pipeline()
    codes = p.add("mimi_enc", p.input("line", 64), outputs=("codes",), name="ear", buffer=64)
    words, said = p.add("moshi", codes, outputs=("words", "codes"), name="mind")
    p.output(words, p.add("mimi_dec", said, outputs=("sound",), name="mouth", buffer=64))
    rested()
    was, server.duplex_pipeline = server.duplex_pipeline, p
    try:
        with client.websocket_connect("/v1/realtime") as ws:
            assert call(ws)["type"] == "session.updated"
            heard = [e["type"] for e in talk(ws, 4)]
            assert "response.output_audio.delta" in heard and "response.output_audio_transcript.delta" in heard
            ws.send_json({"type": "input_audio_buffer.commit"})
            while ws.receive_json()["type"] != "response.done":
                pass
        rested()
    finally:
        server.duplex_pipeline = was


def test_a_line_says_what_it_can_do_and_what_it_will_not(calls):
    """Nothing a call asks is met with silence.  The line says what the model can do before it is asked, and
    what is asked beyond that is refused out loud, with a code, while the call goes on: a client that heard
    nothing back would take it that its instructions had changed, or its response had been cancelled."""
    client, server = calls
    frame = {"type": "input_audio_buffer.append", "audio": base64.b64encode(FRAME).decode()}
    with client.websocket_connect("/v1/realtime") as ws:
        created = ws.receive_json()
        assert created == {
            "type": "session.created",
            "session": {
                "object": "realtime.session",
                "model": server.model,
                "voices": ["TEST"],
                "capabilities": server.duplex.capabilities,
            },
        }
        can = {name for name, it_can in created["session"]["capabilities"].items() if it_can}
        assert can == {"audio_output", "supports_overlapping_speech"}  # it speaks, and may be spoken over
        ws.send_json(frame)  # audio to no call is no call's, and no error either
        ws.send_json({"type": "session.update", "session": {"instructions": ""}})
        assert ws.receive_json()["type"] == "session.updated"
        asked = [
            {"type": "session.update", "session": {"instructions": "You are a pirate."}},
            {"type": "response.cancel"},
            {"type": "conversation.item.create", "item": {"type": "message", "role": "user"}},
        ]
        for ask in asked:
            ws.send_json(ask)
            told = ws.receive_json()
            assert told["type"] == "error" and told["error"]["code"] == "not_supported"
            assert (told["error"]["type"], told["error"]["retryable"]) == ("invalid_request_error", False)
        assert "conversation.item.create" in told["error"]["message"]  # what is not known is named
        # What cannot be read is said to be that, and is no reason to drop the line.
        for unreadable in ("not json", "[]", '{"no": "type"}', '{"type": "input_audio_buffer.append", "audio": 7}'):
            ws.send_text(unreadable)
            assert ws.receive_json()["error"]["code"] == "invalid_event"
        assert all(e["type"] != "error" for e in talk(ws))  # and the call is a call still
        # Hung up, the line may make another call, which is a call of its own: its frames are answered.
        ws.send_json({"type": "input_audio_buffer.commit"})
        until(ws, "response.done")
        ws.send_json({"type": "session.update", "session": {}})
        assert until(ws, "session.updated")[0]["session"]["voice"] == "TEST"
        assert all(e["type"] != "error" for e in talk(ws))
    assert emptied(server)


def test_a_call_leaves_a_line_that_says_how_it_ended(calls):
    client, server = calls
    with session_log() as lines:
        with client.websocket_connect("/v1/realtime", headers={"X-Request-Id": "dial-1"}) as ws:
            call(ws)
            talk(ws, 4)
            ws.send_json({"type": "input_audio_buffer.commit"})  # hung up as the protocol has it
            while ws.receive_json()["type"] != "response.done":
                pass
        with client.websocket_connect("/v1/realtime") as ws:
            call(ws)
            talk(ws, 4)  # and by going away
        written = time.monotonic() + 60
        while len(lines) < 2 and time.monotonic() < written:  # the line of a call that went is written after it
            time.sleep(0.01)
        assert emptied(server)
    heard_out, gone = lines
    assert (heard_out["request"], heard_out["pipeline"], heard_out["ended"]) == ("dial-1", "personaplex", "finished")
    assert gone["ended"] == "aborted" and len(gone["request"]) == 32
    # A call's frames have a clock from its first, so what its listener got after its time is counted.
    for line in lines:
        assert line["positions"] >= 6 and 0 <= line["late"] <= line["positions"] and line["seconds"] > 0.2


def test_a_call_more_than_the_server_holds_is_refused_alone(calls):
    client, server = calls
    with client.websocket_connect("/v1/realtime") as a, client.websocket_connect("/v1/realtime") as b:
        assert call(a)["type"] == call(b)["type"] == "session.updated"
        with client.websocket_connect("/v1/realtime") as c:
            assert call(c) == {
                "type": "error",
                "error": {
                    "message": REFUSALS["sessions"],
                    "type": "server_error",
                    "code": "sessions",
                    "retryable": True,
                },
            }
            with pytest.raises(WebSocketDisconnect) as closed:
                c.receive_json()
            assert closed.value.code == 1013  # try again later: here, or at another server
        # The calls that are open did not hear of it.
        assert len(server.engine) == 2
        for ws in (a, b):
            assert all(e["type"] != "error" for e in talk(ws))
    assert emptied(server)
    # And with a call gone there is room for one.
    with client.websocket_connect("/v1/realtime") as c:
        assert call(c)["type"] == "session.updated"
    assert emptied(server)


def test_a_server_that_is_leaving_tells_its_calls(calls):
    """What `front.Leaving` has a server say as it goes: how long a call has, in the way a call is told anything
    of its place on the server, and when that is up, that it is over and why, on a socket closed as one going
    away is."""
    client, server = calls
    with client.websocket_connect("/v1/realtime") as ws:
        session = call(ws)["session"]["id"]
        client.portal.call(server.closing, 5.0)
        assert ws.receive_json() == {"type": "session.updated", "session": {"id": session, "closing_ms": 5000}}
        assert all(e["type"] != "error" for e in talk(ws))  # the call goes on meanwhile
        client.portal.call(server.closing, 0.0)
        heard = ws.receive_json()
        while heard["type"] != "error":
            heard = ws.receive_json()
        assert heard["error"] == {
            "message": REFUSALS["closing"],
            "type": "server_error",
            "code": "closing",
            "retryable": True,
        }
        with pytest.raises(WebSocketDisconnect) as closed:
            while True:
                ws.receive_json()
        assert closed.value.code == 1001
    assert emptied(server)


@pytest.fixture
def impatient(calls):
    """A server of its own beside the module's, of the same checkpoint, for a test that says how long a call may
    be silent or may last: `impatient(idle_timeout=...)` is that server and a client of it, while it is open."""
    _, server = calls
    return lambda **limits: server_of(server.model, **limits)


def test_a_line_is_picked_up_when_its_prompt_is_read(calls, monkeypatch):
    """A caller is told the line is up (`session.updated`) once the model has read the call's prompt, and not
    before: what it says from then is answered from the first frame.  A server that does not find the time
    within what a line may ring refuses the call after all, as it refuses at the door."""
    import cesium.server as serving

    client, server = calls
    with client.websocket_connect("/v1/realtime") as ws:
        assert server.engine.prompted([int(call(ws)["session"]["id"])]) == [True]
    assert emptied(server)
    monkeypatch.setattr(serving, "RING_S", 0.2)
    monkeypatch.setattr(
        server.engine, "prompted", lambda sessions: [False] * len(sessions)
    )  # an engine with no time for prompts
    with session_log() as lines:
        with client.websocket_connect("/v1/realtime") as ws:
            assert ws.receive_json()["type"] == "session.created"
            ws.send_json({"type": "session.update", "session": {}})
            told = ws.receive_json()
            assert (told["type"], told["error"]["code"], told["error"]["retryable"]) == ("error", "late", True)
            assert hung_up_on(ws) == 1013
        assert emptied(server)
    assert [line["ended"] for line in lines] == ["late"]


def test_a_call_that_sends_nothing_is_hung_up_on(impatient):
    """A call holds a slot while it is open, and a line that has gone quiet holds it for nobody: after
    --idle-timeout without audio it is told so and hung up on, and the slot is another's."""
    told = {"message": ENDS["idle"], "type": "invalid_request_error", "code": "idle", "retryable": False}
    frame = {"type": "input_audio_buffer.append", "audio": base64.b64encode(FRAME).decode()}
    with impatient(idle_timeout=0.4) as (client, server), session_log() as lines:
        with client.websocket_connect("/v1/realtime") as ws:
            call(ws)
            for _ in range(3):  # a third of a second of talk, and then nothing
                ws.send_json(frame)
                time.sleep(PERIOD)
            quiet = time.monotonic()  # before its last frame is sent: the call is heard from once more after this
            ws.send_json(frame)
            error, _ = until(ws, "error")
            # Not before its time.  How long after is the machine's to say, and a test on a busy one is not
            # where that is measured.
            assert error["error"] == told and time.monotonic() - quiet >= 0.4
            assert hung_up_on(ws) == 1008
        assert emptied(server)
        # A line that never picks up at all is as quiet.
        with client.websocket_connect("/v1/realtime") as ws:
            assert until(ws, "error")[0]["error"] == told and hung_up_on(ws) == 1008
    assert [line["ended"] for line in lines] == ["idle"]


def test_a_call_lasts_as_long_as_a_call_may(impatient):
    """With --max-session-seconds a call that reaches it is told, and then hung up on as it would hang up
    itself: its microphone closes, the model is heard out, and the socket closes as one that is done."""
    with impatient(max_session_seconds=0.5) as (client, server), session_log() as lines:
        with client.websocket_connect("/v1/realtime") as ws:
            call(ws)
            for _ in range(10):  # talking on past the half second
                ws.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(FRAME).decode()})
                time.sleep(PERIOD)
            error, before = until(ws, "error")
            assert error["error"] == {
                "message": ENDS["session_expired"],
                "type": "invalid_request_error",
                "code": "session_expired",
                "retryable": False,
            }
            _, after = until(ws, "response.done")
            # It was a call, and the model is heard out: what it said came before it was told or after,
            # whichever the machine had time for.
            assert any(e["type"] == "response.output_audio.delta" for e in before + after)
            assert hung_up_on(ws) == 1000
        assert emptied(server)
    assert [line["ended"] for line in lines] == ["finished"]
