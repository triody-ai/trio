"""The engine loop on CPU with steppers that do no math."""

import gc
import threading
import time
import weakref
from dataclasses import replace

import pytest
import torch

from trio_engine import pipeline
from trio_engine.engine import Clock, Engine, Refused
from trio_engine.recipe import START
from trio_engine.stepper import Binding, Manifest, Stepper

MB = 1 << 20


class Counter(Stepper):
    """Autoregressive: the next token is the last token plus one."""

    manifest = Manifest(
        name="count",
        autoregressive=True,
        max_num_batched_tokens=8,
        max_batch_size=4,
        kv_page_bytes=1024,
        tokens_per_page=4,
        state_bytes_per_token=256,
    )

    def bind(self, binding: Binding) -> None:
        self.kv = binding.arena.pages(binding.kv_class, (4, 256), torch.uint8)

    def step(self, steps):
        outs = []
        for r in steps:
            assert r.kind == "autoregressive"
            ppc = self.kv.shape[1]
            for p in r.pages:
                self.kv[p // ppc, p % ppc].fill_(1)
            outs.append(r.tokens[-1] + 1 if r.sample else None)
        return outs


class Tenfold(Stepper):
    """A window: emits each consumed token times ten, two positions at a time."""

    manifest = Manifest(name="tenfold", stride=2, max_num_batched_tokens=64, max_batch_size=4)

    def bind(self, binding: Binding) -> None:
        pass

    def step(self, steps):
        outs = []
        for r in steps:
            assert r.kind == "window"
            toks = [t for pos, n, (tag, v) in r.elements for t in v if pos >= r.from_pos]
            outs.append([(("tokens", [10 * t for t in toks]), r.to_pos - r.from_pos)])
        return outs


def drive(engine):
    while engine.step():
        pass


def test_llm_pipeline_round_trip():
    engine = Engine(START, "cpu", memory=8 * MB)
    engine.add(Counter())
    events = []
    session = engine.open(
        pipeline.llm("count"),
        {"count": ("tokens", [1, 2, 3])},
        {"count": {"max_new": 3, "eos": []}},
        on_event=events.append,
    )
    drive(engine)
    tokens = [e[5][1][0] for e in events if e[0] == "output"]
    assert tokens == [4, 5, 6]
    assert events[-1] == ("finished", session)
    assert len(engine) == 0


def test_a_session_is_opened_or_refused_at_the_door():
    engine = Engine(replace(START, sessions=2), "cpu", memory=8 * MB)
    engine.add(Counter())
    events = []

    def knock():
        return engine.open(
            pipeline.llm("count"),
            {"count": ("tokens", [1, 2])},
            {"count": {"max_new": 2, "eos": []}},
            on_event=events.append,
        )

    engine.core.start()  # the journal: what the scheduler was told
    held = [knock(), knock()]
    assert engine.room() == 0
    with pytest.raises(Refused) as refused:
        knock()
    assert refused.value.args == ("sessions",)
    # A session that cannot run is its own to mend, and is told so whether there is room or not.
    with pytest.raises(ValueError, match="needs a prompt"):
        engine.open(pipeline.llm("count"), {})
    # Refused, a session left nothing behind: not in the engine, not in the journal a replay runs again.
    assert len(engine) == 2 and [name for _, name, *_ in engine.core.inputs] == ["open", "open"]
    drive(engine)
    assert [e for e in events if e[0] != "output"] == [("finished", s) for s in held]
    assert engine.room() == 2

    engine.shut()
    with pytest.raises(Refused) as refused:
        knock()
    assert refused.value.args == ("closing",) and engine.room() == 0
    counted = engine.counts()
    assert (counted["opened"], counted["refused"]["sessions"], counted["refused"]["closing"]) == (2, 1, 1)
    assert counted["closed"] == {"finished": 2} and counted["streams"]["count.text"]["positions"] == 4
    assert list(counted["devices"]) == ["cpu"]
    engine.recount()
    counted = engine.counts()
    assert counted["opened"] == 0 and counted["closed"] == {} and list(counted["steppers"]) == ["count"]


def test_an_engine_holds_no_more_sessions_than_its_steppers_have_slots_for():
    """A stepper that keeps a session's state in a slot of its own has only so many.  The door holds that many,
    told nothing: one more is refused there, and not failed at the step that would have found no slot.  Told
    fewer, it holds fewer."""

    class Slotted(Counter):
        manifest = replace(Counter.manifest, slots=2)

    def knock(engine):
        return engine.open(pipeline.llm("count"), {"count": ("tokens", [1, 2])}, {"count": {"max_new": 2, "eos": []}})

    engine = Engine(START, "cpu", memory=8 * MB)
    assert engine.room() is None
    engine.add(Slotted())
    assert engine.room() == 2
    knock(engine), knock(engine)
    with pytest.raises(Refused) as refused:
        knock(engine)
    assert refused.value.args == ("sessions",)
    told = Engine(replace(START, sessions=1), "cpu", memory=8 * MB)
    told.add(Slotted())
    assert told.room() == 1


def test_a_broken_engine_opens_nothing():
    """An engine whose loop died, here of a listener that raises, says so to whoever steps it and opens nothing."""
    engine = Engine(START, "cpu", memory=8 * MB)
    engine.add(Counter())
    assert engine.room() is None  # as many as come

    def listener(events):
        raise OSError("the listener is gone")

    engine.on_events = listener
    stop = threading.Event()  # set by the session's first event, which the listener is given before it
    engine.open(
        pipeline.llm("count"),
        {"count": ("tokens", [1, 2])},
        {"count": {"max_new": 2, "eos": []}},
        on_event=lambda e: stop.set(),
    )
    with pytest.raises(OSError, match="the listener is gone"):
        engine.run(stop)
    with pytest.raises(RuntimeError, match="the engine's loop died"):
        engine.step()
    with pytest.raises(Refused) as refused:
        engine.open(pipeline.llm("count"), {"count": ("tokens", [1, 2])})
    assert refused.value.args == ("broken",) and engine.room() == 0


def test_a_given_stream_streams_in_and_is_closed():
    """A stream the client gives and leaves open at open: it appends as the world comes in, the reader keeps
    up, and closing it ends the session."""
    engine = Engine(START, "cpu", memory=8 * MB)
    engine.add(Tenfold())
    events = []
    p = pipeline.Pipeline()
    p.output(p.add("tenfold", p.input("mic", buffer=4), outputs=("audio",)))
    session = engine.open(p, {}, on_event=events.append)
    drive(engine)
    assert events == []
    engine.append(session, "mic", [(("tokens", [1, 2]), 2)])
    drive(engine)
    assert [e[5][1] for e in events if e[0] == "output"] == [[10, 20]]
    engine.append(session, "mic", [(("tokens", [3]), 1)])
    drive(engine)
    assert len(events) == 1, "a stride of two waits for a second position"
    engine.close(session, "mic")
    drive(engine)
    assert [e[5][1] for e in events if e[0] == "output"] == [[10, 20], [30]]
    assert events[-1] == ("finished", session)
    assert len(engine) == 0


def test_speech_pipeline_streams_through_the_codec():
    engine = Engine(START, "cpu", memory=8 * MB)
    engine.add(Counter())
    engine.add(Tenfold())
    events = []
    p = pipeline.speech("count", "tenfold", buffer=4)
    engine.open(
        p,
        {"count": ("tokens", [7])},
        {"count": {"max_new": 5, "eos": []}},
        clocks={"tenfold.audio": Clock(0, 1.0)},
        on_event=events.append,
    )
    drive(engine)
    out = [e for e in events if e[0] == "output"]
    assert [e[2] for e in out] == ["tenfold.audio"] * 3
    assert [e[5][1] for e in out] == [[80, 90], [100, 110], [120]]
    assert events[-1][0] == "finished"


class Heard(Stepper):
    """A window that emits a page for each position it takes: what a node that reads pages reads."""

    manifest = Manifest(name="heard", stride=2, max_num_batched_tokens=64, max_batch_size=4, emit=64)

    def bind(self, binding: Binding) -> None:
        self.emit_class = binding.emit_class

    def step(self, steps):
        return [[(("pages", self.emit_class, list(r.emit)), r.fresh)] if r.fresh else [] for r in steps]


class Speaker(Stepper):
    """Reads pages an element at a time and answers each with what `says` scripts, a step each: a token, and
    with a page for whoever reads its second output, which is then the last of its turn or is not."""

    manifest = Manifest(
        name="speaker", autoregressive=True, kv_page_bytes=1024, tokens_per_page=4, emit=64, per_element=0
    )

    def __init__(self, says):
        self.says = list(says)

    def bind(self, binding: Binding) -> None:
        self.emit_class = binding.emit_class

    def step(self, steps):
        outs = []
        for r in steps:
            if not r.sample:
                outs.append(None)
                continue
            token, last = self.says.pop(0)
            page = [(("pages", self.emit_class, r.emit[:1]), 1)]
            outs.append(token if last is None else (token, page, last))
        return outs


class Voice(Stepper):
    """Reads the speaker's pages an element at a time, from no prompt: a code for each, and then nothing, which
    is its stop.  `rows` is what each of its steps was handed: (tokens, start, last)."""

    manifest = Manifest(name="voice", autoregressive=True, kv_page_bytes=1024, tokens_per_page=4, per_element=0)

    def bind(self, binding: Binding) -> None:
        self.rows = []

    def step(self, steps):
        outs = []
        for r in steps:
            self.rows.append((list(r.tokens), r.start, r.last))
            outs.append(100 + len(self.rows) if -1 in r.tokens else None)
        return outs


def test_a_turn_closes_a_stream_and_the_next_opens_it_again():
    """A call: what the speaker says of a turn closes its second output, and every node behind ends its stretch
    there (the voice goes back to its prompt, the window flushes), the client is told the turn is whole, and
    the session goes on.  The next turn opens the streams again."""
    engine = Engine(START, "cpu", memory=8 * MB)
    voice = Voice()
    # Two turns: two pages for the voice and then one; after each, the stop (0) the speaker waits at.
    for stepper in (Heard(), Speaker([(7, False), (8, True), (0, None), (9, True), (0, None)]), voice, Tenfold()):
        engine.add(stepper)
    p = pipeline.Pipeline()
    heard = p.add("heard", p.input("mic", 8), outputs=("pages",), buffer=8)
    text, hidden = p.add("speaker", heard, outputs=("text", "hidden"), buffer=8)
    p.output(text, p.add("tenfold", p.add("voice", hidden, outputs=("codes",), buffer=8), outputs=("audio",)))
    events = []
    session = engine.open(
        p,
        {"speaker": ("tokens", [5]), "voice": ("tokens", [])},
        {"speaker": {"max_new": 100, "eos": [0]}, "voice": {"max_new": 100, "eos": []}},
        on_event=events.append,
    )
    audio = lambda: [e.data for e in events if e.kind == "output" and e.stream == "tenfold.audio"]  # noqa: E731
    paused = lambda: [e for e in events if e.kind == "paused"]  # noqa: E731

    engine.append(session, "mic", [(("bytes", b"ab"), 2)])
    drive(engine)
    # Nothing it said nothing of is a position: the second element follows the first code, and is the stretch's last.
    assert voice.rows == [([-1], 0, False), ([101], 1, False), ([-1], 2, True), ([103], 3, True)]
    # The voice stops after each code, and the window takes what a writer that stopped has said: a code is heard
    # when it is said, not when a second has come to fill the stride.
    assert audio() == [[1010], [1030]]
    assert paused() == [("paused", session, "tenfold.audio")]
    assert len(engine) == 1

    engine.append(session, "mic", [(("bytes", b"cd"), 2)])
    drive(engine)
    assert voice.rows[4:] == [([-1], 0, True), ([105], 1, True)], "from its prompt again"
    assert audio() == [[1010], [1030], [1050]]
    assert len(paused()) == 2

    engine.close(session, "mic")
    drive(engine)
    assert events[-1] == ("finished", session)
    assert len(paused()) == 2, "what ends with the session is its end"
    assert len(engine) == 0


def test_a_session_on_the_worlds_pace_is_dated_by_when_it_is_given():
    """A call's clocks have no start when it opens: its microphone comes a frame a period, whenever it begins.
    The first frame given starts them all, what is made of it due a period later; frames that come on the beat
    change nothing; and after a beat that went without the call, its clocks have moved a period with it."""
    engine = Engine(START, "cpu", memory=8 * MB)
    engine.add(Tenfold())
    p = pipeline.Pipeline()
    p.output(p.add("tenfold", p.input("mic", buffer=64), outputs=("audio",)))
    pace = Clock(None, 12.5, lead=0.01)
    session = engine.open(p, {}, clocks={"mic": pace, "tenfold.audio": pace})
    frame = [(("tokens", [1]), 1)]
    assert engine.append_all([(session, "mic", frame)], at=10.0) == [(session, (10.08, 0))]
    assert engine.append_all([(session, "mic", frame)], at=10.081) == []
    assert engine.append_all([(session, "mic", frame)], at=10.24) == [(session, (10.16, 1))]  # a beat missed
    assert engine.append_all([(session, "mic", frame)], at=10.32) == []
    # A clock with no start, and no stream of the client's to start it, is refused at the door.
    with pytest.raises(ValueError, match="none of these is one the client gives"):
        engine.open(p, {}, clocks={"tenfold.audio": pace})
    assert len(engine) == 1


def test_an_engine_that_runs_keeps_the_collector_from_under_its_sessions():
    """The collector stops every thread, so an engine that runs does not let it under a step: it is off while the
    engine runs, the cycles a session left behind are swept once none is open, and when the engine stops the
    collector is as it was."""

    class Watched(Counter):
        def bind(self, binding: Binding) -> None:
            super().bind(binding)
            self.collecting = []

        def step(self, steps):
            self.collecting.append(gc.isenabled())
            return super().step(steps)

    class Left:
        """What a session leaves: a cycle, which only the collector frees."""

        def __init__(self):
            self.me = self

    assert gc.isenabled()
    engine = Engine(START, "cpu", memory=8 * MB)
    stepper = Watched()
    engine.add(stepper)
    stop, done, swept = threading.Event(), threading.Event(), threading.Event()
    thread = threading.Thread(target=engine.run, args=(stop,), daemon=True)
    thread.start()
    try:

        def heard(e) -> None:
            if e.kind == "finished":
                weakref.finalize(Left(), swept.set)  # made while the engine runs, and dropped at once
                done.set()

        engine.open(
            pipeline.llm("count"), {"count": ("tokens", [1, 2])}, {"count": {"max_new": 3, "eos": []}}, on_event=heard
        )
        assert done.wait(60) and swept.wait(60)
        assert stepper.collecting and not any(stepper.collecting)
    finally:
        stop.set()
        thread.join()
    assert gc.isenabled()


class Broken(Stepper):
    manifest = Manifest(
        name="broken",
        autoregressive=True,
        max_num_batched_tokens=8,
        max_batch_size=4,
        kv_page_bytes=1024,
        tokens_per_page=4,
    )

    def bind(self, binding: Binding) -> None:
        pass

    def step(self, steps):
        raise RuntimeError("no such kernel")


def test_a_failing_stepper_fails_only_its_requests():
    engine = Engine(START, "cpu", memory=8 * MB)
    engine.add(Counter())
    engine.add(Broken())
    events = []
    engine.open(
        pipeline.llm("broken"),
        {"broken": ("tokens", [1, 2])},
        {"broken": {"max_new": 2, "eos": []}},
        on_event=events.append,
    )
    engine.open(
        pipeline.llm("count"),
        {"count": ("tokens", [1, 2])},
        {"count": {"max_new": 2, "eos": []}},
        on_event=events.append,
    )
    drive(engine)
    kinds = sorted(e[0] for e in events)
    assert kinds == ["failed", "finished", "output", "output"]
    assert "no such kernel" in next(e[2] for e in events if e[0] == "failed")
    assert len(engine) == 0


def test_a_stepper_that_takes_the_device_breaks_the_engine(monkeypatch):
    """A step that fails and leaves the device able to run nothing more fails every step after it: the engine
    is broken, and opens nothing, rather than let calls in to fail."""
    import trio_engine.engine

    engine = Engine(START, "cpu", memory=8 * MB)
    engine.add(Counter())
    engine.add(Broken())
    monkeypatch.setattr(trio_engine.engine, "_lost", lambda devices: "cuda:0 can run nothing more: an illegal address")
    events = []
    engine.open(
        pipeline.llm("broken"),
        {"broken": ("tokens", [1, 2])},
        {"broken": {"max_new": 2, "eos": []}},
        on_event=events.append,
    )
    with pytest.raises(RuntimeError, match="broken failed, and cuda:0 can run nothing more"):
        drive(engine)
    assert engine.broken == "broken failed, and cuda:0 can run nothing more: an illegal address"
    with pytest.raises(Refused) as refused:
        engine.open(pipeline.llm("count"), {"count": ("tokens", [1, 2])})
    assert refused.value.args == ("broken",) and engine.room() == 0


FAULT = """
import torch
from trio_engine import pipeline
from trio_engine.engine import Engine
from trio_engine.recipe import START
from trio_engine.stepper import Manifest, Stepper

class Fault(Stepper):
    manifest = Manifest(name="fault", autoregressive=True, max_num_batched_tokens=8, max_batch_size=4,
                        kv_page_bytes=1024, tokens_per_page=4)
    def bind(self, binding):
        self.x = torch.zeros(4, device=binding.device)
    def step(self, steps):
        self.x[torch.tensor([1 << 40], device=self.x.device)] = 1  # a device-side assertion: the context is gone
        torch.cuda.synchronize()

engine = Engine(START, "cuda", memory=64 << 20)
engine.add(Fault())
engine.open(pipeline.llm("fault"), {"fault": ("tokens", [1, 2])}, {"fault": {"max_new": 2, "eos": []}})
try:
    while engine.step():
        pass
except RuntimeError:
    pass
print(engine.broken)
"""


@pytest.mark.gpu
def test_a_kernel_that_faults_breaks_the_engine():
    """A real fault, in a process of its own: what it leaves of the CUDA context is what the engine finds."""
    import subprocess
    import sys

    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    done = subprocess.run([sys.executable, "-c", FAULT], capture_output=True, text=True, timeout=300)
    assert done.stdout.startswith("fault failed, and cuda"), done.stdout + done.stderr
    assert "can run nothing more: AcceleratorError: CUDA error: device-side assert triggered\n" in done.stdout


def test_explain_is_readable():
    """A pipeline prints what each node reads and writes; the engine adds how its stepper advances it."""
    assert pipeline.orpheus().explain() == "\n".join(
        [
            "lm                        -> lm.text",
            "filter   <- lm.text       -> filter.codes",
            "snac     <- filter.codes  -> snac.audio",
            "outputs  snac.audio",
        ]
    )
    engine = Engine(START, "cpu", memory=8 * MB)
    engine.add(Counter())
    engine.add(Tenfold())
    assert engine.explain(pipeline.speech("count", "tenfold", buffer=4)) == "\n".join(
        [
            "count    autoregressive                       -> count.text",
            "tenfold  stride 2, lookback 0  <- count.text  -> tenfold.audio",
            "outputs  tenfold.audio",
        ]
    )


class Keeper(Counter):
    """Is told when a session is over, as the Qwen3-Omni talker is to drop what it keeps of one, and checks it is
    never told under a step.  A step stays in flight until it is let go (`release`)."""

    def __init__(self):
        self.stepping = threading.Event()
        self.release = threading.Event()
        self.ended: list[int] = []

    def step(self, steps):
        self.stepping.set()
        self.release.wait(60)
        self.stepping.clear()
        return super().step(steps)

    def end(self, session):
        assert not self.stepping.is_set(), "end() ran under a step"
        self.ended.append(session)


def test_an_abort_does_not_end_a_request_under_its_step():
    engine = Engine(START, "cpu", memory=8 * MB, overlap=True)
    keeper = Keeper()
    engine.add(keeper)
    session = engine.open(
        pipeline.llm("count"), {"count": ("tokens", [1, 2, 3])}, {"count": {"max_new": 50, "eos": []}}
    )
    engine.step()
    assert keeper.stepping.wait(60)
    engine.abort(session)  # its step is in flight, and stays there until it is let go
    other = engine.open(pipeline.llm("count"), {"count": ("tokens", [1])}, {"count": {"max_new": 2, "eos": []}})
    keeper.release.set()
    drive(engine)
    assert session in keeper.ended and other in keeper.ended


class Slots(Counter):
    """Takes a slot for a session at its step and gives it back when told the session is over, as Mimi does."""

    def __init__(self):
        self.of: dict[int, int] = {}
        self.ended: list[int] = []

    def step(self, steps):
        for r in steps:
            self.of.setdefault(r.session, len(self.of))
        return super().step(steps)

    def end(self, session):
        self.ended.append(session)
        self.of.pop(session, None)


def test_a_step_launched_before_its_session_was_aborted_is_not_the_steppers():
    """A batch waits for its worker and its session is aborted meanwhile (a client gone).  The stepper drops the
    session before the batch runs, and is not handed the batch's step of it: that would take the session's slot
    again after its end, and nothing would give it back.  Mimi's 192 slots ran out so, a call at a time."""
    engine = Engine(START, "cpu", memory=8 * MB)
    slots = Slots()
    engine.add(slots)
    session = engine.open(
        pipeline.llm("count"), {"count": ("tokens", [1, 2, 3])}, {"count": {"max_new": 50, "eos": []}}
    )
    with engine.wake:
        (batch,) = engine._launch()
    engine.abort(session)
    engine._run(batch)
    assert slots.ended == [session] and not slots.of
    other = engine.open(pipeline.llm("count"), {"count": ("tokens", [1])}, {"count": {"max_new": 2, "eos": []}})
    drive(engine)
    assert slots.ended == [session, other] and not slots.of


def test_input_that_comes_while_a_batch_is_held_is_ticked_for_at_once():
    """Two dated sessions, a frame each, due in an hour.  The first's step is held for the second (a step is paid
    for once), and goes when the second has come, not when the hold would have run out: the wake that input gives
    a held engine used to be slept through."""

    class Frame(Stepper):
        manifest = Manifest(name="frame", stride=1, max_num_batched_tokens=64, max_batch_size=4, period=0.001)

        def bind(self, binding: Binding) -> None:
            self.batches = []
            self.stepped = threading.Event()

        def step(self, steps):
            self.batches.append(len(steps))
            self.stepped.set()
            return [[(("bytes", b"\0"), 1)] for _ in steps]

    p = pipeline.Pipeline()
    p.output(p.add("frame", p.input("mic", 8), outputs=("out",), buffer=8))
    engine = Engine(START, "cpu", memory=8 * MB, overlap=True)
    stepper = Frame()
    engine.add(stepper)
    a, b = engine.open(p, {}), engine.open(p, {})
    clock = Clock(time.monotonic() + 3600, 10.0)  # due in an hour: the hold would last that long
    for session in (a, b):
        engine.clock(session, "mic", clock)
        engine.clock(session, "frame.out", clock)
    engine.append(a, "mic", [(("bytes", b"\0"), 1)])
    assert engine.step()  # the first's frame is here and the second's is not: its step is held, and nothing goes
    stop = threading.Event()
    thread = threading.Thread(target=engine.run, args=(stop,), daemon=True)
    thread.start()
    try:
        engine.append(b, "mic", [(("bytes", b"\0"), 1)])
        assert stepper.stepped.wait(60)  # a step that waited out the hold would come an hour later
        assert stepper.batches == [2]  # one step for both
    finally:
        stop.set()
        thread.join()
