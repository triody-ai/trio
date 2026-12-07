"""MiniCPM-o's backbone and speech decoder against the vendor's duplex loop (`support.minicpm_o.Reference`), on a
tiny random checkpoint in the checkpoint's own layout: what the backbone says of every second of a call, and
the codes its speech decoder says of it, token for token."""

import numpy as np
import pytest
import torch
from PIL import Image

from support.minicpm_o import (
    CHUNK_EOS,
    HEARD,
    HIDDEN,
    IMAGE,
    IMAGE_END,
    LISTEN,
    SCALE,
    SEEN,
    TURN_EOS,
    UNIT,
    UNIT_END,
    Ear,
    Eye,
    Reference,
    make,
)
from trio_engine import pipeline
from trio_engine.engine import Engine, chunk_for
from trio_engine.models import minicpm_o as mo
from trio_engine.recipe import START
from trio_engine.stepper import Binding, Manifest, Stepper

MB = 1 << 20


class Heard(Stepper):
    """Stands in for the audio encoder: the microphone's elements are a second's ten vectors already."""

    manifest = Manifest(name="hear", stride=HEARD, max_num_batched_tokens=1 << 20, max_batch_size=8, emit=HIDDEN * 4)

    def bind(self, b: Binding) -> None:
        self.cls = b.emit_class
        self.pages = b.arena.pages(b.emit_class, (HIDDEN,), torch.float32)

    def step(self, steps):
        outs = []
        for r in steps:
            if not r.fresh:
                outs.append([])
                continue
            (second,) = [v for pos, _, (_, v) in r.elements if pos >= r.to_pos - r.fresh]
            idx = torch.tensor(r.emit)
            self.pages[idx // self.pages.shape[1], idx % self.pages.shape[1]] = torch.frombuffer(
                bytearray(second), dtype=torch.float32
            ).view(HEARD, HIDDEN)
            outs.append([(("pages", self.cls, list(r.emit)), HEARD)])
        return outs


def a_call(seconds: int, seed: int) -> torch.Tensor:
    """What the audio encoder would make of a call: ten vectors a second."""
    return torch.randn(seconds, HEARD, HIDDEN, generator=torch.Generator().manual_seed(seed))


def served(path, sessions: int = 4):
    """An engine over the checkpoint's backbone and speech decoder, behind an encoder that does no math."""
    omni = mo.Omni(str(path), dtype=torch.float32, tokens_per_page=4, max_batch_size=sessions, context=4096)
    speech = mo.Speech(str(path), dtype=torch.float32, tokens_per_page=4, max_batch_size=sessions)
    steppers = [Heard(), omni, speech]
    engine = Engine(START, "cpu", memory=64 * MB, chunk_bytes=chunk_for(steppers))
    for s in steppers:
        engine.add(s)
    p = pipeline.minicpm_o()
    p.nodes.pop()  # no waveform here: the codes are the output
    p.streams = [s for s in p.streams if s.name != "flow.pcm"]
    p.outputs = [p.stream("omni.text"), p.stream("speech.s3")]
    return engine, p, omni, speech


def open_call(engine, p, omni, speech, events: list, prompt: tuple) -> int:
    tokens, cond = prompt
    return engine.open(
        p,
        {"omni": ("tokens", tokens), "speech": ("tokens", [])},
        {"omni": {**omni.sampling, "temperature": 0.0}, "speech": {**speech.sampling, "temperature": 0.0}},
        conds={"omni": cond},
        on_event=events.append,
    )


def drive(engine) -> None:
    while engine.step():
        pass


def said(events: list, stream: str) -> list[int]:
    return [e.data[0] for e in events if e.kind == "output" and e.stream == stream]


def expected(units: list) -> tuple[list[int], list[int], int]:
    """The backbone's tokens and the decoder's codes over a call's units, and the turns of speech that ended."""
    text = [token for ids, _, _ in units for token in ids]
    codes = [code for _, spoken, _ in units for code in spoken or []]
    turns, speaking = 0, False
    for _, spoken, end_of_turn in units:
        speaking |= bool(spoken)
        if end_of_turn:
            turns, speaking = turns + speaking, False
    return text, codes, turns


@pytest.mark.parametrize("eager", [1.0, 2.5, 4.0])
def test_a_call_is_the_vendors_token_for_token(tmp_path, eager):
    """A call of a voice, a second at a time, the way one comes in.  A model that is not eager to stop talks on,
    a second of codes to every unit; one that is takes turns, listens, and stops a unit at its first token.
    Whichever it is, what it says and what its speech decoder says are the reference's."""
    modules = make(tmp_path, eager=eager)
    engine, p, omni, speech = served(tmp_path)
    voice = torch.randn(7, HIDDEN, generator=torch.Generator().manual_seed(9))
    omni.voices["TEST"] = voice
    before, after = [1, 2, 5, 6], (7, 8)
    call = a_call(24, seed=3)

    reference = Reference(**modules)
    reference.prepare(before, voice, after)
    units = [reference.unit(second) for second in call]
    text, codes, turns = expected(units)

    events = []
    session = open_call(engine, p, omni, speech, events, omni.prompt(before, "TEST", after))
    for second in call:
        engine.append(session, "mic", [(("bytes", second.numpy().tobytes()), HEARD)])
        drive(engine)
    engine.close(session, "mic")
    drive(engine)
    assert events[-1] == ("finished", session), events[-3:]
    assert said(events, "omni.text") == text
    assert said(events, "speech.s3") == codes
    assert [e.stream for e in events if e.kind == "paused"] == ["speech.s3"] * turns
    assert len(engine) == 0 and not omni.units and not speech.said

    # What the call exercised, so that a change of the tiny model cannot quietly make this a test of less.
    listened = sum(ids[0] == LISTEN for ids, _, _ in units)
    cut = sum(len(ids) == mo.UNIT_TOKENS + 2 for ids, _, _ in units)
    ended = sum(end for _, _, end in units)
    short = sum(spoken is not None and len(spoken) < mo.RATE for _, spoken, _ in units)
    stopped_at_once = sum(ids[:1] == [CHUNK_EOS] for ids, _, _ in units)
    assert all(ids[-1] == UNIT for ids, _, _ in units)
    if eager == 1.0:
        assert cut and not listened and not ended
        assert all(len(spoken) == mo.RATE for _, spoken, _ in units[1:])
    if eager == 2.5:
        assert listened and ended and turns and short and any(TURN_EOS in ids for ids, _, _ in units)
    if eager == 4.0:
        assert listened > 2 and stopped_at_once and turns > ended // 2


def test_a_call_that_is_shown_frames_is_the_vendors_token_for_token(tmp_path):
    """A call through the ear and the eye themselves: its microphone a tenth of a second at a time, and in some
    of its seconds a frame of its camera, which comes after the samples of one of that second's tenths.  The
    camera is off, then on, then off again, and one second is sent two frames, of which the later is shown.
    What the backbone says of every second and what the speech decoder says are the reference's, given what
    the vendor's ear and eye make of the same second."""
    modules = make(tmp_path)
    omni = mo.Omni(str(tmp_path), dtype=torch.float32, tokens_per_page=4, max_batch_size=4, context=4096)
    speech = mo.Speech(str(tmp_path), dtype=torch.float32, tokens_per_page=4, max_batch_size=4)
    senses = mo.Sense(str(tmp_path), dtype=torch.float32, slots=4)
    steppers = [senses, omni, speech]
    engine = Engine(START, "cpu", memory=64 * MB, chunk_bytes=chunk_for(steppers))
    for s in steppers:
        engine.add(s)
    p = pipeline.minicpm_o()
    p.nodes.pop()  # no waveform here: the codes are the output
    p.streams = [s for s in p.streams if s.name != "flow.pcm"]
    p.outputs = [p.stream("omni.text"), p.stream("speech.s3")]

    voice = torch.randn(7, HIDDEN, generator=torch.Generator().manual_seed(9))
    omni.voices["TEST"] = voice
    before, after = [1, 2, 5, 6], (7, 8)
    heard = a_voice(8, seed=4)
    pcm = (heard * 32768).round().clamp(-32768, 32767).to(torch.int16)
    # The frames of each second, and the tenth each comes in: none, one, two (the later is the second's), none.
    views = {2: [(3, a_view(40, 24, seed=1))], 3: [(0, a_view(40, 24, seed=2))], 4: [(9, a_view(28, 36, seed=3))]}
    views[5] = [(2, a_view(40, 24, seed=4)), (7, a_view(40, 24, seed=5))]

    ear, eye = Ear(tmp_path), Eye(tmp_path)
    reference = Reference(**modules)
    reference.prepare(before, voice, after)
    units = []
    for k in range(8):
        shown = views.get(k)
        seen = eye.frame(Image.fromarray(shown[-1][1])) if shown else None
        units.append(reference.unit(ear.second(pcm[k * 16000 : (k + 1) * 16000] / 32768), seen))
    text, codes, _ = expected(units)

    events = []
    session = open_call(engine, p, omni, speech, events, omni.prompt(before, "TEST", after))
    for k in range(8):
        frames = dict(views.get(k, []))
        for tenth, samples in enumerate(pcm[k * 16000 : (k + 1) * 16000].view(10, 1600)):
            given = samples.numpy().tobytes()
            if tenth in frames:
                given += mo.frame(frames[tenth], senses.eye.scale, senses.eye.patch)
            engine.append(session, "mic", [(("bytes", given), 1)])
        drive(engine)
    engine.close(session, "mic")
    drive(engine)
    assert events[-1] == ("finished", session), events[-3:]
    assert said(events, "omni.text") == text
    assert said(events, "speech.s3") == codes
    assert len(engine) == 0 and not senses.calls


def test_a_call_longer_than_its_context_goes_on_with_its_prompt(tmp_path):
    """A backbone that keeps 64 positions, and a call of thirty seconds, some four hundred: the window moves on
    a page at a time and the prompt's pages stay first in the step's table, so the table is the prompt and the
    window and no longer one run of positions.  The call is answered to its last second all the same, and until
    the window first moves it is the reference's token for token."""
    modules = make(tmp_path)
    omni = mo.Omni(str(tmp_path), dtype=torch.float32, tokens_per_page=4, max_batch_size=4, context=64)
    speech = mo.Speech(str(tmp_path), dtype=torch.float32, tokens_per_page=4, max_batch_size=4)
    steppers = [Heard(), omni, speech]
    engine = Engine(START, "cpu", memory=64 * MB, chunk_bytes=chunk_for(steppers))
    for stepper in steppers:
        engine.add(stepper)
    p = pipeline.minicpm_o()
    p.nodes.pop()  # no waveform here: the codes are the output
    p.streams = [s for s in p.streams if s.name != "flow.pcm"]
    p.outputs = [p.stream("omni.text"), p.stream("speech.s3")]
    voice = torch.randn(7, HIDDEN, generator=torch.Generator().manual_seed(9))
    omni.voices["TEST"] = voice
    before, after = [1, 2, 5, 6], (7, 8)
    call = a_call(30, seed=3)
    reference = Reference(**modules)
    reference.prepare(before, voice, after)
    text = reference.unit(call[0])[0]  # the window first moves in the call's second second

    bases = []
    step = omni.step
    omni.step = lambda steps: bases.extend(r.base for r in steps) or step(steps)
    events = []
    session = open_call(engine, p, omni, speech, events, omni.prompt(before, "TEST", after))
    for second in call:
        engine.append(session, "mic", [(("bytes", second.numpy().tobytes()), HEARD)])
        drive(engine)
    engine.close(session, "mic")
    drive(engine)
    assert events[-1] == ("finished", session), events[-3:]
    mine = said(events, "omni.text")
    assert mine.count(UNIT) == len(call) and mine[: len(text)] == text
    # The window moved, many times, and the table never began past it.
    assert bases[0] == 0 and bases == sorted(bases) and len(set(bases)) > 20


def test_a_call_asked_to_stop_ends_its_turn_with_the_next_unit(tmp_path):
    """A model that talks on, a second of codes to every unit and no turn ever over, is asked to stop while it
    speaks: whoever hears it closes what it is saying.  The speech decoder's turn ends there and then; the
    backbone is told with its next step, and the unit of the next second it reads is the end of its turn and
    nothing else: `<|turn_eos|>`, and then it listens.  It is free to speak again after, as it does."""
    make(tmp_path)
    engine, p, omni, speech = served(tmp_path)
    omni.voices["TEST"] = torch.randn(7, HIDDEN, generator=torch.Generator().manual_seed(9))
    events = []
    session = open_call(engine, p, omni, speech, events, omni.prompt([1, 2, 5, 6], "TEST", (7, 8)))
    units = []
    for k, second in enumerate(a_call(8, seed=3)):
        if k == 4:
            engine.close(session, "speech.s3")
        before = len(said(events, "omni.text"))
        engine.append(session, "mic", [(("bytes", second.numpy().tobytes()), HEARD)])
        drive(engine)
        units.append(said(events, "omni.text")[before:])
    engine.close(session, "mic")
    drive(engine)
    assert events[-1] == ("finished", session), events[-3:]
    assert all(TURN_EOS not in unit for unit in units[:4]), "it was not about to stop of itself"
    assert units[4] == [TURN_EOS, LISTEN, UNIT_END, UNIT]
    assert [e.stream for e in events if e.kind == "paused"][:1] == ["speech.s3"]
    assert units[5][-1] == UNIT and units[5][:2] != [TURN_EOS, LISTEN]  # the unit after is its own again


def test_a_unit_cut_while_it_is_said_is_spoken_to_no_one(tmp_path):
    """What the model is saying is closed while a unit of it is half said.  The backbone says the unit out, as it
    must to have a context it could have written, and none of it reaches the speech decoder: not a code is said
    after the cut.  The unit of the next second is the end of the turn."""
    make(tmp_path)
    engine, p, omni, speech = served(tmp_path)
    omni.voices["TEST"] = torch.randn(7, HIDDEN, generator=torch.Generator().manual_seed(9))
    events = []
    session = open_call(engine, p, omni, speech, events, omni.prompt([1, 2, 5, 6], "TEST", (7, 8)))
    call = a_call(6, seed=3)
    for second in call[:3]:
        engine.append(session, "mic", [(("bytes", second.numpy().tobytes()), HEARD)])
        drive(engine)
    before = len(said(events, "omni.text"))
    engine.append(session, "mic", [(("bytes", call[3].numpy().tobytes()), HEARD)])
    while len(said(events, "omni.text")) < before + 2:  # two tokens into the unit: it has begun to speak
        assert engine.step()
    assert said(events, "omni.text")[-1] != UNIT, "the unit was said out before it could be cut"
    codes = len(said(events, "speech.s3"))
    engine.close(session, "speech.s3")
    drive(engine)
    assert said(events, "omni.text")[-2:] == [UNIT_END, UNIT]
    assert len(said(events, "speech.s3")) == codes
    before = len(said(events, "omni.text"))
    engine.append(session, "mic", [(("bytes", call[4].numpy().tobytes()), HEARD)])
    drive(engine)
    assert said(events, "omni.text")[before:] == [TURN_EOS, LISTEN, UNIT_END, UNIT]
    assert len(said(events, "speech.s3")) == codes
    engine.close(session, "mic")
    drive(engine)
    assert events[-1] == ("finished", session), events[-3:]


def test_calls_at_once_are_each_the_vendors(tmp_path):
    """Three calls whose seconds come together: their steps share batches, and each is still its own reference,
    with a prompt of its own or one found computed (the first two are told the same)."""
    modules = make(tmp_path, eager=1.6)
    engine, p, omni, speech = served(tmp_path)
    prompts = ([1, 2, 5, 6], [1, 2, 5, 6], [9, 8])
    calls = [a_call(10, seed=20 + i) for i in range(3)]

    want = []
    for before, call in zip(prompts, calls):
        reference = Reference(**modules)
        reference.prepare(before)
        want.append(expected([reference.unit(second) for second in call]))

    events = [[], [], []]
    sessions = [open_call(engine, p, omni, speech, e, omni.prompt(b)) for e, b in zip(events, prompts)]
    for k in range(10):
        for session, call in zip(sessions, calls):
            engine.append(session, "mic", [(("bytes", call[k].numpy().tobytes()), HEARD)])
        drive(engine)
    for session in sessions:
        engine.close(session, "mic")
    drive(engine)
    for session, got, (text, codes, turns) in zip(sessions, events, want):
        assert got[-1] == ("finished", session)
        assert said(got, "omni.text") == text
        assert said(got, "speech.s3") == codes
        assert sum(e.kind == "paused" for e in got) == turns


class Kept(Stepper):
    """Reads what the ear wrote, or the eye, and keeps it: the vectors of every second or frame, by session."""

    def __init__(self, width: int, of: str = "hear", stride: int = HEARD):
        self.manifest = Manifest(name="kept", stride=stride, max_num_batched_tokens=1 << 20, max_batch_size=8)
        self.width, self.of, self.got = width, of, {}

    def bind(self, b: Binding) -> None:
        self.pages = b.arena.pages(b.arena.named[f"{self.of}.emit"], (self.width,), torch.float32)

    def step(self, steps):
        for r in steps:
            ids = [p for pos, _, (_, _, pages) in r.elements if pos >= r.to_pos - r.fresh for p in pages]
            if ids:
                idx = torch.tensor(ids)
                self.got.setdefault(r.session, []).append(
                    self.pages[idx // self.pages.shape[1], idx % self.pages.shape[1]].clone()
                )
        return [[] for _ in steps]


def a_voice(seconds: float, seed: int, loud: float = 0.1) -> torch.Tensor:
    """Sound, quiet and then louder, so that what a frame is clipped at moves as the call goes on."""
    n = int(seconds * 16000)
    g = torch.Generator().manual_seed(seed)
    swell = torch.linspace(0.05, 1.0, n) ** 2
    return (torch.randn(n, generator=g) * loud * swell + 0.02 * torch.sin(torch.arange(n) * 0.05)).clamp(-1, 1)


def test_the_ear_is_the_vendors(tmp_path):
    """Two calls heard at once, one begun seconds after the other, a tenth of a second at a time, for longer than
    the thirty seconds the encoder keeps and the thirty the frames are clipped by: every second's vectors are
    the vendor's, and so is a reference voice's."""
    make(tmp_path)
    hear, kept = mo.Hear(str(tmp_path), dtype=torch.float32, slots=4), Kept(HIDDEN)
    engine = Engine(START, "cpu", memory=64 * MB, chunk_bytes=chunk_for([hear, kept]))
    engine.add(hear)
    engine.add(kept)
    p = pipeline.Pipeline()
    p.output(p.add("kept", p.add("hear", p.input("mic", 64), outputs=("heard",), buffer=64), outputs=("none",)))
    voices = [a_voice(43, seed=1), a_voice(33, seed=2, loud=0.3)]
    events = [[], []]
    sessions = [None, None]
    late = 7  # seconds the second call begins after the first
    for second in range(43):
        for c, voice in enumerate(voices):
            k = second - late * c
            if not 0 <= k < len(voice) // 16000:
                continue
            if sessions[c] is None:
                sessions[c] = engine.open(p, {}, {}, on_event=events[c].append)
            pcm = (voice[k * 16000 : (k + 1) * 16000] * 32768).round().clamp(-32768, 32767).to(torch.int16)
            for tenth in pcm.view(10, 1600):
                engine.append(sessions[c], "mic", [(("bytes", tenth.numpy().tobytes()), 1)])
        drive(engine)
    for session in sessions:
        engine.close(session, "mic")
    drive(engine)
    for c, voice in enumerate(voices):
        assert events[c][-1] == ("finished", sessions[c])
        ear = Ear(tmp_path)
        heard = (voice * 32768).round().clamp(-32768, 32767) / 32768
        got = kept.got[sessions[c]]
        assert len(got) == len(voice) // 16000
        for k, mine in enumerate(got):
            want = ear.second(heard[k * 16000 : (k + 1) * 16000])
            assert mine.shape == want.shape == (HEARD, HIDDEN)
            torch.testing.assert_close(mine, want, atol=2e-4, rtol=2e-4, msg=f"call {c}, second {k}")
    assert not hear.calls and len(hear.free) == 4
    reference = a_voice(6.3, seed=5)
    torch.testing.assert_close(hear.voice(reference.numpy()), Ear(tmp_path).voice(reference), atol=2e-4, rtol=2e-4)


def a_view(width: int, height: int, seed: int) -> np.ndarray:
    """What a camera might give, [height, width, 3] of uint8: shapes of colour with grain over them."""
    g = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    waves = [np.sin(x * g.uniform(0.05, 0.4) + y * g.uniform(0.05, 0.4) + g.uniform(0, 6)) for _ in range(3)]
    view = 128 + 90 * np.stack(waves, axis=-1) + g.normal(0, 12, (height, width, 3))
    return view.clip(0, 255).astype(np.uint8)


def test_the_eye_is_the_vendors(tmp_path):
    """Two calls' cameras seen at once, a frame of each in every batch: one a strip, two patches by twenty-five,
    and one tall, ten by six, so the strip is padded to the tall one's sixty.  Twenty-five patches along a side
    is a length where the vendor's floats put a patch a position before the one whole numbers would, and it is
    the floats the eye is held to.  Every frame's sixty-four vectors are the vendor's of that frame alone, within
    1e-5 of vectors as large as 3 (1.4e-6 was measured, a float's rounding), and the two around them are the
    backbone's own embeddings of `<image>` and `</image>`."""
    from PIL import Image

    modules = make(tmp_path)
    see = mo.See(str(tmp_path), dtype=torch.float32, frames=4)
    frame = see.manifest.stride
    assert frame == SEEN + 2 == 66 and (see.scale, see.patch) == (SCALE, 4)
    kept = Kept(HIDDEN, of="see", stride=frame)
    engine = Engine(START, "cpu", memory=64 * MB, chunk_bytes=chunk_for([see, kept]))
    engine.add(see)
    engine.add(kept)
    p = pipeline.Pipeline()
    seen = p.add("see", p.input("cam", 2 * frame), outputs=("seen",), buffer=2 * frame)
    p.output(p.add("kept", seen, outputs=("none",)))
    batches = []
    engine.on_batch.append(lambda name, sessions, took: batches.append((name, len(sessions))))
    # A camera's frames are of one shape, larger or smaller than what the eye reads; the other camera's, of another.
    views = [[a_view(200, 20, seed=k) for k in range(3)], [a_view(21, 33, seed=10 + k) for k in range(3)]]
    events = [[], []]
    sessions = [engine.open(p, {}, {}, on_event=e.append) for e in events]
    for k in range(3):
        for c, session in enumerate(sessions):
            # The helper takes an array or PIL's image.
            view = views[c][k] if c else Image.fromarray(views[c][k])
            engine.append(session, "cam", [(("bytes", mo.frame(view, see.scale, see.patch)), frame)])
        drive(engine)
    assert [rows for name, rows in batches if name == "see"] == [2, 2, 2]
    for session in sessions:
        engine.close(session, "cam")
    drive(engine)
    eye, table = Eye(tmp_path), modules["llm"].model.embed_tokens.weight.detach()
    shapes = set()
    for c, session in enumerate(sessions):
        assert events[c][-1] == ("finished", session)
        got = kept.got[session]
        assert len(got) == 3
        for k, mine in enumerate(got):
            image = Image.fromarray(views[c][k])
            want = eye.frame(image)
            shapes.add(eye.preprocess(image)[1])
            assert mine.shape == (frame, HIDDEN) and want.shape == (SEEN, HIDDEN)
            assert torch.equal(mine[0], table[IMAGE]) and torch.equal(mine[-1], table[IMAGE_END])
            torch.testing.assert_close(mine[1:-1], want, atol=1e-5, rtol=0, msg=f"call {c}, frame {k}")
    assert shapes == {(2, 25), (10, 6)}
