"""MiniCPM-o's backbone and speech decoder against the vendor's duplex loop (`support.minicpm_o.Reference`), on a
tiny random checkpoint in the checkpoint's own layout: what the backbone says of every second of a call, and
the codes its speech decoder says of it, token for token."""

import pytest
import torch

from cesium import pipeline
from cesium.engine import Engine, chunk_for
from cesium.models import minicpm_o as mo
from cesium.stepper import Binding, Manifest, Stepper
from support.minicpm_o import (
    CHUNK_EOS,
    HEARD,
    HIDDEN,
    LISTEN,
    TURN_EOS,
    UNIT,
    Reference,
    make,
)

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
    engine = Engine("cpu", memory=64 * MB, chunk_bytes=chunk_for(steppers))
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
