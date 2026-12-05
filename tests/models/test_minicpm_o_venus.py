"""Realtime-Venus, MiniCPM-o's backbone trained to hand tasks off and be told their results, against its own duplex
loop (`support.minicpm_o.Reference(venus=True)`), on a tiny random checkpoint with the tokens that frame a task
and a result: what the backbone says of every second, and what its speech decoder says, token for token."""

from types import SimpleNamespace

import pytest
import torch

from cesium import pipeline
from cesium.engine import Engine, chunk_for
from cesium.models import minicpm_o as mo
from cesium.models.minicpm_o.call import Duplex
from cesium.models.minicpm_o.layout import Tasks, Unit
from cesium.models.minicpm_o.see import HEADER
from cesium.recipe import START
from support.minicpm_o import (
    BACKEND,
    BACKEND_END,
    DELEGATE,
    DELEGATE_END,
    HIDDEN,
    TURN_EOS,
    Ear,
    Reference,
    make,
)

MB = 1 << 20
BEFORE, AFTER = [1, 2, 5, 6], (7, 8)


def a_voice(seconds: int, seed: int) -> torch.Tensor:
    """A call's microphone, PCM16: noise that swells, so that the ear's clipping moves as the call goes on."""
    n = seconds * 16000
    g = torch.Generator().manual_seed(seed)
    swell = torch.linspace(0.05, 1.0, n) ** 2
    heard = (torch.randn(n, generator=g) * 0.1 * swell + 0.02 * torch.sin(torch.arange(n) * 0.05)).clamp(-1, 1)
    return (heard * 32768).round().clamp(-32768, 32767).to(torch.int16)


def reference_voice() -> torch.Tensor:
    """The voice a call is in, as the backbone reads it in its prompt."""
    return torch.randn(7, HIDDEN, generator=torch.Generator().manual_seed(9))


def served(path, told: int):
    """An engine over the checkpoint's ear, backbone and speech decoder; the codes are the output."""
    omni = mo.Omni(str(path), dtype=torch.float32, tokens_per_page=4, max_batch_size=4, context=4096)
    speech = mo.Speech(str(path), dtype=torch.float32, tokens_per_page=4, max_batch_size=4)
    senses = mo.Sense(str(path), dtype=torch.float32, slots=4, told=told)
    steppers = [senses, omni, speech]
    engine = Engine(START, "cpu", memory=64 * MB, chunk_bytes=chunk_for(steppers))
    for s in steppers:
        engine.add(s)
    p = pipeline.minicpm_o(told=told)
    p.nodes.pop()
    p.streams = [s for s in p.streams if s.name != "flow.pcm"]
    p.outputs = [p.stream("omni.text"), p.stream("speech.s3")]
    omni.voices["TEST"] = reference_voice()
    return engine, p, omni, speech, senses


def told(modules, tokens: list[int]) -> bytes:
    """A result as a second carries it: the backbone's vectors of its tokens (`Delegating.told`)."""
    vectors = modules["llm"].model.embed_tokens.weight[tokens].detach().float().contiguous()
    return HEADER.pack(0, len(tokens)) + vectors.numpy().tobytes()


def run(path, modules, pcm: torch.Tensor, results: dict, told_most: int = mo.UNIT_TOKENS * 4):
    """A call of `pcm` through the engine, a tenth at a time; `results` {(second, tenth): [tokens, ...]} is what
    the call tells it with that tenth.  Its events, and the senses."""
    engine, p, omni, speech, senses = served(path, told_most)
    events = []
    tokens, cond = omni.prompt(BEFORE, "TEST", AFTER)
    session = engine.open(
        p,
        {"omni": ("tokens", tokens), "speech": ("tokens", [])},
        {"omni": {**omni.sampling, "temperature": 0.0}, "speech": {**speech.sampling, "temperature": 0.0}},
        conds={"omni": cond},
        on_event=events.append,
    )
    for k in range(len(pcm) // 16000):
        for tenth, samples in enumerate(pcm[k * 16000 : (k + 1) * 16000].view(10, 1600)):
            given = samples.numpy().tobytes() + b"".join(told(modules, r) for r in results.get((k, tenth), []))
            engine.append(session, "mic", [(("bytes", given), 1)])
        while engine.step():
            pass
    engine.close(session, "mic")
    while engine.step():
        pass
    assert events[-1] == ("finished", session), events[-3:]
    assert len(engine) == 0 and not senses.calls and not senses.telling
    return events


def said(events: list, stream: str) -> list[int]:
    return [e.data[0] for e in events if e.kind == "output" and e.stream == stream]


@pytest.mark.parametrize("eager, delegating", [(1.0, 3.0), (2.5, 2.0), (2.5, 3.0)])
def test_a_call_that_hands_tasks_off_is_the_vendors_token_for_token(tmp_path, eager, delegating):
    """A model that hands tasks off as it speaks: what it says of a task is never spoken, a task may run on into
    the next second, a turn that ends inside one lets go of it, and a second of nothing but a task ends the turn
    of speech it was in.  What the backbone says and what its speech decoder says are the vendor's."""
    modules = make(tmp_path, eager=eager, delegating=delegating)
    pcm = a_voice(16, seed=4)
    ear = Ear(tmp_path)
    reference = Reference(**modules, venus=True)
    reference.prepare(BEFORE, reference_voice(), AFTER)
    units = [reference.unit(ear.second(pcm[k * 16000 : (k + 1) * 16000] / 32768)) for k in range(16)]

    events = run(tmp_path, modules, pcm, {})
    assert said(events, "omni.text") == [token for ids, _, _ in units for token in ids]
    assert said(events, "speech.s3") == [code for _, codes, _ in units for code in codes or []]
    assert [e.stream for e in events if e.kind == "paused"] == ["speech.s3"] * reference.closed

    # What the call exercised: tasks, one that runs on into the next second, and a second of nothing but a task
    # that ended a turn of speech.
    text = [ids for ids, _, _ in units]
    assert sum(ids.count(DELEGATE) for ids in text) > 1
    assert any(DELEGATE in ids and DELEGATE_END not in ids[ids.index(DELEGATE) :] for ids in text)
    assert reference.flushes

    # The line's reader of which seconds are answered reads the same rule: a second the speech decoder was given
    # nothing of is answered with its text, every other when its sound is handed over, a second or two later.
    read = Duplex.units(SimpleNamespace(omni=SimpleNamespace(tokens=mo.Tokens.of(tmp_path))))
    answered, heard = {}, 0
    spoken = [k for k, (_, codes, _) in enumerate(units) if codes is not None]
    for k, (ids, _, _) in enumerate(units + [([], None, False)] * 2):
        answered.update({j: "text" for j in read("text", ids)})
        while heard < len(spoken) and spoken[heard] <= k - 2:
            answered.update({j: "audio" for j in read("audio", b"")})
            heard += 1
    assert answered == {k: "text" if codes is None else "audio" for k, (_, codes, _) in enumerate(units)}


def test_a_result_is_read_after_the_second_it_comes_with(tmp_path):
    """The call tells the model the results of tasks: each is read after the audio of the second it came in, and
    the backbone draws after it.  Two in one second that do not fit what a second carries go one a second, in
    the order they came.  What the backbone says and its speech decoder says are the vendor's."""
    modules = make(tmp_path, eager=2.5, delegating=2.0)
    pcm = a_voice(10, seed=5)
    first, second, third = [BACKEND, 20, 21, 22, BACKEND_END], [BACKEND, 30, BACKEND_END], [BACKEND, 40, BACKEND_END]
    results = {(2, 4): [first], (5, 0): [second], (5, 9): [third]}
    most = len(first)  # the second and the third do not fit one second together
    ear = Ear(tmp_path)
    reference = Reference(**modules, venus=True)
    reference.prepare(BEFORE, reference_voice(), AFTER)
    by_second = {2: first, 5: second, 6: third}
    units = [
        reference.unit(ear.second(pcm[k * 16000 : (k + 1) * 16000] / 32768), told=by_second.get(k)) for k in range(10)
    ]

    events = run(tmp_path, modules, pcm, results, told_most=most)
    assert said(events, "omni.text") == [token for ids, _, _ in units for token in ids]
    assert said(events, "speech.s3") == [code for _, codes, _ in units for code in codes or []]


def test_a_task_is_what_is_said_between_its_marks_or_to_the_end_of_its_turn():
    """The line's reader of what is handed off, as the vendor's harness reads it: a task is the text between
    `<delegate>` and `</delegate>`, or the `<|turn_eos|>` that ends it as often, none of it heard.  What frames
    a unit is passed over inside one; another mark of the model's, or another `<delegate>`, makes it none."""
    t = mo.Tokens(*range(100, 110), delegate=DELEGATE, delegate_end=DELEGATE_END, backend=BACKEND, backend_end=None)
    tasks = Tasks(t)
    said = [5, DELEGATE, 6, 7, DELEGATE_END, 8, DELEGATE, 9, t.unit, t.chunk_eos, 11, t.turn_eos, DELEGATE_END, 10]
    read = [tasks.read(x) for x in said]
    assert [heard for heard, _ in read] == [True, False, False, False, False, True, False, False, True, True, False,
                                            True, False, True]  # fmt: skip
    assert [task for _, task in read if task is not None] == [[6, 7], [9, 11]]
    spoilt = [DELEGATE, 6, t.listen, 7, DELEGATE_END, DELEGATE, 8, DELEGATE, 9, DELEGATE_END, DELEGATE, DELEGATE_END]
    assert [task for _, task in map(tasks.read, spoilt) if task is not None] == []


def test_what_is_spoken_of_a_unit_leaves_out_its_tasks():
    """What the speech decoder reads of a unit: a task's tokens and its marks are left out, a task left open
    goes on into the next unit, and the end of a turn lets go of it.  A checkpoint without the marks speaks
    every token."""
    t = mo.Tokens(*range(100, 110), delegate=DELEGATE, delegate_end=DELEGATE_END)
    unit = Unit()
    unit.text = [5, DELEGATE, 6, 7]
    assert unit.spoken(t) == ([0], True) and unit.handing
    unit.text = [8, DELEGATE_END, 9]
    assert unit.spoken(t) == ([2], True) and not unit.handing
    unit.text = [10, 11]
    assert unit.spoken(t) == ([0, 1], False)
    unit.text = [DELEGATE, 12, TURN_EOS]
    assert unit.spoken(t) == ([], True) and not unit.handing
    plain = mo.Tokens(*range(100, 110))
    unit.text = [DELEGATE, 5]
    assert unit.spoken(plain) == ([0, 1], False)
