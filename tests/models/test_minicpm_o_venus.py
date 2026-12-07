"""Realtime-Venus, MiniCPM-o's backbone trained to hand tasks off and be told their results, against its own duplex
loop (`support.minicpm_o.Reference(venus=True)`), on a tiny random checkpoint with the tokens that frame a task
and a result: what the backbone says of every second, and what its speech decoder says, token for token."""

import copy
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from support.minicpm_o import (
    BACKEND,
    BACKEND_END,
    DELEGATE,
    DELEGATE_END,
    HIDDEN,
    TURN_EOS,
    Ear,
    Eye,
    Reference,
    a_view,
    make,
)
from trio_engine import pipeline
from trio_engine.engine import Engine, chunk_for
from trio_engine.models import minicpm_o as mo
from trio_engine.models.minicpm_o.call import Answers, Duplex
from trio_engine.models.minicpm_o.layout import Tasks, Unit
from trio_engine.models.minicpm_o.memory import AUDIO_ONLY
from trio_engine.recipe import START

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


def served(path, told: int, device: str = "cpu", graphs: bool = True, **kept):
    """An engine over the checkpoint's ear, backbone and speech decoder; the codes are the output.  `kept`: what
    the backbone keeps of a call (`Omni`'s `units` or `context`).  On a card the backbone runs captured graphs,
    unless not `graphs`."""
    omni = mo.Omni(str(path), dtype=torch.float32, tokens_per_page=4, max_batch_size=4, **kept)
    speech = mo.Speech(str(path), dtype=torch.float32, tokens_per_page=4, max_batch_size=4)
    senses = mo.Sense(str(path), dtype=torch.float32, slots=4, told=told)
    steppers = [senses, omni, speech]
    engine = Engine(START, device, memory=64 * MB, chunk_bytes=chunk_for(steppers))
    for s in steppers:
        engine.add(s)
    if not graphs:
        omni.graphs = omni.prefill = None
    p = pipeline.minicpm_o(told=told)
    p.nodes.pop()
    p.streams = [s for s in p.streams if s.name != "flow.pcm"]
    p.outputs = [p.stream("omni.text"), p.stream("speech.s3")]
    omni.voices["TEST"] = reference_voice()
    return engine, p, omni, speech, senses


def told(modules, tokens: list[int]) -> bytes:
    """A result as the ear reads it: the backbone's vectors of its tokens (`Delegating.told`)."""
    return modules["llm"].model.embed_tokens.weight[tokens].detach().float().contiguous().numpy().tobytes()


def run(path, modules, pcm: torch.Tensor, results: dict, told_most: int = mo.UNIT_TOKENS * 4, **served_as):
    """A call of `pcm` through the engine, a tenth at a time; `results` {(second, tenth): tokens} is what the
    call tells it after that tenth, and the engine runs until it can do no more before the next.  Its events,
    and of each result how much of the backbone's text had come by the tenth after it."""
    engine, p, omni, speech, senses = served(path, told_most, **served_as)
    events = []
    tokens, cond = omni.prompt(BEFORE, "TEST", AFTER)
    session = engine.open(
        p,
        {"omni": ("tokens", tokens), "speech": ("tokens", [])},
        {"omni": {**omni.sampling, "temperature": 0.0}, "speech": {**speech.sampling, "temperature": 0.0}},
        conds={"omni": cond},
        on_event=events.append,
    )
    by = []
    for k in range(len(pcm) // 16000):
        for tenth, samples in enumerate(pcm[k * 16000 : (k + 1) * 16000].view(10, 1600)):
            engine.append(session, "mic", [(("bytes", samples.numpy().tobytes()), 1)])
            if (k, tenth) in results:
                engine.append(session, "told", [(("bytes", told(modules, results[k, tenth])), 1)])
                while engine.step():
                    pass
                by.append(len(said(events, "omni.text")))
        while engine.step():
            pass
    for stream in ("mic", "told"):
        engine.close(session, stream)
    while engine.step():
        pass
    assert events[-1] == ("finished", session), events[-3:]
    assert len(engine) == 0 and not senses.calls
    return events, by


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

    events, _ = run(tmp_path, modules, pcm, {})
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
        answered.update({j: "text" for j in read.text(ids)})
        while heard < len(spoken) and spoken[heard] <= k - 2:
            answered.update({j: "audio" for j in read.audio()})
            heard += 1
    assert answered == {k: "text" if codes is None else "audio" for k, (_, codes, _) in enumerate(units)}


def test_a_result_is_read_at_once_as_the_vendors_demo_reads_it(tmp_path):
    """The call tells the model the results of tasks as they come, in the middle of a second: each is read at
    once, a unit of its own (the demo's `streaming_prefill(None, None, [text])`), and the backbone draws after
    it, before the second it came in is whole.  What the backbone says and its speech decoder says are the
    vendor's, the units of the results between the seconds they came in."""
    modules = make(tmp_path, eager=2.5, delegating=2.0)
    pcm = a_voice(10, seed=5)
    first, second, third = [BACKEND, 20, 21, 22, BACKEND_END], [BACKEND, 30, BACKEND_END], [BACKEND, 40, BACKEND_END]
    results = {(2, 4): first, (5, 0): second, (5, 9): third}
    ear = Ear(tmp_path)
    reference = Reference(**modules, venus=True)
    reference.prepare(BEFORE, reference_voice(), AFTER)
    units, read_by = [], []
    said_by = lambda: sum(len(ids) for ids, _, _ in units)  # noqa: E731
    for k in range(10):
        # A result told in second k is read after the unit of second k - 1, and before second k's; told with
        # the second's last tenth, it comes with the second, and the two are read together, the result first.
        told = [tenth for tenth in range(10) if (k, tenth) in results]
        for tenth in told:
            units.append(reference.unit(None, told=results[k, tenth]))
            read_by.append(said_by())
        units.append(reference.unit(ear.second(pcm[k * 16000 : (k + 1) * 16000] / 32768)))
        if told and told[-1] == 9:
            read_by[-1] = said_by()

    events, by = run(tmp_path, modules, pcm, results, told_most=len(first))
    assert said(events, "omni.text") == [token for ids, _, _ in units for token in ids]
    assert said(events, "speech.s3") == [code for _, codes, _ in units for code in codes or []]
    # Each was read, and drawn after, by the time the tenth it came after was all the call had given.
    assert by == read_by


@pytest.mark.parametrize("units", [2, 3])
def test_a_call_longer_than_the_seconds_kept_is_the_vendors_token_for_token(tmp_path, units):
    """A call that outlasts the seconds the backbone keeps, told results in it: after each second past them the
    oldest unit kept goes, a second's or a result's, and the units after it are where it was, their keys turned
    back as the vendor's loop turns them.  A result kept widens what is kept by a unit for good.  What the
    backbone says and its speech decoder says are the vendor's with its window of seconds (`use_memory`)."""
    modules = make(tmp_path, eager=2.5, delegating=2.0)
    seconds = 12
    pcm = a_voice(seconds, seed=6)
    results = {(1, 3): [BACKEND, 20, 21, 22, BACKEND_END], (6, 5): [BACKEND, 30, BACKEND_END]}
    ear = Ear(tmp_path)
    reference = Reference(**modules, venus=True, window=units)
    reference.prepare(BEFORE, reference_voice(), AFTER)
    said_units = []
    for k in range(seconds):
        for tenth in range(10):
            if (k, tenth) in results:
                said_units.append(reference.unit(None, told=results[k, tenth]))
        said_units.append(reference.unit(ear.second(pcm[k * 16000 : (k + 1) * 16000] / 32768)))
    # The window moved past both results' units.
    assert reference.dropped == seconds - units and len(reference.history) == units + len(results)

    events, _ = run(tmp_path, modules, pcm, results, told_most=5, units=units)
    assert said(events, "omni.text") == [token for ids, _, _ in said_units for token in ids]
    assert said(events, "speech.s3") == [code for _, codes, _ in said_units for code in codes or []]


@pytest.mark.gpu
def test_a_call_past_the_seconds_kept_says_through_graphs_what_it_says_without(tmp_path):
    """On a card the backbone's batches are captured graphs, whose rows' holes (`step.forgot`) are filled in
    where the graph reads them: a call that has forgotten seconds says what it says when every batch runs as
    it comes."""
    modules = make(tmp_path, eager=2.5, delegating=2.0)
    pcm = a_voice(9, seed=6)
    results = {(4, 3): [BACKEND, 20, 21, 22, BACKEND_END]}
    captured, _ = run(tmp_path, modules, pcm, results, told_most=5, units=2, device="cuda")
    eager, _ = run(tmp_path, modules, pcm, results, told_most=5, units=2, device="cuda", graphs=False)
    for stream in ("omni.text", "speech.s3"):
        assert said(captured, stream) == said(eager, stream)


@pytest.mark.model
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_keys_left_where_they_were_score_as_exactly_as_the_vendors_turned_back(dtype):
    """Realtime-Venus's loop turns the keys after a unit dropped back to where they now are, once for every unit
    that goes while they are kept, each turn rounded in the keys' dtype (`realign_rotary_suffix`).  trio leaves
    them where they were computed and turns the query instead, an hour of positions on, from the table no
    longer (`Llama.rotary`).  Set beside the score of a query and keys turned once, in float64, where they are
    among what is kept: trio's scores are as near it as the vendor's, or nearer, whatever the dtype.  Held to
    the vendor's own function, from the checkpoint."""
    import importlib.util

    from huggingface_hub import hf_hub_download

    from trio_engine.kernels import reference
    from trio_engine.models.llama import Llama

    path = hf_hub_download("inclusionAI/Realtime-Venus", "Realtime-Venus-Omni/utils.py")
    spec = importlib.util.spec_from_file_location("venus_utils", path)
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    theta, heads, d, unit, kept, prompt = 1e6, 8, 128, 97, 120, 300
    g = torch.Generator().manual_seed(3)
    keys, query = torch.randn(unit, heads, d, generator=g), torch.randn(1, heads, d, generator=g)
    inv = 1.0 / theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d)
    # The oldest unit kept, computed when the window was full, and every unit since forgotten after it; the
    # query, of the newest.  To the vendor: at prompt.. now, kept units on when computed; to trio, an hour's
    # units further on still.
    now = torch.arange(prompt, prompt + unit)
    asked = torch.tensor([prompt + (kept + 1) * unit])
    hour = 3600 * unit

    def exact(x, positions):
        a = positions.double()[:, None] * inv.double()[None, :]
        cos, sin = a.cos()[:, None], a.sin()[:, None]
        x1, x2 = x.double().chunk(2, dim=-1)
        return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)

    def scores(q, k):
        return torch.einsum("qhd,khd->hqk", q.double(), k.double())

    want = scores(exact(query, asked), exact(keys, now))
    table = torch.arange(40960, dtype=torch.float32)[:, None] * inv[None, :]
    ours = SimpleNamespace(cos=table.cos(), sin=table.sin(), inv=inv.double())

    def turned(x, positions):  # as trio turns a query or a key: the rope kernel's reference
        cos, sin = Llama.rotary(ours, positions)
        return reference.rope(x.to(dtype), x[:, :0].to(dtype), cos, sin)[0]

    mine = scores(turned(query, asked + hour), turned(keys, now + hour))
    # Computed kept units on, turned exactly and rounded once (nearer than transformers turns them), then turned
    # back a unit at a time.
    theirs = exact(keys, now + kept * unit).to(dtype).transpose(0, 1)[None]
    for k in range(kept, 0, -1):
        theirs = utils.realign_rotary_suffix(theirs, now + k * unit, now + (k - 1) * unit, theta, {})
    theirs = scores(exact(query, asked).to(dtype), theirs[0].transpose(0, 1))
    off = lambda got: (got - want).abs().mean().item()  # noqa: E731
    assert off(mine) <= off(theirs)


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


def test_a_result_goes_in_when_the_vendors_server_would_let_it_in():
    """The line tells the model a result when the vendor's model server would let one in (`append_prefill`):
    not while the model says a turn, nor before it has answered every whole second it was given and all it
    said is out; and once it is read, the model's answer to it holds the next back until a unit ends the turn,
    which a unit that ends it and then listens does not (`streaming_generate` says that one listened).  The
    unit that reads a result answers no second of the call, though its sound comes as any other's."""
    t = mo.Tokens(*range(1, 11))
    unit, unit_end, listen, speak, chunk_eos, turn_eos = t.unit, t.unit_end, t.listen, t.speak, t.chunk_eos, t.turn_eos
    read = Answers(t)
    assert read.quiet(0) and not read.quiet(10)  # a second given and not yet answered
    assert read.text([listen, unit_end, unit]) == [0]
    assert read.quiet(10) and read.quiet(19) and not read.quiet(20)
    assert read.text([speak, 42, chunk_eos, unit_end, unit]) == []  # second 1: a turn begins
    assert not read.quiet(20)
    assert read.text([42, turn_eos, chunk_eos, unit_end, unit]) == []  # second 2: it ends
    assert read.audio() == [1] and not read.quiet(30)  # its last sound is not out
    assert read.audio() == [2] and read.quiet(30)

    read.told()
    assert not read.quiet(30)  # one at a time
    assert read.text([listen, unit_end, unit]) == []  # the result's unit listens: no second, and no answer yet
    assert read.text([speak, 50, chunk_eos, unit_end, unit]) == []  # second 3: it answers
    assert read.text([speak, 51, turn_eos, listen, unit_end, unit]) == []  # second 4: ends it, and listens
    assert not read.quiet(50)  # to the vendor's server that unit listened: the answer is not over
    assert read.text([speak, 52, turn_eos, chunk_eos, unit_end, unit]) == []  # second 5
    assert [read.audio() for _ in range(3)] == [[3], [4], [5]]
    assert read.quiet(60)

    read.told()
    assert read.text([speak, 60, turn_eos, chunk_eos, unit_end, unit]) == []  # answered at once, and over
    assert read.audio() == [] and read.quiet(60)  # its sound is no second's


def test_a_question_is_answered_on_a_branch_of_what_the_call_recalls_as_the_vendors_loop_reads_it(tmp_path):
    """A call with its camera on every other second, longer than the seconds its backbone keeps and than those it
    remembers, told a result between two of them.  What it remembers of each second is what the vendor's loop
    gave the backbone of it; a result is no second.  A question recalls the seconds since the fourth frame from
    the end, the best of those before them with a frame, and the audio of the second after each (`Memory`), and
    is answered on a branch of them: the call's prompt, what was recalled in the order it came, the question as a
    unit of its own, and the seconds the call goes on with, heard by an ear that begins as the call's is.  What the branch says,
    and its speech decoder, are the vendor's loop's over the same positions (`Omni.branch`)."""
    modules = make(tmp_path, eager=2.5, delegating=2.0)
    seconds, tail, units = 16, 3, 4
    pcm = a_voice(seconds + tail, seed=7)
    views = {k: a_view(40, 24, seed=k) for k in range(0, seconds + tail, 2)}
    question, result = [20, 21, 22, 23], [BACKEND, 30, 31, BACKEND_END]
    engine, p, omni, speech, senses = served(tmp_path, told=8, units=units, remember=10.0)
    eye = Eye(tmp_path)

    def given(k: int) -> list:
        tenths = pcm[k * 16000 : (k + 1) * 16000].view(10, 1600)
        frame = mo.frame(views[k], senses.eye.scale, senses.eye.patch) if k in views else b""
        return [(("bytes", t.numpy().tobytes() + (frame if j == 0 else b"")), 1) for j, t in enumerate(tenths)]

    def opened(prompt: tuple, events: list) -> int:
        tokens, cond = prompt
        return engine.open(
            p,
            {"omni": ("tokens", tokens), "speech": ("tokens", [])},
            {"omni": {**omni.sampling, "temperature": 0.0}, "speech": {**speech.sampling, "temperature": 0.0}},
            conds={"omni": cond},
            on_event=events.append,
        )

    def drive():
        while engine.step():
            pass

    def second(reference: Reference, ear: Ear, k: int):
        seen = eye.frame(Image.fromarray(views[k])) if k in views else None
        return reference.unit(ear.second(pcm[k * 16000 : (k + 1) * 16000] / 32768), seen)

    prompt = omni.prompt(BEFORE, "TEST", AFTER)
    live: list = []
    call = opened(prompt, live)
    for k in range(seconds):
        if k == 3:
            engine.append(call, "told", [(("bytes", told(modules, result)), 1)])
            drive()
        engine.append(call, "mic", given(k))
        drive()

    reference, ear = Reference(**modules, venus=True, window=units), Ear(tmp_path)
    reference.prepare(BEFORE, reference_voice(), AFTER)
    expected = []
    for k in range(seconds):
        if k == 3:
            expected.append(reference.unit(None, told=result))
        expected.append(second(reference, ear, k))
    assert said(live, "omni.text") == [t for ids, _, _ in expected for t in ids]

    # What it remembers of each second it keeps is what the vendor's loop gave the backbone of it.
    memory = omni.memories[call]
    kept = [*memory.archive, *memory.hot]
    assert [s.unit for s in kept] == list(range(6, seconds)), "ten seconds of sixteen, and a result is no second"
    embed = modules["llm"].model.embed_tokens.weight.detach()
    for s in kept:
        rows, at = [], 0
        for t in s.ready().tokens:
            rows.append(embed[t] if t >= 0 else s.vectors[at].float())
            at += t < 0
        torch.testing.assert_close(torch.stack(rows), reference.recorded[s.unit][0], atol=1e-4, rtol=1e-4)

    # The frames since the fourth from the end are 8 on; of those before, 6 is the only one with a frame, and the
    # audio of 7, the second after it, comes with it.
    pieces = omni.recall(call, question)
    assert [piece.unit for piece in pieces] == [6, AUDIO_ONLY + 7, *range(8, seconds)]

    branch: list = []
    b = opened(omni.branch(prompt[0], "TEST", pieces), branch)
    senses.fork(b, call)
    engine.append(b, "told", [(("bytes", told(modules, question)), 1)])
    drive()
    for k in range(seconds, seconds + tail):
        engine.append(b, "mic", given(k))
        engine.append(call, "mic", given(k))
        drive()
    for session in (b, call):
        for stream in ("mic", "told"):
            engine.close(session, stream)
    drive()
    assert branch[-1] == ("finished", b) and live[-1] == ("finished", call) and len(engine) == 0
    assert set(omni.voices) == {"TEST"}, "a branch's vectors go with it"

    again = Reference(**modules, venus=True)
    again.prepare(BEFORE, reference_voice(), AFTER)
    for piece in pieces:
        vectors, audio = reference.recorded[piece.unit % AUDIO_ONLY]
        again.feed(vectors if piece.unit < AUDIO_ONLY else vectors[audio])
    answer, ear = [again.unit(None, told=question)], copy.deepcopy(ear)
    answer += [second(again, ear, k) for k in range(seconds, seconds + tail)]
    assert said(branch, "omni.text") == [t for ids, _, _ in answer for t in ids]
    assert said(branch, "speech.s3") == [c for _, codes, _ in answer for c in codes or []]
