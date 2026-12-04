"""The Rust scheduler driven from Python with a fake model."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest
from trio_engine._core import PyScheduler

from trio_engine.recipe import START
from trio_engine.stepper import Manifest

MB = 1 << 20
KNOBS = START.knobs("any")  # the knobs a model starts from: these tests are of the core, not of a recipe


def lm_scheduler(max_num_batched_tokens=64):
    s = PyScheduler(8 * MB, 2 * MB)
    kv = s.page_class("kv", 512 * 1024)
    lm = Manifest(
        name="lm",
        autoregressive=True,
        max_num_batched_tokens=max_num_batched_tokens,
        max_batch_size=8,
        kv_page_bytes=512 * 1024,
        tokens_per_page=4,
        state_bytes_per_token=1000,
    )
    s.register(lm, KNOBS, kv_class=kv)
    return s, kv


LM_PLAN = {
    "nodes": [{"name": "lm", "stepper": "lm", "outputs": ["lm.text"]}],
    "streams": [{"name": "lm.text"}],
    "outputs": ["lm.text"],
}


def run(s, token, max_ticks=50):
    """Tick until nothing batches: an autoregressive step samples `token`, a window makes two positions."""
    events = []
    for _ in range(max_ticks):
        batches = s.schedule(0)
        if not batches:
            break
        for l in batches:
            outs = []
            for r in l.steps:
                if r.kind == "autoregressive":
                    outs.append(token if r.sample else None)
                else:
                    assert r.kind == "window"
                    outs.append([(("bytes", b"\0\0"), 2)])
            s.complete(l.id, outs, 0.001)
        events.extend(s.events())
    return events


def test_generation_round_trip():
    s, kv = lm_scheduler(max_num_batched_tokens=5)
    s.open(1, LM_PLAN, {"lm": ("tokens", [1, 2, 3, 4, 5, 6, 7])}, {"lm": {"max_new": 3, "eos": [-1]}})
    batches = s.schedule(0)
    assert len(batches) == 1
    (step,) = batches[0].steps
    assert (step.kind, step.tokens, step.start, step.sample) == ("autoregressive", [1, 2, 3, 4, 5], 0, False)
    assert len(step.pages) == 2
    assert step.sampling["max_new"] == 3
    s.complete(batches[0].id, [None], 0.001)
    events = run(s, 9)
    outputs = [e for e in events if e[0] == "output"]
    assert len(outputs) == 3
    assert outputs[0] == ("output", 1, "lm.text", 0, 1, ("tokens", [9]))
    first = outputs[0]
    assert (first.kind, first.session, first.stream, first.pos, first.len, first.data) == (
        "output",
        1,
        "lm.text",
        0,
        1,
        [9],
    )
    assert events[-1] == ("finished", 1)
    assert len(s) == 0
    assert s.available(kv) == 16 - 2


def test_map_pipeline_and_truncate():
    s, _ = lm_scheduler()
    codec = Manifest(
        name="codec", stride=2, lookback=2, period=0.01, budget=0.005, max_num_batched_tokens=64, max_batch_size=8
    )
    s.register(codec, KNOBS)
    pipeline = {
        "nodes": [
            {"name": "lm", "stepper": "lm", "outputs": ["lm.text"]},
            {"name": "codec", "stepper": "codec", "inputs": ["lm.text"], "outputs": ["codec.audio"]},
        ],
        "streams": [{"name": "lm.text"}, {"name": "codec.audio"}],
        "outputs": ["codec.audio"],
    }
    s.open(1, pipeline, {"lm": ("tokens", [1, 2, 3])}, {"lm": {"max_new": 6, "eos": []}}, {"codec.audio": (0, 1.0, 0)})
    events = run(s, 5)
    outputs = [e for e in events if e[0] == "output"]
    assert [o[3] for o in outputs] == [0, 2, 4]
    assert events[-1] == ("finished", 1)

    s.open(2, pipeline, {"lm": ("tokens", [1, 2, 3])}, {"lm": {"max_new": 8, "eos": []}})
    for _ in range(4):
        for l in s.schedule(0):
            s.complete(l.id, [5 if r.kind == "autoregressive" else [(("bytes", b"\0\0"), 2)] for r in l.steps], 0.001)
    s.events()
    s.truncate(2, "lm.text", 1)
    (batch,) = s.schedule(0)
    (row,) = batch.steps
    assert row.kind == "autoregressive" and row.start + len(row.tokens) == 4


def test_diffusion_node():
    s = PyScheduler(8 * MB, 2 * MB)
    latent = s.page_class("latent", MB)
    dit = Manifest(name="dit", num_inference_steps=3, state_pages=(MB, 2), max_num_batched_tokens=8, max_batch_size=8)
    s.register(dit, KNOBS, state_class=latent)
    pipeline = {
        "nodes": [{"name": "dit", "stepper": "dit", "outputs": ["dit.latents"]}],
        "streams": [{"name": "dit.latents"}],
        "outputs": ["dit.latents"],
    }
    s.open(1, pipeline, {"dit": ("tokens", [207])})
    steps = []
    for _ in range(5):
        batches = s.schedule(0)
        if not batches:
            break
        for l in batches:
            (r,) = l.steps
            assert r.kind == "denoise" and r.cond == ("tokens", [207]) and len(r.pages) == 2
            steps.append(r.denoise_step)
            s.complete(l.id, [[(("bytes", b"\1"), 1)] if r.denoise_step + 1 == r.num_inference_steps else None], 0.001)
    assert steps == [0, 1, 2]
    assert s.events()[-1] == ("finished", 1)
    assert s.available(latent) == 8


def test_bad_pipeline_is_rejected():
    s, _ = lm_scheduler()
    a = {"name": "a", "stepper": "lm", "inputs": ["b.out"], "outputs": ["a.out"]}
    b = {"name": "b", "stepper": "lm", "inputs": ["a.out"], "outputs": ["b.out"]}
    with pytest.raises(ValueError, match="cycle"):
        s.open(1, {"nodes": [a, b], "streams": [{"name": "a.out"}, {"name": "b.out"}]}, {})
    with pytest.raises(KeyError, match="no stream"):
        s.open(1, {"nodes": [a], "streams": [{"name": "a.out"}]}, {})
    with pytest.raises(KeyError, match="no node"):
        s.open(1, LM_PLAN, {"talker": ("tokens", [1])})


def test_a_stepper_advances_one_way():
    """The binding reads a manifest by its fields' names, off whatever object says them, and holds what it reads
    to the one rule itself: a manifest that says no way to advance, or two, is refused here too."""
    s, _ = lm_scheduler()
    said = asdict(Manifest(name="x", stride=1))
    for bad in (
        {"stride": 0},
        {"autoregressive": True, "stride": 2},
        {"stride": 0, "num_inference_steps": 3, "lookback": 1},
        {"stride": 2, "first": 3},
    ):
        with pytest.raises(ValueError):
            s.register(SimpleNamespace(**{**said, **bad}), KNOBS)
    with pytest.raises(AttributeError):
        s.register(SimpleNamespace(name="x"), KNOBS)  # what says less than a manifest is no manifest


def test_a_clock_on_a_session_that_is_not_open_is_refused():
    s, _ = lm_scheduler()
    s.open(1, LM_PLAN, {"lm": ("tokens", [1])})
    with pytest.raises(ValueError, match="unknown session"):
        s.clock(9, "lm.text", (0, 1.0, 0))
