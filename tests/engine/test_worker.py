"""Steppers in worker processes (Engine(START, processes=True)) on CPU: the same answers as in this process, and failures
that say where and why."""

import os

import pytest
import torch

from support.llama import make
from trio_engine import pipeline
from trio_engine.engine import Engine
from trio_engine.models.llama import Llama
from trio_engine.recipe import START
from trio_engine.stepper import Binding, Manifest, Stepper

MB = 1 << 20


class Echo(Stepper):
    """Autoregressive: the next token is the last one plus one; `how` makes its step misbehave."""

    manifest = Manifest(
        name="echo",
        autoregressive=True,
        max_num_batched_tokens=8,
        max_batch_size=4,
        kv_page_bytes=1024,
        tokens_per_page=4,
    )

    def __init__(self, how: str = ""):
        self.how = how

    def bind(self, b: Binding) -> None:
        if self.how == "die binding":
            os._exit(4)
        self.binding = b

    def step(self, steps):
        if self.how == "raise" and any(r.tokens[0] == 13 for r in steps):
            raise ValueError("thirteen")
        if self.how == "ask":
            self.binding.arena.core.alloc(self.binding.kv_class, 1)
        if self.how == "die":
            os._exit(3)
        return [r.tokens[-1] + 1 if r.sample else None for r in steps]


class Ranks(Stepper):
    """Autoregressive on a group: every device gives (its rank + 1) times the last token, the leader sums them.
    On two devices each token is three times the last; `fail` makes the last device fail its step."""

    manifest = Manifest(
        name="ranks",
        autoregressive=True,
        max_num_batched_tokens=8,
        max_batch_size=4,
        kv_page_bytes=1024,
        tokens_per_page=4,
        parallel="sequence",
    )

    def __init__(self, fail: bool = False):
        self.fail = fail
        #: A tensor in the stepper's description: it reaches every worker of the group, by value.
        self.weights = torch.arange(1, 9)

    def bind(self, b: Binding) -> None:
        self.group = b.group

    def step(self, steps):
        g = self.group
        if self.fail and g.rank == g.size - 1:
            raise ValueError("the last device fails")
        mine = torch.tensor([[int(self.weights[g.rank]) * r.tokens[-1] for r in steps]])
        every = g.gather(mine, [1] * g.size)
        return [int(every[:, i].sum()) if r.sample else None for i, r in enumerate(steps)] if g.leader else None


def run(engine, prompt, n=3, node="echo"):
    events = []
    engine.open(
        pipeline.llm(node),
        {node: ("tokens", prompt)},
        {node: {"max_new": n, "eos": [], "temperature": 0.0}},
        on_event=events.append,
    )
    while engine.step():
        pass
    return [e[5][1][0] for e in events if e[0] == "output"], events[-1]


def test_a_model_in_a_worker_answers_as_it_does_here(tmp_path):
    make("qwen3", tmp_path)
    prompt = [5, 17, 42, 9, 77, 3, 100]
    here = Engine(START, "cpu", memory=32 * MB)
    here.add(Llama(str(tmp_path), dtype=torch.float32, tokens_per_page=4))
    with Engine(START, "cpu", memory=32 * MB, processes=True) as engine:
        _, free = engine.counts()["devices"]["cpu"]
        engine.add(Llama(str(tmp_path), dtype=torch.float32, tokens_per_page=4))
        assert engine.counts()["devices"]["cpu"][1] < free, "the worker's weights are the scheduler's to account"
        tokens, last = run(engine, prompt, 8, "lm")
    assert last[0] == "finished"
    assert tokens == run(here, prompt, 8, "lm")[0]


def test_a_failed_step_fails_its_request_and_says_where():
    with Engine(START, "cpu", memory=8 * MB, processes=True) as engine:
        engine.add(Echo("raise"))
        _, last = run(engine, [13, 1])
        assert last[0] == "failed" and "thirteen" in last[2] and "(on cpu)" in last[2]
        tokens, last = run(engine, [1, 2])  # the engine goes on
        assert tokens == [3, 4, 5] and last[0] == "finished"


def test_a_step_never_asks_the_scheduler():
    with Engine(START, "cpu", memory=8 * MB, processes=True) as engine:
        engine.add(Echo("ask"))
        _, last = run(engine, [1, 2])
        assert last[0] == "failed" and "a step never asks the scheduler" in last[2]


def test_a_dead_worker_stops_the_engine_and_says_which():
    with Engine(START, "cpu", memory=8 * MB, processes=True) as engine:
        engine.add(Echo("die"))
        with pytest.raises(RuntimeError, match="the worker on cpu died"):
            run(engine, [1, 2])


def test_a_stepper_on_a_group_is_one_rank_s_program_and_its_leader_reports():
    with Engine(START, "cpu,cpu", memory=8 * MB, processes=True) as engine:
        engine.add(Ranks(), device=(0, 1))
        assert (
            engine.explain(pipeline.llm("ranks"))
            == "ranks    autoregressive, sequence over cpu,cpu  -> ranks.text\noutputs  ranks.text"
        )
        tokens, last = run(engine, [1, 2], 3, "ranks")
    assert tokens == [6, 18, 54] and last[0] == "finished"


def test_a_group_needs_a_stepper_that_splits_and_workers_to_run_on():
    with pytest.raises(ValueError, match="does not say how to split"):
        Engine(START, "cpu,cpu", memory=8 * MB).add(Echo(), device=(0, 1))
    with pytest.raises(ValueError, match="runs in worker processes"):
        Engine(START, "cpu,cpu", memory=8 * MB).add(Ranks(), device=(0, 1))


def test_a_device_of_a_group_that_fails_stops_the_engine():
    """The other devices may be waiting for it in a collective: no session can go on."""
    with Engine(START, "cpu,cpu", memory=8 * MB, processes=True) as engine:
        engine.add(Ranks(fail=True), device=(0, 1))
        with pytest.raises(RuntimeError, match="ranks failed: ValueError: the last device fails"):
            run(engine, [1, 2], 3, "ranks")


def test_a_worker_that_dies_binding_fails_the_add():
    with Engine(START, "cpu", memory=8 * MB, processes=True) as engine:
        with pytest.raises(RuntimeError, match="the worker on cpu died"):
            engine.add(Echo("die binding"))
