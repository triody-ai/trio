"""Steppers in worker processes (Engine(processes=True)) on CPU: the same answers as in this process, and failures
that say where and why."""

import os

import pytest
import torch

from omni import plan
from omni.engine import Engine
from omni.models.llama import Llama
from omni.stepper import Binding, Manifest, Stepper

from test_llama import hf_generate, make

MB = 1 << 20


class Echo(Stepper):
    """Autoregressive: the next token is the last one plus one; `how` makes its step misbehave."""

    manifest = Manifest(name="echo", autoregressive=True, max_tokens=8, max_rows=4, kv=(1024, 4))

    def __init__(self, how: str = ""):
        self.how = how

    def bind(self, b: Binding) -> None:
        self.binding = b

    def step(self, rows):
        if self.how == "raise" and any(r.tokens[0] == 13 for r in rows):
            raise ValueError("thirteen")
        if self.how == "ask":
            self.binding.arena.core.alloc(self.binding.kv_class, 1)
        if self.how == "die":
            os._exit(3)
        return [r.tokens[-1] + 1 if r.sample else None for r in rows]


def run(engine, prompt, n=3, node="echo"):
    events = []
    engine.submit(plan.llm(node), {node: ("tokens", prompt)}, {node: {"max_new": n, "eos": [], "temperature": 0.0}},
                  on_event=events.append)
    while engine.step():
        pass
    return [e[5][1][0] for e in events if e[0] == "output"], events[-1]


def test_a_model_in_a_worker_answers_as_it_does_here(tmp_path):
    model = make("qwen3", tmp_path)
    prompt = [5, 17, 42, 9, 77, 3, 100]
    with Engine("cpu", memory=32 * MB, processes=True) as engine:
        free = engine.core.free_chunks()
        engine.add(Llama(str(tmp_path), dtype=torch.float32, tokens_per_page=4))
        assert engine.core.free_chunks() < free, "the worker's weights are the scheduler's to account"
        tokens, last = run(engine, prompt, 8, "lm")
    assert last[0] == "finished"
    assert tokens == hf_generate(model, prompt, 8)


def test_a_failed_step_fails_its_request_and_says_where():
    with Engine("cpu", memory=8 * MB, processes=True) as engine:
        engine.add(Echo("raise"))
        _, last = run(engine, [13, 1])
        assert last[0] == "failed" and "thirteen" in last[2] and "(on cpu)" in last[2]
        tokens, last = run(engine, [1, 2])  # the engine goes on
        assert tokens == [3, 4, 5] and last[0] == "finished"


def test_a_step_never_asks_the_scheduler():
    with Engine("cpu", memory=8 * MB, processes=True) as engine:
        engine.add(Echo("ask"))
        _, last = run(engine, [1, 2])
        assert last[0] == "failed" and "a step never asks the scheduler" in last[2]


def test_a_dead_worker_stops_the_engine_and_says_which():
    with Engine("cpu", memory=8 * MB, processes=True) as engine:
        engine.add(Echo("die"))
        with pytest.raises(RuntimeError, match="the worker on cpu died"):
            run(engine, [1, 2])
