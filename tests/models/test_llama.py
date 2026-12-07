"""The Llama stepper against transformers on tiny random models."""

import pytest
import torch

from support.llama import hf_generate, make
from trio_engine import pipeline
from trio_engine.engine import Engine
from trio_engine.models.llama import Llama
from trio_engine.recipe import START

transformers = pytest.importorskip("transformers")

MB = 1 << 20


def trio_generate(path, prompts, n, max_num_batched_tokens=64, tokens_per_page=4):
    engine = Engine(START, "cpu", memory=32 * MB)
    engine.add(
        Llama(
            str(path),
            dtype=torch.float32,
            tokens_per_page=tokens_per_page,
            max_num_batched_tokens=max_num_batched_tokens,
        )
    )
    accs = []
    for p in prompts:
        acc = []
        engine.open(
            pipeline.llm("lm"),
            {"lm": ("tokens", p)},
            {"lm": {"max_new": n, "eos": [], "temperature": 0.0}},
            on_event=acc.append,
        )
        accs.append(acc)
    while engine.step():
        pass
    return [[e[5][1][0] for e in acc if e[0] == "output"] for acc in accs]


def test_a_session_that_names_a_seed_draws_what_any_session_of_that_seed_draws(tmp_path):
    """What a session samples is its own, a function of the session and the position; a session that names a seed
    samples as every session of that seed does, whichever session it is and whoever shares its batches."""
    make("llama", tmp_path)
    engine = Engine(START, "cpu", memory=32 * MB)
    engine.add(Llama(str(tmp_path), dtype=torch.float32))
    said = []
    for seed in (7, 7, 8, None, None):
        said.append([])
        engine.open(
            pipeline.llm("lm"),
            {"lm": ("tokens", [5, 17, 42, 9])},
            {"lm": {"max_new": 12, "eos": [], "temperature": 1.0, **({} if seed is None else {"seed": seed})}},
            on_event=said[-1].append,
        )
    while engine.step():
        pass
    seven, again, eight, own, another = ([e.data[0] for e in events if e.kind == "output"] for events in said)
    assert seven == again and len(seven) == 12
    assert len({tuple(tokens) for tokens in (seven, eight, own, another)}) == 4


@pytest.mark.parametrize("kind", ["llama", "llama3", "qwen2", "qwen3", "qwen3_moe", "qwen3_vl"])
def test_matches_transformers(kind, tmp_path):
    model = make(kind, tmp_path)
    prompt = [5, 17, 42, 9, 77, 3, 100]
    assert trio_generate(tmp_path, [prompt], 8) == [hf_generate(model, prompt, 8)]


def test_batching_and_chunked_prefill_do_not_change_results(tmp_path):
    model = make("llama", tmp_path)
    prompts = [[5, 17, 42, 9, 77, 3, 100, 11, 12], [1, 2, 3], [90, 91, 92, 93, 94, 95]]
    expected = [hf_generate(model, p, 6) for p in prompts]
    assert trio_generate(tmp_path, prompts, 6) == expected
    assert trio_generate(tmp_path, prompts, 6, max_num_batched_tokens=5) == expected
