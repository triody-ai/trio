"""Decode through CUDA graphs gives the same tokens as eager.  Needs a CUDA device."""

import pytest
import torch

from support.llama import hf_generate, make
from trio_engine import pipeline
from trio_engine.engine import Engine
from trio_engine.models.llama import Llama
from trio_engine.recipe import START

pytestmark = pytest.mark.gpu
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

MB = 1 << 20


def generate(path, prompts, n, graphs: bool, prefill: bool | None = None):
    """`graphs`: decode from graphs; `prefill`: prompts from graphs (by default as `graphs`)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    engine = Engine(START, "cuda", memory=64 * MB)
    lm = Llama(str(path), dtype=torch.float32, tokens_per_page=16, max_batch_size=8)
    engine.add(lm)
    assert lm.graphs is not None and lm.graphs.graphs, "no decode graph was captured"
    assert lm.prefill is not None and lm.prefill.graphs, "no prefill graph was captured"
    if not graphs:
        lm.graphs = None
    if not (graphs if prefill is None else prefill):
        lm.prefill = None
    results = []
    for p in prompts:
        acc = []
        engine.open(
            pipeline.llm("lm"),
            {"lm": ("tokens", p)},
            {"lm": {"max_new": n, "eos": [], "temperature": 0.0}},
            on_event=acc.append,
        )
        results.append(acc)
    while engine.step():
        pass
    return [[e[5][1][0] for e in acc if e[0] == "output"] for acc in results]


PROMPTS = [[5, 17, 42, 9, 77, 3, 100, 11, 12], [1, 2, 3], [90, 91, 92, 93, 94, 95]]


@pytest.mark.parametrize("decode, prefill", [(True, False), (False, True), (True, True)])
def test_graphs_match_eager(tmp_path, decode, prefill):
    """Decode graphs, prefill graphs (which take any batch that fits, decode rows too), both: the eager run's tokens."""
    make("qwen2", tmp_path)
    eager = generate(tmp_path, PROMPTS, 20, graphs=False, prefill=False)
    assert generate(tmp_path, PROMPTS, 20, graphs=decode, prefill=prefill) == eager


def test_llama_on_cuda_matches_transformers(tmp_path):
    """The stepper on CUDA with the kernels it selects there and no graph: transformers' tokens."""
    model = make("qwen2", tmp_path)
    assert generate(tmp_path, PROMPTS, 20, graphs=False, prefill=False) == [hf_generate(model, p, 20) for p in PROMPTS]


def test_graph_decode_with_moe_experts(tmp_path):
    make("qwen3_moe", tmp_path)
    prompts = [[5, 17, 42, 9, 77, 3, 100, 11, 12], [1, 2, 3]]
    assert generate(tmp_path, prompts, 12, graphs=True) == generate(tmp_path, prompts, 12, graphs=False)
