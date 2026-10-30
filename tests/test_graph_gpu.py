"""Decode through CUDA graphs gives the same tokens as eager.  Needs a CUDA device."""

import pytest
import torch

from omni import plan
from omni.engine import Engine
from omni.models.llama import Llama

from test_llama import hf_generate, make

pytestmark = pytest.mark.gpu
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

MB = 1 << 20


def generate(path, prompts, n, graphs: bool):
    torch.backends.cuda.matmul.allow_tf32 = False
    engine = Engine("cuda", memory=64 * MB)
    lm = Llama(str(path), dtype=torch.float32, tokens_per_page=16, max_rows=8)
    engine.add(lm)
    assert lm.graphs is not None and set(lm.graphs.graphs) == {1, 2, 4, 8}
    if not graphs:
        lm.graphs = None
    results = []
    for p in prompts:
        acc = []
        engine.submit(plan.llm("lm"), {0: ("tokens", p)}, {0: {"max_new": n, "eos": [], "temperature": 0.0}}, on_event=acc.append)
        results.append(acc)
    while engine.step():
        pass
    return [[e[5][1][0] for e in acc if e[0] == "output"] for acc in results]


def test_graph_decode_matches_eager_and_transformers(tmp_path):
    model = make("qwen2", tmp_path)
    prompts = [[5, 17, 42, 9, 77, 3, 100, 11, 12], [1, 2, 3], [90, 91, 92, 93, 94, 95]]
    with_graphs = generate(tmp_path, prompts, 20, graphs=True)
    assert with_graphs == generate(tmp_path, prompts, 20, graphs=False)
    assert with_graphs == [hf_generate(model, p, 20) for p in prompts]


def test_graph_decode_with_moe_experts(tmp_path):
    model = make("qwen3_moe", tmp_path)
    prompts = [[5, 17, 42, 9, 77, 3, 100, 11, 12], [1, 2, 3]]
    with_graphs = generate(tmp_path, prompts, 12, graphs=True)
    assert with_graphs == generate(tmp_path, prompts, 12, graphs=False)
    assert with_graphs == [hf_generate(model, p, 12) for p in prompts]
