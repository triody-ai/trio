"""The Qwen3.5 stepper against transformers on a tiny random hybrid model."""

import pytest
import torch

from support.llama import hf_generate
from trio_engine import pipeline
from trio_engine.engine import Engine
from trio_engine.models.qwen35 import Qwen35
from trio_engine.recipe import START

transformers = pytest.importorskip("transformers")

MB = 1 << 20


def make(path):
    torch.manual_seed(0)
    cfg = transformers.Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        tie_word_embeddings=False,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        full_attention_interval=4,
        attn_output_gate=True,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
    )
    model = transformers.Qwen3_5ForCausalLM(cfg).eval()
    # Random A_log can be anything; keep the decay in a sane range as training would.
    with torch.no_grad():
        for layer in model.model.layers:
            if hasattr(layer, "linear_attn"):
                layer.linear_attn.A_log.uniform_(-2, 1)
    model.save_pretrained(path, safe_serialization=True)
    return model


def trio_generate(path, prompts, n, max_num_batched_tokens=64):
    engine = Engine(START, "cpu", memory=32 * MB)
    lm = Qwen35(str(path), dtype=torch.float32, tokens_per_page=4, max_num_batched_tokens=max_num_batched_tokens)
    engine.add(lm)
    assert lm.cfg.layer_types == ("linear_attention",) * 3 + ("full_attention",)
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


def test_matches_transformers(tmp_path):
    model = make(tmp_path)
    prompts = [[5, 17, 42, 9, 77, 3, 100, 11, 12], [1, 2, 3], [90, 91, 92, 93, 94, 95, 96]]
    expected = [hf_generate(model, p, 8) for p in prompts]
    assert trio_generate(tmp_path, prompts, 8) == expected
    # Chunked prefill carries the recurrent state across chunks.
    assert trio_generate(tmp_path, prompts, 8, max_num_batched_tokens=4) == expected
