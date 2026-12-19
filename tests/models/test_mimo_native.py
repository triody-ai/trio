"""MiMo-V2.6-Flash-RL decoder on the same pages as the other Trio decoders."""

import json

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from trio_engine import pipeline
from trio_engine.engine import Engine
from trio_engine.models.mimo_native import MiMo, _weights
from trio_engine.recipe import START
from trio_engine.stepper import Manifest, Stepper

PROMPTS = [[3, 18, 27, 7, 16, 38, 9, 21, 2, 4], [16, 9], [1, 13, 19, 14, 6, 20]]


def checkpoint(path, packed=False, *, release_heads=False):
    """A tiny three-layer hybrid with the same tensor names and mixed storage as the release."""
    d, v = (192, 128) if release_heads else (16, 8)
    config = dict(
        model_type="mimo_v2",
        hidden_size=64,
        vocab_size=53,
        max_position_embeddings=256,
        eos_token_id=52,
        num_hidden_layers=3,
        layernorm_epsilon=1e-6,
        attention_projection_layout="fused_qkv",
        num_attention_heads=8,
        num_key_value_heads=4 if packed else 1,
        head_dim=d,
        v_head_dim=v,
        swa_num_key_value_heads=8 if packed else 2,
        swa_num_attention_heads=8,
        swa_head_dim=d,
        swa_v_head_dim=v,
        add_swa_attention_sink_bias=True,
        hybrid_layer_pattern=[0, 1, 0],
        attention_value_scale=0.707,
        sliding_window=128 if release_heads else 4,
        rope_theta=10000000.0,
        swa_rope_theta=10000.0,
        partial_rotary_factor=0.334 if release_heads else 0.5,
        moe_layer_freq=[0, 1, 1],
        n_routed_experts=4,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        num_experts_per_tok=2,
        intermediate_size=128,
        moe_intermediate_size=64,
    )
    rng = np.random.default_rng(171)
    weights = {}
    expected = {}

    def store(name, value):
        weights[name] = expected[name] = value

    def noise(*shape):
        return torch.tensor(rng.standard_normal(shape), dtype=torch.float32)

    def projection(name, n, k, parts=None):
        if not packed:
            store(name + ".weight", noise(n, k) / 8)
        elif "experts" in name:
            codes = rng.integers(16, size=(n, k), dtype=np.uint8)
            powers = rng.integers(-7, -3, size=(n, k // 32))
            weights[name + ".weight"] = torch.from_numpy(codes[:, ::2] + 16 * codes[:, 1::2])
            weights[name + ".weight_scale"] = torch.from_numpy((powers + 127).astype(np.uint8))
            lut = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
            expected[name + ".weight"] = torch.tensor(
                np.ldexp(lut[codes], powers.repeat(32, axis=1)), dtype=torch.float32
            )
        else:
            shards = config["num_key_value_heads"] if parts else 1
            size = n // shards
            scales = noise(shards * ((size + 127) // 128), (k + 127) // 128).abs() + 1
            fp8 = (noise(n, k) / 12).to(torch.float8_e4m3fn)
            weights[name + ".weight_scale_inv"] = scales
            weights[name + ".weight"] = fp8
            rows = []
            for block, scale in zip(fp8.float().chunk(shards), scales.chunk(shards), strict=True):
                y = block * scale.repeat_interleave(128, 0).repeat_interleave(128, 1)[:size, :k]
                rows.append(y.split(parts) if parts else (y,))
            expected[name + ".weight"] = torch.cat([torch.cat(group) for group in zip(*rows, strict=True)])

    for name in ("model.embed_tokens", "lm_head"):
        store(name + ".weight", noise(53, 64) / 8)
    store("model.norm.weight", torch.ones(64))
    for i, local in enumerate(config["hybrid_layer_pattern"]):
        layer = f"model.layers.{i}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            store(layer + norm + ".weight", 1 + noise(64) / 8)
        groups = config["num_key_value_heads"]
        kv = config["swa_num_key_value_heads"] if local else groups
        parts = (8 * d // groups, d * kv // groups, v * kv // groups)
        projection(layer + "self_attn.qkv_proj", groups * sum(parts), 64, parts)
        store(layer + "self_attn.o_proj.weight", noise(64, 8 * v) / (8 * v) ** 0.5)
        if i == 1:
            store(layer + "self_attn.attention_sink_bias", noise(8))
        if i:
            store(layer + "mlp.gate.weight", noise(4, 64) / 8)
            store(layer + "mlp.gate.e_score_correction_bias", noise(4) / 4)
        middle = 64 if i else 128
        for expert in range(4 if i else 1):
            mlp = layer + ("mlp." if not i else f"mlp.experts.{expert}.")
            projection(mlp + "gate_proj", middle, 64)
            projection(mlp + "up_proj", middle, 64)
            projection(mlp + "down_proj", 64, middle)

    if packed:
        config["quantization_config"] = dict(
            quant_method="fp8", store_dtype="mxfp4", mxfp4_block_size=32, weight_block_size=[128, 128]
        )
    (path / "config.json").write_text(json.dumps(config))
    save_file(weights, path / "model.safetensors")
    return config, expected


def run(path, budget, prompts, logits=None):
    class Capture(MiMo):
        def forward(self, batch, feeds):
            output = super().forward(batch, feeds)
            if logits is not None and output is not None:
                logits.append(output)
            return output

    with Engine(START, "cpu", memory=32 << 20) as engine:
        lm = Capture(path, budget, tokens_per_page=3)
        engine.add(lm)
        records = []
        for prompt in prompts:
            records.append([])
            engine.open(
                pipeline.llm("lm"),
                {"lm": ("tokens", prompt)},
                {"lm": {"temperature": 0.0, "max_new": 6, "eos": []}},
                on_event=records[-1].append,
            )
        while engine.step():
            pass
        return [[e.data[0] for e in record if e.kind == "output"] for record in records]


@pytest.mark.parametrize("packed", [False, True])
def test_mimo_matches_vendor(tmp_path, packed):
    # The published MiMoV2ForCausalLM at 9ab15d2b, eager, on the expected tensors above.
    checkpoint(tmp_path, packed)
    expected = (
        [[42, 6, 6, 6, 16, 52], [44, 35, 42, 6, 12, 42], [18, 22, 3, 17, 37, 22]]
        if packed
        else [[45, 5, 5, 5, 5, 47], [5, 50, 50, 50, 1, 1], [5, 18, 9, 9, 9, 26]]
    )
    assert run(tmp_path, 64, PROMPTS) == expected
    assert run(tmp_path, 3, PROMPTS) == expected
    first = (
        [0.0248027, 1.2300937, 0.2608981, 0.728323, 0.1226953, -1.3769568]
        if packed
        else [-0.9520935, -1.2974527, 0.0532068, -1.708473, -0.1948212, 1.0896112]
    )
    trace = []
    run(tmp_path, 3, PROMPTS[:1], trace)
    torch.testing.assert_close(trace[0][0, :6], torch.tensor(first), atol=2e-5, rtol=2e-5)


def test_mixed_storage_and_plain_weights_give_the_same_logits(tmp_path):
    """The loader must restart FP8 scales per shard, then deinterleave Q/K/V before RoPE."""
    config, plain = checkpoint(tmp_path, packed=True)
    packed_logits, plain_logits = [], []
    run(tmp_path, 64, PROMPTS, packed_logits)
    config.pop("quantization_config")
    (tmp_path / "config.json").write_text(json.dumps(config))
    save_file(plain, tmp_path / "model.safetensors")
    run(tmp_path, 64, PROMPTS, plain_logits)
    torch.testing.assert_close(torch.cat(packed_logits), torch.cat(plain_logits))


def test_release_layout_without_allocating_weights(tmp_path):
    """Shapes from model_pp0_ep0_shard0 of 9ab15d2b, including the extra two full-attention scales."""
    config, _ = checkpoint(tmp_path, packed=True)
    config.update(
        num_hidden_layers=48,
        hidden_size=4096,
        vocab_size=152576,
        hybrid_layer_pattern=[int(i not in (0, 5, 11, 17, 23, 29, 35, 41, 47)) for i in range(48)],
        sliding_window=128,
        partial_rotary_factor=0.334,
        num_attention_heads=64,
        head_dim=192,
        v_head_dim=128,
        swa_num_attention_heads=64,
        swa_head_dim=192,
        swa_v_head_dim=128,
        intermediate_size=16384,
        moe_intermediate_size=2048,
        moe_layer_freq=[0] + [1] * 47,
        n_routed_experts=256,
        num_experts_per_tok=8,
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    lm = MiMo(tmp_path, dtype=torch.bfloat16)
    assert lm.manifest.state_bytes_per_token == 222720
    assert lm.specs[0].rotary == lm.specs[1].rotary == 64
    shape = {k: size for k, size, _ in _weights(config, lm.specs[:2], lm.dtype)}
    assert shape["model.layers.0.self_attn.qkv_proj.weight"] == (13568, 4096)
    assert shape["model.layers.0.self_attn.qkv_proj.weight_scale_inv"] == (108, 32)
    assert shape["model.layers.1.self_attn.qkv_proj.weight"] == (14848, 4096)
    assert shape["model.layers.1.self_attn.qkv_proj.weight_scale_inv"] == (116, 32)
    assert shape["model.layers.1.mlp.experts.0.down_proj.weight"] == (4096, 1024)
    assert shape["model.layers.1.mlp.experts.0.down_proj.weight_scale"] == (4096, 64)


def test_incremental_media_pages_match_full_context(tmp_path):
    """Replace two token 19s with encoder outputs and append while the same KV pages are live."""
    _, weights = checkpoint(tmp_path, packed=True)
    embedding = weights["model.embed_tokens.weight"][19]

    class Feed(Stepper):
        manifest = Manifest(name="encoder", stride=64, emit=64 * 4, max_num_batched_tokens=64)

        def bind(self, b):
            self.pages = b.arena.pages(b.emit_class, (64,), torch.float32)
            self.id = b.emit_class

        def step(self, steps):
            out = []
            for step in steps:
                ids = list(step.emit)
                ppc = self.pages.shape[1]
                for page in ids:
                    self.pages[page // ppc, page % ppc].copy_(embedding)
                out.append([(("pages", self.id, ids), len(ids))])
            return out

    records = []
    with Engine(START, "cpu", memory=32 << 20) as engine:
        engine.add(Feed())
        engine.add(MiMo(tmp_path, 3, tokens_per_page=2))
        sid = engine.open(
            pipeline.llm("lm", "encoder", buffer=64),
            {"lm": ("tokens", [])},
            {"lm": {"max_new": 4, "eos": list(range(53)), "temperature": 0.0}},
            on_event=records.append,
        )
        for i in range(2):
            assert engine.inject(sid, [3, 18, -1, -1, 7], [(("bytes", b"a"), 2)], limit=64) == i
            while engine.step():
                pass
        engine.abort(sid)
    tokens = [e.data[0] for e in records if e.kind == "output"]
    assert len(tokens) == 2
    full = [3, 18, 19, 19, 7]
    first, second = run(tmp_path, 64, [full, full + [tokens[0]] + full])
    assert tokens == [first[0], second[0]]


def test_incompatible_expert_format_is_rejected(tmp_path):
    config, _ = checkpoint(tmp_path, packed=True)
    config["quantization_config"]["mxfp4_block_size"] = 16
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="blocks of 32"):
        MiMo(tmp_path)


def test_sliding_window_boundary(tmp_path):
    """Official widths (192/128), rotary 64 and window 128, with a smaller head count."""
    checkpoint(tmp_path, packed=True, release_heads=True)
    prompts = [[(i * 17 + 13) % 53 for i in range(length)] for length in (127, 128, 129)]
    # Greedy tokens from recomputing the full prompt with the same HF revision as above.
    oracle = [[46, 22, 12, 15, 44, 25], [36, 9, 25, 6, 25, 43], [22, 2, 22, 48, 25, 43]]
    assert run(tmp_path, 512, prompts) == run(tmp_path, 23, prompts) == oracle
