"""Nano Omni's paged hybrid decoder and the multimodal prompt boundary."""

import json

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models

from trio_engine import assembly, pipeline
from trio_engine.engine import Engine
from trio_engine.models.nemotron import Nemotron
from trio_engine.models.nemotron.media import Encoder
from trio_engine.recipe import START
from trio_engine.stepper import Manifest, Stepper


def checkpoint(path):
    c = dict(
        hybrid_override_pattern="ME*M",
        hidden_size=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=128,
        mamba_num_heads=2,
        mamba_head_dim=4,
        n_groups=1,
        ssm_state_size=3,
        conv_kernel=3,
        time_step_limit=[0, 1e30],
        chunk_size=4,
        layer_norm_epsilon=1e-5,
        mamba_hidden_act="silu",
        use_bias=False,
        attention_bias=False,
        mlp_bias=False,
        n_group=1,
        n_shared_experts=1,
        n_routed_experts=3,
        mlp_hidden_act="relu2",
        num_experts_per_tok=2,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
    )
    (path / "config.json").write_text(
        json.dumps(
            dict(
                llm_config=c,
                max_sequence_length=128,
                eos_token_id=11,
                img_context_token_id=18,
                sound_context_token_id=27,
            )
        )
    )
    rng = torch.Generator().manual_seed(71)

    def rand(*dims):
        return torch.randn(*dims, generator=rng) * 0.18

    weights = {
        "backbone.embeddings.weight": rand(32, 8),
        "backbone.norm_f.weight": torch.ones(8),
        "lm_head.weight": rand(32, 8),
    }
    for i, kind in enumerate(c["hybrid_override_pattern"]):
        prefix = f"backbone.layers.{i}."
        weights[prefix + "norm.weight"] = torch.ones(8)
        if kind == "M":
            w = {
                "in_proj.weight": rand(24, 8),
                "out_proj.weight": rand(8, 8),
                "conv1d.weight": rand(14, 1, 3),
                "conv1d.bias": rand(14),
                "dt_bias": rand(2),
                "A_log": rand(2),
                "D": rand(2),
                "norm.weight": torch.ones(8),
            }
        elif kind == "*":
            w = {f"{p}_proj.weight": rand(d, 8) for p, d in zip("qkvo", [8, 4, 4, 8])}
        else:
            w = {"gate.weight": rand(3, 8), "gate.e_score_correction_bias": rand(3)}
            for expert in ["shared_experts", "experts.0", "experts.1", "experts.2"]:
                for proj in ("up", "down"):
                    w[expert + "." + proj + "_proj.weight"] = rand(8, 8)
        weights.update({prefix + "mixer." + k: v for k, v in w.items()})
    save_file({"language_model." + k: v for k, v in weights.items()}, path / "model.safetensors")


class Feed(Stepper):
    manifest = Manifest(name="encoder", stride=1, emit=8 * 4)

    def bind(self, b):
        pass


def generate(path, prompts, budget):
    with Engine(START, "cpu", memory=32 << 20) as engine:
        engine.add(Feed())
        engine.add(Nemotron(path, budget))
        accs = []
        for prompt in prompts:
            acc = []
            engine.open(
                pipeline.llm("lm"),
                {"lm": ("tokens", prompt)},
                {"lm": {"max_new": 4, "eos": [], "temperature": 0.0}},
                on_event=acc.append,
            )
            accs.append(acc)
        while engine.step():
            pass
        return [[e[5][1][0] for e in acc if e[0] == "output"] for acc in accs]


def test_hybrid_pages_and_split_prefill(tmp_path):
    checkpoint(tmp_path)
    a, b = list(range(1, 20)), [6, 8, 1]
    alone = [generate(tmp_path, [row], 64)[0] for row in [a, b]]
    assert len(alone[0]) == len(alone[1]) == 4 and alone[0] != alone[1]
    assert generate(tmp_path, [a, b], 3) == alone
    assert generate(tmp_path, [b, a], 64) == alone[::-1]


def test_audio_and_image_pages(tmp_path):
    checkpoint(tmp_path)
    encoder = Encoder(tmp_path)
    assert encoder.fit(512, 512) == (512, 512)
    assert encoder.image(np.zeros((512, 512, 3), dtype=np.uint8)).tokens == 256
    for n in (1, 1600, 31999, 32000, 480000):
        clip = encoder.clip(np.zeros(n, dtype=np.float32))
        assert clip.tokens == (max(n, 1600) // 160 + 7) // 8
    with pytest.raises(ValueError):
        encoder.clip(np.zeros(480001))
    with pytest.raises(ValueError):
        encoder.fit(10, 512)


def test_template_and_media_order(tmp_path):
    checkpoint(tmp_path)
    names = [f"t{i}" for i in range(32)]
    names[18:21] = ["<image>", "<img>", "</img>"]
    names[27:30] = ["<so_embedding>", "<so_start>", "<so_end>"]
    tok = Tokenizer(models.WordLevel({name: i for i, name in enumerate(names)}))
    tok.add_special_tokens(names)
    tok.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": "text only"}))
    (tmp_path / "chat_template.jinja").write_text("<image><so_embedding>{% if enable_thinking %}t5{% endif %}")
    served = assembly.nemotron(str(tmp_path))
    prompt = served.tok.encode(served.tok.chat([]))
    enc = served.encoder
    image = enc.image(np.zeros((32, 32, 3), dtype=np.uint8))
    clip = enc.clip(np.zeros(1600, dtype=np.float32))
    for media in ([image, clip], [clip, image]):
        _, prompts, _, _, _, inputs = served.chat(prompt, {"max_new": 8}, media=media)
        assert prompts["lm"] == ("tokens", [19, -1, 20, 28, -1, -1, 29])
        assert inputs["media"] == [(("bytes", image.payload), 1), (("bytes", clip.payload), 2)]
    with pytest.raises(ValueError, match="placeholder"):
        served.chat(prompt, {"max_new": 8}, media=[image])


def test_chunk_scan_matches_token_recurrence():
    from trio_engine.models.nemotron.mamba import scan

    rng = torch.Generator().manual_seed(29)

    def rand(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float64)

    x = rand(2, 2, 3, 9, 4)
    b, c = rand(2, 2, 2, 1, 9, 5)
    dt = rand(2, 2, 3, 9).sigmoid()
    decay = -rand(2, 2, 3, 9).abs()
    skip = rand(1, 2, 3, 1, 1)
    memory = rand(2, 2, 3, 4, 5)
    y, final = scan(x, b, c, dt, decay, skip, memory)
    expected = []
    for i in range(9):
        token = x[..., i, :]
        memory = (
            memory * decay[..., i, None, None].exp() + (token * dt[..., i, None]).unsqueeze(-1) * b[..., i, None, :]
        )
        expected.append((memory * c[..., i, None, :]).sum(-1) + skip.squeeze(-1) * token)
    torch.testing.assert_close(y, torch.stack(expected, -2))
    torch.testing.assert_close(final, memory)
