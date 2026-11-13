"""The Llama stepper against transformers on tiny random models."""

from types import SimpleNamespace

import pytest
import torch

from cesium import pipeline
from cesium.batch import ArBatch
from cesium.engine import Engine
from cesium.models.llama import Llama

transformers = pytest.importorskip("transformers")

MB = 1 << 20
COMMON = dict(
    vocab_size=128,
    hidden_size=64,
    intermediate_size=96,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=256,
    rope_theta=10000.0,
)


def make(kind: str, path):
    torch.manual_seed(0)
    if kind == "llama":
        cfg = transformers.LlamaConfig(**COMMON, tie_word_embeddings=False, eos_token_id=1)
        model = transformers.LlamaForCausalLM(cfg)
    elif kind == "llama3":
        cfg = transformers.LlamaConfig(
            **COMMON,
            tie_word_embeddings=True,
            eos_token_id=[1, 2],
            rope_scaling={
                "rope_type": "llama3",
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 64,
            },
        )
        model = transformers.LlamaForCausalLM(cfg)
    elif kind == "qwen2":
        cfg = transformers.Qwen2Config(**COMMON, tie_word_embeddings=True)
        model = transformers.Qwen2ForCausalLM(cfg)
    elif kind == "qwen3":
        cfg = transformers.Qwen3Config(**COMMON, head_dim=16, tie_word_embeddings=False)
        model = transformers.Qwen3ForCausalLM(cfg)
    elif kind == "qwen3_moe":
        cfg = transformers.Qwen3MoeConfig(
            **COMMON,
            head_dim=16,
            tie_word_embeddings=False,
            num_experts=8,
            num_experts_per_tok=3,
            moe_intermediate_size=24,
            norm_topk_prob=True,
        )
        model = transformers.Qwen3MoeForCausalLM(cfg)
    elif kind == "qwen3_vl":
        # Text through Qwen3-VL: the decoder nested in a multimodal checkpoint, with an interleaved mrope.
        text = {k: v for k, v in COMMON.items() if k != "rope_theta"}
        cfg = transformers.Qwen3VLConfig(
            text_config=dict(
                **text,
                head_dim=16,
                rope_theta=5e6,
                rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3], "mrope_interleaved": True},
            ),
            vision_config=dict(
                depth=1,
                hidden_size=32,
                intermediate_size=64,
                num_heads=2,
                out_hidden_size=64,
                deepstack_visual_indexes=[0],
            ),
            tie_word_embeddings=False,
        )
        model = transformers.Qwen3VLForConditionalGeneration(cfg)
    model.eval()
    model.save_pretrained(path, safe_serialization=True)
    return model


def cesium_generate(path, prompts, n, max_num_batched_tokens=64, tokens_per_page=4):
    engine = Engine("cpu", memory=32 * MB)
    engine.add(
        Llama(
            str(path),
            dtype=torch.float32,
            tokens_per_page=tokens_per_page,
            max_num_batched_tokens=max_num_batched_tokens,
        )
    )
    out = {}
    for p in prompts:
        session = engine.open(
            pipeline.llm("lm"),
            {"lm": ("tokens", p)},
            {"lm": {"max_new": n, "eos": [], "temperature": 0.0}},
            on_event=lambda e, acc=[]: acc.append(e),
        )
        out[session] = engine.callbacks[session].__defaults__[0]
    while engine.step():
        pass
    return [[e[5][1][0] for e in acc if e[0] == "output"] for acc in out.values()]


def hf_generate(model, prompt, n):
    ids = torch.tensor([prompt])
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=n, do_sample=False, min_new_tokens=n)
    return out[0, len(prompt) :].tolist()


@pytest.mark.parametrize("kind", ["llama", "llama3", "qwen2", "qwen3", "qwen3_moe", "qwen3_vl"])
def test_matches_transformers(kind, tmp_path):
    model = make(kind, tmp_path)
    prompt = [5, 17, 42, 9, 77, 3, 100]
    assert cesium_generate(tmp_path, [prompt], 8) == [hf_generate(model, prompt, 8)]


def test_a_cut_decoder_leaves_the_hidden_state_of_its_last_layer(tmp_path):
    model = make("qwen3_vl", tmp_path)
    prompt = [5, 17, 42, 9, 77, 3, 100]
    engine = Engine("cpu", memory=32 * MB)
    lm = Llama(str(tmp_path), dtype=torch.float32, tokens_per_page=4, layers=1)
    engine.add(lm)
    assert "lm_head" not in lm.w and "norm" not in lm.w and "1.qkv" not in lm.w
    row = SimpleNamespace(tokens=prompt, start=0, base=0, pages=engine.core.alloc(lm.binding.kv_class, 2), sample=False)
    with torch.no_grad():
        got = lm.residual(ArBatch.build([row], lm.tpp, lm.ppc, lm.device))
        want = model.model(input_ids=torch.tensor([prompt]), output_hidden_states=True).hidden_states[1][0]
    torch.testing.assert_close(got, want)


def test_batching_and_chunked_prefill_do_not_change_results(tmp_path):
    model = make("llama", tmp_path)
    prompts = [[5, 17, 42, 9, 77, 3, 100, 11, 12], [1, 2, 3], [90, 91, 92, 93, 94, 95]]
    expected = [hf_generate(model, p, 6) for p in prompts]
    assert cesium_generate(tmp_path, prompts, 6) == expected
    assert cesium_generate(tmp_path, prompts, 6, max_num_batched_tokens=5) == expected


def test_prefix_cache_reuse_is_exact(tmp_path):
    model = make("qwen2", tmp_path)
    base = [5, 17, 42, 9, 77, 3, 100, 11]
    engine = Engine("cpu", memory=32 * MB)
    engine.add(Llama(str(tmp_path), dtype=torch.float32, tokens_per_page=4))
    results = []
    for prompt in (base + [1], base + [2]):
        acc = []
        engine.open(
            pipeline.llm("lm"),
            {"lm": ("tokens", prompt)},
            {"lm": {"max_new": 4, "eos": [], "temperature": 0.0}},
            on_event=acc.append,
        )
        while engine.step():
            pass
        results.append([e[5][1][0] for e in acc if e[0] == "output"])
    assert results == [hf_generate(model, base + [1], 4), hf_generate(model, base + [2], 4)]
