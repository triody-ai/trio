"""The Qwen3.5 stepper against transformers on a tiny random hybrid model."""

import pytest
import torch

from support.llama import hf_generate
from support.qwen35 import tiny, vision
from trio_engine import pipeline
from trio_engine.engine import Engine
from trio_engine.models.qwen35 import Qwen35, Vision
from trio_engine.recipe import START

transformers = pytest.importorskip("transformers")

MB = 1 << 20


def make(path):
    torch.manual_seed(0)
    model = transformers.Qwen3_5ForCausalLM(tiny()).eval()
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


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_screenshot_matches_transformers(tmp_path, device):
    """The grid spans several prefill chunks. Text after it and decoded positions follow its far corner."""
    model = vision(tmp_path)
    rgb = torch.randint(0, 256, (16, 24, 3), dtype=torch.uint8)
    # 4 x 6 patches in groups of 2 x 2, with each frame duplicated in time.
    x = rgb.permute(2, 0, 1).float() / 127.5 - 1
    patches = (
        x.view(3, 2, 2, 4, 3, 2, 4)
        .permute(1, 4, 2, 5, 0, 3, 6)
        .unsqueeze(5)
        .expand(-1, -1, -1, -1, -1, 2, -1, -1)
        .reshape(24, -1)
    )
    prompt = [9, 125] + [124] * 6 + [126, 8, 12]
    ids = torch.tensor([prompt])
    with torch.inference_mode():
        expected = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            pixel_values=patches,
            image_grid_thw=torch.tensor([[1, 4, 6]]),
            mm_token_type_ids=(ids == 124).long(),
            do_sample=False,
            max_new_tokens=5,
            eos_token_id=None,
            pad_token_id=0,
            output_hidden_states=True,
            return_dict_in_generate=True,
        )

    encoder = Vision(tmp_path, torch.float32)
    engine = Engine(START, device, memory=32 * MB)
    engine.add(encoder)
    lm = Qwen35(str(tmp_path), dtype=torch.float32, tokens_per_page=4, max_num_batched_tokens=4)
    engine.add(lm)
    if device == "cpu":
        lm.trace = []
    item = encoder.image(rgb.numpy())
    events = []
    engine.open(
        pipeline.llm("lm", "encoder"),
        {"lm": ("tokens", [-1 if i == 124 else i for i in prompt])},
        {"lm": {"max_new": 5, "eos": [], "temperature": 0.0}},
        conds={"lm": ("tokens", list(item.grid))},
        inputs={"media": [(("bytes", item.payload), item.tokens)]},
        on_event=events.append,
    )
    while engine.step():
        pass
    if device == "cpu":
        # The merged visual vectors themselves must match, even if a different image would sample the same tokens.
        embeds = torch.cat(lm.trace[:: 1 + lm.cfg.layers])[: len(prompt)]
        torch.testing.assert_close(embeds, expected.hidden_states[0][0][0])
    assert [e[5][1][0] for e in events if e[0] == "output"] == expected.sequences[0, len(prompt) :].tolist()
