"""Random hybrid decoder and vision tower of the Qwen3.8 family."""

import json

import pytest
import torch

transformers = pytest.importorskip("transformers")


def tiny():
    return transformers.Qwen3_5TextConfig(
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


def vision(tmp_path):
    torch.manual_seed(1)
    text = tiny()
    text.rope_parameters.update(mrope_section=[2, 1, 1], mrope_interleaved=True)
    config = transformers.Qwen3_5Config(
        text_config=text,
        vision_config=dict(
            depth=1,
            hidden_size=32,
            num_heads=4,
            intermediate_size=64,
            out_hidden_size=64,
            patch_size=4,
            spatial_merge_size=2,
            temporal_patch_size=2,
            num_position_embeddings=64,
        ),
        image_token_id=124,
        vision_start_token_id=125,
        vision_end_token_id=126,
        video_token_id=127,
    )
    model = transformers.Qwen3_5ForConditionalGeneration(config).eval()
    model.save_pretrained(tmp_path)
    pp = dict(
        patch_size=4,
        merge_size=2,
        temporal_patch_size=2,
        min_pixels=64,
        max_pixels=4096,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
    )
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(pp))
    return model
