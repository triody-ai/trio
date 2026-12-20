"""A tiny random Qwen3-Omni (thinker, talker, code2wav), its special tokens, and a chat written in them."""

import pytest
import torch

transformers = pytest.importorskip("transformers")


# Text side: the template's tokens and the talker's text markers, inside a small vocabulary.
IM_START, IM_END, USER, ASSISTANT, SYSTEM, NEWLINE = 240, 241, 242, 243, 244, 10


TTS_PAD, TTS_BOS, TTS_EOS = 245, 246, 247


# Codec side: 32 codes per codebook, the specials after them (transformers suppresses all but EOS from vocab - 1024).
CODES, GROUPS = 32, 4


TALKER_VOCAB = 1024 + CODES


PAD, BOS, EOS, NOTHINK, THINK_BOS, THINK_EOS = 1032, 1033, 1034, 1035, 1036, 1037


SPEAKERS = {"ethan": 1040, "chelsie": 1041}


def make(path, head_dim=8, n_window=4):
    from transformers import Qwen3OmniMoeConfig, Qwen3OmniMoeForConditionalGeneration

    torch.manual_seed(0)
    # The Triton attention needs heads of 16 or more; the sections split the rotary half (interleaved, text: equal).
    mrope = {
        "mrope_section": [head_dim // 4, head_dim // 8, head_dim // 8],
        "interleaved": True,
        "mrope_interleaved": True,
        "rope_type": "default",
    }
    text = dict(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=head_dim,
        max_position_embeddings=512,
        rope_theta=10000.0,
        rope_scaling=mrope,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        norm_topk_prob=True,
        decoder_sparse_step=1,
        mlp_only_layers=[],
    )
    audio = dict(
        num_mel_bins=8,
        encoder_layers=1,
        encoder_attention_heads=2,
        encoder_ffn_dim=16,
        d_model=16,
        output_dim=32,
        n_window=n_window,
        n_window_infer=n_window * 2,
        conv_chunksize=16,
        downsample_hidden_size=8,
    )
    vision = dict(
        depth=1,
        hidden_size=16,
        intermediate_size=16,
        num_heads=2,
        out_hidden_size=32,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        in_channels=3,
        deepstack_visual_indexes=[0],
        num_position_embeddings=16,
    )
    talker_text = dict(
        vocab_size=TALKER_VOCAB,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=head_dim,
        max_position_embeddings=512,
        rope_theta=10000.0,
        rope_scaling=mrope,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
        norm_topk_prob=True,
        shared_expert_intermediate_size=12,
    )
    predictor = dict(
        vocab_size=CODES,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=64,
        rope_theta=10000.0,
        num_code_groups=GROUPS,
    )
    talker = dict(
        text_config=talker_text,
        code_predictor_config=predictor,
        num_code_groups=GROUPS,
        thinker_hidden_size=32,
        accept_hidden_layer=1,
        codec_pad_id=PAD,
        codec_bos_id=BOS,
        codec_eos_token_id=EOS,
        codec_nothink_id=NOTHINK,
        codec_think_bos_id=THINK_BOS,
        codec_think_eos_id=THINK_EOS,
        speaker_id=SPEAKERS,
        audio_token_id=250,
        image_token_id=251,
        video_token_id=252,
        vision_start_token_id=253,
        audio_start_token_id=254,
        spatial_merge_size=2,
        position_id_per_seconds=13,
        seconds_per_chunk=2,
    )
    code2wav = dict(
        codebook_size=CODES,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_quantizers=GROUPS,
        upsample_rates=[2, 2],
        upsampling_ratios=[2, 2],
        decoder_dim=16,
        sliding_window=72,
        max_position_embeddings=512,
    )
    cfg = Qwen3OmniMoeConfig(
        thinker_config=dict(
            text_config=text,
            audio_config=audio,
            vision_config=vision,
            audio_token_id=250,
            image_token_id=251,
            video_token_id=252,
            vision_start_token_id=253,
            audio_start_token_id=254,
            user_token_id=USER,
        ),
        talker_config=talker,
        code2wav_config=code2wav,
        im_start_token_id=IM_START,
        im_end_token_id=IM_END,
        tts_pad_token_id=TTS_PAD,
        tts_bos_token_id=TTS_BOS,
        tts_eos_token_id=TTS_EOS,
        system_token_id=SYSTEM,
        user_token_id=USER,
        assistant_token_id=ASSISTANT,
    )
    model = Qwen3OmniMoeForConditionalGeneration(cfg).eval()
    with torch.no_grad():
        # transformers leaves some weights as the allocator found them (NaN, at times): every one is drawn here.
        torch.manual_seed(0)
        for name, w in model.named_parameters():
            w.fill_(1.0) if "norm" in name and w.dim() == 1 else w.normal_(0, 0.1)
        # A random model's logits are nearly flat, and argmax then turns on rounding (CPU against CUDA, one
        # kernel against another).  Sharper heads keep greedy choices clear of ties, so comparisons stay exact.
        for head in [model.thinker.lm_head, model.talker.codec_head, *model.talker.code_predictor.lm_head]:
            head.weight.mul_(8)
    model.save_pretrained(path, safe_serialization=True)
    return model


def chat(*turns):
    """Token ids of a chat in the template's shape: <|im_start|>role \\n words <|im_end|> \\n ..., then the assistant's start."""
    roles = {"system": SYSTEM, "user": USER}
    ids = []
    for role, words in turns:
        ids += [IM_START, roles[role], NEWLINE, *words, IM_END, NEWLINE]
    return ids + [IM_START, ASSISTANT, NEWLINE]


def multimodal(path, head_dim=8):
    """A processor with the checkpoint's patch and mel widths and the published audio window."""
    import json

    ref = make(path, head_dim=head_dim, n_window=50)
    (path / "preprocessor_config.json").write_text(
        json.dumps(
            dict(
                feature_size=8,
                sampling_rate=16000,
                hop_length=160,
                n_fft=400,
                chunk_length=2,
                patch_size=16,
                merge_size=2,
                temporal_patch_size=2,
                image_mean=[0.5] * 3,
                image_std=[0.5] * 3,
                min_pixels=1024,
                max_pixels=512**2,
            )
        )
    )
    return ref
