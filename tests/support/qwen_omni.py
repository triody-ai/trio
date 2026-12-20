"""A tiny random Qwen2.5-Omni (thinker, talker, token2wav) and its special tokens; a tokenizer for a server of one."""

import json

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

transformers = pytest.importorskip("transformers")


TEXT_BOS, TEXT_EOS, TEXT_PAD = 250, 251, 249


CODEC_PAD, CODEC_BOS, CODEC_END, CODEC_MASK = 32, 33, 34, 36


AUDIO, AUDIO_BOS, AUDIO_EOS = 200, 201, 202


IMAGE, VISION_BOS, VISION_EOS = 203, 252, 253


PIXELS = (56 * 56, 28 * 28 * 64)  # the processor's bounds on an image's pixels


MEAN, STD = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]


def make(path, head_dim=8):
    from transformers import Qwen2_5OmniConfig, Qwen2_5OmniForConditionalGeneration

    torch.manual_seed(0)
    # Text-only positions: the three mrope axes coincide, their sections just have to add up to the rotary half.
    mrope = {"mrope_section": [head_dim // 4, head_dim // 8, head_dim // 8], "rope_type": "default", "type": "default"}
    text = dict(
        vocab_size=256,
        hidden_size=4 * head_dim,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        rope_theta=10000.0,
        rope_scaling=mrope,
    )
    audio = dict(
        num_mel_bins=8,
        encoder_layers=1,
        encoder_attention_heads=2,
        encoder_ffn_dim=16,
        d_model=16,
        output_dim=text["hidden_size"],
        max_source_positions=16,
        n_window=4,
    )
    vision = dict(
        depth=1,
        embed_dim=16,
        hidden_size=16,
        intermediate_size=16,
        num_heads=2,
        out_hidden_size=text["hidden_size"],
        patch_size=14,
        spatial_merge_size=2,
        temporal_patch_size=2,
        in_chans=3,
        hidden_act="silu",
        fullatt_block_indexes=[0],
        window_size=28,
    )
    talker = dict(
        vocab_size=40,
        embedding_size=4 * head_dim,
        hidden_size=2 * head_dim,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=head_dim,
        max_position_embeddings=512,
        rope_theta=10000.0,
        rope_scaling=mrope,
        tts_text_start_token_id=TEXT_BOS,
        tts_text_end_token_id=TEXT_EOS,
        tts_text_pad_token_id=TEXT_PAD,
        tts_codec_start_token_id=CODEC_BOS,
        tts_codec_end_token_id=CODEC_END,
        tts_codec_pad_token_id=CODEC_PAD,
        tts_codec_mask_token_id=CODEC_MASK,
    )
    dit = dict(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        ff_mult=2,
        emb_dim=8,
        head_dim=8,
        max_position_embeddings=512,
        block_size=4,
        look_ahead_layers=[1],
        look_backward_layers=[0],
        repeats=2,
        num_embeds=41,
        mel_dim=8,
        dropout=0.0,
        enc_emb_dim=8,
        enc_dim=8,
        enc_channels=[8, 8, 8, 8, 24],
        enc_kernel_sizes=[5, 3, 3, 3, 1],
        enc_dilations=[1, 2, 3, 4, 1],
        enc_attention_channels=8,
        enc_res2net_scale=2,
        enc_se_channels=8,
    )
    bigvgan = dict(
        mel_dim=8,
        upsample_initial_channel=16,
        resblock_kernel_sizes=[3],
        resblock_dilation_sizes=[[1, 3, 5]],
        upsample_rates=[2, 2],
        upsample_kernel_sizes=[4, 4],
    )
    cfg = Qwen2_5OmniConfig(
        thinker_config=dict(
            text_config=text,
            audio_config=audio,
            vision_config=vision,
            vision_start_token_id=VISION_BOS,
            vision_end_token_id=VISION_EOS,
            image_token_index=IMAGE,
            audio_token_index=AUDIO,
            audio_start_token_id=AUDIO_BOS,
            audio_end_token_id=AUDIO_EOS,
        ),
        talker_config=talker,
        token2wav_config=dict(dit_config=dit, bigvgan_config=bigvgan),
    )
    model = Qwen2_5OmniForConditionalGeneration(cfg).eval()
    # A vocoder of random weights whispers: a peak of four levels of 16-bit PCM, which a comparison of sound
    # cannot tell from how it was rounded, or from silence.  Its last convolution is made a thousand times louder.
    with torch.no_grad():
        model.token2wav.code2wav_bigvgan_model.conv_post.weight.mul_(1000)
    model.speaker_map = {"tiny": {"bos_token": TEXT_BOS, "cond": torch.randn(1, 8), "ref_mel": torch.randn(1, 12, 8)}}
    model.save_pretrained(path, safe_serialization=True)
    torch.save(model.speaker_map, path / "spk_dict.pt")
    (path / "preprocessor_config.json").write_text(
        json.dumps(
            dict(
                feature_extractor_type="WhisperFeatureExtractor",
                feature_size=audio["num_mel_bins"],
                sampling_rate=16000,
                hop_length=160,
                chunk_length=300,
                n_fft=400,
                padding_value=0.0,
                return_attention_mask=True,
                image_processor_type="Qwen2VLImageProcessor",
                patch_size=vision["patch_size"],
                merge_size=vision["spatial_merge_size"],
                temporal_patch_size=vision["temporal_patch_size"],
                min_pixels=PIXELS[0],
                max_pixels=PIXELS[1],
                image_mean=MEAN,
                image_std=STD,
            )
        )
    )
    return model


# A clip's or a picture's part in a message renders as the real template renders it.
TEMPLATE = (
    "{% for m in messages %}{% if m['content'] is string %}{{ m['content'] }} {% else %}{% for c in m['content'] %}"
    "{% if c['type'] == 'audio' %}<|audio_bos|><|AUDIO|><|audio_eos|> {% elif c['type'] == 'image' %}"
    "<|vision_bos|><|IMAGE|><|vision_eos|> {% else %}{{ c['text'] }} {% endif %}"
    "{% endfor %}{% endif %}{% endfor %}"
)


def make_tokenizer(path, eos):
    vocab = {f"t{i}": i for i in range(256)}
    special = {
        "<|AUDIO|>": AUDIO,
        "<|audio_bos|>": AUDIO_BOS,
        "<|audio_eos|>": AUDIO_EOS,
        "<|IMAGE|>": IMAGE,
        "<|vision_bos|>": VISION_BOS,
        "<|vision_eos|>": VISION_EOS,
    }
    for name, i in special.items():
        del vocab[f"t{i}"]
        vocab[name] = i
    tok = Tokenizer(models.WordLevel(vocab, unk_token="t0"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens(list(special))
    tok.save(str(path / "tokenizer.json"))
    cfg = {"eos_token": f"t{eos}", "chat_template": TEMPLATE}
    (path / "tokenizer_config.json").write_text(json.dumps(cfg))
    return tok
