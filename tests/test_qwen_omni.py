"""Qwen2.5-Omni thinker -> talker -> token2wav against transformers on a tiny random model."""

import json

import pytest
import torch

from cesium import pipeline
from cesium.engine import Engine, chunk_for
from cesium.models.qwen_omni import Chunk, Encoder, Talker, Thinker, Token2Wav, behind, configs, positions

transformers = pytest.importorskip("transformers")

MB = 1 << 20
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
        output_dim=32,
        max_source_positions=16,
        n_window=4,
    )
    vision = dict(
        depth=1,
        embed_dim=16,
        hidden_size=16,
        intermediate_size=16,
        num_heads=2,
        out_hidden_size=32,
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


def picture(path, rgb):
    """The patches and grid transformers' processor makes of an RGB uint8 image."""
    from PIL import Image
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil

    pp = json.loads((path / "preprocessor_config.json").read_text())
    proc = Qwen2VLImageProcessorPil(
        size={"shortest_edge": pp["min_pixels"], "longest_edge": pp["max_pixels"]},
        patch_size=pp["patch_size"],
        merge_size=pp["merge_size"],
        temporal_patch_size=pp["temporal_patch_size"],
        image_mean=pp["image_mean"],
        image_std=pp["image_std"],
    )
    out = proc(images=[Image.fromarray(rgb)], return_tensors="pt")
    return out["pixel_values"], out["image_grid_thw"]


def features(path, clip):
    """The mel frames transformers' processor extracts for a clip, and the audio tokens its model makes of them.

    The count is the processor's arithmetic; generate() refuses features
    that do not match the prompt's audio tokens, so a wrong one fails loudly.
    """
    from transformers import WhisperFeatureExtractor

    fe = WhisperFeatureExtractor.from_pretrained(path)
    feats = fe(clip.numpy(), sampling_rate=16000, padding="max_length", return_attention_mask=True, return_tensors="pt")
    frames = int(feats["attention_mask"][0].sum())
    return feats["input_features"][0, :, :frames], ((frames - 1) // 2 + 1 - 2) // 2 + 1


def hf_run(model, prompt, thinker_new, talker_new, eos=255, audio=None, image=None):
    """transformers' answer; `audio` is a clip's mel features [bins, frames], `image` a picture's (patches, grid)."""
    torch.manual_seed(1)
    extra = {}
    if audio is not None:
        extra = {
            "input_features": audio[None].to(model.device),
            "feature_attention_mask": torch.ones(1, audio.shape[1], dtype=torch.long, device=model.device),
        }
    if image is not None:
        # generate() shares plain kwargs with the talker, whose forward takes no pixels; the prefix routes them.
        extra.update(thinker_pixel_values=image[0].to(model.device), image_grid_thw=image[1].to(model.device))
    with torch.no_grad():
        text, wav = model.generate(
            input_ids=torch.tensor([prompt], device=model.device),
            speaker="tiny",
            thinker_max_new_tokens=thinker_new,
            talker_max_new_tokens=talker_new,
            talker_do_sample=False,
            thinker_do_sample=False,
            talker_eos_token_id=[CODEC_PAD, CODEC_END],
            thinker_eos_token_id=eos,
            **extra,
        )
    return text[0, len(prompt) :].tolist(), wav.cpu()


def cesium_run(
    path,
    prompt,
    thinker_new,
    talker_new,
    max_num_batched_tokens=64,
    device="cpu",
    wav=None,
    chunk=120,
    tpp=4,
    eos=(CODEC_PAD, CODEC_END),
    media=None,
    first=0,
):
    """Run the pipeline; `media` are the encoder's elements for the prompt's AUDIO and IMAGE tokens, in order.  The
    vocoder is `wav`, or token2wav in chunks of `chunk` codes, the first of `first`."""
    steppers = [
        Thinker(str(path), dtype=torch.float32, tokens_per_page=tpp, max_num_batched_tokens=max_num_batched_tokens),
        Talker(str(path), dtype=torch.float32, tokens_per_page=tpp, max_num_batched_tokens=max_num_batched_tokens),
        wav or Token2Wav(str(path), chunk=chunk, first=first, dit_dtype=torch.float32),
    ]  # float32 throughout, as transformers
    if media:
        steppers.insert(0, Encoder(str(path), dtype=torch.float32))
    engine = Engine(device, memory=64 * MB, chunk_bytes=chunk_for(steppers))
    for s in steppers:
        engine.add(s)
    p = pipeline.qwen_omni(encoder="encoder" if media else None)
    p.output(p.stream("talker.codes"))
    t, k, w = "thinker", "talker", "token2wav"
    inputs = None
    grids = [d for m in media or [] if m.grid for d in m.grid]
    if media:
        prompt = [-1 if x in (AUDIO, IMAGE) else x for x in prompt]
        inputs = {"media": [(("bytes", m.payload), m.tokens) for m in media]}
    events = []
    engine.open(
        p,
        {t: ("tokens", prompt), k: ("tokens", [-1] * (len(prompt) + 2))},
        {
            t: {"max_new": thinker_new, "eos": [255], "temperature": 0.0},
            k: {"max_new": talker_new, "eos": list(eos), "temperature": 0.0, "repetition_penalty": 1.05},
        },
        conds={t: ("tokens", [TEXT_BOS, *grids]), w: ("tokens", [0])},
        on_event=events.append,
        inputs=inputs,
    )
    torch.manual_seed(1)
    while engine.step():
        pass
    text = [e[5][1][0] for e in events if e[0] == "output" and e[2] == "thinker.text"]
    pcm = b"".join(e[5][1] for e in events if e[0] == "output" and e[2] == "token2wav.audio")
    assert events[-1][0] == "finished", events[-1]
    cesium_run.codes = [e[5][1][0] for e in events if e[0] == "output" and e[2] == "talker.codes"]
    return text, torch.frombuffer(bytearray(pcm), dtype=torch.int16).float() / 32767


def cesium_runs(path, prompts, thinker_new, talker_new, device="cpu", tpp=4, overlap=False, first=0):
    """Several sessions through one engine at once; (text, wav) per session, in order."""
    steppers = [
        Thinker(str(path), dtype=torch.float32, tokens_per_page=tpp),
        Talker(str(path), dtype=torch.float32, tokens_per_page=tpp),
        Token2Wav(str(path), chunk=48, first=first),
    ]
    engine = Engine(device, memory=64 * MB, chunk_bytes=chunk_for(steppers), overlap=overlap)
    for s in steppers:
        engine.add(s)
    p = pipeline.qwen_omni()
    t, k, w = "thinker", "talker", "token2wav"
    events = []
    for prompt in prompts:
        engine.open(
            p,
            {t: ("tokens", prompt), k: ("tokens", [-1] * (len(prompt) + 2))},
            {
                t: {"max_new": thinker_new, "eos": [255], "temperature": 0.0},
                k: {
                    "max_new": talker_new,
                    "eos": [CODEC_PAD, CODEC_END],
                    "temperature": 0.0,
                    "repetition_penalty": 1.05,
                },
            },
            conds={t: ("tokens", [TEXT_BOS]), w: ("tokens", [0])},
            on_event=events.append,
        )
    torch.manual_seed(1)
    while engine.step():
        pass
    out = []
    for session in sorted({e[1] for e in events}):
        text = [e[5][1][0] for e in events if e[0] == "output" and e[1] == session and e[2] == "thinker.text"]
        pcm = b"".join(e[5][1] for e in events if e[0] == "output" and e[1] == session and e[2] == "token2wav.audio")
        out.append((text, torch.frombuffer(bytearray(pcm), dtype=torch.int16).float() / 32767))
    return out


STAMP = 8  # samples per code in the stamp vocoder


class CodeStamp(Token2Wav):
    """Every code becomes STAMP samples holding its id: the chunking is what is under test."""

    def bind(self, b):
        _, talker, _ = configs(self.path)
        self.eos = {talker["tts_codec_pad_token_id"], talker["tts_codec_end_token_id"]}
        self.samples_per_code = STAMP
        self.graphs = {}

    def noise(self, session, lo, n):
        return None

    def synthesize(self, chunks):
        return [
            torch.tensor(c.codes[c.start : c.end], dtype=torch.int16).repeat_interleave(STAMP).numpy().tobytes()
            for c in chunks
        ]


@pytest.mark.parametrize("samples, n", [(5920, 9), (6081, 10)])  # 37 frames, and 39
def test_audio_in_matches_transformers(tmp_path, samples, n):
    """A clip becomes audio tokens in the thinker's prompt; text and speech out match transformers on its features."""
    model = make(tmp_path)
    torch.manual_seed(2)
    clip = torch.rand(samples) * 2 - 1
    mel, n_hf = features(tmp_path, clip)
    element = Encoder(str(tmp_path)).clip(clip.numpy())
    assert n == n_hf == element.tokens
    prompt = [5, 17, AUDIO_BOS] + [AUDIO] * n + [AUDIO_EOS, 42, 9]
    hf_text, hf_wav = hf_run(model, prompt, thinker_new=5, talker_new=6, audio=mel)
    text, wav = cesium_run(tmp_path, prompt, thinker_new=5, talker_new=6, media=[element])
    assert text == hf_text
    assert wav.numel() == hf_wav.numel() > 0
    torch.testing.assert_close(wav, hf_wav.float(), atol=2e-3, rtol=0)


@pytest.mark.parametrize(
    "samples", [4_800_000, 4_799_900, 4_800_100]
)  # filling the processor's window, nearly, and past it
def test_mel_at_the_edge_of_the_window(tmp_path, samples):
    """A clip as long as the processor takes: the same frames as its extractor, the last one too."""
    make(tmp_path)
    encoder = Encoder(str(tmp_path), dtype=torch.float32)
    engine = Engine("cpu", memory=64 * MB, chunk_bytes=chunk_for([encoder]))
    engine.add(encoder)
    torch.manual_seed(7)
    clip = torch.rand(samples) * 2 - 1
    expected, n = features(tmp_path, clip)
    element = encoder.clip(clip.numpy())
    kept = torch.frombuffer(bytearray(element.payload[12:]), dtype=torch.float32)
    assert element.tokens == n
    torch.testing.assert_close(encoder.mel(kept), expected, atol=1e-4, rtol=0)


@pytest.mark.parametrize("max_num_batched_tokens", [64, 4])  # whole, and in chunks that cut the picture
def test_image_in_matches_transformers(tmp_path, max_num_batched_tokens):
    """A picture becomes image tokens on a plane of positions; text and speech out match transformers on its patches."""
    model = make(tmp_path)
    torch.manual_seed(3)
    rgb = torch.randint(0, 256, (56, 84, 3), dtype=torch.uint8).numpy()
    encoder = Encoder(str(tmp_path))
    assert encoder.fit(56, 84) == (56, 84)
    element = encoder.image(rgb)
    patches, grid = picture(tmp_path, rgb)
    assert grid.tolist() == [[1, 4, 6]] and (element.tokens, element.grid) == (6, (2, 3))
    prompt = [5, 17, VISION_BOS] + [IMAGE] * 6 + [VISION_EOS, 42, 9]
    hf_text, hf_wav = hf_run(model, prompt, thinker_new=5, talker_new=6, image=(patches, grid))
    text, wav = cesium_run(
        tmp_path, prompt, thinker_new=5, talker_new=6, media=[element], max_num_batched_tokens=max_num_batched_tokens
    )
    assert text == hf_text
    assert wav.numel() == hf_wav.numel() > 0
    torch.testing.assert_close(wav, hf_wav.float(), atol=2e-3, rtol=0)


def test_a_clip_and_a_picture(tmp_path):
    """Both in one prompt, the picture after the clip: the text after it continues from the plane's edge."""
    model = make(tmp_path)
    torch.manual_seed(4)
    clip = torch.rand(5920) * 2 - 1
    rgb = torch.randint(0, 256, (56, 56, 3), dtype=torch.uint8).numpy()
    encoder = Encoder(str(tmp_path))
    mel, n = features(tmp_path, clip)
    patches, grid = picture(tmp_path, rgb)
    prompt = [5, AUDIO_BOS] + [AUDIO] * n + [AUDIO_EOS, 17, VISION_BOS] + [IMAGE] * 4 + [VISION_EOS, 42]
    hf_text, hf_wav = hf_run(model, prompt, thinker_new=5, talker_new=6, audio=mel, image=(patches, grid))
    text, wav = cesium_run(
        tmp_path, prompt, thinker_new=5, talker_new=6, media=[encoder.clip(clip.numpy()), encoder.image(rgb)]
    )
    assert text == hf_text
    torch.testing.assert_close(wav, hf_wav.float(), atol=2e-3, rtol=0)


def test_positions_match_transformers(tmp_path):
    """TM-RoPE positions of text, clips and pictures in any order, and the decode shift, are transformers' get_rope_index."""
    model = make(tmp_path)
    ids = (
        [5, VISION_BOS]
        + [IMAGE] * 6
        + [VISION_EOS, 7, AUDIO_BOS]
        + [AUDIO] * 9
        + [AUDIO_EOS, VISION_BOS]
        + [IMAGE] * 2
        + [VISION_EOS, 9, 11]
    )
    grids = torch.tensor([[1, 4, 6], [1, 2, 4]])
    pos, delta = model.thinker.model.get_rope_index(
        torch.tensor([ids]), grids, None, torch.ones(1, len(ids), dtype=torch.long), False, torch.tensor([37]), None
    )
    opened = [-1 if t in (AUDIO, IMAGE) else t for t in ids]
    ours = positions(opened, [(2, 3), (1, 2)], VISION_BOS)
    assert ours.tolist() == pos[:, 0].tolist()
    assert (
        behind([(2, 3), (1, 2)]) == int(delta[0, 0]) == -3
    )  # a 2x3 plane holds six tokens in three positions; a 1x2 one two in two
    # A prefix ending inside the first picture, before the second: the same positions as far as it goes.
    assert positions(opened[:5], [(2, 3), (1, 2)], VISION_BOS).tolist() == pos[:, 0, :5].tolist()
    plain = positions([5, AUDIO_BOS] + [-1] * 9 + [AUDIO_EOS], [], VISION_BOS)
    assert plain.tolist() == [list(range(12))] * 3 and behind([]) == 0


@pytest.mark.parametrize("chunk", [1, 2, 3, 120])
def test_chunks_cover_the_codes_once(tmp_path, chunk):
    make(tmp_path)
    prompt = [5, 17, 42, 9, 77, 3, 100]
    _, wav = cesium_run(
        tmp_path, prompt, thinker_new=5, talker_new=9, wav=CodeStamp(str(tmp_path), chunk=chunk, first=0)
    )
    codes = cesium_run.codes
    spoken = codes[: next((i for i, t in enumerate(codes) if t in (CODEC_PAD, CODEC_END)), len(codes))]
    assert len(spoken) >= 3
    assert (wav * 32767).round().int().tolist() == [c for c in spoken for _ in range(STAMP)]


@pytest.mark.parametrize("overlap, first", [(False, 0), (True, 0), (True, 4)])
def test_requests_together_sound_as_alone(tmp_path, overlap, first):
    """Two sessions at once: the talker and token2wav batch their rows, and each stream is what it is alone,
    with token2wav on a thread of its own and its chunks growing from a short first one too."""
    make(tmp_path)
    prompts = [[5, 17, 42, 9, 77, 3, 100], [7, 7, 1, 90, 12]]
    alone = [cesium_run(tmp_path, p, thinker_new=5, talker_new=6) for p in prompts]
    together = cesium_runs(tmp_path, prompts, thinker_new=5, talker_new=6, overlap=overlap, first=first)
    for (text, wav), (text2, wav2) in zip(alone, together):
        assert text == text2
        torch.testing.assert_close(wav2, wav, atol=1e-4, rtol=0)


@pytest.mark.parametrize("max_num_batched_tokens", [64, 3])
def test_text_and_audio_match_transformers(tmp_path, max_num_batched_tokens):
    model = make(tmp_path)
    prompt = [5, 17, 42, 9, 77, 3, 100]
    hf_text, hf_wav = hf_run(model, prompt, thinker_new=5, talker_new=6)
    text, wav = cesium_run(tmp_path, prompt, thinker_new=5, talker_new=6, max_num_batched_tokens=max_num_batched_tokens)
    assert text == hf_text
    assert wav.numel() == hf_wav.numel() and wav.numel() > 0
    torch.testing.assert_close(wav, hf_wav.float(), atol=2e-3, rtol=0)


def vocoder(path, device="cpu", **kw):
    """A bound Token2Wav on the tiny model."""
    wav = Token2Wav(str(path), **kw)
    engine = Engine(device, memory=64 * MB, chunk_bytes=chunk_for([wav]))
    engine.add(wav)
    return wav


class NoEos(Token2Wav):
    """The random talker says the end-of-speech codes like any other; here nothing ends the audio."""

    def bind(self, b):
        super().bind(b)
        self.eos = set()


@pytest.mark.parametrize("chunk, first", [(2, 0), (48, 4)])  # many seams; a short first chunk growing to 48
@torch.inference_mode()
def test_chunks_are_the_whole_sequence(tmp_path, chunk, first):
    """Chunk by chunk, with context and position-stamped noise, the audio is what one pass over all the codes gives."""
    make(tmp_path)
    prompt = [5, 17, 42, 9, 77, 3, 100]
    # The tiny DiT's block is two codes; small chunks with 84 codes of context exercise many seams.
    chunked = cesium_run(
        tmp_path, prompt, thinker_new=4, talker_new=60, eos=[], wav=NoEos(str(tmp_path), chunk=chunk, first=first)
    )[1]
    codes = cesium_run.codes
    wav = vocoder(tmp_path)
    mel = wav.mel([Chunk(codes, 0, len(codes), "tiny", False, wav.noise(1, 0, len(codes)))])[0]
    whole = wav.model.code2wav_bigvgan_model(mel).reshape(-1)
    assert chunked.numel() == whole.numel() == len(codes) * wav.samples_per_code
    torch.testing.assert_close(chunked, whole.clamp(-1, 1), atol=2e-3, rtol=0)


@torch.inference_mode()
def test_sampling_loop_matches_transformers(tmp_path):
    """Our RK4 over the sway schedule is transformers' `sample`, given the same noise."""
    make(tmp_path)
    wav = vocoder(tmp_path)
    spk = wav.speakers["tiny"]
    codes = torch.randint(0, 40, (1, 9))
    torch.manual_seed(3)
    expected = wav.model.code2wav_dit_model.sample(spk["cond"], spk["ref_mel"], codes, num_steps=10, guidance_scale=0.5)
    torch.manual_seed(3)
    noise = torch.randn(18, 8)
    torch.testing.assert_close(
        wav.mel([Chunk(codes[0].tolist(), 0, 9, "tiny", False, noise)])[0], expected, atol=1e-5, rtol=1e-5
    )


@torch.inference_mode()
def test_chunks_synthesized_together_match_alone(tmp_path):
    """Chunks of one voice go through the DiT as a batch, padded to one length: each mel is its own."""
    make(tmp_path)
    wav = vocoder(tmp_path)
    torch.manual_seed(6)
    chunks = [
        Chunk(torch.randint(0, 40, (n,)).tolist(), 0, n, "tiny", True, torch.randn(2 * n, 8)) for n in (12, 9, 12)
    ]
    alone = [wav.mel([c])[0] for c in chunks]
    together = wav.mel(chunks)
    for a, b in zip(alone, together):
        torch.testing.assert_close(b, a, atol=1e-5, rtol=1e-5)
    # And through synthesize(): the vocoder takes equal spans together.
    pcm = wav.synthesize(chunks)
    assert [len(p) for p in pcm] == [n * wav.samples_per_code * 2 for n in (12, 9, 12)]
    assert pcm == [wav.synthesize([c])[0] for c in chunks]


@pytest.mark.gpu
@torch.inference_mode()
def test_captured_sampling_matches_eager(tmp_path):
    """A chunk with its full right context goes through the padded graph; same noise, same mel."""
    make(tmp_path)
    wav = vocoder(tmp_path, "cuda", dit_dtype=torch.float32)  # exact in float32; bf16 is checked against it below
    n = wav.chunk + wav.context
    codes = torch.randint(0, 40, (1, n), device="cuda")
    torch.manual_seed(5)
    noise = torch.randn(1, 2 * n, 8, device="cuda")
    whole = Chunk(codes[0].tolist(), 48, 48 + wav.chunk, "tiny", True, noise[0])
    eager = wav.mel([whole])[0]
    captured = wav.mel([whole], graph=True)[0]
    torch.testing.assert_close(captured, eager, atol=1e-4, rtol=1e-4)
    # Shorter codes are padded to the graph's shape; the pad is beyond the chunk's lookahead.
    torch.manual_seed(5)
    short = Chunk(codes[0, : n - 24].tolist(), 48, n - 48, "tiny", True, torch.randn(2 * (n - 24), 8, device="cuda"))
    eager = wav.mel([short])[0]
    captured = wav.mel([short], graph=True)[0]
    torch.testing.assert_close(captured[:, :, : 2 * (n - 48)], eager[:, :, : 2 * (n - 48)], atol=1e-4, rtol=1e-4)
    # Three chunks at once go through the four-row bucket, each as alone.
    together = wav.mel([whole, short, whole], graph=True)
    torch.testing.assert_close(together[0], captured_whole := wav.mel([whole], graph=True)[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(together[2], captured_whole, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(together[1], captured, atol=1e-5, rtol=1e-5)
    # And through synthesize(): the padded path yields the chunk's samples.
    a = wav.synthesize([whole])[0]
    assert len(a) == wav.chunk * wav.samples_per_code * 2 and wav.samples_per_code == 8


@pytest.mark.gpu
@torch.inference_mode()
def test_a_bf16_dit_is_close_to_float32(tmp_path):
    """The DiT in bf16 against float32: the same mel to within a few percent."""
    make(tmp_path)
    wide, half = vocoder(tmp_path, "cuda"), vocoder(tmp_path, "cuda", dit_dtype=torch.bfloat16)
    assert half.dit_dtype == torch.bfloat16
    torch.manual_seed(8)
    n = half.chunk + half.context
    c = Chunk(
        torch.randint(0, 40, (n,)).tolist(), 48, 48 + half.chunk, "tiny", True, torch.randn(2 * n, 8, device="cuda")
    )
    a, b = wide.mel([c], graph=True)[0], half.mel([c], graph=True)[0]
    assert ((b - a).norm() / a.norm()).item() < 0.05


@pytest.mark.gpu
def test_towers_keep_rotary_frequencies_in_float32(tmp_path):
    """A bf16 encoder keeps the vision tower's rotary frequencies float32, as transformers does."""
    make(tmp_path)
    encoder = Encoder(str(tmp_path), dtype=torch.bfloat16)
    Engine("cuda", memory=64 * MB, chunk_bytes=chunk_for([encoder])).add(encoder)
    freqs = [t for n, t in encoder.eyes.named_buffers() if n.endswith("inv_freq")]
    assert freqs and all(t.dtype == torch.float32 and t.is_cuda for t in freqs)
    assert all(p.dtype == torch.bfloat16 for p in encoder.eyes.parameters())


@pytest.mark.gpu
def test_graphs_match_transformers_on_cuda(tmp_path):
    """Decode through the captured graphs: the thinker's hidden states and the talker's fed inputs."""
    model = make(tmp_path, head_dim=16).cuda()
    prompt = [5, 17, 42, 9, 77, 3, 100]
    hf_text, hf_wav = hf_run(model, prompt, thinker_new=6, talker_new=8)
    text, wav = cesium_run(
        tmp_path, prompt, thinker_new=6, talker_new=8, device="cuda", tpp=16
    )  # the kernels' smallest page
    assert text == hf_text
    assert wav.numel() == hf_wav.numel()
    torch.testing.assert_close(wav, hf_wav.float(), atol=2e-3, rtol=0)
