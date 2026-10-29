"""Qwen2.5-Omni thinker -> talker -> token2wav against transformers on a tiny random model."""

import json

import pytest
import torch

from omni import plan
from omni.engine import Engine, chunk_for
from omni.models.qwen_omni import AudioEncoder, Talker, Thinker, Token2Wav, configs

transformers = pytest.importorskip("transformers")

MB = 1 << 20
TEXT_BOS, TEXT_EOS, TEXT_PAD = 250, 251, 249
CODEC_PAD, CODEC_BOS, CODEC_END, CODEC_MASK = 32, 33, 34, 36
AUDIO, AUDIO_BOS, AUDIO_EOS = 200, 201, 202


def make(path, head_dim=8):
    from transformers import Qwen2_5OmniConfig, Qwen2_5OmniForConditionalGeneration

    torch.manual_seed(0)
    # Text-only positions: the three mrope axes coincide, their sections just have to add up to the rotary half.
    mrope = {"mrope_section": [head_dim // 4, head_dim // 8, head_dim // 8], "rope_type": "default", "type": "default"}
    text = dict(vocab_size=256, hidden_size=4 * head_dim, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2, max_position_embeddings=512, rope_theta=10000.0, rope_scaling=mrope)
    audio = dict(num_mel_bins=8, encoder_layers=1, encoder_attention_heads=2, encoder_ffn_dim=16, d_model=16,
                 output_dim=32, max_source_positions=16, n_window=4)
    vision = dict(depth=1, embed_dim=16, hidden_size=16, intermediate_size=16, num_heads=2, out_hidden_size=32,
                  patch_size=14, spatial_merge_size=2, temporal_patch_size=2, in_chans=3, hidden_act="silu",
                  fullatt_block_indexes=[0], window_size=28)
    talker = dict(vocab_size=40, embedding_size=4 * head_dim, hidden_size=2 * head_dim, intermediate_size=32, num_hidden_layers=2,
                  num_attention_heads=2, num_key_value_heads=1, head_dim=head_dim, max_position_embeddings=512,
                  rope_theta=10000.0, rope_scaling=mrope,
                  tts_text_start_token_id=TEXT_BOS, tts_text_end_token_id=TEXT_EOS, tts_text_pad_token_id=TEXT_PAD,
                  tts_codec_start_token_id=CODEC_BOS, tts_codec_end_token_id=CODEC_END, tts_codec_pad_token_id=CODEC_PAD,
                  tts_codec_mask_token_id=CODEC_MASK)
    dit = dict(hidden_size=16, num_hidden_layers=2, num_attention_heads=2, ff_mult=2, emb_dim=8, head_dim=8,
               max_position_embeddings=512, block_size=4, look_ahead_layers=[1], look_backward_layers=[0], repeats=2,
               num_embeds=41, mel_dim=8, dropout=0.0, enc_emb_dim=8, enc_dim=8, enc_channels=[8, 8, 8, 8, 24],
               enc_kernel_sizes=[5, 3, 3, 3, 1], enc_dilations=[1, 2, 3, 4, 1], enc_attention_channels=8,
               enc_res2net_scale=2, enc_se_channels=8)
    bigvgan = dict(mel_dim=8, upsample_initial_channel=16, resblock_kernel_sizes=[3], resblock_dilation_sizes=[[1, 3, 5]],
                   upsample_rates=[2, 2], upsample_kernel_sizes=[4, 4])
    cfg = Qwen2_5OmniConfig(
        thinker_config=dict(text_config=text, audio_config=audio, vision_config=vision,
                            vision_start_token_id=252, vision_end_token_id=253,
                            audio_token_index=AUDIO, audio_start_token_id=AUDIO_BOS, audio_end_token_id=AUDIO_EOS),
        talker_config=talker,
        token2wav_config=dict(dit_config=dit, bigvgan_config=bigvgan),
    )
    model = Qwen2_5OmniForConditionalGeneration(cfg).eval()
    model.speaker_map = {"tiny": {"bos_token": TEXT_BOS, "cond": torch.randn(1, 8), "ref_mel": torch.randn(1, 12, 8)}}
    model.save_pretrained(path, safe_serialization=True)
    torch.save(model.speaker_map, path / "spk_dict.pt")
    (path / "preprocessor_config.json").write_text(json.dumps(dict(
        feature_extractor_type="WhisperFeatureExtractor", feature_size=audio["num_mel_bins"], sampling_rate=16000,
        hop_length=160, chunk_length=300, n_fft=400, padding_value=0.0, return_attention_mask=True)))
    return model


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


def hf_run(model, prompt, thinker_new, talker_new, eos=255, audio=None):
    """transformers' answer; `audio` is a clip's mel features [bins, frames]."""
    torch.manual_seed(1)
    extra = {}
    if audio is not None:
        extra = {"input_features": audio[None].to(model.device),
                 "feature_attention_mask": torch.ones(1, audio.shape[1], dtype=torch.long, device=model.device)}
    with torch.no_grad():
        text, wav = model.generate(
            input_ids=torch.tensor([prompt], device=model.device), speaker="tiny", thinker_max_new_tokens=thinker_new,
            talker_max_new_tokens=talker_new, talker_do_sample=False, thinker_do_sample=False,
            talker_eos_token_id=[CODEC_PAD, CODEC_END], thinker_eos_token_id=eos, **extra,
        )
    return text[0, len(prompt):].tolist(), wav.cpu()


def omni_run(path, prompt, thinker_new, talker_new, max_tokens=64, device="cpu", wav=None, chunk=120, tpp=4,
             eos=(CODEC_PAD, CODEC_END), audio=None):
    """Run the plan; `audio` is a clip's samples at 16 kHz, whose tokens sit at AUDIO in the prompt."""
    steppers = [Thinker(str(path), dtype=torch.float32, tokens_per_page=tpp, max_tokens=max_tokens),
                Talker(str(path), dtype=torch.float32, tokens_per_page=tpp, max_tokens=max_tokens), wav or Token2Wav(str(path))]
    if audio is not None:
        encoder = AudioEncoder(str(path), dtype=torch.float32)
        steppers.insert(0, encoder)
    engine = Engine(device, memory=64 * MB, chunk_bytes=chunk_for(steppers))
    for s in steppers:
        engine.add(s)
    p = plan.qwen_omni(chunk=chunk, listen="encoder" if audio is not None else None)
    p.outputs.append(p.node("talker"))
    t, k, w = p.node("thinker"), p.node("talker"), p.node("wav")
    inputs = None
    if audio is not None:
        prompt = [-1 if x == AUDIO else x for x in prompt]
        inputs = {p.node("audio"): [(("bytes", audio.numpy().tobytes()), encoder.tokens(audio.numel()))]}
    events = []
    engine.submit(
        p,
        {t: ("tokens", prompt), k: ("tokens", [-1] * (len(prompt) + 2))},
        {t: {"max_new": thinker_new, "eos": [255], "temperature": 0.0},
         k: {"max_new": talker_new, "eos": list(eos), "temperature": 0.0, "repetition_penalty": 1.05}},
        conds={t: ("tokens", [TEXT_BOS]), w: ("tokens", [0])},
        on_event=events.append,
        inputs=inputs,
    )
    torch.manual_seed(1)
    while engine.step():
        pass
    text = [e[5][1][0] for e in events if e[0] == "output" and e[2] == t]
    pcm = b"".join(e[5][1] for e in events if e[0] == "output" and e[2] == w)
    assert events[-1][0] == "finished", events[-1]
    omni_run.codes = [e[5][1][0] for e in events if e[0] == "output" and e[2] == k]
    return text, torch.frombuffer(bytearray(pcm), dtype=torch.int16).float() / 32767


STAMP = 8  # samples per code in the stamp vocoder


class CodeStamp(Token2Wav):
    """Every code becomes STAMP samples holding its id: the chunking is what is under test."""

    def bind(self, b):
        _, talker, _ = configs(self.path)
        self.eos = {talker["tts_codec_pad_token_id"], talker["tts_codec_end_token_id"]}
        self.samples_per_code = STAMP
        self.graphs = {}

    def noise(self, request, lo, n):
        return None

    def audio(self, codes, start, end, name, whole=False, noise=None):
        return torch.tensor(codes[start:end], dtype=torch.int16).repeat_interleave(STAMP).numpy().tobytes()


@pytest.mark.parametrize("samples, n", [(5920, 9), (6081, 10)])  # 37 frames, and 39
def test_audio_in_matches_transformers(tmp_path, samples, n):
    """A clip becomes audio tokens in the thinker's prompt; text and speech out match transformers on its features."""
    model = make(tmp_path)
    torch.manual_seed(2)
    clip = torch.rand(samples) * 2 - 1
    mel, n_hf = features(tmp_path, clip)
    assert n == n_hf == AudioEncoder(str(tmp_path)).tokens(samples)
    prompt = [5, 17, AUDIO_BOS] + [AUDIO] * n + [AUDIO_EOS, 42, 9]
    hf_text, hf_wav = hf_run(model, prompt, thinker_new=5, talker_new=6, audio=mel)
    text, wav = omni_run(tmp_path, prompt, thinker_new=5, talker_new=6, audio=clip)
    assert text == hf_text
    assert wav.numel() == hf_wav.numel() > 0
    torch.testing.assert_close(wav, hf_wav.float(), atol=2e-3, rtol=0)


@pytest.mark.parametrize("chunk", [1, 2, 3, 120])
def test_chunks_cover_the_codes_once(tmp_path, chunk):
    make(tmp_path)
    prompt = [5, 17, 42, 9, 77, 3, 100]
    _, wav = omni_run(tmp_path, prompt, thinker_new=5, talker_new=9, wav=CodeStamp(str(tmp_path)), chunk=chunk)
    codes = omni_run.codes
    spoken = codes[: next((i for i, t in enumerate(codes) if t in (CODEC_PAD, CODEC_END)), len(codes))]
    assert len(spoken) >= 3
    assert (wav * 32767).round().int().tolist() == [c for c in spoken for _ in range(STAMP)]


@pytest.mark.parametrize("max_tokens", [64, 3])
def test_text_and_audio_match_transformers(tmp_path, max_tokens):
    model = make(tmp_path)
    prompt = [5, 17, 42, 9, 77, 3, 100]
    hf_text, hf_wav = hf_run(model, prompt, thinker_new=5, talker_new=6)
    text, wav = omni_run(tmp_path, prompt, thinker_new=5, talker_new=6, max_tokens=max_tokens)
    assert text == hf_text
    assert wav.numel() == hf_wav.numel() and wav.numel() > 0
    torch.testing.assert_close(wav, hf_wav.float(), atol=2e-3, rtol=0)


def vocoder(path, device="cpu"):
    """A bound Token2Wav on the tiny model."""
    wav = Token2Wav(str(path))
    engine = Engine(device, memory=64 * MB, chunk_bytes=chunk_for([wav]))
    engine.add(wav)
    return wav


class NoEos(Token2Wav):
    """The random talker says the end-of-speech codes like any other; here nothing ends the audio."""

    def bind(self, b):
        super().bind(b)
        self.eos = set()


@torch.inference_mode()
def test_chunks_are_the_whole_sequence(tmp_path):
    """Chunk by chunk, with context and position-stamped noise, the audio is what one pass over all the codes gives."""
    make(tmp_path)
    prompt = [5, 17, 42, 9, 77, 3, 100]
    # The tiny DiT's block is two codes; 2-code chunks with 84 codes of context exercise many seams.
    chunked = omni_run(tmp_path, prompt, thinker_new=4, talker_new=60, chunk=2, eos=[], wav=NoEos(str(tmp_path)))[1]
    codes = omni_run.codes
    wav = vocoder(tmp_path)
    mel = wav.mel(torch.tensor([codes]), wav.speakers["tiny"], wav.noise(1, 0, len(codes)))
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
    noise = torch.randn(1, 18, 8)
    torch.testing.assert_close(wav.mel(codes, spk, noise), expected, atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
@torch.inference_mode()
def test_captured_sampling_matches_eager(tmp_path):
    """A chunk with its full right context goes through the padded graph; same noise, same mel."""
    make(tmp_path)
    wav = vocoder(tmp_path, "cuda")
    n = wav.chunk + wav.context
    codes = torch.randint(0, 40, (1, n), device="cuda")
    torch.manual_seed(5)
    noise = torch.randn(1, 2 * n, 8, device="cuda")
    eager = wav.mel(codes, wav.speakers["tiny"], noise)
    captured = wav.mel(codes, wav.speakers["tiny"], noise, graph=wav.graphs["tiny"])
    torch.testing.assert_close(captured, eager, atol=1e-4, rtol=1e-4)
    # Shorter codes are padded to the graph's shape; the pad is beyond the chunk's lookahead.
    short = codes[:, : n - 24]
    torch.manual_seed(5)
    noise = torch.randn(1, 2 * (n - 24), 8, device="cuda")
    eager = wav.mel(short, wav.speakers["tiny"], noise)
    captured = wav.mel(short, wav.speakers["tiny"], noise, graph=wav.graphs["tiny"])[:, :, : 2 * (n - 24)]
    torch.testing.assert_close(captured[:, :, : 2 * (n - 48)], eager[:, :, : 2 * (n - 48)], atol=1e-4, rtol=1e-4)
    # And through audio(): the padded path yields the chunk's samples.
    a = wav.audio(codes[0].tolist(), 48, 48 + wav.chunk, "tiny", whole=True)
    assert len(a) == wav.chunk * wav.samples_per_code * 2 and wav.samples_per_code == 8


@pytest.mark.gpu
def test_graphs_match_transformers_on_cuda(tmp_path):
    """Decode through the captured graphs: the thinker's hidden states and the talker's fed inputs."""
    model = make(tmp_path, head_dim=16).cuda()
    prompt = [5, 17, 42, 9, 77, 3, 100]
    hf_text, hf_wav = hf_run(model, prompt, thinker_new=6, talker_new=8)
    text, wav = omni_run(tmp_path, prompt, thinker_new=6, talker_new=8, device="cuda", tpp=16)  # the kernels' smallest page
    assert text == hf_text
    assert wav.numel() == hf_wav.numel()
    torch.testing.assert_close(wav, hf_wav.float(), atol=2e-3, rtol=0)
