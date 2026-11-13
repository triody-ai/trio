"""Qwen3-Omni thinker -> talker (with its code predictor) -> code2wav against transformers on a tiny random model."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

MB = 1 << 20
# Text side: the template's tokens and the talker's text markers, inside a small vocabulary.
IM_START, IM_END, USER, ASSISTANT, SYSTEM, NEWLINE = 240, 241, 242, 243, 244, 10
TTS_PAD, TTS_BOS, TTS_EOS = 245, 246, 247
# Codec side: 32 codes per codebook, the specials after them (transformers suppresses all but EOS from vocab - 1024).
CODES, GROUPS = 32, 4
TALKER_VOCAB = 1024 + CODES
PAD, BOS, EOS, NOTHINK, THINK_BOS, THINK_EOS = 1032, 1033, 1034, 1035, 1036, 1037
SPEAKERS = {"ethan": 1040, "chelsie": 1041}


def make(path, head_dim=8):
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
        n_window=4,
        n_window_infer=8,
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


def hf_run(model, prompt, thinker_new, talker_new, speaker="Ethan"):
    """transformers' answer, greedy everywhere: the text, the codes [groups, frames] and the audio."""
    torch.manual_seed(1)
    codes = []
    decode = model.code2wav.chunked_decode

    def keep(c, *a, **k):
        codes.append(c.clone())
        return decode(c, *a, **k)

    model.code2wav.chunked_decode = keep
    try:
        with torch.no_grad():
            text, wav = model.generate(
                input_ids=torch.tensor([prompt]),
                speaker=speaker,
                thinker_max_new_tokens=thinker_new,
                talker_max_new_tokens=talker_new,
                talker_do_sample=False,
                thinker_do_sample=False,
            )
    finally:
        model.code2wav.chunked_decode = decode
    return text[0, len(prompt) :].tolist(), codes[0][0], wav.reshape(-1)


def cesium_run(
    path,
    prompt,
    thinker_new,
    talker_new,
    speaker="ethan",
    context=64,
    chunk=25,
    first=1,
    tpp=4,
    device="cpu",
    overlap=None,
):
    """Run the pipeline, greedy everywhere: the text, the codes [groups, frames] and the audio.  code2wav decodes
    `chunk` frames a step, the first `first`, each with `context` frames before it (by default more than any
    test's answer: every chunk sees all that came before, as transformers' one decode does).  On several
    devices the thinker has the first, the talker and code2wav the last."""
    from cesium import pipeline
    from cesium.engine import Engine, chunk_for
    from cesium.models.qwen3_omni import Code2Wav, Talker, Thinker

    steppers = [
        Thinker(str(path), dtype=torch.float32, tokens_per_page=tpp),
        Talker(str(path), dtype=torch.float32, tokens_per_page=tpp),
        Code2Wav(str(path), chunk=chunk, context=context, first=first),
    ]
    engine = Engine(device, memory=64 * MB, chunk_bytes=chunk_for(steppers), overlap=overlap)
    last = len(engine.devices) - 1
    for i, s in enumerate(steppers):
        engine.add(s, device=0 if i == 0 else last, emit_device=last if i == 0 else None)
    p = pipeline.qwen3_omni()
    p.output(p.stream("talker.codes"))
    t, k = "thinker", "talker"
    users = user_spans(prompt)
    events = []
    engine.open(
        p,
        {t: ("tokens", prompt), k: ("tokens", [-1] * (sum(e - s for s, e in zip(users[::2], users[1::2])) + 9))},
        {
            t: {"max_new": thinker_new, "eos": [IM_END], "temperature": 0.0},
            k: {"max_new": talker_new, "eos": [EOS], "temperature": 0.0, "repetition_penalty": 1.05},
        },
        conds={t: ("tokens", [*prompt[-3:], *users]), k: ("tokens", [SPEAKERS[speaker]])},
        on_event=events.append,
    )
    torch.manual_seed(1)
    while engine.step():
        pass
    assert events[-1][0] == "finished", events[-1]
    text = [e[5][1][0] for e in events if e[0] == "output" and e[2] == "thinker.text"]
    frames = [e[5][1] for e in events if e[0] == "output" and e[2] == "talker.codes" and len(e[5][1]) == GROUPS]
    pcm = b"".join(e[5][1] for e in events if e[0] == "output" and e[2] == "code2wav.audio")
    return text, torch.tensor(frames).t(), torch.frombuffer(bytearray(pcm), dtype=torch.int16).float() / 32767


def user_spans(prompt):
    """The prompt spans of user turns, as transformers finds them: from a turn's <|im_start|> to the next one."""
    starts = [i for i, t in enumerate(prompt) if t == IM_START] + [len(prompt)]
    spans = []
    for a, b in zip(starts, starts[1:]):
        if prompt[a + 1] == USER:
            spans += [a, b]
    return spans


PROMPT = chat(("system", [5, 6]), ("user", [17, 42, 9]))


def test_text_codes_and_audio_match_transformers(tmp_path):
    model = make(tmp_path)
    hf_text, hf_codes, hf_wav = hf_run(model, PROMPT, thinker_new=6, talker_new=9)
    text, codes, wav = cesium_run(tmp_path, PROMPT, thinker_new=6, talker_new=9)
    assert text == hf_text
    assert codes.tolist() == hf_codes.tolist()
    torch.testing.assert_close(wav, hf_wav.clamp(-1, 1), atol=2e-3, rtol=0)


@pytest.mark.parametrize("chunk, first", [(2, 1), (4, 2), (3, 3)])
def test_chunks_are_the_whole_decode(tmp_path, chunk, first):
    """Frames decoded a few at a time, with all the frames before them as context, are the whole decode: the
    decoder is causal, so a chunk's samples are final up to its right edge."""
    model = make(tmp_path)
    _, _, hf_wav = hf_run(model, PROMPT, thinker_new=6, talker_new=12)
    _, _, wav = cesium_run(tmp_path, PROMPT, thinker_new=6, talker_new=12, chunk=chunk, first=first)
    torch.testing.assert_close(wav, hf_wav.clamp(-1, 1), atol=2e-3, rtol=0)


@pytest.mark.parametrize("overlap", [False, True])
def test_two_devices_answer_as_one(tmp_path, overlap):
    """The thinker in one arena, the talker and code2wav in another (two pools of one allocator), with and
    without a worker per device: the answer one device gives."""
    make(tmp_path)
    one_text, one_codes, one_wav = cesium_run(tmp_path, PROMPT, thinker_new=6, talker_new=9)
    text, codes, wav = cesium_run(tmp_path, PROMPT, thinker_new=6, talker_new=9, device="cpu,cpu", overlap=overlap)
    assert text == one_text and codes.tolist() == one_codes.tolist()
    torch.testing.assert_close(wav, one_wav, atol=1e-4, rtol=0)


def test_a_conversation_is_heard_in_its_user_turns(tmp_path):
    """The talker reads the user turns only: the system turn and earlier answers are not its to hear."""
    model = make(tmp_path)
    earlier = [IM_START, ASSISTANT, NEWLINE, 8, 8, 3, IM_END, NEWLINE]  # an answer already given
    prompt = chat(("system", [5, 6]), ("user", [17, 42]))[:-3] + earlier + chat(("user", [61, 2, 9]))
    hf_text, hf_codes, hf_wav = hf_run(model, prompt, thinker_new=5, talker_new=8, speaker="Chelsie")
    text, codes, wav = cesium_run(tmp_path, prompt, thinker_new=5, talker_new=8, speaker="chelsie")
    assert text == hf_text and codes.tolist() == hf_codes.tolist()
    torch.testing.assert_close(wav, hf_wav.clamp(-1, 1), atol=2e-3, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("again", [0, 1])  # a second engine in the same process
def test_graphs_on_cuda_answer_as_the_cpu(tmp_path, monkeypatch, again):
    """The thinker, the talker and the code predictor through their CUDA graphs: the text, codes and audio the
    same checkpoint gives on the CPU, where they are transformers'."""
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    make(tmp_path, head_dim=16)
    cpu_text, cpu_codes, cpu_wav = cesium_run(tmp_path, PROMPT, thinker_new=6, talker_new=12, tpp=16)
    text, codes, wav = cesium_run(tmp_path, PROMPT, thinker_new=6, talker_new=12, tpp=16, device="cuda")
    assert text == cpu_text
    assert codes.tolist() == cpu_codes.tolist(), (codes[:, :4].tolist(), cpu_codes[:, :4].tolist())
    torch.testing.assert_close(wav, cpu_wav, atol=2e-3, rtol=0)


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_two_gpus_answer_as_the_cpu(tmp_path, monkeypatch):
    """The thinker on one GPU, the talker and code2wav on the other, each device on a worker of its own: the
    text, codes and audio the same checkpoint gives on the CPU."""
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    make(tmp_path, head_dim=16)
    cpu_text, cpu_codes, cpu_wav = cesium_run(tmp_path, PROMPT, thinker_new=6, talker_new=12, tpp=16)
    text, codes, wav = cesium_run(tmp_path, PROMPT, thinker_new=6, talker_new=12, tpp=16, device="cuda:0,cuda:1")
    assert text == cpu_text
    assert codes.tolist() == cpu_codes.tolist(), (codes[:, :4].tolist(), cpu_codes[:, :4].tolist())
    torch.testing.assert_close(wav, cpu_wav, atol=2e-3, rtol=0)


@pytest.mark.gpu
@torch.inference_mode()
def test_predictor_graph_matches_eager(tmp_path):
    """The code predictor replayed from its graph gives the codes its eager run gives, for a partly filled bucket."""
    from cesium.batch import Sampling
    from cesium.engine import Engine, chunk_for
    from cesium.models.qwen3_omni import Talker, Thinker

    make(tmp_path, head_dim=16)
    thinker, talker = (
        Thinker(str(tmp_path), dtype=torch.float32, tokens_per_page=16),
        Talker(str(tmp_path), dtype=torch.float32, tokens_per_page=16),
    )
    engine = Engine("cuda", memory=64 * MB, chunk_bytes=chunk_for([thinker, talker]))
    engine.add(thinker)
    engine.add(talker)
    g = torch.Generator(device="cuda").manual_seed(0)
    hidden = torch.randn(3, 16, device="cuda", generator=g)
    first = torch.randn(3, 16, device="cuda", generator=g)
    # The batch's sampling, as a step hands it on: three greedy rows, which draw nothing from it.
    greedy = Sampling(
        rows=[0, 1, 2],
        temperature=torch.zeros(3),
        top_k=torch.zeros(3, dtype=torch.int32),
        top_p=torch.ones(3),
        penalty=torch.ones(3),
        penalties=[1.0] * 3,
        seen=[[]] * 3,
        all_greedy=True,
        any_top_k=False,
        max_top_k=0,
        any_top_p=False,
    )
    graphed = talker._predict(hidden, first, [True] * 3, greedy)
    eager = talker.predictor.buffers(3, torch.float32)
    eager["hidden"][:], eager["first"][:] = hidden, first
    codes, total = talker.predictor.predict(eager)
    assert graphed[0].tolist() == codes.tolist()
    torch.testing.assert_close(graphed[1], total)


def test_requests_together_sound_as_alone(tmp_path):
    """Two answers at once: the talker batches its rows, code2wav its equal windows; each is what it is alone."""
    from cesium import pipeline
    from cesium.engine import Engine, chunk_for
    from cesium.models.qwen3_omni import Code2Wav, Talker, Thinker

    make(tmp_path)
    prompts = [PROMPT, chat(("user", [61, 2, 9, 9]))]
    alone = [cesium_run(tmp_path, p, thinker_new=6, talker_new=10, context=4, chunk=4) for p in prompts]
    steppers = [
        Thinker(str(tmp_path), dtype=torch.float32, tokens_per_page=4),
        Talker(str(tmp_path), dtype=torch.float32, tokens_per_page=4),
        Code2Wav(str(tmp_path), chunk=4, context=4),
    ]
    engine = Engine("cpu", memory=64 * MB, chunk_bytes=chunk_for(steppers))
    for s in steppers:
        engine.add(s)
    p = pipeline.qwen3_omni()
    t, k = "thinker", "talker"
    events = []
    for prompt in prompts:
        users = user_spans(prompt)
        engine.open(
            p,
            {t: ("tokens", prompt), k: ("tokens", [-1] * (sum(e - s for s, e in zip(users[::2], users[1::2])) + 9))},
            {
                t: {"max_new": 6, "eos": [IM_END], "temperature": 0.0},
                k: {"max_new": 10, "eos": [EOS], "temperature": 0.0, "repetition_penalty": 1.05},
            },
            conds={t: ("tokens", [*prompt[-3:], *users]), k: ("tokens", [SPEAKERS["ethan"]])},
            on_event=events.append,
        )
    while engine.step():
        pass
    for session, (text, _, wav) in zip(sorted({e[1] for e in events}), alone):
        assert [e[5][1][0] for e in events if e[0] == "output" and e[1] == session and e[2] == "thinker.text"] == text
        pcm = b"".join(e[5][1] for e in events if e[0] == "output" and e[1] == session and e[2] == "code2wav.audio")
        torch.testing.assert_close(
            torch.frombuffer(bytearray(pcm), dtype=torch.int16).float() / 32767, wav, atol=1e-4, rtol=0
        )


@pytest.mark.gpu
@torch.inference_mode()
def test_code2wav_graphs_are_the_eager_decode(tmp_path):
    """Captured decodes, the codes padded on the right to the graph's length, give the eager decode's samples."""
    from cesium.engine import Engine, chunk_for
    from cesium.models.qwen3_omni import Code2Wav

    make(tmp_path, head_dim=16)
    wav = Code2Wav(str(tmp_path))
    Engine("cuda", memory=64 * MB, chunk_bytes=chunk_for([wav])).add(wav)
    assert wav.graphs
    g = torch.Generator(device="cuda").manual_seed(0)
    for B, L in [(1, 1), (3, 7), (16, 50), (5, 33)]:
        codes = torch.randint(0, CODES, (B, GROUPS, L), device="cuda", generator=g)
        eager = wav.model(codes).reshape(B, -1)
        torch.testing.assert_close(wav.decode(codes), eager, atol=1e-4, rtol=0)
