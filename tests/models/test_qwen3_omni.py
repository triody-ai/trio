"""Qwen3-Omni thinker -> talker (with its code predictor) -> code2wav against transformers on a tiny random model."""

import pytest
import torch

from support.qwen3_omni import (
    ASSISTANT,
    CODES,
    EOS,
    GROUPS,
    IM_END,
    IM_START,
    NEWLINE,
    SPEAKERS,
    USER,
    chat,
    make,
)
from trio_engine.recipe import START

transformers = pytest.importorskip("transformers")

MB = 1 << 20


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


def trio_run(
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
    from trio_engine import pipeline
    from trio_engine.engine import Engine, chunk_for
    from trio_engine.models.qwen3_omni import Code2Wav, Talker, Thinker

    steppers = [
        Thinker(str(path), dtype=torch.float32, tokens_per_page=tpp),
        Talker(str(path), dtype=torch.float32, tokens_per_page=tpp),
        Code2Wav(str(path), chunk=chunk, context=context, first=first),
    ]
    engine = Engine(START, device, memory=64 * MB, chunk_bytes=chunk_for(steppers), overlap=overlap)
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
    text, codes, wav = trio_run(tmp_path, PROMPT, thinker_new=6, talker_new=9)
    assert text == hf_text
    assert codes.tolist() == hf_codes.tolist()
    torch.testing.assert_close(wav, hf_wav.clamp(-1, 1), atol=2e-3, rtol=0)


@pytest.mark.parametrize("chunk, first", [(2, 1), (4, 2), (3, 3)])
def test_chunks_are_the_whole_decode(tmp_path, chunk, first):
    """Frames decoded a few at a time, with all the frames before them as context, are the whole decode: the
    decoder is causal, so a chunk's samples are final up to its right edge."""
    model = make(tmp_path)
    _, _, hf_wav = hf_run(model, PROMPT, thinker_new=6, talker_new=12)
    _, _, wav = trio_run(tmp_path, PROMPT, thinker_new=6, talker_new=12, chunk=chunk, first=first)
    torch.testing.assert_close(wav, hf_wav.clamp(-1, 1), atol=2e-3, rtol=0)


@pytest.mark.parametrize("overlap", [False, True])
def test_two_devices_answer_as_one(tmp_path, overlap):
    """The thinker in one arena, the talker and code2wav in another (two pools of one allocator), with and
    without a worker per device: the answer one device gives."""
    make(tmp_path)
    one_text, one_codes, one_wav = trio_run(tmp_path, PROMPT, thinker_new=6, talker_new=9)
    text, codes, wav = trio_run(tmp_path, PROMPT, thinker_new=6, talker_new=9, device="cpu,cpu", overlap=overlap)
    assert text == one_text and codes.tolist() == one_codes.tolist()
    torch.testing.assert_close(wav, one_wav, atol=1e-4, rtol=0)


def test_a_conversation_is_heard_in_its_user_turns(tmp_path):
    """The talker reads the user turns only: the system turn and earlier answers are not its to hear."""
    model = make(tmp_path)
    earlier = [IM_START, ASSISTANT, NEWLINE, 8, 8, 3, IM_END, NEWLINE]  # an answer already given
    prompt = chat(("system", [5, 6]), ("user", [17, 42]))[:-3] + earlier + chat(("user", [61, 2, 9]))
    hf_text, hf_codes, hf_wav = hf_run(model, prompt, thinker_new=5, talker_new=8, speaker="Chelsie")
    text, codes, wav = trio_run(tmp_path, prompt, thinker_new=5, talker_new=8, speaker="chelsie")
    assert text == hf_text and codes.tolist() == hf_codes.tolist()
    torch.testing.assert_close(wav, hf_wav.clamp(-1, 1), atol=2e-3, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("again", [0, 1])  # a second engine in the same process
def test_graphs_on_cuda_answer_as_the_cpu(tmp_path, monkeypatch, again):
    """The thinker, the talker and the code predictor through their CUDA graphs: the text, codes and audio the
    same checkpoint gives on the CPU, where they are transformers'."""
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    make(tmp_path, head_dim=16)
    cpu_text, cpu_codes, cpu_wav = trio_run(tmp_path, PROMPT, thinker_new=6, talker_new=12, tpp=16)
    text, codes, wav = trio_run(tmp_path, PROMPT, thinker_new=6, talker_new=12, tpp=16, device="cuda")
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
    cpu_text, cpu_codes, cpu_wav = trio_run(tmp_path, PROMPT, thinker_new=6, talker_new=12, tpp=16)
    text, codes, wav = trio_run(tmp_path, PROMPT, thinker_new=6, talker_new=12, tpp=16, device="cuda:0,cuda:1")
    assert text == cpu_text
    assert codes.tolist() == cpu_codes.tolist(), (codes[:, :4].tolist(), cpu_codes[:, :4].tolist())
    torch.testing.assert_close(wav, cpu_wav, atol=2e-3, rtol=0)


@pytest.mark.gpu
@torch.inference_mode()
def test_predictor_graph_matches_eager(tmp_path):
    """The code predictor replayed from its graph gives the codes its eager run gives, for a partly filled bucket."""
    from trio_engine.batch import Sampling
    from trio_engine.engine import Engine, chunk_for
    from trio_engine.models.qwen3_omni import Talker, Thinker

    make(tmp_path, head_dim=16)
    thinker, talker = (
        Thinker(str(tmp_path), dtype=torch.float32, tokens_per_page=16),
        Talker(str(tmp_path), dtype=torch.float32, tokens_per_page=16),
    )
    engine = Engine(START, "cuda", memory=64 * MB, chunk_bytes=chunk_for([thinker, talker]))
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
    from trio_engine import pipeline
    from trio_engine.engine import Engine, chunk_for
    from trio_engine.models.qwen3_omni import Code2Wav, Talker, Thinker

    make(tmp_path)
    prompts = [PROMPT, chat(("user", [61, 2, 9, 9]))]
    alone = [trio_run(tmp_path, p, thinker_new=6, talker_new=10, context=4, chunk=4) for p in prompts]
    steppers = [
        Thinker(str(tmp_path), dtype=torch.float32, tokens_per_page=4),
        Talker(str(tmp_path), dtype=torch.float32, tokens_per_page=4),
        Code2Wav(str(tmp_path), chunk=4, context=4),
    ]
    engine = Engine(START, "cpu", memory=64 * MB, chunk_bytes=chunk_for(steppers))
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
    from trio_engine.engine import Engine, chunk_for
    from trio_engine.models.qwen3_omni import Code2Wav

    make(tmp_path, head_dim=16)
    wav = Code2Wav(str(tmp_path))
    Engine(START, "cuda", memory=64 * MB, chunk_bytes=chunk_for([wav])).add(wav)
    assert wav.graphs
    g = torch.Generator(device="cuda").manual_seed(0)
    for B, L in [(1, 1), (3, 7), (16, 50), (5, 33)]:
        codes = torch.randint(0, CODES, (B, GROUPS, L), device="cuda", generator=g)
        eager = wav.model(codes).reshape(B, -1)
        torch.testing.assert_close(wav.decode(codes), eager, atol=1e-4, rtol=0)
