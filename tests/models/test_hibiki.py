"""Hibiki against kyutai's own loop: `LMGen`, greedy, on a tiny random model in the release's layout, calls side by
side in one batch through the engine, each frame for frame the reference's, through the speaker hanging up and
the translation's end.  And, with the real weights on a GPU, the same against the release."""

import copy
import json
import os

import pytest
import torch

pytest.importorskip("moshi")
from moshi.models import lm as kyutai

from cesium import pipeline
from cesium.engine import Engine, chunk_for
from cesium.models import hibiki as hb
from cesium.recipe import START
from cesium.stepper import Binding, Manifest, Stepper
from support.hibiki import CARD, DEP_Q, N_Q, checkpoint, tiny_lm

MB = 1 << 20
HEARD = N_Q - DEP_Q


def reference(m: kyutai.LMModel, frames: list, context: int) -> list:
    """What kyutai's loop says for `frames`, then for the speaker hanging up (the end token on every codebook
    heard, then silence) until it says the end of its text or has said `context` frames more: (text, codes) a
    step, None where it says nothing yet."""
    gen = kyutai.LMGen(copy.deepcopy(m), use_sampling=False)
    said = []
    tail = [[CARD] * HEARD] + [list(hb.SILENCE[:HEARD])] * (context - 1)
    with torch.no_grad(), gen.streaming(1):
        for i, f in enumerate(frames + tail):
            out = gen.step(torch.tensor(f).view(1, HEARD, 1))
            if out is None:
                said.append(None)
                continue
            text, codes = int(out[0, 0, 0]), out[0, 1:, 0].tolist()
            if i >= len(frames) and text == hb.TEXT_EOS:
                break
            said.append((text, codes))
    return said


def walk(gen: kyutai.LMGen, heard: list, text: list, said: list, monkeypatch, ended: bool = True) -> list:
    """kyutai's loop walked along a call cesium translated, its sampler told each of cesium's choices: (kyutai's
    logits, cesium's choice), a choice each.  `heard`: the call's frames of codes; `text` and `said`: cesium's
    outputs, the text one longer, ending where the call did: on the end of text if `ended`, else at its window,
    where kyutai's own choice stands.  What kyutai samples at step s comes out at frame
    s + 2 (the text and the first codebook) or at frame s (the codebooks said two frames late); the codebooks of
    steps 0 and 1 are never said, nor read back, and kyutai's own choice stands for them."""
    from moshi.utils.compile import no_cuda_graph

    lm, n = gen.lm_model, len(said)
    texts = text[:-1] + [hb.TEXT_EOS if ended else None]
    told, seen = [], []

    def sample(logits, *_, **__):
        best = logits.argmax(-1)
        choice = told.pop(0)
        if choice is None:
            return best
        seen.append((logits.flatten().cpu(), choice))
        return torch.full_like(best, choice)

    heard_q = lm.num_codebooks - lm.dep_q - 1
    tail = [[lm.card] * heard_q] + [list(hb.SILENCE[:heard_q])] * n
    with monkeypatch.context() as m, torch.no_grad(), no_cuda_graph(), gen.streaming(1):
        m.setattr(kyutai, "sample_token", sample)
        for s, codes in enumerate((list(heard) + tail)[: n - 1]):
            told[:] = [texts[s + 2], said[s + 2][0] if s + 2 < n else None]
            told += [said[s][c] if s >= 2 else None for c in range(1, lm.dep_q)]
            gen.step(torch.tensor(codes, device=lm.device).view(1, -1, 1))
    return seen


class CodesEncoder(Stepper):
    """Stands in for Mimi's encoder: the microphone's elements are frames of `heard` codes already, one a page."""

    def __init__(self, heard: int = HEARD):
        self.heard = heard
        self.manifest = Manifest(
            name="mimi_enc", stride=1, max_num_batched_tokens=1 << 20, max_batch_size=8, emit=heard * 4
        )

    def bind(self, b: Binding) -> None:
        self.cls = b.emit_class
        self.pages = b.arena.pages(b.emit_class, (self.heard,), torch.int32)
        self.ppc = self.pages.shape[1]

    def step(self, steps):
        outs = []
        for r in steps:
            if not r.fresh:
                outs.append([])
                continue
            (codes,) = [v for pos, _, (_, v) in r.elements if pos >= r.to_pos - r.fresh]
            page = r.emit[0]
            self.pages[page // self.ppc, page % self.ppc] = torch.tensor(codes, dtype=torch.int32)
            outs.append([(("pages", self.cls, [page]), 1)])
        return outs


def test_hibiki_follows_lmgen_frame_for_frame(tmp_path, monkeypatch):
    """Every call's translation ends on the model's end of text, after an end said early in two of them (fed back
    as padding, as kyutai's loader has it); and each call is within its window, so what cesium keeps of it in
    pages of four is all the reference attends to."""
    want = follow_lmgen(tmp_path, monkeypatch, "rope_concat")
    assert all(len(w) < 40 for w in want)


def test_hibiki_reads_a_rope_that_pairs_neighbours(tmp_path, monkeypatch):
    """A checkpoint whose RoPE pairs neighbouring dimensions (kyutai's "rope", the first Hibiki's): its query and
    key rows reordered as they load."""
    follow_lmgen(tmp_path, monkeypatch, "rope", tokens_per_page=1)


def test_hibiki_slides_its_window_as_lmgen_does(tmp_path, monkeypatch):
    """A context shorter than the call: the model attends to the last `context` frames, the pages before them go
    back, and what it says is still the reference's.  Pages of five: the oldest page a call keeps holds frames
    the window has left, which the model does not attend to, as the reference's ring no longer has them."""
    follow_lmgen(tmp_path, monkeypatch, "rope_concat", context=24, n_frames=30, tokens_per_page=5)


def follow_lmgen(tmp_path, monkeypatch, positional, context=40, n_frames=12, tokens_per_page=4) -> list:
    monkeypatch.setattr(hb, "SILENCE", tuple(c % CARD for c in hb.SILENCE))  # the tiny model's codebooks are smaller
    m = tiny_lm(positional, context)
    checkpoint(m, tmp_path, positional, context)
    g = torch.Generator().manual_seed(9)
    # Three calls, the third joining while the others talk, each with its own speaker.
    calls = [torch.randint(0, CARD, (n_frames, HEARD), generator=g).tolist() for _ in range(3)]
    want = [reference(m, frames, context) for frames in calls]

    stepper = hb.Hibiki(str(tmp_path), dtype=torch.float32, tokens_per_page=tokens_per_page, max_batch_size=4)
    assert stepper.manifest.sliding_window == context
    steppers = [CodesEncoder(), stepper]
    engine = Engine(START, "cpu", memory=64 * MB, chunk_bytes=chunk_for(steppers))
    for s in steppers:
        engine.add(s)
    p = pipeline.personaplex(lm="hibiki")
    p.nodes.pop()  # no decoder here: the codes are the output
    p.streams = [s for s in p.streams if s.name != "mimi_dec.pcm"]
    p.outputs = [p.stream("hibiki.text"), p.stream("hibiki.codes")]

    events = [[] for _ in calls]
    sessions = [None] * len(calls)

    def dial(i):
        prompts, sampling, conds = stepper.open("")
        sampling["hibiki"]["temperature"] = 0.0
        sessions[i] = engine.open(p, prompts, sampling, conds=conds, on_event=events[i].append)

    dial(0)
    dial(1)
    for f in range(n_frames):
        if f == 5:
            dial(2)
        for i, frames in enumerate(calls):
            k = f - (5 if i == 2 else 0)
            if 0 <= k < n_frames:
                engine.append(sessions[i], "mic", [(("tokens", frames[k]), 1)])
        while engine.step():
            pass
    for i in (0, 1):
        engine.close(sessions[i], "mic")
    for k in range(n_frames - 5, n_frames):
        engine.append(sessions[2], "mic", [(("tokens", calls[2][k]), 1)])
        while engine.step():
            pass
    engine.close(sessions[2], "mic")
    while engine.step():
        pass

    silence = list(hb.SILENCE[:DEP_Q])
    for i, (ev, w) in enumerate(zip(events, want)):
        assert ev[-1] == ("finished", sessions[i]), ev[-3:]
        text = [e[5][1][0] for e in ev if e[0] == "output" and e[2] == "hibiki.text"]
        codes = [e[5][1] for e in ev if e[0] == "output" and e[2] == "hibiki.codes"]
        assert text[-1] == stepper.end_token
        # Silence while the reference says nothing yet, then what it says, frame for frame, to its end.
        expected = [(hb.TEXT_PAD, silence) if s is None else s for s in w]
        assert list(zip(text[:-1], codes)) == expected, f"call {i}"
        if i == 0:  # what the GPU test reads the release by: here every choice is exactly kyutai's own
            gen = kyutai.LMGen(copy.deepcopy(m), use_sampling=False)
            ended = len(codes) - n_frames < context  # else its tail ran to its window
            seen = walk(gen, calls[0], text, codes, monkeypatch, ended)
            assert seen and all(int(lg.argmax()) == c for lg, c in seen)
    assert len(engine) == 0
    return want


def test_a_call_is_told_nothing(tmp_path):
    """No prompt: a call's voice and instructions, which every client sends, change nothing of it."""
    checkpoint(tiny_lm(), tmp_path)
    stepper = hb.Hibiki(str(tmp_path), dtype=torch.float32, max_batch_size=4)
    assert stepper.open("NATF2", "You are a pirate.") == stepper.open("")
    prompts, _, conds = stepper.open("")
    assert prompts == {"hibiki": ("tokens", [])} and conds == {}


def test_config_is_read_from_the_release(tmp_path):
    """The release's own config.json says everything: what is read of it, against what kyutai's model makes."""
    checkpoint(tiny_lm(), tmp_path)
    cfg = hb.HibikiConfig.load(tmp_path)
    m = tiny_lm()
    assert (cfg.n_q, cfg.dep_q, cfg.heard, cfg.lag) == (N_Q, DEP_Q, HEARD, 2)
    assert cfg.kv_heads * 2 == cfg.heads and not cfg.interleaved
    assert cfg.ffn == m.transformer.layers[0].gating.linear_out.weight.shape[1]
    assert cfg.dep_ffn == m.depformer.layers[0].gating[0].linear_out.weight.shape[1]
    assert cfg.schedule == (0, 1, 2, 2) and cfg.dep_norm


@pytest.mark.parametrize(
    "key, value", [("conditioners", {"description": {}}), ("layer_scale", 0.01), ("text_card_out", 64)]
)
def test_a_release_cesium_does_not_run_is_refused(tmp_path, key, value):
    """A setting the stepper does not compute is refused when the config is read, not met at the first step."""
    checkpoint(tiny_lm(), tmp_path)
    c = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps(c | {key: value}))
    with pytest.raises(ValueError, match=key):
        hb.HibikiConfig.load(tmp_path)


MIMI = os.environ.get("CESIUM_MIMI")


@pytest.mark.skipif(not MIMI, reason="CESIUM_MIMI names no Mimi weights")
def test_silence_is_the_frame_mimi_says_most_for_silence():
    """`SILENCE`, what the model hears after the speaker has hung up: of a minute of zeros (past its first second),
    the frame Mimi codes most often."""
    import collections

    from moshi.models import loaders

    mimi = loaders.get_mimi(MIMI, device="cpu", num_codebooks=16)
    with torch.no_grad():
        codes = mimi.encode(torch.zeros(1, 1, hb.FRAME * 60))[0].T.tolist()
    frame, _ = collections.Counter(tuple(c) for c in codes[10:]).most_common(1)[0]
    assert frame == hb.SILENCE


HIBIKI, SPEECH = os.environ.get("CESIUM_HIBIKI"), os.environ.get("CESIUM_HIBIKI_SPEECH")


@pytest.mark.gpu
@pytest.mark.skipif(
    not (HIBIKI and SPEECH and torch.cuda.is_available()),
    reason="CESIUM_HIBIKI (the release's snapshot) and CESIUM_HIBIKI_SPEECH (a mono 24 kHz wav), on a GPU",
)
def test_the_release_says_what_kyutai_says(monkeypatch):
    """The release, in float32, against kyutai's `LMGen`: speech as kyutai's Mimi codes it, streamed, then the
    speaker hanging up, translated by cesium, greedy, to the end of its text.  Then kyutai's loop is walked along
    what cesium said, its sampler told each of cesium's choices, and every one of them must be the one kyutai's
    logits make: the most likely, or as likely as float32 can tell.  A free-running comparison ends at the first
    near-tie, after which the two say different, equally right things; this one reads every frame to the end.
    Both models hear the same codes: Mimi is the moshi steppers' to answer for (tests/models/test_moshi.py)."""
    import wave
    from pathlib import Path

    from moshi.models import loaders
    from moshi.run_inference import get_condition_tensors

    with wave.open(SPEECH) as f:
        assert (f.getnchannels(), f.getframerate(), f.getsampwidth()) == (1, hb.SAMPLE_RATE, 2)
        pcm = f.readframes(20 * hb.SAMPLE_RATE)
    frames = [pcm[i : i + 2 * hb.FRAME] for i in range(0, len(pcm) - 2 * hb.FRAME + 1, 2 * hb.FRAME)]
    path, dev = Path(HIBIKI), torch.device("cuda")
    cfg = hb.HibikiConfig.load(path)
    info = loaders.CheckpointInfo.from_hf_repo(
        "kyutai/hibiki-zero-3b-pytorch-bf16",
        moshi_weights=str(path / cfg.weights),
        mimi_weights=str(path / cfg.mimi),
        tokenizer=str(path / cfg.tokenizer),
        config_path=str(path / "config.json"),
    )
    mimi = info.get_mimi(device=dev)
    with torch.no_grad(), mimi.streaming(1):
        heard = [
            mimi.encode(torch.frombuffer(bytearray(f), dtype=torch.int16).float().div(32768).view(1, 1, -1).to(dev))
            for f in frames
        ]
    heard = [h[0, : cfg.heard, 0].tolist() for h in heard]
    del mimi

    model = hb.Hibiki(str(path), dtype=torch.float32, max_batch_size=4, context=cfg.context)
    steppers = [CodesEncoder(cfg.heard), model]
    engine = Engine(START, "cuda", memory=0.4, chunk_bytes=chunk_for(steppers))
    for s in steppers:
        engine.add(s)
    p = pipeline.personaplex(lm="hibiki")
    p.nodes.pop()
    p.streams = [s for s in p.streams if s.name != "mimi_dec.pcm"]
    p.outputs = [p.stream("hibiki.text"), p.stream("hibiki.codes")]
    prompts, sampling, conds = model.open("")
    sampling["hibiki"]["temperature"] = 0.0
    events = []
    session = engine.open(p, prompts, sampling, conds=conds, on_event=events.append)
    for codes in heard:
        engine.append(session, "mic", [(("tokens", codes), 1)])
        while engine.step():
            pass
    engine.close(session, "mic")
    while engine.step():
        pass
    text = [e[5][1][0] for e in events if e[0] == "output" and e[2] == "hibiki.text"]
    said = [e[5][1] for e in events if e[0] == "output" and e[2] == "hibiki.codes"]
    assert text[-1] == model.end_token, "the translation ends on the model's end of text"
    n = len(said)
    assert n > len(heard), "the model says the rest of its translation after the speaker hangs up"
    words = "".join(model.piece(t) for t in text[:-1] if t not in model.wordless)
    del engine, model, steppers
    torch.cuda.empty_cache()

    lm = info.get_moshi(device=dev, dtype=torch.float32)
    gen = kyutai.LMGen(lm, use_sampling=False, condition_tensors=get_condition_tensors(info.model_type, lm, 1, 1.0))
    seen = walk(gen, heard, text, said, monkeypatch)
    # Two float32 sums of the same terms in another order differ by about the precision of the largest: a logit is
    # a sum over the model's width, so its error is that many roundings of the logits' scale.
    short = [float(lg.max() - lg[c]) for lg, c in seen]
    scale = max(float(lg.abs().max()) for lg, _ in seen)
    eps = scale * cfg.dim * torch.finfo(torch.float32).eps
    worst = max(range(len(short)), key=short.__getitem__)
    print(
        f"{len(seen)} choices over {n} frames, {sum(x > 0 for x in short)} not kyutai's first; the furthest "
        f"{short[worst]:.2e} below it (choice {worst}), allowed {eps:.2e}; cesium's translation:{words}"
    )
    assert short[worst] <= eps, f"choice {worst} of {len(seen)}: {short[worst]:.3g} below kyutai's best"
