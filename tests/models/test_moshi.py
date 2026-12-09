"""PersonaPlex's three steppers against the reference: the model's loop over kyutai's `LMModel` on a tiny random
checkpoint in the checkpoint's own layout, and Mimi, as kyutai streams it, on its real weights when they are at
hand (TRIO_MIMI=/path/to/tokenizer-e351c8d8-checkpoint125.safetensors)."""

import copy
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("moshi")
from moshi.models import lm as kyutai

from support.moshi import (
    CARD,
    VOICE_FRAMES,
    checkpoint,
    tiny_lm,
    voice,
)
from trio_engine import pipeline
from trio_engine.engine import Engine, chunk_for
from trio_engine.graph import ladder, position_rows
from trio_engine.models import moshi as pp
from trio_engine.recipe import START
from trio_engine.stepper import Binding, Manifest, Stepper

MB = 1 << 20


class Reference:
    """The reference's loop over kyutai's model: a delay buffer, the system prompt forced in one pass, then a
    frame a step, greedy.  Ported from PersonaPlex's `LMGen` (prepare_step_input, process_transformer_output,
    depformer_step, _collect_system_prompt_embeddings), the codebooks the model does not say left out."""

    def __init__(self, m: kyutai.LMModel):
        self.m = m
        m.streaming_forever(1)  # the temporal transformer keeps its cache; the depformer is detached, a frame's
        self.ct = max(pp.DELAYS) + 3
        self.cache = torch.full((1, pp.STREAMS, self.ct), -2, dtype=torch.long)
        self.provided = torch.zeros(1, pp.STREAMS, self.ct, dtype=torch.bool)
        self.offset = 0
        self.initial = m._get_initial_token()  # [1, 17, 1]

    def prepare(self, user=None, moshi=None, text=None):
        for q, tok in enumerate(user if user is not None else []):
            k = 1 + 8 + q
            at = (self.offset + pp.DELAYS[k]) % self.ct
            self.cache[0, k, at] = int(tok)
            self.provided[0, k, at] = True
        for q, tok in enumerate(moshi if moshi is not None else []):
            k = 1 + q
            at = (self.offset + pp.DELAYS[k]) % self.ct
            self.cache[0, k, at] = int(tok)
            self.provided[0, k, at] = True
        if text is not None:
            at = (self.offset + pp.DELAYS[0]) % self.ct
            self.cache[0, 0, at] = int(text)
            self.provided[0, 0, at] = True
        for k, delay in enumerate(pp.DELAYS):
            if self.offset <= delay:
                self.cache[0, k, self.offset % self.ct] = self.initial[0, k, 0]
                self.provided[0, k, self.offset % self.ct] = True
        if self.offset == 0:
            self.cache[0, :, 0] = self.initial[0, :, 0]
            self.offset += 1
            return None
        read, target = (self.offset - 1) % self.ct, self.offset % self.ct
        return self.cache[:, :, read : read + 1].clone(), self.provided[:, :, target].clone(), target, read

    def forced(self, user, moshi, text) -> torch.Tensor | None:
        """A system prompt frame's transformer input, the model not run (everything is given)."""
        prepared = self.prepare(user, moshi, text)
        if prepared is None:
            return None
        input_, _, _, read = prepared
        self.provided[:, :, read] = False
        self.offset += 1
        return input_

    def system_prompt(self, v: dict, text_tokens: list[int]) -> None:
        embeddings = []
        dummy = self.initial[0, 1:9, 0].tolist()
        for e in v["embeddings"]:
            while self.forced(dummy, dummy, pp.TEXT_PAD) is None:
                pass
            embeddings.append(e.reshape(1, 1, -1).float())
        self.cache.copy_(v["cache"])
        frames = [pp.TEXT_PAD] * pp.SILENCE_FRAMES + text_tokens + [pp.TEXT_PAD] * pp.SILENCE_FRAMES
        for t in frames:
            input_ = self.forced(pp.SINE, pp.SILENCE, t)
            if input_ is not None:
                embeddings.append(self.embed(input_))
        x = torch.cat(embeddings, dim=1)
        with torch.no_grad():
            self.m.transformer(x)

    def embed(self, sequence: torch.Tensor) -> torch.Tensor:
        m = self.m
        x = m.text_emb(sequence[:, 0])
        for k in range(16):
            x = x + m.emb[k](sequence[:, 1 + k])
        return x

    @torch.no_grad()
    def step(self, user) -> tuple[int, list[int]]:
        """Feed the user's frame; the sampled text token and the frame of eight codes complete now."""
        m = self.m
        input_, provided, target, read = self.prepare(user)
        out = m.transformer(self.embed(input_))
        out = m.out_norm(out)
        text_logits = m.text_linear(out)
        text = int(text_logits[0, 0].argmax())
        codes = []
        prev = torch.tensor([text])
        with m.depformer.streaming(1):
            for cb in range(8):  # the codebooks it says; the user's eight are given and change nothing before them
                logits = m.forward_depformer(cb, prev[:, None, None], out)
                c = int(logits.reshape(-1).argmax())
                codes.append(c)
                prev = torch.tensor([c])
        self.provided[:, :, read] = False
        said = [text] + codes
        for k in range(9):
            if not provided[0, k]:
                self.cache[0, k, target] = said[k]
        frame = [int(self.cache[0, k, (self.offset - 1 + pp.DELAYS[k]) % self.ct]) for k in range(1, 9)]
        self.offset += 1
        return text, frame


class CodesEncoder(Stepper):
    """Stands in for Mimi's encoder: the microphone's elements are frames of eight codes already, one a page."""

    manifest = Manifest(
        name="mimi_enc", stride=1, max_num_batched_tokens=1 << 20, max_batch_size=8, emit=pp.CODEBOOKS * 4
    )

    def bind(self, b: Binding) -> None:
        self.cls = b.emit_class
        self.pages = b.arena.pages(b.emit_class, (pp.CODEBOOKS,), torch.int32)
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


def test_moshi_follows_the_reference_frame_for_frame(tmp_path, monkeypatch):
    follow_the_reference(tmp_path, monkeypatch)


def test_moshi_slides_its_window_as_the_reference_does(tmp_path, monkeypatch):
    """A context shorter than the call: the model attends to the last `context` positions, the pages before
    them go back (`Manifest.context`), and what it says is still the reference's, frame for frame.  Pages of
    five: the oldest page a call keeps holds positions the window has left, which the model does not attend to,
    as the reference's ring no longer has them."""
    follow_the_reference(tmp_path, monkeypatch, context=24, n_frames=30, tokens_per_page=5)


def follow_the_reference(tmp_path, monkeypatch, context: int = 64, n_frames: int = 12, tokens_per_page: int = 4):
    # The prompt's fixed frames are real Mimi codes; the tiny model's codebooks are smaller.
    monkeypatch.setattr(pp, "SINE", tuple(c % CARD for c in pp.SINE))
    monkeypatch.setattr(pp, "SILENCE", tuple(c % CARD for c in pp.SILENCE))
    m = tiny_lm(context=context)
    checkpoint(m, tmp_path, context=context)
    v = voice(tmp_path)
    text_tokens = [5, 6, 7]
    g = torch.Generator().manual_seed(3)
    frames = torch.randint(0, CARD, (n_frames, pp.CODEBOOKS), generator=g).tolist()

    def reference(text: list[int]) -> list:
        ref = Reference(copy.deepcopy(m))  # the reference streams the model it is given, once
        ref.system_prompt(v, text)
        return [ref.step(f) for f in frames]

    expected = reference(text_tokens)

    stepper = pp.Moshi(str(tmp_path), dtype=torch.float32, tokens_per_page=tokens_per_page, max_batch_size=4)
    assert stepper.manifest.sliding_window == context
    assert stepper.manifest.position_rows == (1, 2, 4)
    steppers = [CodesEncoder(), stepper]
    engine = Engine(START, "cpu", memory=64 * MB, chunk_bytes=chunk_for(steppers))
    for s in steppers:
        engine.add(s)
    p = pipeline.personaplex()
    p.nodes.pop()  # no decoder here: the codes are the output
    p.streams = [s for s in p.streams if s.name != "mimi_dec.pcm"]
    p.outputs = [p.stream("moshi.text"), p.stream("moshi.codes")]
    assert len(stepper.prompt("TEST", tokens=text_tokens)[0]) == VOICE_FRAMES + 2 * pp.SILENCE_FRAMES + len(text_tokens)
    # Three calls of one voice.  The second is told to be what the first was, and finds the first's prompt
    # computed (the index of pages by content): it reads its last position alone.  The third is told to be
    # someone else, and finds the pages of the voice's frames and of nothing after them.  Each is the
    # reference's, frame for frame.
    for text, want in ((text_tokens, expected), (text_tokens, expected), ([9, 8], reference([9, 8]))):
        prompt, cond = stepper.prompt("TEST", tokens=text)
        events = []
        session = engine.open(
            p,
            {"moshi": ("tokens", prompt)},
            {"moshi": {**stepper.sampling, "temperature": 0.0}},
            conds={"moshi": cond},
            on_event=events.append,
        )
        # The microphone, a frame at a time, the way a call comes in.
        for f in frames:
            engine.append(session, "mic", [(("tokens", f), 1)])
            while engine.step():
                pass
        engine.close(session, "mic")
        while engine.step():
            pass
        assert events[-1] == ("finished", session), events[-3:]

        text = [e[5][1][0] for e in events if e[0] == "output" and e[2] == "moshi.text"]
        codes = [e[5][1] for e in events if e[0] == "output" and e[2] == "moshi.codes"]
        assert text[-1] == stepper.end_token and len(text) == len(frames) + 1
        assert (text[:2], codes[:2]) == ([t for t, _ in want[:2]], [f for _, f in want[:2]])
        assert text[:-1] == [t for t, _ in want]
        assert codes == [f for _, f in want]
        assert len(engine) == 0


@pytest.mark.parametrize("context, n_frames, tokens_per_page", [(64, 12, 4), (24, 30, 5)])
def test_moshi_follows_kyutais_loop_frame_for_frame(tmp_path, monkeypatch, context, n_frames, tokens_per_page):
    """kyutai's Moshi, served by the same stepper: no system prompt, a step reading the frame just heard, as
    kyutai's own `LMGen` steps it, greedy.  A step's text is the token LMGen samples on that step; its codes are
    the frame LMGen returns, and on the first step, where LMGen returns none (the delayed codebooks are not yet
    said), a frame of silence, so a frame still leaves for every frame heard.  Two calls at once, one a frame
    behind the other, and a window shorter than the call where it is."""
    from moshi.models.lm import LMGen

    monkeypatch.setattr(pp, "SILENCE", tuple(c % CARD for c in pp.SILENCE))
    m = tiny_lm(dep_q=8, context=context)
    checkpoint(m, tmp_path, context=context, model_type=None)
    g = torch.Generator().manual_seed(3)
    calls = [torch.randint(0, CARD, (n_frames, pp.CODEBOOKS), generator=g).tolist() for _ in range(2)]

    def kyutai(frames: list) -> tuple[list[int], list]:
        said: list[int] = []
        gen = LMGen(copy.deepcopy(m), use_sampling=False, check=True, on_text_hook=lambda t: said.append(int(t[0])))
        codes = []
        with gen.streaming(1):
            for f in frames:
                out = gen.step(torch.tensor(f).view(1, pp.CODEBOOKS, 1))
                codes.append(list(pp.SILENCE) if out is None else out[0, 1:, 0].tolist())
        return said, codes

    stepper = pp.Moshi(str(tmp_path), dtype=torch.float32, tokens_per_page=tokens_per_page, max_batch_size=4)
    assert (stepper.cfg.lag, stepper.cfg.system_prompt, stepper.manifest.sliding_window) == (0, False, context)
    steppers = [CodesEncoder(), stepper]
    engine = Engine(START, "cpu", memory=64 * MB, chunk_bytes=chunk_for(steppers))
    for s in steppers:
        engine.add(s)
    p = pipeline.personaplex()
    p.nodes.pop()
    p.streams = [s for s in p.streams if s.name != "mimi_dec.pcm"]
    p.outputs = [p.stream("moshi.text"), p.stream("moshi.codes")]
    prompts, sampling, conds = stepper.open(stepper.voices()[0])
    assert (prompts, conds) == ({"moshi": ("tokens", [])}, {})
    events: dict[int, list] = {}
    sessions = []
    for i in range(2):
        events[i] = []
        sessions.append(
            engine.open(p, prompts, {"moshi": {**sampling["moshi"], "temperature": 0.0}}, on_event=events[i].append)
        )
    for k in range(n_frames + 1):
        for i, session in enumerate(sessions):
            if 0 <= k - i < n_frames:
                engine.append(session, "mic", [(("tokens", calls[i][k - i]), 1)])
        while engine.step():
            pass
    for session in sessions:
        engine.close(session, "mic")
    while engine.step():
        pass
    for i, session in enumerate(sessions):
        ev = events[i]
        assert ev[-1] == ("finished", session), ev[-3:]
        text = [e[5][1][0] for e in ev if e[0] == "output" and e[2] == "moshi.text"]
        codes = [e[5][1] for e in ev if e[0] == "output" and e[2] == "moshi.codes"]
        said, want = kyutai(calls[i])
        assert text[-1] == stepper.end_token
        assert (text[:-1], codes) == (said, want), f"call {i}"
    assert len(engine) == 0


def test_a_checkpoint_says_which_moshi_it_is(tmp_path):
    """kyutai's checkpoint has no config.json and is Moshi; PersonaPlex's says so.  Moshi speaks in the voice
    it was trained in and is told nothing: a role, or another voice, is refused, not dropped."""
    m = tiny_lm(dep_q=8)
    checkpoint(m, tmp_path / "moshiko", model_type=None)
    checkpoint(m, tmp_path / "pp")
    tiny = json.loads((tmp_path / "pp" / "moshi.json").read_text())
    assert pp.MoshiConfig.load(tmp_path / "moshiko") == replace(pp.KINDS["moshi"], **tiny)
    assert pp.MoshiConfig.load(tmp_path / "pp") == replace(pp.KINDS["personaplex"], **tiny)
    assert (pp.KINDS["moshi"].context, pp.KINDS["personaplex"].context) == (3000, 2048)
    moshiko = pp.Moshi(str(tmp_path / "moshiko"), dtype=torch.float32, max_batch_size=2)
    assert moshiko.voices() == ["moshiko"]
    with pytest.raises(ValueError, match="takes no instructions"):
        moshiko.open("moshiko", "You are a pirate.")
    with pytest.raises(ValueError, match="one voice, moshiko"):
        moshiko.open("NATF2")


def test_a_full_batch_is_a_graph_whatever_the_server_holds():
    """`trio serve --sessions 100` runs its hundred calls as a graph of a hundred rows.  The largest was the
    bucket below, 96, and the four calls more ran the model a kernel at a time."""
    assert position_rows(64) == (1, 2, 4, 8, 16, 24, 32, 40, 48, 64)
    assert position_rows(100)[-2:] == (96, 100)


MIMI = os.environ.get("TRIO_MIMI")


@pytest.mark.skipif(not MIMI, reason="TRIO_MIMI names no Mimi weights")
def test_mimi_steppers_stream_as_kyutai_does():
    from moshi.models import loaders

    torch.manual_seed(0)
    frames = 6
    t = torch.arange(frames * pp.FRAME, dtype=torch.float32) / pp.SAMPLE_RATE
    waves = [0.3 * torch.sin(2 * np.pi * 440 * t), 0.2 * torch.sin(2 * np.pi * 220 * t) + 0.05 * torch.randn(t.numel())]
    pcm16 = [(w.clamp(-1, 1) * 32767).to(torch.int16) for w in waves]

    mimi = loaders.get_mimi(MIMI, device="cpu")
    want = []
    for w in pcm16:
        x = (w.float() / 32768.0).view(1, 1, -1)
        with torch.no_grad(), mimi.streaming(1):
            codes = [mimi.encode(x[:, :, i * pp.FRAME : (i + 1) * pp.FRAME])[0, :, 0].tolist() for i in range(frames)]
            pcm = [
                (mimi.decode(torch.tensor(c).view(1, 8, 1))[0, 0].clamp(-1, 1) * 32767)
                .to(torch.int16)
                .numpy()
                .tobytes()
                for c in codes
            ]
        want.append((codes, pcm))

    steppers = [pp.MimiEncoder("", slots=4, weights=MIMI), pp.MimiDecoder("", slots=4, weights=MIMI)]
    engine = Engine(START, "cpu", memory=64 * MB, chunk_bytes=chunk_for(steppers), overlap=False)
    for s in steppers:
        engine.add(s)
    enc = pipeline.Pipeline()
    enc.output(enc.add("mimi_enc", enc.input("mic"), outputs=("codes",)))
    dec = pipeline.Pipeline()
    dec.output(dec.add("mimi_dec", dec.input("codes"), outputs=("pcm",)))
    pages = steppers[0].pages
    ppc = steppers[0].ppc
    codes: dict[int, list] = {}

    def read(i):
        # A page is the stepper's again once its reader is done with it: copy it as it comes, as Moshi does.
        def on(e):
            if e[0] == "output":
                (p,) = e[5][2]
                codes[i].append(pages[p // ppc, p % ppc].tolist())

        return on

    sessions = []
    for i in range(len(pcm16)):
        codes[i] = []
        sessions.append(engine.open(enc, {}, on_event=read(i)))
    for f in range(frames):
        for i, w in enumerate(pcm16):
            engine.append(sessions[i], "mic", [(("bytes", w[f * pp.FRAME : (f + 1) * pp.FRAME].numpy().tobytes()), 1)])
        while engine.step():
            pass
    for session in sessions:
        engine.close(session, "mic")
    while engine.step():
        pass
    for i, (c, _) in enumerate(want):
        assert codes[i] == c, f"session {i}: codes differ"
    outs = {}
    sessions = []
    for i in range(len(want)):
        ev = []
        outs[i] = ev
        sessions.append(engine.open(dec, {}, on_event=ev.append))
    for f in range(frames):
        for i, (c, _) in enumerate(want):
            engine.append(sessions[i], "codes", [(("tokens", c[f]), 1)])
        while engine.step():
            pass
    for session in sessions:
        engine.close(session, "codes")
    while engine.step():
        pass
    for i, (_, pcm) in enumerate(want):
        got = [e[5][1] for e in outs[i] if e[0] == "output"]
        assert len(got) == len(pcm), f"session {i}: {len(got)} frames of pcm, not {len(pcm)}"
        # The same decoder on a batch of four and on one: float32 summed in another order, a sample a step off.
        for g, p in zip(got, pcm):
            a, b = np.frombuffer(g, dtype=np.int16).astype(np.int32), np.frombuffer(p, dtype=np.int16).astype(np.int32)
            assert np.abs(a - b).max() <= 2, f"session {i}: pcm differs by {np.abs(a - b).max()}"


@pytest.mark.gpu
@pytest.mark.skipif(not MIMI or not torch.cuda.is_available(), reason="Mimi's weights, on a GPU")
@pytest.mark.parametrize("live", [1, 24])
def test_mimi_graphs_hear_as_kyutai_does_whatever_is_allocated_after_them(live, monkeypatch):
    """Mimi's encoder as its graphs, with the memory freed after their capture given back to the driver and the
    rest taken as the steppers bound after it take it, against kyutai's own Mimi at the same batch, frame for
    frame: on the smallest rung, and on the largest, the first captured.  A graph reads the tensors it was
    captured with: a state the package set anew (the resampler's `first`) left it reading freed bytes, and a
    call was heard, from its second frame on, as whatever had taken them; where nothing had, the graph faulted
    (an illegal address, at the first batch of 177 calls on a server of 256 slots).  TF32 is off on both sides,
    where two orders of summation part a code."""
    from moshi.models import loaders

    # kyutai's Mimi eagerly, as `_Slots` has the package run: its own capture, outside inference mode, fails on
    # the generator's state when a test before it first captured inside, and leaves the generator capturing.
    monkeypatch.setenv("NO_CUDA_GRAPH", "1")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    frames, slots = 25, 24
    g = torch.Generator().manual_seed(0)
    t = torch.arange(frames * pp.FRAME, dtype=torch.float32) / pp.SAMPLE_RATE
    wave = (0.3 * torch.sin(2 * np.pi * 220 * t) + 0.05 * torch.randn(t.numel(), generator=g)).clamp(-1, 1)
    chunks = [wave[i * pp.FRAME : (i + 1) * pp.FRAME] for i in range(frames)]

    mimi = loaders.get_mimi(MIMI, device="cuda")
    with torch.no_grad(), mimi.streaming(live):
        want = [mimi.encode(c.cuda().view(1, 1, -1).expand(live, 1, -1))[:, :, 0].tolist() for c in chunks]
    del mimi

    batch = pp._Slots(Path(MIMI), slots, torch.device("cuda"), "encode")
    assert batch.sizes[0] == 1 and batch.sizes[-1] == slots
    torch.cuda.empty_cache()
    taken = [torch.full((n,), 255, dtype=torch.uint8, device="cuda") for n in range(1, 4097)]
    x = torch.zeros(slots, 1, pp.FRAME)
    heard = []
    for c in chunks:
        x[:, 0] = c
        heard.append(batch.run(x, list(range(live)))[:live, :, 0].tolist())
    torch.cuda.synchronize()
    del taken
    assert heard == want


@pytest.mark.gpu
@pytest.mark.skipif(not MIMI or not torch.cuda.is_available(), reason="Mimi's weights, on a GPU")
@pytest.mark.parametrize("side", ["encode", "decode"])
def test_a_pass_over_the_first_slots_is_a_pass_over_all_of_them(side, monkeypatch):
    """A Mimi of 40 slots runs passes over a rung of the ladder (1, 2, 4, 8, 16, 24, 32, 40), the fewest slots
    that hold the live ones, each pass's state a view of the whole's.  The same frames, call for call, through it
    and through one that runs all 40 every pass: three calls, one past the first 16 slots, and one that hangs up
    and leaves its slot to a new call (reset, and the new call takes the lowest slot).  TF32 is off: under it two
    batches of a rung and of 40 rows are tiled otherwise, and their samples part by five steps."""
    from pathlib import Path

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    torch.manual_seed(0)
    frames = 4
    if side == "encode":
        given = [0.1 * torch.randn(frames, 1, pp.FRAME) for _ in range(3)]
    else:
        given = [torch.randint(0, 2048, (frames, pp.CODEBOOKS, 1)) for _ in range(3)]

    def through(rungs):
        monkeypatch.setattr(pp, "ladder", rungs)
        m = pp._Slots(Path(MIMI), 40, torch.device("cuda"), side)
        for filler in range(100, 118):  # calls that never speak, in slots 0 to 17
            m.slot(filler)
        a = m.slot(1)
        for filler in range(100, 118):
            m.end(filler)
        b = m.slot(2)
        got = []

        def frame(k, calls):
            x = torch.zeros_like(m.inputs, device="cpu")
            for c, s in calls:
                x[s] = given[c][k]
            out = m.run(x, [s for _, s in calls]).cpu()
            got.append([out[s] for _, s in calls])

        for k in range(2):
            frame(k, [(0, a), (1, b)])
        m.end(1)
        c = m.slot(3)
        for k in range(2, frames):
            frame(k, [(1, b), (2, c)])
        return (a, b, c), got

    every, every_got = through(lambda most: (most,))
    fewest, fewest_got = through(ladder)
    assert every == fewest == (18, 0, 1)
    for k, (e, f) in enumerate(zip(every_got, fewest_got)):
        for row_e, row_f in zip(e, f):
            if side == "encode":
                assert torch.equal(row_e, row_f), f"frame {k}: codes differ"
            else:
                # float32 over a rung's rows or all 40, summed in another order: a sample a step off at most.
                d = ((row_e.clamp(-1, 1) - row_f.clamp(-1, 1)) * 32767).abs().max().item()
                assert d <= 2, f"frame {k}: pcm differs by {d:.1f}"


MOSHI = os.environ.get("TRIO_MOSHI")


@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.skipif(not MOSHI, reason="TRIO_MOSHI names no Moshi checkpoint (kyutai/moshiko-pytorch-bf16)")
def test_moshi_agrees_with_kyutai_on_its_weights():
    """kyutai's Moshi on its real weights, in bf16 on one GPU: the microphone (TRIO_CLIP, a wav at 24 kHz; or
    seconds of quiet noise) through trio's whole call, Mimi's two ends and the model in its graphs, and kyutai's
    own loop (`LMGen`, greedy) fed what trio's Mimi heard of it, so that the model is held to its oracle and Mimi
    to its own (`test_mimi_steppers_stream_as_kyutai_does`).  Two bf16 implementations part after a while; what is
    held to is the first seconds, and how far they go together is printed, with how far kyutai's Mimi on the card
    hears what trio's does."""
    import wave

    from moshi.models import loaders
    from moshi.models.lm import LMGen

    from trio_engine.models import loader

    torch.manual_seed(0)
    path = loader.resolve(MOSHI)
    seconds = 12.0
    n = int(seconds * pp.FRAME_RATE)
    if clip := os.environ.get("TRIO_CLIP"):
        with wave.open(clip) as w:
            assert w.getframerate() == pp.SAMPLE_RATE
            pcm = np.frombuffer(w.readframes(n * pp.FRAME), dtype=np.int16)
    else:
        pcm = (torch.randn(n * pp.FRAME) * 300).to(torch.int16).numpy()
    frames = [pcm[i * pp.FRAME : (i + 1) * pp.FRAME] for i in range(n)]

    stepper = pp.Moshi(str(path), dtype=torch.bfloat16, max_batch_size=4)
    enc = pp.MimiEncoder(str(path), slots=4)
    steppers = [enc, stepper, pp.MimiDecoder(str(path), slots=4)]
    engine = Engine(START, "cuda", memory=0.5, chunk_bytes=chunk_for(steppers))
    for s in steppers:
        engine.add(s)
    prompts, sampling, conds = stepper.open(stepper.voices()[0])
    events: list = []
    heard: list[list[int]] = []

    def on(e):
        events.append(e)
        if e[0] == "output" and e[2] == "mimi_enc.codes":
            # A page is the encoder's again once the model has read it: copied as it comes.
            (page,) = e[5][2]
            heard.append(enc.pages[page // enc.ppc, page % enc.ppc].tolist())

    call = pipeline.personaplex()
    call.outputs += [call.stream("mimi_enc.codes"), call.stream("moshi.codes")]  # what the model is given and says
    session = engine.open(call, prompts, {"moshi": {**sampling["moshi"], "temperature": 0.0}}, on_event=on)
    for f in frames:
        engine.append(session, "mic", [(("bytes", f.tobytes()), 1)])
        while engine.step():
            pass
    engine.close(session, "mic")
    while engine.step():
        pass
    text = [e[5][1][0] for e in events if e[0] == "output" and e[2] == "moshi.text"][:-1]
    codes = [e[5][1] for e in events if e[0] == "output" and e[2] == "moshi.codes"]
    pcm_frames = sum(e[0] == "output" and e[2] == "mimi_dec.pcm" for e in events)

    device = torch.device("cuda")
    mimi = loaders.get_mimi(str(path / pp.MIMI_NAME), device=device)
    lm = loaders.get_moshi_lm(str(path / pp.MOSHI_NAME), device=device, dtype=torch.bfloat16)
    said: list[int] = []
    gen = LMGen(lm, use_sampling=False, on_text_hook=lambda t: said.append(int(t[0])))
    want, kyutai_heard = [], []
    with torch.no_grad(), mimi.streaming(1), gen.streaming(1):
        for f, h in zip(frames, heard):
            x = torch.from_numpy(f.astype(np.float32) / 32768.0).to(device).view(1, 1, -1)
            kyutai_heard.append(mimi.encode(x)[0, :, 0].tolist())
            out = gen.step(torch.tensor(h, device=device).view(1, -1, 1))
            want.append(list(pp.SILENCE) if out is None else out[0, 1:, 0].tolist())

    def together(a: list, b: list) -> int:
        return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))

    agree = {"text": together(text, said), "codes": together(codes, want)}
    print(
        f"\nkyutai and trio agree on the first {agree} of {n} frames; {pcm_frames} frames of pcm; their Mimis "
        f"hear {sum(a == b for a, b in zip(heard, kyutai_heard))} frames alike\n  trio {text[:40]}\n  kyutai {said[:40]}"
    )
    assert len(heard) == len(text) == len(codes) == pcm_frames == n
    assert min(agree.values()) >= 2 * pp.FRAME_RATE, agree
