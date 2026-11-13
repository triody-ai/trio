"""PersonaPlex's three steppers against the reference: the model's loop over kyutai's `LMModel` on a tiny random
checkpoint in the checkpoint's own layout, and Mimi, as kyutai streams it, on its real weights when they are at
hand (CESIUM_MIMI=/path/to/tokenizer-e351c8d8-checkpoint125.safetensors)."""

import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

moshi_pkg = pytest.importorskip("moshi")
from moshi.models import lm as kyutai  # noqa: E402

from cesium import pipeline  # noqa: E402
from cesium.engine import Engine, chunk_for  # noqa: E402
from cesium.graph import position_rows  # noqa: E402
from cesium.models import moshi as pp  # noqa: E402
from cesium.stepper import Binding, Manifest, Stepper  # noqa: E402

MB = 1 << 20
DIM, LAYERS, HEADS, FFN = 64, 2, 4, 176
DEP_DIM, DEP_LAYERS, DEP_HEADS, DEP_FFN = 32, 2, 2, 88
CARD, TEXT_CARD = 32, 100
VOICE_FRAMES = 3


def tiny_lm(dep_q: int = 16, context: int = 64) -> kyutai.LMModel:
    """kyutai's Moshi, small, with PersonaPlex's depformer of sixteen codebooks."""
    torch.manual_seed(0)
    m = kyutai.LMModel(
        delays=list(pp.DELAYS),
        n_q=16,
        dep_q=dep_q,
        card=CARD,
        text_card=TEXT_CARD,
        dim=DIM,
        num_heads=HEADS,
        hidden_scale=4.125,
        norm="rms_norm_f32",
        gating="silu",
        positional_embedding="rope",
        depformer_dim=DEP_DIM,
        depformer_dim_feedforward=int(4.125 * DEP_DIM),
        depformer_num_heads=DEP_HEADS,
        depformer_num_layers=DEP_LAYERS,
        depformer_multi_linear=True,
        depformer_weights_per_step=True,
        depformer_pos_emb="none",
        depformer_context=8,
        context=context,
        causal=True,
        max_period=10000,
        num_layers=LAYERS,
        existing_text_padding_id=3,
        device="cpu",
        dtype=torch.float32,
    ).eval()
    with torch.no_grad():
        for name, w in m.named_parameters():
            if "alpha" in name:
                w.normal_(1.0, 0.1)
            else:
                w.normal_(0, 0.1)
        # Sharper heads keep greedy choices clear of ties, so comparisons stay exact.
        m.text_linear.weight.mul_(8)
        for lin in m.linears:
            lin.weight.mul_(8)
    return m


def checkpoint(m: kyutai.LMModel, path: Path, context: int = 64) -> None:
    """The model in the layout of the released file: one `in_proj_weight` a layer, the codebooks' stacked."""
    from safetensors.torch import save_file

    state = {}
    for k, v in m.state_dict().items():
        if ".in_projs." in k or ".out_projs." in k:
            continue
        state[k] = v.contiguous()
    for name, mod in m.named_modules():
        if hasattr(mod, "in_projs"):
            state[f"{name}.in_proj_weight"] = torch.cat([lin.weight for lin in mod.in_projs]).contiguous()
            state[f"{name}.out_proj.weight"] = torch.cat([lin.weight for lin in mod.out_projs]).contiguous()
    path.mkdir(parents=True, exist_ok=True)
    save_file(state, str(path / pp.MOSHI_NAME))
    (path / "moshi.json").write_text(
        json.dumps(
            dict(
                dim=DIM,
                layers=LAYERS,
                heads=HEADS,
                ffn=FFN,
                text_card=TEXT_CARD,
                card=CARD,
                dep_dim=DEP_DIM,
                dep_layers=DEP_LAYERS,
                dep_heads=DEP_HEADS,
                dep_ffn=DEP_FFN,
                context=context,
            )
        )
    )
    (path / "config.json").write_text(json.dumps({"model_type": "personaplex"}))


def voice(path: Path, name: str = "TEST") -> dict:
    """A stored voice prompt as the release ships them: the frames' embeddings and the delay buffer after them."""
    torch.manual_seed(1)
    emb = torch.randn(VOICE_FRAMES, 1, 1, DIM) * 0.1
    cache = torch.full((1, pp.STREAMS, pp.DelayBuffer.COLUMNS), -2, dtype=torch.int64)
    # What the reference's buffer holds after the voice: a sampled text token and codes in the last columns.
    g = torch.Generator().manual_seed(2)
    cache[0, 0] = torch.randint(0, TEXT_CARD, (pp.DelayBuffer.COLUMNS,), generator=g)
    cache[0, 1:] = torch.randint(0, CARD, (pp.STREAMS - 1, pp.DelayBuffer.COLUMNS), generator=g)
    d = path / "voices"
    d.mkdir(exist_ok=True)
    torch.save({"embeddings": emb, "cache": cache}, d / f"{name}.pt")
    return {"embeddings": emb, "cache": cache}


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
    them go back (`Manifest.context`), and what it says is still the reference's, frame for frame.  A page a
    token, so the window cesium keeps is exactly the reference's ring."""
    follow_the_reference(tmp_path, monkeypatch, context=24, n_frames=30, tokens_per_page=1)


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
    assert stepper.manifest.position_rows == (1, 2, 4)  # the sizes a batch of frames runs as, for the scheduler
    steppers = [CodesEncoder(), stepper]
    engine = Engine("cpu", memory=64 * MB, chunk_bytes=chunk_for(steppers))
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
    for text, expected in ((text_tokens, expected), (text_tokens, expected), ([9, 8], reference([9, 8]))):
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
        assert (text[:2], codes[:2]) == ([t for t, _ in expected[:2]], [f for _, f in expected[:2]])
        assert text[:-1] == [t for t, _ in expected]
        assert codes == [f for _, f in expected]
        assert len(engine) == 0


def test_a_full_batch_is_a_graph_whatever_the_server_holds():
    """`cesium serve --sessions 100` runs its hundred calls as a graph of a hundred rows.  The largest was the
    bucket below, 96, and the four calls more ran the model a kernel at a time."""
    assert position_rows(64) == (1, 2, 4, 8, 16, 24, 32, 48, 64)
    assert position_rows(100)[-2:] == (96, 100)


MIMI = os.environ.get("CESIUM_MIMI")


@pytest.mark.skipif(not MIMI, reason="CESIUM_MIMI names no Mimi weights")
def test_mimi_steppers_stream_as_kyutai_does():
    from moshi.models import loaders

    torch.manual_seed(0)
    frames = 6
    t = torch.arange(frames * pp.FRAME, dtype=torch.float32) / pp.SAMPLE_RATE
    waves = [0.3 * torch.sin(2 * np.pi * 440 * t), 0.2 * torch.sin(2 * np.pi * 220 * t) + 0.05 * torch.randn(t.numel())]
    pcm16 = [(w.clamp(-1, 1) * 32767).to(torch.int16) for w in waves]

    # kyutai, one stream a session.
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
    engine = Engine("cpu", memory=64 * MB, chunk_bytes=chunk_for(steppers), overlap=False)
    for s in steppers:
        engine.add(s)
    # Encode: mic -> codes pages; the pages are read back here, as Moshi would.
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
    for i, w in enumerate(pcm16):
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
    # Decode the codes back, two sessions side by side again.
    outs = {}
    sessions = []
    for i, (c, _) in enumerate(want):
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
