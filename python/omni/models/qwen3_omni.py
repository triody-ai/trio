"""Qwen3-Omni: thinker -> talker (with its code predictor) -> code2wav, as steppers in one plan.

The thinker is a sparse Llama-family decoder.  Besides its text it emits,
on port 1, what the talker reads: the user turns' tokens and then each
generated token through the talker's text projection, framed by the
markers transformers puts around them (see Thinker.step).  The talker is
a sparse decoder fed one such vector per 80 ms frame; a step samples the
frame's first codebook and its code predictor the other fifteen, one
after another, and the step emits the whole frame.  code2wav is a map
node over frames: a causal decoder, so a chunk's audio is final at its
right edge and the first chunk can be one frame.
"""

from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn.functional as F

from ..batch import ArBatch, Sampling
from ..kernels.sample import penalize, sample
from ..stepper import Binding, Manifest, Stepper
from . import loader
from .llama import Llama
from .snac import adopt

SAMPLE_RATE = 24000
#: The talker's sampling as the checkpoint's generation config has it; the code predictor samples with
#: top_k 50 and top_p 0.8 when the talker does.
TALKER_SAMPLING = {"temperature": 0.9, "top_k": 50, "top_p": 1.0, "repetition_penalty": 1.05, "max_new": 4096}


def config(path) -> dict:
    return loader.config(path)


def project(e: torch.Tensor, w: dict, p: str) -> torch.Tensor:
    """The talker's text (or hidden) projection: Linear, SiLU, Linear."""
    return F.linear(F.silu(F.linear(e, w[f"{p}.w1"], w[f"{p}.b1"])), w[f"{p}.w2"], w[f"{p}.b2"])


def projection_shapes(p: str, inp: int, inner: int, out: int) -> list:
    return [(f"{p}.w1", (inner, inp)), (f"{p}.b1", (inner,)), (f"{p}.w2", (out, inner)), (f"{p}.b2", (out,))]


def projection_targets(w: dict, p: str, name: str) -> dict:
    return {f"{name}.linear_fc1.weight": w[f"{p}.w1"], f"{name}.linear_fc1.bias": w[f"{p}.b1"],
            f"{name}.linear_fc2.weight": w[f"{p}.w2"], f"{name}.linear_fc2.bias": w[f"{p}.b2"]}


class Thinker(Llama):
    """The thinker: text on port 0; with a talker in the plan, the talker's input on port 1.

    A speaking row's cond is `[a0, a1, a2, s0, e0, s1, e1, ...]`: the three tokens
    that open the assistant's turn, then the prompt spans of the user turns
    (half-open), which are what the talker hears of the conversation.
    """

    def __init__(self, model: str, dtype: torch.dtype | None = None, **kw):
        path = loader.resolve(model)
        c = config(path)
        text = c["thinker_config"]["text_config"]
        super().__init__(model, name="thinker", dtype=dtype, config=text, prefix="thinker.", **kw)
        self.talker_hidden = c["talker_config"]["text_config"]["hidden_size"]
        self.talker_inner = c["talker_config"]["text_config"]["intermediate_size"]  # the projection's width
        self.markers = [c["tts_bos_token_id"], c["tts_eos_token_id"], c["tts_pad_token_id"]]
        size = 4 if dtype == torch.float32 else 2
        # A turn's start adds nine vectors around its first token (the assistant's opening and the markers).
        self.manifest = replace(self.manifest, emit=self.talker_hidden * size, emit_extra=9)

    def _shapes(self):
        return super()._shapes() + projection_shapes("text_proj", self.cfg.hidden, self.talker_inner, self.talker_hidden)

    def _targets(self):
        t = super()._targets()
        t.update(projection_targets(self.w, "text_proj", "talker.text_projection"))
        return t

    def bind(self, b: Binding) -> None:
        super().bind(b)
        self.emit_class = b.emit_class
        self.feeds = b.arena.pages(b.emit_page_bytes, (self.talker_hidden,), self.dtype)
        self.feed_ppc = self.feeds.shape[1]
        with torch.inference_mode():
            self.bos, self.eos, self.pad = self.text(torch.tensor(self.markers, device=b.device))

    def text(self, tokens: torch.Tensor) -> torch.Tensor:
        """What the talker reads of text tokens: their embeddings through its text projection."""
        return project(self.w["embed"][tokens], self.w, "text_proj")

    def _emit(self, vectors: torch.Tensor, pages: list[int]) -> tuple:
        mine, pages[:] = pages[: vectors.shape[0]], pages[vectors.shape[0] :]
        idx = torch.tensor(mine, device=self.device)
        self.feeds[idx // self.feed_ppc, idx % self.feed_ppc] = vectors.to(self.dtype)
        return ("pages", self.emit_class, mine), vectors.shape[0]

    @torch.inference_mode()
    def step(self, rows: list) -> list:
        if self.graphs is not None and self.graphs.fits(rows):
            logits = self.graphs.run(rows)
            s = Sampling.build(rows, self.device)
        else:
            batch = ArBatch.build(rows, self.tpp, self.ppc, self.device)
            logits = self.forward(batch)
            s = batch.sampling
        sampled = {}
        if s.rows:
            penalize(logits, s)
            sampled = dict(zip(s.rows, sample(logits, s, self.generator).tolist()))
        # What each speaking row sends the talker: text tokens to project, or markers; projected together.
        plans, tokens = [], []
        for i, r in enumerate(rows):
            if not r.emit:
                plans.append(None)
                continue
            t = sampled.get(i)
            cond = r.cond[1]
            opening, spans = cond[:3], cond[3:]
            items: list = []
            if r.generated == 0:
                lo, hi = r.start, r.start + len(r.tokens)
                for a, e in zip(spans[::2], spans[1::2]):
                    items += [("text", r.tokens[p - lo]) for p in range(max(a, lo), min(e, hi))]
                if t is not None:
                    items += [("text", x) for x in opening] + [("mark", self.pad)] * 4 + [("mark", self.bos), ("text", t)]
            elif t is not None:
                done = t in r.sampling["eos"] or r.generated + 1 >= r.sampling["max_new"]
                items.append(("mark", self.eos) if done else ("text", t))
            plans.append(items)
            tokens += [x for kind, x in items if kind == "text"]
        projected = iter(self.text(torch.tensor(tokens, device=self.device))) if tokens else iter(())
        outs = []
        for i, (r, items) in enumerate(zip(rows, plans)):
            t = sampled.get(i)
            if items is None:
                outs.append(t)
                continue
            extras = []
            if items:
                vectors = torch.stack([next(projected) if kind == "text" else x for kind, x in items])
                extras.append(self._emit(vectors, list(r.emit)))
            outs.append(extras if t is None else (t, extras))
        return outs


class TalkerLM(Llama):
    """The talker's sparse decoder: codec embeddings in, codec logits out, inputs always given as vectors."""

    use_graphs = False
    head = "codec_head.weight"

    def _targets(self):
        t = super()._targets()
        t[self.prefix + "model.codec_embedding.weight"] = t.pop(self.prefix + "model.embed_tokens.weight")
        return t


class CodePredictor:
    """The talker's code predictor: a small dense decoder run afresh every frame.

    From the talker's hidden state and the frame's first code it predicts the
    other codebooks one after another, each from the embedding of the last
    (transformers' Qwen3OmniMoeTalkerCodePredictorModelForConditionalGeneration).
    Its cache is at most `groups` positions and starts empty every frame.
    """

    def __init__(self, cfg: dict, groups: int):
        self.layers = cfg["num_hidden_layers"]
        self.hidden = cfg["hidden_size"]
        self.heads = cfg["num_attention_heads"]
        self.kv_heads = cfg["num_key_value_heads"]
        self.head_dim = cfg.get("head_dim") or self.hidden // self.heads
        self.inter = cfg["intermediate_size"]
        self.vocab = cfg["vocab_size"]
        self.eps = cfg.get("rms_norm_eps", 1e-6)
        self.theta = cfg.get("rope_theta", 10000.0)
        self.groups = groups

    def shapes(self) -> list:
        h, q, kv = self.hidden, self.heads * self.head_dim, self.kv_heads * self.head_dim
        out = [("cp.norm", (h,))]
        for i in range(self.layers):
            p = f"cp.{i}"
            out += [(f"{p}.ln1", (h,)), (f"{p}.qkv", (q + 2 * kv, h)), (f"{p}.o", (h, q)), (f"{p}.q_norm", (self.head_dim,)),
                    (f"{p}.k_norm", (self.head_dim,)), (f"{p}.ln2", (h,)), (f"{p}.gate_up", (2 * self.inter, h)),
                    (f"{p}.down", (h, self.inter))]
        for g in range(self.groups - 1):
            out += [(f"cp.embed.{g}", (self.vocab, h)), (f"cp.head.{g}", (self.vocab, h))]
        return out

    def targets(self, w: dict, prefix: str) -> dict:
        q, kv = self.heads * self.head_dim, self.kv_heads * self.head_dim
        t = {prefix + "model.norm.weight": w["cp.norm"]}
        for i in range(self.layers):
            p, n = f"cp.{i}", f"{prefix}model.layers.{i}."
            t[n + "input_layernorm.weight"] = w[f"{p}.ln1"]
            t[n + "post_attention_layernorm.weight"] = w[f"{p}.ln2"]
            t[n + "self_attn.q_proj.weight"] = w[f"{p}.qkv"][:q]
            t[n + "self_attn.k_proj.weight"] = w[f"{p}.qkv"][q : q + kv]
            t[n + "self_attn.v_proj.weight"] = w[f"{p}.qkv"][q + kv :]
            t[n + "self_attn.o_proj.weight"] = w[f"{p}.o"]
            t[n + "self_attn.q_norm.weight"] = w[f"{p}.q_norm"]
            t[n + "self_attn.k_norm.weight"] = w[f"{p}.k_norm"]
            t[n + "mlp.gate_proj.weight"] = w[f"{p}.gate_up"][: self.inter]
            t[n + "mlp.up_proj.weight"] = w[f"{p}.gate_up"][self.inter :]
            t[n + "mlp.down_proj.weight"] = w[f"{p}.down"]
        for g in range(self.groups - 1):
            t[f"{prefix}model.codec_embedding.{g}.weight"] = w[f"cp.embed.{g}"]
            t[f"{prefix}lm_head.{g}.weight"] = w[f"cp.head.{g}"]
        return t

    def bind(self, w: dict, device: torch.device) -> None:
        self.w = w
        d = self.head_dim
        inv = 1.0 / self.theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d)
        angles = torch.arange(self.groups + 1, dtype=torch.float32)[:, None] * inv[None]
        self.cos, self.sin = angles.cos().to(device), angles.sin().to(device)

    @staticmethod
    def _norm(x, weight, eps):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(x.dtype)

    def _rope(self, x, pos):
        """NeoX rotation of x [B, heads, T, D] at positions pos [T]."""
        c, s = self.cos[pos][None, None], self.sin[pos][None, None]
        x1, x2 = x.float().chunk(2, dim=-1)
        return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).to(x.dtype)

    def _forward(self, x: torch.Tensor, cache: list, pos: torch.Tensor) -> torch.Tensor:
        """x [B, T, H] at positions pos, appending to the per-layer (k, v) cache; the normed last state [B, H]."""
        w, B, T = self.w, x.shape[0], x.shape[1]
        q_dim, kv_dim, d = self.heads * self.head_dim, self.kv_heads * self.head_dim, self.head_dim
        for i in range(self.layers):
            p = f"cp.{i}"
            h = self._norm(x, w[f"{p}.ln1"], self.eps)
            q, k, v = F.linear(h, w[f"{p}.qkv"]).split([q_dim, kv_dim, kv_dim], dim=-1)
            q = self._norm(q.view(B, T, self.heads, d), w[f"{p}.q_norm"], self.eps).transpose(1, 2)
            k = self._norm(k.view(B, T, self.kv_heads, d), w[f"{p}.k_norm"], self.eps).transpose(1, 2)
            v = v.view(B, T, self.kv_heads, d).transpose(1, 2)
            q, k = self._rope(q, pos), self._rope(k, pos)
            if cache[i] is not None:
                k, v = torch.cat((cache[i][0], k), 2), torch.cat((cache[i][1], v), 2)
            cache[i] = (k, v)
            rep = self.heads // self.kv_heads
            k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
            past = k.shape[2] - T
            mask = torch.ones(T, k.shape[2], dtype=torch.bool, device=x.device).tril(past)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            x = x + F.linear(o.transpose(1, 2).reshape(B, T, q_dim), w[f"{p}.o"])
            h = self._norm(x, w[f"{p}.ln2"], self.eps)
            gate, up = F.linear(h, w[f"{p}.gate_up"]).chunk(2, dim=-1)
            x = x + F.linear(F.silu(gate) * up, w[f"{p}.down"])
        return self._norm(x[:, -1], w["cp.norm"], self.eps)

    def predict(self, hidden: torch.Tensor, first: torch.Tensor, pick) -> tuple[torch.Tensor, torch.Tensor]:
        """The residual codes [B, groups - 1] of frames whose talker state is `hidden` [B, H] and whose first
        code's embedding is `first` [B, H]; and the sum of their embeddings [B, H], for the next frame's input."""
        cache: list = [None] * self.layers
        dev = hidden.device
        x = torch.stack((hidden, first), dim=1)
        h = self._forward(x, cache, torch.arange(2, device=dev))
        codes, total = [], torch.zeros_like(hidden)
        for g in range(self.groups - 1):
            c = pick(F.linear(h, self.w[f"cp.head.{g}"]).float())
            codes.append(c)
            e = self.w[f"cp.embed.{g}"][c]
            total = total + e
            if g + 1 < self.groups - 1:
                h = self._forward(e[:, None], cache, torch.tensor([g + 2], device=dev))
        return torch.stack(codes, dim=1), total


def _pick(greedy: bool, generator: torch.Generator | None, top_k: int = 50, top_p: float = 0.8):
    """How the code predictor chooses a code from logits [B, V]: greedily, or by top-k then nucleus sampling."""
    if greedy:
        return lambda logits: logits.argmax(-1)

    def pick(logits):
        v, i = logits.topk(min(top_k, logits.shape[-1]), dim=-1)
        p = v.softmax(-1)
        keep = (p.cumsum(-1) - p) < top_p
        p = torch.where(keep, p, torch.zeros_like(p))
        choice = torch.multinomial(p / p.sum(-1, keepdim=True), 1, generator=generator)
        return i.gather(-1, choice)[:, 0]

    return pick


class Talker(Stepper):
    """The talker: fed the thinker's vectors, one frame of codes per step.

    Its prompt is every vector the thinker sends before its first text token
    (the user turns, the assistant's opening, the markers) with the codec's
    own tokens added to the last six; every later step reads the next text
    vector (or the pad marker, once the text is spoken) plus the embeddings of
    the frame it made last.  A row's cond is the speaker's codec token.
    """

    def __init__(self, model: str, dtype: torch.dtype | None = None, tokens_per_page: int = 16, max_tokens: int = 4096,
                 max_rows: int = 64, thinker: str = "thinker"):
        self.path = loader.resolve(model)
        c = config(self.path)
        t = c["talker_config"]
        self.thinker = thinker
        self.groups = t["num_code_groups"]
        self.eos = t["codec_eos_token_id"]
        self.opening = [t["codec_nothink_id"], t["codec_think_bos_id"], t["codec_think_eos_id"]]
        self.codec_pad, self.codec_bos = t["codec_pad_id"], t["codec_bos_id"]
        self.speakers = {k.lower(): v for k, v in t["speaker_id"].items()}
        self.text_pad = c["tts_pad_token_id"]
        text = {**t["text_config"], "model_type": "qwen3_omni_moe_talker_text"}
        self.vocab = text["vocab_size"]
        self.lm = TalkerLM(model, name="talker", dtype=dtype, tokens_per_page=tokens_per_page, max_tokens=max_tokens,
                           max_rows=max_rows, config=text, prefix="talker.")
        self.predictor = CodePredictor(t["code_predictor_config"], self.groups)
        self.sampling = {**TALKER_SAMPLING, "eos": [self.eos]}
        m = self.lm.manifest
        self.manifest = Manifest(name=m.name, kind="fed", max_tokens=m.max_tokens, max_rows=m.max_rows, kv=m.kv,
                                 state_bytes_per_token=m.state_bytes_per_token)
        #: Per request: the sum of the residual codebooks' embeddings of the last frame, for the next step.
        self.last: dict[int, torch.Tensor] = {}

    def bind(self, b: Binding) -> None:
        lm, cp = self.lm, self.predictor
        # The code predictor's weights share the talker's run of the arena.
        shapes = lm._shapes
        lm._shapes = lambda: shapes() + cp.shapes()
        targets = lm._targets
        lm._targets = lambda: {**targets(), **cp.targets(lm.w, "talker.code_predictor.")}
        lm.bind(b)
        cp.bind(lm.w, b.device)
        self.device, self.dtype = b.device, lm.dtype
        hidden = lm.cfg.hidden
        bytes_per_vector = hidden * lm.w["embed"].element_size()
        theirs = b.arena.page_bytes(b.arena.named[f"{self.thinker}.emit"])
        if theirs != bytes_per_vector:
            raise ValueError(f"{self.thinker} emits {theirs}-byte pages, the talker reads {bytes_per_vector}-byte ones")
        self.feeds = b.arena.pages(bytes_per_vector, (hidden,), self.dtype)
        self.feed_ppc = self.feeds.shape[1]
        # One page holds the pad marker (the thinker's tts_pad through the text projection): rows past the
        # text read it, so every decode row has a page.
        want = {"thinker.model.embed_tokens.weight"} | {f"talker.text_projection.linear_fc{i}.{k}" for i in (1, 2)
                                                         for k in ("weight", "bias")}
        got = {name: t.to(b.device, self.dtype) for name, t in loader.tensors(lm.path) if name in want}
        w = {"p.w1": got["talker.text_projection.linear_fc1.weight"], "p.b1": got["talker.text_projection.linear_fc1.bias"],
             "p.w2": got["talker.text_projection.linear_fc2.weight"], "p.b2": got["talker.text_projection.linear_fc2.bias"]}
        with torch.inference_mode():
            pad = project(got["thinker.model.embed_tokens.weight"][self.text_pad], w, "p")
        self.pad_page = b.arena.core.alloc(b.arena.page_class("talker.pad", bytes_per_vector), 1)[0]
        self.feeds[self.pad_page // self.feed_ppc, self.pad_page % self.feed_ppc] = pad
        self.generator = lm.generator

    def end(self, request: int) -> None:
        self.last.pop(request, None)

    def _vectors(self, pages) -> torch.Tensor:
        idx = torch.as_tensor(pages, device=self.device)
        return self.feeds[idx // self.feed_ppc, idx % self.feed_ppc]

    @torch.inference_mode()
    def step(self, rows: list) -> list:
        lm, embed = self.lm, self.lm.w["embed"]
        batch = ArBatch.build(rows, lm.tpp, lm.ppc, self.device)
        x = torch.empty(batch.input_ids.shape[0], lm.cfg.hidden, dtype=self.dtype, device=self.device)
        cu = batch.cu_seqlens_q.tolist()
        for i, r in enumerate(rows):
            s, e = cu[i], cu[i + 1]
            if r.start < r.warmup:
                # Prompt chunk: the thinker's vectors, the codec's opening, speaker, pad and bos on the last six.
                v = self._vectors(r.embeds).clone()
                codec = [*self.opening, r.cond[1][0], self.codec_pad, self.codec_bos]
                for j, tok in enumerate(codec):
                    pos = r.warmup - len(codec) + j
                    if r.start <= pos < r.start + len(r.tokens):
                        v[pos - r.start] += embed[tok]
                x[s:e] = v
            else:
                # The last frame (its first code is this row's token) and the next text vector, or the pad.
                x[s:e] = embed[batch.input_ids[s:e]] + self.last[r.request] + self._vectors([r.embeds[0] if r.embeds else self.pad_page])
        logits, hidden = lm.forward(batch, hidden=True, embeds=x)
        sm = batch.sampling
        outs: list = [None] * len(rows)
        if not sm.rows:
            return outs
        # Only codes and the end may come first: transformers suppresses the vocabulary's last 1024 but the end.
        mask = torch.zeros(self.vocab, dtype=torch.bool, device=self.device)
        mask[self.vocab - 1024 :] = True
        mask[self.eos] = False
        logits[:, mask] = float("-inf")
        sm.seen = [[t for t in rows[i].context + rows[i].tokens if t >= 0] for i in sm.rows]
        penalize(logits, sm)
        firsts = sample(logits, sm, self.generator)
        h = hidden[batch.logits_idx]
        greedy = all(rows[i].sampling["temperature"] <= 0 for i in sm.rows)
        residual, total = self.predictor.predict(h, embed[firsts], _pick(greedy, self.generator))
        for j, (row, first) in enumerate(zip(sm.rows, firsts.tolist())):
            r = rows[row]
            # The end makes no frame, nor does the last first code: transformers predicts a frame's other
            # codebooks at the next step, and there is none.
            if first == self.eos or r.generated + 1 >= r.sampling["max_new"]:
                outs[row] = first
                continue
            self.last[r.request] = total[j]
            outs[row] = [first, *residual[j].tolist()]
        return outs


class Code2Wav(Stepper):
    """Frames of codes to 24 kHz PCM16: transformers' causal code2wav over a chunk with left context.

    A map node: every step decodes the frames that arrived with `lookback`
    frames before them and keeps the new ones' samples.  The decoder is
    causal, so a chunk's samples are final up to its right edge; the left
    context stands in for the long history the sliding attention chains back.
    """

    manifest = Manifest(name="code2wav", kind="map", max_tokens=1 << 20, max_rows=16, apart=True)

    def __init__(self, model: str):
        self.path = loader.resolve(model)
        c = config(self.path)
        self.cfg = c["code2wav_config"]
        self.eos = c["talker_config"]["codec_eos_token_id"]

    def bind(self, b: Binding) -> None:
        from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeCode2WavConfig
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeCode2Wav

        self.device = b.device
        model = Qwen3OmniMoeCode2Wav._from_config(Qwen3OmniMoeCode2WavConfig.from_dict(self.cfg)).float().eval()
        model.requires_grad_(False)
        state = {n[len("code2wav."):]: t for n, t in loader.tensors(self.path) if n.startswith("code2wav.")}
        missing, _ = model.load_state_dict(state, strict=False)
        if missing:
            raise ValueError(f"checkpoint lacks {missing[:5]}")
        self.run = adopt(model, b.arena)
        self.model = model
        self.samples_per_frame = model.total_upsample
        # N frames make samples_per_frame * N - delay samples: the causal convolutions' latency.
        with torch.inference_mode():
            n = model(torch.zeros(1, self.cfg["num_quantizers"], 2, dtype=torch.long, device=b.device)).shape[-1]
        self.delay = 2 * self.samples_per_frame - n

    @torch.inference_mode()
    def step(self, rows: list) -> list:
        outs = []
        for r in rows:
            # The talker's last token is a lone code, not a frame.
            frames = [v for _, _, (_, v) in r.elements if len(v) == self.cfg["num_quantizers"]]
            lo = r.from_pos
            start = r.to_pos - r.fresh
            end = min(r.to_pos, lo + len(frames))
            if end <= start:
                outs.append([])
                continue
            codes = torch.tensor(frames[: end - lo], device=self.device).t()[None]  # [1, groups, frames]
            wav = self.model(codes).reshape(-1)
            keep = wav[(start - lo) * self.samples_per_frame - self.delay if start else 0 :]
            pcm = (keep.clamp(-1, 1) * 32767).to(torch.int16).cpu().numpy().tobytes()
            outs.append([(("bytes", pcm), keep.numel())])
        return outs
