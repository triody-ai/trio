"""Qwen3-Omni: a thinker with audio and image inputs, or a spoken answer.

The text-only output pipeline runs Encoder and ThinkerOnly. The spoken
pipeline runs Thinker -> Talker (with its code predictor) -> Code2Wav.

The thinker is a sparse Llama-family decoder.  Besides its text it emits,
on `thinker.hidden`, what the talker reads: the user turns' tokens and then each
generated token through the talker's text projection, framed by the
markers transformers puts around them (see Thinker.step).  The talker is
a sparse decoder fed one such vector per 80 ms frame; a step samples the
frame's first codebook and its code predictor the other fifteen, one
after another, and the step emits the whole frame.  code2wav is a window
over frames: a causal decoder, so a chunk's audio is final at its
right edge and the first chunk can be one frame.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F

from ..batch import ArBatch, Sampling
from ..graph import DecodeGraphs, PrefillGraphs, capturing, position_rows
from ..kernels import select
from ..kernels.sample import penalize, sample
from ..stepper import Binding, Manifest, Stepper
from . import loader
from . import qwen_omni as omni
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
    return {
        f"{name}.linear_fc1.weight": w[f"{p}.w1"],
        f"{name}.linear_fc1.bias": w[f"{p}.b1"],
        f"{name}.linear_fc2.weight": w[f"{p}.w2"],
        f"{name}.linear_fc2.bias": w[f"{p}.b2"],
    }


class Encoder(omni.OmniEncoder):
    """The two input towers. Each page holds a decoder embedding and its DeepStack residuals."""

    def __init__(
        self, model: str, dtype: torch.dtype | None = None, max_batch_size: int = 8, *, reuse_screen: bool = False
    ):
        self.reuse_screen = reuse_screen
        path = loader.resolve(model)
        thinker = config(path)["thinker_config"]
        vision = thinker["vision_config"]
        shape = (1 + len(vision["deepstack_visual_indexes"]), vision["out_hidden_size"])
        super().__init__(
            path, thinker, thinker["audio_token_id"], thinker["image_token_id"], dtype, max_batch_size, shape
        )

    @staticmethod
    def towers():
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
            Qwen3OmniMoeAudioEncoder,
            Qwen3OmniMoeVisionEncoder,
        )

        return Qwen3OmniMoeAudioEncoder, Qwen3OmniMoeVisionEncoder

    def audio_tokens(self, samples: int) -> int:
        """Three stride-two convolutions per 100-frame chunk, including the last partial chunk."""
        full, tail = divmod(-(-samples // self.hop), 2 * self.audio["n_window"])
        return 13 * full + (tail + 7) // 8

    def clip(self, samples: np.ndarray) -> omni.Element:
        samples = samples[: self.seconds * self.rate]
        payload = omni.HEADER.pack(0, 0, 0) + samples.astype(np.float32).tobytes()
        return omni.Element(self.audio_token, payload, self.audio_tokens(len(samples)))

    def _hear(self, body):
        # SDPA reads window boundaries as a list in every block. Keep them on the host for both towers.
        n = self.audio_tokens(len(body) // 4)
        window = 13 * (self.ears.n_window_infer // (2 * self.ears.n_window))
        cu = torch.tensor([*range(0, n, window), n], dtype=torch.int32, device="cpu")
        audio = super()._hear(body, cu_seqlens=cu)
        # Audio has no residual to inject into the first layers.
        return F.pad(audio[:, None], (0, 0, 0, self.feed_shape[0] - 1))

    def bind(self, b: Binding) -> None:
        super().bind(b)
        if not self.reuse_screen:
            return
        # One screen, including its DeepStack residuals. Cap the pinned run even
        # when the processor allows very large images.
        limit = min(1024, self.pixels[1] // (self.patch * self.merge) ** 2)
        run = b.arena.reserve(limit * b.emit_page_bytes)
        self.screen = run.tensor((limit, *self.feed_shape), self.dtype)
        self.screen_key = None
        self.screen_length = 0

    def _screen(self, data, h, w):
        if not self.reuse_screen:
            return super()._screen(data, h, w)
        # Include dimensions as well as pixels. Keep no copy of the raw image.
        n = h * w // (self.patch * self.merge) ** 2
        key = hashlib.sha256(data).digest() if n <= len(self.screen) else None
        if key is not None and key == self.screen_key:
            # The destination is a view of the whole arena, including this run.
            return self.screen[:n].clone()
        out = super()._screen(data, h, w)
        if key is None:
            n = 0
        else:
            self.screen[:n].copy_(out)
        if n < self.screen_length:
            self.screen[n : self.screen_length].zero_()
        self.screen_length, self.screen_key = n, key
        return out

    def _see(self, rgb, grid):
        patches = self.patches(rgb).to(self.dtype)
        cu = torch.tensor([0, len(patches)], dtype=torch.int32, device="cpu")
        out = self.eyes(patches, grid_thw=grid, cu_seqlens=cu)
        return torch.stack([out.pooler_output, *out.deepstack_features], dim=1)


class ThinkerOnly(Llama):
    """The input side of Qwen3-Omni. Nothing is projected to a talker or emitted beside text."""

    rope_axes = 3

    def __init__(self, model: str, **kw):
        thinker = config(loader.resolve(model))["thinker_config"]
        super().__init__(model, name="thinker", config=thinker["text_config"], prefix="thinker.", **kw)
        self.vision_start = thinker["vision_start_token_id"]
        self.layers = 1 + len(thinker["vision_config"]["deepstack_visual_indexes"])

    def bind(self, b: Binding) -> None:
        sections = self.cfg.rope_scaling["mrope_section"]
        axis = torch.zeros(self.cfg.head_dim // 2, dtype=torch.long)
        axis[1 : 3 * sections[1] : 3] = 1
        axis[2 : 3 * sections[2] : 3] = 2
        self.axis, self.worker = axis.to(b.device), torch.arange(len(axis), device=b.device)
        super().bind(b)
        self.seen = b.arena.pages(b.arena.named["encoder.emit"], (self.layers, self.cfg.hidden), self.dtype)

        if self.graphs is not None:
            # A screen prompt changes on every decision. Capture short prefill batches as well as decode.
            limit = min(self.manifest.max_num_batched_tokens, 1024)
            self.coords = torch.zeros((3, limit), dtype=torch.long, device=b.device)
            self.media = torch.zeros((limit, self.layers, self.cfg.hidden), dtype=self.dtype, device=b.device)
            self.prefill = PrefillGraphs(
                self._captured,
                b.device,
                min(self.manifest.max_batch_size, 8),
                limit,
                self.graphs.max_pages,
                self.tpp,
                self.ppc,
                self.graphs.scratch,
            )
            self.prefill.capture()

    def rotary(self, positions):
        if positions.dim() == 1:
            return super().rotary(positions)
        at = positions[self.axis].t()
        return self.cos[at, self.worker], self.sin[at, self.worker]

    def _captured(self, batch, _):
        n = batch.input_ids.shape[0]
        batch.rope = self.coords[:, :n]
        return self._prompt(batch, self.media[:n])

    def _prompt(self, batch, media):
        # Each text row has zeros in the residual planes. This keeps the operation static under a graph.
        ids = batch.input_ids
        embeds = torch.where(ids[:, None] < 0, media[:, 0], self.w["embed"][ids.clamp(min=0)])

        def after(layer, x):
            if layer + 1 < self.layers:
                x.add_(media[:, layer + 1])

        x = self.residual(batch, embeds, after)
        h = self.rms_norm(x[batch.logits_idx], self.w["norm"], self.cfg.eps)
        return F.linear(h, self.w["lm_head"]).float()

    def logits(self, steps):
        rope = omni.image_positions(steps, self.vision_start)
        if self.graphs is not None and self.graphs.fits(steps) and not any(r.embeds for r in steps):
            return self.graphs.run(steps, rope), Sampling.build(steps, self.device)

        capture = self.prefill is not None and self.prefill.fits(steps)
        pages = [p for r in steps for p in r.embeds]
        n = sum(len(r.tokens) for r in steps)
        if capture:
            media = self.media[:n].zero_()
        else:
            batch = ArBatch.build(steps, self.tpp, self.ppc, self.device)
            if rope is not None:
                batch.rope = torch.from_numpy(rope).to(self.device)
            if not pages:
                return self.forward(batch), batch.sampling
            media = self.seen.new_zeros((n, self.layers, self.cfg.hidden))

        if pages:
            # The placeholder indices are already on the host. A CUDA nonzero here would synchronize the stream.
            given = torch.tensor(
                [i for i, t in enumerate(t for r in steps for t in r.tokens) if t < 0], device=self.device
            )
            idx = torch.tensor(pages, device=self.device)
            ppc = self.seen.shape[1]
            media[given] = self.seen[idx // ppc, idx % ppc]
        if capture:
            if rope is None:
                rope = np.concatenate([np.arange(r.start, r.start + len(r.tokens)) for r in steps])
            self.coords[:, :n].copy_(torch.from_numpy(rope), non_blocking=True)
            return self.prefill.run(steps), Sampling.build(steps, self.device)
        return self._prompt(batch, media), batch.sampling


class Thinker(Llama):
    """The thinker: its text; with a talker in the pipeline, the talker's input (`hidden`).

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
        # Four decode steps a batch: the host is back once every four tokens, not between each.
        self.manifest = replace(self.manifest, emit=self.talker_hidden * size, emit_extra=9, decode_steps=4)

    def _shapes(self):
        return super()._shapes() + projection_shapes(
            "text_proj", self.cfg.hidden, self.talker_inner, self.talker_hidden
        )

    def _targets(self):
        t = super()._targets()
        t.update(projection_targets(self.w, "text_proj", "talker.text_projection"))
        return t

    def bind(self, b: Binding) -> None:
        super().bind(b)
        self.emit_class = b.emit_class
        self.feeds = b.arena.pages(b.emit_class, (self.talker_hidden,), self.dtype)
        self.feed_ppc = self.feeds.shape[1]
        with torch.inference_mode():
            self.marks = self.text(torch.tensor(self.markers, device=b.device))  # bos, eos, pad

    def text(self, tokens: torch.Tensor) -> torch.Tensor:
        """What the talker reads of text tokens: their embeddings through its text projection."""
        return project(self.w["embed"][tokens], self.w, "text_proj")

    def _emit(self, vectors: torch.Tensor, pages: list[int]) -> tuple:
        mine, pages[:] = pages[: vectors.shape[0]], pages[vectors.shape[0] :]
        idx = torch.tensor(mine, device=self.feeds.device)  # the talker's arena, perhaps another GPU
        self.feeds[idx // self.feed_ppc, idx % self.feed_ppc] = vectors.to(self.feeds.device, self.dtype)
        return ("pages", self.emit_class, mine), vectors.shape[0]

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        # Each sampling row's tokens: one, or several from a batch of decode steps on the device.
        several = (
            any(r.decode_steps > 1 for r in steps)
            and all(r.sample for r in steps)
            and self.graphs is not None
            and self.graphs.fits(steps)
        )
        if several:
            s = Sampling.build(steps, self.device)
            made = self.graphs.run_steps(steps, lambda logits: sample(logits, s)).t().tolist()
            sampled = {i: kept(made[i][: r.decode_steps], r) for i, r in enumerate(steps)}
        else:
            logits, s = self.logits(steps)
            sampled = {}
            if s.rows:
                penalize(logits, s)
                sampled = {i: [t] for i, t in zip(s.rows, sample(logits, s).tolist())}
        # What each speaking row sends the talker, as rows of one table: every text token of the batch
        # projected together, then the markers.  A text token is its place in `tokens`, a marker -1 - k.
        bos, eos, pad = -1, -2, -3
        pipelines, tokens = [], []
        for i, r in enumerate(steps):
            if not r.emit:
                pipelines.append(None)
                continue
            got = sampled.get(i, [])
            cond = r.cond[1]
            opening, spans = cond[:3], cond[3:]
            text: list[int] = []
            if r.generated == 0:
                lo, hi = r.start, r.start + len(r.tokens)
                for a, e in zip(spans[::2], spans[1::2]):
                    text += r.tokens[max(a, lo) - lo : min(e, hi) - lo]
                if got:
                    text += opening
            else:
                # The text spoken, and the end marker in place of the token that ends the answer.
                ending = bool(got) and ends(got, r)
                text += got[:-1] if ending else got
            ids = list(range(len(tokens), len(tokens) + len(text)))
            tokens += text
            if r.generated == 0 and got:
                tokens.append(got[0])
                ids += [pad] * 4 + [bos, len(tokens) - 1]
            elif r.generated and got and ending:
                ids.append(eos)
            pipelines.append(ids)
        if tokens or any(pipelines):
            table = torch.cat((self.text(torch.tensor(tokens, device=self.device, dtype=torch.long)), self.marks))
        outs = []
        for i, (r, ids) in enumerate(zip(steps, pipelines)):
            got = sampled.get(i)
            extras = []
            if ids:
                idx = torch.tensor([x if x >= 0 else len(tokens) - 1 - x for x in ids], device=self.device)
                extras.append(self._emit(table[idx], list(r.emit)))
            if several and got:
                outs.append((got, extras))  # a tuple: a bare list of ints would be a frame
            elif ids is None:
                outs.append(got[0] if got else None)
            else:
                outs.append(extras if not got else (got[0], extras))
        return outs


def ends(tokens: list[int], row) -> bool:
    """Whether the last of a row's new tokens ends its answer (an end token, or its last allowed)."""
    return tokens[-1] in row.sampling["eos"] or row.generated + len(tokens) >= row.sampling["max_new"]


def kept(tokens: list[int], row) -> list[int]:
    """A row's tokens from a batch of several steps, up to and with the one that ends the answer."""
    for j, t in enumerate(tokens):
        if t in row.sampling["eos"] or row.generated + j + 1 >= row.sampling["max_new"]:
            return tokens[: j + 1]
    return tokens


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
        self.top_k = min(TOP_K, self.vocab)

    def shapes(self) -> list:
        h, q, kv = self.hidden, self.heads * self.head_dim, self.kv_heads * self.head_dim
        out = [("cp.norm", (h,))]
        for i in range(self.layers):
            p = f"cp.{i}"
            out += [
                (f"{p}.ln1", (h,)),
                (f"{p}.qkv", (q + 2 * kv, h)),
                (f"{p}.o", (h, q)),
                (f"{p}.q_norm", (self.head_dim,)),
                (f"{p}.k_norm", (self.head_dim,)),
                (f"{p}.ln2", (h,)),
                (f"{p}.gate_up", (2 * self.inter, h)),
                (f"{p}.down", (h, self.inter)),
            ]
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
        self.device = device
        d = self.head_dim
        inv = 1.0 / self.theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d)
        angles = torch.arange(self.groups + 1, dtype=torch.float32)[:, None] * inv[None]
        self.cos, self.sin = angles.cos().to(device), angles.sin().to(device)
        # Fifteen passes a frame of kernels a few microseconds long: the count of launches is the cost, so a
        # layer is nine of them (projection to cache in one, every residual add with the norm after it).
        self.rms_norm = select("rms_norm", device)
        self.qk_norm_rope_kv = select("qk_norm_rope_kv", device)
        self.add_rms_norm = select("add_rms_norm", device)
        self.silu_mul = select("silu_mul", device)

    def _forward(self, x: torch.Tensor, kv: tuple, lo: int) -> torch.Tensor:
        """x [B, T, H] at positions lo.., written into the static cache kv = (k, v) [layers, B, positions, kvh, D]
        and attending to everything before; the normed last state [B, H].  Every shape is fixed by (B, T, lo)."""
        w, B, T = self.w, x.shape[0], x.shape[1]
        q_dim, d, hi = self.heads * self.head_dim, self.head_dim, lo + T
        mask = None if T == 1 else torch.ones(T, hi, dtype=torch.bool, device=x.device).tril(lo)
        x = x.reshape(B * T, -1).contiguous()  # the residual, updated in place
        h = self.rms_norm(x, w["cp.0.ln1"], self.eps)
        for i in range(self.layers):
            p = f"cp.{i}"
            q = self.qk_norm_rope_kv(
                F.linear(h, w[f"{p}.qkv"]),
                w[f"{p}.q_norm"],
                w[f"{p}.k_norm"],
                self.cos,
                self.sin,
                self.eps,
                self.heads,
                kv[0][i],
                kv[1][i],
                lo,
                T,
            )
            o = F.scaled_dot_product_attention(
                q.view(B, T, self.heads, d).transpose(1, 2),
                kv[0][i, :, :hi].transpose(1, 2),
                kv[1][i, :, :hi].transpose(1, 2),
                attn_mask=mask,
                enable_gqa=True,
            )
            x, h = self.add_rms_norm(
                x, F.linear(o.transpose(1, 2).reshape(B * T, q_dim), w[f"{p}.o"]), w[f"{p}.ln2"], self.eps
            )
            gate, up = F.linear(h, w[f"{p}.gate_up"]).chunk(2, dim=-1)
            after = w[f"cp.{i + 1}.ln1"] if i + 1 < self.layers else w["cp.norm"]
            x, h = self.add_rms_norm(x, F.linear(self.silu_mul(gate, up), w[f"{p}.down"]), after, self.eps)
        return h.view(B, T, -1)[:, -1]

    def buffers(self, rows: int, dtype: torch.dtype) -> dict:
        """The static inputs, cache and outputs of `predict` for `rows` rows."""
        dev, g = self.device, self.groups
        cache = (rows, g + 1, self.kv_heads, self.head_dim)
        return {
            "kv": (
                torch.zeros(self.layers, *cache, dtype=dtype, device=dev),
                torch.zeros(self.layers, *cache, dtype=dtype, device=dev),
            ),
            "hidden": torch.zeros(rows, self.hidden, dtype=dtype, device=dev),
            "first": torch.zeros(rows, self.hidden, dtype=dtype, device=dev),
            "greedy": torch.ones(rows, dtype=torch.bool, device=dev),
            "noise": torch.zeros(g - 1, rows, self.top_k, device=dev),
        }

    def predict(self, buf: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """The residual codes [B, groups - 1] of frames whose talker state is buf["hidden"] and whose first code's
        embedding is buf["first"], and the sum of their embeddings [B, H] for the next frame's input.

        Fixed shapes throughout, so a decode step's prediction captures into one CUDA graph.  A sampled code is
        top-k then nucleus, chosen by the Gumbel noise in buf["noise"] (the same distribution as drawing from the
        kept probabilities); a greedy row takes the most likely code.
        """
        kv = buf["kv"]
        h = self._forward(torch.stack((buf["hidden"], buf["first"]), dim=1), kv, 0)
        codes, total = [], torch.zeros_like(buf["hidden"])
        for g in range(self.groups - 1):
            logits = F.linear(h, self.w[f"cp.head.{g}"]).float()
            v, i = logits.topk(self.top_k, dim=-1)
            p = v.softmax(-1)
            keep = (p.cumsum(-1) - p) < TOP_P
            drawn = i.gather(-1, torch.where(keep, p.log() + buf["noise"][g], float("-inf")).argmax(-1, keepdim=True))[
                :, 0
            ]
            c = torch.where(buf["greedy"], i[:, 0], drawn)
            codes.append(c)
            e = self.w[f"cp.embed.{g}"][c]
            total = total + e
            if g + 1 < self.groups - 1:
                h = self._forward(e[:, None], kv, g + 2)
        return torch.stack(codes, dim=1), total


#: The code predictor's sampling when the talker samples (transformers: top_k 50, top_p 0.8, temperature 1).
TOP_K, TOP_P = 50, 0.8


class Talker(Stepper):
    """The talker: fed the thinker's vectors, one frame of codes per step.

    Its prompt is every vector the thinker sends before its first text token
    (the user turns, the assistant's opening, the markers) with the codec's
    own tokens added to the last six; every later step reads the next text
    vector (or the pad marker, once the text is spoken) plus the embeddings of
    the frame it made last.  A row's cond is the speaker's codec token.
    """

    def __init__(
        self,
        model: str,
        dtype: torch.dtype | None = None,
        tokens_per_page: int = 16,
        max_num_batched_tokens: int = 4096,
        max_batch_size: int = 64,
        thinker: str = "thinker",
    ):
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
        self.lm = TalkerLM(
            model,
            name="talker",
            dtype=dtype,
            tokens_per_page=tokens_per_page,
            max_num_batched_tokens=max_num_batched_tokens,
            max_batch_size=max_batch_size,
            config=text,
            prefix="talker.",
        )
        self.predictor = CodePredictor(t["code_predictor_config"], self.groups)
        self.sampling = {**TALKER_SAMPLING, "eos": [self.eos]}
        m = self.lm.manifest
        self.manifest = Manifest(
            name=m.name,
            autoregressive=True,
            max_num_batched_tokens=m.max_num_batched_tokens,
            max_batch_size=m.max_batch_size,
            kv_page_bytes=m.kv_page_bytes,
            tokens_per_page=m.tokens_per_page,
            state_bytes_per_token=m.state_bytes_per_token,
        )
        #: Per session: the sum of the residual codebooks' embeddings of the last frame, for the next step.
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
        emit = b.arena.named[f"{self.thinker}.emit"]
        theirs = b.arena.page_bytes(emit)
        if theirs != bytes_per_vector:
            raise ValueError(f"{self.thinker} emits {theirs}-byte pages, the talker reads {bytes_per_vector}-byte ones")
        # The thinker's pages, where the engine put them (here, when the thinker writes to this device).
        self.feeds = b.arena.pages(emit, (hidden,), self.dtype)
        self.feed_ppc = self.feeds.shape[1]
        # One page holds the pad marker (the thinker's tts_pad through the text projection): rows past the
        # text read it, so every decode row has a page.
        want = {"thinker.model.embed_tokens.weight"} | {
            f"talker.text_projection.linear_fc{i}.{k}" for i in (1, 2) for k in ("weight", "bias")
        }
        got = {name: t.to(b.device, self.dtype) for name, t in loader.tensors(lm.path) if name in want}
        w = {
            "p.w1": got["talker.text_projection.linear_fc1.weight"],
            "p.b1": got["talker.text_projection.linear_fc1.bias"],
            "p.w2": got["talker.text_projection.linear_fc2.weight"],
            "p.b2": got["talker.text_projection.linear_fc2.bias"],
        }
        with torch.inference_mode():
            pad = project(got["thinker.model.embed_tokens.weight"][self.text_pad], w, "p")
        self.pad_page = b.arena.core.alloc(b.arena.of(emit).page_class("talker.pad", bytes_per_vector), 1)[0]
        self.feeds[self.pad_page // self.feed_ppc, self.pad_page % self.feed_ppc] = pad.to(self.feeds.device)
        # Decode steps on CUDA replay graphs: the talker's forward over a static input buffer, and the code
        # predictor's fifteen steps; the inputs are assembled outside them.
        self.graphs = self.prefill = None
        self.buckets = list(position_rows(lm.manifest.max_batch_size))
        self.inputs = torch.zeros(self.buckets[-1], hidden, dtype=self.dtype, device=b.device)
        self.predictions: dict[int, tuple] = {}
        # Only codes and the end may come first: transformers suppresses the vocabulary's last 1024 but the end.
        self.suppressed = torch.zeros(self.vocab, dtype=torch.bool, device=b.device)
        self.suppressed[self.vocab - 1024 :] = True
        self.suppressed[self.eos] = False
        if b.device.type == "cuda":
            scratch = b.arena.core.alloc(b.kv_class, 1)[0]
            max_pages = min(-(-lm.cfg.max_position // lm.tpp), 8192)
            self.graphs = DecodeGraphs(
                self._decode, b.device, lm.manifest.max_batch_size, max_pages, lm.tpp, lm.ppc, scratch
            )
            self.graphs.capture()
            self.prefill = PrefillGraphs(
                self._prompt,
                b.device,
                min(lm.manifest.max_batch_size, 16),
                lm.manifest.max_num_batched_tokens,
                max_pages,
                lm.tpp,
                lm.ppc,
                scratch,
                hidden=hidden,
                dtype=self.dtype,
            )
            self.prefill.capture()
            self._capture_predictor()

    def _decode(self, batch: ArBatch):
        """What the decode graphs capture: the forward over the static inputs, logits and hidden states."""
        return self.lm.forward(batch, hidden=True, embeds=self.inputs[: batch.input_ids.shape[0]])

    def _prompt(self, batch: ArBatch, embeds: torch.Tensor):
        """What the prefill graphs capture: logits and hidden states of the sampling rows."""
        logits, hidden = self.lm.forward(batch, hidden=True, embeds=embeds)
        return logits, hidden[batch.logits_idx]

    @torch.inference_mode()
    def _capture_predictor(self) -> None:
        pool = torch.cuda.graph_pool_handle()
        for n in reversed(self.buckets):
            buf = self.predictor.buffers(n, self.dtype)
            self.predictor.predict(buf)  # warm up outside the capture
            torch.cuda.synchronize(self.device)
            graph = torch.cuda.CUDAGraph()
            with capturing(graph, self.device, pool):
                out = self.predictor.predict(buf)
            self.predictions[n] = (graph, buf, out)

    def _predict(
        self, hidden: torch.Tensor, first: torch.Tensor, greedy: list[bool], sm: Sampling
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The code predictor over B rows: a captured graph for the bucket on CUDA, the same code eagerly elsewhere."""
        B = hidden.shape[0]
        n = next((b for b in self.buckets if b >= B), None) if self.predictions else None
        graph, buf, out = self.predictions[n] if n is not None else (None, self.predictor.buffers(B, self.dtype), None)
        buf["hidden"][:B] = hidden
        buf["first"][:B] = first
        buf["greedy"][:B] = torch.tensor(greedy, device=self.device)
        if not all(greedy):
            levels, _, k = buf["noise"].shape  # each row's noise is its session's own: Sampling.uniforms
            u = sm.uniforms(levels, k).transpose(0, 1).to(self.device).clamp_(1e-20, 1)
            buf["noise"][:, : u.shape[1]].copy_(-torch.log(-torch.log(u)))
        if graph is None:
            codes, total = self.predictor.predict(buf)
        else:
            graph.replay()
            codes, total = out
        # The graph's outputs are its static buffers: the next replay overwrites them.
        return codes[:B].clone(), total[:B].clone()

    def end(self, session: int) -> None:
        self.last.pop(session, None)

    def _vectors(self, pages) -> torch.Tensor:
        idx = torch.as_tensor(pages, device=self.feeds.device)
        return self.feeds[idx // self.feed_ppc, idx % self.feed_ppc].to(self.device)

    def _next(self, steps: list) -> torch.Tensor:
        """Decode rows' inputs [B, H]: the last frame (its first code is the row's token, the rest summed in
        self.last) and the next text vector, or the pad once the text is spoken."""
        ids = torch.tensor([r.tokens[0] for r in steps], device=self.device)
        last = torch.stack([self.last[r.session] for r in steps])
        return (
            self.lm.w["embed"][ids] + last + self._vectors([r.embeds[0] if r.embeds else self.pad_page for r in steps])
        )

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        lm, embed = self.lm, self.lm.w["embed"]
        if self.graphs is not None and all(r.start >= r.warmup for r in steps) and self.graphs.fits(steps):
            self.inputs[: len(steps)] = self._next(steps)
            logits, h = self.graphs.run(steps)
            sm = Sampling.build(steps, self.device)
        else:
            batch = ArBatch.build(steps, lm.tpp, lm.ppc, self.device)
            x = torch.empty(batch.input_ids.shape[0], lm.cfg.hidden, dtype=self.dtype, device=self.device)
            cu = batch.cu_seqlens_q.tolist()
            for i, r in enumerate(steps):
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
                    x[s:e] = self._next([r])
            if self.prefill is not None and self.prefill.fits(steps):
                logits, h = self.prefill.run(steps, embeds=x)
            else:
                logits, h = self._prompt(batch, x)
            sm = batch.sampling
        outs: list = [None] * len(steps)
        if not sm.rows:
            return outs
        logits.masked_fill_(self.suppressed, float("-inf"))  # no host sync, unlike indexing by a mask
        sm.seen = [[t for t in steps[i].context + steps[i].tokens if t >= 0] for i in sm.rows]
        penalize(logits, sm)
        firsts = sample(logits, sm)
        greedy = [steps[i].sampling["temperature"] <= 0 for i in sm.rows]
        residual, total = self._predict(h, embed[firsts], greedy, sm)  # h: the sampling rows' states
        frames = torch.cat((firsts[:, None], residual), dim=1).tolist()  # one wait for the device, not one a row
        for j, (row, frame) in enumerate(zip(sm.rows, frames)):
            r = steps[row]
            # The end makes no frame, nor does the last first code: transformers predicts a frame's other
            # codebooks at the next step, and there is none.
            if frame[0] == self.eos or r.generated + 1 >= r.sampling["max_new"]:
                outs[row] = frame[0]
                continue
            self.last[r.session] = total[j]
            outs[row] = frame
        return outs


class Code2Wav(Stepper):
    """Frames of codes to 24 kHz PCM16: transformers' causal code2wav over a chunk with left context.

    A window: every step decodes the frames that arrived with `context`
    frames before them and keeps the new ones' samples; the first step takes
    `first` frames and the next ones grow to `chunk`.  The decoder is
    causal, so a chunk's samples are final up to its right edge; the left
    context stands in for the long history the sliding attention chains back.
    """

    def __init__(self, model: str, chunk: int = 25, context: int = 25, first: int = 1):
        self.path = loader.resolve(model)
        self.manifest = Manifest(
            name="code2wav",
            stride=chunk,
            lookback=context,
            first=first,
            max_num_batched_tokens=1 << 20,
            max_batch_size=16,
            own_worker=True,
        )
        # On CUDA each window's length, for every batch bucket, replays a captured decode; so does a lone frame.
        self.lengths = sorted({1, *self.manifest.windows()})
        c = config(self.path)
        self.cfg = c["code2wav_config"]
        self.eos = c["talker_config"]["codec_eos_token_id"]

    def bind(self, b: Binding) -> None:
        from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeCode2WavConfig
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeCode2Wav

        self.device = b.device
        model = Qwen3OmniMoeCode2Wav._from_config(Qwen3OmniMoeCode2WavConfig.from_dict(self.cfg)).float().eval()
        model.requires_grad_(False)
        state = {n[len("code2wav.") :]: t for n, t in loader.tensors(self.path) if n.startswith("code2wav.")}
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
        self.buckets = [n for n in (1, 2, 4, 8, 16) if n <= self.manifest.max_batch_size]
        self.graphs: dict[tuple[int, int], tuple] = {}
        if b.device.type == "cuda":
            self._capture()

    @torch.inference_mode()
    def _capture(self) -> None:
        pool = torch.cuda.graph_pool_handle()
        for n in reversed(self.buckets):
            for length in reversed(self.lengths):
                codes = torch.zeros(n, self.cfg["num_quantizers"], length, dtype=torch.long, device=self.device)
                self.model(codes)  # warm up outside the capture
                torch.cuda.synchronize(self.device)
                graph = torch.cuda.CUDAGraph()
                with capturing(graph, self.device, pool):
                    out = self.model(codes)
                self.graphs[(n, length)] = (graph, codes, out)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Audio [B, samples] of codes [B, groups, frames]: on CUDA a captured decode for the bucket, the codes
        padded on the right to its length, which the causal decoder's earlier samples never see."""
        B, _, L = codes.shape
        n = next((b for b in self.buckets if b >= B), None) if self.graphs else None
        length = next((x for x in self.lengths if x >= L), None) if n else None
        if length is None:
            return self.model(codes).reshape(B, -1)
        graph, buf, out = self.graphs[(n, length)]
        buf.zero_()
        buf[:B, :, :L] = codes
        graph.replay()
        return out.reshape(n, -1)[:B, : L * self.samples_per_frame - self.delay].clone()

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        """Every row's new samples; rows whose windows (new frames and their context) are as long go through the
        decoder together."""
        outs: list = [[] for _ in steps]
        groups: dict[int, list] = {}
        for i, r in enumerate(steps):
            # The talker's last token is a lone code, not a frame.
            frames = [v for _, _, (_, v) in r.elements if len(v) == self.cfg["num_quantizers"]]
            lo, start = r.from_pos, r.to_pos - r.fresh
            end = min(r.to_pos, lo + len(frames))
            if end > start:
                groups.setdefault(end - lo, []).append((i, frames[: end - lo], start - lo))
        for members in groups.values():
            codes = torch.tensor([f for _, f, _ in members], device=self.device).transpose(1, 2)  # [B, groups, frames]
            wavs = self.decode(codes)
            for (i, _, new), wav in zip(members, wavs):
                keep = wav[new * self.samples_per_frame - self.delay if new else 0 :]
                pcm = (keep.clamp(-1, 1) * 32767).to(torch.int16).cpu().numpy().tobytes()
                outs[i] = [(("bytes", pcm), keep.numel())]
        return outs
