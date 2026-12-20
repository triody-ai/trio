"""MiMo-V2.6-Flash-RL text decoder and numerical reference for the distributed executor.

The native stepper keeps the released expert weights packed and accepts media
embeddings from an encoder. One arena must hold the decoder. Expert expansion
here is for numerical checks, not the multi-GPU serving path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from ..arena import weight_bytes
from ..batch import ArBatch
from ..kernels import select
from ..kernels.reference import E2M1
from ..kernels.sample import penalize, sample
from ..stepper import Binding, Manifest, Stepper
from . import loader


@dataclass(frozen=True)
class Attention:
    heads: int
    groups: int
    dim: int
    value_dim: int
    rotary: int
    theta: float
    window: int
    sink: bool

    @classmethod
    def from_hf(cls, c: dict, local: bool):
        def get(name):
            return c.get("swa_" + name, c[name]) if local else c[name]

        heads = get("num_attention_heads")
        groups = get("num_key_value_heads")
        dim = get("head_dim")
        rotary = int(dim * c["partial_rotary_factor"])
        window = c["sliding_window"] if local else 0
        if not (0 < rotary <= dim and rotary % 2 == 0 and groups > 0 and heads > 0 and heads % groups == 0):
            raise ValueError("invalid MiMo rotary width or query groups")
        if local and (window is None or window <= 0):
            raise ValueError("MiMo local layers need a sliding window")
        return cls(
            heads,
            groups,
            dim,
            get("v_head_dim"),
            rotary,
            get("rope_theta"),
            window,
            c.get("add_swa_attention_sink_bias" if local else "add_full_attention_sink_bias", False),
        )

    @property
    def kv(self):
        return self.groups * (self.dim + self.value_dim)

    def angles(self, positions):
        frequency = torch.arange(0, self.rotary, 2, device=positions.device, dtype=torch.float32)
        inverse = 1.0 / (self.theta ** (frequency / self.rotary))
        angle = positions.float()[:, None] * inverse
        return angle.cos(), angle.sin()


def _rows(batch, lengths, offsets, ppc, tpp, window):
    """Gather addresses and causal visibility, shared across layers with the same window."""
    for i, (start, end, length) in enumerate(zip(offsets, offsets[1:], lengths)):
        # Bound a local prefill tile to two windows' worth of keys, even
        # when a long prompt was admitted as a single scheduler step.
        for lo in range(start, end, window or end - start):
            hi = min(end, lo + window) if window else end
            first = length - (end - lo)
            left = max(first + 1 - window, 0) if window else 0
            pos = torch.arange(left, first + hi - lo, device=batch.input_ids.device)
            pages = batch.block_tables[i, pos // tpp]
            mask = None
            if hi - lo > 1:
                distance = pos[first - left :, None] - pos
                mask = distance < 0
                if window:
                    mask |= distance >= window
            yield slice(lo, hi), (pages // ppc, pages % ppc, pos % tpp), mask


def _attend(q, kv, spec, mask, sink):
    """Broadcast each KV head over its own query group. The sink is a logit with value zero."""
    groups, dim = spec.groups, spec.dim
    k, v = kv.split((groups * dim, groups * spec.value_dim), dim=-1)
    q = q.view(len(q), groups, spec.heads // groups, dim)
    scores = torch.einsum("thrd,khd->hrtk", q, k.view(-1, groups, dim)).flatten(0, 1)
    scores.mul_(dim**-0.5)
    if mask is not None:
        scores.masked_fill_(mask, -math.inf)
    if sink is not None:
        scores = torch.cat((scores, sink[:, None, None].expand(-1, len(q), 1)), dim=-1)
    weights = F.softmax(scores, dim=-1, dtype=torch.float32)[..., : len(kv)].to(q.dtype)
    values = v.view(-1, groups, spec.value_dim)
    return torch.einsum("hrtk,khd->thrd", weights.unflatten(0, (groups, -1)), values).reshape(len(q), -1)


def _weights(c, specs, dtype):
    """Checkpoint names and the shapes they occupy in the arena, excluding MTP and media encoders."""
    packed = bool(c.get("quantization_config"))
    hidden = c["hidden_size"]

    def matrix(name, rows, cols, expert=False, shards=1):
        if expert and packed:
            yield name + ".weight", (rows, cols // 2), torch.uint8
            yield name + ".weight_scale", (rows, cols // 32), torch.uint8
        else:
            yield name + ".weight", (rows, cols), dtype
            if packed:
                yield (
                    name + ".weight_scale_inv",
                    (shards * math.ceil(rows // shards / 128), math.ceil(cols / 128)),
                    torch.float32,
                )

    yield "model.embed_tokens.weight", (c["vocab_size"], hidden), dtype
    yield "lm_head.weight", (c["vocab_size"], hidden), dtype
    yield "model.norm.weight", (hidden,), dtype
    for i, spec in enumerate(specs):
        layer = f"model.layers.{i}."
        yield layer + "input_layernorm.weight", (hidden,), dtype
        yield layer + "post_attention_layernorm.weight", (hidden,), dtype
        yield from matrix(
            layer + "self_attn.qkv_proj", spec.heads * spec.dim + spec.kv, hidden, shards=c["num_key_value_heads"]
        )
        yield layer + "self_attn.o_proj.weight", (hidden, spec.heads * spec.value_dim), dtype
        if spec.sink:
            yield layer + "self_attn.attention_sink_bias", (spec.heads,), dtype
        sparse = c["moe_layer_freq"][i]
        if sparse:
            count = c["n_routed_experts"]
            yield layer + "mlp.gate.weight", (count, hidden), torch.float32
            yield layer + "mlp.gate.e_score_correction_bias", (count,), torch.float32
        middle = c["moe_intermediate_size" if sparse else "intermediate_size"]
        for expert in range(c["n_routed_experts"] if sparse else 1):
            name = layer + (f"mlp.experts.{expert}." if sparse else "mlp.")
            yield from matrix(name + "gate_proj", middle, hidden, sparse)
            yield from matrix(name + "up_proj", middle, hidden, sparse)
            yield from matrix(name + "down_proj", hidden, middle, sparse)


def _expand(matrix, scales, shards):
    """FP8 scales restart at each training shard, including a partial last block."""
    tiles = matrix.unflatten(0, (shards, -1))
    rows = scales.unflatten(0, (shards, -1)).repeat_interleave(128, 1)[:, : tiles.shape[1]]
    if matrix.shape[1] % 128:
        tiles.mul_(rows.repeat_interleave(128, 2)[:, :, : matrix.shape[1]])
    else:
        tiles.unflatten(-1, (-1, 128)).mul_(rows[..., None])


def _load(path, arena, c, specs, dtype):
    layout = _weights(c, specs, dtype)
    shapes = {name: (shape, dtype) for name, shape, dtype in layout}
    run = arena.reserve(weight_bytes(list(shapes.values())))
    weights = {name: run.tensor(*spec) for name, spec in shapes.items()}
    fp8 = {n.removesuffix("_scale_inv") for n in shapes if n.endswith(".weight_scale_inv")}
    for name, src in loader.tensors(path, shapes):
        shape, dtype = shapes.pop(name)
        if src.shape != shape or (src.dtype == torch.uint8) != (dtype == torch.uint8):
            raise ValueError(f"unexpected MiMo tensor {name}: {src.dtype} {tuple(src.shape)}")
        if (name in fp8) != (src.dtype == torch.float8_e4m3fn):
            raise ValueError(f"MiMo FP8 scales and weight disagree for {name}")
        weights[name].copy_(src)
    if shapes:
        raise ValueError(f"checkpoint lacks {next(iter(shapes))}")
    # Each packed layer has four [Q, K, V] chunks, including layers with
    # eight KV heads. The 3392 rows of a global chunk have 27 scales.
    for name, scales in weights.items():
        if not name.endswith(".weight_scale_inv"):
            continue
        matrix = weights[name.removesuffix("_scale_inv")]
        if ".qkv_proj." not in name:
            _expand(matrix, scales, 1)
            continue
        spec = specs[int(name.split(".")[2])]
        shards = c["num_key_value_heads"]
        _expand(matrix, scales, shards)
        parts = (spec.heads * spec.dim, spec.groups * spec.dim, spec.groups * spec.value_dim)
        chunks = matrix.unflatten(0, (shards, -1)).split([width // shards for width in parts], dim=1)
        matrix.copy_(torch.cat([part.flatten(0, 1) for part in chunks]))
    return weights


def _table(device):
    """One row per packed byte, low nibble first."""
    values = torch.tensor((*E2M1, *(-x for x in E2M1)), device=device, dtype=torch.float32)
    byte = torch.arange(256, device=device)
    return torch.stack((values[byte & 15], values[byte >> 4]), dim=1)


def _swiglu(x, weights, name, table):
    def project(hidden, proj):
        key = name + proj + "_proj.weight"
        w = weights[key]
        if w.dtype == torch.uint8:
            scales = weights[key + "_scale"]
            blocks = table[w.long()].view(*scales.shape, 32)
            factors = torch.exp2(scales.float() - 127)
            w = (blocks * factors[..., None]).flatten(1).to(x.dtype)
        return F.linear(hidden, w)

    return project(F.silu(project(x, "gate")) * project(x, "up"), "down")


def _mlp(x, weights, name, c, table):
    if name + "gate.weight" not in weights:
        return _swiglu(x, weights, name, table)
    top = c["num_experts_per_tok"]
    scores = F.linear(x.float(), weights[name + "gate.weight"]).sigmoid()
    # The correction bias affects membership only.
    ids = (scores + weights[name + "gate.e_score_correction_bias"]).topk(top, sorted=False).indices
    mix = scores.gather(1, ids)
    if top > 1 and c["norm_topk_prob"]:
        mix = mix / (mix.sum(-1, keepdim=True) + 1e-20)
    if c.get("routed_scaling_factor") is not None:
        mix *= c["routed_scaling_factor"]
    # Project all rows of each active expert together, without one-hot masks.
    counts = torch.bincount(ids.flatten(), minlength=scores.shape[1]).tolist()
    order = ids.flatten().argsort()
    rows = order // top
    factors = mix.flatten()[order, None]
    out = torch.zeros_like(x, dtype=torch.float32)
    offset = 0
    for expert, count in enumerate(counts):
        if count:
            span = slice(offset, offset + count)
            indices = rows[span]
            y = _swiglu(x.index_select(0, indices), weights, f"{name}experts.{expert}.", table)
            out.index_add_(0, indices, y * factors[span])
            offset += count
    return out.to(x.dtype)


@dataclass(frozen=True)
class Config:
    max_position: int
    eos: tuple[int, ...]


class MiMo(Stepper):
    def __init__(self, path, max_num_batched_tokens=512, *, dtype=torch.float32, tokens_per_page=4):
        if dtype not in (torch.float32, torch.bfloat16, torch.float16) or tokens_per_page <= 0:
            raise ValueError("expected floating point MiMo KV pages")
        self.path = Path(path)
        self.c = c = loader.config(self.path)
        if (
            c["model_type"] != "mimo_v2"
            or c["attention_projection_layout"] != "fused_qkv"
            or c.get("attention_bias")
            or c.get("tie_word_embeddings")
            or c.get("hidden_act", "silu") != "silu"
            or c.get("topk_method", "noaux_tc") != "noaux_tc"
            or c.get("scoring_func", "sigmoid") != "sigmoid"
            or c.get("n_shared_experts")
            or c["n_group"] != 1
            or c["topk_group"] != 1
            or (c.get("rope_parameters") or {}).get("rope_type", "default") != "default"
        ):
            raise ValueError("expected MiMo-V2 fused QKV and ungrouped sigmoid routing")
        quant = c.get("quantization_config")
        if quant and (
            quant.get("quant_method") != "fp8"
            or quant.get("weight_block_size") != [128, 128]
            or quant.get("store_dtype") != "mxfp4"
            or quant.get("mxfp4_block_size") != 32
            or c["hidden_size"] % 32
            or c["moe_intermediate_size"] % 32
        ):
            raise ValueError("expected FP8 projections and MXFP4 experts with blocks of 32")
        pattern = c["hybrid_layer_pattern"]
        if len(pattern) != c["num_hidden_layers"] or len(c["moe_layer_freq"]) != len(pattern) or set(pattern) - {0, 1}:
            raise ValueError("invalid MiMo hybrid layer pattern")
        if any(c["moe_layer_freq"]) and not 0 < c["num_experts_per_tok"] <= c["n_routed_experts"]:
            raise ValueError("invalid MiMo number of active experts")
        self.specs = [Attention.from_hf(c, local) for local in pattern]
        if quant and any(s.groups % c["num_key_value_heads"] for s in self.specs):
            raise ValueError("MiMo QKV shards must contain whole key/value heads")
        self.cfg = Config(c["max_position_embeddings"], (c["eos_token_id"],))
        self.dtype = dtype
        self.tpp = tokens_per_page
        # K and V have different widths, and SWA has twice as many KV heads.
        self.width = sum(spec.kv for spec in self.specs)
        size = self.width * dtype.itemsize
        self.manifest = Manifest(
            name="lm",
            autoregressive=True,
            max_num_batched_tokens=max_num_batched_tokens,
            kv_page_bytes=size * self.tpp,
            tokens_per_page=self.tpp,
            state_bytes_per_token=size,
        )

    def bind(self, b: Binding):
        if self.manifest.kv_page_bytes > b.arena.chunk_bytes:
            raise ValueError("MiMo KV page exceeds one arena chunk, reduce tokens_per_page")
        self.device = b.device
        self.weights = _load(self.path, b.arena, self.c, self.specs, self.dtype)
        self.table = _table(b.device)
        self.rope = select("rope", b.device)
        self.norm = select("rms_norm", b.device)
        pages = b.arena.pages(b.kv_class, (self.tpp, self.width), self.dtype)
        self.ppc = pages.shape[1]
        self.layers = pages.split([spec.kv for spec in self.specs], dim=-1)
        feed = b.arena.named.get("encoder.emit")
        self.feeds = b.arena.pages(feed, (self.c["hidden_size"],), torch.float32) if feed is not None else None

    def _attention(self, x, slots, layer, spec, name, rows, angles):
        qkv = F.linear(x, self.weights[name + "qkv_proj.weight"])
        q, k, v = qkv.split((spec.heads * spec.dim, spec.groups * spec.dim, spec.groups * spec.value_dim), dim=-1)
        q, k = (t.view(len(x), -1, spec.dim) for t in (q, k))
        d = spec.rotary
        qr, kr = self.rope(q[..., :d], k[..., :d], *angles)
        q[..., :d], k[..., :d] = qr, kr
        scale = self.c.get("attention_value_scale")
        if scale is not None:
            v.mul_(scale)
        layer[slots] = qkv[:, -spec.kv :]
        sink = self.weights.get(name + "attention_sink_bias")
        result = [_attend(q[span], layer[address], spec, mask, sink) for span, address, mask in rows]
        return F.linear(torch.cat(result), self.weights[name + "o_proj.weight"])

    @torch.inference_mode()
    def forward(self, batch: ArBatch, feeds=()):
        if batch.hole is not None:
            raise ValueError("MiMo does not support skipping a span of cached positions")
        w = self.weights
        x = w["model.embed_tokens.weight"][batch.input_ids.clamp(min=0)]
        if feeds:
            if self.feeds is None:
                raise ValueError("MiMo media embeddings require an encoder")
            ppc = self.feeds.shape[1]
            ids = torch.tensor(feeds, device=self.feeds.device)
            x[batch.input_ids < 0] = self.feeds[ids // ppc, ids % ppc].to(x)
        slots = batch.slots.unbind(1)
        lengths, offsets = batch.seq_lens.tolist(), batch.cu_seqlens_q.tolist()
        rows = {s: list(_rows(batch, lengths, offsets, self.ppc, self.tpp, s.window)) for s in set(self.specs)}
        angles = {s: s.angles(batch.positions) for s in rows}
        eps = self.c["layernorm_epsilon"]
        for i, (spec, layer) in enumerate(zip(self.specs, self.layers, strict=True)):
            name = f"model.layers.{i}."
            h = self.norm(x, w[name + "input_layernorm.weight"], eps)
            x = x + self._attention(h, slots, layer, spec, name + "self_attn.", rows[spec], angles[spec])
            h = self.norm(x, w[name + "post_attention_layernorm.weight"], eps)
            x = x + _mlp(h, w, name + "mlp.", self.c, self.table)
        if not batch.sampling.rows:
            return None
        h = self.norm(x[batch.logits_idx], w["model.norm.weight"], eps)
        return F.linear(h, w["lm_head.weight"]).float()

    @torch.inference_mode()
    def step(self, steps):
        batch = ArBatch.build(steps, self.tpp, self.ppc, self.device)
        logits = self.forward(batch, [p for step in steps for p in step.embeds])
        sampling = batch.sampling
        out = [None] * len(steps)
        if sampling.rows:
            penalize(logits, sampling)
            for row, token in zip(sampling.rows, sample(logits, sampling).tolist(), strict=True):
                out[row] = token
        return out
