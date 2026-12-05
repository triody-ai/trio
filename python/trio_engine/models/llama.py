"""Llama-family decoders: Llama 1/2/3, Mistral, Qwen2/2.5, Qwen3, Qwen3-MoE, and Qwen3-VL's text.

One stepper covers them; the differences are a few config bits (qkv bias,
per-head qk norm, rope scaling) and whether the MLP is sparse (experts,
top k, an optional shared expert).  Weights live in one pinned run of the
arena; KV lives in pages of it.

A decoder may be cut after a layer: it keeps no final norm and no head,
and what it is for is its residual stream there (an encoder that
conditions another model, as Qwen3-VL's layer 50 conditions MiniMax-H3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

from ..arena import weight_bytes
from ..batch import ArBatch, Sampling
from ..graph import DecodeGraphs, PrefillGraphs
from ..kernels import select
from ..kernels.sample import penalize, sample
from ..stepper import Binding, Manifest, Stepper
from . import loader


@dataclass(frozen=True)
class LlamaConfig:
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    vocab: int
    eps: float
    rope_theta: float
    rope_scaling: dict | None
    tie_embeddings: bool
    qkv_bias: bool
    qk_norm: bool
    max_position: int
    eos: tuple[int, ...]
    #: Sparse MLPs: experts, how many each token takes, their width, whether their weights are renormalized.
    experts: int = 0
    top_k: int = 0
    moe_intermediate: int = 0
    norm_topk: bool = True
    #: A dense expert every token also takes, gated by sigmoid(x . g) (0: none).
    shared_intermediate: int = 0

    @classmethod
    def from_hf(cls, c: dict) -> LlamaConfig:
        kind = c["model_type"]
        qwen3 = (
            "qwen3",
            "qwen3_moe",
            "qwen3_vl_text",
            "qwen3_omni_moe_text",
            "qwen3_omni_moe_talker_text",
            "qwen3_omni_moe_talker_code_predictor",
        )
        if kind not in ("llama", "mistral", "qwen2", "qwen2_5_omni_text", *qwen3):
            raise ValueError(f"not a llama-family model: {kind}")
        experts = c.get("num_experts") or c.get("num_local_experts") or 0  # transformers 5 writes the latter
        if experts and (c.get("mlp_only_layers") or c.get("decoder_sparse_step", 1) != 1):
            raise NotImplementedError("dense layers among sparse ones")
        heads = c["num_attention_heads"]
        rope = c.get("rope_parameters") or {}
        eos = c.get("eos_token_id")
        eos = () if eos is None else (eos,) if isinstance(eos, int) else tuple(eos)
        return cls(
            hidden=c["hidden_size"],
            layers=c["num_hidden_layers"],
            heads=heads,
            kv_heads=c.get("num_key_value_heads", heads),
            head_dim=c.get("head_dim") or c["hidden_size"] // heads,
            intermediate=c["intermediate_size"],
            vocab=c["vocab_size"],
            eps=c.get("rms_norm_eps", 1e-6),
            rope_theta=rope.get("rope_theta", c.get("rope_theta", 10000.0)),
            rope_scaling=c.get("rope_scaling") or rope or None,
            tie_embeddings=c.get("tie_word_embeddings", False),
            qkv_bias=kind in ("qwen2", "qwen2_5_omni_text") or bool(c.get("attention_bias", False)),
            qk_norm=kind in qwen3,
            max_position=c.get("max_position_embeddings", 8192),
            eos=eos,
            experts=experts,
            top_k=c.get("num_experts_per_tok", 0) if experts else 0,
            moe_intermediate=c.get("moe_intermediate_size", 0) if experts else 0,
            norm_topk=bool(c.get("norm_topk_prob", True)),
            shared_intermediate=c.get("shared_expert_intermediate_size") or 0 if experts else 0,
        )


def inv_freq(cfg: LlamaConfig, device: torch.device | None = None) -> torch.Tensor:
    d = cfg.head_dim
    f = 1.0 / cfg.rope_theta ** (torch.arange(0, d, 2, dtype=torch.float32, device=device) / d)
    rs = cfg.rope_scaling or {}
    kind = rs.get("rope_type", rs.get("type", "default"))
    if kind == "llama3":
        factor, low, high, old = (
            rs["factor"],
            rs["low_freq_factor"],
            rs["high_freq_factor"],
            rs["original_max_position_embeddings"],
        )
        wavelen = 2 * math.pi / f
        smooth = (old / wavelen - low) / (high - low)
        f = torch.where(
            wavelen > old / low,
            f / factor,
            torch.where(wavelen < old / high, f, (1 - smooth) * f / factor + smooth * f),
        )
    elif kind not in ("default", "mrope"):
        # mrope with one position per axis, which is all text needs, is plain RoPE (interleaved or not, and
        # Qwen3-VL's says "default" with its sections beside it).
        raise NotImplementedError(f"rope scaling {kind}")
    return f


def turned(keys: torch.Tensor, old: torch.Tensor, new: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
    """Keys [n, ..., head_dim] turned by RoPE at positions `old` [n], turned at `new` instead: back by the
    angles of `old` and on by those of `new`, each angle in float32 and its cos and sin in the keys' dtype."""

    def cos_sin(pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = torch.einsum("i,j->ij", pos.to(torch.float32), inv)
        shape = (len(pos),) + (1,) * (keys.dim() - 2) + (-1,)
        cos, sin = (torch.cat([f, f], dim=-1).to(keys.dtype).view(shape) for f in (a.cos(), a.sin()))
        return cos, sin

    def half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    cos, sin = cos_sin(old)
    base = cos * keys - sin * half(keys)
    cos, sin = cos_sin(new)
    return cos * base + sin * half(base)


class Llama(Stepper):
    #: Checkpoint name of the output projection.
    head = "lm_head.weight"
    #: Positions a query attends to, its own the last; 0: all before it.
    window = 0

    def __init__(
        self,
        model: str,
        name: str = "lm",
        dtype: torch.dtype | None = None,
        tokens_per_page: int = 16,
        max_num_batched_tokens: int = 8192,
        max_batch_size: int = 256,
        config: dict | None = None,
        prefix: str = "",
        layers: int | None = None,
    ):
        """`layers`: cut the decoder after that many: it keeps no final norm and no head, and does not sample."""
        self.path = loader.resolve(model)
        #: Checkpoint tensor names start with this (a sub-model of a larger checkpoint).
        self.prefix = prefix
        #: Where the decoder stack's tensors sit: `model.` in a plain checkpoint, deeper in a multimodal one.
        self.trunk = "model."
        c = config or loader.config(self.path)
        if c["model_type"] == "qwen3_vl":
            c, self.trunk = c["text_config"], "model.language_model."
        cfg = LlamaConfig.from_hf(c)
        if layers is not None and not 0 < layers <= cfg.layers:
            raise ValueError(f"cannot cut {cfg.layers} layers at {layers}")
        self.cut = layers is not None
        # The checkpoint decides whether the head is tied: a tied head is saved once, as the embedding.
        self.cfg = replace(
            cfg,
            layers=layers or cfg.layers,
            tie_embeddings=not self.cut and prefix + self.head not in loader.names(self.path),
        )
        self.dtype = dtype
        self.tpp = tokens_per_page
        #: When a list, the residual stream after the embedding and every layer is appended to it.
        self.trace: list | None = None
        c = self.cfg
        self.kv_token_bytes = c.layers * 2 * c.kv_heads * c.head_dim * (2 if dtype != torch.float32 else 4)
        self.manifest = Manifest(
            name=name,
            autoregressive=True,
            max_num_batched_tokens=max_num_batched_tokens,
            max_batch_size=max_batch_size,
            kv_page_bytes=self.kv_token_bytes * tokens_per_page,
            tokens_per_page=tokens_per_page,
            state_bytes_per_token=self.kv_token_bytes,
        )

    def _shapes(self) -> list[tuple[str, tuple[int, ...]]]:
        c = self.cfg
        qkv = (c.heads + 2 * c.kv_heads) * c.head_dim
        shapes = [("embed", (c.vocab, c.hidden))]
        if not self.cut:
            shapes.append(("norm", (c.hidden,)))
        if not self.cut and not c.tie_embeddings:
            shapes.append(("lm_head", (c.vocab, c.hidden)))
        for i in range(c.layers):
            shapes += [
                (f"{i}.ln1", (c.hidden,)),
                (f"{i}.qkv", (qkv, c.hidden)),
                (f"{i}.o", (c.hidden, c.heads * c.head_dim)),
                (f"{i}.ln2", (c.hidden,)),
            ]
            if c.experts:
                shapes += [
                    (f"{i}.router", (c.experts, c.hidden)),
                    (f"{i}.experts_gate_up", (c.experts, 2 * c.moe_intermediate, c.hidden)),
                    (f"{i}.experts_down", (c.experts, c.hidden, c.moe_intermediate)),
                ]
                if c.shared_intermediate:
                    shapes += [
                        (f"{i}.gate_up", (2 * c.shared_intermediate, c.hidden)),
                        (f"{i}.down", (c.hidden, c.shared_intermediate)),
                        (f"{i}.shared_gate", (1, c.hidden)),
                    ]
            else:
                shapes += [(f"{i}.gate_up", (2 * c.intermediate, c.hidden)), (f"{i}.down", (c.hidden, c.intermediate))]
            if c.qkv_bias:
                shapes.append((f"{i}.qkv_bias", (qkv,)))
            if c.qk_norm:
                shapes += [(f"{i}.q_norm", (c.head_dim,)), (f"{i}.k_norm", (c.head_dim,))]
        return shapes

    def _targets(self) -> dict[str, torch.Tensor]:
        """Checkpoint tensor name -> slice of our fused weights."""
        c = self.cfg
        q, k = c.heads * c.head_dim, c.kv_heads * c.head_dim
        t = {"model.embed_tokens.weight": self.w["embed"]}
        if not self.cut:
            t["model.norm.weight"] = self.w["norm"]
        if not self.cut and not c.tie_embeddings:
            t[self.head] = self.w["lm_head"]
        for i in range(c.layers):
            p = f"model.layers.{i}."
            t[p + "input_layernorm.weight"] = self.w[f"{i}.ln1"]
            t[p + "post_attention_layernorm.weight"] = self.w[f"{i}.ln2"]
            t[p + "self_attn.q_proj.weight"] = self.w[f"{i}.qkv"][:q]
            t[p + "self_attn.k_proj.weight"] = self.w[f"{i}.qkv"][q : q + k]
            t[p + "self_attn.v_proj.weight"] = self.w[f"{i}.qkv"][q + k :]
            t[p + "self_attn.o_proj.weight"] = self.w[f"{i}.o"]
            if c.experts:
                m = c.moe_intermediate
                t[p + "mlp.gate.weight"] = self.w[f"{i}.router"]
                for e in range(c.experts):
                    t[p + f"mlp.experts.{e}.gate_proj.weight"] = self.w[f"{i}.experts_gate_up"][e, :m]
                    t[p + f"mlp.experts.{e}.up_proj.weight"] = self.w[f"{i}.experts_gate_up"][e, m:]
                    t[p + f"mlp.experts.{e}.down_proj.weight"] = self.w[f"{i}.experts_down"][e]
                if c.shared_intermediate:
                    s = c.shared_intermediate
                    t[p + "mlp.shared_expert.gate_proj.weight"] = self.w[f"{i}.gate_up"][:s]
                    t[p + "mlp.shared_expert.up_proj.weight"] = self.w[f"{i}.gate_up"][s:]
                    t[p + "mlp.shared_expert.down_proj.weight"] = self.w[f"{i}.down"]
                    t[p + "mlp.shared_expert_gate.weight"] = self.w[f"{i}.shared_gate"]
            else:
                t[p + "mlp.gate_proj.weight"] = self.w[f"{i}.gate_up"][: c.intermediate]
                t[p + "mlp.up_proj.weight"] = self.w[f"{i}.gate_up"][c.intermediate :]
                t[p + "mlp.down_proj.weight"] = self.w[f"{i}.down"]
            if c.qkv_bias:
                t[p + "self_attn.q_proj.bias"] = self.w[f"{i}.qkv_bias"][:q]
                t[p + "self_attn.k_proj.bias"] = self.w[f"{i}.qkv_bias"][q : q + k]
                t[p + "self_attn.v_proj.bias"] = self.w[f"{i}.qkv_bias"][q + k :]
            if c.qk_norm:
                t[p + "self_attn.q_norm.weight"] = self.w[f"{i}.q_norm"]
                t[p + "self_attn.k_norm.weight"] = self.w[f"{i}.k_norm"]
        t = {self.trunk + k.removeprefix("model.") if k.startswith("model.") else k: v for k, v in t.items()}
        return {self.prefix + k: v for k, v in t.items()}

    def _adapt(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        """A checkpoint tensor as the fused weight wants it: as it is, unless a subclass has to reorder or cut it."""
        return tensor

    def bind(self, b: Binding) -> None:
        c = self.cfg
        self.device = b.device
        if self.dtype is None:
            self.dtype = torch.float32 if b.device.type == "cpu" else torch.bfloat16
        shapes = self._shapes()
        self.run = b.arena.reserve(weight_bytes([(s, self.dtype) for _, s in shapes]))
        self.w = {name: self.run.tensor(shape, self.dtype) for name, shape in shapes}
        targets = self._targets()
        seen = set()
        for name, tensor in loader.tensors(self.path, targets):
            targets[name].copy_(self._adapt(name, tensor).to(self.dtype))
            seen.add(name)
        missing = set(targets) - seen
        if missing:
            raise ValueError(f"checkpoint lacks {sorted(missing)[:5]}")
        if c.tie_embeddings and not self.cut:
            self.w["lm_head"] = self.w["embed"]

        kv = b.arena.pages(b.kv_class, (c.layers, 2, self.tpp, c.kv_heads, c.head_dim), self.dtype)
        self.kv = kv
        self.ppc = kv.shape[1]
        self.k_cache = [kv[:, :, i, 0] for i in range(c.layers)]
        self.v_cache = [kv[:, :, i, 1] for i in range(c.layers)]

        t = torch.arange(c.max_position, dtype=torch.float32)[:, None] * inv_freq(c)[None, :]
        self.cos = t.cos().to(b.device)
        self.sin = t.sin().to(b.device)
        self.scale = c.head_dim**-0.5

        self.rms_norm = select("rms_norm", b.device)
        self.rope = select("rope", b.device)
        self.write_kv = select("write_kv", b.device)
        self.attention = select("attention", b.device)
        self.silu_mul = select("silu_mul", b.device)
        self.moe = select("moe", b.device)

        self.binding = b
        self.graphs = self.prefill = None
        if b.device.type == "cuda" and self.use_graphs and not self.cut:  # what the graphs capture ends in logits
            scratch = b.arena.core.alloc(b.kv_class, 1)[0]
            max_pages = min(-(-c.max_position // self.tpp), 8192)
            self.graphs = DecodeGraphs(
                self.decode_forward,
                b.device,
                self.manifest.max_batch_size,
                max_pages,
                self.tpp,
                self.ppc,
                scratch,
                rope_axes=self.rope_axes,
            )
            self.graphs.capture()
            if not self.rope_axes:  # positions apart from slots come from the prompt: not in a static batch yet
                self.prefill = PrefillGraphs(
                    lambda batch, _: self.forward(batch),
                    b.device,
                    min(self.manifest.max_batch_size, 16),
                    self.manifest.max_num_batched_tokens,
                    max_pages,
                    self.tpp,
                    self.ppc,
                    scratch,
                )
                self.prefill.capture()

    #: Subclasses whose inputs are not token embeddings turn this off.
    use_graphs = True
    #: Axes of the RoPE positions a decode row gives apart from its slot (0: the slot is the position).
    rope_axes = 0

    def decode_forward(self, batch: ArBatch):
        """What the decode graphs capture; subclasses that need more than logits widen it."""
        return self.forward(batch)

    @torch.inference_mode()
    def forget(self, steps: list) -> None:
        """Each row's stretches of context forgotten (`step.forget`, `Manifest.sliding_elements`), out of its KV:
        what came after each moves down by its length, its keys turned back by as many positions, and its values
        as they were.  The keys are turned in their own dtype, an operation at a time, from angles in float32,
        which is how Realtime-Venus's own loop turns them (`drop_tokens_from_cache`): a call kept to a window
        says what that loop would only if its keys are rounded where that loop's are."""
        for r in steps:
            end = r.start + sum(n for _, n in r.forget)
            for start, n in r.forget:
                self._move(r, start + n, end, n)
                end -= n

    def _move(self, r, lo: int, hi: int, by: int) -> None:
        """Positions [lo, hi) of row `r`'s KV, `by` positions down."""
        if hi <= lo:
            return
        device = self.kv.device
        src = torch.arange(lo, hi, device=device)
        table = torch.tensor(r.pages, device=device)

        def at(pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            page = table[(pos - r.base) // self.tpp]
            return page // self.ppc, page % self.ppc, (pos - r.base) % self.tpp

        kv = self.kv[at(src)[0], at(src)[1], :, :, at(src)[2]]  # [n, layers, 2, kv_heads, head_dim]
        kv[:, :, 0] = turned(kv[:, :, 0], src, src - by, inv_freq(self.cfg, device))
        self.kv[at(src - by)[0], at(src - by)[1], :, :, at(src - by)[2]] = kv

    def rotary(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """cos and sin [T, head_dim/2] of the tokens at `positions` [T]."""
        return self.cos[positions], self.sin[positions]

    def forward(self, batch: ArBatch, hidden: bool = False, embeds: torch.Tensor | None = None):
        """Logits [S, vocab] for the sampling rows; with `hidden`, also the normed residual of every position.

        `embeds` [T, hidden] replaces the token embeddings of the batch.
        """
        c, w = self.cfg, self.w
        x = self.residual(batch, embeds)
        if hidden:
            # The normed residual of every position, as the last hidden state transformers reports.
            h = self.rms_norm(x, w["norm"], c.eps)
            return F.linear(h[batch.logits_idx], w["lm_head"]).float(), h
        h = self.rms_norm(x[batch.logits_idx], w["norm"], c.eps)
        return F.linear(h, w["lm_head"]).float()

    def residual(self, batch: ArBatch, embeds: torch.Tensor | None = None, after=None) -> torch.Tensor:
        """The residual stream [T, hidden] after the last layer, before the final norm: what transformers reports
        as `hidden_states[layers]` of a decoder that has more.  `after(i, x)`, if given, is called with the residual
        after layer i and may change it in place (Qwen3-VL adds its DeepStack features so)."""
        c, w = self.cfg, self.w
        T = batch.input_ids.shape[0]
        x = embeds if embeds is not None else w["embed"][batch.input_ids]
        if self.trace is not None:
            self.trace.append(x.clone())
        cos, sin = self.rotary(batch.positions if batch.rope is None else batch.rope)
        q_dim, kv_dim = c.heads * c.head_dim, c.kv_heads * c.head_dim
        for i in range(c.layers):
            h = self.rms_norm(x, w[f"{i}.ln1"], c.eps)
            qkv = F.linear(h, w[f"{i}.qkv"], w.get(f"{i}.qkv_bias"))
            q, k, v = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)
            q = q.view(T, c.heads, c.head_dim)
            k = k.view(T, c.kv_heads, c.head_dim)
            v = v.view(T, c.kv_heads, c.head_dim)
            if c.qk_norm:
                q = self.rms_norm(q, w[f"{i}.q_norm"], c.eps)
                k = self.rms_norm(k, w[f"{i}.k_norm"], c.eps)
            q, k = self.rope(q, k, cos, sin)
            self.write_kv(self.k_cache[i], self.v_cache[i], k, v, batch.slots)
            o = self.attention(
                q,
                self.k_cache[i],
                self.v_cache[i],
                batch.cu_seqlens_q,
                batch.seq_lens,
                batch.block_tables,
                self.tpp,
                self.scale,
                batch.max_seqlen_q,
                self.window,
            )
            x = x + F.linear(o.reshape(T, q_dim), w[f"{i}.o"])
            h = self.rms_norm(x, w[f"{i}.ln2"], c.eps)
            x = x + self.mlp(i, h)
            if after is not None:
                after(i, x)
            if self.trace is not None:
                self.trace.append(x.clone())
        return x

    def mlp(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """Layer i's MLP: dense SwiGLU, or experts with an optional gated shared one."""
        c, w = self.cfg, self.w
        if not c.experts:
            gate, up = F.linear(h, w[f"{i}.gate_up"]).chunk(2, dim=-1)
            return F.linear(self.silu_mul(gate, up), w[f"{i}.down"])
        out = self.moe(h, w[f"{i}.router"], w[f"{i}.experts_gate_up"], w[f"{i}.experts_down"], c.top_k, c.norm_topk)
        if c.shared_intermediate:
            gate, up = F.linear(h, w[f"{i}.gate_up"]).chunk(2, dim=-1)
            out = out + torch.sigmoid(F.linear(h, w[f"{i}.shared_gate"])) * F.linear(
                self.silu_mul(gate, up), w[f"{i}.down"]
            )
        return out

    def logits(self, steps: list) -> tuple[torch.Tensor, Sampling]:
        """The sampling rows' logits and parameters: from a decode graph, a prefill graph, or eagerly."""
        if self.graphs is not None and self.graphs.fits(steps):
            return self.graphs.run(steps), Sampling.build(steps, self.device)
        if self.prefill is not None and self.prefill.fits(steps):
            return self.prefill.run(steps), Sampling.build(steps, self.device)
        batch = ArBatch.build(steps, self.tpp, self.ppc, self.device)
        return self.forward(batch), batch.sampling

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        logits, s = self.logits(steps)
        outs: list = [None] * len(steps)
        if s.rows:
            penalize(logits, s)
            tokens = sample(logits, s).tolist()
            for row, tok in zip(s.rows, tokens):
                outs[row] = tok
        return outs
