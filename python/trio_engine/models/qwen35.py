"""Qwen3.5 / Qwen3.8 text decoders: hybrid Gated DeltaNet and gated attention.

Three of every four layers are linear attention with a per-session
recurrent state; the fourth is full attention over paged KV with an
output gate and partial RoPE.  The recurrent states and the convolution
tails of every linear layer live in one state page per session.

The vision encoder is optional. The MTP head is not loaded.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate

import torch
import torch.nn.functional as F

from ..arena import weight_bytes
from ..batch import ArBatch, Sampling
from ..graph import DecodeGraphs
from ..kernels import select
from ..kernels.sample import penalize, sample
from ..stepper import Binding, Manifest, Stepper
from . import loader
from .qwen_omni import VisionEncoder, image_positions


@dataclass(frozen=True)
class Qwen35Config:
    hidden: int
    layers: int
    layer_types: tuple[str, ...]
    heads: int
    kv_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    intermediate: int
    vocab: int
    eps: float
    tie_embeddings: bool
    max_position: int
    eos: tuple[int, ...]
    v_heads: int
    k_heads: int
    k_dim: int
    v_dim: int
    conv_kernel: int

    @classmethod
    def from_hf(cls, c: dict) -> Qwen35Config:
        eos = c.get("eos_token_id")
        t = c.get("text_config", c)
        if t.get("model_type") not in ("qwen3_5_text", "qwen3_5"):
            raise ValueError(f"not a qwen3.5 model: {t.get('model_type')}")
        heads = t["num_attention_heads"]
        head_dim = t.get("head_dim") or t["hidden_size"] // heads
        rope = t.get("rope_parameters") or {}
        partial = rope.get("partial_rotary_factor", t.get("partial_rotary_factor", 1.0))
        layers = t["num_hidden_layers"]
        types = t.get("layer_types") or tuple(
            "linear_attention" if (i + 1) % t.get("full_attention_interval", 4) else "full_attention"
            for i in range(layers)
        )
        eos = t.get("eos_token_id", eos)
        return cls(
            hidden=t["hidden_size"],
            layers=layers,
            layer_types=tuple(types),
            heads=heads,
            kv_heads=t["num_key_value_heads"],
            head_dim=head_dim,
            rotary_dim=int(head_dim * partial),
            rope_theta=rope.get("rope_theta", t.get("rope_theta", 10000.0)),
            intermediate=t["intermediate_size"],
            vocab=t["vocab_size"],
            eps=t.get("rms_norm_eps", 1e-6),
            tie_embeddings=t.get("tie_word_embeddings", False),
            max_position=t.get("max_position_embeddings", 32768),
            eos=() if eos is None else (eos,) if isinstance(eos, int) else tuple(eos),
            v_heads=t["linear_num_value_heads"],
            k_heads=t["linear_num_key_heads"],
            k_dim=t["linear_key_head_dim"],
            v_dim=t["linear_value_head_dim"],
            conv_kernel=t["linear_conv_kernel_dim"],
        )

    @property
    def full_layers(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == "full_attention"]

    @property
    def linear_layers(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == "linear_attention"]

    @property
    def conv_dim(self) -> int:
        return 2 * self.k_heads * self.k_dim + self.v_heads * self.v_dim


def rms_norm_centered(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * (1.0 + weight.float())).to(x.dtype)


def rms_norm_gated(x: torch.Tensor, weight: torch.Tensor, gate: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    xf = weight.float() * xf
    return (xf * F.silu(gate.float())).to(x.dtype)


class Vision(VisionEncoder):
    """Qwen3.5 and 3.8 share a vision tower. Its merged patches go straight into the language model."""

    def __init__(self, path, dtype: torch.dtype | None = None):
        config = loader.config(path)
        if config.get("model_type") != "qwen3_5" or not config.get("vision_config"):
            raise ValueError("qwen-vl requires a Qwen3.5 or Qwen3.8 checkpoint with a vision tower")
        super().__init__(path, config["vision_config"], config["image_token_id"], dtype, 8)

    def bind(self, b: Binding) -> None:
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

        super().bind(b)
        config = Qwen3_5VisionConfig.from_dict(self.vision)
        self.eyes = self._tower(Qwen3_5VisionModel, config, "model.visual.", b)


class Qwen35(Stepper):
    def __init__(
        self,
        model: str,
        name: str = "lm",
        dtype: torch.dtype | None = None,
        tokens_per_page: int = 16,
        max_num_batched_tokens: int = 8192,
        max_batch_size: int = 256,
    ):
        self.path = loader.resolve(model)
        self.cfg = Qwen35Config.from_hf(loader.config(self.path))
        self.dtype = dtype
        self.tpp = tokens_per_page
        #: When a list, the residual stream after the embedding and every layer is appended to it.
        self.trace: list | None = None
        c = self.cfg
        item = 4 if dtype == torch.float32 else 2
        self.kv_token_bytes = len(c.full_layers) * 2 * c.kv_heads * c.head_dim * item
        n_lin = len(c.linear_layers)
        self.recurrent_bytes = c.v_heads * c.k_dim * c.v_dim * 4
        self.conv_bytes = c.conv_dim * (c.conv_kernel - 1) * 4
        state_bytes = n_lin * (self.recurrent_bytes + self.conv_bytes)
        self.manifest = Manifest(
            name=name,
            autoregressive=True,
            max_num_batched_tokens=max_num_batched_tokens,
            max_batch_size=max_batch_size,
            kv_page_bytes=self.kv_token_bytes * tokens_per_page,
            tokens_per_page=tokens_per_page,
            state_bytes_per_token=self.kv_token_bytes,
            state_pages=(state_bytes, 1),
        )

    def _shapes(self) -> list[tuple[str, tuple[int, ...]]]:
        c = self.cfg
        shapes = [("embed", (c.vocab, c.hidden)), ("norm", (c.hidden,))]
        if not c.tie_embeddings:
            shapes.append(("lm_head", (c.vocab, c.hidden)))
        for i in range(c.layers):
            shapes += [
                (f"{i}.ln1", (c.hidden,)),
                (f"{i}.ln2", (c.hidden,)),
                (f"{i}.gate_up", (2 * c.intermediate, c.hidden)),
                (f"{i}.down", (c.hidden, c.intermediate)),
            ]
            if c.layer_types[i] == "full_attention":
                shapes += [
                    (f"{i}.q", (c.heads * c.head_dim * 2, c.hidden)),
                    (f"{i}.kv", (2 * c.kv_heads * c.head_dim, c.hidden)),
                    (f"{i}.o", (c.hidden, c.heads * c.head_dim)),
                    (f"{i}.q_norm", (c.head_dim,)),
                    (f"{i}.k_norm", (c.head_dim,)),
                ]
            else:
                shapes += [
                    (f"{i}.qkv", (c.conv_dim, c.hidden)),
                    (f"{i}.z", (c.v_heads * c.v_dim, c.hidden)),
                    (f"{i}.ba", (2 * c.v_heads, c.hidden)),
                    (f"{i}.conv", (c.conv_dim, c.conv_kernel)),
                    (f"{i}.A_log", (c.v_heads,)),
                    (f"{i}.dt_bias", (c.v_heads,)),
                    (f"{i}.gnorm", (c.v_dim,)),
                    (f"{i}.out", (c.hidden, c.v_heads * c.v_dim)),
                ]
        return shapes

    def _targets(self) -> dict[str, torch.Tensor]:
        c, w = self.cfg, self.w
        kvd = c.kv_heads * c.head_dim
        t = {"embed_tokens.weight": w["embed"], "norm.weight": w["norm"]}
        if not c.tie_embeddings:
            t["lm_head.weight"] = w["lm_head"]
        for i in range(c.layers):
            p = f"layers.{i}."
            t[p + "input_layernorm.weight"] = w[f"{i}.ln1"]
            t[p + "post_attention_layernorm.weight"] = w[f"{i}.ln2"]
            t[p + "mlp.gate_proj.weight"] = w[f"{i}.gate_up"][: c.intermediate]
            t[p + "mlp.up_proj.weight"] = w[f"{i}.gate_up"][c.intermediate :]
            t[p + "mlp.down_proj.weight"] = w[f"{i}.down"]
            if c.layer_types[i] == "full_attention":
                t[p + "self_attn.q_proj.weight"] = w[f"{i}.q"]
                t[p + "self_attn.k_proj.weight"] = w[f"{i}.kv"][:kvd]
                t[p + "self_attn.v_proj.weight"] = w[f"{i}.kv"][kvd:]
                t[p + "self_attn.o_proj.weight"] = w[f"{i}.o"]
                t[p + "self_attn.q_norm.weight"] = w[f"{i}.q_norm"]
                t[p + "self_attn.k_norm.weight"] = w[f"{i}.k_norm"]
            else:
                t[p + "linear_attn.in_proj_qkv.weight"] = w[f"{i}.qkv"]
                t[p + "linear_attn.in_proj_z.weight"] = w[f"{i}.z"]
                t[p + "linear_attn.in_proj_b.weight"] = w[f"{i}.ba"][: c.v_heads]
                t[p + "linear_attn.in_proj_a.weight"] = w[f"{i}.ba"][c.v_heads :]
                t[p + "linear_attn.conv1d.weight"] = w[f"{i}.conv"]
                t[p + "linear_attn.A_log"] = w[f"{i}.A_log"]
                t[p + "linear_attn.dt_bias"] = w[f"{i}.dt_bias"]
                t[p + "linear_attn.norm.weight"] = w[f"{i}.gnorm"]
                t[p + "linear_attn.out_proj.weight"] = w[f"{i}.out"]
        return t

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
        for name, tensor in loader.tensors(self.path):
            for prefix in ("model.language_model.", "model."):
                if name.startswith(prefix):
                    name = name[len(prefix) :]
                    break
            if name in targets:
                tensor = tensor.squeeze(1) if name.endswith("conv1d.weight") else tensor
                targets[name].copy_(tensor.to(self.dtype))
                seen.add(name)
        missing = set(targets) - seen
        if missing:
            raise ValueError(f"checkpoint lacks {sorted(missing)[:5]}")
        if c.tie_embeddings:
            self.w["lm_head"] = self.w["embed"]
        for i in c.linear_layers:
            self.w[f"{i}.A"] = -self.w[f"{i}.A_log"].float().exp()

        kv = b.arena.pages(b.kv_class, (len(c.full_layers), 2, self.tpp, c.kv_heads, c.head_dim), self.dtype)
        self.ppc = kv.shape[1]
        self.k_cache = {layer: kv[:, :, j, 0] for j, layer in enumerate(c.full_layers)}
        self.v_cache = {layer: kv[:, :, j, 1] for j, layer in enumerate(c.full_layers)}
        self.states = b.arena.pages(b.state_class, (b.state_page_bytes,), torch.uint8)
        self.state_ppc = self.states.shape[1]

        inv = 1.0 / c.rope_theta ** (torch.arange(0, c.rotary_dim, 2, dtype=torch.float32) / c.rotary_dim)
        t = torch.arange(c.max_position, dtype=torch.float32)[:, None] * inv[None, :]
        self.cos = t.cos().to(b.device)
        self.sin = t.sin().to(b.device)
        self.scale = c.head_dim**-0.5
        if "encoder.emit" in b.arena.named:
            self.feeds = b.arena.pages(b.arena.named["encoder.emit"], (c.hidden,), self.dtype)
            config = loader.config(self.path)
            self.vision_start = config["vision_start_token_id"]
            sections = config["text_config"]["rope_parameters"]["mrope_section"]
            # Interleaved M-RoPE: each spatial axis owns every third frequency up to its section length.
            axis = torch.zeros(c.rotary_dim // 2, dtype=torch.long)
            for dim in (1, 2):
                axis[dim : 3 * sections[dim] : 3] = dim
            self.axis = axis.to(b.device)
            self.freq = torch.arange(len(axis), device=b.device)

        self.rope = select("rope", b.device)
        self.write_kv = select("write_kv", b.device)
        self.attention = select("attention", b.device)
        self.silu_mul = select("silu_mul", b.device)
        self.causal_conv = select("causal_conv", b.device)
        self.gdn_chunk = select("gdn_chunk", b.device)
        self.gdn_recurrent = select("gdn_recurrent", b.device)
        self.graphs = None
        if b.device.type == "cuda" and hasattr(self, "feeds") and self.attention.__module__.endswith(".paged"):
            # The interactive case is one decoder row. The graph sees one fixed state address;
            # only two device copies move a session into and out of it, independent of layer count.
            self.scratch_state = b.arena.core.alloc(b.state_class, 1)[0]
            self._raw(self.scratch_state).zero_()
            scratch = b.arena.core.alloc(b.kv_class, 1)[0]
            self.graphs = DecodeGraphs(
                self.forward,
                b.device,
                1,
                min(512, -(-c.max_position // self.tpp)),
                self.tpp,
                self.ppc,
                scratch,
                rope_axes=1,
            )
            self.graphs.capture()

    def _raw(self, page: int) -> torch.Tensor:
        return self.states[page // self.state_ppc, page % self.state_ppc]

    def _state(self, page: int, j: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(recurrent [Hv, Dk, Dv] fp32, conv [C, K-1] fp32) of linear layer index j on a page."""
        c = self.cfg
        raw = self._raw(page)
        off = j * (self.recurrent_bytes + self.conv_bytes)
        rec = raw[off : off + self.recurrent_bytes].view(torch.float32).view(c.v_heads, c.k_dim, c.v_dim)
        conv = (
            raw[off + self.recurrent_bytes : off + self.recurrent_bytes + self.conv_bytes]
            .view(torch.float32)
            .view(c.conv_dim, c.conv_kernel - 1)
        )
        return rec, conv

    def _linear(self, i: int, j: int, h: torch.Tensor, steps: list, cu: list[int]) -> torch.Tensor:
        """Gated DeltaNet layer i (the j-th linear layer) over the packed rows."""
        c, w = self.cfg, self.w
        T = h.shape[0]
        qkv_all = F.linear(h, w[f"{i}.qkv"])
        z_all = F.linear(h, w[f"{i}.z"]).view(T, c.v_heads, c.v_dim)
        ba = F.linear(h, w[f"{i}.ba"]).float()
        beta_all = ba[:, : c.v_heads].sigmoid()
        g_all = w[f"{i}.A"] * F.softplus(ba[:, c.v_heads :] + w[f"{i}.dt_bias"].float())
        kd = c.k_heads * c.k_dim
        rep = c.v_heads // c.k_heads
        out = torch.empty(T, c.v_heads, c.v_dim, dtype=h.dtype, device=h.device)
        decode = [r for r in range(len(steps)) if cu[r + 1] - cu[r] == 1 and steps[r].start > 0]
        for r in range(len(steps)):
            if r in decode:
                continue
            s, e = cu[r], cu[r + 1]
            if steps[r].start == 0:
                rec, conv = self._state(steps[r].state[0], j)
                rec.zero_()
                conv.zero_()
            rec, conv = self._state(steps[r].state[0], j)
            x, new_conv = self.causal_conv(qkv_all[s:e], conv, w[f"{i}.conv"])
            conv.copy_(new_conv)
            q, k, v = x.split([kd, kd, c.v_heads * c.v_dim], dim=-1)
            q = q.view(-1, c.k_heads, c.k_dim).repeat_interleave(rep, dim=1)
            k = k.view(-1, c.k_heads, c.k_dim).repeat_interleave(rep, dim=1)
            o, new_rec = self.gdn_chunk(q, k, v.view(-1, c.v_heads, c.v_dim), g_all[s:e], beta_all[s:e], rec)
            rec.copy_(new_rec)
            out[s:e] = o.to(out.dtype)
        if not steps or decode:
            idx = slice(None) if not steps else torch.tensor([cu[r] for r in decode], device=h.device)
            state_pages = [steps[r].state[0] for r in decode] if steps else [self.scratch_state]
            recs, convs = zip(*(self._state(page, j) for page in state_pages))
            conv_state = torch.stack(convs)  # [B, C, K-1]
            x = qkv_all[idx]  # [B, C]
            full = torch.cat([conv_state.to(x.dtype), x[:, :, None]], dim=2)  # [B, C, K]
            act = F.silu((full * w[f"{i}.conv"].to(x.dtype)[None]).sum(-1))
            for conv, f in zip(convs, full):
                conv.copy_(f[:, 1:])
            q, k, v = act.split([kd, kd, c.v_heads * c.v_dim], dim=-1)
            q = q.view(-1, c.k_heads, c.k_dim).repeat_interleave(rep, dim=1)
            k = k.view(-1, c.k_heads, c.k_dim).repeat_interleave(rep, dim=1)
            o, new_rec = self.gdn_recurrent(
                q, k, v.view(-1, c.v_heads, c.v_dim), g_all[idx], beta_all[idx], torch.stack(recs)
            )
            for rec, s_new in zip(recs, new_rec):
                rec.copy_(s_new)
            out[idx] = o.to(out.dtype)
        y = rms_norm_gated(out.reshape(-1, c.v_dim), w[f"{i}.gnorm"], z_all.reshape(-1, c.v_dim), c.eps)
        return F.linear(y.view(T, -1), w[f"{i}.out"])

    def _full(self, i: int, h: torch.Tensor, batch: ArBatch, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        c, w = self.cfg, self.w
        T = h.shape[0]
        qg = F.linear(h, w[f"{i}.q"]).view(T, c.heads, 2 * c.head_dim)
        q, gate = qg.chunk(2, dim=-1)
        k, v = F.linear(h, w[f"{i}.kv"]).view(T, 2, c.kv_heads, c.head_dim).unbind(1)
        q = rms_norm_centered(q, w[f"{i}.q_norm"], c.eps)
        k = rms_norm_centered(k, w[f"{i}.k_norm"], c.eps)
        rd = c.rotary_dim
        q_rot, k_rot = self.rope(q[..., :rd], k[..., :rd], cos, sin)
        q = torch.cat([q_rot, q[..., rd:]], dim=-1)
        k = torch.cat([k_rot, k[..., rd:]], dim=-1)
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
        )
        o = o.reshape(T, -1) * torch.sigmoid(gate.reshape(T, -1))
        return F.linear(o, w[f"{i}.o"])

    def forward(self, batch: ArBatch, steps: list | tuple = ()) -> torch.Tensor:
        c, w = self.cfg, self.w
        x = w["embed"][batch.input_ids.clamp(min=0)]
        pages = [p for r in steps for p in r.embeds]
        if pages:
            idx = torch.tensor(pages, device=self.device)
            ppc = self.feeds.shape[1]
            x[batch.input_ids < 0] = self.feeds[idx // ppc, idx % ppc]
        if self.trace is not None:
            self.trace.append(x.clone())
        rope = image_positions(steps, self.vision_start) if any(r.cond for r in steps) else None
        if rope is None:
            pos = batch.positions if batch.rope is None else batch.rope[0]
            cos, sin = self.cos[pos], self.sin[pos]
        else:
            pos = torch.from_numpy(rope).to(self.device)[self.axis].t()
            cos, sin = self.cos[pos, self.freq], self.sin[pos, self.freq]
        # The host already has the packed lengths. Reading them back at every linear layer serializes CUDA.
        cu = list(accumulate((len(r.tokens) for r in steps), initial=0))
        j = 0
        for i in range(c.layers):
            h = rms_norm_centered(x, w[f"{i}.ln1"], c.eps)
            if c.layer_types[i] == "full_attention":
                x = x + self._full(i, h, batch, cos, sin)
            else:
                x = x + self._linear(i, j, h, steps, cu)
                j += 1
            h = rms_norm_centered(x, w[f"{i}.ln2"], c.eps)
            gate, up = F.linear(h, w[f"{i}.gate_up"]).chunk(2, dim=-1)
            x = x + F.linear(self.silu_mul(gate, up), w[f"{i}.down"])
            if self.trace is not None:
                self.trace.append(x.clone())
        h = rms_norm_centered(x[batch.logits_idx], w["norm"], c.eps)
        return F.linear(h, w["lm_head"]).float()

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        if self.graphs is not None and self.graphs.fits(steps) and steps[0].generated and self.trace is None:
            state = self._raw(steps[0].state[0])
            scratch = self._raw(self.scratch_state)
            scratch.copy_(state)
            rope = image_positions(steps, self.vision_start)
            logits = self.graphs.run(steps, None if rope is None else rope[:1])
            state.copy_(scratch)
            s = Sampling.build(steps, self.device)
        else:
            batch = ArBatch.build(steps, self.tpp, self.ppc, self.device)
            logits = self.forward(batch, steps)
            s = batch.sampling
        outs: list = [None] * len(steps)
        if s.rows:
            penalize(logits, s)
            tokens = sample(logits, s).tolist()
            for row, tok in zip(s.rows, tokens):
                outs[row] = tok
        return outs
