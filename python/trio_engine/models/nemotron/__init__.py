"""Nemotron 3 Nano Omni. A hybrid decoder with one state page per Mamba layer."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from ...arena import weight_bytes
from ...batch import ArBatch
from ...kernels import select
from ...kernels.sample import penalize, sample
from ...stepper import Binding, Manifest, Stepper
from .. import loader
from .mamba import Mamba2


@dataclass(frozen=True)
class Config:
    max_position: int
    eos: int


def project(x, weights, name):
    """ModelOpt tensor-wise FP8. On CPU dequantize only the selected experts."""
    w = weights[name + ".weight"]
    if w.dtype != torch.float8_e4m3fn:
        return F.linear(x, w)
    scale = weights[name + ".weight_scale"]
    if not x.is_cuda or not hasattr(F, "scaled_mm"):
        return F.linear(x, w.float().mul_(scale))
    activation = weights[name + ".input_scale"]
    padded = F.pad(x, (0, 0, 0, -len(x) % 16)) if len(x) % 16 else x
    a = (padded / activation).clamp_(-448, 448).to(w.dtype)
    scheme = F.ScalingType.TensorWise
    return F.scaled_mm(a, w.T, activation, scheme, scale, scheme, output_dtype=torch.float32)[: len(x)]


def experts(x, w, c):
    """Correction bias selects experts. Only their uncorrected scores weight the outputs."""

    def mlp(rows, name):
        up = project(rows, w, name + ".up_proj")
        return project(up.relu_().square_(), w, name + ".down_proj")

    scores = F.linear(x, w["mixer.gate.weight"]).sigmoid()
    top = c["num_experts_per_tok"]
    selected = (scores + w["mixer.gate.e_score_correction_bias"]).topk(top, sorted=False).indices
    mix = scores.gather(1, selected)
    mix = mix / (mix.sum(1, keepdim=True) + 1e-20) * c["routed_scaling_factor"]
    out = mlp(x, "mixer.shared_experts")
    ids = selected.flatten()
    order = ids.argsort()
    positions = order // top
    weights = mix.flatten()[order, None]
    sizes = torch.bincount(ids, minlength=c["n_routed_experts"]).tolist()
    left = 0
    for i, size in enumerate(sizes):
        if size:
            rows = positions[left : left + size]
            result = mlp(x.index_select(0, rows), f"mixer.experts.{i}")
            out.index_add_(0, rows, result * weights[left : left + size])
            left += size
    return out


class Nemotron(Stepper):
    def __init__(self, path, max_num_batched_tokens=1024):
        self.path = path
        config = loader.config(path)
        c = self.c = config["llm_config"]
        self.cfg = Config(min(config["max_sequence_length"], c["max_position_embeddings"]), config["eos_token_id"])
        self.pattern = c["hybrid_override_pattern"]
        if (
            set(self.pattern) != set("*EM")
            or c["n_group"] != 1
            or c["n_shared_experts"] != 1
            or c["mlp_hidden_act"] != "relu2"
            or not c["norm_topk_prob"]
            or c["attention_bias"]
            or c["mlp_bias"]
        ):
            raise loader.Unavailable("expected the Nano Omni hybrid, ungrouped ReLU-squared decoder")
        self.hidden = c["hidden_size"]
        self.dim = c["head_dim"]
        self.kv_heads = c["num_key_value_heads"]
        self.tpp = 16
        # One page per mixer avoids forcing every arena chunk to fit the entire recurrent stack.
        inner = c["mamba_num_heads"] * c["mamba_head_dim"]
        tail = (inner + 2 * c["n_groups"] * c["ssm_state_size"]) * (c["conv_kernel"] - 1)
        self.state_size = inner * c["ssm_state_size"] + tail
        per_token = self.pattern.count("*") * 2 * self.kv_heads * self.dim * 4
        self.manifest = Manifest(
            name="lm",
            autoregressive=True,
            max_num_batched_tokens=max_num_batched_tokens,
            kv_page_bytes=per_token * self.tpp,
            tokens_per_page=self.tpp,
            state_bytes_per_token=per_token,
            state_pages=(4 * self.state_size, self.pattern.count("M")),
        )

    def bind(self, b: Binding):
        self.device = b.device
        # Keep the large matrices in checkpoint precision. Cast norms, biases and scales once.
        names = {n for n in loader.names(self.path) if n.startswith("language_model.")}
        weights = {}
        tensors = list(loader.tensors(self.path, names))
        specs = [
            (
                tuple(t.shape),
                t.dtype
                if t.dtype == torch.float8_e4m3fn
                or name in ("language_model.backbone.embeddings.weight", "language_model.lm_head.weight")
                else torch.float32,
            )
            for name, t in tensors
        ]
        run = b.arena.reserve(weight_bytes(specs))
        for (name, t), (shape, dtype) in zip(tensors, specs, strict=True):
            weights[name.removeprefix("language_model.")] = run.tensor(shape, dtype).copy_(t)
        self.embedding = weights["backbone.embeddings.weight"]
        self.head = weights["lm_head.weight"]
        self.norm = weights["backbone.norm_f.weight"]
        self.layers = [{} for _ in self.pattern]
        for name, w in weights.items():
            if name.startswith("backbone.layers."):
                layer, part = name.removeprefix("backbone.layers.").split(".", 1)
                self.layers[int(layer)][part] = w
        self.mixers = {i: Mamba2(self.c, self.layers[i]) for i, k in enumerate(self.pattern) if k == "M"}
        self.kv = b.arena.pages(
            b.kv_class, (self.pattern.count("*"), 2, self.tpp, self.kv_heads, self.dim), torch.float32
        )
        self.states = b.arena.pages(b.state_class, (self.state_size,), torch.float32)
        self.feeds = b.arena.pages(b.arena.named["encoder.emit"], (self.hidden,), torch.float32)
        self.write_kv = select("write_kv", b.device)
        self.attention = select("attention", b.device)

    def attend(self, x, w, j, batch):
        q, k, v = (project(x, w, f"mixer.{name}_proj").view(len(x), -1, self.dim) for name in "qkv")
        keys, values = self.kv[:, :, j].unbind(2)
        self.write_kv(keys, values, k, v, batch.slots)
        y = self.attention(
            q,
            keys,
            values,
            batch.cu_seqlens_q,
            batch.seq_lens,
            batch.block_tables,
            self.tpp,
            self.dim**-0.5,
            batch.max_seqlen_q,
        )
        return project(y.reshape(len(x), -1), w, "mixer.o_proj")

    @torch.inference_mode()
    def step(self, steps):
        batch = ArBatch.build(steps, self.tpp, self.kv.shape[1], self.device)
        x = self.embedding[batch.input_ids.clamp(min=0)].float()
        pages = [p for r in steps for p in r.embeds]
        if pages:
            idx = torch.tensor(pages, device=self.device)
            ppc = self.feeds.shape[1]
            x[batch.input_ids < 0] = self.feeds[idx // ppc, idx % ppc].to(self.device)
        lengths = [len(r.tokens) for r in steps]
        eps = self.c["layer_norm_epsilon"]
        attn = mamba = 0
        for i, kind in enumerate(self.pattern):
            w = self.layers[i]
            h = F.rms_norm(x, (self.hidden,), w["norm.weight"], eps)
            if kind == "*":
                x = x + self.attend(h, w, attn, batch)
                attn += 1
            elif kind == "M":
                parts = []
                projected = project(h, w, "mixer.in_proj")
                for row, r in zip(projected.split(lengths), steps, strict=True):
                    page = r.state[mamba]
                    state = self.states[page // self.states.shape[1], page % self.states.shape[1]]
                    if not r.start:
                        state.zero_()
                    parts.append(self.mixers[i](row, state))
                x = x + project(torch.cat(parts), w, "mixer.out_proj")
                mamba += 1
            else:
                x = x + experts(h, w, self.c)
        out = [None] * len(steps)
        s = batch.sampling
        if s.rows:
            hidden = F.rms_norm(x[batch.logits_idx], (self.hidden,), self.norm, eps)
            logits = F.linear(hidden.to(self.head.dtype), self.head).float()
            penalize(logits, s)
            for row, token in zip(s.rows, sample(logits, s).tolist(), strict=True):
                out[row] = token
        return out
