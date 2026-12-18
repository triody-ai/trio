"""Nemotron 3 Nano Omni. A hybrid decoder with one state page per Mamba layer."""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass
from importlib.util import find_spec

import numpy as np
import torch
from torch.nn import functional as F

from ...arena import weight_bytes
from ...batch import ArBatch, Sampling
from ...graph import DecodeGraphs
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


def pack(run, tensors, specs, count):
    """Load each expert straight into its bank. The eager path sees ordinary 2-D views."""
    weights, banks = {}, {}
    for (name, t), (shape, dtype) in zip(tensors, specs, strict=True):
        name = name.removeprefix("language_model.")
        prefix, marker, suffix = name.partition(".mixer.experts.")
        if marker and suffix.endswith(".weight") and dtype == torch.float8_e4m3fn:
            index, projection = suffix.split(".", 1)
            key = (int(prefix.split(".")[-1]), projection)
            if key not in banks:
                banks[key] = run.tensor((count, *shape), dtype)
            target = banks[key][int(index)]
            if target.shape != shape:
                raise ValueError("Inconsistent expert weight shape")
        else:
            target = run.tensor(shape, dtype)
        weights[name] = target.copy_(t)
    return weights, banks


def projection(bank, w, name):
    prefixes = [f"mixer.experts.{j}.{name}" for j in range(len(bank))]
    activation = torch.stack([w[p + ".input_scale"] for p in prefixes]).view(len(bank))
    scale = torch.stack([w[p + ".weight_scale"] for p in prefixes]).view(len(bank))
    return bank, activation, activation * scale


def state_offsets(states, steps, width):
    """Translate page IDs once per batch. Arena chunks can have unused trailing bytes."""
    pages = np.array([r.state for r in steps], dtype=np.int64).T
    chunks, slots = divmod(pages, states.shape[1])
    offsets = np.full((len(pages), width), -1, dtype=np.int64)
    offsets[:, : len(steps)] = chunks * states.stride(0) + slots * states.stride(1)
    return torch.from_numpy(offsets)


def mixer_groups(states, steps):
    """Plan the same permutation once for every mixer in a mixed prefill/decode step."""
    groups = defaultdict(list)
    start = 0
    for r in steps:
        length = len(r.tokens)
        groups[bool(r.start), length].append((start, r))
        start += length
    for (continuation, length), rows in groups.items():
        indices = None
        if len(rows) != len(steps):
            indices = torch.tensor([i for left, _ in rows for i in range(left, left + length)], device=states.device)
        requests = [r for _, r in rows]
        # A resumed row reads from a frozen checkpoint. The in-place
        # decode kernel writes its input, so use a scan for that first step.
        sources = [getattr(r, "restore", ()) for r in requests]
        if continuation and length == 1 and not any(sources):
            offsets = state_offsets(states, requests, len(rows)).to(states.device)
            yield indices, offsets, None, None
        else:
            ids = torch.tensor([r.state for r in requests], device=states.device, dtype=torch.long).T
            read = ids
            if any(sources):
                read = torch.tensor(
                    [saved or r.state for saved, r in zip(sources, requests, strict=True)],
                    device=states.device,
                    dtype=torch.long,
                ).T
            destination = (ids // states.shape[1], ids % states.shape[1])
            source = destination if read is ids else (read // states.shape[1], read % states.shape[1])
            yield indices, None, destination, source if continuation else None


def mixed_scan(mixer, projected, states, groups, layer):
    """Restore token order before the output projection. Every page has one writer."""
    out = None
    for indices, offsets, pages, source in groups:
        rows = projected if indices is None else projected.index_select(0, indices)
        if offsets is not None:
            y = mixer.decode(rows, states, offsets[layer])
        else:
            chunks, slots = pages[0][layer], pages[1][layer]
            prior = states[source[0][layer], source[1][layer]] if source is not None else None
            y, updated = mixer.prefill(rows, len(chunks), prior)
            states[chunks, slots] = updated
        if indices is None:
            return y
        if out is None:
            out = y.new_empty((len(projected), y.shape[-1]))
        out.index_copy_(0, indices, y)
    return out


def experts(x, w, c, banks=None):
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
    if banks is not None:
        from ...kernels.nemotron_moe import routed

        return out.add_(routed(x, selected, mix, *banks))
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
    def __init__(self, path, max_num_batched_tokens=1024, *, fast=True):
        self.fast = fast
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
            restores_prefix=True,
        )

    def bind(self, b: Binding):
        self.device = b.device
        # Keep the large matrices in checkpoint precision. Cast norms, biases and scales once.
        names = {n for n in loader.names(self.path) if n.startswith("language_model.")}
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
        weights, banks = pack(run, tensors, specs, self.c["n_routed_experts"])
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

        self.banks = {}
        self.graphs = None
        if (
            self.fast
            and not os.getenv("TRIO_REFERENCE_KERNELS")
            and b.device.type == "cuda"
            and torch.cuda.get_device_capability(b.device) in ((9, 0), (12, 0))
            and hasattr(F, "scaled_mm")
            and find_spec("triton") is not None
        ):
            self.accelerate(b, banks)

    def accelerate(self, b, banks):
        c = self.c
        if (self.hidden, c.get("moe_intermediate_size"), c["n_routed_experts"]) != (2688, 1856, 128):
            return
        packed = {}
        for i, kind in enumerate(self.pattern):
            if kind != "E":
                continue
            up = banks.get((i, "up_proj.weight"))
            down = banks.get((i, "down_proj.weight"))
            if up is None or down is None or up.shape != (128, 1856, 2688) or down.shape != (128, 2688, 1856):
                return
            packed[i] = projection(up, self.layers[i], "up_proj"), projection(down, self.layers[i], "down_proj")
        self.banks = packed
        if any(not m.supports_decode() for m in self.mixers.values()):
            return
        width = min(64, self.manifest.max_batch_size)
        self.offsets = torch.full((len(self.mixers), width), -1, dtype=torch.int64, device=b.device)
        scratch = b.arena.core.alloc(b.kv_class, 1)[0]
        self.graphs = DecodeGraphs(self.forward, b.device, width, 512, self.tpp, self.kv.shape[1], scratch)
        self.graphs.capture()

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

    def forward(self, batch, steps=None):
        x = self.embedding[batch.input_ids.clamp(min=0)].float()
        pages = [p for r in steps or () for p in r.embeds]
        if pages:
            idx = torch.tensor(pages, device=self.device)
            ppc = self.feeds.shape[1]
            x[batch.input_ids < 0] = self.feeds[idx // ppc, idx % ppc].to(self.device)
        lengths = [len(r.tokens) for r in steps or ()]
        groups = list(mixer_groups(self.states, steps)) if steps and self.graphs is not None else None
        eps = self.c["layer_norm_epsilon"]
        attn = mamba = 0
        for i, kind in enumerate(self.pattern):
            w = self.layers[i]
            h = F.rms_norm(x, (self.hidden,), w["norm.weight"], eps)
            if kind == "*":
                x = x + self.attend(h, w, attn, batch)
                attn += 1
            elif kind == "M":
                projected = project(h, w, "mixer.in_proj")
                mixer = self.mixers[i]
                if steps is None:
                    y = mixer.decode(projected, self.states, self.offsets[mamba])
                elif groups is not None:
                    y = mixed_scan(mixer, projected, self.states, groups, mamba)
                else:
                    parts = []
                    for row, r in zip(projected.split(lengths), steps, strict=True):
                        page = r.state[mamba]
                        state = self.states[page // self.states.shape[1], page % self.states.shape[1]]
                        if r.restore:
                            previous = r.restore[mamba]
                            frozen = self.states[previous // self.states.shape[1], previous % self.states.shape[1]]
                            y, updated = mixer.prefill(row, 1, frozen.unsqueeze(0))
                            state.copy_(updated[0])
                            parts.append(y)
                        else:
                            if not r.start:
                                state.zero_()
                            parts.append(mixer(row, state))
                    y = torch.cat(parts)
                x = x + project(y, w, "mixer.out_proj")
                mamba += 1
            else:
                x = x + experts(h, w, self.c, self.banks.get(i))
        if batch.sampling.rows:
            hidden = F.rms_norm(x[batch.logits_idx], (self.hidden,), self.norm, eps)
            return F.linear(hidden.to(self.head.dtype), self.head).float()

    @torch.inference_mode()
    def step(self, steps):
        if (
            self.graphs is not None
            and self.graphs.fits(steps)
            and all(r.start and r.sample and not r.embeds and not r.restore for r in steps)
        ):
            self.offsets.copy_(state_offsets(self.states, steps, self.offsets.shape[1]), non_blocking=True)
            logits = self.graphs.run(steps)
            s = Sampling.build(steps, self.device)
        else:
            batch = ArBatch.build(steps, self.tpp, self.kv.shape[1], self.device)
            logits = self.forward(batch, steps)
            s = batch.sampling
        out = [None] * len(steps)
        if s.rows:
            penalize(logits, s)
            for row, token in zip(s.rows, sample(logits, s).tolist(), strict=True):
                out[row] = token
        return out
