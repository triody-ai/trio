"""One live MOSS-VL stream. The next item can be a frame even halfway through a reply."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from ..arena import weight_bytes
from ..graph import Captured
from ..kernels import reference, select
from ..stepper import Manifest, Stepper
from .snac import adopt

CHECKPOINT = "OpenMOSS-Team/MOSS-VL-Realtime-SGLANG"
REVISION = "190e6c8991305e229054d9e61630330e418ed15e"


@dataclass
class Segment:
    ids: list[int]
    pixels: torch.Tensor | None = None
    grid: tuple[int, int] | None = None


def positions(length, start, image, height, width):
    """The marker shares its position with the separator after the spatial grid."""
    text = torch.arange(length) + start
    if image is None:
        return text.expand(3, 1, -1), None, start + length
    extent = max(height, width)
    cells = torch.arange(height * width)
    spatial = torch.stack((torch.zeros_like(cells), cells // width, cells % width))
    spatial = torch.cat((spatial, spatial.new_full((3, 1), extent)), dim=-1)
    text[image:] += extent
    return text.expand(3, 1, -1), spatial[:, None] + start + image, start + length + extent


def rotate(x, angles):
    cos, sin = angles
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


@dataclass
class Layout:
    cu: torch.Tensor
    lengths: torch.Tensor
    table: torch.Tensor
    longest: int
    left: int = 0
    right: int = 0
    pack: int = 1


def image_layout(visible, marker, cu, table):
    """Put up to four queries with the same image prefix into one GQA group.

    Align the marker with a group boundary by padding the two outer edges.
    A group never straddles the marker, so it reads the shared KV only once.
    """
    pack = min(4, len(visible))
    left, right = -marker % pack, (marker - len(visible)) % pack
    # Every group except the last one ends inside the unpadded sequence.
    lengths = visible.clamp_min(1)
    if right:
        lengths = torch.cat((lengths, lengths[-1:].expand(right)))
    lengths = lengths[pack - 1 - left :: pack].contiguous()
    return Layout(cu[: len(lengths) + 1], lengths, table[: len(lengths)], 1, left, right, pack)


class Decoder:
    """Text rows share one causal page. Every visual query sees its own prefix of the image page."""

    def __init__(self, device):
        self.attend = select("attention", device)
        self.rms = select("rms_norm", device)
        self.silu = select("silu_mul", device)

    def norm(self, module, x):
        return self.rms(x, module.weight, module.variance_epsilon)

    def mlp(self, module, x):
        return module.down_proj(self.silu(module.gate_proj(x), module.up_proj(x)))

    def attention(self, module, hidden, source, cache, writes, angles, key_angles, layout):
        dim = module.head_dim
        keys, values = cache
        q = self.norm(module.q_norm, module.q_proj(hidden).view(len(hidden), -1, dim))
        q = rotate(q, angles)
        if source is not None:
            k = self.norm(module.k_norm, module.k_proj(source).view(len(source), -1, dim))
            v = module.v_proj(source).view(len(source), -1, dim)
            keys.index_copy_(0, writes, rotate(k, key_angles))
            values.index_copy_(0, writes, v)
        pack, kv = layout.pack, keys.shape[1]
        if pack > 1:
            q = F.pad(q, (0, 0, 0, 0, layout.left, layout.right))
            q = q.view(-1, pack, kv, q.shape[1] // kv, dim).transpose(1, 2).reshape(-1, pack * q.shape[1], dim)
        y = self.attend(
            q,
            keys[None, None],
            values[None, None],
            layout.cu,
            layout.lengths,
            layout.table,
            len(keys),
            dim**-0.5,
            layout.longest,
        )
        if pack > 1:
            y = y.view(len(y), kv, pack, -1, dim).transpose(1, 2).reshape(-1, q.shape[1] // pack, dim)
            y = y[layout.left : layout.left + len(hidden)]
        return module.o_proj(y.flatten(1))


class MossVL(Stepper):
    """Reserve both caches once. Text advances every step, vision only on an image."""

    manifest = Manifest(name="moss_vl", stride=1, slots=1, max_batch_size=1, max_num_batched_tokens=1)

    def __init__(self, model, tokenizer, processor, *, text=2048, vision=8192, graphs=True):
        self.model, self.tokenizer, self.processor = model, tokenizer, processor
        if min(text, vision) < 1:
            raise ValueError("text and vision cache sizes must be positive")
        self.text, self.vision = text, vision
        self.graphs = graphs
        self.silence = tokenizer.convert_tokens_to_ids("<|silence|>")
        self.exclude = tokenizer.convert_tokens_to_ids("<|...|>")
        if not isinstance(self.silence, int) or self.silence < 0:
            raise ValueError("expected the MOSS-VL realtime tokenizer")
        self.image = model.config.image_token_id
        self.merge = model.config.vision_config.spatial_merge_size
        self.programs = {}
        # One slot, one synchronous producer. The tick carries no pixel copies through the scheduler.
        self.segment = None
        self.reset()

    @classmethod
    def load(cls, directory, **kwargs):
        """Load only from a trusted local snapshot. Its model and processor include Python code."""
        from transformers import AutoImageProcessor, AutoModelForCausalLM, AutoTokenizer

        opts = dict(trust_remote_code=True, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            directory, **opts, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).eval()
        return cls(
            model,
            AutoTokenizer.from_pretrained(directory, **opts),
            AutoImageProcessor.from_pretrained(directory, **opts),
            **kwargs,
        )

    def reset(self):
        self.used = self.seen = self.position = 0
        self.pending = None

    def bind(self, binding):
        self.device = binding.device
        self.decoder = Decoder(self.device)
        self.weights = adopt(self.model, binding.arena)
        config = self.model.config.text_config
        self.dtype = self.model.lm_head.weight.dtype
        # The checkpoint rebuilds inverse frequencies on the host at every
        # call. Compute them once, outside CUDA capture and in full precision.
        rotary = self.model.model.language_model.rotary_emb
        self.freq, self.scale = rotary.rope_init_fn(config, self.device)
        shapes = [
            (
                2,
                self.vision if i in config.cross_attention_layers else self.text,
                config.num_key_value_heads,
                config.head_dim,
            )
            for i in range(config.num_hidden_layers)
        ]
        self.state = binding.arena.reserve(weight_bytes([(s, self.dtype) for s in shapes]))
        self.kv = [self.state.tensor(s, self.dtype).zero_() for s in shapes]
        self.graphs = self.graphs and self.device.type == "cuda" and self.decoder.attend is not reference.attention

    def begin(self, system, question):
        messages = [dict(role="system", content=system), dict(role="user", content=question)]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return Segment(self.tokenizer.encode(text, add_special_tokens=False))

    def prepare(self, frame=None, timestamp=None, prompt=None):
        text = ""
        if prompt is not None:
            if not prompt:
                raise ValueError("empty prompt")
            text = f"<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<|silence|>"
        pixels = grid = None
        if frame is not None:
            if timestamp is None or not math.isfinite(timestamp) or timestamp < 0:
                raise ValueError("a frame needs a finite nonnegative timestamp")
            text += f"<|vision_start|><|time_start|>{timestamp:.1f} seconds<|time_end|><|image_pad|><|vision_end|>"
            batch = self.processor(images=[frame.convert("RGB")], return_tensors="pt")
            pixels = batch["pixel_values"]
            _, h, w = batch["image_grid_thw"][0].tolist()
            grid = (h, w)
        return Segment(self.tokenizer.encode(text, add_special_tokens=False) if text else [], pixels, grid)

    def run(self, key, forward, *inputs):
        if not self.graphs or key is None:
            return forward(*inputs)
        if key not in self.programs:
            self.programs[key] = Captured(forward, tuple(t.clone() for t in inputs))
        program = self.programs[key]
        for buf, value in zip(program.inputs, inputs, strict=True):
            buf.copy_(value)
        return program()

    def encode(self, pixels, grid):
        tower = self.model.model.visual
        if getattr(self, "grid", None) != grid:
            dims = torch.tensor([[1, *grid]])
            self.absolute = tower.fast_pos_embed_interpolate(dims)
            rotary = tower.rot_pos_emb(dims).repeat(1, 2)
            self.angles = rotary.cos(), rotary.sin()
            self.boundaries = torch.tensor([0, math.prod(grid)], dtype=torch.int32)
            self.grid = grid
            # Keep the one-token decoder across aspect ratios. The grid-specific graphs own static buffers.
            self.programs = {k: v for k, v in self.programs.items() if k == (1, 0)}

        def encode_frame(x):
            x = tower.patch_embed(x) + self.absolute
            features = []
            for i, block in enumerate(tower.blocks):
                x = block(x, cu_seqlens=self.boundaries, position_embeddings=self.angles)
                if i in tower.deepstack_visual_indexes:
                    features.append(x)
            merged = tower.merger(x, features)
            return torch.cat((merged, self.model.model.separator_token[None]))

        return self.run("vision", encode_frame, pixels.to(self.device, self.dtype))

    def rope(self, positions):
        rotary = self.model.model.language_model.rotary_emb
        phase = positions[..., None].float() * self.freq
        phase = rotary.apply_interleaved_mrope(phase, rotary.mrope_section).repeat(1, 1, 2).transpose(0, 1)
        return (phase.cos() * self.scale).to(self.dtype), (phase.sin() * self.scale).to(self.dtype)

    def forward(self, ids, positions, offsets, features=None, spatial=None):
        body = self.model.model.language_model
        hidden = body.embed_tokens(ids)
        angles = self.rope(positions)
        row = torch.arange(len(ids), device=ids.device)
        writes = row + offsets[0]
        cu = torch.arange(len(ids) + 1, device=ids.device, dtype=torch.int32)
        table = torch.zeros(len(ids), 1, device=ids.device, dtype=torch.int32)
        causal = Layout(cu[:: len(ids)].contiguous(), writes[-1:] + 1, table[:1], len(ids))
        visible = offsets[1].expand(len(ids))
        v_writes = key_angles = None
        if features is not None:
            v_writes = torch.arange(len(features), device=ids.device) + offsets[1]
            key_angles = self.rope(spatial)
            visible = visible + (row >= offsets[2]) * len(features)
        # The attention kernel needs a non-empty prefix. Suppress both gated
        # residuals on rows before the first visible image.
        visual = image_layout(visible, len(ids) - 2 if features is not None else 0, cu, table)
        decoder = self.decoder
        active = (visible > 0)[:, None]
        for layer, cache in zip(body.layers, self.kv, strict=True):
            x = decoder.norm(layer.input_layernorm, hidden)
            if hasattr(layer, "cross_attn"):
                y = decoder.attention(layer.cross_attn, x, features, cache, v_writes, angles, key_angles, visual)
                hidden = hidden + layer.cross_attn_attn_gate.tanh() * (y * active)
                z = decoder.mlp(layer.mlp, decoder.norm(layer.post_attention_layernorm, hidden))
                hidden = hidden + layer.cross_attn_mlp_gate.tanh() * (z * active)
            else:
                hidden = hidden + decoder.attention(layer.self_attn, x, x, cache, writes, angles, angles, causal)
                hidden = hidden + decoder.mlp(layer.mlp, decoder.norm(layer.post_attention_layernorm, hidden))
        return self.model.lm_head(decoder.norm(body.norm, hidden[-1:]))

    @torch.inference_mode()
    def advance(self, segment):
        # Commit the pending sample and its following event together. The pending
        # token and the timestamp cannot see the new image before its marker.
        ids = ([] if self.pending is None else [self.pending]) + segment.ids
        if not ids or ids.count(self.image) != int(segment.grid is not None):
            raise ValueError("invalid realtime segment")
        marker = ids.index(self.image) if segment.grid else None
        if marker is not None and marker != len(ids) - 2:
            raise ValueError("expected image marker followed by vision end")
        h, w = segment.grid or (0, 0)
        pos, spatial, next_pos = positions(len(ids), self.position, marker, h // self.merge, w // self.merge)
        seen = self.seen + (0 if spatial is None else spatial.size(-1))
        if self.used + len(ids) > self.text or seen > self.vision:
            raise OverflowError("MOSS-VL cache full, start another stream")
        args = (
            torch.tensor(ids, device=self.device),
            pos.contiguous().to(self.device),
            torch.tensor([self.used, self.seen, marker or 0], device=self.device),
        )
        if spatial is not None:
            args += (self.encode(segment.pixels, segment.grid), spatial.to(self.device))
        # Only a single frame grid and short marker lengths are worth capturing.
        key = (len(ids), seen - self.seen) if len(ids) <= 16 and (not segment.ids or marker is not None) else None
        logits = self.run(key, self.forward, *args)
        self.used += len(ids)
        self.seen, self.position = seen, next_pos
        if self.exclude is not None and self.exclude >= 0:
            logits[:, self.exclude] = -torch.inf
        self.pending = int(logits.argmax())
        return self.pending

    def step(self, steps):
        if len(steps) != 1 or self.segment is None:
            raise RuntimeError("expected a single prepared MOSS-VL event")
        return [[(("tokens", [self.advance(self.segment)]), 1)]]
