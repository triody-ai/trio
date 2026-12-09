"""The text encoder: Qwen3-VL's vision tower, a picture in and a page a token out, and its text decoder cut after
layer 50, the prompt in and the hidden state there out."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch

from ...batch import ArBatch
from ...stepper import Binding, Manifest, Stepper
from .. import loader
from ..llama import Llama
from ..snac import adopt
from .constants import ENCODER_LAYER, _config
from .payload import unpack


class Vision(Stepper):
    """Qwen3-VL's vision tower: a picture in, its size a multiple of 32 (the processor's merged patch, which a
    canvas always is), and a page a token out: the token's embedding and its DeepStack features, [1 + 3, 5120].
    A window over the session's pictures, a whole one a step; an element is a picture, its length its tokens."""

    def __init__(self, model: str, dtype: torch.dtype = torch.bfloat16, max_batch_size: int = 4, name: str = "vision"):
        self.path = loader.resolve(model)
        self.vision = _config(self.path, "text_encoder/config.json")["vision_config"]
        pp = _config(self.path, "processor/preprocessor_config.json")
        self.patch, self.merge, self.temporal = pp["patch_size"], pp["merge_size"], pp["temporal_patch_size"]
        self.mean, self.std = (torch.tensor(pp[k]).view(3, 1, 1) for k in ("image_mean", "image_std"))
        self.dtype = dtype
        self.layers = 1 + len(self.vision["deepstack_visual_indexes"])
        self.width = self.vision["out_hidden_size"]
        self.manifest = Manifest(
            name=name,
            stride=1 << 20,
            max_num_batched_tokens=1 << 20,
            max_batch_size=max_batch_size,
            emit=self.layers * self.width * dtype.itemsize,
        )

    def grid(self, height: int, width: int) -> tuple[int, int]:
        """A picture's tokens, as rows and columns of merged patches."""
        f = self.patch * self.merge
        if height % f or width % f:
            raise ValueError(f"a {height}x{width} picture is not whole {f}-pixel merged patches")
        return height // f, width // f

    def bind(self, b: Binding) -> None:
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

        self.device = b.device
        model = Qwen3VLVisionModel._from_config(Qwen3VLVisionConfig(**self.vision), attn_implementation="sdpa").eval()
        rotary = {n: t.clone() for n, t in model.named_buffers() if n.endswith("inv_freq")}  # float32, as transformers
        model.to(self.dtype)
        for n, t in rotary.items():
            owner, _, name = n.rpartition(".")
            model.get_submodule(owner)._buffers[name] = t
        model.requires_grad_(False)
        prefix, path = "model.visual.", self.path / "text_encoder"
        wanted = {n for n in loader.names(path) if n.startswith(prefix)}
        missing, _ = model.load_state_dict({n[len(prefix) :]: t for n, t in loader.tensors(path, wanted)}, strict=False)
        if missing:
            raise ValueError(f"checkpoint lacks {missing[:5]}")
        self.run = adopt(model, b.arena)
        self.tower = model
        self.emit_class = b.emit_class
        self.view = b.arena.pages(b.emit_class, (self.layers, self.width), self.dtype)
        self.mean, self.std = self.mean.to(b.device), self.std.to(b.device)

    def patches(self, frames: torch.Tensor) -> torch.Tensor:
        """A picture's patches [patches, 3 * temporal * patch * patch] in merged-block order, normalized, as Qwen3-VL's
        processors make them of frames they need not resize: a picture [h, w, 3] or [1, h, w, 3] repeated in time,
        or a video's merged pair of frames [2, h, w, 3]."""
        frames = frames[None] if frames.dim() == 3 else frames
        p, m, t = self.patch, self.merge, self.temporal
        frames = frames.expand(t, -1, -1, -1) if frames.shape[0] == 1 else frames
        _, h, w, _ = frames.shape
        x = (frames.to(self.device, torch.float32).permute(3, 0, 1, 2) / 255 - self.mean[:, None]) / self.std[:, None]
        gh, gw = h // p, w // p
        # [channel, time, block row, row in block, pixel row, block column, column in block, pixel column]
        x = x.view(3, t, gh // m, m, p, gw // m, m, p).permute(2, 5, 3, 6, 0, 1, 4, 7)
        return x.reshape(gh * gw, 3 * t * p * p)

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        outs = []
        ppc = self.view.shape[1]
        for r in steps:
            pages, elems = list(r.emit), []
            for _, n, (_, data) in r.elements:
                _, frames = unpack(data)
                gh, gw = self.grid(*frames.shape[1:3])
                grid = torch.tensor([[1, gh * self.merge, gw * self.merge]], device=self.device)
                out = self.tower(self.patches(frames).to(self.dtype), grid_thw=grid)
                vectors = torch.stack([out.pooler_output, *out.deepstack_features], dim=1)
                if vectors.shape[0] != n:
                    raise ValueError(
                        f"a {frames.shape[1]}x{frames.shape[2]} picture is {vectors.shape[0]} tokens, not {n}"
                    )
                mine, pages = pages[:n], pages[n:]
                idx = torch.tensor(mine, device=self.device)
                self.view[idx // ppc, idx % ppc] = vectors.to(self.dtype)
                elems.append((("pages", self.emit_class, mine), n))
            outs.append(elems)
        return outs


def vision_positions(tokens: list[int], grids: list[tuple[int, int]]) -> np.ndarray:
    """Qwen3-VL's (t, h, w) positions [3, L] of a prompt whose -1 runs are pictures' tokens, a picture's merged
    grid (rows, columns) a run: text counts up on all three axes; a picture's tokens sit at the position it starts
    at in time and at that plus their row and column in space, and the text after it resumes past its longer side.
    transformers' Qwen3VLModel.get_rope_index."""
    tokens = np.asarray(tokens)
    out, at, i, pictures = [], 0, 0, iter(grids)
    while i < len(tokens):
        j = i
        if tokens[i] < 0:
            gh, gw = next(pictures)
            j = i + gh * gw
            h, w = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
            out.append(np.stack([np.full(gh * gw, at), at + h.ravel(), at + w.ravel()]))
            at += max(gh, gw)
        else:
            while j < len(tokens) and tokens[j] >= 0:
                j += 1
            out.append(np.broadcast_to(at + np.arange(j - i), (3, j - i)))
            at += j - i
        i = j
    return np.concatenate(out, axis=1) if out else np.zeros((3, 0), dtype=np.int64)


class Encoder(Llama):
    """Qwen3-VL's text decoder cut after layer 50.  It samples nothing (open it with `max_new` 0): every prompt
    position's hidden state goes on its second output, a page each.  Only the shards that hold what it keeps are
    read: no lm_head, no last 14 layers.

    A prompt may hold pictures: -1 where their tokens go, which it reads as pages of the vision tower's stream
    (`vision`, the tower's stepper), their merged grids in its cond (rows, columns of each, in order).  A picture's
    token takes the tower's embedding, adds its DeepStack features after the first layers, and its (t, h, w)
    position mixes into the rotary by Qwen3-VL's interleaved sections."""

    use_graphs = False

    def __init__(
        self, model: str, dtype: torch.dtype = torch.bfloat16, layer: int = ENCODER_LAYER, vision: str = "vision", **kw
    ):
        super().__init__(str(loader.resolve(model) / "text_encoder"), name="encoder", dtype=dtype, layers=layer, **kw)
        self.manifest = replace(self.manifest, emit=self.cfg.hidden * dtype.itemsize, emit_extra=0)
        self.vision_name = vision
        text = _config(loader.resolve(model), "text_encoder/config.json")["text_config"]
        self.sections = (text.get("rope_parameters") or text.get("rope_scaling") or {}).get("mrope_section")

    def bind(self, b: Binding) -> None:
        super().bind(b)
        self.emit_class = b.emit_class
        self.hidden = b.arena.pages(b.emit_class, (self.cfg.hidden,), self.dtype)
        # Which axis (t, h, w) every rotary frequency takes: Qwen3-VL interleaves h and w through the first ones.
        half = self.cfg.head_dim // 2
        axis = torch.zeros(half, dtype=torch.long)
        if self.sections:
            axis[1 : 3 * self.sections[1] : 3] = 1
            axis[2 : 3 * self.sections[2] : 3] = 2
        self.axis, self.worker = axis.to(b.device), torch.arange(half, device=b.device)
        # What the vision tower wrote, a token a page: [1 + deepstack, hidden].  Bound before this, if at all.
        cls = b.arena.named.get(f"{self.vision_name}.emit")
        if cls is not None:
            layers = b.arena.page_bytes(cls) // (self.cfg.hidden * self.dtype.itemsize)
            self.seen = b.arena.pages(cls, (layers, self.cfg.hidden), self.dtype)
        self.warm(b)

    def rotary(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if positions.dim() == 1:
            return super().rotary(positions)
        cos, sin = self.cos[positions], self.sin[positions]  # [3, T, half]
        return cos[self.axis, :, self.worker].t(), sin[self.axis, :, self.worker].t()

    @torch.inference_mode()
    def warm(self, b: Binding) -> None:
        """A prompt through every layer, on pages borrowed for it, of each length the attention kernel tells apart
        (a token; a block of 16 query rows, of 64, of 128, its group's heads a token): the kernels compile now, not
        under the first prompt.  A 207-token prompt's first took 0.75 s, the ones after it 0.024 s."""
        group = self.cfg.heads // self.cfg.kv_heads
        for n in (1, max(2, 16 // group), 512 // group, 512 // group + 1):
            if n > min(
                self.cfg.max_position, self.manifest.max_num_batched_tokens
            ):  # longer prompts come a step at a time
                break
            pages = b.arena.core.alloc(b.kv_class, -(-n // self.tpp))
            row = SimpleNamespace(tokens=[0] * n, start=0, base=0, forgot=(0, 0), pages=pages, sample=False)
            self.residual(ArBatch.build([row], self.tpp, self.ppc, self.device))
            b.arena.core.free(b.kv_class, pages)

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        if any(r.sample for r in steps):
            raise ValueError("the encoder samples nothing: give it max_new 0")
        batch = ArBatch.build(steps, self.tpp, self.ppc, self.device)
        after = None
        if any(r.embeds for r in steps):
            ids = batch.input_ids
            x = self.w["embed"][ids.clamp(min=0)]
            given = (ids < 0).nonzero()[:, 0]
            pages = torch.tensor([p for r in steps for p in r.embeds], device=self.device)
            ppc = self.seen.shape[1]
            seen = self.seen[pages // ppc, pages % ppc]  # [n, 1 + deepstack, hidden]
            x[given] = seen[:, 0]

            def after(i: int, x: torch.Tensor) -> None:
                if i + 1 < seen.shape[1]:
                    x[given] += seen[:, i + 1]

            # A prompt chunk carries what came before it, so its pictures' positions are laid out over all of it.
            cols = [
                vision_positions(r.context + r.tokens, list(zip(r.cond[1][::2], r.cond[1][1::2])))[:, r.start :]
                for r in steps
            ]
            batch.rope = torch.from_numpy(np.concatenate(cols, axis=1)).to(self.device)
            x = self.residual(batch, x, after)
        else:
            x = self.residual(batch)
        ppc = self.hidden.shape[1]
        outs, at = [], 0
        for r in steps:
            n = len(r.tokens)
            pages = list(r.emit[:n])
            idx = torch.tensor(pages, device=self.hidden.device)  # the transformer's arena, perhaps another GPU
            self.hidden[idx // ppc, idx % ppc] = x[at : at + n].to(self.hidden.device)
            outs.append([(("pages", self.emit_class, pages), n)])
            at += n
        return outs
