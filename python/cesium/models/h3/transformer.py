"""The transformer: full self-attention over one packed sequence, denoising the video and the audio together, on
one device or a group of them; and FastH3, its few-step student, as a bundle names it."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from ...arena import weight_bytes
from ...group import Group
from ...kernels import native, select
from ...stepper import Binding, Manifest, Stepper
from .. import loader, vsa
from .constants import MODALITIES, ROWS, _config
from .geometry import Canvas, Geometry, patchify
from .layout import AUDIO_TIME, CONDITION, VIDEO_TIME, Conditions, Layout
from .sampler import euler, sigmas, timestep_embedding

#: FastH3, FastVideo's four-step student of the t2va transformer: a bundle of adapters, a variant each.
FASTH3 = "FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA"


@dataclass(frozen=True)
class Student:
    """A few-step student of the t2va transformer, as FastVideo ships FastH3 (a `fasth3-lora-bundle-v1`): the
    positions it was distilled to step between, which each modality shifts as the teacher's grid (`sigmas`), and
    its weights.  They are the student's own transformer where `whole` is given; otherwise the teacher's, with
    the variant's adapter fused at bind (`loader.adapt`), whose low-rank pairs only approximate the student (their
    error is 0.13 to 0.65 of the edit, `check_fasth3`).  A variant trained with video sparse attention attends as
    it was trained to (`sparsity`, `vsa`), its blocks' compression gates among its weights."""

    positions: tuple[float, ...]
    variant: str
    adapter: Path
    whole: Path | None = None  # the student's transformer, a checkpoint directory
    sparsity: float | None = None  # of the video's tiles, those a video query skips; None: dense attention

    @classmethod
    def load(
        cls, bundle: str | Path = FASTH3, variant: str = "dense-datafree", whole: str | Path | None = None
    ) -> Student:
        """`whole`: the student's checkpoint (the variant's `full_checkpoint`), whose transformer is read in place
        of the teacher's and the adapter."""
        root = loader.resolve(str(bundle))
        manifest = json.loads((root / "adapter_manifest.json").read_text())
        if manifest.get("schema_version") != "fasth3-lora-bundle-v1":
            raise ValueError(f"{root} is not a FastH3 bundle (schema {manifest.get('schema_version')!r})")
        variants = {v["slug"]: v for v in manifest["variants"]}
        if variant not in variants:
            raise ValueError(f"{root} has variants {sorted(variants)}, not {variant!r}")
        v, sampling = variants[variant], manifest["sampling"]
        sparsity = None
        if v.get("requires_vsa"):  # "vsa-h3-90pct-tile64": 90% of the video's 64-row tiles skipped
            how = re.fullmatch(r"vsa-h3-(\d+)pct-tile(\d+)", v.get("attention", ""))
            if how is None or int(how[2]) != vsa.ROWS:
                raise ValueError(f"{variant} attends as {v.get('attention')!r}; cesium's VSA has {vsa.ROWS}-row tiles")
            sparsity = int(how[1]) / 100
        if sampling.get("guidance_scale", 1.0) != 1.0:
            raise ValueError(f"{variant} samples with guidance {sampling['guidance_scale']}; cesium's H3 has none")
        # The rungs are positions on the 1000-step training clock; the last one steps to 0.
        positions = tuple(t / 1000 for t in sampling["base_timesteps"]) + (0.0,)
        if len(positions) != sampling["scheduler_points"]:
            raise ValueError(f"{len(sampling['base_timesteps'])} rungs are not {sampling['scheduler_points']} points")
        return cls(
            positions,
            variant,
            root / v["adapter_path"],
            loader.resolve(str(whole)) / "transformer" if whole is not None else None,
            sparsity,
        )


@dataclass(frozen=True)
class H3Config:
    hidden: int
    heads: int
    head_dim: int
    layers: int
    refiner_layers: int
    ffn: int
    text_dim: int
    freq_dim: int
    time_hidden: int
    time_dim: int
    rope_freq_dim: int
    rope_theta: float
    eps: float
    qk_eps: float
    final_eps: float

    @classmethod
    def load(cls, path: Path, weights: str = "transformer") -> H3Config:
        c = _config(path, f"{weights}/config.json")
        return cls(
            hidden=c["hidden_size"],
            heads=c["num_attention_heads"],
            head_dim=c["attention_head_dim"],
            layers=c["num_layers"],
            refiner_layers=c["num_refiner_layers"],
            ffn=c["ffn_dim"],
            text_dim=c["text_dim"],
            freq_dim=c["freq_dim"],
            time_hidden=c["time_embed_hidden_dim"],
            time_dim=c["time_embed_dim"],
            rope_freq_dim=c["rope_freq_dim"],
            rope_theta=c["rope_theta"],
            eps=c["norm_eps"],
            qk_eps=c["qk_norm_eps"],
            final_eps=c["final_norm_eps"],
        )


class H3(Stepper):
    """The MiniMax-H3 transformer, `steps` sigma points (diffusers' num_inference_steps: the terminal 0 is one of
    them, so a session takes a forward fewer).  A session's cond is its seed, ("tokens", [seed]); its row brings
    the encoder's pages, all of them, at every step.

    On a group of devices (sequence parallel, Ulysses), every step: the leader, which holds the pages, broadcasts
    the latents and the text; each device embeds its run of the rows and carries it through the blocks, trading
    rows for heads around attention, so that each attends over every row with its share of the heads; each
    steps its own rows down the sigma grids, and the leader gathers them back into the page."""

    def __init__(
        self,
        model: str,
        canvas: Canvas,
        steps: int = 50,
        dtype: torch.dtype = torch.bfloat16,
        name: str = "h3",
        largest: Canvas | None = None,
        weights: str = "transformer",
        student: Student | None = None,
        split: str = "sequence",
        fp8: bool = False,
        fp4: bool = False,
    ):
        """`canvas`: a session's that names none (its cond is just its seed), and the one it warms at.  `largest`:
        the largest a session may name (its cond [seed, frames, height, width]), which a latent page is sized for;
        `canvas` unless said.  `weights`: the checkpoint's transformer, `transformer` for t2va and fl2va and
        `transformer_ref` for ref2va (`REF2VA`), the same model trained apart.  `student`: a few-step student of
        `transformer` (FastH3), which steps between its own positions in place of `steps` evenly spaced ones.
        `split`: how a group of devices shares a step, "sequence" (Ulysses: every row over every device) or "rows"
        (each device whole rows of its own: draws side by side, a device each, nothing exchanged in a forward).
        `fp8`: the blocks' four GEMMs in float8 (`fp8_linear`: weights quantized at bind by `fp8_weights`, a
        scale a row or on Blackwell MX, the activations as they are on the fly), their weights kept as they were
        too (`self.fp8` turns it off).  `fp4`: with `fp8`, the MLP's two GEMMs in NVFP4 instead (`fp4_weights`: E2M1
        and an e4m3 scale a block of 16; their inputs written so by the passes before them), a draft's choice: the
        same scene, its details softer."""
        self.path = loader.resolve(model)
        self.weights = weights
        self.cfg = H3Config.load(self.path, weights)
        self.geometry = Geometry.load(self.path)
        self.canvas, self.largest = canvas, largest or canvas
        self.dtype = dtype
        if student is not None and weights != "transformer":
            raise ValueError(f"FastH3 is a student of the t2va transformer, not of {weights}")
        self.student = student
        # A student trained with video sparse attention attends so; its blocks' projections have a fourth part,
        # the compression's gate.
        self.sparsity = student.sparsity if student is not None else None
        self.fp8 = fp8
        if fp4 and not fp8:
            raise ValueError("NVFP4 is for the MLP's GEMMs of an FP8 transformer: fp4 needs fp8")
        self.fp4 = fp4
        grid = student.positions if student is not None else steps
        shift = {p: _config(self.path, f"{p}/scheduler_config.json")["shift"] for p in ("scheduler", "audio_scheduler")}
        self.sigmas = sigmas(grid, shift["scheduler"]), sigmas(grid, shift["audio_scheduler"])
        # The two grids step together; a shorter one (a shift that collapsed points) ends the loop, as diffusers' zip.
        forwards = min(len(s) for s in self.sigmas) - 1
        if split not in ("sequence", "rows"):
            raise ValueError(f"a step splits by sequence or by rows, not {split!r}")
        self.split = split
        # A step is a token to the scheduler: split by rows, a batch takes as many as it may, a device each.
        side = 1 if split == "sequence" else ROWS
        self.manifest = Manifest(
            name=name,
            num_inference_steps=forwards,
            max_num_batched_tokens=side,
            max_batch_size=side,
            state_pages=(self.largest.page_floats * 4, 1),
            parallel=split,
        )

    # ----- weights -----

    #: Kept in float32, as the checkpoint ships them: the patch projections, the timestep MLP and the output heads.
    FP32 = ("video_in", "audio_in", "time", "video_out", "audio_out")

    def _shapes(self) -> list[tuple[str, tuple[int, ...]]]:
        c, cv = self.cfg, self.canvas
        D, inner = c.hidden, c.heads * c.head_dim
        shapes = [
            ("video_in.w", (D, cv.row_width)),
            ("video_in.b", (D,)),
            ("audio_in.w", (D, cv.audio_channels)),
            ("audio_in.b", (D,)),
            ("context.w", (D, c.text_dim)),
            ("context.b", (D,)),
            ("time.w1", (c.time_hidden, c.freq_dim)),
            ("time.b1", (c.time_hidden,)),
            ("time.w2", (c.time_dim, c.time_hidden)),
            ("time.b2", (c.time_dim,)),
            ("refiner.norm", (D,)),
            ("out.norm", (D,)),
            ("out.ada.w", (2 * D, c.time_dim)),
            ("out.ada.b", (2 * D,)),
            ("video_out.w", (cv.row_width, D)),
            ("video_out.b", (cv.row_width,)),
            ("audio_out.w", (cv.audio_channels, D)),
            ("audio_out.b", (cv.audio_channels,)),
        ]
        blocks = [f"refiner.{i}" for i in range(c.refiner_layers)] + [f"{i}" for i in range(c.layers)]
        for p in blocks:
            parts = 4 if self.sparsity is not None and not p.startswith("refiner") else 3  # q, k, v (and the gate)
            shapes += [
                (f"{p}.norm1", (D,)),
                (f"{p}.qkv", (parts * inner, D)),
                (f"{p}.q_norm", (c.head_dim,)),
                (f"{p}.k_norm", (c.head_dim,)),
                (f"{p}.o", (D, inner)),
                (f"{p}.norm2", (D,)),
                (f"{p}.ff1", (2 * c.ffn, D)),
                (f"{p}.ff2", (D, c.ffn)),
            ]
        for i in range(c.layers):
            shapes += [(f"{i}.ada.w", (6 * MODALITIES * D, c.time_dim)), (f"{i}.ada.b", (6 * MODALITIES * D,))]
        return shapes

    def _dtype(self, name: str) -> torch.dtype:
        return torch.float32 if name.split(".")[0] in self.FP32 else self.dtype

    def _targets(self) -> dict[str, torch.Tensor]:
        """diffusers MiniMaxH3Transformer3DModel names -> our tensors."""
        c, w = self.cfg, self.w
        inner = c.heads * c.head_dim
        t = {
            "proj_in.weight": w["video_in.w"],
            "proj_in.bias": w["video_in.b"],
            "audio_proj_in.weight": w["audio_in.w"],
            "audio_proj_in.bias": w["audio_in.b"],
            "context_embedder.weight": w["context.w"],
            "context_embedder.bias": w["context.b"],
            "time_embedder.linear_1.weight": w["time.w1"],
            "time_embedder.linear_1.bias": w["time.b1"],
            "time_embedder.linear_2.weight": w["time.w2"],
            "time_embedder.linear_2.bias": w["time.b2"],
            "token_refiner.final_norm.weight": w["refiner.norm"],
            "norm_out.norm.weight": w["out.norm"],
            "norm_out.linear.weight": w["out.ada.w"],
            "norm_out.linear.bias": w["out.ada.b"],
            "proj_out.weight": w["video_out.w"],
            "proj_out.bias": w["video_out.b"],
            "audio_proj_out.weight": w["audio_out.w"],
            "audio_proj_out.bias": w["audio_out.b"],
        }
        blocks = {f"token_refiner.refiner_blocks.{i}.": f"refiner.{i}" for i in range(c.refiner_layers)}
        blocks |= {f"transformer_blocks.{i}.": f"{i}" for i in range(c.layers)}
        for n, p in blocks.items():
            for j, x in enumerate("qkv"):
                t[f"{n}attn.to_{x}.weight"] = w[f"{p}.qkv"][j * inner : (j + 1) * inner]
            t |= {
                f"{n}norm1.weight": w[f"{p}.norm1"],
                f"{n}norm2.weight": w[f"{p}.norm2"],
                f"{n}attn.norm_q.weight": w[f"{p}.q_norm"],
                f"{n}attn.norm_k.weight": w[f"{p}.k_norm"],
                f"{n}attn.to_out.0.weight": w[f"{p}.o"],
                f"{n}ff.net.0.proj.weight": w[f"{p}.ff1"],
                f"{n}ff.net.2.weight": w[f"{p}.ff2"],
            }
        for i in range(c.layers):
            t |= {
                f"transformer_blocks.{i}.adaln_proj.linear.weight": w[f"{i}.ada.w"],
                f"transformer_blocks.{i}.adaln_proj.linear.bias": w[f"{i}.ada.b"],
            }
        if self.sparsity is not None:
            t |= {self.gate(i): w[f"{i}.qkv"][3 * inner :] for i in range(c.layers)}
        return t

    @staticmethod
    def gate(i: int) -> str:
        """Block i's compression gate, as a VSA student's checkpoint names it."""
        return f"transformer_blocks.{i}.attn.to_gate_compress.weight"

    def bind(self, b: Binding) -> None:
        c = self.cfg
        self.device = b.device
        self.binding = b
        self.group = b.group
        # The devices a row's sequence is split over: the group, or split by rows, this device alone.
        self.seq = b.group if self.split == "sequence" else Group()
        if c.heads % self.seq.size:
            raise ValueError(f"{c.heads} heads do not split over {self.seq.size} devices")
        if self.sparsity is not None and self.seq.size > 1:
            raise ValueError("video sparse attention attends over a whole sequence on one device; split by rows")
        # A device's share of the heads attends in two parts where it halves (on four, 14 of the 56 heads in two
        # of 7), so that one part's rows travel while the other part is projected, or attends (`Group.attend`).
        self.parts = 2 if self.seq.size > 1 and c.heads // self.seq.size % 2 == 0 else 1
        shapes = self._shapes()
        self.run = b.arena.reserve(weight_bytes([(s, self._dtype(n)) for n, s in shapes]))
        self.w = {n: self.run.tensor(s, self._dtype(n)) for n, s in shapes}
        targets = self._targets()
        student = self.student
        whole = student is not None and student.whole is not None
        source = student.whole if whole else self.path / self.weights
        # A VSA student's gates are the adapter's to set where the teacher's weights are read: it has none.
        gates = {self.gate(i) for i in range(c.layers)} if self.sparsity is not None and not whole else set()
        if gates and gates - set(loader.edits(student.adapter)):
            raise ValueError(f"{student.adapter} sets none of the compression gates {sorted(gates)[:2]}")
        names, wanted = loader.names(source), set(targets) - gates
        if names != wanted:  # a tensor left unread is a model that is not this one
            raise ValueError(f"checkpoint lacks {sorted(wanted - names)[:5]}, has unknown {sorted(names - wanted)[:5]}")
        loader.load(source, {n: targets[n] for n in wanted}, b.group)  # read once, on the leader
        if student is not None and not whole:  # fused before the rows are laid out for the parts
            loader.adapt(student.adapter, targets, b.group)
        if self.parts > 1:
            # A block's q, k and v rows in the order a step projects them, a part at a time: [part, q|k|v, device,
            # head, d], so that a part's projection is one GEMM over its rows.  The refiner's run whole.
            for i in range(c.layers):
                qkv = self.w[f"{i}.qkv"]
                parts = qkv.view(3, self.seq.size, self.parts, -1, c.head_dim, c.hidden).permute(2, 0, 1, 3, 4, 5)
                qkv.copy_(parts.reshape(qkv.shape))
        # Float8 copies of the blocks' GEMM weights, quantized once (after the parts' layout), a part at a time as
        # a step projects them: a scale a row, or on Blackwell MX, a scale a block of 32 (`fp8_weights`).
        self.w8 = {}
        if self.fp8:
            quantize, self.fp8_linear = select("fp8_weights", b.device), select("fp8_linear", b.device)
            for i in range(c.layers):
                for name in ("qkv", "o", "ff1", "ff2"):
                    parts = self.parts if name == "qkv" else 1
                    self.w8[f"{i}.{name}"] = [quantize(w) for w in self.w[f"{i}.{name}"].chunk(parts)]
            # NVFP4 for the MLP's GEMMs, beside their float8 copies (`self.fp4` turns it off).
            self.w4 = {}
            if self.fp4:
                fp4_weights = select("fp4_weights", b.device)
                for i in range(c.layers):
                    for name in ("ff1", "ff2"):
                        self.w4[f"{i}.{name}"] = fp4_weights(self.w[f"{i}.{name}"])
                self.modulated_norm_fp4, self.silu_mul_fp4, self.fp4_gemm = (
                    select(op, b.device) for op in ("modulated_norm_fp4", "silu_mul_fp4", "fp4_gemm")
                )
            # MX: the passes before a GEMM write its input as MXFP8 themselves, and the GEMM takes it as it is.
            self.mx = self.w8["0.qkv"][0][1].dtype == torch.float8_e8m0fnu
            self.modulated_norm_mx, self.silu_mul_mx, self.fp8_gemm = (
                select(op, b.device) for op in ("modulated_norm_mx", "silu_mul_mx", "fp8_gemm")
            )
        # The pages are the leader's: the others get what a step needs from it.
        self.latents = (
            b.arena.pages(b.state_class, (self.largest.page_floats,), torch.float32) if b.group.leader else None
        )
        self.rms_norm, self.silu_mul, self.qkv_heads, self.modulated_norm, self.gated_add = (
            select(op, b.device) for op in ("rms_norm", "silu_mul", "qkv_heads", "modulated_norm", "gated_add")
        )
        self.full_attention = select("full_attention", b.device)  # half of every step
        self.tile_means, self.tile_attention, self.tile_topk = (
            select(op, b.device) for op in ("tile_means", "tile_attention", "tile_topk")
        )
        # On a B200 with FastVideo's sm_100a VSA kernel built, VSA's fine pass is that (`kernels.native`).
        self.native = self.sparsity is not None and native.available(b.device)
        self.sigmas = tuple(s.to(b.device) for s in self.sigmas)  # a step reads them where it runs
        # The rotary frequencies, computed as diffusers does (on the CPU, in float32), shared by the three axes.
        n = c.rope_freq_dim
        self.inv_freq = (1.0 / c.rope_theta ** (torch.arange(0, 2 * n, 2, dtype=torch.float32) / (2 * n))).to(b.device)
        self.texts: dict[int, torch.Tensor] = {}  # page class -> its pages, viewed as text rows
        self.layouts: dict[tuple[int, int], Layout] = {}  # (session, node) -> its packed sequence, until it ends
        self.warm()

    @torch.inference_mode()
    def warm(self) -> None:
        """A step's forward on a stand-in text, at the canvas' full size: the kernels compile, the devices of a group
        connect and the memory a step takes is held now, so the first session runs as every later one."""
        cv, zeros = self.canvas, partial(torch.zeros, device=self.device)
        self.forward(
            zeros(16, self.cfg.text_dim, dtype=self.dtype),
            zeros(cv.video_rows, cv.row_width),
            zeros(cv.audio_rows, cv.audio_channels),
            zeros(2),
            self.ready(Layout.t2va(16, cv, self.seq)),
        )

    # ----- the model, over one packed sequence -----

    def ready(self, layout: Layout) -> Layout:
        """`layout` with what its forward reads on this device: cos and sin [run, 3 rope_freq_dim] of its rotary
        coordinates, every row's modulation row, and the rows of a block's AdaLN projection [time, modality] they
        index; with sparse attention, the sequence's tiles (`tiled`), in whose order the blocks see the rows and
        these are given."""
        pos = layout.positions.to(self.device, torch.float32)
        rows = torch.tensor(layout.which, dtype=torch.int32, device=self.device)
        layout.tiled = None
        if self.sparsity is not None:  # the blocks see the rows in tiles: their coordinates and modulation rows too
            layout.tiled = layout.tiles(self.sparsity).to(self.device)
            if getattr(self, "native", False):  # the slots the native kernel reads, kept for the layout's life
                layout.tiled.padded = native.Padded(
                    layout.tiled, self.cfg.heads, self.cfg.head_dim, self.dtype, self.device
                )
            pos, rows = pos[layout.tiled.order], rows[layout.tiled.order]
            layout.untiled = torch.argsort(layout.tiled.order)
        freqs = (pos[..., None] * self.inv_freq).flatten(1)  # (t, h, w) blocks of rope_freq_dim
        layout.rope = freqs.cos().to(self.dtype), freqs.sin().to(self.dtype)
        layout.rows = rows
        layout.pick = torch.tensor([t * MODALITIES + tag for t, tag in layout.combos], device=self.device)
        return layout

    def layout(self, r) -> Layout:
        """A node's packed sequence, made at its first step and kept until its session ends, from its
        `Conditions` (its cond) and the pages it reads: the prompt's hidden states, then its condition rows, if any.
        A session's draws are nodes of it, each its own seed."""
        if (r.session, r.node) not in self.layouts:
            want = Conditions.parse(r.cond[1])
            canvas = self.geometry.canvas(*want.canvas) if want.canvas else self.canvas
            if canvas.page_floats > self.largest.page_floats:
                raise ValueError(
                    f"a {canvas.frames}-frame {canvas.width}x{canvas.height} video is larger than the "
                    f"{self.largest.frames}-frame {self.largest.width}x{self.largest.height} this serves"
                )
            text, rows = (sum(len(ps) for _, _, ps in pages) for pages in self.inputs(r.elements))
            layout = Layout.fl2va(text, canvas, want.keyframes, want.vision, self.seq, want.references)
            if rows != layout.conditions + layout.audio_conditions:
                raise ValueError(
                    f"{rows} condition rows, not the {layout.conditions + layout.audio_conditions} its "
                    f"keyframes and references make"
                )
            layout.seed = want.seed
            self.layouts[r.session, r.node] = self.ready(layout)
        return self.layouts[r.session, r.node]

    @staticmethod
    def inputs(elements: list) -> tuple[list, list]:
        """What a session's row reads, as (class, pages) runs: the prompt's hidden states, which come first, and
        the condition rows after them, by their own page class."""
        runs = [(pos, cls, ps) for pos, _, (_, cls, ps) in elements]
        first = runs[0][1] if runs else None
        return [r for r in runs if r[1] == first], [r for r in runs if r[1] != first]

    def end(self, session: int) -> None:
        for key in [k for k in self.layouts if k[0] == session]:
            del self.layouts[key]

    def attention(
        self,
        h: torch.Tensor,
        p: str,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
        group: Group = Group(),
        sizes: list[int] | None = None,
        tiles: vsa.Tiles | None = None,
    ) -> torch.Tensor:
        """Full self-attention of block `p` over the rows h [n, hidden]; per-head RMS-normed queries and keys, and
        with `rope`, their first 2 * len(cos) channels rotated (rotate-half).  On a `group`, h is this device's run
        of the rows, `sizes` every device's: rows are traded for heads before attention and back after it, a
        part of the heads at a time.  With `tiles`, the rows are in them, and the block attends sparsely."""
        c, w = self.cfg, self.w
        n = (h[0] if isinstance(h, tuple) else h).shape[0]  # h, or its MXFP8 codes and scales
        if tiles is not None:
            return self.sparse_attention(h, p, rope, tiles)
        # A part of the heads at a time (`bind` laid their rows out so): projected, then normed, rotated and laid out
        # as the devices' shares in one pass, as `group.attend` asks for it.
        k = self.parts if group.size > 1 else 1
        parts = (
            self.qkv_heads(
                self.linear(h, f"{p}.qkv", j, k), w[f"{p}.q_norm"], w[f"{p}.k_norm"], c.qk_eps, rope, group.size
            )
            for j in range(k)
        )
        o = group.attend(parts, sizes, self.full_attention)  # this device's rows, every head
        return self.linear(o.reshape(n, -1), f"{p}.o")

    def sparse_attention(
        self, h: torch.Tensor, p: str, rope: tuple[torch.Tensor, torch.Tensor], tiles: vsa.Tiles
    ) -> torch.Tensor:
        """Block `p`'s video sparse attention over the rows h [n, hidden], in `tiles`: one GEMM for q, k, v and the
        compression's gate, q, k and v laid out heads first (each head's tile a block), `vsa.attention`."""
        c, w = self.cfg, self.w
        n, inner = (h[0] if isinstance(h, tuple) else h).shape[0], c.heads * c.head_dim
        y = self.linear(h, f"{p}.qkv")  # [n, q | k | v | gate]
        gate = y[:, 3 * inner :].view(n, c.heads, c.head_dim)
        pad = getattr(tiles, "padded", None)
        if pad is not None:  # the native fine pass: q, k and v into its slots, the output back as the rows are
            native.qkv(y[:, : 3 * inner], w[f"{p}.q_norm"], w[f"{p}.k_norm"], c.qk_eps, rope, pad)
            return self.linear(native.attention(pad, gate, self.tile_topk).view(n, -1), f"{p}.o")
        q, k, v = (
            x[:, :, 0]
            for x in self.qkv_heads(y[:, : 3 * inner], w[f"{p}.q_norm"], w[f"{p}.k_norm"], c.qk_eps, rope, c.heads)
        )  # [heads, n, d] each
        o = vsa.attention(q, k, v, gate, tiles, self.tile_means, self.tile_attention, self.tile_topk)
        return self.linear(o.view(n, -1), f"{p}.o")

    def ff(self, h: torch.Tensor, p: str) -> torch.Tensor:
        """SwiGLU: the projection's first half is the value, its second the gate."""
        value, gate = self.linear(h, f"{p}.ff1").chunk(2, dim=-1)
        act = self.silu_mul_mx if self.fused(f"{p}.ff2") else self.silu_mul
        return self.linear(act(gate, value), f"{p}.ff2")

    def mlp(self, h, p: str) -> tuple[torch.Tensor, float]:
        """A block's SwiGLU MLP, and the factor its output is short of: 1, or in NVFP4 its ff2 weight's scale (the
        residual add applies it).  In NVFP4, h is already so (`modulated_norm_fp4`); ff1's weight scale is
        applied by the SwiGLU that quantizes ff2's input."""
        if not self.nvfp4(p):
            return self.ff(h, p), 1.0
        (w1, s1, g1), (w2, s2, g2) = self.w4[f"{p}.ff1"], self.w4[f"{p}.ff2"]
        value, gate = self.fp4_gemm(*h, w1, s1, self.dtype).chunk(2, dim=-1)
        return self.fp4_gemm(*self.silu_mul_fp4(gate, value, g1), w2, s2, self.dtype), g2

    def nvfp4(self, p: str) -> bool:
        """Whether block p's MLP runs in NVFP4."""
        return self.fp8 and self.fp4 and f"{p}.ff1" in getattr(self, "w4", {})

    def fused(self, name: str) -> bool:
        """Whether the pass before weight `name`'s GEMM writes its input as MXFP8."""
        return self.fp8 and getattr(self, "mx", False) and name in self.w8

    def linear(self, x: torch.Tensor, name: str, part: int = 0, parts: int = 1) -> torch.Tensor:
        """x @ W.T for weight `name`, or of its rows' `part`-th of `parts`: in float8 where it has a float8 copy
        and `self.fp8` is on, in its own dtype otherwise."""
        if isinstance(x, tuple):  # already MXFP8, from the pass before
            return self.fp8_gemm(*x, *self.w8[name][part], self.dtype)
        if self.fp8 and name in self.w8:
            return self.fp8_linear(x, *self.w8[name][part])
        return F.linear(x, self.w[name].chunk(parts)[part])

    def forward(
        self,
        text: torch.Tensor,
        video: torch.Tensor,
        audio: torch.Tensor,
        times: torch.Tensor,
        layout: Layout,
        cond: torch.Tensor | None = None,
        cond_audio: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The velocities (float32) of this device's rows of the session's video and audio (`layout.mine`; on one
        device all of them): text [T, text_dim] (the encoder's hidden states), video rows [V, row_width] and audio
        rows [A, audio_channels], and the step's times [layout.times] (float32, 1 is clean): the video's, the
        audio's, a condition's; and `cond`, the condition rows [layout.conditions, row_width], which the video's
        projection embeds.  The sequence is the layout's segments; this device embeds its run of them and carries
        it through the blocks, every row modulated by its own (time, modality)."""
        c, w, g = self.cfg, self.w, self.seq

        # The text refiner attends over the whole text, which is short: every device runs it and keeps its rows.
        txt = F.linear(text.to(self.dtype), w["context.w"], w["context.b"])
        for i in range(c.refiner_layers):
            p = f"refiner.{i}"
            txt = txt + self.attention(self.rms_norm(txt, w[f"{p}.norm1"], c.eps), p)
            txt = txt + self.ff(self.rms_norm(txt, w[f"{p}.norm2"], c.eps), p)
        txt = self.rms_norm(txt, w["refiner.norm"], c.final_eps)
        media = {
            "audio": (audio, "audio_in"),
            "video": (video, "video_in"),
            "cond": (cond, "video_in"),
            "cond_audio": (cond_audio, "audio_in"),
        }

        def embed(source: str, a: int, n: int) -> torch.Tensor:
            if source == "text":
                return txt[a : a + n]
            rows, proj = media[source]
            return F.linear(rows[a : a + n].float(), w[f"{proj}.w"], w[f"{proj}.b"]).to(self.dtype)

        x = torch.cat([embed(seg.source, seg.start + a, n) for seg, a, n in layout.pieces])
        if layout.tiled is not None:  # every op but attention is a row's own: the rows go in tiles once, and back
            x = x[layout.tiled.order]

        # One embedding per time.  The AdaLN projections take its activation at float32, cast to their own precision
        # after.
        temb = timestep_embedding(times, c.freq_dim)
        temb = F.linear(F.silu(F.linear(temb, w["time.w1"], w["time.b1"])), w["time.w2"], w["time.b2"])
        act = F.silu(temb).to(self.dtype)

        rows = layout.rows
        for i in range(c.layers):
            # [(time, modality) the sequence holds, (shift, scale, gate) for attention then the MLP, hidden]
            mod = F.linear(act, w[f"{i}.ada.w"], w[f"{i}.ada.b"]).view(-1, 6, c.hidden)[layout.pick]
            norm = self.modulated_norm_mx if self.fused(f"{i}.qkv") else self.modulated_norm
            h = norm(x, w[f"{i}.norm1"], c.eps, mod[:, 0], mod[:, 1], rows)
            self.gated_add(x, self.attention(h, f"{i}", layout.rope, g, layout.sizes, layout.tiled), mod[:, 2], rows)
            norm = (
                self.modulated_norm_fp4
                if self.nvfp4(f"{i}")
                else self.modulated_norm_mx
                if self.fused(f"{i}.ff1")
                else self.modulated_norm
            )
            h = norm(x, w[f"{i}.norm2"], c.eps, mod[:, 3], mod[:, 4], rows)
            y, alpha = self.mlp(h, f"{i}")
            if alpha == 1.0:
                self.gated_add(x, y, mod[:, 5], rows)
            else:
                self.gated_add(x, y, mod[:, 5], rows, alpha)

        if layout.tiled is not None:
            x = x[layout.untiled]
        # The output heads, by time alone, on the rows a step denoises.
        shift, scale = F.linear(act, w["out.ada.w"], w["out.ada.b"]).chunk(2, dim=-1)
        h = self.rms_norm(x, w["out.norm"], c.final_eps)
        out = []
        for source, time in (("video", VIDEO_TIME), ("audio", AUDIO_TIME)):
            _, n, at = layout.mine[source]
            y = (h[at : at + n] * (1.0 + scale[time]) + shift[time]).float()
            out.append(F.linear(y, w[f"{source}_out.w"], w[f"{source}_out.b"]))
        return tuple(out)

    # ----- the step -----

    def read(self, runs: list, width: int, dtype: torch.dtype) -> torch.Tensor:
        """Rows [n, width] of `dtype` from the pages of `runs` ((pos, class, pages)), wherever they live."""
        pages, classes = [p for _, _, ps in runs for p in ps], {cls for _, cls, _ in runs}
        (cls,) = classes
        if cls not in self.texts:
            self.texts[cls] = self.binding.arena.pages(cls, (width,), dtype)
        view = self.texts[cls]
        idx = torch.tensor(pages, device=view.device)
        return view[idx // view.shape[1], idx % view.shape[1]].to(self.device)

    def conditioned(self, layout: Layout, rows: torch.Tensor, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """The condition rows as a step sees them, from the conditioner's in packed order (a reference's soundtrack
        before its frames): the visual ones [layout.conditions, row_width], each noised just short of clean,
        0.999 z + 0.001 noise, the noise drawn from the session's generator first, a condition at a time, as
        diffusers draws it (MiniMaxH3PrepareConditionLatentsStep); and the audio ones [layout.audio_conditions,
        audio_channels], clean."""
        cv = layout.canvas
        video, audio, at = [], [], 0
        for s in layout.segments:
            if s.source == "cond":
                video.append(rows[at : at + s.rows])
            elif s.source == "cond_audio":
                audio.append(rows[at : at + s.rows, : cv.audio_channels])
            else:
                continue
            at += s.rows
        t = torch.tensor(CONDITION, dtype=torch.float32)
        noise = (
            torch.cat(
                [
                    patchify(torch.randn(1, cv.channels, f, lh, lw, generator=g)[0], cv.patch)
                    for f, lh, lw in layout.visual
                ]
            ).to(rows.device)
            if layout.visual
            else None
        )
        video = t * torch.cat(video) + (1.0 - t) * noise if video else None
        return video, torch.cat(audio) if audio else None

    @staticmethod
    def noise(cv: Canvas, video: torch.Tensor, audio: torch.Tensor, g: torch.Generator) -> None:
        """A session's first latents, drawn as diffusers draws them from a CPU generator: the video as latents
        [C, F, H, W] then patchified, then the audio as rows."""
        video.copy_(
            cv.patchify(torch.randn(cv.channels, cv.latent_frames, cv.latent_height, cv.latent_width, generator=g))
        )
        audio.copy_(torch.randn(cv.audio_rows, cv.audio_channels, generator=g))

    @torch.inference_mode()
    def step(self, steps: list) -> list | None:
        """Every step of the batch.  Split by the sequence, a step at a time: every device takes the step's inputs,
        carries its run of the sequence through the forward and steps it, and the leader gathers the runs back.
        Split by rows, the i-th step is device i % size's alone: every device takes every step's inputs first, then
        each runs its own steps' forwards, with nothing to exchange, and only then does the leader gather them, so
        that no device waits on another's forward."""
        g = self.group
        if self.split == "sequence":
            for r in steps:
                layout, inputs = self.take(r)
                self.put(layout, inputs[0], *self.advance(r, layout, *inputs), layout.counts)
        else:
            taken = [self.take(r) for r in steps]
            mine = {
                i: self.advance(r, layout, *inputs)
                for i, (r, (layout, inputs)) in enumerate(zip(steps, taken))
                if i % g.size == g.rank
            }
            for i, (layout, inputs) in enumerate(taken):
                owner = i % g.size
                v, a = mine.get(i) or (
                    torch.empty(0, layout.canvas.row_width, device=self.device),
                    torch.empty(0, layout.canvas.audio_channels, device=self.device),
                )
                counts = {
                    s: [layout.counts[s][0] if k == owner else 0 for k in range(g.size)] for s in ("video", "audio")
                }
                self.put(layout, inputs[0], v, a, counts)
        if not g.leader:
            return None
        # The state is the output: the last step hands the page itself to the decoder, a position a clip.
        return [
            [(("pages", self.binding.state_class, list(r.pages)), self.layout(r).canvas.clips)]
            if r.denoise_step + 1 == r.num_inference_steps
            else None
            for r in steps
        ]

    def take(self, r) -> tuple[Layout, tuple]:
        """A step's layout and what it reads, on every device: its latent page, its text and its conditions,
        read on the leader (which at the first step draws the noise into the page) and broadcast to the others."""
        g, layout = self.group, self.layout(r)
        cv = layout.canvas
        empty = partial(torch.empty, dtype=torch.float32, device=self.device)
        cond = cond_audio = None
        if g.leader:
            ppc = self.latents.shape[1]
            page = self.latents[r.pages[0] // ppc, r.pages[0] % ppc][: cv.page_floats]
            hidden, rows_ = self.inputs(r.elements)
            text = self.read(hidden, self.cfg.text_dim, self.dtype)
            # The session's generator draws the conditions' noise first, every step the same, and then, at the
            # first step, the latents'.
            rng = torch.Generator().manual_seed(layout.seed)
            if rows_:
                cond, cond_audio = self.conditioned(layout, self.read(rows_, cv.row_width, torch.float32), rng)
            if r.denoise_step == 0:
                self.noise(cv, *cv.split(page), rng)
        else:
            page = empty(cv.page_floats)
            text = torch.empty(layout.text, self.cfg.text_dim, dtype=self.dtype, device=self.device)
            if layout.conditions:
                cond = empty(layout.conditions, cv.row_width)
            if layout.audio_conditions:
                cond_audio = empty(layout.audio_conditions, cv.audio_channels)
        for x in (page, text, cond, cond_audio):
            if x is not None:
                g.broadcast(x)
        return layout, (page, text, cond, cond_audio)

    def advance(self, r, layout: Layout, page, text, cond, cond_audio) -> tuple[torch.Tensor, torch.Tensor]:
        """A step's forward and Euler step on this device's run of its sequence: the run's new video and audio rows."""
        video, audio = layout.canvas.split(page)
        (sv, sa), i = self.sigmas, r.denoise_step
        tv, ta = 1 - sv[i], 1 - sa[i]
        times = torch.stack([tv, ta, torch.clamp(tv, min=CONDITION), torch.ones_like(tv)])[: layout.times]
        v_video, v_audio = self.forward(text, video, audio, times, layout, cond, cond_audio)
        (vs, vn, _), (as_, an, _) = layout.mine["video"], layout.mine["audio"]
        return (
            euler(video[vs : vs + vn], v_video, tv, sv[i], sv[i + 1]),
            euler(audio[as_ : as_ + an], v_audio, ta, sa[i], sa[i + 1]),
        )

    def put(self, layout: Layout, page, v, a, counts: dict) -> None:
        """Every device's new rows of a step, `counts` of them each, gathered on the leader into its page."""
        g = self.group
        v, a = g.gather(v, counts["video"]), g.gather(a, counts["audio"])
        if g.leader:
            video, audio = layout.canvas.split(page)
            video.copy_(v)
            audio.copy_(a)
