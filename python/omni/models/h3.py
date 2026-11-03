"""MiniMax-H3: a prompt in, a video with stereo sound out, as three steppers.

    encoder  Qwen3-VL-32B cut after layer 50: the prompt, tokenized verbatim, in; the hidden state there out,
             a page per position.  An autoregressive node asked for no tokens.
    h3       the transformer: 50 blocks of full self-attention over one packed sequence [text | audio | video],
             which denoises the video and the audio together, each down its own sigma grid.  A denoising node
             that reads the encoder's pages; a request's latents, video and audio, are one page.  On a group of
             devices each takes a run of the rows and the heads are exchanged around attention (Ulysses).
    decoder  both VAEs: that page in, an mp4 out (frames at 24 fps, 32 kHz stereo).

Two things are ported from diffusers as they are, not rewritten: where every row sits in the rotary
positions (`positions`), and the sampler (`sigmas`, `euler`).  The checkpoint is guidance-distilled:
one forward a step, no negative prompt.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from .. import video
from ..arena import weight_bytes
from ..batch import ArBatch
from ..group import Group
from ..kernels import select
from ..stepper import Binding, Manifest, Stepper
from . import loader
from .llama import Llama
from .snac import adopt

#: H3 reads the text encoder's hidden state after this many layers: not the last one, which is post-norm.
ENCODER_LAYER = 50
FPS = 24
#: Rows of the AdaLN table a row takes, by modality: a checkpoint contract.
VIDEO, TEXT, AUDIO = 0, 1, 2
MODALITIES = 3
#: Stereo, as two channel-major blocks of audio rows.
STEREO = 2
#: ImageNet's: what the video VAE's pixels are normalized by.
PIXEL_MEAN, PIXEL_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def _config(path: Path, part: str) -> dict:
    return json.loads((path / part).read_text())


# ----- what one video is ---------------------------------------------------------------------------------------

#: What MiniMax-H3 generates, as its pipeline says: 5 to 15 seconds, aspect ratios from 1:4 to 4:1, a 768-pixel
#: short edge within 768 x 1344 pixels.
SECONDS = (5.0, 15.0)
ASPECTS = (1 / 4, 4.0)
SHORT_EDGE, MAX_PIXELS = 768, 768 * 1344


@dataclass(frozen=True)
class Geometry:
    """What the checkpoint fixes about every video, and the rules a request's canvas is resolved by: diffusers'
    `resolve_canvas_size` and `align_num_frames`, and its 5-to-15-second bound on the aligned duration."""

    spatial: int  # pixels a latent spans, each axis
    clip: int  # pixel frames the video VAE encodes a chunk: 17
    chunk: int  # latent frames a chunk keeps: 5
    channels: int  # video latent channels
    patch: tuple[int, int, int]  # the transformer's (t, h, w) patch over them
    audio_per_second: int  # audio latents a second: 40
    audio_channels: int

    @classmethod
    def load(cls, model: str | Path) -> Geometry:
        path = loader.resolve(str(model))
        vae, dit, audio = (_config(path, f"{p}/config.json") for p in ("vae", "transformer", "audio_vae"))
        temporal = math.prod(vae["temporal_downsample_factors"])
        return cls(spatial=math.prod(vae["spatial_downsample_factors"]), clip=vae["clip_length"],
                   chunk=math.ceil(vae["clip_length"] / temporal), channels=vae["latent_channels"],
                   patch=tuple(dit["patch_size"]),
                   audio_per_second=audio["sampling_rate"] // math.prod(audio["encoder_rates"]),
                   audio_channels=audio["latent_channels"])

    @property
    def multiple(self) -> int:
        """What both sides of a canvas are a multiple of: a whole number of patches of latents, 32 pixels."""
        return self.spatial * self.patch[2]

    def frames(self, seconds: float) -> int:
        """The frames a request for `seconds` gets: aligned up to the 17 n + 5 the video VAE takes, and no more
        than the longest the pipeline makes (345 frames, 14.4 s), which is what 15 seconds asks for."""
        lo, hi = SECONDS
        if not lo <= seconds <= hi:
            raise ValueError(f"MiniMax-H3 makes {lo:g} to {hi:g} seconds, not {seconds:g}")
        frames = self._aligned(round(seconds * FPS))
        return frames if frames <= hi * FPS else frames - self.clip

    def size(self, width: float, height: float) -> tuple[int, int]:
        """The canvas (height, width) of an aspect ratio, or of a keyframe's own size: the short edge at 768, the
        area within 768 x 1344, both sides rounded to the nearest multiple of 32."""
        ratio = width / height
        if not ASPECTS[0] <= ratio <= ASPECTS[1]:
            raise ValueError(f"MiniMax-H3 takes aspect ratios from 1:4 to 4:1, not {width:g}:{height:g}")
        w, h = (SHORT_EDGE * ratio, float(SHORT_EDGE)) if ratio >= 1 else (float(SHORT_EDGE), SHORT_EDGE / ratio)
        if w * h > MAX_PIXELS:
            scale = (MAX_PIXELS / (w * h)) ** 0.5
            w, h = w * scale, h * scale
        m = self.multiple
        return max(m, round(h / m) * m), max(m, round(w / m) * m)

    def canvas(self, frames: int = 124, height: int = 768, width: int = 1344) -> Canvas:
        """One video: `frames` at 24 fps, aligned up to 17 n + 5, the aligned duration within 5 to 15 seconds;
        height and width in pixels, multiples of 32."""
        if height % self.multiple or width % self.multiple:
            raise ValueError(f"{height}x{width} is not a multiple of {self.multiple}x{self.multiple}")
        frames = self._aligned(frames)
        if not SECONDS[0] <= frames / FPS <= SECONDS[1]:
            raise ValueError(f"{frames} frames are {frames / FPS:.3f} s: MiniMax-H3 makes {SECONDS[0]:g} to "
                             f"{SECONDS[1]:g} seconds")
        return Canvas(frames=frames, height=height, width=width,
                      latent_frames=(frames - self.chunk) // self.clip * self.chunk + 2,
                      latent_height=height // self.spatial, latent_width=width // self.spatial,
                      channels=self.channels, patch=self.patch,
                      audio_latents=round(frames / FPS * self.audio_per_second), audio_channels=self.audio_channels)

    def largest(self) -> Canvas:
        """The canvas with the most rows: the longest video at the most pixels any aspect ratio rounds to."""
        sizes = {self.size(r, 1) for r in np.linspace(*ASPECTS, 1201)} | {(SHORT_EDGE, MAX_PIXELS // SHORT_EDGE)}
        height, width = max(sizes, key=lambda hw: hw[0] * hw[1])
        return self.canvas(self.frames(SECONDS[1]), height, width)

    def _aligned(self, frames: int) -> int:
        if frames < 1:
            raise ValueError(f"a video has frames, not {frames}")
        while frames % self.clip != self.chunk:
            frames += 1
        return frames


@dataclass(frozen=True)
class Canvas:
    """One video's geometry, and the latents and rows that follow from it and from the checkpoint."""

    frames: int
    height: int
    width: int
    latent_frames: int
    latent_height: int
    latent_width: int
    #: Video latent channels, and the transformer's (t, h, w) patch over them.
    channels: int
    patch: tuple[int, int, int]
    #: Audio latents per stereo channel, and their channels.
    audio_latents: int
    audio_channels: int

    @classmethod
    def load(cls, model: str | Path, frames: int = 124, height: int = 768, width: int = 1344) -> Canvas:
        return Geometry.load(model).canvas(frames, height, width)

    @property
    def tokens(self) -> list[int]:
        """As a request's cond carries it: [frames, height, width]."""
        return [self.frames, self.height, self.width]

    @property
    def seconds(self) -> float:
        return self.frames / FPS

    @property
    def rows_per_frame(self) -> int:
        return (self.latent_height // self.patch[1]) * (self.latent_width // self.patch[2])

    @property
    def video_rows(self) -> int:
        return self.latent_frames // self.patch[0] * self.rows_per_frame

    @property
    def audio_rows(self) -> int:
        return self.audio_latents * STEREO

    @property
    def row_width(self) -> int:
        return self.channels * math.prod(self.patch)

    @property
    def page_floats(self) -> int:
        """A request's latents: its video rows, then its audio rows, in float32."""
        return self.video_rows * self.row_width + self.audio_rows * self.audio_channels

    def split(self, page: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """A latent page (its first page_floats; a page may be sized for a larger canvas) as views of its video rows
        [V, row_width] and audio rows [A, audio_channels]."""
        n, m = self.video_rows * self.row_width, self.audio_rows * self.audio_channels
        return page[:n].view(self.video_rows, self.row_width), page[n : n + m].view(self.audio_rows, self.audio_channels)

    def patchify(self, latents: torch.Tensor) -> torch.Tensor:
        """Video latents [C, F, H, W] as rows [V, row_width]: frame-major, then row-major (diffusers' order)."""
        pt, ph, pw = self.patch
        C, Fr, H, W = latents.shape
        x = latents.reshape(C, Fr // pt, pt, H // ph, ph, W // pw, pw).permute(1, 3, 5, 0, 2, 4, 6)
        return x.reshape(-1, self.row_width)

    def unpatchify(self, rows: torch.Tensor) -> torch.Tensor:
        """The inverse of `patchify`: rows [V, row_width] as latents [C, F, H, W]."""
        pt, ph, pw = self.patch
        Fr, H, W = self.latent_frames, self.latent_height, self.latent_width
        x = rows.reshape(Fr // pt, H // ph, W // pw, self.channels, pt, ph, pw).permute(3, 0, 4, 1, 5, 2, 6)
        return x.reshape(self.channels, Fr, H, W)


# ----- ported from diffusers: positions and the sampler -------------------------------------------------------------

#: One latent frame spans 5/3 of a rotary unit per pixel frame, in the VAE's (1, 4, 4, 4, 4) grouping; the spatial
#: axes are normalized by the latent area's square root and scaled by 32.
_FRAME_RESCALE = 5.0 / 3.0
_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)
_SPATIAL_SCALE = 32


def _spatial_grid(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    # numpy's linspace without its endpoint is not torch's: the float64 grid must be reproduced exactly.
    return torch.from_numpy(np.linspace(left, left + ratio, dim // patch, endpoint=False) * _SPATIAL_SCALE)


def positions(text: int, canvas: Canvas) -> torch.Tensor:
    """The (t, h, w) rotary coordinates [S, 3] (float64) of a t2va sequence, rows in packed order: `text` rows, the
    audio rows, the video rows.  Text sits on the time axis at its own indices and the media rows continue from
    there; audio rows have no height and are pinned to the two ends of the width grid, one end per channel.
    MiniMaxH3PrepareLayoutStep.build_packed_sequence, without keyframes."""
    c = canvas
    A, rpf = c.audio_rows, c.rows_per_frame
    S = text + A + c.video_rows
    out = torch.zeros(S, 3, dtype=torch.float64)
    out[:text, 0] = torch.arange(text, dtype=torch.float64)
    sqrt_area = np.sqrt(c.latent_height * c.latent_width)
    height = _spatial_grid(c.latent_height, c.patch[1], sqrt_area)
    width = _spatial_grid(c.latent_width, c.patch[2], sqrt_area)
    frame = torch.stack([g.reshape(-1) for g in torch.meshgrid(height, width, indexing="ij")], dim=-1)
    audio = slice(text, text + A)
    out[audio, 0] = (float(text) + torch.arange(c.audio_latents, dtype=torch.float64)).repeat(STEREO)
    out[audio, 2] = torch.cat([torch.full((c.audio_latents,), float(width[0]), dtype=torch.float64),
                               torch.full((A - c.audio_latents,), float(width[-1]), dtype=torch.float64)])
    spans = torch.tensor([_FRAME_RESCALE * _FRAMES_PER_LATENT[i % len(_FRAMES_PER_LATENT)] for i in range(c.latent_frames)],
                         dtype=torch.float64)
    times = float(text) + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])
    grid = torch.empty(c.latent_frames, rpf, 3, dtype=torch.float64)
    grid[:, :, 0] = times[:, None]
    grid[:, :, 1:] = frame[None]
    out[text + A :] = grid.reshape(-1, 3)
    return out


#: Which of a step's times a row is at: the video's (its rows and the text's) and the audio's.
VIDEO_TIME, AUDIO_TIME = 0, 1


@dataclass(frozen=True)
class Segment:
    """A run of a packed sequence's rows: where they come from (`source`, its rows from `start`), the modality its
    AdaLN rows are read for (`tag`), and which of a step's times it is at (`time`)."""

    source: str
    start: int
    rows: int
    tag: int
    time: int


class Layout:
    """A request's packed sequence, as segments with their rotary coordinates, and this device's run of it: what
    the forward embeds (`pieces`), which modulation row every row takes (`combos`, `which`), and which of the
    request's own latents it steps (`mine`, and every device's count of them, `counts`)."""

    #: The sources a step denoises: the request's own latents.
    TARGETS = ("video", "audio")

    def __init__(self, canvas: Canvas, segments: list[Segment], positions: torch.Tensor, group: Group):
        self.canvas, self.segments, self.text = canvas, segments, sum(s.rows for s in segments if s.source == "text")
        self.sizes = group.split(sum(s.rows for s in segments))
        if positions.shape[0] != sum(self.sizes):
            raise ValueError(f"{positions.shape[0]} positions for {sum(self.sizes)} rows")
        lo = sum(self.sizes[: group.rank])
        self.positions = positions[lo : lo + self.sizes[group.rank]]
        runs = [self._pieces(sum(self.sizes[:r]), sum(self.sizes[: r + 1])) for r in range(group.size)]
        self.pieces = runs[group.rank]
        # The (time, tag) pairs the sequence holds, in an order every device agrees on, and every row's.
        self.combos = sorted({(s.time, s.tag) for s in segments})
        self.which = [self.combos.index((s.time, s.tag)) for s, _, n in self.pieces for _ in range(n)]
        self.times = max(s.time for s in segments) + 1
        # Of each source a step denoises: this device's rows of it (first, how many, where in its run), and every
        # device's count, in the order the leader gathers them.
        self.mine, self.counts = {}, {}
        for src in self.TARGETS:
            (seg,) = [s for s in segments if s.source == src]
            cut = [next(((a, n, at) for s, a, n, at in self._at(run) if s is seg), (0, 0, 0)) for run in runs]
            self.mine[src], self.counts[src] = cut[group.rank], [n for _, n, _ in cut]

    @classmethod
    def t2va(cls, text: int, canvas: Canvas, group: Group = Group()) -> Layout:
        """[text | audio | video]: the text at the video's time, the audio at its own."""
        return cls(canvas, [Segment("text", 0, text, TEXT, VIDEO_TIME),
                            Segment("audio", 0, canvas.audio_rows, AUDIO, AUDIO_TIME),
                            Segment("video", 0, canvas.video_rows, VIDEO, VIDEO_TIME)], positions(text, canvas), group)

    def _pieces(self, lo: int, hi: int) -> list[tuple[Segment, int, int]]:
        """The segments' rows in [lo, hi) of the sequence: (segment, its first row there, how many)."""
        out, at = [], 0
        for s in self.segments:
            a, b = max(lo, at), min(hi, at + s.rows)
            if a < b:
                out.append((s, a - at, b - a))
            at += s.rows
        return out

    @staticmethod
    def _at(pieces: list) -> list[tuple[Segment, int, int, int]]:
        """`pieces`, each with where it starts in the run."""
        out, at = [], 0
        for s, a, n in pieces:
            out.append((s, a, n, at))
            at += n
        return out


def sigmas(points: int, shift: float) -> torch.Tensor:
    """MiniMaxH3Scheduler's grid: `points` sigmas from 1 to 0 (the terminal 0 among them), shifted, duplicates
    collapsed.  A step runs from each sigma to the next: `points - 1` forwards, at t = 1 - sigma."""
    base = torch.linspace(1.0, 0.0, points, dtype=torch.float32)
    return torch.unique_consecutive(shift * base / (1 + (shift - 1) * base))


def euler(x: torch.Tensor, v: torch.Tensor, t: torch.Tensor, sigma: torch.Tensor, sigma_next: torch.Tensor) -> torch.Tensor:
    """One rectified-flow Euler step in float32 (MiniMaxH3Scheduler.step).  The velocity points at the data, so
    x0 = x + (1 - t) v; the step blends x and x0 by sigma_next / sigma."""
    x0 = x + (1 - t) * v
    ratio = sigma_next / sigma
    return ratio * x + (1.0 - ratio) * x0


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """diffusers' Timesteps(dim, flip_sin_to_cos=True, downscale_freq_shift=0): cos then sin, in float32."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([args.cos(), args.sin()], dim=-1)


# ----- the text encoder ----------------------------------------------------------------------------------------------


class Encoder(Llama):
    """Qwen3-VL's text decoder cut after layer 50.  It samples nothing (submit it with `max_new` 0): every prompt
    position's hidden state goes on its second output, a page each.  Only the shards that hold what it keeps are
    read: no lm_head, no vision tower, no last 14 layers."""

    use_graphs = False

    def __init__(self, model: str, dtype: torch.dtype = torch.bfloat16, layer: int = ENCODER_LAYER, **kw):
        super().__init__(str(loader.resolve(model) / "text_encoder"), name="encoder", dtype=dtype, layers=layer, **kw)
        self.manifest = replace(self.manifest, emit=self.cfg.hidden * dtype.itemsize, emit_extra=0)

    def bind(self, b: Binding) -> None:
        super().bind(b)
        self.emit_class = b.emit_class
        self.hidden = b.arena.pages(b.emit_class, (self.cfg.hidden,), self.dtype)
        self.warm(b)

    @torch.inference_mode()
    def warm(self, b: Binding) -> None:
        """A prompt through every layer, on pages borrowed for it, of each length the attention kernel tells apart
        (a token; a block of 16 query rows, of 64, of 128, its group's heads a token): the kernels compile now, not
        under the first prompt.  A 207-token prompt's first took 0.75 s, the ones after it 0.024 s."""
        group = self.cfg.heads // self.cfg.kv_heads
        for n in (1, max(2, 16 // group), 512 // group, 512 // group + 1):
            if n > min(self.cfg.max_position, self.manifest.max_tokens):  # longer prompts come a step at a time
                break
            pages = b.arena.core.alloc(b.kv_class, -(-n // self.tpp))
            row = SimpleNamespace(tokens=[0] * n, start=0, pages=pages, sample=False)
            self.residual(ArBatch.build([row], self.tpp, self.ppc, self.device))
            b.arena.core.free(b.kv_class, pages)

    @torch.inference_mode()
    def step(self, rows: list) -> list:
        if any(r.sample for r in rows):
            raise ValueError("the encoder samples nothing: give it max_new 0")
        x = self.residual(ArBatch.build(rows, self.tpp, self.ppc, self.device))
        ppc = self.hidden.shape[1]
        outs, at = [], 0
        for r in rows:
            n = len(r.tokens)
            pages = list(r.emit[:n])
            idx = torch.tensor(pages, device=self.hidden.device)  # the transformer's arena, perhaps another GPU
            self.hidden[idx // ppc, idx % ppc] = x[at : at + n].to(self.hidden.device)
            outs.append([(("pages", self.emit_class, pages), n)])
            at += n
        return outs


# ----- the transformer -----------------------------------------------------------------------------------------------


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
    def load(cls, path: Path) -> H3Config:
        c = _config(path, "transformer/config.json")
        return cls(hidden=c["hidden_size"], heads=c["num_attention_heads"], head_dim=c["attention_head_dim"],
                   layers=c["num_layers"], refiner_layers=c["num_refiner_layers"], ffn=c["ffn_dim"],
                   text_dim=c["text_dim"], freq_dim=c["freq_dim"], time_hidden=c["time_embed_hidden_dim"],
                   time_dim=c["time_embed_dim"], rope_freq_dim=c["rope_freq_dim"], rope_theta=c["rope_theta"],
                   eps=c["norm_eps"], qk_eps=c["qk_norm_eps"], final_eps=c["final_norm_eps"])


class H3(Stepper):
    """The MiniMax-H3 transformer, `steps` sigma points (diffusers' num_inference_steps: the terminal 0 is one of
    them, so a request takes a forward fewer).  A request's cond is its seed, ("tokens", [seed]); its row brings
    the encoder's pages, all of them, at every step.

    On a group of devices (sequence parallel, Ulysses), every step: the leader, which holds the pages, broadcasts
    the latents and the text; each device embeds its run of the rows and carries it through the blocks, trading
    rows for heads around attention, so that each attends over every row with its share of the heads; each
    steps its own rows down the sigma grids, and the leader gathers them back into the page."""

    def __init__(self, model: str, canvas: Canvas, steps: int = 50, dtype: torch.dtype = torch.bfloat16,
                 name: str = "h3", largest: Canvas | None = None):
        """`canvas`: a request's that names none (its cond is just its seed), and the one it warms at.  `largest`:
        the largest a request may name (its cond [seed, frames, height, width]), which a latent page is sized for;
        `canvas` unless said."""
        self.path = loader.resolve(model)
        self.cfg = H3Config.load(self.path)
        self.geometry = Geometry.load(self.path)
        self.canvas, self.largest = canvas, largest or canvas
        self.dtype = dtype
        shift = {p: _config(self.path, f"{p}/scheduler_config.json")["shift"] for p in ("scheduler", "audio_scheduler")}
        self.sigmas = sigmas(steps, shift["scheduler"]), sigmas(steps, shift["audio_scheduler"])
        # The two grids step together; a shorter one (a shift that collapsed points) ends the loop, as diffusers' zip.
        forwards = min(len(s) for s in self.sigmas) - 1
        self.manifest = Manifest(name=name, steps=forwards, max_tokens=1, max_rows=1,
                                 state_pages=(self.largest.page_floats * 4, 1), parallel="sequence")

    # ----- weights -----

    #: Kept in float32, as the checkpoint ships them: the patch projections, the timestep MLP and the output heads.
    FP32 = ("video_in", "audio_in", "time", "video_out", "audio_out")

    def _shapes(self) -> list[tuple[str, tuple[int, ...]]]:
        c, cv = self.cfg, self.canvas
        D, inner = c.hidden, c.heads * c.head_dim
        shapes = [
            ("video_in.w", (D, cv.row_width)), ("video_in.b", (D,)),
            ("audio_in.w", (D, cv.audio_channels)), ("audio_in.b", (D,)),
            ("context.w", (D, c.text_dim)), ("context.b", (D,)),
            ("time.w1", (c.time_hidden, c.freq_dim)), ("time.b1", (c.time_hidden,)),
            ("time.w2", (c.time_dim, c.time_hidden)), ("time.b2", (c.time_dim,)),
            ("refiner.norm", (D,)),
            ("out.norm", (D,)), ("out.ada.w", (2 * D, c.time_dim)), ("out.ada.b", (2 * D,)),
            ("video_out.w", (cv.row_width, D)), ("video_out.b", (cv.row_width,)),
            ("audio_out.w", (cv.audio_channels, D)), ("audio_out.b", (cv.audio_channels,)),
        ]
        blocks = [f"refiner.{i}" for i in range(c.refiner_layers)] + [f"{i}" for i in range(c.layers)]
        for p in blocks:
            shapes += [(f"{p}.norm1", (D,)), (f"{p}.qkv", (3 * inner, D)), (f"{p}.q_norm", (c.head_dim,)),
                       (f"{p}.k_norm", (c.head_dim,)), (f"{p}.o", (D, inner)), (f"{p}.norm2", (D,)),
                       (f"{p}.ff1", (2 * c.ffn, D)), (f"{p}.ff2", (D, c.ffn))]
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
            "proj_in.weight": w["video_in.w"], "proj_in.bias": w["video_in.b"],
            "audio_proj_in.weight": w["audio_in.w"], "audio_proj_in.bias": w["audio_in.b"],
            "context_embedder.weight": w["context.w"], "context_embedder.bias": w["context.b"],
            "time_embedder.linear_1.weight": w["time.w1"], "time_embedder.linear_1.bias": w["time.b1"],
            "time_embedder.linear_2.weight": w["time.w2"], "time_embedder.linear_2.bias": w["time.b2"],
            "token_refiner.final_norm.weight": w["refiner.norm"],
            "norm_out.norm.weight": w["out.norm"], "norm_out.linear.weight": w["out.ada.w"],
            "norm_out.linear.bias": w["out.ada.b"],
            "proj_out.weight": w["video_out.w"], "proj_out.bias": w["video_out.b"],
            "audio_proj_out.weight": w["audio_out.w"], "audio_proj_out.bias": w["audio_out.b"],
        }
        blocks = {f"token_refiner.refiner_blocks.{i}.": f"refiner.{i}" for i in range(c.refiner_layers)}
        blocks |= {f"transformer_blocks.{i}.": f"{i}" for i in range(c.layers)}
        for n, p in blocks.items():
            for j, x in enumerate("qkv"):
                t[f"{n}attn.to_{x}.weight"] = w[f"{p}.qkv"][j * inner : (j + 1) * inner]
            t |= {f"{n}norm1.weight": w[f"{p}.norm1"], f"{n}norm2.weight": w[f"{p}.norm2"],
                  f"{n}attn.norm_q.weight": w[f"{p}.q_norm"], f"{n}attn.norm_k.weight": w[f"{p}.k_norm"],
                  f"{n}attn.to_out.0.weight": w[f"{p}.o"], f"{n}ff.net.0.proj.weight": w[f"{p}.ff1"],
                  f"{n}ff.net.2.weight": w[f"{p}.ff2"]}
        for i in range(c.layers):
            t |= {f"transformer_blocks.{i}.adaln_proj.linear.weight": w[f"{i}.ada.w"],
                  f"transformer_blocks.{i}.adaln_proj.linear.bias": w[f"{i}.ada.b"]}
        return t

    def bind(self, b: Binding) -> None:
        c = self.cfg
        self.device = b.device
        self.binding = b
        self.group = b.group
        if c.heads % b.group.size:
            raise ValueError(f"{c.heads} heads do not split over {b.group.size} devices")
        # A device's share of the heads attends in two parts where it halves (on four, 14 of the 56 heads in two
        # of 7), so that one part's rows travel while the other part is projected, or attends (`Group.attend`).
        self.parts = 2 if b.group.size > 1 and c.heads // b.group.size % 2 == 0 else 1
        shapes = self._shapes()
        self.run = b.arena.reserve(weight_bytes([(s, self._dtype(n)) for n, s in shapes]))
        self.w = {n: self.run.tensor(s, self._dtype(n)) for n, s in shapes}
        targets = self._targets()
        names = loader.names(self.path / "transformer")
        if names != set(targets):  # a tensor left unread is a model that is not this one
            raise ValueError(f"checkpoint lacks {sorted(set(targets) - names)[:5]}, has unknown {sorted(names - set(targets))[:5]}")
        loader.load(self.path / "transformer", targets, b.group)  # read once, on the leader
        if self.parts > 1:
            # A block's q, k and v rows in the order a step projects them, a part at a time: [part, q|k|v, device,
            # head, d], so that a part's projection is one GEMM over its rows.  The refiner's run whole.
            for i in range(c.layers):
                qkv = self.w[f"{i}.qkv"]
                parts = qkv.view(3, b.group.size, self.parts, -1, c.head_dim, c.hidden).permute(2, 0, 1, 3, 4, 5)
                qkv.copy_(parts.reshape(qkv.shape))
        # The pages are the leader's: the others get what a step needs from it.
        self.latents = b.arena.pages(b.state_class, (self.largest.page_floats,), torch.float32) if b.group.leader else None
        self.rms_norm, self.silu_mul, self.qkv_heads, self.modulated_norm, self.gated_add = (
            select(op, b.device) for op in ("rms_norm", "silu_mul", "qkv_heads", "modulated_norm", "gated_add"))
        self.full_attention = select("full_attention", b.device)  # half of every step
        self.sigmas = tuple(s.to(b.device) for s in self.sigmas)  # a step reads them where it runs
        # The rotary frequencies, computed as diffusers does (on the CPU, in float32), shared by the three axes.
        n = c.rope_freq_dim
        self.inv_freq = (1.0 / c.rope_theta ** (torch.arange(0, 2 * n, 2, dtype=torch.float32) / (2 * n))).to(b.device)
        self.texts: dict[int, torch.Tensor] = {}  # page class -> its pages, viewed as text rows
        self.layouts: dict[int, Layout] = {}  # request -> its packed sequence, until it ends
        self.warm()

    @torch.inference_mode()
    def warm(self) -> None:
        """A step's forward on a stand-in text, at the canvas' full size: the kernels compile, the devices of a group
        connect and the memory a step takes is held now, so the first request runs as every later one."""
        cv, zeros = self.canvas, partial(torch.zeros, device=self.device)
        self.forward(zeros(16, self.cfg.text_dim, dtype=self.dtype), zeros(cv.video_rows, cv.row_width),
                     zeros(cv.audio_rows, cv.audio_channels), zeros(2), self.ready(Layout.t2va(16, cv, self.group)))

    # ----- the model, over one packed sequence -----

    def ready(self, layout: Layout) -> Layout:
        """`layout` with what its forward reads on this device: cos and sin [run, 3 rope_freq_dim] of its rotary
        coordinates, every row's modulation row, and the rows of a block's AdaLN projection [time, modality] they
        index."""
        pos = layout.positions.to(self.device, torch.float32)
        freqs = (pos[..., None] * self.inv_freq).flatten(1)  # (t, h, w) blocks of rope_freq_dim
        layout.rope = freqs.cos().to(self.dtype), freqs.sin().to(self.dtype)
        layout.rows = torch.tensor(layout.which, dtype=torch.int32, device=self.device)
        layout.pick = torch.tensor([t * MODALITIES + tag for t, tag in layout.combos], device=self.device)
        return layout

    def layout(self, r) -> Layout:
        """A request's packed sequence, made at its first step and kept until it ends.  Its cond is its seed, and
        perhaps its canvas: [seed] or [seed, frames, height, width]."""
        if r.request not in self.layouts:
            (_, (_, *size)) = r.cond
            canvas = self.geometry.canvas(*size) if size else self.canvas
            if canvas.page_floats > self.largest.page_floats:
                raise ValueError(f"a {canvas.frames}-frame {canvas.width}x{canvas.height} video is larger than the "
                                 f"{self.largest.frames}-frame {self.largest.width}x{self.largest.height} this serves")
            text = sum(len(ps) for _, _, (_, _, ps) in r.elements)
            self.layouts[r.request] = self.ready(Layout.t2va(text, canvas, self.group))
        return self.layouts[r.request]

    def end(self, request: int) -> None:
        self.layouts.pop(request, None)

    def attention(self, h: torch.Tensor, p: str, rope: tuple[torch.Tensor, torch.Tensor] | None = None,
                  group: Group = Group(), sizes: list[int] | None = None) -> torch.Tensor:
        """Full self-attention of block `p` over the rows h [n, hidden]; per-head RMS-normed queries and keys, and
        with `rope`, their first 2 * len(cos) channels rotated (rotate-half).  On a `group`, h is this device's run
        of the rows, `sizes` every device's: rows are traded for heads before attention and back after it, a
        part of the heads at a time."""
        c, w = self.cfg, self.w
        n = h.shape[0]
        # A part of the heads at a time (`bind` laid their rows out so): projected, then normed, rotated and laid out
        # as the devices' shares in one pass, as `group.attend` asks for it.
        qkv = w[f"{p}.qkv"].chunk(self.parts if group.size > 1 else 1)
        parts = (self.qkv_heads(F.linear(h, x), w[f"{p}.q_norm"], w[f"{p}.k_norm"], c.qk_eps, rope, group.size)
                 for x in qkv)
        o = group.attend(parts, sizes, self.full_attention)  # this device's rows, every head
        return F.linear(o.reshape(n, -1), w[f"{p}.o"])

    def ff(self, h: torch.Tensor, p: str) -> torch.Tensor:
        """SwiGLU: the projection's first half is the value, its second the gate."""
        value, gate = F.linear(h, self.w[f"{p}.ff1"]).chunk(2, dim=-1)
        return F.linear(self.silu_mul(gate, value), self.w[f"{p}.ff2"])

    def forward(self, text: torch.Tensor, video: torch.Tensor, audio: torch.Tensor, times: torch.Tensor,
                layout: Layout) -> tuple[torch.Tensor, torch.Tensor]:
        """The velocities (float32) of this device's rows of the request's video and audio (`layout.mine`; on one
        device all of them): text [T, text_dim] (the encoder's hidden states), video rows [V, row_width] and audio
        rows [A, audio_channels], and the step's times [layout.times] (float32, 1 is clean): the video's, then the
        audio's.  The sequence is the layout's segments; this device embeds its run of them and carries it through
        the blocks, every row modulated by its own (time, modality)."""
        c, w, g = self.cfg, self.w, self.group

        # The text refiner attends over the whole text, which is short: every device runs it and keeps its rows.
        txt = F.linear(text.to(self.dtype), w["context.w"], w["context.b"])
        for i in range(c.refiner_layers):
            p = f"refiner.{i}"
            txt = txt + self.attention(self.rms_norm(txt, w[f"{p}.norm1"], c.eps), p)
            txt = txt + self.ff(self.rms_norm(txt, w[f"{p}.norm2"], c.eps), p)
        txt = self.rms_norm(txt, w["refiner.norm"], c.final_eps)
        media = {"audio": (audio, "audio_in"), "video": (video, "video_in")}

        def embed(source: str, a: int, n: int) -> torch.Tensor:
            if source == "text":
                return txt[a : a + n]
            rows, proj = media[source]
            return F.linear(rows[a : a + n].float(), w[f"{proj}.w"], w[f"{proj}.b"]).to(self.dtype)

        x = torch.cat([embed(seg.source, seg.start + a, n) for seg, a, n in layout.pieces])

        # One embedding per time.  The AdaLN projections take its activation at float32, cast to their own precision
        # after.
        temb = timestep_embedding(times, c.freq_dim)
        temb = F.linear(F.silu(F.linear(temb, w["time.w1"], w["time.b1"])), w["time.w2"], w["time.b2"])
        act = F.silu(temb).to(self.dtype)

        rows = layout.rows
        for i in range(c.layers):
            # [(time, modality) the sequence holds, (shift, scale, gate) for attention then the MLP, hidden]
            mod = F.linear(act, w[f"{i}.ada.w"], w[f"{i}.ada.b"]).view(-1, 6, c.hidden)[layout.pick]
            h = self.modulated_norm(x, w[f"{i}.norm1"], c.eps, mod[:, 0], mod[:, 1], rows)
            self.gated_add(x, self.attention(h, f"{i}", layout.rope, g, layout.sizes), mod[:, 2], rows)
            h = self.modulated_norm(x, w[f"{i}.norm2"], c.eps, mod[:, 3], mod[:, 4], rows)
            self.gated_add(x, self.ff(h, f"{i}"), mod[:, 5], rows)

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

    def text(self, elements: list) -> torch.Tensor:
        """The encoder's hidden states [T, text_dim], from the pages of its stream, wherever they live."""
        pages, classes = [], set()
        for _, _, (_, cls, ps) in elements:
            pages += ps
            classes.add(cls)
        (cls,) = classes
        if cls not in self.texts:
            self.texts[cls] = self.binding.arena.pages(cls, (self.cfg.text_dim,), self.dtype)
        view = self.texts[cls]
        idx = torch.tensor(pages, device=view.device)
        return view[idx // view.shape[1], idx % view.shape[1]].to(self.device)

    @staticmethod
    def noise(cv: Canvas, video: torch.Tensor, audio: torch.Tensor, seed: int) -> None:
        """A request's first latents, drawn as diffusers draws them from a CPU generator: the video as latents
        [C, F, H, W] then patchified, then the audio as rows."""
        g = torch.Generator().manual_seed(seed)
        video.copy_(cv.patchify(torch.randn(cv.channels, cv.latent_frames, cv.latent_height, cv.latent_width, generator=g)))
        audio.copy_(torch.randn(cv.audio_rows, cv.audio_channels, generator=g))

    @torch.inference_mode()
    def step(self, rows: list) -> list | None:
        g = self.group
        outs = []
        for r in rows:
            layout = self.layout(r)
            cv = layout.canvas
            if g.leader:
                ppc = self.latents.shape[1]
                page, text = self.latents[r.pages[0] // ppc, r.pages[0] % ppc], self.text(r.elements)
                page = page[: cv.page_floats]
                if r.step == 0:
                    self.noise(cv, *cv.split(page), r.cond[1][0])
            else:
                page = torch.empty(cv.page_floats, dtype=torch.float32, device=self.device)
                text = torch.empty(layout.text, self.cfg.text_dim, dtype=self.dtype, device=self.device)
            g.broadcast(page)
            g.broadcast(text)
            video, audio = cv.split(page)
            (sv, sa), i = self.sigmas, r.step
            tv, ta = 1 - sv[i], 1 - sa[i]
            v_video, v_audio = self.forward(text, video, audio, torch.stack([tv, ta]), layout)
            # Each device steps its own rows; the leader gathers them back into the page.
            (vs, vn, _), (as_, an, _) = layout.mine["video"], layout.mine["audio"]
            v = euler(video[vs : vs + vn], v_video, tv, sv[i], sv[i + 1])
            a = euler(audio[as_ : as_ + an], v_audio, ta, sa[i], sa[i + 1])
            v, a = g.gather(v, layout.counts["video"]), g.gather(a, layout.counts["audio"])
            if g.leader:
                video.copy_(v)
                audio.copy_(a)
            # The state is the output: the last step hands the page itself to the decoder.
            last = r.step + 1 == r.steps
            outs.append([(("pages", self.binding.state_class, list(r.pages)), 1)] if last else None)
        return outs if g.leader else None


# ----- the decoder ---------------------------------------------------------------------------------------------------


class Decoder(Stepper):
    """Both VAEs, diffusers' modules moved into the arena: a latent page in, an mp4 out.  On a group of devices the
    video VAE's tiles are shared out over it (`tiles_over`); the leader writes the mp4."""

    def __init__(self, model: str, canvas: Canvas, dtype: torch.dtype = torch.bfloat16, name: str = "decoder",
                 largest: Canvas | None = None):
        """`canvas` and `largest` as H3's: a request names its canvas in its cond, [frames, height, width], or
        takes `canvas`."""
        self.path = loader.resolve(model)
        self.geometry = Geometry.load(self.path)
        self.canvas, self.largest = canvas, largest or canvas
        self.dtype = dtype
        self.manifest = Manifest(name=name, stride=1, max_tokens=1, max_rows=1, parallel="tiles")

    def bind(self, b: Binding) -> None:
        from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio

        self.device = b.device
        self.arena = b.arena
        self.group = b.group
        self.vae = AutoencoderKLMiniMaxH3.from_pretrained(self.path / "vae", torch_dtype=self.dtype).eval()
        self.audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(self.path / "audio_vae", torch_dtype=self.dtype).eval()
        self.runs = [adopt(self.vae, b.arena), adopt(self.audio_vae, b.arena)]
        tiles_over(self.vae, b.group)
        self.views: dict[int, torch.Tensor] = {}  # page class -> its pages, as latents
        self.warm()

    @torch.inference_mode()
    def warm(self) -> None:
        """A video of zeros decoded and written, every tile of it: the kernels are chosen for every tile's shape now,
        and the encoder opened, not under the first video (whose decoder took 3.79 s, the ones after it 3.2)."""
        decoded = self.decode(torch.zeros(self.canvas.page_floats, device=self.device), self.canvas)
        if decoded is not None:
            self.write(*decoded)

    def latents(self, element) -> torch.Tensor:
        """The page an element carries, as float32 latents on this device."""
        _, _, (_, cls, (page,)) = element
        if cls not in self.views:
            self.views[cls] = self.arena.pages(cls, (self.largest.page_floats,), torch.float32)
        view = self.views[cls]  # the transformer's arena, perhaps another GPU
        return view[page // view.shape[1], page % view.shape[1]].to(self.device)

    @torch.inference_mode()
    def decode(self, page: torch.Tensor, cv: Canvas) -> tuple[torch.Tensor, torch.Tensor] | None:
        """A latent page as frames [F, H, W, 3] (uint8 RGB) and sound [2, samples] (float32), on this device:
        diffusers' MiniMaxH3AfterDenoiseStep, then its video and audio decode steps.  On a group every device
        decodes its share of the video's tiles; the leader alone makes the frames and the sound, None elsewhere."""
        video_rows, audio_rows = cv.split(page)
        mean, std = self.stats(self.vae)
        z = cv.unpatchify(video_rows)[None] * std.view(-1, 1, 1, 1) + mean.view(-1, 1, 1, 1)
        pixels = self.vae.decode(z, return_dict=False)[0][0].float()  # [3, F, H, W], ImageNet-normalized
        if not self.group.leader:
            return None
        mean_px, std_px = (torch.tensor(v, device=self.device).view(-1, 1, 1, 1) for v in (PIXEL_MEAN, PIXEL_STD))
        pixels = (pixels * std_px + mean_px).clamp(0, 1)
        frames = (pixels * 255).round().to(torch.uint8).permute(1, 2, 3, 0)
        mean, std = self.stats(self.audio_vae)
        a = audio_rows.view(STEREO, cv.audio_latents, cv.audio_channels).transpose(1, 2)  # a batch item a channel
        sound = self.audio_vae.decode(a * std.view(-1, 1) + mean.view(-1, 1), return_dict=False)[0]
        return frames, sound.float()[:, 0]

    def stats(self, vae) -> tuple[torch.Tensor, torch.Tensor]:
        """The mean and std a VAE's latents were normalized by, per channel."""
        return tuple(torch.tensor(vae.config[k], device=self.device) for k in ("latents_mean", "latents_std"))

    def write(self, frames: torch.Tensor, sound: torch.Tensor) -> bytes:
        """The video as the client gets it: an mp4."""
        return video.encode(frames.cpu().numpy(), FPS, sound.clamp(-1, 1).cpu().numpy(),
                            self.audio_vae.config.sampling_rate)

    def step(self, rows: list) -> list | None:
        g = self.group
        outs = []
        for r in rows:
            cv = self.geometry.canvas(*r.cond[1]) if r.cond else self.canvas
            if g.leader:
                (element,) = r.elements
                page = self.latents(element)[: cv.page_floats]
            else:
                page = torch.empty(cv.page_floats, dtype=torch.float32, device=self.device)
            decoded = self.decode(g.broadcast(page), cv)
            outs.append([(("bytes", self.write(*decoded)), 1)] if g.leader else None)
        return outs if g.leader else None


def tiles_over(vae, group: Group) -> None:
    """Share the video VAE's tiles out over `group`: of every clip, each device decodes every size-th tile and every
    device gets them all back, so each runs diffusers' decode loop as it is, its tile layout and its blending, and
    the frames are the ones it decodes on one device.  A clip of fewer tiles than devices is decoded whole on each."""
    whole = vae._decode_clip
    if group.size == 1:
        return

    def decode_clip(z: torch.Tensor) -> torch.Tensor:
        r = vae.spatial_compression_ratio
        ys, heights, y_overlaps = vae._split_tiles(z.shape[-2] * r, vae.tile_sample_min_height,
                                                   vae.tile_sample_min_overlap_height)
        xs, widths, x_overlaps = vae._split_tiles(z.shape[-1] * r, vae.tile_sample_min_width,
                                                  vae.tile_sample_min_overlap_width)
        tiles = [(y // r, y // r + h // r, x // r, x // r + w // r) for y, h in zip(ys, heights) for x, w in zip(xs, widths)]
        if not vae.use_tiling or len(tiles) < group.size:
            return whole(z)
        mine = torch.cat([vae.decoder(vae.post_quant_conv(z[..., a:b, c:d])) for a, b, c, d in tiles[group.rank :: group.size]])
        counts = [len(tiles[i :: group.size]) for i in range(group.size)]
        every = group.all_gather(mine, counts)
        # Tile t was the (t // size)-th of rank t % size, and ranks come in order.
        first = [sum(counts[:i]) for i in range(group.size)]
        decoded = [every[first[t % group.size] + t // group.size][None] for t in range(len(tiles))]
        return vae._stitch_tiles([decoded[i * len(xs) : (i + 1) * len(xs)] for i in range(len(ys))], y_overlaps, x_overlaps)

    vae._decode_clip = decode_clip
