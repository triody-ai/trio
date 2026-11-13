"""MiniMax-H3: a prompt in, and perhaps a first and a last keyframe, a video with stereo sound out, as steppers.

    encoder  Qwen3-VL-32B cut after layer 50: the prompt, tokenized verbatim, in; the hidden state there out,
             a page per position.  An autoregressive node asked for no tokens.  A keyframe's tokens, where the
             prompt says -1, are pages the vision tower wrote, with their DeepStack features and Qwen3-VL's
             (t, h, w) positions.
    vision   Qwen3-VL's vision tower: a keyframe in, a page per token out (fl2va).
    h3       the transformer: 50 blocks of full self-attention over one packed sequence [text | keyframes | audio |
             video], which denoises the video and the audio together, each down its own sigma grid, the keyframes
             held just short of clean.  A denoising node that reads the encoder's pages and the keyframes' rows;
             a session's latents, video and audio, are one page.  On a group of devices each takes a run of the
             rows and the heads are exchanged around attention (Ulysses).
    vae      both VAEs, both ways: a keyframe in and its rows of condition latents out (the conditioner), and
             that page in and an mp4 out (the decoder), frames at 24 fps and 32 kHz stereo.

A request brings its canvas: 5 to 15 seconds, aspect ratios from 1:4 to 4:1 (`Geometry`, `Requests`).  What is
ported from diffusers is ported as it is, not rewritten: where every row sits in the rotary positions
(`positions`), the sampler (`sigmas`, `euler`), how a keyframe is set on the canvas and encoded, and the order
the noise is drawn in.  The checkpoint is guidance-distilled: one forward a step, no negative prompt.
"""

from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from .. import video
from ..video import Behind
from ..arena import weight_bytes
from ..batch import ArBatch
from ..group import Group
from ..kernels import native, select
from ..stepper import Binding, Manifest, Stepper
from . import loader, vsa
from .llama import Llama
from .snac import adopt

#: H3 reads the text encoder's hidden state after this many layers: not the last one, which is post-norm.
ENCODER_LAYER = 50
FPS = 24
#: The steps a batch of a stepper split by rows takes at most: as many draws as side by side.
ROWS = 8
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
    """What the checkpoint fixes about every video, and the rules a session's canvas is resolved by: diffusers'
    `resolve_canvas_size` and `align_num_frames`, and its 5-to-15-second bound on the aligned duration."""

    spatial: int  # pixels a latent spans, each axis
    clip: int  # pixel frames the video VAE encodes a chunk: 17
    chunk: int  # latent frames a chunk keeps: 5
    channels: int  # video latent channels
    patch: tuple[int, int, int]  # the transformer's (t, h, w) patch over them
    audio_per_second: int  # audio latents a second: 40
    audio_channels: int
    drop: int = 3  # latent frames the video VAE's encoder drops a chunk, which its decoder's clips overlap by

    @classmethod
    def load(cls, model: str | Path) -> Geometry:
        path = loader.resolve(str(model))
        vae, dit, audio = (_config(path, f"{p}/config.json") for p in ("vae", "transformer", "audio_vae"))
        temporal = math.prod(vae["temporal_downsample_factors"])
        return cls(
            spatial=math.prod(vae["spatial_downsample_factors"]),
            clip=vae["clip_length"],
            chunk=math.ceil(vae["clip_length"] / temporal),
            channels=vae["latent_channels"],
            patch=tuple(dit["patch_size"]),
            audio_per_second=audio["sampling_rate"] // math.prod(audio["encoder_rates"]),
            audio_channels=audio["latent_channels"],
            drop=vae.get("token_drop", 3),
        )

    @property
    def multiple(self) -> int:
        """What both sides of a canvas are a multiple of: a whole number of patches of latents, 32 pixels."""
        return self.spatial * self.patch[2]

    def frames(self, seconds: float) -> int:
        """The frames a session for `seconds` gets: aligned up to the 17 n + 5 the video VAE takes, and no more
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
            raise ValueError(
                f"{frames} frames are {frames / FPS:.3f} s: MiniMax-H3 makes {SECONDS[0]:g} to {SECONDS[1]:g} seconds"
            )
        latent_frames = (frames - self.chunk) // self.clip * self.chunk + 2
        tokens = latent_frames + self.drop
        return Canvas(
            frames=frames,
            height=height,
            width=width,
            latent_frames=latent_frames,
            clips=(tokens + (-tokens) % self.chunk) // self.chunk - int(self.drop > 0),
            latent_height=height // self.spatial,
            latent_width=width // self.spatial,
            channels=self.channels,
            patch=self.patch,
            audio_latents=round(frames / FPS * self.audio_per_second),
            audio_channels=self.audio_channels,
        )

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
    #: The clips the video VAE decodes the latents in, which the latents are a position each of.
    clips: int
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
        """As a session's cond carries it: [frames, height, width]."""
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
        """A session's latents: its video rows, then its audio rows, in float32."""
        return self.video_rows * self.row_width + self.audio_rows * self.audio_channels

    def split(self, page: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """A latent page (its first page_floats; a page may be sized for a larger canvas) as views of its video rows
        [V, row_width] and audio rows [A, audio_channels]."""
        n, m = self.video_rows * self.row_width, self.audio_rows * self.audio_channels
        return page[:n].view(self.video_rows, self.row_width), page[n : n + m].view(
            self.audio_rows, self.audio_channels
        )

    def patchify(self, latents: torch.Tensor) -> torch.Tensor:
        """Video latents [C, F, H, W] as rows [V, row_width]: frame-major, then row-major (diffusers' order)."""
        return patchify(latents, self.patch)

    def unpatchify(self, rows: torch.Tensor) -> torch.Tensor:
        """The inverse of `patchify`: rows [V, row_width] as latents [C, F, H, W]."""
        pt, ph, pw = self.patch
        Fr, H, W = self.latent_frames, self.latent_height, self.latent_width
        x = rows.reshape(Fr // pt, H // ph, W // pw, self.channels, pt, ph, pw).permute(3, 0, 4, 1, 5, 2, 6)
        return x.reshape(self.channels, Fr, H, W)


def patchify(latents: torch.Tensor, patch: tuple[int, int, int]) -> torch.Tensor:
    """Video latents [C, F, H, W] as rows: frame-major, then row-major, a patch a row (diffusers' order)."""
    pt, ph, pw = patch
    C, Fr, H, W = latents.shape
    x = latents.reshape(C, Fr // pt, pt, H // ph, ph, W // pw, pw).permute(1, 3, 5, 0, 2, 4, 6)
    return x.reshape(-1, C * pt * ph * pw)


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


def positions(text: int, canvas: Canvas, keyframes: tuple[str, ...] = ()) -> torch.Tensor:
    """The (t, h, w) rotary coordinates [S, 3] (float64) of a t2va or fl2va sequence, rows in packed order: `text`
    rows, a frame of rows per keyframe, the audio rows, the video rows.  Text sits on the time axis at its own
    indices and the media rows continue from there; a keyframe sits on its anchor's frame ("first": the first
    latent frame's time; "last": the last pixel frame's, as numpy sums the spans); audio rows have no height and
    are pinned to the two ends of the width grid, one end per channel.
    MiniMaxH3PrepareLayoutStep.build_packed_sequence."""
    c = canvas
    A, rpf = c.audio_rows, c.rows_per_frame
    K = len(keyframes) * rpf
    S = text + K + A + c.video_rows
    out = torch.zeros(S, 3, dtype=torch.float64)
    out[:text, 0] = torch.arange(text, dtype=torch.float64)
    sqrt_area = np.sqrt(c.latent_height * c.latent_width)
    height = _spatial_grid(c.latent_height, c.patch[1], sqrt_area)
    width = _spatial_grid(c.latent_width, c.patch[2], sqrt_area)
    frame = torch.stack([g.reshape(-1) for g in torch.meshgrid(height, width, indexing="ij")], dim=-1)
    for i, anchor in enumerate(keyframes):
        if anchor == "first":
            t = float(text)
        elif anchor == "last":
            spans = np.ones(c.latent_frames, dtype=np.float64) * _FRAME_RESCALE
            for o, f in enumerate(_FRAMES_PER_LATENT):
                spans[o :: len(_FRAMES_PER_LATENT)] *= f
            t = float(text) + float(spans.sum()) - _FRAME_RESCALE
        else:
            raise ValueError(f"a keyframe is the first or the last, not {anchor!r}")
        out[text + i * rpf : text + (i + 1) * rpf, 0] = t
        out[text + i * rpf : text + (i + 1) * rpf, 1:] = frame
    audio = slice(text + K, text + K + A)
    out[audio, 0] = (float(text) + torch.arange(c.audio_latents, dtype=torch.float64)).repeat(STEREO)
    out[audio, 2] = torch.cat(
        [
            torch.full((c.audio_latents,), float(width[0]), dtype=torch.float64),
            torch.full((A - c.audio_latents,), float(width[-1]), dtype=torch.float64),
        ]
    )
    spans = torch.tensor(
        [_FRAME_RESCALE * _FRAMES_PER_LATENT[i % len(_FRAMES_PER_LATENT)] for i in range(c.latent_frames)],
        dtype=torch.float64,
    )
    times = float(text) + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])
    grid = torch.empty(c.latent_frames, rpf, 3, dtype=torch.float64)
    grid[:, :, 0] = times[:, None]
    grid[:, :, 1:] = frame[None]
    out[text + K + A :] = grid.reshape(-1, 3)
    return out


def ref_positions(text: int, canvas: Canvas, references: tuple) -> torch.Tensor:
    """The (t, h, w) rotary coordinates [S, 3] (float64) of a ref2va sequence: `text` rows, then each reference in
    order, then the audio and the video.  The references move a rotary clock on from the text: an image takes one
    unit at its own grid; an audio clip its latents, pinned to the target's width ends; a video its soundtrack
    then its frames, both from where the clock is, pinned to and laid on its own grid, and the clock moves on by
    the longer.  The target starts where the clock ends.  MiniMaxH3Ref2VAPrepareLayoutStep."""
    c, ph, pw = canvas, canvas.patch[1], canvas.patch[2]

    def grid(lh: int, lw: int) -> tuple[torch.Tensor, torch.Tensor]:
        sqrt_area = np.sqrt(lh * lw)
        hg, wg = _spatial_grid(lh, ph, sqrt_area), _spatial_grid(lw, pw, sqrt_area)
        return torch.stack([g.reshape(-1) for g in torch.meshgrid(hg, wg, indexing="ij")], dim=-1), wg

    def temporal(frames: int, origin: float) -> torch.Tensor:
        spans = torch.tensor(
            [_FRAME_RESCALE * _FRAMES_PER_LATENT[i % len(_FRAMES_PER_LATENT)] for i in range(frames)],
            dtype=torch.float64,
        )
        return origin + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])

    def audio(steps: list, latents: int, t: float, wg: torch.Tensor) -> None:
        steps.append(
            torch.stack(
                [
                    (t + torch.arange(latents, dtype=torch.float64)).repeat(STEREO),
                    torch.zeros(STEREO * latents, dtype=torch.float64),
                    torch.cat(
                        [
                            torch.full((latents,), float(wg[0]), dtype=torch.float64),
                            torch.full((latents,), float(wg[-1]), dtype=torch.float64),
                        ]
                    ),
                ],
                dim=-1,
            )
        )

    target, target_w = grid(c.latent_height, c.latent_width)
    out = [
        torch.stack(
            [
                torch.arange(text, dtype=torch.float64),
                torch.zeros(text, dtype=torch.float64),
                torch.zeros(text, dtype=torch.float64),
            ],
            dim=-1,
        )
    ]
    clock = float(text)
    for kind, frames, lh, lw, latents in references:
        if kind == "image":
            g, _ = grid(lh, lw)
            out.append(torch.cat([torch.full((len(g), 1), clock, dtype=torch.float64), g], dim=-1))
            clock += 1.0
        elif kind == "audio":
            audio(out, latents, clock, target_w)
            clock += float(latents)
        else:
            g, wg = grid(lh, lw)
            if latents:
                audio(out, latents, clock, wg)
            t = temporal(frames, clock).repeat_interleave(len(g))
            out.append(torch.cat([t[:, None], g.repeat(frames, 1)], dim=-1))
            span = sum(_FRAME_RESCALE * _FRAMES_PER_LATENT[i % len(_FRAMES_PER_LATENT)] for i in range(frames))
            clock += max(float(latents), span)
    audio(out, c.audio_latents, clock, target_w)
    t = temporal(c.latent_frames, clock).repeat_interleave(len(target))
    out.append(torch.cat([t[:, None], target.repeat(c.latent_frames, 1)], dim=-1))
    return torch.cat(out)


#: Which of a step's times a row is at: the video's (its rows and the text's), the audio's, and a visual
#: condition's, held just short of clean (`CONDITION`, or the video's if that is later).
VIDEO_TIME, AUDIO_TIME, CONDITION_TIME, CLEAN_TIME = 0, 1, 2, 3
CONDITION = 0.999
ANCHORS = ("first", "last")
#: ref2va's transformer: H3(model, canvas, name=REF2VA, weights=REF2VA_WEIGHTS).
REF2VA, REF2VA_WEIGHTS = "h3_ref", "transformer_ref"
#: What a ref2va reference is; and how it is described to h3: (kind, latent frames, latent height, latent width,
#: audio latents a channel), an image one latent frame of its own size, a video its frames and its soundtrack's.
KINDS = ("image", "video", "audio")


@dataclass(frozen=True)
class Conditions:
    """What a session asks of h3 beyond its prompt's hidden states: its seed, its canvas (frames, height, width;
    None for the stepper's), its keyframes' anchors in packed order, and the runs of its text that are a vision
    block's rows (start, length), which are modulated as video.  As its cond carries them, a list of ints:
    [seed] or [seed, frames, height, width, keyframes, *anchors, runs, *(start, length)]."""

    seed: int
    canvas: tuple[int, int, int] | None = None
    keyframes: tuple[str, ...] = ()
    vision: tuple[tuple[int, int], ...] = ()
    #: ref2va's references in packed order: (kind, latent frames, latent height, latent width, audio latents).
    references: tuple[tuple[str, int, int, int, int], ...] = ()

    @property
    def tokens(self) -> list[int]:
        if self.canvas is None:
            if self.keyframes or self.vision or self.references:
                raise ValueError("conditions need a canvas")
            return [self.seed]
        return [
            self.seed,
            *self.canvas,
            len(self.keyframes),
            *(ANCHORS.index(a) for a in self.keyframes),
            len(self.vision),
            *(x for run in self.vision for x in run),
            len(self.references),
            *(x for k, *rest in self.references for x in (KINDS.index(k), *rest)),
        ]

    @classmethod
    def parse(cls, tokens: list[int]) -> Conditions:
        seed, *rest = tokens
        if not rest:
            return cls(seed)
        canvas, rest = tuple(rest[:3]), rest[3:]
        k, rest = (rest[0], rest[1:]) if rest else (0, [])
        keyframes, rest = tuple(ANCHORS[a] for a in rest[:k]), rest[k:]
        r, rest = (rest[0], rest[1:]) if rest else (0, [])
        vision, rest = tuple(zip(rest[: 2 * r : 2], rest[1 : 2 * r : 2])), rest[2 * r :]
        n, rest = (rest[0], rest[1:]) if rest else (0, [])
        refs = tuple((KINDS[rest[5 * i]], *rest[5 * i + 1 : 5 * i + 5]) for i in range(n))
        return cls(seed, canvas, keyframes, vision, refs)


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
    """A session's packed sequence, as segments with their rotary coordinates, and this device's run of it: what
    the forward embeds (`pieces`), which modulation row every row takes (`combos`, `which`), and which of the
    session's own latents it steps (`mine`, and every device's count of them, `counts`)."""

    #: The sources a step denoises: the session's own latents.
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
        return cls.fl2va(text, canvas, group=group)

    @classmethod
    def fl2va(
        cls,
        text: int,
        canvas: Canvas,
        keyframes: tuple[str, ...] = (),
        vision=(),
        group: Group = Group(),
        references: tuple = (),
    ) -> Layout:
        """[text | keyframes or references | audio | video]: the text at the video's time, its vision runs modulated
        as video; a frame of condition rows per keyframe, held at the condition's time; or each reference's rows
        (`ref_positions`), the visual ones held there and the audio ones clean; the audio at its own time."""
        segments, at = [], 0
        for start, n in (*vision, (text, 0)):
            if start > at:
                segments.append(Segment("text", at, start - at, TEXT, VIDEO_TIME))
            if n:
                segments.append(Segment("text", start, n, VIDEO, VIDEO_TIME))
            at = start + n
        visual, sounds = [], []  # the condition latents' shapes, (frames, latent height, latent width), and audio rows
        if keyframes:
            segments.append(Segment("cond", 0, len(keyframes) * canvas.rows_per_frame, VIDEO, CONDITION_TIME))
            visual = [(1, canvas.latent_height, canvas.latent_width)] * len(keyframes)
        at = {"cond": 0, "cond_audio": 0}
        for kind, frames, lh, lw, latents in references:
            if latents:
                segments.append(Segment("cond_audio", at["cond_audio"], STEREO * latents, AUDIO, CLEAN_TIME))
                at["cond_audio"] += STEREO * latents
                sounds.append(STEREO * latents)
            if kind != "audio":
                n = frames * (lh // canvas.patch[1]) * (lw // canvas.patch[2])
                segments.append(Segment("cond", at["cond"], n, VIDEO, CONDITION_TIME))
                at["cond"] += n
                visual.append((frames, lh, lw))
        segments += [
            Segment("audio", 0, canvas.audio_rows, AUDIO, AUDIO_TIME),
            Segment("video", 0, canvas.video_rows, VIDEO, VIDEO_TIME),
        ]
        where = ref_positions(text, canvas, references) if references else positions(text, canvas, keyframes)
        layout = cls(canvas, segments, where, group)
        layout.keyframes, layout.references, layout.visual, layout.sounds = keyframes, references, visual, sounds
        return layout

    @property
    def conditions(self) -> int:
        """Rows of visual condition latents the sequence holds: keyframes, image and video references."""
        return sum(s.rows for s in self.segments if s.source == "cond")

    @property
    def audio_conditions(self) -> int:
        """Rows of reference audio the sequence holds, clean."""
        return sum(s.rows for s in self.segments if s.source == "cond_audio")

    def tiles(self, sparsity: float) -> vsa.Tiles:
        """The sequence in VSA's tiles (FastVideo's `[text | cond | audio | video]`): each source's rows a dense
        run (the text's vision runs part of it), then the video's patches, `sparsity` of whose tiles a video query
        skips."""
        runs, video, at = [], None, 0
        for s in self.segments:
            if s.source == "video":
                cv = self.canvas
                video = (
                    at,
                    (cv.latent_frames // cv.patch[0], cv.latent_height // cv.patch[1], cv.latent_width // cv.patch[2]),
                )
            elif runs and runs[-1][2] == s.source and sum(runs[-1][:2]) == at:
                runs[-1][1] += s.rows
            else:
                runs.append([at, s.rows, s.source])
            at += s.rows
        return vsa.Tiles.of([(a, n) for a, n, _ in runs], video, sparsity)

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


def sigmas(positions: int | tuple[float, ...], shift: float) -> torch.Tensor:
    """A modality's sigmas: `positions` from 1 to 0 (the terminal 0 among them), each shifted once, duplicates
    collapsed.  MiniMaxH3Scheduler's grid is `points` evenly spaced positions; a few-step student names its own
    (`Student.positions`).  A step runs from each sigma to the next, at t = 1 - sigma: a forward fewer than the
    positions."""
    base = (
        torch.linspace(1.0, 0.0, positions, dtype=torch.float32)
        if isinstance(positions, int)
        else torch.tensor(positions, dtype=torch.float32)
    )
    return torch.unique_consecutive(shift * base / (1 + (shift - 1) * base))


def euler(
    x: torch.Tensor, v: torch.Tensor, t: torch.Tensor, sigma: torch.Tensor, sigma_next: torch.Tensor
) -> torch.Tensor:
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


#: An element's payload for the vision tower or the VAE, as a kind byte says: b"p", frames (frames, height, width,
#: then RGB uint8 [frames, height, width, 3]); b"s", a sound (channels, samples, then float32 [channels, samples]).
FRAMES, SOUND = struct.Struct("<cIII"), struct.Struct("<cII")


def picture(rgb: np.ndarray) -> bytes:
    """Frames as an element's payload: RGB uint8 [height, width, 3], or [frames, height, width, 3]."""
    rgb = rgb[None] if rgb.ndim == 3 else rgb
    return FRAMES.pack(b"p", *rgb.shape[:3]) + np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()


def sound(wave: np.ndarray) -> bytes:
    """A sound as an element's payload: float32 [channels, samples]."""
    return SOUND.pack(b"s", *wave.shape) + np.ascontiguousarray(wave, dtype=np.float32).tobytes()


def unpack(data: bytes) -> tuple[str, torch.Tensor]:
    """("frames", uint8 [frames, height, width, 3]) or ("sound", float32 [channels, samples])."""
    if data[:1] == b"p":
        _, f, h, w = FRAMES.unpack_from(data)
        return "frames", torch.frombuffer(bytearray(memoryview(data)[FRAMES.size :]), dtype=torch.uint8).view(
            f, h, w, 3
        )
    _, c, n = SOUND.unpack_from(data)
    return "sound", torch.frombuffer(bytearray(memoryview(data)[SOUND.size :]), dtype=torch.float32).view(c, n)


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
            row = SimpleNamespace(tokens=[0] * n, start=0, base=0, pages=pages, sample=False)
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


# ----- the transformer -----------------------------------------------------------------------------------------------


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


# ----- a session ------------------------------------------------------------------------------------------------


def keyframes(images: list, height: int, width: int) -> list[np.ndarray]:
    """Keyframes onto the canvas, as RGB uint8 [height, width, 3]: the first stretched onto it, the one after it
    covering it, cropped to the middle, by MiniMax-H3's own arithmetic (MiniMaxH3KeyframeSetupStep).  A keyframe
    already the canvas' size is as it is."""
    from PIL import Image

    out = []
    for i, image in enumerate(images):
        image = image.convert("RGB")
        if image.size != (width, height):
            if i == 0:
                image = image.resize((width, height), Image.Resampling.LANCZOS)
            else:
                scale = max(width / image.size[0], height / image.size[1])
                size = max(width, round(image.size[0] * scale)), max(height, round(image.size[1] * scale))
                left, top = max(0, (size[0] - width) // 2), max(0, (size[1] - height) // 2)
                image = image.resize(size, Image.Resampling.LANCZOS).crop((left, top, left + width, top + height))
        out.append(np.asarray(image))
    return out


#: ref2va's limits, as its pipeline sets them: images, videos, audio clips, in all.
LIMITS = {"image": 9, "video": 3, "audio": 3, "all": 12}
#: A reference image's short edge; a reference video is read at 2 frames a second for the vision tower.
REFERENCE_EDGE, VIDEO_SAMPLE_FPS = 2048, 2.0


@dataclass
class Reference:
    """A ref2va reference as the models take it (MiniMaxH3Ref2VASetupStep): an image at a 2048 short edge; a
    video at 24 fps, cut to the length being made, on the canvas its own aspect gives; a sound in stereo at the
    audio VAE's rate, cut so.  `pixels`: uint8 [h, w, 3] or [frames, h, w, 3]; `wave`: float32 [2, samples]."""

    kind: str
    pixels: np.ndarray | None = None
    wave: np.ndarray | None = None


def references(given: list, frames: int, geometry: Geometry, rate: int) -> list[Reference]:
    """diffusers' MiniMaxH3ImageReference, MiniMaxH3VideoReference and MiniMaxH3AudioReference, as `Reference`s:
    checked against ref2va's limits and normalized as its setup step normalizes them."""
    from PIL import Image

    kinds = [r.kind for r in given]
    if not given:
        raise ValueError("ref2va needs a reference")
    for kind in KINDS:
        if kinds.count(kind) > LIMITS[kind]:
            raise ValueError(f"MiniMax-H3 takes at most {LIMITS[kind]} {kind} references, not {kinds.count(kind)}")
    if len(kinds) > LIMITS["all"]:
        raise ValueError(f"MiniMax-H3 takes at most {LIMITS['all']} references, not {len(kinds)}")
    if set(kinds) == {"audio"}:
        raise ValueError("an audio reference needs an image or a video beside it")

    def sound(r) -> np.ndarray:
        wave = torch.as_tensor(r.audio).to(torch.float32)[:, : int(frames / FPS * (r.sample_rate or rate))]
        wave = wave.expand(STEREO, -1).contiguous() if wave.shape[0] != STEREO else wave
        if (r.sample_rate or rate) != rate:
            import torchaudio

            wave = torchaudio.transforms.Resample(r.sample_rate, rate)(wave)
        return wave.numpy()

    out = []
    for r in given:
        wave = sound(r) if r.has_audio else None
        if r.kind == "image":
            image = r.image if isinstance(r.image, Image.Image) else Image.fromarray(np.asarray(r.image))
            image = image.convert("RGB")
            w, h = image.size
            if w > 4 * h or h > 4 * w:
                raise ValueError(f"a reference image is within 1:4 and 4:1, not {w}x{h}")
            m, scale = geometry.multiple, REFERENCE_EDGE / min(w, h)
            size = max(m, round(w * scale / m) * m), max(m, round(h * scale / m) * m)
            out.append(
                Reference(
                    "image", np.asarray(image if image.size == size else image.resize(size, Image.Resampling.LANCZOS))
                )
            )
        elif r.kind == "video":
            v = r.frames
            if isinstance(v, list):
                v = np.stack([np.asarray(f.convert("RGB")) for f in v])
            if isinstance(v, torch.Tensor):
                v = v.movedim(-3, -1).cpu().numpy()
            v = np.asarray(v)
            if v.dtype != np.uint8:
                v = (v * 255.0).round().clip(0, 255).astype(np.uint8)
            if r.fps != FPS:
                scale = FPS / r.fps
                slots = np.floor(np.arange(v.shape[0]) * scale + 0.5).astype(np.int64)
                v = np.repeat(v, np.diff(slots, append=math.floor(v.shape[0] * scale + 0.5)), axis=0)
            v = v[:frames]
            h, w = geometry.size(v.shape[2], v.shape[1])
            if v.shape[1:3] != (h, w):
                v = np.stack([np.asarray(Image.fromarray(f).resize((w, h), Image.Resampling.LANCZOS)) for f in v])
            out.append(Reference("video", v, wave))
        else:
            out.append(Reference("audio", wave=wave))
    return out


def sampled(frames: np.ndarray, temporal: int) -> tuple[list[np.ndarray], list[float]]:
    """The frames of a reference video the vision tower sees, read at 2 fps, and the time each merged pair is
    labelled with (MiniMaxH3Ref2VATextEncoderStep._sample_video_condition_frames)."""
    stride, indices, cursor = FPS / VIDEO_SAMPLE_FPS, [], 0.0
    while round(cursor) < frames.shape[0]:
        if not indices or round(cursor) > indices[-1]:
            indices.append(round(cursor))
        cursor += stride
    if len(indices) < temporal:
        raise ValueError(
            f"a reference video is read at 2 fps in pairs: it needs {round((temporal - 1) * stride) + 1} "
            f"frames at 24 fps, not {frames.shape[0]}"
        )
    times = [i / VIDEO_SAMPLE_FPS for i in range(len(indices))]
    times += [times[-1]] * (-len(times) % temporal)
    picked = [frames[i] for i in indices]
    picked += [picked[-1]] * (-len(picked) % temporal)
    return picked, [(times[i] + times[i + temporal - 1]) / 2 for i in range(0, len(times), temporal)]


#: What a reference file is, by its extension; anything else is a video.
PICTURE_FILES, SOUND_FILES = (
    (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"),
    (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"),
)


def reference(path) -> object:
    """A reference file as diffusers' MiniMaxH3*Reference: an image, a sound, or a video and its soundtrack."""
    from diffusers.modular_pipelines.minimax_h3.references import (
        MiniMaxH3AudioReference,
        MiniMaxH3ImageReference,
        MiniMaxH3VideoReference,
    )

    suffix = Path(str(path)).suffix.lower()
    kind = (
        MiniMaxH3ImageReference
        if suffix in PICTURE_FILES
        else MiniMaxH3AudioReference
        if suffix in SOUND_FILES
        else MiniMaxH3VideoReference
    )
    return kind.from_file(str(path))


@dataclass
class Request:
    """One video as the engine runs it: its pipeline, and what `Engine.open` takes with it."""

    pipeline: object
    prompts: dict
    sampling: dict
    conds: dict
    inputs: dict
    canvas: Canvas

    def open(self, engine, **kw) -> int:
        return engine.open(self.pipeline, self.prompts, self.sampling, conds=self.conds, inputs=self.inputs, **kw)


class Requests:
    """What a client asks for, as the engine runs it: a prompt, a duration, a size, a seed and perhaps keyframes,
    resolved and checked by MiniMax-H3's rules and laid out as diffusers lays them out.  Everything it refuses, it
    refuses here, before anything runs."""

    def __init__(self, model: str | Path, largest: Canvas | None = None):
        from ..tokenizer import Tokenizer

        path = loader.resolve(str(model))
        self.geometry = Geometry.load(path)
        self.largest = largest
        self.tokenizer = Tokenizer(path / "tokenizer")
        cfg = _config(path, "text_encoder/config.json")
        self.vision_start, self.vision_end = cfg.get("vision_start_token_id"), cfg.get("vision_end_token_id")
        pp = path / "processor/preprocessor_config.json"
        pp = json.loads(pp.read_text()) if pp.exists() else {}
        self.merged, self.temporal = (
            pp.get("patch_size", 16) * pp.get("merge_size", 2),
            pp.get("temporal_patch_size", 2),
        )
        self.rate = _config(path, "audio_vae/config.json")["sampling_rate"]
        self.hop = math.prod(_config(path, "audio_vae/config.json")["encoder_rates"])

    def make(
        self,
        prompt: str,
        seed: int = 0,
        seconds: float | None = None,
        frames: int | None = None,
        size: tuple[int, int] | None = None,
        image=None,
        last_image=None,
        references: list | None = None,
        draws: int = 1,
    ) -> Request:
        """`size` (height, width) in pixels; by default the first keyframe's aspect, or 16:9.  `seconds` (5 to 15) or
        `frames`; by default 124 frames.  `image` and `last_image`: the first and last keyframes (PIL images), fl2va;
        `references`: diffusers' MiniMaxH3*Reference, in the order they are presented, ref2va.  `draws`: as many
        videos of it, draw i of seed + i, which read the prompt and the media once (`pipeline.h3`)."""
        from .. import pipeline

        if references:
            if image is not None or last_image is not None:
                raise ValueError("a video has keyframes (fl2va) or references (ref2va), not both")
            return self._ref2va(prompt, seed, seconds, frames, size, references, draws)
        anchors = tuple(a for a, k in zip(ANCHORS, (image, last_image)) if k is not None)
        given = [k for k in (image, last_image) if k is not None]
        g = self.geometry
        height, width = size or (g.size(*given[0].size) if given else g.size(16, 9))
        cv = self._canvas(seconds, frames, (height, width))
        ids, vision, pictures, rows, grids = [], [], [], [], []
        for i, rgb in enumerate(keyframes(given, height, width)):
            gh, gw = height // self.merged, width // self.merged
            ids += self.tokenizer.encode(f"<Picture {i + 1}>: ")
            vision.append((len(ids), gh * gw + 2))
            ids += [self.vision_start] + [-1] * (gh * gw) + [self.vision_end]
            pictures.append((("bytes", picture(rgb)), gh * gw))
            rows.append((("bytes", picture(rgb)), cv.rows_per_frame))
            grids += [gh, gw]
        ids += self.tokenizer.encode(prompt)
        conds = self._draws(
            "h3", draws, lambda s: Conditions(s, tuple(cv.tokens), anchors, tuple(vision)).tokens, seed, cv
        )
        if given:
            conds["encoder"] = ("tokens", grids)
        return Request(
            pipeline.h3("fl2va" if given else "t2va", draws=draws),
            {"encoder": ("tokens", ids)},
            {"encoder": {"max_new": 0}},
            conds,
            {"pictures": pictures, "conditions": rows} if given else {},
            cv,
        )

    @staticmethod
    def _draws(transformer: str, draws: int, cond, seed: int, cv: Canvas) -> dict:
        """Each draw's transformer cond, of its own seed, and its decoder's, the canvas."""
        from ..pipeline import draw_names

        out = {}
        for i, d in enumerate(draw_names(draws)):
            out[transformer + d], out["decoder" + d] = ("tokens", cond(seed + i)), ("tokens", cv.tokens)
        return out

    def _canvas(self, seconds, frames, size) -> Canvas:
        g = self.geometry
        cv = g.canvas(g.frames(seconds) if seconds is not None else frames or 124, *(size or g.size(16, 9)))
        if self.largest is not None and cv.page_floats > self.largest.page_floats:
            raise ValueError(
                f"a {cv.frames}-frame {cv.width}x{cv.height} video is larger than the "
                f"{self.largest.frames}-frame {self.largest.width}x{self.largest.height} this serves"
            )
        return cv

    def _ref2va(self, prompt: str, seed: int, seconds, frames, size, given: list, draws: int = 1) -> Request:
        """ref2va's presentation (MiniMaxH3Ref2VATextEncoderStep): a label a reference, numbered by modality ("<Audio
        j>: " before a video's own); an image's vision block; a video's blocks, a merged pair of 2 fps frames each,
        each after its time; then the prompt.  And its conditions, in packed order: a soundtrack's rows before its
        video's, an image one latent frame of its own size, a video cut to 17 n + 5 frames."""
        from .. import pipeline

        g = self.geometry
        cv = self._canvas(seconds, frames, size)
        refs = references(given, cv.frames, g, self.rate)
        ids, vision, pictures, rows, grids, described = [], [], [], [], [], []
        counts = dict.fromkeys(KINDS, 0)

        def block(frames: np.ndarray) -> None:
            gh, gw = frames.shape[-3] // self.merged, frames.shape[-2] // self.merged
            vision.append((len(ids), gh * gw + 2))
            ids.extend([self.vision_start] + [-1] * (gh * gw) + [self.vision_end])
            pictures.append((("bytes", picture(frames)), gh * gw))
            grids.extend([gh, gw])

        for r in refs:
            latents = 0
            if r.wave is not None:
                counts["audio"] += 1
                ids += self.tokenizer.encode(f"<Audio {counts['audio']}>: ")
                latents = -(-r.wave.shape[1] // self.hop)
                rows.append((("bytes", sound(r.wave)), STEREO * latents))
            if r.kind == "image":
                counts["image"] += 1
                ids += self.tokenizer.encode(f"<Picture {counts['image']}>: ")
                block(r.pixels)
                h, w = r.pixels.shape[:2]
                rows.append((("bytes", picture(r.pixels)), (h // g.multiple) * (w // g.multiple)))
                described.append(("image", 1, h // g.spatial, w // g.spatial, 0))
            elif r.kind == "video":
                counts["video"] += 1
                ids += self.tokenizer.encode(f"<Video {counts['video']}>: ")
                picked, times = sampled(r.pixels, self.temporal)
                for i, t in enumerate(times):
                    ids += self.tokenizer.encode(f"<{t:.1f} seconds>")
                    block(np.stack(picked[i * self.temporal : (i + 1) * self.temporal]))
                n = max(1, (r.pixels.shape[0] - g.chunk) // g.clip) * g.clip + g.chunk
                f, (h, w) = (n - g.chunk) // g.clip * g.chunk + 2, r.pixels.shape[1:3]
                rows.append((("bytes", picture(r.pixels[:n])), f * (h // g.multiple) * (w // g.multiple)))
                described.append(("video", f, h // g.spatial, w // g.spatial, latents))
            else:
                described.append(("audio", 0, 0, 0, latents))
        ids += self.tokenizer.encode(prompt)
        conds = self._draws(
            REF2VA,
            draws,
            lambda s: Conditions(s, tuple(cv.tokens), (), tuple(vision), tuple(described)).tokens,
            seed,
            cv,
        )
        conds["encoder"] = ("tokens", grids)
        return Request(
            pipeline.h3("ref2va", draws=draws),
            {"encoder": ("tokens", ids)},
            {"encoder": {"max_new": 0}},
            conds,
            {"pictures": pictures, "conditions": rows},
            cv,
        )


# ----- the decoder ---------------------------------------------------------------------------------------------------


class Conditioner(Stepper):
    """The VAEs' encoders, diffusers' modules moved into the arena (their decoders dropped): a session's keyframes
    or references in, their rows of condition latents out, a page a row, in the order they came.  Frames go
    through the video VAE, a sound through the audio VAE; a row's elements say which.  A whole element a step."""

    def __init__(self, model: str, canvas: Canvas, dtype: torch.dtype = torch.bfloat16, name: str = "conditioner"):
        self.path = loader.resolve(model)
        self.geometry = Geometry.load(self.path)
        self.dtype = dtype
        self.row_width = canvas.row_width
        self.manifest = Manifest(
            name=name, stride=1 << 20, max_num_batched_tokens=1 << 20, max_batch_size=1, emit=self.row_width * 4
        )

    def bind(self, b: Binding) -> None:
        from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio

        self.device = b.device
        self.vae = AutoencoderKLMiniMaxH3.from_pretrained(self.path / "vae", torch_dtype=self.dtype).eval()
        self.audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(
            self.path / "audio_vae", torch_dtype=self.dtype
        ).eval()
        del self.vae.decoder, self.vae.post_quant_conv, self.audio_vae.decoder  # the decoder's
        self.runs = [adopt(self.vae, b.arena), adopt(self.audio_vae, b.arena)]
        self.emit_class = b.emit_class
        self.rows = b.arena.pages(b.emit_class, (self.row_width,), torch.float32)

    def stats(self, vae) -> tuple[torch.Tensor, torch.Tensor]:
        """The mean and std a VAE's latents were normalized by, per channel."""
        return tuple(torch.tensor(vae.config[k], device=self.device) for k in ("latents_mean", "latents_std"))

    @torch.inference_mode()
    def condition(self, frames: torch.Tensor) -> torch.Tensor:
        """Frames' condition latents [1, C, F', h, w], float32: ImageNet-normalized pixels through the video VAE's
        encoder (one frame through the spatial encoder alone, 17 n + 5 into 5 n + 2), its posterior sampled under a
        generator of its own seeded 42, rounded to float16, normalized.  diffusers' encode_vae_condition.  `frames`:
        RGB uint8 [h, w, 3] or [F, h, w, 3]."""
        frames = frames[None] if frames.dim() == 3 else frames
        mean_px, std_px = (torch.tensor(v, device=self.device).view(1, -1, 1, 1, 1) for v in (PIXEL_MEAN, PIXEL_STD))
        x = (frames.to(self.device).permute(3, 0, 1, 2)[None].to(torch.float32).div(255.0) - mean_px) / std_px
        posterior = self.vae.encode(x, return_dict=False)[0]
        z = posterior.sample(generator=torch.Generator().manual_seed(42)).to(torch.float16).float()
        mean, std = self.stats(self.vae)
        return (z - mean.view(1, -1, 1, 1, 1)) / std.view(1, -1, 1, 1, 1)

    @torch.inference_mode()
    def hear(self, wave: torch.Tensor) -> torch.Tensor:
        """A sound's rows of audio latents [2 A, channels], clean: stereo float32 [2, samples] at the audio VAE's
        rate through its encoder, the posterior's mode, normalized per channel, channel-major (diffusers'
        MiniMaxH3Ref2VAReferenceEncoderStep)."""
        posterior = self.audio_vae.encode(wave.to(self.device)[:, None], return_dict=False)[0]
        z = posterior.mode().float().transpose(1, 2)  # [2, A, channels]
        mean, std = self.stats(self.audio_vae)
        return ((z - mean.view(1, 1, -1)) / std.view(1, 1, -1)).reshape(-1, z.shape[-1])

    def step(self, steps: list) -> list:
        """Each element's rows into pages, a row a page: frames' condition latents, patchified as the video's rows
        are; a sound's audio rows, the front of their pages."""
        outs = []
        ppc = self.rows.shape[1]
        for r in steps:
            pages, elems = list(r.emit), []
            for _, n, (_, data) in r.elements:
                kind, x = unpack(data)
                got = patchify(self.condition(x)[0], self.geometry.patch) if kind == "frames" else self.hear(x)
                if got.shape[0] != n:
                    raise ValueError(f"{kind} of {got.shape[0]} rows, not {n}")
                mine, pages = pages[:n], pages[n:]
                idx = torch.tensor(mine, device=self.device)
                self.rows[idx // ppc, idx % ppc] = F.pad(got, (0, self.row_width - got.shape[1]))
                elems.append((("pages", self.emit_class, mine), n))
            outs.append(elems)
        return outs


@dataclass
class Clips:
    """A session's video as it is decoded, a clip a step: its latents, the frames the clip before left to blend
    into, the frames made so far, and the mp4 being written of them."""

    canvas: Canvas
    z: torch.Tensor  # [1, C, frames (padded to whole clips), h, w], the VAE's dtype
    overlap: torch.Tensor | None = None
    made: int = 0
    sound: torch.Tensor | None = None  # [2, samples], the writer's
    writer: object = None
    writes: bool = False  # this device decodes the sound and writes the mp4


class Decoder(Stepper):
    """The VAEs' decoders, diffusers' modules moved into the arena (their encoders dropped): a session's latent
    page in, its mp4 out a clip at a time.  The latents are a position a clip (`Canvas.clips`); each step decodes
    the next clip, blends it into the one before as diffusers' `_decode` does, and hands on the bytes of the mp4
    it completed: the first carry the sound, whole, and the last close the file.  On a group of devices, split by
    tiles, each clip's tiles are shared out over it (`tiled`) and the leader writes the mp4; split by rows, each
    video is a device's own, from its first clip to its last, which writes it."""

    def __init__(
        self,
        model: str,
        canvas: Canvas,
        dtype: torch.dtype = torch.bfloat16,
        name: str = "decoder",
        largest: Canvas | None = None,
        split: str = "tiles",
    ):
        """`canvas` and `largest` as H3's: a session names its canvas in its cond, [frames, height, width], or
        takes `canvas`.  `split`: how a group of devices shares the work, "tiles" or "rows"."""
        self.path = loader.resolve(model)
        self.geometry = Geometry.load(self.path)
        self.canvas, self.largest = canvas, largest or canvas
        self.dtype = dtype
        if split not in ("tiles", "rows"):
            raise ValueError(f"a decoder splits by tiles or by rows, not {split!r}")
        self.split = split
        side = 1 if split == "tiles" else ROWS  # a clip a step, a token to the scheduler
        self.manifest = Manifest(name=name, stride=1, max_num_batched_tokens=side, max_batch_size=side, parallel=split)

    def bind(self, b: Binding) -> None:
        from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio

        self.device = b.device
        self.arena = b.arena
        self.group = b.group
        self.vae = AutoencoderKLMiniMaxH3.from_pretrained(self.path / "vae", torch_dtype=self.dtype).eval()
        self.audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(
            self.path / "audio_vae", torch_dtype=self.dtype
        ).eval()
        del self.vae.encoder, self.vae.quant_conv, self.audio_vae.encoder  # the conditioner's
        self.runs = [adopt(self.vae, b.arena), adopt(self.audio_vae, b.arena)]
        tiled(self.vae, b.group if self.split == "tiles" else Group())
        fuse(self.vae, b.device)
        self.views: dict[int, torch.Tensor] = {}  # page class -> its pages, as latents
        self.owners: dict[tuple[int, int], int] = {}  # split by rows, (session, node) -> the device it is decoded on
        self.videos: dict[tuple[int, int], Clips] = {}  # (session, node) -> its video, until its last clip
        self.warm()

    @torch.inference_mode()
    def warm(self) -> None:
        """A video of zeros decoded and written, every clip and tile of it: the kernels are chosen for every tile's
        shape now, and the encoder opened, not under the first video (whose decoder took 3.79 s, the ones after it
        3.2)."""
        writes = self.group.leader or self.split == "rows"
        video = self.start(torch.zeros(self.canvas.page_floats, device=self.device), self.canvas, writes)
        for i in range(self.canvas.clips):
            frames = self.clip(video, i)
            if frames is not None:  # the writer's
                self.write(video, frames, i)

    def latents(self, element) -> torch.Tensor:
        """The page an element carries, as float32 latents on this device."""
        _, _, (_, cls, (page,)) = element
        if cls not in self.views:
            self.views[cls] = self.arena.pages(cls, (self.largest.page_floats,), torch.float32)
        view = self.views[cls]  # the transformer's arena, perhaps another GPU
        return view[page // view.shape[1], page % view.shape[1]].to(self.device)

    def stats(self, vae) -> tuple[torch.Tensor, torch.Tensor]:
        """The mean and std a VAE's latents were normalized by, per channel."""
        return tuple(torch.tensor(vae.config[k], device=self.device) for k in ("latents_mean", "latents_std"))

    @torch.inference_mode()
    def start(self, page: torch.Tensor, cv: Canvas, writes: bool) -> Clips:
        """A session's video before its first clip: its latents denormalized (diffusers' MiniMaxH3AfterDenoiseStep)
        and padded to whole clips as `_decode` pads them; where it `writes`, its sound decoded, whole, and its mp4
        opened."""
        video_rows, audio_rows = cv.split(page)
        mean, std = self.stats(self.vae)
        z = cv.unpatchify(video_rows)[None] * std.view(-1, 1, 1, 1) + mean.view(-1, 1, 1, 1)
        z = z.to(next(self.vae.post_quant_conv.parameters()).dtype)
        pad = (-(z.shape[2] + self.vae.config.token_drop)) % self.vae.tokens_chunk_size
        if pad:
            z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad, 1, 1)], dim=2)
        video = Clips(cv, z, writes=writes)
        if writes:
            mean, std = self.stats(self.audio_vae)
            a = audio_rows.view(STEREO, cv.audio_latents, cv.audio_channels).transpose(1, 2)  # a batch item a channel
            video.sound = self.audio_vae.decode(a * std.view(-1, 1) + mean.view(-1, 1), return_dict=False)[0].float()[
                :, 0
            ]
            video.writer = Behind(self.open(cv, video.sound))  # x264 a clip behind, beside the next decode
        return video

    @torch.inference_mode()
    def decode(self, page: torch.Tensor, cv: Canvas) -> tuple[torch.Tensor, torch.Tensor]:
        """A latent page as frames [F, H, W, 3] (uint8 RGB) and sound [2, samples] (float32), every clip, no mp4:
        on the leader, what the client's mp4 is made of."""
        video = self.start(page, cv, self.group.leader)
        return torch.cat([self.clip(video, i) for i in range(cv.clips)]), video.sound

    def open(self, cv: Canvas, sound: torch.Tensor):
        """The mp4 a video is written into, its sound in it: a keyframe a clip, so a fragment can end on each."""
        return video.Writer(
            cv.width,
            cv.height,
            FPS,
            sound.clamp(-1, 1).cpu().numpy(),
            self.audio_vae.config.sampling_rate,
            gop=self.vae.tokens_chunk_size * self.vae.temporal_compression_ratio,
        )

    @torch.inference_mode()
    def clip(self, video: Clips, i: int) -> torch.Tensor | None:
        """Clip i of a video decoded and blended into the one before: the frames it finished [f, H, W, 3] (uint8
        RGB), where the video is written; None elsewhere.  `_decode`, a clip at a time: a clip's frames are final but for the
        overlap the next one blends into, and the last clip's take that overlap too."""
        vae, cv = self.vae, video.canvas
        n = vae.tokens_chunk_size
        frames_a_chunk = n * vae.temporal_compression_ratio
        clip = vae._decode_clip(video.z[:, :, i * n : i * n + n + vae.token_overlap])
        done = []
        for j in range(int(vae.config.token_drop > 0) + 1):
            chunk = clip[:, :, j * frames_a_chunk : (j + 1) * frames_a_chunk][:, :, vae.frame_pre_padding :]
            if j == 0:
                if video.overlap is not None:
                    chunk = vae._blend(video.overlap, chunk, vae.frame_overlap, dim=-3)
                done.append(chunk)
            else:
                video.overlap = chunk
        last = i + 1 == cv.clips
        if last and video.overlap is not None:
            done.append(video.overlap)
        pixels = torch.cat(done, dim=2)[0][:, : cv.frames - video.made].float()  # [3, f, H, W]; past the end, padding
        video.made += pixels.shape[1]
        if not video.writes:
            return None
        mean_px, std_px = (torch.tensor(v, device=self.device).view(-1, 1, 1, 1) for v in (PIXEL_MEAN, PIXEL_STD))
        return ((pixels * std_px + mean_px).clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 3, 0)

    @staticmethod
    def write(video: Clips, frames: torch.Tensor, i: int) -> bytes:
        """A clip's frames into the video's mp4, behind the decode: copied to pinned host memory without waiting, and
        written on the video's own thread once the copy is done, while the next clip decodes.  The bytes the clip
        before completed; after the last clip, the rest."""
        if frames.is_cuda:
            host = torch.empty(frames.shape, dtype=frames.dtype, pin_memory=True).copy_(frames, non_blocking=True)
            copied = torch.cuda.Event()
            copied.record()
            data = video.writer.frames(lambda: (copied.synchronize(), host.numpy())[1])
        else:
            data = video.writer.frames(frames.numpy())
        return data + video.writer.close() if i + 1 == video.canvas.clips else data

    def end(self, session: int) -> None:
        for d in (self.videos, self.owners):
            for key in [k for k in d if k[0] == session]:
                del d[key]

    def step(self, steps: list) -> list | None:
        if self.split == "rows":
            return self.step_rows(steps)
        g = self.group
        outs = []
        for r in steps:
            key = r.session, r.node
            if key not in self.videos:
                self.videos[key] = self.start(g.broadcast(self.page(r)), self.cv(r), g.leader)
            video = self.videos[key]
            frames = self.clip(video, r.from_pos)
            if r.from_pos + 1 == video.canvas.clips:
                del self.videos[key]
            outs.append([(("bytes", self.write(video, frames, r.from_pos)), 1)] if g.leader else None)
        return outs if g.leader else None

    def step_rows(self, steps: list) -> list | None:
        """Split by rows: each video a device's own, the least busy one's at its first clip, which every device
        works out alike.  The leader sends a video's page at its first clip; each device decodes and writes the
        clips of its own videos, and the leader gathers what they wrote."""
        g = self.group
        for r in steps:
            key = r.session, r.node
            if key not in self.owners:
                busy = [sum(1 for o in self.owners.values() if o == k) for k in range(g.size)]
                self.owners[key] = min(range(g.size), key=lambda k: (busy[k], k))
                page = g.broadcast(self.page(r))
                if self.owners[key] == g.rank:
                    self.videos[key] = self.start(page, self.cv(r), True)
        wrote = []
        for r in steps:
            key = r.session, r.node
            data = b""
            if self.owners[key] == g.rank:
                video = self.videos[key]
                data = self.write(video, self.clip(video, r.from_pos), r.from_pos)
                if r.from_pos + 1 == video.canvas.clips:
                    del self.videos[key]
            wrote.append(data)
        # What every device wrote of every step (only a step's own device wrote any), gathered on the leader: the
        # lengths first, then the bytes, a device's after the one before's.
        lengths = g.gather(torch.tensor([[len(d) for d in wrote]], device=self.device), [1] * g.size)
        blob = b"".join(wrote)
        mine = (
            torch.frombuffer(bytearray(blob), dtype=torch.uint8).to(self.device)
            if blob
            else torch.empty(0, dtype=torch.uint8, device=self.device)
        )
        totals = lengths.sum(1).tolist() if g.leader else [0] * g.size
        everything = g.gather(mine, totals)
        for r in steps:
            if r.from_pos + 1 == self.cv(r).clips:
                del self.owners[r.session, r.node]
        if not g.leader:
            return None
        lengths, data = lengths.tolist(), everything.cpu().numpy().tobytes()
        at = [sum(totals[:k]) for k in range(g.size)]
        return [
            [
                (
                    (
                        "bytes",
                        b"".join(
                            data[at[k] + sum(lengths[k][:j]) : at[k] + sum(lengths[k][: j + 1])] for k in range(g.size)
                        ),
                    ),
                    1,
                )
            ]
            for j in range(len(steps))
        ]

    def cv(self, r) -> Canvas:
        return self.geometry.canvas(*r.cond[1]) if r.cond else self.canvas

    def page(self, r) -> torch.Tensor:
        """A step's latent page, as the leader reads it; elsewhere a place to receive it."""
        cv = self.cv(r)
        if self.group.leader:
            (element,) = r.elements
            return self.latents(element)[: cv.page_floats]
        return torch.empty(cv.page_floats, dtype=torch.float32, device=self.device)


class FusedAttention:
    """The video VAE's attention (MiniMaxH3VideoAttnProcessor) on cesium's kernels: q, k and v one projection, then
    `qkv_heads`, the DiT's pass that RMS-norms q and k over each head and rotates their first channels, in one read
    and one write.  It rounds where diffusers' processor does (the norms in float32, rounded to the projections'
    dtype; the rotation's products and sums in it), so the frames are the ones it makes; what it saves is the
    float32 copies and the concatenations around them, half a clip's decode on a B200."""

    def __init__(self, attn, device: torch.device):
        a = attn
        self.w = torch.cat([a.to_q.weight, a.to_k.weight, a.to_v.weight])
        self.b = torch.cat([a.to_q.bias, a.to_k.bias, a.to_v.bias])
        self.ones = torch.ones(a.dim_head, dtype=torch.float32, device=self.w.device)
        self.eps = a.norm_q.eps
        self.heads, self.d = a.heads, a.dim_head
        self.qkv_heads = select("qkv_heads", device)

    def __call__(self, attn, hidden_states: torch.Tensor, rotary_emb=None) -> torch.Tensor:
        from torch.nn.attention import sdpa_kernel

        from ..kernels.reference import SDPA

        b, s, _ = hidden_states.shape
        qkv = F.linear(hidden_states, self.w, self.b).view(b * s, -1)
        rope = None
        if rotary_emb is not None:  # [b, s, 1, 2 r]: the angles twice over; the pass takes them once, in the dtype
            r = rotary_emb[0].shape[-1] // 2
            rope = tuple(x[:, :, 0, :r].reshape(b * s, r).to(qkv.dtype) for x in rotary_emb)
        q, k, v = (
            x[0].view(b, s, self.heads, self.d).transpose(1, 2)
            for x in self.qkv_heads(qkv, self.ones, self.ones, self.eps, rope, 1)
        )
        with sdpa_kernel(SDPA, set_priority=True):
            o = F.scaled_dot_product_attention(q, k, v)
        return attn.to_out[0](o.transpose(1, 2).reshape(b, s, self.heads * self.d))


def fuse(vae, device: torch.device) -> None:
    """Every block of the video VAE's decoder on cesium's kernels: its attention on `FusedAttention`, and the rest
    of it (MiniMaxH3VideoTransformerBlock.forward) on the RMS norm and SwiGLU passes, each residual update one
    pass (`scaled_add`).  The residual stream, the norms and the scales stay in float32, as diffusers keeps them.
    (Its GEMMs in MXFP8 were measured and not kept: slower at its shapes, and 32 dB from bfloat16's frames.)"""
    rms_norm, silu_mul, scaled_add = (select(op, device) for op in ("rms_norm", "silu_mul", "scaled_add"))
    for block in vae.decoder.transformer_blocks:
        block.attn.set_processor(FusedAttention(block.attn, device))
        block.forward = _block(block, rms_norm, silu_mul, scaled_add)


def _block(block, rms_norm, silu_mul, scaled_add):
    proj, out, dtype = block.ff.net[0].proj, block.ff.net[2], block.attn.to_q.weight.dtype

    def forward(hidden_states: torch.Tensor, rotary_emb=None) -> torch.Tensor:
        h = scaled_add(
            hidden_states,
            block.attn(rms_norm(hidden_states, block.norm1.weight, block.norm1.eps).to(dtype), rotary_emb),
            block.scale1,
        )
        value, gate = F.linear(
            rms_norm(h, block.norm2.weight, block.norm2.eps).to(dtype), proj.weight, proj.bias
        ).chunk(2, dim=-1)
        return scaled_add(h, out(silu_mul(gate, value)), block.scale2)

    return forward


def tiled(vae, group: Group) -> None:
    """The video VAE's clip decode a row of tiles at a time: diffusers' tile layout and blending, but a row's tiles
    go through the decoder together, as one batch (at 1344x768, 4 rows of 7 tiles of 1,285 tokens each: 4 passes
    of its 36 layers in place of 28).  A tile is decoded in the same batch whatever the group, so the frames are
    the ones one device makes.  On a group of devices each decodes every size-th row and every device gets them
    all back; a clip of fewer rows than devices is decoded whole on each."""

    def batch(tiles: list[torch.Tensor]) -> torch.Tensor:
        return vae.decoder(vae.post_quant_conv(torch.cat(tiles)))

    def decode_clip(z: torch.Tensor) -> torch.Tensor:
        if not vae.use_tiling:
            return vae.decoder(vae.post_quant_conv(z))
        r = vae.spatial_compression_ratio
        ys, heights, y_overlaps = vae._split_tiles(
            z.shape[-2] * r, vae.tile_sample_min_height, vae.tile_sample_min_overlap_height
        )
        xs, widths, x_overlaps = vae._split_tiles(
            z.shape[-1] * r, vae.tile_sample_min_width, vae.tile_sample_min_overlap_width
        )
        rows = [
            [z[..., y // r : (y + h) // r, x // r : (x + w) // r] for x, w in zip(xs, widths)]
            for y, h in zip(ys, heights)
        ]
        if group.size == 1 or len(rows) < group.size:
            decoded = [batch(row) for row in rows]
        else:
            mine = torch.cat([batch(row) for row in rows[group.rank :: group.size]])
            counts = [len(xs) * len(rows[i :: group.size]) for i in range(group.size)]
            every = group.all_gather(mine, counts).split(len(xs))  # rank 0's rows, then rank 1's, ...
            # Row i was the (i // size)-th of rank i % size.
            first = [sum(c // len(xs) for c in counts[:i]) for i in range(group.size)]
            decoded = [every[first[i % group.size] + i // group.size] for i in range(len(rows))]
        return vae._stitch_tiles([list(row.split(1)) for row in decoded], y_overlaps, x_overlaps)

    vae._decode_clip = decode_clip
