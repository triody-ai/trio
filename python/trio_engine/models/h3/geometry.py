"""One video's geometry: what the checkpoint fixes about every video and the rules a canvas is resolved by, its
latents as rows, and where every row of a packed sequence sits in the rotary positions, as diffusers lays them out."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .. import loader
from .constants import FPS, STEREO, _config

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
