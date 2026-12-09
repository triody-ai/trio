"""A request: what a client asks for, resolved and checked by MiniMax-H3's rules and laid out as the engine runs
it: its keyframes set on the canvas, its references normalized, its prompt and its conditions."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .. import loader
from .constants import FPS, STEREO, _config
from .geometry import Canvas, Geometry
from .layout import ANCHORS, KINDS, REF2VA, Conditions
from .payload import picture, sound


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
        from ...tokenizer import Tokenizer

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
        from ... import pipeline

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
        from ...pipeline import draw_names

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
        from ... import pipeline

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
