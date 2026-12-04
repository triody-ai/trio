"""A session's packed sequence: what it asks of the transformer beyond its prompt (`Conditions`), and its rows as
segments, each with its modality, its time and its rotary coordinates (`Layout`)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ...group import Group
from .. import vsa
from .constants import AUDIO, STEREO, TEXT, VIDEO
from .geometry import Canvas, positions, ref_positions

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
