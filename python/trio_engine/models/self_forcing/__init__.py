"""Self-Forcing (Huang et al., 2025): Wan2.1-T2V-1.3B distilled to make a video a block of three latent frames at a
time, each in four denoising steps over the blocks before it, so that a video plays as it is made.

Three steppers, joined by `trio_engine.pipeline.self_forcing`: the prompt's encoder (`TextEncoder`, umT5-XXL), the
generator (`Generator`, a block a step, a page of KV a block) and the decoder (`VideoDecoder`, Wan's VAE, a block of
frames a step).  A session's prompt is a stream: the generator conditions each block on the newest prompt there
is, so a prompt appended while the video plays steers the blocks after it.
"""

from __future__ import annotations

from .text import Prompts, TextEncoder
from .transformer import (
    ATTENDS,
    BASE,
    CHECKPOINT,
    FPS,
    FRAMES_PER_BLOCK,
    HEIGHT,
    WEIGHTS,
    WIDTH,
    Generator,
    Wan,
    schedule,
)
from .vae import VideoDecoder

__all__ = [
    "ATTENDS",
    "BASE",
    "CHECKPOINT",
    "FPS",
    "FRAMES_PER_BLOCK",
    "HEIGHT",
    "WEIGHTS",
    "WIDTH",
    "Generator",
    "Prompts",
    "TextEncoder",
    "VideoDecoder",
    "Wan",
    "blocks",
    "playing",
    "schedule",
]


def blocks(seconds: float, temporal: int = 4) -> int:
    """The blocks a video of at least `seconds` is: its first block is `temporal` - 1 frames short of the rest (81
    frames, the model's own five seconds, are seven)."""
    whole = FRAMES_PER_BLOCK * temporal
    frames = max(1, round(seconds * FPS))
    return 1 + max(0, -(-(frames - (whole - temporal + 1)) // whole))


def playing(start: float, temporal: int = 4) -> tuple[float, float]:
    """The clock of a video's blocks of frames that starts playing at `start`: (where its clock starts, blocks a
    second).  Block k plays from `start` + (frames before it) / FPS; every block after the first is that many frames
    after the one before, and the first is `temporal` - 1 frames short, so the clock starts those frames before the
    video does and every block after the first is due exactly when it plays."""
    whole = FRAMES_PER_BLOCK * temporal
    return start - (temporal - 1) / FPS, FPS / whole
