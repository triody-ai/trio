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

from .conditioner import Conditioner
from .constants import AUDIO, ENCODER_LAYER, FPS, MODALITIES, PIXEL_MEAN, PIXEL_STD, ROWS, STEREO, TEXT, VIDEO
from .decoder import Clips, Decoder, FusedAttention, fuse, tiled
from .encoder import Encoder, Vision, vision_positions
from .geometry import ASPECTS, MAX_PIXELS, SECONDS, SHORT_EDGE, Canvas, Geometry, patchify, positions, ref_positions
from .layout import (
    ANCHORS,
    AUDIO_TIME,
    CLEAN_TIME,
    CONDITION,
    CONDITION_TIME,
    KINDS,
    REF2VA,
    REF2VA_WEIGHTS,
    VIDEO_TIME,
    Conditions,
    Layout,
    Segment,
)
from .payload import FRAMES, SOUND, picture, sound, unpack
from .request import (
    LIMITS,
    PICTURE_FILES,
    REFERENCE_EDGE,
    SOUND_FILES,
    VIDEO_SAMPLE_FPS,
    Reference,
    Request,
    Requests,
    keyframes,
    reference,
    references,
    sampled,
)
from .sampler import euler, sigmas, timestep_embedding
from .transformer import FASTH3, H3, H3Config, Student

__all__ = [
    "ANCHORS",
    "ASPECTS",
    "AUDIO",
    "AUDIO_TIME",
    "CLEAN_TIME",
    "CONDITION",
    "CONDITION_TIME",
    "Canvas",
    "Clips",
    "Conditioner",
    "Conditions",
    "Decoder",
    "ENCODER_LAYER",
    "Encoder",
    "FASTH3",
    "FPS",
    "FRAMES",
    "FusedAttention",
    "Geometry",
    "H3",
    "H3Config",
    "KINDS",
    "LIMITS",
    "Layout",
    "MAX_PIXELS",
    "MODALITIES",
    "PICTURE_FILES",
    "PIXEL_MEAN",
    "PIXEL_STD",
    "REF2VA",
    "REF2VA_WEIGHTS",
    "REFERENCE_EDGE",
    "ROWS",
    "Reference",
    "Request",
    "Requests",
    "SECONDS",
    "SHORT_EDGE",
    "SOUND",
    "SOUND_FILES",
    "STEREO",
    "Segment",
    "Student",
    "TEXT",
    "VIDEO",
    "VIDEO_SAMPLE_FPS",
    "VIDEO_TIME",
    "Vision",
    "euler",
    "fuse",
    "keyframes",
    "patchify",
    "picture",
    "positions",
    "ref_positions",
    "reference",
    "references",
    "sampled",
    "sigmas",
    "sound",
    "tiled",
    "timestep_embedding",
    "unpack",
    "vision_positions",
]
