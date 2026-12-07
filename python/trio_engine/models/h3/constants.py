"""What every part of MiniMax-H3 agrees on: the numbers the checkpoint and the model fix, and how a part of the
checkpoint's config is read."""

from __future__ import annotations

import json
from pathlib import Path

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
