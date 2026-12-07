"""MiniCPM-o's senses: a second of a call as the backbone reads it, what was seen in it and what was heard.

A call's camera is not a stream of its own.  A frame is of a second, the one it was sent in, and comes with that
second's microphone: a tenth of a second of microphone, as the server gives one at a beat, has a frame after its
samples when the camera sent one since the beat before (`see.frame` makes a frame of an image).  So a second
with a frame and a second without are the same ten positions of one stream, and what is made of the first is
sixty-six vectors more, the frame's before the second's ten, as the vendor's unit has them.  Which second a
frame is of is where it came, and needs no clock of its own; a camera turned on or off is a frame that comes
or does not, and needs no word for it.  A second given two frames is shown the later.

The two networks are the ear's (`hear.py`) and the eye's (`see.py`), each held to the vendor's there.
"""

from __future__ import annotations

from dataclasses import replace

import torch

from ...stepper import Binding
from .hear import RATE, SECOND, Hear
from .see import See


class Sense(Hear):
    def __init__(self, model: str, dtype: torch.dtype | None = None, name: str = "hear", slots: int = 64):
        """`slots`: calls it hears at once (`Hear`); as many may be shown a frame in a second."""
        super().__init__(model, dtype, name, slots)
        self.eye = See(model, self.dtype, frames=slots)
        #: The bytes of a tenth of a second of microphone: what a frame comes after.
        self.tenth = 2 * RATE // SECOND
        self.manifest = replace(self.manifest, emit_beside=self.eye.manifest.stride)
        #: The frame each call was shown in the second being read, by session.
        self.shown: dict[int, bytes] = {}

    def bind(self, b: Binding) -> None:
        super().bind(b)
        self.eye.bind(b)

    def _microphone(self, r) -> bytes:
        heard = []
        for pos, _, (_, v) in r.elements:
            if pos >= r.to_pos - r.fresh:
                given = bytes(v)
                heard.append(given[: self.tenth])
                if len(given) > self.tenth:
                    self.shown[r.session] = given[self.tenth :]
        return b"".join(heard)

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        self.shown.clear()
        outs = super().step(steps)
        rows = [i for i, r in enumerate(steps) if outs[i] and r.session in self.shown]
        if not rows:
            return outs
        seen = self.eye.vectors([self.shown[steps[i].session] for i in rows])
        n = seen.shape[1]
        for i, vectors in zip(rows, seen):
            (((kind, cls, heard), _),) = outs[i]
            # The step was given a page a position and those a frame is: the frame's, before what was heard.
            pages = list(steps[i].emit[len(heard) : len(heard) + n])
            idx = torch.tensor(pages, device=self.pages.device)
            self.pages[idx // self.pages.shape[1], idx % self.pages.shape[1]] = vectors.to(self.pages.device)
            outs[i] = [((kind, cls, pages + list(heard)), n + len(heard))]
        return outs
