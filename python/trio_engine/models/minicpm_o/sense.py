"""MiniCPM-o's senses: a second of a call as the backbone reads it, what was seen in it and what was heard.

A call's camera is not a stream of its own.  A frame is of a second, the one it was sent in, and comes with that
second's microphone: a tenth of a second of microphone, as the server gives one at a beat, has a frame after its
samples when the camera sent one since the beat before (`see.frame` makes a frame of an image).  So a second
with a frame and a second without are the same ten positions of one stream, and what is made of the first is
sixty-six vectors more, the frame's before the second's ten, as the vendor's unit has them.  Which second a
frame is of is where it came, and needs no clock of its own; a camera turned on or off is a frame that comes
or does not, and needs no word for it.  A second given two frames is shown the later.

Text a call is told (a task's result, to a model that hands tasks off) is not of a second.  It is a stream of
its own beside the microphone, an element a result, and is read as soon as it comes, between two seconds: the
vendor's unit of text alone, whose speak-or-listen is drawn after it.  A result comes as the backbone's vectors
of its tokens, at most `told` of them, so that what is read here is a copy; a step that takes one and a second
of microphone together makes the result's unit first, since it came before that second was whole.

After a tenth of microphone, an element holds what came with it: a frame, if one did, a header (`see.HEADER`,
its height and width) and its pixels.

The two networks are the ear's (`hear.py`) and the eye's (`see.py`), each held to the vendor's there.
"""

from __future__ import annotations

from dataclasses import replace

import torch

from ...stepper import Binding
from .hear import RATE, SECOND, Hear
from .see import See


class Sense(Hear):
    def __init__(
        self, model: str, dtype: torch.dtype | None = None, name: str = "hear", slots: int = 64, told: int = 0
    ):
        """`slots`: calls it hears at once (`Hear`); as many may be shown a frame in a second.  `told`: the
        most vectors of text a result is, 0 for a model that is told nothing."""
        super().__init__(model, dtype, name, slots)
        self.eye = See(model, self.dtype, frames=slots)
        #: The bytes of a tenth of a second of microphone: what a frame comes after.
        self.tenth = 2 * RATE // SECOND
        self.told = told
        self.manifest = replace(self.manifest, emit_beside=self.eye.manifest.stride + told)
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
        if rows:
            seen = self.eye.vectors([self.shown[steps[i].session] for i in rows])
            n = seen.shape[1]
            for i, vectors in zip(rows, seen):
                (((kind, cls, heard), _),) = outs[i]
                # The step was given a page a position and those a frame is: the frame's, before what was heard.
                pages = self._put(steps[i].emit[len(heard) : len(heard) + n], vectors)
                outs[i] = [((kind, cls, pages + list(heard)), n + len(heard))]
        for i, r in enumerate(steps):
            if not r.beside:
                continue
            ((_, _, (_, told)),) = r.beside
            vectors = torch.frombuffer(bytearray(told), dtype=self.dtype).view(-1, self.hidden)
            # A result is a unit of its own, read before the second the step also took: it came first.
            at = len(r.emit) - self.told
            pages = self._put(r.emit[at : at + len(vectors)], vectors)
            outs[i] = [(("pages", self.emit_class, pages), len(pages)), *outs[i]]
        return outs

    def _put(self, pages, vectors: torch.Tensor) -> list[int]:
        """`vectors` [n, hidden] into `pages`, one each."""
        pages = list(pages)
        idx = torch.tensor(pages, device=self.pages.device)
        self.pages[idx // self.pages.shape[1], idx % self.pages.shape[1]] = vectors.to(self.pages.device)
        return pages
