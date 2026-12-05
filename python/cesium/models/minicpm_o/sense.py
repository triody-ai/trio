"""MiniCPM-o's senses: a second of a call as the backbone reads it, what was seen in it and what was heard.

A call's camera is not a stream of its own.  A frame is of a second, the one it was sent in, and comes with that
second's microphone: a tenth of a second of microphone, as the server gives one at a beat, has a frame after its
samples when the camera sent one since the beat before (`see.frame` makes a frame of an image).  So a second
with a frame and a second without are the same ten positions of one stream, and what is made of the first is
sixty-six vectors more, the frame's before the second's ten, as the vendor's unit has them.  Which second a
frame is of is where it came, and needs no clock of its own; a camera turned on or off is a frame that comes
or does not, and needs no word for it.  A second given two frames is shown the later.

Text a call is told (a task's result, to a model that hands tasks off) comes the same way, and is read after
what was heard in the second: the vendor's unit of audio and then text, whose speak-or-listen is drawn after
the text.  It comes as the backbone's vectors of its tokens (`told`), so that what is read here is a copy.  A
second carries at most `told` of them; what does not fit in one, a result at a time, goes with the next.

After a tenth of microphone, an element holds what came with it, each part a header (`see.HEADER`) and its
bytes: a frame's height and width and its pixels; or 0 and the number of vectors told, and the vectors.

The two networks are the ear's (`hear.py`) and the eye's (`see.py`), each held to the vendor's there.
"""

from __future__ import annotations

from dataclasses import replace

import torch

from ...stepper import Binding
from .hear import RATE, SECOND, Hear
from .see import HEADER, See


class Sense(Hear):
    def __init__(
        self, model: str, dtype: torch.dtype | None = None, name: str = "hear", slots: int = 64, told: int = 0
    ):
        """`slots`: calls it hears at once (`Hear`); as many may be shown a frame in a second.  `told`: vectors
        of text a second may carry beside, 0 for a model that is told nothing."""
        super().__init__(model, dtype, name, slots)
        self.eye = See(model, self.dtype, frames=slots)
        #: The bytes of a tenth of a second of microphone: what a frame comes after.
        self.tenth = 2 * RATE // SECOND
        self.told = told
        self.manifest = replace(self.manifest, emit_beside=self.eye.manifest.stride + told)
        #: The frame each call was shown in the second being read, by session.
        self.shown: dict[int, bytes] = {}
        #: What each call was told and the backbone has not read, a result at a time.
        self.telling: dict[int, list[bytes]] = {}

    def end(self, session: int) -> None:
        super().end(session)
        self.telling.pop(session, None)

    def bind(self, b: Binding) -> None:
        super().bind(b)
        self.eye.bind(b)

    def _microphone(self, r) -> bytes:
        heard = []
        for pos, _, (_, v) in r.elements:
            if pos >= r.to_pos - r.fresh:
                given = bytes(v)
                heard.append(given[: self.tenth])
                at = self.tenth
                while at < len(given):
                    height, width = HEADER.unpack_from(given, at)
                    size = HEADER.size + (height * width * 3 if height else width * self.told_bytes)
                    if height:
                        self.shown[r.session] = given[at : at + size]
                    else:
                        self.telling.setdefault(r.session, []).append(given[at + HEADER.size : at + size])
                    at += size
        return b"".join(heard)

    @property
    def told_bytes(self) -> int:
        """The bytes of a vector told."""
        return self.hidden * torch.empty(0, dtype=self.dtype).element_size()

    def _tell(self, session: int) -> torch.Tensor | None:
        """What of what `session` was told its second carries [n, hidden]: whole results, as many as fit."""
        waiting, took, n = self.telling.get(session, []), [], 0
        while waiting and n + len(waiting[0]) // self.told_bytes <= self.told:
            took.append(waiting.pop(0))
            n += len(took[-1]) // self.told_bytes
        if not took:
            return None
        return torch.frombuffer(bytearray(b"".join(took)), dtype=self.dtype).view(n, -1)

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
            if not outs[i] or (told := self._tell(r.session)) is None:
                continue
            (((kind, cls, read), _),) = outs[i]
            # And beside those, a page for each vector a second may be told: what it was, after what was heard.
            at = len(steps[i].emit) - self.told
            outs[i] = [
                ((kind, cls, list(read) + self._put(steps[i].emit[at : at + len(told)], told)), len(read) + len(told))
            ]
        return outs

    def _put(self, pages, vectors: torch.Tensor) -> list[int]:
        """`vectors` [n, hidden] into `pages`, one each."""
        pages = list(pages)
        idx = torch.tensor(pages, device=self.pages.device)
        self.pages[idx // self.pages.shape[1], idx % self.pages.shape[1]] = vectors.to(self.pages.device)
        return pages
