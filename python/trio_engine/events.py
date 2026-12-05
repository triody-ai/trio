"""What the engine says of a session, as it happens.

An event is a tuple, as it has always been (`("output", session, "lm.text", position, length, ("tokens", [id]))`
is still what one is equal to, and what it unpacks as), and its places have names: who reads one says
`e.stream` and `e.data`, not `e[2]` and `e[5][1]`.  The scheduler makes them (`PyScheduler.events`).
"""

from __future__ import annotations

from typing import NamedTuple

#: The kinds of event a session goes on after.  Any other is the last it says.
GOES_ON = ("output", "paused", "cut")


class Output(NamedTuple):
    """Positions `pos` to `pos + len` of a stream the client reads."""

    kind: str  # "output"
    session: int
    stream: str  # as the pipeline names it: "node.output"
    pos: int
    len: int
    payload: tuple  # ("tokens", [id, ...]) | ("bytes", b"...") | ("pages", class, [page, ...])

    @property
    def data(self):
        """What the payload carries: the tokens, the bytes, or the pages."""
        return self.payload[-1]


class Paused(NamedTuple):
    """A stream the client reads closed, and the session goes on: a stretch of it is whole (a turn of a call),
    and what its node says next opens it again."""

    kind: str  # "paused"
    session: int
    stream: str


class Cut(NamedTuple):
    """The node that writes `stream` was told, at the step that said its position `pos`, that whoever reads its
    second output wanted no more of the stretch it was in (`Engine.close`, `step.cut`): what it says from `pos`
    on it says knowing, and what it made for that stretch before it knew is dropped."""

    kind: str  # "cut"
    session: int
    stream: str
    pos: int


class Finished(NamedTuple):
    """The session is over, with everything it made handed over."""

    kind: str  # "finished"
    session: int


class Failed(NamedTuple):
    """The session is over, and `reason` says why it could not go on."""

    kind: str  # "failed"
    session: int
    reason: str


class Closed(NamedTuple):
    """A server let go of the session before it was over (`how`: who went away, or why it was cut)."""

    kind: str  # "closed"
    session: int
    how: str
