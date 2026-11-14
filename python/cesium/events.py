"""What the engine says of a session, as it happens.

An event is a tuple, as it has always been (`("output", session, "lm.text", position, length, ("tokens", [id]))`
is still what one is equal to, and what it unpacks as), and its places have names: who reads one says
`e.stream` and `e.data`, not `e[2]` and `e[5][1]`.  The scheduler makes them (`PyScheduler.events`).
"""

from __future__ import annotations

from typing import NamedTuple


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
