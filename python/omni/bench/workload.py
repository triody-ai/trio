"""A workload is a file: which sessions, what each is given and when, where it is truncated, and the clock of
every stream it reads (docs/BENCH.md: Workload 是数据).  It has no concept a session lacks."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .ruler import Clock

HERE = Path(__file__).parent / "workloads"
#: The workload a pipeline is measured with when none is named.
DEFAULT = {"llm": "chat", "dit": "image", "orpheus": "speech", "qwen-omni": "spoken-chat", "qwen3-omni": "spoken-chat",
           "personaplex": "call"}


def arrival(stagger: float, within: float, nonce: str, i: int) -> float:
    """When session i opens, seconds into the run: `stagger` after the one before, and a moment of its own in
    `within`, the same for the same nonce."""
    at = int(hashlib.sha256(f"{nonce}/{i}/at".encode()).hexdigest()[:12], 16) / (1 << 48)
    return i * stagger + within * at


@dataclass(frozen=True)
class Session:
    at: float  # when it opens, seconds into the run: arrivals are open-loop, nobody waits for anybody
    input: str
    truncate: float | None  # seconds after it opens


@dataclass(frozen=True)
class Workload:
    name: str
    endpoint: str  # completions | chat | speech | images | realtime
    clocks: dict[str, Clock]
    inputs: tuple[str, ...]
    request: dict
    stagger: float
    within: float  # and at a moment of its own in this long, as callers do who never agreed on one
    truncate: float | None
    audit: float  # the same input sent again may not be faster than this share of the first time
    hash: str
    system: str | None = None
    engine: tuple[tuple[str, str], ...] = ()  # (the engine's name for a stream, the client's), where the suffix does not say

    @classmethod
    def load(cls, name: str) -> Workload:
        path = Path(name) if name.endswith(".json") else HERE / f"{name}.json"
        text = path.read_text()
        d = json.loads(text)
        clocks = {s: Clock(c["start"], c["rate"], tuple(c["tolerance"])) for s, c in d["streams"].items()}
        engine = tuple((c["engine"], s) for s, c in d["streams"].items() if "engine" in c)
        return cls(d["name"], d["endpoint"], clocks, tuple(d["inputs"]), d.get("request", {}), d.get("stagger", 0.0), d.get("within", 0.0),
                   d.get("truncate"), d.get("audit", 0.5), hashlib.sha256(text.encode()).hexdigest()[:16], engine=engine)

    def sessions(self, n: int, nonce: str) -> list[Session]:
        """`n` sessions.  Each one's input opens with a mark no other session of any run has: pages are indexed
        by content, and a prompt seen before would make a second run faster for nothing.  Within a session the
        cache is the engine's to use."""
        mark = lambda i: f"[{hashlib.sha256(f'{nonce}/{i}'.encode()).hexdigest()[:12]}] "  # noqa: E731
        if self.endpoint == "images":  # a class label has no room for a mark, and a seeded image is not cached
            mark = lambda i: ""  # noqa: E731
        return [Session(arrival(self.stagger, self.within, nonce, i), mark(i) + self.inputs[i % len(self.inputs)], self.truncate)
                for i in range(n)]
