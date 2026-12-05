"""What a Realtime-Venus call remembers past the seconds its backbone keeps, and what a question recalls of it.

The vendor's `memory_adapter` keeps every second the backbone has read, for minutes (`RETENTION`), and a text
question asked of the call recalls some of them: its last few seconds, and those of the rest whose frame its
words best match, each with the audio of the second after it.  It answers on a branch of its own: the call's
system prompt, the seconds recalled in the order they came, and the question.

The vendor keeps a second as the KV the backbone made of it, 144 KiB a position and some eighty positions a
second, on the card.  Here a second is kept as what the backbone read of it and what it said of it: its vectors
(the frame's and the ear's) and its tokens, a twentieth of that, on the host.  A question computes the KV of the
seconds it recalls again, a prompt like any other (`Omni.recall`), and they are the vendor's seconds in the
vendor's order: which they are is the vendor's rule, line for line (`omni_memory/duplex/engine/memory.py`,
`select_from_view`, and `audio_context.py`, `select_audio_neighbours`, of the checkpoint's `memory_adapter`).
What differs is the KV: the vendor's was made where each second was first read, after the seconds before it;
recomputed, each is made after the seconds recalled before it.

The vendor keeps a second past its last few only where its frame differs enough from the one before
(`pcost.py`): the KV of a second is dear.  Its vectors are not, and here every second with a frame is kept.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

#: Seconds of a call it remembers: the vendor's demo's (`use_memory(memory_minutes=40)`).
RETENTION = 40 * 60.0
#: The last seconds a question always recalls, by the frames in them (`recent_visual_frames`).
RECENT_FRAMES = 4
#: Of the seconds before them, how many are ranked by how well their frame matches the question, and how many
#: of those it recalls (`candidate_pool_size`, `history_top_k`).
POOL, TOP = 128, 96
#: Seconds of audio either side of a second recalled for its frame that are recalled with it.
AUDIO_AROUND = 1.0
#: How much of a second's rank is its match, and how much what it adds to those ranked above it.
RELEVANCE = 0.5
#: Seconds scored at once (`retrieval_units_per_batch`): the scores are the same however many, as in the
#: vendor's; it bounds what the device holds at once.
SCORED = 128
#: What a piece of a second's audio alone is numbered from, after every whole unit of its time
#: (`as_assembly_units`).
AUDIO_ONLY = 1_000_000_000


@dataclass
class Second:
    """A second of a call as the backbone read it: when it was whole (`at`, the vendor's media timestamp), its
    unit's tokens (`<unit>`, -1 for each vector read, what was said, `</unit>`), and the vectors in the order the
    -1s are, on the host.  `frame`: where the frame's own vectors are among them; `audio`: where the ear's are."""

    unit: int
    at: float
    tokens: list[int]
    vectors: torch.Tensor
    frame: slice | None
    audio: slice
    descriptor: torch.Tensor | None = None
    #: Made on the device and copied off it without waiting: done once this is.
    copied: torch.cuda.Event | None = None

    def ready(self) -> Second:
        if self.copied is not None:
            self.copied.synchronize()
            self.copied = None
        return self

    @property
    def seen(self) -> torch.Tensor | None:
        return None if self.frame is None else self.vectors[self.frame]


@dataclass(frozen=True)
class Piece:
    """What a question recalls of a second: its whole unit, or the audio of it alone, as positions (`tokens`, -1
    where `vectors` go)."""

    unit: int
    at: float
    tokens: list[int]
    vectors: torch.Tensor


class Memory:
    """One call's seconds: the last `RECENT_FRAMES` with a frame, always recalled, and the rest, for `retention`
    seconds, recalled as a question ranks them."""

    def __init__(self, retention: float = RETENTION):
        self.retention = retention
        self.hot: list[Second] = []
        self.archive: deque[Second] = deque()
        #: The audio of every second, for `AUDIO_AROUND`.
        self.audio: deque[Second] = deque()
        self.lock = threading.Lock()

    def add(self, s: Second) -> None:
        """A second is whole (`OmniLongTermMemory.add_unit`, every second kept past the hot ones)."""
        with self.lock:
            self.hot.append(s)
            self.audio.append(s)
            for _ in range(self._expired()):
                self.archive.append(self.hot.pop(0))
            while self.archive and s.at - self.archive[0].at >= self.retention:
                self.archive.popleft()
            while self.audio and self.audio[0].at <= s.at - self.retention:
                self.audio.popleft()

    def _expired(self) -> int:
        """Seconds at the front of the hot ones that are not among the last `RECENT_FRAMES` frames
        (`_expired_recent_unit_count`)."""
        frames = 0
        for i in range(len(self.hot) - 1, -1, -1):
            frames += self.hot[i].frame is not None
            if frames >= RECENT_FRAMES:
                return i
        first = next((i for i, s in enumerate(self.hot) if s.frame is not None), None)
        return first if first is not None else max(0, len(self.hot) - RECENT_FRAMES)

    def recall(self, question: torch.Tensor, device: torch.device | str = "cpu") -> list[Piece]:
        """What a question recalls, in the order it came: the question's words as the backbone embeds them
        [tokens, hidden] against the frames of the seconds kept."""
        with self.lock:
            history = [s.ready() for s in self.archive if s.frame is not None]
            recent = [s.ready() for s in self.hot]
            audio = [s.ready() for s in self.audio]
        relevance = _relevance(history, question, device)
        ranked = sorted(history, key=lambda s: (-relevance[s.unit], s.unit))[:POOL]
        final = _novelty(ranked, relevance, history)
        chosen = sorted(ranked, key=lambda s: (-final[s.unit], s.unit))[:TOP]
        whole = {s.unit: s for s in (*chosen, *recent)}
        pieces = [Piece(s.unit, s.at, s.tokens, s.vectors) for s in whole.values()]
        # The audio of the seconds about each chosen one, those not recalled whole (`select_audio_neighbours`): a
        # second's audio is of the second before its time, and goes after a whole unit of the same time.
        for s in audio:
            if s.unit not in whole and any(
                s.at > c.at - AUDIO_AROUND and max(0.0, s.at - 1.0) < c.at + AUDIO_AROUND for c in chosen
            ):
                heard = s.vectors[s.audio]
                pieces.append(Piece(AUDIO_ONLY + s.unit, s.at, [-1] * len(heard), heard))
        return sorted(pieces, key=lambda p: (p.at, p.unit))


def descriptor(seen: torch.Tensor) -> torch.Tensor:
    """A frame's vectors normalized, mean-pooled and normalized (`pooled_descriptor`)."""
    tokens = F.normalize(seen.float(), dim=-1, eps=1e-12)
    return F.normalize(tokens.mean(dim=0), dim=-1, eps=1e-12)


def _relevance(seconds: list[Second], question: torch.Tensor, device) -> dict[int, float]:
    """How well each second's frame matches the question: for each of its words the best match among the frame's
    vectors, weighted by how much that word's matches vary over the seconds (`_relevance`, MAD-weighted top-1
    late interaction)."""
    if not seconds:
        return {}
    query = F.normalize(question.float().to(device), dim=-1, eps=1e-12)
    matched = []
    for at in range(0, len(seconds), SCORED):
        seen = [s.seen.to(device) for s in seconds[at : at + SCORED]]
        lengths = [len(v) for v in seen]
        same = len(set(lengths)) == 1
        batch = torch.stack(seen).float() if same else pad_sequence([v.float() for v in seen], batch_first=True)
        batch = F.normalize(batch, dim=-1, eps=1e-12)
        similarities = batch @ query.T
        if not same:
            valid = torch.arange(batch.shape[1], device=device)[None] < torch.tensor(lengths, device=device)[:, None]
            similarities = similarities.masked_fill(~valid[..., None], float("-inf"))
        matched.append(similarities.amax(dim=1))
    match = torch.cat(matched)
    absolute = (match - match.median(dim=0).values).abs()
    weights = absolute.median(dim=0).values
    if float(weights.sum()) <= 1e-12:
        weights = absolute.mean(dim=0)
    if float(weights.sum()) <= 1e-12:
        weights = torch.ones_like(weights)
    values = match @ (weights / weights.sum().clamp_min(1e-12))
    return {s.unit: float(v) for s, v in zip(seconds, values.cpu().tolist())}


def _novelty(pool: list[Second], relevance: dict[int, float], history: list[Second]) -> dict[int, float]:
    """Each ranked second's match, scaled over all, and how unlike it is to those ranked above it
    (`_parallel_novelty_scores`)."""
    if not pool:
        return {}
    scaled = dict(zip((s.unit for s in history), _minmax(torch.tensor([relevance[s.unit] for s in history]))))
    for s in pool:
        if s.descriptor is None:
            s.descriptor = descriptor(s.seen)
    descriptors = torch.stack([s.descriptor.float() for s in pool])
    normalized = torch.stack([scaled[s.unit] for s in pool]).to(descriptors.device)
    similar = (descriptors @ descriptors.T + 1.0).mul(0.5).clamp(0, 1)
    novelty = torch.ones(len(pool), dtype=torch.float32, device=descriptors.device)
    for i in range(1, len(pool)):
        novelty[i] = 1.0 - similar[i, :i].amax()
    combined = RELEVANCE * normalized + (1.0 - RELEVANCE) * novelty
    return {s.unit: float(v) for s, v in zip(pool, combined.cpu().tolist())}


def _minmax(values: torch.Tensor) -> torch.Tensor:
    if values.numel() <= 1:
        return torch.ones_like(values, dtype=torch.float32)
    low, high = values.amin(), values.amax()
    if float((high - low).abs()) <= 1e-12:
        return torch.ones_like(values, dtype=torch.float32)
    return (values - low) / (high - low)
