"""A unit: what MiniCPM-o's backbone reads and says of one second of a call.

    <unit> [<image> 64 vectors </image>] [10 vectors of audio] control [text ...] terminator </unit>

The world's second comes first, as vectors.  Then the backbone says a control token (`<|speak|>` or
`<|listen|>`), and, speaking, up to eighteen tokens of text and a terminator.  `<|listen|>` is a terminator
that says nothing; a turn of speech runs over as many units as it takes and ends with `<|turn_eos|>`, the
last token of text of its last unit.  This file is the tokens' names, the rules by which the backbone says a
unit (`Unit`), and how it draws a token (`decide`): the vendor's `MiniCPMODuplex.streaming_generate` and
`StreamDecoder.decode`, each as data and a function.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import torch

from ...batch import Sampling

#: Tokens the backbone says of a unit at most, its control token and its terminator among them: the vendor's
#: `max_new_speak_tokens_per_chunk`.  The last of them is `<|chunk_eos|>` whatever the model would have said.
UNIT_TOKENS = 20
#: The backbone's sampling as the vendor's duplex loop has it; the penalty is over the last `RECENT` it drew.
SAMPLING = {"temperature": 0.7, "top_k": 100, "top_p": 0.8, "repetition_penalty": 1.05, "max_new": 1 << 30}
RECENT = 512


@dataclass(frozen=True)
class Tokens:
    """The tokens that frame a unit, by what they are, as the checkpoint's tokenizer numbers them."""

    unit: int
    unit_end: int
    image: int
    image_end: int
    listen: int
    speak: int
    tts_bos: int
    chunk_eos: int
    chunk_tts_eos: int
    turn_eos: int
    #: Never drawn: `<|tts_pad|>`, and what the tokenizer says is not speech (punctuation a voice cannot say).
    banned: tuple[int, ...] = ()

    @classmethod
    def of(cls, path: Path) -> Tokens:
        added = json.loads((path / "added_tokens.json").read_text())
        tokenizer = json.loads((path / "tokenizer_config.json").read_text())
        return cls(
            unit=added["<unit>"],
            unit_end=added["</unit>"],
            image=added["<image>"],
            image_end=added["</image>"],
            listen=added["<|listen|>"],
            speak=added["<|speak|>"],
            tts_bos=added["<|tts_bos|>"],
            chunk_eos=added["<|chunk_eos|>"],
            chunk_tts_eos=added["<|chunk_tts_eos|>"],
            turn_eos=added["<|turn_eos|>"],
            banned=(added["<|tts_pad|>"], *tokenizer.get("bad_token_ids", ())),
        )

    @property
    def terminators(self) -> tuple[int, int, int]:
        """What ends the text of a unit."""
        return self.listen, self.chunk_eos, self.chunk_tts_eos

    @property
    def wordless(self) -> frozenset[int]:
        """What the backbone says that is no word of its answer: a transcript leaves these out."""
        return frozenset(
            (*self.terminators, self.unit, self.unit_end, self.speak, self.tts_bos, self.turn_eos, self.image)
        )


@dataclass
class Unit:
    """Where a session's backbone is in the unit it is saying, and what of the call the rules need."""

    #: Tokens said of this unit so far, before its terminator.
    said: int = 0
    #: The turn is over: nothing was said since `<|turn_eos|>`, or nothing ever.  Only then may it listen.
    ended: bool = True
    #: The text of this unit that is spoken: every token said after the first, in order.
    text: list[int] = field(default_factory=list)
    #: What follows the terminator is not the model's to choose: `</unit>`, then `<unit>`, which it waits at.
    closing: bool = False
    #: The tokens it drew last, for the penalty on repeating them.
    recent: deque = field(default_factory=lambda: deque(maxlen=RECENT))
    #: Whoever was listening closed what it was saying (`step.cut`), and it has not begun a unit since.
    asked_to_stop: bool = False
    #: This unit is the one it stops with: it says the turn is over, and listens.
    stopping: bool = False
    #: Nothing of this unit is spoken: it was being said when its listener wanted no more.
    hushed: bool = False

    def stop(self) -> None:
        """Its listener closed what it was saying.  What is left of the unit it is in is said to no one, and
        the turn ends with the unit of the next second it reads, as it would have ended one itself."""
        self.asked_to_stop = self.hushed = True

    def begin(self) -> None:
        """A new unit: the world's next second has been read.  A turn it was asked to stop ends with this
        unit; asked while it was listening, there is nothing to stop."""
        self.said, self.text, self.closing, self.hushed = 0, [], False, False
        self.stopping, self.asked_to_stop = self.asked_to_stop and not self.ended, False

    def forced(self, fed: int, t: Tokens) -> int | None:
        """The token that follows `fed` whatever the logits say, if one does."""
        if self.closing:
            return t.unit if fed == t.unit_end else t.unit_end
        if self.stopping:
            # As the model ends a turn of its own accord: `<|turn_eos|>`, and then it may listen.
            return t.listen if self.said else t.turn_eos
        if self.said == UNIT_TOKENS - 1:
            return t.chunk_eos
        return None

    def say(self, token: int, t: Tokens) -> tuple[bool, bool]:
        """`token` is said next.  Whether it ends the unit's text, and, if it does, whether the turn ends with it:
        the last token of text was `<|turn_eos|>`."""
        if token in (t.unit_end, t.unit):
            return False, False
        if token in t.terminators:
            self.closing = True
            return True, self.ended and self.said > 0
        self.ended = token == t.turn_eos
        if self.said:
            self.text.append(token)
        self.said += 1
        return False, False


def decide(logits: torch.Tensor, s: Sampling, units: list[Unit], t: Tokens) -> list[int]:
    """The token each row draws from its logits [R, V], the vendor's way.

    First one draw from what the model said, untouched: if it is `<|chunk_eos|>` the model has chosen to stop,
    and stops.  Otherwise that token and the banned ones are out, what the row drew lately is penalized (divided,
    whatever its sign: the vendor's penalty is not transformers'), and the row draws again by its temperature,
    top-k and top-p.  A row that may not listen yet (its turn is not over) and draws `<|listen|>` says
    `<|tts_bos|>`.  A row with temperature 0 takes the largest both times.
    """
    R, V = logits.shape
    x = logits.float()
    greedy = s.temperature <= 0
    if s.all_greedy:
        first = x.argmax(dim=-1)
    else:
        cdf = x.softmax(dim=-1).double().cumsum(dim=-1)
        draw = (cdf < s.uniform(x.device)[:, None] * cdf[:, -1:]).sum(dim=-1).clamp_max(V - 1)
        first = torch.where(greedy, x.argmax(dim=-1), draw)
    stop = first == t.chunk_eos

    x = x.clone()
    # Nor are the two that frame a unit the model's to say inside one: `<unit>` is where the backbone waits.
    x[:, [*t.banned, t.chunk_eos, t.unit, t.unit_end]] = float("-inf")
    rows = [i for i, u in enumerate(units) if u.recent and s.penalties[i] != 1.0]
    if rows:
        seen = [sorted(set(units[i].recent)) for i in rows]
        width = max(map(len, seen))
        idx = torch.tensor([ids + [ids[0]] * (width - len(ids)) for ids in seen], device=x.device)
        sub = x[rows]
        sub.scatter_(1, idx, sub.gather(1, idx) / s.penalty[rows][:, None])
        x[rows] = sub
    second = x.argmax(dim=-1)
    if not s.all_greedy:
        y = x / s.temperature.clamp_min(1e-5)[:, None]
        if s.any_top_k:
            k = torch.where(s.top_k > 0, s.top_k, V).clamp_max(V)
            kth = y.topk(s.max_top_k, dim=-1).values.gather(1, (k - 1)[:, None])
            y = y.masked_fill(y < kth, float("-inf"))
        if s.any_top_p:
            # The token that takes the mass past top_p is kept, as the vendor keeps it.
            sorted_y, order = y.sort(dim=-1, descending=True)
            probs = sorted_y.softmax(dim=-1)
            sorted_y = sorted_y.masked_fill(probs.cumsum(dim=-1) - probs > s.top_p[:, None], float("-inf"))
            y = torch.full_like(y, float("-inf")).scatter(1, order, sorted_y)
        cdf = y.softmax(dim=-1).double().cumsum(dim=-1)
        draw = (cdf < s.uniform(y.device)[:, None] * cdf[:, -1:]).sum(dim=-1).clamp_max(V - 1)
        second = torch.where(greedy, second, draw)

    out = []
    for unit, stopped, token in zip(units, stop.tolist(), second.tolist()):
        if stopped:
            out.append(t.chunk_eos)
            continue
        unit.recent.append(token)
        out.append(t.tts_bos if token == t.listen and not unit.ended else token)
    return out
