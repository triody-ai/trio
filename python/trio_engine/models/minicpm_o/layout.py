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
#: Seconds of a call the backbone keeps: the units of the latest of them, and what it was told between them.
#: Realtime-Venus's vendor keeps its calls so (`online_context_seconds`, its `use_memory` loop's window).
UNITS = 120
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
    #: What a text the tokenizer decodes leaves out: a unit of nothing but these says no word.
    special: frozenset[int] = frozenset()
    #: What frames a task the backbone hands off, None of a checkpoint that hands nothing off.  Realtime-Venus
    #: says it inside the text (`<delegate>` ... `</delegate>`).  Sage-Interaction's is the action of the unit,
    #: `<|delegate|>`, and the checkpoint has no end token of its own: the unit's terminator closes it.  Either
    #: is said as text and never spoken.  A result the call tells is `<backend>` ... `</backend>` where the
    #: checkpoint has those, and a tool turn where it does not (`tool_turn`).
    delegate: int | None = None
    delegate_end: int | None = None
    backend: int | None = None
    backend_end: int | None = None

    @classmethod
    def of(cls, path: Path) -> Tokens:
        added = json.loads((path / "added_tokens.json").read_text())
        tokenizer = json.loads((path / "tokenizer_config.json").read_text())
        decoder = tokenizer.get("added_tokens_decoder", {})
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
            special=frozenset(int(i) for i, said in decoder.items() if said.get("special")),
            # `<|delegate|>` is the same handoff where the checkpoint spells it as an action token.
            delegate=added.get("<delegate>", added.get("<|delegate|>")),
            delegate_end=added.get("</delegate>"),
            backend=added.get("<backend>"),
            backend_end=added.get("</backend>"),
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
class Tasks:
    """What a call's backbone hands off as it speaks, read a token at a time.

    A task is the text between the handoff and what closes it.  Where the checkpoint has an end token
    (`</delegate>`), that or `<|turn_eos|>` closes it, which is the vendor's harness (`VenusOmniDelegateBridge.feed`):
    what frames a unit (`<|speak|>`, `<|chunk_eos|>`, `<unit>`, `</unit>`) is passed over inside one, any other
    mark of the model's makes it none, and so does a handoff inside one.  Where the handoff is the action of the
    unit and the checkpoint has no end token (`<|delegate|>`), the unit's terminator closes it, and the turn with
    it."""

    t: Tokens
    inside: bool = False
    #: The task it is inside has been made none, and closes with nothing.
    spoilt: bool = False
    #: The text of the task it is inside, so far.
    task: list[int] = field(default_factory=list)

    def read(self, token: int) -> tuple[bool, list[int] | None]:
        """Whether `token` is the call's to hear (no part of a task), and the task it completes, if it does."""
        t = self.t
        if token == t.delegate:
            self.spoilt, self.inside, self.task = self.inside, True, []
            return False, None
        # An end token of its own, or the end of the turn.  With no end token, the unit's terminator: the task
        # is that unit.
        closes = (t.delegate_end, t.turn_eos) if t.delegate_end is not None else (*t.terminators, t.turn_eos)
        if self.inside and token in closes:
            done = self.task if self.task and not self.spoilt else None
            self.inside, self.spoilt, self.task = False, False, []
            # `</delegate>` is not heard.  A terminator and `<|turn_eos|>` are, and are no word (`wordless`).
            return token != t.delegate_end, done
        if token == t.delegate_end:
            return False, None
        if not self.inside:
            return True, None
        if token in (t.speak, t.chunk_eos, t.unit, t.unit_end):
            return True, None
        if token in (t.listen, t.image, t.image_end, t.backend, t.backend_end):
            self.spoilt = True
        else:
            self.task.append(token)
        return False, None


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
    #: A turn of speech is open: the speech decoder was given a unit of it, and its stretch has not closed.
    speaking: bool = False
    #: Inside a task it hands off, as the speech decoder is told (`spoken`): tokens of it are not spoken.
    handing: bool = False
    #: A unit of nothing but a task closed the turn of speech before the turn ended: the unit that ends the turn
    #: has nothing left to close.
    flushed: bool = False

    def stop(self) -> None:
        """Its listener closed what it was saying.  What is left of the unit it is in is said to no one, and
        the turn ends with the unit of the next second it reads, as it would have ended one itself."""
        self.asked_to_stop = self.hushed = True

    def begin(self) -> None:
        """A new unit: the next second the world gave has been read, or a result it was told.  A turn it was
        asked to stop ends with this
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

    def spoken(self, t: Tokens) -> tuple[list[int], bool]:
        """Which of the unit's text the speech decoder reads, by index, and whether a task was in it: none of
        a task's tokens, nor what frames it.  A span left open at the end of a unit goes on in the next, where
        the checkpoint has an end token; one open when the turn ends is let go of.  A handoff with no end token
        is the unit's action (`say`), and the unit closes it.  The vendor's `_convert_results_to_tts_input`, as
        Realtime-Venus has it, for the call's text it filters a second at a time; the action token is the same
        filter, over the payload the unit says after it."""
        if t.delegate is None or not (self.handing or t.delegate in self.text):
            return list(range(len(self.text))), False
        kept = []
        for i, token in enumerate(self.text):
            if token == t.delegate or (t.delegate_end is not None and token == t.delegate_end):
                self.handing = token == t.delegate
            elif not self.handing:
                kept.append(i)
        if t.turn_eos in self.text or t.delegate_end is None:
            self.handing = False
        return kept, True

    def gives(self, token: int, turn_over: bool, t: Tokens) -> tuple[list[int] | None, bool]:
        """The unit's text is whole, ended by `token`: which of it the speech decoder is given, by index, before
        the vector that tells it to begin (None: nothing at all), and whether the turn of speech ends with it.
        Of a unit that only listened it is given nothing; nor of one whose listener wanted no more of it; nor of
        a task (`spoken`).  A unit that was nothing but a task, in a turn of speech, ends that turn: the decoder
        is given the vector alone, says what is left of the turn, and stops; and the unit that then ends the
        model's turn, with no word of its own, has nothing left to close.  The last two are Realtime-Venus's
        `streaming_generate`.  The backbone (`Omni`) and whoever counts what a call was answered with ask this
        one rule."""
        if self.hushed or (token == t.listen and not self.text):
            if t.delegate_end is None:
                self.handing = False
            self.speaking &= not turn_over
            return None, turn_over
        kept, handed = self.spoken(t)
        if handed and not kept:
            flush = self.speaking
            if flush or turn_over:
                self.flushed = flush and not turn_over
            self.speaking = False
            return ([] if flush else None), flush or turn_over
        if turn_over and self.flushed and all(x in t.special for x in self.text):
            self.flushed = self.speaking = False
            return None, True
        self.flushed, self.speaking = False, not turn_over
        return kept, turn_over

    def say(self, token: int, t: Tokens) -> tuple[bool, bool]:
        """`token` is said next.  Whether it ends the unit's text, and, if it does, whether the turn ends with it:
        the last token of text was `<|turn_eos|>`."""
        if token in (t.unit_end, t.unit):
            return False, False
        # `<|delegate|>` is the action, the first token, and is not text: the payload is, and is not spoken.
        if not self.said and t.delegate_end is None and token == t.delegate:
            self.handing = True
        if token in t.terminators:
            self.closing = True
            # No end token of its own: the unit that hands a task off ends the turn, as that checkpoint's loop
            # takes the unit (`end_of_turn`), without a `<|turn_eos|>`.
            if t.delegate_end is None and self.handing:
                self.ended = True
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


def query_of(text: str) -> str:
    """The task in words.  A span that is exactly `{"query": "..."}` is that query, which is the payload the
    action-token checkpoint was trained to say; any other text is itself, as a span between `<delegate>` and
    `</delegate>` is."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return text
    if isinstance(payload, dict) and set(payload) == {"query"} and isinstance(payload["query"], str):
        query = payload["query"].strip()
        return query or text
    return text


def tool_turn(content: str, *, query: str, task_id: str, status: str = "ok") -> str:
    """A result as the action-token checkpoint reads one: the tool turn its training puts in
    `tool_content_before`, and its demo feeds back (`tool_event`).  `<|im_start|>tool`, the JSON, `<|im_end|>`."""
    payload = {
        "type": "delegate_result",
        "task_id": task_id,
        "status": status,
        "query": query,
        "content": content,
    }
    return "<|im_start|>tool\n" + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "<|im_end|>"
