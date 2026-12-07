"""MiniCPM-o's backbone: a Qwen3 that reads a second of the world and says a unit of it.

It reads `hear`'s vectors an element at a time (ten a second; a frame's sixty-six before them when a camera is
on), as positions of its own, and then says its unit a token a step: what `layout.Unit` forces, and otherwise
what `layout.decide` draws.  The unit's terminator, `</unit>` and `<unit>` it says itself, so that everything it
has to say of a second is said within the second; at `<unit>` it stops and waits for the next.

On its second output it writes what the speech decoder reads of a unit: for each token of text, the token's
embedding in the decoder's table plus the backbone's own last hidden state at that token, projected and
normalized; and after them the vector that tells the decoder to begin.  One element a unit, written with the
unit's terminator, and said to be the last of its stretch when the turn ends with it.
"""

from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn.functional as F

from ...batch import Sampling
from ...stepper import Binding
from .. import loader
from .layout import SAMPLING, UNIT_TOKENS, UNITS, Tokens, Unit, decide
from .memory import Memory, Piece, Second
from .reader import Reader, Trunk, pages


class Omni(Reader):
    def __init__(
        self,
        model: str,
        dtype: torch.dtype | None = None,
        name: str = "omni",
        hear: str = "hear",
        tokens_per_page: int = 16,
        max_num_batched_tokens: int = 4096,
        max_batch_size: int = 64,
        units: int = UNITS,
        second: int = 76,
        context: int | None = None,
        remember: float = 0.0,
    ):
        """`units`: the seconds of a call the backbone keeps.  A call that runs past them goes on with its prompt,
        who it is and the voice it answers in, and the units of its last `units` seconds: when it is to read a
        second more, the oldest unit goes, and those after it are read as though where it was
        (`sliding_elements`), as the vendor's own loop keeps Realtime-Venus's by moving them there: here they stay
        where they were computed, and what it forgot is hidden from the call's queries.  What it was told between seconds it keeps on top.
        `second`: the most positions a second is to it, a frame's and the ear's.  `context`: positions of the
        call it keeps instead, the latest of them the prompt leaves, each where it was computed
        (`sliding_window`): what another server that keeps positions is held to.  `remember`: seconds of a call it
        remembers past those it keeps, for a question to recall (`memory.Memory`, `recall`); 0, none."""
        self.path = loader.resolve(model)
        c = loader.config(self.path)
        self.hear = hear
        self.tokens = Tokens.of(self.path)
        self.lm = Trunk(
            model,
            name=name,
            dtype=dtype,
            tokens_per_page=tokens_per_page,
            max_num_batched_tokens=max_num_batched_tokens,
            max_batch_size=max_batch_size,
            config={**c, "model_type": "qwen3"},
            prefix="llm.",
        )
        speech = c["tts_config"]
        self.speech_hidden, self.speech_vocab = speech["hidden_size"], speech["num_text_tokens"]
        self.audio_bos = speech["audio_bos_token_id"]
        self.sampling = {**SAMPLING, "eos": [self.tokens.unit]}
        self.wordless = self.tokens.wordless
        self.manifest = self.reads(
            # A unit's text and the vector after it, written with the token that ends them.
            emit=self.speech_hidden * (4 if dtype == torch.float32 else 2),
            emit_extra=UNIT_TOKENS - 2,
            **(
                {"sliding_window": min(context, self.lm.cfg.max_position), "keep_prompt": True}
                if context
                # A unit: `<unit>`, what it read, what it says and `</unit>`.
                else {"sliding_elements": units, "element_context": 1 + second + UNIT_TOKENS + 1}
            ),
        )
        #: Where each session is in the unit it is saying, and the vectors of the unit's text so far.
        self.units: dict[int, Unit] = {}
        self.spoken: dict[int, list[torch.Tensor]] = {}
        #: A voice's reference audio as the backbone reads it in its prompt, [n, hidden], by the voice's name; and
        #: a branch's, the voice's and then what it recalled, by the branch's name (`branch`).
        self.voices: dict[str, torch.Tensor] = {}
        self.remember = remember
        #: What each call remembers, and the second it is reading now: its unit, which second of the call it is,
        #: its tokens so far and its vectors on their way to the host.
        self.memories: dict[int, Memory] = {}
        self.reading: dict[int, Second] = {}
        self.seconds: dict[int, int] = {}
        #: The frame's vectors in a second that has one: `<image>`, the frame's own and `</image>` first.
        self.frame = c.get("query_num", 64) + 2
        #: The branches made (`branch`), and the branch each session is, whose table goes with it.
        self.branches: set[str] = set()
        self.named: dict[int, str] = {}

    def prompt(self, before: list[int], voice: str | None = None, after: tuple[int, ...] = ()) -> tuple[list, tuple]:
        """A call's prompt and cond: the system prompt's tokens, with the voice's reference audio between
        `before` and `after` if it has one, and the `<unit>` the first second follows.  A position of the
        reference audio is a token past the vocabulary: its place in the voice's vectors."""
        v = self.lm.cfg.vocab
        heard = [v + i for i in range(len(self.voices[voice]))] if voice else []
        return [*before, *heard, *after, self.tokens.unit], ("bytes", (voice or "").encode())

    def recall(self, session: int, question: list[int]) -> list[Piece]:
        """What a question, its tokens, recalls of a call (`Memory.recall`): nothing of one that remembers none."""
        memory = self.memories.get(session)
        if memory is None:
            return []
        words = self.lm.w["embed"][torch.tensor(question, device=self.device)]
        return memory.recall(words, self.device)

    def branch(self, prompt: list[int], voice: str | None, pieces: list[Piece]) -> tuple[list, tuple]:
        """A branch's prompt and cond: a call's prompt to its last `<unit>`, what was recalled of the call in the
        order it came, and the `<unit>` the question follows.  A position of what was recalled is a token past the
        vocabulary, as the voice's are: its place in a table of the voice's vectors and the pieces'."""
        v = self.lm.cfg.vocab
        table = [self.voices[voice]] if voice else []
        at = sum(len(t) for t in table)
        tokens = list(prompt[:-1])
        for piece in pieces:
            for t in piece.tokens:
                tokens.append(t if t >= 0 else v + at)
                at += t < 0
            table.append(piece.vectors.float())
        name = f"{voice or ''}@{len(self.branches)}"
        while name in self.branches:
            name += "'"
        self.branches.add(name)
        self.voices[name] = torch.cat(table) if table else torch.empty(0, self.lm.cfg.hidden)
        return [*tokens, self.tokens.unit], ("bytes", name.encode())

    def unbranch(self, cond: tuple) -> None:
        """A branch made and never opened: what it was to read goes."""
        name = cond[1].decode()
        if name in self.branches:
            self.branches.discard(name)
            self.voices.pop(name, None)

    def end(self, session: int) -> None:
        self.units.pop(session, None)
        self.spoken.pop(session, None)
        self.memories.pop(session, None)
        self.reading.pop(session, None)
        self.seconds.pop(session, None)
        if (name := self.named.pop(session, None)) is not None:
            self.voices.pop(name, None)
            self.branches.discard(name)

    def bind(self, b: Binding) -> None:
        lm = self.lm
        hidden, inner = lm.cfg.hidden, self.speech_hidden
        # What the speech decoder reads is made here, of weights that are the decoder's in the checkpoint.
        mine = [
            ("speech.text", (self.speech_vocab, inner)),
            ("speech.w1", (inner, hidden)),
            ("speech.b1", (inner,)),
            ("speech.w2", (inner, inner)),
            ("speech.b2", (inner,)),
        ]
        shapes, targets = lm._shapes, lm._targets
        lm._shapes = lambda: shapes() + mine
        lm._targets = lambda: {
            **targets(),
            "tts.emb_text.weight": lm.w["speech.text"],
            "tts.projector_semantic.linear1.weight": lm.w["speech.w1"],
            "tts.projector_semantic.linear1.bias": lm.w["speech.b1"],
            "tts.projector_semantic.linear2.weight": lm.w["speech.w2"],
            "tts.projector_semantic.linear2.bias": lm.w["speech.b2"],
        }
        lm.bind(b)
        self.emit_class = b.emit_class
        self.said = b.arena.pages(b.emit_class, (inner,), lm.dtype)
        heard = b.arena.named[f"{self.hear}.emit"]
        want = hidden * lm.w["embed"].element_size()
        if b.arena.page_bytes(heard) != want:
            raise ValueError(
                f"{self.hear} emits {b.arena.page_bytes(heard)}-byte pages, the backbone reads {want}-byte ones"
            )
        self.heard = b.arena.pages(heard, (hidden,), lm.dtype)
        self.begin = lm.w["speech.text"][self.audio_bos]
        self.capture(b)

    def _inputs(self, steps: list) -> torch.Tensor:
        """The batch's input vectors [T, hidden]: a token's embedding; where the token is -1, the next of the
        row's pages; where it is past the vocabulary, that position of the row's voice."""
        embed, vocab = self.lm.w["embed"], self.lm.cfg.vocab
        ids = torch.tensor([t for r in steps for t in r.tokens], device=self.device)
        x = embed[ids.clamp(0, vocab - 1)]
        given = ids < 0
        if given.any():
            x[given] = pages(self.heard, [p for r in steps for p in r.embeds]).to(self.device)
        at = 0
        for r in steps:
            rows = [t - vocab for t in r.tokens if t >= vocab]
            if rows:
                name = r.cond[1].decode()
                if name in self.branches:
                    self.named[r.session] = name
                span = ids[at : at + len(r.tokens)]
                x[at : at + len(r.tokens)][span >= vocab] = self.voices[name][rows].to(self.device, self.dtype)
            at += len(r.tokens)
        return x

    def _spoken(self, tokens: list[int], hidden: torch.Tensor) -> torch.Tensor:
        """What the speech decoder reads of tokens of text, from the backbone's last hidden states at them."""
        w = self.lm.w
        h = F.linear(F.relu(F.linear(hidden, w["speech.w1"], w["speech.b1"])), w["speech.w2"], w["speech.b2"])
        return w["speech.text"][torch.tensor(tokens, device=self.device)] + F.normalize(h, p=2, dim=-1)

    def _write(self, vectors: torch.Tensor, emit: list[int]) -> tuple:
        """Vectors [n, inner] as an element of the second output, in the first n of the step's pages."""
        mine = list(emit[: vectors.shape[0]])
        idx = torch.tensor(mine, device=self.said.device)
        ppc = self.said.shape[1]
        self.said[idx // ppc, idx % ppc] = vectors.to(self.said.device, self.dtype)
        return ("pages", self.emit_class, mine), vectors.shape[0]

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        t = self.tokens
        x = self._inputs(steps)
        if self.remember:
            self._read(steps, x)
        logits, hidden, s = self.forward(steps, x)
        outs: list = [None] * len(steps)
        for r in steps:
            if r.cut:  # whoever was listening closed what it was saying: its turn is over, by their wish
                self.units.setdefault(r.session, Unit()).stop()
        if not s.rows:
            return outs
        rows = [steps[i] for i in s.rows]
        units = [self.units.setdefault(r.session, Unit()) for r in rows]
        for r, unit in zip(rows, units):
            if -1 in r.tokens:  # it has read a second of the world: the unit of it begins
                unit.begin()
                self.spoken[r.session] = []
        # A token of text is spoken with the hidden state of the step that read it: this one.
        told = [j for j, (r, u) in enumerate(zip(rows, units)) if len(u.text) > len(self.spoken[r.session])]
        if told:
            for j, v in zip(told, self._spoken([units[j].text[-1] for j in told], hidden[told])):
                self.spoken[rows[j].session].append(v)
        tokens = [u.forced(r.tokens[-1], t) for r, u in zip(rows, units)]
        free = [j for j, token in enumerate(tokens) if token is None]
        if free:
            for j, token in zip(free, decide(logits[free], _rows(s, free), [units[j] for j in free], t)):
                tokens[j] = token
        for i, r, unit, token in zip(s.rows, rows, units, tokens):
            over, turn_over = unit.say(token, t)
            if not over:
                outs[i] = token
                continue
            said, closes = self._said(r, unit, token, turn_over)
            outs[i] = (token, said, closes) if said or closes else token
        if self.remember:
            self._remember(steps, outs)
        return outs

    def _read(self, steps: list, x: torch.Tensor) -> None:
        """What each call read of a second this step, on its way to the host; what it read of a result it was
        told is no second, and is not remembered."""
        at = 0
        for r in steps:
            n = len(r.tokens)
            if -1 in r.tokens and not r.beside:
                second = self.reading.get(r.session)
                if second is None or second.tokens[-1] != -1:
                    k = self.seconds[r.session] = self.seconds.get(r.session, 0) + 1
                    second = self.reading[r.session] = Second(k - 1, float(k), [self.tokens.unit], [], None, slice(0))
                read = x[at : at + n][torch.tensor([tok < 0 for tok in r.tokens], device=x.device)]
                host = torch.empty(read.shape, dtype=read.dtype, pin_memory=x.is_cuda)
                second.vectors.append(host.copy_(read, non_blocking=True))
                second.tokens += [-1] * len(read)
                if x.is_cuda:
                    second.copied = torch.cuda.Event()
                    second.copied.record()
            elif -1 in r.tokens:
                self.reading.pop(r.session, None)
            at += n

    def _remember(self, steps: list, outs: list) -> None:
        """What each call said of the second it is reading: once its unit is whole, it is remembered."""
        for r, out in zip(steps, outs):
            second = self.reading.get(r.session)
            if second is None or out is None:
                continue
            token = out[0] if isinstance(out, tuple) else out
            if token != self.tokens.unit:
                second.tokens.append(token)
                continue
            del self.reading[r.session]
            vectors = torch.cat(second.vectors) if len(second.vectors) > 1 else second.vectors[0]
            n = len(vectors)
            framed = n > self.frame
            second.vectors = vectors
            second.frame = slice(1, self.frame - 1) if framed else None
            second.audio = slice(self.frame if framed else 0, n)
            memory = self.memories.setdefault(r.session, Memory(self.remember))
            memory.add(second)

    def _said(self, r, unit: Unit, token: int, turn_over: bool) -> tuple[list, bool]:
        """The unit's text is whole: what the speech decoder reads of it (`Unit.gives`), and whether its turn of
        speech ends with it."""
        kept, closes = unit.gives(token, turn_over, self.tokens)
        if kept is None:
            return [], closes
        spoken = self.spoken[r.session]
        return [self._write(torch.stack([*(spoken[k] for k in kept), self.begin]), r.emit)], closes


def _rows(s: Sampling, rows: list[int]) -> Sampling:
    """The sampling of some of a batch's sampling rows."""
    return replace(
        s,
        rows=[s.rows[j] for j in rows],
        temperature=s.temperature[rows],
        top_k=s.top_k[rows],
        top_p=s.top_p[rows],
        penalty=s.penalty[rows],
        penalties=[s.penalties[j] for j in rows],
        seen=[s.seen[j] for j in rows],
        whose=tuple(s.whose[j] for j in rows),
    )
