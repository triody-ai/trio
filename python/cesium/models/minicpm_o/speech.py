"""MiniCPM-o's speech decoder: a small Llama that reads a unit of the backbone's and says a second of codes.

It reads the backbone's vectors an element at a time (a unit's text, and the vector that says begin), as
positions of its own, and says S3 codes after them, twenty-five to a second: the vendor's
`MiniCPMTTS.generate_chunk`.  Within a turn it says exactly twenty-five of a unit and stops; of the unit a turn
begins with, and of the one it ends with, it may stop sooner, at its end code.  Its stop is nothing said: the
end code is no position of its context, nor is a twenty-sixth code.  When the turn is over (the stretch of its
input ends) the scheduler takes it back to its prompt, which is empty: the next turn starts from nothing.

A unit's first code is said with the step that reads the unit.  The rest are said `STEPS` to a batch, each the
next one's input on the device: the host is back five times a second of speech, not twenty-five, and a call
that begins to speak joins the others at the next batch.
"""

from __future__ import annotations

import torch

from ...batch import Sampling
from ...kernels.sample import sample
from ...stepper import Binding
from .. import loader
from .reader import Reader, Trunk, pages

#: Codes to a second, which is what a unit is spoken in.
RATE = 25
#: How the vendor's duplex loop samples codes: by temperature alone, with a penalty on repeating one of the last
#: `RECENT` codes of the unit, which is the stepper's own (it is not transformers').
SAMPLING = {"temperature": 0.8, "top_k": 0, "top_p": 1.0, "repetition_penalty": 1.0, "max_new": 1 << 30, "eos": []}
PENALTY, RECENT = 1.05, 16
#: Codes it says in a batch.  More, and a call waits longer for the batch before its own; fewer, and the
#: scheduler and the host are in between more often than the device needs them.
STEPS = 5
#: Positions the rotary table is made for.  A turn is a position a token of text and twenty-five a second.
POSITIONS = 1 << 15


class Codes(Trunk):
    """The decoder's Llama: its embedding is the codes', and its head is over them."""

    head = "head_code.0.parametrizations.weight.original1"

    def _targets(self):
        t = super()._targets()
        t[self.prefix + "emb_code.0.weight"] = t.pop(self.prefix + "model.embed_tokens.weight")
        return t


class Speech(Reader):
    def __init__(
        self,
        model: str,
        dtype: torch.dtype | None = None,
        name: str = "speech",
        omni: str = "omni",
        tokens_per_page: int = 16,
        max_num_batched_tokens: int = 4096,
        max_batch_size: int = 64,
    ):
        self.path = loader.resolve(model)
        c = loader.config(self.path)["tts_config"]
        self.omni = omni
        self.codes = c["num_audio_tokens"]
        self.eos = self.codes - 1
        self.lm = Codes(
            model,
            name=name,
            dtype=dtype,
            tokens_per_page=tokens_per_page,
            max_num_batched_tokens=max_num_batched_tokens,
            max_batch_size=max_batch_size,
            config={
                "model_type": "llama",
                "hidden_size": c["hidden_size"],
                "num_hidden_layers": c["num_hidden_layers"],
                "num_attention_heads": c["num_attention_heads"],
                "num_key_value_heads": c["num_key_value_heads"],
                "intermediate_size": c["intermediate_size"],
                "vocab_size": self.codes,
                "max_position_embeddings": POSITIONS,
            },
            prefix="tts.",
        )
        self.sampling = dict(SAMPLING)
        self.manifest = self.reads(decode_steps=STEPS)
        #: Of the unit each session is speaking: the codes said so far, and whether it may stop before a second's.
        self.said: dict[int, list[int]] = {}
        self.free: dict[int, bool] = {}

    def end(self, session: int) -> None:
        self.said.pop(session, None)
        self.free.pop(session, None)

    def bind(self, b: Binding) -> None:
        lm = self.lm
        lm.bind(b)
        # The head is stored as a direction and a length a code (weight norm): the weight is their product.
        (gain,) = [t for _, t in loader.tensors(self.path, {"tts.head_code.0.parametrizations.weight.original0"})]
        head = lm.w["lm_head"].float()
        lm.w["lm_head"].copy_((gain.to(b.device).float() * head / head.norm(dim=1, keepdim=True)).to(lm.dtype))
        heard = b.arena.named[f"{self.omni}.emit"]
        want = lm.cfg.hidden * lm.w["embed"].element_size()
        if b.arena.page_bytes(heard) != want:
            raise ValueError(
                f"{self.omni} emits {b.arena.page_bytes(heard)}-byte pages, the speech decoder reads {want}-byte ones"
            )
        self.heard = b.arena.pages(heard, (lm.cfg.hidden,), lm.dtype)
        self.capture(b)

    def _inputs(self, steps: list) -> torch.Tensor:
        """The batch's input vectors: the backbone's, for a unit's positions; a code's embedding, for a code."""
        ids = torch.tensor([t for r in steps for t in r.tokens], device=self.device)
        x = self.lm.w["embed"][ids.clamp(min=0)]
        given = ids < 0
        if given.any():
            x[given] = pages(self.heard, [p for r in steps for p in r.embeds]).to(self.device)
        return x

    def _draw(self, logits: torch.Tensor, s, recent: torch.Tensor, held: torch.Tensor) -> torch.Tensor:
        """The code each row draws from its logits [R, codes].  `recent` [R, RECENT]: the codes it said last of
        this unit, -1 where there are none yet; `held` [R]: it may not stop yet."""
        logits = logits.float()
        # The vendor's penalty: by how often a code is among the last sixteen, towards less likely.
        seen = torch.zeros_like(logits).scatter_add_(1, recent.clamp_min(0), (recent >= 0).to(logits.dtype))
        alpha = PENALTY**seen
        logits = torch.where(logits < 0, logits * alpha, logits / alpha)
        logits[:, self.eos] = logits[:, self.eos].masked_fill(held, float("-inf"))
        return sample(logits, s)

    def _unit(self, rows: list) -> tuple[torch.Tensor, torch.Tensor]:
        """Of the unit each row is saying: `recent` and `held`, as `_draw` takes them."""
        said = [self.said[r.session][-RECENT:] for r in rows]
        recent = torch.tensor([[-1] * (RECENT - len(codes)) + codes for codes in said], device=self.device)
        held = torch.tensor([not self.free[r.session] for r in rows], device=self.device)
        return recent.view(len(rows), RECENT), held

    def _say(self, session: int, drawn: list[int]) -> list[int]:
        """What of the codes a row drew, one after another, it says: up to a second's worth, or its end code."""
        codes, kept = self.said[session], []
        for code in drawn:
            if len(codes) == RATE or code == self.eos:
                break
            codes.append(code)
            kept.append(code)
        return kept

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        several = [i for i, r in enumerate(steps) if r.decode_steps > 1]
        if several:
            # The rows in the middle of a unit say several codes; the others, which read one, are a batch apart.
            outs: list = [None] * len(steps)
            for i, out in zip(several, self._several([steps[i] for i in several])):
                outs[i] = out
            rest = [i for i in range(len(steps)) if steps[i].decode_steps == 1]
            for i, out in zip(rest, self.step([steps[i] for i in rest]) if rest else ()):
                outs[i] = out
            return outs
        logits, _, s = self.forward(steps, self._inputs(steps))
        outs: list = [None] * len(steps)
        if not s.rows:
            return outs
        rows = [steps[i] for i in s.rows]
        for r in rows:
            if -1 in r.tokens:
                # A unit begins.  It is the turn's first when the decoder starts from nothing, and its last
                # when the stretch it reads ends with it: of either it may say less than a second.
                self.said[r.session] = []
                self.free[r.session] = r.start == 0 or r.last
        drawn = self._draw(logits, s, *self._unit(rows)).tolist()
        for i, r, code in zip(s.rows, rows, drawn):
            # A second's worth is said, or its end: nothing more of this unit, and what was drawn is not said.
            for said in self._say(r.session, [code]):
                outs[i] = said
        return outs

    def _several(self, steps: list) -> list:
        """A batch of rows in the middle of their units, each asked for as many codes as `decode_steps`: every
        code is drawn on the device and fed back there.  A row answers what it says of them, which is fewer
        than it was asked for where the unit ends among them: that is its stop."""
        assert all(len(r.tokens) == 1 and r.sample for r in steps), "several codes only of a row that is saying"
        B = len(steps)
        s = Sampling.build(steps, self.device)
        recent, held = self._unit(steps)
        embed = self.lm.w["embed"]

        def draw(logits: torch.Tensor) -> torch.Tensor:
            nonlocal recent
            codes = self._draw(logits, s, recent, held)
            recent = torch.cat([recent[:, 1:], codes[:, None]], dim=1)
            return codes

        if self.graphs is not None and self.graphs.fits(steps):
            self.inputs[:B] = self._inputs(steps)

            def replay(outputs: tuple) -> torch.Tensor:
                codes = draw(outputs[0])
                self.inputs[:B] = embed[codes]  # the next replay's inputs
                return codes

            made = self.graphs.run_steps(steps, replay)
        else:
            # Without graphs, a forward a position: each row a position further on, while it has steps left.
            x, made = self._inputs(steps), []
            for j in range(max(r.decode_steps for r in steps)):
                on = [i for i, r in enumerate(steps) if j < r.decode_steps]
                rows = [_Further(steps[i], j) for i in on]
                logits, _, _ = self.forward(rows, x[on])
                codes = torch.zeros(B, dtype=torch.long, device=self.device)
                codes[on] = draw(_all(logits, on, B))[on]
                x = embed[codes]
                made.append(codes)
            made = torch.stack(made)
        return [(self._say(r.session, drawn[: r.decode_steps]), []) for r, drawn in zip(steps, made.t().tolist())]


class _Further:
    """A row `j` positions on in a batch of several steps: what it feeds there is given apart."""

    def __init__(self, row, j: int):
        self._row, self.tokens, self.start = row, [0], row.start + j

    def __getattr__(self, name: str):
        return getattr(self._row, name)


def _all(some: torch.Tensor, rows: list[int], n: int) -> torch.Tensor:
    """`some` [len(rows), ...] as rows of [n, ...], the others zero."""
    out = some.new_zeros(n, *some.shape[1:])
    out[rows] = some
    return out
