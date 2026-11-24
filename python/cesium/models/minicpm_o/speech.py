"""MiniCPM-o's speech decoder: a small Llama that reads a unit of the backbone's and says a second of codes.

It reads the backbone's vectors an element at a time (a unit's text, and the vector that says begin), as
positions of its own, and says S3 codes after them, twenty-five to a second: the vendor's
`MiniCPMTTS.generate_chunk`.  Within a turn it says exactly twenty-five of a unit and stops; of the unit a turn
begins with, and of the one it ends with, it may stop sooner, at its end code.  Its stop is nothing said: the
end code is no position of its context, nor is a twenty-sixth code.  When the turn is over (the stretch of its
input ends) the scheduler takes it back to its prompt, which is empty: the next turn starts from nothing.
"""

from __future__ import annotations

import torch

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
        self.manifest = self.reads()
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

    @torch.inference_mode()
    def step(self, steps: list) -> list:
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
        logits = logits.float()
        said = [self.said[r.session] for r in rows]
        recent = [j for j, codes in enumerate(said) if codes]
        if recent:
            # The vendor's penalty: by how often a code is among the last sixteen, towards less likely.
            seen = torch.zeros(len(recent), self.codes, device=self.device)
            for k, j in enumerate(recent):
                last = torch.tensor(said[j][-RECENT:], device=self.device)
                seen[k].scatter_add_(0, last, torch.ones(len(last), device=self.device))
            alpha = PENALTY**seen
            logits[recent] = torch.where(logits[recent] < 0, logits[recent] * alpha, logits[recent] / alpha)
        held = [j for j, r in enumerate(rows) if not self.free[r.session]]
        logits[held, self.eos] = float("-inf")
        for i, r, codes, code in zip(s.rows, rows, said, sample(logits, s).tolist()):
            # A second's worth is said, or its end: nothing more of this unit, and what was drawn is not said.
            if len(codes) == RATE or code == self.eos:
                continue
            codes.append(code)
            outs[i] = code
        return outs
