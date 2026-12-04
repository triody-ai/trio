"""The prompt's encoder: umT5-XXL's encoder, as Wan is conditioned on it.  A prompt in, an element of its tokens;
a page of its hidden states out, `text_len` rows of them, the rows past the prompt zero."""

from __future__ import annotations

import html
import json
import re

import torch

from ...stepper import Binding, Manifest, Stepper
from .. import loader
from ..snac import adopt
from .transformer import BASE


def clean(text: str) -> str:
    """A prompt as Wan's tokenizer wrapper cleans it ("whitespace"): mojibake mended, entities undone, one space
    between words."""
    import ftfy

    text = html.unescape(html.unescape(ftfy.fix_text(text))).strip()
    return re.sub(r"\s+", " ", text).strip()


class Prompts:
    """Prompts into the encoder's tokens: cleaned, then the tokenizer's ids and its end, cut at `text_len`."""

    def __init__(self, base: str = BASE, text_len: int = 512):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(loader.resolve(base) / "tokenizer")
        self.text_len = text_len

    def __call__(self, text: str) -> list[int]:
        ids = self.tokenizer(clean(text), truncation=True, max_length=self.text_len).input_ids
        if not ids:
            raise ValueError("a prompt needs words")
        return ids


class TextEncoder(Stepper):
    """umT5-XXL's encoder over a session's prompts, a prompt a step: a window of one element."""

    def __init__(
        self,
        base: str = BASE,
        dtype: torch.dtype | None = None,
        max_batch_size: int = 8,
        text_len: int = 512,
        name: str = "umt5",
    ):
        self.path = loader.resolve(base) / "text_encoder"
        self.width = json.loads((self.path / "config.json").read_text())["d_model"]
        self.text_len = text_len
        self.dtype = dtype
        self.manifest = Manifest(
            name=name,
            stride=1,
            max_num_batched_tokens=max_batch_size,
            max_batch_size=max_batch_size,
            emit=text_len * self.width * (dtype or torch.bfloat16).itemsize,
        )

    def bind(self, b: Binding) -> None:
        from transformers import UMT5EncoderModel

        self.device, self.binding = b.device, b
        if self.dtype is None:
            self.dtype = torch.float32 if b.device.type == "cpu" else torch.bfloat16
        self.model = UMT5EncoderModel.from_pretrained(self.path, torch_dtype=self.dtype).eval()
        self.run = adopt(self.model, b.arena)
        self.view = b.arena.pages(b.emit_class, (self.text_len, self.width), self.dtype)

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        # A step with no prompt is the last of a closed stream's, which has nothing to flush.
        given = [r for r in steps if r.elements]
        if len(given) < len(steps):
            outs = iter(self.step(given) if given else [])
            return [next(outs) if r.elements else [] for r in steps]
        prompts = [r.elements[-1][2][1][: self.text_len] for r in steps]
        # Every prompt is run at the full length, as the vendor's loop runs it: padded to the longest of the
        # batch, a prompt's states in bf16 were 2.6% to 4% apart with what was encoded beside it.
        n = self.text_len
        ids = torch.zeros(len(steps), n, dtype=torch.int64)
        mask = torch.zeros(len(steps), n, dtype=torch.int64)
        for i, p in enumerate(prompts):
            ids[i, : len(p)] = torch.tensor(p)
            mask[i, : len(p)] = 1
        hidden = self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device)).last_hidden_state
        pages = torch.tensor([r.emit[0] for r in steps], device=self.view.device)
        ppc = self.view.shape[1]
        out = torch.zeros(len(steps), self.text_len, self.width, device=self.view.device, dtype=self.dtype)
        for i, p in enumerate(prompts):
            out[i, : len(p)] = hidden[i, : len(p)]
        self.view[pages // ppc, pages % ppc] = out
        return [[(("pages", self.binding.emit_class, [r.emit[0]]), 1)] for r in steps]
