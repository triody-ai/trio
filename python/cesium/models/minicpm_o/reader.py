"""A decoder that reads a stream an element at a time, its inputs always given as vectors.

Both of MiniCPM-o's decoders are one: the backbone reads a second of the world and says a unit, the speech
decoder reads a unit and says a second of codes.  What they share is here: the Llama underneath, a batch's
logits and last hidden states from a captured graph (one for a batch of single positions, one for a batch of
chunks) or eagerly, and the manifest that tells the scheduler so.
"""

from __future__ import annotations

from dataclasses import replace

import torch

from ...batch import ArBatch, Sampling
from ...graph import PREFILL_BUCKETS, DecodeGraphs, PrefillGraphs, position_rows
from ...stepper import Binding, Manifest, Stepper
from ..llama import Llama


class Trunk(Llama):
    """The Llama itself.  Its inputs are given as vectors, and its graphs are its reader's."""

    use_graphs = False


class Reader(Stepper):
    #: The Llama underneath; a subclass makes it, and its manifest with `reads`.
    lm: Trunk

    def reads(self, **more) -> Manifest:
        """The manifest of a node that takes an element whole, says its piece and waits (`per_element` 0), over
        `lm`: an element of every session comes at once, as a chunk each, and they run as one batch, a
        captured graph; so does a batch of single positions."""
        m = self.lm.manifest
        return replace(
            m,
            per_element=0,
            chunk_rows=m.max_batch_size,
            chunk_tokens=tuple(b for b in PREFILL_BUCKETS if b <= m.max_num_batched_tokens),
            position_rows=position_rows(m.max_batch_size),
            **more,
        )

    def capture(self, b: Binding) -> None:
        """After `lm` is bound: the static inputs of a batch of single positions, and on CUDA the graphs."""
        lm = self.lm
        self.device, self.dtype = b.device, lm.dtype
        self.graphs = self.prefill = None
        rows = self.manifest.position_rows[-1]
        self.inputs = torch.zeros(rows, lm.cfg.hidden, dtype=self.dtype, device=b.device)
        if b.device.type != "cuda":
            return
        scratch = b.arena.core.alloc(b.kv_class, 1)[0]
        max_pages = min(-(-lm.cfg.max_position // lm.tpp), 8192)
        self.graphs = DecodeGraphs(self._decode, b.device, rows, max_pages, lm.tpp, lm.ppc, scratch)
        self.graphs.capture()
        self.prefill = PrefillGraphs(
            self._prompt,
            b.device,
            self.manifest.chunk_rows,
            self.manifest.max_num_batched_tokens,
            max_pages,
            lm.tpp,
            lm.ppc,
            scratch,
            hidden=lm.cfg.hidden,
            dtype=self.dtype,
        )
        self.prefill.capture()

    def _decode(self, batch: ArBatch):
        """What the decode graphs capture: a position a row, its logits and its last hidden state."""
        return self.lm.forward(batch, hidden=True, embeds=self.inputs[: batch.input_ids.shape[0]])

    def _prompt(self, batch: ArBatch, embeds: torch.Tensor):
        """What the prefill graphs capture: the sampling rows' logits and last hidden states."""
        logits, hidden = self.lm.forward(batch, hidden=True, embeds=embeds)
        return logits, hidden[batch.logits_idx]

    def forward(self, steps: list, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, Sampling]:
        """The sampling rows' logits and last hidden states over the batch's input vectors `x` [T, hidden], and
        their sampling."""
        single = all(len(r.tokens) == 1 and r.sample for r in steps)
        if self.graphs is not None and single and self.graphs.fits(steps):
            self.inputs[: len(steps)] = x
            logits, hidden = self.graphs.run(steps)
            return logits, hidden, Sampling.build(steps, self.device)
        if self.prefill is not None and self.prefill.fits(steps):
            logits, hidden = self.prefill.run(steps, embeds=x)
            return logits, hidden, Sampling.build(steps, self.device)
        batch = ArBatch.build(steps, self.lm.tpp, self.lm.ppc, self.device)
        logits, hidden = self._prompt(batch, x)
        return logits, hidden, batch.sampling


def pages(table: torch.Tensor, ids: list[int]) -> torch.Tensor:
    """The pages `ids` of an arena view `table` [chunks, pages a chunk, ...]."""
    idx = torch.as_tensor(ids, device=table.device)
    return table[idx // table.shape[1], idx % table.shape[1]]
