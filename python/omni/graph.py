"""CUDA graphs for decode steps.

A decode step is one token per row; its launch overhead dwarfs its math
for small batches.  The forward is captured once per batch-size bucket
over static buffers and replayed with the buffers refilled.  Rows that
pad a bucket point at a scratch page the stepper owns, so they write
nowhere that matters.
"""

from __future__ import annotations

import numpy as np
import torch

from .batch import ArBatch, Sampling

BUCKETS = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256)
_capture_streams: dict[int, torch.cuda.Stream] = {}


def capturing(graph: torch.cuda.CUDAGraph, device: torch.device, pool=None):
    """`torch.cuda.graph` on a capture stream of `device`'s own: torch's default one is made once, on whichever
    device asks first, and capturing on it makes that device current."""
    index = torch.device(device).index
    index = torch.cuda.current_device() if index is None else index
    if index not in _capture_streams:
        _capture_streams[index] = torch.cuda.Stream(index)
    return torch.cuda.graph(graph, pool=pool, stream=_capture_streams[index])


class DecodeGraphs:
    def __init__(self, forward, device: torch.device, max_rows: int, max_pages: int, tokens_per_page: int,
                 pages_per_chunk: int, scratch_page: int, pad_page: int | None = None, rope_axes: int = 0):
        """`forward` returns a tensor or a tuple of tensors with one row per batch row.

        With `pad_page`, rows are fed: each carries the page of its input
        vector, and rows without one get the pad page.  With `rope_axes`,
        a row's RoPE positions are given apart from its slot, one per axis.
        """
        self.forward = forward
        self.device = device
        self.buckets = [b for b in BUCKETS if b <= max_rows]
        self.tpp = tokens_per_page
        self.ppc = pages_per_chunk
        self.scratch = scratch_page
        n = self.buckets[-1]
        self.input_ids = torch.zeros(n, dtype=torch.int64, device=device)
        self.positions = torch.zeros(n, dtype=torch.int64, device=device)
        self.cu_seqlens_q = torch.arange(n + 1, dtype=torch.int32, device=device)
        self.seq_lens = torch.ones(n, dtype=torch.int32, device=device)
        self.block_tables = torch.full((n, max_pages), scratch_page, dtype=torch.int32, device=device)
        self.slots = torch.tensor([[scratch_page // pages_per_chunk, scratch_page % pages_per_chunk, 0]] * n, dtype=torch.int64, device=device)
        self.pad = pad_page
        self.feed = None if pad_page is None else torch.full((n,), pad_page, dtype=torch.int64, device=device)
        self.rope = None if not rope_axes else torch.zeros((rope_axes, n), dtype=torch.int64, device=device)
        # (graph, its outputs, its batch): the batch's index tensors must outlive the capture.
        self.graphs: dict[int, tuple[torch.cuda.CUDAGraph, tuple[torch.Tensor, ...], ArBatch]] = {}
        self.tuple = False
        self.max_pages = max_pages

    def batch(self, n: int) -> ArBatch:
        """The static batch of bucket `n`: views over the shared buffers."""
        empty = torch.zeros(0, device=self.device)
        return ArBatch(
            input_ids=self.input_ids[:n], positions=self.positions[:n], cu_seqlens_q=self.cu_seqlens_q[: n + 1],
            seq_lens=self.seq_lens[:n], block_tables=self.block_tables[:n], slots=self.slots[:n],
            logits_idx=torch.arange(n, device=self.device),
            sampling=Sampling(list(range(n)), empty, empty, empty, empty, [], [], True, False, 0, False),
            max_seqlen_q=1, max_seqlen_k=1, feed=None if self.feed is None else self.feed[:n],
            rope=None if self.rope is None else self.rope[:, :n],
        )

    @torch.inference_mode()
    def capture(self) -> None:
        pool = torch.cuda.graph_pool_handle()
        for n in reversed(self.buckets):
            batch = self.batch(n)
            self.forward(batch)  # warm up kernels and autotuning outside capture
            torch.cuda.synchronize(self.device)
            g = torch.cuda.CUDAGraph()
            with capturing(g, self.device, pool):
                out = self.forward(batch)
            self.tuple = isinstance(out, tuple)
            self.graphs[n] = (g, out if self.tuple else (out,), batch)
        torch.cuda.synchronize(self.device)

    def fits(self, rows: list) -> bool:
        return (
            len(rows) <= self.buckets[-1]
            and all(len(r.tokens) == 1 and len(r.pages) <= self.max_pages for r in rows)
        )

    @torch.inference_mode()
    def run(self, rows: list, rope: np.ndarray | None = None):
        """The forward's outputs for a decode launch, cut to len(rows) rows; `rope` [axes, B] when positions are not slots."""
        B = len(rows)
        n = next(b for b in self.buckets if b >= B)
        ids = np.zeros(n, dtype=np.int64)
        pos = np.zeros(n, dtype=np.int64)
        tables = np.full((n, self.max_pages), self.scratch, dtype=np.int32)
        page = np.full(n, self.scratch, dtype=np.int64)
        for i, r in enumerate(rows):
            ids[i] = r.tokens[0]
            pos[i] = r.start
            tables[i, : len(r.pages)] = r.pages
            page[i] = r.pages[r.start // self.tpp]
        lens = pos + 1
        lens[B:] = 1
        slots = np.stack((page // self.ppc, page % self.ppc, pos % self.tpp), 1)
        slots[B:] = (self.scratch // self.ppc, self.scratch % self.ppc, 0)
        for dst, src in ((self.input_ids, ids), (self.positions, pos), (self.seq_lens, lens.astype(np.int32)),
                         (self.block_tables, tables), (self.slots, slots)):
            dst[:n].copy_(torch.from_numpy(src), non_blocking=True)
        if self.feed is not None:
            feed = np.array([r.embeds[0] if r.embeds else self.pad for r in rows] + [self.pad] * (n - B), dtype=np.int64)
            self.feed[:n].copy_(torch.from_numpy(feed), non_blocking=True)
        if self.rope is not None:
            axes = np.broadcast_to(pos, (self.rope.shape[0], n)).copy()
            if rope is not None:
                axes[:, :B] = rope
            self.rope[:, :n].copy_(torch.from_numpy(axes), non_blocking=True)
        g, outs, _ = self.graphs[n]
        g.replay()
        outs = tuple(o[:B] for o in outs)
        return outs if self.tuple else outs[0]
