"""CUDA graphs for decode steps.

A decode step is one token per row; its launch overhead dwarfs its math
for small batches.  The forward is captured once per batch-size bucket
over static buffers and replayed with the buffers refilled.  Rows that
pad a bucket point at a scratch page the stepper owns, so they write
nowhere that matters.
"""

from __future__ import annotations

import torch

from .batch import ArBatch, Sampling

BUCKETS = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256)


class DecodeGraphs:
    def __init__(self, forward, device: torch.device, max_rows: int, max_pages: int, tokens_per_page: int,
                 pages_per_chunk: int, scratch_page: int):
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
        # (graph, its logits, its batch): the batch's index tensors must outlive the capture.
        self.graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor, ArBatch]] = {}
        self.max_pages = max_pages

    def batch(self, n: int) -> ArBatch:
        """The static batch of bucket `n`: views over the shared buffers."""
        empty = torch.zeros(0, device=self.device)
        return ArBatch(
            input_ids=self.input_ids[:n], positions=self.positions[:n], cu_seqlens_q=self.cu_seqlens_q[: n + 1],
            seq_lens=self.seq_lens[:n], block_tables=self.block_tables[:n], slots=self.slots[:n],
            logits_idx=torch.arange(n, device=self.device),
            sampling=Sampling(list(range(n)), empty, empty, empty, empty, []),
            max_seqlen_q=1, max_seqlen_k=1,
        )

    @torch.inference_mode()
    def capture(self) -> None:
        pool = torch.cuda.graph_pool_handle()
        for n in reversed(self.buckets):
            batch = self.batch(n)
            self.forward(batch)  # warm up kernels and autotuning outside capture
            torch.cuda.synchronize(self.device)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                logits = self.forward(batch)
            self.graphs[n] = (g, logits, batch)
        torch.cuda.synchronize(self.device)

    def fits(self, rows: list) -> bool:
        return (
            len(rows) <= self.buckets[-1]
            and all(len(r.tokens) == 1 and len(r.pages) <= self.max_pages for r in rows)
        )

    @torch.inference_mode()
    def run(self, rows: list) -> torch.Tensor:
        """Logits [len(rows), vocab] for a decode launch."""
        B = len(rows)
        n = next(b for b in self.buckets if b >= B)
        ids, pos, lens = [], [], []
        tables = torch.full((n, self.max_pages), self.scratch, dtype=torch.int32)
        slots = torch.tensor([[self.scratch // self.ppc, self.scratch % self.ppc, 0]] * n, dtype=torch.int64)
        for i, r in enumerate(rows):
            ids.append(r.tokens[0])
            pos.append(r.start)
            lens.append(r.start + 1)
            tables[i, : len(r.pages)] = torch.tensor(r.pages, dtype=torch.int32)
            page = r.pages[r.start // self.tpp]
            slots[i] = torch.tensor([page // self.ppc, page % self.ppc, r.start % self.tpp])
        pad = n - B
        self.input_ids[:n].copy_(torch.tensor(ids + [0] * pad), non_blocking=True)
        self.positions[:n].copy_(torch.tensor(pos + [0] * pad), non_blocking=True)
        self.seq_lens[:n].copy_(torch.tensor(lens + [1] * pad, dtype=torch.int32), non_blocking=True)
        self.block_tables[:n].copy_(tables, non_blocking=True)
        self.slots[:n].copy_(slots, non_blocking=True)
        g, logits, _ = self.graphs[n]
        g.replay()
        return logits[:B]
