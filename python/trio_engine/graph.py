"""CUDA graphs for decode steps.

A decode step is one token per row; its launch overhead dwarfs its math
for small batches.  The forward is captured once per batch-size bucket
over static buffers and replayed with the buffers refilled.  Rows that
pad a bucket point at a scratch page the stepper owns, so they write
nowhere that matters.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .batch import ArBatch, Sampling, forgotten
from .stepper import replaying

#: How much more rows a captured program may run than the batch it is replayed for.  A batch is padded to the
#: next program up, so it pays for the rows it lacks: with each program at least this many times the one below,
#: a batch pays for at most a sixth more than it has, whatever the model and the card.  A ladder written by
#: hand had rungs where one model on one card fell off a cliff (b9ceb3f); this one has none to place.
RATIO = 1.2


def ladder(most: int) -> tuple[int, ...]:
    """The rungs up to `most`: 1, 2, 4, 8, then each the least multiple of eight at least `RATIO` times the
    one below (16, 24, 32, 40, 48, 64, 80, 96, 120, 144, ...), and `most` itself, so a full batch is one."""
    rungs, n = [1, 2, 4, 8], 8
    while True:
        n = -(-math.ceil(n * RATIO) // 8) * 8
        if n >= most:
            break
        rungs.append(n)
    return *(b for b in rungs if b < most), most


_capture_cuda_streams: dict[tuple[int, str | None], torch.cuda.Stream] = {}


def position_rows(most: int) -> tuple[int, ...]:
    """The batch sizes a step of single positions is captured for when a batch holds at most `most` rows: the
    rungs of the ladder below it, and `most` itself, so that a full batch is a graph too whatever `most` is."""
    return ladder(most)


def capturing(graph: torch.cuda.CUDAGraph, device: torch.device, pool=None):
    """`torch.cuda.graph` on a capture stream of `device`'s own and of the worker that will replay the graph
    (`stepper.replayed_by`): torch's default one is made once, on whichever device asks first, and capturing on it makes
    that device current.  A GEMM captured keeps the cuBLAS workspace of the stream it was captured on, its
    split-K semaphores with it: two graphs of one capture stream replayed at once on two workers share them, and
    a kernel of one waits for ever on what the other wrote (seen as a hang of PersonaPlex at 64 calls on an H200).  A worker's graphs run
    one after another, and may share theirs."""
    index = torch.device(device).index
    index = torch.cuda.current_device() if index is None else index
    key = (index, replaying())
    if key not in _capture_cuda_streams:
        _capture_cuda_streams[key] = torch.cuda.Stream(index)
    return torch.cuda.graph(graph, pool=pool, stream=_capture_cuda_streams[key])


class Captured:
    """A function of tensors as a CUDA graph over tensors of its own: `inputs` are filled where they are, and
    a call replays it and gives what it gave, which the next call writes over."""

    def __init__(self, forward, inputs: tuple[torch.Tensor, ...], pool=None):
        self.inputs, device = inputs, inputs[0].device
        forward(*inputs)  # warm up kernels and autotuning outside the capture
        torch.cuda.synchronize(device)
        self.graph = torch.cuda.CUDAGraph()
        with capturing(self.graph, device, pool):
            self.outputs = forward(*inputs)
        self.graph.replay()  # the first replay uploads the graph: here, not on a call

    def __call__(self):
        self.graph.replay()
        return self.outputs


class DecodeGraphs:
    def __init__(
        self,
        forward,
        device: torch.device,
        max_batch_size: int,
        max_pages: int,
        tokens_per_page: int,
        pages_per_chunk: int,
        scratch_page: int,
        pad_page: int | None = None,
        rope_axes: int = 0,
        holes: bool = False,
    ):
        """`forward` returns a tensor or a tuple of tensors with one row per batch row.

        With `pad_page`, rows read pages: each carries the page of its input
        vector, and rows without one get the pad page.  With `rope_axes`,
        a row's RoPE positions are given apart from its slot, one per axis.
        With `holes`, rows may have forgotten positions (`ArBatch.hole`).
        """
        self.forward = forward
        self.device = device
        self.buckets = list(position_rows(max_batch_size))
        self.tpp = tokens_per_page
        self.ppc = pages_per_chunk
        self.scratch = scratch_page
        n = self.buckets[-1]
        self.input_ids = torch.zeros(n, dtype=torch.int64, device=device)
        self.positions = torch.zeros(n, dtype=torch.int64, device=device)
        self.cu_seqlens_q = torch.arange(n + 1, dtype=torch.int32, device=device)
        self.seq_lens = torch.ones(n, dtype=torch.int32, device=device)
        self.block_tables = torch.full((n, max_pages), scratch_page, dtype=torch.int32, device=device)
        self.slots = torch.tensor(
            [[scratch_page // pages_per_chunk, scratch_page % pages_per_chunk, 0]] * n, dtype=torch.int64, device=device
        )
        self.pad = pad_page
        self.feed = None if pad_page is None else torch.full((n,), pad_page, dtype=torch.int64, device=device)
        self.rope = None if not rope_axes else torch.zeros((rope_axes, n), dtype=torch.int64, device=device)
        self.hole = torch.zeros((n, 2), dtype=torch.int32, device=device) if holes else None
        self.before = torch.zeros(n, dtype=torch.int64, device=device) if holes else None
        # (graph, its outputs, its batch): the batch's index tensors must outlive the capture.
        self.graphs: dict[int, tuple[torch.cuda.CUDAGraph, tuple[torch.Tensor, ...], ArBatch]] = {}
        self.tuple = False
        self.max_pages = max_pages

    def batch(self, n: int) -> ArBatch:
        """The static batch of bucket `n`: views over the shared buffers."""
        empty = torch.zeros(0, device=self.device)
        return ArBatch(
            input_ids=self.input_ids[:n],
            positions=self.positions[:n],
            cu_seqlens_q=self.cu_seqlens_q[: n + 1],
            seq_lens=self.seq_lens[:n],
            block_tables=self.block_tables[:n],
            slots=self.slots[:n],
            logits_idx=torch.arange(n, device=self.device),
            sampling=Sampling(list(range(n)), empty, empty, empty, empty, [], [], True, False, 0, False),
            max_seqlen_q=1,
            max_seqlen_k=1,
            feed=None if self.feed is None else self.feed[:n],
            rope=None if self.rope is None else self.rope[:, :n],
            hole=None if self.hole is None else self.hole[:n],
            before=None if self.before is None else self.before[:n],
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
            g.replay()  # the first replay uploads the graph: here, not on a call's first step
            self.tuple = isinstance(out, tuple)
            self.graphs[n] = (g, out if self.tuple else (out,), batch)
        torch.cuda.synchronize(self.device)

    def fits(self, steps: list) -> bool:
        return len(steps) <= self.buckets[-1] and all(
            len(r.tokens) == 1 and len(r.pages) <= self.max_pages for r in steps
        )

    @torch.inference_mode()
    def run_steps(self, steps: list, sample) -> torch.Tensor:
        """Decode every row up to its `steps` times, each replay's samples the next one's inputs, without the
        host in between: the tokens [k, B].  `sample(outputs)` makes a replay's tokens [B] on the device.  A
        row past its own steps writes to the scratch page; its tokens there are not the answer's."""
        assert self.feed is None and self.rope is None, "positions and inputs from the device only"
        B, k = len(steps), max(r.decode_steps for r in steps)
        n = next(b for b in self.buckets if b >= B)
        ids = np.zeros(n, dtype=np.int64)
        tables = np.full((n, self.max_pages), self.scratch, dtype=np.int32)
        pos = np.zeros((k, n), dtype=np.int64)
        page = np.full((k, n), self.scratch, dtype=np.int64)
        bases = np.zeros(n, dtype=np.int64)
        for i, r in enumerate(steps):
            ids[i] = r.tokens[0]
            bases[i] = r.base
            tables[i, : len(r.pages)] = r.pages
            for j in range(k):
                pos[j, i] = r.start + min(j, r.decode_steps - 1)
                if j < r.decode_steps:
                    page[j, i] = r.pages[(pos[j, i] - r.base) // self.tpp]
        lens = (pos + 1 - bases).astype(np.int32)
        lens[:, B:] = 1
        slots = np.stack((page // self.ppc, page % self.ppc, np.where(page == self.scratch, 0, pos % self.tpp)), -1)
        dev = lambda a: torch.from_numpy(a).to(self.device, non_blocking=True)  # noqa: E731
        pos, lens, slots = dev(pos), dev(lens), dev(slots)
        self.input_ids[:n].copy_(torch.from_numpy(ids), non_blocking=True)
        self.block_tables[:n].copy_(torch.from_numpy(tables), non_blocking=True)
        if self.hole is not None:
            self.hole[:n].copy_(torch.from_numpy(forgotten(steps, n)), non_blocking=True)
            gone = dev(np.array([r.forgot[1] for r in steps] + [0] * (n - B), dtype=np.int64))
        g, outs, _ = self.graphs[n]
        made = []
        for j in range(k):
            self.positions[:n].copy_(pos[j])
            if self.hole is not None:
                torch.sub(pos[j], gone, out=self.before[:n])
            self.seq_lens[:n].copy_(lens[j])
            self.slots[:n].copy_(slots[j])
            if j:
                self.input_ids[:B].copy_(made[-1])
            g.replay()
            made.append(sample(tuple(o[:B] for o in outs) if self.tuple else outs[0][:B]))
        return torch.stack(made)

    @torch.inference_mode()
    def run(self, steps: list, rope: np.ndarray | None = None):
        """The forward's outputs for a decode batch, cut to len(rows) rows; `rope` [axes, B] when positions are not slots."""
        B = len(steps)
        n = next(b for b in self.buckets if b >= B)
        ids = np.zeros(n, dtype=np.int64)
        pos = np.zeros(n, dtype=np.int64)
        tables = np.full((n, self.max_pages), self.scratch, dtype=np.int32)
        page = np.full(n, self.scratch, dtype=np.int64)
        bases = np.zeros(n, dtype=np.int64)
        for i, r in enumerate(steps):
            ids[i] = r.tokens[0]
            pos[i] = r.start
            bases[i] = r.base
            tables[i, : len(r.pages)] = r.pages
            page[i] = r.pages[(r.start - r.base) // self.tpp]
        lens = pos + 1 - bases
        lens[B:] = 1
        slots = np.stack((page // self.ppc, page % self.ppc, pos % self.tpp), 1)
        slots[B:] = (self.scratch // self.ppc, self.scratch % self.ppc, 0)
        for dst, src in (
            (self.input_ids, ids),
            (self.positions, pos),
            (self.seq_lens, lens.astype(np.int32)),
            (self.block_tables, tables),
            (self.slots, slots),
        ):
            dst[:n].copy_(torch.from_numpy(src), non_blocking=True)
        if self.feed is not None:
            feed = np.array(
                [r.embeds[0] if r.embeds else self.pad for r in steps] + [self.pad] * (n - B), dtype=np.int64
            )
            self.feed[:n].copy_(torch.from_numpy(feed), non_blocking=True)
        if self.hole is not None:
            gone = np.array([r.forgot[1] for r in steps] + [0] * (n - B), dtype=np.int64)
            self.hole[:n].copy_(torch.from_numpy(forgotten(steps, n)), non_blocking=True)
            self.before[:n].copy_(torch.from_numpy(pos - gone), non_blocking=True)
        if self.rope is not None:
            axes = np.broadcast_to(pos, (self.rope.shape[0], n)).copy()
            if rope is not None:
                axes[:, :B] = rope
            self.rope[:, :n].copy_(torch.from_numpy(axes), non_blocking=True)
        g, outs, _ = self.graphs[n]
        g.replay()
        outs = tuple(o[:B] for o in outs)
        return outs if self.tuple else outs[0]


#: Tokens a prompt batch may fill: each bucket at most a third more than the one below.
PREFILL_BUCKETS = (64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192)


class PrefillGraphs:
    """CUDA graphs for batches of whole prompt chunks: up to `max_batch_size` rows of any lengths whose tokens fit a
    bucket of PREFILL_BUCKETS.

    An eager launch issues some thirty kernels a layer from Python: a floor of about 40 ms on a 48-layer MoE
    whatever the length, held under the interpreter lock.  Replayed it is the math.  The tokens that pad a
    batch to its bucket are a row of their own, writing to the scratch page and attending to it.
    """

    def __init__(
        self,
        forward,
        device: torch.device,
        max_batch_size: int,
        max_num_batched_tokens: int,
        max_pages: int,
        tokens_per_page: int,
        pages_per_chunk: int,
        scratch_page: int,
        hidden: int = 0,
        dtype: torch.dtype | None = None,
        holes: bool = False,
    ):
        """`forward(batch, embeds)` returns a tensor or a tuple of tensors with one row per sampling row
        (batch.logits_idx); with `hidden`, `run` takes the batch's input vectors [T, hidden] as `embeds`.  With
        `holes`, rows may have forgotten positions (`ArBatch.hole`)."""
        self.forward = forward
        self.device = device
        # The padding's row holds up to a bucket of positions: a bucket fits the context's pages.
        self.buckets = [b for b in PREFILL_BUCKETS if b <= min(max_num_batched_tokens, max_pages * tokens_per_page)]
        self.rows = max_batch_size
        self.tpp, self.ppc, self.scratch, self.max_pages = tokens_per_page, pages_per_chunk, scratch_page, max_pages
        T, R = (self.buckets or [0])[-1], max_batch_size + 1  # and the padding's row
        self.input_ids = torch.zeros(T, dtype=torch.int64, device=device)
        self.positions = torch.zeros(T, dtype=torch.int64, device=device)
        # Capturing writes every token's KV: to the scratch page (slot zeros would be page 0, which is weights).
        self.slots = torch.tensor(
            [[scratch_page // pages_per_chunk, scratch_page % pages_per_chunk, 0]] * T, dtype=torch.int64, device=device
        ).reshape(T, 3)
        self.cu_seqlens_q = torch.zeros(R + 1, dtype=torch.int32, device=device)
        self.seq_lens = torch.ones(R, dtype=torch.int32, device=device)
        self.block_tables = torch.full((R, max_pages), scratch_page, dtype=torch.int32, device=device)
        self.logits_idx = torch.zeros(max_batch_size, dtype=torch.int64, device=device)
        self.embeds = torch.zeros(T, hidden, dtype=dtype, device=device) if hidden else None
        self.hole = torch.zeros((R, 2), dtype=torch.int32, device=device) if holes else None
        self.before = torch.zeros(T, dtype=torch.int64, device=device) if holes else None
        self.graphs: dict[int, tuple[torch.cuda.CUDAGraph, tuple[torch.Tensor, ...], ArBatch]] = {}
        self.tuple = False

    def batch(self, n: int) -> ArBatch:
        empty = torch.zeros(0, device=self.device)
        return ArBatch(
            input_ids=self.input_ids[:n],
            positions=self.positions[:n],
            cu_seqlens_q=self.cu_seqlens_q,
            seq_lens=self.seq_lens,
            block_tables=self.block_tables,
            slots=self.slots[:n],
            logits_idx=self.logits_idx,
            sampling=Sampling([], empty, empty, empty, empty, [], [], True, False, 0, False),
            max_seqlen_q=n,
            max_seqlen_k=n,
            hole=self.hole,
            before=None if self.before is None else self.before[:n],
        )

    @torch.inference_mode()
    def capture(self) -> None:
        pool = torch.cuda.graph_pool_handle()
        # A batch of nothing but padding: the padding's row holds every token.
        self.cu_seqlens_q[1:] = 0
        for n in reversed(self.buckets):
            self.cu_seqlens_q[-1] = self.seq_lens[-1] = n
            batch = self.batch(n)
            embeds = None if self.embeds is None else self.embeds[:n]
            self.forward(batch, embeds)  # warm up outside the capture
            torch.cuda.synchronize(self.device)
            g = torch.cuda.CUDAGraph()
            with capturing(g, self.device, pool):
                out = self.forward(batch, embeds)
            g.replay()  # the first replay uploads the graph: here, not on a call's prompt
            self.tuple = isinstance(out, tuple)
            self.graphs[n] = (g, out if self.tuple else (out,), batch)
        torch.cuda.synchronize(self.device)

    def fits(self, steps: list) -> bool:
        return (
            bool(self.buckets)
            and len(steps) <= self.rows
            and sum(len(r.tokens) for r in steps) <= self.buckets[-1]
            and all(len(r.pages) <= self.max_pages for r in steps)
        )

    @torch.inference_mode()
    def run(self, steps: list, embeds: torch.Tensor | None = None):
        """The forward's outputs for the batch's sampling rows, in order."""
        lens = np.fromiter((len(r.tokens) for r in steps), dtype=np.int64, count=len(steps))
        T = int(lens.sum())
        n = next(b for b in self.buckets if b >= T)
        B, R = len(steps), self.rows + 1
        cu = np.full(R + 1, n, dtype=np.int32)
        cu[0] = 0
        np.cumsum(lens, out=cu[1 : B + 1])
        ids = np.zeros(n, dtype=np.int64)
        pos = np.zeros(n, dtype=np.int64)
        page = np.full(n, self.scratch, dtype=np.int64)
        tables = np.full((R, self.max_pages), self.scratch, dtype=np.int32)
        seq = np.ones(R, dtype=np.int32)
        for i, r in enumerate(steps):
            s, e = cu[i], cu[i + 1]
            ids[s:e] = r.tokens
            p = np.arange(r.start, r.start + lens[i])
            pos[s:e] = p
            tables[i, : len(r.pages)] = r.pages
            page[s:e] = tables[i, (p - r.base) // self.tpp]
            seq[i] = r.start + lens[i] - r.base
        seq[B] = n - T  # the padding's row, at position 0 of the scratch page; the rest are empty
        slots = np.stack((page // self.ppc, page % self.ppc, pos % self.tpp), 1)
        sampling = [int(cu[i + 1]) - 1 for i, r in enumerate(steps) if r.sample]
        logits_idx = np.zeros(self.rows, dtype=np.int64)
        logits_idx[: len(sampling)] = sampling
        for dst, src in (
            (self.input_ids, ids),
            (self.positions, pos),
            (self.slots, slots),
            (self.cu_seqlens_q, cu),
            (self.seq_lens, seq),
            (self.block_tables, tables),
            (self.logits_idx, logits_idx),
        ):
            dst[: len(src)].copy_(torch.from_numpy(src), non_blocking=True)
        if self.hole is not None:
            before = pos.copy()
            for i, r in enumerate(steps):
                before[cu[i] : cu[i + 1]] -= r.forgot[1]
            self.hole.copy_(torch.from_numpy(forgotten(steps, R)), non_blocking=True)
            self.before[:n].copy_(torch.from_numpy(before), non_blocking=True)
        if embeds is not None:
            self.embeds[:T].copy_(embeds)
        g, outs, _ = self.graphs[n]
        g.replay()
        outs = tuple(o[: len(sampling)] for o in outs)
        return outs if self.tuple else outs[0]
