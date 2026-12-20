"""Packing autoregressive rows into the tensors a model step consumes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


def uniform(session: int, position: int, draw: int) -> float:
    """A number in (0, 1) that is a function of whose draw it is and nothing else: splitmix64 of the three.

    A generator has state, and a state shared by a batch makes a session's tokens depend on who else was in
    the batch and in what order.  A draw named by (session, position, draw) is the same in any batch, and the
    same again when the position is computed twice (preemption, truncation)."""
    m = (1 << 64) - 1
    x = (
        session * 0x9E3779B97F4A7C15 + position * 0xBF58476D1CE4E5B9 + draw * 0x94D049BB133111EB + 0xD1B54A32D192ED03
    ) & m
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & m
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & m
    return (((x ^ (x >> 31)) >> 11) + 0.5) / (1 << 53)


@dataclass
class Sampling:
    """Per-row sampling parameters for the rows that produce a token."""

    rows: list[int]
    temperature: torch.Tensor
    top_k: torch.Tensor
    top_p: torch.Tensor
    penalty: torch.Tensor
    penalties: list[float]
    seen: list[list[int]]
    all_greedy: bool
    any_top_k: bool
    max_top_k: int
    any_top_p: bool
    #: Whose draw each row's is: (session, position of the token sampled), or the seed its session named in the
    #: session's place, so that two sessions of one seed draw alike.  `draws` counts the draws made at it.
    whose: tuple[tuple[int, int], ...] = ()
    draws: int = 0

    def uniform(self, device: torch.device) -> torch.Tensor:
        """[R] numbers in (0, 1), each row's own (see `uniform`); the next call gives the next draw."""
        self.draws += 1
        return torch.tensor([uniform(s, p, self.draws) for s, p in self.whose], dtype=torch.float64).to(device)

    def uniforms(self, *shape: int) -> torch.Tensor:
        """[R, *shape] numbers in [0, 1), on the CPU: each row's from a generator seeded with its own next draw."""
        self.draws += 1
        seeds = [int(uniform(s, p, self.draws) * (1 << 53)) for s, p in self.whose]
        return torch.stack([torch.rand(shape, generator=torch.Generator().manual_seed(seed)) for seed in seeds])

    @classmethod
    def build(cls, steps: list, device: torch.device) -> Sampling:
        idx = [i for i, r in enumerate(steps) if r.sample]
        s = [steps[i].sampling for i in idx]
        temperature = [p["temperature"] for p in s]
        top_k = [p["top_k"] for p in s]
        top_p = [p["top_p"] for p in s]
        penalties = [p["repetition_penalty"] for p in s]
        to = lambda v, dtype: torch.tensor(v, dtype=dtype).to(device, non_blocking=True)  # noqa: E731
        return cls(
            rows=idx,
            temperature=to(temperature, torch.float32),
            top_k=to(top_k, torch.int32),
            top_p=to(top_p, torch.float32),
            penalty=to(penalties, torch.float32),
            penalties=penalties,
            seen=[
                [t for t in steps[i].context + steps[i].tokens if t >= 0] if p != 1.0 else []
                for i, p in zip(idx, penalties)
            ],
            all_greedy=all(t <= 0 for t in temperature),
            any_top_k=any(k > 0 for k in top_k),
            max_top_k=max((k for k in top_k if k > 0), default=0),
            any_top_p=any(p < 1 for p in top_p),
            whose=tuple(
                (steps[i].session if p.get("seed") is None else p["seed"], steps[i].start + len(steps[i].tokens))
                for i, p in zip(idx, s)
            ),
        )


@dataclass
class ArBatch:
    input_ids: torch.Tensor  # [T]
    positions: torch.Tensor  # [T]
    cu_seqlens_q: torch.Tensor  # [B+1]
    seq_lens: torch.Tensor  # [B] context length after this step
    block_tables: torch.Tensor  # [B, P] page ids
    slots: torch.Tensor  # [T, 3] (chunk, page, token) of every new token
    logits_idx: torch.Tensor  # [S] token indices that produce logits
    sampling: Sampling
    max_seqlen_q: int
    max_seqlen_k: int
    #: Decode rows of a node that reads pages: the page holding each row's input vector.
    feed: torch.Tensor | None = None
    #: RoPE positions when they are not the slots: [axes, T], one row per axis of a multi-axis RoPE.
    rope: torch.Tensor | None = None
    #: Rows that forgot positions (`step.forgot`): [B, 2] the keys of each row's table no query sees (`attention`'s
    #: `hole`, (0, 0) for a row that forgot none), and [T] the positions each token's query is turned at for the
    #: keys before them: its own, less what its row forgot.
    hole: torch.Tensor | None = None
    before: torch.Tensor | None = None

    @classmethod
    def build(cls, steps: list, tokens_per_page: int, pages_per_chunk: int, device: torch.device) -> ArBatch:
        B = len(steps)
        lens = np.fromiter((len(r.tokens) for r in steps), dtype=np.int64, count=B)
        starts = np.fromiter((r.start for r in steps), dtype=np.int64, count=B)
        bases = np.fromiter((r.base for r in steps), dtype=np.int64, count=B)
        cu = np.zeros(B + 1, dtype=np.int32)
        np.cumsum(lens, out=cu[1:])
        T = int(cu[-1])
        ids = np.empty(T, dtype=np.int64)
        pos = np.empty(T, dtype=np.int64)
        max_pages = max(len(r.pages) for r in steps)
        tables = np.zeros((B, max_pages), dtype=np.int32)
        page_of = np.empty(T, dtype=np.int64)
        for i, r in enumerate(steps):
            s, e = cu[i], cu[i + 1]
            ids[s:e] = r.tokens
            p = np.arange(r.start, r.start + lens[i])
            pos[s:e] = p
            tables[i, : len(r.pages)] = r.pages
            page_of[s:e] = tables[i, (p - r.base) // tokens_per_page]
        slots = np.stack((page_of // pages_per_chunk, page_of % pages_per_chunk, pos % tokens_per_page), 1)
        logits_idx = [int(cu[i + 1]) - 1 for i, r in enumerate(steps) if r.sample]
        t = lambda a: torch.from_numpy(a).to(device, non_blocking=True)  # noqa: E731
        hole = before = None
        if any(r.forgot[1] for r in steps):
            holes, before = forgotten(steps), pos.copy()
            for i, r in enumerate(steps):
                before[cu[i] : cu[i + 1]] -= r.forgot[1]
            hole, before = t(holes), t(before)
        return cls(
            input_ids=t(ids),
            positions=t(pos),
            cu_seqlens_q=t(cu),
            seq_lens=t((starts + lens - bases).astype(np.int32)),
            block_tables=t(tables),
            slots=t(slots),
            logits_idx=torch.tensor(logits_idx, dtype=torch.int64).to(device, non_blocking=True),
            sampling=Sampling.build(steps, device),
            max_seqlen_q=int(lens.max()),
            max_seqlen_k=int((starts + lens - bases).max()),
            hole=hole,
            before=before,
        )


def forgotten(steps: list, rows: int | None = None) -> np.ndarray:
    """[rows, 2] the keys of each step's table that what it forgot leaves there, [lo, hi): from where it forgot
    to where what it keeps begins, less the pages gone (`base`); (0, 0) where it forgot nothing, and for the rows
    past the steps."""
    holes = np.zeros((rows or len(steps), 2), dtype=np.int32)
    for i, r in enumerate(steps):
        at, n = r.forgot
        if n:
            holes[i] = at, at + n - r.base
    return holes
