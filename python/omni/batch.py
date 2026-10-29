"""Packing autoregressive rows into the tensors a model step consumes."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Sampling:
    """Per-row sampling parameters for the rows that produce a token."""

    rows: list[int]
    temperature: torch.Tensor
    top_k: torch.Tensor
    top_p: torch.Tensor
    penalty: torch.Tensor
    seen: list[list[int]]

    @classmethod
    def build(cls, rows: list, device: torch.device) -> Sampling:
        idx = [i for i, r in enumerate(rows) if r.sample]
        s = [rows[i].sampling for i in idx]
        to = lambda key, dtype: torch.tensor([p[key] for p in s], dtype=dtype).to(device)  # noqa: E731
        return cls(
            rows=idx,
            temperature=to("temperature", torch.float32),
            top_k=to("top_k", torch.int32),
            top_p=to("top_p", torch.float32),
            penalty=to("repetition_penalty", torch.float32),
            seen=[rows[i].context + rows[i].tokens if rows[i].context else [] for i in idx],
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

    @classmethod
    def build(cls, rows: list, tokens_per_page: int, pages_per_chunk: int, device: torch.device) -> ArBatch:
        ids, pos, slots, logits_idx = [], [], [], []
        cu = [0]
        lens, tables = [], []
        max_pages = max(len(r.pages) for r in rows)
        for r in rows:
            n = len(r.tokens)
            p = torch.arange(r.start, r.start + n)
            page = torch.tensor(r.pages, dtype=torch.int64)[p // tokens_per_page]
            ids.extend(r.tokens)
            pos.append(p)
            slots.append(torch.stack((page // pages_per_chunk, page % pages_per_chunk, p % tokens_per_page), 1))
            cu.append(cu[-1] + n)
            lens.append(r.start + n)
            tables.append(r.pages + [0] * (max_pages - len(r.pages)))
            if r.sample:
                logits_idx.append(cu[-1] - 1)
        to = lambda t, dtype: torch.as_tensor(t, dtype=dtype).to(device)  # noqa: E731
        return cls(
            input_ids=to(ids, torch.int64),
            positions=torch.cat(pos).to(device),
            cu_seqlens_q=to(cu, torch.int32),
            seq_lens=to(lens, torch.int32),
            block_tables=to(tables, torch.int32),
            slots=torch.cat(slots).to(device),
            logits_idx=to(logits_idx, torch.int64),
            sampling=Sampling.build(rows, device),
            max_seqlen_q=max(cu[i + 1] - cu[i] for i in range(len(rows))),
            max_seqlen_k=max(lens),
        )
