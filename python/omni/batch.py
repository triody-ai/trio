"""Packing autoregressive rows into the tensors a model step consumes."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ArBatch:
    input_ids: torch.Tensor  # [T]
    positions: torch.Tensor  # [T]
    cu_seqlens_q: torch.Tensor  # [B+1]
    seq_lens: torch.Tensor  # [B] context length after this step
    block_tables: torch.Tensor  # [B, P] page ids
    slots: torch.Tensor  # [T, 3] (chunk, page, token) of every new token
    logits_idx: torch.Tensor  # [S] token indices that produce logits
    sample_rows: list[int]  # rows those belong to
    temperature: torch.Tensor  # [S]
    top_k: torch.Tensor  # [S]
    top_p: torch.Tensor  # [S]
    penalty: torch.Tensor  # [S]
    seen: list[list[int]]  # [S] tokens the penalty applies to
    max_seqlen_q: int
    max_seqlen_k: int

    @classmethod
    def build(cls, rows: list, tokens_per_page: int, pages_per_chunk: int, device: torch.device) -> ArBatch:
        ids, pos, slots = [], [], []
        cu = [0]
        lens, tables = [], []
        logits_idx, sample_rows = [], []
        temperature, top_k, top_p, penalty, seen = [], [], [], [], []
        max_pages = max(len(r.pages) for r in rows)
        for i, r in enumerate(rows):
            n = len(r.tokens)
            p = torch.arange(r.start, r.start + n)
            pages = torch.tensor(r.pages, dtype=torch.int64)
            page = pages[p // tokens_per_page]
            ids.extend(r.tokens)
            pos.append(p)
            slots.append(torch.stack((page // pages_per_chunk, page % pages_per_chunk, p % tokens_per_page), 1))
            cu.append(cu[-1] + n)
            lens.append(r.start + n)
            tables.append(r.pages + [0] * (max_pages - len(r.pages)))
            if r.sample:
                logits_idx.append(cu[-1] - 1)
                sample_rows.append(i)
                temperature.append(r.sampling["temperature"])
                top_k.append(r.sampling["top_k"])
                top_p.append(r.sampling["top_p"])
                penalty.append(r.sampling["repetition_penalty"])
                seen.append(r.context + r.tokens if r.context else [])
        to = lambda t, dtype: torch.as_tensor(t, dtype=dtype).to(device)  # noqa: E731
        return cls(
            input_ids=to(ids, torch.int64),
            positions=torch.cat(pos).to(device),
            cu_seqlens_q=to(cu, torch.int32),
            seq_lens=to(lens, torch.int32),
            block_tables=to(tables, torch.int32),
            slots=torch.cat(slots).to(device),
            logits_idx=to(logits_idx, torch.int64),
            sample_rows=sample_rows,
            temperature=to(temperature, torch.float32),
            top_k=to(top_k, torch.int32),
            top_p=to(top_p, torch.float32),
            penalty=to(penalty, torch.float32),
            seen=seen,
            max_seqlen_q=max(cu[i + 1] - cu[i] for i in range(len(rows))),
            max_seqlen_k=max(lens),
        )
