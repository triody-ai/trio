"""Routing for sparse layers: shared by every implementation, registers nothing."""

from __future__ import annotations

import torch


def route(x: torch.Tensor, router: torch.Tensor, top_k: int, renorm: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Each token's experts and their weights [T, k]: softmax in float32, then the top k, renormalized if asked."""
    p = torch.softmax(torch.nn.functional.linear(x, router).float(), dim=-1)
    w, idx = torch.topk(p, top_k, dim=-1)
    if renorm:
        w = w / w.sum(-1, keepdim=True)
    return w.to(x.dtype), idx
