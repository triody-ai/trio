"""Sampling: logits in, tokens out, one set of parameters per row."""

from __future__ import annotations

import torch


def sample(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """logits [R, V]; temperature, top_k, top_p [R].  temperature 0 is greedy."""
    greedy = logits.argmax(dim=-1)
    if bool((temperature <= 0).all()):
        return greedy
    x = logits.float() / temperature.clamp_min(1e-5)[:, None]
    V = x.shape[-1]
    k = torch.where(top_k > 0, top_k, V).clamp_max(V)
    if bool((k < V).any()):
        kth = x.topk(int(k.max()), dim=-1).values.gather(1, (k - 1)[:, None])
        x = x.masked_fill(x < kth, float("-inf"))
    if bool((top_p < 1).any()):
        sorted_x, idx = x.sort(dim=-1, descending=True)
        cum = sorted_x.softmax(dim=-1).cumsum(dim=-1)
        drop = cum - sorted_x.softmax(dim=-1) > top_p[:, None]
        sorted_x = sorted_x.masked_fill(drop, float("-inf"))
        x = torch.full_like(x, float("-inf")).scatter(1, idx, sorted_x)
    probs = x.softmax(dim=-1)
    draw = torch.multinomial(probs, 1, generator=generator).squeeze(1)
    return torch.where(temperature <= 0, greedy, draw)
