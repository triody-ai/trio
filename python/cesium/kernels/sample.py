"""Sampling: logits in, tokens out, one set of parameters per row.

The decisions that need the parameters (all greedy? any top-k? any
top-p?) are made on the CPU from the session parameters, so a decode step
does not wait on the device to learn what it already knows.
"""

from __future__ import annotations

import torch

from ..batch import Sampling


def penalize(logits: torch.Tensor, s: Sampling) -> None:
    """Repetition penalty in place: seen tokens are divided (if positive) or multiplied by the penalty.

    One gather and one scatter for the whole batch; rows are padded with
    their own first token, which scatters the same value twice.
    """
    rows = [i for i, (ids, p) in enumerate(zip(s.seen, s.penalties)) if ids and p != 1.0]
    if not rows:
        return
    width = max(len(s.seen[i]) for i in rows)
    idx = torch.tensor([s.seen[i] + [s.seen[i][0]] * (width - len(s.seen[i])) for i in rows], device=logits.device)
    p = s.penalty[rows][:, None]
    sub = logits[rows]
    v = sub.gather(1, idx)
    sub.scatter_(1, idx, torch.where(v > 0, v / p, v * p))
    logits[rows] = sub


def sample(logits: torch.Tensor, s: Sampling) -> torch.Tensor:
    """logits [R, V] -> tokens [R].  Rows with temperature 0 take the argmax; the others draw by inverse CDF from a
    number that is the row's own (`Sampling.uniform`), so what a session samples does not depend on its batch."""
    greedy = logits.argmax(dim=-1)
    if s.all_greedy:
        return greedy
    x = logits.float() / s.temperature.clamp_min(1e-5)[:, None]
    V = x.shape[-1]
    if s.any_top_k:
        k = torch.where(s.top_k > 0, s.top_k, V).clamp_max(V)
        kth = x.topk(s.max_top_k, dim=-1).values.gather(1, (k - 1)[:, None])
        x = x.masked_fill(x < kth, float("-inf"))
    if s.any_top_p:
        sorted_x, idx = x.sort(dim=-1, descending=True)
        probs = sorted_x.softmax(dim=-1)
        drop = probs.cumsum(dim=-1) - probs > s.top_p[:, None]
        sorted_x = sorted_x.masked_fill(drop, float("-inf"))
        x = torch.full_like(x, float("-inf")).scatter(1, idx, sorted_x)
    # The draw is made in float64, so that it is the same draw on every device.  MPS has no float64: there the
    # probabilities come to the CPU for it, a row of them a session.
    home = torch.device("cpu") if x.device.type == "mps" else x.device
    cdf = x.softmax(dim=-1).to(home).double().cumsum(dim=-1)
    draw = (cdf < s.uniform(home)[:, None] * cdf[:, -1:]).sum(dim=-1).clamp_max(V - 1).to(x.device)
    return torch.where(s.temperature <= 0, greedy, draw)
