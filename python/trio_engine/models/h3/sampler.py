"""The sampler's math, as diffusers has it: a modality's sigmas, the Euler step between two of them, and the
embedding of a step's time."""

from __future__ import annotations

import math

import torch


def sigmas(positions: int | tuple[float, ...], shift: float) -> torch.Tensor:
    """A modality's sigmas: `positions` from 1 to 0 (the terminal 0 among them), each shifted once, duplicates
    collapsed.  MiniMaxH3Scheduler's grid is `points` evenly spaced positions; a few-step student names its own
    (`Student.positions`).  A step runs from each sigma to the next, at t = 1 - sigma: a forward fewer than the
    positions."""
    base = (
        torch.linspace(1.0, 0.0, positions, dtype=torch.float32)
        if isinstance(positions, int)
        else torch.tensor(positions, dtype=torch.float32)
    )
    return torch.unique_consecutive(shift * base / (1 + (shift - 1) * base))


def euler(
    x: torch.Tensor, v: torch.Tensor, t: torch.Tensor, sigma: torch.Tensor, sigma_next: torch.Tensor
) -> torch.Tensor:
    """One rectified-flow Euler step in float32 (MiniMaxH3Scheduler.step).  The velocity points at the data, so
    x0 = x + (1 - t) v; the step blends x and x0 by sigma_next / sigma."""
    x0 = x + (1 - t) * v
    ratio = sigma_next / sigma
    return ratio * x + (1.0 - ratio) * x0


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """diffusers' Timesteps(dim, flip_sin_to_cos=True, downscale_freq_shift=0): cos then sin, in float32."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([args.cos(), args.sin()], dim=-1)
