"""Triton kernels for a video VAE's passes over its channels, frames laid out channels-last.

Wan's VAE norms every position over its channels and takes the SiLU of that before each of its convolutions; torch
makes that six passes over the frames (to float32, the norm, the division, back, the scale, the SiLU), the biggest
part of a decode that is not a convolution.  Here it is one read and one write, into wherever the convolution reads
its input from, rounded where those passes round.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .dit import _rounded
from .registry import cuda, register


@triton.jit
def _normed_channels(
    X,
    GAMMA,
    OUT,
    scale,
    positions,
    stride_xb,
    stride_ob,
    C: tl.constexpr,
    SILU: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(1).to(tl.int64)
    p = tl.program_id(0).to(tl.int64) * BLOCK_P + tl.arange(0, BLOCK_P)
    c = tl.arange(0, BLOCK_C)
    ok = (p < positions)[:, None] & (c < C)[None, :]
    at = p[:, None] * C + c[None, :]
    dt = OUT.dtype.element_ty
    x = tl.load(X + b * stride_xb + at, mask=ok, other=0.0).to(tl.float32)
    # F.normalize: divided by the norm, the norm no smaller than 1e-12.  A division a channel is most of what
    # the pass takes; a position's reciprocal, its quotient corrected once by the remainder (Markstein's), is
    # the correctly rounded quotient, and the pass three times as fast.
    norm = tl.maximum(tl.sqrt(tl.sum(x * x, 1)), 1e-12)[:, None]
    r = tl.math.div_rn(1.0, norm)
    q = x * r
    y = _rounded(tl.fma(tl.fma(-q, norm, x), r, q), dt)
    y = _rounded(y * scale, dt)
    y = _rounded(y * tl.load(GAMMA + c, mask=c < C, other=0.0).to(tl.float32)[None, :], dt)
    if SILU:
        y = y * tl.sigmoid(y)
    tl.store(OUT + b * stride_ob + at, y.to(dt), mask=ok)


@register("normed_channels", cuda)
def normed_channels(x, gamma, scale, silu, out) -> None:
    b, c = x.shape[:2]
    positions = x[0, 0].numel()
    x = x.contiguous(memory_format=torch.channels_last_3d) if x.dim() == 5 else x
    for t in (x, out):
        # Channels-last, each batch's positions dense: a dim of one has any stride.
        want = [1] + [c * t.shape[i + 1 :].numel() for i in range(2, t.dim())]
        if t.shape != x.shape or any(t.stride(i) != w for i, w in enumerate(want, 1) if t.shape[i] > 1):
            raise ValueError("normed_channels reads and writes frames channels-last, each batch's positions dense")
    block_c = triton.next_power_of_2(c)
    block_p = max(1, 4096 // block_c)
    _normed_channels[(triton.cdiv(positions, block_p), b)](
        x,
        gamma,
        out,
        float(scale),
        positions,
        x.stride(0),
        out.stride(0),
        C=c,
        SILU=bool(silu),
        BLOCK_P=block_p,
        BLOCK_C=block_c,
        num_warps=8,
    )
