"""Triton kernels for video sparse attention (`models.vsa`): tiles' means, and attention a tile at a time over the
tiles it picks.  A tile is a run of at most 64 rows of a sequence laid out in tiles, heads first ([heads, S, d]),
so that a tile of a head is one contiguous block; the tiles' sizes vary, and every load masks the rows past its
tile's end."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from . import cuda, register
from .dit import _rounded

#: The rows a tile holds at most, a block of the kernels.
BLOCK = 64


@triton.jit
def _tile_means(X, STARTS, OUT, n, stride_h, stride_s, D: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    h = tl.program_id(1).to(tl.int64)
    a = tl.load(STARTS + t)
    b = tl.load(STARTS + t + 1)
    rows = a + tl.arange(0, BLOCK)
    d = tl.arange(0, D)
    x = tl.load(X + h * stride_h + rows[:, None].to(tl.int64) * stride_s + d[None, :], mask=(rows < b)[:, None],
                other=0.0)
    tl.store(OUT + (h * n + t) * D + d, tl.sum(x.to(tl.float32), 0) / (b - a).to(tl.float32))


@register("tile_means", cuda)
def tile_means(x: torch.Tensor, starts: torch.Tensor) -> torch.Tensor:
    heads, _, d = x.shape
    n = starts.numel() - 1
    assert x.stride(2) == 1 and d == triton.next_power_of_2(d)
    out = torch.empty((heads, n, d), dtype=torch.float32, device=x.device)
    _tile_means[(n, heads)](x, starts, out, n, x.stride(0), x.stride(1), D=d, BLOCK=BLOCK, num_warps=4)
    return out


@triton.autotune(configs=[triton.Config({}, num_warps=w, num_stages=s) for w in (4, 8) for s in (2, 3, 4)],
                 key=["D", "GATED"])
@triton.jit
def _tile_attention(Q, K, V, STARTS, PICKS, GATE, COMP, OUT, n, m, L, scale, stride_h, stride_s, stride_g, stride_o,
                    D: tl.constexpr, BLOCK: tl.constexpr, GATED: tl.constexpr):
    """One tile of one head's queries (program axes: tile, head) over every tile if it is one of the first n - m,
    else over the L tiles PICKS names for it; online softmax in float32, exp2 of scores scaled by log2(e)."""
    qt = tl.program_id(0)
    h = tl.program_id(1)
    prefix = n - m
    a = tl.load(STARTS + qt)
    b = tl.load(STARTS + qt + 1)
    r = tl.arange(0, BLOCK)
    d = tl.arange(0, D)
    rows = a + r
    mine = rows < b
    head = h.to(tl.int64) * stride_h
    q = tl.load(Q + head + rows[:, None].to(tl.int64) * stride_s + d[None, :], mask=mine[:, None], other=0.0)
    m_i = tl.full([BLOCK], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK], tl.float32)
    acc = tl.zeros([BLOCK, D], tl.float32)
    picked = qt >= prefix
    count = tl.where(picked, L, n)
    pk = PICKS + (h * m + qt - prefix).to(tl.int64) * L
    for j in range(0, count):
        kt = tl.where(picked, tl.load(pk + j, mask=picked, other=0), j)
        c = tl.load(STARTS + kt)
        e = tl.load(STARTS + kt + 1)
        cols = c + r
        theirs = cols < e
        at = head + cols[:, None].to(tl.int64) * stride_s + d[None, :]
        k = tl.load(K + at, mask=theirs[:, None], other=0.0)
        s = tl.where(theirs[None, :], tl.dot(q, tl.trans(k)) * scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.math.exp2(s - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + at, mask=theirs[:, None], other=0.0)
        acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
        m_i = m_new
    dt = OUT.dtype.element_ty
    o = acc / l_i[:, None]
    out = rows[:, None].to(tl.int64)
    if GATED:  # the fine output as its dtype, then plus the gate times the tile's compressed attention
        o = _rounded(o, dt)
        cmp = tl.load(COMP + (h.to(tl.int64) * n + qt) * D + d).to(tl.float32)
        g = tl.load(GATE + out * stride_g + h * D + d[None, :], mask=mine[:, None], other=0.0).to(tl.float32)
        o = o + cmp[None, :] * g
    tl.store(OUT + out * stride_o + h * D + d[None, :], o.to(dt), mask=mine[:, None])


@register("tile_attention", cuda)
def tile_attention(q, k, v, starts, picks, gate=None, compressed=None):
    heads, S, d = q.shape
    n, m, L = starts.numel() - 1, picks.shape[1], picks.shape[2]
    assert q.stride() == k.stride() == v.stride() and q.stride(2) == 1 and d == triton.next_power_of_2(d)
    out = torch.empty((S, heads, d), dtype=q.dtype, device=q.device)
    gated = gate is not None
    if gated:
        assert gate.stride(1) == d and gate.stride(2) == 1 and compressed.is_contiguous()
    _tile_attention[(n, heads)](q, k, v, starts, picks.contiguous(), gate if gated else q,
                                compressed if gated else q, out, n, m, L, math.log2(math.e) / math.sqrt(d),
                                q.stride(0), q.stride(1), gate.stride(0) if gated else 0, out.stride(0), D=d,
                                BLOCK=BLOCK, GATED=gated)
    return out
