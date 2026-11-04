"""Triton kernels for video sparse attention (`models.vsa`): tiles' means, and attention a tile at a time over the
tiles it picks.  A tile is a run of at most 64 rows of a sequence laid out in tiles, heads first ([heads, S, d]),
so that a tile of a head is one contiguous block; the tiles' sizes vary, and every load masks the rows past its
tile's end.  The dense tiles come first: their rows are one run, which every query attends to whole."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from . import cuda, register
from .dit import _rounded

#: The rows a tile holds at most, a block of the kernels (and as the kernels see it).
BLOCK = 64
ROWS = tl.constexpr(BLOCK)


@triton.jit
def _tile_means(X, STARTS, OUT, n, stride_x, stride_h, stride_s, D: tl.constexpr, BLOCK: tl.constexpr):
    """One tile of one head of one of the tensors (program axes: tile, head, which)."""
    t = tl.program_id(0)
    h = tl.program_id(1).to(tl.int64)
    w = tl.program_id(2).to(tl.int64)
    a = tl.load(STARTS + t)
    b = tl.load(STARTS + t + 1)
    rows = a + tl.arange(0, BLOCK)
    d = tl.arange(0, D)
    x = tl.load(X + w * stride_x + h * stride_h + rows[:, None].to(tl.int64) * stride_s + d[None, :],
                mask=(rows < b)[:, None], other=0.0)
    out = OUT + ((w * tl.num_programs(1) + h) * n + t) * D + d
    tl.store(out, tl.sum(x.to(tl.float32), 0) / (b - a).to(tl.float32))


@register("tile_means", cuda)
def tile_means(xs: tuple[torch.Tensor, ...], starts: torch.Tensor) -> tuple[torch.Tensor, ...]:
    x = xs[0]
    heads, _, d = x.shape
    n = starts.numel() - 1
    assert all(y.shape == x.shape and y.stride() == x.stride() for y in xs) and x.stride(2) == 1
    assert d == triton.next_power_of_2(d)
    # Views of one buffer at even steps (as `qkv_heads` lays q, k and v out) are one launch.
    step = xs[1].data_ptr() - x.data_ptr() if len(xs) > 1 else 0
    even = all(y.data_ptr() - x.data_ptr() == i * step for i, y in enumerate(xs)) and step % x.element_size() == 0
    groups = [xs] if even else [(y,) for y in xs]
    out = []
    for g in groups:
        o = torch.empty((len(g), heads, n, d), dtype=torch.float32, device=x.device)
        _tile_means[(n, heads, len(g))](g[0], starts, o, n, step // x.element_size() if even else 0, x.stride(0),
                                        x.stride(1), D=d, BLOCK=BLOCK, num_warps=4)
        out += o.unbind(0)
    return tuple(out)


@triton.jit
def _step(q, k, v, ok, m_i, l_i, acc, scale):
    """One block of keys into a block of queries' online softmax (float32, exp2 of scores scaled by log2(e)):
    `ok` [keys] the keys that are there."""
    s = tl.where(ok[None, :], tl.dot(q, tl.trans(k)) * scale, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    p = tl.math.exp2(s - m_new[:, None])
    alpha = tl.math.exp2(m_i - m_new)
    l_i = l_i * alpha + tl.sum(p, 1)
    return m_new, l_i, tl.dot(p.to(v.dtype), v, acc * alpha[:, None])


@triton.jit
def _finish(acc, l_i, rows, mine, h, qt, n, GATE, COMP, OUT, stride_g, stride_o, D: tl.constexpr,
            GATED: tl.constexpr):
    """The output rows: the fine attention as its dtype, plus the gate times the tile's compressed attention."""
    d = tl.arange(0, D)
    dt = OUT.dtype.element_ty
    o = acc / l_i[:, None]
    out = rows[:, None].to(tl.int64)
    if GATED:
        o = _rounded(o, dt)
        cmp = tl.load(COMP + (h.to(tl.int64) * n + qt) * D + d).to(tl.float32)
        g = tl.load(GATE + out * stride_g + h * D + d[None, :], mask=mine[:, None], other=0.0).to(tl.float32)
        o = o + cmp[None, :] * g
    tl.store(OUT + out * stride_o + h * D + d[None, :], o.to(dt), mask=mine[:, None])


def _descriptors(nargs):
    for name in ("Q", "K", "V"):
        if isinstance(nargs[name], TensorDescriptor):
            nargs[name].block_shape = [BLOCK, nargs["D"]]


@triton.autotune(configs=[triton.Config({}, num_warps=w, num_stages=s, pre_hook=_descriptors)
                          for w in (4, 8) for s in (2, 3)], key=["D", "GATED"])
@triton.jit
def _tile_attention_tma(Q, K, V, STARTS, TOP, GATE, COMP, OUT, n, m, KEEP, S, scale, stride_g, stride_o,
                        D: tl.constexpr, GATED: tl.constexpr):
    """One tile of one head's queries (program axes: tile, head), q, k and v read by TMA as [heads * S, d]: a dense
    tile's over every row, 64 at a time; a video tile's over the dense rows (the first n - m tiles'), then the KEEP
    tiles TOP names for it."""
    qt = tl.program_id(0)
    h = tl.program_id(1)
    a = tl.load(STARTS + qt)
    b = tl.load(STARTS + qt + 1)
    r = tl.arange(0, ROWS)
    rows = a + r
    base = h * S
    q = Q.load([base + a, 0])
    m_i = tl.full([ROWS], float("-inf"), tl.float32)
    l_i = tl.zeros([ROWS], tl.float32)
    acc = tl.zeros([ROWS, D], tl.float32)
    picked = qt >= n - m
    end = tl.where(picked, tl.load(STARTS + n - m), S)
    for j in range(0, end, ROWS):
        m_i, l_i, acc = _step(q, K.load([base + j, 0]), V.load([base + j, 0]), (j + r) < end, m_i, l_i, acc, scale)
    if picked:
        top = TOP + (h * m + qt - (n - m)).to(tl.int64) * KEEP
        for j in range(0, KEEP):
            lo = tl.load(STARTS + tl.load(top + j))
            hi = tl.load(STARTS + tl.load(top + j) + 1)
            m_i, l_i, acc = _step(q, K.load([base + lo, 0]), V.load([base + lo, 0]), (lo + r) < hi, m_i, l_i, acc,
                                  scale)
    _finish(acc, l_i, rows, rows < b, h, qt, n, GATE, COMP, OUT, stride_g, stride_o, D, GATED)


@triton.autotune(configs=[triton.Config({}, num_warps=w, num_stages=s) for w in (4, 8) for s in (2, 3, 4)],
                 key=["D", "GATED"])
@triton.jit
def _tile_attention(Q, K, V, STARTS, TOP, GATE, COMP, OUT, n, m, KEEP, scale, stride_h, stride_s, stride_g,
                    stride_o, D: tl.constexpr, GATED: tl.constexpr):
    """`_tile_attention_tma` by pointers, where there is no TMA (before Hopper): a tile a block, dense ones first."""
    qt = tl.program_id(0)
    h = tl.program_id(1)
    prefix = n - m
    a = tl.load(STARTS + qt)
    b = tl.load(STARTS + qt + 1)
    r = tl.arange(0, ROWS)
    d = tl.arange(0, D)
    rows = a + r
    mine = rows < b
    head = h.to(tl.int64) * stride_h
    q = tl.load(Q + head + rows[:, None].to(tl.int64) * stride_s + d[None, :], mask=mine[:, None], other=0.0)
    m_i = tl.full([ROWS], float("-inf"), tl.float32)
    l_i = tl.zeros([ROWS], tl.float32)
    acc = tl.zeros([ROWS, D], tl.float32)
    picked = qt >= prefix
    count = tl.where(picked, prefix + KEEP, n)
    top = TOP + (h * m + qt - prefix).to(tl.int64) * KEEP
    for j in range(0, count):
        kt = tl.where(picked & (j >= prefix), tl.load(top + j - prefix, mask=picked & (j >= prefix), other=0), j)
        c = tl.load(STARTS + kt)
        cols = c + r
        theirs = cols < tl.load(STARTS + kt + 1)
        at = head + cols[:, None].to(tl.int64) * stride_s + d[None, :]
        k = tl.load(K + at, mask=theirs[:, None], other=0.0)
        v = tl.load(V + at, mask=theirs[:, None], other=0.0)
        m_i, l_i, acc = _step(q, k, v, theirs, m_i, l_i, acc, scale)
    _finish(acc, l_i, rows, mine, h, qt, n, GATE, COMP, OUT, stride_g, stride_o, D, GATED)


def _tma(device: torch.device) -> bool:
    return torch.cuda.get_device_capability(device)[0] >= 9


@register("tile_attention", cuda)
def tile_attention(q, k, v, starts, top, gate=None, compressed=None):
    heads, S, d = q.shape
    n, m, keep = starts.numel() - 1, top.shape[1], top.shape[2]
    assert q.stride() == k.stride() == v.stride() and q.stride(2) == 1 and d == triton.next_power_of_2(d)
    out = torch.empty((S, heads, d), dtype=q.dtype, device=q.device)
    gated = gate is not None
    if gated:
        assert gate.stride(1) == d and gate.stride(2) == 1 and compressed.is_contiguous()
    g, c = (gate, compressed) if gated else (q, q)
    scale = math.log2(math.e) / math.sqrt(d)
    stride_g = gate.stride(0) if gated else 0
    top = top.contiguous()
    if _tma(q.device) and q.stride(1) == d and q.stride(0) == S * d:  # each a [heads * S, d] matrix
        Q, K, V = (TensorDescriptor(x, shape=[heads * S, d], strides=[d, 1], block_shape=[BLOCK, d])
                   for x in (q, k, v))
        _tile_attention_tma[(n, heads)](Q, K, V, starts, top, g, c, out, n, m, keep, S, scale, stride_g,
                                        out.stride(0), D=d, GATED=gated)
    else:
        _tile_attention[(n, heads)](q, k, v, starts, top, g, c, out, n, m, keep, scale, q.stride(0),
                                    q.stride(1), stride_g, out.stride(0), D=d, GATED=gated)
    return out
