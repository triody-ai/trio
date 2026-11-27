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

from .dit import _rounded
from .flash import blackwell, fa4
from .registry import cuda, register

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
    x = tl.load(
        X + w * stride_x + h * stride_h + rows[:, None].to(tl.int64) * stride_s + d[None, :],
        mask=(rows < b)[:, None],
        other=0.0,
    )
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
        _tile_means[(n, heads, len(g))](
            g[0],
            starts,
            o,
            n,
            step // x.element_size() if even else 0,
            x.stride(0),
            x.stride(1),
            D=d,
            BLOCK=BLOCK,
            num_warps=4,
        )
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
def _finish(acc, l_i, rows, mine, h, qt, n, GATE, COMP, OUT, stride_g, stride_o, D: tl.constexpr, GATED: tl.constexpr):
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


@triton.jit
def _bounds(j, nd, end, top, STARTS):
    """Key block j's rows [lo, hi): the dense rows', 64 at a time (j < nd), or the (j - nd)-th pick's tile."""
    dense = j < nd
    t = tl.load(top + j - nd, mask=j >= nd, other=0)
    lo = tl.where(dense, j * ROWS, tl.load(STARTS + t))
    hi = tl.where(dense, tl.minimum(j * ROWS + ROWS, end), tl.load(STARTS + t + 1))
    return lo, hi


@triton.autotune(
    configs=[triton.Config({}, num_warps=w, num_stages=s, pre_hook=_descriptors) for w in (4, 8) for s in (1, 2, 3)],
    key=["D", "GATED"],
)
@triton.jit
def _tile_attention_tma(
    Q,
    K,
    V,
    STARTS,
    TOP,
    GATE,
    COMP,
    OUT,
    first,
    n,
    m,
    KEEP,
    S,
    scale,
    stride_g,
    stride_o,
    D: tl.constexpr,
    GATED: tl.constexpr,
):
    """One tile of one head's queries (program axes: tile from `first`, head), q, k and v read by TMA as
    [heads * S, d], over its key blocks in one loop: a dense tile's every row, 64 at a time; a video tile's the
    dense rows (the first n - m tiles'), then the KEEP tiles TOP names for it.  The next block's QK is issued
    before this block's softmax, so that the tensor cores run under it."""
    qt = tl.program_id(0) + first
    h = tl.program_id(1)
    prefix = n - m
    a = tl.load(STARTS + qt)
    b = tl.load(STARTS + qt + 1)
    r = tl.arange(0, ROWS)
    base = h * S
    q = Q.load([base + a, 0])
    m_i = tl.full([ROWS], float("-inf"), tl.float32)
    l_i = tl.zeros([ROWS], tl.float32)
    acc = tl.zeros([ROWS, D], tl.float32)
    picked = qt >= prefix
    end = tl.where(picked, tl.load(STARTS + prefix), S)
    nd = tl.cdiv(end, ROWS)
    total = nd + tl.where(picked, KEEP, 0)
    top = TOP + (h * m + tl.maximum(qt - prefix, 0)).to(tl.int64) * KEEP
    lo, hi = _bounds(0, nd, end, top, STARTS)
    s = tl.dot(q, tl.trans(K.load([base + lo, 0])))
    for j in range(0, total):
        v = V.load([base + lo, 0])
        lo_n, hi_n = _bounds(tl.minimum(j + 1, total - 1), nd, end, top, STARTS)
        s_n = tl.dot(q, tl.trans(K.load([base + lo_n, 0])))  # the next block's, under this one's softmax
        x = tl.where(((lo + r) < hi)[None, :], s * scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(x, 1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(x - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
        m_i = m_new
        s = s_n
        lo = lo_n
        hi = hi_n
    rows = a + r
    _finish(acc, l_i, rows, rows < b, h, qt, n, GATE, COMP, OUT, stride_g, stride_o, D, GATED)


@triton.autotune(
    configs=[triton.Config({}, num_warps=w, num_stages=s) for w in (4, 8) for s in (2, 3, 4)], key=["D", "GATED"]
)
@triton.jit
def _tile_attention(
    Q,
    K,
    V,
    STARTS,
    TOP,
    GATE,
    COMP,
    OUT,
    n,
    m,
    KEEP,
    scale,
    stride_h,
    stride_s,
    stride_g,
    stride_o,
    D: tl.constexpr,
    GATED: tl.constexpr,
):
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
def tile_attention(q, k, v, starts, top, gate=None, compressed=None, dense_rows=None):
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
    if not (_tma(q.device) and q.stride(1) == d and q.stride(0) == S * d):  # each a [heads * S, d] matrix
        _tile_attention[(n, heads)](
            q,
            k,
            v,
            starts,
            top,
            g,
            c,
            out,
            n,
            m,
            keep,
            scale,
            q.stride(0),
            q.stride(1),
            stride_g,
            out.stride(0),
            D=d,
            GATED=gated,
        )
        return out
    # The dense rows' queries attend to every row: FlashAttention-4's, where it runs, at its rate.
    first = n - m if dense_rows is not None and blackwell(q.device) else 0
    if first:
        P = dense_rows
        o = fa4().flash_attn_func(q[:, :P].transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None])
        o = (o[0] if isinstance(o, tuple) else o)[0]
        if gated:
            tile = torch.repeat_interleave(
                torch.arange(first, device=q.device), starts[: first + 1].diff().long(), output_size=P
            )
            o = torch.addcmul(o.float(), compressed[:, tile].transpose(0, 1).float(), gate[:P].float()).to(q.dtype)
        out[:P] = o
    Q, K, V = (TensorDescriptor(x, shape=[heads * S, d], strides=[d, 1], block_shape=[BLOCK, d]) for x in (q, k, v))
    _tile_attention_tma[(n - first, heads)](
        Q, K, V, starts, top, g, c, out, first, n, m, keep, S, scale, stride_g, out.stride(0), D=d, GATED=gated
    )
    return out


@triton.jit
def _tile_topk(SCORES, OUT, n, a, m, KEEP, rows, R: tl.constexpr, BLOCK: tl.constexpr):
    """R rows of video query tiles (program axis: block of rows over heads x m): each row's KEEP highest scores
    among its m video columns, by a binary search on the scores' bits for the KEEP-th highest (no sort), ties
    taken lowest column first; their columns + a, ascending."""
    row = tl.program_id(0) * R + tl.arange(0, R)
    ok_row = row < rows
    h = row // m
    qi = row % m
    i = tl.arange(0, BLOCK)
    x = tl.load(
        SCORES + ((h.to(tl.int64) * n + a + qi) * n + a)[:, None] + i[None, :],
        mask=ok_row[:, None] & (i < m)[None, :],
        other=float("-inf"),
    )
    bits = x.to(tl.int32, bitcast=True)
    # The scores' bits as unsigned keys ordered as the floats are; the greatest t with at least KEEP keys >= t,
    # a bit at a time from the top.
    key = (tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF) ^ -2147483648).to(tl.uint32, bitcast=True)
    t = tl.zeros([R], tl.uint32)
    for b in tl.static_range(31, -1, -1):
        cand = t | (1 << b)
        t = tl.where(tl.sum((key >= cand[:, None]).to(tl.int32), 1) >= KEEP, cand, t)
    above = key > t[:, None]
    tie = key == t[:, None]
    room = KEEP - tl.sum(above.to(tl.int32), 1)
    take = above | (tie & (tl.cumsum(tie.to(tl.int32), 1) <= room[:, None]))
    at = tl.cumsum(take.to(tl.int32), 1) - 1
    tl.store(
        OUT + row.to(tl.int64)[:, None] * KEEP + at,
        (i + a)[None, :].to(tl.int32) + tl.zeros([R, BLOCK], tl.int32),
        mask=take & ok_row[:, None],
    )


@register("tile_topk", cuda)
def tile_topk(scores: torch.Tensor, a: int, keep: int) -> torch.Tensor:
    heads, n, _ = scores.shape
    m = n - a
    out = torch.empty((heads, m, keep), dtype=torch.int32, device=scores.device)
    R = 2
    _tile_topk[(triton.cdiv(heads * m, R),)](
        scores.contiguous(), out, n, a, m, keep, heads * m, R=R, BLOCK=triton.next_power_of_2(m), num_warps=4
    )
    return out
