"""Triton kernels over paged KV.

One attention kernel serves prefill and decode: queries are packed
varlen, keys live in pages addressed by (chunk, slot).  The query heads of
one KV group share the M dimension of a program, so a decode row with
four query heads per KV head fills four rows of the tile instead of one.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .registry import cuda, register


# Sizes that change with the batch are not specialized on: Triton would compile anew for each new
# remainder mod 16 (a session's first batch at a new size paid 0.4 s for it).
@triton.jit(do_not_specialize=["stride_tb", "NUM_QBLOCKS"])
def _attention(
    Q,
    K,
    V,
    O,
    CU,
    LENS,
    TABLES,
    HOLES,
    QB,
    scale,
    stride_qt,
    stride_qh,
    stride_bt,
    stride_bh,
    stride_kc,
    stride_kp,
    stride_kt,
    stride_kh,
    stride_vc,
    stride_vp,
    stride_vt,
    stride_vh,
    stride_ot,
    stride_oh,
    stride_tb,
    NUM_QBLOCKS,
    WINDOW,
    PPC: tl.constexpr,
    TPP: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    HOLE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    kvh = tl.program_id(1)
    b = pid // NUM_QBLOCKS
    mb = pid % NUM_QBLOCKS
    q_start = tl.load(CU + b)
    nq = tl.load(CU + b + 1) - q_start
    if mb * BLOCK_M >= nq * G:
        return  # past the row's queries (the grid is sized for the longest row; a graph's spare rows have none)
    L = tl.load(LENS + b)

    rows = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    tok = rows // G
    head = kvh * G + rows % G
    row_ok = tok < nq
    qpos = L - nq + tok
    d = tl.arange(0, D)
    q_rows = (q_start + tok).to(tl.int64)
    q = tl.load(
        Q + q_rows[:, None] * stride_qt + head[:, None] * stride_qh + d[None, :], mask=row_ok[:, None], other=0.0
    )
    if HOLE:  # the keys [lo, hi) are not seen, and those before lo are scored with the queries before
        lo = tl.load(HOLES + 2 * b)
        hi = tl.load(HOLES + 2 * b + 1)
        qb = tl.load(
            QB + q_rows[:, None] * stride_bt + head[:, None] * stride_bh + d[None, :], mask=row_ok[:, None], other=0.0
        )
    else:
        lo = 0
        hi = 0

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)

    last_tok = tl.minimum(nq - 1, ((mb + 1) * BLOCK_M - 1) // G)
    n_blocks = tl.cdiv(L - nq + last_tok + 1, BLOCK_N)
    kn = tl.arange(0, BLOCK_N)
    for j in range(0, n_blocks):
        kpos = j * BLOCK_N + kn
        k_ok = kpos < L
        page = tl.load(TABLES + b * stride_tb + kpos // TPP, mask=k_ok, other=0)
        # Chunk offsets exceed 2^31 elements in a large arena: keep them in 64 bits.
        base = (page // PPC).to(tl.int64) * stride_kc + (page % PPC) * stride_kp + (kpos % TPP) * stride_kt
        k = tl.load(K + base[:, None] + kvh * stride_kh + d[None, :], mask=k_ok[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        if HOLE:
            if j * BLOCK_N < lo:
                s = tl.where(kpos[None, :] < lo, tl.dot(qb, tl.trans(k)) * scale, s)
        seen = (kpos[None, :] <= qpos[:, None]) & ((WINDOW == 0) | (kpos[None, :] > qpos[:, None] - WINDOW))
        seen = seen & ((kpos[None, :] < lo) | (kpos[None, :] >= hi))
        s = tl.where(seen & k_ok[None, :] & row_ok[:, None], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        # A row with no key seen yet (a block wholly before its window) adds nothing, not exp(-inf + inf).
        m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_ref)
        p = tl.exp(s - m_ref[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        vbase = (page // PPC).to(tl.int64) * stride_vc + (page % PPC) * stride_vp + (kpos % TPP) * stride_vt
        v = tl.load(V + vbase[:, None] + kvh * stride_vh + d[None, :], mask=k_ok[:, None], other=0.0)
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_new

    out = acc / l_i[:, None]
    tl.store(
        O + q_rows[:, None] * stride_ot + head[:, None] * stride_oh + d[None, :],
        out.to(O.dtype.element_ty),
        mask=row_ok[:, None],
    )


@triton.jit(do_not_specialize=["stride_tb"])
def _decode_split(
    Q,
    K,
    V,
    PO,
    PL,
    CU,
    LENS,
    TABLES,
    HOLES,
    QB,
    scale,
    stride_qt,
    stride_qh,
    stride_bt,
    stride_bh,
    stride_kc,
    stride_kp,
    stride_kt,
    stride_kh,
    stride_vc,
    stride_vp,
    stride_vt,
    stride_vh,
    stride_tb,
    WINDOW,
    PPC: tl.constexpr,
    TPP: tl.constexpr,
    G: tl.constexpr,
    GP: tl.constexpr,
    D: tl.constexpr,
    S: tl.constexpr,
    HOLE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One query a row (decode): split `sp` of S over the row's keys, for the G heads of a KV head.  Writes
    the split's normalized output and log-sum-exp; _decode_merge weighs the splits together."""
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    sp = tl.program_id(2)
    n_kv = tl.num_programs(1)
    L = tl.load(LENS + b)
    tok = tl.load(CU + b).to(tl.int64)
    g = tl.arange(0, GP)
    g_ok = g < G
    d = tl.arange(0, D)
    q = tl.load(Q + tok * stride_qt + (kvh * G + g)[:, None] * stride_qh + d[None, :], mask=g_ok[:, None], other=0.0)
    if HOLE:
        h_lo = tl.load(HOLES + 2 * b)
        h_hi = tl.load(HOLES + 2 * b + 1)
        qb = tl.load(
            QB + tok * stride_bt + (kvh * G + g)[:, None] * stride_bh + d[None, :], mask=g_ok[:, None], other=0.0
        )
    else:
        h_lo = 0
        h_hi = 0
    per = tl.cdiv(tl.cdiv(L, S), BLOCK_N) * BLOCK_N
    lo = sp * per
    hi = tl.minimum(L, lo + per)
    m_i = tl.full([GP], float("-inf"), tl.float32)
    l_i = tl.zeros([GP], tl.float32)
    acc = tl.zeros([GP, D], tl.float32)
    kn = tl.arange(0, BLOCK_N)
    for start in range(lo, hi, BLOCK_N):
        kpos = start + kn
        k_ok = kpos < hi
        page = tl.load(TABLES + b * stride_tb + kpos // TPP, mask=k_ok, other=0)
        kbase = (page // PPC).to(tl.int64) * stride_kc + (page % PPC) * stride_kp + (kpos % TPP) * stride_kt
        k = tl.load(K + kbase[:, None] + kvh * stride_kh + d[None, :], mask=k_ok[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        if HOLE:
            if start < h_lo:
                s = tl.where(kpos[None, :] < h_lo, tl.dot(qb, tl.trans(k)) * scale, s)
        seen = k_ok & ((WINDOW == 0) | (kpos >= L - WINDOW)) & ((kpos < h_lo) | (kpos >= h_hi))
        s = tl.where(seen[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        # A row with no key seen yet (a block wholly before its window) adds nothing, not exp(-inf + inf).
        m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_ref)
        p = tl.exp(s - m_ref[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        vbase = (page // PPC).to(tl.int64) * stride_vc + (page % PPC) * stride_vp + (kpos % TPP) * stride_vt
        v = tl.load(V + vbase[:, None] + kvh * stride_vh + d[None, :], mask=k_ok[:, None], other=0.0)
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_new
    some = l_i > 0
    out = acc / tl.where(some, l_i, 1.0)[:, None]
    lse = tl.where(some, m_i + tl.log(tl.where(some, l_i, 1.0)), float("-inf"))
    at = ((b * n_kv + kvh) * S + sp) * GP + g
    tl.store(PO + at[:, None] * D + d[None, :], out)
    tl.store(PL + at, lse)


@triton.jit
def _decode_merge(
    PO, PL, O, CU, stride_ot, stride_oh, G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, S: tl.constexpr
):
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    n_kv = tl.num_programs(1)
    g = tl.arange(0, GP)
    d = tl.arange(0, D)
    first = (b * n_kv + kvh) * S * GP
    m = tl.full([GP], float("-inf"), tl.float32)
    for sp in range(S):
        m = tl.maximum(m, tl.load(PL + first + sp * GP + g))
    total = tl.zeros([GP], tl.float32)
    acc = tl.zeros([GP, D], tl.float32)
    for sp in range(S):
        w = tl.exp(tl.load(PL + first + sp * GP + g) - m)
        total += w
        acc += w[:, None] * tl.load(PO + (first + sp * GP + g)[:, None] * D + d[None, :])
    tok = tl.load(CU + b).to(tl.int64)
    out = acc / total[:, None]
    tl.store(
        O + tok * stride_ot + (kvh * G + g)[:, None] * stride_oh + d[None, :],
        out.to(O.dtype.element_ty),
        mask=(g < G)[:, None],
    )


#: Splits of a decode row's keys: a decode batch is rows x KV heads programs, a handful on a GPU of a hundred
#: and more multiprocessors, each walking the whole context alone.  Split, a long context fills the GPU.
DECODE_SPLITS = 16


def _decode(q, k_cache, v_cache, cu_seqlens_q, seq_lens, block_tables, tokens_per_page, scale, window, hole, q_before):
    T, H, D = q.shape
    kvh = k_cache.shape[3]
    G = H // kvh
    B = seq_lens.shape[0]
    GP = max(16, triton.next_power_of_2(G))
    S = DECODE_SPLITS
    parts = torch.empty(B * kvh * S * GP, D, dtype=torch.float32, device=q.device)
    lse = torch.empty(B * kvh * S * GP, dtype=torch.float32, device=q.device)
    out = torch.empty_like(q)
    _decode_split[(B, kvh, S)](
        q,
        k_cache,
        v_cache,
        parts,
        lse,
        cu_seqlens_q,
        seq_lens,
        block_tables,
        seq_lens if hole is None else hole,
        q_before,
        scale,
        q.stride(0),
        q.stride(1),
        q_before.stride(0),
        q_before.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        block_tables.stride(0),
        window,
        PPC=k_cache.shape[1],
        TPP=tokens_per_page,
        G=G,
        GP=GP,
        D=D,
        S=S,
        HOLE=hole is not None,
        BLOCK_N=64 if D <= 128 else 32,
        num_warps=4,
    )
    _decode_merge[(B, kvh)](
        parts, lse, out, cu_seqlens_q, out.stride(0), out.stride(1), G=G, GP=GP, D=D, S=S, num_warps=4
    )
    return out


@register("attention", cuda)
def attention(
    q,
    k_cache,
    v_cache,
    cu_seqlens_q,
    seq_lens,
    block_tables,
    tokens_per_page,
    scale,
    max_seqlen_q,
    window=0,
    hole=None,
    q_before=None,
):
    T, H, D = q.shape
    # With no queries before given, the keys before a hole are scored with the queries.
    q_before = q if q_before is None else q_before
    assert q_before.stride(2) == 1 and (hole is None or hole.is_contiguous())
    kvh = k_cache.shape[3]
    G = H // kvh
    B = seq_lens.shape[0]
    max_q = max_seqlen_q
    if max_q == 1 and T == B:  # decode: a query a row
        return _decode(
            q, k_cache, v_cache, cu_seqlens_q, seq_lens, block_tables, tokens_per_page, scale, window, hole, q_before
        )
    # Query rows per program (tokens x the group's heads): more for long prompts, so each block of keys
    # read is used by more queries; 128 rows of a large head would not fit the registers.
    block_m = 16 if max_q * G <= 16 else 64 if max_q * G <= 512 or D > 128 else 128
    block_n = 64 if D <= 128 else 32
    # A long FP32 prefill can require 128 KiB plus scratch. Workstation
    # GPUs with a smaller per-block limit must tile both operands.
    if (
        q.dtype == torch.float32
        and torch.cuda.get_device_properties(q.device).shared_memory_per_block_optin < 132 * 1024
    ):
        block_m = min(block_m, 64)
        block_n = min(block_n, 32)
    nqb = triton.cdiv(max_q * G, block_m)
    out = torch.empty_like(q)
    _attention[(B * nqb, kvh)](
        q,
        k_cache,
        v_cache,
        out,
        cu_seqlens_q,
        seq_lens,
        block_tables,
        seq_lens if hole is None else hole,
        q_before,
        scale,
        q.stride(0),
        q.stride(1),
        q_before.stride(0),
        q_before.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        out.stride(0),
        out.stride(1),
        block_tables.stride(0),
        nqb,
        window,
        PPC=k_cache.shape[1],
        TPP=tokens_per_page,
        G=G,
        D=D,
        HOLE=hole is not None,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4 if block_m == 16 else 8,
    )
    return out


@triton.jit
def _write_kv(
    K,
    V,
    KC,
    VC,
    SLOTS,
    stride_kt,
    stride_vt,
    stride_kc,
    stride_kp,
    stride_ktok,
    stride_vc,
    stride_vp,
    stride_vtok,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0)
    chunk = tl.load(SLOTS + t * 3)
    page = tl.load(SLOTS + t * 3 + 1)
    tok = tl.load(SLOTS + t * 3 + 2)
    i = tl.arange(0, BLOCK)
    ok = i < N
    k = tl.load(K + t * stride_kt + i, mask=ok)
    v = tl.load(V + t * stride_vt + i, mask=ok)
    tl.store(KC + chunk * stride_kc + page * stride_kp + tok * stride_ktok + i, k, mask=ok)
    tl.store(VC + chunk * stride_vc + page * stride_vp + tok * stride_vtok + i, v, mask=ok)


@register("write_kv", cuda)
def write_kv(k_cache, v_cache, k, v, slots):
    T, kvh, D = k.shape
    # Rows may be strided (views of a fused projection); heads within a row must be packed.
    for x in (k, v):
        assert x.stride(2) == 1 and x.stride(1) == D, "heads must be contiguous within a token"
    assert k_cache.stride(3) == D and v_cache.stride(3) == D
    n = kvh * D
    _write_kv[(T,)](
        k,
        v,
        k_cache,
        v_cache,
        slots,
        k.stride(0),
        v.stride(0),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        N=n,
        BLOCK=triton.next_power_of_2(n),
    )


@triton.jit
def _rms_norm(X, W, Y, eps, stride, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    ok = i < N
    x = tl.load(X + row * stride + i, mask=ok, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / N + eps)
    w = tl.load(W + i, mask=ok, other=0.0).to(tl.float32)
    tl.store(Y + row * stride + i, (x * inv * w).to(Y.dtype.element_ty), mask=ok)


@register("rms_norm", cuda)
def rms_norm(x, weight, eps):
    shape = x.shape
    x = x.reshape(-1, shape[-1])
    if not x.is_contiguous():
        x = x.contiguous()
    y = torch.empty_like(x)
    n = shape[-1]
    _rms_norm[(x.shape[0],)](
        x, weight, y, eps, x.stride(0), N=n, BLOCK=triton.next_power_of_2(n), num_warps=4 if n <= 1024 else 8
    )
    return y.view(shape)


@triton.jit
def _rope(X, COS, SIN, stride_t, stride_h, H: tl.constexpr, HALF: tl.constexpr):
    """Rotate the halves of every head of token t in place: x1' = x1 c - x2 s, x2' = x2 c + x1 s."""
    t = tl.program_id(0)
    h = tl.program_id(1)
    i = tl.arange(0, HALF)
    base = X + t * stride_t + h * stride_h
    x1 = tl.load(base + i).to(tl.float32)
    x2 = tl.load(base + HALF + i).to(tl.float32)
    c = tl.load(COS + t * HALF + i)
    s = tl.load(SIN + t * HALF + i)
    tl.store(base + i, (x1 * c - x2 * s).to(X.dtype.element_ty))
    tl.store(base + HALF + i, (x2 * c + x1 * s).to(X.dtype.element_ty))


@register("rope", cuda)
def rope(q, k, cos, sin):
    T, H, D = q.shape
    cos = cos.contiguous()
    sin = sin.contiguous()
    for x in (q, k):
        assert x.stride(2) == 1 and x.shape[2] == D
        _rope[(T, x.shape[1])](x, cos, sin, x.stride(0), x.stride(1), H=x.shape[1], HALF=D // 2)
    return q, k


@triton.jit
def _silu_mul(G, U, Y, stride_g, stride_u, n, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    g = tl.load(G + row * stride_g + i, mask=ok, other=0.0).to(tl.float32)
    u = tl.load(U + row * stride_u + i, mask=ok, other=0.0).to(tl.float32)
    tl.store(Y + row * n + i, (g * tl.sigmoid(g) * u).to(Y.dtype.element_ty), mask=ok)


@register("silu_mul", cuda)
def silu_mul(gate, up):
    """gate and up [..., n] may be the halves of one projection: rows are read where they are."""
    shape, n = gate.shape, gate.shape[-1]
    gate, up = gate.reshape(-1, n), up.reshape(-1, n)  # views when the rows are evenly strided
    if gate.stride(-1) != 1 or up.stride(-1) != 1:
        gate, up = gate.contiguous(), up.contiguous()
    y = torch.empty(gate.shape, dtype=gate.dtype, device=gate.device)
    _silu_mul[(triton.cdiv(n, 1024), gate.shape[0])](gate, up, y, gate.stride(0), up.stride(0), n, BLOCK=1024)
    return y.view(shape)


@triton.jit
def _add_rms_norm(X, DELTA, W, Y, eps, stride_x, stride_d, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    ok = i < N
    x = tl.load(X + row * stride_x + i, mask=ok, other=0.0) + tl.load(DELTA + row * stride_d + i, mask=ok, other=0.0)
    tl.store(X + row * stride_x + i, x, mask=ok)
    xf = x.to(tl.float32)
    inv = tl.rsqrt(tl.sum(xf * xf, 0) / N + eps)
    w = tl.load(W + i, mask=ok, other=0.0).to(tl.float32)
    tl.store(Y + row * N + i, (xf * inv * w).to(Y.dtype.element_ty), mask=ok)


@register("add_rms_norm", cuda)
def add_rms_norm(x, delta, weight, eps):
    """x [rows, n] (written in place) and delta [rows, n], rows evenly strided."""
    n = x.shape[-1]
    assert x.dim() == 2 and x.stride(-1) == 1 and delta.stride(-1) == 1
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _add_rms_norm[(x.shape[0],)](
        x,
        delta,
        weight,
        y,
        eps,
        x.stride(0),
        delta.stride(0),
        N=n,
        BLOCK=triton.next_power_of_2(n),
        num_warps=4 if n <= 1024 else 8,
    )
    return x, y


@triton.jit(do_not_specialize=["lo", "T"])
def _qk_norm_rope_kv(
    QKV, QW, KW, COS, SIN, Q, KC, VC, stride_row, lo, T, P, eps, H: tl.constexpr, KVH: tl.constexpr, D: tl.constexpr
):
    """One (token, head): a query head is normed, rotated and stored; a KV head's key is normed, rotated and
    written to the cache with its value."""
    i = tl.program_id(0)
    h = tl.program_id(1)
    HALF: tl.constexpr = D // 2
    d = tl.arange(0, HALF)
    pos = lo + i % T
    is_q = h < H
    if is_q:
        col = h * D
        w = QW
    else:
        col = H * D + (h - H) * D
        w = KW
    x1 = tl.load(QKV + i * stride_row + col + d).to(tl.float32)
    x2 = tl.load(QKV + i * stride_row + col + HALF + d).to(tl.float32)
    inv = tl.rsqrt((tl.sum(x1 * x1, 0) + tl.sum(x2 * x2, 0)) / D + eps)
    # Rounded between the norm and the rotation, as the two separate kernels (and transformers) round.
    x1 = (x1 * inv * tl.load(w + d).to(tl.float32)).to(Q.dtype.element_ty).to(tl.float32)
    x2 = (x2 * inv * tl.load(w + HALF + d).to(tl.float32)).to(Q.dtype.element_ty).to(tl.float32)
    c = tl.load(COS + pos * HALF + d)
    sn = tl.load(SIN + pos * HALF + d)
    y1 = (x1 * c - x2 * sn).to(Q.dtype.element_ty)
    y2 = (x2 * c + x1 * sn).to(Q.dtype.element_ty)
    if is_q:
        out = Q + (i * H + h) * D
        tl.store(out + d, y1)
        tl.store(out + HALF + d, y2)
    else:
        j = h - H
        slot = ((i // T) * P + pos) * KVH + j
        tl.store(KC + slot * D + d, y1)
        tl.store(KC + slot * D + HALF + d, y2)
        v = QKV + i * stride_row + (H + KVH) * D + j * D
        tl.store(VC + slot * D + d, tl.load(v + d))
        tl.store(VC + slot * D + HALF + d, tl.load(v + HALF + d))


@register("qk_norm_rope_kv", cuda)
def qk_norm_rope_kv(qkv, q_norm, k_norm, cos, sin, eps, heads, k_cache, v_cache, lo, T):
    BT = qkv.shape[0]
    _, P, kvh, D = k_cache.shape
    assert qkv.stride(-1) == 1 and k_cache.is_contiguous() and v_cache.is_contiguous()
    q = torch.empty(BT, heads, D, dtype=qkv.dtype, device=qkv.device)
    _qk_norm_rope_kv[(BT, heads + kvh)](
        qkv, q_norm, k_norm, cos, sin, q, k_cache, v_cache, qkv.stride(0), lo, T, P, eps, H=heads, KVH=kvh, D=D
    )
    return q


@triton.jit
def _gathered_pages(
    SRC, PAGES, OUT, C, W, stride_page, stride_run, stride_table, stride_row, stride_orun, BLOCK: tl.constexpr
):
    c = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    run = tl.program_id(1).to(tl.int64)
    at = tl.program_id(2)
    row, slot = at // W, at % W
    page = tl.load(PAGES + row * stride_table + slot).to(tl.int64)
    ok = c < C
    x = tl.load(SRC + page * stride_page + run * stride_run + c, mask=ok)
    tl.store(OUT + row.to(tl.int64) * stride_row + run * stride_orun + slot.to(tl.int64) * C + c, x, mask=ok)


@register("gather_pages", cuda)
def gather_pages(src: torch.Tensor, pages: torch.Tensor, out: torch.Tensor) -> None:
    n, runs, w, c = out.shape
    if src.stride(2) != 1 or src.stride(1) != c or out.stride(3) != 1 or out.stride(2) != c:
        raise ValueError("gather_pages copies runs whose elements are contiguous, a page's runs at a stride")
    block = 4096
    _gathered_pages[(triton.cdiv(c, block), runs, n * w)](
        src,
        pages,
        out,
        c,
        w,
        src.stride(0),
        src.stride(1),
        pages.stride(0),
        out.stride(0),
        out.stride(1),
        BLOCK=block,
        num_warps=8,
    )
