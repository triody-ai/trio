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

from . import cuda, register


# Sizes that change with the batch are not specialized on: Triton would compile anew for each new
# remainder mod 16 (a request's first launch at a new size paid 0.4 s for it).
@triton.jit(do_not_specialize=["stride_tb", "NUM_QBLOCKS"])
def _attention(
    Q, K, V, O, CU, LENS, TABLES, scale,
    stride_qt, stride_qh,
    stride_kc, stride_kp, stride_kt, stride_kh,
    stride_vc, stride_vp, stride_vt, stride_vh,
    stride_ot, stride_oh,
    stride_tb,
    NUM_QBLOCKS,
    PPC: tl.constexpr, TPP: tl.constexpr, G: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr,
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
    q = tl.load(Q + q_rows[:, None] * stride_qt + head[:, None] * stride_qh + d[None, :], mask=row_ok[:, None], other=0.0)

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)

    last_tok = tl.minimum(nq - 1, ((mb + 1) * BLOCK_M - 1) // G)
    n_blocks = tl.cdiv(L - nq + last_tok + 1, BLOCK_N)
    kn = tl.arange(0, BLOCK_N)
    for j in range(0, n_blocks):
        # BLOCK_N keys a step, gathered from the pages they are on.
        kpos = j * BLOCK_N + kn
        k_ok = kpos < L
        page = tl.load(TABLES + b * stride_tb + kpos // TPP, mask=k_ok, other=0)
        # Chunk offsets exceed 2^31 elements in a large arena: keep them in 64 bits.
        base = (page // PPC).to(tl.int64) * stride_kc + (page % PPC) * stride_kp + (kpos % TPP) * stride_kt
        k = tl.load(K + base[:, None] + kvh * stride_kh + d[None, :], mask=k_ok[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where((kpos[None, :] <= qpos[:, None]) & k_ok[None, :] & row_ok[:, None], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        vbase = (page // PPC).to(tl.int64) * stride_vc + (page % PPC) * stride_vp + (kpos % TPP) * stride_vt
        v = tl.load(V + vbase[:, None] + kvh * stride_vh + d[None, :], mask=k_ok[:, None], other=0.0)
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_new

    out = acc / l_i[:, None]
    tl.store(O + q_rows[:, None] * stride_ot + head[:, None] * stride_oh + d[None, :], out.to(O.dtype.element_ty), mask=row_ok[:, None])


@register("attention", cuda)
def attention(q, k_cache, v_cache, cu_seqlens_q, seq_lens, block_tables, tokens_per_page, scale, max_seqlen_q):
    T, H, D = q.shape
    kvh = k_cache.shape[3]
    G = H // kvh
    B = seq_lens.shape[0]
    max_q = max_seqlen_q
    # Query rows per program (tokens x the group's heads): more for long prompts, so each block of keys
    # read is used by more queries; 128 rows of a large head would not fit the registers.
    block_m = 16 if max_q * G <= 16 else 64 if max_q * G <= 512 or D > 128 else 128
    nqb = triton.cdiv(max_q * G, block_m)
    out = torch.empty_like(q)
    _attention[(B * nqb, kvh)](
        q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_tables, scale,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        out.stride(0), out.stride(1),
        block_tables.stride(0),
        nqb,
        PPC=k_cache.shape[1], TPP=tokens_per_page, G=G, D=D, BLOCK_M=block_m, BLOCK_N=64 if D <= 128 else 32,
        num_warps=4 if block_m == 16 else 8,
    )
    return out


@triton.jit
def _write_kv(K, V, KC, VC, SLOTS, stride_kt, stride_vt, stride_kc, stride_kp, stride_ktok, stride_vc, stride_vp, stride_vtok, N: tl.constexpr, BLOCK: tl.constexpr):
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
        k, v, k_cache, v_cache, slots,
        k.stride(0), v.stride(0),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        N=n, BLOCK=triton.next_power_of_2(n),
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
    _rms_norm[(x.shape[0],)](x, weight, y, eps, x.stride(0), N=n, BLOCK=triton.next_power_of_2(n), num_warps=4 if n <= 1024 else 8)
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


@triton.jit(do_not_specialize=["n"])
def _silu_mul(G, U, Y, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    g = tl.load(G + i, mask=ok, other=0.0).to(tl.float32)
    u = tl.load(U + i, mask=ok, other=0.0).to(tl.float32)
    tl.store(Y + i, (g * tl.sigmoid(g) * u).to(Y.dtype.element_ty), mask=ok)


@register("silu_mul", cuda)
def silu_mul(gate, up):
    gate = gate.contiguous()
    up = up.contiguous()
    y = torch.empty_like(gate)
    n = gate.numel()
    _silu_mul[(triton.cdiv(n, 1024),)](gate, up, y, n, BLOCK=1024)
    return y
