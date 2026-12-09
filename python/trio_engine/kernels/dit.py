"""Triton kernels for a diffusion transformer's passes over its rows of activations.

Each fuses what diffusers does in several elementwise passes into one read and one write, and rounds where
diffusers' passes round, as they write out each result (`reference.py` has the same ops written as those
passes): an elementwise one makes their bytes, one with a norm their bytes to an ulp, as its sum adds in its
own order.  Every row takes its own row of a modulation table [K, hidden], `which[row]`: a packed sequence's
text, its audio, its video and its conditions are modulated each by their time and their modality.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .registry import cuda, register


@triton.jit
def _rounded(x, dt: tl.constexpr):
    """x (float32) rounded to dt's precision, to nearest even, and kept in float32: the value a pass that writes
    it out in dt reads back.  On the bits for bfloat16, so that no compiler folds it into the next operation."""
    if dt == tl.bfloat16:
        b = x.to(tl.int32, bitcast=True)
        b = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) << 16
        return b.to(tl.float32, bitcast=True)
    else:
        return x.to(dt).to(tl.float32)


@triton.jit
def _modulated_norm(X, W, SHIFT, SCALE, WHICH, Y, eps, stride_x, stride_m, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    ok = i < N
    dt = Y.dtype.element_ty
    x = tl.load(X + row * stride_x + i, mask=ok, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / N + eps)
    w = tl.load(W + i, mask=ok, other=0.0).to(tl.float32)
    h = _rounded(x * inv * w, dt)
    m = tl.load(WHICH + row)
    scale = tl.load(SCALE + m * stride_m + i, mask=ok, other=0.0).to(tl.float32)
    shift = tl.load(SHIFT + m * stride_m + i, mask=ok, other=0.0).to(tl.float32)
    h = _rounded(h * _rounded(1.0 + scale, dt), dt)
    tl.store(Y + row * N + i, _rounded(h + shift, dt).to(dt), mask=ok)


@register("modulated_norm", cuda)
def modulated_norm(x, weight, eps, shift, scale, which):
    n, hidden = x.shape
    if x.stride(1) != 1:
        x = x.contiguous()
    y = torch.empty(n, hidden, dtype=x.dtype, device=x.device)
    _modulated_norm[(n,)](
        x,
        weight,
        shift,
        scale,
        which,
        y,
        eps,
        x.stride(0),
        shift.stride(0),
        N=hidden,
        BLOCK=triton.next_power_of_2(hidden),
        num_warps=4 if hidden <= 1024 else 8,
    )  # as rms_norm
    return y


@triton.jit
def _gated_add(X, H, GATE, WHICH, stride_x, stride_h, stride_m, n, alpha, BLOCK: tl.constexpr, SCALED: tl.constexpr):
    row = tl.program_id(1).to(tl.int64)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    dt = X.dtype.element_ty
    m = tl.load(WHICH + row).to(tl.int64)
    h = tl.load(H + row * stride_h + i, mask=ok, other=0.0).to(tl.float32)
    if SCALED:  # a GEMM's output short of its weight's scale
        h = _rounded(h * alpha, dt)
    g = tl.load(GATE + m * stride_m + i, mask=ok, other=0.0).to(tl.float32)
    x = tl.load(X + row * stride_x + i, mask=ok, other=0.0).to(tl.float32)
    tl.store(X + row * stride_x + i, _rounded(x + _rounded(h * g, dt), dt).to(dt), mask=ok)


@triton.jit
def _scaled_add(H, Y, SCALE, OUT, n, stride_h, stride_y, BLOCK: tl.constexpr):
    row = tl.program_id(1).to(tl.int64)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    h = tl.load(H + row * stride_h + i, mask=ok, other=0.0)
    y = tl.load(Y + row * stride_y + i, mask=ok, other=0.0).to(tl.float32)
    s = tl.load(SCALE + i, mask=ok, other=0.0)
    tl.store(OUT + row * n + i, h + y * s, mask=ok)


@register("scaled_add", cuda)
def scaled_add(h, y, scale):
    """`reference.scaled_add` in one pass: torch's addcmul promotes a bfloat16 y element by element, at a fifth of
    the bandwidth."""
    shape, n = h.shape, h.shape[-1]
    h2, y2 = h.reshape(-1, n), y.reshape(-1, n)
    if h2.stride(-1) != 1 or y2.stride(-1) != 1:
        h2, y2 = h2.contiguous(), y2.contiguous()
    out = torch.empty(h2.shape, dtype=torch.float32, device=h.device)
    _scaled_add[(triton.cdiv(n, 1024), h2.shape[0])](h2, y2, scale, out, n, h2.stride(0), y2.stride(0), BLOCK=1024)
    return out.view(shape)


@register("gated_add", cuda)
def gated_add(x, h, gate, which, alpha=1.0):
    n, hidden = x.shape
    _gated_add[(triton.cdiv(hidden, 1024), n)](
        x,
        h,
        gate,
        which,
        x.stride(0),
        h.stride(0),
        gate.stride(0),
        hidden,
        float(alpha),
        BLOCK=1024,
        SCALED=alpha != 1.0,
    )


@triton.jit
def _modulated_layer_norm(X, SHIFT, SCALE, WHICH, Y, eps, stride_x, stride_m, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, BLOCK)
    ok = i < N
    dt = Y.dtype.element_ty
    x = tl.load(X + row * stride_x + i, mask=ok, other=0.0).to(tl.float32)
    mean = tl.sum(x, 0) / N
    c = tl.where(ok, x - mean, 0.0)
    h = _rounded(c * tl.rsqrt(tl.sum(c * c, 0) / N + eps), dt)
    m = tl.load(WHICH + row).to(tl.int64)
    scale = tl.load(SCALE + m * stride_m + i, mask=ok, other=0.0).to(tl.float32)
    shift = tl.load(SHIFT + m * stride_m + i, mask=ok, other=0.0).to(tl.float32)
    h = _rounded(h * _rounded(1.0 + scale, dt), dt)
    tl.store(Y + row * N + i, _rounded(h + shift, dt).to(dt), mask=ok)


@register("modulated_layer_norm", cuda)
def modulated_layer_norm(x, eps, shift, scale, which):
    n, hidden = x.shape
    if x.stride(1) != 1:
        x = x.contiguous()
    y = torch.empty(n, hidden, dtype=x.dtype, device=x.device)
    _modulated_layer_norm[(n,)](
        x,
        shift,
        scale,
        which,
        y,
        eps,
        x.stride(0),
        shift.stride(0),
        N=hidden,
        BLOCK=triton.next_power_of_2(hidden),
        num_warps=4 if hidden <= 1024 else 8,
    )
    return y


@triton.jit
def _normed_rows(
    X,
    W,
    ROT,
    OUT,
    PAGE,
    eps,
    stride_x,
    stride_page,
    tokens,
    WIDTH: tl.constexpr,
    PAIRS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One row: its channels as pairs (2i, 2i + 1), BLOCK pairs; normed over WIDTH, turned when PAIRS > 0."""
    row = tl.program_id(0).to(tl.int64)
    p = tl.arange(0, BLOCK)
    ok = p < WIDTH // 2
    dt = OUT.dtype.element_ty
    src = X + row * stride_x + 2 * p
    a = tl.load(src, mask=ok, other=0.0).to(tl.float32)
    b = tl.load(src + 1, mask=ok, other=0.0).to(tl.float32)
    inv = tl.rsqrt((tl.sum(a * a, 0) + tl.sum(b * b, 0)) / WIDTH + eps)
    a = _rounded(_rounded(a * inv, dt) * tl.load(W + 2 * p, mask=ok, other=0.0).to(tl.float32), dt)
    b = _rounded(_rounded(b * inv, dt) * tl.load(W + 2 * p + 1, mask=ok, other=0.0).to(tl.float32), dt)
    if PAIRS > 0:  # in float64, as Wan turns them; rounded to float32 on the way back, as torch converts
        f = ROT + row * (2 * PAIRS) + 2 * (p % PAIRS)
        c = tl.load(f, mask=ok, other=0.0)
        s = tl.load(f + 1, mask=ok, other=0.0)
        a64, b64 = a.to(tl.float64), b.to(tl.float64)
        a, b = (a64 * c - b64 * s).to(tl.float32), (a64 * s + b64 * c).to(tl.float32)
    page = tl.load(PAGE + row // tokens).to(tl.int64)
    dst = OUT + page * stride_page + (row % tokens) * WIDTH + 2 * p
    tl.store(dst, a.to(dt), mask=ok)
    tl.store(dst + 1, b.to(dt), mask=ok)


@register("normed_rows", cuda)
def normed_rows(x, weight, eps, rot, out, page):
    n, width = x.shape
    if x.stride(1) != 1 or out.stride(2) != 1 or out.stride(1) != width:
        raise ValueError("normed_rows reads rows of x and writes rows of out whose channels are contiguous")
    pairs = 0 if rot is None else rot.shape[-1]
    rot = torch.view_as_real(rot) if rot is not None else x
    if pairs and not rot.is_contiguous():
        rot = rot.contiguous()
    _normed_rows[(n,)](
        x,
        weight,
        rot,
        out,
        page,
        eps,
        x.stride(0),
        out.stride(0),
        out.shape[1],
        WIDTH=width,
        PAIRS=pairs,
        BLOCK=triton.next_power_of_2(width // 2),
        num_warps=4,
    )


@triton.jit
def _qkv_rows(
    QKV,
    QN,
    KN,
    COS,
    SIN,
    rows,
    ok,
    i,
    which,
    j,
    eps,
    stride_row,
    stride_rope,
    D: tl.constexpr,
    ROT: tl.constexpr,
    dt: tl.constexpr,
):
    """Rows of one head of q, k or v (j: which * heads + head), as `qkv_heads` writes them, in float32: q and k
    RMS-normed over the head, then rotated."""
    src = QKV + rows[:, None] * stride_row + j * D
    x = tl.load(src + i[None, :], mask=ok, other=0.0).to(tl.float32)
    if which < 2:  # q or k: RMS-normed over the head, then rotated
        q = (which == 0).to(tl.float32)
        w = q * tl.load(QN + i, mask=i < D, other=0.0).to(tl.float32) + (1.0 - q) * tl.load(
            KN + i, mask=i < D, other=0.0
        ).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 1) / D + eps)[:, None]
        y = _rounded(x * inv * w[None, :], dt)
        if ROT > 0:
            first = i < ROT
            turned = i < 2 * ROT
            other = tl.where(first, i + ROT, i - ROT)  # the channel each rotates with
            xo = tl.load(src + other[None, :], mask=ok & turned[None, :], other=0.0).to(tl.float32)
            wo = q * tl.load(QN + other, mask=turned, other=0.0).to(tl.float32) + (1.0 - q) * tl.load(
                KN + other, mask=turned, other=0.0
            ).to(tl.float32)
            yo = _rounded(xo * inv * wo[None, :], dt)
            f = tl.where(first, i, i - ROT)[None, :]
            on = ok & turned[None, :]
            c = tl.load(COS + rows[:, None] * stride_rope + f, mask=on, other=0.0).to(tl.float32)
            s = tl.load(SIN + rows[:, None] * stride_rope + f, mask=on, other=0.0).to(tl.float32)
            a = _rounded(y * c, dt)
            b = _rounded(yo * s, dt)
            y = tl.where(turned[None, :], _rounded(tl.where(first[None, :], a - b, a + b), dt), y)
        x = y
    return x


@triton.jit(do_not_specialize=["n"])
def _qkv_heads(
    QKV,
    QN,
    KN,
    COS,
    SIN,
    OUT,
    eps,
    n,
    stride_row,
    stride_rope,
    HEADS: tl.constexpr,
    SHARE: tl.constexpr,
    D: tl.constexpr,
    ROT: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Rows [BLOCK_R] of one head of q, k or v (program axis 1: which * HEADS + head), to where they are sent."""
    j = tl.program_id(1)
    which, head = j // HEADS, j % HEADS
    rows = (tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
    i = tl.arange(0, BLOCK_D)
    ok = (rows < n)[:, None] & (i < D)[None, :]
    dt = OUT.dtype.element_ty
    x = _qkv_rows(QKV, QN, KN, COS, SIN, rows, ok, i, which, j, eps, stride_row, stride_rope, D, ROT, dt)
    # out [3, HEADS / SHARE, n, SHARE, D]: block (which, head // SHARE) is what that device attends with.
    dst = (
        OUT
        + which * (n * HEADS * D)
        + (head // SHARE) * (n * SHARE * D)
        + rows[:, None] * (SHARE * D)
        + (head % SHARE) * D
    )
    tl.store(dst + i[None, :], x.to(dt), mask=ok)


@register("qkv_heads", cuda)
def qkv_heads(qkv, q_norm, k_norm, eps, rope, size):
    n, d = qkv.shape[0], q_norm.shape[0]
    heads = qkv.shape[1] // (3 * d)
    out = torch.empty(3, size, n, heads // size, d, dtype=qkv.dtype, device=qkv.device)
    cos, sin = rope if rope is not None else (qkv, qkv)
    rot = cos.shape[-1] if rope is not None else 0
    _qkv_heads[(triton.cdiv(n, 16), 3 * heads)](
        qkv,
        q_norm,
        k_norm,
        cos,
        sin,
        out,
        eps,
        n,
        qkv.stride(0),
        cos.stride(0),
        HEADS=heads,
        SHARE=heads // size,
        D=d,
        ROT=rot,
        BLOCK_R=16,
        BLOCK_D=triton.next_power_of_2(d),
        num_warps=4,
    )
    return out.unbind(0)


@triton.jit
def _quantize_rows(X, Q, S, stride_x, K, MAX: tl.constexpr, BLOCK: tl.constexpr):
    """A row's largest magnitude, then the row over its scale as float8: `reference.quantize_rows`, its scales
    exactly and its codes but for a few in a thousand a step apart (the hardware's
    conversion)."""
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    amax = tl.zeros([BLOCK], dtype=tl.float32)
    for k in range(0, K, BLOCK):
        x = tl.load(X + row * stride_x + k + i, mask=k + i < K, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.abs(x))
    # The scale times the float32 1 / MAX and the row over it an IEEE division, as `reference.quantize_rows`
    # (Triton's default division approximates).
    scale = tl.maximum(tl.max(amax, 0) * (1.0 / MAX), 1e-12)
    tl.store(S + row, scale)
    for k in range(0, K, BLOCK):
        x = tl.load(X + row * stride_x + k + i, mask=k + i < K, other=0.0).to(tl.float32)
        q = tl.minimum(tl.maximum(tl.div_rn(x, scale), -MAX), MAX)
        tl.store(Q + row * K + k + i, q.to(Q.dtype.element_ty, fp_downcast_rounding="rtne"), mask=k + i < K)


@register("quantize_rows", cuda)
def quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`reference.quantize_rows` in one pass a row: read, its largest magnitude, scaled, written as float8."""
    from .reference import FP8_MAX

    m, k = x.shape
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    scale = torch.empty((m, 1), dtype=torch.float32, device=x.device)
    _quantize_rows[(m,)](x, q, scale, x.stride(0), k, MAX=FP8_MAX, BLOCK=1024, num_warps=4)
    return q, scale


@triton.jit
def _mx(x, row, c0, Q, S, K, tiles, MAX: tl.constexpr, BLOCK: tl.constexpr):
    """x [BLOCK] (float32), columns [c0, c0 + BLOCK) of a row, as MXFP8: each 32's largest magnitude, the least
    power of two that puts it within MAX (from the bits: `reference.mx_exponents`), the 32 times its inverse as
    float8 into Q [m, K], and the scale as e8m0 into S where cuBLAS reads it (`reference.mx_blocked`)."""
    G: tl.constexpr = BLOCK // 32
    cols = c0 + tl.arange(0, BLOCK)
    blocks = tl.reshape(x, [G, 32])
    y = tl.maximum(tl.div_rn(tl.max(tl.abs(blocks), 1), MAX), 1.1754943508222875e-38)  # 2^-126
    bits = y.to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    e = tl.minimum(tl.maximum(e, -126), 126)
    inv = ((127 - e) << 23).to(tl.float32, bitcast=True)  # 2^-e
    q = tl.minimum(tl.maximum(blocks * inv[:, None], -MAX), MAX)
    tl.store(
        Q + row.to(tl.int64) * K + cols,
        tl.reshape(q, [BLOCK]).to(Q.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=cols < K,
    )
    c = c0 // 32 + tl.arange(0, G)
    r = row % 128
    at = ((row // 128) * tiles + c // 4).to(tl.int64) * 512 + (r % 32) * 16 + (r // 32) * 4 + c % 4
    tl.store(S + at, (e + 127).to(tl.uint8), mask=c * 32 < K)


@triton.jit
def _quantize_mx(X, Q, S, stride_x, K, tiles, MAX: tl.constexpr, BLOCK: tl.constexpr):
    """BLOCK columns of a row (program axes: row, column block), as MXFP8 (`_mx`)."""
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + row.to(tl.int64) * stride_x + cols, mask=cols < K, other=0.0).to(tl.float32)
    _mx(x, row, tl.program_id(1) * BLOCK, Q, S, K, tiles, MAX, BLOCK)


def _mx_out(m: int, k: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Where an [m, k] MXFP8 operand goes: its codes, its blocked scales (zero, for the rows and columns cuBLAS
    reads past the operand's), and how many 4-column tiles of scales a row has."""
    from .reference import MX_BLOCK

    assert k % MX_BLOCK == 0
    tiles = -(-(k // MX_BLOCK) // 4)
    return (
        torch.empty((m, k), dtype=torch.float8_e4m3fn, device=device),
        torch.zeros(-(-m // 128) * 128 * tiles * 4, dtype=torch.uint8, device=device),
        tiles,
    )


def quantize_mx(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`reference.quantize_mx` in one pass, its scales laid out as cuBLAS reads them (`reference.mx_blocked`)."""
    from .reference import FP8_MAX

    m, k = x.shape
    q, scales, tiles = _mx_out(m, k, x.device)
    _quantize_mx[(m, triton.cdiv(k, 512))](x, q, scales, x.stride(0), k, tiles, MAX=FP8_MAX, BLOCK=512, num_warps=4)
    return q, scales.view(torch.float8_e8m0fnu)


@triton.jit
def _modulated_norm_mx(
    X,
    W,
    SHIFT,
    SCALE,
    WHICH,
    Q,
    S,
    eps,
    stride_x,
    stride_m,
    tiles,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    MAX: tl.constexpr,
):
    """`_modulated_norm`'s row, as its dtype, then as MXFP8 (`_mx`): the GEMM after it is all that reads it."""
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    ok = i < N
    dt = X.dtype.element_ty
    x = tl.load(X + row * stride_x + i, mask=ok, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / N + eps)
    w = tl.load(W + i, mask=ok, other=0.0).to(tl.float32)
    h = _rounded(x * inv * w, dt)
    m = tl.load(WHICH + row)
    scale = tl.load(SCALE + m * stride_m + i, mask=ok, other=0.0).to(tl.float32)
    shift = tl.load(SHIFT + m * stride_m + i, mask=ok, other=0.0).to(tl.float32)
    h = _rounded(h * _rounded(1.0 + scale, dt), dt)
    _mx(tl.where(ok, _rounded(h + shift, dt), 0.0), row, 0, Q, S, N, tiles, MAX, BLOCK)


@triton.jit
def _silu_mul_mx(G, U, Q, S, stride_g, stride_u, n, tiles, BLOCK: tl.constexpr, MAX: tl.constexpr):
    """`silu_mul`'s BLOCK columns of a row, as its dtype, then as MXFP8 (`_mx`)."""
    row = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    g = tl.load(G + row * stride_g + i, mask=ok, other=0.0).to(tl.float32)
    u = tl.load(U + row * stride_u + i, mask=ok, other=0.0).to(tl.float32)
    _mx(
        tl.where(ok, _rounded(g * tl.sigmoid(g) * u, G.dtype.element_ty), 0.0),
        row,
        tl.program_id(0) * BLOCK,
        Q,
        S,
        n,
        tiles,
        MAX,
        BLOCK,
    )


@triton.jit
def _fp4(x, row, c0, Q, S, K, tiles, BLOCK: tl.constexpr):
    """x [BLOCK] (float32), columns [c0, c0 + BLOCK) of a row, as NVFP4 (`reference.quantize_fp4`): each 16's
    scale its largest magnitude over 6 as e4m3, its values over it rounded to E2M1's nearest (ties to even), two
    a byte into Q [m, K / 2], the scales into S where cuBLAS reads them (`reference.mx_blocked`'s layout)."""
    G: tl.constexpr = BLOCK // 16
    blocks = tl.reshape(x, [G, 16])
    sc = tl.minimum(tl.div_rn(tl.max(tl.abs(blocks), 1), 6.0), 448.0).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    s = sc.to(tl.float32)
    y = tl.where(s[:, None] > 0, tl.div_rn(blocks, tl.where(s > 0, s, 1.0)[:, None]), 0.0)
    lo, hi = tl.split(tl.reshape(y, [BLOCK // 2, 2]))
    # Blackwell rounds two float32s to E2M1 and packs them in one instruction: nearest, ties to even, saturating.
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, $2, $1; cvt.u32.u8 $0, t; }",
        "=r,r,r",
        [lo, hi],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    cols = c0 // 2 + tl.arange(0, BLOCK // 2)
    tl.store(Q + row.to(tl.int64) * (K // 2) + cols, packed.to(tl.uint8), mask=cols < K // 2)
    c = c0 // 16 + tl.arange(0, G)
    r = row % 128
    at = ((row // 128) * tiles + c // 4).to(tl.int64) * 512 + (r % 32) * 16 + (r // 32) * 4 + c % 4
    tl.store(S + at, sc.to(tl.uint8, bitcast=True), mask=c * 16 < K)


def _fp4_out(m: int, k: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, int]:
    assert k % 64 == 0
    tiles = -(-(k // 16) // 4)
    return (
        torch.empty((m, k // 2), dtype=torch.uint8, device=device),
        torch.zeros(-(-m // 128) * 128 * tiles * 4, dtype=torch.uint8, device=device),
        tiles,
    )


@triton.jit
def _quantize_fp4(X, Q, S, stride_x, K, tiles, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + row.to(tl.int64) * stride_x + cols, mask=cols < K, other=0.0).to(tl.float32)
    _fp4(x, row, tl.program_id(1) * BLOCK, Q, S, K, tiles, BLOCK)


def quantize_fp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`reference.quantize_fp4` in one pass, its scales blocked as cuBLAS reads them."""
    m, k = x.shape
    q, scales, tiles = _fp4_out(m, k, x.device)
    _quantize_fp4[(m, triton.cdiv(k, 512))](x, q, scales, x.stride(0), k, tiles, BLOCK=512, num_warps=4)
    return q.view(torch.float4_e2m1fn_x2), scales.view(torch.float8_e4m3fn)


@triton.jit
def _modulated_norm_fp4(
    X, W, SHIFT, SCALE, WHICH, Q, S, eps, stride_x, stride_m, tiles, N: tl.constexpr, BLOCK: tl.constexpr
):
    """`_modulated_norm`'s row, as its dtype, then as NVFP4 (`_fp4`)."""
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    ok = i < N
    dt = X.dtype.element_ty
    x = tl.load(X + row * stride_x + i, mask=ok, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / N + eps)
    w = tl.load(W + i, mask=ok, other=0.0).to(tl.float32)
    h = _rounded(x * inv * w, dt)
    m = tl.load(WHICH + row)
    scale = tl.load(SCALE + m * stride_m + i, mask=ok, other=0.0).to(tl.float32)
    shift = tl.load(SHIFT + m * stride_m + i, mask=ok, other=0.0).to(tl.float32)
    h = _rounded(h * _rounded(1.0 + scale, dt), dt)
    _fp4(tl.where(ok, _rounded(h + shift, dt), 0.0), row, 0, Q, S, N, tiles, BLOCK)


@triton.jit
def _silu_mul_fp4(G, U, Q, S, stride_g, stride_u, n, tiles, alpha, BLOCK: tl.constexpr):
    """SwiGLU of a GEMM's output short of its weight's scale: silu(alpha g) (alpha u), as G's dtype, as NVFP4."""
    row = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    g = tl.load(G + row * stride_g + i, mask=ok, other=0.0).to(tl.float32) * alpha
    u = tl.load(U + row * stride_u + i, mask=ok, other=0.0).to(tl.float32) * alpha
    _fp4(
        tl.where(ok, _rounded(g * tl.sigmoid(g) * u, G.dtype.element_ty), 0.0),
        row,
        tl.program_id(0) * BLOCK,
        Q,
        S,
        n,
        tiles,
        BLOCK,
    )


def mx(device: torch.device) -> bool:
    """MXFP8 GEMMs: cuBLAS's on data-center Blackwell, a quarter faster at H3's shapes than a scale a row."""
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] == 10


@register("fp8_weights", mx)
def fp8_weights_mx(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return quantize_mx(w)


@register("fp8_weights", cuda)
def fp8_weights(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return quantize_rows(w)


@register("modulated_norm_mx", mx)
def modulated_norm_mx(x, weight, eps, shift, scale, which):
    from .reference import FP8_MAX

    n, hidden = x.shape
    if x.stride(1) != 1:
        x = x.contiguous()
    q, scales, tiles = _mx_out(n, hidden, x.device)
    _modulated_norm_mx[(n,)](
        x,
        weight,
        shift,
        scale,
        which,
        q,
        scales,
        eps,
        x.stride(0),
        shift.stride(0),
        tiles,
        N=hidden,
        BLOCK=triton.next_power_of_2(hidden),
        MAX=FP8_MAX,
        num_warps=8,
    )
    return q, scales.view(torch.float8_e8m0fnu)


@register("silu_mul_mx", mx)
def silu_mul_mx(gate, up):
    from .reference import FP8_MAX

    n = gate.shape[-1]
    gate, up = gate.reshape(-1, n), up.reshape(-1, n)
    if gate.stride(-1) != 1 or up.stride(-1) != 1:
        gate, up = gate.contiguous(), up.contiguous()
    q, scales, tiles = _mx_out(gate.shape[0], n, gate.device)
    _silu_mul_mx[(triton.cdiv(n, 2048), gate.shape[0])](
        gate, up, q, scales, gate.stride(0), up.stride(0), n, tiles, BLOCK=2048, MAX=FP8_MAX, num_warps=4
    )
    return q, scales.view(torch.float8_e8m0fnu)


@register("fp4_weights", mx)
def fp4_weights(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    g = max(w.abs().amax().float().item() / (6.0 * 448.0), 1e-30)
    return (*quantize_fp4(w.float() / g), g)  # float32 in: the weight over g, not rounded again


@register("modulated_norm_fp4", mx)
def modulated_norm_fp4(x, weight, eps, shift, scale, which):
    n, hidden = x.shape
    if x.stride(1) != 1:
        x = x.contiguous()
    q, scales, tiles = _fp4_out(n, hidden, x.device)
    _modulated_norm_fp4[(n,)](
        x,
        weight,
        shift,
        scale,
        which,
        q,
        scales,
        eps,
        x.stride(0),
        shift.stride(0),
        tiles,
        N=hidden,
        BLOCK=triton.next_power_of_2(hidden),
        num_warps=8,
    )
    return q.view(torch.float4_e2m1fn_x2), scales.view(torch.float8_e4m3fn)


@register("silu_mul_fp4", mx)
def silu_mul_fp4(gate, up, alpha):
    n = gate.shape[-1]
    gate, up = gate.reshape(-1, n), up.reshape(-1, n)
    q, scales, tiles = _fp4_out(gate.shape[0], n, gate.device)
    _silu_mul_fp4[(triton.cdiv(n, 2048), gate.shape[0])](
        gate, up, q, scales, gate.stride(0), up.stride(0), n, tiles, float(alpha), BLOCK=2048, num_warps=4
    )
    return q.view(torch.float4_e2m1fn_x2), scales.view(torch.float8_e4m3fn)


@register("fp4_gemm", mx)
def fp4_gemm(x, x_scale, w, w_scale, dtype):
    """`reference.fp4_gemm` on the tensor cores: cuBLAS's NVFP4 GEMM, scales blocked."""
    return torch._scaled_mm(x, w.T, scale_a=x_scale, scale_b=w_scale, out_dtype=dtype)


@register("fp8_gemm", cuda)
def fp8_gemm(
    x: torch.Tensor, x_scale: torch.Tensor, w: torch.Tensor, w_scale: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """`reference.fp8_gemm` on the tensor cores, torch._scaled_mm: MX (blocked scales, 1-D) or a scale a row."""
    if w_scale.dtype == torch.float8_e8m0fnu:
        return torch._scaled_mm(x, w.T, scale_a=x_scale, scale_b=w_scale, out_dtype=dtype)
    return torch._scaled_mm(x, w.T, scale_a=x_scale, scale_b=w_scale.T, out_dtype=dtype)


@register("fp8_linear", cuda)
def fp8_linear(x: torch.Tensor, w: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    """`reference.fp8_linear` on the tensor cores: x quantized as W was in one pass, then torch._scaled_mm, with
    a scale a row of x and of W, or MX (W's scales 1-D, blocked)."""
    if w_scale.dtype == torch.float8_e8m0fnu:
        q, scale = quantize_mx(x)
        return torch._scaled_mm(q, w.T, scale_a=scale, scale_b=w_scale, out_dtype=x.dtype)
    q, scale = quantize_rows(x)
    return torch._scaled_mm(q, w.T, scale_a=scale, scale_b=w_scale.T, out_dtype=x.dtype)
