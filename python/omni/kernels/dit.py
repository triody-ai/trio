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

from . import cuda, register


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
    _modulated_norm[(n,)](x, weight, shift, scale, which, y, eps, x.stride(0), shift.stride(0), N=hidden,
                          BLOCK=triton.next_power_of_2(hidden), num_warps=4 if hidden <= 1024 else 8)  # as rms_norm
    return y


@triton.jit
def _gated_add(X, H, GATE, WHICH, stride_x, stride_h, stride_m, n, BLOCK: tl.constexpr):
    row = tl.program_id(1).to(tl.int64)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    dt = X.dtype.element_ty
    m = tl.load(WHICH + row).to(tl.int64)
    h = tl.load(H + row * stride_h + i, mask=ok, other=0.0).to(tl.float32)
    g = tl.load(GATE + m * stride_m + i, mask=ok, other=0.0).to(tl.float32)
    x = tl.load(X + row * stride_x + i, mask=ok, other=0.0).to(tl.float32)
    tl.store(X + row * stride_x + i, _rounded(x + _rounded(h * g, dt), dt).to(dt), mask=ok)


@register("gated_add", cuda)
def gated_add(x, h, gate, which):
    n, hidden = x.shape
    _gated_add[(triton.cdiv(hidden, 1024), n)](x, h, gate, which, x.stride(0), h.stride(0), gate.stride(0), hidden,
                                               BLOCK=1024)


@triton.jit(do_not_specialize=["n"])
def _qkv_heads(QKV, QN, KN, COS, SIN, OUT, eps, n, stride_row, stride_rope, HEADS: tl.constexpr,
               SHARE: tl.constexpr, D: tl.constexpr, ROT: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr):
    """Rows [BLOCK_R] of one head of q, k or v (program axis 1: which * HEADS + head), to where they are sent."""
    j = tl.program_id(1)
    which, head = j // HEADS, j % HEADS
    rows = (tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
    i = tl.arange(0, BLOCK_D)
    ok = (rows < n)[:, None] & (i < D)[None, :]
    dt = OUT.dtype.element_ty
    src = QKV + rows[:, None] * stride_row + j * D
    x = tl.load(src + i[None, :], mask=ok, other=0.0).to(tl.float32)
    if which < 2:  # q or k: RMS-normed over the head, then rotated
        q = (which == 0).to(tl.float32)
        w = q * tl.load(QN + i, mask=i < D, other=0.0).to(tl.float32) + \
            (1.0 - q) * tl.load(KN + i, mask=i < D, other=0.0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 1) / D + eps)[:, None]
        y = _rounded(x * inv * w[None, :], dt)
        if ROT > 0:
            first = i < ROT
            turned = i < 2 * ROT
            other = tl.where(first, i + ROT, i - ROT)  # the channel each rotates with
            xo = tl.load(src + other[None, :], mask=ok & turned[None, :], other=0.0).to(tl.float32)
            wo = q * tl.load(QN + other, mask=turned, other=0.0).to(tl.float32) + \
                (1.0 - q) * tl.load(KN + other, mask=turned, other=0.0).to(tl.float32)
            yo = _rounded(xo * inv * wo[None, :], dt)
            f = tl.where(first, i, i - ROT)[None, :]
            on = ok & turned[None, :]
            c = tl.load(COS + rows[:, None] * stride_rope + f, mask=on, other=0.0).to(tl.float32)
            s = tl.load(SIN + rows[:, None] * stride_rope + f, mask=on, other=0.0).to(tl.float32)
            a = _rounded(y * c, dt)
            b = _rounded(yo * s, dt)
            y = tl.where(turned[None, :], _rounded(tl.where(first[None, :], a - b, a + b), dt), y)
        x = y
    # out [3, HEADS / SHARE, n, SHARE, D]: block (which, head // SHARE) is what that device attends with.
    dst = OUT + which * (n * HEADS * D) + (head // SHARE) * (n * SHARE * D) + rows[:, None] * (SHARE * D) + \
        (head % SHARE) * D
    tl.store(dst + i[None, :], x.to(dt), mask=ok)


@register("qkv_heads", cuda)
def qkv_heads(qkv, q_norm, k_norm, eps, rope, size):
    n, d = qkv.shape[0], q_norm.shape[0]
    heads = qkv.shape[1] // (3 * d)
    out = torch.empty(3, size, n, heads // size, d, dtype=qkv.dtype, device=qkv.device)
    cos, sin = rope if rope is not None else (qkv, qkv)
    rot = cos.shape[-1] if rope is not None else 0
    _qkv_heads[(triton.cdiv(n, 16), 3 * heads)](qkv, q_norm, k_norm, cos, sin, out, eps, n, qkv.stride(0),
                                                cos.stride(0), HEADS=heads, SHARE=heads // size, D=d, ROT=rot,
                                                BLOCK_R=16, BLOCK_D=triton.next_power_of_2(d), num_warps=4)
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
def _quantize_mx(X, Q, S, stride_x, K, tiles, MAX: tl.constexpr, BLOCK: tl.constexpr):
    """BLOCK columns of a row (program axes: row, column block): each 32's largest magnitude, the least power of
    two that puts it within MAX (from the bits: `reference.mx_exponents`), the 32 times its inverse as float8,
    and the scale as e8m0 where cuBLAS reads it (`reference.mx_blocked`)."""
    row = tl.program_id(0)
    G: tl.constexpr = BLOCK // 32
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + row.to(tl.int64) * stride_x + cols, mask=cols < K, other=0.0).to(tl.float32)
    blocks = tl.reshape(x, [G, 32])
    y = tl.maximum(tl.div_rn(tl.max(tl.abs(blocks), 1), MAX), 1.1754943508222875e-38)  # 2^-126
    bits = y.to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    e = tl.minimum(tl.maximum(e, -126), 126)
    inv = ((127 - e) << 23).to(tl.float32, bitcast=True)  # 2^-e
    q = tl.minimum(tl.maximum(blocks * inv[:, None], -MAX), MAX)
    tl.store(Q + row.to(tl.int64) * K + cols, tl.reshape(q, [BLOCK]).to(Q.dtype.element_ty, fp_downcast_rounding="rtne"),
             mask=cols < K)
    c = tl.program_id(1) * G + tl.arange(0, G)
    r = row % 128
    at = ((row // 128) * tiles + c // 4).to(tl.int64) * 512 + (r % 32) * 16 + (r // 32) * 4 + c % 4
    tl.store(S + at, (e + 127).to(tl.uint8), mask=c * 32 < K)


def quantize_mx(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`reference.quantize_mx` in one pass, its scales laid out as cuBLAS reads them (`reference.mx_blocked`)."""
    from .reference import FP8_MAX, MX_BLOCK

    m, k = x.shape
    assert k % MX_BLOCK == 0
    tiles = -(-(k // MX_BLOCK) // 4)
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.zeros(-(-m // 128) * 128 * tiles * 4, dtype=torch.uint8, device=x.device)
    _quantize_mx[(m, triton.cdiv(k, 512))](x, q, scales, x.stride(0), k, tiles, MAX=FP8_MAX, BLOCK=512, num_warps=4)
    return q, scales.view(torch.float8_e8m0fnu)


def mx(device: torch.device) -> bool:
    """MXFP8 GEMMs: cuBLAS's on data-center Blackwell, a quarter faster at H3's shapes than a scale a row."""
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] == 10


@register("fp8_weights", mx)
def fp8_weights_mx(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return quantize_mx(w)


@register("fp8_weights", cuda)
def fp8_weights(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return quantize_rows(w)


@register("fp8_linear", cuda)
def fp8_linear(x: torch.Tensor, w: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    """`reference.fp8_linear` on the tensor cores: x quantized as W was in one pass, then torch._scaled_mm, with
    a scale a row of x and of W, or MX (W's scales 1-D, blocked)."""
    if w_scale.dtype == torch.float8_e8m0fnu:
        q, scale = quantize_mx(x)
        return torch._scaled_mm(q, w.T, scale_a=scale, scale_b=w_scale, out_dtype=x.dtype)
    q, scale = quantize_rows(x)
    return torch._scaled_mm(q, w.T, scale_a=scale, scale_b=w_scale.T, out_dtype=x.dtype)

