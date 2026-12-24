"""GPU operations for the fixed-frame Haru-4B decode graph."""

import torch
import triton
import triton.language as tl


@triton.jit
def _prefix_delta(State, Q, K, V, G, Beta, Rows, Lengths, Out, T: tl.constexpr, H: tl.constexpr, D: tl.constexpr):
    # One stripe of a fresh recurrent state per program. Stop at this row's
    # actual length, before the opening embedding or any right padding.
    bh = tl.program_id(1)
    b = bh // H
    slot = tl.load(Rows + b)
    dk = tl.arange(0, D)
    dv = tl.program_id(0) * 16 + tl.arange(0, 16)
    state = tl.full((D, 16), 0, tl.float32)
    for i in range(0, tl.load(Lengths + b)):
        p = (b * T + i) * H + bh % H
        q = tl.load(Q + p * D + dk).to(tl.float32)
        k = tl.load(K + p * D + dk).to(tl.float32)
        v = tl.load(V + p * D + dv).to(tl.float32)
        q *= tl.rsqrt(tl.sum(q * q, 0) + 1.0e-6) * (1.0 / tl.sqrt(float(D)))
        k *= tl.rsqrt(tl.sum(k * k, 0) + 1.0e-6)
        state *= tl.exp(tl.load(G + p).to(tl.float32))
        diff = (v - tl.sum(state * k[:, None], 0)) * tl.load(Beta + p).to(tl.float32)
        state += k[:, None] * diff[None, :]
        tl.store(Out + p * D + dv, tl.sum(state * q[:, None], 0))
    off = ((slot * H + bh % H) * D + dk[:, None]) * D + dv[None, :]
    tl.store(State + off, state)


def prefix_delta(state, q, k, v, g, beta, rows, lengths):
    b, t, h, d = q.shape
    assert d == 128 and v.shape == q.shape and state.is_contiguous()
    out = v.new_zeros(v.shape)
    _prefix_delta[(d // 16, b * h)](
        state,
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g.contiguous(),
        beta.contiguous(),
        rows.contiguous(),
        lengths.contiguous(),
        out,
        t,
        h,
        d,
    )
    return out


@triton.jit
def _causal_conv(X, State, W, Rows, Y, C: tl.constexpr, TILE: tl.constexpr):
    b = tl.program_id(1)
    c = tl.program_id(0) * TILE + tl.arange(0, TILE)
    mask = c < C
    slot = tl.load(Rows + b)
    # One program owns these channels for this slot. Read the complete
    # window before shifting it. The last sample is the current projection.
    ptr = State + (slot * C + c) * 3
    u = tl.load(ptr, mask, other=0)
    v = tl.load(ptr + 1, mask, other=0)
    w = tl.load(ptr + 2, mask, other=0)
    x = tl.load(X + b * C + c, mask, other=0)
    a = tl.load(W + c * 4, mask, other=0).to(tl.float32) * u.to(tl.float32)
    a += tl.load(W + c * 4 + 1, mask, other=0).to(tl.float32) * v.to(tl.float32)
    a += tl.load(W + c * 4 + 2, mask, other=0).to(tl.float32) * w.to(tl.float32)
    a += tl.load(W + c * 4 + 3, mask, other=0).to(tl.float32) * x.to(tl.float32)
    tl.store(ptr, v, mask)
    tl.store(ptr + 1, w, mask)
    tl.store(ptr + 2, x, mask)
    tl.store(Y + b * C + c, a * tl.sigmoid(a), mask)


def causal_conv(x, history, weight, rows):
    """Consume QKV in physical slot order without materializing [batch, channels, 4]."""
    b, c = x.shape
    assert history.shape[1:] == (c, 3) and weight.shape == (c, 4)
    assert x.is_contiguous() and history.is_contiguous() and weight.is_contiguous() and rows.is_contiguous()
    y = torch.empty_like(x)
    _causal_conv[(triton.cdiv(c, 256), b)](x, history, weight, rows, y, c, 256)
    return y


def narrow_block(p, x, state, updated, normed, next_norm):
    """Use more time positions per CTA for Haru's long 32/64-channel codec layers."""
    from haru.codec_triton import kernels

    b, t, c = x.shape
    assert c in (32, 64) and t >= state.size(1)
    tile = 2048 // c
    if normed is None:
        normed = kernels.rmsnorm(x, p["norm_w"], p["eps"])
    y = torch.empty_like(x)
    next_x = torch.empty_like(x) if next_norm is not None else y
    kernels._block_fused_kernel[(triton.cdiv(t, tile), b)](
        x,
        normed,
        state,
        updated,
        y,
        p["dw_w"],
        p["dw_b"],
        p["gamma"],
        p["ffn_norm_w"],
        p["w1t"],
        p["b1"],
        p["w2t"],
        p["b2"],
        p["ffn_gamma"],
        t,
        p["eps"],
        next_norm if next_norm is not None else p["norm_w"],
        next_x,
        C=c,
        H=p["b1"].numel(),
        K=p["dw_w"].size(0),
        NEXT_NORM=next_norm is not None,
        BT=tile,
        BH=128,
        num_warps=4,
        num_stages=2,
    )
    return y, (next_x if next_norm is not None else None)
