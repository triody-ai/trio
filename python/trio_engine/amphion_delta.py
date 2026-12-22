"""In-place, row-addressed Qwen3.5 gated delta recurrence for A100.

Each CTA owns a disjoint stripe of value channels and all key channels.
The whole reply header can use one state load and store per stripe.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _delta(
    S, Q, K, V, G, B, A, R, O, T: tl.constexpr, H: tl.constexpr, D: tl.constexpr, W: tl.constexpr, N: tl.constexpr
):
    bh = tl.program_id(1)
    b = bh // H
    if tl.load(A + b) == 0:
        return
    h = bh % H
    r = tl.load(R + b) if R is not None else b
    dk = tl.arange(0, D)
    dv = tl.program_id(0) * N + tl.arange(0, N)
    off = ((r * H + h) * D + dk[:, None]) * W + dv[None, :]
    state = tl.load(S + off)
    for i in tl.static_range(T):
        p = (b * T + i) * H + h
        q = tl.load(Q + p * D + dk).to(tl.float32)
        k = tl.load(K + p * D + dk).to(tl.float32)
        v = tl.load(V + p * W + dv).to(tl.float32)
        q = q * tl.rsqrt(tl.sum(q * q, 0) + 1.0e-6) * (1.0 / tl.sqrt(float(D)))
        k = k * tl.rsqrt(tl.sum(k * k, 0) + 1.0e-6)
        state *= tl.exp(tl.load(G + p).to(tl.float32))
        diff = (v - tl.sum(state * k[:, None], 0)) * tl.load(B + p).to(tl.float32)
        state += k[:, None] * diff[None, :]
        out = tl.sum(state * q[:, None], 0)
        tl.store(O + p * W + dv, out)
    tl.store(S + off, state)


def delta(state, q, k, v, g, beta, active, rows=None):
    """Rows are unique physical cache indices. Inactive output is never consumed."""
    b, t, h, d = q.shape
    w = v.size(-1)
    if not state.is_contiguous() or state.dtype != torch.float32 or d != 128 or w != 128:
        raise ValueError("expected contiguous fp32 128 x 128 GDN heads")
    out = torch.zeros(v.shape, device=v.device, dtype=q.dtype)
    # More independent stripes on small batches to fill all 108 A100 SMs.
    n = 16 if b <= 4 else 32
    _delta[(w // n, b * h)](
        state,
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g.contiguous(),
        beta.contiguous(),
        active,
        rows,
        out,
        t,
        h,
        d,
        w,
        n,
        num_warps=4,
    )
    return out
