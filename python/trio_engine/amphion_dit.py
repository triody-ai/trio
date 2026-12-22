"""Dense live-patch batches over physical Dots DiT history rows."""

import torch
import triton
import triton.language as tl


@triton.jit
def _patch(
    Q,
    K,
    V,
    CK,
    CV,
    Y,
    Rows,
    Prev,
    Pos,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    L: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    U: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One CTA owns one head of one guidance branch. Previous-patch
    # tokens become history. Current noisy tokens never enter the cache.
    bh = tl.program_id(0)
    head = bh % H
    branch = bh // H
    lane = branch // 2
    row = tl.load(Rows + lane)
    prev = tl.load(Prev + lane)
    pos = tl.load(Pos + lane)
    base = (((2 * row + branch % 2) * H + head) * L + 16) * D
    i = tl.arange(0, 16)
    d = tl.arange(0, D)
    valid = i[:, None] < 2 * U
    q = tl.load(Q + branch * SQ[0] + head * SQ[1] + i[:, None] * SQ[2] + d[None, :], valid, 0.0)
    k = tl.load(K + branch * SK[0] + head * SK[1] + i[:, None] * SK[2] + d[None, :], valid, 0.0)
    v = tl.load(V + branch * SV[0] + head * SV[1] + i[:, None] * SV[2] + d[None, :], valid, 0.0)
    if prev:
        write = base + (pos + i[:, None]) * D + d[None, :]
        tl.store(CK + write, k, i[:, None] < U)
        tl.store(CV + write, v, i[:, None] < U)

    # Previous queries are causal. Current queries see the entire noisy
    # patch plus real history, excluding dummy tokens on a first decode.
    a = i[:, None]
    j = i[None, :]
    visible = ((a < U) & (j <= a)) | ((a >= U) & (j < 2 * U) & ((j >= U) | prev))
    scores = tl.where(visible, tl.dot(q, tl.trans(k)) * 0.125, -float("inf"))
    peak = tl.max(scores, 1)
    probs = tl.exp(scores - peak[:, None])
    total = tl.sum(probs, 1)
    result = tl.dot(probs.to(v.dtype), v)
    for start in range(0, pos, BLOCK):
        slots = start + tl.arange(0, BLOCK)
        off = base + slots[:, None] * D + d[None, :]
        keys = tl.load(CK + off, slots[:, None] < pos, 0.0)
        values = tl.load(CV + off, slots[:, None] < pos, 0.0)
        past_scores = tl.where(slots[None, :] < pos, tl.dot(q, tl.trans(keys)) * 0.125, -float("inf"))
        top = tl.maximum(peak, tl.max(past_scores, 1))
        scale = tl.exp(peak - top)
        past_probs = tl.exp(past_scores - top[:, None])
        total = total * scale + tl.sum(past_probs, 1)
        result = result * scale[:, None] + tl.dot(past_probs.to(values.dtype), values)
        peak = top
    dst = ((branch * (2 * U) + a) * H + head) * D + d[None, :]
    tl.store(Y + dst, result / total[:, None], valid)


def patch(q, k, v, ck, cv, rows, prev, pos):
    b, h, n, d = q.shape
    if d != 64 or n != 10 or not ck.is_contiguous() or not cv.is_contiguous():
        raise ValueError("expected Dots 5-token patches, 64-wide heads and contiguous KV")
    out = torch.empty((b, n, h, d), device=q.device, dtype=q.dtype)
    _patch[(b * h,)](
        q,
        k,
        v,
        ck,
        cv,
        out,
        rows,
        prev,
        pos,
        q.stride(),
        k.stride(),
        v.stride(),
        ck.size(-2),
        h,
        d,
        n // 2,
        64,
        num_warps=2,
    )
    return out.transpose(1, 2)


def packed_dit(base):
    class PackedDiT(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.physical = torch.arange(self.R, device=self.device)

        def decode(self, reqs):
            # Upstream normally sizes a graph by highest cache row, so
            # one long reply can keep an entire bucket active indefinitely.
            rows = [row for row, *_ in reqs]
            if len(set(rows)) != len(rows) or min(rows) < 0 or max(rows) >= self.R:
                raise ValueError("invalid DiT cache rows")
            self.physical[: len(rows)].copy_(torch.tensor(rows), non_blocking=True)
            return super().decode([(i, *args) for i, (_, *args) in enumerate(reqs)])

        def _body(self, b, Lb):
            # Keep the upstream projections, joint guidance and every ODE
            # evaluation. Only the attention cache has physical row indices.
            rows = self.physical[:b]
            pos, prev = self.in_p[:b], self.in_prev[:b]
            offset = torch.arange(self.ql, device=self.device)
            table = torch.where(prev[:, None], pos[:, None] + self.u, 0) + offset
            cos, sin = (x[table].repeat_interleave(2, dim=0) for x in (self.cos, self.sin))
            z = self.in_z[:b]
            packed = self.mods.index_select(1, rows)
            width = self.fc2_rows(b)
            for ode in range(self.nfe):
                layers, (shift, scale) = self.dit.split_mods(packed[ode].flatten(0, 1))
                mods = [layer.chunk(6, 1) for layer in layers]
                x, q, k, v = self._enter(
                    z, self.in_x[:b], mods[0], self.lw[0], cos, sin, *self.w_in, self.n1, self.heads, self.hd
                )
                for i in range(self.nl):
                    y = patch(q, k, v, self.K[ode, i], self.V[ode, i], rows, prev, pos)
                    if i + 1 < self.nl:
                        x, q, k, v = self._mid(
                            x,
                            y,
                            mods[i],
                            self.lw[i],
                            mods[i + 1],
                            self.lw[i + 1],
                            cos,
                            sin,
                            self.n1,
                            self.n2,
                            self.heads,
                            self.hd,
                            self.approx,
                            width,
                        )
                    else:
                        z = self._exit(
                            x,
                            y,
                            mods[i],
                            self.lw[i],
                            shift,
                            scale,
                            *self.w_out,
                            z,
                            self.guidance,
                            self.dt,
                            self.nf,
                            self.n2,
                            self.approx,
                            self.u + self.hp,
                            self.lp,
                            width,
                        )
            return z

    return PackedDiT
