"""Direct E4M3 matrix-vector products for sparse decode on Hopper."""

import torch
import triton
import triton.language as tl

from .moe import align


@triton.jit
def vector_kernel(
    A,
    W,
    Factor,
    Experts,
    Out,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # A row corresponds to one route, in token order. No per-expert tiles.
    route = tl.program_id(0)
    expert = tl.load(Experts + route).to(tl.int32)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    lanes = tl.arange(0, BK)
    acc = tl.zeros((BN, BK), tl.float32)
    for base in range(0, K, BK):
        k = base + lanes
        a = tl.load(A + route * K + k, mask=k < K, other=0.0)
        w = tl.load(
            W + (expert * N + n[:, None]) * K + k[None, :],
            mask=k[None, :] < K,
            other=0.0,
        )
        acc += w.to(tl.float32) * a[None, :].to(tl.float32)
    total = tl.sum(acc, axis=1)
    tl.store(Out + route * N + n, total * tl.load(Factor + expert))


@triton.jit(do_not_specialize=["routes"])
def grouped(
    A,
    W,
    Factor,
    Pairs,
    Experts,
    Out,
    routes,
    E: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tile = tl.program_id(0)
    expert = tl.load(Experts + tile).to(tl.int32)
    if expert >= E:
        return
    m = tl.load(Pairs + tile * BM + tl.arange(0, BM)).to(tl.int32)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for base in range(0, K, BK):
        k = base + tl.arange(0, BK)
        a = tl.load(A + m[:, None] * K + k[None, :], mask=m[:, None] < routes, other=0.0)
        w = tl.load(W + (expert * N + n[:, None]) * K + k[None, :])
        acc = tl.dot(a, tl.trans(w), acc, max_num_imprecise_acc=0)
    scale = tl.load(Factor + expert)
    tl.store(Out + m[:, None] * N + n[None, :], acc * scale, mask=m[:, None] < routes)


def routed(x, indices, mix, up, down):
    """Keep both projections in token-major route order, including across empty experts."""
    ids = indices.flatten().contiguous()
    # H200, 2688 x 1856, top six. Direct gathers win up to 16
    # tokens. At 32, sharing matrix tiles across routes pays for sorting.
    block = 32
    layout = align(ids, len(up[0]), block) if len(x) > 16 else None

    def project(rows, bank):
        w, activation, factors = bank
        e, n, k = w.shape
        scale = activation.index_select(0, ids).view(*indices.shape, 1)
        q = (rows / scale).clamp_(-448, 448).to(w.dtype).contiguous()
        out = x.new_empty((*indices.shape, n))
        if layout is None:
            vector_kernel[(len(ids), n // 32)](q, w, factors, ids, out, n, k, 32, 256)
        else:
            pairs, experts = layout
            grouped[(len(experts), n // 64)](q, w, factors, pairs, experts, out, len(ids), e, n, k, block, 64, 64)
        return out

    hidden = project(x[:, None, :], up)
    values = project(hidden.relu_().square_(), down)
    return torch.bmm(mix.unsqueeze(1), values).squeeze(1)
