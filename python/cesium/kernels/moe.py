"""Sparse SwiGLU layers on CUDA: tokens grouped by expert, one Triton GEMM per projection.

Every (token, expert) pair is sorted by expert and padded so a block of
rows belongs to one expert; a GEMM block then multiplies its rows by that
expert's weights.  Every shape is static for a given number of tokens (the
padding is bounded, the grid is the bound, blocks past the last expert do
nothing), so a decode step with experts captures into a CUDA graph.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .registry import cuda, register
from .routing import route


@triton.jit(do_not_specialize=["n_pairs"])  # it changes with the batch; see paged._attention
def _gemm(
    A,
    B,
    C,
    PAIRS,
    EXPERT,
    WEIGHTS,
    n_pairs,
    n_experts,
    N,
    K,
    top_k,
    stride_am,
    stride_be,
    stride_bn,
    stride_cm,
    BY_PAIR: tl.constexpr,
    WEIGH: tl.constexpr,
    IEEE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """C[pair] = A[row of pair] @ B[expert of the block]^T, times the pair's weight if WEIGH."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    e = tl.load(EXPERT + pid_m)
    if e >= n_experts:
        return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    pair = tl.load(PAIRS + offs_m)
    valid = pair < n_pairs
    row = pair if BY_PAIR else pair // top_k
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(
            A + row[:, None] * stride_am + offs_k[None, :], mask=valid[:, None] & (offs_k[None, :] < K), other=0.0
        )
        b = tl.load(
            B + e * stride_be + offs_n[None, :] * stride_bn + offs_k[:, None],
            mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
            other=0.0,
        )
        acc += tl.dot(a, b, input_precision="ieee" if IEEE else "tf32")
    if WEIGH:
        acc *= tl.load(WEIGHTS + pair, mask=valid, other=0.0).to(tl.float32)[:, None]
    tl.store(
        C + pair[:, None] * stride_cm + offs_n[None, :],
        acc.to(C.dtype.element_ty),
        mask=valid[:, None] & (offs_n[None, :] < N),
    )


def align(idx: torch.Tensor, n_experts: int, block: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Pair ids grouped by expert, each group padded to `block` (padding says n_pairs), and each block's expert
    (n_experts past the last group).  Static shapes, no host sync: capturable."""
    flat = idx.flatten()
    n = flat.numel()
    counts = torch.zeros(n_experts, dtype=torch.int64, device=idx.device).scatter_add_(0, flat, torch.ones_like(flat))
    padded = (counts + block - 1) // block * block
    ends = torch.cumsum(padded, 0)
    starts = ends - padded
    first = torch.cumsum(counts, 0) - counts
    order = torch.argsort(flat, stable=True)
    expert = flat[order]
    dest = starts[expert] + torch.arange(n, device=idx.device) - first[expert]
    bound = (n + n_experts * (block - 1) + block - 1) // block * block
    pairs = torch.full((bound,), n, dtype=torch.int64, device=idx.device)
    pairs[dest] = order
    blocks = torch.arange(0, bound, block, device=idx.device)
    return pairs, torch.searchsorted(ends, blocks, right=True)


#: (pairs per expert up to, BLOCK_M, BLOCK_N, BLOCK_K, warps, stages), smallest first.  BLOCK_M also pads
#: each expert's group, so it grows with the pairs an expert gets.  Measured on an H100 at Qwen3-Omni's
#: thinker shapes (scripts/modal_gpu.py --args moe): the wide tile is 15% faster at 2500 tokens, 31% at 7500.
TILES = [(32, 16, 64, 64, 4, 3), (128, 64, 128, 64, 4, 3), (1 << 62, 128, 128, 64, 8, 3)]


def tiles(n: int, experts: int) -> tuple[int, int, int, int, int]:
    return next(t[1:] for t in TILES if n <= t[0] * experts)


def _launch(a, b, c, pairs, expert, weights, n_pairs, top_k, by_pair, weigh, tile):
    block_m, block_n, block_k, warps, stages = tile
    E, N, K = b.shape
    grid = (pairs.numel() // block_m, triton.cdiv(N, block_n))
    _gemm[grid](
        a,
        b,
        c,
        pairs,
        expert,
        weights,
        n_pairs,
        E,
        N,
        K,
        top_k,
        a.stride(0),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        BY_PAIR=by_pair,
        WEIGH=weigh,
        IEEE=a.dtype == torch.float32,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=warps,
        num_stages=stages,
    )


@register("moe", cuda)
def moe(x, router, gate_up, down, top_k, renorm, tile=None):
    """`tile`: (BLOCK_M, BLOCK_N, BLOCK_K, warps, stages), by default the one TILES gives the pairs."""
    T, H = x.shape
    E, two_i, _ = gate_up.shape
    w, idx = route(x, router, top_k, renorm)
    n = T * top_k
    tile = tile or tiles(n, E)
    pairs, expert = align(idx, E, tile[0])
    inter = torch.empty(n, two_i, dtype=x.dtype, device=x.device)
    _launch(x, gate_up, inter, pairs, expert, w, n, top_k, False, False, tile)
    gate, up = inter.chunk(2, dim=-1)
    act = (torch.nn.functional.silu(gate) * up).contiguous()
    out = torch.empty(n, H, dtype=x.dtype, device=x.device)
    _launch(act, down, out, pairs, expert, w.flatten(), n, top_k, True, True, tile)
    return out.view(T, top_k, H).sum(1)
