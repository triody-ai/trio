"""FastVideo's native sm_100a VSA forward (fastvideo-kernel's csrc/attention/block_sparse_sm100a.cu, Apache-2.0),
built against this torch (`scripts/modal_h3.py::build_native_vsa`), as VSA's fine pass on data-center Blackwell.
A CTA takes a pair of 64-row query tiles, each over its own key tiles, warp-specialized on tcgen05: what
Triton's M = 64 MMAs cannot express, at 1.85x their rate on H3's sequence.

It reads q, k and v heads first in 64-row slots (`Padded`): a tile's rows from the start of its slot, the slot's
rest zero, every tile's key tiles a list.  The passes here put a block's projection into the slots (`qkv`),
take the tiles' means from them (`means`, the zeros adding nothing), and put the output back as the rows are,
plus the gate times the tile's compressed attention (`unslot`); each has a torch twin, which the CPU runs."""

from __future__ import annotations

import logging
import math
import os
import sys
from functools import cache

import torch

try:  # the passes are Triton's; without it (a CPU) their torch twins serve
    import triton
    import triton.language as tl

    from .dit import _qkv_rows, _rounded
except ImportError:
    triton = None

log = logging.getLogger("cesium")

#: The rows a slot holds: a tile at most.
SLOT = 64


@cache
def module():
    """The built extension (`vsa_sm100a`, found on CESIUM_EXT if set), or None."""
    where = os.environ.get("CESIUM_EXT")
    if where and where not in sys.path:
        sys.path.insert(0, where)
    try:
        import vsa_sm100a

        return vsa_sm100a
    except Exception as e:  # noqa: BLE001  (not built for this torch, or no driver: Triton's pass serves)
        log.info("native VSA unavailable (%s: %s); the Triton fine pass serves", type(e).__name__, e)
        return None


def available(device: torch.device) -> bool:
    """sm_100a code runs on compute capability 10.0 (B200) and nowhere else."""
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == (10, 0) and module() is not None


class Padded:
    """A layout's tiles as the native kernel reads them: q, k, v [3, 1, heads, slots x 64, d] (zero but where a
    tile's rows are), each tile's size, each row's slot and tile, and each query tile's key tiles (`idx`, `num`):
    a dense tile's every tile, a video tile's the dense ones then its picks, written a layer at a time."""

    def __init__(self, tiles, heads: int, d: int, dtype: torch.dtype, device: torch.device):
        n, a, keep = tiles.n, tiles.prefix, tiles.keep
        self.slots = n + n % 2  # a CTA takes a pair of query tiles
        sizes = tiles.starts.diff()
        self.sizes = torch.zeros(self.slots, dtype=torch.int32, device=device)
        self.sizes[:n] = sizes
        self.tile = torch.repeat_interleave(torch.arange(n, device=device, dtype=torch.int32), sizes.long())
        self.slot = (
            self.tile.long() * SLOT
            + torch.arange(self.tile.numel(), device=device)
            - tiles.starts[:-1].long()[self.tile.long()]
        ).to(torch.int32)
        self.qkv = torch.zeros((3, 1, heads, self.slots * SLOT, d), dtype=dtype, device=device)
        self.idx = torch.full((1, heads, self.slots, n), -1, dtype=torch.int32, device=device)
        self.num = torch.zeros((1, heads, self.slots), dtype=torch.int32, device=device)
        every = torch.arange(n, device=device, dtype=torch.int32)
        self.idx[0, :, :a] = every
        self.num[0, :, :a] = n
        self.idx[0, :, a:n, :a] = every[:a]
        self.num[0, :, a:n] = a + keep
        self.n, self.a, self.keep = n, a, keep


# ----- the passes -----

if triton is not None:

    @triton.jit(do_not_specialize=["n"])
    def _qkv_slots(
        QKV,
        QN,
        KN,
        COS,
        SIN,
        OUT,
        SLOTS,
        eps,
        n,
        rows_out,
        stride_row,
        stride_rope,
        HEADS: tl.constexpr,
        D: tl.constexpr,
        ROT: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """`dit._qkv_heads`'s rows of one head of q, k or v, each to its slot: out [3, heads, rows_out, d]."""
        j = tl.program_id(1)
        which, head = j // HEADS, j % HEADS
        rows = (tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
        i = tl.arange(0, BLOCK_D)
        ok = (rows < n)[:, None] & (i < D)[None, :]
        dt = OUT.dtype.element_ty
        x = _qkv_rows(QKV, QN, KN, COS, SIN, rows, ok, i, which, j, eps, stride_row, stride_rope, D, ROT, dt)
        slot = tl.load(SLOTS + rows, mask=rows < n, other=0).to(tl.int64)
        dst = OUT + (which * HEADS + head).to(tl.int64) * rows_out * D + slot[:, None] * D + i[None, :]
        tl.store(dst, x.to(dt), mask=ok)

    @triton.jit
    def _slot_means(X, SIZES, OUT, n, rows_out, HEADS: tl.constexpr, D: tl.constexpr):
        """A slot's sum over its tile's size (program axes: tile, head, which): the zeros past the tile add
        nothing."""
        t = tl.program_id(0)
        h = tl.program_id(1).to(tl.int64)
        w = tl.program_id(2).to(tl.int64)
        r = tl.arange(0, 64)
        d = tl.arange(0, D)
        x = tl.load(X + (w * HEADS + h) * rows_out * D + (t * 64 + r)[:, None].to(tl.int64) * D + d[None, :])
        size = tl.load(SIZES + t).to(tl.float32)
        tl.store(OUT + ((w * HEADS + h) * n + t) * D + d, tl.sum(x.to(tl.float32), 0) / size)

    @triton.jit
    def _unslot(
        O,
        SLOTS,
        TILES,
        GATE,
        COMP,
        OUT,
        S,
        rows_out,
        n,
        stride_g,
        HEADS: tl.constexpr,
        D: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Rows of one head of the native kernel's output back where the rows are, plus the gate times the tile's
        compressed attention (`sparse._finish`'s, the fine output as its dtype first)."""
        h = tl.program_id(1).to(tl.int64)
        rows = (tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
        d = tl.arange(0, D)
        ok = (rows < S)[:, None]
        slot = tl.load(SLOTS + rows, mask=rows < S, other=0).to(tl.int64)
        tile = tl.load(TILES + rows, mask=rows < S, other=0).to(tl.int64)
        o = tl.load(O + h * rows_out * D + slot[:, None] * D + d[None, :], mask=ok, other=0.0).to(tl.float32)
        c = tl.load(COMP + (h * n + tile)[:, None] * D + d[None, :], mask=ok, other=0.0).to(tl.float32)
        g = tl.load(GATE + rows[:, None] * stride_g + h * D + d[None, :], mask=ok, other=0.0).to(tl.float32)
        dt = OUT.dtype.element_ty
        tl.store(OUT + rows[:, None] * (HEADS * D) + h * D + d[None, :], _rounded(o + c * g, dt).to(dt), mask=ok)


def qkv(y: torch.Tensor, q_norm: torch.Tensor, k_norm: torch.Tensor, eps: float, rope, pad: Padded) -> None:
    """A block's projection y [n, 3 heads d] (q | k | v) as `qkv_heads` makes it, into pad's slots."""
    n, d = y.shape[0], q_norm.shape[0]
    heads = y.shape[1] // (3 * d)
    if not y.is_cuda:
        from .reference import qkv_heads

        for w, x in enumerate(qkv_heads(y, q_norm, k_norm, eps, rope, heads)):
            pad.qkv[w, 0][:, pad.slot.long()] = x[:, :, 0]
        return
    cos, sin = rope if rope is not None else (y, y)
    _qkv_slots[(triton.cdiv(n, 16), 3 * heads)](
        y,
        q_norm,
        k_norm,
        cos,
        sin,
        pad.qkv,
        pad.slot,
        eps,
        n,
        pad.slots * SLOT,
        y.stride(0),
        cos.stride(0),
        HEADS=heads,
        D=d,
        ROT=cos.shape[-1] if rope is not None else 0,
        BLOCK_R=16,
        BLOCK_D=triton.next_power_of_2(d),
        num_warps=4,
    )


def means(pad: Padded) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """q, k and v's tiles' means [heads, n, d] (float32), from the slots."""
    _, _, heads, rows, d = pad.qkv.shape
    if not pad.qkv.is_cuda:
        x = pad.qkv[:, 0].view(3, heads, pad.slots, SLOT, d).sum(3, dtype=torch.float32)
        return tuple((x / pad.sizes.clamp_min(1).float()[None, None, :, None])[:, :, : pad.n].unbind(0))
    out = torch.empty((3, heads, pad.n, d), dtype=torch.float32, device=pad.qkv.device)
    _slot_means[(pad.n, heads, 3)](pad.qkv, pad.sizes, out, pad.n, rows, HEADS=heads, D=d, num_warps=4)
    return out.unbind(0)


def unslot(o: torch.Tensor, pad: Padded, gate: torch.Tensor, compressed: torch.Tensor) -> torch.Tensor:
    """The native output o [1, heads, slots x 64, d] as rows [S, heads, d], plus gate x compressed."""
    _, heads, rows, d = o.shape
    S = pad.slot.numel()
    if not o.is_cuda:
        x = o[0][:, pad.slot.long()].transpose(0, 1).float()
        c = compressed.transpose(0, 1)[pad.tile.long()].float()
        return torch.addcmul(x, c, gate.float()).to(o.dtype).contiguous()
    out = torch.empty((S, heads, d), dtype=o.dtype, device=o.device)
    _unslot[(triton.cdiv(S, 16), heads)](
        o,
        pad.slot,
        pad.tile,
        gate,
        compressed,
        out,
        S,
        rows,
        pad.n,
        gate.stride(0),
        HEADS=heads,
        D=d,
        BLOCK_R=16,
        num_warps=4,
    )
    return out


def fine(pad: Padded, top: torch.Tensor) -> torch.Tensor:
    """The native kernel over pad's slots, with this layer's picks top [heads, m, keep]: [1, heads, rows, d]."""
    pad.idx[0, :, pad.a : pad.n, pad.a : pad.a + pad.keep].copy_(top)
    q, k, v = pad.qkv.unbind(0)
    d = q.shape[-1]
    return module().fwd(q, k, v, None, pad.idx, pad.num, pad.sizes, 1.0 / math.sqrt(d), False)[0]


def attention(pad: Padded, gate: torch.Tensor, topk) -> torch.Tensor:
    """VSA over pad's q, k and v (`qkv` put them there) -> [S, heads, d]: `models.vsa.attention`'s scores, picks
    and compressed attention from the slots' means, the native fine pass, the gate added as the rows come back."""
    mq, mk, mv = means(pad)
    d = mq.shape[-1]
    scores = mq @ mk.transpose(1, 2) / d**0.5
    top = topk(scores, pad.a, pad.keep)
    compressed = (scores.softmax(-1) @ mv).to(gate.dtype)
    return unslot(fine(pad, top), pad, gate, compressed)
