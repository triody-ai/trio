"""Reference kernels in plain torch.  Correct everywhere, fast nowhere.

Every faster implementation is checked against these.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .registry import always, register
from .routing import route

#: torch's fused attention, fastest first.  At 38k rows of 128-wide heads on an H200, cuDNN's takes 73 ms where
#: FlashAttention-2 takes 116; a device without one falls through to the next.
SDPA = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


@register("full_attention", always)
def full_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Every query over every key, no mask: q, k, v [S, H, D] -> [S, H, D], or a batch of them [B, S, H, D]."""
    # Four dimensions, [B, H, S, D]: with three the fused kernels refuse, and the math one would need S x S scores.
    one = q.dim() == 3
    q, k, v = ((x[None] if one else x).transpose(1, 2) for x in (q, k, v))
    with sdpa_kernel(SDPA, set_priority=True):
        o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2)
    return o[0] if one else o


@register("window_attention", always)
def window_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
    """Each row's queries over its keys from `start` on, unmasked among them: a block of a video over its window,
    the blocks before it and itself last.  q [B, n, H, D]; k, v [B, S, H, D], a row at any stride; start [B] int32,
    the keys before it a row does not have."""
    keep = torch.arange(k.shape[1], device=q.device) >= start[:, None].to(q.device)
    with sdpa_kernel(SDPA[1:], set_priority=True):
        o = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=keep[:, None, None, :]
        )
    return o.transpose(1, 2)


@register("gather_pages", always)
def gather_pages(src: torch.Tensor, pages: torch.Tensor, out: torch.Tensor) -> None:
    """Each row's pages laid one after another, run by run: out [N, runs, W, C][n, r, s] = src [pages, runs,
    C][pages[n, s], r].  A page's runs are a layer's keys and values, so a row's are each one run of W pages."""
    for s in range(out.shape[2]):
        out[:, :, s] = src[pages[:, s].long()]


def _tile_of(starts: torch.Tensor) -> torch.Tensor:
    """Each row's tile, of tiles that start at `starts` [n + 1]."""
    return torch.repeat_interleave(torch.arange(starts.numel() - 1, device=starts.device), starts.diff().long())


@register("tile_means", always)
def tile_means(xs: tuple[torch.Tensor, ...], starts: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The mean of each tile's rows, in float32, of each of xs: x [heads, S, d] whose rows are tiles starting at
    `starts` [n + 1] -> [heads, n, d]."""
    n, tile, sizes = starts.numel() - 1, _tile_of(starts), starts.diff().to(torch.float32)[None, :, None]
    return tuple(
        x.new_zeros((x.shape[0], n, x.shape[2]), dtype=torch.float32).index_add_(1, tile, x.float()) / sizes for x in xs
    )


@register("tile_attention", always)
def tile_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    starts: torch.Tensor,
    top: torch.Tensor,
    gate: torch.Tensor | None = None,
    compressed: torch.Tensor | None = None,
    dense_rows: int | None = None,
) -> torch.Tensor:
    """Attention a tile at a time, over the tiles it picks: q, k, v [heads, S, d] (heads first), the rows tiles that
    start at `starts` [n + 1], the first n - m of them dense.  A dense tile's queries attend to every row; each of
    the last m tiles' to the dense tiles' rows and those of the tiles `top` [heads, m, keep] names for it, for each
    head.  With a `gate` [S, heads, d], each row's output (as its dtype) adds gate times `compressed`
    [heads, n, d], its tile's.  `dense_rows`: how many rows the dense tiles hold, if the caller knows (a kernel
    may give their queries to a dense attention).  -> [S, heads, d]."""
    heads, S, d = q.shape
    n, m = starts.numel() - 1, top.shape[1]
    allowed = torch.zeros((heads, n, n), dtype=torch.bool, device=q.device)
    allowed[:, : n - m] = True
    allowed[:, :, : n - m] = True
    allowed[:, n - m :].scatter_(-1, top.long(), True)
    tile = _tile_of(starts)
    mask = allowed[:, tile][:, :, tile]  # [heads, S, S]
    with sdpa_kernel(SDPA, set_priority=True):
        o = F.scaled_dot_product_attention(q[None], k[None], v[None], attn_mask=mask[None])[0].transpose(0, 1)
    if gate is not None:
        o = torch.addcmul(o.float(), compressed.transpose(0, 1)[tile].float(), gate.float()).to(q.dtype)
    return o.contiguous()


@register("tile_topk", always)
def tile_topk(scores: torch.Tensor, a: int, keep: int) -> torch.Tensor:
    """The `keep` video tiles (columns a on) each video query tile (rows a on) scores highest: scores [heads, n, n]
    float32 -> [heads, n - a, keep] int32, in any order."""
    return (scores[:, a:, a:].topk(keep, dim=-1, sorted=False).indices + a).to(torch.int32)


@register("write_kv", always)
def write_kv(
    k_cache: torch.Tensor, v_cache: torch.Tensor, k: torch.Tensor, v: torch.Tensor, slots: torch.Tensor
) -> None:
    """Store k, v [T, KVH, D] into the caches at `slots` = (chunk, page, token) [T, 3]."""
    c, p, t = slots.unbind(1)
    k_cache[c, p, t] = k
    v_cache[c, p, t] = v


@register("attention", always)
def attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    block_tables: torch.Tensor,
    tokens_per_page: int,
    scale: float,
    max_seqlen_q: int,
    window: int = 0,
    hole: torch.Tensor | None = None,
    q_before: torch.Tensor | None = None,
) -> torch.Tensor:
    """Causal attention of packed queries over paged KV.

    q: [T, H, D]; caches: [chunks, pages_per_chunk, tokens_per_page, KVH, D];
    cu_seqlens_q: [B+1]; seq_lens: [B] context length including this step's
    tokens; block_tables: [B, max_pages] page ids; max_seqlen_q is passed so
    no implementation has to read it back from the device.  window: a query
    sees only the `window` positions ending with its own (0: all before it);
    a table keeps whole pages, so its first may hold positions already out.
    hole: [B, 2] keys [lo, hi) of each row's table that no query sees (what
    the row forgot, where it was); q_before: [T, H, D] the queries the keys
    before a row's hole are scored with instead, as if the hole had never
    held anything (its queries turned back by as many positions as it held).
    """
    T, H, D = q.shape
    kvh = k_cache.shape[3]
    ppc = k_cache.shape[1]
    rep = H // kvh
    out = torch.empty_like(q)
    cu = cu_seqlens_q.tolist()
    lens = seq_lens.tolist()
    for b in range(len(lens)):
        L = lens[b]
        nq = cu[b + 1] - cu[b]
        pages = block_tables[b, : math.ceil(L / tokens_per_page)]
        k = k_cache[pages // ppc, pages % ppc].reshape(-1, kvh, D)[:L]
        v = v_cache[pages // ppc, pages % ppc].reshape(-1, kvh, D)[:L]
        qb = q[cu[b] : cu[b + 1]].float()
        k = k.repeat_interleave(rep, dim=1).float()
        v = v.repeat_interleave(rep, dim=1).float()
        s = torch.einsum("qhd,khd->hqk", qb, k) * scale
        qpos = torch.arange(L - nq, L, device=q.device)[:, None]
        kpos = torch.arange(L, device=q.device)[None, :]
        out_of_view = (kpos > qpos) | (kpos <= qpos - window) if window else kpos > qpos
        if hole is not None:
            lo, hi = hole[b].tolist()
            out_of_view = out_of_view | ((kpos >= lo) & (kpos < hi))
            if q_before is not None and lo > 0:
                before = q_before[cu[b] : cu[b + 1]].float()
                s[:, :, :lo] = torch.einsum("qhd,khd->hqk", before, k[:lo]) * scale
        s = s.masked_fill(out_of_view, float("-inf"))
        p = torch.softmax(s, dim=-1)
        out[cu[b] : cu[b + 1]] = torch.einsum("hqk,khd->qhd", p, v).to(q.dtype)
    return out


@register("rms_norm", always)
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * weight.float()).to(x.dtype)


@register("rope", always)
def rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate q [T, H, D] and k [T, KVH, D] by per-token cos/sin [T, D/2] (neox style)."""

    def rot(x):
        x = x.float()
        d = x.shape[-1] // 2
        x1, x2 = x[..., :d], x[..., d:]
        c = cos[:, None, :]
        s = sin[:, None, :]
        return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)

    return rot(q).to(q.dtype), rot(k).to(k.dtype)


@register("silu_mul", always)
def silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(gate) * up


@register("add_rms_norm", always)
def add_rms_norm(
    x: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """The residual x + delta (written into x) and its norm."""
    x += delta
    return x, rms_norm(x, weight, eps)


@register("qk_norm_rope_kv", always)
def qk_norm_rope_kv(
    qkv: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    heads: int,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    lo: int,
    T: int,
) -> torch.Tensor:
    """From a projection qkv [B*T, (H + 2 KVH) * D] of T tokens a row at positions lo.. : q [B*T, H, D] normed
    and rotated, returned; k normed and rotated, and v, written to the caches [B, positions, KVH, D] at lo.. .
    cos and sin [positions, D/2] are by position."""
    BT = qkv.shape[0]
    B, _, kvh, D = k_cache.shape
    q, k, v = qkv.split([heads * D, kvh * D, kvh * D], dim=-1)
    q = rms_norm(q.reshape(BT, heads, D), q_norm, eps)
    k = rms_norm(k.reshape(BT, kvh, D), k_norm, eps)
    c, s = cos[lo : lo + T].repeat(B, 1), sin[lo : lo + T].repeat(B, 1)
    q, k = rope(q, k, c, s)
    k_cache[:, lo : lo + T] = k.view(B, T, kvh, D)
    v_cache[:, lo : lo + T] = v.reshape(B, T, kvh, D)
    return q


# ----- a diffusion transformer's passes, as diffusers makes them: one operation a pass, rounding after each -----


@register("modulated_norm", always)
def modulated_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, shift: torch.Tensor, scale: torch.Tensor, which: torch.Tensor
) -> torch.Tensor:
    """AdaLN: rms_norm(x [n, hidden]) * (1 + scale) + shift, row i by row which[i] of shift and scale [K, hidden]."""
    return (rms_norm(x, weight, eps) * (1.0 + scale)[which]) + shift[which]


@register("scaled_add", always)
def scaled_add(h: torch.Tensor, y: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """A residual update kept in float32: h + y * scale, h and scale float32 (scale broadcast over rows), y any
    dtype; `torch.addcmul`'s."""
    return torch.addcmul(h, y, scale)


@register("gated_add", always)
def gated_add(x: torch.Tensor, h: torch.Tensor, gate: torch.Tensor, which: torch.Tensor, alpha: float = 1.0) -> None:
    """The gated residual, into x [n, hidden]: x += h * gate, row i by row which[i] of gate [K, hidden]; h
    times `alpha` first, where it is a GEMM's output short of its weight's scale (NVFP4)."""
    x += (h if alpha == 1.0 else (h.float() * alpha).to(h.dtype)) * gate[which]


@register("modulated_layer_norm", always)
def modulated_layer_norm(
    x: torch.Tensor, eps: float, shift: torch.Tensor, scale: torch.Tensor, which: torch.Tensor
) -> torch.Tensor:
    """AdaLN over a LayerNorm of no weight (Wan's): layer_norm(x [n, hidden]) * (1 + scale) + shift, row i by row
    which[i] of shift and scale [K, hidden]."""
    return F.layer_norm(x, (x.shape[-1],), eps=eps) * (1.0 + scale)[which.long()] + shift[which.long()]


@register("normed_rows", always)
def normed_rows(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    rot: torch.Tensor | None,
    out: torch.Tensor,
    page: torch.Tensor,
) -> None:
    """Rows x [n, width] RMS-normed over the whole width in float32, rounded to x's dtype, times weight (Wan's q
    and k); with `rot` [n, pairs] complex128, each head's channels taken as pairs (2i, 2i + 1) and turned in
    float64 as complex numbers.  Written to out [pages, tokens, width] (pages at any stride): the rows in runs of
    `tokens`, run j to page page[j]."""
    xf = x.float()
    y = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * weight
    if rot is not None:
        z = torch.view_as_complex(y.double().unflatten(-1, (-1, rot.shape[-1], 2)))
        y = torch.view_as_real(z * rot[:, None]).flatten(1).to(x.dtype)
    out[page.long()] = y.view(len(page), out.shape[1], out.shape[2])


@register("normed_channels", always)
def normed_channels(x: torch.Tensor, gamma: torch.Tensor, scale: float, silu: bool, out: torch.Tensor) -> None:
    """Wan's VAE norm, into out: x [B, C, ...] normed over its channels in float32 (F.normalize), rounded to x's
    dtype, times `scale` and gamma [C]; the SiLU of that where `silu`."""
    y = F.normalize(x.float(), dim=1).to(x.dtype) * scale * gamma.view(-1, *[1] * (x.dim() - 2))
    out.copy_(F.silu(y) if silu else y)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate-half RoPE of x [S, H, D] over its first 2 r channels by cos and sin [S, r]; the rest pass through."""
    r = cos.shape[-1]
    x1, x2 = x[..., :r], x[..., r : 2 * r]
    c, s = cos[:, None], sin[:, None]
    out = torch.empty_like(x)
    torch.mul(x1, c, out=out[..., :r]).sub_(x2 * s)
    torch.mul(x2, c, out=out[..., r : 2 * r]).add_(x1 * s)
    out[..., 2 * r :] = x[..., 2 * r :]
    return out


@register("qkv_heads", always)
def qkv_heads(
    qkv: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    eps: float,
    rope: tuple[torch.Tensor, torch.Tensor] | None,
    size: int,
) -> tuple[torch.Tensor, ...]:
    """From a projection qkv [n, 3 heads d] of n rows: q and k RMS-normed over each head and, with rope (cos and
    sin [n, r]), rotated; v as it is.  Each as `Group.attend` takes it, [size, n, heads / size, d]: the heads in
    `size` shares, share i at [i]."""
    n, d = qkv.shape[0], q_norm.shape[0]
    q, k, v = qkv.view(n, 3, -1, d).unbind(1)
    q, k = rms_norm(q, q_norm, eps), rms_norm(k, k_norm, eps)
    if rope is not None:
        q, k = rotate(q, *rope), rotate(k, *rope)
    return tuple(x.unflatten(1, (size, -1)).transpose(0, 1).contiguous() for x in (q, k, v))


#: float8_e4m3fn's largest finite value: a row is scaled so that its largest magnitude lands on it.
FP8_MAX = 448.0


@register("quantize_rows", always)
def quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x [m, k] as float8_e4m3fn, a scale a row: x ~= q * scale, scale [m, 1] float32, each row's largest
    magnitude at FP8_MAX.  The scale is the largest magnitude times 1 / FP8_MAX (as float32) and the row over it
    an IEEE division, as the Triton pass computes them; its cast to float8 is the hardware's, a few codes in a
    thousand a step from torch's."""
    scale = (x.abs().amax(dim=-1, keepdim=True).float() * (1.0 / FP8_MAX)).clamp_min(1e-12)
    return (x.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn), scale


#: MX (OCP microscaling): a scale per block of this many along k, a power of two (float8_e8m0fnu).
MX_BLOCK = 32


def mx_exponents(amax: torch.Tensor) -> torch.Tensor:
    """The exponent e of the least power of two at least amax / FP8_MAX, exactly (from its bits), within
    [-126, 126], int32: a block over 2^e has its largest magnitude at most FP8_MAX."""
    y = (amax.float() / FP8_MAX).clamp_min(2.0**-126)
    bits = y.view(torch.int32)
    return (((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).int()).clamp(-126, 126)


def _power(e: torch.Tensor) -> torch.Tensor:
    """2^e, exactly (from the bits), for int32 e within the normal range."""
    return ((e + 127) << 23).view(torch.float32)


@register("quantize_mx", always)
def quantize_mx(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x [m, k] as MXFP8: float8_e4m3fn codes [m, k] and a scale a block of 32 along k, [m, k / 32]
    float8_e8m0fnu, the least power of two that puts the block within FP8_MAX (`mx_exponents`).  A last block
    short of 32 is scaled over what it has."""
    m, k = x.shape
    blocks = F.pad(x.float(), (0, -k % MX_BLOCK)).view(m, -1, MX_BLOCK)
    e = mx_exponents(blocks.abs().amax(-1))
    q = (blocks * _power(-e)[..., None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).view(m, -1)[:, :k]
    return q.contiguous(), (e + 127).to(torch.uint8).view(torch.float8_e8m0fnu)


def mx_blocked(scales: torch.Tensor) -> torch.Tensor:
    """MX scales [rows, cols] as cuBLAS reads them: tiles of 128 rows by 4 columns, each 512 bytes, a row r of a
    tile at (r % 32) * 16 + (r // 32) * 4 (torchao's `to_blocked`), rows and columns padded with zeros.  1-D."""
    rows, cols = scales.shape
    nr, nc = -(-rows // 128), -(-cols // 4)
    padded = torch.zeros((nr * 128, nc * 4), dtype=torch.uint8, device=scales.device)
    padded[:rows, :cols] = scales.view(torch.uint8)
    tiles = padded.view(nr, 128, nc, 4).permute(0, 2, 1, 3)
    return tiles.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1).view(torch.float8_e8m0fnu)


@register("fp8_weights", always)
def fp8_weights(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A weight as `fp8_linear` takes it: a scale a row (`quantize_rows`); the Triton ones may choose MX."""
    return quantize_rows(w)


def _plain(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """float8 codes [m, k] with their scales, a row's ([m, 1] float32) or MX ([m, k / 32] e8m0), in float32."""
    if s.dtype == torch.float8_e8m0fnu:
        e = s.view(torch.uint8).int() - 127
        blocks = F.pad(q.float(), (0, -q.shape[1] % MX_BLOCK)).view(q.shape[0], -1, MX_BLOCK)
        return (blocks * _power(e)[..., None]).view(q.shape[0], -1)[:, : q.shape[1]]
    return q.float() * s


@register("fp8_gemm", always)
def fp8_gemm(
    x: torch.Tensor, x_scale: torch.Tensor, w: torch.Tensor, w_scale: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """x @ W.T of operands already in float8, each with its scales: in float32 from the dequantized operands,
    rounded to `dtype`."""
    return (_plain(x, x_scale) @ _plain(w, w_scale).T).to(dtype)


@register("modulated_norm_mx", always)
def modulated_norm_mx(
    x: torch.Tensor, weight: torch.Tensor, eps: float, shift: torch.Tensor, scale: torch.Tensor, which: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """`modulated_norm`, as x's dtype, as MXFP8 (`quantize_mx`): what a GEMM after it reads."""
    return quantize_mx(modulated_norm(x, weight, eps, shift, scale, which))


@register("silu_mul_mx", always)
def silu_mul_mx(gate: torch.Tensor, up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`silu_mul`, as its dtype, as MXFP8 (`quantize_mx`)."""
    return quantize_mx(silu_mul(gate, up))


#: NVFP4: E2M1 values, two a byte (the first in the low nibble), an e4m3 scale per block of 16 along k.
FP4_BLOCK, FP4_MAX = 16, 6.0
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
#: The magnitudes between E2M1's, and whether a tie there goes up: to the nearest, ties to the even code (as
#: Blackwell's cvt.rn rounds).
E2M1_MIDS = ((0.25, False), (0.75, True), (1.25, False), (1.75, True), (2.5, False), (3.5, True), (5.0, False))


@register("quantize_fp4", always)
def quantize_fp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x [m, k] as NVFP4: E2M1 codes [m, k / 2] (float4_e2m1fn_x2) and a scale a block of 16 along k, [m, k / 16]
    float8_e4m3fn, the block's largest magnitude over 6 (rounded to e4m3, at most 448: a block larger than
    6 x 448 saturates)."""
    m, k = x.shape
    blocks = F.pad(x.float(), (0, -k % FP4_BLOCK)).view(m, -1, FP4_BLOCK)  # a last block short of 16, padded
    scale = (blocks.abs().amax(-1) / FP4_MAX).clamp(max=448.0).to(torch.float8_e4m3fn)
    s = scale.float()
    y = torch.where(s[..., None] > 0, blocks / s[..., None], torch.zeros_like(blocks))
    a = y.abs()
    idx = sum(((a >= t) if up else (a > t)).to(torch.uint8) for t, up in E2M1_MIDS)
    code = (idx | (torch.signbit(y).to(torch.uint8) << 3)).view(m, -1)  # a negative value rounded to 0 keeps its sign
    return (code[:, 0::2] | (code[:, 1::2] << 4)).contiguous().view(torch.float4_e2m1fn_x2), scale


def _fp4_plain(q: torch.Tensor, s: torch.Tensor, k: int | None = None) -> torch.Tensor:
    """NVFP4 codes [m, k / 2] with their scales [m, k / 16], in float32 [m, k]."""
    b = q.view(torch.uint8)
    code = torch.stack([b & 0xF, b >> 4], -1).view(b.shape[0], -1).long()
    table = torch.tensor(E2M1, device=b.device)
    v = table[code & 7] * torch.where(code >= 8, -1.0, 1.0)
    return (v.view(b.shape[0], -1, FP4_BLOCK) * s.float()[..., None]).view(b.shape[0], -1)[:, :k]


@register("fp4_weights", always)
def fp4_weights(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """A weight as NVFP4 with a scale a tensor: W ~= codes x block scales x g, g its largest magnitude over
    6 x 448, so that its block scales fill e4m3's range."""
    g = max(w.abs().amax().float().item() / (FP4_MAX * 448.0), 1e-30)
    return (*quantize_fp4(w.float() / g), g)


@register("fp4_gemm", always)
def fp4_gemm(
    x: torch.Tensor, x_scale: torch.Tensor, w: torch.Tensor, w_scale: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """x @ W.T of NVFP4 operands (codes and block scales, no tensor scales): in float32, rounded to `dtype`."""
    k = min(x.shape[1], w.shape[1]) * 2
    return (_fp4_plain(x, x_scale)[:, :k] @ _fp4_plain(w, w_scale)[:, :k].T).to(dtype)


@register("modulated_norm_fp4", always)
def modulated_norm_fp4(
    x: torch.Tensor, weight: torch.Tensor, eps: float, shift: torch.Tensor, scale: torch.Tensor, which: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """`modulated_norm`, as x's dtype, as NVFP4 (`quantize_fp4`)."""
    return quantize_fp4(modulated_norm(x, weight, eps, shift, scale, which))


@register("silu_mul_fp4", always)
def silu_mul_fp4(gate: torch.Tensor, up: torch.Tensor, alpha: float) -> tuple[torch.Tensor, torch.Tensor]:
    """SwiGLU of a GEMM's output short of its weight's scale `alpha`: silu(alpha gate) (alpha up), in float32,
    as gate's dtype, as NVFP4."""
    y = (F.silu(gate.float() * alpha) * (up.float() * alpha)).to(gate.dtype)
    return quantize_fp4(y.reshape(-1, y.shape[-1]))


@register("fp8_linear", always)
def fp8_linear(x: torch.Tensor, w: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    """x [m, k] @ W.T, with W [n, k] given as float8_e4m3fn and its scales, and x quantized as W was: a scale a row
    (w_scale [n, 1] float32, `quantize_rows`) or MX (w_scale [n, k / 32] float8_e8m0fnu, `quantize_mx`).  In
    float32 from the dequantized operands, rounded to x's dtype."""
    quantize = quantize_mx if w_scale.dtype == torch.float8_e8m0fnu else quantize_rows
    return fp8_gemm(*quantize(x), w, w_scale, x.dtype)


@register("moe", always)
def moe(
    x: torch.Tensor, router: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor, top_k: int, renorm: bool
) -> torch.Tensor:
    """A sparse SwiGLU layer: x [T, H]; router [E, H]; gate_up [E, 2I, H] (gate first); down [E, H, I]."""
    w, idx = route(x, router, top_k, renorm)
    out = torch.zeros_like(x)
    for e in idx.unique().tolist():
        tok, slot = (idx == e).nonzero(as_tuple=True)
        gate, up = torch.nn.functional.linear(x[tok], gate_up[e]).chunk(2, dim=-1)
        y = torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, down[e])
        out.index_add_(0, tok, (y * w[tok, slot, None]).to(out.dtype))
    return out
