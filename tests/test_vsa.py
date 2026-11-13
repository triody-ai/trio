"""Video sparse attention against FastVideo's backend (`video_sparse_attn_h3.py`), ported here as it is written:
its tile geometry, its padded tile buffers, its pooling and block mask, and its fine and compressed attention.
cesium lays the sequence out in tiles once and never pads; each must still give FastVideo's answer."""

import math

import pytest
import torch
import torch.nn.functional as F

from cesium.kernels import reference
from cesium.models import vsa

TILE = (4, 4, 4)


def fastvideo_geometry(segments: tuple) -> tuple:
    """FastVideo's `_h3_segment_tile_geometry` (64-row tiles), from its `get_tile_partition_indices`,
    `construct_variable_block_sizes` and `get_non_pad_index`: (tile_partition_indices, variable_block_sizes,
    untile_combined_index, num_prefix_tiles, video_tile_spans)."""
    elems = math.prod(TILE)
    prefix_sizes, prefix_rows, video, cursor = [], [], [], 0
    for segment in segments:
        if isinstance(segment, tuple):
            video.append((cursor, segment))
            cursor += math.prod(segment)
            continue
        full, rem = divmod(segment, elems)
        prefix_sizes += [elems] * full + ([rem] if rem else [])
        prefix_rows.append(torch.arange(cursor, cursor + segment))
        cursor += segment
    parts, sizes, spans, at = [], [], [], len(prefix_sizes)
    for start, (T, H, W) in video:
        ts, hs, ws = TILE
        indices = torch.arange(T * H * W).reshape(T, H, W)
        ls, region = [], []
        for t in range(math.ceil(T / ts)):
            for h in range(math.ceil(H / hs)):
                for w in range(math.ceil(W / ws)):
                    cube = indices[
                        t * ts : min(t * ts + ts, T), h * hs : min(h * hs + hs, H), w * ws : min(w * ws + ws, W)
                    ]
                    ls.append(cube.flatten())
                    region.append(cube.numel())
        parts.append(torch.cat(ls) + start)
        sizes.append(torch.tensor(region))
        spans.append((at, at + len(region)))
        at += len(region)
    partition = torch.cat(prefix_rows + parts)
    block_sizes = torch.cat([torch.tensor(prefix_sizes, dtype=torch.long)] + sizes)
    n = block_sizes.numel()
    pad = torch.arange(n)[:, None] * elems + torch.arange(elems)[None, :]
    non_pad = pad[torch.arange(elems)[None, :] < block_sizes[:, None]]
    return partition, block_sizes, non_pad[torch.argsort(partition)], len(prefix_sizes), tuple(spans)


def fastvideo_block_mask(scores, num_prefix_tiles, sparsity, spans):
    """`_build_block_mask`, exempt: every query keeps the prefix columns and its top-k of the video's; prefix rows
    stay dense."""
    mask = torch.zeros_like(scores, dtype=torch.bool)
    for start, end in spans:
        k = max(1, min(math.ceil((1 - sparsity) * (end - start)), end - start))
        mask.scatter_(-1, scores[..., start:end].topk(k, dim=-1).indices + start, True)
    mask[..., :num_prefix_tiles] = True
    mask[:, :, :num_prefix_tiles, :] = True
    return mask


def fastvideo_vsa(q, k, v, gate, segments, sparsity):
    """FastVideo's H3 VSA over q, k, v, gate [S, heads, d] in packed order -> [S, heads, d] in packed order: tiled
    into a zero-padded buffer, pooled (sum over a tile's 64 slots / its size), scored, masked, a block-sparse
    attention whose keys past a tile's size are masked, then `addcmul` of the compressed attention and the
    gate, untiled."""
    _, block_sizes, untile, prefix, spans = fastvideo_geometry(segments)
    n, heads, d = block_sizes.numel(), q.shape[1], q.shape[2]

    def tile(x):
        buf = x.new_zeros((n * 64, heads, d))
        buf[untile] = x
        return buf

    tq, tk, tv, tg = (tile(x) for x in (q, k, v, gate))

    def pool(x):
        return (x.view(n, 64, heads, d).sum(dim=1, dtype=torch.float32) / block_sizes.view(-1, 1, 1)).permute(1, 0, 2)

    scores = pool(tq) @ pool(tk).transpose(-2, -1) / d**0.5
    mask = fastvideo_block_mask(scores[None], prefix, sparsity, spans)[0]
    token_tile = torch.arange(n).repeat_interleave(64)
    valid = (torch.arange(64)[None, :] < block_sizes[:, None]).reshape(-1)
    full = mask[:, token_tile][:, :, token_tile] & valid[None, None, :]
    o = F.scaled_dot_product_attention(*(x.transpose(0, 1)[None] for x in (tq, tk, tv)), attn_mask=full[None])
    out = o[0].transpose(0, 1).to(q.dtype)
    compressed = (torch.softmax(scores, dim=-1) @ pool(tv)).permute(1, 0, 2).to(out.dtype)
    out = torch.addcmul(out.view(n, 64, heads, d), compressed.unsqueeze(1), tg.view(n, 64, heads, d))
    return out.view(n * 64, heads, d)[untile]


#: Text and audio runs, then a video grid partial along every axis.
SEGMENTS = (70, 13, (6, 5, 7))


def tiles_of(segments, sparsity) -> vsa.Tiles:
    dense, at = [], 0
    for s in segments[:-1]:
        dense.append((at, s))
        at += s
    return vsa.Tiles.of(dense, (at, segments[-1]), sparsity)


@pytest.mark.parametrize("segments", [SEGMENTS, (207, 414, (37, 24, 42)), (5, 0, 64, (4, 4, 4))])
def test_the_tiles_are_fastvideo_s(segments):
    """The order, the tiles' sizes and how many are dense are FastVideo's geometry's, at the real 5-second canvas
    too (37 x 24 x 42 patches after 207 text and 414 audio rows: 11 dense tiles, 660 video tiles, 66 kept)."""
    partition, block_sizes, _, prefix, _ = fastvideo_geometry(tuple(s for s in segments if s != 0))
    t = tiles_of(segments, 0.9)
    assert torch.equal(t.order, partition)
    assert torch.equal(t.starts.diff().long(), block_sizes) and t.starts[0] == 0
    assert t.prefix == prefix
    assert t.keep == max(1, math.ceil(0.1 * (block_sizes.numel() - prefix)))
    if segments[-1] == (37, 24, 42):
        assert (t.prefix, t.n - t.prefix, t.keep) == (11, 660, 66)


@pytest.mark.parametrize("sparsity", [0.75, 0.0])
def test_vsa_is_fastvideo_s_backend(sparsity):
    """cesium's VSA on the rows in tiles, through the reference kernels, is FastVideo's on the packed rows: the same
    pooled scores, the same picks, the same fine and compressed attention."""
    g = torch.Generator().manual_seed(0)
    S = 70 + 13 + 6 * 5 * 7
    q, k, v, gate = (torch.randn(S, 2, 16, generator=g) for _ in range(4))
    want = fastvideo_vsa(q, k, v, gate, SEGMENTS, sparsity)
    t = tiles_of(SEGMENTS, sparsity)
    heads_first = [x[t.order].transpose(0, 1).contiguous() for x in (q, k, v)]
    got = vsa.attention(*heads_first, gate[t.order], t, reference.tile_means, reference.tile_attention)
    torch.testing.assert_close(got[torch.argsort(t.order)], want, rtol=1e-5, atol=1e-5)


def test_with_every_tile_kept_and_no_gate_it_is_full_attention():
    """Sparsity 0 keeps every tile; a zero gate adds nothing: attention over every row."""
    g = torch.Generator().manual_seed(1)
    S = 70 + 13 + 6 * 5 * 7
    q, k, v = (torch.randn(S, 2, 16, generator=g) for _ in range(3))
    t = tiles_of(SEGMENTS, 0.0)
    heads_first = [x[t.order].transpose(0, 1).contiguous() for x in (q, k, v)]
    got = vsa.attention(*heads_first, torch.zeros(S, 2, 16), t, reference.tile_means, reference.tile_attention)
    torch.testing.assert_close(got[torch.argsort(t.order)], reference.full_attention(q, k, v), rtol=1e-5, atol=1e-5)


def test_a_tile_s_mean_is_its_rows():
    g = torch.Generator().manual_seed(2)
    t = tiles_of(SEGMENTS, 0.9)
    x = torch.randn(3, t.order.numel(), 8, generator=g)
    (means,) = reference.tile_means((x,), t.starts)
    for i in (0, 2, t.prefix, t.n - 1):
        a, b = t.starts[i], t.starts[i + 1]
        torch.testing.assert_close(means[:, i], x[:, a:b].mean(1))
