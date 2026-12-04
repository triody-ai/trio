"""Video sparse attention against FastVideo's backend (`video_sparse_attn_h3.py`), ported here as it is written:
its tile geometry, its padded tile buffers, its pooling and block mask, and its fine and compressed attention.
trio lays the sequence out in tiles once and never pads; each must still give FastVideo's answer."""

import math

import pytest
import torch

from support.vsa import fastvideo_geometry, fastvideo_vsa
from trio_engine.kernels import reference
from trio_engine.models import vsa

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
    """trio's VSA on the rows in tiles, through the reference kernels, is FastVideo's on the packed rows: the same
    pooled scores, the same picks, the same fine and compressed attention."""
    g = torch.Generator().manual_seed(0)
    S = 70 + 13 + 6 * 5 * 7
    q, k, v, gate = (torch.randn(S, 2, 16, generator=g) for _ in range(4))
    want = fastvideo_vsa(q, k, v, gate, SEGMENTS, sparsity)
    t = tiles_of(SEGMENTS, sparsity)
    heads_first = [x[t.order].transpose(0, 1).contiguous() for x in (q, k, v)]
    got = vsa.attention(*heads_first, gate[t.order], t, reference.tile_means, reference.tile_attention)
    torch.testing.assert_close(got[torch.argsort(t.order)], want, rtol=1e-5, atol=1e-5)
