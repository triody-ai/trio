"""Video sparse attention (VSA), as FastVideo trains its students with it: attention over tiles of at most 64
rows, in which a video query attends to every dense row and only the video tiles its tile's pooled scores rank
highest, plus a gated attention over every tile's mean (the compression branch).

The sequence is laid out in tiles once, at the start of a forward (`Tiles.order`), and back at its end: every
op but attention is a row's own, so between the two only attention knows the rows moved."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

#: A video tile, (frames, rows, columns) of patches.
TILE = (4, 4, 4)
#: The rows a tile holds at most.
ROWS = math.prod(TILE)


def keep(sparsity: float, tiles: int) -> int:
    """The video tiles a video query tile keeps of `tiles`: FastVideo's `compute_topk`, at least one."""
    return max(1, min(math.ceil((1 - sparsity) * tiles), tiles))


@dataclass
class Tiles:
    """A packed sequence in tile order: the dense runs' rows first (text, condition rows, audio), each run cut in
    tiles of 64 and none across runs; then the video's tiles, cubes of TILE patches in raster order (frame,
    row, column), a cube's rows in raster order too, the last ones along each axis smaller where it does not
    divide.  `order` [S]: the packed row at each place of the tiled sequence; `starts` [n + 1]: where each tile
    starts in it; `prefix`: how many of the tiles are dense, the first ones, and `rows` how many rows they hold;
    `keep`: how many of the video's tiles a video query tile attends to."""

    order: torch.Tensor
    starts: torch.Tensor
    prefix: int
    keep: int
    rows: int

    @classmethod
    def of(cls, dense: list[tuple[int, int]], video: tuple[int, tuple[int, int, int]], sparsity: float) -> Tiles:
        """`dense`: (first row, rows) runs of the packed sequence; `video`: its first row and its patches' grid,
        (frames, rows, columns), raster order."""
        rows, sizes = [], []
        for at, n in dense:
            if n:
                rows.append(torch.arange(at, at + n))
                sizes += [ROWS] * (n // ROWS) + ([n % ROWS] if n % ROWS else [])
        at, grid = video
        axes = [torch.arange(g) // t for g, t in zip(grid, TILE)]
        counts = [math.ceil(g / t) for g, t in zip(grid, TILE)]
        t, h, w = torch.meshgrid(*axes, indexing="ij")
        tile = ((t * counts[1] + h) * counts[2] + w).flatten()
        # Sorting by tile alone keeps each tile's rows in the order they were: raster, within it.
        order = torch.cat([*rows, torch.argsort(tile, stable=True) + at])
        sizes = torch.cat([torch.tensor(sizes, dtype=torch.long), torch.bincount(tile, minlength=math.prod(counts))])
        starts = torch.cat([sizes.new_zeros(1), sizes.cumsum(0)]).to(torch.int32)
        prefix = len(sizes) - math.prod(counts)
        return cls(order, starts, prefix, keep(sparsity, math.prod(counts)), int(sizes[:prefix].sum()))

    @property
    def n(self) -> int:
        return self.starts.numel() - 1

    def to(self, device: torch.device) -> Tiles:
        return Tiles(self.order.to(device), self.starts.to(device), self.prefix, self.keep, self.rows)


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    tiles: Tiles,
    tile_means: Callable,
    tile_attention: Callable,
    tile_topk: Callable | None = None,
    means: tuple | None = None,
) -> torch.Tensor:
    """VSA over q, k, v [heads, S, d] (heads first, the rows in tile order) -> [S, heads, d].  Each tile's mean
    query scores each tile's mean key (in float32, over sqrt(d)); a dense tile's queries attend to every row, a
    video tile's to the dense tiles and the `keep` video tiles it scores highest; then each row adds its
    `gate` [S, heads, d] times its tile's attention over the tiles' means (softmax of the scores, over the
    mean values), as FastVideo's backend does."""
    d, a = q.shape[2], tiles.prefix
    mq, mk, mv = means if means is not None else tile_means((q, k, v), tiles.starts)  # [heads, n, d] float32
    scores = mq @ mk.transpose(1, 2) / d**0.5
    if tile_topk is not None:
        top = tile_topk(scores, a, tiles.keep)
    else:
        top = scores[:, a:, a:].topk(tiles.keep, dim=-1, sorted=False).indices.add_(a).to(torch.int32)
    compressed = (scores.softmax(-1) @ mv).to(q.dtype)
    return tile_attention(q, k, v, tiles.starts, top, gate, compressed, tiles.rows)
