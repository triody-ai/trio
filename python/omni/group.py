"""A group of devices one stepper runs on: this device's rank among them, and the collectives between them.

A stepper on a group is written once, as one rank's program: it computes its share and exchanges what the
others need through these collectives.  A group of one is the identity, so the same code runs on one
device with nothing exchanged and nothing copied.

Rows are split into contiguous runs, one a rank, the first ones a row longer when they do not divide:
every exchange takes the runs' lengths, so nothing is padded and nothing has to be masked.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class Group:
    rank: int = 0
    size: int = 1
    #: The members' ranks in the world of workers, the leader first.
    ranks: tuple[int, ...] = (0,)
    #: torch.distributed's handle on them; None for a group of one.
    handle: object = None

    @property
    def leader(self) -> bool:
        """The rank that holds a node's pages and reports what a step made."""
        return self.rank == 0

    def split(self, n: int) -> list[int]:
        """n rows as `size` contiguous runs, the first n % size of them a row longer."""
        q, r = divmod(n, self.size)
        return [q + (i < r) for i in range(self.size)]

    def rows(self, n: int) -> tuple[int, int]:
        """This rank's run of n rows: [lo, hi)."""
        sizes = self.split(n)
        lo = sum(sizes[: self.rank])
        return lo, lo + sizes[self.rank]

    def broadcast(self, x: torch.Tensor) -> torch.Tensor:
        """The leader's x, in place on every rank."""
        if self.size > 1:
            dist.broadcast(x, src=self.ranks[0], group=self.handle)
        return x

    def rows_to_heads(self, x: torch.Tensor, sizes: list[int]) -> torch.Tensor:
        """[this rank's rows, ..., heads, d] -> [all rows, ..., heads / size, d]: every rank's rows of its share of
        the heads, ranks in order.  What sequence parallel does before attention; `sizes` is every rank's rows."""
        if self.size == 1:
            return x
        h = x.shape[-2] // self.size
        send = torch.cat([x[..., i * h : (i + 1) * h, :] for i in range(self.size)])
        out = x.new_empty((sum(sizes), *x.shape[1:-2], h, x.shape[-1]))
        dist.all_to_all_single(out, send, output_split_sizes=sizes, input_split_sizes=[x.shape[0]] * self.size,
                               group=self.handle)
        return out

    def heads_to_rows(self, x: torch.Tensor, sizes: list[int]) -> torch.Tensor:
        """The inverse of `rows_to_heads`: [all rows, ..., heads / size, d] -> [this rank's rows, ..., heads, d]."""
        if self.size == 1:
            return x
        n = sizes[self.rank]
        out = x.new_empty((self.size * n, *x.shape[1:]))
        dist.all_to_all_single(out, x.contiguous(), output_split_sizes=[n] * self.size, input_split_sizes=sizes,
                               group=self.handle)
        # Rank i sent its share of the heads, the i-th block of them.
        return torch.cat(out.view(self.size, n, *x.shape[1:]).unbind(0), dim=-2)

    def all_gather(self, x: torch.Tensor, sizes: list[int]) -> torch.Tensor:
        """Every rank's x [its rows, ...] on every rank, ranks in order: [sum(sizes), ...]."""
        if self.size == 1:
            return x
        out = x.new_empty((sum(sizes), *x.shape[1:]))
        dist.all_to_all_single(out, torch.cat([x] * self.size), output_split_sizes=sizes,
                               input_split_sizes=[x.shape[0]] * self.size, group=self.handle)
        return out

    def gather(self, x: torch.Tensor, sizes: list[int]) -> torch.Tensor | None:
        """Every rank's x [its rows, ...] on the leader, ranks in order: [sum(sizes), ...]; None elsewhere."""
        if self.size == 1:
            return x
        send = [x.shape[0] if i == 0 else 0 for i in range(self.size)]
        recv = sizes if self.leader else [0] * self.size
        out = x.new_empty((sum(recv), *x.shape[1:]))
        dist.all_to_all_single(out, x.contiguous(), output_split_sizes=recv, input_split_sizes=send, group=self.handle)
        return out if self.leader else None
