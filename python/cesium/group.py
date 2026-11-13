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

    def attend(self, parts, sizes: list[int], attention) -> torch.Tensor:
        """Attention over every rank's rows, a share of the heads a rank (sequence parallel, Ulysses), a part of
        the heads at a time.  `parts` yields each part's q, k and v [size, n, h, d]: this rank's rows of each
        rank's share of the part's heads, rank i's at [i] (`qkv_heads` lays them out so).  Each rank attends with
        its share, `attention(q, k, v)` over every row [sum(sizes), h, d] -> [sum(sizes), h, d], and gets back its
        own rows with every head, [n, heads, d]: heads in order, part p of rank i's share the p-th h of them.

        The parts are a pipeline.  A part's rows set off as soon as it is made, while the next one is (`parts` is
        asked for one at a time); a part attends as soon as its rows are in, while the next one's come in and the
        last one's go back."""
        if self.size == 1:
            o = [attention(q[0], k[0], v[0]) for q, k, v in parts]
            return o[0] if len(o) == 1 else torch.cat(o, dim=1)
        coming = []
        for q, k, v in parts:
            n, mine = q.shape[1], [q.shape[1]] * self.size
            rows = [x.new_empty((sum(sizes), *x.shape[2:])) for x in (q, k, v)]
            coming.append((rows, [self._trade(r, x.flatten(0, 1), sizes, mine) for r, x in zip(rows, (q, k, v))]))
        going = []
        for rows, trades in coming:
            for t in trades:
                t.wait()  # the compute stream waits for the rows, not this thread
            o = attention(*rows).contiguous()
            back = o.new_empty((self.size * n, *o.shape[1:]))
            going.append((back, self._trade(back, o, mine, sizes)))
        out = q.new_empty((n, self.size, len(going), *q.shape[2:]))  # [row, rank, part, head, d]: heads in order
        for p, (back, trade) in enumerate(going):
            trade.wait()
            out[:, :, p] = back.view(self.size, n, *back.shape[1:]).transpose(0, 1)
        return out.view(n, -1, q.shape[-1])

    def _trade(self, out: torch.Tensor, x: torch.Tensor, receive: list[int], send: list[int]):
        """All-to-all, under way: runs of x's rows [send[i] for rank i] out, runs of out's [receive[i] from rank i]
        in.  The work to wait on."""
        return dist.all_to_all_single(
            out, x, output_split_sizes=receive, input_split_sizes=send, group=self.handle, async_op=True
        )

    def all_gather(self, x: torch.Tensor, sizes: list[int]) -> torch.Tensor:
        """Every rank's x [its rows, ...] on every rank, ranks in order: [sum(sizes), ...]."""
        if self.size == 1:
            return x
        out = x.new_empty((sum(sizes), *x.shape[1:]))
        dist.all_to_all_single(
            out,
            torch.cat([x] * self.size),
            output_split_sizes=sizes,
            input_split_sizes=[x.shape[0]] * self.size,
            group=self.handle,
        )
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
