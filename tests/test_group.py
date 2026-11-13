"""Collectives over a group of devices, on CPU processes (gloo), against what they mean in plain torch."""

import multiprocessing
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from cesium.group import Group

ROWS, HEADS, D = 7, 6, 4  # 7 rows split over 2 or 3 ranks do not divide


def full() -> torch.Tensor:
    """The tensor every rank holds a run of rows of."""
    return torch.arange(ROWS * HEADS * D, dtype=torch.float32).view(ROWS, HEADS, D)


def parts(x: torch.Tensor, size: int, n: int) -> list[torch.Tensor]:
    """x [rows, heads, d] as `Group.attend` takes it: n parts, each [size, rows, heads / size / n, d], part p of
    rank i's share of the heads at [i]."""
    return list(x.unflatten(-2, (size, n, -1)).permute(2, 1, 0, 3, 4).contiguous())


def _rank(rank: int, size: int, port: int, out, n: int) -> None:
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=size)
    g = Group(rank, size, tuple(range(size)), dist.new_group(list(range(size))))
    sizes = g.split(ROWS)
    lo, hi = g.rows(ROWS)
    mine = full()[lo:hi]
    seen = []

    def attention(q, k, v):
        seen.append(q.clone())
        return q * 2 + v

    back = g.attend(zip(*(parts(x, size, n) for x in (mine, mine + 1, mine * 3))), sizes, attention)
    gathered = g.gather(mine * 2, sizes)
    everyone = g.all_gather(mine * 3, sizes)
    b = torch.full((3,), float(rank))
    g.broadcast(b)
    out.put((rank, sizes, seen, back, mine, gathered, b, everyone))
    dist.destroy_process_group()


def _load(rank: int, size: int, port: int, out, path: str) -> None:
    from cesium.models import loader

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=size)
    g = Group(rank, size, tuple(range(size)), dist.new_group(list(range(size))))
    if not g.leader:

        def never(*_):
            raise AssertionError("only the leader reads the checkpoint")

        loader.tensors = never
    targets = {"a": torch.zeros(3, 2), "b": torch.zeros(5)}
    loader.load(Path(path), targets, g)
    out.put((rank, targets))
    dist.destroy_process_group()


def spmd(size: int, fn=_rank, *args) -> list:
    """Run `fn` on `size` processes; their results by rank."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = multiprocessing.get_context("spawn")
    out = ctx.Queue()
    procs = [ctx.Process(target=fn, args=(r, size, port, out, *args)) for r in range(size)]
    for p in procs:
        p.start()
    results = sorted((out.get(timeout=120) for _ in procs), key=lambda r: r[0])
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0
    return results


@pytest.mark.parametrize("size,n", [(2, 1), (2, 3), (3, 2)])
def test_rows_and_heads_trade_places_and_back(size, n):
    results = spmd(size, _rank, n)
    h = HEADS // size // n
    for rank, sizes, seen, back, mine, gathered, b, everyone in results:
        assert sizes == Group(0, size).split(ROWS) and sum(sizes) == ROWS
        # Each part of this rank's share of the heads attends over every row; back come this rank's rows, every head.
        heads = rank * n * h
        assert [x.shape for x in seen] == [(ROWS, h, D)] * n
        for p, q in enumerate(seen):
            assert torch.equal(q, full()[:, heads + p * h : heads + (p + 1) * h])
        assert torch.equal(back, mine * 5)
        # The leader has every rank's rows in order; the others nothing.
        assert torch.equal(gathered, full() * 2) if rank == 0 else gathered is None
        assert torch.equal(b, torch.zeros(3))
        assert torch.equal(everyone, full() * 3)


def test_a_group_of_one_is_the_identity():
    g = Group()
    x = full()
    assert g.leader and g.split(ROWS) == [ROWS] and g.rows(ROWS) == (0, ROWS)
    assert g.attend([(x[None],) * 3], [ROWS], lambda q, k, v: q).data_ptr() == x.data_ptr()
    assert g.gather(x, [ROWS]) is x
    assert g.all_gather(x, [ROWS]) is x
    assert g.broadcast(x) is x


def test_runs_are_contiguous_and_the_first_are_longer():
    g = [Group(r, 3) for r in range(3)]
    assert g[0].split(7) == [3, 2, 2]
    assert [x.rows(7) for x in g] == [(0, 3), (3, 5), (5, 7)]
    assert [x.rows(2) for x in g] == [(0, 1), (1, 2), (2, 2)]


def test_a_group_reads_its_weights_once(tmp_path):
    from safetensors.torch import save_file

    weights = {"a": torch.randn(3, 2), "b": torch.randn(5), "unwanted": torch.randn(4)}
    save_file(weights, tmp_path / "model.safetensors")
    for rank, targets in spmd(3, _load, str(tmp_path)):
        assert torch.equal(targets["a"], weights["a"]) and torch.equal(targets["b"], weights["b"]), rank
