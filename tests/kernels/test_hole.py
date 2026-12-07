"""A row's hole in its keys (`attention`'s `hole` and `q_before`), held to attention over what the row keeps laid
out again from its prompt on: what a model that forgot a stretch of its context attends to, its keys left where
they were computed.  Of the torch reference, on the CPU; the fast kernel is held to the reference on a card."""

import pytest
import torch

from trio_engine.kernels import reference

TPP, KVH, G, D = 4, 2, 2, 16


def turned(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """`x` [n, heads, D] as RoPE turns it at `positions`."""
    inv = 1.0 / 1e4 ** (torch.arange(0, D, 2, dtype=torch.float64) / D)
    a = positions.double()[:, None] * inv[None, :]
    q, _ = reference.rope(x, x[:, :0], a.cos().float(), a.sin().float())
    return q


def laid_out(keys: torch.Tensor, values: torch.Tensor, at: list[int], pages: int):
    """Caches of `pages` pages a chunk, positions `at[i]` of a table holding keys[i] and values[i], and the table."""
    k_cache = torch.zeros(1, pages, TPP, KVH, D)
    v_cache = torch.zeros(1, pages, TPP, KVH, D)
    for i, j in enumerate(at):
        k_cache[0, j // TPP, j % TPP] = keys[i]
        v_cache[0, j // TPP, j % TPP] = values[i]
    return k_cache, v_cache, torch.arange(pages, dtype=torch.int32)[None]


@pytest.mark.parametrize(
    "prompt, forgot, kept, nq",
    [
        (6, 13, 9, 3),  # the hole begins and ends inside pages, and two pages wholly of it are gone
        (8, 4, 5, 1),  # it is a page whole: the page is gone, and nothing of it is in the table
        (8, 3, 5, 1),  # it begins where a page does, and is no page's whole
        (5, 30, 12, 12),  # a chunk of what it keeps, many pages gone
        (1, 7, 3, 1),  # a prompt of one position
    ],
)
def test_a_row_attends_past_its_hole_as_though_what_it_forgot_had_never_been(prompt, forgot, kept, nq):
    """Keys of a prompt at 0.., of what the row forgot after them, and of what it keeps after that, each turned
    where it was computed; the pages wholly of what it forgot are gone from its table (`base`).  Its queries,
    turned where they are, attend to the prompt and to what it keeps as queries turned as many positions
    sooner attend to the prompt and to what it keeps put right after it."""
    g = torch.Generator().manual_seed(prompt * 100 + forgot)
    total = prompt + forgot + kept
    keys, values = torch.randn(total, KVH, D, generator=g), torch.randn(total, KVH, D, generator=g)
    q = torch.randn(nq, KVH * G, D, generator=g)
    absolute = torch.arange(total)
    pinned = -(-prompt // TPP)
    base = TPP * max(0, (prompt + forgot) // TPP - pinned)
    # Where each position held is in the table: the prompt's pages first, then the rest from `base` on.
    held = [p for p in range(total) if p < pinned * TPP or p >= pinned * TPP + base]
    index = [p if p < pinned * TPP else p - base for p in held]
    k_cache, v_cache, table = laid_out(
        turned(keys[held], absolute[held]), values[held], index, -(-(total - base) // TPP)
    )
    queries = absolute[total - nq :]
    hole = torch.tensor([[prompt, prompt + forgot - base]], dtype=torch.int32)
    cu = torch.tensor([0, nq], dtype=torch.int32)
    got = reference.attention(
        turned(q, queries),
        k_cache,
        v_cache,
        cu,
        torch.tensor([total - base], dtype=torch.int32),
        table,
        TPP,
        D**-0.5,
        nq,
        hole=hole,
        q_before=turned(q, queries - forgot),
    )

    kept_at = [p for p in range(total) if p < prompt or p >= prompt + forgot]
    k_cache, v_cache, table = laid_out(
        turned(keys[kept_at], torch.arange(len(kept_at))), values[kept_at], list(range(len(kept_at))), -(-total // TPP)
    )
    want = reference.attention(
        turned(q, queries - forgot),
        k_cache,
        v_cache,
        cu,
        torch.tensor([len(kept_at)], dtype=torch.int32),
        table,
        TPP,
        D**-0.5,
        nq,
    )
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_a_row_with_no_hole_beside_one_with_a_hole_attends_to_all_it_has():
    """A hole of nothing, (0, 0), hides nothing and reads no query before: rows of a batch are each their own."""
    g = torch.Generator().manual_seed(5)
    k_cache, v_cache = torch.randn(1, 8, TPP, KVH, D, generator=g), torch.randn(1, 8, TPP, KVH, D, generator=g)
    q, before = torch.randn(2, KVH * G, D, generator=g), torch.randn(2, KVH * G, D, generator=g)
    tables = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int32)
    cu, lens = torch.tensor([0, 1, 2], dtype=torch.int32), torch.tensor([15, 13], dtype=torch.int32)
    args = (k_cache, v_cache, cu, lens, tables, TPP, D**-0.5, 1)
    got = reference.attention(q, *args, hole=torch.tensor([[0, 0], [3, 9]], dtype=torch.int32), q_before=before)
    plain = reference.attention(q, *args)
    torch.testing.assert_close(got[0], plain[0])
    assert not torch.allclose(got[1], plain[1])
