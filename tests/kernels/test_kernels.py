"""Fast kernels against the torch references.  Needs a CUDA device."""

import pytest
import torch

from trio_engine.kernels import reference

pytestmark = pytest.mark.gpu
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

from trio_engine.kernels import paged, select  # noqa: E402


def paged_case(seed, rows, tpp=16, kvh=2, G=4, D=64, chunks=8, ppc=3, dtype=torch.bfloat16):
    """A batch of (nq, L) rows over a randomly laid out cache."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    H = kvh * G
    k_cache = torch.randn(chunks, ppc, tpp, kvh, D, device="cuda", dtype=dtype, generator=g)
    v_cache = torch.randn(chunks, ppc, tpp, kvh, D, device="cuda", dtype=dtype, generator=g)
    free = torch.randperm(chunks * ppc, device="cuda", generator=g).tolist()
    tables, cu, lens = [], [0], []
    for nq, L in rows:
        n = -(-L // tpp)
        tables.append([free.pop() for _ in range(n)])
        cu.append(cu[-1] + nq)
        lens.append(L)
    P = max(len(t) for t in tables)
    tables = torch.tensor([t + [0] * (P - len(t)) for t in tables], device="cuda", dtype=torch.int32)
    q = torch.randn(cu[-1], H, D, device="cuda", dtype=dtype, generator=g)
    return (
        q,
        k_cache,
        v_cache,
        torch.tensor(cu, device="cuda", dtype=torch.int32),
        torch.tensor(lens, device="cuda", dtype=torch.int32),
        tables,
    )


@pytest.mark.parametrize(
    "rows",
    [
        [(1, 1)],
        [(1, 17), (1, 48), (1, 5)],
        [(37, 37)],
        [(20, 50), (1, 33), (7, 7), (64, 70)],
    ],
)
def test_attention_matches_reference(rows):
    q, kc, vc, cu, lens, tables = paged_case(0, rows)
    max_q = max(nq for nq, _ in rows)
    got = paged.attention(q, kc, vc, cu, lens, tables, 16, 0.125, max_q)
    want = reference.attention(q, kc, vc, cu, lens, tables, 16, 0.125, max_q)
    torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)


def test_long_fp32_prefill_fits_the_device():
    """Full-width FP32 tiles exceed the per-block shared memory on SM120."""
    args = paged_case(11, [(512, 512), (7, 133)], G=8, D=128, chunks=16, dtype=torch.float32)
    got = paged.attention(*args, 16, 128**-0.5, 512)
    want = reference.attention(*args, 16, 128**-0.5, 512)
    torch.testing.assert_close(got, want, atol=2e-3, rtol=2e-3)


def test_attention_head_dim_128_and_fp16():
    q, kc, vc, cu, lens, tables = paged_case(1, [(3, 40), (1, 9)], kvh=4, G=2, D=128, dtype=torch.float16)
    got = paged.attention(q, kc, vc, cu, lens, tables, 16, 128**-0.5, 3)
    want = reference.attention(q, kc, vc, cu, lens, tables, 16, 128**-0.5, 3)
    torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "rows",
    [
        [(300, 300), (1, 90), (129, 400)],  # 128 query rows a program, keys from many pages
        [(0, 1), (200, 260), (0, 1)],  # rows with no queries, as a graph's spare rows are
    ],
)
def test_attention_long_prompts(rows):
    q, kc, vc, cu, lens, tables = paged_case(7, rows, kvh=4, G=8, D=128, chunks=64, ppc=4)
    max_q = max(nq for nq, _ in rows)
    got = paged.attention(q, kc, vc, cu, lens, tables, 16, 128**-0.5, max_q)
    want = reference.attention(q, kc, vc, cu, lens, tables, 16, 128**-0.5, max_q)
    torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("G, D", [(1, 64), (4, 128), (8, 128), (16, 64)])
def test_decode_attention_splits_long_contexts(G, D):
    """A query a row over contexts from one key to thousands: the keys split over programs and merged."""
    rows = [(1, 3000), (1, 1), (1, 70), (1, 1025)]
    q, kc, vc, cu, lens, tables = paged_case(9, rows, kvh=2, G=G, D=D, chunks=128, ppc=4)
    got = paged.attention(q, kc, vc, cu, lens, tables, 16, D**-0.5, 1)
    want = reference.attention(q, kc, vc, cu, lens, tables, 16, D**-0.5, 1)
    torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "rows, window",
    [
        ([(1, 3000), (1, 1), (1, 70), (1, 1025)], 1000),  # decode: whole splits of keys before the window
        ([(1, 45), (1, 40), (1, 3)], 40),  # the window ends inside a page, at it, and is not reached
        ([(20, 50), (1, 33), (7, 7), (64, 70)], 9),  # prompts: blocks of keys before some queries' window
        ([(300, 300), (129, 400)], 100),
    ],
)
def test_attention_keeps_to_a_window(rows, window):
    """A query sees the `window` positions ending with its own, though the table's first page holds older ones."""
    q, kc, vc, cu, lens, tables = paged_case(11, rows, kvh=2, G=4, D=128, chunks=128, ppc=4)
    max_q = max(nq for nq, _ in rows)
    got = paged.attention(q, kc, vc, cu, lens, tables, 16, 128**-0.5, max_q, window)
    want = reference.attention(q, kc, vc, cu, lens, tables, 16, 128**-0.5, max_q, window)
    assert not got.isnan().any()
    torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "rows, holes",
    [
        # decode: a hole inside a page, one across pages, none, and one in a context of many splits
        ([(1, 40), (1, 70), (1, 9), (1, 3000)], [(5, 13), (17, 50), (0, 0), (300, 330)]),
        # prompts: a hole across blocks of keys, one ending where a page does, and a row with none
        ([(20, 90), (7, 40), (64, 140)], [(33, 101), (3, 16), (0, 0)]),
        ([(1, 200), (129, 400)], [(1, 2), (100, 131)]),
    ],
)
def test_attention_hides_a_hole_and_reads_the_keys_before_it_with_the_queries_before(rows, holes):
    """Keys [lo, hi) of a row's table are not seen, and those before lo are scored with `q_before`."""
    q, kc, vc, cu, lens, tables = paged_case(13, rows, kvh=2, G=4, D=128, chunks=128, ppc=4)
    before = torch.randn_like(q)
    hole = torch.tensor(holes, device="cuda", dtype=torch.int32)
    max_q = max(nq for nq, _ in rows)
    args = (q, kc, vc, cu, lens, tables, 16, 128**-0.5, max_q)
    got = paged.attention(*args, hole=hole, q_before=before)
    want = reference.attention(*args, hole=hole, q_before=before)
    assert not got.isnan().any()
    torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)
    # And a hole of nothing is no hole.
    torch.testing.assert_close(
        paged.attention(*args, hole=torch.zeros_like(hole), q_before=before), paged.attention(*args)
    )


@pytest.mark.parametrize("D", [256, 32])
def test_attention_other_head_dims(D):
    q, kc, vc, cu, lens, tables = paged_case(5, [(1, 40), (9, 9), (1, 130)], kvh=4, G=4, D=D)
    got = paged.attention(q, kc, vc, cu, lens, tables, 16, D**-0.5, 9)
    want = reference.attention(q, kc, vc, cu, lens, tables, 16, D**-0.5, 9)
    torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)


def test_write_kv_matches_reference():
    g = torch.Generator(device="cuda").manual_seed(2)
    kc1 = torch.zeros(4, 3, 16, 2, 64, device="cuda", dtype=torch.bfloat16)
    vc1 = torch.zeros_like(kc1)
    kc2, vc2 = kc1.clone(), vc1.clone()
    T = 50
    k = torch.randn(T, 2, 64, device="cuda", dtype=torch.bfloat16, generator=g)
    v = torch.randn(T, 2, 64, device="cuda", dtype=torch.bfloat16, generator=g)
    # Distinct slots: duplicates would make the reference's write order undefined.
    flat = torch.randperm(4 * 3 * 16, device="cuda", generator=g)[:T]
    slots = torch.stack([flat // 48, flat % 48 // 16, flat % 16], 1)
    reference.write_kv(kc1, vc1, k, v, slots)
    paged.write_kv(kc2, vc2, k, v, slots)
    assert torch.equal(kc1, kc2) and torch.equal(vc1, vc2)
    # K and V as differently strided views of one fused projection, as models produce them.
    fused = torch.randn(T, 3, 2, 64, device="cuda", dtype=torch.bfloat16, generator=g)
    k2, v2 = fused[:, 0], fused[:, 2]
    k3 = k2.contiguous()
    reference.write_kv(kc1, vc1, k3, v2, slots)
    paged.write_kv(kc2, vc2, k3, v2, slots)
    assert torch.equal(kc1, kc2) and torch.equal(vc1, vc2)


def test_rms_norm_rope_silu_match_reference():
    g = torch.Generator(device="cuda").manual_seed(3)
    x = torch.randn(37, 896, device="cuda", dtype=torch.bfloat16, generator=g)
    w = torch.randn(896, device="cuda", dtype=torch.bfloat16, generator=g)
    torch.testing.assert_close(paged.rms_norm(x, w, 1e-6), reference.rms_norm(x, w, 1e-6), atol=1e-2, rtol=1e-2)

    q = torch.randn(37, 14, 64, device="cuda", dtype=torch.bfloat16, generator=g)
    k = torch.randn(37, 2, 64, device="cuda", dtype=torch.bfloat16, generator=g)
    pos = torch.randint(0, 4096, (37,), device="cuda", generator=g)
    inv = 1.0 / 10000 ** (torch.arange(0, 64, 2, device="cuda", dtype=torch.float32) / 64)
    f = pos[:, None].float() * inv[None]
    want = reference.rope(q, k, f.cos(), f.sin())
    got = paged.rope(q.clone(), k.clone(), f.cos(), f.sin())
    torch.testing.assert_close(got[0], want[0], atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(got[1], want[1], atol=1e-2, rtol=1e-2)

    a = torch.randn(37, 4864, device="cuda", dtype=torch.bfloat16, generator=g)
    b = torch.randn(37, 4864, device="cuda", dtype=torch.bfloat16, generator=g)
    torch.testing.assert_close(paged.silu_mul(a, b), reference.silu_mul(a, b), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_layer_ops_match_reference(dtype):
    """The code predictor's fused ops: silu_mul over a projection's halves, add_rms_norm, qk_norm_rope_kv."""
    g = torch.Generator(device="cuda").manual_seed(3)
    tol = dict(atol=1e-5, rtol=1e-5) if dtype == torch.float32 else dict(atol=2e-2, rtol=2e-2)
    gate, up = torch.randn(6, 2 * 96, device="cuda", dtype=dtype, generator=g).chunk(2, dim=-1)
    torch.testing.assert_close(paged.silu_mul(gate, up), reference.silu_mul(gate, up), **tol)
    x = torch.randn(6, 96, device="cuda", dtype=dtype, generator=g)
    delta = torch.randn(6, 96, device="cuda", dtype=dtype, generator=g)
    w = torch.randn(96, device="cuda", dtype=dtype, generator=g)
    got = paged.add_rms_norm(x.clone(), delta, w, 1e-6)
    want = reference.add_rms_norm(x.clone(), delta, w, 1e-6)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, **tol)
    B, T, H, kvh, D, P, lo = 3, 2, 8, 2, 64, 17, 5
    qkv = torch.randn(B * T, (H + 2 * kvh) * D, device="cuda", dtype=dtype, generator=g)
    qn, kn = (
        torch.rand(D, device="cuda", dtype=dtype, generator=g),
        torch.rand(D, device="cuda", dtype=dtype, generator=g),
    )
    angles = torch.arange(P, device="cuda", dtype=torch.float32)[:, None] * torch.rand(
        D // 2, device="cuda", generator=g
    )
    cos, sin = angles.cos(), angles.sin()
    caches = [torch.zeros(B, P, kvh, D, device="cuda", dtype=dtype) for _ in range(4)]
    q = paged.qk_norm_rope_kv(qkv, qn, kn, cos, sin, 1e-6, H, caches[0], caches[1], lo, T)
    want = reference.qk_norm_rope_kv(qkv, qn, kn, cos, sin, 1e-6, H, caches[2], caches[3], lo, T)
    torch.testing.assert_close(q, want, **tol)
    torch.testing.assert_close(caches[0], caches[2], **tol)
    torch.testing.assert_close(caches[1], caches[3], **tol)


def test_gated_delta_rule_fla_matches_reference():
    pytest.importorskip("fla")
    from trio_engine.kernels import gdn

    g = torch.Generator(device="cuda").manual_seed(4)
    H, Dk, Dv, T = 4, 32, 32, 70
    q = torch.randn(T, H, Dk, device="cuda", generator=g)
    k = torch.randn(T, H, Dk, device="cuda", generator=g)
    v = torch.randn(T, H, Dv, device="cuda", generator=g)
    gate = -torch.rand(T, H, device="cuda", generator=g)
    beta = torch.rand(T, H, device="cuda", generator=g)
    state = torch.randn(H, Dk, Dv, device="cuda", generator=g) * 0.1
    q, k, v = (x.bfloat16() for x in (q, k, v))  # the same rounded inputs for both
    out_ref, s_ref = gdn.gdn_chunk(q, k, v, gate, beta, state)
    out_fla, s_fla = gdn.gdn_chunk_fla(q, k, v, gate, beta, state)
    torch.testing.assert_close(out_fla.float(), out_ref, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(s_fla.float(), s_ref, atol=5e-2, rtol=5e-2)
    B = 3
    q1, k1, v1 = (torch.randn(B, H, d, device="cuda", generator=g) for d in (Dk, Dk, Dv))
    g1, b1 = -torch.rand(B, H, device="cuda", generator=g), torch.rand(B, H, device="cuda", generator=g)
    s0 = torch.randn(B, H, Dk, Dv, device="cuda", generator=g) * 0.1
    q1, k1, v1 = (x.bfloat16() for x in (q1, k1, v1))
    o_ref, s_ref = gdn.gdn_recurrent(q1, k1, v1, g1, b1, s0)
    o_fla, s_fla = gdn.gdn_recurrent_fla(q1, k1, v1, g1, b1, s0.clone())
    torch.testing.assert_close(o_fla.float(), o_ref, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(s_fla.float(), s_ref, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize(
    "tokens, experts, top_k", [(1, 128, 8), (7, 128, 8), (64, 128, 8), (300, 128, 6), (3000, 16, 4)]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_moe_matches_reference(tokens, experts, top_k, dtype):
    from trio_engine.kernels import moe

    g = torch.Generator(device="cuda").manual_seed(tokens)
    H, I = 256, 96
    x = torch.randn(tokens, H, device="cuda", dtype=dtype, generator=g)
    router = torch.randn(experts, H, device="cuda", dtype=dtype, generator=g) / 8
    gate_up = torch.randn(experts, 2 * I, H, device="cuda", dtype=dtype, generator=g) / 16
    down = torch.randn(experts, H, I, device="cuda", dtype=dtype, generator=g) / 10
    expected = reference.moe(x, router, gate_up, down, top_k, True)
    got = moe.moe(x, router, gate_up, down, top_k, True)
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-3
    torch.testing.assert_close(got.float(), expected.float(), atol=tol, rtol=tol)


def test_a_kernel_is_selected_ahead_of_its_reference():
    assert select("attention", torch.device("cuda")) is paged.attention, "a reference registered ahead of a kernel"


@torch.inference_mode()  # as the engine captures
def test_moe_captures_into_a_graph():
    """Static shapes, no host sync: a decode step's experts replay from a CUDA graph."""
    from trio_engine.kernels import moe

    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16, generator=g)
    router = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16, generator=g)
    gate_up = torch.randn(32, 64, 128, device="cuda", dtype=torch.bfloat16, generator=g) / 16
    down = torch.randn(32, 128, 32, device="cuda", dtype=torch.bfloat16, generator=g) / 8
    moe.moe(x, router, gate_up, down, 4, True)  # compile outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = moe.moe(x, router, gate_up, down, 4, True)
    x.copy_(torch.randn(8, 128, device="cuda", dtype=torch.bfloat16, generator=g))
    graph.replay()
    torch.testing.assert_close(
        out.float(), reference.moe(x, router, gate_up, down, 4, True).float(), atol=2e-2, rtol=2e-2
    )


@pytest.mark.skipif(torch.cuda.get_device_capability() != (9, 0), reason="FlashAttention-3 is Hopper's")
@pytest.mark.parametrize("rows", [1, 517, 4096])
def test_full_attention_on_hopper_matches_reference(rows):
    from trio_engine.kernels import flash

    assert flash.fa3() is not None, "the build for this torch and CUDA should be on the hub"
    assert select("full_attention", torch.device("cuda")) is flash.full_attention
    g = torch.Generator(device="cuda").manual_seed(rows)
    q, k, v = (torch.randn(rows, 14, 128, device="cuda", dtype=torch.bfloat16, generator=g) for _ in range(3))
    torch.testing.assert_close(flash.full_attention(q, k, v), reference.full_attention(q, k, v), atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(torch.cuda.get_device_capability() != (9, 0), reason="FlashAttention-3 is Hopper's")
def test_full_attention_of_a_batch_on_hopper_matches_reference():
    """Two blocks of a video's 4680 queries, each over its own prompt's 512 keys: Self-Forcing's cross-attention."""
    from trio_engine.kernels import flash

    g = torch.Generator(device="cuda").manual_seed(2)
    q = torch.randn(2, 4680, 12, 128, device="cuda", dtype=torch.bfloat16, generator=g)
    k, v = (torch.randn(2, 512, 12, 128, device="cuda", dtype=torch.bfloat16, generator=g) for _ in range(2))
    torch.testing.assert_close(flash.full_attention(q, k, v), reference.full_attention(q, k, v), atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(torch.cuda.get_device_capability() != (9, 0), reason="FlashAttention-3 is Hopper's")
@pytest.mark.parametrize("starts", [(0,), (28080, 0), (18720, 32760 - 4680, 9360)])
def test_window_attention_on_hopper_matches_reference(starts):
    """A block of 4680 queries a row over a window of seven blocks' keys, as Self-Forcing lays them: a row's keys
    a layer of a run that holds every layer's, those before its start none of its."""
    from trio_engine.kernels import flash

    assert select("window_attention", torch.device("cuda")) is flash.window_attention
    g = torch.Generator(device="cuda").manual_seed(len(starts))
    S, H, D = 32760, 12, 128
    runs = torch.randn(len(starts), 3, 2, S, H, D, device="cuda", dtype=torch.bfloat16, generator=g)
    k, v = runs[:, 1, 0], runs[:, 1, 1]
    start = torch.tensor(starts, device="cuda", dtype=torch.int32)
    q = torch.randn(len(starts), 4680, H, D, device="cuda", dtype=torch.bfloat16, generator=g)
    torch.testing.assert_close(
        flash.window_attention(q, k, v, start), reference.window_attention(q, k, v, start), atol=2e-2, rtol=2e-2
    )


def test_gather_pages_lays_a_rows_pages_one_after_another():
    """Pages of three runs (a layer's keys and values, say) at the arena's stride, longer than a page, gathered
    for two rows of a window of four, a page more than once: the fast kernel moves the reference's bytes."""
    from trio_engine.kernels import paged

    assert select("gather_pages", torch.device("cuda")) is paged.gather_pages
    g = torch.Generator(device="cuda").manual_seed(0)
    arena = torch.randn(9, 3 * 5000 + 64, device="cuda", dtype=torch.bfloat16, generator=g)
    src = arena[:, : 3 * 5000].view(9, 3, 5000)
    pages = torch.tensor([[4, 4, 0, 7], [8, 2, 2, 1]], device="cuda", dtype=torch.int32)
    out = [torch.zeros(2, 3, 4, 5000, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    paged.gather_pages(src, pages, out[0])
    reference.gather_pages(src, pages, out[1])
    assert torch.equal(out[0], out[1])
    assert torch.equal(out[0][1, 2, 3], src[1, 2])


def dit_case(n=301, hidden=640, seed=0):
    """Residual rows and a block's modulations, as an H3 forward has them: rows in runs, each run its own row of the
    table, as [text | audio | video] lay them out or a session's conditions interleave them."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(n, hidden, device="cuda", generator=g).bfloat16()
    w = (1 + 0.1 * torch.randn(hidden, device="cuda", generator=g)).bfloat16()
    mod = (0.5 * torch.randn(5, 6, hidden, device="cuda", generator=g)).bfloat16()
    which = torch.tensor(
        [0] * 7 + [1] * 33 + [2] * 200 + [3] * 3 + [4] * 4 + [0] * 54, device="cuda", dtype=torch.int32
    )
    return x, w, mod, which


def test_dit_passes_fused_make_what_the_unfused_ones_do():
    from trio_engine.kernels import dit

    x, w, mod, which = dit_case()
    runs, counts = torch.unique_consecutive(which, return_counts=True)
    bounds = [0, *torch.cumsum(counts, 0).tolist()]
    want = paged.rms_norm(x, w, 1e-5)  # the norm the model ran before, then a pass an operation, run by run
    for m, lo, hi in zip(runs.tolist(), bounds, bounds[1:]):
        want[lo:hi].mul_(1.0 + mod[m, 1]).add_(mod[m, 0])
    got = dit.modulated_norm(x, w, 1e-5, mod[:, 0], mod[:, 1], which)
    # An ulp apart, where the norm's sum adds in another order and lands the other side of a rounding.
    torch.testing.assert_close(got, want, atol=2**-6, rtol=2**-7)
    assert (got != want).float().mean() < 0.02
    torch.testing.assert_close(
        got, reference.modulated_norm(x, w, 1e-5, mod[:, 0], mod[:, 1], which.long()), atol=2**-6, rtol=2**-7
    )

    g = torch.Generator(device="cuda").manual_seed(1)
    h = torch.randn(x.shape, device="cuda", generator=g).bfloat16()
    for alpha in (1.0, 0.5):  # 0.5: h a GEMM's output short of its weight's scale
        want = x.clone()
        reference.gated_add(want, h, mod[:, 2], which.long(), alpha)
        dit.gated_add(x, h, mod[:, 2], which, alpha)
        assert torch.equal(x, want)


def test_wan_passes_fused_make_what_the_unfused_ones_do():
    """Wan's AdaLN over a LayerNorm of no weight, and its q and k normed over the whole width and turned in
    float64, written into pages: an ulp from the passes, where a sum adds in another order."""
    from trio_engine.kernels import dit

    x, _, mod, which = dit_case()
    got = dit.modulated_layer_norm(x, 1e-6, mod[:, 0], mod[:, 1], which)
    want = reference.modulated_layer_norm(x, 1e-6, mod[:, 0], mod[:, 1], which)
    torch.testing.assert_close(got, want, atol=2**-6, rtol=2**-7)
    assert (got != want).float().mean() < 0.02

    g = torch.Generator(device="cuda").manual_seed(2)
    runs, tokens, heads, d = 3, 40, 4, 64
    rows = (2 * torch.randn(runs * tokens, 3 * heads * d, device="cuda", generator=g)).bfloat16()
    weight = (1 + 0.2 * torch.randn(heads * d, device="cuda", generator=g)).bfloat16()
    angles = torch.rand(runs * tokens, d // 2, device="cuda", generator=g, dtype=torch.float64) * 100
    rot = torch.polar(torch.ones_like(angles), angles)
    page = torch.tensor([4, 0, 2], device="cuda", dtype=torch.int32)
    for turned in (rot, None):
        # Pages strided as the arena's KV pages are: a page holds every layer, the rows written one layer's.
        pages = [torch.zeros(5, 2, tokens, heads * d, device="cuda", dtype=torch.bfloat16)[:, 1] for _ in range(2)]
        x = rows[:, heads * d : 2 * heads * d]  # a column slice, as of a fused projection
        dit.normed_rows(x, weight, 1e-6, turned, pages[0], page)
        reference.normed_rows(x, weight, 1e-6, turned, pages[1], page)
        torch.testing.assert_close(pages[0], pages[1], atol=2**-6, rtol=2**-7)
        assert (pages[0] != pages[1]).float().mean() < 0.02
        assert not pages[0][[1, 3]].any()  # pages no run names are not written


@pytest.mark.parametrize("channels", [16, 96, 384])
def test_wans_vae_norm_fused_makes_what_its_passes_do(channels):
    """Wan's VAE norm over channels-last frames and its SiLU, written behind a convolution's kept frames: an ulp
    from the passes, where a sum adds in another order; the kept frames untouched."""
    from trio_engine.kernels import vae

    g = torch.Generator(device="cuda").manual_seed(3)
    b, t, h, w = 2, 1 + channels % 3, 6, 10  # a frame alone too, whose stride is anything
    x = (3 * torch.randn(b, channels, t, h, w, device="cuda", generator=g)).bfloat16()
    x = x.contiguous(memory_format=torch.channels_last_3d)
    gamma = (1 + 0.2 * torch.randn(channels, device="cuda", generator=g)).bfloat16()
    for silu in (True, False):
        outs = [
            torch.zeros(b, channels, 2 + t, h, w, device="cuda", dtype=torch.bfloat16).contiguous(
                memory_format=torch.channels_last_3d
            )
            for _ in range(2)
        ]
        vae.normed_channels(x, gamma, channels**0.5, silu, outs[0][:, :, 2:])
        reference.normed_channels(x, gamma, channels**0.5, silu, outs[1][:, :, 2:])
        torch.testing.assert_close(outs[0], outs[1], atol=2**-6, rtol=2**-7)
        assert (outs[0] != outs[1]).float().mean() < 0.02
        assert not outs[0][:, :, :2].any()


@pytest.mark.parametrize("size,rope", [(1, False), (1, True), (2, True), (4, True), (7, True)])
def test_qkv_heads_lays_out_the_shares_normed_and_rotated(size, rope):
    from trio_engine.kernels import dit

    g = torch.Generator(device="cuda").manual_seed(size)
    n, heads, d, r = 77, 28, 128, 48  # H3's heads are 128 wide, the first 96 channels rotated
    qkv = torch.randn(n, 3 * heads * d, device="cuda", generator=g).bfloat16()
    q_norm, k_norm = ((1 + 0.1 * torch.randn(d, device="cuda", generator=g)).bfloat16() for _ in range(2))
    angles = torch.rand(n, r, device="cuda", generator=g) * 6.28
    cs = (angles.cos().bfloat16(), angles.sin().bfloat16()) if rope else None
    got = dit.qkv_heads(qkv, q_norm, k_norm, 1e-6, cs, size)
    want = reference.qkv_heads(qkv, q_norm, k_norm, 1e-6, cs, size)
    for a, b in zip(got, want):
        assert a.shape == (size, n, heads // size, d) and a.is_contiguous()
        # The head's norm sums in another order: an ulp apart, at most, where a rotation nearly cancels.
        torch.testing.assert_close(a, b, atol=2**-7, rtol=2**-7)
    assert torch.equal(got[2], want[2])  # v is moved, not touched


@pytest.mark.skipif(torch.cuda.get_device_capability() < (8, 9), reason="float8 e4m3 needs Ada, Hopper or later")
@pytest.mark.parametrize("k", [5376, 7168, 14336])
def test_fp8_rows_quantize_as_the_reference_does(k):
    """The one-pass Triton row quantizer gives the reference's scales exactly, and its float8 codes but for a few
    in a thousand a step apart (the hardware's conversion and torch's: 0.26-0.32% on an L4); the GEMM over them
    is near the reference's, the codes a step apart all that is between the two."""
    from trio_engine.kernels import dit

    g = torch.Generator(device="cuda").manual_seed(k)
    x = torch.randn(1000, k, device="cuda", dtype=torch.bfloat16, generator=g) * 3
    q, scale = dit.quantize_rows(x)
    q_ref, scale_ref = reference.quantize_rows(x)
    assert torch.equal(scale, scale_ref)
    apart = (q.view(torch.uint8).int() - q_ref.view(torch.uint8).int()).abs()
    assert apart.max().item() <= 1 and (apart > 0).float().mean().item() < 1e-2
    w = torch.randn(512, k, device="cuda", dtype=torch.bfloat16, generator=g)
    wq, ws = reference.quantize_rows(w)
    got = dit.fp8_linear(x, wq, ws).float()
    want = reference.fp8_linear(x, wq, ws).float()
    assert ((got - want).norm() / want.norm()).item() < 0.03


@pytest.mark.parametrize("gated", [False, True])
def test_tile_attention_matches_the_reference(gated):
    """VSA's Triton kernels against the references at a sequence like H3's in miniature: text and audio runs (one
    tile of 64 and partial ones), a video grid partial along every axis, 128-wide heads in bfloat16, the q, k
    and v heads first as `qkv_heads` lays them out, the gate a strided view of a wider projection."""
    from trio_engine.kernels import sparse
    from trio_engine.models import vsa

    g = torch.Generator(device="cuda").manual_seed(0)
    heads, d = 3, 128
    t = vsa.Tiles.of([(0, 77), (77, 140)], (217, (9, 6, 11)), 0.75).to("cuda")
    S = t.order.numel()
    qkv = torch.randn(3, heads, S, 1, d, device="cuda", dtype=torch.bfloat16, generator=g)
    q, k, v = (x[:, :, 0] for x in qkv.unbind(0))
    wide = torch.randn(S, 2 * heads * d, device="cuda", dtype=torch.bfloat16, generator=g)
    gate = wide[:, heads * d :].view(S, heads, d) if gated else None
    means = reference.tile_means((q, k, v), t.starts)
    for got, want in zip(sparse.tile_means((q, k, v), t.starts), means):  # one launch: views of one buffer
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    (alone,) = sparse.tile_means((k,), t.starts)
    torch.testing.assert_close(alone, means[1], rtol=1e-5, atol=1e-5)
    scores = means[0] @ means[1].transpose(1, 2) / d**0.5
    top = (scores[:, t.prefix :, t.prefix :].topk(t.keep, dim=-1).indices + t.prefix).int()
    compressed = torch.randn(heads, t.n, d, device="cuda", dtype=torch.bfloat16, generator=g) if gated else None
    want = reference.tile_attention(q, k, v, t.starts, top, gate, compressed)
    for tma, rows in ((True, None), (True, t.rows), (False, t.rows)):  # TMA from Hopper on; FA4's dense rows
        sparse._tma, was = (lambda _, tma=tma: tma), sparse._tma
        try:
            if tma and torch.cuda.get_device_capability()[0] < 9:
                continue
            got = sparse.tile_attention(q, k, v, t.starts, top, gate, compressed, rows)
        finally:
            sparse._tma = was
        torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-2)
        assert (got.float() - want.float()).abs().mean().item() < 2e-3


@pytest.mark.skipif(torch.cuda.get_device_capability()[0] != 10, reason="MXFP8 GEMMs: data-center Blackwell")
def test_mx_quantizes_as_the_reference_does_and_its_gemm_is_near_the_product():
    """The one-pass MX quantizer gives the reference's scales exactly, laid out as cuBLAS reads them, and its
    codes but for a few in a thousand; torch._scaled_mm over them is near the exact product, as close as a
    scale a row."""
    from trio_engine.kernels import dit, reference

    x = torch.randn(1000, 5376, device="cuda", dtype=torch.bfloat16) * 3
    x[:, :64] *= 40  # an outlier block per row, which a scale a row would spread over the whole row
    q, scale = dit.quantize_mx(x)
    q_ref, scale_ref = reference.quantize_mx(x)
    assert torch.equal(scale.view(torch.uint8), reference.mx_blocked(scale_ref).view(torch.uint8))
    apart = (q.view(torch.uint8).int() - q_ref.view(torch.uint8).int()).abs()
    assert (apart > 0).float().mean().item() < 1e-2
    w = torch.randn(512, 5376, device="cuda", dtype=torch.bfloat16)
    exact = x.float() @ w.float().T
    for wq, ws in (dit.quantize_mx(w), reference.quantize_rows(w)):
        got = dit.fp8_linear(x, wq, ws).float()
        assert ((got - exact).norm() / exact.norm()).item() < 0.06
    torch.testing.assert_close(
        dit.fp8_linear(x, *dit.quantize_mx(w)).float(),
        reference.fp8_linear(x, *reference.quantize_mx(w)).float(),
        rtol=0.02,
        atol=0.5,
    )


@pytest.mark.skipif(torch.cuda.get_device_capability()[0] != 10, reason="MXFP8 GEMMs: data-center Blackwell")
def test_the_passes_before_the_gemms_write_mxfp8_as_quantizing_their_output_does():
    """The modulated norm and SwiGLU writing MXFP8 themselves give exactly the codes and scales that quantizing
    what they write unfused does: the same roundings, in registers."""
    from trio_engine.kernels import dit, paged

    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(300, 5376, device="cuda", dtype=torch.bfloat16, generator=g) * 2
    w = torch.rand(5376, device="cuda", dtype=torch.bfloat16, generator=g) + 0.5
    shift, scale = (torch.randn(3, 5376, device="cuda", dtype=torch.bfloat16, generator=g) for _ in range(2))
    which = torch.randint(0, 3, (300,), device="cuda", dtype=torch.int32, generator=g)
    got, want = (
        dit.modulated_norm_mx(x, w, 1e-5, shift, scale, which),
        dit.quantize_mx(dit.modulated_norm(x, w, 1e-5, shift, scale, which)),
    )
    for a, b in zip(got, want):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    ff1 = torch.randn(300, 2 * 14336, device="cuda", dtype=torch.bfloat16, generator=g)
    value, gate = ff1.chunk(2, dim=-1)
    got, want = dit.silu_mul_mx(gate, value), dit.quantize_mx(paged.silu_mul(gate, value))
    for a, b in zip(got, want):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.skipif(torch.cuda.get_device_capability()[0] != 10, reason="NVFP4 GEMMs: data-center Blackwell")
def test_nvfp4_quantizes_as_the_reference_does_and_its_passes_write_it_alike():
    """The one-pass NVFP4 quantizer gives the reference's scales and codes, the scales blocked as cuBLAS reads
    them; the modulated norm writing NVFP4 gives what quantizing its output does, SwiGLU nearly; cuBLAS's GEMM
    over them is near the exact product."""
    from trio_engine.kernels import dit, reference

    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(300, 5376, device="cuda", dtype=torch.bfloat16, generator=g) * 2
    q, scale = dit.quantize_fp4(x)
    q_ref, scale_ref = reference.quantize_fp4(x)
    assert torch.equal(scale.view(torch.uint8), reference.mx_blocked(scale_ref.view(torch.uint8)).view(torch.uint8))
    assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
    w = torch.rand(5376, device="cuda", dtype=torch.bfloat16, generator=g) + 0.5
    shift, sc = (torch.randn(3, 5376, device="cuda", dtype=torch.bfloat16, generator=g) for _ in range(2))
    which = torch.randint(0, 3, (300,), device="cuda", dtype=torch.int32, generator=g)
    for a, b in zip(
        dit.modulated_norm_fp4(x, w, 1e-5, shift, sc, which),
        dit.quantize_fp4(dit.modulated_norm(x, w, 1e-5, shift, sc, which)),
    ):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    ff1 = torch.randn(300, 2 * 14336, device="cuda", dtype=torch.bfloat16, generator=g)
    value, gate = ff1.chunk(2, dim=-1)
    got = dit.silu_mul_fp4(gate, value, 0.5)
    want = dit.quantize_fp4((torch.nn.functional.silu(gate.float() * 0.5) * (value.float() * 0.5)).to(gate.dtype))
    assert (got[0].view(torch.uint8) != want[0].view(torch.uint8)).float().mean().item() < 1e-3
    wt = torch.randn(512, 5376, device="cuda", dtype=torch.bfloat16, generator=g) * 0.02
    wq, ws, wg = dit.fp4_weights(wt)
    exact = x.float() @ wt.float().T
    out = dit.fp4_gemm(q, scale, wq, ws, torch.bfloat16).float() * wg
    assert ((out - exact).norm() / exact.norm()).item() < 0.2


def test_vsa_s_top_k_is_torch_s():
    """The binary-search top-k picks the same tiles as torch's (ties are measure zero), rows left over a
    program's included."""
    from trio_engine.kernels import sparse
    from trio_engine.models import vsa

    g = torch.Generator(device="cuda").manual_seed(0)
    t = vsa.Tiles.of([(0, 77), (77, 140)], (217, (9, 6, 11)), 0.75).to("cuda")
    scores = torch.randn(3, t.n, t.n, device="cuda", generator=g)
    got = sparse.tile_topk(scores, t.prefix, t.keep)
    want = reference.tile_topk(scores, t.prefix, t.keep)
    assert torch.equal(got.sort(-1).values, want.sort(-1).values)


def test_a_float32_residual_update_is_addcmul_s():
    """The video VAE's residual h + y * scale in one pass is the reference's, torch's addcmul, a bfloat16 y
    promoted."""
    from trio_engine.kernels import dit

    g = torch.Generator(device="cuda").manual_seed(0)
    h = torch.randn(7, 1285, 2048, device="cuda", generator=g)
    y = torch.randn(7, 1285, 2048, device="cuda", dtype=torch.bfloat16, generator=g)
    scale = torch.randn(2048, device="cuda", generator=g)
    torch.testing.assert_close(dit.scaled_add(h, y, scale), reference.scaled_add(h, y, scale), rtol=1e-6, atol=1e-6)


def test_native_vsa_s_slots_are_the_references_and_its_fine_pass_too():
    """The native fine pass's slot passes: a block's projection into the slots as `qkv_heads` lays it out (the
    same pass's rows, exactly; the rest zero), the tiles' means from them, and the output back as the rows are
    plus the gate times the compressed attention (torch's addcmul).  With the extension built, on a B200, the
    kernel over the slots against the reference: dense tiles over every tile, video tiles over the dense ones and
    their picks, an odd count of tiles (a CTA takes a pair) and partial ones."""
    from trio_engine.kernels import dit, native
    from trio_engine.models import vsa

    g = torch.Generator(device="cuda").manual_seed(0)
    heads, d = 3, 128
    t = vsa.Tiles.of([(0, 77), (77, 140)], (217, (9, 6, 11)), 0.75).to("cuda")
    S = t.order.numel()
    y = torch.randn(S, 4 * heads * d, device="cuda", dtype=torch.bfloat16, generator=g)
    q_norm, k_norm = (torch.rand(d, device="cuda", generator=g).add(0.5).to(torch.bfloat16) for _ in range(2))
    angle = torch.rand(S, 32, device="cuda", generator=g) * 6
    rope = (angle.cos(), angle.sin())
    pad = native.Padded(t, heads, d, torch.bfloat16, "cuda")
    assert pad.slots % 2 == 0 and pad.slots == t.n + 1
    native.qkv(y[:, : 3 * heads * d], q_norm, k_norm, 1e-6, rope, pad)
    q, k, v = (x[:, :, 0] for x in dit.qkv_heads(y[:, : 3 * heads * d], q_norm, k_norm, 1e-6, rope, heads))
    slot = pad.slot.long()
    for got, want in zip(pad.qkv[:, 0], (q, k, v)):
        assert torch.equal(got[:, slot], want)
        rest = torch.ones(got.shape[1], dtype=torch.bool, device="cuda")
        rest[slot] = False
        assert not got[:, rest].any()
    for got, want in zip(native.means(pad), reference.tile_means((q, k, v), t.starts)):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)

    gate = y[:, 3 * heads * d :].view(S, heads, d)
    compressed = torch.randn(heads, t.n, d, device="cuda", dtype=torch.bfloat16, generator=g)
    o = torch.randn(1, heads, pad.slots * native.SLOT, d, device="cuda", dtype=torch.bfloat16, generator=g)
    want = torch.addcmul(
        o[0][:, slot].transpose(0, 1).float(), compressed.transpose(0, 1)[pad.tile.long()].float(), gate.float()
    ).to(torch.bfloat16)
    torch.testing.assert_close(native.unslot(o, pad, gate, compressed), want, rtol=0, atol=0)

    if not native.available(torch.device("cuda")):
        pytest.skip("the native kernel: sm_100a, built (scripts/modal_h3.py::build_native_vsa)")
    mq, mk, _ = native.means(pad)
    scores = mq @ mk.transpose(1, 2) / d**0.5
    top = (scores[:, t.prefix :, t.prefix :].topk(t.keep, dim=-1).indices + t.prefix).int()
    got = native.unslot(native.fine(pad, top), pad, gate, compressed)
    want = reference.tile_attention(q, k, v, t.starts, top, gate, compressed)
    torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-2)
    assert (got.float() - want.float()).abs().mean().item() < 2e-3
