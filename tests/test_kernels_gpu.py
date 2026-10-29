"""Fast kernels against the torch references.  Needs a CUDA device."""

import pytest
import torch

from omni.kernels import reference

pytestmark = pytest.mark.gpu
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

from omni.kernels import paged  # noqa: E402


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
    return q, k_cache, v_cache, torch.tensor(cu, device="cuda", dtype=torch.int32), torch.tensor(lens, device="cuda", dtype=torch.int32), tables


@pytest.mark.parametrize("rows", [
    [(1, 1)],
    [(1, 17), (1, 48), (1, 5)],
    [(37, 37)],
    [(20, 50), (1, 33), (7, 7), (64, 70)],
])
def test_attention_matches_reference(rows):
    q, kc, vc, cu, lens, tables = paged_case(0, rows)
    max_q = max(nq for nq, _ in rows)
    got = paged.attention(q, kc, vc, cu, lens, tables, 16, 0.125, max_q)
    want = reference.attention(q, kc, vc, cu, lens, tables, 16, 0.125, max_q)
    torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)


def test_attention_head_dim_128_and_fp16():
    q, kc, vc, cu, lens, tables = paged_case(1, [(3, 40), (1, 9)], kvh=4, G=2, D=128, dtype=torch.float16)
    got = paged.attention(q, kc, vc, cu, lens, tables, 16, 128**-0.5, 3)
    want = reference.attention(q, kc, vc, cu, lens, tables, 16, 128**-0.5, 3)
    torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)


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


def test_gated_delta_rule_fla_matches_reference():
    fla = pytest.importorskip("fla")
    from omni.kernels import gdn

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
    # One decode token through both recurrent forms.
    B = 3
    q1, k1, v1 = (torch.randn(B, H, d, device="cuda", generator=g) for d in (Dk, Dk, Dv))
    g1, b1 = -torch.rand(B, H, device="cuda", generator=g), torch.rand(B, H, device="cuda", generator=g)
    s0 = torch.randn(B, H, Dk, Dv, device="cuda", generator=g) * 0.1
    q1, k1, v1 = (x.bfloat16() for x in (q1, k1, v1))
    o_ref, s_ref = gdn.gdn_recurrent(q1, k1, v1, g1, b1, s0)
    o_fla, s_fla = gdn.gdn_recurrent_fla(q1, k1, v1, g1, b1, s0.clone())
    # The fused recurrent kernel keeps more of its arithmetic in bf16 than the reference does.
    torch.testing.assert_close(o_fla.float(), o_ref, atol=2e-1, rtol=1e-1)
    torch.testing.assert_close(s_fla.float(), s_ref, atol=2e-1, rtol=1e-1)
