"""Check the A100 recurrence against independent fp32 state updates."""

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel")
@pytest.mark.parametrize("b,t,packed", [(1, 1, False), (8, 1, False), (3, 4, True), (2, 6, True)])
def test_delta(b, t, packed):
    pytest.importorskip("triton")
    from trio_engine.amphion_delta import delta

    gen = torch.Generator(device="cuda").manual_seed(42)

    def rand(*shape):
        return torch.randn(shape, generator=gen, device="cuda")

    h = 32
    rows = torch.arange(b - 1, -1, -1, device="cuda") if packed else None
    active = torch.arange(b, device="cuda") % 3 != 1
    state = rand(b, h, 128, 128)
    ref = state.clone()
    q, k, v = [rand(b, t, h, 128).bfloat16() for _ in range(3)]
    g, beta = -rand(b, t, h).abs(), rand(b, t, h).bfloat16().sigmoid()
    out = delta(state, q, k, v, g, beta, active, rows)
    for i in range(b):
        if not active[i]:
            continue
        r = b - 1 - i if packed else i
        for j in range(t):
            a, z = [x[i, j].float() * (x[i, j].float().square().sum(-1, keepdim=True) + 1.0e-6).rsqrt() for x in (q, k)]
            s = ref[r] * g[i, j, :, None, None].exp()
            diff = (v[i, j].float() - (s * z[:, :, None]).sum(1)) * beta[i, j, :, None]
            ref[r] = s + z[:, :, None] * diff[:, None, :]
            y = (ref[r] * a[:, :, None]).sum(1) / 128**0.5
            torch.testing.assert_close(out[i, j].float(), y, rtol=0.005, atol=2e-5)
    torch.testing.assert_close(state, ref, atol=3e-6, rtol=1e-4)
