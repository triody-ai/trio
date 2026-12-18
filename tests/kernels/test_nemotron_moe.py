"""Compare sparse and grouped FP8 with the same tensor-wise quantization boundaries."""

import pytest
import torch


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((9, 0), (12, 0)), reason="SM90 or SM120"
)
@pytest.mark.parametrize("rows", [1, 3, 8, 16, 17, 65, 257])
def test_routed(rows):
    from trio_engine.kernels.nemotron_moe import routed

    rng = torch.Generator("cuda").manual_seed(117)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=rng)

    def bank(n, k):
        activation = torch.linspace(0.015, 0.025, 8, device="cuda")
        return (rand(8, n, k) * 16).to(torch.float8_e4m3fn), activation, activation * 0.004

    up, down = bank(192, 256), bank(256, 192)
    x = rand(rows, 256)
    mix = rand(rows, 3).softmax(-1)
    indices = torch.tensor([[7, 2, 4], [4, 5, 7], [0, 4, 2]], device="cuda").repeat((rows + 2) // 3, 1)[:rows]
    actual = routed(x, indices, mix, up, down)

    def project(inputs, weights, i):
        w, a, f = weights
        q = (inputs / a[i]).clamp(-448, 448).to(w.dtype)
        return (q.float() @ w[i].float().T) * f[i]

    expected = torch.zeros_like(x)
    for i in range(8):
        token, route = torch.where(indices == i)
        hidden = project(x[token], up, i)
        expected[token] += project(hidden.relu().square(), down, i) * mix[token, route, None]
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
