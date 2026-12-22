"""Dots patch attention against a dense reference, including ragged cache writes."""

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel")
def test_patch_attention():
    pytest.importorskip("triton")
    from trio_engine.amphion_dit import patch

    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(44)

    def rand(*shape):
        return torch.randn(shape, device=device, dtype=torch.bfloat16, generator=gen)

    ck, cv = rand(2, 7, 2, 16, 336, 64)
    before_k, before_v = ck.clone(), cv.clone()
    cases = [(4, False, 0), (2, True, 0), (5, True, 5), (0, True, 65), (3, True, 315)]
    rows, prev, pos = [torch.tensor(xs, device=device) for xs in zip(*cases, strict=True)]
    q, k, v = rand(10, 10, 3, 16, 64).permute(2, 0, 3, 1, 4)
    y = patch(q.contiguous(), k, v, ck, cv, rows, prev, pos)
    for i, (row, has_prev, p) in enumerate(cases):
        pair = slice(i * 2, i * 2 + 2)
        if has_prev:
            before_k[row, :, :, 16 + p : 21 + p] = k[pair, :, :5]
            before_v[row, :, :, 16 + p : 21 + p] = v[pair, :, :5]
        for slot in range(10):
            start, end = (0, slot + 1) if slot < 5 else (0 if has_prev else 5, 10)

            keys, values = [
                torch.cat([cache[row, :, :, 16 : 16 + p], current[pair, :, start:end]], dim=2).float()
                for cache, current in ((ck, k), (cv, v))
            ]
            score = (keys * q[pair, :, slot : slot + 1].float()).sum(-1) / 8
            expected = (values * score.softmax(-1)[..., None]).sum(2)
            torch.testing.assert_close(y[pair, :, slot].float(), expected, atol=0.02, rtol=0.01)
    torch.testing.assert_close(ck, before_k, rtol=0, atol=0)
    torch.testing.assert_close(cv, before_v, rtol=0, atol=0)
