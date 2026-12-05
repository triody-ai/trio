"""The sampler draws the same token on every device."""

import pytest
import torch

from cesium.batch import Sampling
from cesium.kernels.sample import sample


def sampling(device: str, rows: int) -> Sampling:
    t = lambda v, dtype=torch.float32: torch.full((rows,), v, dtype=dtype, device=device)  # noqa: E731
    return Sampling(
        rows=list(range(rows)),
        temperature=t(0.8),
        top_k=t(20, torch.long),
        top_p=t(0.9),
        penalty=t(1.0),
        penalties=[1.0] * rows,
        seen=[[] for _ in range(rows)],
        all_greedy=False,
        any_top_k=True,
        max_top_k=20,
        any_top_p=True,
        whose=tuple((7 + r, 3) for r in range(rows)),
    )


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS here")
def test_a_draw_on_mps_is_the_cpus():
    """MPS has no float64, which the draw is made in: it is made on the CPU there, and is the same draw."""
    torch.manual_seed(0)
    logits = torch.randn(6, 512)
    here = sample(logits.clone(), sampling("cpu", 6))
    there = sample(logits.to("mps"), sampling("mps", 6))
    assert there.device.type == "mps" and there.cpu().tolist() == here.tolist()
    assert len(set(here.tolist())) > 1  # it does sample
