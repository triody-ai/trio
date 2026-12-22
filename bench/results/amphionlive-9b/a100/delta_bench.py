"""Measure one 9B GDN layer, with CUDA graph replay and live state."""

import statistics

import torch
from amphionlive1.batched_thinker import _fused_delta_step

from trio_engine.amphion_delta import delta


def bench(fn, initial, inputs):
    state = initial.clone()
    for _ in range(3):
        fn(state, *inputs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = fn(state, *inputs)
    state.copy_(initial)
    graph.replay()
    sample = y.float().clone(), state.clone()
    timings = []
    for _ in range(7):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(100):
            graph.replay()
        end.record()
        end.synchronize()
        timings.append(start.elapsed_time(end) * 10)
    return statistics.median(timings), sample


def relative_error(actual, expected):
    return ((actual - expected).norm() / expected.norm()).item()


@torch.no_grad()
def main():
    torch.manual_seed(42)
    baseline = _fused_delta_step()
    print("batch baseline_us trio_us output_relative_l2 state_relative_l2")
    for b in (1, 4, 8, 16, 32):
        q, k, v = torch.randn(3, b, 1, 32, 128, device="cuda", dtype=torch.bfloat16)
        g = -torch.rand(b, 1, 32, device="cuda")
        beta = torch.rand_like(g, dtype=torch.bfloat16)
        initial = torch.randn(b, 32, 128, 128, device="cuda")
        inputs = (q, k, v, g, beta, torch.ones(b, dtype=torch.bool, device="cuda"))
        before, ref = bench(baseline, initial, inputs)
        after, fast = bench(delta, initial, inputs)
        errors = [relative_error(x, y) for x, y in zip(fast, ref, strict=True)]
        print(b, round(before, 2), round(after, 2), *[round(e, 6) for e in errors], flush=True)


if __name__ == "__main__":
    main()
