import statistics
import time
from types import SimpleNamespace

import torch
from amphionlive1.speech import SpeechBlocks

from trio_engine.amphion_batch import speech_batch

torch.set_num_threads(1)
for n in [2, 4, 8, 16, 32]:
    gen = torch.Generator().manual_seed(3)
    group = [
        (
            SimpleNamespace(
                speech=SpeechBlocks(),
                block_rms=[],
                block_prob=[],
                model=SimpleNamespace(user_lag=1),
                spoken_turns=SimpleNamespace(observe=lambda *a: None),
                reply=None,
            ),
            torch.randn(1280, generator=gen) * 0.03,
        )
        for i in range(n)
    ]
    base = [SpeechBlocks() for _ in group]
    ts = [[], []]
    for _ in range(100):
        t = time.perf_counter()
        p = [m.push(x)[0][0] for m, (_, x) in zip(base, group)]
        u = time.perf_counter()
        speech_batch(group)
        v = time.perf_counter()
        ts[0].append((u - t) * 1e3)
        ts[1].append((v - u) * 1e3)
        assert max(abs(row.block_prob[-1] - a) for (row, _), a in zip(group, p)) < 2e-5
    print(n, *[round(statistics.median(xs[10:]), 3) for xs in ts])
