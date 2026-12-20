"""Offline Qwen3-Omni screen reuse on a tiny random CPU model.

From a development checkout with the engine built:
    PYTHONPATH=python:tests python bench/qwen3_screen.py
"""

import json
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from support.qwen3_omni import chat, multimodal
from trio_engine import pipeline
from trio_engine.engine import Engine, chunk_for
from trio_engine.models.qwen3_omni import Encoder, ThinkerOnly
from trio_engine.recipe import START


def run(path, reuse):
    enc = Encoder(path, dtype=torch.float32, reuse_screen=reuse)
    lm = ThinkerOnly(path, dtype=torch.float32, max_num_batched_tokens=512, max_batch_size=4)
    engine = Engine(START, "cpu", memory=256 << 20, chunk_bytes=chunk_for([enc, lm]))
    engine.add(enc)
    engine.add(lm)
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, size=(672, 1024, 3), dtype=np.uint8)
    visual = []
    enc.eyes.register_forward_hook(lambda *_: visual.append(1))

    def ask(length):
        speech = rng.standard_normal(24000, dtype=np.float32)
        events = []
        start = perf_counter()
        image, audio = enc.image(rgb), enc.clip(speech)
        tokens = chat(
            ("system", [5] * 2400),
            ("user", [17, 253, *([-1] * image.tokens), 248, 254, *([-1] * audio.tokens), 249, 9]),
        )
        engine.open(
            pipeline.llm("thinker", "encoder"),
            {"thinker": ("tokens", tokens)},
            {"thinker": {"max_new": length, "temperature": 0.0}},
            conds={"thinker": ("tokens", [21, 32])},
            inputs={"media": [(("bytes", e.payload), e.tokens) for e in (image, audio)]},
            on_event=events.append,
        )
        while engine.step():
            pass
        ms = (perf_counter() - start) * 1000
        assert events[-1][0] == "finished", events[-1]
        return ms, [e[5][1][0] for e in events if e[0] == "output"]

    results = []
    for _ in range(3):
        ask(1)
    for changed in (False, True):
        for length in (1, 8):
            times = []
            visual.clear()
            for _ in range(20):
                if changed:
                    rgb[27, 66, 1] ^= 1
                ms, tokens = ask(length)
                times.append(ms)
                results.append(tokens)
            print(f"{reuse=} {changed=} {length=} vision_calls={len(visual)} median_ms={median(times):.2f}")
    engine.shutdown()
    return results


def main():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        multimodal(path, head_dim=16)
        # Keep the tiny weights but admit a desktop-sized prompt.
        config = path / "config.json"
        cfg = json.loads(config.read_text())
        cfg["thinker_config"]["text_config"]["max_position_embeddings"] = 8192
        config.write_text(json.dumps(cfg))
        processor = path / "preprocessor_config.json"
        cfg = json.loads(processor.read_text())
        cfg.update(max_pixels=12845056, chunk_length=30)
        processor.write_text(json.dumps(cfg))
        original = run(path, False)
        reused = run(path, True)
        assert original == reused, "token mismatch"


if __name__ == "__main__":
    main()
