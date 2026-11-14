"""Serving benchmark on Modal: cesium and vLLM on the same GPU, same model, same load.

    modal run scripts/modal_bench.py --gpu L4 --model Qwen/Qwen2.5-0.5B-Instruct
    modal run scripts/modal_bench.py --engine vllm ...

Each run starts the server in the container, waits for /health, drives it
with cesium.bench.client at several numbers of sessions and returns the numbers.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal
from modal_gpu import hf_cache
from modal_gpu import image as cesium_image

ROOT = Path(__file__).resolve().parent.parent
RULER = ROOT / "python" / "cesium" / "bench"  # the ruler imports no engine: it goes into vLLM's image as it is

vllm_image = (
    modal.Image.from_registry("vllm/vllm-openai:v0.11.0", add_python="3.12").pip_install("httpx").entrypoint([])
)
# This file imports modal_gpu, in the container too: both images carry it.
cesium_image, vllm_image = (i.add_local_python_source("modal_gpu") for i in (cesium_image, vllm_image))

app = modal.App("cesium-bench")
CONCURRENCIES = (1, 8, 32, 64)


def _drive(cmd: list[str], model: str, env: dict | None = None) -> list[dict]:
    import os
    import subprocess
    import sys
    import time

    import httpx

    sys.path.insert(0, "/root")
    from bench import client

    proc = subprocess.Popen(cmd, env={**os.environ, **(env or {})})
    try:
        for _ in range(600):
            try:
                if httpx.get("http://127.0.0.1:8000/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if proc.poll() is not None:
                raise RuntimeError("server exited")
            time.sleep(1)
        else:
            raise RuntimeError("server never became healthy")
        client.main(["--model", model, "--sessions", "4", "--set", "max_tokens=32"])  # warm up
        return [client.main(["--model", model, "--sessions", str(c)]) for c in CONCURRENCIES]
    finally:
        proc.terminate()
        proc.wait()


@app.function(
    image=cesium_image.add_local_dir(RULER, "/root/bench", ignore=["**/__pycache__"]),
    gpu="L4",
    timeout=3600,
    volumes={"/root/.cache/huggingface": hf_cache},
)
def cesium_bench(model: str) -> list[dict]:
    out = _drive(["cesium", "serve", model, "--host", "127.0.0.1", "--port", "8000"], model)
    hf_cache.commit()
    return out


@app.function(
    image=vllm_image.add_local_dir(RULER, "/root/bench", ignore=["**/__pycache__"]),
    gpu="L4",
    timeout=3600,
    volumes={"/root/.cache/huggingface": hf_cache},
)
def vllm_bench(model: str) -> list[dict]:
    # The image's own interpreter has vLLM; `python3` here is the one Modal added, which does not.
    cmd = ["vllm", "serve", model, "--host", "127.0.0.1", "--port", "8000", "--max-model-len", "4096"]
    out = _drive(cmd, model)
    hf_cache.commit()
    return out


@app.local_entrypoint()
def main(engine: str = "cesium", gpu: str = "L4", model: str = "Qwen/Qwen2.5-0.5B-Instruct"):
    fn = {"cesium": cesium_bench, "vllm": vllm_bench}[engine]
    results = fn.with_options(gpu=gpu).remote(model)
    out = ROOT / "bench" / "results"
    out.mkdir(exist_ok=True)
    path = out / f"{engine}-{gpu}-{model.split('/')[-1]}.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"{engine} on {gpu}, {model}")
    print(f"{'N':>5} {'out tok/s':>10} {'ttft p50':>9} {'tpot p50':>9} {'tpot p99':>9}")
    for r in results:
        t = r["streams"]["text"]
        print(
            f"{r['sessions']:>5} {t['per_second']:>10.1f} {t['ttft']['p50'] * 1e3:>8.0f}ms {t['tpot']['p50'] * 1e3:>8.1f}ms {t['tpot']['p99'] * 1e3:>8.1f}ms"
        )
    print(f"written to {path}")
