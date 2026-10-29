"""Serving benchmark on Modal: omni and vLLM on the same GPU, same model, same load.

    modal run scripts/modal_bench.py --gpu L4 --model Qwen/Qwen2.5-0.5B-Instruct
    modal run scripts/modal_bench.py --engine vllm ...

Each run starts the server in the container, waits for /health, drives it
with bench/load.py at several concurrencies and returns the numbers.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

from modal_gpu import hf_cache, image as omni_image

ROOT = Path(__file__).resolve().parent.parent
LOAD = ROOT / "bench" / "load.py"

vllm_image = (
    modal.Image.from_registry("vllm/vllm-openai:v0.11.0", add_python="3.12")
    .pip_install("httpx")
    .entrypoint([])
)

app = modal.App("omni-bench")
CONCURRENCIES = (1, 8, 32, 64)


def _drive(cmd: list[str], model: str, env: dict | None = None) -> list[dict]:
    import os
    import subprocess
    import sys
    import time

    import httpx

    sys.path.insert(0, "/root/bench")
    import load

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
        load.main(["--model", model, "--concurrency", "4", "--requests", "8", "--max-tokens", "32"])  # warm up
        return [
            load.main(["--model", model, "--concurrency", str(c), "--requests", str(max(4 * c, 16)), "--max-tokens", "128"])
            for c in CONCURRENCIES
        ]
    finally:
        proc.terminate()
        proc.wait()


@app.function(image=omni_image.add_local_file(LOAD, "/root/bench/load.py"), gpu="L4", timeout=3600, volumes={"/root/.cache/huggingface": hf_cache})
def omni_bench(model: str) -> list[dict]:
    out = _drive(["omni", "serve", model, "--host", "127.0.0.1", "--port", "8000"], model)
    hf_cache.commit()
    return out


@app.function(image=vllm_image.add_local_file(LOAD, "/root/bench/load.py"), gpu="L4", timeout=3600, volumes={"/root/.cache/huggingface": hf_cache})
def vllm_bench(model: str) -> list[dict]:
    cmd = ["python3", "-m", "vllm.entrypoints.openai.api_server", "--model", model, "--host", "127.0.0.1", "--port", "8000",
           "--max-model-len", "4096", "--disable-log-requests"]
    out = _drive(cmd, model)
    hf_cache.commit()
    return out


@app.local_entrypoint()
def main(engine: str = "omni", gpu: str = "L4", model: str = "Qwen/Qwen2.5-0.5B-Instruct"):
    fn = {"omni": omni_bench, "vllm": vllm_bench}[engine]
    results = fn.with_options(gpu=gpu).remote(model)
    out = ROOT / "bench" / "results"
    out.mkdir(exist_ok=True)
    path = out / f"{engine}-{gpu}-{model.split('/')[-1]}.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"{engine} on {gpu}, {model}")
    print(f"{'conc':>5} {'out tok/s':>10} {'ttft p50':>9} {'tpot p50':>9} {'tpot p99':>9}")
    for r in results:
        print(f"{r['concurrency']:>5} {r['output_tok_s']:>10.1f} {r['ttft_p50_ms']:>8.0f}ms {r['tpot_p50_ms']:>8.1f}ms {r['tpot_p99_ms']:>8.1f}ms")
    print(f"written to {path}")
