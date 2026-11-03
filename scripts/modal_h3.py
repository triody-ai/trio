"""MiniMax-H3 on Modal: one video with sound, end to end, on one H200.

    modal run --detach scripts/modal_h3.py::download          # once: the t2va weights into the Volume, on CPU
    modal run scripts/modal_h3.py::check                      # the CPU tests in this image, on CPU
    modal run scripts/modal_h3.py::smoke                      # the GPU tests on tiny models, on an L4
    modal run scripts/modal_h3.py --prompt "A cat ..."        # -> h3.mp4, and a line of timings
    modal run scripts/modal_h3.py --prompt "..." --gpus 2     # the transformer on a second H200

All share the Volume `omni-hf-cache` (the Hugging Face cache). `download`
writes only what t2va reads: the transformer, both VAEs, the tokenizer,
and the text encoder's shards up to the layer H3 conditions on.
`generate` runs `omni generate --pipeline h3` against that cache,
offline, and brings the mp4 back.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
HF = "/root/.cache/huggingface"
REPO = "MiniMaxAI/MiniMax-H3"
#: The text encoder's hidden state H3 reads is the one after this many layers (omni.models.h3.ENCODER_LAYER).
ENCODER_LAYER = 50

app = modal.App("omni-h3")
hf_cache = modal.Volume.from_name("omni-hf-cache", create_if_missing=True)

fetch = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_xet]>=1.0")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "build-essential", "git")
    .run_commands("curl https://sh.rustup.rs -sSf | sh -s -- -y --profile minimal")
    .env({"PATH": "/root/.cargo/bin:/usr/local/bin:/usr/bin:/bin"})
    .pip_install("torch==2.8.0", "maturin>=1.7", "pytest", "numpy", "safetensors", "tokenizers", "huggingface_hub",
                 "jinja2", "pillow", "starlette", "uvicorn", "httpx", "diffusers==0.42.1", "accelerate",
                 "transformers>=5", "av")
    .add_local_dir(ROOT / "core", "/root/omni/core", copy=True)
    .add_local_dir(ROOT / "python", "/root/omni/python", copy=True, ignore=["**/__pycache__", "**/*.so"])
    .add_local_file(ROOT / "Cargo.toml", "/root/omni/Cargo.toml", copy=True)
    .add_local_file(ROOT / "pyproject.toml", "/root/omni/pyproject.toml", copy=True)
    .add_local_file(ROOT / "README.md", "/root/omni/README.md", copy=True)
    .add_local_file(ROOT / "LICENSE", "/root/omni/LICENSE", copy=True)
    .run_commands("cd /root/omni && pip install --no-build-isolation -e .")
    .add_local_dir(ROOT / "tests", "/root/omni/tests", ignore=["**/__pycache__"])
)


def t2va_files(index: dict) -> list[str]:
    """The text encoder's shards that hold its embedding and its first ENCODER_LAYER layers."""
    keep = set()
    for name, shard in index["weight_map"].items():
        parts = name.split(".")
        if name == "model.language_model.embed_tokens.weight" or (
                parts[:3] == ["model", "language_model", "layers"] and int(parts[3]) < ENCODER_LAYER):
            keep.add(f"text_encoder/{shard}")
    return sorted(keep)


@app.function(image=fetch, volumes={HF: hf_cache}, cpu=8, memory=8192, timeout=3 * 3600)
def download() -> None:
    """Write the t2va weights (about 131 GB) into the Volume.  Safe to rerun: what is there is kept."""
    import os
    import time

    os.environ["HF_XET_CACHE"] = "/tmp/xet"  # the chunk cache would be a second copy in the Volume
    from huggingface_hub import hf_hub_download, snapshot_download

    t0 = time.time()
    index = json.loads(Path(hf_hub_download(REPO, "text_encoder/model.safetensors.index.json")).read_text())
    shards = t2va_files(index)
    patterns = ["*.json", "tokenizer/*", "transformer/*", "vae/*", "audio_vae/*", *shards]
    path = snapshot_download(REPO, allow_patterns=patterns, max_workers=16)
    hf_cache.commit()
    size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    print(f"{path}: {size / 1e9:.1f} GB in {time.time() - t0:.0f}s ({len(shards)} text encoder shards)")


def _pytest(*args: str) -> None:
    import subprocess

    code = subprocess.call(["pytest", "-q", "-p", "no:cacheprovider", *args], cwd="/root/omni")
    if code:
        raise SystemExit(code)


@app.function(image=image, cpu=4, memory=16384, timeout=1800)
def check() -> None:
    """What H3 touches, tested on CPU against this image's torch, diffusers and transformers."""
    _pytest("-m", "not gpu and not model", "tests/test_h3.py", "tests/test_llama.py", "tests/test_core.py")


@app.function(image=image, gpu="L4", timeout=1800)
def smoke() -> None:
    """The CUDA paths on tiny models: bfloat16, Triton kernels, fused attention, lanes."""
    _pytest("-m", "gpu", "tests/test_h3.py")


def _attention(S: int, heads: int = 56, head_dim: int = 128) -> None:
    """How long one H3 attention takes with each fused SDPA backend at this sequence length: half a step's FLOPs."""
    import sys
    import time

    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q, k, v = (torch.randn(1, heads, S, head_dim, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    flops = 4 * S * S * heads * head_dim
    for backend in (SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION):
        try:
            with sdpa_kernel([backend]):
                F.scaled_dot_product_attention(q, k, v)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(3):
                    F.scaled_dot_product_attention(q, k, v)
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / 3
            print(f"attention {backend.name}: {dt * 1e3:.0f} ms, {flops / dt / 1e12:.0f} TFLOP/s", file=sys.stderr)
        except RuntimeError as e:
            print(f"attention {backend.name}: {str(e).splitlines()[0]}", file=sys.stderr)
    del q, k, v
    torch.cuda.empty_cache()


def _generate(prompt: str, frames: int, height: int, width: int, steps: int, seed: int) -> bytes:
    import os
    import sys
    import time

    import torch

    os.environ["HF_HUB_OFFLINE"] = "1"  # the Volume has what t2va reads, and only that
    from omni import cli

    devices = ",".join(f"cuda:{i}" for i in range(torch.cuda.device_count()))
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        print(f"{torch.cuda.get_device_name(i)}: {free / 2**30:.1f} of {total / 2**30:.1f} GiB free", file=sys.stderr)
    _attention(37_296 + 414 + 200)
    t0 = time.time()
    cli.main(["generate", REPO, "--pipeline", "h3", "--prompt", prompt, "--frames", str(frames), "--height", str(height),
              "--width", str(width), "--steps", str(steps), "--seed", str(seed), "--device", devices,
              "--memory", "0.9", "--out", "/tmp/h3.mp4"])
    peak = [torch.cuda.max_memory_allocated(i) / 2**30 for i in range(torch.cuda.device_count())]
    print(f"{time.time() - t0:.0f}s in the container; peak allocated {', '.join(f'{p:.1f}' for p in peak)} GiB",
          file=sys.stderr)
    return Path("/tmp/h3.mp4").read_bytes()


GENERATE = dict(image=image, volumes={HF: hf_cache}, memory=65536, timeout=3600)


@app.function(gpu="H200", **GENERATE)
def generate(prompt: str, frames: int, height: int, width: int, steps: int, seed: int) -> bytes:
    return _generate(prompt, frames, height, width, steps, seed)


@app.function(gpu="H200:2", **GENERATE)
def generate2(prompt: str, frames: int, height: int, width: int, steps: int, seed: int) -> bytes:
    return _generate(prompt, frames, height, width, steps, seed)


@app.local_entrypoint()
def main(prompt: str, frames: int = 124, height: int = 768, width: int = 1344, steps: int = 50, seed: int = 0,
         gpus: int = 1, out: str = "h3.mp4"):
    run = {1: generate, 2: generate2}[gpus]
    mp4 = run.remote(prompt, frames, height, width, steps, seed)
    Path(out).write_bytes(mp4)
    print(f"{out}: {len(mp4) / 2**20:.1f} MiB")
