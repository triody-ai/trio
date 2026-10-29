"""GPU checks on Modal: build the extension in the image, run the GPU test
suite, generate with a real model, report tokens per second.

    modal run scripts/modal_gpu.py            # tests
    modal run scripts/modal_gpu.py --generate # Qwen2.5-0.5B-Instruct sanity
    modal run scripts/modal_gpu.py --gpu A100-40GB --model Qwen/Qwen2.5-1.5B-Instruct --generate
"""

from __future__ import annotations

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "build-essential", "git")
    .run_commands("curl https://sh.rustup.rs -sSf | sh -s -- -y --profile minimal")
    .env({"PATH": "/root/.cargo/bin:/usr/local/bin:/usr/bin:/bin"})
    .pip_install("torch==2.8.0", "maturin>=1.7", "pytest", "transformers>=4.51", "httpx", "snac")
    .add_local_dir(ROOT / "core", "/root/omni/core", copy=True)
    .add_local_dir(ROOT / "python", "/root/omni/python", copy=True)
    .add_local_dir(ROOT / "tests", "/root/omni/tests", copy=True)
    .add_local_file(ROOT / "Cargo.toml", "/root/omni/Cargo.toml", copy=True)
    .add_local_file(ROOT / "pyproject.toml", "/root/omni/pyproject.toml", copy=True)
    .add_local_file(ROOT / "README.md", "/root/omni/README.md", copy=True)
    .add_local_file(ROOT / "LICENSE", "/root/omni/LICENSE", copy=True)
    .run_commands("cd /root/omni && pip install --no-build-isolation -e .")
)

app = modal.App("omni-gpu", image=image)
hf_cache = modal.Volume.from_name("omni-hf-cache", create_if_missing=True)


@app.function(gpu="L4", timeout=1800, volumes={"/root/.cache/huggingface": hf_cache})
def tests(args: str) -> int:
    import subprocess

    return subprocess.call(["pytest", "-q", *args.split()], cwd="/root/omni")


@app.function(gpu="L4", timeout=1800, volumes={"/root/.cache/huggingface": hf_cache})
def generate(model: str, prompt: str, max_new: int) -> None:
    import subprocess

    subprocess.call(["omni", "generate", model, "--prompt", prompt, "--chat", "--max-new", str(max_new)], cwd="/root/omni")
    hf_cache.commit()


@app.local_entrypoint()
def main(gen: bool = False, gpu: str = "L4", model: str = "Qwen/Qwen2.5-0.5B-Instruct", args: str = "tests -m gpu"):
    if gen:
        generate.with_options(gpu=gpu).remote(model, "Explain what a page table is in two sentences.", 128)
    else:
        code = tests.with_options(gpu=gpu).remote(args)
        raise SystemExit(code)
