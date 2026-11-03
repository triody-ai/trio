"""MiniMax-H3 on Modal: one video with sound, end to end, on one H200.

    modal run --detach scripts/modal_h3.py::download             # once: the weights into the Volume, on CPU
    modal run scripts/modal_h3.py::check                         # the CPU tests in this image, on CPU
    modal run scripts/modal_h3.py::smoke                         # the GPU tests on tiny models, on two small GPUs
    modal run scripts/modal_h3.py::main --prompt "A cat ..."     # -> h3.mp4, and a line of timings
    modal run scripts/modal_h3.py::main --prompt "..." --gpus 4  # the transformer split over four H200s
    modal run scripts/modal_h3.py::urgent --prompt "..."         # an urgent video behind a long one, four H200s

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
                 "transformers>=5", "av", "python-multipart", "torchvision==0.23.0", "torchaudio==2.8.0")
    .add_local_dir(ROOT / "core", "/root/omni/core", copy=True)
    .add_local_dir(ROOT / "python", "/root/omni/python", copy=True, ignore=["**/__pycache__", "**/*.so"])
    .add_local_file(ROOT / "Cargo.toml", "/root/omni/Cargo.toml", copy=True)
    .add_local_file(ROOT / "pyproject.toml", "/root/omni/pyproject.toml", copy=True)
    .add_local_file(ROOT / "README.md", "/root/omni/README.md", copy=True)
    .add_local_file(ROOT / "LICENSE", "/root/omni/LICENSE", copy=True)
    .run_commands("cd /root/omni && pip install --no-build-isolation -e .")
    .add_local_dir(ROOT / "tests", "/root/omni/tests", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "bench" / "h3", "/root/omni/bench/h3", ignore=["**/__pycache__"])
)


def encoder_files(index: dict) -> list[str]:
    """The text encoder's shards that hold what H3 reads of it: the embedding, the first ENCODER_LAYER layers, and
    the vision tower (fl2va's keyframes and ref2va's images and videos)."""
    keep = set()
    for name, shard in index["weight_map"].items():
        parts = name.split(".")
        if name == "model.language_model.embed_tokens.weight" or parts[:2] == ["model", "visual"] or (
                parts[:3] == ["model", "language_model", "layers"] and int(parts[3]) < ENCODER_LAYER):
            keep.add(f"text_encoder/{shard}")
    return sorted(keep)


@app.function(image=fetch, volumes={HF: hf_cache}, cpu=8, memory=8192, timeout=3 * 3600)
def download() -> None:
    """Write what the three tasks read (about 200 GB) into the Volume: both transformers, both VAEs, the text
    encoder's shards, the tokenizer and the processor.  Safe to rerun: what is there is kept."""
    import os
    import time

    os.environ["HF_XET_CACHE"] = "/tmp/xet"  # the chunk cache would be a second copy in the Volume
    from huggingface_hub import hf_hub_download, snapshot_download

    t0 = time.time()
    index = json.loads(Path(hf_hub_download(REPO, "text_encoder/model.safetensors.index.json")).read_text())
    shards = encoder_files(index)
    patterns = ["*.json", "tokenizer/*", "processor/*", "transformer/*", "transformer_ref/*", "vae/*", "audio_vae/*",
                *shards]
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


# Whichever pair is free first: the test needs two devices, not a kind.
@app.function(image=image, gpu=["L4:2", "A10G:2", "L40S:2", "A100-80GB:2", "H100:2"], timeout=1800)
def smoke() -> None:
    """The CUDA paths on tiny models: bfloat16, Triton kernels, fused attention, lanes, and the transformer split
    over two devices with NCCL; and the transformer's fused passes against the unfused ones."""
    _pytest("-m", "gpu", "tests/test_h3.py")
    _pytest("tests/test_kernels_gpu.py", "-k", "dit or qkv_heads or rms_norm")


@app.function(image=image, gpu="H200", volumes={HF: hf_cache}, memory=65536, timeout=1800)
def probe() -> None:
    """Where a four-card H3 step and its decoder spend their time, kernel by kernel, on one H200: attention per
    backend at a card's share of the heads, the four GEMMs at a card's share of the rows, the two VAEs, mp4."""
    import time

    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    def timed(fn, n=3) -> float:
        fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n

    S, D, layers = 37_296 + 414 + 207, 5376, 50
    for heads in (14, 56):  # a card's share on four, and one card's
        q, k, v = (torch.randn(1, S, heads, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3))
        flops = 4 * S * S * heads * 128
        runs = {}
        for b in (SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION):
            def sdpa(b=b):
                with sdpa_kernel([b]):
                    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            runs[b.name] = timed(sdpa)
        from omni.kernels.flash import full_attention

        runs["FA3"] = timed(lambda: full_attention(q[0], k[0], v[0]))
        ref = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
        out = full_attention(q[0], k[0], v[0])[None]
        err = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        print(f"attention, {heads} heads of {S} rows: " + ", ".join(
            f"{n} {t * 1e3:.0f} ms ({flops / t / 1e12:.0f} TFLOP/s, {t * layers:.2f} s a step)" for n, t in runs.items())
            + f"; FA3 against SDPA {err:.1e}")
        del q, k, v, ref, out
    rows = -(-S // 4)
    total = 0.0
    for name, n, kk in (("qkv", 3 * 7168, D), ("o", D, 7168), ("ff1", 2 * 14336, D), ("ff2", D, 14336)):
        x, w = torch.randn(rows, kk, device="cuda", dtype=torch.bfloat16), torch.randn(n, kk, device="cuda", dtype=torch.bfloat16)
        t = timed(lambda: F.linear(x, w), 5)
        total += t * layers
        print(f"gemm {name} [{rows} x {kk}] x [{kk} x {n}]: {t * 1e3:.2f} ms, {2 * rows * n * kk / t / 1e12:.0f} TFLOP/s")
    print(f"gemms: {total:.2f} s a step on each of four cards")
    torch.cuda.empty_cache()

    from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio

    root = Path(_snapshot())
    vae = AutoencoderKLMiniMaxH3.from_pretrained(root / "vae", torch_dtype=torch.bfloat16).cuda().eval()
    audio = AutoencoderKLMiniMaxH3Audio.from_pretrained(root / "audio_vae", torch_dtype=torch.bfloat16).cuda().eval()
    with torch.inference_mode():
        z = torch.randn(1, 24, 37, 48, 84, device="cuda")
        t0 = time.perf_counter()
        frames = vae.decode(z, return_dict=False)[0]
        torch.cuda.synchronize()
        print(f"video VAE, 37 latent frames: {time.perf_counter() - t0:.2f} s cold, "
              f"{timed(lambda: vae.decode(z, return_dict=False), 1):.2f} s warm, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        a = torch.randn(2, 32, 207, device="cuda")
        print(f"audio VAE: {timed(lambda: audio.decode(a, return_dict=False), 2):.2f} s")
    from omni import video

    pixels = ((frames[0].float().clamp(-1, 1) + 1) * 127.5).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
    sound = np.zeros((2, 165_600), dtype=np.float32)
    for preset in ("medium", "veryfast"):
        t0 = time.perf_counter()
        n = len(video.encode(pixels, 24, sound, 32000, preset=preset))
        print(f"mp4, {preset}: {time.perf_counter() - t0:.2f} s, {n / 2**20:.1f} MiB")


def _snapshot() -> str:
    """The checkpoint's directory in the Volume.  Not by repo id: it holds what t2va reads and nothing else, which
    the hub calls an incomplete snapshot."""
    repo = Path(HF) / "hub" / f"models--{REPO.replace('/', '--')}"
    return str(repo / "snapshots" / (repo / "refs" / "main").read_text().strip())


def _generate(prompt: str, frames: int, height: int, width: int, steps: int, seed: int, profile: str) -> bytes:
    import os
    import subprocess
    import sys
    import time

    if profile:
        os.environ["OMNI_PROFILE"] = profile  # the workers inherit it
    from omni import cli

    # This process schedules: on several devices it never touches one, so it asks nvidia-smi what there is.
    gpus = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                          capture_output=True, text=True, check=True).stdout.strip().splitlines()
    print("\n".join(gpus), file=sys.stderr)
    devices = ",".join(f"cuda:{i}" for i in range(len(gpus)))
    t0 = time.time()
    cli.main(["generate", _snapshot(), "--pipeline", "h3", "--prompt", prompt, "--frames", str(frames),
              "--height", str(height), "--width", str(width), "--steps", str(steps), "--seed", str(seed),
              "--device", devices, "--memory", "0.9", "--out", "/tmp/h3.mp4"])
    print(f"{time.time() - t0:.0f}s in the container", file=sys.stderr)
    mp4 = Path("/tmp/h3.mp4").read_bytes()
    # Kept in the Volume too, so a video is never lost on its way back: `modal volume get omni-hf-cache omni/h3.mp4`.
    (Path(HF) / "omni").mkdir(exist_ok=True)
    (Path(HF) / "omni" / "h3.mp4").write_bytes(mp4)
    hf_cache.commit()
    return mp4


#: Sixteen cores: x264 writes the mp4 on them while nothing else runs.
GENERATE = dict(image=image, volumes={HF: hf_cache}, cpu=16, memory=131072, timeout=3600)


@app.function(gpu="H200", **GENERATE)
def generate(prompt: str, frames: int, height: int, width: int, steps: int, seed: int, profile: str) -> bytes:
    return _generate(prompt, frames, height, width, steps, seed, profile)


@app.function(gpu="H200:4", **GENERATE)
def generate4(prompt: str, frames: int, height: int, width: int, steps: int, seed: int, profile: str) -> bytes:
    return _generate(prompt, frames, height, width, steps, seed, profile)


@app.function(gpu="H200:4", **GENERATE)
def urgent4(prompt: str, after: float, within: float, profile: str) -> dict[str, bytes]:
    """bench/h3/urgent.py on four H200s: a video alone, then a long one and an urgent one behind it."""
    import os
    import sys

    if profile:
        os.environ["OMNI_PROFILE"] = profile
    sys.path.insert(0, "/root/omni/bench/h3")
    import urgent

    out = Path("/tmp/urgent")
    urgent.main([_snapshot(), "--prompt", prompt, "--after", str(after), "--within", str(within), "--memory", "0.9",
                 "--out", str(out), "--json", str(out / "urgent.json")])
    files = {f.name: f.read_bytes() for f in out.iterdir()}
    (Path(HF) / "omni" / "urgent").mkdir(parents=True, exist_ok=True)  # kept in the Volume too
    for name, data in files.items():
        (Path(HF) / "omni" / "urgent" / name).write_bytes(data)
    hf_cache.commit()
    return files


@app.local_entrypoint()
def urgent(prompt: str, after: float = 15.0, within: float = 90.0, out: str = "urgent", profile: str = ""):
    """A video alone, then a long one and an urgent one `after` seconds behind it, on four H200s -> `out`/."""
    Path(out).mkdir(parents=True, exist_ok=True)
    for name, data in urgent4.remote(prompt, after, within, profile).items():
        (Path(out) / name).write_bytes(data)
        print(f"{out}/{name}: {len(data) / 2**20:.1f} MiB")


@app.local_entrypoint()
def main(prompt: str, frames: int = 124, height: int = 768, width: int = 1344, steps: int = 50, seed: int = 0,
         gpus: int = 1, out: str = "h3.mp4", profile: str = ""):
    """`profile`: "h3:3" times the fourth step kernel by kernel on each device (OMNI_PROFILE)."""
    run = {1: generate, 4: generate4}[gpus]
    mp4 = run.remote(prompt, frames, height, width, steps, seed, profile)
    Path(out).write_bytes(mp4)
    print(f"{out}: {len(mp4) / 2**20:.1f} MiB")
