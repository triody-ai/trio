"""MiniMax-H3 on Modal: one video with sound, end to end, on one H200.

    modal run --detach scripts/modal_h3.py::download             # once: the weights into the Volume, on CPU
    modal run scripts/modal_h3.py::check                         # the CPU tests in this image, on CPU
    modal run scripts/modal_h3.py::build_native_vsa              # once: the native VSA kernel into the Volume
    modal run scripts/modal_h3.py::smoke                         # the GPU tests on tiny models, on two small GPUs
    modal run scripts/modal_h3.py::main --prompt "A cat ..."     # -> h3.mp4, and a line of timings
    modal run scripts/modal_h3.py::main --prompt "..." --gpus 4  # the transformer split over four H200s
    modal run scripts/modal_h3.py::urgent --prompt "..."         # an urgent video behind a long one, four H200s
    modal run scripts/modal_h3.py::mixed --prompt "..."          # short videos behind a long one, then 15 s
    modal run scripts/modal_h3.py::tasks                         # fl2va and ref2va (--which: t2va-15s too)

All share the Volume `cesium-hf-cache` (the Hugging Face cache). `download`
writes only what t2va reads: the transformer, both VAEs, the tokenizer,
and the text encoder's shards up to the layer H3 conditions on.
`generate` runs `trio generate --pipeline h3` against that cache,
offline, and brings the mp4 back.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

from trio_engine.recipe import START

ROOT = Path(__file__).resolve().parent.parent
HF = "/root/.cache/huggingface"
REPO = "MiniMaxAI/MiniMax-H3"
#: The text encoder's hidden state H3 reads is the one after this many layers (trio_engine.models.h3.ENCODER_LAYER).
ENCODER_LAYER = 50

app = modal.App("trio-h3")
hf_cache = modal.Volume.from_name("cesium-hf-cache", create_if_missing=True)

fetch = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_xet]>=1.0")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "build-essential", "git")
    .run_commands("curl https://sh.rustup.rs -sSf | sh -s -- -y --profile minimal")
    .env({"PATH": "/root/.cargo/bin:/usr/local/bin:/usr/bin:/bin"})
    .pip_install(
        "torch==2.8.0",
        "maturin>=1.7",
        "pytest",
        "numpy",
        "safetensors",
        "tokenizers",
        "huggingface_hub",
        "jinja2",
        "pillow",
        "starlette",
        "uvicorn",
        "httpx",
        "diffusers==0.42.1",
        "accelerate",
        "transformers>=5",
        "av",
        "python-multipart",
        "torchvision==0.23.0",
        "torchaudio==2.8.0",
    )
    .pip_install("flash-attn-4==4.0.0b38")  # FlashAttention-4 (CuTe DSL) on Blackwell; a layer of its own
    .add_local_dir(ROOT / "core", "/root/trio/core", copy=True)
    .add_local_dir(ROOT / "python", "/root/trio/python", copy=True, ignore=["**/__pycache__", "**/*.so"])
    .add_local_file(ROOT / "Cargo.toml", "/root/trio/Cargo.toml", copy=True)
    .add_local_file(ROOT / "pyproject.toml", "/root/trio/pyproject.toml", copy=True)
    .add_local_file(ROOT / "README.md", "/root/trio/README.md", copy=True)
    .add_local_file(ROOT / "LICENSE", "/root/trio/LICENSE", copy=True)
    .run_commands("cd /root/trio && pip install --no-build-isolation -e .")
    .env({"TRIO_EXT": f"{HF}/cesium/ext"})  # `build_native_vsa`'s extension, where the Volume is mounted
    .add_local_dir(ROOT / "tests", "/root/trio/tests", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "bench" / "h3", "/root/trio/bench/h3", ignore=["**/__pycache__"])
)


#: FastVideo's native sm_100a VSA forward (fastvideo-kernel 0.3.5's csrc/attention/block_sparse_sm100a.cu, Apache-2.0)
#: and the build of it against this image's torch: `trio_engine.kernels.native`.
FASTVIDEO_KERNEL = (
    "https://files.pythonhosted.org/packages/db/5b/b4882ba5273402c1c51d87be79a19838978a7f587bf4a459"
    "d655ce4b5147/fastvideo_kernel-0.3.5.tar.gz"
)
NATIVE_SETUP = r"""
import glob, os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
src = "/opt/fvk/fastvideo_kernel-0.3.5"
inc = sorted({os.path.dirname(p) for p in glob.glob(src + "/**/primitives.cuh", recursive=True)})
setup(name="vsa_sm100a", ext_modules=[CUDAExtension(
    "vsa_sm100a", ["/opt/fvk/vsa_ext.cu"],
    include_dirs=[src + "/csrc/attention", src + "/csrc", src + "/include", *inc],
    extra_compile_args={"cxx": ["-O3", "-std=c++17"],
                        "nvcc": ["-O3", "-std=c++17", "-DVSA_BHSD=1", "-DVSA_BLK128=0",
                                 "-gencode=arch=compute_100a,code=sm_100a", "--expt-relaxed-constexpr"]},
    extra_link_args=["-lcuda"])], cmdclass={"build_ext": BuildExtension})
"""
native_build = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("curl", "build-essential")
    .env({"CC": "gcc", "CXX": "g++"})
    .pip_install("torch==2.8.0", "numpy", "ninja", "setuptools", "wheel")
    .run_commands(
        f"mkdir -p /opt/fvk && cd /opt/fvk && curl -sL -o fvk.tar.gz {FASTVIDEO_KERNEL} && tar xzf fvk.tar.gz",
        "cd /opt/fvk && cp fastvideo_kernel-0.3.5/csrc/attention/block_sparse_sm100a.cu vsa_ext.cu && "
        "printf '\\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def(\"fwd\", &block_sparse_sm100a_fwd); }\\n' "
        ">> vsa_ext.cu",
        f"cat > /opt/fvk/setup.py <<'EOF'\n{NATIVE_SETUP}\nEOF",
        "cd /opt/fvk && TORCH_CUDA_ARCH_LIST=10.0a MAX_JOBS=8 pip install --no-build-isolation -v . "
        "> build.log 2>&1 || (tail -60 build.log; exit 1)",
    )
)


def encoder_files(index: dict) -> list[str]:
    """The text encoder's shards that hold what H3 reads of it: the embedding, the first ENCODER_LAYER layers, and
    the vision tower (fl2va's keyframes and ref2va's images and videos)."""
    keep = set()
    for name, shard in index["weight_map"].items():
        parts = name.split(".")
        if (
            name == "model.language_model.embed_tokens.weight"
            or parts[:2] == ["model", "visual"]
            or (parts[:3] == ["model", "language_model", "layers"] and int(parts[3]) < ENCODER_LAYER)
        ):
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
    patterns = [
        "*.json",
        "tokenizer/*",
        "processor/*",
        "transformer/*",
        "transformer_ref/*",
        "vae/*",
        "audio_vae/*",
        *shards,
    ]
    path = snapshot_download(REPO, allow_patterns=patterns, max_workers=16)
    hf_cache.commit()
    size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    print(f"{path}: {size / 1e9:.1f} GB in {time.time() - t0:.0f}s ({len(shards)} text encoder shards)")


#: FastH3, FastVideo's four-step student of the t2va transformer: an adapter over MiniMax-H3's weights.
FASTH3 = "FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA"
#: The same student fused into whole weights by FastVideo: what our fusion must reproduce, tensor for tensor.
FASTH3_FUSED = "FastVideo/FastVideo-FastH3-4-step-Preview-v1-Dense-DataFree"
#: The student trained with video sparse attention (64-token tiles, 90% of them skipped): its whole transformer.
FASTH3_VSA = "FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree"
#: Tensors read from FASTH3_FUSED to check our fusion by, one of each kind the adapter edits: a low-rank pair
#: (q, the MLP's first projection, an AdaLN projection), a full-rank diff and a bias diff.
FASTH3_ORACLE = (
    "transformer_blocks.0.attn.to_q.weight",
    "transformer_blocks.49.ff.net.0.proj.weight",
    "transformer_blocks.7.adaln_proj.linear.weight",
    "transformer_blocks.7.adaln_proj.linear.bias",
    "context_embedder.weight",
    "proj_out.weight",
    "time_embedder.linear_1.weight",
    "token_refiner.refiner_blocks.1.attn.to_out.0.weight",
)


@app.function(image=fetch, volumes={HF: hf_cache}, cpu=4, memory=8192, timeout=3600)
def download_fasth3() -> None:
    """FastH3's adapters (dense and VSA) into the Volume, and from FastVideo's fused checkpoint the few tensors
    our fusion is checked against, read by range from its shards rather than downloaded whole (66 GB)."""
    import os
    import struct
    import time

    os.environ["HF_XET_CACHE"] = "/tmp/xet"
    from huggingface_hub import HfFileSystem, hf_hub_download, snapshot_download

    t0 = time.time()
    path = snapshot_download(FASTH3, allow_patterns=["*.json", "*.md", "LICENSE", "dense-datafree/*", "vsa-datafree/*"])
    index = json.loads(
        Path(hf_hub_download(FASTH3_FUSED, "transformer/diffusion_pytorch_model.safetensors.index.json")).read_text()
    )
    fs, out, header = HfFileSystem(), {}, {}
    for name in FASTH3_ORACLE:
        with fs.open(f"{FASTH3_FUSED}/transformer/{index['weight_map'][name]}", "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            meta = json.loads(f.read(n))[name]
            lo, hi = meta["data_offsets"]
            f.seek(8 + n + lo)
            out[name] = f.read(hi - lo)
            header[name] = {"dtype": meta["dtype"], "shape": meta["shape"]}
    # One safetensors file of them, written by hand: a header, then the tensors' bytes in order.
    at, meta = 0, {}
    for name, data in out.items():
        meta[name] = {**header[name], "data_offsets": [at, at + len(data)]}
        at += len(data)
    blob = json.dumps(meta).encode()
    blob += b" " * (-len(blob) % 8)
    dest = Path(HF) / "cesium" / "fasth3" / "fused-oracle.safetensors"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(struct.pack("<Q", len(blob)) + blob + b"".join(out.values()))
    hf_cache.commit()
    size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    print(f"{path}: {size / 1e9:.2f} GB; {dest}: {dest.stat().st_size / 1e6:.0f} MB; {time.time() - t0:.0f}s")


@app.function(image=image, volumes={HF: hf_cache}, cpu=8, memory=32768, timeout=1800)
def check_fasth3() -> dict:
    """Our fusion of FastH3's dense adapter onto MiniMax-H3's weights against FastVideo's own fused checkpoint, on
    the tensors `download_fasth3` read of it, both in bfloat16 as it ships them: how many elements are the same,
    and how far the rest are, against the size of the edit itself (`delta`).  Fused two ways, the edit summed in
    float32 and rounded once (ours), and the low-rank product taken in bfloat16 first, to see which they did."""
    from safetensors import safe_open

    from trio_engine.models import h3, loader

    adapter = h3.Student.load(_fasth3()).adapter
    todo = loader.edits(adapter)
    base = dict(loader.tensors(Path(_snapshot()) / "transformer", set(FASTH3_ORACLE)))
    out = {}
    with (
        safe_open(adapter, "pt") as f,
        safe_open(Path(HF) / "cesium" / "fasth3" / "fused-oracle.safetensors", "pt") as oracle,
    ):
        for name in FASTH3_ORACLE:
            kinds = {k: f.get_tensor(n) for k, n in todo[name].items()}
            theirs = oracle.get_tensor(name).float()
            ours = loader.fuse(base[name], kinds).bfloat16().float()
            low = dict(kinds)
            if "A" in low:  # the product in bfloat16, added to the bfloat16 weight
                low = {"diff": (low.pop("B") @ low.pop("A")).bfloat16(), **low}
            bf16 = loader.fuse(base[name].bfloat16(), low).bfloat16().float()
            delta = (theirs - base[name].float()).norm()
            out[name] = {
                "edits": sorted(todo[name]),
                "base_dtype": str(base[name].dtype),
                "same_ours": round((ours == theirs).float().mean().item(), 4),
                "same_bf16_product": round((bf16 == theirs).float().mean().item(), 4),
                "unchanged": round((base[name].bfloat16().float() == theirs).float().mean().item(), 4),
                "err_over_delta_ours": round(((ours - theirs).norm() / delta).item(), 5),
                "err_over_delta_bf16_product": round(((bf16 - theirs).norm() / delta).item(), 5),
            }
            print(name, out[name])
    # The student's own transformer, read in place of the teacher's: the same tensors and the same model.
    teacher, student = Path(_snapshot()) / "transformer", Path(_whole()) / "transformer"
    a, b = loader.names(teacher), loader.names(student)
    ca, cb = (json.loads((p / "config.json").read_text()) for p in (teacher, student))
    out["whole"] = {
        "tensors": [len(a), len(b)],
        "only_teacher": sorted(a - b)[:5],
        "only_student": sorted(b - a)[:5],
        "config_differs": {
            k: [ca.get(k), cb.get(k)]
            for k in sorted(set(ca) | set(cb))
            if not k.startswith("_") and ca.get(k) != cb.get(k)
        },
    }
    print("whole", out["whole"])
    return out


def _whole(vsa: bool = False) -> str:
    """The student's own checkpoint in the Volume (`download_fasth3_whole`), its transformer and configs: the dense
    student's, or with `vsa` the sparse one's."""
    repo = Path(HF) / "hub" / f"models--{(FASTH3_VSA if vsa else FASTH3_FUSED).replace('/', '--')}"
    return str(repo / "snapshots" / (repo / "refs" / "main").read_text().strip())


@app.function(image=fetch, volumes={HF: hf_cache}, cpu=8, memory=8192, timeout=3600)
def download_fasth3_whole(vsa: bool = False) -> None:
    """FastH3 itself, the dense student's whole transformer (66 GB): its adapter's low-rank pairs only approximate
    it (`check_fasth3`: their error is 0.13 to 0.65 of the edit), so trio loads these where they are.  With
    `vsa`, the student trained with sparse attention (70 GB: its 50 compression gates more)."""
    import os
    import time

    os.environ["HF_XET_CACHE"] = "/tmp/xet"
    from huggingface_hub import snapshot_download

    t0 = time.time()
    path = snapshot_download(
        FASTH3_VSA if vsa else FASTH3_FUSED, allow_patterns=["*.json", "transformer/*"], max_workers=16
    )
    hf_cache.commit()
    size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    print(f"{path}: {size / 1e9:.1f} GB in {time.time() - t0:.0f}s")


@app.function(image=native_build, volumes={HF: hf_cache}, cpu=4, memory=8192, timeout=1800)
def build_native_vsa() -> str:
    """The native VSA extension, built in the image against torch 2.8 and CUDA 12.8, into the Volume
    (`{HF}/cesium/ext`, the GPU images' TRIO_EXT).  Not imported here: it links the driver, which a CPU lacks."""
    import glob
    import shutil
    import site

    (so,) = [p for d in site.getsitepackages() for p in glob.glob(f"{d}/vsa_sm100a*.so")]
    ext = Path(HF) / "cesium" / "ext"
    ext.mkdir(parents=True, exist_ok=True)
    shutil.copy(so, ext / Path(so).name)
    hf_cache.commit()
    return f"{ext / Path(so).name}: {Path(so).stat().st_size / 2**20:.1f} MiB"


def _fasth3() -> str:
    """The FastH3 bundle's directory in the Volume (as `_snapshot`, a partial snapshot passed by path)."""
    repo = Path(HF) / "hub" / f"models--{FASTH3.replace('/', '--')}"
    return str(repo / "snapshots" / (repo / "refs" / "main").read_text().strip())


def _pytest(*args: str) -> None:
    import subprocess

    code = subprocess.call(["pytest", "-q", "-p", "no:cacheprovider", *args], cwd="/root/trio")
    if code:
        raise SystemExit(code)


@app.function(image=image, cpu=4, memory=16384, timeout=1800)
def check() -> None:
    """What H3 touches, tested on CPU against this image's torch, diffusers and transformers."""
    _pytest(
        "-m",
        "not gpu and not model",
        "tests/models",
        "tests/serving/test_videos.py",
        "tests/core",
        "-k",
        "h3 or llama or core or videos",
    )


# Whichever pair is free first: the test needs two devices, not a kind.
@app.function(image=image, gpu=["L4:2", "A10G:2", "L40S:2", "A100-80GB:2", "H100:2"], timeout=1800)
def smoke() -> None:
    """The CUDA paths on tiny models: bfloat16, Triton kernels, fused attention, workers, and the transformer split
    over two devices with NCCL; and the transformer's fused passes against the unfused ones."""
    _pytest("-m", "gpu", "tests/models/test_h3_on_cuda.py")
    _pytest("tests/kernels/test_kernels.py", "-k", "dit or qkv_heads or rms_norm or fp8")


@app.function(image=image, gpu=["L4", "L40S", "H100"], timeout=900)
def check_fp8() -> None:
    """The float8 kernels on a card that has float8 (Ada or later)."""
    _pytest("tests/kernels/test_kernels.py", "-k", "fp8")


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
        from trio_engine.kernels.flash import full_attention

        runs["FA3"] = timed(lambda: full_attention(q[0], k[0], v[0]))
        ref = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
        out = full_attention(q[0], k[0], v[0])[None]
        err = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        print(
            f"attention, {heads} heads of {S} rows: "
            + ", ".join(
                f"{n} {t * 1e3:.0f} ms ({flops / t / 1e12:.0f} TFLOP/s, {t * layers:.2f} s a step)"
                for n, t in runs.items()
            )
            + f"; FA3 against SDPA {err:.1e}"
        )
        q = k = v = ref = out = None  # let go of them: a closure above still names three
    rows = -(-S // 4)
    total = 0.0
    for name, n, kk in (("qkv", 3 * 7168, D), ("o", D, 7168), ("ff1", 2 * 14336, D), ("ff2", D, 14336)):
        x, w = (
            torch.randn(rows, kk, device="cuda", dtype=torch.bfloat16),
            torch.randn(n, kk, device="cuda", dtype=torch.bfloat16),
        )
        t = timed(lambda: F.linear(x, w), 5)
        total += t * layers
        print(
            f"gemm {name} [{rows} x {kk}] x [{kk} x {n}]: {t * 1e3:.2f} ms, {2 * rows * n * kk / t / 1e12:.0f} TFLOP/s"
        )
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
        print(
            f"video VAE, 37 latent frames: {time.perf_counter() - t0:.2f} s cold, "
            f"{timed(lambda: vae.decode(z, return_dict=False), 1):.2f} s warm, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
        )
        a = torch.randn(2, 32, 207, device="cuda")
        print(f"audio VAE: {timed(lambda: audio.decode(a, return_dict=False), 2):.2f} s")
    from trio_engine import video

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
        os.environ["TRIO_PROFILE"] = profile  # the workers inherit it
    from trio_engine import cli

    # This process schedules: on several devices it never touches one, so it asks nvidia-smi what there is.
    gpus = (
        subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.strip()
        .splitlines()
    )
    print("\n".join(gpus), file=sys.stderr)
    devices = ",".join(f"cuda:{i}" for i in range(len(gpus)))
    t0 = time.time()
    cli.main(
        [
            "generate",
            _snapshot(),
            "--pipeline",
            "h3",
            "--prompt",
            prompt,
            "--frames",
            str(frames),
            "--height",
            str(height),
            "--width",
            str(width),
            "--steps",
            str(steps),
            "--seed",
            str(seed),
            "--device",
            devices,
            "--memory",
            "0.9",
            "--out",
            "/tmp/h3.mp4",
        ]
    )
    print(f"{time.time() - t0:.0f}s in the container", file=sys.stderr)
    mp4 = Path("/tmp/h3.mp4").read_bytes()
    # Kept in the Volume too, so a video is never lost on its way back: `modal volume get cesium-hf-cache cesium/h3.mp4`.
    (Path(HF) / "cesium").mkdir(exist_ok=True)
    (Path(HF) / "cesium" / "h3.mp4").write_bytes(mp4)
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
        os.environ["TRIO_PROFILE"] = profile
    sys.path.insert(0, "/root/trio/bench/h3")
    import urgent

    out = Path("/tmp/urgent")
    urgent.main(
        [
            _snapshot(),
            "--prompt",
            prompt,
            "--after",
            str(after),
            "--within",
            str(within),
            "--memory",
            "0.9",
            "--out",
            str(out),
            "--json",
            str(out / "urgent.json"),
        ]
    )
    files = {f.name: f.read_bytes() for f in out.iterdir()}
    (Path(HF) / "cesium" / "urgent").mkdir(parents=True, exist_ok=True)  # kept in the Volume too
    for name, data in files.items():
        (Path(HF) / "cesium" / "urgent" / name).write_bytes(data)
    hf_cache.commit()
    return files


def _video(engine, request, done: dict) -> dict:
    """One request run to its mp4, and where its time went, stage by stage, from the engine's batches."""
    import time
    from collections import defaultdict

    batches: dict[str, list[float]] = defaultdict(list)

    def heard_batch(stepper: str, sessions: list, seconds: float) -> None:
        batches[stepper].append(seconds)

    engine.on_batch.append(heard_batch)
    events, first, t0 = [], [], time.perf_counter()

    def heard(e) -> None:
        events.append(e)
        if e[0] == "output" and not first:
            first.append(time.perf_counter() - t0)

    try:
        request.open(engine, on_event=heard)
        while engine.step():
            pass
    finally:
        engine.on_batch.remove(heard_batch)
    total = time.perf_counter() - t0
    if any(e[0] == "failed" for e in events) or not first:
        raise RuntimeError(events[-1][2] if events else "no output")
    cv = request.canvas
    steps = batches.get("h3") or batches.get("h3_ref")
    done["mp4"] = b"".join(e[5][1] for e in events if e[0] == "output")
    return {
        "frames": cv.frames,
        "seconds": round(cv.seconds, 3),
        "size": f"{cv.width}x{cv.height}",
        "prompt_tokens": len(request.prompts["encoder"][1]),
        "vision_s": round(sum(batches["vision"]), 2),
        "encoder_s": round(sum(batches["encoder"]), 2),
        "steps": len(steps),
        "step_s": round(sum(steps[1:]) / max(1, len(steps) - 1), 3),
        "first_step_s": round(steps[0], 2),
        "conditioner_s": round(sum(batches["conditioner"]), 2),
        "decoder_s": round(sum(batches["decoder"]), 2),
        "first_bytes_s": round(first[0], 1),
        "prompt_to_mp4_s": round(total, 1),
    }


#: Whichever are free first, of the cards that hold a leader's share (the encoder and a whole transformer).
TASK_GPUS = ["H200:4", "B200:4", "B200:2", "H200:2", "H200"]


@app.function(gpu=TASK_GPUS, **GENERATE)
def tasks4(
    prompt: str,
    keyframes: list[bytes],
    picture: bytes,
    ref_prompt: str,
    sound: bytes,
    which: str = "fl2va,ref2va",
    steps: int = 50,
    ref_steps: int = 0,
) -> dict:
    """The tasks `which` names, on what cards are free, one container: fl2va between two keyframes and t2va-15s,
    the longest t2va, on `transformer`, at `steps`; then ref2va from a picture and a sound on `transformer_ref`,
    at `ref_steps` (`steps` unless said).  Every number and every mp4."""
    import argparse
    import io
    import json
    import subprocess
    import sys
    import time
    import traceback

    import numpy as np
    import torch
    from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3AudioReference, MiniMaxH3ImageReference
    from PIL import Image

    from trio_engine import assembly
    from trio_engine.models import h3

    gpus = (
        subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, check=True
        )
        .stdout.strip()
        .splitlines()
    )
    model = _snapshot()
    # An H200's arena at 0.9 of it, as every run before; a B200's at what the leader's share takes, the rest to
    # the activations.
    memory = "125G" if "B200" in gpus[0] else "0.9"
    which, ref_steps = which.split(","), ref_steps or steps

    def args(steps: int) -> argparse.Namespace:
        return argparse.Namespace(
            model=model,
            device=",".join(f"cuda:{i}" for i in range(len(gpus))),
            memory=memory,
            steps=steps,
            seconds=None,
            frames=124,
            height=None,
            width=None,
        )

    g = h3.Geometry.load(model)
    requests, largest = h3.Requests(model, g.largest()), g.largest()
    results, files = {"gpus": gpus, "steps": steps}, {}
    out = Path(HF) / "cesium" / "tasks"
    out.mkdir(parents=True, exist_ok=True)

    def keep(name: str, what) -> None:  # every result as it is made, in the Volume too
        if isinstance(what, bytes):
            files[name] = what
            (out / name).write_bytes(what)
        (out / "tasks.json").write_text(json.dumps(results, indent=1))
        hf_cache.commit()

    def video(name: str, engine, request) -> None:
        print(
            f"--- {name}: {request.canvas.frames} frames at {request.canvas.width}x{request.canvas.height}",
            file=sys.stderr,
        )
        try:
            done = {}
            results[name] = _video(engine, request, done)
            keep(f"{name}.mp4", done["mp4"])
        except Exception as e:  # noqa: BLE001  (record it, and go on to the next)
            traceback.print_exc()
            results[name] = {"error": f"{type(e).__name__}: {e}"}
        print(f"{name}: {results[name]}", file=sys.stderr)
        keep("tasks.json", None)

    if {"fl2va", "t2va-15s"} & set(which):  # one engine on `transformer`, with the vision tower if fl2va needs it
        first, last = (Image.open(io.BytesIO(k)) for k in keyframes)
        t0 = time.perf_counter()
        with assembly.h3_engine(args(steps), g.canvas(), keyframes="fl2va" in which, largest=largest) as (engine, _):
            results["load_s"] = round(time.perf_counter() - t0, 1)
            if "fl2va" in which:
                video("fl2va", engine, requests.make(prompt, 0, image=first, last_image=last))
            if "t2va-15s" in which:  # the longest video's activations beside a whole transformer
                video("t2va-15s", engine, requests.make(prompt, 0, seconds=15))
    if "ref2va" in which:
        t0 = time.perf_counter()
        with assembly.h3_engine(args(ref_steps), g.canvas(), ref2va=True, largest=largest) as (engine, _):
            results["ref2va_load_s"], results["ref2va_steps"] = round(time.perf_counter() - t0, 1), ref_steps
            wave = torch.from_numpy(np.frombuffer(sound, dtype=np.float32).reshape(2, -1).copy())
            refs = [
                MiniMaxH3ImageReference(image=Image.open(io.BytesIO(picture))),
                MiniMaxH3AudioReference(audio=wave, sample_rate=32000),
            ]
            video("ref2va", engine, requests.make(ref_prompt, 0, references=refs))
    print(json.dumps(results, indent=1))
    return {"tasks.json": json.dumps(results, indent=1).encode(), **files}


def _draws(engine, request) -> tuple[dict, dict[str, bytes]]:
    """One session run to its end, a draw or several: per draw (its output stream) when its first bytes and its
    last were out and its mp4; per stepper what its batches took, as the engine reports them (`on_batch`)."""
    import time
    from collections import defaultdict

    batches: dict[str, list[float]] = defaultdict(list)
    took = lambda stepper, sessions, seconds: batches[stepper].append(seconds)  # noqa: E731
    engine.on_batch.append(took)
    chunks, first, last, failed, t0 = defaultdict(list), {}, {}, [], time.perf_counter()

    def heard(e) -> None:
        if e[0] == "output":
            first.setdefault(e[2], round(time.perf_counter() - t0, 2))
            last[e[2]] = round(time.perf_counter() - t0, 2)
            chunks[e[2]].append(e[5][1])
        elif e[0] == "failed":
            failed.append(str(e[2]))

    try:
        request.open(engine, on_event=heard)
        while engine.step():
            pass
    finally:
        engine.on_batch.remove(took)
    if failed or not chunks:
        raise RuntimeError(failed[0] if failed else "no output")
    stages = {
        name: {"batches": len(ts), "total_s": round(sum(ts), 3), "mean_s": round(sum(ts) / len(ts), 3)}
        for name, ts in batches.items()
    }
    report = {
        "prompt_to_last_mp4_s": round(time.perf_counter() - t0, 2),
        "stages": stages,
        "draws": {s: {"first_bytes_s": first[s], "out_s": last[s]} for s in sorted(chunks)},
    }
    return report, {s: b"".join(c) for s, c in chunks.items()}


class _Residuals:
    """How much FastH3's residual stream moves from one step to the next, the quantity Cache-DiT's DBCache gates on:
    after the first block, after the first four (its probe), and over the rest (the residual it would reuse), each
    the mean absolute change over the mean magnitude.  Watched from outside the model, by counting the in-place
    residual adds a forward makes (two a block); on one device, where the engine runs in this process.  A context:
    the transformer is as it was after it."""

    def __init__(self, transformer):
        self.t, self.prev, self.now, self.calls, self.steps = transformer, {}, {}, 0, []
        self.last = transformer.cfg.layers - 1

    def __enter__(self):
        add, forward = self.t.gated_add, self.t.forward

        def gated_add(x, *args):
            out = add(x, *args)
            self.calls += 1
            block = self.calls // 2 - 1
            if self.calls % 2 == 0 and block in (0, 3, self.last):
                self.now[block] = x.float().clone()
            return out

        def watched(*args, **kw):
            self.calls, self.now = 0, {}
            out = forward(*args, **kw)
            self.record()
            return out

        self.add = add
        self.t.gated_add, self.t.forward = gated_add, watched
        return self

    def __exit__(self, *_) -> None:
        self.t.gated_add = self.add
        del self.t.forward  # the class's again

    def record(self) -> None:
        def rel(a, b) -> float:
            return round(((a - b).abs().mean() / b.abs().mean()).item(), 4)

        if self.prev:
            n, p = self.now, self.prev
            self.steps.append(
                {
                    "after_block_1": rel(n[0], p[0]),
                    "after_block_4": rel(n[3], p[3]),
                    "residual_of_the_rest": rel(n[self.last] - n[3], p[self.last] - p[3]),
                }
            )
        self.prev = self.now


@app.function(gpu="B200", **{**GENERATE, "timeout": 600})
def fasth3_b200(prompt: str, draws: int = 4) -> dict:
    """FastH3 on one B200, the student's own weights: a video alone (and how its residual stream moves between
    steps), then `draws` of the one prompt in one request.  Every number, every mp4, kept as made."""
    import argparse
    import json
    import time

    from trio_engine import assembly
    from trio_engine.models import h3

    model, out = _snapshot(), Path(HF) / "cesium" / "fasth3"
    out.mkdir(parents=True, exist_ok=True)
    a = argparse.Namespace(
        model=model,
        device="cuda:0",
        memory="140G",
        steps=50,
        seconds=None,
        frames=124,
        height=None,
        width=None,
        fasth3=_fasth3(),
        variant="dense-datafree",
        student=_whole(),
    )
    results: dict = {}
    files: dict[str, bytes] = {}

    def keep(name: str | None = None, data: bytes | None = None) -> None:
        if name is not None:
            files[name] = data
            (out / name).write_bytes(data)
        (out / "fasth3.json").write_text(json.dumps(results, indent=1))
        hf_cache.commit()

    g = h3.Geometry.load(model)
    t0 = time.perf_counter()
    with assembly.h3_engine(a, g.canvas()) as (engine, steppers):
        results["load_s"] = round(time.perf_counter() - t0, 1)
        requests = h3.Requests(model)
        with _Residuals(steppers[1]) as watch:  # watched once, then timed unwatched
            _draws(engine, requests.make(prompt, 0))
        results["residuals"] = watch.steps
        report, mp4s = _draws(engine, requests.make(prompt, 0))
        results["alone"] = report
        keep("alone.mp4", mp4s["decoder.av"])
        report, mp4s = _draws(engine, requests.make(prompt, 1, draws=draws))
        results[f"draws{draws}"] = report
        for name, data in mp4s.items():
            keep(f"draw-{name.split('.')[1]}.mp4", data)
        keep()
    print(json.dumps(results, indent=1))
    return {"fasth3.json": json.dumps(results, indent=1).encode(), **files}


@app.function(gpu="B200", **{**GENERATE, "timeout": 600})
def probe_decoder() -> dict:
    """Where a clip's decode goes on a B200, the video VAE alone: diffusers' loop tile by tile, ours a row of tiles
    a batch under each attention backend diffusers can dispatch to, the kernels of the batched one, and x264 on
    a clip's frames on this machine's CPU."""
    import time

    import numpy as np
    import torch
    from diffusers import AutoencoderKLMiniMaxH3

    from trio_engine import video
    from trio_engine.group import Group
    from trio_engine.models import h3

    vae = AutoencoderKLMiniMaxH3.from_pretrained(Path(_snapshot()) / "vae", torch_dtype=torch.bfloat16).cuda().eval()
    n = vae.tokens_chunk_size + vae.token_overlap
    z = torch.randn(1, 24, n, 48, 84, device="cuda", dtype=torch.bfloat16)
    original = vae._decode_clip

    def timed(fn, reps: int = 3) -> float:
        fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
        return round((time.perf_counter() - t0) / reps, 4)

    out: dict = {}
    with torch.inference_mode():
        want = original(z).float()
        out["diffusers_tile_by_tile"] = timed(lambda: original(z))
        h3.tiled(vae, Group())
        out["rows"] = timed(lambda: vae._decode_clip(z))
        h3.fuse(vae, torch.device("cuda"))
        got = vae._decode_clip(z).float()
        out["rows_fused"] = timed(lambda: vae._decode_clip(z))
        out["fused_vs_diffusers"] = {
            "mean_abs": round((got - want).abs().mean().item(), 6),
            "max_abs": round((got - want).abs().max().item(), 4),
            "scale": round(want.abs().mean().item(), 4),
        }
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            vae._decode_clip(z)
            torch.cuda.synchronize()
        table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=14, max_name_column_width=70)
        print(table)
        out["profile"] = table
        frames = np.random.randint(0, 255, (17, 768, 1344, 3), dtype=np.uint8)
        w = video.Writer(1344, 768, 24, np.zeros((2, 32000 * 5), np.float32), 32000, gop=24)
        t0 = time.perf_counter()
        w.frames(frames)
        out["x264_clip_s"] = round(time.perf_counter() - t0, 3)
    print({k: v for k, v in out.items() if k != "profile"})
    return out


def _timed(fn, reps: int = 3) -> float:
    import time

    import torch

    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return round((time.perf_counter() - t0) / reps, 4)


def _step_profile(t, cv) -> dict:
    """One forward of a bound H3 over a 5 s 1344x768 video and a 207-token prompt: its time, kernel by kernel and
    by kind; and attention alone at that sequence, under the attention it selected and each SDPA backend, with
    how far each is from cuDNN's."""
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from trio_engine.group import Group
    from trio_engine.models import h3
    from trio_engine.worker import KINDS

    out: dict = {"attention_kernel": f"{t.full_attention.__module__}.{t.full_attention.__name__}"}
    layout = t.ready(h3.Layout.t2va(207, cv, Group()))
    text = torch.randn(207, t.cfg.text_dim, device="cuda", dtype=torch.bfloat16)
    video = torch.randn(cv.video_rows, cv.row_width, device="cuda")
    audio = torch.randn(cv.audio_rows, cv.audio_channels, device="cuda")
    times = torch.tensor([0.08, 0.25], device="cuda")

    def forward():
        return t.forward(text, video, audio, times, layout)

    with torch.inference_mode():
        out["forward_s"] = _timed(forward)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            forward()
            torch.cuda.synchronize()
        kernels = [
            (e.key, getattr(e, "device_time_total", 0) or e.cuda_time_total)
            for e in prof.key_averages()
            if e.device_type == torch.autograd.DeviceType.CUDA
        ]
        kinds: dict[str, float] = {}
        for name, us in kernels:
            kind = next((k for k, words in KINDS if any(w in name.lower() for w in words)), "other")
            kinds[kind] = round(kinds.get(kind, 0.0) + us / 1e6, 4)
        out["kinds_s"] = dict(sorted(kinds.items(), key=lambda kv: -kv[1]))
        out["top"] = [f"{us / 1e3:8.1f} ms  {name[:100]}" for name, us in sorted(kernels, key=lambda k: -k[1])[:10]]
        S, H, D = layout.sizes[0], t.cfg.heads, t.cfg.head_dim
        q, k, v = (torch.randn(S, H, D, device="cuda", dtype=torch.bfloat16) for _ in range(3))
        flops = 4 * S * S * H * D
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            want = F.scaled_dot_product_attention(*(x.transpose(0, 1)[None] for x in (q, k, v)))[0].transpose(0, 1)
            s = _timed(lambda: F.scaled_dot_product_attention(*(x.transpose(0, 1)[None] for x in (q, k, v))))
        out["attention_cudnn"] = {"s": s, "tflops": round(flops / s / 1e12)}
        got = t.full_attention(q, k, v)
        s = _timed(lambda: t.full_attention(q, k, v))
        out["attention_selected"] = {
            "s": s,
            "tflops": round(flops / s / 1e12),
            "mean_abs_vs_cudnn": round((got.float() - want.float()).abs().mean().item(), 6),
        }
        q = k = v = want = got = None  # room for the GEMM's 2 GiB out, beside the layouts' native slots
        torch.cuda.empty_cache()
        a, w = torch.randn(S, t.cfg.hidden, device="cuda", dtype=torch.bfloat16), t.w["0.ff1"]
        s = _timed(lambda: F.linear(a, w))
        out["gemm_ff1"] = {"s": s, "tflops": round(2 * S * w.shape[0] * w.shape[1] / s / 1e12)}
    out["S"] = S
    return out


@app.function(gpu="B200", **{**GENERATE, "timeout": 420})
def probe_step() -> dict:
    """Where one FastH3 step goes on one B200: the transformer alone (the student's weights), `_step_profile`."""
    import time

    from trio_engine.engine import Engine, chunk_for
    from trio_engine.models import h3

    model = _snapshot()
    cv = h3.Geometry.load(model).canvas()
    t = h3.H3(model, cv, student=h3.Student.load(_fasth3(), whole=_whole()))
    engine = Engine(START, "cuda:0", memory=90 << 30, chunk_bytes=chunk_for([t]))
    t0 = time.perf_counter()
    engine.add(t)
    out = {"bind_s": round(time.perf_counter() - t0, 1), **_step_profile(t, cv)}
    print(out)
    return out


def _frames_apart(a: bytes, b: bytes) -> dict:
    """Two mp4s of the same seed, frame for frame: the mean absolute difference (of 255) and the PSNR."""
    import io

    import av
    import numpy as np

    def frames(mp4: bytes) -> np.ndarray:
        with av.open(io.BytesIO(mp4)) as box:
            return np.stack([f.to_ndarray(format="rgb24") for f in box.decode(video=0)]).astype(np.float32)

    x, y = frames(a), frames(b)
    mse = float(((x - y) ** 2).mean())
    return {"mean_abs": round(float(np.abs(x - y).mean()), 3), "psnr_db": round(10 * np.log10(255**2 / mse), 2)}


@app.function(gpu="B200", **{**GENERATE, "timeout": 600})
def single_b200(prompt: str, fp8: bool = False, vsa: bool = False, fp4: bool = False) -> dict:
    """One FastH3 draft at a time on one B200, as a viewer waits for it: the whole pipeline, warmed once and then
    timed (when its first bytes and its last were out); then `_step_profile` of its transformer as it is bound.
    With `fp8`, the same seed twice, the GEMMs in bfloat16 and then in float8: how much faster, and how far.
    With `vsa`, the student trained with video sparse attention, attending so.  With `fp4`, float8 and then the
    MLP's GEMMs in NVFP4 in place of bfloat16 and float8."""
    import argparse
    import json
    import time

    from trio_engine import assembly
    from trio_engine.models import h3

    model, out = _snapshot(), Path(HF) / "cesium" / ("fasth3-single-vsa" if vsa else "fasth3-single")
    out.mkdir(parents=True, exist_ok=True)
    a = argparse.Namespace(
        model=model,
        device="cuda:0",
        memory="140G",
        steps=50,
        seconds=None,
        frames=124,
        height=None,
        width=None,
        fasth3=_fasth3(),
        variant="vsa-datafree" if vsa else "dense-datafree",
        student=_whole(vsa),
        fp8=fp8 or fp4,
        fp4=fp4,
    )
    results: dict = {"fp8": fp8, "vsa": vsa}
    files: dict[str, bytes] = {}
    g = h3.Geometry.load(model)

    def keep() -> None:
        (out / "single.json").write_text(json.dumps(results, indent=1))
        hf_cache.commit()

    if fp8 or fp4:  # the one-pass quantizers against the references, on this card, before anything is timed
        _pytest(
            "tests/kernels/test_kernels.py", "-k", "tile or mx or fp8 or fp4 or nvfp4 or top_k or residual or native"
        )
        import torch

        from trio_engine.kernels import dit, reference

        x = torch.randn(4096, 14336, device="cuda", dtype=torch.bfloat16) * 3
        (q, scale), (q_ref, scale_ref) = dit.quantize_rows(x), reference.quantize_rows(x)
        results["quantize_rows_exact"] = bool(
            torch.equal(scale, scale_ref) and torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
        )
    t0 = time.perf_counter()
    with assembly.h3_engine(a, g.canvas()) as (engine, steppers):
        results["load_s"] = round(time.perf_counter() - t0, 1)
        t, requests = steppers[1], h3.Requests(model)
        results["native"] = bool(getattr(t, "native", False))
        _draws(engine, requests.make(prompt, 0))  # once, as every later one
        modes = (
            (("fp8", True, False), ("fp4", True, True))
            if fp4
            else (("bf16", False, False), ("fp8", True, False))
            if fp8
            else (("bf16", False, False),)
        )
        for name, eight, four in modes:
            t.fp8, t.fp4 = eight, four
            report, mp4s = _draws(engine, requests.make(prompt, 1))
            results[name] = report
            files[f"{name}.mp4"] = mp4s["decoder.av"]
            (out / f"{name}.mp4").write_bytes(mp4s["decoder.av"])
            print(f"{name}: {json.dumps(report)}")
            keep()
            results[f"step_{name}"] = _step_profile(t, g.canvas())
            keep()
        if fp4:
            results["fp4_vs_fp8"] = _frames_apart(files["fp8.mp4"], files["fp4.mp4"])
        elif fp8:
            results["fp8_vs_bf16"] = _frames_apart(files["bf16.mp4"], files["fp8.mp4"])
        if vsa:  # how alike neighbouring query tiles pick, in a real request: their picks' union, of 2 x keep
            results["pair_union"] = _pair_union(engine, requests.make(prompt, 2), t)
        keep()
    print(json.dumps(results, indent=1))
    return {"single.json": json.dumps(results, indent=1).encode(), **files}


def _pair_union(engine, request, t) -> dict:
    """One request with VSA's picks watched: for each pair of neighbouring video query tiles, how many tiles
    their picks are between them (of 2 x keep), averaged over heads and pairs, a value a layer of each step."""
    import torch

    seen, real = [], t.tile_topk

    def watched(*args):
        top = real(*args)
        even = top[:, : top.shape[1] // 2 * 2]
        ids = torch.cat([even[:, 0::2], even[:, 1::2]], -1).sort(-1).values
        seen.append((ids.shape[-1] - (ids[..., 1:] == ids[..., :-1]).sum(-1)).float().mean().item())
        return top

    t.tile_topk = watched
    try:
        _draws(engine, request)
    finally:
        t.tile_topk = real
    layers = t.cfg.layers
    steps = [seen[i : i + layers] for i in range(0, len(seen), layers)]
    return {
        "of": 2 * top_keep(t),
        "mean": round(sum(seen) / len(seen), 1),
        "min": round(min(seen), 1),
        "max": round(max(seen), 1),
        "steps": [round(sum(x) / len(x), 1) for x in steps],
    }


def top_keep(t) -> int:
    from trio_engine.models import h3

    return t.ready(h3.Layout.t2va(207, t.canvas, t.seq)).tiled.keep


def _fp4(x):
    """x [m, k] as NVFP4 by torch ops (a check, not a kernel): E2M1 codes two a byte, an e4m3 scale a block of 16
    blocked for cuBLAS, and a float32 scale a tensor that puts the block scales within e4m3's range."""
    import torch

    m, k = x.shape
    g = (x.abs().amax().float() / (448.0 * 6.0)).clamp_min(1e-12)
    packed, scales = [], []
    for r0 in range(0, m, 8192):  # 8192 rows at a time: a multiple of the scales' 128-row tiles
        blocks = (x[r0 : r0 + 8192].float() / g).view(-1, k // 16, 16)
        s = (blocks.abs().amax(-1) / 6.0).clamp_min(1e-12).to(torch.float8_e4m3fn)
        y = blocks / s.float()[..., None]
        a, idx = y.abs(), torch.zeros(y.shape, dtype=torch.uint8, device=x.device)
        for t in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0):  # the nearest of E2M1's magnitudes, by their midpoints
            idx += (a > t).to(torch.uint8)
        code = (idx | ((y < 0).to(torch.uint8) << 3)).view(-1, k)
        packed.append((code[:, 0::2] | (code[:, 1::2] << 4)).contiguous())
        scales.append(s)
        del blocks, y, a, idx, code
    packed = torch.cat(packed).view(torch.float4_e2m1fn_x2)
    s = torch.cat(scales)
    rows, cols = s.shape
    nr, nc = -(-rows // 128), -(-cols // 4)
    pad = torch.zeros((nr * 128, nc * 4), dtype=torch.uint8, device=x.device)
    pad[:rows, :cols] = s.view(torch.uint8)
    blocked = pad.view(nr, 128, nc, 4).permute(0, 2, 1, 3).reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1)
    return packed, blocked.view(torch.float8_e4m3fn), g


@app.function(gpu="B200", **{**GENERATE, "timeout": 900})
def fp4_b200(prompt: str) -> dict:
    """What NVFP4 GEMMs (W4A4, a scale a block of 16) would do to FastH3's VSA student, before any kernel is written
    for them: the same seed with MXFP8 everywhere, with NVFP4 for the MLP's two GEMMs, and for all four; each
    forward against bfloat16's on one input, and each video against MXFP8's.  The NVFP4 activations are quantized
    by torch ops here, so the times are not NVFP4's."""
    import argparse
    import json

    import torch

    from trio_engine import assembly
    from trio_engine.group import Group
    from trio_engine.models import h3

    model = _snapshot()
    a = argparse.Namespace(
        model=model,
        device="cuda:0",
        memory="120G",
        steps=50,
        seconds=None,
        frames=124,
        height=None,
        width=None,
        fasth3=_fasth3(),
        variant="vsa-datafree",
        student=_whole(True),
        fp8=True,
    )
    g, results, files = h3.Geometry.load(model), {}, {}
    with assembly.h3_engine(a, g.canvas()) as (engine, steppers):
        t, requests = steppers[1], h3.Requests(model)
        cv = g.canvas()
        layout = t.ready(h3.Layout.t2va(207, cv, Group()))
        gen = torch.Generator(device="cuda").manual_seed(0)
        args = (
            torch.randn(207, t.cfg.text_dim, device="cuda", dtype=torch.bfloat16, generator=gen),
            torch.randn(cv.video_rows, cv.row_width, device="cuda", generator=gen),
            torch.randn(cv.audio_rows, cv.audio_channels, device="cuda", generator=gen),
            torch.tensor([0.08, 0.25], device="cuda"),
            layout,
        )
        linear, fused = t.linear, t.fused
        fp4 = {}

        def four(x, name, part=0, parts=1):
            if name in fp4 and not isinstance(x, tuple):
                xq, xs, xg = _fp4(x)
                wq, ws, wg = fp4[name]
                y = torch._scaled_mm(xq, wq.T, scale_a=xs, scale_b=ws, out_dtype=torch.bfloat16)
                return (y.float() * (xg * wg)).to(t.dtype)
            return linear(x, name, part, parts)

        t.linear, t.fused = four, (lambda name: name not in fp4 and fused(name))
        with torch.inference_mode():
            t.fp8 = False
            exact = t.forward(*args)
            t.fp8 = True
        _draws(engine, requests.make(prompt, 0))  # warm
        for mode, names in (("mx", ()), ("fp4_mlp", ("ff1", "ff2")), ("fp4_all", ("qkv", "o", "ff1", "ff2"))):
            for name in [n for n in fp4 if n not in {f"{i}.{n}" for i in range(t.cfg.layers) for n in names}]:
                del fp4[name]
            for i in range(t.cfg.layers):  # each NVFP4 copy in place of its MX one
                for n in names:
                    if f"{i}.{n}" not in fp4:
                        t.w8.pop(f"{i}.{n}", None)
                        torch.cuda.empty_cache()
                        fp4[f"{i}.{n}"] = _fp4(t.w[f"{i}.{n}"])
            with torch.inference_mode():
                got = t.forward(*args)
            report, mp4s = _draws(engine, requests.make(prompt, 1))
            files[f"{mode}.mp4"] = mp4s["decoder.av"]
            results[mode] = {
                "forward_vs_bf16": [round(((x - y).norm() / y.norm()).item(), 4) for x, y in zip(got, exact)],
                "video_vs_mx": _frames_apart(files["mx.mp4"], files[f"{mode}.mp4"]) if mode != "mx" else None,
            }
            print(mode, json.dumps(results[mode]))
    return {"fp4.json": json.dumps(results, indent=1).encode(), **files}


@app.local_entrypoint()
def fp4_check(prompt: str, out: str = "fasth3-fp4"):
    Path(out).mkdir(parents=True, exist_ok=True)
    for name, data in fp4_b200.remote(prompt).items():
        (Path(out) / name).write_bytes(data)
        print(f"{out}/{name}: {len(data) / 2**20:.1f} MiB")


@app.local_entrypoint()
def single(prompt: str, out: str = "fasth3-single", fp8: bool = False, vsa: bool = False, fp4: bool = False):
    """One FastH3 draft at a time on one B200 (with `fp8`, bfloat16 and float8 GEMMs side by side; with `vsa`, the
    sparse student) -> `out`/."""
    Path(out).mkdir(parents=True, exist_ok=True)
    for name, data in single_b200.remote(prompt, fp8, vsa, fp4).items():
        (Path(out) / name).write_bytes(data)
        print(f"{out}/{name}: {len(data) / 2**20:.1f} MiB")


@app.function(gpu="B200", image=image, timeout=600)
def probe_vsa() -> dict:
    """VSA's kernels on one B200, no weights: the GPU tests, then at a 5 s 1344x768 video's sequence (207 text and
    414 audio rows, 37 x 24 x 42 patches; 56 heads of 128) each part's time, and the fine pass's rate over the
    work it does.  Kept at 90%, and kept whole (every tile, so the fine pass is full attention: against
    FlashAttention-4, how close and how fast)."""
    import json

    import torch

    from trio_engine.kernels import select, sparse
    from trio_engine.models import vsa

    _pytest("tests/kernels/test_kernels.py", "-k", "tile")
    dev, H, D, out = torch.device("cuda:0"), 56, 128, {}
    for sparsity in (0.9, 0.0):
        t = vsa.Tiles.of([(0, 207), (207, 414)], (621, (37, 24, 42)), sparsity).to(dev)
        S = t.order.numel()
        q, k, v = (x[:, :, 0] for x in torch.randn(3, H, S, 1, D, device=dev, dtype=torch.bfloat16).unbind(0))
        gate = torch.randn(S, 4 * H * D, device=dev, dtype=torch.bfloat16)[:, 3 * H * D :].view(S, H, D)
        picks = {}

        def fine(q, k, v, starts, top, gate, compressed):
            picks.update(p=top, compressed=compressed)
            return sparse.tile_attention(q, k, v, starts, top, gate, compressed)

        r = {"S": S, "tiles": t.n, "prefix": t.prefix, "keep": t.keep}
        r["vsa_s"] = _timed(lambda: vsa.attention(q, k, v, gate, t, sparse.tile_means, fine), 10)
        r["means_s"] = _timed(lambda: sparse.tile_means((q, k, v), t.starts), 10)
        p, c = picks["p"], picks["compressed"]
        r["fine_s"] = _timed(lambda: sparse.tile_attention(q, k, v, t.starts, p, gate, c), 10)
        sizes = t.starts.diff().long()
        P = sizes[: t.prefix].sum().item()
        work = H * P * S + (sizes[t.prefix :][None] * (P + sizes[p.long()].sum(-1))).sum().item()
        r["density"] = round(work / (H * S * S), 4)
        r["fine_tflops"] = round(4 * D * work / r["fine_s"] / 1e12)
        r["config"] = str(sparse._tile_attention_tma.best_config)
        if sparsity == 0.0:
            fa = select("full_attention", dev)
            qs, ks, vs = (x.transpose(0, 1) for x in (q, k, v))
            want, got = fa(qs, ks, vs), sparse.tile_attention(q, k, v, t.starts, p)
            r["vs_dense"] = {
                "mean_abs": round((got.float() - want.float()).abs().mean().item(), 6),
                "max_abs": round((got.float() - want.float()).abs().max().item(), 4),
            }
            r["dense_s"] = _timed(lambda: fa(qs, ks, vs), 5)
            r["dense_tflops"] = round(4 * D * H * S * S / r["dense_s"] / 1e12)
        out[str(sparsity)] = r
        print(sparsity, r)
    print(json.dumps(out, indent=1))
    return out


@app.local_entrypoint()
def vsa_probe():
    import json

    print(json.dumps(probe_vsa.remote(), indent=1))


@app.local_entrypoint()
def step_probe():
    import json

    print(json.dumps(probe_step.remote(), indent=1))


@app.local_entrypoint()
def decoder_probe():
    import json

    r = probe_decoder.remote()
    print(json.dumps({k: v for k, v in r.items() if k != "profile"}, indent=1))


@app.function(gpu="B200:4", **{**GENERATE, "timeout": 300})  # a cap on what it may cost
def fasth3_draws4(prompt: str, rounds: int = 2) -> dict:
    """Four FastH3 draws of one prompt on four B200s, side by side, a draw a card (`--split rows`): the prompt read
    once, each card a draw's four steps and its decode and mp4, nothing exchanged in a forward.  `rounds` times,
    the draws of round i of seeds 4 i + 1 to 4 i + 4.  Every number and mp4, kept as made."""
    import argparse
    import json
    import subprocess
    import time

    from trio_engine import assembly
    from trio_engine.models import h3

    gpus = (
        subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, check=True
        )
        .stdout.strip()
        .splitlines()
    )
    model, out = _snapshot(), Path(HF) / "cesium" / "fasth3-draws4"
    out.mkdir(parents=True, exist_ok=True)
    a = argparse.Namespace(
        model=model,
        device=",".join(f"cuda:{i}" for i in range(len(gpus))),
        memory="140G",
        steps=50,
        seconds=None,
        frames=124,
        height=None,
        width=None,
        fasth3=_fasth3(),
        variant="dense-datafree",
        student=_whole(),
        split="rows",
    )
    results: dict = {"gpus": gpus}
    files: dict[str, bytes] = {}

    def keep() -> None:
        (out / "draws4.json").write_text(json.dumps(results, indent=1))
        hf_cache.commit()

    g = h3.Geometry.load(model)
    t0 = time.perf_counter()
    with assembly.h3_engine(a, g.canvas()) as (engine, _):
        results["load_s"] = round(time.perf_counter() - t0, 1)
        keep()
        requests = h3.Requests(model)
        report, mp4s = _draws(engine, requests.make(prompt, 0))  # a video alone: one card of the four
        results["alone"] = report
        files["alone.mp4"] = mp4s["decoder.av"]
        keep()
        print(f"alone: {json.dumps(report)}")
        for i in range(rounds):
            report, mp4s = _draws(engine, requests.make(prompt, 4 * i + 1, draws=4))
            results[f"round{i}"] = report
            for name, data in mp4s.items():
                files[f"round{i}-draw{name.split('.')[1]}.mp4"] = data
                (out / f"round{i}-draw{name.split('.')[1]}.mp4").write_bytes(data)
            keep()
            print(f"round {i}: {json.dumps(report)}")
    return {"draws4.json": json.dumps(results, indent=1).encode(), **files}


@app.local_entrypoint()
def fasth3_four(prompt: str, rounds: int = 2, out: str = "fasth3-draws4"):
    """Four FastH3 draws of one prompt on four B200s, a draw a card -> `out`/."""
    Path(out).mkdir(parents=True, exist_ok=True)
    for name, data in fasth3_draws4.remote(prompt, rounds).items():
        (Path(out) / name).write_bytes(data)
        print(f"{out}/{name}: {len(data) / 2**20:.1f} MiB")


@app.local_entrypoint()
def fasth3(prompt: str, draws: int = 4, out: str = "fasth3"):
    """FastH3 on one B200: a video alone, then `draws` of the one prompt -> `out`/."""
    Path(out).mkdir(parents=True, exist_ok=True)
    for name, data in fasth3_b200.remote(prompt, draws).items():
        (Path(out) / name).write_bytes(data)
        print(f"{out}/{name}: {len(data) / 2**20:.1f} MiB")


#: Four cards, or two B200s: what holds a leader's share beside 15 seconds' activations.
MIXED_GPUS = ["H200:4", "B200:4", "B200:2"]


@app.function(gpu=MIXED_GPUS, **{**GENERATE, "timeout": 390})  # a cap on what it may cost
def mixed4(prompt: str, steps: int) -> dict:
    """On one engine, at `steps` steps: bench/h3/mixed.py (a 10 s video and two of 5 s behind it, one at a time,
    then by deadline), then 15 seconds of t2va, MiniMax-H3's longest.  Every number, kept as it is made."""
    import json
    import subprocess
    import sys
    import time
    import traceback

    sys.path.insert(0, "/root/trio/bench/h3")
    import mixed

    from trio_engine import assembly
    from trio_engine.models import h3

    gpus = (
        subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, check=True
        )
        .stdout.strip()
        .splitlines()
    )
    model, out = _snapshot(), Path(HF) / "cesium" / "mixed"
    a = mixed.args(
        [
            model,
            "--prompt",
            prompt,
            "--steps",
            str(steps),
            "--out",
            str(out),
            "--device",
            ",".join(f"cuda:{i}" for i in range(len(gpus))),
            "--memory",
            "125G" if "B200" in gpus[0] else "0.9",
        ]
    )
    g = h3.Geometry.load(model)
    results: dict = {"gpus": gpus, "steps": steps}

    def keep() -> None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "mixed.json").write_text(json.dumps(results, indent=1))
        hf_cache.commit()

    t0 = time.perf_counter()
    with assembly.h3_engine(a, g.canvas(g.frames(a.short), a.height, a.width), largest=g.largest()) as (engine, _):
        results["load_s"] = round(time.perf_counter() - t0, 1)
        results.update(mixed.bench(engine, h3.Requests(model, g.largest()), a, out))
        keep()
        try:  # the longest video's activations beside a whole transformer: if they do not fit, say so
            done = {}
            results["t2va-15s"] = _video(engine, h3.Requests(model, g.largest()).make(prompt, 0, seconds=15), done)
            (out / "t2va-15s.mp4").write_bytes(done["mp4"])
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            results["t2va-15s"] = {"error": f"{type(e).__name__}: {e}"}
        print(f"t2va-15s: {results['t2va-15s']}", file=sys.stderr)
        keep()
    return {
        "mixed.json": json.dumps(results, indent=1).encode(),
        **{
            f"{d.name}-{f.name}" if d != out else f.name: f.read_bytes()
            for d in (out, out / "one-at-a-time", out / "deadlines")
            if d.exists()
            for f in d.glob("*.mp4")
        },
    }


@app.local_entrypoint()
def mixed(prompt: str, steps: int = 6, out: str = "bench/results/h3/mixed"):
    """Short videos behind a long one, one at a time and by deadline, then 15 s of t2va, at `steps` steps."""
    Path(out).mkdir(parents=True, exist_ok=True)
    for name, data in mixed4.remote(prompt, steps).items():
        (Path(out) / name).write_bytes(data)
        print(f"{out}/{name}: {len(data) / 2**20:.1f} MiB")


@app.local_entrypoint()
def tasks(
    video: str = "h3-final.mp4",
    out: str = "bench/results/h3/tasks",
    which: str = "fl2va,ref2va",
    steps: int = 50,
    ref_steps: int = 0,
    gpu: str = "",
    timeout: int = 0,
):
    """The tasks `which` names (fl2va, t2va-15s, ref2va) on what cards are free, or on `gpu` alone within
    `timeout` seconds, conditioned on `video`: its first and last frames are the keyframes, its middle frame the
    picture, its sound the sound."""
    import io

    import av
    import numpy as np
    from PIL import Image

    prompt = (ROOT / "bench" / "h3" / "violinist.txt").read_text().strip()
    with av.open(video) as box:
        frames = [f.to_ndarray(format="rgb24") for f in box.decode(video=0)]
    with av.open(video) as box:
        wave = np.concatenate([f.to_ndarray() for f in box.decode(audio=0)], axis=-1).astype(np.float32)

    def png(rgb) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, "PNG")
        return buf.getvalue()

    ref_prompt = (
        "The man in Picture 1 keeps playing his violin under the lamp of the same rain-wet street at "
        "night, the melody of Audio 1 rising as the camera circles him slowly."
    )
    run = tasks4.with_options(gpu=gpu, timeout=timeout or 3600) if gpu else tasks4
    files = run.remote(
        prompt,
        [png(frames[0]), png(frames[-1])],
        png(frames[len(frames) // 2]),
        ref_prompt,
        wave[:2, : 32000 * 4].tobytes(),
        which,
        steps,
        ref_steps,
    )
    Path(out).mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (Path(out) / name).write_bytes(data)
        print(f"{out}/{name}: {len(data) / 2**20:.1f} MiB")


@app.local_entrypoint()
def urgent(prompt: str, after: float = 15.0, within: float = 90.0, out: str = "urgent", profile: str = ""):
    """A video alone, then a long one and an urgent one `after` seconds behind it, on four H200s -> `out`/."""
    Path(out).mkdir(parents=True, exist_ok=True)
    for name, data in urgent4.remote(prompt, after, within, profile).items():
        (Path(out) / name).write_bytes(data)
        print(f"{out}/{name}: {len(data) / 2**20:.1f} MiB")


@app.local_entrypoint()
def main(
    prompt: str,
    frames: int = 124,
    height: int = 768,
    width: int = 1344,
    steps: int = 50,
    seed: int = 0,
    gpus: int = 1,
    out: str = "h3.mp4",
    profile: str = "",
):
    """`profile`: "h3:3" times the fourth step kernel by kernel on each device (TRIO_PROFILE)."""
    run = {1: generate, 4: generate4}[gpus]
    mp4 = run.remote(prompt, frames, height, width, steps, seed, profile)
    Path(out).write_bytes(mp4)
    print(f"{out}: {len(mp4) / 2**20:.1f} MiB")
