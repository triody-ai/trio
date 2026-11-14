"""What a user does, on real GPUs: `cesium serve <model>` with nothing else, then the example for that model.

    modal run scripts/modal_serve.py                      # every case, on two H100s
    modal run scripts/modal_serve.py --only qwen3-omni    # one of them

For each case the server is started as the docs say to start it (no --pipeline, no --device, no memory), as a
process of its own; what it said it is serving and on what is read from its first line, and checked; when it
answers /health the example from examples/ is run against it and what it wrote is looked at, and the playground
is started against it as a user starts it.  A case passes when the checkpoint was told for what it is, the
devices taken are the ones its row spreads over, the playground gave its page and reached the server, and the
example got an answer of the right kind.  The ready message of each is printed, as its user would see it.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
HF = "/root/.cache/huggingface"
REPO = "/root/cesium"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "build-essential", "git", "libopus-dev")
    .run_commands("curl https://sh.rustup.rs -sSf | sh -s -- -y --profile minimal")
    .env(
        {"PATH": "/root/.cargo/bin:/usr/local/bin:/usr/bin:/bin", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    )
    .pip_install(
        "torch==2.9.1",
        "numpy",
        "safetensors>=0.4",
        "tokenizers",
        "huggingface_hub",
        "jinja2",
        "pillow",
        "starlette",
        "uvicorn[standard]",
        "maturin>=1.7,<2",
        "snac",
        "sentencepiece",
        "sphn",
        "einops",
        "openai",
        "websockets",
        "httpx",
    )
    .pip_install("moshi==0.2.13", extra_options="--no-deps")  # its pins are older than the rest takes
    .add_local_file(ROOT / "pyproject.toml", f"{REPO}/pyproject.toml", copy=True)
    .add_local_file(ROOT / "Cargo.toml", f"{REPO}/Cargo.toml", copy=True)
    .add_local_file(ROOT / "Cargo.lock", f"{REPO}/Cargo.lock", copy=True)
    .add_local_file(ROOT / "README.md", f"{REPO}/README.md", copy=True)
    .add_local_file(ROOT / "LICENSE", f"{REPO}/LICENSE", copy=True)
    .add_local_dir(ROOT / "core", f"{REPO}/core", copy=True, ignore=["**/target/**"])
    .add_local_dir(ROOT / "python", f"{REPO}/python", copy=True, ignore=["**/__pycache__", "**/*.so"])
    .add_local_dir(ROOT / "examples", f"{REPO}/examples", copy=True)
    .add_local_dir(ROOT / "playground", f"{REPO}/playground", copy=True)
    .run_commands(f"cd {REPO} && pip install --no-build-isolation --no-deps -e .")
)

app = modal.App("cesium-serve", image=image)
volumes = {
    HF: modal.Volume.from_name("cesium-hf-cache", create_if_missing=True),
    "/vol": modal.Volume.from_name("hf-models", create_if_missing=True),
}

#: A case: the model as a user names it, the pipeline it is to be told for, the devices it is to take on two GPUs,
#: the example and its arguments, and the file the example writes (None: it prints).
CASES = {
    "llm": ("Qwen/Qwen2.5-0.5B-Instruct", "llm", "cuda", ["chat.py", "In one sentence, what is a page table?"], None),
    "dit": (f"{HF}/omni/dit-xl-2-256", "dit", "cuda", ["image.py", "207", "--out", "/tmp/out.png"], "/tmp/out.png"),
    "orpheus": (
        "unsloth/orpheus-3b-0.1-ft",
        "orpheus",
        "cuda",
        ["speech.py", "The lighthouse keeper found a bottle on the rocks.", "--out", "/tmp/out.wav"],
        "/tmp/out.wav",
    ),
    "personaplex": (
        "/vol/personaplex-7b-v1",
        "personaplex",
        "cuda",
        ["realtime.py", "/tmp/caller.wav", "--out", "/tmp/out.wav"],
        "/tmp/out.wav",
    ),
    "qwen3-omni": (
        "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        "qwen3-omni",
        "cuda:0,cuda:1",
        ["spoken_chat.py", "In one sentence, what is a page table?", "--out", "/tmp/out.wav"],
        "/tmp/out.wav",
    ),
}


def caller(path: str, seconds: float = 6.0) -> None:
    """Something for a call to hear: a few seconds of a voice-like tone and then quiet, mono PCM16 at 24 kHz."""
    import math
    import struct
    import wave

    rate = 24000
    with wave.open(path, "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", "NONE"))
        f.writeframes(
            b"".join(
                struct.pack("<h", int(6000 * math.sin(2 * math.pi * 180 * i / rate) * (i < 2 * rate)))
                for i in range(int(seconds * rate))
            )
        )


def played() -> bool:
    """The playground, started as its user starts it against the server that is up: its page comes, and what
    the page asks first reaches the server through it."""
    import subprocess
    import time

    import httpx

    playground = subprocess.Popen(["python", "playground/app.py", "--api-base", "http://localhost:8000"], cwd=REPO)
    try:
        for _ in range(50):
            try:
                page = httpx.get("http://localhost:7860/", timeout=10)
                break
            except httpx.TransportError:
                time.sleep(0.2)
        else:
            return False
        models = httpx.get("http://localhost:7860/v1/models", timeout=10)
        return page.status_code == 200 and "<html" in page.text and models.status_code == 200
    finally:
        playground.terminate()
        playground.wait()


def seconds_of(path: str) -> float:
    import wave

    with wave.open(path) as f:
        return f.getnframes() / f.getframerate()


@app.function(gpu="H100:2", cpu=8, timeout=3 * 3600, volumes=volumes)
def serve(names: list[str]) -> list[dict]:
    import os
    import signal
    import subprocess
    import time

    import httpx

    out = []
    for name in names:
        model, pipeline, devices, example, wrote = CASES[name]
        result = {"case": name, "model": model, "ok": False}
        out.append(result)
        if model.startswith("/") and not Path(model).is_dir():
            result["skipped"] = f"{model} is not in the volume"
            continue
        if wrote:
            Path(wrote).unlink(missing_ok=True)
        caller("/tmp/caller.wav")
        log = open(f"/tmp/{name}.log", "w")
        t0 = time.perf_counter()
        server = subprocess.Popen(["cesium", "serve", model], stderr=log, stdout=log, cwd=REPO)
        try:
            while True:  # until it answers, or is gone
                if server.poll() is not None:
                    break
                try:
                    if httpx.get("http://localhost:8000/health", timeout=2).status_code == 200:
                        break
                except httpx.HTTPError:
                    time.sleep(2)
            said = Path(f"/tmp/{name}.log").read_text()
            first = next((line for line in said.splitlines() if line.startswith("cesium: ")), "")
            result.update(
                ready_s=round(time.perf_counter() - t0, 1),
                first=first,
                banner=said[said.find("\n  cesium ") : said.find("INFO:")].strip("\n") if "\n  cesium " in said else "",
            )
            if server.poll() is not None:
                result["error"] = said[-3000:]
                continue
            result["pipeline_ok"] = f" as {pipeline} on " in first
            result["devices_ok"] = f" on {devices} (" in first
            result["page_ok"] = played()
            t1 = time.perf_counter()
            run = subprocess.run(
                ["python", f"examples/{example[0]}", *example[1:]],
                cwd=REPO,
                capture_output=True,
                text=True,
                timeout=900,
            )
            result.update(
                example=" ".join(example),
                example_s=round(time.perf_counter() - t1, 1),
                exit=run.returncode,
                printed=(run.stdout + run.stderr)[-600:],
            )
            if wrote and Path(wrote).exists():
                result["wrote_bytes"] = os.path.getsize(wrote)
                if wrote.endswith(".wav"):
                    result["wrote_seconds"] = round(seconds_of(wrote), 2)
            answered = run.returncode == 0 and (
                result.get("wrote_bytes", 0) > 1000 if wrote else len(run.stdout.strip()) > 0
            )
            result["ok"] = bool(answered and result["pipeline_ok"] and result["devices_ok"] and result["page_ok"])
        finally:
            if server.poll() is None:
                server.send_signal(signal.SIGINT)
                try:
                    server.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    server.kill()
            log.close()
    for v in volumes.values():
        v.commit()
    return out


@app.local_entrypoint()
def main(only: str = "") -> None:
    names = [n for n in only.split(",") if n] or list(CASES)
    results = serve.remote(names)
    for r in results:
        print(f"\n===== {r['case']}: {'ok' if r['ok'] else 'skipped' if 'skipped' in r else 'FAILED'} =====")
        print(json.dumps({k: v for k, v in r.items() if k != "banner"}, indent=2, ensure_ascii=False))
        print(r.get("banner", ""))
    raise SystemExit(0 if all(r["ok"] or "skipped" in r for r in results) else 1)
