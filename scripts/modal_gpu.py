"""GPU checks on Modal: build the extension in the image, run the GPU test
suite, exercise each pipeline with real weights, report numbers.

    modal run scripts/modal_gpu.py                       # GPU tests
    modal run scripts/modal_gpu.py --gen                 # Qwen2.5-0.5B-Instruct, tokens/s
    modal run scripts/modal_gpu.py --speech              # Orpheus -> SNAC, first-audio latency
    modal run scripts/modal_gpu.py --image               # DiT-XL/2 class-conditional PNGs
    modal run scripts/modal_gpu.py --hear --model Qwen/Qwen2.5-Omni-3B   # speak, then hear it back
    modal run scripts/modal_gpu.py --see --model Qwen/Qwen2.5-Omni-3B    # a drawn picture in a message
    modal run scripts/modal_gpu.py --voices --model Qwen/Qwen2.5-Omni-3B # spoken answers at concurrency 1, 2, 4, 8
    modal run scripts/modal_gpu.py --gen --gpu H100 --model Qwen/Qwen3.8-27B
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
HF = "/root/.cache/huggingface"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "build-essential", "git")
    .run_commands("curl https://sh.rustup.rs -sSf | sh -s -- -y --profile minimal")
    .env({"PATH": "/root/.cargo/bin:/usr/local/bin:/usr/bin:/bin"})
    .pip_install("torch==2.8.0", "maturin>=1.7", "pytest", "transformers>=4.51", "httpx", "uvicorn", "snac")
    .pip_install("flash-linear-attention==0.5.2", "diffusers>=0.33")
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
GPUS = ["L4", "A10G", "A100-40GB"]  # whichever is free first
common = dict(timeout=3600, volumes={HF: hf_cache})


@app.function(gpu=GPUS, **common)
def tests(args: str) -> int:
    import subprocess

    return subprocess.call(["pytest", "-q", *args.split()], cwd="/root/omni")


@app.function(gpu=GPUS, **common)
def generate(model: str, prompt: str, max_new: int) -> None:
    import subprocess

    subprocess.call(["omni", "generate", model, "--prompt", prompt, "--chat", "--max-new", str(max_new)], cwd="/root/omni")
    hf_cache.commit()


def _serve(model: str, pipeline: str, memory: float = 0.9, **kw):
    """The server on a local socket, and an HTTP client on it.

    httpx's in-process ASGI transport buffers a streamed response whole,
    which would hide when the first audio arrives.
    """
    import threading
    import time

    import httpx
    import uvicorn
    from omni.server import Server, create_app

    server = Server(model, device="cuda", memory=memory, pipeline=pipeline, **kw)
    server.start()
    http = uvicorn.Server(uvicorn.Config(create_app(server), host="127.0.0.1", port=8000, log_level="warning"))
    threading.Thread(target=http.run, daemon=True).start()
    client = httpx.AsyncClient(base_url="http://127.0.0.1:8000", timeout=600)
    while not http.started:
        time.sleep(0.05)
    return server, client


@app.function(gpu="A100-40GB", **common)
async def speak(model: str, text: str) -> dict:
    """Orpheus through /v1/audio/speech: time to first audio chunk, real-time factor."""
    import time

    server, client = _serve(model, "orpheus")
    try:
        t0 = time.perf_counter()
        first = None
        chunks = []
        async with client.stream("POST", "/v1/audio/speech", json={"input": text, "response_format": "pcm"}) as r:
            async for chunk in r.aiter_bytes():
                if first is None:
                    first = time.perf_counter() - t0
                chunks.append(chunk)
        total = time.perf_counter() - t0
        pcm = b"".join(chunks)
        seconds = len(pcm) / 2 / 24000
        out = Path(HF) / "omni" / "orpheus-sample.pcm"
        out.write_bytes(pcm)
        await hf_cache.commit.aio()
        return {"first_audio_s": first, "total_s": total, "audio_s": seconds, "rtf": total / seconds if seconds else None,
                "text": text}
    finally:
        server.close()


@app.function(gpu=GPUS, **common)
async def draw(labels: list[int], steps: int) -> dict:
    """DiT-XL/2 through /v1/images/generations, one request per label."""
    import base64
    import time

    server, client = _serve(f"{HF}/omni/dit-xl-2-256", "dit", steps=steps)
    try:
        t0 = time.perf_counter()
        sizes = {}
        for label in labels:
            r = await client.post("/v1/images/generations", json={"prompt": label, "seed": 0})
            r.raise_for_status()
            png = base64.b64decode(r.json()["data"][0]["b64_json"])
            (Path(HF) / "omni" / f"dit-{label}.png").write_bytes(png)
            sizes[label] = len(png)
        await hf_cache.commit.aio()
        return {"seconds": time.perf_counter() - t0, "png_bytes": sizes, "steps": steps}
    finally:
        server.close()


@app.function(gpu=GPUS, **common)
async def listen(model: str) -> dict:
    """Qwen2.5-Omni: say a sentence, then hear the recording back; what the model makes of it is the check."""
    import base64
    import json
    import time

    import torch

    server, client = _serve(model, "qwen-omni", memory=0.8)  # the smallest of GPUS has 22 GB; graph pools live outside the arena
    said = "The quick brown fox jumps over the lazy dog, and the lighthouse keeper counted seven ships."
    try:
        r = await client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": f"Repeat this sentence exactly, and say nothing else: {said}"}],
            "modalities": ["text", "audio"], "audio": {"voice": "Chelsie", "format": "wav"}, "max_tokens": 64, "temperature": 0})
        r.raise_for_status()
        spoken = r.json()["choices"][0]["message"]["audio"]
        clip = {"type": "input_audio", "input_audio": {"data": spoken["data"], "format": "wav"}}
        t0 = time.perf_counter()
        r = await client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": [clip, {"type": "text", "text": "Transcribe the recording word for word."}]}],
            "max_tokens": 64, "temperature": 0})
        r.raise_for_status()
        heard = r.json()
        listen_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        first, transcript, pcm = None, "", 0
        async with client.stream("POST", "/v1/chat/completions", json={
                "messages": [{"role": "user", "content": [clip, {"type": "text", "text": "What was said in the recording? Answer briefly."}]}],
                "modalities": ["text", "audio"], "audio": {"voice": "Ethan", "format": "pcm16"}, "max_tokens": 64,
                "temperature": 0, "stream": True}) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                audio = json.loads(line[6:])["choices"][0]["delta"].get("audio") or {}
                transcript += audio.get("transcript", "")
                if "data" in audio:
                    first = first or time.perf_counter() - t0
                    pcm += len(base64.b64decode(audio["data"]))
        answer_s = time.perf_counter() - t0
        (Path(HF) / "omni" / "omni-said.wav").write_bytes(base64.b64decode(spoken["data"]))
        await hf_cache.commit.aio()
        return {"gpu": torch.cuda.get_device_name(), "said": said, "spoken_transcript": spoken["transcript"],
                "heard": heard["choices"][0]["message"]["content"], "heard_prompt_tokens": heard["usage"]["prompt_tokens"],
                "listen_s": listen_s, "answer": transcript, "answer_first_audio_s": first, "answer_s": answer_s,
                "answer_audio_s": pcm / 2 / 24000}
    finally:
        server.close()


@app.function(gpu=GPUS, **common)
async def look(model: str) -> dict:
    """Qwen2.5-Omni: a drawn picture in a chat message; what the model says is in it is the check."""
    import base64
    import io
    import json
    import time

    import torch
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (448, 448), "white")
    draw = ImageDraw.Draw(img)
    draw.ellipse((60, 60, 220, 220), fill="red")
    draw.rectangle((250, 250, 400, 400), fill="blue")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}}
    server, client = _serve(model, "qwen-omni", memory=0.8)
    try:
        t0 = time.perf_counter()
        r = await client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": [picture, {"type": "text", "text": "What shapes are in this picture, what color is each, and where is it?"}]}],
            "max_tokens": 96, "temperature": 0})
        r.raise_for_status()
        seen = r.json()
        see_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        first, transcript, pcm = None, "", 0
        async with client.stream("POST", "/v1/chat/completions", json={
                "messages": [{"role": "user", "content": [picture, {"type": "text", "text": "Describe this picture in one sentence."}]}],
                "modalities": ["text", "audio"], "audio": {"voice": "Chelsie", "format": "pcm16"}, "max_tokens": 64,
                "temperature": 0, "stream": True}) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                audio = json.loads(line[6:])["choices"][0]["delta"].get("audio") or {}
                transcript += audio.get("transcript", "")
                if "data" in audio:
                    first = first or time.perf_counter() - t0
                    pcm += len(base64.b64decode(audio["data"]))
        answer_s = time.perf_counter() - t0
        return {"gpu": torch.cuda.get_device_name(), "seen": seen["choices"][0]["message"]["content"],
                "seen_prompt_tokens": seen["usage"]["prompt_tokens"], "see_s": see_s, "spoken": transcript,
                "first_audio_s": first, "answer_s": answer_s, "audio_s": pcm / 2 / 24000}
    finally:
        server.close()


@app.function(image=image.add_local_file(ROOT / "bench" / "pipelines.py", "/root/bench/pipelines.py"), gpu=GPUS, **common)
def chorus(model: str, concurrencies: list[int]) -> dict:
    """Spoken answers to one prompt, several at once: every stream's first audio and real-time factor, per concurrency."""
    import subprocess

    import torch

    server, _ = _serve(model, "qwen-omni", memory=0.8)
    try:
        runs = []
        for c in concurrencies:
            cmd = ["python", "/root/bench/pipelines.py", "omni", model, "--url", "http://127.0.0.1:8000",
                   "--concurrency", str(c), "--temperature", "0", "--max-tokens", "128"]
            runs.append(json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout))
        return {"gpu": torch.cuda.get_device_name(), "runs": runs}
    finally:
        server.close()


@app.local_entrypoint()
def main(gen: bool = False, speech: bool = False, image: bool = False, hear: bool = False, see: bool = False,
         voices: bool = False, gpu: str = "", model: str = "Qwen/Qwen2.5-0.5B-Instruct", args: str = "tests -m gpu",
         steps: int = 50):
    opts = {"gpu": gpu} if gpu else {}
    if gen:
        generate.with_options(**opts).remote(model, "Explain what a page table is in two sentences.", 128)
    elif hear:
        print(json.dumps(listen.with_options(**opts).remote(model), indent=2))
    elif see:
        print(json.dumps(look.with_options(**opts).remote(model), indent=2))
    elif voices:
        print(json.dumps(chorus.with_options(**opts).remote(model, [1, 2, 4, 8]), indent=2))
    elif speech:
        print(speak.with_options(**opts).remote("canopylabs/orpheus-3b-0.1-ft", "Pages, streams and plans: an engine that treats a model as a graph."))
    elif image:
        print(draw.with_options(**opts).remote([207, 360, 980], steps))
    else:
        raise SystemExit(tests.with_options(**opts).remote(args))
