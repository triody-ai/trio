"""GPU checks on Modal: build the extension in the image, run the GPU test
suite, exercise each pipeline with real weights, report numbers.

    modal run scripts/modal_gpu.py                       # GPU tests
    modal run scripts/modal_gpu.py --gen                 # Qwen2.5-0.5B-Instruct, tokens/s
    modal run scripts/modal_gpu.py --speech              # Orpheus -> SNAC, first-audio latency
    modal run scripts/modal_gpu.py --image               # DiT-XL/2 class-conditional PNGs
    modal run scripts/modal_gpu.py --hear --model Qwen/Qwen2.5-Omni-3B   # speak, then hear it back
    modal run scripts/modal_gpu.py --see --model Qwen/Qwen2.5-Omni-3B    # a drawn picture in a message
    modal run scripts/modal_gpu.py --voices --model Qwen/Qwen2.5-Omni-3B # spoken answers at concurrency 1, 2, 4, 8
    modal run scripts/modal_gpu.py --trace --model Qwen/Qwen2.5-Omni-3B  # every batch of N spoken answers, timed
    modal run scripts/modal_gpu.py --bench llm           # trio bench: capacity, attribution, into bench/results/
    modal run scripts/modal_gpu.py --gen --gpu H100 --model Qwen/Qwen3.8-27B
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

from trio_engine.recipe import START

ROOT = Path(__file__).resolve().parent.parent
HF = "/root/.cache/huggingface"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "build-essential", "git")
    .run_commands("curl https://sh.rustup.rs -sSf | sh -s -- -y --profile minimal")
    .env({"PATH": "/root/.cargo/bin:/usr/local/bin:/usr/bin:/bin"})
    .pip_install("torch==2.8.0", "maturin>=1.7", "pytest", "transformers>=4.51", "httpx", "uvicorn", "snac")
    .pip_install("flash-linear-attention==0.5.2", "diffusers>=0.33")
    .add_local_dir(ROOT / "core", "/root/trio/core", copy=True)
    .add_local_dir(ROOT / "python", "/root/trio/python", copy=True)
    .add_local_dir(ROOT / "tests", "/root/trio/tests", copy=True)
    .add_local_file(ROOT / "Cargo.toml", "/root/trio/Cargo.toml", copy=True)
    .add_local_file(ROOT / "pyproject.toml", "/root/trio/pyproject.toml", copy=True)
    .add_local_file(ROOT / "README.md", "/root/trio/README.md", copy=True)
    .add_local_file(ROOT / "LICENSE", "/root/trio/LICENSE", copy=True)
    .run_commands("cd /root/trio && pip install --no-build-isolation -e .")
)

app = modal.App("trio-gpu", image=image)
hf_cache = modal.Volume.from_name("cesium-hf-cache", create_if_missing=True)
GPUS = ["L4", "A10G", "A100-40GB"]  # whichever is free first
common = dict(timeout=3600, volumes={HF: hf_cache})


@app.function(gpu=GPUS, **common)
def tests(args: str) -> int:
    import subprocess

    return subprocess.call(["pytest", "-q", *args.split()], cwd="/root/trio")


@app.function(gpu=GPUS, **common)
def generate(model: str, prompt: str, max_new: int) -> None:
    import subprocess

    subprocess.call(
        ["trio", "generate", model, "--prompt", prompt, "--chat", "--max-new", str(max_new)], cwd="/root/trio"
    )
    hf_cache.commit()


def _serve(model: str, pipeline: str, memory: float = 0.9, **kw):
    """The server on a local socket, and an HTTP client on it.

    httpx's in-process ASGI transport buffers a streamed response whole,
    which would hide when the first audio arrives.
    """
    import threading
    import time

    import httpx
    import torch
    import uvicorn

    from trio_engine.api import create_app
    from trio_engine.server import Server

    # Two GPUs or more: the thinker on the first, the rest on the second, as trio serve --device puts them.
    two = torch.cuda.device_count() > 1
    server = Server(
        model, device="cuda:0,cuda:1" if two else "cuda", memory=(0.9, 0.6) if two else memory, pipeline=pipeline, **kw
    )
    server.start()
    server.warm()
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
        out = Path(HF) / "cesium" / "orpheus-sample.pcm"
        out.write_bytes(pcm)
        await hf_cache.commit.aio()
        return {
            "first_audio_s": first,
            "total_s": total,
            "audio_s": seconds,
            "rtf": total / seconds if seconds else None,
            "text": text,
        }
    finally:
        server.close()


@app.function(gpu=GPUS, **common)
async def draw(labels: list[int], steps: int) -> dict:
    """DiT-XL/2 through /v1/images/generations, one session per label."""
    import base64
    import time

    server, client = _serve(f"{HF}/cesium/dit-xl-2-256", "dit", steps=steps)
    try:
        t0 = time.perf_counter()
        sizes = {}
        for label in labels:
            r = await client.post("/v1/images/generations", json={"prompt": label, "seed": 0})
            r.raise_for_status()
            png = base64.b64decode(r.json()["data"][0]["b64_json"])
            (Path(HF) / "cesium" / f"dit-{label}.png").write_bytes(png)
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

    server, client = _serve(
        model, "qwen-omni", memory=0.8
    )  # the smallest of GPUS has 22 GB; graph pools live outside the arena
    said = "The quick brown fox jumps over the lazy dog, and the lighthouse keeper counted seven ships."
    try:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "user", "content": f"Repeat this sentence exactly, and say nothing else: {said}"}
                ],
                "modalities": ["text", "audio"],
                "audio": {"voice": "Chelsie", "format": "wav"},
                "max_tokens": 64,
                "temperature": 0,
            },
        )
        r.raise_for_status()
        spoken = r.json()["choices"][0]["message"]["audio"]
        clip = {"type": "input_audio", "input_audio": {"data": spoken["data"], "format": "wav"}}
        t0 = time.perf_counter()
        r = await client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {
                        "role": "user",
                        "content": [clip, {"type": "text", "text": "Transcribe the recording word for word."}],
                    }
                ],
                "max_tokens": 64,
                "temperature": 0,
            },
        )
        r.raise_for_status()
        heard = r.json()
        listen_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        first, transcript, pcm = None, "", 0
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "messages": [
                    {
                        "role": "user",
                        "content": [clip, {"type": "text", "text": "What was said in the recording? Answer briefly."}],
                    }
                ],
                "modalities": ["text", "audio"],
                "audio": {"voice": "Ethan", "format": "pcm16"},
                "max_tokens": 64,
                "temperature": 0,
                "stream": True,
            },
        ) as r:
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
        (Path(HF) / "cesium" / "trio-said.wav").write_bytes(base64.b64decode(spoken["data"]))
        await hf_cache.commit.aio()
        return {
            "gpu": torch.cuda.get_device_name(),
            "said": said,
            "spoken_transcript": spoken["transcript"],
            "heard": heard["choices"][0]["message"]["content"],
            "heard_prompt_tokens": heard["usage"]["prompt_tokens"],
            "listen_s": listen_s,
            "answer": transcript,
            "answer_first_audio_s": first,
            "answer_s": answer_s,
            "answer_audio_s": pcm / 2 / 24000,
        }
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
    picture = {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()},
    }
    server, client = _serve(model, "qwen-omni", memory=0.8)
    try:
        t0 = time.perf_counter()
        r = await client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            picture,
                            {
                                "type": "text",
                                "text": "What shapes are in this picture, what color is each, and where is it?",
                            },
                        ],
                    }
                ],
                "max_tokens": 96,
                "temperature": 0,
            },
        )
        r.raise_for_status()
        seen = r.json()
        see_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        first, transcript, pcm = None, "", 0
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "messages": [
                    {
                        "role": "user",
                        "content": [picture, {"type": "text", "text": "Describe this picture in one sentence."}],
                    }
                ],
                "modalities": ["text", "audio"],
                "audio": {"voice": "Chelsie", "format": "pcm16"},
                "max_tokens": 64,
                "temperature": 0,
                "stream": True,
            },
        ) as r:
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
        return {
            "gpu": torch.cuda.get_device_name(),
            "seen": seen["choices"][0]["message"]["content"],
            "seen_prompt_tokens": seen["usage"]["prompt_tokens"],
            "see_s": see_s,
            "spoken": transcript,
            "first_audio_s": first,
            "answer_s": answer_s,
            "audio_s": pcm / 2 / 24000,
        }
    finally:
        server.close()


@app.function(
    image=image.add_local_dir(ROOT / "python" / "trio_engine" / "bench", "/root/bench", ignore=["**/__pycache__"]),
    gpu=GPUS,
    **common,
)
def chorus(model: str, concurrencies: list[int], pipeline: str = "qwen-omni") -> dict:
    """Spoken answers to one prompt, several at once: every stream's first audio and real-time factor, per concurrency."""
    import subprocess

    import torch
    from huggingface_hub import snapshot_download

    snapshot_download(model, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "spk_dict.pt"])
    hf_cache.commit()
    server, _ = _serve(model, pipeline, memory=0.8 if pipeline == "qwen-omni" else 0.92)
    try:
        runs = []
        ask = [
            "python",
            "-m",
            "bench.client",
            "--workload",
            "spoken-chat",
            "--model",
            model,
            "--url",
            "http://127.0.0.1:8000",
        ]
        subprocess.run(
            ask + ["--sessions", "1", "--text", "Say hello."], capture_output=True, check=True, cwd="/root"
        )  # compile and autotune before anything is measured
        for c in concurrencies:
            cmd = ask + ["--sessions", str(c), "--set", "temperature=0", "--set", "max_tokens=128"]
            runs.append(json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True, cwd="/root").stdout))
        return {"gpu": torch.cuda.get_device_name(), "runs": runs}
    finally:
        server.close()


@app.function(gpu=GPUS, **common)
async def timeline(model: str, n: int) -> dict:
    """Every batch of `n` spoken answers at once, after a warm-up: when it started, how long, how many rows."""
    import asyncio
    import base64
    import json
    import time

    import torch

    qwen3 = "Qwen3-Omni" in model
    server, client = _serve(model, "qwen3-omni" if qwen3 else "qwen-omni", memory=0.92 if qwen3 else 0.8)
    batches = []

    server.engine.on_batch.append(
        lambda name, sessions, s: batches.append((time.perf_counter() - s, name, len(sessions), s * 1e3))
    )
    body = {
        "messages": [{"role": "user", "content": "In two sentences, what is a page table?"}],
        "modalities": ["text", "audio"],
        "audio": {"voice": "Ethan" if qwen3 else "Chelsie", "format": "pcm16"},
        "max_tokens": 128,
        "temperature": 0,
        "stream": True,
    }

    async def one():
        t0, first_text, audio = time.perf_counter(), None, []
        async with client.stream("POST", "/v1/chat/completions", json=body) as r:
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                a = json.loads(line[6:])["choices"][0]["delta"].get("audio") or {}
                if a.get("transcript") and first_text is None:
                    first_text = time.perf_counter() - t0
                if "data" in a:
                    audio.append((round(time.perf_counter() - t0, 3), len(base64.b64decode(a["data"])) / 2 / 24000))
        return t0, first_text, audio

    try:
        await one()  # warm up
        batches.clear()
        runs = await asyncio.gather(*(one() for _ in range(n)))
        t0 = min(r[0] for r in runs)
        until = max(r[0] + r[2][0][0] for r in runs)  # the last stream's first audio
        steps = {}
        for at, name, rows, ms in batches:
            if at - t0 <= until - t0:
                s = steps.setdefault(name, [0, 0.0, 0])
                s[0] += 1
                s[1] += ms
                s[2] += rows
        return {
            "gpu": torch.cuda.get_device_name(),
            "streams": n,
            "first_text_s": [round(r[1], 3) for r in runs],
            "chunks": [r[2] for r in runs],
            "before_last_first_audio": {
                k: {"batches": v[0], "ms": round(v[1]), "rows": v[2]} for k, v in steps.items()
            },
            "batches": [(round(at - t0, 3), name, rows, round(ms, 1)) for at, name, rows, ms in batches][:400],
        }
    finally:
        server.close()


@app.function(gpu=GPUS, **common)
def ditbench(model: str) -> dict:
    import torch

    with torch.inference_mode():  # the steppers' tensors are inference tensors
        return _ditbench(model)


def _ditbench(model: str) -> dict:
    """token2wav's DiT in float32 (TF32) and in bf16 on the real checkpoint: seconds per chunk, by batch and
    length, and how far bf16's mel and audio are from float32's."""
    import gc
    import time

    import torch

    from trio_engine.engine import Engine
    from trio_engine.models.qwen_omni import RIGHT, Chunk, Token2Wav

    torch.manual_seed(0)
    out, ref = {"gpu": torch.cuda.get_device_name()}, {}
    for dtype in (torch.float32, torch.bfloat16):
        engine = Engine(START, "cuda", memory=6 << 30)
        wav = Token2Wav(model, dit_dtype=dtype)
        engine.add(wav)
        name = wav.names[0]
        times = {}
        for length in wav.lengths:
            g = torch.Generator().manual_seed(length)
            codes = torch.randint(0, 8000, (length,), generator=g).tolist()
            noise = torch.randn(2 * length, 80, generator=g).cuda()
            chunk = Chunk(codes, 0, length - RIGHT, name, True, noise)
            for b in (1, 4):
                wav.synthesize([chunk] * b)  # warm
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                pcm = wav.synthesize([chunk] * b)
                torch.cuda.synchronize()
                times[f"len{length}_x{b}"] = round(time.perf_counter() - t0, 3)
            mel = wav.mel([chunk], graph=True)[0].float().cpu()
            if dtype == torch.float32:
                ref[length] = (mel, pcm[0])
            else:
                m, p = ref[length]
                a = torch.frombuffer(bytearray(p), dtype=torch.int16).float()
                bb = torch.frombuffer(bytearray(pcm[0]), dtype=torch.int16).float()
                times[f"len{length}_mel_rel_err"] = round(((mel - m).norm() / m.norm()).item(), 4)
                times[f"len{length}_wav_snr_db"] = round(
                    (10 * torch.log10(a.pow(2).sum() / (a - bb).pow(2).sum())).item(), 1
                )
        out[str(dtype)] = times
        del engine, wav
        gc.collect()
        torch.cuda.empty_cache()
    return out


@app.function(gpu=GPUS, **common)
def probe3(model: str, question: str) -> dict:
    """One Qwen3-Omni spoken answer straight through the engine: what every node put out, every batch, any failure."""
    import collections
    import time

    import torch

    from trio_engine.api import _sampling
    from trio_engine.server import Server

    batches = collections.Counter()

    server = Server(model, device="cuda", memory=0.92, pipeline="qwen3-omni")
    server.engine.on_batch.append(lambda name, sessions, s: batches.update([name]))
    prompt = server.served.tok.encode(
        server.served.tok.chat([{"role": "user", "content": question}], add_generation_prompt=True)
    )
    sub = server.served.omni_request(
        server.served.omni_pipeline,
        prompt,
        _sampling({"max_tokens": 64, "temperature": 0}, server.served.eos),
        "Ethan",
        None,
        [],
    )
    events = []
    t0 = time.perf_counter()
    server.engine.open(*sub[:3], clocks=sub[3], conds=sub[4], on_event=events.append)
    while server.engine.step() and time.perf_counter() - t0 < 120:
        pass
    by_stream = collections.Counter(e[2] for e in events if e[0] == "output")
    talker = [e[5][1] for e in events if e[0] == "output" and e[2] == "talker.codes"]
    return {
        "gpu": torch.cuda.get_device_name(),
        "prompt_len": len(prompt),
        "talker_prompt": len(sub[1]["talker"][1]),
        "outputs_by_stream": dict(by_stream),
        "batches": dict(batches),
        "first_frames": talker[:4],
        "last_frames": talker[-2:],
        "end": [e for e in events if e[0] != "output"][:3],
        "text": server.served.tok.decode([e[5][1][0] for e in events if e[0] == "output" and e[2] == "thinker.text"]),
        "seconds": round(time.perf_counter() - t0, 1),
    }


@app.function(gpu="H100:2", **common)
def costs(model: str) -> dict:
    """Where a Qwen3-Omni step's time goes: the thinker's cold prefill by prompt length, and the talker's
    decode step by part (each part synchronized, so the parts add up to a little more than a step)."""
    import collections
    import random
    import threading
    import time

    import torch

    from trio_engine.api import _sampling
    from trio_engine.models import qwen3_omni
    from trio_engine.server import Server

    server = Server(model, device="cuda:0,cuda:1", memory=(0.9, 0.6), pipeline="qwen3-omni")
    server.start()
    server.warm()
    ms = collections.defaultdict(list)

    server.engine.on_batch.append(lambda name, sessions, s: ms[name].append(s * 1e3))

    def run(sub):
        done = threading.Event()
        server.engine.open(*sub[:3], clocks=sub[3], conds=sub[4], on_event=lambda e: e[0] != "output" and done.set())
        assert done.wait(300)

    rng = random.Random(0)
    prefill = {}
    for n in (16, 40, 128, 512, 2500):
        for _ in range(3):  # random tokens: nothing in the prefix cache
            prompt = [rng.randrange(1000, 100000) for _ in range(n)]
            ms.clear()
            run(
                (
                    server.served.text_pipeline,
                    {"thinker": ("tokens", prompt)},
                    {"thinker": {**_sampling({"max_tokens": 1}, []), "max_new": 1}},
                    None,
                    None,
                )
            )
            prefill.setdefault(n, []).append(round(ms["thinker"][0], 1))

    talker = server.served.talker
    dev = talker.device
    parts = collections.defaultdict(float)
    counts = collections.Counter()

    def timed(name, f):
        def g(*a, **k):
            torch.cuda.synchronize(dev)
            t = time.perf_counter()
            out = f(*a, **k)
            torch.cuda.synchronize(dev)
            parts[name] += (time.perf_counter() - t) * 1e3
            counts[name] += 1
            return out

        return g

    talker._next = timed("inputs", talker._next)
    talker.graphs.run = timed("talker graph", talker.graphs.run)
    talker._predict = timed("code predictor", talker._predict)
    qwen3_omni.penalize = timed("penalty", qwen3_omni.penalize)
    qwen3_omni.sample = timed("sample", qwen3_omni.sample)
    talker.step = timed("whole step", talker.step)
    question = "Tell me a short story about a lighthouse keeper who finds a message in a bottle."
    prompt = server.served.tok.encode(
        server.served.tok.chat([{"role": "user", "content": question}], add_generation_prompt=True)
    )
    ms.clear()
    run(
        server.served.omni_request(
            server.served.omni_pipeline,
            prompt,
            _sampling({"max_tokens": 128, "temperature": 0}, server.served.eos),
            "Ethan",
            None,
            [],
        )
    )
    steps = max(counts["whole step"], 1)
    return {
        "gpu": torch.cuda.get_device_name(),
        "thinker_prefill_ms": prefill,
        "talker_ms_per_step": {k: round(v / steps, 2) for k, v in parts.items()},
        "talker_steps": steps,
        "thinker_decode_ms": round(sorted(ms["thinker"])[len(ms["thinker"]) // 2], 2),
        "code2wav_ms": round(sorted(ms["code2wav"])[len(ms["code2wav"]) // 2], 2),
    }


@app.function(gpu="H100:2", **common)
def saturate(
    model: str,
    streams: int,
    prompt_len: int,
    text_len: int,
    placement: list[int] | None = None,
    max_num_batched_tokens: int = 8192,
) -> dict:
    """`streams` spoken answers at once, shaped as vllm bench serve shapes them (random prompts of `prompt_len`,
    `text_len` text tokens past the end): every batch's rows and time, and the talker's step by part."""
    import collections
    import random
    import threading
    import time

    import torch

    from trio_engine.api import _sampling
    from trio_engine.models import qwen3_omni
    from trio_engine.server import Server

    server = Server(
        model,
        device="cuda:0,cuda:1",
        memory=(0.9, 0.6),
        pipeline="qwen3-omni",
        placement=placement,
        max_num_batched_tokens=max_num_batched_tokens,
    )
    server.start()
    server.warm()
    batches = []

    server.engine.on_batch.append(
        lambda name, sessions, s: batches.append((time.perf_counter(), name, len(sessions), s * 1e3, sessions))
    )
    talker, dev = server.served.talker, server.served.talker.device
    parts = collections.defaultdict(lambda: collections.defaultdict(float))  # rows -> part -> ms
    steps = collections.Counter()

    here = threading.local()  # the talker's rows, on the talker's thread only (the thinker shares the samplers)

    def timed(name, f):
        def g(*a, **k):
            rows = getattr(here, "rows", 0)
            if not rows:
                return f(*a, **k)
            torch.cuda.synchronize(dev)
            t = time.perf_counter()
            out = f(*a, **k)
            torch.cuda.synchronize(dev)
            parts[rows][name] += (time.perf_counter() - t) * 1e3
            return out

        return g

    step = talker.step

    def whole(rows):
        here.rows = len(rows)
        steps[len(rows)] += 1
        t = time.perf_counter()
        try:
            return step(rows)
        finally:
            parts[len(rows)]["whole step"] += (time.perf_counter() - t) * 1e3
            here.rows = 0

    talker._next = timed("inputs", talker._next)
    talker.graphs.run = timed("talker graph", talker.graphs.run)
    talker._predict = timed("code predictor", talker._predict)
    qwen3_omni.penalize = timed("penalty", qwen3_omni.penalize)
    qwen3_omni.sample = timed("sample", qwen3_omni.sample)
    qwen3_omni.Sampling.build = timed("sampling params", qwen3_omni.Sampling.build)
    talker.step = whole
    rng = random.Random(0)
    done = threading.Semaphore(0)
    firsts = {}
    t0 = time.perf_counter()
    for _ in range(streams):
        prompt = server.served.tok.encode(
            server.served.tok.chat([{"role": "user", "content": "x"}], add_generation_prompt=True)
        )
        prompt = prompt[:3] + [rng.randrange(1000, 100000) for _ in range(prompt_len)] + prompt[3:]
        sub = server.served.omni_request(
            server.served.omni_pipeline,
            prompt,
            _sampling({"max_tokens": text_len, "ignore_eos": True}, server.served.eos),
            "Ethan",
            None,
            [],
        )

        def on(e, at=time.perf_counter()):  # noqa: B008  (the moment it was asked)
            if e[0] == "output" and e[2] == "code2wav.audio" and e[1] not in firsts:
                firsts[e[1]] = time.perf_counter() - at
            if e[0] != "output":
                done.release()

        server.engine.open(*sub[:3], clocks=sub[3], conds=sub[4], on_event=on)
    for _ in range(streams):
        done.acquire()
    total = time.perf_counter() - t0
    by = collections.defaultdict(lambda: [0, 0.0])
    for _, name, rows, ms in batches:
        by[(name, rows)][0] += 1
        by[(name, rows)][1] += ms
    return {
        "seconds": round(total, 1),
        "first_audio_s": sorted(round(v, 3) for v in firsts.values()),
        "batches": {f"{n}x{r}": [c, round(ms / c, 1)] for (n, r), (c, ms) in sorted(by.items())},
        "talker_parts_ms": {r: {k: round(v / steps[r], 2) for k, v in p.items()} for r, p in sorted(parts.items())},
    }


@app.function(gpu="H100", **common)
def predbench(model: str) -> dict:
    """Qwen3-Omni's code predictor at its real shapes (random weights): one frame's prediction replayed from a
    CUDA graph, with the registry's fused kernels and with torch.compile over plain torch; ms by rows."""
    import time

    import torch

    from trio_engine.kernels import reference
    from trio_engine.models import loader
    from trio_engine.models.qwen3_omni import CodePredictor, config

    t = config(loader.resolve(model))["talker_config"]
    out = {}
    for name in ("fused",):
        cp = CodePredictor(t["code_predictor_config"], t["num_code_groups"])
        g = torch.Generator(device="cuda").manual_seed(0)
        w = {
            k: torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=g) * 0.02 for k, shape in cp.shapes()
        }
        for k in w:
            if k.endswith(("ln1", "ln2", "norm", "q_norm", "k_norm")):
                w[k] = torch.ones_like(w[k])
        cp.bind(w, torch.device("cuda"))
        predict = cp.predict
        t0 = time.perf_counter()
        if name == "compiled":
            cp.rms_norm, cp.rope = reference.rms_norm, reference.rope
            predict = torch.compile(cp.predict, fullgraph=True)
        times = {}
        with torch.inference_mode():
            for rows in (1, 4, 16):
                buf = cp.buffers(rows, torch.bfloat16)
                buf["hidden"].normal_(generator=g)
                buf["first"].normal_(generator=g)
                predict(buf)
                predict(buf)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    predict(buf)
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(50):
                    graph.replay()
                end.record()
                torch.cuda.synchronize()
                times[rows] = round(start.elapsed_time(end) / 50, 3)
        out[name] = {"ms_per_frame": times, "setup_s": round(time.perf_counter() - t0, 1)}
    return out


@app.function(gpu="H100", **common)
def moebench(sizes: tuple = (512, 2500, 7500)) -> dict:
    """The MoE kernel at Qwen3-Omni thinker shapes (128 experts, top 8, 2048 -> 768) for prompt-sized batches:
    milliseconds and TFLOPS for each tile, the fastest first."""
    import itertools

    import torch

    from trio_engine.kernels import moe

    E, H, I, k = 128, 2048, 768, 8
    g = torch.Generator(device="cuda").manual_seed(0)
    router = torch.randn(E, H, device="cuda", dtype=torch.bfloat16, generator=g)
    gate_up = torch.randn(E, 2 * I, H, device="cuda", dtype=torch.bfloat16, generator=g) / 32
    down = torch.randn(E, H, I, device="cuda", dtype=torch.bfloat16, generator=g) / 32
    out = {}
    for T in sizes:
        x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, generator=g)
        flops = 2 * T * k * (H * 2 * I + I * H)
        ref = moe.moe(x, router, gate_up, down, k, True)
        rows = []
        decode = T * k <= 32 * E  # an expert gets a pair or two: BLOCK_M 16, and the rest are the choice
        grid = (
            itertools.product((16,), (32, 64, 128), (64, 128, 256), (2, 4, 8), (2, 3, 4, 5))
            if decode
            else itertools.product((16, 32, 64, 128), (64, 128), (64, 128), (4, 8), (2, 3, 4))
        )
        for tile in grid:
            try:
                y = moe.moe(x, router, gate_up, down, k, True, tile)
                torch.cuda.synchronize()
                assert (y - ref).abs().max().item() < 0.05, tile
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(10):
                    moe.moe(x, router, gate_up, down, k, True, tile)
                end.record()
                torch.cuda.synchronize()
                ms = start.elapsed_time(end) / 10
                rows.append((round(ms, 3), round(flops / ms / 1e9, 1), tile))
            except Exception as e:  # noqa: BLE001  (a tile that does not fit in shared memory)
                rows.append((None, None, tile, type(e).__name__))
        good = sorted((r for r in rows if r[0] is not None), key=lambda r: r[0])
        out[T] = {"default": next(r for r in good if r[2] == moe.tiles(T * k, E)), "best": good[:6]}
    return out


@app.function(gpu="H100:2", **common)
def decode_gap(model: str) -> dict:
    """Where the host's time goes in a one-row thinker decode step (Qwen3-Omni, thinker emitting to a talker
    arena on the second GPU as served): each piece timed on the host, the GPU synchronized only where the
    step itself waits for it."""
    import collections
    import time

    from trio_engine.api import _sampling
    from trio_engine.server import Server

    server = Server(model, device="cuda:0,cuda:1", memory=(0.9, 0.6), pipeline="qwen3-omni")
    engine, thinker = server.engine, server.served.lm
    engine.workers.clear()  # run inline: one thread, nothing else in the way
    parts = collections.defaultdict(float)

    def timed(name, f):
        def g(*a, **k):
            t = time.perf_counter()
            out = f(*a, **k)
            parts[name] += (time.perf_counter() - t) * 1e3
            return out

        return g

    thinker.graphs.run = timed("graph fill + replay batch", thinker.graphs.run)
    thinker._emit = timed("emit to talker", thinker._emit)
    thinker.text = timed("text projection", thinker.text)
    engine.core_tick = engine.core.tick
    prompt = server.served.tok.encode(
        server.served.tok.chat([{"role": "user", "content": "Tell me a long story."}], add_generation_prompt=True)
    )
    sub = server.served.omni_request(
        server.served.omni_pipeline,
        prompt,
        _sampling({"max_tokens": 120, "ignore_eos": True, "temperature": 0}, server.served.eos),
        "Ethan",
        None,
        [],
    )
    engine.open(*sub[:3], clocks=sub[3], conds=sub[4])
    steps = 0
    import types

    orig_run = engine._run

    def run(self, batch, cuda_streams=None):
        t = time.perf_counter()
        orig_run(batch, cuda_streams)
        parts[f"{self.steppers[batch.stepper].manifest.name} batch (all of it)"] += (time.perf_counter() - t) * 1e3

    engine._run = types.MethodType(run, engine)
    t0 = time.perf_counter()
    while engine.step():
        steps += 1
        if steps == 40:
            parts.clear()
            t0 = time.perf_counter()
        if steps == 240:
            break
    wall = (time.perf_counter() - t0) * 1e3
    n = steps - 40
    return {
        "ticks": n,
        "wall_ms_per_tick": round(wall / n, 2),
        "ms_per_tick": {k: round(v / n, 3) for k, v in parts.items()},
    }


@app.function(gpu="H100", **common)
def prefill_profile(model: str) -> dict:
    """The Qwen3-Omni thinker prefilling 1, 2 and 3 random prompts of 2500 tokens in one batch: the batch's
    time, and the kernels that take it (torch's profiler, CUDA time)."""
    import random
    import time

    import torch

    from trio_engine import pipeline
    from trio_engine.engine import Engine, chunk_for
    from trio_engine.models.qwen3_omni import Thinker

    thinker = Thinker(model, max_num_batched_tokens=8192)
    engine = Engine(START, "cuda", memory=0.9, chunk_bytes=chunk_for([thinker]), overlap=False)
    engine.add(thinker)
    rng = random.Random(0)
    out = {}
    for n in (1,):
        for _ in range(n):
            prompt = [rng.randrange(1000, 100000) for _ in range(2500)]
            engine.open(
                pipeline.llm("thinker"), {"thinker": ("tokens", prompt)}, {"thinker": {"max_new": 1, "eos": []}}
            )
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            t = time.perf_counter()
            engine.step()
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t) * 1e3
        while engine.step():
            pass
        top = sorted(prof.key_averages(), key=lambda e: -e.device_time_total)[:8]
        out[f"{n}x2500"] = {
            "launch_ms": round(ms, 1),
            "kernels_ms": {e.key[:60]: round(e.device_time_total / 1e3, 1) for e in top},
        }
    # Decode: one row, twenty steps from the graph, by kernel.
    engine.open(
        pipeline.llm("thinker"),
        {"thinker": ("tokens", [rng.randrange(1000, 100000) for _ in range(200)])},
        {"thinker": {"max_new": 60, "eos": []}},
    )
    for _ in range(10):
        engine.step()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        t = time.perf_counter()
        for _ in range(20):
            engine.step()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t) * 1e3 / 20
    events = sorted(prof.key_averages(), key=lambda e: -e.device_time_total)
    gpu = sum(e.device_time_total for e in events) / 1e3 / 20
    out["decode"] = {
        "step_ms": round(ms, 2),
        "gpu_busy_ms": round(gpu, 2),
        "kernels_ms_per_step": {
            e.key[:60]: [round(e.device_time_total / 1e3 / 20, 3), e.count // 20] for e in events[:14]
        },
    }
    while engine.step():
        pass
    return out


@app.function(gpu="L4", **common)
def ruler(pipeline: str, model: str, most: int, repeats: int, workload: str, commit: str) -> dict:
    """`trio bench`, as anyone would run it: the result it writes."""
    import subprocess

    cmd = [
        "trio",
        "bench",
        pipeline,
        *([model] if model else []),
        "--most",
        str(most),
        "--repeats",
        str(repeats),
        "--out",
        "/tmp/result.json",
    ]
    import os

    subprocess.run(
        cmd + (["--workload", workload] if workload else []),
        cwd="/root/trio",
        check=True,
        env={**os.environ, "TRIO_COMMIT": commit},
    )
    hf_cache.commit()
    return json.loads(Path("/tmp/result.json").read_text())


@app.local_entrypoint()
def main(
    bench: str = "",
    most: int = 256,
    repeats: int = 1,
    workload: str = "",
    gen: bool = False,
    speech: bool = False,
    image: bool = False,
    hear: bool = False,
    see: bool = False,
    voices: bool = False,
    trace: bool = False,
    streams: int = 1,
    dit: bool = False,
    probe: bool = False,
    gpu: str = "",
    levels: str = "1,2,4,8",
    model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    args: str = "tests -m gpu",
    steps: int = 50,
    cost: bool = False,
    saturation: int = 0,
    prefill: bool = False,
    placement: str = "",
    tokens: int = 8192,
):
    opts = {"gpu": gpu} if gpu else {}
    if bench:
        import subprocess

        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()
        result = ruler.with_options(**opts).remote(
            bench, model if model != "Qwen/Qwen2.5-0.5B-Instruct" else "", most, repeats, workload, commit
        )
        out = (
            ROOT
            / "bench"
            / "results"
            / "ruler"
            / f"{bench}-{result['workload']['name']}-{result['hardware'].replace(' ', '-')}.json"
        )
        head = json.dumps(
            {k: v for k, v in result.items() if k != "records"}, indent=1
        )  # as trio bench --out writes it
        records = ",\n".join(json.dumps(r, separators=(",", ":")) for r in result["records"])
        out.write_text(f'{head[:-2]},\n "records": [\n{records}\n]}}\n')
        print(json.dumps({k: v for k, v in result.items() if k != "records"}, indent=2), f"\n{out}")
    elif args == "decode-gap":
        print(json.dumps(decode_gap.with_options(**opts).remote(model), indent=2))
    elif args == "moe-decode":
        print(json.dumps(moebench.with_options(**opts).remote((1, 4, 16, 64)), indent=2, default=str))
    elif args == "predictor":
        print(json.dumps(predbench.with_options(**opts).remote(model), indent=2))
    elif args == "moe":
        print(json.dumps(moebench.with_options(**opts).remote(), indent=2, default=str))
    elif prefill:
        print(json.dumps(prefill_profile.with_options(**opts).remote(model), indent=2))
    elif saturation:
        where = [int(d) for d in placement.split(",")] if placement else None
        print(json.dumps(saturate.with_options(**opts).remote(model, saturation, 2500, 900, where, tokens), indent=2))
    elif cost:
        print(json.dumps(costs.with_options(**opts).remote(model), indent=2))
    elif gen:
        generate.with_options(**opts).remote(model, "Explain what a page table is in two sentences.", 128)
    elif hear:
        print(json.dumps(listen.with_options(**opts).remote(model), indent=2))
    elif see:
        print(json.dumps(look.with_options(**opts).remote(model), indent=2))
    elif probe:
        print(
            json.dumps(
                probe3.with_options(**opts).remote(model, "In two sentences, what is a page table?"),
                indent=2,
                default=str,
            )
        )
    elif dit:
        print(json.dumps(ditbench.with_options(**opts).remote(model), indent=2))
    elif trace:
        print(json.dumps(timeline.with_options(**opts).remote(model, streams)))
    elif voices:
        pipeline = "qwen3-omni" if "Qwen3-Omni" in model else "qwen-omni"
        print(
            json.dumps(
                chorus.with_options(**opts).remote(model, [int(c) for c in levels.split(",")], pipeline), indent=2
            )
        )
    elif speech:
        print(
            speak.with_options(**opts).remote(
                "canopylabs/orpheus-3b-0.1-ft",
                "Pages, streams and pipelines: an engine that treats a model as a graph.",
            )
        )
    elif image:
        print(draw.with_options(**opts).remote([207, 360, 980], steps))
    else:
        raise SystemExit(tests.with_options(**opts).remote(args))
