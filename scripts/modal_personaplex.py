"""PersonaPlex on Modal: the weights into a volume, the reference against omni on real weights, and how many
full-duplex sessions one H100 holds with no frame late.

Usage, from the repository root:
    modal run scripts/modal_personaplex.py::download --hf-token $HF_TOKEN   # once: 17 GB into the hf-models volume
    modal run scripts/modal_personaplex.py::reference --hf-token $HF_TOKEN  # H100: NVIDIA's own loop, greedy, a transcript
    modal run scripts/modal_personaplex.py::check                          # H100: omni, greedy, against that transcript
    modal run scripts/modal_personaplex.py::bench --sessions 1,8,16,32,64  # H100: real-time calls, frames late per N
    modal run scripts/modal_personaplex.py::peek                           # print what the volume holds of the runs

The token is handed to the download as an argument and set in that container's environment only; nothing is
stored.  The checkpoint is gated: accept its license on Hugging Face first.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REPO = "/workspace/omni"
VOLUME_PATH = Path("/vol")
MODEL = VOLUME_PATH / "personaplex-7b-v1"
RUNS = VOLUME_PATH / "personaplex-runs"
HF_REPO = "nvidia/personaplex-7b-v1"
PERSONAPLEX_GIT = "https://github.com/NVIDIA/personaplex"
VOICE = "NATF2"
TEXT = "You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way."
SECONDS = 12.0

volume = modal.Volume.from_name("hf-models", create_if_missing=True)
common = dict(volumes={str(VOLUME_PATH): volume})

download_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub")

# omni with kyutai's moshi for Mimi; the Rust core is built in the image.
omni_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "build-essential", "libopus-dev")
    .run_commands("curl https://sh.rustup.rs -sSf | sh -s -- -y --profile minimal")
    .env({"PATH": "/root/.cargo/bin:/usr/local/bin:/usr/bin:/bin", "HF_HOME": str(VOLUME_PATH / "hf")})
    .pip_install("torch==2.9.1", "numpy", "safetensors>=0.4", "tokenizers", "huggingface_hub", "jinja2", "pillow",
                 "starlette", "uvicorn", "maturin>=1.7,<2", "moshi==0.2.13", "sentencepiece", "sphn")
    .add_local_file(ROOT / "pyproject.toml", f"{REPO}/pyproject.toml", copy=True)
    .add_local_file(ROOT / "Cargo.toml", f"{REPO}/Cargo.toml", copy=True)
    .add_local_file(ROOT / "Cargo.lock", f"{REPO}/Cargo.lock", copy=True)
    .add_local_file(ROOT / "README.md", f"{REPO}/README.md", copy=True)
    .add_local_file(ROOT / "LICENSE", f"{REPO}/LICENSE", copy=True)
    .add_local_dir(ROOT / "core", f"{REPO}/core", copy=True, ignore=["**/target/**"])
    .add_local_dir(ROOT / "python", f"{REPO}/python", copy=True, ignore=["**/__pycache__", "**/*.so"])
    .run_commands(f"cd {REPO} && pip install --no-build-isolation -e .")
)

# NVIDIA's fork of moshi, as they ship it: the reference.
reference_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libopus-dev")
    .env({"HF_HOME": str(VOLUME_PATH / "hf")})
    .pip_install("torch==2.9.1", "huggingface_hub", "safetensors")
    .run_commands(f"git clone --depth 1 {PERSONAPLEX_GIT} /workspace/personaplex && pip install /workspace/personaplex/moshi")
)

app = modal.App("personaplex-on-omni")


@app.function(image=download_image, timeout=3 * 3600, **common)
def download(hf_token: str) -> str:
    """The checkpoint, Mimi, the tokenizer and the voices into the volume (the token stays in this process)."""
    import os

    os.environ["HF_TOKEN"] = hf_token
    MODEL.mkdir(parents=True, exist_ok=True)
    subprocess.run(["hf", "download", HF_REPO, "--local-dir", str(MODEL), "--exclude", "dist.tgz", "figures/*"], check=True)
    volume.commit()
    return "\n".join(sorted(f"{p.relative_to(VOLUME_PATH)} {p.stat().st_size}" for p in MODEL.rglob("*") if p.is_file()))


def _clip(seconds: float) -> str:
    """The first `seconds` of the reference's assistant test clip, as a wav in the volume."""
    import wave

    import numpy as np

    src = Path("/workspace/personaplex/assets/test/input_assistant.wav")
    out = RUNS / f"input_{int(seconds)}s.wav"
    RUNS.mkdir(parents=True, exist_ok=True)
    with wave.open(str(src)) as w:
        rate, n = w.getframerate(), int(seconds * w.getframerate())
        pcm = np.frombuffer(w.readframes(n), dtype=np.int16)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return str(out)


def _voices() -> Path:
    """The voices, unpacked beside the weights."""
    d = MODEL / "voices"
    if not d.exists():
        import tarfile

        with tarfile.open(MODEL / "voices.tgz") as tar:
            tar.extractall(MODEL, filter="data")
    return d


@app.function(image=reference_image, gpu="H100", timeout=1800, **common)
def reference(hf_token: str) -> str:
    """NVIDIA's loop, greedy, over the clip: its text tokens, a frame a line, into the volume.  The token is
    for the one small file their script fetches to count the download."""
    import os

    wav = _clip(SECONDS)
    voices = _voices()
    out_wav, out_text = RUNS / "reference.wav", RUNS / "reference.json"
    env = {**os.environ, "HF_TOKEN": hf_token}
    t0 = time.perf_counter()
    subprocess.run(
        ["python", "-m", "moshi.offline", "--voice-prompt", f"{VOICE}.pt", "--text-prompt", TEXT, "--input-wav", wav,
         "--output-wav", str(out_wav), "--output-text", str(out_text), "--greedy",
         "--moshi-weight", str(MODEL / "model.safetensors"), "--mimi-weight", str(MODEL / "tokenizer-e351c8d8-checkpoint125.safetensors"),
         "--tokenizer", str(MODEL / "tokenizer_spm_32k_3.model"), "--voice-prompt-dir", str(voices)],
        check=True, env=env, cwd="/workspace/personaplex",
    )
    took = time.perf_counter() - t0
    volume.commit()
    tokens = json.loads(out_text.read_text())
    return f"{len(tokens)} frames in {took:.1f}s (model load included): {' '.join(tokens[:40])!r}"


def _engine(slots: int, dtype=None):
    """omni's engine on the device with the three steppers."""
    import torch

    from omni.engine import Engine, chunk_for
    from omni.models.moshi import MimiDecoder, MimiEncoder, Moshi

    moshi = Moshi(str(MODEL), dtype=dtype, max_rows=slots)
    steppers = [MimiEncoder(str(MODEL), slots=slots), moshi, MimiDecoder(str(MODEL), slots=slots)]
    engine = Engine("cuda", memory=0.9, chunk_bytes=chunk_for(steppers))
    for s in steppers:
        t = time.perf_counter()
        engine.add(s)
        print(f"{s.manifest.name} bound in {time.perf_counter() - t:.1f}s", flush=True)
    return engine, moshi


def _frames(wav: str, offset_frames: int = 0):
    """The clip's frames of PCM16 bytes, from `offset_frames` on, wrapping around."""
    import wave

    import numpy as np

    from omni.models.moshi import FRAME

    with wave.open(wav) as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    n = len(pcm) // FRAME
    frames = [pcm[i * FRAME : (i + 1) * FRAME].tobytes() for i in range(n)]
    return frames[offset_frames:] + frames[:offset_frames]


@app.function(image=omni_image, gpu="H100", timeout=1800, **common)
def check() -> str:
    """omni, greedy, over the same clip: how many frames of text agree with the reference before they part."""
    import torch

    from omni import plan
    from omni.models.moshi import Moshi  # noqa: F401

    wav = _clip(SECONDS) if (RUNS / f"input_{int(SECONDS)}s.wav").exists() is False else str(RUNS / f"input_{int(SECONDS)}s.wav")
    ref = json.loads((RUNS / "reference.json").read_text())
    engine, moshi = _engine(slots=4)
    p = plan.personaplex()
    prompt, cond = moshi.prompt(VOICE, TEXT)
    import sentencepiece

    sp = sentencepiece.SentencePieceProcessor(str(MODEL / "tokenizer_spm_32k_3.model"))
    events: list = []
    rid = engine.submit(p, {"moshi": ("tokens", prompt)}, {"moshi": {**moshi.sampling, "temperature": 0.0}},
                        conds={"moshi": cond}, on_event=events.append)
    frames = _frames(wav)
    t0 = time.perf_counter()
    for f in frames:
        engine.append(rid, "mic", [(("bytes", f), 1)])
    engine.close(rid, "mic")
    while engine.step() or len(engine):
        if events and events[-1][0] in ("finished", "failed"):
            break
    took = time.perf_counter() - t0
    text = [e[5][1][0] for e in events if e[0] == "output" and e[2] == "moshi.text"]
    names = {0: "EPAD", 1: "BOS", 2: "EOS", 3: "PAD"}
    said = [names.get(t, sp.id_to_piece(t).replace("▁", " ")) for t in text if t != moshi.end_token]
    # The reference writes the frame complete a step later than omni says its text: the texts line up shifted by one.
    agree = 0
    for a, b in zip(said, ref[1:]):
        if a != b:
            break
        agree += 1
    pcm = sum(1 for e in events if e[0] == "output" and e[2] == "mimi_dec.pcm")
    result = {"frames": len(frames), "omni_text_frames": len(said), "reference_text_frames": len(ref), "agree_prefix": agree,
              "equal_total": sum(a == b for a, b in zip(said, ref[1:])), "pcm_frames": pcm, "seconds": took,
              "omni": said[:60], "reference": ref[1:61]}
    (RUNS / "check.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    volume.commit()
    return json.dumps(result, ensure_ascii=False)


@app.function(image=omni_image, gpu="H100", timeout=3600, **common)
def bench(sessions: str = "1,8,16,32,64", seconds: float = 30.0, slots: int = 128) -> str:
    """N calls at once, each a frame every 80 ms in real time: how late each frame's audio comes back.

    A frame is late when its PCM arrives more than a frame after the microphone gave it (the next frame is
    already there).  Sessions share the frame clock, as a server that slices PCM on one clock would have them.
    """
    import numpy as np

    from omni import plan
    from omni.models.moshi import FRAME, SAMPLE_RATE

    period = FRAME / SAMPLE_RATE
    wav = _clip(SECONDS) if not (RUNS / f"input_{int(SECONDS)}s.wav").exists() else str(RUNS / f"input_{int(SECONDS)}s.wav")
    engine, moshi = _engine(slots=slots)
    p = plan.personaplex()
    prompt, cond = moshi.prompt(VOICE, TEXT)
    results = []
    for n in [int(x) for x in sessions.split(",")]:
        frames = int(seconds / period)
        clips = [_frames(wav, offset_frames=(7 * i) % 100) for i in range(n)]
        sent: dict[int, list[float]] = {}
        got: dict[int, list[float]] = {}
        rids = []

        def on(rid):
            def f(e):
                if e[0] == "output" and e[2] == "mimi_dec.pcm":
                    got[rid].append(time.perf_counter())
            return f

        for i in range(n):
            # Each call opens with its system prompt; the prompts run before the clock starts.
            rid = engine.submit(p, {"moshi": ("tokens", prompt)}, {"moshi": {**moshi.sampling, "temperature": 0.8}},
                                conds={"moshi": cond})
            engine.callbacks[rid] = on(rid)
            sent[rid], got[rid] = [], []
            rids.append(rid)
        # Let the prompts prefill before the first frame.
        t = time.perf_counter()
        while time.perf_counter() - t < 5.0 and engine.step():
            pass
        start = time.perf_counter()
        for f in range(frames):
            due = start + f * period
            while (now := time.perf_counter()) < due:
                engine.step()
            for i, rid in enumerate(rids):
                engine.append(rid, "mic", [(("bytes", clips[i][f % len(clips[i])]), 1)])
                sent[rid].append(now)
            engine.step()
        for rid in rids:
            engine.close(rid, "mic")
        t = time.perf_counter()
        while len(engine) and time.perf_counter() - t < 20:
            engine.step()
            time.sleep(0.001)
        # Frame f's audio is the pcm element f; late when it came more than a period after frame f was given.
        lat = []
        for rid in rids:
            k = min(len(sent[rid]), len(got[rid]))
            lat.extend(g - s for s, g in zip(sent[rid][:k], got[rid][:k]))
        lat = np.array(lat) * 1e3
        short = sum(len(sent[rid]) - len(got[rid]) for rid in rids)
        r = {"sessions": n, "frames": frames, "seconds": seconds, "pcm_frames": int(sum(len(got[rid]) for rid in rids)),
             "missing_pcm_frames": int(short), "latency_ms": {"p50": float(np.percentile(lat, 50)), "p90": float(np.percentile(lat, 90)),
                                                              "p99": float(np.percentile(lat, 99)), "max": float(lat.max())},
             "late": int((lat > period * 1e3).sum()), "late_fraction": float((lat > period * 1e3).mean())}
        print(json.dumps(r), flush=True)
        results.append(r)
        for rid in rids:
            engine.callbacks.pop(rid, None)
    (RUNS / "bench.json").write_text(json.dumps(results, indent=1))
    volume.commit()
    return json.dumps(results, indent=1)


@app.function(image=omni_image, timeout=600, **common)
def peek() -> str:
    out = []
    for f in sorted(RUNS.glob("*")) if RUNS.exists() else []:
        out.append(f"{f.name} {f.stat().st_size}")
        if f.suffix == ".json":
            out.append(f.read_text()[:4000])
    return "\n".join(out) or "nothing yet"
