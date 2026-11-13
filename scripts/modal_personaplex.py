"""PersonaPlex on Modal: the weights into a volume, the reference against cesium on real weights, and how many
full-duplex sessions one H100 holds with no frame late.

Usage, from the repository root:
    modal run scripts/modal_personaplex.py::download --hf-token $HF_TOKEN   # once: 17 GB into the hf-models volume
    modal run scripts/modal_personaplex.py::reference --hf-token $HF_TOKEN  # H100: NVIDIA's own loop, greedy, a transcript
    modal run scripts/modal_personaplex.py::evaluate --sessions 1,8,16,32,64  # H100: cesium against that transcript, then
                                                                           # N real-time calls at once, frames late per N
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
REPO = "/workspace/cesium"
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

# cesium with kyutai's moshi for Mimi; the Rust core is built in the image.
cesium_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "build-essential", "libopus-dev")
    .run_commands("curl https://sh.rustup.rs -sSf | sh -s -- -y --profile minimal")
    .env(
        {
            "PATH": "/root/.cargo/bin:/usr/local/bin:/usr/bin:/bin",
            "HF_HOME": str(VOLUME_PATH / "hf"),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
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
        "uvicorn",
        "maturin>=1.7,<2",
        "moshi==0.2.13",
        "sentencepiece",
        "sphn",
    )
    .add_local_file(ROOT / "pyproject.toml", f"{REPO}/pyproject.toml", copy=True)
    .add_local_file(ROOT / "Cargo.toml", f"{REPO}/Cargo.toml", copy=True)
    .add_local_file(ROOT / "Cargo.lock", f"{REPO}/Cargo.lock", copy=True)
    .add_local_file(ROOT / "README.md", f"{REPO}/README.md", copy=True)
    .add_local_file(ROOT / "LICENSE", f"{REPO}/LICENSE", copy=True)
    .add_local_dir(ROOT / "core", f"{REPO}/core", copy=True, ignore=["**/target/**"])
    .add_local_dir(ROOT / "python", f"{REPO}/python", copy=True, ignore=["**/__pycache__", "**/*.so"])
    .run_commands(f"cd {REPO} && pip install --no-build-isolation --no-deps -e .")
)

# NVIDIA's fork of moshi, as they ship it: the reference.
reference_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libopus-dev")
    .env({"HF_HOME": str(VOLUME_PATH / "hf")})
    .pip_install("torch==2.9.1", "huggingface_hub", "safetensors")
    .run_commands(
        f"git clone --depth 1 {PERSONAPLEX_GIT} /workspace/personaplex && pip install /workspace/personaplex/moshi"
    )
)

app = modal.App("personaplex-on-cesium")


@app.function(image=download_image, timeout=3 * 3600, **common)
def download(hf_token: str) -> str:
    """The checkpoint, Mimi, the tokenizer and the voices into the volume (the token stays in this process)."""
    import os

    os.environ["HF_TOKEN"] = hf_token
    MODEL.mkdir(parents=True, exist_ok=True)
    files = [
        "config.json",
        "model.safetensors",
        "tokenizer-e351c8d8-checkpoint125.safetensors",
        "tokenizer_spm_32k_3.model",
        "voices.tgz",
    ]
    subprocess.run(["hf", "download", HF_REPO, *files, "--local-dir", str(MODEL)], check=True)
    volume.commit()
    return "\n".join(
        sorted(f"{p.relative_to(VOLUME_PATH)} {p.stat().st_size}" for p in MODEL.rglob("*") if p.is_file())
    )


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


@app.function(image=reference_image, gpu="H100!", timeout=1800, **common)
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
        [
            "python",
            "-m",
            "moshi.offline",
            "--voice-prompt",
            f"{VOICE}.pt",
            "--text-prompt",
            TEXT,
            "--input-wav",
            wav,
            "--output-wav",
            str(out_wav),
            "--output-text",
            str(out_text),
            "--greedy",
            "--moshi-weight",
            str(MODEL / "model.safetensors"),
            "--mimi-weight",
            str(MODEL / "tokenizer-e351c8d8-checkpoint125.safetensors"),
            "--tokenizer",
            str(MODEL / "tokenizer_spm_32k_3.model"),
            "--voice-prompt-dir",
            str(voices),
        ],
        check=True,
        env=env,
        cwd="/workspace/personaplex",
    )
    took = time.perf_counter() - t0
    volume.commit()
    tokens = json.loads(out_text.read_text())
    return f"{len(tokens)} frames in {took:.1f}s (model load included): {' '.join(tokens[:40])!r}"


def _engine(slots: int, dtype=None, memory: float = 0.8):
    """cesium's engine on the device with the three steppers."""
    import os

    import torch

    from cesium.engine import Engine, chunk_for
    from cesium.models.moshi import MimiDecoder, MimiEncoder, Moshi

    moshi = Moshi(str(MODEL), dtype=dtype, max_batch_size=slots)
    steppers = [MimiEncoder(str(MODEL), slots=slots), moshi, MimiDecoder(str(MODEL), slots=slots)]
    engine = Engine("cuda", memory=memory, chunk_bytes=chunk_for(steppers))
    for s in steppers:
        t = time.perf_counter()
        engine.add(s)
        print(f"{s.manifest.name} bound in {time.perf_counter() - t:.1f}s", flush=True)
    return engine, moshi


def _frames(wav: str, offset_frames: int = 0):
    """The clip's frames of PCM16 bytes, from `offset_frames` on, wrapping around."""
    import wave

    import numpy as np

    from cesium.models.moshi import FRAME

    with wave.open(wav) as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    n = len(pcm) // FRAME
    frames = [pcm[i * FRAME : (i + 1) * FRAME].tobytes() for i in range(n)]
    return frames[offset_frames:] + frames[:offset_frames]


def _check(engine, moshi, wav: str) -> dict:
    """cesium, greedy, over the clip the reference ran: how many frames of text agree before they part."""
    import sentencepiece

    from cesium import pipeline

    ref = json.loads((RUNS / "reference.json").read_text())
    sp = sentencepiece.SentencePieceProcessor(str(MODEL / "tokenizer_spm_32k_3.model"))
    p = pipeline.personaplex()
    prompt, cond = moshi.prompt(VOICE, TEXT)
    events: list = []
    session = engine.open(
        p,
        {"moshi": ("tokens", prompt)},
        {"moshi": {**moshi.sampling, "temperature": 0.0}},
        conds={"moshi": cond},
        on_event=events.append,
    )
    frames = _frames(wav)
    t0 = time.perf_counter()
    for f in frames:
        t = time.perf_counter()
        while time.perf_counter() - t < 30:  # the microphone's window holds a few seconds: the rest as they are taken
            try:
                engine.append(session, "mic", [(("bytes", f), 1)])
                break
            except ValueError as e:
                if "room" not in str(e):
                    print(f"append: {e}", flush=True)
                    t -= 30
                engine.step()
        else:
            print("the microphone could not be given its frame: the call is stuck or over", flush=True)
            break
    engine.close(session, "mic")
    while len(engine) and time.perf_counter() - t0 < 300:
        engine.step()
    took = time.perf_counter() - t0
    text = [e[5][1][0] for e in events if e[0] == "output" and e[2] == "moshi.text"]
    names = {0: "EPAD", 1: "BOS", 2: "EOS", 3: "PAD"}
    said = [names.get(t, sp.id_to_piece(t).replace("\u2581", " ")) for t in text if t != moshi.end_token]
    # The reference writes a frame complete a step after cesium says its text: the texts line up shifted by one.
    agree = 0
    for a, b in zip(said, ref[1:]):
        if a != b:
            break
        agree += 1
    result = {
        "frames": len(frames),
        "cesium_text_frames": len(said),
        "reference_text_frames": len(ref),
        "agree_prefix": agree,
        "equal_total": sum(a == b for a, b in zip(said, ref[1:])),
        "pcm_frames": sum(1 for e in events if e[0] == "output" and e[2] == "mimi_dec.pcm"),
        "seconds_for_clip": took,
        "cesium": said,
        "reference": ref[1:],
        "ended": events[-1][0] if events else None,
    }
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def _bench(engine, moshi, wav: str, n: int, seconds: float, spread: bool = False, profile: bool = False) -> dict:
    """N calls at once, each a frame every 80 ms in real time: how late each frame's audio comes back.

    A frame is late when its PCM arrives more than a frame after the microphone gave it (the next frame is
    already there).  Sessions share the frame clock, as a server slicing PCM on one clock would have them; with
    `spread`, each call's clock is offset by its share of a frame, as calls that began at random moments are,
    and the microphone carries its clock, so the scheduler holds a batch for the earliest deadline and the
    calls that arrive meanwhile ride along.
    """
    import numpy as np

    from cesium import pipeline
    from cesium.engine import Clock
    from cesium.models.moshi import FRAME, SAMPLE_RATE

    period = FRAME / SAMPLE_RATE
    p = pipeline.personaplex()
    prompt, cond = moshi.prompt(VOICE, TEXT)
    frames = int(seconds / period)
    clips = [_frames(wav, offset_frames=(7 * i) % 100) for i in range(n)]
    sent: dict[int, list[float]] = {}
    got: dict[int, list[float]] = {}
    ended: dict[int, str] = {}
    dropped = 0

    def on_events(events):
        now = time.perf_counter()
        for e in events:
            if e[0] == "output" and e[2] == "mimi_dec.pcm" and e[1] in got:
                got[e[1]].append(now)
            elif e[0] != "output" and e[1] in got:
                ended[e[1]] = e[0] if e[0] == "finished" else f"{e[0]}: {e[2]}"

    engine.on_events = on_events
    # Where the time goes: every stepper's batches, their rows and their seconds, over the run.
    spent = {s.manifest.name: [0, 0, 0.0] for s in engine.steppers}
    # The batches that matter one by one: a stepper's first twelve, and any over 100 ms, as (seconds from the
    # clock's start, rows, ms).
    slow: dict[str, list] = {s.manifest.name: [] for s in engine.steppers}
    originals = {}
    for s in engine.steppers:

        def timed(steps, s=s, step=s.step):
            t = time.perf_counter()
            out = step(steps)
            took = time.perf_counter() - t
            name = s.manifest.name
            spent[name][0] += 1
            spent[name][1] += len(steps)
            spent[name][2] += took
            if spent[name][0] <= 12 or took > 0.1:
                slow[name].append((round(t - start, 3), len(steps), round(took * 1e3, 1)))
            return out

        originals[s.manifest.name] = s.step
        s.step = timed
    sessions = []
    # The clocks start after the prompts have prefilled (a few seconds for many calls); time.monotonic is the
    # engine's clock and perf_counter this script's: the same clock on Linux.
    start = time.monotonic() + 15.0
    phase = [(i * period / n if spread else 0.0) for i in range(n)]
    for i in range(n):
        # Frame f of call i is given at start + phase + f * period; it must be heard, and its answer out, a frame
        # later: the microphone's clock reaches down the graph, the speaker's up it, and the hold leaves each
        # step what the steps after it take.
        clock = Clock(start=start + phase[i] + period, rate=SAMPLE_RATE / FRAME)
        clocks = {"mic": clock, "mimi_dec.pcm": clock} if spread else None
        session = engine.open(
            p,
            {"moshi": ("tokens", prompt)},
            {"moshi": {**moshi.sampling, "temperature": 0.8}},
            clocks=clocks,
            conds={"moshi": cond},
        )
        sent[session], got[session] = [], []
        sessions.append(session)
    # The engine runs on its own thread, as the server runs it; this one is the calls' microphones.
    import faulthandler
    import gc
    import sys
    import threading

    # The interpreter's default switch interval stays: five threads handing the lock over every half millisecond
    # (the server's setting, for one session's answer) left the workers with a tenth of their time at 64 calls.
    gc.collect()
    gc.freeze()
    gc.set_threshold(50_000, 20, 20)
    pauses: list[float] = []
    marks: list[float] = []

    def on_gc(phase, info):
        if phase == "start":
            marks.append(time.perf_counter())
        elif marks:
            pauses.append(time.perf_counter() - marks.pop())

    gc.callbacks.append(on_gc)
    stop = threading.Event()
    thread = threading.Thread(target=engine.run, args=(stop,), name="cesium-engine", daemon=True)
    thread.start()
    # Frames in time order over every call, those due together given together: (when, [(call, frame)]).
    schedule: dict[float, list] = {}
    for i in range(n):
        for f in range(frames):
            schedule.setdefault(round(start + phase[i] + f * period, 6), []).append((i, f))
    import torch

    moshi.trace = []
    stats0 = torch.cuda.memory_stats()
    print(f"N={n}: {len(sessions)} calls opened, free memory {torch.cuda.mem_get_info()[0] >> 30} GiB", flush=True)
    seen, since = 0, start  # nothing is expected before the clock starts
    prof = None
    for k, due in enumerate(sorted(schedule)):
        if profile and k == frames // 2 and prof is None:
            prof = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            )
            prof.__enter__()
        if prof is not None and k == frames // 2 + 25:
            prof.__exit__(None, None, None)
            print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=25), flush=True)
            print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15), flush=True)
            prof = False
        while (left := due - time.monotonic()) > 0:
            time.sleep(min(left, 0.002))
        made = sum(len(v) for v in got.values())
        if made > seen:
            seen, since = made, time.monotonic()
        elif time.monotonic() - since > 15 and k > 0:
            # Nothing has come out for fifteen seconds: say where every thread is, and give up on this N.
            print(
                f"N={n}: stalled at frame time {k}: {made} pcm frames out, {len(engine)} sessions, flying {engine.flying}",
                flush=True,
            )
            faulthandler.dump_traceback(file=sys.stderr)
            break
        now = time.perf_counter()
        for i, f in schedule[due]:
            session = sessions[i]
            try:
                engine.append(session, "mic", [(("bytes", clips[i][f % len(clips[i])]), 1)])
                sent[session].append(now)
            except ValueError:
                dropped += 1  # the window is full: the call is more than five seconds behind
        if k % 125 == 0:
            print(
                f"N={n}: {k} frame times in, {sum(len(v) for v in got.values())} pcm frames out, "
                f"{len(engine)} sessions, {len(ended)} ended",
                flush=True,
            )
    for session in sessions:
        try:
            engine.close(session, "mic")
        except ValueError:
            pass  # a call that already failed
    t = time.perf_counter()
    while len(engine) and time.perf_counter() - t < 30:
        time.sleep(0.01)
    print(f"N={n}: done, {len(engine)} sessions left, ended {sorted(set(ended.values()))}", flush=True)
    for session in sessions:
        if session not in ended:
            engine.abort(session)  # a call that did not end in time is hung up on, so the next run starts clean
    stop.set()
    thread.join()
    gc.callbacks.remove(on_gc)
    engine.on_events = None
    for s in engine.steppers:
        s.step = originals[s.manifest.name]
    lat = []
    for session in sessions:
        k = min(len(sent[session]), len(got[session]))
        lat.extend(g - s for s, g in zip(sent[session][:k], got[session][:k]))
    stats1 = torch.cuda.memory_stats()
    # The allocator's trips to the driver during the run: each cudaMalloc is a device-wide wait, a spike.
    allocator = {
        k: int(stats1.get(k, 0) - stats0.get(k, 0))
        for k in ("num_device_alloc", "num_device_free", "num_alloc_retries")
    }
    # The worst frame of every frame time, to see when the spikes come (every page? every so often? once?).
    by_frame = []
    for f in range(frames):
        worst = max(
            (
                got[session][f] - sent[session][f]
                for session in sessions
                if f < min(len(sent[session]), len(got[session]))
            ),
            default=float("nan"),
        )
        by_frame.append(round(worst * 1e3, 1))
    lat = np.array(lat or [float("nan")]) * 1e3
    r = {
        "sessions": n,
        "allocator": allocator,
        "worst_by_frame_ms": by_frame,
        "batches": slow,
        "steps": moshi.trace,
        "frames_per_session": frames,
        "seconds": seconds,
        "spread": spread,
        "pcm_frames": int(sum(len(got[session]) for session in sessions)),
        "missing_pcm_frames": int(sum(len(sent[session]) - len(got[session]) for session in sessions)),
        "latency_ms": {
            "p50": float(np.percentile(lat, 50)),
            "p90": float(np.percentile(lat, 90)),
            "p99": float(np.percentile(lat, 99)),
            "max": float(lat.max()),
        },
        "late": int((lat > period * 1e3).sum()),
        "late_fraction": float((lat > period * 1e3).mean()),
        "dropped_frames": dropped,
        "ended": sorted(set(ended.values())),
        "gc": {"collections": len(pauses), "max_pause_ms": 1e3 * max(pauses, default=0.0)},
        "steppers": {
            k: {"batches": v[0], "rows": v[1], "ms_per_launch": 1e3 * v[2] / max(v[0], 1)} for k, v in spent.items()
        },
    }
    print(json.dumps(r), flush=True)
    return r


@app.function(image=reference_image, timeout=600, **common)
def clip(seconds: float = 30.0) -> str:
    """The callers' voice into the volume: the first `seconds` of the reference's test clip."""
    out = _clip(seconds)
    volume.commit()
    return out


@app.function(image=cesium_image.pip_install("httpx", "uvicorn[standard]"), gpu="H100!", cpu=8, timeout=2400, **common)
def ruler(runs: list[dict], slots: int = 128, commit: str = "", journal: bool = True) -> str:
    """`cesium bench personaplex` on one H100 (plan/BENCH.md): `cesium serve` in a process of its own with `slots`
    calls' room, and the ruler in another, calling it over /v1/realtime.  `runs`: one server, several
    workloads against it in turn, each {"workload", "levels", "repeats", "request": {...}, "tag"}; the callers
    speak the reference's test clip.  The results, as JSON, by tag."""
    import json
    import os
    import time
    import urllib.request

    from cesium.bench.workload import HERE

    _voices()
    env = {**os.environ, "CESIUM_COMMIT": commit, "PYTHONUNBUFFERED": "1"} | (
        {"CESIUM_JOURNAL": "1"} if journal else {}
    )
    server = subprocess.Popen(
        [
            "cesium",
            "serve",
            str(MODEL),
            "--pipeline",
            "personaplex",
            "--sessions",
            str(slots),
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        cwd=REPO,
        env=env,
    )
    out = {}
    try:
        t0 = time.time()
        while True:
            try:
                urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2)
                break
            except OSError:
                if server.poll() is not None or time.time() - t0 > 900:
                    raise RuntimeError("the server did not come up") from None
                time.sleep(2)
        print(f"server up in {time.time() - t0:.0f}s", flush=True)
        for k, run in enumerate(runs):
            workload = json.loads((HERE / f"{run.get('workload', 'call')}.json").read_text())
            workload["request"] |= {"clip": str(RUNS / "input_30s.wav")} | run.get("request", {})
            Path("/tmp/call.json").write_text(json.dumps(workload, indent=2))
            Path("/tmp/result.json").unlink(missing_ok=True)
            print(f"--- {run['tag']}: {run}", flush=True)
            subprocess.run(
                [
                    "cesium",
                    "bench",
                    "personaplex",
                    str(MODEL),
                    "--url",
                    "http://127.0.0.1:8000",
                    "--workload",
                    "/tmp/call.json",
                    "--levels",
                    run["levels"],
                    "--repeats",
                    str(run.get("repeats", 1)),
                    "--unchecked",
                    "--out",
                    "/tmp/result.json",
                    *(["--warmed"] if k else []),
                ],
                check=True,
                cwd=REPO,
                env=env,
            )
            result = json.loads(Path("/tmp/result.json").read_text())
            result["engine"] = {
                "serve": f"cesium serve --pipeline personaplex --sessions {slots}",
                "request": run.get("request", {}),
            }
            out[run["tag"]] = result
    finally:
        server.terminate()
    return json.dumps(out)


@app.function(image=cesium_image, gpu="H100!", cpu=8, timeout=1500, **common)
def evaluate(
    sessions: str = "1,8,16,32,64",
    seconds: float = 30.0,
    slots: int = 128,
    check: bool = True,
    spread: bool = False,
    name: str = "bench",
    also_spread: str = "",
    profile_at: int = 0,
) -> str:
    """One H100, the weights loaded once: cesium against the reference's transcript, then the calls at once.
    Should anything stop, every thread's stack goes to stderr every two minutes."""
    import faulthandler
    import sys

    faulthandler.dump_traceback_later(120, repeat=True, file=sys.stderr)
    wav = str(RUNS / f"input_{int(SECONDS)}s.wav")
    engine, moshi = _engine(slots=slots)
    out = {"check": _check(engine, moshi, wav) if check else None, "bench": []}
    if check:
        (RUNS / "check.json").write_text(json.dumps(out["check"], indent=1, ensure_ascii=False))
        volume.commit()
    for n in [int(x) for x in sessions.split(",")]:
        out["bench"].append(_bench(engine, moshi, wav, n, seconds, spread=spread, profile=(n == profile_at)))
        (RUNS / f"{name}.json").write_text(json.dumps(out["bench"], indent=1))
        volume.commit()
    if also_spread:
        # The same calls with their clocks a share of a frame apart, the microphone carrying its clock.
        out["spread"] = []
        for n in [int(x) for x in also_spread.split(",")]:
            out["spread"].append(_bench(engine, moshi, wav, n, seconds, spread=True))
            (RUNS / f"{name}-spread.json").write_text(json.dumps(out["spread"], indent=1))
            volume.commit()
    return json.dumps(out, indent=1, ensure_ascii=False)


@app.function(image=cesium_image, gpu="A10G", timeout=900, **common)
def probe(graphs: bool = True) -> str:
    """The check on a small card, with every thread's stack dumped every 60 s should it stop; `graphs` false runs
    kyutai's Mimi without its CUDA graphs."""
    import faulthandler
    import logging
    import os
    import sys

    if not graphs:
        os.environ["NO_CUDA_GRAPH"] = "1"
    faulthandler.dump_traceback_later(60, repeat=True, file=sys.stderr)
    logging.basicConfig(level=logging.DEBUG, format="%(threadName)s %(message)s", stream=sys.stdout)
    logging.getLogger("torch").setLevel(logging.WARNING)
    from cesium import pipeline

    wav = str(RUNS / f"input_{int(SECONDS)}s.wav")
    engine, moshi = _engine(slots=4, memory=0.7)
    result = _check(engine, moshi, wav)
    (RUNS / "check.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    volume.commit()
    return json.dumps(result, ensure_ascii=False)


@app.function(image=cesium_image, timeout=600, **common)
def peek() -> str:
    out = []
    for f in sorted(RUNS.glob("*")) if RUNS.exists() else []:
        out.append(f"{f.name} {f.stat().st_size}")
        if f.suffix == ".json":
            out.append(f.read_text()[:4000])
    return "\n".join(out) or "nothing yet"


@app.local_entrypoint()
def bench(
    levels: str = "1,32,64,96,128",
    slots: int = 128,
    seconds: float = 30.0,
    tag: str = "",
    repeats: int = 1,
    workload: str = "call",
    journal: bool = True,
    chunk: int = 0,
    runs: str = "",
):
    """modal run scripts/modal_personaplex.py::bench: cesium bench personaplex, its results into bench/results/ruler/.
    `runs`: several against one server, as JSON, [{"workload", "levels", "repeats", "request", "tag"}, ...]."""
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    todo = (
        json.loads(runs)
        if runs
        else [
            {
                "workload": workload,
                "levels": levels,
                "repeats": repeats,
                "tag": tag,
                "request": {"seconds": seconds} | ({"chunk": chunk} if chunk else {}),
            }
        ]
    )
    for name, result in json.loads(ruler.remote(todo, slots, commit, journal)).items():
        out = (
            ROOT
            / "bench"
            / "results"
            / "ruler"
            / f"personaplex-{result['workload']['name']}-{result['hardware'].replace(' ', '-')}{name}.json"
        )
        head = json.dumps({k: v for k, v in result.items() if k != "records"}, indent=1)
        records = ",\n".join(json.dumps(r, separators=(",", ":")) for r in result["records"])
        out.write_text(f'{head[:-2]},\n "records": [\n{records}\n]}}\n')
        print(out)
