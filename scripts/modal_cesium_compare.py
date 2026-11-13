"""Qwen3-Omni head to head on a Modal machine: vLLM-Omni, then cesium, measured by both engines' clients.

    modal run --detach scripts/modal_cesium_compare.py --gpu 'H100!:2' --engines vllm-omni-official,cesium

Results are written to the volume as they come, at cesium/compare/<GPU>x<count><tag>.json (the run outlives a
client that loses its connection); the ones kept are in bench/results/qwen3-omni/.  'H100!' pins the card:
Modal may serve a plain H100 request with H200s.

vLLM-Omni 0.32.0 lives in its own venv (torch 2.13, CUDA 13) beside cesium's (torch 2.8).  Each server is
started in the container, warmed up, then driven by cesium.bench.client (first audio, real-time factor,
the silence a listener hears) and by `vllm bench serve --omni --backend openai-chat-omni` (vLLM-Omni's own
TTFP and audio RTF on its random 2500-in / 900-out workload).
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

from modal_gpu import ROOT, hf_cache
from modal_gpu import image as cesium_image

MODEL = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
VLLM = "/root/vllm-venv"
image = (
    # Its thinker imports OpenCV, which needs libGL; its audio paths need ffmpeg.
    cesium_image.apt_install("libgl1", "libglib2.0-0", "ffmpeg", "wget", "ninja-build")
    # Its two-GPU deploy compiles kernels when it sizes the KV cache: nvcc, the CUDA 13 headers, ninja.
    .run_commands(
        "wget -q https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/cuda-keyring_1.1-1_all.deb",
        "export PATH=/usr/sbin:/sbin:$PATH && dpkg -i cuda-keyring_1.1-1_all.deb && apt-get update -q"
        " && apt-get install -y -q cuda-toolkit-13-0",
    )
    .env(
        {
            "CUDA_HOME": "/usr/local/cuda",
            "PATH": "/usr/local/cuda/bin:/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        }
    )
    .run_commands(
        "pip install uv",
        f"uv venv --python 3.12 --seed {VLLM}",
        f"{VLLM}/bin/python -m pip install -q uv",
        f"{VLLM}/bin/uv pip install --python {VLLM}/bin/python 'vllm==0.32.0' 'vllm-omni==0.32.0' --torch-backend=cu130",
    )
    .add_local_dir(ROOT / "python" / "cesium" / "bench", "/root/bench", ignore=["**/__pycache__"])
    .add_local_python_source("modal_gpu")  # this module imports it in the container too
)
app = modal.App("cesium-compare", image=image)
PORT = 8091
WARM = "Say hello in one short sentence."
PROMPTS = [
    "In two sentences, what is a page table?",
    "Tell me a short story about a lighthouse keeper who finds a message in a bottle.",
]


def _up(proc, log: str) -> None:
    import time

    import httpx

    for _ in range(180):  # fifteen minutes: two H100s are not cheap to wait on
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        if proc.poll() is not None:
            raise RuntimeError(f"server died:\n{Path(log).read_text()[-4000:]}")
        time.sleep(5)
    raise RuntimeError(f"server never came up:\n{Path(log).read_text()[-4000:]}")


def _kill(*patterns: str) -> None:
    """Kill every process whose command line has one of the patterns (the image has no pkill)."""
    import os
    import signal
    import time

    me = os.getpid()
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode()
        except OSError:
            continue
        if int(pid) != me and any(p in cmd for p in patterns):
            try:
                os.kill(int(pid), signal.SIGKILL)
            except OSError:
                pass
    time.sleep(5)


def _ours(levels: list[int], save) -> list[dict]:
    import subprocess

    base = [
        "python",
        "-m",
        "bench.client",
        "--workload",
        "spoken-chat",
        "--model",
        MODEL,
        "--url",
        f"http://127.0.0.1:{PORT}",
        "--set",
        'audio={"format": "wav", "voice": "Ethan"}',
        "--set",
        'speaker="Ethan"',
        "--set",
        "temperature=0",
    ]
    subprocess.run(base + ["--sessions", "1", "--text", WARM], check=True, capture_output=True, cwd="/root")
    results = []
    for c in levels:
        r = subprocess.run(
            base + ["--sessions", str(c * len(PROMPTS)), "--text", *PROMPTS],
            capture_output=True,
            text=True,
            cwd="/root",
        )
        results.append(json.loads(r.stdout) if r.returncode == 0 else {"concurrency": c, "error": r.stderr[-3000:]})
        save(results)
    return results


def _theirs(levels: list[int], out: str, save) -> list[dict]:
    """vllm bench serve, their workload: random 2500 tokens in, 900 out ignoring the end, text and audio."""
    import subprocess

    results = []
    for c in levels:
        name = f"c{c}.json"
        cmd = [
            f"{VLLM}/bin/vllm",
            "bench",
            "serve",
            "--omni",
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
            "--model",
            MODEL,
            "--endpoint",
            "/v1/chat/completions",
            "--backend",
            "openai-chat-omni",
            "--dataset-name",
            "random",
            "--num-prompts",
            str(max(2 * c, 4)),
            "--max-concurrency",
            str(c),
            "--random-input-len",
            "2500",
            "--random-output-len",
            "900",
            "--ignore-eos",
            "--extra-body",
            '{"modalities": ["text", "audio"]}',
            "--percentile-metrics",
            "ttft,e2el,audio_ttfp,audio_rtf",
            "--save-result",
            "--result-dir",
            out,
            "--result-filename",
            name,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            results.append({"concurrency": c, "error": (r.stdout + r.stderr)[-3000:]})
            save(results)
            continue
        data = json.loads((Path(out) / name).read_text())
        results.append(
            {
                "concurrency": c,
                **{
                    k: v
                    for k, v in data.items()
                    if any(
                        m in k
                        for m in (
                            "audio_ttfp",
                            "audio_rtf",
                            "ttft",
                            "e2el",
                            "completed",
                            "duration",
                            "request_throughput",
                        )
                    )
                },
            }
        )
        save(results)
    return results


calls_image = image.add_local_file(ROOT / "scripts" / "vllm_omni_calls.py", "/root/vllm_omni_calls.py")
PERSONAPLEX = "/vol/personaplex-7b-v1"


@app.function(
    image=calls_image,
    gpu="H100!",
    cpu=8,
    timeout=2400,
    volumes={"/vol": modal.Volume.from_name("hf-models"), "/root/.cache/huggingface": hf_cache},
)
def calls(
    levels: list[int], sessions: int, util: float, seconds: float = 30.0, repeats: int = 1, workload: str = "call"
) -> dict:
    """PersonaPlex full duplex on vLLM-Omni, one H100: its own deploy (`personaplex.yaml`) with room for `sessions`
    calls as its notes say to make it (max_sessions and both stages' max_num_seqs raised together, stage 0 to a
    CUDA-graph size, at `util` of the card), its own client, and the ruler's `call` workload and readings."""
    import subprocess
    import sys
    import uuid

    import torch

    sys.path.insert(0, "/root")
    from bench import ruler
    from bench.workload import Workload

    w = Workload.load(workload)
    # vLLM-Omni numbers its audio one frame behind cesium: its frame t is the acoustic frame t, put together from
    # step t and step t + 1 (stage_input_processors/personaplex.py drops the last frame for it), where cesium's
    # frame t is what step t made whole, the acoustic frame t - 1, as the reference numbers it.  Both hand a
    # listener the same sound after the same step, so its position p is due a frame later than cesium's p.
    period = 1 / w.clocks["audio"].rate
    clocks = {
        "audio": ruler.Clock(w.clocks["audio"].start + period, w.clocks["audio"].rate, w.clocks["audio"].tolerance)
    }
    deploy = "/tmp/personaplex.yaml"
    edit = (
        "import yaml, vllm_omni, pathlib, sys\n"
        "d = yaml.safe_load((pathlib.Path(vllm_omni.__file__).parent / 'deploy/personaplex.yaml').read_text())\n"
        f"d['duplex_session']['max_sessions'] = {sessions}\n"
        f"d['stages'][0]['max_num_seqs'] = {sessions}\n"
        f"d['stages'][0]['gpu_memory_utilization'] = {util}\n"
        f"d['stages'][1]['max_num_seqs'] = {sessions + 2}\n"
        f"d['stages'][1]['gpu_memory_utilization'] = {round(0.92 - util, 2)}\n"
        f"pathlib.Path('{deploy}').write_text(yaml.safe_dump(d))\n"
        "print(vllm_omni.__version__)"
    )
    version = subprocess.run(
        [f"{VLLM}/bin/python", "-c", edit], capture_output=True, text=True, check=True
    ).stdout.strip()
    out = {
        "gpu": torch.cuda.get_device_name(),
        "vllm_omni": version,
        "workload": {"name": w.name, "hash": w.hash},
        "clock": "a frame later than the workload's: see the note in scripts/modal_cesium_compare.py::calls",
        "deploy": Path(deploy).read_text(),
        "runs": [],
    }
    log = "/tmp/vllm-omni.log"
    cmd = [
        f"{VLLM}/bin/vllm",
        "serve",
        PERSONAPLEX,
        "--omni",
        "--deploy-config",
        deploy,
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
    ]
    with open(log, "w") as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
    try:
        _up(proc, log)
        nonce = uuid.uuid4().hex
        for n in [1, *levels]:  # the first, of one call, is the warm-up; it is kept apart
            each = []
            for k in range(1 if n == 1 else repeats):
                length = min(seconds, 10.0) if n == 1 else seconds  # the warm-up is short whatever the calls are
                rec = f"/tmp/calls-{n}-{k}.json"
                r = subprocess.run(
                    [
                        f"{VLLM}/bin/python",
                        "/root/vllm_omni_calls.py",
                        "--url",
                        f"ws://127.0.0.1:{PORT}/v1/realtime?duplex=1",
                        "--model",
                        PERSONAPLEX,
                        "--sessions",
                        str(n),
                        "--seconds",
                        str(length),
                        "--clip",
                        "/vol/personaplex-runs/input_30s.wav",
                        "--persona",
                        w.inputs[0],
                        "--nonce",
                        f"{nonce}/{n}/{k}",
                        "--stagger",
                        str(w.stagger),
                        "--within",
                        str(w.within),
                        "--out",
                        rec,
                    ],
                    capture_output=True,
                    text=True,
                )
                if r.returncode:
                    each.append({"error": r.stderr[-2000:]})
                    continue
                got = json.loads(Path(rec).read_text())
                records = [ruler.Record(s, "audio", pos, t, c) for s, pos, t, c in got["records"]]
                first = sorted((pos, round(t, 4)) for s, pos, t, _ in got["records"] if s == 0)[:4]
                each.append(
                    {
                        "on_time": ruler.on_time(records, clocks, n),
                        "failed": got["failed"],
                        "lateness": ruler.spread(ruler.lateness(records, clocks)),
                        "late": ruler.late(records, clocks),
                        "frames": sum(r.n for r in records),
                        "client_lag": ruler.spread(got["lag"]),
                        "first_of_call_0": first,
                    }
                )
                print(n, json.dumps(each[-1])[:500], flush=True)
            out["runs"].append({"sessions": n, "each": each})
        out["warm_up"] = out["runs"][0]
        out["runs"] = out["runs"][1:]
    except Exception as e:  # noqa: BLE001
        text = Path(log).read_text()
        out["error"] = str(e)[-1500:] + "\n--- log ---\n" + text[-6000:]
    finally:
        proc.terminate()
        proc.wait(timeout=120)
        _kill("StageEngineCoreProc", "vllm serve")
    return out


@app.function(timeout=600)
def look(command: str) -> str:
    """A shell command in the image, on a CPU: what vLLM-Omni ships (its deploy files, its clients)."""
    import subprocess

    r = subprocess.run(command, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr)[-60000:]


@app.function(timeout=2 * 3600, volumes={"/root/.cache/huggingface": hf_cache})
def fetch() -> str:
    """The weights into the volume, on a CPU: two H100s are not for waiting on a download."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
    hf_cache.commit()
    return path


@app.function(gpu="H200", timeout=4 * 3600, volumes={"/root/.cache/huggingface": hf_cache})
def compare(
    levels: list[int], engines: list[str], tag: str = "", theirs: bool = True, other_levels: list[int] | None = None
) -> dict:
    """`other_levels`: the levels for the engines that are not cesium, when they differ (a level run twice is two runs)."""
    import os
    import subprocess

    import torch
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
    hf_cache.commit()
    out = {"gpu": torch.cuda.get_device_name()}
    out["gpus"] = torch.cuda.device_count()
    where = Path("/root/.cache/huggingface/cesium/compare") / f"{out['gpu'].split()[-1]}x{out['gpus']}{tag}.json"
    where.parent.mkdir(parents=True, exist_ok=True)
    if where.exists():  # what earlier runs measured stays; the engines run now replace theirs
        out = {**json.loads(where.read_text()), **{k: v for k, v in out.items()}}
        for engine in engines:
            out.pop(engine, None)

    def keep(engine: str, part: str):
        def save(results):
            out.setdefault(engine, {})[part] = results
            where.write_text(json.dumps(out, indent=2))
            hf_cache.commit()

        return save

    for engine in engines:
        log = f"/tmp/{engine}.log"
        env = dict(os.environ)
        if engine == "cesium":
            # The GPUs vLLM-Omni's deploy has: the thinker on cuda:0, the talker and code2wav on cuda:1.
            device = "cuda:0,cuda:1" if out["gpus"] > 1 else "cuda"
            cmd = [
                "cesium",
                "serve",
                MODEL,
                "--pipeline",
                "qwen3-omni",
                "--device",
                device,
                "--host",
                "127.0.0.1",
                "--port",
                str(PORT),
            ]
        elif engine == "vllm-omni-official":
            # Its default deploy, qwen3_omni_moe.yaml, as its recipe serves it: the thinker on cuda:0, the talker
            # and code2wav on cuda:1 ("verified on 2x H100").
            cmd = [f"{VLLM}/bin/vllm", "serve", MODEL, "--omni", "--host", "127.0.0.1", "--port", str(PORT)]
        else:
            # Every stage on the one GPU, with its H200 profile's memory split.
            overrides = {
                "0": {"devices": "0", "gpu_memory_utilization": 0.60},
                "1": {"devices": "0", "gpu_memory_utilization": 0.22},
                "2": {"devices": "0", "gpu_memory_utilization": 0.10},
            }
            cmd = [
                f"{VLLM}/bin/vllm",
                "serve",
                MODEL,
                "--omni",
                "--host",
                "127.0.0.1",
                "--port",
                str(PORT),
                "--stage-overrides",
                json.dumps(overrides),
            ]
            if engine == "vllm-omni-mrv2":
                import glob

                cmd += [
                    "--deploy-config",
                    glob.glob(f"{VLLM}/lib/python3.12/site-packages/vllm_omni/deploy/qwen3_omni_moe_mrv2.yaml")[0],
                ]
        with open(log, "w") as f:
            proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        try:
            _up(proc, log)
            _ours(levels if engine == "cesium" or not other_levels else other_levels, keep(engine, "ours"))
            if theirs:
                _theirs(levels, f"/tmp/bench-{engine}", keep(engine, "theirs"))
        except Exception as e:  # noqa: BLE001  (report it and go on to the next engine)
            text = Path(log).read_text()
            hits = [
                line for line in text.splitlines() if any(w in line for w in ("Error", "error", "CUDA out", "memory"))
            ]
            keep(engine, "error")(str(e)[-2000:] + "\n--- log ---\n" + "\n".join(hits[:60]))
        finally:
            proc.terminate()
            proc.wait(timeout=120)
            _kill("StageEngineCoreProc", "vllm serve", "cesium serve")  # vLLM-Omni's stage engines outlive its server
    return out


@app.function(gpu="H200", timeout=1800, volumes={"/root/.cache/huggingface": hf_cache})
def start_log(overrides: str) -> str:
    """Start vLLM-Omni alone and return why it does not come up (or that it does)."""
    import subprocess
    import time

    import httpx

    head = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout[:900]
    with open("/tmp/v.log", "w") as log:
        proc = subprocess.Popen(
            [f"{VLLM}/bin/vllm", "serve", MODEL, "--omni", "--port", str(PORT), "--stage-overrides", overrides],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    up = False
    for _ in range(300):
        time.sleep(5)
        try:
            up = httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200
        except httpx.HTTPError:
            pass
        if up or proc.poll() is not None:
            break
    proc.kill()
    _kill("StageEngineCoreProc", "vllm serve")
    text = Path("/tmp/v.log").read_text()
    hits = [
        line for line in text.splitlines() if any(w in line for w in ("Error", "error", "CUDA", "memory", "Memory"))
    ]
    return head + f"\nUP={up}\n" + "\n".join(hits[:80]) + "\n----\n" + text[-5000:]


@app.local_entrypoint()
def main(
    levels: str = "1,4,8,16",
    engines: str = "vllm-omni,cesium",
    gpu: str = "",
    why: bool = False,
    tag: str = "",
    theirs: bool = True,
    other_levels: str = "",
):
    opts = {"gpu": gpu} if gpu else {}
    if why:
        overrides = {
            "0": {"devices": "0", "gpu_memory_utilization": 0.60},
            "1": {"devices": "0", "gpu_memory_utilization": 0.22},
            "2": {"devices": "0", "gpu_memory_utilization": 0.10},
        }
        print(start_log.with_options(**opts).remote(json.dumps(overrides)))
        return
    result = compare.with_options(**opts).remote(
        [int(c) for c in levels.split(",")],
        engines.split(","),
        tag,
        theirs,
        [int(c) for c in other_levels.split(",")] if other_levels else None,
    )
    out = (
        ROOT
        / "bench"
        / "results"
        / "ruler"
        / f"qwen3-omni-compare-{result['gpu'].split()[-1]}x{result['gpus']}{tag}.json"
    )
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=2)[:6000], f"\n{out}")


@app.local_entrypoint()
def personaplex(
    levels: str = "8,16,24",
    sessions: int = 24,
    util: float = 0.75,
    repeats: int = 1,
    workload: str = "call",
    tag: str = "",
    seconds: float = 30.0,
):
    """modal run scripts/modal_cesium_compare.py::personaplex: vLLM-Omni's PersonaPlex, full duplex, on one H100."""
    result = calls.remote([int(n) for n in levels.split(",")], sessions, util, seconds, repeats, workload)
    out = (
        ROOT
        / "bench"
        / "results"
        / "ruler"
        / f"personaplex-{workload}-vllm-omni-{result['gpu'].replace(' ', '-')}-{sessions}{tag}.json"
    )
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "deploy"}, indent=1)[:8000], f"\n{out}")
