"""cesium command line: serve a model, measure it, or generate once."""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch


def _device(arg: str | None, most: int | None = 1) -> str:
    """The devices asked for; unless said, the machine's: as many of its GPUs as the pipeline spreads over
    (`most`; all of them if None), the first ones CUDA_VISIBLE_DEVICES shows."""
    if arg:
        return arg
    if torch.cuda.is_available():
        n = torch.cuda.device_count() if most is None else min(most, torch.cuda.device_count())
        return ",".join(f"cuda:{i}" for i in range(n)) if n > 1 else "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _hardware(device: str) -> str:
    """The devices by name: "cuda:0,cuda:1 (2 × NVIDIA H100 80GB HBM3)"."""
    cuda = [torch.device(d) for d in device.split(",") if d.startswith("cuda")]
    if not cuda:
        return device
    names = [torch.cuda.get_device_name(d) for d in cuda]
    return f"{device} ({f'{len(names)} × ' if len(names) > 1 else ''}{names[0]})"


def _row(a: argparse.Namespace):
    """The catalog's row for what was asked: the pipeline named, or the one the checkpoint is."""
    from . import catalog

    row = catalog.BY[a.pipeline] if a.pipeline else catalog.find(a.model)
    a.pipeline = row.pipeline
    return row


def _ready(a: argparse.Namespace, row, seconds: float, engine) -> None:
    """What someone who has just started a server needs next, and nothing else: what it serves, a first
    request, how to try it in a browser (the playground, a program of its own in the repository), how to
    measure it, where its page in the docs is."""
    from . import __version__, catalog

    host = "localhost" if a.host in ("0.0.0.0", "::") else a.host
    url = f"{'https' if a.ssl_certfile else 'http'}://{host}:{a.port}"
    arenas = ", ".join(f"{x.nbytes / (1 << 30):.1f} GiB" for x in engine.arenas)
    serves = ", ".join(("ws" + url[4:] if e == "/v1/realtime" else url) + e for e in row.endpoints)
    lines = [("serves", serves)]
    if row.curl:
        lines.append(("try", f"curl {url}{row.curl}"))
    lines.append(("play", f"python playground/app.py --api-base {url}"))
    if row.workload:
        lines.append(("measure", f"cesium bench {row.pipeline} {a.model} --url {url}"))
    lines.append(("docs", f"{catalog.DOCS}/cookbook/{row.pipeline}/"))
    print(
        f"\n  cesium {__version__} · {a.model}\n  {row.makes} · ready in {seconds:.0f} s"
        + (f" · arena {arenas}" if arenas else "")
        + "\n\n"
        + "\n".join(f"  {k:<8} {v}" for k, v in lines)
        + "\n",
        file=sys.stderr,
    )


def _memory(arg: str | list) -> list[int | float]:
    """Per device, in order: a fraction ("0.9") or bytes ("8G"); the last holds for the rest.  What is already
    read is itself."""
    if not isinstance(arg, str):
        return list(arg)
    return [int(float(a[:-1]) * (1 << 30)) if a.endswith(("G", "g")) else float(a) for a in arg.split(",")]


def serve(a: argparse.Namespace) -> None:
    from . import front

    row = _row(a)
    row.check()
    a.device = _device(a.device, row.devices)
    print(f"cesium: {a.model} as {row.pipeline} on {_hardware(a.device)}", file=sys.stderr)
    t0 = time.perf_counter()
    with importlib.import_module(f".{row.server}", __package__).serving(a) as (app, engine):
        _ready(a, row, time.perf_counter() - t0, engine)
        front.serve(app, engine, a.host, a.port, a.shutdown_timeout, a.ssl_keyfile, a.ssl_certfile)


def generate(a: argparse.Namespace) -> None:
    row = _row(a)
    row.check()
    a.device = _device(a.device, row.devices)
    if row.pipeline == "h3":
        return generate_h3(a)
    from . import pipeline
    from .engine import Engine, chunk_for
    from .models import decoder
    from .tokenizer import Detokenizer, Tokenizer

    lm = decoder(
        a.model,
        max_num_batched_tokens=a.max_num_batched_tokens,
        dtype=torch.float32 if a.device.startswith("cpu") else None,
    )  # pages are sized here, before the device is known
    engine = Engine(a.device, a.memory, chunk_for([lm]))
    t0 = time.perf_counter()
    engine.add(lm)
    tok = Tokenizer(lm.path)
    print(f"loaded in {time.perf_counter() - t0:.1f}s on {engine.device}", file=sys.stderr)
    text = tok.chat([{"role": "user", "content": a.prompt}]) if a.chat else a.prompt
    prompt = tok.encode(text)
    detok = Detokenizer(tok)
    n = 0
    t0 = time.perf_counter()

    def on_event(e):
        nonlocal n
        if e.kind == "output":
            n += 1
            sys.stdout.write(detok.push(e.data[0]))
            sys.stdout.flush()

    sampling = {"max_new": a.max_new, "temperature": a.temperature, "eos": sorted(tok.eos | set(lm.cfg.eos))}
    node = lm.manifest.name  # a cesium checkpoint's thinker, too
    engine.open(pipeline.llm(node), {node: ("tokens", prompt)}, {node: sampling}, on_event=on_event)
    while engine.step():
        pass
    dt = time.perf_counter() - t0
    print(f"\n{n} tokens in {dt:.2f}s ({n / dt:.1f} tok/s)", file=sys.stderr)


@contextmanager
def h3_engine(
    a: argparse.Namespace, canvas=None, keyframes: bool = False, largest=None, ref2va: bool = False
) -> Iterator[tuple]:
    """An engine with MiniMax-H3's steppers bound, as `cesium generate` and `cesium serve` run it: (engine, (encoder,
    transformer, decoder, vision, conditioner)), the last two None without media (`keyframes` or `ref2va`).  On
    several devices the transformer and the decoder are split over all of them, a worker process each; the
    encoder, the vision tower and the conditioner, which see a request once, run on the first, where the
    transformer's pages are.  `canvas`: a request's that names none,
    `a`'s unless said; `largest`: the largest one a request may name, `canvas` unless said.  `ref2va`: the
    transformer is ref2va's own, `transformer_ref`, which takes references in place of keyframes."""
    from .engine import Engine, chunk_for
    from .models import h3

    device = _device(a.device)
    dtype = torch.float32 if device.startswith("cpu") else torch.bfloat16
    if canvas is None:
        geometry = h3.Geometry.load(a.model)
        canvas = geometry.canvas(
            geometry.frames(a.seconds) if a.seconds else a.frames, a.height or 768, a.width or 1344
        )
    media = keyframes or ref2va
    vision, conditioner = (h3.Vision(a.model, dtype), h3.Conditioner(a.model, canvas, dtype)) if media else (None, None)
    which = dict(name=h3.REF2VA, weights=h3.REF2VA_WEIGHTS) if ref2va else {}
    if getattr(a, "fasth3", None):  # four steps between its rungs, in place of a.steps
        which["student"] = h3.Student.load(a.fasth3, a.variant, whole=a.student)
    rows = getattr(a, "split", "sequence") == "rows"  # draws side by side, a device each
    encoder, transformer, decoder = (
        h3.Encoder(a.model, dtype),
        h3.H3(
            a.model,
            canvas,
            a.steps,
            dtype,
            largest=largest,
            split="rows" if rows else "sequence",
            fp8=getattr(a, "fp8", False),
            fp4=getattr(a, "fp4", False),
            **which,
        ),
        h3.Decoder(a.model, canvas, dtype, largest=largest, split="rows" if rows else "tiles"),
    )
    steppers = [s for s in (encoder, transformer, decoder, vision, conditioner) if s is not None]
    everyone = tuple(range(len(device.split(","))))
    with Engine(
        device,
        _memory(a.memory),
        chunk_for(steppers),
        processes=len(everyone) > 1,
        sessions=getattr(a, "sessions", None),
    ) as engine:
        engine.add(transformer, everyone)
        if media:
            engine.add(vision, 0)  # before the encoder, which reads its pages
            engine.add(conditioner, 0)  # beside the transformer's leader, which reads its rows
        engine.add(encoder, 0)
        engine.add(decoder, everyone)
        yield engine, (encoder, transformer, decoder, vision, conditioner)


def generate_h3(a: argparse.Namespace) -> None:
    """One MiniMax-H3 video with sound, written to `a.out`, and a line of where the time went."""
    from PIL import Image

    from .models import h3

    t0 = time.perf_counter()
    images = [Image.open(f) if f else None for f in (a.image, a.last_image)]
    size = (a.height or 768, a.width or 1344) if a.height or a.width or not any(images) else None
    refs = [h3.reference(f) for f in a.ref or ()]
    request = h3.Requests(a.model).make(
        a.prompt, a.seed, a.seconds, a.frames, size, *images, references=refs, draws=a.draws
    )
    with h3_engine(a, request.canvas, keyframes=any(images), ref2va=bool(refs)) as (engine, steppers):
        loaded = time.perf_counter() - t0
        cv, tokens = request.canvas, request.prompts["encoder"][1]
        print(
            f"loaded in {loaded:.1f}s: {cv.frames} frames at {cv.width}x{cv.height}, {len(tokens)} prompt tokens, "
            f"{steppers[1].manifest.num_inference_steps} steps\n{engine.explain(request.pipeline)}",
            file=sys.stderr,
        )
        _run_h3(a, engine, request, loaded, steppers)


def _run_h3(a: argparse.Namespace, engine, request, loaded: float, steppers: list) -> None:
    """Submit one request, run it to its mp4, and say where the time went, stage by stage."""
    from collections import defaultdict

    encoder, transformer, decoder = (s.manifest.name for s in steppers[:3])
    batches: dict[str, list[float]] = defaultdict(list)

    engine.on_batch.append(lambda stepper, sessions, seconds: batches[stepper].append(seconds))
    chunks, first, last = defaultdict(list), {}, {}  # by output stream: a draw each
    failed = []
    t0 = time.perf_counter()

    def heard(e) -> None:
        if e.kind == "output":
            first.setdefault(e.stream, time.perf_counter() - t0)
            last[e.stream] = time.perf_counter() - t0
            chunks[e.stream].append(e.data)
        elif e.kind == "failed":
            failed.append(e.reason)

    request.open(engine, on_event=heard)
    while engine.step():
        pass
    total = time.perf_counter() - t0
    if failed or not chunks:
        sys.exit(f"failed: {failed[0] if failed else 'no output'}")
    out = Path(a.out)
    written = []
    for i, stream in enumerate(sorted(chunks)):
        path = out if len(chunks) == 1 else out.with_name(f"{out.stem}-{i}{out.suffix}")
        path.write_bytes(b"".join(chunks[stream]))  # the mp4, a clip's bytes at a time
        written.append(f"{path} (first bytes at {first[stream]:.1f}s, done at {last[stream]:.1f}s)")
    steps = batches[transformer]
    seen = "".join(f" · {s.manifest.name} {sum(batches[s.manifest.name]):.2f}s" for s in steppers[3:] if s)
    print(
        f"load {loaded:.1f}s{seen} · encoder {sum(batches[encoder]):.2f}s · "
        f"h3 {len(steps)} steps × {sum(steps) / len(steps):.2f}s (the first {steps[0]:.2f}s) · "
        f"decoder {sum(batches[decoder]):.1f}s · {total:.1f}s from prompt to {', '.join(written)}",
        file=sys.stderr,
    )


def _fasth3_options(p) -> None:
    from .models.h3 import FASTH3

    p.add_argument(
        "--fasth3", nargs="?", const=FASTH3, help=f"h3: FastH3, four steps, a bundle ({FASTH3} unless said); t2va only"
    )
    p.add_argument("--variant", default="dense-datafree", help="the bundle's variant")
    p.add_argument(
        "--student",
        help="the student's own checkpoint, whose transformer is read in place of the "
        "teacher's with the adapter (which only approximates it)",
    )
    p.add_argument(
        "--fp8",
        action="store_true",
        help="h3: the blocks' GEMMs in float8: a scale a row, or on Blackwell MXFP8, a scale per 32 (lossy)",
    )
    p.add_argument(
        "--fp4",
        action="store_true",
        help="h3: with --fp8, the MLP's GEMMs in NVFP4 (Blackwell; lossier: the same scene, its details softer)",
    )
    p.add_argument(
        "--split",
        choices=["sequence", "rows"],
        default="sequence",
        help="how several devices share h3: every video over all of them (sequence), or each video, a "
        "draw, on one of them (rows), side by side with nothing exchanged",
    )


def convert_dit(a: argparse.Namespace) -> None:
    """facebook/DiT-XL-2-* ships pickled .bin weights; write the safetensors layout the dit pipeline loads."""
    import json
    import shutil
    from pathlib import Path

    from huggingface_hub import hf_hub_download
    from safetensors.torch import save_file

    out = Path(a.out)
    for part in ("transformer", "vae"):
        (out / part).mkdir(parents=True, exist_ok=True)
        shutil.copy(hf_hub_download(a.repo, f"{part}/config.json"), out / part / "config.json")
        sd = torch.load(
            hf_hub_download(a.repo, f"{part}/diffusion_pytorch_model.bin"), map_location="cpu", weights_only=True
        )
        save_file({k: v.contiguous() for k, v in sd.items()}, out / part / "diffusion_pytorch_model.safetensors")
        print(f"{part}: {len(sd)} tensors", file=sys.stderr)
    with open(hf_hub_download(a.repo, "scheduler/scheduler_config.json")) as f:
        (out / "scheduler_config.json").write_text(json.dumps(json.load(f)))
    print(out)


def _explained() -> dict:
    """What `cesium explain` prints, by name: every row's pipeline, and H3's two other tasks."""
    from . import catalog, pipeline

    return {
        **{r.pipeline: r.build for r in catalog.ROWS},
        "h3-fl2va": lambda: pipeline.h3("fl2va"),
        "h3-ref2va": lambda: pipeline.h3("ref2va"),
    }


def explain(a: argparse.Namespace) -> None:
    print(_explained()[a.pipeline]().explain())


def models(a: argparse.Namespace) -> None:
    from . import catalog

    print(catalog.table())


def bench(a: argparse.Namespace) -> None:
    from . import catalog
    from .bench.local import bench

    levels = [int(n) for n in a.levels.split(",")] if a.levels else None
    bench(
        a.pipeline,
        a.model,
        _device(a.device, catalog.BY[a.pipeline].devices),
        a.workload,
        a.url,
        a.most,
        a.repeats,
        a.out,
        levels=levels,
        warm=not a.warmed,
        check=not a.unchecked,
    )


def main(argv: list[str] | None = None) -> None:
    from . import __version__, catalog
    from .models import loader

    p = argparse.ArgumentParser(prog="cesium")
    p.add_argument("--version", action="version", version=f"cesium {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("models", help="what cesium serves: each pipeline, and a model to try it with")
    m.set_defaults(fn=models)

    c = sub.add_parser("convert-dit", help="write a DiT checkpoint as safetensors for the dit pipeline")
    c.add_argument("repo", nargs="?", default="facebook/DiT-XL-2-256")
    c.add_argument("--out", required=True)
    c.set_defaults(fn=convert_dit)

    e = sub.add_parser("explain", help="print a pipeline: what each node reads and writes")
    e.add_argument("pipeline", choices=list(_explained()))
    e.set_defaults(fn=explain)

    b = sub.add_parser(
        "bench", help="measure a pipeline: the sessions one machine keeps on time, and why (plan/BENCH.md)"
    )
    b.add_argument("pipeline", choices=[r.pipeline for r in catalog.ROWS if r.workload])
    b.add_argument("model", nargs="?", help="the pipeline's usual one unless said")
    b.add_argument("--workload", help="a name from cesium/bench/workloads, or a file")
    b.add_argument("--url", help="measure a server already running (any engine) instead of starting one")
    b.add_argument("--most", type=int, default=256, help="stop looking for capacity here")
    b.add_argument(
        "--levels", help="run these numbers of sessions (1,32,64) instead of searching: when a level is dear"
    )
    b.add_argument(
        "--warmed", action="store_true", help="the server at --url has answered already: no session to warm it"
    )
    b.add_argument(
        "--unchecked", action="store_true", help="leave the audits out: a run among several against one server"
    )
    b.add_argument("--repeats", type=int, default=1, help="run every level this many times; all are written down")
    b.add_argument("--out", help="write the result (records, readings, workload hash, commit, hardware) as JSON")
    b.add_argument("--device")
    b.set_defaults(fn=bench)

    s = sub.add_parser(
        "serve",
        help="serve a model over an OpenAI-compatible API",
        description="Serve a model: a Hugging Face repository or a directory.  What it is, and so how it "
        "is served, is read from the checkpoint; `cesium models` lists what there is.",
    )
    s.add_argument("model")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument(
        "--device",
        help="cuda, cpu, mps; or several, like cuda:0,cuda:1: the thinker on the first, the rest on "
        "the last.  Unless said: the machine's GPUs, as many as the model spreads over",
    )
    s.add_argument(
        "--gpu-memory-utilization",
        "--memory",
        dest="memory",
        default="0.9,0.6",
        type=_memory,
        help="each device's arena: a fraction of it or bytes like 8G; the last for the rest",
    )
    s.add_argument(
        "--max-num-batched-tokens",
        "--max-tokens",
        dest="max_num_batched_tokens",
        type=int,
        default=8192,
        help="tokens one batch may hold",
    )
    s.add_argument(
        "--pipeline",
        choices=list(catalog.BY),
        help="serve the checkpoint as this, whatever it looks like: for a fine-tune under a name of its own",
    )
    s.add_argument(
        "--sessions",
        type=int,
        help="sessions open at once: one more is refused (503) and may try another server.  Unless said, "
        "as many as come; of calls, 64, each of which has a slot set aside at startup",
    )
    s.add_argument(
        "--api-key",
        default=os.environ.get("CESIUM_API_KEY"),
        help="a key every request under /v1 must carry (Authorization: Bearer <key>); $CESIUM_API_KEY unless "
        "said.  The probes and /metrics ask for none.  Unless set, the server asks for none",
    )
    s.add_argument("--ssl-keyfile", help="serve over TLS: the key, and with it --ssl-certfile")
    s.add_argument("--ssl-certfile", help="serve over TLS: the certificate")
    s.add_argument(
        "--idle-timeout",
        type=float,
        default=300.0,
        help="seconds a call may send no audio before it is hung up on: it holds a slot meanwhile.  0: any",
    )
    s.add_argument(
        "--max-session-seconds",
        type=float,
        help="seconds a call may last: then it is told, and hung up on once the model has been heard out.  "
        "Unless said, any",
    )
    s.add_argument(
        "--ice-server",
        action="append",
        metavar="URL",
        help="a STUN or TURN server calls over WebRTC (/v1/realtime/calls) reach their callers through; may be "
        "given again.  A machine that cannot take UDP from the internet (a pod behind a TCP proxy, a node "
        "behind a login node) needs a TURN relay: turn:USER:PASS@HOST:3478?transport=tcp.  Unless said, a "
        "public STUN server, if it answers",
    )
    s.add_argument(
        "--shutdown-timeout",
        type=float,
        default=30.0,
        help="seconds a server told to stop (SIGTERM) gives the sessions that are open to end, having "
        "shut its door; 0 ends them at once",
    )
    g = s.add_argument_group("dit, h3")
    g.add_argument("--steps", type=int, default=50, help="denoising steps")
    g.add_argument("--guidance", type=float, default=4.0, help="classifier-free guidance scale (dit)")
    g = s.add_argument_group("h3")
    g.add_argument(
        "--ref2va", action="store_true", help="serve ref2va, on its own transformer, in place of t2va and fl2va"
    )
    _fasth3_options(g)
    s.set_defaults(fn=serve)

    g = sub.add_parser("generate", help="generate once from the command line")
    g.add_argument("model")
    g.add_argument("--prompt", required=True)
    g.add_argument("--pipeline", choices=list(catalog.BY), help="what the checkpoint is, when it does not say")
    g.add_argument("--chat", action="store_true", help="wrap the prompt in the chat template")
    g.add_argument("--max-new", type=int, default=128)
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--device")
    g.add_argument("--gpu-memory-utilization", "--memory", dest="memory", default="0.9", type=_memory)
    g.add_argument("--max-num-batched-tokens", "--max-tokens", dest="max_num_batched_tokens", type=int, default=8192)
    h = g.add_argument_group("h3")
    h.add_argument("--out", default="h3.mp4")
    h.add_argument("--frames", type=int, default=124, help="at 24 fps, rounded up to 17 n + 5")
    h.add_argument("--seconds", type=float, help="5 to 15, in place of --frames: 15 is the longest, 345 frames")
    h.add_argument("--image", help="fl2va: the first keyframe; the canvas takes its aspect unless --height/--width")
    h.add_argument("--last-image", help="fl2va: the last keyframe")
    h.add_argument(
        "--ref",
        action="append",
        help="ref2va: a reference, an image, a video or a sound; again for more, in the order the prompt names them",
    )
    h.add_argument("--height", type=int, help="768 by default, or what the first keyframe's aspect gives")
    h.add_argument("--width", type=int, help="1344 by default, or what the first keyframe's aspect gives")
    h.add_argument("--steps", type=int, default=50, help="sigma points, the final 0 among them: a forward fewer")
    h.add_argument("--seed", type=int, default=0)
    h.add_argument(
        "--draws",
        type=int,
        default=1,
        help="as many videos of the prompt, draw i of seed + i, written "
        "beside --out as -0, -1, ...; the prompt is read once",
    )
    _fasth3_options(h)
    g.set_defaults(fn=generate)

    a = p.parse_args(argv)
    try:
        a.fn(a)
    except (loader.Unavailable, MemoryError) as e:  # said for the one who typed the command: no traceback
        sys.exit(f"cesium: {e}")
    except torch.cuda.OutOfMemoryError as e:
        # Not the arena's pages but the device under it: the arena itself did not fit, or what CUDA keeps beside it.
        sys.exit(
            f"cesium: {str(e).splitlines()[0]}\nThe device has less free than was asked of it. See what else holds it "
            "(nvidia-smi), or give the arena less: --gpu-memory-utilization 0.8"
        )


if __name__ == "__main__":
    main()
