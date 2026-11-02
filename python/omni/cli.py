"""omni command line: serve a model, or generate once."""

from __future__ import annotations

import argparse
import sys
import time

import torch


def _device(arg: str | None) -> str:
    if arg:
        return arg
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _memory(arg: str) -> list[int | float]:
    """Per device, in order: a fraction ("0.9") or bytes ("8G"); the last holds for the rest."""
    return [int(float(a[:-1]) * (1 << 30)) if a.endswith(("G", "g")) else float(a) for a in arg.split(",")]


def serve(a: argparse.Namespace) -> None:
    import uvicorn

    from .server import Server, create_app

    server = Server(a.model, _device(a.device), _memory(a.memory), a.max_tokens, pipeline=a.pipeline, steps=a.steps,
                    guidance=a.guidance)
    server.start()
    server.warm()
    try:
        uvicorn.run(create_app(server), host=a.host, port=a.port, log_level="info")
    finally:
        server.close()


def generate(a: argparse.Namespace) -> None:
    from . import plan
    from .engine import Engine, chunk_for
    from .models import decoder
    from .tokenizer import Detokenizer, Tokenizer

    lm = decoder(a.model, max_tokens=a.max_tokens)
    engine = Engine(_device(a.device), _memory(a.memory), chunk_for([lm]))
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
        if e[0] == "output":
            n += 1
            sys.stdout.write(detok.push(e[5][1][0]))
            sys.stdout.flush()

    sampling = {"max_new": a.max_new, "temperature": a.temperature, "eos": sorted(tok.eos | set(lm.cfg.eos))}
    node = lm.manifest.name  # an omni checkpoint's thinker, too
    engine.submit(plan.llm(node), {node: ("tokens", prompt)}, {node: sampling}, on_event=on_event)
    while engine.step():
        pass
    dt = time.perf_counter() - t0
    print(f"\n{n} tokens in {dt:.2f}s ({n / dt:.1f} tok/s)", file=sys.stderr)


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
        sd = torch.load(hf_hub_download(a.repo, f"{part}/diffusion_pytorch_model.bin"), map_location="cpu", weights_only=True)
        save_file({k: v.contiguous() for k, v in sd.items()}, out / part / "diffusion_pytorch_model.safetensors")
        print(f"{part}: {len(sd)} tensors", file=sys.stderr)
    with open(hf_hub_download(a.repo, "scheduler/scheduler_config.json")) as f:
        (out / "scheduler_config.json").write_text(json.dumps(json.load(f)))
    print(out)


def explain(a: argparse.Namespace) -> None:
    from . import plan

    plans = {"llm": plan.llm("lm"), "orpheus": plan.orpheus(), "dit": plan.diffusion("dit", decoder="vae"),
             "qwen-omni": plan.qwen_omni(), "qwen3-omni": plan.qwen3_omni()}
    print(plans[a.pipeline].explain())


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="omni")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("convert-dit", help="write a DiT checkpoint as safetensors for the dit pipeline")
    c.add_argument("repo", nargs="?", default="facebook/DiT-XL-2-256")
    c.add_argument("--out", required=True)
    c.set_defaults(fn=convert_dit)

    e = sub.add_parser("explain", help="print the plan a pipeline runs: what each node reads and writes")
    e.add_argument("pipeline", choices=["llm", "orpheus", "dit", "qwen-omni", "qwen3-omni"])
    e.set_defaults(fn=explain)

    s = sub.add_parser("serve", help="serve a model over an OpenAI-compatible API")
    s.add_argument("model")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--device", help="cuda, cpu, mps; or several, like cuda:0,cuda:1: the thinker on the first, the rest on the last")
    s.add_argument("--memory", default="0.9,0.6", help="each device's arena: a fraction of it or bytes like 8G; "
                   "the last for the rest")
    s.add_argument("--max-tokens", type=int, default=8192, help="tokens per step")
    s.add_argument("--pipeline", default="llm", choices=["llm", "orpheus", "dit", "qwen-omni", "qwen3-omni"],
                   help="orpheus adds /v1/audio/speech; qwen-omni adds speech to chat (modalities: [text, audio]); "
                        "dit serves /v1/images/generations instead of text")
    s.add_argument("--steps", type=int, default=50, help="diffusion steps (dit)")
    s.add_argument("--guidance", type=float, default=4.0, help="classifier-free guidance scale (dit)")
    s.set_defaults(fn=serve)

    g = sub.add_parser("generate", help="generate once from the command line")
    g.add_argument("model")
    g.add_argument("--prompt", required=True)
    g.add_argument("--chat", action="store_true", help="wrap the prompt in the chat template")
    g.add_argument("--max-new", type=int, default=128)
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--device")
    g.add_argument("--memory", default="0.9")
    g.add_argument("--max-tokens", type=int, default=8192)
    g.set_defaults(fn=generate)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
