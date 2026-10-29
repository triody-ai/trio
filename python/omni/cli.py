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


def _memory(arg: str) -> int | float:
    if arg.endswith(("G", "g")):
        return int(float(arg[:-1]) * (1 << 30))
    return float(arg)


def serve(a: argparse.Namespace) -> None:
    import uvicorn

    from .server import Server, create_app

    server = Server(a.model, _device(a.device), _memory(a.memory), a.max_tokens, pipeline=a.pipeline, steps=a.steps,
                    guidance=a.guidance)
    server.start()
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
    engine.submit(plan.llm("lm"), {0: ("tokens", prompt)}, {0: sampling}, on_event=on_event)
    while engine.step():
        pass
    dt = time.perf_counter() - t0
    print(f"\n{n} tokens in {dt:.2f}s ({n / dt:.1f} tok/s)", file=sys.stderr)


def explain(a: argparse.Namespace) -> None:
    from . import plan

    plans = {"llm": plan.llm("lm"), "orpheus": plan.orpheus(), "dit": plan.diffusion("dit", a.steps, decoder="vae")}
    print(plans[a.pipeline].explain())


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="omni")
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("explain", help="print the plan a pipeline runs")
    e.add_argument("pipeline", choices=["llm", "orpheus", "dit"])
    e.add_argument("--steps", type=int, default=50)
    e.set_defaults(fn=explain)

    s = sub.add_parser("serve", help="serve a model over an OpenAI-compatible API")
    s.add_argument("model")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--device")
    s.add_argument("--memory", default="0.9", help="fraction of device memory, or bytes like 8G")
    s.add_argument("--max-tokens", type=int, default=8192, help="tokens per step")
    s.add_argument("--pipeline", default="llm", choices=["llm", "orpheus", "dit"],
                   help="orpheus adds /v1/audio/speech; dit serves /v1/images/generations instead of text")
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
