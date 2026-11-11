"""Load generator for OpenAI-compatible servers.

    python bench/load.py --url http://localhost:8000 --model NAME --concurrency 32 --sessions 128

Streams every session and reports time to first token, time per output
token and output throughput.  Works against omni, vLLM or anything else
that speaks /v1/completions with stream=true.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time

import httpx


def prompt_text(words: int, seed: int) -> str:
    rng = random.Random(seed)
    vocab = ["page", "table", "stream", "kernel", "memory", "device", "batch", "token", "window", "clock", "arena", "pipeline"]
    return " ".join(rng.choice(vocab) for _ in range(words))


async def one(client: httpx.AsyncClient, url: str, model: str, prompt: str, max_tokens: int) -> dict:
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "stream": True, "ignore_eos": True}
    t0 = time.perf_counter()
    first = None
    n = 0
    async with client.stream("POST", f"{url}/v1/completions", json=body, timeout=600) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            choice = json.loads(line[6:])["choices"][0]
            if choice.get("text"):
                n += 1
                if first is None:
                    first = time.perf_counter() - t0
    total = time.perf_counter() - t0
    return {"ttft": first, "total": total, "tokens": n, "tpot": (total - first) / max(n - 1, 1) if first is not None else None}


async def run(url: str, model: str, concurrency: int, sessions: int, prompt_words: int, max_tokens: int) -> dict:
    sem = asyncio.Semaphore(concurrency)
    results: list[dict] = []

    async def worker(i: int):
        async with sem:
            async with httpx.AsyncClient() as client:
                results.append(await one(client, url, model, prompt_text(prompt_words, i), max_tokens))

    t0 = time.perf_counter()
    await asyncio.gather(*(worker(i) for i in range(sessions)))
    wall = time.perf_counter() - t0
    ttft = sorted(r["ttft"] for r in results)
    tpot = sorted(r["tpot"] for r in results)
    tokens = sum(r["tokens"] for r in results)
    q = lambda xs, p: xs[min(len(xs) - 1, int(p * len(xs)))]  # noqa: E731
    return {
        "concurrency": concurrency, "sessions": sessions, "prompt_words": prompt_words, "max_tokens": max_tokens,
        "wall_s": wall, "output_tokens": tokens, "output_tok_s": tokens / wall,
        "ttft_p50_ms": 1000 * statistics.median(ttft), "ttft_p99_ms": 1000 * q(ttft, 0.99),
        "tpot_p50_ms": 1000 * statistics.median(tpot), "tpot_p99_ms": 1000 * q(tpot, 0.99),
    }


def main(argv=None) -> dict:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--model", required=True)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--sessions", type=int, default=128)
    p.add_argument("--prompt-words", type=int, default=128)
    p.add_argument("--max-tokens", type=int, default=128)
    a = p.parse_args(argv)
    out = asyncio.run(run(a.url, a.model, a.concurrency, a.sessions, a.prompt_words, a.max_tokens))
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
