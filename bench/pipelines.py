"""End-to-end checks of the speech and image pipelines on this machine.

    python bench/pipelines.py speech unsloth/orpheus-3b-0.1-ft --out /tmp/orpheus.wav
    python bench/pipelines.py image /path/to/dit-xl-2-256 --labels 207 360 980 --out /tmp

Runs the server in-process and talks to it over ASGI, so what is measured
is the engine and the endpoint, not the network.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import time
from pathlib import Path

import httpx

from omni.server import Server, create_app, wav_header


async def _speech(client: httpx.AsyncClient, text: str) -> tuple[float, bytes]:
    t0 = time.perf_counter()
    first = None
    chunks = []
    async with client.stream("POST", "/v1/audio/speech", json={"input": text, "response_format": "pcm"}, timeout=600) as r:
        r.raise_for_status()
        async for chunk in r.aiter_bytes():
            if first is None:
                first = time.perf_counter() - t0
            chunks.append(chunk)
    return first, b"".join(chunks)


def speech(a: argparse.Namespace) -> dict:
    server = Server(a.model, device=a.device, pipeline="orpheus")
    server.start()
    try:
        results = []
        for text in a.text:
            t0 = time.perf_counter()

            async def go():
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(server)), base_url="http://omni") as client:
                    return await _speech(client, text)

            first, pcm = asyncio.run(go())
            total = time.perf_counter() - t0
            seconds = len(pcm) / 2 / 24000
            results.append({"text": text, "first_audio_s": round(first, 3), "total_s": round(total, 2), "audio_s": round(seconds, 2),
                            "rtf": round(total / seconds, 3) if seconds else None})
            if a.out:
                Path(a.out).write_bytes(wav_header(24000, data_bytes=len(pcm)) + pcm)
        return {"results": results}
    finally:
        server.close()


def image(a: argparse.Namespace) -> dict:
    server = Server(a.model, device=a.device, pipeline="dit", steps=a.steps)
    server.start()
    try:
        t0 = time.perf_counter()
        sizes = {}

        async def go():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(server)), base_url="http://omni") as client:
                for label in a.labels:
                    r = await client.post("/v1/images/generations", json={"prompt": label, "seed": 0}, timeout=600)
                    r.raise_for_status()
                    png = base64.b64decode(r.json()["data"][0]["b64_json"])
                    if a.out:
                        (Path(a.out) / f"dit-{label}.png").write_bytes(png)
                    sizes[label] = len(png)

        asyncio.run(go())
        return {"seconds": round(time.perf_counter() - t0, 2), "png_bytes": sizes, "steps": a.steps}
    finally:
        server.close()


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("speech")
    s.add_argument("model")
    s.add_argument("--text", nargs="+", default=["Pages, streams and plans: an engine that treats a model as a graph."])
    s.add_argument("--out")
    s.add_argument("--device", default="cuda")
    s.set_defaults(fn=speech)
    i = sub.add_parser("image")
    i.add_argument("model")
    i.add_argument("--labels", type=int, nargs="+", default=[207, 360, 980])
    i.add_argument("--steps", type=int, default=50)
    i.add_argument("--out")
    i.add_argument("--device", default="cuda")
    i.set_defaults(fn=image)
    a = p.parse_args()
    print(json.dumps(a.fn(a), indent=2))


if __name__ == "__main__":
    main()
