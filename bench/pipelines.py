"""End-to-end checks of the speech and image pipelines on this machine.

    python bench/pipelines.py speech unsloth/orpheus-3b-0.1-ft --out /tmp/orpheus.wav
    python bench/pipelines.py image /path/to/dit-xl-2-256 --labels 207 360 980 --out /tmp

Runs the server in-process and talks to it over ASGI, so what is measured
is the engine and the endpoint, not the network.
"""

from __future__ import annotations

import argparse
import base64
import json
import time
from pathlib import Path

import threading

import httpx
import uvicorn

from omni.server import Server, create_app, wav_header

PORT = 8765


def serve(server: Server) -> uvicorn.Server:
    """The real HTTP server on a thread: the ASGI transport buffers whole bodies and would hide streaming."""
    http = uvicorn.Server(uvicorn.Config(create_app(server), host="127.0.0.1", port=PORT, log_level="warning"))
    threading.Thread(target=http.run, daemon=True).start()
    for _ in range(100):
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=1).status_code == 200:
                return http
        except httpx.HTTPError:
            time.sleep(0.1)
    raise RuntimeError("server did not come up")


def speech(a: argparse.Namespace) -> dict:
    server = Server(a.model, device=a.device, pipeline="orpheus")
    server.start()
    http = serve(server)
    try:
        results = []
        for text in a.text:
            t0 = time.perf_counter()
            first = None
            chunks = []
            with httpx.stream("POST", f"http://127.0.0.1:{PORT}/v1/audio/speech", json={"input": text, "response_format": "pcm"}, timeout=600) as r:
                r.raise_for_status()
                for chunk in r.iter_bytes():
                    if first is None:
                        first = time.perf_counter() - t0
                    chunks.append(chunk)
            pcm = b"".join(chunks)
            total = time.perf_counter() - t0
            seconds = len(pcm) / 2 / 24000
            results.append({"text": text, "first_audio_s": round(first, 3), "total_s": round(total, 2), "audio_s": round(seconds, 2),
                            "rtf": round(total / seconds, 3) if seconds else None})
            if a.out:
                Path(a.out).write_bytes(wav_header(24000, data_bytes=len(pcm)) + pcm)
        return {"results": results}
    finally:
        http.should_exit = True
        server.close()


def image(a: argparse.Namespace) -> dict:
    server = Server(a.model, device=a.device, pipeline="dit", steps=a.steps)
    server.start()
    http = serve(server)
    try:
        t0 = time.perf_counter()
        sizes = {}
        for label in a.labels:
            r = httpx.post(f"http://127.0.0.1:{PORT}/v1/images/generations", json={"prompt": label, "seed": 0}, timeout=600)
            r.raise_for_status()
            png = base64.b64decode(r.json()["data"][0]["b64_json"])
            if a.out:
                (Path(a.out) / f"dit-{label}.png").write_bytes(png)
            sizes[label] = len(png)
        return {"seconds": round(time.perf_counter() - t0, 2), "png_bytes": sizes, "steps": a.steps}
    finally:
        http.should_exit = True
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
