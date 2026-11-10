"""End-to-end checks of the speech, image and omni pipelines on this machine.

    python bench/pipelines.py speech unsloth/orpheus-3b-0.1-ft --out /tmp/orpheus.wav
    python bench/pipelines.py image /path/to/dit-xl-2-256 --labels 207 360 980 --out /tmp
    python bench/pipelines.py omni Qwen/Qwen2.5-Omni-3B --out /tmp/omni.wav
    python bench/pipelines.py omni Qwen/Qwen2.5-Omni-3B --url http://127.0.0.1:8000   # a server already running (any engine)
    python bench/pipelines.py omni Qwen/Qwen2.5-Omni-3B --url ... --concurrency 4     # four of each prompt at once

Runs the server in-process and talks to it over ASGI, so what is measured
is the engine and the endpoint, not the network.
"""

from __future__ import annotations

import argparse
import base64
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

PORT = 8765


def serve(server):
    """The real HTTP server on a thread: the ASGI transport buffers whole bodies and would hide streaming."""
    import uvicorn

    from omni.server import create_app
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
    from omni.server import Server, wav_header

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
    from omni.server import Server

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


def playback(chunks: list[tuple[float, float]]) -> tuple[float, int]:
    """Total silence and the number of gaps a listener hears, playing each chunk (arrival, seconds) as it comes.

    Playback starts with the first chunk and runs on; a chunk that comes
    after the audio before it ran out leaves a gap.
    """
    stalled, gaps, until = 0.0, 0, None
    for at, seconds in chunks:
        if until is not None and at > until:
            stalled += at - until
            gaps += 1
        until = max(until or at, at) + seconds
    return stalled, gaps


def omni(a: argparse.Namespace) -> dict:
    """Chat with audio: when the first words and the speech arrive, and how long the speech is.

    With --url the server is already running (ours or another engine's) and only the client runs;
    with --concurrency every prompt is sent that many times at once, and the worst stream is reported too.
    Streaming shapes understood: OpenAI's (text in delta.content or delta.audio.transcript, speech in
    delta.audio.data) and vLLM-Omni's (a top-level "modality", speech as one base64 WAV in delta.content).
    """
    http = server = None
    if a.url is None:
        from omni.server import Server

        server = Server(a.model, device=a.device, pipeline=a.pipeline)
        server.start()
        http = serve(server)
    url = a.url or f"http://127.0.0.1:{PORT}"

    def one(text: str) -> tuple[dict, bytes]:
        messages = ([{"role": "system", "content": a.system}] if a.system else []) + [{"role": "user", "content": text}]
        body = {"model": a.model, "messages": messages, "modalities": ["text", "audio"], "speaker": a.voice,
                "audio": {"voice": a.voice, "format": a.format}, "max_tokens": a.max_tokens, "stream": True}
        if a.temperature is not None:
            body["temperature"] = a.temperature
        t0 = time.perf_counter()
        first_text = first_audio = None
        transcript, pieces = "", []
        chunks = []  # (arrival, seconds of audio)
        with httpx.stream("POST", f"{url}/v1/chat/completions", json=body, timeout=600) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                if not chunk.get("choices"):
                    continue
                delta = chunk["choices"][0].get("delta") or {}
                audio = delta.get("audio") or {}
                content = delta.get("content")
                if chunk.get("modality") == "audio" and content:  # vLLM-Omni: the audio in delta.content
                    audio, content = {"data": content}, None
                words = content or audio.get("transcript")
                if words:
                    first_text = first_text or time.perf_counter() - t0
                    transcript += words
                if audio.get("data"):
                    at = time.perf_counter() - t0
                    first_audio = first_audio or at
                    piece = base64.b64decode(audio["data"])
                    if piece[:4] == b"RIFF":  # a wav chunk is a file of its own (omni, vLLM-Omni)
                        piece = piece[44:]
                    pieces.append(piece)
                    chunks.append((at, len(piece) / 2 / a.rate))
        total = time.perf_counter() - t0
        pcm = b"".join(pieces)
        seconds = len(pcm) / 2 / a.rate
        stalled, gaps = playback(chunks)
        return {"prompt": text, "transcript": transcript, "first_text_s": round(first_text or 0, 3),
                "audio_at_s": round(first_audio or 0, 2), "total_s": round(total, 2), "audio_s": round(seconds, 2),
                "rtf": round(total / seconds, 3) if seconds else None, "stall_s": round(stalled, 2), "gaps": gaps,
                "chunks": len(chunks)}, pcm

    try:
        prompts = [text for text in a.text for _ in range(a.concurrency)]
        with ThreadPoolExecutor(len(prompts)) as pool:
            runs = list(pool.map(one, prompts))
        results = [r for r, _ in runs]
        if a.out:
            pcm = runs[0][1]
            from omni.server import wav_header

            Path(a.out).write_bytes(wav_header(a.rate, data_bytes=len(pcm)) + pcm)
        out = {"concurrency": a.concurrency, "results": results}
        if a.concurrency > 1:
            out["worst"] = {k: max(r[k] or 0 for r in results) for k in ("first_text_s", "audio_at_s", "rtf", "stall_s")}
        return out
    finally:
        if http is not None:
            http.should_exit = True
            server.close()


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("speech")
    s.add_argument("model")
    s.add_argument("--text", nargs="+", default=["Pages, streams and pipelines: an engine that treats a model as a graph."])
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
    o = sub.add_parser("omni")
    o.add_argument("model")
    o.add_argument("--text", nargs="+", default=["In two sentences, what is a page table?"])
    o.add_argument("--voice", default="Chelsie")
    o.add_argument("--max-tokens", type=int, default=256)
    o.add_argument("--out")
    o.add_argument("--device", default="cuda")
    o.add_argument("--url", help="measure a server that is already running instead of starting one")
    o.add_argument("--system", help="a system message to send (ours supplies the model's own when absent)")
    o.add_argument("--temperature", type=float, help="text sampling temperature (0 for greedy)")
    o.add_argument("--format", default="pcm16", choices=["pcm16", "wav"], help="what the server is asked for")
    o.add_argument("--rate", type=int, default=24000, help="sample rate of the returned audio")
    o.add_argument("--concurrency", type=int, default=1, help="send every prompt this many times at once")
    o.add_argument("--pipeline", default="qwen-omni", help="the pipeline to serve when no --url is given")
    o.set_defaults(fn=omni)
    a = p.parse_args()
    print(json.dumps(a.fn(a), indent=2))


if __name__ == "__main__":
    main()
