"""Time synchronized bursts against a local Nemotron server. Save one JSON line per burst."""

import argparse
import base64
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx


def prompt(row, board, questions):
    if not board:
        return f"Count from {row + 1} to 200 in digits separated by commas. Return only the list."
    return [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + board}},
        {"type": "input_audio", "input_audio": {"data": questions[row % len(questions)], "format": "wav"}},
        {"type": "text", "text": "Answer the spoken question using only the gate number."},
    ]


def burst(client, prompts):
    barrier = threading.Barrier(len(prompts))

    def request(content):
        body = dict(messages=[dict(role="user", content=content)], max_tokens=24, temperature=0, stream=True)
        barrier.wait(timeout=30)
        start = time.perf_counter()
        first = reason = None
        chunks = []
        with client.stream("POST", "/chat/completions", json=body) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line == "data: [DONE]":
                    break
                if not line.startswith("data: "):
                    continue
                choice = json.loads(line[6:])["choices"][0]
                text = choice["delta"].get("content")
                if text:
                    if first is None:
                        first = time.perf_counter() - start
                    chunks.append(text)
                reason = choice.get("finish_reason") or reason
            else:
                raise ValueError("missing end of stream")
        if first is None or not reason:
            raise ValueError("missing response or finish reason")
        return dict(start=start, first=first, elapsed=time.perf_counter() - start, text="".join(chunks), finish=reason)

    with ThreadPoolExecutor(len(prompts)) as pool:
        results = list(pool.map(request, prompts))
    wall = max(r["start"] + r["elapsed"] for r in results) - min(r["start"] for r in results)
    return dict(wall=wall, results=results)


def encoded(path):
    return base64.b64encode(path.read_bytes()).decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--board", type=Path, help="PNG departures board")
    parser.add_argument("--questions", type=Path, nargs="+", help="WAV questions about gates on the board")
    args = parser.parse_args()
    if bool(args.board) != bool(args.questions) or min(args.rows) < 1 or args.trials < 1:
        parser.error("pass both media options or neither, with positive rows and trials")
    board = encoded(args.board) if args.board else None
    questions = [encoded(p) for p in args.questions or ()]
    with httpx.Client(base_url="http://127.0.0.1:8000/v1", timeout=120) as client:
        for n in args.rows:
            prompts = [prompt(i, board, questions) for i in range(n)]
            burst(client, prompts)
            for trial in range(args.trials):
                result = burst(client, prompts)
                if not board:
                    if any(r["finish"] != "length" for r in result["results"]):
                        raise ValueError("a counting request stopped before the 24-token limit")
                    result["tokens_per_second"] = 24 * n / result["wall"]
                print(json.dumps(dict(rows=n, trial=trial, **result)), flush=True)


if __name__ == "__main__":
    main()
