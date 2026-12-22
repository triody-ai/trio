"""Feed Apple Speech transcripts and screenshots to Qwen3.8. No mouse or keyboard access."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import re
import sys
from collections.abc import AsyncIterable, AsyncIterator, Callable
from pathlib import Path

import httpx

PROMPT = (
    "Output exactly CLICK X Y using two integers separated by spaces, no commas. Example: CLICK 100 450. "
    "Use 0-1000 coordinates relative to the screenshot. For unclear targets output WAIT."
)


async def propose(client: httpx.AsyncClient, text: str, frame: bytes) -> str:
    image = base64.b64encode(frame).decode()
    content = [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}},
        {"type": "text", "text": text},
    ]
    response = await client.post(
        "chat/completions",
        json={
            "model": "Qwen/Qwen3.8-27B",
            "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": content}],
            "chat_template_kwargs": {"enable_thinking": False},
            "temperature": 0,
            "max_tokens": 16,
            "stop": ["\n"],
        },
    )
    response.raise_for_status()
    choice = response.json()["choices"][0]
    if choice["finish_reason"] != "stop":
        return "WAIT"
    match = re.fullmatch(r"CLICK +([0-9]{1,4})(?: *, *| +)([0-9]{1,4})", choice["message"]["content"].strip())
    if match and all(int(value) <= 1000 for value in match.groups()):
        return f"CLICK {match[1]} {match[2]}"
    return "WAIT"


async def proposals(
    client: httpx.AsyncClient,
    updates: AsyncIterable[tuple[str, bool]],
    screenshot: Callable[[], bytes],
    delay: float = 0.65,
) -> AsyncIterator[tuple[str, str]]:
    """Overlap one request with endpoint detection. Drop obsolete speech and frames."""
    pending = None
    key = None
    committed = False
    source = aiter(updates)
    next_update = asyncio.create_task(anext(source, None))

    async def predict(text: str, frame: bytes, ready: asyncio.Event):
        # Apple can emit many hypotheses in one burst. A final bypasses the debounce.
        try:
            await asyncio.wait_for(ready.wait(), delay)
        except asyncio.TimeoutError:
            pass
        return await propose(client, text, frame)

    async def discard(task):
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    try:
        while next_update or committed:
            if committed:
                if next_update:
                    await asyncio.wait((pending, next_update), return_when=asyncio.FIRST_COMPLETED)
                if next_update is None or not next_update.done():
                    action = await pending
                    text, frame = key
                    pending = key = None
                    committed = False
                    yield text, action if screenshot() == frame else "WAIT"
                    continue
            update = await next_update
            if update is None:
                next_update = None
                continue
            next_update = asyncio.create_task(anext(source, None))
            text, final = update
            text = text.strip().rstrip(".。")
            frame = screenshot() if text else b""
            if committed or key != (text, frame):
                await discard(pending)
                key = text, frame
                ready = asyncio.Event()
                pending = asyncio.create_task(predict(text, frame, ready)) if text else None
            committed = final and bool(text)
            if committed:
                ready.set()
    finally:
        await discard(pending)
        await discard(next_update)


async def transcripts():
    while line := await asyncio.to_thread(sys.stdin.buffer.readline):
        event = json.loads(line)
        if not isinstance(event["text"], str) or type(event["final"]) is not bool:
            raise ValueError("expected text and a boolean final flag")
        yield event["text"], event["final"]


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("frame", type=Path, help="current JPEG, replaced atomically by the capture loop")
    p.add_argument("--url", default="http://127.0.0.1:8000/v1/")
    p.add_argument(
        "--settle-ms", type=int, default=650, help="speculate after an unchanged partial, finals bypass this"
    )
    args = p.parse_args()
    if args.settle_ms < 0:
        p.error("--settle-ms must be nonnegative")
    async with httpx.AsyncClient(base_url=args.url, timeout=30, trust_env=False) as client:
        # Establish the connection before the first utterance, especially over a forwarded port.
        (await client.get("models")).raise_for_status()
        async for text, action in proposals(client, transcripts(), args.frame.read_bytes, args.settle_ms / 1000):
            print(json.dumps({"text": text, "proposal": action}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
