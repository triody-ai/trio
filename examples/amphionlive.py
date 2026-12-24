"""Stream a mono PCM16 WAV to AmphionLive. Write just the model's speech and print the transcript."""

import argparse
import asyncio
import base64
import json
import wave
from pathlib import Path

from websockets.asyncio.client import connect


async def call(args, mic, speaker):
    async with connect(args.url, compression=None) as ws:

        async def send(kind, event_id, **fields):
            await ws.send(json.dumps(dict(type=kind, event_id=event_id, **fields)))

        async def receive():
            event = json.loads(await asyncio.wait_for(ws.recv(), 60))
            if event["type"] == "error":
                raise RuntimeError(event["error"]["message"])
            return event

        if (await receive())["type"] != "session.created":
            raise RuntimeError("expected session.created")
        await send(
            "session.update",
            "start",
            session=dict(
                instructions=args.instructions,
                sglang=dict(voice=args.voice),
                trio=dict(prompt_language=args.language, drain_ms=args.drain_ms),
            ),
        )
        if (await receive())["type"] != "session.updated":
            raise RuntimeError("expected session.updated")

        async def speak():
            clock = asyncio.get_running_loop()
            start = clock.time()
            seq = 0
            while data := mic.readframes(1280):
                await asyncio.sleep(max(0, start + seq * 0.08 - clock.time()))
                await send(
                    "input_audio_buffer.append",
                    str(seq),
                    audio=base64.b64encode(data).decode(),
                    sglang=dict(seq=seq, t_start_ms=80 * seq),
                )
                seq += 1
            await send("sglang.input_audio.end", "end")
            return seq

        received = 0
        async with asyncio.TaskGroup() as tasks:
            sent = tasks.create_task(speak())
            while True:
                event = await receive()
                kind = event["type"]
                if kind == "response.output_audio.delta":
                    speaker.writeframes(base64.b64decode(event["delta"]))
                elif kind == "response.output_audio_transcript.delta":
                    print(event["delta"], end="", flush=True)
                elif kind == "response.done":
                    print(f" [{event['response']['status']}]")
                elif kind == "sglang.unit.done":
                    if event["unit_id"] != f"unit_{received}":
                        raise RuntimeError("missing or reordered decision")
                    received += 1
                elif kind == "sglang.input_audio.drained":
                    if received != await sent:
                        raise RuntimeError("missing final decisions")
                    await send("session.close", "close")
                    break
        if (await receive())["type"] != "session.closed":
            raise RuntimeError("expected session.closed")
        print(f"{received} decisions, {speaker.getnframes() / 48000:.2f} seconds of PCM")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--out", type=Path, default=Path("reply.wav"))
    parser.add_argument("--url", default="ws://127.0.0.1:8765/v1/realtime")
    parser.add_argument("--voice", default="serena")
    parser.add_argument("--instructions", default="")
    parser.add_argument("--language", choices=("en", "zh"), default="en")
    parser.add_argument("--drain-ms", type=int, default=24000, help="maximum extra input silence in ms (0–30000)")
    args = parser.parse_args()
    if args.wav.resolve() == args.out.resolve():
        parser.error("input and output must be different files")
    with wave.open(str(args.wav)) as mic:
        if mic.getparams()[:3] != (1, 2, 16000):
            parser.error("input must be mono 16 kHz PCM16")
        with wave.open(str(args.out), "wb") as speaker:
            speaker.setparams((1, 2, 48000, 0, "NONE", ""))
            asyncio.run(call(args, mic, speaker))


if __name__ == "__main__":
    main()
