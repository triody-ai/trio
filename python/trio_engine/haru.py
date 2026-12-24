"""Experimental Haru-4B duplex server. See docs/cookbook/haru.md."""

from __future__ import annotations

import argparse
import asyncio
import gc
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

from .engine import Engine, _unstopped
from .pipeline import Pipeline
from .recipe import START_STEPPER, Recipe
from .stepper import Manifest, Stepper


def decode_reference(uri):
    """Decode a bounded WAV data URI in memory. Never resolve paths, URLs or playlists."""
    import io
    import math

    import pybase64
    import soundfile as sf
    from haru.audio import SAMPLE_RATE, prepare_reference

    header, _, data = uri.partition(",")
    if header not in ("data:audio/wav;base64", "data:audio/x-wav;base64") or not data:
        raise ValueError("ref_audio must be a base64 WAV data URI")
    try:
        with sf.SoundFile(io.BytesIO(pybase64.b64decode(data, validate=True))) as clip:
            rate = clip.samplerate
            if clip.format not in ("WAV", "WAVEX") or clip.channels > 2 or not 8000 <= rate <= 48000:
                raise ValueError("expected mono or stereo WAV at 8–48 kHz")
            if not 0 < len(clip) <= 30 * rate:
                raise ValueError("expected up to 30 seconds of reference audio")
            audio = clip.read(dtype="float32", always_2d=True).mean(axis=1)
    except (sf.SoundFileError, ValueError) as error:
        raise ValueError(f"invalid ref_audio: {error}") from error
    if not np.isfinite(audio).all() or (np.abs(audio) > 1).any():
        raise ValueError("expected normalized ref_audio samples")
    if rate != SAMPLE_RATE:
        from scipy.signal import resample_poly

        divisor = math.gcd(rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // divisor, rate // divisor)
    audio = prepare_reference(audio)
    if not len(audio):
        raise ValueError("ref_audio contains only silence")
    return torch.from_numpy(audio)


@dataclass
class Frame:
    slot: int
    step: int
    audio: np.ndarray


class Speech(Stepper):
    def __init__(self, frames):
        self.frames = frames
        self.inputs = {}
        self.outputs = {}
        batch = max(frames.buckets)
        self.manifest = Manifest(
            name="haru", stride=1, slots=frames.slots, max_batch_size=batch, max_num_batched_tokens=batch
        )

    def bind(self, binding):
        pass

    def step(self, steps):
        ids = [s.session for s in steps]
        outputs = self.frames.run([self.inputs[i] for i in ids])
        self.outputs.update(zip(ids, outputs, strict=True))
        return [[(("bytes", b""), 1)] for _ in steps]


class Schedule:
    """The scheduler sees one ready position per call. Device state stays in the frame graph."""

    def __init__(self, frames):
        self.speech = Speech(frames)
        self.prompts = getattr(frames, "prompts", None)
        self.pipe = Pipeline()
        self.pipe.output(self.pipe.add("haru", self.pipe.input("frame", 2), outputs=("done",)))
        recipe = Recipe("haru", "", frames.slots, {"haru": dict(START_STEPPER, release="greedy")})
        self.engine = Engine(recipe, "cpu", memory=32 << 20, overlap=False)
        self.engine.add(self.speech)
        self.ids = {}

    def close(self, slot):
        if slot in self.ids:
            self.engine.abort(self.ids.pop(slot))
        if self.prompts is not None:
            self.prompts.release(slot)

    def run(self, requests):
        pending = []
        for r in requests:
            if r.slot not in self.ids:
                self.ids[r.slot] = self.engine.open(self.pipe, {})
            key = self.ids[r.slot]
            self.speech.inputs[key] = r
            pending.append((key, "frame", [(("bytes", b""), 1)]))
        try:
            self.engine.append_all(pending, strict=True)
            while self.engine.step():
                pass
            if len(self.speech.outputs) != len(requests):
                # The engine logs a failed step and ends the affected sessions.
                raise RuntimeError("Haru inference failed to produce all frames")
            return [self.speech.outputs[self.ids[r.slot]] for r in requests]
        finally:
            self.speech.inputs.clear()
            self.speech.outputs.clear()


class Server:
    def __init__(self, frames, pool, card, wait, *, prompt_wait=0.012):
        self.free = list(range(frames.slots))
        self.batch_limit = max(frames.buckets)
        self.limit = frames.limit
        self.card = card
        self.pool = pool
        self.wait = wait
        self.schedule = Schedule(frames)
        self.prompt_wait = prompt_wait
        self.admissions = asyncio.Queue()
        self.admitting = None
        self.pending = asyncio.Queue()
        self.failed = False
        self.peers = set()

    async def drive(self):
        loop = asyncio.get_running_loop()
        while True:
            batch = [await self.pending.get()]
            # Release one replay at a time. If several graphs are ready the next
            # starts before the socket handlers serialize the previous outputs.
            if self.pending.qsize() + 1 < self.batch_limit:
                await asyncio.sleep(self.wait)
            while len(batch) < self.batch_limit and not self.pending.empty():
                batch.append(self.pending.get_nowait())
            try:
                outputs = await loop.run_in_executor(self.pool, self.schedule.run, [r for r, _ in batch])
            except Exception:
                self.failed = True
                for peer in list(self.peers):
                    asyncio.create_task(peer.close(1011, "engine failed"))
                while not self.pending.empty():
                    batch.append(self.pending.get_nowait())
                for _, future in batch:
                    future.cancel()
                raise
            for (_, future), value in zip(batch, outputs, strict=True):
                if not future.done():
                    future.set_result(value)

    async def admit(self):
        """Keep the admission backlog out of the single frame worker's FIFO."""
        prompts = self.schedule.prompts
        size = prompts.batch.batch_size
        loop = asyncio.get_running_loop()
        while not self.admissions.empty():
            if self.admissions.qsize() < size:
                await asyncio.sleep(self.prompt_wait)
            requests, futures = [], []
            while len(requests) < size and not self.admissions.empty():
                ws, request, future = self.admissions.get_nowait()
                if future.cancelled():
                    continue
                if ws.close_code is not None or self.failed:
                    future.set_result(None)
                    continue
                requests.append(request)
                futures.append(future)
            if not requests:
                continue
            try:
                # A second prompt batch can only be submitted after this one returns.
                # A frame replay queued in the meantime always goes first.
                limits = await loop.run_in_executor(self.pool, prompts.prepare_batch, requests)
            except Exception as error:  # noqa: BLE001 - deliver worker failures to every waiting handler
                for future in futures:
                    if not future.done():
                        future.set_exception(error)
                continue
            for future, limit in zip(futures, limits, strict=True):
                if future.done() or limit is None:
                    continue
                if isinstance(limit, ValueError):
                    future.set_exception(limit)
                else:
                    future.set_result(limit)
            # An outlier must not hold back short calls or put multiple native
            # prefills ahead of live frames. Submit one, then yield to the queue.
            for request, future, limit in zip(requests, futures, limits, strict=True):
                if limit is None and not future.done():
                    try:
                        result = await loop.run_in_executor(self.pool, prompts.prepare, *request)
                    except Exception as error:  # noqa: BLE001 - propagate this call's worker failure
                        if not future.done():
                            future.set_exception(error)
                    else:
                        if not future.done():
                            future.set_result(result)

    async def configure(self, slot, session, ws):
        card = session.get("instructions", self.card)
        ref = session.get("ref_audio")
        if not isinstance(card, str) or (ref is not None and not isinstance(ref, str)):
            raise ValueError("expected text instructions and a ref_audio data URI")
        if card == self.card and not ref:
            return self.limit
        reference = await asyncio.to_thread(decode_reference, ref) if ref else None
        loop = asyncio.get_running_loop()
        ready = loop.create_future()
        self.admissions.put_nowait((ws, (slot, card, reference), ready))
        if self.admitting is None or self.admitting.done():
            self.admitting = asyncio.create_task(self.admit())
        # Cancellation skips queued requests. For an in-flight batch, handle's
        # finally block submits release to the same worker, after its GPU fence.
        return await ready

    async def handle(self, ws):
        import orjson
        import pybase64
        from websockets.exceptions import ConnectionClosed

        slot = None
        step = 0
        limit = self.limit
        try:
            async for raw in ws:
                msg = orjson.loads(raw)
                kind = msg["type"]
                if kind == "session.close":
                    return
                if slot is None:
                    if kind != "session.update":
                        raise ValueError("send session.update first")
                    if not self.free or self.failed:
                        raise ValueError("no free Haru slots")
                    session = msg["session"]
                    if not isinstance(session, dict):
                        raise ValueError("expected a session object")
                    if self.schedule.prompts is None and (
                        session.get("instructions", self.card) != self.card or session.get("ref_audio")
                    ):
                        raise ValueError(
                            "server has a fixed character and no voice reference (enable --session-prompts)"
                        )
                    # Reserve before yielding, including while decoding a voice reference.
                    slot = self.free.pop()
                    self.peers.add(ws)
                    if self.schedule.prompts is not None:
                        limit = await self.configure(slot, session, ws)
                        del session, raw, msg
                        if limit is None:
                            return
                    await ws.send(orjson.dumps({"type": "session.created", "session": {"id": str(slot)}}), text=True)
                    continue
                if self.failed:
                    return
                if kind != "input_audio_buffer.append" or step >= limit:
                    raise ValueError("unexpected event or context exhausted")
                data = pybase64.b64decode(msg["audio"], validate=True)
                audio = np.frombuffer(data, dtype="<f4")
                if len(audio) != 3200 or not np.isfinite(audio).all() or (np.abs(audio) > 1).any():
                    raise ValueError("expected 3200 normalized mono float32 samples")
                task = asyncio.get_running_loop().create_future()
                self.pending.put_nowait((Frame(slot, step, audio), task))
                pcm, token = await task
                await ws.send(
                    orjson.dumps(
                        {
                            "type": "response.output_audio.delta",
                            "token": token,
                            "delta": pybase64.b64encode(pcm).decode(),
                        }
                    ),
                    text=True,
                )
                step += 1
        except ConnectionClosed:
            pass
        except (ValueError, KeyError, TypeError) as error:
            await ws.send(orjson.dumps({"type": "error", "error": {"message": str(error)}}), text=True)
        finally:
            if slot is not None:
                await asyncio.get_running_loop().run_in_executor(self.pool, self.schedule.close, slot)
                # Defer removal until the slot returns. Otherwise every concurrent
                # hang-up can wake up to an empty peer set and force a collection.
                self.free.append(slot)
                self.peers.discard(ws)
                if not self.peers and not gc.isenabled():
                    gc.collect()


@torch.no_grad()
def load(args):
    from haru import HaruModel

    from .haru_batch import Frames

    model = HaruModel.from_pretrained(args.model, device="cuda", dtype=torch.bfloat16)
    if model.config.lm["model_type"] != "qwen3_5_text" or model.config.frame_samples != 3200:
        raise ValueError("expected Haru-4B")
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.cuda.synchronize()
        frames = Frames(model, args.slots, args.context, args.card, args.buckets, session_prompts=args.session_prompts)
        torch.cuda.synchronize()
    if args.session_prompts:
        # This worker owns both streams, including slot releases.
        frames.prompts.decode_stream = torch.cuda.Stream(priority=-1)
        torch.cuda.set_stream(frames.prompts.decode_stream)
    return frames


async def serve(args):
    import websockets

    with ThreadPoolExecutor(max_workers=1) as pool:
        frames = await asyncio.get_running_loop().run_in_executor(pool, load, args)
        server = Server(frames, pool, args.card, args.wait_ms / 1000)
        max_size = 4 << 20 if args.session_prompts else 1 << 16
        async with websockets.serve(
            server.handle, args.host, args.port, compression=None, max_size=max_size, max_queue=8, ping_interval=None
        ):
            # This server ticks Engine.step directly, so enter the same GC
            # and thread-switching policy as Engine.run after graph capture.
            with _unstopped():
                print(f"Haru ready: {args.slots} slots, {frames.limit} frames", flush=True)
                await server.drive()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="higurashi-ai/Haru-4B")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--slots", type=int, default=128)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--buckets", type=int, nargs="+")
    parser.add_argument("--card", default="")
    parser.add_argument(
        "--session-prompts", action="store_true", help="allow per-call instructions and WAV voice references"
    )
    parser.add_argument("--wait-ms", type=float, default=1)
    args = parser.parse_args(argv)
    if args.slots < 1 or args.context < 2 or not 0 <= args.wait_ms < 1000:
        parser.error("expected positive slots, at least two positions and 0 <= wait-ms < 1000")
    if args.buckets is None:
        sizes = [1, 2, *range(4, 33, 4), *range(40, 129, 8)]
        args.buckets = sorted({min(n, args.slots) for n in sizes})
    if min(args.buckets) < 1 or max(args.buckets) > args.slots:
        parser.error("bucket sizes must be between 1 and the slot count")
    return args


def main():
    import uvloop

    uvloop.run(serve(parse_args()))


if __name__ == "__main__":
    main()
