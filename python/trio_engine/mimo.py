"""Retained MiMo sessions over Trio's duplex protocol.

Trio owns the observation boundaries, admission, media and cancellation.
A generation is a cancellable lease on a single causal prefix. The packed
MXFP4 executor can evict KV blocks: a session also keeps its canonical
prompt so correctness is independent of the physical cache.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import sysconfig
import tempfile
import time
import uuid
from collections import Counter
from contextlib import aclosing, asynccontextmanager, contextmanager, suppress
from pathlib import Path

from starlette.applications import Starlette
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocketDisconnect

from .models.mimo_input import (
    ANSWER,
    AUDIO,
    END,
    IMAGE,
    MAX_PCM,
    MODEL,
    RATE,
    REVISION,
    Prompt,
    fragment,
    picture,
    sound,
)

log = logging.getLogger(__name__)


def generation_stats(stats):
    """The entire public worker stats schema. Omit unavailable measurements."""
    fields = {}
    for key in ("prompt_tokens", "generated_tokens", "cached_tokens"):
        value = stats.get(key)
        if type(value) is int and value >= 0:
            fields[key] = value
    for key in (
        "render_ms",
        "first_token_ms",
        "engine_queue_ms",
        "engine_prefill_ms",
        "decode_ms",
        "engine_elapsed_ms",
    ):
        value = stats.get(key)
        if key == "engine_elapsed_ms" and value is None:
            value = stats.get("elapsed_ms")
        if type(value) in (int, float) and value >= 0 and math.isfinite(value):
            fields[key] = round(value, 3)
    return fields


def budget(body, limit):
    n = body.get("max_tokens", 512)
    if type(n) is not int or not 0 < n < limit:
        raise ValueError("invalid output budget")
    if body.get("model", MODEL) != MODEL or body.get("temperature", 0) != 0:
        raise ValueError("expected MiMo-V2.6-Flash-RL with greedy decoding")
    return n


async def cancel(task):
    if task is not None:
        task.cancel()
        # Ignore cancellation of the child only. Cancelling the session
        # itself while it fences an old request must stop the new turn too.
        await asyncio.wait({task})
        if not task.cancelled():
            task.result()


class ChatStream(StreamingResponse):
    async def __call__(self, scope, receive, send):
        # A disconnect during ASGI send leaves the generator at its yield.
        # Abort that request before Admission releases the session slot.
        async with aclosing(self.body_iterator):
            await super().__call__(scope, receive, send)


class Live:
    def __init__(self, worker, tokenizer, context, sessions=2):
        self.worker, self.tokenizer, self.context = worker, tokenizer, context
        self.counters = Counter()
        self.sessions = sessions
        self.active = 0
        self.closing = False

    @property
    def broken(self):
        if getattr(getattr(self.worker, "engine", None), "errored", False):
            return "MiMo executor stopped"
        return None

    def shut(self):
        self.closing = True

    def __len__(self):
        return self.active

    def count(self, prompt):
        kinds = Counter(i.kind for i in prompt.items)
        if kinds["image"] > 48 or kinds["audio"] > 24:
            raise ValueError("live context exhausted: too many media items")
        return prompt.size(self.tokenizer)

    async def generate(self, prompt, limit, *, silent=False, result=None):
        key = uuid.uuid4().hex
        t = time.perf_counter()
        started = False
        media, keys = prompt.inputs()
        self.counters["prefills" if silent else "generations"] += 1
        output = self.worker.generate(prompt.text, media, keys, limit=limit, request_id=key, prefill_only=silent)
        try:
            async for text, n in output:
                if not started and text:
                    self.counters["first_delta_ms"] += round((time.perf_counter() - t) * 1000)
                    self.counters["first_deltas"] += 1
                    started = True
                yield text, n
        finally:
            await output.aclose()
            raw = self.worker.stats.get(key, {})
            stats = generation_stats(raw)
            if result is not None:
                result.update(stats)
                if raw.get("finish_reason") in ("stop", "length"):
                    result["finish_reason"] = raw["finish_reason"]
            for k in ("prompt_tokens", "generated_tokens", "cached_tokens"):
                self.counters[k] += stats.get(k, 0) or 0
            if stats.get("render_ms") is not None:
                self.counters["render_ms"] += round(stats["render_ms"])
            if stats.get("first_token_ms") is not None and not silent:
                self.counters["first_token_ms"] += round(stats["first_token_ms"])
                self.counters["first_tokens"] += 1
            self.counters["elapsed_ms"] += round((time.perf_counter() - t) * 1000)

    async def warm(self, prompt):
        # The caller has already admitted this exact prefix.
        async for _ in self.generate(prompt, 1, silent=True):
            pass

    async def duplex(self, ws):
        await ws.accept()
        session = Conversation(self, ws)
        code, error = 1000, None
        try:
            await session.run()
        except WebSocketDisconnect:
            return
        except (ValueError, TypeError, TimeoutError, OverflowError) as exc:
            code, error = 1008, str(exc) or "invalid input or timed out"
        except Exception:
            log.exception("MiMo generation failed")
            code, error = 1011, "MiMo execution failed"
        finally:
            await asyncio.gather(
                *(cancel(t) for t in (session.read, session.job, session.prefetch) if t), return_exceptions=True
            )
            if error:
                with suppress(RuntimeError, WebSocketDisconnect, OSError, asyncio.TimeoutError):
                    await asyncio.wait_for(ws.send_json({"type": "error", "message": error}), 2)
            with suppress(RuntimeError, WebSocketDisconnect, OSError, asyncio.TimeoutError):
                await asyncio.wait_for(ws.close(code=code), 2)

    async def chat(self, request):
        try:
            body = await request.json()
            if not isinstance(body, dict) or body.get("stream_audio"):
                raise ValueError("expected chat request")
            limit = budget(body, self.context)
            prompt, _ = await asyncio.to_thread(fragment, body, True, False)
            if self.count(prompt) + limit > self.context:
                raise ValueError("live context exhausted")
        except (ValueError, OverflowError, TypeError, OSError) as exc:
            return JSONResponse({"error": {"message": str(exc)}}, status_code=400)
        meta = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()), "model": MODEL}

        def response(field, part, reason):
            return {
                **meta,
                "object": "chat.completion.chunk" if field == "delta" else "chat.completion",
                "choices": [{"index": 0, field: part, "finish_reason": reason}],
            }

        result = {}
        output = self.generate(prompt, limit, result=result)

        def reason(total):
            return result.get("finish_reason") or ("stop" if total < limit else "length")

        if body.get("stream"):

            async def sse():
                total = 0
                async with aclosing(output):
                    async for piece, n in output:
                        total += n
                        if piece:
                            event = response("delta", {"content": piece}, None)
                            yield "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"
                yield "data: " + json.dumps(response("delta", {}, reason(total))) + "\n\n"
                yield "data: [DONE]\n\n"

            return ChatStream(sse(), media_type="text/event-stream")
        chunks, total = [], 0
        async for piece, n in output:
            chunks.append(piece)
            total += n
        return JSONResponse(response("message", {"role": "assistant", "content": "".join(chunks)}, reason(total)))


class Conversation:
    """The only writer of a socket, its committed prefix and positions."""

    def __init__(self, live, ws):
        self.live, self.ws = live, ws
        self.revision = -1
        self.prefix = Prompt()
        self.produced = 0
        self.paused = True
        self.closed_turn = False
        self.job = self.read = self.prefetch = None
        self.result = {}
        self.pieces = asyncio.Queue(maxsize=32)

    async def send(self, kind, **fields):
        if kind in ("paused", "done", "interrupted"):
            # The generation is fenced here. Publish once, never again on
            # the subsequent session finish or an interrupt while parked.
            self.result.pop("finish_reason", None)
            fields.update(self.result)
            self.result = {}
        await asyncio.wait_for(self.ws.send_json({"type": kind, "input_id": self.revision, **fields}), 10)

    async def generate(self, prompt, remaining):
        # Never queue an exception. A failed abort at a full queue would
        # block here forever while fence() waits for the producer to finish.
        async with aclosing(self.live.generate(prompt, remaining, result=self.result)) as output:
            async for text, n in output:
                await self.pieces.put((text, n))
        await self.pieces.put(None)
        return self.result.get("finish_reason")

    async def fence(self):
        if self.job:
            await cancel(self.job)
            self.job = None
            self.pieces = asyncio.Queue(maxsize=32)
        self.paused = True

    async def upload(self, prefix, tail):
        prefix_tokens = await asyncio.to_thread(self.live.count, prefix)
        # A fresh screen can arrive after the previous silent prefill. Keep
        # that prefill running only if this upload adds no media of its own.
        if len(prefix.items) > len(self.prefix.items) and prefix_tokens < self.live.context:
            await cancel(self.prefetch)
            self.prefetch = asyncio.create_task(self.live.warm(prefix))
        await self.send(
            "audio.open",
            rate=RATE,
            audio_flush=False,
            audio_images=1 if self.retain else 0,
            prefix_tokens=prefix_tokens,
            retain=self.retain,
        )
        pcm = bytearray()
        final = None
        while True:
            packet = await self.ws.receive()
            if packet["type"] == "websocket.disconnect":
                raise WebSocketDisconnect()
            data = packet.get("bytes")
            if data is not None:
                if not data or len(data) % 2 or len(pcm) + len(data) > MAX_PCM:
                    raise ValueError("invalid or oversized PCM16 block")
                pcm.extend(data)
                continue
            event = json.loads(packet["text"])
            if not isinstance(event, dict):
                raise ValueError("expected audio event")
            if event.get("type") == "cancel":
                raise WebSocketDisconnect()
            if self.retain and event.get("type") == "audio.image" and final is None:
                final = await asyncio.to_thread(picture, event.get("image_url"))
                continue
            if event != {"type": "audio.commit"} or not pcm:
                raise ValueError("expected audio.commit after PCM")
            break
        if final and (not prefix.items or final.key != prefix.items[-1].key):
            prefix += Prompt(IMAGE, (final,))
        return prefix + Prompt(AUDIO, (sound(pcm),)) + tail

    async def admit(self, body):
        start = self.revision < 0
        if body.get("type") != ("start" if start else "append"):
            raise ValueError("expected start followed by appends")
        if start:
            self.limit = budget(body, self.live.context)
            self.retain = body.get("retain") is True
            self.pause = body.get("pause_on_eos") is True
            if self.retain and not self.pause:
                raise ValueError("retention requires pause_on_eos")
        elif type(body.get("input_id")) is not int or body["input_id"] != self.revision + 1:
            raise ValueError("out-of-order input_id")
        silent = body.get("prefill_only", False)
        if type(silent) is not bool or silent and (not self.retain or not self.paused or body.get("stream_audio")):
            raise ValueError("invalid silent prefill")
        if body.get("stream_audio") and not start and not (self.paused and self.retain):
            raise ValueError("audio append requires retained idle session")
        update, tail = await asyncio.to_thread(fragment, body, start, silent)
        if not self.paused:
            # Revoke the outstanding lease before extending the prefix. Only
            # deltas already emitted on this socket can condition the next turn.
            await self.fence()
        if not start:
            # An unframed screen update sent during decode can reach us just
            # after EOS. Its template must not depend on who won that race.
            if update.text.startswith(END):
                update = Prompt(update.text.removeprefix(END), update.items)
            if not update.text.startswith("<|im_start|>"):
                update = Prompt("<|im_start|>user\n") + update
                suffix = Prompt(END if silent else END + ANSWER)
                if tail is None:
                    update += suffix
                else:
                    tail += suffix
            if not self.closed_turn:
                update = Prompt(END) + update
        self.revision += 1
        # A replacement input can fence its predecessor without emitting an
        # interruption event. No measurements cross the input boundary.
        self.result = {}
        prefix = self.prefix + update
        if tail is not None:
            prefix = await asyncio.wait_for(self.upload(prefix, tail), 35)
        if self.prefetch:
            await cancel(self.prefetch)
            self.prefetch = None
        used = await asyncio.to_thread(self.live.count, prefix)
        remaining = self.limit - self.produced
        if not prefix.text or used + remaining > self.live.context or remaining <= 0:
            raise ValueError("live context exhausted")
        self.prefix = prefix
        self.closed_turn = silent
        self.paused = silent
        self.last_delta = self.produced - 1
        await self.send(
            "input.accepted",
            first_position=self.produced,
            retain=self.retain,
            pause_on_eos=self.pause,
            prefill_only=silent,
            context_limit=self.live.context,
            context_used=used,
            context_remaining=self.live.context - used - remaining,
            output_remaining=remaining,
            image_patch_budgets=[64],
        )
        if silent:
            self.prefetch = asyncio.create_task(self.live.warm(prefix))
        else:
            self.job = asyncio.create_task(self.generate(prefix, remaining))

    async def run(self):
        next_piece = None
        try:
            while True:
                if self.read is None:
                    self.read = asyncio.create_task(self.ws.receive_json())
                if self.job is not None and next_piece is None:
                    next_piece = asyncio.create_task(self.pieces.get())
                pending = {self.read}
                if next_piece:
                    pending.add(next_piece)
                if self.job:
                    if self.job.done():
                        if self.job.cancelled():
                            raise RuntimeError("MiMo decoder cancelled unexpectedly")
                        self.job.result()
                    else:
                        pending.add(self.job)
                ready, _ = await asyncio.wait(pending, timeout=120, return_when=asyncio.FIRST_COMPLETED)
                if not ready:
                    raise TimeoutError()
                if self.read in ready:
                    msg = self.read.result()
                    self.read = None
                    if not isinstance(msg, dict):
                        raise ValueError("expected control message")
                    kind = msg.get("type")
                    if kind == "cancel":
                        return
                    if next_piece:
                        await cancel(next_piece)
                        next_piece = None
                    if kind in {"finish", "interrupt"}:
                        if self.revision < 0 or msg.get("input_id") != self.revision:
                            raise ValueError("wrong input_id")
                        if kind == "finish" and self.paused:
                            await self.send("done", finish_reason="stop")
                            return
                        if kind != "interrupt" or not self.retain:
                            raise ValueError("expected retained interruption")
                        await self.fence()
                        await self.send("interrupted", first_position=self.produced, needs_eos=not self.closed_turn)
                    else:
                        await self.admit(msg)
                    continue
                if next_piece not in ready:
                    # Producer completed independently of the queue. Check
                    # its result before waiting for another piece.
                    continue
                piece = next_piece.result()
                next_piece = None
                if piece is not None:
                    text, n = piece
                    self.produced += n
                    if text:
                        self.last_delta = self.produced - 1
                        self.prefix += Prompt(text)
                        await self.send("delta", position=self.last_delta, text=text)
                    continue
                reason = await self.job
                self.job = None
                if self.produced >= self.limit or reason == "length" or not self.pause:
                    await self.send(
                        "done", finish_reason=reason or ("length" if self.produced >= self.limit else "stop")
                    )
                    return
                self.produced = max(self.produced, self.last_delta + 2)
                self.prefix += Prompt(END)
                self.paused = self.closed_turn = True
                await self.send("paused", position=self.produced - 1)
        finally:
            await cancel(next_piece)


class Admission:
    """Bound retained prompts as well as concurrent decoders."""

    def __init__(self, app, live):
        self.app, self.live = app, live

    async def __call__(self, scope, receive, send):
        if scope.get("path") not in ("/v1/duplex", "/v1/chat/completions"):
            return await self.app(scope, receive, send)
        live = self.live
        if live.closing or live.broken or live.active >= live.sessions:
            if scope["type"] == "websocket":
                await receive()
                await send({"type": "websocket.accept"})
                await send({"type": "websocket.close", "code": 1013})
                return
            return await JSONResponse({"error": "no free session"}, status_code=503)(scope, receive, send)
        live.active += 1
        try:
            return await self.app(scope, receive, send)
        finally:
            live.active -= 1


def application(live, *, lifespan=None, api_key=None):
    from starlette.middleware import Middleware

    middleware = [Middleware(Admission, live=live)]
    if api_key:
        # Keep an unkeyed loopback worker usable without the Rust extension.
        from .front import _Keyed

        middleware.insert(0, Middleware(_Keyed, key=api_key))

    async def health(_):
        if live.broken:
            return JSONResponse({"status": "broken", "reason": live.broken}, status_code=503)
        return JSONResponse({"status": "ok", "sessions": live.active})

    async def ready(_):
        ok = not live.closing and not live.broken and live.active < live.sessions
        return JSONResponse(
            {"status": "ready" if ok else "unavailable", "slots": live.sessions - live.active},
            status_code=200 if ok else 503,
        )

    async def models(_):
        return JSONResponse({"object": "list", "data": [{"id": MODEL, "object": "model"}]})

    async def stats(_):
        return JSONResponse(dict(live.counters))

    return Starlette(
        routes=[
            WebSocketRoute("/v1/duplex", live.duplex),
            Route("/v1/models", models),
            Route("/v1/chat/completions", live.chat, methods=["POST"]),
            Route("/health", health),
            Route("/ready", ready),
            Route("/metrics/live", stats),
        ],
        middleware=middleware,
        lifespan=lifespan,
    )


@contextmanager
def cuda_toolkit(root=None):
    """Let FlashInfer build with the CUDA 13 wheels in a clean venv.

    A host toolkit may target a different CUDA major. Do not change system
    files or site-packages to provide the unversioned linker name.
    """
    cuda = Path(root or sysconfig.get_path("purelib")) / "nvidia/cu13"
    runtime = cuda / "lib/libcudart.so.13"
    if not (cuda / "bin/nvcc").is_file() or not runtime.is_file():
        yield
        return
    with tempfile.TemporaryDirectory(prefix="trio-cuda-") as tmp:
        (Path(tmp) / "libcudart.so").symlink_to(runtime)
        # The matching ninja binary is a console script in the venv.
        scripts = sysconfig.get_path("scripts")
        paths = {"PATH": str(cuda / "bin") + os.pathsep + scripts, "LD_LIBRARY_PATH": cuda / "lib", "LIBRARY_PATH": tmp}
        original = {key: os.environ.get(key) for key in (*paths, "CUDA_HOME")}
        try:
            for key, path in paths.items():
                os.environ[key] = os.pathsep.join(filter(None, (str(path), original[key])))
            os.environ["CUDA_HOME"] = str(cuda)
            yield
        finally:
            for key, value in original.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def build(model, *, tp=1, context=32768, memory=0.9, sessions=2, eager=False, api_key=None, batch_tokens=4096):
    """Load the checkpoint in the event loop that owns the engine and sessions."""
    from tokenizers import Tokenizer

    from .models.mimo_executor import MimoExecutor

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    if str(model) == MODEL:
        from huggingface_hub import snapshot_download

        model = snapshot_download(MODEL, revision=REVISION, ignore_patterns=["dflash/*", "assets/*", "*.pdf"])
    path = Path(model)
    config = json.loads((path / "config.json").read_text())
    if config.get("model_type") != "mimo_v2" or config.get("num_hidden_layers") != 48 or "audio_config" not in config:
        raise ValueError("Expected a MiMo-V2.6-Flash-RL multimodal checkpoint")
    if not 1 <= sessions <= min(context, batch_tokens):
        raise ValueError("session count must fit the context and batch budget")
    live = Live(None, Tokenizer.from_file(str(path / "tokenizer.json")), context, sessions)

    @asynccontextmanager
    async def lifespan(app):
        options = {"max_num_batched_tokens": min(batch_tokens, context)}
        if os.environ.get("TRIO_MIMO_MOE"):
            options["moe_backend"] = os.environ["TRIO_MIMO_MOE"]
        with cuda_toolkit():
            live.worker = MimoExecutor.create(
                str(path), tp=tp, context=context, memory=memory, max_seqs=sessions, eager=eager, **options
            )
            try:
                yield
            finally:
                live.worker.shutdown()

    return application(live, lifespan=lifespan, api_key=api_key), live


@contextmanager
def serving(a):
    """Serve through the same front door and shutdown fence as other Trio pipelines."""
    tp = a.tensor_parallel_size
    previous = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        if a.device and a.device != "cuda":
            devices = a.device.split(",")
            if not all(d.startswith("cuda:") and d[5:].isdigit() for d in devices) or len(set(devices)) != len(devices):
                raise ValueError("MiMo requires distinct CUDA devices, e.g. cuda:0,cuda:1")
            if tp is not None and tp != len(devices):
                raise ValueError("tensor parallelism does not match device count")
            tp = len(devices)
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(d[5:] for d in devices)
        if len(set(a.memory)) != 1 or not 0 < a.memory[0] <= 1:
            raise ValueError("MiMo requires one uniform GPU memory fraction")
        if tp is not None and tp not in (1, 2, 4, 8):
            raise ValueError("MiMo requires 1, 2, 4 or 8 tensor parallel ranks")
        yield build(
            a.model,
            tp=tp or 1,
            batch_tokens=a.max_num_batched_tokens,
            context=32768 if a.context is None else a.context,
            memory=a.memory[0],
            sessions=2 if a.sessions is None else a.sessions,
            eager=a.enforce_eager,
            api_key=a.api_key,
        )
    finally:
        if previous is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous


def start(model, *, host="127.0.0.1", port=8000, **kwargs):
    import uvicorn

    kwargs.setdefault("api_key", os.environ.get("TRIO_API_KEY"))
    app, _ = build(model, **kwargs)
    uvicorn.run(
        app,
        host=host,
        port=port,
        ws_max_size=16 << 20,
        ws_max_queue=16,
        ws_per_message_deflate=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default=MODEL)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument("--tp", default=1, type=int)
    parser.add_argument("--sessions", default=2, type=int)
    parser.add_argument("--context", default=32768, type=int)
    parser.add_argument("--memory", default=0.9, type=float)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--api-key", default=os.environ.get("TRIO_API_KEY"))
    start(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
