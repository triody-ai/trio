"""The OpenAI-compatible API of a server (`server.py`): chat, completions, speech, images, and what is served.

Each HTTP request becomes one engine session (`Session`); its events come back through an asyncio queue.  The
API owns text: tokenizing, chat templates, stop strings, detokenizing.  The engine only ever sees tokens.  A
call is `calls.py`'s, over a WebSocket (/v1/realtime) or over WebRTC (/v1/realtime/calls, `rtc.py`), and
`create_app` gives each its route.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import partial

import numpy as np
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from . import catalog, front
from .audio import decode_wav, resample
from .calls import realtime
from .front import refuse
from .server import Server, Session, _lm
from .tokenizer import Detokenizer


def _sampling(body: dict, eos: list[int]) -> dict:
    return {
        "temperature": float(body.get("temperature", 1.0)),
        "top_p": float(body.get("top_p", 1.0)),
        "top_k": int(body.get("top_k", -1)),
        "max_new": int(body.get("max_tokens") or body.get("max_completion_tokens") or 256),
        "eos": [] if body.get("ignore_eos") else eos,
        **_seed(body),
    }


def _seed(body: dict) -> dict:
    """What a request that names a seed adds to its sampling: its draws are the seed's, not its session's, so
    the request asked again draws the same."""
    seed = body.get("seed")
    if seed is None:
        return {}
    if type(seed) is not int or not 0 <= seed < 1 << 63:
        raise ValueError("seed must be a whole number from 0 to 2^63 - 1")
    return {"seed": seed}


def _stops(body: dict) -> list[str]:
    stop = body.get("stop") or []
    return [stop] if isinstance(stop, str) else list(stop)


class Completion:
    """Text accumulated for one session, with stop-string handling.

    The last `hold` characters are kept back until it is clear they do
    not begin a stop string.
    """

    def __init__(self, server: Server, stops: list[str]):
        self.detok = Detokenizer(server.served.tok)
        self.stops = stops
        self.hold = max((len(s) - 1 for s in stops), default=0)
        self.text = ""
        self.sent = 0
        self.tokens = 0
        self.finish: str | None = None

    def push(self, token: int) -> str:
        self.tokens += 1
        piece = self.detok.push(token)
        if not piece:
            return ""
        self.text += piece
        for s in self.stops:
            i = self.text.find(s, max(0, self.sent - self.hold))
            if i >= 0:
                self.finish = "stop"
                self.text = self.text[:i]
                return self._emit(i)
        return self._emit(len(self.text) - self.hold)

    def flush(self) -> str:
        return self._emit(len(self.text))

    def _emit(self, upto: int) -> str:
        if upto <= self.sent:
            return ""
        out = self.text[self.sent : upto]
        self.sent = upto
        return out


def _clip(server: Server, audio):
    """An input_audio part's WAV as the encoder's element."""
    if not isinstance(audio, dict) or not isinstance(audio.get("data"), str):
        raise ValueError("input_audio needs base64 WAV in data")
    if audio.get("format", "wav") != "wav":
        raise ValueError("input_audio.format must be wav")
    x, rate = decode_wav(base64.b64decode(audio["data"]))
    if len(x) > server.served.encoder.seconds * rate:
        raise ValueError(f"a clip is longer than the {server.served.encoder.seconds} s the encoder takes")
    return server.served.encoder.clip(resample(x, rate, server.served.encoder.rate))


def _image(server: Server, image):
    """An image_url part's data URL as the encoder's element: decoded, turned upright, resized to the processor's size."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    url = image.get("url") if isinstance(image, dict) else image
    if not isinstance(url, str) or not url.startswith("data:"):
        raise ValueError("image_url must be a data URL (data:image/png;base64,...)")
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))).convert("RGB")
    except Image.DecompressionBombError:
        raise ValueError("image_url holds an image too large to decode") from None
    except (UnidentifiedImageError, OSError, IndexError):
        raise ValueError("image_url does not hold an image") from None
    encoder = server.served.encoder
    if isinstance(image, dict) and "max_patches" in image:
        budget = image["max_patches"]
        if type(budget) is not int or budget not in getattr(encoder, "image_patch_budgets", ()):
            raise ValueError("unsupported image patch budget")
        h, w = encoder.fit(img.height, img.width, max_patches=budget)
    else:
        h, w = encoder.fit(img.height, img.width)
    return encoder.image(np.asarray(img.resize((w, h), Image.Resampling.BICUBIC)))


def _media(server: Server, messages: list) -> tuple[list, list]:
    """The messages with OpenAI's input_audio and image_url parts as the template's audio and image parts, and those as elements."""
    if not isinstance(messages, list) or not all(
        isinstance(m, dict) and isinstance(m.get("role"), str) for m in messages
    ):
        raise ValueError("messages must be a list of objects with a role")
    out, media = [], []
    for m in messages:
        if isinstance(m.get("content"), list):
            parts = []
            for part in m["content"]:
                if not isinstance(part, dict):
                    raise ValueError("a content part must be an object")
                kind = part.get("type")
                if kind in ("video", "video_url", "input_video") or "video" in part:
                    raise ValueError("video input is not supported")
                if kind in ("input_audio", "image_url"):
                    if not server.served.media_pipelines:
                        raise ValueError(
                            f"{server.model} takes no clips or images (Qwen2.5-Omni does: trio serve {catalog.BY['qwen-omni'].model})"
                        )
                    if kind == "input_audio":
                        media.append(_clip(server, part.get("input_audio")))
                        part = {"type": "audio"}
                    else:
                        media.append(_image(server, part.get("image_url")))
                        part = {"type": "image"}
                parts.append(part)
            m = {**m, "content": parts}
        out.append(m)
    return out, media


def _request(server: Server, prompt: list[int], body: dict, voice: str | None, media: list = ()) -> tuple:
    """What one chat or completion opens to the engine; raises ValueError before anything is sent."""
    asked = bool(body.get("max_tokens") or body.get("max_completion_tokens"))
    return server.served.chat(prompt, _sampling(body, server.served.eos), voice, media, asked)


async def _run(server: Server, request: Request, session: Session, body: dict):
    """Drive one generation; yields (delta_text, finish_reason | None, tokens so far, pcm | None).

    Text comes as it is generated.  With a voice, the speech comes in
    chunks of its own, each a little behind the text, the last one possibly
    after the text's finish.
    """
    text = session.pipeline.outputs[0].name
    sampling = session.sampling[_lm(session.pipeline)]
    speaking = len(session.pipeline.outputs) > 1  # the client reads a second stream: the answer's voice
    c = Completion(server, _stops(body))
    text_done = False
    how = "aborted"  # unless the answer ends of itself, short of the session: the client went
    try:
        async for e in session:
            if e.kind == "output" and e.stream != text:
                yield "", None, c.tokens, e.data
                if await request.is_disconnected():
                    return
            elif e.kind == "output":
                token = e.data[0]
                if token in sampling["eos"]:
                    text_done = True
                    yield c.flush(), "stop", c.tokens, None
                    if not speaking:
                        how = "finished"
                        return
                    continue
                delta = c.push(token)
                if c.finish:
                    yield delta, "stop", c.tokens, None
                    how = "finished"
                    return
                if delta:
                    yield delta, None, c.tokens, None
                if await request.is_disconnected():
                    return
            elif e.kind == "finished":
                if not text_done:
                    yield c.flush(), "length" if c.tokens >= sampling["max_new"] else "stop", c.tokens, None
            else:
                raise RuntimeError(e.reason)
    finally:
        session.close(how)  # an answer that stops short of the session (a stop string, a client gone) ends it


def _sse(obj) -> bytes:
    return f"data: {json.dumps(obj)}\n\n".encode()


def wav_header(rate: int, channels: int = 1, bits: int = 16, data_bytes: int = 0xFFFFFFFF - 44) -> bytes:
    """A RIFF header; the default length means "until the stream ends"."""
    block = channels * bits // 8
    return b"".join(
        [
            b"RIFF",
            (data_bytes + 36).to_bytes(4, "little"),
            b"WAVE",
            b"fmt ",
            (16).to_bytes(4, "little"),
            (1).to_bytes(2, "little"),
            channels.to_bytes(2, "little"),
            rate.to_bytes(4, "little"),
            (rate * block).to_bytes(4, "little"),
            block.to_bytes(2, "little"),
            bits.to_bytes(2, "little"),
            b"data",
            data_bytes.to_bytes(4, "little"),
        ]
    )


def no_text() -> JSONResponse:
    return refuse("server has no language model")


async def models(server: Server, _: Request):
    pipelines = [
        name
        for name, p in (
            ("text", server.served.text_pipeline),
            ("speech", server.served.speech_pipeline),
            ("image", server.served.image_pipeline),
            ("omni", server.served.omni_pipeline),
        )
        if p
    ]
    inputs = [
        name
        for name, p in (
            ("text", server.served.text_pipeline),
            ("audio", server.served.media_pipelines),
            ("image", server.served.media_pipelines),
        )
        if p
    ]
    if server.served.duplex_pipeline is not None:
        pipelines.append("realtime")
    return JSONResponse(
        {
            "object": "list",
            "data": [
                {
                    "id": server.model,
                    "object": "model",
                    "owned_by": "trio",
                    "pipelines": pipelines,
                    "inputs": inputs,
                    "voices": server.served.voices,
                    # Whether a call may say who the model is: one that is who its checkpoint is refuses a role.
                    **({"instructions": server.served.duplex.instructions} if server.served.duplex else {}),
                }
            ],
        }
    )


@dataclass
class _AudioTail:
    # Both token slices begin at a valid template boundary. Replacing
    # a prefetched image needs the entire prompt on a fresh branch.
    suffix: list[int]
    replacement: list[int] | None
    deferred: list


def _live_input(served, pipeline, tokens, media):
    prompt, inputs, condition = served.open(pipeline, tokens, media)
    return (prompt, inputs["media"], condition) if condition else (prompt, inputs["media"])


def _fragment(server, pipeline, body, start, retain=False):
    served = server.served
    tail = None
    prefix = 0
    silent = body.get("prefill_only", False)
    if type(silent) is not bool or (silent and (not retain or body.get("stream_audio") is True)):
        raise ValueError("prefill_only requires a retained sequence and a complete fragment")
    if start:
        messages, media = _media(server, body.get("messages"))
        tokens = served.tok.encode(served.tok.chat(messages, add_generation_prompt=not silent))
        if (
            body.get("cache_system") is True
            and len(messages) > 1
            and messages[0]["role"] == "system"
            and isinstance(messages[0].get("content"), str)
        ):
            # A template can change its prelude based on later instructions.
            # Never let the caller select a length or any part of a user turn.
            candidate = served.tok.encode(served.tok.chat(messages[:1], add_generation_prompt=False))
            if tokens[: len(candidate)] == candidate:
                prefix = min(len(candidate), 4096)
    else:
        parts = body.get("content")
        kinds = {"text", "image_url", "audio" if body.get("stream_audio") is True else "input_audio"}
        if (
            not isinstance(parts, list)
            or not parts
            or not all(isinstance(p, dict) and p.get("type") in kinds for p in parts)
        ):
            raise ValueError("expected text, image_url or input_audio parts")
        messages, media = _media(server, [{"role": "user", "content": parts}])
        slots = iter(media)
        tokens = []
        for part in messages[0]["content"]:
            if part["type"] == "text":
                if not isinstance(part.get("text"), str):
                    raise ValueError("expected a text string")
                tokens.extend(served.tok.encode(part["text"]))
            elif part["type"] == "audio":
                tokens.append(served.encoder.audio_token)
            else:
                tokens.append(next(slots).token)
    if start and hasattr(served.encoder, "live_markers"):
        tokens = served.encoder.live_markers(tokens)
    if body.get("stream_audio") is True:
        # Split the *rendered* prompt, not its source messages. This keeps
        # template whitespace, media order and BPE boundaries identical.
        marker = served.encoder.audio_token
        if tokens.count(marker) != 1 or any(m.token == marker for m in media):
            raise ValueError("stream_audio requires one open audio part")
        cut = tokens.index(marker)
        if not cut or served.encoder.image_token in tokens[cut:]:
            raise ValueError("expected a nonempty prefix and audio as last media")
        # A retained sequence includes earlier turns. Superseding a prefetched
        # image by starting a fresh branch would discard that entire prefix.
        if retain and body.get("defer_image") is True:
            raise ValueError("defer_image cannot replace a retained sequence")
        editable = not retain and len(media) == 1 and media[0].token == served.encoder.image_token
        if editable and body.get("defer_image") is True:
            image = served.encoder.image_token
            if tokens.count(image) != 1 or not 0 < tokens.index(image) < cut:
                raise ValueError("expected one image following a nonempty prefix and preceding audio")
            cut = tokens.index(image)
            suffix = tokens[cut:]
            tail = _AudioTail(suffix, suffix, media)
            media = []
        else:
            tail = _AudioTail(tokens[cut:], tokens if editable else None, [])
        tokens = tokens[:cut]
    if silent and not tokens:
        raise ValueError("expected a nonempty observation")
    return _live_input(served, pipeline, tokens, media), tail, prefix


async def _receive_audio(ws, server, pipeline, tail, prefill=None):
    """Receive bounded PCM16LE. Each committed clip is normalized exactly once."""
    served = server.served
    enc = served.encoder
    pcm = bytearray()
    received = images = 0

    def clip():
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        # A final partial packet just after audio.flush may be shorter than
        # one acoustic token. Keep every actual sample and pad only the tail.
        minimum = getattr(enc, "min_live_samples", 0)
        if samples.size < minimum:
            samples = np.pad(samples, (0, minimum - samples.size))
        return enc.clip(samples)

    while True:
        packet = await ws.receive()
        if packet["type"] == "websocket.disconnect":
            return None
        block = packet.get("bytes")
        if block is not None:
            received += len(block)
            if not block or len(block) % 2 or received > 2 * enc.rate * enc.seconds:
                raise ValueError("invalid or oversized PCM16 block")
            pcm.extend(block)
            continue
        message = json.loads(packet["text"])
        if message == {"type": "cancel"}:
            return None
        if prefill and message == {"type": "audio.flush"}:
            # A caller can commit a complete acoustic segment but continue
            # listening without asking the decoder to say anything yet.
            if len(pcm) < 2 * enc.rate * 64 // 100:
                raise ValueError("audio.flush requires at least 640 ms of fresh audio")
            prefill(clip())
            pcm.clear()
            continue
        if prefill and isinstance(message, dict) and message.get("type") == "audio.image":
            images += 1
            if images > 12 or message.keys() != {"type", "image_url"}:
                raise ValueError("expected at most 12 audio.image updates")
            prefill(await asyncio.to_thread(_image, server, message["image_url"]))
            continue
        if not isinstance(message, dict) or message.get("type") != "audio.commit" or not received:
            raise ValueError("expected PCM16 blocks then audio.commit")
        if not pcm:
            # A flush exactly at the end already inserted the last audio marker.
            if message.keys() != {"type"} or len(tail.suffix) == 1:
                raise ValueError("missing assistant suffix after audio.flush")
            return _live_input(served, pipeline, tail.suffix[1:], []), False
        if message.keys() == {"type", "image_url"} and tail.replacement is not None:
            image = await asyncio.to_thread(_image, server, message["image_url"])
            return _live_input(served, pipeline, tail.replacement, [image, clip()]), True
        if message.keys() != {"type"}:
            raise ValueError("image replacement requires a single initial image")
        return _live_input(served, pipeline, tail.suffix, [*tail.deferred, clip()]), False


async def duplex(server: Server, ws: WebSocket):
    """One live generation. Only the loop below may admit an update or publish a token."""
    await ws.accept()
    session = None
    reader = output = None
    served = server.served
    pipeline = served.live_pipeline
    limit = served.lm.cfg.max_position

    retain = False
    positions = 0

    async def read(start=False):
        body = await ws.receive_json()
        if not isinstance(body, dict):
            raise ValueError("expected a JSON object")
        if body.get("type") == "cancel":
            return None
        if not start and body.get("type") in ("finish", "interrupt"):
            return body, None
        if body.get("type") != ("start" if start else "append"):
            raise ValueError("expected start followed by append messages")
        return body, await asyncio.to_thread(
            _fragment, server, pipeline, body, start, body.get("retain") is True if start else retain
        )

    def extend(fragment, prefill=False):
        nonlocal positions
        first = server.engine.inject(session.id, *fragment, limit=limit, prefill_only=prefill)
        positions += len(fragment[0])
        return first

    def prefill(element):
        extend(_live_input(served, pipeline, [element.token], [element]), True)

    async def upload(tail, input_id, prefix_tokens):
        opened = {"type": "audio.open", "rate": served.encoder.rate, "prefix_tokens": prefix_tokens}
        if retain:
            opened.update(retain=True, input_id=input_id, audio_images=12, audio_flush=True)
        if tail.replacement is not None:
            opened["replace_image"] = True
        if tail.deferred:
            opened["image_deferred"] = True
        await ws.send_json(opened)
        return await asyncio.wait_for(
            _receive_audio(ws, server, pipeline, tail, prefill if retain else None), served.encoder.seconds + 5
        )

    def accepted(input_id, first):
        event = {"type": "input.accepted", "input_id": input_id, "first_position": first}
        if silent:
            event["prefill_only"] = True
        if retain:
            budget = sampling["max_new"]
            event.update(
                retain=True,
                context_limit=limit,
                context_used=positions + first,
                context_remaining=limit - budget - positions,
                output_remaining=budget - first,
            )
        return event

    try:
        initial = await asyncio.wait_for(read(True), 30)
        if initial is None:
            return
        body, (fragment, tail, prefix) = initial
        sampling = _sampling(body, served.eos)
        pause_on_eos = body.get("pause_on_eos") is True and bool(sampling["eos"])
        retain = body.get("retain") is True
        if retain and not pause_on_eos:
            raise ValueError("retention requires pause_on_eos and a stop token")
        if not 0 < sampling["max_new"] < limit:
            raise ValueError("invalid output budget")

        def start(fragment, prefill):
            nonlocal session, positions
            lm = pipeline.writer(pipeline.outputs[0]).name
            session = Session(server, pipeline, {lm: ("tokens", [])}, {lm: sampling}, lag=256)
            positions = len(fragment[0])
            if prefix:
                return server.engine.start_live(session.id, *fragment, limit=limit, prefix=prefix, prefill_only=prefill)
            server.engine.inject(session.id, *fragment, limit=limit, prefill_only=prefill)
            return 0

        silent = body.get("prefill_only", False)
        reused = start(fragment, silent or tail is not None)
        replaced = False
        if tail is not None:
            commit = await upload(tail, 0, len(fragment[0]))
            if commit is None:
                return
            fragment, replaced = commit
            del commit
            if replaced and not tail.deferred:
                # The prefetched branch never sampled. Its visual context,
                # including recurrent state, must not reach the first sample.
                session.close()
                reused = start(fragment, False)
            else:
                extend(fragment)
        del initial, fragment, tail
        stops = _stops(body)
        completion = Completion(server, stops)
        revision = seen = produced = first = 0
        paused = silent
        eos = False
        boundaries = {}
        admitted = accepted(0, 0)
        if pause_on_eos:
            admitted["pause_on_eos"] = True
        if body.get("image_patch_budgets") is True and (budgets := getattr(served.encoder, "image_patch_budgets", ())):
            admitted["image_patch_budgets"] = budgets
        if replaced:
            admitted["image_replaced"] = True
        if body.get("cache_system") is True:
            admitted["reused_tokens"] = reused
        del body
        await ws.send_json(admitted)
        reader = asyncio.create_task(read())
        if not paused:
            output = asyncio.create_task(anext(session))
        idle = 60 if retain else 4
        while True:
            ready, _ = await asyncio.wait(
                [reader] if paused else [reader, output],
                return_when=asyncio.FIRST_COMPLETED,
                timeout=idle if paused else 120,
            )
            if not ready:
                raise TimeoutError
            if reader in ready:
                update = reader.result()
                if update is None:
                    return
                body, data = update
                if type(body.get("input_id")) is not int:
                    raise ValueError("expected integer input_id")
                if data is None:
                    if body["input_id"] != revision:
                        raise ValueError("expected current input_id")
                    if body["type"] == "finish" and paused:
                        session.close("finished")
                        await ws.send_json({"type": "done", "finish_reason": "stop", "input_id": revision})
                        return
                    if body["type"] != "interrupt" or not retain:
                        raise ValueError("expected finish for the paused input or interrupt with retention")
                    # One sample may already be launched. Drain through the
                    # scheduler's fence before acknowledging the cut. None of
                    # that trailing text may escape into the next answer.
                    fence = extend(([], []), True)
                    while produced < fence:
                        event = await asyncio.wait_for(output, 120)
                        output = None
                        if event.kind == "output":
                            produced = event.pos + 1
                            eos = event.data[0] in sampling["eos"]
                        elif session.over:
                            raise ValueError("generation terminated during interruption")
                        if produced < fence:
                            output = asyncio.create_task(anext(session))
                    paused = True
                    boundaries.clear()
                    await ws.send_json(
                        {
                            "type": "interrupted",
                            "input_id": revision,
                            "first_position": fence,
                            "needs_eos": not silent and not (fence > first and eos),
                        }
                    )
                    reader = asyncio.create_task(read())
                    continue
                fragment, tail, _ = data
                if body["input_id"] != revision + 1:
                    raise ValueError("input_id must increase by one")
                silent = body.get("prefill_only", False)
                if silent and not paused:
                    raise ValueError("prefill_only requires a paused or interrupted session")
                if tail is not None:
                    if not retain or not paused:
                        raise ValueError("audio append requires a paused or interrupted retained session")
                    extend(fragment, True)
                    commit = await upload(tail, revision + 1, len(fragment[0]))
                    if commit is None:
                        return
                    fragment, _ = commit
                    del commit
                first = extend(fragment, silent)
                del fragment, tail, body, data, update
                revision += 1
                await ws.send_json(accepted(revision, first))
                reader = asyncio.create_task(read())
                if silent:
                    # No sample can belong to this observation. The next
                    # decode request will own the same first_position.
                    continue
                boundaries[first] = revision
                if paused:
                    paused = False
                    completion = Completion(server, stops)
                    if output is None:
                        output = asyncio.create_task(anext(session))
            if output not in ready:
                continue
            event = output.result()
            output = None
            if event.kind == "output":
                pos = event.pos
                produced = pos + 1
                seen = boundaries.pop(pos, seen)
                token = event.data[0]
                eos = token in sampling["eos"]
                delta = "" if eos else completion.push(token)
                reason = (
                    "stop"
                    if completion.finish or (eos and seen == revision)
                    else "length"
                    if pos + 1 >= sampling["max_new"]
                    else None
                )
                if reason:
                    delta += completion.flush()
                if delta:
                    await ws.send_json({"type": "delta", "position": pos, "input_id": seen, "text": delta})
                if pause_on_eos and eos and seen == revision and pos + 1 < sampling["max_new"]:
                    paused = True
                    await ws.send_json({"type": "paused", "position": pos, "input_id": seen})
                    continue
                if reason:
                    session.close("finished")
                    await ws.send_json({"type": "done", "finish_reason": reason, "input_id": seen})
                    return
            elif session.over:
                raise ValueError("generation terminated")
            output = asyncio.create_task(anext(session))
    except asyncio.TimeoutError:
        with suppress(WebSocketDisconnect, OSError, RuntimeError):
            await ws.send_json({"type": "error", "message": "duplex operation timed out"})
    except (WebSocketDisconnect, OSError):
        return
    except (ValueError, TypeError, OverflowError, front.Refused) as exc:
        await ws.send_json({"type": "error", "message": str(exc)})
    finally:
        if session:
            session.close()
        tasks = [t for t in (reader, output) if t]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        with suppress(WebSocketDisconnect, OSError, RuntimeError):
            await ws.close()


async def chat(server: Server, request: Request):
    if server.served.text_pipeline is None:
        return no_text()
    body = await front.body(request)
    voice = fmt = None
    try:
        # Decoding and resampling media is work: off the event loop, so other streams keep flowing.
        messages, media = await asyncio.to_thread(_media, server, body.get("messages"))
    except ValueError as e:
        return refuse(str(e))
    if "audio" in (body.get("modalities") or []):
        # OpenAI's audio chat: the text goes into the audio transcript, the speech is base64 in the message.
        if server.served.omni_pipeline is None:
            return refuse(
                f"{server.model} does not speak (an omni model does: trio serve {catalog.BY['qwen3-omni'].model})"
            )
        if _stops(body):
            return refuse("stop strings cannot cut speech")
        audio = body.get("audio") or {}
        fmt = audio.get("format", "wav")
        if fmt not in ("wav", "pcm16"):
            return refuse("audio.format must be wav or pcm16")
        want = str(audio.get("voice", server.served.voices[0]))
        voice = next((n for n in server.served.voices if n.lower() == want.lower()), None)
        if voice is None:
            return refuse(f"audio.voice must be one of {server.served.voices}")
        if server.served.system_prompt and not any(m["role"] == "system" for m in messages):
            messages = [{"role": "system", "content": server.served.system_prompt}, *messages]
    text = server.served.tok.chat(messages, add_generation_prompt=True)
    prompt = server.served.tok.encode(text)
    try:
        submission = _request(server, prompt, body, voice, media)
    except ValueError as e:
        return refuse(str(e))
    opened = Session(server, *submission)
    n_prompt = len(opened.prompts[_lm(opened.pipeline)][1])  # with the clips' and images' positions
    session = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    aid = f"audio_{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    def encode(pcm: bytes, header: bytes = b"") -> str:
        return base64.b64encode(header + pcm).decode()

    def chunk(delta: dict, finish, modality: str | None = None):
        # `modality` says what a chunk carries, as vLLM-Omni's server and benchmark client have it.
        out = {
            "id": session,
            "object": "chat.completion.chunk",
            "created": created,
            "model": server.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        return out if modality is None else {**out, "modality": modality}

    if body.get("stream"):

        async def stream():
            yield _sse(chunk({"role": "assistant", "content": ""}, None))
            finish = "stop"
            async for delta, f, _, pcm in _run(server, request, opened, body):
                if delta:
                    yield _sse(
                        chunk(
                            {"content": delta} if voice is None else {"audio": {"id": aid, "transcript": delta}},
                            None,
                            "text",
                        )
                    )
                if pcm is not None:
                    # A streamed wav chunk is a file of its own, so a player (or a benchmark) can take each as it comes.
                    header = wav_header(server.served.sample_rate, data_bytes=len(pcm)) if fmt == "wav" else b""
                    yield _sse(chunk({"audio": {"id": aid, "data": encode(pcm, header)}}, None, "audio"))
                finish = f or finish
            yield _sse(chunk({}, finish))
            yield b"data: [DONE]\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    text, finish, n, speech = "", "stop", 0, b""
    async for delta, f, n, pcm in _run(server, request, opened, body):  # noqa: B007  (the last n is the count)
        text += delta
        finish = f or finish
        speech += pcm or b""
    message = {"role": "assistant", "content": text}
    if voice is not None:
        header = wav_header(server.served.sample_rate, data_bytes=len(speech)) if fmt == "wav" else b""
        message = {
            "role": "assistant",
            "content": None,
            "audio": {"id": aid, "data": encode(speech, header), "transcript": text},
        }
    return JSONResponse(
        {
            "id": session,
            "object": "chat.completion",
            "created": created,
            "model": server.model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": n_prompt, "completion_tokens": n, "total_tokens": n_prompt + n},
        }
    )


async def completions(server: Server, request: Request):
    if server.served.text_pipeline is None:
        return no_text()
    body = await front.body(request)
    p = body.get("prompt")
    if not isinstance(p, str | list):
        return refuse("prompt is a string, or a list of token ids")
    prompt = p if isinstance(p, list) else server.served.tok.encode(p)
    try:
        submission = _request(server, prompt, body, None)
    except ValueError as e:
        return refuse(str(e))
    opened = Session(server, *submission)
    session = f"cmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    def obj(text, finish, kind="text_completion"):
        return {
            "id": session,
            "object": kind,
            "created": created,
            "model": server.model,
            "choices": [{"index": 0, "text": text, "finish_reason": finish}],
        }

    if body.get("stream"):

        async def stream():
            async for delta, finish, _, _ in _run(server, request, opened, body):
                if delta or finish:
                    yield _sse(obj(delta, finish))
            yield b"data: [DONE]\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    text, finish = "", "stop"
    async for delta, f, _, _ in _run(server, request, opened, body):
        text += delta
        finish = f or finish
    return JSONResponse(obj(text, finish))


async def speech(server: Server, request: Request):
    served = server.served
    if served.speak is None:
        return refuse("server has no speech pipeline")
    body = await front.body(request)
    fmt = body.get("response_format", "wav")
    if fmt not in ("wav", "pcm"):
        return refuse("response_format must be wav or pcm")
    if not isinstance(body.get("input"), str):
        return refuse("input is the text to speak")
    try:
        named = {k: float(body[k]) for k in ("temperature", "top_p", "repetition_penalty") if k in body}
    except (TypeError, ValueError):
        return refuse("temperature, top_p and repetition_penalty are numbers")
    opened = Session(server, *served.speak(body["input"], body.get("voice"), named))

    async def stream():
        if fmt == "wav":
            yield wav_header(served.sample_rate)
        async for e in opened:
            if e.kind == "output":
                yield e.data
            elif e.kind == "failed":
                raise RuntimeError(e.reason)

    return StreamingResponse(stream(), media_type=f"audio/{fmt}")


async def images(server: Server, request: Request):
    served = server.served
    if served.picture is None:
        return refuse("server has no image pipeline")
    body = await front.body(request)
    try:
        n = int(body.get("n", 1))
        seed = body.get("seed")
        seeds = [None if seed is None else int(seed) + i for i in range(n)]
    except (TypeError, ValueError):
        return refuse("n and seed are whole numbers")
    try:
        asked = [served.picture(body.get("prompt"), seed) for seed in seeds]
    except ValueError as e:
        return refuse(str(e))
    results = [None] * n
    # Every picture's session is opened before any is waited for: refused one, the request is refused, and
    # the ones that were opened are dropped with the list.
    opened = [Session(server, *ask) for ask in asked]

    async def one(i: int):
        async for e in opened[i]:
            if e.kind == "output":
                results[i] = base64.b64encode(e.data).decode()
            elif e.kind == "failed":
                raise RuntimeError(e.reason)

    await asyncio.gather(*(one(i) for i in range(n)))
    return JSONResponse({"created": int(time.time()), "data": [{"b64_json": r} for r in results]})


async def policy(server: Server, request: Request):
    """GET: each stepper's knobs.  POST any knobs of `trio_engine.recipe.Knobs` ({"release": "hold" | "greedy" |
    "fifo" | "window", "window_ms", "guard_ms" (negative: measured), "scale", "admit_late", ...}) and "ingress":
    "beat" | "arrival": every stepper run so from the next tick (and the calls that open from now taken so:
    `Server.ingress`), and the knobs as they now are.  Only on a server started with TRIO_JOURNAL set: knobs
    but the recipe's are something to measure, not to serve by."""
    change = await front.body(request) if request.method == "POST" else {}
    ingress = change.pop("ingress", server.ingress)
    if ingress not in ("beat", "arrival"):
        return refuse(f'ingress is "beat" or "arrival", not {ingress!r}')
    try:
        now = server.engine.turn(**change)
    except (TypeError, ValueError) as e:
        return refuse(str(e))
    server.ingress = ingress
    return JSONResponse({"knobs": now, "ingress": ingress})


async def journal(server: Server, request: Request):
    """What the engine did since this was last asked (trio_engine/bench/explain.py: summary), and a fresh page.  Only
    on a server started with TRIO_JOURNAL set: the journal keeps what every batch made.  `?save=PATH`: the
    whole of it as well, at PATH on the server's disk, for a replay (`Journal.load`)."""
    from .bench.explain import summary

    core = server.engine.core
    save = request.query_params.get("save")
    with server.engine.lock:
        out = summary(core) if core.recording else None
        if save and core.recording:
            core.save(save)
        core.start()
    import torch

    if out is not None:
        # What each thread of this process spent on a CPU since last asked, as the kernel counts it: the
        # event loop's share and the steppers' are one interpreter's, and this is how much each took of it.
        from pathlib import Path

        tick, now = os.sysconf("SC_CLK_TCK"), {}
        for t in threading.enumerate():
            try:
                f = Path(f"/proc/self/task/{t.native_id}/stat").read_text().rsplit(")", 1)[1].split()
                now[t.name] = now.get(t.name, 0.0) + (int(f[11]) + int(f[12])) / tick
            except (OSError, IndexError, ValueError):
                pass
        out["cpu_seconds"] = {
            n: round(v - server.cpu.get(n, 0.0), 2) for n, v in now.items() if v - server.cpu.get(n, 0.0) >= 0.05
        }
        server.cpu = now
    if out is not None and torch.cuda.is_available():
        stats = torch.cuda.memory_stats()
        now = {k: stats.get(k, 0) for k in ("num_device_alloc", "num_alloc_retries", "num_ooms")}
        out["allocator"] = {k: v - server.allocator.get(k, 0) for k, v in now.items()}
        server.allocator = now
    return JSONResponse(out)


async def webrtc(server: Server, request: Request):
    """POST /v1/realtime/calls: a call over WebRTC (`rtc.py`), the wire of a browser across the internet."""
    try:
        from . import rtc
    except ImportError:
        return refuse(
            "calls over WebRTC need aiortc, which the extra of a model that takes calls brings: "
            "pip install 'trio-engine[duplex]' or 'trio-engine[minicpm-o]'",
            501,
        )
    return await rtc.offer(server, request)


@contextmanager
def serving(a) -> Iterator[tuple]:
    """A model as `trio serve` serves it, from its arguments, loaded and warm: (the app, its engine)."""
    server = Server(
        a.model,
        a.device,
        a.memory,
        a.max_num_batched_tokens,
        pipeline=a.pipeline,
        steps=a.steps,
        guidance=a.guidance,
        sessions=a.sessions,
        idle_timeout=a.idle_timeout,
        max_session_seconds=a.max_session_seconds,
        ice_servers=a.ice_server,
        **{k: v for k in ("context", "flow_steps", "delegate", "remember") if (v := getattr(a, k, None)) is not None},
    )
    server.start()
    server.warm()
    try:
        yield create_app(server, a.api_key), server.engine
    finally:
        server.close()


def create_app(server: Server, api_key: str | None = None) -> Starlette:
    """The app of a server: every server's front (`front.app`), and behind it this server's routes, each a function
    above (or `calls.realtime`, a call over a WebSocket) handed the server."""
    app = front.app(
        server.engine,
        [
            *(
                [
                    Route("/journal", partial(journal, server)),
                    Route("/policy", partial(policy, server), methods=["GET", "POST"]),
                ]
                if os.environ.get("TRIO_JOURNAL")
                else []
            ),
            Route("/v1/models", partial(models, server)),
            Route("/v1/chat/completions", partial(chat, server), methods=["POST"]),
            Route("/v1/completions", partial(completions, server), methods=["POST"]),
            Route("/v1/audio/speech", partial(speech, server), methods=["POST"]),
            Route("/v1/images/generations", partial(images, server), methods=["POST"]),
            *(
                [WebSocketRoute("/v1/duplex", partial(duplex, server))]
                if getattr(getattr(server, "served", None), "live_pipeline", None)
                else []
            ),
            WebSocketRoute("/v1/realtime", partial(realtime, server)),
            Route("/v1/realtime/calls", partial(webrtc, server), methods=["POST"]),
        ],
        api_key,
    )
    app.state.closing = server.closing
    return app
