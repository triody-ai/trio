"""AmphionLive full-duplex sessions over the 80 ms realtime protocol."""

import asyncio
import base64
import io
import json
import uuid
import wave


def capabilities(modalities):
    return dict(
        interaction="native",
        native_full_duplex=True,
        native_unit_ms=80,
        input_audio_format={"type": "audio/pcm", "rate": 16000},
        output_audio_format={"type": "audio/pcm", "rate": 48000},
        output_modalities=modalities,
        tail_policy="pad",
        microturn_ms=None,
        client_commit=False,
        proactive_output=False,
        pressure_policy="reject",
        strict_order=True,
        supports_server_interrupt=False,
        supports_resume=False,
        supports_reference_audio=True,
        input_modalities=["audio"],
        first_unit_ms=80,
        turn_control=[None],
        supports_cancel=False,
        supports_truncate=False,
        partial_style="append_only",
    )


def reference_pcm(reference):
    """Unwrap a bounded WAV. Upstream checks the signal level and saves the reference."""
    if not isinstance(reference, dict) or reference.get("media_type") != "audio/wav":
        raise ValueError("expected audio/wav")
    data = base64.b64decode(reference["data"], validate=True)
    try:
        with wave.open(io.BytesIO(data)) as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
                raise ValueError("expected mono 16 kHz PCM16")
            n = wav.getnframes()
            if not 24000 <= n <= 192000:
                raise ValueError("expected a 1.5 to 12 second reference")
            pcm = wav.readframes(n)
            if len(pcm) != 2 * n:
                raise ValueError("truncated reference")
    except (EOFError, wave.Error) as exc:
        raise ValueError("invalid WAV") from exc
    return base64.b64encode(pcm).decode()


def voice_fields(config):
    settings = config.get("sglang", {})
    voice = settings.get("voice", config.get("voice"))
    reference = settings.get("reference_audio")
    if reference is not None:
        if voice is not None:
            raise ValueError("select a voice or reference_audio")
        return {"voice_sample": reference_pcm(reference)}
    if voice is not None and (not isinstance(voice, str) or not voice.strip()):
        raise ValueError("invalid voice")
    return {"voice": voice or "serena"}


class InvalidHandshake(Exception):
    """The peer already received an error and a policy close."""


class Realtime:
    """Translate each call independently. Only real input earns microphone receipts."""

    def __init__(self, socket):
        self.session_id = uuid.uuid4().hex
        self.socket = socket
        self.frames = 0
        self.last_ms = 80
        self.modalities = ["audio"]
        self.calls = {}
        self.drain_ms = 0
        self.ticks = 0
        self.progress = asyncio.Event()
        self.finished = False
        self.updating = None
        self.serial = self.done = self.replies = 0
        self.ended = False
        self.drained = asyncio.Event()
        self.response = None

    async def event(self, kind, frame=None, **fields):
        self.serial += 1
        if frame is not None and self.frames:
            # A reply can start during the optional post-input silence.
            frame = min(frame, self.frames - 1)
            duration = self.last_ms if frame == self.frames - 1 else 80
            media = {"t_start_ms": 80 * frame, "duration_ms": duration}
            fields["sglang"] = {"media_time": media}
        await self.socket.send(json.dumps({"type": kind, "event_id": str(self.serial), **fields}))

    async def recv(self):
        try:
            hello = json.loads(await self.socket.recv())
            if hello["type"] != "session.update":
                raise ValueError("expected session.update")
            self.update_id = hello["event_id"]
            config = hello["session"]
            self.modalities = config.get("output_modalities", ["audio"])
            if self.modalities not in (["audio"], ["text"], ["text", "audio"], ["audio", "text"]):
                raise ValueError("expected audio and/or text")
            settings = config.get("trio", {})
            tools = config.get("tools", [])
            mode = settings.get("mode", "delegation" if tools else "qa")
            if mode not in ("qa", "delegation") or (tools and mode != "delegation"):
                raise ValueError("tools require delegation mode")
            self.drain_ms = settings.get("drain_ms", 0)
            if type(self.drain_ms) is not int or not 0 <= self.drain_ms <= 30000:
                raise ValueError("expected drain_ms between 0 and 30000")
            start = dict(
                type="session.start",
                mode=mode,
                instructions=config.get("instructions", ""),
                session_tools=tools,
                **voice_fields(config),
            )
            if "prompt_language" in settings:
                if settings["prompt_language"] not in ("en", "zh"):
                    raise ValueError("expected en or zh")
                start["prompt_language"] = settings["prompt_language"]
            if not isinstance(tools, list) or any(
                not isinstance(tool, dict) or tool.get("type", "function") != "function" for tool in tools
            ):
                raise ValueError("expected a list of function tools")
            self.mode = mode
            return json.dumps(start)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            await self.invalid(str(exc))
            raise InvalidHandshake from exc

    async def invalid(self, message):
        await self.event("error", error={"message": message}, sglang={"fatal": True})
        await self.close(code=1008, reason="invalid realtime request")

    async def close(self, **kw):
        await self.socket.close(**kw)

    async def __aiter__(self):
        try:
            async for message in self.inputs():
                yield message
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            await self.invalid(str(exc))
        except TimeoutError:
            await self.event("error", error={"message": "decision timeout"}, sglang={"fatal": True})
            await self.close(code=1011, reason="decision timeout")

    def item(self, item):
        if item["type"] == "function_call_output":
            call_id = item["call_id"]
            output = item["output"]
            if call_id not in self.calls or not isinstance(output, str) or not output.strip() or len(output) > 3000:
                raise ValueError("invalid or already answered function call")
            return dict(
                type="input.text", role="tool", text="result done\n" + output, tool_call_frame=self.calls.pop(call_id)
            )
        if item["type"] == "message" and item["role"] == "user":
            (part,) = item["content"]
            if part["type"] == "input_text" and isinstance(part["text"], str) and part["text"].strip():
                return dict(type="input.text", role="user", text=part["text"], respond=True)
        raise ValueError("expected user text or function_call_output")

    async def inputs(self):
        tail = b""
        async for raw in self.socket:
            msg = json.loads(raw)
            kind = msg["type"]
            if self.ended and kind != "session.close":
                raise ValueError("input has ended")
            if kind == "conversation.item.create":
                yield json.dumps(self.item(msg["item"]))
            elif kind == "session.update":
                config = msg["session"]
                if (
                    self.updating is not None
                    or set(config) - {"voice", "sglang"}
                    or set(config.get("sglang", {})) - {"voice", "reference_audio"}
                    or not (config.get("sglang") or "voice" in config)
                ):
                    raise ValueError("expected one voice update at a time")
                self.updating = msg["event_id"]
                yield json.dumps(dict(type="session.update", **voice_fields(config)))
            elif kind == "input_audio_buffer.append":
                pcm = base64.b64decode(msg["audio"], validate=True)
                if (
                    tail
                    or type(msg["sglang"]["seq"]) is not int
                    or msg["sglang"]["seq"] != self.frames
                    or not 0 < len(pcm) <= 2560
                    or len(pcm) % 2
                ):
                    raise ValueError("expected consecutive 80 ms PCM16 packets")
                self.frames += 1
                self.last_ms = len(pcm) / 32
                await self.event(
                    "sglang.input_audio.accepted",
                    client_event_id=msg["event_id"],
                    seq=self.frames - 1,
                    accepted_end_ms=80 * (self.frames - 1) + self.last_ms,
                )
                if len(pcm) == 2560:
                    yield pcm
                else:
                    tail = pcm
            elif kind == "sglang.input_audio.end":
                self.ended = True
                end = 80 * (self.frames - 1) + self.last_ms
                await self.event(
                    "sglang.input_audio.ended", client_event_id=msg["event_id"], accepted_end_ms=end, tail_policy="pad"
                )
                if tail:
                    yield tail.ljust(2560, b"\0")
                if self.done < self.frames:
                    await asyncio.wait_for(self.drained.wait(), 5)
                # The Thinker needs another 80 ms tick for each token. Feed
                # silence only on request, one decision at a time. Neither
                # these ticks nor their padding earn microphone receipts.
                initial_replies = self.replies
                active = self.response is not None
                for _ in range(self.drain_ms // 80 if self.frames else 0):
                    if self.response is None and (active or self.replies > initial_replies):
                        break
                    self.progress.clear()
                    self.ticks += 1
                    yield bytes(2560)
                    await asyncio.wait_for(self.progress.wait(), 5)
                self.finished = True
                await self.finish(cut=True)
                await self.event(
                    "sglang.input_audio.drained",
                    client_event_id=msg["event_id"],
                    accepted_end_ms=end,
                    consumed_ms=end,
                    discarded_ms=0,
                    padding_ms=80 * self.frames - end,
                )
            elif kind == "session.close":
                self.finished = True
                await self.finish(cut=True)
                await self.event("session.closed", client_event_id=msg["event_id"], reason="client_closed")
                return
            else:
                raise ValueError(f"unsupported event: {kind}")

    async def begin(self, frame):
        self.tool_index = 0
        self.spoken = False
        self.transcript = ""
        self.replies += 1
        self.response = f"{self.session_id}-r{self.replies}"
        self.opened = frame
        self.content = dict(response_id=self.response, item_id=self.response + "-item", content_index=0, output_index=0)
        self.channel = "output_text" if "text" in self.modalities else "output_audio_transcript"
        await self.event("response.created", frame, response={"id": self.response, "status": "in_progress"})

    async def finish(self, cut, text="", reason="stop"):
        if self.response is None:
            return
        response, self.response = self.response, None
        text = text or self.transcript
        field = "text" if "text" in self.modalities else "transcript"
        await self.event(f"response.{self.channel}.done", **self.content, **{field: text})
        if self.spoken:
            await self.event("response.output_audio.done", **self.content)
        status = "incomplete" if cut else "completed"
        await self.event(
            "response.done",
            response=dict(
                id=response, status=status, status_details={"reason": "max_output_tokens" if cut else reason}
            ),
        )

    async def send(self, message):
        if self.finished:
            return
        if isinstance(message, bytes):
            if self.response is not None and "audio" in self.modalities:
                self.spoken = True
                await self.event(
                    "response.output_audio.delta", self.opened, **self.content, delta=base64.b64encode(message).decode()
                )
            return
        ev = json.loads(message)
        kind = ev["type"]
        if kind == "session.ready":
            # Pace admissions to one shared two-frame encoder clock so live clients that
            # start capturing on pickup can share encoder and Thinker runs.
            # This costs at most 160 ms of extra ringing, once per call.
            await asyncio.sleep((-asyncio.get_running_loop().time()) % 0.160)
            await self.event(
                "session.updated",
                client_event_id=self.update_id,
                session={
                    "id": self.session_id,
                    "voice": ev["voice"],
                    "sglang": {"granted": capabilities(self.modalities)},
                    "trio": {"mode": self.mode, "drain_ms": self.drain_ms},
                },
            )
        elif kind == "trio.unit.done":
            if ev["unit"] >= self.frames:
                if not self.ended or ev["unit"] != self.frames + self.ticks - 1 or self.progress.is_set():
                    raise RuntimeError("unexpected post-input decision")
                self.progress.set()
                return
            if ev["unit"] != self.done:
                raise RuntimeError("out-of-order decision")
            await self.event("sglang.unit.done", self.done, unit_id=f"unit_{self.done}")
            self.done += 1
            if self.ended and self.done == self.frames:
                self.drained.set()
        elif kind == "session.updated":
            update, self.updating = self.updating, None
            await self.event(kind, client_event_id=update, session={"id": self.session_id, "voice": ev["voice"]})
        elif kind == "reply.started":
            await self.begin(ev["frame"])
        elif kind == "reply.text" and self.response:
            self.transcript += ev["delta"]
            await self.event(f"response.{self.channel}.delta", ev["frame"], **self.content, delta=ev["delta"])
        elif kind == "yield" and self.response:
            await self.event("sglang.output.stop", response_id=self.response)
            await self.finish(cut=True)
        elif kind == "reply.done" and self.response:
            await self.finish(cut=ev.get("reason") != "eos", text=ev.get("text", ""))
        elif kind == "tool_call":
            standalone = self.response is None
            if standalone:
                await self.begin(ev["frame"])
            call_id = uuid.uuid4().hex
            self.calls[call_id] = ev["frame"]
            self.tool_index += 1
            await self.event(
                "response.function_call_arguments.done",
                ev["frame"],
                response_id=self.response,
                item_id=call_id + "-item",
                call_id=call_id,
                output_index=self.tool_index,
                name=ev["name"],
                arguments=json.dumps(ev["arguments"], ensure_ascii=False),
            )
            if standalone:
                await self.finish(cut=False, reason="tool_call")
        elif kind in ("user.text", "session.continued", "input.read", "input.deferred", "tool_call.rejected"):
            await self.event("trio." + kind, event=ev)
        elif kind == "error":
            fatal = ev.get("code") != "session_update_invalid"
            fields = {}
            if not fatal:
                fields["client_event_id"], self.updating = self.updating, None
            await self.event("error", error={"message": ev["message"]}, sglang={"fatal": fatal}, **fields)
