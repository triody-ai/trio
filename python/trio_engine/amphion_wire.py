"""AmphionLive QA events to native 80 ms duplex benchmark events."""

import asyncio
import base64
import json
import uuid


class Realtime:
    """QA subset of the benchmark's native protocol over the Amphion handler."""

    def __init__(self, socket):
        self.session_id = uuid.uuid4().hex
        self.socket = socket
        self.frames = []
        self.serial = self.done = self.replies = 0
        self.ended = False
        self.drained = asyncio.Event()
        self.response = None

    async def event(self, kind, frame=None, **fields):
        self.serial += 1
        if frame is not None:
            media = {"t_start_ms": 80 * frame, "duration_ms": self.frames[frame]}
            fields["sglang"] = {"media_time": media}
        await self.socket.send(json.dumps({"type": kind, "event_id": str(self.serial), **fields}))

    async def recv(self):
        hello = json.loads(await self.socket.recv())
        if hello["type"] != "session.update":
            raise ValueError("expected session.update")
        self.update_id = hello["event_id"]
        config = hello["session"]
        self.voice = config.get("sglang", {}).get("voice", "serena")
        if config.get("instructions"):
            raise ValueError("this QA adapter supports only the default prompt")
        return json.dumps({"type": "session.start", "mode": "qa", "voice": self.voice})

    async def close(self, **kw):
        await self.socket.close(**kw)

    async def __aiter__(self):
        tail = b""
        async for raw in self.socket:
            msg = json.loads(raw)
            kind = msg["type"]
            if kind == "input_audio_buffer.append":
                pcm = base64.b64decode(msg["audio"], validate=True)
                if (
                    self.ended
                    or tail
                    or msg["sglang"]["seq"] != len(self.frames)
                    or not 0 < len(pcm) <= 2560
                    or len(pcm) % 2
                ):
                    raise ValueError("expected consecutive 80 ms PCM16 packets")
                self.frames.append(len(pcm) / 32)
                await self.event(
                    "sglang.input_audio.accepted",
                    client_event_id=msg["event_id"],
                    seq=len(self.frames) - 1,
                    accepted_end_ms=80 * (len(self.frames) - 1) + self.frames[-1],
                )
                if len(pcm) == 2560:
                    yield pcm
                else:
                    tail = pcm
            elif kind == "sglang.input_audio.end" and not self.ended:
                self.ended = True
                end = sum(self.frames)
                await self.event(
                    "sglang.input_audio.ended", client_event_id=msg["event_id"], accepted_end_ms=end, tail_policy="pad"
                )
                if tail:
                    yield tail.ljust(2560, b"\0")
                if self.done < len(self.frames):
                    await asyncio.wait_for(self.drained.wait(), 5)
                await self.finish(cut=True)
                await self.event(
                    "sglang.input_audio.drained",
                    client_event_id=msg["event_id"],
                    accepted_end_ms=end,
                    consumed_ms=end,
                    discarded_ms=0,
                    padding_ms=80 * len(self.frames) - end,
                )
            elif kind == "session.close":
                await self.event("session.closed", client_event_id=msg["event_id"], reason="client_closed")
                return
            else:
                raise ValueError(f"unsupported event: {kind}")

    async def finish(self, cut):
        if self.response is None:
            return
        if self.spoken:
            await self.event("response.output_audio.done", response_id=self.response)
        status, reason = ("incomplete", "max_output_tokens") if cut else ("completed", "stop")
        await self.event(
            "response.done", response={"id": self.response, "status": status, "status_details": {"reason": reason}}
        )
        self.response = None

    async def send(self, message):
        if isinstance(message, bytes):
            if self.response is None:
                if self.ended:
                    return
                raise RuntimeError("audio without a reply")
            self.spoken = True
            await self.event(
                "response.output_audio.delta",
                self.opened,
                response_id=self.response,
                item_id=self.response + "-audio",
                content_index=0,
                output_index=0,
                delta=base64.b64encode(message).decode(),
            )
            return
        ev = json.loads(message)
        kind = ev["type"]
        if kind == "session.ready":
            granted = dict(
                interaction="native",
                native_full_duplex=True,
                native_unit_ms=80,
                input_audio_format={"type": "audio/pcm", "rate": 16000},
                output_audio_format={"type": "audio/pcm", "rate": 48000},
                output_modalities=["audio"],
                tail_policy="pad",
                microturn_ms=None,
                client_commit=False,
                proactive_output=False,
                pressure_policy="reject",
                strict_order=True,
                supports_server_interrupt=False,
                supports_resume=False,
            )
            # Pace admissions to one shared two-frame encoder clock so live clients that
            # start capturing on pickup can share encoder and Thinker runs.
            # This costs at most 160 ms of extra ringing, once per call.
            await asyncio.sleep((-asyncio.get_running_loop().time()) % 0.160)
            await self.event(
                "session.updated",
                client_event_id=self.update_id,
                session={"id": self.session_id, "voice": ev["voice"], "sglang": {"granted": granted}},
            )
        elif kind == "trio.unit.done":
            if ev["unit"] != self.done:
                raise RuntimeError("out-of-order decision")
            await self.event("sglang.unit.done", self.done, unit_id=f"unit_{self.done}")
            self.done += 1
            if self.ended and self.done == len(self.frames):
                self.drained.set()
        elif kind == "reply.started":
            self.spoken = False
            self.replies += 1
            self.response = f"r{self.replies}"
            self.opened = ev["frame"]
            await self.event("response.created", self.opened, response={"id": self.response, "status": "in_progress"})
        elif kind == "reply.done" and self.response:
            await self.finish(cut=ev.get("reason") != "eos")
        elif kind == "error":
            await self.event("error", error={"message": ev["message"]}, sglang={"fatal": True})
