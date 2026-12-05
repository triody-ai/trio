"""The vendor's own loop as a line of calls: Realtime-Venus's model servers behind cesium's realtime wire.

    python scripts/realtime_venus_vendor_line.py --port 9000 --vendor 8001 --vendor 8002 ...

The vendor's model server (Realtime-Venus `demos/model/server.py`, what its demo runs) holds one call: one model,
one cache, a second open refused (`max_sessions=1`).  The most one card carries of it is as many of those
servers as fit on it, a call each; this puts them behind one door and speaks to a caller as cesium's
`/v1/realtime` does for MiniCPM-o (`python -m cesium.bench.caller --wire cesium-minicpm-o`), so the same caller,
arrivals and reader measure both.  A call is given the first server that holds none and refused when every
one holds one, as a door does.

Each call's microphone goes to its server in order (`POST /audio`, one 20 ms packet a message, its own
`event_seq`) and the camera's pictures beside it (`POST /video_frame`); a server steps a second of it only
while it is asked for its output, so the next step is always asked for.  Every step it answers is a second of
the call answered (`cesium.unit.done`, in order) and its voice (`response.output_audio.delta`, 24 kHz).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import time
import uuid

import httpx
import websockets

PROTOCOL = "realtime-venus-harness/2"
SECOND = 16_000


class Server:
    def __init__(self, port: int) -> None:
        self.http = httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=None)
        self.busy = False


def ms() -> int:
    return int(time.time() * 1000)


def mime(image: bytes) -> str:
    return "image/png" if image.startswith(b"\x89PNG") else "image/jpeg"


async def call(ws, servers: list[Server]) -> None:
    await ws.send(json.dumps({"type": "session.created", "session": {}}))
    server = None
    try:
        async for raw in ws:
            ev = json.loads(raw)
            if ev.get("type") == "session.update":
                server = next((s for s in servers if not s.busy), None)
                if server is None:
                    await ws.send(json.dumps({"type": "error", "error": {"code": "sessions"}}))
                    return
                server.busy = True
                break
        else:
            return
        sid = uuid.uuid4().hex
        r = await server.http.post(
            "/sessions", json={"session_id": sid, "model": "realtime-venus", "protocol_version": PROTOCOL}
        )
        if r.status_code != 200:
            await ws.send(json.dumps({"type": "error", "error": {"code": "open", "message": r.text[:300]}}))
            return
        incarnation = int(r.json()["incarnation"])
        await ws.send(json.dumps({"type": "session.updated", "session": {"id": sid, "voice": "vendor"}}))
        inputs: asyncio.Queue = asyncio.Queue()

        async def send() -> None:  # in order: the server takes each event's sequence number as the next one
            seq, heard = 0, 0
            while (item := await inputs.get()) is not None:
                kind, data = item
                seq += 1
                body = {"session_id": sid, "incarnation": incarnation, "event_seq": seq, "data": data}
                if kind == "audio":
                    n = len(base64.b64decode(data)) // 2
                    start = heard * 1000 // SECOND
                    heard += n
                    body |= {"start_ms": start, "end_ms": heard * 1000 // SECOND, "format": "pcm_s16le",
                             "sample_rate_hz": SECOND, "channels": 1, "sample_width_bytes": 2}  # fmt: skip
                    await server.http.post(f"/sessions/{sid}/audio", json=body)
                else:
                    body |= {"captured_at_ms": ms(), "mime_type": mime(base64.b64decode(data))}
                    await server.http.post(f"/sessions/{sid}/video_frame", json=body)

        async def answer() -> None:
            unit = 0
            while True:
                r = await server.http.post(
                    f"/sessions/{sid}/output", params={"incarnation": incarnation, "timeout_s": 30}
                )
                if r.status_code == 408:
                    continue
                if r.status_code != 200:
                    return
                step = r.json()
                await ws.send(json.dumps({"type": "cesium.unit.done", "unit": unit}))
                unit += 1
                if step.get("audio"):
                    await ws.send(json.dumps({"type": "response.output_audio.delta", "delta": step["audio"]["data"]}))

        sending, answering = asyncio.ensure_future(send()), asyncio.ensure_future(answer())
        try:
            async for raw in ws:
                ev = json.loads(raw)
                kind = ev.get("type")
                if kind == "input_audio_buffer.append":
                    inputs.put_nowait(("audio", ev["audio"]))
                elif kind == "input_image_buffer.append":
                    inputs.put_nowait(("image", ev["image"]))
                elif kind == "input_audio_buffer.commit":
                    await ws.send(json.dumps({"type": "response.done"}))
        finally:
            inputs.put_nowait(None)
            sending.cancel()
            answering.cancel()
            await server.http.delete(f"/sessions/{sid}", params={"incarnation": incarnation, "reason": "client_close"})
    except websockets.ConnectionClosed:
        pass
    finally:
        if server is not None:
            server.busy = False


async def serve(port: int, vendors: list[int]) -> None:
    servers = [Server(p) for p in vendors]

    def ready(connection, request):  # GET /ready once every server is up, as cesium's server says it
        return connection.respond(200, "ready\n") if request.path == "/ready" else None

    async with websockets.serve(lambda ws: call(ws, servers), "127.0.0.1", port, max_size=None, compression=None,
                                ping_interval=None, process_request=ready):  # fmt: skip
        await asyncio.Event().wait()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--vendor", type=int, action="append", required=True, help="a model server's port (repeated)")
    a = p.parse_args()
    asyncio.run(serve(a.port, a.vendor))


if __name__ == "__main__":
    main()
