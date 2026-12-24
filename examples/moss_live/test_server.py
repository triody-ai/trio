"""Exercise the local protocol without a checkpoint."""

import io
import struct
from unittest.mock import patch

import server
from aiohttp import WSServerHandshakeError
from aiohttp.test_utils import AioHTTPTestCase
from PIL import Image


class RecordingStream:
    silence = 0
    pending = None
    comment = False

    def __init__(self):
        self.model = self.tokenizer = self
        self.events = []

    def start(self, system, question):
        self.system = system
        self.events.append(question)
        return 0

    def step(self, frame=None, timestamp=None, prompt=None):
        self.events.append(prompt or timestamp)
        if self.pending == 2:
            self.pending = 3
            return 3
        if self.comment and frame is not None:
            return 4
        return 1 if prompt == "follow up" else 0

    def convert_tokens_to_ids(self, token):
        assert token == "<|response|>"
        return 2

    def decode(self, ids, **kwargs):
        visible = [i for i in ids if i != 2]
        return str(visible) if visible else ""

    def close(self):
        self.events.append("closed")


class LiveTest(AioHTTPTestCase):
    async def get_application(self):
        self.stream = RecordingStream()
        mock = patch.object(server, "load", return_value=self.stream)
        mock.start()
        self.addCleanup(mock.stop)
        return server.application("checkpoint", None)

    async def connect(self):
        return await self.client.ws_connect("/live", origin="http://127.0.0.1:8765")

    async def test_lights_assets(self):
        for path in ("lights.html", "lights.js", "results.js", "lights.css", "brand.js", "style.css", "grid.wav"):
            async with self.client.get("/" + path) as response:
                self.assertEqual(response.status, 200, path)
                self.assertTrue(await response.read())
        async with self.client.get("/starts.json") as response:
            starts = await response.json()
        engines = {"trio", "so", "hf"}
        self.assertEqual(starts["frameMs"].keys(), engines)
        self.assertTrue(all(ms > 0 for ms in starts["frameMs"].values()))
        self.assertEqual([item["fps"] for item in starts["p95"]], [1, 5, 10, 11, 12, 16, 20, 24, 26, 28, 30])
        for item in starts["p95"]:
            self.assertGreater(min(item["trio"], item["so"]), 0)
        for policy in ("all", "latest"):
            for fps in ("10", "26"):
                group = starts[policy][fps]
                self.assertIsNone(group["control"]["blackout"])
                self.assertEqual(len(group["trials"]), 5)
                for trial in group["trials"]:
                    self.assertGreater(trial["blackout"], 4)
                    for engine in engines:
                        run = trial[engine]
                        self.assertLessEqual(run["processed"], run["offered"])
                        if run["status"] == "go":
                            self.assertAlmostEqual(run["ms"], run["frame"] + run["queue"] + run["infer"], delta=0.003)
        self.assertEqual(self.stream.events, [])

    async def test_lights_turn_identifies_the_source_frame(self):
        self.stream.comment = True
        image = io.BytesIO()
        Image.new("RGB", (320, 192)).save(image, "JPEG")
        async with await self.connect() as ws:
            await ws.send_json(dict(type="start", lights=True, text="Watch"))
            self.assertEqual((await ws.receive_json())["type"], "start")
            self.assertEqual(
                self.stream.system, "You watch a live video. Stay silent unless the requested event happens."
            )
            await ws.send_bytes(struct.pack(">Id", 27, 1.032) + image.getvalue())
            self.assertEqual((await ws.receive_json())["id"], 27)
            reply = await ws.receive_json(timeout=2)
            self.assertEqual((reply["type"], reply["frame"]), ("reply", 27))
            self.assertEqual(self.stream.events[:2], ["Watch", 1.032])

    async def test_session(self):
        async with await self.connect() as ws:
            await ws.send_json(dict(type="start", text="edited"))
            self.assertEqual((await ws.receive_json())["type"], "start")
            async with await self.connect() as other:
                self.assertEqual((await other.receive_json())["type"], "error")
            image = io.BytesIO()
            Image.new("RGB", (320, 192)).save(image, "JPEG")
            await ws.send_bytes(struct.pack(">Id", 3, 0.5) + image.getvalue())
            self.assertEqual((await ws.receive_json())["id"], 3)
            await ws.send_json(dict(type="ask", text="follow up"))
            self.assertEqual((await ws.receive_json())["type"], "ask")
            self.assertEqual((await ws.receive_json())["text"], "[1]")
            await ws.send_json(dict(type="end"))
            self.assertEqual((await ws.receive_json())["type"], "end")
            await ws.send_json(dict(type="ask", text="after"))
            self.assertEqual((await ws.receive_json())["type"], "ask")
            self.assertEqual(self.stream.events, ["edited", 0.5, "follow up", None, "[Video ended]", "after"])

    async def test_wait_for_end_still_accepts_questions(self):
        async with await self.connect() as ws:
            await ws.send_json(dict(type="start", text="opening", wait=True))
            self.assertEqual((await ws.receive_json())["type"], "start")
            self.assertEqual(self.stream.pending, self.stream.silence)
            await ws.send_json(dict(type="ask", text="follow up"))
            self.assertEqual((await ws.receive_json())["type"], "ask")
            self.assertEqual((await ws.receive_json())["text"], "[1]")
            await ws.send_json(dict(type="end"))
            self.assertEqual((await ws.receive_json())["type"], "end")
            self.assertEqual(self.stream.events.count("opening"), 1)
            self.assertIn("[Video ended] Please answer the opening question now.", self.stream.events)
            self.assertEqual((await ws.receive_json(timeout=2))["text"], "[3]")

    async def test_frame_clock(self):
        image = io.BytesIO()
        Image.new("RGB", (320, 192)).save(image, "JPEG")
        async with await self.connect() as ws:
            await ws.send_json(dict(type="start", text="opening", timeMode="index"))
            await ws.receive_json()
            for seq in (4, 9):
                await ws.send_bytes(struct.pack(">Id", seq, seq / 30) + image.getvalue())
                self.assertEqual((await ws.receive_json())["id"], seq)
                await ws.send_json(dict(type="ask", text="question"))
                self.assertEqual((await ws.receive_json())["type"], "ask")
            self.assertEqual(self.stream.events, ["opening", 1, "question", 2, "question"])

    async def test_commentary_uses_video_time_and_accepts_follow_ups(self):
        self.stream.comment = True
        image = io.BytesIO()
        Image.new("RGB", (320, 192)).save(image, "JPEG")
        async with await self.connect() as ws:
            await ws.send_json(dict(type="start", text="opening", timeMode="index", commentary=True))
            await ws.receive_json()
            for seq, t in enumerate([0.0, 0.1, 0.2, 0.3, 2.5]):
                await ws.send_bytes(struct.pack(">Id", seq, t) + image.getvalue())
                self.assertEqual((await ws.receive_json())["id"], seq)
                if t in (0.0, 2.5):
                    self.assertEqual((await ws.receive_json(timeout=2))["text"], "[4]")
                if t == 0.1:
                    await ws.send_json(dict(type="ask", text="follow up"))
                    self.assertEqual((await ws.receive_json())["type"], "ask")
                    self.assertEqual((await ws.receive_json(timeout=2))["text"], "[1]")

    async def test_invalid_clock(self):
        async with await self.connect() as ws:
            await ws.send_json(dict(type="start", text="opening", timeMode="unknown"))
            self.assertEqual((await ws.receive_json())["type"], "error")

    async def test_origin(self):
        with self.assertRaises(WSServerHandshakeError):
            await self.client.ws_connect("/live", origin="https://example.com")

    async def test_malformed_frame(self):
        async with await self.connect() as ws:
            await ws.send_json(dict(type="start", text="opening"))
            await ws.receive_json()
            await ws.send_bytes(b"short")
            self.assertEqual((await ws.receive_json())["type"], "error")
