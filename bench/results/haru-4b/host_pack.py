"""Measure CPU microphone packing under socket contention. This never runs the model or scores calls."""

import argparse
import asyncio
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path

import numpy as np
import torch
import uvloop
import websockets

from trio_engine.engine import _unstopped
from trio_engine.haru import Server
from trio_engine.haru_batch import pack_microphones

SCHEDULE = Path(__file__).parent / "runs" / "trio-haru-split-432.json"


def stack(requests):
    return torch.from_numpy(np.stack([r.audio for r in requests]))


class HostProbe:
    slots = 640
    limit = 1010
    buckets = [1, 4, 8, 16, *range(24, 129, 8)]

    def __init__(self):
        self.samples = []
        self.microphone = torch.empty(128, 3200)
        self.silence = np.zeros((128, 3200), dtype=np.int16)

    def run(self, requests):
        n = len(requests)
        # Pair both packers on the same inputs. Alternate who sees the busy socket thread first.
        old_first = len(self.samples) % 2 == 0
        first, second = (stack, pack_microphones) if old_first else (pack_microphones, stack)
        t0 = time.perf_counter()
        x = first(requests)
        t1 = time.perf_counter()
        y = second(requests)
        t2 = time.perf_counter()
        if not torch.equal(x, y):
            raise ValueError("microphone data changed")
        self.microphone[:n].copy_(y)
        # Artificial delay only to allow incoming packets to queue during each batch.
        time.sleep(0.008 + 0.0002 * next(b for b in self.buckets if b >= n))
        times = (1000 * (t1 - t0), 1000 * (t2 - t1))
        self.samples.append((n, *(times if old_first else times[::-1])))
        return [(self.silence[i], r.step) for i, r in enumerate(requests)]


async def measure(clip):
    probe = HostProbe()
    with ThreadPoolExecutor(max_workers=1) as pool, tempfile.TemporaryDirectory() as tmp:
        server = Server(probe, pool, "", 0.0003)
        async with websockets.serve(
            server.handle, "127.0.0.1", 0, compression=None, max_size=1 << 16, max_queue=8, ping_interval=None
        ) as ws:
            port = ws.sockets[0].getsockname()[1]
            with _unstopped():
                drive = asyncio.create_task(server.drive())
                try:
                    client = await asyncio.create_subprocess_exec(
                        sys.executable,
                        "-m",
                        "trio_engine.bench.caller",
                        "--wire",
                        "trio-haru",
                        "--url",
                        f"ws://127.0.0.1:{port}/v1/realtime",
                        "--table",
                        str(SCHEDULE),
                        "--clip",
                        str(clip),
                        "--out",
                        tmp,
                        "--per-worker",
                        "96",
                        "--drain",
                        "2",
                        "--lead",
                        "2",
                    )
                    if await client.wait():
                        raise RuntimeError("host probe caller failed")
                finally:
                    drive.cancel()
                    with suppress(asyncio.CancelledError):
                        await drive
    data = np.array(probe.samples)
    print("Checked", len(data), "batches and", int(data[:, 0].sum()), "frames")
    for label, group in (("all", data), ("stack first", data[::2]), ("packed first", data[1::2])):
        full = group[group[:, 0] == 128, 1:]
        if len(full):
            print(label, len(full), "full batches, ms (stack, packed)")
            for q, pair in zip((50, 95, 99), np.percentile(full, [50, 95, 99], axis=0), strict=True):
                print(f"p{q} {pair[0]:.3f} {pair[1]:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", required=True, type=Path)
    uvloop.run(measure(parser.parse_args().clip))
