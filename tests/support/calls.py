"""A tiny PersonaPlex server for calls: the model is real and tiny, the codec does no math."""

import gc
import time
from contextlib import contextmanager

import pytest
import torch
from starlette.testclient import TestClient

pytest.importorskip("moshi")
from cesium.api import create_app
from cesium.models import moshi as pp
from cesium.server import Server
from cesium.stepper import Binding, Manifest, Stepper

MB = 1 << 20
FRAME = bytes(2 * pp.FRAME)  # 80 ms of silence, PCM16


class Heard(Stepper):
    """In place of Mimi's encoder: a frame of microphone is a page of eight codes, whatever was said."""

    def __init__(self, model: str, slots: int = 64):
        self.manifest = Manifest(
            name="mimi_enc", stride=1, max_num_batched_tokens=1 << 20, max_batch_size=slots, emit=pp.CODEBOOKS * 4
        )

    def bind(self, b: Binding) -> None:
        self.cls = b.emit_class
        self.pages = b.arena.pages(b.emit_class, (pp.CODEBOOKS,), torch.int32)
        self.ppc = self.pages.shape[1]

    def step(self, steps):
        outs = []
        for r in steps:
            if r.fresh:
                page = r.emit[0]
                self.pages[page // self.ppc, page % self.ppc] = 1
                outs.append([(("pages", self.cls, [page]), 1)])
            else:
                outs.append([])
        return outs


class Said(Stepper):
    """In place of Mimi's decoder: a frame of codes is a frame of silence."""

    def __init__(self, model: str, slots: int = 64):
        self.manifest = Manifest(name="mimi_dec", stride=1, max_num_batched_tokens=1 << 20, max_batch_size=slots)

    def bind(self, b: Binding) -> None:
        pass

    def step(self, steps):
        return [[(("bytes", FRAME), 1)] if r.fresh else [] for r in steps]


@contextmanager
def server_of(path: str, **limits):
    """A server of the checkpoint at `path` that holds two calls, and a client of it, while the codec that does no
    math stands in for Mimi's (`calls`).  `limits`: how long a call of its may be silent or may last, as
    `cesium serve` is told them."""
    server = Server(
        path, device="cpu", memory=64 * MB, dtype=torch.float32, pipeline="personaplex", sessions=2, **limits
    )
    server.served.duplex.piece = lambda token: f" t{token}"  # a word for every token: the checkpoint has no tokenizer
    collecting = gc.isenabled()
    server.start()
    try:
        with TestClient(create_app(server)) as client:
            yield client, server
    finally:
        server.close()
        # A server that starts turns the collector off for the whole process, and keeps from it all there is:
        # after the first of them to start, it is on again and has it all.
        if collecting:
            gc.unfreeze()
            gc.enable()


def emptied(server: Server, within: float = 60.0) -> bool:
    """Whether the server lets go of every call once they have hung up.  It is waited for as long as it takes:
    `within` is there so that a server that never does fails, and says nothing of how soon one does."""
    until = time.monotonic() + within
    while time.monotonic() < until and (server.held or len(server.engine)):
        time.sleep(0.01)
    return not server.held and len(server.engine) == 0 and not server.mics
