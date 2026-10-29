"""Device memory behind the core allocator.

The arena is one flat buffer.  The Rust side decides which chunks and pages
belong to whom; this side turns those decisions into tensor views.  Weights
are carved from pinned runs of chunks, per-request state is addressed by
page id as (chunk, slot).
"""

from __future__ import annotations

import math

import torch

ALIGN = 256


class Arena:
    def __init__(self, core, device: torch.device, nbytes: int, chunk_bytes: int):
        self.core = core
        self.device = device
        self.chunk_bytes = chunk_bytes
        self.buf = torch.empty(nbytes - nbytes % chunk_bytes, dtype=torch.uint8, device=device)
        self.classes: dict[int, int] = {}
        self.named: dict[str, int] = {}

    @property
    def nbytes(self) -> int:
        return self.buf.numel()

    @property
    def chunks(self) -> int:
        return self.nbytes // self.chunk_bytes

    def page_class(self, name: str, page_bytes: int) -> int:
        cls = self.core.page_class(name, page_bytes)
        self.classes[cls] = page_bytes
        self.named[name] = cls
        return cls

    def page_bytes(self, cls: int) -> int:
        return self.classes[cls]

    def pages(self, page_bytes: int, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        """Every page of a class as one view: [chunks, pages_per_chunk, *shape].

        Page `p` of the class is `view[p // pages_per_chunk, p % pages_per_chunk]`.
        """
        item = torch.tensor([], dtype=dtype).element_size()
        assert math.prod(shape) * item == page_bytes, (shape, dtype, page_bytes)
        assert self.chunk_bytes % item == 0 and page_bytes % item == 0
        ppc = self.chunk_bytes // page_bytes
        size = (self.chunks, ppc, *shape)
        inner = []
        stride = 1
        for d in reversed(shape):
            inner.append(stride)
            stride *= d
        strides = (self.chunk_bytes // item, page_bytes // item, *reversed(inner))
        return torch.as_strided(self.buf.view(dtype), size, strides)

    def reserve(self, nbytes: int) -> Run:
        """Pin a contiguous run large enough for `nbytes`."""
        chunks = math.ceil(nbytes / self.chunk_bytes)
        start = self.core.reserve(chunks)
        return Run(self, start, chunks)


class Run:
    """A pinned allocation, carved sequentially into tensors."""

    def __init__(self, arena: Arena, start: int, chunks: int):
        self.arena = arena
        self.start = start
        self.begin = start * arena.chunk_bytes
        self.end = self.begin + chunks * arena.chunk_bytes
        self.cursor = self.begin

    def tensor(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        item = torch.tensor([], dtype=dtype).element_size()
        n = math.prod(shape) * item
        off = -(-self.cursor // ALIGN) * ALIGN
        if off + n > self.end:
            raise MemoryError(f"run of {self.end - self.begin} bytes exhausted")
        self.cursor = off + n
        return self.arena.buf[off : off + n].view(dtype).view(shape)

    def release(self) -> None:
        self.arena.core.release(self.start)


def weight_bytes(shapes: list[tuple[tuple[int, ...], torch.dtype]]) -> int:
    """Bytes a run needs to hold these tensors with alignment."""
    total = 0
    for shape, dtype in shapes:
        item = torch.tensor([], dtype=dtype).element_size()
        total = -(-total // ALIGN) * ALIGN + math.prod(shape) * item
    return total
