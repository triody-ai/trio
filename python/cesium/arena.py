"""Device memory behind the core allocator.

An arena is one flat buffer on one device: a pool of the core allocator.
The Rust side decides which chunks and pages belong to whom; this side turns
those decisions into tensor views.  Weights are carved from pinned runs of
chunks, per-session state is addressed by page id as (chunk, slot).  The
arenas of an engine share one allocator and know each other's classes, so
a stepper can read pages another device's stepper wrote.
"""

from __future__ import annotations

import math

import torch

ALIGN = 256


class Arena:
    def __init__(
        self,
        core,
        device: torch.device,
        nbytes: int,
        chunk_bytes: int,
        pool: int = 0,
        classes: dict | None = None,
        named: dict | None = None,
    ):
        """Pool `pool` of `core`; a new pool comes from `beside`."""
        self.core = core
        self.device = device
        self.chunk_bytes = chunk_bytes
        self.pool = pool
        self.base = core.base(pool)
        try:
            self.buf = torch.empty(nbytes - nbytes % chunk_bytes, dtype=torch.uint8, device=device)
        except RuntimeError as e:  # CUDA's out of memory among them: another process holds the device, or it is small
            raise MemoryError(
                f"{device} would not give an arena of {nbytes / (1 << 30):.1f} GiB ({str(e).splitlines()[0]}). "
                "See what else holds the device, or give the arena less: --gpu-memory-utilization"
            ) from None
        #: Every arena's classes: id -> (arena, page bytes); and by name.
        self.classes: dict[int, tuple[Arena, int]] = {} if classes is None else classes
        self.named: dict[str, int] = {} if named is None else named

    def beside(self, device: torch.device, nbytes: int) -> Arena:
        """An arena on another device, under the same allocator."""
        return Arena(self.core, device, nbytes, self.chunk_bytes, self.core.pool(nbytes), self.classes, self.named)

    @property
    def nbytes(self) -> int:
        return self.buf.numel()

    @property
    def chunks(self) -> int:
        return self.nbytes // self.chunk_bytes

    def page_class(self, name: str, page_bytes: int) -> int:
        cls = self.core.page_class(name, page_bytes, self.pool)
        self.classes[cls] = (self, page_bytes)
        self.named[name] = cls
        return cls

    def page_bytes(self, cls: int) -> int:
        return self.classes[cls][1]

    def of(self, cls: int) -> Arena:
        """The arena a class lives in."""
        return self.classes[cls][0]

    def pages(self, cls: int, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        """Every page of a class as one view: [chunks, pages_per_chunk, *shape], on the class' device.

        Page `p` of the class is `view[p // pages_per_chunk, p % pages_per_chunk]`.
        """
        arena, page_bytes = self.classes[cls]
        if arena is None:
            raise ValueError(
                f"page class {cls} lives on a device another process holds: a page is read in the process of its device"
            )
        item = torch.tensor([], dtype=dtype).element_size()
        assert math.prod(shape) * item == page_bytes, (shape, dtype, page_bytes)
        assert self.chunk_bytes % item == 0 and page_bytes % item == 0
        ppc = self.chunk_bytes // page_bytes
        size = (arena.chunks, ppc, *shape)
        inner = []
        stride = 1
        for d in reversed(shape):
            inner.append(stride)
            stride *= d
        strides = (self.chunk_bytes // item, page_bytes // item, *reversed(inner))
        return torch.as_strided(arena.buf.view(dtype), size, strides)

    def reserve(self, nbytes: int) -> Run:
        """Pin a contiguous run large enough for `nbytes`."""
        chunks = math.ceil(nbytes / self.chunk_bytes)
        try:
            start = self.core.reserve(chunks, self.pool)
        except ValueError:
            gib = 1 << 30
            raise MemoryError(
                f"{nbytes / gib:.1f} GiB of weights do not fit what is left of {self.device}'s arena "
                f"({self.nbytes / gib:.1f} GiB in all). Give the arena more of the device "
                "(--gpu-memory-utilization), or the model a second device (--device cuda:0,cuda:1)"
            ) from None
        return Run(self, start, chunks)


class Run:
    """A pinned allocation, carved sequentially into tensors."""

    def __init__(self, arena: Arena, start: int, chunks: int):
        self.arena = arena
        self.start = start
        self.begin = (start - arena.base) * arena.chunk_bytes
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


def arena_bytes(device: torch.device, memory: int | float) -> int:
    """What a device gives its arena: `memory` bytes, or that fraction of the device, less what is taken already."""
    if isinstance(memory, int):
        return memory
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        return int(total * memory) - (total - free)
    return int((8 << 30) * memory)
