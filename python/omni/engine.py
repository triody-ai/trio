"""The engine: one device, one arena, one scheduler, many steppers.

Python here does three things per tick: ask the scheduler what to run,
run it, report what came out.  Everything else is the scheduler's.
"""

from __future__ import annotations

import contextlib
import logging
import queue
import threading
import time
from collections.abc import Callable

import torch

from ._core import PyScheduler
from .arena import Arena
from .plan import Plan
from .stepper import Binding, Stepper

Event = tuple
log = logging.getLogger("omni")


def _arena_bytes(device: torch.device, memory: int | float) -> int:
    if isinstance(memory, int):
        return memory
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        return int(total * memory) - (total - free)
    return int((8 << 30) * memory)


def chunk_for(steppers: list[Stepper], minimum: int = 2 << 20) -> int:
    """The smallest power-of-two chunk that holds every stepper's largest page."""
    largest = minimum
    for s in steppers:
        for spec in (s.manifest.kv, s.manifest.state_pages):
            if spec is not None:
                largest = max(largest, spec[0])
    return 1 << (largest - 1).bit_length()


class Apart:
    """A stepper whose launches run on a thread and a CUDA stream of their own."""

    def __init__(self, engine: Engine, stepper: Stepper):
        self.engine = engine
        self.stream = torch.cuda.Stream(engine.device) if engine.device.type == "cuda" else None
        self.launches: queue.SimpleQueue = queue.SimpleQueue()
        threading.Thread(target=self._loop, name=f"omni-{stepper.manifest.name}", daemon=True).start()

    def _loop(self) -> None:
        with torch.cuda.stream(self.stream) if self.stream is not None else contextlib.nullcontext():
            while True:
                self.engine._run(self.launches.get(), self.stream)


class Engine:
    def __init__(self, device: str = "cuda", memory: int | float = 0.9, chunk_bytes: int = 2 << 20,
                 overlap: bool | None = None):
        """`overlap`: run the steppers that ask for it (`Manifest.apart`) beside the others; on CUDA by default."""
        self.device = torch.device(device)
        self.overlap = self.device.type == "cuda" if overlap is None else overlap
        self.apart: dict[int, Apart] = {}
        self.flying = 0  # launches out on an Apart
        self.landed = False  # one came back since the last tick: there may be work it made runnable
        nbytes = _arena_bytes(self.device, memory)
        self.core = PyScheduler(nbytes, chunk_bytes)
        self.arena = Arena(self.core, self.device, nbytes, chunk_bytes)
        self.steppers: list[Stepper] = []
        self.lock = threading.Lock()
        self.wake = threading.Condition(self.lock)
        self.callbacks: dict[int, Callable[[Event], None]] = {}
        #: Called once per tick with every event of the tick, before per-request callbacks.
        self.on_events: Callable[[list[Event]], None] | None = None
        self.next_id = 1

    def add(self, stepper: Stepper) -> int:
        m = stepper.manifest
        kv = kv_class = kv_bytes = None
        if m.kv is not None:
            kv_bytes, tpp = m.kv
            kv_class = self.arena.page_class(f"{m.name}.kv", kv_bytes)
            kv = (kv_class, tpp)
        state = state_class = state_bytes = None
        if m.state_pages is not None:
            state_bytes, n = m.state_pages
            state_class = self.arena.page_class(f"{m.name}.state", state_bytes)
            state = (state_class, n)
        emit_class = self.arena.page_class(f"{m.name}.emit", m.emit) if m.emit else None
        sid = self.core.register(
            m.name,
            m.max_tokens,
            m.max_rows,
            kv=kv,
            state_bytes_per_token=m.state_bytes_per_token,
            state_pages=state,
            reservation=m.reservation,
            emit=emit_class,
            emit_extra=m.emit_extra,
        )
        assert sid == len(self.steppers)
        self.steppers.append(stepper)
        stepper.bind(Binding(self.device, self.arena, kv_class, kv_bytes, state_class, state_bytes, emit_class, m.emit or None))
        if m.apart and self.overlap:
            if m.kv or m.state_pages or m.emit:
                raise ValueError(f"{m.name} holds arena pages in its rows and cannot run apart")
            self.apart[sid] = Apart(self, stepper)
        return sid

    # ----- requests -----

    def submit(self, plan: Plan, prompts: dict, sampling: dict | None = None, clocks: dict | None = None,
               on_event: Callable[[Event], None] | None = None, conds: dict | None = None,
               inputs: dict | None = None) -> int:
        """`inputs`: for each source node, its elements [(payload, positions), ...]."""
        with self.wake:
            rid = self.next_id
            self.next_id += 1
            self.core.submit(rid, plan.to_dict(), prompts, sampling or {}, clocks or {}, conds or {}, time.monotonic_ns(),
                             inputs or {})
            if on_event is not None:
                self.callbacks[rid] = on_event
            self.wake.notify()
        return rid

    def feed(self, rid: int, node: int, tokens: list[int], close: bool) -> None:
        with self.wake:
            self.core.feed(rid, node, tokens, close)
            self.wake.notify()

    def abort(self, rid: int) -> None:
        with self.lock:
            self.core.abort(rid)
            self.callbacks.pop(rid, None)
        self._end(rid)

    def _end(self, rid: int) -> None:
        for s in self.steppers:
            s.end(rid)

    def truncate(self, rid: int, node: int, pos: int) -> None:
        with self.wake:
            self.core.truncate(rid, node, pos)
            self.wake.notify()

    def __len__(self) -> int:
        with self.lock:
            return len(self.core)

    # ----- the loop -----

    def step(self) -> bool:
        """One tick.  Returns whether anything ran, is still running apart, or came back and may have left work."""
        with self.lock:
            self.landed = False
            launches = self.core.tick(time.monotonic_ns())
            for launch in launches:
                if launch.stepper in self.apart:
                    self.flying += 1
                    self.apart[launch.stepper].launches.put(launch)
        for launch in launches:
            if launch.stepper not in self.apart:
                self._run(launch)
        if launches:
            return True
        with self.wake:
            if self.flying and not self.landed:
                # Nothing runs until one comes back (or a request comes in): both notify.
                self.wake.wait(timeout=0.05)
            return self.flying > 0 or self.landed

    def _run(self, launch, stream: torch.cuda.Stream | None = None) -> None:
        """Run one launch and report it; on an Apart's thread, on its stream."""
        stepper = self.steppers[launch.stepper]
        t0 = time.perf_counter()
        try:
            outputs = stepper.step(launch.rows)
            self._sync(stream)
        except Exception as e:  # noqa: BLE001  (a model bug must not take the engine down)
            log.exception("%s failed on %d rows", stepper.manifest.name, len(launch.rows))
            outputs = e
        elapsed = time.perf_counter() - t0
        log.debug("%s: %d rows in %.1f ms", stepper.manifest.name, len(launch.rows), elapsed * 1e3)
        with self.wake:
            if isinstance(outputs, Exception):
                self.core.fail_launch(launch.id, f"{type(outputs).__name__}: {outputs}")
            else:
                self.core.complete(launch.id, outputs, elapsed)
            # Under the lock, so two threads' events reach a request in the order the core made them.
            self._dispatch(self.core.events())
            if launch.stepper in self.apart:
                self.flying -= 1
                self.landed = True
                self.wake.notify()

    def run(self, stop: threading.Event) -> None:
        try:
            while not stop.is_set():
                if self.step():
                    continue
                with self.wake:
                    self.wake.wait(timeout=0.05 if len(self.core) == 0 else 0.001)
        except BaseException:
            log.exception("engine loop died")
            raise

    def _sync(self, stream=None) -> None:
        """Wait for what this thread's stream has queued; the other streams run on."""
        if self.device.type == "cuda":
            (stream or torch.cuda.current_stream(self.device)).synchronize()
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def _dispatch(self, events: list[Event]) -> None:
        """With the lock held: callbacks hand events on and must not call back into the engine."""
        if self.on_events is not None and events:
            self.on_events(events)
        for e in events:
            rid = e[1]
            cb = self.callbacks.get(rid)
            if cb is not None:
                cb(e)
            if e[0] != "output":
                self.callbacks.pop(rid, None)
                self._end(rid)
