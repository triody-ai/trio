"""Workers: a process per device, running the steppers placed there.

The scheduler decides and the workers execute.  A worker binds the steppers it is sent, their weights in
its device's memory, which the scheduler accounts; then it runs every batch it is sent, in the order
sent, and the leader of a batch's devices reports what came out.  It never decides what runs next, and
it asks the scheduler for nothing during a step: what a step needs comes in its steps.  While it binds a
stepper it may ask for memory, which is all `CORE` allows.

Launches reach every worker in one order, the engine's: the devices of a group enter their collectives
in the same order, and none waits forever on another.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import pickle
import queue
import socket
import sys
import threading
import time
import traceback
from types import SimpleNamespace

import torch

log = logging.getLogger("cesium")

#: What a stepper may ask the scheduler while it binds: memory for its weights, and pages it keeps or borrows.
CORE = ("reserve", "release", "alloc", "free")


class Core:
    """The scheduler as a binding stepper sees it from a worker: `CORE`, over the worker's pipe."""

    def __init__(self, conn, pool: int, base: int):
        self.conn = conn
        self.pool_id = pool
        self.first = base
        #: Open while a stepper binds.  A step that asks the scheduler for anything is a bug, not a wait.
        self.open = False

    def base(self, pool: int) -> int:
        assert pool == self.pool_id, "a worker's arena is its own device's pool"
        return self.first

    def __getattr__(self, name: str):
        if name not in CORE:
            raise AttributeError(f"a worker asks the scheduler for {', '.join(CORE)} only, not {name}")

        def call(*args):
            if not self.open:
                raise RuntimeError(
                    f"{name} during a step: a step never asks the scheduler, its rows bring what it needs"
                )
            self.conn.send(("core", name, args))
            ok, value = self.conn.recv()
            if not ok:
                raise ValueError(value)
            return value

        return call


#: Kernels by what they are: the first category whose words a kernel's name has.
KINDS = (
    ("collectives", ("nccl",)),
    ("attention", ("flash", "fmha", "attn", "attention", "sparse")),
    ("gemm", ("gemm", "nvjet", "cutlass", "xmma", "cublas")),
)


def profiled(stepper, steps, device: torch.device) -> list:
    """A step, kernel by kernel: its time on the device by kind of kernel, and the kernels that took most of it."""
    from torch.profiler import ProfilerActivity, profile

    t0 = time.perf_counter()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        outputs = stepper.step(steps)
        torch.cuda.synchronize(device)
    wall = time.perf_counter() - t0
    kernels = [
        (e.key, getattr(e, "device_time_total", 0) or e.cuda_time_total, e.count)
        for e in prof.key_averages()
        if e.device_type == torch.autograd.DeviceType.CUDA
    ]
    kinds: dict[str, float] = {}
    for name, us, _ in kernels:
        kind = next((k for k, words in KINDS if any(w in name.lower() for w in words)), "other")
        kinds[kind] = kinds.get(kind, 0.0) + us / 1e6
    lines = [
        f"{device}: {stepper.manifest.name} step in {wall:.3f} s; on the device "
        + ", ".join(f"{k} {v:.3f} s" for k, v in sorted(kinds.items(), key=lambda kv: -kv[1]))
    ]
    lines += [
        f"  {us / 1e3:9.1f} ms {n:6d}x  {name[:110]}" for name, us, n in sorted(kernels, key=lambda k: -k[1])[:20]
    ]
    print("\n".join(lines), file=sys.stderr, flush=True)
    return outputs


def serve(rank: int, device: str, memory: int | float, chunk_bytes: int, port: int, world: int, conn) -> None:
    """A worker's life: join the world of workers, measure its memory, bind what it is sent, run what it is sent."""
    import torch.distributed as dist

    from .arena import Arena, arena_bytes
    from .group import Group
    from .stepper import Binding

    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    dist.init_process_group(
        "nccl" if dev.type == "cuda" else "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world
    )
    nbytes = arena_bytes(dev, memory)
    conn.send(("ready", nbytes - nbytes % chunk_bytes))
    _, pool, base = conn.recv()
    core = Core(conn, pool, base)
    arena = Arena(core, dev, nbytes, chunk_bytes, pool)
    steppers, handles, batched = {}, {}, {}
    #: CESIUM_PROFILE="h3:3": the fourth batch of the stepper named h3, kernel by kernel, on each of its devices.
    watch = os.environ.get("CESIUM_PROFILE", "")
    while True:
        msg = conn.recv()
        kind = msg[0]
        if kind == "stop":
            break
        if kind == "classes":  # every page class, wherever it lives: a stepper may read one of another node
            for cls, (p, page_bytes, name) in msg[1].items():
                arena.classes[cls] = (arena if p == pool else None, page_bytes)
                if p == pool:
                    arena.named[name] = cls
        elif kind == "group":  # torch.distributed asks every worker to make every group, in one order
            handles[msg[1]] = dist.new_group(list(msg[1]))
        elif kind == "bind":
            _, sid, stepper, spec, ranks = msg
            t0 = time.perf_counter()
            group = Group(ranks.index(rank), len(ranks), ranks, handles.get(ranks))
            core.open = True
            try:
                stepper.bind(Binding(dev, arena, *spec, group=group))
                steppers[sid] = stepper
                conn.send(("bound", sid, time.perf_counter() - t0, None))
            except Exception as e:  # noqa: BLE001  (the engine says which device, and why)
                conn.send(("bound", sid, 0.0, f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))
            finally:
                core.open = False
        elif kind == "batch":
            _, sid, lid, steps, ended, report = msg
            stepper = steppers[sid]
            batched[sid] = batched.get(sid, -1) + 1
            try:
                for session in ended:
                    stepper.end(session)
                started, t0 = time.monotonic_ns(), time.perf_counter()
                if watch == f"{stepper.manifest.name}:{batched[sid]}" and dev.type == "cuda":
                    outputs = profiled(stepper, steps, dev)
                else:
                    outputs = stepper.step(steps)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                if report:
                    conn.send(("done", lid, outputs, time.perf_counter() - t0, started))
            except Exception as e:  # noqa: BLE001
                conn.send(("failed", lid, f"{type(e).__name__}: {e}", traceback.format_exc()))
    if dev.type == "cuda":
        print(f"{dev}: peak allocated {torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GiB", file=sys.stderr)
    dist.destroy_process_group()


def _step(r) -> SimpleNamespace:
    """A batch's step as plain data a pipe carries: the same fields, read the same way."""
    return SimpleNamespace(**{k: getattr(r, k) for k in dir(r) if not k.startswith("_")})


class Workers:
    """The engine's side of the workers: a pipe each, a thread each that hears what comes back, in one order."""

    def __init__(self, devices: list[torch.device], memory: list, chunk_bytes: int):
        """Start a worker per device and hear how much memory each has: `memory` as Engine takes it."""
        ctx = multiprocessing.get_context("spawn")  # nothing of this process's CUDA reaches a worker
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.devices = devices
        self.conns, self.procs = [], []
        for i, d in enumerate(devices):
            ours, theirs = ctx.Pipe()
            p = ctx.Process(
                target=serve,
                name=f"cesium-{d}",
                daemon=True,
                args=(i, str(d), memory[min(i, len(memory) - 1)], chunk_bytes, port, len(devices), theirs),
            )
            p.start()
            theirs.close()  # the worker's end lives in the worker: its death ends our recv
            self.conns.append(ours)
            self.procs.append(p)
        self.sizes = [self._first(i, "ready")[1] for i in range(len(devices))]
        self.engine = None
        self.classes: dict[int, tuple[int, int, str]] = {}  # page class -> (pool, page bytes, name)
        self.batches: dict[int, tuple] = {}  # batch id -> (batch, its devices), until its leader reports
        self.groups: set[tuple[int, ...]] = set()  # the groups every worker has made
        self.bound: list[queue.SimpleQueue] = [queue.SimpleQueue() for _ in devices]
        self.closing = False

    def _first(self, i: int, kind: str) -> tuple:
        try:
            msg = self.conns[i].recv()
        except EOFError:
            raise RuntimeError(
                f"the worker on {self.devices[i]} died starting (exit code {self.procs[i].exitcode})"
            ) from None
        assert msg[0] == kind, msg
        return msg

    def attach(self, engine, pools: list[int]) -> None:
        """Give each worker its pool of the engine's allocator, and start hearing them."""
        self.engine = engine
        for i, pool in enumerate(pools):
            self.conns[i].send(("pool", pool, engine.core.base(pool)))
            threading.Thread(target=self._hear, args=(i,), name=f"cesium-hear-{self.devices[i]}", daemon=True).start()

    def send(self, devices, msg) -> None:
        """With the engine's lock held: the same message to each of `devices`, pickled once.  By value: a tensor
        pickled for multiprocessing is a file descriptor that only one worker could take."""
        blob = pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL)
        for i in devices:
            self.conns[i].send_bytes(blob)

    def bind(self, sid: int, stepper, devices: tuple[int, ...], spec: tuple) -> float:
        """Bind `stepper` on the workers of `devices`; the slowest one's seconds.  Every page class goes first, so
        what the stepper reads, its own or another node's, is known where it runs."""
        with self.engine.lock:
            everyone = range(len(self.devices))
            self.send(everyone, ("classes", dict(self.classes)))
            if len(devices) > 1 and devices not in self.groups:
                self.groups.add(devices)
                self.send(everyone, ("group", devices))
            self.send(devices, ("bind", sid, stepper, spec, devices))
        took = 0.0
        for i in devices:
            _, _, seconds, error = self.bound[i].get()
            if error:
                raise RuntimeError(f"{stepper.manifest.name} did not bind on {self.devices[i]}: {error}")
            took = max(took, seconds)
        return took

    def _hear(self, i: int) -> None:
        """What worker `i` says, as it says it.  Should this thread fail, the engine cannot go on, and says so:
        nothing else would hear the worker again, and every step would wait for it for ever."""
        try:
            self._listen(i)
        except Exception as e:
            log.exception("hearing the worker on %s failed", self.devices[i])
            self.engine._break(f"hearing the worker on {self.devices[i]} failed: {type(e).__name__}: {e}")

    def _listen(self, i: int) -> None:
        conn, engine = self.conns[i], self.engine
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                if not self.closing:
                    why = f"the worker on {self.devices[i]} died (exit code {self.procs[i].exitcode})"
                    self.bound[i].put(("bound", None, 0.0, why))  # a bind waiting for it hears it too
                    engine._break(why)
                return
            kind = msg[0]
            if kind == "core":
                _, name, args = msg
                with engine.lock:
                    try:
                        reply = (True, getattr(engine.core, name)(*args))
                    except Exception as e:  # noqa: BLE001  (out of memory: the binding stepper hears it)
                        reply = (False, str(e))
                    conn.send(reply)
            elif kind == "bound":
                self.bound[i].put(msg)
            elif kind == "done":
                _, lid, outputs, elapsed, started = msg
                engine._report(self.batches.pop(lid)[0], outputs, elapsed, started=started)
            elif kind == "failed":
                _, lid, reason, trace = msg
                log.error("a batch failed on %s:\n%s", self.devices[i], trace)
                batch, devices = self.batches.pop(lid, (None, ()))
                why = f"{reason} (on {self.devices[i]})"
                if len(devices) > 1 or batch is None:
                    # The rest of its group may be waiting in a collective for this device: nothing can go on.
                    engine._break(
                        f"{engine.steppers[batch.stepper].manifest.name if batch else 'a step'} failed: {why}"
                    )
                else:
                    engine._report(batch, RuntimeError(why), 0.0)

    def stop(self) -> None:
        self.closing = True
        if self.engine is not None and self.engine.broken:  # its workers may be waiting in a collective forever
            for p in self.procs:
                p.terminate()
        for i, p in enumerate(self.procs):
            if p.is_alive():
                try:
                    self.conns[i].send(("stop",))
                except OSError:
                    pass
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()


class ProcessWorker:
    """A stepper's devices as a worker: a batch put here goes to the worker of each, and the first one reports."""

    def __init__(self, workers: Workers, devices: tuple[int, ...]):
        self.workers = workers
        self.devices = devices

    def put(self, batch) -> None:
        """With the engine's lock held.  The sessions over since the stepper's last batch go with it: the worker
        drops them before the step, so `end` never runs under a step that still has the session."""
        engine = self.workers.engine
        ended, engine.ended[batch.stepper] = sorted(engine.ended[batch.stepper]), {}
        self.workers.batches[batch.id] = (batch, self.devices)
        steps = [_step(r) for r in batch.steps]
        self.workers.send(self.devices[:1], ("batch", batch.stepper, batch.id, steps, ended, True))
        self.workers.send(self.devices[1:], ("batch", batch.stepper, batch.id, steps, ended, False))
