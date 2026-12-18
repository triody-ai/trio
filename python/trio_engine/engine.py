"""The engine: one scheduler, an arena per device, many steppers.

Python here does three things per tick: ask the scheduler what to run,
run it, report what came out.  Everything else is the scheduler's.

Steppers run on workers: a thread of this process, or, with `processes`, a
worker process per device (trio_engine.worker).  The scheduler and the rest of
the engine are the same either way.
"""

from __future__ import annotations

import contextlib
import gc
import logging
import queue
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch

from ._core import PyScheduler, Refused
from .arena import Arena, arena_bytes
from .events import GOES_ON
from .journal import Journal
from .pipeline import Pipeline
from .recipe import Knobs, Recipe, turned
from .stepper import Binding, Stepper, replayed_by
from .worker import ProcessWorker, Workers

#: An event, as a session's listener is handed one: an `Output`, a `Paused`, a `Finished` or a `Failed` of events.py.
Event = tuple
log = logging.getLogger("trio")


@dataclass(frozen=True)
class Clock:
    """A stream's clock: position p is due at `start + p / rate`, on `time.monotonic()`'s clock.  `lead`: how long
    before its time a position should be ready.

    A clock with no start (None) has not started: its stream keeps the world's pace.  The scheduler starts it
    when the client first gives a position of the session (`Engine.append`): what is made of a position is due
    a period after the position was given, and every clock of the session that had no start starts together,
    the stream's the client gives and those of what a node makes a position of for each (a frame of a call's
    voice for every frame of its microphone).  A session that falls a beat behind takes its clocks with it."""

    start: float | None
    rate: float
    lead: float = 0.0

    def ns(self) -> tuple[int | None, float, int]:
        return None if self.start is None else int(self.start * 1e9), float(self.rate), int(self.lead * 1e9)


def chunk_for(steppers: list[Stepper], minimum: int = 2 << 20) -> int:
    """The smallest chunk of whole pages of the steppers' largest that is at least `minimum`.  A chunk is cut into
    whole pages of one class and what is left of it is nobody's: rounded up to a power of two, the chunk of an
    8B decoder (a page of 2.25 MiB) was 4 MiB, and nearly half the arena lay empty behind its KV."""
    sizes = [
        size
        for s in steppers
        for size in (s.manifest.kv_page_bytes, s.manifest.state_pages and s.manifest.state_pages[0])
        if size
    ]
    largest = max(sizes, default=minimum)
    return largest * -(-minimum // largest)


def _on(device: torch.device):
    """Make `device` current: kernels that are not torch's (Triton, graphs) batch on the current device."""
    return torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()


def _lost(devices: list[torch.device]) -> str | None:
    """Why one of `devices` can run nothing more, or None.  A kernel that faults (an illegal address, a failed
    assertion) leaves its CUDA context failing every call after, whichever stepper makes it: every step of
    every session would fail from then on, and the door would let calls in to fail with them."""
    for d in devices:
        if d.type != "cuda":
            continue
        try:
            with torch.cuda.device(d):
                torch.cuda.synchronize(d)
                torch.ones(1, device=d).add_(1).item()
        except torch.OutOfMemoryError:
            continue  # memory short now is short for a step, not for good
        except RuntimeError as e:  # torch.AcceleratorError among them
            return f"{d} can run nothing more: {type(e).__name__}: {str(e).splitlines()[0]}"
    return None


@contextlib.contextmanager
def _unstopped():
    """While an engine runs, the interpreter does not stop its threads for what can wait, and is as it was after.

    The collector stops every thread: a collection of the second generation took 25 to 50 ms, once in thirty
    seconds, under whatever step was running, and a hundred calls were late together for a frame time or two.
    So what is loaded stays (a full collection over the weights' and the graphs' objects is the length of a
    frame), and nothing is collected while a session is open: what a session makes dies when its count falls,
    and the cycles left over are swept when nobody is on the line (`Engine.run`).

    And the engine's thread shares the interpreter with whoever feeds it (a server's event loop): a long switch
    interval would hand each of them the lock in 5 ms slices."""
    interval, collecting = sys.getswitchinterval(), gc.isenabled()
    sys.setswitchinterval(0.0005)
    gc.collect()
    gc.freeze()
    gc.disable()
    try:
        yield
    finally:
        sys.setswitchinterval(interval)
        if collecting:
            gc.unfreeze()
            gc.enable()


class Worker:
    """A thread with a CUDA stream on every device: the batches of the steppers it serves run there, one at a
    time, the one due first first (`Batch.due_ns`).

    The steppers of a device share its worker, so a page freed under a step in flight is not reused before
    the step is done; a stepper whose steps hold what pages they read may have a worker of its own
    (`Manifest.own_worker`).
    """

    def __init__(self, engine: Engine, name: str):
        self.engine = engine
        self.name = name
        self.cuda_streams = [torch.cuda.Stream(d) for d in engine.devices if d.type == "cuda"]
        self.batches: queue.PriorityQueue = queue.PriorityQueue()
        threading.Thread(target=self._loop, name=f"trio-{name}", daemon=True).start()

    def put(self, batch) -> None:
        self.batches.put((batch.due_ns, batch.id, batch))

    def _loop(self) -> None:
        with contextlib.ExitStack() as current:
            current.enter_context(replayed_by(self.name))
            for s in self.cuda_streams:
                current.enter_context(torch.cuda.stream(s))
                # The thread's first touch of the device sets its context up: tens of milliseconds, paid here
                # and not on the first batch of the run.
                torch.zeros(1, device=s.device)
                torch.cuda.synchronize(s.device)
            try:
                while True:
                    self.engine._run(self.batches.get()[2], self.cuda_streams)
            except BaseException as e:
                # A stepper that fails is reported with its batch (`_run`).  What comes out here is the engine's
                # own, and the batch this thread held never lands: nothing waiting on it would ever go on.
                log.exception("a worker died")
                self.engine._break(f"a worker died: {type(e).__name__}: {e}")
                raise


class Engine:
    def __init__(
        self,
        recipe: Recipe,
        device: str | list[str] = "cuda",
        memory: int | float | list = (0.9, 0.6),
        chunk_bytes: int = 2 << 20,
        overlap: bool | None = None,
        processes: bool = False,
    ):
        """`recipe`: how the model is served on this card, each stepper by its knobs (`trio_engine.recipe`); what
        holds the door to its number of calls, too.  `device`: one device, or several ("cuda:0,cuda:1").  `memory`: each device's arena, as a fraction of
        it or bytes; a list gives the devices theirs in order, its last for the rest.  By default the first
        device (the thinker's, most of its memory weights and KV) gives 0.9 and the others 0.6: what runs
        there (talkers, vocoders) needs room outside the arena for its activations and graphs.
        `overlap`: run each device's steppers on a thread of their own, and the steppers that ask for it
        (`Manifest.own_worker`) beside them; on CUDA by default.  Without it everything runs on the caller's thread.
        `processes`: run each device's steppers in a worker process of its own instead; this one then never
        touches a device.  A page is read only in the process of the device it is on."""
        self.recipe = recipe
        self.devices = [torch.device(d) for d in (device.split(",") if isinstance(device, str) else device)]
        self.device = self.devices[0]
        self.overlap = processes or (self.device.type == "cuda" if overlap is None else overlap)
        self.workers: dict[int, Worker | ProcessWorker] = {}  # stepper -> its worker, when overlapping
        self.device_workers: dict[torch.device, Worker] = {}
        self.flying = 0  # batches out on a worker
        #: Why the engine cannot go on (its loop or a worker died), once it cannot.  It opens nothing then, and
        #: no session it has will end: whoever runs the process watches this, and lets the process go.
        self.broken: str | None = None
        #: The door has shut (`shut`): the engine is leaving.
        self.closing = False
        memory = list(memory) if isinstance(memory, (list, tuple)) else [memory]
        self.processes = Workers(self.devices, memory, chunk_bytes) if processes else None
        if self.processes is not None:
            # Each worker measured its own device; the bytes are theirs, the accounts are the scheduler's.
            sizes = self.processes.sizes
            self.core = Journal(PyScheduler(sizes[0], chunk_bytes), sizes[0], chunk_bytes)
            self.pools = [0] + [self.core.pool(n) for n in sizes[1:]]
            self.arena, self.arenas = None, []
            self.processes.attach(self, self.pools)
        else:
            sizes = [arena_bytes(d, memory[min(i, len(memory) - 1)]) for i, d in enumerate(self.devices)]
            self.core = Journal(PyScheduler(sizes[0], chunk_bytes), sizes[0], chunk_bytes)
            self.arena = Arena(self.core, self.device, sizes[0], chunk_bytes)
            self.arenas = [self.arena] + [self.arena.beside(d, n) for d, n in zip(self.devices[1:], sizes[1:])]
        self.landed: dict = {}  # a stream -> the event a thread sleeps on until the stream is done (`_sync`)
        self.where: list[torch.device] = []  # stepper -> its device (a group's leader)
        self.groups: list[tuple[int, ...]] = []  # stepper -> its devices, by index
        self.numbered: dict[object, int] = {}  # what runs steppers (`Journal.workers`) -> its number
        #: Per stepper: sessions over since its last step, each with the last batch launched when it ended.  It
        #: drops them on its own thread, before its next step, so `end` never runs under a step that still has
        #: the session.
        self.ended: list[dict[int, int]] = []
        #: Per stepper: sessions it has dropped that a batch launched before they ended may still carry (one
        #: aborted while its batch waited for a worker).  Such a step is not the stepper's: it would take the
        #: session's slots again after `end`, and nothing would give them back.
        self.gone: list[dict[int, int]] = []
        self.launched = 0  # the last batch launched
        self.steppers: list[Stepper] = []
        self.lock = threading.Lock()
        self.wake = threading.Condition(self.lock)
        self.callbacks: dict[int, Callable[[Event], None]] = {}
        #: Called once per tick with every event of the tick, before per-session callbacks.
        self.on_events: Callable[[list[Event]], None] | None = None
        #: Called with every batch as it lands: (stepper's name, its steps' sessions, seconds it took), on the
        #: thread that ran it.  What times steppers or counts a session's steps listens here.
        self.on_batch: list[Callable[[str, list[int], float], None]] = []
        self.next_id = 1
        self.swept = True  # no session has ended since the collector last ran (`run`)

    def add(self, stepper: Stepper, device: int | tuple[int, ...] = 0, emit_device: int | None = None) -> int:
        """Register a stepper on `self.devices[device]`: its weights and pages come from that device's arena.
        `device` may be a group, (0, 1, 2, 3): the stepper runs on all of them, each a share of every step
        (`Manifest.parallel` says how), and its pages live on the first, the leader.  `emit_device`: where the
        pages it emits live, when its consumer is elsewhere (written once there, rather than gathered across
        devices at every step of the consumer)."""
        m = stepper.manifest
        group = device if isinstance(device, tuple) else (device,)
        device = group[0]
        if len(group) > 1:
            if not m.parallel:
                raise ValueError(f"{m.name} does not say how to split over devices (Manifest.parallel)")
            if self.processes is None:
                raise ValueError(f"{m.name} on a group of devices runs in worker processes: Engine(processes=True)")
        kv_class = kv_bytes = None
        if m.kv_page_bytes is not None:
            kv_bytes = m.kv_page_bytes
            kv_class = self._page_class(f"{m.name}.kv", kv_bytes, device)
        state_class = state_bytes = None
        if m.state_pages is not None:
            state_bytes, _ = m.state_pages
            state_class = self._page_class(f"{m.name}.state", state_bytes, device)
        emit_class = (
            self._page_class(f"{m.name}.emit", m.emit, device if emit_device is None else emit_device)
            if m.emit
            else None
        )
        # What runs the stepper: a worker of its own, its devices', or (no overlap) the one thread.  The
        # scheduler is told, by number: the steppers of a worker take turns, and a replay runs them so.
        worker = len(self.steppers) if m.own_worker and self.overlap else group if self.overlap else 0
        # The manifest goes to the scheduler as it is, read there by its fields' names; what it says in bytes
        # goes as the classes just made of them.
        sid = self.core.register(
            m,
            self.recipe.knobs(m.name),
            kv_class=kv_class,
            state_class=state_class,
            emit_class=emit_class,
            worker=self.numbered.setdefault(worker, len(self.numbered)),
        )
        assert sid == len(self.steppers)
        self.steppers.append(stepper)
        self.where.append(self.devices[device])
        self.groups.append(group)
        self.ended.append({})
        self.gone.append({})
        spec = (kv_class, kv_bytes, state_class, state_bytes, emit_class, m.emit or None)
        self.core.workers[sid] = worker
        if self.processes is not None:
            took = self.processes.bind(sid, stepper, group, spec)
            log.info("%s bound on %s in %.1fs", m.name, self.on(sid), took)
            self.workers[sid] = ProcessWorker(self.processes, group)
            return sid
        arena = self.arenas[device]
        # The worker's name: the graphs the stepper captures are that worker's (stepper.replayed_by).
        name = m.name if self.overlap and m.own_worker else str(arena.device)
        with _on(arena.device), replayed_by(name):
            stepper.bind(Binding(arena.device, arena, *spec))
            # What its programs take, before anyone calls: the door's first rounds are foreseen from them,
            # where a cost model that had seen nothing let a cold server's first calls in on what it made of
            # a few small batches (refusing from 18 calls, replayed).
            timed = stepper.timed()
            for (rows, tokens, context), seconds in timed:
                self.core.observe(sid, rows, tokens, context, seconds)
            if timed:
                log.info("%s timed: %s", m.name, ", ".join(f"{r}x{c // r}: {s * 1e3:.1f} ms" for (r, _, c), s in timed))
        if self.overlap:
            if m.own_worker:
                if m.kv_page_bytes or m.emit or (m.state_pages and (m.autoregressive or m.num_inference_steps)):
                    raise ValueError(f"{m.name} holds arena pages in its steps and cannot run on a worker of its own")
                self.workers[sid] = Worker(self, name)
            else:
                if arena.device not in self.device_workers:
                    self.device_workers[arena.device] = Worker(self, name)
                self.workers[sid] = self.device_workers[arena.device]
        return sid

    def _page_class(self, name: str, page_bytes: int, device: int) -> int:
        """A class of pages on `devices[device]`."""
        if self.processes is None:
            return self.arenas[device].page_class(name, page_bytes)
        cls = self.core.page_class(name, page_bytes, self.pools[device])
        self.processes.classes[cls] = (self.pools[device], page_bytes, name)
        return cls

    def shutdown(self) -> None:
        """Stop the worker processes, if the engine has any."""
        if self.processes is not None:
            self.processes.stop()

    def __enter__(self) -> Engine:
        return self

    def __exit__(self, *exc) -> None:
        self.shutdown()

    def _break(self, why: str) -> None:
        """The engine cannot go on: the next step says why, and `open` refuses.  The first reason stands."""
        with self.wake:
            self.broken = self.broken or why
            self.wake.notify_all()

    def on(self, sid: int) -> str:
        """Where a stepper runs, in words: "cuda:0", or a group, "cuda:0,1,2,3"."""
        names = [str(self.devices[i]) for i in self.groups[sid]]
        if len(names) > 1 and all(n.startswith("cuda:") for n in names):
            return "cuda:" + ",".join(n.removeprefix("cuda:") for n in names)
        return ",".join(names)

    def explain(self, pipeline: Pipeline) -> str:
        """`pipeline`, with how each of its steppers advances; on several devices, where too: on one, or split over
        a group."""
        how = {}
        for sid, s in enumerate(self.steppers):
            m = s.manifest
            if len(self.devices) == 1:
                how[m.name] = m.advance
            elif len(self.groups[sid]) > 1:
                how[m.name] = f"{m.advance}, {m.parallel} over {self.on(sid)}"
            else:
                how[m.name] = f"{m.advance} on {self.on(sid)}"
        return pipeline.explain(how)

    def open(
        self,
        pipeline: Pipeline,
        prompts: dict,
        sampling: dict | None = None,
        clocks: dict[str, Clock] | None = None,
        on_event: Callable[[Event], None] | None = None,
        conds: dict | None = None,
        inputs: dict | None = None,
    ) -> int:
        """A session on `pipeline`.  By stepper name: `prompts`, `sampling` and `conds`, handed to every row of the node.
        By stream name: `clocks`, which date a node's first output or a stream the client gives (one with no
        start keeps the world's pace: the scheduler starts it when the client first gives, `Clock`), and `inputs`,
        what the client gives on a stream no node writes: its elements [(payload, positions), ...], whole.  A
        given stream left out stays open: the client `append`s to it as the world comes in, and `close`s it.

        A session that cannot run is a ValueError, which says what is wrong with it.  One that could, and that
        the door does not let in, is `Refused`, whose one argument is why: "closing" (the engine has `shut`),
        "sessions" (as many are open as it holds), "memory" and "late" (a session the world feeds, which would
        take pages or time the open ones are owed), "broken" (the engine cannot go on).  Either way nothing of
        it was started."""
        clocks = {s: c.ns() for s, c in (clocks or {}).items()}
        with self.wake:
            if self.broken:
                raise Refused("broken")
            self.core.open(
                self.next_id,
                pipeline.to_dict(),
                prompts,
                sampling or {},
                clocks,
                conds or {},
                time.monotonic_ns(),
                inputs or {},
            )
            session = self.next_id
            self.next_id += 1
            if on_event is not None:
                self.callbacks[session] = on_event
            self.wake.notify()
        return session

    def shut(self) -> None:
        """Shut the door, for good: every `open` from here on is refused ("closing"), and the sessions open run
        to their end.  An engine that is leaving empties itself this way."""
        with self.lock:
            self.core.shut()
            self.closing = True

    def room(self) -> int | None:
        """Sessions the door would still let in by their number, where that is bounded: 0 once it has shut, or
        the engine is broken.  None: as many as come."""
        with self.lock:
            return 0 if self.broken else self.core.room()

    def start_live(
        self,
        session: int,
        tokens: list[int],
        media: list,
        condition: list[int] | None = None,
        *,
        limit: int,
        prefix: int,
        prefill_only: bool = False,
    ) -> int:
        """First injection on a decoder supporting step.restore. Return reused positions.

        Only mark a public text prefix. The scheduler compares every token,
        rounds down to whole KV pages and keeps logits on the private suffix.
        """
        with self.wake:
            self.core.inject(session, "media", tokens, media, limit, prefill_only, condition)
            reused = self.core.cache_prefix(session, prefix)
            self.wake.notify()
            return reused

    def inject(
        self,
        session: int,
        tokens: list[int],
        media: list,
        condition: list[int] | None = None,
        *,
        limit: int,
        prefill_only: bool = False,
    ) -> int:
        """Extend an open encoder-decoder session at the next sample boundary.

        Start with an empty prompt and an open media stream. Each -1 consumes
        one encoded media position. Optional condition tokens are appended atomically
        to a decoder row. The result is the first output position
        that can use the new input. A step in flight finishes on the old input.
        The context limit reserves the remaining output budget. With
        prefill_only, read without sampling, even after decoding began. An
        empty prefill on a live session pauses at the returned position.
        A later nonempty fragment resumes on the saved KV and recurrent state.
        """
        with self.wake:
            first = self.core.inject(session, "media", tokens, media, limit, prefill_only, condition)
            self.wake.notify()
            return first

    def append(self, session: int, stream: str, elements: list) -> tuple[float, int] | None:
        """More of a stream the client gives (one `open` was given nothing on): its elements,
        [(payload, positions), ...], behind what is there.  The stream's buffer bounds how far the client may
        run ahead of the slowest reader; past it, a ValueError.

        On a stream that keeps the world's pace (a `Clock` with no start) when it is given is what its session
        is dated by.  If this set the session's clocks or moved them, the answer says so: (where they now
        start, the beats that went without the session); otherwise None."""
        return dict(self.append_all([(session, stream, elements)], strict=True)).get(session)

    def append_all(
        self,
        given: list[tuple[int, str, list]],
        at: float | None = None,
        strict: bool = False,
        quiet: float | None = None,
    ) -> list[tuple[int, tuple[float, int]]]:
        """`append`, for everything that came at once: [(session, stream, elements), ...] under one lock and one
        wake, so the scheduler sees the frames of a hundred calls together and not a hundred times one; and
        what came together is dated together, by one reading of the clock (`at`: when it came, if not now).  A
        session that is gone, or one past its stream's buffer, is passed over, unless `strict`.  `quiet`: when
        the world next gives, if the caller knows (a beat's next one): nothing is waited for before then.  The
        sessions this dated, each with what `append` says of it."""
        now, dated = time.monotonic_ns() if at is None else int(at * 1e9), []
        with self.wake:
            if quiet is not None:
                self.core.quiet(int(quiet * 1e9))
            for session, stream, elements in given:
                try:
                    paced = self.core.append(session, stream, elements, now)
                except (ValueError, KeyError) as e:
                    if strict:
                        raise
                    log.debug("append to %s of session %d: %s", stream, session, e)
                    continue
                if paced is not None:
                    dated.append((session, (paced[0] / 1e9, paced[1])))
            self.wake.notify()
        return dated

    def clock(self, session: int, stream: str, clock: Clock) -> None:
        """Date a stream of an open session, as `open` would have: by a clock whose start is known now, or by one
        with none, which the scheduler starts when the client first gives."""
        with self.wake:
            self.core.clock(session, stream, clock.ns())
            self.wake.notify()

    def close(self, session: int, stream: str) -> None:
        """A stream closes for now, by the client at its end.  One the client gives: nothing more comes, and
        its readers finish what is there; they end once every stream the client gives is closed, and until then
        what is appended to this one opens it again.  One the client reads: nothing more is wanted of the
        stretch it is in (what a model is saying, heard enough of), and nothing more of it is made, by any node
        behind it, as far as the node whose stretch it is; that one is told (`step.cut`) and goes on."""
        with self.wake:
            self.core.close(session, stream)
            self.wake.notify()

    def prompted(self, sessions: list[int]) -> list[bool]:
        """Of each session, whether it has read its prompts: what it is given from then on it answers at once."""
        with self.lock:
            return self.core.prompted(sessions)

    def abort(self, session: int, how: str = "aborted") -> None:
        """End a session where it stands.  `how`: the word it is counted over by (`counts`), for whoever ends
        one for a reason of their own."""
        with self.lock:
            self.core.abort(session, how)
            self.callbacks.pop(session, None)
            self._end(session)

    def turn(self, **change) -> dict[str, dict]:
        """Every stepper's knobs, changed by what is given (`trio_engine.recipe.Knobs`, by name), from the next tick
        on; and each stepper's as they now are.  Only to measure: a model is served by its recipe.  What was
        held back was held by the knobs before, so it is asked again."""
        with self.wake:
            if change:
                for sid in range(len(self.steppers)):
                    self.core.set_knobs(sid, turned(Knobs(**self.core.knobs(sid)), **change))
                self.wake.notify()
            return {s.manifest.name: self.core.knobs(sid) for sid, s in enumerate(self.steppers)}

    def recount(self) -> None:
        """Count from here: what came before (a server warming itself) is not what it served."""
        with self.lock:
            self.core.recount()

    def counts(self) -> dict:
        """What the engine holds now and what it has seen since it began, read in one call (core/src/count.rs):
        "sessions" open and the "room" the door has left; sessions "opened", "refused" by the door's reason,
        "closed" by how; by "streams" a client reads, "positions" handed over, those "late", and histograms of
        the "lateness" and of how long a session's "first" took; by "steppers", histograms of its batches'
        "seconds" and "rows"; "preemptions"; and by "devices", each arena's bytes and those nothing holds.
        Every count only grows (but for `recount`, before anything is served), so two readings subtract."""
        with self.lock:
            counts = self.core.counts()
        counts["devices"] = {str(d): pool for d, pool in zip(self.devices, counts.pop("pools"))}
        return counts

    def _end(self, session: int) -> None:
        """With the lock held."""
        self.swept = False
        for ended in self.ended:
            ended[session] = self.launched

    def truncate(self, session: int, stream: str, at: int) -> None:
        """Drop `stream` from position `at` on: its writer, and every node downstream of it, roll back with it."""
        with self.wake:
            self.core.truncate(session, stream, at)
            self.wake.notify()

    def __len__(self) -> int:
        with self.lock:
            return len(self.core)

    def step(self) -> bool:
        """One tick.  Returns whether anything ran or is still running on a worker."""
        with self.wake:
            if self.broken:
                raise RuntimeError(self.broken)
            batches = self._launch()
            if self.workers:
                if not batches and (self.flying or self.core.wake_ns() is not None):
                    # A worker that lands ticks for itself; a session coming in wakes this thread too; a batch
                    # held for its deadline is ticked for when it is due.  Woken, whatever woke it is ticked
                    # for at once (the caller steps again): input that comes while a batch is held is what the
                    # batch was held for, and must not wait out the rest of the hold.
                    self.wake.wait(timeout=self._nap())
                    return True
                if batches or self.flying:
                    return True
        if not batches:
            self._drop_ended()
        for batch in batches:
            self._run(batch)
        return bool(batches)

    def _nap(self) -> float:
        """How long to wait for something to happen: until a held batch is due, at most 50 ms."""
        wake = self.core.wake_ns()
        if wake is None:
            return 0.05
        return min(0.05, max(0.0, (wake - time.monotonic_ns()) / 1e9))

    def _drop_ended(self, sid: int | None = None) -> None:
        """Let steppers drop the sessions that are over: one before its step, or all when nothing is in flight
        (only the thread that ticks batches, so nothing starts meanwhile).  A worker's steppers hear of them
        with their next batch instead."""
        if self.processes is not None:
            return
        for i in range(len(self.steppers)) if sid is None else (sid,):
            with self.lock:
                ended, self.ended[i] = self.ended[i], {}
                self.gone[i] |= ended
            for session in ended:
                self.steppers[i].end(session)

    def _launch(self) -> list:
        """With the lock held: what the scheduler would run now, handed to the workers when there are workers; and
        what a tick itself decided (a node over once its input closed, a session starved), to its callbacks."""
        batches = self.core.schedule(time.monotonic_ns())
        self.launched = max([self.launched, *(b.id for b in batches)])
        self._dispatch(self.core.events())
        if self.workers:
            self.flying += len(batches)
            for batch in batches:
                self.workers[batch.stepper].put(batch)
        return batches

    def _run(self, batch, cuda_streams: list | None = None) -> None:
        """Run one batch and report it; on a worker's thread, on its CUDA streams, and then tick for what it freed."""
        stepper = self.steppers[batch.stepper]
        self._drop_ended(batch.stepper)
        with self.lock:
            # Of the sessions the stepper dropped, those a batch launched from now on may carry are kept.
            gone = self.gone[batch.stepper]
            for session in [s for s, last in gone.items() if last < batch.id]:
                del gone[session]
            mine = [i for i, r in enumerate(batch.steps) if r.session not in gone]
        started, t0 = time.monotonic_ns(), time.perf_counter()
        try:
            with _on(self.where[batch.stepper]):
                outputs = stepper.step([batch.steps[i] for i in mine]) if mine else []
            self._sync(cuda_streams)
            if len(mine) < len(batch.steps):  # a session over has nothing of this batch
                made, outputs = outputs, [[] for _ in batch.steps]
                for i, out in zip(mine, made):
                    outputs[i] = out
        except Exception as e:  # a model bug must not take the engine down
            log.exception("%s failed on %d steps", stepper.manifest.name, len(batch.steps))
            outputs = e
            # Unless it took the device: then the engine is broken, and the server leaves to be restarted.
            lost = _lost(self.devices)
            if lost:
                self._break(f"{stepper.manifest.name} failed, and {lost}")
        self._report(batch, outputs, time.perf_counter() - t0, worker=cuda_streams is not None, started=started)

    def _report(self, batch, outputs, elapsed: float, worker: bool = True, started: int | None = None) -> None:
        """What a batch made, or the exception it raised, to the scheduler; and, from a worker, the next tick.
        `started`: when it began to run (monotonic ns), which says how long it waited once it was made."""
        name, sessions = self.steppers[batch.stepper].manifest.name, [r.session for r in batch.steps]
        log.debug("%s: %d steps in %.1f ms, of sessions %s", name, len(sessions), elapsed * 1e3, sessions)
        for heard in self.on_batch:
            heard(name, sessions, elapsed)
        with self.wake:
            if isinstance(outputs, Exception):
                self.core.fail_batch(batch.id, f"{type(outputs).__name__}: {outputs}")
            else:
                if started is not None:
                    self.core.started(batch.id, started)
                self.core.complete(batch.id, outputs, elapsed)
            # Under the lock, so two threads' events reach a session in the order the core made them.
            self._dispatch(self.core.events())
            if worker:
                self.flying -= 1
                self._launch()
                if not self.flying:
                    self.wake.notify()

    def run(self, stop: threading.Event) -> None:
        """Tick until `stop`.  While it runs nothing stops the process under a step that need not (`_unstopped`),
        and what the sessions left behind is swept when none is open."""
        try:
            with _unstopped():
                while not stop.is_set():
                    if self.step():
                        continue
                    with self.wake:
                        idle = len(self.core) == 0
                        sweep = idle and not self.flying and not self.swept
                        self.swept = self.swept or sweep
                    if sweep:
                        gc.collect()  # nobody is on the line: the cycles the sessions left are swept now
                        continue
                    with self.wake:
                        # Workers tick when they land, and only an event (a session, input, a landing, a held
                        # batch coming due) makes work.
                        self.wake.wait(timeout=self._nap() if idle or self.workers else min(0.001, self._nap()))
        except BaseException as e:
            log.exception("engine loop died")
            self._break(f"the engine's loop died: {type(e).__name__}: {e}")
            raise

    def _sync(self, cuda_streams: list | None = None) -> None:
        """Wait for what this thread has queued, asleep; the other workers run on.  A stream's own synchronize
        spins a core for as long as the device is busy, when the driver sees more cores than contexts, which on
        a node is always: a worker a core, taken from the clients the job shares its cores with."""
        if cuda_streams:
            streams = cuda_streams
        elif self.device.type == "cuda":
            streams = [torch.cuda.current_stream(d) for d in self.devices]
        else:
            if self.device.type == "mps":
                torch.mps.synchronize()
            return
        for s in streams:
            done = self.landed.get(s)
            if done is None:
                done = self.landed[s] = torch.cuda.Event(blocking=True)
            done.record(s)
            done.synchronize()

    def _dispatch(self, events: list[Event]) -> None:
        """With the lock held: callbacks hand events on and must not call back into the engine."""
        if self.on_events is not None and events:
            self.on_events(events)
        for e in events:
            session = e.session
            cb = self.callbacks.get(session)
            if cb is not None:
                cb(e)
            if e.kind not in GOES_ON:
                self.callbacks.pop(session, None)
                self._end(session)
