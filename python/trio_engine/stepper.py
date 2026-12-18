"""The stepper contract: the only interface a model implements.

A stepper declares what it needs (manifest), takes its memory from the
engine once (bind) and advances a batch of steps by one step (step).  It
never decides which steps to run or when; it never allocates device memory
of its own for weights or per-session state.
"""

from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass, field

import torch

from .group import Group


@dataclass(frozen=True)
class Manifest:
    """What a stepper needs, and how it advances a node: exactly one of

    - `autoregressive`: one position a step, each sampled token the next one's
      input.  A node that reads a stream takes a page from it for every -1 of
      its prompt, then one a step.
    - a window: every step takes up to `stride` new positions of the node's
      input with `lookback` before them.  With `first`, the steps start at
      `first` and grow with what came before (first, first, 2 first, ...) up
      to `stride`: a short first step for a reader that wants output soon.  A
      node may read a second stream beside its window: an element of it is
      the next step's (`step.beside`), whole, and waits for no stride; what the
      step makes of it is the first element it makes.
    - `num_inference_steps` steps of denoising over resident state, then one output.
    """

    name: str
    autoregressive: bool = False
    stride: int = 0
    lookback: int = 0
    first: int = 0
    num_inference_steps: int = 0
    #: Tokens one batch may process.
    max_num_batched_tokens: int = 4096
    #: Rows one batch may hold.
    max_batch_size: int = 256
    #: Bytes per page of KV, for autoregressive state; None for a stepper that keeps none.
    kv_page_bytes: int | None = None
    #: Positions one page of KV holds.
    tokens_per_page: int = 16
    #: Bytes of state read per token of context, for the cost model.
    state_bytes_per_token: int = 0
    #: (bytes per page, pages per session) of resident state: a denoiser's latents, a window's state between
    #: its steps (a causal decoder's caches), taken at the session's first step and kept to its end.
    state_pages: tuple[int, int] | None = None
    #: Seconds between the steps it is promised: a real-time reservation.
    #: Deadlines inherit through it in place of the measured step time.
    period: float | None = None
    #: Seconds a batch must fit.
    budget: float | None = None
    #: Bytes per page of what the stepper emits on its second output, one page per
    #: position.  The scheduler hands every step its pages (`step.emit`).
    emit: int = 0
    #: Pages an autoregressive step may emit on its second output beyond its positions.
    emit_extra: int = 2
    #: Pages a window step may emit beside one a position (`step.emit` is that many longer): what else it makes
    #: of what it took, some steps and not others.  What a step leaves out of what it makes goes back.
    emit_beside: int = 0
    #: Tokens a decode step may sample in one batch, each fed back as the
    #: next step's input on the device (`step.decode_steps` says how many it may).
    #: The host reads them once a batch, not once a token.
    decode_steps: int = 1
    #: An autoregressive node that reads a stream: tokens it samples per element it reads before it takes the
    #: next, or 0 to sample until a stop token (`eos`) and then wait for the next element.  With 1 the page
    #: rides with the token, one position a step (a talker); otherwise an element's positions are the node's
    #: own, a page each, run like a prompt's placeholders (`step.tokens` -1 where `step.embeds` go, `row.context`
    #: everything before), and what it samples follows them; a step that reads what its input's writer made of an
    #: element beside its window says so (`step.beside`).  A row asked for a token may answer None: it has
    #: stopped, and nothing it said is a position.  Where its input closed at what it has read (`step.last`), the
    #: stop ends the stretch: the node's outputs close, and it starts over from its prompt (which may be said to
    #: be empty) when its input opens again, or ends if the input has ended.
    per_element: int = 1
    #: Positions of KV an autoregressive node keeps, or 0 for all of them: the pages wholly before the last
    #: `sliding_window` positions are freed as it goes (`step.base` is where its table starts; positions stay
    #: absolute), so a conversation's memory is bounded.
    sliding_window: int = 0
    #: With `sliding_window`: the pages of the prompt are kept when the window moves past them, first in the
    #: step's table with the window's after them, and are of the window: the window keeps what they leave of
    #: it.  A call that outlasts its window still has what it was told, and holds no more than its window.
    keep_prompt: bool = False
    #: An autoregressive node that reads its input for what conditions it, not for positions to advance over: each
    #: step is handed the newest element the input has (`step.cond`), and the node goes on without waiting for
    #: another; it waits only for the first.  A prompt changed while a video plays conditions the next step on.
    #: Dated, a step after the first is held until it has to start while the world still gives what the input is
    #: made of (a recipe's `release = "hold"`), so that what is given until then conditions it.
    #: What it read before the newest is gone, so the node cannot start over from its prompt; it can be rolled back
    #: over the positions it keeps, and says them again on what conditions it then.
    reads_newest: bool = False
    #: Elements of the stream it reads an autoregressive node keeps, or 0 (`per_element` 0): what it read of each,
    #: from the token it waited on for it through all it said of it, is a stretch of its context, and once it
    #: has more than this many the oldest is forgotten where it is: every step after says what the node has
    #: forgotten, `step.forgot` (from, len), positions whose keys are still in its pages and which no query may
    #: see, and what it keeps after them is where it was computed, `len` further on than were they never there.
    #: A query sees the keys before `from` (its prompt) from `len` positions sooner: what it attends to is what
    #: it would were what it forgot never there.  The pages wholly of what it forgot go back (`step.base`).  Its
    #: prompt is kept, but for its last token, the first stretch's.  Only elements a
    #: clock dates are counted: what its input's writer made of an element that came beside its window widens
    #: the window by one for good, as a model held to a window of seconds keeps what it is told between them.
    #: Not with `sliding_window`.
    sliding_elements: int = 0
    #: With `sliding_elements`: the most positions an element is to the node, with the token it waited on and
    #: all it may say of it, which the door books each stretch at.
    element_context: int = 0
    #: A stepper that runs chunks of prompts apart from single positions, as programs of fixed sizes (a captured
    #: graph a size): a batch of chunks is at most `chunk_rows` of them, run as the smallest of `chunk_tokens`
    #: that holds the batch's.  The scheduler then never makes one batch of both kinds, where every row would
    #: run as the slower; and it knows what a batch of chunks takes from having seen its program run, so a
    #: prompt that has to be over before a frame's step is given the program that will be.  0: one kind of batch.
    chunk_rows: int = 0
    chunk_tokens: tuple[int, ...] = ()
    #: A stepper that runs a batch of single positions as a program of fixed rows (a captured graph a size): the
    #: sizes.  A batch runs as the smallest that holds it, the rows it is short of made up, and takes what that
    #: many take, which is how the scheduler then counts it: one call more may be a program more, and a step a
    #: third longer.  (): a batch takes what its own rows do.
    position_rows: tuple[int, ...] = ()
    #: Steps run beside the others of its device, on a worker (a thread and
    #: CUDA streams) of their own, so a long step (a vocoder chunk) does not
    #: hold up the decoders.  Only for steppers whose steps hold no arena
    #: pages a session frees under a step in flight (an abort), which the
    #: device's other worker could have; a window's state pages its steps hold.
    own_worker: bool = False
    #: Sessions it has room for at once, where it keeps a session's state in a slot of its own and not in pages
    #: (a codec's streaming state, a table a row a call): the door holds no more than the fewest of an engine's
    #: steppers have, so a session is refused there and not failed at the step that finds no slot.  0: it keeps
    #: no slots, and takes as many as come.
    slots: int = 0
    #: How a step splits over a group of devices, if it does: "sequence" (each device a run of the rows, all
    #: the heads exchanged around attention).  A stepper that says nothing runs on one device.
    parallel: str = ""

    #: At a live prefix boundary, the first continuation step can read
    #: step.restore instead of step.state. It always writes to step.state.
    restores_prefix: bool = False

    def __post_init__(self) -> None:
        if [self.autoregressive, self.stride > 0, self.num_inference_steps > 0].count(True) != 1:
            raise ValueError(f"{self.name} must advance one way: autoregressive, a stride or steps")
        if (self.lookback or self.first) and not self.stride:
            raise ValueError(f"{self.name} has a lookback or a first step but no stride")
        if self.reads_newest and not self.autoregressive:
            raise ValueError(f"{self.name} reads the newest of its input, which only an autoregressive node does")
        if self.first > self.stride:
            raise ValueError(f"{self.name}'s first step ({self.first}) is longer than its stride ({self.stride})")

    @property
    def advance(self) -> str:
        """How it advances, in words."""
        if self.autoregressive:
            return "autoregressive"
        if self.num_inference_steps:
            return f"steps {self.num_inference_steps}"
        first = f", first {self.first}" if self.first else ""
        return f"stride {self.stride}, lookback {self.lookback}{first}"

    def windows(self) -> list[int]:
        """A window stepper's lengths, new positions and the lookback before them, as its steps grow from `first`
        to `stride`, up to a whole stride and its lookback: what a stepper that captures one graph per length
        captures.  A step cut short by its input's end is none of these."""
        out, consumed = set(), 0
        while True:
            step = min(max(consumed, self.first), self.stride) if self.first else self.stride
            out.add(step + min(consumed, self.lookback))
            if step == self.stride:
                return sorted(out | {self.stride + self.lookback})
            consumed += step


@dataclass
class Binding:
    """What the engine hands a stepper at bind time."""

    device: torch.device
    arena: object
    kv_class: int | None
    kv_page_bytes: int | None
    state_class: int | None
    state_page_bytes: int | None
    emit_class: int | None = None
    emit_page_bytes: int | None = None
    #: The devices the stepper runs on, as this one sees them; one device is a group of one.
    group: Group = field(default_factory=Group)


class Stepper:
    manifest: Manifest

    def bind(self, binding: Binding) -> None:
        """Take weights and page views from the arena."""
        raise NotImplementedError

    def timed(self) -> list[tuple[tuple[int, int, int], float]]:
        """What the stepper's programs were seen to take once bound, before anyone called: ((rows, tokens,
        positions of context read), seconds) each.  The scheduler's cost model is told them, so that the door
        knows what a round takes from the first call (`Engine.add_stepper`).  None by default."""
        return []

    def step(self, steps: list) -> list:
        """Advance every session in the batch by one step.

        Returns one output per step: an int (sampled token) for autoregressive
        steps that sample, None for steps that produce nothing this step, or a
        list of (payload, length) for produced elements.  An autoregressive
        step with a second output answers (token, elements), or (token,
        elements, True) when the elements are the last of their stretch: the
        second output closes behind them, and opens again with the next.  If
        whoever reads that output closes it first, the node's next step says
        so (`step.cut`): the stretch is over, though the stepper did not end it.
        """
        raise NotImplementedError

    def end(self, session: int) -> None:
        """The session is over (finished, failed or aborted): drop anything kept for it."""


_whose = threading.local()


@contextlib.contextmanager
def replayed_by(worker: str | None):
    """The graphs captured on this thread meanwhile are `worker`'s to replay (`graph.capturing`); a worker's
    thread says so for all of its life, the engine for the bind of a stepper it gives the worker."""
    before = replaying()
    _whose.worker = worker
    try:
        yield
    finally:
        _whose.worker = before


def replaying() -> str | None:
    """The worker the graphs captured on this thread now are for (`replayed_by`), or None."""
    return getattr(_whose, "worker", None)
