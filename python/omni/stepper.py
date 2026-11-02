"""The stepper contract: the only interface a model implements.

A stepper declares what it needs (manifest), takes its memory from the
engine once (bind) and advances a batch of rows by one step (step).  It
never decides which rows to run or when; it never allocates device memory
of its own for weights or per-request state.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Manifest:
    name: str
    #: "ar" | "fed" | "map" | "diffusion"
    kind: str
    #: Tokens one launch may process.
    max_tokens: int = 4096
    #: Rows one launch may hold.
    max_rows: int = 256
    #: (bytes per KV page, tokens per page) for autoregressive state.
    kv: tuple[int, int] | None = None
    #: Bytes of state read per token of context, for the cost model.
    state_bytes_per_token: int = 0
    #: (bytes per page, pages per request) of resident state (latents).
    state_pages: tuple[int, int] | None = None
    #: (period, budget) in seconds: a step is promised every period and
    #: must fit the budget.  Gives the stepper a real-time reservation.
    reservation: tuple[float, float] | None = None
    #: Bytes per page of what the stepper emits on its second output, one page per
    #: position.  The scheduler hands every step its pages (`row.emit`).
    emit: int = 0
    #: Pages an autoregressive step may emit on its second output beyond its positions.
    emit_extra: int = 2
    #: Tokens a decode row may sample in one launch, each fed back as the
    #: next step's input on the device (`row.steps` says how many it may).
    #: The host reads them once a launch, not once a token.
    decode_steps: int = 1
    #: Steps run beside the others of its device, on a lane (a thread and
    #: CUDA streams) of their own, so a long step (a vocoder chunk) does not
    #: hold up the decoders.  Only for steppers whose rows hold no arena
    #: pages: a page can be freed under a step in flight (an abort), and the
    #: device's other lane could have it.
    apart: bool = False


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


class Stepper:
    manifest: Manifest

    def bind(self, binding: Binding) -> None:
        """Take weights and page views from the arena."""
        raise NotImplementedError

    def step(self, rows: list) -> list:
        """Advance every row by one step.

        Returns one output per row: an int (sampled token) for autoregressive
        rows that sample, None for rows that produce nothing this step, or a
        list of (payload, length) for produced elements.
        """
        raise NotImplementedError

    def end(self, request: int) -> None:
        """The request is over (finished, failed or aborted): drop anything kept for it."""
