"""Kernel registry: one name, several implementations, picked per device.

Implementations register in order of preference.  Models ask for an op by
name at bind time and never see which implementation they got.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import torch

_REGISTRY: dict[str, list[tuple[Callable[[torch.device], bool], Callable]]] = {}


def register(op: str, available: Callable[[torch.device], bool]):
    def deco(fn):
        _REGISTRY.setdefault(op, []).append((available, fn))
        return fn

    return deco


def select(op: str, device: torch.device) -> Callable:
    """The preferred implementation of `op` on `device`.

    CESIUM_REFERENCE_KERNELS=1 picks the torch references everywhere, which is
    how a wrong answer is split into "kernel" or "model".
    """
    candidates = _REGISTRY.get(op, [])
    if os.environ.get("CESIUM_REFERENCE_KERNELS"):
        candidates = candidates[-1:]
    for available, fn in candidates:
        if available(device):
            return fn
    raise LookupError(f"no implementation of {op} for {device}")


def always(_: torch.device) -> bool:
    return True


def cuda(device: torch.device) -> bool:
    return device.type == "cuda"


# The order of these is the order of preference: an implementation registers as its module is imported.
# isort: off
try:
    from . import dit, moe, paged, sparse  # noqa: F401  (Triton, registers first)
except ImportError:
    pass
from . import flash  # noqa: E402,F401  (FlashAttention-3 on Hopper, before torch's)
from . import gdn, reference  # noqa: E402,F401  (references register last)
# isort: on
