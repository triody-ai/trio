"""The registry itself: one name, several implementations, picked per device.

An implementation registers under its op's name as its module is imported, with whether it runs on a device;
`select` gives the first that does.  The implementations import this module, and the package imports them in
the order of preference: neither begins at the other.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import torch

_REGISTRY: dict[str, list[tuple[Callable[[torch.device], bool], Callable]]] = {}


def register(op: str, available: Callable[[torch.device], bool]):
    """Register an implementation of `op`, behind those registered before it.  A reference (`always`) is an
    op's last: it runs anywhere, so whatever came after it would never be selected, and is refused."""

    def deco(fn):
        known = _REGISTRY.setdefault(op, [])
        if any(have is always for have, _ in known):
            raise RuntimeError(
                f"{fn.__name__} registers {op} after its reference, and would never be selected: "
                f"register the fast implementation first and the reference last"
            )
        known.append((available, fn))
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
