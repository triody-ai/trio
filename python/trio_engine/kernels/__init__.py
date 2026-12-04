"""Kernel registry: one name, several implementations, picked per device.

Implementations register in order of preference.  Models ask for an op by
name at bind time and never see which implementation they got.
"""

from __future__ import annotations

from .registry import always, cuda, register, select

__all__ = ["always", "cuda", "register", "select"]

# The order of these is the order of preference: an implementation registers as its module is imported.
# isort: off
try:
    from . import dit, moe, paged, sparse, vae  # noqa: F401  (Triton, registers first)
except ImportError:
    pass
from . import flash  # noqa: F401  (FlashAttention-3 on Hopper, before torch's)
from . import gdn, reference  # noqa: F401  (references register last)
# isort: on
