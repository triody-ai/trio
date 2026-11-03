"""FlashAttention-3 for Hopper, as `full_attention`.

At MiniMax-H3's sequence (38k rows, 128-wide heads, no mask) it is the
fastest attention an H200 has; elsewhere the torch reference serves.  Its
builds are on the Hugging Face hub (kernels-community/flash-attn3), one per
torch and CUDA: the one this process has is fetched into the Hugging Face
cache the first time a Hopper device asks for it, from a pinned revision.
"""

from __future__ import annotations

import importlib.util
import logging
import platform
import sys
from functools import cache
from pathlib import Path

import torch

from . import register

log = logging.getLogger("omni")

REPO, REVISION = "kernels-community/flash-attn3", "e29f138fc363b396e5d2706c8a5f6fa7d36f41e0"


@cache
def fa3():
    """The FlashAttention-3 module built for this torch and CUDA, or None (the reference serves, and says why)."""
    try:
        from huggingface_hub import snapshot_download

        torch_version = "".join(torch.__version__.split("+")[0].split(".")[:2])
        build = f"build/torch{torch_version}-cxx11-cu{torch.version.cuda.replace('.', '')}-{platform.machine()}-linux"
        root = Path(snapshot_download(REPO, revision=REVISION, allow_patterns=[f"{build}/*"])) / build
        if not (root / "__init__.py").exists():
            raise FileNotFoundError(f"{REPO} has no {build}")
        spec = importlib.util.spec_from_file_location("flash_attn3", root / "__init__.py",
                                                      submodule_search_locations=[str(root)])
        module = importlib.util.module_from_spec(spec)
        sys.modules["flash_attn3"] = module
        spec.loader.exec_module(module)
        return module
    except Exception as e:  # noqa: BLE001  (no network, no build for this torch: the reference serves)
        log.warning("FlashAttention-3 unavailable (%s: %s); attention runs on torch's", type(e).__name__, e)
        return None


def hopper(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == (9, 0) and fa3() is not None


@register("full_attention", hopper)
def full_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    o = fa3().flash_attn_func(*(x.contiguous()[None] for x in (q, k, v)))
    return (o[0] if isinstance(o, tuple) else o)[0]
