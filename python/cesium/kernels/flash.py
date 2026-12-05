"""FlashAttention for Hopper (3) and data-center Blackwell (4), as `full_attention`; and Hopper's over a run of keys
a row, the keys before a row's start none of its, as `window_attention`.

At MiniMax-H3's sequence (38k rows, 128-wide heads, no mask) each is the
fastest attention its card has; elsewhere the torch reference serves.
FlashAttention-3's builds are on the Hugging Face hub
(kernels-community/flash-attn3), one per torch and CUDA: the one this
process has is fetched into the Hugging Face cache the first time a Hopper
device asks for it, from a pinned revision.  FlashAttention-4 is the
`flash-attn-4` package (CuTe DSL, compiled on its first call for a shape:
the steppers warm at bind).
"""

from __future__ import annotations

import importlib.util
import logging
import platform
import sys
from functools import cache
from pathlib import Path

import torch

from .registry import register

log = logging.getLogger("cesium")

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
        spec = importlib.util.spec_from_file_location(
            "flash_attn3", root / "__init__.py", submodule_search_locations=[str(root)]
        )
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
    one = q.dim() == 3
    o = fa3().flash_attn_func(*(x.contiguous()[None] if one else x.contiguous() for x in (q, k, v)))
    o = o[0] if isinstance(o, tuple) else o
    return o[0] if one else o


@register("window_attention", hopper)
def window_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
    """FlashAttention-3 over one run of keys a row, the keys before `start` padding: 12% faster at Self-Forcing's
    window than over its pages (616 against 544 TFLOP/s on an H200), whose 4680 keys are no multiple of a tile."""
    full = torch.full_like(start, k.shape[1])
    o = fa3().flash_attn_with_kvcache(q, k, v, cache_seqlens=full, cache_leftpad=start, causal=False)
    return o[0] if isinstance(o, tuple) else o


@cache
def fa4():
    """FlashAttention-4's module (flash_attn.cute), or None (the reference serves, and says why)."""
    try:
        from flash_attn import cute

        return cute
    except Exception as e:  # noqa: BLE001
        log.warning("FlashAttention-4 unavailable (%s: %s); attention runs on torch's", type(e).__name__, e)
        return None


def blackwell(device: torch.device) -> bool:
    """Data-center Blackwell (B200, B300: compute capability 10.x), where FlashAttention-4 runs."""
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] == 10 and fa4() is not None


@register("full_attention", blackwell)
def full_attention_fa4(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    one = q.dim() == 3
    o = fa4().flash_attn_func(*(x.contiguous()[None] if one else x.contiguous() for x in (q, k, v)))
    o = o[0] if isinstance(o, tuple) else o
    return o[0] if one else o
