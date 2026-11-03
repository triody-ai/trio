"""Finding checkpoints and streaming their tensors."""

from __future__ import annotations

import json
from collections.abc import Container, Iterator
from pathlib import Path

import torch
from safetensors import safe_open

PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken", "*.jinja", "spk_dict.pt"]


def resolve(model: str) -> Path:
    """A local directory as is, otherwise a Hugging Face repo id."""
    p = Path(model).expanduser()
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, allow_patterns=PATTERNS))


def config(path: Path) -> dict:
    with open(path / "config.json") as f:
        return json.load(f)


def _files(path: Path) -> list[Path]:
    files = sorted(path.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors in {path}")
    return files


def names(path: Path) -> set[str]:
    """Every tensor name in the checkpoint, from the headers alone."""
    out = set()
    for f in _files(path):
        with safe_open(f, framework="pt", device="cpu") as sf:
            out.update(sf.keys())
    return out


def tensors(path: Path, wanted: Container[str] | None = None) -> Iterator[tuple[str, torch.Tensor]]:
    """Every tensor of the checkpoint, or only those `wanted`: the others are never read."""
    for f in _files(path):
        with safe_open(f, framework="pt", device="cpu") as sf:
            for name in sf.keys():
                if wanted is None or name in wanted:
                    yield name, sf.get_tensor(name)
