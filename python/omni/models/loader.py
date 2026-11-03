"""Finding checkpoints and streaming their tensors."""

from __future__ import annotations

import json
from collections.abc import Container, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors import safe_open

PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken", "*.jinja", "spk_dict.pt"]
#: Files read ahead of the one being parsed.  A network filesystem gives one reader a fraction of what it gives four.
AHEAD = 4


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
    """Every tensor of the checkpoint, or only those `wanted`: the others are never parsed.  The next files are
    read into the page cache meanwhile, at most AHEAD of the one being parsed, so they are not evicted first."""
    files = _files(path)
    with ThreadPoolExecutor(AHEAD) as pool:
        for f in files[:AHEAD]:
            pool.submit(_warm, f)
        for i, f in enumerate(files):
            if i + AHEAD < len(files):
                pool.submit(_warm, files[i + AHEAD])
            with safe_open(f, framework="pt", device="cpu") as sf:
                for name in sf.keys():
                    if wanted is None or name in wanted:
                        yield name, sf.get_tensor(name)


def order(path: Path, wanted: Container[str] | None = None) -> list[str]:
    """The names `tensors` yields, in the order it yields them, from the headers alone."""
    out = []
    for f in _files(path):
        with safe_open(f, framework="pt", device="cpu") as sf:
            out += [name for name in sf.keys() if wanted is None or name in wanted]
    return out


def load(path: Path, targets: dict[str, torch.Tensor], group) -> None:
    """The checkpoint's tensors into `targets`, on every device of `group`.  The leader reads them, once; the others
    receive each from it as it is read, over the links between the devices rather than from the disk again."""
    if group.leader:
        for name, tensor in tensors(path, targets):
            group.broadcast(targets[name].copy_(tensor))
    else:
        for name in order(path, targets):
            group.broadcast(targets[name])


def _warm(path: Path, chunk: int = 64 << 20) -> None:
    """Read a file once and drop what was read: it is in the page cache when it is parsed."""
    buf = bytearray(chunk)
    with open(path, "rb", buffering=0) as f:
        while f.readinto(buf):
            pass
