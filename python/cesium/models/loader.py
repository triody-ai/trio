"""Finding checkpoints and streaming their tensors."""

from __future__ import annotations

import json
from collections.abc import Container, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors import safe_open

PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken", "*.jinja", "spk_dict.pt", "voices.tgz"]
#: Files read ahead of the one being parsed.  A network filesystem gives one reader a fraction of what it gives four.
AHEAD = 4


class Unavailable(RuntimeError):
    """A model that cannot be served as asked, said in words its user can act on: the command line prints the
    message and nothing else."""


@contextmanager
def hub(model: str) -> Iterator[None]:
    """Around a call to Hugging Face for `model`: what the hub refuses is said as what to do about it."""
    from huggingface_hub import utils as errors  # where every version cesium runs with keeps them

    try:
        yield
    except errors.GatedRepoError:
        raise Unavailable(
            f"{model} is gated. Accept its license at https://huggingface.co/{model}, then log in "
            "on this machine: `hf auth login`, or set HF_TOKEN"
        ) from None
    except (errors.RepositoryNotFoundError, errors.HFValidationError):
        raise Unavailable(
            f"{model} is not a directory here, nor a model Hugging Face shows this machine. "
            "If it is private, log in first: `hf auth login`, or set HF_TOKEN"
        ) from None
    except errors.LocalEntryNotFoundError:
        raise Unavailable(f"cannot reach Hugging Face, and {model} is not in this machine's cache") from None


def repository(model: str) -> tuple[str, str]:
    """A Hugging Face model as its repository and the folder of it the checkpoint is in: `owner/name/folder` is
    the checkpoint in `folder` of `owner/name` (a repository of several models, as Realtime-Venus is), and
    `owner/name` the one at its root, folder "".  A repository's id has one slash."""
    owner, name, *folder = model.split("/")
    return f"{owner}/{name}", "/".join(folder)


def resolve(model: str, also: tuple[str, ...] = ()) -> Path:
    """A local directory as is, otherwise a Hugging Face model (`repository`): its config, tokenizer and weights,
    and the files `also` names (a model's own assets).  A checkpoint in a folder is downloaded alone, with what
    the repository says at its root of the models in it."""
    p = Path(model).expanduser()
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    repo, folder = repository(model)
    patterns = [*PATTERNS, *also]
    if folder:
        patterns = [f"{folder}/{p}" for p in patterns] + ["*.yaml"]
    with hub(repo):
        return Path(snapshot_download(repo, allow_patterns=patterns)) / folder


def config(path: Path) -> dict:
    """A checkpoint's config: its config.json, or the config that names (`referred`)."""
    with open(path / "config.json") as f:
        said = json.load(f)
    return referred(path, said["venus_config_ref"]) if "venus_config_ref" in said else said


def referred(path: Path, ref: dict) -> dict:
    """The config of a checkpoint whose config.json says where it is: Realtime-Venus keeps each of its models'
    in one file at the repository's root (`config.yaml`, `models.<model>.hf_config`), and names the file by
    its digest.  A file that is not that one is refused: a config is the checkpoint's or none."""
    import hashlib

    import yaml

    file = path.parent / ref["filename"]
    if not file.exists():
        raise Unavailable(f"{path.name}'s config is in {ref['filename']} beside it, and there is none at {file}")
    raw = file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
        raise Unavailable(f"{file} is not the {ref['filename']} {path.name} was released with (its digest differs)")
    return yaml.safe_load(raw)["models"][ref["model"]]["hf_config"]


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


def rows(path: Path, name: str, at: list[int]) -> torch.Tensor:
    """Rows `at` of the tensor `name`, the rest of it never read: a few tokens of a table of embeddings."""
    for f in _files(path):
        with safe_open(f, framework="pt", device="cpu") as sf:
            if name in sf.keys():
                table = sf.get_slice(name)
                return torch.cat([table[i : i + 1] for i in at])
    raise KeyError(f"no {name} in {path}")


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


#: How FastVideo's `fastvideo-lora-v2` names its edits: a tensor's suffix, what it does, and to which parameter.
EDITS = {
    ".lora_A.weight": ("A", "weight"),
    ".lora_B.weight": ("B", "weight"),
    ".diff": ("diff", "weight"),
    ".diff_b": ("diff", "bias"),
    ".set_weight": ("set", "weight"),
}


def edits(file: Path) -> dict[str, dict[str, str]]:
    """The edits of a `fastvideo-lora-v2` adapter, by the parameter each changes: {"x.weight": {"A": ..., "B": ...,
    "diff": ..., "set": ...}}, the tensors' names in the file."""
    with safe_open(file, framework="pt", device="cpu") as f:
        meta, names = f.metadata() or {}, list(f.keys())
    if meta.get("format") != "fastvideo-lora-v2":
        raise ValueError(f"{file} is not a fastvideo-lora-v2 adapter (its format is {meta.get('format')!r})")
    out: dict[str, dict[str, str]] = {}
    for name in names:
        suffix = next((s for s in EDITS if name.endswith(s)), None)
        if suffix is None:
            raise ValueError(f"{file.name}: {name} is no edit fastvideo-lora-v2 has")
        kind, param = EDITS[suffix]
        out.setdefault(f"{name[: -len(suffix)]}.{param}", {})[kind] = name
    if bad := sorted(w for w, k in out.items() if ("A" in k) != ("B" in k) or ("set" in k and len(k) > 1)):
        raise ValueError(f"{file.name}: {bad[:3]} have half a low-rank pair, or are both edited and replaced")
    return out


def fuse(weight: torch.Tensor, kinds: dict[str, torch.Tensor]) -> torch.Tensor:
    """A weight with its edits, in float32: replaced by `set`, or `W + B @ A`, then `+ diff` (the format's rule)."""
    if "set" in kinds:
        return kinds["set"].float()
    out = weight.float()
    if "A" in kinds:
        out = out + kinds["B"].float() @ kinds["A"].float()
    if "diff" in kinds:
        out = out + kinds["diff"].float()
    return out


def adapt(file: Path, targets: dict[str, torch.Tensor], group) -> None:
    """A `fastvideo-lora-v2` adapter's edits onto the weights already in `targets`, on every device of `group`,
    each fused in float32 on the device and rounded to its weight's dtype once.  The leader reads the adapter and
    sends each tensor; every device fuses the same, so all hold the same weights.  An edit of a weight `targets`
    lacks is an adapter for another model, and refused."""
    todo = edits(file)
    if unknown := sorted(set(todo) - set(targets)):
        raise ValueError(f"{file.name} edits weights this model does not have: {unknown[:5]}")
    with safe_open(file, framework="pt", device="cpu") as f:
        for weight, names in sorted(todo.items()):
            target = targets[weight]
            got = {}
            for kind, name in sorted(names.items()):
                if group.leader:
                    t = f.get_tensor(name).to(target.device)
                else:
                    piece = f.get_slice(name)
                    t = torch.empty(piece.get_shape(), dtype=_DTYPES[piece.get_dtype()], device=target.device)
                got[kind] = group.broadcast(t)
            target.copy_(fuse(target, got))


_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def _warm(path: Path, chunk: int = 64 << 20) -> None:
    """Read a file once and drop what was read: it is in the page cache when it is parsed."""
    buf = bytearray(chunk)
    with open(path, "rb", buffering=0) as f:
        while f.readinto(buf):
            pass
