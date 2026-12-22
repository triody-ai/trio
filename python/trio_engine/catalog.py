"""What trio serves, as data: a row a pipeline.

`trio serve <model>` finds the checkpoint's row from the checkpoint itself (`find`), and everything else that
names a pipeline is this table read another way: the command line's choices, the model `trio bench` measures
when none is named, `trio explain`, what the server says when it is up, and the table in the docs (`table`).
A new pipeline is a row here, and what a server of it is made of (`assembly.py`), which the row names.
"""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import assembly
from . import pipeline as pipelines
from .models import DECODERS, loader

#: Where the docs are published; a row's page is `{DOCS}/cookbook/{pipeline}/`.
DOCS = "https://triody-ai.github.io/trio-engine"
JSON = "-H 'Content-Type: application/json'"


@dataclass(frozen=True)
class Row:
    pipeline: str
    makes: str  # what a session of it is, in a line
    model: str  # the checkpoint it is measured on, and the docs serve
    endpoints: tuple[str, ...]
    build: Callable[[], pipelines.Pipeline]  # the pipeline, as `trio explain` prints it
    #: A first request, for someone who has just started the server: what follows `curl {url}`.
    curl: str | None = None
    # How a checkpoint is known to be this row's: a file only its layout has, its config's model_type, or, when
    # the checkpoint is another row's to look at (Orpheus is a Llama), a word in its name.
    file: str | None = None
    model_types: tuple[str, ...] = ()
    names: tuple[str, ...] = ()
    #: Devices a server gives it when none are named: as many as this of the machine's, all of them if None.
    devices: int | None = 1
    #: What it imports that trio alone does not install, and the extra that does: ("snac", "tts").
    extra: tuple[str, str] | None = None
    workload: str | None = None  # what `trio bench` drives it with
    #: The module that serves it, by name: its `serving(a)` gives the app and the engine behind it.  The row
    #: only names it; whoever starts a server (`trio serve`) is who imports it.
    server: str = "api"
    #: What a server of it is made of (assembly.py): given what `trio serve` was told, what was made of the
    #: checkpoint, its steppers and what an API asks of them.  None for a pipeline whose module serves it by itself.
    assemble: Callable | None = None
    #: Sessions its steppers are made with slots for unless told (`trio serve --sessions`), where they keep
    #: any: what the door then holds is theirs to say (`Manifest.slots`).  None: no slots, and as many as come.
    sessions: int | None = None

    def check(self) -> None:
        """Refuse now, in a line, what would otherwise fail after the weights are loaded."""
        if self.extra and importlib.util.find_spec(self.extra[0]) is None:
            raise loader.Unavailable(
                f"the {self.pipeline} pipeline needs {self.extra[0]}: pip install 'trio-engine[{self.extra[1]}]'"
            )


CHAT = f'/v1/chat/completions {JSON} -d \'{{"messages": [{{"role": "user", "content": "Hello!"}}]}}\''

ROWS = (
    Row(
        "personaplex",
        "Full-duplex speech: a call, both sides at once",
        "nvidia/personaplex-7b-v1",
        ("/v1/realtime", "/v1/realtime/calls"),
        pipelines.personaplex,
        file="voices.tgz",
        model_types=("personaplex",),
        extra=("moshi", "duplex"),
        workload="call",
        assemble=assembly.moshi,
        sessions=64,  # a call has a slot set aside for it when the server starts
    ),
    Row(
        "moshi",
        "Full-duplex speech, in its own voice",
        "kyutai/moshiko-pytorch-bf16",
        ("/v1/realtime", "/v1/realtime/calls"),
        pipelines.personaplex,
        # Mimi's weights, which PersonaPlex ships too: its row, above, is told first by its voices.
        file="tokenizer-e351c8d8-checkpoint125.safetensors",
        extra=("moshi", "duplex"),
        workload="call-untold",
        assemble=assembly.moshi,
        sessions=64,
    ),
    Row(
        "hibiki-zero",
        "Speech translated as it is spoken, into English",
        "kyutai/hibiki-zero-3b-pytorch-bf16",
        ("/v1/realtime", "/v1/realtime/calls"),
        lambda: pipelines.personaplex(lm="hibiki"),
        model_types=("hibiki",),
        extra=("moshi", "duplex"),
        workload="call",
        assemble=assembly.hibiki,
        sessions=64,  # a call has a slot set aside for it when the server starts
    ),
    Row(
        "minicpm-o",
        "Full duplex with a camera, a second at a time",
        "openbmb/MiniCPM-o-4_5",
        ("/v1/realtime", "/v1/realtime/calls"),
        pipelines.minicpm_o,
        model_types=("minicpmo",),
        extra=("onnxruntime", "minicpm-o"),
        assemble=assembly.minicpm_o,
        sessions=64,  # a call has a slot set aside for it when the server starts
    ),
    Row(
        "realtime-venus",
        "Full duplex that hands off what takes long",
        "inclusionAI/Realtime-Venus/Realtime-Venus-Omni",
        ("/v1/realtime", "/v1/realtime/calls"),
        lambda: pipelines.minicpm_o(told=assembly.TOLD),
        model_types=("realtime_venus_omni",),
        names=("realtime-venus",),  # its audio model's model_type is MiniCPM-o's
        extra=("onnxruntime", "minicpm-o"),
        assemble=assembly.minicpm_o,
        sessions=64,  # a call has a slot set aside for it when the server starts
    ),
    Row(
        "sage-interaction",
        "Full duplex that hands a task to a backend",
        "internlm/Sage-Interaction",
        ("/v1/realtime", "/v1/realtime/calls"),
        lambda: pipelines.minicpm_o(told=assembly.TOLD),
        # MiniCPM-o by its config: the name says whose fine-tune it is, as Realtime-Venus-Audio's does.
        names=("sage-interaction",),
        extra=("onnxruntime", "minicpm-o"),
        assemble=assembly.minicpm_o,
        sessions=64,  # a call has a slot set aside for it when the server starts
    ),
    # Same checkpoint as llm. Opt in with --pipeline so existing text servers never load a vision tower.
    Row(
        "qwen-vl",
        "Text and images in, text out",
        "Qwen/Qwen3.8-27B",
        ("/v1/chat/completions", "/v1/completions"),
        lambda: pipelines.llm("lm", "encoder"),
        curl=CHAT,
        extra=("transformers", "omni"),
        workload="chat",
        assemble=assembly.qwen_vl,
    ),
    Row(
        "nemotron",
        "Text, images and audio in, text out",
        "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8",
        ("/v1/chat/completions", "/v1/completions"),
        lambda: pipelines.llm("lm", "encoder"),
        curl=CHAT,
        model_types=("NemotronH_Nano_Omni_Reasoning_V3",),
        extra=("transformers", "nemotron"),
        workload="chat",
        assemble=assembly.nemotron,
    ),
    Row(
        "qwen3-omni",
        "Text in; text and speech out",
        "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        ("/v1/chat/completions",),
        pipelines.qwen3_omni,
        curl=CHAT,
        model_types=("qwen3_omni_moe",),
        devices=2,
        extra=("transformers", "omni"),
        workload="spoken-chat",
        assemble=assembly.qwen3_omni,
    ),
    Row(
        "qwen3-thinker",
        "Text, images and audio in, text out",
        "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        ("/v1/chat/completions", "/v1/completions"),
        lambda: pipelines.llm("thinker", "encoder"),
        curl=CHAT,
        # The first matching row, qwen3-omni, remains the default. Opt in with --pipeline.
        model_types=("qwen3_omni_moe",),
        extra=("transformers", "omni"),
        workload="chat",
        assemble=assembly.qwen3_thinker,
    ),
    Row(
        "qwen-omni",
        "Text, speech and pictures in; text and speech out",
        "Qwen/Qwen2.5-Omni-3B",
        ("/v1/chat/completions",),
        pipelines.qwen_omni,
        curl=CHAT,
        model_types=("qwen2_5_omni",),
        extra=("transformers", "omni"),
        workload="spoken-chat",
        assemble=assembly.qwen_omni,
    ),
    Row(
        "llm",
        "Text: chat and completions",
        "Qwen/Qwen2.5-0.5B-Instruct",
        ("/v1/chat/completions", "/v1/completions"),
        lambda: pipelines.llm("lm"),
        curl=CHAT,
        workload="chat",
        assemble=assembly.llm,
    ),
    Row(
        "orpheus",
        "Speech from text",
        "unsloth/orpheus-3b-0.1-ft",
        ("/v1/audio/speech", "/v1/chat/completions"),
        pipelines.orpheus,
        curl=f'/v1/audio/speech {JSON} -d \'{{"input": "Hello there."}}\' -o hello.wav',
        names=("orpheus",),
        extra=("snac", "tts"),
        workload="speech",
        assemble=assembly.orpheus,
    ),
    Row(
        "dit",
        "Images, from an ImageNet class",
        "facebook/DiT-XL-2-256",
        ("/v1/images/generations",),
        lambda: pipelines.diffusion("dit", decoder="vae"),
        curl=f'/v1/images/generations {JSON} -d \'{{"prompt": "207"}}\'',
        file="scheduler_config.json",
        extra=("diffusers", "dit"),
        workload="image",
        assemble=assembly.dit,
    ),
    Row(
        "h3",
        "Video with sound, 5 to 15 s",
        "MiniMaxAI/MiniMax-H3",
        ("/v1/videos",),
        pipelines.h3,
        curl=f'/v1/videos {JSON} -d \'{{"prompt": "A lighthouse at dusk, waves below.", "seconds": 5}}\'',
        file="audio_vae/config.json",
        devices=None,
        extra=("diffusers", "h3"),
        server="videos",
    ),
    Row(
        "self-forcing",
        "Video played as it is made, steered as it plays",
        "gdhe17/Self-Forcing",
        ("/v1/videos",),
        pipelines.self_forcing,
        curl=f'/v1/videos {JSON} -d \'{{"prompt": "A lighthouse at dusk, waves below.", "seconds": 10}}\'',
        file="checkpoints/self_forcing_dmd.pt",
        extra=("diffusers", "self-forcing"),
        workload="video",
        server="live",
    ),
)
BY = {r.pipeline: r for r in ROWS}


def look(model: str) -> tuple[Callable[[str], bool], dict, list[str]]:
    """A checkpoint before any of its weights are read: whether it has a file, its config, and the folders of it
    that hold checkpoints of their own (a repository of several models).  A directory here is looked at as it is;
    a repository is asked for its file names and its config.json, and nothing else is downloaded.  A model in a
    folder of a repository (`loader.repository`) is that folder's.  Offline, what the cache holds of it stands in."""
    path = Path(model).expanduser()
    if not path.is_dir():
        import huggingface_hub as hub

        repo, folder = loader.repository(model)
        inside = f"{folder}/" if folder else ""
        try:
            with loader.hub(repo):
                files = {f.removeprefix(inside) for f in hub.list_repo_files(repo) if f.startswith(inside)}
                config = (
                    json.loads(Path(hub.hf_hub_download(repo, inside + "config.json")).read_text())
                    if "config.json" in files
                    else {}
                )
            return files.__contains__, config, _folders(files)
        except loader.Unavailable:
            raise
        except Exception:  # noqa: BLE001  (no way to the hub: the cache, if the model is in it)
            try:
                patterns = [inside + p for p in loader.PATTERNS]
                path = Path(hub.snapshot_download(repo, allow_patterns=patterns, local_files_only=True)) / folder
            except Exception:  # noqa: BLE001  (whatever the cache lacks, the answer is the same)
                raise loader.Unavailable(
                    f"cannot reach Hugging Face, and {model} is not in this machine's cache"
                ) from None
    config = path / "config.json"
    files = {str(f.relative_to(path)) for f in path.glob("*/*")}
    return (lambda f: (path / f).exists()), json.loads(config.read_text()) if config.exists() else {}, _folders(files)


def _folders(files: set[str]) -> list[str]:
    """The folders of a repository's files that are checkpoints: a config and weights each."""
    weights = {f.split("/")[0] for f in files if f.count("/") == 1 and f.endswith(".safetensors")}
    return sorted(d for d in weights if f"{d}/config.json" in files)


def find(model: str) -> Row:
    """The row a checkpoint is served through, told from the checkpoint: by a file only one layout has, then by
    its name, which says whose fine-tune it is where its model_type is another row's, then by its config's
    model_type; a language model no row claims is served as text.  A repository of models, a folder each and
    no model at its root, is none: which of them to serve is the caller's to say."""
    has, config, folders = look(model)
    kind = config.get("model_type")
    name = Path(model).name.lower()
    if folders and kind is None:
        which = "\n".join(f"  trio serve {model.rstrip('/')}/{f}" for f in folders)
        raise loader.Unavailable(f"{model} holds {len(folders)} models, a folder each. Serve one:\n\n{which}")
    for known in (
        lambda r: r.file and has(r.file),
        lambda r: any(n in name for n in r.names),
        lambda r: kind in r.model_types,
    ):
        if row := next((r for r in ROWS if known(r)), None):
            return row
    if kind in DECODERS:
        return BY["llm"]
    if has("scheduler/scheduler_config.json") and has("transformer/diffusion_pytorch_model.bin"):
        local = f"./{name}"
        raise loader.Unavailable(
            f"{model} is a DiT as diffusers ships it, with pickled weights, which trio does not load.\n"
            f"Write the layout it serves, once, and serve that:\n\n"
            f"  trio convert-dit {model} --out {local}\n  trio serve {local}"
        )
    raise loader.Unavailable(
        f"trio does not know how to serve {model}"
        + (f" (its model_type is {kind})" if kind else "")
        + f".\nIf it is a fine-tune of a model below, say which: --pipeline {{{','.join(BY)}}}\n\n{table()}"
    )


def table() -> str:
    """The rows as a Markdown table: `trio models` prints it, and the docs hold a copy a test keeps true."""
    rows = [
        ("Pipeline", "A session is", "Try it with", "Serves"),
        *((f"`{r.pipeline}`", r.makes, f"`{r.model}`", ", ".join(f"`{e}`" for e in r.endpoints)) for r in ROWS),
    ]
    widths = [max(len(row[i]) for row in rows) for i in range(4)]
    lines = ["| " + " | ".join(c.ljust(w) for c, w in zip(row, widths)) + " |" for row in rows]
    lines.insert(1, "|" + "|".join("-" * (w + 2) for w in widths) + "|")
    return "\n".join(lines)
