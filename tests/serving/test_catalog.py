"""The catalog: a checkpoint is told from itself, and everything that names a pipeline agrees with the table."""

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from trio_engine import assembly, catalog, cli
from trio_engine.bench.workload import HERE
from trio_engine.models import loader
from trio_engine.recipe import START

ROOT = Path(__file__).resolve().parents[2]


def checkpoint(path: Path, model_type: str | None = None, *files: str) -> str:
    path.mkdir(parents=True, exist_ok=True)
    if model_type:
        (path / "config.json").write_text(json.dumps({"model_type": model_type}))
    for f in files:
        (path / f).parent.mkdir(parents=True, exist_ok=True)
        (path / f).write_text("")
    return str(path)


@pytest.mark.parametrize(
    "name, model_type, files, pipeline",
    [
        ("a", "qwen2", (), "llm"),
        ("b", "qwen3_5", (), "llm"),
        ("c", "qwen2_5_omni", (), "qwen-omni"),
        ("d", "qwen3_omni_moe", (), "qwen3-omni"),
        ("e", None, ("tokenizer-e351c8d8-checkpoint125.safetensors",), "moshi"),  # kyutai's, which has no config
        ("e2", None, ("tokenizer-e351c8d8-checkpoint125.safetensors", "voices.tgz"), "personaplex"),
        ("f", "personaplex", (), "personaplex"),
        ("my-orpheus-3b", "llama", (), "orpheus"),  # a Llama by its config: its name says what it is for
        ("g", None, ("scheduler_config.json", "transformer/config.json"), "dit"),
        ("h", None, ("audio_vae/config.json", "transformer/config.json"), "h3"),
        ("i", "minicpmo", (), "minicpm-o"),
        ("j", "realtime_venus_omni", (), "realtime-venus"),
        ("Realtime-Venus-Audio", "minicpmo", (), "realtime-venus"),  # MiniCPM-o by its config, Venus by its name
        ("Sage-Interaction", "minicpmo", (), "sage-interaction"),  # MiniCPM-o by its config, Sage by its name
        ("Sophon-Realtime-v2-29B", None, (), "sophon-realtime-v2"),
        ("Sophon-Realtime-v2-29B-4bit", None, (), "sophon-realtime-v2"),
    ],
)
def test_a_checkpoint_says_what_it_is(tmp_path, name, model_type, files, pipeline):
    assert catalog.find(checkpoint(tmp_path / name, model_type, *files)).pipeline == pipeline


def test_what_no_row_serves_is_refused_with_the_table(tmp_path):
    with pytest.raises(loader.Unavailable) as e:
        catalog.find(checkpoint(tmp_path / "x", "bert"))
    assert "model_type is bert" in str(e.value) and catalog.table() in str(e.value)


def test_a_repository_of_models_says_how_to_serve_each(tmp_path):
    """A repository that keeps its models a folder each (Realtime-Venus) is no checkpoint at its root: what to
    serve is one of its folders, and the refusal says each."""
    root = tmp_path / "Realtime-Venus"
    for model in ("Realtime-Venus-Omni", "Realtime-Venus-Audio"):
        checkpoint(root / model, "minicpmo", "model.safetensors")
    with pytest.raises(loader.Unavailable) as e:
        catalog.find(checkpoint(root))
    assert f"trio serve {root}/Realtime-Venus-Audio\n  trio serve {root}/Realtime-Venus-Omni" in str(e.value)


def test_a_missing_extra_is_refused_with_its_fix():
    row = catalog.Row("x", "", "", (), lambda: None, extra=("no_such_module_anywhere", "tts"))
    with pytest.raises(loader.Unavailable, match=r"pip install 'trio-engine\[tts\]'"):
        row.check()


def test_every_row_is_whole():
    """A row's pipeline builds and prints, its workload is a file, and its extra is one pyproject has."""
    extras = (
        (ROOT / "pyproject.toml").read_text().split("[project.optional-dependencies]")[1].split("[project.scripts]")[0]
    )
    for row in catalog.ROWS:
        assert row.build().explain()
        assert row.workload is None or (HERE / f"{row.workload}.json").exists()
        assert row.extra is None or f"\n{row.extra[1]} = " in extras
        assert row.file or row.model_types or row.names or row.pipeline == "llm"


def test_the_docs_hold_the_table():
    """The table in the docs and the README is the catalog's, and every row has its page in the cookbook."""
    for page in ("README.md", "docs/index.md"):
        assert catalog.table() in (ROOT / page).read_text(), f"{page}: paste the output of `trio models`"
    for row in catalog.ROWS:
        assert (ROOT / "docs" / "cookbook" / f"{row.pipeline}.md").exists()


def test_the_command_line_reads_the_table(tmp_path, capsys):
    cli.main(["models"])
    assert capsys.readouterr().out.strip() == catalog.table()
    for row in catalog.ROWS:
        cli.main(["explain", row.pipeline])
    assert capsys.readouterr().out
    with pytest.raises(SystemExit) as e:  # what cannot be served is said in a line, not a traceback
        cli.main(["serve", checkpoint(tmp_path / "x", "bert")])
    assert str(e.value).startswith("trio: trio does not know how to serve")


def test_a_dit_as_diffusers_ships_it_is_told_how_to_be_served(tmp_path):
    """The repository the dit row is tried with holds pickled weights: asked to serve it, trio says the two
    commands that do, and not that it does not know the model."""
    shipped = ("scheduler/scheduler_config.json", "transformer/diffusion_pytorch_model.bin")
    with pytest.raises(loader.Unavailable, match="trio convert-dit .* --out ./dit-xl-2-256\n  trio serve"):
        catalog.find(checkpoint(tmp_path / "DiT-XL-2-256", None, *shipped))


def test_ready_says_where_to_go(capsys):
    import argparse

    class Engine:
        arenas = []
        recipe = START

    for row in catalog.ROWS:
        a = argparse.Namespace(host="0.0.0.0", port=8000, model=row.model, ssl_certfile=None)
        cli._ready(a, row, 3.0, Engine())
        said = capsys.readouterr().err
        assert "http://localhost:8000" in said and f"/cookbook/{row.pipeline}/" in said
        assert "playground/app.py --api-base http://localhost:8000" in said and "open " not in said
        assert all(e in said for e in row.endpoints)
        assert ("ws://localhost:8000/v1/realtime" in said) == ("/v1/realtime" in row.endpoints)
        # Served over TLS, it says so: what it prints is what is typed next.
        a.ssl_certfile = "cert.pem"
        cli._ready(a, row, 3.0, Engine())
        said = capsys.readouterr().err
        assert "https://localhost:8000" in said and "http://localhost:8000" not in said
        assert ("wss://localhost:8000/v1/realtime" in said) == ("/v1/realtime" in row.endpoints)


@pytest.mark.parametrize(
    "gpus, expected",
    [
        (0, {"llm": "cpu", "qwen3-omni": "cpu", "h3": "cpu"}),
        (1, {"llm": "cuda", "qwen3-omni": "cuda", "h3": "cuda"}),
        (2, {"llm": "cuda", "qwen3-omni": "cuda:0,cuda:1", "h3": "cuda:0,cuda:1"}),
        (4, {"llm": "cuda", "qwen3-omni": "cuda:0,cuda:1", "h3": "cuda:0,cuda:1,cuda:2,cuda:3", "personaplex": "cuda"}),
    ],
)
def test_a_server_takes_the_devices_its_row_spreads_over(monkeypatch, gpus, expected):
    """Unless told: one GPU, two for Qwen3-Omni, all of them for MiniMax-H3; what is said is taken as said."""
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: gpus > 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: gpus)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    for pipeline, device in expected.items():
        assert assembly.device(None, catalog.BY[pipeline].devices) == device
    assert assembly.device("cuda:3", catalog.BY["h3"].devices) == "cuda:3"


def test_a_row_the_api_serves_says_what_a_server_of_it_is_made_of():
    """`Server` names no model: what it serves is what its row assembles (assembly.py), behind the API.  A row
    another module serves by itself (videos.py) has none."""
    for row in catalog.ROWS:
        assert (row.assemble is not None) == (row.server == "api"), row.pipeline


def test_every_row_has_a_server():
    """What a row names to serve it is a module with `serving`."""
    import importlib

    for row in catalog.ROWS:
        module = importlib.import_module(f"trio_engine.{row.server}")
        assert callable(getattr(module, "serving", None) or getattr(module, "run", None))


def test_explain_prints_three_nodes_and_fl2va_five(capsys):
    cli.main(["explain", "h3"])
    assert capsys.readouterr().out.splitlines() == [
        "encoder                     -> encoder.text, encoder.hidden",
        "h3       <- encoder.hidden  -> h3.latents",
        "decoder  <- h3.latents      -> decoder.av",
        "outputs  decoder.av",
    ]
    cli.main(["explain", "h3-fl2va"])
    assert capsys.readouterr().out.splitlines() == [
        "inputs       pictures, conditions",
        "vision       <- pictures                          -> vision.tokens",
        "encoder      <- vision.tokens                     -> encoder.text, encoder.hidden",
        "conditioner  <- conditions                        -> conditioner.rows",
        "h3           <- encoder.hidden, conditioner.rows  -> h3.latents",
        "decoder      <- h3.latents                        -> decoder.av",
        "outputs      decoder.av",
    ]


def test_a_checkpoint_whose_config_is_the_repositorys_is_read_by_it(tmp_path):
    """Realtime-Venus keeps each of its models' configs in one file at the repository's root, which a model's
    config.json names by its digest: that config is the model's, and a file that is not the one named is
    refused.  `owner/name/folder` is a model in a folder of a repository."""
    (tmp_path / "Realtime-Venus-Audio").mkdir()
    said = {"schema_version": 3, "models": {"audio": {"path": "Realtime-Venus-Audio", "hf_config": {"x": 1}}}}
    raw = yaml.safe_dump(said).encode()
    (tmp_path / "config.yaml").write_bytes(raw)
    ref = {"filename": "config.yaml", "sha256": hashlib.sha256(raw).hexdigest(), "model": "audio"}
    model = tmp_path / "Realtime-Venus-Audio"
    (model / "config.json").write_text(json.dumps({"model_type": "minicpmo", "venus_config_ref": ref}))
    assert loader.config(model) == {"x": 1}
    (tmp_path / "config.yaml").write_bytes(raw + b"# changed\n")
    with pytest.raises(loader.Unavailable, match="digest"):
        loader.config(model)
    assert loader.repository("inclusionAI/Realtime-Venus/Realtime-Venus-Omni") == (
        "inclusionAI/Realtime-Venus",
        "Realtime-Venus-Omni",
    )
    assert loader.repository("openbmb/MiniCPM-o-4_5") == ("openbmb/MiniCPM-o-4_5", "")
