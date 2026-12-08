"""Sophon-Realtime v2, run by the gateway shipped with its weights.

The checkpoint is a complete serving pack: thinker, talker, gateway and their
``serve.sh``.  trio selects and starts that pack; it does not copy its models or
put their orchestration on trio's scheduler.
"""

from __future__ import annotations

import os
from pathlib import Path

from . import catalog


def checkpoint(model: str) -> Path:
    """The local weight pack, downloading the complete Hugging Face repository when named."""
    path = Path(model).expanduser()
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    with catalog.loader.hub(model):
        return Path(snapshot_download(model))


def command(model: str, device: str, port: int) -> list[str]:
    """The vendor gateway command, after checking the deployment trio can faithfully spell."""
    if device == "cuda":
        gpu = "0"
    elif device.startswith("cuda:") and "," not in device:
        gpu = device.removeprefix("cuda:")
    else:
        raise catalog.loader.Unavailable("Sophon-Realtime v2's serve.sh needs one CUDA GPU; use --device cuda:N")
    root = checkpoint(model)
    script = root / "serve.sh"
    if not script.is_file():
        raise catalog.loader.Unavailable(f"{root} is not a Sophon-Realtime v2 weight pack: it has no serve.sh")
    return ["bash", str(script), "--gpu", gpu, "--port", str(port)]


def run(a) -> None:
    """Replace ``trio serve`` with the official gateway, preserving its signals and exit status."""
    if a.host not in ("0.0.0.0", "::"):
        raise catalog.loader.Unavailable(
            "Sophon-Realtime v2's serve.sh binds its gateway itself; --host is not supported"
        )
    if a.ssl_keyfile or a.ssl_certfile:
        raise catalog.loader.Unavailable("Sophon-Realtime v2's serve.sh does not terminate TLS; put TLS in front of it")
    argv = command(a.model, a.device, a.port)
    os.execvp(argv[0], argv)
