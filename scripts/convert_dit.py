"""Convert facebook/DiT-XL-2-256 (pickled .bin) to safetensors on a Modal volume.

    modal run scripts/convert_dit.py

Writes /root/.cache/huggingface/cesium/dit-xl-2-256/{transformer,vae}/ with
config.json and diffusion_pytorch_model.safetensors, and prints the
transformer's tensor names and shapes.
"""

from __future__ import annotations

import modal

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch==2.8.0", "safetensors", "huggingface_hub", "numpy", extra_index_url="https://download.pytorch.org/whl/cpu"
)
app = modal.App("cesium-convert-dit", image=image)
hf_cache = modal.Volume.from_name("cesium-hf-cache", create_if_missing=True)

REPO = "facebook/DiT-XL-2-256"
OUT = "/root/.cache/huggingface/cesium/dit-xl-2-256"


@app.function(timeout=3600, volumes={"/root/.cache/huggingface": hf_cache}, memory=16384)
def convert() -> list[tuple[str, list[int], str]]:
    import shutil
    from pathlib import Path

    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import save_file

    out = Path(OUT)
    names = []
    for part in ("transformer", "vae"):
        (out / part).mkdir(parents=True, exist_ok=True)
        shutil.copy(hf_hub_download(REPO, f"{part}/config.json"), out / part / "config.json")
        sd = torch.load(
            hf_hub_download(REPO, f"{part}/diffusion_pytorch_model.bin"), map_location="cpu", weights_only=True
        )
        sd = {k: v.contiguous() for k, v in sd.items()}
        save_file(sd, out / part / "diffusion_pytorch_model.safetensors")
        if part == "transformer":
            names = [(k, list(v.shape), str(v.dtype)) for k, v in sd.items()]
    shutil.copy(hf_hub_download(REPO, "scheduler/scheduler_config.json"), out / "scheduler_config.json")
    hf_cache.commit()
    return names


@app.local_entrypoint()
def main():
    for name, shape, dtype in convert.remote():
        if name.startswith("transformer_blocks.") and not name.startswith("transformer_blocks.0."):
            continue
        print(name, shape, dtype)
