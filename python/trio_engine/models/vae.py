"""Latent decoding with a Stable Diffusion VAE, a latent a step.

The decoder is diffusers' AutoencoderKL; its weights move into the arena
like any other stepper's.  Input is a latent page, output a PNG.
"""

from __future__ import annotations

import torch

from .. import png
from ..stepper import Binding, Manifest, Stepper
from . import loader
from .snac import adopt


class VaeDecoder(Stepper):
    manifest = Manifest(name="vae", stride=1, max_num_batched_tokens=16, max_batch_size=16)

    def __init__(self, model: str, scale: float = 0.18215, dtype: torch.dtype | None = None):
        self.path = loader.resolve(model) / "vae"
        self.scale = scale
        self.dtype = dtype

    def bind(self, b: Binding) -> None:
        from diffusers import AutoencoderKL

        dtype = self.dtype or (torch.float32 if b.device.type == "cpu" else torch.bfloat16)
        self.vae = AutoencoderKL.from_pretrained(self.path, torch_dtype=dtype).eval()
        self.run = adopt(self.vae, b.arena)
        self.device = b.device
        self.arena = b.arena
        self.latents = None

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        pages, classes = [], set()
        for r in steps:
            ((_, _, (_, cls, ps)),) = r.elements
            pages.append(ps[0])
            classes.add(cls)
        (cls,) = classes
        if self.latents is None:
            page_bytes = self.arena.page_bytes(cls)
            ch = self.vae.config.latent_channels
            side = int(round((page_bytes / (4 * ch)) ** 0.5))
            self.latents = self.arena.pages(cls, (ch, side, side), torch.float32)
        ppc = self.latents.shape[1]
        idx = torch.tensor(pages, device=self.latents.device)  # the diffusion's pages, perhaps on another device
        z = self.latents[idx // ppc, idx % ppc].to(self.device, self.vae.dtype) / self.scale
        images = self.vae.decode(z).sample
        images = ((images.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu()
        return [[(("bytes", png.encode(img.numpy())), 1)] for img in images]
