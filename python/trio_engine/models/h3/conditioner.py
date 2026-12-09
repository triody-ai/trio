"""The conditioner: the VAEs' encoders, a session's keyframes or references in and their rows of condition latents
out."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ...stepper import Binding, Manifest, Stepper
from .. import loader
from ..snac import adopt
from .constants import PIXEL_MEAN, PIXEL_STD
from .geometry import Canvas, Geometry, patchify
from .payload import unpack


class Conditioner(Stepper):
    """The VAEs' encoders, diffusers' modules moved into the arena (their decoders dropped): a session's keyframes
    or references in, their rows of condition latents out, a page a row, in the order they came.  Frames go
    through the video VAE, a sound through the audio VAE; a row's elements say which.  A whole element a step."""

    def __init__(self, model: str, canvas: Canvas, dtype: torch.dtype = torch.bfloat16, name: str = "conditioner"):
        self.path = loader.resolve(model)
        self.geometry = Geometry.load(self.path)
        self.dtype = dtype
        self.row_width = canvas.row_width
        self.manifest = Manifest(
            name=name, stride=1 << 20, max_num_batched_tokens=1 << 20, max_batch_size=1, emit=self.row_width * 4
        )

    def bind(self, b: Binding) -> None:
        from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio

        self.device = b.device
        self.vae = AutoencoderKLMiniMaxH3.from_pretrained(self.path / "vae", torch_dtype=self.dtype).eval()
        self.audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(
            self.path / "audio_vae", torch_dtype=self.dtype
        ).eval()
        del self.vae.decoder, self.vae.post_quant_conv, self.audio_vae.decoder  # the decoder's
        self.runs = [adopt(self.vae, b.arena), adopt(self.audio_vae, b.arena)]
        self.emit_class = b.emit_class
        self.rows = b.arena.pages(b.emit_class, (self.row_width,), torch.float32)

    def stats(self, vae) -> tuple[torch.Tensor, torch.Tensor]:
        """The mean and std a VAE's latents were normalized by, per channel."""
        return tuple(torch.tensor(vae.config[k], device=self.device) for k in ("latents_mean", "latents_std"))

    @torch.inference_mode()
    def condition(self, frames: torch.Tensor) -> torch.Tensor:
        """Frames' condition latents [1, C, F', h, w], float32: ImageNet-normalized pixels through the video VAE's
        encoder (one frame through the spatial encoder alone, 17 n + 5 into 5 n + 2), its posterior sampled under a
        generator of its own seeded 42, rounded to float16, normalized.  diffusers' encode_vae_condition.  `frames`:
        RGB uint8 [h, w, 3] or [F, h, w, 3]."""
        frames = frames[None] if frames.dim() == 3 else frames
        mean_px, std_px = (torch.tensor(v, device=self.device).view(1, -1, 1, 1, 1) for v in (PIXEL_MEAN, PIXEL_STD))
        x = (frames.to(self.device).permute(3, 0, 1, 2)[None].to(torch.float32).div(255.0) - mean_px) / std_px
        posterior = self.vae.encode(x, return_dict=False)[0]
        z = posterior.sample(generator=torch.Generator().manual_seed(42)).to(torch.float16).float()
        mean, std = self.stats(self.vae)
        return (z - mean.view(1, -1, 1, 1, 1)) / std.view(1, -1, 1, 1, 1)

    @torch.inference_mode()
    def hear(self, wave: torch.Tensor) -> torch.Tensor:
        """A sound's rows of audio latents [2 A, channels], clean: stereo float32 [2, samples] at the audio VAE's
        rate through its encoder, the posterior's mode, normalized per channel, channel-major (diffusers'
        MiniMaxH3Ref2VAReferenceEncoderStep)."""
        posterior = self.audio_vae.encode(wave.to(self.device)[:, None], return_dict=False)[0]
        z = posterior.mode().float().transpose(1, 2)  # [2, A, channels]
        mean, std = self.stats(self.audio_vae)
        return ((z - mean.view(1, 1, -1)) / std.view(1, 1, -1)).reshape(-1, z.shape[-1])

    def step(self, steps: list) -> list:
        """Each element's rows into pages, a row a page: frames' condition latents, patchified as the video's rows
        are; a sound's audio rows, the front of their pages."""
        outs = []
        ppc = self.rows.shape[1]
        for r in steps:
            pages, elems = list(r.emit), []
            for _, n, (_, data) in r.elements:
                kind, x = unpack(data)
                got = patchify(self.condition(x)[0], self.geometry.patch) if kind == "frames" else self.hear(x)
                if got.shape[0] != n:
                    raise ValueError(f"{kind} of {got.shape[0]} rows, not {n}")
                mine, pages = pages[:n], pages[n:]
                idx = torch.tensor(mine, device=self.device)
                self.rows[idx // ppc, idx % ppc] = F.pad(got, (0, self.row_width - got.shape[1]))
                elems.append((("pages", self.emit_class, mine), n))
            outs.append(elems)
        return outs
