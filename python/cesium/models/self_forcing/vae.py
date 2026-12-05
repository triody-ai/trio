"""The decoder: Wan's VAE, a block of latents in and its frames out, as raw RGB.

Wan's VAE is causal in time: it decodes a latent frame at a time and keeps, of every causal convolution, the last
frames it saw.  So a video decoded a block at a time, that state kept between blocks, is the video decoded whole,
frame for frame.  A session's state is its own, kept in a slot of the stepper's (`Manifest.slots`) from its first
block to its end.  The first latent frame is one picture and every other is `temporal` of them: a video's first
block is `temporal` - 1 frames short of the rest.
"""

from __future__ import annotations

import json

import torch

from ...stepper import Binding, Manifest, Stepper
from .. import loader
from ..snac import adopt
from .transformer import BASE, FRAMES_PER_BLOCK, Wan


class VideoDecoder(Stepper):
    """Wan's VAE over a session's blocks of latents, a block a step: a window of one element, its frames out."""

    def __init__(
        self, base: str = BASE, dtype: torch.dtype | None = None, slots: int = 16, name: str = "wan_vae", **shape
    ):
        self.path = loader.resolve(base) / "vae"
        cfg = json.loads((self.path / "config.json").read_text())
        self.mean, self.std = cfg["latents_mean"], cfg["latents_std"]
        self.temporal = 2 ** sum(cfg["temperal_downsample"])
        self.block = Wan.load(loader.resolve(base), **shape).block_shape()
        spatial = 2 ** (len(cfg["dim_mult"]) - 1)
        self.height, self.width = self.block[2] * spatial, self.block[3] * spatial  # a frame's, in pixels
        self.dtype = dtype
        # A worker of its own: a block decodes while the generator makes the next, where the two one after the
        # other leave nothing of the 0.75 s a block plays (0.47 s and 0.24 s on an H200).  Its steps read their
        # page of latents and write none: one freed under a step (an abort) is read for a video that is gone.
        self.manifest = Manifest(
            name=name,
            stride=1,
            max_num_batched_tokens=slots,
            max_batch_size=slots,
            slots=slots,
            own_worker=True,
        )

    def frames(self, block: int) -> int:
        """Frames block `block` of a video decodes to."""
        return FRAMES_PER_BLOCK * self.temporal - (self.temporal - 1 if block == 0 else 0)

    def bind(self, b: Binding) -> None:
        from diffusers import AutoencoderKLWan

        self.device, self.binding = b.device, b
        if self.dtype is None:
            self.dtype = torch.float32 if b.device.type == "cpu" else torch.bfloat16
        self.vae = AutoencoderKLWan.from_pretrained(self.path, torch_dtype=self.dtype).eval()
        # cuDNN's 3D convolutions run channels-last: weights and frames laid out so, none is converted at each call
        # and back (36 ms of a block's 268 on an H200).
        for m in self.vae.modules():
            if isinstance(m, torch.nn.Conv3d):
                m.weight.data = m.weight.data.contiguous(memory_format=torch.channels_last_3d)
        self.run = adopt(self.vae, b.arena)
        self.convs = self.vae._cached_conv_counts["decoder"]
        # The latent is undone as the vendor's wrapper does it, in the VAE's dtype: divided by the reciprocal of
        # the deviation, the mean added.
        shape = (1, -1, 1, 1, 1)
        self.scale = (1.0 / torch.tensor(self.std, dtype=self.dtype, device=b.device)).view(shape)
        self.shift = torch.tensor(self.mean, dtype=self.dtype, device=b.device).view(shape)
        self.states: dict[int, list] = {}
        self.latents = None

    def end(self, session: int) -> None:
        self.states.pop(session, None)

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        outs = []
        for r in steps:
            if not r.elements:  # the last step of a closed stream: what was decoded was sent as it was
                outs.append([])
                continue
            _, _, (_, cls, (page,)) = r.elements[-1]
            if self.latents is None:
                self.latents = self.binding.arena.pages(cls, self.block, self.dtype)
            ppc = self.latents.shape[1]
            z = self.latents[page // ppc, page % ppc][None].to(self.device)
            first = r.session not in self.states
            state = self.states.setdefault(r.session, [None] * self.convs)
            x = self.vae.post_quant_conv(z / self.scale + self.shift).contiguous(memory_format=torch.channels_last_3d)
            # A video's first frame is a picture of its own; the frames after it, each convolution's last frames
            # kept, decode in one call as they would one at a time.
            video = []
            if first:
                video.append(self.vae.decoder(x[:, :, :1], feat_cache=state, feat_idx=[0], first_chunk=True))
                x = x[:, :, 1:]
            video.append(self.vae.decoder(x, feat_cache=state, feat_idx=[0]))
            video = torch.cat(video, 2)[0].float().clamp(-1, 1)
            # [3, frames, H, W] in [-1, 1] -> [frames, H, W, 3] bytes, as the vendor writes its mp4
            rgb = (255.0 * (video * 0.5 + 0.5)).to(torch.uint8).permute(1, 2, 3, 0).contiguous()
            outs.append([(("bytes", rgb.cpu().numpy().tobytes()), 1)])
        return outs
