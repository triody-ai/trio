"""The decoder: Wan's VAE, a block of latents in and its frames out, as raw RGB.

Wan's VAE is causal in time: every convolution of three frames reads the two frames before the ones it is given,
the last it saw, zero before a video's first.  So a video decoded a block at a time, those frames kept between
blocks, is the video decoded whole, frame for frame.  They are a session's pages of the arena
(`Manifest.state_pages`, 1.9 GB a video at 832x480), from its first block to its end: the door counts them, and a step decodes the blocks of
several videos in one batch, each convolution's input its rows' kept frames and then their new ones.  The first
latent frame is one picture and every other is `temporal` of them: a video's first block is `temporal` - 1 frames
short of the rest, its first latent frame decoded alone.

The forward is diffusers' (`AutoencoderKLWan.decoder` with its feature cache), frames laid out channels-last
throughout, each norm and its SiLU one pass (`normed_channels`) written where the convolution after it reads.
"""

from __future__ import annotations

import json

import torch
import torch.nn.functional as F
from torch import nn

from ...kernels import select
from ...stepper import Binding, Manifest, Stepper
from .. import loader
from ..snac import adopt
from .transformer import BASE, FRAMES_PER_BLOCK, Wan

LAST = 2  # frames a causal convolution of three reads before its own
LAID = torch.channels_last_3d
ALIGN = 256


def kept(decoder: nn.Module, height: int, width: int) -> list[tuple[int, int, int]]:
    """(channels, height, width) of the frames each causal convolution of `decoder` keeps, in the order a decode
    reaches them, at a latent frame of `height` x `width`."""
    out = [(decoder.conv_in.in_channels, height, width)]
    h, w = height, width

    def resnets(rs):
        for r in rs:
            out.extend([(r.conv1.in_channels, h, w), (r.conv2.in_channels, h, w)])

    resnets(decoder.mid_block.resnets)
    for up in decoder.up_blocks:
        resnets(up.resnets)
        if up.upsamplers is not None:
            u = up.upsamplers[0]
            if u.mode == "upsample3d":
                out.append((u.time_conv.in_channels, h, w))
            h, w = 2 * h, 2 * w
    out.append((decoder.conv_out.in_channels, h, w))
    return out


def packed(shapes: list[tuple[int, int, int]], item: int) -> tuple[list[list[tuple[int, int]]], int, int]:
    """Where each convolution's kept frames are in a session's pages, a frame (page, byte) each; a page's bytes,
    the biggest frame's; and the pages.  The frames packed biggest first into the first page with room: a page
    as big as the whole state would be bigger than a chunk of the arena, which is whole pages of the generator's
    KV."""
    size = lambda c, h, w: -(-(c * h * w * item) // ALIGN) * ALIGN  # noqa: E731
    page = max(size(*s) for s in shapes)
    free: list[int] = []  # bytes used of each page
    at = [[(0, 0)] * LAST for _ in shapes]
    for n, k, f in sorted(((size(*s), k, f) for k, s in enumerate(shapes) for f in range(LAST)), reverse=True):
        p = next((i for i, used in enumerate(free) if used + n <= page), None)
        if p is None:
            p = len(free)
            free.append(0)
        at[k][f] = (p, free[p])
        free[p] += n
    return at, page, len(free)


class VideoDecoder(Stepper):
    """Wan's VAE over its sessions' blocks of latents, a block a step: a window of one element, its frames out."""

    def __init__(
        self,
        base: str = BASE,
        dtype: torch.dtype | None = None,
        name: str = "wan_vae",
        frames_per_call: int | None = None,
        own_worker: bool = False,
        **shape,
    ):
        from diffusers import AutoencoderKLWan

        self.path = loader.resolve(base) / "vae"
        cfg = json.loads((self.path / "config.json").read_text())
        self.mean, self.std = cfg["latents_mean"], cfg["latents_std"]
        self.temporal = 2 ** sum(cfg["temperal_downsample"])
        self.block = Wan.load(loader.resolve(base), **shape).block_shape()
        spatial = 2 ** (len(cfg["dim_mult"]) - 1)
        self.height, self.width = self.block[2] * spatial, self.block[3] * spatial  # a frame's, in pixels
        self.dtype = dtype
        with torch.device("meta"):
            skeleton = AutoencoderKLWan.from_config(AutoencoderKLWan.load_config(self.path)).decoder
        self.kept = kept(skeleton, *self.block[2:])
        self.at, page, n = packed(self.kept, (dtype or torch.bfloat16).itemsize)
        # Latent frames one call decodes, of all its rows: what a video's block is by default, the activations of
        # which the device has room for beside the generator's.
        self.most = frames_per_call or self.block[1]
        # On the generator's worker by default: both are bound by the device's arithmetic, so beside the
        # generator a block decodes no sooner in all (what each takes on the one device adds up) and a block's
        # frames come later, the decode stretched over the next block's generation; one after the other, what the
        # door counts of a worker is what the device takes.  A worker of its own (`own_worker`) is for a decoder
        # on a device of its own.  Its steps hold their sessions' pages of state; the page of latents each reads
        # it only reads, and one freed under a step (an abort) is read for a video gone.
        self.manifest = Manifest(name=name, stride=1, state_pages=(page, n), own_worker=own_worker)

    def frames(self, block: int) -> int:
        """Frames block `block` of a video decodes to."""
        return FRAMES_PER_BLOCK * self.temporal - (self.temporal - 1 if block == 0 else 0)

    def bind(self, b: Binding) -> None:
        from diffusers import AutoencoderKLWan

        self.device, self.binding = b.device, b
        if self.dtype is None:
            self.dtype = torch.float32 if b.device.type == "cpu" else torch.bfloat16
        self.at, need, n = packed(self.kept, self.dtype.itemsize)
        if need > b.state_page_bytes or n > self.manifest.state_pages[1]:
            raise ValueError(f"{self.manifest.name} keeps {need} bytes a session in {self.dtype}; pass that dtype")
        vae = AutoencoderKLWan.from_pretrained(self.path, torch_dtype=self.dtype).eval()
        self.dec, self.post = vae.decoder, vae.post_quant_conv
        # cuDNN's convolutions run channels-last: weights and frames laid out so, none is converted at a call.
        for m in self.dec.modules():
            if isinstance(m, nn.Conv3d):
                m.weight.data = m.weight.data.contiguous(memory_format=LAID)
            elif isinstance(m, nn.Conv2d):
                m.weight.data = m.weight.data.contiguous(memory_format=torch.channels_last)
        self.run = adopt(nn.ModuleList([self.dec, self.post]), b.arena)
        self.normed = select("normed_channels", b.device)
        # The latent is undone as the vendor's wrapper does it, in the VAE's dtype: divided by the reciprocal of
        # the deviation, the mean added.
        shape = (1, -1, 1, 1, 1)
        self.scale = (1.0 / torch.tensor(self.std, dtype=self.dtype, device=b.device)).view(shape)
        self.shift = torch.tensor(self.mean, dtype=self.dtype, device=b.device).view(shape)
        self.latents = None
        self.pages = b.arena.pages(b.state_class, (b.state_page_bytes,), torch.uint8)

    def state(self, pages: list[int]) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        """A session's pages, and its views (`views`)."""
        ppc = self.pages.shape[1]
        raws = [self.pages[p // ppc, p % ppc] for p in pages]
        return raws, self.views(raws)

    def views(self, raws: list[torch.Tensor]) -> list[list[torch.Tensor]]:
        """Each convolution's kept frames in a session's pages, [C, H, W] each, laid out as its input's are."""
        n = lambda c, h, w: c * h * w * self.dtype.itemsize  # noqa: E731
        return [
            [raws[p][at : at + n(c, h, w)].view(self.dtype).view(h, w, c).permute(2, 0, 1) for p, at in frames]
            for (c, h, w), frames in zip(self.kept, self.at)
        ]

    # The decode, over rows of frames [B, C, T, H, W] channels-last; `kept` each row's views of its state, `k`
    # the convolution reached.

    def _staged(self, kept: list, k: int, b: int, c: int, t: int, h: int, w: int) -> torch.Tensor:
        """A convolution's input: each row's kept frames, then room for its new ones."""
        x = torch.empty(b, c, LAST + t, h, w, device=self.device, dtype=self.dtype, memory_format=LAID)
        for r, views in enumerate(kept):
            for f, frame in enumerate(views[k]):
                x[r, :, f].copy_(frame)
        return x

    def _conv(self, conv: nn.Conv3d, x: torch.Tensor, kept: list, k: int, spatial: int) -> torch.Tensor:
        # cuDNN may lay out an output of one frame and one row as it likes; every pass after reads channels-last
        out = F.conv3d(x, conv.weight, conv.bias, padding=(0, spatial, spatial)).contiguous(memory_format=LAID)
        for r, views in enumerate(kept):
            for f, frame in enumerate(views[k]):
                frame.copy_(x[r, :, f - LAST])
        return out

    def _normed_conv(self, norm, conv, x: torch.Tensor, kept: list, k: int) -> torch.Tensor:
        """A norm, its SiLU, and the causal convolution after it."""
        b, c, t, h, w = x.shape
        y = self._staged(kept, k, b, c, t, h, w)
        self.normed(x, norm.gamma.view(-1), norm.scale, True, y[:, :, LAST:])
        return self._conv(conv, y, kept, k, conv.kernel_size[1] // 2)

    def _resnet(self, res, x: torch.Tensor, kept: list, k: int) -> torch.Tensor:
        s = res.conv_shortcut
        h = x if isinstance(s, nn.Identity) else F.conv3d(x, s.weight, s.bias).contiguous(memory_format=LAID)
        y = self._normed_conv(res.norm1, res.conv1, x, kept, k)
        y = self._normed_conv(res.norm2, res.conv2, y, kept, k + 1)
        return y.add_(h)

    def _attend(self, a, x: torch.Tensor) -> torch.Tensor:
        """One head over each frame's positions."""
        b, c, t, h, w = x.shape
        y = torch.empty_like(x)
        self.normed(x, a.norm.gamma.view(-1), a.norm.scale, False, y)
        qkv = F.linear(y.permute(0, 2, 3, 4, 1).reshape(-1, c), a.to_qkv.weight.view(3 * c, c), a.to_qkv.bias)
        q, k, v = qkv.view(b * t, 1, h * w, 3 * c).chunk(3, dim=-1)
        o = F.scaled_dot_product_attention(q, k, v)
        o = F.linear(o.reshape(-1, c), a.proj.weight.view(c, c), a.proj.bias)
        return (x + o.view(b, t, h, w, c).permute(0, 4, 1, 2, 3)).contiguous(memory_format=LAID)

    def _resample(self, u, x: torch.Tensor, kept: list, k: int, first: bool) -> torch.Tensor:
        b, c, t, h, w = x.shape
        if u.mode == "upsample3d" and not first:  # a video's first frame is not doubled, and keeps nothing
            y = self._staged(kept, k, b, c, t, h, w)
            y[:, :, LAST:].copy_(x)
            y = self._conv(u.time_conv, y, kept, k, 0)
            # [B, 2C, T] -> [B, C, 2T]: frame 2i is the first C channels of frame i, frame 2i + 1 the rest
            y = y.permute(0, 2, 3, 4, 1).view(b, t, h, w, 2, c).permute(0, 1, 4, 2, 3, 5).contiguous()
            x, t = y.view(b, 2 * t, h, w, c).permute(0, 4, 1, 2, 3), 2 * t
        f = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        f = u.resample[1](F.interpolate(f, scale_factor=2.0, mode="nearest-exact"))
        return f.view(b, t, *f.shape[1:]).permute(0, 2, 1, 3, 4).contiguous(memory_format=LAID)

    def decode(self, x: torch.Tensor, kept: list, first: bool) -> torch.Tensor:
        """Latent frames [B, z, T, h, w] (after post_quant_conv), each row with its kept frames: its picture's frames
        [B, 3, T', H, W] channels-last.  `first`: the rows' first latent frame, alone."""
        d, k = self.dec, 0
        y = self._staged(kept, k, *x.shape)
        y[:, :, LAST:].copy_(x)
        x = self._conv(d.conv_in, y, kept, k, d.conv_in.kernel_size[1] // 2)
        k += 1
        x = self._resnet(d.mid_block.resnets[0], x, kept, k)
        k += 2
        for a, r in zip(d.mid_block.attentions, d.mid_block.resnets[1:]):
            x = self._resnet(r, self._attend(a, x), kept, k)
            k += 2
        for up in d.up_blocks:
            for r in up.resnets:
                x = self._resnet(r, x, kept, k)
                k += 2
            if up.upsamplers is not None:
                u = up.upsamplers[0]
                x = self._resample(u, x, kept, k, first)
                k += u.mode == "upsample3d"
        x = self._normed_conv(d.norm_out, d.conv_out, x, kept, k)
        assert k + 1 == len(self.kept)
        return x

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        rows = [r for r in steps if r.elements]  # the last step of a closed stream has none: all was sent
        frames: dict[int, list] = {i: [] for i in range(len(rows))}
        if rows:
            if self.latents is None:
                cls = rows[0].elements[-1][2][1]
                self.latents = self.binding.arena.pages(cls, self.block, self.dtype)
            ppc = self.latents.shape[1]
            pages = [r.elements[-1][2][2][0] for r in rows]
            z = torch.stack([self.latents[p // ppc, p % ppc] for p in pages])
            z = F.conv3d(z / self.scale + self.shift, self.post.weight, self.post.bias)
            kept = []
            for r in rows:
                raws, views = self.state(r.state)
                if r.from_pos == 0:  # a video's first block: nothing before it
                    for raw in raws:
                        raw.zero_()
                kept.append(views)
            # A video's first latent frame decodes alone; then the rest, a call no more than `most` of them.
            new = [i for i, r in enumerate(rows) if r.from_pos == 0]
            if new:
                self._out(frames, new, self.decode(z[new, :, :1], [kept[i] for i in new], True))
            n = z.shape[2]
            for start in (1, 0):
                group = [i for i, r in enumerate(rows) if (r.from_pos == 0) == (start == 1)]
                if not group or start == n:
                    continue
                t = min(n - start, max(1, self.most // len(group)))
                per = max(1, self.most // t)
                for j in range(0, len(group), per):
                    some = group[j : j + per]
                    for s in range(start, n, t):
                        x = z[some, :, s : s + t]
                        self._out(frames, some, self.decode(x, [kept[i] for i in some], False))
        outs, i = [], 0
        for r in steps:
            if not r.elements:
                outs.append([])
                continue
            rgb = torch.cat(frames[i], 0) if len(frames[i]) > 1 else frames[i][0]
            outs.append([(("bytes", rgb.cpu().numpy().tobytes()), 1)])
            i += 1
        return outs

    def _out(self, frames: dict, rows: list[int], video: torch.Tensor) -> None:
        """[B, 3, T, H, W] in [-1, 1] -> each row's [T, H, W, 3] bytes, as the vendor writes its mp4; channels-last,
        a row's frames are already laid out so."""
        rgb = (255.0 * (video.float().clamp(-1, 1) * 0.5 + 0.5)).to(torch.uint8).permute(0, 2, 3, 4, 1)
        for r, row in zip(rows, rgb):
            frames[r].append(row)
