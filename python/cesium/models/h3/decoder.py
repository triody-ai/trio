"""The decoder: the VAEs' decoders, a session's latent page in and its mp4 out a clip at a time; the video VAE's
blocks on cesium's kernels, and its clips decoded a row of tiles at a time."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ... import video
from ...group import Group
from ...kernels import select
from ...stepper import Binding, Manifest, Stepper
from ...video import Behind
from .. import loader
from ..snac import adopt
from .constants import FPS, PIXEL_MEAN, PIXEL_STD, ROWS, STEREO
from .geometry import Canvas, Geometry


@dataclass
class Clips:
    """A session's video as it is decoded, a clip a step: its latents, the frames the clip before left to blend
    into, the frames made so far, and the mp4 being written of them."""

    canvas: Canvas
    z: torch.Tensor  # [1, C, frames (padded to whole clips), h, w], the VAE's dtype
    overlap: torch.Tensor | None = None
    made: int = 0
    sound: torch.Tensor | None = None  # [2, samples], the writer's
    writer: object = None
    writes: bool = False  # this device decodes the sound and writes the mp4


class Decoder(Stepper):
    """The VAEs' decoders, diffusers' modules moved into the arena (their encoders dropped): a session's latent
    page in, its mp4 out a clip at a time.  The latents are a position a clip (`Canvas.clips`); each step decodes
    the next clip, blends it into the one before as diffusers' `_decode` does, and hands on the bytes of the mp4
    it completed: the first carry the sound, whole, and the last close the file.  On a group of devices, split by
    tiles, each clip's tiles are shared out over it (`tiled`) and the leader writes the mp4; split by rows, each
    video is a device's own, from its first clip to its last, which writes it."""

    def __init__(
        self,
        model: str,
        canvas: Canvas,
        dtype: torch.dtype = torch.bfloat16,
        name: str = "decoder",
        largest: Canvas | None = None,
        split: str = "tiles",
    ):
        """`canvas` and `largest` as H3's: a session names its canvas in its cond, [frames, height, width], or
        takes `canvas`.  `split`: how a group of devices shares the work, "tiles" or "rows"."""
        self.path = loader.resolve(model)
        self.geometry = Geometry.load(self.path)
        self.canvas, self.largest = canvas, largest or canvas
        self.dtype = dtype
        if split not in ("tiles", "rows"):
            raise ValueError(f"a decoder splits by tiles or by rows, not {split!r}")
        self.split = split
        side = 1 if split == "tiles" else ROWS  # a clip a step, a token to the scheduler
        self.manifest = Manifest(name=name, stride=1, max_num_batched_tokens=side, max_batch_size=side, parallel=split)

    def bind(self, b: Binding) -> None:
        from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio

        self.device = b.device
        self.arena = b.arena
        self.group = b.group
        self.vae = AutoencoderKLMiniMaxH3.from_pretrained(self.path / "vae", torch_dtype=self.dtype).eval()
        self.audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(
            self.path / "audio_vae", torch_dtype=self.dtype
        ).eval()
        del self.vae.encoder, self.vae.quant_conv, self.audio_vae.encoder  # the conditioner's
        self.runs = [adopt(self.vae, b.arena), adopt(self.audio_vae, b.arena)]
        tiled(self.vae, b.group if self.split == "tiles" else Group())
        fuse(self.vae, b.device)
        self.views: dict[int, torch.Tensor] = {}  # page class -> its pages, as latents
        self.owners: dict[tuple[int, int], int] = {}  # split by rows, (session, node) -> the device it is decoded on
        self.videos: dict[tuple[int, int], Clips] = {}  # (session, node) -> its video, until its last clip
        self.warm()

    @torch.inference_mode()
    def warm(self) -> None:
        """A video of zeros decoded and written, every clip and tile of it: the kernels are chosen for every tile's
        shape now, and the encoder opened, not under the first video (whose decoder took 3.79 s, the ones after it
        3.2)."""
        writes = self.group.leader or self.split == "rows"
        video = self.start(torch.zeros(self.canvas.page_floats, device=self.device), self.canvas, writes)
        for i in range(self.canvas.clips):
            frames = self.clip(video, i)
            if frames is not None:  # the writer's
                self.write(video, frames, i)

    def latents(self, element) -> torch.Tensor:
        """The page an element carries, as float32 latents on this device."""
        _, _, (_, cls, (page,)) = element
        if cls not in self.views:
            self.views[cls] = self.arena.pages(cls, (self.largest.page_floats,), torch.float32)
        view = self.views[cls]  # the transformer's arena, perhaps another GPU
        return view[page // view.shape[1], page % view.shape[1]].to(self.device)

    def stats(self, vae) -> tuple[torch.Tensor, torch.Tensor]:
        """The mean and std a VAE's latents were normalized by, per channel."""
        return tuple(torch.tensor(vae.config[k], device=self.device) for k in ("latents_mean", "latents_std"))

    @torch.inference_mode()
    def start(self, page: torch.Tensor, cv: Canvas, writes: bool) -> Clips:
        """A session's video before its first clip: its latents denormalized (diffusers' MiniMaxH3AfterDenoiseStep)
        and padded to whole clips as `_decode` pads them; where it `writes`, its sound decoded, whole, and its mp4
        opened."""
        video_rows, audio_rows = cv.split(page)
        mean, std = self.stats(self.vae)
        z = cv.unpatchify(video_rows)[None] * std.view(-1, 1, 1, 1) + mean.view(-1, 1, 1, 1)
        z = z.to(next(self.vae.post_quant_conv.parameters()).dtype)
        pad = (-(z.shape[2] + self.vae.config.token_drop)) % self.vae.tokens_chunk_size
        if pad:
            z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad, 1, 1)], dim=2)
        video = Clips(cv, z, writes=writes)
        if writes:
            mean, std = self.stats(self.audio_vae)
            a = audio_rows.view(STEREO, cv.audio_latents, cv.audio_channels).transpose(1, 2)  # a batch item a channel
            video.sound = self.audio_vae.decode(a * std.view(-1, 1) + mean.view(-1, 1), return_dict=False)[0].float()[
                :, 0
            ]
            video.writer = Behind(self.open(cv, video.sound))  # x264 a clip behind, beside the next decode
        return video

    @torch.inference_mode()
    def decode(self, page: torch.Tensor, cv: Canvas) -> tuple[torch.Tensor, torch.Tensor]:
        """A latent page as frames [F, H, W, 3] (uint8 RGB) and sound [2, samples] (float32), every clip, no mp4:
        on the leader, what the client's mp4 is made of."""
        video = self.start(page, cv, self.group.leader)
        return torch.cat([self.clip(video, i) for i in range(cv.clips)]), video.sound

    def open(self, cv: Canvas, sound: torch.Tensor):
        """The mp4 a video is written into, its sound in it: a keyframe a clip, so a fragment can end on each."""
        return video.Writer(
            cv.width,
            cv.height,
            FPS,
            sound.clamp(-1, 1).cpu().numpy(),
            self.audio_vae.config.sampling_rate,
            gop=self.vae.tokens_chunk_size * self.vae.temporal_compression_ratio,
        )

    @torch.inference_mode()
    def clip(self, video: Clips, i: int) -> torch.Tensor | None:
        """Clip i of a video decoded and blended into the one before: the frames it finished [f, H, W, 3] (uint8
        RGB), where the video is written; None elsewhere.  `_decode`, a clip at a time: a clip's frames are final but for the
        overlap the next one blends into, and the last clip's take that overlap too."""
        vae, cv = self.vae, video.canvas
        n = vae.tokens_chunk_size
        frames_a_chunk = n * vae.temporal_compression_ratio
        clip = vae._decode_clip(video.z[:, :, i * n : i * n + n + vae.token_overlap])
        done = []
        for j in range(int(vae.config.token_drop > 0) + 1):
            chunk = clip[:, :, j * frames_a_chunk : (j + 1) * frames_a_chunk][:, :, vae.frame_pre_padding :]
            if j == 0:
                if video.overlap is not None:
                    chunk = vae._blend(video.overlap, chunk, vae.frame_overlap, dim=-3)
                done.append(chunk)
            else:
                video.overlap = chunk
        last = i + 1 == cv.clips
        if last and video.overlap is not None:
            done.append(video.overlap)
        pixels = torch.cat(done, dim=2)[0][:, : cv.frames - video.made].float()  # [3, f, H, W]; past the end, padding
        video.made += pixels.shape[1]
        if not video.writes:
            return None
        mean_px, std_px = (torch.tensor(v, device=self.device).view(-1, 1, 1, 1) for v in (PIXEL_MEAN, PIXEL_STD))
        return ((pixels * std_px + mean_px).clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 3, 0)

    @staticmethod
    def write(video: Clips, frames: torch.Tensor, i: int) -> bytes:
        """A clip's frames into the video's mp4, behind the decode: copied to pinned host memory without waiting, and
        written on the video's own thread once the copy is done, while the next clip decodes.  The bytes the clip
        before completed; after the last clip, the rest."""
        if frames.is_cuda:
            host = torch.empty(frames.shape, dtype=frames.dtype, pin_memory=True).copy_(frames, non_blocking=True)
            copied = torch.cuda.Event()
            copied.record()
            data = video.writer.frames(lambda: (copied.synchronize(), host.numpy())[1])
        else:
            data = video.writer.frames(frames.numpy())
        return data + video.writer.close() if i + 1 == video.canvas.clips else data

    def end(self, session: int) -> None:
        for d in (self.videos, self.owners):
            for key in [k for k in d if k[0] == session]:
                del d[key]

    def step(self, steps: list) -> list | None:
        if self.split == "rows":
            return self.step_rows(steps)
        g = self.group
        outs = []
        for r in steps:
            key = r.session, r.node
            if key not in self.videos:
                self.videos[key] = self.start(g.broadcast(self.page(r)), self.cv(r), g.leader)
            video = self.videos[key]
            frames = self.clip(video, r.from_pos)
            if r.from_pos + 1 == video.canvas.clips:
                del self.videos[key]
            outs.append([(("bytes", self.write(video, frames, r.from_pos)), 1)] if g.leader else None)
        return outs if g.leader else None

    def step_rows(self, steps: list) -> list | None:
        """Split by rows: each video a device's own, the least busy one's at its first clip, which every device
        works out alike.  The leader sends a video's page at its first clip; each device decodes and writes the
        clips of its own videos, and the leader gathers what they wrote."""
        g = self.group
        for r in steps:
            key = r.session, r.node
            if key not in self.owners:
                busy = [sum(1 for o in self.owners.values() if o == k) for k in range(g.size)]
                self.owners[key] = min(range(g.size), key=lambda k: (busy[k], k))
                page = g.broadcast(self.page(r))
                if self.owners[key] == g.rank:
                    self.videos[key] = self.start(page, self.cv(r), True)
        wrote = []
        for r in steps:
            key = r.session, r.node
            data = b""
            if self.owners[key] == g.rank:
                video = self.videos[key]
                data = self.write(video, self.clip(video, r.from_pos), r.from_pos)
                if r.from_pos + 1 == video.canvas.clips:
                    del self.videos[key]
            wrote.append(data)
        # What every device wrote of every step (only a step's own device wrote any), gathered on the leader: the
        # lengths first, then the bytes, a device's after the one before's.
        lengths = g.gather(torch.tensor([[len(d) for d in wrote]], device=self.device), [1] * g.size)
        blob = b"".join(wrote)
        mine = (
            torch.frombuffer(bytearray(blob), dtype=torch.uint8).to(self.device)
            if blob
            else torch.empty(0, dtype=torch.uint8, device=self.device)
        )
        totals = lengths.sum(1).tolist() if g.leader else [0] * g.size
        everything = g.gather(mine, totals)
        for r in steps:
            if r.from_pos + 1 == self.cv(r).clips:
                del self.owners[r.session, r.node]
        if not g.leader:
            return None
        lengths, data = lengths.tolist(), everything.cpu().numpy().tobytes()
        at = [sum(totals[:k]) for k in range(g.size)]
        return [
            [
                (
                    (
                        "bytes",
                        b"".join(
                            data[at[k] + sum(lengths[k][:j]) : at[k] + sum(lengths[k][: j + 1])] for k in range(g.size)
                        ),
                    ),
                    1,
                )
            ]
            for j in range(len(steps))
        ]

    def cv(self, r) -> Canvas:
        return self.geometry.canvas(*r.cond[1]) if r.cond else self.canvas

    def page(self, r) -> torch.Tensor:
        """A step's latent page, as the leader reads it; elsewhere a place to receive it."""
        cv = self.cv(r)
        if self.group.leader:
            (element,) = r.elements
            return self.latents(element)[: cv.page_floats]
        return torch.empty(cv.page_floats, dtype=torch.float32, device=self.device)


class FusedAttention:
    """The video VAE's attention (MiniMaxH3VideoAttnProcessor) on cesium's kernels: q, k and v one projection, then
    `qkv_heads`, the DiT's pass that RMS-norms q and k over each head and rotates their first channels, in one read
    and one write.  It rounds where diffusers' processor does (the norms in float32, rounded to the projections'
    dtype; the rotation's products and sums in it), so the frames are the ones it makes; what it saves is the
    float32 copies and the concatenations around them, half a clip's decode on a B200."""

    def __init__(self, attn, device: torch.device):
        a = attn
        self.w = torch.cat([a.to_q.weight, a.to_k.weight, a.to_v.weight])
        self.b = torch.cat([a.to_q.bias, a.to_k.bias, a.to_v.bias])
        self.ones = torch.ones(a.dim_head, dtype=torch.float32, device=self.w.device)
        self.eps = a.norm_q.eps
        self.heads, self.d = a.heads, a.dim_head
        self.qkv_heads = select("qkv_heads", device)

    def __call__(self, attn, hidden_states: torch.Tensor, rotary_emb=None) -> torch.Tensor:
        from torch.nn.attention import sdpa_kernel

        from ...kernels.reference import SDPA

        b, s, _ = hidden_states.shape
        qkv = F.linear(hidden_states, self.w, self.b).view(b * s, -1)
        rope = None
        if rotary_emb is not None:  # [b, s, 1, 2 r]: the angles twice over; the pass takes them once, in the dtype
            r = rotary_emb[0].shape[-1] // 2
            rope = tuple(x[:, :, 0, :r].reshape(b * s, r).to(qkv.dtype) for x in rotary_emb)
        q, k, v = (
            x[0].view(b, s, self.heads, self.d).transpose(1, 2)
            for x in self.qkv_heads(qkv, self.ones, self.ones, self.eps, rope, 1)
        )
        with sdpa_kernel(SDPA, set_priority=True):
            o = F.scaled_dot_product_attention(q, k, v)
        return attn.to_out[0](o.transpose(1, 2).reshape(b, s, self.heads * self.d))


def fuse(vae, device: torch.device) -> None:
    """Every block of the video VAE's decoder on cesium's kernels: its attention on `FusedAttention`, and the rest
    of it (MiniMaxH3VideoTransformerBlock.forward) on the RMS norm and SwiGLU passes, each residual update one
    pass (`scaled_add`).  The residual stream, the norms and the scales stay in float32, as diffusers keeps them.
    (Its GEMMs in MXFP8 were measured and not kept: slower at its shapes, and 32 dB from bfloat16's frames.)"""
    rms_norm, silu_mul, scaled_add = (select(op, device) for op in ("rms_norm", "silu_mul", "scaled_add"))
    for block in vae.decoder.transformer_blocks:
        block.attn.set_processor(FusedAttention(block.attn, device))
        block.forward = _block(block, rms_norm, silu_mul, scaled_add)


def _block(block, rms_norm, silu_mul, scaled_add):
    proj, out, dtype = block.ff.net[0].proj, block.ff.net[2], block.attn.to_q.weight.dtype

    def forward(hidden_states: torch.Tensor, rotary_emb=None) -> torch.Tensor:
        h = scaled_add(
            hidden_states,
            block.attn(rms_norm(hidden_states, block.norm1.weight, block.norm1.eps).to(dtype), rotary_emb),
            block.scale1,
        )
        value, gate = F.linear(
            rms_norm(h, block.norm2.weight, block.norm2.eps).to(dtype), proj.weight, proj.bias
        ).chunk(2, dim=-1)
        return scaled_add(h, out(silu_mul(gate, value)), block.scale2)

    return forward


def tiled(vae, group: Group) -> None:
    """The video VAE's clip decode a row of tiles at a time: diffusers' tile layout and blending, but a row's tiles
    go through the decoder together, as one batch (at 1344x768, 4 rows of 7 tiles of 1,285 tokens each: 4 passes
    of its 36 layers in place of 28).  A tile is decoded in the same batch whatever the group, so the frames are
    the ones one device makes.  On a group of devices each decodes every size-th row and every device gets them
    all back; a clip of fewer rows than devices is decoded whole on each."""

    def batch(tiles: list[torch.Tensor]) -> torch.Tensor:
        return vae.decoder(vae.post_quant_conv(torch.cat(tiles)))

    def decode_clip(z: torch.Tensor) -> torch.Tensor:
        if not vae.use_tiling:
            return vae.decoder(vae.post_quant_conv(z))
        r = vae.spatial_compression_ratio
        ys, heights, y_overlaps = vae._split_tiles(
            z.shape[-2] * r, vae.tile_sample_min_height, vae.tile_sample_min_overlap_height
        )
        xs, widths, x_overlaps = vae._split_tiles(
            z.shape[-1] * r, vae.tile_sample_min_width, vae.tile_sample_min_overlap_width
        )
        rows = [
            [z[..., y // r : (y + h) // r, x // r : (x + w) // r] for x, w in zip(xs, widths)]
            for y, h in zip(ys, heights)
        ]
        if group.size == 1 or len(rows) < group.size:
            decoded = [batch(row) for row in rows]
        else:
            mine = torch.cat([batch(row) for row in rows[group.rank :: group.size]])
            counts = [len(xs) * len(rows[i :: group.size]) for i in range(group.size)]
            every = group.all_gather(mine, counts).split(len(xs))  # rank 0's rows, then rank 1's, ...
            # Row i was the (i // size)-th of rank i % size.
            first = [sum(c // len(xs) for c in counts[:i]) for i in range(group.size)]
            decoded = [every[first[i % group.size] + i // group.size] for i in range(len(rows))]
        return vae._stitch_tiles([list(row.split(1)) for row in decoded], y_overlaps, x_overlaps)

    vae._decode_clip = decode_clip
