"""MiniMax-H3: a prompt in, a video with stereo sound out, as three steppers.

    encoder  Qwen3-VL-32B cut after layer 50: the prompt, tokenized verbatim, in; the hidden state there out,
             a page per position.  An autoregressive node asked for no tokens.
    h3       the transformer: 50 blocks of full self-attention over one packed sequence [text | audio | video],
             which denoises the video and the audio together, each down its own sigma grid.  A denoising node
             that reads the encoder's pages; a request's latents, video and audio, are one page.  On a group of
             devices each takes a run of the rows and the heads are exchanged around attention (Ulysses).
    decoder  both VAEs: that page in, an mp4 out (frames at 24 fps, 32 kHz stereo).

Two things are ported from diffusers as they are, not rewritten: where every row sits in the rotary
positions (`positions`), and the sampler (`sigmas`, `euler`).  The checkpoint is guidance-distilled:
one forward a step, no negative prompt.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from .. import video
from ..arena import weight_bytes
from ..batch import ArBatch
from ..group import Group
from ..kernels import select
from ..stepper import Binding, Manifest, Stepper
from . import loader
from .llama import Llama
from .snac import adopt

#: H3 reads the text encoder's hidden state after this many layers: not the last one, which is post-norm.
ENCODER_LAYER = 50
FPS = 24
#: Rows of the AdaLN table a row takes, by modality: a checkpoint contract.
VIDEO, TEXT, AUDIO = 0, 1, 2
MODALITIES = 3
#: Stereo, as two channel-major blocks of audio rows.
STEREO = 2
#: ImageNet's: what the video VAE's pixels are normalized by.
PIXEL_MEAN, PIXEL_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def _config(path: Path, part: str) -> dict:
    return json.loads((path / part).read_text())


# ----- what one video is ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Canvas:
    """One video's geometry, and the latents and rows that follow from it and from the checkpoint."""

    frames: int
    height: int
    width: int
    latent_frames: int
    latent_height: int
    latent_width: int
    #: Video latent channels, and the transformer's (t, h, w) patch over them.
    channels: int
    patch: tuple[int, int, int]
    #: Audio latents per stereo channel, and their channels.
    audio_latents: int
    audio_channels: int

    @classmethod
    def load(cls, model: str | Path, frames: int = 124, height: int = 768, width: int = 1344) -> Canvas:
        """`frames` at 24 fps, rounded up to the 17 n + 5 the video VAE decodes; height and width in pixels."""
        path = loader.resolve(str(model))
        vae, dit, audio = (_config(path, f"{p}/config.json") for p in ("vae", "transformer", "audio_vae"))
        spatial = math.prod(vae["spatial_downsample_factors"])
        temporal = math.prod(vae["temporal_downsample_factors"])
        clip, chunk = vae["clip_length"], math.ceil(vae["clip_length"] / temporal)
        patch = tuple(dit["patch_size"])
        if height % (spatial * patch[1]) or width % (spatial * patch[2]):
            raise ValueError(f"{height}x{width} is not a multiple of {spatial * patch[1]}x{spatial * patch[2]}")
        while frames % clip != chunk:
            frames += 1
        per_second = audio["sampling_rate"] // math.prod(audio["encoder_rates"])  # 40 latents a second
        return cls(
            frames=frames,
            height=height,
            width=width,
            latent_frames=(frames - chunk) // clip * chunk + 2,
            latent_height=height // spatial,
            latent_width=width // spatial,
            channels=vae["latent_channels"],
            patch=patch,
            audio_latents=round(frames / FPS * per_second),
            audio_channels=audio["latent_channels"],
        )

    @property
    def rows_per_frame(self) -> int:
        return (self.latent_height // self.patch[1]) * (self.latent_width // self.patch[2])

    @property
    def video_rows(self) -> int:
        return self.latent_frames // self.patch[0] * self.rows_per_frame

    @property
    def audio_rows(self) -> int:
        return self.audio_latents * STEREO

    @property
    def row_width(self) -> int:
        return self.channels * math.prod(self.patch)

    @property
    def page_floats(self) -> int:
        """A request's latents: its video rows, then its audio rows, in float32."""
        return self.video_rows * self.row_width + self.audio_rows * self.audio_channels

    def split(self, page: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """A latent page [page_floats] as views of its video rows [V, row_width] and audio rows [A, audio_channels]."""
        n = self.video_rows * self.row_width
        return page[:n].view(self.video_rows, self.row_width), page[n:].view(self.audio_rows, self.audio_channels)

    def patchify(self, latents: torch.Tensor) -> torch.Tensor:
        """Video latents [C, F, H, W] as rows [V, row_width]: frame-major, then row-major (diffusers' order)."""
        pt, ph, pw = self.patch
        C, Fr, H, W = latents.shape
        x = latents.reshape(C, Fr // pt, pt, H // ph, ph, W // pw, pw).permute(1, 3, 5, 0, 2, 4, 6)
        return x.reshape(-1, self.row_width)

    def unpatchify(self, rows: torch.Tensor) -> torch.Tensor:
        """The inverse of `patchify`: rows [V, row_width] as latents [C, F, H, W]."""
        pt, ph, pw = self.patch
        Fr, H, W = self.latent_frames, self.latent_height, self.latent_width
        x = rows.reshape(Fr // pt, H // ph, W // pw, self.channels, pt, ph, pw).permute(3, 0, 4, 1, 5, 2, 6)
        return x.reshape(self.channels, Fr, H, W)


# ----- ported from diffusers: positions and the sampler -------------------------------------------------------------

#: One latent frame spans 5/3 of a rotary unit per pixel frame, in the VAE's (1, 4, 4, 4, 4) grouping; the spatial
#: axes are normalized by the latent area's square root and scaled by 32.
_FRAME_RESCALE = 5.0 / 3.0
_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)
_SPATIAL_SCALE = 32


def _spatial_grid(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    # numpy's linspace without its endpoint is not torch's: the float64 grid must be reproduced exactly.
    return torch.from_numpy(np.linspace(left, left + ratio, dim // patch, endpoint=False) * _SPATIAL_SCALE)


def positions(text: int, canvas: Canvas) -> torch.Tensor:
    """The (t, h, w) rotary coordinates [S, 3] (float64) of a t2va sequence, rows in packed order: `text` rows, the
    audio rows, the video rows.  Text sits on the time axis at its own indices and the media rows continue from
    there; audio rows have no height and are pinned to the two ends of the width grid, one end per channel.
    MiniMaxH3PrepareLayoutStep.build_packed_sequence, without keyframes."""
    c = canvas
    A, rpf = c.audio_rows, c.rows_per_frame
    S = text + A + c.video_rows
    out = torch.zeros(S, 3, dtype=torch.float64)
    out[:text, 0] = torch.arange(text, dtype=torch.float64)
    sqrt_area = np.sqrt(c.latent_height * c.latent_width)
    height = _spatial_grid(c.latent_height, c.patch[1], sqrt_area)
    width = _spatial_grid(c.latent_width, c.patch[2], sqrt_area)
    frame = torch.stack([g.reshape(-1) for g in torch.meshgrid(height, width, indexing="ij")], dim=-1)
    audio = slice(text, text + A)
    out[audio, 0] = (float(text) + torch.arange(c.audio_latents, dtype=torch.float64)).repeat(STEREO)
    out[audio, 2] = torch.cat([torch.full((c.audio_latents,), float(width[0]), dtype=torch.float64),
                               torch.full((A - c.audio_latents,), float(width[-1]), dtype=torch.float64)])
    spans = torch.tensor([_FRAME_RESCALE * _FRAMES_PER_LATENT[i % len(_FRAMES_PER_LATENT)] for i in range(c.latent_frames)],
                         dtype=torch.float64)
    times = float(text) + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])
    grid = torch.empty(c.latent_frames, rpf, 3, dtype=torch.float64)
    grid[:, :, 0] = times[:, None]
    grid[:, :, 1:] = frame[None]
    out[text + A :] = grid.reshape(-1, 3)
    return out


def sigmas(points: int, shift: float) -> torch.Tensor:
    """MiniMaxH3Scheduler's grid: `points` sigmas from 1 to 0 (the terminal 0 among them), shifted, duplicates
    collapsed.  A step runs from each sigma to the next: `points - 1` forwards, at t = 1 - sigma."""
    base = torch.linspace(1.0, 0.0, points, dtype=torch.float32)
    return torch.unique_consecutive(shift * base / (1 + (shift - 1) * base))


def euler(x: torch.Tensor, v: torch.Tensor, t: torch.Tensor, sigma: torch.Tensor, sigma_next: torch.Tensor) -> torch.Tensor:
    """One rectified-flow Euler step in float32 (MiniMaxH3Scheduler.step).  The velocity points at the data, so
    x0 = x + (1 - t) v; the step blends x and x0 by sigma_next / sigma."""
    x0 = x + (1 - t) * v
    ratio = sigma_next / sigma
    return ratio * x + (1.0 - ratio) * x0


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """diffusers' Timesteps(dim, flip_sin_to_cos=True, downscale_freq_shift=0): cos then sin, in float32."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([args.cos(), args.sin()], dim=-1)


# ----- the text encoder ----------------------------------------------------------------------------------------------


class Encoder(Llama):
    """Qwen3-VL's text decoder cut after layer 50.  It samples nothing (submit it with `max_new` 0): every prompt
    position's hidden state goes on its second output, a page each.  Only the shards that hold what it keeps are
    read: no lm_head, no vision tower, no last 14 layers."""

    use_graphs = False

    def __init__(self, model: str, dtype: torch.dtype = torch.bfloat16, layer: int = ENCODER_LAYER, **kw):
        super().__init__(str(loader.resolve(model) / "text_encoder"), name="encoder", dtype=dtype, layers=layer, **kw)
        self.manifest = replace(self.manifest, emit=self.cfg.hidden * dtype.itemsize, emit_extra=0)

    def bind(self, b: Binding) -> None:
        super().bind(b)
        self.emit_class = b.emit_class
        self.hidden = b.arena.pages(b.emit_class, (self.cfg.hidden,), self.dtype)
        self.warm(b)

    @torch.inference_mode()
    def warm(self, b: Binding) -> None:
        """A prompt through every layer, on pages borrowed for it, of each length the attention kernel tells apart
        (a token; a block of 16 query rows, of 64, of 128, its group's heads a token): the kernels compile now, not
        under the first prompt.  A 207-token prompt's first took 0.75 s, the ones after it 0.024 s."""
        group = self.cfg.heads // self.cfg.kv_heads
        for n in (1, max(2, 16 // group), 512 // group, 512 // group + 1):
            if n > min(self.cfg.max_position, self.manifest.max_tokens):  # longer prompts come a step at a time
                break
            pages = b.arena.core.alloc(b.kv_class, -(-n // self.tpp))
            row = SimpleNamespace(tokens=[0] * n, start=0, pages=pages, sample=False)
            self.residual(ArBatch.build([row], self.tpp, self.ppc, self.device))
            b.arena.core.free(b.kv_class, pages)

    @torch.inference_mode()
    def step(self, rows: list) -> list:
        if any(r.sample for r in rows):
            raise ValueError("the encoder samples nothing: give it max_new 0")
        x = self.residual(ArBatch.build(rows, self.tpp, self.ppc, self.device))
        ppc = self.hidden.shape[1]
        outs, at = [], 0
        for r in rows:
            n = len(r.tokens)
            pages = list(r.emit[:n])
            idx = torch.tensor(pages, device=self.hidden.device)  # the transformer's arena, perhaps another GPU
            self.hidden[idx // ppc, idx % ppc] = x[at : at + n].to(self.hidden.device)
            outs.append([(("pages", self.emit_class, pages), n)])
            at += n
        return outs


# ----- the transformer -----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class H3Config:
    hidden: int
    heads: int
    head_dim: int
    layers: int
    refiner_layers: int
    ffn: int
    text_dim: int
    freq_dim: int
    time_hidden: int
    time_dim: int
    rope_freq_dim: int
    rope_theta: float
    eps: float
    qk_eps: float
    final_eps: float

    @classmethod
    def load(cls, path: Path) -> H3Config:
        c = _config(path, "transformer/config.json")
        return cls(hidden=c["hidden_size"], heads=c["num_attention_heads"], head_dim=c["attention_head_dim"],
                   layers=c["num_layers"], refiner_layers=c["num_refiner_layers"], ffn=c["ffn_dim"],
                   text_dim=c["text_dim"], freq_dim=c["freq_dim"], time_hidden=c["time_embed_hidden_dim"],
                   time_dim=c["time_embed_dim"], rope_freq_dim=c["rope_freq_dim"], rope_theta=c["rope_theta"],
                   eps=c["norm_eps"], qk_eps=c["qk_norm_eps"], final_eps=c["final_norm_eps"])


class H3(Stepper):
    """The MiniMax-H3 transformer, `steps` sigma points (diffusers' num_inference_steps: the terminal 0 is one of
    them, so a request takes a forward fewer).  A request's cond is its seed, ("tokens", [seed]); its row brings
    the encoder's pages, all of them, at every step.

    On a group of devices (sequence parallel, Ulysses), every step: the leader, which holds the pages, broadcasts
    the latents and the text; each device embeds its run of the rows and carries it through the blocks, trading
    rows for heads around attention, so that each attends over every row with its share of the heads; each
    steps its own rows down the sigma grids, and the leader gathers them back into the page."""

    def __init__(self, model: str, canvas: Canvas, steps: int = 50, dtype: torch.dtype = torch.bfloat16,
                 name: str = "h3"):
        self.path = loader.resolve(model)
        self.cfg = H3Config.load(self.path)
        self.canvas = canvas
        self.dtype = dtype
        shift = {p: _config(self.path, f"{p}/scheduler_config.json")["shift"] for p in ("scheduler", "audio_scheduler")}
        self.sigmas = sigmas(steps, shift["scheduler"]), sigmas(steps, shift["audio_scheduler"])
        # The two grids step together; a shorter one (a shift that collapsed points) ends the loop, as diffusers' zip.
        forwards = min(len(s) for s in self.sigmas) - 1
        self.manifest = Manifest(name=name, steps=forwards, max_tokens=1, max_rows=1,
                                 state_pages=(canvas.page_floats * 4, 1), parallel="sequence")

    # ----- weights -----

    #: Kept in float32, as the checkpoint ships them: the patch projections, the timestep MLP and the output heads.
    FP32 = ("video_in", "audio_in", "time", "video_out", "audio_out")

    def _shapes(self) -> list[tuple[str, tuple[int, ...]]]:
        c, cv = self.cfg, self.canvas
        D, inner = c.hidden, c.heads * c.head_dim
        shapes = [
            ("video_in.w", (D, cv.row_width)), ("video_in.b", (D,)),
            ("audio_in.w", (D, cv.audio_channels)), ("audio_in.b", (D,)),
            ("context.w", (D, c.text_dim)), ("context.b", (D,)),
            ("time.w1", (c.time_hidden, c.freq_dim)), ("time.b1", (c.time_hidden,)),
            ("time.w2", (c.time_dim, c.time_hidden)), ("time.b2", (c.time_dim,)),
            ("refiner.norm", (D,)),
            ("out.norm", (D,)), ("out.ada.w", (2 * D, c.time_dim)), ("out.ada.b", (2 * D,)),
            ("video_out.w", (cv.row_width, D)), ("video_out.b", (cv.row_width,)),
            ("audio_out.w", (cv.audio_channels, D)), ("audio_out.b", (cv.audio_channels,)),
        ]
        blocks = [f"refiner.{i}" for i in range(c.refiner_layers)] + [f"{i}" for i in range(c.layers)]
        for p in blocks:
            shapes += [(f"{p}.norm1", (D,)), (f"{p}.qkv", (3 * inner, D)), (f"{p}.q_norm", (c.head_dim,)),
                       (f"{p}.k_norm", (c.head_dim,)), (f"{p}.o", (D, inner)), (f"{p}.norm2", (D,)),
                       (f"{p}.ff1", (2 * c.ffn, D)), (f"{p}.ff2", (D, c.ffn))]
        for i in range(c.layers):
            shapes += [(f"{i}.ada.w", (6 * MODALITIES * D, c.time_dim)), (f"{i}.ada.b", (6 * MODALITIES * D,))]
        return shapes

    def _dtype(self, name: str) -> torch.dtype:
        return torch.float32 if name.split(".")[0] in self.FP32 else self.dtype

    def _targets(self) -> dict[str, torch.Tensor]:
        """diffusers MiniMaxH3Transformer3DModel names -> our tensors."""
        c, w = self.cfg, self.w
        inner = c.heads * c.head_dim
        t = {
            "proj_in.weight": w["video_in.w"], "proj_in.bias": w["video_in.b"],
            "audio_proj_in.weight": w["audio_in.w"], "audio_proj_in.bias": w["audio_in.b"],
            "context_embedder.weight": w["context.w"], "context_embedder.bias": w["context.b"],
            "time_embedder.linear_1.weight": w["time.w1"], "time_embedder.linear_1.bias": w["time.b1"],
            "time_embedder.linear_2.weight": w["time.w2"], "time_embedder.linear_2.bias": w["time.b2"],
            "token_refiner.final_norm.weight": w["refiner.norm"],
            "norm_out.norm.weight": w["out.norm"], "norm_out.linear.weight": w["out.ada.w"],
            "norm_out.linear.bias": w["out.ada.b"],
            "proj_out.weight": w["video_out.w"], "proj_out.bias": w["video_out.b"],
            "audio_proj_out.weight": w["audio_out.w"], "audio_proj_out.bias": w["audio_out.b"],
        }
        blocks = {f"token_refiner.refiner_blocks.{i}.": f"refiner.{i}" for i in range(c.refiner_layers)}
        blocks |= {f"transformer_blocks.{i}.": f"{i}" for i in range(c.layers)}
        for n, p in blocks.items():
            for j, x in enumerate("qkv"):
                t[f"{n}attn.to_{x}.weight"] = w[f"{p}.qkv"][j * inner : (j + 1) * inner]
            t |= {f"{n}norm1.weight": w[f"{p}.norm1"], f"{n}norm2.weight": w[f"{p}.norm2"],
                  f"{n}attn.norm_q.weight": w[f"{p}.q_norm"], f"{n}attn.norm_k.weight": w[f"{p}.k_norm"],
                  f"{n}attn.to_out.0.weight": w[f"{p}.o"], f"{n}ff.net.0.proj.weight": w[f"{p}.ff1"],
                  f"{n}ff.net.2.weight": w[f"{p}.ff2"]}
        for i in range(c.layers):
            t |= {f"transformer_blocks.{i}.adaln_proj.linear.weight": w[f"{i}.ada.w"],
                  f"transformer_blocks.{i}.adaln_proj.linear.bias": w[f"{i}.ada.b"]}
        return t

    def bind(self, b: Binding) -> None:
        c = self.cfg
        self.device = b.device
        self.binding = b
        self.group = b.group
        if c.heads % b.group.size:
            raise ValueError(f"{c.heads} heads do not split over {b.group.size} devices")
        # A device's share of the heads attends in two parts where it halves (on four, 14 of the 56 heads in two
        # of 7), so that one part's rows travel while the other part is projected, or attends (`Group.attend`).
        self.parts = 2 if b.group.size > 1 and c.heads // b.group.size % 2 == 0 else 1
        shapes = self._shapes()
        self.run = b.arena.reserve(weight_bytes([(s, self._dtype(n)) for n, s in shapes]))
        self.w = {n: self.run.tensor(s, self._dtype(n)) for n, s in shapes}
        targets = self._targets()
        names = loader.names(self.path / "transformer")
        if names != set(targets):  # a tensor left unread is a model that is not this one
            raise ValueError(f"checkpoint lacks {sorted(set(targets) - names)[:5]}, has unknown {sorted(names - set(targets))[:5]}")
        loader.load(self.path / "transformer", targets, b.group)  # read once, on the leader
        if self.parts > 1:
            # A block's q, k and v rows in the order a step projects them, a part at a time: [part, q|k|v, device,
            # head, d], so that a part's projection is one GEMM over its rows.  The refiner's run whole.
            for i in range(c.layers):
                qkv = self.w[f"{i}.qkv"]
                parts = qkv.view(3, b.group.size, self.parts, -1, c.head_dim, c.hidden).permute(2, 0, 1, 3, 4, 5)
                qkv.copy_(parts.reshape(qkv.shape))
        # The pages are the leader's: the others get what a step needs from it.
        self.latents = b.arena.pages(b.state_class, (self.canvas.page_floats,), torch.float32) if b.group.leader else None
        self.rms_norm, self.silu_mul, self.qkv_heads, self.modulated_norm, self.gated_add = (
            select(op, b.device) for op in ("rms_norm", "silu_mul", "qkv_heads", "modulated_norm", "gated_add"))
        self.full_attention = select("full_attention", b.device)  # half of every step
        # The row of a block's AdaLN projection [time, modality] each span of the packed rows takes (text, audio,
        # video): the text and the video at the video's time, the audio at its own.
        self.spans = torch.tensor([TEXT, MODALITIES + AUDIO, VIDEO], device=b.device)
        self.sigmas = tuple(s.to(b.device) for s in self.sigmas)  # a step reads them where it runs
        # The rotary frequencies, computed as diffusers does (on the CPU, in float32), shared by the three axes.
        n = c.rope_freq_dim
        self.inv_freq = (1.0 / c.rope_theta ** (torch.arange(0, 2 * n, 2, dtype=torch.float32) / (2 * n))).to(b.device)
        self.texts: dict[int, torch.Tensor] = {}  # page class -> its pages, viewed as text rows
        self.rope_for: tuple[int, tuple[torch.Tensor, torch.Tensor]] | None = None
        self.warm()

    @torch.inference_mode()
    def warm(self) -> None:
        """A step's forward on a stand-in text, at the canvas' full size: the kernels compile, the devices of a group
        connect and the memory a step takes is held now, so the first request runs as every later one."""
        cv, zeros = self.canvas, partial(torch.zeros, device=self.device)
        self.forward(zeros(16, self.cfg.text_dim, dtype=self.dtype), zeros(cv.video_rows, cv.row_width),
                     zeros(cv.audio_rows, cv.audio_channels), zeros(()), zeros(()))

    # ----- the model, over one packed sequence -----

    def rope(self, text: int) -> tuple[torch.Tensor, torch.Tensor]:
        """cos and sin [S, 3 rope_freq_dim] of a sequence with `text` text rows; the last one's kept."""
        if self.rope_for is None or self.rope_for[0] != text:
            pos = positions(text, self.canvas).to(self.device, torch.float32)
            freqs = (pos[..., None] * self.inv_freq).flatten(1)  # (t, h, w) blocks of rope_freq_dim
            self.rope_for = text, (freqs.cos().to(self.dtype), freqs.sin().to(self.dtype))
        return self.rope_for[1]

    def attention(self, h: torch.Tensor, p: str, rope: tuple[torch.Tensor, torch.Tensor] | None = None,
                  group: Group = Group(), sizes: list[int] | None = None) -> torch.Tensor:
        """Full self-attention of block `p` over the rows h [n, hidden]; per-head RMS-normed queries and keys, and
        with `rope`, their first 2 * len(cos) channels rotated (rotate-half).  On a `group`, h is this device's run
        of the rows, `sizes` every device's: rows are traded for heads before attention and back after it, a
        part of the heads at a time."""
        c, w = self.cfg, self.w
        n = h.shape[0]
        # A part of the heads at a time (`bind` laid their rows out so): projected, then normed, rotated and laid out
        # as the devices' shares in one pass, as `group.attend` asks for it.
        qkv = w[f"{p}.qkv"].chunk(self.parts if group.size > 1 else 1)
        parts = (self.qkv_heads(F.linear(h, x), w[f"{p}.q_norm"], w[f"{p}.k_norm"], c.qk_eps, rope, group.size)
                 for x in qkv)
        o = group.attend(parts, sizes, self.full_attention)  # this device's rows, every head
        return F.linear(o.reshape(n, -1), w[f"{p}.o"])

    def ff(self, h: torch.Tensor, p: str) -> torch.Tensor:
        """SwiGLU: the projection's first half is the value, its second the gate."""
        value, gate = F.linear(h, self.w[f"{p}.ff1"]).chunk(2, dim=-1)
        return F.linear(self.silu_mul(gate, value), self.w[f"{p}.ff2"])

    def runs(self, text: int) -> list[tuple[range, range, range]]:
        """Each device's run of the rows of a sequence with `text` text rows, as its rows of each modality: text,
        audio and video, each numbered within its modality.  One device's run is the whole sequence."""
        A, V = self.canvas.audio_rows, self.canvas.video_rows
        blocks = ((0, text), (text, text + A), (text + A, text + A + V))
        out, lo = [], 0
        for n in self.group.split(text + A + V):
            hi = lo + n
            # A block before the run is empty at its end, one after it empty at 0: never a negative stop.
            out.append(tuple(range(max(a, lo) - a, max(min(b, hi), a, lo) - a) for a, b in blocks))
            lo = hi
        return out

    def forward(self, text: torch.Tensor, video: torch.Tensor, audio: torch.Tensor, t_video: torch.Tensor,
                t_audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The velocities (float32) of this device's video and audio rows (`runs`; on one device all of them,
        [V, row_width] and [A, audio_channels]): text [T, text_dim] (the encoder's hidden states), video rows
        [V, row_width] and audio rows [A, audio_channels] at times t_video and t_audio (0-d float32, 1 is clean).
        The sequence is [text | audio | video]; text rows take the video's time.  Written over contiguous spans
        of rows, so a device's run of the sequence is a run of each span."""
        c, w, g = self.cfg, self.w, self.group
        T = text.shape[0]
        runs = self.runs(T)
        tr, ar, vr = runs[g.rank]
        sizes = [len(t) + len(a) + len(v) for t, a, v in runs]
        lo = sum(sizes[: g.rank])
        nt, na = len(tr), len(ar)
        starts = nt, nt + na  # of this device's audio and video rows

        # The text refiner attends over the whole text, which is short: every device runs it and keeps its rows.
        txt = F.linear(text.to(self.dtype), w["context.w"], w["context.b"])
        for i in range(c.refiner_layers):
            p = f"refiner.{i}"
            txt = txt + self.attention(self.rms_norm(txt, w[f"{p}.norm1"], c.eps), p)
            txt = txt + self.ff(self.rms_norm(txt, w[f"{p}.norm2"], c.eps), p)
        txt = self.rms_norm(txt, w["refiner.norm"], c.final_eps)
        x = torch.cat([txt[tr.start : tr.stop],
                       F.linear(audio[ar.start : ar.stop].float(), w["audio_in.w"], w["audio_in.b"]).to(self.dtype),
                       F.linear(video[vr.start : vr.stop].float(), w["video_in.w"], w["video_in.b"]).to(self.dtype)])

        # One embedding per time: row 0 the video's (and the text's), row 1 the audio's.  The AdaLN projections take
        # its activation at float32, cast to their own precision after.
        temb = timestep_embedding(torch.stack([t_video, t_audio]), c.freq_dim)
        temb = F.linear(F.silu(F.linear(temb, w["time.w1"], w["time.b1"])), w["time.w2"], w["time.b2"])
        act = F.silu(temb).to(self.dtype)
        cos, sin = self.rope(T)
        rope = cos[lo : lo + sizes[g.rank]], sin[lo : lo + sizes[g.rank]]

        for i in range(c.layers):
            # [span, (shift, scale, gate) for attention then the MLP, hidden]
            mod = F.linear(act, w[f"{i}.ada.w"], w[f"{i}.ada.b"]).view(2 * MODALITIES, 6, c.hidden)[self.spans]
            h = self.modulated_norm(x, w[f"{i}.norm1"], c.eps, mod[:, 0], mod[:, 1], starts)
            self.gated_add(x, self.attention(h, f"{i}", rope, g, sizes), mod[:, 2], starts)
            h = self.modulated_norm(x, w[f"{i}.norm2"], c.eps, mod[:, 3], mod[:, 4], starts)
            self.gated_add(x, self.ff(h, f"{i}"), mod[:, 5], starts)

        shift, scale = F.linear(act, w["out.ada.w"], w["out.ada.b"]).chunk(2, dim=-1)
        h = self.rms_norm(x, w["out.norm"], c.final_eps)
        a = (h[nt : nt + na] * (1.0 + scale[1]) + shift[1]).float()
        v = (h[nt + na :] * (1.0 + scale[0]) + shift[0]).float()
        return F.linear(v, w["video_out.w"], w["video_out.b"]), F.linear(a, w["audio_out.w"], w["audio_out.b"])

    # ----- the step -----

    def text(self, elements: list) -> torch.Tensor:
        """The encoder's hidden states [T, text_dim], from the pages of its stream, wherever they live."""
        pages, classes = [], set()
        for _, _, (_, cls, ps) in elements:
            pages += ps
            classes.add(cls)
        (cls,) = classes
        if cls not in self.texts:
            self.texts[cls] = self.binding.arena.pages(cls, (self.cfg.text_dim,), self.dtype)
        view = self.texts[cls]
        idx = torch.tensor(pages, device=view.device)
        return view[idx // view.shape[1], idx % view.shape[1]].to(self.device)

    def noise(self, video: torch.Tensor, audio: torch.Tensor, seed: int) -> None:
        """A request's first latents, drawn as diffusers draws them from a CPU generator: the video as latents
        [C, F, H, W] then patchified, then the audio as rows."""
        cv = self.canvas
        g = torch.Generator().manual_seed(seed)
        video.copy_(cv.patchify(torch.randn(cv.channels, cv.latent_frames, cv.latent_height, cv.latent_width, generator=g)))
        audio.copy_(torch.randn(cv.audio_rows, cv.audio_channels, generator=g))

    @torch.inference_mode()
    def step(self, rows: list) -> list | None:
        g = self.group
        outs = []
        for r in rows:
            T = sum(len(ps) for _, _, (_, _, ps) in r.elements)
            if g.leader:
                ppc = self.latents.shape[1]
                page, text = self.latents[r.pages[0] // ppc, r.pages[0] % ppc], self.text(r.elements)
                if r.step == 0:
                    (_, (seed,)) = r.cond
                    self.noise(*self.canvas.split(page), seed)
            else:
                page = torch.empty(self.canvas.page_floats, dtype=torch.float32, device=self.device)
                text = torch.empty(T, self.cfg.text_dim, dtype=self.dtype, device=self.device)
            g.broadcast(page)
            g.broadcast(text)
            video, audio = self.canvas.split(page)
            (sv, sa), i = self.sigmas, r.step
            tv, ta = 1 - sv[i], 1 - sa[i]
            v_video, v_audio = self.forward(text, video, audio, tv, ta)
            # Each device steps its own rows; the leader gathers them back into the page.
            runs = self.runs(T)
            _, ar, vr = runs[g.rank]
            v = euler(video[vr.start : vr.stop], v_video, tv, sv[i], sv[i + 1])
            a = euler(audio[ar.start : ar.stop], v_audio, ta, sa[i], sa[i + 1])
            v, a = g.gather(v, [len(run[2]) for run in runs]), g.gather(a, [len(run[1]) for run in runs])
            if g.leader:
                video.copy_(v)
                audio.copy_(a)
            # The state is the output: the last step hands the page itself to the decoder.
            last = r.step + 1 == r.steps
            outs.append([(("pages", self.binding.state_class, list(r.pages)), 1)] if last else None)
        return outs if g.leader else None


# ----- the decoder ---------------------------------------------------------------------------------------------------


class Decoder(Stepper):
    """Both VAEs, diffusers' modules moved into the arena: a latent page in, an mp4 out.  On a group of devices the
    video VAE's tiles are shared out over it (`tiles_over`); the leader writes the mp4."""

    def __init__(self, model: str, canvas: Canvas, dtype: torch.dtype = torch.bfloat16, name: str = "decoder"):
        self.path = loader.resolve(model)
        self.canvas = canvas
        self.dtype = dtype
        self.manifest = Manifest(name=name, stride=1, max_tokens=1, max_rows=1, parallel="tiles")

    def bind(self, b: Binding) -> None:
        from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio

        self.device = b.device
        self.arena = b.arena
        self.group = b.group
        self.vae = AutoencoderKLMiniMaxH3.from_pretrained(self.path / "vae", torch_dtype=self.dtype).eval()
        self.audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(self.path / "audio_vae", torch_dtype=self.dtype).eval()
        self.runs = [adopt(self.vae, b.arena), adopt(self.audio_vae, b.arena)]
        tiles_over(self.vae, b.group)
        self.views: dict[int, torch.Tensor] = {}  # page class -> its pages, as latents
        self.warm()

    @torch.inference_mode()
    def warm(self) -> None:
        """A video of zeros decoded and written, every tile of it: the kernels are chosen for every tile's shape now,
        and the encoder opened, not under the first video (whose decoder took 3.79 s, the ones after it 3.2)."""
        decoded = self.decode(torch.zeros(self.canvas.page_floats, device=self.device))
        if decoded is not None:
            self.write(*decoded)

    def latents(self, element) -> torch.Tensor:
        """The page an element carries, as float32 latents on this device."""
        _, _, (_, cls, (page,)) = element
        if cls not in self.views:
            self.views[cls] = self.arena.pages(cls, (self.canvas.page_floats,), torch.float32)
        view = self.views[cls]  # the transformer's arena, perhaps another GPU
        return view[page // view.shape[1], page % view.shape[1]].to(self.device)

    @torch.inference_mode()
    def decode(self, page: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
        """A latent page as frames [F, H, W, 3] (uint8 RGB) and sound [2, samples] (float32), on this device:
        diffusers' MiniMaxH3AfterDenoiseStep, then its video and audio decode steps.  On a group every device
        decodes its share of the video's tiles; the leader alone makes the frames and the sound, None elsewhere."""
        cv = self.canvas
        video_rows, audio_rows = cv.split(page)
        mean, std = self.stats(self.vae)
        z = cv.unpatchify(video_rows)[None] * std.view(-1, 1, 1, 1) + mean.view(-1, 1, 1, 1)
        pixels = self.vae.decode(z, return_dict=False)[0][0].float()  # [3, F, H, W], ImageNet-normalized
        if not self.group.leader:
            return None
        mean_px, std_px = (torch.tensor(v, device=self.device).view(-1, 1, 1, 1) for v in (PIXEL_MEAN, PIXEL_STD))
        pixels = (pixels * std_px + mean_px).clamp(0, 1)
        frames = (pixels * 255).round().to(torch.uint8).permute(1, 2, 3, 0)
        mean, std = self.stats(self.audio_vae)
        a = audio_rows.view(STEREO, cv.audio_latents, cv.audio_channels).transpose(1, 2)  # a batch item a channel
        sound = self.audio_vae.decode(a * std.view(-1, 1) + mean.view(-1, 1), return_dict=False)[0]
        return frames, sound.float()[:, 0]

    def stats(self, vae) -> tuple[torch.Tensor, torch.Tensor]:
        """The mean and std a VAE's latents were normalized by, per channel."""
        return tuple(torch.tensor(vae.config[k], device=self.device) for k in ("latents_mean", "latents_std"))

    def write(self, frames: torch.Tensor, sound: torch.Tensor) -> bytes:
        """The video as the client gets it: an mp4."""
        return video.encode(frames.cpu().numpy(), FPS, sound.clamp(-1, 1).cpu().numpy(),
                            self.audio_vae.config.sampling_rate)

    def step(self, rows: list) -> list | None:
        g = self.group
        outs = []
        for r in rows:
            if g.leader:
                (element,) = r.elements
                page = self.latents(element)
            else:
                page = torch.empty(self.canvas.page_floats, dtype=torch.float32, device=self.device)
            decoded = self.decode(g.broadcast(page))
            outs.append([(("bytes", self.write(*decoded)), 1)] if g.leader else None)
        return outs if g.leader else None


def tiles_over(vae, group: Group) -> None:
    """Share the video VAE's tiles out over `group`: of every clip, each device decodes every size-th tile and every
    device gets them all back, so each runs diffusers' decode loop as it is, its tile layout and its blending, and
    the frames are the ones it decodes on one device.  A clip of fewer tiles than devices is decoded whole on each."""
    whole = vae._decode_clip
    if group.size == 1:
        return

    def decode_clip(z: torch.Tensor) -> torch.Tensor:
        r = vae.spatial_compression_ratio
        ys, heights, y_overlaps = vae._split_tiles(z.shape[-2] * r, vae.tile_sample_min_height,
                                                   vae.tile_sample_min_overlap_height)
        xs, widths, x_overlaps = vae._split_tiles(z.shape[-1] * r, vae.tile_sample_min_width,
                                                  vae.tile_sample_min_overlap_width)
        tiles = [(y // r, y // r + h // r, x // r, x // r + w // r) for y, h in zip(ys, heights) for x, w in zip(xs, widths)]
        if not vae.use_tiling or len(tiles) < group.size:
            return whole(z)
        mine = torch.cat([vae.decoder(vae.post_quant_conv(z[..., a:b, c:d])) for a, b, c, d in tiles[group.rank :: group.size]])
        counts = [len(tiles[i :: group.size]) for i in range(group.size)]
        every = group.all_gather(mine, counts)
        # Tile t was the (t // size)-th of rank t % size, and ranks come in order.
        first = [sum(counts[:i]) for i in range(group.size)]
        decoded = [every[first[t % group.size] + t // group.size][None] for t in range(len(tiles))]
        return vae._stitch_tiles([decoded[i * len(xs) : (i + 1) * len(xs)] for i in range(len(ys))], y_overlaps, x_overlaps)

    vae._decode_clip = decode_clip
