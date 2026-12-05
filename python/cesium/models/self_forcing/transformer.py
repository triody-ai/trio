"""The generator: Wan2.1's DiT made causal, a block of three latent frames a step.

A session's position is a block.  A step makes one: its four denoising forwards over the clean blocks before it,
then the forward at t = 0 on what it made, which writes the keys and values the blocks after it attend to.  A page
of KV is a block's keys and values at every layer, so the scheduler's window of pages is the model's window of
frames, its own block among them.  The step's cond is the newest prompt the session has, as the encoder left it:
a page of its hidden states.

The numbers are the vendor's (Self-Forcing's inference loop, on Wan's modules), operation for operation in the
model's dtype: the time embedding's sinusoid and RoPE's rotation in float64, the norms in float32, the flow
turned into the clean latent in float64.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from ...arena import weight_bytes
from ...batch import uniform
from ...graph import Captured, ladder, position_rows
from ...kernels import select
from ...stepper import Binding, Manifest, Stepper
from .. import loader

#: Where Wan2.1-T2V-1.3B is, as diffusers lays it out: the transformer's shape, the text encoder, the VAE.
BASE = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
#: Self-Forcing's generator, distilled by DMD; its EMA weights, in Wan's own names.
CHECKPOINT = "gdhe17/Self-Forcing"
WEIGHTS = "checkpoints/self_forcing_dmd.pt"

#: What the checkpoint was distilled to do (the vendor's configs/self_forcing_dmd.yaml and its CausalWanModel):
#: blocks of three latent frames, each denoised at four steps of 1000 warped onto the schedule shifted by 5, each
#: attending to the 21 latent frames ending with its own (32760 tokens at 480x832), at 16 frames a second.
FRAMES_PER_BLOCK = 3
DENOISING_STEPS = (1000, 750, 500, 250)
SHIFT = 5.0
TRAIN_STEPS = 1000
ATTENDS = 21
HEIGHT, WIDTH, FPS = 480, 832, 16


@dataclass(frozen=True)
class Wan:
    """The DiT's shape, from diffusers' transformer/config.json; and the latent it makes, a frame of it."""

    dim: int
    ffn: int
    heads: int
    layers: int
    channels: int
    patch: tuple[int, int, int]
    text_dim: int
    freq_dim: int
    eps: float
    #: A latent frame's height and width: the video's, over the VAE's spatial compression.
    height: int
    width: int
    #: Tokens of text a prompt is, padded: the text encoder's, and what the cross-attention reads.
    text_len: int = 512

    @classmethod
    def load(cls, base: Path, height: int = HEIGHT, width: int = WIDTH, **told) -> Wan:
        c = json.loads((base / "transformer" / "config.json").read_text())
        spatial = 2 ** (len(json.loads((base / "vae" / "config.json").read_text())["dim_mult"]) - 1)
        if not c.get("cross_attn_norm") or c.get("qk_norm") != "rms_norm_across_heads" or c.get("image_dim"):
            raise ValueError(f"{base} is not a text-to-video Wan2.1 this generator knows")
        if c["in_channels"] != c["out_channels"] or c["patch_size"][0] != 1:
            raise ValueError(f"{base} is not a Wan2.1 whose patch is a frame and whose flow is its latent's shape")
        step = (spatial * c["patch_size"][1], spatial * c["patch_size"][2])
        if height % step[0] or width % step[1]:
            raise ValueError(f"a frame is a whole number of patches: {width}x{height} is not, in {step[1]}x{step[0]}")
        return cls(
            dim=c["num_attention_heads"] * c["attention_head_dim"],
            ffn=c["ffn_dim"],
            heads=c["num_attention_heads"],
            layers=c["num_layers"],
            channels=c["in_channels"],
            patch=tuple(c["patch_size"]),
            text_dim=c["text_dim"],
            freq_dim=c["freq_dim"],
            eps=c["eps"],
            height=height // spatial,
            width=width // spatial,
            **told,
        )

    @property
    def head_dim(self) -> int:
        return self.dim // self.heads

    @property
    def frame_tokens(self) -> int:
        _, ph, pw = self.patch
        return (self.height // ph) * (self.width // pw)

    @property
    def block_tokens(self) -> int:
        return FRAMES_PER_BLOCK * self.frame_tokens

    def block_shape(self) -> tuple[int, int, int, int]:
        """A block of latents: [channels, frames, height, width]."""
        return self.channels, FRAMES_PER_BLOCK, self.height, self.width

    def kv_shape(self) -> tuple[int, int, int, int, int]:
        """A page of KV, a block's: [layers, keys and values, tokens, heads, head_dim]."""
        return self.layers, 2, self.block_tokens, self.heads, self.head_dim


def schedule() -> list[tuple[float, float, float]]:
    """A block's denoising steps, as the vendor's FlowMatchScheduler (1000 steps, shift 5, sigma_min 0, one extra
    step) has them in float32: (the timestep, its sigma, the next one's sigma, 0 after the last)."""
    sigmas = torch.linspace(1.0, 0.0, TRAIN_STEPS + 1)[:-1]
    sigmas = SHIFT * sigmas / (1 + (SHIFT - 1) * sigmas)
    timesteps = sigmas * TRAIN_STEPS
    at = [TRAIN_STEPS - s for s in DENOISING_STEPS]
    after = [*(float(sigmas[i]) for i in at[1:]), 0.0]
    return [(float(timesteps[i]), float(sigmas[i]), n) for i, n in zip(at, after)]


def sinusoid(dim: int, t: torch.Tensor) -> torch.Tensor:
    """Wan's timestep embedding, cosines first, in float64: t [N] -> [N, dim]."""
    half = dim // 2
    t = t.double()
    angles = torch.outer(t, torch.pow(10000, -torch.arange(half, device=t.device).to(t).div(half)))
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=1)


def axis_angles(dim: int, positions: torch.Tensor) -> torch.Tensor:
    """RoPE's angles on one axis of `dim` channels, as Wan's rope_params: positions [...] -> [..., dim / 2]."""
    inv = 1.0 / torch.pow(10000, torch.arange(0, dim, 2, device=positions.device).double().div(dim))
    return positions.double()[..., None] * inv


def rotations(cfg: Wan, first: torch.Tensor) -> torch.Tensor:
    """Each row's rotations, a block whose first frame is `first` [N]: [N, tokens, 1, head_dim / 2] complex128.
    Wan splits a head's pairs over time, height and width, time taking what the other two leave."""
    c = cfg.head_dim // 2
    t_dim, s_dim = 2 * (c - 2 * (c // 3)), 2 * (c // 3)
    _, ph, pw = cfg.patch
    h, w, dev = cfg.height // ph, cfg.width // pw, first.device
    frames = first[:, None] + torch.arange(FRAMES_PER_BLOCK, device=dev)
    angles = torch.cat(
        [
            axis_angles(t_dim, frames)[:, :, None, None].expand(-1, -1, h, w, -1),
            axis_angles(s_dim, torch.arange(h, device=dev))[None, None, :, None].expand(
                len(first), FRAMES_PER_BLOCK, -1, w, -1
            ),
            axis_angles(s_dim, torch.arange(w, device=dev))[None, None, None, :].expand(
                len(first), FRAMES_PER_BLOCK, h, -1, -1
            ),
        ],
        dim=-1,
    )
    return torch.polar(torch.ones_like(angles), angles).flatten(1, 3)[:, :, None]


def layer_norm(x: torch.Tensor, eps: float, weight=None, bias=None) -> torch.Tensor:
    return F.layer_norm(x, (x.shape[-1],), weight, bias, eps)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """WanRMSNorm: over the whole width, in float32, then its weight in x's dtype."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * weight


def shapes(cfg: Wan) -> list[tuple[str, tuple[int, ...]]]:
    """Every weight, by its name in Wan's own modules."""
    d, f = cfg.dim, cfg.ffn
    out = [
        ("patch_embedding.weight", (d, cfg.channels, *cfg.patch)),
        ("patch_embedding.bias", (d,)),
        ("text_embedding.0.weight", (d, cfg.text_dim)),
        ("text_embedding.0.bias", (d,)),
        ("text_embedding.2.weight", (d, d)),
        ("text_embedding.2.bias", (d,)),
        ("time_embedding.0.weight", (d, cfg.freq_dim)),
        ("time_embedding.0.bias", (d,)),
        ("time_embedding.2.weight", (d, d)),
        ("time_embedding.2.bias", (d,)),
        ("time_projection.1.weight", (6 * d, d)),
        ("time_projection.1.bias", (6 * d,)),
        ("head.modulation", (1, 2, d)),
        ("head.head.weight", (math.prod(cfg.patch) * cfg.channels, d)),
        ("head.head.bias", (math.prod(cfg.patch) * cfg.channels,)),
    ]
    for i in range(cfg.layers):
        b = f"blocks.{i}."
        out.append((b + "modulation", (1, 6, d)))
        # Self-attention's q, k and v are one projection: one GEMM of three times the width.
        out += [(b + "self_attn.qkv.weight", (3 * d, d)), (b + "self_attn.qkv.bias", (3 * d,))]
        out += [(b + "self_attn.o.weight", (d, d)), (b + "self_attn.o.bias", (d,))]
        for p in "qkvo":
            out += [(f"{b}cross_attn.{p}.weight", (d, d)), (f"{b}cross_attn.{p}.bias", (d,))]
        for attn in ("self_attn", "cross_attn"):
            out += [(f"{b}{attn}.norm_q.weight", (d,)), (f"{b}{attn}.norm_k.weight", (d,))]
        out += [
            (b + "norm3.weight", (d,)),
            (b + "norm3.bias", (d,)),
            (b + "ffn.0.weight", (f, d)),
            (b + "ffn.0.bias", (f,)),
            (b + "ffn.2.weight", (d, f)),
            (b + "ffn.2.bias", (d,)),
        ]
    return out


def checkpoint(where: str) -> Path:
    """The generator's weights: a file, a directory that holds `WEIGHTS`, or a repository's `WEIGHTS`."""
    p = Path(where).expanduser()
    if p.is_file():
        return p
    if p.is_dir():
        return p / WEIGHTS
    from huggingface_hub import hf_hub_download

    with loader.hub(where):
        return Path(hf_hub_download(where, WEIGHTS))


class Generator(Stepper):
    """Self-Forcing's generator: a block a step, a page of KV a block, conditioned on the newest prompt."""

    def __init__(
        self,
        model: str = CHECKPOINT,
        base: str = BASE,
        dtype: torch.dtype | None = None,
        max_batch_size: int = 4,
        name: str = "generator",
        **shape,
    ):
        self.model = model
        self.base = loader.resolve(base)
        self.cfg = Wan.load(self.base, **shape)
        self.dtype = dtype
        self.steps = schedule()
        item = (dtype or torch.bfloat16).itemsize
        self.manifest = Manifest(
            name=name,
            autoregressive=True,
            kv_page_bytes=math.prod(self.cfg.kv_shape()) * item,
            tokens_per_page=1,
            max_num_batched_tokens=max_batch_size,
            max_batch_size=max_batch_size,
            emit=math.prod(self.cfg.block_shape()) * item,
            emit_extra=0,
            sliding_window=ATTENDS // FRAMES_PER_BLOCK,
            reads_newest=True,
            position_rows=position_rows(max_batch_size),
        )

    @property
    def window(self) -> int:
        return self.manifest.sliding_window

    def bind(self, b: Binding) -> None:
        c = self.cfg
        self.device, self.binding = b.device, b
        if self.dtype is None:
            self.dtype = torch.float32 if b.device.type == "cpu" else torch.bfloat16
        named = shapes(c)
        self.run = b.arena.reserve(weight_bytes([(s, self.dtype) for _, s in named]))
        self.w = {n: self.run.tensor(s, self.dtype) for n, s in named}
        state = torch.load(checkpoint(self.model), map_location="cpu", weights_only=True, mmap=True)
        state = state.get("generator_ema", state)
        for n, t in self.w.items():
            if ".qkv." in n:
                parts = [state[f"model.{n.replace('.qkv.', f'.{p}.')}"] for p in "qkv"]
                t.copy_(torch.cat(parts).to(self.dtype))
            else:
                t.copy_(state[f"model.{n}"].to(self.dtype))
        del state
        kv = b.arena.pages(b.kv_class, c.kv_shape(), self.dtype)
        # A page id is a place in one run of pages: the arena's chunks are whole pages of this class.
        if b.arena.chunk_bytes % self.manifest.kv_page_bytes:
            raise ValueError("a chunk of the arena must be whole pages of KV, so that a page id is a stride")
        self.kv = kv.flatten(0, 1)
        # Each row's window as one run of keys a layer, the blocks it attends to one after another and its own
        # last: gathered from its pages once a block for the block's five forwards, which attend over a run of
        # keys faster than over pages of a block's 4680.
        shape = (self.manifest.max_batch_size, c.layers, 2, self.window * c.block_tokens, c.heads, c.head_dim)
        self.attended = b.arena.reserve(math.prod(shape) * self.dtype.itemsize).tensor(shape, self.dtype)
        self.latents = b.arena.pages(b.emit_class, c.block_shape(), self.dtype)
        self.text = None  # the encoder's pages, viewed at the first step: their class is the prompt's
        self.attend = select("window_attention", b.device)
        self.gather = select("gather_pages", b.device)
        self.modulated = select("modulated_layer_norm", b.device)
        self.normed = select("normed_rows", b.device)
        self.gated = select("gated_add", b.device)
        self.graphs: dict[int, Captured] = {}
        self.programs: list[tuple[tuple[int, int, int], float]] = []
        if b.device.type == "cuda":
            # What a graph writes while it is captured and timed goes to a page of its own, given back after:
            # replayed, a graph writes the pages its rows say.
            (scratch,) = b.arena.core.alloc(b.kv_class, 1)
            try:
                self._capture(scratch)
                self.programs = self._time(scratch)
            finally:
                b.arena.core.free(b.kv_class, [scratch])

    # The forward.

    def text_kv(self, text: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Each layer's keys and values of the prompts' hidden states [N, text_len, text_dim]: a step's, for all
        five of its forwards."""
        w, c = self.w, self.cfg
        ctx = F.linear(text, w["text_embedding.0.weight"], w["text_embedding.0.bias"])
        ctx = F.linear(F.gelu(ctx, approximate="tanh"), w["text_embedding.2.weight"], w["text_embedding.2.bias"])
        out = []
        for i in range(c.layers):
            a = f"blocks.{i}.cross_attn."
            k = rms_norm(F.linear(ctx, w[a + "k.weight"], w[a + "k.bias"]), w[a + "norm_k.weight"], c.eps)
            v = F.linear(ctx, w[a + "v.weight"], w[a + "v.bias"])
            out.append((k.unflatten(-1, (c.heads, c.head_dim)), v.unflatten(-1, (c.heads, c.head_dim))))
        return out

    def forward(
        self,
        x: torch.Tensor,
        t: float,
        text: list,
        rot: torch.Tensor,
        start: torch.Tensor,
        head: bool = True,
    ) -> torch.Tensor | None:
        """The flow at timestep `t` of each row's block x [N, C, F, H, W], its keys and values written to the last
        of its window's slots (`attended`) at every layer and attended to with the blocks before it, from `start`.
        `head`: whether to make the flow, or only the keys and values (the pass at t = 0)."""
        w, c = self.w, self.cfg
        N, H, D, T, d = x.shape[0], c.heads, c.head_dim, c.block_tokens, c.dim
        own = (self.window - 1) * T
        h = F.conv3d(x, w["patch_embedding.weight"], w["patch_embedding.bias"], stride=c.patch)
        h = h.flatten(2).transpose(1, 2).reshape(N * T, d)  # a row a token, a row's tokens one run
        e = sinusoid(c.freq_dim, torch.full((N,), t, device=x.device)).to(self.dtype)
        e = F.linear(
            F.silu(F.linear(e, w["time_embedding.0.weight"], w["time_embedding.0.bias"])),
            w["time_embedding.2.weight"],
            w["time_embedding.2.bias"],
        )
        e0 = F.linear(F.silu(e), w["time_projection.1.weight"], w["time_projection.1.bias"]).unflatten(1, (6, c.dim))
        which = torch.arange(N, device=x.device, dtype=torch.int32).repeat_interleave(T)  # each token's row
        rows = torch.arange(N, device=x.device, dtype=torch.int32)
        rot = rot.reshape(N * T, -1)
        q = torch.empty(N, T, d, device=x.device, dtype=self.dtype)
        last = c.layers - 1
        for i in range(c.layers):
            b = f"blocks.{i}."
            a = b + "self_attn."
            m = (w[b + "modulation"] + e0).unbind(1)
            qkv = F.linear(self.modulated(h, c.eps, m[0], m[1], which), w[a + "qkv.weight"], w[a + "qkv.bias"])
            kv = self.attended[:, i]
            self.normed(qkv[:, d : 2 * d], w[a + "norm_k.weight"], c.eps, rot, kv[:, 0, own:].flatten(2), rows)
            kv[:N, 1, own:] = qkv[:, 2 * d :].view(N, T, H, D)
            if i == last and not head:
                return None  # what the blocks after it attend to is written: nothing after this layer is
            self.normed(qkv[:, :d], w[a + "norm_q.weight"], c.eps, rot, q, rows)
            y = self.attend(q.view(N, T, H, D), kv[:N, 0], kv[:N, 1], start)
            self.gated(h, F.linear(y.reshape(N * T, d), w[a + "o.weight"], w[a + "o.bias"]), m[2], which)
            a = b + "cross_attn."
            y = layer_norm(h, c.eps, w[b + "norm3.weight"], w[b + "norm3.bias"])
            self.normed(F.linear(y, w[a + "q.weight"], w[a + "q.bias"]), w[a + "norm_q.weight"], c.eps, None, q, rows)
            k, v = text[i]
            y = F.scaled_dot_product_attention(q.view(N, T, H, D).transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            h += F.linear(y.transpose(1, 2).reshape(N * T, d), w[a + "o.weight"], w[a + "o.bias"])
            y = self.modulated(h, c.eps, m[3], m[4], which)
            y = F.gelu(F.linear(y, w[b + "ffn.0.weight"], w[b + "ffn.0.bias"]), approximate="tanh")
            self.gated(h, F.linear(y, w[b + "ffn.2.weight"], w[b + "ffn.2.bias"]), m[5], which)
        m = (w["head.modulation"] + e[:, None]).unbind(1)
        y = F.linear(self.modulated(h, c.eps, m[0], m[1], which), w["head.head.weight"], w["head.head.bias"])
        _, ph, pw = c.patch
        y = y.view(N, FRAMES_PER_BLOCK, c.height // ph, c.width // pw, ph, pw, c.channels)
        return torch.einsum("nfhwpqc->ncfhpwq", y).reshape(N, *c.block_shape())

    def block(
        self,
        noise: torch.Tensor,
        text: torch.Tensor,
        first: torch.Tensor,
        page: torch.Tensor,
        seq_lens: torch.Tensor,
        table: torch.Tensor,
    ) -> torch.Tensor:
        """A block of each row, from its noises [N, steps, C, F, H, W] (the first what it starts from, each next
        what is added back at the next step) and its prompt's hidden states: its clean latent, its keys and
        values at t = 0 written to its page."""
        c, N, W = self.cfg, noise.shape[0], self.window
        T = c.block_tokens
        # A row's pages in its window's slots, its own (the last of its table's, `seq_lens`) in the last slot and
        # those before it before that: the slots before `start` are none of its.
        before = (seq_lens // T - 1).long()
        at = (torch.arange(W, device=table.device) - (W - 1 - before)[:, None]).clamp_(min=0)
        pages = self.kv.view(self.kv.shape[0], 2 * c.layers, -1)
        self.gather(pages, table.gather(1, at), self.attended[:N].view(N, 2 * c.layers, W, -1))
        start = (W * T - seq_lens).to(torch.int32)
        kv = self.text_kv(text)
        rot = rotations(c, first)
        x = noise[:, 0]
        for i, (t, sigma, after) in enumerate(self.steps):
            flow = self.forward(x, t, kv, rot, start)
            x0 = (x.double() - sigma * flow.double()).to(self.dtype)
            if after:
                x = ((1 - after) * x0.float() + after * noise[:, i + 1].float()).to(self.dtype)
        self.forward(x0, 0.0, kv, rot, start, head=False)
        self.kv[page] = self.attended[:N, :, :, (W - 1) * T :]
        return x0

    # Graphs: a block of each rung of rows, over buffers of their own.

    def _inputs(self, n: int) -> tuple[torch.Tensor, ...]:
        c, dev = self.cfg, self.device
        return (
            torch.zeros(n, len(self.steps), *c.block_shape(), device=dev, dtype=self.dtype),
            torch.zeros(n, c.text_len, c.text_dim, device=dev, dtype=self.dtype),
            torch.zeros(n, device=dev, dtype=torch.int64),
            torch.zeros(n, device=dev, dtype=torch.int64),
            torch.full((n,), c.block_tokens, device=dev, dtype=torch.int32),
            torch.zeros(n, self.window, device=dev, dtype=torch.int32),
        )

    def _capture(self, scratch: int) -> None:
        """A graph a rung of rows, sharing one pool."""
        pool = torch.cuda.graph_pool_handle()
        for n in reversed(ladder(self.manifest.max_batch_size)):
            inputs = self._inputs(n)
            inputs[3].fill_(scratch)
            inputs[5].fill_(scratch)
            self.graphs[n] = Captured(self.block, inputs, pool)

    def _time(self, scratch: int) -> list[tuple[tuple[int, int, int], float]]:
        """Each rung's block at a full window, replayed: the steady state of a session, which the door asks of."""
        out = []
        for n, g in sorted(self.graphs.items()):
            g.inputs[4].fill_(self.window * self.cfg.block_tokens)
            g()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            g()
            end.record()
            end.synchronize()
            out.append(((n, n, n * self.window), start.elapsed_time(end) / 1e3))
        return out

    def timed(self) -> list[tuple[tuple[int, int, int], float]]:
        return self.programs

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        c, N = self.cfg, len(steps)
        text_pages = [r.cond[2][0] for r in steps]
        if self.text is None:
            self.text = self.binding.arena.pages(steps[0].cond[1], (c.text_len, c.text_dim), self.dtype)
        tp = torch.tensor(text_pages, device=self.text.device)
        ppc = self.text.shape[1]
        text = self.text[tp // ppc, tp % ppc].to(self.device)
        noise = torch.stack([self._noise(r) for r in steps])
        first = torch.tensor([r.start * FRAMES_PER_BLOCK for r in steps], device=self.device)
        page = torch.tensor([r.pages[r.start - r.base] for r in steps], device=self.device)
        seq_lens = torch.tensor(
            [(r.start - r.base + 1) * c.block_tokens for r in steps], device=self.device, dtype=torch.int32
        )
        table = torch.tensor(
            [list(r.pages) + [r.pages[0]] * (self.window - len(r.pages)) for r in steps],
            device=self.device,
            dtype=torch.int32,
        )
        given = (noise, text, first, page, seq_lens, table)
        rung = next((n for n in sorted(self.graphs) if n >= N), None)
        if rung is None:
            x0 = self.block(*given)
        else:
            g = self.graphs[rung]
            for mine, x in zip(g.inputs, given):
                # The rows a rung is short of are the first row again: they write what it writes, where it does.
                mine[:N].copy_(x)
                mine[N:].copy_(x[:1].expand(rung - N, *x.shape[1:]))
            x0 = g()[:N]
        emit = torch.tensor([r.emit[0] for r in steps], device=self.latents.device)
        lp = self.latents.shape[1]
        self.latents[emit // lp, emit % lp] = x0.to(self.latents.device)
        cls = self.binding.emit_class
        return [(0, [(("pages", cls, [r.emit[0]]), 1)]) for r in steps]

    def _noise(self, r) -> torch.Tensor:
        """A row's noises for its block: a function of whose they are (its seed, or its session), the block and
        the step, and of nothing else, so that a block made again is made the same."""
        whose = (r.sampling or {}).get("seed")
        whose = r.session if whose is None else whose
        out = []
        for i in range(len(self.steps)):
            g = torch.Generator(device=self.device).manual_seed(int(uniform(whose, r.start, i) * (1 << 53)))
            out.append(torch.randn(self.cfg.block_shape(), generator=g, device=self.device, dtype=self.dtype))
        return torch.stack(out)
