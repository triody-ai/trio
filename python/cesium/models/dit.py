"""DiT: class-conditional diffusion transformers (Peebles & Xie), DDIM sampling.

A diffusion stepper's state is its latent, one page per session.  Each
step denoises every row in the batch by one timestep; rows may be at
different timesteps, and classifier-free guidance doubles the batch.  On
the last step the latent's page itself is handed on to the decoder.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from ..arena import weight_bytes
from ..stepper import Binding, Manifest, Stepper
from . import loader


@dataclass(frozen=True)
class DitConfig:
    sample: int  # latent height and width
    patch: int
    in_channels: int
    out_channels: int
    layers: int
    heads: int
    head_dim: int
    classes: int
    train_steps: int
    beta_start: float
    beta_end: float

    @property
    def dim(self) -> int:
        return self.heads * self.head_dim

    @property
    def tokens(self) -> int:
        return (self.sample // self.patch) ** 2

    @classmethod
    def load(cls, path: Path) -> DitConfig:
        with open(path / "transformer" / "config.json") as f:
            c = json.load(f)
        with open(path / "scheduler_config.json") as f:
            s = json.load(f)
        assert c.get("norm_type") == "ada_norm_zero" and s.get("beta_schedule") == "linear"
        return cls(
            sample=c["sample_size"],
            patch=c["patch_size"],
            in_channels=c["in_channels"],
            out_channels=c["out_channels"],
            layers=c["num_layers"],
            heads=c["num_attention_heads"],
            head_dim=c["attention_head_dim"],
            classes=c["num_embeds_ada_norm"],
            train_steps=s["num_train_timesteps"],
            beta_start=s["beta_start"],
            beta_end=s["beta_end"],
        )


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Sinusoidal embedding as in diffusers' DiT port (frequencies over half-1, cos first)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / (half - 1))
    args = t[:, None].float() * freqs[None]
    return torch.cat([args.cos(), args.sin()], dim=-1)


def sincos_2d(dim: int, grid: int) -> torch.Tensor:
    """Fixed 2D sin-cos position embedding [grid*grid, dim], row-major tokens."""

    def one_d(d: int, pos: torch.Tensor) -> torch.Tensor:
        omega = 1.0 / 10000 ** (torch.arange(d // 2, dtype=torch.float64) / (d // 2))
        out = pos.reshape(-1)[:, None].double() * omega[None]
        return torch.cat([out.sin(), out.cos()], dim=1)

    i, j = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
    return torch.cat([one_d(dim // 2, j), one_d(dim // 2, i)], dim=1).float()


class Dit(Stepper):
    def __init__(
        self,
        model: str,
        name: str = "dit",
        dtype: torch.dtype | None = None,
        steps: int = 50,
        guidance: float = 4.0,
        max_batch_size: int = 32,
    ):
        self.path = loader.resolve(model)
        self.cfg = DitConfig.load(self.path)
        self.dtype = dtype
        self.steps = steps
        self.guidance = guidance
        c = self.cfg
        self.latent_bytes = c.in_channels * c.sample * c.sample * 4
        self.manifest = Manifest(
            name=name,
            num_inference_steps=steps,
            max_num_batched_tokens=max_batch_size,
            max_batch_size=max_batch_size,
            state_pages=(self.latent_bytes, 1),
        )

    # ----- weights -----

    def _shapes(self) -> list[tuple[str, tuple[int, ...]]]:
        c = self.cfg
        d = c.dim
        shapes = [
            ("patch.w", (d, c.in_channels, c.patch, c.patch)),
            ("patch.b", (d,)),
            ("t1.w", (d, 256)),
            ("t1.b", (d,)),
            ("t2.w", (d, d)),
            ("t2.b", (d,)),
            ("label", (c.classes + 1, d)),
            ("final.ada.w", (2 * d, d)),
            ("final.ada.b", (2 * d,)),
            ("final.out.w", (c.patch * c.patch * c.out_channels, d)),
            ("final.out.b", (c.patch * c.patch * c.out_channels,)),
        ]
        for i in range(c.layers):
            shapes += [
                (f"{i}.ada.w", (6 * d, d)),
                (f"{i}.ada.b", (6 * d,)),
                (f"{i}.qkv.w", (3 * d, d)),
                (f"{i}.qkv.b", (3 * d,)),
                (f"{i}.o.w", (d, d)),
                (f"{i}.o.b", (d,)),
                (f"{i}.ff1.w", (4 * d, d)),
                (f"{i}.ff1.b", (4 * d,)),
                (f"{i}.ff2.w", (d, 4 * d)),
                (f"{i}.ff2.b", (d,)),
            ]
        return shapes

    def _targets(self) -> dict[str, torch.Tensor]:
        """diffusers Transformer2DModel names -> our tensors."""
        c, w = self.cfg, self.w
        d = c.dim
        emb = "transformer_blocks.0.norm1.emb."
        t = {
            "pos_embed.proj.weight": w["patch.w"],
            "pos_embed.proj.bias": w["patch.b"],
            emb + "timestep_embedder.linear_1.weight": w["t1.w"],
            emb + "timestep_embedder.linear_1.bias": w["t1.b"],
            emb + "timestep_embedder.linear_2.weight": w["t2.w"],
            emb + "timestep_embedder.linear_2.bias": w["t2.b"],
            emb + "class_embedder.embedding_table.weight": w["label"],
            "proj_out_1.weight": w["final.ada.w"],
            "proj_out_1.bias": w["final.ada.b"],
            "proj_out_2.weight": w["final.out.w"],
            "proj_out_2.bias": w["final.out.b"],
        }
        for i in range(c.layers):
            p = f"transformer_blocks.{i}."
            t[p + "norm1.linear.weight"] = w[f"{i}.ada.w"]
            t[p + "norm1.linear.bias"] = w[f"{i}.ada.b"]
            for j, name in enumerate(("q", "k", "v")):
                t[p + f"attn1.to_{name}.weight"] = w[f"{i}.qkv.w"][j * d : (j + 1) * d]
                t[p + f"attn1.to_{name}.bias"] = w[f"{i}.qkv.b"][j * d : (j + 1) * d]
            t[p + "attn1.to_out.0.weight"] = w[f"{i}.o.w"]
            t[p + "attn1.to_out.0.bias"] = w[f"{i}.o.b"]
            t[p + "ff.net.0.proj.weight"] = w[f"{i}.ff1.w"]
            t[p + "ff.net.0.proj.bias"] = w[f"{i}.ff1.b"]
            t[p + "ff.net.2.weight"] = w[f"{i}.ff2.w"]
            t[p + "ff.net.2.bias"] = w[f"{i}.ff2.b"]
        return t

    def bind(self, b: Binding) -> None:
        c = self.cfg
        self.device = b.device
        self.binding = b
        if self.dtype is None:
            self.dtype = torch.float32 if b.device.type == "cpu" else torch.bfloat16
        shapes = self._shapes()
        self.run = b.arena.reserve(weight_bytes([(s, self.dtype) for _, s in shapes]))
        self.w = {name: self.run.tensor(shape, self.dtype) for name, shape in shapes}
        targets = self._targets()
        seen = set()
        for name, tensor in loader.tensors(self.path / "transformer"):
            if name in targets:
                targets[name].copy_(tensor.to(self.dtype))
                seen.add(name)
            elif ".norm1.emb." in name:
                # Every block carries a copy of the conditioning embedder; we keep block 0's.
                twin = "transformer_blocks.0." + name.split(".", 2)[2]
                if twin in seen and not torch.equal(targets[twin], tensor.to(targets[twin].device, self.dtype)):
                    raise ValueError(f"{name} differs from {twin}")
        missing = set(targets) - seen
        if missing:
            raise ValueError(f"checkpoint lacks {sorted(missing)[:5]}")

        self.latents = b.arena.pages(b.state_class, (c.in_channels, c.sample, c.sample), torch.float32)
        self.ppc = self.latents.shape[1]
        self.pos = sincos_2d(c.dim, c.sample // c.patch).to(b.device, self.dtype)
        betas = torch.linspace(c.beta_start, c.beta_end, c.train_steps, dtype=torch.float64)
        self.alphas_cumprod = torch.cumprod(1 - betas, 0).float().to(b.device)
        ratio = c.train_steps // self.steps
        self.timesteps = [int(x) for x in reversed(range(0, self.steps * ratio, ratio))]
        self.ratio = ratio
        self.generator = torch.Generator(device=b.device)

    # ----- the model -----

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Noise prediction [B, out_channels, H, W] for latents x at timesteps t with labels y."""
        c, w = self.cfg, self.w
        B = x.shape[0]
        d = c.dim
        h = F.conv2d(x.to(self.dtype), w["patch.w"], w["patch.b"], stride=c.patch).flatten(2).transpose(1, 2) + self.pos
        cond = F.linear(
            F.silu(F.linear(timestep_embedding(t, 256).to(self.dtype), w["t1.w"], w["t1.b"])), w["t2.w"], w["t2.b"]
        )
        cond = cond + w["label"][y]
        silu_cond = F.silu(cond)
        for i in range(c.layers):
            shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = F.linear(
                silu_cond, w[f"{i}.ada.w"], w[f"{i}.ada.b"]
            ).chunk(6, dim=1)
            n = F.layer_norm(h, (d,), eps=1e-6) * (1 + scale_a[:, None]) + shift_a[:, None]
            q, k, v = F.linear(n, w[f"{i}.qkv.w"], w[f"{i}.qkv.b"]).view(B, -1, 3, c.heads, c.head_dim).unbind(2)
            a = (
                F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
                .transpose(1, 2)
                .reshape(B, -1, d)
            )
            h = h + gate_a[:, None] * F.linear(a, w[f"{i}.o.w"], w[f"{i}.o.b"])
            n = F.layer_norm(h, (d,), eps=1e-6) * (1 + scale_m[:, None]) + shift_m[:, None]
            h = h + gate_m[:, None] * F.linear(
                F.gelu(F.linear(n, w[f"{i}.ff1.w"], w[f"{i}.ff1.b"]), approximate="tanh"),
                w[f"{i}.ff2.w"],
                w[f"{i}.ff2.b"],
            )
        shift, scale = F.linear(silu_cond, w["final.ada.w"], w["final.ada.b"]).chunk(2, dim=1)
        h = F.layer_norm(h, (d,), eps=1e-6) * (1 + scale[:, None]) + shift[:, None]
        h = F.linear(h, w["final.out.w"], w["final.out.b"])
        g = c.sample // c.patch
        h = h.view(B, g, g, c.patch, c.patch, c.out_channels).permute(0, 5, 1, 3, 2, 4)
        return h.reshape(B, c.out_channels, c.sample, c.sample).float()

    def ddim(self, x: torch.Tensor, eps: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """One DDIM (eta 0) step from timestep t to the previous one."""
        a_t = self.alphas_cumprod[t][:, None, None, None]
        prev = t - self.ratio
        a_prev = torch.where(prev >= 0, self.alphas_cumprod[prev.clamp_min(0)], torch.ones_like(a_t[:, 0, 0, 0]))[
            :, None, None, None
        ]
        x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
        return a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps

    # ----- the step -----

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        c = self.cfg
        B = len(steps)
        pages = torch.tensor([r.pages[0] for r in steps], device=self.device)
        x = self.latents[pages // self.ppc, pages % self.ppc]
        labels = torch.tensor([r.cond[1][0] for r in steps], device=self.device)
        for i, r in enumerate(steps):
            if r.denoise_step == 0:
                seed = r.cond[1][1] if len(r.cond[1]) > 1 else None
                g = torch.Generator(device=self.device).manual_seed(seed) if seed is not None else self.generator
                x[i] = torch.randn(c.in_channels, c.sample, c.sample, generator=g, device=self.device)
        t = torch.tensor([self.timesteps[r.denoise_step] for r in steps], device=self.device)
        if self.guidance != 1.0:
            out = self.forward(
                torch.cat([x, x]), torch.cat([t, t]), torch.cat([labels, torch.full_like(labels, c.classes)])
            )
            cond, uncond = out[:B, : c.in_channels], out[B:, : c.in_channels]
            eps = uncond + self.guidance * (cond - uncond)
        else:
            eps = self.forward(x, t, labels)[:, : c.in_channels]
        x = self.ddim(x, eps, t)
        self.latents[pages // self.ppc, pages % self.ppc] = x
        outs: list = [None] * B
        for i, r in enumerate(steps):
            if (
                r.denoise_step + 1 == r.num_inference_steps
            ):  # the state is the output: the decoder reads the latent where it is
                outs[i] = [(("pages", self.binding.state_class, list(r.pages)), 1)]
        return outs
