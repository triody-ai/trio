"""MiniCPM-o's eye: a frame of the camera as the sixty-six vectors the backbone reads of it.

A window of one frame, which is sixty-six positions of the camera: the backbone's `<image>`, the sixty-four
vectors the frame is to it, and its `</image>`.  What it does to a frame is the vendor's `get_vision_embedding`
as the duplex loop calls it, the frame whole and never sliced: the pixels scaled to [-1, 1] and cut into patches;
SigLIP over the patches, each told where it is by the one of the encoder's own positions it begins in (a grid of
seventy a side laid over the frame, whatever the frame's shape); and a resampler, sixty-four queries that attend
once to the patches, each patch with the sines of its column and its row.  Nothing of it is a call's own: a frame
is seen alone, and what was seen before it is the backbone's to remember.

A frame comes as bytes: its height and its width in pixels, a little-endian uint16 each, and then its pixels,
RGB, a byte a channel, row by row.  It is already the size the vendor's processor would make it, which `frame`
makes of any image: about `scale` squared in area whatever its shape, each side a whole number of patches.  The
frames of a batch may be of different shapes: the shorter are padded, and no patch attends to the padding, so a
frame's vectors are what they would be alone.
"""

from __future__ import annotations

import functools
import json
import math
import struct

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ...stepper import Binding, Manifest, Stepper
from .. import loader
from ..snac import adopt
from .layout import Tokens

#: What a frame's bytes begin with: its height and its width in pixels.
HEADER = struct.Struct("<HH")
#: The side of the square a frame is as large as, and of a patch: the checkpoint's, which `frame` takes when it
#: is not told.
SCALE, PATCH = 448, 14


def frame(image, scale: int = SCALE, patch: int = PATCH) -> bytes:
    """An image (PIL's, or an array [height, width, 3] of uint8) as the frame `See` reads.  It is resized as the
    vendor's processor resizes an image it does not slice (`slice_image` with `max_slice_nums=1`): to the area of
    a square of side `scale`, larger or smaller, its shape kept, each side then rounded to whole patches; the
    pixels are PIL's bicubic."""
    from PIL import Image

    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image, dtype=np.uint8))
    image = image.convert("RGB")
    width, height = image.size
    r = width / height
    height = int(scale / math.sqrt(r))
    width = int(height * r)
    width, height = (max(round(side / patch) * patch, patch) for side in (width, height))
    pixels = np.asarray(image.resize((width, height), resample=Image.Resampling.BICUBIC))
    return HEADER.pack(height, width) + pixels.tobytes()


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int, seen: torch.Tensor | None) -> torch.Tensor:
    """q [B, T, width] over k, v [B, S, width], where `seen` [B, 1, 1, S] lets it: everywhere, if it is None."""

    def split(x: torch.Tensor) -> torch.Tensor:
        return x.view(x.shape[0], x.shape[1], heads, -1).transpose(1, 2)

    out = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=seen)
    return out.transpose(1, 2).reshape(q.shape)


@functools.cache
def _begins(n: int, side: int) -> torch.Tensor:
    """Of `n` patches along a side of a frame, the one of the encoder's `side` positions along it that each begins
    in.  The vendor's arithmetic, to the float: a patch that begins on the line between two positions is in
    whichever the rounding says."""
    lines = torch.arange(1 / side, 1.0, 1 / side)
    at = torch.arange(0, 1 - 1e-6, 1 / torch.tensor(n, dtype=torch.int32))
    return torch.bucketize(at, lines, right=True)


class _Attention(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.k_proj, self.v_proj, self.q_proj, self.out_proj = (nn.Linear(width, width) for _ in range(4))


class _MLP(nn.Module):
    def __init__(self, width: int, inner: int):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(width, inner), nn.Linear(inner, width)


class _Layer(nn.Module):
    def __init__(self, width: int, inner: int, eps: float):
        super().__init__()
        self.self_attn = _Attention(width)
        self.layer_norm1, self.layer_norm2 = nn.LayerNorm(width, eps=eps), nn.LayerNorm(width, eps=eps)
        self.mlp = _MLP(width, inner)


class _Embeddings(nn.Module):
    def __init__(self, width: int, patch: int, side: int):
        super().__init__()
        self.patch_embedding = nn.Conv2d(3, width, patch, stride=patch)
        self.position_embedding = nn.Embedding(side * side, width)


class _Encoder(nn.Module):
    def __init__(self, layers: int, width: int, inner: int, eps: float):
        super().__init__()
        self.layers = nn.ModuleList(_Layer(width, inner, eps) for _ in range(layers))


class _SigLIP(nn.Module):
    """SigLIP's vision encoder, named as the checkpoint names it under `vpm.`."""

    def __init__(self, c: dict, layers: int):
        super().__init__()
        width, eps = c["hidden_size"], c.get("layer_norm_eps", 1e-6)
        self.heads = c["num_attention_heads"]
        #: Positions the encoder learned along a side.
        self.side = c["image_size"] // c["patch_size"]
        self.embeddings = _Embeddings(width, c["patch_size"], self.side)
        self.encoder = _Encoder(layers, width, c["intermediate_size"], eps)
        self.post_layernorm = nn.LayerNorm(width, eps=eps)

    def forward(self, patches: torch.Tensor, where: torch.Tensor, seen: torch.Tensor | None) -> torch.Tensor:
        """Patches [B, L, 3 * patch * patch], each at the position `where` [B, L] of the encoder's: [B, L, width]."""
        e = self.embeddings
        # The convolution has a patch's side for its stride: it is a product with each patch.
        x = F.linear(patches, e.patch_embedding.weight.flatten(1), e.patch_embedding.bias)
        x = x + e.position_embedding.weight[where]
        for layer in self.encoder.layers:
            a, attention = layer.layer_norm1(x), layer.self_attn
            attended = _attend(attention.q_proj(a), attention.k_proj(a), attention.v_proj(a), self.heads, seen)
            x = x + attention.out_proj(attended)
            x = x + layer.mlp.fc2(F.gelu(layer.mlp.fc1(layer.layer_norm2(x)), approximate="tanh"))
        return self.post_layernorm(x)


class _Cross(nn.Module):
    """The weights of torch's `MultiheadAttention`, as it names them: the three projections are one tensor."""

    def __init__(self, width: int):
        super().__init__()
        self.in_proj_weight = nn.Parameter(torch.empty(3 * width, width))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * width))
        self.out_proj = nn.Linear(width, width)


class _Resampler(nn.Module):
    """The resampler, named as the checkpoint names it under `resampler.`."""

    def __init__(self, queries: int, width: int, seen: int):
        super().__init__()
        #: A head every 128 of the width, as the vendor has it.
        self.heads = max(1, width // 128)
        self.query = nn.Parameter(torch.empty(queries, width))
        self.kv_proj = nn.Linear(seen, width, bias=False) if seen != width else nn.Identity()
        self.attn = _Cross(width)
        self.ln_q, self.ln_kv, self.ln_post = (nn.LayerNorm(width, eps=1e-6) for _ in range(3))
        self.proj = nn.Parameter(torch.empty(width, width))

    def forward(self, x: torch.Tensor, at: torch.Tensor, seen: torch.Tensor | None) -> torch.Tensor:
        """The encoder's patches [B, L, its width], and where each is in its frame `at` [B, L, width]: the queries'
        vectors of them [B, queries, width].  A patch is found by where it is and read without it."""
        x = self.ln_kv(self.kv_proj(x))
        d = x.shape[-1]
        w, b = self.attn.in_proj_weight, self.attn.in_proj_bias
        q = F.linear(self.ln_q(self.query), w[:d], b[:d]).expand(x.shape[0], -1, -1)
        k = F.linear(x + at, w[d : 2 * d], b[d : 2 * d])
        v = F.linear(x, w[2 * d :], b[2 * d :])
        return self.ln_post(self.attn.out_proj(_attend(q, k, v, self.heads, seen))) @ self.proj


class See(Stepper):
    def __init__(self, model: str, dtype: torch.dtype | None = None, name: str = "see", frames: int = 16):
        """`frames`: frames it sees in one batch."""
        self.path = loader.resolve(model)
        c = loader.config(self.path)
        self.vision, self.hidden, self.queries = c["vision_config"], c["hidden_size"], c.get("query_num", 64)
        # A checkpoint may say the encoder's last layer is not run, and one that says nothing has said so.
        self.layers = self.vision["num_hidden_layers"] - bool(c.get("drop_vision_last_layer", True))
        processor = self.path / "preprocessor_config.json"
        told = json.loads(processor.read_text()) if processor.exists() else {}
        #: What `frame` is to be told of this checkpoint.
        self.scale, self.patch = told.get("scale_resolution", SCALE), self.vision["patch_size"]
        self.norm = told.get("norm_mean", [0.5, 0.5, 0.5]), told.get("norm_std", [0.5, 0.5, 0.5])
        self.tokens = Tokens.of(self.path)
        self.dtype = dtype or torch.bfloat16
        self.manifest = Manifest(
            name=name,
            stride=self.queries + 2,
            max_num_batched_tokens=1 << 20,
            max_batch_size=frames,
            emit=self.hidden * torch.empty(0, dtype=self.dtype).element_size(),
        )

    def bind(self, b: Binding) -> None:
        self.device = b.device
        self.vpm = _SigLIP(self.vision, self.layers).to(self.dtype)
        self.resampler = _Resampler(self.queries, self.hidden, self.vision["hidden_size"]).to(self.dtype)
        wanted = {f"vpm.{k}": v for k, v in self.vpm.state_dict().items()}
        wanted |= {f"resampler.{k}": v for k, v in self.resampler.state_dict().items()}
        missing = set(wanted)
        for name, tensor in loader.tensors(self.path, wanted):
            wanted[name].copy_(tensor)
            missing.discard(name)
        if missing:
            raise ValueError(f"the checkpoint has no {sorted(missing)[:3]}")
        self.runs = [adopt(self.vpm, b.arena), adopt(self.resampler, b.arena)]
        # The two tokens around a frame's vectors, as the backbone embeds them: two rows of its table.
        around = b.arena.reserve(2 * self.manifest.emit)
        self.around = around.tensor((2, self.hidden), self.dtype)
        tokens = [self.tokens.image, self.tokens.image_end]
        self.around.copy_(loader.rows(self.path, "llm.model.embed_tokens.weight", tokens))
        self.runs.append(around)
        self.mean, self.std = (torch.tensor(n, dtype=torch.float32, device=b.device)[:, None] for n in self.norm)
        self.emit_class = b.emit_class
        self.pages = b.arena.pages(b.emit_class, (self.hidden,), self.dtype)

    # ----- a frame -----

    def _patches(self, given: bytes) -> tuple[np.ndarray, int, int]:
        """A frame's bytes as its patches [rows * columns, 3 * patch * patch] of uint8, row by row, and its rows and
        columns of them.  A patch is its channels in turn, each row by row: what the encoder's convolution reads."""
        p = self.patch
        height, width = HEADER.unpack_from(given)
        if height % p or width % p or len(given) != HEADER.size + height * width * 3:
            raise ValueError(
                f"a frame of {len(given)} bytes that says it is {width} by {height}: its sides are whole patches "
                f"of {p}, and its pixels three bytes each after {HEADER.size}"
            )
        h, w = height // p, width // p
        pixels = np.frombuffer(given, dtype=np.uint8, offset=HEADER.size).reshape(h, p, w, p, 3)
        return pixels.transpose(0, 2, 4, 1, 3).reshape(h * w, 3 * p * p), h, w

    def _sines(self, n: int) -> torch.Tensor:
        """The positions 0 to n - 1 along a side as the resampler knows one [n, hidden / 2]: sines and then cosines,
        the fastest a radian a position and the slowest one in ten thousand."""
        omega = torch.arange(self.hidden // 4, dtype=torch.float32, device=self.device) / (self.hidden / 4)
        out = torch.arange(n, dtype=torch.float32, device=self.device)[:, None] * (1.0 / 10000**omega)
        return torch.cat([out.sin(), out.cos()], dim=-1)

    def _see(self, frames: list[tuple[np.ndarray, int, int]]) -> torch.Tensor:
        """Frames, each its patches and its rows and columns of them, to the queries' vectors [B, queries, hidden]."""
        B, side = len(frames), self.vpm.side
        counts = torch.tensor([h * w for _, h, w in frames])
        most = int(counts.max())
        patches = np.zeros((B, most, frames[0][0].shape[1]), dtype=np.uint8)
        where = torch.zeros(B, most, dtype=torch.long)
        for i, (mine, h, w) in enumerate(frames):
            patches[i, : h * w] = mine
            where[i, : h * w] = (_begins(h, side)[:, None] * side + _begins(w, side)).flatten()
        x = torch.from_numpy(patches).to(self.device).float() / 255
        x = ((x.view(B, most, 3, -1) - self.mean) / self.std).view(B, most, -1)
        # A frame shorter than the batch's longest is padded with patches nothing attends to.
        seen = None
        if int(counts.min()) < most:
            seen = (torch.arange(most) < counts[:, None])[:, None, None].to(self.device)
        x = self.vpm(x.to(self.dtype), where.to(self.device), seen)
        # Where a patch is in its frame: its column's sines, then its row's.
        sines = self._sines(max(max(h, w) for _, h, w in frames))
        at, made = x.new_zeros(B, most, self.hidden), {}
        for i, (_, h, w) in enumerate(frames):
            if (h, w) not in made:
                across, down = sines[:w].expand(h, w, -1), sines[:h, None].expand(h, w, -1)
                made[h, w] = torch.cat([across, down], dim=-1).reshape(h * w, -1)
            at[i, : h * w] = made[h, w]
        return self.resampler(x, at, seen)

    @torch.inference_mode()
    def vectors(self, frames: list[bytes]) -> torch.Tensor:
        """Frames, each its bytes, as the backbone reads them [B, stride, hidden]: the embedding of `<image>`, the
        queries' vectors of the frame, the embedding of `</image>`."""
        vectors = self._see([self._patches(given) for given in frames])
        image, image_end = (token.expand(len(frames), 1, -1) for token in self.around)
        return torch.cat([image, vectors, image_end], dim=1)

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        outs: list = [[] for _ in steps]
        n = self.manifest.stride
        rows, frames = [], []
        for i, r in enumerate(steps):
            if r.fresh < n:
                continue  # a camera that closed inside a frame: the backbone reads whole frames
            (given,) = [v for pos, _, (_, v) in r.elements if pos >= r.to_pos - r.fresh]
            rows.append(i)
            frames.append(bytes(given))
        if not rows:
            return outs
        vectors = self.vectors(frames)
        emit = [list(steps[i].emit[:n]) for i in rows]
        idx = torch.tensor(emit, device=self.pages.device)
        self.pages[idx // self.pages.shape[1], idx % self.pages.shape[1]] = vectors.to(self.pages.device)
        for i, mine in zip(rows, emit):
            outs[i] = [(("pages", self.emit_class, mine), n)]
        return outs
