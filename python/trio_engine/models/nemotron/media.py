"""One RADIO-H image or Parakeet clip opens into a sequence of decoder-width pages."""

import math
import struct
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torch.nn import functional as F

from ...stepper import Binding, Manifest, Stepper
from .. import loader


def merge(x, h, w):
    """Merge adjacent cells in row-major TL, TR, BL, BR order."""
    return x.reshape(len(x), h // 2, 2, w // 2, 2, -1).transpose(2, 3).reshape(len(x), h * w // 4, -1)


def encode_block(x, w):
    def linear(t, name):
        return F.linear(t, w[name + ".weight"].float(), w[name + ".bias"].float())

    def norm(t, name):
        return F.layer_norm(t, (1280,), w[name + ".weight"].float(), w[name + ".bias"].float(), 1e-6)

    qkv = linear(norm(x, "norm1"), "attn.qkv")
    q, k, v = qkv.view(len(x), x.size(1), 3, 16, 80).permute(2, 0, 3, 1, 4).unbind()
    a = F.scaled_dot_product_attention(q, k, v)
    x = x + linear(a.transpose(1, 2).reshape_as(x), "attn.proj")
    return x + linear(F.gelu(linear(norm(x, "norm2"), "mlp.fc1")), "mlp.fc2")


class ScreenEncoder:
    """RADIO-H at the pixel grid selected by the encoder."""

    def __init__(self, root, device):
        self.config = loader.config(root)
        self.device = device
        prefix = "vision_model.radio_model.model."
        wanted = {n for n in loader.names(root) if n.startswith((prefix, "mlp1.")) and "video_embedder" not in n}
        # Reuse the FP32 projections across frames on Hopper. Other devices
        # retain the smaller checkpoint tensors and cast one layer at a time.
        dtype = torch.float32 if device.type == "cuda" and torch.cuda.get_device_capability(device) == (9, 0) else None
        self.w = {n.removeprefix(prefix): t.to(device=device, dtype=dtype) for n, t in loader.tensors(root, wanted)}
        self.mean, self.std = (
            torch.tensor(self.config[k], device=device, dtype=torch.float32).view(3, 1, 1)
            for k in ("norm_mean", "norm_std")
        )
        self.blocks = [
            {k.removeprefix(f"blocks.{i}."): v for k, v in self.w.items() if k.startswith(f"blocks.{i}.")}
            for i in range(32)
        ]

    @torch.inference_mode()
    def encode_many(self, frames):
        rgb = torch.stack(frames)
        h, w = rgb.shape[1] // 16, rgb.shape[2] // 16
        x = rgb.to(self.device, torch.float32).permute(0, 3, 1, 2)
        x = (x / 255 - self.mean) / self.std
        grid = x.reshape(len(x), 3, h, 16, w, 16).permute(0, 2, 4, 1, 3, 5).reshape(len(x), h * w, -1)
        params = self.w
        pos = params["patch_generator.pos_embed"].float().reshape(1, 128, 128, 1280).permute(0, 3, 1, 2)
        pos = F.interpolate(pos, size=(max(h, w),) * 2, mode="bilinear", align_corners=False)
        x = F.linear(grid, params["patch_generator.embedder.weight"].float())
        x = x + pos[:, :, :h, :w].flatten(2).transpose(1, 2)
        cls = params["patch_generator.cls_token.token"].float()
        x = torch.cat((cls.expand(len(x), -1, -1), x), 1)
        for block in self.blocks:
            x = encode_block(x, block)
        x = merge(x[:, len(cls) :], h, w)
        x = F.rms_norm(x, (5120,), params["mlp1.0.weight"].float(), 1e-5)
        x = F.linear(x, params["mlp1.1.weight"].float()).relu_().square_()
        return F.linear(x, params["mlp1.3.weight"].float())


@lru_cache(maxsize=4)
def filters(device):
    from transformers.audio_utils import mel_filter_bank

    bank = mel_filter_bank(257, 128, 0.0, 8000.0, 16000, norm="slaney", mel_scale="slaney")
    return (
        torch.hann_window(400, periodic=False, device=device),
        torch.tensor(bank.T, device=device, dtype=torch.float32),
    )


def batch_features(pcm):
    if pcm.ndim != 2 or not 1 <= pcm.size(1) <= 480000 or pcm.dtype != torch.int16:
        raise ValueError("Expected up to 30 seconds of mono 16 kHz PCM16")
    x = F.pad(pcm.float() / 32768, (0, max(0, 1600 - pcm.size(1))))
    y = torch.cat((x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]), dim=1)
    window, bank = filters(x.device)
    z = torch.stft(
        y,
        512,
        hop_length=160,
        win_length=400,
        window=window,
        return_complex=True,
        pad_mode="constant",
    )
    power = z.real.square() + z.imag.square()
    logmel = (bank @ power + 2**-24).log().transpose(1, 2)
    frames = x.size(1) // 160
    valid = logmel[:, :frames]
    normalized = (valid - valid.mean(1, keepdim=True)) / (valid.std(1, keepdim=True) + 1e-5)
    mask = torch.arange(logmel.size(1), device=x.device) < frames
    return F.pad(normalized, (0, 0, 0, logmel.size(1) - frames)), mask.expand(x.size(0), -1)


class SoundEncoder:
    """Load alongside a verified language backbone. No inter-utterance padding."""

    def __init__(self, root, device):
        from transformers import ParakeetEncoder, ParakeetEncoderConfig

        c = loader.config(root)["sound_config"]
        config = ParakeetEncoderConfig(**c, scale_input=False, attention_bias=False)
        self.device = device
        self.encoder = ParakeetEncoder(config).eval()
        wanted = {n for n in loader.names(root) if n.startswith(("sound_encoder.encoder.", "sound_projection."))}
        state = {}
        self.w = {}
        for n, t in loader.tensors(root, wanted):
            if n.startswith("sound_encoder.encoder."):
                state[n.removeprefix("sound_encoder.encoder.")] = t
            else:
                self.w[n.removeprefix("sound_projection.")] = t.float().to(device)
        self.encoder.load_state_dict(state, strict=True)
        self.encoder.to(device)

    @torch.inference_mode()
    def encode_many(self, clips):
        pcm = torch.stack(clips).to(self.device)
        x, mask = batch_features(pcm)
        # Centered STFT adds a terminal frame. Derive length on host without
        # synchronizing a CUDA mask reduction.
        n = (max(1600, pcm.size(1)) // 160 + 7) // 8
        h = self.encoder(input_features=x, attention_mask=mask).last_hidden_state[:, :n]
        h = F.rms_norm(h, (1024,), self.w["norm.weight"], 1e-5)
        h = F.linear(h, self.w["linear1.weight"]).relu_().square_()
        return F.linear(h, self.w["linear2.weight"]).split(1)


@dataclass(frozen=True)
class Element:
    token: int
    payload: bytes
    tokens: int
    grid: None = None


HEADER = struct.Struct("<II")


class Encoder(Stepper):
    rate = 16000
    seconds = 30

    def __init__(self, path):
        self.path = path
        c = loader.config(path)
        self.hidden = c["llm_config"]["hidden_size"]
        self.image_token = c["img_context_token_id"]
        self.audio_token = c["sound_context_token_id"]
        self.manifest = Manifest(
            name="encoder", stride=1 << 20, max_num_batched_tokens=1 << 20, max_batch_size=8, emit=self.hidden * 4
        )

    image_patch_budgets = (64, 128, 256)

    def fit(self, height, width, *, max_patches=256):
        if type(max_patches) is not int or max_patches not in self.image_patch_budgets:
            raise ValueError("unsupported image patch budget")
        if not min(height, width) or max(height, width) > 4 * min(height, width):
            raise ValueError("expected an image aspect ratio between 1:4 and 4:1")
        rows = round(math.sqrt(max_patches * height / width))
        cols = min(max_patches // rows, round(math.sqrt(max_patches * width / height)))
        return rows * 32, cols * 32

    def image(self, rgb):
        h, w, _ = rgb.shape
        if h % 32 or w % 32 or not 0 < h * w <= 256 * 32 * 32:
            raise ValueError("expected up to 256 merged image patches")
        return Element(
            self.image_token, HEADER.pack(h, w) + np.ascontiguousarray(rgb, dtype=np.uint8).tobytes(), h * w // 1024
        )

    def clip(self, samples):
        if not 0 < len(samples) <= self.seconds * self.rate:
            raise ValueError("expected up to 30 seconds of mono audio")
        pcm = np.clip(np.rint(samples * 32768), -32768, 32767).astype(np.int16)
        return Element(self.audio_token, HEADER.pack(0, 0) + pcm.tobytes(), (max(1600, len(pcm)) // 160 + 7) // 8)

    def bind(self, b: Binding):
        self.emit_class = b.emit_class
        self.feeds = b.arena.pages(b.emit_class, (self.hidden,), torch.float32)
        self.vision = ScreenEncoder(self.path, b.device)
        self.sound = SoundEncoder(self.path, b.device)

    @torch.inference_mode()
    def step(self, steps):
        results = []
        screens = defaultdict(list)
        speech = defaultdict(list)

        def put(mine, y):
            if y.shape != (len(mine), self.hidden):
                raise ValueError("media length does not match its placeholders")
            ids = torch.tensor(mine, device=self.feeds.device)
            ppc = self.feeds.shape[1]
            self.feeds[ids // ppc, ids % ppc] = y.to(self.feeds.device)

        for r in steps:
            pages = list(r.emit)
            out = []
            for _, n, (_, data) in r.elements:
                h, w = HEADER.unpack_from(data)
                raw = bytearray(memoryview(data)[HEADER.size :])
                mine, pages = pages[:n], pages[n:]
                if h:
                    rgb = torch.frombuffer(raw, dtype=torch.uint8).view(h, w, 3)
                    screens[h, w].append((mine, rgb))
                else:
                    speech[len(raw)].append((mine, torch.frombuffer(raw, dtype=torch.int16)))
                out.append((("pages", self.emit_class, mine), n))
            results.append(out)
        for group in screens.values():
            # A single request can contain multiple frames. Bound workspace
            # independently of how they were distributed across requests.
            for start in range(0, len(group), 8):
                batch = group[start : start + 8]
                rows = self.vision.encode_many([rgb for _, rgb in batch])
                for (mine, _), y in zip(batch, rows, strict=True):
                    put(mine, y)
        for group in speech.values():
            rows = self.sound.encode_many([clip for _, clip in group])
            for (mine, _), y in zip(group, rows, strict=True):
                put(mine, y[0])
        return results
