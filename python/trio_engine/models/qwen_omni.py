"""Qwen2.5-Omni: thinker -> talker -> token2wav.

The thinker is a Qwen2 decoder that, besides its text, emits one page per
position holding its last hidden state plus the token's embedding
(`thinker.hidden`).  The talker is a Qwen2 decoder over codec tokens fed by those pages:
its prompt is the thinker's prompt vectors, the speaker's text-bos vector
and the first reply vector; every later step adds its codec token's
embedding to the next reply vector, then to the text-eos vector, then to
pads.  token2wav turns the codec sequence into 24 kHz audio with a
flow-matching DiT and BigVGAN.

The thinker can consume audio, images and text without constructing the speech decoder.
"""

from __future__ import annotations

import contextlib
import json
import math
import struct
from dataclasses import dataclass, replace
from itertools import accumulate
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..batch import ArBatch, Sampling
from ..graph import DecodeGraphs, capturing
from ..kernels.sample import penalize, sample
from ..stepper import Binding, Manifest, Stepper
from . import loader
from .llama import Llama
from .snac import adopt

SAMPLE_RATE = 24000
TALKER_SAMPLING = {"temperature": 0.9, "top_k": 40, "top_p": 0.8, "repetition_penalty": 1.05, "max_new": 4096}
#: The system prompt the model was trained to speak under.  Without it the talker is off-distribution.
SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory "
    "and visual inputs, as well as generating text and speech."
)


def configs(path: Path) -> tuple[dict, dict, dict]:
    c = loader.config(path)
    return c["thinker_config"], c["talker_config"], c["token2wav_config"]


def speakers(path: Path) -> dict:
    """Speaker name -> {bos_token, cond, ref_mel} from the checkpoint's spk_dict.pt."""
    return torch.load(path / "spk_dict.pt", map_location="cpu", weights_only=True)


def talker_text_config(t: dict) -> dict:
    """The talker's decoder as a Llama-family config."""
    rope = t.get("rope_parameters") or {}
    return {
        "model_type": "qwen2",
        "hidden_size": t["hidden_size"],
        "num_hidden_layers": t["num_hidden_layers"],
        "num_attention_heads": t["num_attention_heads"],
        "num_key_value_heads": t["num_key_value_heads"],
        "head_dim": t.get("head_dim"),
        "intermediate_size": t["intermediate_size"],
        "vocab_size": t["vocab_size"],
        "rms_norm_eps": t.get("rms_norm_eps", 1e-6),
        "rope_theta": rope.get("rope_theta", t.get("rope_theta", 1000000.0)),
        "max_position_embeddings": t.get("max_position_embeddings", 32768),
        "tie_word_embeddings": False,
        "eos_token_id": [t["tts_codec_pad_token_id"], t["tts_codec_end_token_id"]],
    }


def positions(tokens: list[int], grids: list[tuple[int, int]], vision_start: int, *, start: int = 0) -> np.ndarray:
    """TM-RoPE positions [3, n - start] of the suffix of a prompt seen so far.

    Text and audio advance the three axes together.  An image, the run of
    placeholders after a vision-start token, lays out on a plane: one time
    for all its tokens, rows and columns of its merged grid (`grids`, in
    prompt order); what follows continues from the plane's far corner.  A
    prefix may end inside an image, and the grids of images not yet seen
    go unused.
    """
    # A chunk needs only its own positions. Count earlier planes without
    # materializing the axes of the whole prompt again at each boundary.
    n = len(tokens)
    pos = np.arange(start, n, dtype=np.int64)
    if not grids:
        return np.broadcast_to(pos, (3, n - start))
    pos = np.tile(pos, (3, 1))
    image = cursor = 0
    while cursor < n:
        try:
            cursor = tokens.index(vision_start, cursor) + 1
        except ValueError:
            break
        if cursor == n or tokens[cursor] >= 0:
            continue
        if image == len(grids):
            raise ValueError(f"{image + 1} images in the prompt for {len(grids)} grids")
        h, w = grids[image]
        image += 1
        end = cursor + h * w
        if end > start:
            first = max(start, cursor)
            span = slice(first - start, end - start)
            plane = pos[0, first - start] - (first - cursor)
            row, col = np.divmod(np.arange(first - cursor, min(end, n) - cursor), w)
            pos[0, span] = plane
            pos[1, span] = plane + row
            pos[2, span] = plane + col
        pos[:, max(end - start, 0) :] += max(h, w) - h * w
    return pos


def behind(grids: list[tuple[int, int]]) -> int:
    """How far a prompt's decode positions sit behind its slots: a plane of h x w tokens takes max(h, w) positions."""
    return sum(max(h, w) - h * w for h, w in grids)


class Thinker(Llama):
    """The thinker: its text and, for sessions with a speaker, hidden-state pages for the talker (`hidden`).

    Its RoPE has three axes mixed by frequency band (mrope sections).  Text
    and clips keep them equal; an image's tokens take a plane of positions
    and the decode after it sits behind its slots by what the planes saved.
    A row's cond is `[bos, *grids]` when it speaks (the speaker's text-bos
    token, then each image's merged rows and columns) and `[*grids]` when
    it does not.
    """

    rope_axes = 3

    def __init__(self, model: str, dtype: torch.dtype | None = None, **kw):
        path = loader.resolve(model)
        thinker, talker, _ = configs(path)
        super().__init__(model, name="thinker", dtype=dtype, config=thinker["text_config"], prefix="thinker.", **kw)
        self.text_eos = talker["tts_text_end_token_id"]
        self.vision_start = thinker["vision_start_token_id"]
        self.sections = self.cfg.rope_scaling["mrope_section"]
        # One page per position: its last hidden state plus its token's embedding, for the talker.
        self.manifest = replace(self.manifest, emit=self.cfg.hidden * (4 if dtype == torch.float32 else 2))

    def bind(self, b: Binding) -> None:
        # Which axis each inverse frequency rotates by; the graphs' capture reads the tables through it.
        self.axis = torch.tensor([i for i, n in enumerate(self.sections) for _ in range(n)], device=b.device)
        self.worker = torch.arange(len(self.axis), device=b.device)
        super().bind(b)
        self.emit_class = b.emit_class
        self.feeds = b.arena.pages(b.emit_class, (self.cfg.hidden,), self.dtype)
        self.feed_ppc = self.feeds.shape[1]

    def rotary(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if positions.dim() == 1:
            return super().rotary(positions)
        cos, sin = self.cos[positions], self.sin[positions]  # [3, T, half]
        return cos[self.axis, :, self.worker].t(), sin[self.axis, :, self.worker].t()

    @staticmethod
    def _cond(r) -> tuple[int | None, list[tuple[int, int]]]:
        """A row's speaker text-bos token (None when it does not speak) and its images' grids."""
        values = r.cond[1] if r.cond else []
        if r.emit and not values:
            raise ValueError("a speaking thinker needs its speaker's text-bos token in its cond")
        bos, dims = (values[0], values[1:]) if r.emit else (None, values)
        return bos, list(zip(dims[::2], dims[1::2]))

    def _rope(self, steps: list) -> np.ndarray | None:
        """[3, T] positions of the batch's tokens, or None when they are the slots for every row."""
        cols, apart = [], False
        for r in steps:
            tokens = r.tokens
            grids = self._cond(r)[1]
            context = r.context if grids else None
            # Live sessions append media even after sampling. Prompt chunks
            # carry the full preceding token history, including earlier grids.
            if context is not None and len(context) == r.start:
                cols.append(positions(context + tokens, grids, self.vision_start, start=r.start))
                apart = True
            else:
                delta = behind(grids)
                p = np.arange(r.start + delta, r.start + delta + len(tokens))
                cols.append(np.broadcast_to(p, (3, len(tokens))))
                apart |= delta != 0
        return np.concatenate(cols, axis=1) if apart else None

    def _emit(self, vectors: torch.Tensor, pages: list[int]) -> tuple:
        """Fill the step's next pages with vectors [n, hidden]; the element for `hidden`."""
        mine, pages[:] = pages[: vectors.shape[0]], pages[vectors.shape[0] :]
        idx = torch.tensor(mine).to(self.device, non_blocking=True)
        self.feeds[idx // self.feed_ppc, idx % self.feed_ppc] = vectors.to(self.dtype)
        return ("pages", self.emit_class, mine), vectors.shape[0]

    def _token_vector(self, token: int) -> torch.Tensor:
        return self.w["embed"][torch.tensor([token], device=self.device)]

    def _embeds(self, ids: torch.Tensor, steps: list) -> torch.Tensor | None:
        # The scheduler already knows the media slots. Inspecting a CUDA mask
        # (any, then nonzero) would wait for the device twice per media chunk.
        pages = [p for r in steps for p in r.embeds]
        if not pages:
            return None
        idx = torch.tensor(pages).to(self.device, non_blocking=True)
        vectors = self.feeds[idx // self.feed_ppc, idx % self.feed_ppc]
        if len(pages) == ids.numel():
            return vectors
        tokens = (t for r in steps for t in r.tokens)
        slots = torch.tensor([i for i, token in enumerate(tokens) if token < 0]).to(self.device, non_blocking=True)
        x = self.w["embed"][ids.clamp(min=0)]
        return x.index_copy_(0, slots, vectors)

    def decode_forward(self, batch: ArBatch):
        return self.forward(batch, hidden=True)

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        speak = any(r.emit for r in steps)
        if self.graphs is not None and self.graphs.fits(steps) and not any(r.embeds for r in steps):
            logits, hidden = self.graphs.run(steps, self._rope(steps))
            ids = self.graphs.input_ids[: len(steps)]
            s = Sampling.build(steps, self.device)
        else:
            batch = ArBatch.build(steps, self.tpp, self.ppc, self.device)
            rope = self._rope(steps)
            if rope is not None:
                batch.rope = torch.from_numpy(rope).to(self.device, non_blocking=True)
            ids = batch.input_ids
            x = self._embeds(ids, steps)
            s = batch.sampling
            if speak:
                logits, hidden = self.forward(batch, hidden=True, embeds=x)
            elif s.rows:
                logits = self.forward(batch, embeds=x)
            else:
                # Interior prompt chunks populate KV only. Nobody reads their
                # normalized hidden states, nor do they produce a token.
                self.residual(batch, embeds=x)
                return [None] * len(steps)
        sampled = {}
        if s.rows:
            penalize(logits, s)
            sampled = dict(zip(s.rows, sample(logits, s).tolist()))
        if not speak:
            return [sampled.get(i) for i in range(len(steps))]
        # What the talker sees of a position: its hidden state plus its token's embedding; a given position's is zero.
        tokens = self.w["embed"][ids.clamp(min=0)]
        tokens[ids < 0] = 0
        feeds = hidden + tokens
        cu = list(accumulate((len(r.tokens) for r in steps), initial=0))
        outs = []
        for i, r in enumerate(steps):
            t = sampled.get(i)
            bos, _ = self._cond(r)
            if bos is None:  # no speaker: text only
                outs.append(t)
                continue
            done = t is not None and (t in r.sampling["eos"] or r.generated + 1 >= r.sampling["max_new"])
            pages = list(r.emit)  # the step's positions plus two; what is not filled goes back
            extras = []
            # The speaker's text-bos vector goes between the prompt and the first reply vector.
            if r.generated == 1:
                extras.append(self._emit(self._token_vector(bos), pages))
            extras.append(self._emit(feeds[cu[i] : cu[i + 1]], pages))
            if done:
                if r.generated == 0:
                    extras.append(self._emit(self._token_vector(bos), pages))
                extras.append(self._emit(self._token_vector(self.text_eos), pages))
            outs.append(extras if t is None else (t, extras))
        return outs


HEADER = struct.Struct("<III")  # what an element is (0: a clip, 1: an image) and, for an image, its height and width


@dataclass
class Element:
    """One of a session's media for the encoder: the prompt token it opens, its bytes, its tokens, an image's merged grid."""

    token: int
    payload: bytes
    tokens: int
    grid: tuple[int, int] | None = None


class Encoder(Stepper):
    """The thinker's towers: a clip's samples or an image's pixels in, one thinker-sized vector per token out.

    A window over the session's media, a whole clip or image a step; each is one
    element whose length is its token count, and the step fills that many
    of its pages.  Log-mel frames and patches are made here, on the
    device, as the model's processor makes them.
    """

    def __init__(self, model: str, dtype: torch.dtype | None = None, max_batch_size: int = 8):
        from transformers import WhisperFeatureExtractor

        self.path = loader.resolve(model)
        thinker, _, _ = configs(self.path)
        self.audio, self.vision = thinker["audio_config"], thinker["vision_config"]
        if self.audio["output_dim"] != self.vision["out_hidden_size"]:
            raise ValueError("the towers do not share the thinker's width")
        self.audio_token, self.image_token = thinker["audio_token_index"], thinker["image_token_index"]
        self.boundaries = {
            self.audio_token: (thinker["audio_start_token_id"], thinker["audio_end_token_id"]),
            self.image_token: (thinker["vision_start_token_id"], thinker["vision_end_token_id"]),
        }
        self.dtype = dtype
        fe = WhisperFeatureExtractor.from_pretrained(self.path)
        self.rate, self.hop, self.n_fft = fe.sampling_rate, fe.hop_length, fe.n_fft
        # Three mel frames survive the convolution and pooling as one token.
        self.min_live_samples = 3 * self.hop
        self.seconds = fe.chunk_length  # the longest clip the processor takes
        self.filters = torch.from_numpy(fe.mel_filters).float()  # [bins, mels]
        with open(self.path / "preprocessor_config.json") as f:
            pp = json.load(f)
        self.patch, self.merge, self.temporal = pp["patch_size"], pp["merge_size"], pp["temporal_patch_size"]
        size = pp.get("size") or {}
        self.pixels = (pp.get("min_pixels") or size["shortest_edge"], pp.get("max_pixels") or size["longest_edge"])
        self.mean = torch.tensor(pp["image_mean"]).view(3, 1, 1)
        self.std = torch.tensor(pp["image_std"]).view(3, 1, 1)
        # A whole clip or image a step: a stride beyond any.
        self.manifest = Manifest(
            name="encoder",
            stride=1 << 20,
            max_num_batched_tokens=1 << 20,
            max_batch_size=max_batch_size,
            emit=self.audio["output_dim"] * (4 if dtype == torch.float32 else 2),
        )

    def clip(self, samples: np.ndarray) -> Element:
        """A clip at the encoder's rate, cut to the processor's window: a frame per hop, then the conv stride
        and the pooling halve the frames."""
        samples = samples[: self.seconds * self.rate]
        frames = -(-len(samples) // self.hop)
        tokens = ((frames - 1) // 2 + 1 - 2) // 2 + 1
        return Element(self.audio_token, HEADER.pack(0, 0, 0) + samples.astype(np.float32).tobytes(), tokens)

    image_patch_budgets = (64,)

    def live_markers(self, tokens: list[int]) -> list[int]:
        """Collapse template triples before splitting an open audio marker.
        Every fragment, including later images, gets exactly one pair on injection.
        """
        result = []
        i = 0
        while i < len(tokens):
            if i + 2 < len(tokens) and self.boundaries.get(tokens[i + 1]) == (tokens[i], tokens[i + 2]):
                result.append(tokens[i + 1])
                i += 3
            else:
                result.append(tokens[i])
                i += 1
        return result

    def fit(self, height: int, width: int, *, max_patches: int | None = None) -> tuple[int, int]:
        """The size an image is resized to: multiples of the merged patch, the aspect kept, within the pixel budget."""
        f = self.patch * self.merge
        lo, hi = self.pixels
        if max_patches is not None:
            if max_patches not in self.image_patch_budgets:
                raise ValueError("unsupported image patch budget")
            hi = min(hi, max_patches * f * f)
            lo = min(hi, lo)
        if max(height, width) / min(height, width) > 200:
            raise ValueError("an image's aspect ratio must be under 200")
        h, w = round(height / f) * f, round(width / f) * f
        if h * w > hi:
            beta = math.sqrt(height * width / hi)
            h, w = max(f, math.floor(height / beta / f) * f), max(f, math.floor(width / beta / f) * f)
        elif h * w < lo:
            beta = math.sqrt(lo / (height * width))
            h, w = math.ceil(height * beta / f) * f, math.ceil(width * beta / f) * f
        if max_patches is not None:
            h, w = max(h, f), max(w, f)
            if h * w > hi:
                if h >= w:
                    h = max(f, hi // (w * f) * f)
                else:
                    w = max(f, hi // (h * f) * f)
        return h, w

    def image(self, rgb: np.ndarray) -> Element:
        """An image at a size `fit` gave, RGB uint8 [height, width, 3]: one token per merged patch."""
        h, w, _ = rgb.shape
        f = self.patch * self.merge
        if h % f or w % f:
            raise ValueError(f"an image of {h}x{w} is not whole {f}-pixel merged patches")
        grid = (h // f, w // f)
        return Element(
            self.image_token,
            HEADER.pack(1, h, w) + np.ascontiguousarray(rgb, dtype=np.uint8).tobytes(),
            grid[0] * grid[1],
            grid,
        )

    def bind(self, b: Binding) -> None:
        from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
            Qwen2_5OmniAudioEncoderConfig,
            Qwen2_5OmniVisionEncoderConfig,
        )
        from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
            Qwen2_5OmniAudioEncoder,
            Qwen2_5OmniVisionEncoder,
        )

        self.device = b.device
        if self.dtype is None:
            self.dtype = torch.float32 if b.device.type == "cpu" else torch.bfloat16
        self.filters = self.filters.to(b.device)
        self.window = torch.hann_window(self.n_fft, periodic=True, device=b.device)
        self.mean, self.std = self.mean.to(b.device), self.std.to(b.device)
        self.ears = self._tower(
            Qwen2_5OmniAudioEncoder, Qwen2_5OmniAudioEncoderConfig.from_dict(self.audio), "thinker.audio_tower.", b
        )
        self.eyes = self._tower(
            Qwen2_5OmniVisionEncoder, Qwen2_5OmniVisionEncoderConfig.from_dict(self.vision), "thinker.visual.", b
        )
        self.emit_class = b.emit_class
        self.feeds = b.arena.pages(b.emit_class, (self.audio["output_dim"],), self.dtype)
        self.feed_ppc = self.feeds.shape[1]

    def _tower(self, cls, cfg, prefix: str, b: Binding):
        model = cls._from_config(cfg, attn_implementation="sdpa").eval()
        # Rotary frequencies stay float32 under a half-precision model, as transformers keeps them.
        rotary = {n: t.clone() for n, t in model.named_buffers() if n.endswith("inv_freq")}
        model.to(self.dtype)
        for n, t in rotary.items():
            owner, _, name = n.rpartition(".")
            model.get_submodule(owner)._buffers[name] = t
        model.requires_grad_(False)
        state = {name[len(prefix) :]: t for name, t in loader.tensors(self.path) if name.startswith(prefix)}
        missing, _ = model.load_state_dict(state, strict=False)
        if missing:
            raise ValueError(f"checkpoint lacks {missing[:5]}")
        model.run = adopt(model, b.arena)
        return model

    def mel(self, clip: torch.Tensor) -> torch.Tensor:
        """Whisper's log-mel frames [mels, frames] of a clip, as the model's processor extracts them.

        The processor pads to its window with zeros and keeps the clip's
        frames; a frame of zeros after the clip gives those same frames, and
        a clip that fills the window ends where the processor's buffer does.
        """
        n = clip.numel()
        frames = -(-n // self.hop)
        x = F.pad(
            clip.to(self.device, torch.float32, non_blocking=True),
            (0, max(0, min(self.n_fft, self.seconds * self.rate - n))),
        )
        power = torch.stft(x, self.n_fft, self.hop, window=self.window, return_complex=True)[:, :frames].abs() ** 2
        log = (self.filters.t() @ power).clamp(min=1e-10).log10()
        return (torch.maximum(log, log.max() - 8.0) + 4.0) / 4.0

    def patches(self, rgb: torch.Tensor) -> torch.Tensor:
        """An image's patches [patches, 3 * temporal * patch * patch] in merged-block order, normalized as the processor does."""
        h, w, _ = rgb.shape
        x = (rgb.to(self.device, torch.float32, non_blocking=True).permute(2, 0, 1) / 255 - self.mean) / self.std
        p, m, t = self.patch, self.merge, self.temporal
        gh, gw = h // p, w // p
        # Block row and column, row and column within the block, channel, pixels; the frame repeated in time.
        x = x.view(3, gh // m, m, p, gw // m, m, p).permute(1, 4, 2, 5, 0, 3, 6)
        x = x.unsqueeze(5).expand(-1, -1, -1, -1, -1, t, -1, -1)
        return x.reshape(gh * gw, 3 * t * p * p)

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        outs = []
        for r in steps:
            pages = list(r.emit)
            elems = []
            for _, n, (_, data) in r.elements:
                kind, h, w = HEADER.unpack_from(data)
                body = bytearray(memoryview(data)[HEADER.size :])
                if kind == 0:
                    mel = self.mel(torch.frombuffer(body, dtype=torch.float32)).to(self.dtype)
                    lens = torch.tensor([mel.shape[1]]).to(self.device, non_blocking=True)
                    # Older transformers encoders require the post-convolution length.
                    out = self.ears(
                        input_features=mel, feature_lens=lens, aftercnn_lens=(lens + 1) // 2
                    ).last_hidden_state
                else:
                    rgb = torch.frombuffer(body, dtype=torch.uint8).view(h, w, 3)
                    grid = torch.tensor([[1, h // self.patch, w // self.patch]]).to(self.device, non_blocking=True)
                    out = self.eyes(self.patches(rgb).to(self.dtype), grid_thw=grid).pooler_output
                if out.shape[0] != n:
                    raise ValueError(f"an element of {len(body)} bytes is {out.shape[0]} tokens, not {n}")
                mine, pages = pages[:n], pages[n:]
                idx = torch.tensor(mine).to(self.device, non_blocking=True)
                self.feeds[idx // self.feed_ppc, idx % self.feed_ppc] = out.to(self.dtype)
                elems.append((("pages", self.emit_class, mine), n))
            outs.append(elems)
        return outs


class TalkerLM(Llama):
    """The talker's decoder: codec embeddings in the thinker's width, projected into its own."""

    use_graphs = False
    head = "codec_head.weight"

    def __init__(self, model: str, embedding_size: int, **kw):
        self.embedding_size = embedding_size
        super().__init__(model, **kw)

    def _shapes(self):
        shapes = [(n, (self.cfg.vocab, self.embedding_size)) if n == "embed" else (n, s) for n, s in super()._shapes()]
        return shapes + [("proj.w", (self.cfg.hidden, self.embedding_size)), ("proj.b", (self.cfg.hidden,))]

    def _targets(self):
        t = super()._targets()
        t[self.prefix + "thinker_to_talker_proj.weight"] = self.w["proj.w"]
        t[self.prefix + "thinker_to_talker_proj.bias"] = self.w["proj.b"]
        return t


class Talker(Stepper):
    """Codec-token decoder fed by the thinker's vectors."""

    def __init__(
        self,
        model: str,
        dtype: torch.dtype | None = None,
        tokens_per_page: int = 16,
        max_num_batched_tokens: int = 4096,
        max_batch_size: int = 64,
        thinker: str = "thinker",
    ):
        path = loader.resolve(model)
        _, talker, _ = configs(path)
        self.thinker = thinker
        self.codec_bos = talker["tts_codec_start_token_id"]
        self.codec_pad = talker["tts_codec_pad_token_id"]
        self.codec_mask = talker["tts_codec_mask_token_id"]
        self.text_pad = talker["tts_text_pad_token_id"]
        self.sampling = {**TALKER_SAMPLING, "eos": [self.codec_pad, talker["tts_codec_end_token_id"]]}
        self.lm = TalkerLM(
            model,
            talker["embedding_size"],
            name="talker",
            dtype=dtype,
            tokens_per_page=tokens_per_page,
            max_num_batched_tokens=max_num_batched_tokens,
            max_batch_size=max_batch_size,
            config=talker_text_config(talker),
            prefix="talker.",
        )
        m = self.lm.manifest
        self.manifest = Manifest(
            name=m.name,
            autoregressive=True,
            max_num_batched_tokens=m.max_num_batched_tokens,
            max_batch_size=m.max_batch_size,
            kv_page_bytes=m.kv_page_bytes,
            tokens_per_page=m.tokens_per_page,
            state_bytes_per_token=m.state_bytes_per_token,
        )

    def bind(self, b: Binding) -> None:
        lm = self.lm
        lm.bind(b)
        self.device = b.device
        self.dtype = lm.dtype
        # The thinker's pages.  Its decode graphs read them in place: the talker shares the thinker's device.
        bytes_per_vector = lm.embedding_size * lm.w["embed"].element_size()
        emit = b.arena.named[f"{self.thinker}.emit"]
        theirs = b.arena.page_bytes(emit)
        if theirs != bytes_per_vector:
            raise ValueError(f"{self.thinker} emits {theirs}-byte pages, the talker reads {bytes_per_vector}-byte ones")
        if b.arena.of(emit) is not b.arena:
            raise ValueError(f"the talker runs on {self.thinker}'s device")
        self.feeds = b.arena.pages(emit, (lm.embedding_size,), self.dtype)
        self.feed_ppc = self.feeds.shape[1]
        # One page holds the thinker's embedding of its text-pad token: rows past the reply point at it,
        # so every decode row has a page.
        for name, tensor in loader.tensors(lm.path):
            if name == "thinker.model.embed_tokens.weight":
                pad_vector = tensor[self.text_pad].to(b.device, self.dtype)
                break
        else:
            raise ValueError("checkpoint lacks thinker.model.embed_tokens.weight")
        self.pad_page = b.arena.core.alloc(b.arena.page_class("talker.pad", bytes_per_vector), 1)[0]
        self.feeds[self.pad_page // self.feed_ppc, self.pad_page % self.feed_ppc] = pad_vector
        self.graphs = None
        if b.device.type == "cuda":
            scratch = b.arena.core.alloc(b.kv_class, 1)[0]
            max_pages = min(-(-lm.cfg.max_position // lm.tpp), 8192)
            self.graphs = DecodeGraphs(
                self._decode,
                b.device,
                lm.manifest.max_batch_size,
                max_pages,
                lm.tpp,
                lm.ppc,
                scratch,
                pad_page=self.pad_page,
            )
            self.graphs.capture()

    def _vectors(self, pages) -> torch.Tensor:
        idx = torch.as_tensor(pages, device=self.device)
        return self.feeds[idx // self.feed_ppc, idx % self.feed_ppc]

    def _decode(self, batch: ArBatch) -> torch.Tensor:
        """One codec token per row: its embedding plus the row's vector, projected into the decoder."""
        lm = self.lm
        x = lm.w["embed"][batch.input_ids] + self._vectors(batch.feed)
        return lm.forward(batch, embeds=F.linear(x, lm.w["proj.w"], lm.w["proj.b"]))

    def _codec_context(self, r) -> list[int]:
        """The codec-side ids transformers would have seen, for the repetition penalty."""
        generated = [t for t in r.context if t >= 0] + [t for t in r.tokens if t >= 0]
        return [self.codec_mask] * (r.warmup - 2) + [self.codec_pad, self.codec_bos] + generated

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        lm = self.lm
        if self.graphs is not None and all(r.start >= r.warmup for r in steps) and self.graphs.fits(steps):
            logits = self.graphs.run(steps)
            sm = Sampling.build(steps, self.device)
        else:
            batch = ArBatch.build(steps, lm.tpp, lm.ppc, self.device)
            x = torch.empty(batch.input_ids.shape[0], lm.embedding_size, dtype=self.dtype, device=self.device)
            cu = batch.cu_seqlens_q.tolist()
            for i, r in enumerate(steps):
                s, e = cu[i], cu[i + 1]
                if r.start < r.warmup:
                    # Prompt chunk: thinker vectors, with codec pad and bos added to the last two positions.
                    v = self._vectors(r.embeds).clone()
                    for pos, tok in ((r.warmup - 2, self.codec_pad), (r.warmup - 1, self.codec_bos)):
                        if r.start <= pos < r.start + len(r.tokens):
                            v[pos - r.start] += lm.w["embed"][tok]
                    x[s:e] = v
                else:
                    x[s:e] = lm.w["embed"][batch.input_ids[s:e]] + self._vectors(
                        [r.embeds[0] if r.embeds else self.pad_page]
                    )
            logits = lm.forward(batch, embeds=F.linear(x, lm.w["proj.w"], lm.w["proj.b"]))
            sm = batch.sampling
        outs: list = [None] * len(steps)
        if sm.rows:
            sm.seen = [self._codec_context(steps[i]) for i in sm.rows]
            penalize(logits, sm)
            logits[:, self.codec_bos] = float("-inf")
            for row, tok in zip(sm.rows, sample(logits, sm).tolist()):
                outs[row] = tok
        return outs


#: Codes of context around a chunk.  The DiT attends two 24-frame blocks back and one ahead (12 codes per
#: block) and the vocoder's receptive field is within MARGIN codes; a chunk's mel is computed with both and the
#: audio is cut to the chunk, so chunked and whole-sequence synthesis agree.
MARGIN = 24
LEFT, RIGHT = 24 + MARGIN, 12 + MARGIN


@dataclass
class Chunk:
    """One row's synthesis in a step: codes with their context, the span [start, end) to voice, the voice,
    whether the codes run RIGHT past the span (so a padded forward is exact), and the starting noise."""

    codes: list[int]
    start: int
    end: int
    name: str
    whole: bool
    noise: torch.Tensor | None


class Token2Wav(Stepper):
    """Codec tokens to 24 kHz PCM16 in chunks, through transformers' flow-matching DiT and BigVGAN.

    A window of `chunk` codes and LEFT + RIGHT before them: each step turns the codes that arrived since
    the last one into audio, held back by RIGHT codes so their context exists; the final step takes the
    tail.  The first chunk voices `first` codes, for the first audio; the next ones grow to `chunk`.  The sampling loop is ours (same math as transformers' `sample`), so on CUDA the whole chunks
    of one voice in a step run through one captured graph for their number, their codes padded to one
    shape: the pad sits beyond the chunk's lookahead and changes nothing it keeps.
    """

    context = LEFT + RIGHT

    def __init__(
        self,
        model: str,
        chunk: int = 120,
        first: int = 24,
        steps: int = 10,
        guidance: float = 0.5,
        sway: float = -1.0,
        dit_dtype: torch.dtype | None = None,
    ):
        """`dit_dtype`: the DiT's weights and matmuls (the ODE state stays float32).  bf16 is 1.3-1.4x faster
        on an A10, its mel 0.3 % off float32's, but the waveform only 8-16 dB from it: float32 by default."""
        self.path = loader.resolve(model)
        self.dit_dtype = dit_dtype
        self.chunk = chunk
        self.first = first
        # The first step waits for the first chunk and the RIGHT codes held back for its context.
        self.manifest = Manifest(
            name="token2wav",
            stride=chunk,
            lookback=self.context,
            first=first + RIGHT if first else 0,
            max_num_batched_tokens=1 << 20,
            max_batch_size=4,
            own_worker=True,
        )
        self.steps = steps
        self.guidance = guidance
        self.sway = sway
        self.speakers = speakers(self.path)
        self.names = list(self.speakers)

    def bind(self, b: Binding) -> None:
        from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniToken2WavConfig
        from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniToken2WavModel

        _, talker, t2w = configs(self.path)
        self.eos = {talker["tts_codec_pad_token_id"], talker["tts_codec_end_token_id"]}
        cfg = Qwen2_5OmniToken2WavConfig.from_dict(t2w)
        self.model = (
            Qwen2_5OmniToken2WavModel._from_config(cfg, attn_implementation="sdpa").float().eval().requires_grad_(False)
        )
        state = {name[len("token2wav.") :]: t for name, t in loader.tensors(self.path) if name.startswith("token2wav.")}
        # The checkpoint also carries buffers the module recomputes (RoPE tables); only a missing weight is an error.
        missing, _ = self.model.load_state_dict(state, strict=False)
        if missing:
            raise ValueError(f"checkpoint lacks {missing[:5]}")
        if self.dit_dtype is None:
            self.dit_dtype = torch.float32
        dit = self.model.code2wav_dit_model
        # The DiT in half precision; its rotary frequencies stay float32, the vocoder float32.
        rotary = {n: t.clone() for n, t in dit.named_buffers() if n.endswith("inv_freq")}
        dit.to(self.dit_dtype)
        for n, t in rotary.items():
            owner, _, name = n.rpartition(".")
            dit.get_submodule(owner)._buffers[name] = t
        self.run = adopt(self.model, b.arena)
        self.device = b.device
        self.samples_per_code = math.prod(cfg.bigvgan_config.upsample_rates) * cfg.dit_config.repeats
        # Chunks and their context must start on DiT blocks for the chunked result to be the whole one.
        block = cfg.dit_config.block_size // cfg.dit_config.repeats
        if self.chunk % block or self.context % block or self.first % block:
            raise ValueError(
                f"chunk ({self.chunk}), first ({self.first}) and context ({self.context}) must be multiples of {block} codes"
            )
        self.masks: dict[tuple, torch.Tensor] = {}
        encoder = self.model.code2wav_dit_model.input_embed.spk_encoder
        with torch.inference_mode():
            for spk in self.speakers.values():
                for k in ("cond", "ref_mel"):
                    spk[k] = spk[k].to(b.device).float()
                # The speaker encoder's output for this voice and for the null (zero) mel, once.
                with self.precision():
                    spk["enc"] = encoder(
                        torch.cat([spk["ref_mel"], torch.zeros_like(spk["ref_mel"])]).to(self.dit_dtype)
                    )
        # The schedule: linspace(0, 1) bent by the sway coefficient, as transformers does it.
        t = torch.linspace(0, 1, self.steps, dtype=torch.float32)
        t += self.sway * (torch.cos(torch.pi / 2 * t) - 1 + t)
        self.times = [x.to(b.device) for x in t]
        # Captured forwards per voice, batch bucket and length; the graphs share one pool, since they never run
        # together.  The lengths are those the growing chunks take, so a short first chunk costs what it is.
        self.graphs: dict[tuple[str, int, int], tuple] = {}
        self.buckets = [n for n in (1, 2, 4, 8) if n <= self.manifest.max_batch_size]
        self.lengths = self.manifest.windows()
        if b.device.type == "cuda":
            self.pool = torch.cuda.graph_pool_handle()
            for name in self.names:
                for bucket in self.buckets:
                    for length in self.lengths:
                        self._capture(name, bucket, length)

    @contextlib.contextmanager
    def precision(self):
        """The DiT's matmuls are the cost of a chunk: in its half precision under autocast, or in float32
        through TF32, which keeps float32's range at tensor-core speed."""
        if self.dit_dtype != torch.float32:
            with torch.autocast(self.device.type, dtype=self.dit_dtype, cache_enabled=False):
                yield
            return
        was = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            yield
        finally:
            torch.backends.cuda.matmul.allow_tf32 = was

    def noise(self, seed: int, lo: int, n: int) -> torch.Tensor:
        """The starting noise of codes [lo, lo + n): a function of the seed and the position, so a chunk starts
        from what the whole sequence would, whatever came before it.  The seed is the one the session named after
        its voice in its cond, or the session itself."""
        dit = self.model.code2wav_dit_model
        g = torch.Generator(device=self.device).manual_seed(seed)
        z = torch.randn(1, (lo + n) * dit.repeats, dit.mel_dim, generator=g, device=self.device)
        return z[0, lo * dit.repeats :]

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        outs: list = [[] for _ in steps]
        chunks, owners = [], []
        for i, r in enumerate(steps):
            codes = [t for _, _, (_, v) in r.elements for t in v]
            base = r.from_pos
            stop = base + next((i for i, t in enumerate(codes) if t in self.eos), len(codes))
            # This step's chunk: what arrived since the last one, less the RIGHT codes held back for context.
            start = max(r.to_pos - r.fresh - RIGHT, 0)
            end = min(r.to_pos if r.last else r.to_pos - RIGHT, stop)
            if end <= start:
                continue
            lo, hi = max(base, start - LEFT), min(stop, end + RIGHT)
            voice, *seed = r.cond[1] if r.cond else [0]
            name = self.names[voice]
            chunks.append(
                Chunk(
                    codes[lo - base : hi - base],
                    start - lo,
                    end - lo,
                    name,
                    hi == end + RIGHT,
                    self.noise(seed[0] if seed else r.session, lo, hi - lo),
                )
            )
            owners.append(i)
        for i, c, pcm in zip(owners, chunks, self.synthesize(chunks)):
            outs[i] = [(("bytes", pcm), (c.end - c.start) * self.samples_per_code)]
        return outs

    def synthesize(self, chunks: list[Chunk]) -> list[bytes]:
        """PCM16 of every chunk's span, each voiced with the rest of its codes as context.

        Whole chunks of one voice (their codes end RIGHT past the span, so a
        padded forward is exact) go through the DiT together, up to the
        stepper's rows at a time, and through the vocoder together where
        their spans match; the others go one by one.
        """
        mels: list = [None] * len(chunks)
        groups: dict = {}
        for i, c in enumerate(chunks):
            key = c.name if c.whole and len(c.codes) <= self.lengths[-1] else (c.name, i)
            groups.setdefault(key, []).append(i)
        for key, idx in groups.items():
            for lo in range(0, len(idx), self.manifest.max_batch_size):
                some = idx[lo : lo + self.manifest.max_batch_size]
                for i, m in zip(some, self.mel([chunks[i] for i in some], isinstance(key, str) and bool(self.graphs))):
                    mels[i] = m
        out: list = [None] * len(chunks)
        # The vocoder takes equal spans together: a middle chunk's span is always the same.
        spans: dict = {}
        for i, c in enumerate(chunks):
            lo, hi = max(0, c.start - MARGIN), min(len(c.codes), c.end + MARGIN)
            spans.setdefault(hi - lo, []).append((i, lo, hi))
        for same in spans.values():
            mel = torch.cat([mels[i][:, :, 2 * lo : 2 * hi] for i, lo, hi in same])
            wavs = self.model.code2wav_bigvgan_model(mel).reshape(len(same), -1)
            for (i, lo, _), wav in zip(same, wavs):
                c = chunks[i]
                wav = wav[(c.start - lo) * self.samples_per_code : (c.end - lo) * self.samples_per_code]
                out[i] = (wav.clamp(-1, 1) * 32767).to(torch.int16).cpu().numpy().tobytes()
        return out

    def velocity(self, x: torch.Tensor, t: torch.Tensor, codes: torch.Tensor, spk: dict) -> torch.Tensor:
        """The guided flow at time t for a batch: the DiT with classifier-free guidance (conditioned rows, then null).

        transformers' forward, with the speaker encoder run once per speaker
        (`spk["enc"]`) and attention done per block: a position attends to its
        24-frame block and the blocks a layer looks back and ahead, nothing else.
        """
        dit = self.model.code2wav_dit_model
        B, T, _ = x.shape
        temb = dit.time_embed(t.repeat(2 * B))
        code_emb = torch.cat([dit.text_embed(codes), dit.text_embed(codes, drop_code=True)])
        voice = spk["cond"].unsqueeze(1).expand(B, T, -1)
        voice = torch.cat([voice, torch.zeros_like(voice)])
        enc = spk["enc"].repeat_interleave(B, 0).unsqueeze(1).expand(2 * B, T, -1)
        h = dit.input_embed.proj(torch.cat((torch.cat([x, x]), enc, code_emb, voice), dim=-1))
        padded = -(-T // dit.block_size) * dit.block_size  # attention pads the last block
        cos, sin = dit.rotary_embed(h, torch.arange(padded, device=x.device)[None].repeat(2 * B, 1))
        for layer in dit.transformer_blocks:
            norm, gate_msa, shift_mlp, scale_mlp, gate_mlp = layer.attn_norm(h, emb=temb)
            h = h + gate_msa.unsqueeze(1) * self._attention(layer, norm, cos, sin)
            norm = layer.ff_norm(h) * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
            h = h + gate_mlp.unsqueeze(1) * layer.ff(norm)
        out = dit.proj_out(dit.norm_out(h, temb)).float()
        guided, null = out.chunk(2)
        return guided + (guided - null) * self.guidance

    def _attention(self, layer, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as omni

        attn, bs = layer.attn, self.model.code2wav_dit_model.block_size
        back, ahead = layer.look_backward_block, layer.look_ahead_block
        B, T, _ = x.shape
        H = attn.heads
        D = attn.inner_dim // H
        nb = -(-T // bs)
        pad = nb * bs - T
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        q = attn.to_q(x).view(B, nb, bs, H, D).transpose(1, 3)  # [B, H, bs, nb, D]: heads first, blocks inside
        k = attn.to_k(x).view(B, nb, bs, H, D).transpose(1, 3)
        v = attn.to_v(x).view(B, nb, bs, H, D).transpose(1, 3)
        q, k, v = (z.transpose(2, 3) for z in (q, k, v))  # [B, H, nb, bs, D]
        # Older transformers rotates interleaved channels directly. Newer versions split them first.
        q0, k0 = (z[:, :1].reshape(B, 1, nb * bs, D) for z in (q, k))
        if hasattr(omni, "deinterleave_head_dim"):
            q0, k0 = omni.deinterleave_head_dim(q0), omni.deinterleave_head_dim(k0)
        q0, k0 = omni.apply_rotary_pos_emb(q0, k0, cos, sin)
        q = torch.cat([q0.view(B, 1, nb, bs, D), q[:, 1:]], dim=1)
        k = torch.cat([k0.view(B, 1, nb, bs, D), k[:, 1:]], dim=1)
        # Keys of block i: blocks i - back .. i + ahead, missing ones masked.
        if back or ahead:
            k = torch.cat([self._shift(k, o) for o in range(-back, ahead + 1)], dim=3)
            v = torch.cat([self._shift(v, o) for o in range(-back, ahead + 1)], dim=3)
        scores = (q @ k.transpose(-1, -2)) * D**-0.5
        scores = scores.masked_fill(~self._valid(T, back, ahead), float("-inf"))
        out = (scores.softmax(-1) @ v).transpose(2, 3).transpose(1, 3).reshape(B, nb * bs, H * D)[:, :T]
        return attn.to_out[0](out)

    @staticmethod
    def _shift(z: torch.Tensor, o: int) -> torch.Tensor:
        """Block i of the result is block i + o of z, zeros past either end."""
        if o == 0:
            return z
        pad = torch.zeros_like(z[:, :, : abs(o)])
        return torch.cat([z[:, :, o:], pad], dim=2) if o > 0 else torch.cat([pad, z[:, :, :o]], dim=2)

    def _valid(self, T: int, back: int, ahead: int) -> torch.Tensor:
        """[blocks, 1, window] mask: which keys of a block's window exist."""
        key = (T, back, ahead)
        if key not in self.masks:
            bs = self.model.code2wav_dit_model.block_size
            nb = -(-T // bs)
            pos = torch.arange(nb * bs, device=self.device).view(nb, bs)
            windows = [self._shift(pos[None, None], o)[0, 0] for o in range(-back, ahead + 1)]
            exists = [
                (self._shift(torch.ones(1, 1, nb, 1, device=self.device), o)[0, 0] > 0).expand(nb, bs)
                for o in range(-back, ahead + 1)
            ]
            valid = torch.cat([e & (w < T) for w, e in zip(windows, exists)], dim=1)
            self.masks[key] = valid[:, None, :]
        return self.masks[key]

    def mel(self, chunks: list[Chunk], graph: bool = False) -> list[torch.Tensor]:
        """Mel [1, mel_dim, 2 * codes] of every chunk (one voice), from its noise, by flow matching with
        classifier-free guidance.

        Runge-Kutta's 3/8 rule over the sway-bent schedule: what transformers'
        `sample` computes, without the host-side comparisons that keep it out
        of a CUDA graph.  The chunks are padded to one length, their pads
        zero at every evaluation; with `graph`, every velocity is one replay
        of the voice's captured forward for the batch's bucket.
        """
        dit = self.model.code2wav_dit_model
        spk = self.speakers[chunks[0].name]
        B = len(chunks)
        lens = [len(c.codes) for c in chunks]
        bucket = next(b for b in self.buckets if b >= B) if graph and self.buckets else B
        T = next(n for n in self.lengths if n >= max(lens)) if graph else max(lens)
        codes = torch.zeros(bucket, T, dtype=torch.int64, device=self.device)
        x = torch.zeros(bucket, T * dit.repeats, dit.mel_dim, device=self.device)
        keep = torch.zeros(bucket, T * dit.repeats, 1, device=self.device)
        for i, c in enumerate(chunks):
            codes[i, : lens[i]] = torch.tensor(c.codes, device=self.device)
            frames = lens[i] * dit.repeats
            x[i, :frames] = (
                torch.randn(frames, dit.mel_dim, device=self.device) if c.noise is None else c.noise[:frames]
            )
            keep[i, :frames] = 1
        if graph:
            g, buf_codes, buf_x, buf_t, out = self.graphs[(chunks[0].name, bucket, T)]
            buf_codes.copy_(codes)

            def f(t, x):
                buf_x.copy_(x)
                buf_t.copy_(t)
                g.replay()
                return out * keep
        else:
            f = lambda t, x: self.velocity(x, t, codes, spk) * keep  # noqa: E731
        with self.precision():
            for t0, t1 in zip(self.times[:-1], self.times[1:]):
                dt = t1 - t0
                k1 = f(t0, x)
                k2 = f(t0 + dt / 3, x + dt * k1 / 3)
                k3 = f(t0 + dt * 2 / 3, x + dt * (k2 - k1 / 3))
                k4 = f(t1, x + dt * (k1 - k2 + k3))
                x = x + (k1 + 3 * (k2 + k3) + k4) * dt / 8
        return [x[i : i + 1, : n * dit.repeats].permute(0, 2, 1) for i, n in enumerate(lens)]

    @torch.inference_mode()
    def _capture(self, name: str, bucket: int, pad_to: int) -> None:
        """One velocity forward over static codes, state and time for `bucket` chunks of one voice."""
        dit = self.model.code2wav_dit_model
        spk = self.speakers[name]
        codes = torch.zeros(bucket, pad_to, dtype=torch.int64, device=self.device)
        x = torch.zeros(bucket, pad_to * dit.repeats, dit.mel_dim, device=self.device)
        t = torch.zeros((), device=self.device)
        with self.precision():
            self.velocity(x, t, codes, spk)  # warm up outside the capture
            torch.cuda.synchronize(self.device)
            graph = torch.cuda.CUDAGraph()
            with capturing(graph, self.device, self.pool):
                out = self.velocity(x, t, codes, spk)
        self.graphs[(name, bucket, pad_to)] = (graph, codes, x, t, out)
