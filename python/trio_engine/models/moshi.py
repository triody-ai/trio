"""Moshi: full-duplex speech, a frame of codes a step, as kyutai serves it and as NVIDIA's PersonaPlex does.

Three steppers over one microphone stream.  `MimiEncoder` turns every
80 ms frame of the user's PCM into a page of eight codes; `Moshi` reads
one page a step and says a text token and eight codes of its own, the
temporal transformer (7B, a Llama) deciding and the depformer (a small
transformer run afresh every frame, its own weights for every codebook)
spelling the codes out; `MimiDecoder` turns the codes back into PCM.

The model is fed a column a frame of its text, its eight codebooks and the
user's eight, each stream `DELAYS` frames late, so a step sees the user's
frame and its own, which is why it can keep talking while it listens.  That
bookkeeping is a `DelayBuffer`, one per session; the reference
implementation's cache, a column a frame.

The two checkpoints are one model served two ways, and what differs is
data (`MoshiConfig`, chosen by the checkpoint's config.json as kyutai's
loader chooses): how long a call is kept in mind, how late a step reads
the column of what it heard, and whether a call opens with a system
prompt.  PersonaPlex's does: a voice (frames of a speaker, kept as the
embeddings they became), half a second of silence, a text prompt a token a
frame, and half a second more, which the model never samples over.  The
prompt is the node's prompt, prefilled in one batch; its tokens are
indices into those embeddings.  Moshi's speaks in the voice it was
trained in, and opens on the first frame heard.

Mimi runs as kyutai ships it (the `moshi` package), on a batch of slots
with a slot a session, so one call encodes every live microphone: a
session's state stays its own through the package's execution masks.
"""

from __future__ import annotations

import copy
import heapq
import json
import tarfile
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..batch import ArBatch, Sampling
from ..graph import PREFILL_BUCKETS, DecodeGraphs, PrefillGraphs, capturing, ladder, position_rows
from ..kernels import select
from ..kernels.sample import sample
from ..stepper import Binding, Manifest, Stepper
from . import loader
from .llama import Llama

SAMPLE_RATE = 24000
FRAME_RATE = 12.5
#: Samples of PCM in a frame: a position of the microphone and of the speaker.
FRAME = 1920
CODEBOOKS = 8
#: Streams the model reads, in order: its text, its eight codebooks, the user's eight.
STREAMS = 1 + 2 * CODEBOOKS
#: Frames each stream is fed late: the first codebook of a frame is heard with it, the rest a frame later.
DELAYS = (0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1)
TEXT_PAD = 3
#: A frame of silence and the sine the user's side plays while the model is prompted, as Mimi codes them.
SILENCE = (948, 243, 1178, 546, 1736, 1030, 1978, 2008)
SINE = (430, 1268, 381, 1611, 1095, 1495, 56, 472)
#: Half a second of silence either side of the text prompt.
SILENCE_FRAMES = int(0.5 * FRAME_RATE)
PREFILL_ROWS = 16  # the rows of prompt a prefill graph is captured for

MOSHI_NAME = "model.safetensors"
MIMI_NAME = "tokenizer-e351c8d8-checkpoint125.safetensors"
TOKENIZER_NAME = "tokenizer_spm_32k_3.model"
VOICES_NAME = "voices.tgz"

#: What the depformer samples with, when the row samples at all (the reference server's defaults).
AUDIO_TEMPERATURE, AUDIO_TOP_K = 0.8, 250
#: What the text samples with by default (the reference server's), and the token that ends a conversation: the
#: text stream's initial token, which the model never says, said by the stepper when the microphone has closed.
SAMPLING = {"temperature": 0.7, "top_k": 25, "top_p": 1.0, "repetition_penalty": 1.0, "max_new": 1 << 30}


@dataclass(frozen=True)
class MoshiConfig:
    """Moshi 7B as kyutai ships it (`moshi.models.loaders._lm_kwargs`); `KINDS` says how each checkpoint differs,
    and a `moshi.json` beside the weights overrides, for small test models."""

    dim: int = 4096
    layers: int = 32
    heads: int = 32
    #: The gating MLP's inner width (half of `linear_in`'s rows).
    ffn: int = 11264
    text_card: int = 32000
    card: int = 2048
    dep_dim: int = 1024
    dep_layers: int = 6
    dep_heads: int = 16
    dep_ffn: int = 2816
    #: Frames of attention: the reference's ring of keys and values.
    context: int = 3000
    eps: float = 1e-8
    rope_theta: float = 10000.0
    #: How many frames late a step reads the column of the frame it is given, as the loop the checkpoint's makers
    #: serve it with does, which trio follows token for token: kyutai's reads it at once (0), PersonaPlex's on
    #: the next frame (1, its `LMGen.prepare_step_input`).  The columns are the same either way; only when.
    lag: int = 0
    #: Whether a call opens with a system prompt, a voice and a role, as the checkpoint was trained to.
    system_prompt: bool = False

    @classmethod
    def load(cls, path: Path) -> MoshiConfig:
        """The checkpoint's kind by its config.json, as kyutai's loader tells it (none: Moshi), then `moshi.json`."""
        kind = (
            json.loads((path / "config.json").read_text()).get("model_type")
            if (path / "config.json").exists()
            else None
        )
        f = path / "moshi.json"
        return replace(KINDS.get(kind, KINDS["moshi"]), **(json.loads(f.read_text()) if f.exists() else {}))

    @property
    def text_initial(self) -> int:
        return self.text_card

    @property
    def audio_initial(self) -> int:
        return self.card


#: Each checkpoint as it is served by its makers: kyutai's Moshi (moshiko, moshika) and NVIDIA's PersonaPlex, a
#: fine-tune of it with a window of 2048 frames, a system prompt, and a loop that reads a frame late.
KINDS = {
    "moshi": MoshiConfig(),
    "personaplex": MoshiConfig(context=2048, lag=1, system_prompt=True),
}


class DelayBuffer:
    """A session's delay buffer: the column of tokens the model is fed next, from what it and the user last said,
    each stream `DELAYS` frames late.  A frame is a column; `frame` writes what is given and reads the column
    `lag` frames back, `close` writes what was sampled into the column after it.  The reference's `cache` and
    `provided`, a session's own."""

    COLUMNS = max(DELAYS) + 3

    def __init__(self, cfg: MoshiConfig):
        self.cfg = cfg
        self.cache = np.full((STREAMS, self.COLUMNS), -2, dtype=np.int64)
        self.provided = np.zeros((STREAMS, self.COLUMNS), dtype=bool)
        self.offset = 0
        self.initial = np.array([cfg.text_initial] + [cfg.audio_initial] * (2 * CODEBOOKS), dtype=np.int64)
        self.read = self.target = 0

    def put(self, k: int, token: int) -> None:
        at = (self.offset + DELAYS[k]) % self.COLUMNS
        self.cache[k, at] = token
        self.provided[k, at] = True

    def frame(self, user=None, moshi=None, text: int | None = None) -> np.ndarray | None:
        """Give this frame's user codes (and, in the prompt, the model's codes and text), and read the model's
        input: the column `lag` frames back, every stream at its delay.  None while there is no such column."""
        for q, tok in enumerate(user if user is not None else ()):
            self.put(1 + CODEBOOKS + q, int(tok))
        for q, tok in enumerate(moshi if moshi is not None else ()):
            self.put(1 + q, int(tok))
        if text is not None:
            self.put(0, int(text))
        for k, delay in enumerate(DELAYS):
            if self.offset <= delay:
                self.cache[k, self.offset % self.COLUMNS] = self.initial[k]
                self.provided[k, self.offset % self.COLUMNS] = True
        if self.offset < self.cfg.lag:
            self.offset += 1
            return None
        self.read = (self.offset - self.cfg.lag) % self.COLUMNS
        self.target = (self.read + 1) % self.COLUMNS
        return self.cache[:, self.read].copy()

    def forced(self) -> tuple[np.ndarray, np.ndarray]:
        """The column being written: its tokens and which of them were given rather than left to the model."""
        return self.cache[:, self.target], self.provided[:, self.target]

    def copy(self) -> DelayBuffer:
        """Another session's, from here on its own."""
        other = copy.copy(self)
        other.cache, other.provided = self.cache.copy(), self.provided.copy()
        return other

    def advance(self) -> None:
        """The frame is over without the model: what was read is spent."""
        self.provided[:, self.read] = False
        self.offset += 1

    def close(self, text: int, codes) -> np.ndarray:
        """The model said `text` and `codes` for the column being written, where nothing was given; returns the
        frame now complete: text, then the eight codebooks, each from its own delay."""
        self.provided[:, self.read] = False
        said = np.concatenate(([text], np.asarray(codes, dtype=np.int64)))
        for k in range(1 + CODEBOOKS):
            if not self.provided[k, self.target]:
                self.cache[k, self.target] = said[k]
        out = np.array([self.cache[k, (self.read + DELAYS[k]) % self.COLUMNS] for k in range(1 + CODEBOOKS)])
        self.offset += 1
        return spoken(out[None], self.cfg.card)[0]


def spoken(frames: np.ndarray, card: int) -> np.ndarray:
    """Frames [B, 1 + CODEBOOKS] as the decoder is given them: one whose codebooks are not all said yet (a
    call's first, where nothing came before it to delay) is a frame of silence, as the reference sends none."""
    frames[(frames[:, 1:] >= card).any(axis=1), 1:] = SILENCE
    return frames


class DelayBuffers:
    """Every delay's delay buffer in one table, so a step's rows are fed and closed in a handful of array
    operations rather than a loop: `cache` [slots, STREAMS, COLUMNS], `provided` and `offset` beside it.  A
    `DelayBuffer` runs the prompt on its own and `joins` the table for the conversation."""

    def __init__(self, slots: int, cfg: MoshiConfig):
        self.cfg = cfg
        c = DelayBuffer.COLUMNS
        self.cache = np.full((slots, STREAMS, c), -2, dtype=np.int64)
        self.provided = np.zeros((slots, STREAMS, c), dtype=bool)
        self.offset = np.zeros(slots, dtype=np.int64)
        self.free = list(range(slots))
        self.of: dict[int, int] = {}
        self.delays = np.array(DELAYS)
        self.initial = np.array([cfg.text_initial] + [cfg.audio_initial] * (2 * CODEBOOKS), dtype=np.int64)
        self.read = np.zeros(slots, dtype=np.int64)
        self.target = np.zeros(slots, dtype=np.int64)

    def join(self, session: int, delay: DelayBuffer) -> int:
        if not self.free:
            raise RuntimeError(f"{len(self.of)} delays is all the table holds")
        s = self.free.pop()
        self.cache[s] = delay.cache
        self.provided[s] = delay.provided
        self.offset[s] = delay.offset
        self.of[session] = s
        return s

    def leave(self, session: int) -> None:
        s = self.of.pop(session, None)
        if s is not None:
            self.free.append(s)

    def frame(self, slots: np.ndarray, user: np.ndarray) -> np.ndarray:
        """Give the rows at `slots` their user codes [B, CODEBOOKS] and read their model inputs [B, STREAMS]."""
        c = DelayBuffer.COLUMNS
        off = self.offset[slots]
        for q in range(CODEBOOKS):
            k = 1 + CODEBOOKS + q
            at = (off + DELAYS[k]) % c
            self.cache[slots, k, at] = user[:, q]
            self.provided[slots, k, at] = True
        # A call that opens on its first frame: a stream not yet as late as its delay is fed its initial token.
        early = off[:, None] <= self.delays[None, :]
        if early.any():
            b, k = np.nonzero(early)
            self.cache[slots[b], k, off[b] % c] = self.initial[k]
            self.provided[slots[b], k, off[b] % c] = True
        self.read[slots] = (off - self.cfg.lag) % c
        self.target[slots] = (off - self.cfg.lag + 1) % c
        return self.cache[slots, :, self.read[slots]]

    def close(self, slots: np.ndarray, text: np.ndarray, codes: np.ndarray) -> np.ndarray:
        """The rows said `text` [B] and `codes` [B, CODEBOOKS]; the frames complete now, [B, 1 + CODEBOOKS]."""
        c = DelayBuffer.COLUMNS
        read, target = self.read[slots], self.target[slots]
        self.provided[slots, :, read] = False
        said = np.concatenate((text[:, None], codes), axis=1)
        given = self.provided[slots, : 1 + CODEBOOKS, target]
        self.cache[slots, : 1 + CODEBOOKS, target] = np.where(given, self.cache[slots, : 1 + CODEBOOKS, target], said)
        out = np.stack([self.cache[slots, k, (read + DELAYS[k]) % c] for k in range(1 + CODEBOOKS)], axis=1)
        self.offset[slots] += 1
        return spoken(out, self.cfg.card)


class Temporal(Llama):
    """Moshi's temporal transformer: a Llama (no biases, no qk norm, RMSNorm in float32 at 1e-8) fed the sum of
    seventeen embeddings a frame, with the text head.  Its RoPE pairs neighbouring dimensions where ours halves
    them, so the query and key rows are reordered as they load; the attention is the same."""

    use_graphs = False
    head = "text_linear.weight"

    def __init__(
        self,
        path: Path,
        cfg: MoshiConfig,
        dtype: torch.dtype | None,
        tokens_per_page: int,
        max_num_batched_tokens: int,
        max_batch_size: int,
    ):
        self.moshi = cfg
        # kyutai's ring: the context's last positions to the position, where the table keeps whole pages.
        self.window = cfg.context
        hf = {
            "model_type": "llama",
            "hidden_size": cfg.dim,
            "num_hidden_layers": cfg.layers,
            "num_attention_heads": cfg.heads,
            "num_key_value_heads": cfg.heads,
            "head_dim": cfg.dim // cfg.heads,
            "intermediate_size": cfg.ffn,
            "vocab_size": cfg.text_card,
            "rms_norm_eps": cfg.eps,
            "rope_theta": cfg.rope_theta,
            "max_position_embeddings": 1 << 16,
            "tie_word_embeddings": False,
        }
        super().__init__(
            str(path),
            name="moshi",
            dtype=dtype,
            tokens_per_page=tokens_per_page,
            max_num_batched_tokens=max_num_batched_tokens,
            max_batch_size=max_batch_size,
            config=hf,
        )

    def _shapes(self):
        c, m = self.cfg, self.moshi
        d, dd = c.hidden, m.dep_dim
        # The seventeen embedding tables as one, the text's first: a frame's input is one lookup summed over them.
        shapes = [
            ("tables", (c.vocab + 1 + 2 * CODEBOOKS * (m.card + 1), d)),
            ("norm", (d,)),
            ("lm_head", (c.vocab, d)),
        ]
        for i in range(c.layers):
            shapes += [
                (f"{i}.ln1", (d,)),
                (f"{i}.qkv", (3 * d, d)),
                (f"{i}.o", (d, d)),
                (f"{i}.ln2", (d,)),
                (f"{i}.gate_up", (2 * c.intermediate, d)),
                (f"{i}.down", (d, c.intermediate)),
            ]
        # The depformer: what spells a frame's codes out, its own weights for every codebook it says.
        shapes += [(f"dep.in.{k}", (dd, d)) for k in range(CODEBOOKS)]
        shapes += [("dep.temb", (c.vocab + 1, dd))]
        shapes += [(f"dep.emb.{k}", (m.card + 1, dd)) for k in range(CODEBOOKS - 1)]
        shapes += [(f"dep.head.{k}", (m.card, dd)) for k in range(CODEBOOKS)]
        for i in range(m.dep_layers):
            shapes += [
                (f"dep.{i}.ln1", (dd,)),
                (f"dep.{i}.ln2", (dd,)),
                (f"dep.{i}.qkv", (CODEBOOKS * 3 * dd, dd)),
                (f"dep.{i}.o", (CODEBOOKS * dd, dd)),
            ]
            shapes += [(f"dep.{i}.gate_up.{k}", (2 * m.dep_ffn, dd)) for k in range(CODEBOOKS)]
            shapes += [(f"dep.{i}.down.{k}", (dd, m.dep_ffn)) for k in range(CODEBOOKS)]
        return shapes

    def _targets(self):
        c, m, w = self.cfg, self.moshi, self.w
        d, dd = c.hidden, m.dep_dim
        tables, v, card = w["tables"], c.vocab + 1, m.card + 1
        w["embed"] = tables[:v]  # the text's, as the Llama knows it
        t = {"text_emb.weight": tables[:v], "out_norm.alpha": w["norm"].view(1, 1, d), self.head: w["lm_head"]}
        for k in range(2 * CODEBOOKS):
            t[f"emb.{k}.weight"] = tables[v + k * card : v + (k + 1) * card]
        for i in range(c.layers):
            p = f"transformer.layers.{i}."
            t[p + "norm1.alpha"] = w[f"{i}.ln1"].view(1, 1, d)
            t[p + "norm2.alpha"] = w[f"{i}.ln2"].view(1, 1, d)
            t[p + "self_attn.in_proj_weight"] = w[f"{i}.qkv"]
            t[p + "self_attn.out_proj.weight"] = w[f"{i}.o"]
            t[p + "gating.linear_in.weight"] = w[f"{i}.gate_up"]
            t[p + "gating.linear_out.weight"] = w[f"{i}.down"]
        for k in range(CODEBOOKS):
            t[f"depformer_in.{k}.weight"] = w[f"dep.in.{k}"]
            t[f"linears.{k}.weight"] = w[f"dep.head.{k}"]
        t["depformer_text_emb.weight"] = w["dep.temb"]
        for k in range(CODEBOOKS - 1):
            t[f"depformer_emb.{k}.weight"] = w[f"dep.emb.{k}"]
        for i in range(m.dep_layers):
            p = f"depformer.layers.{i}."
            t[p + "norm1.alpha"] = w[f"dep.{i}.ln1"].view(1, 1, dd)
            t[p + "norm2.alpha"] = w[f"dep.{i}.ln2"].view(1, 1, dd)
            t[p + "self_attn.in_proj_weight"] = w[f"dep.{i}.qkv"]
            t[p + "self_attn.out_proj.weight"] = w[f"dep.{i}.o"]
            for k in range(CODEBOOKS):
                t[p + f"gating.{k}.linear_in.weight"] = w[f"dep.{i}.gate_up.{k}"]
                t[p + f"gating.{k}.linear_out.weight"] = w[f"dep.{i}.down.{k}"]
        return t

    def _adapt(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        c, m = self.cfg, self.moshi
        if name.startswith("transformer.layers.") and name.endswith("self_attn.in_proj_weight"):
            # Interleaved RoPE pairs (r0, i0, r1, i1, ...) to halves (r..., i...), on the query and key rows.
            d, hd = c.hidden, c.head_dim
            qk = tensor[: 2 * d].reshape(2 * c.heads, hd // 2, 2, d).transpose(1, 2).reshape(2 * d, d)
            return torch.cat((qk, tensor[2 * d :]))
        if name.startswith("depformer.layers.") and name.endswith("self_attn.in_proj_weight"):
            return tensor[: CODEBOOKS * 3 * m.dep_dim]  # the codebooks it says; the user's eight are not spelled
        if name.startswith("depformer.layers.") and name.endswith("self_attn.out_proj.weight"):
            return tensor[: CODEBOOKS * m.dep_dim]
        return tensor


class Depformer:
    """The depth transformer: from the temporal state of a frame and its text token, the frame's codes one
    codebook after another, each from the embedding of the last, every codebook with weights of its own.  Its
    attention is over the codebooks said so far in this frame and starts empty every frame; no positions."""

    def __init__(self, cfg: MoshiConfig, w: dict, device: torch.device):
        self.cfg, self.w, self.device = cfg, w, device
        self.head_dim = cfg.dep_dim // cfg.dep_heads
        self.top_k = min(AUDIO_TOP_K, cfg.card)
        self.rms_norm = select("rms_norm", device)
        self.silu_mul = select("silu_mul", device)

    def buffers(self, rows: int, dtype: torch.dtype) -> dict:
        """The static inputs, cache and noise of `predict` for `rows` rows."""
        c, dev = self.cfg, self.device
        cache = (c.dep_layers, rows, CODEBOOKS, c.dep_heads, self.head_dim)
        return {
            "k": torch.zeros(cache, dtype=dtype, device=dev),
            "v": torch.zeros(cache, dtype=dtype, device=dev),
            "hidden": torch.zeros(rows, c.dim, dtype=dtype, device=dev),
            "text": torch.zeros(rows, dtype=torch.int64, device=dev),
            "greedy": torch.ones(rows, dtype=torch.bool, device=dev),
            "noise": torch.zeros(CODEBOOKS, rows, self.top_k, device=dev),
        }

    def _layer_step(self, k: int, x: torch.Tensor, buf: dict) -> torch.Tensor:
        """Codebook `k`'s pass through the layers: x [B, dd] in, the residual out."""
        c, w = self.cfg, self.w
        B, dd, H, hd = x.shape[0], c.dep_dim, c.dep_heads, self.head_dim
        for i in range(c.dep_layers):
            h = self.rms_norm(x, w[f"dep.{i}.ln1"], c.eps)
            q, key, v = F.linear(h, w[f"dep.{i}.qkv"][k * 3 * dd : (k + 1) * 3 * dd]).view(B, 3, H, hd).unbind(1)
            buf["k"][i, :, k] = key
            buf["v"][i, :, k] = v
            o = F.scaled_dot_product_attention(
                q[:, :, None], buf["k"][i, :, : k + 1].transpose(1, 2), buf["v"][i, :, : k + 1].transpose(1, 2)
            )
            x = x + F.linear(o.reshape(B, dd), w[f"dep.{i}.o"][k * dd : (k + 1) * dd])
            h = self.rms_norm(x, w[f"dep.{i}.ln2"], c.eps)
            gate, up = F.linear(h, w[f"dep.{i}.gate_up.{k}"]).chunk(2, dim=-1)
            x = x + F.linear(self.silu_mul(gate, up), w[f"dep.{i}.down.{k}"])
        return x

    def predict(self, buf: dict) -> torch.Tensor:
        """The codes [B, CODEBOOKS] of frames whose temporal state is buf["hidden"] and text buf["text"].  Fixed
        shapes throughout, so a step captures into one CUDA graph.  A sampled code is top-k by the Gumbel noise
        in buf["noise"] (the distribution of drawing from the kept probabilities); a greedy row takes the most
        likely."""
        w = self.w
        prev = w["dep.temb"][buf["text"]]
        codes = []
        for k in range(CODEBOOKS):
            x = F.linear(buf["hidden"], w[f"dep.in.{k}"]) + prev
            logits = F.linear(self._layer_step(k, x, buf), w[f"dep.head.{k}"]).float()
            v, i = logits.topk(self.top_k, dim=-1)
            drawn = i.gather(-1, (v / AUDIO_TEMPERATURE + buf["noise"][k]).argmax(-1, keepdim=True))[:, 0]
            c = torch.where(buf["greedy"], i[:, 0], drawn)
            codes.append(c)
            if k + 1 < CODEBOOKS:
                prev = w[f"dep.emb.{k}"][c]
        return torch.stack(codes, dim=1)


class Moshi(Stepper):
    """The conversation: one page of the user's codes a step, a text token and a frame of codes back.

    A session's prompt is its system prompt, `prompt(voice, text)`: the
    voice's frames, silence, the text a token a frame, silence, as indices
    into the embeddings they become (`cond` names the voice and the text);
    none, for a checkpoint that has no system prompt.  Every later step
    takes the next page of the microphone; when the microphone has closed
    the stepper says `end`, and the session is over.
    """

    def __init__(
        self,
        model: str,
        dtype: torch.dtype | None = None,
        tokens_per_page: int = 16,
        max_num_batched_tokens: int = 4096,
        max_batch_size: int = 64,
        encoder: str = "mimi_enc",
        context: int | None = None,
    ):
        """`context`: frames of the call the model keeps and attends to, in place of its config's."""
        self.path = loader.resolve(model)
        #: The checkpoint by the name it was given: what a call asks for its voice by, where it has only its own.
        self.name = Path(model.rstrip("/")).name
        self.cfg = MoshiConfig.load(self.path)
        if context:
            self.cfg = replace(self.cfg, context=context)
        self.encoder = encoder
        self.lm = Temporal(self.path, self.cfg, dtype, tokens_per_page, max_num_batched_tokens, max_batch_size)
        m = self.lm.manifest
        # The model's context: the KV pages before it go back as the call goes on, so a call of any length
        # holds `context` frames of KV (the reference's ring cache, without its pinning of the system prompt).
        self.manifest = Manifest(
            name=m.name,
            autoregressive=True,
            max_num_batched_tokens=m.max_num_batched_tokens,
            max_batch_size=m.max_batch_size,
            kv_page_bytes=m.kv_page_bytes,
            tokens_per_page=m.tokens_per_page,
            state_bytes_per_token=m.state_bytes_per_token,
            sliding_window=self.cfg.context,
            # A batch is the captured decode graph or a prefill graph: frames beside a prompt
            # would all run as a prefill, and more rows of prompt than a graph has, as none.
            chunk_rows=min(m.max_batch_size, PREFILL_ROWS),
            chunk_tokens=tuple(b for b in PREFILL_BUCKETS if b <= m.max_num_batched_tokens),
            # And a batch of frames is the decode graph, and the depformer's, of the size
            # that holds it.
            position_rows=position_rows(m.max_batch_size),
            slots=m.max_batch_size,  # a row of the table of delays a call (`DelayBuffers`)
        )
        self.trace: list | None = None  # a bench sets a list: the first steps' parts, timed
        #: What a call may ask of the model, in the words voice-agent frameworks ask in (LiveKit's
        #: RealtimeCapabilities): the server says them when a line opens, and refuses what is not among them
        #: out loud.  It speaks, and may be spoken over, yielding on its own; and that is all.  Who it is is said
        #: once, in its system prompt, or by its checkpoint: nothing of a call's session changes while it is open.
        self.capabilities = {
            "audio_output": True,
            "supports_overlapping_speech": True,
            "turn_detection": False,
            "user_transcription": False,
            "message_truncation": False,
            "mutable_instructions": False,
            "mutable_chat_context": False,
            "mutable_tools": False,
            "manual_function_calls": False,
            "auto_tool_reply_generation": False,
        }
        #: A frame of the model's audio leaves for every frame of microphone, on the microphone's clock.
        self.paced = True
        #: It is sent audio alone: a call has no camera to show it.
        self.sees = False
        #: Who it is, a call says in its system prompt where the checkpoint has one.
        self.instructions = self.cfg.system_prompt
        #: The token that ends a conversation, and the text's default sampling.
        self.end_token = self.cfg.text_initial
        self.sampling = {**SAMPLING, "eos": [self.end_token]}
        #: The text tokens that are no word: the tokenizer's EPAD, BOS, EOS and PAD, and the one that ends.
        self.wordless = frozenset({0, 1, 2, 3, self.end_token})
        self.buffers: dict[int, DelayBuffer] = {}
        self.table = DelayBuffers(max_batch_size, self.cfg)
        self.prompted: dict[int, int] = {}  # by session: the positions of its prompt its delay buffer has run through
        self.voiced: dict[str | None, tuple[torch.Tensor, DelayBuffer]] = {}  # by voice: `_voiced`
        self.loaded: dict[str, dict] = {}
        self._tokenizer = None

    def voices(self) -> list[str]:
        """The voices a call may ask for: those the checkpoint ships prompts of, or, where it was trained to speak
        in one, that one, by the checkpoint's name."""
        if not self.cfg.system_prompt:
            return [self.name]
        return sorted(f.stem for f in self._voices().rglob("*.pt"))

    def voice(self, name: str) -> dict:
        """A voice's prompt, as the reference ships it: the embeddings its frames became and the delay buffer
        after them."""
        if name not in self.loaded:
            d = self._voices()
            f = next(d.rglob(f"{name}.pt"), None)
            if f is None:
                raise ValueError(f"no voice {name} under {d}")
            self.loaded[name] = torch.load(f, map_location="cpu", weights_only=True)
        return self.loaded[name]

    def _voices(self) -> Path:
        """Where the checkpoint's voices are, unpacked the first time they are asked for."""
        d = self.path / "voices"
        if not d.exists():
            with tarfile.open(self.path / VOICES_NAME) as tar:
                tar.extractall(self.path, filter="data")
        return d

    def tokenize(self, text: str) -> list[int]:
        """The text prompt's tokens, in the system tags the model expects."""
        if self._tokenizer is None:
            import sentencepiece

            self._tokenizer = sentencepiece.SentencePieceProcessor(str(self.path / TOKENIZER_NAME))
        if not text:
            return []
        text = text.strip()
        if not (text.startswith("<system>") and text.endswith("<system>")):
            text = f"<system> {text} <system>"
        return self._tokenizer.encode(text)

    def open(self, voice: str, instructions: str = "") -> tuple[dict, dict, dict]:
        """A call in `voice`, the model told it is `instructions`: the prompts, the sampling and the conds it is
        opened with, each by the stepper it is for.  The model is the one that is told anything."""
        prompt, cond = self.prompt(voice, instructions)
        name = self.manifest.name
        return {name: ("tokens", prompt)}, {name: dict(self.sampling)}, {name: cond} if cond else {}

    def words(self):
        """A call's text as it is read out: what gives each token's piece of a word."""
        return self.piece

    def piece(self, token: int) -> str:
        """A text token as the word (or part) it is, a space where the tokenizer marks one."""
        if self._tokenizer is None:
            self.tokenize("")
        return self._tokenizer.id_to_piece(token).replace("\u2581", " ")

    def prompt(self, voice: str, text: str = "", tokens: list[int] | None = None) -> tuple[list[int], tuple | None]:
        """A session's prompt and cond for `voice` and `text` (or its `tokens`).  The prompt says what is at
        each position of the system prompt: a frame of the voice by its number, then a frame the model is made
        to say by its text token (half a second of padding, the text, half a second of padding).  The cond is
        the voice.  So the prompt names its own content, as a prompt of text does, and two calls of a voice
        share the pages of its frames whatever each is told to be.  A checkpoint with no system prompt has
        neither: its call opens on the first frame it hears, and a role it is told is refused, not dropped."""
        if not self.cfg.system_prompt:
            if voice not in self.voices():
                raise ValueError(f"{self.name} speaks in one voice, {self.voices()[0]}")
            if text or tokens:
                raise ValueError(f"{self.name} takes no instructions: who it is, its checkpoint says")
            return [], None
        if tokens is None:
            tokens = self.tokenize(text) if text else []
        said = [TEXT_PAD] * SILENCE_FRAMES + list(tokens) + [TEXT_PAD] * SILENCE_FRAMES
        return list(range(len(self.voice(voice)["embeddings"]))) + said, ("bytes", voice.encode())

    def _voiced(self, name: str | None) -> tuple[torch.Tensor, DelayBuffer]:
        """A voice's part of every prompt that uses it, made once: its embeddings on the device, and the delay
        buffer after its frames.  Made a session at a time it was a copy to the device a frame, 5 ms of every
        call's first step, which is a step every call that is talking waits for.  No voice is no frames, and the
        buffer as it starts."""
        if name is None:
            return self.voiced.setdefault(None, (torch.empty(0, self.cfg.dim), DelayBuffer(self.cfg)))
        if name not in self.voiced:
            voice = self.voice(name)
            delay = DelayBuffer(self.cfg)
            initial = [self.cfg.audio_initial] * CODEBOOKS
            for _ in voice["embeddings"]:
                while delay.frame(user=initial, moshi=initial, text=TEXT_PAD) is None:
                    pass
                delay.advance()
            delay.cache[:] = voice["cache"].reshape(STREAMS, DelayBuffer.COLUMNS).numpy()
            embeddings = torch.cat([e.reshape(1, -1) for e in voice["embeddings"]]).to(self.device, self.dtype)
            self.voiced[name] = embeddings, delay
        return self.voiced[name]

    def _open(self, session: int, cond) -> None:
        """A session's delay buffer, as its voice leaves it: the frames it is made to say are still to run."""
        voice, delay = self._voiced(bytes(cond[1]).decode() if cond else None)
        self.buffers[session], self.prompted[session] = delay.copy(), len(voice)

    def _chunk(self, r) -> torch.Tensor:
        """The model's input for a chunk of a session's prompt, [positions, dim]: the voice's embeddings for
        its frames, and for a frame the session is made to say the column its delay buffer gives.  The buffer
        runs through every such frame in order, whether or not its position is in a chunk: a prompt whose
        pages were found computed (the index) comes as its last position alone, with the rest as `context`."""
        voice, _ = self._voiced(bytes(r.cond[1]).decode())
        delay, end = self.buffers[r.session], r.start + len(r.tokens)
        said, columns = r.context + r.tokens, []
        for position in range(self.prompted[r.session], end):
            column = delay.frame(user=SINE, moshi=SILENCE, text=said[position])
            delay.advance()
            if position >= r.start:
                columns.append(column)
        self.prompted[r.session] = max(self.prompted[r.session], end)
        # Embedded together: as many at once as the bag has offsets for.
        most, parts = len(self.offsets), [voice[r.start : end]] if r.start < len(voice) else []
        for i in range(0, len(columns), most):
            parts.append(self.embed(torch.from_numpy(np.stack(columns[i : i + most])).to(self.device)))
        return torch.cat(parts)

    def end(self, session: int) -> None:
        self.buffers.pop(session, None)
        self.prompted.pop(session, None)
        self.table.leave(session)

    def _slots(self, steps: list) -> np.ndarray:
        """The rows' slots in the table; a row's first conversation step brings its delay over."""
        of = self.table.of
        return np.array(
            [of[r.session] if r.session in of else self.table.join(r.session, self.buffers[r.session]) for r in steps]
        )

    def bind(self, b: Binding) -> None:
        lm = self.lm
        lm.bind(b)
        self.device, self.dtype = b.device, lm.dtype
        v, card = self.cfg.text_card + 1, self.cfg.card + 1
        self.bases = torch.tensor([0] + [v + k * card for k in range(2 * CODEBOOKS)], device=b.device)
        # What a step reaches for every time, made once: the bag's offsets, the greedy flags.
        self.offsets = torch.arange(lm.manifest.max_batch_size, device=b.device) * STREAMS
        self.greedy = torch.ones(lm.manifest.max_batch_size, dtype=torch.bool, device=b.device)
        self.depformer = Depformer(self.cfg, lm.w, b.device)
        emit = b.arena.named[f"{self.encoder}.emit"]
        if b.arena.page_bytes(emit) != CODEBOOKS * 4:
            raise ValueError(
                f"{self.encoder} emits {b.arena.page_bytes(emit)}-byte pages, Moshi reads {CODEBOOKS * 4}-byte ones"
            )
        self.feeds = b.arena.pages(emit, (CODEBOOKS,), torch.int32)
        self.feed_ppc = self.feeds.shape[1]
        self.graphs = self.prefill = None
        self.buckets = list(position_rows(lm.manifest.max_batch_size))
        self.inputs = torch.zeros(self.buckets[-1], self.cfg.dim, dtype=self.dtype, device=b.device)
        self.predictions: dict[int, tuple] = {}
        if b.device.type == "cuda":
            scratch = b.arena.core.alloc(b.kv_class, 1)[0]
            max_pages = min(-(-lm.cfg.max_position // lm.tpp), 8192)
            self.graphs = DecodeGraphs(
                self._decode, b.device, lm.manifest.max_batch_size, max_pages, lm.tpp, lm.ppc, scratch
            )
            self.graphs.capture()
            self.prefill = PrefillGraphs(
                self._prompt,
                b.device,
                min(lm.manifest.max_batch_size, PREFILL_ROWS),
                lm.manifest.max_num_batched_tokens,
                max_pages,
                lm.tpp,
                lm.ppc,
                scratch,
                hidden=self.cfg.dim,
                dtype=self.dtype,
            )
            self.prefill.capture()
            self._capture_depformer()
            self._warm()
        self.binding = b

    def timed(self, reps: int = 5) -> list[tuple[tuple[int, int, int], float]]:
        """Each program as a call runs it: a step of that many rows at a page of context, and the largest
        that fits at a whole window of it a row, on pages borrowed from the arena while no call holds them.  What
        a program pays and what context costs, before the first call; with all a step does on the host (the
        frame's columns, sampling, the copies back), which on the device alone was a fifth short of what calls
        found it took (160 rows of PersonaPlex on an H200: 26.6 ms, and 32.4 run)."""
        if self.graphs is None:
            return []
        from types import SimpleNamespace

        b, tpp, scratch = self.binding, self.lm.tpp, self.graphs.scratch
        window = -(-self.cfg.context // tpp)
        rows = max((n for n in self.buckets if n * window <= b.arena.core.available(b.kv_class) // 2), default=0)
        emit = b.arena.named[f"{self.encoder}.emit"]
        heard = b.arena.core.alloc(emit, 1)
        pages = b.arena.core.alloc(b.kv_class, rows * window) if rows else []
        self.feeds[heard[0] // self.feed_ppc, heard[0] % self.feed_ppc] = 0  # a frame of codes that are codes
        cond = self.prompt(self.voices()[0])[1]
        sessions = [(1 << 62) + i for i in range(self.buckets[-1])]  # no call's

        def steps(n: int, each: int) -> list:
            return [
                SimpleNamespace(
                    session=s,
                    cond=cond,
                    sample=True,
                    embeds=heard,
                    sampling=dict(self.sampling),
                    context=[],
                    tokens=[0],
                    start=each * tpp - 1,
                    base=0,
                    forgot=(0, 0),
                    pages=pages[i * each : (i + 1) * each] if pages and each > 1 else [scratch],
                )
                for i, s in enumerate(sessions[:n])
            ]

        def seconds(batch: list) -> float:
            took = []
            for _ in range(reps):
                torch.cuda.synchronize(self.device)
                start = time.perf_counter()
                self.step(batch)
                took.append(time.perf_counter() - start)
            return sorted(took)[len(took) // 2]

        try:
            out = [((n, n, n * tpp), seconds(steps(n, 1))) for n in self.buckets]
            if rows:
                each = min(window, self.graphs.max_pages)
                out.append(((rows, rows, rows * each * tpp), seconds(steps(rows, each))))
            return out
        finally:
            for s in sessions:
                self.end(s)
            b.arena.core.free(emit, heard)
            if pages:
                b.arena.core.free(b.kv_class, pages)

    @torch.inference_mode()
    def _warm(self) -> None:
        """Run what a step does outside the graphs once, over every row, so a call's first frame pays for
        nothing: the first `sample` of a process took a quarter of a second on an H100, the first depformer
        replay forty milliseconds, and a hundred calls joining at once stalled a second on them."""
        from types import SimpleNamespace

        B = self.buckets[-1]
        for temperature in (self.sampling["temperature"], 0.0):
            rows = [
                SimpleNamespace(
                    sample=True,
                    sampling={**self.sampling, "temperature": temperature},
                    context=[],
                    tokens=[],
                    session=0,
                    start=0,
                )
                for _ in range(B)
            ]
            sm = Sampling.build(rows, self.device)
            logits = torch.randn(B, self.cfg.text_card, device=self.device, dtype=self.dtype)
            text = sample(logits, sm)
            hidden = torch.zeros(B, self.cfg.dim, dtype=self.dtype, device=self.device)
            self._predict(hidden, text, [temperature <= 0] * B, sm).cpu()
            text.cpu()
        self.feeds[0, :B].cpu()
        torch.cuda.synchronize(self.device)

    def _decode(self, batch: ArBatch):
        return self.lm.forward(batch, hidden=True, embeds=self.inputs[: batch.input_ids.shape[0]])

    def _prompt(self, batch: ArBatch, embeds: torch.Tensor):
        logits, hidden = self.lm.forward(batch, hidden=True, embeds=embeds)
        return logits, hidden[batch.logits_idx]

    @torch.inference_mode()
    def _capture_depformer(self) -> None:
        pool = torch.cuda.graph_pool_handle()
        for n in reversed(self.buckets):
            buf = self.depformer.buffers(n, self.dtype)
            self.depformer.predict(buf)
            torch.cuda.synchronize(self.device)
            graph = torch.cuda.CUDAGraph()
            with capturing(graph, self.device, pool):
                out = self.depformer.predict(buf)
            graph.replay()  # the first replay uploads the graph: here, not on a call's first frame
            self.predictions[n] = (graph, buf, out)

    def _predict(self, hidden: torch.Tensor, text: torch.Tensor, greedy: list[bool], sm: Sampling) -> torch.Tensor:
        """The depformer over B rows: a captured graph for the bucket on CUDA, the same code eagerly elsewhere."""
        B = hidden.shape[0]
        n = next((b for b in self.buckets if b >= B), None) if self.predictions else None
        graph, buf, out = self.predictions[n] if n is not None else (None, self.depformer.buffers(B, self.dtype), None)
        buf["hidden"][:B] = hidden
        buf["text"][:B] = text
        if all(greedy):
            buf["greedy"][:B] = self.greedy[:B]
        else:
            buf["greedy"][:B] = torch.tensor(greedy, device=self.device)
            levels, _, k = buf["noise"].shape  # each row's noise is its session's own: Sampling.uniforms
            u = sm.uniforms(levels, k).transpose(0, 1).to(self.device).clamp_(1e-20, 1)
            buf["noise"][:, : u.shape[1]].copy_(-torch.log(-torch.log(u)))
        if graph is None:
            codes = self.depformer.predict(buf)
        else:
            graph.replay()
            codes = out
        return codes[:B].clone()

    def embed(self, columns: torch.Tensor) -> torch.Tensor:
        """The model's input for columns [B, STREAMS] of tokens: the sum of their seventeen embeddings, one
        lookup over the one table (none for -1)."""
        B = columns.shape[0]
        idx = (columns.clamp_min(0) + self.bases).view(-1)
        x = F.embedding_bag(idx, self.lm.w["tables"], self.offsets[:B], mode="sum")
        return torch.where((columns >= 0).all(dim=1, keepdim=True), x, torch.zeros_like(x))

    def _heard(self, steps: list) -> torch.Tensor:
        """Decode rows' inputs [B, dim]: each delay fed its page of the user's codes, and read."""
        idx = torch.as_tensor([r.embeds[0] for r in steps], device=self.feeds.device)
        codes = self.feeds[idx // self.feed_ppc, idx % self.feed_ppc].cpu().numpy().astype(np.int64)
        columns = self.table.frame(self._slots(steps), codes)
        return self.embed(torch.from_numpy(columns).to(self.device))

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        lm = self.lm
        outs: list = [None] * len(steps)
        live = []
        for i, r in enumerate(steps):
            if r.session not in self.buffers:
                self._open(r.session, r.cond)
            if r.sample and not r.embeds:
                outs[i] = self.end_token  # the microphone has closed: the conversation is over
            else:
                live.append(i)
        steps = [steps[i] for i in live]
        if not steps:
            return outs
        decode = all(r.sample for r in steps)
        trace = self.trace if self.trace is not None and len(self.trace) < 8 else None
        mark = self._mark(trace)
        if decode and self.graphs is not None and self.graphs.fits(steps):
            self.inputs[: len(steps)] = self._heard(steps)
            mark("heard")
            logits, h = self.graphs.run(steps)
            mark("graph")
            sm = Sampling.build(steps, self.device)
        else:
            batch = ArBatch.build(steps, lm.tpp, lm.ppc, self.device)
            x = torch.empty(batch.input_ids.shape[0], self.cfg.dim, dtype=self.dtype, device=self.device)
            cu = batch.cu_seqlens_q.tolist()
            for i, r in enumerate(steps):
                s, e = cu[i], cu[i + 1]
                if r.sample:
                    x[s:e] = self._heard([r])
                else:
                    x[s:e] = self._chunk(r)  # the system prompt's frames
            if self.prefill is not None and self.prefill.fits(steps):
                logits, h = self.prefill.run(steps, embeds=x)
            else:
                logits, h = self._prompt(batch, x)
            sm = batch.sampling
        if not sm.rows:
            return outs
        mark("forward")
        text = sample(logits, sm)
        mark("sample")
        greedy = [steps[i].sampling["temperature"] <= 0 for i in sm.rows]
        codes = self._predict(h, text, greedy, sm).cpu().numpy()
        mark("predict")
        said = [steps[i] for i in sm.rows]
        text = text.cpu().numpy()  # one copy for every row's token; a `text[j]` a row is a sync a row
        frames = self.table.close(self._slots(said), text, codes)
        for j, row in enumerate(sm.rows):
            outs[live[row]] = (int(text[j]), [(("tokens", frames[j, 1:].tolist()), 1)])
        mark("close")
        if trace is not None:
            self.trace.append((len(steps), decode, mark.parts))
        return outs

    def _mark(self, trace):
        """A timer over the parts of a step, when `self.trace` is a list with room: `mark(name)` syncs the
        device and records the milliseconds since the last mark in `mark.parts`."""
        if trace is None:

            def mark(name):
                pass

            mark.parts = None
            return mark
        last = [time.perf_counter()]
        parts: list = []

        def mark(name):
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            now = time.perf_counter()
            parts.append((name, round((now - last[0]) * 1e3, 1)))
            last[0] = now

        mark.parts = parts
        return mark


# The slot counts a pass of Mimi is captured for: the rungs of the graphs' ladder (`graph.ladder`).  A pass runs
# the fewest that hold every live slot, and a call takes the lowest slot free, so what a pass costs follows the
# calls on the line, not the slots there are: Mimi runs every slot it holds, and with 320 of them for 192 calls
# a run fell behind where one with 224 did not (a/nodoor-s224 against a/nodoor-cut).


#: Each class of the package's streaming state, as `_in_place` makes it.
_IN_PLACE: dict[type, type] = {}


def _in_place(state) -> None:
    """`state`, a module's streaming state, made to write a tensor it is given anew into the one it holds.  The
    package mostly writes its state in place, but not always (a convolution padded by replicating its first sample
    sets `first` to a new tensor): a graph captured over the state reads the tensor it was captured with, and an
    assignment would leave it reading one that is freed, whose bytes the next allocation takes."""
    cls = type(state)
    if cls not in _IN_PLACE:

        def __setattr__(self, name, value, _set=cls.__setattr__):
            held = self.__dict__.get(name)
            if isinstance(held, torch.Tensor) and isinstance(value, torch.Tensor) and held.shape == value.shape:
                held.copy_(value)
            else:
                _set(self, name, value)

        _IN_PLACE[cls] = type(cls.__name__, (cls,), {"__setattr__": __setattr__})
    state.__class__ = _IN_PLACE[cls]


class _Slots:
    """A batch of kyutai's streaming Mimi, a slot a session: one call runs the live sessions, and the package's
    execution mask keeps a slot's state its own.  On CUDA a pass of `encode` or `decode` is a graph, captured at
    bind for each rung of the ladder up to the slots there are, over the first that many slots: each graph's state is
    a view of the whole one's, so a pass over a few is a pass over all of them that leaves the rest as they were.
    The state the package keeps (convolution pasts, ring caches, offsets, the mask) is written in place
    (`_in_place`)."""

    def __init__(self, path: Path, slots: int, device: torch.device, side: str, codebooks: int = CODEBOOKS):
        import os

        from moshi.models import loaders

        # The package would capture its transformer on first use, on whatever thread that is; the graphs here
        # cover it, and a capture inside a capture is not allowed.
        os.environ["NO_CUDA_GRAPH"] = "1"
        self.mimi = loaders.get_mimi(str(path), device=device, num_codebooks=codebooks)
        self.mimi.streaming_forever(slots)
        for state in self.mimi.get_streaming_state().values():
            _in_place(state)
        self.slots = slots
        self.device = device
        self.side = side
        self.of: dict[int, int] = {}
        self.free = list(range(slots))  # a heap: the lowest slot is taken first
        # Slots whose call hung up, their state still that call's: reset, all of them at once, when one is next
        # taken, so that a call takes the lowest slot there is.
        self.dirty: list[int] = []
        self.resetting = torch.zeros(slots, dtype=torch.bool, device=device)
        self.sizes = list(ladder(slots))
        self.graphs: dict[int, tuple] = {}  # size -> (its pass, what it gives)
        self.reset_graph = None
        if side == "encode":
            self.inputs = torch.zeros(slots, 1, FRAME, device=device)
        else:
            self.inputs = torch.zeros(slots, codebooks, 1, dtype=torch.int64, device=device)
        if device.type == "cuda":
            self._capture()

    def _run(self, x: torch.Tensor) -> torch.Tensor:
        return self.mimi.encode(x) if self.side == "encode" else self.mimi.decode(x)

    def _first(self, state: dict, size: int) -> dict:
        """Every streaming module's `state` over its first `size` slots, as views: what a pass over them writes
        is the whole state's."""
        from moshi.modules.transformer import RingKVCache

        def view(x):
            if isinstance(x, torch.Tensor) and x.dim() > 0 and x.shape[0] == self.slots:
                return x[:size]
            if isinstance(x, RingKVCache):  # (keys and values, slot, head, position, dim)
                y = copy.copy(x)
                y.cache, y.end_offset = x.cache[:, :size], view(x.end_offset)
                return y
            return x

        first = {}
        for name, s in state.items():
            v = copy.copy(s)
            for k, x in vars(s).items():
                vars(v)[k] = view(x)  # the view itself, not written into the whole state's tensor
            v.batch_size = size
            first[name] = v
        return first

    @torch.inference_mode()
    def _capture(self) -> None:
        whole = self.mimi.get_streaming_state()
        # Warm up with every slot masked out, so the state stays as reset; then capture, the largest first, every
        # pass in one pool: a worker runs them one after another, and what one gives is read before the next.
        self.mask([])
        pool = None
        for size in reversed(self.sizes):
            self.mimi.set_streaming_state(self._first(whole, size))
            x = self.inputs[:size]
            for _ in range(2):
                self._run(x)
            torch.cuda.synchronize(self.device)
            graph = torch.cuda.CUDAGraph()
            with capturing(graph, self.device, pool):
                out = self._run(x)
            pool = graph.pool()
            graph.replay()  # the first replay uploads the graph: here, not on a call's first frame
            self.graphs[size] = (graph, out)
        self.mimi.set_streaming_state(whole)
        # A reset walks every streaming module, a kernel or two each: a second on the worker for a hundred calls
        # when each went alone.  As a graph it is one launch.
        for _ in range(2):
            self.mimi.reset_streaming(self.resetting)
        torch.cuda.synchronize(self.device)
        self.reset_graph = torch.cuda.CUDAGraph()
        with capturing(self.reset_graph, self.device, pool):
            self.mimi.reset_streaming(self.resetting)
        torch.cuda.synchronize(self.device)
        self.mimi.reset_streaming()

    def run(self, x: torch.Tensor, used: list[int]) -> torch.Tensor:
        """A pass over the slots `used`, of frames `x` [slots, 1, FRAME] to codes [n, codebooks, 1], or of codes `x`
        [slots, codebooks, 1] to PCM [n, 1, FRAME], a row a slot for the first n, n the fewest captured that hold every
        slot used; slots not used keep their state, and their rows are noise."""
        self.mask(used)
        if not self.graphs:
            self.inputs.copy_(x)
            return self._run(self.inputs)
        size = next(n for n in self.sizes if n > max(used))
        self.inputs[:size].copy_(x[:size])
        graph, out = self.graphs[size]
        graph.replay()
        return out

    def slot(self, session: int) -> int:
        """The slot of `session`: when it is new, the lowest free (its state as reset at bind, or reset now with
        every other slot a call left)."""
        if session not in self.of:
            if self.dirty:
                self.resetting.zero_()
                self.resetting[self.dirty] = True
                if self.reset_graph is None:
                    self.mimi.reset_streaming(self.resetting)
                else:
                    self.reset_graph.replay()
                for s in self.dirty:
                    heapq.heappush(self.free, s)
                self.dirty.clear()
            if not self.free:
                raise RuntimeError(f"Mimi has {self.slots} slots and all are taken")
            self.of[session] = heapq.heappop(self.free)
        return self.of[session]

    def end(self, session: int) -> None:
        s = self.of.pop(session, None)
        if s is not None:
            self.dirty.append(s)

    def mask(self, used: list[int]) -> None:
        m = torch.zeros(self.slots, dtype=torch.bool, device=self.device)
        m[used] = True
        self.mimi.set_exec_mask(m)


def _mimi_path(model: str, weights: str | None) -> Path:
    return Path(weights) if weights else loader.resolve(model) / MIMI_NAME


class MimiEncoder(Stepper):
    """The microphone's frames of PCM16 (one element a frame of 1920 samples at 24 kHz) to a page of `codebooks`
    codes each.  A window of one frame; its state, Mimi's, lives in the slot of the session."""

    def __init__(self, model: str, slots: int = 64, weights: str | None = None, codebooks: int = CODEBOOKS):
        self.path = _mimi_path(model, weights)
        self.codebooks = codebooks
        self.manifest = Manifest(
            name="mimi_enc",
            stride=1,
            max_num_batched_tokens=1 << 20,
            max_batch_size=slots,
            emit=codebooks * 4,
            slots=slots,
        )

    def bind(self, b: Binding) -> None:
        self.device = b.device
        self.batch = _Slots(self.path, self.manifest.max_batch_size, b.device, "encode", self.codebooks)
        self.emit_class = b.emit_class
        self.pages = b.arena.pages(b.emit_class, (self.codebooks,), torch.int32)
        self.ppc = self.pages.shape[1]

    def end(self, session: int) -> None:
        self.batch.end(session)

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        outs: list = [[] for _ in steps]
        x = np.zeros((self.batch.slots, 1, FRAME), dtype=np.float32)
        live = []
        for i, r in enumerate(steps):
            if not r.fresh:
                continue  # the flush of a closed microphone: nothing to encode
            pcm = b"".join(bytes(v) for pos, _, (_, v) in r.elements if pos >= r.to_pos - r.fresh)
            samples = np.frombuffer(pcm, dtype=np.int16)[:FRAME]
            s = self.batch.slot(r.session)
            x[s, 0, : len(samples)] = samples
            live.append((i, s))
        if not live:
            return outs
        x *= 1 / 32768.0
        codes = self.batch.run(torch.from_numpy(x), [s for _, s in live])[:, :, 0]
        # Every live slot's codes into its page in one write.
        slots = torch.tensor([s for _, s in live], device=self.device)
        pages = torch.tensor([steps[i].emit[0] for i, _ in live], device=self.device)
        self.pages[pages // self.ppc, pages % self.ppc] = codes[slots].to(torch.int32)
        for i, _ in live:
            outs[i] = [(("pages", self.emit_class, [steps[i].emit[0]]), 1)]
        return outs


class MimiDecoder(Stepper):
    """Frames of `codebooks` codes (elements of tokens) to PCM16 at 24 kHz, a frame of 1920 samples each, on the
    session's slot of a streaming Mimi."""

    def __init__(self, model: str, slots: int = 64, weights: str | None = None, codebooks: int = CODEBOOKS):
        self.path = _mimi_path(model, weights)
        self.codebooks = codebooks
        # On the worker of the encoder and the model, one after the other: one card is one timeline.  On a worker
        # of its own, a round late past the beat's idle tail had the next frame's encoding run beside this one's
        # decoding, and each pass of Mimi took two to three times as long (8 ms to 21 alone and beside, on an
        # H200); 22 ms together against 15.7 one after the other.  The round was later for it, and the next
        # one with it: the run fell behind and stayed behind (a/nodoor-cut, a/nodoor-s224).
        self.manifest = Manifest(
            name="mimi_dec",
            stride=1,
            max_num_batched_tokens=1 << 20,
            max_batch_size=slots,
            slots=slots,
        )

    def bind(self, b: Binding) -> None:
        self.device = b.device
        self.batch = _Slots(self.path, self.manifest.max_batch_size, b.device, "decode", self.codebooks)

    def end(self, session: int) -> None:
        self.batch.end(session)

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        outs: list = [[] for _ in steps]
        codes = np.zeros((self.batch.slots, self.codebooks, 1), dtype=np.int64)
        live = []
        for i, r in enumerate(steps):
            frames = [
                v
                for pos, _, (tag, v) in r.elements
                if pos >= r.to_pos - r.fresh and tag == "tokens" and len(v) == self.codebooks
            ]
            if not frames:
                continue
            s = self.batch.slot(r.session)
            codes[s, :, 0] = frames[0]
            live.append((i, s))
        if not live:
            return outs
        pcm = self.batch.run(torch.from_numpy(codes), [s for _, s in live])[:, 0]
        wav = (pcm.clamp(-1, 1) * 32767).to(torch.int16).cpu().numpy()
        for i, s in live:
            outs[i] = [(("bytes", wav[s].tobytes()), 1)]
        return outs
