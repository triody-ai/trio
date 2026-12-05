"""Hibiki-Zero, kyutai's simultaneous speech translation: French, Spanish, Portuguese or German heard, English said.

A Moshi with sixteen codebooks a side.  `MimiEncoder` (moshi.py, at sixteen
codebooks) turns every 80 ms frame of the speaker into a page of codes;
`Hibiki` reads one page a step and says a text token and a frame of
sixteen codes of the translation, the temporal transformer deciding and the
depformer spelling the codes out; `MimiDecoder` turns them back into PCM.
Everything about the model is read from the checkpoint's own config.json,
kyutai's: how many codebooks are heard and said, how late each stream is
fed, how the depformer shares its weights among codebooks.

Every step is kyutai's `LMGen._step`, a call a row: a frame heard is written
into the call's delay table at its streams' delays, the column of this step
is read (the initial tokens where a stream has not begun), and what the model
says is written a column on.  What leaves is the frame complete now, each
stream from its own delay: the text and the first codebook of two steps
back, with the acoustic codebooks just said.  For its first two steps the
reference says nothing; a call hears silence then.

A translation runs behind the speaker.  When the speaker hangs up, the
model is told so as the reference tells it (a frame of the end token on
every codebook heard, then silence) and goes on until it says the end of
its text: what it had still to say of the last sentence is said.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from ..batch import ArBatch, Sampling
from ..graph import DecodeGraphs, capturing, position_rows
from ..kernels import select
from ..kernels.sample import sample
from ..stepper import Binding, Manifest, Stepper
from . import loader
from .llama import Llama
from .moshi import FRAME, SAMPLE_RATE  # noqa: F401  (a call's frame and rate, as the assembly reads them)

#: Text tokens of kyutai's tokenizers: the end of a text (said when a translation is over) and the padding.
TEXT_EOS, TEXT_PAD = 2, 3
#: The frame Mimi codes silence as most often (60 frames of zeros, sixteen codebooks): what the model hears after
#: the speaker has hung up, where the reference hears Mimi go on encoding silence.
SILENCE = (1316, 1211, 1697, 546, 1736, 1572, 825, 1648, 1210, 91, 1165, 436, 1123, 1430, 144, 1448)


@dataclass(frozen=True)
class HibikiConfig:
    """A kyutai LM as its config.json says it, in what cesium runs of it."""

    n_q: int  # codebooks the model reads: its own, then those it hears
    dep_q: int  # codebooks it says
    card: int
    text_card: int
    delays: tuple[int, ...]  # a stream's: the text, the codebooks it says, the codebooks it hears
    dim: int
    layers: int
    heads: int
    kv_heads: int
    ffn: int  # the gating MLP's inner width
    context: int  # frames of attention
    rope_theta: float
    interleaved: bool  # RoPE pairs neighbouring dimensions (kyutai's "rope"), or halves them ("rope_concat")
    dep_dim: int
    dep_layers: int
    dep_heads: int
    dep_ffn: int
    #: The depformer's weights each codebook it says is spelled by: codebooks past the first few share theirs.
    schedule: tuple[int, ...]
    dep_norm: bool  # a LayerNorm before each codebook's head
    temperature: float  # audio, and the text's default
    top_k: int
    text_top_k: int
    text_temperature: float
    model_type: str = "hibiki"
    eps: float = 1e-8
    weights: str = ""
    mimi: str = ""
    tokenizer: str = ""

    @classmethod
    def load(cls, path: Path) -> HibikiConfig:
        c = json.loads((path / "config.json").read_text())
        for key, refuse in (
            ("conditioners", {}),
            ("cross_attention", False),
            ("demux_second_stream", False),
            ("depformer_low_rank_embeddings", None),
            ("depformer_kv_repeat", 1),
            ("layer_scale", None),
            ("text_card_out", None),
        ):
            if c.get(key, refuse) != refuse:
                raise ValueError(f"{path}: {key} = {c[key]!r} is not a model cesium runs")
        if c.get("positional_embedding") not in ("rope", "rope_concat"):
            raise ValueError(f"{path}: positional_embedding {c.get('positional_embedding')!r}")

        def gating(dim: int, ffn: int) -> int:  # kyutai's `make_gating`: the inner width of a gating MLP
            return 21 * dim // 8 if ffn == 4 * dim else 2 * ffn // 3

        dim, dep_dim, scale = c["dim"], c["depformer_dim"], c["hidden_scale"]
        dep_q = c["dep_q"]
        schedule = c.get("depformer_weights_per_step_schedule") or list(range(dep_q))
        g = c.get("lm_gen_config", {})
        return cls(
            n_q=c["n_q"],
            dep_q=dep_q,
            card=c["card"],
            text_card=c["text_card"],
            delays=tuple(c["delays"]),
            dim=dim,
            layers=c["num_layers"],
            heads=c["num_heads"],
            kv_heads=c["num_heads"] // c.get("kv_repeat", 1),
            ffn=gating(dim, int(scale * dim)),
            context=c["context"],
            rope_theta=float(c["max_period"]),
            interleaved=c["positional_embedding"] == "rope",
            dep_dim=dep_dim,
            dep_layers=c["depformer_num_layers"],
            dep_heads=c["depformer_num_heads"],
            dep_ffn=gating(dep_dim, c.get("depformer_dim_feedforward") or int(scale * dep_dim)),
            schedule=tuple(schedule),
            dep_norm=c.get("depformer_norm") is not None,
            temperature=g.get("temp", 0.8),
            top_k=g.get("top_k", 250),
            text_temperature=g.get("temp_text", 0.7),
            text_top_k=g.get("top_k_text", 25),
            model_type=c.get("model_type", "hibiki"),
            weights=c.get("moshi_name", ""),
            mimi=c.get("mimi_name", ""),
            tokenizer=c.get("tokenizer_name", ""),
        )

    @property
    def streams(self) -> int:
        return 1 + self.n_q

    @property
    def heard(self) -> int:
        """Codebooks of what it hears."""
        return self.n_q - self.dep_q

    @property
    def lag(self) -> int:
        """Steps a stream is fed behind the earliest: what a step's complete frame is behind the step."""
        return max(self.delays)


class Delays:
    """Every call's delay table, kyutai's `LMGen` cache a row a call: [slots, streams, lag + 2] tokens and each
    call's offset.  `frame` writes what a call hears at its streams' delays and reads the column it is fed;
    `close` writes what it said a column on and reads the frame now complete."""

    def __init__(self, cfg: HibikiConfig, slots: int):
        self.cfg = cfg
        self.columns = cfg.lag + 2
        self.delays = np.array(cfg.delays)
        self.cache = np.full((slots, cfg.streams, self.columns), -2, dtype=np.int64)
        self.offset = np.zeros(slots, dtype=np.int64)
        self.initial = np.array([cfg.text_card] + [cfg.card] * cfg.n_q, dtype=np.int64)
        self.free = list(range(slots))
        self.of: dict[int, int] = {}

    def slots(self, sessions: list[int]) -> np.ndarray:
        """The rows' slots; a call new to the table takes one, empty."""
        out = []
        for s in sessions:
            if s not in self.of:
                if not self.free:
                    raise RuntimeError(f"{len(self.of)} calls is all the table holds")
                k = self.of[s] = self.free.pop()
                self.cache[k], self.offset[k] = -2, 0
            out.append(self.of[s])
        return np.array(out, dtype=np.int64)

    def leave(self, session: int) -> None:
        k = self.of.pop(session, None)
        if k is not None:
            self.free.append(k)

    def frame(self, slots: np.ndarray, heard: np.ndarray) -> np.ndarray:
        """Give the rows at `slots` what they heard [B, heard codebooks]; their inputs [B, streams]."""
        c, cfg = self.columns, self.cfg
        off = self.offset[slots]
        first = 1 + cfg.dep_q
        for q in range(cfg.heard):
            self.cache[slots, first + q, (off + self.delays[first + q]) % c] = heard[:, q]
        column = self.cache[slots, :, off % c]
        return np.where(off[:, None] <= self.delays[None, :], self.initial[None, :], column)

    def close(self, slots: np.ndarray, text: np.ndarray, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The rows said `text` [B] and `codes` [B, dep_q]: the frames complete now [B, 1 + dep_q], and which rows
        have one (none for a call's first `lag` steps)."""
        c, cfg = self.columns, self.cfg
        off = self.offset[slots] + 1
        self.offset[slots] = off
        self.cache[slots, 0, off % c] = text
        self.cache[slots[:, None], np.arange(1, 1 + cfg.dep_q)[None, :], (off % c)[:, None]] = codes
        said = np.arange(1 + cfg.dep_q)
        at = (off[:, None] - cfg.lag + self.delays[None, said]) % c
        return self.cache[slots[:, None], said[None, :], at], off > cfg.lag


class Temporal(Llama):
    """Hibiki's temporal transformer: a Llama (no biases, no qk norm, RMSNorm in float32 at 1e-8, grouped
    queries) fed the sum of its streams' embeddings a frame, with the text head.  Where the checkpoint's RoPE
    pairs neighbouring dimensions the query and key rows are reordered as they load."""

    use_graphs = False
    head = "text_linear.weight"

    def __init__(self, path: Path, cfg: HibikiConfig, dtype, tokens_per_page, max_num_batched_tokens, max_batch_size):
        self.kyutai = cfg
        # kyutai's ring: the context's last positions to the position, where the table keeps whole pages.
        self.window = cfg.context
        hf = {
            "model_type": "llama",
            "hidden_size": cfg.dim,
            "num_hidden_layers": cfg.layers,
            "num_attention_heads": cfg.heads,
            "num_key_value_heads": cfg.kv_heads,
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
            name="hibiki",
            dtype=dtype,
            tokens_per_page=tokens_per_page,
            max_num_batched_tokens=max_num_batched_tokens,
            max_batch_size=max_batch_size,
            config=hf,
        )

    def _shapes(self):
        c, m = self.cfg, self.kyutai
        d, dd, weights = c.hidden, m.dep_dim, max(m.schedule) + 1
        shapes = [
            # Every stream's embedding table as one, the text's first: a frame's input is one lookup summed.
            ("tables", (c.vocab + 1 + m.n_q * (m.card + 1), d)),
            ("norm", (d,)),
            ("lm_head", (c.vocab, d)),
        ]
        shapes += [s for s in super()._shapes() if s[0] not in ("embed", "norm", "lm_head")]
        shapes += [(f"dep.in.{s}", (dd, d)) for s in range(weights)]
        shapes += [("dep.temb", (c.vocab + 1, dd))]
        shapes += [(f"dep.emb.{k}", (m.card + 1, dd)) for k in range(m.dep_q - 1)]
        shapes += [(f"dep.head.{k}", (m.card, dd)) for k in range(m.dep_q)]
        if m.dep_norm:
            shapes += [(f"dep.norm.{k}", (2, dd)) for k in range(m.dep_q)]
        for i in range(m.dep_layers):
            shapes += [
                (f"dep.{i}.ln1", (dd,)),
                (f"dep.{i}.ln2", (dd,)),
                (f"dep.{i}.qkv", (weights * 3 * dd, dd)),
                (f"dep.{i}.o", (weights * dd, dd)),
            ]
            shapes += [(f"dep.{i}.gate_up.{s}", (2 * m.dep_ffn, dd)) for s in range(weights)]
            shapes += [(f"dep.{i}.down.{s}", (dd, m.dep_ffn)) for s in range(weights)]
        return shapes

    def _targets(self):
        c, m, w = self.cfg, self.kyutai, self.w
        d, dd, weights = c.hidden, m.dep_dim, max(m.schedule) + 1
        tables, v, card = w["tables"], c.vocab + 1, m.card + 1
        w["embed"] = tables[:v]  # the text's, as the Llama knows it
        t = {"text_emb.weight": tables[:v], "out_norm.alpha": w["norm"].view(1, 1, d), self.head: w["lm_head"]}
        for k in range(m.n_q):
            t[f"emb.{k}.weight"] = tables[v + k * card : v + (k + 1) * card]
        for i in range(c.layers):
            p = f"transformer.layers.{i}."
            t[p + "norm1.alpha"] = w[f"{i}.ln1"].view(1, 1, d)
            t[p + "norm2.alpha"] = w[f"{i}.ln2"].view(1, 1, d)
            t[p + "self_attn.in_proj_weight"] = w[f"{i}.qkv"]
            t[p + "self_attn.out_proj.weight"] = w[f"{i}.o"]
            t[p + "gating.linear_in.weight"] = w[f"{i}.gate_up"]
            t[p + "gating.linear_out.weight"] = w[f"{i}.down"]
        for s in range(weights):
            t[f"depformer_in.{s}.weight"] = w[f"dep.in.{s}"]
        for k in range(m.dep_q):
            t[f"linears.{k}.weight"] = w[f"dep.head.{k}"]
            if m.dep_norm:
                t[f"depformer_norms.{k}.weight"] = w[f"dep.norm.{k}"][0]
                t[f"depformer_norms.{k}.bias"] = w[f"dep.norm.{k}"][1]
        t["depformer_text_emb.weight"] = w["dep.temb"]
        for k in range(m.dep_q - 1):
            t[f"depformer_emb.{k}.weight"] = w[f"dep.emb.{k}"]
        for i in range(m.dep_layers):
            p = f"depformer.layers.{i}."
            t[p + "norm1.alpha"] = w[f"dep.{i}.ln1"].view(1, 1, dd)
            t[p + "norm2.alpha"] = w[f"dep.{i}.ln2"].view(1, 1, dd)
            t[p + "self_attn.in_proj_weight"] = w[f"dep.{i}.qkv"]
            t[p + "self_attn.out_proj.weight"] = w[f"dep.{i}.o"]
            for s in range(weights):
                t[p + f"gating.{s}.linear_in.weight"] = w[f"dep.{i}.gate_up.{s}"]
                t[p + f"gating.{s}.linear_out.weight"] = w[f"dep.{i}.down.{s}"]
        return t

    def _adapt(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        c, m = self.cfg, self.kyutai
        if name == "text_emb.weight" and m.model_type == "hibiki":
            # kyutai's loader: an end of text said early is fed back as padding (`CheckpointInfo.get_moshi`).
            tensor = tensor.clone()
            tensor[TEXT_EOS] = tensor[TEXT_PAD]
        if m.interleaved and name.startswith("transformer.layers.") and name.endswith("self_attn.in_proj_weight"):
            # Interleaved RoPE pairs (r0, i0, r1, i1, ...) to halves (r..., i...), on the query and key rows.
            d, hd, rows = c.hidden, c.head_dim, (c.heads + c.kv_heads) * c.head_dim
            qk = tensor[:rows].reshape(c.heads + c.kv_heads, hd // 2, 2, d).transpose(1, 2).reshape(rows, d)
            return torch.cat((qk, tensor[rows:]))
        return tensor


class Depformer:
    """The depth transformer: from the temporal state of a frame and its text token, the frame's codes one
    codebook after another, each from the embedding of the last, each by the weights its schedule gives it.
    Its attention is over the codebooks said so far in this frame and starts empty every frame; no positions."""

    def __init__(self, cfg: HibikiConfig, w: dict, device: torch.device):
        self.cfg, self.w, self.device = cfg, w, device
        self.head_dim = cfg.dep_dim // cfg.dep_heads
        self.top_k = min(cfg.top_k, cfg.card)
        self.rms_norm = select("rms_norm", device)
        self.silu_mul = select("silu_mul", device)

    def buffers(self, rows: int, dtype: torch.dtype) -> dict:
        """The static inputs, cache and noise of `predict` for `rows` rows."""
        c, dev = self.cfg, self.device
        cache = (c.dep_layers, rows, c.dep_q, c.dep_heads, self.head_dim)
        return {
            "k": torch.zeros(cache, dtype=dtype, device=dev),
            "v": torch.zeros(cache, dtype=dtype, device=dev),
            "hidden": torch.zeros(rows, c.dim, dtype=dtype, device=dev),
            "text": torch.zeros(rows, dtype=torch.int64, device=dev),
            "greedy": torch.ones(rows, dtype=torch.bool, device=dev),
            "noise": torch.zeros(c.dep_q, rows, self.top_k, device=dev),
        }

    def _layer_step(self, k: int, x: torch.Tensor, buf: dict) -> torch.Tensor:
        """Codebook `k`'s pass through the layers: x [B, dd] in, the residual out."""
        c, w = self.cfg, self.w
        B, dd, H, hd, s = x.shape[0], c.dep_dim, c.dep_heads, self.head_dim, c.schedule[k]
        for i in range(c.dep_layers):
            h = self.rms_norm(x, w[f"dep.{i}.ln1"], c.eps)
            q, key, v = F.linear(h, w[f"dep.{i}.qkv"][s * 3 * dd : (s + 1) * 3 * dd]).view(B, 3, H, hd).unbind(1)
            buf["k"][i, :, k] = key
            buf["v"][i, :, k] = v
            o = F.scaled_dot_product_attention(
                q[:, :, None], buf["k"][i, :, : k + 1].transpose(1, 2), buf["v"][i, :, : k + 1].transpose(1, 2)
            )
            x = x + F.linear(o.reshape(B, dd), w[f"dep.{i}.o"][s * dd : (s + 1) * dd])
            h = self.rms_norm(x, w[f"dep.{i}.ln2"], c.eps)
            gate, up = F.linear(h, w[f"dep.{i}.gate_up.{s}"]).chunk(2, dim=-1)
            x = x + F.linear(self.silu_mul(gate, up), w[f"dep.{i}.down.{s}"])
        return x

    def predict(self, buf: dict) -> torch.Tensor:
        """The codes [B, dep_q] of frames whose temporal state is buf["hidden"] and text buf["text"].  Fixed
        shapes throughout, so a step captures into one CUDA graph.  A sampled code is top-k by the Gumbel noise
        in buf["noise"] (the distribution of drawing from the kept probabilities); a greedy row takes the most
        likely."""
        c, w = self.cfg, self.w
        prev = w["dep.temb"][buf["text"]]
        codes = []
        for k in range(c.dep_q):
            x = F.linear(buf["hidden"], w[f"dep.in.{c.schedule[k]}"]) + prev
            y = self._layer_step(k, x, buf)
            if c.dep_norm:
                y = F.layer_norm(y, (c.dep_dim,), w[f"dep.norm.{k}"][0], w[f"dep.norm.{k}"][1], 1e-5)
            logits = F.linear(y, w[f"dep.head.{k}"]).float()
            v, i = logits.topk(self.top_k, dim=-1)
            drawn = i.gather(-1, (v / c.temperature + buf["noise"][k]).argmax(-1, keepdim=True))[:, 0]
            code = torch.where(buf["greedy"], i[:, 0], drawn)
            codes.append(code)
            if k + 1 < c.dep_q:
                prev = w[f"dep.emb.{k}"][code]
        return torch.stack(codes, dim=1)


class Hibiki(Stepper):
    """A translation: one page of the speaker's codes a step, a text token and a frame of codes back.  A call
    has no prompt: the model is told nothing but what it hears.  When the speaker has hung up it is fed the end
    of what it hears and then silence until it says the end of its text, and the stepper then says `end`."""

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
        self.cfg = HibikiConfig.load(self.path)
        if context:
            self.cfg = replace(self.cfg, context=context)
        self.encoder = encoder
        self.lm = Temporal(self.path, self.cfg, dtype, tokens_per_page, max_num_batched_tokens, max_batch_size)
        m = self.lm.manifest
        self.manifest = Manifest(
            name=m.name,
            autoregressive=True,
            max_num_batched_tokens=m.max_num_batched_tokens,
            max_batch_size=m.max_batch_size,
            kv_page_bytes=m.kv_page_bytes,
            tokens_per_page=m.tokens_per_page,
            state_bytes_per_token=m.state_bytes_per_token,
            # The KV pages before the window go back as the call goes on: a call of any length holds
            # `context` frames of KV, as the reference's ring does.
            sliding_window=self.cfg.context,
            # A call has no prompt: its first frame is a position like any other, and every batch is the
            # captured decode graph, and the depformer's, of the size that holds it.
            position_rows=position_rows(m.max_batch_size),
            slots=m.max_batch_size,  # a row of the delay table a call (`Delays`)
        )
        self.trace: list | None = None  # a bench sets a list: the first steps' parts, timed
        #: What a call may ask of it (LiveKit's RealtimeCapabilities): it speaks while it is spoken to, and that is
        #: all.  It is told nothing: what it translates is what it hears.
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
        self.paced = True  # a frame of translation leaves for every frame heard, on the speaker's clock
        self.sees = False
        #: The token that ends a call: the text stream's initial token, which the model never says.
        self.end_token = self.cfg.text_card
        self.sampling = {
            "temperature": self.cfg.text_temperature,
            "top_k": self.cfg.text_top_k,
            "top_p": 1.0,
            "repetition_penalty": 1.0,
            "max_new": 1 << 30,
            "eos": [self.end_token],
        }
        self.wordless = frozenset({0, 1, TEXT_EOS, TEXT_PAD, self.end_token})
        self.table = Delays(self.cfg, max_batch_size)
        #: By call, once its speaker has hung up: the frames it has been fed since.
        self.tail: dict[int, int] = {}
        self._tokenizer = None

    # --- what a line asks of it (calls.Duplex) ---

    def open(self, voice: str, instructions: str = "") -> tuple[dict, dict, dict]:
        """A call: no prompt.  What it translates is what it hears, and it speaks in a voice like the speaker's:
        a call's voice and instructions, which every client of a line sends, are not read."""
        name = self.manifest.name
        return {name: ("tokens", [])}, {name: dict(self.sampling)}, {}

    def words(self):
        return self.piece

    def piece(self, token: int) -> str:
        """A text token as the word (or part) it is, a space where the tokenizer marks one."""
        if self._tokenizer is None:
            import sentencepiece

            self._tokenizer = sentencepiece.SentencePieceProcessor(str(self.path / self.cfg.tokenizer))
        return self._tokenizer.id_to_piece(token).replace("▁", " ")

    # --- the stepper ---

    def bind(self, b: Binding) -> None:
        lm, cfg = self.lm, self.cfg
        lm.bind(b)
        self.device, self.dtype = b.device, lm.dtype
        v, card = cfg.text_card + 1, cfg.card + 1
        self.bases = torch.tensor([0] + [v + k * card for k in range(cfg.n_q)], device=b.device)
        self.offsets = torch.arange(lm.manifest.max_batch_size, device=b.device) * cfg.streams
        self.greedy = torch.ones(lm.manifest.max_batch_size, dtype=torch.bool, device=b.device)
        self.depformer = Depformer(cfg, lm.w, b.device)
        emit = b.arena.named[f"{self.encoder}.emit"]
        if b.arena.page_bytes(emit) != cfg.heard * 4:
            raise ValueError(
                f"{self.encoder} emits {b.arena.page_bytes(emit)}-byte pages, Hibiki reads {cfg.heard * 4}-byte ones"
            )
        self.feeds = b.arena.pages(emit, (cfg.heard,), torch.int32)
        self.feed_ppc = self.feeds.shape[1]
        self.graphs = None
        self.buckets = list(position_rows(lm.manifest.max_batch_size))
        self.inputs = torch.zeros(self.buckets[-1], cfg.dim, dtype=self.dtype, device=b.device)
        self.predictions: dict[int, tuple] = {}
        if b.device.type == "cuda":
            scratch = b.arena.core.alloc(b.kv_class, 1)[0]
            max_pages = min(-(-lm.cfg.max_position // lm.tpp), 8192)
            self.graphs = DecodeGraphs(
                self._decode, b.device, lm.manifest.max_batch_size, max_pages, lm.tpp, lm.ppc, scratch
            )
            self.graphs.capture()
            self._capture_depformer()
            self._warm()
        self.binding = b

    def end(self, session: int) -> None:
        self.tail.pop(session, None)
        self.table.leave(session)

    def _decode(self, batch: ArBatch):
        return self.lm.forward(batch, hidden=True, embeds=self.inputs[: batch.input_ids.shape[0]])

    def embed(self, columns: torch.Tensor) -> torch.Tensor:
        """The model's input for columns [B, streams] of tokens: the sum of their embeddings, one lookup over the
        one table."""
        idx = (columns + self.bases).view(-1)
        return F.embedding_bag(idx, self.lm.w["tables"], self.offsets[: columns.shape[0]], mode="sum")

    def _heard(self, steps: list) -> np.ndarray:
        """What each row hears this step [B, heard codebooks]: its page of the speaker's codes; or, the speaker
        gone, the end of what it hears on the first frame after and silence on every one after that."""
        cfg = self.cfg
        heard = np.empty((len(steps), cfg.heard), dtype=np.int64)
        live = [i for i, r in enumerate(steps) if r.embeds]
        if live:
            idx = torch.as_tensor([steps[i].embeds[0] for i in live], device=self.feeds.device)
            heard[live] = self.feeds[idx // self.feed_ppc, idx % self.feed_ppc].cpu().numpy()
        for i, r in enumerate(steps):
            if not r.embeds:
                heard[i] = cfg.card if self.tail[r.session] == 0 else SILENCE[: cfg.heard]
        return heard

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        outs: list = [None] * len(steps)
        live = []
        for i, r in enumerate(steps):
            if not r.embeds:
                if self.tail.setdefault(r.session, 0) >= self.cfg.context:
                    outs[i] = self.end_token  # a tail as long as its window: it will not say it is done
                    continue
            live.append(i)
        steps = [steps[i] for i in live]
        if not steps:
            return outs
        trace = self.trace if self.trace is not None and len(self.trace) < 8 else None
        mark = self._mark(trace)
        slots = self.table.slots([r.session for r in steps])
        columns = torch.from_numpy(self.table.frame(slots, self._heard(steps))).to(self.device)
        mark("heard")
        if self.graphs is not None and self.graphs.fits(steps):
            self.inputs[: len(steps)] = self.embed(columns)
            logits, h = self.graphs.run(steps)
            sm = Sampling.build(steps, self.device)
        else:
            batch = ArBatch.build(steps, self.lm.tpp, self.lm.ppc, self.device)
            logits, h = self.lm.forward(batch, hidden=True, embeds=self.embed(columns))
            h, sm = h[batch.logits_idx], batch.sampling
        mark("forward")
        text = sample(logits, sm)
        greedy = [r.sampling["temperature"] <= 0 for r in steps]
        codes = self._predict(h, text, greedy, sm).cpu().numpy()
        mark("predict")
        frames, whole = self.table.close(slots, text.cpu().numpy(), codes)
        for j, (i, r) in enumerate(zip(live, steps)):
            said = int(frames[j, 0]) if whole[j] else TEXT_PAD
            if r.session in self.tail:
                self.tail[r.session] += 1
                if said == TEXT_EOS:
                    outs[i] = self.end_token  # the translation is over
                    continue
            frame = frames[j, 1:].tolist() if whole[j] else list(SILENCE[: self.cfg.dep_q])
            outs[i] = (said, [(("tokens", frame), 1)])
        mark("close")
        if trace is not None:
            self.trace.append((len(steps), True, mark.parts))
        return outs

    # --- graphs and timings ---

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

    @torch.inference_mode()
    def _warm(self) -> None:
        """Run what a step does outside the graphs once over every row, so a call's first frame pays for none of
        it (the first `sample` of a process, the first depformer replay)."""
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
            text = sample(torch.randn(B, self.cfg.text_card, device=self.device, dtype=self.dtype), sm)
            hidden = torch.zeros(B, self.cfg.dim, dtype=self.dtype, device=self.device)
            self._predict(hidden, text, [temperature <= 0] * B, sm).cpu()
            text.cpu()
        self.feeds[0, :B].cpu()
        torch.cuda.synchronize(self.device)

    def timed(self, reps: int = 5) -> list[tuple[tuple[int, int, int], float]]:
        """Each program as a call runs it, host work and all: a step of that many rows at a page of context, and
        the largest that fits at a whole window of it a row, on pages borrowed from the arena while no call holds
        them.  What the door knows of a round before the first call."""
        if self.graphs is None:
            return []
        b, tpp, scratch = self.binding, self.lm.tpp, self.graphs.scratch
        window = -(-self.cfg.context // tpp)
        rows = max((n for n in self.buckets if n * window <= b.arena.core.available(b.kv_class) // 2), default=0)
        emit = b.arena.named[f"{self.encoder}.emit"]
        heard = b.arena.core.alloc(emit, 1)
        pages = b.arena.core.alloc(b.kv_class, rows * window) if rows else []
        self.feeds[heard[0] // self.feed_ppc, heard[0] % self.feed_ppc] = 0  # a frame of codes that are codes
        sessions = [(1 << 62) + i for i in range(self.buckets[-1])]  # no call's

        def steps(n: int, each: int) -> list:
            return [
                SimpleNamespace(
                    session=s,
                    sample=True,
                    embeds=heard,
                    sampling=dict(self.sampling),
                    context=[],
                    tokens=[0],
                    start=each * tpp - 1,
                    base=0,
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
