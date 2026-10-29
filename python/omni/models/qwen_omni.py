"""Qwen2.5-Omni: thinker -> talker -> token2wav.

The thinker is a Qwen2 decoder that, besides its text, emits one page per
position holding its last hidden state plus the token's embedding (port
1).  The talker is a Qwen2 decoder over codec tokens fed by those pages:
its prompt is the thinker's prompt vectors, the speaker's text-bos vector
and the first reply vector; every later step adds its codec token's
embedding to the next reply vector, then to the text-eos vector, then to
pads.  token2wav turns the codec sequence into 24 kHz audio with a
flow-matching DiT and BigVGAN.

Text in only: the audio and vision encoders are not loaded yet.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from ..batch import ArBatch
from ..kernels.sample import penalize, sample
from ..stepper import Binding, Manifest, Stepper
from . import loader
from .llama import Llama
from .snac import adopt

SAMPLE_RATE = 24000
TALKER_SAMPLING = {"temperature": 0.9, "top_k": 40, "top_p": 0.8, "repetition_penalty": 1.05, "max_new": 4096}
#: The system prompt the model was trained to speak under.  Without it the talker is off-distribution.
SYSTEM_PROMPT = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory "
                 "and visual inputs, as well as generating text and speech.")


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


class Thinker(Llama):
    """The thinker: text on port 0 and, for requests with a speaker, hidden-state pages for the talker on port 1."""

    def __init__(self, model: str, dtype: torch.dtype | None = None, **kw):
        path = loader.resolve(model)
        thinker, talker, _ = configs(path)
        super().__init__(model, name="thinker", dtype=dtype, config=thinker["text_config"], prefix="thinker.", **kw)
        self.text_eos = talker["tts_text_end_token_id"]

    def bind(self, b: Binding) -> None:
        super().bind(b)
        bytes_per_vector = self.cfg.hidden * self.w["embed"].element_size()
        self.feed_class = b.arena.page_class("thinker.feed", bytes_per_vector)
        self.feeds = b.arena.pages(bytes_per_vector, (self.cfg.hidden,), self.dtype)
        self.feed_ppc = self.feeds.shape[1]

    def _emit(self, vectors: torch.Tensor) -> tuple:
        """Store vectors [n, hidden] in fresh pages; return the element for port 1."""
        pages = self.binding.arena.core.alloc(self.feed_class, vectors.shape[0])
        idx = torch.tensor(pages, device=self.device)
        self.feeds[idx // self.feed_ppc, idx % self.feed_ppc] = vectors.to(self.dtype)
        return ("pages", self.feed_class, pages), vectors.shape[0]

    def _token_vector(self, token: int) -> torch.Tensor:
        return self.w["embed"][torch.tensor([token], device=self.device)]

    @torch.inference_mode()
    def step(self, rows: list) -> list:
        if all(r.cond is None for r in rows):
            return super().step(rows)  # text only, through the captured graphs
        batch = ArBatch.build(rows, self.tpp, self.ppc, self.device)
        logits, hidden = self.forward(batch, hidden=True)
        feeds = hidden + self.w["embed"][batch.input_ids]
        s = batch.sampling
        sampled = {}
        if s.rows:
            penalize(logits, s)
            sampled = dict(zip(s.rows, sample(logits, s, self.generator).tolist()))
        cu = batch.cu_seqlens_q.tolist()
        outs = []
        for i, r in enumerate(rows):
            t = sampled.get(i)
            if r.cond is None:  # no speaker: text only
                outs.append(t)
                continue
            done = t is not None and (t in r.sampling["eos"] or r.generated + 1 >= r.sampling["max_new"])
            extras = []
            # The speaker's text-bos vector goes between the prompt and the first reply vector.
            if r.generated == 1:
                extras.append(self._emit(self._token_vector(r.cond[1][0])))
            extras.append(self._emit(feeds[cu[i] : cu[i + 1]]))
            if done:
                if r.generated == 0:
                    extras.append(self._emit(self._token_vector(r.cond[1][0])))
                extras.append(self._emit(self._token_vector(self.text_eos)))
            outs.append(extras if t is None else (t, extras))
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

    def __init__(self, model: str, dtype: torch.dtype | None = None, tokens_per_page: int = 16, max_tokens: int = 4096,
                 max_rows: int = 64):
        path = loader.resolve(model)
        _, talker, _ = configs(path)
        self.codec_bos = talker["tts_codec_start_token_id"]
        self.codec_pad = talker["tts_codec_pad_token_id"]
        self.codec_mask = talker["tts_codec_mask_token_id"]
        self.text_pad = talker["tts_text_pad_token_id"]
        self.sampling = {**TALKER_SAMPLING, "eos": [self.codec_pad, talker["tts_codec_end_token_id"]]}
        self.lm = TalkerLM(model, talker["embedding_size"], name="talker", dtype=dtype, tokens_per_page=tokens_per_page,
                           max_tokens=max_tokens, max_rows=max_rows, config=talker_text_config(talker), prefix="talker.")
        m = self.lm.manifest
        self.manifest = Manifest(name=m.name, kind="fed", max_tokens=m.max_tokens, max_rows=m.max_rows, kv=m.kv,
                                 state_bytes_per_token=m.state_bytes_per_token)

    def bind(self, b: Binding) -> None:
        lm = self.lm
        lm.bind(b)
        self.device = b.device
        self.dtype = lm.dtype
        # Pages the thinker filled: same bytes per page, so the same (chunk, slot) view reaches them.
        bytes_per_vector = lm.embedding_size * lm.w["embed"].element_size()
        self.feeds = b.arena.pages(bytes_per_vector, (lm.embedding_size,), self.dtype)
        self.feed_ppc = self.feeds.shape[1]
        # The thinker's embedding of its text-pad token, added once the reply vectors are exhausted.
        for name, tensor in loader.tensors(lm.path):
            if name == "thinker.model.embed_tokens.weight":
                self.pad_vector = tensor[self.text_pad].to(b.device, self.dtype)
                break
        else:
            raise ValueError("checkpoint lacks thinker.model.embed_tokens.weight")

    def _vectors(self, pages: list[int]) -> torch.Tensor:
        idx = torch.tensor(pages, device=self.device)
        return self.feeds[idx // self.feed_ppc, idx % self.feed_ppc]

    def _codec_context(self, r) -> list[int]:
        """The codec-side ids transformers would have seen, for the repetition penalty."""
        generated = [t for t in r.context if t >= 0] + [t for t in r.tokens if t >= 0]
        return [self.codec_mask] * (r.warmup - 2) + [self.codec_pad, self.codec_bos] + generated

    @torch.inference_mode()
    def step(self, rows: list) -> list:
        lm = self.lm
        batch = ArBatch.build(rows, lm.tpp, lm.ppc, self.device)
        x = torch.empty(batch.input_ids.shape[0], lm.embedding_size, dtype=self.dtype, device=self.device)
        cu = batch.cu_seqlens_q.tolist()
        for i, r in enumerate(rows):
            s, e = cu[i], cu[i + 1]
            if r.start < r.warmup:
                # Prompt chunk: thinker vectors, with codec pad and bos added to the last two positions.
                v = self._vectors(r.embeds).clone()
                for pos, tok in ((r.warmup - 2, self.codec_pad), (r.warmup - 1, self.codec_bos)):
                    if r.start <= pos < r.start + len(r.tokens):
                        v[pos - r.start] += lm.w["embed"][tok]
                x[s:e] = v
            else:
                text = self._vectors(r.embeds)[0] if r.embeds else self.pad_vector
                x[s:e] = lm.w["embed"][batch.input_ids[s:e]] + text
        logits = lm.forward(batch, embeds=F.linear(x, lm.w["proj.w"], lm.w["proj.b"]))
        outs: list = [None] * len(rows)
        sm = batch.sampling
        if sm.rows:
            sm.seen = [self._codec_context(rows[i]) for i in sm.rows]
            penalize(logits, sm)
            logits[:, self.codec_bos] = float("-inf")
            for row, tok in zip(sm.rows, sample(logits, sm, lm.generator).tolist()):
                outs[row] = tok
        return outs


class Token2Wav(Stepper):
    """The whole codec sequence to 24 kHz PCM16, through transformers' DiT and BigVGAN."""

    manifest = Manifest(name="token2wav", kind="map", max_tokens=1 << 20, max_rows=4)

    def __init__(self, model: str, steps: int = 10, guidance: float = 0.5):
        self.path = loader.resolve(model)
        self.steps = steps
        self.guidance = guidance
        self.speakers = speakers(self.path)
        self.names = list(self.speakers)

    def bind(self, b: Binding) -> None:
        from transformers import Qwen2_5OmniToken2WavConfig
        from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
            Qwen2_5OmniToken2WavModel,
        )

        _, talker, t2w = configs(self.path)
        self.eos = {talker["tts_codec_pad_token_id"], talker["tts_codec_end_token_id"]}
        cfg = Qwen2_5OmniToken2WavConfig.from_dict(t2w)
        self.model = Qwen2_5OmniToken2WavModel._from_config(cfg, attn_implementation="sdpa").float().eval()
        state = {name[len("token2wav."):]: t for name, t in loader.tensors(self.path) if name.startswith("token2wav.")}
        self.model.load_state_dict(state, strict=True)
        self.model.to(b.device)
        self.run = adopt(self.model, b.arena)
        self.device = b.device

    @torch.inference_mode()
    def step(self, rows: list) -> list:
        outs = []
        for r in rows:
            codes = [t for _, _, (_, v) in r.elements for t in v]
            for i, t in enumerate(codes):
                if t in self.eos:
                    codes = codes[:i]
                    break
            if not codes:
                outs.append([])
                continue
            spk = self.speakers[self.names[r.cond[1][0] if r.cond else 0]]
            wav = self.model(
                torch.tensor([codes], device=self.device),
                conditioning=spk["cond"].to(self.device).float()[None],
                reference_mel=spk["ref_mel"].to(self.device).float()[None],
                num_steps=self.steps,
                guidance_scale=self.guidance,
            )
            pcm = (wav.reshape(-1).clamp(-1, 1) * 32767).to(torch.int16).cpu()
            outs.append([(("bytes", pcm.numpy().tobytes()), pcm.numel())])
        return outs
