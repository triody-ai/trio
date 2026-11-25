"""A tiny random MiniCPM-o in the checkpoint's own layout, and the vendor's duplex loop over it: the oracle.

`Reference` is `MiniCPMODuplex` of the checkpoint's `modeling_minicpmo.py` (`prepare`, `streaming_prefill`,
`streaming_generate`, `_convert_results_to_tts_input`) and `MiniCPMTTS.generate_chunk`, with `StreamDecoder.feed`
and `.decode` of its `utils.py`, over transformers' own Qwen3 and Llama: what the vendor's code computes, in the
order it computes it, a position at a time.  Where it draws from a distribution the reference takes the largest,
as the vendor's `decode_mode="greedy"` does for the backbone.

It departs from the vendor in one place, on purpose.  A unit that ends a turn and then listens
(`... <|turn_eos|> <|listen|>`) is, to the vendor's loop, a unit that listened: its words are never spoken, and
the speech decoder is left in the turn that is over, so the turn's last sound waits in a buffer for the next
turn.  Here, as in cesium, a turn that ends is spoken to its end and ends for the speech decoder too.
"""

import json

import pytest
import torch
import torch.nn.functional as F

transformers = pytest.importorskip("transformers")
from safetensors.torch import save_file  # noqa: E402

# The backbone's vocabulary, with the tokens that frame a unit inside it.
VOCAB, HIDDEN = 128, 64
UNIT, UNIT_END, IMAGE, IMAGE_END, LISTEN, SPEAK, TTS_BOS, CHUNK_EOS, CHUNK_TTS_EOS, TURN_EOS, TTS_PAD = range(100, 111)
ADDED = {
    "<unit>": UNIT,
    "</unit>": UNIT_END,
    "<image>": IMAGE,
    "</image>": IMAGE_END,
    "<|listen|>": LISTEN,
    "<|speak|>": SPEAK,
    "<|tts_bos|>": TTS_BOS,
    "<|chunk_eos|>": CHUNK_EOS,
    "<|chunk_tts_eos|>": CHUNK_TTS_EOS,
    "<|turn_eos|>": TURN_EOS,
    "<|tts_pad|>": TTS_PAD,
}
#: What the tokenizer says is never drawn.  The two that frame a unit are among them here: a random model would
#: say them as text, which the real one has never seen done.
BAD = [3, 4, UNIT, UNIT_END]
# The speech decoder: its table of the backbone's tokens is a little larger than the backbone's vocabulary, as in
# the checkpoint, and the vector that says begin is past it.
SPEECH_HIDDEN, SPEECH_TEXT, AUDIO_BOS, CODES = 32, 140, 130, 40
#: Positions a second of the microphone is to the backbone.
HEARD = 10
#: The audio encoder: Whisper's, small, with the positions the real one has (its thirty seconds are a rule).
EAR = {
    "d_model": 32,
    "encoder_layers": 2,
    "encoder_attention_heads": 4,
    "encoder_ffn_dim": 48,
    "num_mel_bins": 80,
    "max_source_positions": 1500,
}


def make(path, eager: float = 1.0) -> dict:
    """Write the checkpoint to `path`; its modules, for the reference.  `eager` scales the head's rows of the
    tokens that end a unit or a turn: at 1 the model is a random one, which mostly talks on; the further above 1,
    the more often it ends its turn, listens, or stops a unit before a word."""
    torch.manual_seed(0)
    llm = transformers.Qwen3ForCausalLM(
        transformers.Qwen3Config(
            vocab_size=VOCAB,
            hidden_size=HIDDEN,
            intermediate_size=96,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=4096,
            rope_theta=10000.0,
            tie_word_embeddings=False,
        )
    ).eval()
    tts = transformers.LlamaModel(
        transformers.LlamaConfig(
            vocab_size=8,  # its own table of tokens, which nothing reads
            hidden_size=SPEECH_HIDDEN,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=4096,
        )
    ).eval()
    parts = {
        "emb_text": torch.nn.Embedding(SPEECH_TEXT, SPEECH_HIDDEN),
        "emb_code": torch.nn.Embedding(CODES + 1, SPEECH_HIDDEN),
        "head_code": torch.nn.utils.parametrizations.weight_norm(
            torch.nn.Linear(SPEECH_HIDDEN, CODES + 1, bias=False), name="weight"
        ),
        "projector_semantic": torch.nn.Sequential(
            torch.nn.Linear(HIDDEN, SPEECH_HIDDEN), torch.nn.ReLU(), torch.nn.Linear(SPEECH_HIDDEN, SPEECH_HIDDEN)
        ),
    }
    with torch.no_grad():
        # Sharper heads: an argmax is then the same whoever computes it.
        llm.lm_head.weight.mul_(8)
        llm.lm_head.weight[[LISTEN, SPEAK, CHUNK_EOS, TURN_EOS]] *= eager
        parts["head_code"].parametrizations.weight.original0.mul_(8)
    proj = parts["projector_semantic"]
    ear = transformers.WhisperModel(
        transformers.WhisperConfig(**EAR, decoder_layers=1, decoder_ffn_dim=8, decoder_attention_heads=4)
    ).encoder
    heard = torch.nn.ModuleDict(
        {"linear1": torch.nn.Linear(EAR["d_model"], HIDDEN), "linear2": torch.nn.Linear(HIDDEN, HIDDEN)}
    )
    with torch.no_grad():
        # Whisper's positions are a fixed table of sines; the checkpoint's are learned, and are read as such.
        ear.embed_positions.weight.copy_(torch.randn_like(ear.embed_positions.weight) * 0.5)
    state = {f"llm.{k}": v for k, v in llm.state_dict().items()}
    state |= {f"apm.{k}": v for k, v in ear.state_dict().items()}
    state |= {f"audio_projection_layer.{k}": v for k, v in heard.state_dict().items()}
    state |= {f"tts.model.{k}": v for k, v in tts.state_dict().items()}
    state |= {
        "tts.emb_text.weight": parts["emb_text"].weight,
        "tts.emb_code.0.weight": parts["emb_code"].weight,
        "tts.head_code.0.parametrizations.weight.original0": parts["head_code"].parametrizations.weight.original0,
        "tts.head_code.0.parametrizations.weight.original1": parts["head_code"].parametrizations.weight.original1,
        "tts.projector_semantic.linear1.weight": proj[0].weight,
        "tts.projector_semantic.linear1.bias": proj[0].bias,
        "tts.projector_semantic.linear2.weight": proj[2].weight,
        "tts.projector_semantic.linear2.bias": proj[2].bias,
    }
    path.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().contiguous() for k, v in state.items()}, str(path / "model.safetensors"))
    config = {
        **llm.config.to_dict(),
        "model_type": "minicpmo",
        "audio_config": EAR,
        "audio_pool_step": 5,
        "tts_config": {
            "hidden_size": SPEECH_HIDDEN,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "max_position_embeddings": 4096,
            "num_audio_tokens": CODES + 1,
            "num_text_tokens": SPEECH_TEXT,
            "audio_bos_token_id": AUDIO_BOS,
        },
    }
    (path / "config.json").write_text(json.dumps(config))
    (path / "added_tokens.json").write_text(json.dumps(ADDED))
    (path / "tokenizer_config.json").write_text(json.dumps({"bad_token_ids": BAD}))
    return {"llm": llm, "tts": tts, **parts}


class Ear:
    """The vendor's streaming audio encoder (`processing_minicpmo.StreamingMelProcessorExact`, `MiniCPMO.
    get_audio_embedding_streaming`, `MiniCPMWhisperEncoder`) over a checkpoint `make` wrote, the slow way that is
    plainly the same: the frames of everything kept of the call are made again every second, and the encoder
    runs over all its positions since it last began again, each second seeing itself and those before it, with
    no keys or values kept."""

    def __init__(self, path):
        from safetensors.torch import load_file
        from transformers.audio_utils import mel_filter_bank

        w = load_file(str(path / "model.safetensors"))
        self.w = {k.removeprefix("apm."): v.float() for k, v in w.items() if k.startswith("apm.")}
        self.out = {
            k.removeprefix("audio_projection_layer."): v.float() for k, v in w.items() if "audio_projection" in k
        }
        self.filters = torch.from_numpy(
            mel_filter_bank(201, 80, 0.0, 8000.0, 16000, norm="slaney", mel_scale="slaney")
        ).float()
        self.heard = torch.zeros(0)  # given and not yet read
        self.kept = torch.zeros(0)  # read, thirty seconds at most
        self.base = self.seconds = self.frame = 0
        self.positions: list[torch.Tensor] = []  # of every second since the encoder began again

    def frames(self, wave: torch.Tensor) -> torch.Tensor:
        """Log-mel frames [80, T] of samples, a frame centred on every 160th, the last dropped."""
        spectrum = torch.stft(
            wave, 400, 160, window=torch.hann_window(400), center=True, pad_mode="reflect", return_complex=True
        )
        return (self.filters.T @ spectrum.abs().square()).clamp_min(1e-10).log10()[:, :-1]

    def encode(self, x: torch.Tensor, chunk: int) -> torch.Tensor:
        """Positions [T, width], told where they are, through the layers: a position sees its `chunk` and before."""
        w, heads = self.w, EAR["encoder_attention_heads"]

        def split(t: torch.Tensor) -> torch.Tensor:
            return t.view(t.shape[0], heads, -1).transpose(0, 1)

        at = torch.arange(len(x))
        hidden = (at[None, :] >= (at[:, None] // chunk + 1) * chunk).float() * -1e30
        for i in range(EAR["encoder_layers"]):
            p = f"layers.{i}."
            a = F.layer_norm(x, x.shape[-1:], w[p + "self_attn_layer_norm.weight"], w[p + "self_attn_layer_norm.bias"])
            q = F.linear(a, w[p + "self_attn.q_proj.weight"], w[p + "self_attn.q_proj.bias"])
            k = F.linear(a, w[p + "self_attn.k_proj.weight"])
            v = F.linear(a, w[p + "self_attn.v_proj.weight"], w[p + "self_attn.v_proj.bias"])
            scores = split(q) @ split(k).transpose(1, 2) / (x.shape[-1] // heads) ** 0.5 + hidden
            out = (scores.softmax(dim=-1) @ split(v)).transpose(0, 1).reshape(x.shape)
            x = x + F.linear(out, w[p + "self_attn.out_proj.weight"], w[p + "self_attn.out_proj.bias"])
            a = F.layer_norm(x, x.shape[-1:], w[p + "final_layer_norm.weight"], w[p + "final_layer_norm.bias"])
            x = x + F.linear(
                F.gelu(F.linear(a, w[p + "fc1.weight"], w[p + "fc1.bias"])), w[p + "fc2.weight"], w[p + "fc2.bias"]
            )
        return F.layer_norm(x, x.shape[-1:], w["layer_norm.weight"], w["layer_norm.bias"])

    def convolve(self, mel: torch.Tensor) -> torch.Tensor:
        w = self.w
        x = F.gelu(F.conv1d(mel[None], w["conv1.weight"], w["conv1.bias"], padding=1))
        return F.gelu(F.conv1d(x, w["conv2.weight"], w["conv2.bias"], stride=2, padding=1))[0].T

    def project(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(
            F.relu(F.linear(x, self.out["linear1.weight"], self.out["linear1.bias"])),
            self.out["linear2.weight"],
            self.out["linear2.bias"],
        )
        return y.view(-1, 5, y.shape[-1]).mean(dim=1)

    @torch.no_grad()
    def second(self, new: torch.Tensor) -> torch.Tensor:
        """A second of the microphone, 16000 samples in [-1, 1]: the ten vectors the backbone reads of it."""
        self.heard = torch.cat([self.heard, new])
        if self.seconds == 0:
            self.heard = torch.cat([torch.zeros(16560 - len(self.heard)), self.heard])
        n = 16480 if self.seconds == 0 else 16000
        self.kept, self.heard = torch.cat([self.kept, self.heard[:n]]), self.heard[n:]
        if len(self.kept) >= 480000:
            self.kept, self.base = self.kept[160000:], self.base + 1000
        logm = self.frames(self.kept)
        floor = -10.0 if len(self.kept) < 80000 else logm.max() - 8.0
        first = max(0, self.frame - 2)
        mel = (
            torch.maximum(logm[:, first - self.base : self.frame + 102 - self.base], torch.as_tensor(floor)) + 4.0
        ) / 4.0
        self.frame += 100
        x = self.convolve(mel)
        past = 50 * len(self.positions)
        if past and past + len(x) >= 1500:
            self.positions, past = [], 0
        x = x[(0 if self.seconds == 0 else 1) : -1]
        self.positions.append(x + self.w["embed_positions.weight"][past : past + 50])
        self.seconds += 1
        return self.project(self.encode(torch.cat(self.positions), 50)[-50:])

    @torch.no_grad()
    def voice(self, wave: torch.Tensor) -> torch.Tensor:
        """A reference voice whole, as a prompt holds it: the vendor's `get_audio_embedding`."""
        logm = self.frames(torch.cat([wave, torch.zeros(480000 - len(wave))]))
        mel = (torch.maximum(logm, logm.max() - 8.0) + 4.0) / 4.0
        x = self.convolve(mel[:, : -(-len(wave) // 160)])
        x = self.encode(x + self.w["embed_positions.weight"][: len(x)], 50)
        return self.project(x[: ((len(x) - 5) // 5 + 1) * 5])


class Reference:
    """The vendor's duplex session over the modules of `make`."""

    UNIT_TOKENS, RATE = 20, 25

    def __init__(self, llm, tts, emb_text, emb_code, head_code, projector_semantic):
        self.llm, self.tts = llm, tts
        self.emb_text, self.emb_code, self.head_code, self.projector = emb_text, emb_code, head_code, projector_semantic
        self.forbidden = [TTS_PAD, *BAD, CHUNK_EOS]
        self.cache = None  # the backbone's
        self.generated: list[int] = []
        self.turn_ended = True
        self.tts_cache, self.tts_pos = None, 0

    # ----- StreamDecoder -----

    def embed(self, *tokens: int) -> torch.Tensor:
        return self.llm.model.embed_tokens(torch.tensor(tokens))

    @torch.no_grad()
    def feed(self, embeds: torch.Tensor):
        past = 0 if self.cache is None else self.cache.get_seq_length()
        out = self.llm(
            inputs_embeds=embeds[None],
            position_ids=torch.arange(past, past + len(embeds))[None],
            past_key_values=self.cache,
            use_cache=True,
            output_hidden_states=True,
        )
        self.cache = out.past_key_values
        return self.llm.lm_head(out.hidden_states[-1])[:, -1], out.hidden_states[-1]

    def decode(self, logits: torch.Tensor) -> int:
        logits = logits.clone()
        if int(logits[0].argmax()) == CHUNK_EOS:
            return CHUNK_EOS
        logits[:, self.forbidden] = float("-inf")
        for token in set(self.generated[-512:]):
            logits[0, token] /= 1.05
        token = int(logits.argmax(dim=-1))
        self.generated.append(token)
        return token

    # ----- MiniCPMODuplex -----

    def prepare(self, before: list[int], voice: torch.Tensor | None = None, after: tuple[int, ...] = ()) -> None:
        for token in before:
            self.feed(self.embed(token))
        if voice is not None:
            self.feed(voice)
        for token in after:
            self.feed(self.embed(token))

    def unit(self, heard: torch.Tensor, seen: torch.Tensor | None = None) -> tuple[list[int], list[int] | None, bool]:
        """A second of the call: what the backbone says of it (to `<unit>`, where it waits), the codes the speech
        decoder says (None of a unit that only listened), and whether the turn ended with it."""
        # streaming_prefill
        self.feed(self.embed(UNIT))
        if seen is not None:
            self.feed(self.embed(IMAGE))
            self.feed(seen)
            self.feed(self.embed(IMAGE_END))
        logits, _ = self.feed(heard)
        # streaming_generate
        ids, spoken, end_of_turn, said = [], [], False, 0
        for j in range(self.UNIT_TOKENS):
            if j == self.UNIT_TOKENS - 1:
                self.feed(self.embed(CHUNK_EOS))
                ids.append(CHUNK_EOS)
                break
            token = self.decode(logits)
            if token == LISTEN and not self.turn_ended:
                token = TTS_BOS
            ids.append(token)
            if token in (LISTEN, CHUNK_EOS, CHUNK_TTS_EOS):
                self.feed(self.embed(token))
                break
            self.turn_ended = False
            logits, hidden = self.feed(self.embed(token))
            end_of_turn = token == TURN_EOS
            self.turn_ended = end_of_turn
            said += 1
            if j:
                spoken.append((token, hidden[0]))
        self.feed(self.embed(UNIT_END))
        ids += [UNIT_END, UNIT]
        if ids[-3] == LISTEN and not spoken:
            # Nothing to speak.  A turn that ended with a first token and no word ends for the decoder too.
            if end_of_turn:
                self.tts_cache, self.tts_pos = None, 0
            return ids, None, end_of_turn
        # _convert_results_to_tts_input
        begin = self.emb_text(torch.tensor([AUDIO_BOS]))
        if spoken:
            tokens = self.emb_text(torch.tensor([token for token, _ in spoken]))
            hidden = F.normalize(self.projector(torch.cat([h for _, h in spoken])), p=2, dim=-1)
            condition = torch.cat([tokens + hidden, begin])
        else:
            condition = begin
        free = end_of_turn or self.tts_pos == 0
        codes = self.generate_chunk(condition, min_new=0 if free else self.RATE + 1)
        if end_of_turn:
            self.tts_cache, self.tts_pos = None, 0
        else:
            self.tts_pos += len(condition) + len(codes)
        return ids, codes, end_of_turn

    # ----- MiniCPMTTS.generate_chunk -----

    @torch.no_grad()
    def generate_chunk(self, condition: torch.Tensor, min_new: int) -> list[int]:
        eos, new = CODES, []
        for t in range(self.RATE + 1):
            if t == 0:
                x, positions = condition, range(self.tts_pos, self.tts_pos + len(condition))
            else:
                x, positions = self.emb_code(torch.tensor([new[-1]])), [self.tts_pos + len(condition) + t - 1]
            out = self.tts(
                inputs_embeds=x[None],
                position_ids=torch.tensor(list(positions))[None],
                past_key_values=self.tts_cache,
                use_cache=True,
            )
            self.tts_cache = out.past_key_values
            logits = self.head_code(out.last_hidden_state)[0, -1] / 0.8
            if t:
                last = torch.tensor(new[-16:])
                alpha = 1.05 ** F.one_hot(last, CODES + 1).sum(0)
                logits = torch.where(logits < 0, logits * alpha, logits / alpha)
            if t < min_new:
                logits[eos] = float("-inf")
            code = int(logits.argmax())
            if code == eos:
                break
            new.append(code)
        return new[: self.RATE]
