"""A tiny random MiniCPM-o in the checkpoint's own layout, and the vendor's duplex loop over it: the oracle.

`Reference` is `MiniCPMODuplex` of the checkpoint's `modeling_minicpmo.py` (`prepare`, `streaming_prefill`,
`streaming_generate`, `_convert_results_to_tts_input`) and `MiniCPMTTS.generate_chunk`, with `StreamDecoder.feed`
and `.decode` of its `utils.py`, over transformers' own Qwen3 and Llama: what the vendor's code computes, in the
order it computes it, a position at a time.  Where it draws from a distribution the reference takes the largest,
as the vendor's `decode_mode="greedy"` does for the backbone.

`Reference(window=W)` keeps the backbone's cache as Realtime-Venus's `use_memory` loop does: after the `</unit>` of a
second, while the seconds it keeps span `W` or more, the oldest unit it keeps (a second's or a result's) is
dropped, and the keys after it are turned back to where they now are (`utils.drop_tokens_from_cache`,
`realign_rotary_suffix`, `register_unit_start`/`_end` and `_drop_next_unit` of the checkpoint's `utils.py`;
`enforce_online_context_window` of its `memory_adapter`).

`Reference(venus=True)` is Realtime-Venus's loop, which is MiniCPM-o's but in three places: text the call is told
is read before the backbone draws, after a second's audio or as a unit of its own (`streaming_prefill`), what the backbone hands off is
never spoken, and a unit of nothing but that ends the speech decoder's turn (`streaming_generate`,
`_convert_results_to_tts_input`).  `make(delegating=...)` writes a checkpoint with the tokens that frame them.

It departs from the vendor in one place, on purpose.  A unit that ends a turn and then listens
(`... <|turn_eos|> <|listen|>`) is, to the vendor's loop, a unit that listened: its words are never spoken, and
the speech decoder is left in the turn that is over, so the turn's last sound waits in a buffer for the next
turn.  Here, as in trio, a turn that ends is spoken to its end and ends for the speech decoder too.
"""

import json
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

transformers = pytest.importorskip("transformers")
from safetensors.torch import save_file  # noqa: E402

# The backbone's vocabulary, with the tokens that frame a unit inside it.
VOCAB, HIDDEN = 128, 64
UNIT, UNIT_END, IMAGE, IMAGE_END, LISTEN, SPEAK, TTS_BOS, CHUNK_EOS, CHUNK_TTS_EOS, TURN_EOS, TTS_PAD = range(100, 111)
# Realtime-Venus's: what frames a task handed off, and a result told.
DELEGATE, DELEGATE_END, BACKEND, BACKEND_END = range(111, 115)
#: The word a task is, where `make(worded=True)` makes every task one.
TASK = 50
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
VENUS = {"<delegate>": DELEGATE, "</delegate>": DELEGATE_END, "<backend>": BACKEND, "</backend>": BACKEND_END}
#: Sage-Interaction's handoff is the action token, and a result is a tool turn.  No `</delegate>`, no `<backend>`.
IM_START, IM_END = 116, 117
SAGE = {"<|delegate|>": DELEGATE, "<|im_start|>": IM_START, "<|im_end|>": IM_END}
#: What the tokenizer leaves out of a text: every token it adds.
SPECIAL = frozenset([*ADDED.values(), *VENUS.values()])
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
#: The vision encoder: SigLIP's, small.  It learned positions ten a side, and a frame is as large as a square of
#: eight patches a side: a frame's patches fall unevenly among the positions, as the real one's thirty-two a side
#: do among seventy.
EYE = {
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_channels": 3,
    "image_size": 40,
    "patch_size": 4,
    "hidden_act": "gelu_pytorch_tanh",
    "layer_norm_eps": 1e-6,
}
#: Vectors a frame is to the backbone, and the side in pixels of the square a frame is as large as.
SEEN, SCALE = 64, 32


def make(path, eager: float = 1.0, delegating: float | None = None, worded: bool = False, sage: bool = False) -> dict:
    """Write the checkpoint to `path`; its modules, for the reference.  `eager` scales the head's rows of the
    tokens that end a unit or a turn: at 1 the model is a random one, which mostly talks on; the further above 1,
    the more often it ends its turn, listens, or stops a unit before a word.  `delegating`: a Realtime-Venus,
    with the tokens of a task and a result, whose head's rows of the two that frame a task it scales: the
    further above 1, the more often it hands a task off.  `sage`: the same handoff as an action token
    (`<|delegate|>`), closed by the unit, whose head's row of that token is scaled the same way.  `worded`: a
    task it begins is a word, and closed, as the real checkpoint's are whole; a random model's mostly has a mark
    of its own in it, which makes it none."""
    if sage and delegating is not None:
        raise ValueError("a checkpoint hands a task off one way")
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
            # Heads of 16: the least a fast kernel's matrix product on a card takes.
            num_attention_heads=2,
            num_key_value_heads=2,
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
        if delegating is not None:
            llm.lm_head.weight[[DELEGATE, DELEGATE_END]] *= delegating
        if sage:
            llm.lm_head.weight[DELEGATE] *= delegating or 8
        if worded:
            # What the backbone says next is mostly the token it read, so large is that token's vector: `<delegate>`
            # reads as the word's row of the head, and the word as `</delegate>`'s.  The action token reads as the
            # word, and the word as the unit's terminator.
            head, table = llm.lm_head.weight, llm.model.embed_tokens.weight
            chain = ((DELEGATE, TASK), (TASK, CHUNK_EOS if sage else DELEGATE_END))
            for read, next_ in chain:
                table[read] = head[next_] / head[next_].norm() * 100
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
    # The eye is made last: what was made before it is what it was when the checkpoint had none.
    eye = transformers.SiglipVisionModel(transformers.SiglipVisionConfig(**EYE, vision_use_head=False))
    resampler = torch.nn.ModuleDict(
        {
            "kv_proj": torch.nn.Linear(EYE["hidden_size"], HIDDEN, bias=False),
            "attn": torch.nn.MultiheadAttention(HIDDEN, max(1, HIDDEN // 128)),
            "ln_q": torch.nn.LayerNorm(HIDDEN, eps=1e-6),
            "ln_kv": torch.nn.LayerNorm(HIDDEN, eps=1e-6),
            "ln_post": torch.nn.LayerNorm(HIDDEN, eps=1e-6),
        }
    )
    with torch.no_grad():
        # A norm's weights are ones and a bias is zeros until they are trained: here each is something, so that
        # one read for another, or not read, is a different answer.
        for p in [*eye.parameters(), *resampler.parameters()]:
            if p.dim() == 1:
                p.add_(torch.randn_like(p) * 0.2)
    state = {f"llm.{k}": v for k, v in llm.state_dict().items()}
    state |= {f"apm.{k}": v for k, v in ear.state_dict().items()}
    state |= {f"audio_projection_layer.{k}": v for k, v in heard.state_dict().items()}
    state |= {f"vpm.{k.removeprefix('vision_model.')}": v for k, v in eye.state_dict().items()}
    state |= {f"resampler.{k}": v for k, v in resampler.state_dict().items()}
    state |= {"resampler.query": torch.randn(SEEN, HIDDEN) * 0.5, "resampler.proj": torch.randn(HIDDEN, HIDDEN) / 8}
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
        "vision_config": EYE,
        "query_num": SEEN,
        "drop_vision_last_layer": False,
        "tts_config": {
            "hidden_size": SPEECH_HIDDEN,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "max_position_embeddings": 4096,
            "num_audio_tokens": CODES + 1,
            "num_text_tokens": SPEECH_TEXT,
            "audio_bos_token_id": AUDIO_BOS,
        },
    }
    (path / "config.json").write_text(json.dumps(config))
    added = {**ADDED, **(VENUS if delegating is not None else {}), **(SAGE if sage else {})}
    (path / "added_tokens.json").write_text(json.dumps(added))
    decoder = {str(i): {"content": name, "special": True} for name, i in added.items()}
    (path / "tokenizer_config.json").write_text(json.dumps({"bad_token_ids": BAD, "added_tokens_decoder": decoder}))
    seen = {"scale_resolution": SCALE, "patch_size": EYE["patch_size"], "norm_mean": [0.5] * 3, "norm_std": [0.5] * 3}
    (path / "preprocessor_config.json").write_text(json.dumps(seen))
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


def a_view(width: int, height: int, seed: int) -> np.ndarray:
    """What a camera might give, [height, width, 3] of uint8: shapes of colour with grain over them."""
    g = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    waves = [np.sin(x * g.uniform(0.05, 0.4) + y * g.uniform(0.05, 0.4) + g.uniform(0, 6)) for _ in range(3)]
    view = 128 + 90 * np.stack(waves, axis=-1) + g.normal(0, 12, (height, width, 3))
    return view.clip(0, 255).astype(np.uint8)


def sines(width: int, size: tuple[int, int]) -> np.ndarray:
    """The vendor's `get_2d_sincos_pos_embed`: where each place of a grid `size` (rows, columns) is, [rows,
    columns, width]."""
    grid_h = np.arange(size[0], dtype=np.float32)
    grid_w = np.arange(size[1], dtype=np.float32)
    grid = np.stack(np.meshgrid(grid_w, grid_h), axis=0)  # the columns go first

    def along(dim: int, pos: np.ndarray) -> np.ndarray:
        omega = np.arange(dim // 2, dtype=np.float32)
        omega /= dim / 2.0
        omega = 1.0 / 10000**omega
        out = np.einsum("hw,d->hwd", pos, omega)
        return np.concatenate([np.sin(out), np.cos(out)], axis=-1)

    return np.concatenate([along(width // 2, grid[0]), along(width // 2, grid[1])], axis=-1)


class Eye:
    """The vendor's vision path over a checkpoint `make` wrote, a frame at a time, as its duplex loop sees them:
    `MiniCPMVImageProcessor.preprocess` of an image it does not slice (`max_slice_nums=1`: `slice_image`,
    `find_best_resize`, `reshape_by_patch`), `MiniCPMO.get_vision_embedding`, `SiglipVisionTransformer` with its
    attention written out, and `Resampler` over torch's own `multi_head_attention_forward`."""

    def __init__(self, path):
        from safetensors.torch import load_file

        w = load_file(str(path / "model.safetensors"))
        self.w = {k.removeprefix("vpm."): v.float() for k, v in w.items() if k.startswith("vpm.")}
        self.r = {k.removeprefix("resampler."): v.float() for k, v in w.items() if k.startswith("resampler.")}
        self.where = torch.from_numpy(sines(HIDDEN, (70, 70))).float()

    def preprocess(self, image) -> tuple[torch.Tensor, tuple[int, int]]:
        """An image as the processor hands it on: its patches side by side [3, patch, patches * patch], and its
        rows and columns of them."""
        from PIL import Image

        patch = EYE["patch_size"]
        image = image.convert("RGB")
        # find_best_resize, which may make an image larger
        width, height = image.size
        r = width / height
        height = int(SCALE / math.sqrt(r))
        width = int(height * r)
        best = (max(round(width / patch) * patch, patch), max(round(height / patch) * patch, patch))
        source = image.resize(best, resample=Image.Resampling.BICUBIC)
        x = np.array(source).astype(np.float32) / 255
        x = (x - np.array([0.5, 0.5, 0.5], dtype=np.float32)) / np.array([0.5, 0.5, 0.5], dtype=np.float32)
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))
        # reshape_by_patch
        patches = F.unfold(x, (patch, patch), stride=(patch, patch))
        patches = patches.reshape(x.size(0), patch, patch, -1)
        patches = patches.permute(0, 1, 3, 2).reshape(x.size(0), patch, -1)
        return patches, (x.shape[1] // patch, x.shape[2] // patch)

    def encode(self, patches: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """`get_vision_embedding` of one image, and the encoder over it: its patches [rows * columns, width]."""
        w, patch, heads = self.w, EYE["patch_size"], EYE["num_attention_heads"]
        pixels = patches.flatten(end_dim=1).permute(1, 0)[None]  # padded to the longest of one
        B, L, _ = pixels.shape
        pixels = pixels.permute(0, 2, 1).reshape(B, 3, -1, L)
        # SiglipVisionEmbeddings
        x = F.conv2d(pixels, w["embeddings.patch_embedding.weight"], w["embeddings.patch_embedding.bias"], stride=patch)
        x = x.flatten(2).transpose(1, 2)[0]
        side = EYE["image_size"] // patch
        boundaries = torch.arange(1 / side, 1.0, 1 / side)
        nb_patches_h, nb_patches_w = torch.tensor(size, dtype=torch.int32)
        fractional_coords_h = torch.arange(0, 1 - 1e-6, 1 / nb_patches_h)
        fractional_coords_w = torch.arange(0, 1 - 1e-6, 1 / nb_patches_w)
        bucket_coords_h = torch.bucketize(fractional_coords_h, boundaries, right=True)
        bucket_coords_w = torch.bucketize(fractional_coords_w, boundaries, right=True)
        position_ids = (bucket_coords_h[:, None] * side + bucket_coords_w).flatten()
        x = x + w["embeddings.position_embedding.weight"][position_ids]

        def split(t: torch.Tensor) -> torch.Tensor:
            return t.view(t.shape[0], heads, -1).transpose(0, 1)

        def norm(t: torch.Tensor, name: str) -> torch.Tensor:
            return F.layer_norm(t, t.shape[-1:], w[name + ".weight"], w[name + ".bias"], 1e-6)

        # SiglipEncoder, every patch attending to every other: one image has no padding
        for i in range(EYE["num_hidden_layers"]):
            p = f"encoder.layers.{i}."
            a = norm(x, p + "layer_norm1")
            q = F.linear(a, w[p + "self_attn.q_proj.weight"], w[p + "self_attn.q_proj.bias"])
            k = F.linear(a, w[p + "self_attn.k_proj.weight"], w[p + "self_attn.k_proj.bias"])
            v = F.linear(a, w[p + "self_attn.v_proj.weight"], w[p + "self_attn.v_proj.bias"])
            scores = split(q) @ split(k).transpose(1, 2) * (x.shape[-1] // heads) ** -0.5
            out = (scores.softmax(dim=-1) @ split(v)).transpose(0, 1).reshape(x.shape)
            x = x + F.linear(out, w[p + "self_attn.out_proj.weight"], w[p + "self_attn.out_proj.bias"])
            a = F.linear(norm(x, p + "layer_norm2"), w[p + "mlp.fc1.weight"], w[p + "mlp.fc1.bias"])
            x = x + F.linear(F.gelu(a, approximate="tanh"), w[p + "mlp.fc2.weight"], w[p + "mlp.fc2.bias"])
        return norm(x, "post_layernorm")

    def resample(self, x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """`Resampler.forward` of one image's patches: the queries' vectors of it [queries, hidden]."""
        r = self.r
        tgt_h, tgt_w = size

        def norm(t: torch.Tensor, name: str) -> torch.Tensor:
            return F.layer_norm(t, t.shape[-1:], r[name + ".weight"], r[name + ".bias"], 1e-6)

        pos_embed = self.where[:tgt_h, :tgt_w, :].reshape((tgt_h * tgt_w, -1))[:, None]  # L, B, D
        x = norm(F.linear(x, r["kv_proj.weight"]), "ln_kv")[:, None]
        q = norm(r["query"], "ln_q")[:, None]
        out, _ = F.multi_head_attention_forward(
            q,
            x + pos_embed,
            x,
            HIDDEN,
            max(1, HIDDEN // 128),
            r["attn.in_proj_weight"],
            r["attn.in_proj_bias"],
            None,
            None,
            False,
            0.0,
            r["attn.out_proj.weight"],
            r["attn.out_proj.bias"],
            training=False,
            key_padding_mask=torch.zeros((1, tgt_h * tgt_w), dtype=torch.bool),
            need_weights=False,
        )
        return norm(out[:, 0], "ln_post") @ r["proj"]

    @torch.no_grad()
    def frame(self, image) -> torch.Tensor:
        """A frame of the camera, a PIL image of any size: the sixty-four vectors the backbone reads of it."""
        patches, size = self.preprocess(image)
        return self.resample(self.encode(patches, size), size)


class Reference:
    """The vendor's duplex session over the modules of `make`."""

    UNIT_TOKENS, RATE = 20, 25

    def __init__(
        self, llm, tts, emb_text, emb_code, head_code, projector_semantic, venus: bool = False, window: int = 0
    ):
        self.llm, self.tts = llm, tts
        self.venus = venus
        #: The backbone's units, (unit, length) each, the system prompt's length before them; the seconds of them
        #: it keeps; and how many it has dropped.
        self.window, self.history, self.seconds, self.preserve, self.dropped = window, [], [], 0, 0
        self.handing = False  # `_delegate_tts_skip`
        self.flushed = False  # `_delegate_turn_preflushed`
        #: Turns of speech the speech decoder has ended: a stretch of its stream each; and of them, those a
        #: second of nothing but a task ended.
        self.closed = self.flushes = 0
        self.emb_text, self.emb_code, self.head_code, self.projector = emb_text, emb_code, head_code, projector_semantic
        self.forbidden = [TTS_PAD, *BAD, CHUNK_EOS]
        self.cache = None  # the backbone's
        #: Of every second, what the backbone was given of its unit, in order, and where the audio was in it:
        #: what a question recalls of it (`memory.Memory`), as the vendor's memory keeps it.
        self.recorded: list[tuple[torch.Tensor, slice]] = []
        self.fed: list[torch.Tensor] | None = None
        self.generated: list[int] = []
        self.turn_ended = True
        self.tts_cache, self.tts_pos = None, 0

    # ----- StreamDecoder -----

    def embed(self, *tokens: int) -> torch.Tensor:
        return self.llm.model.embed_tokens(torch.tensor(tokens))

    @torch.no_grad()
    def feed(self, embeds: torch.Tensor):
        if self.fed is not None:
            self.fed.append(embeds.reshape(-1, embeds.shape[-1]))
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
        self.preserve = self.cache.get_seq_length()  # register_system_prompt

    def unit(
        self, heard: torch.Tensor | None, seen: torch.Tensor | None = None, told: list[int] | None = None
    ) -> tuple[list[int], list[int] | None, bool]:
        """A second of the call: what the backbone says of it (to `<unit>`, where it waits), the codes the speech
        decoder says (None of a unit that only listened), and whether the turn ended with it.  `told`: tokens of
        text read after the second's audio, or alone (`heard` None), as Realtime-Venus's demo reads a result
        (`streaming_prefill(None, None, [text])`, its TEXT mode): the backbone draws after them."""
        # streaming_prefill
        start = self.cache.get_seq_length()  # register_unit_start
        self.fed = []
        self.feed(self.embed(UNIT))
        if seen is not None:
            self.feed(self.embed(IMAGE))
            self.feed(seen)
            self.feed(self.embed(IMAGE_END))
        audio = slice(sum(map(len, self.fed)), sum(map(len, self.fed)) + (0 if heard is None else len(heard)))
        if heard is not None:
            logits, _ = self.feed(heard)
        if told:
            logits, _ = self.feed(self.embed(*told))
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
        if heard is not None:
            self.recorded.append((torch.cat(self.fed), audio))
        self.fed = None
        self.history.append(self.cache.get_seq_length() - start)  # register_unit_end
        if self.window and heard is not None:
            # enforce_online_context_window: the seconds kept, each a second after the one before it.
            self.seconds.append(len(self.seconds) + self.dropped)
            while self.seconds[-1] - self.seconds[0] >= self.window:
                self.drop(self.history.pop(0))  # _drop_next_unit: the oldest unit, whatever it was of
                self.seconds.pop(0)
                self.dropped += 1
        ids += [UNIT_END, UNIT]
        if ids[-3] == LISTEN and not spoken:
            # Nothing to speak.  A turn that ended with a first token and no word ends for the decoder too.
            if end_of_turn:
                self.closed += self.tts_cache is not None
                self.tts_cache, self.tts_pos = None, 0
            return ids, None, end_of_turn
        begin = self.emb_text(torch.tensor([AUDIO_BOS]))
        if self.venus:
            kept, handed = self.delegated([token for token, _ in spoken])
            if handed and not kept:
                # Nothing speakable this second: a turn of speech that is open is flushed and ended.
                codes = None
                if self.tts_cache is not None:
                    codes = self.generate_chunk(begin, min_new=0)
                    self.tts_cache, self.tts_pos, self.closed = None, 0, self.closed + 1
                    self.flushes += 1
                    if not end_of_turn:
                        self.flushed = True
                elif end_of_turn:
                    self.flushed = False
                return ids, codes, end_of_turn
            if end_of_turn and self.flushed and all(token in SPECIAL for token, _ in spoken):
                self.flushed = False
                return ids, None, end_of_turn
            self.flushed = False
            spoken = [spoken[k] for k in kept]
        # _convert_results_to_tts_input
        if spoken:
            tokens = self.emb_text(torch.tensor([token for token, _ in spoken]))
            hidden = F.normalize(self.projector(torch.cat([h for _, h in spoken])), p=2, dim=-1)
            condition = torch.cat([tokens + hidden, begin])
        else:
            condition = begin
        free = end_of_turn or self.tts_pos == 0
        codes = self.generate_chunk(condition, min_new=0 if free else self.RATE + 1)
        if end_of_turn:
            self.tts_cache, self.tts_pos, self.closed = None, 0, self.closed + 1
        else:
            self.tts_pos += len(condition) + len(codes)
        return ids, codes, end_of_turn

    def drop(self, length: int) -> None:
        """`drop_tokens_from_cache`: the `length` positions after the system prompt out of every layer, and the
        keys after them turned to where they now are (`realign_rotary_suffix`)."""
        preserve, total = self.preserve, self.cache.get_seq_length()
        old = torch.arange(preserve + length, total)
        new = torch.arange(preserve, total - length)
        for layer in self.cache.layers:
            k, v = layer.keys, layer.values
            suffix = k[:, :, preserve + length :]
            if suffix.numel():
                suffix = self.realign(suffix, old, new)
            layer.keys = torch.cat([k[:, :, :preserve], suffix], dim=-2).contiguous()
            layer.values = torch.cat([v[:, :, :preserve], v[:, :, preserve + length :]], dim=-2).contiguous()

    def realign(self, keys: torch.Tensor, old: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
        """`realign_rotary_suffix`, with `get_rotary_cos_sin` and `rotate_half`."""
        c = self.llm.config
        theta, d = float(getattr(c, "rope_theta", None) or c.rope_parameters["rope_theta"]), keys.shape[-1]

        def cos_sin(positions):
            inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
            angles = torch.einsum("i,j->ij", positions.to(torch.float32), inv_freq)
            cos = torch.cat([torch.cos(angles)] * 2, dim=-1).to(dtype=keys.dtype)[None, None]
            sin = torch.cat([torch.sin(angles)] * 2, dim=-1).to(dtype=keys.dtype)[None, None]
            return cos, sin

        def rotate_half(x):
            return torch.cat((-x[..., d // 2 :], x[..., : d // 2]), dim=-1)

        cos_old, sin_old = cos_sin(old)
        base = cos_old * keys - sin_old * rotate_half(keys)
        cos_new, sin_new = cos_sin(new)
        return cos_new * base + sin_new * rotate_half(base)

    def delegated(self, tokens: list[int]) -> tuple[list[int], bool]:
        """Realtime-Venus's `_convert_results_to_tts_input`: which of a unit's tokens are spoken, and whether a
        task was in it."""
        if not (self.handing or DELEGATE in tokens):
            return list(range(len(tokens))), False
        kept = []
        for i, token in enumerate(tokens):
            if token == DELEGATE:
                self.handing = True
                continue
            if token == DELEGATE_END:
                self.handing = False
                continue
            if self.handing:
                continue
            kept.append(i)
        if TURN_EOS in tokens and self.handing:
            self.handing = False
        return kept, True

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
