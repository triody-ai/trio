"""A tiny random MiniMax-H3 as the real one is laid out, FastH3 beside it, and what its tests ask of both."""

import json

import numpy as np
import pytest
import torch

from trio_engine.engine import Engine
from trio_engine.models import h3
from trio_engine.pipeline import Pipeline
from trio_engine.recipe import START
from trio_engine.stepper import Binding, Manifest, Stepper

diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")
av = pytest.importorskip("av")
pytest.importorskip("diffusers.modular_pipelines.minimax_h3")


MB = 1 << 20


#: The real geometry (24 video and 32 audio latent channels, a 16x VAE, (1, 2, 2) patches) at toy widths.
TRANSFORMER = dict(
    num_attention_heads=4,
    attention_head_dim=16,
    hidden_size=24,
    num_layers=2,
    num_refiner_layers=1,
    ffn_dim=40,
    in_channels=24,
    audio_in_channels=32,
    text_dim=64,
    freq_dim=8,
    time_embed_hidden_dim=20,
    time_embed_dim=10,
    rope_freq_dim=2,
)


PROMPT = "a red fox runs through deep snow at dawn"  # 9 words: 497 rows, which 2 and 4 do not divide


LAYER = h3.ENCODER_LAYER  # of the text encoder's 51: the real cut


IMAGE = 120  # the tiny vocabulary's image token; then its video, vision start and vision end tokens


def checkpoint(tmp_path_factory):
    """A MiniMax-H3 checkpoint laid out as the real one: transformer, schedulers, both VAEs, text encoder, tokenizer."""
    from diffusers import (
        AutoencoderKLMiniMaxH3,
        AutoencoderKLMiniMaxH3Audio,
        MiniMaxH3Scheduler,
        MiniMaxH3Transformer3DModel,
    )
    from tokenizers import Tokenizer, models, pre_tokenizers

    root = tmp_path_factory.mktemp("h3")
    torch.manual_seed(0)
    MiniMaxH3Transformer3DModel(**TRANSFORMER).eval().save_pretrained(root / "transformer")
    MiniMaxH3Transformer3DModel(**TRANSFORMER).eval().save_pretrained(root / "transformer_ref")  # ref2va's own
    MiniMaxH3Scheduler(shift=12.0).save_pretrained(root / "scheduler")
    MiniMaxH3Scheduler(shift=3.0).save_pretrained(root / "audio_scheduler")
    AutoencoderKLMiniMaxH3(
        latent_channels=24,
        block_out_channels=(8,) * 6,
        layers_per_block=1,
        norm_num_groups=4,
        decoder_num_layers=1,
        decoder_num_attention_heads=2,
        decoder_attention_head_dim=16,
        decoder_num_register_tokens=1,
        decoder_ffn_mult=1,
        latents_mean=torch.randn(24).tolist(),
        latents_std=(torch.rand(24) + 0.5).tolist(),
    ).eval().save_pretrained(root / "vae")
    AutoencoderKLMiniMaxH3Audio(
        encoder_dim=4,
        latent_dim=64,
        latent_channels=32,
        decoder_dim=128,
        num_attention_heads=2,
        latents_mean=torch.randn(32).tolist(),
        latents_std=(torch.rand(32) + 0.5).tolist(),
    ).eval().save_pretrained(root / "audio_vae")
    text = transformers.Qwen3VLForConditionalGeneration(
        transformers.Qwen3VLConfig(
            text_config=dict(
                vocab_size=128,
                hidden_size=64,
                intermediate_size=96,
                num_hidden_layers=LAYER + 1,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                max_position_embeddings=256,
                rope_theta=5e6,
                rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3], "mrope_interleaved": True},
            ),
            vision_config=dict(
                depth=1,
                hidden_size=32,
                intermediate_size=64,
                num_heads=2,
                out_hidden_size=64,
                deepstack_visual_indexes=[0],
            ),
            image_token_id=IMAGE,
            video_token_id=IMAGE + 1,
            vision_start_token_id=IMAGE + 2,
            vision_end_token_id=IMAGE + 3,
            tie_word_embeddings=False,
        )
    ).eval()
    text.save_pretrained(root / "text_encoder")
    # The real processor's, but for its least picture: a test canvas is smaller than the real one's 256x256.
    transformers.Qwen2VLImageProcessor(
        patch_size=16,
        merge_size=2,
        temporal_patch_size=2,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
        size={"shortest_edge": 1024, "longest_edge": 1 << 24},
    ).save_pretrained(root / "processor")
    words = sorted(set(PROMPT.split()))
    tok = Tokenizer(models.WordLevel({w: i + 3 for i, w in enumerate(words)} | {"[UNK]": 1}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    (root / "tokenizer").mkdir()
    tok.save(str(root / "tokenizer" / "tokenizer.json"))
    return root, text


def canvas(root, frames=124, height=32, width=64) -> h3.Canvas:
    return h3.Canvas.load(root, frames, height, width)


def tokens(root) -> list[int]:
    from trio_engine.tokenizer import Tokenizer

    return Tokenizer(root / "tokenizer").encode(PROMPT)


def reference_hidden(text_model, ids) -> torch.Tensor:
    with torch.no_grad():
        return text_model.model(input_ids=torch.tensor([ids]), output_hidden_states=True).hidden_states[LAYER][0]


def fasth3(h3_checkpoint, tmp_path_factory):
    """A FastH3 bundle laid out as FastVideo's, for the tiny transformer: its manifest, and a dense variant with
    edits of every kind the real one makes (low-rank pairs on every block's attention, MLP and AdaLN projections,
    full-rank diffs on the patch, text, time and output projections and on norms, bias diffs).  With it, the
    fused weights by the format's rule, `W + B @ A + diff` in float32, written out here and not by trio."""
    from diffusers import MiniMaxH3Transformer3DModel
    from safetensors.torch import save_file

    root, _ = h3_checkpoint
    sd = MiniMaxH3Transformer3DModel.from_pretrained(root / "transformer").state_dict()
    g, edits, fused = torch.Generator().manual_seed(1), {}, {}
    for name, w in sd.items():
        module, param = name.rsplit(".", 1)
        new = w.float()
        if param == "weight" and module.endswith(
            ("to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2", "adaln_proj.linear")
        ):
            a = (torch.randn(3, w.shape[1], generator=g) * 0.1).bfloat16()
            b = (torch.randn(w.shape[0], 3, generator=g) * 0.1).bfloat16()
            edits[f"{module}.lora_A.weight"], edits[f"{module}.lora_B.weight"] = a, b
            new = new + b.float() @ a.float()
        elif param == "weight" and (
            module
            in (
                "proj_in",
                "context_embedder",
                "time_embedder.linear_1",
                "norm_out.linear",
                "audio_proj_out",
                "norm_out.norm",
            )
            or module.endswith("norm1")
        ):
            d = (torch.randn(w.shape, generator=g) * 0.02).bfloat16()
            edits[f"{module}.diff"] = d
            new = new + d.float()
        elif param == "bias" and module.endswith(("adaln_proj.linear", "proj_in", "proj_out")):
            d = (torch.randn(w.shape, generator=g) * 0.02).bfloat16()
            edits[f"{module}.diff_b"] = d
            new = new + d.float()
        fused[name] = new
    bundle = tmp_path_factory.mktemp("fasth3")
    for variant in ("dense-datafree", "vsa-datafree"):  # the VSA one sets no gates: it is the dense one's edits
        (bundle / variant).mkdir()
        save_file(
            edits,
            bundle / variant / "adapter_model.safetensors",
            metadata={"format": "fastvideo-lora-v2", "rank": "3", "base_model": "MiniMaxAI/MiniMax-H3"},
        )
    (bundle / "adapter_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "fasth3-lora-bundle-v1",
                "base_model": "MiniMaxAI/MiniMax-H3",
                "sampling": {
                    "transformer_forwards": 4,
                    "scheduler_points": 5,
                    "base_timesteps": [999, 749, 500, 250],
                    "guidance_scale": 1.0,
                },
                "variants": [
                    {
                        "slug": "dense-datafree",
                        "adapter_path": "dense-datafree/adapter_model.safetensors",
                        "attention": "dense",
                    },
                    {
                        "slug": "vsa-datafree",
                        "adapter_path": "vsa-datafree/adapter_model.safetensors",
                        "attention": "vsa-h3-90pct-tile64",
                        "requires_vsa": True,
                    },
                    {
                        "slug": "vsa-tile256",
                        "adapter_path": "vsa-datafree/adapter_model.safetensors",
                        "attention": "vsa-h3-90pct-tile256",
                        "requires_vsa": True,
                    },
                ],
            }
        )
    )
    return bundle, fused


class Latents(Stepper):
    """A latent page as bytes the client can read, from whichever process holds it."""

    manifest = Manifest(
        name="latents", stride=1 << 20, max_num_batched_tokens=1 << 20, max_batch_size=1
    )  # the latents, whole

    def __init__(self, floats: int):
        self.floats = floats

    def bind(self, b: Binding) -> None:
        self.arena = b.arena

    def step(self, steps):
        outs = []
        for r in steps:
            ((_, _, (_, cls, (page,))),) = r.elements
            view = self.arena.pages(cls, (self.floats,), torch.float32)
            outs.append([(("bytes", view[page // view.shape[1], page % view.shape[1]].cpu().numpy().tobytes()), 1)])
        return outs


class Raw:
    """A writer of raw frames, a clip at a time, and the sound after them."""

    def __init__(self, sound):
        self.sound = sound

    def frames(self, frames):
        return frames.tobytes()

    def close(self):
        return self.sound.cpu().numpy().tobytes()


class Frames(h3.Decoder):
    """The decoder writing its frames and its sound as it made them, not an mp4 of them.  What two runs are compared
    by: x264 does not write the same file of the same frames twice (its threads, on a machine that is busy), so
    a file says nothing of whether the frames were the same."""

    def open(self, cv, sound):
        return Raw(sound)


def denoised(root, devices: int, kind: str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """The latents three steps make, with the transformer on `devices` worker processes; on one, in this one."""
    c = canvas(root)
    names = ",".join(f"{kind}:{i}" if kind == "cuda" else kind for i in range(devices))
    with Engine(START, names, memory=256 * MB, processes=devices > 1) as engine:
        engine.add(h3.H3(str(root), c, steps=4, dtype=dtype), device=tuple(range(devices)))
        engine.add(h3.Encoder(str(root), dtype, tokens_per_page=4))
        engine.add(Latents(c.page_floats))
        p = Pipeline()
        _, hidden = p.add("encoder", outputs=("text", "hidden"))
        p.output(p.add("latents", p.add("h3", hidden, outputs=("latents",)), outputs=("bytes",)))
        events = []
        engine.open(
            p,
            {"encoder": ("tokens", tokens(root))},
            {"encoder": {"max_new": 0}},
            conds={"h3": ("tokens", [7])},
            on_event=events.append,
        )
        while engine.step():
            pass
    (out,) = [e for e in events if e[0] == "output"]
    return torch.frombuffer(bytearray(out[5][1]), dtype=torch.float32)


def keyframe_pair() -> list:
    """Two pictures neither of the canvas' size: the first is stretched onto it, the last cropped to cover it."""
    from PIL import Image

    g = np.random.default_rng(0)
    return [Image.fromarray(g.integers(0, 256, (h, w, 3), dtype=np.uint8)) for h, w in ((40, 70), (50, 90))]


def fl2va(root) -> h3.Request:
    first, last = keyframe_pair()
    return h3.Requests(root).make(PROMPT, 7, frames=124, size=(32, 64), image=first, last_image=last)


def denoised_each(
    root, default: h3.Canvas, conds: list[list[int]], largest: h3.Canvas | None = None, devices: int = 1
) -> list[torch.Tensor]:
    """The latents three steps make of each session, all in one engine: cond [seed] or [seed, frames, h, w]."""
    big = largest or default
    with Engine(START, ",".join(["cpu"] * devices), memory=256 * MB, processes=devices > 1) as engine:
        engine.add(
            h3.H3(str(root), default, steps=4, dtype=torch.float32, largest=largest), device=tuple(range(devices))
        )
        engine.add(h3.Encoder(str(root), torch.float32, tokens_per_page=4))
        engine.add(Latents(big.page_floats))
        p = Pipeline()
        _, hidden = p.add("encoder", outputs=("text", "hidden"))
        p.output(p.add("latents", p.add("h3", hidden, outputs=("latents",)), outputs=("bytes",)))
        events = {i: [] for i in range(len(conds))}
        for i, cond in enumerate(conds):
            engine.open(
                p,
                {"encoder": ("tokens", tokens(root))},
                {"encoder": {"max_new": 0}},
                conds={"h3": ("tokens", cond)},
                on_event=events[i].append,
            )
        while engine.step():
            pass
    out = []
    for i in range(len(conds)):
        failed = [e[2] for e in events[i] if e[0] == "failed"]
        if failed:
            raise RuntimeError(failed[0])
        out.append(
            torch.frombuffer(bytearray(next(e for e in events[i] if e[0] == "output")[5][1]), dtype=torch.float32)
        )
    return out
