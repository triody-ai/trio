"""MiniMax-H3 against diffusers and transformers, on tiny random models in float32.

Each layer against its own reference: the rotary positions against diffusers' packing, the sigma grids and
the Euler step against its scheduler, the transformer against its model, the encoder against Qwen3-VL, the
whole denoising loop against diffusers' modular blocks, the decoder against its decode blocks; then the
command line, prompt to mp4.
"""

import functools
import io
import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from cesium import pipeline
from cesium.engine import Engine
from cesium.models import h3
from cesium.pipeline import Pipeline
from cesium.stepper import Binding, Manifest, Stepper

diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")
av = pytest.importorskip("av")

from diffusers.modular_pipelines.minimax_h3 import modular_pipeline as mp  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.before_denoise import (  # noqa: E402
    MiniMaxH3PrepareLayoutStep,
    MiniMaxH3SetTimestepsStep,
)
from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import (  # noqa: E402
    MiniMaxH3CoreDenoiseStep,
    MiniMaxH3DecodeStep,
)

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


@pytest.fixture(scope="module")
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
    from cesium.tokenizer import Tokenizer

    return Tokenizer(root / "tokenizer").encode(PROMPT)


def reference_hidden(text_model, ids) -> torch.Tensor:
    with torch.no_grad():
        return text_model.model(input_ids=torch.tensor([ids]), output_hidden_states=True).hidden_states[LAYER][0]


# ----- the geometry and what is ported ---------------------------------------------------------------------------


@pytest.mark.parametrize("frames,height,width", [(124, 768, 1344), (124, 32, 64), (345, 1344, 768), (130, 512, 512)])
def test_canvas_and_positions_match_diffusers(checkpoint, frames, height, width):
    root, _ = checkpoint
    c = canvas(root, frames, height, width)
    aligned = mp.align_num_frames(frames, 17, 5)
    assert c.frames == aligned
    assert c.latent_frames == mp.video_latent_num_frames(aligned, 17, 5)
    assert c.audio_latents == mp.audio_latent_num_frames(aligned)
    for text in (1, 77):
        pos, tags, video, audio, words, _, _ = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
            torch.ones(text, dtype=torch.long),
            c.latent_frames,
            c.latent_height,
            c.latent_width,
            c.audio_latents,
            c.patch,
            h3.STEREO,
            h3.AUDIO,
            h3.VIDEO,
        )
        # The sequence is [text | audio | video], each a contiguous block.
        S = pos.shape[0]
        assert torch.equal(words, torch.arange(text))
        assert torch.equal(audio, torch.arange(text, text + c.audio_rows))
        assert torch.equal(video, torch.arange(text + c.audio_rows, S))
        assert S == text + c.audio_rows + c.video_rows
        assert torch.equal(h3.positions(text, c), pos)


@pytest.mark.parametrize("seconds,frames", [(5, 124), (10, 243), (12.5, 311), (15, 345)])
def test_seconds_are_the_frames_diffusers_aligns_to_and_fifteen_is_its_longest(checkpoint, seconds, frames):
    g = h3.Geometry.load(checkpoint[0])
    assert g.frames(seconds) == frames
    assert mp.align_num_frames(frames, 17, 5) == frames and frames / 24 <= 15
    with pytest.raises(ValueError, match="5 to 15 seconds"):
        g.canvas(360, 768, 1344)  # aligned to 362, 15.08 s: diffusers refuses it too
    with pytest.raises(ValueError, match="5 to 15 seconds"):
        g.frames(4)


@pytest.mark.parametrize("aspect", [(16, 9), (9, 16), (1, 1), (4, 3), (1, 4), (4, 1), (1920, 1080), (1000, 777)])
def test_a_canvas_is_resolved_from_an_aspect_as_diffusers_resolves_it(checkpoint, aspect):
    g = h3.Geometry.load(checkpoint[0])
    assert g.size(*aspect) == mp.resolve_canvas_size(*aspect, 32, 768, 768 * 1344)
    assert g.largest().page_floats >= g.canvas(345, *g.size(*aspect)).page_floats


def test_aspects_beyond_four_to_one_are_refused(checkpoint):
    with pytest.raises(ValueError, match="1:4 to 4:1"):
        h3.Geometry.load(checkpoint[0]).size(5, 1)


def test_patchify_is_diffusers_and_unpatchify_undoes_it(checkpoint):
    from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents

    c = canvas(checkpoint[0])
    latents = torch.randn(c.channels, c.latent_frames, c.latent_height, c.latent_width)
    rows = c.patchify(latents)
    assert torch.equal(rows, patchify_video_latents(latents[None], c.patch))
    assert torch.equal(c.unpatchify(rows), latents)


@pytest.mark.parametrize("shift", [12.0, 3.0])
@pytest.mark.parametrize("points", [50, 6])
def test_sigmas_and_euler_match_the_scheduler(shift, points):
    from diffusers import MiniMaxH3Scheduler

    s = MiniMaxH3Scheduler(shift=shift)
    s.set_timesteps(points)
    ours = h3.sigmas(points, shift)
    assert torch.equal(ours, s.sigmas)
    torch.manual_seed(0)
    x = torch.randn(7, 5)
    for i, t in enumerate(s.timesteps):
        v = torch.randn(7, 5)
        want = s.step(v, t, x).prev_sample
        x_next = h3.euler(x, v, 1 - ours[i], ours[i], ours[i + 1])
        assert torch.equal(x_next, want)
        x = want


# ----- the steppers against their models -------------------------------------------------------------------------


def test_the_transformer_matches_diffusers(checkpoint):
    from diffusers import MiniMaxH3Transformer3DModel

    root, _ = checkpoint
    c = canvas(root)
    engine = Engine("cpu", memory=64 * MB)
    model = h3.H3(str(root), c, steps=4, dtype=torch.float32)
    engine.add(model)
    reference = MiniMaxH3Transformer3DModel.from_pretrained(root / "transformer").eval()
    torch.manual_seed(1)
    T = 5
    text, video, audio = torch.randn(T, 64), torch.randn(c.video_rows, c.row_width), torch.randn(c.audio_rows, 32)
    tv, ta = torch.tensor(0.3), torch.tensor(0.6)
    pos, tags, vidx, aidx, widx, _, _ = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        torch.ones(T, dtype=torch.long),
        c.latent_frames,
        c.latent_height,
        c.latent_width,
        c.audio_latents,
        c.patch,
        h3.STEREO,
        h3.AUDIO,
        h3.VIDEO,
    )
    times, which = MiniMaxH3SetTimestepsStep.build_row_timesteps(vidx, aidx, 0, 0, T, float(tv), float(ta), 1.0, 1.0)
    with torch.no_grad():
        want = reference(
            hidden_states=video[None],
            audio_hidden_states=audio[None],
            encoder_hidden_states=text[None],
            timestep=times,
            timestep_indices=which,
            token_tags=tags,
            position_ids=pos,
            video_indices=vidx,
            audio_indices=aidx,
            text_indices=widx,
            return_dict=False,
        )
        got = model.forward(text, video, audio, torch.stack([tv, ta]), model.ready(h3.Layout.t2va(T, c)))
    torch.testing.assert_close(got[0], want[0][0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got[1], want[1][0], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("max_num_batched_tokens", [64, 3])
def test_the_encoder_gives_qwen3_vl_s_hidden_state_at_its_layer(checkpoint, max_num_batched_tokens):
    root, text_model = checkpoint
    engine = Engine("cpu", memory=64 * MB)
    encoder = h3.Encoder(
        str(root), torch.float32, layer=LAYER, tokens_per_page=4, max_num_batched_tokens=max_num_batched_tokens
    )
    engine.add(encoder)
    p = Pipeline()
    _, hidden = p.add("encoder", outputs=("text", "hidden"))
    p.output(hidden)
    ids = tokens(root)
    got = []

    def read(e):  # the pages go back once the client has them: read them now
        if e[0] == "output":
            _, cls, pages = e[5]
            got.append(
                encoder.hidden[
                    torch.tensor(pages) // encoder.hidden.shape[1], torch.tensor(pages) % encoder.hidden.shape[1]
                ].clone()
            )

    engine.open(p, {"encoder": ("tokens", ids)}, {"encoder": {"max_new": 0}}, on_event=read)
    while engine.step():
        pass
    assert len(engine) == 0
    torch.testing.assert_close(torch.cat(got), reference_hidden(text_model, ids))


def test_denoising_matches_diffusers_step_for_step(checkpoint):
    """The encoder and the transformer in one engine against diffusers' t2va blocks on the same hidden states, seed
    and steps: the noise, the layout, both sigma grids, every forward and the unpacking."""
    from diffusers import MiniMaxH3Scheduler, MiniMaxH3Transformer3DModel

    root, text_model = checkpoint
    c = canvas(root)
    engine = Engine("cpu", memory=64 * MB)
    encoder = h3.Encoder(str(root), torch.float32, layer=LAYER, tokens_per_page=4)
    transformer = h3.H3(str(root), c, steps=4, dtype=torch.float32)
    engine.add(encoder)
    engine.add(transformer)
    p = Pipeline()
    _, hidden = p.add("encoder", outputs=("text", "hidden"))
    p.output(p.add("h3", hidden, outputs=("latents",)))
    ids = tokens(root)
    got = []

    def read(e):
        if e[0] == "output":
            (page,) = e[5][2]
            got.append(
                transformer.latents[page // transformer.latents.shape[1], page % transformer.latents.shape[1]].clone()
            )

    engine.open(
        p, {"encoder": ("tokens", ids)}, {"encoder": {"max_new": 0}}, conds={"h3": ("tokens", [7])}, on_event=read
    )
    while engine.step():
        pass
    (page,) = got
    video, audio = c.split(page)

    pipe = MiniMaxH3CoreDenoiseStep().init_pipeline()
    pipe.update_components(
        transformer=MiniMaxH3Transformer3DModel.from_pretrained(root / "transformer").eval(),
        scheduler=MiniMaxH3Scheduler(shift=12.0),
        audio_scheduler=MiniMaxH3Scheduler(shift=3.0),
    )
    want = pipe(
        prompt_embeds=reference_hidden(text_model, ids)[None],
        text_token_tags=torch.ones(len(ids), dtype=torch.long),
        num_frames=c.frames,
        height=c.height,
        width=c.width,
        num_inference_steps=4,
        generator=torch.Generator().manual_seed(7),
        output=["latents", "audio_latents"],
    )
    torch.testing.assert_close(c.unpatchify(video), want["latents"][0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        audio.view(2, c.audio_latents, 32).transpose(1, 2), want["audio_latents"], rtol=1e-4, atol=1e-4
    )


# ----- FastH3 ------------------------------------------------------------------------------------------------------

#: FastH3's rungs, on the 1000-step training clock over 1000: the positions it was distilled to step between.
RUNGS = (0.999, 0.749, 0.5, 0.25, 0.0)


@pytest.fixture(scope="module")
def fasth3(checkpoint, tmp_path_factory):
    """A FastH3 bundle laid out as FastVideo's, for the tiny transformer: its manifest, and a dense variant with
    edits of every kind the real one makes (low-rank pairs on every block's attention, MLP and AdaLN projections,
    full-rank diffs on the patch, text, time and output projections and on norms, bias diffs).  With it, the
    fused weights by the format's rule, `W + B @ A + diff` in float32, written out here and not by cesium."""
    from diffusers import MiniMaxH3Transformer3DModel
    from safetensors.torch import save_file

    root, _ = checkpoint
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


def vsa_student(root, fused: dict, path: Path, gate: float = 0.1) -> Path:
    """A VSA student's whole checkpoint: the fused weights, and every block's compression gate (random, times
    `gate`), in a file of their own as a checkpoint may shard them."""
    from diffusers import MiniMaxH3Transformer3DModel
    from safetensors.torch import save_file

    model = MiniMaxH3Transformer3DModel.from_pretrained(root / "transformer")
    model.load_state_dict(fused)
    model.save_pretrained(path / "transformer")
    g, inner = torch.Generator().manual_seed(3), TRANSFORMER["num_attention_heads"] * TRANSFORMER["attention_head_dim"]
    save_file(
        {
            h3.H3.gate(i): torch.randn(inner, TRANSFORMER["hidden_size"], generator=g) * gate
            for i in range(TRANSFORMER["num_layers"])
        },
        path / "transformer" / "gates.safetensors",
    )
    return path


def test_fasth3_steps_between_its_rungs_each_modality_shifted():
    """The grids vLLM-Omni asserts (test_minimax_h3_fasth3.py): the rungs shifted by 12 for video, by 3 for audio."""
    torch.testing.assert_close(
        h3.sigmas(RUNGS, 12.0), torch.tensor([0.999917, 0.972833, 0.923077, 0.8, 0.0]), rtol=0, atol=1e-6
    )
    torch.testing.assert_close(
        h3.sigmas(RUNGS, 3.0), torch.tensor([0.999666, 0.899520, 0.75, 0.5, 0.0]), rtol=0, atol=1e-6
    )


def test_a_bundle_names_its_rungs_and_what_it_cannot_be_is_refused(checkpoint, fasth3):
    """The rungs come from the manifest, and how a variant attends: dense, or VSA with 90% of the video's tiles
    skipped.  VSA in tiles other than cesium's, a VSA adapter that sets no gates, a variant the bundle lacks, and a
    student put on ref2va's transformer are refused."""
    root, _ = checkpoint
    bundle, _ = fasth3
    a = h3.Student.load(bundle)
    assert a.positions == RUNGS and a.adapter == bundle / "dense-datafree" / "adapter_model.safetensors"
    assert a.sparsity is None and h3.Student.load(bundle, "vsa-datafree").sparsity == 0.9
    with pytest.raises(ValueError, match="64-row tiles"):
        h3.Student.load(bundle, "vsa-tile256")
    with pytest.raises(ValueError, match="compression gates"):
        Engine("cpu", memory=64 * MB).add(
            h3.H3(str(root), canvas(root), dtype=torch.float32, student=h3.Student.load(bundle, "vsa-datafree"))
        )
    with pytest.raises(ValueError, match="variants"):
        h3.Student.load(bundle, "dense")
    with pytest.raises(ValueError, match="t2va transformer"):
        h3.H3(str(root), canvas(root), weights=h3.REF2VA_WEIGHTS, student=a)


def test_the_adapter_is_fused_into_the_weights_as_its_format_says(checkpoint, fasth3):
    """Every weight after bind is the checkpoint's with its edits, by the format's rule, and the others as they were."""
    root, _ = checkpoint
    bundle, fused = fasth3
    t = h3.H3(str(root), canvas(root), dtype=torch.float32, student=h3.Student.load(bundle))
    Engine("cpu", memory=64 * MB).add(t)
    targets = t._targets()
    assert set(targets) == set(fused)
    for name, want in fused.items():
        torch.testing.assert_close(targets[name], want, rtol=0, atol=0, msg=name)


def test_the_students_own_weights_are_read_in_place_of_the_teachers(checkpoint, fasth3, tmp_path):
    """With `whole`, the student's transformer is read as it is, and the adapter not applied over it."""
    from diffusers import MiniMaxH3Transformer3DModel

    root, _ = checkpoint
    bundle, fused = fasth3
    model = MiniMaxH3Transformer3DModel.from_pretrained(root / "transformer")
    model.load_state_dict({k: v.round(decimals=2) for k, v in fused.items()})  # unlike the teacher plus the edits
    model.save_pretrained(tmp_path / "transformer")
    t = h3.H3(str(root), canvas(root), dtype=torch.float32, student=h3.Student.load(bundle, whole=tmp_path))
    Engine("cpu", memory=64 * MB).add(t)
    targets = t._targets()
    for name, want in model.state_dict().items():
        torch.testing.assert_close(targets[name], want, rtol=0, atol=0, msg=name)


def test_fasth3_denoising_matches_diffusers_step_for_step(checkpoint, fasth3):
    """FastH3 in one engine against diffusers' t2va blocks given the fused weights and the rungs for its schedulers:
    four forwards, the same noise, layout and Euler steps."""
    from diffusers import MiniMaxH3Scheduler, MiniMaxH3Transformer3DModel

    class Rungs(MiniMaxH3Scheduler):
        def set_timesteps(self, num_inference_steps=None, device=None, sigmas=None):
            u, shift = torch.tensor(RUNGS), self.config.shift
            super().set_timesteps(device=device, sigmas=shift * u / (1 + (shift - 1) * u))

    root, text_model = checkpoint
    bundle, fused = fasth3
    c = canvas(root)
    engine = Engine("cpu", memory=64 * MB)
    transformer = h3.H3(str(root), c, dtype=torch.float32, student=h3.Student.load(bundle))
    assert transformer.manifest.num_inference_steps == 4
    engine.add(h3.Encoder(str(root), torch.float32, layer=LAYER, tokens_per_page=4))
    engine.add(transformer)
    p = Pipeline()
    _, hidden = p.add("encoder", outputs=("text", "hidden"))
    p.output(p.add("h3", hidden, outputs=("latents",)))
    ids = tokens(root)
    got = []

    def read(e):
        if e[0] == "output":
            (page,) = e[5][2]
            got.append(
                transformer.latents[page // transformer.latents.shape[1], page % transformer.latents.shape[1]].clone()
            )

    engine.open(
        p, {"encoder": ("tokens", ids)}, {"encoder": {"max_new": 0}}, conds={"h3": ("tokens", [7])}, on_event=read
    )
    while engine.step():
        pass
    (page,) = got
    video, audio = c.split(page)

    model = MiniMaxH3Transformer3DModel.from_pretrained(root / "transformer").eval()
    model.load_state_dict(fused)
    pipe = MiniMaxH3CoreDenoiseStep().init_pipeline()
    pipe.update_components(transformer=model, scheduler=Rungs(shift=12.0), audio_scheduler=Rungs(shift=3.0))
    want = pipe(
        prompt_embeds=reference_hidden(text_model, ids)[None],
        text_token_tags=torch.ones(len(ids), dtype=torch.long),
        num_frames=c.frames,
        height=c.height,
        width=c.width,
        num_inference_steps=5,
        generator=torch.Generator().manual_seed(7),
        output=["latents", "audio_latents"],
    )
    torch.testing.assert_close(c.unpatchify(video), want["latents"][0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        audio.view(2, c.audio_latents, 32).transpose(1, 2), want["audio_latents"], rtol=1e-4, atol=1e-4
    )


def test_fp8_gemms_stay_near_their_weights_and_off_are_the_weights_themselves(checkpoint, fasth3):
    """`fp8`: the blocks' GEMMs in float8 a row scaled at a time, near the full-precision ones; with it off, the
    same model gives exactly what one bound without it does."""
    from cesium.group import Group
    from cesium.kernels.reference import fp8_linear, quantize_rows

    g = torch.Generator().manual_seed(0)
    x, w = torch.randn(37, 64, generator=g), torch.randn(48, 64, generator=g)
    q, scale = quantize_rows(w)
    assert q.dtype == torch.float8_e4m3fn and scale.shape == (48, 1)
    exact = x @ w.T
    assert ((fp8_linear(x, q, scale) - exact).norm() / exact.norm()).item() < 0.06
    from cesium.kernels.reference import mx_blocked, quantize_mx

    q, scale = quantize_mx(w)  # MX: a power of two a block of 32, as many of them blocked for cuBLAS
    assert scale.dtype == torch.float8_e8m0fnu and scale.shape == (48, 2) and mx_blocked(scale).numel() == 128 * 4
    assert ((fp8_linear(x, q, scale) - exact).norm() / exact.norm()).item() < 0.06

    root, _ = checkpoint
    bundle, _ = fasth3
    c = canvas(root)
    plain, eight = (
        h3.H3(str(root), c, dtype=torch.float32, student=h3.Student.load(bundle), fp8=f) for f in (False, True)
    )
    for t in (plain, eight):
        Engine("cpu", memory=64 * MB).add(t)
    layout = plain.ready(h3.Layout.t2va(9, c, Group()))
    args = (
        torch.randn(9, plain.cfg.text_dim, generator=g),
        torch.randn(c.video_rows, c.row_width, generator=g),
        torch.randn(c.audio_rows, c.audio_channels, generator=g),
        torch.tensor([0.3, 0.5]),
        layout,
    )
    with torch.inference_mode():
        want, got = plain.forward(*args), eight.forward(*args)
        for a, b in zip(got, want):
            assert ((a - b).norm() / b.norm()).item() < 0.1
        eight.fp8 = False
        for a, b in zip(eight.forward(*args), want):
            assert torch.equal(a, b)
        # MX, as on Blackwell: the passes before the GEMMs write MXFP8 themselves, and give what quantizing their
        # output would; with their weights' scales a block of 32 the GEMMs stay near full precision.
        eight.fp8 = True
        eight.w8 = {k: [quantize_mx(eight.w[k])] for k in eight.w8}
        eight.mx, unfused = False, eight.forward(*args)
        eight.mx = True
        for a, b, c in zip(eight.forward(*args), unfused, want):
            assert torch.equal(a, b) and ((a - c).norm() / c.norm()).item() < 0.1
    # NVFP4 for the MLP: its inputs written so, ff1's weight scale applied by the SwiGLU, ff2's by the residual add.
    four = h3.H3(str(root), canvas(root), dtype=torch.float32, student=h3.Student.load(bundle), fp8=True, fp4=True)
    Engine("cpu", memory=64 * MB).add(four)
    assert set(four.w4) == {f"{i}.{n}" for i in range(four.cfg.layers) for n in ("ff1", "ff2")}
    with torch.inference_mode():
        for a, b in zip(four.forward(*args), want):
            assert ((a - b).norm() / b.norm()).item() < 0.3


def vsa_args(t: h3.H3, c: h3.Canvas, text: int = 9) -> tuple:
    g = torch.Generator().manual_seed(4)
    return (
        torch.randn(text, t.cfg.text_dim, generator=g),
        torch.randn(c.video_rows, c.row_width, generator=g),
        torch.randn(c.audio_rows, c.audio_channels, generator=g),
        torch.tensor([0.3, 0.5]),
    )


def test_a_vsa_student_attends_as_fastvideo_s_backend(checkpoint, fasth3, tmp_path, monkeypatch):
    """A VSA student's forward, its rows in tiles from the embedding to the output heads, against the same weights
    on the rows as packed with every block's attention FastVideo's backend (`test_vsa.fastvideo_vsa`), gates and
    all: a 128x256 canvas, 37 x 4 x 8 patches, 20 video tiles of which a video query keeps 2."""
    from cesium.group import Group
    from cesium.kernels import reference
    from test_vsa import fastvideo_vsa

    root, _ = checkpoint
    bundle, fused = fasth3
    c = canvas(root, height=128, width=256)
    t = h3.H3(
        str(root),
        c,
        dtype=torch.float32,
        student=h3.Student.load(bundle, "vsa-datafree", whole=vsa_student(root, fused, tmp_path)),
    )
    Engine("cpu", memory=64 * MB).add(t)
    args = vsa_args(t, c)
    tiled = t.ready(h3.Layout.t2va(9, c, Group()))
    assert (tiled.tiled.n - tiled.tiled.prefix, tiled.tiled.keep) == (20, 2)
    t.sparsity = None  # the same model, its rows as packed
    packed = t.ready(h3.Layout.t2va(9, c, Group()))
    t.sparsity = 0.9
    with torch.inference_mode():
        got = t.forward(*args, tiled)

    heads, d = t.cfg.heads, t.cfg.head_dim
    grid = (c.latent_frames, c.latent_height // 2, c.latent_width // 2)
    dense = t.attention

    def backend(h, p, rope=None, group=Group(), sizes=None, tiles=None):
        if p.startswith("refiner"):
            return dense(h, p, rope, group, sizes)
        n, w = h.shape[0], t.w
        y = h @ w[f"{p}.qkv"].T
        q, k, v = (
            x[0]
            for x in reference.qkv_heads(
                y[:, : 3 * heads * d], w[f"{p}.q_norm"], w[f"{p}.k_norm"], t.cfg.qk_eps, rope, 1
            )
        )
        o = fastvideo_vsa(q, k, v, y[:, 3 * heads * d :].view(n, heads, d), (9, c.audio_rows, grid), 0.9)
        return o.reshape(n, -1) @ w[f"{p}.o"].T

    monkeypatch.setattr(t, "attention", backend)
    with torch.inference_mode():
        want = t.forward(*args, packed)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)


class NativeVSA:
    """The native kernel's contract in torch (`kernels.native`): q, k, v [1, heads, slots x 64, d], query tile i
    over the key tiles idx[i, :num[i]], a key tile's rows past its size not there."""

    @staticmethod
    def fwd(q, k, v, lse, idx, num, sizes, scale, need_lse):
        _, heads, rows, d = q.shape
        slots, n = idx.shape[2], idx.shape[3]
        allowed = torch.zeros((heads, slots, slots), dtype=torch.bool)
        for h in range(heads):
            for i in range(slots):
                allowed[h, i, idx[0, h, i, : num[0, h, i]].long()] = True
        tile = torch.arange(rows) // 64
        there = (torch.arange(rows) % 64) < sizes.long()[tile]
        mask = allowed[:, tile][:, :, tile] & there[None, None, :]
        mask[:, :, 0] |= ~mask.any(-1)  # a query tile with no keys (the pair's spare): anything, never read
        o = torch.nn.functional.scaled_dot_product_attention(
            q.float(), k.float(), v.float(), attn_mask=mask[None], scale=scale
        )
        return [o.to(q.dtype)]


def test_a_vsa_student_on_the_native_kernel_s_slots_is_the_same(checkpoint, fasth3, tmp_path, monkeypatch):
    """With the native fine pass (`kernels.native`, its kernel here its contract in torch), a VSA student's forward
    is the one on cesium's own: q, k and v into 64-row slots, the means from them, every query tile's key tiles a
    list, the output back where the rows are, gate and all."""
    from cesium.group import Group
    from cesium.kernels import native

    root, _ = checkpoint
    bundle, fused = fasth3
    c = canvas(root, height=128, width=256)
    student = h3.Student.load(bundle, "vsa-datafree", whole=vsa_student(root, fused, tmp_path))
    own = h3.H3(str(root), c, dtype=torch.float32, student=student)
    Engine("cpu", memory=64 * MB).add(own)
    monkeypatch.setattr(native, "available", lambda device: True)
    monkeypatch.setattr(native, "module", lambda: NativeVSA)
    slots = h3.H3(str(root), c, dtype=torch.float32, student=student)
    Engine("cpu", memory=64 * MB).add(slots)
    assert slots.native
    args = vsa_args(own, c)
    with torch.inference_mode():
        want = own.forward(*args, own.ready(h3.Layout.t2va(9, c, Group())))
        layout = slots.ready(h3.Layout.t2va(9, c, Group()))
        assert layout.tiled.padded.slots % 2 == 0
        got = slots.forward(*args, layout)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)


def test_a_vsa_student_keeping_every_tile_without_gates_is_the_dense_one(checkpoint, fasth3, tmp_path):
    """Sparsity 0 and zero gates: the rows in tiles and back, every tile kept, nothing compressed, is the dense
    student's forward."""
    from dataclasses import replace

    from cesium.group import Group

    root, _ = checkpoint
    bundle, fused = fasth3
    c = canvas(root, height=128, width=256)
    sparse = replace(
        h3.Student.load(bundle, "vsa-datafree", whole=vsa_student(root, fused, tmp_path, gate=0.0)), sparsity=0.0
    )
    dense, tiled = (h3.H3(str(root), c, dtype=torch.float32, student=s) for s in (h3.Student.load(bundle), sparse))
    for t in (dense, tiled):
        Engine("cpu", memory=64 * MB).add(t)
    args = vsa_args(dense, c)
    with torch.inference_mode():
        want = dense.forward(*args, dense.ready(h3.Layout.t2va(9, c, Group())))
        got = tiled.forward(*args, tiled.ready(h3.Layout.t2va(9, c, Group())))
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)


def test_the_decoder_matches_diffusers(checkpoint):
    root, _ = checkpoint
    c = canvas(root)
    engine = Engine("cpu", memory=64 * MB)
    decoder = h3.Decoder(str(root), c, torch.float32)
    engine.add(decoder)
    torch.manual_seed(2)
    page = torch.randn(c.page_floats)
    frames, sound = (x.numpy() for x in decoder.decode(page, c))
    video, audio = c.split(page)

    pipe = MiniMaxH3DecodeStep().init_pipeline()
    pipe.update_components(vae=decoder.vae, audio_vae=decoder.audio_vae)
    want = pipe(
        latents=c.unpatchify(video)[None],
        audio_latents=audio.view(2, c.audio_latents, 32).transpose(1, 2),
        output_type="np",
        output=["videos", "audio"],
    )
    assert frames.shape == (c.frames, c.height, c.width, 3)
    assert abs(frames.astype(int) - (want["videos"][0] * 255).round().astype(int)).max() <= 1
    torch.testing.assert_close(torch.from_numpy(sound), want["audio"][0])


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


def denoised(root, devices: int, kind: str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """The latents three steps make, with the transformer on `devices` worker processes; on one, in this one."""
    c = canvas(root)
    names = ",".join(f"{kind}:{i}" if kind == "cuda" else kind for i in range(devices))
    with Engine(names, memory=256 * MB, processes=devices > 1) as engine:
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


# ----- fl2va: keyframes ------------------------------------------------------------------------------------------


def keyframe_pair() -> list:
    """Two pictures neither of the canvas' size: the first is stretched onto it, the last cropped to cover it."""
    from PIL import Image

    g = np.random.default_rng(0)
    return [Image.fromarray(g.integers(0, 256, (h, w, 3), dtype=np.uint8)) for h, w in ((40, 70), (50, 90))]


def fl2va(root, **kw) -> h3.Request:
    first, last = keyframe_pair()
    return h3.Requests(root).make(PROMPT, 7, frames=124, size=(32, 64), image=first, last_image=last, **kw)


def qwen3_vl_hidden(root, text_model, request: h3.Request) -> tuple[torch.Tensor, list[int]]:
    """What transformers' Qwen3-VL makes of the request's prompt and pictures, and its text's tags as diffusers
    tags them: the vision blocks' rows video, the rest text."""
    ids = request.prompts["encoder"][1]
    processor = transformers.Qwen2VLImageProcessor.from_pretrained(root / "processor")
    vision = processor(images=h3.keyframes(keyframe_pair(), 32, 64), return_tensors="pt")
    with torch.no_grad():
        out = text_model.model(
            input_ids=torch.tensor([[IMAGE if t < 0 else t for t in ids]]),
            mm_token_type_ids=torch.tensor([[int(t < 0) for t in ids]]),
            pixel_values=vision["pixel_values"],
            image_grid_thw=vision["image_grid_thw"],
            output_hidden_states=True,
        )
    tags = [1] * len(ids)
    for start, n in h3.Conditions.parse(request.conds["h3"][1]).vision:
        tags[start : start + n] = [0] * n
    return out.hidden_states[LAYER][0], tags


def test_pictures_are_patched_as_qwen3_vl_s_processor_patches_them(checkpoint):
    root, _ = checkpoint
    engine = Engine("cpu", memory=64 * MB)
    vision = h3.Vision(str(root), torch.float32)
    engine.add(vision)
    processor = transformers.Qwen2VLImageProcessor.from_pretrained(root / "processor")
    for rgb in h3.keyframes(keyframe_pair(), 32, 64):
        want = processor(images=[rgb], return_tensors="pt")
        assert want["image_grid_thw"].tolist() == [[1, 2, 4]] and vision.grid(32, 64) == (1, 2)
        torch.testing.assert_close(vision.patches(torch.from_numpy(rgb)), want["pixel_values"], rtol=0, atol=1e-6)


def test_the_encoder_sees_pictures_as_qwen3_vl_does(checkpoint):
    """Keyframes through the vision tower into the prompt where it says -1, DeepStack after the first layer, and
    Qwen3-VL's positions: the hidden state at layer 50, against transformers' Qwen3VLModel on the same prompt."""
    root, text_model = checkpoint
    request = fl2va(root)
    engine = Engine("cpu", memory=64 * MB)
    engine.add(h3.Vision(str(root), torch.float32))
    encoder = h3.Encoder(str(root), torch.float32, tokens_per_page=4)
    engine.add(encoder)
    p = Pipeline()
    seen = p.add("vision", p.input("pictures"), outputs=("tokens",))
    _, hidden = p.add("encoder", seen, outputs=("text", "hidden"))
    p.output(hidden)
    rows = []

    def read(e):  # a page the client has read goes back: copy it now
        if e[0] == "output":
            ppc = encoder.hidden.shape[1]
            rows.extend(encoder.hidden[q // ppc, q % ppc].clone() for q in e[5][2])

    engine.open(
        p,
        request.prompts,
        request.sampling,
        conds={"encoder": request.conds["encoder"]},
        inputs={"pictures": request.inputs["pictures"]},
        on_event=read,
    )
    while engine.step():
        pass
    got = torch.stack(rows)
    want, _ = qwen3_vl_hidden(root, text_model, request)
    assert got.shape == want.shape
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def test_fl2va_denoising_matches_diffusers_step_for_step(checkpoint):
    """A first and a last keyframe, all the way through: the conditioner's latents, their rows in the sequence
    and their time, the noise drawn for them first, every forward; against diffusers' fl2va blocks."""
    from diffusers import AutoencoderKLMiniMaxH3, MiniMaxH3Scheduler, MiniMaxH3Transformer3DModel
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
    from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import MiniMaxH3FL2VACoreDenoiseStep

    root, text_model = checkpoint
    request = fl2va(root)
    c = request.canvas
    engine = Engine("cpu", memory=128 * MB)
    transformer = h3.H3(str(root), c, steps=4, dtype=torch.float32)
    engine.add(transformer)
    engine.add(h3.Vision(str(root), torch.float32))
    engine.add(h3.Encoder(str(root), torch.float32, tokens_per_page=4))
    engine.add(h3.Conditioner(str(root), c, torch.float32))
    p = Pipeline()
    seen = p.add("vision", p.input("pictures"), outputs=("tokens",))
    _, hidden = p.add("encoder", seen, outputs=("text", "hidden"))
    rows = p.add("conditioner", p.input("conditions"), outputs=("rows",))
    p.output(p.add("h3", hidden, rows, outputs=("latents",)))
    got = []

    def read(e):
        if e[0] == "output":
            (page,) = e[5][2]
            got.append(
                transformer.latents[page // transformer.latents.shape[1], page % transformer.latents.shape[1]].clone()
            )
        assert e[0] != "failed", e

    engine.open(
        p,
        request.prompts,
        request.sampling,
        conds={k: request.conds[k] for k in ("encoder", "h3")},
        inputs=request.inputs,
        on_event=read,
    )
    while engine.step():
        pass
    (page,) = got
    video, audio = c.split(page[: c.page_floats])

    vae = AutoencoderKLMiniMaxH3.from_pretrained(root / "vae").eval()
    conditions = [
        encode_vae_condition(vae, torch.from_numpy(k).permute(2, 0, 1)[None, :, None], h3.PIXEL_MEAN, h3.PIXEL_STD)
        for k in h3.keyframes(keyframe_pair(), 32, 64)
    ]
    embeds, tags = qwen3_vl_hidden(root, text_model, request)
    pipe = MiniMaxH3FL2VACoreDenoiseStep().init_pipeline()
    pipe.update_components(
        transformer=MiniMaxH3Transformer3DModel.from_pretrained(root / "transformer").eval(),
        scheduler=MiniMaxH3Scheduler(shift=12.0),
        audio_scheduler=MiniMaxH3Scheduler(shift=3.0),
    )
    want = pipe(
        prompt_embeds=embeds[None],
        text_token_tags=torch.tensor(tags),
        keyframe_anchors=("first", "last"),
        condition_latents=conditions,
        num_frames=c.frames,
        height=c.height,
        width=c.width,
        num_inference_steps=4,
        generator=torch.Generator().manual_seed(7),
        output=["latents", "audio_latents"],
    )
    torch.testing.assert_close(c.unpatchify(video), want["latents"][0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        audio.view(2, c.audio_latents, 32).transpose(1, 2), want["audio_latents"], rtol=1e-4, atol=1e-4
    )


def fl2va_latents(root, devices: int) -> torch.Tensor:
    """The latents three fl2va steps make, the transformer and the VAEs on `devices` CPU worker processes."""
    request = fl2va(root)
    c = request.canvas
    with Engine(",".join(["cpu"] * devices), memory=256 * MB, processes=devices > 1) as engine:
        everyone = tuple(range(devices))
        engine.add(h3.H3(str(root), c, steps=4, dtype=torch.float32), device=everyone)
        engine.add(h3.Vision(str(root), torch.float32))
        engine.add(h3.Encoder(str(root), torch.float32, tokens_per_page=4))
        engine.add(h3.Conditioner(str(root), c, torch.float32))
        engine.add(Latents(c.page_floats))
        p = Pipeline()
        seen = p.add("vision", p.input("pictures"), outputs=("tokens",))
        _, hidden = p.add("encoder", seen, outputs=("text", "hidden"))
        rows = p.add("conditioner", p.input("conditions"), outputs=("rows",))
        p.output(p.add("latents", p.add("h3", hidden, rows, outputs=("latents",)), outputs=("bytes",)))
        events = []
        engine.open(
            p,
            request.prompts,
            request.sampling,
            conds={k: request.conds[k] for k in ("encoder", "h3")},
            inputs=request.inputs,
            on_event=events.append,
        )
        while engine.step():
            pass
    (out,) = [e for e in events if e[0] == "output"]
    return torch.frombuffer(bytearray(out[5][1]), dtype=torch.float32)


def test_fl2va_split_over_two_devices_denoises_as_one_does(checkpoint):
    """The condition rows, which only the leader reads, broadcast to the group with the text every step."""
    root, _ = checkpoint
    torch.testing.assert_close(fl2va_latents(root, 2), fl2va_latents(root, 1), rtol=1e-5, atol=1e-5)


def test_cesium_generate_makes_a_video_between_two_keyframes(checkpoint, tmp_path, capsys):
    from cesium import cli

    root, _ = checkpoint
    first, last = keyframe_pair()
    first.save(tmp_path / "first.png")
    last.save(tmp_path / "last.png")
    out = tmp_path / "fl2va.mp4"
    cli.main(
        [
            "generate",
            str(root),
            "--pipeline",
            "h3",
            "--prompt",
            PROMPT,
            "--height",
            "32",
            "--width",
            "64",
            "--image",
            str(tmp_path / "first.png"),
            "--last-image",
            str(tmp_path / "last.png"),
            "--steps",
            "3",
            "--device",
            "cpu,cpu",
            "--memory",
            "1G",
            "--out",
            str(out),
        ]
    )
    with av.open(io.BytesIO(out.read_bytes())) as box:
        v = box.streams.video[0]
        assert (v.width, v.height) == (64, 32) and sum(1 for _ in box.decode(video=0)) == 124
    err = capsys.readouterr().err
    assert "conditioner" in err and "vision" in err and "h3 2 steps" in err, err


# ----- ref2va: references -----------------------------------------------------------------------------------------


def reference_trio() -> list:
    """An image, a video with its soundtrack, a sound: neither of the sizes nor the lengths the models take."""
    from diffusers.modular_pipelines.minimax_h3.references import (
        MiniMaxH3AudioReference,
        MiniMaxH3ImageReference,
        MiniMaxH3VideoReference,
    )
    from PIL import Image

    g = np.random.default_rng(1)
    noise = lambda *shape: torch.from_numpy(0.1 * g.standard_normal(shape).astype(np.float32))  # noqa: E731
    return [
        MiniMaxH3ImageReference(image=Image.fromarray(g.integers(0, 256, (40, 40, 3), dtype=np.uint8))),
        MiniMaxH3VideoReference(
            frames=g.integers(0, 256, (13, 24, 24, 3), dtype=np.uint8), fps=12, audio=noise(2, 16000), sample_rate=32000
        ),
        MiniMaxH3AudioReference(audio=noise(1, 24000), sample_rate=32000),
    ]


def diffusers_references(root, frames: int) -> list:
    from diffusers.modular_pipelines.minimax_h3.before_encoder import MiniMaxH3Ref2VASetupStep

    setup = MiniMaxH3Ref2VASetupStep().init_pipeline()
    setup.load_components()
    return setup(references=reference_trio(), num_frames=frames, height=32, width=64, output="normalized_references")


def test_references_are_normalized_as_diffusers_normalizes_them(checkpoint):
    root, _ = checkpoint
    ours = h3.references(reference_trio(), 124, h3.Geometry.load(root), 32000)
    theirs = diffusers_references(root, 124)
    assert [r.kind for r in ours] == [r.kind for r in theirs] == ["image", "video", "audio"]
    assert np.array_equal(ours[0].pixels, np.asarray(theirs[0].image)) and ours[0].pixels.shape == (2048, 2048, 3)
    assert np.array_equal(ours[1].pixels, theirs[1].frames) and ours[1].pixels.shape == (26, 768, 768, 3)
    for o, t in ((ours[1], theirs[1]), (ours[2], theirs[2])):
        assert np.array_equal(o.wave, t.audio.numpy()) and o.wave.shape[0] == 2


def test_the_ref2va_presentation_is_diffusers(checkpoint):
    """Labels numbered by modality, a soundtrack's before its video's; an image's block; a video's 2 fps pairs each
    after its time; the prompt: against MiniMaxH3Ref2VATextEncoderStep's own, on our tokenizer."""
    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep as Step

    from cesium.tokenizer import Tokenizer

    root, _ = checkpoint
    request = h3.Requests(root).make(PROMPT, 7, frames=124, size=(32, 64), references=reference_trio())
    theirs = diffusers_references(root, 124)
    picked, times = Step._sample_video_condition_frames(theirs[1].frames, 24.0, 2.0, 2)
    ours = h3.sampled(theirs[1].frames, 2)
    assert times == ours[1] and all(
        np.array_equal(a, b) for a, b in zip(picked + picked[-1:] * (len(picked) % 2), ours[0])
    )
    tok = Tokenizer(root / "tokenizer")
    special = {
        "<|vision_start|>": IMAGE + 2,
        "<|vision_end|>": IMAGE + 3,
        "<|image_pad|>": IMAGE,
        "<|video_pad|>": IMAGE + 1,
    }
    tokenizer = type(
        "T",
        (),
        {
            "__call__": lambda self, text, add_special_tokens: {"input_ids": tok.encode(text)},
            "convert_tokens_to_ids": lambda self, t: special[t],
        },
    )()
    ids, tags = Step._build_presentation(tokenizer, PROMPT, theirs, [64 * 64], [24 * 24], [times])
    got = request.prompts["encoder"][1]
    assert [t if t >= 0 else None for t in got] == [None if t in (IMAGE, IMAGE + 1) else t for t in ids]
    ours_tags = [1] * len(got)
    for start, n in h3.Conditions.parse(request.conds[h3.REF2VA][1]).vision:
        ours_tags[start : start + n] = [0] * n
    assert ours_tags == tags


def test_ref2va_denoising_matches_diffusers_step_for_step(checkpoint):
    """An image, a video with sound and a sound, all the way: their latents and rows, their positions on the clock
    the references move, the visual ones' noise drawn first, the audio clean, every forward; against diffusers'
    ref2va blocks on transformer_ref."""
    from diffusers import (
        AutoencoderKLMiniMaxH3,
        AutoencoderKLMiniMaxH3Audio,
        MiniMaxH3Scheduler,
        MiniMaxH3Transformer3DModel,
    )
    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VAReferenceEncoderStep
    from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import MiniMaxH3Ref2VACoreDenoiseStep

    pytest.importorskip("torchvision")  # transformers' video processor, the reference for the video's pairs
    root, text_model = checkpoint
    request = h3.Requests(root).make(PROMPT, 7, frames=124, size=(32, 64), references=reference_trio())
    c = request.canvas
    engine = Engine("cpu", memory=1024 * MB)
    transformer = h3.H3(str(root), c, steps=4, dtype=torch.float32, name=h3.REF2VA, weights=h3.REF2VA_WEIGHTS)
    engine.add(transformer)
    engine.add(h3.Vision(str(root), torch.float32))
    encoder = h3.Encoder(str(root), torch.float32, tokens_per_page=4)
    engine.add(encoder)
    engine.add(h3.Conditioner(str(root), c, torch.float32))
    p = Pipeline()
    seen = p.add("vision", p.input("pictures"), outputs=("tokens",))
    _, hidden = p.add("encoder", seen, outputs=("text", "hidden"))
    rows = p.add("conditioner", p.input("conditions"), outputs=("rows",))
    p.output(p.add(h3.REF2VA, hidden, rows, outputs=("latents",)))
    got = []

    def read(e):
        assert e[0] != "failed", e
        if e[0] == "output":
            (page,) = e[5][2]
            got.append(
                transformer.latents[page // transformer.latents.shape[1], page % transformer.latents.shape[1]].clone()
            )

    engine.open(
        p,
        request.prompts,
        request.sampling,
        conds={k: request.conds[k] for k in ("encoder", h3.REF2VA)},
        inputs=request.inputs,
        on_event=read,
    )
    while engine.step():
        pass
    (page,) = got
    video, audio = c.split(page[: c.page_floats])

    theirs = diffusers_references(root, 124)
    encode = MiniMaxH3Ref2VAReferenceEncoderStep().init_pipeline()
    encode.update_components(
        vae=AutoencoderKLMiniMaxH3.from_pretrained(root / "vae").eval(),
        audio_vae=AutoencoderKLMiniMaxH3Audio.from_pretrained(root / "audio_vae").eval(),
    )
    latents = encode(normalized_references=theirs, output=["condition_latents", "audio_condition_latents"])
    ids = request.prompts["encoder"][1]
    kinds = []  # which pad each vision run is: the image's first, then the video's pairs
    for start, n in h3.Conditions.parse(request.conds[h3.REF2VA][1]).vision:
        kinds += (
            [None] * (start - len(kinds))
            + [None]
            + [IMAGE if not kinds or IMAGE not in kinds else IMAGE + 1] * (n - 2)
            + [None]
        )
    ref_ids = [t if t >= 0 else kinds[i] for i, t in enumerate(ids)]
    images = transformers.Qwen2VLImageProcessor.from_pretrained(root / "processor")(
        images=[np.asarray(theirs[0].image)], return_tensors="pt"
    )
    picked, _ = h3.sampled(theirs[1].frames, 2)
    videos = transformers.Qwen3VLVideoProcessor(
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
        size={"shortest_edge": 1024, "longest_edge": 1 << 26},
    )(videos=[np.stack(picked)], do_sample_frames=False, return_tensors="pt")
    with torch.no_grad():
        embeds = text_model.model(
            input_ids=torch.tensor([ref_ids]),
            mm_token_type_ids=torch.tensor([[1 if t == IMAGE else 2 if t == IMAGE + 1 else 0 for t in ref_ids]]),
            pixel_values=images["pixel_values"],
            image_grid_thw=images["image_grid_thw"],
            pixel_values_videos=videos["pixel_values_videos"],
            video_grid_thw=videos["video_grid_thw"],
            output_hidden_states=True,
        ).hidden_states[LAYER]
    tags = [1] * len(ids)
    for start, n in h3.Conditions.parse(request.conds[h3.REF2VA][1]).vision:
        tags[start : start + n] = [0] * n
    pipe = MiniMaxH3Ref2VACoreDenoiseStep().init_pipeline()
    pipe.update_components(
        transformer_ref=MiniMaxH3Transformer3DModel.from_pretrained(root / "transformer_ref").eval(),
        scheduler=MiniMaxH3Scheduler(shift=12.0),
        audio_scheduler=MiniMaxH3Scheduler(shift=3.0),
    )
    want = pipe(
        prompt_embeds=embeds,
        text_token_tags=torch.tensor(tags),
        normalized_references=theirs,
        condition_latents=latents["condition_latents"],
        audio_condition_latents=latents["audio_condition_latents"],
        num_frames=c.frames,
        height=c.height,
        width=c.width,
        num_inference_steps=4,
        generator=torch.Generator().manual_seed(7),
        output=["latents", "audio_latents"],
    )
    torch.testing.assert_close(c.unpatchify(video), want["latents"][0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        audio.view(2, c.audio_latents, 32).transpose(1, 2), want["audio_latents"], rtol=1e-4, atol=1e-4
    )


def test_cesium_generate_makes_a_video_of_its_references(checkpoint, tmp_path, capsys):
    """An image, a video with sound and a sound, from files, ref2va's own transformer split over two devices."""
    from PIL import Image

    from cesium import cli
    from cesium import video as mp4

    root, _ = checkpoint
    g = np.random.default_rng(2)
    Image.fromarray(g.integers(0, 256, (40, 40, 3), dtype=np.uint8)).save(tmp_path / "picture.png")
    (tmp_path / "clip.mp4").write_bytes(
        mp4.encode(
            g.integers(0, 256, (13, 32, 32, 3), dtype=np.uint8),
            12,
            (0.1 * g.standard_normal((2, 16000))).astype(np.float32),
            32000,
        )
    )
    with av.open(str(tmp_path / "sound.wav"), "w") as box:
        a = box.add_stream("pcm_s16le", rate=32000, layout="mono")
        frame = av.AudioFrame.from_ndarray(
            (3000 * g.standard_normal((1, 24000))).astype(np.int16), format="s16", layout="mono"
        )
        frame.sample_rate = 32000
        box.mux(a.encode(frame))
        box.mux(a.encode())
    out = tmp_path / "ref2va.mp4"
    cli.main(
        [
            "generate",
            str(root),
            "--pipeline",
            "h3",
            "--prompt",
            PROMPT,
            "--height",
            "32",
            "--width",
            "64",
            "--ref",
            str(tmp_path / "picture.png"),
            "--ref",
            str(tmp_path / "clip.mp4"),
            "--ref",
            str(tmp_path / "sound.wav"),
            "--steps",
            "3",
            "--device",
            "cpu,cpu",
            "--memory",
            "1G",
            "--out",
            str(out),
        ]
    )
    with av.open(io.BytesIO(out.read_bytes())) as box:
        assert sum(1 for _ in box.decode(video=0)) == 124
    err = capsys.readouterr().err
    assert "h3_ref" in err and "conditioner" in err, err


# ----- /v1/videos ------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def service(checkpoint):
    """cesium serve --pipeline h3 on CPU, the tiny checkpoint, as a client sees it; videos up to 141 frames of 64x64."""
    import argparse

    from starlette.testclient import TestClient

    from cesium import cli, videos

    root, _ = checkpoint
    a = argparse.Namespace(model=str(root), device="cpu", memory="1G", steps=3)
    largest = canvas(root, 141, 64, 64)
    with cli.h3_engine(a, canvas(root), keyframes=True, largest=largest) as (engine, steppers):
        v = videos.Videos(engine, h3.Requests(str(root), largest), steppers[1].manifest.num_inference_steps)
        with TestClient(videos.app(v)) as client:
            yield client
        v.close()


def test_a_video_is_posted_followed_and_fetched(service):
    r = service.post("/v1/videos", json={"prompt": PROMPT, "seconds": 5, "size": "64x32", "seed": 3})
    assert r.status_code == 200, r.text
    video = r.json()
    assert video["object"] == "video" and video["status"] in ("queued", "in_progress", "completed")
    assert (video["size"], video["seconds"], video["task"]) == ("64x32", "5.167", "t2va")
    mp4 = service.get(f"/v1/videos/{video['id']}/content")
    assert mp4.status_code == 200 and mp4.headers["content-type"] == "video/mp4"
    with av.open(io.BytesIO(mp4.content)) as box:
        assert sum(1 for _ in box.decode(video=0)) == 124
    done = service.get(f"/v1/videos/{video['id']}").json()
    assert done["status"] == "completed" and done["progress"] == 100


def test_draws_are_posted_together_and_each_streams_its_own_mp4(service):
    """n: 3 draws of one prompt, a video each, of seeds 3, 4 and 5; each fetched streams its own mp4."""
    r = service.post("/v1/videos", json={"prompt": PROMPT, "seconds": 5, "size": "64x32", "seed": 3, "n": 3})
    assert r.status_code == 200, r.text
    made = r.json()
    assert made["object"] == "list" and len(made["data"]) == 3
    mp4s = []
    for video in made["data"]:
        got = service.get(f"/v1/videos/{video['id']}/content")
        assert got.status_code == 200
        mp4s.append(got.content)
        with av.open(io.BytesIO(got.content)) as box:
            assert sum(1 for _ in box.decode(video=0)) == 124
        done = service.get(f"/v1/videos/{video['id']}").json()
        assert done["status"] == "completed" and done["progress"] == 100
    assert len(set(mp4s)) == 3
    assert service.post("/v1/videos", json={"prompt": PROMPT, "n": 9}).status_code == 400


def test_a_video_between_keyframes_is_posted_as_a_form(service):
    files = {}
    for name, image in zip(("image", "last_image"), keyframe_pair()):
        buf = io.BytesIO()
        image.save(buf, "PNG")
        files[name] = (f"{name}.png", buf.getvalue(), "image/png")
    r = service.post("/v1/videos", data={"prompt": PROMPT, "size": "64x32"}, files=files)
    assert r.status_code == 200, r.text
    assert r.json()["task"] == "fl2va"
    mp4 = service.get(f"/v1/videos/{r.json()['id']}/content")
    with av.open(io.BytesIO(mp4.content)) as box:
        assert (box.streams.video[0].width, box.streams.video[0].height) == (64, 32)


@pytest.mark.parametrize(
    "body,why",
    [
        ({"prompt": PROMPT, "seconds": 20}, "5 to 15 seconds"),
        ({"prompt": PROMPT, "seconds": 4}, "5 to 15 seconds"),
        ({"prompt": PROMPT, "size": "64x48"}, "multiple of 32"),
        ({"prompt": PROMPT, "seconds": 6, "size": "128x64"}, "larger than"),
        ({"seconds": 5}, "needs a prompt"),
    ],
)
def test_what_cannot_be_made_is_refused_when_posted(service, body, why):
    r = service.post("/v1/videos", json=body)
    assert r.status_code == 400 and why in r.json()["error"]["message"], r.text


def test_a_cancelled_video_stops(service):
    first = service.post("/v1/videos", json={"prompt": PROMPT, "size": "64x32"}).json()
    second = service.post("/v1/videos", json={"prompt": PROMPT, "size": "64x32", "seed": 1}).json()
    gone = service.delete(f"/v1/videos/{second['id']}").json()
    assert gone["status"] == "cancelled"
    assert service.get(f"/v1/videos/{second['id']}/content").status_code == 409
    assert service.get(f"/v1/videos/{first['id']}/content").status_code == 200
    assert service.get("/v1/videos/nothing").status_code == 404


def test_the_conditioner_encodes_a_keyframe_as_diffusers_does(checkpoint):
    from diffusers import AutoencoderKLMiniMaxH3
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition

    root, _ = checkpoint
    engine = Engine("cpu", memory=64 * MB)
    vae = h3.Conditioner(str(root), canvas(root), torch.float32)
    engine.add(vae)
    reference = AutoencoderKLMiniMaxH3.from_pretrained(root / "vae").eval()
    for rgb in h3.keyframes(keyframe_pair(), 32, 64):
        want = encode_vae_condition(
            reference, torch.from_numpy(rgb).permute(2, 0, 1)[None, :, None], h3.PIXEL_MEAN, h3.PIXEL_STD
        )
        torch.testing.assert_close(vae.condition(torch.from_numpy(rgb)), want, rtol=1e-5, atol=1e-5)


def test_fl2va_positions_and_tags_are_diffusers_layout(checkpoint):
    root, _ = checkpoint
    request = fl2va(root)
    c, want_ = request.canvas, h3.Conditions.parse(request.conds["h3"][1])
    text = len(request.prompts["encoder"][1])
    layout = h3.Layout.fl2va(text, c, want_.keyframes, want_.vision)
    tags = torch.ones(text, dtype=torch.long)
    for start, n in want_.vision:
        tags[start : start + n] = 0
    pos, row_tags, *_ = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        tags,
        c.latent_frames,
        c.latent_height,
        c.latent_width,
        c.audio_latents,
        c.patch,
        h3.STEREO,
        h3.AUDIO,
        h3.VIDEO,
        keyframe_anchors=("first", "last"),
    )
    assert torch.equal(layout.positions, pos)
    assert [t for s in layout.segments for t in [s.tag] * s.rows] == row_tags.tolist()


def denoised_each(
    root, default: h3.Canvas, conds: list[list[int]], largest: h3.Canvas | None = None, devices: int = 1
) -> list[torch.Tensor]:
    """The latents three steps make of each session, all in one engine: cond [seed] or [seed, frames, h, w]."""
    big = largest or default
    with Engine(",".join(["cpu"] * devices), memory=256 * MB, processes=devices > 1) as engine:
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


def test_each_request_brings_its_canvas(checkpoint):
    """Two videos of different lengths and shapes in one engine, interleaved a step at a time: each the latents a
    stepper made for its canvas alone makes."""
    root, _ = checkpoint
    small, tall = canvas(root), canvas(root, 141, 64, 32)
    largest = canvas(root, 141, 64, 64)
    both = denoised_each(root, small, [[7], [7, *tall.tokens]], largest=largest)
    (alone,) = denoised_each(root, tall, [[7]])
    torch.testing.assert_close(both[1][: tall.page_floats], alone, rtol=0, atol=0)
    (first,) = denoised_each(root, small, [[7]])
    torch.testing.assert_close(both[0][: small.page_floats], first, rtol=0, atol=0)
    # Split over two devices, the same.
    two = denoised_each(root, small, [[7, *tall.tokens]], largest=largest, devices=2)
    torch.testing.assert_close(two[0][: tall.page_floats], alone, rtol=1e-5, atol=1e-5)


def test_a_canvas_larger_than_the_pages_is_refused(checkpoint):
    root, _ = checkpoint
    with pytest.raises(RuntimeError, match="larger than the 124-frame 64x32 this serves"):
        denoised_each(root, canvas(root), [[7, 141, 64, 64]])


@pytest.mark.parametrize("devices", [2, 4])
def test_the_sequence_split_over_devices_denoises_as_one_does(checkpoint, devices):
    """Ulysses on CPU worker processes: each a run of rows that do not divide evenly, heads traded around
    attention, the leader gathering the steps back; against the transformer on one device."""
    root, _ = checkpoint
    rows = len(tokens(root)) + canvas(root).audio_rows + canvas(root).video_rows
    assert rows % devices, "the runs should not divide evenly"
    torch.testing.assert_close(denoised(root, devices), denoised(root, 1), rtol=1e-5, atol=1e-5)


class Raw:
    """A writer of raw frames, a clip at a time, and the sound after them."""

    def __init__(self, sound):
        self.sound = sound

    def frames(self, frames):
        return frames.tobytes()

    def close(self):
        return self.sound.cpu().numpy().tobytes()


class Frames(h3.Decoder):
    """The decoder with tiles small enough that a test canvas has several (three of 32 pixels over 64), writing
    its raw frames and sound rather than an mp4."""

    def bind(self, b: Binding) -> None:
        super().bind(b)
        self.vae.enable_tiling(
            tile_sample_min_height=32,
            tile_sample_min_width=32,
            tile_sample_min_overlap_height=16,
            tile_sample_min_overlap_width=16,
        )

    def open(self, cv, sound):
        return Raw(sound)


@functools.cache
def decoded(root, devices: int) -> bytes:
    """What the decoder makes of three steps' latents, split over `devices` CPU worker processes; on one, in this
    one.  The transformer is on the first device either way, so the latents are the same.  A portrait canvas, so
    that a clip is three rows of tiles."""
    c = canvas(root, height=64, width=32)
    with Engine(",".join(["cpu"] * devices), memory=256 * MB, processes=devices > 1) as engine:
        engine.add(h3.H3(str(root), c, steps=4, dtype=torch.float32))
        engine.add(h3.Encoder(str(root), torch.float32, tokens_per_page=4))
        engine.add(Frames(str(root), c, torch.float32), device=tuple(range(devices)))
        events = []
        engine.open(
            pipeline.h3(),
            {"encoder": ("tokens", tokens(root))},
            {"encoder": {"max_new": 0}},
            conds={"h3": ("tokens", [7])},
            on_event=events.append,
        )
        while engine.step():
            pass
    return b"".join(e[5][1] for e in events if e[0] == "output")  # a clip's frames at a time, the sound last


def test_the_mp4_comes_a_clip_at_a_time(checkpoint):
    """The latents are a position a clip; the decoder decodes one a step and hands on the mp4's bytes it completed:
    as many chunks as clips, the file their concatenation, and its first chunks already play."""
    root, _ = checkpoint
    c = canvas(root)
    engine = Engine("cpu", memory=256 * MB)
    engine.add(h3.H3(str(root), c, steps=3, dtype=torch.float32))
    engine.add(h3.Encoder(str(root), torch.float32, tokens_per_page=4))
    engine.add(h3.Decoder(str(root), c, torch.float32))
    chunks = []
    engine.open(
        pipeline.h3(),
        {"encoder": ("tokens", tokens(root))},
        {"encoder": {"max_new": 0}},
        conds={"h3": ("tokens", [7])},
        on_event=lambda e: e[0] == "output" and chunks.append(e[5][1]),
    )
    while engine.step():
        pass
    assert c.clips > 2 and len(chunks) == c.clips
    with av.open(io.BytesIO(b"".join(chunks))) as box:
        assert sum(1 for _ in box.decode(video=0)) == c.frames
    with av.open(io.BytesIO(b"".join(chunks[:3]))) as box:
        assert 0 < sum(1 for _ in box.decode(video=0)) < c.frames


def test_draws_read_the_prompt_once_and_each_is_the_video_of_its_seed(checkpoint, fasth3):
    """Three draws of one prompt in one session, on FastH3: the encoder runs once for them all, and draw i is, byte
    for byte, the mp4 of a session of its own with seed + i."""

    root, _ = checkpoint
    bundle, _ = fasth3
    c = canvas(root)
    engine = Engine("cpu", memory=256 * MB)
    engine.add(h3.H3(str(root), c, dtype=torch.float32, student=h3.Student.load(bundle)))
    engine.add(h3.Encoder(str(root), torch.float32, tokens_per_page=4))
    engine.add(h3.Decoder(str(root), c, torch.float32))
    requests = h3.Requests(root)
    batches = []
    engine.on_batch.append(lambda stepper, sessions, seconds: batches.append(stepper))

    def run(request) -> dict[str, bytes]:
        out = {}
        request.open(engine, on_event=lambda e: e[0] == "output" and out.setdefault(e[2], []).append(e[5][1]))
        while engine.step():
            pass
        return {name: b"".join(chunks) for name, chunks in out.items()}

    draws = run(requests.make(PROMPT, 5, frames=c.frames, size=(c.height, c.width), draws=3))
    assert batches.count("encoder") == 1 and batches.count("h3") == 3 * 4
    alone = [
        run(requests.make(PROMPT, 5 + i, frames=c.frames, size=(c.height, c.width)))["decoder.av"] for i in range(3)
    ]
    assert sorted(draws) == ["decoder.0.av", "decoder.1.av", "decoder.2.av"]
    assert [draws[f"decoder.{i}.av"] for i in range(3)] == alone and len(set(alone)) == 3


def test_the_vae_s_blocks_on_cesium_s_kernels_are_diffusers(checkpoint):
    """The decoder's blocks on cesium's kernels (`FusedAttention`: one projection, the norms and rotation in one
    pass; the block's norms, SwiGLU and residual updates fused): the clip diffusers' own blocks make."""
    from diffusers import AutoencoderKLMiniMaxH3

    root, _ = checkpoint
    vae = AutoencoderKLMiniMaxH3.from_pretrained(root / "vae").eval()
    z = torch.randn(1, 24, vae.tokens_chunk_size + vae.token_overlap, 2, 4, generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        want = vae._decode_clip(z)
        h3.fuse(vae, torch.device("cpu"))
        got = vae._decode_clip(z)
    assert isinstance(vae.decoder.transformer_blocks[0].attn.processor, h3.FusedAttention)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_a_clip_decoded_a_row_of_tiles_at_a_time_is_diffusers_tile_by_tile(checkpoint):
    """Three rows of three tiles, each row one batch: the frames diffusers' loop makes a tile at a time."""
    from diffusers import AutoencoderKLMiniMaxH3

    from cesium.group import Group

    root, _ = checkpoint
    vae = AutoencoderKLMiniMaxH3.from_pretrained(root / "vae").eval()
    vae.enable_tiling(
        tile_sample_min_height=32,
        tile_sample_min_width=32,
        tile_sample_min_overlap_height=16,
        tile_sample_min_overlap_width=16,
    )
    z = torch.randn(1, 24, vae.tokens_chunk_size + vae.token_overlap, 4, 4, generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        want = vae._decode_clip(z)
        h3.tiled(vae, Group())
        got = vae._decode_clip(z)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("draws", [2, 3])
def test_draws_side_by_side_a_device_each_are_the_draws_one_device_makes(checkpoint, fasth3, draws):
    """Split by rows over two CPU worker processes, the transformer and the decoder take a draw a device (three:
    two on one): every draw's mp4 is, byte for byte, the one a single device makes."""
    root, _ = checkpoint
    bundle, _ = fasth3
    c = canvas(root)
    request = h3.Requests(root).make(PROMPT, 5, frames=c.frames, size=(c.height, c.width), draws=draws)

    from collections import Counter

    batches = Counter()

    def run(devices: int) -> dict[str, bytes]:
        split = "rows" if devices > 1 else "sequence"
        out = {}
        batches.clear()
        with Engine(",".join(["cpu"] * devices), memory=256 * MB, processes=devices > 1) as engine:
            engine.on_batch.append(lambda stepper, sessions, seconds: batches.update([stepper]))
            every = tuple(range(devices))
            engine.add(h3.H3(str(root), c, dtype=torch.float32, student=h3.Student.load(bundle), split=split), every)
            engine.add(h3.Encoder(str(root), torch.float32, tokens_per_page=4))
            engine.add(h3.Decoder(str(root), c, torch.float32, split="rows" if devices > 1 else "tiles"), every)
            request.open(engine, on_event=lambda e: e[0] == "output" and out.setdefault(e[2], []).append(e[5][1]))
            while engine.step():
                pass
        return {name: b"".join(chunks) for name, chunks in out.items()}

    apart = run(2)
    # Every step of every draw in one batch, and every draw's clip i in another: the devices side by side.
    assert batches["h3"] == 4 and batches["decoder"] == c.clips
    together = run(1)
    assert sorted(apart) == [f"decoder.{i}.av" for i in range(draws)] and apart == together


@pytest.mark.parametrize("devices", [2, 3])
def test_the_decoder_split_over_devices_decodes_as_one_does(checkpoint, devices):
    """Three rows of tiles a clip over two devices (two and one) and over three: the same bytes as one device."""
    root, _ = checkpoint
    assert decoded(root, devices) == decoded(root, 1)


def test_heads_that_do_not_divide_over_the_devices_are_refused(checkpoint):
    with Engine("cpu,cpu,cpu", memory=64 * MB, processes=True) as engine:
        with pytest.raises(RuntimeError, match="4 heads do not split over 3 devices"):
            engine.add(h3.H3(str(checkpoint[0]), canvas(checkpoint[0]), steps=4, dtype=torch.float32), device=(0, 1, 2))


# ----- end to end ------------------------------------------------------------------------------------------------


def test_cesium_generate_writes_a_video_with_sound(checkpoint, tmp_path, capsys):
    from cesium import cli

    root, _ = checkpoint
    out = tmp_path / "h3.mp4"
    cli.main(
        [
            "generate",
            str(root),
            "--pipeline",
            "h3",
            "--prompt",
            PROMPT,
            "--frames",
            "124",
            "--height",
            "32",
            "--width",
            "64",
            "--steps",
            "3",
            "--device",
            "cpu",
            "--memory",
            "1G",
            "--out",
            str(out),
        ]
    )
    with av.open(io.BytesIO(out.read_bytes())) as box:
        v, a = box.streams.video[0], box.streams.audio[0]
        assert (v.width, v.height, v.average_rate) == (64, 32, 24)
        assert (a.rate, a.channels) == (32000, 2)
        assert sum(1 for _ in box.decode(video=0)) == 124
    err = capsys.readouterr().err
    assert "h3 2 steps" in err and "decoder" in err, err


def close(got: torch.Tensor, want: torch.Tensor) -> float:
    """The error of `got` relative to `want`, over the whole tensor."""
    return ((got.float().cpu() - want.float()).norm() / want.float().norm()).item()


def test_cesium_generate_draws_fasth3_videos(checkpoint, fasth3, tmp_path, capsys):
    """`--fasth3 --draws 2`: two videos of the prompt from four forwards each, an mp4 apiece."""
    from cesium import cli

    root, _ = checkpoint
    bundle, _ = fasth3
    out = tmp_path / "draft.mp4"
    cli.main(
        [
            "generate",
            str(root),
            "--pipeline",
            "h3",
            "--prompt",
            PROMPT,
            "--frames",
            "124",
            "--height",
            "32",
            "--width",
            "64",
            "--device",
            "cpu",
            "--memory",
            "1G",
            "--fasth3",
            str(bundle),
            "--draws",
            "2",
            "--out",
            str(out),
        ]
    )
    said = capsys.readouterr().err
    assert "h3 8 steps" in said and "draft-0.mp4" in said and "draft-1.mp4" in said
    for i in range(2):
        with av.open(str(tmp_path / f"draft-{i}.mp4")) as box:
            assert sum(1 for _ in box.decode(video=0)) == 124
    assert (tmp_path / "draft-0.mp4").read_bytes() != (tmp_path / "draft-1.mp4").read_bytes()


def test_cesium_generate_splits_the_transformer_over_two_devices(checkpoint, tmp_path, capsys):
    from cesium import cli

    root, _ = checkpoint
    out = tmp_path / "h3.mp4"
    cli.main(
        [
            "generate",
            str(root),
            "--pipeline",
            "h3",
            "--prompt",
            PROMPT,
            "--frames",
            "124",
            "--height",
            "32",
            "--width",
            "64",
            "--steps",
            "3",
            "--device",
            "cpu,cpu",
            "--memory",
            "1G",
            "--out",
            str(out),
        ]
    )
    with av.open(io.BytesIO(out.read_bytes())) as box:
        assert sum(1 for _ in box.decode(video=0)) == 124
    err = capsys.readouterr().err
    assert re.search(r"h3 +steps 2, sequence over cpu,cpu", err) and "h3 2 steps" in err, err


def test_an_urgent_video_overtakes_a_long_one(checkpoint, tmp_path):
    """bench/h3/urgent.py on two CPU workers: the urgent video, in as the long one starts, is out first."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("urgent", Path(__file__).parent.parent / "bench/h3/urgent.py")
    urgent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(urgent)
    root, _ = checkpoint
    urgent.main(
        [
            str(root),
            "--prompt",
            PROMPT,
            "--frames",
            "124",
            "--height",
            "32",
            "--width",
            "64",
            "--steps",
            "6",
            "--device",
            "cpu,cpu",
            "--memory",
            "1G",
            "--after",
            "0",
            "--within",
            "60",
            "--out",
            str(tmp_path),
            "--json",
            str(tmp_path / "urgent.json"),
        ]
    )
    r = json.loads((tmp_path / "urgent.json").read_text())
    assert r["urgent"]["out"] < r["long"]["out"], r
    assert r["stages"]["h3 steps"] == 5 and {p.name for p in tmp_path.glob("*.mp4")} == {
        "alone.mp4",
        "long.mp4",
        "urgent.mp4",
    }
    # The long video's steps wait while the urgent one's run: none of its after the urgent one's first, until its last.
    steps = [sessions[0] for _, name, sessions, _ in r["timeline"] if name == "h3"]
    first = steps.index(r["urgent"]["session"])
    last = len(steps) - 1 - steps[::-1].index(r["urgent"]["session"])
    assert set(steps[first : last + 1]) == {r["urgent"]["session"]}, steps


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_on_cuda_in_bfloat16_the_encoder_and_transformer_stay_close(checkpoint):
    """The CUDA paths (Triton kernels, paged attention, fused SDPA) in bfloat16, against the float32 references."""
    from diffusers import MiniMaxH3Transformer3DModel

    root, text_model = checkpoint
    c = canvas(root)
    engine = Engine("cuda", memory=256 * MB)
    encoder = h3.Encoder(str(root), torch.bfloat16, tokens_per_page=4)
    model = h3.H3(str(root), c, steps=4, dtype=torch.bfloat16)
    engine.add(encoder)
    engine.add(model)
    p = Pipeline()
    _, hidden = p.add("encoder", outputs=("text", "hidden"))
    p.output(hidden)
    ids, got = tokens(root), []

    def read(e):
        if e[0] == "output":
            pages = torch.tensor(e[5][2], device=encoder.hidden.device)
            got.append(encoder.hidden[pages // encoder.hidden.shape[1], pages % encoder.hidden.shape[1]].clone())

    engine.open(p, {"encoder": ("tokens", ids)}, {"encoder": {"max_new": 0}}, on_event=read)
    while engine.step():
        pass
    assert close(torch.cat(got), reference_hidden(text_model, ids)) < 0.05

    reference = MiniMaxH3Transformer3DModel.from_pretrained(root / "transformer").eval()
    torch.manual_seed(1)
    T = 5
    text, video, audio = torch.randn(T, 64), torch.randn(c.video_rows, c.row_width), torch.randn(c.audio_rows, 32)
    pos, tags, vidx, aidx, widx, _, _ = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        torch.ones(T, dtype=torch.long),
        c.latent_frames,
        c.latent_height,
        c.latent_width,
        c.audio_latents,
        c.patch,
        h3.STEREO,
        h3.AUDIO,
        h3.VIDEO,
    )
    times, which = MiniMaxH3SetTimestepsStep.build_row_timesteps(vidx, aidx, 0, 0, T, 0.3, 0.6, 1.0, 1.0)
    with torch.no_grad():
        want = reference(
            hidden_states=video[None],
            audio_hidden_states=audio[None],
            encoder_hidden_states=text[None],
            timestep=times,
            timestep_indices=which,
            token_tags=tags,
            position_ids=pos,
            video_indices=vidx,
            audio_indices=aidx,
            text_indices=widx,
            return_dict=False,
        )
        cuda = lambda x: x.cuda()  # noqa: E731
        ours = model.forward(
            *map(cuda, (text, video, audio, torch.tensor([0.3, 0.6]))), model.ready(h3.Layout.t2va(T, c))
        )
    assert close(ours[0], want[0][0]) < 0.05 and close(ours[1], want[1][0]) < 0.05


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cesium_generate_on_cuda(checkpoint, tmp_path, capsys):
    from cesium import cli

    root, _ = checkpoint
    out = tmp_path / "h3.mp4"
    cli.main(
        [
            "generate",
            str(root),
            "--pipeline",
            "h3",
            "--prompt",
            PROMPT,
            "--frames",
            "124",
            "--height",
            "32",
            "--width",
            "64",
            "--steps",
            "3",
            "--device",
            "cuda",
            "--memory",
            "2G",
            "--out",
            str(out),
        ]
    )
    with av.open(io.BytesIO(out.read_bytes())) as box:
        assert sum(1 for _ in box.decode(video=0)) == 124
    assert "h3 2 steps" in capsys.readouterr().err


def test_short_videos_with_deadlines_go_ahead_of_a_long_one(checkpoint, tmp_path):
    """bench/h3/mixed.py on two CPU workers: a 10 s video, then two of 5 s.  One at a time, the short ones wait out
    the long one; with deadlines, theirs come first, and the long one's is met too."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("mixed", Path(__file__).parent.parent / "bench/h3/mixed.py")
    mixed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mixed)
    root, _ = checkpoint
    mixed.main(
        [
            str(root),
            "--prompt",
            PROMPT,
            "--height",
            "32",
            "--width",
            "64",
            "--steps",
            "6",
            "--device",
            "cpu,cpu",
            "--memory",
            "1G",
            "--every",
            "0.01",
            "--within",
            "60",
            "--out",
            str(tmp_path),
            "--json",
            str(tmp_path / "mixed.json"),
        ]
    )
    r = json.loads((tmp_path / "mixed.json").read_text())
    fifo, edf = r["one at a time"], r["deadlines"]
    assert edf["short_waited"] < fifo["short_waited"] and edf["short_latency"] < fifo["short_latency"]
    assert edf["on_time"] == 3 and all(len(v["clips"]) == 7 for k, v in edf["videos"].items() if k != "long")
    # One at a time, the long video is out before either short one; with deadlines, after both.
    assert fifo["videos"]["long"]["out"] < min(fifo["videos"][s]["out"] for s in ("short1", "short2"))
    assert edf["videos"]["long"]["out"] > max(edf["videos"][s]["out"] for s in ("short1", "short2"))
    assert {v["seconds"] for v in edf["videos"].values()} == {10.125, 5.167}


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
@pytest.mark.parametrize("task", ["fl2va", "ref2va"])
def test_keyframes_and_references_on_two_gpus(checkpoint, tmp_path, task):
    """The CUDA paths of what conditions a video: the vision tower and the VAEs' encoders in bfloat16, the
    condition rows broadcast over NCCL, ref2va's clean audio with them."""
    from PIL import Image

    from cesium import cli

    root, _ = checkpoint
    g = np.random.default_rng(3)
    for name in ("a", "b"):
        Image.fromarray(g.integers(0, 256, (40, 70, 3), dtype=np.uint8)).save(tmp_path / f"{name}.png")
    media = (
        ["--image", str(tmp_path / "a.png"), "--last-image", str(tmp_path / "b.png")]
        if task == "fl2va"
        else ["--ref", str(tmp_path / "a.png")]
    )
    out = tmp_path / f"{task}.mp4"
    cli.main(
        [
            "generate",
            str(root),
            "--pipeline",
            "h3",
            "--prompt",
            PROMPT,
            "--height",
            "32",
            "--width",
            "64",
            *media,
            "--steps",
            "3",
            "--device",
            "cuda:0,cuda:1",
            "--memory",
            "2G",
            "--out",
            str(out),
        ]
    )
    with av.open(io.BytesIO(out.read_bytes())) as box:
        assert sum(1 for _ in box.decode(video=0)) == 124


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_on_two_gpus_the_split_transformer_stays_close(checkpoint, tmp_path, capsys):
    """NCCL, bfloat16 and the CUDA kernels under the split, against one CPU device in float32; then the whole
    command line on two GPUs."""
    from cesium import cli

    root, _ = checkpoint
    assert close(denoised(root, 2, "cuda", torch.bfloat16), denoised(root, 1)) < 0.05
    out = tmp_path / "h3.mp4"
    cli.main(
        [
            "generate",
            str(root),
            "--pipeline",
            "h3",
            "--prompt",
            PROMPT,
            "--frames",
            "124",
            "--height",
            "32",
            "--width",
            "64",
            "--steps",
            "3",
            "--device",
            "cuda:0,cuda:1",
            "--memory",
            "2G",
            "--out",
            str(out),
        ]
    )
    with av.open(io.BytesIO(out.read_bytes())) as box:
        assert sum(1 for _ in box.decode(video=0)) == 124
    assert "sequence over cuda:0,1" in capsys.readouterr().err


def test_explain_prints_three_nodes_and_fl2va_five(capsys):
    from cesium import cli

    cli.main(["explain", "h3"])
    assert capsys.readouterr().out.splitlines() == [
        "encoder                     -> encoder.text, encoder.hidden",
        "h3       <- encoder.hidden  -> h3.latents",
        "decoder  <- h3.latents      -> decoder.av",
        "outputs  decoder.av",
    ]
    cli.main(["explain", "h3-fl2va"])
    assert capsys.readouterr().out.splitlines() == [
        "inputs       pictures, conditions",
        "vision       <- pictures                          -> vision.tokens",
        "encoder      <- vision.tokens                     -> encoder.text, encoder.hidden",
        "conditioner  <- conditions                        -> conditioner.rows",
        "h3           <- encoder.hidden, conditioner.rows  -> h3.latents",
        "decoder      <- h3.latents                        -> decoder.av",
        "outputs      decoder.av",
    ]


def test_a_layer_past_the_end_is_refused(checkpoint):
    with pytest.raises(ValueError, match="cannot cut 51 layers at 52"):
        h3.Encoder(str(checkpoint[0]), torch.float32, layer=LAYER + 2)


def test_canvas_refuses_a_size_the_vae_cannot_tile(checkpoint):
    with pytest.raises(ValueError, match="multiple of 32x32"):
        canvas(checkpoint[0], height=48)
    assert json.loads((checkpoint[0] / "scheduler" / "scheduler_config.json").read_text())["shift"] == 12.0
