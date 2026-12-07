"""MiniMax-H3 between two keyframes (fl2va): the pictures as Qwen3-VL sees them, the denoising as diffusers'."""

import pytest
import torch

from support.h3 import IMAGE, LAYER, MB, canvas, fl2va, keyframe_pair
from trio_engine.engine import Engine
from trio_engine.models import h3
from trio_engine.pipeline import Pipeline
from trio_engine.recipe import START

diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")
av = pytest.importorskip("av")
pytest.importorskip("diffusers.modular_pipelines.minimax_h3")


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


def test_pictures_are_patched_as_qwen3_vl_s_processor_patches_them(h3_checkpoint):
    root, _ = h3_checkpoint
    engine = Engine(START, "cpu", memory=64 * MB)
    vision = h3.Vision(str(root), torch.float32)
    engine.add(vision)
    processor = transformers.Qwen2VLImageProcessor.from_pretrained(root / "processor")
    for rgb in h3.keyframes(keyframe_pair(), 32, 64):
        want = processor(images=[rgb], return_tensors="pt")
        assert want["image_grid_thw"].tolist() == [[1, 2, 4]] and vision.grid(32, 64) == (1, 2)
        torch.testing.assert_close(vision.patches(torch.from_numpy(rgb)), want["pixel_values"], rtol=0, atol=1e-6)


def test_the_encoder_sees_pictures_as_qwen3_vl_does(h3_checkpoint):
    """Keyframes through the vision tower into the prompt where it says -1, DeepStack after the first layer, and
    Qwen3-VL's positions: the hidden state at layer 50, against transformers' Qwen3VLModel on the same prompt."""
    root, text_model = h3_checkpoint
    request = fl2va(root)
    engine = Engine(START, "cpu", memory=64 * MB)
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


def test_fl2va_denoising_matches_diffusers_step_for_step(h3_checkpoint):
    """A first and a last keyframe, all the way through: the conditioner's latents, their rows in the sequence
    and their time, the noise drawn for them first, every forward; against diffusers' fl2va blocks."""
    from diffusers import AutoencoderKLMiniMaxH3, MiniMaxH3Scheduler, MiniMaxH3Transformer3DModel
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
    from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import MiniMaxH3FL2VACoreDenoiseStep

    root, text_model = h3_checkpoint
    request = fl2va(root)
    c = request.canvas
    engine = Engine(START, "cpu", memory=128 * MB)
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


def test_the_conditioner_encodes_a_keyframe_as_diffusers_does(h3_checkpoint):
    from diffusers import AutoencoderKLMiniMaxH3
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition

    root, _ = h3_checkpoint
    engine = Engine(START, "cpu", memory=64 * MB)
    vae = h3.Conditioner(str(root), canvas(root), torch.float32)
    engine.add(vae)
    reference = AutoencoderKLMiniMaxH3.from_pretrained(root / "vae").eval()
    for rgb in h3.keyframes(keyframe_pair(), 32, 64):
        want = encode_vae_condition(
            reference, torch.from_numpy(rgb).permute(2, 0, 1)[None, :, None], h3.PIXEL_MEAN, h3.PIXEL_STD
        )
        torch.testing.assert_close(vae.condition(torch.from_numpy(rgb)), want, rtol=1e-5, atol=1e-5)
