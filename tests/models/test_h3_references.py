"""MiniMax-H3 from references (ref2va): what is shown the model, and the denoising, as diffusers'."""

import numpy as np
import pytest
import torch

from support.h3 import IMAGE, LAYER, MB, PROMPT
from trio_engine.engine import Engine
from trio_engine.models import h3
from trio_engine.pipeline import Pipeline
from trio_engine.recipe import START

diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")
av = pytest.importorskip("av")
pytest.importorskip("diffusers.modular_pipelines.minimax_h3")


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


def diffusers_references(frames: int) -> list:
    from diffusers.modular_pipelines.minimax_h3.before_encoder import MiniMaxH3Ref2VASetupStep

    setup = MiniMaxH3Ref2VASetupStep().init_pipeline()
    setup.load_components()
    return setup(references=reference_trio(), num_frames=frames, height=32, width=64, output="normalized_references")


def test_references_are_normalized_as_diffusers_normalizes_them(h3_checkpoint):
    root, _ = h3_checkpoint
    ours = h3.references(reference_trio(), 124, h3.Geometry.load(root), 32000)
    theirs = diffusers_references(124)
    assert [r.kind for r in ours] == [r.kind for r in theirs] == ["image", "video", "audio"]
    assert np.array_equal(ours[0].pixels, np.asarray(theirs[0].image)) and ours[0].pixels.shape == (2048, 2048, 3)
    assert np.array_equal(ours[1].pixels, theirs[1].frames) and ours[1].pixels.shape == (26, 768, 768, 3)
    for o, t in ((ours[1], theirs[1]), (ours[2], theirs[2])):
        assert np.array_equal(o.wave, t.audio.numpy()) and o.wave.shape[0] == 2


def test_the_ref2va_presentation_is_diffusers(h3_checkpoint):
    """Labels numbered by modality, a soundtrack's before its video's; an image's block; a video's 2 fps pairs each
    after its time; the prompt: against MiniMaxH3Ref2VATextEncoderStep's own, on our tokenizer."""
    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep as Step

    from trio_engine.tokenizer import Tokenizer

    root, _ = h3_checkpoint
    request = h3.Requests(root).make(PROMPT, 7, frames=124, size=(32, 64), references=reference_trio())
    theirs = diffusers_references(124)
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


def test_ref2va_denoising_matches_diffusers_step_for_step(h3_checkpoint):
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
    root, text_model = h3_checkpoint
    request = h3.Requests(root).make(PROMPT, 7, frames=124, size=(32, 64), references=reference_trio())
    c = request.canvas
    engine = Engine(START, "cpu", memory=1024 * MB)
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

    theirs = diffusers_references(124)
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
