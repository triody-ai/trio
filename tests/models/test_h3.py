"""MiniMax-H3's steppers against their models in diffusers and transformers, on one device."""

import pytest
import torch

from support.h3 import LAYER, MB, PROMPT, Frames, canvas, denoised_each, reference_hidden, tokens
from trio_engine.engine import Engine
from trio_engine.models import h3
from trio_engine.pipeline import Pipeline
from trio_engine.recipe import START

diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")
av = pytest.importorskip("av")
pytest.importorskip("diffusers.modular_pipelines.minimax_h3")

from diffusers.modular_pipelines.minimax_h3.before_denoise import (  # noqa: E402
    MiniMaxH3PrepareLayoutStep,
    MiniMaxH3SetTimestepsStep,
)
from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import (  # noqa: E402
    MiniMaxH3CoreDenoiseStep,
)


def test_the_transformer_matches_diffusers(h3_checkpoint):
    from diffusers import MiniMaxH3Transformer3DModel

    root, _ = h3_checkpoint
    c = canvas(root)
    engine = Engine(START, "cpu", memory=64 * MB)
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
def test_the_encoder_gives_qwen3_vl_s_hidden_state_at_its_layer(h3_checkpoint, max_num_batched_tokens):
    root, text_model = h3_checkpoint
    engine = Engine(START, "cpu", memory=64 * MB)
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


def test_denoising_matches_diffusers_step_for_step(h3_checkpoint):
    """The encoder and the transformer in one engine against diffusers' t2va blocks on the same hidden states, seed
    and steps: the noise, the layout, both sigma grids, every forward and the unpacking."""
    from diffusers import MiniMaxH3Scheduler, MiniMaxH3Transformer3DModel

    root, text_model = h3_checkpoint
    c = canvas(root)
    engine = Engine(START, "cpu", memory=64 * MB)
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


def test_each_request_brings_its_canvas(h3_checkpoint):
    """Two videos of different lengths and shapes in one engine, interleaved a step at a time: each the latents a
    stepper made for its canvas alone makes."""
    root, _ = h3_checkpoint
    small, tall = canvas(root), canvas(root, 141, 64, 32)
    largest = canvas(root, 141, 64, 64)
    both = denoised_each(root, small, [[7], [7, *tall.tokens]], largest=largest)
    (alone,) = denoised_each(root, tall, [[7]])
    torch.testing.assert_close(both[1][: tall.page_floats], alone, rtol=0, atol=0)
    (first,) = denoised_each(root, small, [[7]])
    torch.testing.assert_close(both[0][: small.page_floats], first, rtol=0, atol=0)
    two = denoised_each(root, small, [[7, *tall.tokens]], largest=largest, devices=2)
    torch.testing.assert_close(two[0][: tall.page_floats], alone, rtol=1e-5, atol=1e-5)


def test_a_canvas_larger_than_the_pages_is_refused(h3_checkpoint):
    root, _ = h3_checkpoint
    with pytest.raises(RuntimeError, match="larger than the 124-frame 64x32 this serves"):
        denoised_each(root, canvas(root), [[7, 141, 64, 64]])


def test_draws_read_the_prompt_once_and_each_is_the_video_of_its_seed(h3_checkpoint, h3_fasth3):
    """Three draws of one prompt in one session, on FastH3: the encoder runs once for them all, and draw i is, byte
    for byte, the frames and sound of a session of its own with seed + i."""

    root, _ = h3_checkpoint
    bundle, _ = h3_fasth3
    c = canvas(root)
    engine = Engine(START, "cpu", memory=256 * MB)
    engine.add(h3.H3(str(root), c, dtype=torch.float32, student=h3.Student.load(bundle)))
    engine.add(h3.Encoder(str(root), torch.float32, tokens_per_page=4))
    engine.add(Frames(str(root), c, torch.float32))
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


def test_a_layer_past_the_end_is_refused(h3_checkpoint):
    with pytest.raises(ValueError, match="cannot cut 51 layers at 52"):
        h3.Encoder(str(h3_checkpoint[0]), torch.float32, layer=LAYER + 2)
