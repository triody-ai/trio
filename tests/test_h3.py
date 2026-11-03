"""MiniMax-H3 against diffusers and transformers, on tiny random models in float32.

Each layer against its own reference: the rotary positions against diffusers' packing, the sigma grids and
the Euler step against its scheduler, the transformer against its model, the encoder against Qwen3-VL, the
whole denoising loop against diffusers' modular blocks, the decoder against its decode blocks; then the
command line, prompt to mp4.
"""

import functools
import io
import json
from pathlib import Path

import pytest
import torch

from omni import plan
from omni.engine import Engine
from omni.models import h3
from omni.plan import Plan
from omni.stepper import Binding, Manifest, Stepper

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
TRANSFORMER = dict(num_attention_heads=4, attention_head_dim=16, hidden_size=24, num_layers=2, num_refiner_layers=1,
                   ffn_dim=40, in_channels=24, audio_in_channels=32, text_dim=64, freq_dim=8, time_embed_hidden_dim=20,
                   time_embed_dim=10, rope_freq_dim=2)
PROMPT = "a red fox runs through deep snow at dawn"  # 9 words: 497 rows, which 2 and 4 do not divide
LAYER = h3.ENCODER_LAYER  # of the text encoder's 51: the real cut


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """A MiniMax-H3 checkpoint laid out as the real one: transformer, schedulers, both VAEs, text encoder, tokenizer."""
    from diffusers import (AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio, MiniMaxH3Scheduler,
                           MiniMaxH3Transformer3DModel)
    from tokenizers import Tokenizer, models, pre_tokenizers

    root = tmp_path_factory.mktemp("h3")
    torch.manual_seed(0)
    MiniMaxH3Transformer3DModel(**TRANSFORMER).eval().save_pretrained(root / "transformer")
    MiniMaxH3Scheduler(shift=12.0).save_pretrained(root / "scheduler")
    MiniMaxH3Scheduler(shift=3.0).save_pretrained(root / "audio_scheduler")
    AutoencoderKLMiniMaxH3(
        latent_channels=24, block_out_channels=(8,) * 6, layers_per_block=1, norm_num_groups=4, decoder_num_layers=1,
        decoder_num_attention_heads=2, decoder_attention_head_dim=16, decoder_num_register_tokens=1, decoder_ffn_mult=1,
        latents_mean=torch.randn(24).tolist(), latents_std=(torch.rand(24) + 0.5).tolist(),
    ).eval().save_pretrained(root / "vae")
    AutoencoderKLMiniMaxH3Audio(
        encoder_dim=4, latent_dim=64, latent_channels=32, decoder_dim=128, num_attention_heads=2,
        latents_mean=torch.randn(32).tolist(), latents_std=(torch.rand(32) + 0.5).tolist(),
    ).eval().save_pretrained(root / "audio_vae")
    text = transformers.Qwen3VLForConditionalGeneration(transformers.Qwen3VLConfig(
        text_config=dict(vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=LAYER + 1, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16, max_position_embeddings=256, rope_theta=5e6,
                         rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3], "mrope_interleaved": True}),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                           deepstack_visual_indexes=[0]),
        tie_word_embeddings=False)).eval()
    text.save_pretrained(root / "text_encoder")
    words = sorted(set(PROMPT.split()))
    tok = Tokenizer(models.WordLevel({w: i + 3 for i, w in enumerate(words)} | {"[UNK]": 1}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    (root / "tokenizer").mkdir()
    tok.save(str(root / "tokenizer" / "tokenizer.json"))
    return root, text


def canvas(root, frames=124, height=32, width=64) -> h3.Canvas:
    return h3.Canvas.load(root, frames, height, width)


def tokens(root) -> list[int]:
    from omni.tokenizer import Tokenizer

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
            torch.ones(text, dtype=torch.long), c.latent_frames, c.latent_height, c.latent_width, c.audio_latents,
            c.patch, h3.STEREO, h3.AUDIO, h3.VIDEO)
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
        torch.ones(T, dtype=torch.long), c.latent_frames, c.latent_height, c.latent_width, c.audio_latents, c.patch,
        h3.STEREO, h3.AUDIO, h3.VIDEO)
    times, which = MiniMaxH3SetTimestepsStep.build_row_timesteps(vidx, aidx, 0, 0, T, float(tv), float(ta), 1.0, 1.0)
    with torch.no_grad():
        want = reference(hidden_states=video[None], audio_hidden_states=audio[None], encoder_hidden_states=text[None],
                         timestep=times, timestep_indices=which, token_tags=tags, position_ids=pos, video_indices=vidx,
                         audio_indices=aidx, text_indices=widx, return_dict=False)
        got = model.forward(text, video, audio, torch.stack([tv, ta]), model.ready(h3.Layout.t2va(T, c)))
    torch.testing.assert_close(got[0], want[0][0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got[1], want[1][0], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("max_tokens", [64, 3])
def test_the_encoder_gives_qwen3_vl_s_hidden_state_at_its_layer(checkpoint, max_tokens):
    root, text_model = checkpoint
    engine = Engine("cpu", memory=64 * MB)
    encoder = h3.Encoder(str(root), torch.float32, layer=LAYER, tokens_per_page=4, max_tokens=max_tokens)
    engine.add(encoder)
    p = Plan()
    _, hidden = p.add("encoder", outputs=("text", "hidden"))
    p.output(hidden)
    ids = tokens(root)
    got = []

    def read(e):  # the pages go back once the client has them: read them now
        if e[0] == "output":
            _, cls, pages = e[5]
            got.append(encoder.hidden[torch.tensor(pages) // encoder.hidden.shape[1],
                                      torch.tensor(pages) % encoder.hidden.shape[1]].clone())

    engine.submit(p, {"encoder": ("tokens", ids)}, {"encoder": {"max_new": 0}}, on_event=read)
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
    p = Plan()
    _, hidden = p.add("encoder", outputs=("text", "hidden"))
    p.output(p.add("h3", hidden, outputs=("latents",)))
    ids = tokens(root)
    got = []

    def read(e):
        if e[0] == "output":
            (page,) = e[5][2]
            got.append(transformer.latents[page // transformer.latents.shape[1], page % transformer.latents.shape[1]].clone())

    engine.submit(p, {"encoder": ("tokens", ids)}, {"encoder": {"max_new": 0}}, conds={"h3": ("tokens", [7])},
                  on_event=read)
    while engine.step():
        pass
    (page,) = got
    video, audio = c.split(page)

    pipe = MiniMaxH3CoreDenoiseStep().init_pipeline()
    pipe.update_components(transformer=MiniMaxH3Transformer3DModel.from_pretrained(root / "transformer").eval(),
                           scheduler=MiniMaxH3Scheduler(shift=12.0), audio_scheduler=MiniMaxH3Scheduler(shift=3.0))
    want = pipe(prompt_embeds=reference_hidden(text_model, ids)[None], text_token_tags=torch.ones(len(ids), dtype=torch.long),
                num_frames=c.frames, height=c.height, width=c.width, num_inference_steps=4,
                generator=torch.Generator().manual_seed(7), output=["latents", "audio_latents"])
    torch.testing.assert_close(c.unpatchify(video), want["latents"][0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(audio.view(2, c.audio_latents, 32).transpose(1, 2), want["audio_latents"],
                               rtol=1e-4, atol=1e-4)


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
    want = pipe(latents=c.unpatchify(video)[None], audio_latents=audio.view(2, c.audio_latents, 32).transpose(1, 2),
                output_type="np", output=["videos", "audio"])
    assert frames.shape == (c.frames, c.height, c.width, 3)
    assert abs(frames.astype(int) - (want["videos"][0] * 255).round().astype(int)).max() <= 1
    torch.testing.assert_close(torch.from_numpy(sound), want["audio"][0])


class Latents(Stepper):
    """A latent page as bytes the client can read, from whichever process holds it."""

    manifest = Manifest(name="latents", stride=1, max_tokens=1, max_rows=1)

    def __init__(self, floats: int):
        self.floats = floats

    def bind(self, b: Binding) -> None:
        self.arena = b.arena

    def step(self, rows):
        outs = []
        for r in rows:
            (_, _, (_, cls, (page,))), = r.elements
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
        p = Plan()
        _, hidden = p.add("encoder", outputs=("text", "hidden"))
        p.output(p.add("latents", p.add("h3", hidden, outputs=("latents",)), outputs=("bytes",)))
        events = []
        engine.submit(p, {"encoder": ("tokens", tokens(root))}, {"encoder": {"max_new": 0}},
                      conds={"h3": ("tokens", [7])}, on_event=events.append)
        while engine.step():
            pass
    (out,) = [e for e in events if e[0] == "output"]
    return torch.frombuffer(bytearray(out[5][1]), dtype=torch.float32)


def denoised_each(root, default: h3.Canvas, conds: list[list[int]], largest: h3.Canvas | None = None,
                  devices: int = 1) -> list[torch.Tensor]:
    """The latents three steps make of each request, all in one engine: cond [seed] or [seed, frames, h, w]."""
    big = largest or default
    with Engine(",".join(["cpu"] * devices), memory=256 * MB, processes=devices > 1) as engine:
        engine.add(h3.H3(str(root), default, steps=4, dtype=torch.float32, largest=largest),
                   device=tuple(range(devices)))
        engine.add(h3.Encoder(str(root), torch.float32, tokens_per_page=4))
        engine.add(Latents(big.page_floats))
        p = Plan()
        _, hidden = p.add("encoder", outputs=("text", "hidden"))
        p.output(p.add("latents", p.add("h3", hidden, outputs=("latents",)), outputs=("bytes",)))
        events = {i: [] for i in range(len(conds))}
        for i, cond in enumerate(conds):
            engine.submit(p, {"encoder": ("tokens", tokens(root))}, {"encoder": {"max_new": 0}},
                          conds={"h3": ("tokens", cond)}, on_event=events[i].append)
        while engine.step():
            pass
    out = []
    for i in range(len(conds)):
        failed = [e[2] for e in events[i] if e[0] == "failed"]
        if failed:
            raise RuntimeError(failed[0])
        out.append(torch.frombuffer(bytearray(next(e for e in events[i] if e[0] == "output")[5][1]), dtype=torch.float32))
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


class Frames(h3.Decoder):
    """The decoder with tiles small enough that a test canvas has several (three of 32 pixels over its 64), writing
    its raw frames and sound rather than an mp4."""

    def bind(self, b: Binding) -> None:
        super().bind(b)
        self.vae.enable_tiling(tile_sample_min_height=32, tile_sample_min_width=32, tile_sample_min_overlap_height=16,
                               tile_sample_min_overlap_width=16)

    def write(self, frames: torch.Tensor, sound: torch.Tensor) -> bytes:
        return frames.cpu().numpy().tobytes() + sound.cpu().numpy().tobytes()


@functools.cache
def decoded(root, devices: int) -> bytes:
    """What the decoder makes of three steps' latents, split over `devices` CPU worker processes; on one, in this
    one.  The transformer is on the first device either way, so the latents are the same."""
    c = canvas(root)
    with Engine(",".join(["cpu"] * devices), memory=256 * MB, processes=devices > 1) as engine:
        engine.add(h3.H3(str(root), c, steps=4, dtype=torch.float32))
        engine.add(h3.Encoder(str(root), torch.float32, tokens_per_page=4))
        engine.add(Frames(str(root), c, torch.float32), device=tuple(range(devices)))
        events = []
        engine.submit(plan.h3(), {"encoder": ("tokens", tokens(root))}, {"encoder": {"max_new": 0}},
                      conds={"h3": ("tokens", [7])}, on_event=events.append)
        while engine.step():
            pass
    (out,) = [e for e in events if e[0] == "output"]
    return out[5][1]


@pytest.mark.parametrize("devices", [2, 3])
def test_the_decoder_split_over_devices_decodes_as_one_does(checkpoint, devices):
    """Three tiles a clip over two devices (two and one) and over three: the same bytes as one device."""
    root, _ = checkpoint
    assert decoded(root, devices) == decoded(root, 1)


def test_heads_that_do_not_divide_over_the_devices_are_refused(checkpoint):
    with Engine("cpu,cpu,cpu", memory=64 * MB, processes=True) as engine:
        with pytest.raises(RuntimeError, match="4 heads do not split over 3 devices"):
            engine.add(h3.H3(str(checkpoint[0]), canvas(checkpoint[0]), steps=4, dtype=torch.float32), device=(0, 1, 2))


# ----- end to end ------------------------------------------------------------------------------------------------


def test_omni_generate_writes_a_video_with_sound(checkpoint, tmp_path, capsys):
    from omni import cli

    root, _ = checkpoint
    out = tmp_path / "h3.mp4"
    cli.main(["generate", str(root), "--pipeline", "h3", "--prompt", PROMPT, "--frames", "124", "--height", "32",
              "--width", "64", "--steps", "3", "--device", "cpu", "--memory", "1G", "--out", str(out)])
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


def test_omni_generate_splits_the_transformer_over_two_devices(checkpoint, tmp_path, capsys):
    from omni import cli

    root, _ = checkpoint
    out = tmp_path / "h3.mp4"
    cli.main(["generate", str(root), "--pipeline", "h3", "--prompt", PROMPT, "--frames", "124", "--height", "32",
              "--width", "64", "--steps", "3", "--device", "cpu,cpu", "--memory", "1G", "--out", str(out)])
    with av.open(io.BytesIO(out.read_bytes())) as box:
        assert sum(1 for _ in box.decode(video=0)) == 124
    err = capsys.readouterr().err
    assert "h3       steps 2, sequence over cpu,cpu" in err and "h3 2 steps" in err, err


def test_an_urgent_video_overtakes_a_long_one(checkpoint, tmp_path):
    """bench/h3/urgent.py on two CPU workers: the urgent video, in as the long one starts, is out first."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("urgent", Path(__file__).parent.parent / "bench/h3/urgent.py")
    urgent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(urgent)
    root, _ = checkpoint
    urgent.main([str(root), "--prompt", PROMPT, "--frames", "124", "--height", "32", "--width", "64", "--steps", "6",
                 "--device", "cpu,cpu", "--memory", "1G", "--after", "0", "--within", "60", "--out", str(tmp_path),
                 "--json", str(tmp_path / "urgent.json")])
    r = json.loads((tmp_path / "urgent.json").read_text())
    assert r["urgent"]["out"] < r["long"]["out"], r
    assert r["stages"]["h3 steps"] == 5 and {p.name for p in tmp_path.glob("*.mp4")} == {"alone.mp4", "long.mp4", "urgent.mp4"}
    # The long video's steps wait while the urgent one's run: none of its after the urgent one's first, until its last.
    steps = [requests[0] for _, name, requests, _ in r["timeline"] if name == "h3"]
    first = steps.index(r["urgent"]["request"])
    last = len(steps) - 1 - steps[::-1].index(r["urgent"]["request"])
    assert set(steps[first : last + 1]) == {r["urgent"]["request"]}, steps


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
    p = Plan()
    _, hidden = p.add("encoder", outputs=("text", "hidden"))
    p.output(hidden)
    ids, got = tokens(root), []

    def read(e):
        if e[0] == "output":
            pages = torch.tensor(e[5][2], device=encoder.hidden.device)
            got.append(encoder.hidden[pages // encoder.hidden.shape[1], pages % encoder.hidden.shape[1]].clone())

    engine.submit(p, {"encoder": ("tokens", ids)}, {"encoder": {"max_new": 0}}, on_event=read)
    while engine.step():
        pass
    assert close(torch.cat(got), reference_hidden(text_model, ids)) < 0.05

    reference = MiniMaxH3Transformer3DModel.from_pretrained(root / "transformer").eval()
    torch.manual_seed(1)
    T = 5
    text, video, audio = torch.randn(T, 64), torch.randn(c.video_rows, c.row_width), torch.randn(c.audio_rows, 32)
    pos, tags, vidx, aidx, widx, _, _ = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        torch.ones(T, dtype=torch.long), c.latent_frames, c.latent_height, c.latent_width, c.audio_latents, c.patch,
        h3.STEREO, h3.AUDIO, h3.VIDEO)
    times, which = MiniMaxH3SetTimestepsStep.build_row_timesteps(vidx, aidx, 0, 0, T, 0.3, 0.6, 1.0, 1.0)
    with torch.no_grad():
        want = reference(hidden_states=video[None], audio_hidden_states=audio[None], encoder_hidden_states=text[None],
                         timestep=times, timestep_indices=which, token_tags=tags, position_ids=pos, video_indices=vidx,
                         audio_indices=aidx, text_indices=widx, return_dict=False)
        cuda = lambda x: x.cuda()  # noqa: E731
        ours = model.forward(*map(cuda, (text, video, audio, torch.tensor([0.3, 0.6]))), model.ready(h3.Layout.t2va(T, c)))
    assert close(ours[0], want[0][0]) < 0.05 and close(ours[1], want[1][0]) < 0.05


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_omni_generate_on_cuda(checkpoint, tmp_path, capsys):
    from omni import cli

    root, _ = checkpoint
    out = tmp_path / "h3.mp4"
    cli.main(["generate", str(root), "--pipeline", "h3", "--prompt", PROMPT, "--frames", "124", "--height", "32",
              "--width", "64", "--steps", "3", "--device", "cuda", "--memory", "2G", "--out", str(out)])
    with av.open(io.BytesIO(out.read_bytes())) as box:
        assert sum(1 for _ in box.decode(video=0)) == 124
    assert "h3 2 steps" in capsys.readouterr().err


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_on_two_gpus_the_split_transformer_stays_close(checkpoint, tmp_path, capsys):
    """NCCL, bfloat16 and the CUDA kernels under the split, against one CPU device in float32; then the whole
    command line on two GPUs."""
    from omni import cli

    root, _ = checkpoint
    assert close(denoised(root, 2, "cuda", torch.bfloat16), denoised(root, 1)) < 0.05
    out = tmp_path / "h3.mp4"
    cli.main(["generate", str(root), "--pipeline", "h3", "--prompt", PROMPT, "--frames", "124", "--height", "32",
              "--width", "64", "--steps", "3", "--device", "cuda:0,cuda:1", "--memory", "2G", "--out", str(out)])
    with av.open(io.BytesIO(out.read_bytes())) as box:
        assert sum(1 for _ in box.decode(video=0)) == 124
    assert "sequence over cuda:0,1" in capsys.readouterr().err


def test_explain_prints_three_nodes(capsys):
    from omni import cli

    cli.main(["explain", "h3"])
    assert capsys.readouterr().out.splitlines() == [
        "encoder                     -> encoder.text, encoder.hidden",
        "h3       <- encoder.hidden  -> h3.latents",
        "decoder  <- h3.latents      -> decoder.av",
        "outputs  decoder.av",
    ]


def test_a_layer_past_the_end_is_refused(checkpoint):
    with pytest.raises(ValueError, match="cannot cut 51 layers at 52"):
        h3.Encoder(str(checkpoint[0]), torch.float32, layer=LAYER + 2)


def test_canvas_refuses_a_size_the_vae_cannot_tile(checkpoint):
    with pytest.raises(ValueError, match="multiple of 32x32"):
        canvas(checkpoint[0], height=48)
    assert json.loads((checkpoint[0] / "scheduler" / "scheduler_config.json").read_text())["shift"] == 12.0
