"""Self-Forcing's steppers against diffusers and transformers on tiny random models.

The generator makes a block a step over pages of KV; what it makes is what diffusers' Wan transformer makes of the
whole video at once under the vendor's mask: a block sees itself whole and the blocks of its window before it, the
blocks before it at t = 0, each block the prompt it was made on.  The decoder's blocks of frames are the VAE's
decode of the whole video.  The encoder's page is umT5's hidden states, zero past the prompt.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cesium import pipeline
from cesium.batch import uniform
from cesium.engine import Engine, chunk_for
from cesium.recipe import START
from cesium.stepper import Binding, Manifest, Stepper

diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")

from diffusers.models.transformers.transformer_wan import WanAttnProcessor  # noqa: E402

from cesium.models import self_forcing as sf  # noqa: E402
from support.self_forcing import BLOCK, CH, FRAME_TOKENS, TEXT_DIM, TEXT_LEN, H, W, make  # noqa: E402

MB = 1 << 20


def hidden(prompt: list[int]) -> torch.Tensor:
    """What the stand-in encoder makes of a prompt: a page of hidden states, zero past the prompt."""
    out = torch.zeros(TEXT_LEN, TEXT_DIM)
    out[: len(prompt)] = torch.randn(len(prompt), TEXT_DIM, generator=torch.Generator().manual_seed(sum(prompt)))
    return out


class Text(Stepper):
    """Stands in for the encoder: a page of `hidden` a prompt."""

    manifest = Manifest(name="text", stride=1, max_num_batched_tokens=8, max_batch_size=8, emit=TEXT_LEN * TEXT_DIM * 4)

    def bind(self, b: Binding) -> None:
        self.b = b
        self.view = b.arena.pages(b.emit_class, (TEXT_LEN, TEXT_DIM), torch.float32)

    def step(self, steps):
        ppc = self.view.shape[1]
        for r in steps:
            self.view[r.emit[0] // ppc, r.emit[0] % ppc] = hidden(r.elements[-1][2][1])
        return [[(("pages", self.b.emit_class, [r.emit[0]]), 1)] for r in steps]


class Latents(Stepper):
    """Stands in for the decoder: a block's latents, as bytes."""

    manifest = Manifest(name="latents", stride=1, max_num_batched_tokens=8, max_batch_size=8)

    def bind(self, b: Binding) -> None:
        self.b = b

    def step(self, steps):
        outs = []
        for r in steps:
            _, _, (_, cls, (page,)) = r.elements[-1]
            view = self.b.arena.pages(cls, BLOCK, torch.float32)
            z = view[page // view.shape[1], page % view.shape[1]]
            outs.append([(("bytes", z.numpy().tobytes()), 1)])
        return outs


class Masked(WanAttnProcessor):
    """diffusers' attention with the mask the vendor's loop amounts to, the same for every layer."""

    masks: dict = {}

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None):
        mask = self.masks["cross" if encoder_hidden_states is not None else "self"]
        return super().__call__(attn, hidden_states, encoder_hidden_states, mask, rotary_emb)


def noises(seed: int, block: int) -> list[torch.Tensor]:
    """A block's noises, as the generator draws them on the CPU: of its seed, the block and the step."""
    return [
        torch.randn(BLOCK, generator=torch.Generator().manual_seed(int(uniform(seed, block, i) * (1 << 53))))
        for i in range(len(sf.schedule()))
    ]


def whole(model, prompts: list[list[int]], seed: int, window: int) -> list[torch.Tensor]:
    """The video diffusers' transformer makes, a block at a time, each forward over the whole video so far: block
    k sees itself and the `window` - 1 blocks before it, those at t = 0; its tokens read the prompt of their block."""
    model.set_attn_processor(Masked())
    made: list[torch.Tensor] = []
    per = sf.FRAMES_PER_BLOCK * FRAME_TOKENS
    for k, _ in enumerate(prompts):
        n = (k + 1) * per
        block_of = torch.arange(n) // per
        Masked.masks["self"] = (block_of[:, None] >= block_of[None]) & (block_of[:, None] - block_of[None] < window)
        Masked.masks["cross"] = block_of[:, None] == (torch.arange((k + 1) * TEXT_LEN) // TEXT_LEN)[None]
        text = torch.cat([hidden(p) for p in prompts[: k + 1]])[None]
        noise = noises(seed, k)
        x = noise[0]
        for i, (t, sigma, after) in enumerate(sf.schedule()):
            video = torch.cat([*made, x], dim=1)[None]
            ts = torch.cat([torch.zeros(k * per), torch.full((per,), t)])[None]
            with torch.no_grad():
                flow = model(video, timestep=ts, encoder_hidden_states=text).sample[0, :, -sf.FRAMES_PER_BLOCK :]
            x0 = (x.double() - sigma * flow.double()).float()
            if after:
                x = (1 - after) * x0 + after * noise[i + 1]
        made.append(x0)
    return made


def engine(path, decoder: Stepper):
    gen = sf.Generator(
        str(path), str(path), dtype=torch.float32, max_batch_size=4, height=H, width=W, text_len=TEXT_LEN
    )
    e = Engine(START, "cpu", memory=64 * MB, chunk_bytes=chunk_for([gen]))
    e.add(Text())
    e.add(gen)
    e.add(decoder)
    return e, gen


def test_the_schedule_is_the_vendors():
    """Four steps of 1000 warped onto 1000 steps shifted by 5: 1000, 937.5, 833.3, 625, as the vendor prints."""
    got = sf.schedule()
    assert [round(t, 2) for t, _, _ in got] == [1000.0, 937.5, 833.33, 625.0]
    assert [s for _, s, _ in got[1:]] == [a for _, _, a in got[:-1]] and got[-1][2] == 0.0


@pytest.mark.parametrize("blocks", [3, 9])
def test_blocks_are_what_the_transformer_makes_of_the_whole_video(tmp_path, blocks):
    """Two sessions side by side, of their seeds; nine blocks run the window of seven past the first ones."""
    model, _, _ = make(tmp_path)
    e, gen = engine(tmp_path, Latents())
    events = []
    p = pipeline.self_forcing(encoder="text", generator="generator", decoder="latents")

    def run() -> dict[int, tuple[int, list[int]]]:
        asked = {}
        for seed, prompt in ((7, [3, 1, 4]), (11, [2, 7])):
            session = e.open(
                p,
                {"generator": ("tokens", [0])},
                {"generator": {"max_new": blocks, "seed": seed}},
                inputs={"prompt": [(("tokens", prompt), 1)]},
                on_event=events.append,
            )
            asked[session] = (seed, prompt)
        while e.step():
            pass
        return asked

    asked = run()
    for session, (seed, prompt) in asked.items():
        got = [
            torch.frombuffer(bytearray(ev.data), dtype=torch.float32).view(BLOCK)
            for ev in events
            if ev.kind == "output" and ev.session == session and ev.stream == "latents.frames"
        ]
        want = whole(model, [prompt] * blocks, seed, gen.window)
        assert len(got) == blocks
        for k, (g, w) in enumerate(zip(got, want)):
            torch.testing.assert_close(g, w, atol=1e-4, rtol=1e-4, msg=f"block {k} of session {session}")
    assert sum(ev.kind == "finished" for ev in events) == 2
    # The chunks the first sessions' other pages were cut from stay cut; the KV pages of the next go back too.
    after = e.core.available(gen.binding.kv_class)
    run()
    assert e.core.available(gen.binding.kv_class) == after


def test_a_prompt_given_as_it_plays_steers_the_blocks_after_it(tmp_path):
    """The prompt changes once two blocks are made: the third is made in the round the new prompt is encoded in,
    on the newest page there was, and the blocks after it on the new one, over the KV the first three left, as the
    vendor's demo switches prompts."""
    model, _, _ = make(tmp_path)
    e, gen = engine(tmp_path, Latents())
    events = []
    p = pipeline.self_forcing(encoder="text", generator="generator", decoder="latents")
    session = e.open(
        p, {"generator": ("tokens", [0])}, {"generator": {"max_new": 4, "seed": 3}}, on_event=events.append
    )
    e.append(session, "prompt", [(("tokens", [5, 9]), 1)])
    made = lambda: sum(ev.kind == "output" and ev.stream == "generator.blocks" for ev in events)  # noqa: E731
    while made() < 2:
        e.step()
    e.append(session, "prompt", [(("tokens", [6]), 1)])
    e.close(session, "prompt")
    while e.step():
        pass
    got = [
        torch.frombuffer(bytearray(ev.data), dtype=torch.float32).view(BLOCK)
        for ev in events
        if ev.kind == "output" and ev.stream == "latents.frames"
    ]
    want = whole(model, [[5, 9], [5, 9], [5, 9], [6]], 3, gen.window)
    for k, (g, w) in enumerate(zip(got, want, strict=True)):
        torch.testing.assert_close(g, w, atol=1e-4, rtol=1e-4, msg=f"block {k}")


class Given(Stepper):
    """Stands in for the generator: a block a step of latents it was given, by the session."""

    def __init__(self, latents: dict[int, list[torch.Tensor]]):
        self.given = latents
        self.manifest = Manifest(
            name="generator",
            autoregressive=True,
            kv_page_bytes=64,
            tokens_per_page=1,
            max_num_batched_tokens=4,
            max_batch_size=4,
            emit=int(np.prod(BLOCK)) * 4,
            emit_extra=0,
            reads_newest=True,
        )

    def bind(self, b: Binding) -> None:
        self.b = b
        self.view = b.arena.pages(b.emit_class, BLOCK, torch.float32)

    def step(self, steps):
        ppc = self.view.shape[1]
        for r in steps:
            self.view[r.emit[0] // ppc, r.emit[0] % ppc] = self.given[r.session][r.start]
        return [(0, [(("pages", self.b.emit_class, [r.emit[0]]), 1)]) for r in steps]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("most", [None, 6])
def test_frames_are_the_vaes_decode_of_the_whole_video(tmp_path, most, device, monkeypatch):
    """Three blocks of three sessions decoded a block a step, the third begun as the others play, so that a step
    decodes first blocks and later ones, in calls of a block's latent frames or of several sessions' together;
    each session's causal state its own: the frames are the VAE's of the whole video, 9 the first block and 12
    each after.  On CUDA too, where the norm is a kernel of its own and cuDNN lays out what it makes."""
    _, vae, _ = make(tmp_path)
    torch.manual_seed(1)
    latents = {}
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    e = Engine(START, device, memory=64 * MB, overlap=False)
    decoder = sf.VideoDecoder(str(tmp_path), dtype=torch.float32, height=H, width=W, frames_per_call=most)
    given = Given(latents)
    e.add(Text())
    e.add(given)
    e.add(decoder)
    events = []
    p = pipeline.self_forcing(encoder="text", generator="generator", decoder="wan_vae")

    def video():
        session = e.open(
            p,
            {"generator": ("tokens", [0])},
            {"generator": {"max_new": 3}},
            inputs={"prompt": [(("tokens", [1]), 1)]},
            on_event=events.append,
        )
        latents[session] = [torch.randn(BLOCK) for _ in range(3)]

    video()
    video()
    while not any(ev.kind == "output" and ev.stream == "wan_vae.frames" for ev in events):
        e.step()
    video()
    while e.step():
        pass
    mean = torch.tensor(vae.config.latents_mean).view(1, CH, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std).view(1, CH, 1, 1, 1)
    for session, blocks in latents.items():
        frames = [
            np.frombuffer(ev.data, dtype=np.uint8).reshape(-1, H, W, 3)
            for ev in events
            if ev.kind == "output" and ev.session == session and ev.stream == "wan_vae.frames"
        ]
        assert [len(f) for f in frames] == [decoder.frames(k) for k in range(3)] == [9, 12, 12]
        z = torch.cat(blocks, dim=1)[None]
        with torch.no_grad():
            video = vae.decode(z / (1.0 / std) + mean).sample[0].float().clamp(-1, 1)
        want = (255.0 * (video * 0.5 + 0.5).clamp(0, 1)).to(torch.uint8).permute(1, 2, 3, 0).numpy()
        got = np.concatenate(frames)
        assert np.abs(got.astype(int) - want.astype(int)).max() <= 1


def test_the_encoders_page_is_umt5s_hidden_states(tmp_path):
    _, _, model = make(tmp_path)
    e = Engine(START, "cpu", memory=16 * MB)
    enc = sf.TextEncoder(str(tmp_path), dtype=torch.float32, text_len=TEXT_LEN)
    e.add(enc)
    prompts = [[5, 9, 2, 1], [7, 1]]
    pages = e.core.alloc(enc.binding.emit_class, 2)
    steps = [SimpleNamespace(elements=[(0, 1, ("tokens", p))], emit=[page]) for p, page in zip(prompts, pages)]
    enc.step(steps)
    ppc = enc.view.shape[1]
    for p, page in zip(prompts, pages):
        with torch.no_grad():
            want = model(input_ids=torch.tensor([p])).last_hidden_state[0]
        got = enc.view[page // ppc, page % ppc]
        torch.testing.assert_close(got[: len(p)], want, atol=1e-5, rtol=1e-5)
        assert not got[len(p) :].any()


def test_a_video_is_as_many_blocks_as_its_seconds_and_plays_on_its_clock():
    assert sf.blocks(5) == 7  # 81 frames, the model's own
    assert sf.blocks(0.1) == 1 and sf.blocks(10) == 14
    start, rate = sf.playing(100.0)
    # Block k is due when it starts playing: after 9 + 12 (k - 1) frames, past the first.
    for k in range(1, 5):
        assert start + k / rate == pytest.approx(100.0 + (9 + 12 * (k - 1)) / sf.FPS)
    assert start <= 100.0
