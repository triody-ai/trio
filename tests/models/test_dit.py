"""The DiT stepper against diffusers on a tiny random model."""

import json

import pytest
import torch

from trio_engine import pipeline
from trio_engine.engine import Engine
from trio_engine.models.dit import Dit
from trio_engine.recipe import START
from trio_engine.stepper import Binding, Manifest, Stepper

diffusers = pytest.importorskip("diffusers")

MB = 1 << 20
SCHEDULER = {
    "num_train_timesteps": 1000,
    "beta_start": 0.0001,
    "beta_end": 0.02,
    "beta_schedule": "linear",
    "clip_sample": False,
    "set_alpha_to_one": True,
    "steps_offset": 0,
    "prediction_type": "epsilon",
}


def make(path):
    torch.manual_seed(0)
    model = diffusers.DiTTransformer2DModel(
        num_attention_heads=2,
        attention_head_dim=8,
        in_channels=4,
        out_channels=8,
        num_layers=2,
        sample_size=8,
        patch_size=2,
        num_embeds_ada_norm=10,
        norm_type="ada_norm_zero",
        attention_bias=True,
        activation_fn="gelu-approximate",
        norm_elementwise_affine=False,
    ).eval()
    # diffusers keeps a copy of the conditioning embedder in every block;
    # trained checkpoints have identical copies, random init does not.
    for block in model.transformer_blocks[1:]:
        block.norm1.emb.load_state_dict(model.transformer_blocks[0].norm1.emb.state_dict())
    model.save_pretrained(path / "transformer", safe_serialization=True)
    (path / "scheduler_config.json").write_text(json.dumps(SCHEDULER))
    return model


def bound(path, steps=50, guidance=4.0):
    engine = Engine(START, "cpu", memory=16 * MB)
    dit = Dit(str(path), dtype=torch.float32, steps=steps, guidance=guidance)
    engine.add(dit)
    return engine, dit


def test_forward_matches_diffusers(tmp_path):
    model = make(tmp_path)
    _, dit = bound(tmp_path)
    x = torch.randn(3, 4, 8, 8)
    t = torch.tensor([980, 500, 0])
    y = torch.tensor([1, 7, 10])
    with torch.no_grad():
        want = model(x, timestep=t, class_labels=y).sample
    torch.testing.assert_close(dit.forward(x, t, y), want, atol=1e-4, rtol=1e-4)


def test_ddim_step_matches_diffusers(tmp_path):
    make(tmp_path)
    _, dit = bound(tmp_path, steps=50)
    sched = diffusers.DDIMScheduler(**SCHEDULER)
    sched.set_timesteps(50)
    assert sched.timesteps.tolist() == dit.timesteps
    x = torch.randn(2, 4, 8, 8)
    eps = torch.randn(2, 4, 8, 8)
    for t in (980, 500, 0):
        want = sched.step(eps, t, x).prev_sample
        torch.testing.assert_close(dit.ddim(x, eps, torch.tensor([t, t])), want, atol=1e-5, rtol=1e-5)


def diffusers_denoise(model, label, seed, steps, guidance):
    """The latent diffusers' loop leaves from the noise of `seed`, as its DiTPipeline runs it: the class and the
    null one side by side, their predictions guided, the learned variance dropped, a DDIM step."""
    sched = diffusers.DDIMScheduler(**SCHEDULER)
    sched.set_timesteps(steps)
    x = torch.randn(4, 8, 8, generator=torch.Generator().manual_seed(seed))[None]
    labels = torch.tensor([label, model.config.num_embeds_ada_norm])  # the null class is the one past the last
    with torch.no_grad():
        for t in sched.timesteps:
            cond, uncond = model(torch.cat([x, x]), timestep=t.expand(2), class_labels=labels).sample[:, :4].chunk(2)
            x = sched.step(uncond + guidance * (cond - uncond), t, x).prev_sample
    return x[0]


class Latent(Stepper):
    """Stands in for a VAE: gives back the latent it was handed."""

    manifest = Manifest(name="latent", stride=1, max_num_batched_tokens=16, max_batch_size=16)

    def bind(self, b: Binding) -> None:
        self.arena = b.arena

    def step(self, steps):
        outs = []
        for r in steps:
            ((_, _, (_, cls, pages)),) = r.elements
            view = self.arena.pages(cls, (4, 8, 8), torch.float32)
            z = view[pages[0] // view.shape[1], pages[0] % view.shape[1]]
            outs.append([(("bytes", z.numpy().tobytes()), 1)])
        return outs


def test_the_latent_handed_on_is_the_one_diffusers_denoises(tmp_path):
    """Two sessions denoised side by side, each from its seed's noise toward its class: the latent the decoder is
    handed is the one diffusers' loop leaves, and the pages of state go back."""
    model = make(tmp_path)
    engine, dit = bound(tmp_path, steps=3, guidance=4.0)
    engine.add(Latent())
    events = []
    p = pipeline.diffusion("dit", decoder="latent")
    before = engine.core.available(dit.binding.state_class)
    asked = {
        engine.open(p, {"dit": ("tokens", [label, seed])}, on_event=events.append): (label, seed)
        for label, seed in [(7, 123), (3, 5)]
    }
    while engine.step():
        pass
    out = [e for e in events if e[0] == "output"]
    assert sorted(e[1] for e in out) == sorted(asked)
    for e in out:
        label, seed = asked[e[1]]
        got = torch.frombuffer(bytearray(e[5][1]), dtype=torch.float32).view(4, 8, 8)
        want = diffusers_denoise(model, label, seed, steps=3, guidance=4.0)
        # A random model's latent grows to tens over the steps, and float32's rounding with it.
        torch.testing.assert_close(got, want, atol=2e-3, rtol=1e-4)
    assert sum(e[0] == "finished" for e in events) == 2
    assert engine.core.available(dit.binding.state_class) == before
