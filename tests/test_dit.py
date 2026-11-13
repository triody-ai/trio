"""The DiT stepper against diffusers on a tiny random model."""

import json

import pytest
import torch

from cesium import pipeline
from cesium.engine import Engine
from cesium.models.dit import Dit
from cesium.stepper import Binding, Manifest, Stepper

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
    engine = Engine("cpu", memory=16 * MB)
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


class LatentStats(Stepper):
    """Stands in for a VAE: reports the latent it was handed."""

    manifest = Manifest(name="stats", stride=1, max_num_batched_tokens=16, max_batch_size=16)

    def bind(self, b: Binding) -> None:
        self.arena = b.arena

    def step(self, steps):
        outs = []
        for r in steps:
            ((_, _, (_, cls, pages)),) = r.elements
            view = self.arena.pages(cls, (4, 8, 8), torch.float32)
            z = view[pages[0] // view.shape[1], pages[0] % view.shape[1]]
            outs.append([(("bytes", f"{z.abs().mean():.3f}".encode()), 1)])
        return outs


def test_diffusion_pipeline_hands_the_latent_on(tmp_path):
    make(tmp_path)
    engine, dit = bound(tmp_path, steps=3)
    engine.add(LatentStats())
    events = []
    p = pipeline.diffusion("dit", decoder="stats")
    before = engine.core.available(dit.binding.state_class)
    engine.open(p, {"dit": ("tokens", [7, 123])}, on_event=events.append)
    engine.open(p, {"dit": ("tokens", [3])}, on_event=events.append)
    while engine.step():
        pass
    out = [e for e in events if e[0] == "output"]
    assert len(out) == 2 and all(float(e[5][1]) > 0 for e in out)
    assert sum(e[0] == "finished" for e in events) == 2
    assert engine.core.available(dit.binding.state_class) == before
