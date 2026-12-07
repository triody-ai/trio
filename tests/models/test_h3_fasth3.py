"""FastH3, the four-step student of MiniMax-H3, and its video sparse attention."""

from pathlib import Path

import pytest
import torch

from support.h3 import LAYER, MB, TRANSFORMER, canvas, reference_hidden, tokens
from support.vsa import fastvideo_vsa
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

#: FastH3's rungs, on the 1000-step training clock over 1000: the positions it was distilled to step between.
RUNGS = (0.999, 0.749, 0.5, 0.25, 0.0)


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


def test_a_bundle_names_its_rungs_and_what_it_cannot_be_is_refused(h3_checkpoint, h3_fasth3):
    """The rungs come from the manifest, and how a variant attends: dense, or VSA with 90% of the video's tiles
    skipped.  VSA in tiles other than trio's, a VSA adapter that sets no gates, a variant the bundle lacks, and a
    student put on ref2va's transformer are refused."""
    root, _ = h3_checkpoint
    bundle, _ = h3_fasth3
    a = h3.Student.load(bundle)
    assert a.positions == RUNGS and a.adapter == bundle / "dense-datafree" / "adapter_model.safetensors"
    assert a.sparsity is None and h3.Student.load(bundle, "vsa-datafree").sparsity == 0.9
    with pytest.raises(ValueError, match="64-row tiles"):
        h3.Student.load(bundle, "vsa-tile256")
    with pytest.raises(ValueError, match="compression gates"):
        Engine(START, "cpu", memory=64 * MB).add(
            h3.H3(str(root), canvas(root), dtype=torch.float32, student=h3.Student.load(bundle, "vsa-datafree"))
        )
    with pytest.raises(ValueError, match="variants"):
        h3.Student.load(bundle, "dense")
    with pytest.raises(ValueError, match="t2va transformer"):
        h3.H3(str(root), canvas(root), weights=h3.REF2VA_WEIGHTS, student=a)


def test_the_adapter_is_fused_into_the_weights_as_its_format_says(h3_checkpoint, h3_fasth3):
    """`loader.adapt` over the checkpoint's weights: every one is the checkpoint's with its edits, by the format's
    rule, and the others as they were."""
    from diffusers import MiniMaxH3Transformer3DModel

    from trio_engine.group import Group
    from trio_engine.models import loader

    root, _ = h3_checkpoint
    bundle, fused = h3_fasth3
    weights = MiniMaxH3Transformer3DModel.from_pretrained(root / "transformer").state_dict()
    weights = {name: w.clone() for name, w in weights.items()}
    loader.adapt(bundle / "dense-datafree" / "adapter_model.safetensors", weights, Group())
    for name, want in fused.items():
        torch.testing.assert_close(weights[name], want, rtol=0, atol=0, msg=name)


def test_the_students_own_weights_are_read_in_place_of_the_teachers(h3_checkpoint, h3_fasth3, tmp_path):
    """With `whole`, the student's transformer is read as it is, and the adapter not applied over it: its forward
    is diffusers' on the student's weights."""
    from diffusers import MiniMaxH3Transformer3DModel

    root, _ = h3_checkpoint
    bundle, fused = h3_fasth3
    c = canvas(root)
    reference = MiniMaxH3Transformer3DModel.from_pretrained(root / "transformer").eval()
    reference.load_state_dict({k: v.round(decimals=2) for k, v in fused.items()})  # unlike the teacher plus the edits
    reference.save_pretrained(tmp_path / "transformer")
    model = h3.H3(str(root), c, dtype=torch.float32, student=h3.Student.load(bundle, whole=tmp_path))
    Engine(START, "cpu", memory=64 * MB).add(model)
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


def test_fasth3_denoising_matches_diffusers_step_for_step(h3_checkpoint, h3_fasth3):
    """FastH3 in one engine against diffusers' t2va blocks given the fused weights and the rungs for its schedulers:
    four forwards, the same noise, layout and Euler steps."""
    from diffusers import MiniMaxH3Scheduler, MiniMaxH3Transformer3DModel

    class Rungs(MiniMaxH3Scheduler):
        def set_timesteps(self, num_inference_steps=None, device=None, sigmas=None):
            u, shift = torch.tensor(RUNGS), self.config.shift
            super().set_timesteps(device=device, sigmas=shift * u / (1 + (shift - 1) * u))

    root, text_model = h3_checkpoint
    bundle, fused = h3_fasth3
    c = canvas(root)
    engine = Engine(START, "cpu", memory=64 * MB)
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


def test_fp8_gemms_stay_near_their_weights_and_off_are_the_weights_themselves(h3_checkpoint, h3_fasth3):
    """`fp8`: the blocks' GEMMs in float8 a row scaled at a time, near the full-precision ones; with it off, the
    same model gives exactly what one bound without it does."""
    from trio_engine.group import Group
    from trio_engine.kernels.reference import fp8_linear, quantize_rows

    g = torch.Generator().manual_seed(0)
    x, w = torch.randn(37, 64, generator=g), torch.randn(48, 64, generator=g)
    q, scale = quantize_rows(w)
    assert q.dtype == torch.float8_e4m3fn and scale.shape == (48, 1)
    exact = x @ w.T
    assert ((fp8_linear(x, q, scale) - exact).norm() / exact.norm()).item() < 0.06
    from trio_engine.kernels.reference import mx_blocked, quantize_mx

    q, scale = quantize_mx(w)  # MX: a power of two a block of 32, as many of them blocked for cuBLAS
    assert scale.dtype == torch.float8_e8m0fnu and scale.shape == (48, 2) and mx_blocked(scale).numel() == 128 * 4
    assert ((fp8_linear(x, q, scale) - exact).norm() / exact.norm()).item() < 0.06

    root, _ = h3_checkpoint
    bundle, _ = h3_fasth3
    c = canvas(root)
    plain, eight = (
        h3.H3(str(root), c, dtype=torch.float32, student=h3.Student.load(bundle), fp8=f) for f in (False, True)
    )
    for t in (plain, eight):
        Engine(START, "cpu", memory=64 * MB).add(t)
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
        for a, b, full in zip(eight.forward(*args), unfused, want):
            assert torch.equal(a, b) and ((a - full).norm() / full.norm()).item() < 0.1
    # NVFP4 for the MLP: its inputs written so, ff1's weight scale applied by the SwiGLU, ff2's by the residual add.
    four = h3.H3(str(root), c, dtype=torch.float32, student=h3.Student.load(bundle), fp8=True, fp4=True)
    Engine(START, "cpu", memory=64 * MB).add(four)
    assert set(four.w4) == {f"{i}.{n}" for i in range(four.cfg.layers) for n in ("ff1", "ff2")}
    with torch.inference_mode():
        for a, b in zip(four.forward(*args), want):
            assert ((a - b).norm() / b.norm()).item() < 0.3


def vsa_args(t: h3.H3, c: h3.Canvas) -> tuple:
    g = torch.Generator().manual_seed(4)
    return (
        torch.randn(9, t.cfg.text_dim, generator=g),
        torch.randn(c.video_rows, c.row_width, generator=g),
        torch.randn(c.audio_rows, c.audio_channels, generator=g),
        torch.tensor([0.3, 0.5]),
    )


def test_a_vsa_student_attends_as_fastvideo_s_backend(h3_checkpoint, h3_fasth3, tmp_path, monkeypatch):
    """A VSA student's forward, its rows in tiles from the embedding to the output heads, against the same weights
    on the rows as packed with every block's attention FastVideo's backend (`test_vsa.fastvideo_vsa`), gates and
    all: a 128x256 canvas, 37 x 4 x 8 patches, 20 video tiles of which a video query keeps 2."""
    from trio_engine.group import Group
    from trio_engine.kernels import reference

    root, _ = h3_checkpoint
    bundle, fused = h3_fasth3
    c = canvas(root, height=128, width=256)
    t = h3.H3(
        str(root),
        c,
        dtype=torch.float32,
        student=h3.Student.load(bundle, "vsa-datafree", whole=vsa_student(root, fused, tmp_path)),
    )
    Engine(START, "cpu", memory=64 * MB).add(t)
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
        slots = idx.shape[2]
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


def test_a_vsa_student_on_the_native_kernel_s_slots_is_the_same(h3_checkpoint, h3_fasth3, tmp_path, monkeypatch):
    """With the native fine pass (`kernels.native`, its kernel here its contract in torch), a VSA student's forward
    is the one on trio's own: q, k and v into 64-row slots, the means from them, every query tile's key tiles a
    list, the output back where the rows are, gate and all."""
    from trio_engine.group import Group
    from trio_engine.kernels import native

    root, _ = h3_checkpoint
    bundle, fused = h3_fasth3
    c = canvas(root, height=128, width=256)
    student = h3.Student.load(bundle, "vsa-datafree", whole=vsa_student(root, fused, tmp_path))
    own = h3.H3(str(root), c, dtype=torch.float32, student=student)
    Engine(START, "cpu", memory=64 * MB).add(own)
    monkeypatch.setattr(native, "available", lambda device: True)
    monkeypatch.setattr(native, "module", lambda: NativeVSA)
    slots = h3.H3(str(root), c, dtype=torch.float32, student=student)
    Engine(START, "cpu", memory=64 * MB).add(slots)
    assert slots.native
    args = vsa_args(own, c)
    with torch.inference_mode():
        want = own.forward(*args, own.ready(h3.Layout.t2va(9, c, Group())))
        layout = slots.ready(h3.Layout.t2va(9, c, Group()))
        assert layout.tiled.padded.slots % 2 == 0
        got = slots.forward(*args, layout)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)


def test_a_vsa_student_keeping_every_tile_without_gates_is_the_dense_one(h3_checkpoint, h3_fasth3, tmp_path):
    """Sparsity 0 and zero gates: the rows in tiles and back, every tile kept, nothing compressed, is the dense
    student's forward."""
    from dataclasses import replace

    from trio_engine.group import Group

    root, _ = h3_checkpoint
    bundle, fused = h3_fasth3
    c = canvas(root, height=128, width=256)
    sparse = replace(
        h3.Student.load(bundle, "vsa-datafree", whole=vsa_student(root, fused, tmp_path, gate=0.0)), sparsity=0.0
    )
    dense, tiled = (h3.H3(str(root), c, dtype=torch.float32, student=s) for s in (h3.Student.load(bundle), sparse))
    for t in (dense, tiled):
        Engine(START, "cpu", memory=64 * MB).add(t)
    args = vsa_args(dense, c)
    with torch.inference_mode():
        want = dense.forward(*args, dense.ready(h3.Layout.t2va(9, c, Group())))
        got = tiled.forward(*args, tiled.ready(h3.Layout.t2va(9, c, Group())))
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)
