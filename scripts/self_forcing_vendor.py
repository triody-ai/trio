"""Self-Forcing made by trio and by the vendor's loop from the same noise, and how far apart they are.

    python scripts/self_forcing_vendor.py trio --out trio_engine.pt [--blocks 7] [--seeds 0 1]
    python scripts/self_forcing_vendor.py vendor --repo <Self-Forcing checkout> --given trio_engine.pt --out vendor.pt
    python scripts/self_forcing_vendor.py compare trio_engine.pt vendor.pt

`trio` runs the engine with a session a seed, side by side, and writes down each block's noises (what its four
steps start from and add back), its latents, the prompt's hidden states and the frames.  `vendor` runs the
checkout's `CausalInferencePipeline` a session at a time from those noises (its `randn_like` handed them in
turn), with its own text encoder and VAE, and writes down the same.  `compare` says, a block at a time, how far
the latents are apart, and the frames.  Both are bf16 by default: they are not bit for bit, and a block further
apart than the vendor is from itself, or far from its neighbours, is what says something is wrong.

The vendor's code runs on what this container has: its flash-attn 2 is built for another torch, so it is hidden,
and FlashAttention-3 (trio's build) is handed to it as `flash_attn_interface` (the vendor asks for FA3 only on a
device it calls an H100), or with `--attention sdpa` torch's attention in place of its kernels.  `--timed` times
its blocks as its `profile` does, on a second run.

How far two bf16 runs of an autoregressive video drift apart says little by itself: a difference in the last bit
of a block grows over the blocks after it.  So the floor is the vendor against itself (`--attention fa3` and
`sdpa`), and the code is held to it in float32 (`--dtype float32` both, trio with TRIO_REFERENCE_KERNELS=1 and
the vendor with sdpa, TF32 off), where the first block agrees to rounding and the blocks after it drift as any
difference does.  A video smaller than the model's (`--height`, `--width`) is the same check with the same weights.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import os
import re
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

PROMPTS = [
    "A stylish woman walks down a Tokyo street filled with warm glowing neon and animated city signage. She wears "
    "a black leather jacket, a long red dress, and black boots, and carries a black purse.",
    "A litter of golden retriever puppies playing in the snow. Their heads pop out of the snow, covered in snow.",
    "A drone flies over a rocky coastline at sunset, waves breaking white against the cliffs below.",
    "Close up of an old man's face as he laughs, wrinkles deepening, warm window light from the side.",
]


def trio(a) -> None:
    from trio_engine import pipeline
    from trio_engine.assembly import memory
    from trio_engine.engine import Engine, chunk_for
    from trio_engine.models import self_forcing as sf
    from trio_engine.recipe import START

    if a.timed:
        import logging

        logging.basicConfig(format="%(message)s")
        logging.getLogger("trio").setLevel(logging.INFO)
    dtype = getattr(torch, a.dtype)
    shape = dict(height=a.height, width=a.width)
    enc = sf.TextEncoder(a.base, dtype)
    gen = sf.Generator(a.model, a.base, dtype, **shape)
    dec = sf.VideoDecoder(a.base, dtype, own_worker=a.beside, **shape)
    e = Engine(START, a.device, memory(a.memory), chunk_bytes=chunk_for([gen]), overlap=a.overlap)
    for s in (enc, gen, dec):
        e.add(s)
    text, made = {}, {}
    encode, generate = enc.step, gen.step

    def encoding(steps):
        out = encode(steps)
        ppc = enc.view.shape[1]
        for r in steps:
            text[r.session] = enc.view[r.emit[0] // ppc, r.emit[0] % ppc].cpu()
        return out

    def generating(steps):
        out = generate(steps)
        lp = gen.latents.shape[1]
        for r in steps:
            p = r.emit[0]
            made[r.session, r.start] = (gen._noise(r).cpu(), gen.latents[p // lp, p % lp].cpu())
        return out

    took: dict[str, list] = {}

    def timed(name, step):
        def run(steps):
            t = time.perf_counter()
            if a.profile and len(took.get(name, ())) == a.profile:
                from trio_engine.worker import profiled

                out = profiled(
                    types.SimpleNamespace(step=step, manifest=types.SimpleNamespace(name=name)), steps, gen.device
                )
            else:
                out = step(steps)
            if a.timed:
                torch.cuda.current_stream().synchronize()
                took.setdefault(name, []).append((sum(1 for r in steps if r.elements), time.perf_counter() - t))
            return out

        return run

    if a.cudnn:
        torch.backends.cudnn.benchmark = True
    enc.step, gen.step, dec.step = (
        timed("encoder", encoding),
        timed("generator", generating),
        timed("decoder", dec.step),
    )
    words = sf.Prompts(a.base)
    events, asked = [], {}
    for seed, prompt in zip(a.seeds, PROMPTS):
        session = e.open(
            pipeline.self_forcing(),
            {"generator": ("tokens", [0])},
            {"generator": {"max_new": a.blocks, "seed": seed}},
            inputs={"prompt": [(("tokens", words(prompt)), 1)]},
            on_event=events.append,
        )
        asked[session] = (seed, prompt)
    start = time.perf_counter()
    while e.step():
        pass
    print(f"trio: {len(asked)} sessions of {a.blocks} blocks in {time.perf_counter() - start:.1f} s")
    for ev in events:
        if ev.kind == "failed":
            print(f"session {ev.session} failed: {ev}")
    for name, steps in took.items():
        ms = [f"{rows}x{t * 1e3:.0f}" for rows, t in steps]
        print(f"{name}: {len(steps)} steps, rows x ms: {' '.join(ms)}")
    out = []
    for session, (seed, prompt) in asked.items():
        frames = [
            ev.data for ev in events if ev.kind == "output" and ev.session == session and ev.stream.endswith("frames")
        ]
        H, W = a.height, a.width
        out.append(
            {
                "seed": seed,
                "prompt": prompt,
                "text": text[session],
                "noise": torch.stack([made[session, k][0] for k in range(a.blocks)]),
                "latents": torch.stack([made[session, k][1] for k in range(a.blocks)]),
                "frames": torch.from_numpy(np.frombuffer(b"".join(frames), np.uint8).reshape(-1, H, W, 3).copy()),
            }
        )
    torch.save(out, a.out)


def vendor(a) -> None:
    repo = Path(a.repo).resolve()
    a.given, a.out = a.given.resolve(), a.out.resolve()
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    wan = repo / "wan_models" / "Wan2.1-T2V-1.3B"
    if not wan.exists():
        from huggingface_hub import snapshot_download

        wan.parent.mkdir(exist_ok=True)
        wan.symlink_to(snapshot_download("Wan-AI/Wan2.1-T2V-1.3B"))
    sys.modules["flash_attn"] = None  # built for another torch: importing it fails other than as missing
    if a.attention == "fa3":
        from trio_engine.kernels.flash import fa3

        fa = fa3()
        shim = types.ModuleType("flash_attn_interface")

        def varlen(*args, **kw):
            o = fa.flash_attn_varlen_func(*args, **kw)
            return o if isinstance(o, tuple) else (o,)

        shim.flash_attn_varlen_func = varlen
        sys.modules["flash_attn_interface"] = shim
    import wan.modules.attention as attention
    import wan.modules.causal_model as causal_model
    import wan.modules.model as model

    attention.FLASH_ATTN_3_AVAILABLE = a.attention == "fa3"
    if a.attention == "sdpa":
        # Torch's, in the dtype it is given: the vendor's own fallback computes in bf16 whatever it is given.
        def sdpa(q, k, v, q_lens=None, k_lens=None, **_):
            assert q_lens is None and k_lens is None
            o = torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            )
            return o.transpose(1, 2)

        causal_model.attention = model.flash_attention = sdpa
    from omegaconf import OmegaConf

    spec = importlib.util.spec_from_file_location("causal_inference", repo / "pipeline" / "causal_inference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = OmegaConf.merge(OmegaConf.load("configs/default_config.yaml"), OmegaConf.load(a.config))
    given = torch.load(a.given)
    blocks = len(given[0]["noise"])
    if blocks > 7:  # the vendor's cache holds 21 frames; past them it slides only when told its window
        config.model_kwargs.local_attn_size = 21
    torch.set_grad_enabled(False)
    pipe = module.CausalInferencePipeline(config, device=a.device)
    # The vendor's loop and cache take a frame to be 1560 tokens, 480x832's: a frame of the size given is told.
    _, _, _, _, h, w = given[0]["noise"].shape
    pipe.frame_seq_length = h * w // 4
    for b in pipe.generator.model.blocks:
        b.self_attn.max_attention_size = 21 * pipe.frame_seq_length
    from trio_engine.models.self_forcing.transformer import checkpoint

    state = torch.load(checkpoint(a.model), map_location="cpu")
    pipe.generator.load_state_dict(state["generator_ema"])
    del state
    dtype = getattr(torch, a.dtype)
    pipe = pipe.to(dtype=dtype)
    for m in (pipe.text_encoder, pipe.generator, pipe.vae):
        m.to(a.device)

    out = []
    for g in given:
        noise = g["noise"].to(a.device, dtype)  # [blocks, steps, C, F, H, W]
        if a.our_text:  # the prompt as trio's encoder made it: the generator alone is compared
            text = {"prompt_embeds": g["text"][None].to(a.device, dtype)}
            pipe.text_encoder.forward = lambda text_prompts, text=text: text
        first = torch.cat([n[0].transpose(0, 1) for n in noise])[None]  # [1, frames, C, H, W]
        later = [n[i].transpose(0, 1) for n in noise for i in range(1, noise.shape[1])]

        def run(profile=False):
            queue = list(later)
            randn_like = torch.randn_like

            def given_noise(x, *args, **kw):
                n = queue.pop(0)
                assert n.shape == x.shape, (n.shape, x.shape)
                return n.to(x)

            torch.randn_like = given_noise
            printed = io.StringIO()
            try:
                with contextlib.redirect_stdout(printed):
                    video, latents = pipe.inference(first, [g["prompt"]], return_latents=True, profile=profile)
            finally:
                torch.randn_like = randn_like
            assert not queue
            return video, latents, printed.getvalue()

        video, latents, _ = run()
        record = {
            "seed": g["seed"],
            "prompt": g["prompt"],
            "text": pipe.text_encoder([g["prompt"]])["prompt_embeds"][0].cpu(),
            # [1, frames, C, H, W] -> [blocks, C, 3, H, W], as trio's pages are
            "latents": latents[0].unflatten(0, (blocks, -1)).transpose(1, 2).cpu(),
            # as the vendor's inference.py writes its mp4: [0, 1] times 255, cut to bytes
            "frames": (255.0 * video[0].permute(0, 2, 3, 1)).to(torch.uint8).cpu(),
        }
        if a.timed:
            _, _, printed = run(profile=True)
            record["block_ms"] = [float(m) for m in re.findall(r"Block \d+ generation time: ([\d.]+) ms", printed)]
            record["vae_ms"] = float(re.search(r"VAE decoding time: ([\d.]+) ms", printed)[1])
            print(f"vendor: blocks {record['block_ms']} ms, VAE {record['vae_ms']:.0f} ms for the video")
        out.append(record)
    torch.save(out, a.out)


def compare(a) -> None:
    ours, theirs = torch.load(a.ours), torch.load(a.theirs)
    for o, t in zip(ours, theirs, strict=True):
        print(f"seed {o['seed']}: {o['prompt'][:60]}...")
        x, y = o["text"].float(), t["text"].float()
        print(f"  prompt's hidden states: rel {((x - y).norm() / y.norm()).item():.2e}")
        print("  block  latents rel   max abs   frames mean |d|  PSNR dB")
        frames = [0] + list(np.cumsum([9] + [12] * (len(o["latents"]) - 1)))
        for k, (x, y) in enumerate(zip(o["latents"].float(), t["latents"].float())):
            f, g = (z[frames[k] : frames[k + 1]].float() for z in (o["frames"], t["frames"]))
            mse = ((f - g) ** 2).mean().item()
            psnr = float("inf") if mse == 0 else 10 * np.log10(255**2 / mse)
            rel = ((x - y).norm() / y.norm()).item()
            print(
                f"  {k:5d}  {rel:11.2e}  {(x - y).abs().max().item():8.3f}  {(f - g).abs().mean().item():15.3f}  {psnr:7.2f}"
            )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="what", required=True)
    c = sub.add_parser("trio")
    c.add_argument("--model", default="gdhe17/Self-Forcing")
    c.add_argument("--base", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    c.add_argument("--blocks", type=int, default=7)
    c.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    c.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    c.add_argument("--device", default="cuda")
    c.add_argument("--memory", default="0.9", help="the arena: a share of the device, or bytes (24G)")
    c.add_argument("--height", type=int, default=480)
    c.add_argument("--width", type=int, default=832)
    c.add_argument("--timed", action="store_true", help="each step's time, its stream waited on")
    c.add_argument("--overlap", action="store_true", help="the steppers on workers, as a server runs them")
    c.add_argument("--beside", action="store_true", help="the decoder on a worker of its own beside the generator's")
    c.add_argument("--profile", type=int, default=0, help="each stepper's step of this number, kernel by kernel")
    c.add_argument("--cudnn", action="store_true", help="cuDNN's convolutions benchmarked")
    c.add_argument("--out", type=Path, required=True)
    v = sub.add_parser("vendor")
    v.add_argument("--repo", required=True)
    v.add_argument("--model", default="gdhe17/Self-Forcing")
    v.add_argument("--config", default="configs/self_forcing_dmd.yaml")
    v.add_argument("--given", type=Path, required=True)
    v.add_argument("--attention", default="fa3", choices=["fa3", "sdpa"])
    v.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    v.add_argument("--device", default="cuda")
    v.add_argument("--our-text", action="store_true", help="the prompt's hidden states trio's encoder made")
    v.add_argument("--timed", action="store_true")
    v.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("compare")
    m.add_argument("ours", type=Path)
    m.add_argument("theirs", type=Path)
    a = p.parse_args()
    if getattr(a, "dtype", None) == "float32":
        # cuDNN's convolutions (the patch embedding's, the VAE's) are TF32 unless told: 1.6% apart at the first
        # block where float32 is 1e-4.
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    {"trio": trio, "vendor": vendor, "compare": compare}[a.what](a)


if __name__ == "__main__":
    main()
