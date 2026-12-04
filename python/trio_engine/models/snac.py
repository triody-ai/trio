"""SNAC codec decoding for Orpheus-style speech models.

Orpheus emits seven codec tokens per 85 ms frame.  Two window steppers turn
the LLM's token stream into audio: `OrpheusCodes` keeps only audio tokens,
`Snac` decodes a window of frames and emits the one that now has a frame
of right context.  Both are stateless; the scheduler re-sends lookback.
"""

from __future__ import annotations

from collections import defaultdict

import torch

from ..arena import Run, weight_bytes
from ..stepper import Binding, Manifest, Stepper

AUDIO_BASE = 128266
CODEBOOK = 4096
FRAME_TOKENS = 7
FRAME_SAMPLES = 2048
SAMPLE_RATE = 24000
START, END_OF_TEXT, END_OF_PROMPT, END_OF_SPEECH = 128259, 128009, 128260, 128258


def adopt(module: torch.nn.Module, arena) -> Run:
    """Move a module's parameters and buffers into one pinned run of the arena, straight from wherever they are."""
    tensors = list(module.parameters()) + list(module.buffers())
    run = arena.reserve(weight_bytes([(tuple(t.shape), t.dtype) for t in tensors]))
    for t in tensors:
        home = run.tensor(tuple(t.shape), t.dtype)
        home.copy_(t.data)
        t.data = home
    return run


def orpheus_prompt(tokenizer, text: str, voice: str = "tara") -> list[int]:
    return [START, *tokenizer.encode(f"{voice}: {text}", special=True), END_OF_TEXT, END_OF_PROMPT]


ORPHEUS_SAMPLING = {
    "temperature": 0.6,
    "top_p": 0.8,
    "repetition_penalty": 1.3,
    "max_new": 1200,
    "eos": [END_OF_SPEECH],
}


class OrpheusCodes(Stepper):
    """Pass audio tokens through, drop everything else."""

    manifest = Manifest(name="filter", stride=1, max_num_batched_tokens=4096, max_batch_size=256)

    def bind(self, b: Binding) -> None:
        pass

    def step(self, steps: list) -> list:
        outs = []
        for r in steps:
            kept = [
                t for _, _, (_, v) in r.elements for t in v if AUDIO_BASE <= t < AUDIO_BASE + FRAME_TOKENS * CODEBOOK
            ]
            outs.append([(("tokens", [t]), 1) for t in kept])
        return outs


class Snac(Stepper):
    """Decode frames of seven codes to 24 kHz PCM16, a frame a step with three frames before it."""

    manifest = Manifest(
        name="snac", stride=FRAME_TOKENS, lookback=3 * FRAME_TOKENS, max_num_batched_tokens=4096, max_batch_size=64
    )

    def __init__(self, repo: str = "hubertsiuzdak/snac_24khz"):
        self.repo = repo

    def bind(self, b: Binding) -> None:
        from snac import SNAC

        self.model = SNAC.from_pretrained(self.repo).eval()
        self.run = adopt(self.model, b.arena)
        self.device = b.device

    @torch.inference_mode()
    def step(self, steps: list) -> list:
        outs: list = [[] for _ in steps]
        groups: dict[int, list[tuple[int, list[int]]]] = defaultdict(list)
        for i, r in enumerate(steps):
            codes = [t - AUDIO_BASE - (pos % FRAME_TOKENS) * CODEBOOK for pos, _, (_, v) in r.elements for t in v]
            frames = len(codes) // FRAME_TOKENS
            if frames:
                groups[frames].append((i, codes[: frames * FRAME_TOKENS]))
        for frames, items in groups.items():
            c = torch.tensor([codes for _, codes in items], device=self.device).view(len(items), frames, FRAME_TOKENS)
            layers = [
                c[:, :, 0],
                c[:, :, [1, 4]].reshape(len(items), -1),
                c[:, :, [2, 3, 5, 6]].reshape(len(items), -1),
            ]
            audio = self.model.decode(layers)[:, 0]
            for (i, _), wave in zip(items, audio):
                pieces = []
                # A new frame gives the previous one its right context: emit that one.
                if frames >= 2 and steps[i].fresh:
                    pieces.append(wave[(frames - 2) * FRAME_SAMPLES : (frames - 1) * FRAME_SAMPLES])
                if steps[i].last:
                    pieces.append(wave[(frames - 1) * FRAME_SAMPLES :])
                if pieces:
                    pcm = (torch.cat(pieces).clamp(-1, 1) * 32767).to(torch.int16).cpu()
                    outs[i] = [(("bytes", pcm.numpy().tobytes()), pcm.numel())]
        return outs
