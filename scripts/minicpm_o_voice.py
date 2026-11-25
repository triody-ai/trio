"""MiniCPM-o 4.5's own voice over a turn of codes: what it was given and what it made, stage by stage.

The vendor's `stepaudio2.Token2wav` (codes to a waveform: a flow-matching model and a HiFT vocoder), driven as
the checkpoint's duplex loop drives it (`_generate_waveform_from_tokens`): a turn begins with three codes of
silence; a unit's codes are added as they are said, and 25 are spoken at a time with three more looked ahead at;
a turn's first unit is spoken whatever its length; its last flushes what is left.  The turn here is the
reference voice's own codes, which are speech, cut into units as a turn is: a short one, whole ones, a short
last one.

What is written down, for cesium's own to be held to:

  voice    the reference as the flow reads it: its codes, its speaker's embedding, its mel
  noise    the flow's noise, which is drawn once when the model is made
  chunks   of every call of `stream`: the codes, the encoder's mu, the mel; what the vocoder was given and
           what it drew (a phase, and noise), its speech and its source; and the waveform handed over

    python scripts/minicpm_o_voice.py --model <snapshot> --out voice.pt

It runs where the vendor's code does: `minicpmo-utils==1.0.6` and what its `stepaudio2` imports.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

CHUNK, AHEAD, SILENCE = 25, 3, 4218


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True, help="the checkpoint's directory")
    p.add_argument("--voice", help="reference audio, a wav; the checkpoint's assets/HT_ref_audio.wav unless said")
    p.add_argument("--units", default="13-25-25-25-25-12", help="codes each unit of the turn says: N-N-N")
    p.add_argument("--steps", type=int, default=10, help="the flow's steps: the checkpoint's own is 10")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    from stepaudio2 import Token2wav

    # A card rounds a convolution's operands to eleven bits unless told not to (TF32).  The vocoder reads a pitch
    # off its convolutions and sums it into a phase, so a turn recorded that way is a different wave of the
    # same sound on any other device: what is written down here is to be matched anywhere.
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False

    voice = a.voice or str(Path(a.model) / "assets" / "HT_ref_audio.wav")
    t2w = Token2wav(str(Path(a.model) / "assets" / "token2wav"), n_timesteps=a.steps)
    t2w.stream_cache, t2w.hift_cache_dict = t2w.set_stream_cache(voice)
    tokens, _, spk, mel, _ = t2w.cache
    units = [int(n) for n in a.units.split("-")]
    said = tokens[0].tolist()
    assert sum(units) <= len(said), f"the voice is {len(said)} codes, the turn {sum(units)}"

    # Every stage of a chunk, as the vendor's own modules hand it on.
    now: dict = {}
    decoder, hift = t2w.flow.decoder, t2w.hift
    forward_chunk, vocode = decoder.forward_chunk, hift.forward

    def forward_chunk_(*args, **kw):
        out = forward_chunk(*args, **kw)
        now["mu"], now["mel"] = kw["mu"].float().cpu(), out[0].float().cpu()
        return out

    def vocode_(mel_in, source_in=None, *args, **kw):
        # What the vocoder draws, in the order it draws: a phase for every harmonic, and noise.
        drawn = []
        rand, randn_like = torch.rand, torch.randn_like

        def rand_(*shape, **kw):
            drawn.append(("rand", rand(*shape, **kw)))
            return drawn[-1][1]

        def randn_like_(x, **kw):
            drawn.append(("randn_like", randn_like(x, **kw)))
            return drawn[-1][1]

        torch.rand, torch.randn_like = rand_, randn_like_
        try:
            speech, source = vocode(mel_in, source_in, *args, **kw)
        finally:
            torch.rand, torch.randn_like = rand, randn_like
        now["vocoder"] = {
            "mel": mel_in.float().cpu(),
            "source_before": source_in.float().cpu(),
            "drawn": [(name, x.float().cpu()) for name, x in drawn],
            "speech": speech.float().cpu(),
            "source": source.float().cpu(),
        }
        return speech, source

    decoder.forward_chunk, hift.forward = forward_chunk_, vocode_

    chunks, buffer, at = [], [SILENCE] * AHEAD, 0

    def stream(codes: list[int], last: bool = False) -> None:
        now.clear()
        wave = t2w.stream(codes, prompt_wav=voice, last_chunk=last, return_waveform=True)
        chunks.append({"codes": list(codes), "last": last, "wave": torch.from_numpy(wave.copy()), **now})
        print(
            f"{len(codes):3d} codes{' (last)' if last else ''} -> {now['mel'].shape[-1]} frames, {wave.shape[-1]} samples"
        )

    for k, n in enumerate(units):
        buffer += said[at : at + n]
        at += n
        if k == 0:
            # A turn's first unit is spoken whatever its length (the vendor's `force_flush`).
            while len(buffer) >= AHEAD + 5:
                take = min(CHUNK + AHEAD, len(buffer))
                stream(buffer[:take])
                buffer = buffer[min(CHUNK, take - AHEAD) :]
        else:
            while len(buffer) >= CHUNK + AHEAD:
                stream(buffer[: CHUNK + AHEAD])
                buffer = buffer[CHUNK:]
    if buffer:
        stream(buffer, last=True)

    torch.save(
        {
            "model": a.model,
            "steps": a.steps,
            "units": units,
            "voice": {"codes": tokens.cpu(), "speaker": spk.float().cpu(), "mel": mel.float().cpu()},
            "noise": decoder.rand_noise[:, :, :6000].float().cpu(),
            "chunks": chunks,
        },
        a.out,
    )
    print(f"a voice of {tokens.shape[1]} codes, {len(chunks)} chunks, {sum(len(c['wave'][0]) for c in chunks)} samples")


if __name__ == "__main__":
    main()
