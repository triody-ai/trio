"""MiniCPM-o 4.5's own duplex loop over a recording: what it gave its backbone, and what it said of every second.

The checkpoint's `MiniCPMODuplex` (`prepare`, then `streaming_prefill` and `streaming_generate` a second at a
time), unchanged, on a GPU.  Its waveform is not made here (that is the vendor's package, which this does not
need); everything before it is: the audio encoder, the backbone, the speech decoder.  What is written down is
the call as trio's backbone is given one and what it should say of it:

  before, voice, after   the prompt: tokens, the reference audio as the backbone reads it [n, hidden], tokens
  heard                  the microphone as the backbone reads it, ten vectors a second [seconds, 10, hidden]
  units                  of every unit, a second's or a result's (`told`): the backbone's tokens (to the
                         `<unit>` it waits at), the speech decoder's codes (None of a unit it only listened
                         in), whether the turn ended, whether it listened

`--told 12:"It is sunny."` tells the model a task's result that came in second 12 (Realtime-Venus), as the vendor's
demo server does (`demos/model/adapter.py`): it goes in when the model says no turn of its own and no answer to
a result before it (`append_prefill`), between two seconds, as a unit of text alone (`streaming_prefill(None,
None, ["<backend>...</backend>"])`) that the backbone draws after; and until a unit ends a turn, which one that
listens does not, its answer holds the next result back.  What it was given is written down (`told`: the unit
that read it, the second it came in and its tokens), and is no part of what the backbone said.

`--greedy` takes the largest wherever the loop draws, the speech decoder's draws among them: then the call is a
function of its microphone, and scripts/minicpm_o_calls.py holds trio to it token for token.

    python scripts/minicpm_o_vendor.py --model <snapshot> --mic input.pcm --out call.pt --greedy

It runs where the vendor's code does and trio need not: the checkpoint asks for `transformers==4.51.0` (and
`accelerate`, `librosa`), and breaks on a later one.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

RATE = 16000


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True, help="the checkpoint's directory")
    p.add_argument("--mic", type=Path, required=True, help="the call's microphone: mono PCM16 at 16 kHz, no header")
    p.add_argument("--voice", help="reference audio, a wav; the checkpoint's assets/HT_ref_audio.wav unless said")
    p.add_argument("--instructions", default="Streaming Omni Conversation.")
    p.add_argument("--seconds", type=int, help="of the microphone; all of it unless said")
    p.add_argument("--frames", type=Path, nargs="*", help="what the camera shows: a picture a second, in turn")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--told", nargs="*", default=[], help="SECOND:TEXT, a task's result that came in that second")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    import librosa
    import transformers.utils
    from PIL import Image
    from transformers import AutoModel

    # The vendor's vision code imports flash-attn wherever a package of that name is installed, built for this
    # torch or not, and runs without it.
    transformers.utils.is_flash_attn_2_available = lambda: False

    dtype = getattr(torch, a.dtype)
    mic = np.frombuffer(a.mic.read_bytes(), dtype=np.int16).astype(np.float32) / 32768
    seconds = a.seconds or len(mic) // RATE
    voice, _ = librosa.load(a.voice or str(Path(a.model) / "assets" / "HT_ref_audio.wav"), sr=RATE, mono=True)

    t0 = time.perf_counter()
    model = AutoModel.from_pretrained(a.model, trust_remote_code=True, torch_dtype=dtype, init_vision=bool(a.frames))
    pictures = [Image.open(path).convert("RGB") for path in a.frames or []]
    model = model.eval().to("cuda")
    model.init_tts = lambda *args, **kw: None  # the waveform's models: the vendor's package, not needed here
    duplex = model.as_duplex()
    print(f"loaded in {time.perf_counter() - t0:.0f}s", flush=True)
    # How near each greedy draw of the speech decoder was: its two likeliest codes and their probabilities, so
    # that a code drawn otherwise elsewhere can be told a tie from a difference.
    nearest: list[tuple[int, float, int, float]] = []
    if a.greedy:
        # The speech decoder draws with this and nothing else; the backbone has a mode of its own.
        def multinomial(scores, num_samples=1, **kw):
            p, i = scores.float().topk(2, dim=-1)  # already probabilities
            nearest.append((int(i[0, 0]), float(p[0, 0]), int(i[0, 1]), float(p[0, 1])))
            return scores.argmax(dim=-1, keepdim=True)

        torch.multinomial = multinomial

    # Everything the backbone is given goes through its decoder's `feed`: a token's embedding, or vectors.
    fed: list = []
    made: dict[int, tuple] = {}
    decoder = type(duplex.decoder)
    embed_token, feed = decoder.embed_token, decoder.feed

    def embed_token_(self, token, *args, **kw):
        e = embed_token(self, token, *args, **kw)
        ids = token.reshape(-1).tolist() if torch.is_tensor(token) else [int(token)]
        made[id(e)] = (ids, e)  # the tensor is kept, so that its id stays its own
        return e

    def feed_(self, embeds, *args, **kw):
        token = made.pop(id(embeds), None)
        if token:
            fed.extend(token[0])
        else:
            fed.append(embeds.detach().float().cpu().reshape(-1, embeds.shape[-1]))
        return feed(self, embeds, *args, **kw)

    decoder.embed_token, decoder.feed = embed_token_, feed_
    codes: list[list[int]] = []
    generate_chunk = model.tts.generate_chunk

    draws: list[list] = []

    def generate_chunk_(*args, **kw):
        n = len(nearest)
        new, kv = generate_chunk(*args, **kw)
        codes.append(new.reshape(-1).tolist())
        draws.append(nearest[n:])
        return new, kv

    model.tts.generate_chunk = generate_chunk_

    duplex.prepare(prefix_system_prompt=a.instructions, ref_audio=voice)
    prompt, fed[:] = list(fed), []
    (at,) = [i for i, x in enumerate(prompt) if torch.is_tensor(x)]
    assert all(isinstance(x, int) for x in prompt[:at] + prompt[at + 1 :]), "a prompt of tokens around one voice"

    unit, unit_end = duplex.unit_token_id, duplex.tokenizer.convert_tokens_to_ids("</unit>")
    results = sorted((int(second), text) for second, text in (told.split(":", 1) for told in a.told))
    heard, seen, units, costs, told = [], [], [], [], []
    # The demo server's two generations: a turn the model says of its own accord (`fg_gen`), which a unit that
    # listens or ends the turn finishes, and its answer to a result (`resume_gen`), which only the end of a
    # turn finishes.  A result goes in when neither is open.
    talking = answering = False

    def generate(k: int, n: int, read: int) -> dict:
        """A unit's generation, after its prefill: what the backbone said is written down past the `read`
        positions of what it was given."""
        out = duplex.streaming_generate(decode_mode="greedy" if a.greedy else "sampling")
        spoken = codes[n] if len(codes) > n else None
        units.append(([*fed[read:], unit], spoken, bool(out["end_of_turn"]), bool(out["is_listen"])))
        if not out["is_listen"]:
            print(f"{k:3d} {out['text']!r} {len(spoken or [])} codes{' .' if out['end_of_turn'] else ''}", flush=True)
        return out

    for k in range(seconds):
        if results and results[0][0] <= k and not (talking or answering):
            came, text = results.pop(0)
            fed.clear()
            ids = duplex.tokenizer.encode(f"<backend>{text}</backend>", add_special_tokens=False)
            given = duplex.streaming_prefill(None, None, [f"<backend>{text}</backend>"], 1, False)
            assert given.get("success", True), f"a result before second {k}: {given}"
            assert fed[: 1 + len(ids)] == [unit, *ids], f"a result before second {k}: {fed[:4]}"
            told.append({"unit": len(units), "came": came, "ids": ids})
            out = generate(k, len(codes), 1 + len(ids))
            answering = not out["end_of_turn"]
        fed.clear()
        n = len(codes)
        t = time.perf_counter()
        shown = {"frame_list": [pictures[k % len(pictures)]]} if pictures else {}
        given = duplex.streaming_prefill(audio_waveform=mic[k * RATE : (k + 1) * RATE], **shown)
        assert given.get("success", True), f"second {k}: {given}"
        # A unit as the backbone was given it: <unit>, the frame between its two tokens if the camera showed
        # one, the second's audio, and then what the backbone said of them.
        end = max(i for i, x in enumerate(fed) if torch.is_tensor(x))
        vectors = [x for x in fed[: end + 1] if torch.is_tensor(x)]
        assert fed[0] == unit and len(vectors) == 1 + bool(pictures), f"second {k}: {fed[:6]}"
        heard.append(fed[end])
        if pictures:
            seen.append(vectors[0])
        out = generate(k, n, end + 1)
        costs.append(time.perf_counter() - t)
        assert fed[-1] == unit_end and all(isinstance(x, int) for x in fed[end + 1 :]), f"second {k}: {fed[-4:]}"
        if answering:
            answering = not out["end_of_turn"]
        else:
            talking = not (out["is_listen"] or out["end_of_turn"])
    assert not results, f"results never told: {results}"
    assert len({len(h) for h in heard}) == 1, f"seconds of {sorted({len(h) for h in heard})} vectors"
    torch.save(
        {
            "model": a.model,
            "dtype": a.dtype,
            "greedy": a.greedy,
            "instructions": a.instructions,
            "before": prompt[:at],
            "voice": prompt[at],
            "after": prompt[at + 1 :],
            "heard": torch.stack(heard),
            **({"seen": torch.stack(seen), "frames": [str(path) for path in a.frames]} if pictures else {}),
            "units": units,
            "told": told,
            "draws": draws,
            "seconds_a_unit": sorted(costs)[len(costs) // 2],
        },
        a.out,
    )
    spoke = sum(spoken is not None for _, spoken, _, _ in units)
    print(
        f"{seconds} seconds and {len(told)} results, {spoke} units spoken, {sum(end for _, _, end, _ in units)} turns ended; "
        f"a prompt of {at} + {len(prompt[at])} + {len(prompt) - at - 1}; the loop's median second took "
        f"{sorted(costs)[len(costs) // 2] * 1e3:.0f} ms"
    )


if __name__ == "__main__":
    main()
