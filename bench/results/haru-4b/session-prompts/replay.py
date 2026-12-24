"""Vary the initial Haru session.update by call index. Keep the standard wire and timers."""

import base64
import contextvars
import hashlib
import json
import sys
from pathlib import Path

from trio_engine.bench import caller

manifest = json.loads(Path(__file__).with_name("manifest.json").read_text())
index = contextvars.ContextVar("call_index")
original_dial = caller.dial
original_hello = caller.Haru.hello


def prepare(root):
    import soundfile as sf
    from scipy.signal import resample_poly

    Path("voices").mkdir(exist_ok=True)
    for i, row in enumerate(manifest):
        src, rate = sf.read(root / row["source"], frames=48000)
        if rate != 16000 or src.shape != (48000,):
            raise ValueError(row["source"])
        wav = Path(f"voices/{i}.wav")
        sf.write(wav, resample_poly(src, 3, 2), 24000, subtype="PCM_16")
        if hashlib.sha256(wav.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"reference mismatch for {wav}")


async def dial(plan, wire, packets, i, c, out):
    index.set(i)
    return await original_dial(plan, wire, packets, i, c, out)


def hello(self, voice, persona):
    i = index.get()
    msg = caller.loads(original_hello(self, voice, manifest[i]["persona"])[0])
    ref = base64.b64encode(Path(f"voices/{i}.wav").read_bytes()).decode()
    msg["session"]["ref_audio"] = "data:audio/wav;base64," + ref
    return [caller.dumps(msg)]


if __name__ in ("__main__", "__mp_main__"):
    caller.dial = dial
    caller.Haru.hello = hello

if __name__ == "__main__":
    if sys.argv[1:2] == ["--prepare"]:
        prepare(Path(sys.argv[2]))
    else:
        caller.main()
