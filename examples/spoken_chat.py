"""Ask an omni model a question and get the answer in text and in speech, both as they are made.

    cesium serve Qwen/Qwen3-Omni-30B-A3B-Instruct
    pip install openai
    python examples/spoken_chat.py "Tell me a short story about a lighthouse keeper." --out answer.wav

The text is printed as it is written; the speech is written to --out as it arrives, a little behind the text.
"""

import argparse
import base64
import wave

from openai import OpenAI

p = argparse.ArgumentParser()
p.add_argument("prompt", nargs="?", default="In two sentences, what is a page table?")
p.add_argument("--url", default="http://localhost:8000")
p.add_argument("--voice", help="one of the server's voices (GET /v1/models lists them); its first unless said")
p.add_argument("--out", default="answer.wav")
a = p.parse_args()

client = OpenAI(base_url=f"{a.url}/v1", api_key="none")
model = client.models.list().data[0]
stream = client.chat.completions.create(
    model=model.id,
    messages=[{"role": "user", "content": a.prompt}],
    stream=True,
    modalities=["text", "audio"],
    audio={"voice": a.voice or model.voices[0], "format": "pcm16"},
)
with wave.open(a.out, "wb") as wav:
    wav.setparams((1, 2, 24000, 0, "NONE", "NONE"))  # mono PCM16 at 24 kHz
    for chunk in stream:
        audio = chunk.choices[0].delta.audio  # its transcript, or its data: base64 PCM16
        if audio is None:
            continue
        print(audio.transcript or "", end="", flush=True)
        if audio.data:
            wav.writeframes(base64.b64decode(audio.data))
print(f"\n{a.out}")
