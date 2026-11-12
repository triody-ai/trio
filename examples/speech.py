"""Text to speech, with OpenAI's client: the audio is written to --out as it is made.

    pip install 'cesium-engine[tts]' openai
    cesium serve unsloth/orpheus-3b-0.1-ft
    python examples/speech.py "The lighthouse keeper found a bottle on the rocks." --voice tara
"""

import argparse

from openai import OpenAI

p = argparse.ArgumentParser()
p.add_argument("text", nargs="?", default="The lighthouse keeper found a bottle on the rocks, and in it a letter.")
p.add_argument("--url", default="http://localhost:8000")
p.add_argument("--voice", default="tara")
p.add_argument("--out", default="speech.wav")
a = p.parse_args()

client = OpenAI(base_url=f"{a.url}/v1", api_key="none")
model = client.models.list().data[0].id
with client.audio.speech.with_streaming_response.create(model=model, voice=a.voice, input=a.text, response_format="wav") as r:
    r.stream_to_file(a.out)
print(a.out)
