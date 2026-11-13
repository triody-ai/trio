"""Chat with a model cesium serves, with OpenAI's client: the answer is printed as it is written.

    cesium serve Qwen/Qwen2.5-0.5B-Instruct
    pip install openai
    python examples/chat.py "Why is the sky blue?"
"""

import argparse

from openai import OpenAI

p = argparse.ArgumentParser()
p.add_argument("prompt", nargs="?", default="In two sentences, what is a page table?")
p.add_argument("--url", default="http://localhost:8000")
a = p.parse_args()

client = OpenAI(base_url=f"{a.url}/v1", api_key="none")  # the server asks for no key
model = client.models.list().data[0].id  # a server serves one model: ask it which
stream = client.chat.completions.create(model=model, messages=[{"role": "user", "content": a.prompt}], stream=True)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
