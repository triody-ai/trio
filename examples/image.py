"""An image from DiT, with OpenAI's client.  DiT is class-conditional: the prompt is an ImageNet class, 0 to 999.

    cesium convert-dit facebook/DiT-XL-2-256 --out dit-xl-2-256
    cesium serve dit-xl-2-256
    pip install openai
    python examples/image.py 207          # a golden retriever
"""

import argparse
import base64
from pathlib import Path

from openai import OpenAI

p = argparse.ArgumentParser()
p.add_argument("label", nargs="?", default="207", help="an ImageNet class index")
p.add_argument("--url", default="http://localhost:8000")
p.add_argument("--seed", type=int)
p.add_argument("--out", default="image.png")
a = p.parse_args()

client = OpenAI(base_url=f"{a.url}/v1", api_key="none")
made = client.images.generate(model=client.models.list().data[0].id, prompt=a.label,
                              extra_body={} if a.seed is None else {"seed": a.seed})
Path(a.out).write_bytes(base64.b64decode(made.data[0].b64_json))
print(a.out)
