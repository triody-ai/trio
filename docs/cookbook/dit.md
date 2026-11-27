# DiT

DiT-XL/2 is a class-conditional diffusion transformer. It takes an
ImageNet class and returns a picture, decoded by the Stable Diffusion VAE.
In cesium a denoising step is scheduled like any other step, so the
scheduler batches the steps of many pictures together, and the VAE decodes
each picture when its last step is done.

A session is one picture. This pipeline is here as the smallest diffusion
pipeline, not as a product: the prompt is a class number, not text.

| | |
|---|---|
| Pipeline | `dit` |
| Checkpoint | `facebook/DiT-XL-2-256`, converted with `cesium convert-dit` |
| Endpoint | `/v1/images/generations` |
| Extra | `dit` (diffusers) |
| Measured on | one A40 |

## What you need

- **A GPU.** On an A40, DiT-XL/2 renders a 256×256 picture in 0.8 s.
  Other cards were not measured.
- **The `dit` extra.** The VAE is the `diffusers` class:

    ```bash
    pip install 'cesium-engine[dit]'
    ```

- **The converted checkpoint.** `facebook/DiT-XL-2-256` ships pickled
  weights, which cesium does not load. If you ask `cesium serve` to serve
  it, it prints the two commands that fix this. Write the weights once in
  the safetensors layout cesium loads:

    ```bash
    cesium convert-dit --out ./dit-xl-2-256                         # facebook/DiT-XL-2-256 by default
    cesium convert-dit facebook/DiT-XL-2-512 --out ./dit-xl-2-512   # another repository
    ```

## Serve it

Serve the directory that `convert-dit` wrote:

```bash
cesium serve ./dit-xl-2-256
```

Two flags set how every picture is made:

| Flag | Default | |
|---|---|---|
| `--steps` | 50 | Denoising steps of every picture. |
| `--guidance` | 4.0 | Classifier-free guidance scale. |

```bash
cesium serve ./dit-xl-2-256 --steps 25 --guidance 3.0
```

## Use it

**In the browser.** In the [playground](../get_started/playground.md),
enter a class number (207 is a golden retriever) and the picture appears.

**With curl.** The picture comes back as a PNG in base64:

```bash
curl -s http://localhost:8000/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"prompt": "207", "seed": 0}' | python -c 'import sys, json, base64; sys.stdout.buffer.write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))' > dog.png
```

**From Python.** `examples/image.py` makes the same request and writes the
file:

```bash
python examples/image.py 207 --out dog.png --url http://localhost:8000
```

With OpenAI's client:

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
made = client.images.generate(model=client.models.list().data[0].id, prompt="207", n=4)
for i, image in enumerate(made.data):
    open(f"dog-{i}.png", "wb").write(base64.b64decode(image.b64_json))
```

## Request parameters

The fields are those of
[`/v1/images/generations`](../serving/api.md#v1imagesgenerations):
`prompt`, `n` and `seed`. For this model:

| Field | |
|---|---|
| `prompt` | A class index from 0 to 999, as a number or as a string holding one. |
| `n` | The `n` pictures of a request are denoised together. |
| `seed` | Picture `i` of the request uses `seed + i`. |

The size is fixed by the checkpoint (256×256 for DiT-XL-2-256). The steps
and the guidance scale are set when the server starts, not per request.

## How many sessions

No capacity has been recorded for DiT. The `image` workload asks for each
picture within five seconds of its request. Measure your card with it:

```bash
cesium bench dit --url http://localhost:8000   # against the server you started
cesium bench dit ./dit-xl-2-256                # or a server of its own: stop yours first
```

Name the directory. `cesium bench dit` alone starts a server of
`facebook/DiT-XL-2-256` as published, which does not load.

## Limits

- The prompt is a class index. Text is refused with a 400.
- Pictures come back in base64 only. There is no `url` response format,
  and `size` is ignored.
- `facebook/DiT-XL-2-256` served directly, without `convert-dit`, is not
  recognized.
