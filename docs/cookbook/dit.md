# DiT

DiT-XL/2 is a class-conditional diffusion transformer: an ImageNet class
in, a picture out, through the Stable Diffusion VAE. In cesium a denoising
step is a step like any other, so the scheduler batches the steps of many
pictures together, and the VAE decodes each when its last step is done.

It is here as the smallest diffusion pipeline, not as a product: the
prompt is a class number, not text.

## What you need

- **A GPU.** On an A40, DiT-XL/2 renders a 256×256 picture in 0.8 s.
  Other cards were not measured.
- **`diffusers`, beside `cesium-engine`.** The VAE is its class, and no
  extra brings it yet:

    ```bash
    pip install cesium-engine diffusers
    ```

- **The checkpoint, converted.** `facebook/DiT-XL-2-256` ships pickled
  weights, and is not served as it is. Write them once as the safetensors
  layout cesium loads:

    ```bash
    cesium convert-dit --out ./dit-xl-2-256
    cesium convert-dit facebook/DiT-XL-2-512 --out ./dit-xl-2-512   # another repository
    ```

## Serve it

Serve the directory `convert-dit` wrote:

```bash
cesium serve ./dit-xl-2-256
```

`--steps` is the denoising steps of every picture (50 by default) and
`--guidance` the classifier-free guidance scale (4.0):

```bash
cesium serve ./dit-xl-2-256 --steps 25 --guidance 3.0
```

## Use it

**In the browser.** In the [playground](../get_started/playground.md), name a
class (207 is a golden retriever), and see it.

**With curl.** The picture comes back as a PNG in base64:

```bash
curl -s http://localhost:8000/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"prompt": "207", "seed": 0}' | python -c 'import sys, json, base64; sys.stdout.buffer.write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))' > dog.png
```

**From Python.** `examples/image.py` does the same and writes the file:

```bash
python examples/image.py 207 --out dog.png --url http://localhost:8000
```

Or with OpenAI's client:

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
made = client.images.generate(model=client.models.list().data[0].id, prompt="207", n=4)
for i, image in enumerate(made.data):
    open(f"dog-{i}.png", "wb").write(base64.b64decode(image.b64_json))
```

## Request parameters

For `/v1/images/generations`:

| Field | Default | |
|---|---|---|
| `prompt` | | An ImageNet class index, 0 to 999, as a number or a string of one. |
| `n` | 1 | How many pictures. They are denoised together. |
| `seed` | none | Picture `i` of the request is drawn from `seed + i`. Without one, from the server's own generator: not repeatable. |

The size is the checkpoint's (256×256 for DiT-XL-2-256). The steps and the
guidance scale are the server's, set when it starts.

## How many sessions

No capacity was recorded for DiT. The `image` workload asks for each
picture within five seconds of its request; measure your card with it:

```bash
cesium bench dit --url http://localhost:8000   # against the server you started
cesium bench dit ./dit-xl-2-256                # or one of its own: stop yours first
```

Name the directory: `cesium bench dit` alone starts a server of
`facebook/DiT-XL-2-256` as it is, which does not load.

## Limits

- The prompt is a class index. Text is refused with a 400.
- Pictures come back in base64 only; there is no `url` response format,
  and `size` is not read.
- Served straight from `facebook/DiT-XL-2-256`, without `convert-dit`,
  the checkpoint is not recognized.
