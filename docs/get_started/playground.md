# Playground

The playground is a cesium server tried from a browser. It is a program of
its own, beside the server and not inside it: it serves the pages and
passes what they ask to the server over HTTP and WebSocket, as any client
would. So what a page shows is what the API gives a stranger, and a
server serves the API and nothing else.

It is in the repository, not in the wheel:

```bash
git clone https://github.com/justkyriecai/cesium && cd cesium
pip install -r playground/requirements.txt    # nothing new where cesium is installed
```

## Start it

With a server up (`cesium serve <model>`), in another terminal:

```bash
python playground/app.py --api-base http://localhost:8000
```

```text
  cesium playground

  open     http://localhost:7860
  server   http://localhost:8000
```

Open <http://localhost:7860>. Or both in one command, which Ctrl-C stops
together:

```bash
playground/start.sh Qwen/Qwen2.5-0.5B-Instruct
```

| Argument | Default | |
|---|---|---|
| `--api-base` | `$CESIUM_API_BASE`, or `http://localhost:8000` | The server. It may be on another machine. |
| `--host` | `127.0.0.1` | The address the pages are served on. |
| `--port` | `7860` | |

## What the page is

The playground asks the server what it makes (`/v1/models`) and gives the
page for it:

| The server makes | The page |
|---|---|
| Full-duplex speech (PersonaPlex) | A call: pick a voice, say who the model is, talk, interrupt |
| Text and speech (Qwen3-Omni, Qwen2.5-Omni) | A conversation that answers aloud, with a WAV or a picture attached where the model takes one |
| Text | A conversation |
| Speech (Orpheus) | Words in, heard as they are made |
| Images (DiT) | A class in, a picture out |
| Video (MiniMax-H3) | A description in, a video that plays while it is made |

The pages are two files in `playground/frontend/`, plain HTML and
JavaScript with nothing to build: `realtime.html` is the call and
`index.html` is everything else.

## A server on another machine

A browser gives a page the microphone only on `localhost` or over HTTPS,
so a call needs one of the two.

**The playground beside the server.** Run both on the GPU machine and
forward the playground's port to yours; the server's port stays where it
is:

```bash
ssh -N -L 7860:localhost:7860 user@gpu-machine
```

Then open <http://localhost:7860> on your own machine.

**The playground on your machine.** If the server's port is reachable
from where you are, run the playground locally and point it there:

```bash
python playground/app.py --api-base http://gpu-machine:8000
```

For others to reach it, put the playground behind HTTPS (your own proxy,
or a tunnel such as `cloudflared tunnel --url http://localhost:7860`).
It asks for no key; whoever reaches it reaches the server.
