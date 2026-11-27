# Playground

A web page for trying a cesium server from a browser. It is a separate
program from the server.

```bash
cesium serve Qwen/Qwen2.5-0.5B-Instruct                      # the server, on 8000
python playground/app.py --api-base http://localhost:8000    # the pages, on 7860
```

Open <http://localhost:7860>. To start both at once: `playground/start.sh <model>`.

The page has two halves. Your half matches the model the server runs: a
call, a conversation, a conversation that answers aloud, speech, an
image or a video. The other half is the room: the other sessions the
server is running at the same time. Turn the dial and the playground
opens that many sessions against the server and times each one the way
`cesium bench` does. The large number is the share of their output that
arrived on time, and the threshold line on the chart below sets what on
time means; you can move it. The room shows what matters for a server:
many sessions on time at once, not one session fast. `?others=64&start`
opens the page and starts filling the room.

![The room, with 64 calls on one GPU](../docs/get_started/playground.png)

The playground forwards the page's requests (`/v1/...` and the
`/v1/realtime` WebSocket) to the server at `--api-base`, and opens the
room's sessions there itself. It imports nothing from cesium and is not
in the wheel: it is a client, so what it shows is what the API gives any
client.

| File | |
|---|---|
| `app.py` | The program: serves the page, forwards requests to the server, and runs the room's WebSocket |
| `room.py` | The room: opens the other sessions and times them |
| `frontend/index.html`, `style.css` | The page |
| `frontend/app.js` | Asks `/v1/models` what the server serves and starts the matching half |
| `frontend/call.js`, `ask.js` | Your half: a call; every other kind of model |
| `frontend/room.js`, `voice.js`, `audio.js` | The room's half, the disc both halves draw, and audio playback |
| `start.sh` | Starts a server and its playground with one command |
| `requirements.txt` | `starlette`, `uvicorn`, `httpx`, `websockets` |

When the server is on another machine, run both there and forward the
playground's port: `ssh -N -L 7860:localhost:7860 user@host`. A browser
gives a page the microphone only on `localhost` or over HTTPS. See
[docs/get_started/playground.md](../docs/get_started/playground.md) for
more.

`tests/programs/test_playground.py` tests it against a stub server.
