# Playground

A cesium server tried from a browser, by a program that is not the server.

```bash
cesium serve Qwen/Qwen2.5-0.5B-Instruct                      # the server, on 8000
python playground/app.py --api-base http://localhost:8000    # the pages, on 7860
```

Open <http://localhost:7860>. Or both at once: `playground/start.sh <model>`.

The page has two halves. Yours is whatever the model is: a call, a
conversation, one that answers aloud, speech, an image, a video. Beside
it is the room: everyone else the server holds meanwhile. Move the dial
and the playground opens that many other sessions against the server and
times each as the benchmark does. The large number is how much of what
they made was on time, and the line on the chart under them says what
on time means; it is yours to move. That is the point of it: not that
one session is fast, but that many are on time at once. `?others=64&start`
opens the page with the room filling.

![The room, with 64 calls on one GPU](../docs/get_started/playground.png)

The playground passes what the page asks (`/v1/...`, the `/v1/realtime`
WebSocket) to the server at `--api-base`, and opens the room's sessions
there itself. It imports nothing of cesium and is not in the wheel: it is
a client, and what it shows is what the API gives any client.

| File | |
|---|---|
| `app.py` | The program: the page, the way through to the server, the room's WebSocket |
| `room.py` | The room: the other sessions, opened and timed |
| `frontend/index.html`, `style.css` | The page |
| `frontend/app.js` | Asks `/v1/models` what the server makes and starts the half for it |
| `frontend/call.js`, `ask.js` | Your half: a call; everything else |
| `frontend/room.js`, `voice.js`, `audio.js` | The room's half, the disc both halves draw, sound |
| `start.sh` | A server and its playground in one command |
| `requirements.txt` | `starlette`, `uvicorn`, `httpx`, `websockets` |

When the server is on another machine, run both there and forward the
playground's port: `ssh -N -L 7860:localhost:7860 user@host`. A browser
gives a page the microphone only on `localhost` or over HTTPS. More in
[docs/get_started/playground.md](../docs/get_started/playground.md).

`tests/programs/test_playground.py` runs it against a stub server.
