# Playground

A cesium server tried from a browser, by a program that is not the server.

```bash
cesium serve Qwen/Qwen2.5-0.5B-Instruct                      # the server, on 8000
python playground/app.py --api-base http://localhost:8000    # the pages, on 7860
```

Open <http://localhost:7860>. Or both at once: `playground/start.sh <model>`.

The playground serves the pages in `frontend/` and passes what they ask
(`/v1/...`, the `/v1/realtime` WebSocket) to the server at `--api-base`.
It imports nothing of cesium and is not in the wheel: it is a client, and
what a page shows is what the API gives any client.

| File | |
|---|---|
| `app.py` | The program: the pages, and the way through to the server |
| `frontend/realtime.html` | A call, for a full-duplex model |
| `frontend/index.html` | Every other model: it asks `/v1/models` what the server makes and becomes a conversation, one that answers aloud, speech, an image or a video |
| `start.sh` | A server and its playground in one command |
| `requirements.txt` | `starlette`, `uvicorn`, `httpx`, `websockets` |

When the server is on another machine, run both there and forward the
playground's port: `ssh -N -L 7860:localhost:7860 user@host`. A browser
gives a page the microphone only on `localhost` or over HTTPS. More in
[docs/get_started/playground.md](../docs/get_started/playground.md).

`tests/test_playground.py` runs it against a stub server.
