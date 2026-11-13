# cesium in a LiveKit room

A cesium server speaks one wire format: PCM16 at 24 kHz over a
WebSocket. A call from a browser comes over WebRTC, and one from a
telephone over SIP, in Opus or G.711 at other rates, through jitter and
loss. That is a voice framework's work, and LiveKit does it. This is the
piece between the two: a LiveKit realtime model that is a full-duplex
model on a cesium server.

```bash
cesium serve nvidia/personaplex-7b-v1                # the model
pip install -r integrations/livekit/requirements.txt
python integrations/livekit/agent.py dev             # the agent, in your LiveKit project
```

`LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` say which
LiveKit server, as for any agent. Join a room of it and talk.

In an agent of your own:

```python
from cesium_livekit import RealtimeModel

session = AgentSession(llm=RealtimeModel(base_url="http://localhost:8000", voice="NATF2"))
await session.start(room=ctx.room, agent=Agent(instructions="You are a wise and friendly teacher."))
```

| Argument | Default | |
|---|---|---|
| `base_url` | `$CESIUM_API_BASE`, or `http://localhost:8000` | The server, or a balancer before several. `https://` calls over `wss://`. |
| `api_key` | `$CESIUM_API_KEY` | The server's key, if it was started with one. |
| `voice` | the server's first | One of the server's voices; `GET /v1/models` lists them. |
| `instructions` | `""` | Who the model is. An agent's own instructions take their place. |
| `temperature` | the server's | |

## What it is

`cesium_livekit.py` is a client like any other. It imports nothing of
cesium and is not in the wheel: it reaches a server through
`/v1/realtime` and nothing else. Copy the file, or put this directory on
your path.

- **Audio.** The room's frames are resampled to 24 kHz and cut into the
  server's frames of 80 ms here; the model's come back as they are.
- **No turns.** A full-duplex model listens and speaks at once and yields
  on its own when it is spoken over. So the agent needs no speech
  recognition, no turn detector and no text-to-speech, and there is
  nothing to interrupt: `interrupt`, `truncate` and `commit_audio` do
  nothing, and `generate_reply` is refused, since the model speaks when
  it will. What the model says is one generation a call.
- **What it can do is what the server says.** When the line opens the
  server says what the model can be asked for, and the session's
  `capabilities` are that: for PersonaPlex, that it speaks and may be
  spoken over.
- **Instructions are a call's.** Who the model is is said once, when a
  call begins. The call is made at the first audio, with the agent's
  instructions; instructions changed later make the call again, and the
  agent is told the session reconnected.
- **A server that says no.** A server that is full, or leaving, says so
  and that another try is worth it; the agent hears the error
  (recoverable) and the call is made again at the same address, which
  behind a balancer is another server by then. What ends a call for
  good, its silence or its time, is an error that is not.

## How far it has been taken

`tests/programs/test_livekit.py` runs the plugin against a server as `cesium
serve` makes one for calls (a tiny model on a CPU), over a real socket:
a room's 48 kHz goes up and the model's frames come down, a full server
is called again until there is room, new instructions are a new call.
A LiveKit `AgentSession` starts on it. It has not yet been run in a
LiveKit room with a person in it and PersonaPlex on a GPU behind; that
is the test that remains.
