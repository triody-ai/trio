# cesium in a LiveKit room

This directory is a LiveKit realtime model backed by a full-duplex model
on a cesium server. It lets a LiveKit agent put a cesium call into a
LiveKit room.

The plugin talks to the server over its `/v1/realtime` WebSocket, in
PCM16 at the rates the server states when the line opens (24 kHz in
frames of 80 ms for PersonaPlex). Calls from a LiveKit room arrive over
WebRTC, and calls from a telephone over SIP, in Opus or G.711 at other
sample rates, with jitter and packet loss. LiveKit handles those
transports, and this plugin converts between the room's audio and the
server's.

```bash
cesium serve nvidia/personaplex-7b-v1                # the model
pip install -r integrations/livekit/requirements.txt
python integrations/livekit/agent.py dev             # the agent, in your LiveKit project
```

`LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` select the
LiveKit server, as for any agent. Join one of its rooms and talk.

In your own agent:

```python
from cesium_livekit import RealtimeModel

session = AgentSession(llm=RealtimeModel(base_url="http://localhost:8000", voice="NATF2"))
await session.start(room=ctx.room, agent=Agent(instructions="You are a wise and friendly teacher."))
```

| Argument | Default | |
|---|---|---|
| `base_url` | `$CESIUM_API_BASE`, or `http://localhost:8000` | The server, or a load balancer in front of several. `https://` connects over `wss://`. |
| `api_key` | `$CESIUM_API_KEY` | The server's key, if it was started with one. |
| `voice` | the server's first | One of the server's voices; `GET /v1/models` lists them. |
| `instructions` | `""` | Who the model is. An agent's own instructions replace these. |
| `temperature` | the server's | |

## How it works

`cesium_livekit.py` is an ordinary client. It imports nothing from
cesium and is not in the wheel; it reaches the server only through
`/v1/realtime`. Copy the file, or put this directory on your Python
path.

- **Audio.** The room's audio is resampled to the server's rate and cut
  into the server's frames here. The model's frames are passed back
  unchanged.
- **No turns.** A full-duplex model listens and speaks at the same time,
  and stops on its own when someone talks over it. The agent therefore
  needs no speech recognition, no turn detector and no text-to-speech,
  and there is nothing to interrupt: `interrupt`, `truncate` and
  `commit_audio` do nothing, and `generate_reply` is refused, because
  the model decides when to speak. Everything the model says in a call
  is one generation.
- **Capabilities come from the server.** When the line opens, the server
  says what the model supports, and the session's `capabilities` report
  exactly that. For PersonaPlex: it produces audio and can be talked
  over.
- **Instructions are set per call.** Who the model is is set once, when
  a call begins. The call starts at the first audio, with the agent's
  instructions. Changing the instructions later starts a new call, and
  the agent receives a session-reconnected event.
- **Refusals.** When a server is full or shutting down, it says so and
  marks the error as worth retrying. The agent receives a recoverable
  error, and the plugin calls the same address again; behind a load
  balancer that may reach a different server. Errors that end a call for
  good, `idle` (no audio for too long) and `session_expired` (the call's
  time limit), are not recoverable.

## Testing status

`tests/programs/test_livekit.py` runs the plugin over a real socket
against a server built the way `cesium serve` builds one for calls, with
a tiny model on a CPU. It checks that a room's 48 kHz audio goes up and
the model's frames come back, that a full server is retried until it has
room, and that new instructions start a new call. A LiveKit
`AgentSession` starts on the plugin. It has not yet been run in a LiveKit
room with a person talking and PersonaPlex on a GPU behind it; that test
remains to be done.
