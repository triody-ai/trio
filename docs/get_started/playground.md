# Playground

The playground is a cesium server tried from a browser. It is a program of
its own, beside the server and not inside it: it serves the pages and
passes what they ask to the server over HTTP and WebSocket, as any client
would. So what a page shows is what the API gives a stranger, and a
server serves the API and nothing else.

It is in the repository, not in the wheel:

```bash
git clone https://github.com/justkyriecai/cesium && cd cesium
pip install -r playground/requirements.txt    # only where cesium is not installed
```

What it imports (`starlette`, `uvicorn`, `httpx`, `websockets`) an
environment with `cesium-engine` already has; the file is for a machine
that runs the playground alone, against a server somewhere else.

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
| `--api-key` | `$CESIUM_API_KEY` | The server's key, if it was started with one (`cesium serve --api-key`). The playground carries it; the pages never have it. |
| `--ice-server` | `stun:stun.cloudflare.com:3478` | A STUN server a page's call over WebRTC finds its own public address through; may be given again. |
| `--host` | `127.0.0.1` | The address the pages are served on. |
| `--port` | `7860` | |

## What the page is

![The playground, with 64 calls in the room on one GPU](playground.png)

There is one page, with two halves.

**Yours.** The page asks the server what it makes (`/v1/models`) and
becomes that:

| The server makes | Your half is |
|---|---|
| Full-duplex speech (PersonaPlex) | A call: pick a voice, say who the model is, talk, interrupt |
| Text and speech (Qwen3-Omni, Qwen2.5-Omni) | A conversation that answers aloud, with a WAV or a picture attached where the model takes one |
| Text | A conversation |
| Speech (Orpheus) | Words in, heard as they are made |
| Images (DiT) | A class in, a picture out |
| Video (MiniMax-H3) | A description in, a video that plays while it is made |

A MiniCPM-o server makes full-duplex speech too, and gets the call. The
page has not been run against that model in a browser yet
([MiniCPM-o](../cookbook/minicpm-o.md#limits)).

**The room.** Everyone else the server holds while you use it. A server's
claim is not that one session is fast but that many are on time at once,
so the page lets you fill the server and watch. The dial sets how many
others, and Start brings them in, a few a second in no order, as people
come: the playground opens that many other sessions against the server,
over the same API as yours. Stop hangs up on all of them. Every disc is one of them, as large as it is loud.
Click a disc to listen in; a call is heard with the call it talks to,
both sides, and both are ringed.

| The server makes | A session in the room is | The page reads |
|---|---|---|
| Full-duplex speech | A call. Calls come in pairs and each hears the other, so two of the model talk | How much is on time; calls at once; microphone to speaker, median and 99th percentile |
| Speech | A sentence to say, then another | How much is on time; voices at once; seconds of audio made a second; time to first sound |
| Text, or text and speech | A question, then another | Tokens a second; conversations at once; time to first token |

**On time** is yours to say. Under the discs is where every delay of
the last 30 seconds fell, and a line: what fell within the line is on
time. The line starts at one frame of audio, 80 ms, which is the
benchmark's (`cesium bench`), and has a mark at each delay people are
known to notice:

| Line | |
|---|---|
| 80 ms | One frame of audio: the model's frame is here before the next is due |
| 150 ms | ITU-T G.114: under this, mouth to ear, most callers notice no delay |
| 200 ms | About the pause people leave between turns when they talk |
| 400 ms | ITU-T G.114: the most a call should have, end to end |

A call's delay is read as the benchmark reads it: frame k of the
model's voice is due when the microphone has given its frame k. A call
is read from its first frame within a frame of when it was due (before
that it is ringing: the model reads who it is), or from 20 s in at the
latest, so a server that cannot keep up shows. A piece of speech is
delayed by as long as its listener had nothing to play. Text has no
clock. The room's delays are measured where the playground runs; your
own call's reading, under the button, is through your own connection
and is not in the room's.

Your call goes over WebRTC: the playground passes on the offer that
sets it up (`POST /v1/realtime/calls`), and the audio then goes between
the page and the server, over UDP, around the playground. The reading
under the button says so, with what the browser measures: the way there
and back, what it holds to ride out jitter, what was lost. Where the
page finds no way to the server over UDP, the call goes over the
WebSocket through the playground instead, and the reading says that and
why.

The playground is one process placing every call, so it has to be on
time itself: a server allows a caller's messages a few milliseconds
before its beat, and takes a caller that is late twice for one on a bad
path. The room counts in bins so that reading it costs nothing, and
collects no garbage while it runs. If the playground is late with the
microphones all the same (a busy machine), the page says so under the
dial, because then the delays are partly its own.

The picture above is one H200 with `nvidia/personaplex-7b-v1`: 64 calls
in the room, a minute after Start, every frame of the last 30 seconds
within 80 ms, 44 ms median and 52 ms at the 99th percentile. A single
run. While the calls come in, a few frames in a hundred run past 80 ms;
and a call's delay grows by about a millisecond every ten seconds it
goes on, which is what the arrow beside the dial is for.

The arrow beside the dial starts every session in the room over: a
call that has gone on for minutes is not what it was when it began.
`http://localhost:7860/?others=64` opens the page with the dial set, and
`?others=64&start` starts the room too. The room is the server's, not a page's: every page open sees the
same one, and it empties when the last page closes. A PersonaPlex
server takes as many calls as it was started for (`--sessions`, 64
unless said); one more is refused by itself, and the room says so.

The page is plain HTML, CSS and JavaScript modules in
`playground/frontend/`, with nothing to build. `playground/room.py` is
the room.

## A server on another machine

A browser gives a page the microphone only on `localhost` or over HTTPS,
so a call needs one of the two. And a call's audio needs a way to the
server over UDP: an SSH tunnel carries the page and what sets the call
up, but not the call. Without UDP the call goes over the WebSocket,
through the tunnel, and across a long path it stutters. A server that
cannot take UDP from where you are needs a TURN relay
([A way to the server](../serving/api.md#a-way-to-the-server)). [A demo across the internet](demo.md) is
one set up from nothing, relay and all.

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
