# Playground

The playground lets you try a cesium server from a browser. It is a
separate program that runs beside the server: it serves the web pages and
passes their requests to the server over HTTP and WebSocket, like any
other client. A page therefore shows exactly what the API gives any
client, and the server itself serves only the API.

The playground is in the repository, not in the wheel:

```bash
git clone https://github.com/justkyriecai/cesium && cd cesium
pip install -r playground/requirements.txt    # only where cesium is not installed
```

An environment with `cesium-engine` installed already has what it imports
(`starlette`, `uvicorn`, `httpx`, `websockets`). The requirements file is
for a machine that runs only the playground, against a server somewhere
else.

## Start it

With a server running (`cesium serve <model>`), in another terminal:

```bash
python playground/app.py --api-base http://localhost:8000
```

```text
  cesium playground

  open     http://localhost:7860
  server   http://localhost:8000
```

Open <http://localhost:7860>. To start a server and its playground with
one command (Ctrl-C stops both):

```bash
playground/start.sh Qwen/Qwen2.5-0.5B-Instruct
```

| Argument | Default | |
|---|---|---|
| `--api-base` | `$CESIUM_API_BASE`, or `http://localhost:8000` | The server. It may be on another machine. |
| `--api-key` | `$CESIUM_API_KEY` | The server's key, if it was started with one (`cesium serve --api-key`). The playground sends it; the pages never see it. |
| `--ice-server` | `stun:stun.cloudflare.com:3478` | A STUN server through which a page's WebRTC call finds its own public address. May be given more than once. |
| `--host` | `127.0.0.1` | The address the pages are served on. |
| `--port` | `7860` | |

## What the page is

![The playground, with 64 calls in the room on one GPU](playground.png)

There is one page, in two halves.

**Your session.** The page asks the server what it serves (`/v1/models`)
and shows the matching interface:

| The server serves | Your half is |
|---|---|
| Full-duplex speech (PersonaPlex) | A call: pick a voice, say who the model is, talk, interrupt |
| Text and speech (Qwen3-Omni, Qwen2.5-Omni) | A conversation that answers aloud, with a WAV file or a picture attached where the model accepts one |
| Text | A conversation |
| Speech (Orpheus) | Text in, audio played as it is generated |
| Images (DiT) | A class in, a picture out |
| Video (MiniMax-H3) | A description in, a video that plays while it is generated |

A MiniCPM-o server also serves full-duplex speech and gets the call
interface. The page has not yet been tested against that model in a
browser ([MiniCPM-o](../cookbook/minicpm-o.md#limits)).

**The room.** The room shows the other sessions the server is running at
the same time as yours. The point of a server is to keep many sessions on
time at once, not one session fast, so the page lets you load the server
and watch. The dial sets how many other sessions to open. Start opens
them a few a second, in random order, the way real users arrive; the
playground opens them against the server over the same API as yours.
Stop hangs up all of them. Each disc is one session, sized by how loud it
is. Click a disc to listen in. Calls come in pairs, so you hear both
sides of a call, and both discs are ringed.

| The server serves | A session in the room is | The page shows |
|---|---|---|
| Full-duplex speech | A call. Calls come in pairs and each hears the other, so the model talks to itself | Share of audio on time; calls at once; microphone to speaker, median and 99th percentile |
| Speech | A sentence to say, then another | Share of audio on time; voices at once; seconds of audio produced per second; time to first sound |
| Text, or text and speech | A question, then another | Tokens per second; conversations at once; time to first token |

**What counts as on time** is your choice. Under the discs is a chart of
every delay in the last 30 seconds, with a threshold line: delays under
the line are on time. The line starts at one frame of audio, 80 ms, which
is the threshold `cesium bench` uses, and is marked at the delays people
are known to notice:

| Line | |
|---|---|
| 80 ms | One frame of audio: the model's frame arrives before the next one is due |
| 150 ms | ITU-T G.114: below this, mouth to ear, most callers notice no delay |
| 200 ms | About the pause people leave between turns in conversation |
| 400 ms | ITU-T G.114: the most a call should have, end to end |

A call's delay is measured the way the benchmark measures it: frame k of
the model's audio is due when the microphone has sent its frame k.
Measurement starts at the call's first frame that arrives within one
frame of its due time (before that the call is ringing, while the model
reads its instructions), or 20 s into the call at the latest, so a server
that cannot keep up still shows it. For speech, the delay is how long the
listener had nothing to play. Text has no clock. The room's delays are
measured where the playground runs. Your own call is measured over your
own connection, shown under the button, and is not counted in the room.

Your call goes over WebRTC. The playground forwards the offer that sets
it up (`POST /v1/realtime/calls`), and the audio then travels between the
page and the server directly over UDP, bypassing the playground. The
reading under the button says so and shows what the browser measures:
the round trip, the jitter buffer, and packets lost. If the page finds no
UDP path to the server, the call falls back to the WebSocket through the
playground, and the reading says so and why.

The playground is one process placing every call in the room, so it has
to keep time itself: a server expects a caller's audio a few milliseconds
before each beat, and treats a caller that is late twice as one on a bad
network path. To keep its own work small, the room counts delays in bins
and turns off Python's garbage collector while it runs. If the playground
still falls behind sending microphone audio (on a busy machine), the page
says so under the dial, because the delays then include its own.

The picture above is one H200 running `nvidia/personaplex-7b-v1`: 64
calls in the room, a minute after Start, every frame of the last 30
seconds within 80 ms, 44 ms median and 52 ms at the 99th percentile. It
is a single run. While the calls are arriving, a few frames in a hundred
go past 80 ms, and a call's delay grows by about a millisecond for every
ten seconds it lasts.

The arrow beside the dial restarts every session in the room, since a
call that has run for minutes behaves differently from a new one.
`http://localhost:7860/?others=64` opens the page with the dial set to 64,
and `?others=64&start` also starts the room. There is one room for the
server, not one per page: every open page sees the same room, and it
empties when the last page closes. A PersonaPlex server takes as many
calls as it was started for (`--sessions`, 64 by default); it refuses
the next one, and the room shows the refusal.

The page is plain HTML, CSS and JavaScript modules in
`playground/frontend/`, with no build step. `playground/room.py`
implements the room.

## A server on another machine

A browser gives a page access to the microphone only on `localhost` or
over HTTPS, so a call needs one of the two. A call's audio also needs a
UDP path to the server. An SSH tunnel carries the page and the request
that sets up the call, but not the call's audio. Without UDP the call
falls back to the WebSocket through the tunnel, and over a long network
path it stutters. If the server cannot receive UDP from where you are,
you need a TURN relay
([A way to the server](../serving/api.md#a-way-to-the-server)).
[A demo across the internet](demo.md) sets one up from scratch,
including the relay.

**The playground beside the server.** Run both on the GPU machine and
forward the playground's port to your machine; the server's port stays
private:

```bash
ssh -N -L 7860:localhost:7860 user@gpu-machine
```

Then open <http://localhost:7860> on your own machine.

**The playground on your machine.** If the server's port is reachable
from your machine, run the playground locally and point it there:

```bash
python playground/app.py --api-base http://gpu-machine:8000
```

To let others reach it, put the playground behind HTTPS (your own proxy,
or a tunnel such as `cloudflared tunnel --url http://localhost:7860`).
The playground asks for no key: anyone who reaches it can use the server.
