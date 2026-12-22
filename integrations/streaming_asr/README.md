# Apple Speech → Qwen3.8 screen actions

A Mac transcribes raw audio as it arrives. The client sends a transcript
and the current JPEG to a Trio server. It prints a proposed click or
`WAIT`. It has no desktop privileges and executes no actions.

## Run

Start the [vision server](../../docs/cookbook/qwen-vl.md) on a GPU.
For a remote GPU, forward its loopback port over SSH. The client sends
screenshots and transcript fragments, including guesses that may later
change. Use a trusted server and a non-sensitive test window.

On macOS 26 or newer, install the speech model for the desired locale
and use Xcode command line tools with the macOS 26 SDK or newer. From
this directory, with Python 3.10+ and `httpx` installed, try a saved
screenshot with a blue button:

```bash
MACOSX_DEPLOYMENT_TARGET=26.0 swiftc -O transcribe.swift -o /tmp/transcribe
say -v Samantha -o /tmp/click.wav --data-format=LEI16@16000 'Click the blue button.'
python -c 'import sys,wave; f=wave.open("/tmp/click.wav"); sys.stdout.buffer.write(f.readframes(f.getnframes()))' \
  | /tmp/transcribe en-US | python screen.py screen.jpg
```

For continuous input, pipe **mono 16 kHz signed PCM16 little-endian**
from the capture process directly into `/tmp/transcribe zh-CN` or
`/tmp/transcribe en-US`. Use a steady feed including silence. Replace
the JPEG atomically on screen changes. The client expects a local
`http://127.0.0.1:8000/v1/` by default. Use `--url` to change it.

## Connect a client

Each line from the transcriber is JSON. `start` and `end` are seconds
on the audio input clock. These spans are Apple's analysis ranges, not
word boundaries. A new partial replaces the previous guess.

```json
{"text":"Click the blue","final":false,"start":0,"end":1.04}
{"text":"Click the blue button.","final":true,"start":0,"end":1.32}
```

The example flushes a segment after 240 ms of quiet using a fixed
amplitude threshold. A pause can split an instruction, and background
noise can delay a final. An application with its own endpoint detector
can feed the JSON lines to `screen.py` directly.

The client warms one HTTP connection. A final always starts or reuses
a request immediately. If a partial stays unchanged for 650 ms,
the client starts predicting before the final. Use `--settle-ms 100`
for a nearby server. Shorter delays increase cancelled requests and
may cost a new connection for each revision over SSH. Revised words or a new
frame at the final invalidate the old request. A newer utterance can
supersede even an unanswered final. Only a final with the same frame
at completion can produce `CLICK X Y`. The client checks byte equality,
so avoid rewriting a still frame with changing timestamps.

Coordinates are normalized to 0–1000 per axis. Map them to the captured
rectangle and clamp to its last pixel. Before dispatch, the application
must recheck the active window, target, and user input. Neither a final
transcript nor an in-bounds coordinate confirms the user's intent.
