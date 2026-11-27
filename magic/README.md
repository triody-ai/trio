# cesium-magic

cesium-magic is a Mac app for talking to a model by voice. You press a key and talk; the model hears you, is told what text you have selected, and answers aloud. You can interrupt it by speaking. A second key starts a call in which the model also sees your screen.

It is a separate program, like the [playground](../playground/): it imports nothing from cesium and reaches a server only through its HTTP API. The cesium benchmark measures how many sessions one card keeps on time; this app shows what one of those sessions is like for the person in it.

## Quick start

```bash
cesium serve nvidia/personaplex-7b-v1     # a server on port 8000, on this Mac or on a machine with a GPU
magic/build.sh                            # builds magic/build/cesium-magic.app
open magic/build/cesium-magic.app
```

Requirements: macOS 26, and Node 22.18 or later (`brew install node`). `magic/build.sh --node PATH` copies a standalone Node build (as nodejs.org ships it; Homebrew's is not standalone) into the app, so the Mac it runs on needs no Node. `build.sh` signs the app with the first "Apple Development" identity in the keychain, so that the permissions macOS granted carry over from one build to the next; without one it signs ad hoc, and macOS asks for the permissions again after each build.

## Using it

### Features

| Feature | Default key | What it does |
|---|---|---|
| Talk (`talk`) | fn T | A voice call. The model hears the microphone and is told the selected text. It does not see the screen. Needs the `realtime` capability. |
| Screen & Talk (`screen-talk`) | fn S | A voice call in which the model also sees the screen. The microphone and the screen go to the model together, the screen as video. Needs the `live` capability. |

Press the key again, or Escape, to hang up. If no model provides what the feature needs, the island says what is missing and closes.

A feature's key is fn plus a letter. The app takes the key press before the focused app sees it, so the letter is not typed there. Only the keys that features use are taken. Each feature's page in Home shows its key and lets you pick another (`fn+t`, `fn+s`, `fn+g`, `fn+j`, `fn+k`, `fn+l`, `right-option`, `right-command`).

### The island

The island opens from the notch. During a call it shows two waveforms: your voice on the left, the model's on the right. Between the end of your question and the start of the answer, the bars on the model's side rise and fall in turn to show that it is thinking. For the length of a call the pointer has a glow behind it, in the pointer's own shape.

Between calls, put the pointer on the notch and the island swells; leave it there for a moment and it opens, showing the app's status, a Talk button and a way into Home. During a call it opens to show who is on the line, the call's duration and a button to hang up.

### Home

Home is the app's only window. Its first page says whether everything is ready and, if not, the one thing to do next (allow the microphone, connect a model). The sidebar has a page for each feature and for each provider:

- A feature's page shows which model each of its capabilities comes from, and lets you choose another.
- A provider's page takes the provider's API key once and lists its models: what each is for, which feature uses it, and its settings.

Models have no on/off switch. A model runs while a feature uses it. A capability has one provider at a time: choosing a model for a capability turns that model on and turns off the one that had it.

### Providers and models

| Provider | Model (plugin) | Provides | Notes |
|---|---|---|---|
| Cesium | Cesium server (`cesium`) | `realtime` | A cesium server you run; default address `http://127.0.0.1:8000` |
| MOSI | MOSS-Live (`moss`) | `realtime`, `live` | Full duplex; hears and sees. Billed per minute to your key |
| MOSI | MOSS Transcribe (`moss-asr`) | `transcribe` | |
| MOSI | MOSS-VL (`moss-vl`) | `vision` | Answers questions about the screen in text |
| MOSI | MOSS TTS (`moss-tts`) | `speak` | |
| ElevenLabs | Agents (`elevenlabs`) | `realtime` | A voice agent. The first time it has a key, it creates an agent named cesium-magic in that account |
| ElevenLabs | Scribe (`scribe`) | `transcribe` | Streaming speech recognition |
| ElevenLabs | Flash (`flash`) | `speak` | |
| Built in | Cascade (`cascade`) | `live` | A transcribe model, a vision model and a speak model in a row, chosen on its own card from MOSI's or ElevenLabs' models. Slower than one model that does all three; not used by default |

MOSI and ElevenLabs bill your own key. Paste it on the provider's page and press Save; all models of one provider share the key. Keys are stored in the macOS keychain, read back when the app starts, and shown afterwards by their last four characters.

## How it is built

### Two processes

| Process | Language | Does |
|---|---|---|
| Shell (`shell/`) | Swift | Everything that must follow the Mac's own clock: audio capture, echo cancellation, playback, screen capture and video encoding; and the keys, the island, the glow and Home |
| Kernel (`kernel/`) | TypeScript on [Cordis](https://github.com/cordiverse/cordis), in Node | Everything else: which key starts what, which server a call goes to, what a call is given |

The shell starts the kernel and talks to it over the kernel's stdin and stdout. The framing is defined twice, once on each side: `kernel/src/wire.ts` and `shell/Sources/Shell/Wire.swift`. The shell makes no decisions, and the kernel touches no device.

### Plugins

Everything in the kernel is a plugin. There are three kinds:

| Kind | Is | Examples |
|---|---|---|
| Capability | A name and an interface (`kernel/src/types.ts`) | `realtime`: a call that hears and speaks; `live`: the same, and it also sees; `transcribe`, `vision`, `speak` |
| Model | A plugin that provides one or more capabilities | `plugins/cesium.ts`: a cesium server; `plugins/moss.ts`: MOSS-Live |
| Feature | A plugin that uses capabilities | `plugins/talk.ts`: a key opens a call; `plugins/screen-talk.ts`: a call that is shown the screen |

A feature lists what it needs in `inject` and runs only while all of it is available. So no code lists which features a server supports: `talk` needs `realtime`, the `cesium` model provides `realtime` while its server serves calls, and the feature starts and stops on that alone. The `cesium` model asks its server every 3 seconds how it is and what it serves.

### Streams

Every service passes one type to every other: a stream (`kernel/src/stream.ts`). A stream is a sequence of elements, each stamped with its time on the app's single clock (the shell's). There are four kinds, each with one format:

| Kind | Format |
|---|---|
| `audio` | PCM16 mono at 24 kHz |
| `image` | One JPEG per element |
| `video` | H.264 byte stream (Annex B), one frame per element; a keyframe carries what is needed to decode it |
| `text` | UTF-8 |

A value given once, such as a selection, is a stream of one element.

### The body

The body is what the shell gives the kernel: a set of ports, each of which opens a stream. Plugins are written against this list. It can grow, but existing ports do not change.

| Port | Gives |
|---|---|
| `ctx.mic` | The microphone, echo-cancelled so the model's own voice is removed |
| `ctx.speaker` | Plays a voice; cut off when you speak over it |
| `ctx.screen` | The screen, with the pointer in it. As pictures: a JPEG when the screen changes, at most one per second. As video: H.264 at 2 frames per second, 960 pixels on the long side. The model that takes the call decides which form it gets |
| `ctx.selection` | The selected text, and again whenever it changes |
| `ctx.island` | Shows an activity, such as a call, for as long as it lasts |

A key press is not a stream but an event: `ctx.on('hotkey/tap', key => ...)`. The key is fn with a letter (`fn+t`), a key tapped by itself (`right-option`), or `escape`.

## Writing a plugin

A plugin is one file. This is `plugins/talk.ts` without its types and description:

```ts
export const inject = ['mic', 'selection', 'speaker', 'island', 'realtime']
export const defaults = { key: 'fn+t' }

export function apply(ctx, config) {
  let call
  ctx.on('hotkey/tap', (key) => {
    if (key === 'escape' || (key === config.key && call)) return call?.close()
    if (key !== config.key) return
    const mine = (call = ctx.realtime.call({ hear: [ctx.mic], about: ctx.selection, say: ctx.speaker }))
    ctx.island.show(mine)
    void mine.closed.then(() => call === mine && (call = undefined))
  })
  ctx.effect(() => () => call?.close())
}
```

Put the file in `~/Library/Application Support/cesium-magic/plugins/` and it appears in Home, turned off. Code that can hear the microphone runs only when you turn it on, not because a file appeared. After that, saving the file reloads it: there is no build step and nothing to restart.

A plugin imports nothing from the kernel; everything it needs is on its context. `ctx.magic` has `Stream`, `Call` and `now()` (the app's clock) for a plugin that makes its own streams or calls. What a plugin exports decides how Home shows it:

| Export | Meaning |
|---|---|
| `inject` | The services and capabilities it needs |
| `defaults` | Its config; each key becomes a field in Home |
| `secrets` | Config fields kept in the keychain instead of the config file |
| `choices` | Fields that take one of a few values |
| `provides` | The capabilities it provides; a plugin with `provides` is a model |
| `title`, `description`, `icon` | Its name, description and icon (an SF Symbol name) |

`kernel/src/types.ts` has the types. The config is `config.json` in `~/Library/Application Support/cesium-magic/`; the kernel's log, including why a plugin failed, is `kernel.log` in the same folder.

## Tests

| Changed | Run |
|---|---|
| `kernel/` | `cd magic/kernel && npm ci && npm test && npm run check` |
| `shell/` | `cd magic/shell && swift test` |
| The look of the island or the glow | `cesium-magic --snapshot DIR` writes a picture of each state; `--preview [page]` opens Home with made-up rows |
| A call end to end, with no real devices | `node magic/kernel/test/serve.ts`, then `cesium-magic --selftest URL` |
| A feature against the real services, and how late its answers start | `cesium-magic --selftest keys screen-talk --voice FILE --turns 4` asks a recorded question (PCM16 mono, 24 kHz) about a made-up screen, using the keys in the keychain. `--with live=cascade` picks the model a capability comes from; `--wait 4` adds 4 seconds of silence before the question |
| The microphone and the speaker | `cesium-magic --devicetest` runs both for 3 seconds and reports what the audio engine gave; `--permissions` reports what macOS allows the app |
| The screen as video | `cesium-magic --screentest` encodes the screen for 3 seconds and reports the frames and how long the first took; nothing leaves the process |
| Screen & Talk with the Mac's real microphone, speaker and screen, nothing leaving the Mac | `node magic/kernel/test/serve-moss.ts`, then `cesium-magic --calltest URL screen-talk`; the stand-in server prints what it was sent |
| The keys | `cesium-magic --keytest` sends fn with a key that types nothing and reports whether the app took it |
| Saved keys that are asked for again | `cesium-magic --secrets` lists which secrets the keychain returns, by name and length |
| The kernel against a real cesium server, over each of its wires | `pytest tests/programs/test_magic.py` |

The kernel's tests use a fake shell and fake servers that do no math: a cesium server with both of its wires, and MOSS-Live, MOSI's other models and ElevenLabs written from their documentation. The fakes are this repository's reading of that documentation. MOSS-Live has since been called with a real key; ElevenLabs has not. The shell's tests cover what can be tested without a device: the wire, how a tap is recognized, how the microphone's sound is resampled and chunked, how long a voice is buffered before playback, and what the island and Home show. The devices themselves are checked with `--devicetest`. Whether the model hears itself through the speakers is checked by ear.

## Not done yet

- **WebRTC over a real network.** With `wire` set to `auto` (the default), a call to a cesium server on this Mac or its local network goes over a WebSocket (`/v1/realtime`), and a call to a server across the internet goes over WebRTC (`/v1/realtime/calls`, Opus over UDP; [plan/WEBRTC.md](../plan/WEBRTC.md) has the measurements behind this). The `wire` setting can also name one outright. WebRTC runs in the kernel (`plugins/lib/cesium-wires.ts`) and has been tested against the server's own WebRTC on one machine only. Long network paths and TURN relays have not been tried.
- **Screen & Talk on a cesium server.** The `cesium` model provides only `realtime`, not `live`, so Screen & Talk cannot use a cesium server. For Talk, the selected text is put into the call's instructions, which PersonaPlex does read. The provider can also send pictures and later changes to the selection in the OpenAI Realtime format; a server that does not take them answers `not_supported`, and the provider closes those streams for the rest of the call. PersonaPlex takes neither.
- **A model on the Mac.** The server is one you run, at an address you give. cesium on Apple silicon is not fast enough for a call yet.
- **The first answer about the screen is late.** On MOSS-Live, an answer starts about 1.5 seconds after a question ends, with or without the screen. The first answer in a call that is shown the screen starts 4 to 8 seconds after the question, however long the call was open before it (`--wait`), and now and then a later answer is that slow too. This is on MOSS-Live's side; meanwhile the island shows the model thinking from the end of a question until its answer starts. The screen is sent at 960 pixels on the long side, the most MOSS-Live accepts, so large text can be read and small text cannot. Cascade answers 2 to 5 seconds after every question. These are single runs against MOSI's and ElevenLabs' own services; the run with a real microphone and a real screen is done by hand.
- **`chat`, and the other ports of the body** (`caret`, `system-audio`, `camera`, `overlay`; see [plan/MAGIC.md](../plan/MAGIC.md)).
