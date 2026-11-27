# cesium-magic: Live Intelligence on a Mac

2026-11-25 · branch `demo` · the first version is in `magic/`; see "Progress" at the end

Marks: **[checked]** checked against the source or the code. **[estimate]** my own reasoning, not measured. **[unchecked]** not looked up.

## Summary

Press a key and talk to your Mac. It sees your screen and where you are pointing, answers aloud, and you can interrupt it at any time.

## Why

A cesium release has to convince two groups, and each wants something different:

| Who | Wants | Given by |
|---|---|---|
| Professional users, who vouch for it in production | How many sessions one card keeps on time | The benchmark (`plan/FIRST-DEMO.md`, `plan/BENCH.md`) |
| Ordinary developers and product enthusiasts, who give stars | To feel for themselves what Live Intelligence is | cesium-magic |

cesium-magic does not prove concurrency. It only shows what Live Intelligence is.

The product requirements come from three phrases in an article: Less Prompt (less input, and less like a prompt), More Results (answers carry enough information), More Connect (answers are about me). Here that means the user writes no prompt: what is on the screen and where the user points are the context.

## What the release does

One general ability, not split into scenarios. Asking questions during an interview, while explaining a chart, reading a paper or watching a video are things users do with it; they go into the demo video as shots and are not built as features.

The ability has three levels. The release does the first:

| Level | What it does | When |
|---|---|---|
| Talk | Looks at the screen and holds a live voice conversation with you | Release |
| Point | Points at things on the screen while it talks | Later. Needs a model that can output positions [unchecked] |
| Do | Operates the Mac for you while it listens, and stops when you say it got something wrong | Last. Models that operate a UI in real time are not yet reliable [estimate] |

### How it differs from Voxt

Voxt is a separate Mac app in `Voxt/` in the sglang-omni repository [checked]: dictation, translation, rewriting (select text and say "explain this", and the answer appears in a card), notes and meetings. Its interaction is "press, speak, press again", and the result is a piece of text.

The result of cesium-magic is a conversation: it speaks, it can be interrupted, and it sees the screen. The two overlap in area but are different things. Dictation is not the focus, and cesium-magic does not compete there.

## Interaction

- Press a key to start; press it again or press Esc to end. The microphone stays open in between.
- No push-to-talk: that makes it a walkie-talkie and loses what full duplex gives (a quick "mm-hm", interrupting just by speaking).
- The cost is a weaker sense of privacy, so the state on the island must be visible at a glance.

### The island

The island shows only things with live state, following Apple's Dynamic Island.

| Moment | What the island shows |
|---|---|
| Idle | Nothing; the notch is just the notch |
| Connecting | A small strip opens out of the notch, with a faint breathing animation |
| In a call | Two waveforms: you on the left, the model on the right |
| The model is looking at the screen | An extra small mark: the picture is being sent |
| Refused or disconnected | One line with the reason, withdrawn after a few seconds |
| Ended | Back into the notch |

Hovering opens one more level: which server it is connected to, the server's state (`/ready`, `/metrics`), the call's duration, and whether any frames were late. Usage goes on the settings page.

"Refused" is specific to cesium: the server promises to be on time or to refuse (`plan/PRODUCTION.md`). The island says so plainly.

### Look

Jobs's standard. Very few colours. A glow like Apple Intelligence's appears only while a call is on, and only around the pointer or the selection. Plugins do not drive the glow: the shell draws it from the state of the streams (one look while the microphone is open, another while the speaker is playing), so every feature looks the same without trying.

## Architecture

Principles: **features are decoupled; there is one shared layer of model capabilities; each feature only assembles capabilities; everything can be hot-plugged.** Hot-plugging is for a later build mode: creating new kinds of interaction from inside a live conversation.

### Where it lives

`magic/` in the repository, a separate program like `playground/` and `integrations/livekit/`: it does not import cesium and reaches a server only through its API.

### Two processes

| | Is | Handles |
|---|---|---|
| Shell | Native Swift | What has to follow the device clock: capture, echo cancellation, buffered playback, picture encoding; and the keys, the pointer, the island and the glow |
| Kernel | Cordis, running in a headless Node | Services and plugins, with hot reload |

- Not Electron: it would do badly at the new glass material, the glow that follows the pointer, the notch geometry and memory use while resident [estimate], and reading the selection, detecting keys and capturing the screen have to be native anyway.
- Not built on DeepSeek Harness: its core abstraction is the turn (one request, a few tool calls, written to a session log) [checked], and a full-duplex call has no turns. Both are Cordis, though, so a later build mode can plug dsh in as a plugin that provides a coding agent.
- Bytes between the two ends can pass through the kernel, where plugins can read and write them. 24 kHz mono is 48 KB per second; one pass through Node probably adds a few milliseconds [estimate].

### What Cordis gives

Read: dsh's `docs/cordis-primer.md` and `docs/architecture.md` [checked]. Not read: Cordis's source and paper [unchecked].

| Needed | What it is in Cordis |
|---|---|
| A shared model layer | Services: registered on the context by name; users do not import the implementation |
| Features as assembly | Plugins: `inject` declares which services a plugin needs, and `apply(ctx)` wires them together |
| Hot-plugging | Every registration is a revocable side effect, rolled back automatically on unload |

A plugin does not start while a service it `inject`s is missing. So "a feature is available only when the server serves what it needs" takes no extra code.

### Streams

All services pass one kind of thing to each other, so anything can connect to anything. Features are therefore short, and an agent can generate them reliably. The definition is the same as the engine's Stream: what it carries, a clock, and five operations.

```ts
type Chunk = { at: number; data: Uint8Array | string }

interface Stream {
  kind: 'audio' | 'image' | 'text'
  rate?: number
  read(): AsyncIterable<Chunk>
  append(chunk: Chunk): void
  close(): void
  truncate(at: number): void
}
```

- **Every element carries a time, on one clock for the whole app.** Audio has a fixed rate; pictures and selections do not. With a time on every element, a fixed rate is just a stream whose times happen to be evenly spaced, and there is no need for two kinds. The shell stamps the time at the moment of capture. For audio, each small chunk carries a start time, not each sample. "Where was the user pointing when they said 'this'" is then a comparison of two numbers.
- **One format per kind, three in all.** Audio is 24 kHz mono PCM (what `/v1/realtime` accepts now), a picture is a JPEG, text is UTF-8. There is no format negotiation; any conversion happens at the edge, in a provider or in `rtc`, where features do not see it.
- **A one-off value is also a stream**: one with a single element, already closed. A selection has the same type as the microphone, and a selection does change during a call anyway.
- **truncate cuts by time**: on an interruption, everything after that moment that has not been played is dropped.
- **Streams do not carry everything.** Only what a model reads or writes is a stream. Things that drive plugins, such as key presses, are Cordis events.

This is all that is fixed for now, and it is marked unstable. It will be frozen once the first feature and two providers (`cesium`, `cascade`) are written with it; after that it does not break existing plugins.

### Three roles (following dsh's seam)

| Role | Is | Example |
|---|---|---|
| Capability definition | An interface, itself a plugin | `realtime`: a call, streams in and out |
| Provider | A plugin that implements the interface; there can be several | `cesium`, `openai-realtime`, `cascade` |
| User | A feature plugin | "Live conversation" |

All three can be hot-plugged, and they are also what build mode can create.

`cascade` is the test of this design: it builds a call out of `transcribe`, `chat` and `speak`, as another provider of `realtime`. A full-duplex model and VAD + ASR + TTS are two implementations of one interface, and a feature cannot tell them apart.

### The body (services the shell provides)

The only layer that cannot be hot-plugged: a new sense needs Swift code and ships only with a new shell. So it has to be complete from the start, and this list is a long-term API that must not change casually.

| Service | Is | Release |
|---|---|---|
| `hotkey` | Key presses and releases | Yes |
| `mic` | The microphone's audio stream, echo-cancelled | Yes |
| `speaker` | Takes an audio stream and plays it; can be flushed at once (on an interruption) | Yes |
| `screen` | A stream of the screen | Yes |
| `selection` | The selected text, as a text stream | Yes |
| `island` | Shows one activity in progress | Yes |
| `rtc` | A WebRTC connection: the provider writes the signalling in TS, and hands the streams to the shell to carry | Yes (for cloud servers) |
| `caret` | Types text at the cursor | Later |
| `system-audio` | The sound the system is playing | Later |
| `camera` | A stream of the camera | Later |
| `overlay` | Draws on the screen: highlights, a second pointer | Later (the "Point" level) |

The pointer has no service of its own: the cursor is captured with the screen, and the model sees where you point in the picture, as a person would.

`rtc` is required: audio across the internet cannot go over a WebSocket. `plan/WEBRTC.md` measured it: one lost packet holds up everything after it. A WebSocket is used only when the server is on the same machine or the same LAN.

### The model layer (capabilities)

No model names appear here. It is the same table as `python/cesium/catalog.py`: the `cesium` provider asks the server at its URL what it serves, and registers a capability for each endpoint the server has.

| Capability | Is | cesium endpoint |
|---|---|---|
| `realtime` | A call: some streams in, some streams out | `/v1/realtime` (WebSocket), `/v1/realtime/calls` (WebRTC) |
| `transcribe` | An audio stream into a text stream | None yet |
| `speak` | Text into an audio stream | `/v1/audio/speech` |
| `chat` | Text and pictures in, a text stream out | `/v1/chat/completions` |

The release needs only `realtime`. Usage is not a service but an event: a call's start and end carry the counts, and the settings page listens for them.

### The first feature

Only its shape; the name is not decided:

```ts
export const inject = ['hotkey', 'mic', 'screen', 'selection', 'speaker', 'realtime']

export function apply(ctx) {
  ctx.hotkey.tap('right-option', () =>
    ctx.realtime.call({ hear: [ctx.mic, ctx.screen], about: ctx.selection, say: ctx.speaker }))
}
```

The test: this feature must be an ordinary plugin with no privileges. If it needs a back door to be written, the services are cut wrong.

### Settings page

Three things: features (which plugins are on), servers (each provider's URL and key), and usage.

## On-device

The interface is written first; a local server is one the user runs: the `cesium` provider's URL is set to `http://127.0.0.1:<port>`, and the app does not start or manage the engine.

Current state [checked]: on Apple silicon cesium runs the torch reference kernels, and the install docs say this is "enough to try a small text model and to develop". One rough test of Orpheus-3B on an M2 with 16 GB gave about 1 tok/s (only 6 tokens generated, including warm-up, with the machine swapping); speaking in real time needs about 80 tok/s [estimate]. Real time on a Mac needs a fast path for Apple silicon in the engine plus quantized weights, which is a separate line of work. Voxt's local speech also uses a separately written native MLX runtime (`sglang_omni_mlx/native`) [checked].

Until real time is measured on a Mac, "runs locally on your Mac" does not go into any announcement.

## What the engine needs

What is not served yet can be added. This app forces the following:

- **`realtime` takes pictures and opening text.** Today `/v1/realtime` takes only audio, and a call's `session.update` carries only `voice` and `instructions`, at the start [checked]. The screen stream and the selection need to get into the call. This is the first ROADMAP item, "Live audio and video in", and this app is the client it lacks.
- **A model that sees, hears and is smart enough.** PersonaPlex cannot see the screen and speaks only English. Candidates: Qwen2.5-Omni (takes speech and pictures and outputs speech today, through `/v1/chat/completions`), MiniCPM-o 4.5 (`plan/DUPLEX.md`), WeMM-Video with a TTS (text output only; whether it streams [unchecked]).
- **Streaming ASR**, for `transcribe` and `cascade`.

## Open questions

- **When to freeze the stream type.** The shape is set (see "Streams") but no real plugin has used it yet.
- **How to do echo cancellation and WebRTC in Swift.** The largest piece of the shell. Electron has both ready-made; a native app has to solve them itself.
- **Whether the model is smart enough and fast enough.** This decides everything: a right answer within 300 ms is magic, a wrong one after two seconds is a toy. It can be checked before writing the app, with the playground and a cloud card; not done yet.
- **First launch.** Three permissions: microphone, accessibility, screen recording. Signing and notarization need an Apple developer account.
- **The Cordis API is unstable** (its own README says so), so it has to be pinned or vendored. The app has to ship a Node runtime.
- **Hot-loaded plugins have full permissions.** A plugin generated from speech can read the screen, the microphone and API keys, so loading one needs a manual confirmation step.
- **Which key to use.**

## Progress

2026-11-25, first version, in `magic/` (how to run it and how to write a plugin: `magic/README.md`).

Done and tested:

- Kernel: streams, the wire protocol, the five ports of the body, calls, the loader (hot reload, a plugins folder, secrets never written to disk), the `cesium` provider, the `talk` feature, usage. 19 tests, against a fake server that does no math.
- Kernel against the real server code: `tests/programs/test_magic.py` starts a server the way `cesium serve` does, on a CPU with the tests' tiny PersonaPlex; it connects, answers frame by frame, and after hang-up the server lets go.
- Shell: the wire, how a tap is recognized, resampling and chunking of the microphone's sound, buffering before playback, the island's states; 14 tests. The island, the glow, the icon and the settings page were rendered with `--snapshot` and inspected.
- The whole path: `cesium-magic --selftest URL`, the real shell binary with the real kernel, the microphone replaced by a tone and the speaker by a counter, completes a call.

Measured on this Mac:

- The real microphone and speaker (`cesium-magic --devicetest`): with voice processing on, 149 of 150 chunks arrived in 3 seconds, and the speaker played sound. In the first version this was broken: the audio engine failed to start with -10875. The cause: with voice processing on, the mixer has to be connected to the output explicitly, the sample rate has to be the output device's, and the format has to be built by hand; passing back the format object the output node reports does not work either. None of this is documented; it was found by trying one option after another.

Done, still to be tried by hand:

- How well echo cancellation works (whether the model hears itself through the speakers).
- Real screen capture (ScreenCaptureKit) and reading the selection (Accessibility).
- The global keys, the island's position on the notch, the glow that follows the pointer.
- ElevenLabs Agents: the protocol was written from its docs, and the tests run against a fake server also written from the docs; never run with a real key.

Added after the first version:

- The island is always interactive: with the pointer on it, it first swells, and after 0.4 seconds it opens; outside a call it shows the status and Talk.
- "Settings" is gone, replaced by Home: a sidebar with features, models and other; a feature's page shows which model each of its abilities uses and lets you change it; a model's page configures the connection and shows what it provides and who uses it. The whole window is one piece of Liquid Glass, so the minimum is macOS 26.
- A capability has one provider at a time: choosing a model for a feature turns that model on and turns off the previous one.
- Model `moss` (MOSI's MOSS-Live, full duplex, billed per call minute). Called with a real key; works well.
- Model `elevenlabs` (ElevenLabs Agents, cascaded). The first time it has a key, it creates an agent named cesium-magic in the account.
- Talk is voice only and does not use the screen. Looking at the screen is another feature's job (MOSI's MOSS-VL-Realtime: screenshots plus text questions, text answers; it needs speech recognition and synthesis beside it).
- The pointer no longer has a ring drawn around it: a glow behind the pointer, in its own shape, breathes. The system pointer is drawn above everything, and its colour cannot be changed.
- Keys: after saving, the last four characters and an Edit button are shown; models from the same company share one key.
- The feature `screen-talk` (Screen & Talk) was at first three capabilities in a chain, speech recognition, screen understanding and speech synthesis, each with its own choice of model (changed later, see below). MOSI's three models `moss-asr`, `moss-vl` and `moss-tts` were written from the docs and tested against a fake server written from the docs; never run with a real key. When a feature is turned on, each capability it lacks is given a model automatically (preferring a company whose key is already there).
- Shortcuts are fn plus a letter (Talk is fn+T, Screen & Talk is fn+S). An event tap swallows the key so the letter is not typed into the current text field. Only the keys the features use are intercepted.
- Home is a standard window: native traffic lights, dragging, resizing, and while it is open the app is in the Dock. The glass fills the window, and the system clips the corners.
- Models are organised as "provider → model → advanced settings": the sidebar lists the providers (Cesium, MOSI, ElevenLabs); on a provider's page the key is entered once, with each of its models below. Models have no on/off switch: a model runs while a feature uses it, and stops when no feature does.
- Keys had to be re-entered on every restart, a bug in how they were read: the keychain will not return all items with their contents in one request, and asked that way it returns nothing. Now the names are requested first, then each item's content one by one.
- Config changes are queued and applied one at a time: flipping several switches in the window quickly used to write the config file concurrently, each write overwriting the others.
- Screen & Talk works against the real MOSI service (`--selftest keys screen-talk`: a synthesized question, a drawn picture, the key from the keychain). The first run failed, and two things were found: an account can have only one screen-understanding session at a time, and sending one frame per second fills the session's context within a minute or two (a dozen frames are over 4,000 tokens; the limit is 130,000). Now nothing is sent while the screen is unchanged, and one frame per second only while waiting for an answer; when the session is full or lost, a new one is opened without the user noticing.
- What the kernel logs goes to `kernel.log` beside the config, so why a plugin failed can be looked up afterwards.
- Screen & Talk became one full-duplex call. The three chained models (recognition → looking at the screen → synthesis) measured 4.5 seconds from the end of a question to the first sound, 3 seconds of it uploading the whole recording for recognition; with streaming recognition (ElevenLabs Scribe) it was still 2–3 seconds. MOSS-Live takes a video stream itself, so it is used directly: the microphone and the screen are sent together, the screen encoded as H.264 (the shell uses VideoToolbox, 2 frames per second, 960 on the long side, the most it accepts). Measured against the real service: usually about 1.5 seconds per sentence, the same as without the screen; the first sentence of each call with the screen takes 4–8 seconds (the same when waiting 4 seconds after the key before asking), and now and then a later sentence is slow too. That is on the service's side.
- This needed three additions. Streams gained a kind, `video` (an H.264 byte stream, one frame per element). A port can come in several forms: whether the screen is given as pictures or video is decided by the model that takes the call (`new Call(ports, 'video')`), and the feature does not deal with it. Capabilities gained `live` (hears, sees, speaks), separate from `realtime` (hears, speaks), so that Talk and Screen & Talk can each be bound to their own model.
- Between the end of a question and the start of the answer, the bars on the model's side of the island rise and fall in turn to show that it is thinking: calls have a `thinking` state, set by the model (when MOSS-Live reports "you have finished speaking"), cleared automatically when the first sound of the answer arrives, and also cleared after 15 seconds without an answer. The first sentence's few seconds no longer look like a hang.
- The full path was checked with the real microphone, real speakers and real screen together, against a fake MOSS-Live on this Mac (`test/serve-moss.ts`), so the screen does not leave the computer: audio arrives as one marked frame every 20 milliseconds, the screen at two frames per second, the first a keyframe. The first frame used to wait for the next tick to be encoded, losing half a second; now the first picture is encoded at once, and from asking for the screen to the first frame takes about 0.2 seconds (`--screentest` reports this number). Sending the real screen to the real MOSS-Live has not been run; that step needs the owner to press the key.
- The old chain of three models was not deleted but folded into one model, `cascade` ("a row of models is itself a model"). It also provides `live` and can be chosen in Home; the three capabilities it needs are chosen on its own card. It is not used by default.
- MOSI's speech synthesis is 48 kHz stereo, and was being played as mono, so the voice was half speed and an octave low. The response headers are now read.
- WebRTC is done in the kernel (werift plus Opus), not in the shell: the wire becomes something that can be hot-plugged too, and the `rtc` port is no longer needed. A distant server automatically gets WebRTC, falling back to a WebSocket when WebRTC does not connect.

Where it differs from the design:

- Keys are not a service but an event (`hotkey/tap`), so they are not in `inject`.
- Capabilities have no separate "definition" plugin: a capability is a name plus an interface, and a provider calls `ctx.provide` directly. That way `inject` means exactly "available when someone provides it".
- The settings page knows no plugin in particular: each plugin is a row, and its fields come from its own `defaults`.
- When a capability a feature waits for has no provider, pressing the feature's key makes the island say what is missing (the provider reports `cannot` in its status).

Not done:

- WebRTC over the real internet and through a TURN relay. Tested on this machine against the real server code (aiortc): it connects, sound goes both ways, and the server lets go at once after hang-up. Hanging up must first send `input_audio_buffer.commit` on the data channel; closing only the channel makes the server wait out a timeout of over thirty seconds.
- ElevenLabs. The protocol has been looked up, not written.
- The four ports `caret`, `system-audio`, `camera` and `overlay`.
- The three capabilities `transcribe`, `speak` and `chat`, and the `cascade` provider.
- Notarization and bundling Node. `build.sh --node` can put a standalone Node in the app; not tried.
- On the engine side: `realtime` taking pictures.

## Sources

- Voxt: https://github.com/sgl-project/sglang-omni/tree/main/Voxt
- Cordis: https://github.com/cordiverse/cordis
- DeepSeek Harness: https://github.com/deepseek-ai/deepseek-harness, `docs/cordis-primer.md`, `docs/architecture.md`
- WeMM-Video: https://github.com/Tencent/WeMM-Video
