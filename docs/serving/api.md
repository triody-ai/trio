# API reference

This page lists every endpoint a cesium server serves, with its fields,
its answers and the errors it returns.

The server implements OpenAI's API wherever OpenAI has an endpoint for the
job: chat, completions, speech, images, videos and realtime calls. OpenAI's
clients work against it with `base_url="http://localhost:8000/v1"` and any
key.

By default the server asks for no key. A server started with
[`--api-key`](deploy.md#network-and-authentication) asks for it on every
path under `/v1`, as `Authorization: Bearer <key>`, which is the header
OpenAI's clients send. A request without the key gets a 401 with
`"code": "invalid_api_key"`. A call's WebSocket without the key is accepted
and closed at once with code 1008 and the reason.

A server serves one model. The server does not read the `model` field of a
request.

| Endpoint | Served by |
|---|---|
| [`GET /health`](#health), [`GET /ready`](#ready), [`GET /metrics`](#metrics), [`GET /v1/models`](#v1models) | every server |
| [`POST /v1/chat/completions`](#v1chatcompletions) | text models, Qwen3-Omni, Qwen2.5-Omni, Orpheus |
| [`POST /v1/completions`](#v1completions) | the same |
| [`POST /v1/audio/speech`](#v1audiospeech) | Orpheus |
| [`POST /v1/images/generations`](#v1imagesgenerations) | DiT |
| [`/v1/videos`](#v1videos) | MiniMax-H3 |
| [`WS /v1/realtime`](#v1realtime) | PersonaPlex, MiniCPM-o |
| [`POST /v1/realtime/calls`](#v1realtimecalls) | PersonaPlex, MiniCPM-o |

When a request asks for something the model does not make, the endpoint
says so with an error; each endpoint's section below lists these errors.
A MiniMax-H3 server serves the first row and its own `/v1/videos`
endpoints, and returns a plain 404 for the others.

The server serves only the API. The browser pages are in the
[playground](../get_started/playground.md), which is a separate program
and a client of this API like any other.

## Errors

When the server cannot do what a request asks, it returns a 400 (unless
the endpoint names another status) with OpenAI's error object. The same
applies to a body the server cannot read: `the body is not JSON`,
`the body is a JSON object` (it was JSON but not an object), or a body
without the field the endpoint requires.

```json
{"error": {"message": "prompt (7000) plus max_tokens (2000) exceeds the context of 8192", "type": "invalid_request_error"}}
```

The server returns these errors before it runs anything. The `message`
says what to change. Each endpoint below lists the errors a client is
likely to meet.

### Refused sessions

A valid request can still be refused because the server cannot take
another session. The server then returns a 503 before any part of the
answer, whether the request is streamed or not:

```json
{"error": {"message": "the server holds as many sessions as it was told to, and all are taken (cesium serve --sessions)",
           "type": "server_error", "code": "sessions"}}
```

`code` is the reason. None of the reasons is the client's fault, and in
each case the request can succeed on another server, or on this one a
little later. OpenAI's clients retry a 503 on their own.

| `code` | Reason |
|---|---|
| `sessions` | The server already has as many sessions open as it holds (`--sessions`). |
| `memory` | Calls only: the server has no memory for another call beside the calls that are open. |
| `late` | Calls only: with one more call, the open calls would be late. Or the call was let in, but the server found no time to read its prompt within the five seconds a line may ring. |
| `closing` | The server is shutting down. |
| `broken` | The server's engine has stopped. |

A refused session never starts, and the open sessions are not affected.
[Concurrent sessions](deploy.md#concurrent-sessions) explains what
decides each reason.

## /health

The liveness probe: whether the process is worth keeping.

```json
{"status": "ok", "sessions": 3}
```

`sessions` is the number of sessions open now. The server starts
listening only after the model is loaded and warmed up, so the first
answer means the server is up. When the engine cannot continue, the
answer is a 503 with the reason. Only a new process fixes this:

```json
{"status": "broken", "reason": "the engine's loop died: ..."}
```

## /ready

The readiness probe: whether the server takes new sessions. A balancer
uses it to send new sessions elsewhere.

```json
{"status": "ready", "sessions": 3, "room": 61}
```

`room` is how many more sessions the server would accept by count, or
`null` when the server has no limit on the count. When the server would
accept no new session at all, the answer is a 503 whose `status` is
`full`, `closing` (the server is shutting down) or `broken`. Open
sessions do not affect the answer: a full server is as healthy as an
empty one.

`/ready` reports the session limit only. A call can still be
[refused](#refused-sessions) for `memory` or `late` when it arrives.

## /metrics

Counters and histograms in Prometheus' text format: sessions open,
opened, refused and closed; positions handed over and how many of them
were late; how long each batch took.
[Running in production](production.md#metrics) lists every metric and how
to read them.

## X-Request-Id

Every request has a name. If a request carries an `X-Request-Id` header,
the server uses that value; otherwise it generates one. Every answer, on
every endpoint, carries the name back in the same header, and the
server's [session log](production.md#session-log) lists each of the
request's sessions under it.

## /v1/models

```json
{"object": "list", "data": [{
  "id": "Qwen/Qwen2.5-Omni-3B", "object": "model", "owned_by": "cesium",
  "pipelines": ["text", "omni"], "inputs": ["text", "audio", "image"],
  "voices": ["Chelsie", "Ethan"]}]}
```

| Field | Meaning |
|---|---|
| `id` | The model name as given to `cesium serve`. A MiniMax-H3 server always reports `MiniMaxAI/MiniMax-H3`. |
| `pipelines` | What the server makes: `text` (chat and completions), `omni` (spoken answers), `speech` (`/v1/audio/speech`), `image`, `video`, `realtime`. |
| `inputs` | What a chat message may contain: `text`, plus `audio` and `image` for Qwen2.5-Omni. Empty on a server that takes no chat (images, calls). A MiniMax-H3 server reports `text` and `image`: a video's prompt and its keyframes. |
| `voices` | The voices a spoken answer or a call may ask for. Empty when the model has no list. |

The voices above are an example; ask your server for its own list.

## /v1/chat/completions

| Field | Default | Notes |
|---|---|---|
| `messages` | | Required. A list of `{role, content}`. `content` is a string or a list of parts. |
| `stream` | `false` | Stream the answer as server-sent events. |
| `max_tokens` | 256, or the room left in the context | `max_completion_tokens` is accepted too. |
| `temperature` | 1.0 | 0 is greedy decoding. |
| `top_p` | 1.0 | |
| `top_k` | off | |
| `seed` | none | An integer from 0 to 2^63 - 1. A request repeated with the same seed draws the same tokens, and the same speech. Without a seed, every request draws its own. |
| `stop` | none | A string or a list of strings. Text answers only. |
| `ignore_eos` | `false` | |
| `modalities` | text | `["text", "audio"]` asks an omni model for a spoken answer. |
| `audio` | | `{"voice": ..., "format": "wav" or "pcm16"}`. The voice defaults to the server's first voice and is matched without regard to case; the format defaults to `wav`. Audio is 24 kHz, mono, 16-bit. |

### Parts (Qwen2.5-Omni)

```json
{"type": "text", "text": "What does the speaker ask?"}
{"type": "input_audio", "input_audio": {"data": "<base64 WAV>", "format": "wav"}}
{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
```

A clip is a WAV no longer than the audio encoder accepts. A picture is a
data URL; the server does not fetch URLs. The server rotates pictures
upright according to their EXIF orientation and resizes them to the
processor's size.

### The answer

A text answer:

```json
{"id": "chatcmpl-...", "object": "chat.completion", "created": 1794461013, "model": "...",
 "choices": [{"index": 0, "message": {"role": "assistant", "content": "..."}, "finish_reason": "stop"}],
 "usage": {"prompt_tokens": 12, "completion_tokens": 40, "total_tokens": 52}}
```

`finish_reason` is `stop` or `length`. `prompt_tokens` includes the
positions that clips and pictures take.

In a spoken answer, `content` is `null` and the message carries the audio:

```json
"message": {"role": "assistant", "content": null,
            "audio": {"id": "audio_...", "data": "<base64>", "transcript": "..."}}
```

`data` is a complete WAV file for `wav`, and raw PCM16 samples for
`pcm16`.

### Streamed

Each event is `data: <chunk>`, and the last event is `data: [DONE]`. A
chunk is OpenAI's `chat.completion.chunk`. Every chunk between the first
and the last also has a `modality` field, `"text"` or `"audio"`, that says
what it carries.

```text
data: {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}], ...}
data: {"choices": [{"index": 0, "delta": {"content": "A page"}, "finish_reason": null}], "modality": "text", ...}
data: {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], ...}
data: [DONE]
```

In a spoken answer, the text comes in `delta.audio.transcript` and the
sound in `delta.audio.data`, in separate chunks:

```text
data: {"choices": [{"delta": {"audio": {"id": "audio_...", "transcript": "A page"}}, ...}], "modality": "text", ...}
data: {"choices": [{"delta": {"audio": {"id": "audio_...", "data": "<base64>"}}, ...}], "modality": "audio", ...}
```

The speech runs a little behind the text, so its last chunks may arrive
after the text has finished. With `wav`, every audio chunk is a complete
WAV file with its own header, so a player can play each chunk as it
arrives. With `pcm16`, the chunks are raw samples to append.

### Errors (400)

| Message | When |
|---|---|
| `messages must be a list of objects with a role` | |
| `a content part must be an object` | |
| `video input is not supported` | A video part, for any model. |
| `<model> takes no clips or images (Qwen2.5-Omni does: ...)` | An `input_audio` or `image_url` part sent to a model without an encoder for it. |
| `input_audio needs base64 WAV in data`, `input_audio.format must be wav` | |
| `a clip is longer than the N s the encoder takes`, `a clip is too short to hear` | |
| `image_url must be a data URL (data:image/png;base64,...)`, `image_url does not hold an image`, `image_url holds an image too large to decode` | |
| `<model> does not speak (an omni model does: ...)` | `modalities` asks for audio from a model without a talker. |
| `stop strings cannot cut speech` | `stop` together with audio. |
| `audio.format must be wav or pcm16` | |
| `audio.voice must be one of [...]` | `GET /v1/models` lists the voices. |
| `seed must be a whole number from 0 to 2^63 - 1` | |
| `prompt (N) plus max_tokens (M) exceeds the context of L` | A request without `max_tokens` gets the room left in the context, and gets this error only when its prompt alone fills the context. |
| `prompt (N) leaves the talker no room in its context of L`, `the user turns (N) leave the talker no room ...` | A spoken answer whose prompt is too long for the talker. |
| `server has no language model` | The server serves images or calls. |

## /v1/completions

| Field | Default | Notes |
|---|---|---|
| `prompt` | | Required. A string, or a list of token ids. No chat template is applied. |
| `stream`, `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stop`, `ignore_eos` | | As for chat. |

```json
{"id": "cmpl-...", "object": "text_completion", "created": 1794461013, "model": "...",
 "choices": [{"index": 0, "text": "...", "finish_reason": "length"}]}
```

When streamed, each event is the same object with a piece of the text,
followed by `data: [DONE]`.

Errors: `prompt is a string, or a list of token ids`; `prompt (N) plus
max_tokens (M) exceeds the context of L`; `server has no language model`.

## /v1/audio/speech

| Field | Default | Notes |
|---|---|---|
| `input` | | Required. The text to speak. |
| `voice` | `tara` | A voice the checkpoint was trained with. |
| `response_format` | `wav` | `wav` or `pcm`. |
| `temperature`, `top_p`, `repetition_penalty` | 0.6, 0.8, 1.3 | |

The response body is the audio, streamed as it is generated: 24 kHz,
mono, 16-bit, as `audio/wav` or `audio/pcm`. The header of a streamed WAV
cannot know the length, so it declares a length that means "until the
stream ends". Every sample has a deadline, counted from a playback start
0.3 s after the request arrives.

Errors: `input is the text to speak`; `response_format must be wav or
pcm`; `temperature, top_p and repetition_penalty are numbers`; `server
has no speech pipeline`.

## /v1/images/generations

| Field | Default | Notes |
|---|---|---|
| `prompt` | | Required. An ImageNet class index. |
| `n` | 1 | |
| `seed` | none | Picture `i` is drawn from `seed + i`. Without a seed, pictures come from the server's own generator and are not repeatable. |

```json
{"created": 1794461013, "data": [{"b64_json": "<base64 PNG>"}]}
```

Errors: `prompt must be an ImageNet class index`; `n and seed are whole
numbers`; `server has no image pipeline`.

## /v1/videos

### POST /v1/videos

The body is JSON, or a form (`multipart/form-data`) when the request
carries files.

| Field | Default | Notes |
|---|---|---|
| `prompt` | | Required. |
| `seconds` | 124 frames, about 5 s | 5 to 15. |
| `size` | 16:9, or the aspect of the first keyframe | `"1344x768"`: width, then height. |
| `seed` | 0 | |
| `n` | 1 | 1 to 8 draws; draw `i` uses `seed + i`. |
| `image`, `last_image` | none | Keyframes (fl2va). A file in a form; in JSON, base64, either bare or as a data URL. |
| `references` | none | ref2va, forms only: files, one field each, in the order the prompt names them. Each is a picture, a sound or a video, told by its file extension. |
| `deadline` | none | Seconds from now. Videos with a deadline are scheduled first, earliest deadline first, one denoising step at a time. |

The answer is the video object. With `n` above 1, it is a list of the
draws, `{"object": "list", "data": [...]}`, each a video object:

```json
{"id": "5f0c...", "object": "video", "model": "MiniMaxAI/MiniMax-H3", "status": "queued", "progress": 0,
 "created_at": 1794461013, "seconds": "5.167", "size": "1344x768", "task": "t2va"}
```

`task` is `t2va`, `fl2va` or `ref2va`, decided by what the request
carries.

Errors (400), as `{"error": {"message": ...}}`: `a video needs a prompt`;
seconds outside 5 to 15; a size the model does not make; `n is 1 to 8
draws, not N`; `a video has keyframes (fl2va) or references (ref2va), not
both`; ``this server makes t2va and fl2va; ref2va is served by `cesium
serve --ref2va` ``; `this server makes ref2va: give references`;
references the model does not take; a picture that cannot be read.

### GET /v1/videos/{id}

The video object as it is now. `status` goes from `queued` to
`in_progress`, then to `completed`, `failed` (with `error.message`) or
`cancelled`. `progress` runs from 0 to 100 and advances once per
denoising step. An unknown id is a 404.

### GET /v1/videos/{id}/content

The mp4, as `video/mp4`, streamed as it is made. It is a fragmented mp4,
written one clip at a time, that plays from its first bytes. The request
waits for the first clip and then streams until the video is complete,
so a client can open it as soon as it has posted the video. A failed or
cancelled video is a 409.

### DELETE /v1/videos/{id}

Cancels the video at its next step, together with every other draw of
the same request. The answer is the video object.

## /v1/realtime

A full-duplex call over a WebSocket, using the event shapes of OpenAI's
Realtime protocol. A WebSocket suits a client close to the server: a
voice-agent framework, a telephony gateway, a benchmark. A browser across
the internet should call over [WebRTC](#v1realtimecalls) instead.

Every message is a JSON object with a `type`. Audio in both directions is
PCM16, mono, base64-encoded, at the rates the server announces when the
socket opens. Both directions flow at the same time.

Two models take calls:

- [PersonaPlex](../cookbook/personaplex.md) outputs one frame of audio for
  every frame it hears, and stops talking on its own when the caller
  talks over it.
- [MiniCPM-o](../cookbook/minicpm-o.md) answers each second of input with
  a second of sound or with silence, can be shown camera frames, and can
  be asked to stop.

The `session.created` event below says which kind of model the server
has.

A server without a full-duplex model accepts the socket and closes it at
once, with code 1008 and the reason. A MiniMax-H3 server has no such
route, so the WebSocket handshake fails with HTTP 403.

The server answers every client message. `session.created` lists what the
model can do before the client asks; anything the client asks beyond that
gets an error event, and the call continues.

### session.created

The server sends this event as soon as the socket opens:

```json
{"type": "session.created", "session": {
  "object": "realtime.session", "model": "nvidia/personaplex-7b-v1", "voices": ["NATF0", "NATF1"],
  "capabilities": {"audio_output": true, "supports_overlapping_speech": true,
                   "turn_detection": false, "user_transcription": false, "message_truncation": false,
                   "mutable_instructions": false, "mutable_chat_context": false, "mutable_tools": false,
                   "manual_function_calls": false, "auto_tool_reply_generation": false},
  "input_audio": {"rate": 24000, "frame": 1920}, "output_audio": {"rate": 24000},
  "video": null, "cancel": false}}
```

| Field | Meaning |
|---|---|
| `capabilities` | What the model supports, in the terms voice-agent frameworks use (LiveKit's `RealtimeCapabilities`), so a client knows what it may use without trying it. |
| `input_audio` | `rate`: the sample rate to send the microphone at. `frame`: the samples in one frame. PersonaPlex: 24000 and 1920 (80 ms). MiniCPM-o: 16000 and 1600 (100 ms). |
| `output_audio` | `rate`: the sample rate of the audio the server sends. |
| `video` | `null`, or `{"rate": 1.0}`: the model sees, and is shown the latest camera frame this many times a second (MiniCPM-o). |
| `cancel` | Whether `response.cancel` is supported (MiniCPM-o) or refused (PersonaPlex). |

### What the client sends

| `type` | Meaning |
|---|---|
| `session.update` | Starts a call. `session` holds `voice` (default: the server's first voice), `instructions` (the model's role; default: none for PersonaPlex, MiniCPM-o's own for MiniCPM-o) and `temperature` (default 0.7). The call may be [refused](#refused-sessions): the server sends an `error` with `"retryable": true` and closes the socket with code 1013 (try again later). |
| `input_audio_buffer.append` | `audio`: microphone audio, sent as it is captured. Pieces may be any size; the server cuts them into frames of `input_audio.frame` samples on its own clock. |
| `input_image_buffer.append` | For a model that sees: `image`, a base64 JPEG or PNG of the current camera view. A client may send as often as it likes; the model is shown the latest image. |
| `response.cancel` | For a model that can be stopped: the caller has heard enough of the current answer. The model produces nothing more of the turn, and the server answers `response.cancelled`. Audio already sent but not yet played is the client's to drop. |
| `input_audio_buffer.commit` | Hangs up: the audio sent so far is processed, and the call ends when the model has answered it. Closing the socket also ends the call, immediately. |

Any other message gets an `error` with code `not_supported`, and the call
continues. This covers a `session.update` during a call (a call keeps the
settings it started with), `response.cancel` to a model that stops on its
own, an image to a model that does not see, and events the model has no
use for (`conversation.item.create`, a tool result). Audio sent when no
call is open is dropped without an error; clients often send a little
audio just after hanging up. After a call ends, the same socket can start
another call with another `session.update`.

### What the server sends

| `type` | Meaning |
|---|---|
| `session.created` | When the socket opens: the model and what it can do (above). |
| `session.updated` | The call is picked up: the model has read its instructions, and it answers the caller from the next frame on. Carries `session.id` and `session.voice`. It arrives a few tens of milliseconds after `session.update` on a server with room; the caller should start speaking after it, not before. If the server has not read the prompt within five seconds, it refuses the call after all (`late`, code 1013). Later `session.updated` events report the call's timing (below). |
| `response.output_audio.delta` | `delta`: the model's audio. PersonaPlex sends one frame for every microphone frame, whether or not the model is talking. MiniCPM-o sends audio only while it speaks, and nothing while it listens. |
| `response.output_audio_transcript.delta` | `delta`: a piece of the model's speech as text. |
| `response.cancelled` | The reply to `response.cancel`: the turn was cut. The call continues. |
| `error` | See below. |
| `response.done` | The call is over. |

### A call's errors

```json
{"type": "error", "error": {"message": "...", "type": "invalid_request_error", "code": "not_supported", "retryable": false}}
```

`code` names the error. `retryable` says whether making the same call
again is worth it: on this server a little later, or on another server.

| `code` | `retryable` | Cause | What happens to the call |
|---|---|---|---|
| `sessions`, `memory`, `late`, `broken` | yes | [Refused](#refused-sessions). | It never started; the socket closes with 1013. |
| `closing` | yes | The server is shutting down. | It ends; the socket closes with 1013 if the call was refused, 1001 if it was cut off. |
| `not_supported` | no | The client asked for something this model does not do. | It continues. |
| `invalid_event` | no | The client sent something the server cannot read or use: not JSON, no `type`, audio that is not base64, an image that does not decode, a voice the model does not have. | It continues. If the `session.update` was rejected, the socket waits for another one. |
| `idle` | no | No audio for `--idle-timeout` seconds (default 300). A socket that never starts a call counts as silent too. | It ends; the socket closes with 1008. |
| `session_expired` | no | The call has lasted `--max-session-seconds`, on a server that sets it. | It is hung up as if the client had hung up: the server waits up to two seconds for the model to finish, sends `response.done`, and closes the socket with 1000. |
| `failed` | no | The engine failed the call; `message` says how. | It ends. |

A client that stops reading the server's events, leaving two seconds of
the model's output unread, is disconnected without an error event, since
it is not reading: the socket closes with 1008.

### Frame timing

The client only has to send its microphone audio as it is captured. The
server runs one frame clock for all calls. On each tick it takes one
frame from every call, and the frames of one tick run as one batch. If a
call is slightly short of a frame at a tick, the server fills the gap
with silence rather than leave the call out of the batch.

Two fields of later `session.updated` events report where a call stands
on that clock. A client may ignore both.

| Field | Meaning |
|---|---|
| `session.audio_start_ms` | The offset between where the call's audio starts on the server's frames and where the client counts it from. Negative by the silence the server has inserted; positive by the audio it has dropped (a burst that arrived after a tick the call missed). A client that aligns the model's answer with what it sent shifts by this amount. Sent whenever it changes. |
| `session.frame_early_ms` | How long the call's frames wait for the tick. A client that delays its frames by this much, once (by dropping that many milliseconds of samples), is answered that much sooner. |

For a model that outputs one frame for every frame it hears (PersonaPlex),
the answer to a frame is due one frame time after the frame was given.

### Server shutdown

A server that is told to stop [waits for its calls](deploy.md#stopping-a-server).
It tells each call how long it has, once, in a `session.updated` event:

| Field | Meaning |
|---|---|
| `session.closing_ms` | The server is shutting down and will cut the call off in this many milliseconds if it is still open. A client that can end the conversation gracefully should do so now; one that cannot may ignore it. |

A call still open when the time is up gets the `closing` error
([above](#a-calls-errors)): the server went away, and another server can
take the call.

## /v1/realtime/calls

A call over WebRTC, set up the way OpenAI's Realtime API sets one up from
a browser. It is the same call as [/v1/realtime](#v1realtime) on a
different transport: the same events, the same admission rules and the
same errors.

Across the internet, a WebSocket call falls behind. A WebSocket runs on
TCP, and on a long path one lost packet holds back every packet after it
until it is resent. The microphone frames then arrive hundreds of
milliseconds late all at once, and the call misses the ticks they were
for. WebRTC carries the audio over UDP, where a lost packet is simply
lost and nothing after it waits. The server puts silence in place of the
lost audio, so the call keeps its timing. The browser absorbs jitter on
the downstream audio, conceals lost packets and cancels the echo of the
caller's room.

### Setting up a call

`POST` the caller's SDP offer. The answer is the server's SDP, with status
`201`, type `application/sdp`, and the call's URL in `Location`:

```js
const pc = new RTCPeerConnection({ iceServers: [{ urls: "stun:stun.cloudflare.com:3478" }] });
pc.addTrack(microphone.getAudioTracks()[0], microphone);
const events = pc.createDataChannel("oai-events");
pc.ontrack = (e) => { audio.srcObject = e.streams[0]; };
await pc.setLocalDescription(await pc.createOffer());
// wait for ICE gathering to complete: the server does not trickle
const answer = await fetch("http://localhost:8000/v1/realtime/calls", {
  method: "POST", headers: { "Content-Type": "application/sdp" }, body: pc.localDescription.sdp,
});
await pc.setRemoteDescription({ type: "answer", sdp: await answer.text() });
events.onopen = () => events.send(JSON.stringify({ type: "session.update", session: { voice: "NATF2" } }));
```

The body is the offer as `application/sdp`, or `multipart/form-data` with
the offer in `sdp` and the session settings in `session` (a JSON object,
the same as `session.update` would hold). With `session`, the call starts
as soon as the data channel opens, with no further event.

| Status | Cause |
|---|---|
| 400 | The offer has no audio (`the offer has no audio to call with`), cannot be parsed (`the offer cannot be read: ...`), or `session` is not JSON (`session is a JSON object`). |
| 404 | The server has no full-duplex model. |
| 415 | The body is neither `application/sdp` nor `multipart/form-data`. |
| 501 | aiortc is not installed. The `duplex` and `minicpm-o` extras install it. |

### Media and events

- **Audio** is one Opus track in each direction. The caller's microphone
  counts from the moment the call is picked up (`session.updated` with its
  `voice`); audio from before that is not answered. The model's audio is
  a track that plays from the start of the call and is silent until the
  model speaks.
- **Video**, for a model that sees, is a video track the caller offers
  next to the audio. The model is shown the latest frame of it, the same
  way as an image sent in an event.
- **Events** are JSON messages on the data channel the caller opens, and
  are the events of [/v1/realtime](#v1realtime): `session.created` first,
  `session.update` to start, then `session.updated`,
  `response.output_audio_transcript.delta`, `response.cancel` and
  `response.cancelled`, `error`, `response.done`. The audio travels on
  the tracks, so `input_audio_buffer.append` and
  `response.output_audio.delta` are not used. After a `response.cancel`,
  the server also drops the audio its track has not yet played.
- **Hanging up** is closing the peer connection or the data channel.
  Where a WebSocket call would be closed with a code, the server closes
  the peer connection after the `error` event that gives the reason. A
  caller whose connection is not established within 30 seconds is
  dropped.

### A way to the server

WebRTC needs UDP between the caller and the server. A server with an
address the caller can reach, and UDP open, needs nothing more. A server
that cannot be reached over UDP needs a TURN relay that can be: for
example a pod behind a TCP proxy, a node behind a login node, or a
machine behind a firewall that only lets TCP in. Name the relay when the
server starts:

```bash
cesium serve nvidia/personaplex-7b-v1 --ice-server 'turn:USER:PASS@relay.example.com:3478?transport=tcp'
```

The server reaches the relay over TCP, which costs nothing between two
data centers; the caller reaches the relay over UDP, which is what
matters across the internet. The caller's browser needs a STUN server to
find its own public address, which the relay then lets through.
`--ice-server` can be given more than once.

Without `--ice-server`, the server asks a public STUN server
(`stun.l.google.com:19302`) for its own public address, once per process.
If that server does not answer within a second, the server stops asking
and offers only its own addresses, rather than keep every caller waiting
on a network that lets no UDP out.
