# The API

The server speaks OpenAI's API where OpenAI has one for the job: chat,
completions, speech, images, videos and realtime. OpenAI's clients work
against it with `base_url="http://localhost:8000/v1"` and any key; the
server asks for none unless it was started with one
([`--api-key`](deploy.md#where-it-listens)), and then everything under
`/v1` asks for it: `Authorization: Bearer <key>`, which is what OpenAI's
clients send. Without it a request is a 401, and a call's socket is
taken up and closed at once, with code 1008 and the reason.

A server serves one model. The `model` field of a request is not read.

| Endpoint | Served by |
|---|---|
| [`GET /health`](#health), [`GET /ready`](#ready), [`GET /metrics`](#metrics), [`GET /v1/models`](#v1models) | every server |
| [`POST /v1/chat/completions`](#v1chatcompletions) | text models, Qwen3-Omni, Qwen2.5-Omni, Orpheus |
| [`POST /v1/completions`](#v1completions) | the same |
| [`POST /v1/audio/speech`](#v1audiospeech) | Orpheus |
| [`POST /v1/images/generations`](#v1imagesgenerations) | DiT |
| [`/v1/videos`](#v1videos) | MiniMax-H3, Self-Forcing |
| [`WS /v1/realtime`](#v1realtime) | PersonaPlex, MiniCPM-o |
| [`POST /v1/realtime/calls`](#v1realtimecalls) | PersonaPlex, MiniCPM-o |

A server asked for what its model does not make says so, in each
endpoint's refusals below. A MiniMax-H3 server has its own endpoints and
the first row, and no others: the rest are a plain 404 there. So has a
Self-Forcing server.

The server serves the API and nothing else. The pages for a browser are
the [playground](../get_started/playground.md), a client of this API like
any other.

## Errors

A request refused for what it asks gets a 400, unless its endpoint names
another status, and OpenAI's error shape. So does one the server cannot
read: a body that is not a JSON object, or one without what its endpoint
is asked with.

```json
{"error": {"message": "prompt (7000) plus max_tokens (2000) exceeds the context of 8192", "type": "invalid_request_error"}}
```

A refusal comes before anything runs, and its `message` says what to
change. Each endpoint below lists the refusals a client is likely to
meet.

### Refused at the door

A request with nothing wrong with it may still find the server unable to
take it. That is a 503, before a byte of an answer, streamed or not:

```json
{"error": {"message": "the server holds as many sessions as it was told to, and all are taken (trio serve --sessions)",
           "type": "server_error", "code": "sessions"}}
```

`code` says why, in a word. None is the client's doing, and each is
answered by another server, or by this one a little later; OpenAI's
clients try a 503 again on their own.

| `code` | |
|---|---|
| `sessions` | As many sessions are open as the server holds (`--sessions`). |
| `memory` | A call: the server has no memory for it beside the calls that are open. |
| `late` | A call, or a video played as it is made: with it, the ones that are open would be late; or a call was let in, and the server found no time to read its prompt while a line may ring. |
| `closing` | The server is shutting down. |
| `broken` | The server's engine has stopped. |

A session that is refused was never begun, and the sessions that are open
do not hear of it. [Fitting a machine](deploy.md#sessions-at-once) has
what decides each.

## /health

Whether the process is worth keeping: what a liveness probe asks.

```json
{"status": "ok", "sessions": 3}
```

`sessions` is the sessions open now. The server listens only once the
model is loaded and warm, so the first answer means it is up. Once its
engine cannot go on, the answer is a 503 that says why, and nothing mends
it but a new process:

```json
{"status": "broken", "reason": "the engine's loop died: ..."}
```

## /ready

Whether the door is open: what a readiness probe asks, and a balancer
before it sends new sessions elsewhere.

```json
{"status": "ready", "sessions": 3, "room": 61}
```

`room` is how many more sessions the server would take by their number,
`null` when it holds as many as come. When none would be let in, whoever
came, the answer is a 503 whose `status` says which it is: `full`,
`closing` (the server is shutting down) or `broken`. The sessions that
are open are not its concern: a full server is as healthy as an empty
one.

It is the door seen from outside and promises no more than the door: a
call may still be [refused](#refused-at-the-door) for its memory or its
time when it comes.

## /metrics

What the server has seen, in Prometheus' format: sessions open, opened,
refused and over; what was handed over and what of it came after its
time; what a batch took. [In production](production.md#metrics) lists
every metric and how to read them.

## X-Request-Id

Every request has a name. A request that comes with an `X-Request-Id`
header keeps it; one that does not is given one. The answer carries the
name back in the same header, on every endpoint, and the server's log has
[a line for each of the request's sessions](production.md#a-line-a-session)
under it.

## /v1/models

```json
{"object": "list", "data": [{
  "id": "Qwen/Qwen2.5-Omni-3B", "object": "model", "owned_by": "trio",
  "pipelines": ["text", "omni"], "inputs": ["text", "audio", "image"],
  "voices": ["Chelsie", "Ethan"]}]}
```

| Field | |
|---|---|
| `id` | The model as it was given to `trio serve`. A MiniMax-H3 server says `MiniMaxAI/MiniMax-H3`, whatever it was given. |
| `pipelines` | What the server makes: `text` (chat and completions), `omni` (spoken answers), `speech` (`/v1/audio/speech`), `image`, `video`, `realtime`. |
| `inputs` | What a chat message may carry: `text`, and `audio` and `image` for Qwen2.5-Omni and the [Qwen3-Omni thinker](../cookbook/qwen3-thinker.md). Empty on a server that takes no chat (images, calls). A MiniMax-H3 server says `text` and `image`: a video's prompt and its keyframes. |
| `voices` | The voices a spoken answer or a call may ask for. Empty when the model has no list. |

(The voices above are an example; ask your server for its own.)

## /v1/chat/completions

| Field | Default | |
|---|---|---|
| `messages` | | Required. A list of `{role, content}`. `content` is a string, or a list of parts. |
| `stream` | `false` | Server-sent events. |
| `max_tokens` | 256, or what the context has room for | Also `max_completion_tokens`. |
| `temperature` | 1.0 | 0 is greedy. |
| `top_p` | 1.0 | |
| `top_k` | off | |
| `seed` | none | A whole number, 0 to 2^63 - 1. The answer's draws are the seed's: asked again with it, the request draws the same tokens, and the same speech. Without one, every request draws its own. |
| `stop` | none | A string or a list. Text answers only. |
| `ignore_eos` | `false` | |
| `modalities` | text | `["text", "audio"]` for a spoken answer (omni models). |
| `audio` | | `{"voice": ..., "format": "wav" or "pcm16"}`. The voice defaults to the server's first, the format to `wav`. Audio is 24 kHz, mono, 16-bit. |

### Parts (Qwen2.5-Omni)

The [Qwen3-Omni thinker](../cookbook/qwen3-thinker.md) accepts the same parts.

```json
{"type": "text", "text": "What does the speaker ask?"}
{"type": "input_audio", "input_audio": {"data": "<base64 WAV>", "format": "wav"}}
{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
```

A clip is a WAV no longer than the encoder takes. A picture is a data
URL; the server fetches nothing. Pictures are turned upright by their
EXIF orientation and resized to the processor's size.

### The answer

Text:

```json
{"id": "chatcmpl-...", "object": "chat.completion", "created": 1794461013, "model": "...",
 "choices": [{"index": 0, "message": {"role": "assistant", "content": "..."}, "finish_reason": "stop"}],
 "usage": {"prompt_tokens": 12, "completion_tokens": 40, "total_tokens": 52}}
```

`finish_reason` is `stop` or `length`. `prompt_tokens` counts the
positions clips and pictures take.

Spoken: `content` is `null`, and the message carries the audio:

```json
"message": {"role": "assistant", "content": null,
            "audio": {"id": "audio_...", "data": "<base64>", "transcript": "..."}}
```

`data` is a whole WAV for `wav`, bare PCM16 for `pcm16`.

### Streamed

Each event is `data: <chunk>`, and the last `data: [DONE]`. A chunk is
OpenAI's `chat.completion.chunk`; every chunk between the first and the
last also has a `modality`, `"text"` or `"audio"`, saying what it carries.

```text
data: {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}], ...}
data: {"choices": [{"index": 0, "delta": {"content": "A page"}, "finish_reason": null}], "modality": "text", ...}
data: {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], ...}
data: [DONE]
```

A spoken answer's text comes in `delta.audio.transcript` and its sound in
`delta.audio.data`, in chunks of their own:

```text
data: {"choices": [{"delta": {"audio": {"id": "audio_...", "transcript": "A page"}}, ...}], "modality": "text", ...}
data: {"choices": [{"delta": {"audio": {"id": "audio_...", "data": "<base64>"}}, ...}], "modality": "audio", ...}
```

The speech runs a little behind the text, and its last chunks may come
after the text has finished. With `wav`, every audio chunk is a WAV file
of its own, header and all, so a player can take each as it comes; with
`pcm16` the chunks are bare samples to append.

### Refused (400)

| Message | |
|---|---|
| `messages must be a list of objects with a role` | |
| `a content part must be an object` | |
| `video input is not supported` | A video part, for any model. |
| `<model> takes no clips or images (Qwen2.5-Omni does: ...)` | An `input_audio` or `image_url` part for a model without an encoder. |
| `input_audio needs base64 WAV in data`, `input_audio.format must be wav` | |
| `a clip is longer than the N s the encoder takes`, `a clip is too short to hear` | |
| `image_url must be a data URL (data:image/png;base64,...)`, `image_url does not hold an image`, `image_url holds an image too large to decode` | |
| `<model> does not speak (an omni model does: ...)` | `modalities` asks for audio from a model without a talker. |
| `stop strings cannot cut speech` | `stop` with audio. |
| `audio.format must be wav or pcm16` | |
| `audio.voice must be one of [...]` | `GET /v1/models` lists them. |
| `seed must be a whole number from 0 to 2^63 - 1` | |
| `prompt (N) plus max_tokens (M) exceeds the context of L` | A request that names no `max_tokens` gets what room there is, and is refused for this only when its prompt alone fills the context. |
| `prompt (N) leaves the talker no room in its context of L`, `the user turns (N) leave the talker no room ...` | A spoken answer whose prompt is too long for the talker. |
| `server has no language model` | The server serves images or calls. |

## /v1/completions

| Field | Default | |
|---|---|---|
| `prompt` | | Required. A string, or a list of token ids. No chat template is applied. |
| `stream`, `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stop`, `ignore_eos` | | As for chat. |

```json
{"id": "cmpl-...", "object": "text_completion", "created": 1794461013, "model": "...",
 "choices": [{"index": 0, "text": "...", "finish_reason": "length"}]}
```

Streamed, each event is the same object with a piece of the text, then
`data: [DONE]`. Refused, as for chat: `prompt (N) plus max_tokens (M)
exceeds the context of L`, and `server has no language model`.

## /v1/audio/speech

| Field | Default | |
|---|---|---|
| `input` | | Required. The text to say. |
| `voice` | `tara` | A name the checkpoint was trained with. |
| `response_format` | `wav` | `wav` or `pcm`. |
| `temperature`, `top_p`, `repetition_penalty` | 0.6, 0.8, 1.3 | |

The body of the answer is the audio, streamed as it is made: 24 kHz,
mono, 16-bit, `audio/wav` or `audio/pcm`. A streamed WAV's header cannot
know its length and says "until the stream ends". Every sample has a
deadline from when playback is taken to start, 0.3 s after the request.

Refused: `response_format must be wav or pcm`; `server has no speech
pipeline`.

## /v1/images/generations

| Field | Default | |
|---|---|---|
| `prompt` | | Required. An ImageNet class index. |
| `n` | 1 | |
| `seed` | none | Picture `i` is drawn from `seed + i`. Without one, from the server's own generator: not repeatable. |

```json
{"created": 1794461013, "data": [{"b64_json": "<base64 PNG>"}]}
```

Refused: `prompt must be an ImageNet class index`; `server has no image
pipeline`.

## /v1/videos

### POST /v1/videos

JSON, or a form (`multipart/form-data`) when there are files.

| Field | Default | |
|---|---|---|
| `prompt` | | Required. |
| `seconds` | 124 frames, about 5 s | 5 to 15. |
| `size` | 16:9, or the first keyframe's aspect | `"1344x768"`: width, then height. |
| `seed` | 0 | |
| `n` | 1 | 1 to 8 draws, draw `i` from `seed + i`. |
| `image`, `last_image` | none | Keyframes (fl2va). A file in a form; in JSON, base64, bare or as a data URL. |
| `references` | none | ref2va, form only: files, repeated, in the order the prompt names them. A picture, a sound or a video, by its extension. |
| `deadline` | none | Seconds from now. Videos with one go first, earliest deadline first, a step at a time. |

The answer is the video, or with `n` above 1 the draws as
`{"object": "list", "data": [...]}`, each a video:

```json
{"id": "5f0c...", "object": "video", "model": "MiniMaxAI/MiniMax-H3", "status": "queued", "progress": 0,
 "created_at": 1794461013, "seconds": "5.167", "size": "1344x768", "task": "t2va"}
```

`task` is `t2va`, `fl2va` or `ref2va`, told from what the request
carried.

Refused (400), as `{"error": {"message": ...}}`: `a video needs a
prompt`; seconds outside 5 to 15; a size the model does not make; `n is 1
to 8 draws, not N`; `a video has keyframes (fl2va) or references
(ref2va), not both`; ``this server makes t2va and fl2va; ref2va is served
by `trio serve --ref2va` ``; `this server makes ref2va: give
references`; references the model does not take; a picture that cannot
be read.

### GET /v1/videos/{id}

The same object, as it is now. `status` goes `queued`, `in_progress`,
then `completed`, `failed` (with `error.message`) or `cancelled`.
`progress` is 0 to 100, a denoising step at a time. An unknown id is a
404.

### GET /v1/videos/{id}/content

The mp4, `video/mp4`, as it is made: a fragmented mp4, a clip at a time,
that plays from its first bytes on. The request waits for the first clip
and then streams until the video is whole, so it may be opened as soon as
the video is posted. A failed or cancelled video is a 409.

### DELETE /v1/videos/{id}

Cancels the video at its next step, and every draw made with it. Answers
with the video.

### Self-Forcing

A Self-Forcing video plays as it is made, and is steered as it plays. Its
`POST /v1/videos` takes `prompt`, `seconds` (5 unless said; as long as
asked, a block of 0.75 s at a time), `seed`, and `size` only as the
model's own, `"832x480"`. It is refused at the door (503, `late`) when
the videos the server is making would no longer play on time with it.
Its `progress` goes a block at a time, and `prompts` counts the prompts
it was given. Its mp4 is fragmented a frame at a time.

#### POST /v1/videos/{id}/prompt

`{"prompt": "..."}`: the blocks made after it are made of the new
prompt, over what the video has played so far. Answers with the video.
A video made whole, failed or cancelled has nothing left to steer: a 409.

## /v1/realtime

A call, over a WebSocket, in the shape of OpenAI's Realtime protocol.
A WebSocket is the wire of a client near the server: a voice-agent
framework, a telephony gateway, a benchmark. A browser across the
internet calls over [WebRTC](#v1realtimecalls).
Every message is a JSON object with a `type`. Audio both ways is PCM16,
mono, in base64, at the rates the line names when it opens. Both
directions flow at once.

Three models take calls.
[PersonaPlex](../cookbook/personaplex.md) says a frame for every frame
it hears, and yields on its own when it is spoken over.
[MiniCPM-o](../cookbook/minicpm-o.md) answers a second with a second of
sound or with nothing, may be shown what a camera shows, and may be
asked to stop. [Realtime-Venus](../cookbook/realtime-venus.md) and
[Sage-Interaction](../cookbook/sage-interaction.md) are MiniCPM-o that
also hand off what takes long, as a function call, and speak of the
result when told it. The line says which it is, below.

A server without a full-duplex model takes the socket only to close it,
with code 1008 and the reason. A MiniMax-H3 server has no such route, and
there the handshake fails (HTTP 403).

Nothing a client sends is met with silence. The line says what the model
can do before it is asked, and what is asked beyond that is refused out
loud while the call goes on.

### What the server says first

```json
{"type": "session.created", "session": {
  "object": "realtime.session", "model": "nvidia/personaplex-7b-v1", "voices": ["NATF0", "NATF1"],
  "capabilities": {"audio_output": true, "supports_overlapping_speech": true,
                   "turn_detection": false, "user_transcription": false, "message_truncation": false,
                   "mutable_instructions": false, "mutable_chat_context": false, "mutable_tools": false,
                   "manual_function_calls": false, "auto_tool_reply_generation": false},
  "input_audio": {"rate": 24000, "frame": 1920}, "output_audio": {"rate": 24000},
  "video": null, "cancel": false, "tools": []}}
```

| Field | |
|---|---|
| `capabilities` | The model's own account of itself, in the words voice-agent frameworks ask in (LiveKit's `RealtimeCapabilities`), so a client can tell what it may use without trying it. |
| `input_audio` | `rate`: the rate the microphone is to be sent at. `frame`: the samples of it a beat takes. PersonaPlex: 24000 and 1920, 80 ms. MiniCPM-o: 16000 and 1600, 100 ms. |
| `output_audio` | `rate`: the rate of what the call hears. |
| `video` | `null`, or `{"rate": 1.0}`: the model sees, and is shown what the call's camera shows this many times a second (MiniCPM-o). |
| `cancel` | Whether `response.cancel` is done (MiniCPM-o) or refused (PersonaPlex). |
| `tools` | The functions the model calls as it speaks, as a Realtime session says its tools: none, or `delegate`, a task in words (`{"task": "..."}`), which is how Realtime-Venus and Sage-Interaction hand a task off. |

### What the client sends

| `type` | |
|---|---|
| `session.update` | Opens a call. `session` holds `voice` (the server's first unless said), `instructions` (who the model is; unless said, nothing for PersonaPlex and MiniCPM-o's own) and `temperature` (0.7). The call may be [refused at the door](#refused-at-the-door): an `error` with `"retryable": true`, and the socket closed with code 1013 (try again later). |
| `input_audio_buffer.append` | `audio`: the microphone, as it is heard. Pieces of any size; the server cuts frames of `input_audio.frame` samples from them on its own beat. |
| `input_image_buffer.append` | To a model that sees: `image`, a JPEG or a PNG in base64, what the call's camera shows now. A camera may send as often as it likes; the model is shown the latest. |
| `response.cancel` | To a model that can be asked to stop: the caller has heard enough of what the model is saying. Nothing more of the turn is made, and the server answers `response.cancelled`. What was sent already and not yet played is the client's to drop. |
| `conversation.item.create` | To a model with `tools`: `item`, a `function_call_output` whose `output` is the result of a task it handed off, in words. The model reads it as soon as it may be told one, as the vendor's demo server lets one in: at once when it is listening and has answered all it heard, and otherwise when its turn, or its answer to the result before, is over. It speaks of it when it will; no `response.create` is needed. A result with nothing to say, or longer than 254 tokens, is refused with `invalid_event`. |
| `input_audio_buffer.commit` | Hangs up: what was given goes in, and the call ends when the model has answered it. Closing the socket also ends the call, at once. |

Anything else is answered with an `error` whose `code` is
`not_supported`, and the call goes on: a `session.update` while a call
is open (a call's session is what it began with), `response.cancel` to a
model that yields on its own, an image to a model that does not see, an
event the model has no use for (`conversation.item.create` to a model
without `tools`). Audio sent when no call is open, as a client still does for a
moment after it hangs up, is dropped without remark. Once a call is over,
the same line may open another with another `session.update`.

### What the server sends

| `type` | |
|---|---|
| `session.created` | When the line opens: what it is and what it can do, above. |
| `session.updated` | The line is picked up: the model has read who it is, and what the caller says from now is answered from its first frame. `session.id` and `session.voice`. It comes as soon as that is so, a few tens of milliseconds on a server with room, and a caller speaks after it, not before. A server that has not found the time in five seconds refuses the call after all (`late`, 1013). Later ones tell the call where it stands, below. |
| `response.output_audio.delta` | `delta`: the model's speech. PersonaPlex: a frame for every frame of microphone, whether or not the model is talking. MiniCPM-o: what it says when it speaks, and nothing while it listens. |
| `response.output_audio_transcript.delta` | `delta`: a piece of what the model is saying, as text. |
| `trio.unit.done` | MiniCPM-o: `unit`, a second of the microphone (counted from where `session.audio_start_ms` puts the call's audio) that the model has answered, by speaking or by choosing to listen; a second the caller cut short (`response.cancel`) is answered where the model heard it was. What a client times the server by while the model says nothing; SGLang-Omni's `sglang.unit.done` is the same. |
| `conversation.item.created` | A result the client gave (`item`, its `function_call_output` and `call_id`) has gone in: the model reads it now, and what it says next is its answer. |
| `response.output_audio.done` | MiniCPM-o: a stretch of the model's speech is over, and all its sound has been sent as `response.output_audio.delta`: where a client's playing of what it said ends. A stretch ends with the model's turn, or, on Realtime-Venus, early, at a second that only hands a task off. |
| `response.output_item.done` | A model with `tools` hands a task off: `item` is a `function_call`, its `name` the tool's and its `arguments` the task, with a `call_id` of its own. What it says of the task is no part of the transcript or the speech. The call goes on while the task is done; its result is a `conversation.item.create`. |
| `response.cancelled` | The answer to `response.cancel`: the turn was cut. The call goes on. |
| `error` | Below. |
| `response.done` | The call is over. |

### A call's errors

```json
{"type": "error", "error": {"message": "...", "type": "invalid_request_error", "code": "not_supported", "retryable": false}}
```

`code` says which in a word, and `retryable` whether the same call is
worth making again: here, a little later, or at another server. An error
that answers an event the client gave an `event_id` carries it back, as
OpenAI's Realtime API does, so that a client knows which of its events
was not done.

| `code` | `retryable` | | The call |
|---|---|---|---|
| `sessions`, `memory`, `late`, `broken` | yes | [Refused at the door](#refused-at-the-door). | was never begun; the socket closes, 1013 |
| `closing` | yes | The server is shutting down. | is over; the socket closes, 1013 if it was refused, 1001 if it was cut off |
| `not_supported` | no | It asked for what this model does not do. | goes on |
| `invalid_event` | no | It sent what cannot be read or used: not JSON, no `type`, audio that is not base64, an image that is not one, a voice the model does not have. | goes on; a line whose `session.update` was not taken waits for another |
| `idle` | no | It sent no audio for `--idle-timeout` seconds (300 unless said). A line that never opens a call is as quiet. | is over; the socket closes, 1008 |
| `session_expired` | no | It has lasted `--max-session-seconds`, where the server has set that. | is hung up on as it would hang up itself: the model is heard out, for two seconds at most, then `response.done`, and the socket closes, 1000 |
| `failed` | no | The engine failed it; `message` says how. | is over |

A call that has stopped reading, with two seconds of what the model said
left unread, is hung up on without being told, since it is not
listening: the socket closes, 1008.

### Keeping time

Nothing is asked of a client but its audio, sent as it is heard. The
server has one frame clock for every call, and the first call on it sets
it: a beat falls half a frame time after that call's audio came,
and every frame time after. On each beat it takes a frame from each call,
and the calls of a beat are one batch. A call found a
little short at a beat is made up with silence rather than left out.

Two fields of later `session.updated` messages say where a call stands on
that clock. A client may ignore both.

| Field | |
|---|---|
| `session.audio_start_ms` | Where the call's audio begins on the server's frames, against where the client counts it: negative by the silence the server has put in, positive by the audio it has let go (a burst that came after a beat the call missed). A client that lines the model's answer up against what it sent shifts by this. Sent when it changes. |
| `session.frame_early_ms` | How long the call's frames wait for the beat. A client that starts its frames this much later (once, by dropping that many milliseconds of samples) is heard that much sooner. |

Where a frame of the model's voice leaves for every frame heard
(PersonaPlex), a frame's answer is due one frame time after the frame
was given.

### When the server leaves

A server told to stop [waits for its calls](deploy.md#stopping-a-server),
and tells each how long it has, once, in a `session.updated`:

| Field | |
|---|---|
| `session.closing_ms` | The server is shutting down, and the call will be cut off in this many milliseconds if it is still open. A client that can end the conversation gracefully does it now; one that cannot may ignore it. |

A call still open when the time is up is told `closing`
([above](#a-calls-errors)): the server went away, and another will take
the call.

## /v1/realtime/calls

A call over WebRTC, as OpenAI's Realtime API takes one from a browser. It
is the call of [/v1/realtime](#v1realtime), on another wire: the same
events, the same door, the same errors.

Across the internet a WebSocket is not on time. It is TCP, and on a long
path one lost packet holds back every packet after it until it has been
sent again, so the microphone's frames come hundreds of milliseconds late
at once and the call misses the beats they were for. WebRTC carries the
audio over UDP: a lost packet is lost, and nothing after it waits. The
server puts silence where it was, so the call does not move; the browser
rides out the jitter on the way down, hides what was lost and cancels
the echo of the caller's room.

### Setting it up

`POST` the caller's SDP offer. The answer is the server's, `201`,
`application/sdp`, with the call's `Location`:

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
the offer as `sdp` and the session as `session` (a JSON object, what
`session.update` would hold): then the call begins as the channel opens,
with nothing more said. An offer with no audio is a 400; one of another
type, a 415; a server without a full-duplex model answers 404, and one
without WebRTC installed 501 (aiortc: the `duplex` and `minicpm-o`
extras bring it).

### The call

- **Audio** is an Opus track each way. The caller's microphone is the
  call's from when it is picked up (`session.updated` with its `voice`):
  what it heard while the line rang is not answered. The model's voice is
  a track that plays from the call's start, silent until it speaks.
- **Video**, to a model that sees, is a video track the caller offers
  beside the audio: the model is shown the latest frame of it, as it is
  shown an image sent in an event.
- **Events** are JSON on the data channel the caller opens, and are
  [/v1/realtime's](#v1realtime): `session.created` first, `session.update`
  to begin, `session.updated`, `response.output_audio_transcript.delta`,
  `response.cancel` and `response.cancelled`, `error`, `response.done`.
  The audio is the tracks', so `input_audio_buffer.append` and
  `response.output_audio.delta` have no use here. After a
  `response.cancel` the server also lets go of what its track had not
  played.
- **Hanging up** is closing the peer connection, or the data channel.
  Where a WebSocket would be closed with a code, the server closes the
  peer connection, after the `error` that says why. A caller that finds
  no way to the server in 30 seconds is let go of.

### A way to the server

WebRTC needs UDP between the caller and the server. A server with an
address the caller can reach and UDP open needs nothing more. One that
cannot be reached over UDP needs a TURN relay that can: a pod behind a
TCP proxy, a node behind a login node, a machine behind a firewall that
lets only TCP in. Name it when the server starts:

```bash
trio serve nvidia/personaplex-7b-v1 --ice-server 'turn:USER:PASS@relay.example.com:3478?transport=tcp'
```

The server reaches the relay over TCP, which between two data centers
costs nothing; the caller reaches it over UDP, which across the internet
is the point. The caller's browser needs a STUN server, to find its own
public address for the relay to let through. `--ice-server` may be given
more than once. Unless it is given, the server asks a public STUN server
for its own, once: one that has not answered within a second is not
asked again, and the server offers its own addresses alone, rather than
keep every caller waiting on a network that lets no UDP out.
