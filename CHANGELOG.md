# Changelog

## Unreleased

Stream timestamped frames and questions through MOSS-VL-Realtime on one GPU with `python -m trio_engine.moss`.

Serve Haru-4B on a single GPU with `python -m trio_engine.haru` and compare paced calls with vLLM-Omni.

AmphionLive 1.0 9B accepts instructions, reference voices, typed turns,
function tools and results on `/v1/realtime`. The same call can return
transcripts, switch voices, stop playback on interruption and finish speech
after microphone input ends. See `GET /v1/realtime/capabilities`.
Spawned Talker workers now use Trio's batching optimizations.

The benchmark caller also accepts a directory for `--clip`. Each call
uses `<index>.wav` by its zero-based position in the arrival table.

Qwen models share image preprocessing, page layout and grid positions.

Use `--pipeline qwen3-thinker` with Qwen3-Omni Instruct to read images
and audio clips and stream text without loading the speech generator.

## 0.10.0: cesium is now trio

Sage-Interaction is served (`trio serve internlm/Sage-Interaction`):
MiniCPM-o's call, with a model that hands a task off by `<|delegate|>`.
The span is not spoken. The line asks the client to call `delegate`, the
same function call as Realtime-Venus, and a result told back is read into
the open session as soon as the model may be told one. The checkpoint has
no `<backend>`: a result is the tool turn it was trained on
(`<|im_start|>tool`, the JSON of the result, `<|im_end|>`). `trio serve
--delegate URL` does the tasks itself, by one chat completion to an
OpenAI-compatible backend, and tells each call the reply as a client
would. FD-Bench and the official Time Speak scheduler are not part of
this.

cesium is now trio. The package is `trio-engine` (`import trio_engine`),
the command is `trio`, the core crate is `trio-core`, the image is
`ghcr.io/triody-ai/trio`, the environment variables begin `TRIO_`, the
metrics `trio:`, the logger is `trio`, and the realtime event a second of
the microphone is answered by is `trio.unit.done`. Nothing answers to the
old names: a client that waits for `cesium.unit.done`, or a deployment that
sets `CESIUM_API_KEY`, is to be changed with the server. Runs kept before
the rename are read as they are (`trio_engine.bench.goodcall` reads the
`cesium` wire as `trio`, and `cesium-moshi` as `trio-moshi`). The entries of
0.9.0 and before keep the names they were written in.

Docs and links name the repository `triody-ai/trio-engine`
(https://github.com/triody-ai/trio-engine,
https://triody-ai.github.io/trio-engine/).

Self-Forcing is served (`trio serve gdhe17/Self-Forcing`): Wan2.1-T2V-1.3B
distilled to make a video three latent frames at a time, played as it is
made and steered as it plays (`POST /v1/videos/{id}/prompt`). A block is a
step of an autoregressive node and a page of keys and values, the video's
frames a stream on a clock, so the blocks of every video due together are
one batch, the one due soonest goes first, and a video the card could not
keep on time is refused at the door. The scheduler gained what it needed
and no more: a node conditioned on the newest element of its input
(`Manifest.reads_newest`), rolled back only as far as its window still
holds, and a beat from a dated stream a node writes. `trio bench
self-forcing` counts a video's frames as its viewer gets them (the
`video` workload): on an H200 one video plays on time, its first frames
0.40 s after it is asked for, and a second is refused. A block after the
first is made as late as it can be (a step the world may still steer
waits until it has to start), so a prompt plays within about a second
and a half of being given, however long the video has played.

`trio serve kyutai/moshiko-pytorch-bf16` (or `moshika`) serves kyutai's
Moshi as a call on `/v1/realtime`, on the model code that serves
PersonaPlex: what differs between the two checkpoints is read from the
checkpoint. A Moshi call says nothing of who it is; one that does is
refused, and a line says which a model takes (`instructions`). On an
H200 under random arrivals a call's p99 is 35 ms alone and 56 ms at 64
calls; kyutai's own server answers one call in 20 ms and takes no other.

Mimi's encoder, as a server runs it on a GPU, heard a call as kyutai's
Mimi does only until another stepper was bound after it: from a call's
second frame on, PersonaPlex and Moshi were given codes that half the
time differed from what was said. Mimi's graphs read freed memory where
the package set a state anew; its state is now always written in place.
Where nothing had taken that memory, the graph faulted instead: a
server of 256 sessions with its door's time test off faulted at its
177th call, the first batch past 176.

A step whose fault leaves the GPU able to run nothing more stops the
engine, and the server ends with a status that is not 0, to be
restarted. It went on before, every step failing and every call let in
failing with them.

trio serves Hibiki-Zero, kyutai's simultaneous translator from French,
Spanish, Portuguese and German into English (`kyutai/hibiki-zero-3b-pytorch-bf16`),
as calls on `/v1/realtime`: every call's frame of a beat is one batch
through Mimi, the model and Mimi again. On one H200 it carries 101 calls
under random arrivals with 99 % of them answered within 103 ms, where
kyutai's own server serves one call at a time. `docs/cookbook/hibiki-zero.md`
says how.

A PersonaPlex or Moshi call that outlasts its window (3000 frames, four
minutes, or `--context`) attended to up to a page less one of frames
kyutai's ring had let go, and from there said other things than kyutai's
loop. It now attends to its window to the frame: attention takes a
window, and masks the positions of a call's oldest page that have left it.

Realtime-Venus is served (`trio serve
inclusionAI/Realtime-Venus/Realtime-Venus-Omni`): MiniCPM-o's call, with
a model that hands off what takes long. The line asks the client to call
a `delegate` function as OpenAI's Realtime API asks for a tool call, and
the client's `conversation.item.create` with the result is read as soon
as the model may be told one, as the vendor's demo reads it: a unit of
its own between two seconds, the model listening and having answered all
it heard. A window may read a stream beside its own, whose elements wait
for no stride. `trio serve --delegate CONFIG` does the tasks itself,
by the vendor's harness (Realtime-Venus-Harness) and its configuration,
and tells each call their results as a client would. A model in a folder of a Hugging Face
repository is served by `owner/name/folder`, and a repository of
several models says how to serve each. A MiniCPM-o checkpoint downloaded
from the Hub now has its flow and vocoder's files. A task the model ends
with the end of its turn, as the checkpoint as often does, is handed off
as one ended by `</delegate>`, as the vendor's harness takes it; before,
it was dropped, and so were most of what Realtime-Venus-Omni asked.
A unit the speech decoder said no code of, with no turn being spoken
(Realtime-Venus handing a task off just after a turn), is handed over as
no sound: before, nothing was, and its `trio.unit.done` waited for the
next turn's sound, seconds later. MiniCPM-o says when a stretch of its
speech is all sent (`response.output_audio.done`), where a client's
playing of it ends; and
an error that answers an event with an `event_id` carries it back, as
OpenAI's Realtime API does.

`trio serve --remember SECONDS` keeps that much of each Realtime-Venus
call on the host, as the checkpoint's `memory_adapter` keeps it, and a
call may be asked of it in words (`conversation.item.create`, a user's
`input_text`): the question recalls the seconds the vendor's memory
recalls and is answered on a branch of the call, a session the door
counts, while what the call says is held back. A second is kept as what
the backbone read of it and said, a twentieth of the vendor's KV, and
what is recalled is computed again when asked. Off unless said.

A call to MiniCPM-o or Realtime-Venus is put in step with every other:
the server puts frames of silence before its first, so that each second
it hears ends on the beat every call's does, and the calls' seconds are
read as one batch. Calls that picked up apart were each read alone, a
batch a call, at as many times a second as there were calls.

A Realtime-Venus call past the seconds it keeps no longer moves its
keys and values when a second is forgotten: they stay where they were
computed, the second forgotten is hidden from the call's queries, and the
pages wholly of it go back. Moving them took 19 ms a call a second on an
H200, the call's whole window each time. What the call attends to is the
vendor's (token for token in float32), and nearer exact in bfloat16,
since nothing is turned again.

The door books a beat of a node that reads an element whole and says a
piece of it (MiniCPM-o's backbone, its speech decoder) as the batches it
runs: one of every call's step that reads an element, then a batch of each
position after it, of the calls still saying their piece there in all but
the knobs' share of beats, as the stepper was seen to say pieces. It booked
a beat as one batch of a position a call, and let in calls whose seconds
took longer than a second.

A prompt read in one batch with the positions of calls that are talking
(MiniCPM-o's backbone) takes the time their steps leave it, and the rest
of it goes in later batches: a question asked of a Realtime-Venus call,
read on the seconds it recalls, made every call's second late with it.

`scripts/realtime_delegate.py` drives a call that hands a task off as a
client does: a line said, the task taken, the result told, and what the
model says of it heard and timed.

A node that reads a stream may keep a window of the elements it reads
(`Manifest.sliding_elements`): past it the oldest stretch of its context
is forgotten where it is, its stepper told what to hide (`step.forgot`),
and the pages wholly of it go back, so it holds no more than it keeps.
The door books it at its window, each element at its longest.
A MiniCPM-o or Realtime-Venus call keeps its last 120 seconds so, as the
vendor's loop keeps them; a call holds no more however long it runs, and
the door books 2.3 GB of it. `trio serve --context N` keeps N positions as
before.


A batch held for the steps the world is still to give no longer waits for
input that cannot come before the next beat: a server that takes its
calls' frames on a beat says when the next one is. On 555 of 7436 beats
of 64 PersonaPlex calls every frame was in and the encoder started 40 ms
later. Under random arrivals on an H200 a call's p99 is now 36 ms alone
and 62 ms at 64 calls.

Every knob the scheduler decides a model's batches and calls by is that
model's, read from its recipe for the card (`trio_engine/cookbook/<model>/<card>.toml`),
and `trio serve` prints which recipe it serves by. A model with no
recipe for its card is served by where a tune starts from, and says so.

`trio serve --context N` keeps N positions of a call in place of the
model's own, and `--flow-steps` sets MiniCPM-o's Euler steps a chunk, so
two servers compared keep the same window. MiniCPM-o says when each second
of the microphone is answered (`trio.unit.done`), as SGLang-Omni says
`sglang.unit.done`; after `response.cancel` it still answers every second
once, in order, and at the end of a call its last ones. A client is told where a node heard the stretch it was in
was cut (`Cut`), and what the node made for that stretch in a step already
under way is dropped. A server prints every thread's stack to its log on
`SIGUSR1`.

`python -m trio_engine.bench.caller` drives any of the realtime servers (trio,
vLLM-Omni, SGLang-Omni) with calls that come and go at random, 20 ms of
microphone a packet, and `python -m trio_engine.bench.goodcall` reads its runs:
how many Erlangs a card carries with 99 % of calls good within a latency
budget, and each call's latency against the calls on the line
(`bench/results/goodcall`).
A call asked a task (a function call) is given its result back `--task`
seconds later, and `goodcall` reads how long the result took to go in and
then to be heard. With `--camera IMAGE` every call's camera shows that
picture once a second.

A call is answered a frame for every frame it sent. The silence the
server makes a call's first frame up with, and a late one, moved its
frames on, and at hang-up the audio left made a frame more than the
client sent: a client that counts frames, as vLLM-Omni's driver does,
failed one call in twelve for it at 160 calls of PersonaPlex.

A stepper is timed once it is bound, before anyone calls: PersonaPlex
runs a step of each of its programs as a call would, and of the largest
at a whole window of context. The cost model starts from what they
took, and the door's first rounds are foreseen from them; a server that
had seen nothing let its first calls in on what it made of a few small
batches.

A stepper that runs single positions as programs of fixed rows has a cost
model that knows them: each program pays a fixed cost of its own, and
every batch the same for each position of context its rows read. The
door books every call at all the context it will keep, and leaves itself
the measured spread of the round over its prediction, where it left a
constant 8 ms over a line fit through every batch. A step that stalls
is told to the fit as twice its prediction.

Under `hold`, a batch of the steps the world feeds a beat is never cut:
the steps it left would be a batch of their own on every beat after, and
from 192 calls of PersonaPlex up the server fell behind and stayed behind.

How the scheduler sends batches is a value, and a server started with
`TRIO_JOURNAL` is told it at `POST /policy`: `hold` (what it always did
and still does), `greedy` (a batch goes as soon as it can), `window` (a
fixed time after a stepper first had a step) or `fifo` (every stepper a
queue by arrival), with the guard a held batch leaves itself and a factor
on every prediction, and `admit_late`: the door lets in a call it foresees
making the round late, so that where a policy itself falls behind can be
measured. They are what hold is measured against, on the same data
structures. `GET /journal?save=PATH` keeps the whole journal on the
server's disk, for a replay.

A prompt kept as a call's window moves on is part of the window, not
beside it: a call holds no more than its window. The door had owed each
call its window and its prompt again, a sixth more for MiniCPM-o at a
context of 3200, and let 123 calls onto an H200 that holds 144.

MiniCPM-o 4.5 is served as a call: `trio serve openbmb/MiniCPM-o-4_5`,
behind `/v1/realtime` and `/v1/realtime/calls`. The microphone is heard a
second at a time, with the frame the camera sent in it
(`input_image_buffer.append`, or a video track over WebRTC); the backbone
reads a second and says a unit; a turn of speech is a stretch of the
streams behind it, and the client is told a stretch is whole. `pip
install 'trio-engine[minicpm-o]'` brings what a voice is read with.

A caller who has heard enough closes what the model is saying.
`response.cancel`, of a model that takes turns, closes the stream of its
voice from the caller's end (`Engine.close` on a stream the client
reads): nothing more of the turn is made by any node behind it, the model
is told with its next step (`step.cut`) and ends its turn as it would
have ended one itself, and over WebRTC what the track had not played is
let go. It was a flag set on the model behind the scheduler, and the turn
went on being spoken until the model's next second.

The calls' beat is the first call's. It fell every frame time from the
server's start, wherever that put it against a caller: a client whose
frames came on its edge was in step only with a frame of silence in hand,
heard a frame later and answered with a frame more than it sent, and
calls that picked up together waited up to a frame time for a beat they
had not chosen. The first call on the beat now sets it, half a frame time after its
audio comes, as the scheduler's beat already was: room for the calls
that picked up with it, which a server of sixty-four of them reads over
more than a quarter of one.

What keeps a call on time is the engine's, whoever runs it. A call's
clock was set by the server, at each beat, and nothing is collected under
a session because the server turned the collector off: an engine fed by
anything else had neither. A clock may now have no start (`Clock(None,
rate, lead)`), and the scheduler starts it when the client first gives
(`Engine.append`, which says so), moves it with a session that fell a
beat behind, and keeps the sessions of a rate on one beat. `Engine.run`
keeps the collector from under a step and sweeps when no session is open,
and leaves the process as it found it when it stops. A stepper that keeps
a session's state in slots of its own says how many (`Manifest.slots`),
and the door holds no more: one call more is refused there, not failed at
the step that finds no slot.

What a server is made of is a value. A catalog row's function
(`assembly.py`) returned steppers and wrote the rest on the server; it
now returns a `Served` and knows no server, and `Server` lists no
modality. For code that drove a `Server` itself: `server.tok`,
`server.lm`, `server.duplex` and the like are `server.served.tok` and so
on, `server.playback()` is `server.served.playback()`, `Row.serving` is
gone (`trio serve` imports the module a row names), and
`trio_engine.server.serving` is `trio_engine.api.serving`. Nothing a client of the
HTTP API sees has changed.

A manifest reaches the scheduler as it is. `PyScheduler.register` took a
stepper's thirty fields as keywords, each with a default of its own; it
takes the manifest (`register(manifest, kv_class=..., state_class=...,
emit_class=..., worker=...)`) and reads the fields by name. `Engine.add`
is as it was. `Server` no longer takes `steps` and `guidance` by name:
what only a row understands passes through to it.

A call over WebRTC heard nothing under aiortc 1.17, which asks a jitter
buffer for a list of frames where it asked for one: ours answers either.

A browser calls over WebRTC: `POST /v1/realtime/calls`, as OpenAI's
Realtime API takes one, its SDP offer answered with the server's, the
audio an Opus track each way and the events those of `/v1/realtime` on a
data channel. A call over the WebSocket from across the internet
stuttered with the GPU on time: TCP holds every packet after a lost one
until it is sent again, and on a long path the microphone came hundreds
of milliseconds late at once (one call from Singapore to a laptop in
China missed 676 of its 950 beats). Over UDP a lost packet is silence in
its place and nothing waits for it; aiortc's own audio jitter buffer,
which held everything for 320 ms after a lost packet, is replaced by one
that holds nothing. A server that cannot take UDP (a pod behind a TCP
proxy) is reached through a TURN relay, `trio serve --ice-server`. The
playground calls this way, says under the button which wire a call is
on and what the browser measures of it, and falls back to the WebSocket
where it finds no way over UDP. `pip install 'trio-engine[duplex]'`
brings aiortc.

A request may name a `seed` (`/v1/chat/completions`, `/v1/completions`). What
a session samples was a function of the session the server happened to give
it, so the same request drew differently each time and nothing outside could
ask for an answer again; Qwen2.5-Omni's speech starts from noise drawn the
same way. With a seed, the draws are the seed's: the same tokens, and the
same speech. Without one, as before.

`Engine.truncate` rolled a codec back to the wrong place in its input where
the codec does not make a position of every position it reads (seven tokens
a frame): it now reads again from the frame the cut fell in.

A run can be kept for the schedulers after it to be held to. `trio bench
... --keep PATH` writes the engine's journal and, beside it, what its
replay gives at each number of sessions; a run kept in `bench/journals/`
is replayed by the tests through the scheduler as it is, on a CPU, in
seconds, and a session that was on time and is late fails them. A change
to how the scheduler packs or dates a step is checked where there is no
card.

`trio bench` says what a batch of each stepper costs (a batch, a row, a
token), which is what to read before and after a change to one model; and
it installs with what it imports (httpx), as the MiniCPM-o extra does
(transformers).

A request the server cannot read is a 400 and not a 500: a body that is
not a JSON object, a completion with no `prompt`, speech with no `input`
or a sampling value that is not a number, pictures with an `n` or a
`seed` that is not a whole number. A client retries a 500.

A call's socket that is not to be a call is told why. A server with no
full-duplex model, and one asked without its key, closed the socket
before taking it up, which a client sees as a failed handshake (an HTTP
403) and nothing more. It is taken up and closed with code 1008 and the
reason, as the API's page had said.

Qwen3.5 and Qwen3.8 run fla's gated-delta-rule kernels on a card where
`flash-linear-attention` is installed. They were registered behind the
torch references and never selected.

Every model that needs a library trio does not install has an extra
that brings it: `trio-engine[omni]` for Qwen3-Omni and Qwen2.5-Omni
(transformers) and `trio-engine[dit]` for DiT (diffusers) are new, and a
server asked for one of them without it says so in a line before it loads
anything, where it stopped with `ModuleNotFoundError`. The Docker image
has every extra: it serves MiniCPM-o and takes a call over WebRTC, which
it did not.

For anyone upgrading: `Engine.submit` and `trio.plan`, which have warned
since 0.9.0, are gone. They are `Engine.open` and `trio_engine.pipeline`.

## 0.9.0: on time, or refused

On time, or refused. A server took every session that came, and one more
than the machine keeps on time made every session late, with nothing
outside able to know. A session is now let in at a door, or told why not
(`Engine.open` raises `Refused`, whose argument is the reason in a
word), and one that is refused was never begun: the sessions that are
open do not hear of it. Over HTTP that is a 503 in OpenAI's shape,
`{"error": {"message", "type": "server_error", "code"}}`, before a byte
of an answer, streamed or not; on `/v1/realtime`, an `error` with the
same object and `"retryable": true`, and the socket closed with 1013.
The reasons:

- `sessions`: as many are open as `cesium serve --sessions` says. The
  flag is every pipeline's now, not PersonaPlex's alone: unless said, as
  many as come (of calls, 64, as before).
- `memory` and `late`, for a session the world is still feeding (a call,
  whose microphone stays open), which cannot wait for what it needs as a
  prompt can. Its memory has a bound (a window of KV, resident state),
  and it is let in only if that fits with all the open sessions may
  still take: a call that is let in is never short of memory for
  another's sake, where before the newest call was failed for it. And
  it is let in only if a round of steps, with its row in every batch,
  is predicted to fit the time between two frames: past that a machine
  falls further behind at every frame. This is what the cost model can
  foresee; where it has no samples it refuses nothing.
- `closing` and `broken`: the server is leaving, or its engine has
  stopped.

A server answers the two questions a process is asked from outside.
`GET /health` is whether it is worth keeping: 200 while its engine runs,
a 503 that says why once it cannot go on. `GET /ready` is the door seen
from outside: 200 while a session that came might be let in, a 503 that
says `full`, `closing` or `broken` when none would be. `/health` said
`ok` whatever state the server was in, and an engine whose loop had died
went on taking sessions no step would run; the loop's death, or a
worker's, now breaks the engine, and the process ends with a status that
is not 0 and a line that says why. `/health`'s count is `sessions`, on
every server: it was `requests`, and `videos` on a MiniMax-H3 one.

What is late is counted, where anyone can see. `GET /metrics`, on every
server, in Prometheus' format: `cesium:positions_late_total`, what the
server handed over after its time, is the one number to alarm on, and
beside it sessions open, opened, refused by the door's reason and over
by how they ended, how late and how long a first position took by
stream, what a batch took by stepper, and each arena. The scheduler
keeps the count where it already is (`core/src/count.rs`) and a scrape
reads it in one call. A session that ends leaves a line of JSON on
stderr: which it was, how long it was open, what its reader got and how
much of that late, how it ended. Every request has a name, the
`X-Request-Id` it came with or one given it, which its answer carries
back and its sessions are logged under. The docs have a page for all of
it, [In production](docs/serving/production.md).

A call's memory is its whole window, about a gigabyte for PersonaPlex,
since a server does not know how long a call will last: an H100 takes
about 50 calls of any length, and refuses the next (`memory`) where it
used to take it and fail a call when the memory ran out. A server that
says how long a call may last (`--max-session-seconds`) owes a call only
that much, and holds more of them.

The calls that are talking do not hear a call pick up. A call's system
prompt is read by the model that answers every call's frames, and a batch
once begun runs to its end: sixty-four calls talking on an H200, and
twenty more picking up, were each two to ten frames late, by up to 0.64 s,
while a third of a second of prompts ran ahead of their frames or in the
same batch (which PersonaPlex then runs whole as the slower of its two
programs). A stepper now says what it runs chunks of prompts as
(`Manifest.chunk_rows`, `chunk_tokens`: at most so many rows, in programs
of these many tokens), the scheduler gives it a batch of prompts or a
batch of frames and never one of both, writes down what each program was
seen to take, and lets a prompt go before a frame only in a program that
will be over by when the frame's step has to start. The same run: one
frame of each call late, by under 20 ms, once (the first time a program
is run while calls talk it takes longer than it was seen to). A call's
first step no longer sets its session up at 5 ms a call: a voice's part
of the prompt is made once. Sixty-four calls that pick up together have
their prompts read in a quarter of a second, where it took half.

A line is picked up when the model has read the call's prompt, and a
caller is told then (`session.updated`), not when the call was let in. A
caller who spoke at once was behind from its first frame, and the frames
it was behind by took the time other calls' prompts were to be read in:
84 calls picking up and speaking while 64 talked were late by 13 s at
the 95th percentile. A server that does not find the time to read a
prompt in five seconds refuses the call after all (`late`). And a call
finds the prompt of a call like it computed: a call with the voice and
the persona of one before it reads the last position of its prompt, where
every call read all of it (a node that reads a stream was kept out of the
index of pages by content, and a prompt was named by its tokens alone,
whatever conditioned it).

The door's `late` read every call at a whole window of context, and
refused calls of at most a minute (`--max-session-seconds 60`) from the
85th where 110 of any length ran without a late frame. It reads a call as
far back as the call will ever keep, as the door's `memory` does. A
step's cost counts its rows beside its tokens.

`cesium bench`'s calls made their callers' quiet rooms after the run's
time had started, a sample at a time: with 64 callers that took longer
than the 15 s a call waits before speaking, so every caller spoke as its
line opened, and the first ten frames of every call read late on a
server that was on time. The rooms are made first.
`scripts/accept.py` puts the sentence to a server that is running calls:
more calls than it holds, calls that come while others talk, an hour of
them, what `/metrics` said meanwhile.

A server that runs the same batch for ten minutes no longer loses its
cost model. The fit forgot everything at one rate, so of every batch but
the one it was shown it knew less at each step, and its covariance grew
until the weights were rounding error: a server of calls whose windows
had filled then took a row alone to cost nothing, split every batch into
its rows, and handed over a ninth of the frames it owed: an hour of 48
calls on an H200 had half its frames late for it. The fit now forgets
only along what it is shown: that hour of 48 has none late in
2 160 000, and an hour of 64 calls, which had 0.17% of its frames late
before, none in 2 880 000.

A PersonaPlex server holds any number of calls on a graph. A step of
frames is captured for a few sizes of batch, and a server told a number
that was none of them (`--sessions 100`) ran its last calls with no
graph: a hundred calls on an H200 took 60 ms a step, and 1 700 of 37 500
frames were late. The number is a size of its own now: 28 ms a step, and
none late. The scheduler counts a batch of frames as the size that runs
it (`Manifest.position_rows`), since a step's time is a line in those
rows and a staircase in the batch's own: the door's `late` no longer
takes the 65th call, or the 129th, to cost what the 64th did.

A call that misses a beat takes its clock with it. A frame of
microphone that came too late for its beat put every frame after it a
beat behind the call's clock, which stayed where it was: each was due
before it could be answered, so the scheduler took the call to be late
for good and no longer held a batch for it, and the count of late
frames, once there was one, counted the wire's lateness as the
server's for the rest of the call. The clock moves by the beats that
went without the call, and a session's line says how many (`slipped`).

A call is not silent, unread or open for ever. It holds a slot while it
is open, so a line that sends no audio for `--idle-timeout` seconds (300
unless said) is told so and hung up on; a call that has left two seconds
of what the model said unread is let go of, where its frames were queued
without end; and with `--max-session-seconds` a call that reaches it is
told (`session_expired`) and hung up on as it would hang up itself.

Nothing a call asks is met with silence. A line says what it is when it
opens (`session.created`): the model, its voices, and what the model can
do, in the words voice-agent frameworks ask in. What is asked beyond
that, a second `session.update`, `response.cancel`, an event the model
has no use for, was taken and dropped; it is refused out loud now, an
`error` whose `code` is `not_supported`, and the call goes on. Every
`error` a call is told has a `code` and says whether trying again is
worth it (`retryable`).

One key, and TLS, as vLLM and SGLang have them. `cesium serve
--api-key` (or `CESIUM_API_KEY`) is asked for under `/v1`
(`Authorization: Bearer`), a 401 without; the probes and `/metrics` ask
for none. `--ssl-keyfile` and `--ssl-certfile` serve over HTTPS. The
playground carries the key for its pages (`--api-key`), and `cesium
bench --url` reads it from the environment. Who may use a server, how
much, and what a key may do stay a gateway's.

A server told to stop (`SIGTERM`) does not drop its sessions. It shuts
its door, tells every call how long it has (`session.updated` with
`closing_ms`), waits for the sessions that are open to end, at most
`cesium serve --shutdown-timeout` seconds (30 unless said), and goes
when the last has; a call still open then is told `closing` and its
socket closed with 1001. A rolling update cut every call off in the
middle of a word.

A full call was refused with `invalid_request_error`, which blames the
client; it is `server_error` now, with the code. Fixed with it: a
request the engine would not open left its queue behind in the server
for good, and a step's cost counted the state of every position a call
had ever computed, not the window it reads, so a long call's steps were
predicted dearer than they are.

One command serves a model. `cesium serve <model>` no longer needs
`--pipeline`: what a checkpoint is, is read from the checkpoint (a file
only its layout has, its config's `model_type`, or its name), from a
table of what cesium serves (`cesium/catalog.py`; `cesium models`
prints it). The command line's choices, the model `cesium bench`
measures when none is named, `cesium explain` and the table in the
docs are that table read another way, so a new pipeline is one row.
`--pipeline` stays, for a fine-tune under a name of its own. Unless
`--device` is given, a server takes the machine's GPUs, as many as the
model spreads over: two for Qwen3-Omni, all of them for MiniMax-H3, one
for the rest. `cesium generate` reads the checkpoint the same way.

A server that is up says what to do next: what it serves, a first
request, how to try it in a browser, how to measure it, its page in the
docs.

The pages for a browser are a program of their own, the playground
(`playground/`, in the repository and not in the wheel): `python
playground/app.py --api-base http://localhost:8000` serves them on port
7860 and passes what they ask to the server over HTTP and WebSocket, as
any client would. A server no longer has a page at `/`; it serves the
API and nothing else, so what a page shows is what the API gives a
stranger. There is a page for every model, not only a full-duplex one:
a conversation, one that answers aloud (with clips and pictures
attached, where the model takes them), speech, an image, or a video
that plays while it is made, by what `/v1/models` says the server
makes.

Beside what you do on the page is the room: everyone else the server
holds meanwhile. A dial says how many, the playground opens that many
sessions against the server (calls in pairs that hear each other,
questions, sentences to say) and reads each as `cesium bench` does, and
the page draws every one: a disc as large as its session is loud. The
large number is how much was on time; what on time means is a line on
the chart of delays, at one frame (80 ms) unless moved. The dial sets
how many, Start brings them in a few a second, and an arrow starts them
all over. Click a disc to listen in: a call is heard with the call it
talks to. On one H200, PersonaPlex-7B: 64 calls in the room, every
frame of half a minute within 80 ms, 44 ms median from microphone to
speaker (a single run).

A call that sends a whole frame a message and has one message come
late is no longer kept a frame in hand for it. The server told it to
start its frames later, the call did, the beat it gave nothing to in
doing so was counted as its second miss, and a call that has missed
twice is held 80 ms back for the rest of its life. That beat is now
the server's own asking. (Found with the playground's room, whose own
pauses were the late messages: it no longer collects garbage while it
runs, and reading it costs nothing that grows with what it counted.)

A call more than a PersonaPlex server has slots for is refused by
itself, with a message. It was taken on, found no slot in the step it
joined, and failed that step for every call in it.

`docs/` is what is published; the working notes a change was planned in
(the benchmark's design, full duplex, MiniMax-H3, the first demo, the
roadmap, streams with clocks) are in `plan/`.

What goes wrong is said in a line, with what to do, in place of a
traceback: a gated or missing repository, a checkpoint no row serves,
an extra that is not installed, weights that do not fit the arena.
Every refusal over HTTP now has OpenAI's shape, `{"error": {"message":
..., "type": ...}}`, so OpenAI's clients show the message; it was
`{"error": "..."}`. A chat that names no `max_tokens` is given what the
context has room for, up to 256, rather than refused.

Fixed: `cesium serve` and `cesium generate` on a CPU sized their pages
for bfloat16 and bound float32, and failed at startup. A PersonaPlex
checkpoint fetched by its repository's name came without its voices
(`voices.tgz` was not among the files asked for).

`pip install cesium-engine`: a release builds wheels (Linux x86_64 and
aarch64, macOS arm64; one each, for every Python from 3.10) and attaches
them to it; with the repository variable `PUBLISH` set they go to PyPI,
and an image with every extra to `ghcr.io/justkyriecai/cesium`. A new
extra, `duplex`, installs what PersonaPlex needs. The docs are a site
(`mkdocs.yml`): installation, a quickstart, fitting a machine, the API
by endpoint, troubleshooting, and a cookbook page a model; `examples/`
has a client for each kind of model.

omni is now **cesium**, after the atom that defines the second: the
package is `cesium-engine` (`import cesium`), the command is `cesium`,
the Rust crate is `cesium-core`, the environment variables are
`CESIUM_*` (`CESIUM_REFERENCE_KERNELS`, `CESIUM_PROFILE`,
`CESIUM_JOURNAL`, `CESIUM_COMMIT`, `CESIUM_EXT`, `CESIUM_MIMI`), the
logger is `cesium`, and the repository is `justkyriecai/cesium`. The
models keep their names (Qwen2.5-Omni, Qwen3-Omni, the `qwen-omni`
pipelines), and so does the HTTP API but for `/v1/models`, whose
`owned_by` is `cesium`. For anyone upgrading: `pip uninstall
omni-engine`, then install this; `import omni` is gone, with no alias.

The ruler, after [plan/BENCH.md](plan/BENCH.md). `cesium bench <pipeline>`
starts the server as `cesium serve` would and measures it from outside:
the client writes down when each position arrived and nothing else, and
every number is a reading of that record. Lateness against each
stream's clock, the sessions a machine keeps on time (the capacity, at
three grades of tolerance), and TTFT, ITL, TPOT, E2EL and RTF as
`vllm bench serve` defines them. A workload is a file
(`cesium/bench/workloads/`); each session's input opens with a mark of
its own, so a prompt seen before does not make a second run faster.

The engine keeps a journal of what it told the scheduler
(`cesium/journal.py`). Read, it says where the time before a position
went, node by node, waiting and computing, and the pieces sum to the
whole. Replayed into a fresh scheduler on a clock that is only a
number, it is the run again on a CPU in seconds, with more sessions or
cheaper steps if asked; `cesium bench` reports the capacity the replay
predicts beside the one it measured.

Sampling no longer depends on the batch. A draw is a function of its
session, its position and which draw it is (`cesium.batch.uniform`),
where a generator shared by the batch made a session's tokens depend
on who else was in it. Seeded outputs change once, with this.

The vocabulary, after [docs/NAMING.md](docs/NAMING.md): what cesium does
as vLLM does is said as vLLM says it, and what it does of its own has a
word of its own. A request is a **session** (`Engine.open`, which returns
its id; `Engine.submit` stays and warns). A plan is a **pipeline**
(`cesium.pipeline`, `Pipeline`; `cesium.plan` stays and warns). A launch is a
**batch**, a lane a **worker**, the scheduler's `tick` is `schedule`,
and a stream's `window` is its `buffer` (`Pipeline.input(name, buffer)`).
The manifest's fields say what they bound: `max_num_batched_tokens`,
`max_batch_size`, `kv_page_bytes` and `tokens_per_page` (for `kv`),
`sliding_window` (for `context`), `num_inference_steps` (for `steps`),
`own_worker` (for `apart`); these have no aliases, a stepper is in-tree.
On the command line `--gpu-memory-utilization` and
`--max-num-batched-tokens`, with `--memory` and `--max-tokens` kept. The
HTTP API is untouched. A batch's rows are **steps**, one session's each
(`Step` at the pyo3 boundary, `Stepper.step(steps)`); what a step carried
as `step` and `steps` is `denoise_step`, `num_inference_steps` and
`decode_steps`, so the word means one thing.

FastH3, MiniMax-H3's four-step student, makes drafts: four of a prompt
on four B200s in 16.0 s, a draft a card, the first bytes of every one at
13.2 s. One B200 makes one draft in 16.6 s and four in 66.6 s
(bench/results/h3, `cesium generate --fasth3 --draws 4`, `POST /v1/videos`
with `n`).

- `h3.Student` reads FastVideo's bundle. The rungs (0.999, 0.749, 0.5,
  0.25, 0) are shifted per modality, which is all a fixed grid needs
  from `sigmas`, and `euler` is unchanged. The weights are the
  student's own; or the teacher with its fastvideo-lora-v2 adapter fused
  at bind (`loader.adapt`), whose low-rank pairs only approximate the
  student.
- Draws: `pipeline.h3(draws=n)` reads the prompt once and gives each draw a
  transformer and a decoder node of its own (h3.0, decoder.0, ...), draw
  i of seed + i. H3 and the decoder keep state by (session, node).
- A group may split a step by rows (`split="rows"`, `--split rows`):
  each device takes whole rows, a draw each, with nothing exchanged in
  a forward. Inputs are broadcast first and results gathered last, so no
  device waits on another's forward. Split by rows, a batch takes every
  draw's step.
- The decoder decodes a clip's tiles a row at a time, as one batch, and
  runs the VAE's attention on the DiT's fused `qkv_heads` pass: a clip
  goes from 0.724 s to 0.421 s on a B200. x264 runs a clip behind, on
  its own thread (`video.Behind`), fed through pinned memory.

Cache-DiT was measured and not done: between FastH3's steps the
residual it would reuse moves 57-91%.

One draft at a time on one B200 now starts playing at 10.9 s and is
whole at 13.05 s, from 12.6 s and 16.6 s:
- `full_attention` runs FlashAttention-4 on compute capability 10.x:
  1,347 TFLOPS at H3's sequence, against cuDNN's 1,216.
- The VAE's blocks run on our norm, SwiGLU and fused-attention passes.
- The first clip's mp4 bytes go at once.
- `--fp8` runs the blocks' GEMMs in float8 (`fp8_linear`, with
  `quantize_rows` in one Triton pass): 2.57 s a step against 2.83 s,
  the same take with its details moved.

FastH3's VSA student attends as it was trained to: 64-row tiles, each
video query tile over the dense rows and the 10% of video tiles its
pooled score ranks highest, plus a gated attention over the tiles' means
(`--variant vsa-datafree`, `models/vsa.py`). The rows are put in tile
order once per forward, and the fine pass is a Triton kernel reading
tiles by TMA: 14.7 ms a layer against FlashAttention-4's 34 ms dense.
One draft on one B200 now starts playing at 5.93 s and is whole at
7.92 s with FP8, and at 5.41 s and 7.37 s with the MLP's GEMMs in
NVFP4 (`--fp4`).
- On a B200, the fine pass runs on FastVideo's native sm_100a VSA
  kernel (`kernels/native.py`; `modal_h3.py::build_native_vsa` builds
  it into the Volume, `CESIUM_EXT` finds it): 6.96 ms a layer against
  12.87 ms. A step's sparse attention goes from 0.68 s to 0.41 s.
  Without the extension, the Triton fine pass serves.
- `tile_means` and `tile_attention` are kernel ops with torch
  references; `H3.gate(i)` names a block's compression gate. The fine
  pass issues the next block's QK before this block's softmax, and on
  Blackwell the dense rows' queries go to FlashAttention-4
  (`dense_rows`, which `Tiles.rows` gives).
- `--fp4` (with `--fp8`, on Blackwell) runs the MLP's two GEMMs in
  NVFP4: `fp4_weights`, `quantize_fp4`, `fp4_gemm`,
  `modulated_norm_fp4`, `silu_mul_fp4`, and `gated_add` taking the
  factor a GEMM's output is short of. `tile_topk` finds VSA's picks
  by a binary search on the scores' bits.
- The video VAE's float32 residual updates are one pass
  (`scaled_add`), not torch's type-promoting addcmul: a clip decodes in
  0.299 s, against 0.316.
- With MX, the modulated norm and SwiGLU write MXFP8 themselves
  (`modulated_norm_mx`, `silu_mul_mx`), and `fp8_gemm` takes
  operands already quantized.
- A VSA student refuses a sequence-split group (split by rows).
- On compute capability 10, `--fp8` is MXFP8: a power-of-two scale per
  32 along K (`quantize_mx`, one Triton pass writing cuBLAS's blocked
  layout), whose GEMMs run at 2.5-2.8 PFLOPS against 1.9-2.2 with a
  scale a row. Weights are quantized by `fp8_weights`, which picks the
  scheme per device; `fp8_linear` reads it from the scales' dtype.

For anyone upgrading: `h3.tiles_over` is `h3.tiled`; `H3.step` is
`take`, `advance` and `put`; `Decoder.start` takes whether it writes;
`Videos.make` returns a list, a video a draw; `sigmas` takes positions
as well as a number of points.

## 0.8.0: PersonaPlex, full duplex

Four changes to the core for full duplex, all to data, after
[plan/DUPLEX.md](plan/DUPLEX.md). A stream the client gives may stay
open: `submit` given nothing on it leaves it so, and the client
`append`s elements as the world comes in and `close`s it when done, the
stream's window bounding how far it runs ahead of its readers. A given
stream may carry a clock, and deadlines then flow both ways: down from
the microphone, whose position `p` must be consumed by `start + p /
rate`, and up from the listener as before, the earlier binding
(`Scheduler::due`, one walk in each direction). An autoregressive node
that reads a stream takes an element whole, says its piece and waits for
the next (`Manifest.per_element`: tokens per element, or 0 to sample
until a stop token, when the element's positions are the node's own and
run as a prompt's placeholders do); it ends once its input has closed and
it has stopped, so what a talker did a page at a time is the case of one
token a position. A prompt too long for a step of it to fit a second
output's window is refused at `submit` with the numbers, where it used to
wait forever. An autoregressive node may keep a bounded context
(`Manifest.context`): as it computes on, the KV pages wholly before its
last `context` positions go back and `row.base` says where its table
starts, positions staying absolute, so a call of any length holds a
fixed number of pages. `core/src/sched.rs` still names no model.

For anyone upgrading: a prompt is whole at `submit`; `Engine.append(rid,
stream, elements)` and `Engine.close(rid, stream)` take a stream the
client gives, not a node, and `Plan.input(name, window)` takes its
window. A node sampling a stop token with its input still open now waits
for more instead of ending; it ends when the input closes.

PersonaPlex-7B (NVIDIA's Moshi) is the first full-duplex model: three
steppers over one microphone stream (`plan.personaplex`,
`cesium serve nvidia/personaplex-7b-v1 --pipeline personaplex`). Mimi
encodes every 80 ms frame of the user's PCM into a page of eight codes,
the model reads one page a step and says a text token and a frame of
codes (the 7B temporal transformer is a Llama fed the sum of seventeen
embeddings; the depformer spells the codes out with weights of its own
for every codebook), and Mimi decodes the codes back. A call opens with
its system prompt, the voice and the role, prefilled in one launch and
never sampled over; the delay buffer that feeds the model its own and the
user's last frame is a `Session`, one per request. Mimi runs as kyutai
ships it, on a batch of slots with a slot a call. `/v1/realtime` is a
call over a WebSocket in the OpenAI Realtime shape: `session.update`,
`input_audio_buffer.append`, and `response.output_audio.delta` and the
transcript back, both directions at once. On a tiny random checkpoint
the plan follows a port of NVIDIA's loop frame for frame; on the real
weights it agrees with NVIDIA's own loop token for token through the
first 106 of 150 frames (then the two bf16 implementations part). On one
H100, 128 calls of 30 s in real time, on one frame clock: no frame of
48 000 late, a median of 46 ms from microphone to speaker and a p99 of
50; 64 calls with frames arriving all over the 80 ms, held and batched
by the scheduler: a median of 53 ms, a p99 of 74, no frame late after
the first three frame times (`bench/results/personaplex/`). vLLM-Omni's
community measurement is 8 sessions at a p99 of 150 ms. The scheduler
holds a launch whose every row has slack until the earliest deadline
leaves what the launch, as made, is predicted to take (`Scheduler::wake`),
and the engine naps until then. It holds only for rows the world is
still to give, a node behind a stream the client gives and has not
closed; a row behind another node (a video's denoiser behind its
encoder) the scheduler feeds itself, so the launch goes now, as a short
video wanted in 300 s would otherwise have waited 300 s for. A stepper's
period for the deadlines that inherit through it is the cost of a step
with every live request in it. A node that needs several launches for
its next output (a denoiser with steps to go, a prompt with chunks to go)
is ordered, split and held by when its next launch is due, the output's
deadline less a period for each launch after it, not by the output's
own.
PersonaPlex keeps its 2048 frames of context as the reference's ring
cache does, so a call's KV stops growing after 2.7 minutes (the
reference also re-encodes the system prompt in front of the window, and
cesium does not yet); on a tiny checkpoint with a context shorter than the
call, cesium follows kyutai's windowed loop frame for frame
(`tests/test_moshi.py`). What a call's first frame used to pay for is
paid at bind: Mimi's slots
are reset together when one is next taken, the sampler and the depformer
run once over a full batch, every captured graph is replayed once, and a
lane touches its device before its first launch. `cesium serve` of the
model also serves a page at `/`: the microphone up, the answer down, both
at once; a frame's seventeen embeddings are one lookup over one table.

## 0.7.0: MiniMax-H3, video with sound

MiniMax-H3 makes a video with sound from text, on one H200: 1344x768,
124 frames at 24 fps and 32 kHz stereo, 49 steps, 330 s from prompt to
mp4 (`cesium generate MODEL --pipeline h3`, [plan/H3.md](plan/H3.md)).
It is three nodes: Qwen3-VL cut after layer 50, the transformer, and
both VAEs.

Two changes to the core, both to data: a denoising node may read a
stream (it runs once the stream closes, and every step sees all of it),
and an autoregressive node asked for no tokens (`max_new` 0) runs its
prompt and stops, so an encoder is no node kind of its own. The Llama
stepper reads Qwen3-VL's text and can be cut after a layer, and
`loader.tensors` reads only the tensors asked for.

On four H200s the same video takes 103 s: the transformer is split over
them (Ulysses), 1.76 s a step against 6.46 s on one, and the video is
the one card's. A lane may now be a worker process
(`Engine(processes=True)`), one a device, and a stepper may run on a
group of devices (`engine.add(stepper, device=(0, 1, 2, 3))`), written
as one rank's program over `Binding.group`'s collectives; a group of one
is the identity. The scheduler did not change: it makes one launch a
step and the engine sends it to the group. A denoiser's state is its
output, handed to the stream on the last step instead of copied, and a
group reads its weights once.

Then faster than SGLang on the same four cards: 73.9 s from prompt to
mp4 against its official 75.10 (bench/results/h3). Attention is
FlashAttention-3 on Hopper, through the kernel registry. Three Triton
kernels (`modulated_norm`, `gated_add`, `qkv_heads`) do the step's
elementwise passes in one read and one write each, rounding where
diffusers' passes write out. `Group.attend` replaces `rows_to_heads`
and `heads_to_rows`: a card's heads go in parts, each projected, sent,
attended and sent back while the next is, so the all-to-all runs under
the attention. The decoder is split over every card, and the encoder
and decoder warm at bind on the shapes a request runs.

With two videos in, the scheduler shows what a step at a time is for:
an urgent video 15 s behind a long one starts its first step 1.8 s
after it comes in, not 61 s, and is out in 77.8 s instead of 137.2,
while the long one is out when it would have been anyway
(`bench/h3/urgent.py`).

All three of MiniMax-H3's tasks now: t2va, fl2va (a first and a last
keyframe) and ref2va (up to twelve images, videos with sound and sounds,
on its own transformer), 5 to 15 seconds at any aspect from 1:4 to 4:1,
behind `/v1/videos` (`cesium serve --pipeline h3`, `--ref2va`) and
`cesium generate --seconds --image --last-image --ref`. Each is checked
step for step against diffusers' own blocks on CPU; on two B200s fl2va
took 93.8 s and ref2va 134.1 s from prompt to mp4. A denoising node may
read several streams, one after another (`Node::inputs`); a request
brings its canvas; Qwen3-VL's vision tower is a stepper, and the VAEs
are two, the conditioner (their encoders) and the decoder (their
decoders).

The mp4 comes a clip at a time: the decoder decodes a clip a step and
hands on the bytes of the fragmented mp4 it completed, so
`GET /v1/videos/{id}/content` plays from its first bytes. Fifteen
seconds, the longest (345 frames), takes 397.8 s from prompt to mp4 on
four H200s at its 50 steps, 7.93 s a step, and plays 8.2 s before it is
whole. With a 10 s video in and two of 5 s behind it, deadlines make
the short ones play 1.77 times sooner (20.4 s against 36.1) and all
three on time, the last mp4 out when it was (`bench/h3/mixed.py`).

For anyone upgrading: `Engine.shutdown()` stops an engine's workers;
`Engine.close(rid, node)` is still a prompt's. `Group.rows_to_heads` and
`Group.heads_to_rows` are gone; `Group.attend(parts, sizes, attention)`
does both, a part of the heads at a time. `h3.Decoder` holds the VAEs'
decoders only and `h3.Conditioner` their encoders; `decoder.av` is the
mp4's bytes in order, a chunk a clip, to be joined; `video.Writer` writes
a fragmented mp4 a piece at a time and `video.encode` is it used once;
`plan.h3(task)` takes the task; a plan's dict names a node's `inputs`;
the fused kernels take `which`, a modulation row a row.

## 0.6.0

cesium is named after what it is: the real world is streams with clocks.
Every name follows from that sentence ([docs/NAMING.md](docs/NAMING.md)),
and what could not be said in its words is gone rather than renamed.
Nothing a model computes changes, and neither does the HTTP API.

A plan is nodes and streams. A node reads at most one stream and writes
named ones, `node.output`; a stream no node writes is one the client
gives. Edges, ports and source nodes are gone: they were streams under
other names. A request says what it means by name: prompts, sampling and
conds by node, clocks and inputs by stream; an output event names its
stream.

A stepper says how it advances, once, in its manifest: autoregressive, a
window (`stride`, `lookback`, `first`) or `steps` of denoising. Plans no
longer repeat it, so the plan builders take no chunk, context, first or
steps, and a vocoder's windows cannot disagree with its plan's. `fed` is
gone: an autoregressive node that reads a stream. Each node's stepper is
resolved once at submit, so the tick no longer looks stepper names up for
every node of every request.

Streams close; clocks tell time, and the deadline is the scheduler's
reading of one; a prompt is appended and closed, and a node submitted
without one takes it that way. `Engine.explain(plan)` prints a plan a node
a line, what each reads and writes and how it advances, and `cesium explain`
prints the wiring without a model loaded.

For anyone upgrading:

| 0.5 | 0.6 |
|---|---|
| `Stream::finish()`, `eos()` | `close()`, `closed()` |
| `Scheduler::feed(id, node, tokens, close)`, `Engine.feed` | `append(...)` and `close(...)` |
| `Clock::deadline_ns(pos)` | `Clock::time_ns(pos)`; the deadline is the time less the lead |
| clocks as `(start_ns, rate, lead_ns)` | `Clock(start, rate, lead)` in seconds, on `time.monotonic()` |
| `reservation=(period, budget)` | `period=`, `budget=` |
| `Manifest(kind="ar" / "fed" / "map" / "diffusion")` | `autoregressive=True` / `stride=, lookback=, first=` / `steps=` |
| `Plan.add(name, stepper, kind, ports=)`, `connect`, `from_port`, `Edge` | `p.add(stepper, input, outputs=(...))` returns the streams it writes |
| a source node, `("source",)` | `p.input("media")`: a stream the client gives |
| port 0, port 1 | named outputs: `text`, `hidden`, `codes`, `audio` |
| `{0: ...}` keyed by node index | keyed by name: `{"thinker": ...}`, `{"code2wav.audio": Clock(...)}` |
| events `("output", request, node, ...)` | `("output", request, "thinker.text", ...)` |
| `Engine.truncate(rid, node, pos)` | `Engine.truncate(rid, "thinker.text", at=pos)` |
| `plan.qwen_omni(chunk=, context=, first=)`, `plan.diffusion(stepper, steps)` | the steppers say it: `Token2Wav(chunk=, first=)`, `Code2Wav(chunk=, context=, first=)`, `Dit(steps=)` |
| `Lane.streams` | `Lane.cuda_streams` |
| token2wav's `lead` | its manifest's `first` |
| Orpheus's `codes` stepper | `filter`: `lm.text -> filter.codes -> snac.audio` |
| row kinds `"ar"`, `"map"`, `"diffusion"` | `"autoregressive"`, `"window"`, `"denoise"` |

## 0.5.0: Qwen3-Omni on two GPUs

Qwen3-Omni speaks, on two GPUs, and against vLLM-Omni's own two-GPU
deploy on two H100s it reaches first audio sooner at every load and on
both clients: 0.10 s against 0.16 s for two real prompts at once, 0.36 s
against 1.49 s for thirty-two, and with 2500-token prompts a lower mean,
median and p99 at every level from one stream to sixteen.  A listener
hears almost no gap (0.03 s at thirty-two answers, vLLM-Omni 0.54 s),
and the real-time factor is the lower from eight answers up on real
prompts, within 9% on long ones.  `bench/results/qwen3-omni/` has every number and how to get them.

`--pipeline qwen3-omni` serves Qwen3-Omni-30B-A3B-Instruct: the MoE
thinker, the talker with its code predictor (a frame is sixteen
codebooks: the talker's first, fifteen more from a small decoder run
afresh every frame), and code2wav, a causal decoder over chunks with
left context whose first chunk is one frame.  Text, codes and audio
match transformers on a tiny model drawn whole, on one GPU and on two.
MoE layers run a fused Triton kernel (pairs sorted by expert, one grouped
GEMM, static shapes so decode graphs capture it), which Qwen3-MoE gets
too; the tile is chosen by pairs per expert from measurements on an H100.

Several devices: `--device cuda:0,cuda:1` puts the thinker on the first
and the rest on the last.  The allocator has a pool of chunks per device
and a class lives in one; a stepper may emit into its consumer's pool, so
the thinker writes each vector once where the talker reads it.  Each
device's steppers run in order on a lane, a thread with a stream on every
device, and a lane that finishes a step ticks the scheduler itself.
`--memory 0.9,0.6` sizes each device's arena.

Decode and prefill: prompt launches replay from CUDA graphs bucketed by
tokens up to 8192; a decode row of a stepper that asks for it takes
several steps a launch, each sampled token the next one's input on the
device (`Manifest.decode_steps`, `RowOutput::Tokens`; the Qwen3-Omni
thinker takes four); decode attention splits a row's keys over sixteen
programs and merges them, so a long context fills the GPU; prefill
attention takes 64 keys a step and skips empty blocks.  New fused kernels
(`qk_norm_rope_kv`, `add_rms_norm`, a `silu_mul` that reads a
projection's halves in place) make the code predictor's layer nine
launches instead of nineteen.  Triton no longer compiles a kernel again
for each new remainder of a batch size, and the server warms a short and
a long prompt at start.  The engine thread waits instead of polling, a
fed prompt runs as far as its input has come, and a penalized row is
given the distinct tokens before it rather than its whole history.

Qwen2.5-Omni: token2wav voices a step's chunks together, starts with a
short chunk that grows to the stride, runs beside the decoders on a lane
of its own, and replays its DiT from graphs; its precision is a choice.
Spoken answers have a playback clock the scheduler packs against, and a
batch already late still takes rows.

Fixed: an abort ran a stepper's `end` under its step and failed the whole
batch; a stepper now drops a finished request on its own thread.  torch's
graph capture stream lives on whichever device asks first, which put a
second GPU's Triton launches on the first; captures use a stream of
their device's own.  Streamed WAV chunks are files of their own, and
chunks say their modality.  A checkpoint without tokenizer.json is read
through transformers.

## 0.4.0: images in

Images in.  A chat message may carry pictures as OpenAI's `image_url`
parts (data URLs).  The encoder is both of the thinker's towers now: a
request's clips and images are the elements of one source node, each
saying what it is, and the vision tower makes an image's patches on the
device as the processor does (resized to multiples of the merged patch
within its pixel budget, the aspect kept) and fills one page per merged
patch.  The thinker's RoPE has three axes mixed by frequency band: text
and clips keep them equal, an image's tokens take a plane of positions
(one time, the grid's rows and columns) and what follows continues from
the plane's far corner, so a request's decode sits behind its KV slots
by a shift the thinker keeps until the engine says the request is over.
`positions()` is transformers' get_rope_index for text, audio and images
and is checked against it; a prompt chunk of a fed node carries the
tokens before it, since where its positions go depends on them.  RoPE
positions are apart from KV slots in a batch and in the decode graphs,
and `Llama.rotary` is the one place the tables are read.

A review of everything since 0.2.1 fixed what it found.  A prompt
chunk that cut a picture, or ended before one, failed its whole launch;
positions() now lays out any prefix, and the decode shift comes from the
grids, so the thinker keeps nothing per request.  The repetition penalty
gathered at placeholders (a device assert on CUDA).  A one-token prompt
chunk holding a placeholder took the decode graph and embedded the last
vocabulary row.  The vision tower's rotary frequencies were bf16 on CUDA
(cos off by up to 0.05 at 448 px); they stay float32, as transformers
keeps them.  A WAV header claiming an odd rate (44101 Hz) asked the
resampler for gigabytes; such rates and 0 Hz are refused.  Media
decoding runs off the event loop; malformed messages and parts, video
parts and decompression bombs are a 400; images are turned upright by
their EXIF orientation.  truncate refuses before rewinding anything,
feed on a source is an error instead of a panic, and a plan of sources
alone is refused.  The talker's positions are its slots, as
transformers' talker has them for a single request (generate drops an
all-ones mask, so its image-aware branch never runs).

A picture, and a clip then a picture, match transformers' text and
speech on the tiny model; the server sees a PNG.  Qwen2.5-Omni-3B on an
A10G, shown a 448×448 drawing, says there is a red circle at the top
left and a blue square at the bottom right on white (294 prompt tokens,
1.9 s to the answer); describing it aloud, its first audio comes after
2.7 s.

## 0.3.0: audio in

Audio in.  A chat message may carry WAV clips as OpenAI's `input_audio`
parts (any rate, any PCM width; resampled by a windowed sinc).  The
request's clips are a source node of the plan, given at submit and
finished from the start; the thinker's audio tower is a map stepper over
them that computes Whisper's log-mel frames on the device exactly as the
model's processor does, at a thousandth of its cost (the processor pads
every clip to 300 s), and fills one scheduler-owned page per audio token;
the thinker's prompt is a fed prompt that takes those pages where the
template put the audio token, and the talker's prompt grows by the same
positions.  Inputs are nodes, so the scheduler learned nothing about
audio: a source kind, map nodes that emit pages, fed prompts that say
where their input goes, and a fed node that fails when its input ends
short.  `/v1/models` lists what a server takes in.

Qwen2.5-Omni-3B on an A10 hears a 12 s recording of its own voice back
and transcribes it (320 prompt tokens, 0.85 s to the answer); asked what
was said with a spoken answer, its first audio comes after 1.8 s and the
12.3 s of speech in 7.8 s.  The tiny model's text and speech match
transformers on a clip's features at the processor's own frame counts.
transformers modules go into the arena straight from host memory (a
22 GB card ran out while the audio tower was copied twice); the Modal
check serves over a socket, since httpx's in-process transport buffers a
streamed response whole.

## 0.2.1

token2wav runs 2.4 s of speech in 0.59 s on an RTX A6000 (was 1.33 s):
the sampling loop is ours (transformers' compares tensors on the host),
so one DiT forward per speaker is captured as a CUDA graph and driven by
the RK4 steps; the forward itself is ours over the model's blocks, with
the speaker encoder run once per speaker and attention computed per
24-frame block over the window a layer sees instead of a masked pass
over the whole chunk; the DiT's fp32 matmuls use TF32 (1.3e-4 on the
mel).  Qwen2.5-Omni-3B now answers at 0.48-0.51x real time with the
first audio after 2.0-2.3 s.  Samples per code come from the checkpoint.

A review of the Qwen-Omni path fixed what it found: a stepper never
allocates per-request memory, so the thinker's hidden-state pages now
come from the scheduler with the row (an abort in flight or a failed
step used to leak them, and an allocation failure took down the whole
batch); a request that cannot grow with nothing to preempt fails with
"out of memory" instead of spinning; truncate refuses fed and diffusion
nodes before touching a stream; deadlines inherit through a fed edge by
position; a done node no longer bounds its producer's window; a second
port waits for room for a whole step.  token2wav's noise is a function
of the request and the position, so chunks are the whole sequence
exactly (tested across thirty seams); TF32 is scoped to the DiT.  The
server refuses too-long requests before the first byte, streams one wav
header, notices a client leaving while the talker speaks, and keeps the
talker inside its context.

Head to head with vLLM-Omni 0.32.0 on that card (scripts/pod_cesium_compare.sh,
bench/pipelines.py cesium --url drives both): the same real-time factor
once vLLM-Omni's thinker and talker run with CUDA graphs (0.48; 1.22-1.24
as shipped), and cesium's first audio after 1.7-2.3 s against 9.2-19.8 s,
since vLLM-Omni synthesizes the whole utterance at the end.

## 0.2.0

Qwen2.5-Omni: thinker → talker → token2wav, text in, text and speech
out.  `cesium serve <checkpoint> --pipeline qwen-omni`; a chat request with
`"modalities": ["text", "audio"]` gets OpenAI's audio shape back, streamed
as transcript deltas and audio chunks.

Core: nodes have output ports; fed nodes take their prompt and decode
inputs from an upstream stream of pages; plans take per-node conditions;
nodes with extra ports skip the prefix cache; a fed node whose input ends
short fails its request.  Streams keep every consumer's lookback.

Engine: decode graphs carry a page index per row and capture forwards
with several outputs.  Llama exposes hidden states and takes embeddings;
head tying is read off the checkpoint.

token2wav runs in chunks of 120 codes (2.4 s) with 84 codes of context,
which is the whole-sequence result (the DiT attends two 24-frame blocks
back and one ahead; checked on the real model), so speech streams while
the talker runs.

Verified on an RTX A6000 with Qwen2.5-Omni-3B: it answers in text and
speech, the first words after 0.1–0.2 s and the first audio after 2.9 s,
at 0.81–0.85× real time over a 25 s and a 54 s answer; faster-whisper
transcribes the audio back to the text.  Greedy text, codes and audio
match transformers on a tiny model, on CPU and through the graphs on
CUDA.

## 0.1.0

First release.

Core (Rust): arena allocator with slab classes, pinned runs, reference
counts, copy-on-write and an LRU content index; bounded position-stamped
streams with lookback, truncation and clocks; plans with AR, map and
diffusion nodes; an online cost model; a per-device scheduler with EDF
ordering from inherited deadlines, chunked prefill, block-level prefix
caching, LIFO preemption, truncation and failure isolation.

Engine (Python): one device, one arena, many steppers; CUDA graphs for
decode; Triton paged attention, KV writes, RMSNorm, RoPE and SiLU-mul with
torch references; a kernel registry per device.

Models: Llama 1/2/3, Mistral, Qwen2/2.5, Qwen3; Qwen3.5 and Qwen3.8 text
(Gated DeltaNet hybrid); Orpheus → SNAC speech; DiT-XL/2 → SD VAE images.

Server: /v1/chat/completions, /v1/completions (SSE), /v1/audio/speech
(streamed WAV or PCM with deadlines), /v1/images/generations.

Verified on an A40: Llama-family decode through CUDA graphs is
token-exact against transformers; Qwen2.5-1.5B serves within 5–8% of
vLLM 0.32's throughput at 1–64 streams; Qwen3.5-9B matches transformers
layer by layer; Qwen3.8-27B answers correctly on an A100-80GB; Orpheus
streams audio with a 0.33 s first chunk; DiT-XL/2 renders 256×256 images
in 0.8 s.
