# Changelog

## Unreleased

The ruler, after [docs/BENCH.md](docs/BENCH.md). `omni bench <pipeline>`
starts the server as `omni serve` would and measures it from outside:
the client writes down when each position arrived and nothing else, and
every number is a reading of that record. Lateness against each
stream's clock, the sessions a machine keeps on time (the capacity, at
three grades of tolerance), and TTFT, ITL, TPOT, E2EL and RTF as
`vllm bench serve` defines them. A workload is a file
(`omni/bench/workloads/`); each session's input opens with a mark of
its own, so a prompt seen before does not make a second run faster.

The engine keeps a journal of what it told the scheduler
(`omni/journal.py`). Read, it says where the time before a position
went, node by node, waiting and computing, and the pieces sum to the
whole. Replayed into a fresh scheduler on a clock that is only a
number, it is the run again on a CPU in seconds, with more sessions or
cheaper steps if asked; `omni bench` reports the capacity the replay
predicts beside the one it measured.

Sampling no longer depends on the batch. A draw is a function of its
session, its position and which draw it is (`omni.batch.uniform`),
where a generator shared by the batch made a session's tokens depend
on who else was in it. Seeded outputs change once, with this.

The vocabulary, after [docs/NAMING.md](docs/NAMING.md): what omni does
as vLLM does is said as vLLM says it, and what it does of its own has a
word of its own. A request is a **session** (`Engine.open`, which returns
its id; `Engine.submit` stays and warns). A plan is a **pipeline**
(`omni.pipeline`, `Pipeline`; `omni.plan` stays and warns). A launch is a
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

## 0.8.0

Four changes to the core for full duplex, all to data, after
[docs/DUPLEX.md](docs/DUPLEX.md). A stream the client gives may stay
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
`omni serve nvidia/personaplex-7b-v1 --pipeline personaplex`). Mimi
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
omni does not yet); on a tiny checkpoint with a context shorter than the
call, omni follows kyutai's windowed loop frame for frame
(`tests/test_moshi.py`). What a call's first frame used to pay for is
paid at bind: Mimi's slots
are reset together when one is next taken, the sampler and the depformer
run once over a full batch, every captured graph is replayed once, and a
lane touches its device before its first launch. `omni serve` of the
model also serves a page at `/`: the microphone up, the answer down, both
at once; a frame's seventeen embeddings are one lookup over one table.

## 0.7.0

MiniMax-H3 makes a video with sound from text, on one H200: 1344x768,
124 frames at 24 fps and 32 kHz stereo, 49 steps, 330 s from prompt to
mp4 (`omni generate MODEL --pipeline h3`, [docs/H3.md](docs/H3.md)).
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
behind `/v1/videos` (`omni serve --pipeline h3`, `--ref2va`) and
`omni generate --seconds --image --last-image --ref`. Each is checked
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

omni is named after what it is: the real world is streams with clocks.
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
a line, what each reads and writes and how it advances, and `omni explain`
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

## 0.5.0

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

## 0.4.0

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

## 0.3.0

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

Head to head with vLLM-Omni 0.32.0 on that card (scripts/pod_omni_compare.sh,
bench/pipelines.py omni --url drives both): the same real-time factor
once vLLM-Omni's thinker and talker run with CUDA graphs (0.48; 1.22-1.24
as shipped), and omni's first audio after 1.7-2.3 s against 9.2-19.8 s,
since vLLM-Omni synthesizes the whole utterance at the end.

## 0.2.0

Qwen2.5-Omni: thinker → talker → token2wav, text in, text and speech
out.  `omni serve <checkpoint> --pipeline qwen-omni`; a chat request with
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
