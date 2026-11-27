# MiniCPM-o 4.5

2026-11-24 · branch `minicpm-o` · Design draft, continuing steps 5 and 6 of
`plan/DUPLEX.md`

`plan/DUPLEX.md` defined full duplex as "the input stream does not close", and
PersonaPlex was built that way. The MiniCPM-o 4.5 half (four steppers,
`response.cancel`) was untouched, and `per_element=0` (take an element, sample to a
stop, wait for the next) existed in core with no user. This branch adds it: microphone
and camera in, text and speech out, on the same `/v1/realtime` endpoint, with one
command, `cesium serve openbmb/MiniCPM-o-4_5`. Voice calls, `response.cancel` and the
camera are all done on this one branch. The vocoder (flow + HiFT) is rewritten natively
in cesium, and the vendor package serves only as an oracle. Before any of this, measure
how many sessions SGLang-Omni holds on the same card, and freeze that as the baseline.

## Summary

A turn is a stream from open to close. This is the only difference between MiniCPM-o
and PersonaPlex: MiniCPM-o has turns. At the end of a turn the TTS clears its context,
the vocoder flushes its tail and resets, the client receives `response.done`, and when
interrupted the turn ends there. These four are one event: the stream closed, and the
next turn opens it again. No new terms are added; `close` just no longer means
"forever".

For the product there is one thing: you call it, it watches and listens, decides by
itself when to speak, and stops when you talk over it. The official PyTorch runs one
session per card; the number we want is how many sessions one card holds with zero late
units.

## Facts about the model ([ver], HF `fb09628e98`, minicpmo-utils 1.0.6)

- One beat is 1 s, one unit: `<unit>` [`<image>` 64 `</image>`] [10 audio vectors]
  control token (`<|speak|>` / `<|listen|>`) [up to 18 text tokens] end token
  `</unit>`. The 19th position is forced to `<|chunk_eos|>`; inside a turn a sampled
  `<|listen|>` is rewritten to `<|tts_bos|>`; `<|turn_eos|>` ends a turn but not the
  beat.
- Ear: Whisper-medium encoder, streaming with KV (reset about every 30 s), an MLP
  projection, AvgPool 5, 10 vectors per second. The first beat is left-padded with zeros
  to 1035 ms, and each beat's mel carries 2 redundant frames on each side. 16 kHz in.
- Eye: SigLIP (27 layers, 1152 wide) plus a 64-query resampler; in duplex 448 pixels,
  no slicing, 1 frame per second, 64 vectors.
- Backbone: Qwen3-8B (4096 wide, 36 layers), a family `llama.py` already covers.
- Mouth: a 20-layer, 768-wide Llama conditioned on
  `emb_text(token) + normalize(projector_semantic(hidden))`, with `audio_bos` appended
  at the end of each unit. Inside a turn each beat makes exactly 25 S3 tokens (25 Hz); at
  the start and end of a turn EOS (6561) may stop it early. The stop token does not go
  into the KV; after `<|turn_eos|>` the KV is cleared. There is no speaker embedding.
- Vocoder: CosyVoice2 flow matching (upsampling Conformer + 16-layer DiT, Euler 10
  steps, CFG 0.7) plus HiFT, 24 kHz out. It takes 25 tokens at a time plus 3 of
  lookahead (the buffer starts with 3 silence codes, 4218), and flushes its tail and
  resets at the end of a turn. The voice comes from reference audio: S3 prompt tokens, a
  CAM++ x-vector and a prompt mel; the vectors of the same reference audio are also
  embedded in the backbone's system prompt.
- Sampling: backbone at temperature 0.7, top-k 100, top-p 0.8, repetition penalty 1.05
  (window 512, applied regardless of sign); it first draws once from the raw
  distribution to decide `<|chunk_eos|>`; 6965 tokens are banned. Mouth at temperature
  0.8, repetition penalty 1.05 (window 16).

## Pipeline

```python
def minicpm_o(hear="hear", see="see", lm="omni", speech="speech", flow="flow") -> Pipeline:
    p = Pipeline()
    heard = p.add(hear, p.input("mic"), outputs=("heard",))  # window: 10 positions a step, one second
    seen = p.add(see, p.input("cam"), outputs=("seen",))  # window: one frame a step
    text, hidden = p.add(lm, seen, heard, every=1.0, outputs=("text", "hidden"))  # merged by time, an element a second
    pcm = p.add(flow, p.add(speech, hidden, outputs=("s3",)), outputs=("pcm",))
    p.output(text, pcm)
    return p
```

```
inputs  mic, cam
hear    stride 10              <- mic                       -> hear.heard
see     stride 66              <- cam                       -> see.seen
omni    autoregressive         <- see.seen, hear.heard / 1s -> omni.text, omni.hidden
speech  autoregressive         <- omni.hidden               -> speech.s3
flow    stride 25, lookback 3  <- speech.s3                 -> flow.pcm
outputs omni.text, flow.pcm
```

Decisions, each with its reason:

- **A `mic` position is one audio vector, 10 Hz.** The server gives an element every
  100 ms (1600 samples, length 1), with `Clock(rate=10)`. One beat a second is `hear`'s
  `stride=10`, not the server's job. The rule that a window node emits one page per new
  position holds unchanged. The server still knows nothing of beats.
- **`omni`'s stop token is `<unit>`.** The stepper says the end token, `</unit>` and
  `<unit>` in turn (forced tokens), so the beat's last hidden state reaches `speech`
  within the beat, and the next beat's element is just the perception vectors. The
  prompt ends with `<unit>`. The cost is two single-token steps per beat, batched across
  sessions, recorded in the benchmark.
- **The stepper has no session state.** Which position of the beat it is at, whether
  the turn has ended, and the repetition-penalty window are all computed from
  `r.context`. Rollback, preemption and the sliding window need no second copy of state
  to keep in sync.
- **`omni.hidden` has one element per unit**: one page per text token of the beat (768
  wide; the projection and `emb_text` are done on the `omni` side, as the Qwen3 thinker
  writes vectors at the talker's width), plus a final `audio_bos` page. A listening beat
  writes no element, so the whole downstream chain does nothing: silence is no data.
- **`speech` uses `per_element=0`**: per beat it takes one element, samples 25 tokens or
  until EOS, and waits for the next.
- **`flow` is a window with `stride=25, lookback=3`**, exactly the vendor's
  `stream(buf[:28])`, with 3 silence codes left-padded on the first step. Closing the
  stream flushes the tail at the end of a turn. `pcm` has no clock; all its deadlines
  are inherited from `mic` (DUPLEX change 2).
- **The voice is a prompt prefix**: each voice's reference audio is encoded once at load
  time (Whisper vectors, S3 prompt, x-vector, mel), and the prompt refers to it by index
  (as Moshi does). Sessions with the same voice and persona share KV pages.

## Four changes to data

### 1. A stream can close and open again

`Stream.closed` used to be final. The change: the writer closes **this stretch**.
Readers finish what came before the close by the existing rules (a window flushes with
`last`; an autoregressive node reading a stream samples to its stop, then closes its
outputs too and returns its KV to the prompt). If more positions arrive after that, the
reader starts again as if just opened (a window from `first`, an autoregressive node
from its prompt). The condition for a node to really finish is unchanged, only stated
in full: its input is closed, **and the node writing it has finished** (or it is a
client stream).

How a stepper says "this stretch is done": the outputs returned by `step` can carry a
close (`omni` closes `text` and `hidden` at the end of the beat in which it sampled
`<|turn_eos|>`). `speech` and `flow` need not say anything; the rule closes theirs.

First users: `speech` clearing its KV at the end of a turn, `flow` flushing and
resetting, and `response.created` / `response.done` in `calls.py` (one response per
stretch; PersonaPlex's streams never close, so its behavior does not change). Files:
`core/src/stream.rs`, `sched/{autoregressive,window,complete,mod}.rs`, `py.rs`.

### 2. A row that says nothing has stopped

`speech`'s stop token does not go into the KV (the vendor drops the 26th sample and
EOS). Until now the stop token was always the first position of the next chunk. The
change: a sampling row that returns `None` means "done"; `Reading.stopped` is set and
no token is appended. `omni` still returns `<unit>`, a real token. First user: `speech`.
Files: `say` in `sched/autoregressive.rs`, `complete.rs`, `py.rs`.

### 3. A node reads several streams by time (STREAMS item 3's `time`)

`door.rs:197` allowed only denoising nodes to read several streams. Open it to
autoregressive nodes that read streams. The merge rule is data on the node
(`every=1.0` seconds), and each input stream carries a clock. A merge window is ready
when every stream still open covers it, or is closed; it is then concatenated into one
element in declaration order (`see.seen` first, then `hear.heard`) and fed to the node.
Without a camera, `cam` is closed from the start, so voice-only calls take the same
path. Turning the camera on and off mid-call is another use of change 1. In `feed`,
`input_reader` and `deadline`, `inputs[0]` becomes a loop.

First user: `omni`. The second is Qwen-Omni in the ROADMAP item "Live audio and video
in".

### 4. Truncating a stream closes this stretch upstream

`response.cancel` = `Engine.truncate(session, "flow.pcm", at=samples played)`. The
truncated stream returns to `at` (window nodes can already roll back). The streams
upstream of it in the same stretch (`speech.s3`, `omni.hidden`, `omni.text`) close at
their heads, **without rolling back**. So nodes that read pages need not learn to
rewind, and the restriction in `rewindable` stays. `omni`'s row gains one bit, "is the
stretch I write still open" (a field of `Step`). If it was closed while the context is
mid-turn, the stepper first says `<|turn_eos|>` and then continues as usual, matching
the official demo's `force_listen`. Up to a second or two of unplayed text stays in the
backbone's context; the official code does the same, and this goes into Limits.

First user: `response.cancel`. This replaces DUPLEX change 5 (which rolled back the
backbone and so had to reread consumed perception pages: expensive and unnecessary).

Two smaller fixes along the way, not structural: admission's `round` counts an
autoregressive row as one step of 1 token, but a node that reads elements should count
"one element plus what it says"; `deadline.rs:23` assumes a node's outputs advance
together, which `text` and `hidden` do not, so map each by its own head.

## Model code

`python/cesium/models/minicpm_o/`, one file per part, with names taken from
`cesium.models.minicpm_o`:

| File | Contents | Reuses |
|---|---|---|
| `layout.py` | Special tokens, the unit grammar (what to force at this step, computed from the context), the ban list, the vendor's two-stage sampling | — |
| `hear.py` | Exact streaming mel, Whisper encoder with KV, projection, pooling; `Manifest(stride=10, emit=4096·dtype)` | How `qwen_omni.Encoder` writes emit pages |
| `see.py` | SigLIP, resampler, the `<image>`/`</image>` vectors; `stride=66` | Same |
| `omni.py` | Qwen3 backbone plus the unit rules plus emit; `autoregressive, per_element=0, sliding_window=context` | `llama.Llama`, `DecodeGraphs`/`PrefillGraphs`, `position_rows` (as in `moshi.Moshi`) |
| `speech.py` | 20-layer Llama, reads pages, 25 per beat; `per_element=0` | Page reading and graphs from `qwen3_omni.Talker` |
| `flow.py` | Upsampling Conformer, DiT estimator, CFM (Euler, CFG, fixed noise buffer); window, `own_worker` | `qwen_omni.Token2Wav` (DiT + window), `dit.py` |
| `hift.py` | The HiFT vocoder and its streaming cache (8 mel frames, 3840 source samples, crossfade) | — |
| `voice.py` | A voice: the reference audio's Whisper vectors, S3 prompt, x-vector and prompt mel; how the prompt is built | The voices directory convention from `moshi` |

Each session's resident state (Whisper KV, flow and HiFT caches) is taken per slot at
bind time, as in `moshi._Slots`. At the start of each turn, `flow` resets its slot to
the voice's base cache. The S3 tokenizer and CAM++ for reference audio are ONNX files in
the checkpoint; when a voice is loaded, onnxruntime runs each once on the CPU (a new
extra; it shipped as `minicpm-o`). The serving path does not use the vendor package.

`pipeline.py` gets `minicpm_o`; `assembly.py` gets `minicpm_o(server, model, **told)`;
`catalog.py` gets a row (`"minicpm-o"`, `openbmb/MiniCPM-o-4_5`, `/v1/realtime` and
`/v1/realtime/calls`, `workload="call"`, `model_types` from `config.json`);
`docs/cookbook/minicpm-o.md` follows the six sections of `personaplex.md`; plus the nav
in `mkdocs.yml`. `DECODERS` does not change (this is an assembly, not a single decoder).

## Serving

`calls.py` had a contract of six names on `server.duplex`, shaped after Moshi. State the
contract in full, and change Moshi to follow:

- `duplex.open(voice, instructions) -> (prompts, sampling, conds)`, all keyed by node
  name (before, only `lm` could be given).
- The listening and speaking sample rates and the samples per frame come from `duplex`:
  `Server.sample_rate` splits in two; `Ear` resamples to the listening rate and `Voice`
  plays at the speaking rate; `Mic`'s `period` loses its default of 0.08.
- `Server.beat` puts clocks only on input streams; whether outputs get a clock is up to
  `duplex` (PersonaPlex yes, MiniCPM-o no).
- One response per stretch of `flow.pcm`: `response.created` when it opens,
  `response.done` when it closes.
- `response.cancel` comes out of `NOT_DONE` and becomes change 4's `truncate`;
  `capabilities` is updated to match.
- Images: `input_image_buffer.append` (an extension event, JPEG) and the WebRTC video
  track (`rtc.py` takes one more track; aiortc already supports it). Each second the
  server appends the latest frame to `cam`, and closes it when the camera is off.
- The default voice is the first of `server.voices`; the literal `"NATF2"` is removed.
- `session.created` carries both sample rates and the frame length;
  `playground/frontend/{call,audio,ask}.js`, `playground/room.py` and `bench/client.py`
  read it instead of hard-coding 24000 / 1920. The playground's call page gets a camera
  toggle and a stop button. `integrations/livekit/` follows the capabilities.

`/v1/chat/completions` (the non-duplex `chat()`) is not part of this branch.

## Verification

Each layer has its own oracle, all on CPU first:

- **core** (`cargo test`, `pytest tests/core tests/engine`): a stream closes and opens
  again; a window flushes and restarts from `first`; a node reading a stream returns its
  KV to the prompt without finishing; a sampling row returning `None` stops and adds no
  token to the stream; two clocked streams merge per 1 s, only the open one is read when
  the other is closed, and a late one makes the window wait until the deadline;
  truncating `pcm` closes the three upstream streams at their heads and returns no KV
  pages. All PersonaPlex tests pass unchanged.
- **models** (`tests/models/test_minicpm_o.py`, `tests/support/minicpm_o.py`): a tiny
  random checkpoint; the oracle is a port of the vendor's duplex loop (`prepare` /
  `streaming_prefill` / `streaming_generate` / `generate_chunk`), greedy, like the
  `Reference` in `test_moshi.py`. `omni.text` and `speech.s3` must match token for
  token: listening, speaking, cut off by the budget, end of turn, two turns in a row,
  with images, sliding window, three concurrent sessions with a shared prefix. `hear`
  and `see` vectors match the vendor's encoders within `atol`.
- **flow / hift**: against `stepaudio2.Token2wav.stream` with the same chunking and the
  same noise buffer injected, waveforms within `atol`; runs only when the vendor package
  and real weights are present (`-m model`, like the `CESIUM_MIMI` test).
- **kernels**: no new kernels; if the DiT or HiFT needs fast ones, a torch reference and
  a comparison test come first.
- **serving** (`tests/serving/test_realtime.py`): a tiny MiniCPM-o plus a `flow` that
  does no math runs a whole call on CPU: one response per stretch, no more audio from
  the turn after `response.cancel`, image events going into `cam`, both sample rates,
  refusal at capacity. `test_catalog.py` keeps the docs' table true.
- **GPU** (real weights, H200): replay a recording; under greedy decoding, text and S3
  match the vendor code token for token; make a call with microphone and camera;
  `cesium bench minicpm-o` measures sessions at zero late units, with results in
  `bench/results/minicpm-o/`.
- After each step: `pre-commit run --all-files`, no model name in `core/src/sched/`,
  and `mkdocs build --strict`.

## Order

| | Work | What you can see |
|---|---|---|
| 0 | Worktree, branch, `plan/MINICPM-O.md` | This draft is in the repository |
| 1 | Core changes 1 and 2, with tests | `cargo test` passes; PersonaPlex unchanged |
| 2 | `layout`, `hear`, `omni`, `speech`, matched on tiny weights; `pipeline.minicpm_o` (`mic` only at first) | `cesium explain minicpm-o`; text and S3 match the reference token for token |
| 3 | `flow`, `hift`, `voice`, matched against the vendor | A stretch of S3 makes a stretch of waveform matching the reference |
| 4 | Serving: the `duplex` contract, two sample rates, one response per stretch, assembly, catalog, cookbook, playground | A voice call from a browser |
| 5 | GPU: real-weight matching, CUDA graphs, bench | Sessions per card at zero late units |
| 6 | Change 4 and `response.cancel` | Press stop and it stops |
| 7 | Change 3, `see`, image events, video track, camera toggle | It talks while watching the camera |

One commit per change, `subsystem: what changed`, for example
`core: a stream closes and opens again`, `sched: a row that says nothing has stopped`,
`minicpm_o: the backbone speaks a unit a second`,
`calls: a response is a stretch of the output`.

## Risks

- Details of the vendor loop (the `force_flush` chunking at the start of a turn, the
  reference audio's mel normalization changing with the streaming processor's state)
  have been read only up to their call sites. When matching in steps 2 and 3, the source
  code wins, and this draft is corrected to match.
- Whisper's streaming KV is about 150 MB per session (capped at 30 s), close to 10 GB at
  64 sessions. Make it state pages taken on demand, not reserved per slot.
- The cost of two forced-token steps per beat, and whether the deadlines inherited from
  `mic` match the lateness the user hears, are known only on hardware in step 5.
- Context: Qwen3's position limit is 40960, and speech uses about 33 tokens per second,
  so a call lasts about 20 minutes. `sliding_window` keeps only the suffix and would
  lose the system prompt and the reference audio. This branch caps calls with
  `max_session_seconds`.

## Out of scope

Long calls (prompt plus sliding window, ROADMAP "Long calls"), stacked high-frame-rate
images, `/v1/chat/completions` and half-duplex streaming, uploading custom voices,
PersonaPlex and MiniCPM-o in one process, tool calls.

## First round (2026-11-24 to 25, H200)

Numbers and how to read them are in `bench/results/minicpm-o/README.md`; this section
records only conclusions and next steps.

**Measured.** The same 90-second call (a question every 15 seconds), by SGLang-Omni's own
threshold (at most 1% late units):

| | Sessions held | Notes |
|---|---|---|
| SGLang-Omni: documented defaults / the memory recipe from its own records / plus torch.compile | 48 | 1.4% to 2.0% late at 64 |
| SGLang-Omni, plus half-precision vocoder (the strongest tier it lists) | 64 | 8.9% late at 72, 15.9% at 80 |
| cesium, backbone plus speech decoder (no ear, no vocoder) | 104 | Zero late at 96, 1.4% at 112 |

On the first load of real weights, under fp32 greedy decoding, 282 tokens of
`omni.text` and 50 of `speech.s3` match the vendor's `MiniCPMODuplex` token for token.
In bf16 the text matches entirely, and the codes diverge at the 14th.

**What cannot be claimed.** The two columns are not the same thing: theirs is the whole
model, and ours lacks Whisper and flow + HiFT. In its own per-stage timing, a speaking
beat spends 39 ms in the vocoder and 8 ms in perception, and none of that is in our
number yet. 104 is an upper bound for this code once both ends are added, not a result.

**Four fixes along the way.** All structural; the first three had no user before this
call:

1. `pipeline.minicpm_o` gave the backbone's outputs the default buffer, and the door
   reserves one buffer of pages for a call's second output, so every call was refused
   for `memory`; the branch's own tests could not pass. The buffer is now 8192.
2. `in_of` in `deadline.rs`: for a node that reads an element and then speaks a stretch
   (`per_element=0`), the stretch it was speaking was given the next element's
   deadline. The scheduler's rule "earlier than the clock has no value" then held back
   every step of the speaking beat: at 8 sessions a fifth of units were late while the
   card was only 10% busy. It now uses the element the node last read.
3. `runnable` in `window.rs`: a window node with emit pages ran as soon as there was one
   free slot, but a step pushes a stride of pages, so when a reader fell behind the
   session ended with `output window full`. It now waits for room for a whole step, so
   the buffer is the flow control.
4. The tests' coverage guard assumed a tiny random model "does not stop by itself".
   That is false; the line had just never been reached.

**Where the ceiling is.** At 112 sessions the card is only 40% busy. The limit is the
single worker thread per device: at 96 sessions, over 90 seconds, backbone batches take
40 seconds and speech batches 17 seconds, 15,000 batches in all, and speech averages
only 3.5 rows per batch (one code per step, 26 steps per beat, sessions speaking at
staggered times).

**Next round, in order.**

1. `speech` with `decode_steps`: sample a beat's 25 codes back to back on the device,
   for an order of magnitude fewer batches; or give it `own_worker`. Measure, then
   choose.
2. Merge the backbone's two forced tokens per beat (`</unit>`, `<unit>`) into the next
   beat's chunk, so a listening beat takes one step instead of three.
3. The door's `round`: in one beat, a node that reads elements does "one element plus
   what it says", not one step. The door currently admits calls the engine cannot keep;
   past the limit, some sessions starve and units are answered a minute late, which also
   needs looking into.
4. From step 3 of this draft on: `hear`, `flow`, `hift`, `voice`. Rerun this table once
   they are in, so the two columns measure the same thing.
5. The baseline is not rerun. Where between 64 and 72 it stops, and where between 104
   and 112 we stop, has not been measured.

## Third round: the whole model (2026-11-25, H200)

Numbers and how to read them are in "The third round" of
`bench/results/minicpm-o/README.md`; this section records only conclusions and next
steps.

**Installed.** `hear` (second round), `flow.py`, `hift.py`, `voice.py`, `wave.py`: a
call is microphone in, waveform out. Each part is checked against the vendor on real
weights: flow's mel within 7e-6, HiFT's waveform within 6e-4, each beat `Wave` hands
over within 1e-3; microphone to codes still matches token for token. The vendor's
recording matches on CPU only with TF32 off (HiFT accumulates the fundamental frequency
into phase, and an 11-bit convolution turns the same sound into a different waveform).

**Measured.** The same call, flow in half precision with 5 steps (what its `half` tier
runs):

| | Sessions held | Notes |
|---|---|---|
| SGLang-Omni (strongest tier) | 64 | 4/5760 late, median 88 ms, p99 830 ms; 8.9% late at 72 |
| cesium, whole model | 112 | 0/10080 late, 138 / 576 ms; asked for more, it admits 119 to 144, all on time, and refuses the rest |
| cesium, the checkpoint's own 10 steps | 96 | 11/8640 late, 132 / 726 ms |

Question to first sound: cesium median 1.30 to 1.35 s, SGLang-Omni 1.76 s.

**Six fixes along the way.**

1. flow batched only turns "at the same progress with the same number of codes", and
   calls do not start together: each turn ran as its own batch, at 120 ms, and the door
   admitted only 8 sessions. Now rows at any progress and of any length are padded into
   one batch; convolutions look only backward and attention is masked. Four different
   turns run together differ from each run alone by 1e-4.
2. The solver made five thousand Python launches per chunk, 120 ms regardless of rows.
   Captured as CUDA graphs (one per batch size, sharing one set of static tensors): 45 ms
   for one row, 230 ms for 64.
3. The door added up each stepper's step serially, but flow runs on its own worker. The
   scheduler now knows which steppers share a worker (`Manifest::worker`), and a round
   takes the longest worker.
4. When the first unit has fewer than 5 codes, the vendor makes no sound for that
   second, the node handed over nothing, and the benchmark recorded it as a second late:
   all the late units in round 9 were this. Now it hands over a second of silence.
5. HiFT has bidirectional convolutions, so only equal-length frames can be batched, and
   a turn's first and last chunks have arbitrary lengths: each turn cost one more call
   of three hundred kernels. Now one graph is captured per length; `torch.istft` stops
   to inspect the window function and cannot run in a graph, so both transforms are
   written out.
6. The benchmark built one server at the largest level and ran every level on it, with
   147 MB of ear state reserved per session: at 128 sessions 4 were refused for memory.
   Now each level gets a server of its own size (`EACH=1`).

**Where it stops now.** The door. It counts a round as "every call speaking in the same
beat", and flow's worker costs about 6 ms more per session (HiFT runs row by row except
for whole beats; a turn's state is copied into the batch and back), so 124 sessions is
0.8 s per beat. Every level it admits is on time. Beyond that is memory: at context
3200, 472 MB of KV plus 147 MB of ear per session, about 146 sessions.

**Next round, in order.**

1. HiFT batching at any length: mask rows before each convolution, take the STFT's
   right-edge reflection per row, compute the ISTFT window sum per row (the two
   transforms were written out for exactly this). Then one graph per batch size, and
   flow's worker at 2 to 3 ms per row.
2. A turn's flow state in an arena slot, written in place (the estimator's attention
   has no positions; keys are a set, and order does not matter), with no more copying;
   the first 302 frames of one voice are shared by all turns. For now it is torch's own
   memory, so the benchmark can give the arena only 0.75 to 0.82.
3. The door's `round`: one beat of a node that reads elements is "one element plus what
   it says", and the share of time spent speaking can be measured. Both should be
   measured, not assumed to be one step or everyone.
4. A speaking beat spends 250 ms from microphone to text: the backbone takes one token
   per step and waits a scheduling round each step. Merge the forced tokens into the
   chunk, or use `decode_steps`.
5. `see`, serving (`assembly.py`, `catalog.py`, the duplex contract in `calls.py`,
   `response.cancel`), cookbook.

## Fourth round: the eye and the server (2026-11-25)

**The camera is wired differently from change 3 of this draft.** The draft had the
backbone read two streams by clock (`cam` and `mic`). What was built instead: the
camera is not a stream. A frame belongs to the second in which it arrived and comes in
with that second's microphone audio: each 100 ms slice of microphone the server hands
over in a beat carries the latest frame the camera sent before that beat. So "a second
with a frame" and "a second without one" are the same ten positions on the same stream,
and for the former the perception node (`Sense` = `Hear` + `See`) hands over 66 more
vectors (`<image>`, 64, `</image>`) before the ten heard ones, exactly the vendor's unit
order.

- The scheduler gained one number: `Manifest::emit_beside`, the pages a window node may
  hand over in a step beyond one page per position.
- Which second a frame belongs to is decided by the position at which it arrives, so no
  second clock is needed. Turning the camera on and off is just frames arriving or not,
  with no closing and reopening of a stream. With two frames in one second, the later
  one is used.
- Qwen-Omni's `media` stream in the repository already has this shape (one client
  stream, one encoder node).
- Cost: two networks in one stepper, so the cost model sees a mix of seconds with and
  without frames. `See` is still a separate stepper (window 66, reading a frame stream)
  that a future model needing its own `cam` stream can use directly.
- Change 3 (a node reading several streams by time) was not built; it waits until
  Qwen-Omni's live video needs it.

On tiny weights: `See` matches the port of the vendor's code within 1.4e-6; a call with
frames (off, on, off, two frames in one second) matches `Reference` token for token.

**Server.** The contract in `calls.py` is now stated in full (PersonaPlex follows):
`duplex.open(voice, instructions)` gives prompts / sampling / conds per stepper, and the
pipeline maps them to nodes; `duplex.words()` gives a reader that produces text token by
token (Chinese characters spanning several tokens are no longer split); `duplex.paced`
says whether its audio follows the microphone's clock (PersonaPlex yes; MiniCPM-o no,
its output has no clock); `Server.heard_rate` is separate from `sample_rate`, and
`session.created` carries both sample rates and the frame length.
`input_image_buffer.append` (JPEG/PNG) is decoded and resized in a thread pool, and each
second the beat attaches the latest frame to the microphone slice. The catalog has a
`minicpm-o` row, plus `assembly.minicpm_o` and a cookbook page;
`tests/serving/test_realtime_minicpm_o.py` makes a call on CPU with tiny weights and a
vocoder that does no math.

**Not done in this round.** `response.cancel` (change 4's truncation); the WebRTC video
track; the playground call page, the LiveKit plugin and `bench/client.py` still send and
receive at 24 kHz / 1920 without reading `session.created`; `cesium bench minicpm-o` has
no workload; a voice is loaded on the event loop the first time it is picked (a few
seconds, once).

**Measured in the fourth round.** (Numbers and how to read them are in "The fourth
round" of `bench/results/minicpm-o/README.md`.)

| | Sessions held | Notes |
|---|---|---|
| SGLang-Omni (strongest tier, audio) | 64 | Frozen baseline |
| cesium, audio, vocoder batched at any length | 144 | 3/12960 late, 150 / 640 ms; asked for 160, it admits 149, all on time |
| cesium, with camera (one frame a second, context 8192) | 32 | 1/2880 late, 154 / 592 ms; not pushed higher |

On real weights: a 30-second call with frames matches the vendor token for token (119
text tokens, 163 codes); with `cesium serve` running, a call over WebSocket with
`examples/realtime.py`: 30 seconds of microphone up, 9.3 seconds of speech down, zero
late.

**Two things seen only in this round.**

1. Call length is limited by the context: once the window slides past the system
   prompt, the model starts talking nonsense (a call with frames at context 3200 did so
   after half a minute). The vendor keeps the prompt when sliding. What is needed is
   "pin the prompt's pages and drop the middle": KV pages never had to be contiguous in
   position, but `base` and the page table must be split in two, and the kernels' and
   batches' assumptions need checking. This must be done before the server goes into
   production.
2. flow's state is now in the arena (one slot per turn, reserved at bind time for the
   longest voice), and so are the captured graphs' static tensors. Each chunk still
   copies the state into the batch and back; writing in place is not done.

**Next round, in order.** Sliding window that pins the prompt; `response.cancel`; the
WebRTC video track; the playground and LiveKit reading sample rates from
`session.created`; the ceiling with a camera (at 32 sessions the device thread is 73%
busy, and the eye takes 25 to 45 ms per batch running op by op; it could be captured as
a graph or given its own worker); the door's `round`.

**Later the same day.** The prompt-pinning sliding window is done
(`Manifest::keep_prompt`, `release` in `sched/autoregressive.rs`): the prompt's pages
stay at the front of the page table, the window's pages follow, and `base` counts from
the prompt; kernels take keys by relative index in the page table and needed no change.
On a tiny model, a call ten times longer than the context is answered up to its last
second. Rerunning audio after moving flow's state into the arena: 144 sessions at 5
steps (1/12960 late), 112 at 10 steps (zero late), with higher levels refused for
memory.

## Since this note

Confirmed in the code of this worktree, after the fourth round:

- `response.cancel` is handled for MiniCPM-o: `cancel` in `python/cesium/calls.py`
  closes the call's audio stream with `Engine.close` (not `truncate`), drops audio the
  wire still holds, and sends `response.cancelled`.
- `python/cesium/rtc.py` takes a video track when the model sees
  (`server.served.duplex.sees`).
- The playground call page (`playground/frontend/call.js`) and the LiveKit plugin read
  `session.created`.
