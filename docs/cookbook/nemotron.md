# Nemotron 3 Nano Omni

[NVIDIA's 30B A3B FP8 checkpoint](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8)
takes text, RGB images and audio clips. Answers are text. The server accepts
chat completions, including streaming responses, and plain text completions.

## Serve it

Install from this checkout on a single GPU with room for the weights, the
arena and intermediate activations. The configuration below ran on one
H200 with PyTorch 2.15.0, CUDA 13.2 and Transformers 5.3.0. The test
checkpoint revision was `0acd4b1c237eab45d3977b1b46631919e9a75774`.

```bash
pip install '.[nemotron]'
trio serve nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8 \
  --device cuda --gpu-memory-utilization 0.57 --max-num-batched-tokens 512
```

A local snapshot works too. Keep the standalone `chat_template.jinja` next
to the tokenizer. The inline template in this checkpoint cannot render a
list of media parts. The decoder defaults to short answers. Include the
checkpoint's `/think` directive in a user message to request reasoning mode.

## Ask about an image and a recording

Use an inline image data URL and base64 WAV. Either part can be omitted.
The server resamples audio to 16 kHz and accepts up to 30 seconds per clip.

```python
from base64 import b64encode
from pathlib import Path

import httpx


def encoded(path):
    return b64encode(Path(path).read_bytes()).decode("ascii")


parts = [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded("board.png")}},
    {"type": "input_audio", "input_audio": {"format": "wav", "data": encoded("question.wav")}},
    {"type": "text", "text": "Answer the spoken question using the board."},
]
reply = httpx.post(
    "http://localhost:8000/v1/chat/completions",
    json={"messages": [{"role": "user", "content": parts}], "temperature": 0, "max_tokens": 64},
    timeout=120,
)
reply.raise_for_status()
print(reply.json()["choices"][0]["message"]["content"])
```

## How it runs

`trio explain nemotron` shows the encoder feeding a single autoregressive
decoder. Each media vector occupies one page at a placeholder in the prompt.
RADIO-H uses a single grid of up to 256 merged patches, with aspect ratios
between 1:4 and 4:1. Parakeet groups equal-length clips. The decoder uses
paged attention, one resident state page per Mamba-2 layer per session, and
a shared expert alongside the selected routed experts. The FP8 path uses
tensor-wise scales from the checkpoint.

On Hopper with Triton and PyTorch's tensor-wise FP8 matmul, the decoder
loads expert matrices directly into contiguous banks. It uses a matrix-vector
kernel through 16 tokens and grouped FP8 products for larger steps. Mamba-2
keeps its state in FP32. New prompts of equal length share a scan. In mixed
steps, ongoing decodes update their own pages and then return to token order.
Pure decode steps of up to 64 rows and 512 KV pages per row can replay CUDA
graphs. Larger steps still use the device kernels. Padded rows skip state
writes. RADIO-H groups up to eight equal-size frames.

Other devices use the eager decoder. Pass `fast=False` to `Nemotron` to
disable the decoder optimizations in Python, or use `TRIO_REFERENCE_KERNELS=1`
to request reference kernels across Trio. Audio clips are processed whole.
Video, speech output and continuous microphone calls are unsupported.

## Measuring a local server

Run these commands on the server host. Each row count gets one warm-up
burst before measurement. The second command takes a PNG board and WAV
questions that ask for a gate number.

```bash
python scripts/nemotron_bench.py --rows 1 4 8 16 32 64 --trials 3
python scripts/nemotron_bench.py --rows 1 2 --trials 5 --board board.png --questions paris.wav london.wav
```

The JSON lines include seconds to first nonempty content (which can be a
newline), elapsed time, text, finish reason and wall time for the entire
burst. Only the counting task reports throughput. It requires each response
to reach the 24-token limit. Check the answers as well as the timings.

One H200, same checkpoint and launch flags as above, temperature zero.
Median burst times over loopback, compared with commit `aa89769` on the same
card. Five measured bursts at one and two requests, three at four and eight.

| Input | Requests | Previous | Optimized |
| --- | ---: | ---: | ---: |
| Image and spoken gate question | 1 | 1064 ms | 211 ms |
| Image and spoken gate question | 2 | 1784 ms | 400 ms |
| Count, 24 tokens per request | 1 | 1557 ms | 159 ms |
| Count, 24 tokens per request | 4 | 3396 ms | 235 ms |
| Count, 24 tokens per request | 8 | 4851 ms | 299 ms |

The eight-request burst rose from 39.6 to 642.7 generated tokens/s.
All 15 gate answers matched. Of 41 counting replies, 39 matched exactly.
Two used different comma spacing, changing how many numbers fit in the limit.
The baseline also produced both formats across repeats. FP8 reductions can
change rounding. On synthetic activations through the first and last MoE
layers with checkpoint weights, the largest observed relative L2 difference
was 0.141%. These short bursts do not measure steady-state capacity or
accuracy on a representative workload.

## Update a generation while it runs

With the Nemotron server, open one WebSocket per generation at `/v1/duplex`
using the same bearer key as chat. Send these two messages without waiting
for generation to finish.

```json
{"type":"start","messages":[{"role":"user","content":"Track the board."}],"max_tokens":256,"temperature":0}
{"type":"append","input_id":1,"content":[{"type":"text","text":"\nThe red light is on.\n"}]}
```

Both accept the same inline image_url and input_audio parts as chat. Only
start applies the chat template. Each append adds positions in order to the
current sequence, without a role wrapper or a second generation prompt.
Use a checkpoint and prompt suited to interleaved input. Scheduling alone
does not teach a model to change course.

* `input.accepted` returns the input_id (0 for start, then 1, 2, …) and
  first_position, the earliest zero-based sample that can use it. A sample
  already launched completes on the old context. Multiple updates may land
  together.
* `delta` carries text, position of the sample releasing it and input_id
  visible at that position. A token boundary need not be a character or
  application command boundary. Do not commit partially decoded commands.
* `done` carries finish_reason and input_id. Cancel with
  `{"type":"cancel"}` or disconnect. An error terminates this generation.

When the encoder and decoder share a worker, leading text too short to
fill a decoder batch can run with the first encoded media positions.
The media bytes arrive with the fragment. No timer waits for another
upload. Separate workers can still run the leading text alongside the
encoder. A boundary for saving a reusable prefix still gets its own step.

The live admission window holds up to 8192 media positions at a time.
All fragments share one context and output budget. Limit the rate of new
observations upstream. This endpoint does not provide rollover, voice
activity detection or acoustic output.

### Set an image budget

Send `"image_patch_budgets": true` on start to discover the encoder's
supported sizes. The first `input.accepted` on this model includes
`"image_patch_budgets": [64, 128, 256]`. A client can then request a
smaller grid for a subsequent image, for example
`{"type":"image_url","image_url":{"url":"data:image/png;base64,...","max_patches":64}}`.
Omitting the field keeps the 256-position ceiling. Each image has its
own limit. The actual number of merged patches depends on aspect ratio.
A 640 by 400 image takes 60 positions at 64 and 247 by default, plus
the two image delimiters. The caller chooses image content and must
preserve the coordinate frame when interpreting output.

### Continue after a sampled stop

Set `pause_on_eos: true` on start to retain the sequence while a peer
collects feedback. Check the first `input.accepted` for the same flag.
When a stop token ends the current input and output budget remains,
the worker sends `{"type":"paused","input_id":0,"position":7}` in place
of done. Sampling sleeps with KV and recurrent state intact. Within four
seconds either append input 1 or send `{"type":"finish","input_id":0}`
to receive done. If an append is already in flight, wait for its admission.
Cancel and disconnect still release the session.

The stop token occupies a sample position. The next append follows it,
so provide the checkpoint's expected role markers without duplicating
the stop. Positions, input IDs and the original output limit continue
across turns. An explicit stop string or exhausted budget ends the
generation normally. With no opt-in, the first current stop ends it.

### Keep the sequence between utterances

Request both `"retain": true` and `"pause_on_eos": true` at start.
A retained decoder waits up to 60 seconds at a stop. It keeps generated
tokens, earlier observations, attention pages and recurrent state. Check
`retain` in `input.accepted` before using the extension. A retained
`input.accepted` also reports `context_limit`, `context_used` (including
samples preceding `first_position`), `output_remaining` and
`context_remaining`. The last field is room for new input after reserving
the remaining samples. `max_tokens` limits the whole sequence. Close it
and start another before either budget is exhausted.

Set `prefill_only: true` to process an observation without asking for an
answer. Start renders the chat template with no generation prompt.
For example, admit the initial screen and a change before the user speaks.
Replace the sample URLs with data URLs containing real images.

```json
{"type":"start","retain":true,"pause_on_eos":true,"prefill_only":true,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,...","max_patches":64}}]}]}
{"type":"append","input_id":1,"prefill_only":true,"content":[{"type":"text","text":"\n<|im_start|>user\n"},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,...","max_patches":64}},{"type":"text","text":"<|im_end|>"}]}
```

Wait for `input.accepted` with `prefill_only: true` after each message.
Admission queues the work and does not wait for GPU completion. No
`paused` or `delta` follows. These observations advance input IDs and
consume context. They leave `first_position` and the output budget
unchanged. A normal append, including a new audio stream, can then
request the first sample. Use input ID 2 after the example above.

Silent appends are valid while paused after an observation, an interrupt
or a sampled stop. Append accepts raw parts, so close each completed
user turn and leave out the assistant prompt until requesting an answer.
Use text, images or complete `input_audio` clips. An open `stream_audio`
and `prefill_only` cannot share a message. As at a sampled stop, send
`finish` with the latest input ID to release the paused session.

A user can interrupt an active answer with
`{"type":"interrupt","input_id":0}`, naming the latest admitted input.
Discard further deltas for that answer while waiting for `interrupted`.
The scheduler stops at the next sample boundary. A sample already
launched is retained but its text is suppressed. The acknowledgment
includes `first_position`, the next sample position, and `needs_eos`.
Only when `needs_eos` is true, add the assistant's end marker to the
beginning of the next append. The same request at a natural pause gets
an acknowledgment with `needs_eos: false`. A cut cannot retract a
command already delivered to the client. To end on a cut, send `finish`.

After `paused` or `interrupted`, an append can open another audio stream
on this sequence. Supply the template delimiters as text. For example,
after a natural stop send

```json
{"type":"append","input_id":1,"stream_audio":true,"content":[{"type":"text","text":"\n<|im_start|>user\n"},{"type":"audio"},{"type":"text","text":"<|im_end|>\n<|im_start|>assistant\n<think></think>"}]}
```

Wait for `audio.open` with this input ID, upload PCM and commit as
below. The usual `input.accepted` and deltas follow. The template must
leave a nonempty prefix before the audio. During any retained audio
upload, two optional messages add context without sampling. Neither
increments the input ID or needs an acknowledgment.

* `{"type":"audio.image","image_url":{"url":"data:image/jpeg;base64,...","max_patches":64}}`
  adds a frame at the current end of the prefix. Up to `audio_images`
  such frames are allowed per upload (12). The retained branch keeps each
  admitted image, so `defer_image` and replacement on commit are unavailable.
* With `audio_flush` advertised, `{"type":"audio.flush"}` prefills at least
  640 ms of fresh PCM as a complete native clip. Choose natural acoustic
  boundaries, since each clip is normalized independently. The same 30 s
  limit applies to the sum of all clips in an upload. A final commit
  immediately after a flush needs a nonempty assistant suffix.

Input order follows completed segments. For example, a flush, an image
and a commit with fresh PCM present the first clip, the frame and the
remaining clip to the decoder, in that order. Without a flush all the
audio follows the frames. Cancel or disconnect to abandon an open upload.

### Prefill before speech ends

To overlap the stable part of the prompt with microphone input, use one
open audio part as the final media element. The server renders the same
template as for a WAV. It schedules text and images preceding the audio
without sampling, retaining KV pages and recurrent state.

```json
{"type":"start","stream_audio":true,"messages":[{"role":"user","content":[{"type":"audio"},{"type":"text","text":"Answer briefly."}]}],"max_tokens":128,"temperature":0}
```

After `audio.open` (rate 16000, prefix_tokens counts admitted positions),
send nonempty binary frames of signed little-endian mono PCM16 at that rate.
End with `{"type":"audio.commit"}` or cancel. The clip is limited to 30 s
and the upload to 35 s. Commit encodes one complete clip because features
use utterance-wide statistics. Generation continues from the retained prefix
at sample zero, starting with `input.accepted`. Only then can append messages
follow. Admission of a prefix does not guarantee computation has finished.

### Change the image during an upload

With one initial image before the open audio, `audio.open` advertises
`replace_image: true`. Keep sending PCM. If several pictures arrive,
send just the last one with the commit. The data URL uses the same
format as an initial image.

```json
{"type":"audio.commit","image_url":{"url":"data:image/jpeg;base64,..."}}
```

Check for `image_replaced: true` in the first `input.accepted` before
using any output. A replacement occupies the original image position.
No sample sees both images. If the old image was already prefetched,
the server releases that branch, starts a new one and can reuse a
matching public instruction prefix. The upload stays on the same socket.

For rapidly changing inputs, include `defer_image: true` on `start`.
When `audio.open` confirms `image_deferred: true`, the decoder prefills
only through the text preceding the image. At commit it consumes the
replacement or, if omitted, the initial image, followed by the audio.
This saves a visual encoding if the image changed. A stable image can
finish earlier with the default eager prefill. In either mode a change
after commit needs a separate update or cancellation.

### Reuse a public instruction prefix

Set `"cache_system": true` on `start` only when the first system message
is plain text intended for reuse across requests on this worker. This is
opt-in and applies to normal and streaming-audio starts. Do not opt in for
system messages containing private data. The first `input.accepted` reports
`reused_tokens`, zero on a miss. It counts input positions, not milliseconds.

The server renders the system message separately and verifies the prefix
against the full template. Only complete KV pages within the first 4096
system positions qualify. The scheduler compares the exact token IDs and
decoder identity. No image positions, voice, user turns, generated output
or action history enter this checkpoint. A new request still supplies the
entire current prompt. A disconnect releases the branch. The public checkpoint
can remain for the next request.

A hybrid decoder needs attention pages and the recurrent state at the
same boundary. The arena retains one evictable checkpoint. Each reader
shares immutable KV, reads the saved state on its first step, and writes
its own state. Replacing the checkpoint cannot invalidate an active reader.
If room is tight the scheduler can skip caching or evict the checkpoint.
Short or rapidly changing instructions can cost more to split than they
save. Compare quality and elapsed time on the target device. Different
chunk shapes can change floating-point rounding.
