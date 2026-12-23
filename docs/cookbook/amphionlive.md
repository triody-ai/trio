# AmphionLive 1.0 9B

Use one GPU for several simultaneous calls. A caller can interrupt the model,
send text while speaking or hand a task to a client tool. The Thinker reads
one 80 ms microphone frame at a time. The Talker synthesizes 48 kHz speech
in a separate process while the Thinker keeps listening.

## Start a server

Use Linux, Python 3.12 and CUDA. Follow the
[AmphionLive model server setup](https://github.com/AmphionTeam/AmphionLive/tree/6b43961e2940af7b560a617159b0d342f2df7f7b/model_serving)
at the linked revision for NeMo, Dots, the reference recordings and the
[unquantized 9B checkpoint](https://huggingface.co/AmphionLive/AmphionLive-1.0-9B).
Build Trio from this checkout in that same environment. Keep the upstream
torch and transformers pins. This integration uses its own entry point.

```bash
# From the Trio checkout, with Rust, maturin and the model environment active
export TRIO_ROOT="$PWD"
maturin develop --release
cd /path/to/AmphionLive/model_serving
export PYTHONPATH="$PWD:$TRIO_ROOT/python:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
TRIO_AMPHION_PACKED_DIT=1 python -m trio_engine.amphionlive \
  --checkpoint weights/amphionlive-9b --port 8765 \
  --max-sessions 36 --max-slots 4096 --no-idle-pause \
  --talker-procs 1 --talker-mode process --batched-dots --batched-dit \
  --dit-rows 32 --dit-patches 64 --talker-cache-prefix --ode-steps 10 \
  --coalesce-ms 3 --cpu-threads 1 --warmup-patches 499 \
  --talker-trim-lead-ms 160 --voice-ref voices/serena_en_ref_16k.wav
```

Keep the full 499-patch warmup for conversations. Short warmups can
leave Dots compiling new cache sizes mid-reply. On an A100 we observed
a Talker CUDA failure during a four-voice test with 16 warmup patches.
Process isolation alone did not prevent that failure under CUDA MPS.

The 36 slots limit admission. They do not guarantee 36 simultaneous
realtime calls. Start with fewer slots on smaller cards. Leave the server
on loopback and use an SSH tunnel for a remote client. It has no built-in
authentication. Check readiness and call it from a second shell in Trio.

```bash
curl -f http://127.0.0.1:8765/healthz
curl -fsS http://127.0.0.1:8765/v1/realtime/capabilities
python examples/amphionlive.py question.wav --out reply.wav \
  --instructions 'Keep each answer to one sentence.'
```

The example needs Python 3.11+ and `websockets>=14`. Give it a mono 16 kHz
PCM16 WAV. It prints the transcript and checks that every input packet
gets exactly one decision. The client allows up to 24 seconds of additional
model time to finish a reply. Use `--drain-ms 0` to hang up after the last
microphone decision. The output WAV concatenates received speech
patches. It omits gaps and cannot retract a patch already written to disk.

## Choose a client

**AmphionLive clients** can connect directly to `ws://127.0.0.1:8765/`.
Use the [native protocol](https://github.com/AmphionTeam/AmphionLive/blob/6b43961e2940af7b560a617159b0d342f2df7f7b/model_serving/amphionlive1/batched_server.py)
for binary PCM, mid-call tool changes and playback feedback. Trio adds
`trio.unit.done` for each Thinker decision on an input frame. Tool tokens
and forced reply headers earn no receipts.

**JSON clients** connect to `ws://127.0.0.1:8765/v1/realtime`. Wait for
`session.created`, send the following event and wait for `session.updated`.

```json
{
  "type": "session.update",
  "event_id": "start",
  "session": {
    "instructions": "Keep each answer to one sentence.",
    "output_modalities": ["audio"],
    "sglang": {"voice": "serena"},
    "trio": {"mode": "qa", "prompt_language": "en", "drain_ms": 8000}
  }
}
```

- Append 1,280 mono PCM16 samples as base64 `audio` in each
  `input_audio_buffer.append` with a unique `event_id` and consecutive
  `sglang.seq` starting at zero. Only the last packet may be shorter.
  `sglang.input_audio.accepted` confirms receipt. `sglang.unit.done`
  confirms the model advanced. Neither means the caller heard speech.
- Play `response.output_audio.delta` at 48 kHz, mono PCM16. With audio
  alone read `response.output_audio_transcript.delta`. Request `"text"`
  to get `response.output_text.delta` instead. Text-only delivery still
  runs the Talker. On `sglang.output.stop`, discard queued playback for
  that response. Watch `response.done` for completion or a cutoff.
- A subsequent `session.update` can switch voices. Wait for the server
  to acknowledge the switch between replies. To use a reference you
  have permission to use, replace `voice` with `reference_audio` inside
  `sglang`, with `media_type` set to `audio/wav` and `data` set to a base64
  mono 16 kHz PCM16 WAV, 1.5–12 seconds. Upstream saves the recording
  under `--clones-dir`. Language can be `en` or `zh` at startup.
- Send `sglang.input_audio.end` with an `event_id` and wait for
  `sglang.input_audio.drained` before `session.close`. The final fragment
  is zero-padded but only its original duration is credited. By default
  an unfinished answer is cut at the final decision. Set `trio.drain_ms`
  to feed up to 30 seconds of extra silence in whole 80 ms steps, stopping
  at the end of the reply. These steps consume context and produce no
  microphone receipts. Keep sending real input instead if the client
  needs to return a tool result. An ended stream accepts only close.

## Send text or answer a tool

Keep streaming the microphone during text and tool turns. Use
`conversation.item.create` with one `input_text` part for typed input.

```json
{"type":"conversation.item.create","event_id":"m1","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"What's the forecast?"}]}}
```

For delegation, set `session.trio.mode` to `delegation` or provide
`session.tools` in the first update. Tools supplement the model's
built-in contract. Each entry has a unique `name`, a `description` and
JSON Schema `parameters`. Validate the name and arguments against your
own allowlist before executing anything. The server sends
`response.function_call_arguments.done` with a JSON-encoded `arguments`
string and a per-call `call_id`. Return the result once on the same socket.

```json
{"type":"conversation.item.create","event_id":"r1","item":{"type":"function_call_output","call_id":"<call_id>","output":"Rain after 5 pm."}}
```

The client supplies the result. Trio correlates it to the model's original
frame and the upstream turn manager decides when to read it. The server
forwards `trio.input.read`, `trio.input.deferred`, `trio.tool_call.rejected`,
`trio.session.continued` and, with `--user-asr`, `trio.user.text` with the
native payload under `event`. For extended calls see upstream's
`--continuation` and cache settings.

## Diagnose a call

`GET /status` includes `active_sessions`, `closed_with_error`, `vad_rows`
and `vad_batches`. Under overlapping QA calls the last two should increase
when ASR is off. Graph verification can fall back to sequential headers.
A dead engine or Talker returns HTTP 503 and closes calls with code 1011.
Restart the server before accepting more calls.
