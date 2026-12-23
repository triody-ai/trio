# AmphionLive 9B long calls

The short GoodCall trace does not cover this failure. In the original
four-voice demo a reply could grow beyond the Dots caches warmed at
startup. In a thread, FX tracing can replace module calls for the entire
Python process. One live NeMo convolution entered FX's module_call_wrapper
and failed with "module is not installed as a submodule". Other failures
surfaced as asynchronous CUDA errors on both workers. The trace does
not identify which GPU kernel failed.

The optimized Talker now defaults to a separate process. This isolates
FX and CUDA contexts. A command asking for thread mode with fewer than
499 warmup patches also selects process mode and logs the change. For
the legacy shared process use explicit `--talker-mode thread` with full
warmup. New graphs in that mode still share the encoder's process.
Use the pinned historical commits to reproduce the original GoodCall runs.

Process mode now installs Trio's Dots batching and vocoder inside each
spawned worker. The packed DiT and patch clock switches also reach that
worker. Separate CUDA contexts still cost memory and can change throughput. If the engine thread or a
Talker worker dies, the server rejects new requests with HTTP 503,
reports zero capacity and closes existing sockets with code 1011.
Restart the failed server before admitting new calls.

## Replay

Use the [same checkpoint and dependencies](README.md). From the upstream
model_serving directory, with the Trio checkout on PYTHONPATH, run

```bash
OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONPATH="$PWD:$PYTHONPATH" \
python -m trio_engine.amphionlive --checkpoint weights/amphionlive-9b \
  --port 8765 --max-sessions 4 --max-slots 4096 --no-idle-pause \
  --talker-procs 1 --batched-dots --batched-dit --dit-rows 8 --dit-patches 64 \
  --talker-cache-prefix --ode-steps 10 --coalesce-ms 0 --cpu-threads 1 \
  --warmup-patches 499 --voice-ref voices/serena_en_ref_16k.wav
```

Prepare four short 16 kHz mono PCM16 WAVs. For this test the inputs were
synthesized with the macOS Samantha voice at 165 words per minute.

1. What is the capital of France?
2. Tell me a long story about a little fox trying to fly to the moon. Include lots of details.
3. Wait, stop! What color is the fox?
4. Tell me the days of the week, in order.

Run on a dedicated server with no other clients. The script requires
Python 3.12 and the upstream websockets package.

```bash
python long_calls.py 1.wav 2.wav 3.wav 4.wav --seconds 180 --redials 4
```

Four independent QA sessions receive the same 80 ms packets. The client
switches voices as the browser does. Every minute includes a 25 s window
for a long answer and a second story interrupted after 8 s. Each cycle
ends with abrupt simultaneous hangups and a check that all slots are free.
The test checks ordered decisions, nonzero output PCM near the end of each
call and server errors. It allows up to two seconds of decisions in flight at
disconnect. This is a stability check, not a timing or singing-quality test.

## Validation status

A local two-worker reproduction paused FX tracing in one worker and
ran an independent linear layer in the other. Threads reproduced the
NeMo exception. Spawning a process for the trace let the layer run.
Unit tests cover dead workers, admission, both WebSocket handshakes
and the choice of worker mode.

The A100 run stopped during warmup. There is no completed GPU long-call
result for this patch. Two local synthetic GoodCall latency tests missed
the caller timing or loopback p99 thresholds. Those tests use a fake
server and do not exercise this worker implementation.
