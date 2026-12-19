# MiMo-V2.6-Flash-RL

Run the [RL checkpoint](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL) with native images and speech. The worker accepts chat completions and retained duplex sessions. It uses the model's non-thinking template and greedy decoding.

## Launch

Use a dedicated Linux CUDA environment with Python 3.12, a compatible NVIDIA driver, a C++ build toolchain, and Rust for the Trio extension. The tested host was a single B300. Allow 300 GB of local disk. The main weights, audio tokenizer and indexed MTP file total about 175 GB. The separate DFlash draft is optional and is excluded. The full model needs much more VRAM than a single 96 GB device. This command keeps the API private on the GPU host.

```sh
uv venv --python 3.12 .mimo
uv pip install --python .mimo/bin/python '.[mimo]'
.mimo/bin/trio serve XiaomiMiMo/MiMo-V2.6-Flash-RL --pipeline mimo-flash \
    --host 127.0.0.1 --context 32768 --sessions 2 --memory 0.88
```

For a local checkpoint, pass its directory. Include audio_tokenizer/config.json and audio_tokenizer/model.safetensors. The launcher pins the hosted snapshot to revision 9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92. Review custom model code before loading a local snapshot. Set --tensor-parallel-size for equal GPU ranks. Pass `--enforce-eager` for a control run. By default only the decode path uses CUDA graphs. With two sessions we capture sizes 1 and 2 while dynamic multimodal prefill stays eager. The default prefill budget is 4,096 tokens per batch. Use `--max-num-batched-tokens` to change it. Use one uniform GPU-memory fraction for all ranks. Cold startup, peak memory and steady state depend on GPU, library versions and cache state.

## Execution boundary

Trio owns the duplex socket, append-only conversation, input positions, media budgets and cancellation. Its in-process [execution adapter](https://github.com/triody-ai/trio/blob/mimo-flash-duplex/python/trio_engine/models/mimo_executor.py) calls vLLM V1 for the multimodal encoders, tensor parallel ranks, KV cache and packed MXFP4 kernels. There is no second HTTP server. Each generation provides the canonical prompt and stable media content IDs. Prefix blocks can be reused while resident. This is logical retention with prefix caching. It does not guarantee that compatible KV blocks remain pinned across requests.

The [native Trio stepper](https://github.com/triody-ai/trio/blob/mimo-flash-duplex/python/trio_engine/models/mimo_native.py) is a separate numerical reference for the text backbone. It implements mixed sliding and full attention, asymmetric Q/K and V, partial rotary positions, paged KV, routed experts and checkpoint scale layouts. Its validation on small models does not measure full-model native GPU throughput.

## Duplex behavior

A start request can enable retain and pause_on_eos and reserve max_tokens across turns. Each append increments input_id. A prefill_only input warms a prefix with a disposable prediction. No hidden prediction is added to the next turn. Only published output survives an interruption. For a new user turn append the rendered role boundaries, including an end marker after an interruption that sets needs_eos. Media parts carry no template markers. Supply a data URI for an inline JPEG or PNG, or input_audio with base64 mono WAV.

For live speech include a single audio placeholder and stream_audio=true. Wait for audio.open and send 16 kHz mono PCM16LE packets. Up to one audio.image may refresh the screen at the endpoint. Send audio.commit once at the end. The worker keeps speech continuous through packet boundaries and encodes the whole clip at commit. Partial audio flush is unsupported. Inspect /metrics/live for counts of generated and reused positions. Keep this worker on a private network. Set `TRIO_API_KEY` on the server and benchmark client to require a bearer token for /v1. Terminate TLS before remote access. Health and metrics endpoints are for the operator.

## Measuring a single live connection

Run this in the source checkout after starting the worker. Use a short synthesized greeting in mono 16 kHz PCM16 WAV format.

```sh
.mimo/bin/python scripts/mimo_bench.py --runs 6 --wav greeting.wav
```

Each run starts a new session, sends a greeting, asks for a count in English, shows a rectangle, sends speech alongside that same image, and asks the color from memory. The series number changes the initial text, picture and audio padding. To compare two configurations repeat `--series 741058` on separate worker processes. Use `--interrupt` to interrupt a count after its first delta, verify the new input ID and score the replacement arithmetic request. Keep the first run separate to see the cost of first use. `first_ms` runs from WebSocket send to the first public delta, including CPU processing. The decode row measures positions after the first delta through the stop token. Inspect the replies as well as speed. This measures neither concurrent capacity nor desktop execution.

First use can compile CUDA kernels and fetch FlashInfer cubins. Persist the Hugging Face and GPU kernel caches. Exercise all modalities before admitting interactive traffic. One way to observe the cost is to compare /metrics/live before and after a session. Use differences in the cumulative first_token_ms and first_tokens counters for mean engine time to the first sampled token. The first_delta_ms and first_deltas counters cover the first nonempty text. Prefills count toward work and cache usage, but do not contribute a visible token.
