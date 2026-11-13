# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

cesium is the real-time inference engine for live intelligence: LLMs, omni models, TTS, diffusion and full-duplex speech, with one scheduler for the whole model graph. The scheduler and data structures are Rust (`core/`, exposed to Python as `cesium._core` via pyo3/maturin); model code, kernels, the engine loop and the HTTP server are Python (`python/cesium/`). `docs/DESIGN.md` is the reasoning behind the shape; read it before changing the scheduler, the arena or the pipeline format.

## Commands

```bash
scripts/dev_setup.sh && pre-commit install     # once: what the CPU suite needs, and the hooks
pre-commit run --all-files                     # lint, as CI's `lint` runs it: ruff (check and format), cargo fmt, where a test lives
maturin develop --release                      # build the Rust core into the venv (.venv); rerun after any change in core/
cargo clippy --all-targets --all-features --locked -- -D warnings && cargo test --locked   # Rust checks (CI's `rust`)
pytest -m "not gpu and not model"              # CPU suite, what CI runs
pytest tests/models/test_llama.py -k qwen2            # one file / one case
cargo test -p cesium-core sched::                # Rust tests in one module
CESIUM_REFERENCE_KERNELS=1 pytest ...            # force torch reference kernels: splits a wrong answer into "kernel" or "model"
modal run scripts/modal_gpu.py                 # GPU tests (-m gpu) on Modal; see the script's docstring for --gen/--speech/--voices/--trace etc.
```

While working, run the tests of what you touched, not the suite: CONTRIBUTING.md has the table (a change to `core/` is `cargo test` and `pytest tests/core tests/engine`). Everything is for once, before a pull request. CI does not run everything either: lint, the Rust checks and the docs run for every pull request, and the tests wait for a label a maintainer adds (`run-lint-only`, `run-unit-test-ci-only`, `run-gpu-ci`, and `run-on-h100` for the card; the rules are `.github/scripts/resolve_ci_labels.py`, and CONTRIBUTING.md says what each is for). The whole CPU suite and the packaging run on main every night.

Test markers: `gpu` needs CUDA (skipped where there is none), `model` downloads weights. There is no GPU locally; GPU work goes through `scripts/modal_*.py` or the `scripts/pod_*.sh` scripts on a rented box, and CI rents a card for `run-gpu-ci` (`scripts/ci/runpod_gpu.sh`).

`tests/` is a directory a layer, each with the oracle its tests are held to: `core` (the binding), `kernels` (the torch reference), `models` (transformers, diffusers, the vendor's loop), `engine` (steppers whose outputs are known; eager, for a captured graph), `serving` (what the engine gives for the same request), `bench`, `programs` (the playground, the LiveKit plugin), `ci`. What tests share is `tests/support/` (the builders of tiny checkpoints, the oracles, a tiny server) and the fixtures of `tests/conftest.py`; no test file imports another, and no test waits a while and looks: "What a test is for" in CONTRIBUTING.md, and `.github/scripts/check_tests.py` holds the layout.

CLI (`cesium.cli`): `cesium serve <model>` (the pipeline is read from the checkpoint; `--pipeline` overrides, `--device cuda:0,cuda:1 --gpu-memory-utilization 0.9,0.6` fit a machine), `cesium models` (what is served), `cesium generate`, `cesium explain <pipeline>` (prints a pipeline), `cesium convert-dit`.

What is served is one table, `python/cesium/catalog.py`: a row a pipeline (how its checkpoints are recognised, its endpoints, its usual model, its workload, its extra). The CLI's choices, `cesium bench`'s defaults, the server's ready message and the table in README and `docs/index.md` are read from it (`tests/serving/test_catalog.py` keeps the docs' copy true); a new pipeline is a row there and a page `docs/cookbook/<pipeline>.md`. `docs/` is what the outside reads, and all of it is the site (`mkdocs build --strict`): `get_started`, `serving`, `cookbook`, and the design pages (`DESIGN.md`, `NAMING.md`). `playground/` is the pages for a browser, a program of its own (`python playground/app.py --api-base URL`): it imports nothing of cesium, is not in the wheel, and reaches a server only through its API (`tests/programs/test_playground.py`); the server has no page. Its `room.py` opens the other sessions the page shows beside yours and reads them as the benchmark does (a call's frame k is due when the microphone gave frame k). `plan/` is the working notes a change was planned in (research, design drafts, logs of a branch, the roadmap and `STREAMS.md`, where the data structures go next); nothing there is published, and a note that becomes true of the product is rewritten into `docs/`, not linked from it.

Benchmarks: `cesium bench <pipeline>` (the sessions a machine keeps on time, attribution, TTFT/TPOT/RTF; `plan/BENCH.md` defines the readings, `python/cesium/bench/` is the code), `python -m cesium.bench.client --url ...` (the same readings against a server already running, any engine's), `scripts/modal_cesium_compare.py` (cesium vs vLLM-Omni). Results live in `bench/results/`; numbers are single runs, differences under ~10% are noise.

## Architecture

The real world is streams with clocks. Four data structures follow from that sentence, nothing else (`core/src/lib.rs`); every name is something done to a stream (open, append, close, truncate, read) or a quantity of a clock (time, rate, lead, deadline). `docs/NAMING.md` has the vocabulary; a concept that cannot be said in it should be deleted, not renamed.

- **Stream** (`core/src/stream.rs`): positions in order, written by one node (called `node.output`, e.g. `thinker.text`) or given by the client, read by any. The buffer is the only flow control; a stream closes when nothing more comes; truncation rolls its writer and everything downstream back (barge-in). A clock (`start`, `rate`, `lead`) says position p is due at `start + p / rate`; the deadline is that time less the lead, inherited upstream through each reader's period.
- **Stepper** (`python/cesium/stepper.py`): every network is a stepper with `manifest` (what it needs and how it advances), `bind` (take pages once), `step(steps)` (advance a batch). A manifest advances exactly one way: `autoregressive`, a window (`stride`, `lookback`, `first`) or `num_inference_steps` of denoising (core: `Advance` in `sched/mod.rs`). It also carries the reservation (`period`, `budget`), `emit` (page bytes for a second output), `decode_steps`, `own_worker` (a worker of its own) and `chunk_rows`, `chunk_tokens` (its prompts run apart, as programs of these sizes), `position_rows` (the sizes of batch its single positions run as, which is how the cost model counts a batch). Prefill is just a step over n tokens; chunking is the scheduler's choice. A stepper never chooses steps and never allocates device memory itself.
- **Page** (`core/src/page.rs`, `python/cesium/arena.py`): one arena per device, one allocator over all of them. Weights, KV, latents, recurrent state and inter-model hidden states are pages (refcounted, content-indexed for prefix caching, LRU-evicted). Preemption = free the pages, recompute later.
- **Pipeline** (`core/src/pipeline.rs`, `python/cesium/pipeline.py`): nodes and streams, as plain data. A node names its stepper (how it advances is read from the stepper's manifest at open, never repeated in the pipeline), reads at most one stream and writes named ones: `p.add("thinker", outputs=("text", "hidden"))` returns `thinker.text, thinker.hidden`. A stream no node writes is one the client gives (`p.input("media")`). A session says what it means by name: prompts, sampling and conds by node; clocks and inputs by stream. Builders (`pipeline.llm`, `pipeline.orpheus`, `pipeline.qwen_omni`, `pipeline.qwen3_omni`, `pipeline.diffusion`) live in `pipeline.py`; `cesium explain` prints one.

Scheduling (`core/src/sched/`, the bulk of the Rust; a file a part: `door.rs`, `deadline.rs`, `tick.rs`, `complete.rs`, `rewind.rs`, and the types they share in `mod.rs`): per stepper per round, order runnable nodes earliest-deadline-first and pack steps under token/time/deadline budgets; memory is taken as steps are packed (admission), and a running session that cannot grow preempts the most recently admitted one. Cost is additive per step and fit online by RLS (`cost.rs`). The scheduler names no model: it sees streams, pages and nodes waiting for positions. `core/src/py.rs` is the pyo3 boundary.

Execution (`python/cesium/engine.py`): one process, one scheduler. Each device has a `Worker` (a thread with `cuda_streams` on every device); a worker that finishes a step calls the scheduler itself. Prompts may stream in through `Engine.append` / `Engine.close`; `Engine.truncate(session, "thinker.text", at=pos)` rolls back by stream name. Python runs the math only; what runs next is decided in Rust. `graph.py` captures decode (and prompt) batches as CUDA graphs per batch-size bucket. `batch.py` builds the step batches handed to steppers. `server.py` is the OpenAI-compatible API (Starlette), including streamed audio.

Serving, and what a server owes the outside (`docs/serving/production.md`; the note it was planned in is `plan/PRODUCTION.md`): on time, or refused. `Scheduler::open` has a door (`admit` in `sched/door.rs`): a session is opened or refused with a `Refusal` (`closing`, `sessions`; and for a session the world still feeds, `memory` and `late`), which reaches Python as `Refused` and a client as a 503 or a call's `error`. What was handed over and what came late is counted in the scheduler (`core/src/count.rs`) and read in one call (`Engine.counts`); nothing that serves adds Python work to the engine's thread. `python/cesium/front.py` is what every server has whatever it serves: the refusal's shape, `/health`, `/ready`, `/metrics`, the request's name, the one key, and how a server leaves (`Leaving`: shut the door, wait for the sessions). `server.py` holds each session as a `Session` (opened before its answer begins, let go of with its reader, a line in the log when it ends); `videos.py` is the MiniMax-H3 server on the same front. `integrations/livekit/` is a LiveKit realtime model that calls a server, a program of its own like the playground (`tests/programs/test_livekit.py`); `tests/serving/test_realtime.py` serves calls on a CPU with a tiny PersonaPlex and a codec that does no math.

Models (`python/cesium/models/`): `DECODERS` in `models/__init__.py` maps HF `model_type` to a stepper class; one file per architecture family (`llama.py` covers Llama/Mistral/Qwen2/Qwen3/Qwen3-MoE; `qwen35.py` hybrid linear attention; `qwen_omni.py` / `qwen3_omni.py` thinker + talker + vocoder; `moshi.py` PersonaPlex; `snac.py`, `dit.py`, `vae.py`), or a package where a family is several models: `h3/` is MiniMax-H3, a file a part (`geometry`, `layout`, `sampler`, `encoder`, `transformer`, `request`, `conditioner`, `decoder`), reached as `cesium.models.h3` whichever file a name is in.

Kernels (`python/cesium/kernels/`): a registry keyed by op name, implementations registered in preference order (Triton in `paged.py`/`moe.py` first, torch references in `reference.py`/`gdn.py` last). Models call `kernels.select(op, device)` at bind time.

## Rules (from CONTRIBUTING.md)

- The scheduler has no model-specific code. If a model needs something it cannot express, change the data structures, don't add a branch.
- Steppers take all device memory (weights, per-session state) from the arena at bind time.
- Every fast kernel has a torch reference and a test comparing them.
- Model correctness is token-exact against transformers (or diffusers) on tiny random models built in the test (see `tests/models/test_llama.py`). Add a case there before changing a model file.
- Each layer has its own oracle (kernels vs references, models vs transformers, scheduler unit tests); check a change in its own layer.
- Commits are small and build on their own. Subject is `subsystem: what changed` in lowercase prose (e.g. `kernels: ...`, `qwen3_omni: ...`, `bench: ...`); body says why.

## Git

- Nothing in a commit, tag, branch name, PR or comment says who or what wrote it: no co-author trailers, no "generated with", no mention of AI, agents or assistants. The author is the repository's configured git user.
- A message says only what changed and why, in the style of the history around it.
- Changes reach `main` through a pull request merged with a merge commit, never squashed: a series is one commit per change and stays that way.
- A release is an annotated tag `vX.Y.Z` on `main`, made by `.github/workflows/release.yml` (run by hand on the commit `release: version X.Y.Z`) and by nothing else. Its subject is the release's title and its body the notes, both read from that version's section of CHANGELOG.md (`## X.Y.Z: title`); the version is written in `core/Cargo.toml` alone.
