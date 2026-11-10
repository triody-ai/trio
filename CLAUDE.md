# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

omni is a multimodal inference engine (LLMs, omni models, TTS, diffusion) with one scheduler for the whole model graph. The scheduler and data structures are Rust (`core/`, exposed to Python as `omni._core` via pyo3/maturin); model code, kernels, the engine loop and the HTTP server are Python (`python/omni/`). `docs/DESIGN.md` is the reasoning behind the shape; read it before changing the scheduler, the arena or the plan format.

## Commands

```bash
maturin develop --release                      # build the Rust core into the venv (.venv); rerun after any change in core/
cargo fmt --check && cargo clippy --all-targets --all-features -- -D warnings && cargo test   # Rust checks (CI runs these)
pytest -m "not gpu and not model"              # CPU suite, what CI runs
pytest tests/test_llama.py -k qwen2            # one file / one case
cargo test -p omni-core sched::                # Rust tests in one module
OMNI_REFERENCE_KERNELS=1 pytest ...            # force torch reference kernels: splits a wrong answer into "kernel" or "model"
modal run scripts/modal_gpu.py                 # GPU tests (-m gpu) on Modal; see the script's docstring for --gen/--speech/--voices/--trace etc.
```

Test markers: `gpu` needs CUDA, `model` downloads weights. There is no GPU locally; GPU work goes through `scripts/modal_*.py` or the `scripts/pod_*.sh` scripts on a rented box.

CLI (`omni.cli`): `omni serve <model> --pipeline {llm,orpheus,dit,qwen-omni,qwen3-omni} --device cuda:0,cuda:1 --memory 0.9,0.6`, `omni generate`, `omni explain <pipeline>` (prints a plan), `omni convert-dit`.

Benchmarks: `bench/pipelines.py` (first words / first audio / RTF against a running server), `bench/load.py` (TTFT/TPOT for any OpenAI-compatible server), `scripts/modal_omni_compare.py` (omni vs vLLM-Omni). Results live in `bench/results/`; numbers are single runs, differences under ~10% are noise.

## Architecture

The real world is streams with clocks. Four data structures follow from that sentence, nothing else (`core/src/lib.rs`); every name is something done to a stream (open, append, close, truncate, read) or a quantity of a clock (time, rate, lead, deadline). `docs/NAMING.md` has the vocabulary; a concept that cannot be said in it should be deleted, not renamed.

- **Stream** (`core/src/stream.rs`): positions in order, written by one node (called `node.output`, e.g. `thinker.text`) or given by the client, read by any. The window is the only flow control; a stream closes when nothing more comes; truncation rolls its writer and everything downstream back (barge-in). A clock (`start`, `rate`, `lead`) says position p is due at `start + p / rate`; the deadline is that time less the lead, inherited upstream through each reader's period.
- **Stepper** (`python/omni/stepper.py`): every network is a stepper with `manifest` (what it needs and how it advances), `bind` (take pages once), `step(rows)` (advance a batch). A manifest advances exactly one way: `autoregressive`, a window (`stride`, `lookback`, `first`) or `steps` of denoising (core: `Advance` in `sched.rs`). It also carries the reservation (`period`, `budget`), `emit` (page bytes for a second output), `decode_steps` and `apart` (a lane of its own). Prefill is just a step over n tokens; chunking is the scheduler's choice. A stepper never chooses rows and never allocates device memory itself.
- **Page** (`core/src/page.rs`, `python/omni/arena.py`): one arena per device, one allocator over all of them. Weights, KV, latents, recurrent state and inter-model hidden states are pages (refcounted, content-indexed for prefix caching, LRU-evicted). Preemption = free the pages, recompute later.
- **Plan** (`core/src/plan.rs`, `python/omni/plan.py`): nodes and streams, as plain data. A node names its stepper (how it advances is read from the stepper's manifest at submit, never repeated in the plan), reads at most one stream and writes named ones: `p.add("thinker", outputs=("text", "hidden"))` returns `thinker.text, thinker.hidden`. A stream no node writes is one the client gives (`p.input("media")`). A request says what it means by name: prompts, sampling and conds by node; clocks and inputs by stream. Builders (`plan.llm`, `plan.orpheus`, `plan.qwen_omni`, `plan.qwen3_omni`, `plan.diffusion`) live in `plan.py`; `omni explain` prints one.

Scheduling (`core/src/sched.rs`, the bulk of the Rust): per stepper per tick, order runnable nodes earliest-deadline-first and pack rows under token/time/deadline budgets; memory is taken as rows are packed (admission), and a running request that cannot grow preempts the most recently admitted one. Cost is additive per row and fit online by RLS (`cost.rs`). The scheduler names no model: it sees streams, pages and nodes waiting for positions. `core/src/py.rs` is the pyo3 boundary.

Execution (`python/omni/engine.py`): one process, one scheduler. Each device has a `Lane` (a thread with `cuda_streams` on every device); a lane that finishes a step ticks the scheduler itself. Prompts may stream in through `Engine.append` / `Engine.close`; `Engine.truncate(rid, "thinker.text", at=pos)` rolls back by stream name. Python runs the math only; what runs next is decided in Rust. `graph.py` captures decode (and prompt) launches as CUDA graphs per batch-size bucket. `batch.py` builds the row batches handed to steppers. `server.py` is the OpenAI-compatible API (Starlette), including streamed audio.

Models (`python/omni/models/`): `DECODERS` in `models/__init__.py` maps HF `model_type` to a stepper class; one file per architecture family (`llama.py` covers Llama/Mistral/Qwen2/Qwen3/Qwen3-MoE; `qwen35.py` hybrid linear attention; `qwen_omni.py` / `qwen3_omni.py` thinker + talker + vocoder; `snac.py`, `dit.py`, `vae.py`).

Kernels (`python/omni/kernels/`): a registry keyed by op name, implementations registered in preference order (Triton in `paged.py`/`moe.py` first, torch references in `reference.py`/`gdn.py` last). Models call `kernels.select(op, device)` at bind time.

## Rules (from CONTRIBUTING.md)

- The scheduler has no model-specific code. If a model needs something it cannot express, change the data structures, don't add a branch.
- Steppers take all device memory (weights, per-request state) from the arena at bind time.
- Every fast kernel has a torch reference and a test comparing them.
- Model correctness is token-exact against transformers (or diffusers) on tiny random models built in the test (see `tests/test_llama.py`). Add a case there before changing a model file.
- Each layer has its own oracle (kernels vs references, models vs transformers, scheduler unit tests); check a change in its own layer.
- Commits are small and build on their own. Subject is `subsystem: what changed` in lowercase prose (e.g. `kernels: ...`, `qwen3_omni: ...`, `bench: ...`); body says why.

## Git

- Nothing in a commit, tag, branch name, PR or comment says who or what wrote it: no co-author trailers, no "generated with", no mention of AI, agents or assistants. The author is the repository's configured git user.
- A message says only what changed and why, in the style of the history around it.
- Changes reach `main` through a pull request merged with a merge commit, never squashed: a series is one commit per change and stays that way.
- A release is an annotated tag `vX.Y.Z` on `main`. Its subject is the release's title and its body the notes, taken from that version's section of CHANGELOG.md; `.github/workflows/release.yml` publishes it.
