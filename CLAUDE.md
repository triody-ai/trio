# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

cesium is a real-time inference engine for live intelligence: LLMs, omni models, TTS, diffusion and full-duplex speech, with one scheduler for the whole model graph. The scheduler and data structures are Rust (`core/`, exposed to Python as `cesium._core` via pyo3/maturin). Model code, kernels, the engine loop and the servers are Python (`python/cesium/`).

The code is the source of truth. Three documents cover what the code cannot say: `docs/DESIGN.md` (the principles, the reasons for them, and how each is enforced), `docs/NAMING.md` (the vocabulary) and `CONTRIBUTING.md` (the components, the checks, what CI runs). Read DESIGN.md before changing the scheduler, the arena or the pipeline format.

## Commands

```bash
scripts/dev_setup.sh && pre-commit install     # once: what the CPU suite needs, and the hooks
scripts/check                                  # what the working tree's change has to pass, and no more
scripts/check --all                            # everything that runs without a GPU
maturin develop --release                      # build the Rust core into the venv (.venv); rerun after any change in core/
cargo test -p cesium-core sched::              # Rust tests in one module
pytest tests/models/test_llama.py -k qwen2     # one file / one case
CESIUM_REFERENCE_KERNELS=1 pytest ...          # force torch reference kernels: tells a kernel bug from a model bug
modal run scripts/modal_gpu.py                 # GPU tests (-m gpu) on Modal; see the script's docstring for --gen/--speech/--voices/--trace etc.
cesium bench <pipeline>                        # how many sessions a machine keeps on time, and what a batch of each stepper costs
```

`scripts/check` compares the working tree with main, looks up in the components table which components the change touches and which import them, and runs lint plus those components' commands and tests. Use it instead of picking tests by hand. CI runs the same selection on every pull request, and the full suite runs every night.

Test markers: `gpu` needs CUDA (skipped where there is none); `model` downloads weights. There is no GPU locally. GPU work goes through `scripts/modal_*.py` or the `scripts/pod_*.sh` scripts on a rented machine, and CI rents a GPU when a pull request has the `run-gpu-ci` label.

## Where things are

The map is one table, `.github/scripts/components.py`: each component, where it lives, what it may import and which tests cover it. `python .github/scripts/components.py table` prints it, and CONTRIBUTING.md has a copy. A component may import only components above it, and a check rejects anything else, so look at the table before adding an import across components.

- **The four data structures.** Stream (`core/src/stream.rs`), Stepper (`python/cesium/stepper.py`: `manifest`, `bind`, `step`), Page (`core/src/page.rs`, `python/cesium/arena.py`), Pipeline (`core/src/pipeline.rs`, `python/cesium/pipeline.py`). The manifest's fields are defined and documented in `stepper.py`. The binding reads each field by name (`register` in `core/src/py.rs`), so a new field must be added to each `Manifest` and to that list of names.
- **The scheduler** (`core/src/sched/`). One file per part (`door.rs`, `deadline.rs`, `tick.rs`, `complete.rs`, `rewind.rs`) and one file per way to advance (`autoregressive.rs`, `window.rs`, `denoise.rs`). `node.rs` is the only place that distinguishes the ways to advance; the other parts hold a node and call its methods. `cost.rs` fits the cost of a step; `count.rs` counts what was handed over and what was late.
- **The engine** (`engine.py`, `worker.py`). One scheduler, one worker per device. Python runs the math; Rust decides what runs next. Everything the engine reports about a session is an event from `events.py`.
- **What is served** is one table, `catalog.py`, with one row per pipeline. `assembly.py` builds what each row serves from a checkpoint (a `Served`). A new pipeline is a new row, the function the row names, and a page `docs/cookbook/<pipeline>.md`.
- **The servers.** `front.py` is what every server has. `server.py`, `api.py` (the OpenAI-compatible API), `calls.py` (full-duplex calls) and `rtc.py` (WebRTC) serve what the catalog built and import no model. `videos.py` is the MiniMax-H3 server.
- **Models** (`models/`): one file or directory per model, looked up through `DECODERS` in `models/__init__.py`. A model's tests are named after it (`tests/models/test_<model>*.py`).
- **Kernels** (`kernels/`): a registry keyed by op name. The fast implementation is registered first and its torch reference last.
- **Benchmarks**: `cesium bench` (`bench/`). Results are in `bench/results/` (single runs; differences under ~10% are noise). The runs the scheduler is tested against are in `bench/journals/`.
- `playground/` and `integrations/livekit/` are standalone programs: they import nothing from cesium and reach a server only through its API.
- `docs/` is what users read, and all of it is published as the site (`mkdocs build --strict`). `plan/` is working notes and is not published. When a note becomes true of the product, rewrite it into `docs/`; do not link to it.

## Rules

Anything a check can enforce is enforced by a check, and the check says how to fix a failure. These rules need judgment (CONTRIBUTING.md, "What review checks" and "What a test is for"):

- The scheduler has no model-specific code. If a model needs something the scheduler cannot express, change the data structures; don't add a branch.
- Steppers take device memory (weights, per-session state) from the arena at bind time. A stepper that keeps state in slots of its own declares how many (`Manifest.slots`).
- Every fast kernel has a torch reference and a test comparing them.
- Model correctness is token-exact against transformers (or diffusers, or the vendor's loop) on tiny random models built in the test. Add a case there before changing a model file.
- Each layer has its own oracle; test a change in its own layer. A test goes through the interface of what it tests, and never sleeps and then checks.
- Every name is something done to a stream or a quantity of a clock. A concept that cannot be described that way should be deleted, not renamed.
- A comment says why, never what the code does; if the code can say it, write no comment. When a change makes a sentence in the docs false, fix the sentence in the same commit.
- Commits are small and build on their own. The subject is `subsystem: what changed` in lowercase prose (e.g. `kernels: ...`, `qwen3_omni: ...`, `bench: ...`); the body says why. A change users can notice is described in CHANGELOG.md's `## Unreleased`.

## Git

- Nothing in a commit, tag, branch name, PR or comment says who or what wrote it: no co-author trailers, no "generated with", no mention of AI, agents or assistants. The author is the repository's configured git user.
- A message says only what changed and why, in the style of the surrounding history.
- Changes reach `main` through a pull request merged with a merge commit, never squashed: a series is one commit per change and stays that way.
- A release is an annotated tag `vX.Y.Z` on `main`, made only by `.github/workflows/release.yml` (run by hand on the commit `release: version X.Y.Z`). The tag's subject is the release title and its body the notes, both read from that version's section of CHANGELOG.md (`## X.Y.Z: title`). The version is written only in `core/Cargo.toml`.
