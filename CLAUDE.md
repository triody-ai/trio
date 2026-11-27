# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

cesium is the real-time inference engine for live intelligence: LLMs, omni models, TTS, diffusion and full-duplex speech, with one scheduler for the whole model graph. The scheduler and data structures are Rust (`core/`, exposed to Python as `cesium._core` via pyo3/maturin); model code, kernels, the engine loop and the servers are Python (`python/cesium/`).

The code is the source of truth. Three pages say what it cannot: `docs/DESIGN.md` (what cesium holds to, why, and what holds the code to each), `docs/NAMING.md` (the vocabulary), `CONTRIBUTING.md` (the components, the checks, what CI runs). Read DESIGN.md before changing the scheduler, the arena or the pipeline format.

## Commands

```bash
scripts/dev_setup.sh && pre-commit install     # once: what the CPU suite needs, and the hooks
scripts/check                                  # what the working tree's change has to pass, and no more
scripts/check --all                            # everything a machine without a GPU can say
maturin develop --release                      # build the Rust core into the venv (.venv); rerun after any change in core/
cargo test -p cesium-core sched::                # Rust tests in one module
pytest tests/models/test_llama.py -k qwen2            # one file / one case
CESIUM_REFERENCE_KERNELS=1 pytest ...            # force torch reference kernels: splits a wrong answer into "kernel" or "model"
modal run scripts/modal_gpu.py                 # GPU tests (-m gpu) on Modal; see the script's docstring for --gen/--speech/--voices/--trace etc.
cesium bench <pipeline>                        # the sessions a machine keeps on time, and what a batch of each stepper costs
```

`scripts/check` reads what differs from main, asks the table of components which of them the change is in and which import those, and runs lint, their commands and their tests. Run it instead of choosing tests by hand. CI runs the same selection on every pull request; everything runs at night. Test markers: `gpu` needs CUDA (skipped where there is none), `model` downloads weights. There is no GPU locally; GPU work goes through `scripts/modal_*.py` or the `scripts/pod_*.sh` scripts on a rented box, and CI rents a card when a pull request is labelled `run-gpu-ci`.

## Where things are

The map is one table, `.github/scripts/components.py`: each component, where it lives, what it may import and what tests it. `python .github/scripts/components.py table` prints it; CONTRIBUTING.md has a copy. A component imports only rows above it, and a check refuses anything else, so before adding an import across components, look at the table.

- **The four data structures.** Stream (`core/src/stream.rs`), Stepper (`python/cesium/stepper.py`: `manifest`, `bind`, `step`), Page (`core/src/page.rs`, `python/cesium/arena.py`), Pipeline (`core/src/pipeline.rs`, `python/cesium/pipeline.py`). A manifest's fields are in `stepper.py`, each with what it means; the binding reads each by name (`register` in `core/src/py.rs`), so a new field is a field of each `Manifest` and a name in that list.
- **The scheduler** (`core/src/sched/`). A file a part (`door.rs`, `deadline.rs`, `tick.rs`, `complete.rs`, `rewind.rs`) and a file a way to advance (`autoregressive.rs`, `window.rs`, `denoise.rs`). `node.rs` is the one place a way is told from another: the parts hold a node and ask it. `cost.rs` fits what a step costs; `count.rs` counts what was handed over and what was late.
- **The engine** (`engine.py`, `worker.py`). One scheduler, a worker a device; Python runs the math, and what runs next is decided in Rust. What it says of a session is an event of `events.py`.
- **What is served** is one table, `catalog.py`: a row a pipeline. `assembly.py` is what each row makes of a checkpoint (a `Served`). A new pipeline is a row, the function the row names, and a page `docs/cookbook/<pipeline>.md`.
- **The servers.** `front.py` is what every server has; `server.py`, `api.py` (OpenAI's API), `calls.py` (full-duplex calls), `rtc.py` (WebRTC) serve what the catalog made and import no model; `videos.py` is the MiniMax-H3 server.
- **Models** (`models/`): a file or a directory each, found by `DECODERS` in `models/__init__.py`. A model's tests are named for it (`tests/models/test_<model>*.py`).
- **Kernels** (`kernels/`): a registry by op name; the fast implementation is registered first and its torch reference last.
- **Measuring**: `cesium bench` (`bench/`), results in `bench/results/` (single runs; differences under ~10% are noise), runs the scheduler is held to in `bench/journals/`.
- `playground/` and `integrations/livekit/` are programs of their own: they import nothing of cesium and reach a server through its API.
- `magic/` is cesium-magic, a Mac app that calls a server, a program of its own in the same way: a native shell (`magic/shell`, Swift: the microphone, the speaker, the island) and a kernel of plugins (`magic/kernel`, TypeScript). `magic/README.md` says how it is built; its own tests are `npm test` and `swift test` there, and `tests/programs/test_magic.py` runs its kernel against a server.
- `docs/` is what the outside reads, and all of it is the site (`mkdocs build --strict`). `plan/` is working notes: nothing there is published, and a note that becomes true of the product is rewritten into `docs/`, not linked from it.

## Rules

What a check can hold, a check holds, and it says what to do when it fails. These need judgment (CONTRIBUTING.md, "What needs a reader" and "What a test is for"):

- The scheduler has no model-specific code. If a model needs something it cannot express, change the data structures, don't add a branch.
- Steppers take device memory (weights, per-session state) from the arena at bind time; one that keeps state in slots of its own says so (`Manifest.slots`).
- Every fast kernel has a torch reference and a test comparing them.
- Model correctness is token-exact against transformers (or diffusers, or the vendor's loop) on tiny random models built in the test. Add a case there before changing a model file.
- Each layer has its own oracle; check a change in its own layer. A test goes through the interface of what it tests, and never waits a while and looks.
- A name is something done to a stream or a quantity of a clock; a concept that cannot be said that way should be deleted, not renamed.
- A comment says why, never what the code does; when the code can say it, there is no comment. When a change makes a sentence of the docs false, the sentence changes in the same commit.
- Commits are small and build on their own. Subject is `subsystem: what changed` in lowercase prose (e.g. `kernels: ...`, `qwen3_omni: ...`, `bench: ...`); body says why. A change the outside can notice says so in CHANGELOG.md's `Unreleased`.

## Git

- Nothing in a commit, tag, branch name, PR or comment says who or what wrote it: no co-author trailers, no "generated with", no mention of AI, agents or assistants. The author is the repository's configured git user.
- A message says only what changed and why, in the style of the history around it.
- Changes reach `main` through a pull request merged with a merge commit, never squashed: a series is one commit per change and stays that way.
- A release is an annotated tag `vX.Y.Z` on `main`, made by `.github/workflows/release.yml` (run by hand on the commit `release: version X.Y.Z`) and by nothing else. Its subject is the release's title and its body the notes, both read from that version's section of CHANGELOG.md (`## X.Y.Z: title`); the version is written in `core/Cargo.toml` alone.
