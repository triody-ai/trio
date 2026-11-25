# Contributing

## Layout

- `core/` — Rust: arena, streams, pipelines, cost model, scheduler. No device code.
- `python/cesium/` — Python: engine loop, steppers, kernels, server.
- `tests/` — pytest, a directory a layer (below). `-m gpu` needs CUDA; `-m model` downloads weights.
- `scripts/` — Modal scripts for GPU runs and benchmarks.

## Rules

- A stepper never allocates device memory for weights or per-session
  state; it takes pages from the arena at bind time.
- The scheduler contains no model-specific code. If a model needs
  something the scheduler cannot express, change the data structures, do
  not add a branch.
- Every fast kernel has a torch reference and a test comparing the two.
- Correctness tests compare against transformers on tiny random models.
  Add a case there before changing anything in a model file.
- Commits are small and build on their own. The subject line names the
  subsystem; the body says why.

## Setting up

```bash
scripts/dev_setup.sh                 # once: the dev extra, and what the CPU suite needs beside it
pre-commit install                   # the hooks, on every commit from then on
```

The Rust is the one `rust-toolchain.toml` names; rustup fetches it the first
time cargo is asked. `maturin develop --release` builds the core again
after a change in `core/`.

## Style

Nobody argues about a line: `pre-commit run --all-files` is what a commit
is held to here and what CI's `lint` runs, and it is the whole of it.
ruff formats and checks the Python (120 columns; the rules are in
pyproject.toml, each there because it finds a defect or ends an argument),
`cargo fmt` the Rust, and clippy runs with `-D warnings` and the lints
`core/Cargo.toml` names. A rule that is only taste is not enforced, and is
not asked for in review either.

## Checks

```bash
pre-commit run --all-files
cargo clippy --all-targets --all-features --locked -- -D warnings && cargo test --locked
maturin develop --release && pytest -m "not gpu and not model"
```

That is everything a machine without a GPU can say, and everything is for
once, before a pull request. While working, run the tests of what you
touched; they are a few seconds where the whole is minutes:

| Touched | Run |
|---|---|
| `core/` | `cargo test`, then `pytest tests/core tests/engine` |
| a model (`python/cesium/models/x.py`, or `x/`) | its file, or files: `pytest tests/models/test_x.py`, `pytest tests/models -k x` |
| a kernel | the model tests that select it, with and without `CESIUM_REFERENCE_KERNELS=1`; on a GPU, `pytest tests/kernels` |
| the engine, a worker, `graph.py` | `pytest tests/engine` |
| `server.py`, `api.py`, `calls.py`, `front.py`, `videos.py` | `pytest tests/serving` |
| `bench/` | `pytest tests/bench` |
| the playground, the LiveKit plugin | `pytest tests/programs` |
| cesium-magic (`magic/`) | `npm test` in `magic/kernel`, `swift test` in `magic/shell`; `pytest tests/programs/test_magic.py` |
| `docs/`, `README.md`, `catalog.py` | `mkdocs build --strict`, `pytest tests/serving/test_catalog.py` |
| `.github/scripts/` | `pytest tests/ci` |
| what only a GPU can say: a kernel's speed, a captured graph, what a caller hears and when | `scripts/pod_setup.sh` on a CUDA box; `scripts/accept.py` against a server |

## What CI runs, and when

A pull request does not run everything. What is cheap runs for every one;
what costs something waits for a maintainer to say the change needs it,
with a label.

| | Runs | When |
|---|---|---|
| `lint` | `pre-commit run --all-files` | every pull request |
| `rust` | clippy, `cargo test`, the docs | every change to the core |
| `docs` | `mkdocs build --strict` | every change to the docs |
| `package` | the wheels, the sdist, the image | a change to how they are made |
| `ci` | the unit tests: `pytest -m "not gpu and not model"` | a label |
| `gpu-ci` | `pytest -m gpu`, on a card rented for the run | a label |
| `nightly` | the unit tests on Python 3.10 and 3.12, and `package` | every night, on main |

The labels, which a maintainer adds:

- `run-lint-only`: the change needs nothing more than lint (the docs, a
  comment, a typo).
- `run-unit-test-ci-only`: the unit tests.
- `run-gpu-ci`: the unit tests, then the GPU suite. For a change to a
  kernel, a captured graph, the arena, or a model's path on CUDA.
  `run-on-h100` beside it rents an H100 instead of the cheapest card with
  FP8: for a change to what only Hopper runs (FlashAttention-3, TMA).

Until a pull request has one of the first three, its `ci` check is red:
somebody has to have looked and decided. `lint` passes before anything
labelled starts, a draft runs none of it, a push runs again whatever the
labels select, and taking a label off stops what it started. The rules
are one file, `.github/scripts/resolve_ci_labels.py`.

What no card CI rents can run (the kernels of data-center Blackwell, a
test that needs two GPUs) and every number in `bench/results/` are run by
hand, before a release, on the machine they are about.

If main is red in the morning, that is fixed, or the change that did it
is reverted, before anything else merges.

## What a test is for

- A test is there for the change that would turn it red. If the only
  such change is an edit to the test, it is not a test: delete it.
- Each layer has its oracle, and its directory of `tests/`. A thing is
  tested once, in its own layer, on the smallest model that shows it.

  | `tests/` | What is tested | Against |
  |---|---|---|
  | (`cargo test`) | the scheduler, the arena, streams, pipelines | their unit tests in `core/src/` |
  | `core/` | the binding | that a call crosses pyo3 and comes back right: not the scheduler again |
  | `kernels/` | a fast kernel | its torch reference |
  | `models/` | a stepper | transformers, diffusers or the vendor's loop, on tiny random models built in the test |
  | `engine/` | the engine, its workers, a captured graph | steppers whose outputs are known; the same computation run eagerly |
  | `serving/` | a server | what the engine gives for the same request, and the contract of its API: not transformers again |
  | `bench/` | the benchmark | its own definitions, on journals written by hand |
  | `programs/` | the playground, the LiveKit plugin, cesium-magic's kernel | a server's API |
  | `ci/` | what CI and a release are decided by | their rules |

- No test waits a while and looks. Not to catch a race, and not to say
  something is fast: on a busy machine both fail for no fault of the
  code, and then nobody believes a red run. A bound the code keeps
  whatever the machine does ("not before its timeout") is a test; "within
  two seconds" is a benchmark, and benchmarks are `cesium bench`'s. An
  order of events is forced with an event, not hoped for with a sleep.
- A test goes through the interface of what it tests. One that reads a
  private field, or stands a `SimpleNamespace` in for a class, turns red
  for a change that broke nothing.
- A test file never imports another test file: it would take that file's
  oracle, and its skips, with it. What tests share (the builders of tiny
  checkpoints, the oracles, a tiny server) is `tests/support/`.

`pre-commit` holds the last and the directories
(`.github/scripts/check_tests.py`); the rest is held in review.

## Pull requests

- A series is one commit per change, each building and passing on its
  own; the subject is `subsystem: what changed`, the body says why. It is
  merged with a merge commit and is not squashed: the series is the
  history.
- Nothing in a commit, a branch or a pull request says who or what wrote
  it: no co-author trailers, no "generated with".
- A change the outside can notice says so in CHANGELOG.md's `Unreleased`.

## What the outside holds a server by

Four things, and a change to any of them is a change to someone's
deployment: the HTTP API, the flags of `cesium serve`, the names of the
metrics (`/metrics`), and the events of a call (`/v1/realtime`). Change
one, and the old stays for a minor release, says so when it is used, and
the change is in CHANGELOG.md. `python/cesium/front.py` is what every
server has whatever it serves; a thing every server should do goes there,
once.

Nothing that serves adds work to the engine's thread, or a Python object
per token to the interpreter it shares with the server: what is counted
is counted in the scheduler (`core/src/count.rs`) and read in one call.

## A release

A release is the commit `release: version X.Y.Z` on main, tagged by a
workflow and by nothing else.

1. The numbers in README.md are true of the release, or they are
   changed. On the machine they were measured on:

   ```bash
   cesium bench personaplex                                       # the calls a machine keeps on time: not 10% under the last release's
   cesium bench personaplex --workload call-hour --levels 64      # an hour of calls: none late, and the arena flat (cesium:arena_used_bytes)
   ```

   and on the hardware CI does not rent, `pytest -m gpu` (two GPUs, and
   Blackwell if a kernel of its changed).
2. The release commit: the version in `core/Cargo.toml` (the one place it
   is written; `Cargo.lock` follows), `## Unreleased` in CHANGELOG.md
   turned into `## X.Y.Z: title` with a new empty `## Unreleased` above
   it, and the pages that show what a server prints. `python
   .github/scripts/release.py check` says what is still wrong.
3. Once it is on main: Actions → release → Run workflow. It tags the
   commit `vX.Y.Z` with the section's title and text, builds the wheels
   from it and publishes them. A tag is never moved and never made by
   hand.

A version's first number is 0 until the API in "What the outside holds a
server by" is promised for good. Until then the second moves for
anything the outside can notice or newly do, and the third for fixes
alone.
