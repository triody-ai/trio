# Contributing

This page explains how to set up a checkout, how to test a change, and
what a pull request has to pass. [docs/DESIGN.md](docs/DESIGN.md) explains
the principles behind the code and why it is built this way.

## Setting up

```bash
scripts/dev_setup.sh                 # once: everything the CPU suite needs, at the versions it last passed on
pre-commit install                   # the hooks for each commit and its message
```

| Command | What it does |
|---|---|
| `scripts/dev_setup.sh` | Installs torch as pip finds it, and everything else at the versions in `scripts/constraints.txt`. |
| `scripts/dev_setup.sh --cpu` | Installs torch's CPU wheels instead (about a tenth of the download). CI uses this. |
| `scripts/dev_setup.sh --latest` | Installs the latest version of everything, unpinned. The nightly uses this. |
| `scripts/dev_setup.sh --pin` | Writes the installed versions to `scripts/constraints.txt`. |
| `maturin develop --release` | Rebuilds the Rust core into the venv. Run it after any change in `core/`. |

The Rust toolchain is the one `rust-toolchain.toml` names; rustup fetches
it the first time cargo runs.

## Testing a change

```bash
scripts/check
```

`scripts/check` compares the working tree with main and runs only what the
change has to pass: lint, then the commands and tests of the components
the change touches and of the components that import them. It first
prints how many components the change touches. For example, a change to
one model runs that model's tests; a change to the scheduler runs cargo,
the binding tests and the engine tests.

| Command | What it runs |
|---|---|
| `scripts/check` | The change against main. |
| `scripts/check --base REF` | The change against another branch. |
| `scripts/check --only` | Only the touched components, not the ones that import them. |
| `scripts/check --all` | Everything that runs without a GPU (a few minutes). |
| `scripts/check --gpu` | Prints the change's tests that need a GPU, to run on a machine that has one. |

## The components

cesium is divided into the components below, listed in dependency order.
A component may import only components above it, and only the ones its
row lists, so a change can affect only the rows below it.

| Component | What it is | Where | Imports | Tested by |
|---|---|---|---|---|
| `core` | the scheduler, streams, pages and pipelines, in Rust, and their binding | `core/`, `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml` | nothing | `cargo test`, `tests/core/`, `tests/engine/` |
| `structures` | what a stepper is written against: pipeline, stepper, arena, batch, events | `__init__.py`, `pipeline.py`, `events.py`, `stepper.py`, `group.py`, `arena.py`, `batch.py`, `journal.py`, `tokenizer.py`, `audio.py`, `png.py`, `video.py` | nothing | `tests/core/`, `tests/engine/` |
| `kernels` | the kernels and their torch references, and captured graphs | `kernels/`, `graph.py` | structures | `tests/models/test_llama.py`, `tests/kernels/` |
| `models` | every model, a file or a directory each, and what they share.  A model is not a row: its tests are found by its name | `models/` | structures, kernels | `tests/models/test_llama.py`, `tests/models/test_snac.py`, `tests/models/test_dit.py` |
| `engine` | the loop and its workers | `engine.py`, `worker.py` | core, structures | `tests/engine/` |
| `catalog` | what is served: a row a pipeline, and what each row makes of a checkpoint | `catalog.py`, `assembly.py` | structures, models, engine | `tests/serving/test_catalog.py` |
| `readings` | what a benchmark reads of a run: the ruler, attribution, replay, the workloads, and the runs kept | `bench/`, `bench/journals/` | core, structures | `tests/bench/` |
| `serving` | the servers: the front every one has, the API, calls and their wires.  It needs no model | `front.py`, `server.py`, `api.py`, `calls.py`, `rtc.py` | structures, engine, catalog, readings | `tests/serving/` |
| `videos` | the MiniMax-H3 server, on the same front | `videos.py` | structures, models, engine, catalog, serving | `tests/serving/test_videos.py` |
| `bench` | `cesium bench`: a server started and measured from outside | `bench/local.py` | catalog, readings, serving | `tests/bench/` |
| `cli` | the command line | `cli.py` | structures, models, engine, catalog, serving, bench | `tests/serving/test_catalog.py` |
| `playground` | the pages for a browser, a program of its own | `playground/` | serving | `tests/programs/test_playground.py` |
| `livekit` | the LiveKit realtime model, a program of its own | `integrations/livekit/` | serving | `tests/programs/test_livekit.py` |
| `docs` | what the outside reads | `docs/`, `README.md`, `mkdocs.yml` | catalog | `mkdocs build --strict`, `tests/serving/test_catalog.py` |
| `ci` | what CI and a release are decided by | `.github/scripts/`, `scripts/check`, `CONTRIBUTING.md` | nothing | `tests/ci/` |

This table is generated from `.github/scripts/components.py`, and the code
is checked against it. The check reads every import in the package
(including imports inside functions) and rejects:

- an import of a component the importing row does not list;
- an import cycle between modules;
- a standalone program (`playground`, `livekit`) that imports cesium.

Each error says how to fix it. Adding a dependency between two components
means adding it to the table in the same pull request, where reviewers can
see it.

Models do not have their own rows, and adding a model does not change the
table. A model's tests are found by its name: `models/moshi.py` and
`models/h3/` are tested by `tests/models/test_moshi*.py` and
`tests/models/test_h3*.py`, and a change to one model runs those. A change
that affects all models (a kernel, the stepper contract) runs one model
for each way of advancing: three test files, however many models there
are. Every model's tests run in the nightly build.

### Performance work

Optimize one component at a time. `cesium bench <pipeline>` reports what a
batch of each stepper costs (per batch, per row and per token); run it
before and after the change. A change to how the scheduler packs or dates
steps is tested against the runs kept in `bench/journals/`, which
`tests/bench` replays on a CPU. To keep a run of your own from a GPU, use
`cesium bench ... --keep`.

## Commit checks

`pre-commit` runs these checks on every commit, and CI's `lint` job runs
the same ones (`pre-commit run --all-files`):

| Check | What it enforces |
|---|---|
| ruff | Python formatting and lint, 120 columns. The rules are in `pyproject.toml`; each is there because it finds a defect or ends an argument. |
| `cargo fmt` | Rust formatting. |
| `.github/scripts/check_tests.py` | Where each test lives and what it imports. |
| `.github/scripts/components.py` | The import rules of the components table. |
| `.github/scripts/check_commit.py` | The commit message: a subject of the form `subsystem: what changed` in lowercase prose, and nothing that says who or what wrote it. |

Clippy runs with `-D warnings` and the lints listed in `core/Cargo.toml`,
both in `scripts/check` and in CI's `rust` job. Rules that are only a
matter of taste are not enforced, and reviewers do not ask for them
either.

## What CI runs

| Job | Runs | When |
|---|---|---|
| `lint` | `pre-commit run --all-files`, and checks the messages and authors of the pull request's commits | every pull request |
| `rust` | clippy, `cargo test`, `cargo doc` | every change to the core |
| `docs` | `mkdocs build --strict` | every change to the docs |
| `package` | the wheels, the sdist and the Docker image | a change to how they are built |
| `ci` | the unit tests the change selects, in parallel: the same selection as `scripts/check` | every pull request |
| `gpu-ci` | `pytest -m gpu`, on a GPU rented for the run | a label |
| `nightly` | every unit test on Python 3.10 and 3.12 with the latest version of every dependency, and `package` | every night, on main |

A maintainer can add these labels to a pull request:

| Label | Effect |
|---|---|
| `run-lint-only` | Only lint runs; no tests. For a change that needs nothing more, such as a comment or a typo. |
| `run-unit-test-ci-only` | The whole CPU suite instead of the selection. |
| `run-gpu-ci` | The whole CPU suite, then the GPU suite. For a change to a kernel, a captured graph, the arena, or a model's CUDA path. |
| `run-on-h100` | With `run-gpu-ci`: runs on an H100 instead of the cheapest available GPU with FP8. For a change to code only Hopper runs (FlashAttention-3, TMA). |

Tests start only after `lint` passes. A draft pull request runs no tests.
A new push runs CI again, and removing a label stops what it started. The
rules are in two files: `.github/scripts/resolve_ci_labels.py` (the
labels) and `.github/scripts/components.py` (what a change selects).

Pull requests are tested with the versions pinned in
`scripts/constraints.txt`. The nightly uses the latest versions, so it is
where an upstream change shows up first. When the suite passes on the
latest versions, `scripts/dev_setup.sh --pin` records them.

Some things are run by hand before a release, on the machine they are
about: tests that no GPU CI rents can run (kernels for data-center
Blackwell, tests that need two GPUs), and every number in
`bench/results/`.

If main is failing in the morning, it is fixed, or the change that broke
it is reverted, before anything else is merged.

## What a test is for

- A test exists to catch a specific wrong change. If the only change that
  would make it fail is an edit to the test itself, it is not a test:
  delete it.
- Each layer has its own oracle and its own directory in `tests/`. Each
  thing is tested once, in its own layer, on the smallest model that shows
  the behaviour.

  | `tests/` | What is tested | Against |
  |---|---|---|
  | (`cargo test`) | the scheduler, the arena, streams, pipelines | their unit tests in `core/src/` |
  | `core/` | the binding | that a call crosses pyo3 and comes back correct; not the scheduler again |
  | `kernels/` | a fast kernel | its torch reference |
  | `models/` | a stepper | transformers, diffusers or the vendor's loop, on tiny random models built in the test |
  | `engine/` | the engine, its workers, a captured graph | steppers whose outputs are known; the same computation run eagerly |
  | `serving/` | a server | what the engine returns for the same request, and the API contract; not transformers again |
  | `bench/` | the benchmark | its own definitions, on journals written by hand |
  | `programs/` | the playground, the LiveKit plugin | a server's API |
  | `ci/` | what CI and a release are decided by | their rules |

- No test sleeps and then checks. Neither to catch a race nor to show that
  something is fast: on a busy machine both fail through no fault of the
  code, and then nobody trusts a failing run. A bound the code keeps on
  any machine ("not before its timeout") is a test; "within two seconds"
  is a benchmark, and belongs in `cesium bench`. To force an order of
  events, use an event, not a sleep.
- A test goes through the interface of what it tests. A test that reads a
  private field, or substitutes a `SimpleNamespace` for a class, fails on
  changes that broke nothing.
- A test file never imports another test file, because it would inherit
  that file's oracle and its skips. Shared test code (builders of tiny
  checkpoints, oracles, a tiny server) lives in `tests/support/`.

`pre-commit` enforces the last rule and the directory layout
(`.github/scripts/check_tests.py`). Review enforces the rest.

## What review checks

Anything a check can enforce is enforced by a check. Review covers the
rules a check cannot enforce:

- The scheduler has no model-specific code. If a model needs something
  the scheduler cannot express, change the data structures; do not add a
  branch. A new manifest field must be a capability any stepper could
  declare, or it does not go in.
- A stepper takes its weights and per-session state from the arena at
  bind time. A stepper that keeps a session's state in slots of its own
  declares how many it has (`Manifest.slots`).
- Every fast kernel has a torch reference, registered after it, and a
  test comparing the two.
- Correctness tests compare against transformers (or diffusers, or the
  vendor's loop) on tiny random models. Add a case there before changing
  anything in a model file.
- Every name is something done to a stream or a quantity of a clock
  ([docs/NAMING.md](docs/NAMING.md)).

## Pull requests

- A pull request is a series of commits, one per change, each of which
  builds and passes on its own. Each commit's body says why. The series is
  merged with a merge commit and never squashed, so the history keeps
  each change.
- A change that users can notice is described in the `## Unreleased`
  section of CHANGELOG.md.

## The public interface

Users depend on four things, and changing any of them breaks someone's
deployment:

- the HTTP API;
- the flags of `cesium serve`;
- the names of the metrics (`/metrics`);
- the events of a call (`/v1/realtime`).

To change one, keep the old form working for one minor release and make
it warn when it is used, and describe the change in CHANGELOG.md.

`python/cesium/front.py` holds what every server has, whatever it serves.
Something every server should do is added there, once.

Serving code adds no work to the engine's thread, and no Python object per
token to the interpreter the engine shares with the server. Whatever is
counted is counted in the scheduler (`core/src/count.rs`) and read in one
call (`Engine.counts`).

## Releases

A release is the commit `release: version X.Y.Z` on main, tagged by a
workflow and by nothing else.

1. Make sure the numbers in README.md are true of the release, or update
   them. On the machine they were measured on, run:

   ```bash
   cesium bench personaplex                                       # calls kept on time: no more than 10% below the last release
   cesium bench personaplex --workload call-hour --levels 64      # an hour of calls: none late, and arena use flat (cesium:arena_used_bytes)
   ```

   On hardware CI does not rent, run `pytest -m gpu` (two GPUs, and
   Blackwell if a Blackwell kernel changed).
2. Make the release commit. It contains:
   - the version in `core/Cargo.toml`, the only place it is written
     (`Cargo.lock` follows it);
   - CHANGELOG.md's `## Unreleased` renamed to `## X.Y.Z: title`, with a
     new empty `## Unreleased` above it;
   - the doc pages that show what a server prints.

   `python .github/scripts/release.py check` reports anything still
   missing.
3. Once the commit is on main, run Actions → release → Run workflow. It
   tags the commit `vX.Y.Z` with the section's title and text, builds the
   wheels from it and publishes them. A tag is never moved and never made
   by hand.

The major version stays 0 until the interfaces in
[The public interface](#the-public-interface) are promised to be stable.
Until then, the minor version changes for anything users can notice or
newly do, and the patch version for fixes only.
