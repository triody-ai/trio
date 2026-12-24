# Contributing

[docs/DESIGN.md](docs/DESIGN.md) says what trio holds to and why. This
page is how a change is made and what it has to pass.

## Setting up

```bash
scripts/dev_setup.sh                 # once: everything the CPU suite needs, at the versions it last passed on
pre-commit install                   # the hooks: of a commit, and of its message
```

The Rust is the one `rust-toolchain.toml` names; rustup fetches it the first
time cargo is asked. `maturin develop --release` builds the core again
after a change in `core/`. `scripts/dev_setup.sh --cpu` takes torch's CPU
wheels, which is what CI does.

## The loop

```bash
scripts/check
```

It reads what differs from main and runs what that has to pass, and no
more: lint, then the commands and the tests of the components the change
is in and of the components that import them. It says first how many
components the change is in, which is how far it reaches. A change to one
model runs that model's tests; a change to the scheduler runs cargo, the
binding and the engine.

```bash
scripts/check --only                 # the touched components alone
scripts/check --all                  # everything a machine without a GPU can say: a few minutes
scripts/check --gpu                  # prints the change's tests that need a card: run them where there is one
```

## The components

trio is these, in the order they depend on one another. A component
imports only rows above it, and only the ones its row names, so a change
reaches only the rows below it.

| Component | What it is | Where | Imports | Tested by |
|---|---|---|---|---|
| `core` | the scheduler, streams, pages and pipelines, in Rust, and their binding | `core/`, `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml` | nothing | `cargo test`, `tests/core/`, `tests/engine/` |
| `structures` | what a stepper is written against: pipeline, stepper, arena, batch, events | `__init__.py`, `pipeline.py`, `events.py`, `stepper.py`, `group.py`, `arena.py`, `batch.py`, `journal.py`, `tokenizer.py`, `audio.py`, `png.py`, `video.py` | nothing | `tests/core/`, `tests/engine/` |
| `kernels` | the kernels and their torch references, and captured graphs | `kernels/`, `graph.py` | structures | `tests/models/test_llama.py`, `tests/kernels/` |
| `models` | every model, a file or a directory each, and what they share.  A model is not a row: its tests are found by its name | `models/` | structures, kernels | `tests/models/test_llama.py`, `tests/models/test_snac.py`, `tests/models/test_dit.py` |
| `engine` | the loop and its workers, and the recipes it runs each model by | `engine.py`, `worker.py`, `recipe.py` | core, structures | `tests/engine/` |
| `catalog` | what is served: a row a pipeline, and what each row makes of a checkpoint | `catalog.py`, `assembly.py`, `moss.py` | structures, models, engine | `tests/serving/test_catalog.py` |
| `readings` | what a benchmark reads of a run: the ruler, attribution, replay, the workloads, and the runs kept | `bench/`, `bench/journals/` | core, structures, engine | `tests/bench/` |
| `serving` | the servers: the front every one has, the API, calls and their wires.  It needs no model | `front.py`, `server.py`, `api.py`, `calls.py`, `rtc.py`, `amphionlive.py`, `amphion_wire.py`, `amphion_batch.py`, `amphion_delta.py`, `amphion_dit.py`, `amphion_header.py` | structures, engine, catalog, readings | `tests/serving/` |
| `haru` | Haru-4B frame graphs and the duplex server | `haru.py`, `haru_batch.py`, `haru_cuda.py`, `haru_prefill.py` | structures, kernels, engine, serving | `tests/serving/test_haru_server.py` |
| `videos` | the video servers, MiniMax-H3's and Self-Forcing's, on the same front | `videos.py`, `live.py` | structures, models, engine, catalog, serving | `tests/serving/test_videos.py`, `tests/serving/test_live.py` |
| `bench` | `trio bench`: a server started and measured from outside | `bench/local.py` | catalog, readings, serving | `tests/bench/` |
| `cli` | the command line | `cli.py` | structures, models, engine, catalog, serving, bench | `tests/serving/test_catalog.py` |
| `playground` | the pages for a browser, a program of its own | `playground/` | serving | `tests/programs/test_playground.py` |
| `livekit` | the LiveKit realtime model, a program of its own | `integrations/livekit/` | serving | `tests/programs/test_livekit.py` |
| `docs` | what the outside reads | `docs/`, `README.md`, `mkdocs.yml` | catalog | `mkdocs build --strict`, `tests/serving/test_catalog.py` |
| `ci` | what CI and a release are decided by | `.github/scripts/`, `scripts/check`, `CONTRIBUTING.md` | nothing | `tests/ci/` |

The table is `.github/scripts/components.py`, and it is what holds: a
check reads every import of the package (the ones inside functions too)
and refuses one that goes to a row its own row does not name, a ring of
modules, and a program of its own that imports trio_engine. It says what to
do about each. A new dependency between two rows is a line in the table,
in the pull request, where it is seen.

A model is not a row, and adding one adds nothing here. Its tests are
found by its name: `models/moshi.py` and `models/h3/` are tested by
`tests/models/test_moshi*.py` and `tests/models/test_h3*.py`. A change to
one model runs those. A change under all the models (a kernel, the
stepper's contract) runs a model of each way to advance, three files
however many models there are; every model's tests run at night.

A component is optimized alone. `trio bench <pipeline>` says what a
batch of each stepper costs (a batch, a row, a token): read it before and
after. A change to how the scheduler packs or dates a step is held to the
runs kept in `bench/journals/`, replayed on a CPU by `tests/bench`; keep a
run of your own on a card with `trio bench ... --keep`.

## What a commit is held to

`pre-commit` runs these on every commit, and CI's `lint` runs the same
(`pre-commit run --all-files`):

- ruff, which formats and checks the Python (120 columns; the rules are
  in pyproject.toml, each there because it finds a defect or ends an
  argument), and `cargo fmt` for the Rust;
- where a test lives and what it imports (`.github/scripts/check_tests.py`);
- the components (`.github/scripts/components.py`);
- the message: `subsystem: what changed` in lowercase prose, and nothing
  in it that says who or what wrote it (`.github/scripts/check_commit.py`).

Clippy runs with `-D warnings` and the lints `core/Cargo.toml` names, in
`scripts/check` and in CI's `rust`. A rule that is only taste is not
enforced, and is not asked for in review either.

## What CI runs, and when

| | Runs | When |
|---|---|---|
| `lint` | `pre-commit run --all-files`, and the messages and authors of the pull request's commits | every pull request |
| `rust` | clippy, `cargo test`, the docs | every change to the core |
| `docs` | `mkdocs build --strict` | every change to the docs |
| `package` | the wheels, the sdist, the image | a change to how they are made |
| `ci` | the unit tests the change selects, side by side: what `scripts/check` runs | every pull request |
| `gpu-ci` | `pytest -m gpu`, on a card rented for the run | a label |
| `nightly` | every unit test on Python 3.10 and 3.12, with the latest of every dependency, and `package` | every night, on main |

The labels, which a maintainer adds:

- `run-lint-only`: the change needs nothing more than lint (a comment, a
  typo). No test runs.
- `run-unit-test-ci-only`: the whole CPU suite, not the selection.
- `run-gpu-ci`: the whole CPU suite, then the GPU suite. For a change to
  a kernel, a captured graph, the arena, or a model's path on CUDA.
  `run-on-h100` beside it rents an H100 instead of the cheapest card with
  FP8: for a change to what only Hopper runs (FlashAttention-3, TMA).

`lint` passes before a test starts, a draft runs none of it, a push runs
again, and taking a label off stops what it started. The rules are two
files: `.github/scripts/resolve_ci_labels.py` (the labels) and
`.github/scripts/components.py` (what a change selects).

A pull request is tested at the versions in `scripts/constraints.txt`;
the nightly takes the latest, so an upstream change is heard of there.
When the suite is green on the latest, `scripts/dev_setup.sh --pin`
writes them down.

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
  | `programs/` | the playground, the LiveKit plugin | a server's API |
  | `ci/` | what CI and a release are decided by | their rules |

- No test waits a while and looks. Not to catch a race, and not to say
  something is fast: on a busy machine both fail for no fault of the
  code, and then nobody believes a red run. A bound the code keeps
  whatever the machine does ("not before its timeout") is a test; "within
  two seconds" is a benchmark, and benchmarks are `trio bench`'s. An
  order of events is forced with an event, not hoped for with a sleep.
- A test goes through the interface of what it tests. One that reads a
  private field, or stands a `SimpleNamespace` in for a class, turns red
  for a change that broke nothing.
- A test file never imports another test file: it would take that file's
  oracle, and its skips, with it. What tests share (the builders of tiny
  checkpoints, the oracles, a tiny server) is `tests/support/`.

`pre-commit` holds the last and the directories
(`.github/scripts/check_tests.py`); the rest is held in review.


## What needs a reader

What a check can hold, a check holds. These are the ones it cannot:

- The scheduler has no model-specific code. If a model needs something
  the scheduler cannot express, change the data structures, do not add a
  branch. A new field of the manifest is a capability any stepper could
  declare, or it does not go in.
- A stepper takes its weights and per-session state from the arena at
  bind time. One that keeps a session's state in a slot of its own says
  how many it has (`Manifest.slots`).
- Every fast kernel has a torch reference, registered after it, and a
  test comparing the two.
- Correctness tests compare against transformers (or diffusers, or the
  vendor's loop) on tiny random models. Add a case there before changing
  anything in a model file.
- A name is something done to a stream or a quantity of a clock
  ([docs/NAMING.md](docs/NAMING.md)).

## Pull requests

- A series is one commit per change, each building and passing on its
  own; the body says why. It is merged with a merge commit and is not
  squashed: the series is the history.
- A change the outside can notice says so in CHANGELOG.md's `Unreleased`.

## What the outside holds a server by

Four things, and a change to any of them is a change to someone's
deployment: the HTTP API, the flags of `trio serve`, the names of the
metrics (`/metrics`), and the events of a call (`/v1/realtime`). Change
one, and the old stays for a minor release, says so when it is used, and
the change is in CHANGELOG.md. `python/trio_engine/front.py` is what every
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
   trio bench personaplex                                       # the calls a machine keeps on time: not 10% under the last release's
   trio bench personaplex --workload call-hour --levels 64      # an hour of calls: none late, and the arena flat (trio:arena_used_bytes)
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
