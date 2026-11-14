"""What of CI a pull request's labels select.

Lint, the layout of the tests, the docs and the Rust checks run for every pull request and need no label.
Everything else waits for a maintainer to say which of it a change needs, with a label:

- A stage runs only with its own stage label.  No label selects every stage.
- Any stage label also runs the unit tests (the CPU suite).
- `run-lint-only` says the change needs nothing more: the gate is satisfied and no stage runs.  It does not
  turn off a stage label that is also there.
- With none of these the gate fails: every pull request is looked at by someone who decides.
- A card label names the GPU a stage runs on, never a stage.  Without one a stage takes the first card of
  its pool that can be had.  At most one card label.

Every workflow reads the rules from here (`resolve`), and so does whoever creates the labels (`labels`).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass

RUN_LINT_ONLY = "run-lint-only"


@dataclass(frozen=True)
class Stage:
    name: str  # the output a workflow reads: run_<name>
    label: str
    says: str  # what the label is described as on GitHub


@dataclass(frozen=True)
class Card:
    label: str
    pool: tuple[str, ...]  # RunPod's names, the first that can be had
    says: str


STAGES = (
    Stage("unit_test", "run-unit-test-ci-only", "CI: the unit tests (the CPU suite) and no other stage"),
    Stage("gpu", "run-gpu-ci", "CI: the unit tests, then the GPU suite on a rented card"),
)

# What a stage runs on unless a card label says otherwise: the cheapest cards that have FP8 (Ada or later).
POOL = ("NVIDIA GeForce RTX 4090", "NVIDIA L4", "NVIDIA RTX 4000 Ada Generation")

CARDS = (
    Card("run-on-h100", ("NVIDIA H100 PCIe", "NVIDIA H100 80GB HBM3", "NVIDIA H100 NVL"),
         "CI: the GPU suite on an H100, for a change to what only Hopper runs (FlashAttention-3, TMA)"),
)  # fmt: skip

SAYS = {RUN_LINT_ONLY: "CI: this change needs lint and nothing more"}


class Refused(Exception):
    """The labels do not say what to run."""


@dataclass(frozen=True)
class Selection:
    stages: tuple[str, ...]  # the names of the stages that run, `unit_test` among them if any does
    pool: tuple[str, ...]  # the cards the GPU stage may run on, in order of preference
    warnings: tuple[str, ...]


def resolve(labels: list[str]) -> Selection:
    """The stages `labels` select; `Refused` if they select nothing and do not say so."""
    selected = [s for s in STAGES if s.label in labels]
    if not selected and RUN_LINT_ONLY not in labels:
        raise Refused(
            "No CI label found. Add " + RUN_LINT_ONLY + " or a stage label: " + ", ".join(s.label for s in STAGES)
        )
    cards = [c for c in CARDS if c.label in labels]
    if len(cards) > 1:
        raise Refused("Keep only one card label: " + ", ".join(c.label for c in cards))
    names = [s.name for s in selected]
    if names and "unit_test" not in names:
        names.insert(0, "unit_test")
    warnings = []
    if cards and "gpu" not in names:
        warnings.append(f"Ignoring {cards[0].label}: its stage label ({STAGES[1].label}) is missing.")
    return Selection(tuple(names), cards[0].pool if cards else POOL, tuple(warnings))


def outputs(selection: Selection) -> dict[str, str]:
    """`selection` as the outputs of a workflow's job."""
    out = {f"run_{s.name}": str(s.name in selection.stages).lower() for s in STAGES}
    out["gpu_pool"] = json.dumps(list(selection.pool))
    return out


def labels() -> list[dict[str, str]]:
    """Every label the rules know, as GitHub is told of a label."""
    rows = (
        [(RUN_LINT_ONLY, SAYS[RUN_LINT_ONLY])]
        + [(s.label, s.says) for s in STAGES]
        + [(c.label, c.says) for c in CARDS]
    )
    return [{"name": name, "description": says, "color": "0e8a16"} for name, says in rows]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("resolve", help="the stages a pull request's labels select, as key=value lines")
    one.add_argument("--labels-json", required=True, help='the labels, as JSON: ["run-gpu-ci"]')
    commands.add_parser("labels", help="every label, as JSON")
    args = parser.parse_args(argv)
    if args.command == "labels":
        print(json.dumps(labels(), indent=2))
        return 0
    try:
        selection = resolve(json.loads(args.labels_json))
    except Refused as refused:
        print(f"::error::{refused}", file=sys.stderr)
        return 1
    for warning in selection.warnings:
        print(f"::warning::{warning}", file=sys.stderr)
    for key, value in outputs(selection).items():
        print(f"{key}={value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
