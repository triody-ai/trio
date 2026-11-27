"""The rules of CI's labels (.github/scripts/resolve_ci_labels.py): what a pull request's labels select."""

import importlib.util
import json
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "resolve_ci_labels", Path(__file__).resolve().parents[2] / ".github" / "scripts" / "resolve_ci_labels.py"
)
rules = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = rules
spec.loader.exec_module(rules)

UNIT, GPU, H100 = "run-unit-test-ci-only", "run-gpu-ci", "run-on-h100"


def test_a_pull_request_with_no_ci_label_runs_the_unit_tests_its_change_selects():
    unlabelled = rules.resolve(["bug"])
    assert unlabelled.stages == ("unit_test",) and not unlabelled.whole


def test_lint_only_satisfies_the_gate_and_runs_no_stage():
    assert rules.resolve([rules.RUN_LINT_ONLY]).stages == ()
    # It says nothing more is needed; it does not take back a stage that was asked for.
    assert rules.resolve([rules.RUN_LINT_ONLY, GPU]).stages == ("unit_test", "gpu")


def test_a_stage_runs_only_with_its_label_and_any_stage_brings_the_unit_tests():
    assert rules.resolve([UNIT]).stages == ("unit_test",)
    assert rules.resolve([GPU]).stages == ("unit_test", "gpu")
    # A stage that was asked for is the whole suite: someone decided the change needs it.
    assert rules.resolve([UNIT]).whole and rules.resolve([GPU]).whole


def test_a_card_label_names_a_card_and_never_a_stage():
    alone = rules.resolve([H100])
    assert alone.stages == ("unit_test",) and H100 in alone.warnings[0]
    ignored = rules.resolve([H100, UNIT])
    assert ignored.stages == ("unit_test",) and H100 in ignored.warnings[0]
    assert rules.resolve([GPU]).pool == rules.POOL
    (h100,) = (card for card in rules.CARDS if card.label == H100)
    on_h100 = rules.resolve([GPU, H100])
    assert on_h100.pool == h100.pool and on_h100.stages == ("unit_test", "gpu") and not on_h100.warnings


def test_a_selection_is_handed_to_a_workflow_as_its_outputs():
    assert rules.outputs(rules.resolve([UNIT])) == {
        "run_unit_test": "true",
        "run_gpu": "false",
        "gpu_pool": json.dumps(list(rules.POOL)),
        "whole": "true",
    }


def test_every_label_the_rules_read_is_one_github_is_told_of():
    told = [label["name"] for label in rules.labels()]
    assert sorted(told) == sorted({rules.RUN_LINT_ONLY, UNIT, GPU, H100}) and len(told) == len(set(told))
    assert all(label["description"] for label in rules.labels())
