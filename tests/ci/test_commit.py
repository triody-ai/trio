"""What a commit's message is held to (.github/scripts/check_commit.py)."""

import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "check_commit", Path(__file__).resolve().parents[2] / ".github" / "scripts" / "check_commit.py"
)
commit = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = commit
spec.loader.exec_module(commit)


def test_a_subject_names_its_subsystem_in_lowercase():
    assert commit.problems("sched, serving: every dependency points one way\n\nWhy.\n") == []
    assert commit.problems("Merge pull request #26 from x/y\n") == []
    assert len(commit.problems("Fix the door\n")) == 1
    assert len(commit.problems("Sched: fix\n")) == 1


def test_a_message_does_not_say_who_wrote_it():
    for line in ("Co-Authored-By: Somebody <a@b.c>", "Generated with a tool", "Claude-Session: https://x"):
        (found,) = commit.problems(f"sched: a door\n\nWhy.\n\n{line}\n")
        assert "take out" in found
    assert commit.problems("sched: a door\n", "Somebody <a@b.c>") == []
    assert len(commit.problems("sched: a door\n", "Claude <noreply@anthropic.com>")) == 1
