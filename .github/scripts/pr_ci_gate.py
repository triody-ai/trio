"""The gate in front of the CI that costs something: what a pull request's labels select, and whether it may run.

Read from GitHub as the pull request is now, not as the event that started the workflow saw it (a re-run
carries the labels of its first run).  It may run when the pull request is not a draft, does not conflict with
its base, and `lint` passed on its head commit: nothing is rented or queued for a change a formatter would fail.

    pr_ci_gate.py --repo owner/name --pr 12            # the stages, as key=value lines for $GITHUB_OUTPUT
    pr_ci_gate.py --labels "run-gpu-ci run-on-h100"    # a run started by hand: the labels are its input

With `--stage gpu` a pull request whose labels do not select that stage passes with `run_gpu=false` and says
nothing: the workflow of one stage does not fail for want of a label, the gate of `ci.yml` does.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request

import resolve_ci_labels as rules

LINT = "lint"  # the check every other one waits for: the job of .github/workflows/lint.yml
POLL_S, WAIT_S = 15, 30 * 60


def github(path: str) -> dict:
    request = urllib.request.Request(
        f"https://api.github.com{path}",
        headers={
            "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def lint(repo: str, sha: str) -> str:
    """How `lint` ended on `sha`, waited for while it runs: "success", or why not."""
    until = time.monotonic() + WAIT_S
    while True:
        runs = github(f"/repos/{repo}/commits/{sha}/check-runs?check_name={LINT}")["check_runs"]
        done = [run for run in runs if run["status"] == "completed"]
        if done and len(done) == len(runs):
            return max(done, key=lambda run: run["completed_at"])["conclusion"]
        if time.monotonic() > until:
            return "missing" if not runs else "still running"
        time.sleep(POLL_S)


def refuse(why: str) -> int:
    print(f"::error::{why}", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", help="owner/name")
    parser.add_argument("--pr", type=int, help="the pull request's number")
    parser.add_argument("--labels", help="for a run started by hand: its labels, separated by spaces")
    parser.add_argument("--stage", choices=[s.name for s in rules.STAGES], help="the one stage this workflow runs")
    args = parser.parse_args(argv)

    pull = None
    if args.labels is not None:
        labels = args.labels.split()
    else:
        pull = github(f"/repos/{args.repo}/pulls/{args.pr}")
        labels = [label["name"] for label in pull["labels"]]

    quiet = {f"run_{s.name}": "false" for s in rules.STAGES}
    try:
        selection = rules.resolve(labels)
    except rules.Refused as refused:
        if args.stage:
            print("\n".join(f"{key}={value}" for key, value in quiet.items()))
            return 0
        return refuse(str(refused))
    for warning in selection.warnings:
        print(f"::warning::{warning}", file=sys.stderr)
    out = rules.outputs(selection)
    wanted = args.stage in selection.stages if args.stage else bool(selection.stages)

    if pull is not None:
        out["sha"] = pull["head"]["sha"]
        if pull["state"] != "open":
            out.update(quiet)
        elif wanted:
            if pull["draft"]:
                return refuse("A draft runs no labelled CI. Mark the pull request ready for review.")
            if pull.get("mergeable_state") == "dirty":
                return refuse("PR has merge conflicts with the base branch; skip staged CI.")
            ended = lint(args.repo, out["sha"])
            if ended != "success":
                return refuse(f"'{LINT}' check completed with conclusion={ended}; skip staged CI.")
    print("\n".join(f"{key}={value}" for key, value in out.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
