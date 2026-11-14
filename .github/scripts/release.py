"""What a release is read from: the version, in core/Cargo.toml and nowhere else, and its notes, in CHANGELOG.md.

    release.py version     # 0.9.0
    release.py title       # 0.9.0: on time, or refused       (the tag's subject)
    release.py notes       # that version's section of CHANGELOG.md  (the tag's body, and the release's notes)
    release.py check       # everything a tag is refused for, said at once

A release is the commit `release: version X.Y.Z` on main, which moves the version and turns the changelog's
`## Unreleased` into `## X.Y.Z: title`; .github/workflows/release.yml tags that commit with what this prints.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Where the docs show what a server prints when it is ready: `cesium 0.9.0 · model`.
PRINTED = re.compile(r"^\s*cesium (\d+\.\d+\.\d+\S*) · ", re.M)


def version(root: Path = ROOT) -> str:
    package = (root / "core" / "Cargo.toml").read_text().split("[package]", 1)[1].split("\n[", 1)[0]
    return re.search(r'^version = "([^"]+)"$', package, re.M).group(1)


def section(changelog: str, version: str) -> tuple[str, str]:
    """(title, body) of `version`'s section: `## 0.9.0: on time, or refused`, up to the next `## `."""
    found = re.search(rf"^## {re.escape(version)}(?::[ \t]*(.*))?$", changelog, re.M)
    if found is None:
        raise LookupError(f"CHANGELOG.md has no section `## {version}: title`")
    rest = changelog[found.end() :]
    body = rest[: m.start()] if (m := re.search(r"^## ", rest, re.M)) else rest
    return (found.group(1) or "").strip(), body.strip() + "\n"


def problems(root: Path = ROOT, tags: list[str] | None = None) -> list[str]:
    """Why this tree cannot be tagged as the release of its version; empty when it can."""
    v, wrong = version(root), []
    try:
        title, body = section((root / "CHANGELOG.md").read_text(), v)
        if not title:
            wrong.append(f"the changelog's section for {v} has no title: `## {v}: what the release is`")
        if not body.strip():
            wrong.append(f"the changelog's section for {v} is empty")
    except LookupError as missing:
        wrong.append(str(missing))
    project = (root / "pyproject.toml").read_text().split("[project]", 1)[1].split("\n[", 1)[0]
    if re.search(r"^version\s*=", project, re.M):
        wrong.append('pyproject.toml states a version: it is core/Cargo.toml\'s (`dynamic = ["version"]`)')
    for page in [root / "README.md", *sorted((root / "docs").rglob("*.md"))]:
        for printed in PRINTED.findall(page.read_text()):
            if printed != v:
                wrong.append(f"{page.relative_to(root)} shows a server of {printed}, and this is {v}")
    if tags is not None and f"v{v}" in tags:
        wrong.append(f"v{v} is already a tag: a release is tagged once")
    return wrong


def main(argv: list[str]) -> int:
    command = argv[0] if argv else ""
    if command == "version":
        print(version())
    elif command in ("title", "notes"):
        title, body = section((ROOT / "CHANGELOG.md").read_text(), version())
        print(f"{version()}: {title}" if command == "title" else body, end="" if command == "notes" else "\n")
    elif command == "check":
        tags = subprocess.run(["git", "tag"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
        wrong = problems(tags=tags)
        for line in wrong:
            print(f"::error::{line}", file=sys.stderr)
        return 1 if wrong else 0
    else:
        print(__doc__, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
