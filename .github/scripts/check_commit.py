"""What a commit's message is held to.

    subsystem: what changed            the subject, in lowercase prose; `sched, serving: ...` for two

and nothing in it says who or what wrote it: no co-author trailer, no "generated with", no session link.  The
author is whoever the repository's git is configured as.

    python .github/scripts/check_commit.py FILE             # a message, as git's commit-msg hook gives it
    python .github/scripts/check_commit.py --range A..B     # every commit of a range, authors included
"""

from __future__ import annotations

import re
import subprocess
import sys

SUBJECT = re.compile(r"^[a-z0-9_][a-z0-9_ ,./()-]*: \S")
WHOLE = re.compile(r"^(Merge |Revert \"|fixup! |squash! )")
SIGNED = re.compile(r"co-authored-by:|generated with|claude-session:|noreply@anthropic\.com|\U0001f916", re.IGNORECASE)
WRITER = re.compile(r"claude|anthropic|\bbot\b|copilot", re.IGNORECASE)


def problems(message: str, author: str = "") -> list[str]:
    lines = [line for line in message.splitlines() if not line.startswith("#")]
    subject = lines[0] if lines else ""
    wrong = []
    if not WHOLE.match(subject) and not SUBJECT.match(subject):
        wrong.append(f"the subject is `subsystem: what changed`, in lowercase prose; this is {subject!r}")
    for line in lines:
        if SIGNED.search(line):
            wrong.append(f"a message says what changed and why, not who or what wrote it: take out {line.strip()!r}")
    if author and WRITER.search(author) and "dependabot" not in author:
        wrong.append(f"the author is {author!r}: commit as the repository's git user (git config user.name)")
    return wrong


def main(argv: list[str]) -> int:
    if argv[:1] == ["--range"]:
        log = subprocess.run(
            ["git", "log", "--no-merges", "--format=%H%x00%an <%ae>%x00%B%x01", argv[1]],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        found = []
        for entry in filter(str.strip, log.split("\x01")):
            commit, author, message = entry.strip().split("\x00")
            found += [f"{commit[:7]}: {problem}" for problem in problems(message, author)]
    else:
        author = subprocess.run(["git", "var", "GIT_AUTHOR_IDENT"], capture_output=True, text=True).stdout
        found = problems(open(argv[0], encoding="utf-8").read(), author.rsplit(">", 1)[0])
    print("\n".join(found), file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
