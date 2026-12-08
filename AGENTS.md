# Repository guidance

Use the local Codex CLI by default for taco development.

Read [CLAUDE.md](CLAUDE.md) for repository conventions, component boundaries,
test requirements, and Git rules. Run `scripts/check` against the target
branch, for example `scripts/check --base origin/island` for taco changes.

Commit as the repository's configured Git user. Use an all-lowercase
`subsystem: what changed` subject and a body that says why. Commit, tag,
branch, pull request, and comment text describe the change itself and omit
authorship notes and co-author trailers.
