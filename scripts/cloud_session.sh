#!/bin/bash
# SessionStart hook for Claude Code cloud sessions: point .venv at the environment's venv (cloud_setup.sh) and
# put into it what scripts/dev_setup.sh puts into any machine, so the commands in CLAUDE.md work unchanged and
# no test is skipped for want of a package.  Does nothing on a local machine.
[ "${CLAUDE_CODE_REMOTE:-}" = true ] || exit 0
set -euo pipefail

VENV=${TRIO_VENV:-/opt/trio-venv}
cd "$CLAUDE_PROJECT_DIR"

[ -x "$VENV/bin/python" ] || uv venv --seed --python 3.12 "$VENV"
ln -sfn "$VENV" .venv

# A resumed session already has the core; rebuilding it after a change in core/ is maturin develop's job.
if ! "$VENV/bin/python" -c "import trio_engine._core, xdist" 2>/dev/null; then
    (. "$VENV/bin/activate" && scripts/dev_setup.sh --cpu && pre-commit install)
fi

{
    echo "export VIRTUAL_ENV=$VENV"
    echo "export PATH=$VENV/bin:\$PATH"
} >> "$CLAUDE_ENV_FILE"
