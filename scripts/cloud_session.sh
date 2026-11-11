#!/bin/bash
# SessionStart hook for Claude Code cloud sessions: point .venv at the
# environment's venv (cloud_setup.sh) and build cesium._core into it, so the
# commands in CLAUDE.md work unchanged. Does nothing on a local machine.
[ "${CLAUDE_CODE_REMOTE:-}" = true ] || exit 0
set -euo pipefail

VENV=/opt/cesium-venv
cd "$CLAUDE_PROJECT_DIR"

if [ ! -x "$VENV/bin/python" ]; then
    uv venv --python 3.12 "$VENV"
    uv pip install --python "$VENV/bin/python" torch --index-url https://download.pytorch.org/whl/cpu
fi
ln -sfn "$VENV" .venv

# A resumed session already has the core; rebuilding it after a change in core/ is maturin develop's job.
if ! "$VENV/bin/python" -c "import cesium._core" 2>/dev/null; then
    uv pip install --python "$VENV/bin/python" -e ".[dev]"
fi

{
    echo "export VIRTUAL_ENV=$VENV"
    echo "export PATH=$VENV/bin:\$PATH"
} >> "$CLAUDE_ENV_FILE"
