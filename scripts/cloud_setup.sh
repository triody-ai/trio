#!/bin/bash
# Provisions a Claude Code cloud VM for cesium: the toolchain, and a venv outside the repo so the environment's
# snapshot keeps it, with torch in it, which is most of the download.  Paste this file into the environment's
# "Setup script" field; it runs as root.  What else the suite needs is one list, scripts/dev_setup.sh, which
# cloud_session.sh installs from when a session starts: this script holds no copy of it.
set -euo pipefail

VENV=/opt/cesium-venv

rustup component add clippy rustfmt || true

[ -x "$VENV/bin/python" ] || uv venv --seed --python 3.12 "$VENV"
uv pip install --python "$VENV/bin/python" torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# GPU work goes to Modal (scripts/modal_*.py); the client reads
# MODAL_TOKEN_ID / MODAL_TOKEN_SECRET from the environment's variables.
uv pip install --python "$VENV/bin/python" "modal>=1.6"
