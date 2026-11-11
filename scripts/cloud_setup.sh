#!/bin/bash
# Provisions a Claude Code cloud VM for cesium: the toolchain and every
# dependency except cesium itself, in a venv outside the repo so the
# environment's snapshot keeps it. Paste this file into the environment's
# "Setup script" field; it runs as root before the repo session starts.
# cloud_session.sh does the per-session part and works without this, only slower.
set -euo pipefail

VENV=/opt/cesium-venv

rustup component add clippy rustfmt || true

[ -x "$VENV/bin/python" ] || uv venv --python 3.12 "$VENV"
uv pip install --python "$VENV/bin/python" torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python "$VENV/bin/python" \
    "numpy>=1.24" "safetensors>=0.4" "tokenizers>=0.19" "huggingface_hub>=0.23" \
    "jinja2>=3.1" "pillow>=10" "starlette>=0.37" "uvicorn>=0.29" \
    "pytest>=8" "httpx>=0.27" "transformers>=4.45" "maturin>=1.7,<2" \
    "diffusers>=0.42.1" accelerate av

# GPU work goes to Modal (scripts/modal_*.py); the client reads
# MODAL_TOKEN_ID / MODAL_TOKEN_SECRET from the environment's variables.
uv pip install --python "$VENV/bin/python" "modal>=1.6"
