#!/bin/bash
# Provisions a Claude Code cloud VM for omni: the toolchain and every
# dependency except omni itself, in a venv outside the repo so the
# environment's snapshot keeps it. Paste this file into the environment's
# "Setup script" field; it runs as root before the repo session starts.
# cloud_session.sh does the per-session part and works without this, only slower.
set -euo pipefail

VENV=/opt/omni-venv

rustup component add clippy rustfmt || true

[ -x "$VENV/bin/python" ] || uv venv --python 3.12 "$VENV"
uv pip install --python "$VENV/bin/python" torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python "$VENV/bin/python" \
    "numpy>=1.24" "safetensors>=0.4" "tokenizers>=0.19" "huggingface_hub>=0.23" \
    "jinja2>=3.1" "pillow>=10" "starlette>=0.37" "uvicorn>=0.29" \
    "pytest>=8" "httpx>=0.27" "transformers>=4.45" "maturin>=1.7,<2"

# GPU work goes to Modal (scripts/modal_*.py); the client reads
# MODAL_TOKEN_ID / MODAL_TOKEN_SECRET from the environment's variables.
uv pip install --python "$VENV/bin/python" "modal>=1.6"
# Outbound traffic goes through the session's HTTPS_PROXY, and the Modal client
# refuses to connect through a proxy without python-socks ("Could not connect
# to the Modal server").
uv pip install --python "$VENV/bin/python" 'python-socks[asyncio]'
