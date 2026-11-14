#!/usr/bin/env bash
# Everything the CPU suite needs, into the Python that is active: what a contributor runs once, and what CI runs.
#
#   scripts/dev_setup.sh          # torch as pip finds it
#   scripts/dev_setup.sh --cpu    # torch's CPU wheels, a tenth of the download: what CI takes
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "${1:-}" = "--cpu" ]; then
    pip install torch --index-url https://download.pytorch.org/whl/cpu
fi
pip install -e ".[dev]"  # builds the core (maturin), so Rust is needed: rust-toolchain.toml says which
# moshi pins an older torch than the suite runs on; its reference loop needs only these.
pip install --no-deps "moshi==0.2.13"
pip install sentencepiece einops sphn
# The LiveKit plugin (integrations/livekit) is a program of its own; its test calls a server through it.
pip install -r integrations/livekit/requirements.txt
