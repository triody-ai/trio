#!/usr/bin/env bash
# Set up a fresh CUDA box (RunPod/Lambda style image with torch installed):
# Rust toolchain, Python deps, the extension, and the GPU test suite.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v cargo >/dev/null; then
    curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
fi
export PATH="$HOME/.cargo/bin:$PATH"
export PIP_BREAK_SYSTEM_PACKAGES=1  # images that ship torch in the system python

python -m pip install -q --upgrade pip
python -m pip install -q maturin pytest "transformers>=4.51" httpx snac "diffusers>=0.33" flash-linear-attention==0.6.0
python -m pip install -q --no-build-isolation -e .

python -c "import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.get_device_name())"
pytest -q tests -m "gpu" -x -p faulthandler -o faulthandler_timeout=300
