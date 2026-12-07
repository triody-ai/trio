#!/usr/bin/env bash
# Everything the CPU suite needs, into the Python that is active: what a contributor runs once, what CI runs, and
# what a cloud session starts from (scripts/cloud_session.sh).  There is no other list.
#
#   scripts/dev_setup.sh            # torch as pip finds it; the rest at the versions the suite last passed on
#   scripts/dev_setup.sh --cpu      # torch's CPU wheels, a tenth of the download: what CI takes
#   scripts/dev_setup.sh --latest   # the latest of everything, unpinned: what the nightly takes
#   scripts/dev_setup.sh --pin      # write what is installed now to scripts/constraints.txt: once the suite is green
set -euo pipefail
cd "$(dirname "$0")/.."

cpu= latest= pin=
for arg in "$@"; do
    case "$arg" in
        --cpu) cpu=1 ;;
        --latest) latest=1 ;;
        --pin) pin=1 ;;
        *) echo "dev_setup.sh: no $arg" >&2; exit 2 ;;
    esac
done

if [ -n "$pin" ]; then
    {
        sed -n '/^#/p' scripts/constraints.txt
        pip freeze --exclude-editable \
            | grep -viE '^(torch|torchaudio|torchvision|nvidia-|triton|trio-engine|pip|setuptools|wheel|moshi)|@ file'
    } > scripts/constraints.txt.new
    mv scripts/constraints.txt.new scripts/constraints.txt
    exit 0
fi

[ -n "$latest" ] || export PIP_CONSTRAINT="$PWD/scripts/constraints.txt"
if [ -n "$cpu" ]; then
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
fi
# The dev extra, and the extra of a model whose tests would otherwise be skipped.  It builds the core (maturin),
# so Rust is needed: rust-toolchain.toml says which.
pip install -e ".[dev,minicpm-o]"
# moshi pins an older torch than the suite runs on; its reference loop needs only these.
pip install --no-deps "moshi==0.2.13"
pip install sentencepiece einops sphn
# Realtime-Venus's own harness, which `trio serve --delegate` runs (models/minicpm_o/harness.py): the vendor's,
# at the commit its test holds the server to.  Its pins are its demo's; what it runs on here is the suite's.
pip install --no-deps "Realtime-Venus-Harness @ git+https://github.com/inclusionAI/Realtime-Venus@e53ae8d5bde92b30364b26f2e4c13c9db7a8ffea#subdirectory=harness"
# The LiveKit plugin (integrations/livekit) is a program of its own; its test calls a server through it.
pip install -r integrations/livekit/requirements.txt
