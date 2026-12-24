#!/usr/bin/env bash
# Run in a fresh results directory after preparing mic.wav, tables/ and mix/.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tag=${1:?trio, native or sg}
case "$tag" in
    trio|native) wire=trio; port=8765 ;;
    sg) wire=sglang; port=8080 ;;
    *) exit 2 ;;
esac
endpoint=ws://127.0.0.1:$port/v1/realtime
caller="$here/../a100/run.sh"
[[ -s tables/6b.json && -s mic.wav && -s mix/0.wav ]]
case "${2:?grid, repeat, full, seed2 or mix}" in
    grid)
        shift 2
        if [[ $# == 0 ]]; then set -- 4 6 2 8; fi
        bash "$caller" "$wire" "$endpoint" "$PWD/mic.wav" "$tag" "$@"
        ;;
    full) bash "$caller" "$wire" "$endpoint" "$PWD/mic.wav" "$tag-full" 6 8 ;;
    repeat) bash "$caller" "$wire" "$endpoint" "$PWD/mic.wav" "$tag-repeat" 4 ;;
    seed2) bash "$caller" "$wire" "$endpoint" "$PWD/mic.wav" "$tag" 6b ;;
    mix) bash "$caller" "$wire" "$endpoint" "$PWD/mix" "$tag-mix" 6 ;;
    *) exit 2 ;;
esac
