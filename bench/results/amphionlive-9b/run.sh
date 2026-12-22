#!/usr/bin/env bash
# Run from a clean results directory. Use separate output names for each server.
set -euo pipefail
system=${1:?trio or sglang}
endpoint=${2:?ws://host:port/v1/realtime}
clip=${3:?Full-Duplex-Bench v1.5 user_interruption/1/input.wav}
case "$system" in
    trio|sglang) ;;
    *) exit 2 ;;
esac
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p tables
for load in serial 1 2 4; do
    table=tables/$load.json
    if [[ ! -s "$table" ]]; then
        if [[ "$load" = serial ]]; then
            python -m trio_engine.bench.arrivals --serial 12 --seconds 10 --gap 0.6 > "$table"
        else
            python -m trio_engine.bench.arrivals --load "$load" --seed 1 --warm 20 --window 50 \
                --median 10 --shortest 7 --longest 17 > "$table"
        fi
    fi
    python -m trio_engine.bench.caller --wire "$system-amphionlive" --url "$endpoint" \
        --voice serena --persona '' --clip "$clip" --table "$table" --out "runs/$system-$load" \
        --workers 1 --lead 1 --note system="$system" --note config=8
done
