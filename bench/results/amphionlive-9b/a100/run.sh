#!/usr/bin/env bash
# Use the same working directory for both systems. Run one GPU server at a time.
set -euo pipefail
system=${1:?trio or sglang}
endpoint=${2:?ws://host:port/v1/realtime}
clip=${3:?Full-Duplex-Bench v1.5 user_interruption/1/input.wav}
config=${4:?configuration label}
shift 4
case "$system" in
    trio|sglang) ;;
    *) exit 2 ;;
esac
if [[ "$#" == 0 ]]; then set -- serial 1 2 4 6 8; fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p tables
for load in "$@"; do
    out="runs/$config-$load"
    if [[ -e "$out" ]]; then echo "$out exists" >&2; exit 1; fi
    table="tables/$load.json"
    if [[ ! -s "$table" ]]; then
        if [[ "$load" == serial ]]; then
            python -m trio_engine.bench.arrivals --serial 12 --seconds 10 --gap 0.6 > "$table"
        else
            python -m trio_engine.bench.arrivals --load "$load" --seed 1 --warm 20 --window 50 \
                --median 10 --shortest 7 --longest 17 > "$table"
        fi
    fi
    python -m trio_engine.bench.caller --wire "$system-amphionlive" --url "$endpoint" \
        --voice serena --persona '' --clip "$clip" --table "$table" --out "$out" \
        --workers 2 --lead 2 --note system="$system" --note config="$config"
done
