#!/usr/bin/env bash
# Qwen2.5-Omni head to head on this box: vLLM-Omni (as shipped, then with CUDA graphs), then omni,
# same prompts, same client (bench/pipelines.py omni --url), at 1, 2, 4 and 8 spoken answers at once.
# Writes bench/results/omni-compare/<engine>-c<N>.json and prints one table.
#
#   scripts/pod_omni_compare.sh Qwen/Qwen2.5-Omni-3B
#
# vLLM-Omni 0.32.0 lives in its own venv (torch 2.13 cu130; the host needs a CUDA 13 driver)
# so the image's torch, which omni runs on, stays as it is.  Its bundled Qwen2.5-Omni config
# spreads the three stages over two GPUs; the overrides put them on one.
set -euo pipefail
cd "$(dirname "$0")/.."
model=${1:-Qwen/Qwen2.5-Omni-3B}
venv=${VLLM_VENV:-/root/vllm-venv}
port=${PORT:-8091}
levels=${LEVELS:-"1 2 4 8"}
out=bench/results/omni-compare
mkdir -p "$out"
system="You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."
prompts=("In two sentences, what is a page table?" "Tell me a short story about a lighthouse keeper who finds a message in a bottle.")
warm="Say hello in one short sentence."

if [ ! -x "$venv/bin/vllm" ]; then
    python -m pip install -q -U uv
    uv venv --python 3.12 --seed "$venv"
    "$venv/bin/uv" pip install -q "vllm==0.32.0" "vllm-omni==0.32.0" --torch-backend=cu130
fi

wait_up() {
    local pid=$1 log=$2
    for _ in $(seq 1 300); do
        if curl -sf "http://127.0.0.1:$port/health" > /dev/null; then return; fi
        if ! kill -0 "$pid" 2>/dev/null; then echo "server died; see $log" >&2; exit 1; fi
        sleep 5
    done
    echo "server never came up; see $log" >&2; exit 1
}

# One engine at every level: a warm-up, then each prompt N times at once.
sweep() {
    local name=$1 format=$2
    python bench/pipelines.py omni "$model" --url "http://127.0.0.1:$port" --format "$format" --system "$system" \
        --temperature 0 --text "$warm" > /dev/null
    for c in $levels; do
        python bench/pipelines.py omni "$model" --url "http://127.0.0.1:$port" --format "$format" --system "$system" \
            --temperature 0 --concurrency "$c" --text "${prompts[@]}" > "$out/$name-c$c.json"
    done
}

# Its bundled config runs every stage eager; the second run turns CUDA graphs on for the thinker and talker.
vllm_run() {
    local name=$1 eager=$2
    "$venv/bin/vllm" serve "$model" --omni --host 127.0.0.1 --port "$port" --log-stats \
        --stage-overrides "{\"0\": {\"devices\": \"0\", \"gpu_memory_utilization\": 0.45, \"enforce_eager\": $eager}, \"1\": {\"devices\": \"0\", \"gpu_memory_utilization\": 0.20, \"enforce_eager\": $eager}, \"2\": {\"devices\": \"0\", \"gpu_memory_utilization\": 0.15}}" \
        > "/tmp/vllm-omni-$name.log" 2>&1 &
    local server=$!
    wait_up $server "/tmp/vllm-omni-$name.log"
    # Its Qwen2.5-Omni path returns the audio as one WAV at the end; the client takes that shape.
    sweep "$name" wav
    kill $server; wait $server 2>/dev/null || true
    bash /root/kill.sh 2>/dev/null || true  # its stage engines outlive `vllm serve`
    sleep 10
}
vllm_run vllm true
vllm_run vllm-graphs false

omni serve "$model" --pipeline qwen-omni --host 127.0.0.1 --port "$port" > /tmp/omni.log 2>&1 &
server=$!
wait_up $server /tmp/omni.log
sweep omni pcm16
kill $server; wait $server 2>/dev/null || true

python - "$out" "$levels" <<'PY'
import json, sys
out, levels = sys.argv[1], sys.argv[2].split()
print(f"{'engine':>12} {'N':>3} {'first audio':>12} {'worst':>7} {'rtf':>6} {'worst':>6} {'silence':>8}")
for engine in ("vllm", "vllm-graphs", "omni"):
    for c in levels:
        rows = json.load(open(f"{out}/{engine}-c{c}.json"))["results"]
        mean = lambda k: sum(r[k] or 0 for r in rows) / len(rows)
        worst = lambda k: max(r[k] or 0 for r in rows)
        print(f"{engine:>12} {c:>3} {mean('audio_at_s'):>11.2f}s {worst('audio_at_s'):>6.2f}s {mean('rtf'):>6.2f} "
              f"{worst('rtf'):>6.2f} {mean('stall_s'):>7.2f}s")
PY
