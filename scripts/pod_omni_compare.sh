#!/usr/bin/env bash
# Qwen2.5-Omni head to head on this box: vLLM-Omni, then omni, same prompts, same client
# (bench/pipelines.py omni --url).  Writes bench/results/omni-compare/{vllm,omni}.json.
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

# Its bundled config runs every stage eager; the second run turns CUDA graphs on for the thinker and talker.
vllm_run() {
    local name=$1 eager=$2
    "$venv/bin/vllm" serve "$model" --omni --host 127.0.0.1 --port "$port" --log-stats \
        --stage-overrides "{\"0\": {\"devices\": \"0\", \"gpu_memory_utilization\": 0.45, \"enforce_eager\": $eager}, \"1\": {\"devices\": \"0\", \"gpu_memory_utilization\": 0.20, \"enforce_eager\": $eager}, \"2\": {\"devices\": \"0\", \"gpu_memory_utilization\": 0.15}}" \
        > "/tmp/vllm-omni-$name.log" 2>&1 &
    local server=$!
    for _ in $(seq 1 300); do
        if curl -sf "http://127.0.0.1:$port/health" > /dev/null; then break; fi
        if ! kill -0 $server 2>/dev/null; then echo "vllm-omni died; see /tmp/vllm-omni-$name.log" >&2; exit 1; fi
        sleep 5
    done
    # Its Qwen2.5-Omni path returns the audio as one WAV at the end; the client takes that shape.
    python bench/pipelines.py omni "$model" --url "http://127.0.0.1:$port" --format wav --system "$system" --temperature 0 --text "$warm" > /dev/null
    python bench/pipelines.py omni "$model" --url "http://127.0.0.1:$port" --format wav --system "$system" --temperature 0 \
        --text "${prompts[@]}" "${prompts[@]}" > "$out/$name.json"
    kill $server; wait $server 2>/dev/null || true
    sleep 10
}
vllm_run vllm true
vllm_run vllm-graphs false

python bench/pipelines.py omni "$model" --format pcm16 --system "$system" --temperature 0 \
    --text "$warm" "${prompts[@]}" "${prompts[@]}" > "$out/omni.json"
python - "$out" <<'PY'
import json, sys
for engine in ("vllm", "vllm-graphs", "omni"):
    rows = json.load(open(f"{sys.argv[1]}/{engine}.json"))["results"]
    print(f"{engine:>5} {'first text':>11} {'first audio':>12} {'total':>7} {'audio':>7} {'rtf':>6}")
    for r in rows:
        print(f"{'':>5} {r['first_text_s']:>10.2f}s {r['audio_at_s']:>11.2f}s {r['total_s']:>6.1f}s {r['audio_s']:>6.1f}s {r['rtf']:>6.2f}")
PY
