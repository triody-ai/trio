#!/usr/bin/env bash
# Serve a model with trio (or vLLM in its own venv) on this box and drive it
# with trio_engine.bench.client at several numbers of sessions.  Writes bench/results/*.json.
#
#   scripts/pod_bench.sh trio Qwen/Qwen2.5-1.5B-Instruct
#   scripts/pod_bench.sh vllm Qwen/Qwen2.5-1.5B-Instruct
set -euo pipefail
cd "$(dirname "$0")/.."
engine=$1
model=$2
port=${PORT:-8000}
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '-')
mkdir -p bench/results
out="bench/results/$engine-$gpu-$(basename "$model").json"

case $engine in
trio)
    trio serve "$model" --host 127.0.0.1 --port "$port" > "/tmp/$engine-serve.log" 2>&1 &
    ;;
vllm)
    if [ ! -x /root/vllm-venv/bin/python ]; then
        python -m venv /root/vllm-venv
        /root/vllm-venv/bin/pip install -q vllm httpx
    fi
    # vLLM's JIT shells out to ninja, which must be on PATH, not just in the venv.
    PATH="/root/vllm-venv/bin:$PATH" /root/vllm-venv/bin/python -m vllm.entrypoints.openai.api_server --model "$model" \
        --host 127.0.0.1 --port "$port" --max-model-len 4096 > "/tmp/$engine-serve.log" 2>&1 &
    ;;
*)
    echo "engine must be trio or vllm" >&2
    exit 2
    ;;
esac
server=$!
trap 'kill $server 2>/dev/null || true' EXIT

for _ in $(seq 1 600); do
    if curl -sf "http://127.0.0.1:$port/health" > /dev/null; then break; fi
    if ! kill -0 $server 2>/dev/null; then echo "server died; see /tmp/$engine-serve.log" >&2; exit 1; fi
    sleep 1
done

python -m trio_engine.bench.client --url "http://127.0.0.1:$port" --model "$model" --sessions 4 --set max_tokens=32 > /dev/null
echo "[" > "$out"
first=1
for c in 1 8 32 64; do
    [ $first = 1 ] || echo "," >> "$out"
    first=0
    python -m trio_engine.bench.client --url "http://127.0.0.1:$port" --model "$model" --sessions "$c" >> "$out"
done
echo "]" >> "$out"
python - "$out" <<'EOF'
import json, sys
rows = json.load(open(sys.argv[1]))
print(f"{'N':>5} {'out tok/s':>10} {'ttft p50':>9} {'tpot p50':>9} {'tpot p99':>9}")
for r in rows:
    t = r["streams"]["text"]
    print(f"{r['sessions']:>5} {t['per_second']:>10.1f} {t['ttft']['p50'] * 1e3:>8.0f}ms {t['tpot']['p50'] * 1e3:>8.1f}ms {t['tpot']['p99'] * 1e3:>8.1f}ms")
EOF
