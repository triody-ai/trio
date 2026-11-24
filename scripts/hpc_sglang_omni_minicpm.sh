#!/bin/bash
#PBS -P CFP05-CF-183
#PBS -N sglang-omni-minicpm
#PBS -j oe
#PBS -o /scratch/kyriecai/jobs/
#PBS -l select=1:ngpus=1:gpu_model=H200
#PBS -l walltime=02:00:00
# How many full-duplex MiniCPM-o 4.5 calls SGLang-Omni keeps on time on one H200: the baseline cesium is held to.
# On NUS Hopper (PBS, no root, Python and CUDA from the site's PyTorch container), from the repository root:
#
#   bash scripts/hpc_sglang_omni_minicpm.sh install                    # login node: the pinned commit, a venv of its own
#   qsub -q interactive scripts/hpc_sglang_omni_minicpm.sh             # one H200: the weights, then every level
#   qsub -q interactive -v PLAN=64:48-64 scripts/hpc_sglang_omni_minicpm.sh
#
# PLAN is servers and the levels each is driven at, `max_sessions:N-N-N/max_sessions:N-N`.  Each server is
# SGLang-Omni's documented launch for full duplex (`--variant session --enable-realtime`) with `--max_sessions`
# and nothing else; each level is scripts/sglang_omni_calls.py, N calls of SECONDS seconds.  A level writes
# bench/results/minicpm-o/sglang-omni/m<max_sessions>-n<N>.json; the frames of every call stay on scratch.
set -u
S=${SCRATCH:-/scratch/kyriecai}
repo=${CESIUM:-${PBS_O_WORKDIR:-$(cd "$(dirname "$0")/.." && pwd)}}
img=${IMAGE:-/app1/common/singularity-img/hopper/pytorch/pytorch_2.8.0_cuda_13.0.sif}
export SRC=$S/src/sglang-omni VENV=$S/venvs/sglang-omni
export COMMIT=ae65c7c55a47af852f39dda91329f8b78978ccb5                # sgl-project/sglang-omni, main of 2026-11-24
export MODEL=openbmb/MiniCPM-o-4_5 REVISION=fb09628e98b1f55d8d5b863e0eccfcdd11bff499
export PLAN=${PLAN:-8:1-2-4-8-12/32:8-12-16-24-32} SECONDS_=${SECONDS_:-90} PERIOD=${PERIOD:-15} PORT=${PORT:-8000}
export OUT=${OUT:-$repo/bench/results/minicpm-o/sglang-omni} WORK=${WORK:-$S/jobs/sglang-omni/${PBS_JOBID:-$$}} REPO=$repo

if [ "${1:-}" != _inside ]; then
    source /etc/profile.d/modules.sh 2>/dev/null
    module load singularity
    nv=""; nvidia-smi > /dev/null 2>&1 && nv="--nv"
    mkdir -p "$S/tmp" "$WORK"
    cp "$repo/scripts/hpc_sglang_omni_minicpm.sh" "$repo/scripts/sglang_omni_calls.py" "$WORK/"   # what ran, as it ran
    exec singularity exec -e $nv \
        --env HF_HOME=$S/hf,PIP_CACHE_DIR=$S/.cache/pip,UV_CACHE_DIR=$S/.cache/uv,XDG_CACHE_HOME=$S/.cache,TORCH_HOME=$S/.cache/torch \
        --env TRITON_CACHE_DIR=$S/.cache/triton,FLASHINFER_WORKSPACE_BASE=$S/.cache,TMPDIR=$S/tmp,UV_HTTP_TIMEOUT=300 \
        --env SRC=$SRC,VENV=$VENV,COMMIT=$COMMIT,MODEL=$MODEL,REVISION=$REVISION,PLAN=$PLAN,SECONDS_=$SECONDS_ \
        --env ATTRIBUTE=${ATTRIBUTE:-},PERIOD=$PERIOD,PORT=$PORT,OUT=$OUT,WORK=$WORK,REPO=$REPO,IMAGE=$(basename "$img"),PBS_JOBID=${PBS_JOBID:-} \
        "$img" bash "$WORK/hpc_sglang_omni_minicpm.sh" _inside "${1:-run}"
fi

# From here on: inside the container.
if [ "$2" = install ]; then
    set -e
    [ -d "$SRC" ] || git clone https://github.com/sgl-project/sglang-omni.git "$SRC"
    git -C "$SRC" checkout -q "$COMMIT"
    [ -d "$VENV" ] || python -m venv "$VENV"
    . "$VENV/bin/activate"
    python -m pip install -q --upgrade pip uv
    cd "$SRC"
    uv pip install --prerelease=allow -e ".[minicpm-o]"   # its documented install from source, and the model's extra
    python -c "import torch, sglang, sglang_omni; print(torch.__version__, sglang.__version__, sglang_omni.__version__)"
    exit
fi

. "$VENV/bin/activate"
cd "$SRC" || exit 9
[ "$(git rev-parse HEAD)" = "$COMMIT" ] || { echo "SGLang-Omni is not at $COMMIT" >&2; exit 9; }
weights=$HF_HOME/hub/models--openbmb--MiniCPM-o-4_5/snapshots/$REVISION
[ -f "$weights/config.json" ] || hf download "$MODEL" --revision "$REVISION" > /dev/null || exit 8
mkdir -p "$OUT" "$WORK"
python - > "$OUT/env.json" << EOF
import json, os, platform, subprocess, torch, sglang, sglang_omni, flashinfer, transformers
smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")]
print(json.dumps({
    "date": subprocess.run(["date", "-u", "+%Y-%m-%dT%H:%MZ"], capture_output=True, text=True).stdout.strip(),
    "host": platform.node(), "job": os.environ.get("PBS_JOBID"), "gpu": smi, "cuda": torch.version.cuda,
    "cpu": cpu[0], "cpus_allowed": len(os.sched_getaffinity(0)), "image": "$IMAGE",
    "sglang_omni_commit": "$COMMIT", "model": "$MODEL", "model_revision": "$REVISION",
    "versions": {"python": platform.python_version(), "torch": torch.__version__, "sglang": sglang.__version__,
                 "sglang_omni": sglang_omni.__version__, "flashinfer": flashinfer.__version__, "transformers": transformers.__version__},
}, indent=1))
EOF
cat "$OUT/env.json"

up() {  # the server answers its capabilities, or its process is gone
    for _ in $(seq 1 360); do
        if curl -sf "http://127.0.0.1:$PORT/v1/realtime/capabilities" | grep -q '"native_full_duplex":true'; then return 0; fi
        kill -0 "$1" 2> /dev/null || return 1
        sleep 5
    done
    return 1
}
calls() {  # calls <N> <traces> <result> [seconds]
    python "$WORK/sglang_omni_calls.py" --url "ws://127.0.0.1:$PORT/v1/realtime" --sessions "$1" \
        --seconds "${4:-$SECONDS_}" --period "$PERIOD" --clip tests/data/query_to_draw.wav --clip tests/data/query_to_cars.wav \
        --traces "$2" --out "$3" --note "sglang_omni_commit=$COMMIT" --note "model_revision=$REVISION" \
        --note "max_sessions=$max" --note "launch=$launch"
}

IFS=/ read -ra servers <<< "$PLAN"
for server in "${servers[@]}"; do
    max=${server%%:*}
    launch="python -m sglang_omni.cli serve --model-path $weights --variant session --enable-realtime --max_sessions $max --port $PORT"
    echo "== $launch"
    sgl-omni config resolve --model-path "$weights" --variant session --max_sessions "$max" > "$OUT/config-m$max.yaml" 2> "$WORK/resolve-m$max.log"
    SECONDS=0
    setsid $launch > "$WORK/server-m$max.log" 2>&1 &
    pid=$!
    if ! up $pid; then
        echo "== the server with max_sessions $max did not come up after ${SECONDS}s; the end of its log:"
        tail -40 "$WORK/server-m$max.log"
        grep -m5 -n -i "error\|out of memory\|Traceback" "$WORK/server-m$max.log"
        kill -TERM -- -$pid 2> /dev/null; sleep 10; kill -KILL -- -$pid 2> /dev/null
        continue
    fi
    echo "== up after ${SECONDS}s"
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
    # A fresh server pays for its first calls: one unscored level at its widest first, as its own benchmark does.
    calls "$max" "$WORK/m$max-warm" "$WORK/m$max-warm.json" 30
    IFS=- read -ra levels <<< "${server#*:}"
    for n in "${levels[@]}"; do
        if [ -n "${ATTRIBUTE:-}" ]; then
            # The same level with the server's own recorder on, read apart: where a unit's time went, stage by stage.
            curl -s -X POST "http://127.0.0.1:$PORT/start_request_profile" -H 'Content-Type: application/json' \
                -d "{\"run_id\":\"m$max-n$n\",\"event_dir\":\"$WORK/events-m$max-n$n\",\"event_buffer_capacity\":400000}"; echo
            calls "$n" "$WORK/m$max-n$n" "$OUT/m$max-n$n.attributed.json"
            curl -s -X POST "http://127.0.0.1:$PORT/stop_request_profile" -H 'Content-Type: application/json' -d '{}'; echo
            sleep 15
            python -c "
import json, sys
from sglang_omni.profiler.duplex_metrics import build_duplex_session_metrics
json.dump(build_duplex_session_metrics(sys.argv[1])['summary'], open(sys.argv[2], 'w'), indent=1)" \
                "$WORK/events-m$max-n$n" "$OUT/m$max-n$n.stages.json" || echo "== no stage report at $n"
            continue
        fi
        calls "$n" "$WORK/m$max-n$n" "$OUT/m$max-n$n.json"
        kill -0 $pid 2> /dev/null || { echo "== the server died at $n calls"; tail -30 "$WORK/server-m$max.log"; break; }
        sleep 5
    done
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
    kill -TERM -- -$pid 2> /dev/null
    for _ in $(seq 1 30); do kill -0 $pid 2> /dev/null || break; sleep 2; done
    kill -KILL -- -$pid 2> /dev/null
    sleep 5
done
echo "== done"
