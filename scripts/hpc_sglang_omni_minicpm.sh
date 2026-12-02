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
#   qsub -q interactive -v PLAN=half@64:32-48-64 scripts/hpc_sglang_omni_minicpm.sh
#   qsub -q interactive -v ATTRIBUTE=1-8 scripts/hpc_sglang_omni_minicpm.sh    # and 1 and 8 calls again, attributed
#
# PLAN is servers and the levels each is driven at, `config@max_sessions:N-N-N/config@max_sessions:N-N`.  A server is
# SGLang-Omni's documented launch for full duplex (`--variant session --enable-realtime`) with `--max_sessions` and
# what its config adds (`flags` below: nothing, or what SGLang-Omni's own guide and capacity record give to carry
# more calls); each level is scripts/sglang_omni_calls.py, N calls of SECONDS seconds.  A level writes
# bench/results/minicpm-o/sglang-omni/<config>/m<max_sessions>-n<N>.json; the frames of every call stay on scratch.
# A server is not driven past the level at which a quarter of its units are late: it has shown where it stops.
set -u
S=${SCRATCH:-/scratch/kyriecai}
repo=${CESIUM:-${PBS_O_WORKDIR:-$(cd "$(dirname "$0")/.." && pwd)}}
img=${IMAGE:-/app1/common/singularity-img/hopper/pytorch/pytorch_2.8.0_cuda_13.0.sif}
export SRC=$S/src/sglang-omni VENV=$S/venvs/sglang-omni
export COMMIT=ae65c7c55a47af852f39dda91329f8b78978ccb5                # sgl-project/sglang-omni, main of 2026-11-24
export MODEL=openbmb/MiniCPM-o-4_5 REVISION=fb09628e98b1f55d8d5b863e0eccfcdd11bff499
export PLAN=${PLAN:-documented@8:1-2-4-8/documented@32:8-12-16-24-32/budgeted@64:8-16-24-32-48-64}
export SECONDS_=${SECONDS_:-90} PERIOD=${PERIOD:-15} PORT=${PORT:-8000}
export OUT=${OUT:-$repo/bench/results/minicpm-o/sglang-omni} WORK=${WORK:-$S/jobs/sglang-omni/${PBS_JOBID:-$$}} REPO=$repo

if [ "${1:-}" != _inside ]; then
    source /etc/profile.d/modules.sh 2>/dev/null
    module load singularity
    nv=""; nvidia-smi > /dev/null 2>&1 && nv="--nv"
    mkdir -p "$WORK/tmp"
    cp "$repo/scripts/hpc_sglang_omni_minicpm.sh" "$repo/scripts/sglang_omni_calls.py" "$WORK/"   # what ran, as it ran
    exec singularity exec -e $nv \
        --env HF_HOME=$S/hf,PIP_CACHE_DIR=$S/.cache/pip,UV_CACHE_DIR=$S/.cache/uv,XDG_CACHE_HOME=$S/.cache,TORCH_HOME=$S/.cache/torch \
        --env TRITON_CACHE_DIR=$S/.cache/triton,FLASHINFER_WORKSPACE_BASE=$S/.cache,UV_HTTP_TIMEOUT=300 \
        --env TRITON_LIBCUDA_PATH=/.singularity.d/libs,TMPDIR=$WORK/tmp,SGLANG_OMNI_STARTUP_TIMEOUT=1800 \
        --env SRC=$SRC,VENV=$VENV,COMMIT=$COMMIT,MODEL=$MODEL,REVISION=$REVISION,PLAN=$PLAN,SECONDS_=$SECONDS_ \
        --env ATTRIBUTE=${ATTRIBUTE:-},PERIOD=$PERIOD,PORT=$PORT,OUT=$OUT,WORK=$WORK,REPO=$REPO,IMAGE=$(basename "$img"),PBS_JOBID=${PBS_JOBID:-} \
        "$img" bash "$WORK/hpc_sglang_omni_minicpm.sh" _inside "${1:-run}"
fi

# From here on: inside the container.  Its Triton paths are its own CUDA's, not the venv's Triton's; the driver's
# library is where singularity binds it.  The temporary directory is the job's own: SGLang-Omni serializes its
# stages' starts with a lock there, named for the GPU's index, and one left on a shared directory by a job that
# died is waited for by every job after it.
unset $(env | grep -o "^TRITON_[A-Z_]*PATH" | grep -v LIBCUDA)
# The container also names a port for torch.distributed (MASTER_PORT): SGLang-Omni would give it to every one of
# its stages, which are a process each, and the second to start would find it taken.  Unset, each claims its own.
unset MASTER_PORT MASTER_ADDR
# The voice decoder reads its reference audio with torchcodec, which wants FFmpeg's libraries by their own names.
# The container has none; PyAV, which the install brings, carries a set under names of its own: they are linked
# to by the names torchcodec asks for, and found with what they need beside them.
av=$VENV/lib/python3.12/site-packages/av.libs
ffmpeg() {
    mkdir -p "$VENV/ffmpeg-libs"
    for f in "$av"/libav*.so.* "$av"/libsw*.so.*; do
        name=$(basename "$f" | sed -E 's/-[0-9a-f]+\.so\.([0-9]+)\..*/.so.\1/')
        ln -sfn "$f" "$VENV/ffmpeg-libs/$name"
    done
}
export LD_LIBRARY_PATH=$VENV/ffmpeg-libs:$av:${LD_LIBRARY_PATH:-}
if [ "$2" = install ]; then
    set -e
    [ -d "$SRC" ] || git clone https://github.com/sgl-project/sglang-omni.git "$SRC"
    git -C "$SRC" checkout -q "$COMMIT"
    [ -d "$VENV" ] || python -m venv "$VENV"
    . "$VENV/bin/activate"
    python -m pip install -q --upgrade pip uv
    cd "$SRC"
    uv pip install --prerelease=allow -e ".[minicpm-o]"   # its documented install from source, and the model's extra
    ffmpeg
    python -c "import torch, sglang, sglang_omni; print(torch.__version__, sglang.__version__, sglang_omni.__version__)"
    exit
fi

. "$VENV/bin/activate"
cd "$SRC" || exit 9
[ -e "$VENV/ffmpeg-libs/libavutil.so.61" ] || ffmpeg
[ "$(git rev-parse HEAD)" = "$COMMIT" ] || { echo "SGLang-Omni is not at $COMMIT" >&2; exit 9; }
weights=$HF_HOME/hub/models--openbmb--MiniCPM-o-4_5/snapshots/$REVISION
[ -f "$weights/config.json" ] || hf download "$MODEL" --revision "$REVISION" > /dev/null || exit 8
mkdir -p "$OUT" "$WORK"

# What a config adds to the launch.  `budgeted` is the memory recipe of SGLang-Omni's own capacity record (its pull
# request 2869: 64 slots, the pools given by hand because the defaults reserve every slot a full-length call),
# sized for an H200 and calls of this length: 40 GiB of thinker KV is 64 calls of 4500 positions.  Past 64 slots
# the pools are sized by the slot: the thinker's KV 3200 positions (a call here is at most 3050), and perception
# what the recipe gives it at 64, 256 MiB (left at the recipe's 16 GiB, perception ran out of memory at 96 calls:
# half/undersized/).  The talker's and the voice decoder's stay; so sized, 96 slots fit an H200 and 128 do not.
# `compiled` adds what its guide lists to make a step cheaper without changing what is
# said: torch.compile of the thinker's and the talker's decode graphs and of the voice decoder's flow model; a
# compiled thinker keeps its KV in a pool the sliding window cannot move, so the window is off, as the server
# itself says to (a call here is far from the 8192 positions at which that ends one).  `half` adds the flow model
# in bfloat16, which the guide says changes the voice slightly.  The flow's steps stay at its default, 5 (the
# checkpoint's own is 10).
budget() {  # budget <max_sessions>
    local kv=42949672960 perception=17179869184
    [ "$1" -gt 64 ] && kv=$(($1 * 3200 * 147456)) perception=$(($1 * 268435456))
    echo "--thinker.engine.kv_cache_bytes $kv --perception.gpu_memory_fraction null --perception.total_reserve_bytes $perception" \
        "--talker.engine.max_total_tokens 131072 --talker.gpu_memory_fraction 0.10"
}
compile="--thinker.engine.enable_torch_compile true --talker.engine.enable_torch_compile true --speech.enable_dit_torch_compile true"
compile="$compile --window.sliding_window_mode off"
flags() {  # flags <config> <max_sessions>
    case $1 in
        documented) ;;
        budgeted) budget "$2" ;;
        compiled) echo "$(budget "$2") $compile" ;;
        half) echo "$(budget "$2") $compile --speech.dtype bfloat16" ;;
        *) return 1 ;;
    esac
}

python - > "$WORK/env.json" << EOF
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
cat "$WORK/env.json"

up() {  # the server answers its capabilities, or its process is gone
    for _ in $(seq 1 540); do
        if curl -sf "http://127.0.0.1:$PORT/v1/realtime/capabilities" | grep -q '"native_full_duplex":true'; then return 0; fi
        kill -0 "$1" 2> /dev/null || return 1
        sleep 5
    done
    return 1
}
calls() {  # calls <N> <traces> <result> [seconds]
    PYTHONPATH=$SRC python "$WORK/sglang_omni_calls.py" --url "ws://127.0.0.1:$PORT/v1/realtime" --sessions "$1" \
        --seconds "${4:-$SECONDS_}" --period "$PERIOD" --clip tests/data/query_to_draw.wav --clip tests/data/query_to_cars.wav \
        --traces "$2" --out "$3" --note "sglang_omni_commit=$COMMIT" --note "model_revision=$REVISION" \
        --note "config=$config" --note "max_sessions=$max" --note "launch=$launch"
}

IFS=/ read -ra servers <<< "$PLAN"
for server in "${servers[@]}"; do
    config=${server%%@*} max=${server#*@}; max=${max%%:*}
    added=$(flags "$config" "$max") || { echo "== no config $config"; continue; }
    out=$OUT/$config work=$WORK/$config-m$max
    mkdir -p "$out" "$work"
    cp "$WORK/env.json" "$out/env.json"
    launch="python -m sglang_omni.cli serve --model-path $weights --variant session --enable-realtime --max_sessions $max $added --port $PORT"
    echo "== $launch"
    sgl-omni config resolve --model-path "$weights" --variant session --max_sessions "$max" $added > "$out/config-m$max.yaml" 2> "$work/resolve.log"
    SECONDS=0
    setsid $launch > "$work/server.log" 2>&1 &
    pid=$!
    if ! up $pid; then
        echo "== the $config server with max_sessions $max did not come up after ${SECONDS}s; the end of its log:"
        tail -40 "$work/server.log"
        grep -m5 -n -i "error\|out of memory\|Traceback" "$work/server.log"
        kill -TERM -- -$pid 2> /dev/null; sleep 10; kill -KILL -- -$pid 2> /dev/null; sleep 30
        continue
    fi
    echo "== up after ${SECONDS}s"
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
    # A fresh server pays for its first calls: one unscored level at its widest first, as its own benchmark does.
    calls "$max" "$work/warm" "$work/warm.json" 30
    IFS=- read -ra levels <<< "${server#*:}"
    for n in "${levels[@]}"; do
        # A level asked again is a run of its own beside the first (-r2, -r3, ...), never written over it.
        run=m$max-n$n k=1
        while [ -f "$out/$run.json" ]; do k=$((k + 1)); run=m$max-n$n-r$k; done
        calls "$n" "$work/${run#m$max-}" "$out/$run.json"
        kill -0 $pid 2> /dev/null || { echo "== the server died at $n calls"; tail -30 "$work/server.log"; break; }
        [ -f "$out/$run.json" ] || { echo "== no result at $n calls"; break; }
        python -c "import json, sys; sys.exit(json.load(open(sys.argv[1]))['units']['late_fraction'] > 0.25)" "$out/$run.json" \
            || { echo "== a quarter of the units late at $n calls: no further"; break; }
        sleep 5
    done
    # Where a unit's time went, stage by stage: levels given again with the server's own recorder on, after the
    # plain ones and read apart from them (the recorder is not free).
    IFS=- read -ra levels <<< "${ATTRIBUTE:-}"
    for n in "${levels[@]}"; do
        [ "$n" -le "$max" ] && kill -0 $pid 2> /dev/null || continue
        curl -s -X POST "http://127.0.0.1:$PORT/start_request_profile" -H 'Content-Type: application/json' \
            -d "{\"run_id\":\"m$max-n$n\",\"event_dir\":\"$work/events-n$n\",\"event_buffer_capacity\":400000}"; echo
        calls "$n" "$work/n$n-attributed" "$out/m$max-n$n.attributed.json"
        curl -s -X POST "http://127.0.0.1:$PORT/stop_request_profile" -H 'Content-Type: application/json' -d '{}'; echo
        sleep 15
        python -c "
import json, sys
from sglang_omni.profiler.duplex_metrics import build_duplex_session_metrics
json.dump(build_duplex_session_metrics(sys.argv[1])['summary'], open(sys.argv[2], 'w'), indent=1)" \
            "$work/events-n$n" "$out/m$max-n$n.stages.json" || echo "== no stage report at $n"
    done
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
    kill -TERM -- -$pid 2> /dev/null
    for _ in $(seq 1 30); do kill -0 $pid 2> /dev/null || break; sleep 2; done
    kill -KILL -- -$pid 2> /dev/null
    sleep 30   # its stages' ports are the next server's too
done
echo "== done"
