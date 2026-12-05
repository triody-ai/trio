#!/bin/bash
#PBS -P CFP05-CF-183
#PBS -N goodcall
#PBS -j oe
#PBS -o /scratch/kyriecai/jobs/
#PBS -l select=1:ngpus=1:gpu_model=H200
#PBS -l walltime=04:00:00
# Good calls (plan/GOODCALL.md): each server of PLAN under Poisson loads, driven by one caller
# (python/trio_engine/bench/caller.py) and read by one reader (goodcall.py), on one H200.
#
#   scripts/hpc_goodcall.sh submit 'PLAN' [qsub options]
#
# PLAN is servers and the loads each is driven at: `system@config:L-L-L/system@config:L`, e.g.
# `trio@pp:32-64-96/vllm-omni@cc2:16-32`.  Systems and their configurations (`start` below):
#   trio@pp         PersonaPlex on `trio serve`, every call keeping 3000 frames (vLLM-Omni's ring)
#   trio@moshi      kyutai's Moshi (moshiko) on `trio serve`, every call keeping its 3000 frames, told nothing
#   kyutai@pytorch    the same checkpoint on kyutai's own server (`python -m moshi.server`, moshi 0.2.13): a call at
#                     a time, so only its floor (load 0) is run
#   vllm-omni@<yaml>  PersonaPlex on vLLM-Omni e9f3873 with the deploy $GATHER/<yaml>.yaml
#   trio@hibiki     Hibiki-Zero on `trio serve`, its own window (3000 frames), callers speaking French, 256 slots:
#                     a call's 0.34 GB of KV leaves the door to time, not memory
#   trio@minicpm-o  MiniCPM-o 4.5 on `trio serve`, 3200 positions a call, the flow at 5 Euler steps, 160 slots
#   trio@minicpm-o96   the same with SGLang-Omni's 96 slots: the ear's and the flow's buffers are made a slot

#   trio@minicpm-o  MiniCPM-o 4.5 on `trio serve`, 3200 positions a call, the flow at 5 Euler steps, 160 slots
#   trio@minicpm-o96   the same with SGLang-Omni's 96 slots: the ear's and the flow's buffers are made a slot
#   trio@realtime-venus  Realtime-Venus-Omni, MiniCPM-o 4.5 trained to hand tasks off, served as trio@minicpm-o
#                     (realtime-venus96: at 96 slots); its calls are asked tasks and tell it no results

#   trio@minicpm-o  MiniCPM-o 4.5 on `trio serve`, 3200 positions a call, the flow at 5 Euler steps, 160 slots
#   trio@minicpm-o96   the same with SGLang-Omni's 96 slots: the ear's and the flow's buffers are made a slot
#   trio@realtime-venus  Realtime-Venus-Omni, MiniCPM-o 4.5 trained to hand tasks off, served as trio@minicpm-o
#                     (realtime-venus96: at 96 slots); with TASK=s, each task a call is asked is done in s seconds
#                     and its result given back, and the reader times the loop round
#   trio@realtime-venus-camera   the same, every call's camera on: a picture of the checkpoint's a second
#   trio@realtime-venus-audio    Realtime-Venus-Audio, the same without the eye
#   sglang-omni@half  MiniCPM-o 4.5 on SGLang-Omni ae65c7c, `half` at 96 slots (scripts/hpc_sglang_omni_minicpm.sh)
#   sglang-omni@venus Realtime-Venus-Omni on SGLang-Omni ae65c7c, which serves it as MiniCPM-o, as `half`
#   vendor@realtime-venus<K>  K of Realtime-Venus's own model servers (its demo's, a call each, memory on) behind
#                     one door (scripts/realtime_venus_vendor_line.py): the vendor's loop on one card
# A load of 0 is the model's floor: SERIAL calls one at a time.
#
# What runs is a commit, never a working tree: `submit` refuses a tree with changes to what a job runs, and
# exports HEAD (`git archive`) to a directory of the job's own, which is built there.  Every run says its commit.
# Each server, once up: the caller against a fake server of known latency at the plan's largest load, which
# must read that latency and keep time (else the job stops: what it measured would be itself); two warm-up
# loads; then its loads in order.  A run is RAW/<system>/<config>/<commit>/load<L>-s<seed>, never written over:
# a job resumes its commit's runs and never takes another commit's for its own.
# SEEDS=1-2-3 drives each load once a seed; SHORT=1 is a smoke test (calls of seconds, OUT and RAW's smoke/);
# JOURNAL=1 keeps trio's journal of each run beside it (what every step took: OUT and RAW's probe/).
set -uo pipefail
S=/scratch/kyriecai
if [ "${1:-}" = submit ]; then
    here=$(cd "$(dirname "$0")/.." && pwd)
    dirty=$(git -C "$here" status --porcelain -- python core scripts Cargo.toml Cargo.lock pyproject.toml)
    [ -z "$dirty" ] || { echo "uncommitted changes to what a job runs; commit them first:"; echo "$dirty"; exit 1; }
    rev=$(git -C "$here" rev-parse --short HEAD)
    snap=$S/goodcall/snap/$rev-$(date +%m%d-%H%M%S)-$$
    mkdir -p "$snap" && git -C "$here" archive HEAD | tar -x -C "$snap" || exit 1
    plan=$2
    shift 2
    qsub "$@" -v "SNAP=$snap,REV=$rev,PLAN=$plan,SEEDS=${SEEDS:-1},SHORT=${SHORT:-},OUT=${OUT:-$here/bench/results/goodcall},RAW=${RAW:-/scratch/Projects/CFP-05/CFP05-SF-183/kyriecai/goodcall-raw},WINDOW=${WINDOW:-300},SERIAL=${SERIAL:-12},JOURNAL=${JOURNAL:-},TASK=${TASK:-}" "$snap/scripts/hpc_goodcall.sh"
    echo "snapshot $snap ($rev)"
    exit
fi
SNAP=${SNAP:?submit through \`$0 submit\`}
cd "$SNAP" || exit 9
JOB=${PBS_JOBID:-local-$$}
[ -n "${SHORT:-}" ] && OUT=$OUT/smoke RAW=$RAW/smoke WINDOW=60 SERIAL=3  # its tables and runs never pass for real ones
[ -n "${JOURNAL:-}" ] && OUT=$OUT/probe RAW=$RAW/probe  # a journal costs the engine a little: nor do these
mkdir -p "$OUT" "$RAW/logs" "$S/tmp"
LOG=$OUT/progress.log
say() { echo "$(date +%T) [$JOB] $*" | tee -a "$LOG"; }
CALLER=$S/venvs/caller/bin/python
IMG=/app1/common/singularity-img/hopper/pytorch/pytorch_2.8.0_cuda_13.0.sif
OSDI=$S/osdi27 GATHER=$S/osdi27/gather
CS_ENV=$OSDI/cs-venv VO_ENV=$OSDI/vo-venv
SG_SRC=$S/src/sglang-omni SG_VENV=$S/venvs/sglang-omni
RV_SRC=$S/rv-src/repo  # Realtime-Venus at e53ae8d: its demo's model server
MINICPM=$S/hf/hub/models--openbmb--MiniCPM-o-4_5/snapshots/fb09628e98b1f55d8d5b863e0eccfcdd11bff499
MOSHI=${MOSHI:-kyutai/moshiko-pytorch-bf16}

VENUS=$S/hf/hub/models--inclusionAI--Realtime-Venus/snapshots/a1d95d3ac61416c8db34736b152241396850a6ed/Realtime-Venus-Omni
export HF_HOME=$S/hf HF_HUB_OFFLINE=1 TMPDIR=$S/tmp XDG_CACHE_HOME=$S/.cache TRITON_CACHE_DIR=$S/.cache/triton
export TORCH_HOME=$S/.cache/torch OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH=$SNAP/python
source /etc/profile.d/modules.sh 2>/dev/null
module load singularity 2>/dev/null
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
NODE=$(hostname -s)
port() { "$CALLER" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
say "on $NODE ($GPU), commit $REV, plan $PLAN"

# The core, built once for the snapshot: on the host for the host's servers, in the container for the container's
# (the two link different Pythons' and CUDAs' libraries; each is built where it runs).
built_host=0 built_box=0
build_host() {
    [ $built_host = 1 ] && return 0
    (export PATH=$S/.cargo/bin:$PATH CARGO_TARGET_DIR=$SNAP/.target-host
     cargo build -q --release -p trio-core --features python && mkdir -p "$SNAP/host" \
         && cp "$CARGO_TARGET_DIR/release/libtrio_core.so" "$SNAP/host/_core.abi3.so") > "$RAW/logs/build-$JOB-host.log" 2>&1 \
        || { say "trio: host build FAILED"; return 1; }
    built_host=1
}
build_box() {
    [ $built_box = 1 ] && return 0
    singularity exec -e --env CARGO_HOME=$S/.cargo,RUSTUP_HOME=$S/.rustup,CARGO_TARGET_DIR=$SNAP/.target-box "$IMG" \
        bash -c "cd $SNAP && $S/.cargo/bin/cargo build -q --release -p trio-core --features python \
                 && mkdir -p $SNAP/box && cp $SNAP/.target-box/release/libtrio_core.so $SNAP/box/_core.abi3.so" \
        > "$RAW/logs/build-$JOB-box.log" 2>&1 || { say "trio: container build FAILED"; return 1; }
    built_box=1
}
use_core() { cp "$SNAP/$1/_core.abi3.so" "$SNAP/python/trio_engine/_core.abi3.so"; }

# start system config: a server of its own process group on a port of its own; sets PID URL WIRE CLIP LONGEST
start() {
    local p; p=$(port)
    LOGF=$RAW/logs/server-$JOB-$1-$2.log
    WAY=/v1/realtime UP='2*'
    case $1@$2 in
    trio@pp)
        build_host && use_core host || return 1
        "$CS_ENV/bin/python" -c "import trio_engine; assert trio_engine.__file__.startswith('$SNAP'), trio_engine.__file__" \
            || { say "trio: not the snapshot's"; return 1; }
        WIRE=trio CLIP=$S/goodcall/mic24k-240.wav LONGEST=180 MEDIAN=45 WARM=120
        local m; m=$("$CS_ENV/bin/python" -c "from huggingface_hub import snapshot_download as s; print(s('nvidia/personaplex-7b-v1', local_files_only=True))")
        env ${JOURNAL:+TRIO_JOURNAL=1} setsid "$CS_ENV/bin/trio" serve "$m" --host 127.0.0.1 --port "$p" --sessions 192 \
            --context 3000 --max-session-seconds 210 --gpu-memory-utilization 0.87 > "$LOGF" 2>&1 &
        PID=$! READY=http://127.0.0.1:$p/ready ;;
    trio@hibiki)
        build_host && use_core host || return 1
        "$CS_ENV/bin/python" -c "import trio_engine; assert trio_engine.__file__.startswith('$SNAP'), trio_engine.__file__" \
            || { say "trio: not the snapshot's"; return 1; }
        WIRE=trio CLIP=$S/goodcall/fr24k-240.wav LONGEST=180 MEDIAN=45 WARM=120
        local m; m=$("$CS_ENV/bin/python" -c "from huggingface_hub import snapshot_download as s; print(s('kyutai/hibiki-zero-3b-pytorch-bf16', local_files_only=True))")
        env ${JOURNAL:+TRIO_JOURNAL=1} setsid "$CS_ENV/bin/trio" serve "$m" --host 127.0.0.1 --port "$p" --sessions 256 \
            --max-session-seconds 210 --gpu-memory-utilization 0.87 > "$LOGF" 2>&1 &
        PID=$! READY=http://127.0.0.1:$p/ready ;;
    trio@moshi)
        build_host && use_core host || return 1
        "$CS_ENV/bin/python" -c "import trio_engine; assert trio_engine.__file__.startswith('$SNAP'), trio_engine.__file__" \
            || { say "trio: not the snapshot's"; return 1; }
        WIRE=trio-moshi CLIP=$S/goodcall/mic24k-240.wav LONGEST=180 MEDIAN=45 WARM=120
        local m; m=$("$CS_ENV/bin/python" -c "from huggingface_hub import snapshot_download as s; print(s('$MOSHI', local_files_only=True))")
        env ${JOURNAL:+TRIO_JOURNAL=1} setsid "$CS_ENV/bin/trio" serve "$m" --host 127.0.0.1 --port "$p" --sessions 192 \
            --context 3000 --max-session-seconds 210 --gpu-memory-utilization 0.87 > "$LOGF" 2>&1 &
        PID=$! READY=http://127.0.0.1:$p/ready ;;
    kyutai@pytorch)
        # Its one route is the call's: a plain GET of it is answered 4xx once the server is up.
        WIRE=kyutai CLIP=$S/goodcall/mic24k-240.wav LONGEST=180 MEDIAN=45 WARM=120 WAY=/api/chat UP='[24]*'
        setsid "$CS_ENV/bin/python" -m moshi.server --hf-repo "$MOSHI" --host 127.0.0.1 --port "$p" --static none \
            > "$LOGF" 2>&1 &
        PID=$! READY=http://127.0.0.1:$p/api/chat ;;
    vllm-omni@*)
        [ -f "$GATHER/$2.yaml" ] || { say "no deploy $GATHER/$2.yaml"; return 1; }
        WIRE=vllm-omni CLIP=$S/goodcall/mic24k-240.wav LONGEST=180 MEDIAN=45 WARM=120
        cp "$GATHER/$2.yaml" "$OUT/deploy-$JOB-$2.yaml"
        PATH="$VO_ENV/bin:$PATH" setsid "$VO_ENV/bin/python" -m vllm_omni.entrypoints.cli.main serve \
            nvidia/personaplex-7b-v1 --omni --host 127.0.0.1 --port "$p" --deploy-config "$GATHER/$2.yaml" > "$LOGF" 2>&1 &
        PID=$! READY=http://127.0.0.1:$p/health ;;
    trio@minicpm-o*)
        local slots=${2#minicpm-o}; slots=${slots:-160}

    trio@minicpm-o*|trio@realtime-venus*)
        local slots=${2#minicpm-o} model=$MINICPM
        CAMERA=
        case $2 in
            realtime-venus-audio*) slots=${2#realtime-venus-audio} model=$VENUS/Realtime-Venus-Audio ;;
            realtime-venus-camera*) slots=${2#realtime-venus-camera} model=$VENUS/Realtime-Venus-Omni
                CAMERA=$MINICPM/assets/fossil.png ;;  # Realtime-Venus has no picture of its own
            realtime-venus*) slots=${2#realtime-venus} model=$VENUS/Realtime-Venus-Omni ;;
        esac
        slots=${slots:-160}
        build_box && use_core box || return 1
        WIRE=trio-minicpm-o CLIP=$S/goodcall/mic16k-90.wav LONGEST=90 MEDIAN=45 WARM=90
        setsid singularity exec -e --nv \
            --env HF_HOME=$HF_HOME,HF_HUB_OFFLINE=1,TMPDIR=$TMPDIR,XDG_CACHE_HOME=$XDG_CACHE_HOME,TORCH_HOME=$TORCH_HOME \
            --env TRITON_CACHE_DIR=$TRITON_CACHE_DIR,TRITON_LIBCUDA_PATH=/.singularity.d/libs,PYTHONPATH=$SNAP/python \
            ${JOURNAL:+--env TRIO_JOURNAL=1} \
            "$IMG" bash -c "unset \$(env | grep -o '^TRITON_[A-Z_]*PATH' | grep -v LIBCUDA); . $S/venvs/cesium/bin/activate
                exec python -c 'import sys; from trio_engine import cli; cli.main(sys.argv[1:])' serve $MINICPM \

                exec python -c 'import sys; from trio_engine import cli; cli.main(sys.argv[1:])' serve $model \
                --host 127.0.0.1 --port $p --sessions $slots --context 3200 --flow-steps 5 --max-session-seconds 120 \
                --memory 0.9" > "$LOGF" 2>&1 &
        PID=$! READY=http://127.0.0.1:$p/ready ;;
    vendor@realtime-venus*)  # K of the vendor's own model servers, a call each, behind one door
        local k=${2#realtime-venus} ports=() v
        k=${k:-4}
        WIRE=cesium-minicpm-o CLIP=$S/goodcall/mic16k-90.wav LONGEST=90 MEDIAN=45 WARM=90
        for _ in $(seq 1 "$k"); do ports+=("$(port)"); done
        setsid singularity exec -e --nv \
            --env HF_HOME=$HF_HOME,HF_HUB_OFFLINE=1,TMPDIR=$TMPDIR,XDG_CACHE_HOME=$XDG_CACHE_HOME,TORCH_HOME=$TORCH_HOME \
            --env TRITON_CACHE_DIR=$TRITON_CACHE_DIR,TRITON_LIBCUDA_PATH=/.singularity.d/libs \
            "$IMG" bash -c "unset \$(env | grep -o '^TRITON_[A-Z_]*PATH' | grep -v LIBCUDA)
                cd $RV_SRC
                # The vendor's servers in the vendor's environment, the image's torch and the flash-attn built for
                # it; the door, which only relays, in trio's.
                for v in ${ports[*]}; do
                    PYTHONPATH=$RV_SRC:$S/venvs/vendor-extra $S/venvs/minicpmo/bin/python -m demos.model.server \\
                        --model-path $VENUS/Realtime-Venus-Omni --model-type omni --port \$v &
                done
                for v in ${ports[*]}; do
                    until curl -sf http://127.0.0.1:\$v/healthz > /dev/null; do sleep 5; done
                done
                exec $S/venvs/cesium/bin/python $SNAP/scripts/realtime_venus_vendor_line.py --port $p ${ports[*]/#/--vendor }" > "$LOGF" 2>&1 &
        PID=$! READY=http://127.0.0.1:$p/ready ;;
    sglang-omni@half|sglang-omni@venus)
        local weights=$MINICPM
        [ "$2" = venus ] && weights=$VENUS/Realtime-Venus-Omni
        WIRE=sglang-omni CLIP=$S/goodcall/mic16k-90.wav LONGEST=90 MEDIAN=45 WARM=90
        local kv=$((96 * 3200 * 147456)) perception=$((96 * 268435456))
        local flags="--thinker.engine.kv_cache_bytes $kv --perception.gpu_memory_fraction null --perception.total_reserve_bytes $perception"
        flags="$flags --talker.engine.max_total_tokens 131072 --talker.gpu_memory_fraction 0.10"
        flags="$flags --thinker.engine.enable_torch_compile true --talker.engine.enable_torch_compile true"
        flags="$flags --speech.enable_dit_torch_compile true --window.sliding_window_mode off --speech.dtype bfloat16"
        local tmp=$S/tmp/sglang-$JOB; mkdir -p "$tmp"
        setsid singularity exec -e --nv \
            --env HF_HOME=$HF_HOME,HF_HUB_OFFLINE=1,TMPDIR=$tmp,XDG_CACHE_HOME=$XDG_CACHE_HOME,TORCH_HOME=$TORCH_HOME \
            --env TRITON_CACHE_DIR=$TRITON_CACHE_DIR,TRITON_LIBCUDA_PATH=/.singularity.d/libs,FLASHINFER_WORKSPACE_BASE=$XDG_CACHE_HOME \
            --env SGLANG_OMNI_STARTUP_TIMEOUT=1800 \
            "$IMG" bash -c "unset \$(env | grep -o '^TRITON_[A-Z_]*PATH' | grep -v LIBCUDA) MASTER_PORT MASTER_ADDR
                export LD_LIBRARY_PATH=$SG_VENV/ffmpeg-libs:$SG_VENV/lib/python3.12/site-packages/av.libs:\${LD_LIBRARY_PATH:-}
                . $SG_VENV/bin/activate; cd $SG_SRC
                exec python -m sglang_omni.cli serve --model-path $weights --variant session --enable-realtime \
                --max_sessions 96 $flags --port $p" > "$LOGF" 2>&1 &
        PID=$! READY=http://127.0.0.1:$p/v1/realtime/capabilities ;;
    *) say "no system $1@$2"; return 1 ;;
    esac
    URL=ws://127.0.0.1:$p$WAY HTTP=http://127.0.0.1:$p

    echo $PID > "$SERVING"
    URL=ws://127.0.0.1:$p/v1/realtime HTTP=http://127.0.0.1:$p
    for _ in $(seq 1 360); do
        # shellcheck disable=SC2254  # UP is a pattern: what the server answers once it is up
        case $(curl -s -o /dev/null -w '%{http_code}' "$READY" 2> /dev/null) in $UP) say "$1@$2: up on $p"; return 0 ;; esac
        kill -0 $PID 2> /dev/null || break
        sleep 5
    done
    say "$1@$2: did not come up; the end of its log:"; tail -20 "$LOGF" | tee -a "$LOG"
    stop
    return 1
}
quit() {  # a server's own process group, and nobody else's
    # The server first, which singularity hands the signal to: the group holds the mount of the image it runs
    # from too, and a server still ending (its atexit reads the image) when that went died of a bus error.
    kill -TERM $1 2> /dev/null
    for _ in $(seq 1 30); do kill -0 $1 2> /dev/null || break; sleep 2; done
    kill -TERM -- -$1 2> /dev/null
    sleep 2
    kill -KILL -- -$1 2> /dev/null
}
stop() {
    quit $PID
    : > "$SERVING"
    sleep 20  # its ports and its memory back
}
# A server is a session of its own, which what ends this script (a cancel, the walltime) does not reach: a keeper,
# a session of its own too, ends the one serving, if one is, once the script is gone.
SERVING=$S/tmp/serving-$JOB
: > "$SERVING"
export -f quit
setsid bash -c "while kill -0 $$ 2> /dev/null; do sleep 5; done
    serving=\$(cat $SERVING 2> /dev/null)
    [ -n \"\$serving\" ] && quit \$serving
    rm -f $SERVING" < /dev/null > /dev/null 2>&1 &

table() {  # load seed: the table every system of the line is driven by, made once, named by all it is made of
    local t
    if [ "$1" = 0 ]; then
        t=$OUT/tables/$WIRE_LINE-serial$SERIAL-$((LONGEST / 3))s.json
    else
        t=$OUT/tables/$WIRE_LINE-load$1-s$2-w$WARM-$WINDOW-m$MEDIAN-$LONGEST.json
    fi
    mkdir -p "$OUT/tables"
    if [ ! -f "$t" ]; then  # two jobs may make it at once: each its own, and the same, moved into place whole
        if [ "$1" = 0 ]; then
            "$CALLER" -m trio_engine.bench.arrivals --serial "$SERIAL" --seconds "$((LONGEST / 3))" > "$t.$JOB"
        else
            "$CALLER" -m trio_engine.bench.arrivals --load "$1" --seed "$2" --warm "$WARM" --window "$WINDOW" \
                --median "$MEDIAN" --longest "$LONGEST" > "$t.$JOB"
        fi && mv "$t.$JOB" "$t" || { rm -f "$t.$JOB"; return 1; }
    fi
    echo "$t"
}

drive() {  # system config load seed: one run
    local d=$RAW/$1/$2/$REV/load$3-s$4 t; t=$(table "$3" "$4") || { say "no table for load $3"; return 1; }
    [ -f "$d/run.json" ] && { say "$1@$2 load $3 seed $4: kept"; return 0; }
    mkdir -p "${d%/*}"
    # One job a run: the lock is the job's, and one whose job is gone is taken over.
    if ! mkdir "$d.lock" 2> /dev/null; then
        local owner; owner=$(cat "$d.lock/job" 2> /dev/null)
        if [ -n "$owner" ] && qstat "$owner" > /dev/null 2>&1; then say "$1@$2 load $3 seed $4: job $owner has it"; return 0; fi
    fi
    echo "$JOB" > "$d.lock/job"
    [ -d "$d" ] && { say "$1@$2 load $3 seed $4: a stopped run, driven again"; rm -rf "$d"; }
    say "$1@$2 load $3 seed $4"
    local journal=; [ -n "${JOURNAL:-}" ] && [ "$1" = trio ] && journal=1
    [ -n "$journal" ] && curl -sf "$HTTP/journal" > /dev/null  # a fresh page from here
    "$CALLER" -m trio_engine.bench.caller --wire "$WIRE" --url "$URL" --table "$t" --clip "$CLIP" --out "$d" \
        ${VOICE+--voice "$VOICE"} ${PERSONA+--persona "$PERSONA"} \

    "$CALLER" -m trio_engine.bench.caller --wire "$WIRE" --url "$URL" --table "$t" --clip "$CLIP" --out "$d" \
        ${VOICE:+--voice "$VOICE"} ${PERSONA+--persona "$PERSONA"} ${TASK:+--task "$TASK"} \

    "$CALLER" -m trio_engine.bench.caller --wire "$WIRE" --url "$URL" --table "$t" --clip "$CLIP" --out "$d" \
        ${VOICE:+--voice "$VOICE"} ${PERSONA+--persona "$PERSONA"} ${TASK:+--task "$TASK"} ${CAMERA:+--camera "$CAMERA"} \
        --note system=$1 --note config=$2 --note commit=$REV --note job=$JOB --note node=$NODE --note "gpu=$GPU" \
        > "$d.caller.log" 2>&1 || { say "  the caller failed; the end of its log:"; tail -5 "$d.caller.log" | tee -a "$LOG"; }
    [ -n "$journal" ] && { curl -sf "$HTTP/journal?save=$d/journal" > "$d/journal.json" || say "  no journal"; }
    gzip -q "$d"/calls-*.jsonl 2> /dev/null
    local line; line=$("$CALLER" -m trio_engine.bench.goodcall "$d" 2>&1 | head -1)
    say "  $line"
    rm -rf "$d.lock"
    kill -0 $PID 2> /dev/null || { say "$1@$2: the server died; the end of its log:"; tail -20 "$LOGF" | tee -a "$LOG"; return 1; }
}

check() {  # load: the caller against a fake server of 20 ms, its calls short, at the plan's largest load
    local p d=$RAW/caller-check/$JOB-$WIRE-$1-$(date +%s)  # a pool's worker is one PBS job for many runs
    p=$(port)
    mkdir -p "$RAW/caller-check"
    "$CALLER" -m trio_engine.bench.fake --wire "$WIRE" --port "$p" --delay-ms 20 > /dev/null 2>&1 &
    local fake=$!
    sleep 2
    "$CALLER" -m trio_engine.bench.arrivals --load "$1" --warm 30 --window 30 --median 20 --shortest 10 --longest 30 \
        > "$d.table.json"
    "$CALLER" -m trio_engine.bench.caller --wire "$WIRE" --url "ws://127.0.0.1:$p/v1/realtime" --table "$d.table.json" \
        --clip "$CLIP" --out "$d" --note system=fake > "$d.caller.log" 2>&1
    kill $fake
    "$CALLER" - "$d" <<'PY'
import sys
from pathlib import Path
from trio_engine.bench import goodcall
r = goodcall.read_run(Path(sys.argv[1]))
inn = [c for c in r["calls"] if c["in"]]
p50 = sorted(c["p50"] for c in inn)
ok = r["caller"]["ok"] and r["missing"] == 0 and inn and all(c["whole"] for c in inn) and 0.019 <= p50[len(p50) // 2] <= 0.024
print(f"caller check: {len(inn)} calls, peak {r['meta']['peak']}, median p50 {1e3 * p50[len(p50) // 2]:.1f} ms of 20, "
      f"caller p99 {r['caller']['p99_ms']} ms, p99.9 {r['caller']['p999_ms']} ms, loop p99 {r['caller']['loop_p99_ms']} ms: {'ok' if ok else 'FAILED'}")
sys.exit(0 if ok else 1)
PY
}

IFS=/ read -ra servers <<< "$PLAN"
for server in "${servers[@]}"; do
    system=${server%%@*} rest=${server#*@}
    config=${rest%%:*} loads=${rest#*:}
    case $system@$config in *@minicpm-o*|*@realtime-venus*|sglang-omni@*) WIRE_LINE=b ;; *) WIRE_LINE=a ;; esac
    unset VOICE PERSONA CAMERA  # line A: the caller's, vLLM-Omni's driver's own (NATF2, its persona)
    [ $WIRE_LINE = b ] && VOICE=HT_ref_audio PERSONA=""  # line B: the model's own instructions; SGLang-Omni names none
    case $system@$config in trio@moshi|kyutai@*) VOICE="" PERSONA="" ;; esac  # Moshi is told nothing
    start "$system" "$config" || continue
    [ -n "${SHORT:-}" ] && WARM=20 MEDIAN=15 LONGEST=40  # a smoke test: the same path, minutes not hours
    top=$(tr - '\n' <<< "$loads" | sort -n | tail -1)
    [ "$top" -gt 0 ] || top=8
    # The node is shared, and its neighbours can hold the caller up for a while: each run is read only if its
    # caller kept time, so a check that failed is asked again before the node is given up.
    for attempt in 1 2 3; do
        out=$(check "$top" 2>&1) && break
        say "$out"
    done
    [[ $out == *": ok" ]] || { say "the caller does not keep time here: no runs"; stop; exit 3; }
    say "$out"
    # Warm-up, unread: every kernel compiled, and a door's cost model fitted to a load like the ones to come.
    "$CALLER" -m trio_engine.bench.arrivals --load 32 --seed 99 --warm 0 --window 40 --median 20 --shortest 10 --longest 30 \
        > "$RAW/warm-$JOB.json"
    "$CALLER" -m trio_engine.bench.caller --wire "$WIRE" --url "$URL" --table "$RAW/warm-$JOB.json" --clip "$CLIP" \
        --out "$RAW/warm/$JOB-$system-$config-$(date +%s)" ${VOICE+--voice "$VOICE"} ${PERSONA+--persona "$PERSONA"} \

    "$CALLER" -m trio_engine.bench.caller --wire "$WIRE" --url "$URL" --table "$RAW/warm-$JOB.json" --clip "$CLIP" \
        --out "$RAW/warm/$JOB-$system-$config-$(date +%s)" ${VOICE:+--voice "$VOICE"} ${PERSONA+--persona "$PERSONA"} \
        ${TASK:+--task "$TASK"} ${CAMERA:+--camera "$CAMERA"} \
        > "$RAW/logs/warm-$JOB-$system-$config.log" 2>&1 || say "$system@$config: the warm-up's caller failed (logs/warm-*)"
    for load in ${loads//-/ }; do
        for seed in ${SEEDS//-/ }; do
            [ "$load" = 0 ] && [ "$seed" != "${SEEDS%%-*}" ] && continue
            drive "$system" "$config" "$load" "$seed" || break 2
            sleep 10
        done
    done
    stop
done
say "done"
