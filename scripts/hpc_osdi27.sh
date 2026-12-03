#!/bin/bash
#PBS -P CFP05-CF-183
#PBS -N osdi27
#PBS -j oe
#PBS -o /scratch/kyriecai/jobs/
#PBS -l select=1:ngpus=1:gpu_model=H200
#PBS -l walltime=02:00:00
# The OSDI '27 evaluation of PersonaPlex (plan/OSDI27-EVAL.md, line A), on NUS Hopper, a level at a time.
#
#   scripts/hpc_osdi27.sh submit "l2long l3" [qsub args...]    # a copy of the tree now, and the job run on it
#
# A job runs on a copy (snapshot) of the tree: its core is built into the copy and put first on PYTHONPATH, so
# that a job submitted later, or the tree changing, is not what a running server is made of.  Results go to the
# repository the copy was made from (OUT).
#
# The environments are scripts/pod_personaplex_vs_vllm_omni.sh's, made once on the login node under $WORK
# (vLLM-Omni at the head of #8329 and its lock, cesium by bench/results/personaplex-vs-vllm-omni/cesium.lock),
# and its helpers are used as they are: the servers are started, stopped and read the same way.  What this adds:
# a run is a directory of its own, `<stage>/<system>/n<N>-r<repeat>`, written once and skipped when there (a job
# that stops is submitted again and goes on); cesium's policy is switched on the running server (`POST /policy`)
# rather than by restarting it; its whole journal is kept (`GET /journal?save=`); and every packet stays on
# scratch ($RAW), out of git, its sha256 in MANIFEST.jsonl.
#
# Stages (STAGES, in order):
#   l0  cesium at 1, 64, 128: the driver's lag, and that 64 holds.  Not held: the job stops (GATE=0 goes on).
#   l1  the headline: cesium 32, 96, 128 x3, 144 x3, 160, and $CS_TOP; `greedy` (no hold) climbed to its knee, the knee and
#       the level past it three times each; vLLM-Omni's tuned deploy 1, 32, 48, 80, 96 and 64, 72 three times.
#   l2long   calls of 200 s, where memory decides: vLLM-Omni 32, 48 and its knee again; cesium asked for 96 with
#            the door owing each call 240 s (200 s, tail, drain), twice.  The packets say what each let in and kept.
#   l2gather vLLM-Omni's batching knobs (P6, $GATHER: one deploy yaml each) at 72 and 88; the best of them at 48,
#            64, 72, 80, 96 and its knee three times.  `gather.txt` names the best.  Under the steady load (real).
#   l3  cesium's mechanism, on one server: a fixed window, the guard, predictions made wrong, frames sent late;
#       calls of 30 s and 5 s of drain, each twice (L3 of the plan).
#   l4  real arrivals ($TABLES, scripts/osdi27_arrivals.py, 5 minutes each): cesium at mean 96, 128, 192;
#       greedy 64, 128; vLLM-Omni's best deploy 48, 64, 96.
#   card the headline on another card: cesium 64, 128, 160, 192, its knee three times; vLLM-Omni 64, 80, 96.
#   real the headline under the load a server sees: N calls of 30 s let in over 10 s, each on a phase of its own
#        (scripts/osdi27_arrivals.py --steady), and read while all N are on the line.  cesium, `greedy` and
#        vLLM-Omni each climbed to the knee, the knee and the level past it three times each.  The l1 cohort,
#        every call on one phase and opened in one tick, is greedy's best case and a burst, not a steady load.
#   phase what holding is for: the same steady load at $PHASE_N calls with every call's phase spread over 0, 10,
#        20, 40 and 80 ms; hold and greedy, twice each.  At 0 the two should be one; the gap as the phases
#        spread is what aligning the stages buys.
#   nodoor the phase stage at $NODOOR_N calls (0, 40, 80 ms) with the door's foresight off (`admit_late`): with
#        it on, the door and not the card is what holds cesium, and it lets greedy in as far as hold.
#   sense the door's cost model made wrong (its predictions scaled by $SENSE_SCALE) at $SENSE_N calls, and frames
#        sent up to $SENSE_JITTER ms late at 160, under the steady load, twice each.
#   vsense vLLM-Omni's frames sent as late as sense sends cesium's, at $VSENSE_N calls, twice each: the same
#        network, read beside cesium's.
set -uo pipefail
S=/scratch/kyriecai
if [ "${1:-}" = submit ]; then
    here=$(cd "$(dirname "$0")/.." && pwd)
    snap=$S/osdi27/snap/a-$(date +%m%d-%H%M%S)
    mkdir -p "$snap" && rsync -a --exclude .claude --exclude '.*_cache' --exclude '*.so' --exclude bench/results "$here/" "$snap/" || exit 1
    mkdir -p "$snap/bench/results" && cp -r "$here/bench/results/personaplex-vs-vllm-omni" "$snap/bench/results/"
    stages=$2
    shift 2
    cd "$snap" && qsub "$@" -v "REPO=$snap,LINE=${LINE:-a},OUT=$here/bench/results/osdi27/${LINE:-a},STAGES=$stages,GATHER=${GATHER:-},GATE=${GATE:-},CALL_S=${CALL_S:-},CS_SESSIONS=${CS_SESSIONS:-},PHASE_N=${PHASE_N:-},NODOOR_N=${NODOOR_N:-},NODOOR=${NODOOR:-},NODOOR_P=${NODOOR_P:-},NODOOR_R=${NODOOR_R:-},REAL=${REAL:-},REAL_HOLD_N=${REAL_HOLD_N:-},REAL_GREEDY_N=${REAL_GREEDY_N:-},ABLATE=${ABLATE:-},ABLATE_N=${ABLATE_N:-},ABLATE_OPEN_N=${ABLATE_OPEN_N:-},SENSE_N=${SENSE_N:-},SENSE_SCALE=${SENSE_SCALE:-},SENSE_JITTER=${SENSE_JITTER:-},VSENSE_N=${VSENSE_N:-},L2LONG_VO_N=${L2LONG_VO_N:-},L2LONG_CS_N=${L2LONG_CS_N:-},L4_VO=${L4_VO:-},CS_MEM=${CS_MEM:-},CALIBRATE=${CALIBRATE:-},SPY=${SPY:-}" scripts/hpc_osdi27.sh
    echo "snapshot $snap"
    exit
fi
REPO=${REPO:-$HOME/code/cesium}
export WORK=${WORK:-$S/osdi27}
cd "$REPO" || exit 9
set --
PER_DRIVER=${PER_DRIVER:-24}  # of twelve cores, 24 calls a driver is the shorter tail at 128 calls: a/l0x-p24, a/l0x-p12
source scripts/pod_personaplex_vs_vllm_omni.sh   # its helpers: up, down, cpu, model; and its paths under $WORK
REPO=${PBS_O_WORKDIR:-$REPO}  # it took its own directory from $0, which under PBS is the spooled copy
# Ports nobody on the node has: a node is shared, and a server of someone else's on 8000 answered our /ready.
free_port() { "$CS_ENV/bin/python" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
CS_PORT=$(free_port) VO_PORT=$(free_port)
# A server any process of ours may trace: a node lets a process trace only its descendants, and the dump of a
# stalled server's native stacks (py-spy, below) is the job's, not the server's parent's.
TRACEABLE=("$CS_ENV/bin/python" -c 'import ctypes, os, sys
ctypes.CDLL(None).prctl(0x59616D61, ctypes.c_ulong(2**64 - 1), 0, 0, 0)  # PR_SET_PTRACER, PR_SET_PTRACER_ANY
os.execv(sys.argv[1], sys.argv[1:])')
[ -f "$REPO/scripts/hpc_osdi27.sh" ] || REPO=$HOME/code/cesium
cd "$REPO" || exit 9
export HF_HOME=$S/hf HF_HUB_OFFLINE=1 TMPDIR=$S/tmp UV_CACHE_DIR=$S/.cache/uv XDG_CACHE_HOME=$S/.cache
# A build directory for each tree: cargo takes a source for unchanged by its time, and a copy keeps the times
# of the tree it was made from, so in a directory the copies shared, one older than the last build ran that
# build's core.
export TRITON_CACHE_DIR=$S/.cache/triton TORCH_HOME=$S/.cache/torch CARGO_TARGET_DIR=$S/target-osdi27/$(basename "$REPO")
export PATH=$S/.cargo/bin:$PATH
STAGES=${STAGES:-l0 l1}
GATE=${GATE:-1}
LINE=${LINE:-a}
OUT=${OUT:-$REPO/bench/results/osdi27/$LINE}
RAW=${RAW:-/scratch/Projects/CFP-05/CFP05-SF-183/kyriecai/osdi27-raw/$LINE}
DRAIN=${DRAIN:-20}
CALIBRATE=${CALIBRATE:-128}  # calls of the unmeasured load each server is given once it is up (`calibrate`)
CLIP=$WORK/clip30.wav FRAMES=1000 PRE=()   # a run's microphone, its frames at most, and the wrapper's own arguments
CS_SESSIONS=${CS_SESSIONS:-192}
PHASE_N=${PHASE_N:-160 224}
NODOOR_N=${NODOOR_N:-192 224 256 288} NODOOR=${NODOOR:-nodoor}  # its levels, and the directory its runs go to
NODOOR_P=${NODOOR_P:-0 40 80} NODOOR_R=${NODOOR_R:-1 2}  # its phases and repeats: a phase never reaches the scheduler (the server keeps one beat), so one does
REAL=${REAL:-real}  # where cesium's runs of `real` go: another directory for a change of cesium, read beside the first
REAL_HOLD_N=${REAL_HOLD_N:-128 192 224 256 288 320} REAL_GREEDY_N=${REAL_GREEDY_N:-64 96 128 160 192 224 256}  # the levels of its two climbs; - skips one
# `ablate`: one mechanism changed at a time on one server, each variant its knee.  A variant is the way frames
# reach the engine (beat: every call's on the one beat; arrival: each as it comes, on its call's own phase), how
# batches go (hold, greedy, fifo: each stepper a queue, window: a fixed 40 ms after a stepper's first step), and
# with -open the door's foresight off.  ABLATE_N: the climb; ABLATE_OPEN_N: the levels of an -open variant, once
# each and twice more (past capacity there is no knee, only what an admitted call goes through).
ABLATE=${ABLATE:-beat-hold beat-greedy beat-fifo arrival-greedy arrival-hold arrival-window beat-hold-open}
ABLATE_N=${ABLATE_N:-96 128 160 192} ABLATE_OPEN_N=${ABLATE_OPEN_N:-192 224}
# `sense`: the door's cost model scaled ($SENSE_SCALE) at $SENSE_N calls, and frames sent up to $SENSE_JITTER ms late at 160
# (- for either: none of those).
L2LONG_CS_N=${L2LONG_CS_N:-96} L4_VO=${L4_VO:-}  # cesium's levels of 200 s calls; L4_VO=- leaves vLLM-Omni out of l4
L2LONG_VO_N=${L2LONG_VO_N:-32 48 64 80}  # vLLM-Omni's levels of 200 s calls, climbed until one does not hold
SENSE_N=${SENSE_N:-160 192} SENSE_SCALE=${SENSE_SCALE:-0.7 1.3} SENSE_JITTER=${SENSE_JITTER:-5 10 20}
VSENSE_N=${VSENSE_N:-64 80}  # vLLM-Omni's levels under jitter: its knee of the steady load, and below it
SPY=${SPY:-}  # seconds of py-spy on cesium's server (each thread, idle or not) from the start of each of its runs; unset, none
RUN=run PHASE=80  # how knee runs a level (`real`: under a steady load), and the phase spread of that load
CS_TOP=${CS_TOP:-176 192}   # past the 160 of an H100: what a bigger card holds, once each
CS_MEM=${CS_MEM:-0.87}
CALL_S=${CALL_S:-60}
VO_YAML=${VO_YAML:-$REPO/bench/results/personaplex-vs-vllm-omni/limits/pace/vllm-omni-deploy.yaml}
JOB=${PBS_JOBID:-local-$$}
mkdir -p "$OUT" "$RAW"
say() { echo "$(date +%T) $*" | tee -a "$OUT/progress.log"; }
CS_COMMIT=$(git rev-parse --short HEAD)$(git diff --quiet -- core python || echo +)
VO_COMMIT=$(git -C "$VO" rev-parse --short HEAD)
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
NODE=$(hostname -s)

environment() {  # what the job ran on, once a job
    local e=$OUT/env/$JOB
    mkdir -p "$e"
    nvidia-smi > "$e/nvidia-smi.txt"
    lscpu > "$e/lscpu.txt"
    "$CS_ENV/bin/python" -m pip freeze > "$e/cesium-freeze.txt" 2>/dev/null || uv pip freeze --python "$CS_ENV/bin/python" > "$e/cesium-freeze.txt"
    uv pip freeze --python "$VO_ENV/bin/python" > "$e/vllm-omni-freeze.txt"
    cp "$0" "$e/job.sh" 2>/dev/null || cp scripts/hpc_osdi27.sh "$e/job.sh"
    { echo "node=$NODE gpu=$GPU cesium=$CS_COMMIT vllm-omni=$VO_COMMIT"
      echo "uclamp=${CLAMP[*]:-refused} OMP_NUM_THREADS=$OMP_NUM_THREADS cpus=$(nproc)"; } > "$e/README.txt"
    sha256sum "$WORK/clip30.wav" > "$e/clip.sha256"
}

build() {  # the Rust core as this tree has it, into this tree, first on the path
    (cd "$REPO" && cargo build -q --release -p cesium-core --features python) || { say "cesium build FAILED"; exit 8; }
    cp "$CARGO_TARGET_DIR/release/libcesium_core.so" "$REPO/python/cesium/_core.abi3.so.new" \
        && mv "$REPO/python/cesium/_core.abi3.so.new" "$REPO/python/cesium/_core.abi3.so" || exit 8
    case $REPO in "$S"/osdi27/snap/*) rm -rf "$CARGO_TARGET_DIR" ;; esac  # a copy is built once
    export PYTHONPATH=$REPO/python
    "$CS_ENV/bin/python" -c "import cesium; assert cesium.__file__.startswith('$REPO'), cesium.__file__" || exit 8
}

# A run: N calls of the driver against the server at $url, written to $OUT/<stage>/<system>/n<N>-r<R>.
run() {  # stage system wire url pid metrics n r
    local stage=$1 system=$2 wire=$3 url=$4 pid=$5 metrics=$6 n=$7 r=$8
    local name=$stage/$system/n$n-r$r d=$OUT/$stage/$system/n$n-r$r raw=$RAW/$stage/$system/n$n-r$r
    if [ -f "$d/summary.json" ]; then say "$name: kept"; return 0; fi
    rm -rf "$raw"; mkdir -p "$d" "$raw"
    say "$name"
    local start; start=$(date +%s)
    case $metrics in *":$CS_PORT/"*) curl -s "http://127.0.0.1:$CS_PORT/journal" > /dev/null ;; esac  # a fresh page, recording
    cpu "$pid" "$raw/cpu-before.json"
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -lms 200 > "$d/gpu.csv" &
    local smi=$!
    curl -s "$metrics" > "$d/metrics-before.txt"
    ( while sleep 1; do echo "$(date +%s.%N)"; curl -s "$metrics"; done ) > "$raw/metrics-1s.txt" 2>/dev/null &
    local scrape=$! spy=
    case $system in cesium*) if [ -n "$SPY" ]; then  # what each thread does in the first $SPY seconds: the calls opening
        "$CS_ENV/bin/py-spy" record --threads --idle -r 250 -d "$SPY" -f speedscope \
            -o "$raw/spy.json" --pid "$(pgrep -s "$pid" -f "bin/cesium serve" | head -1)" > "$raw/spy.log" 2>&1 &
        spy=$!
    fi ;; esac
    "${CLAMP[@]}" "$VO_ENV/bin/python" scripts/personaplex_load.py --driver "$DRIVER" --wire "$wire" \
        --per-driver "$PER_DRIVER" "${PRE[@]}" -- --url "$url" --model "$M" --input-wav "$CLIP" --sessions "$n" \
        --load-frames "$FRAMES" --drain-s "$DRAIN" --output-dir "$raw" --server-hardware "$GPU, NUS Hopper $NODE" \
        --server-revision "$system" > "$raw/driver.json" 2> "$d/driver.err"
    kill $smi $scrape 2>/dev/null
    [ -n "$spy" ] && wait $spy
    case $system in cesium*)  # every call has hung up: one still open is a server that stopped stepping
        local open; open=$(curl -s "$metrics" | awk '/^cesium:sessions /{print int($2)}')
        if [ "${open:-0}" -gt 0 ]; then
            say "$name: $open sessions still open after the drain; the server's stacks are in its log"
            local serve; serve=$(pgrep -s "$pid" -f "bin/cesium serve" | head -1)
            "$CS_ENV/bin/py-spy" dump --native --pid "$serve" > "$d/stacks.txt" 2>&1
            kill -USR1 "$serve"; sleep 2
        fi ;;
    esac
    cpu "$pid" "$raw/cpu-after.json"
    "$CS_ENV/bin/python" - "$raw" "$d" <<'PY'
import json, sys
raw, d = sys.argv[1], sys.argv[2]
a, b = json.load(open(f"{raw}/cpu-before.json")), json.load(open(f"{raw}/cpu-after.json"))
procs = {k: round(v - a["procs"].get(k, 0.0), 2) for k, v in b["procs"].items() if v - a["procs"].get(k, 0.0) >= 0.05}
threads = {k: round(v - a["threads"].get(k, 0.0), 2) for k, v in b["threads"].items() if v - a["threads"].get(k, 0.0) >= 0.5}
json.dump({"procs": procs, "threads": dict(sorted(threads.items(), key=lambda x: -x[1])), "machine_busy_s": round(b["machine_busy_s"] - a["machine_busy_s"], 1),
           "machine_cpus": b["machine_cpus"]}, open(f"{d}/cpu.json", "w"), indent=1)
PY
    curl -s "$metrics" > "$d/metrics.txt"
    local policy=-
    case $metrics in *":$CS_PORT/"*)  # a run of cesium's, whatever the variant is called (`ablate`'s are not cesium-*)
        policy=$(curl -s http://127.0.0.1:$CS_PORT/policy)
        curl -s "http://127.0.0.1:$CS_PORT/journal?save=$raw/run.journal" > "$d/journal.json"
        [ -f "$raw/run.journal" ] && zstd -q --rm -f "$raw/run.journal" 2>/dev/null || gzip -f "$raw/run.journal" 2>/dev/null ;;
    esac
    gzip -f "$raw/metrics-1s.txt"
    "$CS_ENV/bin/python" scripts/osdi27_level.py "$raw" "$d" --n "$n" --note "system=$system" --note "job=$JOB" \
        --note "node=$NODE" --note "gpu=$GPU" > /dev/null
    local held; held=$("$CS_ENV/bin/python" -c "import json;s=json.load(open('$d/summary.json'));print(s['real'],'of',s['n'],'real time;',s['refused'],'refused;',s['stalled'],'stalled; late',s['late_share'],'; lag p99',s['lag_ms']['p99'],'ms')")
    "$CS_ENV/bin/python" - "$OUT/MANIFEST.jsonl" "$name" "$raw" "$start" "$policy" <<PY
import hashlib, json, os, sys, time
out, name, raw, start, policy = sys.argv[1:]
s = json.load(open(os.path.join("$d", "summary.json")))
sha = {f: hashlib.sha256(open(os.path.join(raw, f), "rb").read()).hexdigest() for f in sorted(os.listdir(raw)) if os.path.isfile(os.path.join(raw, f))}
row = {"run": name, "job": "$JOB", "node": "$NODE", "gpu": "$GPU", "cesium": "$CS_COMMIT", "vllm_omni": "$VO_COMMIT",
       "start": int(start), "end": int(time.time()), "policy": json.loads(policy) if policy.startswith("{") else None,
       "held": s["held"], "all": s["all"], "real": s["real"], "n": s["n"], "raw": raw, "sha256": sha}
open(out, "a").write(json.dumps(row) + "\n")
PY
    say "$name: $held"
    sleep 3
}

held() {  # stage system n r: whether that run kept 90 % of its calls in real time
    "$CS_ENV/bin/python" -c "import json,sys;sys.exit(0 if json.load(open('$OUT/$1/$2/n$3-r$4/summary.json'))['held'] else 1)" 2>/dev/null
}

policy() {  # json: cesium's policy from here on
    curl -s -X POST -H 'content-type: application/json' -d "$1" http://127.0.0.1:$CS_PORT/policy
    echo
}

warm() {  # wire url: two calls, so that every kernel a call needs is compiled before one is measured
    "${CLAMP[@]}" "$VO_ENV/bin/python" scripts/personaplex_load.py --driver "$DRIVER" --wire "$1" -- --url "$2" --model "$M" \
        --input-wav "$WORK/clip30.wav" --sessions 2 --load-frames 50 --drain-s 3 \
        --output-dir "$RAW/warm/$1-$(date +%s)" > /dev/null 2>&1
}

calibrate() {  # wire url n: a steady load of n calls, not measured.  A fresh cesium has stepped batches of
               # one or two; its door fits a step's cost to those and refuses the first calls of a load on what it
               # makes of a batch of forty (a/real/cesium/n128-r1: 35 refused in the first 3 s, none after).
               # vLLM-Omni is given the same, at as many calls as it holds.
    [ "$3" -gt 0 ] || return 0
    local t; t=$(steady "$3" 80)
    "${CLAMP[@]}" "$VO_ENV/bin/python" scripts/personaplex_load.py --driver "$DRIVER" --wire "$1" --per-driver "$PER_DRIVER" \
        --arrivals "$t" -- --url "$2" --model "$M" --input-wav "$WORK/clip30.wav" --sessions "$3" \
        --load-frames 1000 --drain-s 5 --output-dir "$RAW/warm/calibrate-$1-$(date +%s)" > /dev/null 2>&1
}

knee() {  # stage system wire url pid metrics level...: climb until a level does not hold, try halfway back, then
          # the highest held and the lowest not held three times each
    local stage=$1 system=$2 wire=$3 url=$4 pid=$5 metrics=$6
    shift 6
    local h=0 f=0 n
    for n in "$@"; do
        $RUN "$stage" "$system" "$wire" "$url" "$pid" "$metrics" "$n" 1
        if held "$stage" "$system" "$n" 1; then h=$n; else f=$n; break; fi
    done
    if [ "$f" -gt 0 ]; then
        local mid=$(( (h + f) / 2 / 8 * 8 ))
        if [ "$mid" -gt "$h" ] && [ "$mid" -lt "$f" ]; then
            $RUN "$stage" "$system" "$wire" "$url" "$pid" "$metrics" "$mid" 1
            if held "$stage" "$system" "$mid" 1; then h=$mid; else f=$mid; fi
        fi
    fi
    for n in $h $f; do
        [ "$n" -gt 0 ] || continue
        for r in 2 3; do $RUN "$stage" "$system" "$wire" "$url" "$pid" "$metrics" "$n" $r; done
    done
    echo "$h $f" > "$OUT/$stage/$system/knee.txt"
}

cesium_up() {  # sessions memory call-seconds
    say "cesium: starting, --sessions $1 --gpu-memory-utilization $2 --max-session-seconds $3"
    CESIUM_JOURNAL=1 setsid "${CLAMP[@]}" "${TRACEABLE[@]}" "$CS_ENV/bin/cesium" serve "$M" --host 127.0.0.1 --port $CS_PORT \
        --sessions "$1" --max-session-seconds "$3" --gpu-memory-utilization "$2" > "$OUT/env/$JOB/cesium-server-$1-$3.log" 2>&1 &
    CS_PID=$!
    up http://127.0.0.1:$CS_PORT/ready $CS_PID "$OUT/env/$JOB/cesium-server-$1-$3.log" || { down $CS_PID; return 1; }
    kill -0 $CS_PID 2>/dev/null || { say "cesium: died after it answered; see its log"; return 1; }
    say "cesium: up"
    warm cesium ws://127.0.0.1:$CS_PORT/v1/realtime || say "cesium: the warm-up calls did not all pass; their kernels are compiled all the same"
    calibrate cesium ws://127.0.0.1:$CS_PORT/v1/realtime "$CALIBRATE"; say "cesium: calibrated on $CALIBRATE calls"
}

vllm_up() {  # deploy yaml
    say "vllm-omni: starting, $1"
    cp "$1" "$OUT/env/$JOB/vllm-omni-deploy.yaml"
    PATH="$VO_ENV/bin:$PATH" setsid "${CLAMP[@]}" "$VO_ENV/bin/python" -m vllm_omni.entrypoints.cli.main serve "$M" --omni \
        --host 127.0.0.1 --port $VO_PORT --deploy-config "$1" > "$OUT/env/$JOB/vllm-omni-server.log" 2>&1 &
    VO_PID=$!
    up http://127.0.0.1:$VO_PORT/health $VO_PID "$OUT/env/$JOB/vllm-omni-server.log" || { down $VO_PID; return 1; }
    kill -0 $VO_PID 2>/dev/null || { say "vllm-omni: died after it answered; see its log"; return 1; }
    say "vllm-omni: up"
    warm vllm-omni "ws://127.0.0.1:$VO_PORT/v1/realtime?duplex=1" || say "vllm-omni: the warm-up calls did not all pass; their kernels are compiled all the same"
    calibrate vllm-omni "ws://127.0.0.1:$VO_PORT/v1/realtime?duplex=1" $((CALIBRATE / 2)); say "vllm-omni: calibrated on $((CALIBRATE / 2)) calls"
}

CS=(cesium ws://127.0.0.1:$CS_PORT/v1/realtime)
VOW=(vllm-omni "ws://127.0.0.1:$VO_PORT/v1/realtime?duplex=1")

stage_l0x() {  # 64 calls, and 128 three times, with each of $L0X_PER calls a driver: what the driver's lag is
    local pd keep=$PER_DRIVER
    for pd in ${L0X_PER:-24 12}; do
        PER_DRIVER=$pd
        run l0x-p$pd cesium "${CS[@]}" $CS_PID http://127.0.0.1:$CS_PORT/metrics 64 1
        for r in 1 2 3; do run l0x-p$pd cesium "${CS[@]}" $CS_PID http://127.0.0.1:$CS_PORT/metrics 128 $r; done
    done
    PER_DRIVER=$keep
}

stage_l0() {
    run l0 cesium "${CS[@]}" $CS_PID http://127.0.0.1:$CS_PORT/metrics 1 1
    run l0 cesium "${CS[@]}" $CS_PID http://127.0.0.1:$CS_PORT/metrics 64 1
    run l0 cesium "${CS[@]}" $CS_PID http://127.0.0.1:$CS_PORT/metrics 128 1
    local ok
    ok=$("$CS_ENV/bin/python" - "$OUT/l0/cesium" <<'PY'
import json, sys
d = sys.argv[1]
s64, s128 = (json.load(open(f"{d}/n{n}-r1/summary.json")) for n in (64, 128))
lag = max(s["lag_ms"]["p99"] or 0 for s in (s64, s128))
print("yes" if s64["all"] and lag < 5 else f"no: 64 all real time {s64['all']}, driver lag p99 {lag} ms")
PY
)
    say "l0 gate: $ok"
    [ "$ok" = yes ] || [ "$GATE" = 0 ] || { say "l0 gate not passed: stopping"; return 1; }
}

stage_l1_cesium() {
    local m=http://127.0.0.1:$CS_PORT/metrics
    policy '{"release": "hold"}'
    for n in 32 96; do run l1 cesium "${CS[@]}" $CS_PID $m $n 1; done
    for r in 1 2 3; do run l1 cesium "${CS[@]}" $CS_PID $m 128 $r; done
    for r in 1 2 3; do run l1 cesium "${CS[@]}" $CS_PID $m 144 $r; done
    run l1 cesium "${CS[@]}" $CS_PID $m 160 1
    for n in $CS_TOP; do run l1 cesium "${CS[@]}" $CS_PID $m $n 1; done
    policy '{"release": "greedy"}'
    knee l1 cesium-greedy "${CS[@]}" $CS_PID $m 16 32 64 96 128 160 176 192
    policy '{"release": "hold"}'
}

stage_l1_vllm() {
    local m=http://127.0.0.1:$VO_PORT/metrics
    for n in 1 32 48 80 96; do run l1 vllm-omni "${VOW[@]}" $VO_PID $m $n 1; done
    for n in 64 72; do for r in 1 2 3; do run l1 vllm-omni "${VOW[@]}" $VO_PID $m $n $r; done; done
}

stage_l2long_cesium() {  # the door owes every call 240 s: its 200 s, the tail and the drain
    CLIP=$WORK/clip200.wav FRAMES=2500
    local m=http://127.0.0.1:$CS_PORT/metrics n
    for n in $L2LONG_CS_N; do for r in 1 2; do run l2long cesium "${CS[@]}" $CS_PID $m $n $r; done; done
    CLIP=$WORK/clip30.wav FRAMES=1000
}

stage_l2long_vllm() {
    local m=http://127.0.0.1:$VO_PORT/metrics h=0 n
    CLIP=$WORK/clip200.wav FRAMES=2500
    for n in $L2LONG_VO_N; do
        run l2long vllm-omni "${VOW[@]}" $VO_PID $m $n 1
        held l2long vllm-omni $n 1 && h=$n || break
    done
    [ $h -gt 0 ] && run l2long vllm-omni "${VOW[@]}" $VO_PID $m $h 2
    CLIP=$WORK/clip30.wav FRAMES=1000
}

stage_l3() {  # one server, its policy switched; calls of 30 s and 5 s of drain, each twice
    local m=http://127.0.0.1:$CS_PORT/metrics d=$DRAIN w g x j n r
    DRAIN=5
    for w in 10 20 40 60; do
        policy "{\"release\": \"window\", \"window_ms\": $w}"
        for n in 112 128; do for r in 1 2; do run l3 cesium-window$w "${CS[@]}" $CS_PID $m $n $r; done; done
    done
    for g in 0 2 4 16 32; do
        policy "{\"release\": \"hold\", \"guard_ms\": $g}"
        for n in 112 128; do for r in 1 2; do run l3 cesium-guard$g "${CS[@]}" $CS_PID $m $n $r; done; done
    done
    for x in 0.7 1.3; do
        policy "{\"release\": \"hold\", \"guard_ms\": -1, \"scale\": $x}"
        for r in 1 2; do run l3 cesium-scale$x "${CS[@]}" $CS_PID $m 128 $r; done
    done
    policy '{"release": "hold", "guard_ms": -1, "scale": 1.0}'  # the measured guard again
    for j in 5 10 20; do
        PRE=(--jitter-ms $j --seed 1)
        for r in 1 2; do run l3 cesium-jitter$j "${CS[@]}" $CS_PID $m 128 $r; done
    done
    PRE=()
    DRAIN=$d
}

table() {  # mean: the arrival table every system is driven by at that mean, made once
    local t=$OUT/../workload/arrivals-$1.json
    mkdir -p "$(dirname "$t")"
    [ -f "$t" ] || "$CS_ENV/bin/python" scripts/osdi27_arrivals.py --mean "$1" --minutes 5 --seed 1 > "$t"
    echo "$t"
}

arrive() {  # stage system wire url pid metrics mean: one run driven by the table of that mean
    local t; t=$(table "$7")
    local n; n=$("$CS_ENV/bin/python" -c "import json;print(len(json.load(open('$t'))['calls']))")
    local d=$DRAIN
    CLIP=$WORK/clip240.wav FRAMES=3100 DRAIN=5 PRE=(--arrivals "$t")
    run "$1" "$2-mean$7" "$3" "$4" "$5" "$6" "$n" 1
    CLIP=$WORK/clip30.wav FRAMES=1000 DRAIN=$d PRE=()
}

steady() {  # n phase-ms: the steady table every system is driven by at n calls and that spread, made once
    local t=$OUT/../workload/steady-$1-p$2.json
    mkdir -p "$(dirname "$t")"
    [ -f "$t" ] || "$CS_ENV/bin/python" scripts/osdi27_arrivals.py --steady "$1" --ramp 10 --length 30 \
        --phase-ms "$2" --seed 1 > "$t"
    echo "$t"
}

real() {  # as run, under the steady load of n calls at a spread of $PHASE ms
    local t; t=$(steady "$7" "$PHASE")
    local d=$DRAIN
    DRAIN=5 PRE=(--arrivals "$t" ${JITTER:+--jitter-ms "$JITTER" --seed 1})
    run "$@"
    DRAIN=$d PRE=()
}

stage_real_cesium() {
    local m=http://127.0.0.1:$CS_PORT/metrics
    RUN=real PHASE=80
    if [ "$REAL_HOLD_N" != - ]; then
        policy '{"release": "hold"}'
        knee "$REAL" cesium "${CS[@]}" $CS_PID $m $REAL_HOLD_N
    fi
    if [ "$REAL_GREEDY_N" != - ]; then
        policy '{"release": "greedy"}'
        knee "$REAL" cesium-greedy "${CS[@]}" $CS_PID $m $REAL_GREEDY_N
    fi
    policy '{"release": "hold"}'
    RUN=run
}

stage_real_vllm() {
    RUN=real PHASE=80
    knee real vllm-omni "${VOW[@]}" $VO_PID http://127.0.0.1:$VO_PORT/metrics 32 48 64 80 96
    RUN=run
}

stage_phase() {  # hold and greedy at $PHASE_N calls, the phases spread over 0 to 80 ms, twice each
    local m=http://127.0.0.1:$CS_PORT/metrics p r n
    for n in $PHASE_N; do
        for p in 0 10 20 40 80; do
            PHASE=$p
            policy '{"release": "hold"}'
            for r in 1 2; do real phase cesium-p$p "${CS[@]}" $CS_PID $m $n $r; done
            policy '{"release": "greedy"}'
            for r in 1 2; do real phase cesium-greedy-p$p "${CS[@]}" $CS_PID $m $n $r; done
        done
    done
    policy '{"release": "hold"}'
    PHASE=80
}

stage_nodoor() {  # hold and greedy with the door's foresight off, at $NODOOR_N calls, the phases spread over 0, 40
                  # and 80 ms, twice each: where each policy itself falls behind.  The door's round is one step of
                  # each stepper a beat, and let greedy in as far as hold (a/phase/*/n224).
    local m=http://127.0.0.1:$CS_PORT/metrics p r n
    for n in $NODOOR_N; do
        for p in $NODOOR_P; do
            PHASE=$p
            policy '{"release": "hold", "admit_late": true}'
            for r in $NODOOR_R; do real "$NODOOR" cesium-p$p "${CS[@]}" $CS_PID $m $n $r; done
            policy '{"release": "greedy", "admit_late": true}'
            for r in $NODOOR_R; do real "$NODOOR" cesium-greedy-p$p "${CS[@]}" $CS_PID $m $n $r; done
        done
    done
    policy '{"release": "hold", "admit_late": false}'
    PHASE=80
}

stage_sense() {  # the door's cost model made wrong, and frames sent late, under the steady load: is the guarantee
                # the model's, and does the beat take in a late frame (plan 4)
    local m=http://127.0.0.1:$CS_PORT/metrics x j n r
    for x in ${SENSE_SCALE#-}; do
        policy "{\"release\": \"hold\", \"scale\": $x}"
        for n in $SENSE_N; do for r in 1 2; do real sense "cesium-scale$x" "${CS[@]}" $CS_PID $m $n $r; done; done
    done
    policy '{"release": "hold", "scale": 1.0}'
    for j in ${SENSE_JITTER#-}; do
        for r in 1 2; do JITTER=$j real sense "cesium-jitter$j" "${CS[@]}" $CS_PID $m 160 $r; done
    done
}

stage_vsense() {  # vLLM-Omni's frames sent late as sense sends cesium's
    local m=http://127.0.0.1:$VO_PORT/metrics j n r
    for j in $SENSE_JITTER; do
        for n in $VSENSE_N; do for r in 1 2; do JITTER=$j real sense "vllm-omni-jitter$j" "${VOW[@]}" $VO_PID $m $n $r; done; done
    done
}

stage_ablate() {
    local m=http://127.0.0.1:$CS_PORT/metrics v ingress release rest window open n r
    for v in $ABLATE; do
        ingress=${v%%-*} rest=${v#*-} release=${rest%%-*} window= open=false
        [ "$release" = window ] && window=', "window_ms": 40'
        [[ $rest == *-open ]] && open=true
        policy "{\"ingress\": \"$ingress\", \"release\": \"$release\", \"admit_late\": $open$window}"
        if [ "$open" = true ]; then
            for n in $ABLATE_OPEN_N; do for r in 1 2; do real ablate "$v" "${CS[@]}" $CS_PID $m $n $r; done; done
        else
            RUN=real knee ablate "$v" "${CS[@]}" $CS_PID $m $ABLATE_N
        fi
    done
    policy '{"ingress": "beat", "release": "hold", "admit_late": false}'
}

stage_l4_cesium() {
    local m=http://127.0.0.1:$CS_PORT/metrics x
    policy '{"release": "hold"}'
    for x in 96 128 192; do arrive l4 cesium "${CS[@]}" $CS_PID $m $x; done
    policy '{"release": "greedy"}'
    for x in 64 128; do arrive l4 cesium-greedy "${CS[@]}" $CS_PID $m $x; done
    policy '{"release": "hold"}'
}

stage_l4_vllm() {
    local m=http://127.0.0.1:$VO_PORT/metrics x
    for x in 48 64 96; do arrive l4 vllm-omni "${VOW[@]}" $VO_PID $m $x; done
}

stage_card_cesium() {
    policy '{"release": "hold"}'
    knee card cesium "${CS[@]}" $CS_PID http://127.0.0.1:$CS_PORT/metrics 64 128 160 192
}

stage_card_vllm() {
    knee card vllm-omni "${VOW[@]}" $VO_PID http://127.0.0.1:$VO_PORT/metrics 64 80 96
}

stage_l2gather() {  # each deploy of $GATHER on a server of its own: 72 and 88; the best, its whole climb
    local m=http://127.0.0.1:$VO_PORT/metrics y best= most=-1 k
    for y in $GATHER; do
        k=$(basename "$y" .yaml)
        vllm_up "$y" || continue
        for n in 72 88; do real l2gather vllm-omni-$k "${VOW[@]}" $VO_PID $m $n 1; done
        down $VO_PID
        local got; got=$("$CS_ENV/bin/python" -c "
import json
print(sum(json.load(open('$OUT/l2gather/vllm-omni-$k/n%d-r1/summary.json' % n))['real'] for n in (72, 88)))" 2>/dev/null || echo 0)
        say "l2gather: $k keeps $got calls of 72 + 88"
        [ "$got" -gt "$most" ] && { most=$got; best=$y; }
    done
    [ -n "$best" ] || return 1
    echo "$best" > "$OUT/l2gather/gather.txt"
    k=$(basename "$best" .yaml)
    vllm_up "$best" || return 1
    RUN=real knee l2gather vllm-omni-$k-best "${VOW[@]}" $VO_PID $m 48 64 72 80 96
    down $VO_PID
}

main() {
    M=$(model)
    environment
    build
    say "job $JOB on $NODE ($GPU): stages $STAGES; cesium $CS_COMMIT, vllm-omni $VO_COMMIT; ${CLAMP[*]:-no uclamp}"
    has() { [[ " $STAGES " == *" $1 "* ]]; }
    if has l0x || has l0 || has l1 || has l3 || has l4 || has card || has real || has phase || has nodoor || has ablate || has sense; then
        cesium_up "$CS_SESSIONS" "$CS_MEM" "$CALL_S" || exit 6
        if has l0x; then stage_l0x; fi
        if has l0; then stage_l0 || { down $CS_PID; exit 5; }; fi
        has l1 && stage_l1_cesium
        has real && stage_real_cesium
        has phase && stage_phase
        has nodoor && stage_nodoor
        has ablate && stage_ablate
        has sense && stage_sense
        has card && stage_card_cesium
        has l3 && stage_l3
        has l4 && stage_l4_cesium
        down $CS_PID
    fi
    if has l2long; then
        cesium_up "$CS_SESSIONS" "$CS_MEM" 240 || exit 6
        stage_l2long_cesium
        down $CS_PID
    fi
    vreal() { has real && [ "$REAL" = real ]; }  # vLLM-Omni is not changed by a change of cesium
    if has l1 || has l2long || has card || vreal || has vsense; then
        vllm_up "$VO_YAML" || exit 6
        has l1 && stage_l1_vllm
        vreal && stage_real_vllm
        has vsense && stage_vsense
        has card && stage_card_vllm
        has l2long && stage_l2long_vllm
        down $VO_PID
    fi
    has l2gather && stage_l2gather
    if has l4 && [ "$L4_VO" != - ]; then  # -: vLLM-Omni's runs of an earlier job stand (a change of cesium's)
        local best=$VO_YAML
        [ -f "$OUT/l2gather/gather.txt" ] && best=$(cat "$OUT/l2gather/gather.txt")
        vllm_up "$best" || exit 6
        stage_l4_vllm
        down $VO_PID
    fi
    say "job $JOB: done"
}

main
