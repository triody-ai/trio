#!/bin/bash
#PBS -P CFP05-CF-183
#PBS -N osdi27
#PBS -j oe
#PBS -o /scratch/kyriecai/jobs/
#PBS -l select=1:ngpus=1:gpu_model=H200
#PBS -l walltime=02:00:00
# The OSDI '27 evaluation of PersonaPlex (plan/OSDI27-EVAL.md, line A), on NUS Hopper, a level at a time.
#
#   qsub -q interactive -v STAGES="l0 l1" scripts/hpc_osdi27.sh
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
set -uo pipefail
S=/scratch/kyriecai
REPO=${REPO:-$HOME/code/cesium}
export WORK=${WORK:-$S/osdi27}
cd "$REPO" || exit 9
set --
source scripts/pod_personaplex_vs_vllm_omni.sh   # its helpers: up, down, cpu, model; and its paths under $WORK
REPO=${PBS_O_WORKDIR:-$REPO}  # it took its own directory from $0, which under PBS is the spooled copy
[ -f "$REPO/scripts/hpc_osdi27.sh" ] || REPO=$HOME/code/cesium
cd "$REPO" || exit 9
export HF_HOME=$S/hf HF_HUB_OFFLINE=1 TMPDIR=$S/tmp UV_CACHE_DIR=$S/.cache/uv XDG_CACHE_HOME=$S/.cache
export TRITON_CACHE_DIR=$S/.cache/triton TORCH_HOME=$S/.cache/torch CARGO_TARGET_DIR=$S/target-osdi27
export PATH=$S/.cargo/bin:$PATH
STAGES=${STAGES:-l0 l1}
GATE=${GATE:-1}
LINE=${LINE:-a}
OUT=${OUT:-$REPO/bench/results/osdi27/$LINE}
RAW=${RAW:-/scratch/Projects/CFP-05/CFP05-SF-183/kyriecai/osdi27-raw/$LINE}
DRAIN=${DRAIN:-20}
CS_SESSIONS=${CS_SESSIONS:-192}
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

build() {  # the Rust core as the working tree has it
    uv pip install -q --python "$CS_ENV/bin/python" --no-build-isolation --no-deps -e "$REPO" || { say "cesium build FAILED"; exit 8; }
}

# A run: N calls of the driver against the server at $url, written to $OUT/<stage>/<system>/n<N>-r<R>.
run() {  # stage system wire url pid metrics n r
    local stage=$1 system=$2 wire=$3 url=$4 pid=$5 metrics=$6 n=$7 r=$8
    local name=$stage/$system/n$n-r$r d=$OUT/$stage/$system/n$n-r$r raw=$RAW/$stage/$system/n$n-r$r
    if [ -f "$d/summary.json" ]; then say "$name: kept"; return 0; fi
    rm -rf "$raw"; mkdir -p "$d" "$raw"
    say "$name"
    local start; start=$(date +%s)
    case $system in cesium*) curl -s "http://127.0.0.1:8000/journal" > /dev/null ;; esac
    cpu "$pid" "$raw/cpu-before.json"
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -lms 200 > "$d/gpu.csv" &
    local smi=$!
    curl -s "$metrics" > "$d/metrics-before.txt"
    ( while sleep 1; do echo "$(date +%s.%N)"; curl -s "$metrics"; done ) > "$raw/metrics-1s.txt" 2>/dev/null &
    local scrape=$!
    "${CLAMP[@]}" "$VO_ENV/bin/python" scripts/personaplex_load.py --driver "$DRIVER" --wire "$wire" \
        --per-driver "$PER_DRIVER" -- --url "$url" --model "$M" --input-wav "$WORK/clip30.wav" --sessions "$n" \
        --drain-s "$DRAIN" --output-dir "$raw" --server-hardware "$GPU, NUS Hopper $NODE" \
        --server-revision "$system" > "$raw/driver.json" 2> "$d/driver.err"
    kill $smi $scrape 2>/dev/null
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
    case $system in cesium*)
        policy=$(curl -s http://127.0.0.1:8000/policy)
        curl -s "http://127.0.0.1:8000/journal?save=$raw/run.journal" > "$d/journal.json"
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
    curl -s -X POST -H 'content-type: application/json' -d "$1" http://127.0.0.1:8000/policy
    echo
}

warm() {  # wire url: two calls, so that every kernel a call needs is compiled before one is measured
    "${CLAMP[@]}" "$VO_ENV/bin/python" scripts/personaplex_load.py --driver "$DRIVER" --wire "$1" -- --url "$2" --model "$M" \
        --input-wav "$WORK/clip30.wav" --sessions 2 --load-frames 50 --drain-s 3 \
        --output-dir "$RAW/warm/$1-$(date +%s)" > /dev/null 2>&1
}

knee() {  # stage system wire url pid metrics level...: climb until a level does not hold, try halfway back, then
          # the highest held and the lowest not held three times each
    local stage=$1 system=$2 wire=$3 url=$4 pid=$5 metrics=$6
    shift 6
    local h=0 f=0 n
    for n in "$@"; do
        run "$stage" "$system" "$wire" "$url" "$pid" "$metrics" "$n" 1
        if held "$stage" "$system" "$n" 1; then h=$n; else f=$n; break; fi
    done
    if [ "$f" -gt 0 ]; then
        local mid=$(( (h + f) / 2 / 8 * 8 ))
        if [ "$mid" -gt "$h" ] && [ "$mid" -lt "$f" ]; then
            run "$stage" "$system" "$wire" "$url" "$pid" "$metrics" "$mid" 1
            if held "$stage" "$system" "$mid" 1; then h=$mid; else f=$mid; fi
        fi
    fi
    for n in $h $f; do
        [ "$n" -gt 0 ] || continue
        for r in 2 3; do run "$stage" "$system" "$wire" "$url" "$pid" "$metrics" "$n" $r; done
    done
    echo "$h $f" > "$OUT/$stage/$system/knee.txt"
}

cesium_up() {  # sessions memory call-seconds
    say "cesium: starting, --sessions $1 --gpu-memory-utilization $2 --max-session-seconds $3"
    CESIUM_JOURNAL=1 setsid "${CLAMP[@]}" "$CS_ENV/bin/cesium" serve "$M" --host 127.0.0.1 --port 8000 \
        --sessions "$1" --max-session-seconds "$3" --gpu-memory-utilization "$2" > "$OUT/env/$JOB/cesium-server-$1-$3.log" 2>&1 &
    CS_PID=$!
    up http://127.0.0.1:8000/ready $CS_PID "$OUT/env/$JOB/cesium-server-$1-$3.log" || { down $CS_PID; return 1; }
    say "cesium: up"
    warm cesium ws://127.0.0.1:8000/v1/realtime
}

vllm_up() {  # deploy yaml
    say "vllm-omni: starting, $1"
    cp "$1" "$OUT/env/$JOB/vllm-omni-deploy.yaml"
    PATH="$VO_ENV/bin:$PATH" setsid "${CLAMP[@]}" "$VO_ENV/bin/python" -m vllm_omni.entrypoints.cli.main serve "$M" --omni \
        --host 127.0.0.1 --port 8099 --deploy-config "$1" > "$OUT/env/$JOB/vllm-omni-server.log" 2>&1 &
    VO_PID=$!
    up http://127.0.0.1:8099/health $VO_PID "$OUT/env/$JOB/vllm-omni-server.log" || { down $VO_PID; return 1; }
    say "vllm-omni: up"
    warm vllm-omni "ws://127.0.0.1:8099/v1/realtime?duplex=1"
}

CS=(cesium ws://127.0.0.1:8000/v1/realtime)
VOW=(vllm-omni "ws://127.0.0.1:8099/v1/realtime?duplex=1")

stage_l0() {
    run l0 cesium "${CS[@]}" $CS_PID http://127.0.0.1:8000/metrics 1 1
    run l0 cesium "${CS[@]}" $CS_PID http://127.0.0.1:8000/metrics 64 1
    run l0 cesium "${CS[@]}" $CS_PID http://127.0.0.1:8000/metrics 128 1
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
    local m=http://127.0.0.1:8000/metrics
    policy '{"release": "hold"}'
    for n in 32 96; do run l1 cesium "${CS[@]}" $CS_PID $m $n 1; done
    for r in 1 2 3; do run l1 cesium "${CS[@]}" $CS_PID $m 128 $r; done
    for r in 1 2 3; do run l1 cesium "${CS[@]}" $CS_PID $m 144 $r; done
    run l1 cesium "${CS[@]}" $CS_PID $m 160 1
    for n in $CS_TOP; do run l1 cesium "${CS[@]}" $CS_PID $m $n 1; done
    policy '{"release": "greedy"}'
    knee l1 cesium-greedy "${CS[@]}" $CS_PID $m 16 32 64 96
    policy '{"release": "hold"}'
}

stage_l1_vllm() {
    local m=http://127.0.0.1:8099/metrics
    for n in 1 32 48 80 96; do run l1 vllm-omni "${VOW[@]}" $VO_PID $m $n 1; done
    for n in 64 72; do for r in 1 2 3; do run l1 vllm-omni "${VOW[@]}" $VO_PID $m $n $r; done; done
}

main() {
    M=$(model)
    environment
    build
    say "job $JOB on $NODE ($GPU): stages $STAGES; cesium $CS_COMMIT, vllm-omni $VO_COMMIT; ${CLAMP[*]:-no uclamp}"
    local want_cs=0 want_vo=0
    for s in $STAGES; do case $s in l0|l1) want_cs=1 ;; esac; case $s in l1) want_vo=1 ;; esac; done
    if [ $want_cs = 1 ]; then
        cesium_up "$CS_SESSIONS" "$CS_MEM" "$CALL_S" || exit 6
        for s in $STAGES; do
            case $s in
                l0) stage_l0 || { down $CS_PID; exit 5; } ;;
                l1) stage_l1_cesium ;;
            esac
        done
        down $CS_PID
    fi
    if [ $want_vo = 1 ]; then
        vllm_up "$VO_YAML" || exit 6
        stage_l1_vllm
        down $VO_PID
    fi
    say "job $JOB: done"
}

main
