#!/usr/bin/env bash
# PersonaPlex, full duplex, on one H100: vLLM-Omni at the head of its fastest published stack
# (vllm-project/vllm-omni#8329) against cesium, measured by vLLM-Omni's own load driver, run as it ran there:
# N sessions start in one tick, each plays the same 30 s clip on a fixed 80 ms grid, then 20 s of drain.
# Both servers on the one GPU, one after the other, each as well set up for these calls as this card allows,
# and both through the same levels: each climbs until it no longer keeps 90 % of its calls in real time by the
# driver's bar, then tries halfway back to the last level it held.  A level's calls are split over drivers of
# $PER_DRIVER, so the client is never what is measured.  Every level writes what the driver saw and what the
# machine did meanwhile (GPU every 200 ms, the server's CPU seconds by thread, the server's /metrics; cesium
# also its journal).  No level starts after $DEADLINE (epoch seconds).
#
#   scripts/pod_personaplex_vs_vllm_omni.sh setup    # environments and weights, in parallel
#   scripts/pod_personaplex_vs_vllm_omni.sh run      # both sweeps, into $RESULTS
#
# Needs a Hugging Face token at $HF_HOME/token (the checkpoint is gated).  Progress goes to $WORK/progress.log.
set -uo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD
WORK=${WORK:-/work}
export HF_HOME=$WORK/hf UV_CACHE_DIR=$WORK/uv-cache UV_PYTHON_INSTALL_DIR=$WORK/uv-python
VO=$WORK/vllm-omni           # its checkout at the pull request's head
VO_ENV=$WORK/vo-venv
CS_ENV=$WORK/cs-venv
PR_HEAD=e9f387327a0071d10195043860149030469b485a
DRIVER=$VO/tests/e2e/online_serving/personaplex_realtime_duplex.py
RESULTS=${RESULTS:-$WORK/results}
LEVELS=${LEVELS:-"1 16 32 48 64 80 96 112 128 144 160"}
PER_DRIVER=${PER_DRIVER:-24}
DEADLINE=${DEADLINE:-9999999999}
VO_MAX=${VO_MAX:-160}
CS_MAX=${CS_MAX:-160}
CS_MEM=${CS_MEM:-0.87}
CALL_S=${CALL_S:-60}          # the longest a call of the driver's lasts (30 s, the tail, 20 s of drain), rounded up
DRAIN=${DRAIN:-20}
# Both servers and the driver alike.  #8329 ran its H100 under uclamp_min=1024, so idle cores are not clocked
# down; and a container reports the host's CPUs (208 here, 26 its own), which sizes every OpenMP and MKL pool
# to the host.
export OMP_NUM_THREADS=${THREADS:-4} MKL_NUM_THREADS=${THREADS:-4} OPENBLAS_NUM_THREADS=${THREADS:-4}
CLAMP=()
if uclampset -m 1024 true 2>/dev/null; then CLAMP=(uclampset -m 1024 --); fi
LOCKS=$REPO/bench/results/personaplex-vs-vllm-omni

say() { echo "$(date +%T) $*" | tee -a "$WORK/progress.log"; }

setup() {
    mkdir -p "$WORK" "$HF_HOME"
    python3 -m pip install -q uv 2>/dev/null || pip install -q uv
    uv python install 3.12 > /dev/null
    say "setup: start"
    (
        git init -q "$VO" && cd "$VO" && git fetch -q --depth 1 https://github.com/vllm-project/vllm-omni "$PR_HEAD" \
            && git checkout -q FETCH_HEAD \
            && uv venv -q -p 3.12 "$VO_ENV" \
            && uv pip install -q --python "$VO_ENV/bin/python" -r "$LOCKS/vllm-omni.lock" ninja \
            && VLLM_OMNI_TARGET_DEVICE=cuda uv pip install -q --python "$VO_ENV/bin/python" --no-deps -e "$VO" \
            && say "setup: vllm-omni ready" || say "setup: vllm-omni FAILED"
    ) > "$WORK/setup-vo.log" 2>&1 &
    (
        (command -v cargo || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal) > /dev/null
        export PATH="$HOME/.cargo/bin:$PATH"
        uv venv -q -p 3.12 "$CS_ENV" \
            && uv pip install -q --python "$CS_ENV/bin/python" -r "$LOCKS/cesium.lock" \
            && uv pip install -q --python "$CS_ENV/bin/python" --no-build-isolation --no-deps -e "$REPO" \
            && say "setup: cesium ready" || say "setup: cesium FAILED"
    ) > "$WORK/setup-cs.log" 2>&1 &
    (
        uvx -q --from "huggingface_hub[hf_xet]" hf download nvidia/personaplex-7b-v1 > /dev/null \
            && uvx -q --from "huggingface_hub[hf_xet]" hf download kyutai/mimi > /dev/null \
            && say "setup: weights ready" || say "setup: weights FAILED"
    ) > "$WORK/setup-hf.log" 2>&1 &
    wait
    # The first 30 s of NVIDIA's own test clip, every caller's voice.
    "$CS_ENV/bin/python" - "$WORK" <<'PY'
import sys, urllib.request, wave
work = sys.argv[1]
urllib.request.urlretrieve("https://github.com/NVIDIA/personaplex/raw/main/assets/test/input_assistant.wav", f"{work}/clip40.wav")
src = wave.open(f"{work}/clip40.wav")
out = wave.open(f"{work}/clip30.wav", "wb")
out.setparams(src.getparams())
out.writeframes(src.readframes(30 * src.getframerate()))
PY
    say "setup: done"
}

model() { "$CS_ENV/bin/python" -c "from huggingface_hub import snapshot_download as s; print(s('nvidia/personaplex-7b-v1', local_files_only=True))"; }

up() {  # url pid log
    for _ in $(seq 1 240); do
        curl -sf "$1" > /dev/null && return 0
        grep -q "Application startup complete" "$3" 2>/dev/null && return 0
        kill -0 "$2" 2>/dev/null || { say "server died; see $3"; return 1; }
        sleep 3
    done
    say "server never came up; see $3"; return 1
}

down() {  # pid: the server's whole process group, and its GPU memory back
    kill -- -"$1" 2>/dev/null; sleep 5; kill -9 -- -"$1" 2>/dev/null
    # Bracketed, so the pattern does not match this script's own command line.
    pkill -9 -f '[v]llm_omni.entrypoints' 2>/dev/null; pkill -9 -f '[c]esium serve' 2>/dev/null
    for _ in $(seq 1 30); do
        [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 1500 ] && return
        sleep 2
    done
}

cpu() {  # pid out: CPU seconds of the process group, by command, and of the machine
    "$CS_ENV/bin/python" - "$1" "$2" <<'PY'
import json, os, sys
pgid, out = int(sys.argv[1]), sys.argv[2]
tick, by, threads = os.sysconf("SC_CLK_TCK"), {}, {}
for p in os.listdir("/proc"):
    if not p.isdigit():
        continue
    try:
        stat = open(f"/proc/{p}/stat").read()
        name, rest = stat[stat.index("(") + 1 : stat.rindex(")")], stat[stat.rindex(")") + 2 :].split()
        if int(rest[2]) != pgid:
            continue
        cmd = open(f"/proc/{p}/cmdline").read().replace("\0", " ")[:80]
        by[f"{p} {name} {cmd}"] = (int(rest[11]) + int(rest[12])) / tick
        for t in os.listdir(f"/proc/{p}/task"):
            st = open(f"/proc/{p}/task/{t}/stat").read()
            tn, tr = st[st.index("(") + 1 : st.rindex(")")], st[st.rindex(")") + 2 :].split()
            threads[f"{p} {tn}"] = threads.get(f"{p} {tn}", 0.0) + (int(tr[11]) + int(tr[12])) / tick
    except (OSError, ValueError, IndexError):
        pass
total = [int(x) for x in open("/proc/stat").readline().split()[1:]]
json.dump({"procs": by, "threads": threads, "machine_busy_s": (sum(total) - total[3] - total[4]) / tick, "machine_cpus": os.cpu_count()}, open(out, "w"))
PY
}

held() {  # dir n: at least 90 % of the calls in real time by the driver's bar; with BAR=pace, keeping pace
    BAR=${BAR:-strict} "$CS_ENV/bin/python" - "$1" "$2" <<'PY'
import json, os, sys
rows = json.load(open(f"{sys.argv[1]}/load-result.json"))["sessions"]
whole = os.environ["BAR"] != "pace"  # the driver's acceptance and the steady player as well
real = sum(1 for r in rows if isinstance(r.get("server_stream_rtf"), float) and r["server_stream_rtf"] <= 1.01
           and abs(r.get("stream_lag_drift_ms") or 0) <= 200
           and (not whole or (r.get("ok") and r.get("steady_playout_stall_ms") == 0)))
sys.exit(0 if real >= 0.9 * int(sys.argv[2]) else 1)
PY
}

sweep() {  # engine wire url pid metrics-url
    local engine=$1 wire=$2 url=$3 pid=$4 metrics=$5 m n held_n=0
    m=$(model)
    say "$engine: warm-up"
    "${CLAMP[@]}" "$VO_ENV/bin/python" scripts/personaplex_load.py --driver "$DRIVER" --wire "$wire" -- --url "$url" --model "$m" \
        --input-wav "$WORK/clip30.wav" --sessions 2 --load-frames 50 --drain-s 3 \
        --output-dir "$RESULTS/$engine/warm" > /dev/null 2>&1
    for n in $LEVELS; do
        [ "$(date +%s)" -lt "$DEADLINE" ] || { say "$engine: deadline"; return 0; }
        if level "$engine" "$wire" "$url" "$pid" "$m" "$n" "$metrics"; then held_n=$n; continue; fi
        local mid=$(( (held_n + n) / 2 ))
        if [ "$mid" -gt "$held_n" ] && [ "$mid" -lt "$n" ] && [ "$(date +%s)" -lt "$DEADLINE" ]; then
            level "$engine" "$wire" "$url" "$pid" "$m" "$mid" "$metrics" && held_n=$mid
        fi
        break
    done
    # The highest level held, once more: a limit is what holds twice.
    if [ "$held_n" -gt 0 ] && [ "$(date +%s)" -lt "$DEADLINE" ]; then
        level "$engine-again" "$wire" "$url" "$pid" "$m" "$held_n" "$metrics"
    fi
    return 0
}

level() {  # engine wire url pid model n metrics-url: one level; true when it held
    local engine=$1 wire=$2 url=$3 pid=$4 m=$5 n=$6 metrics=$7
    {
        local d=$RESULTS/$engine/n$n
        mkdir -p "$d"
        say "$engine: $n sessions"
        case $engine in cesium*) curl -s "http://127.0.0.1:8000/journal" > /dev/null ;; esac
        cpu "$pid" "$d/cpu-before.json"
        nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -lms 200 > "$d/gpu.csv" &
        local smi=$!
        curl -s "$metrics" > "$d/metrics-before.txt"
        "${CLAMP[@]}" "$VO_ENV/bin/python" scripts/personaplex_load.py --driver "$DRIVER" --wire "$wire" \
            --per-driver "$PER_DRIVER" -- --url "$url" --model "$m" --input-wav "$WORK/clip30.wav" --sessions "$n" --drain-s "$DRAIN" --output-dir "$d" \
            --server-hardware "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), RunPod" \
            --server-revision "$engine" > "$d/driver.json" 2> "$d/driver.err"
        kill $smi 2>/dev/null
        cpu "$pid" "$d/cpu-after.json"
        "$CS_ENV/bin/python" - "$d" <<'PY'
import json, sys
d = sys.argv[1]
a, b = json.load(open(f"{d}/cpu-before.json")), json.load(open(f"{d}/cpu-after.json"))
procs = {k: round(v - a["procs"].get(k, 0.0), 2) for k, v in b["procs"].items() if v - a["procs"].get(k, 0.0) >= 0.05}
threads = {k: round(v - a["threads"].get(k, 0.0), 2) for k, v in b["threads"].items() if v - a["threads"].get(k, 0.0) >= 0.5}
json.dump({"procs": procs, "threads": dict(sorted(threads.items(), key=lambda x: -x[1])), "machine_busy_s": round(b["machine_busy_s"] - a["machine_busy_s"], 1),
           "machine_cpus": b["machine_cpus"]}, open(f"{d}/cpu.json", "w"), indent=1)
PY
        curl -s "$metrics" > "$d/metrics.txt"
        case $engine in cesium*) curl -s "http://127.0.0.1:8000/journal" > "$d/journal.json" ;; esac
        say "$engine: $n sessions done: $(python3 -c "import json;r=json.load(open('$d/load-result.json'));print(r['passed_sessions'],'of',r['requested_sessions'],'passed')" 2>/dev/null)"
        sleep 3
        held "$d" "$n"
    }
}

run() {
    mkdir -p "$RESULTS"
    local m; m=$(model)
    nvidia-smi > "$RESULTS/nvidia-smi.txt"; lscpu > "$RESULTS/lscpu.txt"; sha256sum "$WORK/clip30.wav" > "$RESULTS/clip.sha256"
    say "run: ${CLAMP[*]:-no uclamp (refused here)}, OMP_NUM_THREADS=$OMP_NUM_THREADS, $(nproc) CPUs"

    if [ -z "${SKIP_VLLM:-}" ]; then
        # Their deploy as shipped at the head, its limits raised to the sessions measured, as its comment says to,
        # and the card given to Stage 0's KV, which bounds the calls held at once: Stage 1's one shared decoder
        # needs a few GiB.
        "$VO_ENV/bin/python" - "$VO/vllm_omni/deploy/personaplex.yaml" "$RESULTS/vllm-omni-deploy.yaml" "$VO_MAX" <<'PY'
import sys, yaml
src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
c = yaml.safe_load(open(src))
c["duplex_session"]["max_sessions"] = n
s0, s1 = c["stages"]
s0.update(max_num_seqs=n, gpu_memory_utilization=0.76)
s1.update(max_num_seqs=n, gpu_memory_utilization=0.12)
yaml.safe_dump(c, open(dst, "w"), sort_keys=False)
PY
        say "vllm-omni: starting"
        # Its stages compile kernels at load (ninja), and look for the tools on PATH.
        PATH="$VO_ENV/bin:$PATH" setsid "${CLAMP[@]}" "$VO_ENV/bin/python" -m vllm_omni.entrypoints.cli.main serve "$m" --omni --host 127.0.0.1 --port 8099 \
            --deploy-config "$RESULTS/vllm-omni-deploy.yaml" > "$RESULTS/vllm-omni-server.log" 2>&1 &
        local pid=$!
        if up http://127.0.0.1:8099/health $pid "$RESULTS/vllm-omni-server.log"; then
            say "vllm-omni: up"
            sweep vllm-omni vllm-omni "ws://127.0.0.1:8099/v1/realtime?duplex=1" $pid http://127.0.0.1:8099/metrics
        fi
        down $pid
    fi

    if [ -z "${SKIP_CESIUM:-}" ]; then
        # Told how long a call lasts, the door owes a call the KV of that, not of the model's whole window.  A
        # session's Mimi slot is outside the arena: fewer slots and a larger arena where the first does not start.
        local pid
        for config in "$CS_MAX:$CS_MEM" 144:0.88; do
            say "cesium: starting, --sessions ${config%:*} --gpu-memory-utilization ${config#*:}"
            CESIUM_JOURNAL=1 setsid "${CLAMP[@]}" "$CS_ENV/bin/cesium" serve "$m" --host 127.0.0.1 --port 8000 \
                --sessions "${config%:*}" --max-session-seconds "$CALL_S" --gpu-memory-utilization "${config#*:}" \
                > "$RESULTS/cesium-server.log" 2>&1 &
            pid=$!
            if up http://127.0.0.1:8000/ready $pid "$RESULTS/cesium-server.log"; then
                say "cesium: up"
                sweep cesium cesium "ws://127.0.0.1:8000/v1/realtime" $pid http://127.0.0.1:8000/metrics
                down $pid
                break
            fi
            down $pid
            mv "$RESULTS/cesium-server.log" "$RESULTS/cesium-server-${config%:*}.log"
        done
    fi
    "$CS_ENV/bin/python" scripts/personaplex_compare.py "$RESULTS" > "$RESULTS/table.md" 2> "$RESULTS/table.err"
    tar -C "$(dirname "$RESULTS")" -czf "$WORK/results.tgz" "$(basename "$RESULTS")"
    say "run: done"
}

"$@"
