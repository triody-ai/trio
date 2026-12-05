#!/bin/bash
#PBS -P CFP05-CF-183
#PBS -N trio-minicpm
#PBS -j oe
#PBS -o /scratch/kyriecai/jobs/
#PBS -l select=1:ngpus=1:gpu_model=H200
#PBS -l walltime=02:00:00
# MiniCPM-o 4.5 on trio, on the card and the calls scripts/hpc_sglang_omni_minicpm.sh gave SGLang-Omni.
# On NUS Hopper, from the repository root, after a level of the baseline has run (LIKE is one of its results,
# or the summary kept of them, and its microphone is the call here):
#
#   qsub -q interactive -v LIKE=bench/results/minicpm-o/summary.json,MIC=<its traces>/000/input.pcm \
#       scripts/hpc_minicpm_o_calls.sh
#
# Three things, in order.  The vendor's own duplex loop over the microphone, greedy (scripts/minicpm_o_vendor.py):
# the call as the backbone is given one, and what it and the speech decoder should say.  trio held to it token
# for token, in the vendor's precision, and read against it in the precision it serves in.  Then LEVELS calls at
# once, a level a result in bench/results/minicpm-o/trio/ (scripts/minicpm_o_calls.py says what is and is not
# measured).  EAR=1: the microphone is heard by trio's ear; without, the vendor's vectors of it are given.
# WAVE=1: the codes are spoken by trio's flow (STEPS Euler steps, in FLOW: float32, float16; at most ROWS
# turns a batch) and vocoder; without, a call ends at them.  WHAT=tests-...: first the model's tests on the
# checkpoint, against the vendor's voice as scripts/minicpm_o_voice.py wrote it down (VOICE).
# MEMORY: the arena's share of the card; the rest is torch's, for what a step makes and lets go of.
# CAMERA=1: the call has a camera, which shows two of the checkpoint's own pictures in turn, one a second: the
# vendor's loop is given them, and trio's eye sees them (with EAR=1).  Give such a call a CALL of its own,
# and with CALL_SECONDS only so much of the microphone: a second with a frame is a hundred positions.
# WHAT=...-serve: last, the server itself (`trio serve`), and one call to it over its WebSocket by

# CAMERA=1: the call has a camera, which shows PICTURES in turn (two of MiniCPM-o's own unless said), one a
# second: the vendor's loop is given them, and trio's eye sees them (with EAR=1).  Give such a call a CALL of
# its own, and with CALL_SECONDS only so much of the microphone: a second with a frame is a hundred positions.
# MODEL: another checkpoint of this model's, a directory (Realtime-Venus: its Realtime-Venus-Omni folder).
# TOLD="30:It is sunny.|60:...": results the call is told with those seconds (a `|` between them, no commas),
# given to the vendor's loop and then to trio as the line gives them.
# WHAT=...-serve: last, the server itself (`trio serve`), and one call to it over its WebSocket by

# TOLD="30:It is sunny.|60:...": results the call is told with those seconds (a `|` between them),
# given to the vendor's loop and then to trio as the line gives them.
# WHAT=...-serve: last, the server itself (`trio serve`), and one call to it over its WebSocket by

# TOLD="30:It is sunny.|60:...": results that came in those seconds (a `|` between them), told when the model
# may be told one, by the vendor's demo loop and then by trio as the line tells them.
# WHAT=...-serve: last, the server itself (`trio serve`), and one call to it over its WebSocket by
# examples/realtime.py: the first half minute of the microphone, and what came back (OUT/reply.wav).
# CONTEXT: positions of a call the backbone keeps (8192 unless said); CONTEXT= keeps its last 120 seconds.
# REMEMBER: seconds of a call kept on the host for questions; ASK: seconds from a call's question to its next,
# each answered on a branch of what it recalls (scripts/minicpm_o_calls.py, --remember, --ask).
# JOURNAL=1: each level's journal beside its result, to replay on a CPU (bench/replay.py).
# POLICY: how the scheduler sends batches (`Engine.policy`'s release: greedy, fifo); hold unless said.
# EACH=1: every level on a server of its own, made for that many calls; without, one server made for the most
# serves them all, and holds for the most what a server keeps a call (the ear's state) whatever the level.
#
# The vendor's loop runs in a venv of its own, on the container's torch, made once on the login node:
#   python -m venv --system-site-packages $SCRATCH/venvs/minicpmo && . $SCRATCH/venvs/minicpmo/bin/activate \
#       && pip install transformers==4.51.0 accelerate
set -u
S=${SCRATCH:-/scratch/kyriecai}
repo=${REPO:-${TRIO:-${PBS_O_WORKDIR:-$(cd "$(dirname "$0")/.." && pwd)}}}
img=${IMAGE:-/app1/common/singularity-img/hopper/pytorch/pytorch_2.8.0_cuda_13.0.sif}
REVISION=fb09628e98b1f55d8d5b863e0eccfcdd11bff499
export MODEL=${MODEL:-$S/hf/hub/models--openbmb--MiniCPM-o-4_5/snapshots/$REVISION}
export LEVELS=${LEVELS:-8-16-32-64} DTYPE=${DTYPE:-bfloat16} CONTEXT=${CONTEXT:-8192} WHAT=${WHAT:-vendor-check-calls}
export OUT=${OUT:-$repo/bench/results/minicpm-o/trio} WORK=${WORK:-$S/jobs/minicpm-o/${PBS_JOBID:-$$}}

export LEVELS=${LEVELS:-8-16-32-64} DTYPE=${DTYPE:-bfloat16} CONTEXT=${CONTEXT-8192} WHAT=${WHAT:-vendor-check-calls}
export OUT=${OUT:-$repo/bench/results/minicpm-o/trio} WORK=${WORK:-$S/jobs/minicpm-o/${PBS_JOBID:-$$}}
export CALL=${CALL:-$WORK/call.pt} LIKE=${LIKE:-} MIC=${MIC:-} REPO=$repo
export PICTURES=${PICTURES:-$MODEL/assets/fossil.png $MODEL/assets/highway.png}

if [ "${1:-}" != _inside ]; then
    source /etc/profile.d/modules.sh 2>/dev/null
    module load singularity
    mkdir -p "$WORK" "$OUT"
    cp "$repo/scripts/hpc_minicpm_o_calls.sh" "$repo/scripts/minicpm_o_calls.py" "$repo/scripts/minicpm_o_vendor.py" "$WORK/"
    export SINGULARITYENV_TOLD=${TOLD:-} SINGULARITYENV_PICTURES=$PICTURES  # words, which --env would split
    exec singularity exec -e --nv \
        --env HF_HOME=$S/hf,HF_HUB_OFFLINE=1,XDG_CACHE_HOME=$S/.cache,TORCH_HOME=$S/.cache/torch,TRITON_CACHE_DIR=$S/.cache/triton \
        --env TMPDIR=$S/tmp,TRITON_LIBCUDA_PATH=/.singularity.d/libs,CARGO_TARGET_DIR=$S/target-minicpm/$(basename "$REPO"),CARGO_HOME=$S/.cargo,RUSTUP_HOME=$S/.rustup \
        --env MODEL=$MODEL,LEVELS=$LEVELS,DTYPE=$DTYPE,CONTEXT=$CONTEXT,WHAT=$WHAT,SLOTS=${SLOTS:-},OUT=$OUT,WORK=$WORK,CALL=$CALL,LIKE=$LIKE,MIC=$MIC,REPO=$REPO \
        --env VENV=$S/venvs/cesium,VENDOR=$S/venvs/minicpmo,CARGO=$S/.cargo/bin,PBS_JOBID=${PBS_JOBID:-},S=$S,PROFILE=${PROFILE:-},EAR=${EAR:-},WAVE=${WAVE:-},STEPS=${STEPS:-10},FLOW=${FLOW:-float32},ROWS=${ROWS:-64},MEMORY=${MEMORY:-0.9},EACH=${EACH:-},CAMERA=${CAMERA:-},REMEMBER=${REMEMBER:-},ASK=${ASK:-},JOURNAL=${JOURNAL:-},CALL_SECONDS=${CALL_SECONDS:-},POLICY=${POLICY:-},VOICE=${VOICE:-$S/jobs/minicpm-o/voice.pt} \
        "$img" bash "$WORK/hpc_minicpm_o_calls.sh" _inside
fi

# From here on: inside the container.
. "$VENV/bin/activate"
export PATH=$CARGO:$PATH
unset $(env | grep -o "^TRITON_[A-Z_]*PATH" | grep -v LIBCUDA)
cd "$REPO" || exit 9
cargo build --release -p trio-core --features python 2>&1 | tail -1
cp "$CARGO_TARGET_DIR/release/libtrio_core.so" python/trio_engine/_core.abi3.so || exit 8
export PYTHONPATH=$REPO/python TRIO_COMMIT=$(git rev-parse --short HEAD)$(git diff --quiet || echo +)

cargo build --release -p trio-core --features python 2>&1 | tail -1
cp "$CARGO_TARGET_DIR/release/libtrio_core.so" python/trio_engine/_core.abi3.so || exit 8
# A snapshot, a commit's archive and no repository, names its commit in COMMIT.
TRIO_COMMIT=$(cat COMMIT 2> /dev/null || echo "$(git rev-parse --short HEAD)$(git diff --quiet || echo +)")
export PYTHONPATH=$REPO/python TRIO_COMMIT
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -c "import trio_engine, torch, transformers; print(trio_engine.__file__, torch.__version__, transformers.__version__)"

case $WHAT in *tests*)
    echo "== the model's tests, on the checkpoint"
    TRIO_MINICPM_O=$MODEL TRIO_MINICPM_O_VOICE=$VOICE PYTHONPATH=$REPO/python:$REPO/tests python -m pytest -q -m model \
        tests/models/test_minicpm_o_flow.py tests/models/test_minicpm_o_voice.py 2>&1 | tail -15 ;;
esac
case $WHAT in *vendor*)
    echo "== the vendor's loop"
    IFS='|' read -ra told <<< "${TOLD:-}"
    "$VENDOR/bin/python" "$WORK/minicpm_o_vendor.py" --model "$MODEL" --mic "$MIC" --out "$CALL" --greedy --dtype float32 \
        ${TOLD:+--told "${told[@]}"} \
        ${CAMERA:+--frames $PICTURES} ${CALL_SECONDS:+--seconds $CALL_SECONDS} 2>&1 \
        | grep -v "Warning\|warn(" | tail -120 || exit 7
    [ -f "$CALL" ] || { echo "== no call was written down"; exit 7; }
    cp "$CALL" "$(dirname "$WORK")/call${CAMERA:+-camera}.pt" ;;   # the next job's, without the vendor's loop again
esac
case $WHAT in *check*)
    for dtype in float32 bfloat16; do
        echo "== trio held to it, $dtype"
        python "$WORK/minicpm_o_calls.py" check --model "$MODEL" --call "$CALL" --dtype $dtype ${EAR:+--mic "$MIC"} ${CAMERA:+--camera} ${WAVE:+--wave --steps $STEPS --flow-dtype $FLOW --flow-rows $ROWS} --memory "$MEMORY" --out "$OUT/check-$dtype.json" 2>&1 \

        echo "== trio held to it, $dtype"
        python "$WORK/minicpm_o_calls.py" check --model "$MODEL" --call "$CALL" --dtype $dtype ${EAR:+--mic "$MIC"} ${CAMERA:+--camera $PICTURES} ${WAVE:+--wave --steps $STEPS --flow-dtype $FLOW --flow-rows $ROWS} --memory "$MEMORY" --out "$OUT/check-$dtype.json" 2>&1 \
            | grep -v "Warning\|warn(" | tail -60
        echo "== exit ${PIPESTATUS[0]}"
    done ;;
esac
case $WHAT in *calls*)
    echo "== calls"
    # PROFILE=1: where every thread's time went, sampled (n<N>.stacks.txt beside a level's result).
    runs=$LEVELS
    [ -n "$EACH" ] && runs=${LEVELS//-/ }
    for levels in $runs; do
        python "$WORK/minicpm_o_calls.py" calls ${PROFILE:+--profile} ${POLICY:+--policy "{\"release\": \"$POLICY\"}"} ${EAR:+--mic "$MIC"} ${CAMERA:+--camera} ${WAVE:+--wave --steps $STEPS --flow-dtype $FLOW --flow-rows $ROWS} --memory "$MEMORY" ${SLOTS:+--slots $SLOTS} --model "$MODEL" --call "$CALL" --dtype "$DTYPE" --levels "$levels" --context "$CONTEXT" \
            ${LIKE:+--like "$LIKE"} --out "$OUT" --note "commit=$TRIO_COMMIT" --note "model_revision=$REVISION" --note "job=${PBS_JOBID:-}" 2>&1 \

        python "$WORK/minicpm_o_calls.py" calls ${PROFILE:+--profile} ${POLICY:+--policy "{\"release\": \"$POLICY\"}"} ${EAR:+--mic "$MIC"} ${CAMERA:+--camera} ${WAVE:+--wave --steps $STEPS --flow-dtype $FLOW --flow-rows $ROWS} --memory "$MEMORY" ${SLOTS:+--slots $SLOTS} --model "$MODEL" --call "$CALL" --dtype "$DTYPE" --levels "$levels" ${CONTEXT:+--context "$CONTEXT"} \
            ${LIKE:+--like "$LIKE"} --out "$OUT" --note "commit=$TRIO_COMMIT" --note "model_revision=$REVISION" --note "job=${PBS_JOBID:-}" 2>&1 \

        python "$WORK/minicpm_o_calls.py" calls ${PROFILE:+--profile} ${POLICY:+--policy "{\"release\": \"$POLICY\"}"} ${EAR:+--mic "$MIC"} ${CAMERA:+--camera $PICTURES} ${WAVE:+--wave --steps $STEPS --flow-dtype $FLOW --flow-rows $ROWS} --memory "$MEMORY" ${SLOTS:+--slots $SLOTS} --model "$MODEL" --call "$CALL" --dtype "$DTYPE" --levels "$levels" ${CONTEXT:+--context "$CONTEXT"} \
            ${LIKE:+--like "$LIKE"} --out "$OUT" --note "commit=$TRIO_COMMIT" --note "model_revision=$REVISION" --note "job=${PBS_JOBID:-}" 2>&1 \

        python "$WORK/minicpm_o_calls.py" calls ${PROFILE:+--profile} ${POLICY:+--policy "{\"release\": \"$POLICY\"}"} ${EAR:+--mic "$MIC"} ${CAMERA:+--camera $PICTURES} ${WAVE:+--wave --steps $STEPS --flow-dtype $FLOW --flow-rows $ROWS} --memory "$MEMORY" ${SLOTS:+--slots $SLOTS} --model "$MODEL" --call "$CALL" --dtype "$DTYPE" --levels "$levels" ${CONTEXT:+--context "$CONTEXT"} ${REMEMBER:+--remember $REMEMBER} ${ASK:+--ask $ASK} \
            ${LIKE:+--like "$LIKE"} --out "$OUT" --note "commit=$TRIO_COMMIT" --note "model_revision=$REVISION" --note "job=${PBS_JOBID:-}" 2>&1 \

        python "$WORK/minicpm_o_calls.py" calls ${PROFILE:+--profile} ${POLICY:+--policy "{\"release\": \"$POLICY\"}"} ${EAR:+--mic "$MIC"} ${CAMERA:+--camera $PICTURES} ${WAVE:+--wave --steps $STEPS --flow-dtype $FLOW --flow-rows $ROWS} --memory "$MEMORY" ${SLOTS:+--slots $SLOTS} --model "$MODEL" --call "$CALL" --dtype "$DTYPE" --levels "$levels" ${CONTEXT:+--context "$CONTEXT"} ${REMEMBER:+--remember $REMEMBER} ${ASK:+--ask $ASK} ${JOURNAL:+--journal} \
            ${LIKE:+--like "$LIKE"} --out "$OUT" --note "commit=$TRIO_COMMIT" --note "model_revision=$REVISION" --note "job=${PBS_JOBID:-}" 2>&1 \
            | grep --line-buffered -v "Warning\|warn("
    done ;;
esac
case $WHAT in *serve*)
    echo "== a call over a socket"
    port=18000
    python - "$MIC" "$WORK/caller.wav" <<'EOF'
import sys, wave
pcm = open(sys.argv[1], "rb").read()[: 2 * 16000 * 30]
with wave.open(sys.argv[2], "wb") as f:
    f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
    f.writeframes(pcm)
EOF
    python -c 'import sys; from trio_engine import cli; cli.main(sys.argv[1:])' serve "$MODEL" --sessions 8 --port $port \
        --memory "$MEMORY" > "$OUT/serve.log" 2>&1 &
    server=$!
    for _ in $(seq 300); do
        python -c "import urllib.request as u; u.urlopen('http://localhost:$port/ready', timeout=2)" 2>/dev/null && break
        kill -0 $server 2>/dev/null || break
        sleep 2
    done
    python "$REPO/examples/realtime.py" "$WORK/caller.wav" --out "$OUT/reply.wav" --url http://localhost:$port 2>&1 | tail -c 800
    python -c "import sys, wave; f = wave.open(sys.argv[1]); print('== reply:', f.getframerate(), 'Hz,', round(f.getnframes() / f.getframerate(), 1), 's')" "$OUT/reply.wav"
    kill $server 2>/dev/null
    wait $server 2>/dev/null
    grep -v "Warning\|warn(" "$OUT/serve.log" | tail -12 ;;
esac
echo "== done"
