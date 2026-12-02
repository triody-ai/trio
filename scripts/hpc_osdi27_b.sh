#!/bin/bash
#PBS -P CFP05-CF-183
#PBS -N osdi27-b
#PBS -j oe
#PBS -o /scratch/kyriecai/jobs/
#PBS -l select=1:ngpus=1:gpu_model=H200
#PBS -l walltime=05:00:00
# The OSDI '27 evaluation of MiniCPM-o 4.5 (plan/OSDI27-EVAL.md, line B, L1) on one H200: cesium as it held 144
# calls against SGLang-Omni's 64 (run 17 of bench/results/minicpm-o: the whole model, the flow at five Euler steps
# in half precision, a context of 3200), held, then greedy; then SGLang-Omni's best configuration (`half`) again,
# in the same job and on the same card.  Each is the script that measured it before
# (scripts/hpc_minicpm_o_calls.sh, scripts/hpc_sglang_omni_minicpm.sh), one after the other.
#
#   scripts/hpc_osdi27_b.sh submit [PARTS]      # from the repository: a copy of it now, and the job run on the copy
#
# The copy is the point: the scripts build cesium's core into their tree, and a server of another job may be
# running on the core of this one.  Results go to RESULTS (this repository's bench/results/osdi27/b unless said).
# MEMORY: the arena's share of the card (0.9); ROWS: the most turns the flow speaks as one batch (64);
# WHAT=tests-calls: the model's tests on the checkpoint first.
#
# PARTS (in order): hold  cesium 112, then 144 and 160 three times each, one server for all (HOLD: other levels;
#                          EACH=1: a server for each, with slots for that many calls and no more);
#                   greedy cesium with no hold, 32 48 64 80 96 (GREEDY: other levels), then the
#                          highest level SGLang-Omni's gate holds and the lowest it does not, twice more each;
#                   sglang SGLang-Omni `half`: 48, 64 three times (its 64 slots), 72 three times (its 96).
# A level holds by SGLang-Omni's gate: at most 1% of its units late, none refused or failed.
set -u
S=/scratch/kyriecai
if [ "${1:-}" = submit ]; then
    here=$(cd "$(dirname "$0")/.." && pwd)
    snap=$S/osdi27/snap/b-$(date +%m%d-%H%M%S)
    mkdir -p "$snap" && rsync -a --exclude .claude --exclude '.*_cache' --exclude '*.so' --exclude bench/results "$here/" "$snap/" || exit 1
    mkdir -p "$snap/bench/results" && cp -r "$here/bench/results/minicpm-o" "$snap/bench/results/"
    cd "$snap" && qsub "${@:3}" -v "REPO=$snap,RESULTS=${RESULTS:-$here/bench/results/osdi27/b},PARTS=${2:-hold greedy sglang},HOLD=${HOLD:-},GREEDY=${GREEDY:-},EACH=${EACH:-},MEMORY=${MEMORY:-0.9},WHAT=${WHAT:-calls},ROWS=${ROWS:-64},SLOTS=${SLOTS:-}" scripts/hpc_osdi27_b.sh
    echo "snapshot $snap"
    exit
fi
REPO=${REPO:?submit through \`$0 submit\`}
RESULTS=${RESULTS:?}
PARTS=${PARTS:-hold greedy sglang}
HOLD=${HOLD:-112-144-144-144-160-160-160}
GREEDY=${GREEDY:-32-48-64-80-96}
cd "$REPO" || exit 9
mkdir -p "$RESULTS"
say() { echo "$(date +%T) $*" | tee -a "$RESULTS/progress.log"; }
say "job ${PBS_JOBID:-} on $(hostname -s): parts $PARTS; cesium $(git rev-parse --short HEAD) (snapshot $REPO)"
export LIKE=$REPO/bench/results/minicpm-o/summary.json MIC=$S/osdi27/minicpm-mic.pcm CALL=$S/jobs/minicpm-o/call.pt
export WHAT=${WHAT:-calls} MEMORY=${MEMORY:-0.9} EAR=1 WAVE=1 STEPS=5 FLOW=float16 CONTEXT=3200 REPO

holds() {  # result.json: SGLang-Omni's gate
    python3 -c "
import json, sys
r = json.load(open(sys.argv[1]))
sys.exit(0 if r['units']['late_fraction'] <= 0.01 and not r['refused'] and not r.get('failed') and not r.get('unfinished') else 1)" "$1"
}

for part in $PARTS; do
    case $part in
    hold)
        say "cesium, hold"
        OUT=$RESULTS/l1/cesium LEVELS=$HOLD POLICY= bash scripts/hpc_minicpm_o_calls.sh
        ;;
    greedy)
        say "cesium, greedy: the climb"
        OUT=$RESULTS/l1/cesium-greedy LEVELS=$GREEDY POLICY=greedy bash scripts/hpc_minicpm_o_calls.sh
        h=0 f=0
        for n in ${GREEDY//-/ }; do
            r=$RESULTS/l1/cesium-greedy/n$n.json
            [ -f "$r" ] || { f=$n; break; }
            if holds "$r"; then h=$n; else f=$n; break; fi
        done
        say "cesium, greedy: holds $h, not $f; each twice more"
        again=$(for n in $h $f; do [ "$n" -gt 0 ] && echo "$n-$n"; done | paste -sd-)
        [ -n "$again" ] && OUT=$RESULTS/l1/cesium-greedy LEVELS=$again POLICY=greedy bash scripts/hpc_minicpm_o_calls.sh
        echo "$h $f" > "$RESULTS/l1/cesium-greedy/knee.txt"
        ;;
    sglang)
        say "sglang-omni, half"
        OUT=$RESULTS/l1/sglang-omni PLAN="half@64:48-64-64-64/half@96:72-72-72" bash scripts/hpc_sglang_omni_minicpm.sh
        ;;
    esac
done
case $REPO in "$S"/osdi27/snap/*) rm -rf "$S/target-minicpm/$(basename "$REPO")" ;; esac  # the copy's build (hpc_minicpm_o_calls.sh)
say "job ${PBS_JOBID:-}: done"
