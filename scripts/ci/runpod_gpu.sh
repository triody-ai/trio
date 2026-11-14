#!/usr/bin/env bash
# The GPU suite of one commit, on a card rented for it and given back.
#
#   REPO=owner/name SHA=<commit> scripts/ci/runpod_gpu.sh
#
# This script is the trusted side: it holds RUNPOD_API_KEY, rents the card, and never runs the commit's code
# where it is.  The commit runs on the pod alone (its own scripts/pod_setup.sh: the build, then `pytest -m gpu`),
# and the pod is given nothing to keep: the key that reaches it is made here and thrown away, and the token it
# is cloned with is on one command line and in no file.
#
#   GPU_POOL       a JSON list of RunPod's card names, the first that can be had (resolve_ci_labels.py's POOL)
#   TEMPLATE       the pod's image, as a RunPod template (PyTorch 2.8, CUDA 12.8)
#   LIMIT_MINUTES  the suite is cut off after this long
#   GITHUB_TOKEN   to clone a repository that is not public; unset for one that is
#   PR             the pull request's number: the commit is fetched as its head (a fork's commit is nowhere else)
#
# A pod left running is the one way this costs more than cents.  Three things take it down: this script's exit,
# whatever ends it; `sweep`, which CI runs after every run and every night; and the limit on the job.
#
#   scripts/ci/runpod_gpu.sh sweep [MINUTES] [NAME]   # the pods of this kind older than MINUTES (60), deleted;
#                                                     # with NAME, only those whose name begins with it
set -euo pipefail
: "${RUNPOD_API_KEY:?the key of the RunPod account that pays}"

PREFIX=cesium-ci
TEMPLATE=${TEMPLATE:-runpod-torch-v280}
LIMIT_MINUTES=${LIMIT_MINUTES:-30}

pods() {  # the pods whose name begins with $1, as "id minutes-old" lines; one without a date is as old as can be
    runpodctl pod list | python3 -c '
import datetime, json, sys
listed = json.load(sys.stdin) or []
now = datetime.datetime.now(datetime.timezone.utc)
for pod in listed if isinstance(listed, list) else listed.get("pods", []):
    if not str(pod.get("name", "")).startswith(sys.argv[1]):
        continue
    made = pod.get("createdAt") or pod.get("created_at")
    try:
        at = datetime.datetime.fromisoformat(str(made).replace("Z", "+00:00"))
        age = (now - (at if at.tzinfo else at.replace(tzinfo=datetime.timezone.utc))).total_seconds() / 60
    except ValueError:
        age = float("inf")
    print(pod["id"], age)' "$1"
}

if [ "${1:-}" = sweep ]; then
    pods "${3:-$PREFIX}" | while read -r pod age; do
        if python3 -c 'import sys; sys.exit(float(sys.argv[1]) < float(sys.argv[2]))' "$age" "${2:-60}"; then
            echo "sweeping $pod"
            runpodctl pod delete "$pod" || true
        fi
    done
    exit 0
fi

: "${REPO:?owner/name}" "${SHA:?the commit to test}"
[[ $SHA =~ ^[0-9a-f]{40}$ ]] || { echo "SHA is not a commit: $SHA" >&2; exit 2; }
GPU_POOL=${GPU_POOL:-'["NVIDIA GeForce RTX 4090", "NVIDIA L4"]'}
name="$PREFIX-${GITHUB_RUN_ID:-$$}-${GITHUB_RUN_ATTEMPT:-0}"
work=$(mktemp -d)
pod=""

ssh-keygen -q -t ed25519 -N "" -C "$name" -f "$work/key"
runpodctl ssh add-key --key "$(cat "$work/key.pub")" >/dev/null

finish() {
    status=$?
    [ -z "$pod" ] || runpodctl pod delete "$pod" >/dev/null || echo "::warning::pod $pod was not deleted" >&2
    runpodctl ssh remove-key --fingerprint "$(ssh-keygen -lf "$work/key.pub" | awk '{print $2}')" >/dev/null || true
    rm -rf "$work"
    exit "$status"
}
trap finish EXIT
trap 'exit 130' INT TERM

# The first card of the pool that can be had.  A pod that was made and did not come up is not kept.
while read -r gpu; do
    echo "::group::renting: $gpu"
    if runpodctl pod create --name "$name" --template-id "$TEMPLATE" --gpu-id "$gpu" --container-disk-in-gb 40 \
        --wait --wait-timeout 10m >"$work/pod.json" 2>"$work/pod.err"; then
        pod=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["id"])' "$work/pod.json")
        echo "::endgroup::"
        break
    fi
    cat "$work/pod.err" >&2
    failed=$(python3 -c '
import json, sys
try:
    print(json.loads(open(sys.argv[1]).read().strip().splitlines()[-1]).get("id", ""))
except (ValueError, IndexError):
    pass' "$work/pod.err")
    [ -z "$failed" ] || runpodctl pod delete "$failed" >/dev/null || true
    echo "::endgroup::"
done < <(python3 -c 'import json, sys; print("\n".join(json.loads(sys.argv[1])))' "$GPU_POOL")
[ -n "$pod" ] || { echo "::error::no card of the pool could be had: $GPU_POOL" >&2; exit 1; }

runpodctl ssh info "$pod" >"$work/ssh.json"
read -r ip port < <(python3 -c 'import json, sys; d = json.load(open(sys.argv[1])); print(d["ip"], d["port"])' "$work/ssh.json")
on_pod() {
    ssh -i "$work/key" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR \
        -o ServerAliveInterval=30 -o ConnectTimeout=30 -p "$port" "root@$ip" "$@"
}

# The commit, fetched by trusted git before any of its code runs.  A pull request's head is fetched as that,
# since a fork's commit is in no branch of this repository; either way what is checked out is SHA or nothing.
ref=${PR:+refs/pull/$PR/head}
auth=()
[ -z "${GITHUB_TOKEN:-}" ] || auth=(-c "http.extraheader=AUTHORIZATION: basic $(printf 'x-access-token:%s' "$GITHUB_TOKEN" | base64 -w0)")
echo "::group::the commit, on $(on_pod nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
on_pod "git init -q /cesium && cd /cesium && git ${auth[*]@Q} fetch -q --depth 1 https://github.com/$REPO ${ref:-$SHA} \
    && test \"\$(git rev-parse FETCH_HEAD)\" = $SHA && git checkout -q FETCH_HEAD"
echo "::endgroup::"

# The suite: the commit's own.  Its exit is this script's.
on_pod "cd /cesium && timeout ${LIMIT_MINUTES}m bash scripts/pod_setup.sh"
