#!/bin/bash
# A server and its playground, in one command; Ctrl-C stops both.
#
#     playground/start.sh nvidia/personaplex-7b-v1 [any other argument of `cesium serve`]
#
# PORT is the server's (8000), PLAYGROUND_PORT the pages' (7860).
set -euo pipefail
[ $# -ge 1 ] || { echo "usage: $0 <model> [cesium serve arguments]" >&2; exit 2; }
PORT=${PORT:-8000}
PLAYGROUND_PORT=${PLAYGROUND_PORT:-7860}
here=$(cd "$(dirname "$0")" && pwd)

cesium serve "$@" --port "$PORT" &
server=$!
trap 'kill $server 2>/dev/null; wait $server 2>/dev/null' EXIT

until curl -fsS "http://localhost:$PORT/health" >/dev/null 2>&1; do
    kill -0 $server 2>/dev/null || { echo "the server stopped before it was ready" >&2; exit 1; }
    sleep 1
done
python "$here/app.py" --api-base "http://localhost:$PORT" --port "$PLAYGROUND_PORT"
