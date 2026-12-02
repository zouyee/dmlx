#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODEL_DIR="/Users/zouyee/models/Qwen3.8-27B-4bit"
DFLASH2_DIR="/Users/zouyee/.cache/huggingface/hub/models--z-lab--Qwen3.8-27B-DFlash2/snapshots/50307d4c4cde6860d4eee73e2547cd786fe8e8a4"
PORT=19150
SERVER_LOG="/tmp/dmlx_auto_last_server.log"
JSON_OUT="/tmp/dmlx_auto_last_run.json"
SERVER_PID=""

cleanup() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 0.3
    done
    kill -KILL "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "TIMING start build"
zig build -Doptimize=ReleaseFast
echo "TIMING end build"

sleep 15
echo "TIMING start server_load"
DMLX_QWEN38_DFLASH2_DIR="$DFLASH2_DIR" \
DMLX_WARMUP_MAX_TOKENS=0 \
  "$ROOT/zig-out/bin/dmlx" serve \
  --model "$MODEL_DIR" \
  --speculative-mtp 7 \
  --prefix-cache-entries 0 \
  --prefix-cache-mb 0 \
  --system-mem-guard 0 \
  --port "$PORT" \
  >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!

READY=0
for _ in $(seq 1 240); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "ERROR: dmlx server exited prematurely" >&2
    tail -40 "$SERVER_LOG" >&2
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 0.5
done
if [[ "$READY" -ne 1 ]]; then
  echo "ERROR: dmlx server did not become ready" >&2
  tail -40 "$SERVER_LOG" >&2
  exit 1
fi
echo "TIMING end server_load"

MODEL_ID="$(python3 -c "import json,urllib.request; d=json.loads(urllib.request.urlopen('http://127.0.0.1:$PORT/v1/models').read()); print(d['data'][0]['id'])")"

python3 "$ROOT/.auto/bench_qwen38_df2.py" \
  --url "http://127.0.0.1:$PORT" \
  --model "$MODEL_ID" \
  --mode core \
  --pid "$SERVER_PID" \
  --dmlx-log "$SERVER_LOG" \
  --json-out "$JSON_OUT" \
  --emit-metrics
