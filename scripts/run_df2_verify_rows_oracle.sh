#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT=artifacts/dflash2_verify_rows_oracle_20261204
MODEL_DIR=/Users/zouyee/models/Qwen3.8-27B-4bit
DFLASH2_DIR=/Users/zouyee/.cache/huggingface/hub/models--z-lab--Qwen3.8-27B-DFlash2/snapshots/50307d4c4cde6860d4eee73e2547cd786fe8e8a4
PORT=19253
mkdir -p "$OUT"
zig build -Doptimize=ReleaseFast
DMLX_QWEN38_DFLASH2_DIR="$DFLASH2_DIR" \
DMLX_WARMUP_MAX_TOKENS=0 \
DMLX_DF2_ROUND_TRACE=1 \
  zig-out/bin/dmlx serve \
  --model "$MODEL_DIR" \
  --speculative-mtp 7 \
  --prefix-cache-entries 0 \
  --prefix-cache-mb 0 \
  --system-mem-guard 0 \
  --port "$PORT" > "$OUT/server.log" 2>&1 &
PID=$!
cleanup() {
  kill -TERM "$PID" 2>/dev/null || true
  wait "$PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
READY=0
for _ in $(seq 1 240); do
  if ! kill -0 "$PID" 2>/dev/null; then
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 0.5
done
if [[ "$READY" -ne 1 ]]; then
  exit 1
fi
MODEL_ID=$(python3 -c "import json,urllib.request; d=json.loads(urllib.request.urlopen('http://127.0.0.1:$PORT/v1/models').read()); print(d['data'][0]['id'])")
OUT="$OUT" URL="http://127.0.0.1:$PORT" MODEL_ID="$MODEL_ID" python3 - <<'PY'
import importlib.util
import json
import os
from pathlib import Path

spec = importlib.util.spec_from_file_location("bench", ".auto/bench_qwen38_df2.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
url = os.environ["URL"]
model = os.environ["MODEL_ID"]
warmup = {
    "id": "warmup",
    "temperature": 0.0,
    "seed": 42,
    "thinking": False,
    "max_tokens": 32,
    "messages": [{"role": "user", "content": "Say hello in five words."}],
}
bench.stream_chat_request(url, model, warmup)
result = bench.stream_chat_request(url, model, bench.build_cases("core")[0])
Path(os.environ["OUT"], "short_result.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({k: result[k] for k in ("completion_tokens", "decode_tok_s", "ttft_ms")}, indent=2))
PY
python3 scripts/analyze_df2_verify_rows.py \
  --log "$OUT/server.log" \
  --result "$OUT/short_result.json" \
  --out "$OUT/oracle_verdict.json" 2>&1 | tee "$OUT/analysis.log"
