#!/bin/bash
# ABBA A/B of one bench case with a fresh server per sample.
# Usage: scripts/ab_ctx2k.sh BIN_A BIN_B ROUNDS OUT_DIR [CASE_ID]
set -euo pipefail
trap 'pkill -f "[s]erve --model" 2>/dev/null || true' EXIT
BIN_A="$1"; BIN_B="$2"; ROUNDS="$3"; OUT="$4"; CASE="${5:-ctx2k_greedy}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="/Users/zouyee/models/Qwen3.8-27B-4bit"
DFLASH2_DIR="/Users/zouyee/.cache/huggingface/hub/models--z-lab--Qwen3.8-27B-DFlash2/snapshots/50307d4c4cde6860d4eee73e2547cd786fe8e8a4"
PORT=19150
COOLDOWN="${AB_COOLDOWN_S:-30}"
mkdir -p "$OUT"

sample() {
  local arm="$1" bin="$2" idx="$3"
  pkill -f "[s]erve --model" 2>/dev/null || true
  sleep "$COOLDOWN"
  if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null; then echo "port $PORT busy" >&2; exit 1; fi
  DMLX_QWEN38_DFLASH2_DIR="$DFLASH2_DIR" DMLX_WARMUP_MAX_TOKENS=0 \
    "$bin" serve --model "$MODEL_DIR" --speculative-mtp 7 \
    --prefix-cache-entries 0 --prefix-cache-mb 0 --system-mem-guard 0 \
    --port "$PORT" >"$OUT/server_${arm}_${idx}.log" 2>&1 &
  local pid=$!
  for _ in $(seq 1 240); do
    curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && break
    sleep 0.5
  done
  python3 - "$PORT" "$CASE" "$arm" "$idx" >>"$OUT/samples.jsonl" <<'EOF'
import json, sys
sys.path.insert(0, ".auto")
import bench_qwen38_df2 as b
port, case_id, arm, idx = sys.argv[1:5]
url = f"http://127.0.0.1:{port}"
b.stream_chat_request(url, "m", {"id": "warmup", "temperature": 0.0, "seed": 1, "thinking": False,
    "max_tokens": 8, "messages": [{"role": "user", "content": "Hi"}]})
case = [c for c in b.build_cases("core") if c["id"] == case_id][0]
r = b.stream_chat_request(url, "m", case, timeout_s=900.0)
print(json.dumps({"arm": arm, "idx": idx, "ttft_ms": r["ttft_ms"], "decode_tok_s": r["decode_tok_s"]}))
EOF
  kill "$pid"; wait "$pid" 2>/dev/null || true
  tail -1 "$OUT/samples.jsonl"
}

cd "$ROOT"
for i in $(seq 1 "$ROUNDS"); do
  sample A "$BIN_A" "$i"; sample B "$BIN_B" "$i"
  sample B "$BIN_B" "$i"b; sample A "$BIN_A" "$i"b
done
python3 - "$OUT/samples.jsonl" <<'EOF'
import json, statistics as s, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
for arm in ("A", "B"):
    r = [x for x in rows if x["arm"] == arm]
    d = [x["decode_tok_s"] for x in r]; t = [x["ttft_ms"] for x in r]
    print(f"{arm} n={len(r)} decode median={s.median(d):.2f} min={min(d):.2f} max={max(d):.2f} "
          f"ttft median={s.median(t):.1f}")
EOF
