#!/bin/bash
# Resident ANE FFN memory gates (plan 2026-12-06 tasks 1-2).
# Usage: scripts/test_ane_resident_ffn.sh resident|cycle
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT=artifacts/ane_resident_ffn_split_20261206
BIN=artifacts/ane_dynamic_ffn_probe_20261203/test_ane_dynamic_ffn
mkdir -p "$OUT"
if pgrep -f "[s]erve --model" >/dev/null; then echo "a server is running" >&2; exit 1; fi
clang -fobjc-arc -O2 -Wall -Wextra -framework Foundation -framework IOSurface -framework Metal \
  tests/test_ane_dynamic_ffn.m -o "$BIN"

aned_kib() { ps -A -o rss=,comm= | awk '/aned/ {s += $1} END {print s + 0}'; }

case "${1:-}" in
resident)
  base=$(aned_kib)
  rc=0; "$BIN" --resident 2000 > "$OUT/resident.log" || rc=$?
  sleep 1; a1=$(aned_kib); sleep 4; a5=$(aned_kib); sleep 5; a10=$(aned_kib)
  python3 - "$OUT/resident.log" "$base" "$a1" "$a5" "$a10" "$rc" > "$OUT/resident_verdict.json" <<'EOF'
import json, re, sys
log, base, a1, a5, a10, rc = sys.argv[1], *map(int, sys.argv[2:])
text = open(log).read()
loaded = int(re.search(r"loaded_aned_rss_kib=(\d+)", text).group(1))
series = [int(x) for x in re.findall(r"evals=\d+ aned_rss_kib=(\d+)", text)]
growth_mib = (max(series) - loaded) / 1024
half = len(series) // 2
monotonic = series[-1] > series[half] > series[0]
after_exit_mib = (a10 - base) / 1024
go = rc == 0 and growth_mib <= 16 and not monotonic and after_exit_mib <= 2
print(json.dumps({"probe_rc": rc, "base_kib": base, "loaded_kib": loaded, "series_kib": series,
    "growth_mib": round(growth_mib, 3), "monotonic": monotonic,
    "after_exit_kib": [a1, a5, a10], "after_exit_10s_mib": round(after_exit_mib, 3),
    "decision": "GO" if go else "NO_GO"}, indent=1))
EOF
  cat "$OUT/resident_verdict.json"
  ;;
cycle)
  : > "$OUT/cycle.log"
  for i in $(seq 1 21); do
    echo "cycle=$i base_kib=$(aned_kib)" >> "$OUT/cycle.log"
    [ "$i" -eq 21 ] && break
    "$BIN" --resident 64 > /dev/null
    sleep 10
  done
  python3 - "$OUT/cycle.log" > "$OUT/cycle_verdict.json" <<'EOF'
import json, re, sys
b = [int(x) for x in re.findall(r"base_kib=(\d+)", open(sys.argv[1]).read())]
g = (b[-1] - b[0]) / 1024
print(json.dumps({"bases_kib": b, "total_growth_mib": round(g, 3), "decision": "GO" if g <= 16 else "NO_GO"}, indent=1))
EOF
  cat "$OUT/cycle_verdict.json"
  ;;
*) echo "usage: $0 resident|cycle" >&2; exit 1 ;;
esac
