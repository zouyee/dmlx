#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT=artifacts/qwen38_prefill_staged_qmm_20261204
mkdir -p "$OUT"
zig build -Doptimize=ReleaseFast 2>&1 | tee "$OUT/build.log"
for item in a1:stock b1:candidate b2:candidate a2:stock; do
  run=${item%%:*}; arm=${item##*:}
  zig build run-bench-prefill-staged -Doptimize=ReleaseFast -- --arm "$arm" \
    2>&1 | tee "$OUT/${run}.log"
done
python3 - <<'PY'
import json
import statistics
from pathlib import Path

p = Path('artifacts/qwen38_prefill_staged_qmm_20261204')

def read(name):
    lines = (p / f'{name}.log').read_text().splitlines()
    return json.loads(next(x for x in reversed(lines) if x.startswith('{"arm"')))

r = {name: read(name) for name in ('a1', 'b1', 'b2', 'a2')}
a = statistics.median(r[x]['ms'] for x in ('a1', 'a2'))
b = statistics.median(r[x]['ms'] for x in ('b1', 'b2'))
spread = abs(r['a1']['ms'] - r['a2']['ms'])
improvement = a - b
reduction = 100 * improvement / a
gates = {
    'reduction_gte_20pct': reduction >= 20,
    'improvement_above_spread': improvement > spread,
    'candidate_cpu_rms_gate': r['b1']['candidate_cpu_rms'] <= max(1.25 * r['b1']['stock_cpu_rms'], 1e-6),
    'candidate_cpu_max_gate': r['b1']['candidate_cpu_max'] <= max(1.25 * r['b1']['stock_cpu_max'], 1e-4),
}
verdict = {
    'runs': r,
    'a_median_ms': a,
    'b_median_ms': b,
    'reduction_pct': reduction,
    'improvement_ms': improvement,
    'baseline_spread_ms': spread,
    'gates': gates,
    'decision': 'GO' if all(gates.values()) else 'NO_GO',
}
(p / 'verdict.json').write_text(json.dumps(verdict, indent=2) + '\n')
print(json.dumps(verdict, indent=2))
PY
