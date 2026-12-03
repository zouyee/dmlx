#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT=artifacts/qwen38_verify_table16_qmm_20261204
mkdir -p "$OUT"
clang -fobjc-arc -O2 -Wall -Wextra -I. \
  -framework Foundation -framework Metal \
  tests/test_qwen38_table16_qmm.m -o "$OUT/test_qwen38_table16_qmm"
"$OUT/test_qwen38_table16_qmm" --arm correctness 2>&1 | tee "$OUT/correctness.log"
for metric in qmm total; do
  for item in a1:plain b1:table16 b2:table16 a2:plain; do
    run=${item%%:*}; arm=${item##*:}
    "$OUT/test_qwen38_table16_qmm" --arm "${arm}-${metric}" 2>&1 | tee "$OUT/${metric}_${run}.log"
  done
done
python3 - <<'PY'
import json
import statistics
from pathlib import Path

p = Path('artifacts/qwen38_verify_table16_qmm_20261204')

def last_json(name):
    lines = (p / f'{name}.log').read_text().splitlines()
    return json.loads(next(line for line in reversed(lines) if line.startswith('{"arm"')))

names = tuple(f'{metric}_{run}' for metric in ('qmm', 'total') for run in ('a1', 'b1', 'b2', 'a2'))
r = {name: last_json(name) for name in names}
a = {f'{metric}_ms': statistics.median(r[f'{metric}_{run}']['ms'] for run in ('a1', 'a2')) for metric in ('qmm', 'total')}
b = {f'{metric}_ms': statistics.median(r[f'{metric}_{run}']['ms'] for run in ('b1', 'b2')) for metric in ('qmm', 'total')}
reduction = {key: 100 * (a[key] - b[key]) / a[key] for key in a}
spread = {f'{metric}_ms': abs(r[f'{metric}_a1']['ms'] - r[f'{metric}_a2']['ms']) for metric in ('qmm', 'total')}
improvement = {key: a[key] - b[key] for key in a}
gates = {
    'qmm_reduction_gte_10pct': reduction['qmm_ms'] >= 10,
    'total_reduction_gte_5pct': reduction['total_ms'] >= 5,
    'qmm_improvement_above_spread': improvement['qmm_ms'] > spread['qmm_ms'],
    'total_improvement_above_spread': improvement['total_ms'] > spread['total_ms'],
    'candidate_cpu_rms_gate': r['qmm_b1']['candidate_cpu_rms'] <= max(1.25 * r['qmm_b1']['baseline_cpu_rms'], 1e-6),
    'candidate_cpu_max_gate': r['qmm_b1']['candidate_cpu_max'] <= max(1.25 * r['qmm_b1']['baseline_cpu_max'], 1e-4),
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
