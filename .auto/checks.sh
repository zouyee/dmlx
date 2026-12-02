#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# 1. Fast targeted Zig unit tests (full `make test` runs at final verification)
zig build test-lib -Dtest-filter=DFlash2 2>&1 | tail -20
zig build test-lib -Dtest-filter=speculative 2>&1 | tail -20
zig build test-lib -Dtest-filter=accept 2>&1 | tail -20

# 2. If Metal kernel C/ObjC sources were touched, run kernel tests too
if git diff --name-only HEAD | grep -qE '\.(metal|m|c)$|src/metal_infer/'; then
  bash scripts/run_kernel_tests.sh 2>&1 | tail -40
fi

# 3. Verify last_run.json output correctness, greedy exactness, and memory ceiling
python3 - "/tmp/dmlx_auto_last_run.json" "/tmp/dmlx_auto_golden_greedy.json" <<'PY'
import json, sys
from pathlib import Path

run_path = Path(sys.argv[1])
golden_path = Path(sys.argv[2])
if not run_path.exists():
    print("FAIL: missing .auto/last_run.json", file=sys.stderr)
    sys.exit(1)

data = json.loads(run_path.read_text(encoding="utf-8"))
rss = float(data.get("peak_rss_gb", 0.0))
if rss > 34.0:
    print(f"FAIL: peak_rss_gb={rss:.2f} exceeds 34.0 GB safety ceiling", file=sys.stderr)
    sys.exit(1)

cases = {c["id"]: c for c in data.get("cases", [])}
required = ["short_greedy", "short_sampled", "ctx2k_greedy", "ctx8k_sampled"]
for cid in required:
    if cid not in cases:
        print(f"FAIL: missing case {cid}", file=sys.stderr)
        sys.exit(1)
    c = cases[cid]
    if c.get("completion_tokens", 0) < 64:
        print(f"FAIL: {cid} produced only {c.get('completion_tokens')} tokens", file=sys.stderr)
        sys.exit(1)
    combined = (c.get("text") or "") + (c.get("reasoning") or "")
    if len(combined.strip()) < 100:
        print(f"FAIL: {cid} produced degenerate/empty output", file=sys.stderr)
        sys.exit(1)

if golden_path.exists():
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    for cid, g in golden.items():
        if cid not in cases:
            continue
        got = cases[cid]["text"]
        exp = g["text"]
        if got != exp:
            idx = 0
            while idx < len(got) and idx < len(exp) and got[idx] == exp[idx]:
                idx += 1
            print(
                f"FAIL: greedy exactness mismatch on {cid} at char {idx}\n"
                f"  got: {got[max(0, idx-30):idx+60]!r}\n"
                f"  exp: {exp[max(0, idx-30):idx+60]!r}",
                file=sys.stderr,
            )
            sys.exit(1)
else:
    # First passing run saves golden greedy reference (must match plain greedy)
    golden = {
        cid: {
            "text": cases[cid]["text"],
            "reasoning": cases[cid]["reasoning"],
            "completion_tokens": cases[cid]["completion_tokens"],
        }
        for cid in required
        if cases[cid]["temperature"] == 0.0
    }
    golden_path.write_text(json.dumps(golden, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved golden greedy reference to {golden_path}")

print(f"CHECKS OK: peak_rss={rss:.2f}GB, {len(cases)} cases verified")
PY
