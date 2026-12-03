# DFlash2 Draft Profiling Implementation Plan

> **Status:** Superseded after execution found that the active path is `df2DraftTreeNative`, not the MLX block path. The logs remain valid negative evidence; use the revised native spec for subsequent work.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce two validated DFlash2 greedy draft profiles and a stability-checked component summary without modifying production code.

**Architecture:** Reuse the existing `DMLX_DF2_PROF` instrumentation and four-case benchmark. Associate server profile lines with requests through the sequential `RequestLog` records, calculate the selector/sync residual explicitly, and emit one JSON summary containing medians, ranges, stability, and the next design route.

**Tech Stack:** Zig 0.16+, existing Bash benchmark harness, Python 3 standard library, JSON logs.

---

## File Map

- Create `artifacts/dflash2_draft_profiling_20261203/baseline.txt`: source and performance baseline references.
- Create `artifacts/dflash2_draft_profiling_20261203/build.log`: ReleaseFast build output.
- Create `artifacts/dflash2_draft_profiling_20261203/run{1,2}_{console,server}.log` and `run{1,2}_run.json`: untouched measurement outputs.
- Create `artifacts/dflash2_draft_profiling_20261203/checks.log`: output, greedy, and memory checks.
- Create `artifacts/dflash2_draft_profiling_20261203/profile_summary.json`: parsed evidence and route decision.
- Do not modify any file under `src/`, model weights, ANE, or the main worktree.

### Task 1: Confirm Baseline and Build

**Files:**
- Create: `artifacts/dflash2_draft_profiling_20261203/baseline.txt`
- Create: `artifacts/dflash2_draft_profiling_20261203/build.log`

- [ ] **Step 1: Verify branch, source cleanliness, and HEAD**

Run:

```bash
git branch --show-current
git rev-parse HEAD
git status --short
git diff -- src
```

Expected: branch `autoresearch/qwen38-dflash2-20261202`, HEAD includes approved spec commit `55d4089`, no `src/` diff. The previously retained `artifacts/qwen38_native_staged_qmm_20261203/` may remain untracked; it is raw evidence, not a source change.

- [ ] **Step 2: Record the baseline**

Run:

```bash
mkdir -p artifacts/dflash2_draft_profiling_20261203
{
  echo "service_baseline=b22fdd9"
  echo "spec=docs/superpowers/specs/2026-12-03-dflash2-draft-profiling-design.md"
  echo "short_greedy_tok_s=46.98,47.07"
  echo "splash_short_greedy_tok_s=49.71"
  echo "core_gmean_tok_s=44.50,44.76"
  echo "draft_ms=11.65,11.88"
  echo "verify_ms=81.9"
  echo "emit_per_verify=4.0"
  git rev-parse HEAD
} > artifacts/dflash2_draft_profiling_20261203/baseline.txt
```

Expected: baseline file contains the approved thresholds and current HEAD.

- [ ] **Step 3: Build the unchanged production source**

Run:

```bash
set -o pipefail
zig build -Doptimize=ReleaseFast 2>&1 | tee artifacts/dflash2_draft_profiling_20261203/build.log
```

Expected: exit 0. The known mlx-c `/opt/homebrew` fallback warning is acceptable; compilation errors are not.

### Task 2: Capture Two Complete Profiles

**Files:**
- Create: `artifacts/dflash2_draft_profiling_20261203/run1_console.log`
- Create: `artifacts/dflash2_draft_profiling_20261203/run1_server.log`
- Create: `artifacts/dflash2_draft_profiling_20261203/run1_run.json`
- Create: `artifacts/dflash2_draft_profiling_20261203/run2_console.log`
- Create: `artifacts/dflash2_draft_profiling_20261203/run2_server.log`
- Create: `artifacts/dflash2_draft_profiling_20261203/run2_run.json`

- [ ] **Step 1: Run and preserve profile run 1**

Ensure no other dmlx server or GPU benchmark is running, then run:

```bash
set -o pipefail
DMLX_DF2_PROF=1 ./.auto/measure.sh 2>&1 | tee artifacts/dflash2_draft_profiling_20261203/run1_console.log
cp /tmp/dmlx_auto_last_server.log artifacts/dflash2_draft_profiling_20261203/run1_server.log
cp /tmp/dmlx_auto_last_run.json artifacts/dflash2_draft_profiling_20261203/run1_run.json
```

Expected: all four core cases complete with 256 tokens each, the server log contains `DF2 block` lines, and the JSON is copied before run 2.

- [ ] **Step 2: Run and preserve profile run 2**

Run the same commands with the run 2 output names:

```bash
set -o pipefail
DMLX_DF2_PROF=1 ./.auto/measure.sh 2>&1 | tee artifacts/dflash2_draft_profiling_20261203/run2_console.log
cp /tmp/dmlx_auto_last_server.log artifacts/dflash2_draft_profiling_20261203/run2_server.log
cp /tmp/dmlx_auto_last_run.json artifacts/dflash2_draft_profiling_20261203/run2_run.json
```

Expected: all four cases complete again. Do not compare the profile tok/s with the normal baseline; the instrumentation forces synchronization.

### Task 3: Validate Output, Greedy Exactness, and Memory

**Files:**
- Create: `artifacts/dflash2_draft_profiling_20261203/checks.log`

- [ ] **Step 1: Run the existing checks against run 2**

Run:

```bash
set -o pipefail
./.auto/checks.sh 2>&1 | tee artifacts/dflash2_draft_profiling_20261203/checks.log
```

Expected: `CHECKS OK`, both greedy cases match the existing golden, all four cases are non-degenerate, and peak RSS <=34 GB. A failure stops route selection; do not discard the failing run or substitute a shorter prompt.

### Task 4: Parse Requests and Produce the Stability Decision

**Files:**
- Create: `artifacts/dflash2_draft_profiling_20261203/profile_summary.json`

- [ ] **Step 1: Validate request mapping and summarize short greedy**

Run this complete parser from the worktree:

```bash
python3 - <<'PY'
import json
import re
import statistics
import subprocess
from pathlib import Path

root = Path('artifacts/dflash2_draft_profiling_20261203')
out_path = root / 'profile_summary.json'
request_re = re.compile(r'\[RequestLog\].*?prompt_tokens=(\d+) generated_tokens=(\d+)')
profile_re = re.compile(r'DF2 block (total|fwd|lm_head|select) ([0-9.]+)ms')
expected = [(18, 7), (50, 256), (81, 256), (2178, 256), (8576, 256)]
components = ('fwd', 'lm_head', 'select_submit', 'sync_residual')


def stats(records, key):
    values = [r[key] for r in records]
    return {
        'median': round(statistics.median(values), 3),
        'min': round(min(values), 3),
        'max': round(max(values), 3),
    }


def parse_run(path):
    text = path.read_text()
    requests = list(request_re.finditer(text))
    observed = [(int(m.group(1)), int(m.group(2))) for m in requests]
    if observed != expected:
        raise ValueError(f'{path}: request mapping {observed} != {expected}')
    match = requests[1]
    segment = text[requests[0].end():match.start()]
    pending = {}
    records = []
    for line in segment.splitlines():
        found = profile_re.search(line)
        if not found:
            continue
        raw_key, raw_value = found.groups()
        value = float(raw_value)
        if raw_key == 'total':
            if set(pending) != {'fwd', 'lm_head', 'select_submit'}:
                raise ValueError(f'{path}: incomplete block before total: {pending}')
            record = dict(pending)
            record['total'] = value
            record['sync_residual'] = round(value - sum(pending.values()), 3)
            if record['sync_residual'] < 0:
                raise ValueError(f'{path}: negative residual: {record}')
            records.append(record)
            pending = {}
        else:
            key = 'select_submit' if raw_key == 'select' else raw_key
            if key in pending:
                raise ValueError(f'{path}: duplicate {key}')
            pending[key] = value
    if pending or not records:
        raise ValueError(f'{path}: missing or unterminated profile blocks')
    return {
        'request': {'prompt_tokens': 50, 'generated_tokens': 256},
        'blocks': len(records),
        'metrics': {key: stats(records, key) for key in (*components, 'total')},
        'largest_component': max(components, key=lambda key: statistics.median([r[key] for r in records])),
    }, records


def relative_difference(a, b):
    return abs(a - b) / max(a, b) if max(a, b) > 0 else 0.0


try:
    parsed = {}
    records = {}
    for run in ('run1', 'run2'):
        parsed[run], records[run] = parse_run(root / f'{run}_server.log')
    relative = {
        key: relative_difference(parsed['run1']['metrics'][key]['median'], parsed['run2']['metrics'][key]['median'])
        for key in components
    }
    stable = (
        parsed['run1']['largest_component'] == parsed['run2']['largest_component']
        and all(value <= 0.20 for value in relative.values())
    )
    combined_records = records['run1'] + records['run2']
    combined = {key: stats(combined_records, key) for key in (*components, 'total')}
    largest = max(components, key=lambda key: combined[key]['median'])
    routes = {
        'fwd': 'design_native_draft_forward_reduction',
        'lm_head': 'design_draft_lm_head_selector_reduction',
        'select_submit': 'profile_selector_submission_in_detail',
        'sync_residual': 'split_selector_eval_sync_and_readback',
    }
    if not stable:
        decision = 'unstable_no_route'
    elif combined[largest]['median'] < 5.0:
        decision = 'no_single_component_with_5ms_headroom'
    else:
        decision = routes[largest]
    summary = {
        'source_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'request_mapping': ['warmup', 'short_greedy', 'short_sampled', 'ctx2k_greedy', 'ctx8k_sampled'],
        'runs': parsed,
        'combined_short_greedy': {'blocks': len(combined_records), 'metrics': combined},
        'stability': {
            'stable': stable,
            'relative_median_differences': {key: round(value, 4) for key, value in relative.items()},
            'same_largest_component': parsed['run1']['largest_component'] == parsed['run2']['largest_component'],
        },
        'largest_component': largest,
        'decision': decision,
    }
    out_path.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    raise SystemExit(0 if stable else 2)
except Exception as exc:
    summary = {'decision': 'measurement_error', 'error': str(exc)}
    out_path.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    raise SystemExit(2)
PY
```

Expected: JSON identifies warmup plus the four exact core request shapes, has nonzero short-greedy block counts in both runs, no negative residual, and ends with a route decision. Exit 0 means stable. Exit 2 with `unstable_no_route` or `measurement_error` is a stop result, not permission to guess a route.

- [ ] **Step 2: Apply the decision without implementing an optimization**

Read `profile_summary.json` and use only these mappings:

- `design_native_draft_forward_reduction`: next spec covers low-register native draft forward or structural fusion.
- `design_draft_lm_head_selector_reduction`: next spec covers draft lm_head/selector while preserving dynamic vocabulary tiers and sampling.
- `split_selector_eval_sync_and_readback`: next spec adds diagnostic timing before considering lazy/predraft.
- `no_single_component_with_5ms_headroom`: stop the draft route and report the evidence.
- `unstable_no_route` or `measurement_error`: report the measurement problem and do not select an optimization.

Expected: no source edit and no performance claim. The subsequent optimization, if any, requires its own approved spec and plan.

### Task 5: Final Scope and Artifact Verification

**Files:**
- Read: `artifacts/dflash2_draft_profiling_20261203/profile_summary.json`

- [ ] **Step 1: Confirm no production or main-worktree changes**

Run:

```bash
git status --short --branch
git diff -- src
ls -1 artifacts/dflash2_draft_profiling_20261203
```

Expected: only documentation commits and untracked raw artifacts; no `src/` diff. Keep all logs and JSON as evidence. Do not merge to main.

- [ ] **Step 2: Report the measured conclusion**

Report the two largest component medians, both runs' block counts, stability differences, the exact `decision`, and artifact path. Clearly separate profile-inflated timings from normal decode tok/s. If the decision is unstable or an error, state that no optimization route was selected.
