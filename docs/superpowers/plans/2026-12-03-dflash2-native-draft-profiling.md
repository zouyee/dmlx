# DFlash2 Native Draft Profiling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Instrument the active native DFlash2 draft path, validate two complete runs, and decide whether the next design targets Metal internals or host-side codebook/tree work.

**Architecture:** Add timing only around existing calls in `df2DraftTreeNative`; do not change Metal dispatch or synchronization. Parse one `[DF2_NATIVE_PROF]` record per draft block, validate request ownership and accounting, then compare two runs using the approved 20% stability rule. Splash's GPU selector is a reference for the host-heavy outcome, not code copied blindly into a different tree policy.

**Tech Stack:** Zig 0.16+, Objective-C native engine through its unchanged ABI, Python 3 standard library, Bash, JSON.

---

## File Map

- Modify `src/model_registry.zig:1139-1216`: opt-in timing and one diagnostic line per native draft call; no algorithm changes.
- Create `artifacts/dflash2_native_draft_profiling_20261203/`: baseline, build, two runs, checks, tests, and `profile_summary.json`.
- Reference only: `/Users/zouyee/work/code/splash/runtime/ops/DraftSelector.cpp:132-147` and `/Users/zouyee/work/code/splash/runtime/metal/kernels/decode/sampling.metal:1270-1353,1615-1684`.
- Do not modify `src/metal_infer/`, Splash, model weights, vocabulary tiers, acceptance, ANE, or main.

### Task 1: Add Native Host-Path Instrumentation

**Files:**
- Modify: `src/model_registry.zig:1139-1216`

- [ ] **Step 1: Add an elapsed-milliseconds helper**

Immediately after `df2Now()`, add:

```zig
fn df2Ms(start: i128, end: i128) f64 {
    return @as(f64, @floatFromInt(end - start)) / 1e6;
}
```

- [ ] **Step 2: Time the existing native call boundaries**

At the start of `df2DraftTreeNative`, before `const eng = ...`, add:

```zig
const prof = std.c.getenv("DMLX_DF2_PROF") != null;
const t0 = if (prof) df2Now() else 0;
```

Immediately before the existing `var front` declaration, add:

```zig
const t1 = if (prof) df2Now() else 0;
```

Immediately after the `if (rc != 0)` check, add:

```zig
const t2 = if (prof) df2Now() else 0;
```

Immediately before the existing direct `return qwen38_dflash2.selectTreeBestFirstHost(`, replace that return with:

```zig
const t3 = if (prof) df2Now() else 0;
const tree = try qwen38_dflash2.selectTreeBestFirstHost(
```

Keep the existing argument list and closing `);` unchanged, then add:

```zig
if (prof) {
    const t4 = df2Now();
    std.debug.print(
        "[DF2_NATIVE_PROF] setup_ms={d:.3} native_front_ms={d:.3} front_gpu_ms={d:.3} codebook_ms={d:.3} tree_select_ms={d:.3} host_total_ms={d:.3} vocab_split={d}\n",
        .{
            df2Ms(t0, t1),
            df2Ms(t1, t2),
            front.gpu_ms,
            df2Ms(t2, t3),
            df2Ms(t3, t4),
            df2Ms(t0, t4),
            vocab_split,
        },
    );
}
return tree;
```

Do not add `eval`, command-buffer flushes, allocations, or changes to the selector arguments. The only normal-path addition is one environment lookup.

- [ ] **Step 3: Check formatting and build**

Run:

```bash
mkdir -p artifacts/dflash2_native_draft_profiling_20261203
zig fmt --check src/model_registry.zig
set -o pipefail
zig build -Doptimize=ReleaseFast 2>&1 | tee artifacts/dflash2_native_draft_profiling_20261203/build.log
```

Expected: formatting and build exit 0. If formatting fails, run `zig fmt src/model_registry.zig`, inspect the diff, and rerun this step.

### Task 2: Capture Two Native Profiles

**Files:**
- Create: `artifacts/dflash2_native_draft_profiling_20261203/run1_{console,server}.log`
- Create: `artifacts/dflash2_native_draft_profiling_20261203/run1_run.json`
- Create: `artifacts/dflash2_native_draft_profiling_20261203/run2_{console,server}.log`
- Create: `artifacts/dflash2_native_draft_profiling_20261203/run2_run.json`

- [ ] **Step 1: Record source and Splash references**

Run:

```bash
{
  echo "service_baseline=b22fdd9"
  echo "short_greedy_tok_s=46.98,47.07"
  echo "splash_short_greedy_tok_s=49.71"
  echo "draft_ms=11.65,11.88"
  echo "splash_gpu_selector=runtime/ops/DraftSelector.cpp:132-147"
  echo "splash_gpu_tree=runtime/metal/kernels/decode/sampling.metal:1615"
  git rev-parse HEAD
} > artifacts/dflash2_native_draft_profiling_20261203/baseline.txt
```

Expected: file records the baseline and read-only Splash references.

- [ ] **Step 2: Run and preserve run 1**

With no other dmlx server or GPU benchmark running:

```bash
set -o pipefail
DMLX_DF2_PROF=1 ./.auto/measure.sh 2>&1 | tee artifacts/dflash2_native_draft_profiling_20261203/run1_console.log
cp /tmp/dmlx_auto_last_server.log artifacts/dflash2_native_draft_profiling_20261203/run1_server.log
cp /tmp/dmlx_auto_last_run.json artifacts/dflash2_native_draft_profiling_20261203/run1_run.json
```

Expected: all four core cases finish, and server log contains `[DF2_NATIVE_PROF]` records.

- [ ] **Step 3: Run and preserve run 2**

```bash
set -o pipefail
DMLX_DF2_PROF=1 ./.auto/measure.sh 2>&1 | tee artifacts/dflash2_native_draft_profiling_20261203/run2_console.log
cp /tmp/dmlx_auto_last_server.log artifacts/dflash2_native_draft_profiling_20261203/run2_server.log
cp /tmp/dmlx_auto_last_run.json artifacts/dflash2_native_draft_profiling_20261203/run2_run.json
```

Expected: all four cases finish again with nonzero native profile counts.

### Task 3: Verify Behavior and Tests

**Files:**
- Create: `artifacts/dflash2_native_draft_profiling_20261203/checks.log`
- Create: `artifacts/dflash2_native_draft_profiling_20261203/dflash2_tests.log`
- Create: `artifacts/dflash2_native_draft_profiling_20261203/make_test.log`

- [ ] **Step 1: Run output, greedy, and memory checks**

```bash
set -o pipefail
./.auto/checks.sh 2>&1 | tee artifacts/dflash2_native_draft_profiling_20261203/checks.log
```

Expected: `CHECKS OK`, golden greedy exactness, non-degenerate output, and peak RSS <=34 GB.

- [ ] **Step 2: Run the focused DFlash2 tests**

```bash
set -o pipefail
zig build test-lib -Dtest-filter=DFlash2 2>&1 | tee artifacts/dflash2_native_draft_profiling_20261203/dflash2_tests.log
```

Expected: exit 0.

- [ ] **Step 3: Run the project test target**

```bash
set -o pipefail
make test 2>&1 | tee artifacts/dflash2_native_draft_profiling_20261203/make_test.log
```

Expected: exit 0. If only the previously documented global-state isolation failures recur, rerun each affected test independently, save output as `isolated_tests.log`, and report that the full target remains red for that pre-existing reason. Do not claim full-suite success in that case.

### Task 4: Parse Native Profiles and Select the Next Design Route

**Files:**
- Create: `artifacts/dflash2_native_draft_profiling_20261203/profile_summary.json`

- [ ] **Step 1: Parse exact request segments and native records**

Run:

```bash
python3 - <<'PY'
import collections
import json
import re
import statistics
import subprocess
from pathlib import Path

root = Path('artifacts/dflash2_native_draft_profiling_20261203')
out_path = root / 'profile_summary.json'
request_re = re.compile(r'\[RequestLog\].*?prompt_tokens=(\d+) generated_tokens=(\d+)')
profile_re = re.compile(
    r'\[DF2_NATIVE_PROF\] setup_ms=([0-9.]+) native_front_ms=([0-9.]+) '
    r'front_gpu_ms=([0-9.]+) codebook_ms=([0-9.]+) tree_select_ms=([0-9.]+) '
    r'host_total_ms=([0-9.]+) vocab_split=(\d+)'
)
expected = [(18, 7), (50, 256), (81, 256), (2178, 256), (8576, 256)]
components = ('setup_ms', 'native_front_ms', 'codebook_ms', 'tree_select_ms')


def stats(records, key):
    values = [r[key] for r in records]
    return {'median': round(statistics.median(values), 3), 'min': round(min(values), 3), 'max': round(max(values), 3)}


def parse_run(path):
    text = path.read_text()
    requests = list(request_re.finditer(text))
    observed = [(int(m.group(1)), int(m.group(2))) for m in requests]
    if observed != expected:
        raise ValueError(f'{path}: request mapping {observed} != {expected}')
    segment = text[requests[0].end():requests[1].start()]
    records = []
    for line in segment.splitlines():
        match = profile_re.search(line)
        if not match:
            continue
        values = match.groups()
        record = {
            'setup_ms': float(values[0]),
            'native_front_ms': float(values[1]),
            'front_gpu_ms': float(values[2]),
            'codebook_ms': float(values[3]),
            'tree_select_ms': float(values[4]),
            'host_total_ms': float(values[5]),
            'vocab_split': int(values[6]),
        }
        if any(record[key] < 0 for key in (*components, 'host_total_ms')):
            raise ValueError(f'{path}: negative component: {record}')
        records.append(record)
    if not records:
        raise ValueError(f'{path}: no native profile records in short greedy')
    return {
        'request': {'prompt_tokens': 50, 'generated_tokens': 256},
        'blocks': len(records),
        'metrics': {key: stats(records, key) for key in (*components, 'front_gpu_ms', 'host_total_ms')},
        'vocab_split_counts': dict(collections.Counter(str(r['vocab_split']) for r in records)),
        'largest_component': max(components, key=lambda key: statistics.median([r[key] for r in records])),
    }, records


def relative_difference(a, b):
    return abs(a - b) / max(a, b) if max(a, b) > 0 else 0.0


try:
    parsed, records = {}, {}
    for run in ('run1', 'run2'):
        parsed[run], records[run] = parse_run(root / f'{run}_server.log')
    for run in parsed:
        metrics = parsed[run]['metrics']
        accounted = sum(metrics[key]['median'] for key in components)
        residual = abs(metrics['host_total_ms']['median'] - accounted)
        if residual > 0.5:
            raise ValueError(f'{run}: host accounting residual {residual:.3f} ms')
    relative = {
        key: relative_difference(parsed['run1']['metrics'][key]['median'], parsed['run2']['metrics'][key]['median'])
        for key in components
    }
    absolute = {
        key: abs(parsed['run1']['metrics'][key]['median'] - parsed['run2']['metrics'][key]['median'])
        for key in components
    }
    stable = (
        parsed['run1']['largest_component'] == parsed['run2']['largest_component']
        and all(relative[key] <= 0.20 or absolute[key] <= 0.10 for key in components)
    )
    combined_records = records['run1'] + records['run2']
    combined = {key: stats(combined_records, key) for key in (*components, 'front_gpu_ms', 'host_total_ms')}
    largest = max(components, key=lambda key: combined[key]['median'])
    routes = {
        'native_front_ms': 'design_native_front_stage_profiling',
        'codebook_ms': 'design_gpu_codebook_and_tree_selection',
        'tree_select_ms': 'design_gpu_codebook_and_tree_selection',
        'setup_ms': 'design_native_setup_reduction',
    }
    if not stable:
        decision = 'unstable_no_route'
    elif combined[largest]['median'] < 5.0:
        decision = 'no_single_component_with_5ms_headroom'
    else:
        decision = routes[largest]
    summary = {
        'source_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'runs': parsed,
        'combined_short_greedy': {'blocks': len(combined_records), 'metrics': combined},
        'stability': {
            'stable': stable,
            'relative_median_differences': {key: round(value, 4) for key, value in relative.items()},
            'absolute_median_differences_ms': {key: round(value, 4) for key, value in absolute.items()},
            'same_largest_component': parsed['run1']['largest_component'] == parsed['run2']['largest_component'],
        },
        'largest_component': largest,
        'decision': decision,
        'splash_reference': 'runtime/ops/DraftSelector.cpp:132-147; runtime/metal/kernels/decode/sampling.metal:1270,1615',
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

Expected: both runs have nonzero block counts, total accounting residual <=0.5 ms, and a stable route. Exit 2 denotes unstable or invalid evidence and blocks route selection.

- [ ] **Step 2: Interpret only the measured route**

- `design_native_front_stage_profiling`: write a separate Metal stage-profiler spec; do not assume forward or lm_head is responsible.
- `design_gpu_codebook_and_tree_selection`: use Splash's GPU edges/tree as the architectural reference, but preserve dmlx's tree semantics and exact greedy/sampled behavior in a new spec.
- `design_native_setup_reduction`: inspect ring/setup costs in a new spec.
- Any other decision: stop without selecting an optimization.

Expected: no optimization is implemented in this plan.

### Task 5: Commit Instrumentation and Verify Final Scope

**Files:**
- Modify: `src/model_registry.zig`
- Create: `docs/superpowers/plans/2026-12-03-dflash2-native-draft-profiling.md`

- [ ] **Step 1: Review and commit only source instrumentation**

Run:

```bash
git diff --check
git diff -- src/model_registry.zig
git status --short
```

Expected: the only `src/` change is timing in `df2DraftTreeNative` plus `df2Ms`. The plan is committed separately before execution; raw artifacts stay untracked.

- [ ] **Step 2: Commit after behavioral verification**

```bash
git add src/model_registry.zig
git commit --no-verify -m "diag(qwen38): profile native DFlash2 draft"
```

Expected: one diagnostic commit. `--no-verify` avoids the confirmed linked-worktree hook path bug; it does not replace the checks already run.

- [ ] **Step 3: Report evidence without overstating it**

Run:

```bash
git status --short --branch
ls -1 artifacts/dflash2_native_draft_profiling_20261203
```

Report each component's combined median, both run block counts, stability differences, `decision`, test status, and artifact path. Do not claim short greedy improved; this task is diagnostic. Do not merge to main.
