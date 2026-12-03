# DFlash2 Native Front Stage Profiling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure native draft layers, lm_head/selector, top-k, and final readback separately without changing the default single-command-buffer path.

**Architecture:** Add a profiling-only flush macro around three existing encoding boundaries in `dflash2_native_draft_front`. Validate two complete runs and required Metal tests, then parse the short-greedy records with the approved accounting and stability rules.

**Tech Stack:** Objective-C, Metal, Zig build, Python 3 standard library, Bash, JSON.

---

## File Map

- Modify `src/metal_infer/dflash2_native.m:502-743`: profiling-only command-buffer flushes and one stage log per call.
- Create `artifacts/dflash2_native_front_profiling_20261203/`: build, two runs, correctness, Metal tests, full tests, and summary.
- Do not modify Metal kernel source, ABI, Zig callers, weights, Splash, ANE, or main.

### Task 1: Add Profiling-Only Stage Boundaries

**Files:**
- Modify: `src/metal_infer/dflash2_native.m:517-743`

- [ ] **Step 1: Add the flush macro and stage accumulators**

Immediately after `const double t0 = df2_now_ms();`, add:

```objc
static int prof_flag = -1;
if (prof_flag < 0) prof_flag = (getenv("DMLX_DF2_PROF") != NULL) ? 1 : 0;
const int do_prof = prof_flag;
double p_layers = 0, p_lm_selector = 0, p_topk = 0, p_readback = 0;
double prof_tp = t0;
#define PROF_FLUSH(ACC) do { if (do_prof) { \
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted]; \
    if (cb.status != MTLCommandBufferStatusCompleted) return -3; \
    const double _df2_now = df2_now_ms(); \
    (ACC) += _df2_now - prof_tp; prof_tp = _df2_now; \
    cb = [e->queue commandBuffer]; \
    enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; \
} } while (0)
```

- [ ] **Step 2: Insert exactly three profiling boundaries**

Immediately after the five-layer `for` loop and before final RMSNorm:

```objc
PROF_FLUSH(p_layers);
```

Immediately after the `memoryBarrierWithScope` following selector_hidden_projection and before the top-k block:

```objc
PROF_FLUSH(p_lm_selector);
```

Immediately after the top-k block and before the existing `[enc endEncoding]`:

```objc
PROF_FLUSH(p_topk);
```

Do not add barriers to the default path; the macro body only runs when profiling is enabled.

- [ ] **Step 3: Record final readback and print the stage record**

After the three existing output `memcpy` calls and before `out->gpu_ms = ...`, add:

```objc
if (do_prof) p_readback = df2_now_ms() - prof_tp;
```

Immediately after `out->gpu_ms = df2_now_ms() - t0;`, add:

```objc
if (do_prof) {
    fprintf(stderr,
        "[DF2_NATIVE_STAGE_PROF] layers_ms=%.3f lm_selector_ms=%.3f topk_ms=%.3f readback_ms=%.3f total_ms=%.3f vocab_split=%d\n",
        p_layers, p_lm_selector, p_topk, p_readback, out->gpu_ms, vocab_split);
}
#undef PROF_FLUSH
```

Keep `#undef PROF_FLUSH` before `return 0;`. The existing final command-buffer status check remains mandatory in both modes.

- [ ] **Step 4: Build the diagnostic change**

```bash
mkdir -p artifacts/dflash2_native_front_profiling_20261203
set -o pipefail
zig build -Doptimize=ReleaseFast 2>&1 | tee artifacts/dflash2_native_front_profiling_20261203/build.log
```

Expected: exit 0 with no Objective-C errors.

### Task 2: Capture Two Complete Stage Profiles

**Files:**
- Create: `artifacts/dflash2_native_front_profiling_20261203/run{1,2}_{console,server}.log`
- Create: `artifacts/dflash2_native_front_profiling_20261203/run{1,2}_run.json`

- [ ] **Step 1: Record the baseline**

```bash
{
  echo "native_front_ms=8.622,8.519"
  echo "native_front_combined_ms=8.562"
  echo "short_greedy_tok_s=46.98,47.07"
  echo "splash_short_greedy_tok_s=49.71"
  git rev-parse HEAD
} > artifacts/dflash2_native_front_profiling_20261203/baseline.txt
```

- [ ] **Step 2: Run and preserve run 1**

```bash
set -o pipefail
DMLX_DF2_PROF=1 ./.auto/measure.sh 2>&1 | tee artifacts/dflash2_native_front_profiling_20261203/run1_console.log
cp /tmp/dmlx_auto_last_server.log artifacts/dflash2_native_front_profiling_20261203/run1_server.log
cp /tmp/dmlx_auto_last_run.json artifacts/dflash2_native_front_profiling_20261203/run1_run.json
```

Expected: all four cases finish and the server log contains `[DF2_NATIVE_STAGE_PROF]` records.

- [ ] **Step 3: Run and preserve run 2**

```bash
set -o pipefail
DMLX_DF2_PROF=1 ./.auto/measure.sh 2>&1 | tee artifacts/dflash2_native_front_profiling_20261203/run2_console.log
cp /tmp/dmlx_auto_last_server.log artifacts/dflash2_native_front_profiling_20261203/run2_server.log
cp /tmp/dmlx_auto_last_run.json artifacts/dflash2_native_front_profiling_20261203/run2_run.json
```

Expected: all four cases finish again. Profile tok/s is not compared with normal decode.

### Task 3: Run Correctness and Required Test Suites

**Files:**
- Create: `artifacts/dflash2_native_front_profiling_20261203/{checks,kernel_tests,mla_attention,make_test}.log`

- [ ] **Step 1: Run output, greedy, and memory checks**

```bash
set -o pipefail
./.auto/checks.sh 2>&1 | tee artifacts/dflash2_native_front_profiling_20261203/checks.log
```

Expected: `CHECKS OK`, exact greedy golden, non-degenerate output, peak RSS <=34 GB.

- [ ] **Step 2: Run Metal-specific suites**

```bash
set -o pipefail
bash scripts/run_kernel_tests.sh 2>&1 | tee artifacts/dflash2_native_front_profiling_20261203/kernel_tests.log
bash scripts/run_mla_attention_test.sh 2>&1 | tee artifacts/dflash2_native_front_profiling_20261203/mla_attention.log
```

Expected: both exit 0.

- [ ] **Step 3: Run the full project test target**

```bash
set -o pipefail
make test 2>&1 | tee artifacts/dflash2_native_front_profiling_20261203/make_test.log
```

Expected: compare against the recorded red baseline of 723 pass, 36 skip, 8 fail. Any new failure stops the route decision. Do not claim the pre-existing red target is green.

### Task 4: Parse the Stage Records and Select a Route

**Files:**
- Create: `artifacts/dflash2_native_front_profiling_20261203/profile_summary.json`

- [ ] **Step 1: Parse short greedy and enforce accounting/stability**

Run:

```bash
python3 - <<'PY'
import json
import re
import statistics
import subprocess
from pathlib import Path

root = Path('artifacts/dflash2_native_front_profiling_20261203')
out_path = root / 'profile_summary.json'
request_re = re.compile(r'\[RequestLog\].*?prompt_tokens=(\d+) generated_tokens=(\d+)')
profile_re = re.compile(
    r'\[DF2_NATIVE_STAGE_PROF\] layers_ms=([0-9.]+) lm_selector_ms=([0-9.]+) '
    r'topk_ms=([0-9.]+) readback_ms=([0-9.]+) total_ms=([0-9.]+) vocab_split=(\d+)'
)
host_re = re.compile(r'\[DF2_NATIVE_PROF\].*?native_front_ms=([0-9.]+)')
expected = [(18, 7), (50, 256), (81, 256), (2178, 256), (8576, 256)]
components = ('layers_ms', 'lm_selector_ms', 'topk_ms', 'readback_ms')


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
        v = match.groups()
        record = {key: float(v[i]) for i, key in enumerate((*components, 'total_ms'))}
        record['vocab_split'] = int(v[5])
        if any(record[key] < 0 for key in (*components, 'total_ms')):
            raise ValueError(f'{path}: negative stage: {record}')
        records.append(record)
    if not records:
        raise ValueError(f'{path}: no stage records')
    host_values = [float(m.group(1)) for m in host_re.finditer(segment)]
    if len(host_values) != len(records):
        raise ValueError(f'{path}: host/stage count mismatch {len(host_values)} != {len(records)}')
    result = {
        'blocks': len(records),
        'metrics': {key: stats(records, key) for key in (*components, 'total_ms')},
        'host_native_front_ms': round(statistics.median(host_values), 3),
        'largest_component': max(components, key=lambda key: statistics.median([r[key] for r in records])),
    }
    accounted = sum(result['metrics'][key]['median'] for key in components)
    if abs(result['metrics']['total_ms']['median'] - accounted) > 0.5:
        raise ValueError(f'{path}: stage accounting exceeds 0.5 ms')
    return result, records


def relative_difference(a, b):
    return abs(a - b) / max(a, b) if max(a, b) > 0 else 0.0


try:
    parsed, records = {}, {}
    for run in ('run1', 'run2'):
        parsed[run], records[run] = parse_run(root / f'{run}_server.log')
    relative = {key: relative_difference(parsed['run1']['metrics'][key]['median'], parsed['run2']['metrics'][key]['median']) for key in components}
    absolute = {key: abs(parsed['run1']['metrics'][key]['median'] - parsed['run2']['metrics'][key]['median']) for key in components}
    stable = parsed['run1']['largest_component'] == parsed['run2']['largest_component'] and all(relative[key] <= 0.20 or absolute[key] <= 0.10 for key in components)
    combined_records = records['run1'] + records['run2']
    combined = {key: stats(combined_records, key) for key in (*components, 'total_ms')}
    largest = max(components, key=lambda key: combined[key]['median'])
    routes = {
        'layers_ms': 'design_native_layer_forward_reduction',
        'lm_selector_ms': 'design_draft_lm_head_selector_reduction',
        'topk_ms': 'design_draft_topk_fusion',
        'readback_ms': 'design_draft_async_readback',
    }
    decision = 'unstable_no_route' if not stable else ('no_single_component_with_5ms_headroom' if combined[largest]['median'] < 5.0 else routes[largest])
    summary = {
        'source_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'runs': parsed,
        'combined_short_greedy': {'blocks': len(combined_records), 'metrics': combined},
        'stability': {
            'stable': stable,
            'relative_median_differences': {key: round(value, 4) for key, value in relative.items()},
            'absolute_median_differences_ms': {key: round(value, 4) for key, value in absolute.items()},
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

Expected: valid request mapping, nonzero blocks, stage accounting <=0.5 ms, and stable largest component. Exit 2 blocks route selection.

- [ ] **Step 2: Interpret only the resulting route**

- `design_native_layer_forward_reduction`: compare Splash fused QKV and linear plans in a new design.
- `design_draft_lm_head_selector_reduction`: preserve dynamic vocabulary and sampled correctness in a new design.
- `design_draft_topk_fusion`: evaluate top-k/selector fusion in a new design.
- `design_draft_async_readback`: evaluate async readback without changing acceptance order.
- Other decisions: stop without an optimization route.

### Task 5: Commit Diagnostics and Verify Scope

**Files:**
- Modify: `src/metal_infer/dflash2_native.m`

- [ ] **Step 1: Review and commit only the profiler**

```bash
git diff --check
git diff -- src/metal_infer/dflash2_native.m
git add src/metal_infer/dflash2_native.m
git commit --no-verify -m "diag(qwen38): profile native draft stages"
```

Expected: one diagnostic commit after the checks. Raw artifacts remain untracked; the plan is committed separately before execution.

- [ ] **Step 2: Report measured evidence and test status**

```bash
git status --short --branch
ls -1 artifacts/dflash2_native_front_profiling_20261203
```

Report component medians, block counts, stability, decision, and exact test status. Do not claim a decode improvement or merge to main.
