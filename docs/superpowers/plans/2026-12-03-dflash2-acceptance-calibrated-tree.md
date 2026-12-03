# DFlash2 Acceptance-Calibrated Tree Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Increase greedy DFlash2 E[t] at fixed seven-node/M=8 verify cost by ranking tree paths with Splash's static acceptance prior instead of cumulative log-softmax alone.

**Architecture:** Add an opt-in scoring branch only for greedy tree construction. Compute temperature-1 candidate probabilities, turn them into per-position acceptance estimates, and rank by cumulative log acceptance; sampled and opt-out behavior remain byte-identical. Promote to default only after the ABBA and correctness gates pass.

**Tech Stack:** Zig, Bash, Python 3 standard library, JSON.

---

## File Map

- Modify `src/models/qwen38_dflash2.zig`: deterministic ranking test and the opt-in scoring branch.
- Create `artifacts/dflash2_accept_calibrated_tree_20261203/`: raw A1/B1/B2/A2 logs, tests, and verdict.
- Do not modify engine signatures, QMM, verify kernels, sampled acceptance, ANE, Splash, or main.

### Task 1: Capture Baseline A1

**Files:**
- Create: `artifacts/dflash2_accept_calibrated_tree_20261203/a1_{console,server}.log`
- Create: `artifacts/dflash2_accept_calibrated_tree_20261203/a1_run.json`

- [ ] **Step 1: Record and measure the unchanged baseline**

```bash
mkdir -p artifacts/dflash2_accept_calibrated_tree_20261203
git rev-parse HEAD | tee artifacts/dflash2_accept_calibrated_tree_20261203/baseline_head.txt
set -o pipefail
./.auto/measure.sh 2>&1 | tee artifacts/dflash2_accept_calibrated_tree_20261203/a1_console.log
cp /tmp/dmlx_auto_last_server.log artifacts/dflash2_accept_calibrated_tree_20261203/a1_server.log
cp /tmp/dmlx_auto_last_run.json artifacts/dflash2_accept_calibrated_tree_20261203/a1_run.json
```

Expected: all four Core cases finish and short greedy logs `nodes/round=7.0 E[t]` near 3.46.

### Task 2: Add a Failing Deterministic Ranking Test

**Files:**
- Modify: `src/models/qwen38_dflash2.zig` after the existing tree tests

- [ ] **Step 1: Add the test**

```zig
test "DFlash2 acceptance prior changes greedy path ranking, not sampled ranking" {
    const stdlib_c = @cImport(@cInclude("stdlib.h"));
    const allocator = std.testing.allocator;
    _ = stdlib_c.unsetenv("DMLX_DF2_TREE_ACCEPT_PRIOR");
    defer _ = stdlib_c.unsetenv("DMLX_DF2_TREE_ACCEPT_PRIOR");
    var cfg: DFlash2Config = .{
        .hidden_size = 5120,
        .intermediate_size = 17408,
        .num_hidden_layers = 5,
        .num_attention_heads = 32,
        .num_key_value_heads = 8,
        .head_dim = 128,
        .vocab_size = 248320,
        .block_size = 8,
        .mask_token_id = 248001,
        .target_layer_ids = .{ 4, 18, 32, 46, 60 },
        .num_target_layers = 64,
        .sliding_window = 2047,
        .conv_kernel_size = 2,
        .conv_group_size = 16,
        .selector_rank = 2,
        .selector_top_k = 2,
    };
    const cand = [_]i32{ 10, 11, 12, 13 };
    const unary = [_]f32{
        @log(0.58), @log(0.42),
        @log(0.9), @log(0.1),
    };
    const hp = [_]f32{ 0, 0 };
    const scb = [_]f32{ 1, 1, 1, 1 };
    const pcb = [_]f32{ 1, 1, 1, 1 };
    const pcb_anchor = [_]f32{1};
    var original = try selectTreeBestFirstHost(
        allocator, &cfg, 2, 2, 1, &cand, &unary, &hp, &scb, &pcb, &pcb_anchor,
        0, 2, 2, 0.0, 0,
    );
    defer original.deinit();
    try std.testing.expectEqualSlices(u32, &.{ 10, 12 }, original.tokens);

    _ = stdlib_c.setenv("DMLX_DF2_TREE_ACCEPT_PRIOR", "1", 1);
    var calibrated = try selectTreeBestFirstHost(
        allocator, &cfg, 2, 2, 1, &cand, &unary, &hp, &scb, &pcb, &pcb_anchor,
        0, 2, 2, 0.0, 0,
    );
    defer calibrated.deinit();
    try std.testing.expectEqualSlices(u32, &.{ 10, 11 }, calibrated.tokens);

    _ = stdlib_c.unsetenv("DMLX_DF2_TREE_ACCEPT_PRIOR");
    var sampled_original = try selectTreeBestFirstHost(
        allocator, &cfg, 2, 2, 1, &cand, &unary, &hp, &scb, &pcb, &pcb_anchor,
        0, 2, 1, 0.8, 123,
    );
    defer sampled_original.deinit();
    _ = stdlib_c.setenv("DMLX_DF2_TREE_ACCEPT_PRIOR", "1", 1);
    var sampled_calibrated = try selectTreeBestFirstHost(
        allocator, &cfg, 2, 2, 1, &cand, &unary, &hp, &scb, &pcb, &pcb_anchor,
        0, 2, 1, 0.8, 123,
    );
    defer sampled_calibrated.deinit();
    try std.testing.expectEqualSlices(u32, sampled_original.tokens, sampled_calibrated.tokens);
    try std.testing.expectEqualSlices(i32, sampled_original.parents, sampled_calibrated.parents);
}
```

- [ ] **Step 2: Verify RED**

```bash
set -o pipefail
zig build test-lib -Dtest-filter="acceptance prior changes" 2>&1 | tee artifacts/dflash2_accept_calibrated_tree_20261203/test_red.log
```

Expected: the original tree is `[10,12]`; the opt-in tree is also `[10,12]`, so the `[10,11]` assertion fails. The sampled comparison must not be the cause of failure.

### Task 3: Implement the Opt-In Acceptance Prior

**Files:**
- Modify: `src/models/qwen38_dflash2.zig:1686-1860`

- [ ] **Step 1: Add the prior and enabled check**

At function scope, before `PushHelper`, add:

```zig
const accept_prior = !sampled and std.c.getenv("DMLX_DF2_TREE_ACCEPT_PRIOR") != null;
const accept_intercepts = [_]f32{ 0.0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45 };
```

Add `accept_prior: bool` and `intercepts: []const f32` parameters to `PushHelper.push`, and pass them from both existing calls.

- [ ] **Step 2: Preserve old scores unless enabled**

Replace `const v = raw / t_soft;` with:

```zig
const v = if (accept_prior) raw else raw / t_soft;
```

The candidate order and `lse` computation remain unchanged.

- [ ] **Step 3: Replace only the appended value**

Replace `.value = base_val + scores[best] - lse,` with:

```zig
.value = if (accept_prior) blk: {
    const q = @min(1.0 - 1e-6, @max(1e-6, @exp(scores[best] - lse)));
    const feature = @log(q / (1.0 - q));
    const z = 0.7 * feature + intercepts[d];
    const accept = 1.0 / (1.0 + @exp(-z));
    break :blk base_val + @log(@max(accept, 1e-6));
} else base_val + scores[best] - lse,
```

Pass `accept_prior` and `accept_intercepts` through both root and recursive calls. `d` is the zero-based proposal position, matching the seven intercepts.

- [ ] **Step 4: Verify GREEN and build**

```bash
set -o pipefail
zig build test-lib -Dtest-filter="acceptance prior changes" 2>&1 | tee artifacts/dflash2_accept_calibrated_tree_20261203/test_green.log
zig build -Doptimize=ReleaseFast 2>&1 | tee artifacts/dflash2_accept_calibrated_tree_20261203/build.log
```

Expected: the calibrated tree is `[10,11]`, sampled trees match, and both commands exit 0.

### Task 4: Measure B1/B2 and Run Correctness Suites

**Files:**
- Create: `artifacts/dflash2_accept_calibrated_tree_20261203/b{1,2}_{console,server}.log`
- Create: `artifacts/dflash2_accept_calibrated_tree_20261203/b{1,2}_run.json`
- Create: `artifacts/dflash2_accept_calibrated_tree_20261203/{checks,kernel_tests,mla_attention,make_test}.log`

- [ ] **Step 1: Run candidate B1 and B2**

Run twice with N=1 and N=2:

```bash
set -o pipefail
DMLX_DF2_TREE_ACCEPT_PRIOR=1 ./.auto/measure.sh 2>&1 | tee artifacts/dflash2_accept_calibrated_tree_20261203/bN_console.log
cp /tmp/dmlx_auto_last_server.log artifacts/dflash2_accept_calibrated_tree_20261203/bN_server.log
cp /tmp/dmlx_auto_last_run.json artifacts/dflash2_accept_calibrated_tree_20261203/bN_run.json
```

Expected: `nodes/round=7.0` and all cases finish.

- [ ] **Step 2: Run correctness and Metal suites**

```bash
set -o pipefail
./.auto/checks.sh 2>&1 | tee artifacts/dflash2_accept_calibrated_tree_20261203/checks.log
bash scripts/run_kernel_tests.sh 2>&1 | tee artifacts/dflash2_accept_calibrated_tree_20261203/kernel_tests.log
```

Expected: `CHECKS OK` and `RESULT: ALL KERNEL TESTS PASSED`. Do not change the unrelated bucket-down threshold.

- [ ] **Step 3: Run remaining regressions**

```bash
set -o pipefail
PATH="/Users/zouyee/work/code/splash/.venv/bin:$PATH" bash scripts/run_mla_attention_test.sh 2>&1 | tee artifacts/dflash2_accept_calibrated_tree_20261203/mla_attention.log || true
make test 2>&1 | tee artifacts/dflash2_accept_calibrated_tree_20261203/make_test.log || true
```

Expected: no new failure names versus the recorded red baseline. Missing DeepSeek weights remain a blocked MLA test, not a pass.

- [ ] **Step 4: Commit the opt-in candidate**

```bash
git diff --check
git add src/models/qwen38_dflash2.zig
git commit --no-verify -m "perf(qwen38): test acceptance-calibrated tree"
git rev-parse HEAD | tee artifacts/dflash2_accept_calibrated_tree_20261203/candidate_head.txt
```

Expected: one source-file candidate commit; raw artifacts remain untracked.

### Task 5: Complete ABBA and Decide

**Files:**
- Create: `artifacts/dflash2_accept_calibrated_tree_20261203/a2_{console,server}.log`
- Create: `artifacts/dflash2_accept_calibrated_tree_20261203/a2_run.json`
- Create: `artifacts/dflash2_accept_calibrated_tree_20261203/verdict.json`

- [ ] **Step 1: Run A2 with the opt-in switch absent**

```bash
set -o pipefail
./.auto/measure.sh 2>&1 | tee artifacts/dflash2_accept_calibrated_tree_20261203/a2_console.log
cp /tmp/dmlx_auto_last_server.log artifacts/dflash2_accept_calibrated_tree_20261203/a2_server.log
cp /tmp/dmlx_auto_last_run.json artifacts/dflash2_accept_calibrated_tree_20261203/a2_run.json
```

Expected: the candidate source remains checked out, but unset switch preserves the original scoring path.

- [ ] **Step 2: Compute the verdict**

```bash
python3 - <<'PY'
import json, re, statistics
from pathlib import Path
root = Path('artifacts/dflash2_accept_calibrated_tree_20261203')
req_re = re.compile(r'\[RequestLog\].*?prompt_tokens=(\d+) generated_tokens=(\d+)')
et_re = re.compile(r'\[Engine\] MTP tree: rounds=(\d+) nodes/round=([0-9.]+) E\[t\]=([0-9.]+)')
runs = {}
for name in ('a1', 'a2', 'b1', 'b2'):
    data = json.loads((root / f'{name}_run.json').read_text())
    text = (root / f'{name}_server.log').read_text()
    req = list(req_re.finditer(text))
    observed = [(int(m.group(1)), int(m.group(2))) for m in req]
    if observed != [(18, 7), (50, 256), (81, 256), (2178, 256), (8576, 256)]:
        raise ValueError(f'{name}: request mapping mismatch')
    ets = {}
    nodes = {}
    for i, case in enumerate(('warmup', 'short_greedy', 'short_sampled', 'ctx2k_greedy', 'ctx8k_sampled')):
        end = req[i + 1].start() if i + 1 < len(req) else len(text)
        match = et_re.search(text[req[i].end():end])
        if not match:
            raise ValueError(f'{name}: missing tree summary for {case}')
        nodes[case] = float(match.group(2))
        ets[case] = float(match.group(3))
    if nodes['short_greedy'] != 7.0:
        raise ValueError(f'{name}: tree node budget changed')
    runs[name] = {'json': data, 'ets': ets}

def values(names, case):
    return [next(c['decode_tok_s'] for c in runs[n]['json']['cases'] if c['id'] == case) for n in names]

baseline, candidate = ('a1', 'a2'), ('b1', 'b2')
base_short, cand_short = values(baseline, 'short_greedy'), values(candidate, 'short_greedy')
base_core = [runs[n]['json']['decode_tok_s'] for n in baseline]
cand_core = [runs[n]['json']['decode_tok_s'] for n in candidate]
gain = statistics.median(cand_short) - statistics.median(base_short)
spread = abs(base_short[1] - base_short[0])
short_et = statistics.median([runs[n]['ets']['short_greedy'] for n in candidate])
short_et_regression = short_et < statistics.median([runs[n]['ets']['short_greedy'] for n in baseline])
ctx2k_et_regression = statistics.median([runs[n]['ets']['ctx2k_greedy'] for n in candidate]) < statistics.median([runs[n]['ets']['ctx2k_greedy'] for n in baseline])
core_regression = statistics.median(cand_core) < statistics.median(base_core)
sampled_regression = any(statistics.median(values(candidate, c)) < statistics.median(values(baseline, c))
                         for c in ('short_sampled', 'ctx8k_sampled'))
sampled_et_regression = any(statistics.median([runs[n]['ets'][c] for n in candidate]) < statistics.median([runs[n]['ets'][c] for n in baseline])
                            for c in ('short_sampled', 'ctx8k_sampled'))
checks_ok = 'CHECKS OK' in (root / 'checks.log').read_text()
kernel_ok = 'RESULT: ALL KERNEL TESTS PASSED' in (root / 'kernel_tests.log').read_text()
failure_re = re.compile(r"^error: '([^']+)' failed:", re.MULTILINE)
base_fail = set(failure_re.findall(Path('artifacts/dflash2_native_front_profiling_20261203/make_test.log').read_text()))
cand_fail = set(failure_re.findall((root / 'make_test.log').read_text()))
new_failures = sorted(cand_fail - base_fail)
peak_rss_ok = all(runs[n]['json']['peak_rss_gb'] <= 34.0 for n in candidate)
go = (gain >= 0.50 and gain > spread and short_et >= 3.60 and not short_et_regression and not ctx2k_et_regression and
      not core_regression and not sampled_regression and not sampled_et_regression and
      checks_ok and kernel_ok and not new_failures and peak_rss_ok)
verdict = {
    'baseline_runs': list(baseline), 'candidate_runs': list(candidate),
    'baseline_short_greedy_tok_s': base_short, 'candidate_short_greedy_tok_s': cand_short,
    'short_greedy_gain_tok_s': gain, 'baseline_short_greedy_absolute_spread_tok_s': spread,
    'candidate_short_greedy_e_t': short_et, 'short_greedy_e_t_regression': short_et_regression,
    'ctx2k_e_t_regression': ctx2k_et_regression,
    'emit_per_verify': {n: runs[n]['ets'] for n in runs},
    'baseline_core_gmean': base_core, 'candidate_core_gmean': cand_core,
    'core_gmean_regression': core_regression, 'sampled_regression': sampled_regression,
    'sampled_e_t_regression': sampled_et_regression,
    'peak_rss_gb': {n: runs[n]['json']['peak_rss_gb'] for n in runs},
    'checks_ok': checks_ok, 'kernel_tests_ok': kernel_ok,
    'new_make_test_failures': new_failures, 'decision': 'GO' if go else 'NO_GO',
}
(root / 'verdict.json').write_text(json.dumps(verdict, indent=2) + '\n')
print(json.dumps(verdict, indent=2))
PY
```

Expected: GO requires short gain ≥0.50 tok/s and above baseline spread, E[t] ≥3.60, no other repeatable regression, checks passing, no new failures, and memory within budget.

- [ ] **Step 3a: If GO, make calibrated scoring the greedy default**

Change the enabled check to `const accept_prior = !sampled;`, remove the experiment-only environment check, and update the test to assert calibrated behavior without setting the switch. Then verify the actual default path:

```bash
set -o pipefail
zig build test-lib -Dtest-filter="acceptance prior changes"
./.auto/measure.sh 2>&1 | tee artifacts/dflash2_accept_calibrated_tree_20261203/default_console.log
cp /tmp/dmlx_auto_last_run.json artifacts/dflash2_accept_calibrated_tree_20261203/default_run.json
./.auto/checks.sh 2>&1 | tee artifacts/dflash2_accept_calibrated_tree_20261203/default_checks.log
git add src/models/qwen38_dflash2.zig
git commit --no-verify -m "perf(qwen38): calibrate greedy tree acceptance"
```

Expected: default greedy uses the same behavior as B1/B2 and passes golden checks; sampled remains unchanged.

- [ ] **Step 3b: If NO_GO, revert the candidate**

```bash
set -euo pipefail
git revert --no-commit "$(cat artifacts/dflash2_accept_calibrated_tree_20261203/candidate_head.txt)"
git diff --check
git diff --exit-code "$(cat artifacts/dflash2_accept_calibrated_tree_20261203/baseline_head.txt)" -- src/models/qwen38_dflash2.zig
git commit --no-verify -m "revert(qwen38): reject acceptance-calibrated tree"
zig build -Doptimize=ReleaseFast
```

Expected: the source exactly matches the baseline and builds successfully. Preserve raw artifacts and candidate/revert commits as the NO_GO record.
