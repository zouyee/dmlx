# Prefill Disable Intermediate Sync Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decide from A1/B1/B2/A2 whether disabling intermediate prefill drains improves TTFT by at least 3% without correctness or memory regressions.

**Architecture:** Use the existing `DMLX_PREFILL_SYNC_EVERY` switch, keeping default cadence 8 in A arms and 0 in B arms. Change the default only after the measured gate passes; otherwise leave source untouched.

**Tech Stack:** Zig, Bash, Python 3 standard library, JSON.

---

### Task 1: Measure A1 and B1/B2

**Files:**
- Create: `artifacts/prefill_disable_intermediate_sync_20261204/{a1,b1,b2}_{console,server}.log`
- Create: `artifacts/prefill_disable_intermediate_sync_20261204/{a1,b1,b2}_run.json`

- [ ] **Step 1: Record baseline and run A1**

```bash
mkdir -p artifacts/prefill_disable_intermediate_sync_20261204
git rev-parse HEAD | tee artifacts/prefill_disable_intermediate_sync_20261204/baseline_head.txt
set -o pipefail
./.auto/measure.sh 2>&1 | tee artifacts/prefill_disable_intermediate_sync_20261204/a1_console.log
cp /tmp/dmlx_auto_last_server.log artifacts/prefill_disable_intermediate_sync_20261204/a1_server.log
cp /tmp/dmlx_auto_last_run.json artifacts/prefill_disable_intermediate_sync_20261204/a1_run.json
```

- [ ] **Step 2: Run B1 and B2**

For N=1 and N=2:

```bash
set -o pipefail
DMLX_PREFILL_SYNC_EVERY=0 ./.auto/measure.sh 2>&1 | tee artifacts/prefill_disable_intermediate_sync_20261204/bN_console.log
cp /tmp/dmlx_auto_last_server.log artifacts/prefill_disable_intermediate_sync_20261204/bN_server.log
cp /tmp/dmlx_auto_last_run.json artifacts/prefill_disable_intermediate_sync_20261204/bN_run.json
```

Expected: every arm completes all four Core cases with no Metal errors.

### Task 2: Correctness and A2

**Files:**
- Create: `artifacts/prefill_disable_intermediate_sync_20261204/{checks,kernel_tests,mla_attention,make_test}.log`
- Create: `artifacts/prefill_disable_intermediate_sync_20261204/a2_{console,server}.log`
- Create: `artifacts/prefill_disable_intermediate_sync_20261204/a2_run.json`

- [ ] **Step 1: Run checks**

```bash
set -o pipefail
./.auto/checks.sh 2>&1 | tee artifacts/prefill_disable_intermediate_sync_20261204/checks.log
bash scripts/run_kernel_tests.sh 2>&1 | tee artifacts/prefill_disable_intermediate_sync_20261204/kernel_tests.log
PATH="/Users/zouyee/work/code/splash/.venv/bin:$PATH" bash scripts/run_mla_attention_test.sh 2>&1 | tee artifacts/prefill_disable_intermediate_sync_20261204/mla_attention.log || true
make test 2>&1 | tee artifacts/prefill_disable_intermediate_sync_20261204/make_test.log || true
```

Expected: `CHECKS OK`, kernel tests pass, no new make-test failure. Missing DeepSeek weights remain a blocked MLA test.

- [ ] **Step 2: Run A2 with the switch unset**

```bash
set -o pipefail
./.auto/measure.sh 2>&1 | tee artifacts/prefill_disable_intermediate_sync_20261204/a2_console.log
cp /tmp/dmlx_auto_last_server.log artifacts/prefill_disable_intermediate_sync_20261204/a2_server.log
cp /tmp/dmlx_auto_last_run.json artifacts/prefill_disable_intermediate_sync_20261204/a2_run.json
```

### Task 3: Decide and Apply or Revert

**Files:**
- Create: `artifacts/prefill_disable_intermediate_sync_20261204/verdict.json`
- Modify only on GO: `src/models/qwen38.zig:2276-2292`

- [ ] **Step 1: Compute TTFT and regression gates**

Use Python to read all four run JSONs and write `verdict.json` with baseline/candidate TTFT, percentage reductions, Core/case medians, peak RSS, test status, and decision. Require both 2k and 8k reductions ≥3%, 2k improvement above baseline spread, no Core/case regression, exact greedy, checks passing, no new failures, and peak RSS ≤34 GB.

- [ ] **Step 2a: If GO, make zero the default**

Change only `var v: usize = 8;` to `var v: usize = 0;`, update the cadence comment to say the final layer still syncs, then run ReleaseFast, one default measurement, and `.auto/checks.sh`. Commit:

```bash
git add src/models/qwen38.zig
git commit --no-verify -m "perf(qwen38): remove intermediate prefill drains"
```

- [ ] **Step 2b: If NO_GO, leave source unchanged**

Record NO_GO in `verdict.json` and the spec. Do not scan other cadence values and do not create a permanent performance opt-in.
