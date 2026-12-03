# DFlash2 Native Low-Register QMM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Test one BN16, two-accumulator QMM implementation in the five-layer native DFlash2 forward and keep it only if normal-path performance and correctness gates pass.

**Architecture:** Add an independent host-only profiler first. Add separate K=5120/K=17408 BN16 kernels and PSOs without changing the existing BN32 implementation, then replace only the five-layer QMM calls and compare A1/B1/B2/A2.

**Tech Stack:** Objective-C, Metal Shading Language, Zig 0.16, Bash, Python 3 standard library, JSON.

---

## File Map

- Modify `src/model_registry.zig`: host-only profiling condition, committed independently.
- Modify `src/metal_infer/dflash2_native.m`: BN16 PSOs, encoder helper, five-layer call sites.
- Modify `src/metal_infer/dflash2_native_kernels.h`: generic two-accumulator implementation and two kernel entry points.
- Create `artifacts/dflash2_native_low_register_qmm_20261203/`: raw measurements, tests, and verdict.
- Do not modify QMM inner arithmetic, weights, SwiGLU, lm_head/selector, observe, ANE, Splash, or main.

### Task 1: Add Host-Only Profiling and Establish the Red Baseline

**Files:**
- Modify: `src/model_registry.zig:1147`
- Create: `artifacts/dflash2_native_low_register_qmm_20261203/a1_{console,server}.log`
- Create: `artifacts/dflash2_native_low_register_qmm_20261203/a1_run.json`

- [ ] **Step 1: Enable only host timing**

Replace the `prof` definition in `df2DraftTreeNative` with:

```zig
const prof = std.c.getenv("DMLX_DF2_PROF") != null or std.c.getenv("DMLX_DF2_HOST_PROF") != null;
```

Build and commit this diagnostic separately:

```bash
mkdir -p artifacts/dflash2_native_low_register_qmm_20261203
set -o pipefail
zig build -Doptimize=ReleaseFast 2>&1 | tee artifacts/dflash2_native_low_register_qmm_20261203/host_prof_build.log
git add src/model_registry.zig
git commit --no-verify -m "diag(qwen38): allow host-only draft profiling"
git rev-parse HEAD | tee artifacts/dflash2_native_low_register_qmm_20261203/baseline_head.txt
```

Expected: build exit 0 and one diagnostic commit.

- [ ] **Step 2: Run baseline A1**

```bash
set -o pipefail
DMLX_DF2_HOST_PROF=1 ./.auto/measure.sh 2>&1 | tee artifacts/dflash2_native_low_register_qmm_20261203/a1_console.log
cp /tmp/dmlx_auto_last_server.log artifacts/dflash2_native_low_register_qmm_20261203/a1_server.log
cp /tmp/dmlx_auto_last_run.json artifacts/dflash2_native_low_register_qmm_20261203/a1_run.json
```

Expected: four Core cases finish, `[DF2_NATIVE_PROF]` exists, and `[DF2_NATIVE_STAGE_PROF]` is absent. The unchanged baseline is the red performance test: it has no BN16 reduction and cannot meet the candidate improvement gate.

### Task 2: Add the Two-Accumulator Kernels

**Files:**
- Modify: `src/metal_infer/dflash2_native_kernels.h:201-230`

- [ ] **Step 1: Add the generic BN16 implementation**

Immediately before `df2_qmm_k17408`, add:

```metal
template <int K, int WK, typename OutT>
inline void df2_mma_bn16_impl(
    const device bfloat16_t* x,
    const device uint* w_q,
    const device bfloat16_t* scales,
    const device bfloat16_t* biases,
    device OutT* y,
    threadgroup float2* part,
    int M, int out_stride, int n_off, int out_off,
    uint sgid, uint lane, uint tgx
) {
    constexpr int BK = 128, GS = 64, TN = 2, BN = 16;
    constexpr long ROW_BYTES = long(K) / 2;
    constexpr int GROUPS = K / GS;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long w_col = long(n_off) + long(tgx) * BN;
    const long y_col = long(out_off) + long(tgx) * BN;
    const bool r0 = int(fn_) < M;
    const bool r1 = int(fn_) + 1 < M;
    const device uchar* wl = (const device uchar*)w_q + (w_col + long(fm)) * ROW_BYTES + 8 * fn_;
    const device bfloat16_t* x0 = x + min(int(fn_), M - 1) * K + 16 * fm;
    const device bfloat16_t* x1 = x + min(int(fn_) + 1, M - 1) * K + 16 * fm;
    simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (w_col + long(fm)) * GROUPS + g_off;
    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<bfloat16_t, 8> xa0 = *((const device vec<bfloat16_t, 8>*)(x0 + k));
        const vec<bfloat16_t, 8> xb0 = *((const device vec<bfloat16_t, 8>*)(x0 + k + 8));
        const vec<bfloat16_t, 8> xa1 = *((const device vec<bfloat16_t, 8>*)(x1 + k));
        const vec<bfloat16_t, 8> xb1 = *((const device vec<bfloat16_t, 8>*)(x1 + k + 8));
        const int kg = k / GS;
        const uint4 wq0 = *((const device uint4*)(wl + k / 2));
        const uint4 wq1 = *((const device uint4*)(wl + 8 * ROW_BYTES + k / 2));
        const float sc0 = float(scales[sb_base + kg]);
        const float bs0 = float(biases[sb_base + kg]);
        const float sc1 = float(scales[sb_base + 8 * GROUPS + kg]);
        const float bs1 = float(biases[sb_base + 8 * GROUPS + kg]);
        DF2_MMA_STEP(acc0, wq0, sc0, bs0, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP(acc1, wq1, sc1, bs1, xa0, xa1, xb0, xb1);
    }
    if (sgid > 0) {
        part[((int(sgid) - 1) * TN + 0) * 32 + int(lane)] = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 1) * 32 + int(lane)] = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float2 t0 = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        float2 t1 = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            t0 += part[(wk * TN + 0) * 32 + int(lane)];
            t1 += part[(wk * TN + 1) * 32 + int(lane)];
        }
        if (r0) {
            y[long(fn_) * long(out_stride) + y_col + long(fm)] = OutT(t0.x);
            y[long(fn_) * long(out_stride) + y_col + 8 + long(fm)] = OutT(t1.x);
        }
        if (r1) {
            y[(long(fn_) + 1) * long(out_stride) + y_col + long(fm)] = OutT(t0.y);
            y[(long(fn_) + 1) * long(out_stride) + y_col + 8 + long(fm)] = OutT(t1.y);
        }
    }
}

kernel void df2_qmm_k5120_bn16(
    const device bfloat16_t* x      [[buffer(0)]],
    const device uint* w_q          [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]],
    const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y            [[buffer(4)]],
    constant int* dims              [[buffer(5)]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint tgx                        [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[15 * 2 * 32];
    df2_mma_bn16_impl<5120, 16, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_k17408_bn16(
    const device bfloat16_t* x      [[buffer(0)]],
    const device uint* w_q          [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]],
    const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y            [[buffer(4)]],
    constant int* dims              [[buffer(5)]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint tgx                        [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[15 * 2 * 32];
    df2_mma_bn16_impl<17408, 16, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}
```

Do not alter `DF2_MMA_STEP`, the BN32 template, or `df2_qmm_k4096`.

### Task 3: Route Only the Five-Layer Calls Through BN16

**Files:**
- Modify: `src/metal_infer/dflash2_native.m:101-108,195-215,302-326,554-681`

- [ ] **Step 1: Add the encoder helper**

Immediately after `df2_enc_qmm_bn32`, add a helper with the same buffer/dims bindings and this dispatch:

```objc
static inline void df2_enc_qmm_bn16(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    id<MTLBuffer> x, NSUInteger x_off,
    const Df2Q4 *q,
    id<MTLBuffer> y, NSUInteger y_off,
    int32_t M, int32_t N_cur, int32_t out_stride,
    int32_t n_off, int32_t out_off,
    int32_t wk
) {
    [enc setComputePipelineState:pso];
    [enc setBuffer:x offset:x_off atIndex:0];
    [enc setBuffer:q->w.buf offset:q->w.offset atIndex:1];
    [enc setBuffer:q->scales.buf offset:q->scales.offset atIndex:2];
    [enc setBuffer:q->biases.buf offset:q->biases.offset atIndex:3];
    [enc setBuffer:y offset:y_off atIndex:4];
    int32_t dims[4] = {M, out_stride, n_off, out_off};
    [enc setBytes:dims length:sizeof(dims) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(N_cur / 16), 1, 1)
        threadsPerThreadgroup:MTLSizeMake((NSUInteger)(wk * 32), 1, 1)];
}
```

- [ ] **Step 2: Create and validate both PSOs**

Add the ivars beside the existing QMM PSOs:

```objc
id<MTLComputePipelineState> pso_qmm_k5120_bn16;
id<MTLComputePipelineState> pso_qmm_k17408_bn16;
```

Create them beside the existing QMM pipelines:

```objc
e->pso_qmm_k5120_bn16 = df2_make_pso(dev, lib, @"df2_qmm_k5120_bn16");
e->pso_qmm_k17408_bn16 = df2_make_pso(dev, lib, @"df2_qmm_k17408_bn16");
```

Add `!e->pso_qmm_k5120_bn16 || !e->pso_qmm_k17408_bn16` to the existing non-nil PSO check. No other PSO changes.

- [ ] **Step 3: Replace only the intended call sites**

In `dflash2_native_draft_front`, use these six calls and keep the existing barriers:

```objc
df2_enc_qmm_bn16(enc, e->pso_qmm_k5120_bn16, e->buf_xn, 0, &wl->attn_conv.kernel_proj, e->buf_dyn, 0, L, 1280, 1280, 0, 0, 16);
df2_enc_qmm_bn16(enc, e->pso_qmm_k5120_bn16, e->buf_prep, 0, &wl->q_proj, e->buf_q, 0, L, 4096, 4096, 0, 0, 16);
df2_enc_qmm_bn16(enc, e->pso_qmm_k5120_bn16, e->buf_prep, 0, &wl->k_proj, e->buf_pk, 0, L, 1024, 1024, 0, 0, 16);
df2_enc_qmm_bn16(enc, e->pso_qmm_k5120_bn16, e->buf_prep, 0, &wl->v_proj, e->buf_pv, 0, L, 1024, 1024, 0, 0, 16);
df2_enc_qmm_bn16(enc, e->pso_qmm_k5120_bn16, e->buf_xn, 0, &wl->mlp_conv.kernel_proj, e->buf_dyn, 0, L, 1280, 1280, 0, 0, 16);
df2_enc_qmm_bn16(enc, e->pso_qmm_k17408_bn16, e->buf_mlp_mid, 0, &wl->down_proj, e->buf_branch, 0, L, e->H, e->H, 0, 0, 16);
```

Do not change observe or final lm_head/selector calls.

- [ ] **Step 4: Verify scope and build**

Use Grep for `df2_enc_qmm_bn16` in `src/metal_infer/dflash2_native.m`: exactly six calls plus the helper definition are required. Then run:

```bash
git diff --check
set -o pipefail
zig build -Doptimize=ReleaseFast 2>&1 | tee artifacts/dflash2_native_low_register_qmm_20261203/build.log
```

Expected: build exit 0. Fix only BN16 signature/call errors and rerun before measuring.

### Task 4: Measure B1/B2 and Run Correctness Suites

**Files:**
- Create: `artifacts/dflash2_native_low_register_qmm_20261203/b{1,2}_{console,server}.log`
- Create: `artifacts/dflash2_native_low_register_qmm_20261203/b{1,2}_run.json`
- Create: `artifacts/dflash2_native_low_register_qmm_20261203/{checks,kernel_tests,mla_attention,make_test}.log`

- [ ] **Step 1: Run candidate B1 and B2**

Run twice, replacing `N` with 1 and 2:

```bash
set -o pipefail
DMLX_DF2_HOST_PROF=1 ./.auto/measure.sh 2>&1 | tee artifacts/dflash2_native_low_register_qmm_20261203/bN_console.log
cp /tmp/dmlx_auto_last_server.log artifacts/dflash2_native_low_register_qmm_20261203/bN_server.log
cp /tmp/dmlx_auto_last_run.json artifacts/dflash2_native_low_register_qmm_20261203/bN_run.json
```

Expected: all cases finish; host profile records exist and Metal stage records do not.

- [ ] **Step 2: Run correctness and Metal suites**

```bash
set -o pipefail
./.auto/checks.sh 2>&1 | tee artifacts/dflash2_native_low_register_qmm_20261203/checks.log
bash scripts/run_kernel_tests.sh 2>&1 | tee artifacts/dflash2_native_low_register_qmm_20261203/kernel_tests.log
```

Expected: `CHECKS OK` and `RESULT: ALL KERNEL TESTS PASSED`. Do not change the bucket-down threshold. If its relative timing gate fails, preserve the log and independently rerun the unchanged suite; do not call a failed `.auto/checks.sh` green.

- [ ] **Step 3: Run remaining regressions**

```bash
set -o pipefail
PATH="/Users/zouyee/work/code/splash/.venv/bin:$PATH" bash scripts/run_mla_attention_test.sh 2>&1 | tee artifacts/dflash2_native_low_register_qmm_20261203/mla_attention.log || true
make test 2>&1 | tee artifacts/dflash2_native_low_register_qmm_20261203/make_test.log || true
```

Expected: compare against 723 pass, 36 skip, 8 fail and the same eight names. Missing DeepSeek weights remain a blocked MLA regression, not a pass.

- [ ] **Step 4: Commit the candidate**

```bash
git diff --check
git add src/metal_infer/dflash2_native.m src/metal_infer/dflash2_native_kernels.h
git commit --no-verify -m "perf(qwen38): test low-register native QMM"
git rev-parse HEAD | tee artifacts/dflash2_native_low_register_qmm_20261203/candidate_head.txt
```

Expected: only the two native source files are committed.

### Task 5: Complete ABBA and Keep or Revert

**Files:**
- Create: `artifacts/dflash2_native_low_register_qmm_20261203/a2_{console,server}.log`
- Create: `artifacts/dflash2_native_low_register_qmm_20261203/a2_run.json`
- Create: `artifacts/dflash2_native_low_register_qmm_20261203/verdict.json`

- [ ] **Step 1: Run A2 and restore the branch**

```bash
set -euo pipefail
git checkout --detach "$(cat artifacts/dflash2_native_low_register_qmm_20261203/baseline_head.txt)"
restore_branch() { git checkout autoresearch/qwen38-dflash2-20261202; }
trap restore_branch EXIT
DMLX_DF2_HOST_PROF=1 ./.auto/measure.sh 2>&1 | tee artifacts/dflash2_native_low_register_qmm_20261203/a2_console.log
cp /tmp/dmlx_auto_last_server.log artifacts/dflash2_native_low_register_qmm_20261203/a2_server.log
cp /tmp/dmlx_auto_last_run.json artifacts/dflash2_native_low_register_qmm_20261203/a2_run.json
```

Expected: A1/B1/B2/A2 completes and the trap restores the candidate branch.

- [ ] **Step 2: Compute the verdict**

```bash
python3 - <<'PY'
import json, re, statistics
from pathlib import Path
root = Path('artifacts/dflash2_native_low_register_qmm_20261203')
req_re = re.compile(r'\[RequestLog\].*?prompt_tokens=(\d+) generated_tokens=(\d+)')
front_re = re.compile(r'\[DF2_NATIVE_PROF\].*?native_front_ms=([0-9.]+)')
et_re = re.compile(r'\[Engine\] MTP tree:.*?E\[t\]=([0-9.]+)')
expected = [(18, 7), (50, 256), (81, 256), (2178, 256), (8576, 256)]
runs = {}
for name in ('a1', 'a2', 'b1', 'b2'):
    data = json.loads((root / f'{name}_run.json').read_text())
    text = (root / f'{name}_server.log').read_text()
    if '[DF2_NATIVE_STAGE_PROF]' in text:
        raise ValueError(f'{name}: Metal profiling contaminated normal measurement')
    req = list(req_re.finditer(text))
    if [(int(m.group(1)), int(m.group(2))) for m in req] != expected:
        raise ValueError(f'{name}: request mapping mismatch')
    segment = text[req[0].end():req[1].start()]
    fronts = [float(v) for v in front_re.findall(segment)]
    if not fronts:
        raise ValueError(f'{name}: no normal native_front records')
    ets = {}
    for i, case in enumerate(('warmup', 'short_greedy', 'short_sampled', 'ctx2k_greedy', 'ctx8k_sampled')):
        if case not in ('short_greedy', 'ctx2k_greedy'):
            continue
        end = req[i + 1].start() if i + 1 < len(req) else len(text)
        ets[case] = et_re.findall(text[req[i].end():end])
    runs[name] = {'json': data, 'fronts': fronts, 'ets': ets}

def values(names, case):
    return [next(c['decode_tok_s'] for c in runs[n]['json']['cases'] if c['id'] == case) for n in names]

baseline, candidate = ('a1', 'a2'), ('b1', 'b2')
base_front = [v for n in baseline for v in runs[n]['fronts']]
cand_front = [v for n in candidate for v in runs[n]['fronts']]
base_short, cand_short = values(baseline, 'short_greedy'), values(candidate, 'short_greedy')
base_core = [runs[n]['json']['decode_tok_s'] for n in baseline]
cand_core = [runs[n]['json']['decode_tok_s'] for n in candidate]
front_reduction = statistics.median(base_front) - statistics.median(cand_front)
short_gain = statistics.median(cand_short) - statistics.median(base_short)
spread = abs(base_short[1] - base_short[0])
core_regression = statistics.median(cand_core) < statistics.median(base_core)
sampled_regression = any(statistics.median(values(candidate, c)) < statistics.median(values(baseline, c))
                         for c in ('short_sampled', 'ctx8k_sampled'))
et_changed = any(runs[n]['ets'] != runs['a1']['ets'] for n in candidate)
checks_ok = 'CHECKS OK' in (root / 'checks.log').read_text()
kernel_ok = 'RESULT: ALL KERNEL TESTS PASSED' in (root / 'kernel_tests.log').read_text()
failure_re = re.compile(r"^error: '([^']+)' failed:", re.MULTILINE)
base_fail = set(failure_re.findall(Path('artifacts/dflash2_native_front_profiling_20261203/make_test.log').read_text()))
cand_fail = set(failure_re.findall((root / 'make_test.log').read_text()))
new_failures = sorted(cand_fail - base_fail)
peak_rss_ok = all(runs[n]['json']['peak_rss_gb'] <= 34.0 for n in candidate)
go = (front_reduction >= 0.30 and short_gain >= 0.15 and short_gain > spread and
      not core_regression and not sampled_regression and not et_changed and checks_ok and
      kernel_ok and not new_failures and peak_rss_ok)
verdict = {
    'baseline_runs': list(baseline), 'candidate_runs': list(candidate),
    'baseline_native_front_median_ms': statistics.median(base_front),
    'candidate_native_front_median_ms': statistics.median(cand_front),
    'native_front_reduction_ms': front_reduction,
    'baseline_short_greedy_tok_s': base_short, 'candidate_short_greedy_tok_s': cand_short,
    'baseline_short_greedy_median_tok_s': statistics.median(base_short),
    'candidate_short_greedy_median_tok_s': statistics.median(cand_short),
    'short_greedy_gain_tok_s': short_gain, 'baseline_short_greedy_absolute_spread_tok_s': spread,
    'baseline_core_gmean': base_core, 'candidate_core_gmean': cand_core,
    'core_gmean_regression': core_regression, 'sampled_regression': sampled_regression,
    'greedy_emit_per_verify': {n: runs[n]['ets'] for n in runs},
    'greedy_emit_per_verify_changed': et_changed,
    'peak_rss_gb': {n: runs[n]['json']['peak_rss_gb'] for n in runs},
    'checks_ok': checks_ok, 'kernel_tests_ok': kernel_ok,
    'new_make_test_failures': new_failures, 'decision': 'GO' if go else 'NO_GO',
}
(root / 'verdict.json').write_text(json.dumps(verdict, indent=2) + '\n')
print(json.dumps(verdict, indent=2))
PY
```

Expected: GO requires front reduction ≥0.30 ms, short gain ≥0.15 tok/s and above baseline spread, no Core/sampled/E[t] regression, all checks, no new failures, and memory within budget.

- [ ] **Step 3a: If GO, verify scope**

```bash
git status --short --branch
git diff --check HEAD~1..HEAD
```

Expected: the candidate remains and only intentional artifacts are untracked. Report actual medians and do not claim the overall Splash target unless it is reached.

- [ ] **Step 3b: If NO_GO, revert only the QMM candidate**

```bash
set -euo pipefail
git revert --no-commit "$(cat artifacts/dflash2_native_low_register_qmm_20261203/candidate_head.txt)"
git diff --check
git diff --exit-code "$(cat artifacts/dflash2_native_low_register_qmm_20261203/baseline_head.txt)" -- src/metal_infer/dflash2_native.m src/metal_infer/dflash2_native_kernels.h
git commit --no-verify -m "revert(qwen38): reject low-register native QMM"
zig build -Doptimize=ReleaseFast
```

Expected: both native files exactly match the baseline, build exits 0, and the independent host profiler remains. Preserve candidate/revert commits and raw artifacts as the NO_GO record.
