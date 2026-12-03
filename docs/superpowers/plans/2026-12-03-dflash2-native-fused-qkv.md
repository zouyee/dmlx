# DFlash2 Native Fused QKV Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace each native DFlash2 layer's three Q/K/V QMM dispatches with one copied, contiguous QKV projection and keep it only if the specified performance and correctness gates pass.

**Architecture:** Copy Q/K/V Q4 weights, scales, and biases once during native engine initialization. Emit one `[8,6144]` activation per layer and teach Q/K norm plus ring SDPA to read that layout with explicit strides; leave the QMM inner loop and all post-layer logic unchanged.

**Tech Stack:** Objective-C, Metal Shading Language, Zig 0.16, Bash, Python 3 standard library, JSON.

---

## File Map

- Modify `src/metal_infer/dflash2_native.m`: fused weight allocation/copy, fused activation buffer, one QKV dispatch, and buffer bindings.
- Modify `src/metal_infer/dflash2_native_kernels.h`: Q/K norm and block SDPA addressing only.
- Create `artifacts/dflash2_native_fused_qkv_20261203/`: raw ABBA logs, JSON, test logs, and verdict.
- Do not modify Zig FFI/model descriptors, QMM inner loops, post-layer code, ANE, Splash, or main.

### Task 1: Freeze the Baseline and Run the Red Performance Gate

**Files:**
- Create: `artifacts/dflash2_native_fused_qkv_20261203/a1_{console,server}.log`
- Create: `artifacts/dflash2_native_fused_qkv_20261203/a1_run.json`
- Create: `artifacts/dflash2_native_fused_qkv_20261203/baseline_head.txt`

- [ ] **Step 1: Record the exact baseline**

```bash
mkdir -p artifacts/dflash2_native_fused_qkv_20261203
git rev-parse HEAD | tee artifacts/dflash2_native_fused_qkv_20261203/baseline_head.txt
git diff --check
git status --short
```

Expected: HEAD is the fused-QKV plan commit; only intentional untracked artifact directories are present.

- [ ] **Step 2: Run baseline A1**

```bash
set -o pipefail
./.auto/measure.sh 2>&1 | tee artifacts/dflash2_native_fused_qkv_20261203/a1_console.log
cp /tmp/dmlx_auto_last_server.log artifacts/dflash2_native_fused_qkv_20261203/a1_server.log
cp /tmp/dmlx_auto_last_run.json artifacts/dflash2_native_fused_qkv_20261203/a1_run.json
```

Expected: all four Core cases finish. This is the red performance test: the unchanged baseline has no fused-QKV reduction and cannot meet the candidate's `native_front >=0.20 ms/block` improvement gate.

### Task 2: Copy Q/K/V Weights into One Native Projection

**Files:**
- Modify: `src/metal_infer/dflash2_native.m:16-41,71-78,255-413`

- [ ] **Step 1: Add the fused weight helper**

Replace `Df2Q4 q_proj, k_proj, v_proj, o_proj;` with `Df2Q4 qkv_proj, o_proj;`. Immediately after `df2_wrap_q4`, add:

```objc
static BOOL df2_fuse_qkv(id<MTLDevice> dev, const DFlash2LayerDesc *dl, Df2Q4 *out) {
    const Qwen38Q4View parts[3] = {dl->q_proj, dl->k_proj, dl->v_proj};
    const int32_t expected_n[3] = {4096, 1024, 1024};
    const int32_t k = 5120;
    const size_t w_row = (size_t)k / 2;
    const size_t sb_row = (size_t)(k / 64) * 2;
    id<MTLBuffer> w = [dev newBufferWithLength:6144 * w_row options:MTLResourceStorageModeShared];
    id<MTLBuffer> s = [dev newBufferWithLength:6144 * sb_row options:MTLResourceStorageModeShared];
    id<MTLBuffer> b = [dev newBufferWithLength:6144 * sb_row options:MTLResourceStorageModeShared];
    if (!w || !s || !b) return NO;
    uint8_t *wd = (uint8_t *)[w contents];
    uint8_t *sd = (uint8_t *)[s contents];
    uint8_t *bd = (uint8_t *)[b contents];
    size_t row_off = 0;
    for (int i = 0; i < 3; ++i) {
        const Qwen38Q4View p = parts[i];
        const size_t n = (size_t)expected_n[i];
        if (p.k != k || p.n != expected_n[i] || !p.w.ptr || !p.scales.ptr || !p.biases.ptr ||
            p.w.nbytes != n * w_row || p.scales.nbytes != n * sb_row || p.biases.nbytes != n * sb_row) {
            return NO;
        }
        memcpy(wd + row_off * w_row, p.w.ptr, n * w_row);
        memcpy(sd + row_off * sb_row, p.scales.ptr, n * sb_row);
        memcpy(bd + row_off * sb_row, p.biases.ptr, n * sb_row);
        row_off += n;
    }
    out->w = (Df2BufSlice){w, 0};
    out->scales = (Df2BufSlice){s, 0};
    out->biases = (Df2BufSlice){b, 0};
    out->k = k;
    out->n = 6144;
    return YES;
}
```

- [ ] **Step 2: Build fused weights during initialization**

Before the layer loop at current line 363, add `const double qkv_init_t0 = df2_now_ms();`. In the Q4 initialization chain, replace the three `df2_wrap_q4` calls for Q/K/V with:

```objc
if (!df2_fuse_qkv(dev, dl, &wl->qkv_proj) ||
    !df2_wrap_q4(dev, dl->o_proj, &wl->o_proj) ||
    !df2_wrap_q4(dev, dl->attn_conv.kernel_proj, &wl->attn_conv.kernel_proj) ||
    !df2_wrap_q4(dev, dl->mlp_conv.kernel_proj, &wl->mlp_conv.kernel_proj) ||
    !df2_wrap_q4(dev, dl->gate_proj, &wl->gate_proj) ||
    !df2_wrap_q4(dev, dl->up_proj, &wl->up_proj) ||
    !df2_wrap_q4(dev, dl->down_proj, &wl->down_proj)) {
    return NULL;
}
```

Immediately after the layer loop, add:

```objc
fprintf(stderr, "[dflash2_native] fused_qkv_init_ms=%.3f extra_mib=%.3f\n",
        df2_now_ms() - qkv_init_t0, (double)e->num_layers * 16.875);
```

Do not change `DFlash2LayerDesc` or release the source model tensors.

- [ ] **Step 3: Replace the three activation allocations**

Replace the `buf_q`, `buf_pk`, and `buf_pv` ivars with:

```objc
id<MTLBuffer> buf_qkv;        // [8, 6144] bf16: Q | K | V
```

Replace their three allocations with:

```objc
e->buf_qkv = [dev newBufferWithLength:8 * 6144 * 2 options:opt];
if (!e->buf_qkv) return NULL;
```

### Task 3: Consume the Fused Layout Without Activation Copies

**Files:**
- Modify: `src/metal_infer/dflash2_native.m:574-614`
- Modify: `src/metal_infer/dflash2_native_kernels.h:509-547,555-770`

- [ ] **Step 1: Replace three QMM calls with one**

Replace the Q/K/V block in `dflash2_native_draft_front` with:

```objc
df2_enc_qmm_bn32(enc, e->pso_qmm_k5120, e->buf_prep, 0, &wl->qkv_proj,
                 e->buf_qkv, 0, L, 6144, 6144, 0, 0, 16);
[enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
```

- [ ] **Step 2: Add Q/K norm row addressing**

Change both host parameter arrays to six entries:

```objc
uint32_t qp[6] = {(uint32_t)e->nh, (uint32_t)q_off, df2_f32_bits(e->rms_eps),
                  df2_f32_bits(e->rope_theta), 6144, 0};
uint32_t kp[6] = {(uint32_t)e->nkv, (uint32_t)q_off, df2_f32_bits(e->rms_eps),
                  df2_f32_bits(e->rope_theta), 6144, 4096};
```

Bind `e->buf_qkv` at index 0 for both calls. In `df2_qk_norm_rope`, read `row_stride=params[4]` and `col_offset=params[5]`, then replace the `idx` definition with:

```metal
const uint idx = t * row_stride + col_offset + h * 128u + d;
```

Update the params comment to `[n_heads, q_off, eps_bits, theta_bits, row_stride, col_offset]`.

- [ ] **Step 3: Add SDPA QKV row addressing**

Extend the host SDPA params to:

```objc
uint32_t sp[6] = {(uint32_t)L, (uint32_t)ctx_len, (uint32_t)capacity,
                  n_splits, df2_f32_bits(sdpa_scale), 6144};
```

Bind Q/K/V as views of the same allocation:

```objc
[enc setBuffer:e->buf_qkv offset:0 atIndex:0];
[enc setBuffer:e->buf_qkv offset:4096 * 2 atIndex:3];
[enc setBuffer:e->buf_qkv offset:5120 * 2 atIndex:4];
```

In `df2_ring_sdpa_partial`, define `const int qkv_stride = int(params[5]);`. Replace only these three row strides:

```metal
for (int dk = 0; dk < 8; ++dk) simdgroup_load(qa[dk], qp + dk * 8, qkv_stride);
// Phase B K:
simdgroup_load(kb, bkh + dk * 8, qkv_stride, ulong2(0, 0), true);
// Phase B V:
simdgroup_load(vb, bvh + j * 8, qkv_stride);
```

Update the Q, block K/V, and params comments to show the 6144-element row stride. Ring K/V indexing and SDPA arithmetic must remain unchanged.

- [ ] **Step 4: Verify scope and build**

Use the Grep tool with pattern `buf_q([^k]|$)|buf_pk|buf_pv|wl->q_proj|wl->k_proj|wl->v_proj` on `src/metal_infer/dflash2_native.m`, then run:

```bash
git diff --check
set -o pipefail
zig build -Doptimize=ReleaseFast 2>&1 | tee artifacts/dflash2_native_fused_qkv_20261203/build.log
```

Expected: Grep has no stale separate-QKV references and the build exits 0. If compilation fails, fix only the types/signatures introduced above and rerun the same build before benchmarking.

### Task 4: Measure Candidate B1/B2 and Run Correctness Suites

**Files:**
- Create: `artifacts/dflash2_native_fused_qkv_20261203/b{1,2}_{console,server}.log`
- Create: `artifacts/dflash2_native_fused_qkv_20261203/b{1,2}_run.json`
- Create: `artifacts/dflash2_native_fused_qkv_20261203/{checks,kernel_tests,mla_attention,make_test}.log`

- [ ] **Step 1: Run candidate B1 and B2**

Run the following twice, replacing `N` with `1` and then `2`:

```bash
set -o pipefail
./.auto/measure.sh 2>&1 | tee artifacts/dflash2_native_fused_qkv_20261203/bN_console.log
cp /tmp/dmlx_auto_last_server.log artifacts/dflash2_native_fused_qkv_20261203/bN_server.log
cp /tmp/dmlx_auto_last_run.json artifacts/dflash2_native_fused_qkv_20261203/bN_run.json
```

Expected: all four cases finish in both runs and server logs contain one `fused_qkv_init_ms` record.

- [ ] **Step 2: Run candidate correctness and memory checks**

```bash
set -o pipefail
./.auto/checks.sh 2>&1 | tee artifacts/dflash2_native_fused_qkv_20261203/checks.log
bash scripts/run_kernel_tests.sh 2>&1 | tee artifacts/dflash2_native_fused_qkv_20261203/kernel_tests.log
```

Expected: `CHECKS OK`, exact greedy golden, peak RSS ≤34 GB, and `RESULT: ALL KERNEL TESTS PASSED`. Any failure stops the candidate from being kept.

- [ ] **Step 3: Run the remaining required regressions**

```bash
set -o pipefail
bash scripts/run_mla_attention_test.sh 2>&1 | tee artifacts/dflash2_native_fused_qkv_20261203/mla_attention.log || true
make test 2>&1 | tee artifacts/dflash2_native_fused_qkv_20261203/make_test.log || true
```

Expected: compare `make test` against 723 pass, 36 skip, 8 fail and the same eight failure names; any new failure stops the route. If MLA still reports the missing DeepSeek-V4 model, mark it blocked rather than passed. Do not substitute Qwen weights.

- [ ] **Step 4: Commit the measured candidate**

```bash
git diff --check
git add src/metal_infer/dflash2_native.m src/metal_infer/dflash2_native_kernels.h
git commit --no-verify -m "perf(qwen38): fuse native draft QKV projection"
git rev-parse HEAD | tee artifacts/dflash2_native_fused_qkv_20261203/candidate_head.txt
```

Expected: one candidate commit containing only the two native source files. Do not commit raw artifacts.

### Task 5: Complete ABBA and Keep or Revert

**Files:**
- Create: `artifacts/dflash2_native_fused_qkv_20261203/a2_{console,server}.log`
- Create: `artifacts/dflash2_native_fused_qkv_20261203/a2_run.json`
- Create: `artifacts/dflash2_native_fused_qkv_20261203/verdict.json`

- [ ] **Step 1: Run baseline A2 and restore the candidate branch**

```bash
git checkout --detach "$(cat artifacts/dflash2_native_fused_qkv_20261203/baseline_head.txt)"
set -o pipefail
./.auto/measure.sh 2>&1 | tee artifacts/dflash2_native_fused_qkv_20261203/a2_console.log
cp /tmp/dmlx_auto_last_server.log artifacts/dflash2_native_fused_qkv_20261203/a2_server.log
cp /tmp/dmlx_auto_last_run.json artifacts/dflash2_native_fused_qkv_20261203/a2_run.json
git checkout autoresearch/qwen38-dflash2-20261202
```

Expected: A1/B1/B2/A2 form the ABBA sequence and the branch returns to the candidate commit. If A2 fails, restore the branch before interpreting any result.

- [ ] **Step 2: Compute the verdict from raw logs and JSON**

```bash
python3 - <<'PY'
import json
import re
import statistics
from pathlib import Path

root = Path('artifacts/dflash2_native_fused_qkv_20261203')
request_re = re.compile(r'\[RequestLog\].*?prompt_tokens=(\d+) generated_tokens=(\d+)')
front_re = re.compile(r'\[DF2_NATIVE_PROF\].*?native_front_ms=([0-9.]+)')
et_re = re.compile(r'\[Engine\] MTP tree:.*?E\[t\]=([0-9.]+)')
expected = [(18, 7), (50, 256), (81, 256), (2178, 256), (8576, 256)]
runs = {}
for name in ('a1', 'a2', 'b1', 'b2'):
    data = json.loads((root / f'{name}_run.json').read_text())
    text = (root / f'{name}_server.log').read_text()
    requests = list(request_re.finditer(text))
    observed = [(int(m.group(1)), int(m.group(2))) for m in requests]
    if observed != expected:
        raise ValueError(f'{name}: request mapping {observed} != {expected}')
    fronts, ets = {}, {}
    for i, case in enumerate(('warmup', 'short_greedy', 'short_sampled', 'ctx2k_greedy', 'ctx8k_sampled')):
        end = requests[i + 1].start() if i + 1 < len(requests) else len(text)
        segment = text[requests[i].end():end]
        if case in ('short_greedy', 'ctx2k_greedy'):
            ets[case] = [float(v) for v in et_re.findall(segment)]
        if case == 'short_greedy':
            fronts[case] = [float(v) for v in front_re.findall(segment)]
            if not fronts[case]:
                raise ValueError(f'{name}: no native_front records')
    runs[name] = {'json': data, 'fronts': fronts['short_greedy'], 'ets': ets}

def values(names, case):
    return [next(c['decode_tok_s'] for c in runs[name]['json']['cases'] if c['id'] == case) for name in names]

def median(items):
    return statistics.median(items)

baseline, candidate = ('a1', 'a2'), ('b1', 'b2')
base_front = [v for name in baseline for v in runs[name]['fronts']]
cand_front = [v for name in candidate for v in runs[name]['fronts']]
base_short = values(baseline, 'short_greedy')
cand_short = values(candidate, 'short_greedy')
base_core = [runs[name]['json']['decode_tok_s'] for name in baseline]
cand_core = [runs[name]['json']['decode_tok_s'] for name in candidate]
front_reduction = median(base_front) - median(cand_front)
short_gain = median(cand_short) - median(base_short)
short_spread = abs(base_short[1] - base_short[0])
core_regression = median(cand_core) < median(base_core)
sampled_regression = any(median(values(candidate, case)) < median(values(baseline, case))
                         for case in ('short_sampled', 'ctx8k_sampled'))
et_changed = any(runs[name]['ets'] != runs[baseline[0]]['ets'] for name in candidate)
checks_ok = 'CHECKS OK' in (root / 'checks.log').read_text()
kernel_ok = 'RESULT: ALL KERNEL TESTS PASSED' in (root / 'kernel_tests.log').read_text()
failure_re = re.compile(r"^error: '([^']+)' failed:", re.MULTILINE)
base_failures = set(failure_re.findall(Path('artifacts/dflash2_native_draft_profiling_20261203/make_test.log').read_text()))
cand_failures = set(failure_re.findall((root / 'make_test.log').read_text()))
new_failures = sorted(cand_failures - base_failures)
peak_rss_ok = all(runs[name]['json']['peak_rss_gb'] <= 34.0 for name in candidate)
go = (front_reduction >= 0.20 and short_gain >= 0.10 and short_gain > short_spread and
      not core_regression and not sampled_regression and not et_changed and checks_ok and
      kernel_ok and not new_failures and peak_rss_ok)
verdict = {
    'baseline_runs': list(baseline), 'candidate_runs': list(candidate),
    'baseline_native_front_median_ms': median(base_front),
    'candidate_native_front_median_ms': median(cand_front),
    'native_front_reduction_ms': front_reduction,
    'baseline_short_greedy_median_tok_s': median(base_short),
    'candidate_short_greedy_median_tok_s': median(cand_short),
    'short_greedy_gain_tok_s': short_gain,
    'baseline_short_greedy_absolute_spread_tok_s': short_spread,
    'baseline_core_gmean': base_core, 'candidate_core_gmean': cand_core,
    'core_gmean_regression': core_regression,
    'greedy_emit_per_verify': {name: runs[name]['ets'] for name in runs},
    'greedy_emit_per_verify_changed': et_changed,
    'sampled_regression': sampled_regression,
    'peak_rss_gb': {name: runs[name]['json']['peak_rss_gb'] for name in candidate},
    'checks_ok': checks_ok, 'kernel_tests_ok': kernel_ok,
    'new_make_test_failures': new_failures,
    'decision': 'GO' if go else 'NO_GO',
}
(root / 'verdict.json').write_text(json.dumps(verdict, indent=2) + '\n')
print(json.dumps(verdict, indent=2))
PY
```

Expected: `GO` only if native-front reduction ≥0.20 ms, short-greedy gain ≥0.10 tok/s and greater than the baseline absolute spread, no Core/sampled/E[t] regression, exact greedy checks pass, no new test failure occurs, and memory stays within budget. Otherwise the script writes `NO_GO`.

- [ ] **Step 3a: If GO, verify final scope**

```bash
git status --short --branch
git diff --check HEAD~1..HEAD
```

Expected: the candidate commit remains; only intentional raw artifacts are untracked. Report the measured medians without claiming the 49.71 tok/s overall target unless the raw result actually reaches it.

- [ ] **Step 3b: If NO_GO, revert the entire candidate and verify restoration**

```bash
git revert --no-commit "$(cat artifacts/dflash2_native_fused_qkv_20261203/candidate_head.txt)"
git diff --check
git diff --exit-code "$(cat artifacts/dflash2_native_fused_qkv_20261203/baseline_head.txt)" -- src/metal_infer/dflash2_native.m src/metal_infer/dflash2_native_kernels.h
git commit --no-verify -m "revert(qwen38): reject native fused QKV"
zig build -Doptimize=ReleaseFast
```

Expected: the two source files exactly match the pre-candidate baseline before the revert commit, the build exits 0, and no opt-in fused-QKV residue remains. Preserve the candidate and revert commits plus raw artifacts as the experiment record.
