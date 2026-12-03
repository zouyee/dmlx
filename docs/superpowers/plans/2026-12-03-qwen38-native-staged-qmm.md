# Qwen3.8 Native Staged QMM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Revalidate generic tiled sg8 with bitwise correctness and cold-cycle bandwidth gates, then add an opt-in native `mlp_down` implementation only if both gates pass.

**Architecture:** First extend the existing benchmark to compare plain and tiled sg8 bit-for-bit in one process. Run cold-weight ABBA measurements without changing production routing. Only a passing gate permits a separate K=17408, N=5120 native Metal pipeline inside the existing single command buffer; all failures stop or roll back the experiment.

**Tech Stack:** Zig 0.16+, MLX C API, Objective-C, Metal Shading Language, Python benchmark harness, Bash.

---

## File Map

- Modify `src/bench_verify_sg8.zig`: benchmark-only plain/tiled dispatch and exact bit-mismatch reporting; no model or production routing changes.
- Conditionally modify `src/metal_infer/qwen38_verify_kernels.h`: one opt-in staged-weight `mlp_down` Metal kernel.
- Conditionally modify `src/metal_infer/qwen38_verify.m`: optional pipeline creation, fallback, and dispatch geometry.
- Create raw evidence under `artifacts/qwen38_native_staged_qmm_20261203/`; do not commit generated logs or JSON.
- Do not modify `src/models/verify_qmm.zig`, model weights, ANE files, DFlash2 vocabulary code, or the main worktree.

### Task 1: Establish the Experiment Baseline

**Files:**
- Create: `artifacts/qwen38_native_staged_qmm_20261203/baseline.txt`

- [ ] **Step 1: Confirm the approved source and clean worktree**

Run:

```bash
git status --short --branch
git rev-parse HEAD
```

Expected: branch `autoresearch/qwen38-dflash2-20261202`, no modified paths, HEAD is the approved plan commit whose parent chain includes `89dda37` and `b22fdd9`.

- [ ] **Step 2: Record immutable baseline references**

Run:

```bash
mkdir -p artifacts/qwen38_native_staged_qmm_20261203
{
  echo "source_baseline=b22fdd9"
  echo "spec=docs/superpowers/specs/2026-12-03-qwen38-native-staged-qmm-design.md"
  echo "core_gmean_tok_s=44.50,44.76"
  echo "short_greedy_tok_s=46.98,47.07"
  echo "historical_cold_plain_gbs=172-185"
  echo "historical_cold_tiled_gbs=139-164"
  git rev-parse HEAD
} > artifacts/qwen38_native_staged_qmm_20261203/baseline.txt
```

Expected: file exists and records the performance thresholds from the approved spec.

- [ ] **Step 3: Build the unmodified benchmark path**

Run:

```bash
zig build -Doptimize=ReleaseFast 2>&1 | tee artifacts/qwen38_native_staged_qmm_20261203/baseline_build.log
```

Expected: exit 0 and no Zig or Objective-C diagnostics.

### Task 2: Add Benchmark-Only Bitwise Plain/Tiled Comparison

**Files:**
- Modify: `src/bench_verify_sg8.zig:1-151`
- Test: `src/bench_verify_sg8.zig`

- [ ] **Step 1: Add C environment control and a bit-mismatch helper**

Add this import beside the existing imports:

```zig
const stdlib_c = @cImport(@cInclude("stdlib.h"));
```

Add this helper after `relDiff`:

```zig
fn bitMismatchCount(a: Array, b: Array) !usize {
    if (a.size() != b.size() or a.itemsize() != 2 or b.itemsize() != 2) return error.ShapeMismatch;
    try a.eval();
    try b.eval();
    const ap: [*]const u16 = @ptrCast(@alignCast(c.c.mlx_array_data_uint8(a.inner).?));
    const bp: [*]const u16 = @ptrCast(@alignCast(c.c.mlx_array_data_uint8(b.inner).?));
    var mismatches: usize = 0;
    for (0..a.size()) |i| {
        if (ap[i] != bp[i]) mismatches += 1;
    }
    return mismatches;
}
```

This compares the exact bf16 bit patterns rather than inferring equality from a floating-point tolerance.

- [ ] **Step 2: Make each shape/M case measure plain and tiled independently**

At the start of `main`, before `verify_qmm.arm()`, force a plain baseline inside this standalone benchmark process:

```zig
_ = stdlib_c.unsetenv("DMLX_VERIFY_QMM_SG8_TILED");
```

Replace the results header with:

```zig
std.debug.print("{s:24} {s:>3} {s:>10} {s:>10} {s:>10} {s:>9} {s:>9} {s:>9} {s:>9} {s:>12}\n", .{
    "shape", "M", "stock ms", "plain ms", "tiled ms", "stock GB/s", "plain GB/s", "tiled GB/s", "rel diff", "bit mismatches",
});
```

Add a total before iterating shapes:

```zig
var total_bit_mismatches: usize = 0;
```

Keep the existing stock and plain warm calls and stock/plain timing. Immediately after the existing `yr`/`rd` calculation, run the tiled path and compare it with `yr`:

```zig
_ = stdlib_c.setenv("DMLX_VERIFY_QMM_SG8_TILED", "1", 1);
{
    const warm_tiled = try routedCall(ctx, x, qw);
    defer warm_tiled.deinit();
    try warm_tiled.eval();
}
const tiled_ms = try timeCalls(reps, &pending, allocator, routedCall, ctx, x, qw);
const yt = try routedCall(ctx, x, qw);
defer yt.deinit();
const bit_mismatches = try bitMismatchCount(yr, yt);
total_bit_mismatches += bit_mismatches;
_ = stdlib_c.unsetenv("DMLX_VERIFY_QMM_SG8_TILED");
```

Replace the final per-case print with:

```zig
std.debug.print("{s:24} {d:>3} {d:>10.4} {d:>10.4} {d:>10.4} {d:>9.0} {d:>9.0} {d:>9.0} {e:>9.1} {d:>12}\n", .{
    sh.name,
    m,
    stock_ms,
    routed_ms,
    tiled_ms,
    weight_bytes / stock_ms / 1e6,
    weight_bytes / routed_ms / 1e6,
    weight_bytes / tiled_ms / 1e6,
    rd,
    bit_mismatches,
});
```

After the shape loop and before `verify_qmm.disarm()`, make mismatches fail the benchmark:

```zig
if (total_bit_mismatches != 0) {
    std.debug.print("BIT MISMATCHES: {d}\n", .{total_bit_mismatches});
    return error.BitMismatch;
}
```

Do not change `verify_qmm.zig`; the existing `sg8Tiled()` reads the environment at dispatch time, which permits this benchmark-local switching.

- [ ] **Step 3: Run the exactness benchmark**

Run:

```bash
set -o pipefail
zig build run-bench-verify-sg8 -Doptimize=ReleaseFast 2>&1 | tee artifacts/qwen38_native_staged_qmm_20261203/sg8_bitwise.log
```

Expected: exit 0, every row prints `bit mismatches` as `0`, and no `BIT MISMATCHES` line appears. If any mismatch is nonzero, stop the plan here, keep production unchanged, and report the failing shapes and counts.

- [ ] **Step 4: Commit only the benchmark instrumentation**

Run:

```bash
git add src/bench_verify_sg8.zig docs/superpowers/plans/2026-12-03-qwen38-native-staged-qmm.md
git commit --no-verify -m "bench(qwen38): compare tiled QMM bit equality"
```

Expected: one commit containing only the benchmark and this plan. `--no-verify` avoids the already-confirmed linked-worktree hook path bug; the actual ReleaseFast benchmark has just passed.

### Task 3: Run the Cold-Cycle ABBA Go/No-Go Gate

**Files:**
- Create: `artifacts/qwen38_native_staged_qmm_20261203/cold_{a1,b1,b2,a2}.log`
- Create: `artifacts/qwen38_native_staged_qmm_20261203/gate_verdict.txt`

- [ ] **Step 1: Run plain/tiled/tiled/plain with 24 rotating weights**

Run these commands sequentially from the worktree, without a server or other GPU benchmark running:

```bash
set -o pipefail
env -u DMLX_VERIFY_QMM_SG8_TILED DMLX_QMM_CYCLE=24 zig build run-bench-verify-dense -Doptimize=ReleaseFast 2>&1 | tee artifacts/qwen38_native_staged_qmm_20261203/cold_a1.log
DMLX_VERIFY_QMM_SG8_TILED=1 DMLX_QMM_CYCLE=24 zig build run-bench-verify-dense -Doptimize=ReleaseFast 2>&1 | tee artifacts/qwen38_native_staged_qmm_20261203/cold_b1.log
DMLX_VERIFY_QMM_SG8_TILED=1 DMLX_QMM_CYCLE=24 zig build run-bench-verify-dense -Doptimize=ReleaseFast 2>&1 | tee artifacts/qwen38_native_staged_qmm_20261203/cold_b2.log
env -u DMLX_VERIFY_QMM_SG8_TILED DMLX_QMM_CYCLE=24 zig build run-bench-verify-dense -Doptimize=ReleaseFast 2>&1 | tee artifacts/qwen38_native_staged_qmm_20261203/cold_a2.log
```

Expected: all four commands exit 0 and print M=8 rows for `gdn_qkv`, `mlp_gate`, and `mlp_up`. These are cold-cycle measurements; do not substitute `run-bench-verify-sg8` hot-loop GB/s.

- [ ] **Step 2: Apply the gate to every big shape in both tiled runs**

The only passing condition is that all six tiled measurements—three shapes in `cold_b1.log` and the same three in `cold_b2.log`—have routed GB/s >= 200, while Task 2 reported zero mismatches.

Record the actual values and verdict:

```bash
python3 - <<'PY'
from pathlib import Path
import re
root = Path('artifacts/qwen38_native_staged_qmm_20261203')
names = ('gdn_qkv', 'mlp_gate', 'mlp_up')
values = {}
for run in ('b1', 'b2'):
    lines = (root / f'cold_{run}.log').read_text().splitlines()
    for name in names:
        line = next(line for line in lines if line.strip().startswith(name))
        parts = line.split()
        values[(run, name)] = float(parts[-2])
passed = all(value >= 200.0 for value in values.values())
with (root / 'gate_verdict.txt').open('w') as f:
    for (run, name), value in values.items():
        f.write(f'{run} {name} routed_gbs={value:.0f}\n')
    f.write('bitwise_mismatches=0\n')
    f.write(f'verdict={"GO" if passed else "NO_GO"}\n')
print((root / 'gate_verdict.txt').read_text())
raise SystemExit(0 if passed else 2)
PY
```

Expected from the previously recorded 139–164 GB/s tiled result: exit 2 and `verdict=NO_GO`. A nonzero exit here is an honest experiment result, not a build failure to repair.

- [ ] **Step 3: Stop immediately on NO_GO**

If Step 2 exits 2, do not execute Tasks 4–7. Confirm that no native source changed:

```bash
git status --short
git diff -- src/metal_infer/qwen38_verify.m src/metal_infer/qwen38_verify_kernels.h
```

Expected: no native diff. Report the measured plain/tiled ranges, bitwise result, artifact directory, and that staged QMM is closed without native work. The remaining tasks apply only to a verified `GO`.

### Task 4: Add the Conditional Native Staged-Weight Kernel

**Files:**
- Modify: `src/metal_infer/qwen38_verify_kernels.h:310-323`

Execute this task only when `gate_verdict.txt` ends with `verdict=GO`.

- [ ] **Step 1: Insert the fixed-shape kernel**

Insert this kernel after `q38_qmm_sg8_ct2_k17408`. It uses CT=2, NSG=8, 128B row staging, FP32 accumulators, and a fixed simdgroup reduction order:

```metal
kernel void q38_qmm_sg8_tiled_k17408(
    const device bfloat16_t* x      [[buffer(0)]],
    const device uint* w_q          [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]],
    const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y            [[buffer(4)]],
    constant int* dims              [[buffer(5)]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint tgx                        [[threadgroup_position_in_grid]]
) {
    constexpr int K = 17408, N = 5120, GS = 64, NSG = 8, CT = 2;
    constexpr int GROUPS = K / GS, PER = GROUPS / NSG, WB = GS * 4 / 8;
    constexpr long ROW_BYTES = long(K) * 4 / 8;
    constexpr int ROWS = 8 * CT, GPC = 4, CHUNK = GPC * WB;
    constexpr int LPR = CHUNK / 16, RPI = 32 / LPR;
    const uint sg = tid / 32, lane = tid % 32;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const int M = dims[0];
    const int g_begin = int(sg) * PER;
    const int nbase = int(tgx) * 8 * CT;
    const bool r0 = int(fn_) < M, r1 = int(fn_) + 1 < M;
    const uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    const device bfloat16_t* x0 = x + min(int(fn_), M - 1) * K + kx;
    const device bfloat16_t* x1 = x + min(int(fn_) + 1, M - 1) * K + kx;
    threadgroup uchar stage[NSG * ROWS * CHUNK];
    float2 out0 = float2(0.0f), out1 = float2(0.0f);

    for (int t = 0; t < PER; t += GPC) {
        const int g0 = g_begin + t;
        const int cn = min(GPC, PER - t);
        for (int rr = 0; rr < ROWS; rr += RPI) {
            const int r = rr + int(lane) / LPR;
            const int off = (int(lane) % LPR) * 16;
            uint4 v = uint4(0u, 0u, 0u, 0u);
            if (off < cn * WB) {
                v = *((const device uint4*)((const device uchar*)w_q
                    + long(nbase + r) * ROW_BYTES + long(g0) * WB + off));
            }
            *((threadgroup uint4*)(stage + (int(sg) * ROWS + r) * CHUNK + off)) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int gc = 0; gc < cn; ++gc) {
            const int g = g0 + gc;
            simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);
            float2 xsum = float2(0.0f);
            for (int qd = 0; qd < GS / 32; ++qd) {
                const int kq = g * GS + qd * 32;
                const vec<bfloat16_t, 4> va = *((const device vec<bfloat16_t, 4>*)(x0 + kq));
                const vec<bfloat16_t, 4> vb = *((const device vec<bfloat16_t, 4>*)(x1 + kq));
                xsum += float2(float(va[0]) + float(va[1]) + float(va[2]) + float(va[3]),
                               float(vb[0]) + float(vb[1]) + float(vb[2]) + float(vb[3]));
                for (int ci = 0; ci < CT; ++ci) {
                    const long n = long(nbase) + ci * 8 + long(fm);
                    const threadgroup uchar* wg = stage
                        + (int(sg) * ROWS + ci * 8 + int(fm)) * CHUNK + gc * WB;
                    const uint wd = ((const threadgroup uint*)(wg + qd * 16))[fn_ >> 1];
                    for (int j = 0; j < 4; ++j) {
                        const uint pr = ((wd >> (j * 4)) & 0x000F000Fu) | 0x43004300u;
                        simdgroup_matrix<bfloat16_t, 8, 8> ma, mb;
                        ma.thread_elements()[0] = as_type<bfloat16_t>(ushort(pr));
                        ma.thread_elements()[1] = as_type<bfloat16_t>(ushort(pr >> 16));
                        mb.thread_elements()[0] = va[j];
                        mb.thread_elements()[1] = vb[j];
                        if (ci == 0) simdgroup_multiply_accumulate(acc0, ma, mb, acc0);
                        else simdgroup_multiply_accumulate(acc1, ma, mb, acc1);
                    }
                }
            }
            xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
            xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
            xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
            const long n0 = long(nbase) + long(fm), n1 = n0 + 8;
            const float sc0 = float(scales[n0 * GROUPS + g]), bi0 = float(biases[n0 * GROUPS + g]);
            const float sc1 = float(scales[n1 * GROUPS + g]), bi1 = float(biases[n1 * GROUPS + g]);
            out0 += sc0 * float2(acc0.thread_elements()[0], acc0.thread_elements()[1])
                + (bi0 - 128.0f * sc0) * xsum;
            out1 += sc1 * float2(acc1.thread_elements()[0], acc1.thread_elements()[1])
                + (bi1 - 128.0f * sc1) * xsum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float2 part[NSG * CT * 32];
    part[(0 * NSG + sg) * 32 + lane] = out0;
    part[(1 * NSG + sg) * 32 + lane] = out1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float2 t0 = float2(0.0f), t1 = float2(0.0f);
        for (int i = 0; i < NSG; ++i) {
            t0 += part[(0 * NSG + i) * 32 + lane];
            t1 += part[(1 * NSG + i) * 32 + lane];
        }
        const long n0 = long(nbase) + long(fm), n1 = n0 + 8;
        if (r0) { y[long(fn_) * N + n0] = bfloat16_t(t0.x); y[long(fn_) * N + n1] = bfloat16_t(t1.x); }
        if (r1) { y[(long(fn_) + 1) * N + n0] = bfloat16_t(t0.y); y[(long(fn_) + 1) * N + n1] = bfloat16_t(t1.y); }
    }
}
```

Do not use this insertion if the compiler rejects runtime indexing into simdgroup matrix control flow. In that event, stop and report the compile error rather than scanning geometry or rewriting unrelated kernels.

- [ ] **Step 2: Compile the Metal source before adding dispatch**

Run:

```bash
zig build -Doptimize=ReleaseFast 2>&1 | tee artifacts/qwen38_native_staged_qmm_20261203/native_kernel_build.log
```

Expected: exit 0. Since the new kernel is not yet referenced, this step alone does not establish correctness or justify enabling it.

### Task 5: Wire Opt-In Pipeline Creation and Fallback

**Files:**
- Modify: `src/metal_infer/qwen38_verify.m:79-84`
- Modify: `src/metal_infer/qwen38_verify.m:226-264`
- Modify: `src/metal_infer/qwen38_verify.m:385-413`

- [ ] **Step 1: Add the optional pipeline field**

Add beside `p_qmm_ct2_k17408`:

```objc
id<MTLComputePipelineState> p_qmm_tiled_k17408;
```

- [ ] **Step 2: Select CT=2/NSG=8 only for the opted-in exact shape**

Replace the existing K=17408 selection branch with:

```objc
} else if ((qw->n % 32) == 0 && qw->k == 17408) {
    if (qw->n == 5120 && eng->p_qmm_tiled_k17408) {
        pso = eng->p_qmm_tiled_k17408;
        nsg = 8; ct = 2;
    } else {
        pso = eng->p_qmm_ct2_k17408;
        nsg = 16; ct = 4;
    }
}
```

The existing `encode_qmm` body must remain responsible for all buffer binding and the single dispatch; do not add a commit or wait.

- [ ] **Step 3: Create the pipeline only under the experiment switch**

Immediately after the existing `p_qmm_ct2_k17408` creation, add:

```objc
eng->p_qmm_tiled_k17408 = nil;
if (getenv("DMLX_Q38_VERIFY_MLP_DOWN_TILED") != NULL) {
    eng->p_qmm_tiled_k17408 = make_pso(dev, lib, "q38_qmm_sg8_tiled_k17408");
}
```

Do not add this optional pointer to the required-pipeline check. A nil optional pipeline therefore takes the fallback in Task 5 Step 2, while the default path remains unchanged.

- [ ] **Step 4: Build both configurations**

Run:

```bash
zig build -Doptimize=ReleaseFast
DMLX_Q38_VERIFY_MLP_DOWN_TILED=1 zig build -Doptimize=ReleaseFast
```

Expected: both exit 0. Environment variables do not change compilation here; the second command is a smoke check that opt-in does not alter build behavior, not a runtime test.

### Task 6: Verify Native Correctness and Required Test Suites

**Files:**
- Create: `artifacts/qwen38_native_staged_qmm_20261203/native_oracle_{plain,tiled}_server.log`
- Create: `artifacts/qwen38_native_staged_qmm_20261203/final_*.log`

- [ ] **Step 1: Capture plain and tiled native oracle logs**

Run plain first and preserve the overwritten temporary log before running tiled:

```bash
set -o pipefail
DMLX_QWEN38_NATIVE_ORACLE=1 ./.auto/measure.sh 2>&1 | tee artifacts/qwen38_native_staged_qmm_20261203/native_oracle_plain_console.log
cp /tmp/dmlx_auto_last_server.log artifacts/qwen38_native_staged_qmm_20261203/native_oracle_plain_server.log
DMLX_QWEN38_NATIVE_ORACLE=1 DMLX_Q38_VERIFY_MLP_DOWN_TILED=1 ./.auto/measure.sh 2>&1 | tee artifacts/qwen38_native_staged_qmm_20261203/native_oracle_tiled_console.log
cp /tmp/dmlx_auto_last_server.log artifacts/qwen38_native_staged_qmm_20261203/native_oracle_tiled_server.log
```

Expected: every `[NATIVE_ORACLE]` line has `argmax=L/L`; tiled `max_dlogits` and `max_dhidden` are no worse than plain for the corresponding rows. Any mismatch stops adoption and triggers Task 7 Step 2 rollback.

- [ ] **Step 2: Run the four core cases and greedy/memory checks without oracle overhead**

Run:

```bash
set -o pipefail
DMLX_Q38_VERIFY_MLP_DOWN_TILED=1 ./.auto/measure.sh 2>&1 | tee artifacts/qwen38_native_staged_qmm_20261203/final_measure.log
cp /tmp/dmlx_auto_last_run.json artifacts/qwen38_native_staged_qmm_20261203/final_run.json
cp /tmp/dmlx_auto_last_server.log artifacts/qwen38_native_staged_qmm_20261203/final_server.log
./.auto/checks.sh 2>&1 | tee artifacts/qwen38_native_staged_qmm_20261203/final_checks.log
```

Expected: all checks pass, both greedy cases match the existing golden byte-for-byte, all four cases are non-degenerate, and peak RSS <= 34 GB. The JSON must show Core GMean > 44.76 tok/s and short greedy >= 47.07 tok/s.

- [ ] **Step 3: Run Metal-specific suites**

Run:

```bash
set -o pipefail
bash scripts/run_kernel_tests.sh 2>&1 | tee artifacts/qwen38_native_staged_qmm_20261203/final_kernel_tests.log
bash scripts/run_mla_attention_test.sh 2>&1 | tee artifacts/qwen38_native_staged_qmm_20261203/final_mla_attention.log
```

Expected: both commands exit 0. Do not ignore a failure because the end-to-end benchmark passed.

- [ ] **Step 4: Run the project test target**

Run:

```bash
set -o pipefail
make test 2>&1 | tee artifacts/qwen38_native_staged_qmm_20261203/final_make_test.log
```

Expected: exit 0. If it reproduces only the already-documented global-state isolation failures, rerun the affected tests individually, save those outputs beside `final_make_test.log`, and report the suite limitation explicitly; never claim the full suite is green when it is red.

### Task 7: Keep or Completely Roll Back the Native Experiment

**Files:**
- Modify only if keeping: `src/metal_infer/qwen38_verify_kernels.h`
- Modify only if keeping: `src/metal_infer/qwen38_verify.m`
- Create: `artifacts/qwen38_native_staged_qmm_20261203/final_verdict.txt`

- [ ] **Step 1: Keep only when every gate passed**

If Tasks 2, 3, and 6 all pass and `final_run.json` exceeds both performance thresholds, write the actual metrics to `final_verdict.txt`, then commit:

```bash
git add src/metal_infer/qwen38_verify_kernels.h src/metal_infer/qwen38_verify.m
git commit --no-verify -m "perf(qwen38): add opt-in staged MLP down QMM"
```

Expected: an opt-in commit only; no default flip and no other projection. Broader adoption requires a separate approved design.

- [ ] **Step 2: Roll back all native changes on any failure**

If the native kernel, oracle, greedy, memory, tests, or performance gate fails, restore only the two native files to the approved baseline without touching the benchmark instrumentation or plan:

```bash
git restore --source=89dda37 -- src/metal_infer/qwen38_verify_kernels.h src/metal_infer/qwen38_verify.m
git status --short
zig build -Doptimize=ReleaseFast
```

Expected: no native diff and a clean ReleaseFast build. Record the failed gate and actual measurements in `final_verdict.txt`; do not retain a disabled but unsuccessful native implementation.

- [ ] **Step 3: Final workspace and artifact check**

Run:

```bash
git status --short --branch
ls -1 artifacts/qwen38_native_staged_qmm_20261203
```

Expected: no generated logs are tracked, no unrelated files changed, and the final report distinguishes verified results from any unexecuted conditional tasks. Do not merge to main.
