# Qwen3.8 Large-M Prefill Staged QMM Probe Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decide from a fixed M=512 cold-weight ABBA whether a direct-MLX-weight BF16 staged kernel beats stock MLX QMM by at least 20% without increasing numerical error.

**Architecture:** Add one standalone Zig benchmark that creates real MLX quantized weights, calls stock MLX or a benchmark-only MetalPerformancePrimitives kernel, and checks selected outputs against a CPU affine reference. Each ABBA arm runs in a separate process; no production model or QMM routing changes are allowed.

**Tech Stack:** Zig 0.16+, MLX C API, Metal Shading Language, MetalPerformancePrimitives, Bash, Python 3 standard library, JSON.

---

## File Map

- Create `src/bench_prefill_staged.zig`: fixed-shape stock/candidate calls, numerical checks, and pipelined timing.
- Modify `build.zig`: add `bench-prefill-staged` and `run-bench-prefill-staged`, following `bench-verify-sg8` registration.
- Create `scripts/test_qwen38_prefill_staged_qmm.sh`: independent-process ABBA and machine verdict.
- Create `artifacts/qwen38_prefill_staged_qmm_20261204/`: logs, build output, and `verdict.json`.
- Do not modify `src/models/qwen38.zig`, `src/models/verify_qmm.zig`, native verify, ANE, model files, or Splash.

### Task 1: Register the Benchmark and Establish RED

**Files:**
- Create: `src/bench_prefill_staged.zig`
- Modify: `build.zig` near the existing `bench-verify-sg8` target
- Create: `artifacts/qwen38_prefill_staged_qmm_20261204/baseline.txt`

- [ ] **Step 1: Record the fixed experiment contract**

```bash
mkdir -p artifacts/qwen38_prefill_staged_qmm_20261204
{
  echo "shape=M512_K17408_N5120_Q4_GS64"
  echo "row_tile=128 columns=64 k_step=64 simdgroups=4 rows_per_sg=32"
  echo "cycles=24 minimum_reduction_pct=20"
  git rev-parse HEAD
} > artifacts/qwen38_prefill_staged_qmm_20261204/baseline.txt
```

- [ ] **Step 2: Create a stock-only benchmark with a candidate correctness test**

Copy the array imports, `EagerContext`, `timePipelinedCycle`, and 24-weight materialization pattern from `src/bench_verify_dense_ceiling.zig`. Use only:

```zig
const M: i32 = 512;
const K: i32 = 17408;
const N: i32 = 5120;
const CYCLES = 24;
const REPS = 24;
const cfg = quantize_mod.QuantConfig{ .group_size = 64, .bits = 4 };
```

Generate x as `[M,K]` BF16 with seed fixed by MLX random key and each weight as `[N,K]` quantized Q4/GS64. Implement:

```zig
fn stockCall(ctx: EagerContext, x: Array, qw: quantize_mod.QuantizedWeight) !Array {
    return quantize_mod.quantizedMatmul(ctx, x, qw, true);
}

fn candidateCall(ctx: EagerContext, x: Array, qw: quantize_mod.QuantizedWeight) !Array {
    _ = ctx;
    _ = x;
    _ = qw;
    return error.CandidateMissing;
}
```

`--arm correctness` must call both stock and candidate on weight zero. Initially it fails with `CandidateMissing`, proving the test exercises the missing candidate. `--arm stock` times only stock; `--arm candidate` times only candidate.

- [ ] **Step 3: Register and run RED**

Add a `bench-prefill-staged` executable and `run-bench-prefill-staged` run step with the `mlx` import and argument forwarding, mirroring `bench-verify-sg8` exactly.

```bash
zig build run-bench-prefill-staged -Doptimize=ReleaseFast -- --arm correctness \
  2>&1 | tee artifacts/qwen38_prefill_staged_qmm_20261204/red_missing_candidate.log
```

Expected: build succeeds, then exits nonzero with `CandidateMissing`.

### Task 2: Add the Fixed MPP Kernel and CPU Correctness

**Files:**
- Modify: `src/bench_prefill_staged.zig`
- Create: `artifacts/qwen38_prefill_staged_qmm_20261204/correctness.log`

- [ ] **Step 1: Add the benchmark-only Metal source**

Use the following fixed dataflow. The helper functions for MLX kernel creation take input names `x,w_q,scales,biases`, output `y`, and `ensure_row_contiguous=true`.

```metal
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void q38_prefill_staged(
    device bfloat* input [[buffer(0)]],
    device const uint* weights [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device bfloat* output [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr int K = 17408, N = 5120, KS = 64, COLS = 64, ROWS = 32;
    constexpr int STEPS = K / KS, GROUPS = K / 64;
    threadgroup half stage[2 * COLS * KS];
    const uint col = tid / 2, half_group = tid & 1;
    const uint n = tile.y * COLS + col;
    const ulong row_bytes = K / 2;
    auto load = [&](uint step, thread uint4 &packed, thread float &sc, thread float &bi) {
        const device uchar* p = (const device uchar*)weights + n * row_bytes + step * 32 + half_group * 16;
        packed = *((const device uint4*)p);
        sc = float(scales[n * GROUPS + step]);
        bi = float(biases[n * GROUPS + step]);
    };
    auto dequant = [&](uint step, uint4 packed, float sc, float bi, uint buffer) {
        device half* dst = stage + buffer * COLS * KS + col * KS + half_group * 32;
        _Pragma("unroll") for (uint word = 0; word < 4; ++word) {
            _Pragma("unroll") for (uint j = 0; j < 8; ++j) {
                const uint code = (packed[word] >> (4 * j)) & 15u;
                dst[word * 8 + j] = half(fma(float(code), sc, bi));
            }
        }
    };

    device bfloat* rows_input = input + (tile.x * 128 + sg * ROWS) * K;
    auto a = tensor(rows_input, dextents<int, 2>{K, ROWS}, array<int, 2>{1, K});
    constexpr auto desc = matmul2d_descriptor(ROWS, COLS, KS, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> operation;
    auto a0 = a.template slice<KS, ROWS>(0, 0);
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt(stage,
        dextents<int, 2>{KS, COLS}, array<int, 2>{1, KS});
    auto b0 = bt.template slice<KS, COLS>(0, 0);
    auto acc = operation.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    _Pragma("unroll") for (uint i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    uint4 current, next;
    float current_sc, current_bi, next_sc, next_bi;
    load(0, current, current_sc, current_bi);
    for (uint step = 0; step < STEPS; ++step) {
        const bool more = step + 1 < STEPS;
        if (more) load(step + 1, next, next_sc, next_bi);
        const uint buffer = step & 1;
        dequant(step, current, current_sc, current_bi, buffer);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tensor<threadgroup half, dextents<int, 2>, tensor_inline> current_bt(stage + buffer * COLS * KS,
            dextents<int, 2>{KS, COLS}, array<int, 2>{1, KS});
        auto b = current_bt.template slice<KS, COLS>(0, 0);
        auto a_slice = a.template slice<KS, ROWS>(step * KS, 0);
        operation.run(a_slice, b, acc);
        if (more) {
            current = next; current_sc = next_sc; current_bi = next_bi;
        }
    }
    _Pragma("unroll") for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto index = acc.get_multidimensional_index(i);
        const ulong row = tile.x * 128 + sg * ROWS + index[1];
        const ulong out_col = tile.y * COLS + index[0];
        output[row * N + out_col] = bfloat(acc[i]);
    }
}
```

The unused `lane` parameter may be omitted. Grid is `(4,80)` threadgroups with `(128,1,1)` threads. The next-stage loads are issued before current-stage dequant; one barrier per step is sufficient because stage reuse alternates and the following step's barrier separates reuse from the previous matmul.

- [ ] **Step 2: Wire candidate output and grid**

Create the fast Metal kernel once, then set:

```zig
const cfg = c.c.mlx_fast_metal_kernel_config_new();
defer c.c.mlx_fast_metal_kernel_config_free(cfg);
try c.check(c.c.mlx_fast_metal_kernel_config_set_grid(cfg, 4 * 128, 80 * 128, 1));
try c.check(c.c.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
const out_dims = [_]i32{ M, N };
try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_dims, 2, c.c.MLX_BFLOAT16));
```

Pass x, packed weights, scales, and biases in that order on the current default GPU stream. Do not add host synchronization inside `candidateCall`; correctness and timing use the same outer eval functions as stock.

- [ ] **Step 3: Add the CPU affine reference and full-output checks**

After eval, read BF16 as host `u16` and Q4 codes as little-endian 8-code words. For rows `{0,1,31,32,127,128,511}` and columns `{0,1,17,255,1024,4095,5119}`, compute:

```text
reference = sum over k of float(x[row,k]) * (float(scale[col,k/64]) * code[col,k] + float(bias[col,k/64]))
```

Use f64 for the reference accumulation. Report stock/candidate max and RMS absolute error over those 49 elements and full-output max/RMS diff plus nonfinite count. Fail unless all outputs are finite and:

```text
candidate_rms <= max(1.25 * stock_rms, 1e-6)
candidate_max <= max(1.25 * stock_max, 1e-4)
```

- [ ] **Step 4: Run GREEN**

```bash
set -o pipefail
zig build run-bench-prefill-staged -Doptimize=ReleaseFast -- --arm correctness \
  2>&1 | tee artifacts/qwen38_prefill_staged_qmm_20261204/correctness.log
```

Expected: `CORRECTNESS PASS`, zero nonfinite values, and candidate errors within the stated limits. Metal compile or numerical failure stops before timing; do not relax tolerances or change geometry.

### Task 3: Run Independent Cold-Weight ABBA

**Files:**
- Create: `scripts/test_qwen38_prefill_staged_qmm.sh`
- Create: `artifacts/qwen38_prefill_staged_qmm_20261204/{a1,b1,b2,a2}.log`
- Create: `artifacts/qwen38_prefill_staged_qmm_20261204/verdict.json`

- [ ] **Step 1: Create the independent-process driver**

```bash
#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT=artifacts/qwen38_prefill_staged_qmm_20261204
mkdir -p "$OUT"
zig build -Doptimize=ReleaseFast 2>&1 | tee "$OUT/build.log"
for item in a1:stock b1:candidate b2:candidate a2:stock; do
  run=${item%%:*}; arm=${item##*:}
  zig build run-bench-prefill-staged -Doptimize=ReleaseFast -- --arm "$arm" \
    2>&1 | tee "$OUT/${run}.log"
done
```

Each timed arm prints final JSON with `arm`, `ms`, `stock_cpu_max`, `stock_cpu_rms`, `candidate_cpu_max`, and `candidate_cpu_rms`. Use 24 pending calls and 24 materialized weights; formal call `i` uses weight `i`, not a repeated hot subset.

- [ ] **Step 2: Add the verdict calculation**

Parse the last JSON line from each log and calculate:

```python
import json, statistics
from pathlib import Path
p = Path('artifacts/qwen38_prefill_staged_qmm_20261204')
def read(name):
    lines = (p / f'{name}.log').read_text().splitlines()
    return json.loads(next(x for x in reversed(lines) if x.startswith('{"arm"')))
r = {name: read(name) for name in ('a1','b1','b2','a2')}
a = statistics.median(r[x]['ms'] for x in ('a1','a2'))
b = statistics.median(r[x]['ms'] for x in ('b1','b2'))
spread = abs(r['a1']['ms'] - r['a2']['ms'])
improvement = a - b
reduction = 100 * improvement / a
gates = {
  'reduction_gte_20pct': reduction >= 20,
  'improvement_above_spread': improvement > spread,
  'candidate_cpu_rms_gate': r['b1']['candidate_cpu_rms'] <= max(1.25*r['b1']['stock_cpu_rms'],1e-6),
  'candidate_cpu_max_gate': r['b1']['candidate_cpu_max'] <= max(1.25*r['b1']['stock_cpu_max'],1e-4),
}
verdict = {'runs':r,'a_median_ms':a,'b_median_ms':b,'reduction_pct':reduction,
           'improvement_ms':improvement,'baseline_spread_ms':spread,'gates':gates,
           'decision':'GO' if all(gates.values()) else 'NO_GO'}
(p/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n')
print(json.dumps(verdict,indent=2))
```

- [ ] **Step 3: Run the complete experiment**

```bash
chmod +x scripts/test_qwen38_prefill_staged_qmm.sh
set -o pipefail
bash scripts/test_qwen38_prefill_staged_qmm.sh 2>&1 | \
  tee artifacts/qwen38_prefill_staged_qmm_20261204/driver.log
```

Expected: correctness followed by four complete independent arms and a verdict. NO_GO is a completed experiment, not a driver failure.

### Task 4: Commit the Probe and Close the Route

**Files:**
- Modify: `docs/superpowers/specs/2026-12-04-qwen38-prefill-staged-qmm-design.md`

- [ ] **Step 1: Verify the production boundary**

```bash
git diff --check
git diff -- src/models/qwen38.zig src/models/verify_qmm.zig \
  src/metal_infer/qwen38_verify.m src/metal_infer/qwen38_verify_kernels.h
git status --short
```

Expected: no production diff; only benchmark files, script, spec, and intentional artifacts.

- [ ] **Step 2: Commit the tested benchmark**

```bash
git add src/bench_prefill_staged.zig build.zig scripts/test_qwen38_prefill_staged_qmm.sh \
  docs/superpowers/plans/2026-12-04-qwen38-prefill-staged-qmm-probe.md
git commit --no-verify -m "bench(qwen38): probe large-M staged prefill QMM"
```

- [ ] **Step 3: Record the actual decision**

Append A/B medians, reduction, spread, numerical errors, and all gates to the spec. On NO_GO, state that serving integration was not attempted and no geometry scan will follow. On GO, record only the microgate and require a separate serving integration plan.

```bash
git add docs/superpowers/specs/2026-12-04-qwen38-prefill-staged-qmm-design.md
git commit --no-verify -m "docs(qwen38): record large-M prefill QMM probe"
```

Raw artifacts remain untracked and preserved; main is untouched.