# Qwen3.8 Verify Table16 QMM Probe Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run a standalone cold-weight ABBA microbenchmark that decides whether Table16 plus an FP32 epilogue beats the existing native `mlp_down` QMM without increasing numerical error.

**Architecture:** Keep all production routing untouched. One Objective-C harness compiles the existing native QMM and a fixed-shape candidate, validates both against a CPU reference, and measures qmm-only and prepare+qmm with 24 rotating weight sets. A shell driver runs A1/B1/B2/A2 and writes a machine-readable verdict; native integration requires a separate plan only after a GO.

**Tech Stack:** Objective-C, Metal Shading Language, Foundation, Bash, Python 3 standard library, JSON.

---

## File Map

- Create `tests/test_qwen38_table16_qmm.m`: fixed-shape CPU reference, Metal candidate, correctness checks, and timed arms; no serving entry points.
- Create `scripts/test_qwen38_table16_qmm.sh`: compile once, run ABBA sequentially, calculate gates, and preserve logs.
- Create `artifacts/qwen38_verify_table16_qmm_20261204/`: untracked binary, logs, and `verdict.json`.
- Do not modify `src/metal_infer/qwen38_verify.m`, `src/metal_infer/qwen38_verify_kernels.h`, `build.zig`, model weights, or Splash.

### Task 1: Establish the Baseline and Compile the Existing QMM

**Files:**
- Create: `tests/test_qwen38_table16_qmm.m`
- Create: `artifacts/qwen38_verify_table16_qmm_20261204/baseline.txt`

- [ ] **Step 1: Record the immutable baseline**

```bash
mkdir -p artifacts/qwen38_verify_table16_qmm_20261204
{
  echo "spec=docs/superpowers/specs/2026-12-04-qwen38-verify-table16-qmm-design.md"
  echo "shape=M8_K17408_N5120_Q4_GS64"
  echo "qmm_only_reduction_pct=10"
  echo "prepare_plus_qmm_reduction_pct=5"
  echo "cycles=24"
  git rev-parse HEAD
} > artifacts/qwen38_verify_table16_qmm_20261204/baseline.txt
git status --short
```

Expected: baseline records the current HEAD; only intentional artifacts and the spec's prior commits are present.

- [ ] **Step 2: Start the harness with BF16 conversion and compile the current kernel**

Create `tests/test_qwen38_table16_qmm.m` with these exact support routines, importing `kQwen38VerifyMSL` from the existing header:

```objc
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#import "src/metal_infer/qwen38_verify_kernels.h"

enum { M = 8, K = 17408, N = 5120, GS = 64, CYCLES = 24, REPS = 96 };

static double now_ms(void) {
    return (double)clock_gettime_nsec_np(CLOCK_MONOTONIC) / 1e6;
}

static uint16_t bf16_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    u = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    return (uint16_t)u;
}

static float bf16_value(uint16_t x) {
    uint32_t u = (uint32_t)x << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static float frand(float scale) {
    return scale * ((float)rand() / (float)RAND_MAX * 2.0f - 1.0f);
}
```

In `main`, create the default device and compile `kQwen38VerifyMSL`; fail if `q38_qmm_sg8_ct2_k17408` cannot create a pipeline. This first compile check must pass before adding the candidate.

- [ ] **Step 3: Compile the baseline harness**

```bash
clang -fobjc-arc -O2 -Wall -Wextra -I. \
  -framework Foundation -framework Metal \
  tests/test_qwen38_table16_qmm.m \
  -o artifacts/qwen38_verify_table16_qmm_20261204/test_qwen38_table16_qmm
```

Expected: exit 0. A `main` that only compiles the pipeline is sufficient for this step.

### Task 2: Add the Candidate and CPU Correctness Gate

**Files:**
- Modify: `tests/test_qwen38_table16_qmm.m`
- Create: `artifacts/qwen38_verify_table16_qmm_20261204/correctness.log`

- [ ] **Step 1: Add the fixed-shape Table16 Metal source**

Add this candidate string to the harness. It deliberately retains the current BN32/WK16 geometry and direct MLX weight reads.

```objc
static const char kTable16MSL[] = R"MSL(
#include <metal_stdlib>
using namespace metal;

inline uint t16_xt_offset(uint j, uint kp, uint m) {
    return (((j >> 2) * 8 + kp) * 4 + (m >> 1)) * 8 + (j & 3) * 2 + (m & 1);
}
inline uint2 t16_klogical(uint k) {
    return uint2(4 * (k >> 5) + 2 * ((k >> 4) & 1) + ((k >> 1) & 1),
                 2 * ((k >> 2) & 3) + (k & 1));
}
inline void t16_mma(thread float2 &c, bfloat2 a, bfloat2 b) {
    simdgroup_matrix<bfloat, 8, 8> A, B;
    simdgroup_matrix<float, 8, 8> C, D;
    A.thread_elements()[0] = a.x; A.thread_elements()[1] = a.y;
    B.thread_elements()[0] = b.x; B.thread_elements()[1] = b.y;
    C.thread_elements()[0] = c.x; C.thread_elements()[1] = c.y;
    simdgroup_multiply_accumulate(D, A, B, C);
    c.x = D.thread_elements()[0]; c.y = D.thread_elements()[1];
}

kernel void t16_prepare(
    const device bfloat* x [[buffer(0)]],
    device bfloat* table [[buffer(1)]],
    device float* sums [[buffer(2)]],
    uint tgx [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint K = 17408, SPANS = K / 64;
    const uint unit = tgx * 4 + sg, span = unit / 8, row = unit % 8;
    if (span >= SPANS) return;
    const uint k = span * 64 + 2 * lane;
    const bfloat a = x[row * K + k], b = x[row * K + k + 1];
    const uint2 l = t16_klogical(2 * lane);
    table[span * 512 + t16_xt_offset(l.x, l.y, row)] = a;
    table[span * 512 + t16_xt_offset(l.x, l.y + 1, row)] = b;
    float s = float(a) + float(b);
    s += simd_shuffle_xor(s, 1); s += simd_shuffle_xor(s, 2);
    s += simd_shuffle_xor(s, 4); s += simd_shuffle_xor(s, 8);
    if ((lane & 15) == 0) sums[(span * 2 + lane / 16) * 8 + row] = s;
}

#define T16_STEP(CI) do { \
    float2 dot = float2(0); \
    _Pragma("unroll") for (int g = 0; g < 4; ++g) { \
        const int lo = g >> 1, hi = 2 + (g >> 1); \
        const uint qv = ((g & 1) == 0) \
            ? ((wq##CI[lo] & 0xFFFFu) | (wq##CI[hi] << 16)) \
            : ((wq##CI[lo] >> 16) | (wq##CI[hi] & 0xFFFF0000u)); \
        _Pragma("unroll") for (int i = 0; i < 4; ++i) { \
            const uint pr = ((qv >> (4 * i)) & 0x000F000Fu) | 0x43004300u; \
            const bfloat2 a = as_type<bfloat2>(pr); \
            const bfloat2 b = ((thread const bfloat2*)&bq[g])[i]; \
            t16_mma(dot, a, b); \
        } \
    } \
    out[CI] = fma(float2(sc##CI), dot, out[CI]); \
    out[CI] = fma(float2(fma(-128.0f, sc##CI, bs##CI)), xsum, out[CI]); \
} while (0)

kernel void t16_qmm(
    const device bfloat* table [[buffer(0)]],
    const device float* sums [[buffer(1)]],
    const device uint* w_q [[buffer(2)]],
    const device bfloat* scales [[buffer(3)]],
    const device bfloat* biases [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant int* dims [[buffer(6)]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgx [[threadgroup_position_in_grid]]) {
    constexpr int K = 17408, WK = 16, BK = 128, GS = 64, BN = 32;
    constexpr long ROW_BYTES = K / 2;
    constexpr int GROUPS = K / GS;
    const int M = dims[0], N = dims[2];
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long col = long(tgx) * BN;
    const bool r0 = int(fn) < M, r1 = int(fn) + 1 < M;
    const device uchar* wl = (const device uchar*)w_q + (col + long(fm)) * ROW_BYTES + 8 * fn;
    const long sb = (col + long(fm)) * GROUPS + (fn >> 2);
    float2 out0 = float2(0), out1 = float2(0), out2 = float2(0), out3 = float2(0);
    float2 out[4] = {out0, out1, out2, out3};
    threadgroup float2 part[15 * 4 * 32];
    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        vec<bfloat, 8> bq[4];
        float2 xsum = float2(0);
        _Pragma("unroll") for (int g = 0; g < 4; ++g) {
            const uint span = k / 64 + (g >> 1), j = (g & 1) * 4;
            bq[g] = *((const device vec<bfloat, 8>*)(table + span * 512 + t16_xt_offset(j, fm, fn)));
            xsum += *((const device float2*)(sums + (span * 2 + (g & 1)) * 8 + fn));
        }
        const uint4 wq0 = *((const device uint4*)(wl + 0 * ROW_BYTES + k / 2));
        const uint4 wq1 = *((const device uint4*)(wl + 8 * ROW_BYTES + k / 2));
        const uint4 wq2 = *((const device uint4*)(wl + 16 * ROW_BYTES + k / 2));
        const uint4 wq3 = *((const device uint4*)(wl + 24 * ROW_BYTES + k / 2));
        const float sc0 = float(scales[sb + 0 * GROUPS + k / GS]);
        const float sc1 = float(scales[sb + 8 * GROUPS + k / GS]);
        const float sc2 = float(scales[sb + 16 * GROUPS + k / GS]);
        const float sc3 = float(scales[sb + 24 * GROUPS + k / GS]);
        const float bs0 = float(biases[sb + 0 * GROUPS + k / GS]);
        const float bs1 = float(biases[sb + 8 * GROUPS + k / GS]);
        const float bs2 = float(biases[sb + 16 * GROUPS + k / GS]);
        const float bs3 = float(biases[sb + 24 * GROUPS + k / GS]);
        T16_STEP(0); T16_STEP(1); T16_STEP(2); T16_STEP(3);
    }
    if (sgid > 0) {
        for (int ci = 0; ci < 4; ++ci)
            part[((int(sgid) - 1) * 4 + ci) * 32 + int(lane)] = out[ci];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float2 total[4] = {out[0], out[1], out[2], out[3]};
        for (int wk = 0; wk < WK - 1; ++wk)
            for (int ci = 0; ci < 4; ++ci) total[ci] += part[(wk * 4 + ci) * 32 + int(lane)];
        for (int ci = 0; ci < 4; ++ci) {
            if (r0) y[long(fn) * N + col + ci * 8 + long(fm)] = bfloat(total[ci].x);
            if (r1) y[(long(fn) + 1) * N + col + ci * 8 + long(fm)] = bfloat(total[ci].y);
        }
    }
}
)MSL";
```

Concatenate `kQwen38VerifyMSL` and `kTable16MSL` as two separate libraries rather than textual inclusion. Create `t16_prepare` and `t16_qmm` pipelines from the second library.

- [ ] **Step 2: Add deterministic buffers and the CPU reference**

Allocate one activation, 24 weight/scale/bias triples, table, sums, and two outputs with `MTLResourceStorageModeShared`. Seed with `srand(12345)`. Fill activation with `bf16_bits(frand(0.02f))`, codes with random `uint32_t`, scales with `bf16_bits(0.005f + fabsf(frand(0.01f)))`, and biases with `bf16_bits(frand(0.02f))`.

Use this CPU reference for rows `{0,3,7}` and columns `{0,1,17,255,1024,4095,5119}`:

```objc
static double cpu_qmm(const uint16_t *x, const uint32_t *w,
                      const uint16_t *scales, const uint16_t *biases,
                      uint32_t row, uint32_t col) {
    double sum = 0.0;
    for (uint32_t k = 0; k < K; ++k) {
        const uint32_t code = (w[(size_t)col * (K / 8) + k / 8] >> (4 * (k % 8))) & 15u;
        const uint32_t g = k / GS;
        const float s = bf16_value(scales[(size_t)col * (K / GS) + g]);
        const float b = bf16_value(biases[(size_t)col * (K / GS) + g]);
        sum += (double)bf16_value(x[(size_t)row * K + k]) * ((double)s * code + b);
    }
    return sum;
}
```

Encode plain once and prepare+Table16 once. Check every output for finite values and report full-output `max_abs_diff`/RMS diff. For the 21 CPU-reference elements, compute baseline and candidate max/RMS absolute error. Exit nonzero unless all values are finite and:

```text
candidate_rms <= max(1.25 * baseline_rms, 1e-6)
candidate_max <= max(1.25 * baseline_max, 1e-4)
```

Print one `CORRECTNESS ...` line containing all six error values and the full-output diff. If the candidate is numerically wrong, fix indexing before any timing; do not relax the gate.

- [ ] **Step 3: Compile and run correctness only**

Add an `--arm correctness` mode that performs Task 2 but no timing, then run:

```bash
clang -fobjc-arc -O2 -Wall -Wextra -I. \
  -framework Foundation -framework Metal \
  tests/test_qwen38_table16_qmm.m \
  -o artifacts/qwen38_verify_table16_qmm_20261204/test_qwen38_table16_qmm
artifacts/qwen38_verify_table16_qmm_20261204/test_qwen38_table16_qmm \
  --arm correctness 2>&1 | tee artifacts/qwen38_verify_table16_qmm_20261204/correctness.log
```

Expected: exit 0 and `CORRECTNESS PASS`; any Metal compile error or numerical gate failure stops the experiment.

### Task 3: Measure qmm-only and prepare+qmm

**Files:**
- Modify: `tests/test_qwen38_table16_qmm.m`
- Create: `scripts/test_qwen38_table16_qmm.sh`

- [ ] **Step 1: Add one-command-buffer-per-repetition timing**

Implement this encoder contract:

```text
plain qmm-only:       existing QMM, N/32 threadgroups, 512 threads
Table16 qmm-only:     Table16 QMM, N/32 threadgroups, 512 threads
Table16 prepare:      544 threadgroups, 128 threads; unit=tg*4+simdgroup covers span,row
Table16 total:        prepare, buffer barrier, Table16 QMM in the same command buffer
plain total:          identical to plain qmm-only
```

Use 96 repetitions and weight index `rep % 24`. Warm each path once outside the timed region. For every repetition, create a command buffer, encode, commit, wait until completed, and accumulate `now_ms()` around that complete cycle. Divide by 96. Prepare the Table16 activation once before qmm-only; total mode must encode prepare on every repetition.

Add `--arm plain` and `--arm table16`. Each prints exactly one final JSON line:

```json
{"arm":"plain","qmm_ms":0.0,"total_ms":0.0,"baseline_cpu_max":0.0,"baseline_cpu_rms":0.0,"candidate_cpu_max":0.0,"candidate_cpu_rms":0.0}
```

Replace zeroes with measured values. Any `MTLCommandBufferStatusError` is a failed run, not a timing sample.

- [ ] **Step 2: Create the ABBA driver**

Create `scripts/test_qwen38_table16_qmm.sh`:

```bash
#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT=artifacts/qwen38_verify_table16_qmm_20261204
mkdir -p "$OUT"
clang -fobjc-arc -O2 -Wall -Wextra -I. \
  -framework Foundation -framework Metal \
  tests/test_qwen38_table16_qmm.m -o "$OUT/test_qwen38_table16_qmm"
"$OUT/test_qwen38_table16_qmm" --arm correctness 2>&1 | tee "$OUT/correctness.log"
for item in a1:plain b1:table16 b2:table16 a2:plain; do
  run=${item%%:*}; arm=${item##*:}
  "$OUT/test_qwen38_table16_qmm" --arm "$arm" 2>&1 | tee "$OUT/${run}.log"
done
python3 - <<'PY'
import json, statistics
from pathlib import Path
p = Path('artifacts/qwen38_verify_table16_qmm_20261204')
def last_json(name):
    lines = (p / f'{name}.log').read_text().splitlines()
    return json.loads(next(line for line in reversed(lines) if line.startswith('{"arm"')))
r = {name: last_json(name) for name in ('a1', 'b1', 'b2', 'a2')}
a = {key: statistics.median(r[name][key] for name in ('a1', 'a2')) for key in ('qmm_ms', 'total_ms')}
b = {key: statistics.median(r[name][key] for name in ('b1', 'b2')) for key in ('qmm_ms', 'total_ms')}
reduction = {key: 100 * (a[key] - b[key]) / a[key] for key in a}
spread = {key: abs(r['a1'][key] - r['a2'][key]) for key in a}
improvement = {key: a[key] - b[key] for key in a}
gates = {
    'qmm_reduction_gte_10pct': reduction['qmm_ms'] >= 10,
    'total_reduction_gte_5pct': reduction['total_ms'] >= 5,
    'qmm_improvement_above_spread': improvement['qmm_ms'] > spread['qmm_ms'],
    'total_improvement_above_spread': improvement['total_ms'] > spread['total_ms'],
    'candidate_cpu_rms_gate': r['b1']['candidate_cpu_rms'] <= max(1.25 * r['b1']['baseline_cpu_rms'], 1e-6),
    'candidate_cpu_max_gate': r['b1']['candidate_cpu_max'] <= max(1.25 * r['b1']['baseline_cpu_max'], 1e-4),
}
verdict = {'runs': r, 'a_median_ms': a, 'b_median_ms': b,
           'reduction_pct': reduction, 'improvement_ms': improvement,
           'baseline_spread_ms': spread, 'gates': gates,
           'decision': 'GO' if all(gates.values()) else 'NO_GO'}
(p / 'verdict.json').write_text(json.dumps(verdict, indent=2) + '\n')
print(json.dumps(verdict, indent=2))
PY
```

Make the script executable. Do not add it to `make test`; it is a GPU benchmark with large temporary weight buffers.

- [ ] **Step 3: Build and run the complete ABBA probe**

```bash
bash scripts/test_qwen38_table16_qmm.sh 2>&1 | \
  tee artifacts/qwen38_verify_table16_qmm_20261204/driver.log
```

Expected: correctness passes first, then four complete arms and `verdict.json`. NO_GO is a valid completed experiment, not a script failure.

### Task 4: Record the Decision Without Touching Serving

**Files:**
- Modify: `docs/superpowers/specs/2026-12-04-qwen38-verify-table16-qmm-design.md`
- Create: `artifacts/qwen38_verify_table16_qmm_20261204/verdict.json`

- [ ] **Step 1: Verify the no-serving boundary**

```bash
git diff --check
git diff -- src/metal_infer/qwen38_verify.m src/metal_infer/qwen38_verify_kernels.h
git status --short
```

Expected: no native diff. Only the harness, driver, spec result, and intentional untracked artifacts change.

- [ ] **Step 2: Commit the probe before recording its result**

```bash
git add tests/test_qwen38_table16_qmm.m scripts/test_qwen38_table16_qmm.sh \
  docs/superpowers/plans/2026-12-04-qwen38-verify-table16-qmm-probe.md
git commit --no-verify -m "bench(qwen38): probe Table16 verify QMM"
```

Expected: one benchmark-only commit. The correctness command and full ABBA script have already run on this exact content.

- [ ] **Step 3: Append the measured result to the spec**

Record actual A/B qmm and total medians, reductions, baseline spreads, CPU errors, all gate values, and GO/NO_GO. Reference `artifacts/qwen38_verify_table16_qmm_20261204/verdict.json`.

On NO_GO, state that native integration was not attempted and Table16 is closed without geometry scanning. On GO, state only that the microgate passed; write a separate native integration plan before modifying serving.

```bash
git add docs/superpowers/specs/2026-12-04-qwen38-verify-table16-qmm-design.md
git commit --no-verify -m "docs(qwen38): record Table16 QMM probe"
```

Expected: raw artifacts remain untracked and preserved; main is untouched.