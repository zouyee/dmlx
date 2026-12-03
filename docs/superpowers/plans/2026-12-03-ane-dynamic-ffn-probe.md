# Dynamic ANE FFN Probe Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prove one ANE FFN program can evaluate 64 distinct dynamic-weight layers while bounding aned memory and recovering on unload.

**Architecture:** Build a standalone Objective-C harness with explicit private-API signature checks and IOSurface-backed inputs. Generate one MIL FFN function, alternate two weight-surface sets, compare three layers with a CPU reference, and repeat the run while recording timing and RSS.

**Tech Stack:** Objective-C, IOSurface, AppleNeuralEngine private API, MIL, Bash, Python 3 standard library.

---

## File Map

- Create `tests/test_ane_dynamic_ffn.m`: API checks, surface allocation, MIL generation, evaluation, CPU reference, and measurements.
- Create `scripts/test_ane_dynamic_ffn.sh`: compile/run the harness and preserve logs.
- Create `artifacts/ane_dynamic_ffn_probe_20261203/`: model source/blob, raw logs, and verdict.
- Do not modify serving, `src/metal_infer/ane_ffn.m`, build.zig, model weights, or main.

### Task 1: Add the API and Surface Smoke Harness

**Files:**
- Create: `tests/test_ane_dynamic_ffn.m`
- Create: `scripts/test_ane_dynamic_ffn.sh`

- [ ] **Step 1: Declare and check the private interface**

Use the same public-shape declarations as Splash for `_ANEModel`, `_ANEClient`, `_ANEIOSurfaceObject`, and `_ANERequest`. Check these methods with `method_getTypeEncoding` after removing numeric frame offsets:

```text
+[_ANEModel modelAtURL:key:]                         @@:@@
-[_ANEClient compileModel:options:qos:error:]        B@:@@I^@
-[_ANEClient compiledModelExistsFor:]                B@:@
-[_ANEClient purgeCompiledModel:]                    v@:@
-[_ANEClient loadModel:options:qos:error:]           B@:@@I^@
-[_ANEClient unloadModel:options:qos:error:]         B@:@@I^@
-[_ANEClient evaluateWithModel:options:request:qos:error:] B@:@@@I^@
+[_ANEIOSurfaceObject objectWithIOSurface:]          @@:^{__IOSurface=}
+[_ANERequest requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:transactionHandle:] @@:@@@@@@@@@
-[_ANERequest setCompletionHandler:]                  v@:@?
```

`dlopen` the private framework and fail without compiling if any class or signature is missing.

- [ ] **Step 2: Implement exact IOSurface layout**

Use this helper contract for every input and output:

```objc
static uint32_t row_bytes(uint32_t width, BOOL is_int8) {
    const uint32_t element = is_int8 ? 1 : 2;
    return (width * element + 63) / 64 * 64;
}
```

Create surfaces with width=channel count, height=row count, `kIOSurfaceBytesPerElement=1` for int8 or 2 for fp16, 64-byte-aligned row stride, and pixel formats `'L008'`/`'L00h'`. Check `IOSurfaceGetBytesPerRow` and `IOSurfaceGetAllocSize` against the requested values.

- [ ] **Step 3: Add the build script and smoke gate**

```bash
#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p artifacts/ane_dynamic_ffn_probe_20261203
clang -fobjc-arc -O2 -Wall -Wextra \
  -framework Foundation -framework IOSurface \
  tests/test_ane_dynamic_ffn.m -o artifacts/ane_dynamic_ffn_probe_20261203/test_ane_dynamic_ffn
artifacts/ane_dynamic_ffn_probe_20261203/test_ane_dynamic_ffn "$@"
```

Expected: `bash scripts/test_ane_dynamic_ffn.sh --smoke` prints `API_OK` and `SURFACE_OK`, with no model compilation.

### Task 2: Generate the FFN and CPU Reference

**Files:**
- Modify: `tests/test_ane_dynamic_ffn.m`

- [ ] **Step 1: Generate one dynamic-input MIL function**

Use `M=1024`, hidden=5120 split into two 2560-channel input segments, intermediate=17408 split into seven down segments `[2560,2560,2560,2560,2560,2560,2048]`. The function takes `x0,x1,tx`, `wg0,wg1,wu0,wu1,sg,su`, `wd0..wd6,sd`, and returns `y` with 5121 fp16 values per token.

Implement this dataflow:

```text
gate = Σ matmul(wg_k/128, x_k/128) * sg * tx
up   = Σ matmul(wu_k/128, x_k/128) * su * tx
h    = (0.5*gate) * (1 + tanh(0.5*gate)) * up
hr   = grouped_hadamard_512(h)
hq   = round_to_int8(hr * 127 / max(abs(hr), 2^-9))
ds   = Σ matmul(wd_i/128, hq_i/128) * sd
y    = concat(ds, max(abs(hr), 2^-9) * 128/127)
```

The only blob constant is the grouped Hadamard rotation. Every weight and activation is a function input; no layer weight enters the blob.

- [ ] **Step 2: Generate two independent weight sets**

Allocate each set's gate/up/down codes and fp16 scales once. Use deterministic int8 codes in `[-3,3]` with layer-specific seeds and nonzero row scales. Reuse both sets cyclically for layers 0..63 while evaluating the CPU reference on layers 0,31,63. This proves dynamic inputs without retaining 64 weight sets.

- [ ] **Step 3: Implement the sampled CPU reference**

For the first eight token rows of each sampled layer, compute gate/up/SwiGLU/down with the same rotation, intermediate quantization and join:

```text
joined = ds * (floor * 128/127) * tx
```

Compare each sampled layer with `sqrt(Σ(diff²)/Σ(reference²))`, require finite outputs and a nonzero output difference between layers.

### Task 3: Compile, Evaluate 64 Layers, and Analyze

**Files:**
- Modify: `tests/test_ane_dynamic_ffn.m`
- Create: `artifacts/ane_dynamic_ffn_probe_20261203/verdict.json`

- [ ] **Step 1: Add synchronous evaluation**

Write `model.mil` and the rotation-only `weights.bin` in the artifact model directory. Create the model with `modelAtURL:key:`, purge stale compilation, compile once with `kANEFModelType=kANEFModelMIL`, and load once. Read `ANEFModelDescription` to obtain procedure/input/output symbol indices. Build `_ANERequest` with `sharedEvents=nil`, set a completion handler that signals a dispatch semaphore, call `evaluateWithModel`, and wait for completion with a 10-second timeout. Count every call and fail on any error or non-finite output.

- [ ] **Step 2: Run two complete trials**

For each trial, evaluate all 64 layers using alternating weight sets. Sample process/aned RSS after layers 0,16,32,48,63 and after unload. Record compile, load, per-layer evaluation and unload timings separately from CPU staging. Verify three sampled layers against the CPU reference and require RMS <0.10.

- [ ] **Step 3: Emit and apply the verdict**

Write JSON containing:

```json
{
  "trials": [],
  "compile_count": 1,
  "load_count": 1,
  "evaluate_count": 64,
  "unload_count": 1,
  "max_aned_rss_growth_gib": 0.0,
  "max_unload_residual_fraction": 0.0,
  "max_rms_error": 0.0,
  "decision": "GO or NO_GO"
}
```

GO requires both trials to have one compile/load/unload and 64 successful evaluations, no post-layer-32 monotonic RSS growth, final aned growth ≤2 GiB, unload residual ≤25% of peak, RMS <0.10, distinct sampled outputs, and no timeout/crash. Otherwise NO_GO; preserve the harness and logs without modifying serving.

### Task 4: Verify Scope and Record

- [ ] **Step 1: Check generated files and source scope**

```bash
git diff --check
git status --short
```

Expected: only the new harness, script, docs, and intentional artifacts changed. No serving or static ANE source changed.

- [ ] **Step 2: Commit only the harness and script**

```bash
git add tests/test_ane_dynamic_ffn.m scripts/test_ane_dynamic_ffn.sh
git commit --no-verify -m "test(qwen38): probe dynamic ANE FFN weights"
```

Expected: one test-only commit regardless of verdict; raw artifacts remain untracked. Update the spec with measured GO or NO_GO separately.
