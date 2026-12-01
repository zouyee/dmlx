# Metal Tree Top-k Sampling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make target-sample tree verification viable by replacing full-vocab argsort and per-row host sampling with a specialized Metal top-k sampler.

**Architecture:** Add a focused MLX custom Metal kernel in `src/models/tree_sample_metal.zig`. One 256-thread threadgroup handles one logits row, maintains the top K in descending order using thresholded reduction passes, samples with the supplied uniform, and returns only [L] token IDs. The existing host code performs the inexpensive parent/path walk; unsupported settings fall back before tree mode.

**Tech Stack:** Zig 0.16, MLX fast custom Metal kernels, Metal threadgroup memory, existing Zig tests and fixed-length benchmark client.

---

### Task 1: Kernel and numerical tests

**Files:**
- Create: `src/models/tree_sample_metal.zig`
- Test: `src/models/tree_sample_metal.zig` Zig test block

- [x] Implement `sample(ctx, logits, temperature, top_k, uniforms) !Array` for bf16 [L,V] logits and f32 [L] uniforms. Reject non-2D input, K=0, temperature<=0, and mismatched uniforms. Compile one custom kernel named `dmlx_tree_topk_sample`; each threadgroup owns one row.

- [x] For each of K reduction passes, each lane scans `v=tid; v<V; v+=256` and selects the next (logit, token) pair strictly below the previous pair. Use shared lane maxima, barriers, and thread 0 to publish each selected pair. Thread 0 then computes temperature-scaled softmax normalization and cumulative sampling over the descending top-k list. Return one i32 token per row.

- [x] Add a test with two [4] rows, K=2 and uniforms 0/0.999. Assert the selected IDs against the known descending probabilities. Add a tie test proving the lowest token ID wins each equal-logit selection. Run `zig build -Doptimize=ReleaseFast && zig build test`; expected new tests and existing suite pass.

### Task 2: Tree integration

**Files:**
- Modify: `src/generation.zig` MtpOps
- Modify: `src/model_registry.zig` tree-sample hook
- Modify: `src/engine/engine_loop.zig` tree accept path

- [x] Add `verifyTreeSample(ctx, handle, temperature, top_k, uniforms) !Array`. The registry hook flattens the tree handle's bf16 logits and calls `tree_sample_metal.sample`.

- [x] Enable sampled tree only for `DMLX_DF2_TREE_SAMPLE=1`, temperature>0, top_p>=1, repetition_penalty=1, and a non-null Metal hook. Generate one uniform per tree row from the request PRNG. Evaluate once and read [L] IDs once; use the existing parent walk and commit logic unchanged.

- [x] Run the standard build/tests. Expected: existing greedy tree behavior unchanged, sampled path produces complete requests without Metal errors.

### Task 3: Performance gate and delivery

**Files:**
- Create: `artifacts/metal_tree_sample_20261120/` raw logs and report

- [x] Run fixed 256-token sampled thinking-off short/2K/8K with copies OFF. Compare against existing chain means and inspect accept ms/round. Require short >= 41 tok/s and mid >=37 tok/s with no long regression before running external H2H. Result: FAILED (best short/mid 25.1/20.1 tok/s at seven nodes; default 15 nodes 9.4/9.0 tok/s).

- [x] If the gate fails, record accept/draft/verify costs and remove the experimental integration. Recorded in `artifacts/metal_tree_sample_20261120/REPORT.md`; sampled integration and prototype were removed after verification. External H2H intentionally not run.
