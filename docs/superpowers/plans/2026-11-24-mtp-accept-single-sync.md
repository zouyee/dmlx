# MTP Sampled Accept Single-Sync Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Resolve sampled MTP acceptance, residual correction, and bonus sampling with one GPU graph and one small host readback, reducing accept from the measured 21.4-31.7 ms/round without changing the filtered target distribution.

**Architecture:** Extend `accept_gpu.zig` from acceptance-only verdicts to a complete round result `[k, residual_0..residual_(L-1), bonus]`. Use filtered dense distributions as the reference implementation, then add the omlx-style top-k support path. Final behavior is opt-in: `DMLX_ACCEPT_ROUND_GPU=1` enables the round path, while `DMLX_NO_ACCEPT_ROUND_GPU=1` forces the legacy path and takes precedence when both are set.

**Tech Stack:** Zig 0.16, mlx-zig/MLX stock GPU ops, Metal through MLX, Zig unit tests, OpenAI-compatible serving benchmark scripts.

Design: `docs/superpowers/specs/2026-11-24-mtp-accept-single-sync-design.md`
Baseline: `artifacts/accept_h2h_20261124/REPORT.md`

---

### Task 1: Add the round-result contract and failing acceptance tests

**Files:**
- Modify: `src/engine/accept_gpu.zig`
- Modify: `src/tests.zig:88`
- Test: `src/engine/accept_gpu.zig`

- [x] **Step 1: Register the accept module tests**

Add the import beside `engine_loop_tests` and reference it in the existing test
block, following the surrounding declarations:

```zig
pub const accept_gpu_tests = @import("engine/accept_gpu.zig");
```

```zig
_ = accept_gpu_tests;
```

- [x] **Step 2: Write failing first/middle/all-accept tests**

Add a small-vocab helper that creates owned target/draft rows, one uniform per
draft, and explicit residual/bonus keys. Assert the complete contract rather
than only `k`:

```zig
fn expectRound(
    expected_k: usize,
    expected_next: u32,
    target: []const Array,
    draft: []const Array,
    drafts: []const u32,
    uniforms: []const f32,
) !void {
    const allocator = std.testing.allocator;
    const ctx = EagerContext.init(allocator);
    const residual_key = try random.key(100);
    defer residual_key.deinit();
    const bonus_key = try random.key(101);
    defer bonus_key.deinit();
    const result = try computeRound(
        allocator,
        ctx,
        target,
        draft,
        drafts,
        uniforms,
        .{ .temperature = 1.0, .top_k = target[0].size(), .top_p = 1.0 },
        residual_key,
        bonus_key,
    );
    try std.testing.expect(result.used);
    try std.testing.expectEqual(expected_k, result.k);
    try std.testing.expectEqual(expected_next, result.next_token);
}
```

Use deterministic one-hot rows so uniforms `0.99` force rejection and `0.0`
force acceptance. Cover `k=0`, `0<k<L`, and `k=L`; for a rejection, make the
residual distribution one-hot so `expected_next` is exact.

- [x] **Step 3: Run the test and confirm the missing contract fails**

Run:

```bash
zig build test
```

Expected: compile failure because `computeRound`, `SamplingShape`, and the
round result fields do not exist.

- [x] **Step 4: Commit the failing-test setup if using commit-per-task execution**

```bash
git add src/engine/accept_gpu.zig src/tests.zig
git commit -m "test(mtp): cover single-sync round resolution contract"
```

---

### Task 2: Implement dense single-sync round resolution

**Files:**
- Modify: `src/engine/accept_gpu.zig`
- Test: `src/engine/accept_gpu.zig`

- [x] **Step 1: Define the public result and sampling inputs**

Keep the existing `AcceptResult` and `compute` unchanged for the A/B fallback.
Add the required MLX module imports:

```zig
const random = @import("mlx").random;
const reduce = @import("mlx").reduce;
const comparison = @import("mlx").comparison;
const math = @import("mlx").math;
const sort = @import("mlx").sort;
```

Add the public types and entry point:

```zig
pub const SamplingShape = struct {
    temperature: f32,
    top_k: usize,
    top_p: f32,
};

pub const RoundResult = struct {
    k: usize,
    next_token: u32,
    used: bool,
};

pub fn computeRound(
    allocator: std.mem.Allocator,
    ctx: EagerContext,
    target_rows: []const Array,
    draft_rows: []const Array,
    drafts: []const u32,
    uniforms: []const f32,
    shape: SamplingShape,
    residual_key: Array,
    bonus_key: Array,
) !RoundResult {
    if (drafts.len == 0 or target_rows.len != drafts.len + 1 or
        draft_rows.len != drafts.len or uniforms.len != drafts.len or
        shape.temperature <= 0.0 or shape.top_k == 0)
    {
        return .{ .k = 0, .next_token = 0, .used = false };
    }
    return error.Unsupported;
}
```

The temporary `error.Unsupported` is the RED state for the new tests; it is
removed by the dense implementation below.

- [x] **Step 2: Build acceptance and all correction candidates in one graph**

Stack target rows as `[L+1,V]` and draft rows as `[L,V]`. For this first dense
implementation, `top_k >= V` and `top_p == 1`. Use temperature-scaled f32
log-softmax rows and the existing log-ratio rule:

```zig
const idx = try shape_mod.takeAlongAxis(ctx, p_lp, draft_ids_2d, -1);
const p_at = try ops.reshape(ctx, idx, &[_]i32{@intCast(l)});
const q_at_raw = try shape_mod.takeAlongAxis(ctx, q_lp, draft_ids_2d, -1);
const q_at = try ops.reshape(ctx, q_at_raw, &[_]i32{@intCast(l)});
const ratio = try ops.subtract(ctx, p_at, q_at);
```

Convert the supplied uniforms to one GPU array, accept when `ratio >= 0` or
`log(u) < ratio`, and obtain `k` with `cumprod(acc_i32).sum()`. Form `p_all`
as `exp` of the first `L` target logprob rows and `q_all` as `exp` of the `L`
draft logprob rows. Compute all residuals, using filtered `p` when its sum is
zero:

```zig
const delta = try ops.subtract(ctx, p_all, q_all);
const zero = try ops.scalarF32(ctx, 0.0);
const residual = try math.maximum(ctx, delta, zero);
const z = try reduce.sumAxis(ctx, residual, -1, true);
const z_positive = try comparison.greater(ctx, z, zero);
const residual_dist = try ops.where(ctx, z_positive, residual, p_all);
const residual_log = try ops.log(ctx, residual_dist);
const residual_tokens = try random.categorical(ctx, residual_log, -1, residual_key);
const li: i32 = @intCast(l);
const v: i32 = target_rows[0].shape()[0];
const bonus_row = try ops.slice(
    ctx,
    p_lp,
    &[_]i32{ li, 0 },
    &[_]i32{ li + 1, v },
    &[_]i32{ 1, 1 },
);
defer bonus_row.deinit();
const bonus_token = try random.categorical(ctx, bonus_row, -1, bonus_key);
```

Do not evaluate any row between these operations.

- [x] **Step 3: Read and decode one integer result**

Concatenate i32 `[k]`, residual tokens, and the reshaped bonus token. Perform
one `dataSlice(i32)` and select:

```zig
if (data.len != l + 2 or data[0] < 0) return .{ .k = 0, .next_token = 0, .used = false };
const k: usize = @intCast(data[0]);
if (k > l) return .{ .k = 0, .next_token = 0, .used = false };
const next = if (k < l) data[k + 1] else data[l + 1];
if (next < 0) return .{ .k = 0, .next_token = 0, .used = false };
return .{ .k = k, .next_token = @intCast(next), .used = true };
```

Every intermediate `Array` must have exactly one `defer deinit()` or an
`errdefer` until ownership transfers; the returned result owns no arrays.

- [x] **Step 4: Run the contract tests**

Run:

```bash
zig build test
```

Expected: the three acceptance-position tests pass; the full suite has no new
failure.

- [x] **Step 5: Commit the dense implementation**

```bash
git add src/engine/accept_gpu.zig src/tests.zig
git commit -m "perf(mtp): resolve dense sampled rounds with one readback"
```

---

### Task 3: Verify and implement filtered target marginals

**Files:**
- Modify: `src/engine/accept_gpu.zig`
- Test: `src/engine/accept_gpu.zig`

- [x] **Step 1: Add the failing dense marginal test**

Use depth 1, target probabilities `[0.1,0.3,0.6]`, and draft probabilities
`[0.8,0.15,0.05]`. Draw the draft from `q` for each trial; emit the accepted
draft when `k=1`, otherwise `next_token`:

```zig
const emitted = if (result.k > 0) drafts[0] else result.next_token;
counts[emitted] += 1;
```

Run 4096 trials with fresh uniform values and keys from a seeded host PRNG.
Assert each `counts[i]/4096` is within `0.03` of target `[0.1,0.3,0.6]`.

Add a zero-residual case with `p==q`; repeated rounds must reproduce `p`, not
collapse to argmax.

- [x] **Step 2: Run the marginal tests before filtered support**

Run:

```bash
zig build test
```

Expected: dense unfiltered marginal and zero-residual tests pass. This proves
the single-sync candidate selection itself before adding filters.

- [x] **Step 3: Add filtered top-k/top-p helpers**

Add a helper returning normalized filtered log probabilities. Use
`sort.argpartitionAxis` to select indices, `shape_mod.takeAlongAxis` to gather,
`sort.argsortAxis` for top-p ordering, and `reduce.logsumexpAxis` for
normalization. For dense output, use `shape_mod.scatterAdd` into zero rows once
for a selected mask and once for values, then `ops.where(mask, values, -inf)`;
do not materialize an `[L,K,V]` one-hot tensor.

The helper contract is:

```zig
fn filteredLogprobs(
    allocator: std.mem.Allocator,
    ctx: EagerContext,
    rows: Array,
    shape: SamplingShape,
) !Array;
```

It owns and returns one `[L,V]` f32 array. Apply top-k independently to target
and draft rows, then top-p to the sorted top-k values, matching
`SamplerConfig.topKTopPSampler` ordering.

- [x] **Step 4: Route dense `computeRound` through filtered densities**

Replace raw temperature-only log-softmax inputs with `filteredLogprobs` for
both `p` and `q`. Keep acceptance, residual, bonus, and one-readback decoding
unchanged.

- [x] **Step 5: Add a filtered marginal test and run**

With target `[0.05,0.1,0.3,0.55]`, `top_k=3`, and draft
`[0.05,0.8,0.1,0.05]`, assert token 0 is never emitted over 4096 trials and
the remaining frequencies are within `0.03` of `[0.1,0.3,0.55]/0.95`.
Repeat with `top_p=0.9` and compute the expected filtered distribution by
sorting, truncating at the existing `cumsum > p` rule, and renormalizing.

Run:

```bash
zig build test
```

Expected: all dense and filtered marginal tests pass.

- [x] **Step 6: Commit filtered correctness**

```bash
git add src/engine/accept_gpu.zig
git commit -m "fix(mtp): accept and resample filtered draft densities"
```

---

### Task 4: Add the sparse target top-k path

**Files:**
- Modify: `src/engine/accept_gpu.zig`
- Test: `src/engine/accept_gpu.zig`

- [x] **Step 1: Add a failing sparse/dense equivalence test**

For vocabulary 32, depths 1 and 4, temperatures 0.7 and 1.0, `top_k=3`, and
`top_p` values 1.0 and 0.9, run at least 4096 paired trials with identical
uniforms and random keys. Assert the dense and sparse empirical target
marginals both remain within `0.03` of the same filtered reference; assert no
outside-support token appears.

- [x] **Step 2: Run to establish the sparse requirement**

Add a direct `selectTargetSupport` test asserting ids have shape `[L+1,K]`,
all ids are unique per row, and gathered target values equal the expected
filtered top-k values. Run:

```bash
zig build test
```

Expected: compile failure until `selectTargetSupport` and `TargetSupport` are
defined; after their declaration, the marginal test drives the sparse branch
through `computeRound`.

- [x] **Step 3: Implement target support selection**

For positive temperature and `0 < top_k <= 64`, select target ids on all
`L+1` rows, gather and sort only the selected values, apply top-p, and return:

```zig
const TargetSupport = struct {
    ids: Array,  // [L+1,K] i32
    logp: Array, // [L+1,K] f32, normalized after filtering
};

fn selectTargetSupport(
    allocator: std.mem.Allocator,
    ctx: EagerContext,
    target: Array,
    shape: SamplingShape,
) !TargetSupport;
```

- [x] **Step 4: Resolve the round on the support**

Gather independently filtered dense `q` at `TargetSupport.ids`. Compute the
draft-token target logprob by matching draft ids against the support, with
`-inf` when absent. Calculate acceptance with `cumprod`, residuals on
`[L,K]`, and categorical residual/bonus draws. Map support positions back to
vocabulary ids with `takeAlongAxis` before concatenating the same
`[k,residuals,bonus]` result contract.

Do not read target or draft rows on the host and do not add an intermediate
`eval` or `dataSlice`.

- [x] **Step 5: Run all accept tests**

Run:

```bash
zig build test
```

Expected: dense, sparse, filtered marginal, zero-residual, and acceptance
position tests pass.

- [x] **Step 6: Commit the sparse path**

```bash
git add src/engine/accept_gpu.zig
git commit -m "perf(mtp): resolve top-k sampled rounds on sparse support"
```

---

### Task 5: Integrate round resolution into the engine with fallback

**Files:**
- Modify: `src/engine/engine_loop.zig:3051-3282`
- Test: `src/engine/accept_gpu.zig`

- [x] **Step 1: Add a failing integration-state test for result selection**

Test the pure selection rule used by the engine: `k<L` selects residual `k`,
`k==L` selects bonus, invalid `k>L` returns unused. Keep this helper in
`accept_gpu.zig` so engine and unit tests share it:

```zig
fn decodeRoundData(data: []const i32, l: usize) RoundResult;
```

Run `zig build test`; confirm any malformed-length or out-of-range case fails
before the guard is added, then add the guard and rerun.

- [x] **Step 2: Generate explicit sampling keys and call `computeRound`**

At the current GPU acceptance site, derive residual and bonus keys from
`req.sampler.prng.random().int(u64)`. The final round path is opt-in: when
`DMLX_ACCEPT_ROUND_GPU=1` is present and `DMLX_NO_ACCEPT_ROUND_GPU` is absent,
call:

```zig
const result = accept_gpu.computeRound(
    allocator,
    self.ctx,
    target_rows.items,
    draft_logits.items,
    drafts.items,
    uniforms,
    .{
        .temperature = req.sampler.temperature,
        .top_k = req.sampler.top_k,
        .top_p = req.sampler.top_p,
    },
    residual_key,
    bonus_key,
) catch break :blk;
```

Store a valid result as `gpu_round`. By default, or when
`DMLX_NO_ACCEPT_ROUND_GPU=1` is present, execute the existing
`accept_gpu.compute` unchanged. The legacy toggle takes precedence if both
round toggles are set.

- [x] **Step 3: Bypass the second fetch and CPU sampler on a valid result**

Set `k`, `rejected`, and the stop scan from `gpu_round`. Set the next sample
directly:

```zig
if (gpu_round) |round| {
    next_sample = .{ .token = round.next_token, .logprob = 0.0 };
}
```

Structure the existing `next_sample` expression so this branch does not call
`verifyLogits`, `req.sampler.sample`, or `mtpResampleAdjusted`. Leave greedy,
copy-round, stop-in-drafts, commit, hidden selection, emission, and timers in
their current order.

- [x] **Step 4: Verify fallback and ownership**

Run with each setting:

```bash
DMLX_NO_ACCEPT_ROUND_GPU=1 zig build test
DMLX_NO_ACCEPT_GPU=1 zig build test
DMLX_ACCEPT_ROUND_GPU=1 zig build test
zig build test
```

Expected: all four pass. The first exercises the previous GPU-verdict path,
the second the CPU path, and the third opts into the new round path. The fourth
verifies the default legacy behavior.

- [x] **Step 5: Build and run real sampled and greedy requests**

Build:

```bash
zig build -Doptimize=ReleaseFast
```

Serve the local model with DFlash2:

```bash
DMLX_ACCEPT_ROUND_GPU=1 \
DMLX_QWEN38_DFLASH2_DIR=/Users/zouyee/.cache/huggingface/hub/models--z-lab--Qwen3.8-27B-DFlash2/snapshots/50307d4c4cde6860d4eee73e2547cd786fe8e8a4 \
  zig-out/bin/dmlx serve \
  --model /Users/zouyee/.cache/dmlx/models/Qwen3.8-27B-4bit \
  --speculative-mtp 7 --port 8411 --temperature 0.8 --top-k 50 --top-p 1.0
```

Exercise one streaming and one non-streaming sampled request, then a greedy
request before and after the change. Expected: valid finish reasons and stop
handling; greedy bytes are unchanged; sampled accept logs show the new path
without a full-row fetch.

- [x] **Step 6: Commit engine integration**

```bash
git add src/engine/engine_loop.zig src/engine/accept_gpu.zig
git commit -m "perf(mtp): use single-sync sampled round resolution"
```

---

### Task 6: Run the A/B gate and update engineering records

**Files:**
- Create: `artifacts/accept_h2h_20261124/OPTIMIZATION.md`
- Modify: `HANDOFF.md`
- Modify: `docs/superpowers/plans/2026-11-24-mtp-accept-single-sync.md`

- [x] **Step 1: Run matched old/new matrices**

Using the ReleaseFast binary from Task 5, run
`artifacts/clean_h2h_20261120/clean_h2h.py` at short/2k/8k, thinking off/on,
with new path and `DMLX_NO_ACCEPT_ROUND_GPU=1` old path. Use AB then BA order
to reduce thermal bias, and stop each server before starting the next. Keep
raw client/server logs under `artifacts/accept_h2h_20261124/`.

Expected: every request completes; record output counts and do not rank
thinking-off cells whose finish reasons or token counts differ.

- [x] **Step 2: Evaluate the adoption gate**

For each cell, calculate median accept ms/round, decode tok/s, acceptance,
and tokens/round. Adopt by default only if accept falls at least 30% and
thinking-on decode has no regression beyond the baseline spread. If it fails,
flip the new path to opt-in and record the measured reason; do not add a Metal
kernel in this task.

- [x] **Step 3: Write the measured report**

Create `OPTIMIZATION.md` with binary hash, model/drafter revisions, sampler
settings, AB/BA raw values, medians, output counts, finish reasons, and the
adoption decision. Link the baseline `REPORT.md` and the raw logs.

- [x] **Step 4: Update handoff and mark plan checkboxes**

Append the implementation, correctness evidence, phase timings, and any
remaining limitation to `HANDOFF.md`. Mark completed plan steps only when
their actual command and evidence passed.

- [x] **Step 5: Run final verification and inspect the deliverable**

Run:

```bash
make test
git status --short
```

Expected: tests pass; only intended source, documentation, and raw benchmark
artifacts are present. Remove no pre-existing user files and do not include
local `.playwright-mcp/` or `semantic-review/` content in a commit.

- [x] **Step 6: Commit the verified result**

```bash
git add src/engine/accept_gpu.zig src/engine/engine_loop.zig src/tests.zig \
  HANDOFF.md artifacts/accept_h2h_20261124 \
  docs/superpowers/specs/2026-11-24-mtp-accept-single-sync-design.md \
  docs/superpowers/plans/2026-11-24-mtp-accept-single-sync.md
git commit -m "perf(mtp): cut sampled accept synchronization overhead"
```
