# MTP Sparse Selected-Row Accept Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reduce sampled MTP accept time by at least 30% in every thinking/context cell by removing dense draft filtering, duplicate support pipelines, and unused residual candidates while preserving filtered target marginals.

**Architecture:** Keep the legacy path as default during development. Add a fixed-shape benchmark, then change the opt-in round path to one joint sparse support pass and a device-k selected-row residual; return only `[k,next_token]`. Use measured bottlenecks to guide further iterations and enable the new path by default only after the full AB/BA gate passes.

**Tech Stack:** Zig 0.16, mlx-zig/MLX stock GPU ops, Metal through MLX, Zig unit tests, standalone ReleaseFast microbenchmarks, OpenAI-compatible serving AB/BA scripts.

---

### Task 1: Fixed-shape accept microbenchmark

**Files:**
- Modify: `src/engine/accept_gpu.zig`
- Create: `src/bench_accept_round.zig`
- Modify: `build.zig` near the other MTP benchmarks
- Create: `artifacts/accept_selected_row_20261124/microbenchmark_before.log`

- [ ] **Step 1: Add a benchmark entry point that evaluates real outputs**

Add a public `runBenchmark` wrapper in `accept_gpu.zig` so the benchmark can
exercise private graph stages without moving production code. Use this timing
shape; every closure must return an Array that is evaluated before the timer
stops:

```zig
fn monotonicNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(i128, ts.sec) * std.time.ns_per_s + ts.nsec;
}

fn timeArrayStage(ctx: EagerContext, samples: []f64, call: anytype) !void {
    var warmup = try call(ctx);
    try warmup.eval();
    warmup.deinit();
    for (samples) |*sample| {
        const start = monotonicNs();
        var value = try call(ctx);
        try value.eval();
        sample.* = @as(f64, @floatFromInt(monotonicNs() - start)) / 1e6;
        value.deinit();
    }
}
```

Use a separate complete-round helper for `compute`/`computeRound`; those return
`AcceptResult`/`RoundResult` after internal readback, so it checks `result.used`
and records one latency sample per call. Sort a copy of each sample set and print
median/min/max plus every raw sample. Measure the complete legacy round as verdict
plus its subsequent selected-row sampling, not legacy `compute` alone.

Generate deterministic synthetic `L=7`, `V=248320`, `K=50` float32 logits once.
Benchmark legacy `compute`, independent target support, draft `filteredLogprobs`,
all-candidate `computeRound`, and the component graph stages. Use at least 20
timed repetitions after warmup; print raw samples and medians rather than only a
single average.

- [ ] **Step 2: Add the standalone build target**

Use the existing `bench_verify_sg8` target pattern:

```zig
const bench_accept_round = b.addExecutable(.{
    .name = "bench-accept-round",
    .root_module = b.createModule(.{
        .root_source_file = b.path("src/bench_accept_round.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    }),
});
bench_accept_round.root_module.addImport("mlx", mlx_z_module);
const run_bench_accept_round = b.addRunArtifact(bench_accept_round);
if (b.args) |args| run_bench_accept_round.addArgs(args);
const run_bench_accept_round_step = b.step(
    "run-bench-accept-round",
    "Sampled MTP accept graph stage timings",
);
run_bench_accept_round_step.dependOn(&run_bench_accept_round.step);
```

The thin `src/bench_accept_round.zig` main initializes the MLX error handler and
default GPU stream, creates `EagerContext`, and calls `accept_gpu.runBenchmark`.

- [ ] **Step 3: Run and save the baseline**

```bash
MLX_C_PREFIX=/opt/homebrew zig build run-bench-accept-round -Doptimize=ReleaseFast \
  | tee artifacts/accept_selected_row_20261124/microbenchmark_before.log
```

Expected: all rows contain evaluated ms/call values; the log identifies legacy,
support, draft filtering, all-candidate residual, and complete round timings.

- [ ] **Step 4: Commit the benchmark**

```bash
git add src/engine/accept_gpu.zig src/bench_accept_round.zig build.zig \
  artifacts/accept_selected_row_20261124/microbenchmark_before.log
git commit -m "bench(mtp): measure sampled accept graph stages"
```

### Task 2: Joint sparse target/draft support

**Files:**
- Modify: `src/engine/accept_gpu.zig`
- Modify: `artifacts/accept_selected_row_20261124/microbenchmark_after_joint.log`

- [ ] **Step 1: Write failing joint-support equivalence tests**

In `accept_gpu.zig`, construct rows with distinct values, exact ties, top-p masks,
and drafted tokens inside/outside support. The test must compare joint output to
two independent `selectTargetSupport` calls row by row:

```zig
test "joint sparse support matches independent target and draft support" {
    var joint = try selectJointSupport(allocator, ctx, target, draft, shape);
    defer joint.deinit();
    const p = try selectTargetSupport(allocator, ctx, target, shape);
    defer p.ids.deinit();
    defer p.logp.deinit();
    const q = try selectTargetSupport(allocator, ctx, draft, shape);
    defer q.ids.deinit();
    defer q.logp.deinit();
    try std.testing.expectEqualSlices(i32, try p.ids.dataSlice(i32), try joint.target_ids.dataSlice(i32));
    try std.testing.expectEqualSlices(f32, try p.logp.dataSlice(f32), try joint.target_logp.dataSlice(f32));
    try std.testing.expectEqualSlices(i32, try q.ids.dataSlice(i32), try joint.draft_ids.dataSlice(i32));
    try std.testing.expectEqualSlices(f32, try q.logp.dataSlice(f32), try joint.draft_logp.dataSlice(f32));
}
```

Also extend round tests so absence from p, absence from q, and absence from both
are explicit. Both absent must reject rather than form `(-inf)-(-inf)` acceptance.

- [ ] **Step 2: Run the focused test and confirm it fails**

```bash
env -u MLX_METAL_FAST_SYNCH MLX_C_PREFIX=/opt/homebrew zig build test
```

Expected: compilation fails because `selectJointSupport` and its result type do
not yet exist; no production behavior has changed.

- [ ] **Step 3: Implement one combined support pass**

Add this owned result and use one `[2L+1,V]` call to the existing deterministic
support algorithm:

```zig
const JointSupport = struct {
    target_ids: Array,
    target_logp: Array,
    draft_ids: Array,
    draft_logp: Array,

    fn deinit(self: *JointSupport) void {
        self.target_ids.deinit();
        self.target_logp.deinit();
        self.draft_ids.deinit();
        self.draft_logp.deinit();
    }
};
```

`selectJointSupport` concatenates `target` and `draft` on axis 0, calls the common
support selector once, then slices rows `0..L+1` and `L+1..2L+1`. Add `errdefer`
for each successfully created slice so a later failure cannot leak earlier arrays.
Replace the sparse path's dense `filteredLogprobs(q_flat)` with this sparse q support.

Implement sparse matching with id equality and masked logp sums. For p/q at the
drafted token, return `-inf` when there is no id hit. For q on target support,
compare `[L,K,1]` target ids with `[L,1,K]` draft ids and reduce over the final
axis. Preserve the existing p-support-only residual rule.

- [ ] **Step 4: Run equivalence and full tests**

```bash
env -u MLX_METAL_FAST_SYNCH MLX_C_PREFIX=/opt/homebrew zig build test
zig fmt src/engine/accept_gpu.zig
git diff --check
```

Expected: joint/independent support and all existing dense/sparse marginals pass.

- [ ] **Step 5: Measure and commit the single-variable change**

```bash
MLX_C_PREFIX=/opt/homebrew zig build run-bench-accept-round -Doptimize=ReleaseFast \
  | tee artifacts/accept_selected_row_20261124/microbenchmark_after_joint.log
git add src/engine/accept_gpu.zig artifacts/accept_selected_row_20261124/microbenchmark_after_joint.log
git commit -m "perf(mtp): batch sparse accept support selection"
```

### Task 3: Sparse device-k selected-row residual

**Files:**
- Modify: `src/engine/accept_gpu.zig`
- Modify: `src/engine/engine_loop.zig`
- Modify: `artifacts/accept_selected_row_20261124/microbenchmark_after_selected.log`

- [ ] **Step 1: Change tests to require a two-int result and every k**

Replace the old `[k,residual_0..,bonus]` fixtures with `[k,next_token]` fixtures.
Add a table test over `k=0`, an interior rejection, and `k=L`; each must verify
both k and the selected next token. Keep the malformed-result tests and add a
wrong-length three-int rejection.

```zig
test "decodeRoundData reads only k and selected next token" {
    const rejected = decodeRoundData(&[_]i32{ 1, 12 }, 3);
    try std.testing.expect(rejected.used);
    try std.testing.expectEqual(@as(usize, 1), rejected.k);
    try std.testing.expectEqual(@as(u32, 12), rejected.next_token);
    const bonus = decodeRoundData(&[_]i32{ 3, 14 }, 3);
    try std.testing.expectEqual(@as(u32, 14), bonus.next_token);
    try std.testing.expect(!decodeRoundData(&[_]i32{ 1, 12, 13 }, 3).used);
}
```

- [ ] **Step 2: Confirm the result-contract test fails**

```bash
env -u MLX_METAL_FAST_SYNCH MLX_C_PREFIX=/opt/homebrew zig build test
```

Expected: the new two-int contract test fails against the old all-candidate
result decoder.

- [ ] **Step 3: Add dynamic row gather and select one residual**

Add a helper that keeps k on GPU and gathers axis 0:

```zig
fn gatherSupportRow(ctx: EagerContext, rows: Array, k: Array, width: i32) !Array {
    const k_2d = try ops.reshape(ctx, k, &[_]i32{ 1, 1 });
    defer k_2d.deinit();
    const indices = try ops.broadcastTo(ctx, k_2d, &[_]i32{ 1, width });
    defer indices.deinit();
    return shape_mod.takeAlongAxis(ctx, rows, indices, 0);
}
```

Compute `residual_k=min(k,L-1)` with `math.minimum` and use it to gather
target/draft ids and logprobs; the returned k remains unchanged, and this clamp
prevents draft-row overflow when k=L. Match only the selected q row to the
selected p ids and compute one residual distribution. Select residual versus
bonus logprobs and ids with the original `k < L` predicate before sampling, then
execute one categorical and one id mapping. Change `computeRound` to take one
request-derived `next_key` instead of separate residual/bonus keys and update
`engine_loop.zig` accordingly. Concatenate `[k,next_token]`. `decodeRoundData`
must require `data.len == 2`, `0 <= k <= L`, and a nonnegative next token. The
all-accepted test must execute the real graph, not only the decoder.

- [ ] **Step 4: Run correctness tests and benchmark**

```bash
env -u MLX_METAL_FAST_SYNCH MLX_C_PREFIX=/opt/homebrew zig build test
MLX_C_PREFIX=/opt/homebrew zig build run-bench-accept-round -Doptimize=ReleaseFast \
  | tee artifacts/accept_selected_row_20261124/microbenchmark_after_selected.log
```

Expected: every-k, tie, top-p, zero-residual, and 4096-trial marginal tests pass;
the selected-row stage no longer computes L residual categorical samples.

- [ ] **Step 5: Commit selected-row resolution**

```bash
git add src/engine/accept_gpu.zig src/engine/engine_loop.zig \
  artifacts/accept_selected_row_20261124/microbenchmark_after_selected.log
git commit -m "perf(mtp): resolve only selected sparse residual row"
```

### Task 4: Dense selected-row fallback and real request correctness

**Files:**
- Modify: `src/engine/accept_gpu.zig`
- Modify: `src/engine/engine_loop.zig` only if the result contract requires integration changes

- [ ] **Step 1: Add dense selected-row equivalence coverage**

Extend the existing paired dense/sparse test to run every rejection position and
all-accepted bonus against the two-int contract. Verify that dense and sparse
produce valid tokens and matching filtered marginals; do not require identical
random streams.

- [ ] **Step 2: Implement selected-row dense resolution**

Keep dense filtered p/q and acceptance unchanged. Gather p/q with
`residual_k=min(k,L-1)` using a dynamic axis-0 index broadcast over V, and compute
one dense residual. Select residual versus bonus logprobs with the original
`k < L` predicate before one categorical using `next_key`, then return
`[k,next_token]`. The all-accepted graph test must cover the clamped dense q gather.

- [ ] **Step 3: Run clean verification**

```bash
zig fmt src/engine/accept_gpu.zig src/engine/engine_loop.zig
git diff --check
env -u MLX_METAL_FAST_SYNCH MLX_C_PREFIX=/opt/homebrew zig build test
MLX_C_PREFIX=/opt/homebrew zig build -Doptimize=ReleaseFast
```

Expected: all tests and build exit 0. Do not fix unrelated fast-synch GDN/RMSNorm
failures from the Makefile environment.

- [ ] **Step 4: Exercise real sampled and greedy requests**

Serve Qwen3.8-27B-4bit with DFlash2 and `--speculative-mtp 7 --temperature 0.8
--top-k 50 --top-p 1.0`. Run sampled streaming and non-streaming requests with
`DMLX_ACCEPT_ROUND_GPU=1`, default legacy, `DMLX_NO_ACCEPT_ROUND_GPU=1`, and
`DMLX_NO_ACCEPT_GPU=1`. Exercise natural stop and verify greedy output bytes are
unchanged. Expected: valid finish reasons, no cache/termination regression, and
`DMLX_ACCEPT_DEBUG=1` identifies the intended path.

- [ ] **Step 5: Commit correctness verification**

```bash
git add src/engine/accept_gpu.zig src/engine/engine_loop.zig
git commit -m "perf(mtp): select dense residual row on device"
```

### Task 5: Profile-guided iteration until the accept gate is achievable

**Files:**
- Modify: `src/engine/accept_gpu.zig`
- Modify: `src/engine/engine_loop.zig`
- Modify: `src/models/qwen38_dflash2.zig` only for draft-sampler support reuse
- Create: `artifacts/accept_selected_row_20261124/ITERATIONS.md`

- [ ] **Step 1: Compare stage timings and record one selected hypothesis**

Write the before/joint/selected medians and deltas into `ITERATIONS.md`. Select
exactly one remaining dominant component. If joint sparse selected-row already
makes a full-round AB/BA gate plausible, proceed directly to Task 6.

- [ ] **Step 2: Apply one measured follow-up at a time**

If draft support selection dominates, implement the design's option B: retain
the exact filtered draft ids/logprobs produced by draft sampling and pass their
owned arrays to accept, falling back to joint selection when no compatible
support was recorded. Add equivalence and ownership tests before changing the
engine.

If launch overhead dominates after sparse support reuse, prepare a separate
custom Metal selected-row design with numerical and sampling oracles before
editing kernels. Do not combine this with predraft overlap or unrelated changes.

- [ ] **Step 3: Verify each follow-up independently**

For each follow-up run the clean test/build commands, append its microbenchmark
raw log and median delta to `ITERATIONS.md`, and commit it separately. Revert or
disable an experiment that regresses correctness; retain a performance-regressing
experiment only behind the existing opt-in and record why it was not adopted.

### Task 6: Full AB/BA adoption gate and records

**Files:**
- Create: `artifacts/accept_selected_row_20261124/OPTIMIZATION.md`
- Create: `artifacts/accept_selected_row_20261124/analyze_accept_h2h.py`
- Create: `artifacts/accept_selected_row_20261124/optimization_metrics.json`
- Modify: `HANDOFF.md`
- Modify: `docs/superpowers/specs/2026-11-24-mtp-accept-sparse-selected-row-design.md`
- Modify: `docs/superpowers/plans/2026-11-24-mtp-accept-sparse-selected-row.md`

- [ ] **Step 1: Run sequential matched AB/BA**

Use one ReleaseFast binary, one server at a time, AB then BA. Compare default
legacy against `DMLX_ACCEPT_ROUND_GPU=1`, with thinking off/on × short/2k/8k ×
two repetitions, streaming, 256 tokens, temp 0.8, top-k 50, top-p 1.0. Reuse
`artifacts/accept_h2h_20261124/accept_h2h.py`. Copy its analyzer into this round's
artifact directory and adapt the ROOT/run paths, or parameterize root and output;
do not run the old hardcoded analyzer against stale data. Preserve all raw
client/server logs and binary/model provenance. The adapted analyzer must assert
48 measured requests, 256 client/server tokens per request, finish `length`, no
request errors, and write metrics only in `artifacts/accept_selected_row_20261124`.

- [ ] **Step 2: Evaluate every cell**

For each cell calculate median accept reduction, decode change, acceptance, and
tokens/round. Every request must have comparable output count and finish reason.
The new path passes only when every accept median falls at least 30% and decode
has no regression beyond established run spread. If any cell fails, return to
Task 5 with the new evidence instead of enabling it.

- [ ] **Step 3: Enable a passing path by default**

Only after the complete gate passes, change `roundPathSelected` so the optimized
round path is the sampled default, while `DMLX_NO_ACCEPT_ROUND_GPU=1` still
forces legacy and `DMLX_NO_ACCEPT_GPU=1` still forces CPU. Update toggle tests,
comments, spec, and smoke logs in the same change. If the gate has not passed,
leave default legacy unchanged.

- [ ] **Step 4: Final verification and engineering records**

```bash
zig fmt src/engine/accept_gpu.zig src/engine/engine_loop.zig
git diff --check
env -u MLX_METAL_FAST_SYNCH MLX_C_PREFIX=/opt/homebrew zig build test
MLX_C_PREFIX=/opt/homebrew zig build -Doptimize=ReleaseFast
git status --short
```

Write `OPTIMIZATION.md` with all raw values, medians, output/finish counts, the
adoption decision, and links to microbenchmarks. Append verified results and any
remaining limitations to `HANDOFF.md`; mark only actually completed plan steps.

- [ ] **Step 5: Commit the verified result**

```bash
git add src/engine/accept_gpu.zig src/engine/engine_loop.zig HANDOFF.md \
  artifacts/accept_selected_row_20261124 \
  docs/superpowers/specs/2026-11-24-mtp-accept-sparse-selected-row-design.md \
  docs/superpowers/plans/2026-11-24-mtp-accept-sparse-selected-row.md
git commit -m "perf(mtp): reduce sampled accept graph work"
```

---

## Execution status

Tasks 1–5 have been executed with the required reviews and committed. The
current implementation adds raw bf16 target support selection, temperature-
invariant sparse top-k in the opt-in round path, and reused draft sampler
support with ownership and failure-path coverage. The profiling iterations and
rejected directions are recorded in
`artifacts/accept_selected_row_20261124/ITERATIONS.md`.

Task 6 has now been executed for the current stack and failed the complete
six-cell gate. All 48 formal requests were valid, but accept reductions were
only 12.79–22.22%, every accept gate failed, and `think-off/mid-2k` also
failed the decode gate. Independent review accepted the evidence while
confirming overall failure. No default-path switch was made; the optimized
round remains opt-in and the control remains legacy. See
`artifacts/accept_selected_row_20261124/abba3/`.

