# Tree Verify M-row Cost Reduction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Reduce DFlash2 tree verify cost at M=9..16 and add an M-aware node cap so tree mode is re-evaluated against the existing chain path.

**Architecture:** First extend the existing verify-qmm microbenchmark to M=16 and prove whether the existing sg8 morphology wins there. Promote M=9..16 sg8 routing behind an env gate only after numerical parity. Then replace the fixed 15-node tree budget with a tiny online cap selector that minimizes measured ms/token across 7/11/15-node sub-trees.

**Tech Stack:** Zig 0.16, MLX Metal fast custom kernels, existing qwen38/qwen38_gdn/qwen38_attn verify paths, existing fixed-length SSE client.

---

### Task 1: Extend the verify-qmm M sweep to tree row counts

**Files:**
- Modify: `src/bench_verify_kernel.zig`
- Create: `artifacts/tree_verify_m_cost_20261121/bench_m16.log`

- [x] **Step 1: Extend the benchmark matrix**

In `src/bench_verify_kernel.zig`, change `sg8Eligible` so the existing sg8 kernel is evaluated for all row counts it structurally supports:

```zig
fn sg8Eligible(m: i32, k: i32, n: i32, gs: i32) bool {
    const g = sg8Geometry(k, n);
    return m >= 4 and m <= 64 and
        @mod(k, gs * g.nsg) == 0 and
        @mod(n, 8 * g.ct) == 0 and
        n >= 1024;
}
```

Add the two tiny GDN gate projections to `shapes` immediately after `gdn_qkv`:

```zig
    .{ .name = "gdn_a    [48,5120]",    .out = 48,    .in = 5120, .per_token = 48 },
    .{ .name = "gdn_b    [48,5120]",    .out = 48,    .in = 5120, .per_token = 48 },
```

Extend the row sweep:

```zig
    const ms_list = [_]i32{ 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
```

- [x] **Step 2: Run the sweep and save raw output**

Run:

```bash
mkdir -p artifacts/tree_verify_m_cost_20261121
zig build run-bench-verify-kernel -Doptimize=ReleaseFast 2>&1 | tee artifacts/tree_verify_m_cost_20261121/bench_m16.log
```

Expected: the command exits 0. The log contains rows for M=9..16, `sg8` timings, and `sg8_diff` values. Record whether sg8 beats stock at the real `gdn_qkv`, `gdn_z`, `gdn_out`, MLP, and lm_head shapes.

- [x] **Step 3: Record the promotion decision**

Append a short `Decision` section to `artifacts/tree_verify_m_cost_20261121/bench_m16.log`:

- `PROMOTE_SG8_M16=1` if sg8 is numerically sane (`sg8_diff` around bf16 tolerance) and at least 20% faster summed over the real forward at M=15 or M=16.
- `PROMOTE_SG8_M16=0` otherwise.

Do not modify production routing in this task.

---

### Task 2: Add env-gated, row-chunked sg8 routing for M=9..16

**Files:**
- Modify: `src/models/verify_qmm.zig` (`maybeQmm`, group/swiglu gates, tests)
- Test: `zig build test`

**Why chunked:** Task 1 proved the existing sg8 kernel writes only rows 0..7. The safe first route is two existing 8-row sg8 launches over row chunks, with the second chunk padded to eight rows and sliced back. This reads weights twice but is numerically valid and still much cheaper than the M>=14 stock path.

- [x] **Step 1: Write the failing GPU parity test**

Add this test near the existing verify_qmm tests:

```zig
test "verify_qmm: chunked sg8 M16 matches stock" {
    const allocator = std.testing.allocator;
    c.initErrorHandler();
    const stream = c.c.mlx_default_gpu_stream_new();
    defer _ = c.c.mlx_stream_free(stream);
    const ctx = ops.EagerContext.initWithStream(allocator, .{ .inner = stream });

    const w = try random.normal(ctx, &[_]i32{ 1024, 5120 }, .bfloat16, 0.0, 0.02, null);
    defer w.deinit();
    const qw = try quantize_mod.quantize(ctx, w, .{ .bits = 4, .group_size = 64, .mode = .affine });
    defer qw.data.deinit();
    defer qw.scales.deinit();
    defer qw.biases.deinit();

    const x = try random.normal(ctx, &[_]i32{ 16, 5120 }, .bfloat16, 0.0, 0.02, null);
    defer x.deinit();
    try x.eval();

    sg8_m16_enabled = true;
    arm();
    const got = (try maybeQmm(ctx, x, qw)) orelse return error.ExpectedChunkedRoute;
    disarm();
    sg8_m16_enabled = false;
    defer got.deinit();

    const ref = try quantize_mod.quantizedMatmul(ctx, x, qw, true);
    defer ref.deinit();
    const d = try relDiff(ctx, ref, got);
    try std.testing.expect(d < 5e-3);
}
```

Add the small local helper if it is not already visible in this file:

```zig
fn relDiff(ctx: EagerContext, a: Array, b: Array) !f64 {
    const a32 = try ops.astype(ctx, a, .float32);
    defer a32.deinit();
    const b32 = try ops.astype(ctx, b, .float32);
    defer b32.deinit();
    const d = try ops.subtract(ctx, a32, b32);
    defer d.deinit();
    const ad = try ops.abs(ctx, d);
    defer ad.deinit();
    const mx = try ops.max(ctx, ad);
    defer mx.deinit();
    try mx.eval();
    const aa = try ops.abs(ctx, a32);
    defer aa.deinit();
    const scale = try ops.max(ctx, aa);
    defer scale.deinit();
    try scale.eval();
    const num = (try mx.dataSlice(f32))[0];
    const den = (try scale.dataSlice(f32))[0];
    return if (den > 0) @as(f64, num) / @as(f64, den) else @as(f64, num);
}
```

- [x] **Step 2: Run the test and verify it fails**

Run:

```bash
zig build test
```

Expected failure: undeclared identifier `sg8_m16_enabled` (or no custom route, causing `ExpectedChunkedRoute` after the identifier exists).

- [x] **Step 3: Implement the env-gated row-chunk route**

Add the cached env gate near the other verify-qmm env caches:

```zig
var sg8_m16_enabled: ?bool = null;

fn sg8M16Enabled() bool {
    if (sg8_m16_enabled) |v| return v;
    const v = std.c.getenv("DMLX_VERIFY_QMM_SG8_M16") != null;
    sg8_m16_enabled = v;
    return v;
}
```

In `maybeGroupQmm`, immediately after `xe` is known, return null when `xe.m > 8`; the existing group source has the same 8-row limit. In `maybeSwiglu`, do the same after its `xe` check. This sends M=9..16 to per-projection routing instead of an invalid group/swiglu path.

In `maybeQmm`, after `m`, `k`, `n`, and `gs` are known and before `pick`, add:

```zig
    if (sg8M16Enabled() and m > 8 and m <= 16 and sg8ShapeEligible(k, n, gs)) {
        return try maybeQmmSg8Chunks(ctx, x2, qw, m, k, n, three_d);
    }
```

Define:

```zig
fn sg8ShapeEligible(k: i32, n: i32, gs: i32) bool {
    if (n < minRouteN() or @mod(n, 4) != 0) return false;
    if (n >= lm_head_n_floor and !(route_lm_head orelse false)) return false;
    if (@mod(k, 8) != 0) return false;
    const g = sg8Geometry(k, n);
    return @mod(k, gs * g.nsg) == 0 and @mod(n, 8 * g.ct) == 0;
}
```

Implement `maybeQmmSg8Chunks` by refactoring the existing `.sg8` switch branch into an `applySg8(ctx, x2, qw, m, k, n) !Array` helper. For `m > 8`:

1. Build two index arrays:
   - `idx0 = [0,1,2,3,4,5,6,7]`
   - `idx1[j] = min(8 + j, m - 1)` for `j in 0..8`
2. `x0 = takeAxis(x2, idx0, 0)` and `x1 = takeAxis(x2, idx1, 0)`.
3. `y0 = applySg8(..., m=8, x0)` and `y1 = applySg8(..., m=8, x1)`.
4. Slice `y1` to rows `0..(m - 8)`.
5. `concatenateAxis([y0, y1_slice], 0)` and reshape to `[1, m, n]` when `three_d` is true.

Keep `pick` unchanged: M=9..16 still return null there, so stock remains the default when the env gate is absent.

- [x] **Step 4: Run tests**

Run:

```bash
zig build test
```

Expected: all tests pass, including the new M=16 parity test.

- [x] **Step 5: Re-run the microbenchmark decision with valid expectations**

Run:

```bash
zig build run-bench-verify-kernel -Doptimize=ReleaseFast 2>&1 | tee artifacts/tree_verify_m_cost_20261121/bench_m16.log
```

Expected: M=9..16 stock remains the baseline; the separate parity test is the promotion evidence for the chunked route. Record in `REPORT.md` that existing single sg8 is 8-row-only and the promoted route is row-chunked.

---

### Task 3: Add M-aware DFlash2 tree node caps

**Files:**
- Modify: `src/engine/engine_loop.zig:2525-2555` (tree setup)
- Modify: `src/engine/engine_loop.zig:2647-2785` (tree round)
- Modify: `src/engine/engine_loop.zig:3428-3440` (tree stats)
- Test: `src/engine/engine_loop.zig` test block

- [x] **Step 1: Write the failing controller tests**

Add this pure test helper and test near the existing engine-loop tests:

```zig
const TreeCapSelector = struct {
    caps: [3]usize = .{ 7, 11, 15 },
    samples: [3]usize = .{ 0, 0, 0 },
    mean_ms_per_token: [3]f64 = .{ 1e30, 1e30, 1e30 },

    fn observe(self: *TreeCapSelector, idx: usize, round_ms: f64, tokens: usize) void {
        if (tokens == 0 or round_ms <= 0) return;
        const score = round_ms / @as(f64, @floatFromInt(tokens));
        const n = self.samples[idx];
        self.mean_ms_per_token[idx] =
            if (n == 0) score else (self.mean_ms_per_token[idx] * @as(f64, @floatFromInt(n)) + score) / @as(f64, @floatFromInt(n + 1));
        self.samples[idx] = n + 1;
    }

    fn pick(self: *const TreeCapSelector) usize {
        for (self.caps, 0..) |cap, i| {
            if (self.samples[i] == 0) return cap;
        }
        var best = self.caps[0];
        var best_score = self.mean_ms_per_token[0];
        for (self.caps[1..], 1..) |cap, i| {
            if (self.mean_ms_per_token[i] < best_score) {
                best = cap;
                best_score = self.mean_ms_per_token[i];
            }
        }
        return best;
    }
};

test "TreeCapSelector explores every cap then picks the lowest ms/token" {
    var s = TreeCapSelector{};
    try std.testing.expectEqual(@as(usize, 7), s.pick());
    s.observe(0, 120.0, 4);
    try std.testing.expectEqual(@as(usize, 11), s.pick());
    s.observe(1, 220.0, 4);
    try std.testing.expectEqual(@as(usize, 15), s.pick());
    s.observe(2, 300.0, 5);
    try std.testing.expectEqual(@as(usize, 7), s.pick());
    s.observe(0, 120.0, 4);
    try std.testing.expectEqual(@as(usize, 7), s.pick());
}
```

- [x] **Step 2: Run the test and verify it fails**

Run:

```bash
zig build test
```

Expected failure: unknown field/declaration or undeclared `TreeCapSelector`.

- [x] **Step 3: Wire the selector into tree mode**

Replace the fixed `df2_tree_max_nodes` setup with an override plus selector:

```zig
        const tree_nodes_override: ?usize = blk: {
            const s = std.c.getenv("DMLX_DF2_TREE_NODES") orelse break :blk null;
            break :blk std.fmt.parseInt(usize, std.mem.span(s), 10) catch null;
        };
        var tree_cap_selector = TreeCapSelector{};
        var df2_tree_max_nodes: usize = tree_nodes_override orelse tree_cap_selector.pick();
```

Inside the tree round, immediately before drafting, record:

```zig
                const tree_round_start_generated = total_generated;
                var tree_round_completed = false;
                defer if (tree_round_completed and tree_nodes_override == null) {
                    const emitted = total_generated - tree_round_start_generated;
                    const round_ms = @as(f64, @floatFromInt(prof_now() - round_t0)) / 1e6;
                    for (tree_cap_selector.caps, 0..) |cap, idx| {
                        if (cap == df2_tree_max_nodes) {
                            tree_cap_selector.observe(idx, round_ms, emitted);
                            break;
                        }
                    }
                    df2_tree_max_nodes = tree_cap_selector.pick();
                };
```

Set `tree_round_completed = true;` immediately after the successful `mtp.commitTree.?(...)` call. The `defer` runs on every exit from the tree block, including the existing early `continue` paths, but only records rounds that committed successfully.

The existing `DMLX_DF2_TREE_NODES` env remains a fixed-override kill switch and preserves the old behavior.

- [x] **Step 4: Run tests**

Run:

```bash
zig build test
```

Expected: all tests pass. Tree mode with no override now explores 7, 11, and 15 nodes before exploiting the lowest measured ms/token.

---

### Task 4: Serial ReleaseFast A/B and promotion gate

**Files:**
- Create: `artifacts/tree_verify_m_cost_20261121/*.jsonl`
- Create: `artifacts/tree_verify_m_cost_20261121/*server*.log`
- Create: `artifacts/tree_verify_m_cost_20261121/REPORT.md`

- [x] **Step 1: Build ReleaseFast**

Run:

```bash
zig build -Doptimize=ReleaseFast
```

Expected: exit 0.

- [x] **Step 2: Baseline fixed 15-node tree**

Start exactly one server:

```bash
env DMLX_QWEN38_DFLASH2_DIR=/Users/zouyee/.cache/huggingface/hub/models--z-lab--Qwen3.8-27B-DFlash2/snapshots/50307d4c4cde6860d4eee73e2547cd786fe8e8a4 \
  DMLX_DF2_TREE=1 DMLX_DF2_TREE_NODES=15 DMLX_ACCEPT_PROF=1 \
  ./zig-out/bin/dmlx serve --model "$HOME/models/Qwen3.8-27B-4bit" --speculative-mtp 7 --port 18120 \
  > artifacts/tree_verify_m_cost_20261121/server_fixed15.log 2>&1
```

Run fixed 256-token thinking-off short and 2K requests with `scripts/client_ab_bench.run_request(..., ignore_eos=True)` and save JSONL to `client_fixed15.jsonl`.

- [x] **Step 3: M16 sg8 gate A/B**

Stop the baseline server. Start the same server with `DMLX_VERIFY_QMM_SG8_M16=1` and repeat the same requests into `client_m16sg8.jsonl` / `server_m16sg8.log`.

Gate:

- same deterministic greedy hash for at least one fixed prompt
- 15-node tree verify/accept wall improves by >=20%, or at least 15% with no short/2K regression
- no Metal errors

If the gate fails, disable the route by leaving `DMLX_VERIFY_QMM_SG8_M16` unset and record it as an experiment only.

- [x] **Step 4: M-aware cap A/B**

Stop the M16 server. Start the same server with `DMLX_VERIFY_QMM_SG8_M16=1` and without `DMLX_DF2_TREE_NODES`; repeat requests into `client_maware.jsonl` / `server_maware.log`.

Gate:

- no worse than fixed 15-node M16 sg8 on short+2K average
- selector visibly uses more than one cap in `MTP tree:` logs
- no sampled-chain regression: run one sampled thinking-off short request with `DMLX_DF2_TREE` unset and compare against the existing sampled chain mean (about 34.6 tok/s short on this machine, machine-state dependent)

- [x] **Step 5: Write REPORT.md and stop all servers**

Write `artifacts/tree_verify_m_cost_20261121/REPORT.md` with:

- qmm sweep table and promotion decision
- fixed15 vs M16sg8 vs M-aware client tok/s and engine ms/round
- final production default decision for `DMLX_VERIFY_QMM_SG8_M16`
- exact rollback state if any gate failed

Verify no inference server remains:

```bash
pgrep -af '[d]mlx serve|[o]mlx serve|[m]lx_lm serve|[t]ensorfold' || true
```

Expected: no output.
