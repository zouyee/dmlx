//! Unit tests for Qwen3.8 GatedDeltaNet recurrence, verify, and Metal kernels.

// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

const std = @import("std");
const c = @import("mlx").c;
const array_mod = @import("mlx").array;
const ops = @import("mlx").ops;
const shape_mod = @import("mlx").shape;
const activations = @import("mlx").activations;
const eval_mod = @import("mlx").eval;
const reduce_mod = @import("mlx").reduce;
const fast_mod = @import("mlx").fast;
const qwen38_gdn = @import("qwen38_gdn.zig");

const Array = array_mod.Array;
const EagerContext = ops.EagerContext;
const Qwen38GDN = qwen38_gdn.Qwen38GDN;
const Qwen38GdnCache = qwen38_gdn.Qwen38GdnCache;
const StepWeights = qwen38_gdn.StepWeights;
const TailWeights = qwen38_gdn.TailWeights;
const compiledStep = qwen38_gdn.compiledStep;
const convAccumSeqFused = qwen38_gdn.convAccumSeqFused;
const deltaRuleFused = qwen38_gdn.deltaRuleFused;
const deltaRulePrefillFused = qwen38_gdn.deltaRulePrefillFused;
const deltaRulePrefillFusedRetain = qwen38_gdn.deltaRulePrefillFusedRetain;
const precomputeDerived = qwen38_gdn.precomputeDerived;
const testVerifyTailFused = qwen38_gdn.testVerifyTailFused;
const convAccumSeq = qwen38_gdn.convAccumSeq;
const deltaRuleEager = qwen38_gdn.deltaRuleEager;
const deltaRulePrefillEager = qwen38_gdn.deltaRulePrefillEager;
const deltaRulePrefillEagerRetain = qwen38_gdn.deltaRulePrefillEagerRetain;
const gdnConvTailFused = qwen38_gdn.gdnConvTailFused;
const gdnTailFused = qwen38_gdn.gdnTailFused;
const gdnTailEager = qwen38_gdn.gdnTailEager;
const convAccumStep = qwen38_gdn.convAccumStep;

const TestDims = struct {
    hidden: usize = 8,
    key_heads: usize = 2,
    value_heads: usize = 6,
    head_dim: usize = 4,
    conv_kernel: usize = 4,
};

fn testFill(buf: []f32) void {
    for (buf, 0..) |*v, i| {
        v.* = @as(f32, @floatFromInt(@mod(@as(i64, @intCast(i)) * 37 + 11, 13) - 6)) * 0.02;
    }
}

fn makeTestWeight(allocator: std.mem.Allocator, shape_: []const i32) !Array {
    var n: usize = 1;
    for (shape_) |s| n *= @intCast(s);
    const buf = try allocator.alloc(f32, n);
    defer allocator.free(buf);
    testFill(buf);
    return Array.fromData(allocator, f32, buf, shape_);
}

fn makeTestModule(allocator: std.mem.Allocator, ctx: EagerContext, dims: TestDims) !Qwen38GDN {
    const hidden: i32 = @intCast(dims.hidden);
    const HK: i32 = @intCast(dims.key_heads);
    const HV: i32 = @intCast(dims.value_heads);
    const D: i32 = @intCast(dims.head_dim);
    const K: i32 = @intCast(dims.conv_kernel);
    const qkv_dim: i32 = (2 * HK + HV) * D;
    const conv1d = try makeTestWeight(allocator, &[_]i32{ qkv_dim, K, 1 });
    errdefer conv1d.deinit();
    var pre = try precomputeDerived(allocator, ctx, conv1d, dims.key_heads, dims.value_heads, dims.head_dim);
    errdefer pre.deinit();
    return .{
        .ctx = ctx,
        .hidden_size = dims.hidden,
        .num_key_heads = dims.key_heads,
        .num_value_heads = dims.value_heads,
        .head_dim = dims.head_dim,
        .conv_kernel = dims.conv_kernel,
        .in_proj_qkv = try makeTestWeight(allocator, &[_]i32{ qkv_dim, hidden }),
        .conv1d = conv1d,
        .conv1d_t = pre.conv1d_t,
        .q_norm_w = pre.q_norm_w,
        .k_norm_w = pre.k_norm_w,
        .qk_idx = pre.qk_idx,
        .in_proj_a = try makeTestWeight(allocator, &[_]i32{ HV, hidden }),
        .in_proj_b = try makeTestWeight(allocator, &[_]i32{ HV, hidden }),
        .in_proj_z = try makeTestWeight(allocator, &[_]i32{ HV * D, hidden }),
        .A_log = try Array.fromData(allocator, f32, &[_]f32{ -0.5, -0.6, -0.7, -0.8, -0.9, -1.0 }, &[_]i32{HV}),
        .dt_bias = try makeTestWeight(allocator, &[_]i32{HV}),
        .norm_w = try Array.fromData(allocator, f32, &[_]f32{ 1.1, 0.9, 1.05, 0.95 }, &[_]i32{D}),
        .out_proj = try makeTestWeight(allocator, &[_]i32{ hidden, HV * D }),
    };
}

fn makeTestInput(allocator: std.mem.Allocator) !Array {
    var buf: [8]f32 = undefined;
    for (&buf, 0..) |*v, i| {
        v.* = @as(f32, @floatFromInt(@mod(@as(i64, @intCast(i)) * 13 + 5, 11) - 5)) * 0.1;
    }
    return Array.fromData(allocator, f32, &buf, &[_]i32{ 1, 8 });
}

test "Qwen38GdnCache.deepClone does not share buffers with the source" {
    c.initErrorHandler();
    const allocator = std.testing.allocator;
    const ctx = EagerContext.init(allocator);
    var src = try Qwen38GdnCache.init(allocator, 4, 8, 2, 4);
    defer src.deinit();
    try src.conv_state.eval();
    try src.ssm_state.eval();
    var clone = try src.deepClone(ctx);
    defer clone.deinit();
    // Native Metal kernels write cache state in place.
    (try src.conv_state.dataSliceMut(f32))[0] = 1.0;
    (try src.ssm_state.dataSliceMut(f32))[0] = 1.0;
    try std.testing.expectEqual(@as(f32, 0.0), (try clone.conv_state.dataSlice(f32))[0]);
    try std.testing.expectEqual(@as(f32, 0.0), (try clone.ssm_state.dataSlice(f32))[0]);
}

test "Qwen38GDN.step: shape, determinism, state advance" {
    c.initErrorHandler();
    const allocator = std.testing.allocator;
    const ctx = EagerContext.init(allocator);

    const dims = TestDims{};
    var g1 = try makeTestModule(allocator, ctx, dims);
    defer g1.deinit();
    var cache1 = try Qwen38GdnCache.init(allocator, dims.conv_kernel, (2 * dims.key_heads + dims.value_heads) * dims.head_dim, dims.value_heads, dims.head_dim);
    defer cache1.deinit();

    var g2 = try makeTestModule(allocator, ctx, dims);
    defer g2.deinit();
    var cache2 = try Qwen38GdnCache.init(allocator, dims.conv_kernel, (2 * dims.key_heads + dims.value_heads) * dims.head_dim, dims.value_heads, dims.head_dim);
    defer cache2.deinit();

    const x = try makeTestInput(allocator);
    defer x.deinit();

    const out1 = try g1.forward(x, &cache1);
    defer out1.deinit();
    const oshape = out1.shape();
    try std.testing.expectEqual(@as(usize, 2), oshape.len);
    try std.testing.expectEqual(@as(i32, 1), oshape[0]);
    try std.testing.expectEqual(@as(i32, 8), oshape[1]);

    const out2 = try g2.forward(x, &cache2);
    defer out2.deinit();
    const diff = try ops.subtract(ctx, out1, out2);
    defer diff.deinit();
    const abs_diff = try ops.abs(ctx, diff);
    defer abs_diff.deinit();
    const max_diff = try reduce_mod.max(ctx, abs_diff, false);
    defer max_diff.deinit();
    try max_diff.eval();
    try std.testing.expectEqual(@as(f32, 0.0), try max_diff.item(f32));

    const state_abs = try ops.abs(ctx, cache1.ssm_state);
    defer state_abs.deinit();
    const state_max = try reduce_mod.max(ctx, state_abs, false);
    defer state_max.deinit();
    try state_max.eval();
    try std.testing.expect(try state_max.item(f32) > 0.0);
}

test "Qwen38GDN.step: numpy reference cross-check" {
    c.initErrorHandler();
    const allocator = std.testing.allocator;
    const stream = c.c.mlx_default_gpu_stream_new();
    defer _ = c.c.mlx_stream_free(stream);
    const ctx = EagerContext.initWithStream(allocator, .{ .inner = stream });

    const dims = TestDims{};
    var g = try makeTestModule(allocator, ctx, dims);
    defer g.deinit();
    var cache = try Qwen38GdnCache.init(allocator, dims.conv_kernel, (2 * dims.key_heads + dims.value_heads) * dims.head_dim, dims.value_heads, dims.head_dim);
    defer cache.deinit();

    const x = try makeTestInput(allocator);
    defer x.deinit();

    const out = try g.forward(x, &cache);
    defer out.deinit();
    try out.eval();
    try cache.ssm_state.eval();

    // Reference values from scripts/qwen38_gdn_ref.py (rms_norm q/k with
    // eps-inside-sqrt, norm-then-gate — matching mlx-lm's modules).
    const expected_out = [_]f32{ -0.000802, -0.001897, -0.001004, -0.001422, 0.004621, -0.000405, -0.001701, 0.003579 };
    const got_out = try out.dataSlice(f32);
    for (expected_out, got_out) |e, o| {
        try std.testing.expectApproxEqAbs(e, o, 1e-5);
    }
    const expected_state = [_]f32{ 0.000000, -0.000220, -0.000026, 0.000146, 0.000000, 0.001723, 0.000201, -0.001145, 0.000000, -0.000522, -0.000061, 0.000347, 0.000000, -0.000245, -0.000029, 0.000163, 0.000000, 0.001049, 0.000123, -0.000697, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.001859, 0.000217, -0.001235, 0.000000, 0.000217, 0.000025, -0.000144, 0.000000, -0.001107, -0.000129, 0.000736, 0.000000, 0.000087, 0.000010, -0.000058, 0.000000, -0.000339, -0.000040, 0.000225, 0.000000, 0.000896, 0.000105, -0.000596, 0.000103, -0.000401, 0.001062, 0.002613, -0.000009, 0.000035, -0.000094, -0.000231, 0.000071, -0.000277, 0.000732, 0.001802, -0.000021, 0.000084, -0.000222, -0.000546, -0.000011, 0.000042, -0.000111, -0.000272, 0.000046, -0.000182, 0.000481, 0.001184, 0.000000, 0.000000, 0.000000, 0.000000, 0.000082, -0.000322, 0.000853, 0.002100, 0.000010, -0.000038, 0.000099, 0.000245, -0.000055, 0.000214, -0.000565, -0.001391, 0.000004, -0.000017, 0.000044, 0.000109, -0.000017, 0.000065, -0.000173, -0.000425 };
    const got_state = try cache.ssm_state.dataSlice(f32);
    try std.testing.expectEqual(@as(usize, 96), got_state.len);
    for (expected_state, got_state) |e, o| {
        try std.testing.expectApproxEqAbs(e, o, 1e-5);
    }
}

test "Qwen38GDN fused delta-rule kernel matches eager chain" {
    c.initErrorHandler();
    const allocator = std.testing.allocator;
    const ctx = EagerContext.init(allocator);

    const Case = struct { hv: i32, d: i32 };
    for ([_]Case{ .{ .hv = 6, .d = 4 }, .{ .hv = 48, .d = 128 } }) |cs| {
        const state = try makeTestWeight(allocator, &[_]i32{ cs.hv, cs.d, cs.d });
        defer state.deinit();
        const q = try makeTestWeight(allocator, &[_]i32{ cs.hv, cs.d });
        defer q.deinit();
        const k = try makeTestWeight(allocator, &[_]i32{ cs.hv, cs.d });
        defer k.deinit();
        const v = try makeTestWeight(allocator, &[_]i32{ cs.hv, cs.d });
        defer v.deinit();

        // Gates in (0, 1) like the real softplus-decay / sigmoid-beta path.
        const n_hv: usize = @intCast(cs.hv);
        var gbuf: [48]f32 = undefined;
        var bbuf: [48]f32 = undefined;
        for (0..n_hv) |i| {
            gbuf[i] = 0.5 + 0.04 * @as(f32, @floatFromInt(@mod(@as(i64, @intCast(i)) * 7 + 3, 11)));
            bbuf[i] = 0.3 + 0.05 * @as(f32, @floatFromInt(@mod(@as(i64, @intCast(i)) * 5 + 1, 9)));
        }
        const g = try Array.fromData(allocator, f32, gbuf[0..n_hv], &[_]i32{cs.hv});
        defer g.deinit();
        const beta = try Array.fromData(allocator, f32, bbuf[0..n_hv], &[_]i32{cs.hv});
        defer beta.deinit();

        const fused = (try deltaRuleFused(ctx, state, k, v, beta, g, q, cs.hv, cs.d)) orelse
            return error.FusedKernelUnavailable;
        defer fused.s_new.deinit();
        defer fused.y_f32.deinit();
        try fused.s_new.eval();
        try fused.y_f32.eval();

        const eager = try deltaRuleEager(ctx, state, k, v, beta, g, q, cs.hv, cs.d);
        defer eager.s_new.deinit();
        defer eager.y_f32.deinit();
        try eager.s_new.eval();
        try eager.y_f32.eval();

        const got_s = try fused.s_new.dataSlice(f32);
        const exp_s = try eager.s_new.dataSlice(f32);
        try std.testing.expectEqual(exp_s.len, got_s.len);
        for (exp_s, got_s) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-5);
        const got_y = try fused.y_f32.dataSlice(f32);
        const exp_y = try eager.y_f32.dataSlice(f32);
        try std.testing.expectEqual(exp_y.len, got_y.len);
        for (exp_y, got_y) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-5);
    }
}

test "Qwen38GDN fused tail kernel matches eager tail" {
    c.initErrorHandler();
    const allocator = std.testing.allocator;
    const stream = c.c.mlx_default_gpu_stream_new();
    defer _ = c.c.mlx_stream_free(stream);
    const ctx = EagerContext.initWithStream(allocator, .{ .inner = stream });

    const Case = struct { hv: i32, hk: i32, d: i32 };
    for ([_]Case{ .{ .hv = 6, .hk = 2, .d = 4 }, .{ .hv = 48, .hk = 16, .d = 128 } }) |cs| {
        const hv = cs.hv;
        const d = cs.d;
        const qkv_dim: i32 = (2 * cs.hk + hv) * d;

        const qkv = try makeTestWeight(allocator, &[_]i32{ 1, qkv_dim });
        defer qkv.deinit();
        const a = try makeTestWeight(allocator, &[_]i32{ 1, hv });
        defer a.deinit();
        const b = try makeTestWeight(allocator, &[_]i32{ 1, hv });
        defer b.deinit();
        const z = try makeTestWeight(allocator, &[_]i32{ 1, hv * d });
        defer z.deinit();
        const ssm_state = try makeTestWeight(allocator, &[_]i32{ hv, d, d });
        defer ssm_state.deinit();
        const a_log = try makeTestWeight(allocator, &[_]i32{hv});
        defer a_log.deinit();
        const dt_bias = try makeTestWeight(allocator, &[_]i32{hv});
        defer dt_bias.deinit();
        const norm_w = try makeTestWeight(allocator, &[_]i32{d});
        defer norm_w.deinit();

        const inv_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
        const nw_buf = try allocator.alloc(f32, @intCast(d));
        defer allocator.free(nw_buf);
        @memset(nw_buf, inv_scale * inv_scale);
        const q_norm_w = try Array.fromData(allocator, f32, nw_buf, &[_]i32{d});
        defer q_norm_w.deinit();
        @memset(nw_buf, inv_scale);
        const k_norm_w = try Array.fromData(allocator, f32, nw_buf, &[_]i32{d});
        defer k_norm_w.deinit();

        const ratio: usize = @intCast(@divExact(hv, cs.hk));
        const idx_buf = try allocator.alloc(i32, @intCast(hv));
        defer allocator.free(idx_buf);
        for (idx_buf, 0..) |*vv, h| vv.* = @intCast(h / ratio);
        const qk_idx = try Array.fromData(allocator, i32, idx_buf, &[_]i32{hv});
        defer qk_idx.deinit();

        const tw = TailWeights{
            .q_norm_w = q_norm_w,
            .k_norm_w = k_norm_w,
            .A_log = a_log,
            .dt_bias = dt_bias,
            .norm_w = norm_w,
            .ssm_state = ssm_state,
            .qk_idx = qk_idx,
        };

        const fused = (try gdnTailFused(ctx, qkv, a, b, z, tw, hv, cs.hk, d)) orelse
            return error.FusedKernelUnavailable;
        defer fused.y.deinit();
        defer fused.s_new.deinit();
        try fused.y.eval();
        try fused.s_new.eval();

        const eager = try gdnTailEager(ctx, qkv, a, b, z, tw, hv, cs.hk, d, qkv_dim);
        defer eager.y.deinit();
        defer eager.s_new.deinit();
        try eager.y.eval();
        try eager.s_new.eval();

        const got_y = try fused.y.dataSlice(f32);
        const exp_y = try eager.y.dataSlice(f32);
        try std.testing.expectEqual(exp_y.len, got_y.len);
        for (exp_y, got_y) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-5);
        const got_s = try fused.s_new.dataSlice(f32);
        const exp_s = try eager.s_new.dataSlice(f32);
        try std.testing.expectEqual(exp_s.len, got_s.len);
        for (exp_s, got_s) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-5);
    }
}

test "Qwen38GDN fused conv+tail kernel matches eager conv chain + eager tail" {
    c.initErrorHandler();
    const allocator = std.testing.allocator;
    const stream = c.c.mlx_default_gpu_stream_new();
    defer _ = c.c.mlx_stream_free(stream);
    const ctx = EagerContext.initWithStream(allocator, .{ .inner = stream });

    const Case = struct { hv: i32, hk: i32, d: i32, k: i32, qkv_bf16: bool = false, conv_bf16: bool = false };
    for ([_]Case{
        .{ .hv = 6, .hk = 2, .d = 4, .k = 4 },
        .{ .hv = 6, .hk = 2, .d = 4, .k = 4, .qkv_bf16 = true, .conv_bf16 = true }, // real decode dtypes
        .{ .hv = 48, .hk = 16, .d = 128, .k = 4 },
    }) |cs| {
        const hv = cs.hv;
        const d = cs.d;
        const k = cs.k;
        const qkv_dim: i32 = (2 * cs.hk + hv) * d;

        const qkv_lin_f32 = try makeTestWeight(allocator, &[_]i32{ 1, qkv_dim });
        defer qkv_lin_f32.deinit();
        const qkv_lin = if (cs.qkv_bf16) try ops.astype(ctx, qkv_lin_f32, .bfloat16) else qkv_lin_f32;
        defer if (cs.qkv_bf16) qkv_lin.deinit();
        const conv_state = try makeTestWeight(allocator, &[_]i32{ k - 1, qkv_dim });
        defer conv_state.deinit();
        const conv1d_t_f32 = try makeTestWeight(allocator, &[_]i32{ k, qkv_dim });
        defer conv1d_t_f32.deinit();
        const conv1d_t = if (cs.conv_bf16) try ops.astype(ctx, conv1d_t_f32, .bfloat16) else conv1d_t_f32;
        defer if (cs.conv_bf16) conv1d_t.deinit();
        const a = try makeTestWeight(allocator, &[_]i32{ 1, hv });
        defer a.deinit();
        const b = try makeTestWeight(allocator, &[_]i32{ 1, hv });
        defer b.deinit();
        const z = try makeTestWeight(allocator, &[_]i32{ 1, hv * d });
        defer z.deinit();
        const ssm_state = try makeTestWeight(allocator, &[_]i32{ hv, d, d });
        defer ssm_state.deinit();
        const a_log = try makeTestWeight(allocator, &[_]i32{hv});
        defer a_log.deinit();
        const dt_bias = try makeTestWeight(allocator, &[_]i32{hv});
        defer dt_bias.deinit();
        const norm_w = try makeTestWeight(allocator, &[_]i32{d});
        defer norm_w.deinit();

        const inv_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
        const nw_buf = try allocator.alloc(f32, @intCast(d));
        defer allocator.free(nw_buf);
        @memset(nw_buf, inv_scale * inv_scale);
        const q_norm_w = try Array.fromData(allocator, f32, nw_buf, &[_]i32{d});
        defer q_norm_w.deinit();
        @memset(nw_buf, inv_scale);
        const k_norm_w = try Array.fromData(allocator, f32, nw_buf, &[_]i32{d});
        defer k_norm_w.deinit();

        const ratio: usize = @intCast(@divExact(hv, cs.hk));
        const idx_buf = try allocator.alloc(i32, @intCast(hv));
        defer allocator.free(idx_buf);
        for (idx_buf, 0..) |*vv, h| vv.* = @intCast(h / ratio);
        const qk_idx = try Array.fromData(allocator, i32, idx_buf, &[_]i32{hv});
        defer qk_idx.deinit();

        const tw = TailWeights{
            .q_norm_w = q_norm_w,
            .k_norm_w = k_norm_w,
            .A_log = a_log,
            .dt_bias = dt_bias,
            .norm_w = norm_w,
            .ssm_state = ssm_state,
            .qk_idx = qk_idx,
        };

        const fused = (try gdnConvTailFused(ctx, qkv_lin, conv_state, conv1d_t, a, b, z, tw, hv, cs.hk, d, k)) orelse
            return error.FusedKernelUnavailable;
        defer fused.y.deinit();
        defer fused.s_new.deinit();
        defer fused.conv_state.deinit();
        try fused.y.eval();
        try fused.s_new.eval();
        try fused.conv_state.eval();

        // Eager reference: concatenate → convAccum → slice/copy window → silu
        // → eager tail (the exact fallback path in step()).
        const conv_input = try shape_mod.concatenateAxis(ctx, &[_]Array{ conv_state, qkv_lin }, 0);
        defer conv_input.deinit();
        const conv_acc = try convAccumStep(ctx, conv1d_t, conv_input);
        defer conv_acc.deinit();
        const tail = try ops.slice(ctx, conv_input, &[_]i32{ 1, 0 }, &[_]i32{ k, qkv_dim }, &[_]i32{ 1, 1 });
        defer tail.deinit();
        const exp_conv = try ops.copy(ctx, tail);
        defer exp_conv.deinit();
        const qkv_e = try activations.silu(ctx, conv_acc);
        defer qkv_e.deinit();
        const eager = try gdnTailEager(ctx, qkv_e, a, b, z, tw, hv, cs.hk, d, qkv_dim);
        defer eager.y.deinit();
        defer eager.s_new.deinit();
        try eager.y.eval();
        try eager.s_new.eval();
        try exp_conv.eval();

        const got_y = try fused.y.dataSlice(f32);
        const exp_y = try eager.y.dataSlice(f32);
        try std.testing.expectEqual(exp_y.len, got_y.len);
        for (exp_y, got_y) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-5);
        const got_s = try fused.s_new.dataSlice(f32);
        const exp_s = try eager.s_new.dataSlice(f32);
        try std.testing.expectEqual(exp_s.len, got_s.len);
        for (exp_s, got_s) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-5);
        const got_cs = try fused.conv_state.dataSlice(f32);
        const exp_cs = try exp_conv.dataSlice(f32);
        try std.testing.expectEqual(exp_cs.len, got_cs.len);
        for (exp_cs, got_cs) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-5);
    }
}

test "Qwen38GDN fused verify recurrence kernel matches eager per-step retain" {
    c.initErrorHandler();
    const allocator = std.testing.allocator;
    const ctx = EagerContext.init(allocator);

    // Real model head dims; verify blocks are tiny (N+1 ≤ 4), plus one
    // larger L to cross the fused kernel's loop.
    const hv: i32 = 48;
    const d: i32 = 128;
    for ([_]i32{ 1, 3, 4, 17 }) |L| {
        const n_lhvd: usize = @intCast(L * hv * d);
        const n_lhv: usize = @intCast(L * hv);
        const n_state: usize = @intCast(hv * d * d);

        const qkv_buf = try allocator.alloc(f32, 3 * n_lhvd);
        defer allocator.free(qkv_buf);
        testFill(qkv_buf);
        const gb_buf = try allocator.alloc(f32, 2 * n_lhv);
        defer allocator.free(gb_buf);
        for (0..n_lhv) |i| {
            gb_buf[i] = 0.5 + 0.04 * @as(f32, @floatFromInt(@mod(@as(i64, @intCast(i)) * 7 + 3, 11)));
            gb_buf[n_lhv + i] = 0.3 + 0.05 * @as(f32, @floatFromInt(@mod(@as(i64, @intCast(i)) * 5 + 1, 9)));
        }
        const state_buf = try allocator.alloc(f32, n_state);
        defer allocator.free(state_buf);
        testFill(state_buf);

        const q = try Array.fromData(allocator, f32, qkv_buf[0..n_lhvd], &[_]i32{ L, hv, d });
        defer q.deinit();
        const k = try Array.fromData(allocator, f32, qkv_buf[n_lhvd .. 2 * n_lhvd], &[_]i32{ L, hv, d });
        defer k.deinit();
        const v = try Array.fromData(allocator, f32, qkv_buf[2 * n_lhvd ..], &[_]i32{ L, hv, d });
        defer v.deinit();
        const g = try Array.fromData(allocator, f32, gb_buf[0..n_lhv], &[_]i32{ L, hv });
        defer g.deinit();
        const beta = try Array.fromData(allocator, f32, gb_buf[n_lhv..], &[_]i32{ L, hv });
        defer beta.deinit();
        const state = try Array.fromData(allocator, f32, state_buf, &[_]i32{ hv, d, d });
        defer state.deinit();

        const fused = (try deltaRulePrefillFusedRetain(ctx, state, k, v, beta, g, q, hv, d)) orelse
            return error.FusedKernelUnavailable;
        defer fused.y.deinit();
        defer fused.s_all.deinit();
        try fused.y.eval();
        try fused.s_all.eval();

        const eager = try deltaRulePrefillEagerRetain(ctx, allocator, state, k, v, beta, g, q, hv, d);
        defer {
            eager.y.deinit();
            for (eager.ssm_states) |s| s.deinit();
            allocator.free(eager.ssm_states);
        }
        try eager.y.eval();

        const got_y = try fused.y.dataSlice(f32);
        const exp_y = try eager.y.dataSlice(f32);
        try std.testing.expectEqual(exp_y.len, got_y.len);
        for (exp_y, got_y) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-5);

        // Row t of s_all equals the eager retained state after step t.
        const got_all = try fused.s_all.dataSlice(f32);
        var t: usize = 0;
        while (t < @as(usize, @intCast(L))) : (t += 1) {
            try eager.ssm_states[t].eval();
            const exp_s = try eager.ssm_states[t].dataSlice(f32);
            const got_s = got_all[t * n_state .. (t + 1) * n_state];
            try std.testing.expectEqual(exp_s.len, got_s.len);
            for (exp_s, got_s) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-5);
        }
    }
}

test "Qwen38GDN fused prefill recurrence kernel matches eager per-step loop" {
    c.initErrorHandler();
    const allocator = std.testing.allocator;
    const ctx = EagerContext.init(allocator);

    // Real model head dims; L values cross the eager loop's sync cadence (16).
    const hv: i32 = 48;
    const d: i32 = 128;
    for ([_]i32{ 37, 64, 128 }) |L| {
        const n_lhvd: usize = @intCast(L * hv * d);
        const n_lhv: usize = @intCast(L * hv);
        const n_state: usize = @intCast(hv * d * d);

        const qkv_buf = try allocator.alloc(f32, 3 * n_lhvd);
        defer allocator.free(qkv_buf);
        testFill(qkv_buf);
        const gb_buf = try allocator.alloc(f32, 2 * n_lhv);
        defer allocator.free(gb_buf);
        // Gates in (0, 1) like the real softplus-decay / sigmoid-beta path.
        for (0..n_lhv) |i| {
            gb_buf[i] = 0.5 + 0.04 * @as(f32, @floatFromInt(@mod(@as(i64, @intCast(i)) * 7 + 3, 11)));
            gb_buf[n_lhv + i] = 0.3 + 0.05 * @as(f32, @floatFromInt(@mod(@as(i64, @intCast(i)) * 5 + 1, 9)));
        }
        const state_buf = try allocator.alloc(f32, n_state);
        defer allocator.free(state_buf);
        testFill(state_buf);

        const q = try Array.fromData(allocator, f32, qkv_buf[0..n_lhvd], &[_]i32{ L, hv, d });
        defer q.deinit();
        const k = try Array.fromData(allocator, f32, qkv_buf[n_lhvd .. 2 * n_lhvd], &[_]i32{ L, hv, d });
        defer k.deinit();
        const v = try Array.fromData(allocator, f32, qkv_buf[2 * n_lhvd ..], &[_]i32{ L, hv, d });
        defer v.deinit();
        const g = try Array.fromData(allocator, f32, gb_buf[0..n_lhv], &[_]i32{ L, hv });
        defer g.deinit();
        const beta = try Array.fromData(allocator, f32, gb_buf[n_lhv..], &[_]i32{ L, hv });
        defer beta.deinit();
        const state = try Array.fromData(allocator, f32, state_buf, &[_]i32{ hv, d, d });
        defer state.deinit();

        const fused = (try deltaRulePrefillFused(ctx, state, k, v, beta, g, q, hv, d)) orelse
            return error.FusedKernelUnavailable;
        defer fused.s_new.deinit();
        defer fused.y.deinit();
        try fused.s_new.eval();
        try fused.y.eval();

        const eager = try deltaRulePrefillEager(ctx, allocator, state, k, v, beta, g, q, hv, d);
        defer eager.s_new.deinit();
        defer eager.y.deinit();
        try eager.s_new.eval();
        try eager.y.eval();

        const got_y = try fused.y.dataSlice(f32);
        const exp_y = try eager.y.dataSlice(f32);
        try std.testing.expectEqual(exp_y.len, got_y.len);
        for (exp_y, got_y) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-5);
        const got_s = try fused.s_new.dataSlice(f32);
        const exp_s = try eager.s_new.dataSlice(f32);
        try std.testing.expectEqual(exp_s.len, got_s.len);
        for (exp_s, got_s) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-5);
    }
}

test "Qwen38GDN.prefillVerify: matches prefill + per-position states + commit" {
    c.initErrorHandler();
    const allocator = std.testing.allocator;
    const ctx = EagerContext.init(allocator);

    const dims = TestDims{};
    const hidden: i32 = @intCast(dims.hidden);
    const L: i32 = 5;
    const n: usize = @intCast(L * hidden);

    const buf = try allocator.alloc(f32, n);
    defer allocator.free(buf);
    for (buf, 0..) |*v, i| {
        v.* = @as(f32, @floatFromInt(@mod(@as(i64, @intCast(i)) * 13 + 5, 11) - 5)) * 0.1;
    }
    const x = try Array.fromData(allocator, f32, buf, &[_]i32{ 1, L, hidden });
    defer x.deinit();

    var g = try makeTestModule(allocator, ctx, dims);
    defer g.deinit();
    var cache = try Qwen38GdnCache.init(allocator, dims.conv_kernel, (2 * dims.key_heads + dims.value_heads) * dims.head_dim, dims.value_heads, dims.head_dim);
    defer cache.deinit();

    var res = try g.prefillVerify(allocator, x, &cache);
    defer res.deinit(allocator);
    try res.out.eval();
    const ssm_max0 = try reduce_mod.max(ctx, try ops.abs(ctx, cache.ssm_state), false);
    defer ssm_max0.deinit();
    try ssm_max0.eval();
    try std.testing.expectEqual(@as(f32, 0.0), try ssm_max0.item(f32));

    // Output matches the plain prefill path.
    var g_ref = try makeTestModule(allocator, ctx, dims);
    defer g_ref.deinit();
    var cache_ref = try Qwen38GdnCache.init(allocator, dims.conv_kernel, (2 * dims.key_heads + dims.value_heads) * dims.head_dim, dims.value_heads, dims.head_dim);
    defer cache_ref.deinit();
    const out_ref = try g_ref.prefill(allocator, x, &cache_ref, true);
    defer out_ref.deinit();
    try out_ref.eval();
    {
        const got = try res.out.dataSlice(f32);
        const exp = try out_ref.dataSlice(f32);
        try std.testing.expectEqual(exp.len, got.len);
        for (exp, got) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-5);
    }

    // Each retained position-a state equals the cache state after a fresh
    // prefix prefill of x[0..a+1].
    var a: i32 = 0;
    while (a < L) : (a += 1) {
        var g_a = try makeTestModule(allocator, ctx, dims);
        defer g_a.deinit();
        var cache_a = try Qwen38GdnCache.init(allocator, dims.conv_kernel, (2 * dims.key_heads + dims.value_heads) * dims.head_dim, dims.value_heads, dims.head_dim);
        defer cache_a.deinit();
        const x_pre = try ops.slice(ctx, x, &[_]i32{ 0, 0, 0 }, &[_]i32{ 1, a + 1, hidden }, &[_]i32{ 1, 1, 1 });
        defer x_pre.deinit();
        const out_a = try g_a.prefill(allocator, x_pre, &cache_a, true);
        defer out_a.deinit();
        try out_a.eval();
        try cache_a.ssm_state.eval();
        try cache_a.conv_state.eval();
        try res.ssm_states[@intCast(a)].eval();
        const conv_a = try res.convStateAt(ctx, @intCast(a));
        defer conv_a.deinit();
        try conv_a.eval();
        const got_s = try res.ssm_states[@intCast(a)].dataSlice(f32);
        const exp_s = try cache_a.ssm_state.dataSlice(f32);
        for (exp_s, got_s) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-5);
        const got_c = try conv_a.dataSlice(f32);
        const exp_c = try cache_a.conv_state.dataSlice(f32);
        for (exp_c, got_c) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-5);
    }

    // Commit path: verify, commit position 2 (accept 3 tokens), then decode
    // the next token — must match a fresh prefix-prefill(3) + forward.
    var g2 = try makeTestModule(allocator, ctx, dims);
    defer g2.deinit();
    var cache2 = try Qwen38GdnCache.init(allocator, dims.conv_kernel, (2 * dims.key_heads + dims.value_heads) * dims.head_dim, dims.value_heads, dims.head_dim);
    defer cache2.deinit();
    var res2 = try g2.prefillVerify(allocator, x, &cache2);
    defer res2.deinit(allocator);
    Qwen38GDN.commitVerifyStates(ctx, &cache2, &res2, allocator, 2);

    const x_next = try ops.slice(ctx, x, &[_]i32{ 0, 3, 0 }, &[_]i32{ 1, 4, hidden }, &[_]i32{ 1, 1, 1 });
    defer x_next.deinit();
    const x_flat = try ops.reshape(ctx, x_next, &[_]i32{ 1, hidden });
    defer x_flat.deinit();

    var g3 = try makeTestModule(allocator, ctx, dims);
    defer g3.deinit();
    var cache3 = try Qwen38GdnCache.init(allocator, dims.conv_kernel, (2 * dims.key_heads + dims.value_heads) * dims.head_dim, dims.value_heads, dims.head_dim);
    defer cache3.deinit();
    const x_pre3 = try ops.slice(ctx, x, &[_]i32{ 0, 0, 0 }, &[_]i32{ 1, 3, hidden }, &[_]i32{ 1, 1, 1 });
    defer x_pre3.deinit();
    const out_pre3 = try g3.prefill(allocator, x_pre3, &cache3, true);
    defer out_pre3.deinit();
    try out_pre3.eval();

    const out_commit = try g2.forward(x_flat, &cache2);
    defer out_commit.deinit();
    const out_ref3 = try g3.forward(x_flat, &cache3);
    defer out_ref3.deinit();
    try out_commit.eval();
    try out_ref3.eval();
    const got2 = try out_commit.dataSlice(f32);
    const exp2 = try out_ref3.dataSlice(f32);
    for (exp2, got2) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-5);
    // Commit emptied the lists; res2.deinit (defer) frees only `out`.
    try std.testing.expectEqual(@as(usize, 0), res2.conv_states.len);
    try std.testing.expectEqual(@as(usize, 0), res2.ssm_states.len);
}

test "Qwen38GDN.prefillVerifyTree: per-step tree matches per-path chain verify" {
    c.initErrorHandler();
    const allocator = std.testing.allocator;
    const ctx = EagerContext.init(allocator);

    const dims = TestDims{};
    const hidden: i32 = @intCast(dims.hidden);
    const N: i32 = 3;
    const n: usize = @intCast(N * hidden);

    const buf = try allocator.alloc(f32, n);
    defer allocator.free(buf);
    testFill(buf);
    const x = try Array.fromData(allocator, f32, buf, &[_]i32{ 1, N, hidden });
    defer x.deinit();

    // Tree: root(0) -> {a(1), b(2)}.
    const parents = [_]i32{ -1, 0, 0 };

    var g = try makeTestModule(allocator, ctx, dims);
    defer g.deinit();
    var cache = try Qwen38GdnCache.init(allocator, dims.conv_kernel, (2 * dims.key_heads + dims.value_heads) * dims.head_dim, dims.value_heads, dims.head_dim);
    defer cache.deinit();

    // Dirty the cache so "unmodified" is a non-trivial assertion.
    {
        const x0 = try ops.slice(ctx, x, &[_]i32{ 0, 0, 0 }, &[_]i32{ 1, 1, hidden }, &[_]i32{ 1, 1, 1 });
        defer x0.deinit();
        const x0f = try ops.reshape(ctx, x0, &[_]i32{ 1, hidden });
        defer x0f.deinit();
        const o0 = try g.forward(x0f, &cache);
        defer o0.deinit();
        try o0.eval();
        try cache.conv_state.eval();
        try cache.ssm_state.eval();
    }
    const conv_before = try cache.conv_state.dataSlice(f32);
    const ssm_before = try cache.ssm_state.dataSlice(f32);

    var res = try g.prefillVerifyTree(allocator, x, &parents, &cache);
    defer res.deinit();
    try res.out.eval();
    try res.x_copy.eval();

    // Cache untouched by the tree verify.
    try std.testing.expectEqualSlices(f32, conv_before, try cache.conv_state.dataSlice(f32));
    try std.testing.expectEqualSlices(f32, ssm_before, try cache.ssm_state.dataSlice(f32));
    // x_copy is a verbatim copy of the input.
    try std.testing.expectEqualSlices(f32, buf, try res.x_copy.dataSlice(f32));

    const tree_out = try res.out.dataSlice(f32);
    const h: usize = @intCast(hidden);

    // Reference: for each node, an independent chain prefillVerify over its
    // root-to-node path, starting from an identically dirtied cache. The
    // tree output row for that node must equal the chain's last row.
    const paths = [_][2]i32{ .{ 0, 0 }, .{ 0, 1 }, .{ 0, 2 } };
    for (paths, 0..) |path, node| {
        var g_ref = try makeTestModule(allocator, ctx, dims);
        defer g_ref.deinit();
        var cache_ref = try Qwen38GdnCache.init(allocator, dims.conv_kernel, (2 * dims.key_heads + dims.value_heads) * dims.head_dim, dims.value_heads, dims.head_dim);
        defer cache_ref.deinit();
        {
            const x0 = try ops.slice(ctx, x, &[_]i32{ 0, 0, 0 }, &[_]i32{ 1, 1, hidden }, &[_]i32{ 1, 1, 1 });
            defer x0.deinit();
            const x0f = try ops.reshape(ctx, x0, &[_]i32{ 1, hidden });
            defer x0f.deinit();
            const o0 = try g_ref.forward(x0f, &cache_ref);
            defer o0.deinit();
            try o0.eval();
        }
        var x_path: Array = undefined;
        if (path[0] == path[1]) {
            x_path = try ops.slice(ctx, x, &[_]i32{ 0, path[0], 0 }, &[_]i32{ 1, path[0] + 1, hidden }, &[_]i32{ 1, 1, 1 });
        } else {
            const r0 = try ops.slice(ctx, x, &[_]i32{ 0, path[0], 0 }, &[_]i32{ 1, path[0] + 1, hidden }, &[_]i32{ 1, 1, 1 });
            defer r0.deinit();
            const r1 = try ops.slice(ctx, x, &[_]i32{ 0, path[1], 0 }, &[_]i32{ 1, path[1] + 1, hidden }, &[_]i32{ 1, 1, 1 });
            defer r1.deinit();
            x_path = try shape_mod.concatenateAxis(ctx, &[_]Array{ r0, r1 }, 1);
        }
        defer x_path.deinit();
        var res_ref = try g_ref.prefillVerify(allocator, x_path, &cache_ref);
        defer res_ref.deinit(allocator);
        try res_ref.out.eval();
        const ref_out = try res_ref.out.dataSlice(f32);
        const L: usize = @intCast(x_path.shape()[1]);
        const exp_row = ref_out[(L - 1) * h .. L * h];
        const got_row = tree_out[node * h .. (node + 1) * h];
        for (exp_row, got_row) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-4);
    }
}

test "Qwen38GDN.commitChain: batched tree commit matches per-node eager replay" {
    c.initErrorHandler();
    const allocator = std.testing.allocator;
    const ctx = EagerContext.init(allocator);

    const dims = TestDims{};
    const hidden: i32 = @intCast(dims.hidden);
    // Tree with 5 nodes: 0 -> {1, 2}, 1 -> {3, 4}; commit path [0, 1, 3].
    const N: i32 = 5;
    const buf = try allocator.alloc(f32, @intCast(N * hidden));
    defer allocator.free(buf);
    testFill(buf);
    const x = try Array.fromData(allocator, f32, buf, &[_]i32{ 1, N, hidden });
    defer x.deinit();

    var g = try makeTestModule(allocator, ctx, dims);
    defer g.deinit();
    const qkv_dim: usize = (2 * dims.key_heads + dims.value_heads) * dims.head_dim;

    // Two identically dirtied caches (one warmup token).
    var cache_eager = try Qwen38GdnCache.init(allocator, dims.conv_kernel, qkv_dim, dims.value_heads, dims.head_dim);
    defer cache_eager.deinit();
    var cache_batched = try Qwen38GdnCache.init(allocator, dims.conv_kernel, qkv_dim, dims.value_heads, dims.head_dim);
    defer cache_batched.deinit();
    for ([_]*Qwen38GdnCache{ &cache_eager, &cache_batched }) |cache| {
        const x0 = try ops.slice(ctx, x, &[_]i32{ 0, 0, 0 }, &[_]i32{ 1, 1, hidden }, &[_]i32{ 1, 1, 1 });
        defer x0.deinit();
        const x0f = try ops.reshape(ctx, x0, &[_]i32{ 1, hidden });
        defer x0f.deinit();
        const o0 = try g.forward(x0f, cache);
        defer o0.deinit();
        try o0.eval();
        try cache.conv_state.eval();
        try cache.ssm_state.eval();
    }

    // Stage-A reference: per-node eager replay of path rows [0, 1, 3].
    for ([_]i32{ 0, 1, 3 }) |ri| {
        const r5 = try ops.slice(ctx, x, &[_]i32{ 0, ri, 0 }, &[_]i32{ 1, ri + 1, hidden }, &[_]i32{ 1, 1, 1 });
        defer r5.deinit();
        const flat = try ops.reshape(ctx, r5, &[_]i32{ 1, hidden });
        defer flat.deinit();
        const out = try g.forward(flat, &cache_eager);
        defer out.deinit();
        try out.eval();
    }
    try cache_eager.conv_state.eval();
    try cache_eager.ssm_state.eval();

    // Batched: gather rows [0, 1, 3] and commit the whole chain in one pass.
    const idx = try Array.fromData(allocator, i32, &[_]i32{ 0, 1, 3 }, &[_]i32{3});
    defer idx.deinit();
    const path_rows = try shape_mod.takeAxis(ctx, x, idx, 1);
    defer path_rows.deinit();
    try g.commitChain(allocator, path_rows, &cache_batched);

    const conv_e = try cache_eager.conv_state.dataSlice(f32);
    const conv_b = try cache_batched.conv_state.dataSlice(f32);
    try std.testing.expectEqual(conv_e.len, conv_b.len);
    for (conv_e, conv_b) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-4);
    const ssm_e = try cache_eager.ssm_state.dataSlice(f32);
    const ssm_b = try cache_batched.ssm_state.dataSlice(f32);
    try std.testing.expectEqual(ssm_e.len, ssm_b.len);
    for (ssm_e, ssm_b) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-4);

    // The committed cache must keep decoding identically.
    const xe = try ops.slice(ctx, x, &[_]i32{ 0, 4, 0 }, &[_]i32{ 1, 5, hidden }, &[_]i32{ 1, 1, 1 });
    defer xe.deinit();
    const xef = try ops.reshape(ctx, xe, &[_]i32{ 1, hidden });
    defer xef.deinit();
    const oe = try g.forward(xef, &cache_eager);
    defer oe.deinit();
    const ob = try g.forward(xef, &cache_batched);
    defer ob.deinit();
    try oe.eval();
    try ob.eval();
    const oe_s = try oe.dataSlice(f32);
    const ob_s = try ob.dataSlice(f32);
    for (oe_s, ob_s) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-4);
}

test "Qwen38GDN.prefillVerify fused: s_all commit matches prefix prefill" {
    c.initErrorHandler();
    const allocator = std.testing.allocator;
    const ctx = EagerContext.init(allocator);

    // head_dim 32 → the fused retain kernel is eligible (D % 32 == 0).
    const dims = TestDims{ .hidden = 8, .key_heads = 1, .value_heads = 2, .head_dim = 32, .conv_kernel = 4 };
    const hidden: i32 = @intCast(dims.hidden);
    const L: i32 = 5;

    const buf = try allocator.alloc(f32, @intCast(L * hidden));
    defer allocator.free(buf);
    for (buf, 0..) |*v, i| {
        v.* = @as(f32, @floatFromInt(@mod(@as(i64, @intCast(i)) * 13 + 5, 11) - 5)) * 0.1;
    }
    const x = try Array.fromData(allocator, f32, buf, &[_]i32{ 1, L, hidden });
    defer x.deinit();

    var g = try makeTestModule(allocator, ctx, dims);
    defer g.deinit();
    var cache = try Qwen38GdnCache.init(allocator, dims.conv_kernel, (2 * dims.key_heads + dims.value_heads) * dims.head_dim, dims.value_heads, dims.head_dim);
    defer cache.deinit();

    var res = try g.prefillVerify(allocator, x, &cache);
    defer res.deinit(allocator);
    // Fused path taken: per-position states live in one [L, HV, D, D] buffer.
    try std.testing.expect(res.s_all != null);
    try std.testing.expectEqual(@as(usize, 0), res.ssm_states.len);
    try res.out.eval();

    // Output matches the plain prefill path.
    var g_ref = try makeTestModule(allocator, ctx, dims);
    defer g_ref.deinit();
    var cache_ref = try Qwen38GdnCache.init(allocator, dims.conv_kernel, (2 * dims.key_heads + dims.value_heads) * dims.head_dim, dims.value_heads, dims.head_dim);
    defer cache_ref.deinit();
    const out_ref = try g_ref.prefill(allocator, x, &cache_ref, true);
    defer out_ref.deinit();
    try out_ref.eval();
    {
        const got = try res.out.dataSlice(f32);
        const exp = try out_ref.dataSlice(f32);
        try std.testing.expectEqual(exp.len, got.len);
        for (exp, got) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-5);
    }

    // Commit position 2 (accept 3 tokens) then decode token 4 — must match a
    // fresh prefix-prefill(3) + forward.
    Qwen38GDN.commitVerifyStates(ctx, &cache, &res, allocator, 2);
    try std.testing.expect(res.s_all == null);

    const x_next = try ops.slice(ctx, x, &[_]i32{ 0, 3, 0 }, &[_]i32{ 1, 4, hidden }, &[_]i32{ 1, 1, 1 });
    defer x_next.deinit();
    const x_flat = try ops.reshape(ctx, x_next, &[_]i32{ 1, hidden });
    defer x_flat.deinit();

    var g3 = try makeTestModule(allocator, ctx, dims);
    defer g3.deinit();
    var cache3 = try Qwen38GdnCache.init(allocator, dims.conv_kernel, (2 * dims.key_heads + dims.value_heads) * dims.head_dim, dims.value_heads, dims.head_dim);
    defer cache3.deinit();
    const x_pre3 = try ops.slice(ctx, x, &[_]i32{ 0, 0, 0 }, &[_]i32{ 1, 3, hidden }, &[_]i32{ 1, 1, 1 });
    defer x_pre3.deinit();
    const out_pre3 = try g3.prefill(allocator, x_pre3, &cache3, true);
    defer out_pre3.deinit();
    try out_pre3.eval();

    const out_commit = try g.forward(x_flat, &cache);
    defer out_commit.deinit();
    const out_ref3 = try g3.forward(x_flat, &cache3);
    defer out_ref3.deinit();
    try out_commit.eval();
    try out_ref3.eval();
    const got2 = try out_commit.dataSlice(f32);
    const exp2 = try out_ref3.dataSlice(f32);
    for (exp2, got2) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-5);
}

test "Qwen38GDN.prefill: per-token loop equivalence" {
    c.initErrorHandler();
    const allocator = std.testing.allocator;
    const stream = c.c.mlx_default_gpu_stream_new();
    defer _ = c.c.mlx_stream_free(stream);
    const ctx = EagerContext.initWithStream(allocator, .{ .inner = stream });

    const dims = TestDims{};
    const hidden: i32 = @intCast(dims.hidden);

    for ([_]i32{ 3, 64 }) |L| {
        var g = try makeTestModule(allocator, ctx, dims);
        defer g.deinit();
        var cache = try Qwen38GdnCache.init(allocator, dims.conv_kernel, (2 * dims.key_heads + dims.value_heads) * dims.head_dim, dims.value_heads, dims.head_dim);
        defer cache.deinit();

        const n: usize = @intCast(L * hidden);
        const buf = try allocator.alloc(f32, n);
        defer allocator.free(buf);
        for (buf, 0..) |*v, i| {
            v.* = @as(f32, @floatFromInt(@mod(@as(i64, @intCast(i)) * 13 + 5, 11) - 5)) * 0.1;
        }
        const x = try Array.fromData(allocator, f32, buf, &[_]i32{ 1, L, hidden });
        defer x.deinit();

        const out = try g.prefill(allocator, x, &cache, true);
        defer out.deinit();
        const oshape = out.shape();
        try std.testing.expectEqual(@as(i32, 1), oshape[0]);
        try std.testing.expectEqual(L, oshape[1]);
        try std.testing.expectEqual(hidden, oshape[2]);
        try out.eval();

        var g_ref = try makeTestModule(allocator, ctx, dims);
        defer g_ref.deinit();
        var cache_ref = try Qwen38GdnCache.init(allocator, dims.conv_kernel, (2 * dims.key_heads + dims.value_heads) * dims.head_dim, dims.value_heads, dims.head_dim);
        defer cache_ref.deinit();

        const ref_buf = try allocator.alloc(f32, n);
        defer allocator.free(ref_buf);
        var t: i32 = 0;
        while (t < L) : (t += 1) {
            const x_t = try ops.slice(ctx, x, &[_]i32{ 0, t, 0 }, &[_]i32{ 1, t + 1, hidden }, &[_]i32{ 1, 1, 1 });
            defer x_t.deinit();
            const x_flat = try ops.reshape(ctx, x_t, &[_]i32{ 1, hidden });
            defer x_flat.deinit();
            const out_t = try g_ref.forward(x_flat, &cache_ref);
            defer out_t.deinit();
            try out_t.eval();
            const row = try out_t.dataSlice(f32);
            @memcpy(ref_buf[@intCast(t * hidden)..@intCast((t + 1) * hidden)], row);
        }
        const got = try out.dataSlice(f32);
        for (ref_buf, got) |e, o| {
            try std.testing.expectApproxEqAbs(e, o, 1e-5);
        }
        // Final states must match too (they seed the decode that follows).
        try cache.conv_state.eval();
        try cache_ref.conv_state.eval();
        const got_conv = try cache.conv_state.dataSlice(f32);
        const exp_conv = try cache_ref.conv_state.dataSlice(f32);
        try std.testing.expectEqual(exp_conv.len, got_conv.len);
        for (exp_conv, got_conv) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-5);
        try cache.ssm_state.eval();
        try cache_ref.ssm_state.eval();
        const got_ssm = try cache.ssm_state.dataSlice(f32);
        const exp_ssm = try cache_ref.ssm_state.dataSlice(f32);
        try std.testing.expectEqual(exp_ssm.len, got_ssm.len);
        for (exp_ssm, got_ssm) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-5);
    }
}

test "Qwen38GDN.step: compiled closure matches eager forward" {
    c.initErrorHandler();
    const allocator = std.testing.allocator;
    const ctx = EagerContext.init(allocator);

    const dims = TestDims{};
    const qkv_dim = (2 * dims.key_heads + dims.value_heads) * dims.head_dim;

    var g = try makeTestModule(allocator, ctx, dims);
    defer g.deinit();
    var cache_eager = try Qwen38GdnCache.init(allocator, dims.conv_kernel, qkv_dim, dims.value_heads, dims.head_dim);
    defer cache_eager.deinit();
    var cache_comp = try Qwen38GdnCache.init(allocator, dims.conv_kernel, qkv_dim, dims.value_heads, dims.head_dim);
    defer cache_comp.deinit();

    const x = try makeTestInput(allocator);
    defer x.deinit();

    // Eager reference.
    const out_eager = try g.forward(x, &cache_eager);
    defer out_eager.deinit();
    try out_eager.eval();
    try cache_eager.conv_state.eval();
    try cache_eager.ssm_state.eval();

    // Compiled step (plain closure — the toy module is unquantized). First
    // apply traces; second apply must reuse the trace (no recompile) and
    // stay correct, which the state-advance assertions below also cover.
    const cc = try compiledStep(allocator, false);
    defer cc.deinit();

    var t: usize = 0;
    while (t < 2) : (t += 1) {
        const inputs = [_]Array{
            x,             cache_comp.conv_state, cache_comp.ssm_state,
            g.in_proj_qkv, g.conv1d_t,            g.in_proj_a,
            g.in_proj_b,   g.in_proj_z,           g.A_log,
            g.dt_bias,     g.norm_w,              g.out_proj,
            g.q_norm_w,    g.k_norm_w,            g.qk_idx,
        };
        const outs = try cc.apply(&inputs, allocator);
        try std.testing.expectEqual(@as(usize, 3), outs.len);
        cache_comp.conv_state.deinit();
        cache_comp.conv_state = outs[1];
        cache_comp.ssm_state.deinit();
        cache_comp.ssm_state = outs[2];
        const out_comp = outs[0];
        allocator.free(outs);
        defer out_comp.deinit();
        try out_comp.eval();
        try cache_comp.conv_state.eval();
        try cache_comp.ssm_state.eval();

        if (t == 0) {
            const got_out = try out_comp.dataSlice(f32);
            const exp_out = try out_eager.dataSlice(f32);
            try std.testing.expectEqual(exp_out.len, got_out.len);
            for (exp_out, got_out) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-5);
            const got_conv = try cache_comp.conv_state.dataSlice(f32);
            const exp_conv = try cache_eager.conv_state.dataSlice(f32);
            try std.testing.expectEqual(exp_conv.len, got_conv.len);
            for (exp_conv, got_conv) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-5);
            const got_ssm = try cache_comp.ssm_state.dataSlice(f32);
            const exp_ssm = try cache_eager.ssm_state.dataSlice(f32);
            try std.testing.expectEqual(exp_ssm.len, got_ssm.len);
            for (exp_ssm, got_ssm) |e, o| try std.testing.expectApproxEqAbs(e, o, 1e-5);
        } else {
            // Second token: state must keep advancing (nonzero delta vs
            // token 1's output would need the eager run too — simply check
            // the state is still finite and the run did not retrace-crash).
            const ssm_abs = try ops.abs(ctx, cache_comp.ssm_state);
            defer ssm_abs.deinit();
            const ssm_max = try reduce_mod.max(ctx, ssm_abs, false);
            defer ssm_max.deinit();
            try ssm_max.eval();
            try std.testing.expect(try ssm_max.item(f32) > 0.0);
        }
    }
}

test "convAccumSeqFused matches the eager taps + silu" {
    // Gate for the fused conv: the delta-rule recurrence downstream is
    // sensitive to conv rounding, and HANDOFF records an FMA rewrite that
    // passed smoke yet cost 10.6% and broke Paris. So compare the fused
    // kernel against the eager form it replaces, element by element.
    const allocator = std.testing.allocator;
    c.initErrorHandler();
    const ctx = EagerContext.init(allocator);

    const K: i32 = 4;
    const QKV: i32 = 256;
    for ([_]i32{ 3, 8, 37, 64 }) |L| {
        const x_f32 = try makeTestWeight(allocator, &[_]i32{ L, QKV });
        defer x_f32.deinit();
        // The kernel reads x in bf16 (widening is exact); the eager
        // reference consumes the same values via an explicit widening.
        const x = try ops.astype(ctx, x_f32, .bfloat16);
        defer x.deinit();
        const x_widen = try ops.astype(ctx, x, .float32);
        defer x_widen.deinit();
        const cs = try makeTestWeight(allocator, &[_]i32{ K - 1, QKV });
        defer cs.deinit();
        const w = try makeTestWeight(allocator, &[_]i32{ K, QKV });
        defer w.deinit();

        const fused = (try convAccumSeqFused(ctx, w, cs, x, L, QKV, K)) orelse {
            // Kernel unavailable on this machine: nothing to compare.
            return error.SkipZigTest;
        };
        defer fused.deinit();

        const window = try shape_mod.concatenateAxis(ctx, &[_]Array{ cs, x_widen }, 0);
        defer window.deinit();
        const acc = try convAccumSeq(ctx, w, window, L, QKV);
        defer acc.deinit();
        const want = try activations.silu(ctx, acc);
        defer want.deinit();

        const d = try ops.subtract(ctx, fused, want);
        defer d.deinit();
        const ad = try ops.abs(ctx, d);
        defer ad.deinit();
        const mx = try ops.max(ctx, ad);
        defer mx.deinit();
        try mx.eval();
        const worst = (try mx.dataSlice(f32))[0];
        if (!(worst <= 1e-5)) {
            std.debug.print("convAccumSeqFused mismatch at L={d}: max abs diff {e}\n", .{ L, worst });
            return error.TestUnexpectedResult;
        }
    }
}

test "prefill fused conv path produces the same new conv state" {
    // The fused path slices the new conv state from the projection output
    // instead of the concatenated window. Those must be the same rows:
    // window[L .. L+K-1) == qkv[L-(K-1) .. L) whenever L >= K-1. An off-by-one
    // here would silently corrupt the next chunk's conv context.
    const allocator = std.testing.allocator;
    c.initErrorHandler();
    const ctx = EagerContext.init(allocator);

    const K: i32 = 4;
    const QKV: i32 = 32;
    const L: i32 = 16;
    const x = try makeTestWeight(allocator, &[_]i32{ L, QKV });
    defer x.deinit();
    const cs = try makeTestWeight(allocator, &[_]i32{ K - 1, QKV });
    defer cs.deinit();

    const window = try shape_mod.concatenateAxis(ctx, &[_]Array{ cs, x }, 0);
    defer window.deinit();
    const from_window = try ops.slice(ctx, window, &[_]i32{ L, 0 }, &[_]i32{ L + K - 1, QKV }, &[_]i32{ 1, 1 });
    defer from_window.deinit();
    const from_x = try ops.slice(ctx, x, &[_]i32{ L - (K - 1), 0 }, &[_]i32{ L, QKV }, &[_]i32{ 1, 1 });
    defer from_x.deinit();

    const d = try ops.subtract(ctx, from_window, from_x);
    defer d.deinit();
    const ad = try ops.abs(ctx, d);
    defer ad.deinit();
    const mx = try ops.max(ctx, ad);
    defer mx.deinit();
    try mx.eval();
    try std.testing.expectEqual(@as(f32, 0.0), (try mx.dataSlice(f32))[0]);
}

test "verifyTailFused matches the eager out-gate norm + silu gate" {
    // The serving verify regime: y f32, z f32, norm_w f32 — every rounding
    // in the fused kernel is an identity, so the only tolerated drift vs the
    // eager chain is reduction/transcendental ulps, well under 1e-5.
    const allocator = std.testing.allocator;
    c.initErrorHandler();
    const ctx = EagerContext.init(allocator);

    const HV: i32 = 4;
    const D: i32 = 128;
    const eps: f32 = 1e-6;
    // Serving verify is y f32, z bf16, norm_w bf16 (T=f32); the all-f32 combo
    // covers the storage-exact load paths too.
    for ([_]bool{ false, true }) |bf16_zw| {
        for ([_]i32{ 1, 4, 8, 16 }) |L| {
            const y = try makeTestWeight(allocator, &[_]i32{ L, HV, D });
            defer y.deinit();
            const z_f32 = try makeTestWeight(allocator, &[_]i32{ 1, L, HV * D });
            defer z_f32.deinit();
            const w_f32 = try makeTestWeight(allocator, &[_]i32{D});
            defer w_f32.deinit();
            var z = z_f32;
            var norm_w = w_f32;
            if (bf16_zw) {
                z = try ops.astype(ctx, z_f32, .bfloat16);
                norm_w = try ops.astype(ctx, w_f32, .bfloat16);
            }
            defer if (bf16_zw) {
                z.deinit();
                norm_w.deinit();
            };

            const fused = (try testVerifyTailFused(ctx, y, z, norm_w, eps, L, HV, D, .float32, .float32)) orelse
                return error.SkipZigTest;
            defer fused.deinit();

            const y_normed = try fast_mod.rmsNorm(ctx, y, norm_w, eps);
            defer y_normed.deinit();
            const y_normed_f32 = try ops.astype(ctx, y_normed, .float32);
            defer y_normed_f32.deinit();
            const z_resh = try ops.reshape(ctx, z, &[_]i32{ L, HV, D });
            defer z_resh.deinit();
            const z_f32b = try ops.astype(ctx, z_resh, .float32);
            defer z_f32b.deinit();
            const z_act = try activations.silu(ctx, z_f32b);
            defer z_act.deinit();
            const want_flat = try ops.multiply(ctx, z_act, y_normed_f32);
            defer want_flat.deinit();
            const want = try ops.reshape(ctx, want_flat, &[_]i32{ L * HV, D });
            defer want.deinit();

            const d = try ops.subtract(ctx, fused, want);
            defer d.deinit();
            const ad = try ops.abs(ctx, d);
            defer ad.deinit();
            const mx = try ops.max(ctx, ad);
            defer mx.deinit();
            try mx.eval();
            const worst = (try mx.dataSlice(f32))[0];
            if (!(worst <= 1e-5)) {
                std.debug.print("verifyTailFused mismatch at L={d} bf16_zw={}: max abs diff {e}\n", .{ L, bf16_zw, worst });
                return error.TestUnexpectedResult;
            }

            // bf16 output (the armed verify regime): the kernel's f32 gate
            // rounds to bf16 exactly like an astype of the eager result.
            const fused_b = (try testVerifyTailFused(ctx, y, z, norm_w, eps, L, HV, D, .float32, .bfloat16)).?;
            defer fused_b.deinit();
            const want_b = try ops.astype(ctx, want, .bfloat16);
            defer want_b.deinit();
            const db = try ops.subtract(ctx, try ops.astype(ctx, fused_b, .float32), try ops.astype(ctx, want_b, .float32));
            defer db.deinit();
            const adb = try ops.abs(ctx, db);
            defer adb.deinit();
            const mxb = try ops.max(ctx, adb);
            defer mxb.deinit();
            try mxb.eval();
            const worst_b = (try mxb.dataSlice(f32))[0];
            if (!(worst_b <= 2e-4)) { // one bf16 ulp at these magnitudes
                std.debug.print("verifyTailFused bf16-out mismatch at L={d} bf16_zw={}: max abs diff {e}\n", .{ L, bf16_zw, worst_b });
                return error.TestUnexpectedResult;
            }
        }
    }
}
