//! Targeted M=8 draft-side gdn_qkv production-routing benchmark.

// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

const std = @import("std");
const c = @import("mlx").c;
const array_mod = @import("mlx").array;
const ops = @import("mlx").ops;
const random = @import("mlx").random;
const quantize_mod = @import("mlx").quantize;
const eval_mod = @import("mlx").eval;
const verify_qmm = @import("dmlx_internal").models.verify_qmm;

const Array = array_mod.Array;
const EagerContext = ops.EagerContext;

fn elapsedMs(start: u64) f64 {
    const ns = (std.c.mach_absolute_time() - start) * 125 / 3;
    return @as(f64, @floatFromInt(ns)) / 1e6;
}

fn stockCall(ctx: EagerContext, x: Array, qw: quantize_mod.QuantizedWeight) !Array {
    return quantize_mod.quantizedMatmul(ctx, x, qw, true);
}

fn routedCall(ctx: EagerContext, x: Array, qw: quantize_mod.QuantizedWeight) !Array {
    return (try verify_qmm.maybeQmm(ctx, x, qw)) orelse error.NotRouted;
}

fn timeCalls(reps: usize, pending: *std.ArrayList(Array), allocator: std.mem.Allocator, ctx: EagerContext, x: Array, qw: quantize_mod.QuantizedWeight) !f64 {
    pending.clearRetainingCapacity();
    for (0..reps) |_| try pending.append(allocator, try routedCall(ctx, x, qw));
    const started = std.c.mach_absolute_time();
    try eval_mod.asyncEval(allocator, pending.items);
    try pending.items[pending.items.len - 1].eval();
    const elapsed = elapsedMs(started) / @as(f64, @floatFromInt(reps));
    for (pending.items) |y| y.deinit();
    pending.clearRetainingCapacity();
    return elapsed;
}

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

pub fn main() !void {
    const allocator = std.heap.c_allocator;
    c.initErrorHandler();
    const stream = c.c.mlx_default_gpu_stream_new();
    const ctx = EagerContext.initWithStream(allocator, .{ .inner = stream });
    verify_qmm.arm();
    defer verify_qmm.disarm();
    if (!verify_qmm.isArmed()) return error.ArmFailed;

    const n = 10240;
    const k = 5120;
    const w = try random.normal(ctx, &[_]i32{ n, k }, .bfloat16, 0.0, 0.02, null);
    defer w.deinit();
    try w.eval();
    const qw = try quantize_mod.quantize(ctx, w, .{ .group_size = 64, .bits = 4 });
    defer qw.deinit(allocator);
    const x = try random.normal(ctx, &[_]i32{ 8, k }, .bfloat16, 0.0, 0.02, null);
    defer x.deinit();
    try x.eval();
    {
        const warm = try routedCall(ctx, x, qw);
        defer warm.deinit();
        try warm.eval();
    }

    var pending = std.ArrayList(Array).empty;
    defer pending.deinit(allocator);
    var timings: [5]f64 = undefined;
    for (&timings) |*timing| timing.* = try timeCalls(50, &pending, allocator, ctx, x, qw);
    for (1..timings.len) |i| {
        const value = timings[i];
        var j = i;
        while (j > 0 and timings[j - 1] > value) : (j -= 1) timings[j] = timings[j - 1];
        timings[j] = value;
    }
    const stock = try stockCall(ctx, x, qw);
    defer stock.deinit();
    const routed = try routedCall(ctx, x, qw);
    defer routed.deinit();
    const rd = try relDiff(ctx, stock, routed);

    const ct = if (std.c.getenv("DMLX_VERIFY_QMM_SG8_CT")) |v| std.fmt.parseInt(i32, std.mem.span(v), 10) catch 2 else 2;
    const nsg = if (std.c.getenv("DMLX_VERIFY_QMM_SG8_NSG")) |v| std.fmt.parseInt(i32, std.mem.span(v), 10) catch 8 else 8;
    std.debug.print("{{\"shape\":\"m8-k5120-n10240\",\"ct\":{d},\"nsg\":{d},\"median_ms\":{d:.6},\"rel_diff\":{e:.2}}}\n", .{ ct, nsg, timings[2], rd });
}
