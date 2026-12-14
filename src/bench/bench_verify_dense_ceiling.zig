//! Dense-matmul bandwidth ceiling at the MTP verify shapes, M=8.
//!
//! The production verify round spends ~75 ms in 4-bit qmm at an effective
//! ~176 GB/s (bench-verify-sg8, CT=2/NSG=8 best of the CT/NSG scan). M4 Pro
//! peak is ~273 GB/s. This bench measures what a DENSE bf16 matmul — no
//! dequant work, same weight bytes x2 — achieves at the same shapes in the
//! same pipelined harness, to separate "kernel is far from its byte bound"
//! (headroom exists, tune the sg8 kernel) from "the memory system limits
//! small-M matmuls" (headroom is dead at these shapes).
//!
//! Also times the production routed 4-bit path in the same binary for a
//! same-run comparison, and prints the byte-bound ideal: a 4-bit kernel
//! running AT dense GB/s would take dense_ms * (0.53/2).
//!
//! Run: zig build run-bench-verify-dense -Doptimize=ReleaseFast
//!
//! DMLX_QMM_CYCLE=N (default 24): rotate through N distinct quantized
//! weight copies in the timed loop to defeat L2 residency. The plain
//! same-weight loop keeps weights L2-hot (~355 GB/s, above the 273 GB/s
//! DRAM peak); production verify reads each weight once per round with a
//! full layer of other traffic in between, so the cycled number is the
//! honest in-situ kernel capability estimate.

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

const Shape = struct { name: []const u8, n: i32, k: i32, per_token: i32 };

// The verify-shape set of Qwen3.8-27B (same list as bench_verify_sg8.zig).
const shapes = [_]Shape{
    .{ .name = "gdn_qkv  [10240,5120]", .n = 10240, .k = 5120, .per_token = 48 },
    .{ .name = "gdn_z    [6144,5120]", .n = 6144, .k = 5120, .per_token = 48 },
    .{ .name = "gdn_out  [5120,6144]", .n = 5120, .k = 6144, .per_token = 48 },
    .{ .name = "attn_q   [12288,5120]", .n = 12288, .k = 5120, .per_token = 16 },
    .{ .name = "attn_o   [5120,6144]", .n = 5120, .k = 6144, .per_token = 16 },
    .{ .name = "attn_kv  [1024,5120]", .n = 1024, .k = 5120, .per_token = 32 },
    .{ .name = "mlp_gate [17408,5120]", .n = 17408, .k = 5120, .per_token = 64 },
    .{ .name = "mlp_up   [17408,5120]", .n = 17408, .k = 5120, .per_token = 64 },
    .{ .name = "mlp_down [5120,17408]", .n = 5120, .k = 17408, .per_token = 64 },
};

fn denseCall(ctx: EagerContext, x: Array, wt: Array) !Array {
    return ops.matmul(ctx, x, wt);
}

fn routedCall(ctx: EagerContext, x: Array, qw: quantize_mod.QuantizedWeight) !Array {
    return (try verify_qmm.maybeQmm(ctx, x, qw)) orelse error.NotRouted;
}

fn timePipelined(reps: usize, pending: *std.ArrayList(Array), allocator: std.mem.Allocator, comptime call: anytype, ctx: EagerContext, x: Array, payload: anytype) !f64 {
    pending.clearRetainingCapacity();
    for (0..reps) |_| {
        try pending.append(allocator, try call(ctx, x, payload));
    }
    const t = std.c.mach_absolute_time();
    try eval_mod.asyncEval(allocator, pending.items);
    try pending.items[pending.items.len - 1].eval();
    return elapsedMs(t) / @as(f64, @floatFromInt(reps));
}

fn timePipelinedCycle(reps: usize, pending: *std.ArrayList(Array), allocator: std.mem.Allocator, ctx: EagerContext, x: Array, qws: []const quantize_mod.QuantizedWeight) !f64 {
    pending.clearRetainingCapacity();
    for (0..reps) |i| {
        try pending.append(allocator, try routedCall(ctx, x, qws[i % qws.len]));
    }
    const t = std.c.mach_absolute_time();
    try eval_mod.asyncEval(allocator, pending.items);
    try pending.items[pending.items.len - 1].eval();
    return elapsedMs(t) / @as(f64, @floatFromInt(reps));
}

pub fn main() !void {
    const allocator = std.heap.c_allocator;
    c.initErrorHandler();
    const stream = c.c.mlx_default_gpu_stream_new();
    const ctx = EagerContext.initWithStream(allocator, .{ .inner = stream });

    verify_qmm.arm();
    if (!verify_qmm.isArmed()) return error.ArmFailed;

    const m: i32 = 8;
    const reps = 50;
    const cfg = quantize_mod.QuantConfig{ .group_size = 64, .bits = 4 };

    std.debug.print("{s:24} {s:>3} {s:>10} {s:>10} {s:>10} {s:>9} {s:>9} {s:>9}\n", .{ "shape", "M", "dense ms", "routed ms", "4bit@dense", "dense GB/s", "routed GB/s", "headroom%" });

    var pending = std.ArrayList(Array).empty;
    defer pending.deinit(allocator);
    defer for (pending.items) |y| y.deinit();

    for (shapes) |sh| {
        // [K,N] orientation so matmul consumes it contiguously (a transpose
        // view would make MLX copy the weight every call — copy-bound, not
        // a gemm ceiling).
        const w = try random.normal(ctx, &[_]i32{ sh.k, sh.n }, .bfloat16, 0.0, 0.02, null);
        defer w.deinit();
        try w.eval();
        const wt = w;
        // The 4-bit path quantizes the [N,K] orientation (its contract).
        const wnk = try ops.transpose(ctx, w);
        defer wnk.deinit();
        const qw = try quantize_mod.quantize(ctx, wnk, cfg);
        // ownership moves into qw_copies below (its defer deinits index 0 too)
        const dense_bytes = @as(f64, @floatFromInt(@as(u64, @intCast(sh.n)) * @as(u64, @intCast(sh.k)))) * 2.0;
        const q_bytes = dense_bytes * 0.28; // 4-bit packed 0.5 + scales/biases ~0.06-0.12 per elem, vs bf16 2.0

        const x = try random.normal(ctx, &[_]i32{ m, sh.k }, .bfloat16, 0.0, 0.02, null);
        defer x.deinit();
        try x.eval();

        // Warm both paths (lazy Metal compile is charged at eval).
        {
            const y1 = try denseCall(ctx, x, wt);
            defer y1.deinit();
            try y1.eval();
        }
        {
            const y2 = routedCall(ctx, x, qw) catch null;
            if (y2) |y_| {
                defer y_.deinit();
                try y_.eval();
            }
        }

        // L2-defeating copies: rotate through `copies` distinct quantized
        // weights in the timed loop. Copies differ in VALUES (same shapes),
        // so the kernel choice is identical while the cache stays cold.
        var copies: u32 = 24;
        if (std.c.getenv("DMLX_QMM_CYCLE")) |s| {
            copies = std.fmt.parseInt(u32, std.mem.span(s), 10) catch 24;
        }
        var qw_copies = std.ArrayList(quantize_mod.QuantizedWeight).empty;
        defer {
            for (qw_copies.items) |*q| q.deinit(allocator);
            qw_copies.deinit(allocator);
        }
        try qw_copies.append(allocator, qw);
        try qw.data.eval();
        try qw.scales.eval();
        if (qw.biases.shape().len > 0) try qw.biases.eval();
        var cix: u32 = 1;
        while (cix < copies) : (cix += 1) {
            const wc = try random.normal(ctx, &[_]i32{ sh.k, sh.n }, .bfloat16, 0.0, 0.02, null);
            defer wc.deinit();
            try wc.eval();
            const wnc = try ops.transpose(ctx, wc);
            defer wnc.deinit();
            const qc = try quantize_mod.quantize(ctx, wnc, cfg);
            // Materialize the packed weight+scales NOW: the timed loop must
            // measure only the qmm, not the (shared-input, dedup-unfriendly)
            // quantize graph.
            try qc.data.eval();
            try qc.scales.eval();
            if (qc.biases.shape().len > 0) try qc.biases.eval();
            try qw_copies.append(allocator, qc);
        }

        const dense_ms = try timePipelined(reps, &pending, allocator, denseCall, ctx, x, wt);
        const routed_ms = timePipelinedCycle(reps, &pending, allocator, ctx, x, qw_copies.items) catch {
            std.debug.print("{s:24} {d:>3} {d:>10.4} {s:>10}\n", .{ sh.name, m, dense_ms, "not routed" });
            continue;
        };
        // A 4-bit kernel AT dense GB/s would move ~0.28 of the dense bytes.
        const ideal4_ms = dense_ms * 0.28;
        const headroom = 100.0 * (routed_ms - ideal4_ms) / routed_ms;
        std.debug.print("{s:24} {d:>3} {d:>10.4} {d:>10.4} {d:>10.4} {d:>9.0} {d:>9.0} {d:>8.1}\n", .{
            sh.name,                      m,                         dense_ms, routed_ms, ideal4_ms,
            dense_bytes / dense_ms / 1e6, q_bytes / routed_ms / 1e6, headroom,
        });
    }
    verify_qmm.disarm();
}
