// GPU FFN time for the ANE split estimate: gate/up/SwiGLU/down with 4-bit
// affine weights over the first `n` intermediate channels.
const std = @import("std");
const c = @import("mlx").c;
const ops = @import("mlx").ops;
const random = @import("mlx").random;
const quantize_mod = @import("mlx").quantize;
const activations = @import("mlx").activations;
const Array = @import("mlx").array.Array;
const EagerContext = ops.EagerContext;

const hidden: i32 = 5120;

fn elapsedMs(start: u64) f64 {
    const ns = (std.c.mach_absolute_time() - start) * 125 / 3;
    return @as(f64, @floatFromInt(ns)) / 1e6;
}

fn quantized(ctx: EagerContext, rows: i32, cols: i32) !quantize_mod.QuantizedWeight {
    const w = try random.normal(ctx, &[_]i32{ rows, cols }, .bfloat16, 0.0, 0.02, null);
    defer w.deinit();
    const q = try quantize_mod.quantize(ctx, w, .{ .bits = 4, .group_size = 64, .mode = .affine });
    try q.data.eval();
    try q.scales.eval();
    try q.biases.eval();
    return q;
}

fn ffnOnce(ctx: EagerContext, x: Array, g: quantize_mod.QuantizedWeight, u: quantize_mod.QuantizedWeight, d: quantize_mod.QuantizedWeight) !f64 {
    const t = std.c.mach_absolute_time();
    const gate = try quantize_mod.quantizedMatmul(ctx, x, g, true);
    defer gate.deinit();
    const up = try quantize_mod.quantizedMatmul(ctx, x, u, true);
    defer up.deinit();
    const act = try activations.silu(ctx, gate);
    defer act.deinit();
    const h = try ops.multiply(ctx, act, up);
    defer h.deinit();
    const y = try quantize_mod.quantizedMatmul(ctx, h, d, true);
    defer y.deinit();
    try y.eval();
    return elapsedMs(t);
}

pub fn main(init: std.process.Init) !void {
    const allocator = std.heap.c_allocator;
    c.initErrorHandler();
    const ctx = EagerContext.initWithStream(allocator, .{ .inner = c.c.mlx_default_gpu_stream_new() });
    // `loop CHANNELS ITERS`: print every iteration, to measure overlap with ANE.
    const args = try init.minimal.args.toSlice(allocator);
    // `mixer ITERS`: GDN projection qmms (qkv, z, out) over a 1024-row half chunk.
    if (args.len == 3 and std.mem.eql(u8, args[1], "mixer")) {
        const iters = try std.fmt.parseInt(usize, args[2], 10);
        const qkv = try quantized(ctx, 10240, hidden);
        const z = try quantized(ctx, 6144, hidden);
        const out = try quantized(ctx, hidden, 6144);
        const x = try random.normal(ctx, &[_]i32{ 1024, hidden }, .bfloat16, 0.0, 0.5, null);
        try x.eval();
        const v = try random.normal(ctx, &[_]i32{ 1024, 6144 }, .bfloat16, 0.0, 0.5, null);
        try v.eval();
        for (0..iters) |i| {
            const t = std.c.mach_absolute_time();
            const a = try quantize_mod.quantizedMatmul(ctx, x, qkv, true);
            defer a.deinit();
            const b = try quantize_mod.quantizedMatmul(ctx, x, z, true);
            defer b.deinit();
            const o = try quantize_mod.quantizedMatmul(ctx, v, out, true);
            defer o.deinit();
            try a.eval();
            try b.eval();
            try o.eval();
            const ms = elapsedMs(t);
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(std.c.CLOCK.REALTIME, &ts);
            std.debug.print("GPU_LOOP i={d} t={d}.{d:0>3} ms={d:.3}\n", .{ i, ts.sec, @as(u64, @intCast(@divTrunc(ts.nsec, 1_000_000))), ms });
        }
        return;
    }
    if (args.len == 4 and std.mem.eql(u8, args[1], "loop")) {
        const n = try std.fmt.parseInt(i32, args[2], 10);
        const iters = try std.fmt.parseInt(usize, args[3], 10);
        const g = try quantized(ctx, n, hidden);
        const u = try quantized(ctx, n, hidden);
        const d = try quantized(ctx, hidden, n);
        const x = try random.normal(ctx, &[_]i32{ 2048, hidden }, .bfloat16, 0.0, 0.5, null);
        try x.eval();
        for (0..iters) |i| {
            const ms = try ffnOnce(ctx, x, g, u, d);
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(std.c.CLOCK.REALTIME, &ts);
            std.debug.print("GPU_LOOP i={d} t={d}.{d:0>3} ms={d:.3}\n", .{ i, ts.sec, @as(u64, @intCast(@divTrunc(ts.nsec, 1_000_000))), ms });
        }
        return;
    }
    const widths = [_]i32{ 17408, 8704, 6656, 4608, 4352 };
    const rows_list = [_]i32{ 1024, 2048 };
    for (widths) |n| {
        const g = try quantized(ctx, n, hidden);
        const u = try quantized(ctx, n, hidden);
        const d = try quantized(ctx, hidden, n);
        for (rows_list) |m| {
            const x = try random.normal(ctx, &[_]i32{ m, hidden }, .bfloat16, 0.0, 0.5, null);
            defer x.deinit();
            try x.eval();
            for (0..5) |_| _ = try ffnOnce(ctx, x, g, u, d);
            var samples: [30]f64 = undefined;
            for (&samples) |*s| s.* = try ffnOnce(ctx, x, g, u, d);
            std.mem.sort(f64, &samples, {}, std.sort.asc(f64));
            std.debug.print("FFN_GPU rows={d} channels={d} median_ms={d:.3} p10={d:.3} p90={d:.3}\n", .{ m, n, samples[15], samples[3], samples[27] });
        }
        for ([_]quantize_mod.QuantizedWeight{ g, u, d }) |q| {
            q.data.deinit();
            q.scales.deinit();
            q.biases.deinit();
        }
    }
}
