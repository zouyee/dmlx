// Engine gate for the ANE FFN split on real Qwen3.8 layer-0 weights:
// GPU (channels [0, 512)) + ANE (the rest) vs the full GPU FFN.
// Usage: test-ane-split MODEL_DIR MIL_PATH
const std = @import("std");
const c = @import("mlx").c;
const ops = @import("mlx").ops;
const quantize_mod = @import("mlx").quantize;
const activations = @import("mlx").activations;
const fast = @import("mlx").fast;
const Array = @import("mlx").array.Array;
const EagerContext = ops.EagerContext;
const q38_nv = @import("metal_infer/qwen38_verify.zig");
const ane = @import("metal_infer/ane_split.zig");

fn elapsedMs(start: u64) f64 {
    return @as(f64, @floatFromInt((std.c.mach_absolute_time() - start) * 125 / 3)) / 1e6;
}

fn get(map: c.c.mlx_map_string_to_array, name: []const u8, allocator: std.mem.Allocator) !Array {
    const z = try allocator.dupeZ(u8, name);
    defer allocator.free(z);
    var a = c.c.mlx_array_new();
    try c.check(c.c.mlx_map_string_to_array_get(&a, map, z.ptr));
    const arr = Array.fromHandle(a);
    try arr.eval();
    return arr;
}

fn qw(map: c.c.mlx_map_string_to_array, prefix: []const u8, allocator: std.mem.Allocator, out_dim: i32, in_dim: i32) !quantize_mod.QuantizedWeight {
    var buf: [128]u8 = undefined;
    const w = try get(map, try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}), allocator);
    const s = try get(map, try std.fmt.bufPrint(&buf, "{s}.scales", .{prefix}), allocator);
    const b = try get(map, try std.fmt.bufPrint(&buf, "{s}.biases", .{prefix}), allocator);
    _ = out_dim;
    _ = in_dim;
    return .{ .data = w, .scales = s, .biases = b, .config = .{ .bits = 4, .group_size = 64, .mode = .affine }, .original_shape = &.{} };
}

fn ffn(ctx: EagerContext, x: Array, g: quantize_mod.QuantizedWeight, u: quantize_mod.QuantizedWeight, d: quantize_mod.QuantizedWeight) !Array {
    const gate = try quantize_mod.quantizedMatmul(ctx, x, g, true);
    defer gate.deinit();
    const up = try quantize_mod.quantizedMatmul(ctx, x, u, true);
    defer up.deinit();
    const act = try activations.silu(ctx, gate);
    defer act.deinit();
    const h = try ops.multiply(ctx, act, up);
    defer h.deinit();
    return quantize_mod.quantizedMatmul(ctx, h, d, true);
}

fn sliceQ(ctx: EagerContext, q: quantize_mod.QuantizedWeight, rows: ?[2]i32, cols: ?[2]i32) !quantize_mod.QuantizedWeight {
    const s = struct {
        fn one(cx: EagerContext, a: Array, r: ?[2]i32, cl: ?[2]i32, div: i32) !Array {
            const sh = a.shape();
            const r0: i32 = if (r) |v| v[0] else 0;
            const r1: i32 = if (r) |v| v[1] else sh[0];
            const c0: i32 = if (cl) |v| @divExact(v[0], div) else 0;
            const c1: i32 = if (cl) |v| @divExact(v[1], div) else sh[1];
            const v = try ops.slice(cx, a, &[_]i32{ r0, c0 }, &[_]i32{ r1, c1 }, &[_]i32{ 1, 1 });
            defer v.deinit();
            const out = try @import("mlx").shape.contiguous(cx, v);
            try out.eval();
            return out;
        }
    };
    return .{
        .data = try s.one(ctx, q.data, rows, cols, 8),
        .scales = try s.one(ctx, q.scales, rows, cols, 64),
        .biases = try s.one(ctx, q.biases, rows, cols, 64),
        .config = q.config,
        .original_shape = &.{},
    };
}

pub fn main(init: std.process.Init) !void {
    const allocator = std.heap.c_allocator;
    c.initErrorHandler();
    const args = try init.minimal.args.toSlice(allocator);
    if (args.len != 3) return error.Usage;
    const ctx = EagerContext.initWithStream(allocator, .{ .inner = c.c.mlx_default_gpu_stream_new() });

    const path = try std.fmt.allocPrintSentinel(allocator, "{s}/model-00001-of-00003.safetensors", .{args[1]}, 0);
    var map = c.c.mlx_map_string_to_array_new();
    var meta = c.c.mlx_map_string_to_string_new();
    try c.check(c.c.mlx_load_safetensors(&map, &meta, path.ptr, c.c.mlx_default_cpu_stream_new()));

    const pre = "language_model.model.layers.0.";
    const g = try qw(map, pre ++ "mlp.gate_proj", allocator, 17408, 5120);
    const u = try qw(map, pre ++ "mlp.up_proj", allocator, 17408, 5120);
    const d = try qw(map, pre ++ "mlp.down_proj", allocator, 5120, 17408);
    const ln2 = try get(map, pre ++ "post_attention_layernorm.weight", allocator);
    const emb = try qw(map, "language_model.model.embed_tokens", allocator, 0, 0);

    // Real-token activations: embeddings of ids spread over the vocabulary, RMS-normed with ln2.
    const n_rows: i32 = ane.rows;
    var ids: [1024]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 2654435761) % 240000);
    const ids_arr = try Array.fromData(allocator, u32, &ids, &[_]i32{n_rows});
    const rows_w = try @import("mlx").shape.takeAxis(ctx, emb.data, ids_arr, 0);
    const rows_s = try @import("mlx").shape.takeAxis(ctx, emb.scales, ids_arr, 0);
    const rows_b = try @import("mlx").shape.takeAxis(ctx, emb.biases, ids_arr, 0);
    const e = try quantize_mod.dequantize(ctx, .{ .data = rows_w, .scales = rows_s, .biases = rows_b, .config = emb.config, .original_shape = &.{} });
    const ln_w = try ops.astype(ctx, ln2, .bfloat16);
    const x = try fast.rmsNorm(ctx, e, ln_w, 1e-6);
    const xb = try ops.astype(ctx, x, .bfloat16);
    const xc = try @import("mlx").shape.contiguous(ctx, xb);
    try xc.eval();

    const ref = try ffn(ctx, xc, g, u, d);
    const ref32 = try ops.astype(ctx, ref, .float32);
    try ref32.eval();

    const g_gpu = try sliceQ(ctx, g, .{ 0, ane.gpu_channels }, null);
    const u_gpu = try sliceQ(ctx, u, .{ 0, ane.gpu_channels }, null);
    const d_gpu = try sliceQ(ctx, d, null, .{ 0, ane.gpu_channels });
    const gpu_part = try ffn(ctx, xc, g_gpu, u_gpu, d_gpu);
    const gpu32 = try ops.astype(ctx, gpu_part, .float32);
    try gpu32.eval();

    const views_g = [_]q38_nv.Qwen38Q4View{try q38_nv.q4View(g.data, g.scales, g.biases, 5120, 17408)};
    const views_u = [_]q38_nv.Qwen38Q4View{try q38_nv.q4View(u.data, u.scales, u.biases, 5120, 17408)};
    const views_d = [_]q38_nv.Qwen38Q4View{try q38_nv.q4View(d.data, d.scales, d.biases, 17408, 5120)};
    const mil = try std.Io.Dir.cwd().readFileAlloc(init.io, args[2], allocator, .limited(1 << 20));
    var t = std.c.mach_absolute_time();
    const eng = ane.ane_split_create(&views_g, &views_u, &views_d, 1, mil.ptr, mil.len) orelse return error.AneSplitCreate;
    defer ane.ane_split_destroy(eng);
    std.debug.print("create_ms={d:.1}\n", .{elapsedMs(t)});

    const x_ptr = c.c.mlx_array_data_uint8(xc.inner) orelse return error.NotEvaluated;
    const x_bytes = c.c.mlx_array_nbytes(xc.inner);
    var ane_ms: [6]f64 = undefined;
    for (&ane_ms) |*ms| {
        t = std.c.mach_absolute_time();
        if (ane.ane_split_prepare(eng, 0, 0, ane.commandBuffer(ctx.stream.inner)) != 0) return error.Prepare;
        if (ane.ane_split_pack(eng, 0, x_ptr, x_bytes, n_rows, ane.commandBuffer(ctx.stream.inner)) != 0) return error.Pack;
        ane.commit(ctx.stream.inner);
        if (ane.ane_split_queue(eng, 0, 0) != 0) return error.Queue;
        if (ane.ane_split_encode_wait(eng, 0, ane.commandBuffer(ctx.stream.inner)) != 0) return error.Wait;
        try c.check(c.c.mlx_synchronize(ctx.stream.inner));
        if (ane.ane_split_failed(eng) != 0) return error.AneFailed;
        ms.* = elapsedMs(t);
    }
    std.debug.print("prepare+submit+wait ms: {d:.2} {d:.2} {d:.2} {d:.2} {d:.2}\n", .{ ane_ms[1], ane_ms[2], ane_ms[3], ane_ms[4], ane_ms[5] });

    var rq: [12]f64 = undefined;
    for (&rq) |*ms| {
        t = std.c.mach_absolute_time();
        if (ane.ane_split_prepare(eng, 0, 1, ane.commandBuffer(ctx.stream.inner)) != 0) return error.Prepare;
        try c.check(c.c.mlx_synchronize(ctx.stream.inner));
        ms.* = elapsedMs(t);
    }
    std.mem.sort(f64, &rq, {}, std.sort.asc(f64));
    std.debug.print("requant_only median_ms={d:.2} min={d:.2}\n", .{ rq[6], rq[0] });

    var y_bytes: usize = 0;
    const y_ptr: [*]const f16 = @ptrCast(@alignCast(ane.ane_split_output(eng, 0, &y_bytes)));
    var tx_bytes: usize = 0;
    const tx_ptr: [*]const f16 = @ptrCast(@alignCast(ane.ane_split_tx(eng, 0, &tx_bytes)));
    const gpu = try gpu32.dataSlice(f32);
    const want = try ref32.dataSlice(f32);
    var err: f64 = 0;
    var energy: f64 = 0;
    var nonfinite: usize = 0;
    const r: usize = @intCast(n_rows);
    for (0..r) |row| {
        const hscale: f64 = @floatCast(y_ptr[5120 * r + row]);
        const tx: f64 = @floatCast(tx_ptr[row]);
        for (0..5120) |col| {
            const a: f64 = @as(f64, @floatCast(y_ptr[col * r + row])) * hscale * tx;
            const got = a + gpu[row * 5120 + col];
            if (!std.math.isFinite(got)) nonfinite += 1;
            const w = want[row * 5120 + col];
            err += (got - w) * (got - w);
            energy += w * w;
        }
    }
    const rms = @sqrt(err / energy);
    std.debug.print("split_vs_gpu rel_rms={d:.5} nonfinite={d} ref_rms={d:.5}\n", .{ rms, nonfinite, @sqrt(energy / @as(f64, @floatFromInt(r * 5120))) });
    std.debug.print("{s}\n", .{if (rms <= 0.10 and nonfinite == 0) "ANE_SPLIT_GO" else "ANE_SPLIT_NO_GO"});
}

