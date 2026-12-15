//! Qwen4 ANE engines (in_proj_all, shared expert, out_proj/o_proj) and two-step chunk prefill.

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
const reduce_mod = @import("mlx").reduce;
const eval_mod = @import("mlx").eval;
const hc_mod = @import("hc.zig");
const ple_mod = @import("ple.zig");
const qwen4_ane_mod = @import("../../metal_infer/qwen4_ane.zig");
const ane_split_mod = @import("../../metal_infer/ane_split.zig");
const q38_nv = @import("../../metal_infer/qwen38_verify.zig");
const qwen4 = @import("../qwen4.zig");
const qwen4_moe = @import("moe.zig");

const Array = array_mod.Array;
const PleTableStore = ple_mod.PleTableStore;
const Qwen4ServingModel = qwen4.Qwen4ServingModel;
const getQwen4MoeKernels = qwen4_moe.getQwen4MoeKernels;
var ane_unpack_kernel: ?c.c.mlx_fast_metal_kernel = null;
const ane_unpack_source =
    \\    const uint rows = (uint)params[0];
    \\    const uint out_dim = (uint)params[1];
    \\    const uint r_base = threadgroup_position_in_grid.x * 32u;
    \\    const uint c_base = threadgroup_position_in_grid.y * 32u;
    \\    const uint lane = thread_position_in_threadgroup.x;
    \\    const uint sg = thread_position_in_threadgroup.y;
    \\    threadgroup bfloat16_t tile[32][33];
    \\    const uint r_in = r_base + lane;
    \\    if (r_in < rows) {
    \\        #pragma unroll
    \\        for (uint k = 0u; k < 4u; ++k) {
    \\            const uint lc = sg + k * 8u;
    \\            tile[lane][lc] = bfloat16_t(float(y[(size_t)(c_base + lc) * 2432u + r_in]));
    \\        }
    \\    }
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    const uint col = c_base + lane;
    \\    #pragma unroll
    \\    for (uint k = 0u; k < 4u; ++k) {
    \\        const uint lr = sg + k * 8u;
    \\        const uint r_out = r_base + lr;
    \\        if (r_out < rows) {
    \\            out[(size_t)r_out * (size_t)out_dim + col] = tile[lr][lane];
    \\        }
    \\    }
;

pub fn aneNoopDeleter(_: ?*anyopaque) callconv(.c) void {}

fn aneSurface(ptr: *anyopaque, bytes: usize) Array {
    const n: i32 = @intCast(bytes / 2);
    return Array.fromHandle(c.c.mlx_array_new_data_managed(ptr, &[_]i32{n}, 1, c.c.MLX_FLOAT16, aneNoopDeleter));
}

fn aneUnpackOut(self: *Qwen4ServingModel, half: c_int, rows: i32, out_dim: i32) !Array {
    return aneUnpackFrom(self, self.ane.?, half, rows, out_dim);
}

fn aneUnpackFrom(self: *Qwen4ServingModel, eng: *qwen4_ane_mod.Qwen4Ane, half: c_int, rows: i32, out_dim: i32) !Array {
    var y_bytes: usize = 0;
    const y = aneSurface(qwen4_ane_mod.qwen4_ane_output(eng, half, &y_bytes), y_bytes);
    defer y.deinit();
    if (ane_unpack_kernel == null) {
        const in_vec = c.c.mlx_vector_string_new();
        defer _ = c.c.mlx_vector_string_free(in_vec);
        try c.check(c.c.mlx_vector_string_append_value(in_vec, "y"));
        try c.check(c.c.mlx_vector_string_append_value(in_vec, "params"));
        const out_vec = c.c.mlx_vector_string_new();
        defer _ = c.c.mlx_vector_string_free(out_vec);
        try c.check(c.c.mlx_vector_string_append_value(out_vec, "out"));
        ane_unpack_kernel = c.c.mlx_fast_metal_kernel_new("dmlx_q4_ane_unpack", in_vec, out_vec, ane_unpack_source, "", true, false);
    }
    var params = try Array.fromData(self.allocator, i32, &[_]i32{ rows, out_dim }, &[_]i32{2});
    defer params.deinit();
    const cfg = c.c.mlx_fast_metal_kernel_config_new();
    defer c.c.mlx_fast_metal_kernel_config_free(cfg);
    const rows_pad: i32 = @divTrunc(rows + 31, 32) * 32;
    const col_grid: i32 = @divExact(out_dim, 32) * 8;
    try c.check(c.c.mlx_fast_metal_kernel_config_set_grid(cfg, rows_pad, col_grid, 1));
    try c.check(c.c.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 8, 1));
    try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ 1, rows, out_dim }, 3, c.c.MLX_BFLOAT16));
    const in_arr = c.c.mlx_vector_array_new();
    defer _ = c.c.mlx_vector_array_free(in_arr);
    try c.check(c.c.mlx_vector_array_append_value(in_arr, y.inner));
    try c.check(c.c.mlx_vector_array_append_value(in_arr, params.inner));
    var out_arr = c.c.mlx_vector_array_new();
    defer _ = c.c.mlx_vector_array_free(out_arr);
    try c.check(c.c.mlx_fast_metal_kernel_apply(&out_arr, ane_unpack_kernel.?, in_arr, cfg, self.ctx.stream.inner));
    var h = c.c.mlx_array_new();
    try c.check(c.c.mlx_vector_array_get(&h, out_arr, 0));
    return Array.fromHandle(h);
}

/// Pre-compiles ANE prefill Metal PSOs (`dmlx_q4_ane_unpack` and `qwen4_moe_combine_ane_sorted`)
/// at model load so the first long-prompt request pays zero Metal shader JIT latency.
pub fn warmAnePrefillKernels(self: *Qwen4ServingModel) void {
    if (self.ane != null) {
        if (aneUnpackFrom(self, self.ane.?, 0, 1, 32)) |u| {
            defer u.deinit();
            eval_mod.eval(u) catch |err| {
                std.log.debug("[qwen4] warm aneUnpackFrom failed: {}", .{err});
            };
        } else |_| {}
    }
    if (self.ane_sh) |sh| {
        if (getQwen4MoeKernels()) |mk| {
            var yb: usize = 0;
            const y_ptr = qwen4_ane_mod.qwen4_ane_sh_output(sh, 0, &yb);
            var y_sh = aneSurface(y_ptr, yb);
            defer y_sh.deinit();
            var d_s = Array.zeros(self.allocator, &[_]i32{ 8, 1, 2048 }, .bfloat16) catch return;
            defer d_s.deinit();
            var inv = Array.zeros(self.allocator, &[_]i32{8}, .uint32) catch return;
            defer inv.deinit();
            var wf = Array.zeros(self.allocator, &[_]i32{ 1, 1, 8 }, .float32) catch return;
            defer wf.deinit();
            const cfg = c.c.mlx_fast_metal_kernel_config_new();
            defer c.c.mlx_fast_metal_kernel_config_free(cfg);
            _ = c.c.mlx_fast_metal_kernel_config_set_grid(cfg, 512, 1, 1);
            _ = c.c.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1);
            _ = c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ 1, 1, 2048 }, 3, c.c.MLX_BFLOAT16);
            const in_v = c.c.mlx_vector_array_new();
            defer _ = c.c.mlx_vector_array_free(in_v);
            for ([_]Array{ d_s, inv, wf, y_sh }) |inp|
                _ = c.c.mlx_vector_array_append_value(in_v, inp.inner);
            var out_v = c.c.mlx_vector_array_new();
            defer _ = c.c.mlx_vector_array_free(out_v);
            if (c.c.mlx_fast_metal_kernel_apply(&out_v, mk.moe_combine_ane_sorted, in_v, cfg, self.ctx.stream.inner) == 0) {
                var h0 = c.c.mlx_array_new();
                if (c.c.mlx_vector_array_get(&h0, out_v, 0) == 0) {
                    var o = Array.fromHandle(h0);
                    defer o.deinit();
                    eval_mod.eval(o) catch |err| {
                        std.log.debug("[qwen4] warm moe_combine_ane_sorted failed: {}", .{err});
                    };
                }
            }
        }
    }
}

fn anePrepare(self: *Qwen4ServingModel, gdn_idx: i32) !void {
    return anePrepareOn(self, self.ane.?, gdn_idx);
}

fn anePrepareOn(self: *Qwen4ServingModel, eng: *qwen4_ane_mod.Qwen4Ane, layer_idx: i32) !void {
    if (qwen4_ane_mod.qwen4_ane_prepare(eng, layer_idx, layer_idx & 1, ane_split_mod.commandBuffer(self.ctx.stream.inner)) != 0)
        return error.Qwen4AnePrepare;
}

fn aneSubmit(self: *Qwen4ServingModel, half: c_int, gdn_idx: i32, x: Array, keep: *std.ArrayList(Array)) !void {
    return aneSubmitOn(self, self.ane.?, half, gdn_idx, x, keep);
}

fn aneSubmitOn(self: *Qwen4ServingModel, eng: *qwen4_ane_mod.Qwen4Ane, half: c_int, layer_idx: i32, x: Array, keep: *std.ArrayList(Array)) !void {
    const xc = try shape_mod.contiguous(self.ctx, x);
    try keep.append(self.allocator, xc);
    try eval_mod.asyncEval(self.allocator, &[_]Array{xc});
    const ptr = c.c.mlx_array_data_uint8(xc.inner) orelse return error.Qwen4AneInput;
    const rows: c_int = @intCast(x.shape()[1]);
    if (qwen4_ane_mod.qwen4_ane_pack(eng, half, ptr, c.c.mlx_array_nbytes(xc.inner), rows, ane_split_mod.commandBuffer(self.ctx.stream.inner)) != 0)
        return error.Qwen4AnePack;
    ane_split_mod.commit(self.ctx.stream.inner);
    if (qwen4_ane_mod.qwen4_ane_queue(eng, half, layer_idx & 1, rows) != 0)
        return error.Qwen4AneQueue;
}

fn aneWait(self: *Qwen4ServingModel, half: c_int) !void {
    return aneWaitOn(self, self.ane.?, half);
}

fn aneWaitOn(self: *Qwen4ServingModel, eng: *qwen4_ane_mod.Qwen4Ane, half: c_int) !void {
    if (qwen4_ane_mod.qwen4_ane_encode_wait(eng, half, ane_split_mod.commandBuffer(self.ctx.stream.inner)) != 0)
        return error.Qwen4AneWait;
}

pub fn disableAne(self: *Qwen4ServingModel) void {
    // Drain MLX GPU stream before releasing ANE IOSurfaces that may still be
    // referenced by in-flight zero-copy MLX arrays (prevents GPU UAF).
    _ = c.c.mlx_synchronize(self.ctx.stream.inner);
    if (self.ane) |a| qwen4_ane_mod.qwen4_ane_destroy(a);
    self.ane = null;
    if (self.ane_out) |a| qwen4_ane_mod.qwen4_ane_destroy(a);
    self.ane_out = null;
    if (self.ane_sh) |a| qwen4_ane_mod.qwen4_ane_sh_destroy(a);
    self.ane_sh = null;
}

pub fn initAne(self: *Qwen4ServingModel, enable_shared: bool) !void {
    if (self.layers.len != 40 or self.cfg.hidden_size != qwen4_ane_mod.hidden) return error.UnsupportedShape;
    var views: [40]q38_nv.Qwen38Q4View = undefined;
    for (self.layers, 0..) |*l, li| {
        const q = switch (l.mixer) {
            .linear => |*lin| lin.in_proj_all,
            .full => |*fa| fa.qkv_idx_proj,
        };
        const n_out: usize = @intCast(q.weight.shape()[0]);
        if (q.bits != 4 or q.group_size != 64 or q.scales == null or q.biases == null or n_out > qwen4_ane_mod.out_dim)
            return error.UnsupportedQuant;
        try q.weight.eval();
        try q.scales.?.eval();
        try q.biases.?.eval();
        views[li] = .{
            .w = try q38_nv.tensorView(q.weight),
            .scales = try q38_nv.tensorView(q.scales.?),
            .biases = try q38_nv.tensorView(q.biases.?),
            .k = @intCast(qwen4_ane_mod.hidden),
            .n = @intCast(n_out),
        };
        self.ane_gdn_idx[li] = @intCast(li);
    }
    const mil = @embedFile("../../metal_infer/qwen4_ane_qkvz.mil");
    self.ane = qwen4_ane_mod.qwen4_ane_create(&views, 40, mil.ptr, mil.len) orelse return error.AneCreateFailed;
    errdefer {
        qwen4_ane_mod.qwen4_ane_destroy(self.ane);
        self.ane = null;
    }

    // Startup self-test on layer 0 with 512 random bf16 rows: rel RMS <= 5% and all finite.
    const rows: i32 = @intCast(qwen4_ane_mod.min_rows);
    var raw = try @import("mlx").random.normal(self.ctx, &[_]i32{ 1, rows, @intCast(qwen4_ane_mod.hidden) }, .float32, 0.0, 1.0, null);
    defer raw.deinit();
    var x = try ops.astype(self.ctx, raw, .bfloat16);
    defer x.deinit();
    try x.eval();

    var gpu_ref = try self.layers[0].mixer.linear.in_proj_all.apply(self.ctx, x);
    defer gpu_ref.deinit();
    try gpu_ref.eval();

    var keep = std.ArrayList(Array).empty;
    defer {
        for (keep.items) |k| k.deinit();
        keep.deinit(self.allocator);
    }
    try anePrepare(self, 0);
    try aneSubmit(self, 0, 0, x, &keep);
    try aneWait(self, 0);
    var ane_out = try aneUnpackOut(self, 0, rows, @intCast(qwen4_ane_mod.out_dim));
    defer ane_out.deinit();
    try ane_out.eval();
    if (qwen4_ane_mod.qwen4_ane_failed(self.ane.?) != 0) return error.AneSelfTestFailed;

    var gf = try ops.astype(self.ctx, gpu_ref, .float32);
    defer gf.deinit();
    var af = try ops.astype(self.ctx, ane_out, .float32);
    defer af.deinit();
    var diff = try ops.subtract(self.ctx, af, gf);
    defer diff.deinit();
    var d2 = try ops.multiply(self.ctx, diff, diff);
    defer d2.deinit();
    var g2 = try ops.multiply(self.ctx, gf, gf);
    defer g2.deinit();
    var md = try reduce_mod.mean(self.ctx, d2, false);
    defer md.deinit();
    var mg = try reduce_mod.mean(self.ctx, g2, false);
    defer mg.deinit();
    try md.eval();
    try mg.eval();
    const rms_diff = @sqrt(try md.item(f32));
    const rms_ref = @sqrt(try mg.item(f32));
    const rel_rms = if (rms_ref > 0) rms_diff / rms_ref else 1.0;
    if (!std.math.isFinite(rel_rms) or rel_rms > 0.05) {
        std.log.warn("[qwen4_ane] self-test rejected (rel_rms={d:.4}); disabling ANE", .{rel_rms});
        return error.AneSelfTestAccuracy;
    }
    std.log.info("[qwen4_ane] resident GDN in_proj_all ANE engine ready (30 layers, rel_rms={d:.4})", .{rel_rms});
    if (!enable_shared) return;

    // Also initialize Shared Expert ANE engine (all 40 layers, runs in parallel with GPU MoE_256!).
    var sh_gu_views: [40]q38_nv.Qwen38Q4View = undefined;
    var sh_d_views: [40]q38_nv.Qwen38Q4View = undefined;
    for (self.layers, 0..) |*l, li| {
        const gu = l.moe.shared_gate_up;
        const dn = l.moe.shared_down;
        if (gu.bits != 4 or gu.group_size != 64 or gu.scales == null or gu.biases == null or
            dn.bits != 4 or dn.group_size != 64 or dn.scales == null or dn.biases == null)
        {
            return;
        }
        try gu.weight.eval();
        try gu.scales.?.eval();
        try gu.biases.?.eval();
        try dn.weight.eval();
        try dn.scales.?.eval();
        try dn.biases.?.eval();
        sh_gu_views[li] = .{
            .w = try q38_nv.tensorView(gu.weight),
            .scales = try q38_nv.tensorView(gu.scales.?),
            .biases = try q38_nv.tensorView(gu.biases.?),
            .k = @intCast(qwen4_ane_mod.hidden),
            .n = @intCast(qwen4_ane_mod.sh_gu),
        };
        sh_d_views[li] = .{
            .w = try q38_nv.tensorView(dn.weight),
            .scales = try q38_nv.tensorView(dn.scales.?),
            .biases = try q38_nv.tensorView(dn.biases.?),
            .k = @intCast(qwen4_ane_mod.sh_inter),
            .n = @intCast(qwen4_ane_mod.hidden),
        };
    }
    const sh_mil = @embedFile("../../metal_infer/qwen4_ane_sh.mil");
    if (qwen4_ane_mod.qwen4_ane_sh_create(&sh_gu_views, &sh_d_views, 40, sh_mil.ptr, sh_mil.len)) |sh_eng| {
        // Self-test layer 0 Shared Expert vs GPU MoE on 512 random rows
        var keep_sh = std.ArrayList(Array).empty;
        defer {
            for (keep_sh.items) |k| k.deinit();
            keep_sh.deinit(self.allocator);
        }
        var moe_gpu = try self.layers[0].moe.forward(self.ctx, x);
        defer moe_gpu.deinit();
        try moe_gpu.eval();
        if (qwen4_ane_mod.qwen4_ane_sh_prepare(sh_eng, 0, 0, ane_split_mod.commandBuffer(self.ctx.stream.inner)) == 0) {
            var moe_ane = try self.layers[0].moe.forwardWithAneShared(self.ctx, x, sh_eng, 0, 0, &keep_sh);
            defer moe_ane.deinit();
            try moe_ane.eval();
            if (qwen4_ane_mod.qwen4_ane_sh_failed(sh_eng) == 0) {
                var mgf = try ops.astype(self.ctx, moe_gpu, .float32);
                defer mgf.deinit();
                var maf = try ops.astype(self.ctx, moe_ane, .float32);
                defer maf.deinit();
                var mdiff = try ops.subtract(self.ctx, maf, mgf);
                defer mdiff.deinit();
                var md2 = try ops.multiply(self.ctx, mdiff, mdiff);
                defer md2.deinit();
                var mg2 = try ops.multiply(self.ctx, mgf, mgf);
                defer mg2.deinit();
                var mmd = try reduce_mod.mean(self.ctx, md2, false);
                defer mmd.deinit();
                var mmg = try reduce_mod.mean(self.ctx, mg2, false);
                defer mmg.deinit();
                try mmd.eval();
                try mmg.eval();
                const s_rel = @sqrt(try mmd.item(f32)) / @max(@sqrt(try mmg.item(f32)), 1e-6);
                if (std.math.isFinite(s_rel) and s_rel <= 0.05) {
                    self.ane_sh = sh_eng;
                    std.log.info("[qwen4_ane_sh] resident Shared Expert ANE engine ready (40 layers, rel_rms={d:.4})", .{s_rel});
                } else {
                    std.log.warn("[qwen4_ane_sh] self-test rejected (rel_rms={d:.4}); disabling Shared Expert ANE", .{s_rel});
                    qwen4_ane_mod.qwen4_ane_sh_destroy(sh_eng);
                }
            } else {
                qwen4_ane_mod.qwen4_ane_sh_destroy(sh_eng);
            }
        } else {
            qwen4_ane_mod.qwen4_ane_sh_destroy(sh_eng);
        }
    }

    // Resident Output Projection ANE engine ([2048, 4096], layers 0..38: 30 GDN out_proj + 9 FullAttn o_proj)
    var out_views: [39]q38_nv.Qwen38Q4View = undefined;
    var out_ok = true;
    for (self.layers[0..39], 0..) |*l, li| {
        const q = switch (l.mixer) {
            .linear => |*lin| lin.out_proj,
            .full => |*fa| fa.o_proj,
        };
        if (q.bits != 4 or q.group_size != 64 or q.scales == null or q.biases == null or
            q.weight.shape()[0] != 2048 or q.weight.shape()[1] * 8 != 4096)
        {
            out_ok = false;
            break;
        }
        try q.weight.eval();
        try q.scales.?.eval();
        try q.biases.?.eval();
        out_views[li] = .{
            .w = try q38_nv.tensorView(q.weight),
            .scales = try q38_nv.tensorView(q.scales.?),
            .biases = try q38_nv.tensorView(q.biases.?),
            .k = 4096,
            .n = 2048,
        };
    }
    if (out_ok) {
        const out_mil = @embedFile("../../metal_infer/qwen4_ane_out.mil");
        if (qwen4_ane_mod.qwen4_ane_create_dims(&out_views, 39, 4096, 2048, "out", out_mil.ptr, out_mil.len)) |o_eng| {
            var raw4 = try @import("mlx").random.normal(self.ctx, &[_]i32{ 1, rows, 4096 }, .float32, 0.0, 1.0, null);
            defer raw4.deinit();
            var x4 = try ops.astype(self.ctx, raw4, .bfloat16);
            defer x4.deinit();
            try x4.eval();
            var o_ref = try self.layers[0].mixer.linear.out_proj.apply(self.ctx, x4);
            defer o_ref.deinit();
            try o_ref.eval();
            var keep_o = std.ArrayList(Array).empty;
            defer {
                for (keep_o.items) |k| k.deinit();
                keep_o.deinit(self.allocator);
            }
            if (anePrepareOn(self, o_eng, 0)) |_| {
                if (aneSubmitOn(self, o_eng, 0, 0, x4, &keep_o)) |_| {
                    if (aneWaitOn(self, o_eng, 0)) |_| {
                        if (aneUnpackFrom(self, o_eng, 0, rows, 2048)) |o_ane| {
                            defer o_ane.deinit();
                            try o_ane.eval();
                            if (qwen4_ane_mod.qwen4_ane_failed(o_eng) == 0) {
                                var ogf = try ops.astype(self.ctx, o_ref, .float32);
                                defer ogf.deinit();
                                var oaf = try ops.astype(self.ctx, o_ane, .float32);
                                defer oaf.deinit();
                                var odiff = try ops.subtract(self.ctx, oaf, ogf);
                                defer odiff.deinit();
                                var od2 = try ops.multiply(self.ctx, odiff, odiff);
                                defer od2.deinit();
                                var og2 = try ops.multiply(self.ctx, ogf, ogf);
                                defer og2.deinit();
                                var omd = try reduce_mod.mean(self.ctx, od2, false);
                                defer omd.deinit();
                                var omg = try reduce_mod.mean(self.ctx, og2, false);
                                defer omg.deinit();
                                try omd.eval();
                                try omg.eval();
                                const o_rel = @sqrt(try omd.item(f32)) / @max(@sqrt(try omg.item(f32)), 1e-6);
                                if (std.math.isFinite(o_rel) and o_rel <= 0.05) {
                                    self.ane_out = o_eng;
                                    std.log.info("[qwen4_ane_out] resident out_proj/o_proj ANE engine ready (39 layers, rel_rms={d:.4})", .{o_rel});
                                } else {
                                    std.log.warn("[qwen4_ane_out] self-test rejected (rel_rms={d:.4}); disabling", .{o_rel});
                                    qwen4_ane_mod.qwen4_ane_destroy(o_eng);
                                }
                            } else qwen4_ane_mod.qwen4_ane_destroy(o_eng);
                        } else |_| qwen4_ane_mod.qwen4_ane_destroy(o_eng);
                    } else |_| qwen4_ane_mod.qwen4_ane_destroy(o_eng);
                } else |_| qwen4_ane_mod.qwen4_ane_destroy(o_eng);
            } else |_| qwen4_ane_mod.qwen4_ane_destroy(o_eng);
        }
    }
}

/// Two-step ANE prefill for a 1024..2048-token prefix chunk (no logits/taps):
/// splits into Half A and Half B (512..1024 rows each) and overlaps ANE `in_proj_all`
/// with GPU MoE + GDN scan via stream-inline MTLSharedEvents.
pub fn forwardAneTwoStepChunk(self: *Qwen4ServingModel, ids: []const u32) !void {
    const n = ids.len;
    const na = (n + 1) / 2;
    const nb = n - na;
    const na_i: i32 = @intCast(na);
    const nb_i: i32 = @intCast(nb);
    const ids_a = ids[0..na];
    const ids_b = ids[na..n];

    var h0_a = try self.embedLookup(ids_a);
    defer h0_a.deinit();
    var h0_b = try self.embedLookup(ids_b);
    defer h0_b.deinit();

    const HalfState = struct {
        h: Array,
        pre_normed: ?Array = null,
        pending_mlp_mix: ?hc_mod.MixOutput = null,
        pending_layer: usize = 0,

        fn deinit(hs: *@This()) void {
            hs.h.deinit();
            if (hs.pre_normed) |*pn| pn.deinit();
            if (hs.pending_mlp_mix) |*pm| pm.deinit();
        }
    };

    var a = HalfState{ .h = try ops.tile(self.ctx, h0_a, &[_]i32{ 1, 1, @intCast(self.cfg.hc_count) }) };
    defer a.deinit();
    var b = HalfState{ .h = try ops.tile(self.ctx, h0_b, &[_]i32{ 1, 1, @intCast(self.cfg.hc_count) }) };
    defer b.deinit();

    var keep = std.ArrayList(Array).empty;
    defer {
        for (keep.items) |k| k.deinit();
        keep.deinit(self.allocator);
    }

    // Prefetch Layer 1 PLE tables on a background thread for both halves during Layer 0.
    const PlePrefetch2 = struct {
        store: *const PleTableStore,
        rows_a: []i64,
        rows_b: []i64,
        na: usize,
        nb: usize,
        raw_a: ?PleTableStore.RawBuffers = null,
        raw_b: ?PleTableStore.RawBuffers = null,
        err: ?anyerror = null,
        thread: ?std.Thread = null,

        fn run(p: *@This()) void {
            p.raw_a = p.store.preadBuffers(p.rows_a, p.na) catch |e| {
                p.err = e;
                return;
            };
            p.raw_b = p.store.preadBuffers(p.rows_b, p.nb) catch |e| {
                p.err = e;
                return;
            };
        }
    };
    var ple_pf: ?PlePrefetch2 = null;
    defer if (ple_pf) |*pf| {
        if (pf.thread) |th| th.join();
        if (pf.raw_a) |*r| r.deinit();
        if (pf.raw_b) |*r| r.deinit();
        self.allocator.free(pf.rows_a);
        self.allocator.free(pf.rows_b);
    };
    if (self.layers.len > 1 and self.layers[1].ple != null) {
        const ple1 = &self.layers[1].ple.?;
        const nheads = ple1.table_store.heads.len;
        const rows_a = try self.allocator.alloc(i64, na * nheads);
        errdefer self.allocator.free(rows_a);
        const rows_b = try self.allocator.alloc(i64, nb * nheads);
        errdefer self.allocator.free(rows_b);
        var tmp_hist = self.states[1].ple.?.history;
        tmp_hist.hashTokens(ids_a, &ple1.table_store.mults, ple1.table_store.primes, ple1.table_store.heads_per_ngram, rows_a);
        tmp_hist.hashTokens(ids_b, &ple1.table_store.mults, ple1.table_store.primes, ple1.table_store.heads_per_ngram, rows_b);
        ple_pf = .{ .store = &ple1.table_store, .rows_a = rows_a, .rows_b = rows_b, .na = na, .nb = nb };
        ple_pf.?.thread = std.Thread.spawn(.{}, PlePrefetch2.run, .{&ple_pf.?}) catch null;
        if (ple_pf.?.thread == null) ple_pf.?.run();
    }

    const flushPendingB = struct {
        fn run(self_m: *Qwen4ServingModel, bs: *HalfState, keep_list: *std.ArrayList(Array)) !void {
            if (bs.pending_mlp_mix) |*pm| {
                const pl = bs.pending_layer;
                const layer_p = &self_m.layers[pl];
                var moe_out = if (self_m.ane_sh) |sh|
                    try layer_p.moe.forwardWithAneShared(self_m.ctx, pm.mixed, sh, 1, @intCast(pl), keep_list)
                else
                    try layer_p.moe.forward(self_m.ctx, pm.mixed);
                defer moe_out.deinit();
                const next_w: ?Array = if (pl + 1 < self_m.layers.len and self_m.layers[pl + 1].ple == null)
                    self_m.layers[pl + 1].attn_hc.hc_norm
                else
                    null;
                if (next_w) |nw| {
                    const pair = try layer_p.mlp_hc.combineAndNorm(self_m.ctx, bs.h, moe_out, pm.inject.?, nw);
                    bs.h.deinit();
                    bs.h = pair[0];
                    bs.pre_normed = pair[1];
                } else {
                    const nh = try layer_p.mlp_hc.combine(self_m.ctx, bs.h, moe_out, pm.inject.?);
                    bs.h.deinit();
                    bs.h = nh;
                }
                pm.deinit();
                bs.pending_mlp_mix = null;
            }
        }
    }.run;

    try anePrepare(self, 0);
    if (self.ane_out) |o_eng| try anePrepareOn(self, o_eng, 0);
    if (self.ane_sh) |sh| {
        if (qwen4_ane_mod.qwen4_ane_sh_prepare(sh, 0, 0, ane_split_mod.commandBuffer(self.ctx.stream.inner)) != 0)
            return error.Qwen4AnePrepare;
    }

    for (self.layers, 0..) |*layer, li| {
        // 1. Optional PLE (layer 1): flush B's layer 0 MoE first, then apply PLE to A then B.
        if (layer.ple) |*ple| {
            try flushPendingB(self, &b, &keep);
            if (a.pre_normed) |*pn| {
                pn.deinit();
                a.pre_normed = null;
            }
            if (b.pre_normed) |*pn| {
                pn.deinit();
                b.pre_normed = null;
            }
            var ra_ptr: ?*const PleTableStore.RawBuffers = null;
            var rb_ptr: ?*const PleTableStore.RawBuffers = null;
            if (li == 1) {
                if (ple_pf) |*pf| {
                    if (pf.thread) |th| {
                        th.join();
                        pf.thread = null;
                    }
                    if (pf.err) |e| return e;
                    if (pf.raw_a) |*r| ra_ptr = r;
                    if (pf.raw_b) |*r| rb_ptr = r;
                }
            }
            const ha_ple = try ple.forwardCapturePrefetched(self.allocator, self.ctx, a.h, ids_a, &self.states[li].ple.?, null, ra_ptr);
            a.h.deinit();
            a.h = ha_ple;
            const hb_ple = try ple.forwardCapturePrefetched(self.allocator, self.ctx, b.h, ids_b, &self.states[li].ple.?, null, rb_ptr);
            b.h.deinit();
            b.h = hb_ple;
        }

        const gi = self.ane_gdn_idx[li];
        // Unified 40-layer ANE two-step overlap (30 GDN in_proj_all + 10 FullAttn qkv_idx_proj):
        // overlap ANE(A) with GPU MoE(B, l-1) + attn_hc(B), and ANE(B) with GPU body(A) + MoE(A).
        var attn_mix_a = if (a.pre_normed) |*pn| blk: {
            const m = try layer.attn_hc.forwardFromNormed(self.ctx, pn.*);
            pn.deinit();
            a.pre_normed = null;
            break :blk m;
        } else try layer.attn_hc.forward(self.ctx, a.h);
        defer attn_mix_a.deinit();

        try aneSubmit(self, 0, gi, attn_mix_a.mixed, &keep);

        // Overlap window 1: GPU runs deferred MoE(B, l-1) + attn_hc(B, l) + stage next layer weights
        try flushPendingB(self, &b, &keep);
        var attn_mix_b = if (b.pre_normed) |*pn| blk: {
            const m = try layer.attn_hc.forwardFromNormed(self.ctx, pn.*);
            pn.deinit();
            b.pre_normed = null;
            break :blk m;
        } else try layer.attn_hc.forward(self.ctx, b.h);
        defer attn_mix_b.deinit();

        try aneSubmit(self, 1, gi, attn_mix_b.mixed, &keep);
        if (gi + 1 < @as(i32, @intCast(self.layers.len))) try anePrepare(self, gi + 1);

        const out_dim: i32 = switch (layer.mixer) {
            .linear => @intCast(qwen4_ane_mod.out_dim),
            .full => |*fa| fa.qkv_idx_proj.weight.shape()[0],
        };

        if (li + 1 == self.layers.len) {
            // Final layer in prefix-only ANE chunk: only KV cache + QSA block keys are needed!
            try aneWait(self, 0);
            var proj_a = try aneUnpackOut(self, 0, na_i, out_dim);
            defer proj_a.deinit();
            try layer.mixer.full.updateCacheOnlyWithAllProj(self.allocator, self.ctx, proj_a, &self.states[li].full, self.rope_delta);
            try aneWait(self, 1);
            var proj_b = try aneUnpackOut(self, 1, nb_i, out_dim);
            defer proj_b.deinit();
            try layer.mixer.full.updateCacheOnlyWithAllProj(self.allocator, self.ctx, proj_b, &self.states[li].full, self.rope_delta);
            continue;
        }

        if (self.ane_out) |o_eng| {
            // Overlapped ANE out_proj/o_proj schedule:
            // 1) mixerBody(A) -> submit out_proj(A) to ANE
            // 2) mixerBody(B) on GPU (overlaps with out_proj(A) on ANE!) -> submit out_proj(B) + prepare next
            // 3) If n <= max_rows (e.g. 2K), batch MoE(A+B) into ONE gather_qmm_rhs call (halves 35 GB MoE
            //    weight reads & doubles tok/expert from 35 to 71 to fill Steel MMA tiles).
            //    Otherwise (8K, S=2285 already 71 tok/expert), keep two-step deferred MoE(B) overlap.
            try aneWait(self, 0);
            var in_all_a = try aneUnpackOut(self, 0, na_i, out_dim);
            defer in_all_a.deinit();
            var flat_a = switch (layer.mixer) {
                .linear => |*lin| try lin.forwardBodyWithInAll(self.allocator, self.ctx, in_all_a, na_i, &self.states[li].gdn, null, null),
                .full => |*fa| try fa.forwardBodyWithAllProj(self.allocator, self.ctx, in_all_a, &self.states[li].full, self.rope_delta),
            };
            defer flat_a.deinit();
            try aneSubmitOn(self, o_eng, 0, @intCast(li), flat_a, &keep);

            try aneWait(self, 1);
            var in_all_b = try aneUnpackOut(self, 1, nb_i, out_dim);
            defer in_all_b.deinit();
            var flat_b = switch (layer.mixer) {
                .linear => |*lin| try lin.forwardBodyWithInAll(self.allocator, self.ctx, in_all_b, nb_i, &self.states[li].gdn, null, null),
                .full => |*fa| try fa.forwardBodyWithAllProj(self.allocator, self.ctx, in_all_b, &self.states[li].full, self.rope_delta),
            };
            defer flat_b.deinit();
            try aneSubmitOn(self, o_eng, 1, @intCast(li), flat_b, &keep);
            if (li + 1 < 39) try anePrepareOn(self, o_eng, @intCast(li + 1));

            try aneWaitOn(self, o_eng, 0);
            var attn_out_a = try aneUnpackFrom(self, o_eng, 0, na_i, 2048);
            defer attn_out_a.deinit();
            const pair_a = try layer.attn_hc.combineAndNorm(self.ctx, a.h, attn_out_a, attn_mix_a.inject.?, layer.mlp_hc.hc_norm);
            a.h.deinit();
            a.h = pair_a[0];
            var mlp_norm_a = pair_a[1];
            var mlp_mix_a = try layer.mlp_hc.forwardFromNormed(self.ctx, mlp_norm_a);
            mlp_norm_a.deinit();
            defer mlp_mix_a.deinit();

            if (n <= qwen4_ane_mod.max_rows) {
                try eval_mod.asyncEval(self.allocator, &[_]Array{ a.h, mlp_mix_a.mixed });
                try aneWaitOn(self, o_eng, 1);
                var attn_out_b = try aneUnpackFrom(self, o_eng, 1, nb_i, 2048);
                defer attn_out_b.deinit();
                const pair_b = try layer.attn_hc.combineAndNorm(self.ctx, b.h, attn_out_b, attn_mix_b.inject.?, layer.mlp_hc.hc_norm);
                b.h.deinit();
                b.h = pair_b[0];
                var mlp_norm_b = pair_b[1];
                var mlp_mix_b = try layer.mlp_hc.forwardFromNormed(self.ctx, mlp_norm_b);
                mlp_norm_b.deinit();
                defer mlp_mix_b.deinit();

                var mlp_ab = try shape_mod.concatenateAxis(self.ctx, &[_]Array{ mlp_mix_a.mixed, mlp_mix_b.mixed }, 1);
                defer mlp_ab.deinit();
                var moe_ab = if (self.ane_sh) |sh| blk: {
                    if (li + 1 < self.layers.len) {
                        const nxt: c_int = @intCast(li + 1);
                        if (qwen4_ane_mod.qwen4_ane_sh_prepare(sh, nxt, nxt & 1, ane_split_mod.commandBuffer(self.ctx.stream.inner)) != 0)
                            return error.Qwen4AnePrepare;
                    }
                    break :blk try layer.moe.forwardWithAneShared(self.ctx, mlp_ab, sh, 0, @intCast(li), &keep);
                } else try layer.moe.forward(self.ctx, mlp_ab);
                defer moe_ab.deinit();

                var moe_out_a = try ops.slice(self.ctx, moe_ab, &[_]i32{ 0, 0, 0 }, &[_]i32{ 1, na_i, 2048 }, &[_]i32{ 1, 1, 1 });
                defer moe_out_a.deinit();
                var moe_out_b = try ops.slice(self.ctx, moe_ab, &[_]i32{ 0, na_i, 0 }, &[_]i32{ 1, na_i + nb_i, 2048 }, &[_]i32{ 1, 1, 1 });
                defer moe_out_b.deinit();

                const next_w: ?Array = if (li + 1 < self.layers.len and self.layers[li + 1].ple == null)
                    self.layers[li + 1].attn_hc.hc_norm
                else
                    null;
                if (next_w) |nw| {
                    const mpa = try layer.mlp_hc.combineAndNorm(self.ctx, a.h, moe_out_a, mlp_mix_a.inject.?, nw);
                    a.h.deinit();
                    a.h = mpa[0];
                    a.pre_normed = mpa[1];
                    const mpb = try layer.mlp_hc.combineAndNorm(self.ctx, b.h, moe_out_b, mlp_mix_b.inject.?, nw);
                    b.h.deinit();
                    b.h = mpb[0];
                    b.pre_normed = mpb[1];
                } else {
                    const nha = try layer.mlp_hc.combine(self.ctx, a.h, moe_out_a, mlp_mix_a.inject.?);
                    a.h.deinit();
                    a.h = nha;
                    const nhb = try layer.mlp_hc.combine(self.ctx, b.h, moe_out_b, mlp_mix_b.inject.?);
                    b.h.deinit();
                    b.h = nhb;
                }
                continue;
            }

            var moe_out_a = if (self.ane_sh) |sh| blk: {
                if (li + 1 < self.layers.len) {
                    const nxt: c_int = @intCast(li + 1);
                    if (qwen4_ane_mod.qwen4_ane_sh_prepare(sh, nxt, nxt & 1, ane_split_mod.commandBuffer(self.ctx.stream.inner)) != 0)
                        return error.Qwen4AnePrepare;
                }
                break :blk try layer.moe.forwardWithAneShared(self.ctx, mlp_mix_a.mixed, sh, 0, @intCast(li), &keep);
            } else try layer.moe.forward(self.ctx, mlp_mix_a.mixed);
            defer moe_out_a.deinit();
            const next_wa: ?Array = if (li + 1 < self.layers.len and self.layers[li + 1].ple == null)
                self.layers[li + 1].attn_hc.hc_norm
            else
                null;
            if (next_wa) |nw| {
                const mp = try layer.mlp_hc.combineAndNorm(self.ctx, a.h, moe_out_a, mlp_mix_a.inject.?, nw);
                a.h.deinit();
                a.h = mp[0];
                a.pre_normed = mp[1];
            } else {
                const nh = try layer.mlp_hc.combine(self.ctx, a.h, moe_out_a, mlp_mix_a.inject.?);
                a.h.deinit();
                a.h = nh;
            }

            if (a.pre_normed) |pn| {
                try eval_mod.asyncEval(self.allocator, &[_]Array{ a.h, pn });
            } else {
                try eval_mod.asyncEval(self.allocator, &[_]Array{a.h});
            }
            try aneWaitOn(self, o_eng, 1);
            var attn_out_b = try aneUnpackFrom(self, o_eng, 1, nb_i, 2048);
            defer attn_out_b.deinit();
            const pair_b = try layer.attn_hc.combineAndNorm(self.ctx, b.h, attn_out_b, attn_mix_b.inject.?, layer.mlp_hc.hc_norm);
            b.h.deinit();
            b.h = pair_b[0];
            var mlp_norm_b = pair_b[1];
            b.pending_mlp_mix = try layer.mlp_hc.forwardFromNormed(self.ctx, mlp_norm_b);
            mlp_norm_b.deinit();
            b.pending_layer = li;
            continue;
        }

        // Finish A: wait ANE(A) -> unpack -> mixer body(A) -> MoE(A) (overlaps with ANE(B)!)
        try aneWait(self, 0);
        var in_all_a = try aneUnpackOut(self, 0, na_i, out_dim);
        defer in_all_a.deinit();
        var attn_out_a = switch (layer.mixer) {
            .linear => |*lin| try lin.forwardWithInAll(self.allocator, self.ctx, in_all_a, na_i, &self.states[li].gdn, null, null),
            .full => |*fa| try fa.forwardWithAllProj(self.allocator, self.ctx, in_all_a, &self.states[li].full, self.rope_delta),
        };
        defer attn_out_a.deinit();

        const pair_a = try layer.attn_hc.combineAndNorm(self.ctx, a.h, attn_out_a, attn_mix_a.inject.?, layer.mlp_hc.hc_norm);
        a.h.deinit();
        a.h = pair_a[0];
        var mlp_norm_a = pair_a[1];
        var mlp_mix_a = try layer.mlp_hc.forwardFromNormed(self.ctx, mlp_norm_a);
        mlp_norm_a.deinit();
        defer mlp_mix_a.deinit();
        var moe_out_a = if (self.ane_sh) |sh| blk: {
            if (li + 1 < self.layers.len) {
                const nxt: c_int = @intCast(li + 1);
                if (qwen4_ane_mod.qwen4_ane_sh_prepare(sh, nxt, nxt & 1, ane_split_mod.commandBuffer(self.ctx.stream.inner)) != 0)
                    return error.Qwen4AnePrepare;
            }
            break :blk try layer.moe.forwardWithAneShared(self.ctx, mlp_mix_a.mixed, sh, 0, @intCast(li), &keep);
        } else try layer.moe.forward(self.ctx, mlp_mix_a.mixed);
        defer moe_out_a.deinit();
        const next_wa: ?Array = if (li + 1 < self.layers.len and self.layers[li + 1].ple == null)
            self.layers[li + 1].attn_hc.hc_norm
        else
            null;
        if (next_wa) |nw| {
            const mp = try layer.mlp_hc.combineAndNorm(self.ctx, a.h, moe_out_a, mlp_mix_a.inject.?, nw);
            a.h.deinit();
            a.h = mp[0];
            a.pre_normed = mp[1];
        } else {
            const nh = try layer.mlp_hc.combine(self.ctx, a.h, moe_out_a, mlp_mix_a.inject.?);
            a.h.deinit();
            a.h = nh;
        }

        // Finish B's mixer (ANE(B) already finished during A's body+MoE!) and defer MoE(B) to l+1
        try aneWait(self, 1);
        var in_all_b = try aneUnpackOut(self, 1, nb_i, out_dim);
        defer in_all_b.deinit();
        var attn_out_b = switch (layer.mixer) {
            .linear => |*lin| try lin.forwardWithInAll(self.allocator, self.ctx, in_all_b, nb_i, &self.states[li].gdn, null, null),
            .full => |*fa| try fa.forwardWithAllProj(self.allocator, self.ctx, in_all_b, &self.states[li].full, self.rope_delta),
        };
        defer attn_out_b.deinit();
        const pair_b = try layer.attn_hc.combineAndNorm(self.ctx, b.h, attn_out_b, attn_mix_b.inject.?, layer.mlp_hc.hc_norm);
        b.h.deinit();
        b.h = pair_b[0];
        var mlp_norm_b = pair_b[1];
        b.pending_mlp_mix = try layer.mlp_hc.forwardFromNormed(self.ctx, mlp_norm_b);
        mlp_norm_b.deinit();
        b.pending_layer = li;
    }
    try flushPendingB(self, &b, &keep);
    try self.evalStates();
    if (qwen4_ane_mod.qwen4_ane_failed(self.ane.?) != 0) return error.Qwen4AneFailed;
    if (self.ane_out) |o_eng| {
        if (qwen4_ane_mod.qwen4_ane_failed(o_eng) != 0) return error.Qwen4AneFailed;
    }
    if (self.ane_sh) |sh| {
        if (qwen4_ane_mod.qwen4_ane_sh_failed(sh) != 0) return error.Qwen4AneFailed;
    }
}
