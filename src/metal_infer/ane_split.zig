// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

//! Pure-Zig shared resident ANE W8A8 SwiGLU/GeGLU FFN engine (`DmlxAneFfn` /
//! `AneSplit`) over `ane_shim.{h,m}` + `metal_shim.{h,m}` +
//! `shaders/ane_split.metal`. Replaces `ane_split.m` and exports the full
//! `ane_split_*` C ABI.

const std = @import("std");
const shim = @import("metal_shim.zig");
const ane = @import("ane_shim.zig");
const vc = @import("verify_common.zig");
const prefill_gemm_mod = @import("metal_prefill_gemm.zig");
const shaders = @import("shaders.zig");
const q38_nv = @import("qwen38_verify.zig");
const rt_mod = @import("metal_runtime.zig");

const mtl = shim.c_api;
const ane_c = ane.c_api;

pub const min_rows: i32 = 128;
pub const max_rows: i32 = 1280;
pub const hidden: i32 = 5120;
pub const intermediate: i32 = 17408;

const ANE_SPLIT_MIN_ROWS: u32 = 128;
const ANE_SPLIT_ROW_STEP: u32 = 128;
const ANE_SPLIT_FUNCTIONS: u32 = 10;
const ANE_SPLIT_INFLIGHT: usize = 96;

const ANE_FFN_SEG: u32 = 2560;
const ANE_FFN_ROT: u32 = 512;
const ANE_FFN_MAX_H_SEGS: u32 = 4;
const ANE_FFN_MAX_I_SEGS: u32 = 8;
const ANE_FFN_MAX_FUNCS: u32 = 16;
const ANE_FFN_MAX_NAMES: usize = 3 * ANE_FFN_MAX_H_SEGS + ANE_FFN_MAX_I_SEGS + 4;
const QOS_USER_INTERACTIVE: u32 = 0x21;

/// Balances multi-chunk 2-half ANE prefill evenly across `ceil(remaining / max_chunk)`
/// chunks so the final chunk avoids a tiny, heavily-padded ANE tail.
pub fn balancedChunkLen(remaining: usize, max_chunk: usize, min_chunk: usize) usize {
    if (remaining <= max_chunk) return remaining;
    const n_chunks = (remaining + max_chunk - 1) / max_chunk;
    const even = (remaining + n_chunks - 1) / n_chunks;
    const aligned = @min(max_chunk, (even + 1) & ~@as(usize, 1));
    return @max(min_chunk, aligned);
}

pub const AneSplit = opaque {};

pub const DmlxAneQ4View = extern struct {
    w_ptr: ?*const anyopaque = null,
    w_nbytes: usize = 0,
    scales_ptr: ?*const anyopaque = null,
    scales_nbytes: usize = 0,
    biases_ptr: ?*const anyopaque = null,
    biases_nbytes: usize = 0,
};

pub const ActKind = enum(i32) {
    silu = 0,
    geglu = 1,
};

const RqParams = extern struct {
    wq_stride: u32 = 0,
    sb_stride: u32 = 0,
    row_off: u32 = 0,
    col_off: u32 = 0,
    cols: u32 = 0,
    rotate: u32 = 0,
    seg: u32 = 0,
    scale_stride: u32 = 0,
    out_stride: [8]u32 = .{0} ** 8,
};

const StageParams = extern struct {
    wq_stride: u32 = 0,
    sb_stride: u32 = 0,
    row_off: u32 = 0,
    col_off: u32 = 0,
    out_stride0: u32 = 0,
    out_stride_last: u32 = 0,
    scale_stride: u32 = 0,
    rot: u32 = 0,
    n_segs: u32 = 0,
};

const PackParams = extern struct {
    rows: u32 = 0,
    valid: u32 = 0,
    hidden: u32 = 0,
    h_segs: u32 = 0,
    x_stride: [4]u32 = .{0} ** 4,
    in_is_f16: u32 = 0,
};

const InflightGate = ane.InflightGate;

const AneSplitImpl = struct {
    dev: ?*anyopaque = null,
    requant_rows: ?*anyopaque = null,
    requant_down: ?*anyopaque = null,
    stage_plain: ?*anyopaque = null,
    stage_rot: ?*anyopaque = null,
    pack: ?*anyopaque = null,
    pack_scale: ?*anyopaque = null,
    pack_tile: ?*anyopaque = null,
    row_scales: ?*anyopaque = null,
    pack_inv: [2]?*anyopaque = .{ null, null },
    model: ?*ane_c.DmlxAneModelHandle = null,
    procs: [ANE_FFN_MAX_FUNCS]?*ane_c.DmlxAneProcHandle = .{null} ** ANE_FFN_MAX_FUNCS,

    function_rows: [ANE_FFN_MAX_FUNCS]u32 = .{0} ** ANE_FFN_MAX_FUNCS,
    layers: usize = 0,
    hidden: u32 = 0,
    inter: u32 = 0,
    full_inter: u32 = 0,
    h_segs: u32 = 0,
    down_segs: u32 = 0,
    h_seg_w: [ANE_FFN_MAX_H_SEGS]u32 = .{0} ** ANE_FFN_MAX_H_SEGS,
    i_seg_w: [ANE_FFN_MAX_I_SEGS]u32 = .{0} ** ANE_FFN_MAX_I_SEGS,
    min_rows: u32 = 0,
    row_step: u32 = 0,
    num_funcs: u32 = 0,
    max_rows: u32 = 0,
    scales_per_layer: u32 = 0,
    names_count: u32 = 0,
    act_kind: i32 = 0,

    weights: []?*anyopaque = &.{},
    offsets: []usize = &.{},

    wg: [2][ANE_FFN_MAX_H_SEGS]ane_c.DmlxAneSurfaceHandle = std.mem.zeroes([2][ANE_FFN_MAX_H_SEGS]ane_c.DmlxAneSurfaceHandle),
    wu: [2][ANE_FFN_MAX_H_SEGS]ane_c.DmlxAneSurfaceHandle = std.mem.zeroes([2][ANE_FFN_MAX_H_SEGS]ane_c.DmlxAneSurfaceHandle),
    sg: [2]ane_c.DmlxAneSurfaceHandle = .{ .{}, .{} },
    su: [2]ane_c.DmlxAneSurfaceHandle = .{ .{}, .{} },
    wd: [2][ANE_FFN_MAX_I_SEGS]ane_c.DmlxAneSurfaceHandle = std.mem.zeroes([2][ANE_FFN_MAX_I_SEGS]ane_c.DmlxAneSurfaceHandle),
    sd: [2]ane_c.DmlxAneSurfaceHandle = .{ .{}, .{} },
    x: [2][ANE_FFN_MAX_H_SEGS]ane_c.DmlxAneSurfaceHandle = std.mem.zeroes([2][ANE_FFN_MAX_H_SEGS]ane_c.DmlxAneSurfaceHandle),
    tx: [2]ane_c.DmlxAneSurfaceHandle = .{ .{}, .{} },
    y: [2]ane_c.DmlxAneSurfaceHandle = .{ .{}, .{} },

    event: [2]?*anyopaque = .{ null, null },
    value: [2]u64 = .{ 0, 0 },
    order: ?*anyopaque = null,
    order_value: u64 = 0,
    gate: InflightGate = .{ .max = ANE_SPLIT_INFLIGHT },
    failed: std.atomic.Value(i32) = std.atomic.Value(i32).init(0),

    fn onComplete(ctx: ?*anyopaque, success: i32) callconv(.c) void {
        const s: *AneSplitImpl = @ptrCast(@alignCast(ctx orelse return));
        if (success == 0) s.failed.store(1, .release);
        s.gate.release();
    }

    fn barrier(s: *AneSplitImpl, cb: ?*anyopaque) void {
        s.order_value += 1;
        mtl.dmlx_mtl_cmdbuf_signal_event(cb, s.order, s.order_value);
        mtl.dmlx_mtl_cmdbuf_wait_event(cb, s.order, s.order_value);
    }

    fn surfFor(s: *const AneSplitImpl, half: usize, set: usize, idx: u32) ane_c.DmlxAneSurfaceHandle {
        const hs = s.h_segs;
        const ds = s.down_segs;
        if (idx < hs) return s.x[half][idx];
        if (idx == hs) return s.tx[half];
        var off = hs + 1;
        if (idx < off + hs) return s.wg[set][idx - off];
        off += hs;
        if (idx < off + hs) return s.wu[set][idx - off];
        off += hs;
        if (idx == off) return s.sg[set];
        if (idx == off + 1) return s.su[set];
        off += 2;
        if (idx < off + ds) return s.wd[set][idx - off];
        return s.sd[set];
    }

    fn nameAt(s: *const AneSplitImpl, idx: u32, buf: *[8]u8) [*:0]const u8 {
        const hs = s.h_segs;
        const ds = s.down_segs;
        if (idx < hs) return (std.fmt.bufPrintZ(buf, "x{d}", .{idx}) catch unreachable).ptr;
        if (idx == hs) return "tx";
        var off = hs + 1;
        if (idx < off + hs) return (std.fmt.bufPrintZ(buf, "wg{d}", .{idx - off}) catch unreachable).ptr;
        off += hs;
        if (idx < off + hs) return (std.fmt.bufPrintZ(buf, "wu{d}", .{idx - off}) catch unreachable).ptr;
        off += hs;
        if (idx == off) return "sg";
        if (idx == off + 1) return "su";
        off += 2;
        if (idx < off + ds) return (std.fmt.bufPrintZ(buf, "wd{d}", .{idx - off}) catch unreachable).ptr;
        return "sd";
    }

    fn encodeRequant(
        s: *const AneSplitImpl,
        enc: *anyopaque,
        first: usize,
        p: RqParams,
        scale: ane_c.DmlxAneSurfaceHandle,
        outs: []const ane_c.DmlxAneSurfaceHandle,
        rows: u32,
    ) void {
        mtl.dmlx_mtl_enc_set_pso(enc, if (p.rotate != 0) s.requant_down else s.requant_rows);
        for (0..3) |i| {
            mtl.dmlx_mtl_enc_set_buf(enc, s.weights[first + i], s.offsets[first + i], @intCast(i));
        }
        mtl.dmlx_mtl_enc_set_bytes(enc, &p, @sizeOf(RqParams), 3);
        mtl.dmlx_mtl_enc_set_buf(enc, scale.mtl_buf, 0, 4);
        for (0..8) |i| {
            const idx = if (i < outs.len) i else outs.len - 1;
            mtl.dmlx_mtl_enc_set_buf(enc, outs[idx].mtl_buf, 0, @intCast(5 + i));
        }
        mtl.dmlx_mtl_enc_dispatch_tg(enc, rows, 1, 1, 256, 1, 1);
    }

    fn requantLayer(s: *AneSplitImpl, layer: usize, set: usize, cb: *anyopaque) bool {
        s.barrier(cb);
        const enc = mtl.dmlx_mtl_enc_compute(cb, 0) orelse return false;
        defer mtl.dmlx_mtl_release(enc);

        var p = RqParams{
            .wq_stride = s.hidden / 8,
            .sb_stride = s.hidden / 64,
            .cols = s.hidden,
            .seg = ANE_FFN_SEG,
            .scale_stride = s.sg[set].stride / 2,
        };
        for (0..s.h_segs) |i| p.out_stride[i] = s.wg[set][i].stride;
        s.encodeRequant(enc, layer * 9, p, s.sg[set], s.wg[set][0..s.h_segs], s.inter);

        p.scale_stride = s.su[set].stride / 2;
        for (0..s.h_segs) |i| p.out_stride[i] = s.wu[set][i].stride;
        s.encodeRequant(enc, layer * 9 + 3, p, s.su[set], s.wu[set][0..s.h_segs], s.inter);

        var d = RqParams{
            .wq_stride = s.full_inter / 8,
            .sb_stride = s.full_inter / 64,
            .cols = s.inter,
            .rotate = 1,
            .seg = ANE_FFN_SEG,
            .scale_stride = s.sd[set].stride / 2,
        };
        for (0..s.down_segs) |i| d.out_stride[i] = s.wd[set][i].stride;
        s.encodeRequant(enc, layer * 9 + 6, d, s.sd[set], s.wd[set][0..s.down_segs], s.hidden);

        mtl.dmlx_mtl_enc_end(enc);
        s.barrier(cb);
        return true;
    }

    fn encodeStage(
        s: *const AneSplitImpl,
        enc: *anyopaque,
        first: usize,
        p: StageParams,
        scale_off: usize,
        scale: ane_c.DmlxAneSurfaceHandle,
        outs: []const ane_c.DmlxAneSurfaceHandle,
        rows: u32,
        blocks: u32,
    ) void {
        mtl.dmlx_mtl_enc_set_pso(enc, if (p.rot != 0) s.stage_rot else s.stage_plain);
        for (0..3) |i| {
            mtl.dmlx_mtl_enc_set_buf(enc, s.weights[first + i], s.offsets[first + i], @intCast(i));
        }
        mtl.dmlx_mtl_enc_set_bytes(enc, &p, @sizeOf(StageParams), 3);
        mtl.dmlx_mtl_enc_set_buf(enc, s.row_scales, scale_off, 4);
        mtl.dmlx_mtl_enc_set_buf(enc, scale.mtl_buf, 0, 5);
        for (0..8) |i| {
            const idx = if (i < outs.len) i else outs.len - 1;
            mtl.dmlx_mtl_enc_set_buf(enc, outs[idx].mtl_buf, 0, @intCast(6 + i));
        }
        mtl.dmlx_mtl_enc_dispatch_tg(enc, rows / 8, blocks, 1, 256, 1, 1);
    }

    fn computeRowScales(s: *AneSplitImpl) bool {
        const total_bytes = s.layers * @as(usize, s.scales_per_layer) * 2;
        s.row_scales = mtl.dmlx_mtl_alloc_buf(s.dev, total_bytes, 0) orelse return false;
        const q = mtl.dmlx_mtl_create_queue(s.dev) orelse return false;
        defer mtl.dmlx_mtl_release(q);
        const dst: [*]u16 = @ptrCast(@alignCast(mtl.dmlx_mtl_buf_contents(s.row_scales) orelse return false));

        for (0..s.layers) |l| {
            const cb = mtl.dmlx_mtl_cmdbuf_create(q, 0) orelse return false;
            defer mtl.dmlx_mtl_release(cb);
            if (!s.requantLayer(l, 0, cb)) return false;
            if (mtl.dmlx_mtl_cmdbuf_commit_and_wait(cb, "ane_split_row_scales") != 0) return false;

            const parts = [3]ane_c.DmlxAneSurfaceHandle{ s.sg[0], s.su[0], s.sd[0] };
            const counts = [3]u32{ s.inter, s.inter, s.hidden };
            var out_off: usize = l * @as(usize, s.scales_per_layer);
            for (0..3) |k| {
                const src: [*]const u8 = @ptrCast(parts[k].host_ptr orelse return false);
                const stride: usize = parts[k].stride;
                for (0..counts[k]) |r| {
                    const row_ptr = src + r * stride;
                    dst[out_off + r] = std.mem.readInt(u16, row_ptr[0..2], .little);
                }
                out_off += counts[k];
            }
        }
        return true;
    }

    fn buildRotationBlob(alloc: std.mem.Allocator, inter: u32) ![]u8 {
        const values: usize = @as(usize, inter) * ANE_FFN_ROT;
        const blob = try alloc.alloc(u8, 128 + values * 2);
        @memset(blob[0..128], 0);
        std.mem.writeInt(u32, blob[0..4], 1, .little);
        std.mem.writeInt(u32, blob[4..8], 2, .little);
        std.mem.writeInt(u32, blob[64..68], 0xdeadbeef, .little);
        std.mem.writeInt(u32, blob[68..72], 1, .little);
        std.mem.writeInt(u64, blob[72..80], values * 2, .little);
        std.mem.writeInt(u64, blob[80..88], 128, .little);

        const inv_sqrt: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(ANE_FFN_ROT)));
        const dst: [*]u16 = @ptrCast(@alignCast(blob.ptr + 128));
        for (0..inter) |c| {
            const o: u32 = @intCast(c % ANE_FFN_ROT);
            const sign: f32 = if (((o * 17 + 3) & 1) != 0) -1.0 else 1.0;
            for (0..ANE_FFN_ROT) |j_usize| {
                const j: u32 = @intCast(j_usize);
                const par: f32 = if ((@popCount(o & j) & 1) != 0) -1.0 else 1.0;
                const h: f16 = @floatCast(sign * par * inv_sqrt);
                dst[c * ANE_FFN_ROT + j_usize] = @bitCast(h);
            }
        }
        return blob;
    }

    fn generateMil(alloc: std.mem.Allocator, s: *const AneSplitImpl) ![]u8 {
        var out: std.ArrayListUnmanaged(u8) = .empty;
        errdefer out.deinit(alloc);
        try out.ensureTotalCapacity(alloc, 65536);

        const H = s.hidden;
        const I = s.inter;
        const hs = s.h_segs;
        const ds = s.down_segs;
        const tx_es: u64 = s.tx[0].stride / 2;
        const sg_es: u64 = s.sg[0].stride / 2;
        const su_es: u64 = s.su[0].stride / 2;
        const sd_es: u64 = s.sd[0].stride / 2;
        const y_es: u64 = s.y[0].stride / 2;
        const y_plane: u64 = @as(u64, H + 1) * y_es;

        try out.appendSlice(alloc, "program(1.3)\n{\n");
        for (0..s.num_funcs) |f| {
            const rows: u32 = s.min_rows + @as(u32, @intCast(f)) * s.row_step;
            try out.print(alloc, "    func ffn{d}_{d}<ios18>(", .{ I, rows });
            for (0..hs) |i| {
                const xs: u64 = s.x[0][i].stride;
                const xp: u64 = @as(u64, s.h_seg_w[i]) * xs;
                try out.print(
                    alloc,
                    "tensor_buffer<int8, shape=[1, 1, {d}, {d}], strides=[{d}, {d}, {d}, 1], interleave_factors=[1, 1, 1, 1]> x{d}, ",
                    .{ s.h_seg_w[i], rows, xp, xp, xs, i },
                );
            }
            try out.print(
                alloc,
                "tensor_buffer<fp16, shape=[1, 1, 1, {d}], strides=[{d}, {d}, {d}, 1], interleave_factors=[1, 1, 1, 1]> tx, ",
                .{ rows, tx_es, tx_es, tx_es },
            );
            for (0..hs) |i| {
                const wgs: u64 = s.wg[0][i].stride;
                const wgp: u64 = @as(u64, I) * wgs;
                const wus: u64 = s.wu[0][i].stride;
                const wup: u64 = @as(u64, I) * wus;
                try out.print(
                    alloc,
                    "tensor_buffer<int8, shape=[1, 1, {d}, {d}], strides=[{d}, {d}, {d}, 1], interleave_factors=[1, 1, 1, 1]> wg{d}, ",
                    .{ I, s.h_seg_w[i], wgp, wgp, wgs, i },
                );
                try out.print(
                    alloc,
                    "tensor_buffer<int8, shape=[1, 1, {d}, {d}], strides=[{d}, {d}, {d}, 1], interleave_factors=[1, 1, 1, 1]> wu{d}, ",
                    .{ I, s.h_seg_w[i], wup, wup, wus, i },
                );
            }
            const sgp: u64 = @as(u64, I) * sg_es;
            const sup: u64 = @as(u64, I) * su_es;
            try out.print(
                alloc,
                "tensor_buffer<fp16, shape=[1, 1, {d}, 1], strides=[{d}, {d}, {d}, 1], interleave_factors=[1, 1, 1, 1]> sg, ",
                .{ I, sgp, sgp, sg_es },
            );
            try out.print(
                alloc,
                "tensor_buffer<fp16, shape=[1, 1, {d}, 1], strides=[{d}, {d}, {d}, 1], interleave_factors=[1, 1, 1, 1]> su, ",
                .{ I, sup, sup, su_es },
            );
            for (0..ds) |i| {
                const wds: u64 = s.wd[0][i].stride;
                const wdp: u64 = @as(u64, H) * wds;
                try out.print(
                    alloc,
                    "tensor_buffer<int8, shape=[1, 1, {d}, {d}], strides=[{d}, {d}, {d}, 1], interleave_factors=[1, 1, 1, 1]> wd{d}, ",
                    .{ H, s.i_seg_w[i], wdp, wdp, wds, i },
                );
            }
            const sdp: u64 = @as(u64, H) * sd_es;
            try out.print(
                alloc,
                "tensor_buffer<fp16, shape=[1, 1, {d}, 1], strides=[{d}, {d}, {d}, 1], interleave_factors=[1, 1, 1, 1]> sd) {{\n",
                .{ H, sdp, sdp, sd_es },
            );

            for (0..hs) |i| {
                try out.print(alloc, "        tensor<int8, [1, 1, {d}, {d}]> x{d}_t = tensor_buffer_to_tensor<ios17>(input = x{d});\n", .{ s.h_seg_w[i], rows, i, i });
            }
            try out.print(alloc, "        tensor<fp16, [1, 1, 1, {d}]> tx_t = tensor_buffer_to_tensor<ios17>(input = tx);\n", .{rows});
            for (0..hs) |i| {
                try out.print(alloc, "        tensor<int8, [1, 1, {d}, {d}]> wg{d}_t = tensor_buffer_to_tensor<ios17>(input = wg{d});\n", .{ I, s.h_seg_w[i], i, i });
                try out.print(alloc, "        tensor<int8, [1, 1, {d}, {d}]> wu{d}_t = tensor_buffer_to_tensor<ios17>(input = wu{d});\n", .{ I, s.h_seg_w[i], i, i });
            }
            try out.print(alloc, "        tensor<fp16, [1, 1, {d}, 1]> sg_t = tensor_buffer_to_tensor<ios17>(input = sg);\n", .{I});
            try out.print(alloc, "        tensor<fp16, [1, 1, {d}, 1]> su_t = tensor_buffer_to_tensor<ios17>(input = su);\n", .{I});
            for (0..ds) |i| {
                try out.print(alloc, "        tensor<int8, [1, 1, {d}, {d}]> wd{d}_t = tensor_buffer_to_tensor<ios17>(input = wd{d});\n", .{ H, s.i_seg_w[i], i, i });
            }
            try out.print(alloc, "        tensor<fp16, [1, 1, {d}, 1]> sd_t = tensor_buffer_to_tensor<ios17>(input = sd);\n", .{H});

            for (0..hs) |i| {
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> x{d}_d = dequantize(input = x{d}_t, scale = fp16(0x1p-7));\n", .{ s.h_seg_w[i], rows, i, i });
            }
            for (0..hs) |i| {
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> wg{d}_d = dequantize(input = wg{d}_t, scale = fp16(0x1p-7));\n", .{ I, s.h_seg_w[i], i, i });
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> gm{d} = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wg{d}_d, y = x{d}_d);\n", .{ I, rows, i, i, i });
            }
            for (1..hs) |i| {
                if (i == 1) {
                    try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> gm_sum1 = add(x = gm0, y = gm1);\n", .{ I, rows });
                } else {
                    try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> gm_sum{d} = add(x = gm_sum{d}, y = gm{d});\n", .{ I, rows, i, i - 1, i });
                }
            }
            if (hs == 1) {
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> gs = mul(x = gm0, y = sg_t);\n", .{ I, rows });
            } else {
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> gs = mul(x = gm_sum{d}, y = sg_t);\n", .{ I, rows, hs - 1 });
            }

            for (0..hs) |i| {
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> wu{d}_d = dequantize(input = wu{d}_t, scale = fp16(0x1p-7));\n", .{ I, s.h_seg_w[i], i, i });
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> um{d} = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wu{d}_d, y = x{d}_d);\n", .{ I, rows, i, i, i });
            }
            for (1..hs) |i| {
                if (i == 1) {
                    try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> um_sum1 = add(x = um0, y = um1);\n", .{ I, rows });
                } else {
                    try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> um_sum{d} = add(x = um_sum{d}, y = um{d});\n", .{ I, rows, i, i - 1, i });
                }
            }
            if (hs == 1) {
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> us = mul(x = um0, y = su_t);\n", .{ I, rows });
            } else {
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> us = mul(x = um_sum{d}, y = su_t);\n", .{ I, rows, hs - 1 });
            }

            try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> gt = mul(x = gs, y = tx_t);\n", .{ I, rows });
            if (s.act_kind == @intFromEnum(ActKind.geglu)) {
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> g_hi = minimum(x = gt, y = fp16(0x1.4p+3));\n", .{ I, rows });
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> g_cl = maximum(x = g_hi, y = fp16(-0x1.4p+3));\n", .{ I, rows });
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> g2 = mul(x = g_cl, y = g_cl);\n", .{ I, rows });
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> g2c = mul(x = g2, y = fp16(0x1.6e4p-5));\n", .{ I, rows });
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> gpoly = add(x = g2c, y = fp16(0x1p+0));\n", .{ I, rows });
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> gku = mul(x = g_cl, y = fp16(0x1.988p-1));\n", .{ I, rows });
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> garg = mul(x = gku, y = gpoly);\n", .{ I, rows });
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> th = tanh(x = garg);\n", .{ I, rows });
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> tp = add(x = th, y = fp16(0x1p+0));\n", .{ I, rows });
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> gh = mul(x = gt, y = fp16(0x1p-1));\n", .{ I, rows });
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> gelu = mul(x = gh, y = tp);\n", .{ I, rows });
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> h = mul(x = gelu, y = us);\n", .{ I, rows });
            } else {
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> gh = mul(x = gt, y = fp16(0x1p-1));\n", .{ I, rows });
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> th = tanh(x = gh);\n", .{ I, rows });
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> tp = add(x = th, y = fp16(0x1p+0));\n", .{ I, rows });
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> silu = mul(x = gh, y = tp);\n", .{ I, rows });
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> h = mul(x = silu, y = us);\n", .{ I, rows });
            }

            try out.print(alloc, "        tensor<fp16, [1, {d}, 1, {d}]> h4 = reshape(x = h, shape = tensor<int32, [4]>([1, {d}, 1, {d}]));\n", .{ I, rows, I, rows });
            try out.print(alloc, "        tensor<fp16, [{d}, 512, 1, 1]> rotation = const()[name = string(\"rotation\"), val = tensor<fp16, [{d}, 512, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64(64)))];\n", .{ I, I });
            try out.print(alloc, "        tensor<fp16, [1, {d}, 1, {d}]> hr4 = conv(dilations = tensor<int32, [2]>([1, 1]), groups = int32({d}), pad = tensor<int32, [4]>([0, 0, 0, 0]), pad_type = string(\"valid\"), strides = tensor<int32, [2]>([1, 1]), weight = rotation, x = h4);\n", .{ I, rows, I / ANE_FFN_ROT });
            try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> hr = reshape(x = hr4, shape = tensor<int32, [4]>([1, 1, {d}, {d}]));\n", .{ I, rows, I, rows });
            try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> habs = abs(x = hr);\n", .{ I, rows });
            try out.print(alloc, "        tensor<fp16, [1, 1, 1, {d}]> peak = reduce_max(x = habs, axes = tensor<int32, [1]>([2]), keep_dims = bool(true));\n", .{rows});
            try out.print(alloc, "        tensor<fp16, [1, 1, 1, {d}]> floor = maximum(x = peak, y = fp16(0x1p-9));\n", .{rows});
            try out.print(alloc, "        tensor<fp16, [1, 1, 1, {d}]> inverse = real_div(x = fp16(0x1.fcp+6), y = floor);\n", .{rows});
            try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> hs = mul(x = hr, y = inverse);\n", .{ I, rows });
            try out.print(alloc, "        tensor<int8, [1, 1, {d}, {d}]> hq = quantize(input = hs, scale = fp16(1), output_dtype = string(\"int8\"));\n", .{ I, rows });
            try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> hd = dequantize(input = hq, scale = fp16(0x1p-7));\n", .{ I, rows });
            try out.print(alloc, "        tensor<fp16, [1, 1, 1, {d}]> hscale = mul(x = floor, y = fp16(0x1.0204081020408p+0));\n", .{rows});

            for (0..ds) |i| {
                const sw = s.i_seg_w[i];
                if (ds == 1) {
                    try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> wd0_d = dequantize(input = wd0_t, scale = fp16(0x1p-7));\n", .{ H, sw });
                    try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> dm0 = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wd0_d, y = hd);\n", .{ H, rows });
                } else {
                    try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> hd{d} = slice_by_size(x = hd, begin = tensor<int32, [4]>([0, 0, {d}, 0]), size = tensor<int32, [4]>([1, 1, {d}, {d}]));\n", .{ sw, rows, i, i * ANE_FFN_SEG, sw, rows });
                    try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> wd{d}_d = dequantize(input = wd{d}_t, scale = fp16(0x1p-7));\n", .{ H, sw, i, i });
                    try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> dm{d} = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wd{d}_d, y = hd{d});\n", .{ H, rows, i, i, i });
                }
            }
            for (1..ds) |i| {
                if (i == 1) {
                    try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> dm_sum1 = add(x = dm0, y = dm1);\n", .{ H, rows });
                } else {
                    try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> dm_sum{d} = add(x = dm_sum{d}, y = dm{d});\n", .{ H, rows, i, i - 1, i });
                }
            }
            if (ds == 1) {
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> ds = mul(x = dm0, y = sd_t);\n", .{ H, rows });
            } else {
                try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> ds = mul(x = dm_sum{d}, y = sd_t);\n", .{ H, rows, ds - 1 });
            }
            try out.print(alloc, "        tensor<fp16, [1, 1, {d}, {d}]> yt = concat(axis = int32(2), interleave = bool(false), values = (ds, hscale));\n", .{ H + 1, rows });
            try out.print(alloc, "        tensor_buffer<fp16, shape=[1, 1, {d}, {d}], strides=[{d}, {d}, {d}, 1], interleave_factors=[1, 1, 1, 1]> y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>([{d}, {d}, {d}, 1]));\n", .{ H + 1, rows, y_plane, y_plane, y_es, y_plane, y_plane, y_es });
            try out.appendSlice(alloc, "    } -> (y);\n");
        }
        try out.appendSlice(alloc, "}\n");
        return out.toOwnedSlice(alloc);
    }

    fn loadProgram(s: *AneSplitImpl, mil_in: ?[*]const u8, mil_len_in: usize) bool {
        const alloc = std.heap.c_allocator;
        var gen_mil: ?[]u8 = null;
        defer if (gen_mil) |g| alloc.free(g);

        var mil_ptr: [*]const u8 = undefined;
        var mil_len: usize = 0;
        if (mil_in != null and mil_len_in > 0) {
            mil_ptr = mil_in.?;
            mil_len = mil_len_in;
        } else {
            const g = generateMil(alloc, s) catch return false;
            gen_mil = g;
            mil_ptr = g.ptr;
            mil_len = g.len;
        }

        const rot = buildRotationBlob(alloc, s.inter) catch return false;
        defer alloc.free(rot);

        var tag_buf: [128]u8 = undefined;
        const suffix: []const u8 = if (s.act_kind == @intFromEnum(ActKind.geglu)) "-geglu" else "";
        const cache_tag = std.fmt.bufPrintZ(
            &tag_buf,
            "dmlx-ane-ffn-{d}-{d}-{d}-{d}-{d}{s}",
            .{ s.hidden, s.inter, s.min_rows, s.row_step, s.num_funcs, suffix },
        ) catch return false;

        s.model = ane_c.dmlx_ane_shim_compile_load(
            cache_tag.ptr,
            "ane_split",
            mil_ptr,
            mil_len,
            rot.ptr,
            rot.len,
            QOS_USER_INTERACTIVE,
        ) orelse return false;

        var prefix_buf: [32]u8 = undefined;
        const proc_prefix = std.fmt.bufPrintZ(&prefix_buf, "ffn{d}", .{s.inter}) catch return false;
        var discovered: u32 = 0;
        if (ane_c.dmlx_ane_shim_discover_procedures(
            s.model.?,
            proc_prefix.ptr,
            ANE_FFN_MAX_FUNCS,
            &s.function_rows,
            &discovered,
        ) != 0) {
            return false;
        }
        if (discovered != s.num_funcs) {
            std.debug.print("[ane_split] program has {d} functions, want {d}\n", .{ discovered, s.num_funcs });
            return false;
        }
        var name_bufs: [ANE_FFN_MAX_NAMES][8]u8 = undefined;
        var names: [ANE_FFN_MAX_NAMES][*:0]const u8 = undefined;
        for (0..s.names_count) |i| {
            names[i] = s.nameAt(@intCast(i), &name_bufs[i]);
        }
        for (0..s.num_funcs) |f| {
            const expected: u32 = s.min_rows + @as(u32, @intCast(f)) * s.row_step;
            if (s.function_rows[f] != expected) return false;
            var pbuf: [64]u8 = undefined;
            const pname = std.fmt.bufPrintZ(&pbuf, "ffn{d}_{d}", .{ s.inter, s.function_rows[f] }) catch return false;
            s.procs[f] = ane_c.dmlx_ane_shim_resolve_procedure(s.model.?, pname.ptr, &names, s.names_count) orelse return false;
        }
        return true;
    }

    fn packMtlBuf(
        s: *AneSplitImpl,
        half: usize,
        xb: *anyopaque,
        xo: usize,
        rows: u32,
        cb: *anyopaque,
        in_is_f16: u32,
    ) c_int {
        if (rows == 0 or rows > s.max_rows) return -1;
        var f: usize = 0;
        while (f < s.num_funcs and s.function_rows[f] < rows) : (f += 1) {}
        if (f >= s.num_funcs) return -1;
        const pack_rows = s.function_rows[f];

        var p = PackParams{
            .rows = pack_rows,
            .valid = rows,
            .hidden = s.hidden,
            .h_segs = s.h_segs,
            .in_is_f16 = in_is_f16,
        };
        for (0..s.h_segs) |k| p.x_stride[k] = s.x[half][k].stride;

        const enc = mtl.dmlx_mtl_enc_compute(cb, 0) orelse return -1;
        defer mtl.dmlx_mtl_release(enc);

        if ((pack_rows & 31) == 0 and (s.hidden & 31) == 0 and s.pack_scale != null and s.pack_tile != null) {
            mtl.dmlx_mtl_enc_set_pso(enc, s.pack_scale);
            mtl.dmlx_mtl_enc_set_buf(enc, xb, xo, 0);
            mtl.dmlx_mtl_enc_set_bytes(enc, &p, @sizeOf(PackParams), 1);
            mtl.dmlx_mtl_enc_set_buf(enc, s.tx[half].mtl_buf, 0, 2);
            mtl.dmlx_mtl_enc_set_buf(enc, s.pack_inv[half], 0, 3);
            mtl.dmlx_mtl_enc_dispatch_tg(enc, pack_rows, 1, 1, 256, 1, 1);

            mtl.dmlx_mtl_enc_set_pso(enc, s.pack_tile);
            mtl.dmlx_mtl_enc_set_buf(enc, xb, xo, 0);
            mtl.dmlx_mtl_enc_set_bytes(enc, &p, @sizeOf(PackParams), 1);
            mtl.dmlx_mtl_enc_set_buf(enc, s.pack_inv[half], 0, 2);
            for (0..4) |k| {
                const idx = if (k < s.h_segs) k else s.h_segs - 1;
                mtl.dmlx_mtl_enc_set_buf(enc, s.x[half][idx].mtl_buf, 0, @intCast(3 + k));
            }
            mtl.dmlx_mtl_enc_dispatch_tg(enc, pack_rows / 32, s.hidden / 32, 1, 32, 8, 1);
        } else {
            mtl.dmlx_mtl_enc_set_pso(enc, s.pack);
            mtl.dmlx_mtl_enc_set_buf(enc, xb, xo, 0);
            mtl.dmlx_mtl_enc_set_bytes(enc, &p, @sizeOf(PackParams), 1);
            for (0..4) |k| {
                const idx = if (k < s.h_segs) k else s.h_segs - 1;
                mtl.dmlx_mtl_enc_set_buf(enc, s.x[half][idx].mtl_buf, 0, @intCast(2 + k));
            }
            mtl.dmlx_mtl_enc_set_buf(enc, s.tx[half].mtl_buf, 0, 6);
            mtl.dmlx_mtl_enc_dispatch_tg(enc, pack_rows, 1, 1, 256, 1, 1);
        }
        mtl.dmlx_mtl_enc_end(enc);
        mtl.dmlx_mtl_cmdbuf_signal_event(cb, s.event[half], s.value[half] + 1);
        return 0;
    }

    fn destroy(s: *AneSplitImpl) void {
        s.gate.drain();
        for (&s.procs) |*p| {
            if (p.*) |ph| {
                ane_c.dmlx_ane_shim_free_procedure(ph);
                p.* = null;
            }
        }
        if (s.model) |m| ane_c.dmlx_ane_shim_destroy(m, QOS_USER_INTERACTIVE);
        for (0..2) |set| {
            for (0..ANE_FFN_MAX_H_SEGS) |k| {
                ane_c.dmlx_ane_shim_free_surface(&s.wg[set][k]);
                ane_c.dmlx_ane_shim_free_surface(&s.wu[set][k]);
            }
            ane_c.dmlx_ane_shim_free_surface(&s.sg[set]);
            ane_c.dmlx_ane_shim_free_surface(&s.su[set]);
            ane_c.dmlx_ane_shim_free_surface(&s.sd[set]);
            for (0..ANE_FFN_MAX_I_SEGS) |i| {
                ane_c.dmlx_ane_shim_free_surface(&s.wd[set][i]);
            }
        }
        for (0..2) |h| {
            for (0..ANE_FFN_MAX_H_SEGS) |k| {
                ane_c.dmlx_ane_shim_free_surface(&s.x[h][k]);
            }
            ane_c.dmlx_ane_shim_free_surface(&s.tx[h]);
            ane_c.dmlx_ane_shim_free_surface(&s.y[h]);
            shim.release(&s.event[h]);
            shim.release(&s.pack_inv[h]);
        }
        shim.release(&s.order);
        for (s.weights) |*wb| shim.release(wb);
        const alloc = std.heap.c_allocator;
        if (s.weights.len > 0) alloc.free(s.weights);
        if (s.offsets.len > 0) alloc.free(s.offsets);
        shim.release(&s.requant_rows);
        shim.release(&s.requant_down);
        shim.release(&s.stage_plain);
        shim.release(&s.stage_rot);
        shim.release(&s.row_scales);
        shim.release(&s.pack);
        shim.release(&s.pack_scale);
        shim.release(&s.pack_tile);
        shim.release(&s.dev);
        s.gate.deinit();
        alloc.destroy(s);
    }
};

fn fromHandle(s: ?*AneSplit) ?*AneSplitImpl {
    return @ptrCast(@alignCast(s orelse return null));
}

fn fromConstHandle(s: ?*const AneSplit) ?*const AneSplitImpl {
    return @ptrCast(@alignCast(s orelse return null));
}

fn failDestroy(s: *AneSplitImpl) ?*AneSplit {
    s.destroy();
    return null;
}

pub export fn ane_split_create_dims_strided_act(
    gate_opt: ?[*]const DmlxAneQ4View,
    up_opt: ?[*]const DmlxAneQ4View,
    down_opt: ?[*]const DmlxAneQ4View,
    layers_in: c_int,
    hidden_dim: u32,
    inter_dim: u32,
    full_inter_in: u32,
    min_r_in: u32,
    row_step_in: u32,
    num_funcs_in: u32,
    act_kind: i32,
    mil: ?[*]const u8,
    mil_len: usize,
) callconv(.c) ?*AneSplit {
    const gate = gate_opt orelse return null;
    const up = up_opt orelse return null;
    const down = down_opt orelse return null;
    if (layers_in <= 0) return null;
    if (hidden_dim < 256 or hidden_dim > ANE_FFN_SEG * ANE_FFN_MAX_H_SEGS or (hidden_dim % 256) != 0) return null;
    if (inter_dim < ANE_FFN_ROT or inter_dim > ANE_FFN_SEG * ANE_FFN_MAX_I_SEGS or (inter_dim % ANE_FFN_ROT) != 0) return null;
    const full_inter = if (full_inter_in == 0) inter_dim else full_inter_in;
    if (full_inter < inter_dim or (full_inter & 63) != 0) return null;
    const min_r = if (min_r_in == 0) ANE_SPLIT_MIN_ROWS else min_r_in;
    const row_step = if (row_step_in == 0) ANE_SPLIT_ROW_STEP else row_step_in;
    const num_funcs = if (num_funcs_in == 0) ANE_SPLIT_FUNCTIONS else num_funcs_in;
    if (num_funcs > ANE_FFN_MAX_FUNCS) return null;
    if (act_kind != @intFromEnum(ActKind.silu) and act_kind != @intFromEnum(ActKind.geglu)) return null;

    if (!ane.available()) {
        std.debug.print("[ane_split] AppleNeuralEngine interface check failed\n", .{});
        return null;
    }

    const alloc = std.heap.c_allocator;
    const s = alloc.create(AneSplitImpl) catch return null;
    s.* = .{
        .layers = @intCast(layers_in),
        .hidden = hidden_dim,
        .inter = inter_dim,
        .full_inter = full_inter,
        .act_kind = act_kind,
        .min_rows = min_r,
        .row_step = row_step,
        .num_funcs = num_funcs,
        .max_rows = min_r + (num_funcs - 1) * row_step,
        .scales_per_layer = 2 * inter_dim + hidden_dim,
    };
    s.h_segs = (hidden_dim + ANE_FFN_SEG - 1) / ANE_FFN_SEG;
    s.down_segs = (inter_dim + ANE_FFN_SEG - 1) / ANE_FFN_SEG;
    for (0..s.h_segs) |i| {
        s.h_seg_w[i] = if (i + 1 < s.h_segs) ANE_FFN_SEG else (hidden_dim - ANE_FFN_SEG * (s.h_segs - 1));
    }
    for (0..s.down_segs) |i| {
        s.i_seg_w[i] = if (i + 1 < s.down_segs) ANE_FFN_SEG else (inter_dim - ANE_FFN_SEG * (s.down_segs - 1));
    }
    s.names_count = 3 * s.h_segs + s.down_segs + 4;

    s.dev = mtl.dmlx_mtl_create_default_device() orelse return failDestroy(s);
    const lib = shim.compileLibrary(s.dev.?, shaders.dmlx_shader_ane_split(), false, true, 0, 0, "ane_split") orelse
        return failDestroy(s);
    defer mtl.dmlx_mtl_release(lib);

    s.requant_rows = shim.makePsoBoolConst(s.dev.?, lib, "requant", 0, false, "ane_split");
    s.requant_down = shim.makePsoBoolConst(s.dev.?, lib, "requant", 0, true, "ane_split");
    s.stage_plain = shim.makePsoBoolConst(s.dev.?, lib, "stage", 1, false, "ane_split");
    s.stage_rot = shim.makePsoBoolConst(s.dev.?, lib, "stage", 1, true, "ane_split");
    s.pack = shim.makePso(s.dev.?, lib, "pack", "ane_split");
    s.pack_scale = shim.makePso(s.dev.?, lib, "pack_scale", "ane_split");
    s.pack_tile = shim.makePso(s.dev.?, lib, "pack_tile", "ane_split");
    for (0..2) |h| {
        s.pack_inv[h] = shim.allocBuf(s.dev.?, @as(usize, s.max_rows) * @sizeOf(f32), true);
    }
    if (s.requant_rows == null or s.requant_down == null or s.stage_plain == null or s.stage_rot == null or
        s.pack == null or s.pack_scale == null or s.pack_tile == null or
        s.pack_inv[0] == null or s.pack_inv[1] == null)
    {
        return failDestroy(s);
    }

    s.weights = alloc.alloc(?*anyopaque, s.layers * 9) catch return failDestroy(s);
    @memset(s.weights, null);
    s.offsets = alloc.alloc(usize, s.layers * 9) catch return failDestroy(s);
    @memset(s.offsets, 0);

    for (0..s.layers) |l| {
        const ptrs = [9]?*const anyopaque{
            gate[l].w_ptr, gate[l].scales_ptr, gate[l].biases_ptr,
            up[l].w_ptr,   up[l].scales_ptr,   up[l].biases_ptr,
            down[l].w_ptr, down[l].scales_ptr, down[l].biases_ptr,
        };
        const lens = [9]usize{
            gate[l].w_nbytes, gate[l].scales_nbytes, gate[l].biases_nbytes,
            up[l].w_nbytes,   up[l].scales_nbytes,   up[l].biases_nbytes,
            down[l].w_nbytes, down[l].scales_nbytes, down[l].biases_nbytes,
        };
        for (0..9) |k| {
            var off: usize = 0;
            const b = mtl.dmlx_mtl_wrap_nocopy(s.dev, ptrs[k], lens[k], &off) orelse return failDestroy(s);
            s.weights[l * 9 + k] = b;
            s.offsets[l * 9 + k] = off;
        }
    }

    for (0..2) |set| {
        for (0..s.h_segs) |k| {
            if (ane_c.dmlx_ane_shim_make_surface(s.dev, s.inter, s.h_seg_w[k], 1, &s.wg[set][k]) != 0) return failDestroy(s);
            if (ane_c.dmlx_ane_shim_make_surface(s.dev, s.inter, s.h_seg_w[k], 1, &s.wu[set][k]) != 0) return failDestroy(s);
        }
        if (ane_c.dmlx_ane_shim_make_surface(s.dev, s.inter, 1, 0, &s.sg[set]) != 0) return failDestroy(s);
        if (ane_c.dmlx_ane_shim_make_surface(s.dev, s.inter, 1, 0, &s.su[set]) != 0) return failDestroy(s);
        if (ane_c.dmlx_ane_shim_make_surface(s.dev, s.hidden, 1, 0, &s.sd[set]) != 0) return failDestroy(s);
        for (0..s.down_segs) |i| {
            if (ane_c.dmlx_ane_shim_make_surface(s.dev, s.hidden, s.i_seg_w[i], 1, &s.wd[set][i]) != 0) return failDestroy(s);
        }
    }
    for (0..2) |h| {
        for (0..s.h_segs) |k| {
            if (ane_c.dmlx_ane_shim_make_surface(s.dev, s.h_seg_w[k], s.max_rows, 1, &s.x[h][k]) != 0) return failDestroy(s);
        }
        if (ane_c.dmlx_ane_shim_make_surface(s.dev, 1, s.max_rows, 0, &s.tx[h]) != 0) return failDestroy(s);
        if (ane_c.dmlx_ane_shim_make_surface(s.dev, s.hidden + 1, s.max_rows, 0, &s.y[h]) != 0) return failDestroy(s);
        s.event[h] = mtl.dmlx_mtl_shared_event_create(s.dev) orelse return failDestroy(s);
    }
    s.order = mtl.dmlx_mtl_shared_event_create(s.dev) orelse return failDestroy(s);

    if (!s.computeRowScales() or !s.loadProgram(mil, mil_len)) {
        return failDestroy(s);
    }
    return @ptrCast(s);
}

pub export fn ane_split_create_dims_strided(
    gate: ?[*]const DmlxAneQ4View,
    up: ?[*]const DmlxAneQ4View,
    down: ?[*]const DmlxAneQ4View,
    layers: c_int,
    hidden_dim: u32,
    inter_dim: u32,
    full_inter_dim: u32,
    min_r: u32,
    row_step: u32,
    num_funcs: u32,
    mil: ?[*]const u8,
    mil_len: usize,
) callconv(.c) ?*AneSplit {
    return ane_split_create_dims_strided_act(
        gate,
        up,
        down,
        layers,
        hidden_dim,
        inter_dim,
        full_inter_dim,
        min_r,
        row_step,
        num_funcs,
        @intFromEnum(ActKind.silu),
        mil,
        mil_len,
    );
}

pub export fn ane_split_create_dims(
    gate: ?[*]const DmlxAneQ4View,
    up: ?[*]const DmlxAneQ4View,
    down: ?[*]const DmlxAneQ4View,
    layers: c_int,
    hidden_dim: u32,
    inter_dim: u32,
    min_r: u32,
    row_step: u32,
    num_funcs: u32,
    mil: ?[*]const u8,
    mil_len: usize,
) callconv(.c) ?*AneSplit {
    return ane_split_create_dims_strided(
        gate,
        up,
        down,
        layers,
        hidden_dim,
        inter_dim,
        inter_dim,
        min_r,
        row_step,
        num_funcs,
        mil,
        mil_len,
    );
}

pub export fn ane_split_create(
    gate_opt: ?[*]const q38_nv.Qwen38Q4View,
    up_opt: ?[*]const q38_nv.Qwen38Q4View,
    down_opt: ?[*]const q38_nv.Qwen38Q4View,
    layers_in: c_int,
    mil: ?[*]const u8,
    mil_len: usize,
) callconv(.c) ?*AneSplit {
    const gate = gate_opt orelse return null;
    const up = up_opt orelse return null;
    const down = down_opt orelse return null;
    if (layers_in <= 0) return null;
    const alloc = std.heap.c_allocator;
    const n: usize = @intCast(layers_in);
    const gv = alloc.alloc(DmlxAneQ4View, n) catch return null;
    defer alloc.free(gv);
    const uv = alloc.alloc(DmlxAneQ4View, n) catch return null;
    defer alloc.free(uv);
    const dv = alloc.alloc(DmlxAneQ4View, n) catch return null;
    defer alloc.free(dv);

    for (0..n) |l| {
        gv[l] = .{
            .w_ptr = gate[l].w.ptr,
            .w_nbytes = gate[l].w.nbytes,
            .scales_ptr = gate[l].scales.ptr,
            .scales_nbytes = gate[l].scales.nbytes,
            .biases_ptr = gate[l].biases.ptr,
            .biases_nbytes = gate[l].biases.nbytes,
        };
        uv[l] = .{
            .w_ptr = up[l].w.ptr,
            .w_nbytes = up[l].w.nbytes,
            .scales_ptr = up[l].scales.ptr,
            .scales_nbytes = up[l].scales.nbytes,
            .biases_ptr = up[l].biases.ptr,
            .biases_nbytes = up[l].biases.nbytes,
        };
        dv[l] = .{
            .w_ptr = down[l].w.ptr,
            .w_nbytes = down[l].w.nbytes,
            .scales_ptr = down[l].scales.ptr,
            .scales_nbytes = down[l].scales.nbytes,
            .biases_ptr = down[l].biases.ptr,
            .biases_nbytes = down[l].biases.nbytes,
        };
    }
    return ane_split_create_dims(
        gv.ptr,
        uv.ptr,
        dv.ptr,
        layers_in,
        5120,
        17408,
        ANE_SPLIT_MIN_ROWS,
        ANE_SPLIT_ROW_STEP,
        ANE_SPLIT_FUNCTIONS,
        mil,
        mil_len,
    );
}

pub export fn ane_split_destroy(s_opt: ?*AneSplit) callconv(.c) void {
    const s = fromHandle(s_opt) orelse return;
    s.destroy();
}

pub export fn ane_split_prepare(
    s_opt: ?*AneSplit,
    layer_in: c_int,
    set_in: c_int,
    command_buffer: ?*anyopaque,
) callconv(.c) c_int {
    const s = fromHandle(s_opt) orelse return -1;
    const cb = command_buffer orelse return -1;
    if (layer_in < 0 or @as(usize, @intCast(layer_in)) >= s.layers or set_in < 0 or set_in > 1) return -1;
    const layer: usize = @intCast(layer_in);
    const set: usize = @intCast(set_in);

    // Gate, up, and down write disjoint IOSurfaces so concurrent dispatch overlaps all three.
    const enc = mtl.dmlx_mtl_enc_compute(cb, 1) orelse return -1;
    defer mtl.dmlx_mtl_release(enc);

    const base = layer * @as(usize, s.scales_per_layer) * 2;
    var p = StageParams{
        .wq_stride = s.hidden / 8,
        .sb_stride = s.hidden / 64,
        .out_stride0 = s.wg[set][0].stride,
        .out_stride_last = s.wg[set][s.h_segs - 1].stride,
        .scale_stride = s.sg[set].stride / 2,
        .rot = 0,
        .n_segs = s.h_segs,
    };
    s.encodeStage(enc, layer * 9, p, base, s.sg[set], s.wg[set][0..s.h_segs], s.inter, s.hidden / 256);

    p.out_stride0 = s.wu[set][0].stride;
    p.out_stride_last = s.wu[set][s.h_segs - 1].stride;
    p.scale_stride = s.su[set].stride / 2;
    s.encodeStage(enc, layer * 9 + 3, p, base + @as(usize, s.inter) * 2, s.su[set], s.wu[set][0..s.h_segs], s.inter, s.hidden / 256);

    const d = StageParams{
        .wq_stride = s.full_inter / 8,
        .sb_stride = s.full_inter / 64,
        .out_stride0 = s.wd[set][0].stride,
        .out_stride_last = s.wd[set][s.down_segs - 1].stride,
        .scale_stride = s.sd[set].stride / 2,
        .rot = 1,
        .n_segs = s.down_segs,
    };
    s.encodeStage(enc, layer * 9 + 6, d, base + @as(usize, s.inter) * 4, s.sd[set], s.wd[set][0..s.down_segs], s.hidden, s.inter / ANE_FFN_ROT);

    mtl.dmlx_mtl_enc_end(enc);
    return 0;
}

pub export fn ane_split_pack_buf(
    s_opt: ?*AneSplit,
    half_in: c_int,
    x_mtl_buf: ?*anyopaque,
    x_off: usize,
    rows_in: c_int,
    command_buffer: ?*anyopaque,
) callconv(.c) c_int {
    const s = fromHandle(s_opt) orelse return -1;
    const xb = x_mtl_buf orelse return -1;
    const cb = command_buffer orelse return -1;
    if (half_in < 0 or half_in > 1 or rows_in <= 0) return -1;
    return s.packMtlBuf(@intCast(half_in), xb, x_off, @intCast(rows_in), cb, 0);
}

pub export fn ane_split_pack_buf_f16(
    s_opt: ?*AneSplit,
    half_in: c_int,
    x_mtl_buf: ?*anyopaque,
    x_off: usize,
    rows_in: c_int,
    command_buffer: ?*anyopaque,
) callconv(.c) c_int {
    const s = fromHandle(s_opt) orelse return -1;
    const xb = x_mtl_buf orelse return -1;
    const cb = command_buffer orelse return -1;
    if (half_in < 0 or half_in > 1 or rows_in <= 0) return -1;
    return s.packMtlBuf(@intCast(half_in), xb, x_off, @intCast(rows_in), cb, 1);
}

pub export fn ane_split_queue(s_opt: ?*AneSplit, half_in: c_int, set_in: c_int, rows_in: c_int) callconv(.c) c_int {
    const s = fromHandle(s_opt) orelse return -1;
    if (half_in < 0 or half_in > 1 or set_in < 0 or set_in > 1 or rows_in <= 0 or
        @as(u32, @intCast(rows_in)) > s.max_rows or s.failed.load(.acquire) != 0)
    {
        return -1;
    }
    const half: usize = @intCast(half_in);
    const set: usize = @intCast(set_in);
    const rows: u32 = @intCast(rows_in);
    var f: usize = 0;
    while (f < s.num_funcs and s.function_rows[f] < rows) : (f += 1) {}
    if (f >= s.num_funcs) return -1;
    const proc = s.procs[f] orelse return -1;

    var inputs: [ANE_FFN_MAX_NAMES]ane_c.DmlxAneSurfaceHandle = undefined;
    for (0..s.names_count) |i| {
        inputs[i] = s.surfFor(half, set, @intCast(i));
    }

    const base = s.value[half];
    s.value[half] = base + 2;
    s.gate.acquire();
    const rc = ane_c.dmlx_ane_shim_eval_proc_async_events(
        proc,
        &inputs,
        s.names_count,
        &s.y[half],
        s.event[half],
        base + 1,
        base + 2,
        20,
        QOS_USER_INTERACTIVE,
        &AneSplitImpl.onComplete,
        s,
    );
    return if (rc == 0) 0 else -1;
}

pub export fn ane_split_encode_wait(
    s_opt: ?*AneSplit,
    half_in: c_int,
    command_buffer: ?*anyopaque,
) callconv(.c) c_int {
    const s = fromHandle(s_opt) orelse return -1;
    const cb = command_buffer orelse return -1;
    if (half_in < 0 or half_in > 1) return -1;
    const half: usize = @intCast(half_in);
    mtl.dmlx_mtl_cmdbuf_wait_event(cb, s.event[half], s.value[half]);
    return 0;
}

pub export fn ane_split_failed(s_opt: ?*AneSplit) callconv(.c) c_int {
    const s = fromHandle(s_opt) orelse return 1;
    return s.failed.load(.acquire);
}

pub export fn ane_split_output(s_opt: ?*AneSplit, half_in: c_int, bytes_opt: ?*usize) callconv(.c) ?*anyopaque {
    const s = fromHandle(s_opt) orelse return null;
    if (half_in < 0 or half_in > 1) return null;
    const half: usize = @intCast(half_in);
    if (bytes_opt) |b| b.* = mtl.dmlx_mtl_buf_length(s.y[half].mtl_buf);
    return s.y[half].host_ptr;
}

pub export fn ane_split_tx(s_opt: ?*AneSplit, half_in: c_int, bytes_opt: ?*usize) callconv(.c) ?*anyopaque {
    const s = fromHandle(s_opt) orelse return null;
    if (half_in < 0 or half_in > 1) return null;
    const half: usize = @intCast(half_in);
    if (bytes_opt) |b| b.* = mtl.dmlx_mtl_buf_length(s.tx[half].mtl_buf);
    return s.tx[half].host_ptr;
}

pub export fn ane_split_output_buf(s_opt: ?*AneSplit, half_in: c_int) callconv(.c) ?*anyopaque {
    const s = fromHandle(s_opt) orelse return null;
    if (half_in < 0 or half_in > 1) return null;
    return s.y[@intCast(half_in)].mtl_buf;
}

pub export fn ane_split_output_stride(s_opt: ?*AneSplit, half_in: c_int) callconv(.c) u32 {
    const s = fromHandle(s_opt) orelse return 0;
    if (half_in < 0 or half_in > 1) return 0;
    return s.y[@intCast(half_in)].stride / 2;
}

pub export fn ane_split_tx_buf(s_opt: ?*AneSplit, half_in: c_int) callconv(.c) ?*anyopaque {
    const s = fromHandle(s_opt) orelse return null;
    if (half_in < 0 or half_in > 1) return null;
    return s.tx[@intCast(half_in)].mtl_buf;
}

pub export fn ane_split_inter(s_opt: ?*const AneSplit) callconv(.c) u32 {
    const s = fromConstHandle(s_opt) orelse return 0;
    return s.inter;
}

pub export fn ane_split_run_sync(
    s_opt: ?*AneSplit,
    layer: c_int,
    x_mtl_buf: ?*anyopaque,
    x_off: usize,
    rows: c_int,
) callconv(.c) c_int {
    const s = fromHandle(s_opt) orelse return -1;
    if (x_mtl_buf == null) return -1;
    const q = mtl.dmlx_mtl_create_queue(s.dev) orelse return -1;
    defer mtl.dmlx_mtl_release(q);
    const cb = mtl.dmlx_mtl_cmdbuf_create(q, 0) orelse return -1;
    defer mtl.dmlx_mtl_release(cb);

    if (ane_split_prepare(s_opt, layer, 0, cb) != 0) return -1;
    if (ane_split_pack_buf(s_opt, 0, x_mtl_buf, x_off, rows, cb) != 0) return -1;
    mtl.dmlx_mtl_cmdbuf_commit(cb);

    if (ane_split_queue(s_opt, 0, 0, rows) != 0) {
        mtl.dmlx_mtl_cmdbuf_wait(cb);
        return -1;
    }
    const cb_wait = mtl.dmlx_mtl_cmdbuf_create(q, 0) orelse {
        mtl.dmlx_mtl_cmdbuf_wait(cb);
        return -1;
    };
    defer mtl.dmlx_mtl_release(cb_wait);

    if (ane_split_encode_wait(s_opt, 0, cb_wait) != 0) {
        mtl.dmlx_mtl_cmdbuf_wait(cb);
        return -1;
    }
    if (mtl.dmlx_mtl_cmdbuf_commit_and_wait(cb_wait, "ane_split_run_sync") != 0 or ane_split_failed(s_opt) != 0) {
        return -1;
    }
    return 0;
}

pub const TwoHalfSplit = struct { na: i32, nb: i32 };

/// Splits `total` rows into two balanced halves `(na, nb)` for 2-half ANE
/// ping-pong prefill, aligning `na` to 64 when doing so avoids an extra
/// 64-row Metal tile.
pub fn splitTwoHalves(total: i32, max_half: i32) ?TwoHalfSplit {
    var na: i32 = @divTrunc(total + 1, 2);
    var nb: i32 = total - na;
    if (@divTrunc(na + 63, 64) + @divTrunc(nb + 63, 64) > @divTrunc(total + 63, 64)) {
        const na_aligned: i32 = @divTrunc(na, 64) * 64;
        const nb_aligned: i32 = total - na_aligned;
        if (na_aligned >= min_rows and nb_aligned <= max_half) {
            na = na_aligned;
            nb = nb_aligned;
        }
    }
    if (na <= 0 or nb <= 0 or na > max_half or nb > max_half) return null;
    return .{ .na = na, .nb = nb };
}

/// Shared GPU FFN tail encoder for columns `[ane_inter .. full_inter)` not
/// covered by ANE. Attempts fused Q4 SwiGLU/GeGLU GEMM first, falling back to
/// caller-supplied `encodeUnfusedAct` if needed, followed by k-strided Q4 down.
pub fn encodeGpuFfnTailQ4(
    prefill_gemm: *prefill_gemm_mod.c_api.DmlxPrefillGemm,
    cb: *anyopaque,
    x_buf: *anyopaque,
    x_off: usize,
    gate_w: vc.BufSlice,
    gate_s: vc.BufSlice,
    gate_b: vc.BufSlice,
    up_w: vc.BufSlice,
    up_s: vc.BufSlice,
    up_b: vc.BufSlice,
    down_w: vc.BufSlice,
    down_s: vc.BufSlice,
    down_b: vc.BufSlice,
    act_buf: *anyopaque,
    out_buf: *anyopaque,
    out_off: usize,
    rows: u32,
    H: u32,
    ane_inter: u32,
    gpu_inter: u32,
    full_inter: u32,
    is_geglu: bool,
    in_is_f16: i32,
    out_is_f32: i32,
    fallback_ctx: anytype,
    comptime encodeUnfusedAct: ?fn (@TypeOf(fallback_ctx), *anyopaque) c_int,
) c_int {
    if (gpu_inter == 0) return 0;
    const enc = mtl.dmlx_mtl_enc_compute(cb, 1) orelse return -1;
    defer {
        mtl.dmlx_mtl_enc_end(enc);
        mtl.dmlx_mtl_release(enc);
    }
    const w_row_off_bytes = @as(usize, ane_inter) * @as(usize, H >> 3) * @sizeOf(u32);
    const sb_row_off_bytes = @as(usize, ane_inter) * @as(usize, H >> 6) * @sizeOf(u16);
    const fused_rc = if (is_geglu)
        prefill_gemm_mod.dmlx_prefill_gemm_encode_geglu_q4_g64(
            prefill_gemm,
            enc,
            x_buf,
            x_off,
            gate_w.buf,
            gate_w.offset + w_row_off_bytes,
            gate_s.buf,
            gate_s.offset + sb_row_off_bytes,
            gate_b.buf,
            gate_b.offset + sb_row_off_bytes,
            up_w.buf,
            up_w.offset + w_row_off_bytes,
            up_s.buf,
            up_s.offset + sb_row_off_bytes,
            up_b.buf,
            up_b.offset + sb_row_off_bytes,
            act_buf,
            0,
            rows,
            gpu_inter,
            H,
            in_is_f16,
            1,
        )
    else
        prefill_gemm_mod.dmlx_prefill_gemm_encode_swiglu_q4_g64(
            prefill_gemm,
            enc,
            x_buf,
            x_off,
            gate_w.buf,
            gate_w.offset + w_row_off_bytes,
            gate_s.buf,
            gate_s.offset + sb_row_off_bytes,
            gate_b.buf,
            gate_b.offset + sb_row_off_bytes,
            up_w.buf,
            up_w.offset + w_row_off_bytes,
            up_s.buf,
            up_s.offset + sb_row_off_bytes,
            up_b.buf,
            up_b.offset + sb_row_off_bytes,
            act_buf,
            0,
            rows,
            gpu_inter,
            H,
            in_is_f16,
            1,
        );
    if (fused_rc != 0) {
        if (encodeUnfusedAct) |fb| {
            if (fb(fallback_ctx, enc) != 0) return -1;
        } else {
            return -1;
        }
    }
    mtl.dmlx_mtl_enc_barrier(enc);
    const down_w_off = down_w.offset + @as(usize, ane_inter >> 3) * @sizeOf(u32);
    const down_s_off = down_s.offset + @as(usize, ane_inter >> 6) * @sizeOf(u16);
    const down_b_off = down_b.offset + @as(usize, ane_inter >> 6) * @sizeOf(u16);
    return prefill_gemm_mod.dmlx_prefill_gemm_encode_q4_g64_kstrided(
        prefill_gemm,
        enc,
        act_buf,
        0,
        down_w.buf,
        down_w_off,
        down_s.buf,
        down_s_off,
        down_b.buf,
        down_b_off,
        out_buf,
        out_off,
        rows,
        H,
        gpu_inter,
        full_inter,
        H,
        0,
        0,
        1,
        out_is_f32,
    );
}

/// Shared 1-half (`nb == 0`) or 2-half (`nb > 0`) ANE ping-pong prefill driver.
/// `Hooks` must provide:
///   - `encodeHalfAttn(ctx, enc, li, half, rows, row_off, is_first_layer) c_int`
///   - `packAndTail(ctx, cb, li, half, rows, row_off) c_int`
///   - `encodeJoin(ctx, enc, li, half, rows, row_off, has_next) void`
///   - `encodeFinal(ctx, enc) c_int`
pub fn runPrefillPipeline(
    ane_inst: *AneSplit,
    queue: *anyopaque,
    n_layers: usize,
    na: i32,
    nb: i32,
    ctx: anytype,
    comptime Hooks: type,
    final_cb_tag: [*:0]const u8,
) c_int {
    const two_halves = nb > 0;
    const half_rows = [2]i32{ na, nb };
    const half_offs = [2]i32{ 0, na };
    const n_halves: usize = if (two_halves) 2 else 1;

    // Layer 0 warmup: prepare weights once, then run attention + pack + queue per half.
    for (0..n_halves) |h| {
        const cb = mtl.dmlx_mtl_cmdbuf_create(queue, 1) orelse return -2;
        defer mtl.dmlx_mtl_release(cb);
        if (h == 0 and ane_split_prepare(ane_inst, 0, 0, cb) != 0) return -1;
        {
            const enc = mtl.dmlx_mtl_enc_compute(cb, 1) orelse return -1;
            const rc = Hooks.encodeHalfAttn(ctx, enc, 0, @intCast(h), half_rows[h], half_offs[h], true);
            mtl.dmlx_mtl_enc_end(enc);
            mtl.dmlx_mtl_release(enc);
            if (rc != 0) return -1;
        }
        if (Hooks.packAndTail(ctx, cb, 0, @intCast(h), half_rows[h], half_offs[h]) != 0) return -1;
        mtl.dmlx_mtl_cmdbuf_commit(cb);
        if (ane_split_queue(ane_inst, @intCast(h), 0, half_rows[h]) != 0) return -1;
    }

    // Ping-pong across layers: join layer `li`, overlap layer `li + 1` attn & ANE.
    for (0..n_layers) |li| {
        const has_next = (li + 1 < n_layers);
        const next_set: c_int = @intCast((li + 1) & 1);
        for (0..n_halves) |h| {
            const is_final_cb = (!has_next and h + 1 == n_halves);
            const cb = mtl.dmlx_mtl_cmdbuf_create(queue, 1) orelse return -2;
            defer mtl.dmlx_mtl_release(cb);
            if (h == 0 and has_next) {
                if (ane_split_prepare(ane_inst, @intCast(li + 1), next_set, cb) != 0) return -1;
            }
            if (ane_split_encode_wait(ane_inst, @intCast(h), cb) != 0) return -1;
            const enc = mtl.dmlx_mtl_enc_compute(cb, 1) orelse return -1;
            Hooks.encodeJoin(ctx, enc, li, @intCast(h), half_rows[h], half_offs[h], has_next);
            if (has_next) {
                const rc = Hooks.encodeHalfAttn(ctx, enc, li + 1, @intCast(h), half_rows[h], half_offs[h], false);
                mtl.dmlx_mtl_enc_end(enc);
                mtl.dmlx_mtl_release(enc);
                if (rc != 0) return -1;
                if (Hooks.packAndTail(ctx, cb, li + 1, @intCast(h), half_rows[h], half_offs[h]) != 0) return -1;
                mtl.dmlx_mtl_cmdbuf_commit(cb);
                if (ane_split_queue(ane_inst, @intCast(h), next_set, half_rows[h]) != 0) return -1;
            } else if (is_final_cb) {
                const rc = Hooks.encodeFinal(ctx, enc);
                mtl.dmlx_mtl_enc_end(enc);
                mtl.dmlx_mtl_release(enc);
                if (rc != 0) return -1;
                if (mtl.dmlx_mtl_cmdbuf_commit_and_wait(cb, final_cb_tag) != 0) return -3;
            } else {
                mtl.dmlx_mtl_enc_end(enc);
                mtl.dmlx_mtl_release(enc);
                mtl.dmlx_mtl_cmdbuf_commit(cb);
            }
        }
    }
    return if (ane_split_failed(ane_inst) != 0) -3 else 0;
}

const f32ToBf16 = vc.f32ToBf16;
const bf16ToF32 = vc.bf16ToF32;

test "DmlxAneFfn dynamic MIL (H=512, I=512) matches CPU FP32 SwiGLU reference" {
    const allocator = std.testing.allocator;
    const h: u32 = 512;
    const inter: u32 = 512;
    const rows: u32 = 128;

    const w_words = h / 8;
    const sb_groups = h / 64;

    var rt = try rt_mod.MetalRuntime.init(0.70);
    defer rt.deinit();

    var prng = std.Random.DefaultPrng.init(4242);
    const rand = prng.random();

    const makeQ4 = struct {
        fn build(r: *rt_mod.MetalRuntime, rng: std.Random, n_out: u32, n_in: u32) !struct {
            w: rt_mod.Buf,
            s: rt_mod.Buf,
            b: rt_mod.Buf,
        } {
            var bw = try r.allocBuf(n_out * (n_in / 8) * 4, false);
            errdefer r.freeBuf(&bw);
            var bs = try r.allocBuf(n_out * (n_in / 64) * 2, false);
            errdefer r.freeBuf(&bs);
            var bb = try r.allocBuf(n_out * (n_in / 64) * 2, false);
            errdefer r.freeBuf(&bb);

            for (bw.asSlice(u32)) |*v| v.* = rng.int(u32);
            for (bs.asSlice(u16)) |*v| v.* = f32ToBf16(0.015 + rng.float(f32) * 0.015);
            for (bb.asSlice(u16)) |*v| v.* = f32ToBf16(-0.15 + (rng.float(f32) - 0.5) * 0.05);
            return .{ .w = bw, .s = bs, .b = bb };
        }
    };

    var gq = try makeQ4.build(&rt, rand, inter, h);
    defer {
        rt.freeBuf(&gq.w);
        rt.freeBuf(&gq.s);
        rt.freeBuf(&gq.b);
    }
    var uq = try makeQ4.build(&rt, rand, inter, h);
    defer {
        rt.freeBuf(&uq.w);
        rt.freeBuf(&uq.s);
        rt.freeBuf(&uq.b);
    }
    var dq = try makeQ4.build(&rt, rand, h, inter);
    defer {
        rt.freeBuf(&dq.w);
        rt.freeBuf(&dq.s);
        rt.freeBuf(&dq.b);
    }

    const gv = [_]DmlxAneQ4View{.{
        .w_ptr = gq.w.constPtr(),
        .w_nbytes = gq.w.nbytes(),
        .scales_ptr = gq.s.constPtr(),
        .scales_nbytes = gq.s.nbytes(),
        .biases_ptr = gq.b.constPtr(),
        .biases_nbytes = gq.b.nbytes(),
    }};
    const uv = [_]DmlxAneQ4View{.{
        .w_ptr = uq.w.constPtr(),
        .w_nbytes = uq.w.nbytes(),
        .scales_ptr = uq.s.constPtr(),
        .scales_nbytes = uq.s.nbytes(),
        .biases_ptr = uq.b.constPtr(),
        .biases_nbytes = uq.b.nbytes(),
    }};
    const dv = [_]DmlxAneQ4View{.{
        .w_ptr = dq.w.constPtr(),
        .w_nbytes = dq.w.nbytes(),
        .scales_ptr = dq.s.constPtr(),
        .scales_nbytes = dq.s.nbytes(),
        .biases_ptr = dq.b.constPtr(),
        .biases_nbytes = dq.b.nbytes(),
    }};

    const ane_inst = ane_split_create_dims(&gv, &uv, &dv, 1, h, inter, rows, rows, 1, null, 0) orelse {
        return error.SkipZigTest;
    };
    defer ane_split_destroy(ane_inst);

    var bx = try rt.allocBuf(rows * h * 2, false);
    defer rt.freeBuf(&bx);
    const x_bf = bx.asSlice(u16);
    for (x_bf) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 0.4);

    try std.testing.expectEqual(@as(c_int, 0), ane_split_run_sync(ane_inst, 0, bx.raw.mtl_buf.?, 0, rows));
    try std.testing.expectEqual(@as(c_int, 0), ane_split_failed(ane_inst));

    var out_bytes: usize = 0;
    const out_ptr: [*]const f16 = @ptrCast(@alignCast(ane_split_output(ane_inst, 0, &out_bytes).?));
    var tx_bytes: usize = 0;
    const tx_ptr: [*]const f16 = @ptrCast(@alignCast(ane_split_tx(ane_inst, 0, &tx_bytes).?));
    const y_stride: usize = ane_split_output_stride(ane_inst, 0);

    const gate_out = try allocator.alloc(f32, inter);
    defer allocator.free(gate_out);
    const up_out = try allocator.alloc(f32, inter);
    defer allocator.free(up_out);
    const h_act = try allocator.alloc(f32, inter);
    defer allocator.free(h_act);

    const gw = gq.w.asConstSlice(u32);
    const gs = gq.s.asConstSlice(u16);
    const gb = gq.b.asConstSlice(u16);
    const uw = uq.w.asConstSlice(u32);
    const us = uq.s.asConstSlice(u16);
    const ub = uq.b.asConstSlice(u16);
    const dw = dq.w.asConstSlice(u32);
    const ds = dq.s.asConstSlice(u16);
    const db = dq.b.asConstSlice(u16);

    for (0..inter) |r| {
        var acc_g: f32 = 0;
        var acc_u: f32 = 0;
        for (0..h) |k| {
            const g = k / 64;
            const word_idx = r * w_words + (k / 8);
            const shift: u5 = @intCast((k % 8) * 4);
            const xv = bf16ToF32(x_bf[k]);
            const qg: f32 = @floatFromInt((gw[word_idx] >> shift) & 0xF);
            const qu: f32 = @floatFromInt((uw[word_idx] >> shift) & 0xF);
            acc_g += xv * (qg * bf16ToF32(gs[r * sb_groups + g]) + bf16ToF32(gb[r * sb_groups + g]));
            acc_u += xv * (qu * bf16ToF32(us[r * sb_groups + g]) + bf16ToF32(ub[r * sb_groups + g]));
        }
        gate_out[r] = acc_g;
        up_out[r] = acc_u;
        const silu_g = acc_g / (1.0 + @exp(-acc_g));
        h_act[r] = silu_g * acc_u;
    }

    const tx0: f32 = @floatCast(tx_ptr[0]);
    const hscale0: f32 = @floatCast(out_ptr[@as(usize, h) * y_stride + 0]);
    const out_scale: f32 = tx0 * hscale0;

    var dot_ab: f64 = 0;
    var norm_a: f64 = 0;
    var norm_b: f64 = 0;
    for (0..h) |r| {
        var ref: f32 = 0;
        for (0..inter) |k| {
            const g = k / 64;
            const word_idx = r * w_words + (k / 8);
            const shift: u5 = @intCast((k % 8) * 4);
            const qd: f32 = @floatFromInt((dw[word_idx] >> shift) & 0xF);
            ref += h_act[k] * (qd * bf16ToF32(ds[r * sb_groups + g]) + bf16ToF32(db[r * sb_groups + g]));
        }
        const got: f32 = @as(f32, @floatCast(out_ptr[r * y_stride + 0])) * out_scale;
        dot_ab += @as(f64, ref) * @as(f64, got);
        norm_a += @as(f64, ref) * @as(f64, ref);
        norm_b += @as(f64, got) * @as(f64, got);
    }
    const cos_sim = dot_ab / (@sqrt(norm_a) * @sqrt(norm_b));
    try std.testing.expect(cos_sim > 0.99);
}

test "DmlxAneFfn dynamic MIL GeGLU (H=768, I=512) matches CPU FP32 reference" {
    const allocator = std.testing.allocator;
    const h: u32 = 768;
    const inter: u32 = 512;
    const rows: u32 = 128;

    const w_words_h = h / 8;
    const sb_groups_h = h / 64;
    const w_words_i = inter / 8;
    const sb_groups_i = inter / 64;

    var rt = try rt_mod.MetalRuntime.init(0.70);
    defer rt.deinit();

    var prng = std.Random.DefaultPrng.init(7777);
    const rand = prng.random();

    const makeQ4 = struct {
        fn build(r: *rt_mod.MetalRuntime, rng: std.Random, n_out: u32, n_in: u32) !struct {
            w: rt_mod.Buf,
            s: rt_mod.Buf,
            b: rt_mod.Buf,
        } {
            var bw = try r.allocBuf(n_out * (n_in / 8) * 4, false);
            errdefer r.freeBuf(&bw);
            var bs = try r.allocBuf(n_out * (n_in / 64) * 2, false);
            errdefer r.freeBuf(&bs);
            var bb = try r.allocBuf(n_out * (n_in / 64) * 2, false);
            errdefer r.freeBuf(&bb);

            for (bw.asSlice(u32)) |*v| v.* = rng.int(u32);
            for (bs.asSlice(u16)) |*v| v.* = f32ToBf16(0.015 + rng.float(f32) * 0.015);
            for (bb.asSlice(u16)) |*v| v.* = f32ToBf16(-0.15 + (rng.float(f32) - 0.5) * 0.05);
            return .{ .w = bw, .s = bs, .b = bb };
        }
    };

    var gq = try makeQ4.build(&rt, rand, inter, h);
    defer {
        rt.freeBuf(&gq.w);
        rt.freeBuf(&gq.s);
        rt.freeBuf(&gq.b);
    }
    var uq = try makeQ4.build(&rt, rand, inter, h);
    defer {
        rt.freeBuf(&uq.w);
        rt.freeBuf(&uq.s);
        rt.freeBuf(&uq.b);
    }
    var dq = try makeQ4.build(&rt, rand, h, inter);
    defer {
        rt.freeBuf(&dq.w);
        rt.freeBuf(&dq.s);
        rt.freeBuf(&dq.b);
    }

    const gv = [_]DmlxAneQ4View{.{
        .w_ptr = gq.w.constPtr(),
        .w_nbytes = gq.w.nbytes(),
        .scales_ptr = gq.s.constPtr(),
        .scales_nbytes = gq.s.nbytes(),
        .biases_ptr = gq.b.constPtr(),
        .biases_nbytes = gq.b.nbytes(),
    }};
    const uv = [_]DmlxAneQ4View{.{
        .w_ptr = uq.w.constPtr(),
        .w_nbytes = uq.w.nbytes(),
        .scales_ptr = uq.s.constPtr(),
        .scales_nbytes = uq.s.nbytes(),
        .biases_ptr = uq.b.constPtr(),
        .biases_nbytes = uq.b.nbytes(),
    }};
    const dv = [_]DmlxAneQ4View{.{
        .w_ptr = dq.w.constPtr(),
        .w_nbytes = dq.w.nbytes(),
        .scales_ptr = dq.s.constPtr(),
        .scales_nbytes = dq.s.nbytes(),
        .biases_ptr = dq.b.constPtr(),
        .biases_nbytes = dq.b.nbytes(),
    }};

    const ane_inst = ane_split_create_dims_strided_act(
        &gv,
        &uv,
        &dv,
        1,
        h,
        inter,
        inter,
        rows,
        rows,
        1,
        @intFromEnum(ActKind.geglu),
        null,
        0,
    ) orelse return error.SkipZigTest;
    defer ane_split_destroy(ane_inst);

    var bx = try rt.allocBuf(rows * h * 2, false);
    defer rt.freeBuf(&bx);
    const x_bf = bx.asSlice(u16);
    for (x_bf) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 0.4);

    try std.testing.expectEqual(@as(c_int, 0), ane_split_run_sync(ane_inst, 0, bx.raw.mtl_buf.?, 0, rows));
    try std.testing.expectEqual(@as(c_int, 0), ane_split_failed(ane_inst));

    var out_bytes: usize = 0;
    const out_ptr: [*]const f16 = @ptrCast(@alignCast(ane_split_output(ane_inst, 0, &out_bytes).?));
    var tx_bytes: usize = 0;
    const tx_ptr: [*]const f16 = @ptrCast(@alignCast(ane_split_tx(ane_inst, 0, &tx_bytes).?));
    const y_stride: usize = ane_split_output_stride(ane_inst, 0);

    const h_act = try allocator.alloc(f32, inter);
    defer allocator.free(h_act);
    const gw = gq.w.asConstSlice(u32);
    const gs = gq.s.asConstSlice(u16);
    const gb = gq.b.asConstSlice(u16);
    const uw = uq.w.asConstSlice(u32);
    const us = uq.s.asConstSlice(u16);
    const ub = uq.b.asConstSlice(u16);
    const dw = dq.w.asConstSlice(u32);
    const ds = dq.s.asConstSlice(u16);
    const db = dq.b.asConstSlice(u16);

    for (0..inter) |r| {
        var acc_g: f32 = 0;
        var acc_u: f32 = 0;
        for (0..h) |k| {
            const g = k / 64;
            const word_idx = r * w_words_h + (k / 8);
            const shift: u5 = @intCast((k % 8) * 4);
            const xv = bf16ToF32(x_bf[k]);
            const qg: f32 = @floatFromInt((gw[word_idx] >> shift) & 0xF);
            const qu: f32 = @floatFromInt((uw[word_idx] >> shift) & 0xF);
            acc_g += xv * (qg * bf16ToF32(gs[r * sb_groups_h + g]) + bf16ToF32(gb[r * sb_groups_h + g]));
            acc_u += xv * (qu * bf16ToF32(us[r * sb_groups_h + g]) + bf16ToF32(ub[r * sb_groups_h + g]));
        }
        const c = std.math.clamp(0.7978845608028654 * (acc_g + 0.044715 * acc_g * acc_g * acc_g), -15.0, 15.0);
        const gelu_g = 0.5 * acc_g * (1.0 + std.math.tanh(c));
        h_act[r] = gelu_g * acc_u;
    }

    const tx0: f32 = @floatCast(tx_ptr[0]);
    const hscale0: f32 = @floatCast(out_ptr[@as(usize, h) * y_stride + 0]);
    const out_scale: f32 = tx0 * hscale0;

    var dot_ab: f64 = 0;
    var norm_a: f64 = 0;
    var norm_b: f64 = 0;
    for (0..h) |r| {
        var ref: f32 = 0;
        for (0..inter) |k| {
            const g = k / 64;
            const word_idx = r * w_words_i + (k / 8);
            const shift: u5 = @intCast((k % 8) * 4);
            const qd: f32 = @floatFromInt((dw[word_idx] >> shift) & 0xF);
            ref += h_act[k] * (qd * bf16ToF32(ds[r * sb_groups_i + g]) + bf16ToF32(db[r * sb_groups_i + g]));
        }
        const got: f32 = @as(f32, @floatCast(out_ptr[r * y_stride + 0])) * out_scale;
        dot_ab += @as(f64, ref) * @as(f64, got);
        norm_a += @as(f64, ref) * @as(f64, ref);
        norm_b += @as(f64, got) * @as(f64, got);
    }
    const cos_sim = dot_ab / (@sqrt(norm_a) * @sqrt(norm_b));
    try std.testing.expect(cos_sim > 0.99);
}

test "AneSplit generateMil multi-segment accumulation chains without self-reference" {
    const allocator = std.testing.allocator;
    var s = AneSplitImpl{
        .hidden = 5376,
        .inter = 20480,
        .full_inter = 21504,
        .h_segs = 3,
        .down_segs = 8,
        .min_rows = 128,
        .row_step = 128,
        .num_funcs = 1,
        .act_kind = @intFromEnum(ActKind.geglu),
    };
    s.h_seg_w = .{ 2560, 2560, 256, 0 };
    s.i_seg_w = .{ 2560, 2560, 2560, 2560, 2560, 2560, 2560, 2560 };
    for (0..3) |i| {
        s.x[0][i].stride = 128;
        s.wg[0][i].stride = s.h_seg_w[i];
        s.wu[0][i].stride = s.h_seg_w[i];
    }
    for (0..8) |i| s.wd[0][i].stride = s.i_seg_w[i];
    s.tx[0].stride = 256;
    s.sg[0].stride = 64;
    s.su[0].stride = 64;
    s.sd[0].stride = 64;
    s.y[0].stride = 256;

    const mil = try AneSplitImpl.generateMil(allocator, &s);
    defer allocator.free(mil);

    try std.testing.expect(std.mem.indexOf(u8, mil, "gm_sum1 = add(x = gm0, y = gm1);") != null);
    try std.testing.expect(std.mem.indexOf(u8, mil, "gm_sum2 = add(x = gm_sum1, y = gm2);") != null);
    try std.testing.expect(std.mem.indexOf(u8, mil, "gs = mul(x = gm_sum2, y = sg_t);") != null);
    try std.testing.expect(std.mem.indexOf(u8, mil, "um_sum2 = add(x = um_sum1, y = um2);") != null);
    try std.testing.expect(std.mem.indexOf(u8, mil, "dm_sum7 = add(x = dm_sum6, y = dm7);") != null);
    try std.testing.expect(std.mem.indexOf(u8, mil, "ds = mul(x = dm_sum7, y = sd_t);") != null);
    try std.testing.expect(std.mem.indexOf(u8, mil, "gm_sum2 = add(x = gm_sum2") == null);
    try std.testing.expect(std.mem.indexOf(u8, mil, "dm_sum2 = add(x = dm_sum2") == null);
}
