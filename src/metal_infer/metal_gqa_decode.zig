// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

//! Pure-Zig Shared GQA FlashDecoding Split-K orchestrator over `metal_shim`.
//! Exports the exact `dmlx_gqa_decode_*` C ABI consumed by native model engines.

const std = @import("std");
const rt_mod = @import("metal_runtime.zig");
const shim = @import("metal_shim.zig");
const shaders = @import("shaders.zig");

const MAX_SPLITS: u32 = 32;
const LOG2E: f32 = 1.4426950408889634;

const DmlxGqaDecodeParams = extern struct {
    kv_len: u32,
    kv_cap: u32,
    n_splits: u32,
    gqa_group: u32,
    scale_log2: f32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const DmlxGqaDecode = struct {
    rt: ?*rt_mod.c_api.DmlxMetalRuntime = null,
    dev: ?*anyopaque = null,
    queue: ?*anyopaque = null,

    pso_bf16_split_128: ?*anyopaque = null,
    pso_bf16_combine_128: ?*anyopaque = null,
    pso_q8_split_128: ?*anyopaque = null,
    pso_q8_combine_128: ?*anyopaque = null,
    pso_bf16_split_256: ?*anyopaque = null,
    pso_bf16_combine_256: ?*anyopaque = null,

    split_out: ?*anyopaque = null,
    split_ml: ?*anyopaque = null,
    split_out_cap: usize = 0,
    split_ml_cap: usize = 0,

    fn deinit(self: *DmlxGqaDecode) void {
        shim.release(&self.split_out);
        shim.release(&self.split_ml);
        shim.release(&self.pso_bf16_combine_256);
        shim.release(&self.pso_bf16_split_256);
        shim.release(&self.pso_q8_combine_128);
        shim.release(&self.pso_q8_split_128);
        shim.release(&self.pso_bf16_combine_128);
        shim.release(&self.pso_bf16_split_128);
        shim.release(&self.queue);
        shim.release(&self.dev);
    }

    fn ensureSplitScratch(self: *DmlxGqaDecode, num_q_heads: u32, head_dim: u32) bool {
        const dev = self.dev orelse return false;
        const need_out: usize = @as(usize, num_q_heads) * @as(usize, MAX_SPLITS) * @as(usize, head_dim) * @sizeOf(f32);
        const need_ml: usize = @as(usize, num_q_heads) * @as(usize, MAX_SPLITS) * 2 * @sizeOf(f32);
        if (need_out > self.split_out_cap or self.split_out == null) {
            const buf = shim.allocBuf(dev, need_out, true) orelse return false;
            shim.release(&self.split_out);
            self.split_out = buf;
            self.split_out_cap = need_out;
        }
        if (need_ml > self.split_ml_cap or self.split_ml == null) {
            const buf = shim.allocBuf(dev, need_ml, true) orelse return false;
            shim.release(&self.split_ml);
            self.split_ml = buf;
            self.split_ml_cap = need_ml;
        }
        return true;
    }
};

fn chooseNSplits(kv_len: u32) u32 {
    const n = (kv_len + 127) / 128;
    return @max(@as(u32, 1), @min(n, MAX_SPLITS));
}

fn createImpl(
    rt: ?*rt_mod.c_api.DmlxMetalRuntime,
    borrowed_dev: ?*anyopaque,
    borrowed_queue: ?*anyopaque,
) ?*DmlxGqaDecode {
    const raw_dev = borrowed_dev orelse return null;
    const raw_queue = borrowed_queue orelse return null;

    const lib = shim.compileLibraryHelpersOnly(raw_dev, shaders.dmlx_shader_metal_gqa_decode(), true, 3, 2, "metal_gqa_decode") orelse return null;
    defer shim.c_api.dmlx_mtl_release(lib);

    const g = std.heap.c_allocator.create(DmlxGqaDecode) catch return null;
    g.* = .{
        .rt = rt,
        .dev = shim.retain(raw_dev),
        .queue = shim.retain(raw_queue),
    };
    errdefer {
        g.deinit();
        std.heap.c_allocator.destroy(g);
    }

    const p0 = shim.makePso(raw_dev, lib, "dmlx_gqa_decode_bf16_split_hd128", "metal_gqa_decode") orelse {
        g.deinit();
        std.heap.c_allocator.destroy(g);
        return null;
    };
    g.pso_bf16_split_128 = p0;
    const p1 = shim.makePso(raw_dev, lib, "dmlx_gqa_decode_bf16_combine_hd128", "metal_gqa_decode") orelse {
        g.deinit();
        std.heap.c_allocator.destroy(g);
        return null;
    };
    g.pso_bf16_combine_128 = p1;
    const p2 = shim.makePso(raw_dev, lib, "dmlx_gqa_decode_q8_split_hd128", "metal_gqa_decode") orelse {
        g.deinit();
        std.heap.c_allocator.destroy(g);
        return null;
    };
    g.pso_q8_split_128 = p2;
    const p3 = shim.makePso(raw_dev, lib, "dmlx_gqa_decode_q8_combine_hd128", "metal_gqa_decode") orelse {
        g.deinit();
        std.heap.c_allocator.destroy(g);
        return null;
    };
    g.pso_q8_combine_128 = p3;
    const p4 = shim.makePso(raw_dev, lib, "dmlx_gqa_decode_bf16_split_hd256", "metal_gqa_decode") orelse {
        g.deinit();
        std.heap.c_allocator.destroy(g);
        return null;
    };
    g.pso_bf16_split_256 = p4;
    const p5 = shim.makePso(raw_dev, lib, "dmlx_gqa_decode_bf16_combine_hd256", "metal_gqa_decode") orelse {
        g.deinit();
        std.heap.c_allocator.destroy(g);
        return null;
    };
    g.pso_bf16_combine_256 = p5;
    return g;
}

pub export fn dmlx_gqa_decode_create(rt: ?*rt_mod.c_api.DmlxMetalRuntime) callconv(.c) ?*DmlxGqaDecode {
    const r = rt orelse return null;
    return createImpl(r, rt_mod.c_api.dmlx_rt_device(r), rt_mod.c_api.dmlx_rt_queue(r));
}

pub export fn dmlx_gqa_decode_create_with_device(mtl_dev: ?*anyopaque, mtl_queue: ?*anyopaque) callconv(.c) ?*DmlxGqaDecode {
    return createImpl(null, mtl_dev, mtl_queue);
}

pub export fn dmlx_gqa_decode_destroy(g_opt: ?*DmlxGqaDecode) callconv(.c) void {
    const g = g_opt orelse return;
    g.deinit();
    std.heap.c_allocator.destroy(g);
}

pub export fn dmlx_gqa_decode_encode_bf16(
    g_opt: ?*DmlxGqaDecode,
    mtl_compute_enc: ?*anyopaque,
    q_buf: ?*anyopaque,
    q_off: usize,
    k_buf: ?*anyopaque,
    k_off: usize,
    v_buf: ?*anyopaque,
    v_off: usize,
    out_buf: ?*anyopaque,
    out_off: usize,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    kv_len: u32,
    kv_cap: u32,
    scale: f32,
) callconv(.c) c_int {
    const g = g_opt orelse return -1;
    const enc = mtl_compute_enc orelse return -1;
    if (q_buf == null or k_buf == null or v_buf == null or out_buf == null) return -1;
    if (num_kv_heads == 0 or num_q_heads == 0 or (num_q_heads % num_kv_heads) != 0) return -1;
    const group = num_q_heads / num_kv_heads;
    if (group < 1 or group > 8) return -1;
    if (head_dim != 128 and head_dim != 256) return -1;
    if (kv_len == 0) return -1;
    if (!g.ensureSplitScratch(num_q_heads, head_dim)) return -1;

    const n_splits = chooseNSplits(kv_len);
    const prm = DmlxGqaDecodeParams{
        .kv_len = kv_len,
        .kv_cap = kv_cap,
        .n_splits = n_splits,
        .gqa_group = group,
        .scale_log2 = scale * LOG2E,
    };

    var dispatches: [2]shim.Dispatch = undefined;
    var count: usize = 1;

    dispatches[0] = .{
        .pso = if (head_dim == 128) g.pso_bf16_split_128 else g.pso_bf16_split_256,
        .grid = .{ num_kv_heads, n_splits, 1 },
        .tg = .{ group * 32, 1, 1 },
    };
    dispatches[0].setBuf(0, q_buf, q_off);
    dispatches[0].setBuf(1, k_buf, k_off);
    dispatches[0].setBuf(2, v_buf, v_off);
    dispatches[0].setBuf(3, g.split_out, 0);
    dispatches[0].setBuf(4, g.split_ml, 0);
    dispatches[0].setBuf(5, out_buf, out_off);
    dispatches[0].setBytes(6, &prm);

    if (n_splits > 1) {
        dispatches[0].barrier_after = 1;
        dispatches[1] = .{
            .pso = if (head_dim == 128) g.pso_bf16_combine_128 else g.pso_bf16_combine_256,
            .grid = .{ num_q_heads, 1, 1 },
            .tg = .{ 32, 1, 1 },
        };
        dispatches[1].setBuf(0, g.split_out, 0);
        dispatches[1].setBuf(1, g.split_ml, 0);
        dispatches[1].setBuf(2, out_buf, out_off);
        dispatches[1].setBytes(3, &n_splits);
        count = 2;
    }
    shim.dispatchBatch(enc, dispatches[0..count]);
    return 0;
}

pub export fn dmlx_gqa_decode_encode_q8(
    g_opt: ?*DmlxGqaDecode,
    mtl_compute_enc: ?*anyopaque,
    q_buf: ?*anyopaque,
    q_off: usize,
    k_q8_buf: ?*anyopaque,
    k_q8_off: usize,
    k_sc_buf: ?*anyopaque,
    k_sc_off: usize,
    v_q8_buf: ?*anyopaque,
    v_q8_off: usize,
    v_sc_buf: ?*anyopaque,
    v_sc_off: usize,
    out_buf: ?*anyopaque,
    out_off: usize,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    kv_len: u32,
    q8_cap: u32,
    scale: f32,
) callconv(.c) c_int {
    const g = g_opt orelse return -1;
    const enc = mtl_compute_enc orelse return -1;
    if (q_buf == null or k_q8_buf == null or k_sc_buf == null or v_q8_buf == null or v_sc_buf == null or out_buf == null) return -1;
    if (num_kv_heads == 0 or num_q_heads == 0 or (num_q_heads % num_kv_heads) != 0) return -1;
    const group = num_q_heads / num_kv_heads;
    if (group < 1 or group > 8) return -1;
    if (head_dim != 128 or kv_len == 0) return -1;
    if (!g.ensureSplitScratch(num_q_heads, head_dim)) return -1;

    const n_splits = chooseNSplits(kv_len);
    const prm = DmlxGqaDecodeParams{
        .kv_len = kv_len,
        .kv_cap = q8_cap,
        .n_splits = n_splits,
        .gqa_group = group,
        .scale_log2 = scale * LOG2E,
    };

    var dispatches: [2]shim.Dispatch = undefined;
    dispatches[0] = .{
        .pso = g.pso_q8_split_128,
        .grid = .{ num_kv_heads, n_splits, 1 },
        .tg = .{ group * 32, 1, 1 },
    };
    dispatches[0].setBuf(0, q_buf, q_off);
    dispatches[0].setBuf(1, k_q8_buf, k_q8_off);
    dispatches[0].setBuf(2, k_sc_buf, k_sc_off);
    dispatches[0].setBuf(3, v_q8_buf, v_q8_off);
    dispatches[0].setBuf(4, v_sc_buf, v_sc_off);
    dispatches[0].setBuf(5, g.split_out, 0);
    dispatches[0].setBuf(6, g.split_ml, 0);
    dispatches[0].setBytes(7, &prm);
    dispatches[0].barrier_after = 1;

    dispatches[1] = .{
        .pso = g.pso_q8_combine_128,
        .grid = .{ num_q_heads, 1, 1 },
        .tg = .{ 128, 1, 1 },
    };
    dispatches[1].setBuf(0, g.split_out, 0);
    dispatches[1].setBuf(1, g.split_ml, 0);
    dispatches[1].setBuf(2, out_buf, out_off);
    dispatches[1].setBytes(3, &n_splits);

    shim.dispatchBatch(enc, &dispatches);
    return 0;
}

test "metal_gqa_decode BF16 split-K lifecycle and encode parity" {
    var rt = try rt_mod.MetalRuntime.init(0.70);
    defer rt.deinit();
    const g = dmlx_gqa_decode_create(rt.handle) orelse return error.GqaDecodeInitFailed;
    defer dmlx_gqa_decode_destroy(g);

    const n_q: u32 = 4;
    const n_kv: u32 = 1;
    const hd: u32 = 128;
    const kv_len: u32 = 160; // >128 triggers 2 splits + combine
    const kv_cap: u32 = 192;
    var bq = try rt.allocBuf(n_q * hd * 2, false);
    defer rt.freeBuf(&bq);
    var bk = try rt.allocBuf(n_kv * kv_cap * hd * 2, false);
    defer rt.freeBuf(&bk);
    var bv = try rt.allocBuf(n_kv * kv_cap * hd * 2, false);
    defer rt.freeBuf(&bv);
    var bo = try rt.allocBuf(n_q * hd * 2, false);
    defer rt.freeBuf(&bo);

    // Fill K=0, V=constant 1.0 (bf16 0x3F80) -> softmax uniform -> output == 1.0 everywhere.
    @memset(bq.asSlice(u16), 0x3F80);
    @memset(bk.asSlice(u16), 0x0000);
    @memset(bv.asSlice(u16), 0x3F80);
    @memset(bo.asSlice(u16), 0x0000);

    const cb = shim.c_api.dmlx_mtl_cmdbuf_create(rt_mod.c_api.dmlx_rt_queue(rt.handle), 1) orelse return error.CmdBufFailed;
    defer shim.c_api.dmlx_mtl_release(cb);
    const enc = shim.c_api.dmlx_mtl_enc_compute(cb, 0) orelse return error.EncFailed;
    defer shim.c_api.dmlx_mtl_release(enc);
    const rc = dmlx_gqa_decode_encode_bf16(
        g,
        enc,
        bq.raw.mtl_buf,
        0,
        bk.raw.mtl_buf,
        0,
        bv.raw.mtl_buf,
        0,
        bo.raw.mtl_buf,
        0,
        n_q,
        n_kv,
        hd,
        kv_len,
        kv_cap,
        1.0 / @sqrt(@as(f32, @floatFromInt(hd))),
    );
    shim.c_api.dmlx_mtl_enc_end(enc);
    try std.testing.expectEqual(@as(c_int, 0), rc);
    try std.testing.expectEqual(@as(c_int, 0), shim.c_api.dmlx_mtl_cmdbuf_commit_and_wait(cb, "gqa_test"));

    for (bo.asConstSlice(u16)) |v| {
        const f: f32 = @bitCast(@as(u32, v) << 16);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), f, 1e-2);
    }
}
