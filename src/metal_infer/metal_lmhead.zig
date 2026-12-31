// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

const std = @import("std");
const rt_mod = @import("metal_runtime.zig");
const draft_tree = @import("../models/common/draft_tree.zig");
const shim = @import("metal_shim.zig");
const vc = @import("verify_common.zig");
const shaders = @import("shaders.zig");

pub const DmlxLmHead = opaque {};

pub const DmlxRowSampleParams = extern struct {
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
    top_k: u32 = 32,
    reject_active: u32 = 0,
    seed: u64 = 0,
    key_pos: u64 = 0,
};

comptime {
    if (@sizeOf(DmlxRowSampleParams) != 32) {
        @compileError("DmlxRowSampleParams ABI size must be 32 bytes");
    }
    if (@sizeOf(draft_tree.DmlxRejectRow) != 176) {
        @compileError("DmlxRejectRow ABI size must be 176 bytes");
    }
}

const DmlxLmHeadImpl = struct {
    dev: ?*anyopaque = null,
    p_f16_wk8: ?*anyopaque = null,
    p_bf16_wk8: ?*anyopaque = null,
    p_f16_wk6: ?*anyopaque = null,
    p_bf16_wk6: ?*anyopaque = null,
    p_m16_f16_wk8: ?*anyopaque = null,
    p_m16_bf16_wk8: ?*anyopaque = null,
    p_m16_f16_wk6: ?*anyopaque = null,
    p_m16_bf16_wk6: ?*anyopaque = null,
    p_topk_m8_f16_wk8: ?*anyopaque = null,
    p_topk_m8_bf16_wk8: ?*anyopaque = null,
    p_topk_m8_f16_wk6: ?*anyopaque = null,
    p_topk_m8_bf16_wk6: ?*anyopaque = null,
    p_topk_m16_f16_wk8: ?*anyopaque = null,
    p_topk_m16_bf16_wk8: ?*anyopaque = null,
    p_topk_m16_f16_wk6: ?*anyopaque = null,
    p_topk_m16_bf16_wk6: ?*anyopaque = null,
    p_reduce_n: ?*anyopaque = null,
    p_sample_reduce_batch: ?*anyopaque = null,
    buf_pv: ?*anyopaque = null,
    buf_pi: ?*anyopaque = null,
    buf_dummy_rej: ?*anyopaque = null,
    part_cap: usize = 0,
    retired_bufs: std.ArrayListUnmanaged(?*anyopaque) = .empty,

    fn deinit(self: *DmlxLmHeadImpl) void {
        for (self.retired_bufs.items) |*b| shim.release(b);
        self.retired_bufs.deinit(std.heap.c_allocator);
        vc.releasePrefixedFields(self, "buf_");
        vc.releasePrefixedFields(self, "p_");
        shim.release(&self.dev);
    }

    fn ensureParts(self: *DmlxLmHeadImpl, needed: usize) bool {
        if (needed <= self.part_cap and self.buf_pv != null and self.buf_pi != null) return true;
        const dev = self.dev orelse return false;
        const retire_count: usize = @as(usize, @intFromBool(self.buf_pv != null)) +
            @as(usize, @intFromBool(self.buf_pi != null));
        if (retire_count > 0) {
            self.retired_bufs.ensureUnusedCapacity(std.heap.c_allocator, retire_count) catch return false;
        }
        const cap = @max(needed, @as(usize, 65536));
        const pv = shim.allocBuf(dev, cap * @sizeOf(f32), true) orelse return false;
        const pi = shim.allocBuf(dev, cap * @sizeOf(u32), true) orelse {
            shim.c_api.dmlx_mtl_release(pv);
            return false;
        };
        // Defer release of prior buffers until deinit so unretained CBs encoding
        // earlier chunks of the same batch never observe a freed Metal allocation.
        if (self.buf_pv) |old_pv| self.retired_bufs.appendAssumeCapacity(old_pv);
        if (self.buf_pi) |old_pi| self.retired_bufs.appendAssumeCapacity(old_pi);
        self.buf_pv = pv;
        self.buf_pi = pi;
        self.part_cap = cap;
        return true;
    }
};

pub fn encodeArgmaxQ4(
    lmh: ?*DmlxLmHead,
    enc: *anyopaque,
    concurrent: bool,
    x_buf: ?*anyopaque,
    x_off: usize,
    input_is_bf16: bool,
    round_bf16_cmp: bool,
    q: anytype,
    out_buf: ?*anyopaque,
    out_off: usize,
    L: i32,
    K: i32,
    V: i32,
) bool {
    return dmlx_lmhead_encode_argmax_q4_g64(
        lmh,
        enc,
        if (concurrent) 1 else 0,
        x_buf,
        x_off,
        if (input_is_bf16) 1 else 0,
        if (round_bf16_cmp) 1 else 0,
        q.w.buf,
        q.w.offset,
        q.scales.buf,
        q.scales.offset,
        q.biases.buf,
        q.biases.offset,
        out_buf,
        out_off,
        L,
        K,
        V,
    ) == 0;
}

pub fn encodeSampleQ4(
    lmh: ?*DmlxLmHead,
    enc: *anyopaque,
    concurrent: bool,
    x_buf: ?*anyopaque,
    x_off: usize,
    input_is_bf16: bool,
    round_bf16_cmp: bool,
    final_logit_softcap: f32,
    q: anytype,
    row_params: [*]const DmlxRowSampleParams,
    reject_rows: ?*const anyopaque,
    out_buf: ?*anyopaque,
    out_off: usize,
    L: i32,
    K: i32,
    V: i32,
) bool {
    return dmlx_lmhead_encode_sample_q4_g64(
        lmh,
        enc,
        if (concurrent) 1 else 0,
        x_buf,
        x_off,
        if (input_is_bf16) 1 else 0,
        if (round_bf16_cmp) 1 else 0,
        final_logit_softcap,
        q.w.buf,
        q.w.offset,
        q.scales.buf,
        q.scales.offset,
        q.biases.buf,
        q.biases.offset,
        row_params,
        reject_rows,
        out_buf,
        out_off,
        L,
        K,
        V,
    ) == 0;
}

pub fn buildRowSampleParams(
    out: []DmlxRowSampleParams,
    temp: f32,
    top_p: f32,
    top_k: i32,
    seed_a: u64,
    seed_b: u64,
    pair_split_row: i32,
    key_pos: [*]const u64,
    reject_active: bool,
) void {
    const eff_k: u32 = if (top_k > 0 and top_k <= 32) @intCast(top_k) else 32;
    const eff_p: f32 = if (top_p > 0.0 and top_p <= 1.0) top_p else 1.0;
    const rej_flag: u32 = if (reject_active) 1 else 0;
    for (out, 0..) |*dst, r| {
        const ri: i32 = @intCast(r);
        dst.* = .{
            .temperature = temp,
            .top_p = eff_p,
            .top_k = eff_k,
            .reject_active = rej_flag,
            .seed = if (pair_split_row > 0 and ri >= pair_split_row) seed_b else seed_a,
            .key_pos = key_pos[r],
        };
    }
}

pub fn maxRowTopK(row_params: []const DmlxRowSampleParams) u32 {
    var eff_k: u32 = 1;
    for (row_params) |rp| {
        if (rp.temperature > 0.0) {
            const rk: u32 = if (rp.top_k == 0 or rp.top_k > 32) 32 else rp.top_k;
            if (rk > eff_k) eff_k = rk;
        }
    }
    return eff_k;
}

pub export fn dmlx_lmhead_create_with_device(mtl_device: ?*anyopaque) callconv(.c) ?*DmlxLmHead {
    const raw_dev = mtl_device orelse return null;
    const lib = shim.compileLibraryWithDefines(
        raw_dev,
        "#define DMLX_COMMON_HELPERS_ONLY 1\n#define DMLX_COMMON_NEED_SAMPLE_REDUCE 1",
        true,
        shaders.metal_lmhead.ptr,
        true,
        0,
        0,
        "metal_lmhead",
    ) orelse return null;
    defer shim.c_api.dmlx_mtl_release(lib);

    const h = std.heap.c_allocator.create(DmlxLmHeadImpl) catch return null;
    h.* = .{ .dev = shim.retain(raw_dev) };

    const psos = [_]vc.PsoSpec{
        .{ .field = "p_f16_wk8", .kernel = "dmlx_lmhead_q4_g64_argmax_f16_wk8" },
        .{ .field = "p_bf16_wk8", .kernel = "dmlx_lmhead_q4_g64_argmax_bf16_wk8" },
        .{ .field = "p_f16_wk6", .kernel = "dmlx_lmhead_q4_g64_argmax_f16_wk6" },
        .{ .field = "p_bf16_wk6", .kernel = "dmlx_lmhead_q4_g64_argmax_bf16_wk6" },
        .{ .field = "p_m16_f16_wk8", .kernel = "dmlx_lmhead_q4_g64_argmax_m16_f16_wk8" },
        .{ .field = "p_m16_bf16_wk8", .kernel = "dmlx_lmhead_q4_g64_argmax_m16_bf16_wk8" },
        .{ .field = "p_m16_f16_wk6", .kernel = "dmlx_lmhead_q4_g64_argmax_m16_f16_wk6" },
        .{ .field = "p_m16_bf16_wk6", .kernel = "dmlx_lmhead_q4_g64_argmax_m16_bf16_wk6" },
        .{ .field = "p_topk_m8_f16_wk8", .kernel = "dmlx_lmhead_q4_g64_topk_m8_f16_wk8" },
        .{ .field = "p_topk_m8_bf16_wk8", .kernel = "dmlx_lmhead_q4_g64_topk_m8_bf16_wk8" },
        .{ .field = "p_topk_m8_f16_wk6", .kernel = "dmlx_lmhead_q4_g64_topk_m8_f16_wk6" },
        .{ .field = "p_topk_m8_bf16_wk6", .kernel = "dmlx_lmhead_q4_g64_topk_m8_bf16_wk6" },
        .{ .field = "p_topk_m16_f16_wk8", .kernel = "dmlx_lmhead_q4_g64_topk_m16_f16_wk8" },
        .{ .field = "p_topk_m16_bf16_wk8", .kernel = "dmlx_lmhead_q4_g64_topk_m16_bf16_wk8" },
        .{ .field = "p_topk_m16_f16_wk6", .kernel = "dmlx_lmhead_q4_g64_topk_m16_f16_wk6" },
        .{ .field = "p_topk_m16_bf16_wk6", .kernel = "dmlx_lmhead_q4_g64_topk_m16_bf16_wk6" },
        .{ .field = "p_reduce_n", .kernel = "dmlx_lmhead_argmax_reduce_n" },
        .{ .field = "p_sample_reduce_batch", .kernel = "dmlx_sample_topk_reduce_batch" },
    };
    const psos_ok = vc.loadPsoTable(raw_dev, lib, h, &psos, "metal_lmhead");
    h.buf_dummy_rej = shim.allocBuf(raw_dev, 16 * @sizeOf(draft_tree.DmlxRejectRow), false);
    if (h.buf_dummy_rej) |b| {
        if (shim.c_api.dmlx_mtl_buf_contents(b)) |p| {
            @memset(@as([*]u8, @ptrCast(p))[0 .. 16 * @sizeOf(draft_tree.DmlxRejectRow)], 0);
        }
    }

    if (!psos_ok or h.buf_dummy_rej == null) {
        h.deinit();
        std.heap.c_allocator.destroy(h);
        return null;
    }
    return @ptrCast(h);
}

pub export fn dmlx_lmhead_destroy(lmh: ?*DmlxLmHead) callconv(.c) void {
    const raw = lmh orelse return;
    const h: *DmlxLmHeadImpl = @ptrCast(@alignCast(raw));
    h.deinit();
    std.heap.c_allocator.destroy(h);
}

pub export fn dmlx_lmhead_encode_argmax_q4_g64(
    lmh: ?*DmlxLmHead,
    mtl_compute_encoder: ?*anyopaque,
    is_concurrent_enc: i32,
    x_buf: ?*anyopaque,
    x_off: usize,
    input_is_bf16: i32,
    round_bf16_cmp: i32,
    w_buf: ?*anyopaque,
    w_off: usize,
    s_buf: ?*anyopaque,
    s_off: usize,
    b_buf: ?*anyopaque,
    b_off: usize,
    out_argmax_buf: ?*anyopaque,
    out_argmax_off: usize,
    L: i32,
    K: i32,
    V: i32,
) callconv(.c) c_int {
    const raw = lmh orelse return -1;
    const enc = mtl_compute_encoder orelse return -1;
    if (x_buf == null or w_buf == null or s_buf == null or b_buf == null or out_argmax_buf == null) return -1;
    if (L <= 0 or K <= 0 or @rem(K, 128) != 0 or V <= 0) return -2;

    const h: *DmlxLmHeadImpl = @ptrCast(@alignCast(raw));
    const lu: u32 = @intCast(L);
    const ku: u32 = @intCast(K);
    const vu: u32 = @intCast(V);
    const use_m16 = lu > 8;
    const bn: u32 = if (use_m16) 16 else 32;
    const n_tgs: u32 = (vu + bn - 1) / bn;
    if (!h.ensureParts(@as(usize, lu) * @as(usize, n_tgs))) return -3;

    const use_wk6 = (ku % 768 == 0) and (ku % 1024 != 0);
    const bf16 = input_is_bf16 != 0;
    const pso = if (use_m16)
        (if (use_wk6) (if (bf16) h.p_m16_bf16_wk6 else h.p_m16_f16_wk6) else (if (bf16) h.p_m16_bf16_wk8 else h.p_m16_f16_wk8))
    else
        (if (use_wk6) (if (bf16) h.p_bf16_wk6 else h.p_f16_wk6) else (if (bf16) h.p_bf16_wk8 else h.p_f16_wk8));
    const tg_threads: u32 = if (use_wk6) 192 else 256;
    const y_tgs: u32 = if (use_m16) (lu + 15) / 16 else (lu + 7) / 8;

    const prm = [5]u32{ lu, ku, vu, n_tgs, if (round_bf16_cmp != 0) 1 else 0 };
    var dispatches: [2]shim.Dispatch = undefined;
    dispatches[0] = .{
        .pso = pso,
        .grid = .{ n_tgs, y_tgs, 1 },
        .tg = .{ tg_threads, 1, 1 },
        .barrier_after = if (is_concurrent_enc != 0) 1 else 0,
    };
    dispatches[0].setBuf(0, x_buf, x_off);
    dispatches[0].setBuf(1, w_buf, w_off);
    dispatches[0].setBuf(2, s_buf, s_off);
    dispatches[0].setBuf(3, b_buf, b_off);
    dispatches[0].setBuf(4, h.buf_pv, 0);
    dispatches[0].setBuf(5, h.buf_pi, 0);
    dispatches[0].setBytes(6, &prm);

    dispatches[1] = .{
        .pso = h.p_reduce_n,
        .grid = .{ lu, 1, 1 },
        .tg = .{ 256, 1, 1 },
    };
    dispatches[1].setBuf(0, h.buf_pv, 0);
    dispatches[1].setBuf(1, h.buf_pi, 0);
    dispatches[1].setBuf(2, out_argmax_buf, out_argmax_off);
    dispatches[1].setBytes(3, &n_tgs);

    shim.dispatchBatch(enc, &dispatches);
    return 0;
}

pub export fn dmlx_lmhead_encode_sample_q4_g64(
    lmh: ?*DmlxLmHead,
    mtl_compute_encoder: ?*anyopaque,
    is_concurrent_enc: i32,
    x_buf: ?*anyopaque,
    x_off: usize,
    input_is_bf16: i32,
    round_bf16_cmp: i32,
    final_logit_softcap: f32,
    w_buf: ?*anyopaque,
    w_off: usize,
    s_buf: ?*anyopaque,
    s_off: usize,
    b_buf: ?*anyopaque,
    b_off: usize,
    row_params_opt: ?[*]const DmlxRowSampleParams,
    reject_rows: ?*const anyopaque,
    out_tokens_buf: ?*anyopaque,
    out_tokens_off: usize,
    L: i32,
    K: i32,
    V: i32,
) callconv(.c) c_int {
    const raw = lmh orelse return -1;
    const enc = mtl_compute_encoder orelse return -1;
    const row_params = row_params_opt orelse return -1;
    if (x_buf == null or w_buf == null or s_buf == null or b_buf == null or out_tokens_buf == null) return -1;
    if (L <= 0 or K <= 0 or @rem(K, 128) != 0 or V <= 0) return -2;

    const lu_total: u32 = @intCast(L);
    var any_sampled_all = false;
    for (0..lu_total) |r| {
        if (row_params[r].temperature > 0.0) {
            any_sampled_all = true;
            break;
        }
    }
    if (!any_sampled_all) {
        return dmlx_lmhead_encode_argmax_q4_g64(
            raw,
            enc,
            is_concurrent_enc,
            x_buf,
            x_off,
            input_is_bf16,
            round_bf16_cmp,
            w_buf,
            w_off,
            s_buf,
            s_off,
            b_buf,
            b_off,
            out_tokens_buf,
            out_tokens_off,
            L,
            K,
            V,
        );
    }

    const h: *DmlxLmHeadImpl = @ptrCast(@alignCast(raw));
    const ku: u32 = @intCast(K);
    const vu: u32 = @intCast(V);
    const use_wk6 = (ku % 768 == 0) and (ku % 1024 != 0);
    const bf16 = input_is_bf16 != 0;
    const tg_threads: u32 = if (use_wk6) 192 else 256;
    const softcap_bits: u32 = if (final_logit_softcap > 0.0) @bitCast(final_logit_softcap) else 0;
    const x_row_bytes: usize = @as(usize, ku) * @sizeOf(u16);

    // Chunk L into <= 16-row tiles so multi-slot concurrent verification never spills
    // full [L, V] logits to DRAM (avoids 60+ MiB/step allocations when L > 16).
    var row_base: u32 = 0;
    while (row_base < lu_total) {
        const lu: u32 = @min(lu_total - row_base, 16);
        var max_k: u32 = 1;
        var any_sampled = false;
        var any_reject = false;
        for (0..lu) |r| {
            const rp = row_params[row_base + r];
            if (rp.temperature > 0.0) {
                any_sampled = true;
                var rk = rp.top_k;
                if (rk == 0 or rk > 32) rk = 32;
                if (rk > max_k) max_k = rk;
                if (rp.reject_active != 0) any_reject = true;
            }
        }
        const cur_x_off = x_off + @as(usize, row_base) * x_row_bytes;
        const cur_out_off = out_tokens_off + @as(usize, row_base) * @sizeOf(i32);
        if (row_base > 0 and is_concurrent_enc != 0) {
            shim.c_api.dmlx_mtl_enc_barrier(enc);
        }
        if (!any_sampled) {
            const rc = dmlx_lmhead_encode_argmax_q4_g64(
                raw,
                enc,
                is_concurrent_enc,
                x_buf,
                cur_x_off,
                input_is_bf16,
                round_bf16_cmp,
                w_buf,
                w_off,
                s_buf,
                s_off,
                b_buf,
                b_off,
                out_tokens_buf,
                cur_out_off,
                @intCast(lu),
                K,
                V,
            );
            if (rc != 0) return rc;
            row_base += lu;
            continue;
        }

        const use_m16 = lu > 8;
        const bn: u32 = if (use_m16) 16 else 32;
        const n_tiles: u32 = (vu + bn - 1) / bn;
        const n_shards: u32 = @min(n_tiles, 128);
        if (!h.ensureParts(@as(usize, lu) * @as(usize, n_shards) * @as(usize, max_k))) return -3;

        const pso = if (use_m16)
            (if (use_wk6) (if (bf16) h.p_topk_m16_bf16_wk6 else h.p_topk_m16_f16_wk6) else (if (bf16) h.p_topk_m16_bf16_wk8 else h.p_topk_m16_f16_wk8))
        else
            (if (use_wk6) (if (bf16) h.p_topk_m8_bf16_wk6 else h.p_topk_m8_f16_wk6) else (if (bf16) h.p_topk_m8_bf16_wk8 else h.p_topk_m8_f16_wk8));

        const prm = [7]u32{ lu, ku, vu, n_shards, max_k, if (round_bf16_cmp != 0) 1 else 0, softcap_bits };
        var d0 = shim.Dispatch{
            .pso = pso,
            .grid = .{ n_shards, 1, 1 },
            .tg = .{ tg_threads, 1, 1 },
            .barrier_after = if (is_concurrent_enc != 0) 1 else 0,
        };
        d0.setBuf(0, x_buf, cur_x_off);
        d0.setBuf(1, w_buf, w_off);
        d0.setBuf(2, s_buf, s_off);
        d0.setBuf(3, b_buf, b_off);
        d0.setBuf(4, h.buf_pv, 0);
        d0.setBuf(5, h.buf_pi, 0);
        d0.setBytes(6, &prm);
        shim.dispatch(enc, &d0);

        const meta = [3]u32{ n_shards, max_k, max_k };
        var safe_rp: [16]DmlxRowSampleParams = undefined;
        @memcpy(safe_rp[0..lu], row_params[row_base .. row_base + lu]);
        const use_reject = any_reject and reject_rows != null;
        if (!use_reject) {
            for (0..lu) |r| safe_rp[r].reject_active = 0;
            var d1 = shim.Dispatch{
                .pso = h.p_sample_reduce_batch,
                .grid = .{ lu, 1, 1 },
                .tg = .{ 256, 1, 1 },
            };
            d1.setBuf(0, h.buf_pv, 0);
            d1.setBuf(1, h.buf_pi, 0);
            d1.setBytesSlice(2, &safe_rp, @as(usize, lu) * @sizeOf(DmlxRowSampleParams));
            d1.setBuf(3, h.buf_dummy_rej, 0);
            d1.setBuf(4, out_tokens_buf, cur_out_off);
            d1.setBytes(5, &meta);
            var dispatches = [2]shim.Dispatch{ d0, d1 };
            shim.dispatchBatch(enc, &dispatches);
        } else {
            shim.dispatch(enc, &d0);
            shim.c_api.dmlx_mtl_enc_set_pso(enc, h.p_sample_reduce_batch);
            shim.c_api.dmlx_mtl_enc_set_buf(enc, h.buf_pv, 0, 0);
            shim.c_api.dmlx_mtl_enc_set_buf(enc, h.buf_pi, 0, 1);
            shim.c_api.dmlx_mtl_enc_set_bytes(enc, &safe_rp, @as(usize, lu) * @sizeOf(DmlxRowSampleParams), 2);
            const rej_base: [*]const draft_tree.DmlxRejectRow = @ptrCast(@alignCast(reject_rows.?));
            shim.c_api.dmlx_mtl_enc_set_bytes(enc, @ptrCast(rej_base + row_base), @as(usize, lu) * @sizeOf(draft_tree.DmlxRejectRow), 3);
            shim.c_api.dmlx_mtl_enc_set_buf(enc, out_tokens_buf, cur_out_off, 4);
            shim.c_api.dmlx_mtl_enc_set_bytes(enc, &meta, @sizeOf(@TypeOf(meta)), 5);
            shim.c_api.dmlx_mtl_enc_dispatch_tg(enc, lu, 1, 1, 256, 1, 1);
        }
        row_base += lu;
    }
    return 0;
}

/// Shared fallback logits argmax + top-k/top-p/rejection sampler for engines
/// that materialize full FP32/BF16 logits when fused Q4 LM-head cannot run.
pub const FallbackLogitsSampler = struct {
    p_argmax_part: ?*anyopaque = null,
    p_argmax_reduce: ?*anyopaque = null,
    p_sample_part: ?*anyopaque = null,
    p_sample_reduce_batch: ?*anyopaque = null,
    b_argmax_pv: ?*anyopaque = null,
    b_argmax_pi: ?*anyopaque = null,
    b_sample_pv: ?*anyopaque = null,
    b_sample_pi: ?*anyopaque = null,
    b_dummy_rej: ?*anyopaque = null,

    pub fn init(
        dev: *anyopaque,
        lib: *anyopaque,
        max_rows: usize,
        argmax_part_kernel: [*:0]const u8,
        argmax_required: bool,
        with_sample: bool,
        rl: *vc.ResidencyList,
        tag: [*:0]const u8,
    ) ?FallbackLogitsSampler {
        var self = FallbackLogitsSampler{};
        self.p_argmax_part = shim.makePso(dev, lib, argmax_part_kernel, tag);
        self.p_argmax_reduce = shim.makePso(dev, lib, "dmlx_argmax_reduce", tag);
        if (argmax_required and (self.p_argmax_part == null or self.p_argmax_reduce == null)) {
            self.deinit();
            return null;
        }
        self.b_argmax_pv = vc.allocPrivate(dev, max_rows * 16 * @sizeOf(f32), rl);
        self.b_argmax_pi = vc.allocPrivate(dev, max_rows * 16 * @sizeOf(i32), rl);
        if (self.b_argmax_pv == null or self.b_argmax_pi == null) {
            self.deinit();
            return null;
        }
        if (with_sample) {
            self.p_sample_part = shim.makePso(dev, lib, "dmlx_sample_topk_part_f32", tag);
            self.p_sample_reduce_batch = shim.makePso(dev, lib, "dmlx_sample_topk_reduce_batch", tag);
            self.b_sample_pv = vc.allocPrivate(dev, max_rows * 32 * 32 * @sizeOf(f32), rl);
            self.b_sample_pi = vc.allocPrivate(dev, max_rows * 32 * 32 * @sizeOf(i32), rl);
            const rej_bytes = max_rows * @sizeOf(draft_tree.DmlxRejectRow);
            self.b_dummy_rej = vc.allocShared(dev, rej_bytes, rl);
            if (self.p_sample_part == null or self.p_sample_reduce_batch == null or
                self.b_sample_pv == null or self.b_sample_pi == null or self.b_dummy_rej == null)
            {
                self.deinit();
                return null;
            }
            @memset(vc.bufBytes(self.b_dummy_rej.?)[0..rej_bytes], 0);
        }
        return self;
    }

    pub fn deinit(self: *FallbackLogitsSampler) void {
        vc.releasePrefixedFields(self, "p_");
        vc.releasePrefixedFields(self, "b_");
    }

    pub fn encodeArgmax(
        self: *const FallbackLogitsSampler,
        enc: *anyopaque,
        ec: *shim.EncoderCache,
        logits_buf: ?*anyopaque,
        out_ids_buf: ?*anyopaque,
        n_rows: u32,
        vocab: u32,
        use_barrier: bool,
    ) void {
        const ce = vc.CmdEncoder.init(enc, ec);
        if (use_barrier) {
            ce.runTgB(self.p_argmax_part, .{ logits_buf, self.b_argmax_pv, self.b_argmax_pi, vocab }, .{ 16, n_rows, 1 }, .{ 256, 1, 1 });
        } else {
            ce.runTg(self.p_argmax_part, .{ logits_buf, self.b_argmax_pv, self.b_argmax_pi, vocab }, .{ 16, n_rows, 1 }, .{ 256, 1, 1 });
        }
        ce.runTg(self.p_argmax_reduce, .{ self.b_argmax_pv, self.b_argmax_pi, out_ids_buf }, .{ n_rows, 1, 1 }, .{ 32, 1, 1 });
    }

    pub fn encodeSample(
        self: *const FallbackLogitsSampler,
        enc: *anyopaque,
        ec: *shim.EncoderCache,
        logits_buf: ?*anyopaque,
        out_ids_buf: ?*anyopaque,
        row_params: []const DmlxRowSampleParams,
        reject_rows: ?*const anyopaque,
        vocab: u32,
        use_barrier: bool,
    ) void {
        const n_rows: u32 = @intCast(row_params.len);
        const eff_k = maxRowTopK(row_params);
        const ce = vc.CmdEncoder.init(enc, ec);
        if (use_barrier) {
            ce.runTgB(self.p_sample_part, .{ logits_buf, self.b_sample_pv, self.b_sample_pi, [2]u32{ vocab, eff_k } }, .{ 32, n_rows, 1 }, .{ 256, 1, 1 });
        } else {
            ce.runTg(self.p_sample_part, .{ logits_buf, self.b_sample_pv, self.b_sample_pi, [2]u32{ vocab, eff_k } }, .{ 32, n_rows, 1 }, .{ 256, 1, 1 });
        }
        ce.pso(self.p_sample_reduce_batch);
        ce.bind(.{ self.b_sample_pv, self.b_sample_pi, vc.rb(row_params.ptr, row_params.len * @sizeOf(DmlxRowSampleParams)) });
        if (reject_rows) |rr| {
            ce.bytes(rr, row_params.len * @sizeOf(draft_tree.DmlxRejectRow), 3);
        } else {
            ce.buf(self.b_dummy_rej, 0, 3);
        }
        ce.bindFrom(4, .{ out_ids_buf, [3]u32{ 32, eff_k, 32 } });
        shim.c_api.dmlx_mtl_enc_dispatch_tg(enc, n_rows, 1, 1, 256, 1, 1);
    }
};

fn runQ4G64SyncImpl(
    lmh_opt: ?*DmlxLmHead,
    mtl_queue: ?*anyopaque,
    x_ptr: ?*const anyopaque,
    input_is_bf16: i32,
    round_bf16_cmp: i32,
    final_logit_softcap: f32,
    w_ptr: ?*const anyopaque,
    s_ptr: ?*const anyopaque,
    b_ptr: ?*const anyopaque,
    row_params_opt: ?[*]const DmlxRowSampleParams,
    reject_rows: ?*const anyopaque,
    out_tokens_opt: ?[*]i32,
    L: i32,
    K: i32,
    V: i32,
) c_int {
    const lmh = lmh_opt orelse return -1;
    const out_tokens = out_tokens_opt orelse return -1;
    const queue = mtl_queue orelse return -1;
    if (x_ptr == null or w_ptr == null or s_ptr == null or b_ptr == null) return -1;
    const is_sample = row_params_opt != null;
    if (L <= 0 or K <= 0 or @rem(K, 128) != 0 or V <= 0) return -2;

    const h: *DmlxLmHeadImpl = @ptrCast(@alignCast(lmh));
    const dev = h.dev orelse return -1;
    const x_bytes: usize = @as(usize, @intCast(L)) * @as(usize, @intCast(K)) * 2;
    const w_bytes: usize = @as(usize, @intCast(V)) * @as(usize, @intCast(@divExact(K, 2)));
    const sb_bytes: usize = @as(usize, @intCast(V)) * @as(usize, @intCast(@divExact(K, 64))) * 2;
    const out_bytes: usize = @as(usize, @intCast(L)) * @sizeOf(i32);

    const bx = shim.allocBufBytes(dev, x_ptr.?, x_bytes) orelse return -3;
    defer shim.c_api.dmlx_mtl_release(bx);
    const bw = shim.allocBufBytes(dev, w_ptr.?, w_bytes) orelse return -3;
    defer shim.c_api.dmlx_mtl_release(bw);
    const bs = shim.allocBufBytes(dev, s_ptr.?, sb_bytes) orelse return -3;
    defer shim.c_api.dmlx_mtl_release(bs);
    const bb = shim.allocBufBytes(dev, b_ptr.?, sb_bytes) orelse return -3;
    defer shim.c_api.dmlx_mtl_release(bb);
    const bo = shim.allocBuf(dev, out_bytes, false) orelse return -3;
    defer shim.c_api.dmlx_mtl_release(bo);

    const cb = shim.c_api.dmlx_mtl_cmdbuf_create(queue, 0) orelse return -3;
    defer shim.c_api.dmlx_mtl_release(cb);
    const conc: i32 = if (is_sample) 1 else 0;
    const enc = shim.c_api.dmlx_mtl_enc_compute(cb, conc) orelse return -3;
    defer shim.c_api.dmlx_mtl_release(enc);

    const rc = if (is_sample)
        dmlx_lmhead_encode_sample_q4_g64(
            lmh,
            enc,
            conc,
            bx,
            0,
            input_is_bf16,
            round_bf16_cmp,
            final_logit_softcap,
            bw,
            0,
            bs,
            0,
            bb,
            0,
            row_params_opt,
            reject_rows,
            bo,
            0,
            L,
            K,
            V,
        )
    else
        dmlx_lmhead_encode_argmax_q4_g64(lmh, enc, conc, bx, 0, input_is_bf16, round_bf16_cmp, bw, 0, bs, 0, bb, 0, bo, 0, L, K, V);
    shim.c_api.dmlx_mtl_enc_end(enc);
    if (rc != 0) return rc;
    const tag: [*:0]const u8 = if (is_sample) "dmlx_lmhead_sample_sync" else "dmlx_lmhead_sync";
    if (shim.c_api.dmlx_mtl_cmdbuf_commit_and_wait(cb, tag) != 0) return -4;
    const out_src: [*]const i32 = @ptrCast(@alignCast(shim.c_api.dmlx_mtl_buf_contents(bo) orelse return -4));
    @memcpy(out_tokens[0..@as(usize, @intCast(L))], out_src[0..@as(usize, @intCast(L))]);
    return 0;
}

pub export fn dmlx_lmhead_run_argmax_q4_g64_sync(
    lmh_opt: ?*DmlxLmHead,
    mtl_queue: ?*anyopaque,
    x_ptr: ?*const anyopaque,
    input_is_bf16: i32,
    round_bf16_cmp: i32,
    w_ptr: ?*const anyopaque,
    s_ptr: ?*const anyopaque,
    b_ptr: ?*const anyopaque,
    out_argmax_opt: ?[*]i32,
    L: i32,
    K: i32,
    V: i32,
) callconv(.c) c_int {
    return runQ4G64SyncImpl(lmh_opt, mtl_queue, x_ptr, input_is_bf16, round_bf16_cmp, 0.0, w_ptr, s_ptr, b_ptr, null, null, out_argmax_opt, L, K, V);
}

pub export fn dmlx_lmhead_run_sample_q4_g64_sync(
    lmh_opt: ?*DmlxLmHead,
    mtl_queue: ?*anyopaque,
    x_ptr: ?*const anyopaque,
    input_is_bf16: i32,
    round_bf16_cmp: i32,
    final_logit_softcap: f32,
    w_ptr: ?*const anyopaque,
    s_ptr: ?*const anyopaque,
    b_ptr: ?*const anyopaque,
    row_params_opt: ?[*]const DmlxRowSampleParams,
    reject_rows: ?*const anyopaque,
    out_tokens_opt: ?[*]i32,
    L: i32,
    K: i32,
    V: i32,
) callconv(.c) c_int {
    if (row_params_opt == null) return -1;
    return runQ4G64SyncImpl(lmh_opt, mtl_queue, x_ptr, input_is_bf16, round_bf16_cmp, final_logit_softcap, w_ptr, s_ptr, b_ptr, row_params_opt, reject_rows, out_tokens_opt, L, K, V);
}

const f32ToBf16 = vc.f32ToBf16;
const bf16ToF32 = vc.bf16ToF32;

fn verifyLmHeadParity(
    allocator: std.mem.Allocator,
    lmh: *DmlxLmHead,
    queue: ?*anyopaque,
    L: usize,
    K: usize,
    V: usize,
    input_is_bf16: bool,
) !void {
    const groups = K / 64;
    const words_per_row = K / 8;

    const x_u16 = try allocator.alloc(u16, L * K);
    defer allocator.free(x_u16);
    const x_f32 = try allocator.alloc(f32, L * K);
    defer allocator.free(x_f32);

    const w_q = try allocator.alloc(u32, V * words_per_row);
    defer allocator.free(w_q);
    const scales = try allocator.alloc(u16, V * groups);
    defer allocator.free(scales);
    const biases = try allocator.alloc(u16, V * groups);
    defer allocator.free(biases);

    var prng = std.Random.DefaultPrng.init(0xD11A_0001 ^ (@as(u64, L) << 16) ^ @as(u64, K) ^ @as(u64, V));
    const rng = prng.random();

    for (0..L * K) |i| {
        const val = (rng.float(f32) - 0.5) * 0.5;
        if (input_is_bf16) {
            const b = f32ToBf16(val);
            x_u16[i] = b;
            x_f32[i] = bf16ToF32(b);
        } else {
            const h: f16 = @floatCast(val);
            x_u16[i] = @bitCast(h);
            x_f32[i] = @floatCast(h);
        }
    }
    for (0..V * words_per_row) |i| {
        w_q[i] = rng.int(u32);
    }
    for (0..V * groups) |i| {
        scales[i] = f32ToBf16(0.02 + rng.float(f32) * 0.08);
        biases[i] = f32ToBf16((rng.float(f32) - 0.5) * 0.2);
    }

    // Plant a clear unique winner per row (including tail columns near V-1).
    for (0..L) |r| {
        const target_v = (r * 37 + V - 3) % V;
        for (0..groups) |g| {
            scales[target_v * groups + g] = f32ToBf16(0.5);
            biases[target_v * groups + g] = f32ToBf16(0.0);
        }
        for (0..K) |k| {
            const nibble: u32 = if (x_f32[r * K + k] >= 0.0) 15 else 0;
            const w_idx = target_v * words_per_row + (k / 8);
            const shift: u5 = @intCast((k % 8) * 4);
            w_q[w_idx] = (w_q[w_idx] & ~(@as(u32, 0xF) << shift)) | (nibble << shift);
        }
    }

    var expected = try allocator.alloc(i32, L);
    defer allocator.free(expected);
    for (0..L) |r| {
        var best_v: f32 = -std.math.inf(f32);
        var best_i: i32 = 0;
        for (0..V) |v| {
            var acc: f32 = 0.0;
            for (0..groups) |g| {
                const sc = bf16ToF32(scales[v * groups + g]);
                const bs = bf16ToF32(biases[v * groups + g]);
                for (0..8) |wi| {
                    const word = w_q[v * words_per_row + g * 8 + wi];
                    inline for (0..8) |nib| {
                        const q: f32 = @floatFromInt((word >> @intCast(nib * 4)) & 0xF);
                        const w = q * sc + bs;
                        acc += x_f32[r * K + g * 64 + wi * 8 + nib] * w;
                    }
                }
            }
            const cmp = bf16ToF32(f32ToBf16(acc));
            if (cmp > best_v) {
                best_v = cmp;
                best_i = @intCast(v);
            }
        }
        expected[r] = best_i;
    }

    const got = try allocator.alloc(i32, L);
    defer allocator.free(got);
    const rc = dmlx_lmhead_run_argmax_q4_g64_sync(
        lmh,
        queue,
        x_u16.ptr,
        if (input_is_bf16) 1 else 0,
        1,
        w_q.ptr,
        scales.ptr,
        biases.ptr,
        got.ptr,
        @intCast(L),
        @intCast(K),
        @intCast(V),
    );
    try std.testing.expectEqual(@as(c_int, 0), rc);
    try std.testing.expectEqualSlices(i32, expected, got);
}

test "DmlxLmHead Q4_G64 fused argmax matches CPU reference across WK=6/8, f16/bf16, non-multiple-of-32 V, and L>8" {
    const allocator = std.testing.allocator;
    var rt = try rt_mod.MetalRuntime.init(0.70);
    defer rt.deinit();

    const lmh = dmlx_lmhead_create_with_device(rt.device()) orelse return error.LmHeadCreateFailed;
    defer dmlx_lmhead_destroy(lmh);

    // WK=8, half input, non-multiple-of-32 V, L=10 (M=16 single-weight-read tile)
    try verifyLmHeadParity(allocator, lmh, rt.queue(), 10, 1024, 137, false);
    // WK=8, bf16 input, L=16 (full M=16 tile)
    try verifyLmHeadParity(allocator, lmh, rt.queue(), 16, 1024, 211, true);
    // WK=6, half input (Gemma 4 / Inkling-2 K%768==0 pattern), L=5 (M=8) and L=13 (M=16)
    try verifyLmHeadParity(allocator, lmh, rt.queue(), 5, 768, 99, false);
    try verifyLmHeadParity(allocator, lmh, rt.queue(), 13, 768, 173, false);
    // WK=8, bf16 input (Qwen3-Omni / Qwen3.8 pattern), L=3
    try verifyLmHeadParity(allocator, lmh, rt.queue(), 3, 1024, 141, true);
}

fn cpuSampleRowRef(
    logits: []const f32,
    rp: DmlxRowSampleParams,
    rej_opt: ?draft_tree.DmlxRejectRow,
) i32 {
    const V = logits.len;
    const is_greedy = !(rp.temperature > 0.0);
    const K: usize = if (is_greedy) 1 else @min(V, @as(usize, if (rp.top_k == 0 or rp.top_k > 32) 32 else rp.top_k));

    var top_v: [32]f32 = .{-std.math.inf(f32)} ** 32;
    var top_i: [32]i32 = .{0x7fffffff} ** 32;
    for (0..V) |vi| {
        const v = logits[vi];
        const id: i32 = @intCast(vi);
        var pos: usize = K;
        for (0..K) |k| {
            if (v > top_v[k] or (v == top_v[k] and id < top_i[k])) {
                pos = k;
                break;
            }
        }
        if (pos < K) {
            var j = K - 1;
            while (j > pos) : (j -= 1) {
                top_v[j] = top_v[j - 1];
                top_i[j] = top_i[j - 1];
            }
            top_v[pos] = v;
            top_i[pos] = id;
        }
    }
    if (is_greedy or K == 1) return top_i[0];

    const inv_temp: f32 = 1.0 / @max(rp.temperature, 1e-6);
    const top_p: f32 = if (rp.top_p > 0.0 and rp.top_p <= 1.0) rp.top_p else 1.0;
    var scaled: [32]f32 = undefined;
    const mx = top_v[0] * inv_temp;
    var sum_e: f32 = 0.0;
    for (0..K) |k| {
        scaled[k] = top_v[k] * inv_temp;
        sum_e += @exp(scaled[k] - mx);
    }
    const inv_sum = 1.0 / @max(sum_e, 1e-30);

    if (rp.reject_active != 0) {
        if (rej_opt) |rr| {
            if (rr.active != 0 and rr.num_cands > 0 and rr.child_idx[0] < rr.num_cands) {
                const cid: i32 = @intCast(rr.cand_ids[rr.child_idx[0]]);
                var kept_id: [32]i32 = undefined;
                var kept_p: [32]f32 = undefined;
                var m: usize = 0;
                var cum: f32 = 0.0;
                var ksum: f32 = 0.0;
                for (0..K) |k| {
                    if (k > 0 and top_p < 1.0 and cum >= top_p) break;
                    const pr = @exp(scaled[k] - mx) * inv_sum;
                    cum += pr;
                    kept_id[m] = top_i[k];
                    kept_p[m] = pr;
                    ksum += pr;
                    m += 1;
                }
                for (0..m) |j| {
                    if (kept_id[j] == cid and rr.child_u[0] * rr.cand_q[rr.child_idx[0]] < kept_p[j] / @max(ksum, 1e-30)) {
                        return cid;
                    }
                }
            }
        }
    }

    var cum: f32 = 0.0;
    var best_g: f32 = -std.math.inf(f32);
    var best_tok: i32 = top_i[0];
    for (0..K) |k| {
        if (k > 0 and top_p < 1.0 and cum >= top_p) break;
        const p = @exp(scaled[k] - mx) * inv_sum;
        cum += p;
        const g = scaled[k] + draft_tree.keyedGumbel(rp.seed, rp.key_pos, @intCast(top_i[k]));
        if (g > best_g or (g == best_g and top_i[k] < best_tok)) {
            best_g = g;
            best_tok = top_i[k];
        }
    }
    return best_tok;
}

fn verifyLmHeadSampleParity(
    allocator: std.mem.Allocator,
    lmh: *DmlxLmHead,
    queue: ?*anyopaque,
    L: usize,
    K: usize,
    V: usize,
    input_is_bf16: bool,
    round_bf16: bool,
    softcap: f32,
) !void {
    const groups = K / 64;
    const words_per_row = K / 8;

    const x_u16 = try allocator.alloc(u16, L * K);
    defer allocator.free(x_u16);
    const x_f32 = try allocator.alloc(f32, L * K);
    defer allocator.free(x_f32);
    const w_q = try allocator.alloc(u32, V * words_per_row);
    defer allocator.free(w_q);
    const scales = try allocator.alloc(u16, V * groups);
    defer allocator.free(scales);
    const biases = try allocator.alloc(u16, V * groups);
    defer allocator.free(biases);

    var prng = std.Random.DefaultPrng.init(0x5A11_0001 ^ (@as(u64, L) << 16) ^ @as(u64, K) ^ @as(u64, V));
    const rng = prng.random();
    for (0..L * K) |i| {
        const val = (rng.float(f32) - 0.5) * 0.6;
        if (input_is_bf16) {
            const b = f32ToBf16(val);
            x_u16[i] = b;
            x_f32[i] = bf16ToF32(b);
        } else {
            const h: f16 = @floatCast(val);
            x_u16[i] = @bitCast(h);
            x_f32[i] = @floatCast(h);
        }
    }
    for (0..V * words_per_row) |i| w_q[i] = rng.int(u32);
    for (0..V * groups) |i| {
        scales[i] = f32ToBf16(0.03 + rng.float(f32) * 0.08);
        biases[i] = f32ToBf16((rng.float(f32) - 0.5) * 0.2);
    }

    // Plant clear top candidates per row so float rounding noise never flips top-K order.
    for (0..L) |r| {
        const target_v = (r * 29 + 7) % V;
        for (0..groups) |g| {
            scales[target_v * groups + g] = f32ToBf16(0.4);
            biases[target_v * groups + g] = f32ToBf16(0.0);
        }
        for (0..K) |k| {
            const nibble: u32 = if (x_f32[r * K + k] >= 0.0) 15 else 0;
            const w_idx = target_v * words_per_row + (k / 8);
            const shift: u5 = @intCast((k % 8) * 4);
            w_q[w_idx] = (w_q[w_idx] & ~(@as(u32, 0xF) << shift)) | (nibble << shift);
        }
    }

    var row_params = [_]DmlxRowSampleParams{.{}} ** 32;
    var rej_rows = [_]draft_tree.DmlxRejectRow{.{}} ** 32;
    const logits = try allocator.alloc(f32, V);
    defer allocator.free(logits);
    var expected: [32]i32 = undefined;

    for (0..L) |r| {
        for (0..V) |v| {
            var acc: f32 = 0.0;
            for (0..groups) |g| {
                const sc = bf16ToF32(scales[v * groups + g]);
                const bs = bf16ToF32(biases[v * groups + g]);
                for (0..8) |wi| {
                    const word = w_q[v * words_per_row + g * 8 + wi];
                    inline for (0..8) |nib| {
                        const q: f32 = @floatFromInt((word >> @intCast(nib * 4)) & 0xF);
                        acc += x_f32[r * K + g * 64 + wi * 8 + nib] * (q * sc + bs);
                    }
                }
            }
            if (round_bf16) acc = bf16ToF32(f32ToBf16(acc));
            if (softcap > 0.0) acc = softcap * std.math.tanh(acc / softcap);
            logits[v] = acc;
        }
        const winner = (r * 29 + 7) % V;
        switch (r % 4) {
            0 => row_params[r] = .{ .temperature = 0.0, .top_p = 1.0, .top_k = 1, .reject_active = 0, .seed = 0, .key_pos = r },
            1 => row_params[r] = .{ .temperature = 0.7, .top_p = 0.9, .top_k = 16, .reject_active = 0, .seed = 0x1234_5678 + r, .key_pos = 100 + r },
            2 => row_params[r] = .{ .temperature = 1.1, .top_p = 0.95, .top_k = 32, .reject_active = 0, .seed = 0x9ABC_DEF0 + r, .key_pos = 200 + r },
            else => {
                row_params[r] = .{ .temperature = 0.8, .top_p = 0.95, .top_k = 20, .reject_active = 1, .seed = 0x5555_1111 + r, .key_pos = 300 + r };
                var rr: draft_tree.DmlxRejectRow = .{};
                rr.cand_ids[0] = @intCast(winner);
                rr.cand_q[0] = 0.5;
                rr.child_idx[0] = 0;
                rr.child_u[0] = 0.0; // guaranteed accept when p(winner) > 0
                rr.num_cands = 1;
                rr.active = 1;
                rej_rows[r] = rr;
            },
        }
        expected[r] = cpuSampleRowRef(logits, row_params[r], if (row_params[r].reject_active != 0) rej_rows[r] else null);
    }

    var got: [32]i32 = undefined;
    const rc = dmlx_lmhead_run_sample_q4_g64_sync(
        lmh,
        queue,
        x_u16.ptr,
        if (input_is_bf16) 1 else 0,
        if (round_bf16) 1 else 0,
        softcap,
        w_q.ptr,
        scales.ptr,
        biases.ptr,
        &row_params,
        @ptrCast(&rej_rows),
        &got,
        @intCast(L),
        @intCast(K),
        @intCast(V),
    );
    try std.testing.expectEqual(@as(c_int, 0), rc);
    try std.testing.expectEqualSlices(i32, expected[0..L], got[0..L]);
}

test "DmlxLmHead Q4_G64 fused softcap + heterogeneous Top-K sampling matches CPU reference across M=8/M=16" {
    const allocator = std.testing.allocator;
    var rt = try rt_mod.MetalRuntime.init(0.70);
    defer rt.deinit();

    const lmh = dmlx_lmhead_create_with_device(rt.device()) orelse return error.LmHeadCreateFailed;
    defer dmlx_lmhead_destroy(lmh);

    // M <= 8, WK=6, softcap=30.0 (Gemma 4 pattern), mixed greedy/Gumbel/reject rows
    try verifyLmHeadSampleParity(allocator, lmh, rt.queue(), 5, 768, 257, false, false, 30.0);
    // M = 12 (M=16 single-weight-read), WK=8, BF16 rounded (Qwen3.8 pattern), no softcap
    try verifyLmHeadSampleParity(allocator, lmh, rt.queue(), 12, 1024, 311, true, true, 0.0);
    // M = 16 (full M=16), WK=6, softcap=30.0, f16 input
    try verifyLmHeadSampleParity(allocator, lmh, rt.queue(), 16, 768, 289, false, false, 30.0);
    // M = 21 (> 16 chunked concurrent batch), WK=8, BF16 rounded, mixed greedy/Gumbel/reject across chunks
    try verifyLmHeadSampleParity(allocator, lmh, rt.queue(), 21, 1024, 263, true, true, 0.0);
}
