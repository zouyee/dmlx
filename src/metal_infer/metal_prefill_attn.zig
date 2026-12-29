// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

//! Shared Zero-MLX Prefill Causal GQA FlashAttention primitive.

const std = @import("std");
const rt_mod = @import("metal_runtime.zig");
const shim = @import("metal_shim.zig");
const shaders = @import("shaders.zig");
const runtime_config = @import("../runtime_config.zig");

const LOG2E: f32 = 1.4426950408889634;

const DmlxPrefillAttnParams = extern struct {
    S: u32,
    old_kv_len: u32,
    kv_cap: u32,
    prefix_len: u32,
    prefix_cap: u32,
    n_heads: u32,
    n_kv_heads: u32,
    gqa_ratio: u32,
    sliding_window: u32,
    gate_row_stride: u32,
    gate_head_stride: u32,
    gate_head_offset: u32,
    scale_log2: f32,
    has_bidir: u32,
    q_blocks_per_tg: u32,
    k_eq_v: u32,
};

pub const DmlxPrefillAttnImpl = struct {
    dev: ?*anyopaque = null,
    queue: ?*anyopaque = null,
    libs: [3]?*anyopaque = .{ null, null, null },
    pso: [2][3][2][2]?*anyopaque = .{.{.{.{ null, null }} ** 2} ** 3} ** 2,
    mpp_libs: [3]?*anyopaque = .{ null, null, null },
    mpp_pso: [2][3][2][2]?*anyopaque = .{.{.{.{ null, null }} ** 2} ** 3} ** 2,
    mpp_enabled_hd: [3]bool = .{ false, false, false },
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    shared_rt: ?*rt_mod.c_api.DmlxMetalRuntime = null,
    refcount: std.atomic.Value(u32) = std.atomic.Value(u32).init(1),

    const hd_defines = [3][*:0]const u8{
        "#define DMLX_PREFILL_ATTN_HD 128",
        "#define DMLX_PREFILL_ATTN_HD 256",
        "#define DMLX_PREFILL_ATTN_HD 512",
    };

    fn deinit(self: *DmlxPrefillAttnImpl) void {
        for (0..2) |qi| {
            for (0..3) |hi| {
                for (0..2) |oi| {
                    for (0..2) |gi| {
                        shim.release(&self.pso[qi][hi][oi][gi]);
                        shim.release(&self.mpp_pso[qi][hi][oi][gi]);
                    }
                }
            }
        }
        for (&self.libs) |*l| shim.release(l);
        for (&self.mpp_libs) |*l| shim.release(l);
        _ = std.c.pthread_mutex_destroy(&self.mu);
        shim.release(&self.queue);
        shim.release(&self.dev);
    }

    fn getPso(self: *DmlxPrefillAttnImpl, qi: usize, hi: usize, oi: usize, gi: usize) ?*anyopaque {
        if (@atomicLoad(?*anyopaque, &self.pso[qi][hi][oi][gi], .acquire)) |p| return p;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.pso[qi][hi][oi][gi]) |p| return p;
        const dev = self.dev orelse return null;
        const lib = self.libs[hi] orelse blk: {
            const compiled = shim.compileLibraryWithDefines(dev, hd_defines[hi], false, shaders.dmlx_shader_metal_prefill_attn(), true, 3, 1, "metal_prefill_attn") orelse return null;
            self.libs[hi] = compiled;
            break :blk compiled;
        };
        const p = shim.makePso(dev, lib, k_prefill_attn_names[qi][hi][oi][gi], "metal_prefill_attn") orelse return null;
        @atomicStore(?*anyopaque, &self.pso[qi][hi][oi][gi], p, .release);
        return p;
    }

    fn getMppPso(self: *DmlxPrefillAttnImpl, qi: usize, hi: usize, oi: usize, gi: usize) ?*anyopaque {
        if (!self.mpp_enabled_hd[hi]) return null;
        if (@atomicLoad(?*anyopaque, &self.mpp_pso[qi][hi][oi][gi], .acquire)) |p| return p;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.mpp_pso[qi][hi][oi][gi]) |p| return p;
        const dev = self.dev orelse return null;
        const lib = self.mpp_libs[hi] orelse blk: {
            const compiled = shim.compileLibraryWithDefines(dev, hd_defines[hi], false, shaders.dmlx_shader_metal_prefill_attn_mpp(), true, 4, 0, "metal_prefill_attn_mpp") orelse return null;
            self.mpp_libs[hi] = compiled;
            break :blk compiled;
        };
        const p = shim.makePso(dev, lib, k_prefill_attn_mpp_names[qi][hi][oi][gi], "metal_prefill_attn_mpp") orelse return null;
        @atomicStore(?*anyopaque, &self.mpp_pso[qi][hi][oi][gi], p, .release);
        return p;
    }
};

const k_prefill_attn_mpp_names = [2][3][2][2][*:0]const u8{
    .{
        .{
            .{ "dmlx_prefill_attn_mpp_hd128_bf16", "dmlx_prefill_attn_mpp_hd128_bf16_gate" },
            .{ "dmlx_prefill_attn_mpp_hd128_f16", "dmlx_prefill_attn_mpp_hd128_f16_gate" },
        },
        .{
            .{ "dmlx_prefill_attn_mpp_hd256_bf16", "dmlx_prefill_attn_mpp_hd256_bf16_gate" },
            .{ "dmlx_prefill_attn_mpp_hd256_f16", "dmlx_prefill_attn_mpp_hd256_f16_gate" },
        },
        .{
            .{ "dmlx_prefill_attn_mpp_hd512_bf16", "dmlx_prefill_attn_mpp_hd512_bf16_gate" },
            .{ "dmlx_prefill_attn_mpp_hd512_f16", "dmlx_prefill_attn_mpp_hd512_f16_gate" },
        },
    },
    .{
        .{
            .{ "dmlx_prefill_attn_mpp_hd128_bf16_q8", "dmlx_prefill_attn_mpp_hd128_bf16_gate_q8" },
            .{ "dmlx_prefill_attn_mpp_hd128_f16_q8", "dmlx_prefill_attn_mpp_hd128_f16_gate_q8" },
        },
        .{
            .{ "dmlx_prefill_attn_mpp_hd256_bf16_q8", "dmlx_prefill_attn_mpp_hd256_bf16_gate_q8" },
            .{ "dmlx_prefill_attn_mpp_hd256_f16_q8", "dmlx_prefill_attn_mpp_hd256_f16_gate_q8" },
        },
        .{
            .{ "dmlx_prefill_attn_mpp_hd512_bf16_q8", "dmlx_prefill_attn_mpp_hd512_bf16_gate_q8" },
            .{ "dmlx_prefill_attn_mpp_hd512_f16_q8", "dmlx_prefill_attn_mpp_hd512_f16_gate_q8" },
        },
    },
};

const k_prefill_attn_names = [2][3][2][2][*:0]const u8{
    .{
        .{
            .{ "dmlx_prefill_attn_hd128_bf16", "dmlx_prefill_attn_hd128_bf16_gate" },
            .{ "dmlx_prefill_attn_hd128_f16", "dmlx_prefill_attn_hd128_f16_gate" },
        },
        .{
            .{ "dmlx_prefill_attn_hd256_bf16", "dmlx_prefill_attn_hd256_bf16_gate" },
            .{ "dmlx_prefill_attn_hd256_f16", "dmlx_prefill_attn_hd256_f16_gate" },
        },
        .{
            .{ "dmlx_prefill_attn_hd512_bf16", "dmlx_prefill_attn_hd512_bf16_gate" },
            .{ "dmlx_prefill_attn_hd512_f16", "dmlx_prefill_attn_hd512_f16_gate" },
        },
    },
    .{
        .{
            .{ "dmlx_prefill_attn_hd128_bf16_q8", "dmlx_prefill_attn_hd128_bf16_gate_q8" },
            .{ "dmlx_prefill_attn_hd128_f16_q8", "dmlx_prefill_attn_hd128_f16_gate_q8" },
        },
        .{
            .{ "dmlx_prefill_attn_hd256_bf16_q8", "dmlx_prefill_attn_hd256_bf16_gate_q8" },
            .{ "dmlx_prefill_attn_hd256_f16_q8", "dmlx_prefill_attn_hd256_f16_gate_q8" },
        },
        .{
            .{ "dmlx_prefill_attn_hd512_bf16_q8", "dmlx_prefill_attn_hd512_bf16_gate_q8" },
            .{ "dmlx_prefill_attn_hd512_f16_q8", "dmlx_prefill_attn_hd512_f16_gate_q8" },
        },
    },
};

fn createPrefillAttnImpl(borrowed_dev: ?*anyopaque, borrowed_queue: ?*anyopaque) ?*DmlxPrefillAttnImpl {
    const raw_dev = borrowed_dev orelse return null;
    const raw_queue = borrowed_queue orelse return null;
    const has_m4 = shim.supportsMetal4Dev(raw_dev);
    const has_nax = shim.supportsNax(raw_dev);
    const a = std.heap.c_allocator.create(DmlxPrefillAttnImpl) catch return null;
    a.* = .{
        .dev = shim.retain(raw_dev),
        .queue = shim.retain(raw_queue),
        .mpp_enabled_hd = .{
            runtime_config.metalAttnMppEnabled(has_m4, has_nax, 128),
            runtime_config.metalAttnMppEnabled(has_m4, has_nax, 256),
            runtime_config.metalAttnMppEnabled(has_m4, has_nax, 512),
        },
    };
    return a;
}

pub export fn dmlx_prefill_attn_create(rt: ?*rt_mod.c_api.DmlxMetalRuntime) callconv(.c) ?*c_api.DmlxPrefillAttn {
    const r = rt orelse return null;
    if (rt_mod.sharedPrefillAttnSlot(r)) |shared| {
        _ = std.c.pthread_mutex_lock(shared.mu);
        defer _ = std.c.pthread_mutex_unlock(shared.mu);
        if (shared.slot.*) |existing| {
            const a: *DmlxPrefillAttnImpl = @ptrCast(@alignCast(existing));
            _ = a.refcount.fetchAdd(1, .acq_rel);
            return @ptrCast(a);
        }
        const a = createPrefillAttnImpl(rt_mod.c_api.dmlx_rt_device(r), rt_mod.c_api.dmlx_rt_queue(r)) orelse return null;
        a.shared_rt = r;
        shared.slot.* = @ptrCast(a);
        return @ptrCast(a);
    }
    const a = createPrefillAttnImpl(rt_mod.c_api.dmlx_rt_device(r), rt_mod.c_api.dmlx_rt_queue(r)) orelse return null;
    return @ptrCast(a);
}

pub export fn dmlx_prefill_attn_create_with_device(mtl_dev: ?*anyopaque, mtl_queue: ?*anyopaque) callconv(.c) ?*c_api.DmlxPrefillAttn {
    const a = createPrefillAttnImpl(mtl_dev, mtl_queue) orelse return null;
    return @ptrCast(a);
}

pub export fn dmlx_prefill_attn_destroy(a_opt: ?*c_api.DmlxPrefillAttn) callconv(.c) void {
    const raw = a_opt orelse return;
    const a: *DmlxPrefillAttnImpl = @ptrCast(@alignCast(raw));
    if (a.shared_rt) |r| {
        if (rt_mod.sharedPrefillAttnSlot(r)) |shared| {
            _ = std.c.pthread_mutex_lock(shared.mu);
            const prev = a.refcount.fetchSub(1, .acq_rel);
            if (prev > 1) {
                _ = std.c.pthread_mutex_unlock(shared.mu);
                return;
            }
            if (shared.slot.* == @as(?*anyopaque, @ptrCast(a))) shared.slot.* = null;
            _ = std.c.pthread_mutex_unlock(shared.mu);
        }
    } else if (a.refcount.fetchSub(1, .acq_rel) > 1) {
        return;
    }
    a.deinit();
    std.heap.c_allocator.destroy(a);
}

pub export fn dmlx_prefill_attn_encode(
    a_opt: ?*c_api.DmlxPrefillAttn,
    mtl_compute_enc: ?*anyopaque,
    d_opt: ?*const c_api.DmlxPrefillAttnDesc,
) callconv(.c) c_int {
    const raw = a_opt orelse return -1;
    const enc = mtl_compute_enc orelse return -1;
    const d = d_opt orelse return -1;
    const a: *DmlxPrefillAttnImpl = @ptrCast(@alignCast(raw));

    if (d.q_buf == null or d.k_slab == null or d.v_slab == null or d.out_buf == null) return -1;
    if (d.S == 0 or d.n_heads == 0 or d.n_kv_heads == 0) return -2;
    if (d.n_heads % d.n_kv_heads != 0) return -2;
    const gqa_ratio = d.n_heads / d.n_kv_heads;
    if (gqa_ratio == 0 or gqa_ratio > 32) return -2;

    if (d.prefix_len > 0) {
        if (d.prefix_k_slab == null or d.prefix_v_slab == null) return -2;
        if (d.prefix_cap < d.prefix_len) return -2;
    }
    const total_kv_needed: u64 = @as(u64, d.old_kv_len) + @as(u64, d.S);
    const total_kv_cap: u64 = @as(u64, d.kv_cap) + @as(u64, d.prefix_len);
    if (d.sliding_window > 0 and d.prefix_len == 0) {
        if (d.kv_cap < d.sliding_window) return -2;
    } else if (total_kv_needed > total_kv_cap) {
        return -2;
    }
    if (d.gate_buf != null) {
        if ((d.S > 1 and d.gate_row_stride == 0) or (d.n_heads > 1 and d.gate_head_stride == 0)) return -2;
    }

    const hd_idx: usize = switch (d.head_dim) {
        128 => 0,
        256 => 1,
        512 => 2,
        else => return -2,
    };
    const kv_q8_idx: usize = if (d.kv_is_q8 != 0) 1 else 0;
    if (kv_q8_idx != 0) {
        if (d.k_meta == null or d.v_meta == null) return -2;
        if (d.prefix_len > 0 and (d.prefix_k_meta == null or d.prefix_v_meta == null)) return -2;
    }
    const out_idx: usize = if (d.out_is_f16 != 0) 1 else 0;
    const gate_idx: usize = if (d.gate_buf != null) 1 else 0;
    // Keep short cold prompts (S < 64 and total KV < 256) on Metal 3.1 exact FP32-MMA BQ=8:
    // BQ=32 MPP tiles are >50% padded/causally masked below S=64 and cast P to BF16 for
    // negligible attention FLOPs. All chunks S >= 64 and long-context warm tails >= 256 use MPP.
    const can_mpp = a.mpp_enabled_hd[hd_idx] and (d.S >= 64 or (d.S >= 16 and total_kv_needed >= 256));
    const mpp_pso = if (can_mpp) a.getMppPso(kv_q8_idx, hd_idx, out_idx, gate_idx) else null;
    const use_mpp = (mpp_pso != null);
    const pso = if (use_mpp) mpp_pso.? else (a.getPso(kv_q8_idx, hd_idx, out_idx, gate_idx) orelse return -1);

    const pk = if (d.prefix_len > 0) d.prefix_k_slab else d.k_slab;
    const pk_off = if (d.prefix_len > 0) d.prefix_k_off else d.k_off;
    const pv = if (d.prefix_len > 0) d.prefix_v_slab else d.v_slab;
    const pv_off = if (d.prefix_len > 0) d.prefix_v_off else d.v_off;
    const km = if (kv_q8_idx != 0 and d.k_meta != null) d.k_meta else d.k_slab;
    const km_off = if (kv_q8_idx != 0 and d.k_meta != null) d.k_meta_off else d.k_off;
    const vm = if (kv_q8_idx != 0 and d.v_meta != null) d.v_meta else d.v_slab;
    const vm_off = if (kv_q8_idx != 0 and d.v_meta != null) d.v_meta_off else d.v_off;
    const pkm = if (kv_q8_idx != 0 and d.prefix_len > 0 and d.prefix_k_meta != null) d.prefix_k_meta else km;
    const pkm_off = if (kv_q8_idx != 0 and d.prefix_len > 0 and d.prefix_k_meta != null) d.prefix_k_meta_off else km_off;
    const pvm = if (kv_q8_idx != 0 and d.prefix_len > 0 and d.prefix_v_meta != null) d.prefix_v_meta else vm;
    const pvm_off = if (kv_q8_idx != 0 and d.prefix_len > 0 and d.prefix_v_meta != null) d.prefix_v_meta_off else vm_off;
    const gb = if (d.gate_buf != null) d.gate_buf else d.q_buf;
    const gb_off = if (d.gate_buf != null) d.gate_off else d.q_off;
    const bidir = if (d.bidir_group_ids != null) d.bidir_group_ids else d.q_buf;
    const bidir_off = if (d.bidir_group_ids != null) d.bidir_group_ids_off else d.q_off;

    const eff_scale: f32 = if (d.attn_scale > 0.0) d.attn_scale else (1.0 / @sqrt(@as(f32, @floatFromInt(d.head_dim))));
    const s_blocks8: u32 = (d.S + 7) / 8;
    const mpp_bq: u32 = if (hd_idx == 0) 16 else 32;
    const mpp_s_blocks: u32 = (d.S + mpp_bq - 1) / mpp_bq;
    const heads_per_tg_le256: u32 = @min(gqa_ratio, 8);
    const mpp_q_cap: u32 = if (hd_idx == 0) 8 else 1;
    const mpp_head_groups: u32 = (gqa_ratio + mpp_q_cap - 1) / mpp_q_cap;
    const mpp_heads_per_tg: u32 = (gqa_ratio + mpp_head_groups - 1) / mpp_head_groups;
    // Pack multiple Q blocks per TG for low-GQA layers (e.g. Gemma 4 sliding gqa=2).
    const q_blocks_per_tg: u32 = if (use_mpp)
        (if (mpp_heads_per_tg < mpp_q_cap and mpp_s_blocks > 1) @min(mpp_q_cap / mpp_heads_per_tg, mpp_s_blocks) else 1)
    else if (hd_idx != 2 and heads_per_tg_le256 <= 4 and s_blocks8 > 1)
        @min(8 / heads_per_tg_le256, s_blocks8)
    else
        1;
    const k_eq_v: u32 = if (d.k_slab == d.v_slab and d.k_off == d.v_off and
        (kv_q8_idx == 0 or (d.k_meta == d.v_meta and d.k_meta_off == d.v_meta_off)) and
        (d.prefix_len == 0 or (d.prefix_k_slab == d.prefix_v_slab and d.prefix_k_off == d.prefix_v_off and
            (kv_q8_idx == 0 or (d.prefix_k_meta == d.prefix_v_meta and d.prefix_k_meta_off == d.prefix_v_meta_off))))) 1 else 0;
    const prm = DmlxPrefillAttnParams{
        .S = d.S,
        .old_kv_len = d.old_kv_len,
        .kv_cap = d.kv_cap,
        .prefix_len = d.prefix_len,
        .prefix_cap = if (d.prefix_len > 0) d.prefix_cap else d.kv_cap,
        .n_heads = d.n_heads,
        .n_kv_heads = d.n_kv_heads,
        .gqa_ratio = gqa_ratio,
        .sliding_window = d.sliding_window,
        .gate_row_stride = d.gate_row_stride,
        .gate_head_stride = d.gate_head_stride,
        .gate_head_offset = d.gate_head_offset,
        .scale_log2 = eff_scale * LOG2E,
        .has_bidir = if (d.bidir_group_ids != null) 1 else 0,
        .q_blocks_per_tg = q_blocks_per_tg,
        .k_eq_v = k_eq_v,
    };

    var disp = shim.Dispatch{ .pso = pso };
    disp.setBuf(0, d.q_buf, d.q_off);
    disp.setBuf(1, d.k_slab, d.k_off);
    disp.setBuf(2, d.v_slab, d.v_off);
    disp.setBuf(3, pk, pk_off);
    disp.setBuf(4, pv, pv_off);
    disp.setBuf(5, gb, gb_off);
    disp.setBuf(6, d.out_buf, d.out_off);
    disp.setBytes(7, &prm);
    disp.setBuf(8, bidir, bidir_off);
    disp.setBuf(9, km, km_off);
    disp.setBuf(10, vm, vm_off);
    disp.setBuf(11, pkm, pkm_off);
    disp.setBuf(12, pvm, pvm_off);

    if (use_mpp) {
        const d_splits: u32 = if (hd_idx == 0) 1 else (d.head_dim / 64);
        const y_blocks = (mpp_s_blocks + q_blocks_per_tg - 1) / q_blocks_per_tg;
        disp.grid = .{ d.n_kv_heads * mpp_head_groups, y_blocks, 1 };
        disp.tg = .{ mpp_heads_per_tg * q_blocks_per_tg * d_splits * 32, 1, 1 };
    } else if (hd_idx == 2) {
        const heads_per_tg: u32 = @min(gqa_ratio, 4);
        const head_groups = (gqa_ratio + 3) / 4;
        disp.grid = .{ d.n_kv_heads * head_groups, s_blocks8, 1 };
        disp.tg = .{ heads_per_tg * 2 * 32, 1, 1 };
    } else {
        const sg_groups = (gqa_ratio + 7) / 8;
        const y_blocks = (s_blocks8 + q_blocks_per_tg - 1) / q_blocks_per_tg;
        disp.grid = .{ d.n_kv_heads * sg_groups, y_blocks, 1 };
        disp.tg = .{ heads_per_tg_le256 * q_blocks_per_tg * 32, 1, 1 };
    }
    shim.dispatch(enc, &disp);
    return 0;
}

pub export fn dmlx_prefill_attn_run(
    a_opt: ?*c_api.DmlxPrefillAttn,
    desc: ?*const c_api.DmlxPrefillAttnDesc,
) callconv(.c) c_int {
    const raw = a_opt orelse return -1;
    const d = desc orelse return -1;
    const a: *DmlxPrefillAttnImpl = @ptrCast(@alignCast(raw));
    const cb = shim.c_api.dmlx_mtl_cmdbuf_create(a.queue, 1) orelse return -3;
    defer shim.c_api.dmlx_mtl_release(cb);
    const enc = shim.c_api.dmlx_mtl_enc_compute(cb, 0) orelse return -3;
    defer shim.c_api.dmlx_mtl_release(enc);
    const rc = dmlx_prefill_attn_encode(raw, enc, d);
    shim.c_api.dmlx_mtl_enc_end(enc);
    if (rc != 0) return rc;
    shim.c_api.dmlx_mtl_cmdbuf_commit(cb);
    shim.c_api.dmlx_mtl_cmdbuf_wait(cb);
    return if (shim.c_api.dmlx_mtl_cmdbuf_has_error(cb) != 0) -3 else 0;
}

const self_mod = @This();

pub const c_api = struct {
    pub const DmlxPrefillAttn = opaque {};

    pub const DmlxPrefillAttnDesc = extern struct {
        q_buf: ?*anyopaque,
        q_off: usize = 0,
        k_slab: ?*anyopaque,
        k_off: usize = 0,
        v_slab: ?*anyopaque,
        v_off: usize = 0,
        out_buf: ?*anyopaque,
        out_off: usize = 0,

        prefix_k_slab: ?*anyopaque = null,
        prefix_k_off: usize = 0,
        prefix_v_slab: ?*anyopaque = null,
        prefix_v_off: usize = 0,
        prefix_len: u32 = 0,
        prefix_cap: u32 = 0,

        gate_buf: ?*anyopaque = null,
        gate_off: usize = 0,
        gate_row_stride: u32 = 0,
        gate_head_stride: u32 = 0,
        gate_head_offset: u32 = 0,

        S: u32,
        old_kv_len: u32,
        kv_cap: u32,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        sliding_window: u32 = 0,
        out_is_f16: i32 = 0,
        kv_is_q8: i32 = 0,
        k_meta: ?*anyopaque = null,
        k_meta_off: usize = 0,
        v_meta: ?*anyopaque = null,
        v_meta_off: usize = 0,
        attn_scale: f32 = 0.0,
        _pad_scale: u32 = 0,
        bidir_group_ids: ?*anyopaque = null,
        bidir_group_ids_off: usize = 0,
        prefix_k_meta: ?*anyopaque = null,
        prefix_k_meta_off: usize = 0,
        prefix_v_meta: ?*anyopaque = null,
        prefix_v_meta_off: usize = 0,
    };

    pub const dmlx_prefill_attn_create = self_mod.dmlx_prefill_attn_create;
    pub const dmlx_prefill_attn_destroy = self_mod.dmlx_prefill_attn_destroy;
    pub const dmlx_prefill_attn_run = self_mod.dmlx_prefill_attn_run;
};

pub const PrefillAttn = struct {
    handle: *c_api.DmlxPrefillAttn,

    pub fn init(rt: *rt_mod.MetalRuntime) !PrefillAttn {
        const h = c_api.dmlx_prefill_attn_create(rt.handle) orelse return error.PrefillAttnInitFailed;
        return .{ .handle = h };
    }

    pub fn deinit(self: *PrefillAttn) void {
        c_api.dmlx_prefill_attn_destroy(self.handle);
    }

    pub fn run(self: *PrefillAttn, desc: *const c_api.DmlxPrefillAttnDesc) !void {
        const rc = c_api.dmlx_prefill_attn_run(self.handle, desc);
        if (rc != 0) return error.PrefillAttnFailed;
    }
};

fn f32ToBf16(v: f32) u16 {
    const u: u32 = @bitCast(v);
    const round: u32 = 0x7FFF + ((u >> 16) & 1);
    return @truncate((u + round) >> 16);
}

fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn runCaseAndCheck(
    allocator: std.mem.Allocator,
    rt: *rt_mod.MetalRuntime,
    attn: *PrefillAttn,
    S: u32,
    old_kv_len: u32,
    prefix_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    sliding_window: u32,
    use_gate: bool,
    out_is_f16: bool,
    seed: u64,
) !void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();

    const total_kv = old_kv_len + S;
    const prefix_cap: u32 = if (prefix_len > 0) prefix_len + 4 else 0;
    const kv_cap: u32 = (total_kv - prefix_len) + 8;

    var bq = try rt.allocBuf(@as(usize, S) * n_heads * head_dim * 2, false);
    defer rt.freeBuf(&bq);
    var bk = try rt.allocBuf(@as(usize, n_kv_heads) * kv_cap * head_dim * 2, false);
    defer rt.freeBuf(&bk);
    var bv = try rt.allocBuf(@as(usize, n_kv_heads) * kv_cap * head_dim * 2, false);
    defer rt.freeBuf(&bv);
    var bo = try rt.allocBuf(@as(usize, S) * n_heads * head_dim * 2, false);
    defer rt.freeBuf(&bo);

    var bpk: ?rt_mod.Buf = null;
    var bpv: ?rt_mod.Buf = null;
    defer if (bpk) |*b| rt.freeBuf(b);
    defer if (bpv) |*b| rt.freeBuf(b);
    if (prefix_len > 0) {
        bpk = try rt.allocBuf(@as(usize, n_kv_heads) * prefix_cap * head_dim * 2, false);
        bpv = try rt.allocBuf(@as(usize, n_kv_heads) * prefix_cap * head_dim * 2, false);
        for (bpk.?.asSlice(u16)) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 0.4);
        for (bpv.?.asSlice(u16)) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 0.4);
    }

    var bgate: ?rt_mod.Buf = null;
    defer if (bgate) |*b| rt.freeBuf(b);
    const gate_head_stride = head_dim * 2;
    const gate_row_stride = n_heads * gate_head_stride;
    if (use_gate) {
        bgate = try rt.allocBuf(@as(usize, S) * gate_row_stride * 2, false);
        for (bgate.?.asSlice(u16)) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 2.0);
    }

    for (bq.asSlice(u16)) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 0.4);
    for (bk.asSlice(u16)) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 0.4);
    for (bv.asSlice(u16)) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 0.4);

    const desc = c_api.DmlxPrefillAttnDesc{
        .q_buf = bq.raw.mtl_buf,
        .k_slab = bk.raw.mtl_buf,
        .v_slab = bv.raw.mtl_buf,
        .out_buf = bo.raw.mtl_buf,
        .prefix_k_slab = if (bpk) |b| b.raw.mtl_buf else null,
        .prefix_v_slab = if (bpv) |b| b.raw.mtl_buf else null,
        .prefix_len = prefix_len,
        .prefix_cap = prefix_cap,
        .gate_buf = if (bgate) |b| b.raw.mtl_buf else null,
        .gate_row_stride = gate_row_stride,
        .gate_head_stride = gate_head_stride,
        .gate_head_offset = head_dim,
        .S = S,
        .old_kv_len = old_kv_len,
        .kv_cap = kv_cap,
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .sliding_window = sliding_window,
        .out_is_f16 = if (out_is_f16) 1 else 0,
    };
    try attn.run(&desc);

    const q_s = bq.asConstSlice(u16);
    const k_s = bk.asConstSlice(u16);
    const v_s = bv.asConstSlice(u16);
    const pk_s = if (bpk) |b| b.asConstSlice(u16) else &[_]u16{};
    const pv_s = if (bpv) |b| b.asConstSlice(u16) else &[_]u16{};
    const g_s = if (bgate) |b| b.asConstSlice(u16) else &[_]u16{};

    const scores = try allocator.alloc(f32, total_kv);
    defer allocator.free(scores);
    const gqa = n_heads / n_kv_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

    var max_diff: f32 = 0.0;
    for (0..S) |r| {
        const qpos = old_kv_len + @as(u32, @intCast(r));
        for (0..n_heads) |h| {
            const hk = h / gqa;
            var smax: f32 = -std.math.inf(f32);
            for (0..total_kv) |kp_us| {
                const kp: u32 = @intCast(kp_us);
                const causal_ok = kp <= qpos;
                const win_ok = (sliding_window == 0) or (kp + sliding_window > qpos);
                if (!causal_ok or !win_ok) {
                    scores[kp_us] = -std.math.inf(f32);
                    continue;
                }
                const in_pfx = kp < prefix_len;
                const kbase = if (in_pfx)
                    (hk * prefix_cap + kp) * head_dim
                else
                    (hk * kv_cap + (kp - prefix_len)) * head_dim;
                const ksrc = if (in_pfx) pk_s else k_s;
                const qbase = (r * n_heads + h) * head_dim;
                var dot: f32 = 0.0;
                for (0..head_dim) |d| dot += bf16ToF32(q_s[qbase + d]) * bf16ToF32(ksrc[kbase + d]);
                const s = dot * scale;
                scores[kp_us] = s;
                if (s > smax) smax = s;
            }
            var lsum: f32 = 0.0;
            for (0..total_kv) |kp_us| {
                if (std.math.isFinite(scores[kp_us])) {
                    scores[kp_us] = @exp(scores[kp_us] - smax);
                    lsum += scores[kp_us];
                } else {
                    scores[kp_us] = 0.0;
                }
            }
            for (0..head_dim) |d| {
                var acc: f32 = 0.0;
                for (0..total_kv) |kp_us| {
                    if (scores[kp_us] == 0.0) continue;
                    const kp: u32 = @intCast(kp_us);
                    const in_pfx = kp < prefix_len;
                    const vbase = if (in_pfx)
                        (hk * prefix_cap + kp) * head_dim
                    else
                        (hk * kv_cap + (kp - prefix_len)) * head_dim;
                    const vsrc = if (in_pfx) pv_s else v_s;
                    acc += (scores[kp_us] / lsum) * bf16ToF32(vsrc[vbase + d]);
                }
                if (use_gate) {
                    const g_idx = r * gate_row_stride + h * gate_head_stride + head_dim + d;
                    const gv = bf16ToF32(g_s[g_idx]);
                    acc *= 1.0 / (1.0 + @exp(-gv));
                }
                const o_idx = (r * n_heads + h) * head_dim + d;
                const gpu_val: f32 = if (out_is_f16)
                    @floatCast(bo.asConstSlice(f16)[o_idx])
                else
                    bf16ToF32(bo.asConstSlice(u16)[o_idx]);
                const diff = @abs(gpu_val - acc);
                if (diff > max_diff) max_diff = diff;
            }
        }
    }
    try std.testing.expect(max_diff < 5e-3);
}

test "PrefillAttn matches CPU FP32 reference across HD=128/256, GQA, prefix, gate, sliding window" {
    const allocator = std.testing.allocator;
    var rt = try rt_mod.MetalRuntime.init(0.70);
    defer rt.deinit();
    var attn = try PrefillAttn.init(&rt);
    defer attn.deinit();

    // Qwen3-Omni style: HD=128, GQA 8:1, bf16 out, no gate
    try runCaseAndCheck(allocator, &rt, &attn, 19, 13, 0, 16, 2, 128, 0, false, false, 101);
    // Qwen3.8 style: HD=256, GQA 6:1, prefix KV, sigmoid gate, f16 out
    try runCaseAndCheck(allocator, &rt, &attn, 17, 25, 11, 12, 2, 256, 0, true, true, 202);
    // Qwen4 style: HD=256, GQA 8:1, prefix KV, sigmoid gate, bf16 out
    try runCaseAndCheck(allocator, &rt, &attn, 21, 19, 9, 16, 2, 256, 0, true, false, 303);
    // Sliding window style: HD=128, GQA 4:1, window=16
    try runCaseAndCheck(allocator, &rt, &attn, 29, 10, 0, 8, 2, 128, 16, false, false, 404);
    // GQA 1:1 (single simdgroup TG=32), S=1, old_kv_len=0, HD=128, f16 out + gate
    try runCaseAndCheck(allocator, &rt, &attn, 1, 0, 0, 2, 2, 128, 0, true, true, 505);
    // Combined prefix KV + sliding window crossing prefix boundary (HD=128, GQA 2:1)
    try runCaseAndCheck(allocator, &rt, &attn, 15, 20, 12, 4, 2, 128, 14, false, false, 606);
    // Muse Glimmer style: HD=128, GQA 16:1 (2 TGs/KV head), sliding window, sigmoid gate, f16 out
    try runCaseAndCheck(allocator, &rt, &attn, 19, 13, 0, 32, 2, 128, 16, true, true, 707);
}

test "PrefillAttn GQA 16:1 ring sliding window wrap-around matches CPU FP32 reference" {
    const allocator = std.testing.allocator;
    var rt = try rt_mod.MetalRuntime.init(0.70);
    defer rt.deinit();
    var attn = try PrefillAttn.init(&rt);
    defer attn.deinit();

    const s: u32 = 17;
    const old_kv: u32 = 14;
    const kv_cap: u32 = 20; // old_kv + s = 31 > kv_cap = 20 -> exercises ring wrap-around
    const win: u32 = 16;
    const n_heads: u32 = 32;
    const n_kv_heads: u32 = 2;
    const hd: u32 = 128;

    var bq = try rt.allocBuf(s * n_heads * hd * 2, false);
    defer rt.freeBuf(&bq);
    var bk = try rt.allocBuf(n_kv_heads * kv_cap * hd * 2, false);
    defer rt.freeBuf(&bk);
    var bv = try rt.allocBuf(n_kv_heads * kv_cap * hd * 2, false);
    defer rt.freeBuf(&bv);
    var bo = try rt.allocBuf(s * n_heads * hd * 2, false);
    defer rt.freeBuf(&bo);

    var prng = std.Random.DefaultPrng.init(808);
    const rand = prng.random();
    const q_s = bq.asSlice(u16);
    const k_s = bk.asSlice(u16);
    const v_s = bv.asSlice(u16);
    for (q_s) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 0.5);
    for (k_s) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 0.5);
    for (v_s) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 0.5);

    var desc = std.mem.zeroes(c_api.DmlxPrefillAttnDesc);
    desc.q_buf = bq.raw.mtl_buf;
    desc.k_slab = bk.raw.mtl_buf;
    desc.v_slab = bv.raw.mtl_buf;
    desc.out_buf = bo.raw.mtl_buf;
    desc.S = s;
    desc.old_kv_len = old_kv;
    desc.kv_cap = kv_cap;
    desc.n_heads = n_heads;
    desc.n_kv_heads = n_kv_heads;
    desc.head_dim = hd;
    desc.sliding_window = win;
    desc.out_is_f16 = 1;
    try attn.run(&desc);

    const total_kv = old_kv + s;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const scores = try allocator.alloc(f32, total_kv);
    defer allocator.free(scores);
    const out_f16 = bo.asConstSlice(f16);

    var max_diff: f32 = 0.0;
    const gqa_ratio = n_heads / n_kv_heads;
    for (0..s) |r_us| {
        const r: u32 = @intCast(r_us);
        const qpos = old_kv + r;
        for (0..n_heads) |h_us| {
            const h: u32 = @intCast(h_us);
            const hk = h / gqa_ratio;
            var smax: f32 = -std.math.inf(f32);
            for (0..total_kv) |kp_us| {
                const kp: u32 = @intCast(kp_us);
                if (kp > qpos or kp + win <= qpos) {
                    scores[kp_us] = -std.math.inf(f32);
                    continue;
                }
                const slot = kp % kv_cap;
                const qbase = (r * n_heads + h) * hd;
                const kbase = (hk * kv_cap + slot) * hd;
                var dot: f32 = 0.0;
                for (0..hd) |d| dot += bf16ToF32(q_s[qbase + d]) * bf16ToF32(k_s[kbase + d]);
                const sc = dot * scale;
                scores[kp_us] = sc;
                if (sc > smax) smax = sc;
            }
            var lsum: f32 = 0.0;
            for (0..total_kv) |kp_us| {
                if (std.math.isFinite(scores[kp_us])) {
                    scores[kp_us] = @exp(scores[kp_us] - smax);
                    lsum += scores[kp_us];
                } else {
                    scores[kp_us] = 0.0;
                }
            }
            for (0..hd) |d| {
                var acc: f32 = 0.0;
                for (0..total_kv) |kp_us| {
                    if (scores[kp_us] == 0.0) continue;
                    const slot: u32 = @as(u32, @intCast(kp_us)) % kv_cap;
                    const vbase = (hk * kv_cap + slot) * hd;
                    acc += (scores[kp_us] / lsum) * bf16ToF32(v_s[vbase + d]);
                }
                const gpu_val: f32 = @floatCast(out_f16[(r * n_heads + h) * hd + d]);
                max_diff = @max(max_diff, @abs(gpu_val - acc));
            }
        }
    }
    try std.testing.expect(max_diff < 5e-3);
}

test "PrefillAttn rejects invalid descriptors and capacity overflows" {
    var rt = try rt_mod.MetalRuntime.init(0.70);
    defer rt.deinit();
    var attn = try PrefillAttn.init(&rt);
    defer attn.deinit();

    var dummy = try rt.allocBuf(4096, false);
    defer rt.freeBuf(&dummy);

    // 1. prefix_len > 0 without prefix slabs must fail instead of silently zeroing prefix_len
    var d1 = std.mem.zeroes(c_api.DmlxPrefillAttnDesc);
    d1.q_buf = dummy.raw.mtl_buf;
    d1.k_slab = dummy.raw.mtl_buf;
    d1.v_slab = dummy.raw.mtl_buf;
    d1.out_buf = dummy.raw.mtl_buf;
    d1.prefix_len = 8;
    d1.prefix_cap = 16;
    d1.S = 4;
    d1.old_kv_len = 8;
    d1.kv_cap = 16;
    d1.n_heads = 8;
    d1.n_kv_heads = 2;
    d1.head_dim = 128;
    try std.testing.expectError(error.PrefillAttnFailed, attn.run(&d1));

    // 2. old_kv_len + S > kv_cap + prefix_len must fail
    var d2 = std.mem.zeroes(c_api.DmlxPrefillAttnDesc);
    d2.q_buf = dummy.raw.mtl_buf;
    d2.k_slab = dummy.raw.mtl_buf;
    d2.v_slab = dummy.raw.mtl_buf;
    d2.out_buf = dummy.raw.mtl_buf;
    d2.S = 8;
    d2.old_kv_len = 12;
    d2.kv_cap = 16;
    d2.n_heads = 8;
    d2.n_kv_heads = 2;
    d2.head_dim = 128;
    try std.testing.expectError(error.PrefillAttnFailed, attn.run(&d2));

    // 3. gate_buf set with zero strides for S > 1 must fail
    var d3 = std.mem.zeroes(c_api.DmlxPrefillAttnDesc);
    d3.q_buf = dummy.raw.mtl_buf;
    d3.k_slab = dummy.raw.mtl_buf;
    d3.v_slab = dummy.raw.mtl_buf;
    d3.out_buf = dummy.raw.mtl_buf;
    d3.gate_buf = dummy.raw.mtl_buf;
    d3.S = 4;
    d3.old_kv_len = 0;
    d3.kv_cap = 16;
    d3.n_heads = 8;
    d3.n_kv_heads = 2;
    d3.head_dim = 128;
    try std.testing.expectError(error.PrefillAttnFailed, attn.run(&d3));

    // 4. kv_is_q8 with prefix_len > 0 and missing prefix metadata must fail
    var d4 = std.mem.zeroes(c_api.DmlxPrefillAttnDesc);
    d4.q_buf = dummy.raw.mtl_buf;
    d4.k_slab = dummy.raw.mtl_buf;
    d4.v_slab = dummy.raw.mtl_buf;
    d4.prefix_k_slab = dummy.raw.mtl_buf;
    d4.prefix_v_slab = dummy.raw.mtl_buf;
    d4.k_meta = dummy.raw.mtl_buf;
    d4.v_meta = dummy.raw.mtl_buf;
    d4.out_buf = dummy.raw.mtl_buf;
    d4.prefix_len = 8;
    d4.prefix_cap = 16;
    d4.S = 4;
    d4.old_kv_len = 8;
    d4.kv_cap = 16;
    d4.n_heads = 8;
    d4.n_kv_heads = 2;
    d4.head_dim = 128;
    d4.kv_is_q8 = 1;
    try std.testing.expectError(error.PrefillAttnFailed, attn.run(&d4));
}

fn quantizeRowQ8Gs32(
    src_f32: []const f32,
    dst_q8: []u8,
    dst_meta_bf16: []u16,
    hd: u32,
) void {
    const n_groups: usize = hd / 32;
    for (0..n_groups) |g| {
        const d0 = g * 32;
        var vmin = src_f32[d0];
        var vmax = src_f32[d0];
        for (1..32) |j| {
            vmin = @min(vmin, src_f32[d0 + j]);
            vmax = @max(vmax, src_f32[d0 + j]);
        }
        const scale: f32 = if (vmax > vmin) (vmax - vmin) / 255.0 else 0.0;
        const inv: f32 = if (scale > 0.0) 1.0 / scale else 0.0;
        dst_meta_bf16[g * 2 + 0] = f32ToBf16(scale);
        dst_meta_bf16[g * 2 + 1] = f32ToBf16(vmin);
        for (0..32) |j| {
            const qf = @round((src_f32[d0 + j] - vmin) * inv);
            dst_q8[d0 + j] = @intFromFloat(std.math.clamp(qf, 0.0, 255.0));
        }
    }
}

test "PrefillAttn 2-segment Q8_GS32 (prefix_len > 0) matches CPU FP32 reference across hd=128/256/512" {
    const allocator = std.testing.allocator;
    var rt = try rt_mod.MetalRuntime.init(0.70);
    defer rt.deinit();
    var attn = try PrefillAttn.init(&rt);
    defer attn.deinit();

    const cases = [_]struct { hd: u32, nh: u32, nkv: u32, pfx: u32, old_kv: u32, s: u32, k_eq_v: bool }{
        // Contiguous single-segment Q8_GS32 (S >= 64 exercises Metal 4.0 MPP path; S < 64 exercises Metal 3.1).
        .{ .hd = 128, .nh = 16, .nkv = 1, .pfx = 0, .old_kv = 25, .s = 64, .k_eq_v = false },
        .{ .hd = 256, .nh = 8, .nkv = 2, .pfx = 0, .old_kv = 21, .s = 67, .k_eq_v = false },
        .{ .hd = 512, .nh = 8, .nkv = 1, .pfx = 0, .old_kv = 20, .s = 64, .k_eq_v = true },
        // Short single-segment Q8_GS32 (Metal 3.1 exact FP32 path).
        .{ .hd = 256, .nh = 8, .nkv = 2, .pfx = 0, .old_kv = 21, .s = 17, .k_eq_v = false },
        // 2-segment prefix-stitched Q8_GS32 (exercises Metal 3.1 2-segment fallback).
        .{ .hd = 128, .nh = 8, .nkv = 2, .pfx = 19, .old_kv = 25, .s = 13, .k_eq_v = false },
        .{ .hd = 256, .nh = 8, .nkv = 2, .pfx = 17, .old_kv = 21, .s = 11, .k_eq_v = false },
        .{ .hd = 512, .nh = 4, .nkv = 1, .pfx = 16, .old_kv = 20, .s = 9, .k_eq_v = false },
    };

    for (cases, 0..) |tc, ci| {
        var prng = std.Random.DefaultPrng.init(0x98_2026 + ci);
        const rand = prng.random();
        const total_kv = tc.old_kv + tc.s;
        const tail_cap = (total_kv - tc.pfx) + 8;
        const pfx_cap = tc.pfx + 4;
        const ng = tc.hd / 32;

        var bq = try rt.allocBuf(@as(usize, tc.s) * tc.nh * tc.hd * 2, false);
        defer rt.freeBuf(&bq);
        var bk = try rt.allocBuf(@as(usize, tc.nkv) * tail_cap * tc.hd, false);
        defer rt.freeBuf(&bk);
        var bv = try rt.allocBuf(@as(usize, tc.nkv) * tail_cap * tc.hd, false);
        defer rt.freeBuf(&bv);
        var bkm = try rt.allocBuf(@as(usize, tc.nkv) * tail_cap * ng * 4, false);
        defer rt.freeBuf(&bkm);
        var bvm = try rt.allocBuf(@as(usize, tc.nkv) * tail_cap * ng * 4, false);
        defer rt.freeBuf(&bvm);
        var bpk = try rt.allocBuf(@as(usize, tc.nkv) * pfx_cap * tc.hd, false);
        defer rt.freeBuf(&bpk);
        var bpv = try rt.allocBuf(@as(usize, tc.nkv) * pfx_cap * tc.hd, false);
        defer rt.freeBuf(&bpv);
        var bpkm = try rt.allocBuf(@as(usize, tc.nkv) * pfx_cap * ng * 4, false);
        defer rt.freeBuf(&bpkm);
        var bpvm = try rt.allocBuf(@as(usize, tc.nkv) * pfx_cap * ng * 4, false);
        defer rt.freeBuf(&bpvm);
        var bo = try rt.allocBuf(@as(usize, tc.s) * tc.nh * tc.hd * 2, false);
        defer rt.freeBuf(&bo);

        const q_s = bq.asSlice(u16);
        for (q_s) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 1.4);

        const ref_k = try allocator.alloc(f32, @as(usize, tc.nkv) * total_kv * tc.hd);
        defer allocator.free(ref_k);
        const ref_v = try allocator.alloc(f32, @as(usize, tc.nkv) * total_kv * tc.hd);
        defer allocator.free(ref_v);
        const tmp_row = try allocator.alloc(f32, tc.hd);
        defer allocator.free(tmp_row);

        const k_q8 = bk.asSlice(u8);
        const v_q8 = bv.asSlice(u8);
        const km_s = bkm.asSlice(u16);
        const vm_s = bvm.asSlice(u16);
        const pk_q8 = bpk.asSlice(u8);
        const pv_q8 = bpv.asSlice(u8);
        const pkm_s = bpkm.asSlice(u16);
        const pvm_s = bpvm.asSlice(u16);

        for (0..tc.nkv) |hk| {
            for (0..total_kv) |kp| {
                const in_pfx = kp < tc.pfx;
                const slot = if (in_pfx) kp else (kp - tc.pfx);
                const cap = if (in_pfx) pfx_cap else tail_cap;
                const q_dst_k = (if (in_pfx) pk_q8 else k_q8)[(hk * cap + slot) * tc.hd ..][0..tc.hd];
                const m_dst_k = (if (in_pfx) pkm_s else km_s)[(hk * cap + slot) * ng * 2 ..][0 .. ng * 2];
                for (tmp_row) |*x| x.* = (rand.float(f32) - 0.5) * 2.0;
                quantizeRowQ8Gs32(tmp_row, q_dst_k, m_dst_k, tc.hd);
                for (0..tc.hd) |d| {
                    const g = d / 32;
                    const sc = bf16ToF32(m_dst_k[g * 2 + 0]);
                    const bs = bf16ToF32(m_dst_k[g * 2 + 1]);
                    ref_k[(hk * total_kv + kp) * tc.hd + d] = @as(f32, @floatFromInt(q_dst_k[d])) * sc + bs;
                }

                const q_dst_v = (if (in_pfx) pv_q8 else v_q8)[(hk * cap + slot) * tc.hd ..][0..tc.hd];
                const m_dst_v = (if (in_pfx) pvm_s else vm_s)[(hk * cap + slot) * ng * 2 ..][0 .. ng * 2];
                if (tc.k_eq_v) {
                    @memcpy(q_dst_v, q_dst_k);
                    @memcpy(m_dst_v, m_dst_k);
                    for (0..tc.hd) |d| ref_v[(hk * total_kv + kp) * tc.hd + d] = ref_k[(hk * total_kv + kp) * tc.hd + d];
                } else {
                    for (tmp_row) |*x| x.* = (rand.float(f32) - 0.5) * 2.0;
                    quantizeRowQ8Gs32(tmp_row, q_dst_v, m_dst_v, tc.hd);
                    for (0..tc.hd) |d| {
                        const g = d / 32;
                        const sc = bf16ToF32(m_dst_v[g * 2 + 0]);
                        const bs = bf16ToF32(m_dst_v[g * 2 + 1]);
                        ref_v[(hk * total_kv + kp) * tc.hd + d] = @as(f32, @floatFromInt(q_dst_v[d])) * sc + bs;
                    }
                }
            }
        }

        var desc = std.mem.zeroes(c_api.DmlxPrefillAttnDesc);
        desc.q_buf = bq.raw.mtl_buf;
        desc.k_slab = bk.raw.mtl_buf;
        desc.v_slab = if (tc.k_eq_v) bk.raw.mtl_buf else bv.raw.mtl_buf;
        desc.prefix_k_slab = if (tc.pfx > 0) bpk.raw.mtl_buf else null;
        desc.prefix_v_slab = if (tc.pfx > 0) (if (tc.k_eq_v) bpk.raw.mtl_buf else bpv.raw.mtl_buf) else null;
        desc.prefix_len = tc.pfx;
        desc.prefix_cap = if (tc.pfx > 0) pfx_cap else 0;
        desc.k_meta = bkm.raw.mtl_buf;
        desc.v_meta = if (tc.k_eq_v) bkm.raw.mtl_buf else bvm.raw.mtl_buf;
        desc.prefix_k_meta = if (tc.pfx > 0) bpkm.raw.mtl_buf else null;
        desc.prefix_v_meta = if (tc.pfx > 0) (if (tc.k_eq_v) bpkm.raw.mtl_buf else bpvm.raw.mtl_buf) else null;
        desc.kv_is_q8 = 1;
        desc.out_buf = bo.raw.mtl_buf;
        desc.S = tc.s;
        desc.old_kv_len = tc.old_kv;
        desc.kv_cap = tail_cap;
        desc.n_heads = tc.nh;
        desc.n_kv_heads = tc.nkv;
        desc.head_dim = tc.hd;
        try attn.run(&desc);

        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(tc.hd)));
        const scores = try allocator.alloc(f32, total_kv);
        defer allocator.free(scores);
        const out_bf16 = bo.asConstSlice(u16);
        const gqa_ratio = tc.nh / tc.nkv;
        var max_diff: f32 = 0.0;
        for (0..tc.s) |r_us| {
            const qpos = tc.old_kv + @as(u32, @intCast(r_us));
            for (0..tc.nh) |h_us| {
                const hk = h_us / gqa_ratio;
                var smax: f32 = -std.math.inf(f32);
                for (0..total_kv) |kp| {
                    if (kp > qpos) {
                        scores[kp] = -std.math.inf(f32);
                        continue;
                    }
                    var dot: f32 = 0.0;
                    for (0..tc.hd) |d| {
                        dot += bf16ToF32(q_s[(r_us * tc.nh + h_us) * tc.hd + d]) * ref_k[(hk * total_kv + kp) * tc.hd + d];
                    }
                    const sc = dot * scale;
                    scores[kp] = sc;
                    if (sc > smax) smax = sc;
                }
                var lsum: f32 = 0.0;
                for (0..total_kv) |kp| {
                    if (std.math.isFinite(scores[kp])) {
                        scores[kp] = @exp(scores[kp] - smax);
                        lsum += scores[kp];
                    } else {
                        scores[kp] = 0.0;
                    }
                }
                for (0..tc.hd) |d| {
                    var acc: f32 = 0.0;
                    for (0..total_kv) |kp| {
                        if (scores[kp] == 0.0) continue;
                        acc += (scores[kp] / lsum) * ref_v[(hk * total_kv + kp) * tc.hd + d];
                    }
                    const gpu_val = bf16ToF32(out_bf16[(r_us * tc.nh + h_us) * tc.hd + d]);
                    max_diff = @max(max_diff, @abs(gpu_val - acc));
                }
            }
        }
        try std.testing.expect(max_diff < 1.5e-2);
    }
}

test "PrefillAttn low-GQA multi-q-block (Gemma4 HD=256 gqa=2) and HD=512 k_eq_v match CPU reference" {
    var rt = try rt_mod.MetalRuntime.init(0.5);
    defer rt.deinit();
    var attn = try PrefillAttn.init(&rt);
    defer attn.deinit();

    // Gemma 4 sliding: HD=256, GQA=2, non-multiple S=37 -> q_blocks_per_tg=4 (with tail rows masked)
    try runCaseAndCheck(std.testing.allocator, &rt, &attn, 37, 19, 0, 8, 4, 256, 32, false, false, 808);
    // MPP FlashAttention threshold coverage: S >= 64 non-multiple (73) across hd=128/256/512
    // and warm long-context tail (S=19, old_kv=256 -> total_kv=275 >= 256).
    try runCaseAndCheck(std.testing.allocator, &rt, &attn, 73, 0, 0, 8, 2, 128, 0, false, false, 901);
    try runCaseAndCheck(std.testing.allocator, &rt, &attn, 73, 0, 0, 8, 2, 256, 0, true, true, 902);
    try runCaseAndCheck(std.testing.allocator, &rt, &attn, 64, 16, 0, 8, 1, 512, 0, false, false, 903);
    try runCaseAndCheck(std.testing.allocator, &rt, &attn, 19, 256, 0, 8, 2, 256, 0, true, false, 904);
    // Gemma 4 global HD=512 with k_eq_v (k_slab == v_slab)
    const S: u32 = 21;
    const old_kv: u32 = 17;
    const total_kv = old_kv + S;
    const nh: u32 = 8;
    const nkv: u32 = 1;
    const hd: u32 = 512;
    var bq = try rt.allocBuf(@as(usize, S) * nh * hd * 2, false);
    defer rt.freeBuf(&bq);
    var bkv = try rt.allocBuf(@as(usize, nkv) * total_kv * hd * 2, false);
    defer rt.freeBuf(&bkv);
    var bo = try rt.allocBuf(@as(usize, S) * nh * hd * 2, false);
    defer rt.freeBuf(&bo);
    const q_s = bq.asSlice(u16);
    const kv_s = bkv.asSlice(u16);
    var prng = std.Random.DefaultPrng.init(0x5120_beef_1234);
    const rand = prng.random();
    for (0..q_s.len) |i| q_s[i] = f32ToBf16((rand.float(f32) * 2.0 - 1.0) * 0.35);
    for (0..kv_s.len) |i| kv_s[i] = f32ToBf16((rand.float(f32) * 2.0 - 1.0) * 0.35);

    var desc = std.mem.zeroes(c_api.DmlxPrefillAttnDesc);
    desc.q_buf = bq.raw.mtl_buf;
    desc.k_slab = bkv.raw.mtl_buf;
    desc.v_slab = bkv.raw.mtl_buf;
    desc.out_buf = bo.raw.mtl_buf;
    desc.S = S;
    desc.old_kv_len = old_kv;
    desc.kv_cap = total_kv;
    desc.n_heads = nh;
    desc.n_kv_heads = nkv;
    desc.head_dim = hd;
    try attn.run(&desc);

    const alloc = std.testing.allocator;
    const scores = try alloc.alloc(f32, total_kv);
    defer alloc.free(scores);
    const out_s = bo.asConstSlice(u16);
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    var max_diff: f32 = 0.0;
    for (0..S) |r| {
        const qpos = old_kv + @as(u32, @intCast(r));
        for (0..nh) |h| {
            var smax: f32 = -std.math.inf(f32);
            for (0..total_kv) |kp| {
                if (kp > qpos) {
                    scores[kp] = -std.math.inf(f32);
                    continue;
                }
                var dot: f32 = 0.0;
                for (0..hd) |d| dot += bf16ToF32(q_s[(r * nh + h) * hd + d]) * bf16ToF32(kv_s[kp * hd + d]);
                scores[kp] = dot * scale;
                if (scores[kp] > smax) smax = scores[kp];
            }
            var lsum: f32 = 0.0;
            for (0..total_kv) |kp| {
                if (std.math.isFinite(scores[kp])) {
                    scores[kp] = @exp(scores[kp] - smax);
                    lsum += scores[kp];
                } else scores[kp] = 0.0;
            }
            for (0..hd) |d| {
                var acc: f32 = 0.0;
                for (0..total_kv) |kp| acc += (scores[kp] / lsum) * bf16ToF32(kv_s[kp * hd + d]);
                max_diff = @max(max_diff, @abs(bf16ToF32(out_s[(r * nh + h) * hd + d]) - acc));
            }
        }
    }
    try std.testing.expect(max_diff < 1.5e-2);
}

test "AttnBench64K: PrefillAttn 8K/32K/64K GPU throughput (Gemma4 HD=512 + Muse HD=128)" {
    if (std.c.getenv("DMLX_ATTN_BENCH") == null) return error.SkipZigTest;
    const mc = @import("mach_compat.zig");
    var rt = try rt_mod.MetalRuntime.init(0.5);
    defer rt.deinit();
    var attn = try PrefillAttn.init(&rt);
    defer attn.deinit();

    const BenchSpec = struct {
        name: []const u8,
        nh: u32,
        nkv: u32,
        hd: u32,
        full_layers: u32,
        kv_q8: bool,
        k_eq_v: bool = false,
    };
    const specs = [_]BenchSpec{
        .{ .name = "Gemma4-31B-Q8", .nh = 32, .nkv = 4, .hd = 512, .full_layers = 10, .kv_q8 = true, .k_eq_v = true },
        .{ .name = "Gemma4-31B-BF16", .nh = 32, .nkv = 4, .hd = 512, .full_layers = 10, .kv_q8 = false, .k_eq_v = true },
        .{ .name = "Muse-30B-Q8", .nh = 32, .nkv = 2, .hd = 128, .full_layers = 13, .kv_q8 = true },
        .{ .name = "Muse-30B-BF16", .nh = 32, .nkv = 2, .hd = 128, .full_layers = 13, .kv_q8 = false },
    };
    const S: u32 = 512;
    const max_old_kv: u32 = 65536;
    const max_total_kv: u32 = max_old_kv + S;
    const ctx_lens = [_]u32{ 8192, 32768, 65536 };

    for (specs) |sp| {
        const q_bytes = @as(usize, S) * sp.nh * sp.hd * 2;
        var bq = try rt.allocBuf(q_bytes, false);
        defer rt.freeBuf(&bq);
        var bo = try rt.allocBuf(q_bytes, false);
        defer rt.freeBuf(&bo);
        @memset(bq.asSlice(u16), f32ToBf16(0.05));

        const elem_bytes: usize = if (sp.kv_q8) 1 else 2;
        const kv_bytes = @as(usize, sp.nkv) * max_total_kv * sp.hd * elem_bytes;
        var bk = try rt.allocBuf(kv_bytes, false);
        defer rt.freeBuf(&bk);
        var bv = try rt.allocBuf(kv_bytes, false);
        defer rt.freeBuf(&bv);
        if (sp.kv_q8) {
            @memset(bk.asSlice(u8), 0x88);
            @memset(bv.asSlice(u8), 0x84);
        } else {
            @memset(bk.asSlice(u16), f32ToBf16(0.05));
            @memset(bv.asSlice(u16), f32ToBf16(0.05));
        }

        const n_groups: usize = sp.hd / 32;
        const meta_bytes = if (sp.kv_q8) @as(usize, sp.nkv) * max_total_kv * n_groups * 4 else 64;
        var bkm = try rt.allocBuf(meta_bytes, false);
        defer rt.freeBuf(&bkm);
        var bvm = try rt.allocBuf(meta_bytes, false);
        defer rt.freeBuf(&bvm);
        if (sp.kv_q8) {
            const km_u32 = bkm.asSlice(u32);
            const vm_u32 = bvm.asSlice(u32);
            const sb_pack: u32 = @as(u32, f32ToBf16(0.01)) | (@as(u32, f32ToBf16(-1.28)) << 16);
            @memset(km_u32, sb_pack);
            @memset(vm_u32, sb_pack);
        }

        for (ctx_lens) |old_kv| {
            var desc = std.mem.zeroes(c_api.DmlxPrefillAttnDesc);
            desc.q_buf = bq.raw.mtl_buf;
            desc.k_slab = bk.raw.mtl_buf;
            desc.v_slab = if (sp.k_eq_v) bk.raw.mtl_buf else bv.raw.mtl_buf;
            desc.out_buf = bo.raw.mtl_buf;
            desc.S = S;
            desc.old_kv_len = old_kv;
            desc.kv_cap = max_total_kv;
            desc.n_heads = sp.nh;
            desc.n_kv_heads = sp.nkv;
            desc.head_dim = sp.hd;
            if (sp.kv_q8) {
                desc.kv_is_q8 = 1;
                desc.k_meta = bkm.raw.mtl_buf;
                desc.v_meta = if (sp.k_eq_v) bkm.raw.mtl_buf else bvm.raw.mtl_buf;
            }
            // Warmup + 3 timed iterations (take median).
            try attn.run(&desc);
            var times_ms: [3]f64 = undefined;
            for (&times_ms) |*tm| {
                const t0 = mc.dmlx_awake_now_ns();
                try attn.run(&desc);
                const t1 = mc.dmlx_awake_now_ns();
                tm.* = @as(f64, @floatFromInt(t1 - t0)) / 1e6;
            }
            std.mem.sort(f64, &times_ms, {}, std.sort.asc(f64));
            const med_ms = times_ms[1];
            const avg_kv = @as(f64, @floatFromInt(old_kv)) + @as(f64, @floatFromInt(S)) * 0.5;
            const flops = 4.0 * @as(f64, @floatFromInt(S)) * avg_kv * @as(f64, @floatFromInt(sp.nh)) * @as(f64, @floatFromInt(sp.hd));
            const tflops = flops / (med_ms * 1e9);
            const attn_ms_per_tok = med_ms * @as(f64, @floatFromInt(sp.full_layers)) / @as(f64, @floatFromInt(S));
            const out_sample = bf16ToF32(bo.asConstSlice(u16)[0]);
            try std.testing.expect(std.math.isFinite(out_sample));
            std.debug.print(
                "[AttnBench64K] {s: <16} T={d: >5} S={d}: {d: >6.2} ms/layer | {d: >5.2} TFLOPS | {d: >5.2} ms/tok ({d}L)\n",
                .{ sp.name, old_kv, S, med_ms, tflops, attn_ms_per_tok, sp.full_layers },
            );
        }
    }
}
