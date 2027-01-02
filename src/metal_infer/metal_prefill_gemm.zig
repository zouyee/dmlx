// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

//! Pure-Zig shared large-M Metal Prefill GEMM orchestrator over `metal_shim`
//! (BF16, affine Q4 g64, Metal 4 MPP / NAX, fused SwiGLU/GeGLU, grouped MoE Q4).
//! Exports the exact `dmlx_prefill_gemm_*` C ABI consumed by native model engines.

const std = @import("std");
const rt_mod = @import("metal_runtime.zig");
const shim = @import("metal_shim.zig");
const vc = @import("verify_common.zig");
const shaders = @import("shaders.zig");
const runtime_config = @import("../runtime_config.zig");

const self_mod = @This();

const DmlxQmmParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    out_is_f32: u32,
    y_stride: u32,
    w_row_off: u32,
    y_col_off: u32,
    w_k_stride: u32,
};

const DmlxSwiGluParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    out_is_f16: u32,
};

const DmlxGatedActParams = extern struct {
    total: u32,
    is_geglu: u32,
    out_is_f16: u32,
    _pad: u32 = 0,
};

const DmlxGatherIndParams = extern struct {
    N: u32,
    K: u32,
    act_kind: u32,
    out_is_f16: u32,
    is_stacked_gu: u32,
    src_shift: u32,
    pair_is_u16: u32,
    out_is_f32: u32,
};

const DmlxSplitKParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    split_k: u32,
    out_is_f32: u32,
    y_stride: u32,
    w_row_off: u32,
    y_col_off: u32,
    w_k_stride: u32,
    _pad: u32 = 0,
};

const DmlxPrefillGemmImpl = struct {
    dev: ?*anyopaque = null,

    pso_q4_g64: ?*anyopaque = null,
    pso_q4_g64_f16: ?*anyopaque = null,
    pso_q4_g64_ds_m8_f16: ?*anyopaque = null,
    pso_q4_g64_ds_m8_bf16: ?*anyopaque = null,
    pso_q4_g64_ds_m16_f16: ?*anyopaque = null,
    pso_q4_g64_ds_m16_bf16: ?*anyopaque = null,
    pso_q4_g64_u4_m8_f16: ?*anyopaque = null,
    pso_q4_g64_u4_m8_bf16: ?*anyopaque = null,
    pso_q4_g64_u4_m8_wk6_f16: ?*anyopaque = null,
    pso_q4_g64_u4_m8_wk6_bf16: ?*anyopaque = null,
    pso_q4_g64_u4_m16_f16: ?*anyopaque = null,
    pso_q4_g64_u4_m16_bf16: ?*anyopaque = null,
    pso_q4_g64_u4_m16_wk6_f16: ?*anyopaque = null,
    pso_q4_g64_u4_m16_wk6_bf16: ?*anyopaque = null,
    pso_swiglu_q4_g64_u4_m8_f16: ?*anyopaque = null,
    pso_swiglu_q4_g64_u4_m8_bf16: ?*anyopaque = null,
    pso_swiglu_q4_g64_u4_m8_wk6_f16: ?*anyopaque = null,
    pso_swiglu_q4_g64_u4_m8_wk6_bf16: ?*anyopaque = null,
    pso_swiglu_q4_g64_u4_m16_f16: ?*anyopaque = null,
    pso_swiglu_q4_g64_u4_m16_bf16: ?*anyopaque = null,
    pso_swiglu_q4_g64_u4_m16_wk6_f16: ?*anyopaque = null,
    pso_swiglu_q4_g64_u4_m16_wk6_bf16: ?*anyopaque = null,
    pso_geglu_q4_g64_u4_m8_f16: ?*anyopaque = null,
    pso_geglu_q4_g64_u4_m8_bf16: ?*anyopaque = null,
    pso_geglu_q4_g64_u4_m8_wk6_f16: ?*anyopaque = null,
    pso_geglu_q4_g64_u4_m8_wk6_bf16: ?*anyopaque = null,
    pso_geglu_q4_g64_u4_m16_f16: ?*anyopaque = null,
    pso_geglu_q4_g64_u4_m16_bf16: ?*anyopaque = null,
    pso_geglu_q4_g64_u4_m16_wk6_f16: ?*anyopaque = null,
    pso_geglu_q4_g64_u4_m16_wk6_bf16: ?*anyopaque = null,
    pso_bf16: ?*anyopaque = null,
    pso_gated_act_bf16: ?*anyopaque = null,
    pso_bf16_mpp_f32: ?*anyopaque = null,
    pso_bf16_mpp_bf16: ?*anyopaque = null,
    pso_q4_g64_f16_mpp_m16: ?*anyopaque = null,
    pso_q4_g64_f16_mpp_m32: ?*anyopaque = null,
    pso_q4_g64_f16_mpp_m48: ?*anyopaque = null,
    pso_q4_g64_bf16_mpp_m16: ?*anyopaque = null,
    pso_q4_g64_bf16_mpp_m32: ?*anyopaque = null,
    pso_q4_g64_bf16_mpp_m48: ?*anyopaque = null,
    pso_q4_g64_sg2_48x32_bf16: ?*anyopaque = null,
    pso_q4_g64_sg2_64x32_bf16: ?*anyopaque = null,
    pso_q4_g64_sg2_64x32_f16: ?*anyopaque = null,
    pso_q4_g64_sg4_32x64_f16: ?*anyopaque = null,
    pso_q4_g64_sg4_64x64_f16: ?*anyopaque = null,
    pso_q4_g64_sg4_64x64_bf16: ?*anyopaque = null,
    pso_hc_up_mix_q4_g64_mpp: ?*anyopaque = null,
    pso_q4_g64_mpp_splitk_f16: ?*anyopaque = null,
    pso_q4_g64_mpp_splitk_bf16: ?*anyopaque = null,
    pso_splitk_reduce: ?*anyopaque = null,
    pso_swiglu_q4_g64_sg4_mpp_f16: ?*anyopaque = null,
    pso_swiglu_q4_g64_sg4_mpp_bf16: ?*anyopaque = null,
    pso_geglu_q4_g64_sg4_mpp_f16: ?*anyopaque = null,
    pso_geglu_q4_g64_sg4_mpp_bf16: ?*anyopaque = null,
    pso_gather_ind_q4_g64_mpp: ?*anyopaque = null,
    pso_gather_gated_ind_q4_g64_mpp: ?*anyopaque = null,

    has_nax: bool = false,
    gpu_cores: u32 = 20,
    shared_rt: ?*rt_mod.c_api.DmlxMetalRuntime = null,
    refcount: std.atomic.Value(u32) = std.atomic.Value(u32).init(1),
    scratch_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,

    // Fixed-size 4-slot ring (8 MiB/slot covers Split-K M<=96 shapes up to N=8192/SK=2
    // and N=5376/SK=4). Buffers are allocated lazily at most once per slot and never
    // reallocated/freed mid-CB so commandBufferWithUnretainedReferences cannot UAF.
    splitk_bufs: [4]?*anyopaque = .{ null, null, null, null },
    splitk_ring_idx: usize = 0,

    // Grow-only private scratch for unfused gated-FFN fallback; superseded buffers stay
    // alive in `retired_bufs` until `deinit` so unretained command buffers remain valid.
    gated_scratch_g: ?*anyopaque = null,
    gated_scratch_u: ?*anyopaque = null,
    gated_scratch_bytes: usize = 0,
    retired_bufs: std.ArrayListUnmanaged(?*anyopaque) = .empty,

    const SPLITK_SLOT_BYTES: usize = 8 * 1024 * 1024;

    fn ensureSplitKBuf(self: *DmlxPrefillGemmImpl, need_bytes: usize) ?*anyopaque {
        if (need_bytes > SPLITK_SLOT_BYTES) return null;
        const dev = self.dev orelse return null;
        _ = std.c.pthread_mutex_lock(&self.scratch_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.scratch_mu);
        const slot = self.splitk_ring_idx;
        self.splitk_ring_idx = (slot + 1) & 3;
        if (self.splitk_bufs[slot]) |existing| return existing;
        const buf = shim.allocBuf(dev, SPLITK_SLOT_BYTES, true) orelse return null;
        self.splitk_bufs[slot] = buf;
        return buf;
    }

    fn ensureGatedScratch(self: *DmlxPrefillGemmImpl, need_bytes: usize) bool {
        if (need_bytes == 0) return false;
        _ = std.c.pthread_mutex_lock(&self.scratch_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.scratch_mu);
        if (self.gated_scratch_g != null and self.gated_scratch_u != null and self.gated_scratch_bytes >= need_bytes) return true;
        const dev = self.dev orelse return false;
        const retire_count: usize = @as(usize, @intFromBool(self.gated_scratch_g != null)) +
            @as(usize, @intFromBool(self.gated_scratch_u != null));
        if (retire_count > 0) {
            self.retired_bufs.ensureUnusedCapacity(std.heap.c_allocator, retire_count) catch return false;
        }
        const new_bytes = @max(need_bytes, self.gated_scratch_bytes * 2);
        const ng = shim.allocBuf(dev, new_bytes, true) orelse return false;
        const nu = shim.allocBuf(dev, new_bytes, true) orelse {
            shim.c_api.dmlx_mtl_release(ng);
            return false;
        };
        if (self.gated_scratch_g) |old_g| self.retired_bufs.appendAssumeCapacity(old_g);
        if (self.gated_scratch_u) |old_u| self.retired_bufs.appendAssumeCapacity(old_u);
        self.gated_scratch_g = ng;
        self.gated_scratch_u = nu;
        self.gated_scratch_bytes = new_bytes;
        return true;
    }

    pub fn deinit(self: *DmlxPrefillGemmImpl) void {
        _ = std.c.pthread_mutex_destroy(&self.scratch_mu);
        for (&self.splitk_bufs) |*b| shim.release(b);
        shim.release(&self.gated_scratch_g);
        shim.release(&self.gated_scratch_u);
        for (self.retired_bufs.items) |*b| shim.release(b);
        self.retired_bufs.deinit(std.heap.c_allocator);
        vc.releasePrefixedFields(self, "pso_");
        shim.release(&self.dev);
    }
};

fn sg1MppEnabled() bool {
    const State = struct {
        var cached: i8 = -1;
    };
    if (State.cached < 0) {
        if (std.c.getenv("DMLX_PREFILL_SG1_MPP")) |raw| {
            const c = raw[0];
            State.cached = if (c == '0' or c == 'f' or c == 'F') 0 else 1;
        } else {
            State.cached = 1;
        }
    }
    return State.cached != 0;
}

fn forcePrefillBm() i32 {
    const State = struct {
        var cached: i32 = -1;
    };
    if (State.cached < 0) {
        if (std.c.getenv("DMLX_QMM_MPP_PREFILL_BM")) |raw| {
            State.cached = std.fmt.parseInt(i32, std.mem.span(raw), 10) catch 0;
        } else {
            State.cached = 0;
        }
    }
    return State.cached;
}

fn createGemmImpl(
    _: ?*rt_mod.c_api.DmlxMetalRuntime,
    borrowed_dev: ?*anyopaque,
    _: ?*anyopaque,
) ?*DmlxPrefillGemmImpl {
    const raw_dev = borrowed_dev orelse return null;

    const lib = shim.compileLibraryHelpersOnly(raw_dev, shaders.metal_prefill_gemm.ptr, true, 3, 2, "metal_prefill_gemm") orelse return null;
    defer shim.c_api.dmlx_mtl_release(lib);

    const g = std.heap.c_allocator.create(DmlxPrefillGemmImpl) catch return null;
    g.* = .{
        .dev = shim.retain(raw_dev),
    };

    const base_psos = [_]vc.PsoSpec{
        .{ .field = "pso_q4_g64", .kernel = "dmlx_prefill_qmm_q4_g64" },
        .{ .field = "pso_q4_g64_f16", .kernel = "dmlx_prefill_qmm_q4_g64_f16" },
        .{ .field = "pso_q4_g64_ds_m8_f16", .kernel = "dmlx_qmm_q4_g64_ds_m8_f16" },
        .{ .field = "pso_q4_g64_ds_m8_bf16", .kernel = "dmlx_qmm_q4_g64_ds_m8_bf16" },
        .{ .field = "pso_q4_g64_ds_m16_f16", .kernel = "dmlx_qmm_q4_g64_ds_m16_f16" },
        .{ .field = "pso_q4_g64_ds_m16_bf16", .kernel = "dmlx_qmm_q4_g64_ds_m16_bf16" },
        .{ .field = "pso_q4_g64_u4_m8_f16", .kernel = "dmlx_qmm_q4_g64_u4_m8_f16" },
        .{ .field = "pso_q4_g64_u4_m8_bf16", .kernel = "dmlx_qmm_q4_g64_u4_m8_bf16" },
        .{ .field = "pso_q4_g64_u4_m8_wk6_f16", .kernel = "dmlx_qmm_q4_g64_u4_m8_wk6_f16" },
        .{ .field = "pso_q4_g64_u4_m8_wk6_bf16", .kernel = "dmlx_qmm_q4_g64_u4_m8_wk6_bf16" },
        .{ .field = "pso_q4_g64_u4_m16_f16", .kernel = "dmlx_qmm_q4_g64_u4_m16_f16" },
        .{ .field = "pso_q4_g64_u4_m16_bf16", .kernel = "dmlx_qmm_q4_g64_u4_m16_bf16" },
        .{ .field = "pso_q4_g64_u4_m16_wk6_f16", .kernel = "dmlx_qmm_q4_g64_u4_m16_wk6_f16" },
        .{ .field = "pso_q4_g64_u4_m16_wk6_bf16", .kernel = "dmlx_qmm_q4_g64_u4_m16_wk6_bf16" },
        .{ .field = "pso_swiglu_q4_g64_u4_m8_f16", .kernel = "dmlx_swiglu_q4_g64_u4_m8_f16" },
        .{ .field = "pso_swiglu_q4_g64_u4_m8_bf16", .kernel = "dmlx_swiglu_q4_g64_u4_m8_bf16" },
        .{ .field = "pso_swiglu_q4_g64_u4_m8_wk6_f16", .kernel = "dmlx_swiglu_q4_g64_u4_m8_wk6_f16" },
        .{ .field = "pso_swiglu_q4_g64_u4_m8_wk6_bf16", .kernel = "dmlx_swiglu_q4_g64_u4_m8_wk6_bf16" },
        .{ .field = "pso_swiglu_q4_g64_u4_m16_f16", .kernel = "dmlx_swiglu_q4_g64_u4_m16_f16" },
        .{ .field = "pso_swiglu_q4_g64_u4_m16_bf16", .kernel = "dmlx_swiglu_q4_g64_u4_m16_bf16" },
        .{ .field = "pso_swiglu_q4_g64_u4_m16_wk6_f16", .kernel = "dmlx_swiglu_q4_g64_u4_m16_wk6_f16" },
        .{ .field = "pso_swiglu_q4_g64_u4_m16_wk6_bf16", .kernel = "dmlx_swiglu_q4_g64_u4_m16_wk6_bf16" },
        .{ .field = "pso_geglu_q4_g64_u4_m8_f16", .kernel = "dmlx_geglu_q4_g64_u4_m8_f16" },
        .{ .field = "pso_geglu_q4_g64_u4_m8_bf16", .kernel = "dmlx_geglu_q4_g64_u4_m8_bf16" },
        .{ .field = "pso_geglu_q4_g64_u4_m8_wk6_f16", .kernel = "dmlx_geglu_q4_g64_u4_m8_wk6_f16" },
        .{ .field = "pso_geglu_q4_g64_u4_m8_wk6_bf16", .kernel = "dmlx_geglu_q4_g64_u4_m8_wk6_bf16" },
        .{ .field = "pso_geglu_q4_g64_u4_m16_f16", .kernel = "dmlx_geglu_q4_g64_u4_m16_f16" },
        .{ .field = "pso_geglu_q4_g64_u4_m16_bf16", .kernel = "dmlx_geglu_q4_g64_u4_m16_bf16" },
        .{ .field = "pso_geglu_q4_g64_u4_m16_wk6_f16", .kernel = "dmlx_geglu_q4_g64_u4_m16_wk6_f16" },
        .{ .field = "pso_geglu_q4_g64_u4_m16_wk6_bf16", .kernel = "dmlx_geglu_q4_g64_u4_m16_wk6_bf16" },
        .{ .field = "pso_bf16", .kernel = "dmlx_prefill_gemm_bf16" },
        .{ .field = "pso_gated_act_bf16", .kernel = "dmlx_gated_act_bf16" },
    };
    if (!vc.loadPsoTable(raw_dev, lib, g, &base_psos, "metal_prefill_gemm")) {
        g.deinit();
        std.heap.c_allocator.destroy(g);
        return null;
    }

    g.has_nax = shim.supportsNax(raw_dev);
    const detected_cores = shim.gpuCoreCount(raw_dev);
    g.gpu_cores = if (detected_cores > 0) detected_cores else 20;
    if (runtime_config.metalMppEnabled() and shim.supportsMetal4Dev(raw_dev)) {
        if (shim.compileLibrary(raw_dev, shaders.metal_prefill_gemm_mpp.ptr, false, true, 4, 0, "metal_prefill_gemm_mpp")) |mpp_lib| {
            defer shim.c_api.dmlx_mtl_release(mpp_lib);
            const mtag = "metal_prefill_gemm_mpp";
            const p_f32 = shim.makePso(raw_dev, mpp_lib, "dmlx_prefill_gemm_bf16_mpp_f32", mtag);
            const p_bf16 = shim.makePso(raw_dev, mpp_lib, "dmlx_prefill_gemm_bf16_mpp_bf16", mtag);
            if (p_f32 != null and p_bf16 != null) {
                g.pso_bf16_mpp_f32 = p_f32;
                g.pso_bf16_mpp_bf16 = p_bf16;
            } else {
                if (p_f32) |p| shim.c_api.dmlx_mtl_release(p);
                if (p_bf16) |p| shim.c_api.dmlx_mtl_release(p);
            }
            const mpp_psos = [_]vc.PsoSpec{
                .{ .field = "pso_q4_g64_f16_mpp_m16", .kernel = "dmlx_prefill_gemm_q4_g64_f16_mpp_m16", .required = false },
                .{ .field = "pso_q4_g64_f16_mpp_m32", .kernel = "dmlx_prefill_gemm_q4_g64_f16_mpp_m32", .required = false },
                .{ .field = "pso_q4_g64_f16_mpp_m48", .kernel = "dmlx_prefill_gemm_q4_g64_f16_mpp_m48", .required = false },
                .{ .field = "pso_q4_g64_bf16_mpp_m16", .kernel = "dmlx_prefill_gemm_q4_g64_bf16_mpp_m16", .required = false },
                .{ .field = "pso_q4_g64_bf16_mpp_m32", .kernel = "dmlx_prefill_gemm_q4_g64_bf16_mpp_m32", .required = false },
                .{ .field = "pso_q4_g64_bf16_mpp_m48", .kernel = "dmlx_prefill_gemm_q4_g64_bf16_mpp_m48", .required = false },
                .{ .field = "pso_q4_g64_sg2_48x32_bf16", .kernel = "dmlx_prefill_gemm_q4_g64_sg2_48x32_bf16", .required = false },
                .{ .field = "pso_q4_g64_sg2_64x32_bf16", .kernel = "dmlx_prefill_gemm_q4_g64_sg2_64x32_bf16", .required = false },
                .{ .field = "pso_q4_g64_sg2_64x32_f16", .kernel = "dmlx_prefill_gemm_q4_g64_sg2_64x32_f16", .required = false },
                .{ .field = "pso_q4_g64_sg4_64x64_f16", .kernel = "dmlx_prefill_gemm_q4_g64_sg4_64x64_f16", .required = false },
                .{ .field = "pso_q4_g64_sg4_32x64_f16", .kernel = "dmlx_prefill_gemm_q4_g64_sg4_32x64_f16", .required = false },
                .{ .field = "pso_q4_g64_sg4_64x64_bf16", .kernel = "dmlx_prefill_gemm_q4_g64_sg4_64x64_bf16", .required = false },
                .{ .field = "pso_hc_up_mix_q4_g64_mpp", .kernel = "dmlx_prefill_hc_up_mix_q4_g64_mpp", .required = false },
                .{ .field = "pso_q4_g64_mpp_splitk_f16", .kernel = "dmlx_prefill_gemm_q4_g64_mpp_splitk_f16", .required = false },
                .{ .field = "pso_q4_g64_mpp_splitk_bf16", .kernel = "dmlx_prefill_gemm_q4_g64_mpp_splitk_bf16", .required = false },
                .{ .field = "pso_splitk_reduce", .kernel = "dmlx_prefill_gemm_splitk_reduce", .required = false },
                .{ .field = "pso_swiglu_q4_g64_sg4_mpp_f16", .kernel = "dmlx_prefill_swiglu_q4_g64_sg4_mpp_f16", .required = false },
                .{ .field = "pso_swiglu_q4_g64_sg4_mpp_bf16", .kernel = "dmlx_prefill_swiglu_q4_g64_sg4_mpp_bf16", .required = false },
                .{ .field = "pso_geglu_q4_g64_sg4_mpp_f16", .kernel = "dmlx_prefill_geglu_q4_g64_sg4_mpp_f16", .required = false },
                .{ .field = "pso_geglu_q4_g64_sg4_mpp_bf16", .kernel = "dmlx_prefill_geglu_q4_g64_sg4_mpp_bf16", .required = false },
                .{ .field = "pso_gather_ind_q4_g64_mpp", .kernel = "dmlx_prefill_gather_ind_q4_g64_mpp", .required = false },
                .{ .field = "pso_gather_gated_ind_q4_g64_mpp", .kernel = "dmlx_prefill_gather_gated_ind_q4_g64_mpp", .required = false },
            };
            _ = vc.loadPsoTable(raw_dev, mpp_lib, g, &mpp_psos, mtag);
        }
    }

    const LogOnce = struct {
        var logged = std.atomic.Value(bool).init(false);
    };
    if (!@import("builtin").is_test and !LogOnce.logged.swap(true, .acq_rel)) {
        const core_mpp = g.pso_q4_g64_bf16_mpp_m48 != null and g.pso_q4_g64_f16_mpp_m48 != null;
        const gated_mpp = g.pso_swiglu_q4_g64_sg4_mpp_f16 != null and g.pso_geglu_q4_g64_sg4_mpp_f16 != null;
        const gather_mpp = g.pso_gather_ind_q4_g64_mpp != null and g.pso_gather_gated_ind_q4_g64_mpp != null;
        std.log.info("[prefill_gemm] metal4_mpp={} nax={} gpu_cores={d} gated_mpp={} gather_mpp={} policy={s}", .{
            core_mpp,
            g.has_nax,
            g.gpu_cores,
            gated_mpp,
            gather_mpp,
            runtime_config.metalMppPolicy().source,
        });
    }
    return g;
}

const PrefillGemmSingleton = rt_mod.SharedSingleton(
    DmlxPrefillGemmImpl,
    c_api.DmlxPrefillGemm,
    rt_mod.sharedPrefillGemmSlot,
    createGemmImpl,
);

pub export fn dmlx_prefill_gemm_create(rt: ?*rt_mod.c_api.DmlxMetalRuntime) callconv(.c) ?*c_api.DmlxPrefillGemm {
    return PrefillGemmSingleton.create(rt);
}

pub export fn dmlx_prefill_gemm_create_with_device(mtl_dev: ?*anyopaque, mtl_queue: ?*anyopaque) callconv(.c) ?*c_api.DmlxPrefillGemm {
    const g = createGemmImpl(null, mtl_dev, mtl_queue) orelse return null;
    return @ptrCast(g);
}

pub export fn dmlx_prefill_gemm_destroy(g_opt: ?*c_api.DmlxPrefillGemm) callconv(.c) void {
    PrefillGemmSingleton.destroy(g_opt);
}

fn encodeQ4G64PsoStrided(
    pso: ?*anyopaque,
    tg_threads: u32,
    tile_bm: u32,
    tile_bn: u32,
    allow_x_pad: bool,
    mtl_compute_enc: ?*anyopaque,
    x_buf: ?*anyopaque,
    x_off: usize,
    w_buf: ?*anyopaque,
    w_off: usize,
    s_buf: ?*anyopaque,
    s_off: usize,
    b_buf: ?*anyopaque,
    b_off: usize,
    y_buf: ?*anyopaque,
    y_off: usize,
    M: u32,
    N: u32,
    K: u32,
    w_k_stride: u32,
    y_stride: u32,
    w_row_off: u32,
    y_col_off: u32,
    out_is_f32: i32,
) c_int {
    const enc = mtl_compute_enc orelse return -1;
    if (pso == null or x_buf == null or w_buf == null or s_buf == null or b_buf == null or y_buf == null) return -1;
    if (M == 0 or N == 0 or K == 0 or (K & 63) != 0) return -2;
    if (w_k_stride != 0 and (w_k_stride < K or (w_k_stride & 63) != 0)) return -2;

    const pad_m: usize = ((@as(usize, M) + tile_bm - 1) / tile_bm) * tile_bm;
    const x_pad_flag: u32 = if (allow_x_pad and shim.c_api.dmlx_mtl_buf_length(x_buf) >= x_off + pad_m * @as(usize, K) * 2) 2 else 0;
    const prm = DmlxQmmParams{
        .M = M,
        .N = N,
        .K = K,
        .out_is_f32 = (if (out_is_f32 != 0) @as(u32, 1) else 0) | x_pad_flag,
        .y_stride = if (y_stride != 0) y_stride else N,
        .w_row_off = w_row_off,
        .y_col_off = y_col_off,
        .w_k_stride = w_k_stride,
    };
    var d = shim.Dispatch{
        .pso = pso,
        .grid = .{ (N + tile_bn - 1) / tile_bn, (M + tile_bm - 1) / tile_bm, 1 },
        .tg = .{ tg_threads, 1, 1 },
    };
    d.setBuf(0, x_buf, x_off);
    d.setBuf(1, w_buf, w_off);
    d.setBuf(2, s_buf, s_off);
    d.setBuf(3, b_buf, b_off);
    d.setBuf(4, y_buf, y_off);
    d.setBytes(5, &prm);
    shim.dispatch(enc, &d);
    return 0;
}

fn encodeGatedMlpQ4G64(
    g_opt: ?*c_api.DmlxPrefillGemm,
    mtl_compute_enc: ?*anyopaque,
    x_buf: ?*anyopaque,
    x_off: usize,
    gw_buf: ?*anyopaque,
    gw_off: usize,
    gs_buf: ?*anyopaque,
    gs_off: usize,
    gb_buf: ?*anyopaque,
    gb_off: usize,
    uw_buf: ?*anyopaque,
    uw_off: usize,
    us_buf: ?*anyopaque,
    us_off: usize,
    ub_buf: ?*anyopaque,
    ub_off: usize,
    y_buf: ?*anyopaque,
    y_off: usize,
    M: u32,
    N: u32,
    K: u32,
    w_row_off: u32,
    input_is_f16: i32,
    out_is_f16: i32,
    is_geglu: bool,
) c_int {
    const raw = g_opt orelse return -1;
    const enc = mtl_compute_enc orelse return -1;
    if (x_buf == null or gw_buf == null or gs_buf == null or gb_buf == null or
        uw_buf == null or us_buf == null or ub_buf == null or y_buf == null) return -1;
    if (M == 0 or N == 0 or K == 0 or (K & 63) != 0) return -2;

    const g: *DmlxPrefillGemmImpl = @ptrCast(@alignCast(raw));
    const f16_in = input_is_f16 != 0;
    const w_row_off_bytes: usize = @as(usize, w_row_off) * @as(usize, K >> 3) * @sizeOf(u32);
    const sb_row_off_bytes: usize = @as(usize, w_row_off) * @as(usize, K >> 6) * @sizeOf(u16);
    const eff_gw_off = gw_off + w_row_off_bytes;
    const eff_gs_off = gs_off + sb_row_off_bytes;
    const eff_gb_off = gb_off + sb_row_off_bytes;
    const eff_uw_off = uw_off + w_row_off_bytes;
    const eff_us_off = us_off + sb_row_off_bytes;
    const eff_ub_off = ub_off + sb_row_off_bytes;

    // 1. Metal 4 MPP fused SwiGLU / GeGLU (BN=32, 2 accumulators).
    // Measured on Apple M6 (12-core NAX): fused BN=32 wins on small/medium M or
    // narrower N (M <= 192 or N <= 8192, e.g. +4.8% on 287t Qwen3.8 and ANE GPU
    // tails), while large M + wide N (M > 192, N > 8192, e.g. 512x17408) runs
    // ~6.8% faster via path #3 (dual BN=64 sg4_64x64 + dmlx_gated_act_bf16) due
    // to halved register pressure and 2x SIMD occupancy.
    const max_i32: u64 = @intCast(std.math.maxInt(i32));
    const mpp_idx_ok = (@as(u64, M) * @as(u64, K) <= max_i32);
    const prefer_fused_mpp = (M <= 192 or N <= 8192);
    if (prefer_fused_mpp and (M > 96 or (M >= 33 and (K <= 4096 or g.has_nax))) and sg1MppEnabled() and mpp_idx_ok) {
        const mpp_pso = if (is_geglu)
            (if (f16_in) g.pso_geglu_q4_g64_sg4_mpp_f16 else g.pso_geglu_q4_g64_sg4_mpp_bf16)
        else
            (if (f16_in) g.pso_swiglu_q4_g64_sg4_mpp_f16 else g.pso_swiglu_q4_g64_sg4_mpp_bf16);
        if (mpp_pso != null) {
            const prm = DmlxSwiGluParams{ .M = M, .N = N, .K = K, .out_is_f16 = if (out_is_f16 != 0) 1 else 0 };
            var d = shim.Dispatch{
                .pso = mpp_pso,
                .grid = .{ (N + 31) / 32, (M + 63) / 64, 1 },
                .tg = .{ 128, 1, 1 },
            };
            d.setBuf(0, x_buf, x_off);
            d.setBuf(1, gw_buf, eff_gw_off);
            d.setBuf(2, gs_buf, eff_gs_off);
            d.setBuf(3, gb_buf, eff_gb_off);
            d.setBuf(4, uw_buf, eff_uw_off);
            d.setBuf(5, us_buf, eff_us_off);
            d.setBuf(6, ub_buf, eff_ub_off);
            d.setBuf(7, y_buf, y_off);
            d.setBytes(8, &prm);
            shim.dispatch(enc, &d);
            return 0;
        }
    }

    // 2. Metal 3.2 fused u4 SwiGLU / GeGLU (M <= 96, K % 128 == 0).
    if (M <= 96 and (K & 127) == 0) {
        const is_m8 = M <= 8;
        const use_wk6 = (K % 768 == 0) and (K % 1024 != 0);
        const pso = if (is_geglu)
            (if (use_wk6)
                (if (is_m8) (if (f16_in) g.pso_geglu_q4_g64_u4_m8_wk6_f16 else g.pso_geglu_q4_g64_u4_m8_wk6_bf16) else (if (f16_in) g.pso_geglu_q4_g64_u4_m16_wk6_f16 else g.pso_geglu_q4_g64_u4_m16_wk6_bf16))
            else
                (if (is_m8) (if (f16_in) g.pso_geglu_q4_g64_u4_m8_f16 else g.pso_geglu_q4_g64_u4_m8_bf16) else (if (f16_in) g.pso_geglu_q4_g64_u4_m16_f16 else g.pso_geglu_q4_g64_u4_m16_bf16)))
        else
            (if (use_wk6)
                (if (is_m8) (if (f16_in) g.pso_swiglu_q4_g64_u4_m8_wk6_f16 else g.pso_swiglu_q4_g64_u4_m8_wk6_bf16) else (if (f16_in) g.pso_swiglu_q4_g64_u4_m16_wk6_f16 else g.pso_swiglu_q4_g64_u4_m16_wk6_bf16))
            else
                (if (is_m8) (if (f16_in) g.pso_swiglu_q4_g64_u4_m8_f16 else g.pso_swiglu_q4_g64_u4_m8_bf16) else (if (f16_in) g.pso_swiglu_q4_g64_u4_m16_f16 else g.pso_swiglu_q4_g64_u4_m16_bf16)));
        if (pso != null) {
            const tile_bn: u32 = 8;
            const tile_bm: u32 = if (is_m8) 8 else 16;
            const tg_threads: u32 = if (use_wk6) 192 else 256;
            const prm = DmlxSwiGluParams{ .M = M, .N = N, .K = K, .out_is_f16 = if (out_is_f16 != 0) 1 else 0 };
            var d = shim.Dispatch{
                .pso = pso,
                .grid = .{ (N + tile_bn - 1) / tile_bn, (M + tile_bm - 1) / tile_bm, 1 },
                .tg = .{ tg_threads, 1, 1 },
            };
            d.setBuf(0, x_buf, x_off);
            d.setBuf(1, gw_buf, eff_gw_off);
            d.setBuf(2, gs_buf, eff_gs_off);
            d.setBuf(3, gb_buf, eff_gb_off);
            d.setBuf(4, uw_buf, eff_uw_off);
            d.setBuf(5, us_buf, eff_us_off);
            d.setBuf(6, ub_buf, eff_ub_off);
            d.setBuf(7, y_buf, y_off);
            d.setBytes(8, &prm);
            shim.dispatch(enc, &d);
            return 0;
        }
    }

    // 3. Universal fallback: two Q4_G64 GEMMs into internal private scratch + elementwise activation.
    const act_pso = g.pso_gated_act_bf16 orelse return -3;
    const total_u64 = @as(u64, M) * @as(u64, N);
    const total = std.math.cast(u32, total_u64) orelse return -2;
    const need_bytes = std.math.mul(usize, @intCast(total_u64), @sizeOf(u16)) catch return -2;
    if (!g.ensureGatedScratch(need_bytes)) return -3;
    if (dmlx_prefill_gemm_encode_q4_g64_ex(g_opt, enc, x_buf, x_off, gw_buf, gw_off, gs_buf, gs_off, gb_buf, gb_off, g.gated_scratch_g, 0, M, N, K, N, w_row_off, 0, input_is_f16, 0) != 0) return -3;
    if (dmlx_prefill_gemm_encode_q4_g64_ex(g_opt, enc, x_buf, x_off, uw_buf, uw_off, us_buf, us_off, ub_buf, ub_off, g.gated_scratch_u, 0, M, N, K, N, w_row_off, 0, input_is_f16, 0) != 0) return -3;
    shim.c_api.dmlx_mtl_enc_barrier(enc);
    const aprm = DmlxGatedActParams{
        .total = total,
        .is_geglu = if (is_geglu) 1 else 0,
        .out_is_f16 = if (out_is_f16 != 0) 1 else 0,
    };
    var ad = shim.Dispatch{
        .pso = act_pso,
        .grid = .{ (total + 255) / 256, 1, 1 },
        .tg = .{ 256, 1, 1 },
    };
    ad.setBuf(0, g.gated_scratch_g, 0);
    ad.setBuf(1, g.gated_scratch_u, 0);
    ad.setBuf(2, y_buf, y_off);
    ad.setBytes(3, &aprm);
    shim.dispatch(enc, &ad);
    return 0;
}

/// Unified deep Q4_G64 gated-FFN operator (SwiGLU / GeGLU) with optional row slice
/// `w_row_off`. Automatically selects Metal 4 MPP, Metal 3.2 u4, or internal
/// dual-GEMM + elementwise fallback so callers never duplicate dispatch ladders.
pub export fn dmlx_prefill_gemm_encode_gated_ffn_q4_g64(
    g: ?*c_api.DmlxPrefillGemm,
    mtl_compute_enc: ?*anyopaque,
    x_buf: ?*anyopaque,
    x_off: usize,
    gw_buf: ?*anyopaque,
    gw_off: usize,
    gs_buf: ?*anyopaque,
    gs_off: usize,
    gb_buf: ?*anyopaque,
    gb_off: usize,
    uw_buf: ?*anyopaque,
    uw_off: usize,
    us_buf: ?*anyopaque,
    us_off: usize,
    ub_buf: ?*anyopaque,
    ub_off: usize,
    y_buf: ?*anyopaque,
    y_off: usize,
    M: u32,
    N: u32,
    K: u32,
    w_row_off: u32,
    is_geglu: i32,
    input_is_f16: i32,
    out_is_f16: i32,
) callconv(.c) c_int {
    return encodeGatedMlpQ4G64(g, mtl_compute_enc, x_buf, x_off, gw_buf, gw_off, gs_buf, gs_off, gb_buf, gb_off, uw_buf, uw_off, us_buf, us_off, ub_buf, ub_off, y_buf, y_off, M, N, K, w_row_off, input_is_f16, out_is_f16, is_geglu != 0);
}

pub export fn dmlx_prefill_gemm_has_nax(g_opt: ?*const c_api.DmlxPrefillGemm) callconv(.c) c_int {
    const raw = g_opt orelse return 0;
    const g: *const DmlxPrefillGemmImpl = @ptrCast(@alignCast(raw));
    return if (g.has_nax) 1 else 0;
}

/// Returns 1 when Apple NAX hardware and Metal 4 indirect MoE gather MPP
/// kernels (`BM=64`, zero-CPU-sync GPU work queue) are available and enabled.
/// On non-NAX Apple9 GPUs, Metal 3.2 `BM=16` register-MMA MoE kernels beat `BM=64`
/// indirect gather MPP by ~17% (measured on M4 Pro Qwen4 S=2304: 900 ms vs 1054 ms).
pub export fn dmlx_prefill_gemm_has_indirect_gather_mpp(g_opt: ?*const c_api.DmlxPrefillGemm) callconv(.c) c_int {
    const raw = g_opt orelse return 0;
    if (!sg1MppEnabled()) return 0;
    const g: *const DmlxPrefillGemmImpl = @ptrCast(@alignCast(raw));
    return if (g.has_nax and g.pso_gather_ind_q4_g64_mpp != null and g.pso_gather_gated_ind_q4_g64_mpp != null) 1 else 0;
}

pub export fn dmlx_prefill_gemm_has_mpp_q4(g_opt: ?*const c_api.DmlxPrefillGemm) callconv(.c) c_int {
    const raw = g_opt orelse return 0;
    if (!sg1MppEnabled()) return 0;
    const g: *const DmlxPrefillGemmImpl = @ptrCast(@alignCast(raw));
    const core_ok = g.pso_q4_g64_bf16_mpp_m48 != null and g.pso_q4_g64_f16_mpp_m48 != null;
    const gated_ok = g.pso_swiglu_q4_g64_sg4_mpp_f16 != null and g.pso_swiglu_q4_g64_sg4_mpp_bf16 != null and
        g.pso_geglu_q4_g64_sg4_mpp_f16 != null and g.pso_geglu_q4_g64_sg4_mpp_bf16 != null;
    return if (core_ok and gated_ok) 1 else 0;
}

fn splitKFactor(base_tgs: u64, gpu_cores: u32) u32 {
    const cores: u64 = @max(gpu_cores, 8);
    if (base_tgs <= cores * 2) return 4;
    if (base_tgs <= cores * 5) return 2;
    return 0;
}

// On non-NAX Apple9 GPUs (FP16 input, K > 4096), BM=32 MPP Split-K beats u4_m16 by
// 1.18-1.55x across M=17..96 up to ~13 TGs/core, while wider grids (e.g. N=16384)
// run fastest on non-split sg4_32x64_f16 with zero partial-buffer overhead.
fn splitKFactorNonNaxF16(base_tgs: u64, gpu_cores: u32) u32 {
    const cores: u64 = @max(gpu_cores, 8);
    if (base_tgs <= cores * 5) return 4;
    if (base_tgs <= cores * 13) return 2;
    return 0;
}

// For K > 12288 (e.g. mlp_down K=17408..21504), keep M in {33..48, 65..80} on u4_m16
// (3 or 5 BM=16 tiles) rather than padding to 2 or 3 BM=32 tiles (+20-33% wasted FLOPs).
fn bm32FillOk(M: u32, K: u32) bool {
    return (K <= 12288) or (((M - 1) & 31) >= 16);
}

pub export fn dmlx_prefill_gemm_encode_q4_g64_kstrided(
    g_opt: ?*c_api.DmlxPrefillGemm,
    mtl_compute_enc: ?*anyopaque,
    x_buf: ?*anyopaque,
    x_off: usize,
    w_buf: ?*anyopaque,
    w_off: usize,
    s_buf: ?*anyopaque,
    s_off: usize,
    b_buf: ?*anyopaque,
    b_off: usize,
    y_buf: ?*anyopaque,
    y_off: usize,
    M: u32,
    N: u32,
    K: u32,
    w_k_stride: u32,
    y_stride: u32,
    w_row_off: u32,
    y_col_off: u32,
    input_is_f16: i32,
    out_is_f32: i32,
) callconv(.c) c_int {
    const raw = g_opt orelse return -1;
    const enc = mtl_compute_enc orelse return -1;
    if (x_buf == null or w_buf == null or s_buf == null or b_buf == null or y_buf == null) return -1;
    if (M == 0 or N == 0 or K == 0 or (K & 63) != 0) return -2;
    if (w_k_stride != 0 and (w_k_stride < K or (w_k_stride & 63) != 0)) return -2;
    const g: *DmlxPrefillGemmImpl = @ptrCast(@alignCast(raw));
    const eff_stride: u32 = if (y_stride != 0) y_stride else N;
    const eff_wk: u32 = if (w_k_stride != 0) w_k_stride else K;
    const f16_in = input_is_f16 != 0;
    const use_wk6 = (K % 768 == 0) and (K % 1024 != 0);

    const non_nax_f16_wide_k = (!g.has_nax and f16_in and M >= 17 and M <= 96 and K > 4096 and (K & 127) == 0);
    const bm32_ok = !non_nax_f16_wide_k or bm32FillOk(M, K);

    // Metal 4 MPP Split-K (SK in {2, 4}) for K > 4096 when base TG grid under-utilizes GPU cores.
    if (M >= 17 and M <= 96 and K > 4096 and (K & 127) == 0 and bm32_ok and sg1MppEnabled() and g.pso_splitk_reduce != null) {
        const splitk_pso = if (f16_in) g.pso_q4_g64_mpp_splitk_f16 else g.pso_q4_g64_mpp_splitk_bf16;
        const max_i32_sk: u64 = @intCast(std.math.maxInt(i32));
        const base_tgs: u64 = ((@as(u64, N) + 63) / 64) * ((@as(u64, M) + 31) / 32);
        var sk: u32 = if (non_nax_f16_wide_k)
            splitKFactorNonNaxF16(base_tgs, g.gpu_cores)
        else
            splitKFactor(base_tgs, g.gpu_cores);
        const max_slot_bytes: u64 = if (non_nax_f16_wide_k)
            DmlxPrefillGemmImpl.SPLITK_SLOT_BYTES
        else
            2 * 1024 * 1024;
        const plane_bytes: u64 = @as(u64, M) * @as(u64, N) * @sizeOf(f32);
        if (sk == 4 and plane_bytes * 4 > max_slot_bytes and plane_bytes * 2 <= max_slot_bytes) {
            sk = 2;
        }
        const need_bytes: u64 = @as(u64, sk) * plane_bytes;
        if (splitk_pso != null and sk >= 2 and need_bytes <= max_slot_bytes and
            (@as(u64, M) * @as(u64, K) <= max_i32_sk) and (@as(u64, M) * @as(u64, eff_stride) <= max_i32_sk))
        {
            if (g.ensureSplitKBuf(@intCast(need_bytes))) |part_buf| {
                const pad_m: usize = ((@as(usize, M) + 31) / 32) * 32;
                const x_pad_flag: u32 = if (shim.c_api.dmlx_mtl_buf_length(x_buf) >= x_off + pad_m * @as(usize, K) * 2) 2 else 0;
                const sk_prm = DmlxSplitKParams{
                    .M = M,
                    .N = N,
                    .K = K,
                    .split_k = sk,
                    .out_is_f32 = (if (out_is_f32 != 0) @as(u32, 1) else 0) | x_pad_flag,
                    .y_stride = eff_stride,
                    .w_row_off = w_row_off,
                    .y_col_off = y_col_off,
                    .w_k_stride = w_k_stride,
                };
                var dispatches: [2]shim.Dispatch = undefined;
                dispatches[0] = .{
                    .pso = splitk_pso,
                    .grid = .{ (N + 63) / 64, (M + 31) / 32, sk },
                    .tg = .{ 128, 1, 1 },
                    .barrier_after = 1,
                };
                dispatches[0].setBuf(0, x_buf, x_off);
                dispatches[0].setBuf(1, w_buf, w_off);
                dispatches[0].setBuf(2, s_buf, s_off);
                dispatches[0].setBuf(3, b_buf, b_off);
                dispatches[0].setBuf(4, part_buf, 0);
                dispatches[0].setBytes(5, &sk_prm);

                const n_vec4: u32 = (N + 3) / 4;
                const red_tg_x: u32 = @min(@as(u32, 32), @max(n_vec4, 1));
                const red_tg_y: u32 = @min(@as(u32, 8), @max(M, 1));
                dispatches[1] = .{
                    .pso = g.pso_splitk_reduce,
                    .grid = .{ (n_vec4 + red_tg_x - 1) / red_tg_x, (M + red_tg_y - 1) / red_tg_y, 1 },
                    .tg = .{ red_tg_x, red_tg_y, 1 },
                };
                dispatches[1].setBuf(0, part_buf, 0);
                dispatches[1].setBuf(1, y_buf, y_off);
                dispatches[1].setBytes(2, &sk_prm);
                shim.dispatchBatch(enc, &dispatches);
                return 0;
            }
        }
    }

    const TilePlan = struct {
        pso: ?*anyopaque = null,
        tg: u32 = 128,
        bm: u32 = 64,
        bn: u32 = 64,
        allow_x_pad: bool = false,
        w_byte_off: usize,
        s_byte_off: usize,
        b_byte_off: usize,
        y_byte_off: usize,
        row_off: u32,
        col_off: u32,
        out_f32: i32,
    };
    var plan = TilePlan{
        .w_byte_off = w_off,
        .s_byte_off = s_off,
        .b_byte_off = b_off,
        .y_byte_off = y_off,
        .row_off = w_row_off,
        .col_off = y_col_off,
        .out_f32 = out_is_f32,
    };

    if (M <= 8) {
        const use_u4 = (K & 127) == 0;
        const pso = if (use_u4)
            (if (use_wk6) (if (f16_in) g.pso_q4_g64_u4_m8_wk6_f16 else g.pso_q4_g64_u4_m8_wk6_bf16) else (if (f16_in) g.pso_q4_g64_u4_m8_f16 else g.pso_q4_g64_u4_m8_bf16))
        else
            (if (f16_in) g.pso_q4_g64_ds_m8_f16 else g.pso_q4_g64_ds_m8_bf16);
        if (pso != null) {
            plan.pso = pso;
            plan.tg = if (use_u4 and use_wk6) 192 else 256;
            plan.bm = 8;
            plan.bn = if (use_u4) 16 else 32;
        }
    } else if (M <= 16 or non_nax_f16_wide_k) {
        const max_i32_sg: u64 = @intCast(std.math.maxInt(i32));
        if (non_nax_f16_wide_k and bm32_ok and sg1MppEnabled() and
            (@as(u64, M) * @as(u64, K) <= max_i32_sg) and (@as(u64, M) * @as(u64, eff_stride) <= max_i32_sg))
        {
            if (g.pso_q4_g64_sg4_32x64_f16) |sg4_32_pso| {
                plan.pso = sg4_32_pso;
                plan.tg = 128;
                plan.bm = 32;
                plan.bn = 64;
                plan.allow_x_pad = true;
            }
        }
        if (plan.pso == null and M <= 16 and N >= 2048 and (K <= 4096 or g.has_nax) and sg1MppEnabled()) {
            if (if (f16_in) g.pso_q4_g64_f16_mpp_m16 else g.pso_q4_g64_bf16_mpp_m16) |mpp_pso| {
                plan.pso = mpp_pso;
                plan.tg = 64;
                plan.bm = 16;
                plan.bn = 64;
                plan.allow_x_pad = true;
            }
        }
        if (plan.pso == null) {
            const use_u4 = (K & 127) == 0;
            const pso = if (use_u4)
                (if (use_wk6) (if (f16_in) g.pso_q4_g64_u4_m16_wk6_f16 else g.pso_q4_g64_u4_m16_wk6_bf16) else (if (f16_in) g.pso_q4_g64_u4_m16_f16 else g.pso_q4_g64_u4_m16_bf16))
            else
                (if (f16_in) g.pso_q4_g64_ds_m16_f16 else g.pso_q4_g64_ds_m16_bf16);
            if (pso != null) {
                plan.pso = pso;
                plan.tg = if (use_u4 and use_wk6) 192 else 256;
                plan.bm = 16;
                plan.bn = if (use_u4) 8 else 32;
            }
        }
    }

    const max_i32: u64 = @intCast(std.math.maxInt(i32));
    const idx_ok = (@as(u64, M) * @as(u64, K) <= max_i32) and (@as(u64, M) * @as(u64, eff_stride) <= max_i32);
    if (plan.pso == null and sg1MppEnabled() and idx_ok) {
        const force_bm = forcePrefillBm();
        if (f16_in and M >= 49 and M <= 64 and K <= 4096 and x_buf != null and force_bm == 0) {
            const pad_m: usize = ((@as(usize, M) + 63) / 64) * 64;
            if (g.pso_q4_g64_sg2_64x32_f16 != null and shim.c_api.dmlx_mtl_buf_length(x_buf) >= x_off + pad_m * @as(usize, K) * 2) {
                plan.pso = g.pso_q4_g64_sg2_64x32_f16;
                plan.tg = 64;
                plan.bm = 64;
                plan.bn = 32;
                plan.allow_x_pad = true;
            }
        }
        if (plan.pso == null and !f16_in and out_is_f32 == 0 and M >= 33 and M <= 127 and x_buf != null and force_bm == 0) {
            const sg2_bm: u32 = if (M <= 48) 48 else 64;
            const sg2_pso = if (M <= 48) g.pso_q4_g64_sg2_48x32_bf16 else g.pso_q4_g64_sg2_64x32_bf16;
            const pad_m: usize = ((@as(usize, M) + sg2_bm - 1) / sg2_bm) * sg2_bm;
            if (sg2_pso != null and shim.c_api.dmlx_mtl_buf_length(x_buf) >= x_off + pad_m * @as(usize, K) * 2) {
                plan.pso = sg2_pso;
                plan.tg = 64;
                plan.bm = sg2_bm;
                plan.bn = 32;
                plan.allow_x_pad = true;
                plan.out_f32 = 0;
            }
        }
        const sg4_min_m: u32 = if (f16_in) 65 else 128;
        if (plan.pso == null and M >= sg4_min_m and force_bm != 32 and force_bm != 48) {
            if (if (f16_in) g.pso_q4_g64_sg4_64x64_f16 else g.pso_q4_g64_sg4_64x64_bf16) |sg4_pso| {
                plan.pso = sg4_pso;
                plan.tg = 128;
                plan.bm = 64;
                plan.bn = 64;
                plan.allow_x_pad = true;
            }
        }
        if (plan.pso == null) {
            const bm: u32 = if (M <= 32 or force_bm == 32) 32 else 48;
            const pso = if (bm == 32)
                (if (f16_in) g.pso_q4_g64_f16_mpp_m32 else g.pso_q4_g64_bf16_mpp_m32)
            else
                (if (f16_in) g.pso_q4_g64_f16_mpp_m48 else g.pso_q4_g64_bf16_mpp_m48);
            if (pso != null) {
                plan.pso = pso;
                plan.tg = 64;
                plan.bm = bm;
                plan.bn = 64;
                plan.allow_x_pad = true;
            }
        }
    }

    if (plan.pso == null and M <= 32) {
        if (if (f16_in) g.pso_q4_g64_ds_m16_f16 else g.pso_q4_g64_ds_m16_bf16) |ds_pso| {
            plan.pso = ds_pso;
            plan.tg = 256;
            plan.bm = 16;
            plan.bn = 32;
        }
    }

    if (plan.pso == null) {
        const sb_byte_off = @as(usize, w_row_off) * @as(usize, eff_wk >> 6) * @sizeOf(u16);
        const y_elem_bytes: usize = if (out_is_f32 != 0) @sizeOf(f32) else @sizeOf(u16);
        plan = .{
            .pso = if (f16_in) g.pso_q4_g64_f16 else g.pso_q4_g64,
            .tg = 128,
            .bm = 64,
            .bn = 64,
            .allow_x_pad = false,
            .w_byte_off = w_off + @as(usize, w_row_off) * @as(usize, eff_wk >> 3) * @sizeOf(u32),
            .s_byte_off = s_off + sb_byte_off,
            .b_byte_off = b_off + sb_byte_off,
            .y_byte_off = y_off + @as(usize, y_col_off) * y_elem_bytes,
            .row_off = 0,
            .col_off = 0,
            .out_f32 = out_is_f32,
        };
    }

    return encodeQ4G64PsoStrided(
        plan.pso,
        plan.tg,
        plan.bm,
        plan.bn,
        plan.allow_x_pad,
        mtl_compute_enc,
        x_buf,
        x_off,
        w_buf,
        plan.w_byte_off,
        s_buf,
        plan.s_byte_off,
        b_buf,
        plan.b_byte_off,
        y_buf,
        plan.y_byte_off,
        M,
        N,
        K,
        w_k_stride,
        eff_stride,
        plan.row_off,
        plan.col_off,
        plan.out_f32,
    );
}

pub export fn dmlx_prefill_gemm_encode_q4_g64_ex(
    g: ?*c_api.DmlxPrefillGemm,
    mtl_compute_enc: ?*anyopaque,
    x_buf: ?*anyopaque,
    x_off: usize,
    w_buf: ?*anyopaque,
    w_off: usize,
    s_buf: ?*anyopaque,
    s_off: usize,
    b_buf: ?*anyopaque,
    b_off: usize,
    y_buf: ?*anyopaque,
    y_off: usize,
    M: u32,
    N: u32,
    K: u32,
    y_stride: u32,
    w_row_off: u32,
    y_col_off: u32,
    input_is_f16: i32,
    out_is_f32: i32,
) callconv(.c) c_int {
    return dmlx_prefill_gemm_encode_q4_g64_kstrided(
        g,
        mtl_compute_enc,
        x_buf,
        x_off,
        w_buf,
        w_off,
        s_buf,
        s_off,
        b_buf,
        b_off,
        y_buf,
        y_off,
        M,
        N,
        K,
        0,
        y_stride,
        w_row_off,
        y_col_off,
        input_is_f16,
        out_is_f32,
    );
}

pub export fn dmlx_prefill_gemm_encode_q4_g64(
    g: ?*c_api.DmlxPrefillGemm,
    mtl_compute_enc: ?*anyopaque,
    x_buf: ?*anyopaque,
    x_off: usize,
    w_buf: ?*anyopaque,
    w_off: usize,
    s_buf: ?*anyopaque,
    s_off: usize,
    b_buf: ?*anyopaque,
    b_off: usize,
    y_buf: ?*anyopaque,
    y_off: usize,
    M: u32,
    N: u32,
    K: u32,
    out_is_f32: i32,
) callconv(.c) c_int {
    return dmlx_prefill_gemm_encode_q4_g64_ex(g, mtl_compute_enc, x_buf, x_off, w_buf, w_off, s_buf, s_off, b_buf, b_off, y_buf, y_off, M, N, K, N, 0, 0, 0, out_is_f32);
}

pub export fn dmlx_prefill_gemm_encode_hc_up_mix_q4_g64(
    g_opt: ?*c_api.DmlxPrefillGemm,
    mtl_compute_enc: ?*anyopaque,
    x_buf: ?*anyopaque,
    x_off: usize,
    w_buf: ?*anyopaque,
    w_off: usize,
    s_buf: ?*anyopaque,
    s_off: usize,
    b_buf: ?*anyopaque,
    b_off: usize,
    normed_buf: ?*anyopaque,
    normed_off: usize,
    y_buf: ?*anyopaque,
    y_off: usize,
    M: u32,
    N: u32,
    K: u32,
) callconv(.c) c_int {
    const raw = g_opt orelse return -1;
    const enc = mtl_compute_enc orelse return -1;
    if (x_buf == null or w_buf == null or s_buf == null or b_buf == null or normed_buf == null or y_buf == null) return -1;
    const g: *DmlxPrefillGemmImpl = @ptrCast(@alignCast(raw));
    if (!sg1MppEnabled() or g.pso_hc_up_mix_q4_g64_mpp == null) return -3;
    if (M == 0 or N == 0 or (N & 3) != 0 or K == 0 or (K & 63) != 0) return -2;
    if (@as(u64, M) * @as(u64, K) > @as(u64, std.math.maxInt(i32))) return -3;

    const pad_m: usize = ((@as(usize, M) + 31) / 32) * 32;
    const x_pad_flag: u32 = if (shim.c_api.dmlx_mtl_buf_length(x_buf) >= x_off + pad_m * @as(usize, K) * 2) 2 else 0;
    const prm = DmlxQmmParams{ .M = M, .N = N, .K = K, .out_is_f32 = x_pad_flag, .y_stride = N >> 2, .w_row_off = 0, .y_col_off = 0, .w_k_stride = 0 };
    const hidden = N >> 2;
    var d = shim.Dispatch{
        .pso = g.pso_hc_up_mix_q4_g64_mpp,
        .grid = .{ (hidden + 15) / 16, (M + 31) / 32, 1 },
        .tg = .{ 64, 1, 1 },
    };
    d.setBuf(0, x_buf, x_off);
    d.setBuf(1, w_buf, w_off);
    d.setBuf(2, s_buf, s_off);
    d.setBuf(3, b_buf, b_off);
    d.setBuf(4, normed_buf, normed_off);
    d.setBuf(5, y_buf, y_off);
    d.setBytes(6, &prm);
    shim.dispatch(enc, &d);
    return 0;
}

pub export fn dmlx_prefill_gemm_encode_bf16(
    g_opt: ?*c_api.DmlxPrefillGemm,
    mtl_compute_enc: ?*anyopaque,
    x_buf: ?*anyopaque,
    x_off: usize,
    w_buf: ?*anyopaque,
    w_off: usize,
    y_buf: ?*anyopaque,
    y_off: usize,
    M: u32,
    N: u32,
    K: u32,
    out_is_f32: i32,
) callconv(.c) c_int {
    const raw = g_opt orelse return -1;
    const enc = mtl_compute_enc orelse return -1;
    if (x_buf == null or w_buf == null or y_buf == null) return -1;
    if (M == 0 or N == 0 or K == 0) return -2;

    const g: *DmlxPrefillGemmImpl = @ptrCast(@alignCast(raw));
    const prm = DmlxQmmParams{ .M = M, .N = N, .K = K, .out_is_f32 = if (out_is_f32 != 0) 1 else 0, .y_stride = N, .w_row_off = 0, .y_col_off = 0, .w_k_stride = 0 };
    const mpp_pso = if (out_is_f32 != 0) g.pso_bf16_mpp_f32 else g.pso_bf16_mpp_bf16;
    const max_i32: u64 = @intCast(std.math.maxInt(i32));
    const mpp_idx_ok = (@as(u64, M) * @as(u64, K) <= max_i32) and (@as(u64, N) * @as(u64, K) <= max_i32) and (@as(u64, M) * @as(u64, N) <= max_i32);

    var d = shim.Dispatch{
        .pso = if (mpp_pso != null and mpp_idx_ok) mpp_pso else g.pso_bf16,
        .grid = if (mpp_pso != null and mpp_idx_ok) .{ (N + 31) / 32, (M + 31) / 32, 1 } else .{ (N + 63) / 64, (M + 63) / 64, 1 },
        .tg = if (mpp_pso != null and mpp_idx_ok) .{ 32, 1, 1 } else .{ 128, 1, 1 },
    };
    d.setBuf(0, x_buf, x_off);
    d.setBuf(1, w_buf, w_off);
    d.setBuf(2, y_buf, y_off);
    d.setBytes(3, &prm);
    shim.dispatch(enc, &d);
    return 0;
}

/// GPU-indirect Metal 4 MPP MoE Down projection (`BM=64, BN=64, BK=64`).
/// Consumes GPU-packed `(work_exp, work_off, work_cnt, pairs)` and dispatches
/// indirectly via `indirect_buf + indirect_off` with zero CPU synchronization.
pub export fn dmlx_prefill_gemm_encode_gather_indirect_q4_g64(
    g_opt: ?*c_api.DmlxPrefillGemm,
    mtl_compute_enc: ?*anyopaque,
    x_buf: ?*anyopaque,
    x_off: usize,
    w_buf: ?*anyopaque,
    w_off: usize,
    s_buf: ?*anyopaque,
    s_off: usize,
    b_buf: ?*anyopaque,
    b_off: usize,
    work_exp_buf: ?*anyopaque,
    work_exp_off: usize,
    work_off_buf: ?*anyopaque,
    work_off_off: usize,
    work_cnt_buf: ?*anyopaque,
    work_cnt_off: usize,
    pairs_buf: ?*anyopaque,
    pairs_off: usize,
    y_buf: ?*anyopaque,
    y_off: usize,
    indirect_buf: ?*anyopaque,
    indirect_off: usize,
    N: u32,
    K: u32,
    src_shift: u32,
    pair_is_u16: i32,
    out_is_f32: i32,
) callconv(.c) c_int {
    const raw = g_opt orelse return -1;
    const enc = mtl_compute_enc orelse return -1;
    if (x_buf == null or w_buf == null or s_buf == null or b_buf == null or
        work_exp_buf == null or work_off_buf == null or work_cnt_buf == null or
        pairs_buf == null or y_buf == null or indirect_buf == null) return -1;
    if (N == 0 or K == 0 or (K & 63) != 0) return -2;

    const g: *DmlxPrefillGemmImpl = @ptrCast(@alignCast(raw));
    const pso = g.pso_gather_ind_q4_g64_mpp orelse return -3;
    const prm = DmlxGatherIndParams{
        .N = N,
        .K = K,
        .act_kind = 0,
        .out_is_f16 = 0,
        .is_stacked_gu = 0,
        .src_shift = src_shift,
        .pair_is_u16 = if (pair_is_u16 != 0) 1 else 0,
        .out_is_f32 = if (out_is_f32 != 0) 1 else 0,
    };
    const mtl = shim.c_api;
    mtl.dmlx_mtl_enc_set_pso(enc, pso);
    mtl.dmlx_mtl_enc_set_buf(enc, x_buf, x_off, 0);
    mtl.dmlx_mtl_enc_set_buf(enc, w_buf, w_off, 1);
    mtl.dmlx_mtl_enc_set_buf(enc, s_buf, s_off, 2);
    mtl.dmlx_mtl_enc_set_buf(enc, b_buf, b_off, 3);
    mtl.dmlx_mtl_enc_set_buf(enc, work_exp_buf, work_exp_off, 4);
    mtl.dmlx_mtl_enc_set_buf(enc, work_off_buf, work_off_off, 5);
    mtl.dmlx_mtl_enc_set_buf(enc, work_cnt_buf, work_cnt_off, 6);
    mtl.dmlx_mtl_enc_set_buf(enc, pairs_buf, pairs_off, 7);
    mtl.dmlx_mtl_enc_set_buf(enc, y_buf, y_off, 8);
    mtl.dmlx_mtl_enc_set_bytes(enc, &prm, @sizeOf(DmlxGatherIndParams), 9);
    mtl.dmlx_mtl_enc_dispatch_indirect(enc, indirect_buf, indirect_off, 128, 1, 1);
    return 0;
}

/// GPU-indirect Metal 4 MPP fused MoE Gate+Up+Activation (`BM=64, BN=32, BK=64`).
/// Supports both stacked `[E, 2*N, K/8]` (`is_stacked_gu=1`) and separate gate/up
/// weights, plus SwiGLU (`act_kind=0`) and GeGLU (`act_kind=1`).
pub export fn dmlx_prefill_gemm_encode_gather_gated_indirect_q4_g64(
    g_opt: ?*c_api.DmlxPrefillGemm,
    mtl_compute_enc: ?*anyopaque,
    x_buf: ?*anyopaque,
    x_off: usize,
    gw_buf: ?*anyopaque,
    gw_off: usize,
    gs_buf: ?*anyopaque,
    gs_off: usize,
    gb_buf: ?*anyopaque,
    gb_off: usize,
    uw_buf: ?*anyopaque,
    uw_off: usize,
    us_buf: ?*anyopaque,
    us_off: usize,
    ub_buf: ?*anyopaque,
    ub_off: usize,
    work_exp_buf: ?*anyopaque,
    work_exp_off: usize,
    work_off_buf: ?*anyopaque,
    work_off_off: usize,
    work_cnt_buf: ?*anyopaque,
    work_cnt_off: usize,
    pairs_buf: ?*anyopaque,
    pairs_off: usize,
    y_buf: ?*anyopaque,
    y_off: usize,
    indirect_buf: ?*anyopaque,
    indirect_off: usize,
    N: u32,
    K: u32,
    act_kind: u32,
    out_is_f16: i32,
    is_stacked_gu: i32,
    src_shift: u32,
    pair_is_u16: i32,
) callconv(.c) c_int {
    const raw = g_opt orelse return -1;
    const enc = mtl_compute_enc orelse return -1;
    if (x_buf == null or gw_buf == null or gs_buf == null or gb_buf == null or
        work_exp_buf == null or work_off_buf == null or work_cnt_buf == null or
        pairs_buf == null or y_buf == null or indirect_buf == null) return -1;
    if (is_stacked_gu == 0 and (uw_buf == null or us_buf == null or ub_buf == null)) return -1;
    if (N == 0 or K == 0 or (K & 63) != 0) return -2;

    const g: *DmlxPrefillGemmImpl = @ptrCast(@alignCast(raw));
    const pso = g.pso_gather_gated_ind_q4_g64_mpp orelse return -3;
    const prm = DmlxGatherIndParams{
        .N = N,
        .K = K,
        .act_kind = act_kind,
        .out_is_f16 = if (out_is_f16 != 0) 1 else 0,
        .is_stacked_gu = if (is_stacked_gu != 0) 1 else 0,
        .src_shift = src_shift,
        .pair_is_u16 = if (pair_is_u16 != 0) 1 else 0,
        .out_is_f32 = 0,
    };
    const mtl = shim.c_api;
    mtl.dmlx_mtl_enc_set_pso(enc, pso);
    mtl.dmlx_mtl_enc_set_buf(enc, x_buf, x_off, 0);
    mtl.dmlx_mtl_enc_set_buf(enc, gw_buf, gw_off, 1);
    mtl.dmlx_mtl_enc_set_buf(enc, gs_buf, gs_off, 2);
    mtl.dmlx_mtl_enc_set_buf(enc, gb_buf, gb_off, 3);
    mtl.dmlx_mtl_enc_set_buf(enc, if (uw_buf != null) uw_buf else gw_buf, if (uw_buf != null) uw_off else gw_off, 4);
    mtl.dmlx_mtl_enc_set_buf(enc, if (us_buf != null) us_buf else gs_buf, if (us_buf != null) us_off else gs_off, 5);
    mtl.dmlx_mtl_enc_set_buf(enc, if (ub_buf != null) ub_buf else gb_buf, if (ub_buf != null) ub_off else gb_off, 6);
    mtl.dmlx_mtl_enc_set_buf(enc, work_exp_buf, work_exp_off, 7);
    mtl.dmlx_mtl_enc_set_buf(enc, work_off_buf, work_off_off, 8);
    mtl.dmlx_mtl_enc_set_buf(enc, work_cnt_buf, work_cnt_off, 9);
    mtl.dmlx_mtl_enc_set_buf(enc, pairs_buf, pairs_off, 10);
    mtl.dmlx_mtl_enc_set_buf(enc, y_buf, y_off, 11);
    mtl.dmlx_mtl_enc_set_bytes(enc, &prm, @sizeOf(DmlxGatherIndParams), 12);
    mtl.dmlx_mtl_enc_dispatch_indirect(enc, indirect_buf, indirect_off, 128, 1, 1);
    return 0;
}

pub const Q4Opts = struct {
    w_k_stride: u32 = 0,
    y_stride: u32 = 0,
    w_row_off: u32 = 0,
    y_col_off: u32 = 0,
    in_f16: i32 = 0,
    out_f32: i32 = 0,
};

pub inline fn encodeQ4(g: ?*c_api.DmlxPrefillGemm, enc: ?*anyopaque, x: vc.BufOff, q4: anytype, y: vc.BufOff, m: u32, n: u32, k: u32, o: Q4Opts) c_int {
    return dmlx_prefill_gemm_encode_q4_g64_kstrided(g, enc, x.buf, x.off, q4.w.buf, q4.w.offset, q4.scales.buf, q4.scales.offset, q4.biases.buf, q4.biases.offset, y.buf, y.off, m, n, k, o.w_k_stride, if (o.y_stride != 0) o.y_stride else n, o.w_row_off, o.y_col_off, o.in_f16, o.out_f32);
}

pub const GatedFfnOpts = struct {
    w_row_off: u32 = 0,
    act_kind: i32 = 0,
    in_f16: i32 = 0,
    out_f16: i32 = 0,
};

pub inline fn encodeGatedFfnQ4(g: ?*c_api.DmlxPrefillGemm, enc: ?*anyopaque, x: vc.BufOff, gate: anytype, up: anytype, y: vc.BufOff, m: u32, n: u32, k: u32, o: GatedFfnOpts) c_int {
    return dmlx_prefill_gemm_encode_gated_ffn_q4_g64(g, enc, x.buf, x.off, gate.w.buf, gate.w.offset, gate.scales.buf, gate.scales.offset, gate.biases.buf, gate.biases.offset, up.w.buf, up.w.offset, up.scales.buf, up.scales.offset, up.biases.buf, up.biases.offset, y.buf, y.off, m, n, k, o.w_row_off, o.act_kind, o.in_f16, o.out_f16);
}

pub inline fn encodeBf16(g: ?*c_api.DmlxPrefillGemm, enc: ?*anyopaque, x: vc.BufOff, w: vc.BufSlice, y: vc.BufOff, m: u32, n: u32, k: u32, out_f32: i32) c_int {
    return dmlx_prefill_gemm_encode_bf16(g, enc, x.buf, x.off, w.buf, w.offset, y.buf, y.off, m, n, k, out_f32);
}

pub const GatherWork = struct {
    exp: vc.BufOff,
    off: vc.BufOff,
    cnt: vc.BufOff,
    pairs: vc.BufOff,
    ind: vc.BufOff,
};

pub inline fn encodeGatherQ4(g: ?*c_api.DmlxPrefillGemm, enc: ?*anyopaque, x: vc.BufOff, q4: anytype, w: GatherWork, y: vc.BufOff, n: u32, k: u32, src_shift: u32, pair_u16: i32, out_f32: i32) c_int {
    return dmlx_prefill_gemm_encode_gather_indirect_q4_g64(g, enc, x.buf, x.off, q4.w.buf, q4.w.offset, q4.scales.buf, q4.scales.offset, q4.biases.buf, q4.biases.offset, w.exp.buf, w.exp.off, w.off.buf, w.off.off, w.cnt.buf, w.cnt.off, w.pairs.buf, w.pairs.off, y.buf, y.off, w.ind.buf, w.ind.off, n, k, src_shift, pair_u16, out_f32);
}

pub inline fn encodeGatherGatedQ4(g: ?*c_api.DmlxPrefillGemm, enc: ?*anyopaque, x: vc.BufOff, gate: anytype, w: GatherWork, y: vc.BufOff, n: u32, k: u32, act_kind: u32, out_f16: i32, stacked_gu: i32, src_shift: u32, pair_u16: i32) c_int {
    return dmlx_prefill_gemm_encode_gather_gated_indirect_q4_g64(g, enc, x.buf, x.off, gate.w.buf, gate.w.offset, gate.scales.buf, gate.scales.offset, gate.biases.buf, gate.biases.offset, null, 0, null, 0, null, 0, w.exp.buf, w.exp.off, w.off.buf, w.off.off, w.cnt.buf, w.cnt.off, w.pairs.buf, w.pairs.off, y.buf, y.off, w.ind.buf, w.ind.off, n, k, act_kind, out_f16, stacked_gu, src_shift, pair_u16);
}

pub const c_api = struct {
    pub const DmlxPrefillGemm = opaque {};
    pub const dmlx_prefill_gemm_create = self_mod.dmlx_prefill_gemm_create;
    pub const dmlx_prefill_gemm_destroy = self_mod.dmlx_prefill_gemm_destroy;
};

pub const PrefillGemm = struct {
    handle: *c_api.DmlxPrefillGemm,

    pub fn init(rt: *rt_mod.MetalRuntime) !PrefillGemm {
        const h = c_api.dmlx_prefill_gemm_create(rt.handle) orelse return error.PrefillGemmInitFailed;
        return .{ .handle = h };
    }

    pub fn deinit(self: *PrefillGemm) void {
        c_api.dmlx_prefill_gemm_destroy(self.handle);
    }
};

const f32ToBf16 = vc.f32ToBf16;
const bf16ToF32 = vc.bf16ToF32;

const TestQ4Mat = struct {
    w: rt_mod.Buf,
    s: rt_mod.Buf,
    b: rt_mod.Buf,
    rows: u32,
    k: u32,

    fn initRandom(rt: *rt_mod.MetalRuntime, rand: std.Random, rows: u32, k: u32, scale_base: f32, scale_span: f32, bias_span: f32) !TestQ4Mat {
        var w = try rt.allocBuf(rows * (k / 8) * 4, false);
        errdefer rt.freeBuf(&w);
        var s = try rt.allocBuf(rows * (k / 64) * 2, false);
        errdefer rt.freeBuf(&s);
        var b = try rt.allocBuf(rows * (k / 64) * 2, false);
        errdefer rt.freeBuf(&b);
        for (w.asSlice(u32)) |*v| v.* = rand.int(u32);
        for (s.asSlice(u16)) |*v| v.* = f32ToBf16(scale_base + rand.float(f32) * scale_span);
        for (b.asSlice(u16)) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * bias_span);
        return .{ .w = w, .s = s, .b = b, .rows = rows, .k = k };
    }

    fn deinit(self: *TestQ4Mat, rt: *rt_mod.MetalRuntime) void {
        rt.freeBuf(&self.b);
        rt.freeBuf(&self.s);
        rt.freeBuf(&self.w);
    }

    fn dotRow(self: *const TestQ4Mat, row_idx: usize, x_f32_fn: anytype) f32 {
        const k_words = self.k / 8;
        const k_groups = self.k / 64;
        const w_u32 = self.w.asConstSlice(u32);
        const s_bf = self.s.asConstSlice(u16);
        const b_bf = self.b.asConstSlice(u16);
        var acc: f32 = 0.0;
        for (0..k_groups) |g| {
            const sc = bf16ToF32(s_bf[row_idx * k_groups + g]);
            const bi = bf16ToF32(b_bf[row_idx * k_groups + g]);
            for (0..8) |wi| {
                const word = w_u32[row_idx * k_words + g * 8 + wi];
                for (0..8) |nib| {
                    const kk = g * 64 + wi * 8 + nib;
                    const q: f32 = @floatFromInt((word >> @intCast(nib * 4)) & 0xF);
                    acc += x_f32_fn.at(kk) * (q * sc + bi);
                }
            }
        }
        return acc;
    }
};

const Bf16RowReader = struct {
    slice: []const u16,
    base: usize,
    fn at(self: @This(), kk: usize) f32 {
        return bf16ToF32(self.slice[self.base + kk]);
    }
};

const F16RowReader = struct {
    slice: []const f16,
    base: usize,
    fn at(self: @This(), kk: usize) f32 {
        return @floatCast(self.slice[self.base + kk]);
    }
};

const F32RowReader = struct {
    slice: []const f32,
    fn at(self: @This(), kk: usize) f32 {
        return self.slice[kk];
    }
};

fn testRunSync(rt: *rt_mod.MetalRuntime, ctx: anytype, comptime encode_fn: anytype) !void {
    const queue = rt_mod.c_api.dmlx_rt_queue(rt.handle).?;
    const cb = shim.c_api.dmlx_mtl_cmdbuf_create(queue, 1) orelse return error.CmdBufFailed;
    defer shim.c_api.dmlx_mtl_release(cb);
    const enc = shim.c_api.dmlx_mtl_enc_compute(cb, 0) orelse return error.EncFailed;
    defer shim.c_api.dmlx_mtl_release(enc);
    try std.testing.expectEqual(@as(c_int, 0), encode_fn(ctx, enc));
    shim.c_api.dmlx_mtl_enc_end(enc);
    try std.testing.expectEqual(@as(c_int, 0), shim.c_api.dmlx_mtl_cmdbuf_commit_and_wait(cb, "prefill_gemm_test"));
}

fn geluTanhCpu(x: f32) f32 {
    const c = std.math.clamp(0.7978845608028654 * (x + 0.044715 * x * x * x), -15.0, 15.0);
    return 0.5 * x * (1.0 + std.math.tanh(c));
}

test "PrefillGemm Q4 g64 matches CPU FP32 reference across shapes and large K" {
    var rt = try rt_mod.MetalRuntime.init(0.70);
    defer rt.deinit();
    var gemm = try PrefillGemm.init(&rt);
    defer gemm.deinit();

    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();
    const shapes = [_][3]u32{
        .{ 1, 70, 64 },
        .{ 17, 130, 128 },
        .{ 64, 256, 512 },
        .{ 133, 288, 256 },
        .{ 33, 136, 2048 },
        .{ 64, 136, 2048 },
        .{ 128, 136, 2048 },
    };
    for (shapes) |sh| {
        const m = sh[0];
        const n = sh[1];
        const k = sh[2];
        const m_pad = ((m + 63) / 64) * 64;
        var bx = try rt.allocBuf(m_pad * k * 2, false);
        defer rt.freeBuf(&bx);
        var wm = try TestQ4Mat.initRandom(&rt, rand, n, k, 0.004, 0.015, 0.06);
        defer wm.deinit(&rt);
        var by = try rt.allocBuf(m * n * 4, false);
        defer rt.freeBuf(&by);
        const x_bf = bx.asSlice(u16);
        for (0..m * k) |i| x_bf[i] = f32ToBf16((rand.float(f32) - 0.5) * 0.25);

        try testRunSync(&rt, .{ gemm.handle, bx.raw.mtl_buf, &wm, by.raw.mtl_buf, m, n, k }, struct {
            fn f(c: anytype, enc: *anyopaque) c_int {
                return dmlx_prefill_gemm_encode_q4_g64(c[0], enc, c[1], 0, c[2].w.raw.mtl_buf, 0, c[2].s.raw.mtl_buf, 0, c[2].b.raw.mtl_buf, 0, c[3], 0, c[4], c[5], c[6], 1);
            }
        }.f);

        const y_gpu = by.asConstSlice(f32);
        var max_diff: f32 = 0.0;
        const rows = [_]usize{ 0, m / 2, m - 1 };
        const cols = [_]usize{ 0, @min(@as(usize, 63), n - 1), @min(@as(usize, 64), n - 1), n - 1 };
        for (rows) |r| {
            for (cols) |c| {
                const ref = wm.dotRow(c, Bf16RowReader{ .slice = x_bf, .base = r * k });
                max_diff = @max(max_diff, @abs(y_gpu[r * n + c] - ref));
            }
        }
        try std.testing.expect(max_diff < 5e-2);
    }
}

test "PrefillGemm dense BF16 matches CPU FP32 reference for F32 and BF16 outputs" {
    var rt = try rt_mod.MetalRuntime.init(0.70);
    defer rt.deinit();
    var gemm = try PrefillGemm.init(&rt);
    defer gemm.deinit();
    var prng = std.Random.DefaultPrng.init(1337);
    const rand = prng.random();

    const cases = [_]struct { m: u32, n: u32, k: u32, f32_out: i32, tol: f32 }{
        .{ .m = 71, .n = 135, .k = 128, .f32_out = 1, .tol = 1e-2 },
        .{ .m = 19, .n = 23, .k = 17, .f32_out = 0, .tol = 2e-2 },
    };
    for (cases) |tc| {
        var bx = try rt.allocBuf(tc.m * tc.k * 2, false);
        defer rt.freeBuf(&bx);
        var bw = try rt.allocBuf(tc.n * tc.k * 2, false);
        defer rt.freeBuf(&bw);
        var by = try rt.allocBuf(tc.m * tc.n * @as(usize, if (tc.f32_out != 0) 4 else 2), false);
        defer rt.freeBuf(&by);
        const x_bf = bx.asSlice(u16);
        const w_bf = bw.asSlice(u16);
        for (x_bf) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 0.5);
        for (w_bf) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 0.5);

        try testRunSync(&rt, .{ gemm.handle, bx.raw.mtl_buf, bw.raw.mtl_buf, by.raw.mtl_buf, tc }, struct {
            fn f(c: anytype, enc: *anyopaque) c_int {
                return dmlx_prefill_gemm_encode_bf16(c[0], enc, c[1], 0, c[2], 0, c[3], 0, c[4].m, c[4].n, c[4].k, c[4].f32_out);
            }
        }.f);

        var max_diff: f32 = 0.0;
        for (0..tc.m) |r| {
            for (0..tc.n) |c| {
                var acc: f32 = 0.0;
                for (0..tc.k) |kk| acc += bf16ToF32(x_bf[r * tc.k + kk]) * bf16ToF32(w_bf[c * tc.k + kk]);
                const got: f32 = if (tc.f32_out != 0) by.asConstSlice(f32)[r * tc.n + c] else bf16ToF32(by.asConstSlice(u16)[r * tc.n + c]);
                max_diff = @max(max_diff, @abs(got - acc));
            }
        }
        try std.testing.expect(max_diff < tc.tol);
    }
}

test "PrefillGemm unified Q4_G64 deferred-scale, MPP, sub-matrix offsets, and Split-K match CPU" {
    var rt = try rt_mod.MetalRuntime.init(0.70);
    defer rt.deinit();
    var gemm = try PrefillGemm.init(&rt);
    defer gemm.deinit();
    if (runtime_config.metalMppEnabled() and shim.supportsMetal4Dev(rt_mod.c_api.dmlx_rt_device(rt.handle))) {
        try std.testing.expectEqual(@as(c_int, 1), dmlx_prefill_gemm_has_mpp_q4(gemm.handle));
    }

    var prng = std.Random.DefaultPrng.init(9001);
    const rand = prng.random();
    const shapes = [_]struct { m: u32, n: u32, k: u32, row_off: u32, col_off: u32 }{
        .{ .m = 1, .n = 70, .k = 64, .row_off = 17, .col_off = 13 },
        .{ .m = 8, .n = 256, .k = 1024, .row_off = 17, .col_off = 13 },
        .{ .m = 16, .n = 256, .k = 1024, .row_off = 17, .col_off = 13 },
        .{ .m = 48, .n = 130, .k = 256, .row_off = 17, .col_off = 13 },
        .{ .m = 53, .n = 130, .k = 256, .row_off = 17, .col_off = 13 },
        .{ .m = 32, .n = 130, .k = 4608, .row_off = 0, .col_off = 0 },
    };
    for (shapes) |sh| {
        const y_stride = sh.n + if (sh.col_off > 0) @as(u32, 31) else 0;
        const n_total = sh.row_off + sh.n + 7;
        const m_pad = ((sh.m + 63) / 64) * 64;
        var bx_f16 = try rt.allocBuf(m_pad * sh.k * 2, false);
        defer rt.freeBuf(&bx_f16);
        var bx_bf16 = try rt.allocBuf(m_pad * sh.k * 2, false);
        defer rt.freeBuf(&bx_bf16);
        var wm = try TestQ4Mat.initRandom(&rt, rand, n_total, sh.k, 0.005, 0.015, 0.05);
        defer wm.deinit(&rt);
        var by_f32 = try rt.allocBuf(sh.m * y_stride * 4, false);
        defer rt.freeBuf(&by_f32);
        var by_bf16 = try rt.allocBuf(sh.m * y_stride * 2, false);
        defer rt.freeBuf(&by_bf16);

        const x_h = bx_f16.asSlice(f16);
        const x_b = bx_bf16.asSlice(u16);
        for (0..sh.m * sh.k) |i| {
            const v = (rand.float(f32) - 0.5) * 0.125;
            x_h[i] = @floatCast(v);
            x_b[i] = f32ToBf16(v);
        }

        try testRunSync(&rt, .{ gemm.handle, bx_f16.raw.mtl_buf, bx_bf16.raw.mtl_buf, &wm, by_f32.raw.mtl_buf, by_bf16.raw.mtl_buf, sh, y_stride }, struct {
            fn f(c: anytype, enc: *anyopaque) c_int {
                const rc1 = dmlx_prefill_gemm_encode_q4_g64_ex(c[0], enc, c[1], 0, c[3].w.raw.mtl_buf, 0, c[3].s.raw.mtl_buf, 0, c[3].b.raw.mtl_buf, 0, c[4], 0, c[6].m, c[6].n, c[6].k, c[7], c[6].row_off, c[6].col_off, 1, 1);
                if (rc1 != 0) return rc1;
                return dmlx_prefill_gemm_encode_q4_g64_ex(c[0], enc, c[2], 0, c[3].w.raw.mtl_buf, 0, c[3].s.raw.mtl_buf, 0, c[3].b.raw.mtl_buf, 0, c[5], 0, c[6].m, c[6].n, c[6].k, c[7], c[6].row_off, c[6].col_off, 0, 0);
            }
        }.f);

        const y_f32 = by_f32.asConstSlice(f32);
        const y_bf = by_bf16.asConstSlice(u16);
        var max_h: f32 = 0.0;
        var max_b: f32 = 0.0;
        const rows = [_]usize{ 0, sh.m / 2, sh.m - 1 };
        const cols = [_]usize{ 0, @min(@as(usize, 63), sh.n - 1), @min(@as(usize, 64), sh.n - 1), sh.n - 1 };
        for (rows) |r| {
            for (cols) |c| {
                const ref_h = wm.dotRow(sh.row_off + c, F16RowReader{ .slice = x_h, .base = r * sh.k });
                const ref_b = wm.dotRow(sh.row_off + c, Bf16RowReader{ .slice = x_b, .base = r * sh.k });
                max_h = @max(max_h, @abs(y_f32[r * y_stride + sh.col_off + c] - ref_h));
                max_b = @max(max_b, @abs(bf16ToF32(y_bf[r * y_stride + sh.col_off + c]) - ref_b));
            }
        }
        try std.testing.expect(max_h < 5e-2);
        try std.testing.expect(max_b < 5e-2);
    }
}

test "PrefillGemm unified gated FFN (SwiGLU/GeGLU MPP, row slice, and unfused fallback)" {
    var rt = try rt_mod.MetalRuntime.init(0.70);
    defer rt.deinit();
    var gemm = try PrefillGemm.init(&rt);
    defer gemm.deinit();
    var prng = std.Random.DefaultPrng.init(20261228);
    const rand = prng.random();

    const cases = [_]struct { m: u32, n: u32, k: u32, row_off: u32, in_f16: i32, out_f16: i32 }{
        .{ .m = 133, .n = 70, .k = 256, .row_off = 0, .in_f16 = 1, .out_f16 = 1 },
        .{ .m = 133, .n = 70, .k = 256, .row_off = 32, .in_f16 = 0, .out_f16 = 0 },
        .{ .m = 20, .n = 67, .k = 192, .row_off = 19, .in_f16 = 1, .out_f16 = 1 },
        .{ .m = 20, .n = 67, .k = 192, .row_off = 19, .in_f16 = 0, .out_f16 = 0 },
    };
    for (cases) |tc| {
        const n_total = tc.row_off + tc.n + 11;
        var bx = try rt.allocBuf(tc.m * tc.k * 2, false);
        defer rt.freeBuf(&bx);
        var gm = try TestQ4Mat.initRandom(&rt, rand, n_total, tc.k, 0.01, 0.03, 0.1);
        defer gm.deinit(&rt);
        var um = try TestQ4Mat.initRandom(&rt, rand, n_total, tc.k, 0.01, 0.03, 0.1);
        defer um.deinit(&rt);
        var by_sw = try rt.allocBuf(tc.m * tc.n * 2, false);
        defer rt.freeBuf(&by_sw);
        var by_ge = try rt.allocBuf(tc.m * tc.n * 2, false);
        defer rt.freeBuf(&by_ge);
        if (tc.in_f16 != 0) {
            for (bx.asSlice(f16)) |*v| v.* = @floatCast((rand.float(f32) - 0.5) * 0.4);
        } else {
            for (bx.asSlice(u16)) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 0.4);
        }

        try testRunSync(&rt, .{ gemm.handle, bx.raw.mtl_buf, &gm, &um, by_sw.raw.mtl_buf, by_ge.raw.mtl_buf, tc }, struct {
            fn f(c: anytype, enc: *anyopaque) c_int {
                const rc1 = dmlx_prefill_gemm_encode_gated_ffn_q4_g64(c[0], enc, c[1], 0, c[2].w.raw.mtl_buf, 0, c[2].s.raw.mtl_buf, 0, c[2].b.raw.mtl_buf, 0, c[3].w.raw.mtl_buf, 0, c[3].s.raw.mtl_buf, 0, c[3].b.raw.mtl_buf, 0, c[4], 0, c[6].m, c[6].n, c[6].k, c[6].row_off, 0, c[6].in_f16, c[6].out_f16);
                if (rc1 != 0) return rc1;
                shim.c_api.dmlx_mtl_enc_barrier(enc);
                return dmlx_prefill_gemm_encode_gated_ffn_q4_g64(c[0], enc, c[1], 0, c[2].w.raw.mtl_buf, 0, c[2].s.raw.mtl_buf, 0, c[2].b.raw.mtl_buf, 0, c[3].w.raw.mtl_buf, 0, c[3].s.raw.mtl_buf, 0, c[3].b.raw.mtl_buf, 0, c[5], 0, c[6].m, c[6].n, c[6].k, c[6].row_off, 1, c[6].in_f16, c[6].out_f16);
            }
        }.f);

        var max_sw: f32 = 0.0;
        var max_ge: f32 = 0.0;
        for ([_]usize{ 0, @min(@as(usize, 13), tc.m - 1), tc.m - 1 }) |r| {
            for (0..tc.n) |c| {
                const wr = tc.row_off + c;
                const ag = if (tc.in_f16 != 0) gm.dotRow(wr, F16RowReader{ .slice = bx.asConstSlice(f16), .base = r * tc.k }) else gm.dotRow(wr, Bf16RowReader{ .slice = bx.asConstSlice(u16), .base = r * tc.k });
                const au = if (tc.in_f16 != 0) um.dotRow(wr, F16RowReader{ .slice = bx.asConstSlice(f16), .base = r * tc.k }) else um.dotRow(wr, Bf16RowReader{ .slice = bx.asConstSlice(u16), .base = r * tc.k });
                const got_sw: f32 = if (tc.out_f16 != 0) @floatCast(by_sw.asConstSlice(f16)[r * tc.n + c]) else bf16ToF32(by_sw.asConstSlice(u16)[r * tc.n + c]);
                const got_ge: f32 = if (tc.out_f16 != 0) @floatCast(by_ge.asConstSlice(f16)[r * tc.n + c]) else bf16ToF32(by_ge.asConstSlice(u16)[r * tc.n + c]);
                max_sw = @max(max_sw, @abs(got_sw - (ag / (1.0 + @exp(-ag))) * au));
                max_ge = @max(max_ge, @abs(got_ge - geluTanhCpu(ag) * au));
            }
        }
        try std.testing.expect(max_sw < 5e-2);
        try std.testing.expect(max_ge < 5e-2);
    }
}

test "PrefillGemm Metal 4 indirect gather MoE (stacked SwiGLU + down, u16 and u32 pairs) matches CPU reference" {
    var rt = try rt_mod.MetalRuntime.init(0.70);
    defer rt.deinit();
    var gemm = try PrefillGemm.init(&rt);
    defer gemm.deinit();
    const g_impl: *const DmlxPrefillGemmImpl = @ptrCast(@alignCast(gemm.handle));
    if (g_impl.pso_gather_ind_q4_g64_mpp == null or g_impl.pso_gather_gated_ind_q4_g64_mpp == null) return error.SkipZigTest;

    var prng = std.Random.DefaultPrng.init(202604);
    const rand = prng.random();
    const num_experts: u32 = 4;
    const S: u32 = 12;
    const total_pairs: u32 = S * 8;
    const K: u32 = 256;
    const N_inter: u32 = 128;
    const work_base: usize = 256;

    var bx = try rt.allocBuf(S * K * 2, false);
    defer rt.freeBuf(&bx);
    var gu = try TestQ4Mat.initRandom(&rt, rand, num_experts * 2 * N_inter, K, 0.01, 0.02, 0.06);
    defer gu.deinit(&rt);
    var dn = try TestQ4Mat.initRandom(&rt, rand, num_experts * K, N_inter, 0.01, 0.02, 0.06);
    defer dn.deinit(&rt);
    var bmid = try rt.allocBuf(total_pairs * N_inter * 2, false);
    defer rt.freeBuf(&bmid);
    var bout = try rt.allocBuf(total_pairs * K * 2, false);
    defer rt.freeBuf(&bout);
    var b_wexp = try rt.allocBuf((work_base + 2) * 4, false);
    defer rt.freeBuf(&b_wexp);
    var b_woff = try rt.allocBuf((work_base + 2) * 4, false);
    defer rt.freeBuf(&b_woff);
    var b_wcnt = try rt.allocBuf((work_base + 2) * 4, false);
    defer rt.freeBuf(&b_wcnt);
    var b_pairs_u16 = try rt.allocBuf(total_pairs * 2, false);
    defer rt.freeBuf(&b_pairs_u16);
    var b_pairs_u32 = try rt.allocBuf(total_pairs * 4, false);
    defer rt.freeBuf(&b_pairs_u32);
    var b_ind = try rt.allocBuf(6 * 4, false);
    defer rt.freeBuf(&b_ind);

    const x_bf = bx.asSlice(u16);
    for (x_bf) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 0.3);
    const wexp = b_wexp.asSlice(u32);
    const woff = b_woff.asSlice(u32);
    const wcnt = b_wcnt.asSlice(u32);
    wexp[work_base] = 1;
    woff[work_base] = 0;
    wcnt[work_base] = 40;
    wexp[work_base + 1] = 3;
    woff[work_base + 1] = 40;
    wcnt[work_base + 1] = 27;
    const pairs_u16 = b_pairs_u16.asSlice(u16);
    const pairs_u32 = b_pairs_u32.asSlice(u32);
    for (0..67) |i| {
        const p: u32 = @intCast((i * 7 + 3) % total_pairs);
        pairs_u16[i] = @intCast(p);
        pairs_u32[i] = p;
    }
    const ind = b_ind.asSlice(u32);
    ind[0] = (N_inter + 31) / 32;
    ind[1] = 2;
    ind[2] = 1;
    ind[3] = (K + 63) / 64;
    ind[4] = 2;
    ind[5] = 1;

    for ([_]i32{ 1, 0 }) |is_u16| {
        const pbuf = if (is_u16 != 0) b_pairs_u16.raw.mtl_buf else b_pairs_u32.raw.mtl_buf;
        try testRunSync(&rt, .{ gemm.handle, bx.raw.mtl_buf, &gu, &dn, b_wexp.raw.mtl_buf, b_woff.raw.mtl_buf, b_wcnt.raw.mtl_buf, pbuf, bmid.raw.mtl_buf, bout.raw.mtl_buf, b_ind.raw.mtl_buf, is_u16 }, struct {
            fn f(c: anytype, enc: *anyopaque) c_int {
                const wb = work_base * @sizeOf(u32);
                const rc1 = dmlx_prefill_gemm_encode_gather_gated_indirect_q4_g64(c[0], enc, c[1], 0, c[2].w.raw.mtl_buf, 0, c[2].s.raw.mtl_buf, 0, c[2].b.raw.mtl_buf, 0, null, 0, null, 0, null, 0, c[4], wb, c[5], wb, c[6], wb, c[7], 0, c[8], 0, c[10], 0, N_inter, K, 0, 0, 1, 3, c[11]);
                if (rc1 != 0) return rc1;
                shim.c_api.dmlx_mtl_enc_barrier(enc);
                return dmlx_prefill_gemm_encode_gather_indirect_q4_g64(c[0], enc, c[8], 0, c[3].w.raw.mtl_buf, 0, c[3].s.raw.mtl_buf, 0, c[3].b.raw.mtl_buf, 0, c[4], wb, c[5], wb, c[6], wb, c[7], 0, c[9], 0, c[10], 3 * @sizeOf(u32), K, N_inter, 0, c[11], 0);
            }
        }.f);

        const mid_gpu = bmid.asConstSlice(u16);
        const out_gpu = bout.asConstSlice(u16);
        var max_mid: f32 = 0.0;
        var max_out: f32 = 0.0;
        for (0..2) |ti| {
            const eid = wexp[work_base + ti];
            const off = woff[work_base + ti];
            const cnt = wcnt[work_base + ti];
            for ([_]usize{ 0, cnt / 2, cnt - 1 }) |lr| {
                const pair = pairs_u32[off + lr];
                const xr = Bf16RowReader{ .slice = x_bf, .base = (pair >> 3) * K };
                var ref_mid: [N_inter]f32 = undefined;
                for (0..N_inter) |c| {
                    const ag = gu.dotRow(eid * 2 * N_inter + c, xr);
                    const au = gu.dotRow(eid * 2 * N_inter + N_inter + c, xr);
                    ref_mid[c] = (ag / (1.0 + @exp(-ag))) * au;
                    max_mid = @max(max_mid, @abs(bf16ToF32(mid_gpu[pair * N_inter + c]) - ref_mid[c]));
                }
                for ([_]usize{ 0, 63, 64, K - 1 }) |c| {
                    const ref = dn.dotRow(eid * K + c, F32RowReader{ .slice = &ref_mid });
                    max_out = @max(max_out, @abs(bf16ToF32(out_gpu[pair * K + c]) - ref));
                }
            }
        }
        try std.testing.expect(max_mid < 4e-2);
        try std.testing.expect(max_out < 5e-2);
    }
}

test "PrefillGemm splitKFactor scales thresholds by GPU core count" {
    try std.testing.expectEqual(@as(u32, 4), splitKFactor(24, 12));
    try std.testing.expectEqual(@as(u32, 2), splitKFactor(25, 12));
    try std.testing.expectEqual(@as(u32, 2), splitKFactor(60, 12));
    try std.testing.expectEqual(@as(u32, 0), splitKFactor(61, 12));
    try std.testing.expectEqual(@as(u32, 4), splitKFactor(40, 20));
    try std.testing.expectEqual(@as(u32, 2), splitKFactor(100, 20));
    try std.testing.expectEqual(@as(u32, 0), splitKFactor(101, 20));
    try std.testing.expectEqual(@as(u32, 4), splitKFactor(80, 40));
    try std.testing.expectEqual(@as(u32, 2), splitKFactor(160, 40));
    try std.testing.expectEqual(@as(u32, 0), splitKFactor(201, 40));

    try std.testing.expectEqual(@as(u32, 4), splitKFactorNonNaxF16(100, 20));
    try std.testing.expectEqual(@as(u32, 2), splitKFactorNonNaxF16(168, 20));
    try std.testing.expectEqual(@as(u32, 2), splitKFactorNonNaxF16(260, 20));
    try std.testing.expectEqual(@as(u32, 0), splitKFactorNonNaxF16(261, 20));

    try std.testing.expect(bm32FillOk(24, 21504));
    try std.testing.expect(!bm32FillOk(48, 21504));
    try std.testing.expect(bm32FillOk(52, 21504));
    try std.testing.expect(bm32FillOk(63, 21504));
    try std.testing.expect(!bm32FillOk(80, 21504));
    try std.testing.expect(bm32FillOk(96, 21504));
    try std.testing.expect(bm32FillOk(48, 8192));
    try std.testing.expect(bm32FillOk(80, 5376));
}

test "PrefillGemm non-NAX FP16 K>4096 Split-K and sg4_32x64 parity (M=52,63)" {
    var rt = try rt_mod.MetalRuntime.init(0.70);
    defer rt.deinit();
    var gemm = try PrefillGemm.init(&rt);
    defer gemm.deinit();
    const g_impl: *DmlxPrefillGemmImpl = @ptrCast(@alignCast(gemm.handle));
    var prng = std.Random.DefaultPrng.init(53760063);
    const rand = prng.random();

    // Exercise both Split-K (N=5376) and non-split sg4_32x64_f16 (N=16384 at M=63) on K=5376.
    const k: u32 = 5376;
    const m: u32 = 63;
    var bx = try rt.allocBuf(64 * k * 2, false);
    defer rt.freeBuf(&bx);
    for (bx.asSlice(u16)) |*v| v.* = @bitCast(@as(f16, @floatCast((rand.float(f32) - 0.5) * 0.1)));

    for ([_]u32{ 5376, 16384 }) |n| {
        var wm = try TestQ4Mat.initRandom(&rt, rand, n, k, 0.004, 0.01, 0.03);
        defer wm.deinit(&rt);
        var by_fast = try rt.allocBuf(m * n * 4, false);
        defer rt.freeBuf(&by_fast);
        var by_ref = try rt.allocBuf(m * n * 4, false);
        defer rt.freeBuf(&by_ref);
        try testRunSync(&rt, .{ gemm.handle, g_impl.pso_q4_g64_u4_m16_wk6_f16, bx.raw.mtl_buf, &wm, by_fast.raw.mtl_buf, by_ref.raw.mtl_buf, n }, struct {
            fn f(c: anytype, enc: *anyopaque) c_int {
                const rc1 = dmlx_prefill_gemm_encode_q4_g64_kstrided(c[0], enc, c[2], 0, c[3].w.raw.mtl_buf, 0, c[3].s.raw.mtl_buf, 0, c[3].b.raw.mtl_buf, 0, c[4], 0, m, c[6], k, 0, c[6], 0, 0, 1, 1);
                if (rc1 != 0) return rc1;
                return encodeQ4G64PsoStrided(c[1], 192, 16, 8, false, enc, c[2], 0, c[3].w.raw.mtl_buf, 0, c[3].s.raw.mtl_buf, 0, c[3].b.raw.mtl_buf, 0, c[5], 0, m, c[6], k, 0, c[6], 0, 0, 1);
            }
        }.f);
        var max_diff: f32 = 0.0;
        for (by_fast.asConstSlice(f32), by_ref.asConstSlice(f32)) |a, b| max_diff = @max(max_diff, @abs(a - b));
        try std.testing.expect(max_diff < 5e-2);
    }
}

test "PrefillGemm Qwen4 real shapes (K=2048 N=8192/12352 + hc_up_mix) MPP vs Metal3.2 max-diff" {
    var rt = try rt_mod.MetalRuntime.init(0.70);
    defer rt.deinit();
    var gemm = try PrefillGemm.init(&rt);
    defer gemm.deinit();
    const g_impl: *DmlxPrefillGemmImpl = @ptrCast(@alignCast(gemm.handle));
    var prng = std.Random.DefaultPrng.init(204812352);
    const rand = prng.random();

    const m: u32 = 64;
    const k: u32 = 2048;
    var bx = try rt.allocBuf(m * k * 2, false);
    defer rt.freeBuf(&bx);
    for (bx.asSlice(u16)) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 0.15);

    for ([_]u32{ 8192, 12352 }) |n| {
        var wm = try TestQ4Mat.initRandom(&rt, rand, n, k, 0.004, 0.01, 0.03);
        defer wm.deinit(&rt);
        var by_mpp = try rt.allocBuf(m * n * 4, false);
        defer rt.freeBuf(&by_mpp);
        var by_m3 = try rt.allocBuf(m * n * 4, false);
        defer rt.freeBuf(&by_m3);
        try testRunSync(&rt, .{ gemm.handle, g_impl.pso_q4_g64, bx.raw.mtl_buf, &wm, by_mpp.raw.mtl_buf, by_m3.raw.mtl_buf, n }, struct {
            fn f(c: anytype, enc: *anyopaque) c_int {
                const rc1 = dmlx_prefill_gemm_encode_q4_g64(c[0], enc, c[2], 0, c[3].w.raw.mtl_buf, 0, c[3].s.raw.mtl_buf, 0, c[3].b.raw.mtl_buf, 0, c[4], 0, m, c[6], k, 1);
                if (rc1 != 0) return rc1;
                return encodeQ4G64PsoStrided(c[1], 128, 64, 64, false, enc, c[2], 0, c[3].w.raw.mtl_buf, 0, c[3].s.raw.mtl_buf, 0, c[3].b.raw.mtl_buf, 0, c[5], 0, m, c[6], k, 0, c[6], 0, 0, 1);
            }
        }.f);
        var max_diff: f32 = 0.0;
        for (by_mpp.asConstSlice(f32), by_m3.asConstSlice(f32)) |a, b| max_diff = @max(max_diff, @abs(a - b));
        try std.testing.expect(max_diff < 5e-2);
    }

    if (g_impl.pso_hc_up_mix_q4_g64_mpp != null and sg1MppEnabled()) {
        const hk: u32 = 256;
        const hn: u32 = 8192;
        const hidden: u32 = hn / 4;
        var bhx = try rt.allocBuf(m * hk * 2, false);
        defer rt.freeBuf(&bhx);
        var hm = try TestQ4Mat.initRandom(&rt, rand, hn, hk, 0.01, 0.02, 0.05);
        defer hm.deinit(&rt);
        var bnorm = try rt.allocBuf(m * hn * 2, false);
        defer rt.freeBuf(&bnorm);
        var bhy = try rt.allocBuf(m * hidden * 2, false);
        defer rt.freeBuf(&bhy);
        const hx = bhx.asSlice(u16);
        const nrm = bnorm.asSlice(u16);
        for (hx) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 0.25);
        for (nrm) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 0.5);

        try testRunSync(&rt, .{ gemm.handle, bhx.raw.mtl_buf, &hm, bnorm.raw.mtl_buf, bhy.raw.mtl_buf }, struct {
            fn f(c: anytype, enc: *anyopaque) c_int {
                return dmlx_prefill_gemm_encode_hc_up_mix_q4_g64(c[0], enc, c[1], 0, c[2].w.raw.mtl_buf, 0, c[2].s.raw.mtl_buf, 0, c[2].b.raw.mtl_buf, 0, c[3], 0, c[4], 0, m, hn, hk);
            }
        }.f);

        const hy = bhy.asConstSlice(u16);
        var max_hc: f32 = 0.0;
        for ([_]usize{ 0, 31, 63 }) |r| {
            const xr = Bf16RowReader{ .slice = hx, .base = r * hk };
            for ([_]usize{ 0, 15, 1024, 2047 }) |h| {
                var sum: f32 = 0.0;
                for (0..4) |s| {
                    const col = s * hidden + h;
                    const dot = hm.dotRow(col, xr);
                    sum += (1.0 / (1.0 + @exp(-dot))) * bf16ToF32(nrm[r * hn + col]);
                }
                max_hc = @max(max_hc, @abs(bf16ToF32(hy[r * hidden + h]) - sum * 0.25));
            }
        }
        try std.testing.expect(max_hc < 5e-2);
    }
}
