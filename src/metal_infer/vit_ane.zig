// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

//! Pure-Zig Apple Neural Engine (ANE) Vision Transformer linear & fused MLP
//! offload over `ane_shim.{h,m}` + `metal_shim.{h,m}` (replaces `vit_ane.m`).

const std = @import("std");
const metal_shim = @import("metal_shim.zig");
const ane = @import("ane_shim.zig");

pub const DMLX_VIT_ANE_MODE0_M1_M2: c_int = 0;
pub const DMLX_VIT_ANE_ACT_GELU_TANH: c_int = 0;
pub const DMLX_VIT_ANE_ACT_SILU: c_int = 1;

const QOS_CLASS_DEFAULT: u32 = 0x15;
const QOS_CLASS_USER_INITIATED: u32 = 0x19;

pub const DmlxVitAne = opaque {};
pub const DmlxVitAneMlp = opaque {};

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

inline fn f32ToF16(v: f32) u16 {
    const h: f16 = @floatCast(v);
    return @bitCast(h);
}

inline fn f16ToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

fn chipQos(chip_mode: c_int) u32 {
    return if (chip_mode == DMLX_VIT_ANE_MODE0_M1_M2) QOS_CLASS_DEFAULT else QOS_CLASS_USER_INITIATED;
}

const VitAneImpl = struct {
    dev: ?*anyopaque = null,
    model: ?*ane.c_api.DmlxAneModelHandle = null,
    proc: ?*ane.c_api.DmlxAneProcHandle = null,
    in_dim: u32 = 0,
    out_dim: u32 = 0,
    bucket_rows: u32 = 0,
    chip_mode: c_int = 0,
    x_surf: ane.c_api.DmlxAneSurfaceHandle = .{},
    w_surf: ane.c_api.DmlxAneSurfaceHandle = .{},
    y_surf: ane.c_api.DmlxAneSurfaceHandle = .{},
    cached_w_ptr: ?*const anyopaque = null,
    cached_w_is_bf16: c_int = 0,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,

    fn deinit(self: *VitAneImpl) void {
        if (self.proc) |p| {
            ane.c_api.dmlx_ane_shim_free_procedure(p);
            self.proc = null;
        }
        if (self.model) |m| {
            ane.c_api.dmlx_ane_shim_destroy(m, QOS_CLASS_USER_INITIATED);
            self.model = null;
        }
        ane.c_api.dmlx_ane_shim_free_surface(&self.x_surf);
        ane.c_api.dmlx_ane_shim_free_surface(&self.w_surf);
        ane.c_api.dmlx_ane_shim_free_surface(&self.y_surf);
        metal_shim.release(&self.dev);
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }
};

const VitAneMlpImpl = struct {
    dev: ?*anyopaque = null,
    model: ?*ane.c_api.DmlxAneModelHandle = null,
    proc: ?*ane.c_api.DmlxAneProcHandle = null,
    hidden_dim: u32 = 0,
    inter_dim: u32 = 0,
    bucket_rows: u32 = 0,
    act_kind: c_int = 0,
    chip_mode: c_int = 0,
    x_surf: ane.c_api.DmlxAneSurfaceHandle = .{},
    w1_surf: ane.c_api.DmlxAneSurfaceHandle = .{},
    b1_surf: ane.c_api.DmlxAneSurfaceHandle = .{},
    w2_surf: ane.c_api.DmlxAneSurfaceHandle = .{},
    y_surf: ane.c_api.DmlxAneSurfaceHandle = .{},
    cached_w1_ptr: ?*const anyopaque = null,
    cached_b1_ptr: ?*const anyopaque = null,
    cached_w2_ptr: ?*const anyopaque = null,
    cached_w1_is_bf16: c_int = 0,
    cached_b1_is_bf16: c_int = 0,
    cached_w2_is_bf16: c_int = 0,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,

    fn deinit(self: *VitAneMlpImpl) void {
        if (self.proc) |p| {
            ane.c_api.dmlx_ane_shim_free_procedure(p);
            self.proc = null;
        }
        if (self.model) |m| {
            ane.c_api.dmlx_ane_shim_destroy(m, QOS_CLASS_USER_INITIATED);
            self.model = null;
        }
        ane.c_api.dmlx_ane_shim_free_surface(&self.x_surf);
        ane.c_api.dmlx_ane_shim_free_surface(&self.w1_surf);
        ane.c_api.dmlx_ane_shim_free_surface(&self.b1_surf);
        ane.c_api.dmlx_ane_shim_free_surface(&self.w2_surf);
        ane.c_api.dmlx_ane_shim_free_surface(&self.y_surf);
        metal_shim.release(&self.dev);
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }
};

fn packMatToSurf(surf: *ane.c_api.DmlxAneSurfaceHandle, w_raw: *const anyopaque, is_bf16: c_int, rows: u32, cols: u32) void {
    const base = ane.c_api.dmlx_ane_shim_lock_surface(surf, 0) orelse return;
    defer ane.c_api.dmlx_ane_shim_unlock_surface(surf, 0);
    const dst: [*]u16 = @ptrCast(@alignCast(base));
    const stride: usize = surf.stride / 2;
    if (is_bf16 != 0) {
        const wb: [*]const u16 = @ptrCast(@alignCast(w_raw));
        for (0..rows) |r| {
            const dr = dst + r * stride;
            const sr = wb + r * cols;
            for (0..cols) |c| dr[c] = f32ToF16(bf16ToF32(sr[c]));
        }
    } else {
        const wf: [*]const f32 = @ptrCast(@alignCast(w_raw));
        for (0..rows) |r| {
            const dr = dst + r * stride;
            const sr = wf + r * cols;
            for (0..cols) |c| dr[c] = f32ToF16(sr[c]);
        }
    }
}

pub export fn dmlx_vit_ane_available() callconv(.c) c_int {
    return if (ane.available()) 1 else 0;
}

pub export fn dmlx_vit_ane_create(in_dim: u32, out_dim: u32, bucket_rows: u32, chip_mode: c_int) callconv(.c) ?*DmlxVitAne {
    if (in_dim == 0 or out_dim == 0 or bucket_rows == 0 or (bucket_rows % 32) != 0) return null;
    if (!ane.available()) return null;

    const dev = metal_shim.c_api.dmlx_mtl_create_default_device() orelse return null;
    const s = std.heap.c_allocator.create(VitAneImpl) catch {
        metal_shim.c_api.dmlx_mtl_release(dev);
        return null;
    };
    s.* = .{
        .dev = dev,
        .in_dim = in_dim,
        .out_dim = out_dim,
        .bucket_rows = bucket_rows,
        .chip_mode = chip_mode,
    };
    errdefer {
        s.deinit();
        std.heap.c_allocator.destroy(s);
    }

    if (ane.c_api.dmlx_ane_shim_make_surface(dev, in_dim, bucket_rows, 0, &s.x_surf) != 0 or
        ane.c_api.dmlx_ane_shim_make_surface(dev, out_dim, in_dim, 0, &s.w_surf) != 0 or
        ane.c_api.dmlx_ane_shim_make_surface(dev, out_dim, bucket_rows, 0, &s.y_surf) != 0)
    {
        s.deinit();
        std.heap.c_allocator.destroy(s);
        return null;
    }

    const x_re: u64 = s.x_surf.stride / 2;
    const w_re: u64 = s.w_surf.stride / 2;
    const y_re: u64 = s.y_surf.stride / 2;
    const x_pl: u64 = @as(u64, in_dim) * x_re;
    const w_pl: u64 = @as(u64, out_dim) * w_re;
    const y_pl: u64 = @as(u64, out_dim) * y_re;

    var mil_buf: [2048]u8 = undefined;
    const mil = std.fmt.bufPrint(&mil_buf,
        \\program(1.3)
        \\{{
        \\    func vit_mm_{d}<ios18>(tensor_buffer<fp16, shape=[1, 1, {d}, {d}], strides=[{d}, {d}, {d}, 1], interleave_factors=[1, 1, 1, 1]> x, tensor_buffer<fp16, shape=[1, 1, {d}, {d}], strides=[{d}, {d}, {d}, 1], interleave_factors=[1, 1, 1, 1]> w) {{
        \\        tensor<fp16, [1, 1, {d}, {d}]> x_t = tensor_buffer_to_tensor<ios17>(input = x);
        \\        tensor<fp16, [1, 1, {d}, {d}]> w_t = tensor_buffer_to_tensor<ios17>(input = w);
        \\        tensor<fp16, [1, 1, {d}, {d}]> yt = matmul(transpose_x = bool(false), transpose_y = bool(false), x = w_t, y = x_t);
        \\        tensor_buffer<fp16, shape=[1, 1, {d}, {d}], strides=[{d}, {d}, {d}, 1], interleave_factors=[1, 1, 1, 1]> y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>([{d}, {d}, {d}, 1]));
        \\    }} -> (y);
        \\}}
        \\
    , .{
        bucket_rows,
        in_dim,
        bucket_rows,
        x_pl,
        x_pl,
        x_re,
        out_dim,
        in_dim,
        w_pl,
        w_pl,
        w_re,
        in_dim,
        bucket_rows,
        out_dim,
        in_dim,
        out_dim,
        bucket_rows,
        out_dim,
        bucket_rows,
        y_pl,
        y_pl,
        y_re,
        y_pl,
        y_pl,
        y_re,
    }) catch {
        s.deinit();
        std.heap.c_allocator.destroy(s);
        return null;
    };

    var pname_buf: [64]u8 = undefined;
    const pname = std.fmt.bufPrintZ(&pname_buf, "vit_mm_{d}", .{bucket_rows}) catch {
        s.deinit();
        std.heap.c_allocator.destroy(s);
        return null;
    };

    s.model = ane.c_api.dmlx_ane_shim_compile_load("dmlx-vit-ane", "vit_ane", mil.ptr, mil.len, null, 0, chipQos(chip_mode));
    if (s.model == null) {
        s.deinit();
        std.heap.c_allocator.destroy(s);
        return null;
    }
    const lin_names = [_][*:0]const u8{ "x", "w" };
    s.proc = ane.c_api.dmlx_ane_shim_resolve_procedure(s.model.?, pname.ptr, &lin_names, 2);
    if (s.proc == null) {
        s.deinit();
        std.heap.c_allocator.destroy(s);
        return null;
    }
    return @ptrCast(s);
}

pub export fn dmlx_vit_ane_destroy(ctx_opt: ?*DmlxVitAne) callconv(.c) void {
    const raw = ctx_opt orelse return;
    const s: *VitAneImpl = @ptrCast(@alignCast(raw));
    s.deinit();
    std.heap.c_allocator.destroy(s);
}

pub export fn dmlx_vit_ane_linear_f32(
    ctx_opt: ?*DmlxVitAne,
    x_f32_opt: ?[*]const f32,
    w_raw_opt: ?*const anyopaque,
    w_is_bf16: c_int,
    bias_opt: ?*const anyopaque,
    out_f32_opt: ?[*]f32,
    M: u32,
    add_residual: c_int,
) callconv(.c) c_int {
    const raw = ctx_opt orelse return -1;
    const x_f32 = x_f32_opt orelse return -1;
    const w_raw = w_raw_opt orelse return -1;
    const out_f32 = out_f32_opt orelse return -1;
    const s: *VitAneImpl = @ptrCast(@alignCast(raw));
    if (M == 0 or M > s.bucket_rows) return -1;

    _ = std.c.pthread_mutex_lock(&s.mu);
    defer _ = std.c.pthread_mutex_unlock(&s.mu);

    const K = s.in_dim;
    const N = s.out_dim;
    const B = s.bucket_rows;

    if (ane.c_api.dmlx_ane_shim_lock_surface(&s.x_surf, 0)) |base| {
        defer ane.c_api.dmlx_ane_shim_unlock_surface(&s.x_surf, 0);
        const x_dst: [*]u16 = @ptrCast(@alignCast(base));
        const x_stride: usize = s.x_surf.stride / 2;
        for (0..K) |k| {
            const row = x_dst + k * x_stride;
            for (0..M) |m| row[m] = f32ToF16(x_f32[m * K + k]);
            if (M < B) @memset(row[M..B], 0);
        }
    } else return -2;

    if (s.cached_w_ptr != w_raw or s.cached_w_is_bf16 != w_is_bf16) {
        packMatToSurf(&s.w_surf, w_raw, w_is_bf16, N, K);
        s.cached_w_ptr = w_raw;
        s.cached_w_is_bf16 = w_is_bf16;
    }

    const surfs = [_]ane.c_api.DmlxAneSurfaceHandle{ s.x_surf, s.w_surf };
    const rc = ane.c_api.dmlx_ane_shim_eval_proc_sync(
        s.proc.?,
        &surfs,
        2,
        &s.y_surf,
        chipQos(s.chip_mode),
    );
    if (rc != 0) return rc;

    if (ane.c_api.dmlx_ane_shim_lock_surface(&s.y_surf, 1)) |base| {
        defer ane.c_api.dmlx_ane_shim_unlock_surface(&s.y_surf, 1);
        const y_src: [*]const u16 = @ptrCast(@alignCast(base));
        const y_stride: usize = s.y_surf.stride / 2;
        const b_bf16: ?[*]const u16 = if (bias_opt != null and w_is_bf16 != 0) @ptrCast(@alignCast(bias_opt.?)) else null;
        const b_f32: ?[*]const f32 = if (bias_opt != null and w_is_bf16 == 0) @ptrCast(@alignCast(bias_opt.?)) else null;
        for (0..M) |m| {
            const out_row = out_f32 + m * N;
            for (0..N) |n| {
                var val = f16ToF32(y_src[n * y_stride + m]);
                if (b_bf16) |bb| val += bf16ToF32(bb[n]) else if (b_f32) |bf| val += bf[n];
                out_row[n] = if (add_residual != 0) (out_row[n] + val) else val;
            }
        }
    } else return -5;
    return 0;
}

pub export fn dmlx_vit_ane_mlp_create(
    hidden_dim: u32,
    inter_dim: u32,
    bucket_rows: u32,
    act_kind: c_int,
    chip_mode: c_int,
) callconv(.c) ?*DmlxVitAneMlp {
    if (hidden_dim == 0 or inter_dim == 0 or bucket_rows == 0 or (bucket_rows % 32) != 0) return null;
    if (!ane.available()) return null;

    const dev = metal_shim.c_api.dmlx_mtl_create_default_device() orelse return null;
    const s = std.heap.c_allocator.create(VitAneMlpImpl) catch {
        metal_shim.c_api.dmlx_mtl_release(dev);
        return null;
    };
    s.* = .{
        .dev = dev,
        .hidden_dim = hidden_dim,
        .inter_dim = inter_dim,
        .bucket_rows = bucket_rows,
        .act_kind = act_kind,
        .chip_mode = chip_mode,
    };

    if (ane.c_api.dmlx_ane_shim_make_surface(dev, hidden_dim, bucket_rows, 0, &s.x_surf) != 0 or
        ane.c_api.dmlx_ane_shim_make_surface(dev, inter_dim, hidden_dim, 0, &s.w1_surf) != 0 or
        ane.c_api.dmlx_ane_shim_make_surface(dev, inter_dim, 1, 0, &s.b1_surf) != 0 or
        ane.c_api.dmlx_ane_shim_make_surface(dev, hidden_dim, inter_dim, 0, &s.w2_surf) != 0 or
        ane.c_api.dmlx_ane_shim_make_surface(dev, hidden_dim, bucket_rows, 0, &s.y_surf) != 0)
    {
        s.deinit();
        std.heap.c_allocator.destroy(s);
        return null;
    }

    const x_re: u64 = s.x_surf.stride / 2;
    const w1_re: u64 = s.w1_surf.stride / 2;
    const b1_re: u64 = s.b1_surf.stride / 2;
    const w2_re: u64 = s.w2_surf.stride / 2;
    const y_re: u64 = s.y_surf.stride / 2;
    const x_pl: u64 = @as(u64, hidden_dim) * x_re;
    const w1_pl: u64 = @as(u64, inter_dim) * w1_re;
    const b1_pl: u64 = @as(u64, inter_dim) * b1_re;
    const w2_pl: u64 = @as(u64, hidden_dim) * w2_re;
    const y_pl: u64 = @as(u64, hidden_dim) * y_re;

    const act_expr: []const u8 = if (act_kind == DMLX_VIT_ANE_ACT_SILU)
        "silu(x = h1b)"
    else
        "gelu(x = h1b, mode = string(\"TANH_APPROXIMATION\"))";

    var mil_buf: [4096]u8 = undefined;
    const part1 = std.fmt.bufPrint(&mil_buf,
        \\program(1.3)
        \\{{
        \\    func vit_mlp_{d}<ios18>(tensor_buffer<fp16, shape=[1, 1, {d}, {d}], strides=[{d}, {d}, {d}, 1], interleave_factors=[1, 1, 1, 1]> x, tensor_buffer<fp16, shape=[1, 1, {d}, {d}], strides=[{d}, {d}, {d}, 1], interleave_factors=[1, 1, 1, 1]> w1, tensor_buffer<fp16, shape=[1, 1, {d}, 1], strides=[{d}, {d}, {d}, 1], interleave_factors=[1, 1, 1, 1]> b1, tensor_buffer<fp16, shape=[1, 1, {d}, {d}], strides=[{d}, {d}, {d}, 1], interleave_factors=[1, 1, 1, 1]> w2) {{
        \\
    , .{
        bucket_rows,
        hidden_dim,
        bucket_rows,
        x_pl,
        x_pl,
        x_re,
        inter_dim,
        hidden_dim,
        w1_pl,
        w1_pl,
        w1_re,
        inter_dim,
        b1_pl,
        b1_pl,
        b1_re,
        hidden_dim,
        inter_dim,
        w2_pl,
        w2_pl,
        w2_re,
    }) catch {
        s.deinit();
        std.heap.c_allocator.destroy(s);
        return null;
    };
    const part2 = std.fmt.bufPrint(mil_buf[part1.len..],
        \\        tensor<fp16, [1, 1, {d}, {d}]> x_t = tensor_buffer_to_tensor<ios17>(input = x);
        \\        tensor<fp16, [1, 1, {d}, {d}]> w1_t = tensor_buffer_to_tensor<ios17>(input = w1);
        \\        tensor<fp16, [1, 1, {d}, 1]> b1_t = tensor_buffer_to_tensor<ios17>(input = b1);
        \\        tensor<fp16, [1, 1, {d}, {d}]> w2_t = tensor_buffer_to_tensor<ios17>(input = w2);
        \\        tensor<fp16, [1, 1, {d}, {d}]> h1 = matmul(transpose_x = bool(false), transpose_y = bool(false), x = w1_t, y = x_t);
        \\        tensor<fp16, [1, 1, {d}, {d}]> h1b = add(x = h1, y = b1_t);
        \\        tensor<fp16, [1, 1, {d}, {d}]> ha = {s};
        \\        tensor<fp16, [1, 1, {d}, {d}]> yt = matmul(transpose_x = bool(false), transpose_y = bool(false), x = w2_t, y = ha);
        \\        tensor_buffer<fp16, shape=[1, 1, {d}, {d}], strides=[{d}, {d}, {d}, 1], interleave_factors=[1, 1, 1, 1]> y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>([{d}, {d}, {d}, 1]));
        \\    }} -> (y);
        \\}}
        \\
    , .{
        hidden_dim,  bucket_rows,
        inter_dim,   hidden_dim,
        inter_dim,   hidden_dim,
        inter_dim,   inter_dim,
        bucket_rows, inter_dim,
        bucket_rows, inter_dim,
        bucket_rows, act_expr,
        hidden_dim,  bucket_rows,
        hidden_dim,  bucket_rows,
        y_pl,        y_pl,
        y_re,        y_pl,
        y_pl,        y_re,
    }) catch {
        s.deinit();
        std.heap.c_allocator.destroy(s);
        return null;
    };
    const mil = mil_buf[0 .. part1.len + part2.len];

    var pname_buf: [64]u8 = undefined;
    const pname = std.fmt.bufPrintZ(&pname_buf, "vit_mlp_{d}", .{bucket_rows}) catch {
        s.deinit();
        std.heap.c_allocator.destroy(s);
        return null;
    };

    s.model = ane.c_api.dmlx_ane_shim_compile_load("dmlx-vit-ane-mlp", "vit_ane_mlp", mil.ptr, mil.len, null, 0, chipQos(chip_mode));
    if (s.model == null) {
        s.deinit();
        std.heap.c_allocator.destroy(s);
        return null;
    }
    const mlp_names = [_][*:0]const u8{ "x", "w1", "b1", "w2" };
    s.proc = ane.c_api.dmlx_ane_shim_resolve_procedure(s.model.?, pname.ptr, &mlp_names, 4);
    if (s.proc == null) {
        s.deinit();
        std.heap.c_allocator.destroy(s);
        return null;
    }
    return @ptrCast(s);
}

pub export fn dmlx_vit_ane_mlp_destroy(ctx_opt: ?*DmlxVitAneMlp) callconv(.c) void {
    const raw = ctx_opt orelse return;
    const s: *VitAneMlpImpl = @ptrCast(@alignCast(raw));
    s.deinit();
    std.heap.c_allocator.destroy(s);
}

pub export fn dmlx_vit_ane_mlp_f32(
    ctx_opt: ?*DmlxVitAneMlp,
    x_f32_opt: ?[*]const f32,
    w1_raw_opt: ?*const anyopaque,
    w1_is_bf16: c_int,
    b1_opt: ?*const anyopaque,
    w2_raw_opt: ?*const anyopaque,
    w2_is_bf16: c_int,
    b2_opt: ?*const anyopaque,
    out_f32_opt: ?[*]f32,
    M: u32,
    add_residual: c_int,
) callconv(.c) c_int {
    const raw = ctx_opt orelse return -1;
    const x_f32 = x_f32_opt orelse return -1;
    const w1_raw = w1_raw_opt orelse return -1;
    const w2_raw = w2_raw_opt orelse return -1;
    const out_f32 = out_f32_opt orelse return -1;
    const s: *VitAneMlpImpl = @ptrCast(@alignCast(raw));
    if (M == 0 or M > s.bucket_rows) return -1;

    _ = std.c.pthread_mutex_lock(&s.mu);
    defer _ = std.c.pthread_mutex_unlock(&s.mu);

    const H = s.hidden_dim;
    const I = s.inter_dim;
    const B = s.bucket_rows;

    if (ane.c_api.dmlx_ane_shim_lock_surface(&s.x_surf, 0)) |base| {
        defer ane.c_api.dmlx_ane_shim_unlock_surface(&s.x_surf, 0);
        const x_dst: [*]u16 = @ptrCast(@alignCast(base));
        const x_stride: usize = s.x_surf.stride / 2;
        for (0..H) |h| {
            const row = x_dst + h * x_stride;
            for (0..M) |m| row[m] = f32ToF16(x_f32[m * H + h]);
            if (M < B) @memset(row[M..B], 0);
        }
    } else return -2;

    if (s.cached_w1_ptr != w1_raw or s.cached_w1_is_bf16 != w1_is_bf16) {
        packMatToSurf(&s.w1_surf, w1_raw, w1_is_bf16, I, H);
        s.cached_w1_ptr = w1_raw;
        s.cached_w1_is_bf16 = w1_is_bf16;
    }

    const sentinel: *const anyopaque = @ptrFromInt(1);
    const b1_key: *const anyopaque = b1_opt orelse sentinel;
    if (s.cached_b1_ptr != b1_key or s.cached_b1_is_bf16 != w1_is_bf16) {
        if (ane.c_api.dmlx_ane_shim_lock_surface(&s.b1_surf, 0)) |base| {
            defer ane.c_api.dmlx_ane_shim_unlock_surface(&s.b1_surf, 0);
            const b_dst: [*]u16 = @ptrCast(@alignCast(base));
            const b_stride: usize = s.b1_surf.stride / 2;
            if (b1_opt == null) {
                for (0..I) |i| b_dst[i * b_stride] = 0;
            } else if (w1_is_bf16 != 0) {
                const bb: [*]const u16 = @ptrCast(@alignCast(b1_opt.?));
                for (0..I) |i| b_dst[i * b_stride] = f32ToF16(bf16ToF32(bb[i]));
            } else {
                const bf: [*]const f32 = @ptrCast(@alignCast(b1_opt.?));
                for (0..I) |i| b_dst[i * b_stride] = f32ToF16(bf[i]);
            }
        } else return -2;
        s.cached_b1_ptr = b1_key;
        s.cached_b1_is_bf16 = w1_is_bf16;
    }

    if (s.cached_w2_ptr != w2_raw or s.cached_w2_is_bf16 != w2_is_bf16) {
        packMatToSurf(&s.w2_surf, w2_raw, w2_is_bf16, H, I);
        s.cached_w2_ptr = w2_raw;
        s.cached_w2_is_bf16 = w2_is_bf16;
    }

    const surfs = [_]ane.c_api.DmlxAneSurfaceHandle{ s.x_surf, s.w1_surf, s.b1_surf, s.w2_surf };
    const rc = ane.c_api.dmlx_ane_shim_eval_proc_sync(
        s.proc.?,
        &surfs,
        4,
        &s.y_surf,
        chipQos(s.chip_mode),
    );
    if (rc != 0) return rc;

    if (ane.c_api.dmlx_ane_shim_lock_surface(&s.y_surf, 1)) |base| {
        defer ane.c_api.dmlx_ane_shim_unlock_surface(&s.y_surf, 1);
        const y_src: [*]const u16 = @ptrCast(@alignCast(base));
        const y_stride: usize = s.y_surf.stride / 2;
        const b2_bf16: ?[*]const u16 = if (b2_opt != null and w2_is_bf16 != 0) @ptrCast(@alignCast(b2_opt.?)) else null;
        const b2_f32: ?[*]const f32 = if (b2_opt != null and w2_is_bf16 == 0) @ptrCast(@alignCast(b2_opt.?)) else null;
        for (0..M) |m| {
            const out_row = out_f32 + m * H;
            for (0..H) |h| {
                var val = f16ToF32(y_src[h * y_stride + m]);
                if (b2_bf16) |bb| val += bf16ToF32(bb[h]) else if (b2_f32) |bf| val += bf[h];
                out_row[h] = if (add_residual != 0) (out_row[h] + val) else val;
            }
        }
    } else return -5;
    return 0;
}
