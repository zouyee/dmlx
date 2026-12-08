//! Fused requant of MLX affine 4-bit weights (group size 64) to per-row int8
//! for the ANE FFN program: `w ~= q * s / 128`. With `rotate`, each 512-column
//! block is multiplied by the transposed signed Hadamard the program applies to
//! its intermediate activations (weight of a down projection).

// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

const std = @import("std");
const c = @import("mlx").c;
const ops = @import("mlx").ops;
const Array = @import("mlx").array.Array;
const EagerContext = ops.EagerContext;

pub const block: i32 = 512;
const group_size: i32 = 64;
const threads: i32 = 256;

const source =
    \\    uint row = threadgroup_position_in_grid.x;
    \\    uint tid = thread_position_in_threadgroup.x;
    \\    threadgroup float blk[512];
    \\    threadgroup float red[256];
    \\    const device uint32_t* wr = wq + (size_t)row * WQ_STRIDE;
    \\    const size_t sbase = (size_t)row * SB_STRIDE;
    \\    constexpr uint nb = (uint)COLS / 512u;
    \\    float vals[2 * nb];
    \\    float peak = 0.0f;
    \\    for (uint b = 0; b < nb; ++b) {
    \\        for (uint j = 0; j < 2; ++j) {
    \\            uint k = tid + 256u * j;
    \\            uint col = (uint)COL_OFF + b * 512u + k;
    \\            uint nib = (wr[col >> 3] >> ((col & 7u) * 4u)) & 0xFu;
    \\            float w = float(scales[sbase + (col >> 6)]) * float(nib) + float(biases[sbase + (col >> 6)]);
    \\            if (ROTATE) blk[k] = w;
    \\            else vals[2 * b + j] = w;
    \\        }
    \\        if (ROTATE) {
    \\            threadgroup_barrier(mem_flags::mem_threadgroup);
    \\            for (uint h = 1; h < 512; h <<= 1) {
    \\                uint lo = (tid / h) * 2u * h + (tid % h);
    \\                float a = blk[lo];
    \\                float d = blk[lo + h];
    \\                blk[lo] = a + d;
    \\                blk[lo + h] = a - d;
    \\                threadgroup_barrier(mem_flags::mem_threadgroup);
    \\            }
    \\            for (uint j = 0; j < 2; ++j) {
    \\                uint k = tid + 256u * j;
    \\                vals[2 * b + j] = blk[k] * ((((k * 17u + 3u) & 1u) != 0u) ? -1.0f : 1.0f) * 0.044194173824159216f;
    \\            }
    \\            threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        }
    \\        peak = max(peak, max(fabs(vals[2 * b]), fabs(vals[2 * b + 1])));
    \\    }
    \\    red[tid] = peak;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint s = 128; s > 0; s >>= 1) {
    \\        if (tid < s) red[tid] = max(red[tid], red[tid + s]);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    peak = max(red[0], 1e-30f);
    \\    const float inv = 127.0f / peak;
    \\    device int8_t* qr = q + (size_t)row * COLS;
    \\    for (uint b = 0; b < nb; ++b) {
    \\        for (uint j = 0; j < 2; ++j) {
    \\            qr[b * 512u + tid + 256u * j] = (int8_t)clamp(rint(vals[2 * b + j] * inv), -127.0f, 127.0f);
    \\        }
    \\    }
    \\    if (tid == 0) s[row] = half(peak * (128.0f / 127.0f));
;

var kernel: ?c.c.mlx_fast_metal_kernel = null;

fn getKernel() !c.c.mlx_fast_metal_kernel {
    if (kernel) |k| return k;
    const in_vec = c.c.mlx_vector_string_new();
    defer _ = c.c.mlx_vector_string_free(in_vec);
    for ([_][*:0]const u8{ "wq", "scales", "biases" }) |nm| try c.check(c.c.mlx_vector_string_append_value(in_vec, nm));
    const out_vec = c.c.mlx_vector_string_new();
    defer _ = c.c.mlx_vector_string_free(out_vec);
    for ([_][*:0]const u8{ "q", "s" }) |nm| try c.check(c.c.mlx_vector_string_append_value(out_vec, nm));
    kernel = c.c.mlx_fast_metal_kernel_new("dmlx_ane_requant", in_vec, out_vec, source, "", true, false);
    return kernel.?;
}

pub const Requant = struct {
    q: Array, // [rows, cols] int8
    s: Array, // [rows] float16

    pub fn deinit(self: Requant) void {
        self.q.deinit();
        self.s.deinit();
    }
};

/// Requantize columns [col_off, col_off + cols) of every row. `cols` and
/// `col_off` must be multiples of 512.
pub fn requant(ctx: EagerContext, wq: Array, scales: Array, biases: Array, col_off: i32, cols: i32, rotate: bool) !Requant {
    const rows: i32 = wq.shape()[0];
    if (@mod(cols, block) != 0 or @mod(col_off, block) != 0 or cols <= 0) return error.InvalidRequantColumns;
    if ((col_off + cols) * 4 > wq.shape()[1] * 32) return error.InvalidRequantColumns;
    if (scales.shape()[1] * group_size < col_off + cols) return error.InvalidRequantColumns;
    const k = try getKernel();
    const cfg = c.c.mlx_fast_metal_kernel_config_new();
    defer c.c.mlx_fast_metal_kernel_config_free(cfg);
    try c.check(c.c.mlx_fast_metal_kernel_config_set_grid(cfg, threads * rows, 1, 1));
    try c.check(c.c.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads, 1, 1));
    try c.check(c.c.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "WQ_STRIDE", wq.shape()[1]));
    try c.check(c.c.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SB_STRIDE", scales.shape()[1]));
    try c.check(c.c.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "COL_OFF", col_off));
    try c.check(c.c.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "COLS", cols));
    try c.check(c.c.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "ROTATE", rotate));
    try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ rows, cols }, 2, c.c.MLX_INT8));
    try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{rows}, 1, c.c.MLX_FLOAT16));
    const in_vec = c.c.mlx_vector_array_new();
    defer _ = c.c.mlx_vector_array_free(in_vec);
    for ([_]Array{ wq, scales, biases }) |a| try c.check(c.c.mlx_vector_array_append_value(in_vec, a.inner));
    var out_vec = c.c.mlx_vector_array_new();
    defer _ = c.c.mlx_vector_array_free(out_vec);
    try c.check(c.c.mlx_fast_metal_kernel_apply(&out_vec, k, in_vec, cfg, ctx.stream.inner));
    var qh = c.c.mlx_array_new();
    try c.check(c.c.mlx_vector_array_get(&qh, out_vec, 0));
    var sh = c.c.mlx_array_new();
    try c.check(c.c.mlx_vector_array_get(&sh, out_vec, 1));
    return .{ .q = Array.fromHandle(qh), .s = Array.fromHandle(sh) };
}

fn hadamardSign(o: usize) f32 {
    return if (((o * 17 + 3) & 1) != 0) -1.0 else 1.0;
}

fn checkAgainstReference(rows: i32, total: i32, col_off: i32, cols: i32, rotate: bool) !void {
    const quantize_mod = @import("mlx").quantize;
    const random = @import("mlx").random;
    const allocator = std.testing.allocator;
    const ctx = EagerContext.initWithStream(allocator, .{ .inner = c.c.mlx_default_gpu_stream_new() });
    const w = try random.normal(ctx, &[_]i32{ rows, total }, .bfloat16, 0.0, 0.02, null);
    defer w.deinit();
    const qw = try quantize_mod.quantize(ctx, w, .{ .bits = 4, .group_size = 64, .mode = .affine });
    defer qw.deinit(allocator);
    const out = try requant(ctx, qw.data, qw.scales, qw.biases, col_off, cols, rotate);
    defer out.deinit();
    try out.q.eval();
    try out.s.eval();
    const dq = try quantize_mod.dequantize(ctx, qw);
    defer dq.deinit();
    const dq32 = try ops.astype(ctx, dq, .float32);
    defer dq32.deinit();
    try dq32.eval();
    const ref_w = try dq32.dataSlice(f32);
    const q32 = try ops.astype(ctx, out.q, .float32);
    defer q32.deinit();
    const s32 = try ops.astype(ctx, out.s, .float32);
    defer s32.deinit();
    try q32.eval();
    try s32.eval();
    const got_q = try q32.dataSlice(f32);
    const got_s = try s32.dataSlice(f32);
    const ucols: usize = @intCast(cols);
    const row_buf = try allocator.alloc(f32, ucols);
    defer allocator.free(row_buf);
    var max_diff: i32 = 0;
    for (0..@intCast(rows)) |r| {
        const src = ref_w[r * @as(usize, @intCast(total)) + @as(usize, @intCast(col_off)) ..][0..ucols];
        if (rotate) {
            var b: usize = 0;
            while (b < ucols) : (b += 512) {
                for (0..512) |o| {
                    var acc: f64 = 0;
                    for (0..512) |j| {
                        const h: f64 = if (@popCount(o & j) & 1 == 1) -1.0 else 1.0;
                        acc += h * src[b + j];
                    }
                    row_buf[b + o] = @floatCast(acc * hadamardSign(o) / @sqrt(512.0));
                }
            }
        } else @memcpy(row_buf, src);
        var peak: f32 = 1e-30;
        for (row_buf) |v| peak = @max(peak, @abs(v));
        const scale_ref = peak * 128.0 / 127.0;
        const scale_got: f32 = got_s[r];
        // Scale is quantized to FP16 (~9.8e-4 ULP) after 512-pt Walsh-Hadamard accumulation.
        try std.testing.expectApproxEqRel(scale_ref, scale_got, 3e-3);
        for (row_buf, 0..) |v, i| {
            const ref_q: i32 = @intFromFloat(std.math.clamp(@round(v * 127.0 / peak), -127.0, 127.0));
            const d: i32 = @intCast(@abs(ref_q - @as(i32, @intFromFloat(got_q[r * ucols + i]))));
            max_diff = @max(max_diff, d);
        }
    }
    try std.testing.expect(max_diff <= 1);
}

test "ane requant matches reference for gate rows" {
    c.initErrorHandler();
    try checkAgainstReference(8, 5120, 0, 5120, false);
}

test "ane requant matches reference for rotated down columns with offset" {
    c.initErrorHandler();
    try checkAgainstReference(4, 2048, 512, 1024, true);
}
