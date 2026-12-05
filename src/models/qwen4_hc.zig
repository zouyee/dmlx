//! Qwen4 Hyper-Connections (`GatedResidual`) and quantized linear helper.
//!
//! Matches mlx_lm/models/qwen4_exp/layers.py:54-57, 685-715 bit-for-bit:
//!   normed = rms_norm_per_group(h, group=hidden_size, weight=None) * hc_norm
//!   down   = W_down @ normed                          // [B, S, 260] (or [B, S, 256] for mixer)
//!   low    = silu(down[..., :lowrank] / hc_count)
//!   gate   = sigmoid(W_up @ low).reshape(B, S, hc_count, hidden_size)
//!   mixed  = mean(gate * normed.reshape(B, S, hc_count, hidden_size), axis=2)
//!   inject = 2 * sigmoid(down[..., lowrank:] / hc_count)   // when has_inject
//!   combine(h, branch, inject) = h + (branch[..., None, :] * inject[..., None]).reshape(B, S, hc*H)
const std = @import("std");
const c = @import("mlx").c;
const array_mod = @import("mlx").array;
const ops = @import("mlx").ops;
const fast_mod = @import("mlx").fast;
const activations = @import("mlx").activations;
const quantize_mod = @import("mlx").quantize;
const reduce_mod = @import("mlx").reduce;
const verify_qmm = @import("verify_qmm.zig");
const qmm_v8 = @import("qwen38_qmm_v8.zig");

const Array = array_mod.Array;
const EagerContext = ops.EagerContext;

pub const QuantLinear = struct {
    weight: Array,
    scales: ?Array = null,
    biases: ?Array = null,
    group_size: i32 = 64,
    bits: i32 = 4,

    pub fn deinit(self: *QuantLinear) void {
        self.weight.deinit();
        if (self.scales) |*s| s.deinit();
        if (self.biases) |*b| b.deinit();
    }

    pub fn apply(self: *const QuantLinear, ctx: EagerContext, x: Array) !Array {
        if (self.scales == null) {
            var wt = try ops.transpose(ctx, self.weight);
            defer wt.deinit();
            return ops.matmul(ctx, x, wt);
        }
        const qw = quantize_mod.QuantizedWeight{
            .data = self.weight,
            .scales = self.scales.?,
            .biases = self.biases.?,
            .config = .{
                .bits = @intCast(self.bits),
                .group_size = self.group_size,
                .mode = .affine,
            },
            .original_shape = &.{},
        };
        if (verify_qmm.isArmed()) {
            if (try verify_qmm.maybeQmm(ctx, x, qw)) |y| return y;
        }
        if (self.bits == 4 and self.group_size == 64 and x.ndim() == 3 and x.shape()[1] >= 64) {
            if (try qmm_v8.apply(ctx, x, self.weight, self.scales.?, self.biases.?)) |y| return y;
        }
        return quantize_mod.quantizedMatmul(ctx, x, qw, true);
    }

    pub fn gather(self: *const QuantLinear, ctx: EagerContext, x: Array, indices: Array, sorted: bool) !Array {
        const null_array: c.c.mlx_array = .{ .ctx = null };
        const opt_group: c.c.mlx_optional_int = .{ .value = self.group_size, .has_value = true };
        const opt_bits: c.c.mlx_optional_int = .{ .value = self.bits, .has_value = true };
        var res = c.c.mlx_array_new();
        if (@typeInfo(@TypeOf(c.c.mlx_gather_qmm)).@"fn".params.len == 14) {
            try c.check(c.c.mlx_gather_qmm(
                &res,
                x.inner,
                self.weight.inner,
                self.scales.?.inner,
                if (self.biases) |b| b.inner else null_array,
                null_array,
                indices.inner,
                true,
                opt_group,
                opt_bits,
                quantize_mod.QuantMode.affine.toCStr(),
                null_array,
                sorted,
                ctx.stream.inner,
            ));
        } else {
            try c.check(c.c.mlx_gather_qmm(
                &res,
                x.inner,
                self.weight.inner,
                self.scales.?.inner,
                if (self.biases) |b| b.inner else null_array,
                null_array,
                indices.inner,
                true,
                opt_group,
                opt_bits,
                quantize_mod.QuantMode.affine.toCStr(),
                sorted,
                ctx.stream.inner,
            ));
        }
        return Array{ .inner = res };
    }
};

// ---------------------------------------------------------------------------
// Fused Metal kernels for HyperConnection (called 81x per token!)
// ---------------------------------------------------------------------------
const hc_rmsnorm_src =
    \\    const uint tid = thread_position_in_threadgroup.x;
    \\    const uint grp = threadgroup_position_in_grid.y;
    \\    const uint s = threadgroup_position_in_grid.z;
    \\    const uint base = (s * 4 + grp) * 2048;
    \\    const uint wbase = grp * 2048;
    \\    float sum_sq = 0.0f;
    \\    float vals[8];
    \\    for (uint i = 0; i < 8; ++i) {
    \\        uint idx = tid + i * 256;
    \\        float v = float(h[base + idx]);
    \\        vals[i] = v;
    \\        sum_sq += v * v;
    \\    }
    \\    sum_sq = metal::simd_sum(sum_sq);
    \\    threadgroup float shared[8];
    \\    if ((tid & 31) == 0) shared[tid >> 5] = sum_sq;
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    if (tid < 32) {
    \\        float v = (tid < 8) ? shared[tid] : 0.0f;
    \\        v = metal::simd_sum(v);
    \\        if (tid == 0) shared[0] = metal::rsqrt(v / 2048.0f + 1e-6f);
    \\    }
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    float inv_rms = shared[0];
    \\    for (uint i = 0; i < 8; ++i) {
    \\        uint idx = tid + i * 256;
    \\        bfloat16_t n = bfloat16_t(vals[i] * inv_rms);
    \\        out[base + idx] = bfloat16_t(float(n) * float(w[wbase + idx]));
    \\    }
    \\
;

const hc_down_act_src =
    \\    const uint col = thread_position_in_grid.x;
    \\    const uint s = thread_position_in_grid.y;
    \\    if (col < 260) {
    \\        float x = float(down_all[s * 288 + col]);
    \\        float xs = float(bfloat16_t(x * 0.25f));
    \\        if (col < 256) {
    \\            act_low[s * 256 + col] = bfloat16_t(xs / (1.0f + metal::exp(-xs)));
    \\        } else {
    \\            float sig = float(bfloat16_t(1.0f / (1.0f + metal::exp(-xs))));
    \\            inj[s * 4 + (col - 256)] = bfloat16_t(sig * 2.0f);
    \\        }
    \\    }
    \\
;

const hc_gate_mix_src =
    \\    const uint d = thread_position_in_grid.x;
    \\    const uint s = thread_position_in_grid.y;
    \\    float acc = 0.0f;
    \\    for (uint c = 0; c < 4; ++c) {
    \\        uint idx = (s * 4 + c) * 2048 + d;
    \\        bfloat16_t g = bfloat16_t(1.0f / (1.0f + metal::exp(-float(up_out[idx]))));
    \\        acc += float(bfloat16_t(float(g) * float(normed[idx])));
    \\    }
    \\    mixed[s * 2048 + d] = bfloat16_t(acc * 0.25f);
    \\
;

const hc_combine_src =
    \\    const uint d = thread_position_in_grid.x;
    \\    const uint s = thread_position_in_grid.y;
    \\    float br = float(branch[s * 2048 + d]);
    \\    for (uint c = 0; c < 4; ++c) {
    \\        uint idx = (s * 4 + c) * 2048 + d;
    \\        bfloat16_t sc = bfloat16_t(br * float(inj[s * 4 + c]));
    \\        h_out[idx] = bfloat16_t(float(h[idx]) + float(sc));
    \\    }
    \\
;

const hc_combine_rmsnorm_src =
    \\    const uint tid = thread_position_in_threadgroup.x;
    \\    const uint grp = threadgroup_position_in_grid.y;
    \\    const uint s = threadgroup_position_in_grid.z;
    \\    const uint base = (s * 4 + grp) * 2048;
    \\    const uint wbase = grp * 2048;
    \\    const float inj_c = float(inj[s * 4 + grp]);
    \\    float sum_sq = 0.0f;
    \\    float vals[8];
    \\    for (uint i = 0; i < 8; ++i) {
    \\        uint idx = tid + i * 256;
    \\        bfloat16_t sc = bfloat16_t(float(branch[s * 2048 + idx]) * inj_c);
    \\        bfloat16_t ho = bfloat16_t(float(h[base + idx]) + float(sc));
    \\        h_out[base + idx] = ho;
    \\        float v = float(ho);
    \\        vals[i] = v;
    \\        sum_sq += v * v;
    \\    }
    \\    sum_sq = metal::simd_sum(sum_sq);
    \\    threadgroup float shared[8];
    \\    if ((tid & 31) == 0) shared[tid >> 5] = sum_sq;
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    if (tid < 32) {
    \\        float v = (tid < 8) ? shared[tid] : 0.0f;
    \\        v = metal::simd_sum(v);
    \\        if (tid == 0) shared[0] = metal::rsqrt(v / 2048.0f + 1e-6f);
    \\    }
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    float inv_rms = shared[0];
    \\    for (uint i = 0; i < 8; ++i) {
    \\        uint idx = tid + i * 256;
    \\        bfloat16_t n = bfloat16_t(vals[i] * inv_rms);
    \\        normed_out[base + idx] = bfloat16_t(float(n) * float(w[wbase + idx]));
    \\    }
    \\
;

const HcKernels = struct {
    rmsnorm: c.c.mlx_fast_metal_kernel,
    down_act: c.c.mlx_fast_metal_kernel,
    gate_mix: c.c.mlx_fast_metal_kernel,
    combine: c.c.mlx_fast_metal_kernel,
    combine_rmsnorm: c.c.mlx_fast_metal_kernel,
};

var hc_kernels: ?HcKernels = null;
var hc_kernels_broken: bool = false;

fn buildKernel(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, src: [*:0]const u8) !c.c.mlx_fast_metal_kernel {
    const in_vec = c.c.mlx_vector_string_new();
    defer _ = c.c.mlx_vector_string_free(in_vec);
    for (ins) |nm| try c.check(c.c.mlx_vector_string_append_value(in_vec, nm));
    const out_vec = c.c.mlx_vector_string_new();
    defer _ = c.c.mlx_vector_string_free(out_vec);
    for (outs) |nm| try c.check(c.c.mlx_vector_string_append_value(out_vec, nm));
    return c.c.mlx_fast_metal_kernel_new(name, in_vec, out_vec, src, "", true, false);
}

fn getHcKernels() ?HcKernels {
    if (hc_kernels_broken) return null;
    if (hc_kernels) |k| return k;
    const k1 = buildKernel("qwen4_hc_rmsnorm", &.{ "h", "w" }, &.{"out"}, hc_rmsnorm_src) catch {
        hc_kernels_broken = true;
        return null;
    };
    const k2 = buildKernel("qwen4_hc_down_act", &.{"down_all"}, &.{ "act_low", "inj" }, hc_down_act_src) catch {
        hc_kernels_broken = true;
        return null;
    };
    const k3 = buildKernel("qwen4_hc_gate_mix", &.{ "up_out", "normed" }, &.{"mixed"}, hc_gate_mix_src) catch {
        hc_kernels_broken = true;
        return null;
    };
    const k4 = buildKernel("qwen4_hc_combine", &.{ "h", "branch", "inj" }, &.{"h_out"}, hc_combine_src) catch {
        hc_kernels_broken = true;
        return null;
    };
    const k5 = buildKernel("qwen4_hc_combine_rmsnorm", &.{ "h", "branch", "inj", "w" }, &.{ "h_out", "normed_out" }, hc_combine_rmsnorm_src) catch {
        hc_kernels_broken = true;
        return null;
    };
    hc_kernels = .{ .rmsnorm = k1, .down_act = k2, .gate_mix = k3, .combine = k4, .combine_rmsnorm = k5 };
    return hc_kernels.?;
}

fn applyMetal1(ctx: EagerContext, kernel: c.c.mlx_fast_metal_kernel, ins: []const Array, out_shape: []const i32, gx: i32, gy: i32, gz: i32, tx: i32, ty: i32, tz: i32) !Array {
    const cfg = c.c.mlx_fast_metal_kernel_config_new();
    defer c.c.mlx_fast_metal_kernel_config_free(cfg);
    try c.check(c.c.mlx_fast_metal_kernel_config_set_grid(cfg, gx, gy, gz));
    try c.check(c.c.mlx_fast_metal_kernel_config_set_thread_group(cfg, tx, ty, tz));
    try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, out_shape.ptr, out_shape.len, c.c.MLX_BFLOAT16));
    const in_vec = c.c.mlx_vector_array_new();
    defer _ = c.c.mlx_vector_array_free(in_vec);
    for (ins) |inp| try c.check(c.c.mlx_vector_array_append_value(in_vec, inp.inner));
    var out_vec = c.c.mlx_vector_array_new();
    defer _ = c.c.mlx_vector_array_free(out_vec);
    try c.check(c.c.mlx_fast_metal_kernel_apply(&out_vec, kernel, in_vec, cfg, ctx.stream.inner));
    var h0 = c.c.mlx_array_new();
    try c.check(c.c.mlx_vector_array_get(&h0, out_vec, 0));
    return Array.fromHandle(h0);
}

fn applyMetal2(ctx: EagerContext, kernel: c.c.mlx_fast_metal_kernel, ins: []const Array, sh0: []const i32, sh1: []const i32, gx: i32, gy: i32, gz: i32, tx: i32, ty: i32, tz: i32) ![2]Array {
    const cfg = c.c.mlx_fast_metal_kernel_config_new();
    defer c.c.mlx_fast_metal_kernel_config_free(cfg);
    try c.check(c.c.mlx_fast_metal_kernel_config_set_grid(cfg, gx, gy, gz));
    try c.check(c.c.mlx_fast_metal_kernel_config_set_thread_group(cfg, tx, ty, tz));
    try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh0.ptr, sh0.len, c.c.MLX_BFLOAT16));
    try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh1.ptr, sh1.len, c.c.MLX_BFLOAT16));
    const in_vec = c.c.mlx_vector_array_new();
    defer _ = c.c.mlx_vector_array_free(in_vec);
    for (ins) |inp| try c.check(c.c.mlx_vector_array_append_value(in_vec, inp.inner));
    var out_vec = c.c.mlx_vector_array_new();
    defer _ = c.c.mlx_vector_array_free(out_vec);
    try c.check(c.c.mlx_fast_metal_kernel_apply(&out_vec, kernel, in_vec, cfg, ctx.stream.inner));
    var h0 = c.c.mlx_array_new();
    try c.check(c.c.mlx_vector_array_get(&h0, out_vec, 0));
    errdefer _ = c.c.mlx_array_free(h0);
    var h1 = c.c.mlx_array_new();
    try c.check(c.c.mlx_vector_array_get(&h1, out_vec, 1));
    return .{ Array.fromHandle(h0), Array.fromHandle(h1) };
}

/// Grouped RMSNorm without weight, followed by elementwise multiply with `weight`
/// (already 1+w folded in the Qwen4-35B-A3B-4bit checkpoint).
/// `x`: `[B, S, num_groups * group_size]`, `weight`: `[num_groups * group_size]`.
pub fn groupedRmsNorm(
    ctx: EagerContext,
    x: Array,
    weight: Array,
    num_groups: i32,
    group_size: i32,
    eps: f32,
) !Array {
    const sh = x.shape();
    const b = sh[0];
    const s = sh[1];
    if (b == 1 and num_groups == 4 and group_size == 2048 and x.dtype() == .bfloat16) {
        if (getHcKernels()) |ks| {
            return applyMetal1(ctx, ks.rmsnorm, &.{ x, weight }, &.{ 1, s, 8192 }, 256, 4, s, 256, 1, 1);
        }
    }
    const width = num_groups * group_size;

    var x_g = try ops.reshape(ctx, x, &[_]i32{ b, s, num_groups, group_size });
    defer x_g.deinit();

    const no_weight = Array{ .inner = .{ .ctx = null } };
    var n_g = try fast_mod.rmsNorm(ctx, x_g, no_weight, eps);
    defer n_g.deinit();

    var n_flat = try ops.reshape(ctx, n_g, &[_]i32{ b, s, width });
    defer n_flat.deinit();

    return ops.multiply(ctx, n_flat, weight);
}

pub const MixOutput = struct {
    mixed: Array, // [B, S, hidden_size]
    inject: ?Array, // [B, S, hc_count] when has_inject

    pub fn deinit(self: *MixOutput) void {
        self.mixed.deinit();
        if (self.inject) |*inj| inj.deinit();
    }
};

pub const HyperConnection = struct {
    hc_norm: Array, // [hc_count * hidden_size]
    down: QuantLinear, // [hc_lowrank + (hc_count if has_inject else 0), hc_count * hidden_size]
    up: QuantLinear, // [hc_count * hidden_size, hc_lowrank]
    hc_count: i32,
    hc_lowrank: i32,
    hidden_size: i32,
    rms_norm_eps: f32,
    has_inject: bool,

    pub fn deinit(self: *HyperConnection) void {
        self.hc_norm.deinit();
        self.down.deinit();
        self.up.deinit();
    }

    pub fn forward(self: *const HyperConnection, ctx: EagerContext, h: Array) !MixOutput {
        const sh = h.shape();
        const b = sh[0];
        const s = sh[1];

        // Fast fused Metal path for Qwen4-35B-A3B bf16 (B=1, hc_count=4, H=2048, lowrank=256)
        if (b == 1 and self.hc_count == 4 and self.hidden_size == 2048 and self.hc_lowrank == 256 and h.dtype() == .bfloat16) {
            if (getHcKernels()) |ks| {
                var normed = try applyMetal1(ctx, ks.rmsnorm, &.{ h, self.hc_norm }, &.{ 1, s, 8192 }, 256, 4, s, 256, 1, 1);
                defer normed.deinit();

                var down_all = try self.down.apply(ctx, normed);
                defer down_all.deinit();

                if (self.has_inject) {
                    const pair = try applyMetal2(ctx, ks.down_act, &.{down_all}, &.{ 1, s, 256 }, &.{ 1, s, 4 }, 288, s, 1, 288, 1, 1);
                    var act_low = pair[0];
                    defer act_low.deinit();
                    var inj = pair[1];
                    errdefer inj.deinit();

                    var up_out = try self.up.apply(ctx, act_low);
                    defer up_out.deinit();

                    const mixed = try applyMetal1(ctx, ks.gate_mix, &.{ up_out, normed }, &.{ 1, s, 2048 }, 2048, s, 1, 256, 1, 1);
                    return .{ .mixed = mixed, .inject = inj };
                } else {
                    const inv_hc_val: f32 = 0.25;
                    var inv_hc = try ops.scalarF32(ctx, inv_hc_val);
                    defer inv_hc.deinit();
                    var inv_hc_t = try ops.astype(ctx, inv_hc, down_all.dtype());
                    defer inv_hc_t.deinit();
                    var scaled_low = try ops.multiply(ctx, down_all, inv_hc_t);
                    defer scaled_low.deinit();
                    var act_low = try activations.silu(ctx, scaled_low);
                    defer act_low.deinit();
                    var up_out = try self.up.apply(ctx, act_low);
                    defer up_out.deinit();
                    const mixed = try applyMetal1(ctx, ks.gate_mix, &.{ up_out, normed }, &.{ 1, s, 2048 }, 2048, s, 1, 256, 1, 1);
                    return .{ .mixed = mixed, .inject = null };
                }
            }
        }

        var normed = try groupedRmsNorm(ctx, h, self.hc_norm, self.hc_count, self.hidden_size, self.rms_norm_eps);
        defer normed.deinit();

        var down_all = try self.down.apply(ctx, normed);
        defer down_all.deinit();

        const inv_hc_val: f32 = 1.0 / @as(f32, @floatFromInt(self.hc_count));
        var inv_hc = try ops.scalarF32(ctx, inv_hc_val);
        defer inv_hc.deinit();
        var inv_hc_t = try ops.astype(ctx, inv_hc, down_all.dtype());
        defer inv_hc_t.deinit();

        var down_low = if (self.has_inject)
            try ops.slice(ctx, down_all, &[_]i32{ 0, 0, 0 }, &[_]i32{ b, s, self.hc_lowrank }, &[_]i32{ 1, 1, 1 })
        else
            try ops.copy(ctx, down_all);
        defer down_low.deinit();

        var scaled_low = try ops.multiply(ctx, down_low, inv_hc_t);
        defer scaled_low.deinit();

        var act_low = try activations.silu(ctx, scaled_low);
        defer act_low.deinit();

        var up_out = try self.up.apply(ctx, act_low);
        defer up_out.deinit();

        var gate_flat = try ops.sigmoid(ctx, up_out);
        defer gate_flat.deinit();

        var gate_streams = try ops.reshape(ctx, gate_flat, &[_]i32{ b, s, self.hc_count, self.hidden_size });
        defer gate_streams.deinit();

        var normed_streams = try ops.reshape(ctx, normed, &[_]i32{ b, s, self.hc_count, self.hidden_size });
        defer normed_streams.deinit();

        var weighted = try ops.multiply(ctx, gate_streams, normed_streams);
        defer weighted.deinit();

        const mixed = try reduce_mod.meanAxis(ctx, weighted, 2, false);
        errdefer {
            var m = mixed;
            m.deinit();
        }

        if (!self.has_inject) {
            return .{ .mixed = mixed, .inject = null };
        }

        var down_inj = try ops.slice(
            ctx,
            down_all,
            &[_]i32{ 0, 0, self.hc_lowrank },
            &[_]i32{ b, s, self.hc_lowrank + self.hc_count },
            &[_]i32{ 1, 1, 1 },
        );
        defer down_inj.deinit();

        var scaled_inj = try ops.multiply(ctx, down_inj, inv_hc_t);
        defer scaled_inj.deinit();

        var sig_inj = try ops.sigmoid(ctx, scaled_inj);
        defer sig_inj.deinit();

        var two_f = try ops.scalarF32(ctx, 2.0);
        defer two_f.deinit();
        var two_t = try ops.astype(ctx, two_f, sig_inj.dtype());
        defer two_t.deinit();

        const inj = try ops.multiply(ctx, sig_inj, two_t);
        return .{ .mixed = mixed, .inject = inj };
    }

    /// Runs `forward` given pre-computed `normed` (`[1, S, 8192]` bf16) from `combineAndNorm`.
    pub fn forwardFromNormed(self: *const HyperConnection, ctx: EagerContext, normed: Array) !MixOutput {
        const s = normed.shape()[1];
        const ks = getHcKernels().?;
        var down_all = try self.down.apply(ctx, normed);
        defer down_all.deinit();

        if (self.has_inject) {
            const pair = try applyMetal2(ctx, ks.down_act, &.{down_all}, &.{ 1, s, 256 }, &.{ 1, s, 4 }, 288, s, 1, 288, 1, 1);
            var act_low = pair[0];
            defer act_low.deinit();
            var inj = pair[1];
            errdefer inj.deinit();

            var up_out = try self.up.apply(ctx, act_low);
            defer up_out.deinit();

            const mixed = try applyMetal1(ctx, ks.gate_mix, &.{ up_out, normed }, &.{ 1, s, 2048 }, 2048, s, 1, 256, 1, 1);
            return .{ .mixed = mixed, .inject = inj };
        } else {
            var inv_hc = try ops.scalarF32(ctx, 0.25);
            defer inv_hc.deinit();
            var inv_hc_t = try ops.astype(ctx, inv_hc, down_all.dtype());
            defer inv_hc_t.deinit();
            var scaled_low = try ops.multiply(ctx, down_all, inv_hc_t);
            defer scaled_low.deinit();
            var act_low = try activations.silu(ctx, scaled_low);
            defer act_low.deinit();
            var up_out = try self.up.apply(ctx, act_low);
            defer up_out.deinit();
            const mixed = try applyMetal1(ctx, ks.gate_mix, &.{ up_out, normed }, &.{ 1, s, 2048 }, 2048, s, 1, 256, 1, 1);
            return .{ .mixed = mixed, .inject = null };
        }
    }

    /// Fused `combine(h, branch, inject)` + next HyperConnection's `groupedRmsNorm(h_out, next_w)`.
    pub fn combineAndNorm(self: *const HyperConnection, ctx: EagerContext, h: Array, branch: Array, inject: Array, next_w: Array) ![2]Array {
        const s = h.shape()[1];
        if (h.shape()[0] == 1 and self.hc_count == 4 and self.hidden_size == 2048 and h.dtype() == .bfloat16) {
            if (getHcKernels()) |ks| {
                return applyMetal2(ctx, ks.combine_rmsnorm, &.{ h, branch, inject, next_w }, &.{ 1, s, 8192 }, &.{ 1, s, 8192 }, 256, 4, s, 256, 1, 1);
            }
        }
        var h_out = try self.combine(ctx, h, branch, inject);
        errdefer h_out.deinit();
        const normed = try groupedRmsNorm(ctx, h_out, next_w, self.hc_count, self.hidden_size, self.rms_norm_eps);
        return .{ h_out, normed };
    }

    pub fn combine(self: *const HyperConnection, ctx: EagerContext, h: Array, branch: Array, inject: Array) !Array {
        const sh = h.shape();
        const b = sh[0];
        const s = sh[1];

        if (b == 1 and self.hc_count == 4 and self.hidden_size == 2048 and h.dtype() == .bfloat16) {
            if (getHcKernels()) |ks| {
                return applyMetal1(ctx, ks.combine, &.{ h, branch, inject }, &.{ 1, s, 8192 }, 2048, s, 1, 256, 1, 1);
            }
        }

        var br_exp = try ops.reshape(ctx, branch, &[_]i32{ b, s, 1, self.hidden_size });
        defer br_exp.deinit();

        var inj_exp = try ops.reshape(ctx, inject, &[_]i32{ b, s, self.hc_count, 1 });
        defer inj_exp.deinit();

        var scaled = try ops.multiply(ctx, br_exp, inj_exp);
        defer scaled.deinit();

        var delta = try ops.reshape(ctx, scaled, &[_]i32{ b, s, self.hc_count * self.hidden_size });
        defer delta.deinit();

        return ops.add(ctx, h, delta);
    }
};
