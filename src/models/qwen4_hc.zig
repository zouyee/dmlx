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

    pub fn combine(self: *const HyperConnection, ctx: EagerContext, h: Array, branch: Array, inject: Array) !Array {
        const sh = h.shape();
        const b = sh[0];
        const s = sh[1];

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
