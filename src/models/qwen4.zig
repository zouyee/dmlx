//! Qwen4 MoE (`qwen4_moe`) native Zig/MLX eager text backbone (P1).
//!
//! Architecture:
//!   - 4-stream Hyper-Connections (`qwen4_hc.zig`), bf16 residual `[1, S, 8192]`
//!   - Layer 1 (0-based) PLE n-gram embedding via out-of-GPU `pread` (`qwen4_ple.zig`)
//!   - 3:1 hybrid layers: 30 GatedDeltaNet (sigmoid output gate, `rsqrt(sum(x^2)+1e-6)`
//!     L2-norm, 16 k-heads / 32 v-heads) + 10 Full Attention (16:2 GQA, head_dim=256,
//!     per-head sigmoid output gate, partial RoPE 64/256 theta=1e7, QSA indexer cache)
//!   - 256-expert top-8 softmax MoE (sorted `gather_qmm`) + sigmoid-gated shared expert
//!   - Final `hyper_connection_mixer` (no final RMSNorm) -> untied 4-bit `lm_head`
const std = @import("std");
const c = @import("mlx").c;
const array_mod = @import("mlx").array;
const ops = @import("mlx").ops;
const shape_mod = @import("mlx").shape;
const fast_mod = @import("mlx").fast;
const math_mod = @import("mlx").math;
const reduce_mod = @import("mlx").reduce;
const sort_mod = @import("mlx").sort;
const activations = @import("mlx").activations;
const quantize_mod = @import("mlx").quantize;
const eval_mod = @import("mlx").eval;
const safetensors_reader = @import("mlx").safetensors_reader;

const loader = @import("qwen4_loader.zig");
const hc_mod = @import("qwen4_hc.zig");
const ple_mod = @import("qwen4_ple.zig");
const qsa_mod = @import("qwen4_qsa.zig");
const qwen38_mrope = @import("qwen38_mrope.zig");

const Array = array_mod.Array;
const EagerContext = ops.EagerContext;
const QuantLinear = hc_mod.QuantLinear;
const HyperConnection = hc_mod.HyperConnection;
const PleLayer = ple_mod.PleLayer;
const PleState = ple_mod.PleState;
const PleTableStore = ple_mod.PleTableStore;
const Qwen4Config = loader.Qwen4Config;

// ---------------------------------------------------------------------------
// Weight loading helpers (selective from TensorIndex, skipping vision & PLE tables)
// ---------------------------------------------------------------------------

fn loadRequired(index: *safetensors_reader.TensorIndex, name: []const u8) !Array {
    return index.loadTensor(name) catch |err| {
        std.log.err("[qwen4] missing tensor: {s} ({})", .{ name, err });
        return err;
    };
}

fn loadQuantLinear(
    index: *safetensors_reader.TensorIndex,
    prefix: []const u8,
    group_size: i32,
    bits: i32,
) !QuantLinear {
    var w_buf: [256]u8 = undefined;
    var s_buf: [256]u8 = undefined;
    var b_buf: [256]u8 = undefined;

    const w_name = try std.fmt.bufPrint(&w_buf, "{s}.weight", .{prefix});
    const s_name = try std.fmt.bufPrint(&s_buf, "{s}.scales", .{prefix});
    const b_name = try std.fmt.bufPrint(&b_buf, "{s}.biases", .{prefix});

    var weight = try loadRequired(index, w_name);
    errdefer weight.deinit();

    if (index.contains(s_name)) {
        var scales = try loadRequired(index, s_name);
        errdefer scales.deinit();
        var biases = try loadRequired(index, b_name);
        errdefer biases.deinit();
        return .{
            .weight = weight,
            .scales = scales,
            .biases = biases,
            .group_size = group_size,
            .bits = bits,
        };
    }
    return .{
        .weight = weight,
        .scales = null,
        .biases = null,
        .group_size = group_size,
        .bits = bits,
    };
}

fn loadHyperConnection(
    index: *safetensors_reader.TensorIndex,
    prefix: []const u8,
    cfg: *const Qwen4Config,
    has_inject: bool,
) !HyperConnection {
    var norm_buf: [256]u8 = undefined;
    var down_buf: [256]u8 = undefined;
    var up_buf: [256]u8 = undefined;

    const norm_name = try std.fmt.bufPrint(&norm_buf, "{s}.hc_norm.weight", .{prefix});
    const down_name = try std.fmt.bufPrint(&down_buf, "{s}.input_mix_weight_down", .{prefix});
    const up_name = try std.fmt.bufPrint(&up_buf, "{s}.input_mix_weight_up", .{prefix});

    var hc_norm = try loadRequired(index, norm_name);
    errdefer hc_norm.deinit();
    var down = try loadQuantLinear(index, down_name, @intCast(cfg.quant_group_size), @intCast(cfg.quant_bits_default));
    errdefer down.deinit();
    var up = try loadQuantLinear(index, up_name, @intCast(cfg.quant_group_size), @intCast(cfg.quant_bits_default));
    errdefer up.deinit();

    const expected_down_rows: i32 = @intCast(cfg.hc_lowrank + (if (has_inject) cfg.hc_count else 0));
    if (down.weight.shape()[0] != expected_down_rows) {
        std.log.err("[qwen4] {s} down rows={} expected={}", .{ prefix, down.weight.shape()[0], expected_down_rows });
        return error.InvalidWeightShape;
    }

    return .{
        .hc_norm = hc_norm,
        .down = down,
        .up = up,
        .hc_count = @intCast(cfg.hc_count),
        .hc_lowrank = @intCast(cfg.hc_lowrank),
        .hidden_size = @intCast(cfg.hidden_size),
        .rms_norm_eps = cfg.rms_norm_eps,
        .has_inject = has_inject,
    };
}

// ---------------------------------------------------------------------------
// GatedDeltaNet (Linear Attention, 30 layers)
// ---------------------------------------------------------------------------

pub const GdnState = struct {
    conv_state: ?Array = null, // [1, 3, 8192] bf16
    ssm_state: ?Array = null, // [1, 32, 128, 128] f32

    pub fn deinit(self: *GdnState) void {
        if (self.conv_state) |*cs| cs.deinit();
        if (self.ssm_state) |*ss| ss.deinit();
        self.conv_state = null;
        self.ssm_state = null;
    }
};

fn l2NormLast(ctx: EagerContext, x_f32: Array, eps: f32) !Array {
    // Exact Qwen4 formula: x * rsqrt(sum(x^2, axis=-1, keepdims=true) + eps)
    var sq = try ops.multiply(ctx, x_f32, x_f32);
    defer sq.deinit();
    var ss = try reduce_mod.sumAxis(ctx, sq, -1, true);
    defer ss.deinit();
    var eps_arr = try ops.scalarF32(ctx, eps);
    defer eps_arr.deinit();
    var ss_eps = try ops.add(ctx, ss, eps_arr);
    defer ss_eps.deinit();
    var inv = try math_mod.rsqrt(ctx, ss_eps);
    defer inv.deinit();
    return ops.multiply(ctx, x_f32, inv);
}

fn softplusF32(ctx: EagerContext, x: Array) !Array {
    // Numerically stable softplus(x) = max(x, 0) + log1p(exp(-abs(x)))
    var zero = try ops.scalarF32(ctx, 0.0);
    defer zero.deinit();
    var pos = try math_mod.maximum(ctx, x, zero);
    defer pos.deinit();
    var abs_x = try ops.abs(ctx, x);
    defer abs_x.deinit();
    var neg_abs = try ops.negative(ctx, abs_x);
    defer neg_abs.deinit();
    var exp_neg = try ops.exp(ctx, neg_abs);
    defer exp_neg.deinit();
    var one = try ops.scalarF32(ctx, 1.0);
    defer one.deinit();
    var one_plus = try ops.add(ctx, one, exp_neg);
    defer one_plus.deinit();
    var lp = try ops.log(ctx, one_plus);
    defer lp.deinit();
    return ops.add(ctx, pos, lp);
}

pub const Qwen4LinearAttn = struct {
    in_proj_qkv: QuantLinear,
    in_proj_z: QuantLinear,
    in_proj_a: QuantLinear,
    in_proj_b: QuantLinear,
    conv_taps: [4]Array, // [1, 1, qkv_dim] bf16
    conv_w_f32: Array, // [4, qkv_dim] f32 for fused Metal conv1d
    neg_exp_a_log: Array, // [1, 1, Hv] f32 = -exp(A_log.f32)
    dt_bias: Array, // [1, 1, Hv] f32
    norm_w: Array, // [Dv] bf16 (stored as-is, NOT 1+w)
    out_proj: QuantLinear,
    hk: i32,
    hv: i32,
    dk: i32,
    dv: i32,
    qkv_dim: i32,
    rms_norm_eps: f32,
    sigmoid_gate: bool,

    pub fn deinit(self: *Qwen4LinearAttn) void {
        self.in_proj_qkv.deinit();
        self.in_proj_z.deinit();
        self.in_proj_a.deinit();
        self.in_proj_b.deinit();
        for (&self.conv_taps) |*t| t.deinit();
        self.conv_w_f32.deinit();
        self.neg_exp_a_log.deinit();
        self.dt_bias.deinit();
        self.norm_w.deinit();
        self.out_proj.deinit();
    }

    pub fn load(ctx: EagerContext, index: *safetensors_reader.TensorIndex, layer_idx: u32, cfg: *const Qwen4Config) !Qwen4LinearAttn {
        const gs: i32 = @intCast(cfg.quant_group_size);
        const bits: i32 = @intCast(cfg.quant_bits_default);
        const hk: i32 = @intCast(cfg.linear_num_key_heads);
        const hv: i32 = @intCast(cfg.linear_num_value_heads);
        const dk: i32 = @intCast(cfg.linear_key_head_dim);
        const dv: i32 = @intCast(cfg.linear_value_head_dim);
        const qkv_dim = hk * dk * 2 + hv * dv;

        var buf: [256]u8 = undefined;
        var in_qkv = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.linear_attn.in_proj_qkv", .{layer_idx}), gs, bits);
        errdefer in_qkv.deinit();
        var in_z = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.linear_attn.in_proj_z", .{layer_idx}), gs, bits);
        errdefer in_z.deinit();
        var in_a = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.linear_attn.in_proj_a", .{layer_idx}), gs, bits);
        errdefer in_a.deinit();
        var in_b = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.linear_attn.in_proj_b", .{layer_idx}), gs, bits);
        errdefer in_b.deinit();
        var out_proj = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.linear_attn.out_proj", .{layer_idx}), gs, bits);
        errdefer out_proj.deinit();

        var conv_w = try loadRequired(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.linear_attn.conv1d.weight", .{layer_idx}));
        defer conv_w.deinit();
        var conv_taps = try PleLayer.sliceConvTaps(ctx, conv_w, qkv_dim);
        errdefer for (&conv_taps) |*t| t.deinit();

        // Pre-stack conv_taps [4, qkv_dim] f32 for fused Metal conv1d
        var tap_rows: [4]Array = undefined;
        var built_tr: usize = 0;
        defer for (tap_rows[0..built_tr]) |*r| r.deinit();
        for (0..4) |j| {
            var r_f32 = try ops.astype(ctx, conv_taps[j], .float32);
            defer r_f32.deinit();
            tap_rows[j] = try ops.reshape(ctx, r_f32, &[_]i32{ 1, qkv_dim });
            built_tr += 1;
        }
        var conv_w_f32 = try shape_mod.concatenateAxis(ctx, &tap_rows, 0);
        errdefer conv_w_f32.deinit();

        var a_log = try loadRequired(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.linear_attn.A_log", .{layer_idx}));
        defer a_log.deinit();
        var a_log_f32 = try ops.astype(ctx, a_log, .float32);
        defer a_log_f32.deinit();
        var exp_a = try ops.exp(ctx, a_log_f32);
        defer exp_a.deinit();
        var neg_exp_a = try ops.negative(ctx, exp_a);
        defer neg_exp_a.deinit();
        var neg_exp_a_3d = try ops.reshape(ctx, neg_exp_a, &[_]i32{ 1, 1, hv });
        errdefer neg_exp_a_3d.deinit();

        var dt_b = try loadRequired(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.linear_attn.dt_bias", .{layer_idx}));
        defer dt_b.deinit();
        var dt_b_f32 = try ops.astype(ctx, dt_b, .float32);
        defer dt_b_f32.deinit();
        var dt_b_3d = try ops.reshape(ctx, dt_b_f32, &[_]i32{ 1, 1, hv });
        errdefer dt_b_3d.deinit();

        const norm_w = try loadRequired(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.linear_attn.norm.weight", .{layer_idx}));

        return .{
            .in_proj_qkv = in_qkv,
            .in_proj_z = in_z,
            .in_proj_a = in_a,
            .in_proj_b = in_b,
            .conv_taps = conv_taps,
            .conv_w_f32 = conv_w_f32,
            .neg_exp_a_log = neg_exp_a_3d,
            .dt_bias = dt_b_3d,
            .norm_w = norm_w,
            .out_proj = out_proj,
            .hk = hk,
            .hv = hv,
            .dk = dk,
            .dv = dv,
            .qkv_dim = qkv_dim,
            .rms_norm_eps = cfg.rms_norm_eps,
            .sigmoid_gate = cfg.gdn_sigmoid_gate,
        };
    }

    pub fn forward(self: *const Qwen4LinearAttn, allocator: std.mem.Allocator, ctx: EagerContext, x: Array, state: *GdnState) !Array {
        const sh = x.shape();
        const s: i32 = sh[1];
        const s_usize: usize = @intCast(s);
        const dt = x.dtype();

        var qkv_raw = try self.in_proj_qkv.apply(ctx, x);
        defer qkv_raw.deinit();

        // Fast fused Metal GDN path (replaces ~55 eager ops with 5 fused kernels!)
        if (self.hk == 16 and self.hv == 32 and self.dk == 128 and self.dv == 128 and self.sigmoid_gate and dt == .bfloat16) {
            if (getQwen4GdnFtKernels()) |ft| {
                var s_arr = try Array.fromData(allocator, i32, &[_]i32{s}, &[_]i32{1});
                defer s_arr.deinit();

                var prev_conv = if (state.conv_state) |cs|
                    try ops.copy(ctx, cs)
                else
                    try Array.zeros(allocator, &[_]i32{ 1, 3, self.qkv_dim }, dt);
                defer prev_conv.deinit();

                // 1. Fused conv1d + silu + new_conv_state
                var qkv_silu: Array = undefined;
                var new_conv: Array = undefined;
                {
                    const cfg = c.c.mlx_fast_metal_kernel_config_new();
                    defer c.c.mlx_fast_metal_kernel_config_free(cfg);
                    try c.check(c.c.mlx_fast_metal_kernel_config_set_grid(cfg, 8192, s, 1));
                    try c.check(c.c.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
                    try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ 1, s, 8192 }, 3, c.c.MLX_BFLOAT16));
                    try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ 1, 3, 8192 }, 3, c.c.MLX_BFLOAT16));
                    const in_v = c.c.mlx_vector_array_new();
                    defer _ = c.c.mlx_vector_array_free(in_v);
                    for ([_]Array{ prev_conv, qkv_raw, self.conv_w_f32, s_arr }) |inp|
                        try c.check(c.c.mlx_vector_array_append_value(in_v, inp.inner));
                    var out_v = c.c.mlx_vector_array_new();
                    defer _ = c.c.mlx_vector_array_free(out_v);
                    try c.check(c.c.mlx_fast_metal_kernel_apply(&out_v, ft.conv_silu, in_v, cfg, ctx.stream.inner));
                    var h0 = c.c.mlx_array_new();
                    try c.check(c.c.mlx_vector_array_get(&h0, out_v, 0));
                    errdefer _ = c.c.mlx_array_free(h0);
                    var h1 = c.c.mlx_array_new();
                    try c.check(c.c.mlx_vector_array_get(&h1, out_v, 1));
                    qkv_silu = Array.fromHandle(h0);
                    new_conv = Array.fromHandle(h1);
                }
                defer qkv_silu.deinit();
                if (state.conv_state) |*old| old.deinit();
                state.conv_state = new_conv;

                // 2. Fused normalize_qk + v_f32 split
                var q_norm: Array = undefined;
                var k_norm: Array = undefined;
                var v_f32: Array = undefined;
                {
                    const cfg = c.c.mlx_fast_metal_kernel_config_new();
                    defer c.c.mlx_fast_metal_kernel_config_free(cfg);
                    try c.check(c.c.mlx_fast_metal_kernel_config_set_grid(cfg, 128, 32, s));
                    try c.check(c.c.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
                    try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ 1, s, 16, 128 }, 4, c.c.MLX_FLOAT32));
                    try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ 1, s, 16, 128 }, 4, c.c.MLX_FLOAT32));
                    try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ 1, s, 32, 128 }, 4, c.c.MLX_FLOAT32));
                    const in_v = c.c.mlx_vector_array_new();
                    defer _ = c.c.mlx_vector_array_free(in_v);
                    try c.check(c.c.mlx_vector_array_append_value(in_v, qkv_silu.inner));
                    var out_v = c.c.mlx_vector_array_new();
                    defer _ = c.c.mlx_vector_array_free(out_v);
                    try c.check(c.c.mlx_fast_metal_kernel_apply(&out_v, ft.norm_qk_split, in_v, cfg, ctx.stream.inner));
                    var h0 = c.c.mlx_array_new();
                    try c.check(c.c.mlx_vector_array_get(&h0, out_v, 0));
                    errdefer _ = c.c.mlx_array_free(h0);
                    var h1 = c.c.mlx_array_new();
                    try c.check(c.c.mlx_vector_array_get(&h1, out_v, 1));
                    errdefer _ = c.c.mlx_array_free(h1);
                    var h2 = c.c.mlx_array_new();
                    try c.check(c.c.mlx_vector_array_get(&h2, out_v, 2));
                    q_norm = Array.fromHandle(h0);
                    k_norm = Array.fromHandle(h1);
                    v_f32 = Array.fromHandle(h2);
                }
                defer q_norm.deinit();
                defer k_norm.deinit();
                defer v_f32.deinit();

                // 3. Fused gates (g + beta)
                var a_raw = try self.in_proj_a.apply(ctx, x);
                defer a_raw.deinit();
                var b_raw = try self.in_proj_b.apply(ctx, x);
                defer b_raw.deinit();
                var g: Array = undefined;
                var beta: Array = undefined;
                {
                    const cfg = c.c.mlx_fast_metal_kernel_config_new();
                    defer c.c.mlx_fast_metal_kernel_config_free(cfg);
                    try c.check(c.c.mlx_fast_metal_kernel_config_set_grid(cfg, 32, s, 1));
                    try c.check(c.c.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
                    try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ 1, s, 32 }, 3, c.c.MLX_FLOAT32));
                    try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ 1, s, 32 }, 3, c.c.MLX_FLOAT32));
                    const in_v = c.c.mlx_vector_array_new();
                    defer _ = c.c.mlx_vector_array_free(in_v);
                    for ([_]Array{ a_raw, b_raw, self.neg_exp_a_log, self.dt_bias }) |inp|
                        try c.check(c.c.mlx_vector_array_append_value(in_v, inp.inner));
                    var out_v = c.c.mlx_vector_array_new();
                    defer _ = c.c.mlx_vector_array_free(out_v);
                    try c.check(c.c.mlx_fast_metal_kernel_apply(&out_v, ft.gates, in_v, cfg, ctx.stream.inner));
                    var h0 = c.c.mlx_array_new();
                    try c.check(c.c.mlx_vector_array_get(&h0, out_v, 0));
                    errdefer _ = c.c.mlx_array_free(h0);
                    var h1 = c.c.mlx_array_new();
                    try c.check(c.c.mlx_vector_array_get(&h1, out_v, 1));
                    g = Array.fromHandle(h0);
                    beta = Array.fromHandle(h1);
                }
                defer g.deinit();
                defer beta.deinit();

                // 4. Fused wide simdgroup-per-row delta-rule scan
                var ssm = if (state.ssm_state) |ss|
                    try ops.copy(ctx, ss)
                else
                    try Array.zeros(allocator, &[_]i32{ 1, self.hv, self.dv, self.dk }, .float32);
                errdefer ssm.deinit();

                const wide = (try runQwen4GdnWide(allocator, ctx, q_norm, k_norm, v_f32, g, beta, ssm, s)) orelse return error.MlxError;
                ssm.deinit();
                if (state.ssm_state) |*old| old.deinit();
                state.ssm_state = wide.s_out;
                var y_f32 = wide.y;
                defer y_f32.deinit();

                // 5. Fused output gated RMSNorm (rms_norm(y) * sigmoid(z))
                var z_raw = try self.in_proj_z.apply(ctx, x);
                defer z_raw.deinit();
                var flat: Array = undefined;
                {
                    const cfg = c.c.mlx_fast_metal_kernel_config_new();
                    defer c.c.mlx_fast_metal_kernel_config_free(cfg);
                    try c.check(c.c.mlx_fast_metal_kernel_config_set_grid(cfg, 128, 32, s));
                    try c.check(c.c.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
                    try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ 1, s, 4096 }, 3, c.c.MLX_BFLOAT16));
                    const in_v = c.c.mlx_vector_array_new();
                    defer _ = c.c.mlx_vector_array_free(in_v);
                    for ([_]Array{ y_f32, z_raw, self.norm_w }) |inp|
                        try c.check(c.c.mlx_vector_array_append_value(in_v, inp.inner));
                    var out_v = c.c.mlx_vector_array_new();
                    defer _ = c.c.mlx_vector_array_free(out_v);
                    try c.check(c.c.mlx_fast_metal_kernel_apply(&out_v, ft.out_gate, in_v, cfg, ctx.stream.inner));
                    var h0 = c.c.mlx_array_new();
                    try c.check(c.c.mlx_vector_array_get(&h0, out_v, 0));
                    flat = Array.fromHandle(h0);
                }
                defer flat.deinit();
                return self.out_proj.apply(ctx, flat);
            }
        }

        // Depthwise causal conv K=4, dilation=1 via 4 slices
        var prev_conv = if (state.conv_state) |cs|
            try ops.copy(ctx, cs)
        else
            try Array.zeros(allocator, &[_]i32{ 1, 3, self.qkv_dim }, dt);
        defer prev_conv.deinit();

        var full = try shape_mod.concatenateAxis(ctx, &[_]Array{ prev_conv, qkv_raw }, 1);
        defer full.deinit();

        const new_conv_state = try ops.slice(ctx, full, &[_]i32{ 0, s, 0 }, &[_]i32{ 1, s + 3, self.qkv_dim }, &[_]i32{ 1, 1, 1 });
        if (state.conv_state) |*old| old.deinit();
        state.conv_state = new_conv_state;

        // Accumulate 4 conv taps in fp32 (matching Metal conv1d), then cast to dt.
        var conv_acc: ?Array = null;
        errdefer if (conv_acc) |*a| a.deinit();
        for (0..4) |j| {
            const off: i32 = @intCast(j);
            var sl = try ops.slice(ctx, full, &[_]i32{ 0, off, 0 }, &[_]i32{ 1, off + s, self.qkv_dim }, &[_]i32{ 1, 1, 1 });
            defer sl.deinit();
            var sl_f32 = try ops.astype(ctx, sl, .float32);
            defer sl_f32.deinit();
            var tap_f32 = try ops.astype(ctx, self.conv_taps[j], .float32);
            defer tap_f32.deinit();
            var term = try ops.multiply(ctx, sl_f32, tap_f32);
            if (conv_acc) |*prev| {
                const next = try ops.add(ctx, prev.*, term);
                prev.deinit();
                term.deinit();
                conv_acc = next;
            } else {
                conv_acc = term;
            }
        }
        var conv_pre_f32 = conv_acc.?;
        defer conv_pre_f32.deinit();
        var conv_pre = try ops.astype(ctx, conv_pre_f32, dt);
        defer conv_pre.deinit();
        var qkv = try activations.silu(ctx, conv_pre);
        defer qkv.deinit();

        const key_dim = self.hk * self.dk;
        var q_sl = try ops.slice(ctx, qkv, &[_]i32{ 0, 0, 0 }, &[_]i32{ 1, s, key_dim }, &[_]i32{ 1, 1, 1 });
        defer q_sl.deinit();
        var k_sl = try ops.slice(ctx, qkv, &[_]i32{ 0, 0, key_dim }, &[_]i32{ 1, s, key_dim * 2 }, &[_]i32{ 1, 1, 1 });
        defer k_sl.deinit();
        var v_sl = try ops.slice(ctx, qkv, &[_]i32{ 0, 0, key_dim * 2 }, &[_]i32{ 1, s, self.qkv_dim }, &[_]i32{ 1, 1, 1 });
        defer v_sl.deinit();

        var q_4 = try ops.reshape(ctx, q_sl, &[_]i32{ 1, s, self.hk, self.dk });
        defer q_4.deinit();
        var k_4 = try ops.reshape(ctx, k_sl, &[_]i32{ 1, s, self.hk, self.dk });
        defer k_4.deinit();
        var v_4 = try ops.reshape(ctx, v_sl, &[_]i32{ 1, s, self.hv, self.dv });
        defer v_4.deinit();

        // Exact mlx-lm `normalize_qk`: rms_norm(q, None, eps / D) * (1/D) in bf16,
        // rms_norm(k, None, eps / D) * (1/sqrt(D)) in bf16.
        const no_weight = Array{ .inner = .{ .ctx = null } };
        const inv_d: f32 = 1.0 / @as(f32, @floatFromInt(self.dk));
        const inv_sqrt_d: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.dk)));
        const rms_eps: f32 = self.rms_norm_eps * inv_d;

        var q_rn = try fast_mod.rmsNorm(ctx, q_4, no_weight, rms_eps);
        defer q_rn.deinit();
        var q_sc_f = try ops.scalarF32(ctx, inv_d);
        defer q_sc_f.deinit();
        var q_sc = try ops.astype(ctx, q_sc_f, dt);
        defer q_sc.deinit();
        var q_norm_bf16 = try ops.multiply(ctx, q_rn, q_sc);
        defer q_norm_bf16.deinit();

        var k_rn = try fast_mod.rmsNorm(ctx, k_4, no_weight, rms_eps);
        defer k_rn.deinit();
        var k_sc_f = try ops.scalarF32(ctx, inv_sqrt_d);
        defer k_sc_f.deinit();
        var k_sc = try ops.astype(ctx, k_sc_f, dt);
        defer k_sc.deinit();
        var k_norm_bf16 = try ops.multiply(ctx, k_rn, k_sc);
        defer k_norm_bf16.deinit();

        var q_norm = try ops.astype(ctx, q_norm_bf16, .float32);
        defer q_norm.deinit();
        var k_norm = try ops.astype(ctx, k_norm_bf16, .float32);
        defer k_norm.deinit();
        var v_f32 = try ops.astype(ctx, v_4, .float32);
        defer v_f32.deinit();

        // Gates: beta = sigmoid(b) in dt -> f32; g = exp(-exp(A_log.f32) * softplus(a + dt_bias))
        var b_raw = try self.in_proj_b.apply(ctx, x);
        defer b_raw.deinit();
        var beta_dt = try ops.sigmoid(ctx, b_raw);
        defer beta_dt.deinit();
        var beta = try ops.astype(ctx, beta_dt, .float32);
        defer beta.deinit();

        var a_raw = try self.in_proj_a.apply(ctx, x);
        defer a_raw.deinit();
        var a_f32 = try ops.astype(ctx, a_raw, .float32);
        defer a_f32.deinit();
        var a_plus = try ops.add(ctx, a_f32, self.dt_bias);
        defer a_plus.deinit();
        var sp = try softplusF32(ctx, a_plus);
        defer sp.deinit();
        var g_log = try ops.multiply(ctx, self.neg_exp_a_log, sp);
        defer g_log.deinit();
        var g = try ops.exp(ctx, g_log); // [1, S, Hv] f32
        defer g.deinit();

        // Delta-rule recurrence in fp32: state [1, Hv, Dv, Dk]
        var ssm = if (state.ssm_state) |ss|
            try ops.copy(ctx, ss)
        else
            try Array.zeros(allocator, &[_]i32{ 1, self.hv, self.dv, self.dk }, .float32);
        errdefer ssm.deinit();

        var y_f32: Array = undefined;
        if (self.hk == 16 and self.hv == 32 and self.dk == 128 and self.dv == 128) {
            if (try runQwen4GdnWide(allocator, ctx, q_norm, k_norm, v_f32, g, beta, ssm, s)) |wide| {
                ssm.deinit();
                if (state.ssm_state) |*old| old.deinit();
                state.ssm_state = wide.s_out;
                y_f32 = wide.y;
            } else {
                // Fallback to eager path if kernel unavailable
                const reps = @divExact(self.hv, self.hk);
                var q_rep = if (reps > 1) try shape_mod.repeatAxis(ctx, q_norm, reps, 2) else try ops.copy(ctx, q_norm);
                defer q_rep.deinit();
                var k_rep = if (reps > 1) try shape_mod.repeatAxis(ctx, k_norm, reps, 2) else try ops.copy(ctx, k_norm);
                defer k_rep.deinit();

                const ys = try allocator.alloc(Array, s_usize);
                var built_y: usize = 0;
                defer {
                    for (ys[0..built_y]) |*y_i| y_i.deinit();
                    allocator.free(ys);
                }

                for (0..s_usize) |t_u| {
                    const ti: i32 = @intCast(t_u);
                    var qt = try ops.slice(ctx, q_rep, &[_]i32{ 0, ti, 0, 0 }, &[_]i32{ 1, ti + 1, self.hv, self.dk }, &[_]i32{ 1, 1, 1, 1 });
                    defer qt.deinit();
                    var kt = try ops.slice(ctx, k_rep, &[_]i32{ 0, ti, 0, 0 }, &[_]i32{ 1, ti + 1, self.hv, self.dk }, &[_]i32{ 1, 1, 1, 1 });
                    defer kt.deinit();
                    var vt = try ops.slice(ctx, v_f32, &[_]i32{ 0, ti, 0, 0 }, &[_]i32{ 1, ti + 1, self.hv, self.dv }, &[_]i32{ 1, 1, 1, 1 });
                    defer vt.deinit();
                    var gt = try ops.slice(ctx, g, &[_]i32{ 0, ti, 0 }, &[_]i32{ 1, ti + 1, self.hv }, &[_]i32{ 1, 1, 1 });
                    defer gt.deinit();
                    var bt = try ops.slice(ctx, beta, &[_]i32{ 0, ti, 0 }, &[_]i32{ 1, ti + 1, self.hv }, &[_]i32{ 1, 1, 1 });
                    defer bt.deinit();

                    var gt4 = try ops.reshape(ctx, gt, &[_]i32{ 1, self.hv, 1, 1 });
                    defer gt4.deinit();
                    const decayed = try ops.multiply(ctx, ssm, gt4);
                    ssm.deinit();
                    ssm = decayed;

                    var kt4 = try ops.reshape(ctx, kt, &[_]i32{ 1, self.hv, 1, self.dk });
                    defer kt4.deinit();
                    var sk = try ops.multiply(ctx, ssm, kt4);
                    defer sk.deinit();
                    var kv_mem = try reduce_mod.sumAxis(ctx, sk, -1, false);
                    defer kv_mem.deinit();

                    var vt3 = try ops.reshape(ctx, vt, &[_]i32{ 1, self.hv, self.dv });
                    defer vt3.deinit();
                    var diff = try ops.subtract(ctx, vt3, kv_mem);
                    defer diff.deinit();
                    var bt3 = try ops.reshape(ctx, bt, &[_]i32{ 1, self.hv, 1 });
                    defer bt3.deinit();
                    var delta = try ops.multiply(ctx, diff, bt3);
                    defer delta.deinit();

                    var delta4 = try ops.reshape(ctx, delta, &[_]i32{ 1, self.hv, self.dv, 1 });
                    defer delta4.deinit();
                    var upd = try ops.multiply(ctx, delta4, kt4);
                    defer upd.deinit();
                    const ssm_next = try ops.add(ctx, ssm, upd);
                    ssm.deinit();
                    ssm = ssm_next;

                    var qt4 = try ops.reshape(ctx, qt, &[_]i32{ 1, self.hv, 1, self.dk });
                    defer qt4.deinit();
                    var sq = try ops.multiply(ctx, ssm, qt4);
                    defer sq.deinit();
                    var yt3 = try reduce_mod.sumAxis(ctx, sq, -1, false);
                    defer yt3.deinit();
                    ys[t_u] = try ops.reshape(ctx, yt3, &[_]i32{ 1, 1, self.hv, self.dv });
                    built_y += 1;
                }
                if (state.ssm_state) |*old| old.deinit();
                state.ssm_state = ssm;
                y_f32 = if (s_usize == 1)
                    try ops.copy(ctx, ys[0])
                else
                    try shape_mod.concatenateAxis(ctx, ys, 1);
            }
        } else {
            return error.UnsupportedGdnShape;
        }
        defer y_f32.deinit();

        // Output gated RMSNorm: rms_norm(y, norm_w, eps) * sigmoid(z) (or silu)
        var y_dt = try ops.astype(ctx, y_f32, dt);
        defer y_dt.deinit();
        var y_norm = try fast_mod.rmsNorm(ctx, y_dt, self.norm_w, self.rms_norm_eps);
        defer y_norm.deinit();
        var y_norm_f32 = try ops.astype(ctx, y_norm, .float32);
        defer y_norm_f32.deinit();

        var z_raw = try self.in_proj_z.apply(ctx, x);
        defer z_raw.deinit();
        var z_4 = try ops.reshape(ctx, z_raw, &[_]i32{ 1, s, self.hv, self.dv });
        defer z_4.deinit();
        var z_f32 = try ops.astype(ctx, z_4, .float32);
        defer z_f32.deinit();
        var z_gate = if (self.sigmoid_gate)
            try ops.sigmoid(ctx, z_f32)
        else
            try activations.silu(ctx, z_f32);
        defer z_gate.deinit();

        var gated_f32 = try ops.multiply(ctx, y_norm_f32, z_gate);
        defer gated_f32.deinit();
        var gated_dt = try ops.astype(ctx, gated_f32, dt);
        defer gated_dt.deinit();
        var flat = try ops.reshape(ctx, gated_dt, &[_]i32{ 1, s, self.hv * self.dv });
        defer flat.deinit();

        return self.out_proj.apply(ctx, flat);
    }
};

const qwen4_gdn_conv_silu_src =
    \\    const uint ch = thread_position_in_grid.x;
    \\    const uint t = thread_position_in_grid.y;
    \\    const uint S = (uint)s_len[0];
    \\    float acc = 0.0f;
    \\    for (uint j = 0; j < 4; ++j) {
    \\        uint idx = t + j;
    \\        float x = (idx < 3) ? float(prev_conv[idx * 8192 + ch]) : float(qkv_raw[(idx - 3) * 8192 + ch]);
    \\        acc += x * conv_w[j * 8192 + ch];
    \\    }
    \\    float xf = float(bfloat16_t(acc));
    \\    qkv_silu[t * 8192 + ch] = bfloat16_t(xf / (1.0f + metal::exp(-xf)));
    \\    if (t == S - 1) {
    \\        for (uint r = 0; r < 3; ++r) {
    \\            uint idx = S + r;
    \\            new_conv[r * 8192 + ch] = (idx < 3) ? prev_conv[idx * 8192 + ch] : qkv_raw[(idx - 3) * 8192 + ch];
    \\        }
    \\    }
    \\
;

const qwen4_gdn_norm_qk_split_src =
    \\    const uint d = thread_position_in_threadgroup.x;
    \\    const uint h = threadgroup_position_in_grid.y;
    \\    const uint t = threadgroup_position_in_grid.z;
    \\    v_out[(t * 32 + h) * 128 + d] = float(qkv_silu[t * 8192 + 4096 + h * 128 + d]);
    \\    uint src_off = (h < 16) ? (t * 8192 + h * 128 + d) : (t * 8192 + 2048 + (h - 16) * 128 + d);
    \\    float val = float(qkv_silu[src_off]);
    \\    float ssq = metal::simd_sum(val * val);
    \\    threadgroup float shared[4];
    \\    if ((d & 31) == 0) shared[d >> 5] = ssq;
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    if (d < 32) {
    \\        float v = (d < 4) ? shared[d] : 0.0f;
    \\        v = metal::simd_sum(v);
    \\        if (d == 0) shared[0] = metal::rsqrt(v / 128.0f + (1e-6f / 128.0f));
    \\    }
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    bfloat16_t rn = bfloat16_t(val * shared[0]);
    \\    if (h < 16) {
    \\        bfloat16_t sc = bfloat16_t(1.0f / 128.0f);
    \\        q_out[(t * 16 + h) * 128 + d] = float(bfloat16_t(float(rn) * float(sc)));
    \\    } else {
    \\        bfloat16_t sc = bfloat16_t(0.0883883476f);
    \\        k_out[(t * 16 + (h - 16)) * 128 + d] = float(bfloat16_t(float(rn) * float(sc)));
    \\    }
    \\
;

const qwen4_gdn_gates_src =
    \\    const uint h = thread_position_in_grid.x;
    \\    const uint t = thread_position_in_grid.y;
    \\    const uint idx = t * 32 + h;
    \\    bfloat16_t b_sig = bfloat16_t(1.0f / (1.0f + metal::exp(-float(b_raw[idx]))));
    \\    beta_out[idx] = float(b_sig);
    \\    float ap = float(a_raw[idx]) + dt_bias[h];
    \\    float sp = (ap > 20.0f) ? ap : metal::log(1.0f + metal::exp(ap));
    \\    g_out[idx] = metal::exp(neg_exp_a[h] * sp);
    \\
;

const qwen4_gdn_out_gate_src =
    \\    const uint d = thread_position_in_threadgroup.x;
    \\    const uint h = threadgroup_position_in_grid.y;
    \\    const uint t = threadgroup_position_in_grid.z;
    \\    const uint idx = (t * 32 + h) * 128 + d;
    \\    float yf = float(bfloat16_t(y_f32[idx]));
    \\    float ssq = metal::simd_sum(yf * yf);
    \\    threadgroup float shared[4];
    \\    if ((d & 31) == 0) shared[d >> 5] = ssq;
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    if (d < 32) {
    \\        float v = (d < 4) ? shared[d] : 0.0f;
    \\        v = metal::simd_sum(v);
    \\        if (d == 0) shared[0] = metal::rsqrt(v / 128.0f + 1e-6f);
    \\    }
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    float yn = float(bfloat16_t(float(bfloat16_t(yf * shared[0])) * float(norm_w[d])));
    \\    float zf = float(z_raw[idx]);
    \\    float zg = 1.0f / (1.0f + metal::exp(-zf));
    \\    out[idx] = bfloat16_t(yn * zg);
    \\
;

const GdnFrontTailKernels = struct {
    conv_silu: c.c.mlx_fast_metal_kernel,
    norm_qk_split: c.c.mlx_fast_metal_kernel,
    gates: c.c.mlx_fast_metal_kernel,
    out_gate: c.c.mlx_fast_metal_kernel,
};

var qwen4_gdn_ft_kernels: ?GdnFrontTailKernels = null;
var qwen4_gdn_ft_broken: bool = false;

fn buildMlxKernel(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, src: [*:0]const u8) !c.c.mlx_fast_metal_kernel {
    const in_vec = c.c.mlx_vector_string_new();
    defer _ = c.c.mlx_vector_string_free(in_vec);
    for (ins) |nm| try c.check(c.c.mlx_vector_string_append_value(in_vec, nm));
    const out_vec = c.c.mlx_vector_string_new();
    defer _ = c.c.mlx_vector_string_free(out_vec);
    for (outs) |nm| try c.check(c.c.mlx_vector_string_append_value(out_vec, nm));
    return c.c.mlx_fast_metal_kernel_new(name, in_vec, out_vec, src, "", true, false);
}

fn getQwen4GdnFtKernels() ?GdnFrontTailKernels {
    if (qwen4_gdn_ft_broken) return null;
    if (qwen4_gdn_ft_kernels) |k| return k;
    const k1 = buildMlxKernel("qwen4_gdn_conv_silu", &.{ "prev_conv", "qkv_raw", "conv_w", "s_len" }, &.{ "qkv_silu", "new_conv" }, qwen4_gdn_conv_silu_src) catch {
        qwen4_gdn_ft_broken = true;
        return null;
    };
    const k2 = buildMlxKernel("qwen4_gdn_norm_qk_split", &.{"qkv_silu"}, &.{ "q_out", "k_out", "v_out" }, qwen4_gdn_norm_qk_split_src) catch {
        qwen4_gdn_ft_broken = true;
        return null;
    };
    const k3 = buildMlxKernel("qwen4_gdn_gates", &.{ "a_raw", "b_raw", "neg_exp_a", "dt_bias" }, &.{ "g_out", "beta_out" }, qwen4_gdn_gates_src) catch {
        qwen4_gdn_ft_broken = true;
        return null;
    };
    const k4 = buildMlxKernel("qwen4_gdn_out_gate", &.{ "y_f32", "z_raw", "norm_w" }, &.{"out"}, qwen4_gdn_out_gate_src) catch {
        qwen4_gdn_ft_broken = true;
        return null;
    };
    qwen4_gdn_ft_kernels = .{ .conv_silu = k1, .norm_qk_split = k2, .gates = k3, .out_gate = k4 };
    return qwen4_gdn_ft_kernels.?;
}

// ---------------------------------------------------------------------------
// Fused wide simdgroup-per-row Metal GDN delta-rule scan kernel
// ---------------------------------------------------------------------------
// Grid: (32, 128, 32) = (lane, dv, h); threadgroup: (32, 4, 1).
// Each lane owns 1 float4 (= 4 of D=128) in a single register across all S
// timesteps (S=1 decode, S=8 verify, S=256 prefill), reading/writing the 2 MB
// SSM state ONCE per call and eliminating repeatAxis on q/k (hk = h >> 1).
const qwen4_gdn_wide_src =
    \\    const uint lane = thread_position_in_grid.x;
    \\    const uint dv = thread_position_in_grid.y;
    \\    const uint h = thread_position_in_grid.z;
    \\    const uint hk = h >> 1;
    \\    const uint S = (uint)s_len[0];
    \\    const device metal::float4* srow_in = (const device metal::float4*)(s_in + (h * 128 + dv) * 128);
    \\    device metal::float4* srow_out = (device metal::float4*)(s_out + (h * 128 + dv) * 128);
    \\    metal::float4 s = srow_in[lane];
    \\    for (uint t = 0; t < S; ++t) {
    \\        const device metal::float4* k4 = (const device metal::float4*)(k + (t * 16 + hk) * 128);
    \\        const device metal::float4* q4 = (const device metal::float4*)(q + (t * 16 + hk) * 128);
    \\        const float gh = g[t * 32 + h];
    \\        const float bh = beta[t * 32 + h];
    \\        s *= gh;
    \\        const metal::float4 kv4 = k4[lane];
    \\        const float kv = metal::simd_sum(metal::dot(s, kv4));
    \\        const float d = (v[(t * 32 + h) * 128 + dv] - kv) * bh;
    \\        s += kv4 * d;
    \\        const float yv = metal::simd_sum(metal::dot(s, q4[lane]));
    \\        if (lane == 0) {
    \\            y[(t * 32 + h) * 128 + dv] = yv;
    \\        }
    \\    }
    \\    srow_out[lane] = s;
    \\
;

var qwen4_gdn_wide_kernel: ?c.c.mlx_fast_metal_kernel = null;
var qwen4_gdn_wide_broken: bool = false;

fn getQwen4GdnWideKernel(allocator: std.mem.Allocator) ?c.c.mlx_fast_metal_kernel {
    if (qwen4_gdn_wide_broken) return null;
    if (qwen4_gdn_wide_kernel) |k| return k;
    const in_vec = c.c.mlx_vector_string_new();
    defer _ = c.c.mlx_vector_string_free(in_vec);
    const in_names = [_][*:0]const u8{ "q", "k", "v", "g", "beta", "s_in", "s_len" };
    for (in_names) |nm| {
        c.check(c.c.mlx_vector_string_append_value(in_vec, nm)) catch {
            qwen4_gdn_wide_broken = true;
            return null;
        };
    }
    const out_vec = c.c.mlx_vector_string_new();
    defer _ = c.c.mlx_vector_string_free(out_vec);
    const out_names = [_][*:0]const u8{ "y", "s_out" };
    for (out_names) |nm| {
        c.check(c.c.mlx_vector_string_append_value(out_vec, nm)) catch {
            qwen4_gdn_wide_broken = true;
            return null;
        };
    }
    _ = allocator;
    const k = c.c.mlx_fast_metal_kernel_new(
        "qwen4_gdn_wide_scan",
        in_vec,
        out_vec,
        qwen4_gdn_wide_src,
        "",
        true,
        false,
    );
    qwen4_gdn_wide_kernel = k;
    return k;
}

const GdnWideOut = struct { y: Array, s_out: Array };

fn runQwen4GdnWide(
    allocator: std.mem.Allocator,
    ctx: EagerContext,
    q: Array,
    k: Array,
    v: Array,
    g: Array,
    beta: Array,
    s_in: Array,
    s_len: i32,
) !?GdnWideOut {
    const kernel = getQwen4GdnWideKernel(allocator) orelse return null;
    var s_arr = try Array.fromData(allocator, i32, &[_]i32{s_len}, &[_]i32{1});
    defer s_arr.deinit();

    const cfg = c.c.mlx_fast_metal_kernel_config_new();
    defer c.c.mlx_fast_metal_kernel_config_free(cfg);
    try c.check(c.c.mlx_fast_metal_kernel_config_set_grid(cfg, 32, 128, 32));
    try c.check(c.c.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 4, 1));
    try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ 1, s_len, 32, 128 }, 4, c.c.MLX_FLOAT32));
    try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ 1, 32, 128, 128 }, 4, c.c.MLX_FLOAT32));

    const input_vec = c.c.mlx_vector_array_new();
    defer _ = c.c.mlx_vector_array_free(input_vec);
    for ([_]Array{ q, k, v, g, beta, s_in, s_arr }) |inp| {
        try c.check(c.c.mlx_vector_array_append_value(input_vec, inp.inner));
    }
    var output_vec = c.c.mlx_vector_array_new();
    defer _ = c.c.mlx_vector_array_free(output_vec);
    c.check(c.c.mlx_fast_metal_kernel_apply(&output_vec, kernel, input_vec, cfg, ctx.stream.inner)) catch {
        qwen4_gdn_wide_broken = true;
        return null;
    };

    var y_h = c.c.mlx_array_new();
    try c.check(c.c.mlx_vector_array_get(&y_h, output_vec, 0));
    errdefer _ = c.c.mlx_array_free(y_h);
    var s_h = c.c.mlx_array_new();
    try c.check(c.c.mlx_vector_array_get(&s_h, output_vec, 1));
    return .{ .y = Array.fromHandle(y_h), .s_out = Array.fromHandle(s_h) };
}

// ---------------------------------------------------------------------------
// Full Attention + QSA Indexer Cache (10 layers: 3, 7, ..., 39)
// ---------------------------------------------------------------------------

pub const FullAttnState = struct {
    k_cache: ?Array = null, // [1, Hkv, T, D] bf16
    v_cache: ?Array = null, // [1, Hkv, T, D] bf16
    qsa: qsa_mod.QsaIndexerState = .{},
    offset: i32 = 0,

    pub fn deinit(self: *FullAttnState) void {
        if (self.k_cache) |*k| k.deinit();
        if (self.v_cache) |*v| v.deinit();
        self.qsa.deinit();
        self.k_cache = null;
        self.v_cache = null;
        self.offset = 0;
    }
};

pub const Qwen4FullAttn = struct {
    q_proj: QuantLinear,
    k_proj: QuantLinear,
    v_proj: QuantLinear,
    o_proj: QuantLinear,
    q_norm: Array, // [D] bf16
    k_norm: Array, // [D] bf16
    indexer_qk_proj: QuantLinear,
    indexer_q_norm: Array, // [idx_D] bf16
    indexer_k_norm: Array, // [idx_D] bf16
    n_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    rotary_dims: i32,
    rope_theta: f32,
    rms_norm_eps: f32,
    idx_n_heads: i32,
    idx_head_dim: i32,
    idx_compress_ratio: i32,
    idx_budget: i32,
    idx_block_topk: i32,

    pub fn deinit(self: *Qwen4FullAttn) void {
        self.q_proj.deinit();
        self.k_proj.deinit();
        self.v_proj.deinit();
        self.o_proj.deinit();
        self.q_norm.deinit();
        self.k_norm.deinit();
        self.indexer_qk_proj.deinit();
        self.indexer_q_norm.deinit();
        self.indexer_k_norm.deinit();
    }

    pub fn load(index: *safetensors_reader.TensorIndex, layer_idx: u32, cfg: *const Qwen4Config) !Qwen4FullAttn {
        const gs: i32 = @intCast(cfg.quant_group_size);
        const bits: i32 = @intCast(cfg.quant_bits_default);
        var buf: [256]u8 = undefined;

        var q_proj = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.q_proj", .{layer_idx}), gs, bits);
        errdefer q_proj.deinit();
        var k_proj = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.k_proj", .{layer_idx}), gs, bits);
        errdefer k_proj.deinit();
        var v_proj = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.v_proj", .{layer_idx}), gs, bits);
        errdefer v_proj.deinit();
        var o_proj = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.o_proj", .{layer_idx}), gs, bits);
        errdefer o_proj.deinit();
        var q_norm = try loadRequired(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.q_norm.weight", .{layer_idx}));
        errdefer q_norm.deinit();
        var k_norm = try loadRequired(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.k_norm.weight", .{layer_idx}));
        errdefer k_norm.deinit();
        var idx_qk = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.indexer.index_qk_proj", .{layer_idx}), gs, bits);
        errdefer idx_qk.deinit();
        var idx_qn = try loadRequired(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.indexer.q_layernorm.weight", .{layer_idx}));
        errdefer idx_qn.deinit();
        var idx_kn = try loadRequired(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.indexer.k_layernorm.weight", .{layer_idx}));
        errdefer idx_kn.deinit();

        return .{
            .q_proj = q_proj,
            .k_proj = k_proj,
            .v_proj = v_proj,
            .o_proj = o_proj,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .indexer_qk_proj = idx_qk,
            .indexer_q_norm = idx_qn,
            .indexer_k_norm = idx_kn,
            .n_heads = @intCast(cfg.num_attention_heads),
            .n_kv_heads = @intCast(cfg.num_key_value_heads),
            .head_dim = @intCast(cfg.head_dim),
            .rotary_dims = @intCast(cfg.rotaryDims()),
            .rope_theta = cfg.rope_theta,
            .rms_norm_eps = cfg.rms_norm_eps,
            .idx_n_heads = @intCast(cfg.indexer_n_heads),
            .idx_head_dim = @intCast(cfg.indexer_head_dim),
            .idx_compress_ratio = @intCast(cfg.indexer_compress_ratio),
            .idx_budget = @intCast(cfg.indexer_budget),
            .idx_block_topk = @intCast(cfg.indexerBlockTopk()),
        };
    }

    pub fn forward(
        self: *const Qwen4FullAttn,
        allocator: std.mem.Allocator,
        ctx: EagerContext,
        x: Array,
        state: *FullAttnState,
        rope_delta: i32,
        mrope: ?qsa_mod.MropeCosSin,
        block_mrope: ?qsa_mod.MropeCosSin,
    ) !Array {
        const s: i32 = x.shape()[1];
        const dt = x.dtype();
        const q_start_offset = state.offset;

        // q_proj outputs [1, S, H * 2 * D] -> per-head split into q and gate
        var qg_raw = try self.q_proj.apply(ctx, x);
        defer qg_raw.deinit();
        var qg = try ops.reshape(ctx, qg_raw, &[_]i32{ 1, s, self.n_heads, self.head_dim * 2 });
        defer qg.deinit();

        var q_pre = try ops.slice(ctx, qg, &[_]i32{ 0, 0, 0, 0 }, &[_]i32{ 1, s, self.n_heads, self.head_dim }, &[_]i32{ 1, 1, 1, 1 });
        defer q_pre.deinit();
        var gate_4 = try ops.slice(ctx, qg, &[_]i32{ 0, 0, 0, self.head_dim }, &[_]i32{ 1, s, self.n_heads, self.head_dim * 2 }, &[_]i32{ 1, 1, 1, 1 });
        defer gate_4.deinit();

        var k_raw = try self.k_proj.apply(ctx, x);
        defer k_raw.deinit();
        var k_pre = try ops.reshape(ctx, k_raw, &[_]i32{ 1, s, self.n_kv_heads, self.head_dim });
        defer k_pre.deinit();

        var v_raw = try self.v_proj.apply(ctx, x);
        defer v_raw.deinit();
        var v_4 = try ops.reshape(ctx, v_raw, &[_]i32{ 1, s, self.n_kv_heads, self.head_dim });
        defer v_4.deinit();

        var q_n = try fast_mod.rmsNorm(ctx, q_pre, self.q_norm, self.rms_norm_eps);
        defer q_n.deinit();
        var k_n = try fast_mod.rmsNorm(ctx, k_pre, self.k_norm, self.rms_norm_eps);
        defer k_n.deinit();

        const perm = [_]i32{ 0, 2, 1, 3 };
        var q_t = try ops.transposeAxes(ctx, q_n, &perm); // [1, H, S, D]
        defer q_t.deinit();
        var k_t = try ops.transposeAxes(ctx, k_n, &perm); // [1, Hkv, S, D]
        defer k_t.deinit();
        var v_t = try ops.transposeAxes(ctx, v_4, &perm); // [1, Hkv, S, D]
        defer v_t.deinit();

        var q_rope = if (mrope) |mr|
            try qsa_mod.applyMropeCosSin(ctx, q_t, mr)
        else
            try fast_mod.rope(ctx, q_t, self.rotary_dims, false, self.rope_theta, 1.0, state.offset + rope_delta, null);
        defer q_rope.deinit();
        var k_rope = if (mrope) |mr|
            try qsa_mod.applyMropeCosSin(ctx, k_t, mr)
        else
            try fast_mod.rope(ctx, k_t, self.rotary_dims, false, self.rope_theta, 1.0, state.offset + rope_delta, null);
        defer k_rope.deinit();

        // Update KV cache
        if (state.k_cache) |*kc| {
            const next_k = try shape_mod.concatenateAxis(ctx, &[_]Array{ kc.*, k_rope }, 2);
            kc.deinit();
            kc.* = next_k;
        } else {
            state.k_cache = try ops.copy(ctx, k_rope);
        }
        if (state.v_cache) |*vc| {
            const next_v = try shape_mod.concatenateAxis(ctx, &[_]Array{ vc.*, v_t }, 2);
            vc.deinit();
            vc.* = next_v;
        } else {
            state.v_cache = try ops.copy(ctx, v_t);
        }
        state.offset += s;

        // Always update QSA indexer raw keys + incremental compressed block keys
        var idx_qk = try self.indexer_qk_proj.apply(ctx, x);
        defer idx_qk.deinit();
        const q_idx_w = self.idx_n_heads * self.idx_head_dim;
        var raw_k = try ops.slice(ctx, idx_qk, &[_]i32{ 0, 0, q_idx_w }, &[_]i32{ 1, s, q_idx_w + self.idx_head_dim }, &[_]i32{ 1, 1, 1 });
        defer raw_k.deinit();
        try qsa_mod.updateBlockKeys(
            ctx,
            raw_k,
            self.indexer_k_norm,
            &state.qsa,
            self.idx_compress_ratio,
            self.rotary_dims,
            self.rope_theta,
            self.rms_norm_eps,
            rope_delta,
            block_mrope,
        );

        const kv_len = state.offset;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim)));
        var attn = if (kv_len <= self.idx_budget) blk: {
            const mask_mode: []const u8 = if (s > 1) "causal" else "";
            break :blk try fast_mod.scaledDotProductAttention(
                ctx,
                q_rope,
                state.k_cache.?,
                state.v_cache.?,
                scale,
                mask_mode,
                null,
                null,
            );
        } else blk: {
            var q_idx_raw = try ops.slice(ctx, idx_qk, &[_]i32{ 0, 0, 0 }, &[_]i32{ 1, s, q_idx_w }, &[_]i32{ 1, 1, 1 });
            defer q_idx_raw.deinit();
            break :blk try qsa_mod.sparseAttention(
                allocator,
                ctx,
                q_rope,
                state.k_cache.?,
                state.v_cache.?,
                q_idx_raw,
                self.indexer_q_norm,
                state.qsa.block_k.?,
                q_start_offset,
                kv_len,
                scale,
                self.idx_compress_ratio,
                self.idx_block_topk,
                self.idx_n_heads,
                self.idx_head_dim,
                self.rotary_dims,
                self.rope_theta,
                self.rms_norm_eps,
            );
        };
        defer attn.deinit();

        var attn_t = try ops.transposeAxes(ctx, attn, &perm); // [1, S, H, D]
        defer attn_t.deinit();
        var attn_flat = try ops.reshape(ctx, attn_t, &[_]i32{ 1, s, self.n_heads * self.head_dim });
        defer attn_flat.deinit();

        var gate_flat = try ops.reshape(ctx, gate_4, &[_]i32{ 1, s, self.n_heads * self.head_dim });
        defer gate_flat.deinit();
        var gate_f32 = try ops.astype(ctx, gate_flat, .float32);
        defer gate_f32.deinit();
        var gate_sig_f32 = try ops.sigmoid(ctx, gate_f32);
        defer gate_sig_f32.deinit();
        var gate_sig = try ops.astype(ctx, gate_sig_f32, dt);
        defer gate_sig.deinit();

        var gated = try ops.multiply(ctx, attn_flat, gate_sig);
        defer gated.deinit();

        return self.o_proj.apply(ctx, gated);
    }
};

// ---------------------------------------------------------------------------
// Fused MoE Metal kernels (swiglu_split + moe_combine, 40x/tok)
// ---------------------------------------------------------------------------
const qwen4_swiglu_split_src =
    \\    const uint d = thread_position_in_grid.x;
    \\    const uint n = thread_position_in_grid.y;
    \\    float g = float(gu[n * 1024 + d]);
    \\    bfloat16_t ga = bfloat16_t(g / (1.0f + metal::exp(-g)));
    \\    out[n * 512 + d] = bfloat16_t(float(ga) * float(gu[n * 1024 + 512 + d]));
    \\
;

const qwen4_moe_combine_src =
    \\    const uint d = thread_position_in_grid.x;
    \\    const uint s = thread_position_in_grid.y;
    \\    float acc = 0.0f;
    \\    for (uint k = 0; k < 8; ++k) {
    \\        acc += float(d_out[(s * 8 + k) * 2048 + d]) * weights_f32[s * 8 + k];
    \\    }
    \\    float seg = float(bfloat16_t(1.0f / (1.0f + metal::exp(-float(seg_raw[s])))));
    \\    bfloat16_t sh_g = bfloat16_t(float(sh_out[s * 2048 + d]) * seg);
    \\    out[s * 2048 + d] = bfloat16_t(float(bfloat16_t(acc)) + float(sh_g));
    \\
;

const MoeKernels = struct {
    swiglu_split: c.c.mlx_fast_metal_kernel,
    moe_combine: c.c.mlx_fast_metal_kernel,
};

var qwen4_moe_kernels: ?MoeKernels = null;
var qwen4_moe_kernels_broken: bool = false;

fn getQwen4MoeKernels() ?MoeKernels {
    if (qwen4_moe_kernels_broken) return null;
    if (qwen4_moe_kernels) |k| return k;
    const k1 = buildMlxKernel("qwen4_swiglu_split", &.{"gu"}, &.{"out"}, qwen4_swiglu_split_src) catch {
        qwen4_moe_kernels_broken = true;
        return null;
    };
    const k2 = buildMlxKernel("qwen4_moe_combine", &.{ "d_out", "weights_f32", "sh_out", "seg_raw" }, &.{"out"}, qwen4_moe_combine_src) catch {
        qwen4_moe_kernels_broken = true;
        return null;
    };
    qwen4_moe_kernels = .{ .swiglu_split = k1, .moe_combine = k2 };
    return qwen4_moe_kernels.?;
}

fn concatQuantLinear(ctx: EagerContext, a: QuantLinear, b: QuantLinear, axis: i32) !QuantLinear {
    var w = try shape_mod.concatenateAxis(ctx, &[_]Array{ a.weight, b.weight }, axis);
    errdefer w.deinit();
    var sc: ?Array = null;
    if (a.scales != null and b.scales != null) {
        sc = try shape_mod.concatenateAxis(ctx, &[_]Array{ a.scales.?, b.scales.? }, axis);
    }
    errdefer if (sc) |*s| s.deinit();
    var bi: ?Array = null;
    if (a.biases != null and b.biases != null) {
        bi = try shape_mod.concatenateAxis(ctx, &[_]Array{ a.biases.?, b.biases.? }, axis);
    }
    return .{
        .weight = w,
        .scales = sc,
        .biases = bi,
        .group_size = a.group_size,
        .bits = a.bits,
    };
}

// ---------------------------------------------------------------------------
// Sparse MoE (256 experts top-8 softmax + sigmoid-gated shared expert)
// ---------------------------------------------------------------------------

pub const Qwen4MoE = struct {
    router_w_t_f32: Array, // [2048, 256] f32 pre-transposed & cast at load time!
    switch_gate_up: QuantLinear, // fused [256, 1024, ...]
    switch_down: QuantLinear,
    shared_gate_up: QuantLinear, // fused [1024, ...]
    shared_down: QuantLinear,
    shared_expert_gate: QuantLinear, // [1, 2048] 4-bit
    top_k: i32,
    hidden_size: i32,

    pub fn deinit(self: *Qwen4MoE) void {
        self.router_w_t_f32.deinit();
        self.switch_gate_up.deinit();
        self.switch_down.deinit();
        self.shared_gate_up.deinit();
        self.shared_down.deinit();
        self.shared_expert_gate.deinit();
    }

    pub fn load(ctx: EagerContext, index: *safetensors_reader.TensorIndex, layer_idx: u32, cfg: *const Qwen4Config) !Qwen4MoE {
        const gs: i32 = @intCast(cfg.quant_group_size);
        const bits: i32 = @intCast(cfg.quant_bits_default);
        var buf: [256]u8 = undefined;

        var router_w = try loadRequired(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.gate.weight", .{layer_idx}));
        defer router_w.deinit();
        var rw_f32 = try ops.astype(ctx, router_w, .float32);
        defer rw_f32.deinit();
        var router_w_t_f32 = try ops.transpose(ctx, rw_f32);
        errdefer router_w_t_f32.deinit();
        try router_w_t_f32.eval();

        var sw_g = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.switch_mlp.gate_proj", .{layer_idx}), gs, bits);
        defer sw_g.deinit();
        var sw_u = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.switch_mlp.up_proj", .{layer_idx}), gs, bits);
        defer sw_u.deinit();
        var sw_gu = try concatQuantLinear(ctx, sw_g, sw_u, 1);
        errdefer sw_gu.deinit();
        try sw_gu.weight.eval();
        if (sw_gu.scales) |*sc| try sc.eval();
        if (sw_gu.biases) |*bi| try bi.eval();

        var sw_d = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.switch_mlp.down_proj", .{layer_idx}), gs, bits);
        errdefer sw_d.deinit();

        var sh_g = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.shared_expert.gate_proj", .{layer_idx}), gs, bits);
        defer sh_g.deinit();
        var sh_u = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.shared_expert.up_proj", .{layer_idx}), gs, bits);
        defer sh_u.deinit();
        var sh_gu = try concatQuantLinear(ctx, sh_g, sh_u, 0);
        errdefer sh_gu.deinit();
        try sh_gu.weight.eval();
        if (sh_gu.scales) |*sc| try sc.eval();
        if (sh_gu.biases) |*bi| try bi.eval();

        var sh_d = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.shared_expert.down_proj", .{layer_idx}), gs, bits);
        errdefer sh_d.deinit();
        var sh_eg = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.shared_expert_gate", .{layer_idx}), gs, bits);
        errdefer sh_eg.deinit();

        return .{
            .router_w_t_f32 = router_w_t_f32,
            .switch_gate_up = sw_gu,
            .switch_down = sw_d,
            .shared_gate_up = sh_gu,
            .shared_down = sh_d,
            .shared_expert_gate = sh_eg,
            .top_k = @intCast(cfg.num_experts_per_tok),
            .hidden_size = @intCast(cfg.hidden_size),
        };
    }

    pub fn forward(self: *const Qwen4MoE, ctx: EagerContext, x: Array) !Array {
        const s: i32 = x.shape()[1];
        const dt = x.dtype();

        // Router logits in fp32 (pre-transposed & pre-cast weight!)
        var x_f32 = try ops.astype(ctx, x, .float32);
        defer x_f32.deinit();
        var logits = try ops.matmul(ctx, x_f32, self.router_w_t_f32); // [1, S, 256] f32
        defer logits.deinit();

        var neg_logits = try ops.negative(ctx, logits);
        defer neg_logits.deinit();
        var part = try sort_mod.argpartitionAxis(ctx, neg_logits, self.top_k - 1, -1);
        defer part.deinit();
        var top_idx = try ops.slice(ctx, part, &[_]i32{ 0, 0, 0 }, &[_]i32{ 1, s, self.top_k }, &[_]i32{ 1, 1, 1 });
        defer top_idx.deinit();

        var top_logits = try shape_mod.takeAlongAxis(ctx, logits, top_idx, -1); // [1, S, 8] f32
        defer top_logits.deinit();
        var weights_f32 = try ops.softmaxPrecise(ctx, top_logits, &[_]i32{-1}); // [1, S, 8] f32
        defer weights_f32.deinit();

        // Gather-QMM routed experts (fused gate+up!)
        var x_exp = try ops.reshape(ctx, x, &[_]i32{ s, 1, 1, self.hidden_size });
        defer x_exp.deinit();
        var idx_flat = try ops.reshape(ctx, top_idx, &[_]i32{ s, self.top_k });
        defer idx_flat.deinit();

        var gu_out = try self.switch_gate_up.gather(ctx, x_exp, idx_flat, false); // [S, 8, 1, 1024]
        defer gu_out.deinit();

        var sh_gu_out = try self.shared_gate_up.apply(ctx, x); // [1, S, 1024]
        defer sh_gu_out.deinit();

        var seg_raw = try self.shared_expert_gate.apply(ctx, x); // [1, S, 1]
        defer seg_raw.deinit();

        if (self.top_k == 8 and self.hidden_size == 2048 and dt == .bfloat16) {
            if (getQwen4MoeKernels()) |mk| {
                // Fused SwiGLU on routed [S, 8, 1, 1024] -> [S, 8, 1, 512]
                var mid: Array = undefined;
                {
                    const cfg = c.c.mlx_fast_metal_kernel_config_new();
                    defer c.c.mlx_fast_metal_kernel_config_free(cfg);
                    try c.check(c.c.mlx_fast_metal_kernel_config_set_grid(cfg, 512, s * 8, 1));
                    try c.check(c.c.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
                    try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ s, 8, 1, 512 }, 4, c.c.MLX_BFLOAT16));
                    const in_v = c.c.mlx_vector_array_new();
                    defer _ = c.c.mlx_vector_array_free(in_v);
                    try c.check(c.c.mlx_vector_array_append_value(in_v, gu_out.inner));
                    var out_v = c.c.mlx_vector_array_new();
                    defer _ = c.c.mlx_vector_array_free(out_v);
                    try c.check(c.c.mlx_fast_metal_kernel_apply(&out_v, mk.swiglu_split, in_v, cfg, ctx.stream.inner));
                    var h0 = c.c.mlx_array_new();
                    try c.check(c.c.mlx_vector_array_get(&h0, out_v, 0));
                    mid = Array.fromHandle(h0);
                }
                defer mid.deinit();
                var d_out = try self.switch_down.gather(ctx, mid, idx_flat, false); // [S, 8, 1, 2048]
                defer d_out.deinit();

                // Fused SwiGLU on shared [1, S, 1024] -> [1, S, 512]
                var sh_mid: Array = undefined;
                {
                    const cfg = c.c.mlx_fast_metal_kernel_config_new();
                    defer c.c.mlx_fast_metal_kernel_config_free(cfg);
                    try c.check(c.c.mlx_fast_metal_kernel_config_set_grid(cfg, 512, s, 1));
                    try c.check(c.c.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
                    try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ 1, s, 512 }, 3, c.c.MLX_BFLOAT16));
                    const in_v = c.c.mlx_vector_array_new();
                    defer _ = c.c.mlx_vector_array_free(in_v);
                    try c.check(c.c.mlx_vector_array_append_value(in_v, sh_gu_out.inner));
                    var out_v = c.c.mlx_vector_array_new();
                    defer _ = c.c.mlx_vector_array_free(out_v);
                    try c.check(c.c.mlx_fast_metal_kernel_apply(&out_v, mk.swiglu_split, in_v, cfg, ctx.stream.inner));
                    var h0 = c.c.mlx_array_new();
                    try c.check(c.c.mlx_vector_array_get(&h0, out_v, 0));
                    sh_mid = Array.fromHandle(h0);
                }
                defer sh_mid.deinit();
                var sh_out = try self.shared_down.apply(ctx, sh_mid); // [1, S, 2048]
                defer sh_out.deinit();

                // Fused weighted MoE sum + sigmoid-gated shared expert add
                const cfg = c.c.mlx_fast_metal_kernel_config_new();
                defer c.c.mlx_fast_metal_kernel_config_free(cfg);
                try c.check(c.c.mlx_fast_metal_kernel_config_set_grid(cfg, 2048, s, 1));
                try c.check(c.c.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
                try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ 1, s, 2048 }, 3, c.c.MLX_BFLOAT16));
                const in_v = c.c.mlx_vector_array_new();
                defer _ = c.c.mlx_vector_array_free(in_v);
                for ([_]Array{ d_out, weights_f32, sh_out, seg_raw }) |inp|
                    try c.check(c.c.mlx_vector_array_append_value(in_v, inp.inner));
                var out_v = c.c.mlx_vector_array_new();
                defer _ = c.c.mlx_vector_array_free(out_v);
                try c.check(c.c.mlx_fast_metal_kernel_apply(&out_v, mk.moe_combine, in_v, cfg, ctx.stream.inner));
                var h0 = c.c.mlx_array_new();
                try c.check(c.c.mlx_vector_array_get(&h0, out_v, 0));
                return Array.fromHandle(h0);
            }
        }

        // Fallback eager path
        const inter: i32 = @divExact(gu_out.shape()[3], 2);
        var g_out = try ops.slice(ctx, gu_out, &[_]i32{ 0, 0, 0, 0 }, &[_]i32{ s, self.top_k, 1, inter }, &[_]i32{ 1, 1, 1, 1 });
        defer g_out.deinit();
        var u_out = try ops.slice(ctx, gu_out, &[_]i32{ 0, 0, 0, inter }, &[_]i32{ s, self.top_k, 1, inter * 2 }, &[_]i32{ 1, 1, 1, 1 });
        defer u_out.deinit();
        var g_act = try activations.silu(ctx, g_out);
        defer g_act.deinit();
        var mid = try ops.multiply(ctx, g_act, u_out);
        defer mid.deinit();
        var d_out = try self.switch_down.gather(ctx, mid, idx_flat, false);
        defer d_out.deinit();

        var d_f32 = try ops.astype(ctx, d_out, .float32);
        defer d_f32.deinit();
        var w_exp = try ops.reshape(ctx, weights_f32, &[_]i32{ s, self.top_k, 1, 1 });
        defer w_exp.deinit();
        var weighted = try ops.multiply(ctx, d_f32, w_exp);
        defer weighted.deinit();
        var moe_sum = try reduce_mod.sumAxis(ctx, weighted, 1, false);
        defer moe_sum.deinit();
        var moe_3d = try ops.reshape(ctx, moe_sum, &[_]i32{ 1, s, self.hidden_size });
        defer moe_3d.deinit();
        var moe_dt = try ops.astype(ctx, moe_3d, dt);
        defer moe_dt.deinit();

        var sg = try ops.slice(ctx, sh_gu_out, &[_]i32{ 0, 0, 0 }, &[_]i32{ 1, s, inter }, &[_]i32{ 1, 1, 1 });
        defer sg.deinit();
        var su = try ops.slice(ctx, sh_gu_out, &[_]i32{ 0, 0, inter }, &[_]i32{ 1, s, inter * 2 }, &[_]i32{ 1, 1, 1 });
        defer su.deinit();
        var sg_act = try activations.silu(ctx, sg);
        defer sg_act.deinit();
        var sh_mid = try ops.multiply(ctx, sg_act, su);
        defer sh_mid.deinit();
        var sh_out = try self.shared_down.apply(ctx, sh_mid);
        defer sh_out.deinit();

        var seg_f32 = try ops.astype(ctx, seg_raw, .float32);
        defer seg_f32.deinit();
        var seg_sig_f32 = try ops.sigmoid(ctx, seg_f32);
        defer seg_sig_f32.deinit();
        var seg_sig = try ops.astype(ctx, seg_sig_f32, dt);
        defer seg_sig.deinit();
        var sh_gated = try ops.multiply(ctx, sh_out, seg_sig);
        defer sh_gated.deinit();

        return ops.add(ctx, moe_dt, sh_gated);
    }
};

// ---------------------------------------------------------------------------
// Decoder Layer & Serving Model
// ---------------------------------------------------------------------------

pub const MixerKind = union(enum) {
    linear: Qwen4LinearAttn,
    full: Qwen4FullAttn,

    pub fn deinit(self: *MixerKind) void {
        switch (self.*) {
            .linear => |*l| l.deinit(),
            .full => |*f| f.deinit(),
        }
    }
};

pub const Qwen4Layer = struct {
    ple: ?PleLayer = null,
    attn_hc: HyperConnection,
    mixer: MixerKind,
    mlp_hc: HyperConnection,
    moe: Qwen4MoE,

    pub fn deinit(self: *Qwen4Layer) void {
        if (self.ple) |*p| p.deinit();
        self.attn_hc.deinit();
        self.mixer.deinit();
        self.mlp_hc.deinit();
        self.moe.deinit();
    }
};

pub const LayerState = struct {
    gdn: GdnState = .{},
    full: FullAttnState = .{},
    ple: ?PleState = null,

    pub fn deinit(self: *LayerState) void {
        self.gdn.deinit();
        self.full.deinit();
        if (self.ple) |*p| p.deinit();
    }

    pub fn reset(self: *LayerState) void {
        self.gdn.deinit();
        self.full.deinit();
        if (self.ple) |*p| p.reset();
    }
};

/// Optional diagnostic hook for oracle alignment (captures last-token f32 stats).
pub const OracleHook = struct {
    ctx_ptr: *anyopaque,
    onTensor: *const fn (ctx_ptr: *anyopaque, tag: []const u8, arr: Array) anyerror!void,
};

/// DFlash2 conditioning tap for Qwen4: for each `target_layer_id = l`, captures
/// **layer `l + 1`'s `attn_hyper_connection` mixed output** `[1, S, 2048]`
/// (or `final_mixer.mixed` if `l == num_layers - 1`), NOT the 4-stream mean.
pub const HiddenTap = struct {
    ids: []const usize,
    captured: [8]?Array = @splat(null),

    pub fn init(ids: []const usize) HiddenTap {
        std.debug.assert(ids.len <= 8);
        return .{ .ids = ids };
    }

    pub fn deinit(self: *HiddenTap) void {
        for (&self.captured) |*slot| {
            if (slot.*) |*a| a.deinit();
            slot.* = null;
        }
    }

    /// Call right after `attn_hc.forward` on `layer_idx` (captures for target
    /// `layer_idx - 1`) or after `final_mixer` with `layer_idx == num_layers`.
    pub fn maybeCapture(self: *HiddenTap, ctx: EagerContext, next_layer_idx: usize, mixed: Array) !void {
        if (next_layer_idx == 0) return;
        const target = next_layer_idx - 1;
        for (self.ids, 0..) |want, slot| {
            if (want == target) {
                if (self.captured[slot]) |*old| old.deinit();
                self.captured[slot] = try ops.copy(ctx, mixed);
            }
        }
    }

    /// Concatenates captured `[1, S, H]` tensors along axis -1 -> `[1, S, K*H]`.
    pub fn finish(self: *HiddenTap, ctx: EagerContext) !Array {
        var arrs: [8]Array = undefined;
        for (0..self.ids.len) |i| {
            arrs[i] = self.captured[i] orelse return error.MissingTapLayer;
        }
        return shape_mod.concatenateAxis(ctx, arrs[0..self.ids.len], -1);
    }
};

/// Deep snapshot of all 40 layers' states (GDN, KV, QSA raw+block keys, PLE)
/// + `rope_delta` for P4 prefix caching and P5 DFlash2 atomic rollback.
pub const Qwen4StateSnapshot = struct {
    allocator: std.mem.Allocator,
    layers: []LayerState,
    rope_delta: i32,
    tokens: []u32 = &.{},

    pub fn deinit(self: *Qwen4StateSnapshot) void {
        for (self.layers) |*st| st.deinit();
        self.allocator.free(self.layers);
        if (self.tokens.len > 0) self.allocator.free(self.tokens);
    }
};

pub const Qwen4VerifyOut = struct {
    logits: Array, // [1, L, V]
    tap_hidden: ?Array = null, // [1, L, 5*H]
    pre_snap: Qwen4StateSnapshot,
    ids: []u32,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *Qwen4VerifyOut) void {
        self.logits.deinit();
        if (self.tap_hidden) |*th| th.deinit();
        self.pre_snap.deinit();
        self.allocator.free(self.ids);
    }
};

pub const Qwen4ServingModel = struct {
    allocator: std.mem.Allocator,
    ctx: EagerContext,
    cfg: Qwen4Config,
    embed_tokens: QuantLinear,
    layers: []Qwen4Layer,
    final_mixer: HyperConnection,
    lm_head: QuantLinear,
    states: []LayerState,
    rope_delta: i32 = 0,

    pub fn init(allocator: std.mem.Allocator, ctx: EagerContext, model_path: []const u8, io: std.Io) !Qwen4ServingModel {
        const cfg_path = try std.fs.path.join(allocator, &.{ model_path, "config.json" });
        defer allocator.free(cfg_path);
        const cfg_json = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, allocator, .limited(1024 * 1024));
        defer allocator.free(cfg_json);

        var cfg = try loader.parseQwen4Config(allocator, cfg_json);
        errdefer cfg.deinit();

        var index = try safetensors_reader.loadOrBuildIndex(allocator, model_path);
        defer index.deinit();

        const gs: i32 = @intCast(cfg.quant_group_size);
        const bits: i32 = @intCast(cfg.quant_bits_default);

        var embed_tokens = try loadQuantLinear(&index, "model.embed_tokens", gs, bits);
        errdefer embed_tokens.deinit();
        var lm_head = try loadQuantLinear(&index, "lm_head", gs, bits);
        errdefer lm_head.deinit();
        var final_mixer = try loadHyperConnection(&index, "model.hyper_connection_mixer", &cfg, false);
        errdefer final_mixer.deinit();

        const n_layers: usize = @intCast(cfg.num_hidden_layers);
        const layers = try allocator.alloc(Qwen4Layer, n_layers);
        var built_layers: usize = 0;
        errdefer {
            for (layers[0..built_layers]) |*l| l.deinit();
            allocator.free(layers);
        }

        const states = try allocator.alloc(LayerState, n_layers);
        var built_states: usize = 0;
        errdefer {
            for (states[0..built_states]) |*st| st.deinit();
            allocator.free(states);
        }

        var buf: [256]u8 = undefined;
        for (0..n_layers) |li| {
            const l_u32: u32 = @intCast(li);

            var ple_opt: ?PleLayer = null;
            if (cfg.pleLayerIndex(l_u32)) |ple_idx| {
                const head_dim: i32 = @intCast(cfg.ple_embed_dim / cfg.numNgramHeads());
                var store = try PleTableStore.initFromIndex(
                    allocator,
                    &index,
                    l_u32,
                    ple_idx,
                    cfg.vocab_size,
                    cfg.ngram_vocab_size_base,
                    cfg.ple_seed,
                    cfg.heads_per_ngram,
                    head_dim,
                    gs,
                    bits,
                );
                errdefer store.deinit();

                var key_proj = try loadQuantLinear(&index, try std.fmt.bufPrint(&buf, "model.layers.{d}.ple.key_proj", .{l_u32}), gs, bits);
                errdefer key_proj.deinit();
                var val_proj = try loadQuantLinear(&index, try std.fmt.bufPrint(&buf, "model.layers.{d}.ple.value_proj", .{l_u32}), gs, bits);
                errdefer val_proj.deinit();
                var norm_k = try loadRequired(&index, try std.fmt.bufPrint(&buf, "model.layers.{d}.ple.norm_key.weight", .{l_u32}));
                errdefer norm_k.deinit();
                var norm_q = try loadRequired(&index, try std.fmt.bufPrint(&buf, "model.layers.{d}.ple.norm_query.weight", .{l_u32}));
                errdefer norm_q.deinit();
                var norm_c = try loadRequired(&index, try std.fmt.bufPrint(&buf, "model.layers.{d}.ple.norm_conv.weight", .{l_u32}));
                errdefer norm_c.deinit();
                var conv_w = try loadRequired(&index, try std.fmt.bufPrint(&buf, "model.layers.{d}.ple.conv1d.weight", .{l_u32}));
                defer conv_w.deinit();
                const conv_taps = try PleLayer.sliceConvTaps(ctx, conv_w, @intCast(cfg.hyperWidth()));

                ple_opt = .{
                    .table_store = store,
                    .key_proj = key_proj,
                    .value_proj = val_proj,
                    .norm_key = norm_k,
                    .norm_query = norm_q,
                    .norm_conv = norm_c,
                    .conv_taps = conv_taps,
                    .hc_count = @intCast(cfg.hc_count),
                    .hidden_size = @intCast(cfg.hidden_size),
                    .rms_norm_eps = cfg.rms_norm_eps,
                };
            }
            errdefer if (ple_opt) |*p| p.deinit();

            var attn_hc = try loadHyperConnection(&index, try std.fmt.bufPrint(&buf, "model.layers.{d}.attn_hyper_connection", .{l_u32}), &cfg, true);
            errdefer attn_hc.deinit();

            var mixer: MixerKind = if (cfg.isFullAttention(l_u32))
                .{ .full = try Qwen4FullAttn.load(&index, l_u32, &cfg) }
            else
                .{ .linear = try Qwen4LinearAttn.load(ctx, &index, l_u32, &cfg) };
            errdefer mixer.deinit();

            var mlp_hc = try loadHyperConnection(&index, try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp_hyper_connection", .{l_u32}), &cfg, true);
            errdefer mlp_hc.deinit();

            const moe = try Qwen4MoE.load(ctx, &index, l_u32, &cfg);

            layers[li] = .{
                .ple = ple_opt,
                .attn_hc = attn_hc,
                .mixer = mixer,
                .mlp_hc = mlp_hc,
                .moe = moe,
            };
            built_layers += 1;

            states[li] = .{
                .ple = if (cfg.pleLayerIndex(l_u32) != null) PleState.init(cfg.ple_eos_token_id) else null,
            };
            built_states += 1;
        }

        // Norm centering assertion: layer 0 attn_hc_norm mean should be ~0.94 (ones-centered).
        {
            var n_f32 = try ops.astype(ctx, layers[0].attn_hc.hc_norm, .float32);
            defer n_f32.deinit();
            var m = try reduce_mod.mean(ctx, n_f32, false);
            defer m.deinit();
            try eval_mod.eval(m);
            const mean_val = try m.item(f32);
            if (mean_val < 0.5 or mean_val > 2.0) {
                std.log.err("[qwen4] unexpected layer0 hc_norm mean={d:.4}; expected ones-centered (~0.94)", .{mean_val});
                return error.UnexpectedNormCentering;
            }
            std.log.info("[qwen4] loaded {d} layers (PLE via pread, layer0 hc_norm mean={d:.4})", .{ n_layers, mean_val });
        }

        return .{
            .allocator = allocator,
            .ctx = ctx,
            .cfg = cfg,
            .embed_tokens = embed_tokens,
            .layers = layers,
            .final_mixer = final_mixer,
            .lm_head = lm_head,
            .states = states,
        };
    }

    pub fn deinit(self: *Qwen4ServingModel) void {
        for (self.layers) |*l| l.deinit();
        self.allocator.free(self.layers);
        for (self.states) |*st| st.deinit();
        self.allocator.free(self.states);
        self.embed_tokens.deinit();
        self.final_mixer.deinit();
        self.lm_head.deinit();
        self.cfg.deinit();
    }

    pub fn reset(self: *Qwen4ServingModel) void {
        for (self.states) |*st| st.reset();
        self.rope_delta = 0;
    }

    fn cloneOptArray(ctx: EagerContext, opt: ?Array) !?Array {
        return if (opt) |a| try ops.copy(ctx, a) else null;
    }

    fn cloneLayerState(ctx: EagerContext, src: *const LayerState) !LayerState {
        var dst = LayerState{};
        errdefer dst.deinit();
        dst.gdn.conv_state = try cloneOptArray(ctx, src.gdn.conv_state);
        dst.gdn.ssm_state = try cloneOptArray(ctx, src.gdn.ssm_state);
        dst.full.k_cache = try cloneOptArray(ctx, src.full.k_cache);
        dst.full.v_cache = try cloneOptArray(ctx, src.full.v_cache);
        dst.full.qsa.raw_k = try cloneOptArray(ctx, src.full.qsa.raw_k);
        dst.full.qsa.block_k = try cloneOptArray(ctx, src.full.qsa.block_k);
        dst.full.qsa.pooled_blocks = src.full.qsa.pooled_blocks;
        dst.full.offset = src.full.offset;
        if (src.ple) |p| {
            dst.ple = .{
                .conv_state = try cloneOptArray(ctx, p.conv_state),
                .history = p.history,
            };
        }
        return dst;
    }

    pub fn snapshotState(self: *Qwen4ServingModel, tokens: []const u32) !Qwen4StateSnapshot {
        try self.evalStates();
        const cloned = try self.allocator.alloc(LayerState, self.states.len);
        var built: usize = 0;
        errdefer {
            for (cloned[0..built]) |*st| st.deinit();
            self.allocator.free(cloned);
        }
        for (self.states, 0..) |*st, i| {
            cloned[i] = try cloneLayerState(self.ctx, st);
            built += 1;
        }
        const tok_copy: []u32 = if (tokens.len > 0) try self.allocator.dupe(u32, tokens) else &.{};
        return .{
            .allocator = self.allocator,
            .layers = cloned,
            .rope_delta = self.rope_delta,
            .tokens = tok_copy,
        };
    }

    pub fn restoreState(self: *Qwen4ServingModel, snap: *const Qwen4StateSnapshot) !void {
        std.debug.assert(snap.layers.len == self.states.len);
        for (self.states, 0..) |*st, i| {
            const next = try cloneLayerState(self.ctx, &snap.layers[i]);
            st.deinit();
            st.* = next;
        }
        self.rope_delta = snap.rope_delta;
    }

    /// Runs `ids` with DFlash2 hidden taps (returns logits + `[1, S, K*H]` tap tensor).
    pub fn forwardTokensTapped(
        self: *Qwen4ServingModel,
        ids: []const u32,
        last_only: bool,
        tap_ids: []const usize,
    ) !struct { logits: Array, tap_hidden: Array } {
        var tap = HiddenTap.init(tap_ids);
        defer tap.deinit();
        var h0 = try self.embedLookup(ids);
        defer h0.deinit();
        var logits = try self.forwardFromEmbed(h0, ids, last_only, null, true, null, null, &tap);
        errdefer logits.deinit();
        const th = try tap.finish(self.ctx);
        return .{ .logits = logits, .tap_hidden = th };
    }

    /// P5 DFlash2 verify step: snapshots all 4 state families, runs `ids` (`L <= 8`),
    /// returning `[1, L, V]` logits, tapped hidden rows, and the pre-verify snapshot
    /// for atomic `commitVerify(out, accepted)`.
    pub fn forwardVerify(self: *Qwen4ServingModel, ids: []const u32, tap_ids: ?[]const usize) !Qwen4VerifyOut {
        var pre_snap = try self.snapshotState(&.{});
        errdefer pre_snap.deinit();

        const ids_copy = try self.allocator.dupe(u32, ids);
        errdefer self.allocator.free(ids_copy);

        var tap_opt: ?HiddenTap = if (tap_ids) |tids| HiddenTap.init(tids) else null;
        defer if (tap_opt) |*t| t.deinit();

        var h0 = try self.embedLookup(ids);
        defer h0.deinit();
        var logits = try self.forwardFromEmbed(
            h0,
            ids,
            false,
            null,
            true,
            null,
            null,
            if (tap_opt != null) &tap_opt.? else null,
        );
        errdefer logits.deinit();

        const th = if (tap_opt) |*t| try t.finish(self.ctx) else null;
        return .{
            .logits = logits,
            .tap_hidden = th,
            .pre_snap = pre_snap,
            .ids = ids_copy,
            .allocator = self.allocator,
        };
    }

    /// Atomically commits `accepted` (`0 .. v.ids.len`) tokens from `v`:
    /// restores all 4 state families (GDN, KV, QSA, PLE) to the exact accepted prefix.
    pub fn commitVerify(self: *Qwen4ServingModel, v: *Qwen4VerifyOut, accepted: usize) !void {
        if (accepted >= v.ids.len) return; // all accepted — current state is exact
        try self.restoreState(&v.pre_snap);
        if (accepted > 0) {
            var dummy = try self.forwardChunk(v.ids[0..accepted], true, null, false);
            dummy.deinit();
        }
    }

    fn embedLookup(self: *const Qwen4ServingModel, ids: []const u32) !Array {
        const s: i32 = @intCast(ids.len);
        var idx_arr = try Array.fromData(self.allocator, u32, ids, &[_]i32{s});
        defer idx_arr.deinit();

        if (self.embed_tokens.scales == null) {
            var rows = try shape_mod.takeAxis(self.ctx, self.embed_tokens.weight, idx_arr, 0);
            defer rows.deinit();
            return ops.reshape(self.ctx, rows, &[_]i32{ 1, s, @intCast(self.cfg.hidden_size) });
        }

        var w_rows = try shape_mod.takeAxis(self.ctx, self.embed_tokens.weight, idx_arr, 0);
        defer w_rows.deinit();
        var s_rows = try shape_mod.takeAxis(self.ctx, self.embed_tokens.scales.?, idx_arr, 0);
        defer s_rows.deinit();
        var b_rows = try shape_mod.takeAxis(self.ctx, self.embed_tokens.biases.?, idx_arr, 0);
        defer b_rows.deinit();

        const qw = quantize_mod.QuantizedWeight{
            .data = w_rows,
            .scales = s_rows,
            .biases = b_rows,
            .config = .{
                .bits = @intCast(self.embed_tokens.bits),
                .group_size = self.embed_tokens.group_size,
                .mode = .affine,
            },
            .original_shape = &.{},
        };
        var deq = try quantize_mod.dequantize(self.ctx, qw);
        defer deq.deinit();
        return ops.reshape(self.ctx, deq, &[_]i32{ 1, s, @intCast(self.cfg.hidden_size) });
    }

    /// Evaluates recurrent/KV states between prefill chunks to bound graph depth
    /// and peak memory on long prompts (8K/32K+ on 48 GB Macs).
    fn evalStates(self: *Qwen4ServingModel) !void {
        for (self.states) |*st| {
            if (st.gdn.conv_state) |a| try eval_mod.eval(a);
            if (st.gdn.ssm_state) |a| try eval_mod.eval(a);
            if (st.full.k_cache) |a| try eval_mod.eval(a);
            if (st.full.v_cache) |a| try eval_mod.eval(a);
            if (st.full.qsa.raw_k) |a| try eval_mod.eval(a);
            if (st.full.qsa.block_k) |a| try eval_mod.eval(a);
            if (st.ple) |*p| {
                if (p.conv_state) |a| try eval_mod.eval(a);
            }
        }
    }

    /// Runs `ids` through all 40 layers + final mixer + `lm_head`, returning
    /// `[1, S, vocab_size]` logits (or `[1, 1, vocab_size]` when `last_only` is true).
    /// Long prompts (`ids.len > 256` with `last_only == true` and `hook == null`)
    /// are automatically chunked by 256 tokens to bound graph size and RAM.
    pub fn forwardTokens(
        self: *Qwen4ServingModel,
        ids: []const u32,
        last_only: bool,
        hook: ?OracleHook,
    ) !Array {
        const chunk_size: usize = 256;
        if (last_only and hook == null and ids.len > chunk_size) {
            var pos: usize = 0;
            while (pos + chunk_size < ids.len) : (pos += chunk_size) {
                var dummy = try self.forwardChunk(ids[pos .. pos + chunk_size], true, null, false);
                dummy.deinit();
                try self.evalStates();
            }
            return self.forwardChunk(ids[pos..], true, null, true);
        }
        return self.forwardChunk(ids, last_only, hook, true);
    }

    /// Replaces `<|image_pad|>` positions in `h0` (`[1, S, H]`) with rows from
    /// `image_features` (`[1, total_pads, H]`) BEFORE 4-stream HC tiling.
    fn mergeVisionEmbeddings(
        self: *const Qwen4ServingModel,
        h0: Array,
        ids: []const u32,
        image_features: []const Array,
    ) !Array {
        const s: i32 = @intCast(ids.len);
        const h_dim: i32 = @intCast(self.cfg.hidden_size);
        const pad_id = self.cfg.image_token_id;

        var n_pads: usize = 0;
        for (ids) |id| {
            if (id == pad_id) n_pads += 1;
        }
        if (n_pads == 0 or image_features.len == 0) return ops.copy(self.ctx, h0);

        // Concatenate all image feature tensors along token axis 0 -> [total_pads, H]
        var feats_cat = if (image_features.len == 1)
            try ops.copy(self.ctx, image_features[0])
        else
            try shape_mod.concatenateAxis(self.ctx, image_features, 0);
        defer feats_cat.deinit();
        var feats_2d = try ops.reshape(self.ctx, feats_cat, &[_]i32{ @intCast(n_pads), h_dim });
        defer feats_2d.deinit();
        var feats_dt = try ops.astype(self.ctx, feats_2d, h0.dtype());
        defer feats_dt.deinit();

        // Build contiguous runs of text / image slices and concatenate along axis 1.
        var h0_2d = try ops.reshape(self.ctx, h0, &[_]i32{ s, h_dim });
        defer h0_2d.deinit();

        var pieces = std.ArrayList(Array).empty;
        defer {
            for (pieces.items) |*p| p.deinit();
            pieces.deinit(self.allocator);
        }

        var pos: usize = 0;
        var feat_pos: usize = 0;
        while (pos < ids.len) {
            const is_img = (ids[pos] == pad_id);
            const start = pos;
            while (pos < ids.len and (ids[pos] == pad_id) == is_img) : (pos += 1) {}
            const run_len = pos - start;
            if (is_img) {
                const sl = try ops.slice(
                    self.ctx,
                    feats_dt,
                    &[_]i32{ @intCast(feat_pos), 0 },
                    &[_]i32{ @intCast(feat_pos + run_len), h_dim },
                    &[_]i32{ 1, 1 },
                );
                try pieces.append(self.allocator, sl);
                feat_pos += run_len;
            } else {
                const sl = try ops.slice(
                    self.ctx,
                    h0_2d,
                    &[_]i32{ @intCast(start), 0 },
                    &[_]i32{ @intCast(pos), h_dim },
                    &[_]i32{ 1, 1 },
                );
                try pieces.append(self.allocator, sl);
            }
        }
        var merged_2d = try shape_mod.concatenateAxis(self.ctx, pieces.items, 0);
        defer merged_2d.deinit();
        return ops.reshape(self.ctx, merged_2d, &[_]i32{ 1, s, h_dim });
    }

    /// Multimodal prefill (P3): injects ViT features before HC tiling, applies
    /// interleaved 3D MRoPE to full-attention & QSA block keys, and stores
    /// `rope_delta` for subsequent decode steps.
    pub fn forwardVisionPrefill(
        self: *Qwen4ServingModel,
        ids: []const u32,
        image_features: []const Array,
        image_blocks: []const [3]i32,
    ) !Array {
        self.reset();

        var mrope_res = try qwen38_mrope.computePositionIds(
            self.allocator,
            ids,
            image_blocks,
            self.cfg.image_token_id,
            self.cfg.vision_start_token_id,
        );
        defer mrope_res.deinit(self.allocator);

        const pos_const = [3][]const i32{
            mrope_res.position_ids[0],
            mrope_res.position_ids[1],
            mrope_res.position_ids[2],
        };
        var mrope_tabs = try qsa_mod.buildMropeCosSin(
            self.allocator,
            pos_const,
            self.cfg.mrope_section,
            self.cfg.rotaryDims(),
            self.cfg.rope_theta,
        );
        defer mrope_tabs.deinit();

        // Block-start 3D MRoPE positions (every `compress_ratio` tokens) for QSA indexer.
        const r: usize = @intCast(self.cfg.indexer_compress_ratio);
        const n_blocks = ids.len / r;
        var block_mrope_opt: ?qsa_mod.MropeCosSin = null;
        defer if (block_mrope_opt) |*bm| bm.deinit();
        if (n_blocks > 0) {
            var bpos: [3][]i32 = undefined;
            var alloc_ch: usize = 0;
            errdefer for (bpos[0..alloc_ch]) |ch| self.allocator.free(ch);
            for (0..3) |ch| {
                bpos[ch] = try self.allocator.alloc(i32, n_blocks);
                alloc_ch += 1;
                for (0..n_blocks) |bi| {
                    bpos[ch][bi] = mrope_res.position_ids[ch][bi * r];
                }
            }
            defer for (bpos) |ch| self.allocator.free(ch);
            block_mrope_opt = try qsa_mod.buildMropeCosSin(
                self.allocator,
                .{ bpos[0], bpos[1], bpos[2] },
                self.cfg.mrope_section,
                self.cfg.rotaryDims(),
                self.cfg.rope_theta,
            );
        }

        var h0_text = try self.embedLookup(ids);
        defer h0_text.deinit();
        var h0 = try self.mergeVisionEmbeddings(h0_text, ids, image_features);
        defer h0.deinit();

        self.rope_delta = mrope_res.rope_delta;
        return self.forwardFromEmbed(h0, ids, true, null, true, mrope_tabs, block_mrope_opt, null);
    }

    fn forwardChunk(
        self: *Qwen4ServingModel,
        ids: []const u32,
        last_only: bool,
        hook: ?OracleHook,
        compute_logits: bool,
    ) !Array {
        var h0 = try self.embedLookup(ids); // [1, S, 2048]
        defer h0.deinit();
        return self.forwardFromEmbed(h0, ids, last_only, hook, compute_logits, null, null, null);
    }

    fn forwardFromEmbed(
        self: *Qwen4ServingModel,
        h0: Array,
        ids: []const u32,
        last_only: bool,
        hook: ?OracleHook,
        compute_logits: bool,
        mrope: ?qsa_mod.MropeCosSin,
        block_mrope: ?qsa_mod.MropeCosSin,
        tap: ?*HiddenTap,
    ) !Array {
        const s: i32 = @intCast(ids.len);
        if (hook) |hk| try hk.onTensor(hk.ctx_ptr, "embed", h0);

        var h = try ops.tile(self.ctx, h0, &[_]i32{ 1, 1, @intCast(self.cfg.hc_count) }); // [1, S, 8192]
        errdefer h.deinit();

        var tag_buf: [32]u8 = undefined;
        for (self.layers, 0..) |*layer, li| {
            // 1. Optional PLE (layer 1)
            if (layer.ple) |*ple| {
                const h_ple = try ple.forward(self.allocator, self.ctx, h, ids, &self.states[li].ple.?);
                h.deinit();
                h = h_ple;
            }

            // 2. Attention / GDN hyper-connection -> mixer -> combine
            var attn_mix = try layer.attn_hc.forward(self.ctx, h);
            defer attn_mix.deinit();
            // DFlash2 tap: layer `li`'s attn_hc mixed output is the tap for target `li - 1`
            if (tap) |t| try t.maybeCapture(self.ctx, li, attn_mix.mixed);

            var attn_out = switch (layer.mixer) {
                .linear => |*lin| try lin.forward(self.allocator, self.ctx, attn_mix.mixed, &self.states[li].gdn),
                .full => |*fa| try fa.forward(self.allocator, self.ctx, attn_mix.mixed, &self.states[li].full, self.rope_delta, mrope, block_mrope),
            };
            defer attn_out.deinit();

            const h_after_attn = try layer.attn_hc.combine(self.ctx, h, attn_out, attn_mix.inject.?);
            h.deinit();
            h = h_after_attn;

            // 3. MoE hyper-connection -> MoE -> combine
            var mlp_mix = try layer.mlp_hc.forward(self.ctx, h);
            defer mlp_mix.deinit();

            var moe_out = try layer.moe.forward(self.ctx, mlp_mix.mixed);
            defer moe_out.deinit();

            const h_after_mlp = try layer.mlp_hc.combine(self.ctx, h, moe_out, mlp_mix.inject.?);
            h.deinit();
            h = h_after_mlp;

            if (hook) |hk| {
                const tag = try std.fmt.bufPrint(&tag_buf, "layer_{d}", .{li});
                try hk.onTensor(hk.ctx_ptr, tag, h);
            }
        }

        if (!compute_logits) {
            return h;
        }

        // 4. Final hyper_connection_mixer (no final norm)
        var final_mix = try self.final_mixer.forward(self.ctx, h);
        h.deinit();
        defer final_mix.deinit();
        if (tap) |t| try t.maybeCapture(self.ctx, self.layers.len, final_mix.mixed);
        if (hook) |hk| try hk.onTensor(hk.ctx_ptr, "mixer", final_mix.mixed);

        if (last_only and s > 1) {
            var last_h = try ops.slice(
                self.ctx,
                final_mix.mixed,
                &[_]i32{ 0, s - 1, 0 },
                &[_]i32{ 1, s, @intCast(self.cfg.hidden_size) },
                &[_]i32{ 1, 1, 1 },
            );
            defer last_h.deinit();
            return self.lm_head.apply(self.ctx, last_h);
        }

        return self.lm_head.apply(self.ctx, final_mix.mixed);
    }
};
