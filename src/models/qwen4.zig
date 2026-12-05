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
const builtin = @import("builtin");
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
const qwen38_gdn = @import("qwen38_gdn.zig");
const verify_qmm = @import("verify_qmm.zig");
const qwen4_ane_mod = @import("../metal_infer/qwen4_ane.zig");
const ane_split_mod = @import("../metal_infer/ane_split.zig");
const q38_nv = @import("../metal_infer/qwen38_verify.zig");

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

fn padQuantLinearRows(ctx: EagerContext, ql: *QuantLinear, target_n: i32) !void {
    const cur_n = ql.weight.shape()[0];
    if (cur_n >= target_n) return;
    const pad_n = target_n - cur_n;
    const w_cols = ql.weight.shape()[1];
    var w_pad = try Array.zeros(ctx.allocator, &[_]i32{ pad_n, w_cols }, ql.weight.dtype());
    defer w_pad.deinit();
    const w_new = try shape_mod.concatenateAxis(ctx, &[_]Array{ ql.weight, w_pad }, 0);
    ql.weight.deinit();
    ql.weight = w_new;
    try ql.weight.eval();
    if (ql.scales) |*sc| {
        const s_cols = sc.shape()[1];
        var s_pad = try Array.zeros(ctx.allocator, &[_]i32{ pad_n, s_cols }, sc.dtype());
        defer s_pad.deinit();
        const s_new = try shape_mod.concatenateAxis(ctx, &[_]Array{ sc.*, s_pad }, 0);
        sc.deinit();
        sc.* = s_new;
        try sc.eval();
    }
    if (ql.biases) |*bi| {
        const b_cols = bi.shape()[1];
        var b_pad = try Array.zeros(ctx.allocator, &[_]i32{ pad_n, b_cols }, bi.dtype());
        defer b_pad.deinit();
        const b_new = try shape_mod.concatenateAxis(ctx, &[_]Array{ bi.*, b_pad }, 0);
        bi.deinit();
        bi.* = b_new;
        try bi.eval();
    }
}

fn loadHyperConnection(
    ctx: EagerContext,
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
    // Pad 260 -> 288 (multiple of 32) so verify_qmm sg8 engages on all 80 HC.down projections!
    if (has_inject and expected_down_rows == 260 and down.scales != null) {
        try padQuantLinearRows(ctx, &down, 288);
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
    in_proj_all: QuantLinear, // fused [qkv(8192), z(4096), a(32), b(32)] = [12352, 2048]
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
        self.in_proj_all.deinit();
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
        defer in_qkv.deinit();
        var in_z = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.linear_attn.in_proj_z", .{layer_idx}), gs, bits);
        defer in_z.deinit();
        var in_a = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.linear_attn.in_proj_a", .{layer_idx}), gs, bits);
        defer in_a.deinit();
        var in_b = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.linear_attn.in_proj_b", .{layer_idx}), gs, bits);
        defer in_b.deinit();
        var in_all = try concatQuantLinearMany(ctx, &[_]QuantLinear{ in_qkv, in_z, in_a, in_b }, 0);
        errdefer in_all.deinit();
        try in_all.weight.eval();
        if (in_all.scales) |*sc| try sc.eval();
        if (in_all.biases) |*bi| try bi.eval();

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
            .in_proj_all = in_all,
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

    pub fn forward(self: *const Qwen4LinearAttn, allocator: std.mem.Allocator, ctx: EagerContext, x: Array, state: *GdnState, vcache: ?*LayerVerifyCache) !Array {
        const sh = x.shape();
        const s: i32 = sh[1];

        var in_all = try self.in_proj_all.apply(ctx, x);
        defer in_all.deinit();
        return self.forwardWithInAll(allocator, ctx, in_all, s, state, vcache);
    }

    pub fn forwardWithInAll(self: *const Qwen4LinearAttn, allocator: std.mem.Allocator, ctx: EagerContext, in_all: Array, s: i32, state: *GdnState, vcache: ?*LayerVerifyCache) !Array {
        const dt = in_all.dtype();

        // Fast fused Metal GDN path (1 QMM + 5 fused kernels!)
        if (self.hk == 16 and self.hv == 32 and self.dk == 128 and self.dv == 128 and self.sigmoid_gate and dt == .bfloat16) {
            if (getQwen4GdnFtKernels()) |ft| {
                var s_arr = try Array.fromData(allocator, i32, &[_]i32{s}, &[_]i32{1});
                defer s_arr.deinit();

                var prev_conv_owned: ?Array = null;
                defer if (prev_conv_owned) |*pc| pc.deinit();
                const prev_conv = if (state.conv_state) |cs|
                    cs
                else blk: {
                    prev_conv_owned = try Array.zeros(allocator, &[_]i32{ 1, 3, self.qkv_dim }, dt);
                    break :blk prev_conv_owned.?;
                };

                // 1. Fused conv1d + silu + new_conv_state (reads in_all[0..8192])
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
                    for ([_]Array{ prev_conv, in_all, self.conv_w_f32, s_arr }) |inp|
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

                // 3. Fused wide simdgroup-per-row delta-rule scan with inline gates (zero-copy state!)
                var ssm_owned: ?Array = null;
                defer if (ssm_owned) |*so| so.deinit();
                const ssm = if (state.ssm_state) |ss|
                    ss
                else blk: {
                    ssm_owned = try Array.zeros(allocator, &[_]i32{ 1, self.hv, self.dv, self.dk }, .float32);
                    break :blk ssm_owned.?;
                };

                var y_f32: Array = undefined;
                var s_out: Array = undefined;
                if (s >= 16 and vcache == null) {
                    // Software-pipelined blocked-sequential GDN prefill kernel (qwen38_gdn_pipe.metal):
                    // ~5-7x faster than serial wide_scan on prefill chunks!
                    var g_arr: Array = undefined;
                    var beta_arr: Array = undefined;
                    {
                        const cfg = c.c.mlx_fast_metal_kernel_config_new();
                        defer c.c.mlx_fast_metal_kernel_config_free(cfg);
                        try c.check(c.c.mlx_fast_metal_kernel_config_set_grid(cfg, 32, s, 1));
                        try c.check(c.c.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
                        try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ s, 32 }, 2, c.c.MLX_FLOAT32));
                        try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ s, 32 }, 2, c.c.MLX_FLOAT32));
                        const in_v = c.c.mlx_vector_array_new();
                        defer _ = c.c.mlx_vector_array_free(in_v);
                        for ([_]Array{ in_all, self.neg_exp_a_log, self.dt_bias }) |inp|
                            try c.check(c.c.mlx_vector_array_append_value(in_v, inp.inner));
                        var out_v = c.c.mlx_vector_array_new();
                        defer _ = c.c.mlx_vector_array_free(out_v);
                        try c.check(c.c.mlx_fast_metal_kernel_apply(&out_v, ft.gates, in_v, cfg, ctx.stream.inner));
                        var h0 = c.c.mlx_array_new();
                        try c.check(c.c.mlx_vector_array_get(&h0, out_v, 0));
                        errdefer _ = c.c.mlx_array_free(h0);
                        var h1 = c.c.mlx_array_new();
                        try c.check(c.c.mlx_vector_array_get(&h1, out_v, 1));
                        g_arr = Array.fromHandle(h0);
                        beta_arr = Array.fromHandle(h1);
                    }
                    defer g_arr.deinit();
                    defer beta_arr.deinit();

                    var q3 = try ops.reshape(ctx, q_norm, &[_]i32{ s, 16, 128 });
                    defer q3.deinit();
                    var k3 = try ops.reshape(ctx, k_norm, &[_]i32{ s, 16, 128 });
                    defer k3.deinit();
                    var v3 = try ops.reshape(ctx, v_f32, &[_]i32{ s, 32, 128 });
                    defer v3.deinit();
                    var ssm3 = try ops.reshape(ctx, ssm, &[_]i32{ 32, 128, 128 });
                    defer ssm3.deinit();

                    if (try qwen38_gdn.deltaRulePrefillPipelined(ctx, ssm3, k3, v3, beta_arr, g_arr, q3, 16, 32, 128)) |pipe| {
                        defer pipe.y.deinit();
                        defer pipe.s_new.deinit();
                        y_f32 = try ops.reshape(ctx, pipe.y, &[_]i32{ 1, s, 32, 128 });
                        errdefer y_f32.deinit();
                        s_out = try ops.reshape(ctx, pipe.s_new, &[_]i32{ 1, 32, 128, 128 });
                    } else {
                        const wide = (try runQwen4GdnWide(allocator, ctx, q_norm, k_norm, v_f32, in_all, self.neg_exp_a_log, self.dt_bias, ssm, s)) orelse return error.MlxError;
                        y_f32 = wide.y;
                        s_out = wide.s_out;
                    }
                } else {
                    const wide = (try runQwen4GdnWide(allocator, ctx, q_norm, k_norm, v_f32, in_all, self.neg_exp_a_log, self.dt_bias, ssm, s)) orelse return error.MlxError;
                    y_f32 = wide.y;
                    s_out = wide.s_out;
                }
                if (vcache) |vc| {
                    vc.q_norm = try retainArray(q_norm);
                    vc.k_norm = try retainArray(k_norm);
                    vc.v_f32 = try retainArray(v_f32);
                    vc.in_all = try retainArray(in_all);
                }
                if (state.ssm_state) |*old| old.deinit();
                state.ssm_state = s_out;
                defer y_f32.deinit();

                // 5. Fused output gated RMSNorm (reads z directly from in_all[8192..12288])
                var flat: Array = undefined;
                {
                    const cfg = c.c.mlx_fast_metal_kernel_config_new();
                    defer c.c.mlx_fast_metal_kernel_config_free(cfg);
                    try c.check(c.c.mlx_fast_metal_kernel_config_set_grid(cfg, 128, 32, s));
                    try c.check(c.c.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
                    try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ 1, s, 4096 }, 3, c.c.MLX_BFLOAT16));
                    const in_v = c.c.mlx_vector_array_new();
                    defer _ = c.c.mlx_vector_array_free(in_v);
                    for ([_]Array{ y_f32, in_all, self.norm_w }) |inp|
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
        return error.UnsupportedGdnShape;
    }
};

const qwen4_full_out_gate_src =
    \\    const uint d = thread_position_in_grid.x;
    \\    const uint h = thread_position_in_grid.y;
    \\    const uint s = thread_position_in_grid.z;
    \\    const uint S = (uint)s_len[0];
    \\    bfloat16_t a = attn[(h * S + s) * 256 + d];
    \\    float g = float(all_proj[s * 9792 + h * 512 + 256 + d]);
    \\    bfloat16_t gs = bfloat16_t(1.0f / (1.0f + metal::exp(-g)));
    \\    out[(s * 16 + h) * 256 + d] = bfloat16_t(float(a) * float(gs));
    \\
;

const qwen4_gdn_conv_silu_src =
    \\    const uint ch = thread_position_in_grid.x;
    \\    const uint t = thread_position_in_grid.y;
    \\    const uint S = (uint)s_len[0];
    \\    float acc = 0.0f;
    \\    for (uint j = 0; j < 4; ++j) {
    \\        uint idx = t + j;
    \\        float x = (idx < 3) ? float(prev_conv[idx * 8192 + ch]) : float(in_all[(idx - 3) * 12352 + ch]);
    \\        acc += x * conv_w[j * 8192 + ch];
    \\    }
    \\    float xf = float(bfloat16_t(acc));
    \\    qkv_silu[t * 8192 + ch] = bfloat16_t(xf / (1.0f + metal::exp(-xf)));
    \\    if (t == S - 1) {
    \\        for (uint r = 0; r < 3; ++r) {
    \\            uint idx = S + r;
    \\            new_conv[r * 8192 + ch] = (idx < 3) ? prev_conv[idx * 8192 + ch] : in_all[(idx - 3) * 12352 + ch];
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
    \\    bfloat16_t b_sig = bfloat16_t(1.0f / (1.0f + metal::exp(-float(in_all[t * 12352 + 12320 + h]))));
    \\    beta_out[idx] = float(b_sig);
    \\    float ap = float(in_all[t * 12352 + 12288 + h]) + dt_bias[h];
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
    \\    float zf = float(in_all[t * 12352 + 8192 + h * 128 + d]);
    \\    float zg = 1.0f / (1.0f + metal::exp(-zf));
    \\    out[idx] = bfloat16_t(yn * zg);
    \\
;

const GdnFrontTailKernels = struct {
    conv_silu: c.c.mlx_fast_metal_kernel,
    norm_qk_split: c.c.mlx_fast_metal_kernel,
    gates: c.c.mlx_fast_metal_kernel,
    out_gate: c.c.mlx_fast_metal_kernel,
    full_out_gate: c.c.mlx_fast_metal_kernel,
};

var qwen4_gdn_ft_kernels: ?GdnFrontTailKernels = null;
var qwen4_gdn_ft_broken: bool = false;
var qwen4_s1_arr: ?Array = null;

fn getS1Arr(allocator: std.mem.Allocator) !Array {
    if (qwen4_s1_arr) |a| return a;
    const a = try Array.fromData(allocator, i32, &[_]i32{1}, &[_]i32{1});
    qwen4_s1_arr = a;
    return a;
}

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
    const k1 = buildMlxKernel("qwen4_gdn_conv_silu", &.{ "prev_conv", "in_all", "conv_w", "s_len" }, &.{ "qkv_silu", "new_conv" }, qwen4_gdn_conv_silu_src) catch {
        qwen4_gdn_ft_broken = true;
        return null;
    };
    const k2 = buildMlxKernel("qwen4_gdn_norm_qk_split", &.{"qkv_silu"}, &.{ "q_out", "k_out", "v_out" }, qwen4_gdn_norm_qk_split_src) catch {
        qwen4_gdn_ft_broken = true;
        return null;
    };
    const k3 = buildMlxKernel("qwen4_gdn_gates", &.{ "in_all", "neg_exp_a", "dt_bias" }, &.{ "g_out", "beta_out" }, qwen4_gdn_gates_src) catch {
        qwen4_gdn_ft_broken = true;
        return null;
    };
    const k4 = buildMlxKernel("qwen4_gdn_out_gate", &.{ "y_f32", "in_all", "norm_w" }, &.{"out"}, qwen4_gdn_out_gate_src) catch {
        qwen4_gdn_ft_broken = true;
        return null;
    };
    const k5 = buildMlxKernel("qwen4_full_out_gate", &.{ "attn", "all_proj", "s_len" }, &.{"out"}, qwen4_full_out_gate_src) catch {
        qwen4_gdn_ft_broken = true;
        return null;
    };
    qwen4_gdn_ft_kernels = .{ .conv_silu = k1, .norm_qk_split = k2, .gates = k3, .out_gate = k4, .full_out_gate = k5 };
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
    \\    const float nea = neg_exp_a[h];
    \\    const float dtb = dt_bias[h];
    \\    const device metal::float4* srow_in = (const device metal::float4*)(s_in + (h * 128 + dv) * 128);
    \\    device metal::float4* srow_out = (device metal::float4*)(s_out + (h * 128 + dv) * 128);
    \\    metal::float4 s = srow_in[lane];
    \\    for (uint t = 0; t < S; ++t) {
    \\        const device metal::float4* k4 = (const device metal::float4*)(k + (t * 16 + hk) * 128);
    \\        const device metal::float4* q4 = (const device metal::float4*)(q + (t * 16 + hk) * 128);
    \\        bfloat16_t b_sig = bfloat16_t(1.0f / (1.0f + metal::exp(-float(in_all[t * 12352 + 12320 + h]))));
    \\        const float bh = float(b_sig);
    \\        float ap = float(in_all[t * 12352 + 12288 + h]) + dtb;
    \\        float sp = (ap > 20.0f) ? ap : metal::log(1.0f + metal::exp(ap));
    \\        const float gh = metal::exp(nea * sp);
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
    const in_names = [_][*:0]const u8{ "q", "k", "v", "in_all", "neg_exp_a", "dt_bias", "s_in", "s_len" };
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
    in_all: Array,
    neg_exp_a: Array,
    dt_bias: Array,
    s_in: Array,
    s_len: i32,
) !?GdnWideOut {
    const kernel = getQwen4GdnWideKernel(allocator) orelse return null;
    var s_arr_owned: ?Array = null;
    defer if (s_arr_owned) |*a| a.deinit();
    const s_arr = if (s_len == 1)
        try getS1Arr(allocator)
    else blk: {
        s_arr_owned = try Array.fromData(allocator, i32, &[_]i32{s_len}, &[_]i32{1});
        break :blk s_arr_owned.?;
    };

    const cfg = c.c.mlx_fast_metal_kernel_config_new();
    defer c.c.mlx_fast_metal_kernel_config_free(cfg);
    try c.check(c.c.mlx_fast_metal_kernel_config_set_grid(cfg, 32, 128, 32));
    try c.check(c.c.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 4, 1));
    try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ 1, s_len, 32, 128 }, 4, c.c.MLX_FLOAT32));
    try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ 1, 32, 128, 128 }, 4, c.c.MLX_FLOAT32));

    const input_vec = c.c.mlx_vector_array_new();
    defer _ = c.c.mlx_vector_array_free(input_vec);
    for ([_]Array{ q, k, v, in_all, neg_exp_a, dt_bias, s_in, s_arr }) |inp| {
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

var qwen4_kv_bits_cached: i8 = -1;
fn useQ8Kv() bool {
    if (qwen4_kv_bits_cached < 0) {
        qwen4_kv_bits_cached = if (std.c.getenv("DMLX_QWEN4_KV_BITS")) |v|
            if (std.mem.eql(u8, std.mem.span(v), "8")) @as(i8, 1) else @as(i8, 0)
        else
            @as(i8, 0);
    }
    return qwen4_kv_bits_cached == 1;
}

pub const FullAttnState = struct {
    k_cache: ?Array = null, // [1, Hkv, kv_cap, D] bf16 pre-allocated slab
    v_cache: ?Array = null, // [1, Hkv, kv_cap, D] bf16 pre-allocated slab
    // Optional 8-bit affine QSA KV slabs (DMLX_QWEN4_KV_BITS=8, group_size=64, -46.88% KV RAM)
    k_q: ?Array = null, // [1, Hkv, kv_cap, D/4] uint32
    k_s: ?Array = null, // [1, Hkv, kv_cap, D/64] bf16
    k_b: ?Array = null, // [1, Hkv, kv_cap, D/64] bf16
    v_q: ?Array = null, // [1, Hkv, kv_cap, D/4] uint32
    v_s: ?Array = null, // [1, Hkv, kv_cap, D/64] bf16
    v_b: ?Array = null, // [1, Hkv, kv_cap, D/64] bf16
    kv_cap: i32 = 0,
    qsa: qsa_mod.QsaIndexerState = .{},
    offset: i32 = 0,

    pub fn deinit(self: *FullAttnState) void {
        if (self.k_cache) |*k| k.deinit();
        if (self.v_cache) |*v| v.deinit();
        if (self.k_q) |*a| a.deinit();
        if (self.k_s) |*a| a.deinit();
        if (self.k_b) |*a| a.deinit();
        if (self.v_q) |*a| a.deinit();
        if (self.v_s) |*a| a.deinit();
        if (self.v_b) |*a| a.deinit();
        self.qsa.deinit();
        self.k_cache = null;
        self.v_cache = null;
        self.k_q = null;
        self.k_s = null;
        self.k_b = null;
        self.v_q = null;
        self.v_s = null;
        self.v_b = null;
        self.kv_cap = 0;
        self.offset = 0;
    }
};

pub const Qwen4FullAttn = struct {
    qkv_idx_proj: QuantLinear, // fused [q(8192), k(512), v(512), idx_qk(576)] = [9792, 2048]
    o_proj: QuantLinear,
    q_norm: Array, // [D] bf16
    k_norm: Array, // [D] bf16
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
        self.qkv_idx_proj.deinit();
        self.o_proj.deinit();
        self.q_norm.deinit();
        self.k_norm.deinit();
        self.indexer_q_norm.deinit();
        self.indexer_k_norm.deinit();
    }

    pub fn load(ctx: EagerContext, index: *safetensors_reader.TensorIndex, layer_idx: u32, cfg: *const Qwen4Config) !Qwen4FullAttn {
        const gs: i32 = @intCast(cfg.quant_group_size);
        const bits: i32 = @intCast(cfg.quant_bits_default);
        var buf: [256]u8 = undefined;

        var q_proj = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.q_proj", .{layer_idx}), gs, bits);
        defer q_proj.deinit();
        var k_proj = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.k_proj", .{layer_idx}), gs, bits);
        defer k_proj.deinit();
        var v_proj = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.v_proj", .{layer_idx}), gs, bits);
        defer v_proj.deinit();
        var idx_qk = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.indexer.index_qk_proj", .{layer_idx}), gs, bits);
        defer idx_qk.deinit();

        var qkv_idx = try concatQuantLinearMany(ctx, &[_]QuantLinear{ q_proj, k_proj, v_proj, idx_qk }, 0);
        errdefer qkv_idx.deinit();
        try qkv_idx.weight.eval();
        if (qkv_idx.scales) |*sc| try sc.eval();
        if (qkv_idx.biases) |*bi| try bi.eval();

        var o_proj = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.o_proj", .{layer_idx}), gs, bits);
        errdefer o_proj.deinit();
        var q_norm = try loadRequired(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.q_norm.weight", .{layer_idx}));
        errdefer q_norm.deinit();
        var k_norm = try loadRequired(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.k_norm.weight", .{layer_idx}));
        errdefer k_norm.deinit();
        var idx_qn = try loadRequired(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.indexer.q_layernorm.weight", .{layer_idx}));
        errdefer idx_qn.deinit();
        var idx_kn = try loadRequired(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.indexer.k_layernorm.weight", .{layer_idx}));
        errdefer idx_kn.deinit();

        return .{
            .qkv_idx_proj = qkv_idx,
            .o_proj = o_proj,
            .q_norm = q_norm,
            .k_norm = k_norm,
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

        // Single fused QMM for q, k, v, indexer_qk
        var all_proj = try self.qkv_idx_proj.apply(ctx, x);
        defer all_proj.deinit();

        const q_w = self.n_heads * self.head_dim * 2;
        const kv_w = self.n_kv_heads * self.head_dim;
        const idx_w = (self.idx_n_heads + 1) * self.idx_head_dim;

        var qg_raw = try ops.slice(ctx, all_proj, &[_]i32{ 0, 0, 0 }, &[_]i32{ 1, s, q_w }, &[_]i32{ 1, 1, 1 });
        defer qg_raw.deinit();
        var qg = try ops.reshape(ctx, qg_raw, &[_]i32{ 1, s, self.n_heads, self.head_dim * 2 });
        defer qg.deinit();

        var q_pre = try ops.slice(ctx, qg, &[_]i32{ 0, 0, 0, 0 }, &[_]i32{ 1, s, self.n_heads, self.head_dim }, &[_]i32{ 1, 1, 1, 1 });
        defer q_pre.deinit();
        var gate_4 = try ops.slice(ctx, qg, &[_]i32{ 0, 0, 0, self.head_dim }, &[_]i32{ 1, s, self.n_heads, self.head_dim * 2 }, &[_]i32{ 1, 1, 1, 1 });
        defer gate_4.deinit();

        var k_raw = try ops.slice(ctx, all_proj, &[_]i32{ 0, 0, q_w }, &[_]i32{ 1, s, q_w + kv_w }, &[_]i32{ 1, 1, 1 });
        defer k_raw.deinit();
        var k_pre = try ops.reshape(ctx, k_raw, &[_]i32{ 1, s, self.n_kv_heads, self.head_dim });
        defer k_pre.deinit();

        var v_raw = try ops.slice(ctx, all_proj, &[_]i32{ 0, 0, q_w + kv_w }, &[_]i32{ 1, s, q_w + kv_w * 2 }, &[_]i32{ 1, 1, 1 });
        defer v_raw.deinit();
        var v_4 = try ops.reshape(ctx, v_raw, &[_]i32{ 1, s, self.n_kv_heads, self.head_dim });
        defer v_4.deinit();

        var idx_qk = try ops.slice(ctx, all_proj, &[_]i32{ 0, 0, q_w + kv_w * 2 }, &[_]i32{ 1, s, q_w + kv_w * 2 + idx_w }, &[_]i32{ 1, 1, 1 });
        defer idx_qk.deinit();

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

        // Update pre-allocated KV slab in-place (zero concatenateAxis copies!)
        const need = state.offset + s;
        const q8_kv = useQ8Kv();
        if (q8_kv) {
            const qcfg: quantize_mod.QuantConfig = .{ .bits = 8, .group_size = 64, .mode = .affine };
            var kq = try quantize_mod.quantize(ctx, k_rope, qcfg);
            defer {
                kq.data.deinit();
                kq.scales.deinit();
                kq.biases.deinit();
            }
            var vq = try quantize_mod.quantize(ctx, v_t, qcfg);
            defer {
                vq.data.deinit();
                vq.scales.deinit();
                vq.biases.deinit();
            }
            const q_d = @divExact(self.head_dim, 4);
            const g_d = @divExact(self.head_dim, 64);
            if (state.k_q == null or need > state.kv_cap) {
                var new_cap: i32 = if (state.kv_cap == 0) 512 else state.kv_cap * 2;
                while (new_cap < need) new_cap *= 2;
                var nkq = try Array.zeros(allocator, &[_]i32{ 1, self.n_kv_heads, new_cap, q_d }, kq.data.dtype());
                errdefer nkq.deinit();
                var nks = try Array.zeros(allocator, &[_]i32{ 1, self.n_kv_heads, new_cap, g_d }, kq.scales.dtype());
                errdefer nks.deinit();
                var nkb = try Array.zeros(allocator, &[_]i32{ 1, self.n_kv_heads, new_cap, g_d }, kq.biases.dtype());
                errdefer nkb.deinit();
                var nvq = try Array.zeros(allocator, &[_]i32{ 1, self.n_kv_heads, new_cap, q_d }, vq.data.dtype());
                errdefer nvq.deinit();
                var nvs = try Array.zeros(allocator, &[_]i32{ 1, self.n_kv_heads, new_cap, g_d }, vq.scales.dtype());
                errdefer nvs.deinit();
                var nvb = try Array.zeros(allocator, &[_]i32{ 1, self.n_kv_heads, new_cap, g_d }, vq.biases.dtype());
                errdefer nvb.deinit();
                if (state.k_q) |*okq| {
                    if (state.offset > 0) {
                        const s0 = [_]i32{ 0, 0, 0, 0 };
                        const st = [_]i32{ 1, 1, 1, 1 };
                        const eq = [_]i32{ 1, self.n_kv_heads, state.offset, q_d };
                        const eg = [_]i32{ 1, self.n_kv_heads, state.offset, g_d };
                        inline for (.{
                            .{ &nkq, okq.*, &eq },
                            .{ &nks, state.k_s.?, &eg },
                            .{ &nkb, state.k_b.?, &eg },
                            .{ &nvq, state.v_q.?, &eq },
                            .{ &nvs, state.v_s.?, &eg },
                            .{ &nvb, state.v_b.?, &eg },
                        }) |pair| {
                            var ov = try ops.slice(ctx, pair[1], &s0, pair[2], &st);
                            defer ov.deinit();
                            const up = try shape_mod.sliceUpdate(ctx, pair[0].*, ov, &s0, pair[2], &st);
                            pair[0].*.deinit();
                            pair[0].* = up;
                        }
                    }
                    okq.deinit();
                    state.k_s.?.deinit();
                    state.k_b.?.deinit();
                    state.v_q.?.deinit();
                    state.v_s.?.deinit();
                    state.v_b.?.deinit();
                }
                state.k_q = nkq;
                state.k_s = nks;
                state.k_b = nkb;
                state.v_q = nvq;
                state.v_s = nvs;
                state.v_b = nvb;
                state.kv_cap = new_cap;
            }
            const ss = [_]i32{ 0, 0, state.offset, 0 };
            const st = [_]i32{ 1, 1, 1, 1 };
            const eq = [_]i32{ 1, self.n_kv_heads, need, q_d };
            const eg = [_]i32{ 1, self.n_kv_heads, need, g_d };
            inline for (.{
                .{ &state.k_q, kq.data, &eq },
                .{ &state.k_s, kq.scales, &eg },
                .{ &state.k_b, kq.biases, &eg },
                .{ &state.v_q, vq.data, &eq },
                .{ &state.v_s, vq.scales, &eg },
                .{ &state.v_b, vq.biases, &eg },
            }) |pair| {
                const up = try shape_mod.sliceUpdate(ctx, pair[0].*.?, pair[1], &ss, pair[2], &st);
                pair[0].*.?.deinit();
                pair[0].* = up;
            }
        } else {
            if (state.k_cache == null or need > state.kv_cap) {
                var new_cap: i32 = if (state.kv_cap == 0) 512 else state.kv_cap * 2;
                while (new_cap < need) new_cap *= 2;
                var nk = try Array.zeros(allocator, &[_]i32{ 1, self.n_kv_heads, new_cap, self.head_dim }, dt);
                errdefer nk.deinit();
                var nv = try Array.zeros(allocator, &[_]i32{ 1, self.n_kv_heads, new_cap, self.head_dim }, dt);
                errdefer nv.deinit();
                if (state.k_cache) |*old_k| {
                    if (state.offset > 0) {
                        var ok_v = try ops.slice(ctx, old_k.*, &[_]i32{ 0, 0, 0, 0 }, &[_]i32{ 1, self.n_kv_heads, state.offset, self.head_dim }, &[_]i32{ 1, 1, 1, 1 });
                        defer ok_v.deinit();
                        const uk = try shape_mod.sliceUpdate(ctx, nk, ok_v, &[_]i32{ 0, 0, 0, 0 }, &[_]i32{ 1, self.n_kv_heads, state.offset, self.head_dim }, &[_]i32{ 1, 1, 1, 1 });
                        nk.deinit();
                        nk = uk;
                        var ov_v = try ops.slice(ctx, state.v_cache.?, &[_]i32{ 0, 0, 0, 0 }, &[_]i32{ 1, self.n_kv_heads, state.offset, self.head_dim }, &[_]i32{ 1, 1, 1, 1 });
                        defer ov_v.deinit();
                        const uv = try shape_mod.sliceUpdate(ctx, nv, ov_v, &[_]i32{ 0, 0, 0, 0 }, &[_]i32{ 1, self.n_kv_heads, state.offset, self.head_dim }, &[_]i32{ 1, 1, 1, 1 });
                        nv.deinit();
                        nv = uv;
                    }
                    old_k.deinit();
                    state.v_cache.?.deinit();
                }
                state.k_cache = nk;
                state.v_cache = nv;
                state.kv_cap = new_cap;
            }
            const up_k = try shape_mod.sliceUpdate(ctx, state.k_cache.?, k_rope, &[_]i32{ 0, 0, state.offset, 0 }, &[_]i32{ 1, self.n_kv_heads, need, self.head_dim }, &[_]i32{ 1, 1, 1, 1 });
            state.k_cache.?.deinit();
            state.k_cache = up_k;
            const up_v = try shape_mod.sliceUpdate(ctx, state.v_cache.?, v_t, &[_]i32{ 0, 0, state.offset, 0 }, &[_]i32{ 1, self.n_kv_heads, need, self.head_dim }, &[_]i32{ 1, 1, 1, 1 });
            state.v_cache.?.deinit();
            state.v_cache = up_v;
        }
        state.offset = need;

        // Always update QSA indexer raw keys + incremental compressed block keys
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
        var k_view: Array = undefined;
        var v_view: Array = undefined;
        if (q8_kv) {
            const q_d = @divExact(self.head_dim, 4);
            const g_d = @divExact(self.head_dim, 64);
            const s0 = [_]i32{ 0, 0, 0, 0 };
            const st = [_]i32{ 1, 1, 1, 1 };
            const eq = [_]i32{ 1, self.n_kv_heads, kv_len, q_d };
            const eg = [_]i32{ 1, self.n_kv_heads, kv_len, g_d };
            var kqv = try ops.slice(ctx, state.k_q.?, &s0, &eq, &st);
            defer kqv.deinit();
            var ksv = try ops.slice(ctx, state.k_s.?, &s0, &eg, &st);
            defer ksv.deinit();
            var kbv = try ops.slice(ctx, state.k_b.?, &s0, &eg, &st);
            defer kbv.deinit();
            var vqv = try ops.slice(ctx, state.v_q.?, &s0, &eq, &st);
            defer vqv.deinit();
            var vsv = try ops.slice(ctx, state.v_s.?, &s0, &eg, &st);
            defer vsv.deinit();
            var vbv = try ops.slice(ctx, state.v_b.?, &s0, &eg, &st);
            defer vbv.deinit();
            const qcfg: quantize_mod.QuantConfig = .{ .bits = 8, .group_size = 64, .mode = .affine };
            var kd = try quantize_mod.dequantize(ctx, .{ .data = kqv, .scales = ksv, .biases = kbv, .config = qcfg, .original_shape = &.{} });
            errdefer kd.deinit();
            var vd = try quantize_mod.dequantize(ctx, .{ .data = vqv, .scales = vsv, .biases = vbv, .config = qcfg, .original_shape = &.{} });
            errdefer vd.deinit();
            k_view = if (kd.dtype() == dt) kd else blk_kd: {
                defer kd.deinit();
                break :blk_kd try ops.astype(ctx, kd, dt);
            };
            v_view = if (vd.dtype() == dt) vd else blk_vd: {
                defer vd.deinit();
                break :blk_vd try ops.astype(ctx, vd, dt);
            };
        } else {
            k_view = try ops.slice(ctx, state.k_cache.?, &[_]i32{ 0, 0, 0, 0 }, &[_]i32{ 1, self.n_kv_heads, kv_len, self.head_dim }, &[_]i32{ 1, 1, 1, 1 });
            v_view = try ops.slice(ctx, state.v_cache.?, &[_]i32{ 0, 0, 0, 0 }, &[_]i32{ 1, self.n_kv_heads, kv_len, self.head_dim }, &[_]i32{ 1, 1, 1, 1 });
        }
        defer k_view.deinit();
        defer v_view.deinit();

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim)));
        var attn = if (kv_len <= self.idx_budget) blk: {
            const mask_mode: []const u8 = if (s > 1) "causal" else "";
            break :blk try fast_mod.scaledDotProductAttention(
                ctx,
                q_rope,
                k_view,
                v_view,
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
                k_view,
                v_view,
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

        if (self.n_heads == 16 and self.head_dim == 256 and dt == .bfloat16) {
            if (getQwen4GdnFtKernels()) |ft| {
                var s_arr_owned: ?Array = null;
                defer if (s_arr_owned) |*a| a.deinit();
                const s_arr = if (s == 1)
                    try getS1Arr(allocator)
                else blk: {
                    s_arr_owned = try Array.fromData(allocator, i32, &[_]i32{s}, &[_]i32{1});
                    break :blk s_arr_owned.?;
                };
                const cfg = c.c.mlx_fast_metal_kernel_config_new();
                defer c.c.mlx_fast_metal_kernel_config_free(cfg);
                try c.check(c.c.mlx_fast_metal_kernel_config_set_grid(cfg, 256, 16, s));
                try c.check(c.c.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
                try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ 1, s, 4096 }, 3, c.c.MLX_BFLOAT16));
                const in_v = c.c.mlx_vector_array_new();
                defer _ = c.c.mlx_vector_array_free(in_v);
                for ([_]Array{ attn, all_proj, s_arr }) |inp|
                    try c.check(c.c.mlx_vector_array_append_value(in_v, inp.inner));
                var out_v = c.c.mlx_vector_array_new();
                defer _ = c.c.mlx_vector_array_free(out_v);
                try c.check(c.c.mlx_fast_metal_kernel_apply(&out_v, ft.full_out_gate, in_v, cfg, ctx.stream.inner));
                var h0 = c.c.mlx_array_new();
                try c.check(c.c.mlx_vector_array_get(&h0, out_v, 0));
                var gated = Array.fromHandle(h0);
                defer gated.deinit();
                return self.o_proj.apply(ctx, gated);
            }
        }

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
const qwen4_router_topk8_src =
    \\    const uint lane = thread_position_in_threadgroup.x;
    \\    const uint s = threadgroup_position_in_grid.y;
    \\    float vals[8];
    \\    uint idxs[8];
    \\    for (uint i = 0; i < 8; ++i) {
    \\        uint idx = lane + i * 32;
    \\        vals[i] = float(logits[s * 256 + idx]);
    \\        idxs[i] = idx;
    \\    }
    \\    float top_v[8];
    \\    uint top_i[8];
    \\    for (uint k = 0; k < 8; ++k) {
    \\        float lmax = -1e38f;
    \\        uint lpos = 0;
    \\        for (uint i = 0; i < 8; ++i) {
    \\            if (vals[i] > lmax) { lmax = vals[i]; lpos = i; }
    \\        }
    \\        float gmax = metal::simd_max(lmax);
    \\        uint cand = (lmax == gmax) ? idxs[lpos] : 0xFFFFFFFFu;
    \\        uint winner = metal::simd_min(cand);
    \\        top_v[k] = gmax;
    \\        top_i[k] = winner;
    \\        if (idxs[lpos] == winner) {
    \\            vals[lpos] = -1e38f;
    \\        }
    \\    }
    \\    float e = (lane < 8) ? metal::exp(top_v[lane] - top_v[0]) : 0.0f;
    \\    float denom = metal::simd_sum(e);
    \\    if (lane < 8) {
    \\        top_idx[s * 8 + lane] = top_i[lane];
    \\        top_w[s * 8 + lane] = e / denom;
    \\    }
    \\
;

const qwen4_swiglu_split_src =
    \\    const uint d = thread_position_in_grid.x;
    \\    const uint n = thread_position_in_grid.y;
    \\    float g = float(gu[n * 1024 + d]);
    \\    bfloat16_t ga = bfloat16_t(g / (1.0f + metal::exp(-g)));
    \\    out[n * 512 + d] = bfloat16_t(float(ga) * float(gu[n * 1024 + 512 + d]));
    \\
;

const qwen4_swiglu_split_sh_src =
    \\    const uint d = thread_position_in_grid.x;
    \\    const uint n = thread_position_in_grid.y;
    \\    float g = float(gu[n * 1056 + d]);
    \\    bfloat16_t ga = bfloat16_t(g / (1.0f + metal::exp(-g)));
    \\    out[n * 512 + d] = bfloat16_t(float(ga) * float(gu[n * 1056 + 512 + d]));
    \\
;

const qwen4_moe_combine_src =
    \\    const uint d = thread_position_in_grid.x;
    \\    const uint s = thread_position_in_grid.y;
    \\    float acc = 0.0f;
    \\    for (uint k = 0; k < 8; ++k) {
    \\        acc += float(d_out[(s * 8 + k) * 2048 + d]) * weights_f32[s * 8 + k];
    \\    }
    \\    float seg = float(bfloat16_t(1.0f / (1.0f + metal::exp(-float(sh_gus[s * 1056 + 1024])))));
    \\    bfloat16_t sh_g = bfloat16_t(float(sh_out[s * 2048 + d]) * seg);
    \\    out[s * 2048 + d] = bfloat16_t(float(bfloat16_t(acc)) + float(sh_g));
    \\
;

const qwen4_moe_combine_ane_src =
    \\    uint d = thread_position_in_grid.x;
    \\    uint s = thread_position_in_grid.y;
    \\    float acc = 0.0f;
    \\    for (uint k = 0; k < 8; ++k) {
    \\        acc += float(d_out[(s * 8 + k) * 2048 + d]) * weights_f32[s * 8 + k];
    \\    }
    \\    float sh_val = float(y_sh[(size_t)d * 1024u + s]);
    \\    out[s * 2048 + d] = bfloat16_t(float(bfloat16_t(acc)) + sh_val);
    \\
;

const MoeKernels = struct {
    router_topk8: c.c.mlx_fast_metal_kernel,
    swiglu_split: c.c.mlx_fast_metal_kernel,
    swiglu_split_sh: c.c.mlx_fast_metal_kernel,
    moe_combine: c.c.mlx_fast_metal_kernel,
    moe_combine_ane: c.c.mlx_fast_metal_kernel,
};

var qwen4_moe_kernels: ?MoeKernels = null;
var qwen4_moe_kernels_broken: bool = false;

fn getQwen4MoeKernels() ?MoeKernels {
    if (qwen4_moe_kernels_broken) return null;
    if (qwen4_moe_kernels) |k| return k;
    const k0 = buildMlxKernel("qwen4_router_topk8", &.{"logits"}, &.{ "top_idx", "top_w" }, qwen4_router_topk8_src) catch {
        qwen4_moe_kernels_broken = true;
        return null;
    };
    const k1 = buildMlxKernel("qwen4_swiglu_split", &.{"gu"}, &.{"out"}, qwen4_swiglu_split_src) catch {
        qwen4_moe_kernels_broken = true;
        return null;
    };
    const k1b = buildMlxKernel("qwen4_swiglu_split_sh", &.{"gu"}, &.{"out"}, qwen4_swiglu_split_sh_src) catch {
        qwen4_moe_kernels_broken = true;
        return null;
    };
    const k2 = buildMlxKernel("qwen4_moe_combine", &.{ "d_out", "weights_f32", "sh_out", "sh_gus" }, &.{"out"}, qwen4_moe_combine_src) catch {
        qwen4_moe_kernels_broken = true;
        return null;
    };
    const k3 = buildMlxKernel("qwen4_moe_combine_ane", &.{ "d_out", "weights_f32", "y_sh" }, &.{"out"}, qwen4_moe_combine_ane_src) catch {
        qwen4_moe_kernels_broken = true;
        return null;
    };
    qwen4_moe_kernels = .{ .router_topk8 = k0, .swiglu_split = k1, .swiglu_split_sh = k1b, .moe_combine = k2, .moe_combine_ane = k3 };
    return qwen4_moe_kernels.?;
}

fn concatQuantLinearMany(ctx: EagerContext, items: []const QuantLinear, axis: i32) !QuantLinear {
    var ws: [8]Array = undefined;
    var scs: [8]Array = undefined;
    var bis: [8]Array = undefined;
    const n = items.len;
    for (items, 0..) |it, i| {
        ws[i] = it.weight;
        if (it.scales) |s| scs[i] = s;
        if (it.biases) |b| bis[i] = b;
    }
    var w = try shape_mod.concatenateAxis(ctx, ws[0..n], axis);
    errdefer w.deinit();
    var sc: ?Array = null;
    if (items[0].scales != null) {
        sc = try shape_mod.concatenateAxis(ctx, scs[0..n], axis);
    }
    errdefer if (sc) |*s| s.deinit();
    var bi: ?Array = null;
    if (items[0].biases != null) {
        bi = try shape_mod.concatenateAxis(ctx, bis[0..n], axis);
    }
    return .{
        .weight = w,
        .scales = sc,
        .biases = bi,
        .group_size = items[0].group_size,
        .bits = items[0].bits,
    };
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
    shared_gate_up: QuantLinear, // fused [1025, ...] (gate 512 + up 512 + expert_gate 1)
    shared_down: QuantLinear,
    top_k: i32,
    hidden_size: i32,

    pub fn deinit(self: *Qwen4MoE) void {
        self.router_w_t_f32.deinit();
        self.switch_gate_up.deinit();
        self.switch_down.deinit();
        self.shared_gate_up.deinit();
        self.shared_down.deinit();
    }

    pub fn load(ctx: EagerContext, index: *safetensors_reader.TensorIndex, layer_idx: u32, cfg: *const Qwen4Config) !Qwen4MoE {
        const gs: i32 = @intCast(cfg.quant_group_size);
        const bits: i32 = @intCast(cfg.quant_bits_default);
        var buf: [256]u8 = undefined;

        var router_w = try loadRequired(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.gate.weight", .{layer_idx}));
        defer router_w.deinit();
        var router_w_t_f32 = try ops.transpose(ctx, router_w);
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
        var sh_eg = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.shared_expert_gate", .{layer_idx}), gs, bits);
        defer sh_eg.deinit();
        var sh_gu = try concatQuantLinearMany(ctx, &[_]QuantLinear{ sh_g, sh_u, sh_eg }, 0);
        errdefer sh_gu.deinit();
        // Pad 1025 -> 1056 (multiple of 32) so verify_qmm sg8 engages on all 40 shared_gate_up!
        if (sh_gu.scales != null) try padQuantLinearRows(ctx, &sh_gu, 1056);
        try sh_gu.weight.eval();
        if (sh_gu.scales) |*sc| try sc.eval();
        if (sh_gu.biases) |*bi| try bi.eval();

        var sh_d = try loadQuantLinear(index, try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.shared_expert.down_proj", .{layer_idx}), gs, bits);
        errdefer sh_d.deinit();

        return .{
            .router_w_t_f32 = router_w_t_f32,
            .switch_gate_up = sw_gu,
            .switch_down = sw_d,
            .shared_gate_up = sh_gu,
            .shared_down = sh_d,
            .top_k = @intCast(cfg.num_experts_per_tok),
            .hidden_size = @intCast(cfg.hidden_size),
        };
    }

    pub fn forward(self: *const Qwen4MoE, ctx: EagerContext, x: Array) !Array {
        return self.forwardInner(ctx, x, null, 0, 0, null);
    }

    pub fn forwardWithAneShared(
        self: *const Qwen4MoE,
        ctx: EagerContext,
        x: Array,
        ane_sh: *qwen4_ane_mod.Qwen4AneSh,
        half: c_int,
        layer_idx: i32,
        keep: *std.ArrayList(Array),
    ) !Array {
        return self.forwardInner(ctx, x, ane_sh, half, layer_idx, keep);
    }

    fn forwardInner(
        self: *const Qwen4MoE,
        ctx: EagerContext,
        x: Array,
        ane_sh_opt: ?*qwen4_ane_mod.Qwen4AneSh,
        half: c_int,
        layer_idx: i32,
        keep_opt: ?*std.ArrayList(Array),
    ) !Array {
        const s: i32 = x.shape()[1];
        const dt = x.dtype();

        // Submit Shared Expert to ANE BEFORE GPU router + 256-expert MoE so they run in parallel!
        const use_ane_sh = (ane_sh_opt != null and keep_opt != null and s >= @as(i32, @intCast(qwen4_ane_mod.min_rows)) and s <= @as(i32, @intCast(qwen4_ane_mod.max_rows)));
        if (use_ane_sh) {
            const xc = try shape_mod.contiguous(ctx, x);
            try keep_opt.?.append(ctx.allocator, xc);
            try eval_mod.asyncEval(ctx.allocator, &[_]Array{xc});
            const ptr = c.c.mlx_array_data_uint8(xc.inner) orelse return error.Qwen4AneInput;
            if (qwen4_ane_mod.qwen4_ane_sh_pack(ane_sh_opt.?, half, ptr, c.c.mlx_array_nbytes(xc.inner), s, ane_split_mod.commandBuffer(ctx.stream.inner)) != 0)
                return error.Qwen4AnePack;
            ane_split_mod.commit(ctx.stream.inner);
            if (qwen4_ane_mod.qwen4_ane_sh_queue(ane_sh_opt.?, half, layer_idx & 1, s) != 0)
                return error.Qwen4AneQueue;
        }

        // Router logits in bf16 (pre-transposed weight, -40 MB/tok & -40 astype ops!)
        var logits = try ops.matmul(ctx, x, self.router_w_t_f32); // [1, S, 256] bf16
        defer logits.deinit();

        const mk_opt = if (self.top_k == 8 and self.hidden_size == 2048 and dt == .bfloat16) getQwen4MoeKernels() else null;
        if (mk_opt) |mk| {
            // Fused 1-warp top-8 + softmax over 256 experts!
            var idx_flat: Array = undefined;
            var weights_f32: Array = undefined;
            {
                const cfg = c.c.mlx_fast_metal_kernel_config_new();
                defer c.c.mlx_fast_metal_kernel_config_free(cfg);
                try c.check(c.c.mlx_fast_metal_kernel_config_set_grid(cfg, 32, s, 1));
                try c.check(c.c.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
                try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ s, 8 }, 2, c.c.MLX_UINT32));
                try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ 1, s, 8 }, 3, c.c.MLX_FLOAT32));
                const in_v = c.c.mlx_vector_array_new();
                defer _ = c.c.mlx_vector_array_free(in_v);
                try c.check(c.c.mlx_vector_array_append_value(in_v, logits.inner));
                var out_v = c.c.mlx_vector_array_new();
                defer _ = c.c.mlx_vector_array_free(out_v);
                try c.check(c.c.mlx_fast_metal_kernel_apply(&out_v, mk.router_topk8, in_v, cfg, ctx.stream.inner));
                var h0 = c.c.mlx_array_new();
                try c.check(c.c.mlx_vector_array_get(&h0, out_v, 0));
                errdefer _ = c.c.mlx_array_free(h0);
                var h1 = c.c.mlx_array_new();
                try c.check(c.c.mlx_vector_array_get(&h1, out_v, 1));
                idx_flat = Array.fromHandle(h0);
                weights_f32 = Array.fromHandle(h1);
            }
            defer idx_flat.deinit();
            defer weights_f32.deinit();

            var d_out: Array = undefined;
            if (s > 8) {
                // Sorted gather_qmm path for verify (S=8) and prefill (S=256):
                // groups tokens by expert ID so MLX runs tiled sorted MoE GEMM!
                const pairs = s * 8;
                var flat_idx = try ops.reshape(ctx, idx_flat, &[_]i32{pairs});
                defer flat_idx.deinit();
                var order = try sort_mod.argsortAxis(ctx, flat_idx, 0);
                defer order.deinit();
                var inv_order = try sort_mod.argsortAxis(ctx, order, 0);
                defer inv_order.deinit();
                var eids = try shape_mod.take(ctx, flat_idx, order);
                defer eids.deinit();
                var k_sc = try ops.scalarI32(ctx, 8);
                defer k_sc.deinit();
                var order_i = try ops.astype(ctx, order, .int32);
                defer order_i.deinit();
                var src_rows = try math_mod.floorDivide(ctx, order_i, k_sc);
                defer src_rows.deinit();
                var x_rows = try ops.reshape(ctx, x, &[_]i32{ s, 1, self.hidden_size });
                defer x_rows.deinit();
                var x_sorted = try shape_mod.takeAxis(ctx, x_rows, src_rows, 0); // [pairs, 1, 2048]
                defer x_sorted.deinit();

                var gu_sorted = try self.switch_gate_up.gather(ctx, x_sorted, eids, true); // [pairs, 1, 1024]
                defer gu_sorted.deinit();

                var mid_sorted: Array = undefined;
                {
                    const cfg = c.c.mlx_fast_metal_kernel_config_new();
                    defer c.c.mlx_fast_metal_kernel_config_free(cfg);
                    try c.check(c.c.mlx_fast_metal_kernel_config_set_grid(cfg, 512, pairs, 1));
                    try c.check(c.c.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
                    try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ pairs, 1, 512 }, 3, c.c.MLX_BFLOAT16));
                    const in_v = c.c.mlx_vector_array_new();
                    defer _ = c.c.mlx_vector_array_free(in_v);
                    try c.check(c.c.mlx_vector_array_append_value(in_v, gu_sorted.inner));
                    var out_v = c.c.mlx_vector_array_new();
                    defer _ = c.c.mlx_vector_array_free(out_v);
                    try c.check(c.c.mlx_fast_metal_kernel_apply(&out_v, mk.swiglu_split, in_v, cfg, ctx.stream.inner));
                    var h0 = c.c.mlx_array_new();
                    try c.check(c.c.mlx_vector_array_get(&h0, out_v, 0));
                    mid_sorted = Array.fromHandle(h0);
                }
                defer mid_sorted.deinit();

                var d_sorted = try self.switch_down.gather(ctx, mid_sorted, eids, true); // [pairs, 1, 2048]
                defer d_sorted.deinit();
                d_out = try shape_mod.takeAxis(ctx, d_sorted, inv_order, 0); // [pairs, 1, 2048]
            } else {
                var x_exp = try ops.reshape(ctx, x, &[_]i32{ s, 1, 1, self.hidden_size });
                defer x_exp.deinit();

                var gu_out = try self.switch_gate_up.gather(ctx, x_exp, idx_flat, false); // [S, 8, 1, 1024]
                defer gu_out.deinit();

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
                d_out = try self.switch_down.gather(ctx, mid, idx_flat, false); // [S, 8, 1, 2048]
            }
            defer d_out.deinit();

            if (use_ane_sh) {
                if (qwen4_ane_mod.qwen4_ane_sh_encode_wait(ane_sh_opt.?, half, ane_split_mod.commandBuffer(ctx.stream.inner)) != 0)
                    return error.Qwen4AneWait;
                var y_bytes: usize = 0;
                const y_ptr = qwen4_ane_mod.qwen4_ane_sh_output(ane_sh_opt.?, half, &y_bytes);
                const y_sh = Array.fromHandle(c.c.mlx_array_new_data_managed(y_ptr, &[_]i32{@intCast(y_bytes / 2)}, 1, c.c.MLX_FLOAT16, Qwen4ServingModel.aneNoopDeleter));
                defer y_sh.deinit();
                const cfg = c.c.mlx_fast_metal_kernel_config_new();
                defer c.c.mlx_fast_metal_kernel_config_free(cfg);
                try c.check(c.c.mlx_fast_metal_kernel_config_set_grid(cfg, 2048, s, 1));
                try c.check(c.c.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
                try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ 1, s, 2048 }, 3, c.c.MLX_BFLOAT16));
                const in_v = c.c.mlx_vector_array_new();
                defer _ = c.c.mlx_vector_array_free(in_v);
                for ([_]Array{ d_out, weights_f32, y_sh }) |inp|
                    try c.check(c.c.mlx_vector_array_append_value(in_v, inp.inner));
                var out_v = c.c.mlx_vector_array_new();
                defer _ = c.c.mlx_vector_array_free(out_v);
                try c.check(c.c.mlx_fast_metal_kernel_apply(&out_v, mk.moe_combine_ane, in_v, cfg, ctx.stream.inner));
                var h0 = c.c.mlx_array_new();
                try c.check(c.c.mlx_vector_array_get(&h0, out_v, 0));
                return Array.fromHandle(h0);
            }

            var sh_gu_out = try self.shared_gate_up.apply(ctx, x); // [1, S, 1025]
            defer sh_gu_out.deinit();

            // Fused SwiGLU on shared [1, S, 1025] -> [1, S, 512]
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
                try c.check(c.c.mlx_fast_metal_kernel_apply(&out_v, mk.swiglu_split_sh, in_v, cfg, ctx.stream.inner));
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
            for ([_]Array{ d_out, weights_f32, sh_out, sh_gu_out }) |inp|
                try c.check(c.c.mlx_vector_array_append_value(in_v, inp.inner));
            var out_v = c.c.mlx_vector_array_new();
            defer _ = c.c.mlx_vector_array_free(out_v);
            try c.check(c.c.mlx_fast_metal_kernel_apply(&out_v, mk.moe_combine, in_v, cfg, ctx.stream.inner));
            var h0 = c.c.mlx_array_new();
            try c.check(c.c.mlx_vector_array_get(&h0, out_v, 0));
            return Array.fromHandle(h0);
        }
        return error.UnsupportedMoeShape;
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
        _ = ctx;
        if (next_layer_idx == 0) return;
        const target = next_layer_idx - 1;
        for (self.ids, 0..) |want, slot| {
            if (want == target) {
                if (self.captured[slot]) |*old| old.deinit();
                self.captured[slot] = try retainArray(mixed);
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

fn retainArray(src: Array) !Array {
    var dst = c.c.mlx_array_new();
    try c.check(c.c.mlx_array_set(&dst, src.inner));
    return Array.fromHandle(dst);
}

pub const LayerVerifyCache = struct {
    q_norm: ?Array = null,
    k_norm: ?Array = null,
    v_f32: ?Array = null,
    in_all: ?Array = null,
    ple_c_in: ?Array = null,

    pub fn deinit(self: *LayerVerifyCache) void {
        if (self.q_norm) |*a| a.deinit();
        if (self.k_norm) |*a| a.deinit();
        if (self.v_f32) |*a| a.deinit();
        if (self.in_all) |*a| a.deinit();
        if (self.ple_c_in) |*a| a.deinit();
    }
};

pub const Qwen4VerifyOut = struct {
    logits: Array, // [1, L, V]
    tap_hidden: ?Array = null, // [1, L, 5*H]
    pre_snap: Qwen4StateSnapshot,
    replay_cache: []LayerVerifyCache,
    ids: []u32,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *Qwen4VerifyOut) void {
        self.logits.deinit();
        if (self.tap_hidden) |*th| th.deinit();
        self.pre_snap.deinit();
        for (self.replay_cache) |*rc| rc.deinit();
        self.allocator.free(self.replay_cache);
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
    ane: ?*qwen4_ane_mod.Qwen4Ane = null,
    ane_sh: ?*qwen4_ane_mod.Qwen4AneSh = null,
    ane_min_tokens: usize = 2 * qwen4_ane_mod.min_rows,
    ane_gdn_idx: [40]i32 = .{-1} ** 40,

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
        var final_mixer = try loadHyperConnection(ctx, &index, "model.hyper_connection_mixer", &cfg, false);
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

            var attn_hc = try loadHyperConnection(ctx, &index, try std.fmt.bufPrint(&buf, "model.layers.{d}.attn_hyper_connection", .{l_u32}), &cfg, true);
            errdefer attn_hc.deinit();

            var mixer: MixerKind = if (cfg.isFullAttention(l_u32))
                .{ .full = try Qwen4FullAttn.load(ctx, &index, l_u32, &cfg) }
            else
                .{ .linear = try Qwen4LinearAttn.load(ctx, &index, l_u32, &cfg) };
            errdefer mixer.deinit();

            var mlp_hc = try loadHyperConnection(ctx, &index, try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp_hyper_connection", .{l_u32}), &cfg, true);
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

        var model = Qwen4ServingModel{
            .allocator = allocator,
            .ctx = ctx,
            .cfg = cfg,
            .embed_tokens = embed_tokens,
            .layers = layers,
            .final_mixer = final_mixer,
            .lm_head = lm_head,
            .states = states,
        };
        if (std.c.getenv("DMLX_ANE_MIN_TOKENS") orelse std.c.getenv("DMLX_QWEN4_ANE_MIN_TOKENS")) |mt| {
            const parsed = std.fmt.parseInt(usize, std.mem.span(mt), 10) catch (2 * qwen4_ane_mod.min_rows);
            model.ane_min_tokens = @max(parsed, 2 * qwen4_ane_mod.min_rows);
        }
        if (comptime builtin.os.tag == .macos and builtin.cpu.arch == .aarch64) {
            var ane_want: enum { both, gdn_only, off } = .both;
            if (std.c.getenv("DMLX_ANE") orelse std.c.getenv("DMLX_QWEN4_ANE")) |v| {
                const s = std.mem.span(v);
                if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false")) {
                    ane_want = .off;
                } else if (std.ascii.eqlIgnoreCase(s, "gdn")) {
                    ane_want = .gdn_only;
                }
            }
            if (ane_want != .off) {
                var mem_bytes: u64 = 0;
                var mem_len: usize = @sizeOf(u64);
                const rc = std.c.sysctlbyname("hw.memsize", &mem_bytes, &mem_len, null, 0);
                if (rc == 0 and mem_bytes < 16 * 1024 * 1024 * 1024) {
                    std.log.info("[qwen4_ane] skipped: host RAM {d} GB < 16 GB minimum", .{mem_bytes / (1024 * 1024 * 1024)});
                } else {
                    model.initAne(ane_want == .both) catch |err| {
                        std.log.warn("[qwen4_ane] unavailable ({}); using pure GPU prefill", .{err});
                    };
                }
            }
        }
        return model;
    }

    pub fn deinit(self: *Qwen4ServingModel) void {
        if (self.ane) |a| qwen4_ane_mod.qwen4_ane_destroy(a);
        self.ane = null;
        if (self.ane_sh) |a| qwen4_ane_mod.qwen4_ane_sh_destroy(a);
        self.ane_sh = null;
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

    var ane_unpack_kernel: ?c.c.mlx_fast_metal_kernel = null;
    const ane_unpack_source =
        \\    uint r = thread_position_in_grid.x;
        \\    uint col = thread_position_in_grid.y;
        \\    if (r >= (uint)ROWS) return;
        \\    out[(size_t)r * 12352u + col] = bfloat16_t(float(y[(size_t)col * 1024u + r]));
    ;

    fn aneNoopDeleter(_: ?*anyopaque) callconv(.c) void {}

    fn aneSurface(ptr: *anyopaque, bytes: usize) Array {
        const n: i32 = @intCast(bytes / 2);
        return Array.fromHandle(c.c.mlx_array_new_data_managed(ptr, &[_]i32{n}, 1, c.c.MLX_FLOAT16, aneNoopDeleter));
    }

    fn aneUnpackOut(self: *Qwen4ServingModel, half: c_int, rows: i32) !Array {
        const s = self.ane.?;
        var y_bytes: usize = 0;
        const y = aneSurface(qwen4_ane_mod.qwen4_ane_output(s, half, &y_bytes), y_bytes);
        defer y.deinit();
        if (ane_unpack_kernel == null) {
            const in_vec = c.c.mlx_vector_string_new();
            defer _ = c.c.mlx_vector_string_free(in_vec);
            try c.check(c.c.mlx_vector_string_append_value(in_vec, "y"));
            const out_vec = c.c.mlx_vector_string_new();
            defer _ = c.c.mlx_vector_string_free(out_vec);
            try c.check(c.c.mlx_vector_string_append_value(out_vec, "out"));
            ane_unpack_kernel = c.c.mlx_fast_metal_kernel_new("dmlx_q4_ane_unpack", in_vec, out_vec, ane_unpack_source, "", true, false);
        }
        const cfg = c.c.mlx_fast_metal_kernel_config_new();
        defer c.c.mlx_fast_metal_kernel_config_free(cfg);
        const rows_pad: i32 = @divTrunc(rows + 31, 32) * 32;
        try c.check(c.c.mlx_fast_metal_kernel_config_set_grid(cfg, rows_pad, @intCast(qwen4_ane_mod.out_dim), 1));
        try c.check(c.c.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 8, 1));
        try c.check(c.c.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ROWS", rows));
        try c.check(c.c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]i32{ 1, rows, @intCast(qwen4_ane_mod.out_dim) }, 3, c.c.MLX_BFLOAT16));
        const in_arr = c.c.mlx_vector_array_new();
        defer _ = c.c.mlx_vector_array_free(in_arr);
        try c.check(c.c.mlx_vector_array_append_value(in_arr, y.inner));
        var out_arr = c.c.mlx_vector_array_new();
        defer _ = c.c.mlx_vector_array_free(out_arr);
        try c.check(c.c.mlx_fast_metal_kernel_apply(&out_arr, ane_unpack_kernel.?, in_arr, cfg, self.ctx.stream.inner));
        var h = c.c.mlx_array_new();
        try c.check(c.c.mlx_vector_array_get(&h, out_arr, 0));
        return Array.fromHandle(h);
    }

    fn anePrepare(self: *Qwen4ServingModel, gdn_idx: i32) !void {
        if (qwen4_ane_mod.qwen4_ane_prepare(self.ane.?, gdn_idx, gdn_idx & 1, ane_split_mod.commandBuffer(self.ctx.stream.inner)) != 0)
            return error.Qwen4AnePrepare;
    }

    fn aneSubmit(self: *Qwen4ServingModel, half: c_int, gdn_idx: i32, x: Array, keep: *std.ArrayList(Array)) !void {
        const s = self.ane.?;
        const xc = try shape_mod.contiguous(self.ctx, x);
        try keep.append(self.allocator, xc);
        try eval_mod.asyncEval(self.allocator, &[_]Array{xc});
        const ptr = c.c.mlx_array_data_uint8(xc.inner) orelse return error.Qwen4AneInput;
        const rows: c_int = @intCast(x.shape()[1]);
        if (qwen4_ane_mod.qwen4_ane_pack(s, half, ptr, c.c.mlx_array_nbytes(xc.inner), rows, ane_split_mod.commandBuffer(self.ctx.stream.inner)) != 0)
            return error.Qwen4AnePack;
        ane_split_mod.commit(self.ctx.stream.inner);
        if (qwen4_ane_mod.qwen4_ane_queue(s, half, gdn_idx & 1, rows) != 0)
            return error.Qwen4AneQueue;
    }

    fn aneWait(self: *Qwen4ServingModel, half: c_int) !void {
        if (qwen4_ane_mod.qwen4_ane_encode_wait(self.ane.?, half, ane_split_mod.commandBuffer(self.ctx.stream.inner)) != 0)
            return error.Qwen4AneWait;
    }

    fn disableAne(self: *Qwen4ServingModel) void {
        // Drain MLX GPU stream before releasing ANE IOSurfaces that may still be
        // referenced by in-flight zero-copy MLX arrays (prevents GPU UAF).
        _ = c.c.mlx_synchronize(self.ctx.stream.inner);
        if (self.ane) |a| qwen4_ane_mod.qwen4_ane_destroy(a);
        self.ane = null;
        if (self.ane_sh) |a| qwen4_ane_mod.qwen4_ane_sh_destroy(a);
        self.ane_sh = null;
    }

    fn initAne(self: *Qwen4ServingModel, enable_shared: bool) !void {
        if (self.layers.len != 40 or self.cfg.hidden_size != qwen4_ane_mod.hidden) return error.UnsupportedShape;
        var views: [30]q38_nv.Qwen38Q4View = undefined;
        var n_gdn: usize = 0;
        for (self.layers, 0..) |*l, li| {
            switch (l.mixer) {
                .linear => |*lin| {
                    if (n_gdn >= 30) return error.UnsupportedShape;
                    const q = lin.in_proj_all;
                    if (q.bits != 4 or q.group_size != 64 or q.scales == null or q.biases == null) return error.UnsupportedQuant;
                    try q.weight.eval();
                    try q.scales.?.eval();
                    try q.biases.?.eval();
                    views[n_gdn] = .{
                        .w = try q38_nv.tensorView(q.weight),
                        .scales = try q38_nv.tensorView(q.scales.?),
                        .biases = try q38_nv.tensorView(q.biases.?),
                        .k = @intCast(qwen4_ane_mod.hidden),
                        .n = @intCast(qwen4_ane_mod.out_dim),
                    };
                    self.ane_gdn_idx[li] = @intCast(n_gdn);
                    n_gdn += 1;
                },
                .full => {
                    self.ane_gdn_idx[li] = -1;
                },
            }
        }
        if (n_gdn != 30) return error.UnsupportedShape;
        const mil = @embedFile("../metal_infer/qwen4_ane_qkvz.mil");
        self.ane = qwen4_ane_mod.qwen4_ane_create(&views, @intCast(n_gdn), mil.ptr, mil.len) orelse return error.AneCreateFailed;
        errdefer {
            qwen4_ane_mod.qwen4_ane_destroy(self.ane);
            self.ane = null;
        }

        // Startup self-test on layer 0 with 512 random bf16 rows: rel RMS <= 5% and all finite.
        const rows: i32 = @intCast(qwen4_ane_mod.min_rows);
        var raw = try @import("mlx").random.normal(self.ctx, &[_]i32{ 1, rows, @intCast(qwen4_ane_mod.hidden) }, .float32, 0.0, 1.0, null);
        defer raw.deinit();
        var x = try ops.astype(self.ctx, raw, .bfloat16);
        defer x.deinit();
        try x.eval();

        var gpu_ref = try self.layers[0].mixer.linear.in_proj_all.apply(self.ctx, x);
        defer gpu_ref.deinit();
        try gpu_ref.eval();

        var keep = std.ArrayList(Array).empty;
        defer {
            for (keep.items) |k| k.deinit();
            keep.deinit(self.allocator);
        }
        try self.anePrepare(0);
        try self.aneSubmit(0, 0, x, &keep);
        try self.aneWait(0);
        var ane_out = try self.aneUnpackOut(0, rows);
        defer ane_out.deinit();
        try ane_out.eval();
        if (qwen4_ane_mod.qwen4_ane_failed(self.ane.?) != 0) return error.AneSelfTestFailed;

        var gf = try ops.astype(self.ctx, gpu_ref, .float32);
        defer gf.deinit();
        var af = try ops.astype(self.ctx, ane_out, .float32);
        defer af.deinit();
        var diff = try ops.subtract(self.ctx, af, gf);
        defer diff.deinit();
        var d2 = try ops.multiply(self.ctx, diff, diff);
        defer d2.deinit();
        var g2 = try ops.multiply(self.ctx, gf, gf);
        defer g2.deinit();
        var md = try reduce_mod.mean(self.ctx, d2, false);
        defer md.deinit();
        var mg = try reduce_mod.mean(self.ctx, g2, false);
        defer mg.deinit();
        try md.eval();
        try mg.eval();
        const rms_diff = @sqrt(try md.item(f32));
        const rms_ref = @sqrt(try mg.item(f32));
        const rel_rms = if (rms_ref > 0) rms_diff / rms_ref else 1.0;
        if (!std.math.isFinite(rel_rms) or rel_rms > 0.05) {
            std.log.warn("[qwen4_ane] self-test rejected (rel_rms={d:.4}); disabling ANE", .{rel_rms});
            return error.AneSelfTestAccuracy;
        }
        std.log.info("[qwen4_ane] resident GDN in_proj_all ANE engine ready (30 layers, rel_rms={d:.4})", .{rel_rms});
        if (!enable_shared) return;

        // Also initialize Shared Expert ANE engine (all 40 layers, runs in parallel with GPU MoE_256!).
        var sh_gu_views: [40]q38_nv.Qwen38Q4View = undefined;
        var sh_d_views: [40]q38_nv.Qwen38Q4View = undefined;
        for (self.layers, 0..) |*l, li| {
            const gu = l.moe.shared_gate_up;
            const dn = l.moe.shared_down;
            if (gu.bits != 4 or gu.group_size != 64 or gu.scales == null or gu.biases == null or
                dn.bits != 4 or dn.group_size != 64 or dn.scales == null or dn.biases == null)
            {
                return;
            }
            try gu.weight.eval();
            try gu.scales.?.eval();
            try gu.biases.?.eval();
            try dn.weight.eval();
            try dn.scales.?.eval();
            try dn.biases.?.eval();
            sh_gu_views[li] = .{
                .w = try q38_nv.tensorView(gu.weight),
                .scales = try q38_nv.tensorView(gu.scales.?),
                .biases = try q38_nv.tensorView(gu.biases.?),
                .k = @intCast(qwen4_ane_mod.hidden),
                .n = @intCast(qwen4_ane_mod.sh_gu),
            };
            sh_d_views[li] = .{
                .w = try q38_nv.tensorView(dn.weight),
                .scales = try q38_nv.tensorView(dn.scales.?),
                .biases = try q38_nv.tensorView(dn.biases.?),
                .k = @intCast(qwen4_ane_mod.sh_inter),
                .n = @intCast(qwen4_ane_mod.hidden),
            };
        }
        const sh_mil = @embedFile("../metal_infer/qwen4_ane_sh.mil");
        if (qwen4_ane_mod.qwen4_ane_sh_create(&sh_gu_views, &sh_d_views, 40, sh_mil.ptr, sh_mil.len)) |sh_eng| {
            // Self-test layer 0 Shared Expert vs GPU MoE on 512 random rows
            var keep_sh = std.ArrayList(Array).empty;
            defer {
                for (keep_sh.items) |k| k.deinit();
                keep_sh.deinit(self.allocator);
            }
            var moe_gpu = try self.layers[0].moe.forward(self.ctx, x);
            defer moe_gpu.deinit();
            try moe_gpu.eval();
            if (qwen4_ane_mod.qwen4_ane_sh_prepare(sh_eng, 0, 0, ane_split_mod.commandBuffer(self.ctx.stream.inner)) == 0) {
                var moe_ane = try self.layers[0].moe.forwardWithAneShared(self.ctx, x, sh_eng, 0, 0, &keep_sh);
                defer moe_ane.deinit();
                try moe_ane.eval();
                if (qwen4_ane_mod.qwen4_ane_sh_failed(sh_eng) == 0) {
                    var mgf = try ops.astype(self.ctx, moe_gpu, .float32);
                    defer mgf.deinit();
                    var maf = try ops.astype(self.ctx, moe_ane, .float32);
                    defer maf.deinit();
                    var mdiff = try ops.subtract(self.ctx, maf, mgf);
                    defer mdiff.deinit();
                    var md2 = try ops.multiply(self.ctx, mdiff, mdiff);
                    defer md2.deinit();
                    var mg2 = try ops.multiply(self.ctx, mgf, mgf);
                    defer mg2.deinit();
                    var mmd = try reduce_mod.mean(self.ctx, md2, false);
                    defer mmd.deinit();
                    var mmg = try reduce_mod.mean(self.ctx, mg2, false);
                    defer mmg.deinit();
                    try mmd.eval();
                    try mmg.eval();
                    const s_rel = @sqrt(try mmd.item(f32)) / @max(@sqrt(try mmg.item(f32)), 1e-6);
                    if (std.math.isFinite(s_rel) and s_rel <= 0.05) {
                        self.ane_sh = sh_eng;
                        std.log.info("[qwen4_ane_sh] resident Shared Expert ANE engine ready (40 layers, rel_rms={d:.4})", .{s_rel});
                    } else {
                        std.log.warn("[qwen4_ane_sh] self-test rejected (rel_rms={d:.4}); disabling Shared Expert ANE", .{s_rel});
                        qwen4_ane_mod.qwen4_ane_sh_destroy(sh_eng);
                    }
                } else {
                    qwen4_ane_mod.qwen4_ane_sh_destroy(sh_eng);
                }
            } else {
                qwen4_ane_mod.qwen4_ane_sh_destroy(sh_eng);
            }
        }
    }

    /// Two-step ANE prefill for a 1024..2048-token prefix chunk (no logits/taps):
    /// splits into Half A and Half B (512..1024 rows each) and overlaps ANE `in_proj_all`
    /// with GPU MoE + GDN scan via stream-inline MTLSharedEvents.
    fn forwardAneTwoStepChunk(self: *Qwen4ServingModel, ids: []const u32) !void {
        const n = ids.len;
        const na = (n + 1) / 2;
        const nb = n - na;
        const na_i: i32 = @intCast(na);
        const nb_i: i32 = @intCast(nb);
        const ids_a = ids[0..na];
        const ids_b = ids[na..n];

        var h0_a = try self.embedLookup(ids_a);
        defer h0_a.deinit();
        var h0_b = try self.embedLookup(ids_b);
        defer h0_b.deinit();

        const HalfState = struct {
            h: Array,
            pre_normed: ?Array = null,
            pending_mlp_mix: ?hc_mod.MixOutput = null,
            pending_layer: usize = 0,

            fn deinit(hs: *@This()) void {
                hs.h.deinit();
                if (hs.pre_normed) |*pn| pn.deinit();
                if (hs.pending_mlp_mix) |*pm| pm.deinit();
            }
        };

        var a = HalfState{ .h = try ops.tile(self.ctx, h0_a, &[_]i32{ 1, 1, @intCast(self.cfg.hc_count) }) };
        defer a.deinit();
        var b = HalfState{ .h = try ops.tile(self.ctx, h0_b, &[_]i32{ 1, 1, @intCast(self.cfg.hc_count) }) };
        defer b.deinit();

        var keep = std.ArrayList(Array).empty;
        defer {
            for (keep.items) |k| k.deinit();
            keep.deinit(self.allocator);
        }

        // Prefetch Layer 1 PLE tables on a background thread for both halves during Layer 0.
        const PlePrefetch2 = struct {
            store: *const PleTableStore,
            rows_a: []i64,
            rows_b: []i64,
            na: usize,
            nb: usize,
            raw_a: ?PleTableStore.RawBuffers = null,
            raw_b: ?PleTableStore.RawBuffers = null,
            err: ?anyerror = null,
            thread: ?std.Thread = null,

            fn run(p: *@This()) void {
                p.raw_a = p.store.preadBuffers(p.rows_a, p.na) catch |e| {
                    p.err = e;
                    return;
                };
                p.raw_b = p.store.preadBuffers(p.rows_b, p.nb) catch |e| {
                    p.err = e;
                    return;
                };
            }
        };
        var ple_pf: ?PlePrefetch2 = null;
        defer if (ple_pf) |*pf| {
            if (pf.thread) |th| th.join();
            if (pf.raw_a) |*r| r.deinit();
            if (pf.raw_b) |*r| r.deinit();
            self.allocator.free(pf.rows_a);
            self.allocator.free(pf.rows_b);
        };
        if (self.layers.len > 1 and self.layers[1].ple != null) {
            const ple1 = &self.layers[1].ple.?;
            const nheads = ple1.table_store.heads.len;
            const rows_a = try self.allocator.alloc(i64, na * nheads);
            errdefer self.allocator.free(rows_a);
            const rows_b = try self.allocator.alloc(i64, nb * nheads);
            errdefer self.allocator.free(rows_b);
            var tmp_hist = self.states[1].ple.?.history;
            tmp_hist.hashTokens(ids_a, &ple1.table_store.mults, ple1.table_store.primes, ple1.table_store.heads_per_ngram, rows_a);
            tmp_hist.hashTokens(ids_b, &ple1.table_store.mults, ple1.table_store.primes, ple1.table_store.heads_per_ngram, rows_b);
            ple_pf = .{ .store = &ple1.table_store, .rows_a = rows_a, .rows_b = rows_b, .na = na, .nb = nb };
            ple_pf.?.thread = std.Thread.spawn(.{}, PlePrefetch2.run, .{&ple_pf.?}) catch null;
            if (ple_pf.?.thread == null) ple_pf.?.run();
        }

        const flushPendingB = struct {
            fn run(self_m: *Qwen4ServingModel, bs: *HalfState, keep_list: *std.ArrayList(Array)) !void {
                if (bs.pending_mlp_mix) |*pm| {
                    const pl = bs.pending_layer;
                    const layer_p = &self_m.layers[pl];
                    var moe_out = if (self_m.ane_sh) |sh|
                        try layer_p.moe.forwardWithAneShared(self_m.ctx, pm.mixed, sh, 1, @intCast(pl), keep_list)
                    else
                        try layer_p.moe.forward(self_m.ctx, pm.mixed);
                    defer moe_out.deinit();
                    const next_w: ?Array = if (pl + 1 < self_m.layers.len and self_m.layers[pl + 1].ple == null)
                        self_m.layers[pl + 1].attn_hc.hc_norm
                    else
                        null;
                    if (next_w) |nw| {
                        const pair = try layer_p.mlp_hc.combineAndNorm(self_m.ctx, bs.h, moe_out, pm.inject.?, nw);
                        bs.h.deinit();
                        bs.h = pair[0];
                        bs.pre_normed = pair[1];
                    } else {
                        const nh = try layer_p.mlp_hc.combine(self_m.ctx, bs.h, moe_out, pm.inject.?);
                        bs.h.deinit();
                        bs.h = nh;
                    }
                    pm.deinit();
                    bs.pending_mlp_mix = null;
                }
            }
        }.run;

        try self.anePrepare(0);
        if (self.ane_sh) |sh| {
            if (qwen4_ane_mod.qwen4_ane_sh_prepare(sh, 0, 0, ane_split_mod.commandBuffer(self.ctx.stream.inner)) != 0)
                return error.Qwen4AnePrepare;
        }

        for (self.layers, 0..) |*layer, li| {
            // 1. Optional PLE (layer 1): flush B's layer 0 MoE first, then apply PLE to A then B.
            if (layer.ple) |*ple| {
                try flushPendingB(self, &b, &keep);
                if (a.pre_normed) |*pn| {
                    pn.deinit();
                    a.pre_normed = null;
                }
                if (b.pre_normed) |*pn| {
                    pn.deinit();
                    b.pre_normed = null;
                }
                var ra_ptr: ?*const PleTableStore.RawBuffers = null;
                var rb_ptr: ?*const PleTableStore.RawBuffers = null;
                if (li == 1) {
                    if (ple_pf) |*pf| {
                        if (pf.thread) |th| {
                            th.join();
                            pf.thread = null;
                        }
                        if (pf.err) |e| return e;
                        if (pf.raw_a) |*r| ra_ptr = r;
                        if (pf.raw_b) |*r| rb_ptr = r;
                    }
                }
                const ha_ple = try ple.forwardCapturePrefetched(self.allocator, self.ctx, a.h, ids_a, &self.states[li].ple.?, null, ra_ptr);
                a.h.deinit();
                a.h = ha_ple;
                const hb_ple = try ple.forwardCapturePrefetched(self.allocator, self.ctx, b.h, ids_b, &self.states[li].ple.?, null, rb_ptr);
                b.h.deinit();
                b.h = hb_ple;
            }

            const gi = self.ane_gdn_idx[li];
            if (gi >= 0) {
                // GDN layer: overlap ANE in_proj_all(A) with GPU MoE(B, l-1) + attn_hc(B),
                // and overlap ANE in_proj_all(B) with GPU GDN_body(A) + MoE(A).
                var attn_mix_a = if (a.pre_normed) |*pn| blk: {
                    const m = try layer.attn_hc.forwardFromNormed(self.ctx, pn.*);
                    pn.deinit();
                    a.pre_normed = null;
                    break :blk m;
                } else try layer.attn_hc.forward(self.ctx, a.h);
                defer attn_mix_a.deinit();

                try self.aneSubmit(0, gi, attn_mix_a.mixed, &keep);

                // Overlap window 1: GPU runs deferred MoE(B, l-1) + attn_hc(B, l) + stage next GDN weights
                try flushPendingB(self, &b, &keep);
                var attn_mix_b = if (b.pre_normed) |*pn| blk: {
                    const m = try layer.attn_hc.forwardFromNormed(self.ctx, pn.*);
                    pn.deinit();
                    b.pre_normed = null;
                    break :blk m;
                } else try layer.attn_hc.forward(self.ctx, b.h);
                defer attn_mix_b.deinit();

                try self.aneSubmit(1, gi, attn_mix_b.mixed, &keep);
                if (gi + 1 < 30) try self.anePrepare(gi + 1);

                // Finish A: wait ANE(A) -> unpack -> GDN body -> MoE(A) (overlaps with ANE(B)!)
                try self.aneWait(0);
                var in_all_a = try self.aneUnpackOut(0, na_i);
                defer in_all_a.deinit();
                var attn_out_a = try layer.mixer.linear.forwardWithInAll(self.allocator, self.ctx, in_all_a, na_i, &self.states[li].gdn, null);
                defer attn_out_a.deinit();

                const pair_a = try layer.attn_hc.combineAndNorm(self.ctx, a.h, attn_out_a, attn_mix_a.inject.?, layer.mlp_hc.hc_norm);
                a.h.deinit();
                a.h = pair_a[0];
                var mlp_norm_a = pair_a[1];
                var mlp_mix_a = try layer.mlp_hc.forwardFromNormed(self.ctx, mlp_norm_a);
                mlp_norm_a.deinit();
                defer mlp_mix_a.deinit();
                var moe_out_a = if (self.ane_sh) |sh| blk: {
                    if (li + 1 < self.layers.len) {
                        const nxt: c_int = @intCast(li + 1);
                        if (qwen4_ane_mod.qwen4_ane_sh_prepare(sh, nxt, nxt & 1, ane_split_mod.commandBuffer(self.ctx.stream.inner)) != 0)
                            return error.Qwen4AnePrepare;
                    }
                    break :blk try layer.moe.forwardWithAneShared(self.ctx, mlp_mix_a.mixed, sh, 0, @intCast(li), &keep);
                } else try layer.moe.forward(self.ctx, mlp_mix_a.mixed);
                defer moe_out_a.deinit();
                const next_wa: ?Array = if (li + 1 < self.layers.len and self.layers[li + 1].ple == null)
                    self.layers[li + 1].attn_hc.hc_norm
                else
                    null;
                if (next_wa) |nw| {
                    const mp = try layer.mlp_hc.combineAndNorm(self.ctx, a.h, moe_out_a, mlp_mix_a.inject.?, nw);
                    a.h.deinit();
                    a.h = mp[0];
                    a.pre_normed = mp[1];
                } else {
                    const nh = try layer.mlp_hc.combine(self.ctx, a.h, moe_out_a, mlp_mix_a.inject.?);
                    a.h.deinit();
                    a.h = nh;
                }

                // Finish B's GDN (ANE(B) already finished during A's GDN+MoE!) and defer MoE(B) to l+1
                try self.aneWait(1);
                var in_all_b = try self.aneUnpackOut(1, nb_i);
                defer in_all_b.deinit();
                var attn_out_b = try layer.mixer.linear.forwardWithInAll(self.allocator, self.ctx, in_all_b, nb_i, &self.states[li].gdn, null);
                defer attn_out_b.deinit();
                const pair_b = try layer.attn_hc.combineAndNorm(self.ctx, b.h, attn_out_b, attn_mix_b.inject.?, layer.mlp_hc.hc_norm);
                b.h.deinit();
                b.h = pair_b[0];
                var mlp_norm_b = pair_b[1];
                b.pending_mlp_mix = try layer.mlp_hc.forwardFromNormed(self.ctx, mlp_norm_b);
                mlp_norm_b.deinit();
                b.pending_layer = li;
            } else {
                // FullAttn/QSA layer: flush B(l-1), run A full, run B attn and defer MoE(B) to l+1
                try flushPendingB(self, &b, &keep);

                var attn_mix_a = if (a.pre_normed) |*pn| blk: {
                    const m = try layer.attn_hc.forwardFromNormed(self.ctx, pn.*);
                    pn.deinit();
                    a.pre_normed = null;
                    break :blk m;
                } else try layer.attn_hc.forward(self.ctx, a.h);
                defer attn_mix_a.deinit();
                var attn_out_a = try layer.mixer.full.forward(self.allocator, self.ctx, attn_mix_a.mixed, &self.states[li].full, self.rope_delta, null, null);
                defer attn_out_a.deinit();
                const pair_a = try layer.attn_hc.combineAndNorm(self.ctx, a.h, attn_out_a, attn_mix_a.inject.?, layer.mlp_hc.hc_norm);
                a.h.deinit();
                a.h = pair_a[0];
                var mlp_norm_a = pair_a[1];
                var mlp_mix_a = try layer.mlp_hc.forwardFromNormed(self.ctx, mlp_norm_a);
                mlp_norm_a.deinit();
                defer mlp_mix_a.deinit();
                var moe_out_a = if (self.ane_sh) |sh| blk: {
                    if (li + 1 < self.layers.len) {
                        const nxt: c_int = @intCast(li + 1);
                        if (qwen4_ane_mod.qwen4_ane_sh_prepare(sh, nxt, nxt & 1, ane_split_mod.commandBuffer(self.ctx.stream.inner)) != 0)
                            return error.Qwen4AnePrepare;
                    }
                    break :blk try layer.moe.forwardWithAneShared(self.ctx, mlp_mix_a.mixed, sh, 0, @intCast(li), &keep);
                } else try layer.moe.forward(self.ctx, mlp_mix_a.mixed);
                defer moe_out_a.deinit();
                const next_wa: ?Array = if (li + 1 < self.layers.len and self.layers[li + 1].ple == null)
                    self.layers[li + 1].attn_hc.hc_norm
                else
                    null;
                if (next_wa) |nw| {
                    const mp = try layer.mlp_hc.combineAndNorm(self.ctx, a.h, moe_out_a, mlp_mix_a.inject.?, nw);
                    a.h.deinit();
                    a.h = mp[0];
                    a.pre_normed = mp[1];
                } else {
                    const nh = try layer.mlp_hc.combine(self.ctx, a.h, moe_out_a, mlp_mix_a.inject.?);
                    a.h.deinit();
                    a.h = nh;
                }

                var attn_mix_b = if (b.pre_normed) |*pn| blk: {
                    const m = try layer.attn_hc.forwardFromNormed(self.ctx, pn.*);
                    pn.deinit();
                    b.pre_normed = null;
                    break :blk m;
                } else try layer.attn_hc.forward(self.ctx, b.h);
                defer attn_mix_b.deinit();
                var attn_out_b = try layer.mixer.full.forward(self.allocator, self.ctx, attn_mix_b.mixed, &self.states[li].full, self.rope_delta, null, null);
                defer attn_out_b.deinit();
                const pair_b = try layer.attn_hc.combineAndNorm(self.ctx, b.h, attn_out_b, attn_mix_b.inject.?, layer.mlp_hc.hc_norm);
                b.h.deinit();
                b.h = pair_b[0];
                var mlp_norm_b = pair_b[1];
                b.pending_mlp_mix = try layer.mlp_hc.forwardFromNormed(self.ctx, mlp_norm_b);
                mlp_norm_b.deinit();
                b.pending_layer = li;
            }
        }
        try flushPendingB(self, &b, &keep);
        try a.h.eval();
        try b.h.eval();
        try self.evalStates();
        if (qwen4_ane_mod.qwen4_ane_failed(self.ane.?) != 0) return error.Qwen4AneFailed;
        if (self.ane_sh) |sh| {
            if (qwen4_ane_mod.qwen4_ane_sh_failed(sh) != 0) return error.Qwen4AneFailed;
        }
    }

    fn cloneOptArray(_: EagerContext, opt: ?Array) !?Array {
        return if (opt) |a| try retainArray(a) else null;
    }

    fn cloneLayerState(ctx: EagerContext, src: *const LayerState) !LayerState {
        var dst = LayerState{};
        errdefer dst.deinit();
        dst.gdn.conv_state = try cloneOptArray(ctx, src.gdn.conv_state);
        dst.gdn.ssm_state = try cloneOptArray(ctx, src.gdn.ssm_state);
        dst.full.k_cache = try cloneOptArray(ctx, src.full.k_cache);
        dst.full.v_cache = try cloneOptArray(ctx, src.full.v_cache);
        dst.full.k_q = try cloneOptArray(ctx, src.full.k_q);
        dst.full.k_s = try cloneOptArray(ctx, src.full.k_s);
        dst.full.k_b = try cloneOptArray(ctx, src.full.k_b);
        dst.full.v_q = try cloneOptArray(ctx, src.full.v_q);
        dst.full.v_s = try cloneOptArray(ctx, src.full.v_s);
        dst.full.v_b = try cloneOptArray(ctx, src.full.v_b);
        dst.full.kv_cap = src.full.kv_cap;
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
        return self.snapshotStateNoEval(tokens);
    }

    fn snapshotStateNoEval(self: *Qwen4ServingModel, tokens: []const u32) !Qwen4StateSnapshot {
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

    /// Runs `ids` with DFlash2 hidden taps (returns logits + `[1, <=512, K*H]` tap tensor).
    /// Chunks long prompts (`> 512` tokens) to bound peak memory on 48 GB Macs,
    /// capturing taps only on the final chunk (since DFlash2 ring buffer is 256 tokens).
    pub fn forwardTokensTapped(
        self: *Qwen4ServingModel,
        ids: []const u32,
        last_only: bool,
        tap_ids: []const usize,
    ) !struct { logits: Array, tap_hidden: Array } {
        const chunk_size: usize = 1024;
        var pos: usize = 0;
        if (last_only and ids.len > chunk_size) {
            if (self.ane != null) {
                while (ids.len - pos > chunk_size) {
                    const rem = ids.len - pos;
                    if (self.ane != null and rem - 1 >= self.ane_min_tokens) {
                        const take = @min(rem - 1, 2 * qwen4_ane_mod.max_rows);
                        var snap = try self.snapshotStateNoEval(&.{});
                        defer snap.deinit();
                        if (self.forwardAneTwoStepChunk(ids[pos .. pos + take])) {
                            pos += take;
                            continue;
                        } else |err| {
                            std.log.warn("[qwen4_ane] runtime error ({}); falling back to GPU and disabling ANE", .{err});
                            try self.restoreState(&snap);
                            self.disableAne();
                        }
                    }
                    const step = @min(rem - 1, chunk_size);
                    var dummy = try self.forwardChunk(ids[pos .. pos + step], true, null, false);
                    dummy.deinit();
                    try self.evalStates();
                    pos += step;
                }
            } else {
                while (pos + chunk_size < ids.len) : (pos += chunk_size) {
                    var dummy = try self.forwardChunk(ids[pos .. pos + chunk_size], true, null, false);
                    dummy.deinit();
                    try self.evalStates();
                }
            }
        }
        const tail = ids[pos..];
        var tap = HiddenTap.init(tap_ids);
        defer tap.deinit();
        var h0 = try self.embedLookup(tail);
        defer h0.deinit();
        var logits = try self.forwardFromEmbed(h0, tail, last_only, null, true, null, null, &tap, null);
        errdefer logits.deinit();
        const th = try tap.finish(self.ctx);
        return .{ .logits = logits, .tap_hidden = th };
    }

    /// P5 DFlash2 verify step: zero-copy refcount snapshot of all 4 state families,
    /// runs `ids` (`L <= 8`), returning `[1, L, V]` logits, tapped hidden rows, and
    /// lightweight per-layer verify caches for zero-replay `commitVerify(out, accepted)`.
    pub fn forwardVerify(self: *Qwen4ServingModel, ids: []const u32, tap_ids: ?[]const usize) !Qwen4VerifyOut {
        if (ids.len == 0) return error.EmptyInput;
        var pre_snap = try self.snapshotStateNoEval(&.{});
        errdefer {
            self.restoreState(&pre_snap) catch {};
            pre_snap.deinit();
        }

        const replay_cache = try self.allocator.alloc(LayerVerifyCache, self.layers.len);
        @memset(replay_cache, .{});
        errdefer {
            for (replay_cache) |*rc| rc.deinit();
            self.allocator.free(replay_cache);
        }

        const ids_copy = try self.allocator.dupe(u32, ids);
        errdefer self.allocator.free(ids_copy);

        var tap_opt: ?HiddenTap = if (tap_ids) |tids| HiddenTap.init(tids) else null;
        defer if (tap_opt) |*t| t.deinit();

        verify_qmm.arm();
        defer verify_qmm.disarm();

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
            replay_cache,
        );
        errdefer logits.deinit();

        const th = if (tap_opt) |*t| try t.finish(self.ctx) else null;
        return .{
            .logits = logits,
            .tap_hidden = th,
            .pre_snap = pre_snap,
            .replay_cache = replay_cache,
            .ids = ids_copy,
            .allocator = self.allocator,
        };
    }

    /// Zero-replay atomic commit of `accepted` (`0 .. v.ids.len`) tokens from `v`:
    /// slices KV/QSA/PLE/conv caches and runs ONLY the 0.5 ms GDN delta-rule scan
    /// on saved `(q, k, v, in_all)` — ZERO 40-layer replay!
    pub fn commitVerify(self: *Qwen4ServingModel, v: *Qwen4VerifyOut, accepted: usize) !void {
        if (accepted >= v.ids.len) return; // all accepted — current state is exact
        if (accepted == 0) {
            try self.restoreState(&v.pre_snap);
            return;
        }
        const acc_i: i32 = @intCast(accepted);
        const ctx = self.ctx;
        self.rope_delta = v.pre_snap.rope_delta;

        for (self.layers, 0..) |*layer, li| {
            const pre = &v.pre_snap.layers[li];
            const st = &self.states[li];
            const rc = &v.replay_cache[li];

            // 1. PLE rollback (layer 1): restore history + advance by accepted, slice conv_state
            if (layer.ple) |*ple| {
                if (pre.ple) |pre_p| {
                    var hist = pre_p.history;
                    const num_heads = ple.table_store.heads.len;
                    const tmp_rows = try self.allocator.alloc(i64, accepted * num_heads);
                    defer self.allocator.free(tmp_rows);
                    hist.hashTokens(v.ids[0..accepted], &ple.table_store.mults, ple.table_store.primes, ple.table_store.heads_per_ngram, tmp_rows);

                    const hyper_w = ple.hc_count * ple.hidden_size;
                    var prev_c_owned: ?Array = null;
                    defer if (prev_c_owned) |*a| a.deinit();
                    const prev_c = if (pre_p.conv_state) |cs|
                        cs
                    else blk: {
                        prev_c_owned = try Array.zeros(self.allocator, &[_]i32{ 1, 9, hyper_w }, .bfloat16);
                        break :blk prev_c_owned.?;
                    };
                    var c_acc = try ops.slice(ctx, rc.ple_c_in.?, &[_]i32{ 0, 0, 0 }, &[_]i32{ 1, acc_i, hyper_w }, &[_]i32{ 1, 1, 1 });
                    defer c_acc.deinit();
                    var full_c = try shape_mod.concatenateAxis(ctx, &[_]Array{ prev_c, c_acc }, 1);
                    defer full_c.deinit();
                    const new_ple_conv = try ops.slice(ctx, full_c, &[_]i32{ 0, acc_i, 0 }, &[_]i32{ 1, acc_i + 9, hyper_w }, &[_]i32{ 1, 1, 1 });
                    if (st.ple) |*sp| sp.deinit();
                    st.ple = .{ .conv_state = new_ple_conv, .history = hist };
                }
            }

            // 2. Mixer rollback
            switch (layer.mixer) {
                .linear => |*lin| {
                    // Conv state: slice last 3 rows of [pre_conv, in_all[0..accepted, 0..8192]]
                    var prev_conv_owned: ?Array = null;
                    defer if (prev_conv_owned) |*a| a.deinit();
                    const prev_conv = if (pre.gdn.conv_state) |cs|
                        cs
                    else blk: {
                        prev_conv_owned = try Array.zeros(self.allocator, &[_]i32{ 1, 3, lin.qkv_dim }, .bfloat16);
                        break :blk prev_conv_owned.?;
                    };
                    var qkv_acc = try ops.slice(ctx, rc.in_all.?, &[_]i32{ 0, 0, 0 }, &[_]i32{ 1, acc_i, lin.qkv_dim }, &[_]i32{ 1, 1, 1 });
                    defer qkv_acc.deinit();
                    var full_conv = try shape_mod.concatenateAxis(ctx, &[_]Array{ prev_conv, qkv_acc }, 1);
                    defer full_conv.deinit();
                    const new_conv = try ops.slice(ctx, full_conv, &[_]i32{ 0, acc_i, 0 }, &[_]i32{ 1, acc_i + 3, lin.qkv_dim }, &[_]i32{ 1, 1, 1 });
                    if (st.gdn.conv_state) |*old| old.deinit();
                    st.gdn.conv_state = new_conv;

                    // SSM state: fast wide Metal scan for `accepted` steps on saved (q, k, v, in_all)!
                    var pre_ssm_owned: ?Array = null;
                    defer if (pre_ssm_owned) |*a| a.deinit();
                    const pre_ssm = if (pre.gdn.ssm_state) |ss|
                        ss
                    else blk: {
                        pre_ssm_owned = try Array.zeros(self.allocator, &[_]i32{ 1, lin.hv, lin.dv, lin.dk }, .float32);
                        break :blk pre_ssm_owned.?;
                    };
                    const wide = (try runQwen4GdnWide(
                        self.allocator,
                        ctx,
                        rc.q_norm.?,
                        rc.k_norm.?,
                        rc.v_f32.?,
                        rc.in_all.?,
                        lin.neg_exp_a_log,
                        lin.dt_bias,
                        pre_ssm,
                        acc_i,
                    )) orelse return error.MlxError;
                    wide.y.deinit();
                    if (st.gdn.ssm_state) |*old| old.deinit();
                    st.gdn.ssm_state = wide.s_out;
                },
                .full => |*fa| {
                    // Instant O(1) rollback on pre-allocated KV slabs (just rewind offset!)
                    const new_len = pre.full.offset + acc_i;
                    if (st.full.qsa.raw_k) |*rk| {
                        const sh = rk.shape();
                        const next_rk = try ops.slice(ctx, rk.*, &[_]i32{ 0, 0, 0 }, &[_]i32{ sh[0], new_len, sh[2] }, &[_]i32{ 1, 1, 1 });
                        rk.deinit();
                        rk.* = next_rk;
                    }
                    const new_blocks = @divTrunc(new_len, fa.idx_compress_ratio);
                    if (new_blocks == 0) {
                        if (st.full.qsa.block_k) |*bk| bk.deinit();
                        st.full.qsa.block_k = null;
                    } else if (st.full.qsa.block_k) |*bk| {
                        const sh = bk.shape();
                        const next_bk = try ops.slice(ctx, bk.*, &[_]i32{ 0, 0, 0 }, &[_]i32{ sh[0], new_blocks, sh[2] }, &[_]i32{ 1, 1, 1 });
                        bk.deinit();
                        bk.* = next_bk;
                    }
                    st.full.qsa.pooled_blocks = new_blocks;
                    st.full.offset = new_len;
                },
            }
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

    /// Evaluates recurrent/KV states between prefill chunks in ONE batched GPU sync
    /// (instead of 100+ individual synchronous barriers).
    fn evalStates(self: *Qwen4ServingModel) !void {
        const vec = c.c.mlx_vector_array_new();
        defer _ = c.c.mlx_vector_array_free(vec);
        for (self.states) |*st| {
            if (st.gdn.conv_state) |a| try c.check(c.c.mlx_vector_array_append_value(vec, a.inner));
            if (st.gdn.ssm_state) |a| try c.check(c.c.mlx_vector_array_append_value(vec, a.inner));
            if (st.full.k_cache) |a| try c.check(c.c.mlx_vector_array_append_value(vec, a.inner));
            if (st.full.v_cache) |a| try c.check(c.c.mlx_vector_array_append_value(vec, a.inner));
            if (st.full.k_q) |a| try c.check(c.c.mlx_vector_array_append_value(vec, a.inner));
            if (st.full.k_s) |a| try c.check(c.c.mlx_vector_array_append_value(vec, a.inner));
            if (st.full.k_b) |a| try c.check(c.c.mlx_vector_array_append_value(vec, a.inner));
            if (st.full.v_q) |a| try c.check(c.c.mlx_vector_array_append_value(vec, a.inner));
            if (st.full.v_s) |a| try c.check(c.c.mlx_vector_array_append_value(vec, a.inner));
            if (st.full.v_b) |a| try c.check(c.c.mlx_vector_array_append_value(vec, a.inner));
            if (st.full.qsa.raw_k) |a| try c.check(c.c.mlx_vector_array_append_value(vec, a.inner));
            if (st.full.qsa.block_k) |a| try c.check(c.c.mlx_vector_array_append_value(vec, a.inner));
            if (st.ple) |*p| {
                if (p.conv_state) |a| try c.check(c.c.mlx_vector_array_append_value(vec, a.inner));
            }
        }
        try c.check(c.c.mlx_eval(vec));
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
        const chunk_size: usize = 1024;
        if (last_only and hook == null and ids.len > chunk_size) {
            var pos: usize = 0;
            if (self.ane != null) {
                while (ids.len - pos > chunk_size) {
                    const rem = ids.len - pos;
                    if (self.ane != null and rem - 1 >= self.ane_min_tokens) {
                        const take = @min(rem - 1, 2 * qwen4_ane_mod.max_rows);
                        var snap = try self.snapshotStateNoEval(&.{});
                        defer snap.deinit();
                        if (self.forwardAneTwoStepChunk(ids[pos .. pos + take])) {
                            pos += take;
                            continue;
                        } else |err| {
                            std.log.warn("[qwen4_ane] runtime error ({}); falling back to GPU and disabling ANE", .{err});
                            try self.restoreState(&snap);
                            self.disableAne();
                        }
                    }
                    const step = @min(rem - 1, chunk_size);
                    var dummy = try self.forwardChunk(ids[pos .. pos + step], true, null, false);
                    dummy.deinit();
                    try self.evalStates();
                    pos += step;
                }
            } else {
                while (pos + chunk_size < ids.len) : (pos += chunk_size) {
                    var dummy = try self.forwardChunk(ids[pos .. pos + chunk_size], true, null, false);
                    dummy.deinit();
                    try self.evalStates();
                }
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
        return self.forwardVisionPrefillInner(ids, image_features, image_blocks, null);
    }

    /// Multimodal prefill with DFlash2 tapped hidden capture.
    pub fn forwardVisionPrefillTapped(
        self: *Qwen4ServingModel,
        ids: []const u32,
        image_features: []const Array,
        image_blocks: []const [3]i32,
        tap_ids: []const usize,
    ) !struct { logits: Array, tap_hidden: Array } {
        var tap = HiddenTap.init(tap_ids);
        defer tap.deinit();
        var logits = try self.forwardVisionPrefillInner(ids, image_features, image_blocks, &tap);
        errdefer logits.deinit();
        const th = try tap.finish(self.ctx);
        return .{ .logits = logits, .tap_hidden = th };
    }

    fn forwardVisionPrefillInner(
        self: *Qwen4ServingModel,
        ids: []const u32,
        image_features: []const Array,
        image_blocks: []const [3]i32,
        tap: ?*HiddenTap,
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
        return self.forwardFromEmbed(h0, ids, true, null, true, mrope_tabs, block_mrope_opt, tap, null);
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
        return self.forwardFromEmbed(h0, ids, last_only, hook, compute_logits, null, null, null, null);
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
        replay_cache: ?[]LayerVerifyCache,
    ) !Array {
        const s: i32 = @intCast(ids.len);
        if (hook) |hk| try hk.onTensor(hk.ctx_ptr, "embed", h0);

        var h = try ops.tile(self.ctx, h0, &[_]i32{ 1, 1, @intCast(self.cfg.hc_count) }); // [1, S, 8192]
        errdefer h.deinit();
        var pre_normed: ?Array = null;
        defer if (pre_normed) |*pn| pn.deinit();

        // Overlap Layer 1 PLE NVMe pread on a background thread with Layer 0 GPU execution!
        const PlePrefetch = struct {
            store: *const PleTableStore,
            rows: []i64,
            seq_len: usize,
            raw: ?PleTableStore.RawBuffers = null,
            err: ?anyerror = null,
            thread: ?std.Thread = null,

            fn run(p: *@This()) void {
                p.raw = p.store.preadBuffers(p.rows, p.seq_len) catch |e| {
                    p.err = e;
                    return;
                };
            }
        };
        var ple_pf: ?PlePrefetch = null;
        defer if (ple_pf) |*pf| {
            if (pf.thread) |th| th.join();
            if (pf.raw) |*r| r.deinit();
            self.allocator.free(pf.rows);
        };
        if (ids.len >= 4 and self.layers.len > 1 and self.layers[1].ple != null) {
            const ple1 = &self.layers[1].ple.?;
            const rows = try self.allocator.alloc(i64, ids.len * ple1.table_store.heads.len);
            errdefer self.allocator.free(rows);
            self.states[1].ple.?.history.hashTokens(
                ids,
                &ple1.table_store.mults,
                ple1.table_store.primes,
                ple1.table_store.heads_per_ngram,
                rows,
            );
            ple_pf = .{
                .store = &ple1.table_store,
                .rows = rows,
                .seq_len = ids.len,
            };
            ple_pf.?.thread = std.Thread.spawn(.{}, PlePrefetch.run, .{&ple_pf.?}) catch null;
            if (ple_pf.?.thread == null) ple_pf.?.run();
        }

        const prof = (std.c.getenv("DMLX_QWEN4_PROF") != null and s >= 256);
        var prof_ple_ns: u64 = 0;
        var prof_gdn_ns: u64 = 0;
        var prof_full_ns: u64 = 0;
        var prof_moe_ns: u64 = 0;
        var prof_hc_ns: u64 = 0;
        const profNow = struct {
            fn f() u64 {
                var ts: std.c.timespec = undefined;
                _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
                return @intCast(@as(i128, ts.sec) * 1_000_000_000 + ts.nsec);
            }
        }.f;

        var tag_buf: [32]u8 = undefined;
        for (self.layers, 0..) |*layer, li| {
            // 1. Optional PLE (layer 1)
            if (layer.ple) |*ple| {
                const tp0 = if (prof) blk: {
                    try h.eval();
                    break :blk profNow();
                } else 0;
                if (pre_normed) |*pn| {
                    pn.deinit();
                    pre_normed = null;
                }
                var prefetched_ptr: ?*const PleTableStore.RawBuffers = null;
                if (li == 1) {
                    if (ple_pf) |*pf| {
                        if (pf.thread) |th| {
                            th.join();
                            pf.thread = null;
                        }
                        if (pf.err) |e| return e;
                        if (pf.raw) |*r| prefetched_ptr = r;
                    }
                }
                const h_ple = try ple.forwardCapturePrefetched(
                    self.allocator,
                    self.ctx,
                    h,
                    ids,
                    &self.states[li].ple.?,
                    if (replay_cache) |rc| &rc[li].ple_c_in else null,
                    prefetched_ptr,
                );
                h.deinit();
                h = h_ple;
                if (prof) {
                    try h.eval();
                    prof_ple_ns += profNow() - tp0;
                }
            }

            // 2. Attention / GDN hyper-connection -> mixer -> fused combine + mlp rmsnorm
            const th0 = if (prof) profNow() else 0;
            var attn_mix = if (pre_normed) |*pn| blk: {
                const m = try layer.attn_hc.forwardFromNormed(self.ctx, pn.*);
                pn.deinit();
                pre_normed = null;
                break :blk m;
            } else try layer.attn_hc.forward(self.ctx, h);
            defer attn_mix.deinit();
            // DFlash2 tap: layer `li`'s attn_hc mixed output is the tap for target `li - 1`
            if (tap) |t| try t.maybeCapture(self.ctx, li, attn_mix.mixed);
            if (prof) {
                try attn_mix.mixed.eval();
                prof_hc_ns += profNow() - th0;
            }

            const tm0 = if (prof) profNow() else 0;
            var attn_out = switch (layer.mixer) {
                .linear => |*lin| try lin.forward(self.allocator, self.ctx, attn_mix.mixed, &self.states[li].gdn, if (replay_cache) |rc| &rc[li] else null),
                .full => |*fa| try fa.forward(self.allocator, self.ctx, attn_mix.mixed, &self.states[li].full, self.rope_delta, mrope, block_mrope),
            };
            defer attn_out.deinit();
            if (prof) {
                try attn_out.eval();
                const dt = profNow() - tm0;
                switch (layer.mixer) {
                    .linear => prof_gdn_ns += dt,
                    .full => prof_full_ns += dt,
                }
            }

            const th1 = if (prof) profNow() else 0;
            const attn_pair = try layer.attn_hc.combineAndNorm(self.ctx, h, attn_out, attn_mix.inject.?, layer.mlp_hc.hc_norm);
            h.deinit();
            h = attn_pair[0];
            var mlp_normed = attn_pair[1];

            // 3. MoE hyper-connection -> MoE -> fused combine + next rmsnorm
            var mlp_mix = try layer.mlp_hc.forwardFromNormed(self.ctx, mlp_normed);
            mlp_normed.deinit();
            defer mlp_mix.deinit();
            if (prof) {
                try mlp_mix.mixed.eval();
                prof_hc_ns += profNow() - th1;
            }

            const tmoe0 = if (prof) profNow() else 0;
            var moe_out = try layer.moe.forward(self.ctx, mlp_mix.mixed);
            defer moe_out.deinit();
            if (prof) {
                try moe_out.eval();
                prof_moe_ns += profNow() - tmoe0;
            }

            const th2 = if (prof) profNow() else 0;
            const next_w: ?Array = if (li + 1 < self.layers.len)
                (if (self.layers[li + 1].ple == null) self.layers[li + 1].attn_hc.hc_norm else null)
            else if (compute_logits)
                self.final_mixer.hc_norm
            else
                null;

            if (next_w) |nw| {
                const mlp_pair = try layer.mlp_hc.combineAndNorm(self.ctx, h, moe_out, mlp_mix.inject.?, nw);
                h.deinit();
                h = mlp_pair[0];
                pre_normed = mlp_pair[1];
            } else {
                const h_after_mlp = try layer.mlp_hc.combine(self.ctx, h, moe_out, mlp_mix.inject.?);
                h.deinit();
                h = h_after_mlp;
            }
            if (prof) {
                try h.eval();
                prof_hc_ns += profNow() - th2;
            }

            if (hook) |hk| {
                const tag = try std.fmt.bufPrint(&tag_buf, "layer_{d}", .{li});
                try hk.onTensor(hk.ctx_ptr, tag, h);
            }

            // Stream work to GPU asynchronously at layer 0 (when overlapping PLE pread)
            // and every 4 layers (1, 5, 9, ...) so GPU starts executing immediately!
            if (hook == null and ((li == 0 and ple_pf != null) or (li & 3) == 1)) {
                const vec = c.c.mlx_vector_array_new();
                defer _ = c.c.mlx_vector_array_free(vec);
                try c.check(c.c.mlx_vector_array_append_value(vec, h.inner));
                if (pre_normed) |pn| try c.check(c.c.mlx_vector_array_append_value(vec, pn.inner));
                _ = c.c.mlx_async_eval(vec);
            }
        }

        if (prof) {
            const toMs = struct {
                fn f(ns: u64) f64 {
                    return @as(f64, @floatFromInt(ns)) / 1e6;
                }
            }.f;
            const tot = toMs(prof_ple_ns + prof_gdn_ns + prof_full_ns + prof_moe_ns + prof_hc_ns);
            std.debug.print(
                "[qwen4-prof S={d}] total={d:.1}ms | GDN(30)={d:.1}ms ({d:.1}%) | Full(10)={d:.1}ms ({d:.1}%) | MoE(40)={d:.1}ms ({d:.1}%) | HC={d:.1}ms ({d:.1}%) | PLE={d:.1}ms ({d:.1}%)\n",
                .{
                    s,                  tot,
                    toMs(prof_gdn_ns),  100.0 * toMs(prof_gdn_ns) / tot,
                    toMs(prof_full_ns), 100.0 * toMs(prof_full_ns) / tot,
                    toMs(prof_moe_ns),  100.0 * toMs(prof_moe_ns) / tot,
                    toMs(prof_hc_ns),   100.0 * toMs(prof_hc_ns) / tot,
                    toMs(prof_ple_ns),  100.0 * toMs(prof_ple_ns) / tot,
                },
            );
        }

        if (!compute_logits) {
            return h;
        }

        // 4. Final hyper_connection_mixer (no final norm)
        var final_mix = if (pre_normed) |*pn| blk: {
            const m = try self.final_mixer.forwardFromNormed(self.ctx, pn.*);
            pn.deinit();
            pre_normed = null;
            break :blk m;
        } else try self.final_mixer.forward(self.ctx, h);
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
