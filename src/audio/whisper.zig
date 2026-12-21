// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

//! Native `mlx-c` Whisper Speech-to-Text engine (Encoder-Decoder with precomputed
//! cross-attention KV cache and autoregressive self-attention KV cache).
//!
//! Loads standard MLX Whisper safetensors checkpoints (e.g.
//! `mlx-community/whisper-large-v3-turbo-asr-fp16` and 4-bit quantized variants)
//! directly into Unified Memory without Python or external binaries.

const std = @import("std");
const mlx = @import("mlx");
const gpu_lock = @import("../gpu_lock.zig");
const mel_mod = @import("mel.zig");
const tokenizer_mod = @import("../tokenizer.zig");
const pthread = std.c;

const Array = mlx.Array;
const EagerContext = mlx.ops.EagerContext;

fn gpuCtx(allocator: std.mem.Allocator) EagerContext {
    const dev = mlx.c.c.mlx_device_new_type(mlx.c.c.MLX_GPU, 0);
    defer _ = mlx.c.c.mlx_device_free(dev);
    return EagerContext.initWithStream(allocator, .{ .inner = mlx.c.c.mlx_stream_new_thread_unsafe(dev) });
}

fn freeCtx(ctx: EagerContext) void {
    _ = mlx.c.c.mlx_stream_free(ctx.stream.inner);
}
const TensorIndex = mlx.safetensors_reader.TensorIndex;
const QuantConfig = mlx.quantize.QuantConfig;
const QuantizedWeight = mlx.quantize.QuantizedWeight;

pub const WhisperConfig = struct {
    n_mels: usize = 128,
    n_audio_ctx: usize = 1500,
    n_audio_state: usize = 1280,
    n_audio_head: usize = 20,
    n_audio_layer: usize = 32,
    n_vocab: usize = 51866,
    n_text_ctx: usize = 448,
    n_text_state: usize = 1280,
    n_text_head: usize = 20,
    n_text_layer: usize = 4,
    quant_bits: u8 = 4,
    quant_group_size: u16 = 64,
    eos_token_id: u32 = 50257,
    sot_token_id: u32 = 50258,
};

pub const Linear = struct {
    weight_t: ?Array = null,
    quant: ?QuantizedWeight = null,
    bias: ?Array = null,

    pub fn deinit(self: *Linear) void {
        if (self.weight_t) |*w| w.deinit();
        if (self.quant) |*q| {
            q.data.deinit();
            q.scales.deinit();
            q.biases.deinit();
        }
        if (self.bias) |*b| b.deinit();
    }

    pub fn load(
        allocator: std.mem.Allocator,
        ctx: EagerContext,
        idx: *TensorIndex,
        prefix: []const u8,
        qcfg: QuantConfig,
    ) !Linear {
        const w_name = try std.fmt.allocPrint(allocator, "{s}.weight", .{prefix});
        defer allocator.free(w_name);
        const s_name = try std.fmt.allocPrint(allocator, "{s}.scales", .{prefix});
        defer allocator.free(s_name);
        const qb_name = try std.fmt.allocPrint(allocator, "{s}.biases", .{prefix});
        defer allocator.free(qb_name);
        const b_name = try std.fmt.allocPrint(allocator, "{s}.bias", .{prefix});
        defer allocator.free(b_name);

        var lin = Linear{};
        errdefer lin.deinit();

        if (idx.contains(s_name)) {
            var w = try idx.loadTensor(w_name);
            errdefer w.deinit();
            var sc = try idx.loadTensor(s_name);
            errdefer sc.deinit();
            var qb = try idx.loadTensor(qb_name);
            errdefer qb.deinit();
            lin.quant = .{
                .data = w,
                .scales = sc,
                .biases = qb,
                .config = qcfg,
                .original_shape = &.{},
            };
        } else {
            var w = try idx.loadTensor(w_name);
            defer w.deinit();
            lin.weight_t = try mlx.ops.transposeAxes(ctx, w, &.{ 1, 0 });
        }

        if (idx.contains(b_name)) {
            lin.bias = try idx.loadTensor(b_name);
        }
        return lin;
    }

    pub fn forward(self: *const Linear, ctx: EagerContext, x: Array) !Array {
        var y = if (self.quant) |q|
            try mlx.quantize.quantizedMatmul(ctx, x, q, true)
        else
            try mlx.ops.matmul(ctx, x, self.weight_t.?);
        if (self.bias) |b| {
            defer y.deinit();
            return try mlx.ops.add(ctx, y, b);
        }
        return y;
    }
};

pub const LayerNorm = struct {
    weight: Array,
    bias: Array,

    pub fn deinit(self: *LayerNorm) void {
        self.weight.deinit();
        self.bias.deinit();
    }

    pub fn load(allocator: std.mem.Allocator, idx: *TensorIndex, prefix: []const u8) !LayerNorm {
        const w_name = try std.fmt.allocPrint(allocator, "{s}.weight", .{prefix});
        defer allocator.free(w_name);
        const b_name = try std.fmt.allocPrint(allocator, "{s}.bias", .{prefix});
        defer allocator.free(b_name);
        var w = try idx.loadTensor(w_name);
        errdefer w.deinit();
        const b = try idx.loadTensor(b_name);
        return .{ .weight = w, .bias = b };
    }

    pub fn forward(self: *const LayerNorm, ctx: EagerContext, x: Array) !Array {
        return mlx.fast.layerNorm(ctx, x, self.weight, self.bias, 1e-5);
    }
};

pub const MultiHeadAttention = struct {
    query: Linear,
    key: Linear,
    value: Linear,
    out: Linear,
    n_head: usize,

    pub fn deinit(self: *MultiHeadAttention) void {
        self.query.deinit();
        self.key.deinit();
        self.value.deinit();
        self.out.deinit();
    }

    pub fn load(
        allocator: std.mem.Allocator,
        ctx: EagerContext,
        idx: *TensorIndex,
        prefix: []const u8,
        n_head: usize,
        qcfg: QuantConfig,
    ) !MultiHeadAttention {
        const qp = try std.fmt.allocPrint(allocator, "{s}.query", .{prefix});
        defer allocator.free(qp);
        const kp = try std.fmt.allocPrint(allocator, "{s}.key", .{prefix});
        defer allocator.free(kp);
        const vp = try std.fmt.allocPrint(allocator, "{s}.value", .{prefix});
        defer allocator.free(vp);
        const op = try std.fmt.allocPrint(allocator, "{s}.out", .{prefix});
        defer allocator.free(op);

        var q = try Linear.load(allocator, ctx, idx, qp, qcfg);
        errdefer q.deinit();
        var k = try Linear.load(allocator, ctx, idx, kp, qcfg);
        errdefer k.deinit();
        var v = try Linear.load(allocator, ctx, idx, vp, qcfg);
        errdefer v.deinit();
        const o = try Linear.load(allocator, ctx, idx, op, qcfg);
        return .{ .query = q, .key = k, .value = v, .out = o, .n_head = n_head };
    }

    fn splitHeads(ctx: EagerContext, x: Array, n_head: usize) !Array {
        const s = x.shape();
        const b = s[0];
        const t = s[1];
        const d = s[2];
        const nh: i32 = @intCast(n_head);
        const hd = @divExact(d, nh);
        var reshaped = try mlx.ops.reshape(ctx, x, &.{ b, t, nh, hd });
        defer reshaped.deinit();
        return try mlx.ops.transposeAxes(ctx, reshaped, &.{ 0, 2, 1, 3 });
    }

    pub fn projectKV(self: *const MultiHeadAttention, ctx: EagerContext, xa: Array) !struct { k: Array, v: Array } {
        var k_lin = try self.key.forward(ctx, xa);
        defer k_lin.deinit();
        var v_lin = try self.value.forward(ctx, xa);
        defer v_lin.deinit();
        var k = try splitHeads(ctx, k_lin, self.n_head);
        errdefer k.deinit();
        const v = try splitHeads(ctx, v_lin, self.n_head);
        return .{ .k = k, .v = v };
    }

    pub fn forwardSelf(
        self: *const MultiHeadAttention,
        ctx: EagerContext,
        x: Array,
        causal: bool,
        kv_cache_k: ?*Array,
        kv_cache_v: ?*Array,
    ) !Array {
        var q_lin = try self.query.forward(ctx, x);
        defer q_lin.deinit();
        var k_lin = try self.key.forward(ctx, x);
        defer k_lin.deinit();
        var v_lin = try self.value.forward(ctx, x);
        defer v_lin.deinit();

        var q = try splitHeads(ctx, q_lin, self.n_head);
        defer q.deinit();
        var k_new = try splitHeads(ctx, k_lin, self.n_head);
        var v_new = try splitHeads(ctx, v_lin, self.n_head);

        var k_use: Array = undefined;
        var v_use: Array = undefined;
        var owned_kv = false;
        if (kv_cache_k != null and kv_cache_v != null) {
            if (kv_cache_k.?.*.shape()[2] > 0) {
                const k_cat = try mlx.shape.concatenateAxis(ctx, &.{ kv_cache_k.?.*, k_new }, 2);
                const v_cat = try mlx.shape.concatenateAxis(ctx, &.{ kv_cache_v.?.*, v_new }, 2);
                k_new.deinit();
                v_new.deinit();
                kv_cache_k.?.*.deinit();
                kv_cache_v.?.*.deinit();
                kv_cache_k.?.* = k_cat;
                kv_cache_v.?.* = v_cat;
            } else {
                kv_cache_k.?.*.deinit();
                kv_cache_v.?.*.deinit();
                kv_cache_k.?.* = k_new;
                kv_cache_v.?.* = v_new;
            }
            k_use = kv_cache_k.?.*;
            v_use = kv_cache_v.?.*;
        } else {
            k_use = k_new;
            v_use = v_new;
            owned_kv = true;
        }
        defer if (owned_kv) {
            k_use.deinit();
            v_use.deinit();
        };

        const head_dim: f32 = @floatFromInt(q.shape()[3]);
        const scale: f32 = 1.0 / @sqrt(head_dim);
        const mask_mode: []const u8 = if (causal and q.shape()[2] > 1) "causal" else "";

        var attn = try mlx.fast.scaledDotProductAttention(ctx, q, k_use, v_use, scale, mask_mode, null, null);
        defer attn.deinit();

        var attn_t = try mlx.ops.transposeAxes(ctx, attn, &.{ 0, 2, 1, 3 });
        defer attn_t.deinit();
        const xs = x.shape();
        var merged = try mlx.ops.reshape(ctx, attn_t, &.{ xs[0], xs[1], xs[2] });
        defer merged.deinit();
        return try self.out.forward(ctx, merged);
    }

    pub fn forwardCross(
        self: *const MultiHeadAttention,
        ctx: EagerContext,
        x: Array,
        cross_k: Array,
        cross_v: Array,
    ) !Array {
        var q_lin = try self.query.forward(ctx, x);
        defer q_lin.deinit();
        var q = try splitHeads(ctx, q_lin, self.n_head);
        defer q.deinit();

        const head_dim: f32 = @floatFromInt(q.shape()[3]);
        const scale: f32 = 1.0 / @sqrt(head_dim);
        var attn = try mlx.fast.scaledDotProductAttention(ctx, q, cross_k, cross_v, scale, "", null, null);
        defer attn.deinit();

        var attn_t = try mlx.ops.transposeAxes(ctx, attn, &.{ 0, 2, 1, 3 });
        defer attn_t.deinit();
        const xs = x.shape();
        var merged = try mlx.ops.reshape(ctx, attn_t, &.{ xs[0], xs[1], xs[2] });
        defer merged.deinit();
        return try self.out.forward(ctx, merged);
    }
};

pub const ResidualAttentionBlock = struct {
    attn: MultiHeadAttention,
    attn_ln: LayerNorm,
    cross_attn: ?MultiHeadAttention = null,
    cross_attn_ln: ?LayerNorm = null,
    mlp1: Linear,
    mlp2: Linear,
    mlp_ln: LayerNorm,

    pub fn deinit(self: *ResidualAttentionBlock) void {
        self.attn.deinit();
        self.attn_ln.deinit();
        if (self.cross_attn) |*ca| ca.deinit();
        if (self.cross_attn_ln) |*caln| caln.deinit();
        self.mlp1.deinit();
        self.mlp2.deinit();
        self.mlp_ln.deinit();
    }

    pub fn load(
        allocator: std.mem.Allocator,
        ctx: EagerContext,
        idx: *TensorIndex,
        prefix: []const u8,
        n_head: usize,
        has_cross: bool,
        qcfg: QuantConfig,
    ) !ResidualAttentionBlock {
        const ap = try std.fmt.allocPrint(allocator, "{s}.attn", .{prefix});
        defer allocator.free(ap);
        const alnp = try std.fmt.allocPrint(allocator, "{s}.attn_ln", .{prefix});
        defer allocator.free(alnp);
        const m1p = try std.fmt.allocPrint(allocator, "{s}.mlp1", .{prefix});
        defer allocator.free(m1p);
        const m2p = try std.fmt.allocPrint(allocator, "{s}.mlp2", .{prefix});
        defer allocator.free(m2p);
        const mlnp = try std.fmt.allocPrint(allocator, "{s}.mlp_ln", .{prefix});
        defer allocator.free(mlnp);

        var attn = try MultiHeadAttention.load(allocator, ctx, idx, ap, n_head, qcfg);
        errdefer attn.deinit();
        var attn_ln = try LayerNorm.load(allocator, idx, alnp);
        errdefer attn_ln.deinit();

        var cross_attn: ?MultiHeadAttention = null;
        var cross_attn_ln: ?LayerNorm = null;
        errdefer {
            if (cross_attn) |*ca| ca.deinit();
            if (cross_attn_ln) |*caln| caln.deinit();
        }
        if (has_cross) {
            const cap = try std.fmt.allocPrint(allocator, "{s}.cross_attn", .{prefix});
            defer allocator.free(cap);
            const calnp = try std.fmt.allocPrint(allocator, "{s}.cross_attn_ln", .{prefix});
            defer allocator.free(calnp);
            cross_attn = try MultiHeadAttention.load(allocator, ctx, idx, cap, n_head, qcfg);
            cross_attn_ln = try LayerNorm.load(allocator, idx, calnp);
        }

        var mlp1 = try Linear.load(allocator, ctx, idx, m1p, qcfg);
        errdefer mlp1.deinit();
        var mlp2 = try Linear.load(allocator, ctx, idx, m2p, qcfg);
        errdefer mlp2.deinit();
        const mlp_ln = try LayerNorm.load(allocator, idx, mlnp);

        return .{
            .attn = attn,
            .attn_ln = attn_ln,
            .cross_attn = cross_attn,
            .cross_attn_ln = cross_attn_ln,
            .mlp1 = mlp1,
            .mlp2 = mlp2,
            .mlp_ln = mlp_ln,
        };
    }

    pub fn forward(
        self: *const ResidualAttentionBlock,
        ctx: EagerContext,
        x_in: Array,
        causal: bool,
        self_k: ?*Array,
        self_v: ?*Array,
        cross_k: ?Array,
        cross_v: ?Array,
    ) !Array {
        var ln1 = try self.attn_ln.forward(ctx, x_in);
        defer ln1.deinit();
        var sa = try self.attn.forwardSelf(ctx, ln1, causal, self_k, self_v);
        defer sa.deinit();
        var h = try mlx.ops.add(ctx, x_in, sa);
        errdefer h.deinit();

        if (self.cross_attn) |*ca| {
            var ln_c = try self.cross_attn_ln.?.forward(ctx, h);
            defer ln_c.deinit();
            var c_out = try ca.forwardCross(ctx, ln_c, cross_k.?, cross_v.?);
            defer c_out.deinit();
            const h2 = try mlx.ops.add(ctx, h, c_out);
            h.deinit();
            h = h2;
        }

        var ln2 = try self.mlp_ln.forward(ctx, h);
        defer ln2.deinit();
        var m1 = try self.mlp1.forward(ctx, ln2);
        defer m1.deinit();
        var act = try mlx.activations.gelu(ctx, m1);
        defer act.deinit();
        var m2 = try self.mlp2.forward(ctx, act);
        defer m2.deinit();
        const out = try mlx.ops.add(ctx, h, m2);
        h.deinit();
        return out;
    }
};

const Closure = mlx.closure.Closure;

var whisper_enc_stream: ?mlx.c.c.mlx_stream = null;

/// Compiled single Whisper encoder block (`batch = 1`, `head_dim = 64`,
/// unquantized weights) bound to `WhisperModel.ctx`'s dedicated GPU stream.
/// Uses 2D `[T, D]` activations for fused `ops.addmm` and lets `mlx.compile`
/// fuse GELU + residual adds across all 32 layers.
fn encBlockClosureBody(inputs: []const Array, allocator: std.mem.Allocator) error{MlxError}![]Array {
    if (inputs.len != 16) return error.MlxError;
    const stream = whisper_enc_stream orelse return error.MlxError;
    const ctx = EagerContext.initWithStream(allocator, .{ .inner = stream });

    const x_in = inputs[0];
    const ln1_w = inputs[1];
    const ln1_b = inputs[2];
    const q_w = inputs[3];
    const q_b = inputs[4];
    const k_w = inputs[5];
    const v_w = inputs[6];
    const v_b = inputs[7];
    const o_w = inputs[8];
    const o_b = inputs[9];
    const ln2_w = inputs[10];
    const ln2_b = inputs[11];
    const m1_w = inputs[12];
    const m1_b = inputs[13];
    const m2_w = inputs[14];
    const m2_b = inputs[15];

    const xs = x_in.shape();
    const b = xs[0];
    const t = xs[1];
    const d = xs[2];
    if (b != 1) return error.MlxError;
    const hd: i32 = 64;
    const nh: i32 = @divExact(d, hd);

    var x_2d = mlx.ops.reshape(ctx, x_in, &.{ t, d }) catch return error.MlxError;
    defer x_2d.deinit();

    var ln1 = mlx.fast.layerNorm(ctx, x_2d, ln1_w, ln1_b, 1e-5) catch return error.MlxError;
    defer ln1.deinit();

    var q_lin = mlx.ops.addmm(ctx, q_b, ln1, q_w, 1.0, 1.0) catch return error.MlxError;
    defer q_lin.deinit();
    var k_lin = mlx.ops.matmul(ctx, ln1, k_w) catch return error.MlxError;
    defer k_lin.deinit();
    var v_lin = mlx.ops.addmm(ctx, v_b, ln1, v_w, 1.0, 1.0) catch return error.MlxError;
    defer v_lin.deinit();

    var q_r = mlx.ops.reshape(ctx, q_lin, &.{ 1, t, nh, hd }) catch return error.MlxError;
    defer q_r.deinit();
    var q = mlx.ops.transposeAxes(ctx, q_r, &.{ 0, 2, 1, 3 }) catch return error.MlxError;
    defer q.deinit();

    var k_r = mlx.ops.reshape(ctx, k_lin, &.{ 1, t, nh, hd }) catch return error.MlxError;
    defer k_r.deinit();
    var k = mlx.ops.transposeAxes(ctx, k_r, &.{ 0, 2, 1, 3 }) catch return error.MlxError;
    defer k.deinit();

    var v_r = mlx.ops.reshape(ctx, v_lin, &.{ 1, t, nh, hd }) catch return error.MlxError;
    defer v_r.deinit();
    var v = mlx.ops.transposeAxes(ctx, v_r, &.{ 0, 2, 1, 3 }) catch return error.MlxError;
    defer v.deinit();

    const scale: f32 = 1.0 / @sqrt(@as(f32, 64.0));
    var attn = mlx.fast.scaledDotProductAttention(ctx, q, k, v, scale, "", null, null) catch return error.MlxError;
    defer attn.deinit();
    var attn_t = mlx.ops.transposeAxes(ctx, attn, &.{ 0, 2, 1, 3 }) catch return error.MlxError;
    defer attn_t.deinit();
    var merged = mlx.ops.reshape(ctx, attn_t, &.{ t, d }) catch return error.MlxError;
    defer merged.deinit();
    var sa = mlx.ops.addmm(ctx, o_b, merged, o_w, 1.0, 1.0) catch return error.MlxError;
    defer sa.deinit();

    var h = mlx.ops.add(ctx, x_2d, sa) catch return error.MlxError;
    defer h.deinit();

    var ln2 = mlx.fast.layerNorm(ctx, h, ln2_w, ln2_b, 1e-5) catch return error.MlxError;
    defer ln2.deinit();
    var m1 = mlx.ops.addmm(ctx, m1_b, ln2, m1_w, 1.0, 1.0) catch return error.MlxError;
    defer m1.deinit();
    var act = mlx.activations.gelu(ctx, m1) catch return error.MlxError;
    defer act.deinit();
    var m2 = mlx.ops.addmm(ctx, m2_b, act, m2_w, 1.0, 1.0) catch return error.MlxError;
    defer m2.deinit();
    var out_2d = mlx.ops.add(ctx, h, m2) catch return error.MlxError;
    defer out_2d.deinit();
    const out_arr = mlx.ops.reshape(ctx, out_2d, &.{ 1, t, d }) catch return error.MlxError;

    const out = allocator.alloc(Array, 1) catch {
        out_arr.deinit();
        return error.MlxError;
    };
    out[0] = out_arr;
    return out;
}

pub const WhisperModel = struct {
    allocator: std.mem.Allocator,
    cfg: WhisperConfig,
    ctx: EagerContext,
    dtype: mlx.Dtype,
    owns_ctx: bool = false,
    enc_block_closure: ?Closure = null,

    // Audio encoder
    conv1_w: Array,
    conv1_b: Array,
    conv2_w: Array,
    conv2_b: Array,
    enc_pos_emb: Array,
    enc_blocks: []ResidualAttentionBlock,
    enc_ln_post: LayerNorm,

    // Text decoder
    tok_emb: Array,
    tok_emb_t: Array,
    dec_pos_emb: Array,
    dec_blocks: []ResidualAttentionBlock,
    dec_ln: LayerNorm,

    // Tokenizer & special token ids
    tok: ?tokenizer_mod.BpeTokenizer = null,
    id_sot: u32 = 50258,
    id_eot: u32 = 50257,
    id_transcribe: u32 = 50360,
    id_translate: u32 = 50359,
    id_no_timestamps: u32 = 50364,
    id_timestamp_begin: u32 = 50365,
    lang_tokens: std.StringHashMap(u32),

    pub fn deinit(self: *WhisperModel) void {
        self.conv1_w.deinit();
        self.conv1_b.deinit();
        self.conv2_w.deinit();
        self.conv2_b.deinit();
        self.enc_pos_emb.deinit();
        for (self.enc_blocks) |*b| b.deinit();
        self.allocator.free(self.enc_blocks);
        self.enc_ln_post.deinit();

        self.tok_emb.deinit();
        self.tok_emb_t.deinit();
        self.dec_pos_emb.deinit();
        for (self.dec_blocks) |*b| b.deinit();
        self.allocator.free(self.dec_blocks);
        self.dec_ln.deinit();

        if (self.tok) |*t| t.deinit();
        var it = self.lang_tokens.keyIterator();
        while (it.next()) |k| self.allocator.free(k.*);
        self.lang_tokens.deinit();
        if (self.enc_block_closure) |*cl| cl.deinit();
        if (self.owns_ctx) freeCtx(self.ctx);
    }

    pub fn buildSinusoids(allocator: std.mem.Allocator, length: usize, channels: usize) !Array {
        const half = channels / 2;
        var buf = try allocator.alloc(f32, length * channels);
        defer allocator.free(buf);
        const log_inc = @log(@as(f64, 10000.0)) / @as(f64, @floatFromInt(@max(1, half - 1)));
        for (0..length) |t| {
            const tf: f64 = @floatFromInt(t);
            for (0..half) |i| {
                const inv_ts = @exp(-log_inc * @as(f64, @floatFromInt(i)));
                const angle = tf * inv_ts;
                buf[t * channels + i] = @floatCast(@sin(angle));
                buf[t * channels + half + i] = @floatCast(@cos(angle));
            }
        }
        return try Array.fromData(allocator, f32, buf, &.{ @intCast(length), @intCast(channels) });
    }

    fn normalizeConvWeight(ctx: EagerContext, w_in: Array) !Array {
        // MLX conv1d expects [C_out, K, C_in]. PyTorch stores [C_out, C_in, K].
        const s = w_in.shape();
        if (w_in.ndim() == 3 and s[1] != 3 and s[2] == 3) {
            return try mlx.ops.transposeAxes(ctx, w_in, &.{ 0, 2, 1 });
        }
        return try mlx.ops.copy(ctx, w_in);
    }

    pub fn load(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8) !WhisperModel {
        const cfg = try parseConfig(allocator, io, model_dir);
        const ctx = gpuCtx(allocator);
        errdefer freeCtx(ctx);
        const qcfg = QuantConfig{ .bits = cfg.quant_bits, .group_size = cfg.quant_group_size, .mode = .affine };

        var idx = try mlx.safetensors_reader.loadOrBuildIndex(allocator, model_dir);
        defer idx.deinit();

        var c1_raw = try idx.loadTensor("encoder.conv1.weight");
        defer c1_raw.deinit();
        var conv1_w = try normalizeConvWeight(ctx, c1_raw);
        errdefer conv1_w.deinit();
        var conv1_b = try idx.loadTensor("encoder.conv1.bias");
        errdefer conv1_b.deinit();

        var c2_raw = try idx.loadTensor("encoder.conv2.weight");
        defer c2_raw.deinit();
        var conv2_w = try normalizeConvWeight(ctx, c2_raw);
        errdefer conv2_w.deinit();
        var conv2_b = try idx.loadTensor("encoder.conv2.bias");
        errdefer conv2_b.deinit();

        const dtype = conv1_w.dtype();

        var pos_f32 = try buildSinusoids(allocator, cfg.n_audio_ctx, cfg.n_audio_state);
        defer pos_f32.deinit();
        var enc_pos_emb = try mlx.ops.astype(ctx, pos_f32, dtype);
        errdefer enc_pos_emb.deinit();

        var enc_blocks = try allocator.alloc(ResidualAttentionBlock, cfg.n_audio_layer);
        var enc_loaded: usize = 0;
        errdefer {
            for (enc_blocks[0..enc_loaded]) |*b| b.deinit();
            allocator.free(enc_blocks);
        }
        for (0..cfg.n_audio_layer) |i| {
            const p = try std.fmt.allocPrint(allocator, "encoder.blocks.{d}", .{i});
            defer allocator.free(p);
            enc_blocks[i] = try ResidualAttentionBlock.load(allocator, ctx, &idx, p, cfg.n_audio_head, false, qcfg);
            enc_loaded += 1;
        }
        var enc_ln_post = try LayerNorm.load(allocator, &idx, "encoder.ln_post");
        errdefer enc_ln_post.deinit();

        var tok_emb = try idx.loadTensor("decoder.token_embedding.weight");
        errdefer tok_emb.deinit();
        var tok_emb_t = try mlx.ops.transposeAxes(ctx, tok_emb, &.{ 1, 0 });
        errdefer tok_emb_t.deinit();
        var dec_pos_emb = try idx.loadTensor("decoder.positional_embedding");
        errdefer dec_pos_emb.deinit();

        var dec_blocks = try allocator.alloc(ResidualAttentionBlock, cfg.n_text_layer);
        var dec_loaded: usize = 0;
        errdefer {
            for (dec_blocks[0..dec_loaded]) |*b| b.deinit();
            allocator.free(dec_blocks);
        }
        for (0..cfg.n_text_layer) |i| {
            const p = try std.fmt.allocPrint(allocator, "decoder.blocks.{d}", .{i});
            defer allocator.free(p);
            dec_blocks[i] = try ResidualAttentionBlock.load(allocator, ctx, &idx, p, cfg.n_text_head, true, qcfg);
            dec_loaded += 1;
        }
        var dec_ln = try LayerNorm.load(allocator, &idx, "decoder.ln");
        errdefer dec_ln.deinit();

        var model = WhisperModel{
            .allocator = allocator,
            .cfg = cfg,
            .ctx = ctx,
            .owns_ctx = true,
            .dtype = dtype,
            .conv1_w = conv1_w,
            .conv1_b = conv1_b,
            .conv2_w = conv2_w,
            .conv2_b = conv2_b,
            .enc_pos_emb = enc_pos_emb,
            .enc_blocks = enc_blocks,
            .enc_ln_post = enc_ln_post,
            .tok_emb = tok_emb,
            .tok_emb_t = tok_emb_t,
            .dec_pos_emb = dec_pos_emb,
            .dec_blocks = dec_blocks,
            .dec_ln = dec_ln,
            .id_sot = cfg.sot_token_id,
            .id_eot = cfg.eos_token_id,
            .lang_tokens = std.StringHashMap(u32).init(allocator),
        };
        errdefer model.deinit();

        // Load tokenizer.json and dynamically resolve Whisper special & language token IDs.
        const tok_path = try std.fs.path.join(allocator, &.{ model_dir, "tokenizer.json" });
        defer allocator.free(tok_path);
        var bpe = tokenizer_mod.BpeTokenizer.init(allocator);
        if (bpe.loadFromFile(io, tok_path)) |_| {
            model.tok = bpe;
            model.resolveSpecialTokens(io, tok_path);
        } else |_| {
            bpe.deinit();
        }
        if (cfg.n_audio_state == cfg.n_audio_head * 64) {
            whisper_enc_stream = ctx.stream.inner;
            if (Closure.init(&encBlockClosureBody, allocator) catch null) |base| {
                defer base.deinit();
                model.enc_block_closure = mlx.compile.compile(base, false) catch null;
            }
        }
        return model;
    }

    fn resolveSpecialTokens(self: *WhisperModel, io: std.Io, tok_path: []const u8) void {
        const bytes = readSmallFile(self.allocator, io, tok_path, 32 * 1024 * 1024) catch return;
        defer self.allocator.free(bytes);
        const parsed = std.json.parseFromSlice(std.json.Value, self.allocator, bytes, .{}) catch return;
        defer parsed.deinit();
        if (parsed.value != .object) return;
        const added = parsed.value.object.get("added_tokens") orelse return;
        if (added != .array) return;
        for (added.array.items) |item| {
            if (item != .object) continue;
            const content_v = item.object.get("content") orelse continue;
            const id_v = item.object.get("id") orelse continue;
            if (content_v != .string or id_v != .integer or id_v.integer < 0) continue;
            const s = content_v.string;
            const id: u32 = @intCast(id_v.integer);
            if (std.mem.eql(u8, s, "<|startoftranscript|>")) {
                self.id_sot = id;
            } else if (std.mem.eql(u8, s, "<|endoftext|>")) {
                self.id_eot = id;
            } else if (std.mem.eql(u8, s, "<|transcribe|>")) {
                self.id_transcribe = id;
            } else if (std.mem.eql(u8, s, "<|translate|>")) {
                self.id_translate = id;
            } else if (std.mem.eql(u8, s, "<|notimestamps|>")) {
                self.id_no_timestamps = id;
            } else if (std.mem.eql(u8, s, "<|0.00|>")) {
                self.id_timestamp_begin = id;
            } else if (s.len >= 6 and s.len <= 8 and std.mem.startsWith(u8, s, "<|") and std.mem.endsWith(u8, s, "|>")) {
                // Language codes such as <|en|>, <|zh|>, <|ja|>, <|yue|>.
                const code = s[2 .. s.len - 2];
                var all_alpha = true;
                for (code) |ch| {
                    if (!std.ascii.isAlphabetic(ch)) {
                        all_alpha = false;
                        break;
                    }
                }
                if (all_alpha and code.len >= 2 and code.len <= 3) {
                    if (!self.lang_tokens.contains(code)) {
                        const dup = self.allocator.dupe(u8, code) catch continue;
                        self.lang_tokens.put(dup, id) catch self.allocator.free(dup);
                    }
                }
            }
        }
    }

    /// Encode log-Mel spectrogram `[1, 3000, n_mels]` into `[1, 1500, d_model]`.
    pub fn encode(self: *const WhisperModel, mel_in: Array) !Array {
        var mel_cast = try mlx.ops.astype(self.ctx, mel_in, self.dtype);
        defer mel_cast.deinit();

        var c1 = try mlx.conv.conv1d(self.ctx, mel_cast, self.conv1_w, 1, 1, 1, 1);
        defer c1.deinit();
        var c1b = try mlx.ops.add(self.ctx, c1, self.conv1_b);
        defer c1b.deinit();
        var g1 = try mlx.activations.gelu(self.ctx, c1b);
        defer g1.deinit();

        var c2 = try mlx.conv.conv1d(self.ctx, g1, self.conv2_w, 2, 1, 1, 1);
        defer c2.deinit();
        var c2b = try mlx.ops.add(self.ctx, c2, self.conv2_b);
        defer c2b.deinit();
        var g2 = try mlx.activations.gelu(self.ctx, c2b);
        defer g2.deinit();

        const seq_len = g2.shape()[1];
        var pos_slice = if (seq_len < self.enc_pos_emb.shape()[0])
            try mlx.ops.slice(self.ctx, self.enc_pos_emb, &.{ 0, 0 }, &.{ seq_len, @intCast(self.cfg.n_audio_state) }, &.{ 1, 1 })
        else
            null;
        defer if (pos_slice) |*ps| ps.deinit();
        const pos_use = pos_slice orelse self.enc_pos_emb;

        var h = try mlx.ops.add(self.ctx, g2, pos_use);
        errdefer h.deinit();

        for (self.enc_blocks) |*blk| {
            const can_compile = self.enc_block_closure != null and
                blk.attn.query.quant == null and
                blk.attn.query.bias != null and
                blk.attn.key.bias == null and
                blk.attn.value.bias != null and
                blk.attn.out.bias != null and
                blk.mlp1.bias != null and
                blk.mlp2.bias != null;
            if (can_compile) {
                const ins = [_]Array{
                    h,
                    blk.attn_ln.weight,
                    blk.attn_ln.bias,
                    blk.attn.query.weight_t.?,
                    blk.attn.query.bias.?,
                    blk.attn.key.weight_t.?,
                    blk.attn.value.weight_t.?,
                    blk.attn.value.bias.?,
                    blk.attn.out.weight_t.?,
                    blk.attn.out.bias.?,
                    blk.mlp_ln.weight,
                    blk.mlp_ln.bias,
                    blk.mlp1.weight_t.?,
                    blk.mlp1.bias.?,
                    blk.mlp2.weight_t.?,
                    blk.mlp2.bias.?,
                };
                if (self.enc_block_closure.?.apply(&ins, self.allocator) catch null) |outs| {
                    defer self.allocator.free(outs);
                    if (outs.len == 1) {
                        h.deinit();
                        h = outs[0];
                        continue;
                    }
                    for (outs) |o| o.deinit();
                }
            }
            const next = try blk.forward(self.ctx, h, false, null, null, null, null);
            h.deinit();
            h = next;
        }
        const out = try self.enc_ln_post.forward(self.ctx, h);
        h.deinit();
        return out;
    }

    pub const DecoderKvCache = struct {
        allocator: std.mem.Allocator,
        self_k: []Array,
        self_v: []Array,
        cross_k: []Array,
        cross_v: []Array,
        offset: usize = 0,

        pub fn init(model: *const WhisperModel, audio_features: Array) !DecoderKvCache {
            const n = model.dec_blocks.len;
            const head_dim: i32 = @intCast(model.cfg.n_text_state / model.cfg.n_text_head);
            const nh: i32 = @intCast(model.cfg.n_text_head);

            var self_k = try model.allocator.alloc(Array, n);
            var self_v = try model.allocator.alloc(Array, n);
            var cross_k = try model.allocator.alloc(Array, n);
            var cross_v = try model.allocator.alloc(Array, n);
            var inited: usize = 0;
            errdefer {
                for (0..inited) |i| {
                    self_k[i].deinit();
                    self_v[i].deinit();
                    cross_k[i].deinit();
                    cross_v[i].deinit();
                }
                model.allocator.free(self_k);
                model.allocator.free(self_v);
                model.allocator.free(cross_k);
                model.allocator.free(cross_v);
            }

            for (0..n) |i| {
                self_k[i] = try Array.zeros(model.allocator, &.{ 1, nh, 0, head_dim }, model.dtype);
                self_v[i] = try Array.zeros(model.allocator, &.{ 1, nh, 0, head_dim }, model.dtype);
                const ckv = try model.dec_blocks[i].cross_attn.?.projectKV(model.ctx, audio_features);
                cross_k[i] = ckv.k;
                cross_v[i] = ckv.v;
                inited += 1;
            }
            return .{
                .allocator = model.allocator,
                .self_k = self_k,
                .self_v = self_v,
                .cross_k = cross_k,
                .cross_v = cross_v,
                .offset = 0,
            };
        }

        pub fn deinit(self: *DecoderKvCache) void {
            for (0..self.self_k.len) |i| {
                self.self_k[i].deinit();
                self.self_v[i].deinit();
                self.cross_k[i].deinit();
                self.cross_v[i].deinit();
            }
            self.allocator.free(self.self_k);
            self.allocator.free(self.self_v);
            self.allocator.free(self.cross_k);
            self.allocator.free(self.cross_v);
        }
    };

    /// Run one decoder forward step (prefill or incremental decode) using KV cache.
    /// Returns logits for the last token `[n_vocab]` in float32.
    pub fn decodeStep(
        self: *const WhisperModel,
        tokens: []const u32,
        cache: *DecoderKvCache,
    ) !Array {
        const t_len: i32 = @intCast(tokens.len);
        const off: i32 = @intCast(cache.offset);

        var ids_arr = try Array.fromData(self.allocator, u32, tokens, &.{t_len});
        defer ids_arr.deinit();
        var emb_2d = try mlx.shape.takeAxis(self.ctx, self.tok_emb, ids_arr, 0);
        defer emb_2d.deinit();
        var pos_slice = try mlx.ops.slice(
            self.ctx,
            self.dec_pos_emb,
            &.{ off, 0 },
            &.{ off + t_len, @intCast(self.cfg.n_text_state) },
            &.{ 1, 1 },
        );
        defer pos_slice.deinit();
        var h_2d = try mlx.ops.add(self.ctx, emb_2d, pos_slice);
        defer h_2d.deinit();
        var h = try mlx.ops.reshape(self.ctx, h_2d, &.{ 1, t_len, @intCast(self.cfg.n_text_state) });
        errdefer h.deinit();

        for (self.dec_blocks, 0..) |*blk, i| {
            const next = try blk.forward(
                self.ctx,
                h,
                true,
                &cache.self_k[i],
                &cache.self_v[i],
                cache.cross_k[i],
                cache.cross_v[i],
            );
            h.deinit();
            h = next;
        }
        cache.offset += tokens.len;

        var normed = try self.dec_ln.forward(self.ctx, h);
        h.deinit();
        defer normed.deinit();

        // Project only the final token position to vocab logits.
        var last_h = try mlx.ops.slice(
            self.ctx,
            normed,
            &.{ 0, t_len - 1, 0 },
            &.{ 1, t_len, @intCast(self.cfg.n_text_state) },
            &.{ 1, 1, 1 },
        );
        defer last_h.deinit();
        var last_2d = try mlx.ops.reshape(self.ctx, last_h, &.{ 1, @intCast(self.cfg.n_text_state) });
        defer last_2d.deinit();

        var logits_2d = try mlx.ops.matmul(self.ctx, last_2d, self.tok_emb_t);
        defer logits_2d.deinit();
        var logits_1d = try mlx.ops.reshape(self.ctx, logits_2d, &.{@intCast(self.cfg.n_vocab)});
        defer logits_1d.deinit();
        return try mlx.ops.astype(self.ctx, logits_1d, .float32);
    }

    /// Transcribe 16 kHz mono float32 samples (handles arbitrary length in 30 s chunks).
    pub fn transcribeSamples(
        self: *WhisperModel,
        allocator: std.mem.Allocator,
        samples_16k: []const f32,
        language: ?[]const u8,
        translate: bool,
    ) ![]u8 {
        if (samples_16k.len == 0) return try allocator.dupe(u8, "");

        var out_text: std.ArrayList(u8) = .empty;
        errdefer out_text.deinit(allocator);

        var chunk_start: usize = 0;
        while (chunk_start < samples_16k.len) {
            const chunk_end = @min(chunk_start + mel_mod.chunk_samples, samples_16k.len);
            const chunk = samples_16k[chunk_start..chunk_end];
            chunk_start = chunk_end;

            const target_frames: usize = if (chunk.len <= 4 * mel_mod.sample_rate)
                768
            else if (chunk.len <= 10 * mel_mod.sample_rate)
                1536
            else
                mel_mod.n_frames;
            var mel = try mel_mod.computeLogMelSpectrogramFrames(allocator, self.ctx, chunk, self.cfg.n_mels, target_frames);
            defer mel.deinit();
            var audio_feats = try self.encode(mel);
            defer audio_feats.deinit();
            try audio_feats.eval();

            var cache = try DecoderKvCache.init(self, audio_feats);
            defer cache.deinit();

            // Build initial SOT prompt: [<|startoftranscript|>, <|lang|>, <|transcribe|translate|>, <|notimestamps|>]
            // When language is null/"auto", run a 1-token SOT step on the live KV cache
            // to auto-detect the spoken language (e.g. <|zh|>, <|en|>, <|ja|>) instead of forcing English.
            var prompt_buf: [4]u32 = undefined;
            var prompt_len: usize = 0;

            const explicit_lang = if (language) |l| (l.len > 0 and !std.ascii.eqlIgnoreCase(l, "auto")) else false;
            if (explicit_lang) {
                prompt_buf[prompt_len] = self.id_sot;
                prompt_len += 1;
                if (self.lang_tokens.get(language.?)) |lid| {
                    prompt_buf[prompt_len] = lid;
                    prompt_len += 1;
                }
            } else if (self.lang_tokens.count() > 0) {
                const sot_only = [_]u32{self.id_sot};
                var lang_logits = try self.decodeStep(&sot_only, &cache);
                defer lang_logits.deinit();
                try lang_logits.eval();
                const lvals = try lang_logits.dataSlice(f32);
                var best_lid: ?u32 = self.lang_tokens.get("en");
                var best_lval: f32 = -std.math.inf(f32);
                var it = self.lang_tokens.valueIterator();
                while (it.next()) |lid_ptr| {
                    const lid = lid_ptr.*;
                    if (lid < lvals.len and lvals[lid] > best_lval) {
                        best_lval = lvals[lid];
                        best_lid = lid;
                    }
                }
                if (best_lid) |lid| {
                    prompt_buf[prompt_len] = lid;
                    prompt_len += 1;
                }
            } else {
                prompt_buf[prompt_len] = self.id_sot;
                prompt_len += 1;
            }
            prompt_buf[prompt_len] = if (translate) self.id_translate else self.id_transcribe;
            prompt_len += 1;
            prompt_buf[prompt_len] = self.id_no_timestamps;
            prompt_len += 1;

            var generated: std.ArrayList(u32) = .empty;
            defer generated.deinit(allocator);

            const max_gen: usize = @min(@as(usize, 224), self.cfg.n_text_ctx -| prompt_len);
            var step_tokens: []const u32 = prompt_buf[0..prompt_len];
            var next_tok_buf: [1]u32 = .{0};
            var repeat_streak: usize = 0;
            var prev_tok: u32 = std.math.maxInt(u32);

            for (0..max_gen) |_| {
                var logits = try self.decodeStep(step_tokens, &cache);
                defer logits.deinit();
                try logits.eval();
                const vals = try logits.dataSlice(f32);

                // Argmax while suppressing non-EOT control / timestamp tokens.
                var best_id: u32 = self.id_eot;
                var best_val: f32 = -std.math.inf(f32);
                const limit = @min(vals.len, self.cfg.n_vocab);
                for (0..limit) |vid| {
                    const u_id: u32 = @intCast(vid);
                    if (u_id >= self.id_sot and u_id != self.id_eot) continue;
                    const v = vals[vid];
                    if (v > best_val) {
                        best_val = v;
                        best_id = u_id;
                    }
                }
                if (best_id == self.id_eot) break;

                if (best_id == prev_tok) {
                    repeat_streak += 1;
                    if (repeat_streak >= 8) break;
                } else {
                    repeat_streak = 0;
                    prev_tok = best_id;
                }

                try generated.append(allocator, best_id);
                if (detectNgramLoop(generated.items)) |trimmed_len| {
                    generated.shrinkRetainingCapacity(trimmed_len);
                    break;
                }
                next_tok_buf[0] = best_id;
                step_tokens = &next_tok_buf;
            }

            if (generated.items.len > 0) {
                if (self.tok) |*t| {
                    const strat = t.asStrategy();
                    const decoded = try strat.decode(generated.items, allocator);
                    defer allocator.free(decoded);
                    const trimmed = std.mem.trim(u8, decoded, " \t\r\n");
                    if (trimmed.len > 0) {
                        if (out_text.items.len > 0) try out_text.append(allocator, ' ');
                        try out_text.appendSlice(allocator, trimmed);
                    }
                }
            }
        }
        return out_text.toOwnedSlice(allocator);
    }
};

/// Detect a phrase-level hallucination loop where an n-gram (`2 <= n <= 16`)
/// repeats 3 consecutive times at the tail of `tokens`. Returns the trimmed
/// length keeping only the first occurrence, or `null` if no loop is present.
fn detectNgramLoop(tokens: []const u32) ?usize {
    const len = tokens.len;
    const max_n = @min(@as(usize, 16), len / 3);
    var n: usize = 2;
    while (n <= max_n) : (n += 1) {
        const a = tokens[len - 3 * n .. len - 2 * n];
        const b = tokens[len - 2 * n .. len - n];
        const c = tokens[len - n .. len];
        if (std.mem.eql(u32, a, b) and std.mem.eql(u32, b, c)) {
            return len - 2 * n;
        }
    }
    return null;
}

fn readSmallFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8, max_bytes: usize) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(max_bytes));
}

fn jsonUsize(obj: std.json.ObjectMap, key: []const u8, fallback: usize) usize {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .integer => |i| if (i > 0) @intCast(i) else fallback,
        else => fallback,
    };
}

fn parseConfig(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8) !WhisperConfig {
    const cfg_path = try std.fs.path.join(allocator, &.{ model_dir, "config.json" });
    defer allocator.free(cfg_path);
    const bytes = try readSmallFile(allocator, io, cfg_path, 1024 * 1024);
    defer allocator.free(bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidWhisperConfig;
    const obj = parsed.value.object;

    var cfg = WhisperConfig{};
    cfg.n_mels = jsonUsize(obj, "num_mel_bins", jsonUsize(obj, "n_mels", cfg.n_mels));
    cfg.n_audio_ctx = jsonUsize(obj, "max_source_positions", jsonUsize(obj, "n_audio_ctx", cfg.n_audio_ctx));
    cfg.n_audio_state = jsonUsize(obj, "d_model", jsonUsize(obj, "n_audio_state", cfg.n_audio_state));
    cfg.n_audio_head = jsonUsize(obj, "encoder_attention_heads", jsonUsize(obj, "n_audio_head", cfg.n_audio_head));
    cfg.n_audio_layer = jsonUsize(obj, "encoder_layers", jsonUsize(obj, "n_audio_layer", cfg.n_audio_layer));
    cfg.n_vocab = jsonUsize(obj, "vocab_size", jsonUsize(obj, "n_vocab", cfg.n_vocab));
    cfg.n_text_ctx = jsonUsize(obj, "max_target_positions", jsonUsize(obj, "n_text_ctx", cfg.n_text_ctx));
    cfg.n_text_state = jsonUsize(obj, "d_model", jsonUsize(obj, "n_text_state", cfg.n_text_state));
    cfg.n_text_head = jsonUsize(obj, "decoder_attention_heads", jsonUsize(obj, "n_text_head", cfg.n_text_head));
    cfg.n_text_layer = jsonUsize(obj, "decoder_layers", jsonUsize(obj, "n_text_layer", cfg.n_text_layer));
    cfg.eos_token_id = @intCast(jsonUsize(obj, "eos_token_id", cfg.eos_token_id));
    cfg.sot_token_id = @intCast(jsonUsize(obj, "decoder_start_token_id", cfg.sot_token_id));

    if (obj.get("quantization")) |qv| {
        if (qv == .object) {
            cfg.quant_bits = @intCast(jsonUsize(qv.object, "bits", cfg.quant_bits));
            cfg.quant_group_size = @intCast(jsonUsize(qv.object, "group_size", cfg.quant_group_size));
        }
    }
    return cfg;
}

// ------------------------------------------------------------------
// Global lazy-loaded resident model cache (0ms warm startup)
// ------------------------------------------------------------------

var whisper_mu: pthread.pthread_mutex_t = pthread.PTHREAD_MUTEX_INITIALIZER;
var cached_model: ?WhisperModel = null;
var cached_dir_buf: [512]u8 = undefined;
var cached_dir_len: usize = 0;

/// Transcribe raw 16 kHz mono float32 audio using the resident native `mlx-c`
/// Whisper model at `model_dir`.
pub fn transcribeSamplesCached(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    samples_16k: []const f32,
    language: ?[]const u8,
    translate: bool,
) ![]u8 {
    _ = pthread.pthread_mutex_lock(&whisper_mu);
    defer _ = pthread.pthread_mutex_unlock(&whisper_mu);
    gpu_lock.lock();
    defer gpu_lock.unlock();

    const same_dir = cached_model != null and
        cached_dir_len == model_dir.len and
        std.mem.eql(u8, cached_dir_buf[0..cached_dir_len], model_dir);
    if (!same_dir) {
        if (cached_model) |*old| old.deinit();
        cached_model = null;
        cached_dir_len = 0;
        cached_model = try WhisperModel.load(std.heap.c_allocator, io, model_dir);
        if (model_dir.len <= cached_dir_buf.len) {
            @memcpy(cached_dir_buf[0..model_dir.len], model_dir);
            cached_dir_len = model_dir.len;
        }
    }
    const text = cached_model.?.transcribeSamples(allocator, samples_16k, language, translate) catch |err| blk: {
        _ = mlx.c.c.mlx_clear_cache();
        break :blk cached_model.?.transcribeSamples(allocator, samples_16k, language, translate) catch return err;
    };
    _ = mlx.c.c.mlx_clear_cache();
    return text;
}

// ------------------------------------------------------------------
// Deterministic synthetic-weight unit tests (toy Whisper)
// ------------------------------------------------------------------

fn makeToyFull(allocator: std.mem.Allocator, ctx: EagerContext, shape: []const i32, val: f32) !Array {
    var sc = try Array.scalar(allocator, f32, val);
    defer sc.deinit();
    return try mlx.ops.full(ctx, shape, sc, .float32);
}

fn makeToyLinear(allocator: std.mem.Allocator, ctx: EagerContext, in_dim: i32, out_dim: i32, scale: f32) !Linear {
    var w_raw = try makeToyFull(allocator, ctx, &.{ in_dim, out_dim }, scale);
    errdefer w_raw.deinit();
    const b = try Array.zeros(allocator, &.{out_dim}, .float32);
    return .{ .weight_t = w_raw, .bias = b };
}

fn makeToyLn(allocator: std.mem.Allocator, dim: i32) !LayerNorm {
    var w = try Array.ones(allocator, &.{dim}, .float32);
    errdefer w.deinit();
    const b = try Array.zeros(allocator, &.{dim}, .float32);
    return .{ .weight = w, .bias = b };
}

fn makeToyAttn(allocator: std.mem.Allocator, ctx: EagerContext, dim: i32, n_head: usize) !MultiHeadAttention {
    var q = try makeToyLinear(allocator, ctx, dim, dim, 0.02);
    errdefer q.deinit();
    var k = try makeToyLinear(allocator, ctx, dim, dim, 0.03);
    errdefer k.deinit();
    var v = try makeToyLinear(allocator, ctx, dim, dim, 0.01);
    errdefer v.deinit();
    const o = try makeToyLinear(allocator, ctx, dim, dim, 0.02);
    return .{ .query = q, .key = k, .value = v, .out = o, .n_head = n_head };
}

fn makeToyBlock(allocator: std.mem.Allocator, ctx: EagerContext, dim: i32, n_head: usize, has_cross: bool) !ResidualAttentionBlock {
    var attn = try makeToyAttn(allocator, ctx, dim, n_head);
    errdefer attn.deinit();
    var attn_ln = try makeToyLn(allocator, dim);
    errdefer attn_ln.deinit();
    var ca: ?MultiHeadAttention = if (has_cross) try makeToyAttn(allocator, ctx, dim, n_head) else null;
    errdefer if (ca) |*x| x.deinit();
    var caln: ?LayerNorm = if (has_cross) try makeToyLn(allocator, dim) else null;
    errdefer if (caln) |*x| x.deinit();
    var mlp1 = try makeToyLinear(allocator, ctx, dim, dim * 4, 0.01);
    errdefer mlp1.deinit();
    var mlp2 = try makeToyLinear(allocator, ctx, dim * 4, dim, 0.01);
    errdefer mlp2.deinit();
    const mlp_ln = try makeToyLn(allocator, dim);
    return .{
        .attn = attn,
        .attn_ln = attn_ln,
        .cross_attn = ca,
        .cross_attn_ln = caln,
        .mlp1 = mlp1,
        .mlp2 = mlp2,
        .mlp_ln = mlp_ln,
    };
}

test "WhisperModel encode and incremental KV-cache decode match full-sequence decode" {
    const allocator = std.testing.allocator;
    const ctx = EagerContext.init(allocator);
    const cfg = WhisperConfig{
        .n_mels = 16,
        .n_audio_ctx = 16,
        .n_audio_state = 16,
        .n_audio_head = 2,
        .n_audio_layer = 1,
        .n_vocab = 32,
        .n_text_ctx = 16,
        .n_text_state = 16,
        .n_text_head = 2,
        .n_text_layer = 1,
    };

    var enc_blocks = try allocator.alloc(ResidualAttentionBlock, 1);
    enc_blocks[0] = try makeToyBlock(allocator, ctx, 16, 2, false);
    var dec_blocks = try allocator.alloc(ResidualAttentionBlock, 1);
    dec_blocks[0] = try makeToyBlock(allocator, ctx, 16, 2, true);

    // Distinct token embeddings so different positions produce distinct activations.
    var tok_vals: [32 * 16]f32 = undefined;
    for (0..32) |v| {
        for (0..16) |d| {
            tok_vals[v * 16 + d] = @as(f32, @floatFromInt((v + 1) * (d + 1))) * 0.002;
        }
    }
    const tok_emb = try Array.fromData(allocator, f32, &tok_vals, &.{ 32, 16 });
    const tok_emb_t = try mlx.ops.transposeAxes(ctx, tok_emb, &.{ 1, 0 });

    var model = WhisperModel{
        .allocator = allocator,
        .cfg = cfg,
        .ctx = ctx,
        .dtype = .float32,
        .conv1_w = try makeToyFull(allocator, ctx, &.{ 16, 3, 16 }, 0.02),
        .conv1_b = try Array.zeros(allocator, &.{16}, .float32),
        .conv2_w = try makeToyFull(allocator, ctx, &.{ 16, 3, 16 }, 0.02),
        .conv2_b = try Array.zeros(allocator, &.{16}, .float32),
        .enc_pos_emb = try WhisperModel.buildSinusoids(allocator, 16, 16),
        .enc_blocks = enc_blocks,
        .enc_ln_post = try makeToyLn(allocator, 16),
        .tok_emb = tok_emb,
        .tok_emb_t = tok_emb_t,
        .dec_pos_emb = try WhisperModel.buildSinusoids(allocator, 16, 16),
        .dec_blocks = dec_blocks,
        .dec_ln = try makeToyLn(allocator, 16),
        .lang_tokens = std.StringHashMap(u32).init(allocator),
    };
    defer model.deinit();

    // [1, 32, 16] mel -> stride-2 conv2 -> [1, 16, 16] audio features.
    var mel = try makeToyFull(allocator, ctx, &.{ 1, 32, 16 }, 0.1);
    defer mel.deinit();
    var enc = try model.encode(mel);
    defer enc.deinit();
    try enc.eval();
    try std.testing.expectEqual(@as(i32, 16), enc.shape()[1]);
    try std.testing.expectEqual(@as(i32, 16), enc.shape()[2]);

    // Full-sequence decode of [1, 2, 3] vs incremental decode [1, 2] then [3].
    var cache_full = try WhisperModel.DecoderKvCache.init(&model, enc);
    defer cache_full.deinit();
    var logits_full = try model.decodeStep(&.{ 1, 2, 3 }, &cache_full);
    defer logits_full.deinit();
    try logits_full.eval();

    var cache_inc = try WhisperModel.DecoderKvCache.init(&model, enc);
    defer cache_inc.deinit();
    var l0 = try model.decodeStep(&.{ 1, 2 }, &cache_inc);
    l0.deinit();
    var logits_inc = try model.decodeStep(&.{3}, &cache_inc);
    defer logits_inc.deinit();
    try logits_inc.eval();

    const a = try logits_full.dataSlice(f32);
    const b = try logits_inc.dataSlice(f32);
    for (a, b) |va, vb| {
        try std.testing.expectApproxEqAbs(va, vb, 1e-4);
    }
}

test "detectNgramLoop breaks 3x phrase repetition and trims hallucinated copies" {
    try std.testing.expectEqual(@as(?usize, null), detectNgramLoop(&.{ 1, 2, 3, 4, 2, 3, 4 }));
    try std.testing.expectEqual(@as(?usize, 4), detectNgramLoop(&.{ 10, 2, 3, 4, 2, 3, 4, 2, 3, 4 }));
    try std.testing.expectEqual(@as(?usize, 2), detectNgramLoop(&.{ 5, 6, 5, 6, 5, 6 }));
}
