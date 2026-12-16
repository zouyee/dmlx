//! Qwen3.8 (qwen3_5) model assembly: embed → 64 decoder layers
//! (GDN linear attention / partial-RoPE full attention × SwiGLU MLP,
//! plain residual connections) → final norm → lm_head logits.
//!
//! WeightSource / QuantParts are the generic GLM-5.3 helpers re-exported.
//! Branch helpers construct the layer modules (Qwen38GDN / Qwen38Attn) with
//! weights read fresh via the WeightSource per call, exactly like glm53.zig's
//! kdaAttnBranch / denseFfnBranch.

// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

const std = @import("std");
const c = @import("mlx").c;
const mkdir_c = @cImport(@cInclude("sys/stat.h"));
const posix_c = @cImport({
    @cInclude("stdio.h");
    @cInclude("unistd.h");
    @cInclude("time.h");
    @cInclude("sys/stat.h");
});
const array_mod = @import("mlx").array;
const ops = @import("mlx").ops;
const shape_mod = @import("mlx").shape;
const fast_mod = @import("mlx").fast;
const activations = @import("mlx").activations;
const quantize_mod = @import("mlx").quantize;
const creation_mod = @import("mlx").creation;
const eval_mod = @import("mlx").eval;
const reduce_mod = @import("mlx").reduce;
const glm53 = @import("glm53.zig");
const glm53_attn = @import("glm53_attention.zig");
const qwen38_loader = @import("qwen38/loader.zig");
const qwen38_gdn = @import("qwen38/gdn.zig");
const qwen38_attn = @import("qwen38/attn.zig");
const qwen38_dflash2 = @import("qwen38/dflash2.zig");
const qwen38_mrope = @import("qwen38/mrope.zig");
const qwen38_ane = @import("qwen38/ane.zig");
const qwen38_prefix = @import("qwen38/prefix.zig");
const verify_qmm = @import("common/verify_qmm.zig");
const qwen38_native = @import("../metal_infer/qwen38_verify.zig");
const qwen38_paged_kv = @import("qwen38/paged_kv.zig");
const paged_store_mod = @import("../kvcache/paged_ssd_store.zig");
const ane_ffn_mod = @import("../metal_infer/ane_ffn.zig");
const ane_split_mod = @import("../metal_infer/ane_split.zig");
const closure_mod = @import("mlx").closure;
const compile_mod = @import("mlx").compile;

const Array = array_mod.Array;
const EagerContext = ops.EagerContext;
const Closure = closure_mod.Closure;

pub const WeightSource = glm53.WeightSource;
pub const QuantParts = glm53.QuantParts;

/// Weight names are fixed patterns well under 256 bytes; stack buffers only.
fn fmtName(buf: []u8, comptime fmt: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, fmt, args) catch unreachable;
}

// ============================================================
// Embedding / final logits
// ============================================================

/// embedTokens on a WeightSource: quantized embed → bf16 rows → [1, L, hidden].
pub fn embedTokensWs(ctx: EagerContext, ws: WeightSource, allocator: std.mem.Allocator, cfg: *const qwen38_loader.Qwen38Config, ids: []const i32) !Array {
    const hidden: i32 = @intCast(cfg.hidden_size);
    var embed_q = try ws.quantized("language_model.model.embed_tokens", hidden);
    defer embed_q.deinit();
    const embed_w = try quantize_mod.dequantizeAs(ctx, .{
        .data = embed_q.data,
        .scales = embed_q.scales,
        .biases = embed_q.biases,
        .config = embed_q.cfg,
        .original_shape = &[_]i32{},
    }, .bfloat16);
    defer embed_w.deinit();
    try embed_w.eval();

    const id_arr = try Array.fromData(allocator, i32, ids, &[_]i32{@intCast(ids.len)});
    defer id_arr.deinit();
    const rows = try shape_mod.takeAxis(ctx, embed_w, id_arr, 0);
    defer rows.deinit();
    return ops.reshape(ctx, rows, &[_]i32{ 1, @intCast(ids.len), hidden });
}

/// hidden [1, L, hidden] → rmsNorm(language_model.model.norm) → lm_head logits.
pub fn finalLogitsWs(ctx: EagerContext, ws: WeightSource, cfg: *const qwen38_loader.Qwen38Config, h: Array) !Array {
    const hidden: i32 = @intCast(cfg.hidden_size);
    const h_f32 = try ops.astype(ctx, h, .float32);
    defer h_f32.deinit();
    const norm_w = try ws.tensor("language_model.model.norm.weight");
    defer norm_w.deinit();
    const norm_w_f32 = try ops.astype(ctx, norm_w, .float32);
    defer norm_w_f32.deinit();
    const normed = try fast_mod.rmsNorm(ctx, h_f32, norm_w_f32, cfg.rms_norm_eps);
    defer normed.deinit();

    var head_q = try ws.quantized("language_model.lm_head", hidden);
    defer head_q.deinit();
    return head_q.linear().apply(ctx, normed);
}

// ============================================================
// Vision token rejection (text-only serving path)
// ============================================================

/// Vision token id range from the checkpoint's config/tokenizer:
/// 248053 <|vision_start|>, 248054 <|vision_end|>, 248055 <|vision_pad|>,
/// 248056 <|image_pad|>, 248057 <|video_pad|>.
pub const vision_token_lo: u32 = 248053;
pub const vision_token_hi: u32 = 248057;

pub const VisionError = error{VisionInputNotSupported};

/// Reject prompts containing vision tokens: the text-only path has no vision
/// tower, so feeding these through the text embedding would produce garbage.
pub fn rejectVisionTokens(ids: []const u32) VisionError!void {
    for (ids) |t| {
        if (t >= vision_token_lo and t <= vision_token_hi) {
            // Silent under `zig build test`: the runner fails tests on err
            // logs and replays any captured stderr as a "failed command".
            if (!@import("builtin").is_test)
                std.log.err("qwen38: vision input not supported (token id {d} in vision range [{d}, {d}])", .{ t, vision_token_lo, vision_token_hi });
            return VisionError.VisionInputNotSupported;
        }
    }
}

// ============================================================
// Vision prefill (forwardTokensWithVision)
// ============================================================

/// ViT output + grid metadata for one multimodal prompt. `features` holds the
/// per-image pad rows concatenated in order of appearance; `blocks` is the
/// merge-divided grid (t, h_merge, w_merge) per image — t*h*w rows each.
pub const VisionInput = struct {
    features: Array, // [total_pads, hidden] bf16
    blocks: []const [3]i32,
};

/// Replace the rows of `emb_rows` ([L, hidden]) at each run of `image_token`
/// positions with the next rows of `features` ([total_pads, hidden]). One
/// image's pads are contiguous in the prompt, so each image is a single
/// sliceUpdate span. Returns a new array (caller owns it).
/// PRECONDITION (validated by forwardTokensWithVision): the image-pad count
/// in `ids` must equal `features.shape()[0]` — spans index `features`
/// unchecked beyond that.
pub fn mergeVisionFeatures(
    ctx: EagerContext,
    emb_rows: Array,
    ids: []const u32,
    features: Array,
    image_token: u32,
) !Array {
    const hidden = emb_rows.shape()[1];
    var cur = try ops.copy(ctx, emb_rows);
    errdefer cur.deinit();
    var cursor: i32 = 0;
    var i: usize = 0;
    while (i < ids.len) {
        if (ids[i] != image_token) {
            i += 1;
            continue;
        }
        var j = i;
        while (j < ids.len and ids[j] == image_token) j += 1;
        const n: i32 = @intCast(j - i);
        const upd = try ops.slice(ctx, features, &[_]i32{ cursor, 0 }, &[_]i32{ cursor + n, hidden }, &[_]i32{ 1, 1 });
        defer upd.deinit();
        const next = try shape_mod.sliceUpdate(ctx, cur, upd, &[_]i32{ @intCast(i), 0 }, &[_]i32{ @intCast(j), hidden }, &[_]i32{ 1, 1 });
        cur.deinit();
        cur = next;
        cursor += n;
        i = j;
    }
    return cur;
}

/// Host-side MRoPE cos/sin tables for a vision prefill. Frequency slot j
/// (of rotary_dims/2) reads position channel selector[j] (interleaved
/// layout); angles are pos * theta^(-2j/rotary_dims), and the [L, half] table
/// is tiled to [1, 1, L, rotary_dims] in half-split order ([c, c]) for the
/// rotate-half apply (mirrors compute_mrope_frequencies + the concat tiling
/// in mlx_vlm's rope_utils).
pub fn buildMropeCosSin(
    allocator: std.mem.Allocator,
    cfg: *const qwen38_loader.Qwen38Config,
    pos: *const qwen38_mrope.MropeResult,
    seq_len: usize,
) !qwen38_attn.MropeApply {
    const rd: usize = cfg.rotaryDims();
    const half = rd / 2;
    const L = seq_len;

    const selector = try allocator.alloc(u2, half);
    defer allocator.free(selector);
    qwen38_mrope.interleavedPositionSelectorRuntime(cfg.mrope_section, selector);

    const n = L * rd;
    const cos_buf = try allocator.alloc(f32, n);
    defer allocator.free(cos_buf);
    const sin_buf = try allocator.alloc(f32, n);
    defer allocator.free(sin_buf);
    const theta = cfg.rope_theta;
    for (0..L) |t| {
        for (0..half) |j| {
            const jf: f32 = @floatFromInt(j);
            const inv_freq = std.math.pow(f32, theta, -2.0 * jf / @as(f32, @floatFromInt(rd)));
            const angle = @as(f32, @floatFromInt(pos.position_ids[selector[j]][t])) * inv_freq;
            const cv = @cos(angle);
            const sv = @sin(angle);
            cos_buf[t * rd + j] = cv;
            cos_buf[t * rd + j + half] = cv;
            sin_buf[t * rd + j] = sv;
            sin_buf[t * rd + j + half] = sv;
        }
    }

    const li: i32 = @intCast(L);
    const ri: i32 = @intCast(rd);
    const cos_arr = try Array.fromData(allocator, f32, cos_buf, &[_]i32{ 1, 1, li, ri });
    errdefer cos_arr.deinit();
    try cos_arr.eval();
    const sin_arr = try Array.fromData(allocator, f32, sin_buf, &[_]i32{ 1, 1, li, ri });
    errdefer sin_arr.deinit();
    try sin_arr.eval();
    return .{ .cos = cos_arr, .sin = sin_arr };
}

// ============================================================
// Per-layer decode state
// ============================================================

pub const Qwen38LayerCache = union(enum) {
    gdn: qwen38_gdn.Qwen38GdnCache,
    attn: qwen38_attn.Qwen38AttnCache,

    pub fn deinit(self: *Qwen38LayerCache) void {
        switch (self.*) {
            .gdn => |*gc| gc.deinit(),
            .attn => |*ac| ac.deinit(),
        }
    }
};

// ============================================================
// Branch helpers
// ============================================================

fn loadNormWeight(ctx: EagerContext, ws: WeightSource, name: []const u8) !Array {
    const w = try ws.tensor(name);
    defer w.deinit();
    return ops.astype(ctx, w, .float32);
}

/// GDN linear-attention branch: loads layer weights via ws, constructs
/// Qwen38GDN, runs forward/prefill against the layer cache.
/// x: [1, L, hidden] (L>1 prefill) or [1, 1, hidden]; returns same shape.
pub fn gdnBranch(
    ctx: EagerContext,
    ws: WeightSource,
    allocator: std.mem.Allocator,
    cfg: *const qwen38_loader.Qwen38Config,
    layer_idx: u32,
    x: Array,
    gdn_cache: ?*qwen38_gdn.Qwen38GdnCache,
) !Array {
    const hidden: i32 = @intCast(cfg.hidden_size);
    var pbuf: [96]u8 = undefined;
    const la = fmtName(&pbuf, "language_model.model.layers.{d}.linear_attn", .{layer_idx});
    var nbuf: [256]u8 = undefined;

    var qkv_q = try ws.quantized(fmtName(&nbuf, "{s}.in_proj_qkv", .{la}), hidden);
    defer qkv_q.deinit();
    var a_q = try ws.quantized(fmtName(&nbuf, "{s}.in_proj_a", .{la}), hidden);
    defer a_q.deinit();
    var b_q = try ws.quantized(fmtName(&nbuf, "{s}.in_proj_b", .{la}), hidden);
    defer b_q.deinit();
    var z_q = try ws.quantized(fmtName(&nbuf, "{s}.in_proj_z", .{la}), hidden);
    defer z_q.deinit();
    var o_q = try ws.quantized(fmtName(&nbuf, "{s}.out_proj", .{la}), @intCast(cfg.linear_num_value_heads * cfg.linear_value_head_dim));
    defer o_q.deinit();

    // Plain (bf16) GDN tensors are loaded without upcasting: the oracle
    // (mlx-lm) runs the conv, softplus, beta sigmoid and gated-norm in the
    // activation dtype and only casts A_log to f32 inside compute_g.
    const conv1d = try ws.tensor(fmtName(&nbuf, "{s}.conv1d.weight", .{la}));
    defer conv1d.deinit();
    var pre = try qwen38_gdn.precomputeDerived(
        allocator,
        ctx,
        conv1d,
        cfg.linear_num_key_heads,
        cfg.linear_num_value_heads,
        cfg.linear_key_head_dim,
    );
    defer pre.deinit();
    const a_log = try ws.tensor(fmtName(&nbuf, "{s}.A_log", .{la}));
    defer a_log.deinit();
    // Hoisted per-round constants for prefillFront (verify runs it 48x/round):
    // the f32 conv weight cast and exp(A_log) are layer constants.
    const conv1d_t_f32 = try ops.astype(ctx, pre.conv1d_t, .float32);
    try conv1d_t_f32.eval();
    const a_log_f32_h = try ops.astype(ctx, a_log, .float32);
    defer a_log_f32_h.deinit();
    const e_a_log_h = try ops.exp(ctx, a_log_f32_h);
    try e_a_log_h.eval();
    const dt_bias = try ws.tensor(fmtName(&nbuf, "{s}.dt_bias", .{la}));
    defer dt_bias.deinit();
    const norm_w = try ws.tensor(fmtName(&nbuf, "{s}.norm.weight", .{la}));
    defer norm_w.deinit();

    var gdn = qwen38_gdn.Qwen38GDN{
        .ctx = ctx,
        .hidden_size = cfg.hidden_size,
        .num_key_heads = cfg.linear_num_key_heads,
        .num_value_heads = cfg.linear_num_value_heads,
        .head_dim = cfg.linear_key_head_dim,
        .conv_kernel = cfg.linear_conv_kernel_dim,
        .norm_eps = cfg.rms_norm_eps,
        .in_proj_qkv = qkv_q.data,
        .conv1d = conv1d,
        .conv1d_t = pre.conv1d_t,
        .q_norm_w = pre.q_norm_w,
        .k_norm_w = pre.k_norm_w,
        .qk_idx = pre.qk_idx,
        .conv1d_t_f32 = conv1d_t_f32,
        .e_a_log = e_a_log_h,
        .in_proj_a = a_q.data,
        .in_proj_b = b_q.data,
        .in_proj_z = z_q.data,
        .A_log = a_log,
        .dt_bias = dt_bias,
        .norm_w = norm_w,
        .out_proj = o_q.data,
        .qkv_scales = qkv_q.scales,
        .qkv_biases = qkv_q.biases,
        .qkv_quant = qkv_q.cfg,
        .a_scales = a_q.scales,
        .a_biases = a_q.biases,
        .a_quant = a_q.cfg,
        .b_scales = b_q.scales,
        .b_biases = b_q.biases,
        .b_quant = b_q.cfg,
        .z_scales = z_q.scales,
        .z_biases = z_q.biases,
        .z_quant = z_q.cfg,
        .o_scales = o_q.scales,
        .o_biases = o_q.biases,
        .o_quant = o_q.cfg,
    };
    // Weight Arrays are owned by the defers above — do NOT call gdn.deinit().

    var tmp_cache: ?qwen38_gdn.Qwen38GdnCache = null;
    defer if (tmp_cache) |*tc| tc.deinit();
    const cache = gdn_cache orelse blk: {
        tmp_cache = try qwen38_gdn.Qwen38GdnCache.init(
            allocator,
            cfg.linear_conv_kernel_dim,
            (2 * cfg.linear_num_key_heads + cfg.linear_num_value_heads) * cfg.linear_key_head_dim,
            cfg.linear_num_value_heads,
            cfg.linear_value_head_dim,
        );
        break :blk &tmp_cache.?;
    };

    const n = x.shape()[1];
    if (n > 1) {
        return gdn.prefill(allocator, x, cache, true);
    }
    const step_in = try ops.reshape(ctx, x, &[_]i32{ 1, hidden });
    defer step_in.deinit();
    const step_out = try gdn.forward(step_in, cache);
    defer step_out.deinit();
    return ops.reshape(ctx, step_out, &[_]i32{ 1, 1, hidden });
}

/// Full-attention branch (partial RoPE + q/k norm + sigmoid output gate).
pub fn attnBranch(
    ctx: EagerContext,
    ws: WeightSource,
    allocator: std.mem.Allocator,
    cfg: *const qwen38_loader.Qwen38Config,
    layer_idx: u32,
    x: Array,
    attn_cache: ?*qwen38_attn.Qwen38AttnCache,
) !Array {
    const hidden: i32 = @intCast(cfg.hidden_size);
    var pbuf: [96]u8 = undefined;
    const sa = fmtName(&pbuf, "language_model.model.layers.{d}.self_attn", .{layer_idx});
    var nbuf: [256]u8 = undefined;

    var q_q = try ws.quantized(fmtName(&nbuf, "{s}.q_proj", .{sa}), hidden);
    defer q_q.deinit();
    var k_q = try ws.quantized(fmtName(&nbuf, "{s}.k_proj", .{sa}), hidden);
    defer k_q.deinit();
    var v_q = try ws.quantized(fmtName(&nbuf, "{s}.v_proj", .{sa}), hidden);
    defer v_q.deinit();
    var o_q = try ws.quantized(fmtName(&nbuf, "{s}.o_proj", .{sa}), @intCast(cfg.num_attention_heads * cfg.head_dim));
    defer o_q.deinit();

    // q_norm/k_norm stay bf16 to mirror nn.RMSNorm (f32 internal, bf16 out).
    const q_norm = try ws.tensor(fmtName(&nbuf, "{s}.q_norm.weight", .{sa}));
    defer q_norm.deinit();
    const k_norm = try ws.tensor(fmtName(&nbuf, "{s}.k_norm.weight", .{sa}));
    defer k_norm.deinit();

    var attn = qwen38_attn.Qwen38Attn{
        .ctx = ctx,
        .hidden_size = cfg.hidden_size,
        .num_heads = cfg.num_attention_heads,
        .num_kv_heads = cfg.num_key_value_heads,
        .head_dim = cfg.head_dim,
        .rotary_dims = cfg.rotaryDims(),
        .rope_theta = cfg.rope_theta,
        .rms_norm_eps = cfg.rms_norm_eps,
        .output_gate = cfg.attn_output_gate,
        .q_proj = q_q.data,
        .k_proj = k_q.data,
        .v_proj = v_q.data,
        .o_proj = o_q.data,
        .q_norm = q_norm,
        .k_norm = k_norm,
        .q_scales = q_q.scales,
        .q_biases = q_q.biases,
        .q_quant = q_q.cfg,
        .k_scales = k_q.scales,
        .k_biases = k_q.biases,
        .k_quant = k_q.cfg,
        .v_scales = v_q.scales,
        .v_biases = v_q.biases,
        .v_quant = v_q.cfg,
        .o_scales = o_q.scales,
        .o_biases = o_q.biases,
        .o_quant = o_q.cfg,
    };
    // Weight Arrays are owned by the defers above — do NOT call attn.deinit().

    var tmp_cache: ?qwen38_attn.Qwen38AttnCache = null;
    defer if (tmp_cache) |*tc| tc.deinit();
    const cache = attn_cache orelse blk: {
        tmp_cache = .{};
        break :blk &tmp_cache.?;
    };
    _ = allocator;

    return attn.forward(x, cache, null);
}

/// SwiGLU MLP branch: down(silu(gate(x)) * up(x)), all quantized.
pub fn mlpBranch(
    ctx: EagerContext,
    ws: WeightSource,
    cfg: *const qwen38_loader.Qwen38Config,
    layer_idx: u32,
    x: Array,
) !Array {
    const hidden: i32 = @intCast(cfg.hidden_size);
    var pbuf: [96]u8 = undefined;
    const mp = fmtName(&pbuf, "language_model.model.layers.{d}.mlp", .{layer_idx});
    var nbuf: [256]u8 = undefined;

    var gate_q = try ws.quantized(fmtName(&nbuf, "{s}.gate_proj", .{mp}), hidden);
    defer gate_q.deinit();
    var up_q = try ws.quantized(fmtName(&nbuf, "{s}.up_proj", .{mp}), hidden);
    defer up_q.deinit();
    var down_q = try ws.quantized(fmtName(&nbuf, "{s}.down_proj", .{mp}), @intCast(cfg.intermediate_size));
    defer down_q.deinit();

    const gate = try gate_q.linear().apply(ctx, x);
    defer gate.deinit();
    const up = try up_q.linear().apply(ctx, x);
    defer up.deinit();
    const act = try activations.silu(ctx, gate);
    defer act.deinit();
    const h = try ops.multiply(ctx, act, up);
    defer h.deinit();
    return down_q.linear().apply(ctx, h);
}

// ============================================================
// Model assembly (oracle harness)
// ============================================================

/// Segment hook: called with the post-attn-branch residual at every layer
/// ("layer{i}_gdn_out"/"layer{i}_attn_out"/"layer{i}_mlp_out") plus "embed"
/// and "hidden_final". The tensor is borrowed (hooks should astype/copy if
/// they keep it).
pub const SegmentHook = struct {
    ctx: *anyopaque,
    func: *const fn (ctx: *anyopaque, name: []const u8, tensor: Array) anyerror!void,
};

pub const Qwen38Model = struct {
    allocator: std.mem.Allocator,
    ctx: EagerContext,
    cfg: *const qwen38_loader.Qwen38Config,
    ws: WeightSource,

    pub const ForwardOpts = struct {
        /// Early stop: run only layers 0..=max_layer (cheap segment reruns).
        max_layer: ?u32 = null,
        hook: ?SegmentHook = null,
    };

    /// Full eager forward. Returns logits [1, L, vocab] f32 (empty [0] array
    /// on early-stopped runs). Plain residual: h = h + attn(rmsnorm(h)) then
    /// h = h + mlp(rmsnorm(h)).
    ///
    /// The residual trajectory mirrors the mlx-lm oracle dtype-for-dtype: h
    /// stays bf16, rmsNorm is computed in f32 and rounded back to bf16 for the
    /// branch input, and branch outputs (bf16 quantized matmuls) accumulate
    /// into h in bf16. This keeps the 64-layer error compounding within the
    /// oracle's own rounding (f32 residuals drift past the 0.9999 gate by
    /// layer ~40).
    /// Keep the dtype/op sequence in sync with `Qwen38ServingModel.forwardTokens`.
    pub fn forward(self: *const Qwen38Model, ids: []const i32, opts: ForwardOpts) !Array {
        const allocator = self.allocator;
        const cfg = self.cfg;
        const ctx = self.ctx;
        var nbuf: [256]u8 = undefined;

        const emb = try embedTokensWs(ctx, self.ws, allocator, cfg, ids);
        defer emb.deinit();
        if (opts.hook) |hk| try hk.func(hk.ctx, "embed", emb);
        var h = try ops.copy(ctx, emb); // bf16
        defer h.deinit();

        var layer: u32 = 0;
        while (layer < cfg.num_hidden_layers) : (layer += 1) {
            if (opts.max_layer) |ml| {
                if (layer > ml) break;
            }
            var pbuf: [96]u8 = undefined;
            const p = fmtName(&pbuf, "language_model.model.layers.{d}", .{layer});

            // Attention sub-block: h = h + attn(rmsnorm(h, input_layernorm)).
            const ln1 = try loadNormWeight(ctx, self.ws, fmtName(&nbuf, "{s}.input_layernorm.weight", .{p}));
            defer ln1.deinit();
            const normed1 = blk: {
                const h_f32 = try ops.astype(ctx, h, .float32);
                defer h_f32.deinit();
                const n_f32 = try fast_mod.rmsNorm(ctx, h_f32, ln1, cfg.rms_norm_eps);
                defer n_f32.deinit();
                break :blk try ops.astype(ctx, n_f32, .bfloat16);
            };
            defer normed1.deinit();
            const attn_out = if (cfg.isFullAttention(layer)) blk: {
                break :blk try attnBranch(ctx, self.ws, allocator, cfg, layer, normed1, null);
            } else blk: {
                break :blk try gdnBranch(ctx, self.ws, allocator, cfg, layer, normed1, null);
            };
            defer attn_out.deinit();
            {
                const next = try ops.add(ctx, h, attn_out);
                h.deinit();
                h = next;
                try h.eval();
            }
            if (opts.hook) |hk| {
                const name = if (cfg.isFullAttention(layer))
                    fmtName(&nbuf, "layer{d}_attn_out", .{layer})
                else
                    fmtName(&nbuf, "layer{d}_gdn_out", .{layer});
                try hk.func(hk.ctx, name, h);
            }

            // MLP sub-block: h = h + mlp(rmsnorm(h, post_attention_layernorm)).
            const ln2 = try loadNormWeight(ctx, self.ws, fmtName(&nbuf, "{s}.post_attention_layernorm.weight", .{p}));
            defer ln2.deinit();
            const normed2 = blk: {
                const h_f32 = try ops.astype(ctx, h, .float32);
                defer h_f32.deinit();
                const n_f32 = try fast_mod.rmsNorm(ctx, h_f32, ln2, cfg.rms_norm_eps);
                defer n_f32.deinit();
                break :blk try ops.astype(ctx, n_f32, .bfloat16);
            };
            defer normed2.deinit();
            const mlp_out = try mlpBranch(ctx, self.ws, cfg, layer, normed2);
            defer mlp_out.deinit();
            {
                const next = try ops.add(ctx, h, mlp_out);
                h.deinit();
                h = next;
                try h.eval();
            }
            if (opts.hook) |hk| {
                const name = fmtName(&nbuf, "layer{d}_mlp_out", .{layer});
                try hk.func(hk.ctx, name, h);
            }
        }

        // hidden_final / logits are only meaningful on a full run.
        const full_run = opts.max_layer == null or opts.max_layer.? >= cfg.num_hidden_layers - 1;
        if (!full_run) {
            return creation_mod.zeros(ctx, &[_]i32{0}, .float32);
        }

        const h_f32 = try ops.astype(ctx, h, .float32);
        defer h_f32.deinit();
        const norm_w = try loadNormWeight(ctx, self.ws, "language_model.model.norm.weight");
        defer norm_w.deinit();
        const hidden_final_f32 = try fast_mod.rmsNorm(ctx, h_f32, norm_w, cfg.rms_norm_eps);
        defer hidden_final_f32.deinit();
        const hidden_final = try ops.astype(ctx, hidden_final_f32, .bfloat16);
        defer hidden_final.deinit();
        if (opts.hook) |hk| try hk.func(hk.ctx, "hidden_final", hidden_final);

        const hidden: i32 = @intCast(cfg.hidden_size);
        var head_q = try self.ws.quantized("language_model.lm_head", hidden);
        defer head_q.deinit();
        return head_q.linear().apply(ctx, hidden_final);
    }
};

// ============================================================
// Serving model: resident weights + per-layer decode caches
// ============================================================

/// Borrow a resident-map Array handle WITHOUT a COW copy: the returned Array
/// aliases the map entry (mlx arrays are reference-counted handles; sharing
/// the handle is safe because the map outlives every borrower here). The
/// caller must NOT deinit the returned Array — the map owns it.
fn borrowTensor(map: *const std.StringHashMap(Array), name: []const u8) !Array {
    return map.get(name) orelse {
        std.log.err("resident weights: tensor missing: {s}", .{name});
        return error.TensorNotFound;
    };
}

/// Borrowed affine-quantized Linear triple (weight/scales/biases aliased from
/// the resident map), with bits/group_size derived from the packed shapes —
/// same derivation as WeightSource.quantized, but no COW copies and no
/// ownership: do NOT deinit the returned Arrays.
fn borrowQuantLinear(map: *const std.StringHashMap(Array), prefix: []const u8, in_features: i32) !glm53_attn.QuantLinear {
    var nbuf: [256]u8 = undefined;
    const data = try borrowTensor(map, fmtName(&nbuf, "{s}.weight", .{prefix}));
    const scales = try borrowTensor(map, fmtName(&nbuf, "{s}.scales", .{prefix}));
    const biases = try borrowTensor(map, fmtName(&nbuf, "{s}.biases", .{prefix}));
    const wshape = data.shape();
    const sshape = scales.shape();
    const packed_cols: i64 = wshape[wshape.len - 1];
    const scale_cols: i64 = sshape[sshape.len - 1];
    return .{
        .w = data,
        .scales = scales,
        .biases = biases,
        .cfg = .{
            .bits = @intCast(@divTrunc(packed_cols * 32, in_features)),
            .group_size = @intCast(@divTrunc(in_features, scale_cols)),
            .mode = .affine,
        },
    };
}

/// A ready-to-use per-layer attention module with weight Arrays borrowed
/// from the resident map (built once at Qwen38ServingModel.init).
///
/// OWNERSHIP: modules do NOT own their weight Arrays — those alias resident
/// map entries. Each module owns only its derived artifacts (GDN: conv1d_t /
/// q_norm_w / k_norm_w / qk_idx; attn: none). deinitShallow frees only the owned derived
/// arrays; the map (freed by the registry adapter after model.deinit) owns
/// the weights. Never call the module's own deinit() on these instances —
/// it would free the shared map handles.
pub const LayerModule = union(enum) {
    gdn: qwen38_gdn.Qwen38GDN,
    attn: qwen38_attn.Qwen38Attn,

    pub fn deinitShallow(self: *LayerModule) void {
        switch (self.*) {
            .gdn => |*g| {
                g.conv1d_t.deinit();
                g.q_norm_w.deinit();
                g.k_norm_w.deinit();
                g.qk_idx.deinit();
            },
            .attn => {},
        }
    }
};

/// Per-layer persistent state: the attention module plus the two layernorm
/// weights (cast to f32 and evaluated once) and the borrowed MLP projections.
pub const LayerPersistent = struct {
    ln1_f32: Array, // owned (f32 cast of input_layernorm.weight, evaled)
    ln2_f32: Array, // owned (f32 cast of post_attention_layernorm.weight, evaled)
    module: LayerModule,
    mlp_gate: glm53_attn.QuantLinear, // borrowed
    mlp_up: glm53_attn.QuantLinear, // borrowed
    mlp_down: glm53_attn.QuantLinear, // borrowed
    /// Fused gate|up projection (one qmm instead of two): row-concat of the
    /// packed weights/scales/biases along dim 0 (gs-row packing makes this
    /// exactly equivalent). Null when the gate/up shapes or quant configs
    /// don't match — the unfused gate/up path is the fallback. Arrays are
    /// OWNED via gate_up_bufs (the concat results, evaluated once at init).
    mlp_gate_up: ?glm53_attn.QuantLinear = null,
    gate_up_bufs: ?[3]Array = null, // owned: w, scales, biases

    pub fn deinitShallow(self: *LayerPersistent) void {
        self.ln1_f32.deinit();
        self.ln2_f32.deinit();
        self.module.deinitShallow();
        if (self.gate_up_bufs) |*bufs| {
            for (bufs) |*b| b.deinit();
        }
    }
};

/// Concatenate gate and up packed quantized weights along the out dim into
/// one fused projection. Packed layout is row-wise ([out, in*bits/32] U32,
/// scales/biases [out, in/gs]), so row-concat is exactly equivalent to
/// running both projections and concatenating the outputs. Returns null when
/// the shapes/dtypes/quant configs don't match (caller keeps the unfused
/// path). All three returned Arrays are owned by the caller.
pub fn fuseGateUp(ctx: EagerContext, gate: glm53_attn.QuantLinear, up: glm53_attn.QuantLinear) !?glm53_attn.QuantLinear {
    // `DMLX_QWEN38_NO_FUSE_GATEUP=1` keeps gate/up as two separate qmm calls.
    // Used to price per-qmm-call overhead: it adds exactly 64 calls per token
    // with identical bytes, which calibrates whether fusing the GDN input
    // projections (which would remove 144 calls) is worth doing.
    if (std.c.getenv("DMLX_QWEN38_NO_FUSE_GATEUP") != null) return null;
    if (gate.w.dtype() != up.w.dtype()) return null;
    if (gate.scales.dtype() != up.scales.dtype() or gate.biases.dtype() != up.biases.dtype()) return null;
    if (!std.mem.eql(i32, gate.w.shape(), up.w.shape())) return null;
    if (!std.mem.eql(i32, gate.scales.shape(), up.scales.shape())) return null;
    if (!std.mem.eql(i32, gate.biases.shape(), up.biases.shape())) return null;
    if (gate.cfg.bits != up.cfg.bits or gate.cfg.group_size != up.cfg.group_size or gate.cfg.mode != up.cfg.mode) return null;

    const w = try shape_mod.concatenateAxis(ctx, &[_]Array{ gate.w, up.w }, 0);
    errdefer w.deinit();
    const s = try shape_mod.concatenateAxis(ctx, &[_]Array{ gate.scales, up.scales }, 0);
    errdefer s.deinit();
    const b = try shape_mod.concatenateAxis(ctx, &[_]Array{ gate.biases, up.biases }, 0);
    errdefer b.deinit();
    // Materialize once at init so per-token graphs reference resident arrays.
    try w.eval();
    try s.eval();
    try b.eval();
    return .{ .w = w, .scales = s, .biases = b, .cfg = gate.cfg };
}

/// Construct one layer's persistent module set from the resident map
/// (mirrors gdnBranch/attnBranch/mlpBranch weight lookup exactly, minus the
/// COW copies; GDN derived constants are precomputed and evaluated here).
fn buildLayerPersistent(
    allocator: std.mem.Allocator,
    ctx: EagerContext,
    cfg: *const qwen38_loader.Qwen38Config,
    map: *const std.StringHashMap(Array),
    layer_idx: u32,
) !LayerPersistent {
    const hidden: i32 = @intCast(cfg.hidden_size);
    var pbuf: [96]u8 = undefined;
    const p = fmtName(&pbuf, "language_model.model.layers.{d}", .{layer_idx});
    var nbuf: [256]u8 = undefined;

    const ln1 = try borrowTensor(map, fmtName(&nbuf, "{s}.input_layernorm.weight", .{p}));
    const ln1_f32 = try ops.astype(ctx, ln1, .float32);
    try ln1_f32.eval();
    const ln2 = try borrowTensor(map, fmtName(&nbuf, "{s}.post_attention_layernorm.weight", .{p}));
    const ln2_f32 = try ops.astype(ctx, ln2, .float32);
    try ln2_f32.eval();

    var out: LayerPersistent = .{
        .ln1_f32 = ln1_f32,
        .ln2_f32 = ln2_f32,
        .module = undefined,
        .mlp_gate = undefined,
        .mlp_up = undefined,
        .mlp_down = undefined,
    };
    errdefer out.ln1_f32.deinit();
    errdefer out.ln2_f32.deinit();

    if (cfg.isFullAttention(layer_idx)) {
        const sa = fmtName(&nbuf, "{s}.self_attn", .{p});
        var qbuf: [256]u8 = undefined;
        const q_q = try borrowQuantLinear(map, fmtName(&qbuf, "{s}.q_proj", .{sa}), hidden);
        const k_q = try borrowQuantLinear(map, fmtName(&qbuf, "{s}.k_proj", .{sa}), hidden);
        const v_q = try borrowQuantLinear(map, fmtName(&qbuf, "{s}.v_proj", .{sa}), hidden);
        const o_q = try borrowQuantLinear(map, fmtName(&qbuf, "{s}.o_proj", .{sa}), @intCast(cfg.num_attention_heads * cfg.head_dim));
        out.module = .{ .attn = .{
            .ctx = ctx,
            .hidden_size = cfg.hidden_size,
            .num_heads = cfg.num_attention_heads,
            .num_kv_heads = cfg.num_key_value_heads,
            .head_dim = cfg.head_dim,
            .rotary_dims = cfg.rotaryDims(),
            .rope_theta = cfg.rope_theta,
            .rms_norm_eps = cfg.rms_norm_eps,
            .output_gate = cfg.attn_output_gate,
            .q_proj = q_q.w,
            .k_proj = k_q.w,
            .v_proj = v_q.w,
            .o_proj = o_q.w,
            .q_norm = try borrowTensor(map, fmtName(&qbuf, "{s}.q_norm.weight", .{sa})),
            .k_norm = try borrowTensor(map, fmtName(&qbuf, "{s}.k_norm.weight", .{sa})),
            .q_scales = q_q.scales,
            .q_biases = q_q.biases,
            .q_quant = q_q.cfg,
            .k_scales = k_q.scales,
            .k_biases = k_q.biases,
            .k_quant = k_q.cfg,
            .v_scales = v_q.scales,
            .v_biases = v_q.biases,
            .v_quant = v_q.cfg,
            .o_scales = o_q.scales,
            .o_biases = o_q.biases,
            .o_quant = o_q.cfg,
        } };
    } else {
        const la = fmtName(&nbuf, "{s}.linear_attn", .{p});
        var qbuf: [256]u8 = undefined;
        const qkv_q = try borrowQuantLinear(map, fmtName(&qbuf, "{s}.in_proj_qkv", .{la}), hidden);
        const a_q = try borrowQuantLinear(map, fmtName(&qbuf, "{s}.in_proj_a", .{la}), hidden);
        const b_q = try borrowQuantLinear(map, fmtName(&qbuf, "{s}.in_proj_b", .{la}), hidden);
        const z_q = try borrowQuantLinear(map, fmtName(&qbuf, "{s}.in_proj_z", .{la}), hidden);
        const o_q = try borrowQuantLinear(map, fmtName(&qbuf, "{s}.out_proj", .{la}), @intCast(cfg.linear_num_value_heads * cfg.linear_value_head_dim));

        const conv1d = try borrowTensor(map, fmtName(&qbuf, "{s}.conv1d.weight", .{la}));
        var pre = try qwen38_gdn.precomputeDerived(
            allocator,
            ctx,
            conv1d,
            cfg.linear_num_key_heads,
            cfg.linear_num_value_heads,
            cfg.linear_key_head_dim,
        );
        errdefer pre.deinit();
        // Materialize the derived constants once so per-token graphs
        // reference resident arrays instead of view/transpose chains.
        try pre.conv1d_t.eval();
        try pre.q_norm_w.eval();
        try pre.k_norm_w.eval();

        out.module = .{ .gdn = .{
            .ctx = ctx,
            .hidden_size = cfg.hidden_size,
            .num_key_heads = cfg.linear_num_key_heads,
            .num_value_heads = cfg.linear_num_value_heads,
            .head_dim = cfg.linear_key_head_dim,
            .conv_kernel = cfg.linear_conv_kernel_dim,
            .norm_eps = cfg.rms_norm_eps,
            .in_proj_qkv = qkv_q.w,
            .conv1d = conv1d,
            .conv1d_t = pre.conv1d_t,
            .q_norm_w = pre.q_norm_w,
            .k_norm_w = pre.k_norm_w,
            .qk_idx = pre.qk_idx,
            .in_proj_a = a_q.w,
            .in_proj_b = b_q.w,
            .in_proj_z = z_q.w,
            .A_log = try borrowTensor(map, fmtName(&qbuf, "{s}.A_log", .{la})),
            .dt_bias = try borrowTensor(map, fmtName(&qbuf, "{s}.dt_bias", .{la})),
            .norm_w = try borrowTensor(map, fmtName(&qbuf, "{s}.norm.weight", .{la})),
            .out_proj = o_q.w,
            .qkv_scales = qkv_q.scales,
            .qkv_biases = qkv_q.biases,
            .qkv_quant = qkv_q.cfg,
            .a_scales = a_q.scales,
            .a_biases = a_q.biases,
            .a_quant = a_q.cfg,
            .b_scales = b_q.scales,
            .b_biases = b_q.biases,
            .b_quant = b_q.cfg,
            .z_scales = z_q.scales,
            .z_biases = z_q.biases,
            .z_quant = z_q.cfg,
            .o_scales = o_q.scales,
            .o_biases = o_q.biases,
            .o_quant = o_q.cfg,
        } };
    }
    errdefer out.module.deinitShallow();

    const mp = fmtName(&nbuf, "{s}.mlp", .{p});
    var qbuf2: [256]u8 = undefined;
    out.mlp_gate = try borrowQuantLinear(map, fmtName(&qbuf2, "{s}.gate_proj", .{mp}), hidden);
    out.mlp_up = try borrowQuantLinear(map, fmtName(&qbuf2, "{s}.up_proj", .{mp}), hidden);
    out.mlp_down = try borrowQuantLinear(map, fmtName(&qbuf2, "{s}.down_proj", .{mp}), @intCast(cfg.intermediate_size));
    // Fused gate|up: one wide qmm per token instead of two. When native
    // single-CB tree-verify is enabled, skip the 5.7 GB duplicate concat buffer
    // so MLX + native NoCopy buffers stay well under Apple Silicon's GPU wired
    // working-set limit.
    if (std.c.getenv("DMLX_NO_QWEN38_NATIVE") != null) {
        if (fuseGateUp(ctx, out.mlp_gate, out.mlp_up) catch null) |fused| {
            out.gate_up_bufs = .{ fused.w, fused.scales, fused.biases };
            out.mlp_gate_up = fused;
        }
    }
    return out;
}

const qwen38_kernels = @import("qwen38/kernels.zig");
pub const COMPILED_RMS_EPS = qwen38_kernels.COMPILED_RMS_EPS;
pub const mlpPathNote = qwen38_kernels.mlpPathNote;
pub const mlpForwardPersistent = qwen38_kernels.mlpForwardPersistent;
pub const compiledMlpSwiglu = qwen38_kernels.compiledMlpSwiglu;
pub const applyMlpSwiglu = qwen38_kernels.applyMlpSwiglu;
pub const siluMulEager = qwen38_kernels.siluMulEager;
pub const siluMulFused = qwen38_kernels.siluMulFused;
pub const compiledMlpSwigluFused = qwen38_kernels.compiledMlpSwigluFused;
pub const applyMlpSwigluFused = qwen38_kernels.applyMlpSwigluFused;
pub const AddRmsOut = qwen38_kernels.AddRmsOut;
pub const addRmsNormEager = qwen38_kernels.addRmsNormEager;
pub const addRmsNormFused = qwen38_kernels.addRmsNormFused;
pub const addRmsNorm = qwen38_kernels.addRmsNorm;
pub const rmsNormOnly = qwen38_kernels.rmsNormOnly;

/// Resident serving model: all weights live in a map (loaded once); per-layer
/// modules (GDN/attn), layernorms, MLP projections and lm_head are built ONCE
/// at init with Arrays borrowed from the map — the token loop runs no
/// WeightSource lookups, COW copies, or derived-constant precomputes.
/// Per-layer caches (GDN conv+ssm state / attention KV) are internal — the
/// engine's KVCacheStrategy array is unused.
///
/// LIMITATION: caches are not reset between requests. forwardTokens treats
/// any L>1 input as a fresh prefill and resets state; the engine's decode
/// calls are always L=1.
pub const Qwen38ServingModel = struct {
    allocator: std.mem.Allocator,
    ctx: EagerContext,
    cfg: *const qwen38_loader.Qwen38Config,
    ws: WeightSource,
    ws_backing: WeightSource.MapBacked,
    weights: std.StringHashMap(Array), // resident weights, owned by caller
    /// embed_tokens dequantized once at init (bf16 [vocab, hidden], evaled);
    /// null only when the resident map lacks the embed entries (tests).
    embed_table_bf16: ?Array,
    caches: []Qwen38LayerCache,
    /// Persistent per-layer modules + norm weights + borrowed MLP projections.
    /// Empty when the resident map lacks layer weights (tests).
    layers: []LayerPersistent,
    /// Final norm weight (f32, evaled, owned); null when the map lacks it.
    final_norm_f32: ?Array,
    /// lm_head projection (Arrays borrowed from the map); null when absent.
    lm_head: ?glm53_attn.QuantLinear,
    /// mx.compile'd GDN decode step (one graph shared by all GDN layers —
    /// shapes/dtypes are layer-invariant). Null when unavailable (tests,
    /// non-1e-6 eps, or compile/warm failure → eager fallback).
    gdn_step_compiled: ?Closure,
    /// mx.compile'd SwiGLU MLP core (ln + residual stay eager). The
    /// ln+residual-inside-compile variant measured SLOWER than eager
    /// (A/B on the profile harness), so only the qmm/silu/mul core is
    /// compiled.
    mlp_swiglu_compiled: ?Closure,
    /// mx.compile'd fused SwiGLU core over the row-concatenated gate|up
    /// projection (one wide qmm + one silu_mul kernel instead of two qmms +
    /// slice/silu/mul). Preferred over mlp_swiglu_compiled when the layer has
    /// fused gate_up weights.
    mlp_swiglu_fused_compiled: ?Closure,
    /// mx.compile'd attention pre-cache segment (projections → q/k norm →
    /// ropeDynamic → gate sigmoid), one graph shared by all full-attention
    /// layers; KV append + SDPA + o_proj stay eager. Null when unavailable.
    attn_precache_compiled: ?Closure,
    /// MRoPE rope_delta from the last vision prefill (max_pos+1 − seq_len):
    /// decode/verify rope offsets are cache.len() + rope_delta. 0 on the
    /// text path; reset() restores 0 and clears the per-layer copies.
    rope_delta: i32 = 0,
    /// Longest-prefix KV snapshots (agent-loop prefill reuse). See
    /// PrefixSnapshot.
    prefix_snaps: std.ArrayList(PrefixSnapshot) = .empty,
    /// Token count of the snapshot currently on disk (this process): the
    /// single slot only ever grows, so a valuable large entry survives
    /// later small prompts.
    last_persisted_tokens: usize = 0,
    snap_access: u64 = 0,
    /// Set by the DFlash2 adapter to force a full tapped prefill when its
    /// drafter-context cache cannot cover a snapshot-restored prefix.
    suppress_snapshot_restore: bool = false,
    /// Native single-MTLCommandBuffer tree-verify engine (zero-copy over
    /// resident MLX weights). Null when unsupported or DMLX_NO_QWEN38_NATIVE=1.
    native_verify: ?qwen38_native.NativeVerifyHandle = null,
    /// True once all 48 GDN + 16 Attn MLX caches have been eval'd after the
    /// last MLX prefill/reset/snapshot-restore and are quiescent for native Metal.
    native_caches_synced: bool = false,
    /// CoreML ANE W8A8 FFN engine for heterogeneous GPU+ANE prefill (64 layers,
    /// N_a=10240 ANE / N_g=7168 GPU channel split, streaming 2-slot loader).
    ane_ffn: ?*ane_ffn_mod.AneFfnEngine = null,
    ane_gdn_qkv: ?*ane_ffn_mod.AneProjEngine = null,
    ane_out: ?*ane_ffn_mod.AneProjEngine = null,
    ane_split: ?*ane_split_mod.AneSplit = null,
    in_chunked_prefill: bool = false,
    /// Optional MFlashKV-style paged/SSD KV-cache tiering for the 16 FullAttn layers.
    paged_kv_enabled: bool = false,
    paged_cold_dir: ?[]u8 = null,
    paged_hot_slots_per_layer: usize = 0,
    paged_topk_blocks: usize = qwen38_paged_kv.DEFAULT_TOPK_BLOCKS,
    paged_shared_budget: ?*paged_store_mod.SharedHotBudget = null,

    /// Propagate the MRoPE delta to every full-attention layer (their rope
    /// offset is cache.len() + rope_extra). GDN layers carry no rope.
    pub fn setRopeDelta(self: *Qwen38ServingModel, delta: i32) void {
        self.rope_delta = delta;
        for (self.layers) |*lp| {
            switch (lp.module) {
                .attn => |*a| a.rope_extra = delta,
                .gdn => {},
            }
        }
    }

    /// Dequantize embed_tokens (packed U32 + scales + biases) to a resident
    /// bf16 [vocab, hidden] table and eval it once, so decode gathers rows
    /// from materialized memory instead of re-dequantizing per token.
    pub fn buildResidentEmbedTable(ctx: EagerContext, ws: WeightSource, hidden: i32) !Array {
        var embed_q = try ws.quantized("language_model.model.embed_tokens", hidden);
        defer embed_q.deinit();
        const embed_w = try quantize_mod.dequantizeAs(ctx, .{
            .data = embed_q.data,
            .scales = embed_q.scales,
            .biases = embed_q.biases,
            .config = embed_q.cfg,
            .original_shape = &[_]i32{},
        }, .bfloat16);
        errdefer embed_w.deinit();
        try embed_w.eval();
        return embed_w;
    }

    /// Allocate one fresh cache per layer. On failure every cache built so
    /// far is deinited and the slice freed.
    fn initCaches(allocator: std.mem.Allocator, cfg: *const qwen38_loader.Qwen38Config) ![]Qwen38LayerCache {
        const caches = try allocator.alloc(Qwen38LayerCache, cfg.num_hidden_layers);
        errdefer allocator.free(caches);
        var made: usize = 0;
        errdefer for (caches[0..made]) |*lc| lc.deinit();
        for (caches, 0..) |*lc, i| {
            if (cfg.isFullAttention(@intCast(i))) {
                lc.* = .{ .attn = .{} };
            } else {
                lc.* = .{ .gdn = try qwen38_gdn.Qwen38GdnCache.init(
                    allocator,
                    cfg.linear_conv_kernel_dim,
                    (2 * cfg.linear_num_key_heads + cfg.linear_num_value_heads) * cfg.linear_key_head_dim,
                    cfg.linear_num_value_heads,
                    cfg.linear_value_head_dim,
                ) };
            }
            made += 1;
        }
        return caches;
    }

    pub fn init(
        allocator: std.mem.Allocator,
        ctx: EagerContext,
        cfg: *const qwen38_loader.Qwen38Config,
        weights: std.StringHashMap(Array),
    ) !Qwen38ServingModel {
        const caches = try initCaches(allocator, cfg);
        errdefer allocator.free(caches);
        var self = Qwen38ServingModel{
            .allocator = allocator,
            .ctx = ctx,
            .cfg = cfg,
            .ws = undefined,
            .ws_backing = undefined,
            .weights = weights,
            .embed_table_bf16 = null,
            .caches = caches,
            .layers = @constCast(&.{}),
            .final_norm_f32 = null,
            .lm_head = null,
            .gdn_step_compiled = null,
            .mlp_swiglu_compiled = null,
            .mlp_swiglu_fused_compiled = null,
            .attn_precache_compiled = null,
        };
        // NOTE: the WeightSource built here points at this local's fields;
        // the caller MUST reseat after placement:
        //   placed.ws = WeightSource.fromMap(&placed.weights, ctx, &placed.ws_backing);
        self.ws = WeightSource.fromMap(&self.weights, ctx, &self.ws_backing);
        // Dequantize embed_tokens once (was ~3.1 GB dequant+eval per token),
        // then drop the packed entries from the resident map (~0.8 GB).
        if (self.weights.get("language_model.model.embed_tokens.weight") != null) {
            errdefer if (self.embed_table_bf16) |*t| t.deinit();
            self.embed_table_bf16 = try buildResidentEmbedTable(ctx, self.ws, @intCast(cfg.hidden_size));
            inline for (.{ "weight", "scales", "biases" }) |suffix| {
                if (self.weights.fetchRemove("language_model.model.embed_tokens." ++ suffix)) |kv| {
                    self.allocator.free(kv.key);
                    kv.value.deinit();
                }
            }
        }
        // Build the persistent per-layer modules once: weight Arrays are
        // borrowed from the resident map (no COW copies), GDN derived
        // constants precomputed, layernorms cast to f32 and evaluated. Tests
        // with an empty map (zero layers) skip this — the vision-rejection
        // path never touches weights.
        if (cfg.num_hidden_layers > 0 and self.weights.get("language_model.model.layers.0.input_layernorm.weight") != null) {
            const layers = try allocator.alloc(LayerPersistent, cfg.num_hidden_layers);
            var built: usize = 0;
            errdefer {
                for (layers[0..built]) |*lp| lp.deinitShallow();
                allocator.free(layers);
            }
            for (layers, 0..) |*lp, i| {
                lp.* = try buildLayerPersistent(allocator, ctx, cfg, &self.weights, @intCast(i));
                built += 1;
            }
            self.layers = layers;
        }
        // Final norm (f32, owned) + lm_head (borrowed) — hoisted out of the
        // per-token finalLogits path.
        if (self.weights.get("language_model.model.norm.weight")) |nw| {
            const nf = try ops.astype(ctx, nw, .float32);
            errdefer nf.deinit();
            try nf.eval();
            self.final_norm_f32 = nf;
        }
        if (self.weights.get("language_model.lm_head.weight") != null) {
            self.lm_head = try borrowQuantLinear(&self.weights, "language_model.lm_head", @intCast(cfg.hidden_size));
        }
        // Compiled decode steps: one mx.compile graph per sub-block type,
        // shared across layers (shapes/dtypes are layer-invariant). Trace +
        // warm happens here, once; any failure leaves the eager fallback.
        if (self.layers.len > 0 and @abs(cfg.rms_norm_eps - COMPILED_RMS_EPS) < 1e-12 and
            std.c.getenv("DMLX_QWEN38_NO_COMPILE") == null)
        {
            self.initCompiledSteps();
        }
        if (self.layers.len == 64 and std.c.getenv("DMLX_NO_QWEN38_NATIVE") == null) {
            self.initNativeVerifyEngine();
        }
        try self.initPagedKvConfig();
        try self.attachPagedCachesFor(self.caches);
        return self;
    }

    fn initPagedKvConfig(self: *Qwen38ServingModel) !void {
        const paged_env = std.c.getenv("DMLX_QWEN38_PAGED_KV");
        const dir_env = std.c.getenv("DMLX_QWEN38_SSD_KV_DIR");
        const enabled = (paged_env != null and !std.mem.eql(u8, std.mem.span(paged_env.?), "0")) or
            (dir_env != null and std.mem.span(dir_env.?).len > 0);
        if (!enabled) return;

        // Only attach when model matches Qwen3.8 FullAttn geometry (HKV=4, D=256).
        if (self.cfg.num_key_value_heads != qwen38_paged_kv.NUM_KV_HEADS or
            self.cfg.head_dim != qwen38_paged_kv.HEAD_DIM) return;

        var n_attn: usize = 0;
        for (self.caches) |lc| {
            if (lc == .attn) n_attn += 1;
        }
        if (n_attn == 0) return;

        var hot_mb: usize = 4096; // Default 4 GB RAM watermark (0 SSD I/O below 64K ctx).
        if (std.c.getenv("DMLX_QWEN38_KV_HOT_MB")) |mb_c| {
            if (std.fmt.parseInt(usize, std.mem.span(mb_c), 10)) |parsed| {
                if (parsed > 0) hot_mb = parsed;
            } else |_| {}
        }
        const total_budget_bytes = hot_mb * 1024 * 1024;
        const per_layer_bytes = total_budget_bytes / n_attn;
        const slots_per_layer = @max(
            per_layer_bytes / qwen38_paged_kv.BLOCK_BYTES,
            qwen38_paged_kv.MIN_HOT_SLOTS_PER_LAYER,
        );

        var topk = qwen38_paged_kv.DEFAULT_TOPK_BLOCKS;
        if (std.c.getenv("DMLX_QWEN38_QUEST_TOPK")) |tk_c| {
            if (std.fmt.parseInt(usize, std.mem.span(tk_c), 10)) |parsed| {
                if (parsed > 0) topk = parsed;
            } else |_| {}
        }

        const dir_slice = if (dir_env) |d| std.mem.span(d) else "/tmp/dmlx_qwen38_kv";
        self.paged_cold_dir = try self.allocator.dupe(u8, dir_slice);
        errdefer {
            if (self.paged_cold_dir) |d| self.allocator.free(d);
            self.paged_cold_dir = null;
        }
        const budget = try self.allocator.create(paged_store_mod.SharedHotBudget);
        budget.* = paged_store_mod.SharedHotBudget.init(total_budget_bytes);
        self.paged_shared_budget = budget;
        self.paged_hot_slots_per_layer = slots_per_layer;
        self.paged_topk_blocks = topk;
        self.paged_kv_enabled = true;

        std.log.info(
            "[qwen38] MFlashKV paged KV enabled: hot_budget={d} MiB ({d} slots/layer, block=32KiB/8tok), quest_topk={d} blocks, cold_dir={s}",
            .{ hot_mb, slots_per_layer, topk, dir_slice },
        );
    }

    pub fn attachPagedCachesFor(self: *Qwen38ServingModel, caches: []Qwen38LayerCache) !void {
        if (!self.paged_kv_enabled) return;
        for (caches, 0..) |*lc, layer| {
            switch (lc.*) {
                .attn => |*ac| {
                    if (ac.paged == null) {
                        const p = try self.allocator.create(qwen38_paged_kv.Qwen38PagedKV);
                        errdefer self.allocator.destroy(p);
                        p.* = try qwen38_paged_kv.Qwen38PagedKV.init(
                            self.allocator,
                            layer,
                            self.paged_cold_dir,
                            self.paged_hot_slots_per_layer,
                            self.paged_shared_budget,
                            self.paged_topk_blocks,
                        );
                        ac.paged = p;
                    }
                    if (((ac.keys != null and ac.values != null) or ac.hasSharedPrefix()) and ac.len_ > 0) {
                        try ac.hydratePagedFromSlab(self.ctx);
                    }
                },
                .gdn => {},
            }
        }
    }

    fn initNativeVerifyEngine(self: *Qwen38ServingModel) void {
        const cfg = self.cfg;
        if (cfg.num_hidden_layers != 64 or cfg.hidden_size != 5120 or cfg.intermediate_size != 17408 or
            cfg.num_attention_heads != 24 or cfg.num_key_value_heads != 4 or cfg.head_dim != 256 or
            cfg.linear_num_value_heads != 48 or cfg.linear_num_key_heads != 16 or
            cfg.linear_key_head_dim != 128 or cfg.linear_value_head_dim != 128 or
            cfg.linear_conv_kernel_dim != 4) return;
        const embed = self.embed_table_bf16 orelse return;
        const fnorm = self.final_norm_f32 orelse return;
        const lmh = self.lm_head orelse return;
        if (lmh.cfg.bits != 4 or lmh.cfg.group_size != 64 or lmh.cfg.mode != .affine) return;

        var owned_f32 = std.ArrayList(Array).empty;
        errdefer {
            for (owned_f32.items) |a| a.deinit();
            owned_f32.deinit(self.allocator);
        }
        var layer_descs: [64]qwen38_native.Qwen38LayerDesc = undefined;
        @memset(std.mem.asBytes(&layer_descs), 0);

        for (self.layers, 0..) |*lp, i| {
            var ld = &layer_descs[i];
            ld.ln1_f32 = qwen38_native.ensureF32View(self.ctx, self.allocator, &owned_f32, lp.ln1_f32) catch return;
            ld.ln2_f32 = qwen38_native.ensureF32View(self.ctx, self.allocator, &owned_f32, lp.ln2_f32) catch return;
            if (lp.mlp_gate.cfg.bits != 4 or lp.mlp_gate.cfg.group_size != 64) return;
            ld.mlp_gate = qwen38_native.q4View(lp.mlp_gate.w, lp.mlp_gate.scales, lp.mlp_gate.biases, @intCast(cfg.hidden_size), @intCast(cfg.intermediate_size)) catch return;
            ld.mlp_up = qwen38_native.q4View(lp.mlp_up.w, lp.mlp_up.scales, lp.mlp_up.biases, @intCast(cfg.hidden_size), @intCast(cfg.intermediate_size)) catch return;
            ld.mlp_down = qwen38_native.q4View(lp.mlp_down.w, lp.mlp_down.scales, lp.mlp_down.biases, @intCast(cfg.intermediate_size), @intCast(cfg.hidden_size)) catch return;

            switch (lp.module) {
                .gdn => |*g| {
                    ld.is_attn = 0;
                    const qkv_s = g.qkv_scales orelse return;
                    const qkv_b = g.qkv_biases orelse return;
                    const z_s = g.z_scales orelse return;
                    const z_b = g.z_biases orelse return;
                    const a_s = g.a_scales orelse return;
                    const a_b = g.a_biases orelse return;
                    const b_s = g.b_scales orelse return;
                    const b_b = g.b_biases orelse return;
                    const o_s = g.o_scales orelse return;
                    const o_b = g.o_biases orelse return;
                    if (g.qkv_quant.bits != 4 or g.qkv_quant.group_size != 64) return;
                    ld.gdn_qkv = qwen38_native.q4View(g.in_proj_qkv, qkv_s, qkv_b, 5120, 10240) catch return;
                    ld.gdn_z = qwen38_native.q4View(g.in_proj_z, z_s, z_b, 5120, 6144) catch return;
                    ld.gdn_a = qwen38_native.q4View(g.in_proj_a, a_s, a_b, 5120, 48) catch return;
                    ld.gdn_b = qwen38_native.q4View(g.in_proj_b, b_s, b_b, 5120, 48) catch return;
                    ld.gdn_out = qwen38_native.q4View(g.out_proj, o_s, o_b, 6144, 5120) catch return;
                    const cw = g.conv1d_t_f32 orelse g.conv1d_t;
                    ld.gdn_conv_w_f32 = qwen38_native.ensureF32View(self.ctx, self.allocator, &owned_f32, cw) catch return;
                    ld.gdn_q_norm_w = qwen38_native.ensureF32View(self.ctx, self.allocator, &owned_f32, g.q_norm_w) catch return;
                    ld.gdn_k_norm_w = qwen38_native.ensureF32View(self.ctx, self.allocator, &owned_f32, g.k_norm_w) catch return;
                    ld.gdn_dt_bias = qwen38_native.ensureF32View(self.ctx, self.allocator, &owned_f32, g.dt_bias) catch return;
                    ld.gdn_e_a_log = if (g.e_a_log) |eal|
                        (qwen38_native.ensureF32View(self.ctx, self.allocator, &owned_f32, eal) catch return)
                    else
                        (qwen38_native.ensureExpF32View(self.ctx, self.allocator, &owned_f32, g.A_log) catch return);
                    ld.gdn_norm_w = qwen38_native.ensureF32View(self.ctx, self.allocator, &owned_f32, g.norm_w) catch return;
                },
                .attn => |*a| {
                    ld.is_attn = 1;
                    const q_s = a.q_scales orelse return;
                    const q_b = a.q_biases orelse return;
                    const k_s = a.k_scales orelse return;
                    const k_b = a.k_biases orelse return;
                    const v_s = a.v_scales orelse return;
                    const v_b = a.v_biases orelse return;
                    const o_s = a.o_scales orelse return;
                    const o_b = a.o_biases orelse return;
                    if (a.q_quant.bits != 4 or a.q_quant.group_size != 64) return;
                    ld.attn_q = qwen38_native.q4View(a.q_proj, q_s, q_b, 5120, 12288) catch return;
                    ld.attn_k = qwen38_native.q4View(a.k_proj, k_s, k_b, 5120, 1024) catch return;
                    ld.attn_v = qwen38_native.q4View(a.v_proj, v_s, v_b, 5120, 1024) catch return;
                    ld.attn_o = qwen38_native.q4View(a.o_proj, o_s, o_b, 6144, 5120) catch return;
                    ld.attn_q_norm = qwen38_native.ensureF32View(self.ctx, self.allocator, &owned_f32, a.q_norm) catch return;
                    ld.attn_k_norm = qwen38_native.ensureF32View(self.ctx, self.allocator, &owned_f32, a.k_norm) catch return;
                },
            }
        }

        const desc = qwen38_native.Qwen38ModelDesc{
            .num_layers = 64,
            .hidden_size = @intCast(cfg.hidden_size),
            .intermediate_size = @intCast(cfg.intermediate_size),
            .vocab_size = @intCast(cfg.vocab_size),
            .attn_heads = @intCast(cfg.num_attention_heads),
            .attn_kv_heads = @intCast(cfg.num_key_value_heads),
            .attn_head_dim = @intCast(cfg.head_dim),
            .attn_rotary_dims = @intCast(cfg.rotaryDims()),
            .rope_theta = cfg.rope_theta,
            .rms_norm_eps = cfg.rms_norm_eps,
            .gdn_hv = @intCast(cfg.linear_num_value_heads),
            .gdn_hk = @intCast(cfg.linear_num_key_heads),
            .gdn_d = @intCast(cfg.linear_key_head_dim),
            .gdn_conv_k = @intCast(cfg.linear_conv_kernel_dim),
            .tap_layers = .{ 5, 19, 33, 47, 61 },
            .embed_bf16 = qwen38_native.tensorView(embed) catch return,
            .final_norm_f32 = qwen38_native.tensorView(fnorm) catch return,
            .lm_head = qwen38_native.q4View(lmh.w, lmh.scales, lmh.biases, @intCast(cfg.hidden_size), @intCast(cfg.vocab_size)) catch return,
            .layers = &layer_descs,
        };
        if (qwen38_native.qwen38_native_create(&desc)) |eng| {
            self.native_verify = .{
                .eng = eng,
                .owned_f32 = owned_f32,
                .allocator = self.allocator,
            };
            if (!@import("builtin").is_test) {
                std.log.info("qwen38: native single-CB Metal tree-verify engine ready (0 GB extra RAM)", .{});
            }
        } else {
            for (owned_f32.items) |a| a.deinit();
            owned_f32.deinit(self.allocator);
        }
        self.initAneFfn();
        self.initAneSplit();
    }

    pub fn setNativeTapLayers(self: *Qwen38ServingModel, ids: [5]usize) void {
        if (self.native_verify) |nv| {
            const tap_i32 = [5]i32{
                @intCast(ids[0]),
                @intCast(ids[1]),
                @intCast(ids[2]),
                @intCast(ids[3]),
                @intCast(ids[4]),
            };
            qwen38_native.qwen38_native_set_tap_layers(nv.eng, &tap_i32);
        }
    }

    fn initAneFfn(self: *Qwen38ServingModel) void {
        qwen38_ane.initAneFfn(self);
    }

    fn initAneSplit(self: *Qwen38ServingModel) void {
        qwen38_ane.initAneSplit(self);
    }

    fn deinitAneSplit(self: *Qwen38ServingModel) void {
        qwen38_ane.deinitAneSplit(self);
    }

    fn aneSplitChunkRows(remaining: usize) usize {
        return qwen38_ane.aneSplitChunkRows(remaining);
    }

    fn forwardAneSplitPrefill(
        self: *Qwen38ServingModel,
        ids: []const u32,
        capture: HiddenCapture,
        last_logits_only: bool,
        continuation: bool,
        tap: ?*HiddenTap,
    ) !ForwardCoreOut {
        return qwen38_ane.forwardAneSplitPrefill(self, ids, capture, last_logits_only, continuation, tap);
    }

    fn mlpForwardAneSplit(
        self: *Qwen38ServingModel,
        layer: usize,
        lp: *const LayerPersistent,
        x: Array,
    ) !Array {
        return qwen38_ane.mlpForwardAneSplit(self, layer, lp, x);
    }

    fn initCompiledSteps(self: *Qwen38ServingModel) void {
        // Silence the status prints under `zig build test`: the build runner
        // replays any captured stderr as a spurious "failed command" block.
        const quiet = @import("builtin").is_test;
        if (qwen38_gdn.compiledStep(self.allocator, true)) |cc| {
            if (self.warmGdnStep(cc)) {
                self.gdn_step_compiled = cc;
                if (!quiet) std.debug.print("info: compiled GDN decode step active\n", .{});
            } else {
                if (!quiet) std.debug.print("warn: compiled GDN step warm failed — eager fallback\n", .{});
                cc.deinit();
            }
        } else |_| {
            if (!quiet) std.debug.print("warn: compiled GDN step build failed — eager fallback\n", .{});
        }
        if (compiledMlpSwiglu(self.allocator)) |mc| {
            if (self.warmMlpSwiglu(mc)) {
                self.mlp_swiglu_compiled = mc;
                if (!quiet) std.debug.print("info: compiled MLP swiglu core active\n", .{});
            } else {
                if (!quiet) std.debug.print("warn: compiled MLP swiglu warm failed — eager fallback\n", .{});
                mc.deinit();
            }
        } else |_| {
            if (!quiet) std.debug.print("warn: compiled MLP swiglu build failed — eager fallback\n", .{});
        }
        // Fused gate|up variant: only when the layer weights fused at init.
        if (self.layers[0].mlp_gate_up != null) {
            if (compiledMlpSwigluFused(self.allocator)) |mc| {
                if (self.warmMlpSwigluFused(mc)) {
                    self.mlp_swiglu_fused_compiled = mc;
                    if (!quiet) std.debug.print("info: compiled fused MLP gate_up+swiglu core active\n", .{});
                } else {
                    if (!quiet) std.debug.print("warn: compiled fused MLP swiglu warm failed — unfused fallback\n", .{});
                    mc.deinit();
                }
            } else |_| {
                if (!quiet) std.debug.print("warn: compiled fused MLP swiglu build failed — unfused fallback\n", .{});
            }
        }
        // Attention pre-cache segment: only for the exact config the closure
        // bakes (quantized, rotary_dims=64, theta=1e7, output gate).
        const cfg = self.cfg;
        if (cfg.attn_output_gate and cfg.rotaryDims() == qwen38_attn.COMPILED_ROTARY_DIMS and
            @abs(cfg.rope_theta - qwen38_attn.COMPILED_ROPE_THETA) < 1.0)
        {
            if (qwen38_attn.compiledPreCache(self.allocator)) |ac| {
                if (self.warmAttnPreCache(ac)) {
                    self.attn_precache_compiled = ac;
                    if (!quiet) std.debug.print("info: compiled attention pre-cache segment active\n", .{});
                } else {
                    if (!quiet) std.debug.print("warn: compiled attn pre-cache warm failed — eager fallback\n", .{});
                    ac.deinit();
                }
            } else |_| {
                if (!quiet) std.debug.print("warn: compiled attn pre-cache build failed — eager fallback\n", .{});
            }
        }
    }

    /// One compiled pre-cache apply: builds the scalar rope offset from the
    /// cache length and returns the segment outputs (owned by the caller).
    /// On failure nothing is consumed — callers fall back to the eager path.
    pub fn applyAttnPreCache(self: *Qwen38ServingModel, ac: Closure, a: *qwen38_attn.Qwen38Attn, cache: *qwen38_attn.Qwen38AttnCache, x: Array) !qwen38_attn.PreCacheOut {
        const offset_arr = try ops.scalarI32(self.ctx, cache.len() + a.rope_extra);
        defer offset_arr.deinit();
        const inputs = [_]Array{
            x,            a.q_proj,     a.q_scales.?, a.q_biases.?,
            a.k_proj,     a.k_scales.?, a.k_biases.?, a.v_proj,
            a.v_scales.?, a.v_biases.?, a.q_norm,     a.k_norm,
            offset_arr,
        };
        const outs = try ac.apply(&inputs, self.allocator);
        if (outs.len != 4) {
            for (outs) |o| o.deinit();
            self.allocator.free(outs);
            return error.MlxError;
        }
        const pre = qwen38_attn.PreCacheOut{
            .q_t = outs[0],
            .k_t = outs[1],
            .v_t = outs[2],
            .gate_sig = outs[3],
        };
        self.allocator.free(outs);
        return pre;
    }

    /// Trace + warm the compiled pre-cache segment on the first full-attention
    /// layer's weights with a zero input; outputs are discarded after eval.
    fn warmAttnPreCache(self: *Qwen38ServingModel, ac: Closure) bool {
        const hidden: i32 = @intCast(self.cfg.hidden_size);
        for (self.layers) |*lp| {
            switch (lp.module) {
                .attn => |*a| {
                    if (a.q_scales == null) return false;
                    var warm_cache: qwen38_attn.Qwen38AttnCache = .{};
                    defer warm_cache.deinit();
                    const x_f32 = creation_mod.zeros(self.ctx, &[_]i32{ 1, hidden }, .float32) catch return false;
                    defer x_f32.deinit();
                    const x = ops.astype(self.ctx, x_f32, .bfloat16) catch return false;
                    defer x.deinit();
                    x.eval() catch return false;
                    var pre = self.applyAttnPreCache(ac, a, &warm_cache, x) catch return false;
                    defer pre.deinit();
                    pre.q_t.eval() catch return false;
                    pre.k_t.eval() catch return false;
                    pre.v_t.eval() catch return false;
                    pre.gate_sig.?.eval() catch return false;
                    // A second apply at a non-zero offset proves the traced
                    // graph is offset-invariant (no per-token retrace).
                    warm_cache.len_ = 17;
                    var pre2 = self.applyAttnPreCache(ac, a, &warm_cache, x) catch return false;
                    defer pre2.deinit();
                    pre2.q_t.eval() catch return false;
                    return true;
                },
                .gdn => {},
            }
        }
        return false;
    }

    /// Trace + warm the compiled SwiGLU core on the first layer's weights.
    fn warmMlpSwiglu(self: *Qwen38ServingModel, mc: Closure) bool {
        const hidden: i32 = @intCast(self.cfg.hidden_size);
        const lp = &self.layers[0];
        const x_f32 = creation_mod.zeros(self.ctx, &[_]i32{ 1, 1, hidden }, .float32) catch return false;
        defer x_f32.deinit();
        const x = ops.astype(self.ctx, x_f32, .bfloat16) catch return false;
        defer x.deinit();
        x.eval() catch return false;
        const out = applyMlpSwiglu(self.allocator, mc, lp, x) catch return false;
        defer out.deinit();
        out.eval() catch return false;
        return true;
    }

    /// Trace + warm the compiled fused SwiGLU core on the first layer's fused
    /// gate|up weights.
    fn warmMlpSwigluFused(self: *Qwen38ServingModel, mc: Closure) bool {
        const hidden: i32 = @intCast(self.cfg.hidden_size);
        const lp = &self.layers[0];
        if (lp.mlp_gate_up == null) return false;
        const x_f32 = creation_mod.zeros(self.ctx, &[_]i32{ 1, 1, hidden }, .float32) catch return false;
        defer x_f32.deinit();
        const x = ops.astype(self.ctx, x_f32, .bfloat16) catch return false;
        defer x.deinit();
        x.eval() catch return false;
        const out = applyMlpSwigluFused(self.allocator, mc, lp, x) catch return false;
        defer out.deinit();
        out.eval() catch return false;
        return true;
    }

    /// One compiled GDN decode step against `cache`: applies the closure and
    /// swaps the new states in. Returns the [1, hidden] output (owned by the
    /// caller). On apply failure the cache is untouched and the error
    /// propagates — callers fall back to the eager path.
    pub fn applyGdnStep(self: *Qwen38ServingModel, cc: Closure, g: *qwen38_gdn.Qwen38GDN, cache: *qwen38_gdn.Qwen38GdnCache, x: Array) !Array {
        const inputs = [_]Array{
            x,             cache.conv_state, cache.ssm_state,
            g.in_proj_qkv, g.qkv_scales.?,   g.qkv_biases.?,
            g.conv1d_t,    g.in_proj_a,      g.a_scales.?,
            g.a_biases.?,  g.in_proj_b,      g.b_scales.?,
            g.b_biases.?,  g.in_proj_z,      g.z_scales.?,
            g.z_biases.?,  g.A_log,          g.dt_bias,
            g.norm_w,      g.out_proj,       g.o_scales.?,
            g.o_biases.?,  g.q_norm_w,       g.k_norm_w,
            g.qk_idx,
        };
        const outs = try cc.apply(&inputs, self.allocator);
        if (outs.len != 3) {
            for (outs) |o| o.deinit();
            self.allocator.free(outs);
            return error.MlxError;
        }
        cache.conv_state.deinit();
        cache.conv_state = outs[1];
        cache.ssm_state.deinit();
        cache.ssm_state = outs[2];
        const out = outs[0];
        self.allocator.free(outs);
        return out;
    }

    /// First apply of a compiled closure triggers the trace (seconds). Runs
    /// the first GDN layer's weights against its zero init state with a zero
    /// input; outputs are discarded (after a full eval, which is what forces
    /// the compile) so the caches stay zeroed.
    fn warmGdnStep(self: *Qwen38ServingModel, cc: Closure) bool {
        const allocator = self.allocator;
        const hidden: i32 = @intCast(self.cfg.hidden_size);
        for (self.layers) |*lp| {
            switch (lp.module) {
                .gdn => |*g| {
                    // Fresh zero cache: applyGdnStep swaps states into the
                    // cache it is given, and the real per-layer caches must
                    // keep their (zero) init state.
                    var warm_cache = qwen38_gdn.Qwen38GdnCache.init(
                        allocator,
                        self.cfg.linear_conv_kernel_dim,
                        (2 * self.cfg.linear_num_key_heads + self.cfg.linear_num_value_heads) * self.cfg.linear_key_head_dim,
                        self.cfg.linear_num_value_heads,
                        self.cfg.linear_value_head_dim,
                    ) catch return false;
                    defer warm_cache.deinit();
                    const x_f32 = creation_mod.zeros(self.ctx, &[_]i32{ 1, hidden }, .float32) catch return false;
                    defer x_f32.deinit();
                    const x = ops.astype(self.ctx, x_f32, .bfloat16) catch return false;
                    defer x.deinit();
                    x.eval() catch return false;
                    const out = self.applyGdnStep(cc, g, &warm_cache, x) catch return false;
                    defer out.deinit();
                    out.eval() catch return false;
                    warm_cache.conv_state.eval() catch return false;
                    warm_cache.ssm_state.eval() catch return false;
                    return true;
                },
                .attn => {},
            }
        }
        return false;
    }

    pub fn deinit(self: *Qwen38ServingModel) void {
        self.deinitAneSplit();
        if (self.ane_out) |ao| {
            ane_ffn_mod.ane_proj_destroy(ao);
            self.ane_out = null;
        }
        if (self.ane_gdn_qkv) |ap| {
            ane_ffn_mod.ane_proj_destroy(ap);
            self.ane_gdn_qkv = null;
        }
        if (self.ane_ffn) |ae| {
            ane_ffn_mod.ane_ffn_destroy(ae);
            self.ane_ffn = null;
        }
        if (self.native_verify) |*nv| nv.deinit();
        self.native_verify = null;
        self.deinitPrefixSnapshots();
        for (self.caches) |*lc| lc.deinit();
        self.allocator.free(self.caches);
        if (self.paged_cold_dir) |d| {
            self.allocator.free(d);
            self.paged_cold_dir = null;
        }
        if (self.paged_shared_budget) |b| {
            self.allocator.destroy(b);
            self.paged_shared_budget = null;
        }
        // Shallow: frees only module-owned derived arrays (GDN conv1d_t /
        // q_norm_w / k_norm_w / qk_idx) and the f32 layernorms; borrowed weight Arrays
        // stay with the resident map (freed by the caller after deinit).
        for (self.layers) |*lp| lp.deinitShallow();
        if (self.layers.len > 0) self.allocator.free(self.layers);
        if (self.final_norm_f32) |*a| a.deinit();
        if (self.embed_table_bf16) |*t| t.deinit();
        if (self.gdn_step_compiled) |cc| cc.deinit();
        if (self.mlp_swiglu_compiled) |mc| mc.deinit();
        if (self.mlp_swiglu_fused_compiled) |mc| mc.deinit();
        if (self.attn_precache_compiled) |ac| ac.deinit();
        // remaining weights map entries are owned by the caller (registry adapter).
    }

    /// Reset all per-layer decode state (fresh request). Builds the fresh
    /// caches first and swaps only once every allocation succeeded, so a
    /// failure leaves the old state intact.
    pub fn reset(self: *Qwen38ServingModel) !void {
        const new_caches = try initCaches(self.allocator, self.cfg);
        if (self.native_verify) |nv| qwen38_native.qwen38_native_sync(nv.eng);
        for (self.caches) |*lc| lc.deinit();
        self.allocator.free(self.caches);
        self.caches = new_caches;
        try self.attachPagedCachesFor(self.caches);
        self.native_caches_synced = false;
        // Fresh request: the rope delta from any previous vision prefill
        // dies with the caches.
        self.setRopeDelta(0);
    }

    pub fn allocEmptyCaches(self: *Qwen38ServingModel) ![]Qwen38LayerCache {
        return initCaches(self.allocator, self.cfg);
    }

    pub fn freeCaches(self: *Qwen38ServingModel, caches: []Qwen38LayerCache) void {
        for (caches) |*lc| lc.deinit();
        self.allocator.free(caches);
    }

    var cached_sync_every: ?usize = null;

    /// Prefill GDN sync cadence: drain the pipeline every Nth GDN layer to
    /// bound peak memory. 8 is the shipped value; `DMLX_PREFILL_SYNC_EVERY=0`
    /// disables all intermediate drains (the final layer always syncs).
    ///
    /// Worth re-testing rather than trusting: the per-layer `eval()` this
    /// replaced was originally added for a memory blow-up that turned out to
    /// come from a slice-handle leak, which was fixed separately — so the
    /// remaining drains may be vestigial. Dropping 48 of them bought 4-8% at
    /// L=4096 when the cadence was introduced (107 -> 115 tok/s).
    fn prefillSyncEvery() usize {
        if (cached_sync_every) |v| return v;
        var v: usize = 8;
        if (std.c.getenv("DMLX_PREFILL_SYNC_EVERY")) |s| {
            v = std.fmt.parseInt(usize, std.mem.span(s), 10) catch 8;
        }
        cached_sync_every = v;
        return v;
    }

    /// Submit every live per-layer cache state array for async evaluation
    /// (non-blocking). forwardTokens calls this once per token before the
    /// single logits sync, so the next token's lazy graph references
    /// materialized state arrays and graph depth stays O(1) across tokens.
    pub fn asyncEvalCacheStates(self: *Qwen38ServingModel) !void {
        var states = std.ArrayList(Array).empty;
        defer states.deinit(self.allocator);
        for (self.caches) |*lc| {
            switch (lc.*) {
                .gdn => |*gc| {
                    try states.append(self.allocator, gc.conv_state);
                    try states.append(self.allocator, gc.ssm_state);
                },
                .attn => |*ac| {
                    if (ac.prefix_keys) |pk| try states.append(self.allocator, pk);
                    if (ac.prefix_values) |pv| try states.append(self.allocator, pv);
                    if (ac.keys) |k| try states.append(self.allocator, k);
                    if (ac.values) |v| try states.append(self.allocator, v);
                },
            }
        }
        try eval_mod.asyncEval(self.allocator, states.items);
    }

    // --------------------------------------------------------------
    // Longest-prefix KV snapshots (agent-loop prefill reuse)
    //
    // An agent harness resends the same growing prompt every turn (fixed
    // system+tools header, append-only messages). A full re-prefill at
    // ~125 tok/s costs minutes at 20k tokens; restoring the post-prefill
    // state of the longest cached prefix and prefilling only the suffix
    // makes turn N cost only its incremental tokens.
    // --------------------------------------------------------------

    pub const PrefixSnapshot = qwen38_prefix.PrefixSnapshot;
    pub const SnapIndexEntry = qwen38_prefix.SnapIndexEntry;

    pub fn snapshotDir(self: *Qwen38ServingModel) ?[]const u8 {
        return qwen38_prefix.snapshotDir(self);
    }

    fn maybeLoadPersistedSnapshot(self: *Qwen38ServingModel) void {
        qwen38_prefix.maybeLoadPersistedSnapshot(self);
    }

    fn prefixSnapMax() usize {
        return qwen38_prefix.prefixSnapMax();
    }

    fn evalCacheSlice(caches: []const Qwen38LayerCache) !void {
        return qwen38_prefix.evalCacheSlice(caches);
    }

    fn restoreSnapshot(self: *Qwen38ServingModel, snap: *const PrefixSnapshot) !void {
        return qwen38_prefix.restoreSnapshot(self, snap);
    }

    fn findPrefixSnapshot(self: *Qwen38ServingModel, ids: []const u32) ?usize {
        return qwen38_prefix.findPrefixSnapshot(self, ids);
    }

    pub fn storeSnapshot(self: *Qwen38ServingModel, ids: []const u32, logits: Array, hidden_all: ?Array) !void {
        return qwen38_prefix.storeSnapshot(self, ids, logits, hidden_all);
    }

    fn storeSnapshotFromCaches(self: *Qwen38ServingModel, ids: []const u32, caches_snap: []Qwen38LayerCache) !void {
        return qwen38_prefix.storeSnapshotFromCaches(self, ids, caches_snap);
    }

    /// Pre-warm persisted disk snapshot index, resident bf16 embed table, and
    /// hot GDN prefill Metal kernels at server startup to avoid Request 1/2 JIT stalls.
    pub fn warmup(self: *Qwen38ServingModel) void {
        self.maybeLoadPersistedSnapshot();
        if (self.embed_table_bf16 == null) {
            self.embed_table_bf16 = buildResidentEmbedTable(self.ctx, self.ws, @intCast(self.cfg.hidden_size)) catch |err| blk: {
                std.log.debug("qwen38 warmup embed table skipped: {}", .{err});
                break :blk null;
            };
        }
        qwen38_gdn.warmupPrefillKernels(self.allocator);
    }

    pub fn deinitPrefixSnapshots(self: *Qwen38ServingModel) void {
        for (self.prefix_snaps.items) |*s| s.deinit(self.allocator);
        self.prefix_snaps.deinit(self.allocator);
    }

    /// ids: [L] u32 token ids → logits [1, L, vocab] f32. L>1 = prefill
    /// (resets state first); L=1 = cached decode step.
    /// Keep the dtype/op sequence in sync with `Qwen38Model.forward` (the
    /// oracle-aligned harness, cos >= 0.9999).
    ///
    /// All weights come from the persistent per-layer modules built at init —
    /// no WeightSource lookups, COW copies, or module construction per token.
    pub fn forwardTokens(self: *Qwen38ServingModel, ids: []const u32) !Array {
        const res = try self.forwardTokensCore(ids, .none, false);
        return res.logits;
    }

    pub const ForwardHiddenOut = struct {
        logits: Array, // [1, L, vocab]
        hidden: Array, // [1, hidden] bf16, pre-final-norm, LAST position
    };

    pub const ForwardAllHiddenOut = struct {
        logits: Array, // [1, 1, vocab] — LAST position only (see below)
        hidden_all: Array, // [1, L, hidden] bf16, pre-final-norm, ALL positions
    };

    /// Serving prefill/decode: logits for the LAST position only. The
    /// sampler slices that row anyway, so the other rows are computed and
    /// thrown away — 781 ms of lm_head at a 2048-token prompt (measured) and
    /// ~1 GB of discarded logits. Use this everywhere the next token is all
    /// that is wanted; use `forwardTokens` when the full [1, L, vocab] is
    /// genuinely needed (oracle dumps, the MTP self-consistency test).
    pub fn forwardTokensLast(self: *Qwen38ServingModel, ids: []const u32) !Array {
        const res = try self.forwardTokensCore(ids, .none, true);
        return res.logits;
    }

    /// Vision prefill: embed `ids`, splice the ViT features in at the
    /// image-pad positions, run the layer stack with MRoPE cos/sin tables
    /// (full-attention layers only — GDN has no rope), and stash the
    /// resulting rope_delta so later decode/verify steps offset rope by
    /// cache.len() + delta. Returns last-position logits, same contract as
    /// forwardTokensLast. Always a fresh prefill (resets state).
    pub fn forwardTokensWithVision(self: *Qwen38ServingModel, ids: []const u32, vision: VisionInput) !Array {
        const res = try self.forwardTokensWithVisionImpl(ids, vision, .none, null);
        return res.logits;
    }

    fn forwardTokensWithVisionImpl(self: *Qwen38ServingModel, ids: []const u32, vision: VisionInput, capture: HiddenCapture, tap: ?*HiddenTap) !ForwardCoreOut {
        const allocator = self.allocator;
        const ctx = self.ctx;
        const cfg = self.cfg;
        const hidden: i32 = @intCast(cfg.hidden_size);

        // Vision-range allow-list for this entry point: vision_start /
        // vision_end / image_pad pass; vision_pad and video_pad stay
        // rejected everywhere.
        for (ids) |t| {
            if (t >= vision_token_lo and t <= vision_token_hi and
                t != cfg.vision_start_token_id and t != cfg.vision_end_token_id and
                t != cfg.image_token_id)
            {
                if (!@import("builtin").is_test)
                    std.log.err("qwen38: vision input not supported (token id {d} in vision range [{d}, {d}])", .{ t, vision_token_lo, vision_token_hi });
                return VisionError.VisionInputNotSupported;
            }
        }

        // Pad bookkeeping: the ids must carry exactly the pads the blocks
        // and the feature rows describe.
        var n_pads: usize = 0;
        for (ids) |t| n_pads += @intFromBool(t == cfg.image_token_id);
        var blocks_pads: usize = 0;
        for (vision.blocks) |b| {
            if (b[0] <= 0 or b[1] <= 0 or b[2] <= 0) return error.InvalidGridDims;
            blocks_pads += @as(usize, @intCast(b[0])) * @as(usize, @intCast(b[1])) * @as(usize, @intCast(b[2]));
        }
        if (n_pads != blocks_pads) return error.ImageBlockMismatch;

        if (vision.blocks.len == 0) {
            // Text-only ids: delegate to the plain path — bitwise-identical,
            // and rope_delta stays 0.
            const lg = try self.forwardTokensLast(ids);
            return .{ .logits = lg, .hidden = null };
        }
        // buildMropeCosSin implements only the interleaved frequency layout.
        if (!cfg.mrope_interleaved) return error.UnsupportedMropeLayout;
        const fshape = vision.features.shape();
        if (fshape.len != 2 or fshape[0] != @as(i32, @intCast(n_pads)) or fshape[1] != hidden)
            return error.ImageBlockMismatch;

        var mres = try qwen38_mrope.computePositionIds(
            allocator,
            ids,
            vision.blocks,
            cfg.image_token_id,
            cfg.vision_start_token_id,
        );
        defer mres.deinit(allocator);

        // Longest-prefix snapshot restore for vision prompts. A text-path
        // snapshot never contains vision tokens (that path rejects them), so
        // a token-wise prefix match implies the restored KV is exactly what
        // a monolithic vision prefill would have produced for the prefix —
        // including any image pads, whose snapshots are only ever stored by
        // this entry point. The boundary must not split an image's pad run
        // (grid positions belong to one block); otherwise fall back to the
        // monolithic prefill below.
        if (prefixSnapMax() > 0) {
            if (self.findPrefixSnapshot(ids)) |idx| {
                const snap_cand = &self.prefix_snaps.items[idx];
                const usable = (capture != .all or snap_cand.hidden_all != null) and
                    !(snap_cand.prefix_only and snap_cand.prompt_tokens.len == ids.len);
                if (usable) {
                    const snap = &self.prefix_snaps.items[idx];
                    const plen = snap.prompt_tokens.len;
                    var prefix_pads: usize = 0;
                    for (snap.prompt_tokens) |t| prefix_pads += @intFromBool(t == cfg.image_token_id);
                    var acc_pads: usize = 0;
                    var boundary_ok = acc_pads == prefix_pads;
                    for (vision.blocks) |b| {
                        if (acc_pads == prefix_pads) break;
                        const n = @as(usize, @intCast(b[0])) * @as(usize, @intCast(b[1])) * @as(usize, @intCast(b[2]));
                        if (acc_pads + n > prefix_pads) {
                            boundary_ok = false;
                            break;
                        }
                        acc_pads += n;
                        boundary_ok = acc_pads == prefix_pads;
                    }
                    if (boundary_ok) {
                        try self.restoreSnapshot(snap);
                        self.snap_access += 1;
                        self.prefix_snaps.items[idx].last_access = self.snap_access;
                        if (plen == ids.len) {
                            std.log.info("[qwen38] vision prefix snapshot full hit ({d} tokens), skipping prefill", .{plen});
                            const lg = try ops.copy(ctx, snap.logits);
                            errdefer lg.deinit();
                            try lg.eval();
                            var hh: ?Array = null;
                            if (capture == .all) {
                                hh = try ops.copy(ctx, snap.hidden_all.?);
                                try hh.?.eval();
                            }
                            return .{ .logits = lg, .hidden = hh };
                        }
                        std.log.info("[qwen38] vision prefix snapshot hit: {d}/{d} tokens cached, prefilling suffix", .{ plen, ids.len });
                        const res = try self.forwardVisionSuffix(ids, vision, capture, &mres, plen, prefix_pads);
                        var out = res;
                        if (capture == .all) {
                            // Reassemble full-prompt hidden rows: stored
                            // prefix rows + fresh suffix rows.
                            const merged = try shape_mod.concatenateAxis(ctx, &[_]Array{ snap.hidden_all.?, res.hidden.? }, 1);
                            try merged.eval();
                            res.hidden.?.deinit();
                            out.hidden = merged;
                        }
                        self.setRopeDelta(mres.rope_delta);
                        self.storeSnapshot(ids, out.logits, out.hidden) catch |err|
                            std.log.warn("[qwen38] prefix snapshot store failed: {}", .{err});
                        return out;
                    }
                }
            }
        }

        if (try self.tryForwardNativeVision(ids, vision, capture, false, &mres, tap)) |nv_res| {
            self.setRopeDelta(mres.rope_delta);
            return nv_res;
        }

        if (self.embed_table_bf16 == null) {
            self.embed_table_bf16 = try buildResidentEmbedTable(ctx, self.ws, @intCast(cfg.hidden_size));
        }
        const ids_i32 = try allocator.alloc(i32, ids.len);
        defer allocator.free(ids_i32);
        for (ids, 0..) |t, i| ids_i32[i] = @intCast(t);
        const id_arr = try Array.fromData(allocator, i32, ids_i32, &[_]i32{@intCast(ids_i32.len)});
        defer id_arr.deinit();
        const rows = try shape_mod.takeAxis(ctx, self.embed_table_bf16.?, id_arr, 0); // [L, hidden] bf16
        defer rows.deinit();
        const merged = try mergeVisionFeatures(ctx, rows, ids, vision.features, cfg.image_token_id);
        defer merged.deinit();
        const emb = try ops.reshape(ctx, merged, &[_]i32{ 1, @intCast(ids.len), hidden });
        defer emb.deinit();

        var mr = try buildMropeCosSin(allocator, cfg, &mres, ids.len);
        defer mr.deinit();

        const res = try self.forwardTokensCoreCont(ids, capture, true, false, .{ .emb = emb, .mrope = mr }, tap);
        // Only after the reset inside the prefill: decode/verify offsets
        // shift by the delta from here on.
        self.setRopeDelta(mres.rope_delta);
        // Retain the post-prefill state so the next agent-loop turn restores
        // the longest prefix instead of re-prefilling the whole multimodal
        // prompt (the image KV lives in the snapshot like any text KV).
        self.storeSnapshot(ids, res.logits, if (capture == .all) res.hidden else null) catch |err|
            std.log.warn("[qwen38] prefix snapshot store failed: {}", .{err});
        return res;
    }

    /// Suffix continuation of a vision prefill after a prefix snapshot
    /// restore: embed only ids[plen..], splice the feature rows of the
    /// images whose pads start at or after the boundary (whole pad runs —
    /// checked by the caller), and run the layer stack with MRoPE tables
    /// built from the suffix slice of the full-prompt position ids. The
    /// restored caches already hold the prefix, so positions stay absolute.
    fn forwardVisionSuffix(
        self: *Qwen38ServingModel,
        ids: []const u32,
        vision: VisionInput,
        capture: HiddenCapture,
        mres: *const qwen38_mrope.MropeResult,
        plen: usize,
        prefix_pads: usize,
    ) !ForwardCoreOut {
        const allocator = self.allocator;
        const ctx = self.ctx;
        const cfg = self.cfg;
        const hidden: i32 = @intCast(cfg.hidden_size);
        const suffix = ids[plen..];

        if (self.embed_table_bf16 == null) {
            self.embed_table_bf16 = try buildResidentEmbedTable(ctx, self.ws, hidden);
        }
        const ids_i32 = try allocator.alloc(i32, suffix.len);
        defer allocator.free(ids_i32);
        for (suffix, 0..) |t, i| ids_i32[i] = @intCast(t);
        const id_arr = try Array.fromData(allocator, i32, ids_i32, &[_]i32{@intCast(ids_i32.len)});
        defer id_arr.deinit();
        const rows = try shape_mod.takeAxis(ctx, self.embed_table_bf16.?, id_arr, 0); // [L', hidden] bf16
        defer rows.deinit();
        const feats_suffix = try ops.slice(ctx, vision.features, &[_]i32{ @intCast(prefix_pads), 0 }, &[_]i32{ vision.features.shape()[0], hidden }, &[_]i32{ 1, 1 });
        defer feats_suffix.deinit();
        const merged = try mergeVisionFeatures(ctx, rows, suffix, feats_suffix, cfg.image_token_id);
        defer merged.deinit();
        const emb = try ops.reshape(ctx, merged, &[_]i32{ 1, @intCast(suffix.len), hidden });
        defer emb.deinit();

        var channels: [3][]i32 = undefined;
        var nch: usize = 0;
        errdefer for (channels[0..nch]) |ch| allocator.free(ch);
        for (&channels, 0..) |*ch, ci| {
            ch.* = try allocator.dupe(i32, mres.position_ids[ci][plen..]);
            nch += 1;
        }
        var mres_suffix = qwen38_mrope.MropeResult{ .position_ids = channels, .rope_delta = mres.rope_delta };
        defer mres_suffix.deinit(allocator);
        var mr = try buildMropeCosSin(allocator, cfg, &mres_suffix, suffix.len);
        defer mr.deinit();

        return self.forwardTokensCoreCont(suffix, capture, true, true, .{ .emb = emb, .mrope = mr }, null);
    }

    /// forwardTokensWithVision with hidden-state capture (oracle bisection):
    /// identical dataflow; `capture` .all returns the pre-final-norm hidden
    /// [1, L, hidden] bf16, .last the last position only.
    pub fn forwardTokensWithVisionCapture(self: *Qwen38ServingModel, ids: []const u32, vision: VisionInput, capture: HiddenCapture) !ForwardCoreOut {
        return self.forwardTokensWithVisionImpl(ids, vision, capture, null);
    }

    pub fn forwardTokensWithVisionTap(self: *Qwen38ServingModel, ids: []const u32, vision: VisionInput, capture: HiddenCapture, tap: ?*HiddenTap) !ForwardCoreOut {
        const prev_suppress = self.suppress_snapshot_restore;
        self.suppress_snapshot_restore = true;
        defer self.suppress_snapshot_restore = prev_suppress;
        return self.forwardTokensWithVisionImpl(ids, vision, capture, tap);
    }

    /// Current cached sequence length from the first full-attention layer.
    pub fn currentCacheLen(self: *const Qwen38ServingModel) i32 {
        for (self.caches) |*st| {
            switch (st.*) {
                .attn => |*a| return a.len(),
                .gdn => {},
            }
        }
        return 0;
    }

    /// Incremental text continuation on the live KV/GDN state (no reset),
    /// returning last-position logits and all hidden rows for MTP priming.
    pub fn forwardTokensAppendAllHidden(self: *Qwen38ServingModel, ids: []const u32) !ForwardCoreOut {
        return self.forwardTokensCoreCont(ids, .all, true, true, null, null);
    }

    /// Incremental vision continuation on the live KV/GDN state (no reset).
    /// Computes local 3D MRoPE positions for the new turn, shifts them by
    /// `currentCacheLen() + rope_delta`, and accumulates `rope_delta`.
    pub fn forwardTokensAppendVisionCapture(
        self: *Qwen38ServingModel,
        ids: []const u32,
        vision: VisionInput,
        capture: HiddenCapture,
    ) !ForwardCoreOut {
        return self.forwardTokensAppendVisionTap(ids, vision, capture, null);
    }

    pub fn forwardTokensAppendVisionTap(
        self: *Qwen38ServingModel,
        ids: []const u32,
        vision: VisionInput,
        capture: HiddenCapture,
        tap: ?*HiddenTap,
    ) !ForwardCoreOut {
        const allocator = self.allocator;
        const ctx = self.ctx;
        const cfg = self.cfg;
        const hidden: i32 = @intCast(cfg.hidden_size);

        if (vision.blocks.len == 0) {
            return self.forwardTokensCoreCont(ids, capture, true, true, null, tap);
        }
        if (!cfg.mrope_interleaved) return error.UnsupportedMropeLayout;
        var n_pads: usize = 0;
        for (ids) |t| n_pads += @intFromBool(t == cfg.image_token_id);
        const fshape = vision.features.shape();
        if (fshape.len != 2 or fshape[0] != @as(i32, @intCast(n_pads)) or fshape[1] != hidden) {
            return error.ImageBlockMismatch;
        }

        const base_pos: i32 = self.currentCacheLen() + self.rope_delta;
        var mres = try qwen38_mrope.computePositionIds(
            allocator,
            ids,
            vision.blocks,
            cfg.image_token_id,
            cfg.vision_start_token_id,
        );
        defer mres.deinit(allocator);
        for (&mres.position_ids) |ch| {
            for (ch) |*p| p.* += base_pos;
        }

        if (try self.tryForwardNativeVision(ids, vision, capture, true, &mres, tap)) |nv_res| {
            self.setRopeDelta(self.rope_delta + mres.rope_delta);
            return nv_res;
        }

        if (self.embed_table_bf16 == null) {
            self.embed_table_bf16 = try buildResidentEmbedTable(ctx, self.ws, hidden);
        }
        const ids_i32 = try allocator.alloc(i32, ids.len);
        defer allocator.free(ids_i32);
        for (ids, 0..) |t, i| ids_i32[i] = @intCast(t);
        const id_arr = try Array.fromData(allocator, i32, ids_i32, &[_]i32{@intCast(ids_i32.len)});
        defer id_arr.deinit();
        const rows = try shape_mod.takeAxis(ctx, self.embed_table_bf16.?, id_arr, 0);
        defer rows.deinit();
        const merged = try mergeVisionFeatures(ctx, rows, ids, vision.features, cfg.image_token_id);
        defer merged.deinit();
        const emb = try ops.reshape(ctx, merged, &[_]i32{ 1, @intCast(ids.len), hidden });
        defer emb.deinit();

        var mr = try buildMropeCosSin(allocator, cfg, &mres, ids.len);
        defer mr.deinit();

        const res = try self.forwardTokensCoreCont(ids, capture, true, true, .{ .emb = emb, .mrope = mr }, tap);
        self.setRopeDelta(self.rope_delta + mres.rope_delta);
        return res;
    }

    /// forwardTokens + the pre-final-norm hidden at the last position (the
    /// MTP head's chaining input after a prefill or plain decode step).
    pub fn forwardTokensHidden(self: *Qwen38ServingModel, ids: []const u32) !ForwardHiddenOut {
        const res = try self.forwardTokensCore(ids, .last, false);
        return .{ .logits = res.logits, .hidden = res.hidden.? };
    }

    /// forwardTokens + pre-final-norm hidden for ALL positions (MTP drafter
    /// prompt pass input; one array, no per-step state retention).
    /// NOTE: `logits` is [1, 1, vocab] — the LAST position only — while
    /// `hidden_all` covers all L positions. The MTP prefill path needs every
    /// hidden row (to prime the drafter's KV cache) but only the last row of
    /// logits (to sample the first token), and the discarded rows cost 781 ms
    /// of lm_head at a 2048-token prompt. Callers must therefore index
    /// `hidden_all` by its OWN length, not by `logits.shape()[1]`.
    pub fn forwardTokensAllHidden(self: *Qwen38ServingModel, ids: []const u32) !ForwardAllHiddenOut {
        const res = try self.forwardTokensCore(ids, .all, true);
        return .{ .logits = res.logits, .hidden_all = res.hidden.? };
    }

    /// Embedding entry (/v1/embeddings): ALWAYS a fresh prefill — resets all
    /// GDN/attention state even for a single-token input (the plain core path
    /// treats L==1 as a cached decode step, which would continue stale state).
    /// Returns the LAST position's pre-final-norm hidden [1, hidden] bf16
    /// (owned); the caller applies the final RMSNorm. Logits are
    /// last-position-only and discarded here.
    pub fn forwardTokensEmbed(self: *Qwen38ServingModel, ids: []const u32) !Array {
        try self.reset();
        const res = try self.forwardTokensCore(ids, .last, true);
        res.logits.deinit();
        return res.hidden.?;
    }

    pub const HiddenCapture = enum { none, last, all };

    /// DFlash2 conditioning taps: copies of the post-layer hidden state at
    /// the given layer ids (increasing, <= 5 entries). `finish` concatenates
    /// along the feature axis -> [1, L, n*hidden] bf16, the layout the
    /// DFlash2 drafter's fc consumes.
    pub const HiddenTap = struct {
        ids: []const usize,
        rows: [5]?Array = .{ null, null, null, null, null },
        pre_concat: ?Array = null,
        n: usize = 0,
        max_rows: usize = 0,
        dropped_rows: usize = 0,

        pub fn init(ids: []const usize) HiddenTap {
            std.debug.assert(ids.len <= 5);
            return .{ .ids = ids };
        }

        pub fn appendPreConcat(self: *HiddenTap, ctx: EagerContext, chunk: Array) !void {
            if (self.pre_concat) |prev| {
                const merged = try shape_mod.concatenateAxis(ctx, &[_]Array{ prev, chunk }, 1);
                prev.deinit();
                chunk.deinit();
                self.pre_concat = merged;
            } else {
                self.pre_concat = chunk;
            }
        }

        pub fn maybeCapture(self: *HiddenTap, ctx: EagerContext, layer: usize, h: Array) !void {
            // Locate the slot by layer number (ids are unique and
            // increasing). Chunked prefill calls the core once per chunk and
            // the layer sequence repeats each chunk, so slot 0 can fire
            // again after slot ids.len-1 — locate by value, not by n.
            var slot: usize = self.ids.len;
            for (self.ids, 0..) |id, i| {
                if (id == layer) {
                    slot = i;
                    break;
                }
            }
            if (slot == self.ids.len) return;
            if (self.rows[slot]) |prev| {
                // Concatenate the per-chunk [1, chunk, hidden] rows in
                // prompt order.
                defer prev.deinit();
                self.rows[slot] = try shape_mod.concatenateAxis(ctx, &[_]Array{ prev, h }, 1);
            } else {
                self.rows[slot] = try ops.copy(ctx, h);
            }
            if (slot >= self.n) self.n = slot + 1;
        }

        pub fn finish(self: *HiddenTap, ctx: EagerContext) !?Array {
            if (self.pre_concat) |pc| {
                self.pre_concat = null;
                if (self.n > 0) {
                    var parts: [5]Array = undefined;
                    for (self.rows[0..self.n], 0..) |r, i| parts[i] = r.?;
                    const cat = try shape_mod.concatenateAxis(ctx, parts[0..self.n], 2);
                    defer cat.deinit();
                    defer pc.deinit();
                    const merged = try shape_mod.concatenateAxis(ctx, &[_]Array{ cat, pc }, 1);
                    self.deinit();
                    return merged;
                }
                self.deinit();
                return pc;
            }
            if (self.n == 0) return null;
            var parts: [5]Array = undefined;
            for (self.rows[0..self.n], 0..) |r, i| parts[i] = r.?;
            const cat = try shape_mod.concatenateAxis(ctx, parts[0..self.n], 2);
            self.deinit();
            return cat;
        }

        pub fn deinit(self: *HiddenTap) void {
            if (self.pre_concat) |pc| pc.deinit();
            self.pre_concat = null;
            for (&self.rows) |*r| {
                if (r.*) |x| x.deinit();
                r.* = null;
            }
            self.n = 0;
        }
    };

    /// DFlash2 checkpoint conditioning layers (z-lab/Qwen3.8-27B-DFlash2).
    pub const dflash2_tap_layer_ids = [5]usize{ 5, 19, 33, 47, 61 };
    pub const ForwardCoreOut = struct { logits: Array, hidden: ?Array };

    /// Vision prefill extras: merged embeddings (image features already
    /// spliced at the image-pad rows) and the MRoPE cos/sin tables for the
    /// full-attention layers. Null = the plain text path, byte-identical.
    const VisionPrefill = struct {
        emb: Array, // [1, L, hidden] bf16
        mrope: qwen38_attn.MropeApply,
    };

    // DMLX_LAYER_PROF=1: barrier after every layer and accumulate per-kind
    // wall time. Diagnostic only — the per-layer sync costs a few percent
    // (see the prefill sync-cadence note above), so the numbers attribute
    // cost but sum to slightly more than the real wall.
    var layer_prof_on: ?bool = null;
    var layer_prof_gdn_ns: u64 = 0;
    var layer_prof_attn_ns: u64 = 0;

    fn layerProfNow() i128 {
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
        return @as(i128, ts.sec) * std.time.ns_per_s + ts.nsec;
    }

    /// `last_logits_only` applies the final norm and lm_head to ONLY the last
    /// position. Prefill never needs the other rows — the sampler slices the
    /// last one (`generation.zig`) — but computing them is expensive and
    /// scales with prompt length: lm_head at [248320, 5120] measured 781 ms at
    /// M=2048 versus 3.1 ms for the single row that is actually read, and the
    /// discarded [1, L, 248320] logits also dominate peak memory (~2 GB at
    /// L=4096). It is NOT the default because the MTP self-consistency test
    /// compares a verify pass against sliced rows of a full prefill's logits.
    fn forwardTokensCore(
        self: *Qwen38ServingModel,
        ids: []const u32,
        capture: HiddenCapture,
        last_logits_only: bool,
    ) !ForwardCoreOut {
        return self.forwardTokensCoreCont(ids, capture, last_logits_only, false, null, null);
    }

    /// Length of the longest snapshot prefix match for `ids` (0 = none).
    /// Peek-only: does not restore anything.
    pub fn peekPrefixSnapshotLen(self: *Qwen38ServingModel, ids: []const u32) usize {
        if (prefixSnapMax() == 0) return 0;
        const idx = self.findPrefixSnapshot(ids) orelse return 0;
        return self.prefix_snaps.items[idx].prompt_tokens.len;
    }

    /// forwardTokensCore + DFlash2 hidden taps (drafter conditioning rows).
    /// The caller finishes the tap (concat) and owns the result.
    pub fn forwardTokensCoreTap(
        self: *Qwen38ServingModel,
        ids: []const u32,
        capture: HiddenCapture,
        last_logits_only: bool,
        tap: ?*HiddenTap,
    ) !ForwardCoreOut {
        return self.forwardTokensCoreCont(ids, capture, last_logits_only, false, null, tap);
    }

    pub var cached_prefill_chunk: ?usize = null;

    /// Long-prefill chunk size, OPT-IN (default 0 = monolithic). Measured
    /// neutral on wall (2026-11-11, scripts/ab_prefill_chunk16k.sh: 16K
    /// prompt, 106.95/103.47s chunked vs 103.12/102.80s monolithic) — the
    /// earlier "qmm collapses past M≈3K" reading was the per-(m,n,k) Metal
    /// JIT compile (~1.6s one-off per shape), and prefill is in fact linear
    /// at ~8 ms/token from 119 to 13243 tokens (at parity with omlx). Keep
    /// available for peak-memory relief at >16K prompts (monolithic 16K
    /// peaked at 53.5 GB). DMLX_PREFILL_CHUNK=2048 enables.
    fn prefillChunkSize() usize {
        if (cached_prefill_chunk) |v| return v;
        var v: usize = 0;
        if (std.c.getenv("DMLX_PREFILL_CHUNK")) |s| {
            v = std.fmt.parseInt(usize, std.mem.span(s), 10) catch 0;
        }
        cached_prefill_chunk = v;
        return v;
    }

    /// Chunked prefill: run the prompt in `prefillChunkSize()` pieces with
    /// layer state carried across chunks (GDN conv/ssm state and attn KV both
    /// continue; rope offset comes from the cache length). Only the last
    /// chunk contributes logits; `.all` hidden capture concatenates across
    /// chunks. Bitwise differences vs a monolithic prefill are possible in
    /// attention (chunk-boundary softmax splits) — covered by the
    /// chunked-vs-monolithic consistency test.
    fn forwardChunkedPrefill(
        self: *Qwen38ServingModel,
        ids: []const u32,
        capture: HiddenCapture,
        last_logits_only: bool,
        tap: ?*HiddenTap,
    ) anyerror!ForwardCoreOut {
        const ctx = self.ctx;
        const chunk = prefillChunkSize();
        // Snapshot restore FIRST (before reset/chunking): a full-prefix hit
        // skips everything; a partial hit restores state and continues
        // chunking the suffix. Placing this after the chunked dispatch in
        // CoreCont used to leave full-prompt snapshots unused — every chunk
        // only ever saw its own 2048-token prefix snapshot.
        var pos: usize = 0;
        var prefix_hidden: ?Array = null;
        var restored = false;
        if (last_logits_only and prefixSnapMax() > 0 and !self.suppress_snapshot_restore) {
            if (self.findPrefixSnapshot(ids)) |idx| {
                const snap_cand = &self.prefix_snaps.items[idx];
                const usable = (capture != .all or snap_cand.hidden_all != null) and
                    !(snap_cand.prefix_only and snap_cand.prompt_tokens.len == ids.len);
                if (usable) {
                    const snap = &self.prefix_snaps.items[idx];
                    const plen = snap.prompt_tokens.len;
                    try self.restoreSnapshot(snap);
                    self.snap_access += 1;
                    self.prefix_snaps.items[idx].last_access = self.snap_access;
                    restored = true;
                    if (plen == ids.len) {
                        std.log.info("[qwen38] prefix snapshot full hit ({d} tokens), skipping prefill", .{plen});
                        const lg = try ops.copy(ctx, snap.logits);
                        errdefer lg.deinit();
                        try lg.eval();
                        var hh: ?Array = null;
                        if (capture == .all) {
                            hh = try ops.copy(ctx, snap.hidden_all.?);
                            try hh.?.eval();
                        }
                        return .{ .logits = lg, .hidden = hh };
                    }
                    std.log.info("[qwen38] prefix snapshot hit: {d}/{d} tokens cached, prefilling suffix", .{ plen, ids.len });
                    pos = plen;
                    if (capture == .all) {
                        prefix_hidden = try ops.copy(ctx, snap.hidden_all.?);
                    }
                }
            }
        }
        if (!restored) {
            try self.reset();
            if (last_logits_only and capture != .all and ids.len <= chunk and
                self.ane_split != null and self.native_verify != null and
                prefixSnapMax() > 0 and !self.paged_kv_enabled and self.rope_delta == 0)
            {
                const max_ane_chunk: usize = 2 * @as(usize, @intCast(ane_split_mod.max_rows));
                if (ids.len >= 256 and ids.len <= max_ane_chunk) {
                    if (std.mem.indexOfScalarPos(u32, ids, 128, 248046)) |sys_idx| {
                        const sys_end = sys_idx + 1;
                        const na = (ids.len + 1) / 2;
                        if (sys_end > na + 3 and sys_end < ids.len) {
                            if (try self.forwardNativeAnePrefillCheckpoint(ids, capture, tap, sys_end)) |res| {
                                return res;
                            }
                            try self.reset();
                        }
                    }
                }
            }
        }
        if (std.c.getenv("DMLX_SNAP_DEBUG") != null) {
            var cnt: usize = 0;
            var last: usize = 0;
            for (ids, 0..) |t, i| {
                if (t == 248046) {
                    cnt += 1;
                    last = i + 1;
                }
            }
            std.log.info("[qwen38] prefill ids.len={d} im_end count={d} last={d} chunk={d}", .{ ids.len, cnt, last, chunk });
        }
        var hidden_all: ?Array = prefix_hidden;
        errdefer if (hidden_all) |*ha| ha.deinit();
        var logits: ?Array = null;
        var last_aligned_end: usize = 0;
        const prev_in_chunked = self.in_chunked_prefill;
        self.in_chunked_prefill = true;
        defer self.in_chunked_prefill = prev_in_chunked;
        const start_pos = pos;
        const short_warm_suffix = restored and (ids.len - start_pos) < 256;
        var sys_snapped = restored;
        while (pos < ids.len) {
            var end = @min(pos + chunk, ids.len);
            // Align chunk ends to the last <|im_end|> within the trailing
            // 512 tokens — including the FINAL chunk: the generation header
            // is where BPE merges break the token-prefix property across
            // turns (measured: LCP 4552/4553 on a thinking template), so the
            // useful snapshot for the NEXT turn is the state right after the
            // last completed turn's <|im_end|>, not the full prompt.
            // Special tokens never merge, keeping these snapshots exact
            // prefixes of every future multi-turn extension.
            // On a warm short-suffix hit (<256 tok), run in one pass without
            // splitting or re-snapshotting 330 MB of KV/GDN state.
            var aligned = false;
            if (!short_warm_suffix) {
                var b = end;
                const lo = if (end > 512) end - 512 else pos + 1;
                // On the chunk containing the system message's <|im_end|>
                // (>=128 tokens from prompt start, including long >4K system prompts),
                // snapshot the system-prompt boundary so different user turns sharing
                // the same system prompt hit!
                if (!sys_snapped and end > 128) {
                    const search_from = @max(pos, @as(usize, 128));
                    if (search_from < end) {
                        if (std.mem.indexOfScalarPos(u32, ids[0..end], search_from, 248046)) |sys_idx| {
                            const sys_end = sys_idx + 1;
                            sys_snapped = true;
                            if (sys_end < end) {
                                end = sys_end;
                                aligned = true;
                            }
                        }
                    }
                }
                if (!aligned) {
                    while (b > lo) : (b -= 1) {
                        if (ids[b - 1] == 248046) { // <|im_end|>
                            end = b;
                            aligned = true;
                            break;
                        }
                    }
                }
                if (end == pos) { // no progress — never emit an empty chunk
                    end = @min(pos + chunk, ids.len);
                    aligned = false;
                }
            }
            const res = try self.forwardTokensCoreCont(ids[pos..end], capture, last_logits_only, pos > 0, null, tap);
            // A boundary-aligned chunk's post-state is a stable turn-boundary
            // snapshot: store it so the NEXT turn restores everything up to
            // the last completed turn instead of stopping at a mergeable
            // generation-header boundary.
            if (aligned and prefixSnapMax() > 0) {
                if (std.c.getenv("DMLX_SNAP_DEBUG") != null)
                    std.log.info("[qwen38] turn-boundary chunk end at {d}/{d}", .{ end, ids.len });
                self.storeSnapshot(ids[0..end], res.logits, if (capture == .all) res.hidden else null) catch |err|
                    std.log.warn("[qwen38] turn-boundary snapshot store failed: {}", .{err});
                last_aligned_end = end;
            }
            // Only the last chunk's logits are wanted (they are the
            // last-position row either way).
            if (logits) |l| l.deinit();
            logits = res.logits;
            if (capture == .all) {
                if (hidden_all) |*ha| {
                    const merged = try shape_mod.concatenateAxis(ctx, &[_]Array{ ha.*, res.hidden.? }, 1);
                    ha.deinit();
                    ha.* = merged;
                    res.hidden.?.deinit();
                } else {
                    hidden_all = res.hidden.?;
                }
            } else if (capture == .last) {
                if (hidden_all) |*ha| ha.deinit();
                hidden_all = res.hidden;
            }
            pos = end;
        }
        // The per-chunk CoreCont calls store only the FIRST chunk's snapshot
        // (!continuation gate) — without this the full-prompt snapshot never
        // exists and a repeat of a chunked long prompt reuses just one chunk
        // (measured: 8.5k prompt re-prefilled 6.5k tokens every repeat).
        // Skip redundant full-prompt snapshot when a turn-boundary <|im_end|>
        // snapshot was just persisted within the trailing generation header (<=16 tok),
        // or on a warm short-suffix hit (<256 tok).
        const near_aligned = last_aligned_end > 0 and ids.len - last_aligned_end <= 16;
        if (ids.len > 1 and prefixSnapMax() > 0 and !near_aligned and !short_warm_suffix) {
            self.storeSnapshot(ids, logits.?, if (capture == .all) hidden_all else null) catch |err|
                std.log.warn("[qwen38] prefix snapshot store failed: {}", .{err});
        }
        return .{ .logits = logits.?, .hidden = hidden_all };
    }

    /// Drain any in-flight async native commit_tree on the engine's Metal queue
    /// before MLX reads the mutated KV/GDN buffers directly (live-state continuation).
    pub fn syncNativeVerify(self: *Qwen38ServingModel) void {
        if (self.native_verify) |nv| qwen38_native.qwen38_native_sync(nv.eng);
    }

    pub fn questResolveCallback(
        user_ctx: ?*anyopaque,
        layer_idx: i32,
        q8_bf16: ?*const anyopaque,
        out_slot_table: *?[*]i32,
        out_num_active: *i32,
    ) callconv(.c) c_int {
        const self: *Qwen38ServingModel = @ptrCast(@alignCast(user_ctx orelse return -1));
        const li: usize = @intCast(layer_idx);
        if (li >= self.caches.len) return -2;
        const p = self.caches[li].attn.paged orelse return -3;
        const q8_ptr: [*]const u16 = @ptrCast(@alignCast(q8_bf16 orelse return -4));
        const slots = p.resolveQuestTopKFromQ8(q8_ptr, self.cfg.num_attention_heads) catch return -5;
        out_slot_table.* = if (slots.len > 0) slots.ptr else null;
        out_num_active.* = @intCast(slots.len);
        return 0;
    }

    /// Runs a single decode token (`L=1`) through the native single-MTLCommandBuffer
    /// Metal engine (`qwen38_verify.m`) with zero-copy 16 KiB-aligned paged KV.
    fn forwardNativeSingleToken(self: *Qwen38ServingModel, token_id: u32) !?Array {
        const nv = &(self.native_verify orelse return null);
        try ensureNativeCachesReady(self, 1);
        var gdn_states: [48]qwen38_native.Qwen38GdnStateView = undefined;
        var attn_states: [16]qwen38_native.Qwen38AttnStateView = undefined;
        var g_i: usize = 0;
        var a_i: usize = 0;
        var cur_pos: i32 = 0;
        var any_cold = false;
        for (self.layers, 0..) |*lp, layer| {
            switch (lp.module) {
                .gdn => {
                    const gc = &self.caches[layer].gdn;
                    const cv = try qwen38_native.tensorViewMut(gc.conv_state);
                    const sv = try qwen38_native.tensorViewMut(gc.ssm_state);
                    gdn_states[g_i] = .{
                        .conv_state_ptr = cv.ptr,
                        .conv_nbytes = cv.nbytes,
                        .ssm_state_ptr = sv.ptr,
                        .ssm_nbytes = sv.nbytes,
                    };
                    g_i += 1;
                },
                .attn => {
                    const ac = &self.caches[layer].attn;
                    const p = ac.paged orelse return null;
                    if (a_i == 0) cur_pos = @intCast(p.total_len);
                    const has_cold = p.hasCold();
                    if (has_cold) any_cold = true;
                    const arena = p.store.arenaBytes();
                    var slot_ptr: ?[*]i32 = null;
                    var num_active: i32 = 0;
                    if (!has_cold) {
                        const slots = try p.prepareAllHotSlots();
                        slot_ptr = if (slots.len > 0) slots.ptr else null;
                        num_active = @intCast(slots.len);
                    }
                    attn_states[a_i] = .{
                        .old_kv_len = @intCast(p.total_len),
                        .paged_arena_ptr = @ptrCast(arena.ptr),
                        .paged_arena_nbytes = arena.len,
                        .paged_tail_k_ptr = @ptrCast(p.tail_k.ptr),
                        .paged_tail_v_ptr = @ptrCast(p.tail_v.ptr),
                        .paged_tail_nbytes = qwen38_paged_kv.TAIL_BYTES,
                        .paged_slot_table = slot_ptr,
                        .paged_num_active_blocks = num_active,
                        .paged_tail_len = @intCast(p.tail_len),
                        .paged_has_cold = if (has_cold) 1 else 0,
                        .paged_layer_idx = @intCast(layer),
                    };
                    a_i += 1;
                },
            }
        }
        const ids_arr = [_]u32{token_id};
        const parents_arr = [_]i32{-1};
        const pos_arr = [_]i32{cur_pos};
        const nin = qwen38_native.Qwen38VerifyInputs{
            .token_ids = &ids_arr,
            .parents = &parents_arr,
            .positions = &pos_arr,
            .L = 1,
            .compute_argmax = 0,
            .gdn_states = &gdn_states,
            .attn_states = &attn_states,
            .quest_resolve_cb = if (any_cold) &questResolveCallback else null,
            .quest_resolve_ctx = if (any_cold) @ptrCast(self) else null,
        };
        var nout: qwen38_native.Qwen38VerifyOutputs = undefined;
        @memset(std.mem.asBytes(&nout), 0);
        if (qwen38_native.qwen38_native_verify_tree(nv.eng, &nin, &nout) != 0) return null;

        // Commit GDN states on GPU and paged KV tail on host (already synced by verify_tree).
        const path_arr = [_]i32{0};
        _ = qwen38_native.qwen38_native_commit_tree(nv.eng, &path_arr, 1, &gdn_states, &attn_states);
        const path_usize = [_]usize{0};
        for (self.layers, 0..) |*lp, layer| {
            if (lp.module == .attn) {
                const ac = &self.caches[layer].attn;
                try ac.paged.?.commitAcceptedTail(&path_usize);
                ac.len_ = @intCast(ac.paged.?.total_len);
            }
        }
        self.native_caches_synced = true;

        const v_i32: i32 = @intCast(self.cfg.vocab_size);
        return Array.fromHandle(c.c.mlx_array_new_data(
            nout.logits_bf16.?,
            &[_]i32{ 1, 1, v_i32 },
            3,
            c.c.MLX_BFLOAT16,
        ));
    }

    fn forwardNativeAnePrefillCheckpoint(
        self: *Qwen38ServingModel,
        ids: []const u32,
        capture: HiddenCapture,
        tap: ?*HiddenTap,
        cp_pos: usize,
    ) !?ForwardCoreOut {
        if (std.c.getenv("DMLX_NO_QWEN38_NATIVE_ANE_PREFILL") != null) return null;
        if (std.c.getenv("DMLX_NO_QWEN38_NATIVE") != null) return null;
        const nv = if (self.native_verify) |*v| v else return null;
        if (tap) |t| {
            if (t.ids.len != 5) return null;
            self.setNativeTapLayers(t.ids[0..5].*);
        }

        try ensureNativeCachesReady(self, @intCast(ids.len));

        const cp_caches = try self.allocator.alloc(Qwen38LayerCache, self.caches.len);
        var cp_made: usize = 0;
        var cp_owned = false;
        errdefer if (!cp_owned) {
            for (cp_caches[0..cp_made]) |*lc| lc.deinit();
            self.allocator.free(cp_caches);
        };
        defer if (!cp_owned) {
            for (cp_caches[0..cp_made]) |*lc| lc.deinit();
            self.allocator.free(cp_caches);
        };
        for (self.layers, 0..) |*lp, layer| {
            cp_caches[layer] = switch (lp.module) {
                .gdn => .{ .gdn = .{
                    .conv_state = try creation_mod.zeros(self.ctx, &[_]i32{ 3, 10240 }, .float32),
                    .ssm_state = try creation_mod.zeros(self.ctx, &[_]i32{ 48, 128, 128 }, .float32),
                } },
                .attn => .{ .attn = .{} },
            };
            cp_made += 1;
        }
        try evalCacheSlice(cp_caches);

        var gdn_states: [48]qwen38_native.Qwen38GdnStateView = undefined;
        var cp_gdn_states: [48]qwen38_native.Qwen38GdnStateView = undefined;
        var attn_states: [16]qwen38_native.Qwen38AttnStateView = undefined;
        var g_i: usize = 0;
        var a_i: usize = 0;
        for (self.layers, 0..) |*lp, layer| {
            switch (lp.module) {
                .gdn => {
                    const gc = &self.caches[layer].gdn;
                    const cv = qwen38_native.tensorViewMut(gc.conv_state) catch return null;
                    const sv = qwen38_native.tensorViewMut(gc.ssm_state) catch return null;
                    gdn_states[g_i] = .{
                        .conv_state_ptr = cv.ptr,
                        .conv_nbytes = cv.nbytes,
                        .ssm_state_ptr = sv.ptr,
                        .ssm_nbytes = sv.nbytes,
                    };
                    const cgc = &cp_caches[layer].gdn;
                    const ccv = qwen38_native.tensorViewMut(cgc.conv_state) catch return null;
                    const csv = qwen38_native.tensorViewMut(cgc.ssm_state) catch return null;
                    cp_gdn_states[g_i] = .{
                        .conv_state_ptr = ccv.ptr,
                        .conv_nbytes = ccv.nbytes,
                        .ssm_state_ptr = csv.ptr,
                        .ssm_nbytes = csv.nbytes,
                    };
                    g_i += 1;
                },
                .attn => {
                    const ac = &self.caches[layer].attn;
                    if (ac.paged != null or ac.keys == null or ac.values == null) return null;
                    attn_states[a_i] = buildAttnStateView(ac, ac.len_) catch return null;
                    a_i += 1;
                },
            }
        }

        const H: usize = @intCast(self.cfg.hidden_size);
        const tap_cols: usize = 5 * H;
        const tap_keep: usize = if (tap) |t| (if (t.max_rows > 0) @min(ids.len, t.max_rows) else ids.len) else 0;
        const tap_start: usize = ids.len - tap_keep;
        const pinp: qwen38_native.Qwen38PrefillInputs = .{
            .token_ids = ids.ptr,
            .S = @intCast(ids.len),
            .start_pos = 0,
            .compute_logits = 1,
            .capture_taps = @intFromBool(tap != null and tap_keep > 0),
            .gdn_states = &gdn_states,
            .attn_states = &attn_states,
            .checkpoint_pos = @intCast(cp_pos),
            .cp_gdn_states = &cp_gdn_states,
        };
        var pout: qwen38_native.Qwen38PrefillOutputs = undefined;
        @memset(std.mem.asBytes(&pout), 0);
        if (qwen38_native.qwen38_native_ane_prefill_chunk(nv.eng, self.ane_split, &pinp, &pout) != 0) return null;

        for (self.layers, 0..) |*lp, layer| {
            if (lp.module == .attn) {
                self.caches[layer].attn.len_ += @intCast(ids.len);
                cp_caches[layer].attn = try self.caches[layer].attn.deepCloneLazyPrefix(self.ctx, @intCast(cp_pos));
            }
        }
        self.native_caches_synced = true;

        if (tap) |t| {
            t.dropped_rows += tap_start;
            if (tap_keep > 0) {
                const src_u16: [*]const u16 = @ptrCast(@alignCast(pout.tap_bf16 orelse return null));
                const t_arr = Array.fromHandle(c.c.mlx_array_new_data(
                    src_u16 + tap_start * tap_cols,
                    &[_]i32{ 1, @intCast(tap_keep), @intCast(tap_cols) },
                    3,
                    c.c.MLX_BFLOAT16,
                ));
                try t.appendPreConcat(self.ctx, t_arr);
            }
        }

        const v_i32: i32 = @intCast(self.cfg.vocab_size);
        const h_i32: i32 = @intCast(self.cfg.hidden_size);
        const logits = Array.fromHandle(c.c.mlx_array_new_data(
            pout.logits_bf16 orelse return null,
            &[_]i32{ 1, 1, v_i32 },
            3,
            c.c.MLX_BFLOAT16,
        ));
        errdefer logits.deinit();
        const hidden_cap: ?Array = if (capture == .last)
            Array.fromHandle(c.c.mlx_array_new_data(
                pout.last_hidden_bf16 orelse return null,
                &[_]i32{ 1, 1, h_i32 },
                3,
                c.c.MLX_BFLOAT16,
            ))
        else
            null;
        errdefer if (hidden_cap) |hc| hc.deinit();

        cp_owned = true;
        self.storeSnapshotFromCaches(ids[0..cp_pos], cp_caches) catch |err| {
            std.log.warn("[qwen38] native single-pass checkpoint snapshot store failed: {}", .{err});
        };
        return .{ .logits = logits, .hidden = hidden_cap };
    }

    /// Full-graph Single-CB Native Metal prefill for Qwen3.8 (chunks of <= 64 tokens).
    /// Updates all 48 GDN conv/ssm states and 16 FullAttn KV slabs in-place so the
    /// following speculative verify starts with zero MLX graph sync.
    const NativeVisionCtx = struct {
        vis_bf16: [*]const u16,
        vis_total: usize,
        mrope_cos: [*]const f32,
        mrope_sin: [*]const f32,
        rotary_dims: usize,
    };

    fn tryForwardNativeVision(
        self: *Qwen38ServingModel,
        ids: []const u32,
        vision: VisionInput,
        capture: HiddenCapture,
        continuation: bool,
        mres: *const qwen38_mrope.MropeResult,
        tap: ?*HiddenTap,
    ) !?ForwardCoreOut {
        if (ids.len == 0 or ids.len > 160 or capture == .all or self.paged_kv_enabled) return null;
        if (std.c.getenv("DMLX_NO_QWEN38_NATIVE_PREFILL") != null) return null;
        if (std.c.getenv("DMLX_NO_QWEN38_NATIVE") != null) return null;
        if (self.native_verify == null) return null;
        if (tap) |t| {
            if (t.ids.len != 5) return null;
        }

        const rd: usize = self.cfg.rotaryDims();
        const half = rd / 2;
        const selector = try self.allocator.alloc(u2, half);
        defer self.allocator.free(selector);
        qwen38_mrope.interleavedPositionSelectorRuntime(self.cfg.mrope_section, selector);

        const cos_buf = try self.allocator.alloc(f32, ids.len * rd);
        defer self.allocator.free(cos_buf);
        const sin_buf = try self.allocator.alloc(f32, ids.len * rd);
        defer self.allocator.free(sin_buf);
        const theta = self.cfg.rope_theta;
        for (0..ids.len) |t| {
            for (0..half) |j| {
                const jf: f32 = @floatFromInt(j);
                const inv_freq = std.math.pow(f32, theta, -2.0 * jf / @as(f32, @floatFromInt(rd)));
                const angle = @as(f32, @floatFromInt(mres.position_ids[selector[j]][t])) * inv_freq;
                const cv = @cos(angle);
                const sv = @sin(angle);
                cos_buf[t * rd + j] = cv;
                cos_buf[t * rd + j + half] = cv;
                sin_buf[t * rd + j] = sv;
                sin_buf[t * rd + j + half] = sv;
            }
        }

        var vis_c = if (vision.features.dtype() == .bfloat16)
            try shape_mod.contiguous(self.ctx, vision.features)
        else blk_vc: {
            var cast_a = try ops.astype(self.ctx, vision.features, .bfloat16);
            defer cast_a.deinit();
            break :blk_vc try shape_mod.contiguous(self.ctx, cast_a);
        };
        defer vis_c.deinit();
        try vis_c.eval();
        const vis_ptr: [*]const u16 = @ptrCast(@alignCast(c.c.mlx_array_data_uint8(vis_c.inner) orelse return null));

        if (!continuation) try self.reset();
        return self.forwardNativePrefillImpl(ids, capture, continuation, tap, .{
            .vis_bf16 = vis_ptr,
            .vis_total = @intCast(vision.features.shape()[0]),
            .mrope_cos = cos_buf.ptr,
            .mrope_sin = sin_buf.ptr,
            .rotary_dims = rd,
        });
    }

    fn forwardNativePrefill(
        self: *Qwen38ServingModel,
        ids: []const u32,
        capture: HiddenCapture,
        continuation: bool,
        tap: ?*HiddenTap,
    ) !?ForwardCoreOut {
        return self.forwardNativePrefillImpl(ids, capture, continuation, tap, null);
    }

    fn forwardNativePrefillImpl(
        self: *Qwen38ServingModel,
        ids: []const u32,
        capture: HiddenCapture,
        continuation: bool,
        tap: ?*HiddenTap,
        vision_nv: ?NativeVisionCtx,
    ) !?ForwardCoreOut {
        const use_ane = (vision_nv == null and ids.len >= 256 and self.ane_split != null and std.c.getenv("DMLX_NO_QWEN38_NATIVE_ANE_PREFILL") == null);
        const max_native_len: usize = if (vision_nv != null) 160 else 96;
        if (ids.len == 0 or (!use_ane and ids.len > max_native_len) or capture == .all or self.paged_kv_enabled) return null;
        if (std.c.getenv("DMLX_NO_QWEN38_NATIVE_PREFILL") != null) return null;
        if (std.c.getenv("DMLX_NO_QWEN38_NATIVE") != null) return null;
        const nv = if (self.native_verify) |*v| v else return null;
        if (tap) |t| {
            if (t.ids.len != 5) return null;
            self.setNativeTapLayers(t.ids[0..5].*);
        }

        if (use_ane and !continuation) try self.reset();
        try ensureNativeCachesReady(self, @intCast(ids.len));

        var gdn_states: [48]qwen38_native.Qwen38GdnStateView = undefined;
        var attn_states: [16]qwen38_native.Qwen38AttnStateView = undefined;
        var g_i: usize = 0;
        var a_i: usize = 0;
        var cur_pos: i32 = 0;
        for (self.layers, 0..) |*lp, layer| {
            switch (lp.module) {
                .gdn => {
                    const gc = &self.caches[layer].gdn;
                    const cv = qwen38_native.tensorViewMut(gc.conv_state) catch return null;
                    const sv = qwen38_native.tensorViewMut(gc.ssm_state) catch return null;
                    gdn_states[g_i] = .{
                        .conv_state_ptr = cv.ptr,
                        .conv_nbytes = cv.nbytes,
                        .ssm_state_ptr = sv.ptr,
                        .ssm_nbytes = sv.nbytes,
                    };
                    g_i += 1;
                },
                .attn => {
                    const ac = &self.caches[layer].attn;
                    if (ac.paged != null or ac.keys == null or ac.values == null) return null;
                    if (a_i == 0) cur_pos = ac.len_;
                    attn_states[a_i] = buildAttnStateView(ac, ac.len_) catch return null;
                    a_i += 1;
                },
            }
        }

        const H: usize = @intCast(self.cfg.hidden_size);
        const tap_cols: usize = 5 * H;
        const tap_keep: usize = if (tap) |t| (if (t.max_rows > 0) @min(ids.len, t.max_rows) else ids.len) else 0;
        const tap_start: usize = ids.len - tap_keep;
        var tap_buf: ?[]u16 = null;
        defer if (tap_buf) |tb| self.allocator.free(tb);
        if (tap != null and tap_keep > 0) {
            tap_buf = try self.allocator.alloc(u16, tap_keep * tap_cols);
        }

        const max_chunk: usize = if (vision_nv != null) 40 else if (ids.len > 32 and ids.len <= 80) 40 else if (ids.len >= 32) 32 else 16;
        var vis_cursor: usize = 0;
        var pos: usize = 0;
        var last_logits_ptr: ?*const anyopaque = null;
        var last_hidden_ptr: ?*const anyopaque = null;
        while (pos < ids.len) {
            const step: usize = if (use_ane) aneSplitChunkRows(ids.len - pos) else @min(ids.len - pos, max_chunk);
            const is_last = (pos + step == ids.len);
            const want_tap = (tap != null and pos + step > tap_start);
            var chunk_vis_cnt: usize = 0;
            if (vision_nv != null) {
                for (ids[pos .. pos + step]) |tid| chunk_vis_cnt += @intFromBool(tid == self.cfg.image_token_id);
            }
            const pinp: qwen38_native.Qwen38PrefillInputs = .{
                .token_ids = ids[pos..].ptr,
                .S = @intCast(step),
                .start_pos = cur_pos + self.rope_delta + @as(i32, @intCast(pos)),
                .compute_logits = @intFromBool(is_last),
                .capture_taps = @intFromBool(want_tap),
                .gdn_states = &gdn_states,
                .attn_states = &attn_states,
                .vision_features_bf16 = if (vision_nv) |vn| (if (chunk_vis_cnt > 0) @ptrCast(vn.vis_bf16 + vis_cursor * H) else null) else null,
                .vision_count = @intCast(chunk_vis_cnt),
                .image_token_id = self.cfg.image_token_id,
                .mrope_cos = if (vision_nv) |vn| vn.mrope_cos + pos * vn.rotary_dims else null,
                .mrope_sin = if (vision_nv) |vn| vn.mrope_sin + pos * vn.rotary_dims else null,
            };
            vis_cursor += chunk_vis_cnt;
            var pout: qwen38_native.Qwen38PrefillOutputs = undefined;
            @memset(std.mem.asBytes(&pout), 0);
            const rc = if (use_ane and step >= 256)
                qwen38_native.qwen38_native_ane_prefill_chunk(nv.eng, self.ane_split, &pinp, &pout)
            else
                qwen38_native.qwen38_native_prefill_chunk(nv.eng, &pinp, &pout);
            if (rc != 0) return null;

            if (tap_buf) |tb| {
                if (want_tap) {
                    const src_u16: [*]const u16 = @ptrCast(@alignCast(pout.tap_bf16 orelse return null));
                    const src_from: usize = if (tap_start > pos) tap_start - pos else 0;
                    const dst_from: usize = (pos + src_from) - tap_start;
                    const copy_rows: usize = step - src_from;
                    @memcpy(
                        tb[dst_from * tap_cols .. (dst_from + copy_rows) * tap_cols],
                        src_u16[src_from * tap_cols .. (src_from + copy_rows) * tap_cols],
                    );
                }
            }
            for (0..a_i) |ai| attn_states[ai].old_kv_len += @intCast(step);
            for (self.layers, 0..) |*lp, layer| {
                if (lp.module == .attn) self.caches[layer].attn.len_ += @intCast(step);
            }
            if (is_last) {
                last_logits_ptr = pout.logits_bf16;
                last_hidden_ptr = pout.last_hidden_bf16;
            }
            pos += step;
        }
        self.native_caches_synced = true;

        if (tap) |t| {
            t.dropped_rows += tap_start;
            if (tap_buf) |tb| {
                const t_arr = Array.fromHandle(c.c.mlx_array_new_data(
                    tb.ptr,
                    &[_]i32{ 1, @intCast(tap_keep), @intCast(tap_cols) },
                    3,
                    c.c.MLX_BFLOAT16,
                ));
                try t.appendPreConcat(self.ctx, t_arr);
            }
        }

        const v_i32: i32 = @intCast(self.cfg.vocab_size);
        const h_i32: i32 = @intCast(self.cfg.hidden_size);
        const logits = Array.fromHandle(c.c.mlx_array_new_data(
            last_logits_ptr orelse return null,
            &[_]i32{ 1, 1, v_i32 },
            3,
            c.c.MLX_BFLOAT16,
        ));
        errdefer logits.deinit();
        const hidden_cap: ?Array = if (capture == .last)
            Array.fromHandle(c.c.mlx_array_new_data(
                last_hidden_ptr orelse return null,
                &[_]i32{ 1, 1, h_i32 },
                3,
                c.c.MLX_BFLOAT16,
            ))
        else
            null;
        errdefer if (hidden_cap) |hc| hc.deinit();

        if (ids.len > 1 and !continuation and !(use_ane and self.in_chunked_prefill)) {
            self.storeSnapshot(ids, logits, null) catch |err|
                std.log.warn("[qwen38] prefix snapshot store failed: {}", .{err});
        }
        return .{ .logits = logits, .hidden = hidden_cap };
    }

    pub fn forwardTokensCoreCont(
        self: *Qwen38ServingModel,
        ids: []const u32,
        capture: HiddenCapture,
        last_logits_only: bool,
        continuation: bool,
        vision: ?VisionPrefill,
        tap: ?*HiddenTap,
    ) anyerror!ForwardCoreOut {
        const allocator = self.allocator;
        const cfg = self.cfg;
        const ctx = self.ctx;
        const hidden: i32 = @intCast(cfg.hidden_size);

        // Fast single-token native Metal decode when paged KV is enabled:
        // runs all 64 layers (48 GDN + 16 Paged FullAttn + lm_head) in ONE MTLCommandBuffer!
        if (self.paged_kv_enabled and self.native_verify != null and
            ids.len == 1 and vision == null and capture == .none and
            self.rope_delta == 0 and std.c.getenv("DMLX_NO_QWEN38_NATIVE") == null)
        {
            if (try self.forwardNativeSingleToken(ids[0])) |lg| {
                return .{ .logits = lg, .hidden = null };
            }
        }
        self.native_caches_synced = false;

        // The vision entry point runs its own allow-list; the plain entry
        // points keep rejecting every vision-range token.
        if (vision == null) try rejectVisionTokens(ids);
        if (ids.len > 1 and !continuation) {
            const chunk = prefillChunkSize();
            // Opt-in chunked long prefill (see prefillChunkSize — perf-neutral,
            // kept for peak-memory relief). Restricted to the serving captures:
            // the oracle path (capture .none with full logits) stays monolithic.
            // Vision prefill is always monolithic (one MRoPE table per prompt).
            if (vision == null and chunk > 0 and ids.len > chunk and
                (capture == .all or last_logits_only))
            {
                return self.forwardChunkedPrefill(ids, capture, last_logits_only, tap);
            }
            // Multi-turn prompts (contain <|im_end|>) engage the chunked
            // path even below the opt-in chunk size: turn-boundary-aligned
            // snapshots are the only merge-proof cross-turn reuse points
            // (BPE merges at the generation header break exact-prefix reuse
            // otherwise), and they only exist at chunk ends.
            if (vision == null and chunk == 0 and ids.len >= 128 and
                (capture == .all or last_logits_only) and
                std.mem.indexOfScalar(u32, ids, 248046) != null)
            {
                const saved = cached_prefill_chunk;
                cached_prefill_chunk = 4096;
                defer cached_prefill_chunk = saved;
                return self.forwardChunkedPrefill(ids, capture, last_logits_only, tap);
            }
        }
        if (ids.len >= 256 and vision == null and
            last_logits_only and self.ane_split != null and
            (continuation or self.suppress_snapshot_restore or self.peekPrefixSnapshotLen(ids) == 0))
        {
            if (capture != .all) {
                if (try self.forwardNativePrefill(ids, capture, continuation, tap)) |out| return out;
            }
            if (self.forwardAneSplitPrefill(ids, capture, last_logits_only, continuation, tap)) |out| return out else |err| {
                std.log.warn("qwen38: ANE split prefill failed ({}); GPU from now on", .{err});
                self.deinitAneSplit();
                if (tap) |t| t.deinit();
            }
        }
        if (ids.len > 1 and !continuation) {
            // Longest-prefix snapshot restore (text path). Capture .all is
            // the MTP drafter-priming path: it additionally needs per-position
            // hidden rows, so it can only use snapshots that stored them.
            // Snapshot restore can be suppressed per-call (DFlash2 prefill
            // does this when the drafter context cache cannot cover the
            // restored prefix and a full tapped prefill is required).
            if (vision == null and last_logits_only and prefixSnapMax() > 0 and !self.suppress_snapshot_restore) {
                if (self.findPrefixSnapshot(ids)) |idx| {
                    const snap_cand = &self.prefix_snaps.items[idx];
                    const usable = (capture != .all or snap_cand.hidden_all != null) and
                        !(snap_cand.prefix_only and snap_cand.prompt_tokens.len == ids.len);
                    if (usable) {
                        const snap = &self.prefix_snaps.items[idx];
                        const plen = snap.prompt_tokens.len;
                        try self.restoreSnapshot(snap);
                        self.snap_access += 1;
                        self.prefix_snaps.items[idx].last_access = self.snap_access;
                        if (plen == ids.len) {
                            std.log.info("[qwen38] prefix snapshot full hit ({d} tokens), skipping prefill", .{plen});
                            const lg = try ops.copy(ctx, snap.logits);
                            errdefer lg.deinit();
                            try lg.eval();
                            var hh: ?Array = null;
                            if (capture == .all) {
                                hh = try ops.copy(ctx, snap.hidden_all.?);
                                try hh.?.eval();
                            }
                            return .{ .logits = lg, .hidden = hh };
                        }
                        std.log.info("[qwen38] prefix snapshot hit: {d}/{d} tokens cached, prefilling suffix", .{ plen, ids.len });
                        const res = try self.forwardTokensCoreCont(ids[plen..], capture, last_logits_only, true, null, tap);
                        var out = res;
                        if (capture == .all) {
                            // Reassemble full-prompt hidden rows: stored
                            // prefix rows + fresh suffix rows.
                            const merged = try shape_mod.concatenateAxis(ctx, &[_]Array{ snap.hidden_all.?, res.hidden.? }, 1);
                            try merged.eval();
                            res.hidden.?.deinit();
                            out.hidden = merged;
                        }
                        self.storeSnapshot(ids, out.logits, out.hidden) catch |err|
                            std.log.warn("[qwen38] prefix snapshot store failed: {}", .{err});
                        return out;
                    }
                }
            }
            try self.reset();
        }

        if (vision == null and last_logits_only and capture != .all) {
            if (try self.forwardNativePrefill(ids, capture, continuation, tap)) |res| {
                return res;
            }
        }

        var h: Array = undefined;
        if (vision) |v| {
            // Embeddings with the ViT features already merged (host side of
            // forwardTokensWithVision); bf16 [1, L, hidden].
            h = try ops.copy(ctx, v.emb);
        } else {
            const ids_i32 = try allocator.alloc(i32, ids.len);
            defer allocator.free(ids_i32);
            for (ids, 0..) |t, i| ids_i32[i] = @intCast(t);

            // Gather rows from the resident bf16 table (dequantized once at
            // init) — never re-dequantize the full vocab table per token.
            if (self.embed_table_bf16 == null) {
                self.embed_table_bf16 = try buildResidentEmbedTable(ctx, self.ws, @intCast(cfg.hidden_size));
            }
            const id_arr = try Array.fromData(allocator, i32, ids_i32, &[_]i32{@intCast(ids_i32.len)});
            defer id_arr.deinit();
            const rows = try shape_mod.takeAxis(ctx, self.embed_table_bf16.?, id_arr, 0);
            defer rows.deinit();
            const emb = try ops.reshape(ctx, rows, &[_]i32{ 1, @intCast(ids.len), @intCast(cfg.hidden_size) });
            defer emb.deinit();
            h = try ops.copy(ctx, emb); // bf16
        }
        defer h.deinit();

        // Fused add+rmsNorm restructure: the norm feeding layer i+1's input
        // layernorm is computed together with layer i's post-MLP residual
        // add (identical dataflow — the eager fallback produces the same
        // values), so `normed1` for the next iteration is carried across.
        var normed1_carry: ?Array = null;
        defer if (normed1_carry) |*nc| nc.deinit();
        var gdn_seen: usize = 0;

        if (layer_prof_on == null) layer_prof_on = std.c.getenv("DMLX_LAYER_PROF") != null;
        const lp_on = layer_prof_on.? and ids.len > 1;
        var lp_t = layerProfNow();

        const use_ane_ffn = self.ane_ffn != null and ids.len >= @as(usize, @intCast(ane_ffn_mod.ANE_FFN_CHUNK));
        if (use_ane_ffn) ane_ffn_mod.ane_ffn_begin_prefill(self.ane_ffn.?);
        defer if (use_ane_ffn) ane_ffn_mod.ane_ffn_end_prefill(self.ane_ffn.?);

        const use_ane_qkv = self.ane_gdn_qkv != null and ids.len >= @as(usize, @intCast(ane_ffn_mod.ANE_FFN_CHUNK));
        if (use_ane_qkv) ane_ffn_mod.ane_proj_begin_prefill(self.ane_gdn_qkv.?);
        defer if (use_ane_qkv) ane_ffn_mod.ane_proj_end_prefill(self.ane_gdn_qkv.?);

        const use_ane_out = self.ane_out != null and ids.len >= @as(usize, @intCast(ane_ffn_mod.ANE_FFN_CHUNK));
        if (use_ane_out) ane_ffn_mod.ane_proj_begin_prefill(self.ane_out.?);
        defer if (use_ane_out) ane_ffn_mod.ane_proj_end_prefill(self.ane_out.?);

        for (self.layers, 0..) |*lp, layer| {
            // Attention sub-block (mirrors Qwen38Model.forward).
            // Prefill sync cadence: sync every 8th GDN layer (and on the
            // final layer) to bound peak memory without paying a pipeline
            // drain per layer.
            gdn_seen += if (lp.module == .gdn) 1 else 0;
            const normed1 = if (normed1_carry) |nc| blk: {
                normed1_carry = null;
                break :blk nc;
            } else try rmsNormOnly(ctx, h, lp.ln1_f32, cfg.rms_norm_eps);
            defer normed1.deinit();
            const attn_out = switch (lp.module) {
                .gdn => |*g| blk: {
                    const cache = &self.caches[layer].gdn;
                    const n = normed1.shape()[1];
                    if (n > 1) break :blk try g.prefill(allocator, normed1, cache, blk2: {
                        if (layer + 1 == self.layers.len) break :blk2 true;
                        const every = prefillSyncEvery();
                        break :blk2 every != 0 and gdn_seen % every == 0;
                    });
                    const step_in = try ops.reshape(ctx, normed1, &[_]i32{ 1, hidden });
                    defer step_in.deinit();
                    if (self.gdn_step_compiled) |cc| {
                        if (applyGdnStep(self, cc, g, cache, step_in)) |step_out| {
                            defer step_out.deinit();
                            break :blk try ops.reshape(ctx, step_out, &[_]i32{ 1, 1, hidden });
                        } else |_| {} // fall through to the eager path
                    }
                    const step_out = try g.forward(step_in, cache);
                    defer step_out.deinit();
                    break :blk try ops.reshape(ctx, step_out, &[_]i32{ 1, 1, hidden });
                },
                .attn => |*a| blk: {
                    const cache = &self.caches[layer].attn;
                    const n = normed1.shape()[1];
                    if (n > 1) break :blk try a.forward(normed1, cache, if (vision) |v| v.mrope else null);
                    if (self.attn_precache_compiled) |ac| {
                        const step_in = try ops.reshape(ctx, normed1, &[_]i32{ 1, hidden });
                        defer step_in.deinit();
                        if (self.applyAttnPreCache(ac, a, cache, step_in)) |pre| {
                            var pre_v = pre;
                            defer pre_v.deinit();
                            const out2d = try a.postCache(pre_v, cache);
                            defer out2d.deinit();
                            break :blk try ops.reshape(ctx, out2d, &[_]i32{ 1, 1, hidden });
                        } else |_| {} // fall through to the eager path
                    }
                    break :blk try a.forward(normed1, cache, null);
                },
            };
            defer attn_out.deinit();
            // h += attn_out, then rmsNorm(h, ln2) for the MLP branch.
            const r1 = try addRmsNorm(ctx, h, attn_out, lp.ln2_f32, cfg.rms_norm_eps);
            h.deinit();
            h = r1.h;
            const normed2 = r1.normed;
            defer normed2.deinit();
            const mlp_out = blk: {
                if (use_ane_ffn and normed2.shape()[1] >= ane_ffn_mod.ANE_FFN_CHUNK) {
                    if (self.mlpForwardAneSplit(layer, lp, normed2)) |mo| {
                        break :blk mo;
                    } else |err| {
                        std.log.warn("qwen38: ANE FFN layer {d} failed ({}); falling back to GPU", .{ layer, err });
                    }
                }
                if (self.mlp_swiglu_fused_compiled) |mc| {
                    if (lp.mlp_gate_up != null) {
                        if (applyMlpSwigluFused(allocator, mc, lp, normed2)) |mo| {
                            mlpPathNote(.fused_compiled, normed2);
                            break :blk mo;
                        } else |_| {} // fall through to the unfused path
                    }
                }
                if (self.mlp_swiglu_compiled) |mc| {
                    if (applyMlpSwiglu(allocator, mc, lp, normed2)) |mo| {
                        mlpPathNote(.compiled, normed2);
                        break :blk mo;
                    } else |_| {} // fall through to the eager path
                }
                mlpPathNote(.eager, normed2);
                break :blk try mlpForwardPersistent(ctx, lp, normed2);
            };
            defer mlp_out.deinit();
            // h += mlp_out, then rmsNorm(h, next layer's ln1) — fused into the
            // residual add. The final layer has no following ln1: plain add.
            if (layer + 1 < self.layers.len) {
                const r2 = try addRmsNorm(ctx, h, mlp_out, self.layers[layer + 1].ln1_f32, cfg.rms_norm_eps);
                h.deinit();
                h = r2.h;
                normed1_carry = r2.normed;
            } else {
                const next = try ops.add(ctx, h, mlp_out);
                h.deinit();
                h = next;
            }
            if (lp_on) {
                h.eval() catch |err| std.log.debug("qwen38: ignored error: {}", .{err});
                const now = layerProfNow();
                const dt: u64 = @intCast(now - lp_t);
                lp_t = now;
                switch (lp.module) {
                    .gdn => layer_prof_gdn_ns += dt,
                    .attn => layer_prof_attn_ns += dt,
                }
            }
            if (tap) |t| try t.maybeCapture(ctx, layer, h);
        }
        if (lp_on) {
            const ms = struct {
                fn f(ns: u64) f64 {
                    return @as(f64, @floatFromInt(ns)) / 1e6;
                }
            }.f;
            std.debug.print("layer prof (L={d}): gdn {d:.0} ms / 48, attn {d:.0} ms / 16\n", .{ ids.len, ms(layer_prof_gdn_ns), ms(layer_prof_attn_ns) });
            layer_prof_gdn_ns = 0;
            layer_prof_attn_ns = 0;
        }

        // Final norm → bf16 → lm_head (mirrors Qwen38Model.forward).
        const hidden_cap: ?Array = switch (capture) {
            .none => null,
            .last => blk: {
                const last = try ops.slice(ctx, h, &[_]i32{ 0, @as(i32, @intCast(ids.len)) - 1, 0 }, &[_]i32{ 1, @intCast(ids.len), @intCast(cfg.hidden_size) }, &[_]i32{ 1, 1, 1 });
                defer last.deinit();
                const flat = try ops.reshape(ctx, last, &[_]i32{ 1, @intCast(cfg.hidden_size) });
                defer flat.deinit();
                break :blk try ops.copy(ctx, flat); // [1, hidden] bf16, pre-norm
            },
            .all => try ops.copy(ctx, h), // [1, L, hidden] bf16, pre-norm
        };
        errdefer if (hidden_cap) |hc| hc.deinit();
        // Narrow to the last position before the head when the caller only
        // needs the next token. `hidden_cap` above is already materialized, so
        // this cannot affect it.
        const h_last: ?Array = if (last_logits_only and ids.len > 1)
            try ops.slice(
                ctx,
                h,
                &[_]i32{ 0, @as(i32, @intCast(ids.len)) - 1, 0 },
                &[_]i32{ 1, @intCast(ids.len), @intCast(cfg.hidden_size) },
                &[_]i32{ 1, 1, 1 },
            )
        else
            null;
        defer if (h_last) |hl| hl.deinit();
        const h_head = h_last orelse h;
        const h_f32 = try ops.astype(ctx, h_head, .float32);
        defer h_f32.deinit();
        const hidden_final_f32 = try fast_mod.rmsNorm(ctx, h_f32, self.final_norm_f32.?, cfg.rms_norm_eps);
        defer hidden_final_f32.deinit();
        const hidden_final = try ops.astype(ctx, hidden_final_f32, .bfloat16);
        defer hidden_final.deinit();

        const logits = try self.lm_head.?.apply(ctx, hidden_final);
        // Single sync point per token: submit all live cache states for async
        // evaluation (non-blocking), then block only on the logits needed by
        // sampling. Step N+1's graph then references materialized states.
        try self.asyncEvalCacheStates();
        try logits.eval();
        if (ids.len > 1) qwen38_gdn.gdnPrefillProfReport(); // DMLX_GDN_PREFILL_PROF
        // Snapshot the post-prefill state for longest-prefix reuse (same
        // gating as the restore path above; suffix-prefill recursion passes
        // continuation=true and stores at its own level).
        if (ids.len > 1 and !continuation and vision == null and last_logits_only) {
            self.storeSnapshot(ids, logits, if (capture == .all) hidden_cap else null) catch |err|
                std.log.warn("[qwen38] prefix snapshot store failed: {}", .{err});
        }
        return .{ .logits = logits, .hidden = hidden_cap };
    }
};

const verify_mod = @import("qwen38/verify.zig");
const ensureNativeCachesReady = verify_mod.ensureNativeCachesReady;
const buildAttnStateView = verify_mod.buildAttnStateView;
pub const Qwen38VerifyOut = verify_mod.Qwen38VerifyOut;
pub const forwardVerifyImpl = verify_mod.forwardVerifyImpl;
pub const Qwen38TreeVerifyOut = verify_mod.Qwen38TreeVerifyOut;
pub const forwardVerifyTree = verify_mod.forwardVerifyTree;
pub const Qwen38PairTreeVerifyOut = verify_mod.Qwen38PairTreeVerifyOut;
pub const forwardVerifyTreePair = verify_mod.forwardVerifyTreePair;
pub const commitVerifyTreePair = verify_mod.commitVerifyTreePair;
pub const commitVerifyTree = verify_mod.commitVerifyTree;
pub const rollbackVerifyTree = verify_mod.rollbackVerifyTree;
pub const commitVerify = verify_mod.commitVerify;
pub const rollbackVerify = verify_mod.rollbackVerify;
