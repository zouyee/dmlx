// SPDX-License-Identifier: Apache-2.0
//
// GPU-side acceptance for sampled (temp>0) speculative decoding.
//
// The CPU path computes min(1, p(d)/q(d)) per draft position with full-vocab
// softmaxes on the host, pulling every verify row across the bus (measured
// 23-31 ms/round at 2k context, 33-135 ms at 8k). This module instead runs
// the same math as a short stock-op pipeline — per-row max/exp/sum reductions
// plus a token-index slice, all on the GPU — and reads back ONE [6L] f32
// array. The host then applies the uniforms and finds the first rejection.
// The engine pulls at most ONE verify row per round afterwards (bonus sample
// or adjusted resample), so a round costs ~2-5 ms of acceptance instead of
// L row round-trips.
//
// Numerics: identical formula to mtpAcceptProb (softmax at temperature T via
// pre-scaling), f32 reductions in a different order — accept probabilities
// match the CPU path to ~1e-6, far below the uniform noise that decides
// acceptance. Any setup failure returns .used=false and the engine runs the
// original CPU loop unchanged.

const std = @import("std");
const c = @import("mlx").c;
const array_mod = @import("mlx").array;
const comparison = @import("mlx").comparison;
const math = @import("mlx").math;
const ops = @import("mlx").ops;
const random = @import("mlx").random;
const reduce = @import("mlx").reduce;
const shape_mod = @import("mlx").shape;

const Array = array_mod.Array;
const EagerContext = ops.EagerContext;

var disabled: ?bool = null;

fn envTrue(name: [*:0]const u8) bool {
    return std.c.getenv(name) != null;
}

pub fn enabled() bool {
    if (disabled == null) disabled = envTrue("DMLX_NO_ACCEPT_GPU");
    return !disabled.?;
}

pub const AcceptResult = struct {
    /// Number of accepted drafts before the first rejection (== drafts.len
    /// when every draft was accepted).
    k: usize,
    /// false -> caller runs the CPU per-row loop.
    used: bool,
};

pub const SamplingShape = struct {
    temperature: f32,
    top_k: usize,
    top_p: f32,
};

pub const RoundResult = struct {
    k: usize,
    next_token: u32,
    used: bool,
};

pub fn compute(
    allocator: std.mem.Allocator,
    ctx: EagerContext,
    target_rows: []const Array, // [drafts.len + 1] rows [V] f32
    draft_rows: []const Array, // [drafts.len] rows [V] f32
    drafts: []const u32,
    uniforms: []const f32,
    temperature: f32,
) !AcceptResult {
    const l = drafts.len;
    if (l == 0 or target_rows.len != l + 1 or draft_rows.len != l) {
        return .{ .k = 0, .used = false };
    }
    if (uniforms.len != l) return .{ .k = 0, .used = false };
    const v: i32 = target_rows[0].shape()[0];
    if (v <= 0) return .{ .k = 0, .used = false };

    const inv_t = 1.0 / @max(temperature, 1e-6);
    const scale = try ops.scalarF32(ctx, inv_t);
    defer scale.deinit();

    // Stack rows: [L, V] f32, pre-scaled by 1/T (ratio-invariant vs the
    // CPU path's per-softmax divide, but keeps rows directly comparable).
    const t_cat = try shape_mod.concatenateAxis(ctx, target_rows, 0);
    defer t_cat.deinit();
    const t_flat = try ops.reshape(ctx, t_cat, &[_]i32{ @intCast(l + 1), v });
    defer t_flat.deinit();
    const t_scaled = try ops.multiply(ctx, t_flat, scale);
    defer t_scaled.deinit();

    const q_cat = try shape_mod.concatenateAxis(ctx, draft_rows, 0);
    defer q_cat.deinit();
    const q_flat = try ops.reshape(ctx, q_cat, &[_]i32{ @intCast(l), v });
    defer q_flat.deinit();
    const q_scaled = try ops.multiply(ctx, q_flat, scale);
    defer q_scaled.deinit();

    // Per row: six scalars [1] f32 — row max, sum(exp(x-max)) for T and Q,
    // and the two logits at the drafted token index.
    var scalars = std.ArrayList(Array).empty;
    defer {
        for (scalars.items) |*s| s.deinit();
        scalars.deinit(allocator);
    }
    const one = [_]i32{1};
    for (0..l) |i| {
        const ii: i32 = @intCast(i);
        const t_row = try ops.slice(ctx, t_scaled, &[_]i32{ ii, 0 }, &[_]i32{ ii + 1, v }, &[_]i32{ 1, 1 });
        defer t_row.deinit();
        const q_row = try ops.slice(ctx, q_scaled, &[_]i32{ ii, 0 }, &[_]i32{ ii + 1, v }, &[_]i32{ 1, 1 });
        defer q_row.deinit();

        const t_max = try ops.max(ctx, t_row);
        defer t_max.deinit();
        const q_max = try ops.max(ctx, q_row);
        defer q_max.deinit();
        const t_norm = try ops.subtract(ctx, t_row, t_max);
        defer t_norm.deinit();
        const q_norm = try ops.subtract(ctx, q_row, q_max);
        defer q_norm.deinit();
        const t_se = try ops.sum(ctx, try ops.exp(ctx, t_norm));
        defer t_se.deinit();
        const q_se = try ops.sum(ctx, try ops.exp(ctx, q_norm));
        defer q_se.deinit();

        const tok: i32 = @intCast(drafts[i]);
        const t_tok = try ops.slice(ctx, t_row, &[_]i32{ 0, tok }, &[_]i32{ 1, tok + 1 }, &[_]i32{ 1, 1 });
        defer t_tok.deinit();
        const q_tok = try ops.slice(ctx, q_row, &[_]i32{ 0, tok }, &[_]i32{ 1, tok + 1 }, &[_]i32{ 1, 1 });
        defer q_tok.deinit();

        // Reshape every scalar to [1] so they concatenate cleanly.
        for ([_]Array{ t_max, q_max, t_se, q_se, t_tok, q_tok }) |s| {
            const r = try ops.reshape(ctx, s, &one);
            try scalars.append(allocator, r);
        }
    }

    const all = try shape_mod.concatenateAxis(ctx, scalars.items, 0);
    defer all.deinit();
    const data = all.dataSlice(f32) catch return .{ .k = 0, .used = false };
    if (data.len != 6 * l) return .{ .k = 0, .used = false };

    // Host: accept probabilities and first-rejection scan.
    var k: usize = l;
    for (0..l) |i| {
        const t_max = data[i * 6 + 0];
        const q_max = data[i * 6 + 1];
        const t_se = data[i * 6 + 2];
        const q_se = data[i * 6 + 3];
        const t_tok = data[i * 6 + 4];
        const q_tok = data[i * 6 + 5];
        // qd == 0 -> lp-lq = +inf -> a = 1 via the min clamp.
        const lp = t_tok - t_max - @log(t_se);
        const lq = q_tok - q_max - @log(q_se);
        const a = @min(1.0, @exp(lp - lq));
        if (uniforms[i] >= a) {
            k = i;
            break;
        }
    }
    return .{ .k = k, .used = true };
}

pub fn computeRound(
    allocator: std.mem.Allocator,
    ctx: EagerContext,
    target_rows: []const Array,
    draft_rows: []const Array,
    drafts: []const u32,
    uniforms: []const f32,
    shape: SamplingShape,
    residual_key: Array,
    bonus_key: Array,
) !RoundResult {
    const l = drafts.len;
    if (l == 0 or target_rows.len != l + 1 or draft_rows.len != l or uniforms.len != l or
        shape.temperature <= 0 or shape.top_k == 0)
    {
        return .{ .k = 0, .next_token = 0, .used = false };
    }
    const v: i32 = target_rows[0].shape()[0];
    if (v <= 0 or shape.top_k < @as(usize, @intCast(v)) or shape.top_p != 1.0) {
        return .{ .k = 0, .next_token = 0, .used = false };
    }

    const scale = try ops.scalarF32(ctx, 1.0 / shape.temperature);
    defer scale.deinit();
    const t_cat = try shape_mod.concatenateAxis(ctx, target_rows, 0);
    defer t_cat.deinit();
    const t_flat = try ops.reshape(ctx, t_cat, &[_]i32{ @intCast(l + 1), v });
    defer t_flat.deinit();
    const t_scaled = try ops.multiply(ctx, t_flat, scale);
    defer t_scaled.deinit();
    const t_lse = try reduce.logsumexpAxis(ctx, t_scaled, -1, true);
    defer t_lse.deinit();
    const p_lp = try ops.subtract(ctx, t_scaled, t_lse);
    defer p_lp.deinit();

    const q_cat = try shape_mod.concatenateAxis(ctx, draft_rows, 0);
    defer q_cat.deinit();
    const q_flat = try ops.reshape(ctx, q_cat, &[_]i32{ @intCast(l), v });
    defer q_flat.deinit();
    const q_scaled = try ops.multiply(ctx, q_flat, scale);
    defer q_scaled.deinit();
    const q_lse = try reduce.logsumexpAxis(ctx, q_scaled, -1, true);
    defer q_lse.deinit();
    const q_lp = try ops.subtract(ctx, q_scaled, q_lse);
    defer q_lp.deinit();

    const li: i32 = @intCast(l);
    const p_head = try ops.slice(ctx, p_lp, &[_]i32{ 0, 0 }, &[_]i32{ li, v }, &[_]i32{ 1, 1 });
    defer p_head.deinit();
    const draft_ids = try Array.fromData(allocator, u32, drafts, &[_]i32{@intCast(l)});
    defer draft_ids.deinit();
    const draft_ids_i32 = try ops.astype(ctx, draft_ids, .int32);
    defer draft_ids_i32.deinit();
    const draft_ids_2d = try ops.reshape(ctx, draft_ids_i32, &[_]i32{ @intCast(l), 1 });
    defer draft_ids_2d.deinit();
    const idx = try shape_mod.takeAlongAxis(ctx, p_head, draft_ids_2d, -1);
    defer idx.deinit();
    const p_at = try ops.reshape(ctx, idx, &[_]i32{@intCast(l)});
    defer p_at.deinit();
    const q_at_raw = try shape_mod.takeAlongAxis(ctx, q_lp, draft_ids_2d, -1);
    defer q_at_raw.deinit();
    const q_at = try ops.reshape(ctx, q_at_raw, &[_]i32{@intCast(l)});
    defer q_at.deinit();
    const ratio = try ops.subtract(ctx, p_at, q_at);
    defer ratio.deinit();
    const zero = try ops.scalarF32(ctx, 0.0);
    defer zero.deinit();

    const uniform_values = try Array.fromData(allocator, f32, uniforms, &[_]i32{@intCast(l)});
    defer uniform_values.deinit();
    const log_uniforms = try ops.log(ctx, uniform_values);
    defer log_uniforms.deinit();
    const ratio_nonnegative = try comparison.greaterEqual(ctx, ratio, zero);
    defer ratio_nonnegative.deinit();
    const stochastic_accept = try comparison.less(ctx, log_uniforms, ratio);
    defer stochastic_accept.deinit();
    const accepted = try comparison.logicalOr(ctx, ratio_nonnegative, stochastic_accept);
    defer accepted.deinit();
    const accepted_i32 = try ops.astype(ctx, accepted, .int32);
    defer accepted_i32.deinit();
    const accepted_prefix = try reduce.cumprod(ctx, accepted_i32, 0, false, true);
    defer accepted_prefix.deinit();
    const k = try reduce.sum(ctx, accepted_prefix, false);
    defer k.deinit();
    const k_vec = try ops.reshape(ctx, k, &[_]i32{1});
    defer k_vec.deinit();

    const p_all = try ops.exp(ctx, p_head);
    defer p_all.deinit();
    const q_all = try ops.exp(ctx, q_lp);
    defer q_all.deinit();
    const delta = try ops.subtract(ctx, p_all, q_all);
    defer delta.deinit();
    const residual = try math.maximum(ctx, delta, zero);
    defer residual.deinit();
    const z = try reduce.sumAxis(ctx, residual, -1, true);
    defer z.deinit();
    const z_positive = try comparison.greater(ctx, z, zero);
    defer z_positive.deinit();
    const residual_dist = try ops.where(ctx, z_positive, residual, p_all);
    defer residual_dist.deinit();
    const residual_log = try ops.log(ctx, residual_dist);
    defer residual_log.deinit();
    const residual_tokens = try random.categorical(ctx, residual_log, -1, residual_key);
    defer residual_tokens.deinit();
    const residual_tokens_i32 = try ops.astype(ctx, residual_tokens, .int32);
    defer residual_tokens_i32.deinit();

    const bonus_row = try ops.slice(ctx, p_lp, &[_]i32{ li, 0 }, &[_]i32{ li + 1, v }, &[_]i32{ 1, 1 });
    defer bonus_row.deinit();
    const bonus_token = try random.categorical(ctx, bonus_row, -1, bonus_key);
    defer bonus_token.deinit();
    const bonus_token_i32 = try ops.astype(ctx, bonus_token, .int32);
    defer bonus_token_i32.deinit();
    const bonus_token_vec = try ops.reshape(ctx, bonus_token_i32, &[_]i32{1});
    defer bonus_token_vec.deinit();

    const result = try shape_mod.concatenateAxis(ctx, &[_]Array{ k_vec, residual_tokens_i32, bonus_token_vec }, 0);
    defer result.deinit();
    const data = result.dataSlice(i32) catch return .{ .k = 0, .next_token = 0, .used = false };
    if (data.len != l + 2 or data[0] < 0) return .{ .k = 0, .next_token = 0, .used = false };
    const accepted_count: usize = @intCast(data[0]);
    if (accepted_count > l) return .{ .k = 0, .next_token = 0, .used = false };
    const next = if (accepted_count < l) data[accepted_count + 1] else data[l + 1];
    if (next < 0) return .{ .k = 0, .next_token = 0, .used = false };
    return .{ .k = accepted_count, .next_token = @intCast(next), .used = true };
}

fn oneHot(token: usize) !Array {
    var row = [_]f32{-std.math.inf(f32)} ** 3;
    row[token] = 0.0;
    return Array.fromData(std.testing.allocator, f32, &row, &[_]i32{3});
}

fn expectRound(
    expected_k: usize,
    expected_next: u32,
    target: []const Array,
    draft: []const Array,
    drafts: []const u32,
    uniforms: []const f32,
) !void {
    const allocator = std.testing.allocator;
    const ctx = EagerContext.init(allocator);
    const residual_key = try random.key(100);
    defer residual_key.deinit();
    const bonus_key = try random.key(101);
    defer bonus_key.deinit();
    const result = try computeRound(
        allocator,
        ctx,
        target,
        draft,
        drafts,
        uniforms,
        .{ .temperature = 1.0, .top_k = target[0].size(), .top_p = 1.0 },
        residual_key,
        bonus_key,
    );
    try std.testing.expect(result.used);
    try std.testing.expectEqual(expected_k, result.k);
    try std.testing.expectEqual(expected_next, result.next_token);
}

test "computeRound rejects at first position and selects residual" {
    var target = [_]Array{
        try oneHot(2),
        try oneHot(1),
        try oneHot(0),
    };
    defer for (&target) |*row| row.deinit();
    var draft = [_]Array{
        try oneHot(0),
        try oneHot(1),
    };
    defer for (&draft) |*row| row.deinit();

    try expectRound(0, 2, &target, &draft, &[_]u32{ 0, 1 }, &[_]f32{ 0.99, 0.0 });
}

test "computeRound rejects at middle position and selects residual" {
    var target = [_]Array{
        try oneHot(0),
        try oneHot(2),
        try oneHot(2),
        try oneHot(1),
    };
    defer for (&target) |*row| row.deinit();
    var draft = [_]Array{
        try oneHot(0),
        try oneHot(1),
        try oneHot(2),
    };
    defer for (&draft) |*row| row.deinit();

    try expectRound(1, 2, &target, &draft, &[_]u32{ 0, 1, 2 }, &[_]f32{ 0.0, 0.99, 0.0 });
}

test "computeRound accepts all drafts and selects bonus" {
    var target = [_]Array{
        try oneHot(0),
        try oneHot(1),
        try oneHot(2),
        try oneHot(1),
    };
    defer for (&target) |*row| row.deinit();
    var draft = [_]Array{
        try oneHot(0),
        try oneHot(1),
        try oneHot(2),
    };
    defer for (&draft) |*row| row.deinit();

    try expectRound(3, 1, &target, &draft, &[_]u32{ 0, 1, 2 }, &[_]f32{ 0.0, 0.0, 0.0 });
}
