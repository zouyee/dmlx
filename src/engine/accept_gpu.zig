// SPDX-License-Identifier: Apache-2.0
//
// GPU-side acceptance for sampled (temp>0) speculative decoding.
//
// Legacy acceptance-only compute replaces the CPU path's per-position
// min(1, p(d)/q(d)) full-vocab host softmaxes with GPU reductions and one
// [6L] f32 readback. The host applies uniforms and finds the first rejection;
// the engine then pulls at most one verify row for the next token.
//
// Dense computeRound additionally applies temperature and the configured
// top-k/top-p filters independently to target and draft rows, resolves the
// residual or bonus sample on GPU, and reads back one [L+2] i32 result.
//
// Numerics: legacy compute matches mtpAcceptProb to ~1e-6 despite f32
// reduction order. Any setup failure returns .used=false and the engine runs
// the original CPU loop unchanged.

const std = @import("std");
const c = @import("mlx").c;
const array_mod = @import("mlx").array;
const comparison = @import("mlx").comparison;
const math = @import("mlx").math;
const ops = @import("mlx").ops;
const random = @import("mlx").random;
const reduce = @import("mlx").reduce;
const shape_mod = @import("mlx").shape;
const sort = @import("mlx").sort;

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

fn deterministicTopKIds(allocator: std.mem.Allocator, ctx: EagerContext, scaled: Array, k: i32) !Array {
    const row_count = scaled.shape()[0];
    const v = scaled.shape()[1];
    const partition = try sort.argpartitionAxis(ctx, scaled, v - k, -1);
    defer partition.deinit();
    const partition_i32 = try ops.astype(ctx, partition, .int32);
    defer partition_i32.deinit();
    const partitioned_ids = try ops.slice(ctx, partition_i32, &[_]i32{ 0, v - k }, &[_]i32{ row_count, v }, &[_]i32{ 1, 1 });
    defer partitioned_ids.deinit();
    const partitioned_scores = try shape_mod.takeAlongAxis(ctx, scaled, partitioned_ids, -1);
    defer partitioned_scores.deinit();
    const boundary = try reduce.minAxis(ctx, partitioned_scores, -1, true);
    defer boundary.deinit();

    const above = try comparison.greater(ctx, scaled, boundary);
    defer above.deinit();
    const equal = try comparison.equal(ctx, scaled, boundary);
    defer equal.deinit();
    const above_i32 = try ops.astype(ctx, above, .int32);
    defer above_i32.deinit();
    const above_count = try reduce.sumAxis(ctx, above_i32, -1, true);
    defer above_count.deinit();
    const k_scalar = try ops.scalarI32(ctx, k);
    defer k_scalar.deinit();
    const allowed_ties = try ops.subtract(ctx, k_scalar, above_count);
    defer allowed_ties.deinit();
    const equal_i32 = try ops.astype(ctx, equal, .int32);
    defer equal_i32.deinit();
    const tie_rank = try reduce.cumsum(ctx, equal_i32, -1, false, true);
    defer tie_rank.deinit();
    const tie_allowed = try comparison.lessEqual(ctx, tie_rank, allowed_ties);
    defer tie_allowed.deinit();
    const selected_tie = try comparison.logicalAnd(ctx, equal, tie_allowed);
    defer selected_tie.deinit();
    const keep = try comparison.logicalOr(ctx, above, selected_tie);
    defer keep.deinit();

    const zero = try ops.scalarI32(ctx, 0);
    defer zero.deinit();
    const one = try ops.scalarI32(ctx, 1);
    defer one.deinit();
    const keep_i32 = try ops.astype(ctx, keep, .int32);
    defer keep_i32.deinit();
    const inclusive_rank = try reduce.cumsum(ctx, keep_i32, -1, false, true);
    defer inclusive_rank.deinit();
    const rank = try ops.subtract(ctx, inclusive_rank, one);
    defer rank.deinit();
    const safe_rank = try ops.where(ctx, keep, rank, zero);
    defer safe_rank.deinit();

    const row_ids = try ops.arange(ctx, 0, row_count, 1, .int32);
    defer row_ids.deinit();
    const row_ids_2d = try ops.reshape(ctx, row_ids, &[_]i32{ row_count, 1 });
    defer row_ids_2d.deinit();
    const row_offsets = try ops.multiply(ctx, row_ids_2d, k_scalar);
    defer row_offsets.deinit();
    const slots_2d = try ops.add(ctx, safe_rank, row_offsets);
    defer slots_2d.deinit();
    const slots = try ops.reshape(ctx, slots_2d, &[_]i32{row_count * v});
    defer slots.deinit();
    const vocab_ids = try ops.arange(ctx, 0, v, 1, .int32);
    defer vocab_ids.deinit();
    const vocab_ids_2d = try ops.broadcastTo(ctx, vocab_ids, &[_]i32{ row_count, v });
    defer vocab_ids_2d.deinit();
    const selected_values = try ops.where(ctx, keep, vocab_ids_2d, zero);
    defer selected_values.deinit();
    const updates = try ops.reshape(ctx, selected_values, &[_]i32{ row_count * v, 1 });
    defer updates.deinit();
    const zeros = try array_mod.zeros(allocator, &[_]i32{row_count * k}, .int32);
    defer zeros.deinit();
    const flat_ids = try shape_mod.scatterAdd(ctx, zeros, slots, updates, 0);
    defer flat_ids.deinit();
    return ops.reshape(ctx, flat_ids, &[_]i32{ row_count, k });
}

fn filteredLogprobs(
    allocator: std.mem.Allocator,
    ctx: EagerContext,
    rows: Array,
    shape: SamplingShape,
) !Array {
    const row_count = rows.shape()[0];
    const v = rows.shape()[1];
    const scale = try ops.scalarF32(ctx, 1.0 / shape.temperature);
    defer scale.deinit();
    const scaled = try ops.multiply(ctx, rows, scale);
    defer scaled.deinit();

    if (shape.top_k >= @as(usize, @intCast(v)) and shape.top_p == 1.0) {
        const lse = try reduce.logsumexpAxis(ctx, scaled, -1, true);
        defer lse.deinit();
        return ops.subtract(ctx, scaled, lse);
    }

    const k: i32 = @intCast(@min(shape.top_k, @as(usize, @intCast(v))));
    const selected_ids = try deterministicTopKIds(allocator, ctx, scaled, k);
    defer selected_ids.deinit();
    const selected_scores = try shape_mod.takeAlongAxis(ctx, scaled, selected_ids, -1);
    defer selected_scores.deinit();

    const negative_scores = try ops.negative(ctx, selected_scores);
    defer negative_scores.deinit();
    const order = try sort.argsortAxis(ctx, negative_scores, -1);
    defer order.deinit();
    const order_i32 = try ops.astype(ctx, order, .int32);
    defer order_i32.deinit();
    const sorted_ids = try shape_mod.takeAlongAxis(ctx, selected_ids, order_i32, -1);
    defer sorted_ids.deinit();
    const sorted_scores = try shape_mod.takeAlongAxis(ctx, selected_scores, order_i32, -1);
    defer sorted_scores.deinit();
    const top_lse = try reduce.logsumexpAxis(ctx, sorted_scores, -1, true);
    defer top_lse.deinit();
    const sorted_lp = try ops.subtract(ctx, sorted_scores, top_lse);
    defer sorted_lp.deinit();

    const zero = try ops.scalarF32(ctx, 0.0);
    defer zero.deinit();
    const neg_inf = try ops.scalarF32(ctx, -std.math.inf(f32));
    defer neg_inf.deinit();
    const keep = if (shape.top_p < 1.0) blk: {
        const sorted_probs = try ops.exp(ctx, sorted_lp);
        defer sorted_probs.deinit();
        const previous_cumulative = try reduce.cumsum(ctx, sorted_probs, -1, false, false);
        defer previous_cumulative.deinit();
        const top_p = try ops.scalarF32(ctx, shape.top_p);
        defer top_p.deinit();
        break :blk try comparison.lessEqual(ctx, previous_cumulative, top_p);
    } else try comparison.greaterEqual(ctx, sorted_scores, neg_inf);
    defer keep.deinit();

    const nucleus_lp = try ops.where(ctx, keep, sorted_lp, neg_inf);
    defer nucleus_lp.deinit();
    const nucleus_lse = try reduce.logsumexpAxis(ctx, nucleus_lp, -1, true);
    defer nucleus_lse.deinit();
    const normalized_lp = try ops.subtract(ctx, sorted_lp, nucleus_lse);
    defer normalized_lp.deinit();
    const selected_values = try ops.where(ctx, keep, normalized_lp, zero);
    defer selected_values.deinit();
    const selected_mask = try ops.astype(ctx, keep, .float32);
    defer selected_mask.deinit();

    const row_ids = try ops.arange(ctx, 0, row_count, 1, .int32);
    defer row_ids.deinit();
    const row_ids_2d = try ops.reshape(ctx, row_ids, &[_]i32{ row_count, 1 });
    defer row_ids_2d.deinit();
    const v_scalar = try ops.scalarI32(ctx, v);
    defer v_scalar.deinit();
    const row_offsets = try ops.multiply(ctx, row_ids_2d, v_scalar);
    defer row_offsets.deinit();
    const flat_ids_2d = try ops.add(ctx, sorted_ids, row_offsets);
    defer flat_ids_2d.deinit();
    const flat_ids = try ops.reshape(ctx, flat_ids_2d, &[_]i32{row_count * k});
    defer flat_ids.deinit();
    const mask_updates = try ops.reshape(ctx, selected_mask, &[_]i32{ row_count * k, 1 });
    defer mask_updates.deinit();
    const value_updates = try ops.reshape(ctx, selected_values, &[_]i32{ row_count * k, 1 });
    defer value_updates.deinit();

    const zeros = try array_mod.zeros(allocator, &[_]i32{row_count * v}, .float32);
    defer zeros.deinit();
    const flat_mask = try shape_mod.scatterAdd(ctx, zeros, flat_ids, mask_updates, 0);
    defer flat_mask.deinit();
    const flat_values = try shape_mod.scatterAdd(ctx, zeros, flat_ids, value_updates, 0);
    defer flat_values.deinit();
    const dense_mask = try ops.reshape(ctx, flat_mask, &[_]i32{ row_count, v });
    defer dense_mask.deinit();
    const dense_values = try ops.reshape(ctx, flat_values, &[_]i32{ row_count, v });
    defer dense_values.deinit();
    const mask = try comparison.greater(ctx, dense_mask, zero);
    defer mask.deinit();
    return ops.where(ctx, mask, dense_values, neg_inf);
}

fn residualDistribution(ctx: EagerContext, p_lp: Array, q_lp: Array) !Array {
    const zero = try ops.scalarF32(ctx, 0.0);
    defer zero.deinit();
    const p_all = try ops.exp(ctx, p_lp);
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
    return ops.where(ctx, z_positive, residual, p_all);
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
        !std.math.isFinite(shape.temperature) or shape.temperature <= 0 or shape.top_k == 0 or
        !std.math.isFinite(shape.top_p) or shape.top_p <= 0 or shape.top_p > 1)
    {
        return .{ .k = 0, .next_token = 0, .used = false };
    }
    for (uniforms) |uniform| {
        if (!std.math.isFinite(uniform) or uniform < 0 or uniform > 1) {
            return .{ .k = 0, .next_token = 0, .used = false };
        }
    }
    if (target_rows[0].ndim() != 1 or target_rows[0].dtype() != .float32) {
        return .{ .k = 0, .next_token = 0, .used = false };
    }
    const v: i32 = target_rows[0].shape()[0];
    if (v <= 0) return .{ .k = 0, .next_token = 0, .used = false };
    for (target_rows) |row| {
        if (row.ndim() != 1 or row.shape()[0] != v or row.dtype() != .float32) {
            return .{ .k = 0, .next_token = 0, .used = false };
        }
    }
    for (draft_rows) |row| {
        if (row.ndim() != 1 or row.shape()[0] != v or row.dtype() != .float32) {
            return .{ .k = 0, .next_token = 0, .used = false };
        }
    }
    for (drafts) |draft| {
        if (draft >= @as(u32, @intCast(v))) return .{ .k = 0, .next_token = 0, .used = false };
    }

    const t_cat = try shape_mod.concatenateAxis(ctx, target_rows, 0);
    defer t_cat.deinit();
    const t_flat = try ops.reshape(ctx, t_cat, &[_]i32{ @intCast(l + 1), v });
    defer t_flat.deinit();
    const p_lp = try filteredLogprobs(allocator, ctx, t_flat, shape);
    defer p_lp.deinit();

    const q_cat = try shape_mod.concatenateAxis(ctx, draft_rows, 0);
    defer q_cat.deinit();
    const q_flat = try ops.reshape(ctx, q_cat, &[_]i32{ @intCast(l), v });
    defer q_flat.deinit();
    const q_lp = try filteredLogprobs(allocator, ctx, q_flat, shape);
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

    const residual_dist = try residualDistribution(ctx, p_head, q_lp);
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

fn probabilityRow(probs: []const f32) !Array {
    const allocator = std.testing.allocator;
    const logits = try allocator.alloc(f32, probs.len);
    defer allocator.free(logits);
    for (probs, logits) |p, *logit| logit.* = @log(p);
    return Array.fromData(allocator, f32, logits, &[_]i32{@intCast(probs.len)});
}

fn sampleIndex(probs: []const f32, uniform: f32) u32 {
    var cumulative: f32 = 0;
    for (probs, 0..) |p, i| {
        cumulative += p;
        if (uniform < cumulative) return @intCast(i);
    }
    return @intCast(probs.len - 1);
}

fn expectMarginals(
    target_probs: []const f32,
    draft_probs: []const f32,
    draft_sample_probs: []const f32,
    shape: SamplingShape,
    expected: []const f32,
    seed: u64,
) !void {
    const allocator = std.testing.allocator;
    const ctx = EagerContext.init(allocator);
    var target = [_]Array{
        try probabilityRow(target_probs),
        try probabilityRow(target_probs),
    };
    defer for (&target) |*row| row.deinit();
    var draft = [_]Array{try probabilityRow(draft_probs)};
    defer for (&draft) |*row| row.deinit();

    const trials = 4096;
    const counts = try allocator.alloc(usize, expected.len);
    defer allocator.free(counts);
    @memset(counts, 0);
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (0..trials) |_| {
        const drafted = sampleIndex(draft_sample_probs, rand.float(f32));
        const uniforms = [_]f32{rand.float(f32)};
        const drafts = [_]u32{drafted};
        const residual_key = try random.key(rand.int(u64));
        defer residual_key.deinit();
        const bonus_key = try random.key(rand.int(u64));
        defer bonus_key.deinit();
        const result = try computeRound(allocator, ctx, &target, &draft, &drafts, &uniforms, shape, residual_key, bonus_key);
        try std.testing.expect(result.used);
        const emitted: usize = if (result.k > 0) drafted else result.next_token;
        try std.testing.expect(emitted < counts.len);
        counts[emitted] += 1;
    }
    for (expected, counts) |want, count| {
        if (want == 0) try std.testing.expectEqual(0, count);
        const observed = @as(f32, @floatFromInt(count)) / @as(f32, trials);
        try std.testing.expectApproxEqAbs(want, observed, 0.03);
    }
}

test "computeRound dense candidate selection has target marginals" {
    const target = [_]f32{ 0.1, 0.3, 0.6 };
    const draft = [_]f32{ 0.8, 0.15, 0.05 };
    try expectMarginals(&target, &draft, &draft, .{ .temperature = 1.0, .top_k = 3, .top_p = 1.0 }, &target, 0x51a7e);
}

test "zero residual distribution falls back to filtered target probabilities" {
    const allocator = std.testing.allocator;
    const ctx = EagerContext.init(allocator);
    const target = [_]f32{ 0.05, 0.1, 0.3, 0.55 };
    const rows_1d = try probabilityRow(&target);
    defer rows_1d.deinit();
    const rows = try ops.reshape(ctx, rows_1d, &[_]i32{ 1, 4 });
    defer rows.deinit();
    const p_lp = try filteredLogprobs(allocator, ctx, rows, .{ .temperature = 1.0, .top_k = 3, .top_p = 1.0 });
    defer p_lp.deinit();
    const residual = try residualDistribution(ctx, p_lp, p_lp);
    defer residual.deinit();

    const expected = [_]f32{ 0.0, 0.1 / 0.95, 0.3 / 0.95, 0.55 / 0.95 };
    const actual = try residual.dataSlice(f32);
    try std.testing.expectEqual(expected.len, actual.len);
    for (expected, actual) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-6);
}

test "computeRound top-k candidate selection has filtered target marginals" {
    const target = [_]f32{ 0.05, 0.1, 0.3, 0.55 };
    const draft = [_]f32{ 0.05, 0.8, 0.1, 0.05 };
    const expected = [_]f32{ 0.0, 0.1 / 0.95, 0.3 / 0.95, 0.55 / 0.95 };
    const filtered_draft = [_]f32{ 0.05 / 0.95, 0.8 / 0.95, 0.1 / 0.95, 0.0 };
    try expectMarginals(&target, &draft, &filtered_draft, .{ .temperature = 1.0, .top_k = 3, .top_p = 1.0 }, &expected, 0x709c);
}

fn expectedTopP4(probs: *const [4]f32, top_p: f32) [4]f32 {
    var order = [_]usize{ 0, 1, 2, 3 };
    std.sort.heap(usize, &order, probs, struct {
        fn descending(scores: *const [4]f32, a: usize, b: usize) bool {
            return scores[a] > scores[b];
        }
    }.descending);

    var cutoff = probs.len;
    var cumulative: f32 = 0;
    for (order, 0..) |token, i| {
        cumulative += probs[token];
        if (cumulative > top_p) {
            cutoff = i + 1;
            break;
        }
    }
    var normalizer: f32 = 0;
    for (order[0..cutoff]) |token| normalizer += probs[token];
    var expected = [_]f32{0} ** 4;
    for (order[0..cutoff]) |token| expected[token] = probs[token] / normalizer;
    return expected;
}

fn expectFilteredLogprobs(probs: *const [4]f32, shape: SamplingShape, expected: *const [4]f32) !void {
    const allocator = std.testing.allocator;
    const ctx = EagerContext.init(allocator);
    const rows_1d = try probabilityRow(probs);
    defer rows_1d.deinit();
    const rows = try ops.reshape(ctx, rows_1d, &[_]i32{ 1, 4 });
    defer rows.deinit();
    const filtered = try filteredLogprobs(allocator, ctx, rows, shape);
    defer filtered.deinit();
    const actual = try filtered.dataSlice(f32);
    try std.testing.expectEqual(expected.len, actual.len);
    for (expected, actual) |p, logp| {
        if (p == 0) {
            try std.testing.expect(std.math.isNegativeInf(logp));
        } else {
            try std.testing.expectApproxEqAbs(@log(p), logp, 1e-5);
        }
    }
}

test "filteredLogprobs top-k boundary ties select lower token ids" {
    const probs = [_]f32{ 0.4, 0.2, 0.2, 0.2 };
    const expected = [_]f32{ 2.0 / 3.0, 1.0 / 3.0, 0.0, 0.0 };
    try expectFilteredLogprobs(&probs, .{ .temperature = 1.0, .top_k = 2, .top_p = 1.0 }, &expected);
}

test "filteredLogprobs top-p cutoff ties order lower token ids first" {
    const probs = [_]f32{ 0.25, 0.25, 0.25, 0.25 };
    const expected = [_]f32{ 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0 };
    try expectFilteredLogprobs(&probs, .{ .temperature = 1.0, .top_k = 4, .top_p = 0.5 }, &expected);
}

test "filteredLogprobs includes the top-p crossing token" {
    const allocator = std.testing.allocator;
    const ctx = EagerContext.init(allocator);
    const target = [_]f32{ 0.05, 0.1, 0.3, 0.55 };
    const rows_1d = try probabilityRow(&target);
    defer rows_1d.deinit();
    const rows = try ops.reshape(ctx, rows_1d, &[_]i32{ 1, 4 });
    defer rows.deinit();
    const filtered = try filteredLogprobs(allocator, ctx, rows, .{ .temperature = 1.0, .top_k = 4, .top_p = 0.9 });
    defer filtered.deinit();
    const expected = expectedTopP4(&target, 0.9);
    const actual = try filtered.dataSlice(f32);
    for (expected, actual) |p, logp| {
        if (p == 0) {
            try std.testing.expect(std.math.isNegativeInf(logp));
        } else {
            try std.testing.expectApproxEqAbs(@log(p), logp, 1e-5);
        }
    }
}

test "computeRound top-p candidate selection has filtered target marginals" {
    const target = [_]f32{ 0.05, 0.1, 0.3, 0.55 };
    const draft = [_]f32{ 0.05, 0.8, 0.1, 0.05 };
    const expected = expectedTopP4(&target, 0.9);
    const filtered_draft = expectedTopP4(&draft, 0.9);
    try expectMarginals(&target, &draft, &filtered_draft, .{ .temperature = 1.0, .top_k = 4, .top_p = 0.9 }, &expected, 0x7099);
}

test "computeRound fractional densities follow log acceptance ratio" {
    const allocator = std.testing.allocator;
    const ctx = EagerContext.init(allocator);
    const p = [_]f32{ 0.2, 0.3, 0.5 };
    const q = [_]f32{ 0.1, 0.6, 0.3 };
    var target = [_]Array{ try probabilityRow(&p), try probabilityRow(&p) };
    defer for (&target) |*row| row.deinit();
    var draft = [_]Array{try probabilityRow(&q)};
    defer for (&draft) |*row| row.deinit();
    const drafts = [_]u32{1};
    const shape = SamplingShape{ .temperature = 1.0, .top_k = 3, .top_p = 1.0 };

    for ([_]f32{ 0.49, 0.51 }) |uniform| {
        const expected_k: usize = if (@log(uniform) < @log(p[1] / q[1])) 1 else 0;
        const residual_key = try random.key(200);
        defer residual_key.deinit();
        const bonus_key = try random.key(201);
        defer bonus_key.deinit();
        const result = try computeRound(allocator, ctx, &target, &draft, &drafts, &[_]f32{uniform}, shape, residual_key, bonus_key);
        try std.testing.expect(result.used);
        try std.testing.expectEqual(expected_k, result.k);
    }
}

fn expectUnused(
    target: []const Array,
    draft: []const Array,
    drafts: []const u32,
    uniforms: []const f32,
    shape: SamplingShape,
) !void {
    const allocator = std.testing.allocator;
    const ctx = EagerContext.init(allocator);
    const residual_key = try random.key(300);
    defer residual_key.deinit();
    const bonus_key = try random.key(301);
    defer bonus_key.deinit();
    const result = computeRound(allocator, ctx, target, draft, drafts, uniforms, shape, residual_key, bonus_key) catch {
        try std.testing.expect(false);
        return;
    };
    try std.testing.expect(!result.used);
}

test "computeRound invalid inputs and unsupported shapes use fallback" {
    const allocator = std.testing.allocator;
    const p = [_]f32{ 0.2, 0.3, 0.5 };
    var target = [_]Array{ try probabilityRow(&p), try probabilityRow(&p) };
    defer for (&target) |*row| row.deinit();
    var draft = [_]Array{try probabilityRow(&p)};
    defer for (&draft) |*row| row.deinit();
    const valid_shape = SamplingShape{ .temperature = 1.0, .top_k = 3, .top_p = 1.0 };

    try expectUnused(&target, &draft, &[_]u32{0}, &[_]f32{0.5}, .{ .temperature = 0.0, .top_k = 3, .top_p = 1.0 });
    try expectUnused(&target, &draft, &[_]u32{0}, &[_]f32{0.5}, .{ .temperature = 1.0, .top_k = 0, .top_p = 1.0 });
    try expectUnused(&target, &draft, &[_]u32{0}, &[_]f32{0.5}, .{ .temperature = 1.0, .top_k = 3, .top_p = 0.0 });
    try expectUnused(&target, &draft, &[_]u32{0}, &[_]f32{0.5}, .{ .temperature = 1.0, .top_k = 3, .top_p = 1.1 });
    try expectUnused(target[0..1], &draft, &[_]u32{0}, &[_]f32{0.5}, valid_shape);
    try expectUnused(&target, &draft, &[_]u32{3}, &[_]f32{0.5}, valid_shape);
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -0.1, 1.1 }) |uniform| {
        try expectUnused(&target, &draft, &[_]u32{0}, &[_]f32{uniform}, valid_shape);
    }

    var short_draft = [_]Array{try probabilityRow(&[_]f32{ 0.4, 0.6 })};
    defer for (&short_draft) |*row| row.deinit();
    try expectUnused(&target, &short_draft, &[_]u32{0}, &[_]f32{0.5}, valid_shape);

    var matrix = [_]Array{
        try Array.fromData(allocator, f32, &p, &[_]i32{ 1, 3 }),
        try Array.fromData(allocator, f32, &p, &[_]i32{ 1, 3 }),
    };
    defer for (&matrix) |*row| row.deinit();
    try expectUnused(&matrix, &draft, &[_]u32{0}, &[_]f32{0.5}, valid_shape);
}
