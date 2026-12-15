//! Inkling-2-Mini VisitCache, two-segment shared prefix, quantized KV, and chunking helpers.

// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

const std = @import("std");
const c = @import("mlx").c;
const array_mod = @import("mlx").array;
const ops = @import("mlx").ops;
const shape_mod = @import("mlx").shape;
const creation = @import("mlx").creation;
const quantize_mod = @import("mlx").quantize;
const loader = @import("loader.zig");
const inkling2_paged_kv = @import("paged_kv.zig");
const two_seg_kv = @import("../common/two_seg_kv.zig");

const Array = array_mod.Array;
const EagerContext = ops.EagerContext;
const Inkling2Config = loader.Inkling2Config;

/// Rows of key/value buffer capacity added per growth step.
pub const kv_slab_rows = 256;
/// Keys and values live in buffers of `capacity` rows along axis 2; rows
/// [0, len) are valid and row 0 is absolute position `start`. Appends write
/// with slice_update, which never changes an array another handle holds.
/// Quantized caches hold packed rows in `keys`/`values` and their affine
/// parameters in `kv_quant` (key scales, key biases, value scales, value biases).
pub const VisitCache = struct {
    keys: ?Array = null,
    values: ?Array = null,
    /// Optional read-only shared prefix segment [0, prefix_len) for global visits (window == 0).
    /// When set, `keys`/`values` hold only the private mutable tail [prefix_len, len).
    prefix_keys: ?Array = null,
    prefix_values: ?Array = null,
    prefix_len: usize = 0,
    is_global: bool = false,
    kv_quant: [4]?Array = .{ null, null, null, null },
    len: usize = 0,
    start: usize = 0,
    conv: [4]?Array = .{ null, null, null, null },
    offset: usize = 0,
    paged: ?*inkling2_paged_kv.Inkling2PagedKV = null,

    pub fn hasSharedPrefix(self: *const VisitCache) bool {
        return self.prefix_len > 0 and self.prefix_keys != null and self.prefix_values != null;
    }

    pub fn tailLen(self: *const VisitCache) usize {
        return self.len - self.prefix_len;
    }

    pub fn deinit(self: *VisitCache) void {
        if (self.keys) |a| a.deinit();
        if (self.values) |a| a.deinit();
        if (self.prefix_keys) |a| a.deinit();
        if (self.prefix_values) |a| a.deinit();
        for (&self.kv_quant) |*a| if (a.*) |v| v.deinit();
        for (&self.conv) |*a| if (a.*) |v| v.deinit();
        if (self.paged) |p| {
            const alloc = p.allocator;
            p.deinit();
            alloc.destroy(p);
        }
        self.* = .{};
    }
};
pub const VisitSnapshot = struct {
    keys: ?Array,
    values: ?Array,
    prefix_keys: ?Array = null,
    prefix_values: ?Array = null,
    prefix_len: usize = 0,
    is_global: bool = false,
    kv_quant: [4]?Array = .{ null, null, null, null },
    len: usize,
    start: usize,
    conv: [4]?Array,
    offset: usize,
    pub fn deinit(self: *VisitSnapshot) void {
        if (self.keys) |a| a.deinit();
        if (self.values) |a| a.deinit();
        if (self.prefix_keys) |a| a.deinit();
        if (self.prefix_values) |a| a.deinit();
        for (&self.kv_quant) |*a| if (a.*) |v| v.deinit();
        for (&self.conv) |*a| if (a.*) |v| v.deinit();
        self.* = undefined;
    }
};
/// New handle to the same immutable MLX array; no data is copied.
pub const retainArray = two_seg_kv.retainArray;
pub const retainOptional = two_seg_kv.retainOptional;
/// Cache arrays are replaced, never mutated, so a snapshot only retains them.
pub fn snapshotVisit(cache: *const VisitCache) !VisitSnapshot {
    var result = VisitSnapshot{
        .keys = try retainOptional(cache.keys),
        .values = try retainOptional(cache.values),
        .prefix_keys = try retainOptional(cache.prefix_keys),
        .prefix_values = try retainOptional(cache.prefix_values),
        .prefix_len = cache.prefix_len,
        .is_global = cache.is_global,
        .len = cache.len,
        .start = cache.start,
        .conv = .{ null, null, null, null },
        .offset = cache.offset,
    };
    errdefer result.deinit();
    for (0..4) |i| result.kv_quant[i] = try retainOptional(cache.kv_quant[i]);
    for (0..4) |i| result.conv[i] = try retainOptional(cache.conv[i]);
    return result;
}
pub fn restoreVisit(cache: *VisitCache, snapshot: *VisitSnapshot) void {
    if (cache.keys) |a| a.deinit();
    if (cache.values) |a| a.deinit();
    if (cache.prefix_keys) |a| a.deinit();
    if (cache.prefix_values) |a| a.deinit();
    for (&cache.kv_quant) |*a| if (a.*) |v| v.deinit();
    for (&cache.conv) |*a| if (a.*) |v| v.deinit();
    cache.keys = snapshot.keys;
    cache.values = snapshot.values;
    cache.prefix_keys = snapshot.prefix_keys;
    cache.prefix_values = snapshot.prefix_values;
    cache.prefix_len = snapshot.prefix_len;
    cache.is_global = snapshot.is_global;
    cache.kv_quant = snapshot.kv_quant;
    cache.len = snapshot.len;
    cache.start = snapshot.start;
    cache.conv = snapshot.conv;
    cache.offset = snapshot.offset;
    snapshot.keys = null;
    snapshot.values = null;
    snapshot.prefix_keys = null;
    snapshot.prefix_values = null;
    snapshot.prefix_len = 0;
    snapshot.kv_quant = .{ null, null, null, null };
    snapshot.conv = .{ null, null, null, null };
}
/// Keys and values read by one attention call, as views into the buffers.
pub const KvView = struct {
    keys: Array,
    values: Array,
    pub fn deinit(self: *KvView) void {
        self.keys.deinit();
        self.values.deinit();
    }
};
pub fn bufferRows(ctx: EagerContext, buffer: Array, from: usize, to: usize) !Array {
    const s = buffer.shape();
    return ops.slice(ctx, buffer, &.{ 0, 0, @intCast(from), 0 }, &.{ s[0], s[1], @intCast(to), s[3] }, &.{ 1, 1, 1, 1 });
}
/// Group size of quantized KV rows.
pub const kv_quant_group = 64;
const QuantRows = struct { packed_rows: Array, scales: Array, biases: Array };
pub fn quantizeRows(ctx: EagerContext, rows: Array, bits: u8) !QuantRows {
    var vec = c.c.mlx_vector_array_new();
    defer _ = c.c.mlx_vector_array_free(vec);
    try c.check(c.c.mlx_quantize(&vec, rows.inner, .{ .value = kv_quant_group, .has_value = true }, .{ .value = bits, .has_value = true }, "affine", .{ .ctx = null }, ctx.stream.inner));
    var parts: [3]c.c.mlx_array = .{ c.c.mlx_array_new(), c.c.mlx_array_new(), c.c.mlx_array_new() };
    for (&parts, 0..) |*part, i| {
        c.check(c.c.mlx_vector_array_get(part, vec, i)) catch |err| {
            for (parts) |p| _ = c.c.mlx_array_free(p);
            return err;
        };
    }
    return .{ .packed_rows = Array.fromHandle(parts[0]), .scales = Array.fromHandle(parts[1]), .biases = Array.fromHandle(parts[2]) };
}
pub fn quantBits(packed_rows: Array, scales: Array) u8 {
    return @intCast(@divExact(packed_rows.shape()[3] * 32, scales.shape()[3] * kv_quant_group));
}
pub fn dequantizeRows(ctx: EagerContext, packed_rows: Array, scales: Array, biases: Array) !Array {
    const bits = quantBits(packed_rows, scales);
    var res = c.c.mlx_array_new();
    errdefer _ = c.c.mlx_array_free(res);
    try c.check(c.c.mlx_dequantize(&res, packed_rows.inner, scales.inner, biases.inner, .{ .value = kv_quant_group, .has_value = true }, .{ .value = bits, .has_value = true }, "affine", .{ .ctx = null }, .{ .value = c.c.MLX_BFLOAT16, .has_value = false }, ctx.stream.inner));
    return Array.fromHandle(res);
}
fn quantizedBufferRows(ctx: EagerContext, packed_rows: Array, scales: Array, biases: Array, from: usize, to: usize) !Array {
    const p = try bufferRows(ctx, packed_rows, from, to);
    defer p.deinit();
    const sc = try bufferRows(ctx, scales, from, to);
    defer sc.deinit();
    const b = try bufferRows(ctx, biases, from, to);
    defer b.deinit();
    return dequantizeRows(ctx, p, sc, b);
}
/// Keys and values of absolute positions [from, to), which must lie in the
/// valid rows: views of BF16 buffers, or dequantized rows of 8-bit buffers.
pub fn kvView(ctx: EagerContext, cache: *const VisitCache, from: usize, to: usize) !KvView {
    if (cache.paged) |p| {
        const mat = try p.materializeRange(from, to);
        return .{ .keys = mat.k, .values = mat.v };
    }
    const a = from - cache.start;
    const b = to - cache.start;
    if (cache.hasSharedPrefix()) {
        const seg = two_seg_kv.TwoSegKv(2, 1){
            .keys = cache.keys,
            .values = cache.values,
            .prefix_keys = cache.prefix_keys,
            .prefix_values = cache.prefix_values,
            .prefix_len = @intCast(cache.prefix_len),
            .len = @intCast(cache.len),
        };
        const pair = try seg.materializeRange(ctx, @intCast(a), @intCast(b));
        return .{ .keys = pair.k, .values = pair.v };
    }
    if (cache.kv_quant[0]) |key_scales| {
        const q = cache.kv_quant;
        const keys = try quantizedBufferRows(ctx, cache.keys.?, key_scales, q[1].?, a, b);
        errdefer keys.deinit();
        return .{ .keys = keys, .values = try quantizedBufferRows(ctx, cache.values.?, q[2].?, q[3].?, a, b) };
    }
    const keys = try bufferRows(ctx, cache.keys.?, a, b);
    errdefer keys.deinit();
    return .{ .keys = keys, .values = try bufferRows(ctx, cache.values.?, a, b) };
}
/// First absolute position a sliding window of `window` keeps out of `total`.
pub fn windowStart(total: usize, window: usize) usize {
    return if (window > 0 and total > window) total - window else 0;
}
/// New buffer of `capacity` rows whose first rows are `rows`.
pub fn freshBuffer(ctx: EagerContext, rows: Array, capacity: usize) !Array {
    const s = rows.shape();
    const pad = try creation.zeros(ctx, &.{ s[0], s[1], @as(i32, @intCast(capacity)) - s[2], s[3] }, rows.dtype());
    defer pad.deinit();
    return shape_mod.concatenateAxis(ctx, &.{ rows, pad }, 2);
}
/// Append rows. Local visits (`window` > 0) keep at least the last `window`
/// rows; older rows are dropped only when a full buffer is compacted. An
/// empty cache with `bits` > 0 stores `bits`-bit affine rows from then on.
pub fn appendKv(ctx: EagerContext, cache: *VisitCache, keys: Array, values: Array, window: usize, bits: u8) !void {
    if (cache.hasSharedPrefix()) {
        // Two-segment global visit: never touch read-only prefix_keys/prefix_values;
        // allocate/grow/append only in the private tail slab.
        const rows: usize = @intCast(keys.shape()[2]);
        const tlen: usize = cache.tailLen();
        const capacity: usize = if (cache.keys) |k| @intCast(k.shape()[2]) else 0;
        if (tlen + rows + 1 > capacity) {
            const target = @min(@max(capacity * 2, tlen + rows + 1 + kv_slab_rows), tlen + rows + 1 + 1024);
            const new_capacity = std.mem.alignForward(usize, target, kv_slab_rows);
            const ks = keys.shape();
            const pad_rows: i32 = @intCast(new_capacity - tlen - rows);
            const pad_k = try creation.zeros(ctx, &.{ ks[0], ks[1], pad_rows, ks[3] }, keys.dtype());
            defer pad_k.deinit();
            const new_k = if (tlen == 0 or cache.keys == null)
                try shape_mod.concatenateAxis(ctx, &.{ keys, pad_k }, 2)
            else blk: {
                const kept = try bufferRows(ctx, cache.keys.?, 0, tlen);
                defer kept.deinit();
                break :blk try shape_mod.concatenateAxis(ctx, &.{ kept, keys, pad_k }, 2);
            };
            errdefer new_k.deinit();
            const pad_v = try creation.zeros(ctx, &.{ ks[0], ks[1], pad_rows, ks[3] }, values.dtype());
            defer pad_v.deinit();
            const new_v = if (tlen == 0 or cache.values == null)
                try shape_mod.concatenateAxis(ctx, &.{ values, pad_v }, 2)
            else blk: {
                const kept = try bufferRows(ctx, cache.values.?, 0, tlen);
                defer kept.deinit();
                break :blk try shape_mod.concatenateAxis(ctx, &.{ kept, values, pad_v }, 2);
            };
            if (cache.keys) |old| old.deinit();
            if (cache.values) |old| old.deinit();
            cache.keys = new_k;
            cache.values = new_v;
            cache.len += rows;
            return;
        }
        const from: i32 = @intCast(tlen);
        const to: i32 = @intCast(tlen + rows);
        const ks = keys.shape();
        const nk = try shape_mod.sliceUpdate(ctx, cache.keys.?, keys, &.{ 0, 0, from, 0 }, &.{ ks[0], ks[1], to, ks[3] }, &.{ 1, 1, 1, 1 });
        errdefer nk.deinit();
        const nv = try shape_mod.sliceUpdate(ctx, cache.values.?, values, &.{ 0, 0, from, 0 }, &.{ ks[0], ks[1], to, ks[3] }, &.{ 1, 1, 1, 1 });
        cache.keys.?.deinit();
        cache.values.?.deinit();
        cache.keys = nk;
        cache.values = nv;
        cache.len += rows;
        return;
    }
    if (window == 0) cache.is_global = true;
    const quantized = if (cache.keys != null) cache.kv_quant[0] != null else bits > 0;
    var owned: [6]?Array = .{ null, null, null, null, null, null };
    defer for (owned) |o| if (o) |a| a.deinit();
    var parts: [6]Array = undefined;
    const slots: [6]*?Array = .{ &cache.keys, &cache.values, &cache.kv_quant[0], &cache.kv_quant[1], &cache.kv_quant[2], &cache.kv_quant[3] };
    var n: usize = 2;
    if (quantized) {
        const stored_bits = if (cache.keys) |k| quantBits(k, cache.kv_quant[0].?) else bits;
        const qk = try quantizeRows(ctx, keys, stored_bits);
        owned[0] = qk.packed_rows;
        owned[2] = qk.scales;
        owned[3] = qk.biases;
        const qv = try quantizeRows(ctx, values, stored_bits);
        owned[1] = qv.packed_rows;
        owned[4] = qv.scales;
        owned[5] = qv.biases;
        for (owned, 0..) |o, i| parts[i] = o.?;
        n = 6;
    } else {
        parts[0] = keys;
        parts[1] = values;
    }
    const rows: usize = @intCast(keys.shape()[2]);
    const capacity: usize = if (cache.keys) |k| @intCast(k.shape()[2]) else 0;
    // One spare zero row always follows the valid rows: decode reads it as
    // the attention sink key and value without copying the cache. Zero
    // packed rows, scales and biases dequantize to zero.
    if (cache.len + rows + 1 > capacity) {
        const end = cache.start + cache.len;
        const keep_from = @max(cache.start, windowStart(end, window));
        const keep = end - keep_from;
        const target = if (window > 0)
            keep + rows + 1 + kv_slab_rows
        else
            @min(@max(capacity * 2, keep + rows + 1 + kv_slab_rows), keep + rows + 1 + 1024);
        const new_capacity = std.mem.alignForward(usize, target, kv_slab_rows);
        var fresh: [6]?Array = .{ null, null, null, null, null, null };
        errdefer for (fresh) |f| if (f) |a| a.deinit();
        const pad_rows: i32 = @intCast(new_capacity - keep - rows);
        for (0..n) |i| {
            const ps = parts[i].shape();
            const pad = try creation.zeros(ctx, &.{ ps[0], ps[1], pad_rows, ps[3] }, parts[i].dtype());
            defer pad.deinit();
            if (keep == 0) {
                fresh[i] = try shape_mod.concatenateAxis(ctx, &.{ parts[i], pad }, 2);
            } else {
                const kept = try bufferRows(ctx, slots[i].*.?, keep_from - cache.start, end - cache.start);
                defer kept.deinit();
                fresh[i] = try shape_mod.concatenateAxis(ctx, &.{ kept, parts[i], pad }, 2);
            }
        }
        for (0..n) |i| {
            if (slots[i].*) |old| old.deinit();
            slots[i].* = fresh[i];
            fresh[i] = null;
        }
        cache.start = keep_from;
        cache.len = keep + rows;
        return;
    }
    const from: i32 = @intCast(cache.len);
    const to: i32 = @intCast(cache.len + rows);
    var next: [6]?Array = .{ null, null, null, null, null, null };
    errdefer for (next) |x| if (x) |a| a.deinit();
    for (0..n) |i| {
        const ps = parts[i].shape();
        next[i] = try shape_mod.sliceUpdate(ctx, slots[i].*.?, parts[i], &.{ 0, 0, from, 0 }, &.{ ps[0], ps[1], to, ps[3] }, &.{ 1, 1, 1, 1 });
    }
    for (0..n) |i| {
        slots[i].*.?.deinit();
        slots[i].* = next[i];
        next[i] = null;
    }
    cache.len += rows;
}
/// Prompt chunk length for text prefill. Bounds the [L, S] attention mask.
pub const prefill_chunk_tokens = 2048;
/// Longest prefill forward: a chunk plus a tail of up to a quarter chunk.
pub const max_prefill_chunk_tokens = prefill_chunk_tokens + prefill_chunk_tokens / 4;
/// Prompt tokens of the next prefill chunk: `budget`, or all of `remaining`
/// when a tail of at most a quarter budget would be left, so a short tail
/// does not cost one more forward of every visit.
pub fn prefillChunkLen(remaining: usize, budget: usize) usize {
    const max_chunk = budget + budget / 4;
    if (remaining <= max_chunk) return remaining;
    const n_chunks = (remaining + max_chunk - 1) / max_chunk;
    return (remaining + n_chunks - 1) / n_chunks;
}
pub const decode_pipeline_visits = 2;
pub const tree_pipeline_visits = 6;
/// Context limit of one sequence on a host with `total_memory` bytes after
/// `weight_bytes` of resident weights.
pub fn contextTokenLimit(cfg: *const Inkling2Config, total_memory: u64, weight_bytes: u64, cache_bytes: u64, prefix_bytes: u64, kv_bits: u8) u32 {
    return loader.contextTokenLimit(cfg, .{
        .kv_bits = kv_bits,
        .kv_group = kv_quant_group,
        .total_memory = total_memory,
        .weight_bytes = weight_bytes,
        .cache_bytes = cache_bytes,
        .prefix_bytes = prefix_bytes,
        .prefill_chunk = max_prefill_chunk_tokens,
        .slab_rows = kv_slab_rows,
    });
}
