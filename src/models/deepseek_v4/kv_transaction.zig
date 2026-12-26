// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

//! DeepSeek-V4 atomic KV cache transactions, DSpark verification request
//! transactions, and packed-expert directory validation.

const std = @import("std");
const metal_shim = @import("../../metal_infer/metal_shim.zig");
const sampling_mod = @import("../../sampling.zig");
const chunk_planner = @import("../../native_chunk_planner.zig");

pub const TelemetryPhase = enum(c_int) {
    prefill = 0,
    decode = 1,
    verify = 2,
};

pub const MAX_KV_LAYERS: usize = 64;

/// Persistent per-layer f16 MLA KV cache backed by shared Metal buffers
/// (`[max_seq, kv_lora_rank]` f16 per layer).
pub const Dsv4KvCache = struct {
    allocator: std.mem.Allocator,
    n_layers: usize,
    max_seq: usize,
    kv_lora_rank: usize,
    layer_bufs: []?*anyopaque,
    committed_len: usize = 0,
    generation: u64 = 1,
    active_tx: bool = false,

    pub fn init(
        allocator: std.mem.Allocator,
        dev: *anyopaque,
        n_layers: usize,
        max_seq: usize,
        kv_lora_rank: usize,
    ) !Dsv4KvCache {
        if (n_layers == 0 or n_layers > MAX_KV_LAYERS or max_seq == 0 or kv_lora_rank == 0) {
            return error.InvalidKvConfig;
        }
        const layer_bufs = try allocator.alloc(?*anyopaque, n_layers);
        @memset(layer_bufs, null);
        errdefer {
            for (layer_bufs) |*b| metal_shim.release(b);
            allocator.free(layer_bufs);
        }

        const bytes_per_layer = max_seq * kv_lora_rank * @sizeOf(u16);
        for (0..n_layers) |l| {
            const buf = metal_shim.allocBuf(dev, bytes_per_layer, false) orelse return error.OutOfMemory;
            layer_bufs[l] = buf;
            if (metal_shim.c_api.dmlx_mtl_buf_contents(buf)) |raw| {
                @memset(@as([*]u8, @ptrCast(raw))[0..bytes_per_layer], 0);
            }
        }

        return .{
            .allocator = allocator,
            .n_layers = n_layers,
            .max_seq = max_seq,
            .kv_lora_rank = kv_lora_rank,
            .layer_bufs = layer_bufs,
        };
    }

    pub fn deinit(self: *Dsv4KvCache) void {
        for (self.layer_bufs) |*b| metal_shim.release(b);
        self.allocator.free(self.layer_bufs);
    }

    pub fn layerMetalBuf(self: *const Dsv4KvCache, layer: usize) ?*anyopaque {
        if (layer >= self.n_layers) return null;
        return self.layer_bufs[layer];
    }

    pub fn layerHostSlice(self: *const Dsv4KvCache, layer: usize) ?[]u16 {
        const buf = self.layerMetalBuf(layer) orelse return null;
        const ptr = metal_shim.c_api.dmlx_mtl_buf_contents(buf) orelse return null;
        return @as([*]u16, @ptrCast(@alignCast(ptr)))[0 .. self.max_seq * self.kv_lora_rank];
    }

    pub fn clearRange(self: *Dsv4KvCache, start_pos: usize, count: usize) void {
        if (count == 0 or start_pos >= self.max_seq) return;
        const clamped = @min(count, self.max_seq - start_pos);
        const start_elem = start_pos * self.kv_lora_rank;
        const elem_count = clamped * self.kv_lora_rank;
        for (0..self.n_layers) |l| {
            if (self.layerHostSlice(l)) |slice| {
                @memset(slice[start_elem..][0..elem_count], 0);
            }
        }
    }

    pub fn reset(self: *Dsv4KvCache) void {
        self.clearRange(0, self.committed_len);
        self.committed_len = 0;
        self.active_tx = false;
        self.generation +%= 1;
    }

    /// FNV-1a digest over all committed KV rows (useful for deterministic parity checks).
    pub fn committedDigest(self: *const Dsv4KvCache) u64 {
        var h: u64 = 14_695_981_039_346_656_037;
        const elems = self.committed_len * self.kv_lora_rank;
        for (0..self.n_layers) |l| {
            const slice = self.layerHostSlice(l) orelse continue;
            const bytes = std.mem.sliceAsBytes(slice[0..elems]);
            for (bytes) |b| {
                h ^= b;
                h *%= 1_099_511_628_211;
            }
        }
        return h;
    }
};

pub const KvTxMode = enum {
    prefill,
    verify,
};

/// Explicit atomic transaction over `Dsv4KvCache`.
/// Ensures speculative verification or chunked prefill cannot leak partial
/// layer KV mutations on error or rejection.
pub const KvTransaction = struct {
    cache: *Dsv4KvCache,
    mode: KvTxMode,
    start_pos: usize,
    n_tokens: usize,
    generation: u64,
    staged_mask: u64 = 0,
    active: bool = true,

    pub fn begin(
        cache: *Dsv4KvCache,
        start_pos: usize,
        n_tokens: usize,
        mode: KvTxMode,
    ) !KvTransaction {
        if (cache.active_tx) return error.TransactionAlreadyActive;
        if (n_tokens == 0 or start_pos != cache.committed_len or start_pos + n_tokens > cache.max_seq) {
            return error.InvalidKvTransactionRange;
        }
        cache.active_tx = true;
        return .{
            .cache = cache,
            .mode = mode,
            .start_pos = start_pos,
            .n_tokens = n_tokens,
            .generation = cache.generation,
        };
    }

    pub fn stageLayer(self: *KvTransaction, layer: usize) !void {
        if (!self.active or self.cache.generation != self.generation or layer >= self.cache.n_layers) {
            return error.InvalidKvTransactionState;
        }
        const bit: u64 = @as(u64, 1) << @intCast(layer);
        if ((self.staged_mask & bit) != 0) return error.LayerAlreadyStaged;
        self.staged_mask |= bit;
    }

    fn allLayersMask(n_layers: usize) u64 {
        if (n_layers >= 64) return std.math.maxInt(u64);
        return (@as(u64, 1) << @intCast(n_layers)) - 1;
    }

    pub fn commit(self: *KvTransaction, accepted_tokens: usize) !void {
        if (!self.active or self.cache.generation != self.generation or accepted_tokens > self.n_tokens) {
            return error.InvalidKvCommit;
        }
        if (accepted_tokens > 0 and self.staged_mask != allLayersMask(self.cache.n_layers)) {
            return error.IncompleteLayerStaging;
        }
        if (accepted_tokens < self.n_tokens) {
            self.cache.clearRange(self.start_pos + accepted_tokens, self.n_tokens - accepted_tokens);
        }
        self.cache.committed_len = self.start_pos + accepted_tokens;
        self.cache.generation +%= 1;
        self.cache.active_tx = false;
        self.active = false;
    }

    pub fn abort(self: *KvTransaction) void {
        if (!self.active) return;
        self.cache.clearRange(self.start_pos, self.n_tokens);
        self.cache.committed_len = self.start_pos;
        self.cache.generation +%= 1;
        self.cache.active_tx = false;
        self.active = false;
    }
};

// ============================================================================
// DSpark verification request transaction & commit coordinator
// ============================================================================

pub const DSparkVerifyRequestState = struct {
    position: usize,
    token_cursor: usize,
    emitted_tokens: usize,
    token_buffer: []u32,
    current_hidden: []f32,
};

fn f32SlicesOverlap(a: []const f32, b: []const f32) bool {
    if (a.len == 0 or b.len == 0) return false;
    const a_start = @intFromPtr(a.ptr);
    const b_start = @intFromPtr(b.ptr);
    const a_end = a_start + a.len * @sizeOf(f32);
    const b_end = b_start + b.len * @sizeOf(f32);
    return a_start < b_end and b_start < a_end;
}

/// Request-level transaction guarding position, token cursor, current hidden,
/// and sampler RNG until a verified speculative prefix commits.
pub const DSparkVerifyRequestTransaction = struct {
    const max_staged_tokens = 8;

    active: bool = false,
    start_position: usize = 0,
    original_token_cursor: usize = 0,
    external_emit_floor: usize = 0,
    hidden_width: usize = 0,
    staged_tokens: []const u32 = &.{},
    staged_hidden_rows: []const f32 = &.{},
    committed_base_hidden: []const f32 = &.{},
    original_hidden: []f32 = &.{},
    original_prng: std.Random.DefaultPrng = std.Random.DefaultPrng.init(0),
    row_prng: [max_staged_tokens]std.Random.DefaultPrng = undefined,
    recorded_rows: usize = 0,

    pub fn begin(
        state: *const DSparkVerifyRequestState,
        sampler: *const sampling_mod.SamplerConfig,
        staged_tokens: []const u32,
        staged_hidden_rows: []const f32,
        original_hidden_storage: []f32,
    ) !DSparkVerifyRequestTransaction {
        if (staged_tokens.len == 0 or
            staged_tokens.len > max_staged_tokens or
            state.current_hidden.len == 0 or
            original_hidden_storage.len != state.current_hidden.len or
            staged_hidden_rows.len != staged_tokens.len * state.current_hidden.len or
            state.token_cursor > state.token_buffer.len or
            state.emitted_tokens > state.token_cursor or
            f32SlicesOverlap(original_hidden_storage, state.current_hidden) or
            f32SlicesOverlap(original_hidden_storage, staged_hidden_rows) or
            f32SlicesOverlap(state.current_hidden, staged_hidden_rows))
        {
            return error.InvalidVerifyRequestState;
        }
        @memcpy(original_hidden_storage, state.current_hidden);
        return .{
            .active = true,
            .start_position = state.position,
            .original_token_cursor = state.token_cursor,
            .external_emit_floor = state.emitted_tokens,
            .hidden_width = state.current_hidden.len,
            .staged_tokens = staged_tokens,
            .staged_hidden_rows = staged_hidden_rows,
            .original_hidden = original_hidden_storage,
            .original_prng = sampler.prng,
        };
    }

    pub fn setCommittedBaseHidden(
        self: *DSparkVerifyRequestTransaction,
        hidden: []const f32,
    ) !void {
        if (!self.active or hidden.len != self.hidden_width or
            f32SlicesOverlap(hidden, self.original_hidden) or
            f32SlicesOverlap(hidden, self.staged_hidden_rows))
        {
            return error.InvalidVerifyBaseHidden;
        }
        self.committed_base_hidden = hidden;
    }

    pub fn recordSampledRow(
        self: *DSparkVerifyRequestTransaction,
        row: usize,
        sampler: *const sampling_mod.SamplerConfig,
    ) !void {
        if (!self.active or row != self.recorded_rows or
            row >= self.staged_tokens.len)
        {
            return error.InvalidVerifyRowOrder;
        }
        self.row_prng[row] = sampler.prng;
        self.recorded_rows += 1;
    }

    pub fn commitPrefix(
        self: *DSparkVerifyRequestTransaction,
        accepted: usize,
        state: *DSparkVerifyRequestState,
        sampler: *sampling_mod.SamplerConfig,
    ) !void {
        if (!self.active or accepted > self.staged_tokens.len or
            accepted > self.recorded_rows or
            state.position != self.start_position or
            state.token_cursor != self.original_token_cursor or
            state.emitted_tokens != self.external_emit_floor or
            state.current_hidden.len != self.hidden_width or
            accepted > state.token_buffer.len - state.token_cursor)
        {
            return error.InvalidVerifyCommit;
        }
        if (accepted > 0) {
            @memcpy(
                state.token_buffer[state.token_cursor..][0..accepted],
                self.staged_tokens[0..accepted],
            );
            const hidden_start = (accepted - 1) * self.hidden_width;
            @memcpy(
                state.current_hidden,
                self.staged_hidden_rows[hidden_start..][0..self.hidden_width],
            );
            sampler.prng = self.row_prng[accepted - 1];
        } else {
            const base_hidden = if (self.committed_base_hidden.len == self.hidden_width)
                self.committed_base_hidden
            else
                self.original_hidden;
            @memcpy(state.current_hidden, base_hidden);
            sampler.prng = self.original_prng;
        }
        state.position = self.start_position + accepted;
        state.token_cursor = self.original_token_cursor + accepted;
        self.active = false;
    }

    pub fn abort(
        self: *DSparkVerifyRequestTransaction,
        state: *DSparkVerifyRequestState,
        sampler: *sampling_mod.SamplerConfig,
    ) !void {
        if (!self.active) return error.InvalidVerifyAbort;
        if (state.emitted_tokens != self.external_emit_floor) {
            return error.ExternalEmissionAdvanced;
        }
        if (state.current_hidden.len != self.hidden_width or
            self.original_token_cursor > state.token_buffer.len)
        {
            return error.InvalidVerifyAbort;
        }
        state.position = self.start_position;
        state.token_cursor = self.original_token_cursor;
        @memcpy(state.current_hidden, self.original_hidden);
        sampler.prng = self.original_prng;
        self.active = false;
    }
};

pub fn runDSparkVerificationScope(context: anytype) !void {
    context.setAccumulate(false);
    context.setPhase(.verify);
    defer {
        context.setAccumulate(true);
        context.setPhase(.decode);
    }
    try context.forwardBatch();
}

pub const DSparkPostCommitSampleKind = enum { correction, bonus };

pub const DSparkFinalizeOutcome = struct {
    generated: usize,
    hit_eos: bool,
};

pub fn finalizeDSparkVerification(
    context: anytype,
    verify_len: usize,
    accepted: usize,
    rejection_row: ?usize,
    accepted_eos: bool,
) !DSparkFinalizeOutcome {
    if (verify_len == 0 or accepted > verify_len or
        (rejection_row != null and rejection_row.? != accepted) or
        (accepted_eos and accepted == 0))
    {
        return error.InvalidVerifyDecision;
    }

    try context.commitDSpark(accepted);
    try context.commitTarget(accepted + 1);
    try context.commitRequest(accepted);

    var generated = accepted;
    var hit_eos = accepted_eos;
    if (!hit_eos) {
        if (rejection_row) |row| {
            if (!context.canAppend()) return error.InvalidVerifyOutputCapacity;
            const correction = try context.samplePostCommit(.correction, row);
            try context.appendToken(correction);
            generated += 1;
            hit_eos = context.isEos(correction);
        } else if (accepted == verify_len and context.canAppend()) {
            const bonus = try context.samplePostCommit(.bonus, verify_len);
            try context.appendToken(bonus);
            generated += 1;
            hit_eos = context.isEos(bonus);
        }
    }
    return .{ .generated = generated, .hit_eos = hit_eos };
}

pub fn publishCommittedDSparkTokens(
    token_buffer: []const u32,
    start_cursor: usize,
    end_cursor: usize,
    remaining_budget: usize,
    eos_token: u32,
    callback: *const fn (*anyopaque, u32, bool) void,
    callback_ctx: *anyopaque,
) void {
    var idx = start_cursor;
    while (idx < end_cursor) : (idx += 1) {
        const tok = token_buffer[idx];
        const is_last = (idx + 1 == end_cursor) and (remaining_budget == 0 or tok == eos_token);
        callback(callback_ctx, tok, is_last);
    }
}

// ============================================================================
// Packed-expert directory validation (43-layer DeepSeek-V4 exact-Q4 contract)
// ============================================================================

const PACKED_MANIFEST_VERSION: i64 = 1;
const PACKED_N_LAYERS: usize = 43;
const PACKED_N_EXPERTS: i64 = 256;
const PACKED_EXPERT_BYTES: i64 = @intCast(chunk_planner.exact_q4_expert_bytes);
const PACKED_LAYER_BYTES: i64 = PACKED_EXPERT_BYTES * PACKED_N_EXPERTS;
const PACKED_COMPONENT_KEYS = [_][]const u8{
    "ffn.switch_mlp.gate_proj.weight",
    "ffn.switch_mlp.gate_proj.scales",
    "ffn.switch_mlp.up_proj.weight",
    "ffn.switch_mlp.up_proj.scales",
    "ffn.switch_mlp.down_proj.weight",
    "ffn.switch_mlp.down_proj.scales",
};
const PACKED_COMPONENT_BYTES = [_]i64{
    4_194_304,
    262_144,
    4_194_304,
    262_144,
    4_194_304,
    262_144,
};

fn jsonIntegerEquals(value: ?std.json.Value, expected: i64) bool {
    const present = value orelse return false;
    return switch (present) {
        .integer => |actual| actual == expected,
        else => false,
    };
}

fn jsonStringEquals(value: ?std.json.Value, expected: []const u8) bool {
    const present = value orelse return false;
    return switch (present) {
        .string => |actual| std.mem.eql(u8, actual, expected),
        else => false,
    };
}

pub fn validatePackedExpertDir(allocator: std.mem.Allocator, packed_dir: []const u8) !void {
    if (packed_dir.len == 0) return error.MissingExpertPackedDir;

    const manifest_path = try std.fs.path.join(allocator, &.{ packed_dir, "manifest.json" });
    defer allocator.free(manifest_path);
    const manifest_path_z = try allocator.dupeZ(u8, manifest_path);
    defer allocator.free(manifest_path_z);

    const mfd = std.c.open(manifest_path_z.ptr, .{});
    if (mfd < 0) return error.InvalidExpertPackedDir;
    defer _ = std.c.close(mfd);

    var mstat: std.c.Stat = undefined;
    if (std.c.fstat(mfd, &mstat) != 0 or mstat.size <= 0 or mstat.size > 1024 * 1024) {
        return error.InvalidExpertPackedDir;
    }
    const manifest = try allocator.alloc(u8, @intCast(mstat.size));
    defer allocator.free(manifest);
    var off: usize = 0;
    while (off < manifest.len) {
        const n = std.c.read(mfd, manifest.ptr + off, manifest.len - off);
        if (n <= 0) return error.InvalidExpertPackedDir;
        off += @intCast(n);
    }

    const parsed = std.json.parseFromSlice(std.json.Value, allocator, manifest, .{}) catch
        return error.InvalidExpertPackedDir;
    defer parsed.deinit();
    const root_obj = switch (parsed.value) {
        .object => |obj| obj,
        else => return error.InvalidExpertPackedDir,
    };
    if (!jsonIntegerEquals(root_obj.get("version"), PACKED_MANIFEST_VERSION) or
        !jsonIntegerEquals(root_obj.get("n_experts"), PACKED_N_EXPERTS))
    {
        return error.InvalidExpertPackedDir;
    }
    const layers = switch (root_obj.get("layers") orelse return error.InvalidExpertPackedDir) {
        .object => |obj| obj,
        else => return error.InvalidExpertPackedDir,
    };
    if (layers.count() != PACKED_N_LAYERS) return error.InvalidExpertPackedDir;

    for (0..PACKED_N_LAYERS) |layer| {
        var key_buf: [8]u8 = undefined;
        const key = try std.fmt.bufPrint(&key_buf, "{d}", .{layer});
        const meta = switch (layers.get(key) orelse return error.InvalidExpertPackedDir) {
            .object => |obj| obj,
            else => return error.InvalidExpertPackedDir,
        };
        var name_buf: [32]u8 = undefined;
        const expected_name = try std.fmt.bufPrint(&name_buf, "layer_{d:0>2}.bin", .{layer});
        if (!jsonIntegerEquals(meta.get("expert_size"), PACKED_EXPERT_BYTES) or
            !jsonIntegerEquals(meta.get("n_experts"), PACKED_N_EXPERTS) or
            !jsonStringEquals(meta.get("file"), expected_name))
        {
            return error.InvalidExpertPackedDir;
        }
        const comps = switch (meta.get("component_sizes") orelse return error.InvalidExpertPackedDir) {
            .object => |obj| obj,
            else => return error.InvalidExpertPackedDir,
        };
        if (comps.count() != PACKED_COMPONENT_KEYS.len) return error.InvalidExpertPackedDir;
        var total: i64 = 0;
        for (PACKED_COMPONENT_KEYS, PACKED_COMPONENT_BYTES) |ckey, cbytes| {
            if (!jsonIntegerEquals(comps.get(ckey), cbytes)) return error.InvalidExpertPackedDir;
            total += cbytes;
        }
        if (total != PACKED_EXPERT_BYTES) return error.InvalidExpertPackedDir;

        const path = try std.fs.path.join(allocator, &.{ packed_dir, expected_name });
        defer allocator.free(path);
        const path_z = try allocator.dupeZ(u8, path);
        defer allocator.free(path_z);
        const fd = std.c.open(path_z.ptr, .{});
        if (fd < 0) return error.InvalidExpertPackedDir;
        defer _ = std.c.close(fd);
        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0 or st.size != PACKED_LAYER_BYTES) {
            return error.InvalidExpertPackedDir;
        }
    }
}

// ============================================================================
// Tests (real Metal shared buffers)
// ============================================================================

test "Dsv4KvCache and KvTransaction enforce atomic staging, partial prefix commit, and abort rollback" {
    const dev = metal_shim.c_api.dmlx_mtl_create_default_device() orelse return error.SkipZigTest;
    defer metal_shim.c_api.dmlx_mtl_release(dev);

    var kv = try Dsv4KvCache.init(std.testing.allocator, dev, 2, 16, 8);
    defer kv.deinit();

    // 1. Prefill 3 tokens across both layers and commit.
    var tx1 = try KvTransaction.begin(&kv, 0, 3, .prefill);
    for (0..2) |l| {
        const s = kv.layerHostSlice(l).?;
        @memset(s[0 .. 3 * 8], @intCast(0x1000 + l));
        try tx1.stageLayer(l);
    }
    try std.testing.expectError(error.LayerAlreadyStaged, tx1.stageLayer(0));
    try tx1.commit(3);
    try std.testing.expectEqual(@as(usize, 3), kv.committed_len);
    const digest_after_3 = kv.committedDigest();

    // 2. Speculative verify of 4 tokens where only 2 are accepted -> rows [5..7) must be wiped.
    var tx2 = try KvTransaction.begin(&kv, 3, 4, .verify);
    for (0..2) |l| {
        const s = kv.layerHostSlice(l).?;
        @memset(s[3 * 8 .. 7 * 8], 0x2222);
        try tx2.stageLayer(l);
    }
    try tx2.commit(2);
    try std.testing.expectEqual(@as(usize, 5), kv.committed_len);
    for (0..2) |l| {
        const s = kv.layerHostSlice(l).?;
        try std.testing.expectEqual(@as(u16, 0x2222), s[4 * 8]);
        try std.testing.expectEqual(@as(u16, 0), s[5 * 8]);
        try std.testing.expectEqual(@as(u16, 0), s[6 * 8]);
    }

    // 3. Aborted transaction must restore committed_len and zero staged rows.
    const digest_after_5 = kv.committedDigest();
    var tx3 = try KvTransaction.begin(&kv, 5, 3, .verify);
    @memset(kv.layerHostSlice(0).?[5 * 8 .. 8 * 8], 0x9999);
    try tx3.stageLayer(0);
    // Missing layer 1 staging rejects non-zero commit.
    try std.testing.expectError(error.IncompleteLayerStaging, tx3.commit(1));
    tx3.abort();
    try std.testing.expectEqual(@as(usize, 5), kv.committed_len);
    try std.testing.expectEqual(digest_after_5, kv.committedDigest());
    try std.testing.expectEqual(@as(u16, 0), kv.layerHostSlice(0).?[5 * 8]);

    // 4. Reset restores empty state cleanly.
    kv.reset();
    try std.testing.expectEqual(@as(usize, 0), kv.committed_len);
    try std.testing.expect(kv.committedDigest() != digest_after_3);
}
