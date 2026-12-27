// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

//! DeepSeek-V4 atomic KV cache transactions, DSpark verification request
//! transactions, and packed-expert directory validation.

const std = @import("std");
const metal_shim = @import("../../metal_infer/metal_shim.zig");
const paged_kv_mod = @import("../../metal_infer/paged_kv_pool.zig");
const chunk_planner = @import("../../native_chunk_planner.zig");
const nw = @import("../common/native_weights.zig");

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

/// Quantized block-paged MLA KV tier (`head_dim = 512`, `rope_dim = 64`,
/// `12,288 B = 3 x 4 KiB` NVMe sectors per 16-token block) with Mode B
/// watermark-triggered `F_NOCACHE` cold spilling and Hadamard DC-Box indexing.
pub const Dsv4PagedKvTier = struct {
    store: *paged_kv_mod.PagedKvStore,
    psos: paged_kv_mod.PagedKvPipelines,

    pub fn init(
        allocator: std.mem.Allocator,
        dev: *anyopaque,
        n_layers: u16,
        max_seq: u32,
        ram_budget_bytes: usize,
    ) !Dsv4PagedKvTier {
        var psos = try paged_kv_mod.PagedKvPipelines.initFromDevice(dev, 512, "dsv4_mla_paged");
        errdefer psos.deinit();
        const geom = paged_kv_mod.KvGeometry{
            .n_layers = n_layers,
            .n_kv_heads = 1,
            .head_dim = 512,
            .rope_dim = 64,
            .layout = .mla_latent,
            .format = .hadamard_q8,
            .index_kind = .hadamard_dc_box,
            .max_seq = max_seq,
        };
        const store = try paged_kv_mod.PagedKvStore.init(allocator, dev, geom, ram_budget_bytes, null);
        return .{ .store = store, .psos = psos };
    }

    pub fn deinit(self: *Dsv4PagedKvTier) void {
        self.store.deinit();
        self.psos.deinit();
    }

    pub fn sealBlocksFromMla(
        self: *Dsv4PagedKvTier,
        queue: *anyopaque,
        k_latent_bufs: []const ?*anyopaque,
        k_rope_bufs: []const ?*anyopaque,
        start_block: u32,
        n_blocks: u32,
        src_is_bf16: bool,
        src_cap: u32,
        src_token_off: u32,
    ) !void {
        if (n_blocks == 0) return;
        try self.store.prepareBlocksForSeal(start_block, n_blocks);
        const cb = metal_shim.c_api.dmlx_mtl_cmdbuf_create(queue, 0) orelse return error.MetalAlloc;
        defer metal_shim.c_api.dmlx_mtl_release(cb);
        const enc = metal_shim.c_api.dmlx_mtl_enc_compute(cb, 1) orelse return error.MetalAlloc;
        defer metal_shim.c_api.dmlx_mtl_release(enc);
        var ec = metal_shim.EncoderCache{};
        for (0..self.store.layers.len) |li| {
            self.store.encodeSealLayer(
                enc,
                &ec,
                &self.psos,
                li,
                k_latent_bufs[li],
                k_rope_bufs[li],
                start_block,
                n_blocks,
                src_is_bf16,
                false,
                src_cap,
                src_token_off,
            );
        }
        metal_shim.c_api.dmlx_mtl_enc_end(enc);
        if (metal_shim.c_api.dmlx_mtl_cmdbuf_commit_and_wait(cb, "dsv4_mla_seal") != 0) {
            return error.MetalCommandFailed;
        }
        try self.store.notifyBlocksSealed(start_block, n_blocks);
    }

    pub fn resolveColdBlocks(self: *Dsv4PagedKvTier, layer_idx: usize, blocks: []const u32) !usize {
        return self.store.resolveColdBlocks(layer_idx, blocks);
    }

    pub fn rollbackTo(self: *Dsv4PagedKvTier, new_tokens: u32) void {
        self.store.rollbackTo(new_tokens);
    }

    pub fn stats(self: *const Dsv4PagedKvTier) paged_kv_mod.PagedKvStats {
        return self.store.stats();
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
    const manifest = nw.readFileAlloc(allocator, manifest_path) catch return error.InvalidExpertPackedDir;
    defer allocator.free(manifest);
    if (manifest.len == 0 or manifest.len > 1024 * 1024) return error.InvalidExpertPackedDir;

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

test "Dsv4PagedKvTier: MLA head_dim=512 + rope_dim=64 Mode B NVMe eviction, cold fetch, and rollback" {
    var dba: std.heap.DebugAllocator(.{ .stack_trace_frames = 0 }) = .init;
    const alloc = dba.allocator();
    defer std.debug.assert(dba.deinit() == .ok);

    const dev = metal_shim.c_api.dmlx_mtl_create_default_device() orelse return error.SkipZigTest;
    defer metal_shim.c_api.dmlx_mtl_release(dev);
    const queue = metal_shim.c_api.dmlx_mtl_create_queue(dev) orelse return error.SkipZigTest;
    defer metal_shim.c_api.dmlx_mtl_release(queue);

    // 1 chunk = 64 slots x 12,288 B = 786,432 B (48 x 16 KiB VM pages).
    // Budget for 1 chunk forces Mode B eviction when sealing 80 blocks (1,280 tokens).
    var tier = try Dsv4PagedKvTier.init(alloc, dev, 1, 4096, 786_432);
    defer tier.deinit();
    try std.testing.expectEqual(@as(usize, 12_288), tier.store.geom.blockDataBytes());

    const N_BLOCKS: u32 = 80;
    const N_TOKS: u32 = N_BLOCKS * paged_kv_mod.BLOCK_TOKENS;
    const lat_buf = metal_shim.allocBuf(dev, @as(usize, N_TOKS) * 512 * @sizeOf(f32), false) orelse return error.OutOfMemory;
    defer metal_shim.c_api.dmlx_mtl_release(lat_buf);
    const rope_buf = metal_shim.allocBuf(dev, @as(usize, N_TOKS) * 64 * @sizeOf(f32), false) orelse return error.OutOfMemory;
    defer metal_shim.c_api.dmlx_mtl_release(rope_buf);

    const lp: [*]f32 = @ptrCast(@alignCast(metal_shim.c_api.dmlx_mtl_buf_contents(lat_buf).?));
    const rp: [*]f32 = @ptrCast(@alignCast(metal_shim.c_api.dmlx_mtl_buf_contents(rope_buf).?));
    for (0..N_TOKS) |t| {
        for (0..512) |d| lp[t * 512 + d] = @sin(@as(f32, @floatFromInt((t + 1) * (d + 3))) * 0.01);
        for (0..64) |d| rp[t * 64 + d] = @cos(@as(f32, @floatFromInt((t + 2) * (d + 1))) * 0.02);
    }

    const lat_arr = [_]?*anyopaque{lat_buf};
    const rope_arr = [_]?*anyopaque{rope_buf};
    try tier.sealBlocksFromMla(queue, &lat_arr, &rope_arr, 0, 64, false, N_TOKS, 0);
    try tier.sealBlocksFromMla(queue, &lat_arr, &rope_arr, 64, 16, false, N_TOKS, 64 * paged_kv_mod.BLOCK_TOKENS);

    const st = tier.stats();
    try std.testing.expectEqual(paged_kv_mod.TierMode.tiered_nvme, st.mode);
    try std.testing.expect(st.evictions >= 16);
    try std.testing.expectEqual(@as(u32, 80), st.sealed_blocks);

    // Resolve an evicted cold MLA block back from F_NOCACHE NVMe.
    var cold_blk: ?u32 = null;
    for (0..80) |bi| {
        if (tier.store.layers[0].records[bi].state == .cold) {
            cold_blk = @intCast(bi);
            break;
        }
    }
    const target = cold_blk orelse return error.ExpectedColdMlaBlock;
    try std.testing.expectEqual(@as(usize, 1), try tier.resolveColdBlocks(0, &.{target}));
    try std.testing.expectEqual(paged_kv_mod.BlockState.hot, tier.store.layers[0].records[target].state);

    // Verify rollback cleanly truncates speculative tail blocks.
    tier.rollbackTo(64 * paged_kv_mod.BLOCK_TOKENS);
    try std.testing.expectEqual(@as(u32, 64), tier.store.sealed_blocks);
}
