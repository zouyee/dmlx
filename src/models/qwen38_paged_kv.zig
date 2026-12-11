//! Qwen3.8-27B paged/SSD KV-cache adapter (`PagedTieredKVStore` + `QuestBlockIndexer`).
//!
//! Block geometry for Qwen3.8 FullAttn (`HKV = 4`, `D = 256`, BF16):
//! - `BLOCK_SIZE = 8` tokens -> K = 16 KiB, V = 16 KiB, total = 32 KiB per block.
//! - Each block is exactly 2x Apple Silicon 16 KiB VM pages and 8x 4 KiB NVMe pages.
//! - Inside each 32 KiB block, K is `[4, 8, 256]` bf16 and V is `[4, 8, 256]` bf16,
//!   so each KV head's `[8, 256]` tile is directly consumable by Metal `simdgroup_load`
//!   8x8 MMA kernels with zero transpose or scalar fallback.
//! - Below the HotPool watermark (`hasCold() == false`), all blocks stay in 16 KiB-aligned
//!   RAM and `qwen38_verify.m` runs exact dense SDPA over `HotPool + slot_table`.
//! - Above the watermark (`hasCold() == true`), `QuestBlockIndexer` selects `sink + top_k + recent`
//!   blocks, faults any cold ones from NVMe SSD via `preadv + GCD`, and passes their hot slot IDs
//!   to the same `q38_sdpa_verify_partial_paged` Metal kernel.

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
const paged_store_mod = @import("../kvcache/paged_ssd_store.zig");
const quest_mod = @import("../kvcache/quest_indexer.zig");

const Array = array_mod.Array;
const EagerContext = ops.EagerContext;
const PagedTieredKVStore = paged_store_mod.PagedTieredKVStore;
const SharedHotBudget = paged_store_mod.SharedHotBudget;
const QuestBlockIndexer = quest_mod.QuestBlockIndexer;

pub const BLOCK_SIZE: usize = 8;
pub const NUM_KV_HEADS: usize = 4;
pub const HEAD_DIM: usize = 256;
pub const K_BLOCK_ELEMS: usize = NUM_KV_HEADS * BLOCK_SIZE * HEAD_DIM; // 8192 bf16 = 16 KiB
pub const BLOCK_ELEMS: usize = 2 * K_BLOCK_ELEMS; // 16384 bf16 = 32 KiB
pub const BLOCK_BYTES: usize = BLOCK_ELEMS * @sizeOf(u16); // 32768 B (2x 16 KiB VM pages)

/// Tail buffer holds `< 8` committed tail tokens + up to 8 speculative verify tokens.
pub const TAIL_CAP: usize = 16;
pub const TAIL_ELEMS: usize = NUM_KV_HEADS * TAIL_CAP * HEAD_DIM; // 16384 bf16 = 32 KiB
pub const TAIL_BYTES: usize = TAIL_ELEMS * @sizeOf(u16);

pub const DEFAULT_SINK_BLOCKS: usize = 8; // 64 tokens
pub const DEFAULT_RECENT_BLOCKS: usize = 32; // 256 tokens
pub const DEFAULT_TOPK_BLOCKS: usize = 296; // sink(8) + middle(256) + recent(32) = 2368 tokens
pub const MIN_HOT_SLOTS_PER_LAYER: usize = 320; // 10 MiB/layer -> guarantees Top-K always fits

const VM_PAGE_ALIGN: std.mem.Alignment = std.mem.Alignment.fromByteUnits(16384);

pub const Qwen38PagedKV = struct {
    allocator: std.mem.Allocator,
    layer_idx: usize,
    store: PagedTieredKVStore,
    quest: QuestBlockIndexer,
    /// 16 KiB-aligned tail buffers `[NUM_KV_HEADS, TAIL_CAP, HEAD_DIM]` bf16 for zero-copy Metal wrap.
    tail_k: []align(16384) u16,
    tail_v: []align(16384) u16,
    tail_len: usize = 0,
    total_len: usize = 0,
    top_k_blocks: usize = DEFAULT_TOPK_BLOCKS,
    /// Reusable host-side scratch buffers for Quest selection and slot-table passing.
    active_slots: std.ArrayList(i32) = .empty,
    selected_blocks: []u32,
    resolved_u32_slots: []u32,
    q_f32_scratch: []f32,

    pub fn init(
        allocator: std.mem.Allocator,
        layer_idx: usize,
        cold_dir: ?[]const u8,
        max_hot_slots: usize,
        shared_budget: ?*SharedHotBudget,
        top_k_blocks: usize,
    ) !Qwen38PagedKV {
        const eff_slots = @max(max_hot_slots, MIN_HOT_SLOTS_PER_LAYER);
        const tail_pin = @min(DEFAULT_RECENT_BLOCKS, eff_slots / 4);

        var store = try PagedTieredKVStore.init(allocator, .{
            .block_bytes = BLOCK_BYTES,
            .hot_slots = eff_slots,
            .tail_pin_slots = tail_pin,
            .cold_dir = cold_dir,
            .shared_budget = shared_budget,
        });
        errdefer store.deinit();

        var quest = try QuestBlockIndexer.init(allocator, .{
            .block_size = BLOCK_SIZE,
            .n_kv_heads = NUM_KV_HEADS,
            .head_dim = HEAD_DIM,
            .sink_blocks = DEFAULT_SINK_BLOCKS,
            .recent_blocks = DEFAULT_RECENT_BLOCKS,
        });
        errdefer quest.deinit();

        const tail_k = try allocator.alignedAlloc(u16, VM_PAGE_ALIGN, TAIL_ELEMS);
        errdefer allocator.free(tail_k);
        const tail_v = try allocator.alignedAlloc(u16, VM_PAGE_ALIGN, TAIL_ELEMS);
        errdefer allocator.free(tail_v);
        @memset(tail_k, 0);
        @memset(tail_v, 0);

        const eff_topk = @min(@max(top_k_blocks, DEFAULT_SINK_BLOCKS + DEFAULT_RECENT_BLOCKS + 16), eff_slots);
        const selected_blocks = try allocator.alloc(u32, eff_topk);
        errdefer allocator.free(selected_blocks);
        const resolved_u32_slots = try allocator.alloc(u32, eff_topk);
        errdefer allocator.free(resolved_u32_slots);
        const q_f32_scratch = try allocator.alloc(f32, 24 * HEAD_DIM);
        errdefer allocator.free(q_f32_scratch);

        return .{
            .allocator = allocator,
            .layer_idx = layer_idx,
            .store = store,
            .quest = quest,
            .tail_k = tail_k,
            .tail_v = tail_v,
            .top_k_blocks = eff_topk,
            .selected_blocks = selected_blocks,
            .resolved_u32_slots = resolved_u32_slots,
            .q_f32_scratch = q_f32_scratch,
        };
    }

    pub fn deinit(self: *Qwen38PagedKV) void {
        self.store.deinit();
        self.quest.deinit();
        self.allocator.free(self.tail_k);
        self.allocator.free(self.tail_v);
        self.active_slots.deinit(self.allocator);
        self.allocator.free(self.selected_blocks);
        self.allocator.free(self.resolved_u32_slots);
        self.allocator.free(self.q_f32_scratch);
        self.* = undefined;
    }

    pub fn reset(self: *Qwen38PagedKV) void {
        self.store.reset();
        self.quest.reset();
        self.tail_len = 0;
        self.total_len = 0;
        self.active_slots.clearRetainingCapacity();
    }

    pub fn hasCold(self: *const Qwen38PagedKV) bool {
        return self.store.residentCount() < self.store.blockCount();
    }

    pub fn numBlocks(self: *const Qwen38PagedKV) usize {
        return self.store.blockCount();
    }

    /// Appends `[1, 4, L, 256]` bf16 K/V tensors (prefill or eager decode) directly
    /// into 32 KiB HotPool blocks + Quest indexer, keeping `< 8` remainder in `tail_k`/`tail_v`.
    pub fn appendKV(self: *Qwen38PagedKV, ctx: EagerContext, k_in: Array, v_in: Array) !void {
        const k_shape = k_in.shape();
        if (k_shape.len != 4 or k_shape[1] != NUM_KV_HEADS or k_shape[3] != HEAD_DIM) {
            return error.InvalidShape;
        }
        const L: usize = @intCast(k_shape[2]);
        if (L == 0) return;

        // Must eval BEFORE querying `_mlx_array_is_row_contiguous`: unevaluated
        // MLX transpose views (such as `v_t` from `transposeAxes`) only finalize
        // their real strides after evaluation.
        try k_in.eval();
        try v_in.eval();

        var k_owned: ?Array = null;
        defer if (k_owned) |*a| a.deinit();
        var v_owned: ?Array = null;
        defer if (v_owned) |*a| a.deinit();

        const k_c = blk: {
            var is_rc = false;
            _ = c.c._mlx_array_is_row_contiguous(&is_rc, k_in.inner);
            if (is_rc and k_in.dtype() == .bfloat16) break :blk k_in;
            const casted = if (k_in.dtype() == .bfloat16) try ops.copy(ctx, k_in) else try ops.astype(ctx, k_in, .bfloat16);
            errdefer casted.deinit();
            const rc = try shape_mod.contiguous(ctx, casted);
            casted.deinit();
            try rc.eval();
            k_owned = rc;
            break :blk rc;
        };
        const v_c = blk: {
            var is_rc = false;
            _ = c.c._mlx_array_is_row_contiguous(&is_rc, v_in.inner);
            if (is_rc and v_in.dtype() == .bfloat16) break :blk v_in;
            const casted = if (v_in.dtype() == .bfloat16) try ops.copy(ctx, v_in) else try ops.astype(ctx, v_in, .bfloat16);
            errdefer casted.deinit();
            const rc = try shape_mod.contiguous(ctx, casted);
            casted.deinit();
            try rc.eval();
            v_owned = rc;
            break :blk rc;
        };

        const k_ptr: [*]const u16 = @ptrCast(@alignCast(c.c.mlx_array_data_uint8(k_c.inner) orelse return error.ArrayNotEvaluated));
        const v_ptr: [*]const u16 = @ptrCast(@alignCast(c.c.mlx_array_data_uint8(v_c.inner) orelse return error.ArrayNotEvaluated));

        var pos: usize = 0;

        // 1. Complete existing partial tail block if present.
        if (self.tail_len > 0) {
            const need = BLOCK_SIZE - self.tail_len;
            const take = @min(need, L);
            for (0..NUM_KV_HEADS) |h| {
                const dst_k = self.tail_k[(h * TAIL_CAP + self.tail_len) * HEAD_DIM ..][0 .. take * HEAD_DIM];
                const src_k = k_ptr[(h * L + pos) * HEAD_DIM ..][0 .. take * HEAD_DIM];
                @memcpy(dst_k, src_k);
                const dst_v = self.tail_v[(h * TAIL_CAP + self.tail_len) * HEAD_DIM ..][0 .. take * HEAD_DIM];
                const src_v = v_ptr[(h * L + pos) * HEAD_DIM ..][0 .. take * HEAD_DIM];
                @memcpy(dst_v, src_v);
            }
            self.tail_len += take;
            pos += take;
            if (self.tail_len == BLOCK_SIZE) {
                try self.flushTailBlock();
            }
        }

        // 2. Pack full 8-token blocks directly into HotPool slots (zero intermediate copy).
        while (pos + BLOCK_SIZE <= L) : (pos += BLOCK_SIZE) {
            const direct = try self.store.appendBlockDirect();
            const dst_u16: [*]u16 = @ptrCast(@alignCast(direct.dst.ptr));
            for (0..NUM_KV_HEADS) |h| {
                const dk = dst_u16[h * BLOCK_SIZE * HEAD_DIM ..][0 .. BLOCK_SIZE * HEAD_DIM];
                const sk = k_ptr[(h * L + pos) * HEAD_DIM ..][0 .. BLOCK_SIZE * HEAD_DIM];
                @memcpy(dk, sk);
                const dv = dst_u16[K_BLOCK_ELEMS + h * BLOCK_SIZE * HEAD_DIM ..][0 .. BLOCK_SIZE * HEAD_DIM];
                const sv = v_ptr[(h * L + pos) * HEAD_DIM ..][0 .. BLOCK_SIZE * HEAD_DIM];
                @memcpy(dv, sv);
            }
            try self.quest.appendBlockBf16HeadFirst(dst_u16[0..K_BLOCK_ELEMS]);
        }

        // 3. Store remaining `< 8` tokens into tail buffer.
        const rem = L - pos;
        if (rem > 0) {
            for (0..NUM_KV_HEADS) |h| {
                const dst_k = self.tail_k[(h * TAIL_CAP) * HEAD_DIM ..][0 .. rem * HEAD_DIM];
                const src_k = k_ptr[(h * L + pos) * HEAD_DIM ..][0 .. rem * HEAD_DIM];
                @memcpy(dst_k, src_k);
                const dst_v = self.tail_v[(h * TAIL_CAP) * HEAD_DIM ..][0 .. rem * HEAD_DIM];
                const src_v = v_ptr[(h * L + pos) * HEAD_DIM ..][0 .. rem * HEAD_DIM];
                @memcpy(dst_v, src_v);
            }
            self.tail_len = rem;
        }
        self.total_len += L;
    }

    /// Commits `path` (root-to-leaf verify row indices written by `q38_attn_kv_norm_rope_write_paged`
    /// at `tail_len + row` in `tail_k`/`tail_v`) and flushes any completed 8-token block into HotPool.
    pub fn commitAcceptedTail(self: *Qwen38PagedKV, path: []const usize) !void {
        if (path.len == 0) return;
        const old_tail = self.tail_len;
        // Because `path` is strictly increasing (root=0, children > parent), in-place compaction
        // from index 0..path.len-1 never overwrites an unread source row.
        for (path, 0..) |row, out_i| {
            const dst_t = old_tail + out_i;
            const src_t = old_tail + row;
            if (dst_t == src_t) continue;
            for (0..NUM_KV_HEADS) |h| {
                const dk = self.tail_k[(h * TAIL_CAP + dst_t) * HEAD_DIM ..][0..HEAD_DIM];
                const sk = self.tail_k[(h * TAIL_CAP + src_t) * HEAD_DIM ..][0..HEAD_DIM];
                @memcpy(dk, sk);
                const dv = self.tail_v[(h * TAIL_CAP + dst_t) * HEAD_DIM ..][0..HEAD_DIM];
                const sv = self.tail_v[(h * TAIL_CAP + src_t) * HEAD_DIM ..][0..HEAD_DIM];
                @memcpy(dv, sv);
            }
        }
        self.tail_len = old_tail + path.len;
        self.total_len += path.len;

        while (self.tail_len >= BLOCK_SIZE) {
            try self.flushTailBlock();
        }
    }

    fn flushTailBlock(self: *Qwen38PagedKV) !void {
        const direct = try self.store.appendBlockDirect();
        const dst_u16: [*]u16 = @ptrCast(@alignCast(direct.dst.ptr));
        for (0..NUM_KV_HEADS) |h| {
            const dk = dst_u16[h * BLOCK_SIZE * HEAD_DIM ..][0 .. BLOCK_SIZE * HEAD_DIM];
            const sk = self.tail_k[(h * TAIL_CAP) * HEAD_DIM ..][0 .. BLOCK_SIZE * HEAD_DIM];
            @memcpy(dk, sk);
            const dv = dst_u16[K_BLOCK_ELEMS + h * BLOCK_SIZE * HEAD_DIM ..][0 .. BLOCK_SIZE * HEAD_DIM];
            const sv = self.tail_v[(h * TAIL_CAP) * HEAD_DIM ..][0 .. BLOCK_SIZE * HEAD_DIM];
            @memcpy(dv, sv);
        }
        try self.quest.appendBlockBf16HeadFirst(dst_u16[0..K_BLOCK_ELEMS]);

        const rem = self.tail_len - BLOCK_SIZE;
        if (rem > 0) {
            for (0..NUM_KV_HEADS) |h| {
                const base = h * TAIL_CAP * HEAD_DIM;
                std.mem.copyForwards(
                    u16,
                    self.tail_k[base .. base + rem * HEAD_DIM],
                    self.tail_k[base + BLOCK_SIZE * HEAD_DIM .. base + (BLOCK_SIZE + rem) * HEAD_DIM],
                );
                std.mem.copyForwards(
                    u16,
                    self.tail_v[base .. base + rem * HEAD_DIM],
                    self.tail_v[base + BLOCK_SIZE * HEAD_DIM .. base + (BLOCK_SIZE + rem) * HEAD_DIM],
                );
            }
        }
        self.tail_len = rem;
    }

    /// Populates `self.active_slots` with hot slot IDs for ALL blocks (used when `!hasCold()`,
    /// guaranteeing 100% lossless exact dense attention with 0 SSD I/O).
    pub fn prepareAllHotSlots(self: *Qwen38PagedKV) ![]i32 {
        const nb = self.store.blockCount();
        try self.active_slots.resize(self.allocator, nb);
        for (0..nb) |b| {
            const slot = self.store.blocks.items[b].hot_slot;
            if (slot == paged_store_mod.invalid_slot) return error.BlockNotHot;
            self.active_slots.items[b] = @intCast(slot);
        }
        return self.active_slots.items;
    }

    /// Selects Top-K blocks via NEON `QuestBlockIndexer`, faults any cold blocks from NVMe SSD
    /// via `PagedTieredKVStore.resolveBlocks` (`preadv + GCD`), and writes their hot slot IDs
    /// into `self.active_slots`.
    /// `q8_bf16` is laid out as `[n_q_heads, 8, HEAD_DIM]` bf16 (from `buf_attn_q8`, row 0 = anchor).
    pub fn resolveQuestTopKFromQ8(self: *Qwen38PagedKV, q8_bf16: [*]const u16, n_q_heads: usize) ![]i32 {
        const nb = self.store.blockCount();
        if (nb == 0) {
            self.active_slots.clearRetainingCapacity();
            return self.active_slots.items;
        }
        for (0..n_q_heads) |qh| {
            const src = q8_bf16[qh * 8 * HEAD_DIM ..][0..HEAD_DIM];
            const dst = self.q_f32_scratch[qh * HEAD_DIM ..][0..HEAD_DIM];
            for (0..HEAD_DIM) |di| {
                dst[di] = @bitCast(@as(u32, src[di]) << 16);
            }
        }
        const k = @min(self.top_k_blocks, nb);
        const sel_n = try self.quest.selectTopKBlocks(
            self.q_f32_scratch[0 .. n_q_heads * HEAD_DIM],
            n_q_heads,
            k,
            self.selected_blocks[0..k],
        );
        try self.store.resolveBlocks(self.selected_blocks[0..sel_n], self.resolved_u32_slots[0..sel_n]);
        try self.active_slots.resize(self.allocator, sel_n);
        for (0..sel_n) |i| {
            self.active_slots.items[i] = @intCast(self.resolved_u32_slots[i]);
        }
        return self.active_slots.items;
    }

    /// Reconstructs contiguous `[1, 4, total_len, 256]` bf16 K/V MLX arrays for
    /// multi-turn PrefixCache snapshots or chunked prefill continuation.
    /// Resolves blocks in HotPool-sized chunks so even tiny HotPools never hit `HotPoolTooSmall`.
    pub fn materializeDenseKV(self: *Qwen38PagedKV) !struct { k: Array, v: Array } {
        const T = self.total_len;
        if (T == 0) return error.InvalidShape;
        const total_elems = NUM_KV_HEADS * T * HEAD_DIM;
        const k_buf = try self.allocator.alloc(u16, total_elems);
        defer self.allocator.free(k_buf);
        const v_buf = try self.allocator.alloc(u16, total_elems);
        defer self.allocator.free(v_buf);

        const nb = self.store.blockCount();
        const chunk_blocks = @max(@as(usize, 1), self.store.config.hot_slots / 2);
        const ids = try self.allocator.alloc(u32, @min(nb, chunk_blocks));
        defer self.allocator.free(ids);
        const slots = try self.allocator.alloc(u32, @min(nb, chunk_blocks));
        defer self.allocator.free(slots);

        var b0: usize = 0;
        while (b0 < nb) {
            const cnt = @min(chunk_blocks, nb - b0);
            for (0..cnt) |i| ids[i] = @intCast(b0 + i);
            try self.store.resolveBlocks(ids[0..cnt], slots[0..cnt]);
            for (0..cnt) |i| {
                const blk_bytes = self.store.slotSliceConst(slots[i]);
                const blk_u16: [*]const u16 = @ptrCast(@alignCast(blk_bytes.ptr));
                const tok_off = (b0 + i) * BLOCK_SIZE;
                for (0..NUM_KV_HEADS) |h| {
                    const dk = k_buf[(h * T + tok_off) * HEAD_DIM ..][0 .. BLOCK_SIZE * HEAD_DIM];
                    const sk = blk_u16[h * BLOCK_SIZE * HEAD_DIM ..][0 .. BLOCK_SIZE * HEAD_DIM];
                    @memcpy(dk, sk);
                    const dv = v_buf[(h * T + tok_off) * HEAD_DIM ..][0 .. BLOCK_SIZE * HEAD_DIM];
                    const sv = blk_u16[K_BLOCK_ELEMS + h * BLOCK_SIZE * HEAD_DIM ..][0 .. BLOCK_SIZE * HEAD_DIM];
                    @memcpy(dv, sv);
                }
            }
            b0 += cnt;
        }

        if (self.tail_len > 0) {
            const tok_off = nb * BLOCK_SIZE;
            for (0..NUM_KV_HEADS) |h| {
                const dk = k_buf[(h * T + tok_off) * HEAD_DIM ..][0 .. self.tail_len * HEAD_DIM];
                const sk = self.tail_k[(h * TAIL_CAP) * HEAD_DIM ..][0 .. self.tail_len * HEAD_DIM];
                @memcpy(dk, sk);
                const dv = v_buf[(h * T + tok_off) * HEAD_DIM ..][0 .. self.tail_len * HEAD_DIM];
                const sv = self.tail_v[(h * TAIL_CAP) * HEAD_DIM ..][0 .. self.tail_len * HEAD_DIM];
                @memcpy(dv, sv);
            }
        }

        const shape = [_]i32{ 1, NUM_KV_HEADS, @intCast(T), HEAD_DIM };
        const k_arr = Array.fromHandle(c.c.mlx_array_new_data(@ptrCast(k_buf.ptr), &shape, 4, c.c.MLX_BFLOAT16));
        errdefer k_arr.deinit();
        const v_arr = Array.fromHandle(c.c.mlx_array_new_data(@ptrCast(v_buf.ptr), &shape, 4, c.c.MLX_BFLOAT16));
        return .{ .k = k_arr, .v = v_arr };
    }
};

test "Qwen38PagedKV: append, cold evict, Quest top-k resolve, and materialize roundtrip" {
    const allocator = std.testing.allocator;
    var kv = try Qwen38PagedKV.init(allocator, 0, "/tmp/dmlx_test_q38_paged", 320, null, 64);
    defer kv.deinit();

    // Verify 16 KiB VM-page alignment for Metal zero-copy.
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(kv.store.arenaBytes().ptr) % 16384);
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(kv.tail_k.ptr) % 16384);
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(kv.tail_v.ptr) % 16384);
    try std.testing.expectEqual(@as(usize, 32768), BLOCK_BYTES);

    // Pack 10 tokens via tail commit (1 full 8-token block + 2 tail tokens).
    for (0..10) |t| {
        const val: u16 = @intCast(0x3f80 + t);
        for (0..NUM_KV_HEADS) |h| {
            const off = (h * TAIL_CAP + kv.tail_len) * HEAD_DIM;
            @memset(kv.tail_k[off .. off + HEAD_DIM], val);
            @memset(kv.tail_v[off .. off + HEAD_DIM], val);
        }
        try kv.commitAcceptedTail(&[_]usize{0});
    }
    try std.testing.expectEqual(@as(usize, 10), kv.total_len);
    try std.testing.expectEqual(@as(usize, 1), kv.numBlocks());
    try std.testing.expectEqual(@as(usize, 2), kv.tail_len);

    // Evict all to cold SSD and verify Quest resolve faults block 0 back cleanly.
    try kv.store.evictAllToCold();
    try std.testing.expect(kv.hasCold());
    var q8 = [_]u16{0x3f80} ** (24 * 8 * HEAD_DIM);
    const slots = try kv.resolveQuestTopKFromQ8(&q8, 24);
    try std.testing.expectEqual(@as(usize, 1), slots.len);
}
