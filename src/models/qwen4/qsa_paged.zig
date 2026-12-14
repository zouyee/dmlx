//! Qwen4 QSA Paged Tiered KV Adapter (Apple-MFlashKV Phase 0 + Phase 1).
//!
//! Wraps the model-agnostic `PagedTieredKVStore` for Qwen4's 10 QSA FullAttn layers
//! (`n_kv_heads = 2`, `head_dim = 256`, `compress_ratio = 4`):
//!   - Packs each 4-token block's K & V together into one 8,192 B (8 KiB) BF16 block
//!     (= 2 x 4 KiB APFS/NVMe pages), halving random IOPS on cold misses.
//!   - Keeps unpooled `<4`-token tails and speculative verify draft tokens (`S <= 16`)
//!     in an in-RAM tail buffer so `commitVerify` rollback is O(1) with zero disk I/O.
//!   - Resolves QSA `top_b` block indices through `PagedTieredKVStore.resolveBlocks`
//!     and materializes `[S, Hkv, sel_len, D]` bf16 K/V + bool mask for SDPA.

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
const paged_store_mod = @import("../../kvcache/paged_ssd_store.zig");

const Array = array_mod.Array;
const EagerContext = ops.EagerContext;
pub const PagedTieredKVStore = paged_store_mod.PagedTieredKVStore;

pub const compress_ratio: usize = 4;
pub const n_kv_heads: usize = 2;
pub const head_dim: usize = 256;
pub const kv_token_elems: usize = n_kv_heads * head_dim; // 512 bf16 elems per token (K or V)
pub const kv_block_half_elems: usize = compress_ratio * kv_token_elems; // 2048 bf16 elems = 4096 B
pub const bf16_block_bytes: usize = kv_block_half_elems * 2 * @sizeOf(u16); // 8192 B (8 KiB)
pub const max_tail_tokens: usize = 32; // <= 3 unpooled + <= 16 verify draft tokens

pub const PagedConfig = struct {
    /// Total RAM HotPool budget across all 10 QSA FullAttn layers in MiB (default 4096 MiB = 4 GB).
    hot_budget_mb: usize = 4096,
    /// Number of QSA FullAttn layers sharing the budget (10 for Qwen4-35B-A3B).
    num_full_layers: usize = 10,
    /// Optional cold SSD directory; when null, operates in pure-RAM paged mode.
    cold_dir: ?[]const u8 = null,
    /// Optional global RAM budget shared across all layers and concurrent sessions.
    shared_budget: ?*paged_store_mod.SharedHotBudget = null,
    /// Optional deterministic prefix hash key for cross-session cold SSD persistence.
    persist_key: ?u64 = null,
    /// Minimum hot slots per layer (2048 slots = 16 MiB/layer; guarantees S<=8 tree verify fits in one resolve).
    min_hot_slots_per_layer: usize = 2048,
    /// Number of recent blocks pinned in HotPool (512 blocks = 2048 tokens = QSA budget).
    tail_pin_slots: usize = 512,
};

pub const GatheredKV = struct {
    k_sel: Array, // [S, Hkv, sel_len, D] bf16
    v_sel: Array, // [S, Hkv, sel_len, D] bf16
    v_mask: Array, // [S, 1, 1, sel_len] bool

    pub fn deinit(self: *GatheredKV) void {
        self.k_sel.deinit();
        self.v_sel.deinit();
        self.v_mask.deinit();
    }
};

pub const DenseKV = struct {
    k: Array, // [1, Hkv, kv_len, D] bf16
    v: Array, // [1, Hkv, kv_len, D] bf16

    pub fn deinit(self: *DenseKV) void {
        self.k.deinit();
        self.v.deinit();
    }
};

pub const Qwen4PagedKV = struct {
    allocator: std.mem.Allocator,
    store: PagedTieredKVStore,
    tail_k: []align(paged_store_mod.vm_page_align) u16, // 16 KiB-aligned [max_tail_tokens * kv_token_elems] for zero-copy Metal
    tail_v: []align(paged_store_mod.vm_page_align) u16, // 16 KiB-aligned [max_tail_tokens * kv_token_elems] for zero-copy Metal
    tail_len: usize = 0,
    total_tokens: i32 = 0,
    // Reusable gather scratch buffers to avoid repeated >1 MiB mmap/munmap syscalls per layer.
    gather_k_buf: std.ArrayList(u16) = .empty,
    gather_v_buf: std.ArrayList(u16) = .empty,
    gather_mask_buf: std.ArrayList(bool) = .empty,
    req_buf: std.ArrayList(u32) = .empty,
    slot_buf: std.ArrayList(u32) = .empty,

    pub fn init(allocator: std.mem.Allocator, cfg: PagedConfig) !Qwen4PagedKV {
        const layers = @max(@as(usize, 1), cfg.num_full_layers);
        const per_layer_bytes = (cfg.hot_budget_mb * 1024 * 1024) / layers;
        const hot_slots = @max(cfg.min_hot_slots_per_layer, per_layer_bytes / bf16_block_bytes);
        // Ensure at least `512` unpinned slots remain for one QSA top-k (512 blocks) resolve step.
        const max_pin = if (hot_slots > 512) hot_slots - 512 else 0;
        const pin_slots = @min(cfg.tail_pin_slots, max_pin);

        var store = try PagedTieredKVStore.init(allocator, .{
            .block_bytes = bf16_block_bytes,
            .hot_slots = hot_slots,
            .tail_pin_slots = pin_slots,
            .cold_dir = cfg.cold_dir,
            .shared_budget = cfg.shared_budget,
            .persist_key = cfg.persist_key,
            .flush_batch_blocks = 256,
            .max_coalesce_blocks = 8,
            .io_threads = 8,
            .use_nocache = true,
        });
        errdefer store.deinit();

        const tail_k = try allocator.alignedAlloc(u16, comptime std.mem.Alignment.fromByteUnits(paged_store_mod.vm_page_align), max_tail_tokens * kv_token_elems);
        errdefer allocator.free(tail_k);
        const tail_v = try allocator.alignedAlloc(u16, comptime std.mem.Alignment.fromByteUnits(paged_store_mod.vm_page_align), max_tail_tokens * kv_token_elems);
        errdefer allocator.free(tail_v);

        return .{
            .allocator = allocator,
            .store = store,
            .tail_k = tail_k,
            .tail_v = tail_v,
        };
    }

    pub fn deinit(self: *Qwen4PagedKV) void {
        self.store.deinit();
        self.gather_k_buf.deinit(self.allocator);
        self.gather_v_buf.deinit(self.allocator);
        self.gather_mask_buf.deinit(self.allocator);
        self.req_buf.deinit(self.allocator);
        self.slot_buf.deinit(self.allocator);
        self.allocator.free(self.tail_k);
        self.allocator.free(self.tail_v);
    }

    pub fn reset(self: *Qwen4PagedKV) void {
        self.store.reset();
        self.tail_len = 0;
        self.total_tokens = 0;
    }

    /// Populates `out[0..blockCount()]` with each block's HotPool slot index.
    /// Returns `true` iff every block is currently resident in HotPool (enabling
    /// 100% single-CB native Metal verification with zero CPU sync).
    pub fn fillBlockToSlot(self: *const Qwen4PagedKV, out: []u32) bool {
        const nb = self.store.blockCount();
        if (nb > out.len) return false;
        for (0..nb) |b| {
            const slot = self.store.blocks.items[b].hot_slot;
            if (slot == paged_store_mod.invalid_slot) return false;
            out[b] = slot;
        }
        return true;
    }

    /// Callback helper for native Metal `qwen4_verify.m` when cold SSD blocks exist:
    /// resolves `top_b[0..s*btopk]` via `PagedTieredKVStore.resolveBlocks` (zero-copy
    /// `preadv` + GCD directly into `HotPool.arena`) and writes `out_slots[0..s*btopk]`.
    pub fn resolveNativeTopB(
        self: *Qwen4PagedKV,
        top_b: [*]const i32,
        s: usize,
        btopk: usize,
        out_slots: [*]u32,
    ) !void {
        const total = s * btopk;
        try self.req_buf.resize(self.allocator, total);
        for (0..total) |i| {
            self.req_buf.items[i] = @intCast(top_b[i]);
        }
        try self.store.resolveBlocks(self.req_buf.items, out_slots[0..total]);
    }

    /// Appends `k_rope` and `v_t` (`[1, 2, S, 256]` bf16).
    /// When `defer_block_commit` is true (speculative verify), tokens remain in the
    /// in-RAM tail buffer until `commitTo` confirms the accepted count (zero disk I/O on rollback).
    pub fn appendTokens(
        self: *Qwen4PagedKV,
        ctx: EagerContext,
        k_rope: Array,
        v_t: Array,
        defer_block_commit: bool,
    ) !void {
        var kc = try shape_mod.contiguous(ctx, k_rope);
        defer kc.deinit();
        var vc = try shape_mod.contiguous(ctx, v_t);
        defer vc.deinit();
        try kc.eval();
        try vc.eval();

        const sh = kc.shape();
        if (sh.len != 4 or sh[1] != n_kv_heads or sh[3] != head_dim) return error.InvalidShape;
        const s: usize = @intCast(sh[2]);
        if (s == 0) return;

        const k_raw = c.c.mlx_array_data_uint8(kc.inner) orelse return error.NullTensorData;
        const v_raw = c.c.mlx_array_data_uint8(vc.inner) orelse return error.NullTensorData;
        const k_u16: [*]const u16 = @ptrCast(@alignCast(k_raw));
        const v_u16: [*]const u16 = @ptrCast(@alignCast(v_raw));

        var t: usize = 0;
        while (t < s) {
            // Fast direct-to-slot prefill path: pack 4 tokens straight into a HotPool slot (1 copy instead of 3).
            if (!defer_block_commit and self.tail_len == 0 and t + compress_ratio <= s) {
                const direct = try self.store.appendBlockDirect();
                const blk_u16: [*]u16 = @ptrCast(@alignCast(direct.dst.ptr));
                const k_dst = blk_u16[0..kv_block_half_elems];
                const v_dst = blk_u16[kv_block_half_elems .. kv_block_half_elems * 2];
                for (0..compress_ratio) |ti| {
                    const tok_off = ti * kv_token_elems;
                    for (0..n_kv_heads) |h| {
                        const src_off = (h * s + (t + ti)) * head_dim;
                        @memcpy(k_dst[tok_off + h * head_dim .. tok_off + (h + 1) * head_dim], k_u16[src_off .. src_off + head_dim]);
                        @memcpy(v_dst[tok_off + h * head_dim .. tok_off + (h + 1) * head_dim], v_u16[src_off .. src_off + head_dim]);
                    }
                }
                self.total_tokens += compress_ratio;
                t += compress_ratio;
                continue;
            }

            if (!defer_block_commit and self.tail_len == compress_ratio) {
                try self.flushOneTailBlock();
            }
            if (self.tail_len >= max_tail_tokens) {
                // Only reachable if caller appended > max_tail_tokens with defer_block_commit=true.
                try self.flushOneTailBlock();
            }
            const dst_off = self.tail_len * kv_token_elems;
            for (0..n_kv_heads) |h| {
                const src_off = (h * s + t) * head_dim;
                @memcpy(
                    self.tail_k[dst_off + h * head_dim .. dst_off + (h + 1) * head_dim],
                    k_u16[src_off .. src_off + head_dim],
                );
                @memcpy(
                    self.tail_v[dst_off + h * head_dim .. dst_off + (h + 1) * head_dim],
                    v_u16[src_off .. src_off + head_dim],
                );
            }
            self.tail_len += 1;
            self.total_tokens += 1;
            t += 1;

            if (!defer_block_commit and self.tail_len == compress_ratio) {
                try self.flushOneTailBlock();
            }
        }
    }

    /// O(1) rollback/commit to `new_len` tokens after speculative `commitVerify`.
    pub fn commitTo(self: *Qwen4PagedKV, new_len: i32) !void {
        if (new_len < 0 or new_len > self.total_tokens) return error.InvalidRollback;
        const committed_tokens: i32 = @intCast(self.store.blockCount() * compress_ratio);
        if (new_len < committed_tokens) {
            const new_blocks: u32 = @intCast(@divTrunc(new_len, @as(i32, compress_ratio)));
            self.store.truncateBlocks(new_blocks);
            self.tail_len = 0;
            self.total_tokens = @intCast(new_blocks * compress_ratio);
            return;
        }
        self.tail_len = @intCast(new_len - committed_tokens);
        self.total_tokens = new_len;

        while (self.tail_len >= compress_ratio) {
            try self.flushOneTailBlock();
        }
    }

    /// Commits a non-sequential accepted tree path (`accepted_path` indices relative to `pre_offset`)
    /// from the in-RAM verify tail buffer, then flushes any newly completed 4-token blocks.
    pub fn commitTreePath(self: *Qwen4PagedKV, pre_offset: i32, accepted_path: []const usize) !void {
        const committed_toks: i32 = @intCast(self.store.blockCount() * compress_ratio);
        if (pre_offset < committed_toks) return error.InvalidRollback;
        const base_tail: usize = @intCast(pre_offset - committed_toks);

        var tmp_k: [max_tail_tokens * kv_token_elems]u16 = undefined;
        var tmp_v: [max_tail_tokens * kv_token_elems]u16 = undefined;
        for (accepted_path, 0..) |tree_idx, i| {
            const src_idx = base_tail + tree_idx;
            const src_off = src_idx * kv_token_elems;
            const dst_off = i * kv_token_elems;
            @memcpy(tmp_k[dst_off .. dst_off + kv_token_elems], self.tail_k[src_off .. src_off + kv_token_elems]);
            @memcpy(tmp_v[dst_off .. dst_off + kv_token_elems], self.tail_v[src_off .. src_off + kv_token_elems]);
        }
        for (0..accepted_path.len) |i| {
            const dst_off = (base_tail + i) * kv_token_elems;
            const src_off = i * kv_token_elems;
            @memcpy(self.tail_k[dst_off .. dst_off + kv_token_elems], tmp_k[src_off .. src_off + kv_token_elems]);
            @memcpy(self.tail_v[dst_off .. dst_off + kv_token_elems], tmp_v[src_off .. src_off + kv_token_elems]);
        }
        try self.commitTo(pre_offset + @as(i32, @intCast(accepted_path.len)));
    }

    fn flushOneTailBlock(self: *Qwen4PagedKV) !void {
        const direct = try self.store.appendBlockDirect();
        const blk_u16: [*]u16 = @ptrCast(@alignCast(direct.dst.ptr));
        @memcpy(blk_u16[0..kv_block_half_elems], self.tail_k[0..kv_block_half_elems]);
        @memcpy(blk_u16[kv_block_half_elems .. kv_block_half_elems * 2], self.tail_v[0..kv_block_half_elems]);

        const rem = self.tail_len - compress_ratio;
        if (rem > 0) {
            std.mem.copyForwards(
                u16,
                self.tail_k[0 .. rem * kv_token_elems],
                self.tail_k[kv_block_half_elems .. (compress_ratio + rem) * kv_token_elems],
            );
            std.mem.copyForwards(
                u16,
                self.tail_v[0 .. rem * kv_token_elems],
                self.tail_v[kv_block_half_elems .. (compress_ratio + rem) * kv_token_elems],
            );
        }
        self.tail_len = rem;
    }

    /// Materializes dense `[1, Hkv, kv_len, D]` bf16 K & V for short contexts (`kv_len <= budget`).
    pub fn materializeDenseKV(self: *Qwen4PagedKV, kv_len: i32) !DenseKV {
        const len_u: usize = @intCast(kv_len);
        const total_elems = n_kv_heads * len_u * head_dim;
        try self.gather_k_buf.resize(self.allocator, total_elems);
        try self.gather_v_buf.resize(self.allocator, total_elems);
        const k_out = self.gather_k_buf.items;
        const v_out = self.gather_v_buf.items;

        const n_blocks = self.store.blockCount();
        const committed_toks: usize = @as(usize, n_blocks) * compress_ratio;
        const blocks_needed: usize = @min(@as(usize, n_blocks), (len_u + compress_ratio - 1) / compress_ratio);

        if (blocks_needed > 0) {
            // Resolve in chunks <= unpinned hot capacity so even tiny HotPools never hit HotPoolTooSmall.
            const max_chunk = @max(@as(usize, 1), self.store.config.hot_slots / 2);
            var b_start: usize = 0;
            while (b_start < blocks_needed) {
                const chunk = @min(max_chunk, blocks_needed - b_start);
                try self.req_buf.resize(self.allocator, chunk);
                try self.slot_buf.resize(self.allocator, chunk);
                const req = self.req_buf.items;
                const slots = self.slot_buf.items;
                for (0..chunk) |ci| req[ci] = @intCast(b_start + ci);
                try self.store.resolveBlocks(req, slots);

                for (0..chunk) |ci| {
                    const b = b_start + ci;
                    const raw = self.store.slotSliceConst(slots[ci]);
                    const u16_ptr: [*]const u16 = @ptrCast(@alignCast(raw.ptr));
                    const k_blk = u16_ptr[0..kv_block_half_elems];
                    const v_blk = u16_ptr[kv_block_half_elems .. kv_block_half_elems * 2];
                    for (0..compress_ratio) |ti| {
                        const tok = b * compress_ratio + ti;
                        if (tok >= len_u) break;
                        for (0..n_kv_heads) |h| {
                            const src = ti * kv_token_elems + h * head_dim;
                            const dst = (h * len_u + tok) * head_dim;
                            @memcpy(k_out[dst .. dst + head_dim], k_blk[src .. src + head_dim]);
                            @memcpy(v_out[dst .. dst + head_dim], v_blk[src .. src + head_dim]);
                        }
                    }
                }
                b_start += chunk;
            }
        }

        if (len_u > committed_toks) {
            const tail_take = @min(self.tail_len, len_u - committed_toks);
            for (0..tail_take) |ti| {
                const tok = committed_toks + ti;
                for (0..n_kv_heads) |h| {
                    const src = ti * kv_token_elems + h * head_dim;
                    const dst = (h * len_u + tok) * head_dim;
                    @memcpy(k_out[dst .. dst + head_dim], self.tail_k[src .. src + head_dim]);
                    @memcpy(v_out[dst .. dst + head_dim], self.tail_v[src .. src + head_dim]);
                }
            }
        }

        const shape = [_]i32{ 1, @intCast(n_kv_heads), kv_len, @intCast(head_dim) };
        var k_arr = try bf16ArrayFromU16(k_out, &shape);
        errdefer k_arr.deinit();
        const v_arr = try bf16ArrayFromU16(v_out, &shape);
        return .{ .k = k_arr, .v = v_arr };
    }

    /// Resolves `top_b` (`[S, bk]` u32) through `PagedTieredKVStore` (fetching cold misses
    /// from SSD in parallel) and gathers `[S, Hkv, sel_len, D]` bf16 K/V + `[S, 1, 1, sel_len]` mask.
    /// Matches `qsa_gather_kv_verify` semantics bit-for-bit.
    pub fn gatherSelectedKV(
        self: *Qwen4PagedKV,
        ctx: EagerContext,
        top_b_arr: Array,
        s_q: i32,
        bk: i32,
        q_start: i32,
    ) !GatheredKV {
        var tb_u32 = try ops.astype(ctx, top_b_arr, .uint32);
        defer tb_u32.deinit();
        var tb_c = try shape_mod.contiguous(ctx, tb_u32);
        defer tb_c.deinit();
        try tb_c.eval();

        const s_u: usize = @intCast(s_q);
        const bk_u: usize = @intCast(bk);
        const tb_ptr: [*]const u32 = @ptrCast(@alignCast(c.c.mlx_array_data_uint8(tb_c.inner) orelse return error.NullTensorData));
        const top_b_flat = tb_ptr[0 .. s_u * bk_u];

        const n_store_blocks = self.store.blockCount();
        const committed_toks: usize = @as(usize, n_store_blocks) * compress_ratio;

        const base_n = bk_u * compress_ratio;
        const sel_len = base_n + compress_ratio;
        const total_kv_elems = s_u * n_kv_heads * sel_len * head_dim;
        try self.gather_k_buf.resize(self.allocator, total_kv_elems);
        try self.gather_v_buf.resize(self.allocator, total_kv_elems);
        try self.gather_mask_buf.resize(self.allocator, s_u * sel_len);
        const k_out = self.gather_k_buf.items;
        const v_out = self.gather_v_buf.items;
        const mask_out = self.gather_mask_buf.items;

        // Resolve per query row (<= 512 blocks) so HotPool only needs `bk` unpinned slots regardless of S.
        for (0..s_u) |row| {
            const row_top_b = top_b_flat[row * bk_u .. (row + 1) * bk_u];
            self.req_buf.clearRetainingCapacity();
            try self.req_buf.ensureTotalCapacity(self.allocator, bk_u);
            for (row_top_b) |bid| {
                if (bid < n_store_blocks) self.req_buf.appendAssumeCapacity(bid);
            }
            try self.slot_buf.resize(self.allocator, self.req_buf.items.len);
            const resolved_slots = self.slot_buf.items;
            try self.store.resolveBlocks(self.req_buf.items, resolved_slots);

            const q_pos: usize = @intCast(q_start + @as(i32, @intCast(row)));
            const n_complete = (q_pos + 1) / compress_ratio;
            const tail_start = n_complete * compress_ratio;

            // 1. Copy the `bk` selected 4-token blocks.
            var req_cursor: usize = 0;
            for (0..bk_u) |bi| {
                const bid = row_top_b[bi];
                if (bid < n_store_blocks) {
                    const slot = resolved_slots[req_cursor];
                    req_cursor += 1;
                    const raw = self.store.slotSliceConst(slot);
                    const u16_ptr: [*]const u16 = @ptrCast(@alignCast(raw.ptr));
                    const k_blk = u16_ptr[0..kv_block_half_elems];
                    const v_blk = u16_ptr[kv_block_half_elems .. kv_block_half_elems * 2];
                    for (0..compress_ratio) |ti| {
                        const pos = bi * compress_ratio + ti;
                        mask_out[row * sel_len + pos] = true;
                        for (0..n_kv_heads) |h| {
                            const src = ti * kv_token_elems + h * head_dim;
                            const dst = ((row * n_kv_heads + h) * sel_len + pos) * head_dim;
                            @memcpy(k_out[dst .. dst + head_dim], k_blk[src .. src + head_dim]);
                            @memcpy(v_out[dst .. dst + head_dim], v_blk[src .. src + head_dim]);
                        }
                    }
                } else {
                    // Block is in the uncommitted verify tail buffer.
                    for (0..compress_ratio) |ti| {
                        const tok = @as(usize, bid) * compress_ratio + ti;
                        const pos = bi * compress_ratio + ti;
                        mask_out[row * sel_len + pos] = true;
                        const tail_idx = tok - committed_toks;
                        for (0..n_kv_heads) |h| {
                            const src = tail_idx * kv_token_elems + h * head_dim;
                            const dst = ((row * n_kv_heads + h) * sel_len + pos) * head_dim;
                            @memcpy(k_out[dst .. dst + head_dim], self.tail_k[src .. src + head_dim]);
                            @memcpy(v_out[dst .. dst + head_dim], self.tail_v[src .. src + head_dim]);
                        }
                    }
                }
            }

            // 2. Copy the `0..r-1` unpooled tail tokens for this query position.
            for (0..compress_ratio) |t_off| {
                const pos = base_n + t_off;
                const cand = tail_start + t_off;
                if (cand <= q_pos) {
                    mask_out[row * sel_len + pos] = true;
                    try self.copySingleToken(cand, k_out, v_out, row, sel_len, pos);
                } else {
                    mask_out[row * sel_len + pos] = false;
                    zeroSingleToken(k_out, v_out, row, sel_len, pos);
                }
            }
        }

        const kv_shape = [_]i32{ s_q, @intCast(n_kv_heads), @intCast(sel_len), @intCast(head_dim) };
        const mask_shape = [_]i32{ s_q, 1, 1, @intCast(sel_len) };
        var k_arr = try bf16ArrayFromU16(k_out, &kv_shape);
        errdefer k_arr.deinit();
        var v_arr = try bf16ArrayFromU16(v_out, &kv_shape);
        errdefer v_arr.deinit();
        const m_arr = try Array.fromData(self.allocator, bool, mask_out, &mask_shape);
        return .{ .k_sel = k_arr, .v_sel = v_arr, .v_mask = m_arr };
    }

    /// Resolves `top_b` for DFlash2 tree verify (`qsa_gather_kv_tree` semantics).
    pub fn gatherTreeKV(
        self: *Qwen4PagedKV,
        ctx: EagerContext,
        top_b_arr: Array,
        anc_masks: []const u32,
        pre_offset: i32,
        s_tree: i32,
        bk: i32,
    ) !GatheredKV {
        var tb_u32 = try ops.astype(ctx, top_b_arr, .uint32);
        defer tb_u32.deinit();
        var tb_c = try shape_mod.contiguous(ctx, tb_u32);
        defer tb_c.deinit();
        try tb_c.eval();

        const s_u: usize = @intCast(s_tree);
        const bk_u: usize = @intCast(bk);
        const pre_u: usize = @intCast(pre_offset);
        const n_complete = pre_u / compress_ratio;
        const tail_start = n_complete * compress_ratio;
        const prefix_tail = pre_u - tail_start;
        const base_n = bk_u * compress_ratio;
        const sel_len = base_n + prefix_tail + s_u;

        const tb_ptr: [*]const u32 = @ptrCast(@alignCast(c.c.mlx_array_data_uint8(tb_c.inner) orelse return error.NullTensorData));
        const top_b_flat = tb_ptr[0 .. s_u * bk_u];

        const total_kv_elems = s_u * n_kv_heads * sel_len * head_dim;
        try self.gather_k_buf.resize(self.allocator, total_kv_elems);
        try self.gather_v_buf.resize(self.allocator, total_kv_elems);
        try self.gather_mask_buf.resize(self.allocator, s_u * sel_len);
        const k_out = self.gather_k_buf.items;
        const v_out = self.gather_v_buf.items;
        const mask_out = self.gather_mask_buf.items;

        // Resolve per tree row (<= 512 blocks) so HotPool never hits HotPoolTooSmall even at 64 MiB budget.
        try self.slot_buf.resize(self.allocator, bk_u);
        const row_slots = self.slot_buf.items;
        for (0..s_u) |row| {
            const row_top_b = top_b_flat[row * bk_u .. (row + 1) * bk_u];
            try self.store.resolveBlocks(row_top_b, row_slots);
            for (0..bk_u) |bi| {
                const slot = row_slots[bi];
                const raw = self.store.slotSliceConst(slot);
                const u16_ptr: [*]const u16 = @ptrCast(@alignCast(raw.ptr));
                const k_blk = u16_ptr[0..kv_block_half_elems];
                const v_blk = u16_ptr[kv_block_half_elems .. kv_block_half_elems * 2];
                for (0..compress_ratio) |ti| {
                    const pos = bi * compress_ratio + ti;
                    mask_out[row * sel_len + pos] = true;
                    for (0..n_kv_heads) |h| {
                        const src = ti * kv_token_elems + h * head_dim;
                        const dst = ((row * n_kv_heads + h) * sel_len + pos) * head_dim;
                        @memcpy(k_out[dst .. dst + head_dim], k_blk[src .. src + head_dim]);
                        @memcpy(v_out[dst .. dst + head_dim], v_blk[src .. src + head_dim]);
                    }
                }
            }
            for (0..prefix_tail) |pt| {
                const pos = base_n + pt;
                mask_out[row * sel_len + pos] = true;
                try self.copySingleToken(tail_start + pt, k_out, v_out, row, sel_len, pos);
            }
            for (0..s_u) |t_idx| {
                const pos = base_n + prefix_tail + t_idx;
                const valid = ((anc_masks[row] >> @as(u5, @intCast(t_idx))) & 1) != 0;
                mask_out[row * sel_len + pos] = valid;
                if (valid) {
                    try self.copySingleToken(pre_u + t_idx, k_out, v_out, row, sel_len, pos);
                } else {
                    zeroSingleToken(k_out, v_out, row, sel_len, pos);
                }
            }
        }

        const kv_shape = [_]i32{ s_tree, @intCast(n_kv_heads), @intCast(sel_len), @intCast(head_dim) };
        const mask_shape = [_]i32{ s_tree, 1, 1, @intCast(sel_len) };
        var k_arr = try bf16ArrayFromU16(k_out, &kv_shape);
        errdefer k_arr.deinit();
        var v_arr = try bf16ArrayFromU16(v_out, &kv_shape);
        errdefer v_arr.deinit();
        const m_arr = try Array.fromData(self.allocator, bool, mask_out, &mask_shape);
        return .{ .k_sel = k_arr, .v_sel = v_arr, .v_mask = m_arr };
    }

    fn zeroSingleToken(
        k_out: []u16,
        v_out: []u16,
        row: usize,
        sel_len: usize,
        pos: usize,
    ) void {
        for (0..n_kv_heads) |h| {
            const dst = ((row * n_kv_heads + h) * sel_len + pos) * head_dim;
            @memset(k_out[dst .. dst + head_dim], 0);
            @memset(v_out[dst .. dst + head_dim], 0);
        }
    }

    fn copySingleToken(
        self: *Qwen4PagedKV,
        tok: usize,
        k_out: []u16,
        v_out: []u16,
        row: usize,
        sel_len: usize,
        pos: usize,
    ) !void {
        const committed_toks: usize = @as(usize, self.store.blockCount()) * compress_ratio;
        if (tok >= committed_toks) {
            const tail_idx = tok - committed_toks;
            for (0..n_kv_heads) |h| {
                const src = tail_idx * kv_token_elems + h * head_dim;
                const dst = ((row * n_kv_heads + h) * sel_len + pos) * head_dim;
                @memcpy(k_out[dst .. dst + head_dim], self.tail_k[src .. src + head_dim]);
                @memcpy(v_out[dst .. dst + head_dim], self.tail_v[src .. src + head_dim]);
            }
        } else {
            const bid: u32 = @intCast(tok / compress_ratio);
            const ti = tok % compress_ratio;
            var req = [_]u32{bid};
            var slot = [_]u32{0};
            try self.store.resolveBlocks(&req, &slot);
            const raw = self.store.slotSliceConst(slot[0]);
            const u16_ptr: [*]const u16 = @ptrCast(@alignCast(raw.ptr));
            const k_blk = u16_ptr[0..kv_block_half_elems];
            const v_blk = u16_ptr[kv_block_half_elems .. kv_block_half_elems * 2];
            for (0..n_kv_heads) |h| {
                const src = ti * kv_token_elems + h * head_dim;
                const dst = ((row * n_kv_heads + h) * sel_len + pos) * head_dim;
                @memcpy(k_out[dst .. dst + head_dim], k_blk[src .. src + head_dim]);
                @memcpy(v_out[dst .. dst + head_dim], v_blk[src .. src + head_dim]);
            }
        }
    }
};

fn bf16ArrayFromU16(data: []const u16, shape: []const i32) !Array {
    const inner = c.c.mlx_array_new_data(
        @ptrCast(data.ptr),
        shape.ptr,
        @intCast(shape.len),
        c.c.MLX_BFLOAT16,
    );
    return .{ .inner = inner };
}

test "Qwen4PagedKV: bit-exact gather with SSD eviction and O(1) speculative rollback" {
    const allocator = std.testing.allocator;
    const stream = c.c.mlx_default_cpu_stream_new();
    defer _ = c.c.mlx_stream_free(stream);
    const ctx = EagerContext{ .allocator = allocator, .stream = .{ .inner = stream } };

    // Small HotPool (8 slots = 32 tokens) to force SSD eviction during a 65-token prefill.
    var paged = try Qwen4PagedKV.init(allocator, .{
        .hot_budget_mb = 0,
        .num_full_layers = 1,
        .min_hot_slots_per_layer = 8,
        .tail_pin_slots = 2,
        .cold_dir = "/tmp/dmlx_qwen4_paged_kv_test",
    });
    defer paged.deinit();

    const total_t: usize = 65; // 16 full blocks + 1 tail token
    const k_ref = try allocator.alloc(u16, n_kv_heads * total_t * head_dim);
    defer allocator.free(k_ref);
    const v_ref = try allocator.alloc(u16, n_kv_heads * total_t * head_dim);
    defer allocator.free(v_ref);
    for (0..n_kv_heads) |h| {
        for (0..total_t) |t| {
            for (0..head_dim) |d| {
                const idx = (h * total_t + t) * head_dim + d;
                k_ref[idx] = @intCast(((t * 17 + h * 3 + d) & 0x3FFF) | 0x3F80);
                v_ref[idx] = @intCast(((t * 31 + h * 5 + d) & 0x3FFF) | 0x4000);
            }
        }
    }

    const shape_all = [_]i32{ 1, @intCast(n_kv_heads), @intCast(total_t), @intCast(head_dim) };
    var k_arr = try bf16ArrayFromU16(k_ref, &shape_all);
    defer k_arr.deinit();
    var v_arr = try bf16ArrayFromU16(v_ref, &shape_all);
    defer v_arr.deinit();

    try paged.appendTokens(ctx, k_arr, v_arr, false);
    try std.testing.expectEqual(@as(i32, 65), paged.total_tokens);
    try std.testing.expectEqual(@as(u32, 16), paged.store.blockCount());
    try std.testing.expectEqual(@as(usize, 1), paged.tail_len);
    try std.testing.expect(paged.store.hasColdFile());

    // Gather cold blocks 0, 2, 15 + tail token 64 (S=1 decode at q_start=64).
    const top_b_vals = [_]u32{ 0, 2, 15 };
    var top_b = try Array.fromData(allocator, u32, &top_b_vals, &[_]i32{ 1, 3 });
    defer top_b.deinit();

    var gathered = try paged.gatherSelectedKV(ctx, top_b, 1, 3, 64);
    defer gathered.deinit();
    try gathered.k_sel.eval();
    try gathered.v_sel.eval();

    const k_got: [*]const u16 = @ptrCast(@alignCast(c.c.mlx_array_data_uint8(gathered.k_sel.inner).?));
    const v_got: [*]const u16 = @ptrCast(@alignCast(c.c.mlx_array_data_uint8(gathered.v_sel.inner).?));
    const sel_len: usize = 3 * compress_ratio + compress_ratio; // 16
    // Verify block 0 (pos 0..3 -> tok 0..3), block 2 (pos 4..7 -> tok 8..11), tail tok 64 (pos 12).
    const check_pairs = [_][2]usize{ .{ 0, 0 }, .{ 3, 3 }, .{ 4, 8 }, .{ 7, 11 }, .{ 8, 60 }, .{ 12, 64 } };
    for (check_pairs) |pair| {
        const pos = pair[0];
        const tok = pair[1];
        for (0..n_kv_heads) |h| {
            const ref_off = (h * total_t + tok) * head_dim;
            const got_off = (h * sel_len + pos) * head_dim;
            try std.testing.expectEqual(k_ref[ref_off], k_got[got_off]);
            try std.testing.expectEqual(v_ref[ref_off + 255], v_got[got_off + 255]);
        }
    }

    // Speculative verify append (defer_block_commit = true) + O(1) rollback with zero disk writes.
    const writes_before = paged.store.stats.disk_write_ops;
    const draft_s: usize = 5;
    const dk = try allocator.alloc(u16, n_kv_heads * draft_s * head_dim);
    defer allocator.free(dk);
    @memset(dk, 0x3F80);
    const shape_d = [_]i32{ 1, @intCast(n_kv_heads), @intCast(draft_s), @intCast(head_dim) };
    var dk_arr = try bf16ArrayFromU16(dk, &shape_d);
    defer dk_arr.deinit();
    try paged.appendTokens(ctx, dk_arr, dk_arr, true);
    try std.testing.expectEqual(@as(i32, 70), paged.total_tokens);
    try std.testing.expectEqual(writes_before, paged.store.stats.disk_write_ops);

    // Accept only 2 of the 5 draft tokens -> new_len = 67 (16 blocks + 3 tail tokens).
    try paged.commitTo(67);
    try std.testing.expectEqual(@as(i32, 67), paged.total_tokens);
    try std.testing.expectEqual(@as(usize, 3), paged.tail_len);
    try std.testing.expectEqual(writes_before, paged.store.stats.disk_write_ops);
}
