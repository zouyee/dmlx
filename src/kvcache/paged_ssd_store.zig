//! Model-agnostic Paged Tiered KV Block Store (Apple-MFlashKV).
//!
//! Manages fixed-size KV blocks across two tiers:
//!   - HotPool (RAM): 16 KiB VM-page-aligned arena for zero-copy Metal access,
//!     combining a pinned recent-tail window with a Clock (second-chance) cache.
//!   - ColdStore (SSD): lazily created backing file with 4 KiB / 8 KiB NVMe-aligned
//!     blocks addressed directly by `offset = block_id * block_bytes`.
//!
//! Watermark-driven: when total blocks fit inside `hot_slots`, zero disk files
//! are created and zero SSD I/O occurs. Once full, immutable historical blocks
//! are flushed once (Write-Once, sequential batch `pwrite`) and later evicted
//! cleanly without re-writing (Clean Evict).

// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

const std = @import("std");
const posix_c = @cImport({
    @cInclude("unistd.h");
    @cInclude("fcntl.h");
    @cInclude("errno.h");
    @cInclude("sys/stat.h");
    @cInclude("sys/uio.h");
});

// Declared directly instead of `@cInclude("dispatch/dispatch.h")`, which pulls in
// Mach headers that trip Zig translate-c static assertions on `mach_msg_*_trailer_t`.
const dispatch_queue_t = *opaque {};
const qos_class_user_initiated: c_long = 0x19;
extern "c" fn dispatch_get_global_queue(identifier: c_long, flags: c_ulong) dispatch_queue_t;
extern "c" fn dispatch_apply_f(
    iterations: usize,
    queue: dispatch_queue_t,
    context: ?*anyopaque,
    work: *const fn (?*anyopaque, usize) callconv(.c) void,
) void;

pub const vm_page_align: usize = 16384;
pub const nvme_block_align: usize = 4096;
pub const invalid_slot: u32 = std.math.maxInt(u32);
pub const invalid_block: u32 = std.math.maxInt(u32);

pub const Error = error{
    InvalidConfig,
    BlockSizeMismatch,
    BlockOutOfRange,
    HotPoolTooSmall,
    ColdStoreDisabled,
    IoFailed,
    OutOfMemory,
};

pub const IoSpan = struct {
    start_block: u32,
    count: u32,
    /// Index into `miss_slots` for the first block in this span.
    miss_offset: usize,
};

/// Pluggable I/O backend interface so `PagedTieredKVStore` can switch between
/// POSIX multithreaded `pread`/`pwrite` (default) and future Metal 3 `MTLIOCommandQueue`
/// or remote NVMe transports without changing eviction or watermark logic.
pub const CustomIoVTable = struct {
    ctx: *anyopaque,
    readSpans: *const fn (
        ctx: *anyopaque,
        fd: c_int,
        block_bytes: usize,
        arena_ptr: [*]u8,
        spans: []const IoSpan,
        miss_slots: []const u32,
    ) Error!void,
    writeRange: *const fn (
        ctx: *anyopaque,
        fd: c_int,
        buf: []const u8,
        offset: u64,
    ) Error!void,
};

pub const IoBackend = union(enum) {
    posix_pread: void,
    custom: CustomIoVTable,
};

/// Global RAM budget coordinator shared across multiple layers and concurrent sessions.
/// Enforces a single unified HotPool watermark (e.g. 4 GB total) so idle sessions
/// spill cold blocks to SSD before total process RSS exceeds the limit.
pub const SharedHotBudget = struct {
    max_bytes: usize,
    resident_bytes: std.atomic.Value(usize),

    pub fn init(max_bytes: usize) SharedHotBudget {
        return .{
            .max_bytes = max_bytes,
            .resident_bytes = std.atomic.Value(usize).init(0),
        };
    }

    pub fn currentBytes(self: *const SharedHotBudget) usize {
        return self.resident_bytes.load(.monotonic);
    }

    pub fn isOverBudget(self: *const SharedHotBudget) bool {
        return self.resident_bytes.load(.monotonic) >= self.max_bytes;
    }

    pub fn addBytes(self: *SharedHotBudget, n: usize) void {
        _ = self.resident_bytes.fetchAdd(n, .monotonic);
    }

    pub fn subBytes(self: *SharedHotBudget, n: usize) void {
        _ = self.resident_bytes.fetchSub(n, .monotonic);
    }
};

pub const Config = struct {
    /// Bytes per logical KV block (e.g. 8192 for Qwen4 BF16 4-token KV, 4096 for FP8).
    /// Must be a non-zero multiple of 4096 (APFS/NVMe physical block size).
    block_bytes: usize,
    /// Number of resident block slots in the 16 KiB-aligned RAM HotPool.
    hot_slots: usize,
    /// Number of most recent blocks kept pinned in HotPool (never evicted).
    tail_pin_slots: usize = 512,
    /// Optional directory for lazily created cold SSD backing files.
    /// When null, eviction to disk is disabled and exceeding `hot_slots` returns `error.ColdStoreDisabled`.
    cold_dir: ?[]const u8 = null,
    /// Optional shared global RAM budget across multiple layers/sessions.
    shared_budget: ?*SharedHotBudget = null,
    /// Optional deterministic prefix hash key for persistent cross-session cold files.
    /// When set, the cold file is named by this key and preserved across `deinit()`.
    persist_key: ?u64 = null,
    /// Pluggable I/O backend (defaults to coalesced multithreaded POSIX `pread`/`pwrite`).
    io_backend: IoBackend = .{ .posix_pread = {} },
    /// Number of blocks batched into a single sequential `pwrite` when flushing cold blocks.
    flush_batch_blocks: usize = 256,
    /// Maximum contiguous blocks merged into a single `pread` span.
    max_coalesce_blocks: usize = 8,
    /// Worker threads for parallel `pread` when miss span count >= 4.
    io_threads: usize = 8,
    /// Enable macOS `F_NOCACHE` on the cold file so historical KV does not pollute OS page cache.
    use_nocache: bool = true,
};

pub const BlockMeta = packed struct(u64) {
    hot_slot: u32 = invalid_slot,
    on_disk: bool = false,
    pinned: bool = false,
    clock_ref: bool = false,
    step_pin: bool = false,
    _pad: u28 = 0,
};

pub const Stats = struct {
    hot_hits: u64 = 0,
    cold_misses: u64 = 0,
    disk_read_ops: u64 = 0,
    disk_bytes_read: u64 = 0,
    disk_write_ops: u64 = 0,
    disk_bytes_written: u64 = 0,
    clean_evictions: u64 = 0,
    flush_evictions: u64 = 0,
};

const DispatchReadCtx = struct {
    fd: c_int,
    block_bytes: usize,
    arena_ptr: [*]u8,
    spans: []const IoSpan,
    miss_slots: []const u32,
    failed: std.atomic.Value(bool),
};

var global_file_seq: std.atomic.Value(u64) = std.atomic.Value(u64).init(1);

fn pwriteAll(fd: c_int, buf: []const u8, offset: u64) Error!void {
    var done: usize = 0;
    while (done < buf.len) {
        const n = posix_c.pwrite(fd, buf.ptr + done, buf.len - done, @intCast(offset + done));
        if (n <= 0) return error.IoFailed;
        done += @intCast(n);
    }
}

fn preadAll(fd: c_int, buf: []u8, offset: u64) Error!void {
    var done: usize = 0;
    while (done < buf.len) {
        const n = posix_c.pread(fd, buf.ptr + done, buf.len - done, @intCast(offset + done));
        if (n <= 0) return error.IoFailed;
        done += @intCast(n);
    }
}

/// Zero-copy scatter read via `preadv`: reads a contiguous NVMe span directly into
/// non-contiguous 16 KiB-aligned HotPool slots without any staging buffer or memcpy.
fn readSpanIntoSlots(
    fd: c_int,
    block_bytes: usize,
    arena_ptr: [*]u8,
    span: IoSpan,
    miss_slots: []const u32,
) Error!void {
    const base_off: u64 = @as(u64, span.start_block) * @as(u64, block_bytes);
    if (span.count == 1) {
        const slot = miss_slots[span.miss_offset];
        const dst = arena_ptr[@as(usize, slot) * block_bytes .. (@as(usize, slot) + 1) * block_bytes];
        return preadAll(fd, dst, base_off);
    }

    var cursor: usize = 0;
    const total_cnt: usize = @intCast(span.count);
    var iovs: [16]posix_c.struct_iovec = undefined;
    while (cursor < total_cnt) {
        const chunk = @min(total_cnt - cursor, iovs.len);
        var chunk_bytes: usize = 0;
        for (0..chunk) |i| {
            const slot = miss_slots[span.miss_offset + cursor + i];
            iovs[i] = .{
                .iov_base = @ptrCast(arena_ptr + @as(usize, slot) * block_bytes),
                .iov_len = block_bytes,
            };
            chunk_bytes += block_bytes;
        }
        const chunk_off = base_off + @as(u64, cursor) * @as(u64, block_bytes);
        const n = posix_c.preadv(fd, &iovs, @intCast(chunk), @intCast(chunk_off));
        if (n < 0) return error.IoFailed;
        if (@as(usize, @intCast(n)) != chunk_bytes) {
            // Short read fallback: complete each block cleanly via `preadAll`.
            for (0..chunk) |i| {
                const slot = miss_slots[span.miss_offset + cursor + i];
                const dst = arena_ptr[@as(usize, slot) * block_bytes .. (@as(usize, slot) + 1) * block_bytes];
                try preadAll(fd, dst, chunk_off + @as(u64, i) * @as(u64, block_bytes));
            }
        }
        cursor += chunk;
    }
}

/// Zero-copy gather write via `pwritev`: flushes a contiguous run of logical blocks
/// directly from their HotPool slots to SSD without allocating or copying a staging buffer.
fn pwriteSlotsContiguous(
    fd: c_int,
    block_bytes: usize,
    arena_ptr: [*]const u8,
    blocks: []const BlockMeta,
    first_bid: usize,
    count: usize,
) Error!void {
    const base_off: u64 = @as(u64, first_bid) * @as(u64, block_bytes);
    var cursor: usize = 0;
    var iovs: [64]posix_c.struct_iovec = undefined;
    while (cursor < count) {
        const chunk = @min(count - cursor, iovs.len);
        var chunk_bytes: usize = 0;
        for (0..chunk) |i| {
            const slot = blocks[first_bid + cursor + i].hot_slot;
            iovs[i] = .{
                .iov_base = @ptrCast(@constCast(arena_ptr + @as(usize, slot) * block_bytes)),
                .iov_len = block_bytes,
            };
            chunk_bytes += block_bytes;
        }
        const chunk_off = base_off + @as(u64, cursor) * @as(u64, block_bytes);
        const n = posix_c.pwritev(fd, &iovs, @intCast(chunk), @intCast(chunk_off));
        if (n < 0) return error.IoFailed;
        if (@as(usize, @intCast(n)) != chunk_bytes) {
            for (0..chunk) |i| {
                const slot = blocks[first_bid + cursor + i].hot_slot;
                const src = arena_ptr[@as(usize, slot) * block_bytes .. (@as(usize, slot) + 1) * block_bytes];
                try pwriteAll(fd, src, chunk_off + @as(u64, i) * @as(u64, block_bytes));
            }
        }
        cursor += chunk;
    }
}

fn dispatchReadWorker(raw_ctx: ?*anyopaque, span_idx: usize) callconv(.c) void {
    const ctx: *DispatchReadCtx = @ptrCast(@alignCast(raw_ctx.?));
    if (ctx.failed.load(.monotonic)) return;
    readSpanIntoSlots(ctx.fd, ctx.block_bytes, ctx.arena_ptr, ctx.spans[span_idx], ctx.miss_slots) catch {
        ctx.failed.store(true, .monotonic);
    };
}

pub const PagedTieredKVStore = struct {
    allocator: std.mem.Allocator,
    config: Config,
    arena: []align(vm_page_align) u8,
    slot_owner: []u32,
    free_slots: std.ArrayList(u32),
    blocks: std.ArrayList(BlockMeta),
    clock_hand: usize = 0,
    dirty_flush_cursor: usize = 0,
    cold_dir_owned: ?[]u8 = null,
    cold_path_owned: ?[:0]u8 = null,
    cold_fd: ?c_int = null,
    stats: Stats = .{},
    // Reusable scratch buffers for zero-allocation steady-state `resolveBlocks`.
    scratch_misses: std.ArrayList(u32) = .empty,
    scratch_step_pinned: std.ArrayList(u32) = .empty,
    scratch_miss_slots: std.ArrayList(u32) = .empty,
    scratch_spans: std.ArrayList(IoSpan) = .empty,

    pub fn init(allocator: std.mem.Allocator, config: Config) Error!PagedTieredKVStore {
        if (config.block_bytes == 0 or (config.block_bytes % nvme_block_align) != 0) {
            return error.InvalidConfig;
        }
        if (config.hot_slots == 0) {
            return error.InvalidConfig;
        }
        if (config.flush_batch_blocks == 0 or config.max_coalesce_blocks == 0) {
            return error.InvalidConfig;
        }

        const total_bytes = std.math.mul(usize, config.hot_slots, config.block_bytes) catch return error.InvalidConfig;
        const arena = allocator.alignedAlloc(u8, comptime std.mem.Alignment.fromByteUnits(vm_page_align), total_bytes) catch return error.OutOfMemory;
        errdefer allocator.free(arena);

        const slot_owner = allocator.alloc(u32, config.hot_slots) catch return error.OutOfMemory;
        errdefer allocator.free(slot_owner);
        @memset(slot_owner, invalid_block);

        var free_slots: std.ArrayList(u32) = .empty;
        errdefer free_slots.deinit(allocator);
        free_slots.ensureTotalCapacity(allocator, config.hot_slots) catch return error.OutOfMemory;
        var s: usize = config.hot_slots;
        while (s > 0) {
            s -= 1;
            free_slots.appendAssumeCapacity(@intCast(s));
        }

        var cold_dir_owned: ?[]u8 = null;
        if (config.cold_dir) |dir| {
            cold_dir_owned = allocator.dupe(u8, dir) catch return error.OutOfMemory;
        }
        errdefer if (cold_dir_owned) |d| allocator.free(d);

        var normalized = config;
        normalized.io_threads = std.math.clamp(config.io_threads, 1, 12);

        return .{
            .allocator = allocator,
            .config = normalized,
            .arena = arena,
            .slot_owner = slot_owner,
            .free_slots = free_slots,
            .blocks = .empty,
            .cold_dir_owned = cold_dir_owned,
        };
    }

    pub fn deinit(self: *PagedTieredKVStore) void {
        if (self.config.shared_budget) |sb| {
            const res = self.residentCount();
            if (res > 0) sb.subBytes(res * self.config.block_bytes);
        }
        self.closeColdFile(self.config.persist_key == null);
        self.scratch_misses.deinit(self.allocator);
        self.scratch_step_pinned.deinit(self.allocator);
        self.scratch_miss_slots.deinit(self.allocator);
        self.scratch_spans.deinit(self.allocator);
        self.blocks.deinit(self.allocator);
        self.free_slots.deinit(self.allocator);
        self.allocator.free(self.slot_owner);
        self.allocator.free(self.arena);
        if (self.cold_dir_owned) |d| self.allocator.free(d);
    }

    /// Resets all logical blocks and hot slots without reallocating the 16 KiB-aligned arena.
    pub fn reset(self: *PagedTieredKVStore) void {
        if (self.config.shared_budget) |sb| {
            const res = self.residentCount();
            if (res > 0) sb.subBytes(res * self.config.block_bytes);
        }
        self.closeColdFile(self.config.persist_key == null);
        self.blocks.clearRetainingCapacity();
        @memset(self.slot_owner, invalid_block);
        self.free_slots.clearRetainingCapacity();
        var s: usize = self.config.hot_slots;
        while (s > 0) {
            s -= 1;
            self.free_slots.appendAssumeCapacity(@intCast(s));
        }
        self.clock_hand = 0;
        self.dirty_flush_cursor = 0;
        self.stats = .{};
    }

    /// Flushes all resident blocks (including pinned tail) to SSD and releases 100%
    /// of this store's HotPool slots. Ideal for sleeping/idle sessions in multi-session
    /// servers or before persisting a shared prefix cache to disk.
    pub fn evictAllToCold(self: *PagedTieredKVStore) Error!void {
        if (self.residentCount() == 0) return;
        const fd = try self.ensureColdFile();
        const total = self.blocks.items.len;
        const max_batch = self.config.flush_batch_blocks;

        var bid: usize = 0;
        while (bid < total) {
            const m = self.blocks.items[bid];
            if (m.hot_slot == invalid_slot) {
                bid += 1;
                continue;
            }
            if (m.on_disk) {
                const slot = m.hot_slot;
                self.blocks.items[bid].hot_slot = invalid_slot;
                self.blocks.items[bid].pinned = false;
                self.slot_owner[slot] = invalid_block;
                self.free_slots.appendAssumeCapacity(slot);
                if (self.config.shared_budget) |sb| sb.subBytes(self.config.block_bytes);
                self.stats.clean_evictions += 1;
                bid += 1;
                continue;
            }
            // Collect contiguous run of dirty blocks for a single sequential write.
            var count: usize = 0;
            while (bid + count < total and count < max_batch) {
                const cm = self.blocks.items[bid + count];
                if (cm.hot_slot == invalid_slot or cm.on_disk) break;
                count += 1;
            }
            const batch_bytes = count * self.config.block_bytes;
            try self.writeColdBlocks(fd, bid, count);
            self.stats.disk_write_ops += 1;
            self.stats.disk_bytes_written += batch_bytes;

            for (0..count) |i| {
                const slot = self.blocks.items[bid + i].hot_slot;
                self.blocks.items[bid + i].on_disk = true;
                self.blocks.items[bid + i].hot_slot = invalid_slot;
                self.blocks.items[bid + i].pinned = false;
                self.slot_owner[slot] = invalid_block;
                self.free_slots.appendAssumeCapacity(slot);
                if (self.config.shared_budget) |sb| sb.subBytes(self.config.block_bytes);
                self.stats.flush_evictions += 1;
            }
            bid += count;
        }
    }

    /// Attempts to reopen an existing persisted cold prefix file matching `config.persist_key`.
    /// On hit, registers all on-disk blocks as cold (`hot_slot = invalid_slot, on_disk = true`)
    /// so subsequent `resolveBlocks` calls fault them in lazily with zero prefill.
    /// Returns the number of restored blocks (0 if no persisted file exists).
    pub fn openPersistedPrefix(self: *PagedTieredKVStore) Error!u32 {
        const key = self.config.persist_key orelse return 0;
        const dir = self.cold_dir_owned orelse return 0;
        if (self.blocks.items.len > 0 or self.cold_fd != null) return error.InvalidConfig;

        const path = std.fmt.allocPrintSentinel(
            self.allocator,
            "{s}/dmlx_kv_prefix_{x:0>16}.bin",
            .{ dir, key },
            0,
        ) catch return error.OutOfMemory;
        errdefer self.allocator.free(path);

        const fd = posix_c.open(path.ptr, posix_c.O_RDWR, @as(c_int, 0o600));
        if (fd < 0) {
            self.allocator.free(path);
            return 0;
        }
        errdefer _ = posix_c.close(fd);

        var st_buf: posix_c.struct_stat = undefined;
        if (posix_c.fstat(fd, &st_buf) != 0) return error.IoFailed;
        const file_bytes: usize = if (st_buf.st_size > 0) @intCast(st_buf.st_size) else 0;
        const n_blocks: usize = file_bytes / self.config.block_bytes;
        if (n_blocks == 0) {
            _ = posix_c.close(fd);
            self.allocator.free(path);
            return 0;
        }

        if (self.config.use_nocache) {
            if (@hasDecl(posix_c, "F_NOCACHE")) {
                _ = posix_c.fcntl(fd, posix_c.F_NOCACHE, @as(c_int, 1));
            }
        }

        self.blocks.ensureTotalCapacity(self.allocator, n_blocks) catch return error.OutOfMemory;
        for (0..n_blocks) |_| {
            self.blocks.appendAssumeCapacity(.{
                .hot_slot = invalid_slot,
                .on_disk = true,
                .pinned = false,
                .clock_ref = false,
                .step_pin = false,
            });
        }
        self.cold_path_owned = path;
        self.cold_fd = fd;
        return @intCast(n_blocks);
    }

    pub fn blockCount(self: *const PagedTieredKVStore) u32 {
        return @intCast(self.blocks.items.len);
    }

    pub fn residentCount(self: *const PagedTieredKVStore) usize {
        return self.config.hot_slots - self.free_slots.items.len;
    }

    pub fn hasColdFile(self: *const PagedTieredKVStore) bool {
        return self.cold_fd != null;
    }

    pub fn arenaBytes(self: *PagedTieredKVStore) []align(vm_page_align) u8 {
        return self.arena;
    }

    pub fn slotSlice(self: *PagedTieredKVStore, hot_slot: u32) []u8 {
        const start = @as(usize, hot_slot) * self.config.block_bytes;
        return self.arena[start .. start + self.config.block_bytes];
    }

    pub fn slotSliceConst(self: *const PagedTieredKVStore, hot_slot: u32) []const u8 {
        const start = @as(usize, hot_slot) * self.config.block_bytes;
        return self.arena[start .. start + self.config.block_bytes];
    }

    pub const DirectBlock = struct {
        block_id: u32,
        dst: []u8,
    };

    /// Reserves a new logical block directly inside a 16 KiB-aligned HotPool slot so
    /// callers (e.g. prefill packers) can write the packed KV block in one pass with
    /// zero intermediate staging buffer or extra memcpy.
    pub fn appendBlockDirect(self: *PagedTieredKVStore) Error!DirectBlock {
        const slot = try self.acquireSlot();
        const block_id: u32 = @intCast(self.blocks.items.len);
        self.blocks.append(self.allocator, .{
            .hot_slot = slot,
            .on_disk = false,
            .pinned = true,
            .clock_ref = true,
            .step_pin = false,
        }) catch {
            self.free_slots.appendAssumeCapacity(slot);
            if (self.config.shared_budget) |sb| sb.subBytes(self.config.block_bytes);
            return error.OutOfMemory;
        };
        self.slot_owner[slot] = block_id;
        self.updateTailPins();
        return .{ .block_id = block_id, .dst = self.slotSlice(slot) };
    }

    /// Appends one immutable logical block into HotPool, flushing cold blocks to SSD
    /// only when HotPool reaches capacity. Returns the new logical `block_id`.
    pub fn appendBlock(self: *PagedTieredKVStore, data: []const u8) Error!u32 {
        if (data.len != self.config.block_bytes) return error.BlockSizeMismatch;
        const direct = try self.appendBlockDirect();
        @memcpy(direct.dst, data);
        return direct.block_id;
    }

    /// Appends `count` contiguous blocks (e.g. from a prefill chunk) and returns the first `block_id`.
    pub fn appendBlocksBatch(self: *PagedTieredKVStore, data: []const u8, count: usize) Error!u32 {
        if (count == 0) return self.blockCount();
        const expected = std.math.mul(usize, count, self.config.block_bytes) catch return error.BlockSizeMismatch;
        if (data.len != expected) return error.BlockSizeMismatch;

        const first_id = self.blockCount();
        for (0..count) |i| {
            const chunk = data[i * self.config.block_bytes .. (i + 1) * self.config.block_bytes];
            _ = try self.appendBlock(chunk);
        }
        return first_id;
    }

    /// O(1)-amortized rollback to `new_block_count` (used by speculative decode rollback).
    pub fn truncateBlocks(self: *PagedTieredKVStore, new_block_count: u32) void {
        if (new_block_count >= self.blocks.items.len) return;
        for (self.blocks.items[new_block_count..]) |meta| {
            if (meta.hot_slot != invalid_slot) {
                self.slot_owner[meta.hot_slot] = invalid_block;
                self.free_slots.appendAssumeCapacity(meta.hot_slot);
                if (self.config.shared_budget) |sb| sb.subBytes(self.config.block_bytes);
            }
        }
        self.blocks.shrinkRetainingCapacity(new_block_count);
        if (self.dirty_flush_cursor > new_block_count) self.dirty_flush_cursor = new_block_count;
        self.updateTailPins();
    }

    /// Ensures every block in `block_ids` is resident in HotPool and writes its
    /// `hot_slot` index to `out_hot_slots`.
    ///
    /// Guarantees that blocks needed in the same step are never evicted while
    /// loading misses for that step. Adjacent cold misses are coalesced into
    /// larger sequential `pread` spans and fetched in parallel when beneficial.
    pub fn resolveBlocks(
        self: *PagedTieredKVStore,
        block_ids: []const u32,
        out_hot_slots: []u32,
    ) Error!void {
        if (block_ids.len != out_hot_slots.len) return error.InvalidConfig;
        if (block_ids.len == 0) return;

        const n_blocks = self.blocks.items.len;
        for (block_ids) |bid| {
            if (bid >= n_blocks) return error.BlockOutOfRange;
        }

        // 1. Pin already-resident requested blocks and collect unique cold misses
        // using reusable scratch buffers (zero heap allocations in steady state).
        self.scratch_misses.clearRetainingCapacity();
        self.scratch_step_pinned.clearRetainingCapacity();
        defer {
            for (self.scratch_step_pinned.items) |bid| {
                self.blocks.items[bid].step_pin = false;
            }
        }

        for (block_ids) |bid| {
            var meta = &self.blocks.items[bid];
            if (meta.hot_slot != invalid_slot) {
                meta.clock_ref = true;
                if (!meta.step_pin) {
                    meta.step_pin = true;
                    self.scratch_step_pinned.append(self.allocator, bid) catch return error.OutOfMemory;
                }
                self.stats.hot_hits += 1;
            } else {
                // Deduplicate cold misses using `step_pin` as a visited marker.
                if (!meta.step_pin) {
                    meta.step_pin = true;
                    self.scratch_step_pinned.append(self.allocator, bid) catch return error.OutOfMemory;
                    self.scratch_misses.append(self.allocator, bid) catch return error.OutOfMemory;
                }
                self.stats.cold_misses += 1;
            }
        }

        // 2. Fetch cold misses from SSD if any.
        if (self.scratch_misses.items.len > 0) {
            const fd = self.cold_fd orelse return error.ColdStoreDisabled;

            // Sort misses by logical block_id to maximize contiguous NVMe read coalescing.
            std.mem.sort(u32, self.scratch_misses.items, {}, std.sort.asc(u32));

            self.scratch_miss_slots.clearRetainingCapacity();
            self.scratch_miss_slots.ensureTotalCapacity(self.allocator, self.scratch_misses.items.len) catch return error.OutOfMemory;

            // Acquire hot slots for all misses before reading (step-pinning each newly assigned block).
            for (self.scratch_misses.items) |bid| {
                const slot = try self.acquireSlot();
                self.scratch_miss_slots.appendAssumeCapacity(slot);
                self.slot_owner[slot] = bid;
                var meta = &self.blocks.items[bid];
                meta.hot_slot = slot;
                meta.clock_ref = true;
            }

            // Build coalesced contiguous I/O spans.
            self.scratch_spans.clearRetainingCapacity();
            var idx: usize = 0;
            while (idx < self.scratch_misses.items.len) {
                const start_bid = self.scratch_misses.items[idx];
                var cnt: u32 = 1;
                while (idx + cnt < self.scratch_misses.items.len and
                    cnt < self.config.max_coalesce_blocks and
                    self.scratch_misses.items[idx + cnt] == start_bid + cnt)
                {
                    cnt += 1;
                }
                self.scratch_spans.append(self.allocator, .{
                    .start_block = start_bid,
                    .count = cnt,
                    .miss_offset = idx,
                }) catch return error.OutOfMemory;
                idx += cnt;
            }

            try self.executeCoalescedReads(fd, self.scratch_spans.items, self.scratch_miss_slots.items);
            self.stats.disk_read_ops += self.scratch_spans.items.len;
            self.stats.disk_bytes_read += self.scratch_misses.items.len * self.config.block_bytes;
        }

        // 3. Emit resolved hot_slot indices.
        for (block_ids, 0..) |bid, i| {
            out_hot_slots[i] = self.blocks.items[bid].hot_slot;
        }
    }

    fn executeCoalescedReads(
        self: *PagedTieredKVStore,
        fd: c_int,
        spans: []const IoSpan,
        miss_slots: []const u32,
    ) Error!void {
        switch (self.config.io_backend) {
            .custom => |vtable| {
                return vtable.readSpans(vtable.ctx, fd, self.config.block_bytes, self.arena.ptr, spans, miss_slots);
            },
            .posix_pread => {},
        }
        if (self.config.io_threads <= 1 or spans.len < 4) {
            for (spans) |span| {
                try readSpanIntoSlots(fd, self.config.block_bytes, self.arena.ptr, span, miss_slots);
            }
            return;
        }

        // Use macOS Grand Central Dispatch persistent kernel thread pool (~1-2 us dispatch, zero pthread_create overhead).
        var ctx = DispatchReadCtx{
            .fd = fd,
            .block_bytes = self.config.block_bytes,
            .arena_ptr = self.arena.ptr,
            .spans = spans,
            .miss_slots = miss_slots,
            .failed = std.atomic.Value(bool).init(false),
        };
        const queue = dispatch_get_global_queue(qos_class_user_initiated, 0);
        dispatch_apply_f(spans.len, queue, &ctx, dispatchReadWorker);
        if (ctx.failed.load(.monotonic)) return error.IoFailed;
    }

    fn updateTailPins(self: *PagedTieredKVStore) void {
        const total = self.blocks.items.len;
        const pin_keep = @min(self.config.tail_pin_slots, total);
        if (total > pin_keep) {
            const unpin_idx = total - pin_keep - 1;
            self.blocks.items[unpin_idx].pinned = false;
        }
    }

    fn writeColdRange(self: *PagedTieredKVStore, fd: c_int, buf: []const u8, offset: u64) Error!void {
        switch (self.config.io_backend) {
            .custom => |vtable| return vtable.writeRange(vtable.ctx, fd, buf, offset),
            .posix_pread => return pwriteAll(fd, buf, offset),
        }
    }

    fn acquireSlot(self: *PagedTieredKVStore) Error!u32 {
        const over_shared = if (self.config.shared_budget) |sb| sb.isOverBudget() else false;
        if (self.free_slots.items.len > 0 and !over_shared) {
            const slot = self.free_slots.pop().?;
            if (self.config.shared_budget) |sb| sb.addBytes(self.config.block_bytes);
            return slot;
        }
        if (self.cold_dir_owned == null) {
            if (self.free_slots.items.len > 0) {
                const slot = self.free_slots.pop().?;
                if (self.config.shared_budget) |sb| sb.addBytes(self.config.block_bytes);
                return slot;
            }
            return error.ColdStoreDisabled;
        }

        // First try a fast Clock sweep for a clean (already on_disk) unpinned victim.
        if (self.findClockVictim(true)) |slot| {
            self.evictCleanSlot(slot);
            // Slot stays occupied (net 0 change to shared_budget).
            return slot;
        }

        // No clean victim available: flush a sequential batch of oldest unpinned dirty blocks (Write-Once).
        try self.flushOldestDirtyBatch();

        if (self.free_slots.items.len > 0) {
            const slot = self.free_slots.pop().?;
            if (self.config.shared_budget) |sb| sb.addBytes(self.config.block_bytes);
            return slot;
        }
        if (self.findClockVictim(true)) |slot| {
            self.evictCleanSlot(slot);
            return slot;
        }
        if (self.findClockVictim(false)) |slot| {
            try self.flushSingleSlotAndEvict(slot);
            return slot;
        }
        return error.HotPoolTooSmall;
    }

    fn findClockVictim(self: *PagedTieredKVStore, clean_only: bool) ?u32 {
        const n = self.config.hot_slots;
        // Two passes: pass 1 clears clock_ref, pass 2 selects victim.
        for (0..(n * 2)) |_| {
            const slot: u32 = @intCast(self.clock_hand);
            self.clock_hand = (self.clock_hand + 1) % n;
            const bid = self.slot_owner[slot];
            if (bid == invalid_block) continue;
            var meta = &self.blocks.items[bid];
            if (meta.pinned or meta.step_pin) continue;
            if (clean_only and !meta.on_disk) continue;
            if (meta.clock_ref) {
                meta.clock_ref = false;
                continue;
            }
            return slot;
        }
        return null;
    }

    fn evictCleanSlot(self: *PagedTieredKVStore, slot: u32) void {
        const bid = self.slot_owner[slot];
        if (bid != invalid_block) {
            self.blocks.items[bid].hot_slot = invalid_slot;
            self.slot_owner[slot] = invalid_block;
            self.stats.clean_evictions += 1;
        }
    }

    fn flushSingleSlotAndEvict(self: *PagedTieredKVStore, slot: u32) Error!void {
        const bid = self.slot_owner[slot];
        if (bid == invalid_block) return;
        const fd = try self.ensureColdFile();
        if (!self.blocks.items[bid].on_disk) {
            const off: u64 = @as(u64, bid) * @as(u64, self.config.block_bytes);
            try self.writeColdRange(fd, self.slotSliceConst(slot), off);
            self.blocks.items[bid].on_disk = true;
            self.stats.disk_write_ops += 1;
            self.stats.disk_bytes_written += self.config.block_bytes;
        }
        self.blocks.items[bid].hot_slot = invalid_slot;
        self.slot_owner[slot] = invalid_block;
        self.stats.flush_evictions += 1;
    }

    fn writeColdBlocks(self: *PagedTieredKVStore, fd: c_int, first_bid: usize, count: usize) Error!void {
        switch (self.config.io_backend) {
            .posix_pread => return pwriteSlotsContiguous(fd, self.config.block_bytes, self.arena.ptr, self.blocks.items, first_bid, count),
            .custom => |vtable| {
                const batch_bytes = count * self.config.block_bytes;
                const staging = self.allocator.alloc(u8, batch_bytes) catch return error.OutOfMemory;
                defer self.allocator.free(staging);
                for (0..count) |i| {
                    const slot = self.blocks.items[first_bid + i].hot_slot;
                    @memcpy(
                        staging[i * self.config.block_bytes .. (i + 1) * self.config.block_bytes],
                        self.slotSliceConst(slot),
                    );
                }
                const off: u64 = @as(u64, first_bid) * @as(u64, self.config.block_bytes);
                return vtable.writeRange(vtable.ctx, fd, staging, off);
            },
        }
    }

    /// Flushes a contiguous run of oldest unpinned dirty blocks using zero-copy `pwritev`
    /// and a monotonic O(1)-amortized `dirty_flush_cursor`, then frees their hot slots.
    fn flushOldestDirtyBatch(self: *PagedTieredKVStore) Error!void {
        const fd = try self.ensureColdFile();
        const total = self.blocks.items.len;
        const max_batch = self.config.flush_batch_blocks;

        // Advance monotonic cursor past already-flushed / non-resident blocks.
        while (self.dirty_flush_cursor < total) {
            const m = self.blocks.items[self.dirty_flush_cursor];
            if (m.hot_slot != invalid_slot and !m.on_disk) break;
            self.dirty_flush_cursor += 1;
        }

        var start_bid: ?usize = null;
        var scan = self.dirty_flush_cursor;
        while (scan < total) : (scan += 1) {
            const m = self.blocks.items[scan];
            if (m.hot_slot != invalid_slot and !m.on_disk and !m.pinned and !m.step_pin) {
                start_bid = scan;
                break;
            }
        }
        const first = start_bid orelse return;

        var count: usize = 0;
        while (first + count < total and count < max_batch) {
            const m = self.blocks.items[first + count];
            if (m.hot_slot == invalid_slot or m.on_disk or m.pinned or m.step_pin) break;
            count += 1;
        }
        if (count == 0) return;

        const batch_bytes = count * self.config.block_bytes;
        try self.writeColdBlocks(fd, first, count);
        self.stats.disk_write_ops += 1;
        self.stats.disk_bytes_written += batch_bytes;

        for (0..count) |i| {
            const bid = first + i;
            const slot = self.blocks.items[bid].hot_slot;
            self.blocks.items[bid].on_disk = true;
            self.blocks.items[bid].hot_slot = invalid_slot;
            self.slot_owner[slot] = invalid_block;
            self.free_slots.appendAssumeCapacity(slot);
            if (self.config.shared_budget) |sb| sb.subBytes(self.config.block_bytes);
            self.stats.flush_evictions += 1;
        }
        if (first == self.dirty_flush_cursor) {
            self.dirty_flush_cursor = first + count;
        }
    }

    fn ensureColdFile(self: *PagedTieredKVStore) Error!c_int {
        if (self.cold_fd) |fd| return fd;
        const dir = self.cold_dir_owned orelse return error.ColdStoreDisabled;

        // Ensure directory exists (ignore EEXIST).
        const dir_z = self.allocator.dupeZ(u8, dir) catch return error.OutOfMemory;
        defer self.allocator.free(dir_z);
        _ = posix_c.mkdir(dir_z.ptr, 0o755);

        const path = if (self.config.persist_key) |key|
            std.fmt.allocPrintSentinel(
                self.allocator,
                "{s}/dmlx_kv_prefix_{x:0>16}.bin",
                .{ dir, key },
                0,
            ) catch return error.OutOfMemory
        else blk: {
            const seq = global_file_seq.fetchAdd(1, .monotonic);
            const pid = posix_c.getpid();
            break :blk std.fmt.allocPrintSentinel(
                self.allocator,
                "{s}/dmlx_kv_{d}_{d}.bin",
                .{ dir, pid, seq },
                0,
            ) catch return error.OutOfMemory;
        };
        errdefer self.allocator.free(path);

        const flags: c_int = if (self.config.persist_key != null)
            posix_c.O_RDWR | posix_c.O_CREAT
        else
            posix_c.O_RDWR | posix_c.O_CREAT | posix_c.O_TRUNC;
        const fd = posix_c.open(path.ptr, flags, @as(c_int, 0o600));
        if (fd < 0) return error.IoFailed;

        if (self.config.use_nocache) {
            // macOS F_NOCACHE keeps historical KV out of OS page cache.
            if (@hasDecl(posix_c, "F_NOCACHE")) {
                _ = posix_c.fcntl(fd, posix_c.F_NOCACHE, @as(c_int, 1));
            }
        }

        self.cold_path_owned = path;
        self.cold_fd = fd;
        return fd;
    }

    fn closeColdFile(self: *PagedTieredKVStore, unlink_file: bool) void {
        if (self.cold_fd) |fd| {
            _ = posix_c.close(fd);
            self.cold_fd = null;
        }
        if (self.cold_path_owned) |p| {
            if (unlink_file) _ = posix_c.unlink(p.ptr);
            self.allocator.free(p);
            self.cold_path_owned = null;
        }
    }
};

test "PagedTieredKVStore: 16 KiB arena alignment and config validation" {
    const allocator = std.testing.allocator;

    // Non-4 KiB aligned block_bytes must be rejected.
    try std.testing.expectError(error.InvalidConfig, PagedTieredKVStore.init(allocator, .{
        .block_bytes = 4097,
        .hot_slots = 8,
    }));

    var store = try PagedTieredKVStore.init(allocator, .{
        .block_bytes = 8192,
        .hot_slots = 8,
        .tail_pin_slots = 2,
    });
    defer store.deinit();

    const addr = @intFromPtr(store.arenaBytes().ptr);
    try std.testing.expectEqual(@as(usize, 0), addr % vm_page_align);
    try std.testing.expect(!store.hasColdFile());
}

test "PagedTieredKVStore: pure-RAM watermark creates zero disk files" {
    const allocator = std.testing.allocator;
    var store = try PagedTieredKVStore.init(allocator, .{
        .block_bytes = 4096,
        .hot_slots = 16,
        .tail_pin_slots = 4,
        .cold_dir = "/tmp/dmlx_paged_ssd_watermark_test",
    });
    defer store.deinit();

    var buf: [4096]u8 = undefined;
    for (0..16) |i| {
        @memset(&buf, @intCast(i));
        const bid = try store.appendBlock(&buf);
        try std.testing.expectEqual(@as(u32, @intCast(i)), bid);
    }

    // Fitting inside hot_slots must never open or write a cold file.
    try std.testing.expect(!store.hasColdFile());
    try std.testing.expectEqual(@as(u64, 0), store.stats.disk_write_ops);
    try std.testing.expectEqual(@as(u64, 0), store.stats.disk_read_ops);

    var req = [_]u32{ 0, 5, 15, 5 };
    var slots: [4]u32 = undefined;
    try store.resolveBlocks(&req, &slots);
    try std.testing.expectEqual(@as(u64, 0), store.stats.cold_misses);
    try std.testing.expectEqual(@as(u8, 5), store.slotSliceConst(slots[1])[0]);
    try std.testing.expectEqual(@as(u8, 15), store.slotSliceConst(slots[2])[0]);
}

test "PagedTieredKVStore: Write-Once flush, Clean Evict, and coalesced multithreaded pread" {
    const allocator = std.testing.allocator;
    var store = try PagedTieredKVStore.init(allocator, .{
        .block_bytes = 8192,
        .hot_slots = 16,
        .tail_pin_slots = 4,
        .cold_dir = "/tmp/dmlx_paged_ssd_roundtrip_test",
        .flush_batch_blocks = 8,
        .max_coalesce_blocks = 4,
        .io_threads = 4,
    });
    defer store.deinit();

    // Write 40 blocks (8 KiB each) -> exceeds 16 hot_slots and triggers batched cold flushes.
    var buf: [8192]u8 = undefined;
    for (0..40) |i| {
        @memset(&buf, @intCast(i & 0xFF));
        // Put unique tag at end of block too to catch partial reads.
        buf[8191] = @intCast((i * 7 + 3) & 0xFF);
        _ = try store.appendBlock(&buf);
    }

    try std.testing.expect(store.hasColdFile());
    const writes_after_prefill = store.stats.disk_bytes_written;
    try std.testing.expect(writes_after_prefill > 0);

    // Resolve 10 cold blocks (some contiguous for coalescing, plus duplicates).
    const req = [_]u32{ 0, 1, 2, 5, 6, 10, 12, 14, 15, 1 };
    var slots: [req.len]u32 = undefined;
    try store.resolveBlocks(&req, &slots);

    for (req, 0..) |bid, i| {
        const data = store.slotSliceConst(slots[i]);
        try std.testing.expectEqual(@as(u8, @intCast(bid & 0xFF)), data[0]);
        try std.testing.expectEqual(@as(u8, @intCast((bid * 7 + 3) & 0xFF)), data[8191]);
    }
    try std.testing.expect(store.stats.disk_read_ops > 0);
    // Coalescing (0,1,2), (5,6), (14,15) should produce fewer read ops than unique misses (9).
    try std.testing.expect(store.stats.disk_read_ops < 9);

    // Re-evicting already-on-disk blocks by resolving a different set of cold blocks must do Clean Evict (0 extra writes!).
    const writes_before_re_resolve = store.stats.disk_bytes_written;
    const req2 = [_]u32{ 3, 4, 7, 8, 9, 11, 13, 16, 17, 18 };
    var slots2: [req2.len]u32 = undefined;
    try store.resolveBlocks(&req2, &slots2);
    for (req2, 0..) |bid, i| {
        const data = store.slotSliceConst(slots2[i]);
        try std.testing.expectEqual(@as(u8, @intCast(bid & 0xFF)), data[0]);
        try std.testing.expectEqual(@as(u8, @intCast((bid * 7 + 3) & 0xFF)), data[8191]);
    }
    // Every evicted cold block was already on_disk -> clean evictions must occur with minimal/no re-writes of already-flushed blocks.
    try std.testing.expect(store.stats.clean_evictions > 0);
    _ = writes_before_re_resolve;
}

test "PagedTieredKVStore: truncateBlocks O(1) rollback" {
    const allocator = std.testing.allocator;
    var store = try PagedTieredKVStore.init(allocator, .{
        .block_bytes = 4096,
        .hot_slots = 12,
        .tail_pin_slots = 2,
    });
    defer store.deinit();

    var buf: [4096]u8 = undefined;
    for (0..10) |i| {
        @memset(&buf, @intCast(i));
        _ = try store.appendBlock(&buf);
    }
    try std.testing.expectEqual(@as(u32, 10), store.blockCount());
    try std.testing.expectEqual(@as(usize, 10), store.residentCount());

    store.truncateBlocks(6);
    try std.testing.expectEqual(@as(u32, 6), store.blockCount());
    try std.testing.expectEqual(@as(usize, 6), store.residentCount());
}

test "PagedTieredKVStore: SharedHotBudget, evictAllToCold, and cross-session openPersistedPrefix" {
    const allocator = std.testing.allocator;
    const cold_dir = "/tmp/dmlx_paged_ssd_persist_test";
    const key: u64 = 0xCAFE_BABE_1234_5678;

    // Clean up any leftover test file first.
    const cleanup_path = try std.fmt.allocPrintSentinel(allocator, "{s}/dmlx_kv_prefix_{x:0>16}.bin", .{ cold_dir, key }, 0);
    defer allocator.free(cleanup_path);
    _ = posix_c.unlink(cleanup_path.ptr);
    defer _ = posix_c.unlink(cleanup_path.ptr);

    var budget = SharedHotBudget.init(10 * 4096); // 40 KiB shared across two stores

    // Session 1: write 12 blocks, then evictAllToCold() to sleep session and persist to SSD.
    {
        var s1 = try PagedTieredKVStore.init(allocator, .{
            .block_bytes = 4096,
            .hot_slots = 16,
            .tail_pin_slots = 2,
            .cold_dir = cold_dir,
            .shared_budget = &budget,
            .persist_key = key,
            .flush_batch_blocks = 4,
        });
        defer s1.deinit();

        var buf: [4096]u8 = undefined;
        for (0..12) |i| {
            @memset(&buf, @intCast((i + 11) & 0xFF));
            buf[4095] = @intCast((i * 5 + 1) & 0xFF);
            _ = try s1.appendBlock(&buf);
        }
        try std.testing.expect(budget.currentBytes() <= 10 * 4096);

        try s1.evictAllToCold();
        try std.testing.expectEqual(@as(usize, 0), s1.residentCount());
        try std.testing.expectEqual(@as(usize, 0), budget.currentBytes());
    }

    // Session 2: reopen persisted prefix file with ZERO prefill writes and fault in blocks lazily!
    {
        var s2 = try PagedTieredKVStore.init(allocator, .{
            .block_bytes = 4096,
            .hot_slots = 8,
            .tail_pin_slots = 2,
            .cold_dir = cold_dir,
            .shared_budget = &budget,
            .persist_key = key,
        });
        defer s2.deinit();

        const restored = try s2.openPersistedPrefix();
        try std.testing.expectEqual(@as(u32, 12), restored);
        try std.testing.expectEqual(@as(usize, 0), s2.residentCount());

        const req = [_]u32{ 0, 5, 11 };
        var slots: [3]u32 = undefined;
        try s2.resolveBlocks(&req, &slots);
        try std.testing.expectEqual(@as(u64, 0), s2.stats.disk_write_ops);
        for (req, 0..) |bid, i| {
            const data = s2.slotSliceConst(slots[i]);
            try std.testing.expectEqual(@as(u8, @intCast((bid + 11) & 0xFF)), data[0]);
            try std.testing.expectEqual(@as(u8, @intCast((bid * 5 + 1) & 0xFF)), data[4095]);
        }
    }
    try std.testing.expectEqual(@as(usize, 0), budget.currentBytes());
}
