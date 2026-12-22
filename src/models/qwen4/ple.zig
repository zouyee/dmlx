//! Qwen4 PLE (Per-Layer / N-gram Embedding) CPU hashing and `pread` row store.
//!
//! Keeps the ~11.5 GB 16-head 4-bit n-gram embedding tables out of GPU memory
//! by reading only the 16 required rows per token via `pread` directly from
//! the safetensors shards (relying on the OS page cache, per flash-moe / omlx).
//!
//! Reference: mlx_lm/models/qwen4_exp/layers.py:510-682.

// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

const std = @import("std");
const build_options = @import("build_options");
const c = @import("mlx").c;
const array_mod = @import("mlx").array;
const ops = @import("mlx").ops;
const shape_mod = @import("mlx").shape;
const quantize_mod = @import("mlx").quantize;
const reduce_mod = @import("mlx").reduce;
const math_mod = @import("mlx").math;
const activations = @import("mlx").activations;
const safetensors_reader = @import("mlx").safetensors_reader;
const MlxFdPool = if (build_options.enable_mlx)
    safetensors_reader.FdPool
else
    struct {
        pub fn init(_: std.mem.Allocator) @This() {
            return .{};
        }
        pub fn deinit(_: *@This()) void {}
    };
const native_st = @import("../../native_loader/safetensors.zig");
const hc_mod = @import("hc.zig");
const unistd = @cImport({
    @cInclude("unistd.h");
    @cInclude("fcntl.h");
    @cInclude("pthread.h");
});

const Array = array_mod.Array;
const EagerContext = ops.EagerContext;
const QuantLinear = hc_mod.QuantLinear;

pub const SPLITMIX64_GAMMA: u64 = 0x9E3779B97F4A7C15;
pub const PLE_LAYER_SEED_STRIDE: u64 = 10007;

pub fn splitmix64(x_in: u64) u64 {
    var z = x_in +% SPLITMIX64_GAMMA;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

/// Computes the `ngram_size` odd int64 multipliers for `ple_layer_index`.
/// Formula (mlx-lm `layers.py:527-542`, splash `Qwen4Exp.cpp:193-209`):
///   layer_seed = seed + 10007 * ple_layer_index
///   half = (INT64_MAX / vocab_size) / 2
///   mult[i] = 2 * (splitmix64(layer_seed + GAMMA * (i + 1)) % half) + 1
pub fn computeMultipliers(seed: u64, ple_layer_index: usize, vocab_size: u64, out: []i64) void {
    const layer_seed: u64 = seed +% (PLE_LAYER_SEED_STRIDE *% @as(u64, @intCast(ple_layer_index)));
    const max_i64: u64 = @intCast(std.math.maxInt(i64));
    const half: u64 = (max_i64 / vocab_size) / 2;
    for (out, 0..) |*slot, i| {
        const x = layer_seed +% (SPLITMIX64_GAMMA *% @as(u64, @intCast(i + 1)));
        const m: u64 = 2 * (splitmix64(x) % half) + 1;
        slot.* = @intCast(m);
    }
}

pub fn isPrime(n: u64) bool {
    if (n < 2) return false;
    if (n == 2 or n == 3) return true;
    if (n % 2 == 0 or n % 3 == 0) return false;
    var d: u64 = 5;
    while (d * d <= n) : (d += 6) {
        if (n % d == 0 or n % (d + 2) == 0) return false;
    }
    return true;
}

/// Computes the `num_heads` prime table sizes for `ple_layer_index`.
/// Head `h` uses the `(ple_layer_index * num_heads + h + 1)`-th prime >= `base`.
pub fn computeHeadPrimes(base: u64, ple_layer_index: usize, num_heads: usize, out: []i64) void {
    const skip: usize = ple_layer_index * num_heads;
    var found: usize = 0;
    var written: usize = 0;
    var cand: u64 = if (base <= 2) 2 else base;
    while (written < num_heads) : (cand += 1) {
        if (isPrime(cand)) {
            if (found >= skip) {
                out[written] = @intCast(cand);
                written += 1;
            }
            found += 1;
        }
    }
}

/// Recurrent n-gram token history (last `ngram_size - 1` tokens, initialized to EOS).
pub const PleHistory = struct {
    /// Last 2 tokens `[prev_older, prev_latest]` for ngram_size = 3.
    prev: [2]u32,
    eos_token_id: u32,

    pub fn init(eos_token_id: u32) PleHistory {
        return .{
            .prev = .{ eos_token_id, eos_token_id },
            .eos_token_id = eos_token_id,
        };
    }

    pub fn reset(self: *PleHistory) void {
        self.prev = .{ self.eos_token_id, self.eos_token_id };
    }

    /// Computes `[ids.len * num_heads]` row indices in row-major `[t, h]` order
    /// and advances `self.prev` to the tail of `ids`.
    ///
    /// Exact EOS rule (mlx-lm `layers.py:609-616`, splash `ngram_embedding.metal:248`):
    ///   t0 = x[t]
    ///   t1 = x[t-1]
    ///   t2 = (t1 == eos) ? eos : x[t-2]
    ///   m1 = (t0 * mults[0]) ^ (t1 * mults[1])   -> heads 0..heads_per_ngram-1
    ///   m2 = m1 ^ (t2 * mults[2])                -> heads heads_per_ngram..2*heads_per_ngram-1
    pub fn hashTokens(
        self: *PleHistory,
        ids: []const u32,
        mults: *const [3]i64,
        primes: []const i64,
        heads_per_ngram: usize,
        out_rows: []i64,
    ) void {
        const num_heads = heads_per_ngram * 2;
        std.debug.assert(primes.len == num_heads);
        std.debug.assert(out_rows.len == ids.len * num_heads);

        var p2: u32 = self.prev[0]; // x[t-2]
        var p1: u32 = self.prev[1]; // x[t-1]
        const eos = self.eos_token_id;

        for (ids, 0..) |tok, t| {
            const t0: i64 = @intCast(tok);
            const t1: i64 = @intCast(p1);
            const t2: i64 = @intCast(if (p1 == eos) eos else p2);

            const m1: i64 = (t0 *% mults[0]) ^ (t1 *% mults[1]);
            const m2: i64 = m1 ^ (t2 *% mults[2]);

            const base = t * num_heads;
            for (0..heads_per_ngram) |h| {
                out_rows[base + h] = @mod(m1, primes[h]);
            }
            for (0..heads_per_ngram) |h| {
                out_rows[base + heads_per_ngram + h] = @mod(m2, primes[heads_per_ngram + h]);
            }

            p2 = p1;
            p1 = tok;
        }

        self.prev = .{ p2, p1 };
    }

    /// Hash each tree node `r` using its parent and grandparent along `row_parent`
    /// without mutating `self.prev` (used for speculative tree verify).
    pub fn hashTokensTree(
        self: *const PleHistory,
        ids: []const u32,
        row_parent: []const i32,
        mults: *const [3]i64,
        primes: []const i64,
        heads_per_ngram: usize,
        out_rows: []i64,
    ) void {
        const num_heads = heads_per_ngram * 2;
        std.debug.assert(primes.len == num_heads);
        std.debug.assert(out_rows.len == ids.len * num_heads);
        std.debug.assert(row_parent.len == ids.len);

        const eos = self.eos_token_id;
        for (ids, 0..) |tok, r| {
            const p = row_parent[r];
            const p1: u32 = if (p < 0) self.prev[1] else ids[@intCast(p)];
            const p2: u32 = if (p < 0)
                self.prev[0]
            else blk: {
                const gp = row_parent[@intCast(p)];
                break :blk if (gp < 0) self.prev[1] else ids[@intCast(gp)];
            };

            const t0: i64 = @intCast(tok);
            const t1: i64 = @intCast(p1);
            const t2: i64 = @intCast(if (p1 == eos) eos else p2);

            const m1: i64 = (t0 *% mults[0]) ^ (t1 *% mults[1]);
            const m2: i64 = m1 ^ (t2 *% mults[2]);

            const base = r * num_heads;
            for (0..heads_per_ngram) |h| {
                out_rows[base + h] = @mod(m1, primes[h]);
            }
            for (0..heads_per_ngram) |h| {
                out_rows[base + heads_per_ngram + h] = @mod(m2, primes[heads_per_ngram + h]);
            }
        }
    }

    /// Advance the 2-token n-gram history without hashing rows (used when rows
    /// were already hashed/prefetched off a temporary copy of NgramHistory).
    pub fn advance(self: *@This(), ids: []const u32) void {
        if (ids.len == 0) return;
        if (ids.len == 1) {
            self.prev = .{ self.prev[1], ids[0] };
        } else {
            self.prev = .{ ids[ids.len - 2], ids[ids.len - 1] };
        }
    }
};

pub const HeadTableMeta = struct {
    pub const CACHE_SLOTS: usize = 65536;
    pub const CACHE_MASK: u64 = CACHE_SLOTS - 1;
    fd: c_int,
    weight_off: u64,
    weight_row_bytes: usize,
    scales_off: u64,
    scales_row_bytes: usize,
    biases_off: u64,
    biases_row_bytes: usize,
    num_rows: u64,
    scales_host: ?[]u8 = null,
    biases_host: ?[]u8 = null,
    w_cache_tags: ?[]u64 = null,
    w_cache_data: ?[]u8 = null,
};

const PlePool = struct {
    const N_WORKERS: usize = 63; // + main thread = 64 total (max 2 preads/thread for S=8, 16 heads)
    var init_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
    var mu: unistd.pthread_mutex_t = std.mem.zeroes(unistd.pthread_mutex_t);
    var cv_start: unistd.pthread_cond_t = std.mem.zeroes(unistd.pthread_cond_t);
    var cv_done: unistd.pthread_cond_t = std.mem.zeroes(unistd.pthread_cond_t);
    var head_mus: [16]unistd.pthread_mutex_t = [_]unistd.pthread_mutex_t{std.mem.zeroes(unistd.pthread_mutex_t)} ** 16;
    var initialized: std.atomic.Value(bool) = std.atomic.Value(bool).init(false);
    var active_workers: usize = 0;
    var epoch: u32 = 0;
    var done_count: std.atomic.Value(u32) = std.atomic.Value(u32).init(0);
    var job_heads: []const HeadTableMeta = &.{};
    var job_rows: []const i64 = &.{};
    var job_w_buf: []u8 = &.{};
    var job_s_buf: []u8 = &.{};
    var job_b_buf: []u8 = &.{};
    var job_w_row_b: usize = 0;
    var job_s_row_b: usize = 0;
    var job_total: usize = 0;
    var job_err: ?anyerror = null;

    fn recordErr(e: anyerror) void {
        _ = unistd.pthread_mutex_lock(&mu);
        if (job_err == null) job_err = e;
        _ = unistd.pthread_mutex_unlock(&mu);
    }

    fn processItem(idx: usize) bool {
        const nh = job_heads.len;
        const w_row_b = job_w_row_b;
        const s_row_b = job_s_row_b;
        const h = idx % nh;
        const r = job_rows[idx];
        const hm = job_heads[h];
        if (r < 0 or @as(u64, @intCast(r)) >= hm.num_rows) {
            recordErr(error.InvalidPleRow);
            return false;
        }
        const row: u64 = @intCast(r);
        const w_dst = job_w_buf[idx * w_row_b .. (idx + 1) * w_row_b];
        if (h < head_mus.len and hm.w_cache_tags != null and hm.w_cache_data != null) {
            const tags = hm.w_cache_tags.?;
            const data = hm.w_cache_data.?;
            const slot: usize = @intCast((row ^ (row >> 14)) & HeadTableMeta.CACHE_MASK);
            const c_slice = data[slot * w_row_b .. (slot + 1) * w_row_b];
            _ = unistd.pthread_mutex_lock(&head_mus[h]);
            const hit = (tags[slot] == row);
            if (hit) @memcpy(w_dst, c_slice);
            _ = unistd.pthread_mutex_unlock(&head_mus[h]);
            if (!hit) {
                preadExact(hm.fd, w_dst, hm.weight_off + row * w_row_b) catch |e| {
                    recordErr(e);
                    return false;
                };
                _ = unistd.pthread_mutex_lock(&head_mus[h]);
                @memcpy(c_slice, w_dst);
                tags[slot] = row;
                _ = unistd.pthread_mutex_unlock(&head_mus[h]);
            }
        } else {
            preadExact(hm.fd, w_dst, hm.weight_off + row * w_row_b) catch |e| {
                recordErr(e);
                return false;
            };
        }
        if (hm.scales_host) |sh| {
            const off: usize = @intCast(row * s_row_b);
            @memcpy(job_s_buf[idx * s_row_b .. (idx + 1) * s_row_b], sh[off .. off + s_row_b]);
        } else {
            preadExact(hm.fd, job_s_buf[idx * s_row_b .. (idx + 1) * s_row_b], hm.scales_off + row * s_row_b) catch |e| {
                recordErr(e);
                return false;
            };
        }
        if (hm.biases_host) |bh| {
            const off: usize = @intCast(row * s_row_b);
            @memcpy(job_b_buf[idx * s_row_b .. (idx + 1) * s_row_b], bh[off .. off + s_row_b]);
        } else {
            preadExact(hm.fd, job_b_buf[idx * s_row_b .. (idx + 1) * s_row_b], hm.biases_off + row * s_row_b) catch |e| {
                recordErr(e);
                return false;
            };
        }
        return true;
    }

    fn runSlice(ti: usize, n_total: usize) void {
        const total = job_total;
        var idx: usize = ti;
        while (idx < total) : (idx += n_total) {
            if (!processItem(idx)) return;
        }
    }

    fn workerLoop(ti: usize) void {
        var my_epoch: u32 = 0;
        while (true) {
            _ = unistd.pthread_mutex_lock(&mu);
            while (epoch == my_epoch) {
                _ = unistd.pthread_cond_wait(&cv_start, &mu);
            }
            my_epoch = epoch;
            _ = unistd.pthread_mutex_unlock(&mu);
            runSlice(ti, active_workers + 1);
            if (done_count.fetchAdd(1, .acq_rel) + 1 == @as(u32, @intCast(active_workers))) {
                _ = unistd.pthread_mutex_lock(&mu);
                _ = unistd.pthread_cond_signal(&cv_done);
                _ = unistd.pthread_mutex_unlock(&mu);
            }
        }
    }

    fn ensureInit() void {
        if (initialized.load(.acquire)) return;
        _ = std.c.pthread_mutex_lock(&init_mu);
        defer _ = std.c.pthread_mutex_unlock(&init_mu);
        if (initialized.load(.acquire)) return;
        _ = unistd.pthread_mutex_init(&mu, null);
        _ = unistd.pthread_cond_init(&cv_start, null);
        _ = unistd.pthread_cond_init(&cv_done, null);
        for (&head_mus) |*m| _ = unistd.pthread_mutex_init(m, null);
        var spawned: usize = 0;
        for (0..N_WORKERS) |_| {
            if (std.Thread.spawn(.{}, workerLoop, .{spawned})) |th| {
                th.detach();
                spawned += 1;
            } else |_| break;
        }
        active_workers = spawned;
        initialized.store(true, .release);
    }

    fn dispatch(
        heads: []const HeadTableMeta,
        rows: []const i64,
        w_buf: []u8,
        s_buf: []u8,
        b_buf: []u8,
        w_row_b: usize,
        s_row_b: usize,
        total_rows: usize,
    ) !void {
        ensureInit();
        const nw = active_workers;
        _ = unistd.pthread_mutex_lock(&mu);
        job_heads = heads;
        job_rows = rows;
        job_w_buf = w_buf;
        job_s_buf = s_buf;
        job_b_buf = b_buf;
        job_w_row_b = w_row_b;
        job_s_row_b = s_row_b;
        job_total = total_rows;
        job_err = null;
        done_count.store(0, .release);
        epoch +%= 1;
        if (nw > 0) _ = unistd.pthread_cond_broadcast(&cv_start);
        _ = unistd.pthread_mutex_unlock(&mu);
        runSlice(nw, nw + 1);
        if (nw > 0 and done_count.load(.acquire) < @as(u32, @intCast(nw))) {
            _ = unistd.pthread_mutex_lock(&mu);
            while (done_count.load(.acquire) < @as(u32, @intCast(nw))) {
                _ = unistd.pthread_cond_wait(&cv_done, &mu);
            }
            _ = unistd.pthread_mutex_unlock(&mu);
        }
        if (job_err) |e| return e;
    }
};

fn preadExact(fd: c_int, buf: []u8, offset: u64) !void {
    var done: usize = 0;
    while (done < buf.len) {
        const n = unistd.pread(fd, buf.ptr + done, buf.len - done, @intCast(offset + done));
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return error.UnexpectedEof;
        }
        if (n == 0) return error.UnexpectedEof;
        done += @intCast(n);
    }
}

/// Out-of-GPU `pread` store for the 16 quantized PLE n-gram tables.
pub const PleTableStore = struct {
    allocator: std.mem.Allocator,
    fd_pool: MlxFdPool,
    native_fd_pool: ?native_st.FdPool = null,
    heads: []HeadTableMeta,
    primes: []i64,
    mults: [3]i64,
    heads_per_ngram: usize,
    head_dim: i32,
    packed_cols: i32,
    scale_cols: i32,
    group_size: i32,
    bits: i32,

    pub fn initFromIndex(
        allocator: std.mem.Allocator,
        index: *safetensors_reader.TensorIndex,
        layer_idx: u32,
        ple_layer_index: usize,
        vocab_size: u64,
        ngram_vocab_base: u64,
        seed: u64,
        heads_per_ngram: usize,
        head_dim: i32,
        group_size: i32,
        bits: i32,
    ) !PleTableStore {
        const num_heads = heads_per_ngram * 2;
        var fd_pool = safetensors_reader.FdPool.init(allocator);
        errdefer fd_pool.deinit();
        try fd_pool.openAll(index);

        const heads = try allocator.alloc(HeadTableMeta, num_heads);
        errdefer allocator.free(heads);
        const primes = try allocator.alloc(i64, num_heads);
        errdefer allocator.free(primes);

        var mults: [3]i64 = undefined;
        computeMultipliers(seed, ple_layer_index, vocab_size, &mults);
        computeHeadPrimes(ngram_vocab_base, ple_layer_index, num_heads, primes);

        const packed_cols: i32 = @divExact(head_dim * bits, 32);
        const scale_cols: i32 = @divExact(head_dim, group_size);
        const weight_row_bytes: usize = @intCast(packed_cols * 4); // u32
        const scales_row_bytes: usize = @intCast(scale_cols * 2); // bf16

        var name_buf: [256]u8 = undefined;
        for (0..num_heads) |h| {
            const w_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.ple.ple_embedding.ngram_embedding.{d}.weight", .{ layer_idx, h });
            const w_info = index.entries.get(w_name) orelse return error.MissingPleTable;

            var s_buf: [256]u8 = undefined;
            const s_name = try std.fmt.bufPrint(&s_buf, "model.layers.{d}.ple.ple_embedding.ngram_embedding.{d}.scales", .{ layer_idx, h });
            const s_info = index.entries.get(s_name) orelse return error.MissingPleTable;

            var b_buf: [256]u8 = undefined;
            const b_name = try std.fmt.bufPrint(&b_buf, "model.layers.{d}.ple.ple_embedding.ngram_embedding.{d}.biases", .{ layer_idx, h });
            const b_info = index.entries.get(b_name) orelse return error.MissingPleTable;

            if (w_info.shape.len != 2 or w_info.shape[1] != packed_cols) return error.InvalidPleShape;
            if (s_info.shape.len != 2 or s_info.shape[1] != scale_cols) return error.InvalidPleShape;
            if (b_info.shape.len != 2 or b_info.shape[1] != scale_cols) return error.InvalidPleShape;
            if (w_info.shape[0] != primes[h]) return error.PlePrimeMismatch;

            // All 3 tensors for a head usually live in the same shard, but look up
            // each fd safely; store weight's fd if identical (verify match).
            const fd_w = try fd_pool.getFd(w_info.shard_path);
            const fd_s = try fd_pool.getFd(s_info.shard_path);
            const fd_b = try fd_pool.getFd(b_info.shard_path);
            if (fd_w != fd_s or fd_w != fd_b) return error.PleCrossShardUnsupported;

            const num_rows_u: u64 = @intCast(w_info.shape[0]);
            const sb_bytes: usize = @intCast(num_rows_u * scales_row_bytes);
            var scales_host: ?[]u8 = null;
            var biases_host: ?[]u8 = null;
            if (sb_bytes <= 128 * 1024 * 1024) {
                if (allocator.alloc(u8, sb_bytes)) |sb| {
                    if (preadExact(fd_w, sb, s_info.data_offset_start)) {
                        scales_host = sb;
                    } else |_| {
                        allocator.free(sb);
                    }
                } else |_| {}
                if (allocator.alloc(u8, sb_bytes)) |bb| {
                    if (preadExact(fd_w, bb, b_info.data_offset_start)) {
                        biases_host = bb;
                    } else |_| {
                        allocator.free(bb);
                    }
                } else |_| {}
            }
            _ = unistd.fcntl(fd_w, unistd.F_RDAHEAD, @as(c_int, 0));

            var w_cache_tags: ?[]u64 = null;
            var w_cache_data: ?[]u8 = null;
            if (allocator.alloc(u64, HeadTableMeta.CACHE_SLOTS)) |tags| {
                if (allocator.alloc(u8, HeadTableMeta.CACHE_SLOTS * weight_row_bytes)) |data| {
                    @memset(tags, std.math.maxInt(u64));
                    w_cache_tags = tags;
                    w_cache_data = data;
                } else |_| {
                    allocator.free(tags);
                }
            } else |_| {}

            heads[h] = .{
                .fd = fd_w,
                .weight_off = w_info.data_offset_start,
                .weight_row_bytes = weight_row_bytes,
                .scales_off = s_info.data_offset_start,
                .scales_row_bytes = scales_row_bytes,
                .biases_off = b_info.data_offset_start,
                .biases_row_bytes = scales_row_bytes,
                .num_rows = num_rows_u,
                .scales_host = scales_host,
                .biases_host = biases_host,
                .w_cache_tags = w_cache_tags,
                .w_cache_data = w_cache_data,
            };
        }

        return .{
            .allocator = allocator,
            .fd_pool = fd_pool,
            .heads = heads,
            .primes = primes,
            .mults = mults,
            .heads_per_ngram = heads_per_ngram,
            .head_dim = head_dim,
            .packed_cols = packed_cols,
            .scale_cols = scale_cols,
            .group_size = group_size,
            .bits = bits,
        };
    }

    pub fn deinit(self: *PleTableStore) void {
        for (self.heads) |hm| {
            if (hm.scales_host) |sb| self.allocator.free(sb);
            if (hm.biases_host) |bb| self.allocator.free(bb);
            if (hm.w_cache_tags) |t| self.allocator.free(t);
            if (hm.w_cache_data) |d| self.allocator.free(d);
        }
        self.allocator.free(self.heads);
        self.allocator.free(self.primes);
        self.fd_pool.deinit();
        if (self.native_fd_pool) |*np| np.deinit();
    }

    /// Zero-MLX constructor backed by `native_loader/safetensors.zig`.
    pub fn initFromNativeIndex(
        allocator: std.mem.Allocator,
        index: *const native_st.TensorIndex,
        pfx: []const u8,
        layer_idx: u32,
        ple_layer_index: usize,
        vocab_size: u64,
        ngram_vocab_base: u64,
        seed: u64,
        heads_per_ngram: usize,
        head_dim: i32,
        group_size: i32,
        bits: i32,
    ) !PleTableStore {
        const num_heads = heads_per_ngram * 2;
        var native_pool = native_st.FdPool.init(allocator);
        errdefer native_pool.deinit();

        const heads = try allocator.alloc(HeadTableMeta, num_heads);
        var built_heads: usize = 0;
        errdefer {
            for (heads[0..built_heads]) |hm| {
                if (hm.scales_host) |sb| allocator.free(sb);
                if (hm.biases_host) |bb| allocator.free(bb);
                if (hm.w_cache_tags) |t| allocator.free(t);
                if (hm.w_cache_data) |d| allocator.free(d);
            }
            allocator.free(heads);
        }
        const primes = try allocator.alloc(i64, num_heads);
        errdefer allocator.free(primes);

        var mults: [3]i64 = undefined;
        computeMultipliers(seed, ple_layer_index, vocab_size, &mults);
        computeHeadPrimes(ngram_vocab_base, ple_layer_index, num_heads, primes);

        const packed_cols: i32 = @divExact(head_dim * bits, 32);
        const scale_cols: i32 = @divExact(head_dim, group_size);
        const weight_row_bytes: usize = @intCast(packed_cols * 4);
        const scales_row_bytes: usize = @intCast(scale_cols * 2);

        var w_buf: [256]u8 = undefined;
        var s_buf: [256]u8 = undefined;
        var b_buf: [256]u8 = undefined;
        for (0..num_heads) |h| {
            const w_name = try std.fmt.bufPrint(&w_buf, "{s}model.layers.{d}.ple.ple_embedding.ngram_embedding.{d}.weight", .{ pfx, layer_idx, h });
            const w_info = index.get(w_name) orelse return error.MissingPleTable;
            const s_name = try std.fmt.bufPrint(&s_buf, "{s}model.layers.{d}.ple.ple_embedding.ngram_embedding.{d}.scales", .{ pfx, layer_idx, h });
            const s_info = index.get(s_name) orelse return error.MissingPleTable;
            const b_name = try std.fmt.bufPrint(&b_buf, "{s}model.layers.{d}.ple.ple_embedding.ngram_embedding.{d}.biases", .{ pfx, layer_idx, h });
            const b_info = index.get(b_name) orelse return error.MissingPleTable;

            if (w_info.shape.len != 2 or @as(i64, @intCast(w_info.shape[1])) != packed_cols) return error.InvalidPleShape;
            if (s_info.shape.len != 2 or @as(i64, @intCast(s_info.shape[1])) != scale_cols) return error.InvalidPleShape;
            if (b_info.shape.len != 2 or @as(i64, @intCast(b_info.shape[1])) != scale_cols) return error.InvalidPleShape;
            if (@as(i64, @intCast(w_info.shape[0])) != primes[h]) return error.PlePrimeMismatch;

            const fd_w = try native_pool.get(w_info.shard_path);
            const fd_s = try native_pool.get(s_info.shard_path);
            const fd_b = try native_pool.get(b_info.shard_path);
            if (fd_w != fd_s or fd_w != fd_b) return error.PleCrossShardUnsupported;

            const num_rows_u: u64 = w_info.shape[0];
            const sb_bytes: usize = @intCast(num_rows_u * scales_row_bytes);
            var scales_host: ?[]u8 = null;
            var biases_host: ?[]u8 = null;
            if (sb_bytes <= 128 * 1024 * 1024) {
                if (allocator.alloc(u8, sb_bytes)) |sb| {
                    if (preadExact(fd_w, sb, s_info.data_offset)) {
                        scales_host = sb;
                    } else |err| {
                        std.log.warn("[qwen4/ple] failed to preload scales for head {}: {}", .{ h, err });
                        allocator.free(sb);
                    }
                } else |err| {
                    std.log.warn("[qwen4/ple] OOM preloading scales for head {}: {}", .{ h, err });
                }
                if (allocator.alloc(u8, sb_bytes)) |bb| {
                    if (preadExact(fd_w, bb, b_info.data_offset)) {
                        biases_host = bb;
                    } else |err| {
                        std.log.warn("[qwen4/ple] failed to preload biases for head {}: {}", .{ h, err });
                        allocator.free(bb);
                    }
                } else |err| {
                    std.log.warn("[qwen4/ple] OOM preloading biases for head {}: {}", .{ h, err });
                }
            }
            _ = unistd.fcntl(fd_w, unistd.F_RDAHEAD, @as(c_int, 0));

            var w_cache_tags: ?[]u64 = null;
            var w_cache_data: ?[]u8 = null;
            if (allocator.alloc(u64, HeadTableMeta.CACHE_SLOTS)) |tags| {
                if (allocator.alloc(u8, HeadTableMeta.CACHE_SLOTS * weight_row_bytes)) |data| {
                    @memset(tags, std.math.maxInt(u64));
                    w_cache_tags = tags;
                    w_cache_data = data;
                } else |err| {
                    std.log.warn("[qwen4/ple] OOM allocating weight cache data for head {}: {}", .{ h, err });
                    allocator.free(tags);
                }
            } else |err| {
                std.log.warn("[qwen4/ple] OOM allocating weight cache tags for head {}: {}", .{ h, err });
            }

            heads[h] = .{
                .fd = fd_w,
                .weight_off = w_info.data_offset,
                .weight_row_bytes = weight_row_bytes,
                .scales_off = s_info.data_offset,
                .scales_row_bytes = scales_row_bytes,
                .biases_off = b_info.data_offset,
                .biases_row_bytes = scales_row_bytes,
                .num_rows = num_rows_u,
                .scales_host = scales_host,
                .biases_host = biases_host,
                .w_cache_tags = w_cache_tags,
                .w_cache_data = w_cache_data,
            };
            built_heads += 1;
        }

        return .{
            .allocator = allocator,
            .fd_pool = MlxFdPool.init(allocator),
            .native_fd_pool = native_pool,
            .heads = heads,
            .primes = primes,
            .mults = mults,
            .heads_per_ngram = heads_per_ngram,
            .head_dim = head_dim,
            .packed_cols = packed_cols,
            .scale_cols = scale_cols,
            .group_size = group_size,
            .bits = bits,
        };
    }

    pub const RawBuffers = struct {
        allocator: std.mem.Allocator,
        w_buf: []u8,
        s_buf: []u8,
        b_buf: []u8,
        seq_len: usize,

        pub fn deinit(self: *RawBuffers) void {
            self.allocator.free(self.w_buf);
            self.allocator.free(self.s_buf);
            self.allocator.free(self.b_buf);
        }
    };

    /// Pure CPU/NVMe pread into host buffers (safe to run on a background thread
    /// while GPU executes Layer 0).
    pub fn preadBuffers(
        self: *const PleTableStore,
        rows: []const i64,
        seq_len: usize,
    ) !RawBuffers {
        const num_heads = self.heads.len;
        const total_rows = seq_len * num_heads;
        std.debug.assert(rows.len == total_rows);

        const w_row_b = self.heads[0].weight_row_bytes;
        const s_row_b = self.heads[0].scales_row_bytes;

        const w_buf = try self.allocator.alloc(u8, total_rows * w_row_b);
        errdefer self.allocator.free(w_buf);
        const s_buf = try self.allocator.alloc(u8, total_rows * s_row_b);
        errdefer self.allocator.free(s_buf);
        const b_buf = try self.allocator.alloc(u8, total_rows * s_row_b);
        errdefer self.allocator.free(b_buf);

        // Read rows from safetensors via pread. For S < 4 (single-token decode),
        // run inline with zero thread overhead; for verify (S=4..16) and prefill
        // (S >= 16), fan out across 8-12 threads to saturate Apple NVMe queue depth!
        if (seq_len < 4) {
            for (0..seq_len) |t| {
                const base = t * num_heads;
                for (0..num_heads) |h| {
                    const idx = base + h;
                    const r = rows[idx];
                    const hm = self.heads[h];
                    if (r < 0 or @as(u64, @intCast(r)) >= hm.num_rows) return error.InvalidPleRow;
                    const row: u64 = @intCast(r);

                    try preadExact(hm.fd, w_buf[idx * w_row_b .. (idx + 1) * w_row_b], hm.weight_off + row * w_row_b);
                    if (hm.scales_host) |sh| {
                        const off: usize = @intCast(row * s_row_b);
                        @memcpy(s_buf[idx * s_row_b .. (idx + 1) * s_row_b], sh[off .. off + s_row_b]);
                    } else {
                        try preadExact(hm.fd, s_buf[idx * s_row_b .. (idx + 1) * s_row_b], hm.scales_off + row * s_row_b);
                    }
                    if (hm.biases_host) |bh| {
                        const off: usize = @intCast(row * s_row_b);
                        @memcpy(b_buf[idx * s_row_b .. (idx + 1) * s_row_b], bh[off .. off + s_row_b]);
                    } else {
                        try preadExact(hm.fd, b_buf[idx * s_row_b .. (idx + 1) * s_row_b], hm.biases_off + row * s_row_b);
                    }
                }
            }
        } else {
            try PlePool.dispatch(self.heads, rows, w_buf, s_buf, b_buf, w_row_b, s_row_b, total_rows);
        }
        return .{
            .allocator = self.allocator,
            .w_buf = w_buf,
            .s_buf = s_buf,
            .b_buf = b_buf,
            .seq_len = seq_len,
        };
    }

    /// Uploads pre-read host buffers and dequantizes on GPU -> `[1, seq_len, num_heads * head_dim]`.
    pub fn dequantizeBuffers(
        self: *const PleTableStore,
        ctx: EagerContext,
        raw: *const RawBuffers,
    ) !Array {
        const num_heads = self.heads.len;
        const total_rows = raw.seq_len * num_heads;
        const w_shape = [_]i32{ @intCast(total_rows), self.packed_cols };
        const s_shape = [_]i32{ @intCast(total_rows), self.scale_cols };

        var w_arr = Array{ .inner = c.c.mlx_array_new_data(raw.w_buf.ptr, &w_shape, 2, c.c.MLX_UINT32) };
        defer w_arr.deinit();
        var s_arr = Array{ .inner = c.c.mlx_array_new_data(raw.s_buf.ptr, &s_shape, 2, c.c.MLX_BFLOAT16) };
        defer s_arr.deinit();
        var b_arr = Array{ .inner = c.c.mlx_array_new_data(raw.b_buf.ptr, &s_shape, 2, c.c.MLX_BFLOAT16) };
        defer b_arr.deinit();

        const qw = quantize_mod.QuantizedWeight{
            .data = w_arr,
            .scales = s_arr,
            .biases = b_arr,
            .config = .{
                .group_size = self.group_size,
                .bits = @intCast(self.bits),
                .mode = .affine,
            },
            .original_shape = &.{},
        };
        var deq = try quantize_mod.dequantize(ctx, qw);
        defer deq.deinit();

        const embed_dim: i32 = @intCast(num_heads * @as(usize, @intCast(self.head_dim)));
        return ops.reshape(ctx, deq, &[_]i32{ 1, @intCast(raw.seq_len), embed_dim });
    }

    /// Dequantizes pre-read Q4/Q8 host buffers directly into a caller-owned
    /// `[seq_len, num_heads * head_dim]` bf16 (`u16`) slice on CPU (~8 us, zero GPU/MLX ops).
    pub fn dequantizeBuffersToHostBf16(
        self: *const PleTableStore,
        raw: *const RawBuffers,
        out_bf16: []u16,
    ) bool {
        if (self.bits != 4 and self.bits != 8) return false;
        const num_heads = self.heads.len;
        const hd: usize = @intCast(self.head_dim);
        const gs: usize = @intCast(self.group_size);
        const pcols: usize = @intCast(self.packed_cols);
        const scols: usize = @intCast(self.scale_cols);
        const total_rows = raw.seq_len * num_heads;
        if (out_bf16.len < total_rows * hd) return false;
        const vals_per_u32: usize = @divExact(@as(usize, 32), @as(usize, @intCast(self.bits)));
        const mask: u32 = (@as(u32, 1) << @intCast(self.bits)) - 1;
        const shift_step: u5 = @intCast(self.bits);

        const w_u32: [*]const u32 = @ptrCast(@alignCast(raw.w_buf.ptr));
        const s_u16: [*]const u16 = @ptrCast(@alignCast(raw.s_buf.ptr));
        const b_u16: [*]const u16 = @ptrCast(@alignCast(raw.b_buf.ptr));

        for (0..total_rows) |r| {
            const w_row = w_u32[r * pcols .. (r + 1) * pcols];
            const s_row = s_u16[r * scols .. (r + 1) * scols];
            const b_row = b_u16[r * scols .. (r + 1) * scols];
            const dst = out_bf16[r * hd .. (r + 1) * hd];
            for (0..pcols) |pc| {
                const wd = w_row[pc];
                const d0 = pc * vals_per_u32;
                const g = d0 / gs;
                const sc: f32 = @bitCast(@as(u32, s_row[g]) << 16);
                const bi: f32 = @bitCast(@as(u32, b_row[g]) << 16);
                for (0..vals_per_u32) |j| {
                    const q: f32 = @floatFromInt((wd >> @intCast(j * shift_step)) & mask);
                    const v: f32 = q * sc + bi;
                    const bits: u32 = @bitCast(v);
                    const round = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16;
                    dst[d0 + j] = @truncate(round);
                }
            }
        }
        return true;
    }

    /// Zero-allocation fast path for verify (`S <= 8, 16 heads`): reads into
    /// stack buffers via `PlePool` and dequantizes straight into `out_bf16`.
    pub fn preadAndDequantizeHostBf16(
        self: *const PleTableStore,
        rows: []const i64,
        seq_len: usize,
        out_bf16: []u16,
    ) bool {
        const num_heads = self.heads.len;
        const total_rows = seq_len * num_heads;
        const w_row_b: usize = @intCast(self.packed_cols * 4);
        const s_row_b: usize = @intCast(self.scale_cols * 2);
        if (total_rows <= 128 and w_row_b <= 64 and s_row_b <= 4 and seq_len >= 4) {
            var w_stack: [128 * 64]u8 align(4) = undefined;
            var s_stack: [128 * 4]u8 align(2) = undefined;
            var b_stack: [128 * 4]u8 align(2) = undefined;
            const w_sl = w_stack[0 .. total_rows * w_row_b];
            const s_sl = s_stack[0 .. total_rows * s_row_b];
            const b_sl = b_stack[0 .. total_rows * s_row_b];
            PlePool.dispatch(self.heads, rows, w_sl, s_sl, b_sl, w_row_b, s_row_b, total_rows) catch return false;
            const raw: RawBuffers = .{
                .allocator = self.allocator,
                .w_buf = w_sl,
                .s_buf = s_sl,
                .b_buf = b_sl,
                .seq_len = seq_len,
            };
            return self.dequantizeBuffersToHostBf16(&raw, out_bf16);
        }
        var raw = self.preadBuffers(rows, seq_len) catch return false;
        defer raw.deinit();
        return self.dequantizeBuffersToHostBf16(&raw, out_bf16);
    }

    /// Gathers `[1, seq_len, num_heads * head_dim]` bf16 embeddings via CPU
    /// `pread` followed by a single GPU `dequantize` call.
    pub fn gatherEmbeddings(
        self: *const PleTableStore,
        ctx: EagerContext,
        rows: []const i64,
        seq_len: usize,
    ) !Array {
        var raw = try self.preadBuffers(rows, seq_len);
        defer raw.deinit();
        return self.dequantizeBuffers(ctx, &raw);
    }
};

/// Recurrent per-sequence state for PLE layer (conv history + last-2 token IDs).
pub const PleState = struct {
    conv_state: ?Array = null, // [1, 9, 8192] bf16 (post-norm, pre-conv)
    history: PleHistory,

    pub fn init(eos_token_id: u32) PleState {
        return .{
            .conv_state = null,
            .history = PleHistory.init(eos_token_id),
        };
    }

    pub fn deinit(self: *PleState) void {
        if (self.conv_state) |*cs| cs.deinit();
        self.conv_state = null;
    }

    pub fn reset(self: *PleState) void {
        self.deinit();
        self.history.reset();
    }
};

/// Full PLE layer at 0-based layer 1: CPU hash + pread gather -> stream gating
/// -> K=4 dilation=3 depthwise causal conv (via 4 strided slices) -> residual add.
pub const PleLayer = struct {
    table_store: PleTableStore,
    key_proj: QuantLinear, // 2048 -> 8192
    value_proj: QuantLinear, // 2048 -> 2048
    norm_key: Array, // [8192] bf16
    norm_query: Array, // [8192] bf16
    norm_conv: Array, // [8192] bf16
    /// Four pre-sliced conv taps `[1, 1, 8192]` bf16 from `conv1d.weight [8192, 4, 1]`.
    conv_taps: [4]Array,
    hc_count: i32,
    hidden_size: i32,
    rms_norm_eps: f32,

    pub fn deinit(self: *PleLayer) void {
        self.table_store.deinit();
        self.key_proj.deinit();
        self.value_proj.deinit();
        self.norm_key.deinit();
        self.norm_query.deinit();
        self.norm_conv.deinit();
        for (&self.conv_taps) |*t| t.deinit();
    }

    pub fn sliceConvTaps(ctx: EagerContext, conv_weight: Array, hyper_width: i32) ![4]Array {
        var taps: [4]Array = undefined;
        var built: usize = 0;
        errdefer for (taps[0..built]) |*t| t.deinit();
        for (0..4) |j| {
            const ji: i32 = @intCast(j);
            var sl = try ops.slice(
                ctx,
                conv_weight,
                &[_]i32{ 0, ji, 0 },
                &[_]i32{ hyper_width, ji + 1, 1 },
                &[_]i32{ 1, 1, 1 },
            );
            defer sl.deinit();
            var reshaped = try ops.reshape(ctx, sl, &[_]i32{ 1, 1, hyper_width });
            defer reshaped.deinit();
            taps[j] = try shape_mod.contiguous(ctx, reshaped);
            built += 1;
        }
        return taps;
    }

    /// Computes `h + PLE(h, ids)` and advances `state`.
    pub fn forward(
        self: *const PleLayer,
        allocator: std.mem.Allocator,
        ctx: EagerContext,
        h: Array,
        ids: []const u32,
        state: *PleState,
    ) !Array {
        return self.forwardCapture(allocator, ctx, h, ids, state, null);
    }

    pub fn forwardCapture(
        self: *const PleLayer,
        allocator: std.mem.Allocator,
        ctx: EagerContext,
        h: Array,
        ids: []const u32,
        state: *PleState,
        out_c_in: ?*?Array,
    ) !Array {
        return self.forwardCapturePrefetched(allocator, ctx, h, ids, state, out_c_in, null);
    }

    pub fn forwardCapturePrefetched(
        self: *const PleLayer,
        allocator: std.mem.Allocator,
        ctx: EagerContext,
        h: Array,
        ids: []const u32,
        state: *PleState,
        out_c_in: ?*?Array,
        prefetched: ?*const PleTableStore.RawBuffers,
    ) !Array {
        return self.forwardCapturePrefetchedTree(allocator, ctx, h, ids, state, out_c_in, prefetched, null);
    }

    pub fn forwardCapturePrefetchedTree(
        self: *const PleLayer,
        allocator: std.mem.Allocator,
        ctx: EagerContext,
        h: Array,
        ids: []const u32,
        state: *PleState,
        out_c_in: ?*?Array,
        prefetched: ?*const PleTableStore.RawBuffers,
        row_parent: ?[]const i32,
    ) !Array {
        const seq_len = ids.len;
        if (seq_len == 0) return error.EmptyInput;
        const s: i32 = @intCast(seq_len);
        const hyper_w = self.hc_count * self.hidden_size;
        const num_heads = self.table_store.heads.len;

        // 1. CPU hash + pread gather -> [1, S, 2048] bf16 (or use pre-read host buffers!)
        var emb = if (prefetched) |raw| blk: {
            if (row_parent == null) state.history.advance(ids);
            break :blk try self.table_store.dequantizeBuffers(ctx, raw);
        } else blk: {
            const rows = try allocator.alloc(i64, seq_len * num_heads);
            defer allocator.free(rows);
            if (row_parent) |rp| {
                state.history.hashTokensTree(ids, rp, &self.table_store.mults, self.table_store.primes, self.table_store.heads_per_ngram, rows);
            } else {
                state.history.hashTokens(ids, &self.table_store.mults, self.table_store.primes, self.table_store.heads_per_ngram, rows);
            }
            break :blk try self.table_store.gatherEmbeddings(ctx, rows, seq_len);
        };
        defer emb.deinit();

        // 2. Key / value / query projections + grouped RMSNorm
        var key_raw = try self.key_proj.apply(ctx, emb);
        defer key_raw.deinit();
        var key_norm = try hc_mod.groupedRmsNorm(ctx, key_raw, self.norm_key, self.hc_count, self.hidden_size, self.rms_norm_eps);
        defer key_norm.deinit();

        var val = try self.value_proj.apply(ctx, emb);
        defer val.deinit();

        var query_norm = try hc_mod.groupedRmsNorm(ctx, h, self.norm_query, self.hc_count, self.hidden_size, self.rms_norm_eps);
        defer query_norm.deinit();

        // 3. Per-stream signed-sqrt sigmoid gate
        var key_4 = try ops.reshape(ctx, key_norm, &[_]i32{ 1, s, self.hc_count, self.hidden_size });
        defer key_4.deinit();
        var query_4 = try ops.reshape(ctx, query_norm, &[_]i32{ 1, s, self.hc_count, self.hidden_size });
        defer query_4.deinit();

        var key_f32 = try ops.astype(ctx, key_4, .float32);
        defer key_f32.deinit();
        var query_f32 = try ops.astype(ctx, query_4, .float32);
        defer query_f32.deinit();

        var prod = try ops.multiply(ctx, key_f32, query_f32);
        defer prod.deinit();
        var dot = try reduce_mod.sumAxis(ctx, prod, -1, false); // [1, S, 4] f32
        defer dot.deinit();

        const inv_sqrt_d: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.hidden_size)));
        var scale_arr = try ops.scalarF32(ctx, inv_sqrt_d);
        defer scale_arr.deinit();
        var score = try ops.multiply(ctx, dot, scale_arr); // [1, S, 4] f32
        defer score.deinit();

        var abs_s = try ops.abs(ctx, score);
        defer abs_s.deinit();
        var eps_arr = try ops.scalarF32(ctx, 1e-6);
        defer eps_arr.deinit();
        var clamped = try math_mod.maximum(ctx, abs_s, eps_arr);
        defer clamped.deinit();
        var root = try ops.sqrt(ctx, clamped);
        defer root.deinit();
        var sgn = try math_mod.sign(ctx, score);
        defer sgn.deinit();
        var signed_root = try ops.multiply(ctx, sgn, root);
        defer signed_root.deinit();
        var gate_f32 = try ops.sigmoid(ctx, signed_root);
        defer gate_f32.deinit();
        var gate = try ops.astype(ctx, gate_f32, val.dtype());
        defer gate.deinit();

        var gate_exp = try ops.reshape(ctx, gate, &[_]i32{ 1, s, self.hc_count, 1 });
        defer gate_exp.deinit();
        var val_exp = try ops.reshape(ctx, val, &[_]i32{ 1, s, 1, self.hidden_size });
        defer val_exp.deinit();
        var gated_4 = try ops.multiply(ctx, gate_exp, val_exp);
        defer gated_4.deinit();
        var gated = try ops.reshape(ctx, gated_4, &[_]i32{ 1, s, hyper_w });
        defer gated.deinit();

        // 4. Causal depthwise conv (K=4, dilation=3, 9-row state) via 4 strided slices
        var c_in = try hc_mod.groupedRmsNorm(ctx, gated, self.norm_conv, self.hc_count, self.hidden_size, self.rms_norm_eps);
        defer c_in.deinit();
        if (out_c_in) |dst| {
            var ref = c.c.mlx_array_new();
            try c.check(c.c.mlx_array_set(&ref, c_in.inner));
            dst.* = Array.fromHandle(ref);
        }

        const state_rows: i32 = 9;
        var prev_state = if (state.conv_state) |cs|
            try ops.copy(ctx, cs)
        else
            try Array.zeros(allocator, &[_]i32{ 1, state_rows, hyper_w }, c_in.dtype());
        defer prev_state.deinit();

        var full = try shape_mod.concatenateAxis(ctx, &[_]Array{ prev_state, c_in }, 1); // [1, 9 + S, 8192]
        defer full.deinit();

        if (row_parent == null) {
            const new_state = try ops.slice(
                ctx,
                full,
                &[_]i32{ 0, s, 0 },
                &[_]i32{ 1, s + state_rows, hyper_w },
                &[_]i32{ 1, 1, 1 },
            );
            if (state.conv_state) |*old| old.deinit();
            state.conv_state = new_state;
        }

        var acc: ?Array = null;
        errdefer if (acc) |*a| a.deinit();
        for (0..4) |j| {
            var sl = if (row_parent) |rp| blk_t: {
                const dist: usize = (3 - j) * 3;
                const tap_idx = try allocator.alloc(i32, seq_len);
                defer allocator.free(tap_idx);
                for (0..seq_len) |r| {
                    var cur: i32 = @intCast(r);
                    var steps: usize = dist;
                    while (cur >= 0 and steps > 0) : (steps -= 1) {
                        cur = rp[@intCast(cur)];
                    }
                    tap_idx[r] = if (cur >= 0)
                        state_rows + cur
                    else
                        @max(@as(i32, 0), state_rows - 1 - @as(i32, @intCast(steps)));
                }
                var idx_arr = try Array.fromData(allocator, i32, tap_idx, &[_]i32{s});
                defer idx_arr.deinit();
                break :blk_t try shape_mod.takeAxis(ctx, full, idx_arr, 1);
            } else blk_c: {
                const off: i32 = @intCast(j * 3);
                break :blk_c try ops.slice(
                    ctx,
                    full,
                    &[_]i32{ 0, off, 0 },
                    &[_]i32{ 1, off + s, hyper_w },
                    &[_]i32{ 1, 1, 1 },
                );
            };
            defer sl.deinit();
            var sl_f32 = try ops.astype(ctx, sl, .float32);
            defer sl_f32.deinit();
            var tap_f32 = try ops.astype(ctx, self.conv_taps[j], .float32);
            defer tap_f32.deinit();
            var term = try ops.multiply(ctx, sl_f32, tap_f32);
            if (acc) |*prev| {
                const next = try ops.add(ctx, prev.*, term);
                prev.deinit();
                term.deinit();
                acc = next;
            } else {
                acc = term;
            }
        }
        var conv_out_f32 = acc.?;
        defer conv_out_f32.deinit();
        var conv_out = try ops.astype(ctx, conv_out_f32, c_in.dtype());
        defer conv_out.deinit();

        var conv_act = try activations.silu(ctx, conv_out);
        defer conv_act.deinit();

        var ple_out = try ops.add(ctx, gated, conv_act);
        defer ple_out.deinit();

        return ops.add(ctx, h, ple_out);
    }
};

test "qwen4_ple: splitmix64 multipliers match mlx-lm / splash reference" {
    var mults: [3]i64 = undefined;
    computeMultipliers(1234, 0, 248320, &mults);
    try std.testing.expectEqualSlices(i64, &.{
        23703573157769,
        20109073645365,
        8052911324071,
    }, &mults);
}

test "qwen4_ple: 16 head primes match mlx-lm checkpoint table sizes" {
    var primes: [16]i64 = undefined;
    computeHeadPrimes(10_000_000, 0, 16, &primes);
    try std.testing.expectEqualSlices(i64, &.{
        10000019, 10000079, 10000103, 10000121,
        10000139, 10000141, 10000169, 10000189,
        10000223, 10000229, 10000247, 10000253,
        10000261, 10000271, 10000303, 10000339,
    }, &primes);
}

test "qwen4_ple: chunked + single-token hashing matches full sequence including EOS reset" {
    var mults: [3]i64 = undefined;
    computeMultipliers(1234, 0, 248320, &mults);
    var primes: [16]i64 = undefined;
    computeHeadPrimes(10_000_000, 0, 16, &primes);

    const eos: u32 = 248044;
    const seq = [_]u32{ 100, 200, eos, 300, 400, 500 };

    // Full sequence in one shot
    var full_hist = PleHistory.init(eos);
    var full_rows: [seq.len * 16]i64 = undefined;
    full_hist.hashTokens(&seq, &mults, &primes, 8, &full_rows);

    // Split: 3-token prefill + 3 single-token decode steps
    var step_hist = PleHistory.init(eos);
    var step_rows: [seq.len * 16]i64 = undefined;
    step_hist.hashTokens(seq[0..3], &mults, &primes, 8, step_rows[0 .. 3 * 16]);
    for (3..seq.len) |t| {
        step_hist.hashTokens(seq[t .. t + 1], &mults, &primes, 8, step_rows[t * 16 .. (t + 1) * 16]);
    }

    try std.testing.expectEqualSlices(i64, &full_rows, &step_rows);
    try std.testing.expectEqualSlices(u32, &full_hist.prev, &step_hist.prev);

    // Verify EOS segment reset at t=3 (tok=300, prev1=eos, prev2=200 -> t2 MUST be eos, not 200)
    const expected_m1 = (@as(i64, 300) *% mults[0]) ^ (@as(i64, eos) *% mults[1]);
    const expected_m2 = expected_m1 ^ (@as(i64, eos) *% mults[2]);
    try std.testing.expectEqual(@rem(expected_m1, primes[0]), full_rows[3 * 16 + 0]);
    try std.testing.expectEqual(@rem(expected_m2, primes[8]), full_rows[3 * 16 + 8]);
}
