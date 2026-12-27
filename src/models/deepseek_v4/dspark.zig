// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

//! Pure-Zig DeepSeek-V4 DSpark speculative drafting engine + Markov transition
//! head (replaces `dspark_engine.zig`, `dspark_attention.zig`, `dspark_engine.h`,
//! and `src/dspark.zig` with zero C ABI or `engine.h` coupling).

const std = @import("std");
const mhc = @import("../../metal_infer/mhc.zig");
const mla_mod = @import("mla_attention.zig");
const moe_mod = @import("moe_executor.zig");
const streaming_mod = @import("../common/streaming_moe.zig");
const nw = @import("../common/native_weights.zig");

pub const DSPARK_N_LAYERS: usize = 3;
pub const DSPARK_BLOCK_SIZE: usize = 5;
pub const DSPARK_MARKOV_RANK: usize = 256;
pub const DSPARK_WINDOW_SIZE: usize = 128;
pub const DSPARK_NOISE_TOKEN_ID: u32 = 128816;
pub const DSPARK_EXPERT_SIZE: usize = 13_369_344;

const DIM: usize = 4096;
const INTERMEDIATE: usize = 2048;
const N_EXPERTS: usize = 256;
const N_ACTIVE: usize = 6;
const HEAD_DIM: usize = 512;
const N_HEADS: usize = 64;
const Q_LORA_RANK: usize = 1024;
const KV_LORA_RANK: usize = 512;
const O_GROUPS: usize = 8;
const O_LORA_RANK: usize = 1024;
const MHC_MULT: usize = 4;
const ROPE_DIM: usize = 64;
const NOPE_DIM: usize = 448;
pub const TARGET_LAYER_IDS = [DSPARK_N_LAYERS]usize{ 40, 41, 42 };

const CBLAS_ROW_MAJOR: c_int = 101;
const CBLAS_NO_TRANS: c_int = 111;

extern "c" fn cblas_sgemv(
    order: c_int,
    trans: c_int,
    m: c_int,
    n: c_int,
    alpha: f32,
    a: [*]const f32,
    lda: c_int,
    x: [*]const f32,
    incx: c_int,
    beta: f32,
    y: [*]f32,
    incy: c_int,
) void;

extern "c" fn cblas_sdot(n: c_int, x: [*]const f32, incx: c_int, y: [*]const f32, incy: c_int) f32;
extern "c" fn cblas_saxpy(n: c_int, alpha: f32, x: [*]const f32, incx: c_int, y: [*]f32, incy: c_int) void;

pub const DSparkLayerWeights = struct {
    wq_a_f32: ?[]f32 = null,
    wq_b_f32: ?[]f32 = null,
    wkv_f32: ?[]f32 = null,
    wo_a_f32: ?[]f32 = null,
    wo_b_f32: ?[]f32 = null,
    wo_a_in_dim: usize = DIM,
    q_norm: ?[]f32 = null,
    kv_norm: ?[]f32 = null,
    attn_sink: ?[]f32 = null,
    attn_norm: ?[]f32 = null,
    ffn_norm: ?[]f32 = null,
    gate_weight: ?[]f32 = null,
    gate_bias: ?[]f32 = null,
    hc_attn_fn: ?[]f32 = null,
    hc_attn_base: ?[]f32 = null,
    hc_attn_scale: ?[]f32 = null,
    hc_ffn_fn: ?[]f32 = null,
    hc_ffn_base: ?[]f32 = null,
    hc_ffn_scale: ?[]f32 = null,
    shared_w1_f32: ?[]f32 = null,
    shared_w3_f32: ?[]f32 = null,
    shared_w2_f32: ?[]f32 = null,
};

pub const DSparkKVCache = struct {
    main_kv: []u16 = &.{},
    main_len: usize = 0,
    main_pos: usize = 0,
};

inline fn decodeE8m0(sb: u8) f32 {
    return @bitCast(@as(u32, sb) << 23);
}

inline fn decodeFp8E4m3(byte: u8) f32 {
    const sign = (byte >> 7) & 1;
    const exp: u32 = (byte >> 3) & 0xF;
    const man: u32 = byte & 0x7;
    var val: f32 = if (exp == 0)
        (if (man == 0) 0.0 else @as(f32, @floatFromInt(man)) / 8.0 * (1.0 / 64.0))
    else
        (1.0 + @as(f32, @floatFromInt(man)) / 8.0) * std.math.exp2(@as(f32, @floatFromInt(exp)) - 7.0);
    if (sign != 0) val = -val;
    return val;
}

fn rmsNormCpu(x: []const f32, weight: ?[]const f32, out: []f32) void {
    mla_mod.cpuRmsNorm(x, weight, out, 1e-6);
}

/// Apply (or invert) DeepSeek-V4 YaRN split-half RoPE on tail `[NOPE_DIM .. HEAD_DIM)`.
pub fn applyYarnRopeSplitHalf(vec: []f32, pos: usize, inverse: bool) void {
    const nh = ROPE_DIM / 2;
    var cos_v: [nh]f32 = undefined;
    var sin_v: [nh]f32 = undefined;
    mla_mod.yarnCosSin(pos, ROPE_DIM, &cos_v, &sin_v);
    const rp = vec[NOPE_DIM .. NOPE_DIM + ROPE_DIM];
    for (0..nh) |i| {
        const c = cos_v[i];
        const s = if (inverse) -sin_v[i] else sin_v[i];
        const x0 = rp[i];
        const x1 = rp[i + nh];
        rp[i] = x0 * c - x1 * s;
        rp[i + nh] = x0 * s + x1 * c;
    }
}

fn loadBinF32(arena: std.mem.Allocator, dir: []const u8, fname: []const u8, expected_elems: usize) ?[]f32 {
    var pbuf: [1024]u8 = undefined;
    const pz = std.fmt.bufPrintZ(&pbuf, "{s}/{s}", .{ dir, fname }) catch return null;
    const f = std.c.fopen(pz.ptr, "rb") orelse return null;
    defer _ = std.c.fclose(f);
    const out = arena.alloc(f32, expected_elems) catch return null;
    const bytes = std.mem.sliceAsBytes(out);
    const n = std.c.fread(bytes.ptr, 1, bytes.len, f);
    if (n != bytes.len) return null;
    return out;
}

fn loadFp8Dequant(
    arena: std.mem.Allocator,
    scratch: std.mem.Allocator,
    dir: []const u8,
    stem: []const u8,
    od: usize,
    id: usize,
    bs: usize,
) ?[]f32 {
    var pbuf: [1024]u8 = undefined;
    const wpz = std.fmt.bufPrintZ(&pbuf, "{s}/{s}_weight.bin", .{ dir, stem }) catch return null;
    const wf = std.c.fopen(wpz.ptr, "rb") orelse return null;
    defer _ = std.c.fclose(wf);
    const wbytes = scratch.alloc(u8, od * id) catch return null;
    defer scratch.free(wbytes);
    if (std.c.fread(wbytes.ptr, 1, wbytes.len, wf) != wbytes.len) return null;

    const spz = std.fmt.bufPrintZ(&pbuf, "{s}/{s}_scale.bin", .{ dir, stem }) catch return null;
    const sf = std.c.fopen(spz.ptr, "rb") orelse return null;
    defer _ = std.c.fclose(sf);
    const sc_sz = ((od + bs - 1) / bs) * ((id + bs - 1) / bs);
    const sbytes = scratch.alloc(u8, sc_sz) catch return null;
    defer scratch.free(sbytes);
    if (std.c.fread(sbytes.ptr, 1, sbytes.len, sf) != sbytes.len) return null;

    const out = arena.alloc(f32, od * id) catch return null;
    const scale_cols = (id + bs - 1) / bs;
    for (0..od) |r| {
        const sr = r / bs;
        for (0..id) |col| {
            const sc = col / bs;
            out[r * id + col] = decodeFp8E4m3(wbytes[r * id + col]) * decodeE8m0(sbytes[sr * scale_cols + sc]);
        }
    }
    return out;
}

pub const DSparkEngine = struct {
    allocator: std.mem.Allocator,
    weight_arena: std.heap.ArenaAllocator,
    layers: [DSPARK_N_LAYERS]DSparkLayerWeights = .{DSparkLayerWeights{}} ** DSPARK_N_LAYERS,
    main_proj_f32: ?[]f32 = null,
    main_norm: ?[]f32 = null,
    markov_w1: ?[]f32 = null,
    markov_w2: ?[]f32 = null,
    hc_head_fn: ?[]f32 = null,
    hc_head_base: ?[]f32 = null,
    hc_head_scale: ?[]f32 = null,
    final_norm: ?[]f32 = null,

    expert_fd: [DSPARK_N_LAYERS]std.c.fd_t = .{-1} ** DSPARK_N_LAYERS,
    expert_mmap: [DSPARK_N_LAYERS]?[*]const u8 = .{null} ** DSPARK_N_LAYERS,
    expert_mmap_size: usize = N_EXPERTS * DSPARK_EXPERT_SIZE,

    kv_cache: [DSPARK_N_LAYERS]DSparkKVCache = .{DSparkKVCache{}} ** DSPARK_N_LAYERS,
    buf_main_hidden: []f32 = &.{},
    buf_main_x: []f32 = &.{},
    buf_draft_hidden: []f32 = &.{},
    // Persistent per-step scratch buffers (zero heap allocations during drafting)
    scratch_commit: []f32 = &.{},
    scratch_attn_normed: []f32 = &.{},
    scratch_attn_out: []f32 = &.{},
    scratch_q_full: []f32 = &.{},
    scratch_draft_kvs: []f32 = &.{},
    scratch_o_concat: []f32 = &.{},
    scratch_o_grouped: []f32 = &.{},
    scratch_main_kvs: []f32 = &.{},
    scratch_scores: []f32 = &.{},

    block_size: usize = DSPARK_BLOCK_SIZE,
    markov_rank: usize = DSPARK_MARKOV_RANK,
    vocab_size: usize = 129280,
    noise_token_id: u32 = DSPARK_NOISE_TOKEN_ID,
    initialized: bool = false,

    pub fn init(
        allocator: std.mem.Allocator,
        dspark_weight_dir: []const u8,
        packed_expert_dir: ?[]const u8,
        vocab_size: usize,
    ) !DSparkEngine {
        var self = DSparkEngine{
            .allocator = allocator,
            .weight_arena = std.heap.ArenaAllocator.init(allocator),
            .vocab_size = vocab_size,
        };
        errdefer self.deinit();

        const wa = self.weight_arena.allocator();
        self.buf_main_hidden = try allocator.alloc(f32, 3 * DIM);
        @memset(self.buf_main_hidden, 0.0);
        self.buf_main_x = try allocator.alloc(f32, DIM);
        @memset(self.buf_main_x, 0.0);
        self.buf_draft_hidden = try allocator.alloc(f32, DSPARK_BLOCK_SIZE * MHC_MULT * DIM);
        @memset(self.buf_draft_hidden, 0.0);
        self.scratch_commit = try allocator.alloc(f32, 4 * DIM);
        self.scratch_attn_normed = try allocator.alloc(f32, DSPARK_BLOCK_SIZE * DIM);
        self.scratch_attn_out = try allocator.alloc(f32, DSPARK_BLOCK_SIZE * DIM);
        self.scratch_q_full = try allocator.alloc(f32, N_HEADS * HEAD_DIM);
        self.scratch_draft_kvs = try allocator.alloc(f32, DSPARK_BLOCK_SIZE * KV_LORA_RANK);
        self.scratch_o_concat = try allocator.alloc(f32, N_HEADS * HEAD_DIM);
        self.scratch_o_grouped = try allocator.alloc(f32, O_GROUPS * O_LORA_RANK);
        self.scratch_main_kvs = try allocator.alloc(f32, DSPARK_WINDOW_SIZE * KV_LORA_RANK);
        self.scratch_scores = try allocator.alloc(f32, DSPARK_WINDOW_SIZE + DSPARK_BLOCK_SIZE);

        for (0..DSPARK_N_LAYERS) |l| {
            self.kv_cache[l].main_kv = try allocator.alloc(u16, DSPARK_WINDOW_SIZE * KV_LORA_RANK);
            @memset(self.kv_cache[l].main_kv, 0);
        }

        if (packed_expert_dir) |pdir| {
            var pbuf: [512]u8 = undefined;
            for (0..DSPARK_N_LAYERS) |l| {
                const pz = std.fmt.bufPrintZ(&pbuf, "{s}/mtp_layer_{d:0>2}.bin", .{ pdir, l }) catch continue;
                const fd = std.c.open(pz.ptr, .{ .ACCMODE = .RDONLY });
                if (fd < 0) continue;
                var st: std.c.Stat = undefined;
                if (std.c.fstat(fd, &st) != 0) {
                    std.log.warn("DSpark: fstat failed for {s}", .{pz});
                    _ = std.c.close(fd);
                    continue;
                }
                if (st.size < @as(i64, @intCast(self.expert_mmap_size))) {
                    std.log.warn("DSpark: ignoring truncated {s} (size={d}, need>={d})", .{ pz, st.size, self.expert_mmap_size });
                    _ = std.c.close(fd);
                    continue;
                }
                self.expert_fd[l] = fd;
                const mapped = std.c.mmap(null, self.expert_mmap_size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
                if (mapped != std.c.MAP_FAILED) {
                    self.expert_mmap[l] = @ptrCast(mapped);
                    _ = std.c.madvise(@ptrCast(@alignCast(mapped)), self.expert_mmap_size, std.c.MADV.SEQUENTIAL);
                }
            }
        }

        self.markov_w1 = loadBinF32(wa, dspark_weight_dir, "markov_w1.bin", vocab_size * DSPARK_MARKOV_RANK);
        self.markov_w2 = loadBinF32(wa, dspark_weight_dir, "markov_w2.bin", vocab_size * DSPARK_MARKOV_RANK);

        var lbuf: [1024]u8 = undefined;
        for (0..DSPARK_N_LAYERS) |l| {
            const lw = &self.layers[l];
            const ldir = std.fmt.bufPrint(&lbuf, "{s}/layer_{d:0>2}", .{ dspark_weight_dir, l }) catch continue;
            lw.wq_a_f32 = loadFp8Dequant(wa, allocator, ldir, "attn_wq_a", Q_LORA_RANK, DIM, 128);
            lw.wq_b_f32 = loadFp8Dequant(wa, allocator, ldir, "attn_wq_b", N_HEADS * HEAD_DIM, Q_LORA_RANK, 128);
            lw.wkv_f32 = loadFp8Dequant(wa, allocator, ldir, "attn_wkv", KV_LORA_RANK, DIM, 128);
            lw.wo_a_f32 = loadFp8Dequant(wa, allocator, ldir, "attn_wo_a", O_GROUPS * O_LORA_RANK, DIM, 128);
            lw.wo_b_f32 = loadFp8Dequant(wa, allocator, ldir, "attn_wo_b", DIM, O_GROUPS * O_LORA_RANK, 128);
            lw.q_norm = loadBinF32(wa, ldir, "attn_q_norm_weight.bin", Q_LORA_RANK);
            lw.kv_norm = loadBinF32(wa, ldir, "attn_kv_norm_weight.bin", KV_LORA_RANK);
            lw.attn_sink = loadBinF32(wa, ldir, "attn_attn_sink.bin", N_HEADS);
            lw.attn_norm = loadBinF32(wa, ldir, "attn_norm_weight.bin", DIM);
            lw.ffn_norm = loadBinF32(wa, ldir, "ffn_norm_weight.bin", DIM);
            lw.gate_weight = loadBinF32(wa, ldir, "gate_weight.bin", N_EXPERTS * DIM);
            lw.gate_bias = loadBinF32(wa, ldir, "gate_bias.bin", N_EXPERTS);
            lw.hc_attn_fn = loadBinF32(wa, ldir, "hc_attn_fn.bin", 24 * MHC_MULT * DIM);
            lw.hc_attn_base = loadBinF32(wa, ldir, "hc_attn_base.bin", 24);
            lw.hc_attn_scale = loadBinF32(wa, ldir, "hc_attn_scale.bin", 3);
            lw.hc_ffn_fn = loadBinF32(wa, ldir, "hc_ffn_fn.bin", 24 * MHC_MULT * DIM);
            lw.hc_ffn_base = loadBinF32(wa, ldir, "hc_ffn_base.bin", 24);
            lw.hc_ffn_scale = loadBinF32(wa, ldir, "hc_ffn_scale.bin", 3);
            lw.shared_w1_f32 = loadFp8Dequant(wa, allocator, ldir, "shared_w1", INTERMEDIATE, DIM, 128);
            lw.shared_w3_f32 = loadFp8Dequant(wa, allocator, ldir, "shared_w3", INTERMEDIATE, DIM, 128);
            lw.shared_w2_f32 = loadFp8Dequant(wa, allocator, ldir, "shared_w2", DIM, INTERMEDIATE, 128);

            if (l == 0) {
                self.main_proj_f32 = loadFp8Dequant(wa, allocator, ldir, "main_proj", DIM, 3 * DIM, 128);
                self.main_norm = loadBinF32(wa, ldir, "main_norm_weight.bin", DIM);
            }
            if (l == 2) {
                self.hc_head_fn = loadBinF32(wa, ldir, "hc_head_fn.bin", MHC_MULT * MHC_MULT * DIM);
                self.hc_head_base = loadBinF32(wa, ldir, "hc_head_base.bin", MHC_MULT);
                self.hc_head_scale = loadBinF32(wa, ldir, "hc_head_scale.bin", 1);
                self.final_norm = loadBinF32(wa, ldir, "norm_weight.bin", DIM);
            }
        }

        self.initialized = true;
        return self;
    }

    pub fn deinit(self: *DSparkEngine) void {
        inline for (.{
            "buf_main_hidden",   "buf_main_x",          "buf_draft_hidden",
            "scratch_commit",    "scratch_attn_normed", "scratch_attn_out",
            "scratch_q_full",    "scratch_draft_kvs",   "scratch_o_concat",
            "scratch_o_grouped", "scratch_main_kvs",    "scratch_scores",
        }) |fname| {
            const s = @field(self, fname);
            if (s.len > 0) self.allocator.free(s);
        }
        for (0..DSPARK_N_LAYERS) |l| {
            if (self.kv_cache[l].main_kv.len > 0) self.allocator.free(self.kv_cache[l].main_kv);
            if (self.expert_mmap[l]) |mp| {
                _ = std.c.munmap(@ptrCast(@alignCast(@constCast(mp))), self.expert_mmap_size);
            }
            if (self.expert_fd[l] >= 0) _ = std.c.close(self.expert_fd[l]);
        }
        self.weight_arena.deinit();
    }

    pub fn reset(self: *DSparkEngine) void {
        for (0..DSPARK_N_LAYERS) |l| {
            self.kv_cache[l].main_len = 0;
            self.kv_cache[l].main_pos = 0;
            @memset(self.kv_cache[l].main_kv, 0);
        }
        @memset(self.buf_main_hidden, 0.0);
    }

    pub fn hasFullBackbone(self: *const DSparkEngine) bool {
        if (!self.initialized or self.main_proj_f32 == null) return false;
        if (self.hc_head_fn == null or self.hc_head_base == null or self.hc_head_scale == null) return false;
        for (0..DSPARK_N_LAYERS) |l| {
            const lw = &self.layers[l];
            if (lw.hc_attn_fn == null or lw.hc_attn_base == null or lw.hc_attn_scale == null) return false;
            if (lw.hc_ffn_fn == null or lw.hc_ffn_base == null or lw.hc_ffn_scale == null) return false;
            if (lw.gate_weight == null) return false;
        }
        return true;
    }

    pub fn accumulateTargetHidden(self: *DSparkEngine, hidden_4x: []const f32, layer_idx: usize) void {
        var slot: ?usize = null;
        for (TARGET_LAYER_IDS, 0..) |lid, i| {
            if (lid == layer_idx) {
                slot = i;
                break;
            }
        }
        const s = slot orelse return;
        if (self.buf_main_hidden.len < (s + 1) * DIM or hidden_4x.len < MHC_MULT * DIM) return;
        const dst = self.buf_main_hidden[s * DIM ..][0..DIM];
        const inv_mult: f32 = 1.0 / @as(f32, @floatFromInt(MHC_MULT));
        for (0..DIM) |d| {
            var sum: f32 = 0.0;
            for (0..MHC_MULT) |m| sum += hidden_4x[m * DIM + d];
            dst[d] = sum * inv_mult;
        }
    }

    fn computeMainX(self: *const DSparkEngine, src_hidden: []const f32, main_x: []f32) void {
        const mp = self.main_proj_f32 orelse return;
        var proj_raw: [DIM]f32 = undefined;
        cblas_sgemv(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, DIM, 3 * DIM, 1.0, mp.ptr, 3 * DIM, src_hidden.ptr, 1, 0.0, &proj_raw, 1);
        rmsNormCpu(&proj_raw, self.main_norm, main_x);
    }

    fn writeMainKv(self: *DSparkEngine, main_x: []const f32, pos: usize) void {
        for (0..DSPARK_N_LAYERS) |l| {
            const lw = &self.layers[l];
            const kvc = &self.kv_cache[l];
            const wkv = lw.wkv_f32 orelse continue;
            const kv_norm = lw.kv_norm orelse continue;
            const slot = kvc.main_pos % DSPARK_WINDOW_SIZE;
            kvc.main_pos += 1;

            var kv_raw: [KV_LORA_RANK]f32 = undefined;
            var kv_n: [KV_LORA_RANK]f32 = undefined;
            cblas_sgemv(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, KV_LORA_RANK, DIM, 1.0, wkv.ptr, DIM, main_x.ptr, 1, 0.0, &kv_raw, 1);
            rmsNormCpu(&kv_raw, kv_norm, &kv_n);
            applyYarnRopeSplitHalf(&kv_n, pos, false);

            const dst = kvc.main_kv[slot * KV_LORA_RANK ..][0..KV_LORA_RANK];
            for (0..KV_LORA_RANK) |i| {
                const hf: f16 = @floatCast(kv_n[i]);
                dst[i] = @bitCast(hf);
            }
            if (kvc.main_len < DSPARK_WINDOW_SIZE) kvc.main_len += 1;
        }
    }

    /// Commit accepted draft hidden states (`hidden3[3, n_batch, DIM]`) into the rolling KV window.
    pub fn commitAccepted(
        self: *DSparkEngine,
        hidden3: []const f32,
        n_batch: usize,
        n_accepted: usize,
        start_pos: usize,
    ) !void {
        if (n_batch == 0 or n_batch > DSPARK_BLOCK_SIZE + 1 or n_accepted >= n_batch) {
            return error.InvalidCommitArgument;
        }
        if (!self.initialized or self.main_proj_f32 == null or self.main_norm == null or self.buf_main_hidden.len < 3 * DIM) {
            return error.DSparkNotReady;
        }
        if (hidden3.len < 3 * n_batch * DIM) return error.InvalidCommitArgument;

        const mh = self.scratch_commit[0 .. 3 * DIM];
        const main_x = self.scratch_commit[3 * DIM .. 4 * DIM];

        var j: usize = 1;
        while (j <= n_accepted) : (j += 1) {
            for (0..3) |s| {
                @memcpy(mh[s * DIM ..][0..DIM], hidden3[(s * n_batch + j) * DIM ..][0..DIM]);
            }
            self.computeMainX(mh, main_x);
            self.writeMainKv(main_x, start_pos + j);
        }
        for (0..3) |s| {
            @memcpy(self.buf_main_hidden[s * DIM ..][0..DIM], hidden3[(s * n_batch + n_accepted) * DIM ..][0..DIM]);
        }
    }

    fn attentionForwardLayer(
        self: *DSparkEngine,
        layer_idx: usize,
        normed_input: []const f32,
        attn_out: []f32,
        start_pos: usize,
    ) void {
        const lw = &self.layers[layer_idx];
        const kvc = &self.kv_cache[layer_idx];
        const wq_a = lw.wq_a_f32 orelse {
            @memcpy(attn_out[0 .. DSPARK_BLOCK_SIZE * DIM], normed_input[0 .. DSPARK_BLOCK_SIZE * DIM]);
            return;
        };
        const wq_b = lw.wq_b_f32 orelse return;
        const wkv = lw.wkv_f32 orelse return;
        const wo_a = lw.wo_a_f32 orelse return;
        const wo_b = lw.wo_b_f32 orelse return;

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HEAD_DIM)));
        const heads_per_group = N_HEADS / O_GROUPS;

        const q_full = self.scratch_q_full;
        const draft_kvs = self.scratch_draft_kvs;
        const o_concat = self.scratch_o_concat;
        const o_grouped = self.scratch_o_grouped;

        var q_lora: [Q_LORA_RANK]f32 = undefined;
        var q_normed: [Q_LORA_RANK]f32 = undefined;
        var kv_raw: [KV_LORA_RANK]f32 = undefined;

        for (0..DSPARK_BLOCK_SIZE) |k| {
            const x_k = normed_input[k * DIM ..][0..DIM];
            const kv_k = draft_kvs[k * KV_LORA_RANK ..][0..KV_LORA_RANK];
            cblas_sgemv(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, KV_LORA_RANK, DIM, 1.0, wkv.ptr, DIM, x_k.ptr, 1, 0.0, &kv_raw, 1);
            rmsNormCpu(&kv_raw, lw.kv_norm, kv_k);
            applyYarnRopeSplitHalf(kv_k, start_pos + 1 + k, false);
        }

        const main_len = kvc.main_len;
        const main_kvs = self.scratch_main_kvs[0 .. main_len * KV_LORA_RANK];
        for (0..main_len * KV_LORA_RANK) |i| {
            const hf: f16 = @bitCast(kvc.main_kv[i]);
            main_kvs[i] = @floatCast(hf);
        }

        const scores = self.scratch_scores[0 .. main_len + DSPARK_BLOCK_SIZE];

        for (0..DSPARK_BLOCK_SIZE) |k| {
            const x_k = normed_input[k * DIM ..][0..DIM];
            cblas_sgemv(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, Q_LORA_RANK, DIM, 1.0, wq_a.ptr, DIM, x_k.ptr, 1, 0.0, &q_lora, 1);
            rmsNormCpu(&q_lora, lw.q_norm, &q_normed);
            cblas_sgemv(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, N_HEADS * HEAD_DIM, Q_LORA_RANK, 1.0, wq_b.ptr, Q_LORA_RANK, &q_normed, 1, 0.0, q_full.ptr, 1);

            const pos_k = start_pos + 1 + k;
            for (0..N_HEADS) |h| {
                const qh = q_full[h * HEAD_DIM ..][0..HEAD_DIM];
                rmsNormCpu(qh, null, qh);
                applyYarnRopeSplitHalf(qh, pos_k, false);
            }

            const total_kv = main_len + k + 1;
            for (0..N_HEADS) |h| {
                const q_h = q_full[h * HEAD_DIM ..][0..HEAD_DIM];
                const o_h = o_concat[h * HEAD_DIM ..][0..HEAD_DIM];
                var max_s: f32 = -1e30;
                for (0..main_len) |t| {
                    const s = cblas_sdot(HEAD_DIM, q_h.ptr, 1, main_kvs[t * KV_LORA_RANK ..].ptr, 1) * scale;
                    scores[t] = s;
                    if (s > max_s) max_s = s;
                }
                for (0..k + 1) |t| {
                    const s = cblas_sdot(HEAD_DIM, q_h.ptr, 1, draft_kvs[t * KV_LORA_RANK ..].ptr, 1) * scale;
                    scores[main_len + t] = s;
                    if (s > max_s) max_s = s;
                }
                var sum_exp: f32 = 0.0;
                for (0..total_kv) |t| {
                    scores[t] = @exp(scores[t] - max_s);
                    sum_exp += scores[t];
                }
                const inv_sum = 1.0 / (sum_exp + 1e-20);
                for (0..total_kv) |t| scores[t] *= inv_sum;

                @memset(o_h, 0.0);
                for (0..main_len) |t| {
                    cblas_saxpy(HEAD_DIM, scores[t], main_kvs[t * KV_LORA_RANK ..].ptr, 1, o_h.ptr, 1);
                }
                for (0..k + 1) |t| {
                    cblas_saxpy(HEAD_DIM, scores[main_len + t], draft_kvs[t * KV_LORA_RANK ..].ptr, 1, o_h.ptr, 1);
                }
                applyYarnRopeSplitHalf(o_h, pos_k, true);
            }

            const group_in = heads_per_group * HEAD_DIM;
            for (0..O_GROUPS) |g| {
                const gi = o_concat[g * group_in ..];
                const go = o_grouped[g * O_LORA_RANK ..];
                const wa_g = wo_a[g * O_LORA_RANK * lw.wo_a_in_dim ..];
                cblas_sgemv(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, O_LORA_RANK, @intCast(lw.wo_a_in_dim), 1.0, wa_g.ptr, @intCast(lw.wo_a_in_dim), gi.ptr, 1, 0.0, go.ptr, 1);
            }
            cblas_sgemv(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, DIM, O_GROUPS * O_LORA_RANK, 1.0, wo_b.ptr, O_GROUPS * O_LORA_RANK, o_grouped.ptr, 1, 0.0, attn_out[k * DIM ..].ptr, 1);
        }
    }

    /// Run 3-layer DSpark draft backbone and produce `[block_size, vocab_size]` draft logits.
    pub fn forwardDraft(
        self: *DSparkEngine,
        moe_exec: *moe_mod.Dsv4MoeExecutor,
        target_final_norm: ?[]const f32,
        anchor_token_id: u32,
        start_pos: usize,
        draft_logits_out: []f32,
    ) !usize {
        if (!self.hasFullBackbone() or !moe_exec.hasLmHead()) return 0;

        self.computeMainX(self.buf_main_hidden, self.buf_main_x);
        self.writeMainKv(self.buf_main_x, start_pos);

        for (0..self.block_size) |k| {
            const tok = if (k == 0) anchor_token_id else self.noise_token_id;
            var emb_row: [DIM]f32 = undefined;
            try moe_exec.embedToken(tok, &emb_row);
            const res_k = self.buf_draft_hidden[k * MHC_MULT * DIM ..][0 .. MHC_MULT * DIM];
            for (0..MHC_MULT) |m| @memcpy(res_k[m * DIM ..][0..DIM], &emb_row);
        }

        const attn_normed = self.scratch_attn_normed[0 .. self.block_size * DIM];
        const attn_out = self.scratch_attn_out[0 .. self.block_size * DIM];

        var sublayer_in: [DIM]f32 = undefined;
        var new_res: [MHC_MULT * DIM]f32 = undefined;

        for (0..DSPARK_N_LAYERS) |layer| {
            const lw = &self.layers[layer];
            const hc_attn = mhc.MhcWeights{ .fn_w = lw.hc_attn_fn.?.ptr, .base = lw.hc_attn_base.?.ptr, .scale = lw.hc_attn_scale.?.ptr };
            const hc_ffn = mhc.MhcWeights{ .fn_w = lw.hc_ffn_fn.?.ptr, .base = lw.hc_ffn_base.?.ptr, .scale = lw.hc_ffn_scale.?.ptr };

            var post_attn: [DSPARK_BLOCK_SIZE][MHC_MULT]f32 = undefined;
            var comb_attn: [DSPARK_BLOCK_SIZE][MHC_MULT * MHC_MULT]f32 = undefined;
            for (0..self.block_size) |k| {
                const res_k = self.buf_draft_hidden[k * MHC_MULT * DIM ..].ptr;
                mhc.mhc_pre(&hc_attn, res_k, &sublayer_in, &post_attn[k], &comb_attn[k]);
                rmsNormCpu(&sublayer_in, lw.attn_norm, attn_normed[k * DIM ..][0..DIM]);
            }

            self.attentionForwardLayer(layer, attn_normed, attn_out, start_pos);

            for (0..self.block_size) |k| {
                const res_k = self.buf_draft_hidden[k * MHC_MULT * DIM ..][0 .. MHC_MULT * DIM];
                mhc.mhc_post(attn_out[k * DIM ..].ptr, res_k.ptr, &post_attn[k], &comb_attn[k], &new_res);
                @memcpy(res_k, &new_res);
            }

            var normed_all: [DSPARK_BLOCK_SIZE * DIM]f32 = undefined;
            var post_ffn: [DSPARK_BLOCK_SIZE][MHC_MULT]f32 = undefined;
            var comb_ffn: [DSPARK_BLOCK_SIZE][MHC_MULT * MHC_MULT]f32 = undefined;
            var exp_ptrs: [DSPARK_BLOCK_SIZE * N_ACTIVE]?[*]const u8 = .{null} ** (DSPARK_BLOCK_SIZE * N_ACTIVE);
            var exp_ws: [DSPARK_BLOCK_SIZE * N_ACTIVE]f32 = .{0.0} ** (DSPARK_BLOCK_SIZE * N_ACTIVE);

            for (0..self.block_size) |k| {
                const res_k = self.buf_draft_hidden[k * MHC_MULT * DIM ..].ptr;
                mhc.mhc_pre(&hc_ffn, res_k, &sublayer_in, &post_ffn[k], &comb_ffn[k]);
                rmsNormCpu(&sublayer_in, lw.ffn_norm, normed_all[k * DIM ..][0..DIM]);

                var scores: [N_EXPERTS]f32 = undefined;
                cblas_sgemv(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, N_EXPERTS, DIM, 1.0, lw.gate_weight.?.ptr, DIM, normed_all[k * DIM ..].ptr, 1, 0.0, &scores, 1);
                var ids: [N_ACTIVE]u32 = undefined;
                _ = streaming_mod.routeSqrtSoftplusBiasTopK(&scores, lw.gate_bias, N_ACTIVE, 1.5, &ids, exp_ws[k * N_ACTIVE ..][0..N_ACTIVE]);
                for (0..N_ACTIVE) |e| {
                    exp_ptrs[k * N_ACTIVE + e] = if (self.expert_mmap[layer]) |mp| mp + ids[e] * DSPARK_EXPERT_SIZE else null;
                }
            }

            var moe_out: [DSPARK_BLOCK_SIZE * DIM]f32 = .{0.0} ** (DSPARK_BLOCK_SIZE * DIM);
            if (self.expert_mmap[layer] != null) {
                try moe_exec.forwardMxfp4PtrsBatched(self.block_size, &normed_all, &exp_ptrs, &exp_ws, &moe_out);
            }

            for (0..self.block_size) |k| {
                if (lw.shared_w1_f32 != null and lw.shared_w3_f32 != null and lw.shared_w2_f32 != null) {
                    var gate_se: [INTERMEDIATE]f32 = undefined;
                    var up_se: [INTERMEDIATE]f32 = undefined;
                    var mid_se: [INTERMEDIATE]f32 = undefined;
                    var se_out: [DIM]f32 = undefined;
                    cblas_sgemv(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, INTERMEDIATE, DIM, 1.0, lw.shared_w1_f32.?.ptr, DIM, normed_all[k * DIM ..].ptr, 1, 0.0, &gate_se, 1);
                    cblas_sgemv(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, INTERMEDIATE, DIM, 1.0, lw.shared_w3_f32.?.ptr, DIM, normed_all[k * DIM ..].ptr, 1, 0.0, &up_se, 1);
                    for (0..INTERMEDIATE) |i| mid_se[i] = (gate_se[i] / (1.0 + @exp(-gate_se[i]))) * up_se[i];
                    cblas_sgemv(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, DIM, INTERMEDIATE, 1.0, lw.shared_w2_f32.?.ptr, INTERMEDIATE, &mid_se, 1, 0.0, &se_out, 1);
                    for (0..DIM) |d| moe_out[k * DIM + d] += se_out[d];
                }
                const res_k = self.buf_draft_hidden[k * MHC_MULT * DIM ..][0 .. MHC_MULT * DIM];
                mhc.mhc_post(moe_out[k * DIM ..].ptr, res_k.ptr, &post_ffn[k], &comb_ffn[k], &new_res);
                @memcpy(res_k, &new_res);
            }
        }

        const final_norm_w: ?[]const f32 = if (target_final_norm) |tfn|
            (if (tfn.len >= DIM) tfn else self.final_norm)
        else
            self.final_norm;
        for (0..self.block_size) |k| {
            const res_k = self.buf_draft_hidden[k * MHC_MULT * DIM ..].ptr;
            var compressed: [DIM]f32 = undefined;
            var normed: [DIM]f32 = undefined;
            mhc.hyper_head_compress(self.hc_head_fn.?.ptr, self.hc_head_base.?.ptr, self.hc_head_scale.?.ptr, res_k, &compressed);
            // Match legacy `moe_infer_get_logits`: apply final RMSNorm before projecting through lm_head.
            rmsNormCpu(&compressed, final_norm_w, &normed);
            try moe_exec.computeLogits(&normed, draft_logits_out[k * self.vocab_size ..][0..self.vocab_size]);
        }
        return self.block_size;
    }

    /// Sequentially apply low-rank Markov transition bias `W1[prev] · W2^T` and
    /// greedily select draft tokens.
    pub fn markovSample(
        self: *const DSparkEngine,
        draft_logits: []f32,
        anchor_token_id: u32,
        draft_tokens: []u32,
    ) usize {
        return sampleMarkovBias(
            self.markov_w1,
            self.markov_w2,
            self.vocab_size,
            self.markov_rank,
            @min(self.block_size, draft_tokens.len),
            draft_logits,
            anchor_token_id,
            draft_tokens,
        );
    }
};

pub fn sampleMarkovBias(
    markov_w1: ?[]const f32,
    markov_w2: ?[]const f32,
    vocab_size: usize,
    markov_rank: usize,
    block_size: usize,
    draft_logits: []f32,
    anchor_token_id: u32,
    draft_tokens: []u32,
) usize {
    if (block_size == 0 or vocab_size == 0) return 0;
    const min_markov = vocab_size *| markov_rank;
    const valid_markov = markov_rank > 0 and
        markov_w1 != null and markov_w2 != null and
        markov_w1.?.len >= min_markov and markov_w2.?.len >= min_markov and
        anchor_token_id < vocab_size;
    if (!valid_markov) {
        for (0..block_size) |k| {
            draft_tokens[k] = nw.argmaxF32(draft_logits[k * vocab_size ..][0..vocab_size]);
        }
        return block_size;
    }

    const w1 = markov_w1.?;
    const w2 = markov_w2.?;
    var prev_token: usize = @intCast(anchor_token_id);
    for (0..block_size) |k| {
        const lk = draft_logits[k * vocab_size ..][0..vocab_size];
        const w1_row = w1[prev_token * markov_rank ..][0..markov_rank];
        // Accelerate/AMX GEMV: lk += W2 @ w1_row (replaces ~66M scalar MAC loop).
        cblas_sgemv(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            @intCast(vocab_size),
            @intCast(markov_rank),
            1.0,
            w2.ptr,
            @intCast(markov_rank),
            w1_row.ptr,
            1,
            1.0,
            lk.ptr,
            1,
        );
        const best = nw.argmaxF32(lk);
        draft_tokens[k] = best;
        prev_token = @intCast(best);
    }
    return block_size;
}

// ============================================================================
// Unit Tests
// ============================================================================

test "DSpark: YaRN split-half RoPE round-trips accurately" {
    var vec: [HEAD_DIM]f32 = undefined;
    var ref: [HEAD_DIM]f32 = undefined;
    for (0..HEAD_DIM) |i| {
        const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.25;
        vec[i] = v;
        ref[i] = v;
    }
    applyYarnRopeSplitHalf(&vec, 123, false);
    for (0..NOPE_DIM) |i| try std.testing.expectEqual(ref[i], vec[i]);
    applyYarnRopeSplitHalf(&vec, 123, true);
    for (0..HEAD_DIM) |i| try std.testing.expectApproxEqAbs(ref[i], vec[i], 1e-5);
}

test "DSpark: Markov transition bias and commitAccepted validation" {
    var logits = [_]f32{ 0.1, 0.9, 0.2, 0.0, 0.5, 0.1, 0.8, 0.2 };
    var out_toks = [_]u32{ 0, 0 };
    try std.testing.expectEqual(@as(usize, 2), sampleMarkovBias(null, null, 4, 2, 2, &logits, 0, &out_toks));
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, &out_toks);

    const w1 = [_]f32{ 1, 0, 0, 0, 0, 0, 0, 1 };
    const w2 = [_]f32{ 0, 10, 0, 0, 0, 0, 10, 0 };
    var logits2 = [_]f32{ 0.1, 0.9, 0.2, 0.0, 0.5, 0.1, 0.8, 0.2 };
    try std.testing.expectEqual(@as(usize, 2), sampleMarkovBias(&w1, &w2, 4, 2, 2, &logits2, 0, &out_toks));
    try std.testing.expectEqualSlices(u32, &.{ 3, 0 }, &out_toks);

    var eng = DSparkEngine{
        .allocator = std.testing.allocator,
        .weight_arena = std.heap.ArenaAllocator.init(std.testing.allocator),
    };
    defer eng.weight_arena.deinit();
    var dummy = [_]f32{0.0} ** 4;
    try std.testing.expectError(error.InvalidCommitArgument, eng.commitAccepted(&dummy, 0, 0, 0));
    try std.testing.expectError(error.DSparkNotReady, eng.commitAccepted(&dummy, 2, 1, 0));
}

test "DSpark: hasFullBackbone validates all layers and sampleMarkovBias guards OOB anchor" {
    var eng = DSparkEngine{
        .allocator = std.testing.allocator,
        .weight_arena = std.heap.ArenaAllocator.init(std.testing.allocator),
        .initialized = true,
    };
    defer eng.weight_arena.deinit();

    var stub = [_]f32{1.0};
    eng.main_proj_f32 = &stub;
    eng.hc_head_fn = &stub;
    eng.hc_head_base = &stub;
    eng.hc_head_scale = &stub;
    eng.layers[0].hc_attn_fn = &stub;
    eng.layers[0].hc_attn_base = &stub;
    eng.layers[0].hc_attn_scale = &stub;
    eng.layers[0].hc_ffn_fn = &stub;
    eng.layers[0].hc_ffn_base = &stub;
    eng.layers[0].hc_ffn_scale = &stub;
    eng.layers[0].gate_weight = &stub;
    // Layers 1..2 still missing required weights: must report false.
    try std.testing.expect(!eng.hasFullBackbone());

    for (1..DSPARK_N_LAYERS) |l| {
        eng.layers[l].hc_attn_fn = &stub;
        eng.layers[l].hc_attn_base = &stub;
        eng.layers[l].hc_attn_scale = &stub;
        eng.layers[l].hc_ffn_fn = &stub;
        eng.layers[l].hc_ffn_base = &stub;
        eng.layers[l].hc_ffn_scale = &stub;
        eng.layers[l].gate_weight = &stub;
    }
    try std.testing.expect(eng.hasFullBackbone());

    // OOB anchor_token_id >= vocab_size must safely fall back to greedy argmax without OOB slice.
    const w1 = [_]f32{ 1, 0, 0, 0, 0, 0, 0, 1 };
    const w2 = [_]f32{ 0, 10, 0, 0, 0, 0, 10, 0 };
    var logits = [_]f32{ 0.1, 0.9, 0.2, 0.0, 0.5, 0.1, 0.8, 0.2 };
    var out_toks = [_]u32{ 0, 0 };
    try std.testing.expectEqual(@as(usize, 2), sampleMarkovBias(&w1, &w2, 4, 2, 2, &logits, 999, &out_toks));
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, &out_toks);
}
