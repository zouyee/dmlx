// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

//! Zero-MLX native weight loader and container for Qwen4.
//!
//! Reads safetensors shards directly into 16 KiB-aligned Metal shared buffers
//! (`DmlxBuf`) via `FdPool` (`F_NOCACHE`), performing axis concatenation,
//! 32-row alignment padding, and GDN/PLE conv tap transforms without touching MLX.

const std = @import("std");
const rt_mod = @import("../../metal_infer/metal_runtime.zig");
const qwen4_nv = @import("../../metal_infer/qwen4_verify.zig");
const st_mod = @import("../../native_loader/safetensors.zig");
const loader_mod = @import("loader.zig");
const ple_mod = @import("ple.zig");

const Buf = rt_mod.Buf;
const MetalRuntime = rt_mod.MetalRuntime;
const TensorIndex = st_mod.TensorIndex;
const FdPool = st_mod.FdPool;
const Qwen4Config = loader_mod.Qwen4Config;

pub const NativeQ4 = struct {
    w: Buf = .{},
    scales: Buf = .{},
    biases: Buf = .{},
    k: i32 = 0,
    n: i32 = 0,

    pub fn deinit(self: *NativeQ4, rt: *MetalRuntime) void {
        rt.freeBuf(&self.w);
        rt.freeBuf(&self.scales);
        rt.freeBuf(&self.biases);
    }

    pub fn toView(self: *const NativeQ4) qwen4_nv.Qwen4Q4View {
        return .{
            .w = .{ .ptr = self.w.constPtr(), .nbytes = self.w.nbytes() },
            .scales = .{ .ptr = self.scales.constPtr(), .nbytes = self.scales.nbytes() },
            .biases = .{ .ptr = self.biases.constPtr(), .nbytes = self.biases.nbytes() },
            .k = self.k,
            .n = self.n,
        };
    }
};

pub const NativeHc = struct {
    hc_norm: Buf = .{},
    down: NativeQ4 = .{},
    up: NativeQ4 = .{},
    has_inject: bool = false,

    pub fn deinit(self: *NativeHc, rt: *MetalRuntime) void {
        rt.freeBuf(&self.hc_norm);
        self.down.deinit(rt);
        self.up.deinit(rt);
    }

    pub fn toView(self: *const NativeHc) qwen4_nv.Qwen4HcView {
        return .{
            .hc_norm = .{ .ptr = self.hc_norm.constPtr(), .nbytes = self.hc_norm.nbytes() },
            .down = self.down.toView(),
            .up = self.up.toView(),
            .has_inject = if (self.has_inject) 1 else 0,
        };
    }
};

pub const NativePle = struct {
    table_store: ple_mod.PleTableStore,
    key_proj: NativeQ4 = .{},
    value_proj: NativeQ4 = .{},
    norm_key: Buf = .{},
    norm_query: Buf = .{},
    norm_conv: Buf = .{},
    conv_taps: [4]Buf = .{ .{}, .{}, .{}, .{} },

    pub fn deinit(self: *NativePle, rt: *MetalRuntime) void {
        self.table_store.deinit();
        self.key_proj.deinit(rt);
        self.value_proj.deinit(rt);
        rt.freeBuf(&self.norm_key);
        rt.freeBuf(&self.norm_query);
        rt.freeBuf(&self.norm_conv);
        for (&self.conv_taps) |*t| rt.freeBuf(t);
    }

    pub fn toDesc(self: *const NativePle) qwen4_nv.Qwen4PleDesc {
        var taps: [4]qwen4_nv.Qwen4TensorView = undefined;
        for (0..4) |j| {
            taps[j] = .{ .ptr = self.conv_taps[j].constPtr(), .nbytes = self.conv_taps[j].nbytes() };
        }
        return .{
            .key_proj = self.key_proj.toView(),
            .value_proj = self.value_proj.toView(),
            .norm_key = .{ .ptr = self.norm_key.constPtr(), .nbytes = self.norm_key.nbytes() },
            .norm_query = .{ .ptr = self.norm_query.constPtr(), .nbytes = self.norm_query.nbytes() },
            .norm_conv = .{ .ptr = self.norm_conv.constPtr(), .nbytes = self.norm_conv.nbytes() },
            .conv_taps = taps,
        };
    }
};

pub const NativeGdn = struct {
    in_proj_all: NativeQ4 = .{},
    out_proj: NativeQ4 = .{},
    conv_w_f32: Buf = .{},
    neg_exp_a_log: Buf = .{},
    dt_bias: Buf = .{},
    norm_w: Buf = .{},

    pub fn deinit(self: *NativeGdn, rt: *MetalRuntime) void {
        self.in_proj_all.deinit(rt);
        self.out_proj.deinit(rt);
        rt.freeBuf(&self.conv_w_f32);
        rt.freeBuf(&self.neg_exp_a_log);
        rt.freeBuf(&self.dt_bias);
        rt.freeBuf(&self.norm_w);
    }
};

pub const NativeFullAttn = struct {
    qkv_idx_proj: NativeQ4 = .{},
    o_proj: NativeQ4 = .{},
    q_norm: Buf = .{},
    k_norm: Buf = .{},
    idx_q_norm: Buf = .{},
    all_proj_cols: i32 = 0,
    idx_q_off: i32 = 0,
    raw_k_off: i32 = 0,

    pub fn deinit(self: *NativeFullAttn, rt: *MetalRuntime) void {
        self.qkv_idx_proj.deinit(rt);
        self.o_proj.deinit(rt);
        rt.freeBuf(&self.q_norm);
        rt.freeBuf(&self.k_norm);
        rt.freeBuf(&self.idx_q_norm);
    }
};

pub const NativeMixer = union(enum) {
    linear: NativeGdn,
    full: NativeFullAttn,

    pub fn deinit(self: *NativeMixer, rt: *MetalRuntime) void {
        switch (self.*) {
            .linear => |*g| g.deinit(rt),
            .full => |*f| f.deinit(rt),
        }
    }
};

pub const NativeMoE = struct {
    router_w_bf16: Buf = .{}, // [256, 2048] row-major bf16
    sw_gate_up: NativeQ4 = .{}, // [256, 1024, 2048] Q4
    sw_down: NativeQ4 = .{}, // [256, 2048, 512] Q4
    sh_gate_up: NativeQ4 = .{}, // [1056, 2048] Q4 (padded from 1025)
    sh_down: NativeQ4 = .{}, // [2048, 512] Q4

    pub fn deinit(self: *NativeMoE, rt: *MetalRuntime) void {
        rt.freeBuf(&self.router_w_bf16);
        self.sw_gate_up.deinit(rt);
        self.sw_down.deinit(rt);
        self.sh_gate_up.deinit(rt);
        self.sh_down.deinit(rt);
    }
};

pub const NativeLayer = struct {
    attn_hc: NativeHc = .{},
    mlp_hc: NativeHc = .{},
    mixer: NativeMixer,
    moe: NativeMoE = .{},

    pub fn deinit(self: *NativeLayer, rt: *MetalRuntime) void {
        self.attn_hc.deinit(rt);
        self.mlp_hc.deinit(rt);
        self.mixer.deinit(rt);
        self.moe.deinit(rt);
    }
};

pub const Qwen4NativeWeights = struct {
    allocator: std.mem.Allocator,
    rt: *MetalRuntime,
    cfg: Qwen4Config,
    embed_tokens: NativeQ4,
    lm_head_owned: ?NativeQ4,
    final_mixer: NativeHc,
    ple: NativePle,
    layers: []NativeLayer,
    qsa_knorm_f32: [16][128]f32,
    num_full_layers: usize,

    pub fn deinit(self: *Qwen4NativeWeights) void {
        for (self.layers) |*l| l.deinit(self.rt);
        self.allocator.free(self.layers);
        self.ple.deinit(self.rt);
        self.final_mixer.deinit(self.rt);
        if (self.lm_head_owned) |*lm| lm.deinit(self.rt);
        self.embed_tokens.deinit(self.rt);
        self.cfg.deinit();
    }

    pub fn lmHead(self: *const Qwen4NativeWeights) *const NativeQ4 {
        return if (self.lm_head_owned) |*lm| lm else &self.embed_tokens;
    }

    /// Pure CPU zero-MLX row dequantization of affine Q4 g64 `embed_tokens` into BF16.
    pub fn dequantizeEmbedRows(self: *const Qwen4NativeWeights, ids: []const u32, out_bf16: []u16) !void {
        const h: usize = @intCast(self.embed_tokens.k);
        const vocab: usize = @intCast(self.embed_tokens.n);
        if (out_bf16.len < ids.len * h) return error.OutputBufferTooSmall;

        const w_u32 = self.embed_tokens.w.asConstSlice(u32);
        const s_bf16 = self.embed_tokens.scales.asConstSlice(u16);
        const b_bf16 = self.embed_tokens.biases.asConstSlice(u16);
        const k_words = h / 8;
        const k_groups = h / 64;

        for (ids, 0..) |raw_id, row| {
            const id: usize = if (@as(usize, raw_id) < vocab) @intCast(raw_id) else 0;
            const dst = out_bf16[row * h .. (row + 1) * h];
            const w_row = w_u32[id * k_words .. (id + 1) * k_words];
            const s_row = s_bf16[id * k_groups .. (id + 1) * k_groups];
            const b_row = b_bf16[id * k_groups .. (id + 1) * k_groups];
            for (0..k_groups) |g| {
                const sc: f32 = @bitCast(@as(u32, s_row[g]) << 16);
                const bi: f32 = @bitCast(@as(u32, b_row[g]) << 16);
                for (0..8) |wi| {
                    const word = w_row[g * 8 + wi];
                    const base = g * 64 + wi * 8;
                    inline for (0..8) |nib| {
                        const q: f32 = @floatFromInt((word >> (nib * 4)) & 0xF);
                        const val: f32 = q * sc + bi;
                        const u: u32 = @bitCast(val);
                        const round: u32 = 0x7FFF + ((u >> 16) & 1);
                        dst[base + nib] = @truncate((u + round) >> 16);
                    }
                }
            }
        }
    }

    pub fn fillModelDesc(
        self: *const Qwen4NativeWeights,
        tap_ids: ?[]const usize,
        out_layers: *[40]qwen4_nv.Qwen4LayerDesc,
        out_desc: *qwen4_nv.Qwen4ModelDesc,
    ) void {
        out_layers.* = std.mem.zeroes([40]qwen4_nv.Qwen4LayerDesc);
        for (self.layers, 0..) |*layer, li| {
            var ld = &out_layers[li];
            ld.attn_hc = layer.attn_hc.toView();
            ld.mlp_hc = layer.mlp_hc.toView();
            switch (layer.mixer) {
                .linear => |*lin| {
                    ld.is_full = 0;
                    ld.gdn_in_all = lin.in_proj_all.toView();
                    ld.gdn_out_proj = lin.out_proj.toView();
                    ld.gdn_conv_w = .{ .ptr = lin.conv_w_f32.constPtr(), .nbytes = lin.conv_w_f32.nbytes() };
                    ld.gdn_neg_exp_a = .{ .ptr = lin.neg_exp_a_log.constPtr(), .nbytes = lin.neg_exp_a_log.nbytes() };
                    ld.gdn_dt_bias = .{ .ptr = lin.dt_bias.constPtr(), .nbytes = lin.dt_bias.nbytes() };
                    ld.gdn_norm_w = .{ .ptr = lin.norm_w.constPtr(), .nbytes = lin.norm_w.nbytes() };
                },
                .full => |*fa| {
                    ld.is_full = 1;
                    ld.full_qkv_idx = fa.qkv_idx_proj.toView();
                    ld.full_o_proj = fa.o_proj.toView();
                    ld.full_q_norm = .{ .ptr = fa.q_norm.constPtr(), .nbytes = fa.q_norm.nbytes() };
                    ld.full_k_norm = .{ .ptr = fa.k_norm.constPtr(), .nbytes = fa.k_norm.nbytes() };
                    ld.full_idx_q_norm = .{ .ptr = fa.idx_q_norm.constPtr(), .nbytes = fa.idx_q_norm.nbytes() };
                    ld.full_all_proj_cols = fa.all_proj_cols;
                    ld.full_idx_q_off = fa.idx_q_off;
                    ld.full_raw_k_off = fa.raw_k_off;
                },
            }
            ld.router_w_t = .{ .ptr = layer.moe.router_w_bf16.constPtr(), .nbytes = layer.moe.router_w_bf16.nbytes() };
            ld.sw_gate_up = layer.moe.sw_gate_up.toView();
            ld.sw_down = layer.moe.sw_down.toView();
            ld.sh_gate_up = layer.moe.sh_gate_up.toView();
            ld.sh_down = layer.moe.sh_down.toView();
        }

        var taps: [5]i32 = .{-1} ** 5;
        var tap_cnt: i32 = 0;
        if (tap_ids) |tids| {
            tap_cnt = @intCast(@min(tids.len, 5));
            for (0..@intCast(tap_cnt)) |ti| {
                taps[ti] = @intCast(tids[ti] + 1);
            }
        }

        out_desc.* = .{
            .num_layers = @intCast(self.layers.len),
            .start_layer = 0,
            .ple_layer = 1,
            .vocab_size = self.lmHead().n,
            .rotary_dims = @intCast(self.cfg.rotaryDims()),
            .rope_theta = self.cfg.rope_theta,
            .rms_norm_eps = self.cfg.rms_norm_eps,
            .tap_layers = taps,
            .tap_count = tap_cnt,
            .shared_dev = self.rt.device(),
            .shared_queue = self.rt.queue(),
            .runtime = self.rt.handle,
            .ple = self.ple.toDesc(),
            .final_mixer = self.final_mixer.toView(),
            .lm_head = self.lmHead().toView(),
            .layers = out_layers,
        };
    }

    pub fn load(
        allocator: std.mem.Allocator,
        rt: *MetalRuntime,
        model_path: []const u8,
    ) !Qwen4NativeWeights {
        const cfg_path = try std.fs.path.join(allocator, &.{ model_path, "config.json" });
        defer allocator.free(cfg_path);
        const cfg_path_z = try allocator.dupeZ(u8, cfg_path);
        defer allocator.free(cfg_path_z);
        const fd = std.c.open(cfg_path_z.ptr, .{});
        if (fd < 0) return error.FileNotFound;
        defer _ = std.c.close(fd);
        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return error.StatFailed;
        const cfg_bytes = try allocator.alloc(u8, @intCast(st.size));
        defer allocator.free(cfg_bytes);
        var read_n: usize = 0;
        while (read_n < cfg_bytes.len) {
            const n = std.c.pread(fd, cfg_bytes.ptr + read_n, cfg_bytes.len - read_n, @intCast(read_n));
            if (n <= 0) return error.ReadFailed;
            read_n += @intCast(n);
        }
        var cfg = try loader_mod.parseQwen4Config(allocator, cfg_bytes);
        errdefer cfg.deinit();

        var idx = try st_mod.buildIndex(allocator, model_path);
        defer idx.deinit();

        var pool = FdPool.init(allocator);
        defer pool.deinit();

        const has_lm_prefix = idx.get("language_model.model.embed_tokens.weight") != null;
        const pfx: []const u8 = if (has_lm_prefix) "language_model." else "";

        var embed_tokens = try loadQ4(rt, &idx, &pool, pfx, "model.embed_tokens", false);
        errdefer embed_tokens.deinit(rt);

        var lm_head_owned: ?NativeQ4 = null;
        errdefer if (lm_head_owned) |*lm| lm.deinit(rt);
        {
            var nb: [256]u8 = undefined;
            const lm_w_name = try std.fmt.bufPrint(&nb, "{s}lm_head.weight", .{pfx});
            if (idx.get(lm_w_name) != null) {
                lm_head_owned = try loadQ4(rt, &idx, &pool, pfx, "lm_head", true);
            }
        }

        var final_mixer = try loadHc(rt, &idx, &pool, pfx, "model.hyper_connection_mixer", false);
        errdefer final_mixer.deinit(rt);

        var ple = try loadPle(allocator, rt, &idx, &pool, &cfg, pfx, 1);
        errdefer ple.deinit(rt);

        const n_layers: usize = @intCast(cfg.num_hidden_layers);
        const layers = try allocator.alloc(NativeLayer, n_layers);
        const layer_ready = try allocator.alloc(bool, n_layers);
        defer allocator.free(layer_ready);
        @memset(layer_ready, false);
        errdefer {
            for (0..n_layers) |li| {
                if (layer_ready[li]) layers[li].deinit(rt);
            }
            allocator.free(layers);
        }

        var qsa_knorm_f32: [16][128]f32 = .{.{0.0} ** 128} ** 16;
        var full_idx_map: [64]?usize = .{null} ** 64;
        var full_idx: usize = 0;
        for (0..n_layers) |li| {
            if (cfg.isFullAttention(@intCast(li))) {
                if (li < full_idx_map.len and full_idx < 16) {
                    full_idx_map[li] = full_idx;
                }
                full_idx += 1;
            }
        }

        // Parallel 4-thread layer loading (bounds transient switch_mlp concat peak on 48 GB Macs).
        const WorkerCtx = struct {
            allocator: std.mem.Allocator,
            rt: *MetalRuntime,
            idx: *const TensorIndex,
            pool: *FdPool,
            cfg: *const Qwen4Config,
            pfx: []const u8,
            n_layers: usize,
            layers: []NativeLayer,
            layer_ready: []bool,
            full_idx_map: *const [64]?usize,
            qsa_knorm_f32: *[16][128]f32,
            next_layer: std.atomic.Value(usize),
            failed: std.atomic.Value(bool),

            fn run(wctx: *@This()) void {
                while (!wctx.failed.load(.acquire)) {
                    const li = wctx.next_layer.fetchAdd(1, .monotonic);
                    if (li >= wctx.n_layers) break;
                    const l_u32: u32 = @intCast(li);
                    var nb: [256]u8 = undefined;

                    var attn_hc = loadHc(wctx.rt, wctx.idx, wctx.pool, wctx.pfx, std.fmt.bufPrint(&nb, "model.layers.{d}.attn_hyper_connection", .{l_u32}) catch {
                        wctx.failed.store(true, .release);
                        return;
                    }, true) catch {
                        wctx.failed.store(true, .release);
                        return;
                    };
                    var mlp_hc = loadHc(wctx.rt, wctx.idx, wctx.pool, wctx.pfx, std.fmt.bufPrint(&nb, "model.layers.{d}.mlp_hyper_connection", .{l_u32}) catch {
                        attn_hc.deinit(wctx.rt);
                        wctx.failed.store(true, .release);
                        return;
                    }, true) catch {
                        attn_hc.deinit(wctx.rt);
                        wctx.failed.store(true, .release);
                        return;
                    };

                    var mixer: NativeMixer = if (wctx.cfg.isFullAttention(l_u32)) blk_full: {
                        const kn_ptr: ?*[128]f32 = if (li < 64) (if (wctx.full_idx_map[li]) |fi| &wctx.qsa_knorm_f32[fi] else null) else null;
                        const fa = loadFullAttn(wctx.allocator, wctx.rt, wctx.idx, wctx.pool, wctx.cfg, wctx.pfx, l_u32, kn_ptr) catch {
                            mlp_hc.deinit(wctx.rt);
                            attn_hc.deinit(wctx.rt);
                            wctx.failed.store(true, .release);
                            return;
                        };
                        break :blk_full .{ .full = fa };
                    } else blk_gdn: {
                        const gdn = loadGdn(wctx.allocator, wctx.rt, wctx.idx, wctx.pool, wctx.cfg, wctx.pfx, l_u32) catch {
                            mlp_hc.deinit(wctx.rt);
                            attn_hc.deinit(wctx.rt);
                            wctx.failed.store(true, .release);
                            return;
                        };
                        break :blk_gdn .{ .linear = gdn };
                    };

                    const moe = loadMoE(wctx.allocator, wctx.rt, wctx.idx, wctx.pool, wctx.pfx, l_u32) catch {
                        mixer.deinit(wctx.rt);
                        mlp_hc.deinit(wctx.rt);
                        attn_hc.deinit(wctx.rt);
                        wctx.failed.store(true, .release);
                        return;
                    };

                    wctx.layers[li] = .{
                        .attn_hc = attn_hc,
                        .mlp_hc = mlp_hc,
                        .mixer = mixer,
                        .moe = moe,
                    };
                    wctx.layer_ready[li] = true;
                }
            }
        };

        var wctx = WorkerCtx{
            .allocator = allocator,
            .rt = rt,
            .idx = &idx,
            .pool = &pool,
            .cfg = &cfg,
            .pfx = pfx,
            .n_layers = n_layers,
            .layers = layers,
            .layer_ready = layer_ready,
            .full_idx_map = &full_idx_map,
            .qsa_knorm_f32 = &qsa_knorm_f32,
            .next_layer = std.atomic.Value(usize).init(0),
            .failed = std.atomic.Value(bool).init(false),
        };

        const n_workers: usize = @min(@as(usize, 4), n_layers);
        var threads: [4]?std.Thread = .{ null, null, null, null };
        for (1..n_workers) |wi| {
            threads[wi] = std.Thread.spawn(.{}, WorkerCtx.run, .{&wctx}) catch null;
        }
        WorkerCtx.run(&wctx);
        for (1..n_workers) |wi| {
            if (threads[wi]) |t| t.join();
        }
        if (wctx.failed.load(.acquire)) return error.NativeLayerLoadFailed;

        rt.residencyCommit();

        return .{
            .allocator = allocator,
            .rt = rt,
            .cfg = cfg,
            .embed_tokens = embed_tokens,
            .lm_head_owned = lm_head_owned,
            .final_mixer = final_mixer,
            .ple = ple,
            .layers = layers,
            .qsa_knorm_f32 = qsa_knorm_f32,
            .num_full_layers = full_idx,
        };
    }
};

fn loadBuf(rt: *MetalRuntime, idx: *const TensorIndex, pool: *FdPool, name: []const u8, resident: bool) !Buf {
    _ = resident;
    const info = idx.get(name) orelse return error.TensorNotFound;
    // Weight buffers are wrapped and bound by qwen4_verify.m; keep residency registration
    // on the bound MTLBuffer object only so IOGPU does not double-count wired memory.
    var buf = try rt.allocBuf(@intCast(info.data_len), false);
    errdefer rt.freeBuf(&buf);
    try idx.preadInto(pool, name, buf.bytes());
    return buf;
}

fn loadQ4(rt: *MetalRuntime, idx: *const TensorIndex, pool: *FdPool, pfx: []const u8, base: []const u8, resident: bool) !NativeQ4 {
    var wb: [256]u8 = undefined;
    var sb: [256]u8 = undefined;
    var bb: [256]u8 = undefined;
    const wn = try std.fmt.bufPrint(&wb, "{s}{s}.weight", .{ pfx, base });
    const sn = try std.fmt.bufPrint(&sb, "{s}{s}.scales", .{ pfx, base });
    const bn = try std.fmt.bufPrint(&bb, "{s}{s}.biases", .{ pfx, base });

    const winfo = idx.get(wn) orelse return error.TensorNotFound;
    if (winfo.shape.len < 2) return error.InvalidWeightShape;
    const n: i32 = @intCast(winfo.shape[winfo.shape.len - 2]);
    const k: i32 = @intCast(winfo.shape[winfo.shape.len - 1] * 8);

    var w = try loadBuf(rt, idx, pool, wn, resident);
    errdefer rt.freeBuf(&w);
    var s = try loadBuf(rt, idx, pool, sn, resident);
    errdefer rt.freeBuf(&s);
    var b = try loadBuf(rt, idx, pool, bn, resident);
    errdefer rt.freeBuf(&b);

    return .{ .w = w, .scales = s, .biases = b, .k = k, .n = n };
}

fn loadQ4ConcatAxis0(
    rt: *MetalRuntime,
    idx: *const TensorIndex,
    pool: *FdPool,
    pfx: []const u8,
    bases: []const []const u8,
    pad_rows: usize,
    resident: bool,
) !NativeQ4 {
    var w_names_buf: [4][256]u8 = undefined;
    var s_names_buf: [4][256]u8 = undefined;
    var b_names_buf: [4][256]u8 = undefined;
    var w_names: [4][]const u8 = undefined;
    var s_names: [4][]const u8 = undefined;
    var b_names: [4][]const u8 = undefined;

    var total_n: usize = 0;
    var k: i32 = 0;
    var w_bytes: usize = 0;
    var s_bytes: usize = 0;
    var b_bytes: usize = 0;
    var w_row_bytes: usize = 0;
    var s_row_bytes: usize = 0;
    var b_row_bytes: usize = 0;

    for (bases, 0..) |base, i| {
        w_names[i] = try std.fmt.bufPrint(&w_names_buf[i], "{s}{s}.weight", .{ pfx, base });
        s_names[i] = try std.fmt.bufPrint(&s_names_buf[i], "{s}{s}.scales", .{ pfx, base });
        b_names[i] = try std.fmt.bufPrint(&b_names_buf[i], "{s}{s}.biases", .{ pfx, base });
        const wi = idx.get(w_names[i]) orelse return error.TensorNotFound;
        const si = idx.get(s_names[i]) orelse return error.TensorNotFound;
        const bi = idx.get(b_names[i]) orelse return error.TensorNotFound;
        const rows: usize = @intCast(wi.shape[0]);
        const this_k: i32 = @intCast(wi.shape[1] * 8);
        if (i == 0) {
            k = this_k;
            w_row_bytes = @intCast(wi.data_len / rows);
            s_row_bytes = @intCast(si.data_len / rows);
            b_row_bytes = @intCast(bi.data_len / rows);
        }
        total_n += rows;
        w_bytes += @intCast(wi.data_len);
        s_bytes += @intCast(si.data_len);
        b_bytes += @intCast(bi.data_len);
    }

    const final_n = if (pad_rows > total_n) pad_rows else total_n;
    const final_w_bytes = final_n * w_row_bytes;
    const final_s_bytes = final_n * s_row_bytes;
    const final_b_bytes = final_n * b_row_bytes;

    _ = resident;
    var w = try rt.allocBuf(final_w_bytes, false);
    errdefer rt.freeBuf(&w);
    var s = try rt.allocBuf(final_s_bytes, false);
    errdefer rt.freeBuf(&s);
    var b = try rt.allocBuf(final_b_bytes, false);
    errdefer rt.freeBuf(&b);

    try idx.loadConcatAxis0Into(pool, w_names[0..bases.len], w.bytes()[0..w_bytes]);
    try idx.loadConcatAxis0Into(pool, s_names[0..bases.len], s.bytes()[0..s_bytes]);
    try idx.loadConcatAxis0Into(pool, b_names[0..bases.len], b.bytes()[0..b_bytes]);
    if (final_w_bytes > w_bytes) @memset(w.bytes()[w_bytes..], 0);
    if (final_s_bytes > s_bytes) @memset(s.bytes()[s_bytes..], 0);
    if (final_b_bytes > b_bytes) @memset(b.bytes()[b_bytes..], 0);

    return .{ .w = w, .scales = s, .biases = b, .k = k, .n = @intCast(final_n) };
}

fn loadHc(
    rt: *MetalRuntime,
    idx: *const TensorIndex,
    pool: *FdPool,
    pfx: []const u8,
    base: []const u8,
    has_inject: bool,
) !NativeHc {
    var nb: [256]u8 = undefined;
    var hc_norm = try loadBuf(rt, idx, pool, try std.fmt.bufPrint(&nb, "{s}{s}.hc_norm.weight", .{ pfx, base }), true);
    errdefer rt.freeBuf(&hc_norm);

    const down_base = try std.fmt.bufPrint(&nb, "{s}.input_mix_weight_down", .{base});
    const pad_rows: usize = if (has_inject) 288 else 0;
    var down = try loadQ4ConcatAxis0(rt, idx, pool, pfx, &.{down_base}, pad_rows, true);
    errdefer down.deinit(rt);

    var ub: [256]u8 = undefined;
    const up_base = try std.fmt.bufPrint(&ub, "{s}.input_mix_weight_up", .{base});
    var up = try loadQ4(rt, idx, pool, pfx, up_base, true);
    errdefer up.deinit(rt);

    return .{ .hc_norm = hc_norm, .down = down, .up = up, .has_inject = has_inject };
}

fn loadPle(
    allocator: std.mem.Allocator,
    rt: *MetalRuntime,
    idx: *const TensorIndex,
    pool: *FdPool,
    cfg: *const Qwen4Config,
    pfx: []const u8,
    layer_idx: u32,
) !NativePle {
    // Reuse existing zero-MLX PleTableStore (on-demand pread + host scales/biases).
    const ple_head_dim: i32 = @intCast(cfg.ple_embed_dim / (cfg.heads_per_ngram * 2));
    var table_store = try ple_mod.PleTableStore.initFromNativeIndex(
        allocator,
        idx,
        pfx,
        layer_idx,
        0,
        cfg.vocab_size,
        cfg.ngram_vocab_size_base,
        cfg.ple_seed,
        cfg.heads_per_ngram,
        ple_head_dim,
        @intCast(cfg.quant_group_size),
        @intCast(cfg.quant_bits_default),
    );
    errdefer table_store.deinit();

    var nb: [256]u8 = undefined;
    var key_proj = try loadQ4(rt, idx, pool, pfx, try std.fmt.bufPrint(&nb, "model.layers.{d}.ple.key_proj", .{layer_idx}), true);
    errdefer key_proj.deinit(rt);
    var value_proj = try loadQ4(rt, idx, pool, pfx, try std.fmt.bufPrint(&nb, "model.layers.{d}.ple.value_proj", .{layer_idx}), true);
    errdefer value_proj.deinit(rt);
    var norm_key = try loadBuf(rt, idx, pool, try std.fmt.bufPrint(&nb, "{s}model.layers.{d}.ple.norm_key.weight", .{ pfx, layer_idx }), true);
    errdefer rt.freeBuf(&norm_key);
    var norm_query = try loadBuf(rt, idx, pool, try std.fmt.bufPrint(&nb, "{s}model.layers.{d}.ple.norm_query.weight", .{ pfx, layer_idx }), true);
    errdefer rt.freeBuf(&norm_query);
    var norm_conv = try loadBuf(rt, idx, pool, try std.fmt.bufPrint(&nb, "{s}model.layers.{d}.ple.norm_conv.weight", .{ pfx, layer_idx }), true);
    errdefer rt.freeBuf(&norm_conv);

    // Slice conv1d.weight [8192, 4, 1] bf16 -> 4 x [8192] bf16
    const hw: usize = @intCast(cfg.hyperWidth());
    const conv_name = try std.fmt.bufPrint(&nb, "{s}model.layers.{d}.ple.conv1d.weight", .{ pfx, layer_idx });
    const raw_conv = try allocator.alloc(u16, hw * 4);
    defer allocator.free(raw_conv);
    try idx.preadInto(pool, conv_name, std.mem.sliceAsBytes(raw_conv));

    var taps: [4]Buf = .{ .{}, .{}, .{}, .{} };
    errdefer for (&taps) |*t| rt.freeBuf(t);
    for (0..4) |j| {
        taps[j] = try rt.allocBuf(hw * 2, false);
        const dst = taps[j].asSlice(u16);
        for (0..hw) |ch| dst[ch] = raw_conv[ch * 4 + j];
    }

    return .{
        .table_store = table_store,
        .key_proj = key_proj,
        .value_proj = value_proj,
        .norm_key = norm_key,
        .norm_query = norm_query,
        .norm_conv = norm_conv,
        .conv_taps = taps,
    };
}

fn loadGdn(
    allocator: std.mem.Allocator,
    rt: *MetalRuntime,
    idx: *const TensorIndex,
    pool: *FdPool,
    cfg: *const Qwen4Config,
    pfx: []const u8,
    layer_idx: u32,
) !NativeGdn {
    var b0: [256]u8 = undefined;
    var b1: [256]u8 = undefined;
    var b2: [256]u8 = undefined;
    var b3: [256]u8 = undefined;
    const bases = [_][]const u8{
        try std.fmt.bufPrint(&b0, "model.layers.{d}.linear_attn.in_proj_qkv", .{layer_idx}),
        try std.fmt.bufPrint(&b1, "model.layers.{d}.linear_attn.in_proj_z", .{layer_idx}),
        try std.fmt.bufPrint(&b2, "model.layers.{d}.linear_attn.in_proj_a", .{layer_idx}),
        try std.fmt.bufPrint(&b3, "model.layers.{d}.linear_attn.in_proj_b", .{layer_idx}),
    };
    var in_proj_all = try loadQ4ConcatAxis0(rt, idx, pool, pfx, &bases, 0, true);
    errdefer in_proj_all.deinit(rt);

    var nb: [256]u8 = undefined;
    var out_proj = try loadQ4(rt, idx, pool, pfx, try std.fmt.bufPrint(&nb, "model.layers.{d}.linear_attn.out_proj", .{layer_idx}), true);
    errdefer out_proj.deinit(rt);

    const qkv_dim: usize = @intCast(cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 + cfg.linear_num_value_heads * cfg.linear_value_head_dim);
    const hv: usize = @intCast(cfg.linear_num_value_heads);

    // conv1d.weight [qkv_dim, 4, 1] bf16 -> [4, qkv_dim] f32
    var conv_w_f32 = try rt.allocBuf(4 * qkv_dim * @sizeOf(f32), false);
    errdefer rt.freeBuf(&conv_w_f32);
    {
        const cname = try std.fmt.bufPrint(&nb, "{s}model.layers.{d}.linear_attn.conv1d.weight", .{ pfx, layer_idx });
        const raw = try allocator.alloc(u16, qkv_dim * 4);
        defer allocator.free(raw);
        try idx.preadInto(pool, cname, std.mem.sliceAsBytes(raw));
        const dst = conv_w_f32.asSlice(f32);
        for (0..4) |j| {
            for (0..qkv_dim) |ch| {
                dst[j * qkv_dim + ch] = @bitCast(@as(u32, raw[ch * 4 + j]) << 16);
            }
        }
    }

    // neg_exp_a_log = -exp(f32(A_log))
    var neg_exp_a_log = try rt.allocBuf(hv * @sizeOf(f32), false);
    errdefer rt.freeBuf(&neg_exp_a_log);
    {
        const aname = try std.fmt.bufPrint(&nb, "{s}model.layers.{d}.linear_attn.A_log", .{ pfx, layer_idx });
        const dst = neg_exp_a_log.asSlice(f32);
        try idx.loadAsF32Into(pool, aname, dst, allocator);
        for (dst) |*v| v.* = -@exp(v.*);
    }

    // dt_bias as f32
    var dt_bias = try rt.allocBuf(hv * @sizeOf(f32), false);
    errdefer rt.freeBuf(&dt_bias);
    {
        const dname = try std.fmt.bufPrint(&nb, "{s}model.layers.{d}.linear_attn.dt_bias", .{ pfx, layer_idx });
        try idx.loadAsF32Into(pool, dname, dt_bias.asSlice(f32), allocator);
    }

    var norm_w = try loadBuf(rt, idx, pool, try std.fmt.bufPrint(&nb, "{s}model.layers.{d}.linear_attn.norm.weight", .{ pfx, layer_idx }), true);
    errdefer rt.freeBuf(&norm_w);

    return .{
        .in_proj_all = in_proj_all,
        .out_proj = out_proj,
        .conv_w_f32 = conv_w_f32,
        .neg_exp_a_log = neg_exp_a_log,
        .dt_bias = dt_bias,
        .norm_w = norm_w,
    };
}

fn loadFullAttn(
    allocator: std.mem.Allocator,
    rt: *MetalRuntime,
    idx: *const TensorIndex,
    pool: *FdPool,
    cfg: *const Qwen4Config,
    pfx: []const u8,
    layer_idx: u32,
    out_knorm_f32: ?*[128]f32,
) !NativeFullAttn {
    var b0: [256]u8 = undefined;
    var b1: [256]u8 = undefined;
    var b2: [256]u8 = undefined;
    var b3: [256]u8 = undefined;
    const bases = [_][]const u8{
        try std.fmt.bufPrint(&b0, "model.layers.{d}.self_attn.q_proj", .{layer_idx}),
        try std.fmt.bufPrint(&b1, "model.layers.{d}.self_attn.k_proj", .{layer_idx}),
        try std.fmt.bufPrint(&b2, "model.layers.{d}.self_attn.v_proj", .{layer_idx}),
        try std.fmt.bufPrint(&b3, "model.layers.{d}.self_attn.indexer.index_qk_proj", .{layer_idx}),
    };
    var qkv_idx_proj = try loadQ4ConcatAxis0(rt, idx, pool, pfx, &bases, 0, true);
    errdefer qkv_idx_proj.deinit(rt);

    var nb: [256]u8 = undefined;
    var o_proj = try loadQ4(rt, idx, pool, pfx, try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.o_proj", .{layer_idx}), true);
    errdefer o_proj.deinit(rt);

    var q_norm = try loadBuf(rt, idx, pool, try std.fmt.bufPrint(&nb, "{s}model.layers.{d}.self_attn.q_norm.weight", .{ pfx, layer_idx }), true);
    errdefer rt.freeBuf(&q_norm);
    var k_norm = try loadBuf(rt, idx, pool, try std.fmt.bufPrint(&nb, "{s}model.layers.{d}.self_attn.k_norm.weight", .{ pfx, layer_idx }), true);
    errdefer rt.freeBuf(&k_norm);
    var idx_q_norm = try loadBuf(rt, idx, pool, try std.fmt.bufPrint(&nb, "{s}model.layers.{d}.self_attn.indexer.q_layernorm.weight", .{ pfx, layer_idx }), true);
    errdefer rt.freeBuf(&idx_q_norm);

    if (out_knorm_f32) |kn_dst| {
        const kn_name = try std.fmt.bufPrint(&nb, "{s}model.layers.{d}.self_attn.indexer.k_layernorm.weight", .{ pfx, layer_idx });
        try idx.loadAsF32Into(pool, kn_name, kn_dst[0..128], allocator);
    }

    const idx_q_off: i32 = @intCast(cfg.num_attention_heads * cfg.head_dim * 2 + cfg.num_key_value_heads * cfg.head_dim * 2);
    const raw_k_off: i32 = idx_q_off + @as(i32, @intCast(cfg.indexer_n_heads * cfg.indexer_head_dim));

    return .{
        .qkv_idx_proj = qkv_idx_proj,
        .o_proj = o_proj,
        .q_norm = q_norm,
        .k_norm = k_norm,
        .idx_q_norm = idx_q_norm,
        .all_proj_cols = qkv_idx_proj.n,
        .idx_q_off = idx_q_off,
        .raw_k_off = raw_k_off,
    };
}

fn loadSwitchGateUp(
    allocator: std.mem.Allocator,
    rt: *MetalRuntime,
    idx: *const TensorIndex,
    pool: *FdPool,
    pfx: []const u8,
    layer_idx: u32,
) !NativeQ4 {
    // Concatenate [E, N_half, K_packed] gate_proj and up_proj along axis 1 -> [E, 2*N_half, K_packed].
    var gw_b: [256]u8 = undefined;
    var uw_b: [256]u8 = undefined;
    var gs_b: [256]u8 = undefined;
    var us_b: [256]u8 = undefined;
    var gb_b: [256]u8 = undefined;
    var ub_b: [256]u8 = undefined;

    const gw_n = try std.fmt.bufPrint(&gw_b, "{s}model.layers.{d}.mlp.switch_mlp.gate_proj.weight", .{ pfx, layer_idx });
    const uw_n = try std.fmt.bufPrint(&uw_b, "{s}model.layers.{d}.mlp.switch_mlp.up_proj.weight", .{ pfx, layer_idx });
    const gs_n = try std.fmt.bufPrint(&gs_b, "{s}model.layers.{d}.mlp.switch_mlp.gate_proj.scales", .{ pfx, layer_idx });
    const us_n = try std.fmt.bufPrint(&us_b, "{s}model.layers.{d}.mlp.switch_mlp.up_proj.scales", .{ pfx, layer_idx });
    const gb_n = try std.fmt.bufPrint(&gb_b, "{s}model.layers.{d}.mlp.switch_mlp.gate_proj.biases", .{ pfx, layer_idx });
    const ub_n = try std.fmt.bufPrint(&ub_b, "{s}model.layers.{d}.mlp.switch_mlp.up_proj.biases", .{ pfx, layer_idx });

    const gwi = idx.get(gw_n) orelse return error.TensorNotFound;
    if (gwi.shape.len != 3) return error.InvalidWeightShape;
    const e_cnt: usize = @intCast(gwi.shape[0]);
    const n_half: i32 = @intCast(gwi.shape[1]);
    const k: i32 = @intCast(gwi.shape[2] * 8);

    const concatAxis1 = struct {
        fn run(alloc: std.mem.Allocator, r: *MetalRuntime, ix: *const TensorIndex, pl: *FdPool, a_n: []const u8, b_n: []const u8, e: usize) !Buf {
            const ai = ix.get(a_n) orelse return error.TensorNotFound;
            const bi = ix.get(b_n) orelse return error.TensorNotFound;
            const a_len: usize = @intCast(ai.data_len);
            const b_len: usize = @intCast(bi.data_len);
            if (a_len != b_len) return error.UnexpectedTensorSize;
            const per_e = a_len / e;

            var dst = try r.allocBuf(a_len + b_len, false);
            errdefer r.freeBuf(&dst);

            const tmp_a = try alloc.alloc(u8, a_len);
            defer alloc.free(tmp_a);
            const tmp_b = try alloc.alloc(u8, b_len);
            defer alloc.free(tmp_b);
            try ix.preadInto(pl, a_n, tmp_a);
            try ix.preadInto(pl, b_n, tmp_b);

            const out_bytes = dst.bytes();
            for (0..e) |ei| {
                const dst_off = ei * 2 * per_e;
                @memcpy(out_bytes[dst_off .. dst_off + per_e], tmp_a[ei * per_e .. (ei + 1) * per_e]);
                @memcpy(out_bytes[dst_off + per_e .. dst_off + 2 * per_e], tmp_b[ei * per_e .. (ei + 1) * per_e]);
            }
            return dst;
        }
    }.run;

    var w = try concatAxis1(allocator, rt, idx, pool, gw_n, uw_n, e_cnt);
    errdefer rt.freeBuf(&w);
    var s = try concatAxis1(allocator, rt, idx, pool, gs_n, us_n, e_cnt);
    errdefer rt.freeBuf(&s);
    var b = try concatAxis1(allocator, rt, idx, pool, gb_n, ub_n, e_cnt);
    errdefer rt.freeBuf(&b);

    return .{ .w = w, .scales = s, .biases = b, .k = k, .n = n_half * 2 };
}

fn loadMoE(
    allocator: std.mem.Allocator,
    rt: *MetalRuntime,
    idx: *const TensorIndex,
    pool: *FdPool,
    pfx: []const u8,
    layer_idx: u32,
) !NativeMoE {
    var nb: [256]u8 = undefined;
    // Note: gate.weight is stored as [256, 2048] row-major bf16, which qwen4_verify.m reads directly.
    var router_w = try loadBuf(rt, idx, pool, try std.fmt.bufPrint(&nb, "{s}model.layers.{d}.mlp.gate.weight", .{ pfx, layer_idx }), true);
    errdefer rt.freeBuf(&router_w);

    var sw_gu = try loadSwitchGateUp(allocator, rt, idx, pool, pfx, layer_idx);
    errdefer sw_gu.deinit(rt);

    var sw_d = try loadQ4(rt, idx, pool, pfx, try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.switch_mlp.down_proj", .{layer_idx}), true);
    errdefer sw_d.deinit(rt);

    var b0: [256]u8 = undefined;
    var b1: [256]u8 = undefined;
    var b2: [256]u8 = undefined;
    const sh_bases = [_][]const u8{
        try std.fmt.bufPrint(&b0, "model.layers.{d}.mlp.shared_expert.gate_proj", .{layer_idx}),
        try std.fmt.bufPrint(&b1, "model.layers.{d}.mlp.shared_expert.up_proj", .{layer_idx}),
        try std.fmt.bufPrint(&b2, "model.layers.{d}.mlp.shared_expert_gate", .{layer_idx}),
    };
    var sh_gu = try loadQ4ConcatAxis0(rt, idx, pool, pfx, &sh_bases, 1056, true);
    errdefer sh_gu.deinit(rt);

    var sh_d = try loadQ4(rt, idx, pool, pfx, try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.shared_expert.down_proj", .{layer_idx}), true);
    errdefer sh_d.deinit(rt);

    return .{
        .router_w_bf16 = router_w,
        .sw_gate_up = sw_gu,
        .sw_down = sw_d,
        .sh_gate_up = sh_gu,
        .sh_down = sh_d,
    };
}
