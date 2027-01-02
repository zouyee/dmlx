// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

//! Zero-MLX native DFlash2 / DSpine drafter loader and KV-ring manager shared
//! across all native Metal model runners (`qwen4`, `qwen38`, `gemma4`,
//! `muse_glimmer`, `inkling2`).

const std = @import("std");
const rt_mod = @import("../../metal_infer/metal_runtime.zig");
const df2_nv = @import("../../metal_infer/dflash2_native.zig");
const q38_nv = @import("../../metal_infer/qwen38_verify.zig");
const st_mod = @import("../../native_loader/safetensors.zig");
const draft_tree = @import("draft_tree.zig");
const nw = @import("native_weights.zig");
const parallel_load = @import("parallel_load.zig");
const state_slab = @import("state_slab.zig");
const spec_common = @import("speculative_common.zig");
const memory = @import("../../memory.zig");

const Buf = rt_mod.Buf;
const MetalRuntime = rt_mod.MetalRuntime;
const TensorIndex = st_mod.TensorIndex;
const FdPool = st_mod.FdPool;
const NativeQ4 = nw.NativeQ4For(q38_nv.Qwen38Q4View);

const RING_CAPACITY: i32 = 2048;

const NativeConv = struct {
    base_kernel: Buf = .{},
    kernel_proj: NativeQ4 = .{},

    fn deinit(self: *NativeConv, rt: *MetalRuntime) void {
        rt.freeBuf(&self.base_kernel);
        self.kernel_proj.deinit(rt);
    }

    fn toDesc(self: *const NativeConv) df2_nv.DFlash2ConvDesc {
        return .{
            .base_kernel_bf16 = .{ .ptr = self.base_kernel.constPtr(), .nbytes = self.base_kernel.nbytes() },
            .kernel_proj = self.kernel_proj.toView(),
        };
    }
};

const NativeDf2Layer = struct {
    input_ln_f32: Buf = .{},
    post_attn_ln_f32: Buf = .{},
    q_proj: NativeQ4 = .{},
    k_proj: NativeQ4 = .{},
    v_proj: NativeQ4 = .{},
    o_proj: NativeQ4 = .{},
    q_norm_f32: Buf = .{},
    k_norm_f32: Buf = .{},
    attn_conv: NativeConv = .{},
    mlp_conv: NativeConv = .{},
    gate_proj: NativeQ4 = .{},
    up_proj: NativeQ4 = .{},
    down_proj: NativeQ4 = .{},

    fn deinit(self: *NativeDf2Layer, rt: *MetalRuntime) void {
        nw.releaseOwnedMetalFields(self, rt);
    }

    fn toDesc(self: *const NativeDf2Layer) df2_nv.DFlash2LayerDesc {
        return .{
            .input_ln_f32 = .{ .ptr = self.input_ln_f32.constPtr(), .nbytes = self.input_ln_f32.nbytes() },
            .post_attn_ln_f32 = .{ .ptr = self.post_attn_ln_f32.constPtr(), .nbytes = self.post_attn_ln_f32.nbytes() },
            .q_proj = self.q_proj.toView(),
            .k_proj = self.k_proj.toView(),
            .v_proj = self.v_proj.toView(),
            .o_proj = self.o_proj.toView(),
            .q_norm_f32 = .{ .ptr = self.q_norm_f32.constPtr(), .nbytes = self.q_norm_f32.nbytes() },
            .k_norm_f32 = .{ .ptr = self.k_norm_f32.constPtr(), .nbytes = self.k_norm_f32.nbytes() },
            .attn_conv = self.attn_conv.toDesc(),
            .mlp_conv = self.mlp_conv.toDesc(),
            .gate_proj = self.gate_proj.toView(),
            .up_proj = self.up_proj.toView(),
            .down_proj = self.down_proj.toView(),
        };
    }
};

pub const TargetSpec = struct {
    vocab_size: i32,
    vocab_split: i32 = 0,
    vocab_trail: i32 = 0,
    subset_split: i32 = 0,
    vocab_tiers: [4]i32 = .{ 0, 0, 0, 0 },
    softcap_after: i32 = 0,
    final_logit_softcap: f32 = 0.0,
    output_multiplier: f32 = 1.0,
    draft_bits: i32 = 4,
    embed_scale: f32 = 1.0,
    embed_tied_q4: bool = false,
    embed_q4: q38_nv.Qwen38Q4View = .{ .w = .{ .ptr = null, .nbytes = 0 }, .scales = .{ .ptr = null, .nbytes = 0 }, .biases = .{ .ptr = null, .nbytes = 0 }, .k = 0, .n = 0 },
    embed_bf16: q38_nv.Qwen38TensorView = .{ .ptr = null, .nbytes = 0 },
    embed_norm_f32: q38_nv.Qwen38TensorView = .{ .ptr = null, .nbytes = 0 },
    lm_head: q38_nv.Qwen38Q4View,
    shared_verify_eng: ?*q38_nv.Qwen38NativeEngine = null,
};

pub const Qwen4NativeDFlash2 = struct {
    pub const ring_capacity: usize = RING_CAPACITY;
    allocator: std.mem.Allocator,
    rt: *MetalRuntime,
    cfg: draft_tree.DFlash2Config,
    is_dspine: bool = false,
    eng: *df2_nv.DFlash2NativeEngine,

    // Weight storage (zero MLX)
    fc: NativeQ4,
    hidden_norm_f32: Buf,
    norm_f32: Buf,
    selector_hp: NativeQ4 = .{},
    predecessor_cb: Buf = .{},
    successor_cb: Buf = .{},
    // Optional DSpine bridge storage (populated when `is_dspine == true`)
    ds_codebook: Buf = .{},
    ds_read_w: [5]Buf = .{ .{}, .{}, .{}, .{}, .{} },
    ds_write_w: [5]Buf = .{ .{}, .{}, .{}, .{}, .{} },
    ds_packed_w: Buf = .{},
    ds_pg_pv_w: Buf = .{},
    ds_gate_bias_f32: Buf = .{},
    layers: [5]NativeDf2Layer,

    // 5-layer BF16 KV ring slots (slot 0 eager, slots 1..15 lazy for continuous batching)
    rings: [16]?Df2RingSlot = .{null} ** 16,
    subset_split: i32 = 0,
    vocab_trail: i32 = 0,
    vocab_tiers: [4]i32 = .{ 0, 0, 0, 0 },
    min_draft_log_prob: f32 = -std.math.inf(f32),
    cost_model: draft_tree.VerifyCostModel = .{},
    online_cal: draft_tree.OnlineDraftCalibrator = .{},
    last_q_raw: [32]f32 = .{0.0} ** 32,
    last_cap: [32]f32 = .{1.0} ** 32,
    last_draft_len: usize = 0,
    // Single-CB deferred observe -> draft latch (slot 0): fuses round t's observe_decode
    // with round t+1's draft_front_n inside ONE Metal CB when no bypass or reset intervenes.
    pending_obs_tap: ?*const anyopaque = null,
    pending_obs_rows: i32 = 0,
    pending_obs_path: [32]i32 = .{0} ** 32,
    pending_obs_len: usize = 0,
    fused_obs_draft: bool = true,

    pub const Df2RingSlot = struct {
        ring_k: [5]Buf,
        ring_v: [5]Buf,
        ring_fed: i64 = 0,
        ring_write: i32 = 0,
        use_subset: bool = false,
        subset_oob_cnt: u32 = 0,
        recent_anchors: [16]u32 = .{0} ** 16,
        recent_len: usize = 0,
        recent_idx: usize = 0,

        fn init(rt: *MetalRuntime, n_kv: usize, hd: usize, use_subset: bool, zero_init: bool) !Df2RingSlot {
            const ring_bytes = n_kv * @as(usize, RING_CAPACITY) * hd * @sizeOf(u16);
            var rk: [5]Buf = @splat(.{});
            var rv: [5]Buf = @splat(.{});
            errdefer {
                for (&rk) |*b| rt.freeBuf(b);
                for (&rv) |*b| rt.freeBuf(b);
            }
            for (0..5) |li| {
                rk[li] = try rt.allocBuf(ring_bytes, zero_init);
                rv[li] = try rt.allocBuf(ring_bytes, zero_init);
            }
            return .{
                .ring_k = rk,
                .ring_v = rv,
                .use_subset = use_subset,
            };
        }

        fn deinit(self: *Df2RingSlot, rt: *MetalRuntime) void {
            for (&self.ring_k) |*b| rt.freeBuf(b);
            for (&self.ring_v) |*b| rt.freeBuf(b);
        }

        fn ringViews(self: *const Df2RingSlot) [5]df2_nv.DFlash2RingLayerView {
            var views: [5]df2_nv.DFlash2RingLayerView = undefined;
            for (0..5) |li| {
                views[li] = .{
                    .k_ptr = self.ring_k[li].ptr(),
                    .v_ptr = self.ring_v[li].ptr(),
                    .nbytes = self.ring_k[li].nbytes(),
                };
            }
            return views;
        }
    };

    inline fn slot0(self: *Qwen4NativeDFlash2) *Df2RingSlot {
        return &self.rings[0].?;
    }

    pub fn ringTotalBytes(self: *const Qwen4NativeDFlash2) usize {
        return 5 * 2 * self.rings[0].?.ring_k[0].nbytes();
    }

    fn noteSubsetOob(self: *const Qwen4NativeDFlash2, r: *Df2RingSlot, anchor: u32) void {
        if (self.subset_split > 0 and anchor >= @as(u32, @intCast(self.subset_split)) and anchor < @as(u32, @intCast(self.vocab_trail))) {
            r.subset_oob_cnt += 1;
            if (r.subset_oob_cnt >= 3) r.use_subset = false;
        }
    }

    fn recordAnchorAndSelectSplit(self: *const Qwen4NativeDFlash2, r: *Df2RingSlot, anchor: u32) i32 {
        if (self.subset_split <= 0) return 0;
        const profile: ?spec_common.VocabSplitProfile = if (self.vocab_tiers[0] > 0)
            .{ .tiers = self.vocab_tiers, .trail = self.vocab_trail }
        else if (self.vocab_trail == spec_common.vocab_trail)
            spec_common.qwen_vocab_profile
        else
            null;
        if (profile) |p| {
            const split = spec_common.selectVocabSplitForProfile(p, anchor, r.recent_anchors[0..r.recent_len]);
            r.recent_anchors[r.recent_idx] = anchor;
            r.recent_idx = (r.recent_idx + 1) % r.recent_anchors.len;
            if (r.recent_len < r.recent_anchors.len) r.recent_len += 1;
            return split;
        }
        self.noteSubsetOob(r, anchor);
        return if (r.use_subset) self.subset_split else 0;
    }

    fn mergeBatchVocabSplit(cur: i32, next: i32) i32 {
        if (cur == 0 or next == 0) return 0;
        return @max(cur, next);
    }

    pub fn initWithTargetSpec(
        allocator: std.mem.Allocator,
        rt: *MetalRuntime,
        drafter_dir: []const u8,
        target: TargetSpec,
    ) !*Qwen4NativeDFlash2 {
        const cfg_path = try std.fs.path.join(allocator, &.{ drafter_dir, "config.json" });
        defer allocator.free(cfg_path);
        const cfg_bytes = try nw.readFileAlloc(allocator, cfg_path);
        defer allocator.free(cfg_bytes);

        const is_dspine = draft_tree.isDSpineConfig(allocator, cfg_bytes);
        var ds_cfg_opt: ?draft_tree.DSpineConfig = null;
        const cfg: draft_tree.DFlash2Config = if (is_dspine) blk_cfg: {
            const dsc = try draft_tree.DSpineConfig.parse(allocator, cfg_bytes);
            ds_cfg_opt = dsc;
            break :blk_cfg .{
                .hidden_size = dsc.hidden_size,
                .intermediate_size = dsc.intermediate_size,
                .num_hidden_layers = dsc.num_hidden_layers,
                .num_attention_heads = dsc.num_attention_heads,
                .num_key_value_heads = dsc.num_key_value_heads,
                .head_dim = dsc.head_dim,
                .vocab_size = dsc.vocab_size,
                .rms_norm_eps = dsc.rms_norm_eps,
                .rope_theta = dsc.rope_theta,
                .sliding_window = dsc.sliding_window,
                .block_size = dsc.block_size,
                .mask_token_id = dsc.mask_token_id,
                .target_layer_ids = dsc.target_layer_ids,
                .target_layer_count = dsc.target_layer_count,
                .num_target_layers = 0,
                .conv_kernel_size = 0,
                .conv_group_size = 0,
                .selector_rank = 0,
                .selector_top_k = dsc.head_topk,
                .final_logit_softcapping = dsc.final_logit_softcapping,
            };
        } else try draft_tree.DFlash2Config.parse(allocator, cfg_bytes);

        if (cfg.num_hidden_layers != 5 or (cfg.head_dim != 128 and cfg.head_dim != 256) or (cfg.block_size != 8 and cfg.block_size != 16)) {
            return error.UnsupportedDFlash2Shape;
        }

        var idx = try st_mod.buildIndex(allocator, drafter_dir);
        defer idx.deinit();
        var pool = FdPool.init(allocator);
        defer pool.deinit();

        const self = try allocator.create(Qwen4NativeDFlash2);
        errdefer allocator.destroy(self);

        // Native DSpine Metal engine expects affine Q4 backbone + BF16 bridge.
        // Overlap `fc` + norms + selector/bridge loading & CPU quantization with all 5 layers.
        const dbits: u8 = if (is_dspine) 4 else if (target.draft_bits == 8) 8 else 4;
        var fc: NativeQ4 = .{};
        errdefer fc.deinit(rt);
        var hidden_norm_f32: Buf = .{};
        errdefer rt.freeBuf(&hidden_norm_f32);
        var norm_f32: Buf = .{};
        errdefer rt.freeBuf(&norm_f32);
        var selector_hp: NativeQ4 = .{};
        errdefer selector_hp.deinit(rt);
        var predecessor_cb: Buf = .{};
        errdefer rt.freeBuf(&predecessor_cb);
        var successor_cb: Buf = .{};
        errdefer rt.freeBuf(&successor_cb);
        var ds_codebook: Buf = .{};
        errdefer rt.freeBuf(&ds_codebook);
        var ds_read_w: [5]Buf = .{ .{}, .{}, .{}, .{}, .{} };
        errdefer for (&ds_read_w) |*b| rt.freeBuf(b);
        var ds_write_w: [5]Buf = .{ .{}, .{}, .{}, .{}, .{} };
        errdefer for (&ds_write_w) |*b| rt.freeBuf(b);
        var ds_packed_w: Buf = .{};
        errdefer rt.freeBuf(&ds_packed_w);
        var ds_pg_pv_w: Buf = .{};
        errdefer rt.freeBuf(&ds_pg_pv_w);
        var ds_gate_bias_f32: Buf = .{};
        errdefer rt.freeBuf(&ds_gate_bias_f32);
        var layers: [5]NativeDf2Layer = .{ .{}, .{}, .{}, .{}, .{} };
        errdefer for (&layers) |*l| l.deinit(rt);

        {
            const LoadCtx = struct {
                alloc: std.mem.Allocator,
                rt: *MetalRuntime,
                idx: *const TensorIndex,
                pool: *FdPool,
                bits: u8,
                dspine: bool,
                out_mult: f32,
                fc: *NativeQ4,
                hidden_norm_f32: *Buf,
                norm_f32: *Buf,
                selector_hp: *NativeQ4,
                predecessor_cb: *Buf,
                successor_cb: *Buf,
                ds_codebook: *Buf,
                ds_read_w: *[5]Buf,
                ds_write_w: *[5]Buf,
                ds_packed_w: *Buf,
                ds_pg_pv_w: *Buf,
                ds_gate_bias_f32: *Buf,
                layers: *[5]NativeDf2Layer,

                fn runTask(ctx: *const @This(), task: usize) !void {
                    if (task < 5) {
                        const li = task;
                        var nb: [256]u8 = undefined;
                        var l: NativeDf2Layer = .{};
                        errdefer l.deinit(ctx.rt);
                        l.input_ln_f32 = try loadAsF32Buf(ctx.alloc, ctx.rt, ctx.idx, ctx.pool, try std.fmt.bufPrint(&nb, "layers.{d}.input_layernorm.weight", .{li}));
                        l.post_attn_ln_f32 = try loadAsF32Buf(ctx.alloc, ctx.rt, ctx.idx, ctx.pool, try std.fmt.bufPrint(&nb, "layers.{d}.post_attention_layernorm.weight", .{li}));
                        l.q_proj = try loadBf16Quantized(ctx.alloc, ctx.rt, ctx.idx, ctx.pool, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj.weight", .{li}), ctx.bits);
                        l.k_proj = try loadBf16Quantized(ctx.alloc, ctx.rt, ctx.idx, ctx.pool, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj.weight", .{li}), ctx.bits);
                        l.v_proj = try loadBf16Quantized(ctx.alloc, ctx.rt, ctx.idx, ctx.pool, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj.weight", .{li}), ctx.bits);
                        l.o_proj = try loadBf16Quantized(ctx.alloc, ctx.rt, ctx.idx, ctx.pool, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.o_proj.weight", .{li}), ctx.bits);
                        l.q_norm_f32 = try loadAsF32Buf(ctx.alloc, ctx.rt, ctx.idx, ctx.pool, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_norm.weight", .{li}));
                        l.k_norm_f32 = try loadAsF32Buf(ctx.alloc, ctx.rt, ctx.idx, ctx.pool, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_norm.weight", .{li}));
                        if (!ctx.dspine) {
                            l.attn_conv.base_kernel = try loadRawBuf(ctx.rt, ctx.idx, ctx.pool, try std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.base_kernel", .{li}));
                            l.attn_conv.kernel_proj = try loadBf16Quantized(ctx.alloc, ctx.rt, ctx.idx, ctx.pool, try std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.kernel_projection.weight", .{li}), ctx.bits);
                            l.mlp_conv.base_kernel = try loadRawBuf(ctx.rt, ctx.idx, ctx.pool, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.base_kernel", .{li}));
                            l.mlp_conv.kernel_proj = try loadBf16Quantized(ctx.alloc, ctx.rt, ctx.idx, ctx.pool, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.kernel_projection.weight", .{li}), ctx.bits);
                        }
                        l.gate_proj = try loadBf16Quantized(ctx.alloc, ctx.rt, ctx.idx, ctx.pool, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.gate_proj.weight", .{li}), ctx.bits);
                        l.up_proj = try loadBf16Quantized(ctx.alloc, ctx.rt, ctx.idx, ctx.pool, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.up_proj.weight", .{li}), ctx.bits);
                        l.down_proj = try loadBf16Quantized(ctx.alloc, ctx.rt, ctx.idx, ctx.pool, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.down_proj.weight", .{li}), ctx.bits);
                        ctx.layers[li] = l;
                        return;
                    }
                    ctx.fc.* = try loadBf16Quantized(ctx.alloc, ctx.rt, ctx.idx, ctx.pool, "fc.weight", ctx.bits);
                    ctx.hidden_norm_f32.* = try loadAsF32Buf(ctx.alloc, ctx.rt, ctx.idx, ctx.pool, "hidden_norm.weight");
                    ctx.norm_f32.* = try loadAsF32Buf(ctx.alloc, ctx.rt, ctx.idx, ctx.pool, "norm.weight");
                    if (ctx.out_mult != 1.0) {
                        for (ctx.norm_f32.asSlice(f32)) |*v| v.* *= ctx.out_mult;
                    }
                    if (ctx.dspine) {
                        ctx.ds_codebook.* = try loadRawBuf(ctx.rt, ctx.idx, ctx.pool, "selected_prefix_bridge.codebook");
                        ctx.ds_gate_bias_f32.* = try loadAsF32Buf(ctx.alloc, ctx.rt, ctx.idx, ctx.pool, "selected_prefix_bridge.gate.bias");
                        {
                            const early_info = ctx.idx.get("selected_prefix_bridge.early_read_weights") orelse return error.TensorNotFound;
                            const early_raw = try ctx.alloc.alloc(u8, @intCast(early_info.data_len));
                            defer ctx.alloc.free(early_raw);
                            try ctx.idx.preadInto(ctx.pool, "selected_prefix_bridge.early_read_weights", early_raw);
                            const slice_bytes = early_raw.len / 4;
                            for (0..4) |li| {
                                ctx.ds_read_w[li] = try ctx.rt.allocBuf(slice_bytes, false);
                                @memcpy(ctx.ds_read_w[li].bytes(), early_raw[li * slice_bytes .. (li + 1) * slice_bytes]);
                            }
                            ctx.ds_read_w[4] = try loadRawBuf(ctx.rt, ctx.idx, ctx.pool, "selected_prefix_bridge.read_weight");
                        }
                        {
                            const fw_info = ctx.idx.get("selected_prefix_bridge.feature_write_weights") orelse return error.TensorNotFound;
                            const fw_raw = try ctx.alloc.alloc(u8, @intCast(fw_info.data_len));
                            defer ctx.alloc.free(fw_raw);
                            try ctx.idx.preadInto(ctx.pool, "selected_prefix_bridge.feature_write_weights", fw_raw);
                            const slice_bytes = fw_raw.len / 5;
                            for (0..5) |li| {
                                ctx.ds_write_w[li] = try ctx.rt.allocBuf(slice_bytes, false);
                                @memcpy(ctx.ds_write_w[li].bytes(), fw_raw[li * slice_bytes .. (li + 1) * slice_bytes]);
                            }
                        }
                        const gw_info = ctx.idx.get("selected_prefix_bridge.gate.weight") orelse return error.TensorNotFound;
                        const part_bytes: usize = @intCast(gw_info.data_len);
                        ctx.ds_packed_w.* = try ctx.rt.allocBuf(3 * part_bytes, false);
                        ctx.ds_pg_pv_w.* = try ctx.rt.allocBuf(2 * part_bytes, false);
                        try ctx.idx.loadConcatAxis0Into(ctx.pool, &.{
                            "selected_prefix_bridge.gate.weight",
                            "selected_prefix_bridge.predecessor_gate.weight",
                            "selected_prefix_bridge.prev.weight",
                        }, ctx.ds_packed_w.bytes());
                        @memcpy(ctx.ds_pg_pv_w.bytes(), ctx.ds_packed_w.bytes()[part_bytes .. 3 * part_bytes]);
                    } else {
                        ctx.selector_hp.* = try loadBf16Quantized(ctx.alloc, ctx.rt, ctx.idx, ctx.pool, "candidate_selector.hidden_projection.weight", ctx.bits);
                        ctx.predecessor_cb.* = try loadRawBuf(ctx.rt, ctx.idx, ctx.pool, "candidate_selector.predecessor_codebook");
                        ctx.successor_cb.* = try loadRawBuf(ctx.rt, ctx.idx, ctx.pool, "candidate_selector.successor_codebook");
                    }
                }
            };
            const lctx = LoadCtx{
                .alloc = allocator,
                .rt = rt,
                .idx = &idx,
                .pool = &pool,
                .bits = dbits,
                .dspine = is_dspine,
                .out_mult = target.output_multiplier,
                .fc = &fc,
                .hidden_norm_f32 = &hidden_norm_f32,
                .norm_f32 = &norm_f32,
                .selector_hp = &selector_hp,
                .predecessor_cb = &predecessor_cb,
                .successor_cb = &successor_cb,
                .ds_codebook = &ds_codebook,
                .ds_read_w = &ds_read_w,
                .ds_write_w = &ds_write_w,
                .ds_packed_w = &ds_packed_w,
                .ds_pg_pv_w = &ds_pg_pv_w,
                .ds_gate_bias_f32 = &ds_gate_bias_f32,
                .layers = &layers,
            };
            // On <=36 GiB Macs, quantizing a BF16 drafter across 6 parallel threads spikes
            // transient CPU heap by 1-2 GiB, pushing the just-loaded target model into macOS
            // VM compression / SSD swapouts during warmup.
            const sys_ram = memory.getSystemMemoryBytes();
            const limit: usize = if (sys_ram > 0 and sys_ram <= 36 * 1024 * 1024 * 1024) 1 else 6;
            try parallel_load.parallelForCapped(6, 6, limit, &lctx, LoadCtx.runTask);
        }

        var ring0 = try Df2RingSlot.init(rt, cfg.num_key_value_heads, cfg.head_dim, target.subset_split > 0, false);
        errdefer ring0.deinit(rt);

        var layer_descs: [5]df2_nv.DFlash2LayerDesc = undefined;
        for (0..5) |li| layer_descs[li] = layers[li].toDesc();

        var bdesc: df2_nv.DSpineBridgeDesc = std.mem.zeroes(df2_nv.DSpineBridgeDesc);
        if (ds_cfg_opt) |dsc| {
            bdesc = .{
                .code_size = @intCast(dsc.code_size),
                .rank = @intCast(dsc.rank),
                .codebook = .{ .ptr = ds_codebook.constPtr(), .nbytes = ds_codebook.nbytes() },
                .packed_w = .{ .ptr = ds_packed_w.constPtr(), .nbytes = ds_packed_w.nbytes() },
                .pg_pv_w = .{ .ptr = ds_pg_pv_w.constPtr(), .nbytes = ds_pg_pv_w.nbytes() },
                .gate_bias_f32 = .{ .ptr = ds_gate_bias_f32.constPtr(), .nbytes = ds_gate_bias_f32.nbytes() },
            };
            for (0..5) |li| {
                bdesc.read_w[li] = .{ .ptr = ds_read_w[li].constPtr(), .nbytes = ds_read_w[li].nbytes() };
                bdesc.write_w[li] = .{ .ptr = ds_write_w[li].constPtr(), .nbytes = ds_write_w[li].nbytes() };
            }
        }

        const desc: df2_nv.DFlash2ModelDesc = .{
            .num_layers = 5,
            .hidden_size = @intCast(cfg.hidden_size),
            .intermediate_size = @intCast(cfg.intermediate_size),
            .num_heads = @intCast(cfg.num_attention_heads),
            .num_kv_heads = @intCast(cfg.num_key_value_heads),
            .head_dim = @intCast(cfg.head_dim),
            .vocab_size = target.vocab_size,
            .block_size = @intCast(cfg.block_size),
            .conv_kernel_size = @intCast(cfg.conv_kernel_size),
            .conv_group_size = @intCast(cfg.conv_group_size),
            .selector_rank = @intCast(cfg.selector_rank),
            .selector_top_k = @intCast(cfg.selector_top_k),
            .vocab_split = target.vocab_split,
            .vocab_trail = target.vocab_trail,
            .rope_theta = cfg.rope_theta,
            .rms_norm_eps = cfg.rms_norm_eps,
            .final_logit_softcap = if (cfg.final_logit_softcapping > 0) cfg.final_logit_softcapping else target.final_logit_softcap,
            .softcap_after = target.softcap_after,
            .draft_bits = @intCast(dbits),
            .is_dspine = if (is_dspine) 1 else 0,
            .embed_bf16 = target.embed_bf16,
            .embed_norm_bf16 = target.embed_norm_f32,
            .fc = fc.toView(),
            .hidden_norm_f32 = .{ .ptr = hidden_norm_f32.constPtr(), .nbytes = hidden_norm_f32.nbytes() },
            .norm_f32 = .{ .ptr = norm_f32.constPtr(), .nbytes = norm_f32.nbytes() },
            .lm_head = target.lm_head,
            .selector_hp = selector_hp.toView(),
            .layers = &layer_descs,
            .shared_verify_eng = target.shared_verify_eng,
            .dspine_bridge = bdesc,
            .runtime = @ptrCast(rt.handle),
            .embed_scale = target.embed_scale,
            .embed_tied_q4 = if (target.embed_tied_q4) 1 else 0,
            .embed_q4 = target.embed_q4,
        };

        const eng = df2_nv.dflash2_native_create(&desc) orelse return error.DFlash2NativeCreateFailed;

        self.* = .{
            .allocator = allocator,
            .rt = rt,
            .cfg = cfg,
            .is_dspine = is_dspine,
            .eng = eng,
            .fc = fc,
            .hidden_norm_f32 = hidden_norm_f32,
            .norm_f32 = norm_f32,
            .selector_hp = selector_hp,
            .predecessor_cb = predecessor_cb,
            .successor_cb = successor_cb,
            .ds_codebook = ds_codebook,
            .ds_read_w = ds_read_w,
            .ds_write_w = ds_write_w,
            .ds_packed_w = ds_packed_w,
            .ds_pg_pv_w = ds_pg_pv_w,
            .ds_gate_bias_f32 = ds_gate_bias_f32,
            .layers = layers,
            .rings = blk_r: {
                var rs: [16]?Df2RingSlot = .{null} ** 16;
                rs[0] = ring0;
                break :blk_r rs;
            },
            .subset_split = target.subset_split,
            .vocab_trail = target.vocab_trail,
            .vocab_tiers = target.vocab_tiers,
            .fused_obs_draft = true,
        };
        return self;
    }

    pub fn deinit(self: *Qwen4NativeDFlash2) void {
        self.pending_obs_len = 0;
        self.pending_obs_tap = null;
        df2_nv.dflash2_native_sync(self.eng);
        df2_nv.dflash2_native_destroy(self.eng);
        for (&self.rings) |*er| {
            if (er.*) |*slot| slot.deinit(self.rt);
        }
        for (&self.layers) |*l| l.deinit(self.rt);
        self.rt.freeBuf(&self.ds_gate_bias_f32);
        self.rt.freeBuf(&self.ds_pg_pv_w);
        self.rt.freeBuf(&self.ds_packed_w);
        for (&self.ds_write_w) |*b| self.rt.freeBuf(b);
        for (&self.ds_read_w) |*b| self.rt.freeBuf(b);
        self.rt.freeBuf(&self.ds_codebook);
        self.rt.freeBuf(&self.successor_cb);
        self.rt.freeBuf(&self.predecessor_cb);
        self.selector_hp.deinit(self.rt);
        self.rt.freeBuf(&self.norm_f32);
        self.rt.freeBuf(&self.hidden_norm_f32);
        self.fc.deinit(self.rt);
        self.allocator.destroy(self);
    }

    pub const RingSnapshot = struct {
        ring_k: [5][]u8 = .{&.{}} ** 5,
        ring_v: [5][]u8 = .{&.{}} ** 5,
        ring_fed: i64 = 0,
        ring_write: i32 = 0,

        pub fn byteSize(self: *const RingSnapshot) usize {
            var total: usize = 0;
            for (self.ring_k) |b| total += b.len;
            for (self.ring_v) |b| total += b.len;
            return total;
        }

        pub fn deinit(self: *RingSnapshot, allocator: std.mem.Allocator) void {
            for (&self.ring_k) |*b| {
                if (b.len > 0) allocator.free(b.*);
                b.* = &.{};
            }
            for (&self.ring_v) |*b| {
                if (b.len > 0) allocator.free(b.*);
                b.* = &.{};
            }
            self.ring_fed = 0;
            self.ring_write = 0;
        }
    };

    /// Capture an isolated host-memory snapshot of `slot`'s DFlash2/DSpine KV ring.
    /// Compresses only the active prefix (`min(ring_fed, RING_CAPACITY)`) per head
    /// using per-row symmetric INT8 (SQ8, ~2x smaller than full BF16, 0 B when empty).
    pub fn captureRing(self: *Qwen4NativeDFlash2, allocator: std.mem.Allocator, slot: usize) !RingSnapshot {
        self.sync();
        const r = try self.ensureSlot(slot);
        var snap = RingSnapshot{};
        errdefer snap.deinit(allocator);
        const active_rows: usize = @intCast(@min(@max(r.ring_fed, 0), @as(i64, RING_CAPACITY)));
        const n_kv: usize = self.cfg.num_key_value_heads;
        const hd: usize = self.cfg.head_dim;
        const stride_bytes: usize = @as(usize, RING_CAPACITY) * hd * @sizeOf(u16);
        const used_bytes: usize = active_rows * hd * @sizeOf(u16);
        if (active_rows > 0) {
            for (0..5) |li| {
                snap.ring_k[li] = try state_slab.quantizeStridedBf16HeadsToInt8(
                    allocator,
                    @ptrCast(r.ring_k[li].constPtr().?),
                    stride_bytes,
                    n_kv,
                    used_bytes,
                    hd,
                );
                snap.ring_v[li] = try state_slab.quantizeStridedBf16HeadsToInt8(
                    allocator,
                    @ptrCast(r.ring_v[li].constPtr().?),
                    stride_bytes,
                    n_kv,
                    used_bytes,
                    hd,
                );
            }
        }
        snap.ring_fed = r.ring_fed;
        snap.ring_write = r.ring_write;
        return snap;
    }

    /// Restore a previously captured `RingSnapshot` (active-region SQ8 or legacy raw BF16) into `slot`.
    pub fn restoreRing(self: *Qwen4NativeDFlash2, slot: usize, snap: *const RingSnapshot) !void {
        if (snap.ring_fed < 0 or snap.ring_fed > std.math.maxInt(i32)) return error.DFlash2SnapshotMismatch;
        if (snap.ring_write < 0 or snap.ring_write >= ring_capacity) return error.DFlash2SnapshotMismatch;
        self.sync();
        const r = try self.ensureSlot(slot);
        const active_rows: usize = @intCast(@min(snap.ring_fed, @as(i64, RING_CAPACITY)));
        const n_kv: usize = self.cfg.num_key_value_heads;
        const hd: usize = self.cfg.head_dim;
        const stride_bytes: usize = @as(usize, RING_CAPACITY) * hd * @sizeOf(u16);
        const used_bytes: usize = active_rows * hd * @sizeOf(u16);
        for (0..5) |li| {
            const kb = snap.ring_k[li];
            const vb = snap.ring_v[li];
            if (active_rows == 0 and kb.len == 0 and vb.len == 0) continue;
            if (kb.len == r.ring_k[li].nbytes() and vb.len == r.ring_v[li].nbytes()) {
                @memcpy(@as([*]u8, @ptrCast(r.ring_k[li].ptr().?))[0..kb.len], kb);
                @memcpy(@as([*]u8, @ptrCast(r.ring_v[li].ptr().?))[0..vb.len], vb);
            } else if (active_rows > 0 and state_slab.isSq8Encoded(kb) and state_slab.isSq8Encoded(vb)) {
                state_slab.dequantizeInt8ToStridedBf16Heads(kb, @ptrCast(r.ring_k[li].ptr().?), stride_bytes, n_kv, used_bytes) catch return error.DFlash2SnapshotMismatch;
                state_slab.dequantizeInt8ToStridedBf16Heads(vb, @ptrCast(r.ring_v[li].ptr().?), stride_bytes, n_kv, used_bytes) catch return error.DFlash2SnapshotMismatch;
            } else {
                return error.DFlash2SnapshotMismatch;
            }
        }
        r.ring_fed = snap.ring_fed;
        r.ring_write = snap.ring_write;
        r.use_subset = self.subset_split > 0;
        r.subset_oob_cnt = 0;
        r.recent_len = 0;
        r.recent_idx = 0;
        if (slot == 0) self.last_draft_len = 0;
    }

    /// Rewinds `drop_toks` speculative overshoot tokens from `slot`'s KV ring before
    /// capturing a decode-end prefix snapshot. Drops deferred slot-0 taps first so
    /// overshot rows are never written to the GPU ring.
    pub fn rollbackSlot(self: *Qwen4NativeDFlash2, slot: usize, drop_toks: usize) void {
        if (drop_toks == 0 or slot >= self.rings.len) return;
        var rem = drop_toks;
        if (slot == 0 and self.pending_obs_len > 0) {
            if (self.pending_obs_len > rem) {
                self.pending_obs_len -= rem;
                return;
            }
            rem -= self.pending_obs_len;
            self.pending_obs_len = 0;
            self.pending_obs_tap = null;
        }
        if (rem == 0) return;
        df2_nv.dflash2_native_sync(self.eng);
        if (self.rings[slot]) |*r| {
            const drop_i64: i64 = @intCast(@min(rem, @as(usize, @intCast(@max(r.ring_fed, 0)))));
            r.ring_fed -= drop_i64;
            const drop_i32: i32 = @intCast(@mod(drop_i64, RING_CAPACITY));
            r.ring_write = @mod(r.ring_write - drop_i32 + RING_CAPACITY, RING_CAPACITY);
        }
    }

    /// Flushes any deferred slot observation and validates that `slot`'s drafter
    /// ring matches `expected_fed` before continuing directly on a retained live slot.
    pub fn prepareLiveContinue(self: *Qwen4NativeDFlash2, slot: usize, expected_fed: usize) bool {
        self.sync();
        if (slot >= self.rings.len) return false;
        const r = if (self.rings[slot]) |*ring| ring else return false;
        if (r.ring_fed != @as(i64, @intCast(expected_fed))) return false;
        r.use_subset = self.subset_split > 0;
        r.subset_oob_cnt = 0;
        r.recent_len = 0;
        r.recent_idx = 0;
        if (slot == 0) self.last_draft_len = 0;
        return true;
    }

    pub fn reset(self: *Qwen4NativeDFlash2) void {
        self.pending_obs_len = 0;
        self.pending_obs_tap = null;
        df2_nv.dflash2_native_sync(self.eng);
        const r0 = self.slot0();
        r0.ring_fed = 0;
        r0.ring_write = 0;
        r0.use_subset = self.subset_split > 0;
        r0.subset_oob_cnt = 0;
        r0.recent_len = 0;
        r0.recent_idx = 0;
        self.last_draft_len = 0;
    }

    pub fn flushPendingObserve(self: *Qwen4NativeDFlash2) void {
        if (self.pending_obs_len == 0) return;
        const tap = self.pending_obs_tap orelse {
            self.pending_obs_len = 0;
            return;
        };
        const len = self.pending_obs_len;
        const rows = self.pending_obs_rows;
        self.pending_obs_len = 0;
        self.pending_obs_tap = null;
        self.observeTap(tap, rows, self.pending_obs_path[0..len]) catch |err| {
            std.log.warn("[dflash2] flushPendingObserve failed: {}", .{err});
        };
    }

    /// Defers slot-0 tap observation so the next `draftTree*` fuses `observe -> draft`
    /// inside ONE Metal command buffer.
    pub fn observeTapDeferred(
        self: *Qwen4NativeDFlash2,
        tap_bf16: *const anyopaque,
        tap_rows_total: i32,
        accepted_path: []const i32,
    ) !void {
        if (accepted_path.len == 0) return;
        if (!self.fused_obs_draft or accepted_path.len > self.pending_obs_path.len) {
            self.flushPendingObserve();
            return self.observeTap(tap_bf16, tap_rows_total, accepted_path);
        }
        self.flushPendingObserve();
        self.pending_obs_tap = tap_bf16;
        self.pending_obs_rows = tap_rows_total;
        @memcpy(self.pending_obs_path[0..accepted_path.len], accepted_path);
        self.pending_obs_len = accepted_path.len;
    }

    fn runDraftFrontMaybeFused(
        self: *Qwen4NativeDFlash2,
        block_ids: *const [16]u32,
        v_split: i32,
        eff_max_nodes: usize,
        views: *const [5]df2_nv.DFlash2RingLayerView,
        front: *df2_nv.DFlash2DraftFrontOut,
    ) !void {
        const r0 = self.slot0();
        const rc = if (self.pending_obs_len > 0 and self.pending_obs_tap != null) blk_f: {
            const obs_k: i32 = @intCast(self.pending_obs_len);
            const obs_tap = self.pending_obs_tap.?;
            const obs_rows = self.pending_obs_rows;
            const obs_fed_start = r0.ring_fed;
            const obs_write_start = r0.ring_write;
            const next_fed = obs_fed_start + obs_k;
            const next_ctx_len: i32 = @intCast(@min(next_fed, @as(i64, RING_CAPACITY)));
            self.pending_obs_len = 0;
            self.pending_obs_tap = null;
            const r = df2_nv.dflash2_native_observe_and_draft_n(
                self.eng,
                obs_tap,
                obs_rows,
                &self.pending_obs_path,
                obs_k,
                obs_fed_start,
                obs_write_start,
                RING_CAPACITY,
                block_ids,
                @intCast(next_fed),
                next_ctx_len,
                RING_CAPACITY,
                v_split,
                @intCast(eff_max_nodes),
                views,
                front,
            );
            if (r == 0) {
                r0.ring_fed = next_fed;
                r0.ring_write = @mod(obs_write_start + obs_k, RING_CAPACITY);
            }
            break :blk_f r;
        } else df2_nv.dflash2_native_draft_front_n(
            self.eng,
            block_ids,
            @intCast(r0.ring_fed),
            @intCast(@min(r0.ring_fed, @as(i64, RING_CAPACITY))),
            RING_CAPACITY,
            v_split,
            @intCast(eff_max_nodes),
            views,
            front,
        );
        if (rc != 0) return error.DFlash2DraftFailed;
    }

    pub fn sync(self: *Qwen4NativeDFlash2) void {
        self.flushPendingObserve();
        df2_nv.dflash2_native_sync(self.eng);
    }

    /// Observe `accepted_path` rows from `tap_bf16` ([tap_rows_total, 5*H] bf16) into slot 0's KV ring.
    pub fn observeTap(
        self: *Qwen4NativeDFlash2,
        tap_bf16: *const anyopaque,
        tap_rows_total: i32,
        accepted_path: []const i32,
    ) !void {
        if (accepted_path.len == 0) return;
        const r0 = self.slot0();
        const views = r0.ringViews();
        const k: i32 = @intCast(accepted_path.len);
        const rc = df2_nv.dflash2_native_observe_decode(
            self.eng,
            tap_bf16,
            tap_rows_total,
            accepted_path.ptr,
            k,
            r0.ring_fed,
            r0.ring_write,
            RING_CAPACITY,
            RING_CAPACITY,
            &views,
        );
        if (rc != 0) return error.DFlash2ObserveFailed;
        r0.ring_fed += k;
        r0.ring_write = @mod(r0.ring_write + k, RING_CAPACITY);
    }

    /// Unified sliding-window prefill chunk observer shared across all native runners:
    /// skips tokens before `total_len -| RING_CAPACITY`, observes the tail slice, and
    /// syncs before the next chunk overwrites `tap_bf16`.
    pub fn observePrefillWindow(
        self: *Qwen4NativeDFlash2,
        slot: usize,
        tap_bf16: ?*const anyopaque,
        chunk_start: usize,
        chunk_len: usize,
        total_len: usize,
        is_last_chunk: bool,
    ) !void {
        if (chunk_len == 0) return;
        const tap = tap_bf16 orelse {
            self.advanceSkippedSlot(slot, chunk_len);
            return;
        };
        const win_start: usize = total_len -| ring_capacity;
        if (chunk_start + chunk_len <= win_start) {
            self.advanceSkippedSlot(slot, chunk_len);
            return;
        }
        const skip: usize = win_start -| chunk_start;
        if (skip > 0) self.advanceSkippedSlot(slot, skip);
        const obs_cnt = chunk_len - skip;
        if (obs_cnt > 0) {
            try self.observePrefillSlot(slot, tap, @intCast(chunk_len), skip, obs_cnt);
            if (!is_last_chunk) self.sync();
        }
    }

    pub fn draftTreeSampledWithChain(
        self: *Qwen4NativeDFlash2,
        anchor: u32,
        max_nodes: usize,
        max_children: usize,
        anchor_pos: i64,
        temperature: f32,
        top_p: f32,
        seed: u64,
        lookup_chain: []const u32,
    ) !draft_tree.DraftTree {
        return self.draftTreeImpl(false, anchor, max_nodes, max_children, anchor_pos, temperature, top_p, seed, lookup_chain);
    }

    pub fn draftTreeRejectWithChain(
        self: *Qwen4NativeDFlash2,
        anchor: u32,
        max_nodes: usize,
        max_children: usize,
        anchor_pos: i64,
        temperature: f32,
        top_p: f32,
        seed: u64,
        lookup_chain: []const u32,
    ) !draft_tree.DraftTreeWithReject {
        return self.draftTreeImpl(true, anchor, max_nodes, max_children, anchor_pos, temperature, top_p, seed, lookup_chain);
    }

    fn draftTreeImpl(
        self: *Qwen4NativeDFlash2,
        comptime with_reject: bool,
        anchor: u32,
        max_nodes: usize,
        max_children: usize,
        anchor_pos: i64,
        temperature: f32,
        top_p: f32,
        seed: u64,
        lookup_chain: []const u32,
    ) !(if (with_reject) draft_tree.DraftTreeWithReject else draft_tree.DraftTree) {
        const r0 = self.slot0();
        const v_split: i32 = self.recordAnchorAndSelectSplit(r0, anchor);
        var block_ids: [16]u32 = .{self.cfg.mask_token_id} ** 16;
        block_ids[0] = anchor;
        const views = r0.ringViews();
        const ctx_len: i32 = @intCast(@min(r0.ring_fed, @as(i64, RING_CAPACITY)));
        if (self.is_dspine) {
            const p_eff: usize = @min(max_nodes, @min(self.cfg.block_size - 1, 7));
            var nout: df2_nv.DSpineDraftFrontOut = undefined;
            const rc = if (self.pending_obs_len > 0 and self.pending_obs_tap != null) blk_f: {
                const obs_k: i32 = @intCast(self.pending_obs_len);
                const obs_tap = self.pending_obs_tap.?;
                const obs_rows = self.pending_obs_rows;
                const obs_fed_start = r0.ring_fed;
                const obs_write_start = r0.ring_write;
                const next_fed = obs_fed_start + obs_k;
                const next_ctx_len: i32 = @intCast(@min(next_fed, @as(i64, RING_CAPACITY)));
                self.pending_obs_len = 0;
                self.pending_obs_tap = null;
                const r = df2_nv.dflash2_native_observe_and_dspine_draft_front(
                    self.eng,
                    obs_tap,
                    obs_rows,
                    &self.pending_obs_path,
                    obs_k,
                    obs_fed_start,
                    obs_write_start,
                    RING_CAPACITY,
                    &block_ids,
                    @intCast(next_fed),
                    next_ctx_len,
                    RING_CAPACITY,
                    v_split,
                    @intCast(p_eff),
                    &views,
                    &nout,
                );
                if (r == 0) {
                    r0.ring_fed = next_fed;
                    r0.ring_write = @mod(obs_write_start + obs_k, RING_CAPACITY);
                }
                break :blk_f r;
            } else df2_nv.dflash2_native_dspine_draft_front(
                self.eng,
                &block_ids,
                @intCast(r0.ring_fed),
                ctx_len,
                RING_CAPACITY,
                v_split,
                @intCast(p_eff),
                &views,
                &nout,
            );
            if (rc != 0) return error.DFlash2DraftFailed;
            const res = if (with_reject)
                draft_tree.selectTreeRejectFromTableHost(p_eff, 16, 6, &nout.cand_ids, &nout.unary, &nout.table, anchor, anchor_pos, p_eff, max_children, temperature, seed)
            else
                draft_tree.selectTreeFromTableHost(p_eff, 16, 6, &nout.cand_ids, &nout.unary, &nout.table, anchor_pos, p_eff, max_children, temperature, seed);
            const t = if (with_reject) &res.tree else &res;
            self.last_q_raw = t.q_raw;
            self.last_cap = t.cap;
            self.last_draft_len = t.len;
            return res;
        }
        const p_u: usize = self.cfg.block_size - 1;
        const eff_max_nodes: usize = @min(max_nodes, p_u);
        var front: df2_nv.DFlash2DraftFrontOut = undefined;
        try self.runDraftFrontMaybeFused(&block_ids, v_split, eff_max_nodes, &views, &front);

        const k_u: usize = self.cfg.selector_top_k;
        const r_u: usize = self.cfg.selector_rank;
        const vocab_u: usize = @intCast(self.cfg.vocab_size);
        const pcb_ptr: [*]const u16 = @ptrCast(@alignCast(self.predecessor_cb.constPtr().?));
        const scb_ptr: [*]const u16 = @ptrCast(@alignCast(self.successor_cb.constPtr().?));
        const eff_min_lp: f32 = draft_tree.envConfig().draft_min_log_prob orelse self.min_draft_log_prob;
        var cm = self.effectiveCostModel();
        if (with_reject) {
            if (draft_tree.OnlineDraftCalibrator.enabled()) {
                cm.cal_override = self.online_cal.calibration(true);
            }
        } else if (temperature == 0.0 and cm.online_greedy and self.online_cal.isReady(false)) {
            cm.cal_override = self.online_cal.calibration(false);
            cm.use_cal = true;
        }
        const res = if (with_reject)
            try draft_tree.selectTreeRejectHostDirectWithChain(
                &self.cfg,
                eff_max_nodes,
                k_u,
                r_u,
                vocab_u,
                front.cand_ids[0 .. eff_max_nodes * k_u],
                front.unary[0 .. eff_max_nodes * k_u],
                front.hp[0 .. eff_max_nodes * r_u],
                scb_ptr,
                pcb_ptr,
                anchor,
                anchor_pos,
                eff_max_nodes,
                max_children,
                temperature,
                top_p,
                seed,
                eff_min_lp,
                lookup_chain,
                cm,
            )
        else
            try draft_tree.selectTreeBestFirstHostDirectCostWithChain(
                &self.cfg,
                eff_max_nodes,
                k_u,
                r_u,
                vocab_u,
                front.cand_ids[0 .. eff_max_nodes * k_u],
                front.unary[0 .. eff_max_nodes * k_u],
                front.hp[0 .. eff_max_nodes * r_u],
                scb_ptr,
                pcb_ptr,
                anchor,
                anchor_pos,
                eff_max_nodes,
                max_children,
                temperature,
                top_p,
                seed,
                eff_min_lp,
                lookup_chain,
                cm,
            );
        const t = if (with_reject) &res.tree else &res;
        self.last_q_raw = t.q_raw;
        self.last_cap = t.cap;
        self.last_draft_len = t.len;
        return res;
    }

    pub fn observeVerifyTree(
        self: *Qwen4NativeDFlash2,
        sampled: bool,
        verify_ids: []const u32,
        row_parent: []const i32,
        pred_ids: []const i32,
    ) void {
        if (self.last_draft_len == 0 or verify_ids.len != self.last_draft_len + 1) {
            self.last_draft_len = 0;
            return;
        }
        self.online_cal.observeTree(
            sampled,
            verify_ids,
            row_parent,
            pred_ids,
            self.last_q_raw[0..self.last_draft_len],
            self.last_cap[0..self.last_draft_len],
        );
        self.last_draft_len = 0;
    }

    pub fn setVerifyCostModel(self: *Qwen4NativeDFlash2, cm: draft_tree.VerifyCostModel) void {
        self.cost_model = cm;
    }

    fn effectiveCostModel(self: *const Qwen4NativeDFlash2) draft_tree.VerifyCostModel {
        const env = draft_tree.envConfig();
        if (env.cost_prune_off) return .{};
        var cm = self.cost_model;
        if (env.cost_base_ms) |v| cm.base_ms = v;
        if (env.cost_row_ms) |v| cm.per_row_ms = v;
        if (env.cost_over8_ms) |v| cm.over8_bump_ms = v;
        return cm;
    }

    pub fn ensureSlot(self: *Qwen4NativeDFlash2, slot: usize) !*Df2RingSlot {
        if (slot >= self.rings.len) return error.InvalidDFlash2Slot;
        if (self.rings[slot] == null) {
            self.rings[slot] = try Df2RingSlot.init(
                self.rt,
                self.cfg.num_key_value_heads,
                self.cfg.head_dim,
                self.subset_split > 0,
                true,
            );
        }
        return &self.rings[slot].?;
    }

    pub fn resetSlot(self: *Qwen4NativeDFlash2, slot: usize) !void {
        if (slot == 0) {
            self.reset();
            return;
        }
        df2_nv.dflash2_native_sync(self.eng);
        const r = try self.ensureSlot(slot);
        r.ring_fed = 0;
        r.ring_write = 0;
        r.recent_len = 0;
        r.recent_idx = 0;
        r.use_subset = self.subset_split > 0;
        r.subset_oob_cnt = 0;
    }

    pub fn advanceSkippedSlot(self: *Qwen4NativeDFlash2, slot: usize, n: usize) void {
        if (slot == 0) self.flushPendingObserve();
        if (slot < self.rings.len) {
            if (self.rings[slot]) |*r| {
                const k: i64 = @intCast(n);
                r.ring_fed += k;
                r.ring_write = @intCast(@mod(@as(i64, r.ring_write) + k, RING_CAPACITY));
            }
        }
    }

    pub fn observePrefillSlot(
        self: *Qwen4NativeDFlash2,
        slot: usize,
        tap_bf16: *const anyopaque,
        tap_rows_total: i32,
        start_row: usize,
        count: usize,
    ) !void {
        if (count == 0) return;
        if (slot == 0) self.flushPendingObserve();
        const r = try self.ensureSlot(slot);
        const views = r.ringViews();
        const k: i32 = @intCast(count);
        const rc = df2_nv.dflash2_native_observe_prefill(
            self.eng,
            tap_bf16,
            tap_rows_total,
            @intCast(start_row),
            k,
            r.ring_fed,
            r.ring_write,
            RING_CAPACITY,
            RING_CAPACITY,
            &views,
        );
        if (rc != 0) return error.DFlash2ObserveFailed;
        r.ring_fed += k;
        r.ring_write = @intCast(@mod(@as(i64, r.ring_write) + @as(i64, k), RING_CAPACITY));
    }

    fn copyTreeToSlotOut(tree: *const draft_tree.DraftTree, dst_toks: *[7]u32, dst_pars: *[7]i32) usize {
        const toks = tree.tokens();
        const pars = tree.parents();
        const n = @min(toks.len, 7);
        for (0..n) |j| {
            dst_toks[j] = toks[j];
            dst_pars[j] = pars[j];
        }
        return n;
    }

    fn runDraftFrontBatch(
        self: *Qwen4NativeDFlash2,
        active_slots: []const usize,
        anchors: []const u32,
        eff_max_nodes: usize,
        fronts: []df2_nv.DFlash2DraftFrontOut,
        feds: []i64,
    ) !void {
        const B = active_slots.len;
        var block_ids: [16][16]u32 = undefined;
        var views: [16][5]df2_nv.DFlash2RingLayerView = undefined;
        var dslots: [16]df2_nv.DFlash2DraftSlot = undefined;
        var v_split: i32 = if (self.subset_split > 0) -1 else 0;
        for (0..B) |i| {
            const r = try self.ensureSlot(active_slots[i]);
            block_ids[i] = .{self.cfg.mask_token_id} ** 16;
            block_ids[i][0] = anchors[i];
            const slot_split = self.recordAnchorAndSelectSplit(r, anchors[i]);
            v_split = if (v_split < 0) slot_split else mergeBatchVocabSplit(v_split, slot_split);
            views[i] = r.ringViews();
            feds[i] = r.ring_fed;
            dslots[i] = .{
                .block_ids = &block_ids[i],
                .q_off = @intCast(r.ring_fed),
                .ctx_len = @intCast(@min(r.ring_fed, @as(i64, RING_CAPACITY))),
                .capacity = RING_CAPACITY,
                .rings = &views[i],
                .out = &fronts[i],
            };
        }
        if (v_split < 0) v_split = 0;
        const rc = df2_nv.dflash2_native_draft_front_batch(self.eng, &dslots, @intCast(B), v_split, @intCast(eff_max_nodes));
        if (rc != 0) return error.DFlash2DraftFailed;
    }

    pub fn draftBatchWithBranching(
        self: *Qwen4NativeDFlash2,
        active_slots: []const usize,
        anchors: []const u32,
        max_nodes: usize,
        max_children_override: usize,
        out_toks: [][7]u32,
        out_pars: [][7]i32,
        out_lens: []usize,
    ) !void {
        const B = active_slots.len;
        if (B == 0 or B > 16) return error.InvalidBatchSize;
        self.flushPendingObserve();
        if (self.is_dspine) {
            const p_eff: usize = @min(max_nodes, @min(self.cfg.block_size - 1, 7));
            for (0..B) |i| {
                const r = try self.ensureSlot(active_slots[i]);
                var b_ids: [8]u32 = .{self.cfg.mask_token_id} ** 8;
                b_ids[0] = anchors[i];
                const views = r.ringViews();
                const ctx_len: i32 = @intCast(@min(r.ring_fed, @as(i64, RING_CAPACITY)));
                const v_split: i32 = self.recordAnchorAndSelectSplit(r, anchors[i]);
                var nout: df2_nv.DSpineDraftFrontOut = undefined;
                const rc = df2_nv.dflash2_native_dspine_draft_front(self.eng, &b_ids, @intCast(r.ring_fed), ctx_len, RING_CAPACITY, v_split, @intCast(p_eff), &views, &nout);
                if (rc != 0) return error.DFlash2DraftFailed;
                const pair_ch: usize = if (max_children_override > 0) max_children_override else if (r.ring_fed < 2048) 4 else 2;
                const tree = draft_tree.selectTreeFromTableHost(p_eff, 16, 6, &nout.cand_ids, &nout.unary, &nout.table, r.ring_fed, p_eff, pair_ch, 0.0, 0);
                out_lens[i] = copyTreeToSlotOut(&tree, &out_toks[i], &out_pars[i]);
            }
            return;
        }

        const p_u: usize = self.cfg.block_size - 1;
        const eff_max_nodes: usize = @min(max_nodes, p_u);
        var fronts: [16]df2_nv.DFlash2DraftFrontOut = undefined;
        var feds: [16]i64 = undefined;
        try self.runDraftFrontBatch(active_slots, anchors, eff_max_nodes, fronts[0..B], feds[0..B]);

        const k_u: usize = self.cfg.selector_top_k;
        const r_u: usize = self.cfg.selector_rank;
        const vocab_u: usize = @intCast(self.cfg.vocab_size);
        const pcb_ptr: [*]const u16 = @ptrCast(@alignCast(self.predecessor_cb.constPtr().?));
        const scb_ptr: [*]const u16 = @ptrCast(@alignCast(self.successor_cb.constPtr().?));

        for (0..B) |i| {
            const pair_ch: usize = if (max_children_override > 0) max_children_override else if (feds[i] < 2048) 4 else 2;
            const tree = try draft_tree.selectTreeBestFirstHostDirectCostWithChain(
                &self.cfg,
                eff_max_nodes,
                k_u,
                r_u,
                vocab_u,
                fronts[i].cand_ids[0 .. eff_max_nodes * k_u],
                fronts[i].unary[0 .. eff_max_nodes * k_u],
                fronts[i].hp[0 .. eff_max_nodes * r_u],
                scb_ptr,
                pcb_ptr,
                anchors[i],
                feds[i],
                eff_max_nodes,
                pair_ch,
                0.0,
                1.0,
                0,
                -std.math.inf(f32),
                &.{},
                .{ .use_cal = false },
            );
            out_lens[i] = copyTreeToSlotOut(&tree, &out_toks[i], &out_pars[i]);
        }
    }

    /// Joint confidence-allocated 2-slot drafting.
    pub fn draftPairJoint(
        self: *Qwen4NativeDFlash2,
        slots: [2]usize,
        anchors: [2]u32,
        total_budget: usize,
        max_children_override: usize,
        temps: [2]f32,
        top_ps: [2]f32,
        seeds: [2]u64,
        out_toks: *[2][7]u32,
        out_pars: *[2][7]i32,
        out_lens: *[2]usize,
    ) !void {
        self.flushPendingObserve();
        const p_u: usize = self.cfg.block_size - 1;
        const min_per: usize = if (total_budget >= 4) 2 else 1;
        const max_per: usize = @min(p_u, @min(if (total_budget <= 6) @as(usize, 4) else @as(usize, 7), total_budget - min_per));
        if (self.is_dspine) {
            var b_ids: [2][8]u32 = undefined;
            var views: [2][5]df2_nv.DFlash2RingLayerView = undefined;
            var feds: [2]i64 = undefined;
            var nouts: [2]df2_nv.DSpineDraftFrontOut = undefined;
            var v_split: i32 = if (self.subset_split > 0) -1 else 0;
            for (0..2) |i| {
                const r = try self.ensureSlot(slots[i]);
                b_ids[i] = .{self.cfg.mask_token_id} ** 8;
                b_ids[i][0] = anchors[i];
                const slot_split = self.recordAnchorAndSelectSplit(r, anchors[i]);
                v_split = if (v_split < 0) slot_split else mergeBatchVocabSplit(v_split, slot_split);
                views[i] = r.ringViews();
                feds[i] = r.ring_fed;
            }
            if (v_split < 0) v_split = 0;
            const greedy_pair = (temps[0] <= 0.0 and temps[1] <= 0.0);
            const p_eff: usize = if (greedy_pair) @min(max_per, 3) else max_per;
            const rc = df2_nv.dflash2_native_dspine_draft_front_pair(
                self.eng,
                &b_ids[0],
                @intCast(feds[0]),
                @intCast(@min(feds[0], @as(i64, RING_CAPACITY))),
                RING_CAPACITY,
                &views[0],
                &nouts[0],
                &b_ids[1],
                @intCast(feds[1]),
                @intCast(@min(feds[1], @as(i64, RING_CAPACITY))),
                RING_CAPACITY,
                &views[1],
                &nouts[1],
                v_split,
                @intCast(p_eff),
            );
            if (rc != 0) return error.DFlash2DraftFailed;
            if (greedy_pair) {
                const res = draft_tree.selectTreeFromTablePairHost(p_eff, 16, 6, &nouts[0].cand_ids, &nouts[0].unary, &nouts[0].table, feds[0], &nouts[1].cand_ids, &nouts[1].unary, &nouts[1].table, feds[1], total_budget, 3);
                out_lens[0] = copyTreeToSlotOut(&res.a, &out_toks[0], &out_pars[0]);
                out_lens[1] = copyTreeToSlotOut(&res.b, &out_toks[1], &out_pars[1]);
                return;
            }
            const pair_ch: usize = if (max_children_override > 0) max_children_override else if (@max(feds[0], feds[1]) < 2048) 4 else 2;
            const per_budget = @max(min_per, @min(max_per, total_budget / 2));
            for (0..2) |i| {
                const tree = draft_tree.selectTreeFromTableHost(p_eff, 16, 6, &nouts[i].cand_ids, &nouts[i].unary, &nouts[i].table, feds[i], per_budget, pair_ch, temps[i], seeds[i]);
                out_lens[i] = copyTreeToSlotOut(&tree, &out_toks[i], &out_pars[i]);
            }
            return;
        }

        var fronts: [2]df2_nv.DFlash2DraftFrontOut = undefined;
        var feds: [2]i64 = undefined;
        try self.runDraftFrontBatch(&slots, &anchors, max_per, &fronts, &feds);

        const k_u: usize = self.cfg.selector_top_k;
        const r_u: usize = self.cfg.selector_rank;
        const vocab_u: usize = @intCast(self.cfg.vocab_size);
        const pcb_ptr: [*]const u16 = @ptrCast(@alignCast(self.predecessor_cb.constPtr().?));
        const scb_ptr: [*]const u16 = @ptrCast(@alignCast(self.successor_cb.constPtr().?));
        const pair_ch: usize = if (max_children_override > 0) max_children_override else if (@max(feds[0], feds[1]) < 2048) 4 else 2;

        const pair = try draft_tree.selectTreeBestFirstPairDirect(
            &self.cfg,
            max_per,
            k_u,
            r_u,
            vocab_u,
            fronts[0].cand_ids[0 .. max_per * k_u],
            fronts[0].unary[0 .. max_per * k_u],
            fronts[0].hp[0 .. max_per * r_u],
            anchors[0],
            feds[0],
            temps[0],
            top_ps[0],
            seeds[0],
            fronts[1].cand_ids[0 .. max_per * k_u],
            fronts[1].unary[0 .. max_per * k_u],
            fronts[1].hp[0 .. max_per * r_u],
            anchors[1],
            feds[1],
            temps[1],
            top_ps[1],
            seeds[1],
            scb_ptr,
            pcb_ptr,
            total_budget,
            pair_ch,
        );
        out_lens[0] = copyTreeToSlotOut(&pair.a, &out_toks[0], &out_pars[0]);
        out_lens[1] = copyTreeToSlotOut(&pair.b, &out_toks[1], &out_pars[1]);
    }

    /// Unified single-slot tap observation: slot 0 uses deferred observe->draft fusion,
    /// non-zero slots observe directly via batch API.
    pub fn observeTapSingleSlot(
        self: *Qwen4NativeDFlash2,
        slot: usize,
        tap_bf16: *const anyopaque,
        verify_len: usize,
        acc_path: []const i32,
    ) !void {
        if (slot == 0) {
            try self.observeTapDeferred(tap_bf16, @intCast(verify_len), acc_path);
            return;
        }
        var paths: [1][8]i32 = .{@splat(0)};
        const n_obs = @min(acc_path.len, 8);
        for (0..n_obs) |i| paths[0][i] = acc_path[i];
        try self.observeTapBatch(tap_bf16, @intCast(verify_len), &.{slot}, &paths, &.{n_obs});
    }

    /// Unified batch drafting dispatcher shared across multi-slot runners:
    /// routes 2-slot joint batches to `draftPairJoint`, general non-empty batches to
    /// `draftBatchWithBranching`, and syncs when all slots hit bypass.
    pub fn draftForBatch(
        self: *Qwen4NativeDFlash2,
        batch_size: usize,
        need_slots: []const usize,
        need_anchors: []const u32,
        need_idx: []const usize,
        use_pair_joint: bool,
        pair_budget: usize,
        per_slot_nodes: usize,
        temps_top_p: ?[2]f32,
        top_ps_pair: ?[2]f32,
        slot_seeds: []const u64,
        out_toks: [][7]u32,
        out_pars: [][7]i32,
        out_lens: []usize,
    ) !void {
        const n_df2 = need_slots.len;
        if (batch_size == 2 and n_df2 == 2 and use_pair_joint) {
            var pair_toks: [2][7]u32 = undefined;
            var pair_pars: [2][7]i32 = undefined;
            var pair_lens: [2]usize = .{ 0, 0 };
            try self.draftPairJoint(
                .{ need_slots[0], need_slots[1] },
                .{ need_anchors[0], need_anchors[1] },
                pair_budget,
                4,
                temps_top_p orelse .{ 0.0, 0.0 },
                top_ps_pair orelse .{ 1.0, 1.0 },
                .{ slot_seeds[need_idx[0]], slot_seeds[need_idx[1]] },
                &pair_toks,
                &pair_pars,
                &pair_lens,
            );
            for (0..2) |k| {
                const bi = need_idx[k];
                out_toks[bi] = pair_toks[k];
                out_pars[bi] = pair_pars[k];
                out_lens[bi] = @min(pair_lens[k], 7);
            }
        } else if (n_df2 > 0) {
            var b_toks: [16][7]u32 = undefined;
            var b_pars: [16][7]i32 = undefined;
            var b_lens: [16]usize = .{0} ** 16;
            try self.draftBatchWithBranching(need_slots, need_anchors, per_slot_nodes, 0, b_toks[0..n_df2], b_pars[0..n_df2], b_lens[0..n_df2]);
            for (0..n_df2) |k| {
                const bi = need_idx[k];
                out_toks[bi] = b_toks[k];
                out_pars[bi] = b_pars[k];
                out_lens[bi] = @min(b_lens[k], per_slot_nodes);
            }
        } else {
            self.sync();
        }
    }

    pub fn observeTapBatch(
        self: *Qwen4NativeDFlash2,
        tap_bf16: *const anyopaque,
        tap_rows_total: i32,
        active_slots: []const usize,
        global_paths: [][8]i32,
        acc_lens: []const usize,
    ) !void {
        const B = active_slots.len;
        if (B == 0 or B > 16) return;
        self.flushPendingObserve();
        var views: [16][5]df2_nv.DFlash2RingLayerView = undefined;
        var oslots: [16]df2_nv.DFlash2ObserveSlot = undefined;
        var ring_ptrs: [16]*Df2RingSlot = undefined;
        for (0..B) |i| {
            const r = try self.ensureSlot(active_slots[i]);
            ring_ptrs[i] = r;
            views[i] = r.ringViews();
            oslots[i] = .{
                .accepted_path = &global_paths[i],
                .k = @intCast(acc_lens[i]),
                .fed_start = r.ring_fed,
                .write_start = r.ring_write,
                .ring_slots = RING_CAPACITY,
                .capacity = RING_CAPACITY,
                .rings = &views[i],
            };
        }
        const rc = df2_nv.dflash2_native_observe_decode_batch(self.eng, tap_bf16, tap_rows_total, &oslots, @intCast(B));
        if (rc != 0) return error.DFlash2ObserveFailed;
        for (0..B) |i| {
            const k: i32 = @intCast(acc_lens[i]);
            ring_ptrs[i].ring_fed += k;
            ring_ptrs[i].ring_write = @mod(ring_ptrs[i].ring_write + k, RING_CAPACITY);
        }
    }
};

const loadRawBuf = nw.loadRawBuf;
const loadAsF32Buf = nw.loadF32Buf;

/// Loads a 2D [N, K] BF16 safetensors matrix and quantizes it on CPU to MLX-compatible
/// affine Q4 or Q8 group_size=64 directly inside `DmlxBuf`.
fn loadBf16Quantized(
    allocator: std.mem.Allocator,
    rt: *MetalRuntime,
    idx: *const TensorIndex,
    pool: *FdPool,
    name: []const u8,
    bits: u8,
) !NativeQ4 {
    const info = idx.get(name) orelse return error.TensorNotFound;
    if (info.shape.len != 2 or info.dtype != .BF16) return error.InvalidWeightShape;
    const n: usize = @intCast(info.shape[0]);
    const k: usize = @intCast(info.shape[1]);
    const raw_bf16 = try allocator.alloc(u16, n * k);
    defer allocator.free(raw_bf16);
    try idx.preadInto(pool, name, std.mem.sliceAsBytes(raw_bf16));
    const packed_bufs = try nw.packBf16ToAffineMetal(rt, raw_bf16, n, k, bits);
    return .{
        .w = packed_bufs.w,
        .scales = packed_bufs.scales,
        .biases = packed_bufs.biases,
        .k = @intCast(k),
        .n = @intCast(n),
    };
}
