// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

const std = @import("std");
const c = @import("mlx").c;
const array_mod = @import("mlx").array;
const ops = @import("mlx").ops;
const kvcache = @import("../../kvcache.zig");
const generation = @import("../../generation.zig");
const qwen38_preprocess = @import("../../vision/qwen38_preprocess.zig");
pub const config_mod = @import("config.zig");
pub const native_runner_mod = @import("native_runner.zig");
pub const vision_native_mod = @import("vision_native.zig");
const st_mod = @import("../../native_loader/safetensors.zig");
const spec_common = @import("../common/speculative_common.zig");
const gpu_lock = @import("../../gpu_lock.zig");
const pthread = @cImport(@cInclude("pthread.h"));

const Array = array_mod.Array;
const EagerContext = ops.EagerContext;
const KVCacheStrategy = kvcache.KVCacheStrategy;
const ModelVTable = generation.ModelVTable;
const ModelConfig = generation.ModelConfig;
const VisionOps = generation.VisionOps;
const VisionImage = generation.VisionImage;
const VisionImageInfo = generation.VisionImageInfo;
const VisionImageOut = generation.VisionImageOut;
const VisionData = generation.VisionData;

// Muse Glimmer 1.5 special stop token IDs: `<|end_of_text|>` (200001) and `<|eot|>` (200008).
// `<|eom|>` (200007) also terminates `to=self` / `to=commentary` blocks, so tool-call `<|eom|>`
// stops are handled contextually by `muse_output.Splitter` instead of here.
const muse_stop_tokens = [_]u32{ 200001, 200008 };
const default_max_vision_patches: i64 = 4096;

fn maxVisionPixels(vcfg: config_mod.MuseGlimmerVisionConfig) i64 {
    var max_patches: i64 = default_max_vision_patches;
    if (std.c.getenv("DMLX_MUSE_MAX_VISION_PATCHES")) |ptr| {
        const raw = std.mem.span(ptr);
        if (std.fmt.parseInt(i64, raw, 10)) |v| {
            max_patches = std.math.clamp(v, 256, 16_384);
        } else |err| {
            std.log.warn("[MuseGlimmer] ignoring invalid DMLX_MUSE_MAX_VISION_PATCHES='{s}': {}", .{ raw, err });
        }
    }
    const p: i64 = @intCast(vcfg.patch_size);
    return max_patches * p * p;
}

const MuseGlimmerNativeOnlyAdapter = struct {
    runner: *native_runner_mod.MuseGlimmerNativeRunner,
    vision: ?*vision_native_mod.MuseGlimmerVisionNative = null,
    vision_checked: bool = false,
    vision_ops: generation.VisionOps,
    model_path: []const u8,
    allocator: std.mem.Allocator,
    mu: pthread.pthread_mutex_t,

    fn ensureVisionLocked(self: *MuseGlimmerNativeOnlyAdapter) !*vision_native_mod.MuseGlimmerVisionNative {
        if (self.vision) |v| return v;
        if (self.vision_checked) return error.VisionModelNotLoaded;
        self.vision_checked = true;
        var idx = try st_mod.buildIndex(self.allocator, self.model_path);
        defer idx.deinit();
        var pool = st_mod.FdPool.init(self.allocator);
        defer pool.deinit();
        self.vision = try vision_native_mod.MuseGlimmerVisionNative.loadIfPresent(
            self.allocator,
            &self.runner.rt,
            &idx,
            &pool,
            self.runner.cfg,
        );
        return self.vision orelse error.VisionModelNotLoaded;
    }

    fn forwardCompat(
        ptr: *anyopaque,
        input: Array,
        mask: ?Array,
        caches: ?[]KVCacheStrategy,
    ) anyerror!Array {
        _ = mask;
        _ = caches;
        const self: *MuseGlimmerNativeOnlyAdapter = @ptrCast(@alignCast(ptr));
        _ = pthread.pthread_mutex_lock(&self.mu);
        defer _ = pthread.pthread_mutex_unlock(&self.mu);
        try input.eval();
        const ids = try input.dataSlice(u32);
        const vocab = self.runner.cfg.text.vocab_size;
        const logits_f32 = try self.allocator.alloc(f32, vocab);
        defer self.allocator.free(logits_f32);
        _ = try self.runner.forwardTokens(ids, logits_f32);
        return Array.fromData(self.allocator, f32, logits_f32, &.{ 1, 1, @intCast(vocab) });
    }

    fn nativeForwardTokens(ptr: *anyopaque, tokens: []const u32, out_logits_f32: ?[]f32) anyerror!u32 {
        const self: *MuseGlimmerNativeOnlyAdapter = @ptrCast(@alignCast(ptr));
        _ = pthread.pthread_mutex_lock(&self.mu);
        defer _ = pthread.pthread_mutex_unlock(&self.mu);
        return self.runner.forwardTokens(tokens, out_logits_f32);
    }

    fn nativeReset(ptr: *anyopaque) anyerror!void {
        const self: *MuseGlimmerNativeOnlyAdapter = @ptrCast(@alignCast(ptr));
        _ = pthread.pthread_mutex_lock(&self.mu);
        defer _ = pthread.pthread_mutex_unlock(&self.mu);
        return self.runner.reset();
    }

    fn nativeStepSpeculative(ptr: *anyopaque, anchor_tok: u32, out_tokens: []u32) anyerror!usize {
        const self: *MuseGlimmerNativeOnlyAdapter = @ptrCast(@alignCast(ptr));
        _ = pthread.pthread_mutex_lock(&self.mu);
        defer _ = pthread.pthread_mutex_unlock(&self.mu);
        return self.runner.stepSpeculative(anchor_tok, out_tokens);
    }

    fn nativeStepSpeculativeSampled(
        ptr: *anyopaque,
        anchor_tok: u32,
        params: generation.NativeSampleParams,
        out_tokens: []u32,
    ) anyerror!usize {
        const self: *MuseGlimmerNativeOnlyAdapter = @ptrCast(@alignCast(ptr));
        _ = pthread.pthread_mutex_lock(&self.mu);
        defer _ = pthread.pthread_mutex_unlock(&self.mu);
        return self.runner.stepSpeculativeSampled(anchor_tok, params, out_tokens);
    }

    fn prefillSlotNative(ptr: *anyopaque, slot: usize, tokens: []const u32) anyerror!u32 {
        const self: *MuseGlimmerNativeOnlyAdapter = @ptrCast(@alignCast(ptr));
        _ = pthread.pthread_mutex_lock(&self.mu);
        defer _ = pthread.pthread_mutex_unlock(&self.mu);
        return self.runner.prefillSlot(slot, tokens);
    }

    fn stepBatchSpeculativeNative(
        ptr: *anyopaque,
        active_slots: []const usize,
        anchors: []const u32,
        out_tokens: [][8]u32,
        out_counts: []usize,
    ) anyerror!void {
        const self: *MuseGlimmerNativeOnlyAdapter = @ptrCast(@alignCast(ptr));
        _ = pthread.pthread_mutex_lock(&self.mu);
        defer _ = pthread.pthread_mutex_unlock(&self.mu);
        return self.runner.stepBatchSpeculative(active_slots, anchors, out_tokens, out_counts);
    }

    fn stepBatchSpeculativeSampledNative(
        ptr: *anyopaque,
        active_slots: []const usize,
        anchors: []const u32,
        params: []const generation.NativeSampleParams,
        out_tokens: [][8]u32,
        out_counts: []usize,
    ) anyerror!void {
        const self: *MuseGlimmerNativeOnlyAdapter = @ptrCast(@alignCast(ptr));
        _ = pthread.pthread_mutex_lock(&self.mu);
        defer _ = pthread.pthread_mutex_unlock(&self.mu);
        return self.runner.stepBatchSpeculativeSampled(active_slots, anchors, params, out_tokens, out_counts);
    }

    fn releaseSlotNative(ptr: *anyopaque, slot: usize) void {
        const self: *MuseGlimmerNativeOnlyAdapter = @ptrCast(@alignCast(ptr));
        _ = pthread.pthread_mutex_lock(&self.mu);
        defer _ = pthread.pthread_mutex_unlock(&self.mu);
        self.runner.releaseSlot(slot);
    }

    fn configureSpeculativeFn(ptr: *anyopaque, speculative_mtp: ?usize, max_seq_len: usize, io: std.Io) bool {
        _ = max_seq_len;
        _ = io;
        const self: *MuseGlimmerNativeOnlyAdapter = @ptrCast(@alignCast(ptr));
        _ = pthread.pthread_mutex_lock(&self.mu);
        defer _ = pthread.pthread_mutex_unlock(&self.mu);
        const depth = speculative_mtp orelse return false;
        if (depth == 0) return false;
        self.runner.spec.setMaxNodes(@min(depth, 7));
        const dir_opt = spec_common.resolveDrafterDir(
            self.allocator,
            "DMLX_MUSE_DFLASH2_DIR",
            "muse-glimmer-1.5-30b-dflash2",
            "Muse-Glimmer-1.5-30B-assistant",
        ) catch |err| {
            std.log.warn("[MuseGlimmer] DFlash2 dir resolution failed ({}); using Dual-SAM only", .{err});
            return true;
        };
        if (dir_opt) |dir| {
            defer self.allocator.free(dir);
            self.runner.enableDFlash2(dir, depth) catch |err| {
                std.log.warn("[MuseGlimmer] Zero-MLX native DFlash2 init failed ({}); using Dual-SAM only", .{err});
            };
        }
        return true;
    }

    fn configureKvQuantFn(ptr: *anyopaque, bits: u8, group_size: usize) void {
        _ = group_size;
        const self: *MuseGlimmerNativeOnlyAdapter = @ptrCast(@alignCast(ptr));
        _ = pthread.pthread_mutex_lock(&self.mu);
        defer _ = pthread.pthread_mutex_unlock(&self.mu);
        self.runner.configureKvQuant(bits);
    }

    fn visionInspectImage(ptr: *anyopaque, image: VisionImage) anyerror!VisionImageInfo {
        const self: *MuseGlimmerNativeOnlyAdapter = @ptrCast(@alignCast(ptr));
        const vcfg = self.runner.cfg.vision;
        const factor: i64 = @intCast(vcfg.patch_size * vcfg.merge_size);
        var owned_file: ?[]u8 = null;
        defer if (owned_file) |f| self.allocator.free(f);
        const raw_bytes: []const u8 = switch (image) {
            .bytes => |b| b,
            .path => |p| blk: {
                owned_file = try qwen38_preprocess.readFileBytes(self.allocator, p);
                break :blk owned_file.?;
            },
        };
        const dims = try qwen38_preprocess.readImageDimensions(raw_bytes);
        const resized = try qwen38_preprocess.smartResize(
            @intCast(dims.height),
            @intCast(dims.width),
            factor,
            factor * factor * 4,
            maxVisionPixels(vcfg),
        );
        const gh: usize = @intCast(@divExact(resized[0], @as(i64, @intCast(vcfg.patch_size))));
        const gw: usize = @intCast(@divExact(resized[1], @as(i64, @intCast(vcfg.patch_size))));
        const mh = gh / vcfg.merge_size;
        const mw = gw / vcfg.merge_size;
        return .{
            .block = .{ 1, @intCast(mh), @intCast(mw) },
            .n_pads = mh * mw,
        };
    }

    fn visionProcessImage(ptr: *anyopaque, image: VisionImage) anyerror!VisionImageOut {
        const self: *MuseGlimmerNativeOnlyAdapter = @ptrCast(@alignCast(ptr));
        _ = pthread.pthread_mutex_lock(&self.mu);
        defer _ = pthread.pthread_mutex_unlock(&self.mu);
        const vis = try self.ensureVisionLocked();
        const vcfg = self.runner.cfg.vision;
        const factor: i64 = @intCast(vcfg.patch_size * vcfg.merge_size);

        var owned_file: ?[]u8 = null;
        defer if (owned_file) |f| self.allocator.free(f);
        const raw_bytes: []const u8 = switch (image) {
            .bytes => |b| b,
            .path => |p| blk: {
                owned_file = try qwen38_preprocess.readFileBytes(self.allocator, p);
                break :blk owned_file.?;
            },
        };

        var dec = try qwen38_preprocess.decodeRgbBytes(raw_bytes);
        defer dec.deinit();

        const resized = try qwen38_preprocess.smartResize(
            @intCast(dec.height),
            @intCast(dec.width),
            factor,
            factor * factor * 4,
            maxVisionPixels(vcfg),
        );
        const dst_h: usize = @intCast(resized[0]);
        const dst_w: usize = @intCast(resized[1]);
        const norm_rgb = try self.allocator.alloc(f32, dst_h * dst_w * 3);
        defer self.allocator.free(norm_rgb);
        qwen38_preprocess.resizeBilinearNormalized(dec.pixels, dec.height, dec.width, norm_rgb, dst_h, dst_w);

        const ps = vcfg.patch_size;
        const gh = dst_h / ps;
        const gw = dst_w / ps;
        const n_patches = gh * gw;
        const patch_dim = 3 * ps * ps;
        const patches_f32 = try self.allocator.alloc(f32, n_patches * patch_dim);
        defer self.allocator.free(patches_f32);
        for (0..gh) |by| {
            for (0..gw) |bx| {
                const p_idx = by * gw + bx;
                const dst_p = patches_f32[p_idx * patch_dim .. (p_idx + 1) * patch_dim];
                var off: usize = 0;
                for (0..3) |ch| {
                    for (0..ps) |py| {
                        for (0..ps) |px| {
                            const y = by * ps + py;
                            const x = bx * ps + px;
                            dst_p[off] = norm_rgb[(y * dst_w + x) * 3 + ch];
                            off += 1;
                        }
                    }
                }
            }
        }

        const encoded = try vis.encode(patches_f32, .{ .t = 1, .h = gh, .w = gw });
        defer self.allocator.free(encoded);
        const mh = gh / vcfg.merge_size;
        const mw = gw / vcfg.merge_size;
        const n_pads = mh * mw;
        const h_text = self.runner.cfg.text.hidden_size;
        const feats = try Array.fromData(self.allocator, f32, encoded, &.{ @intCast(n_pads), @intCast(h_text) });
        return .{
            .features = feats,
            .block = .{ 1, @intCast(mh), @intCast(mw) },
            .n_pads = n_pads,
            .identity = std.hash.Wyhash.hash(0, raw_bytes),
        };
    }

    fn visionPrefill(ptr: *anyopaque, ids: []const u32, vision: VisionData) anyerror!Array {
        const self: *MuseGlimmerNativeOnlyAdapter = @ptrCast(@alignCast(ptr));
        // Lock ordering: acquire `gpu_lock` outside `self.mu` to match `vision_prompt.processImages`.
        const vis_f32: []f32 = blk_vis: {
            gpu_lock.lock();
            defer gpu_lock.unlock();
            try vision.features.eval();
            break :blk_vis try self.allocator.dupe(f32, try vision.features.dataSlice(f32));
        };
        defer self.allocator.free(vis_f32);

        const vocab = self.runner.cfg.text.vocab_size;
        const logits_f32 = try self.allocator.alloc(f32, vocab);
        defer self.allocator.free(logits_f32);
        {
            _ = pthread.pthread_mutex_lock(&self.mu);
            defer _ = pthread.pthread_mutex_unlock(&self.mu);
            _ = try self.runner.forwardWithVisionEmbeds(ids, self.runner.cfg.image_token_id, vis_f32, logits_f32);
        }
        gpu_lock.lock();
        defer gpu_lock.unlock();
        return Array.fromData(self.allocator, f32, logits_f32, &.{ 1, 1, @intCast(vocab) });
    }

    fn deinitFn(ptr: *anyopaque, allocator: std.mem.Allocator) void {
        const self: *MuseGlimmerNativeOnlyAdapter = @ptrCast(@alignCast(ptr));
        if (self.vision) |v| v.deinit();
        self.runner.deinit();
        allocator.free(self.model_path);
        _ = pthread.pthread_mutex_destroy(&self.mu);
        allocator.destroy(self);
    }
};

const muse_native_batch_ops = generation.NativeBatchOps{
    .max_slots = 2,
    .prefillSlot = &MuseGlimmerNativeOnlyAdapter.prefillSlotNative,
    .stepBatchSpeculative = &MuseGlimmerNativeOnlyAdapter.stepBatchSpeculativeNative,
    .stepBatchSpeculativeSampled = &MuseGlimmerNativeOnlyAdapter.stepBatchSpeculativeSampledNative,
    .releaseSlot = &MuseGlimmerNativeOnlyAdapter.releaseSlotNative,
};

const muse_native_decode_ops = generation.NativeDecodeOps{
    .forward = &MuseGlimmerNativeOnlyAdapter.nativeForwardTokens,
    .reset = &MuseGlimmerNativeOnlyAdapter.nativeReset,
    .stepSpeculative = &MuseGlimmerNativeOnlyAdapter.nativeStepSpeculative,
    .stepSpeculativeSampled = &MuseGlimmerNativeOnlyAdapter.nativeStepSpeculativeSampled,
    .batch = &muse_native_batch_ops,
};

const muse_native_only_lifecycle = generation.LifecycleOps{
    .internal_cache = true,
    .mlx_free = true,
    .configureKvQuant = &MuseGlimmerNativeOnlyAdapter.configureKvQuantFn,
    .configureSpeculative = &MuseGlimmerNativeOnlyAdapter.configureSpeculativeFn,
    .stop_tokens = &muse_stop_tokens,
};

pub fn load(
    allocator: std.mem.Allocator,
    config_json: []const u8,
    model_path: []const u8,
    ctx: EagerContext,
    stream: c.c.mlx_stream,
    io: std.Io,
) anyerror!ModelVTable {
    _ = ctx;
    _ = stream;
    _ = io;
    {
        const runner = try native_runner_mod.MuseGlimmerNativeRunner.init(allocator, config_json, model_path);
        errdefer runner.deinit();
        const na = try allocator.create(MuseGlimmerNativeOnlyAdapter);
        errdefer allocator.destroy(na);
        const owned_path = try allocator.dupe(u8, model_path);
        errdefer allocator.free(owned_path);
        na.* = .{
            .runner = runner,
            .vision_ops = .{
                .image_token_id = runner.cfg.image_token_id,
                .block_format = .muse_glimmer,
                .inspectImage = &MuseGlimmerNativeOnlyAdapter.visionInspectImage,
                .processImage = &MuseGlimmerNativeOnlyAdapter.visionProcessImage,
                .prefill = &MuseGlimmerNativeOnlyAdapter.visionPrefill,
            },
            .model_path = owned_path,
            .allocator = allocator,
            .mu = undefined,
        };
        _ = pthread.pthread_mutex_init(&na.mu, null);
        std.log.info("[muse_glimmer] Zero-MLX native Metal mode loaded (allocated={d} MiB, budget={d} MiB)", .{
            runner.rt.allocatedBytes() >> 20,
            runner.rt.budgetBytes() >> 20,
        });
        return ModelVTable{
            .forward = &MuseGlimmerNativeOnlyAdapter.forwardCompat,
            .native_decode = &muse_native_decode_ops,
            .vision = &na.vision_ops,
            .lifecycle = &muse_native_only_lifecycle,
            .deinit = &MuseGlimmerNativeOnlyAdapter.deinitFn,
            .config = ModelConfig{
                .num_layers = runner.cfg.text.num_hidden_layers,
                .num_kv_heads = runner.cfg.text.num_key_value_heads,
                .head_dim = runner.cfg.text.head_dim,
                .vocab_size = runner.cfg.text.vocab_size,
                .hidden_size = runner.cfg.text.hidden_size,
                .max_position_embeddings = runner.cfg.text.max_position_embeddings,
            },
            .ptr = na,
        };
    }
}
