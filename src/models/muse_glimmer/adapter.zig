// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

const std = @import("std");
const HostTensor = @import("../../host_tensor.zig").HostTensor;
const generation = @import("../../generation.zig");
const qwen38_preprocess = @import("../../vision/qwen38_preprocess.zig");
pub const config_mod = @import("config.zig");
pub const native_runner_mod = @import("native_runner.zig");
pub const vision_native_mod = @import("vision_native.zig");
const st_mod = @import("../../native_loader/safetensors.zig");
const spec_common = @import("../common/speculative_common.zig");
const native_adapter = @import("../common/native_adapter.zig");
const gpu_lock = @import("../../gpu_lock.zig");

const ModelVTable = generation.ModelVTable;
const ModelConfig = generation.ModelConfig;
const VisionImage = generation.VisionImage;
const VisionImageInfo = generation.VisionImageInfo;
const VisionImageOut = generation.VisionImageOut;
const VisionData = generation.VisionData;

// Muse Glimmer 1.5 special stop token IDs: `<|end_of_text|>` (200001) and `<|eot|>` (200008).
// `<|eom|>` (200007) also terminates `to=self` / `to=commentary` blocks, so tool-call `<|eom|>`
// stops are handled contextually by `muse_output.Splitter` instead of here.
pub const muse_stop_tokens = [_]u32{ 200001, 200008 };

pub const muse_stop_protocol = generation.StopProtocol{
    .stop_tokens = &muse_stop_tokens,
    .tool_protocol = .muse_channel,
    .tool_call_end_token = 200007,
};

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

const MuseVisionExtra = struct {
    vision: ?*vision_native_mod.MuseGlimmerVisionNative = null,
    vision_checked: bool = false,

    pub fn deinit(self: *MuseVisionExtra) void {
        if (self.vision) |v| v.deinit();
        self.vision = null;
    }
};

fn configureSpeculativeHook(raw_runner: *anyopaque, allocator: std.mem.Allocator, speculative_mtp: ?usize) bool {
    const runner: *native_runner_mod.MuseGlimmerNativeRunner = @ptrCast(@alignCast(raw_runner));
    const depth = speculative_mtp orelse {
        runner.disableSpeculative();
        return false;
    };
    if (depth == 0) {
        runner.disableSpeculative();
        return false;
    }
    runner.spec.setMaxNodes(@min(depth, 7));
    const dir_opt = spec_common.resolvePreferredDrafterDir(
        allocator,
        "DMLX_MUSE_DSPINE_DIR",
        "muse-glimmer-1.5-30b-dspine",
        "Muse-Glimmer-1.5-30B-DSpine",
        "DMLX_MUSE_DFLASH2_DIR",
        "muse-glimmer-1.5-30b-dflash2",
        "Muse-Glimmer-1.5-30B-assistant",
    ) catch |err| {
        std.log.warn("[MuseGlimmer] drafter dir resolution failed ({}); using Dual-SAM only", .{err});
        return true;
    };
    if (dir_opt) |dir| {
        defer allocator.free(dir);
        runner.enableDFlash2(dir, depth) catch |err| {
            std.log.warn("[MuseGlimmer] Zero-MLX native drafter init failed ({}); using Dual-SAM only", .{err});
        };
    }
    return true;
}

fn configureKvQuantHook(raw_runner: *anyopaque, bits: u8, group_size: usize) void {
    _ = group_size;
    const runner: *native_runner_mod.MuseGlimmerNativeRunner = @ptrCast(@alignCast(raw_runner));
    runner.configureKvQuant(bits);
}

const MuseAdapter = native_adapter.NativeModelAdapter(
    native_runner_mod.MuseGlimmerNativeRunner,
    MuseVisionExtra,
    .{
        .max_batch_slots = 2,
        .stop_tokens = &muse_stop_tokens,
        .stop_protocol = muse_stop_protocol,
        .configure_speculative = &configureSpeculativeHook,
        .configure_kv_quant = &configureKvQuantHook,
    },
);

fn ensureVisionLocked(self: *MuseAdapter) !*vision_native_mod.MuseGlimmerVisionNative {
    if (self.extra.vision) |v| return v;
    if (self.extra.vision_checked) return error.VisionModelNotLoaded;
    self.extra.vision_checked = true;
    var idx = try st_mod.buildIndex(self.allocator, self.model_path);
    defer idx.deinit();
    var pool = st_mod.FdPool.init(self.allocator);
    defer pool.deinit();
    self.extra.vision = try vision_native_mod.MuseGlimmerVisionNative.loadIfPresent(
        self.allocator,
        &self.runner.rt,
        &idx,
        &pool,
        self.runner.cfg,
    );
    return self.extra.vision orelse error.VisionModelNotLoaded;
}

fn visionInspectImage(ptr: *anyopaque, image: VisionImage) anyerror!VisionImageInfo {
    const self: *MuseAdapter = @ptrCast(@alignCast(ptr));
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
    const self: *MuseAdapter = @ptrCast(@alignCast(ptr));
    self.lock();
    defer self.unlock();
    const vis = try ensureVisionLocked(self);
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
    const feats = try HostTensor.fromData(self.allocator, f32, encoded, &.{ @intCast(n_pads), @intCast(h_text) });
    return .{
        .features = feats,
        .block = .{ 1, @intCast(mh), @intCast(mw) },
        .n_pads = n_pads,
        .identity = std.hash.Wyhash.hash(0, raw_bytes),
    };
}

fn visionPrefill(ptr: *anyopaque, ids: []const u32, vision: VisionData) anyerror!HostTensor {
    const self: *MuseAdapter = @ptrCast(@alignCast(ptr));
    // Lock ordering: acquire `gpu_lock` outside `self.mu` to match `vision_prompt.processImages`.
    const vis_f32: []f32 = blk_vis: {
        gpu_lock.lock();
        defer gpu_lock.unlock();
        break :blk_vis try self.allocator.dupe(f32, try vision.features.dataSlice(f32));
    };
    defer self.allocator.free(vis_f32);

    const vocab = self.runner.cfg.text.vocab_size;
    const logits_f32 = try self.allocator.alloc(f32, vocab);
    defer self.allocator.free(logits_f32);
    {
        self.lock();
        defer self.unlock();
        _ = try self.runner.forwardWithVisionEmbeds(ids, self.runner.cfg.image_token_id, vis_f32, logits_f32);
    }
    return HostTensor.fromData(self.allocator, f32, logits_f32, &.{ 1, 1, @intCast(vocab) });
}

pub fn load(
    allocator: std.mem.Allocator,
    config_json: []const u8,
    model_path: []const u8,
    io: std.Io,
) anyerror!ModelVTable {
    _ = io;
    const runner = try native_runner_mod.MuseGlimmerNativeRunner.init(allocator, config_json, model_path);
    errdefer runner.deinit();

    const vision_ops = generation.VisionOps{
        .image_token_id = runner.cfg.image_token_id,
        .block_format = .muse_glimmer,
        .inspectImage = &visionInspectImage,
        .processImage = &visionProcessImage,
        .prefill = &visionPrefill,
    };

    std.log.info("[muse_glimmer] Native Metal mode loaded (allocated={d} MiB, budget={d} MiB)", .{
        runner.rt.allocatedBytes() >> 20,
        runner.rt.budgetBytes() >> 20,
    });
    return MuseAdapter.createVTable(
        allocator,
        runner,
        model_path,
        .{},
        vision_ops,
        ModelConfig{
            .num_layers = runner.cfg.text.num_hidden_layers,
            .num_kv_heads = runner.cfg.text.num_key_value_heads,
            .head_dim = runner.cfg.text.head_dim,
            .vocab_size = runner.cfg.text.vocab_size,
            .hidden_size = runner.cfg.text.hidden_size,
            .max_position_embeddings = runner.cfg.text.max_position_embeddings,
        },
    );
}
