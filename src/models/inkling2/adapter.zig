// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

const std = @import("std");
const HostTensor = @import("../../host_tensor.zig").HostTensor;
const generation = @import("../../generation.zig");
const inkling2_vit_native = @import("../../vision/inkling2_vit_native.zig");
const inkling2_preprocess = @import("../../vision/inkling2_preprocess.zig");
const native_st = @import("../../native_loader/safetensors.zig");
const spec_common = @import("../common/speculative_common.zig");
const native_adapter = @import("../common/native_adapter.zig");
const gpu_lock = @import("../../gpu_lock.zig");
const native_runner_mod = @import("native_runner.zig");

const posix = @cImport(@cInclude("unistd.h"));
const dspine_companion_dir = "Inkling-2-Mini-DSpine";
const drafter_companion_dir = "Inkling-2-Mini-DFlash2";

// Inkling-2 stop token: `<|return|>` (200006).
pub const inkling2_stop_tokens = [_]u32{200006};

pub const inkling2_stop_protocol = generation.StopProtocol{
    .stop_tokens = &inkling2_stop_tokens,
    .tool_protocol = .inkling_channel,
};

fn isDrafterDir(allocator: std.mem.Allocator, dir: []const u8) bool {
    for ([_][]const u8{ "config.json", "model.safetensors" }) |file| {
        const path = std.fs.path.joinZ(allocator, &.{ dir, file }) catch return false;
        defer allocator.free(path);
        if (posix.access(path.ptr, posix.F_OK) != 0) return false;
    }
    return true;
}

fn hasVisionTower(allocator: std.mem.Allocator, model_path: []const u8) !bool {
    var index = try native_st.buildIndex(allocator, model_path);
    defer index.deinit();
    var it = index.entries.iterator();
    while (it.next()) |entry| {
        const k = entry.key_ptr.*;
        if (std.mem.startsWith(u8, k, "model.vision_tower.") or
            std.mem.startsWith(u8, k, "vision_tower.") or
            std.mem.indexOf(u8, k, "vision_tower.") != null)
        {
            return true;
        }
    }
    return false;
}

const Inkling2VisionExtra = struct {
    vit: ?*inkling2_vit_native.Inkling2VitNative = null,

    pub fn deinit(self: *Inkling2VisionExtra) void {
        if (self.vit) |v| v.deinit();
        self.vit = null;
    }
};

fn configureSpeculativeHook(
    raw_runner: *anyopaque,
    model_path: []const u8,
    allocator: std.mem.Allocator,
    speculative_mtp: ?usize,
) bool {
    const runner: *native_runner_mod.Inkling2NativeRunner = @ptrCast(@alignCast(raw_runner));
    const depth = speculative_mtp orelse {
        runner.disableSpeculative();
        return false;
    };
    if (depth == 0) {
        runner.disableSpeculative();
        return false;
    }
    const resolved = spec_common.resolvePreferredDrafterDir(
        allocator,
        "DMLX_INKLING2_DSPINE_DIR",
        "inkling-2-mini-dspine",
        dspine_companion_dir,
        "DMLX_INKLING2_DFLASH2_DIR",
        "inkling-2-mini-dflash2",
        drafter_companion_dir,
    ) catch null;
    defer if (resolved) |p| allocator.free(p);

    const parent = std.fs.path.dirname(model_path) orelse ".";
    const local_candidates = [_][]const u8{
        std.fs.path.join(allocator, &.{ model_path, "drafter" }) catch {
            runner.disableSpeculative();
            return false;
        },
        std.fs.path.join(allocator, &.{ parent, dspine_companion_dir }) catch {
            runner.disableSpeculative();
            return false;
        },
        std.fs.path.join(allocator, &.{ parent, drafter_companion_dir }) catch {
            runner.disableSpeculative();
            return false;
        },
    };
    defer for (local_candidates) |p| allocator.free(p);
    const dir: []const u8 = if (resolved) |r| r else blk: {
        for (local_candidates) |cand| {
            if (isDrafterDir(allocator, cand)) break :blk cand;
        }
        runner.disableSpeculative();
        return false;
    };
    runner.enableDFlash2(dir, depth) catch |err| {
        std.log.warn("[inkling2] Zero-MLX native drafter init failed ({}); staying in plain decode", .{err});
        runner.disableSpeculative();
        return false;
    };
    return true;
}

fn configureKvQuantHook(raw_runner: *anyopaque, bits: u8, group_size: usize) void {
    _ = group_size;
    const runner: *native_runner_mod.Inkling2NativeRunner = @ptrCast(@alignCast(raw_runner));
    runner.configureKvQuant(bits);
}

const Inkling2Adapter = native_adapter.NativeModelAdapter(
    native_runner_mod.Inkling2NativeRunner,
    Inkling2VisionExtra,
    .{
        .max_batch_slots = 4,
        .stop_tokens = &inkling2_stop_tokens,
        .stop_protocol = inkling2_stop_protocol,
        .configure_speculative_with_path = &configureSpeculativeHook,
        .configure_kv_quant = &configureKvQuantHook,
    },
);

fn ensureVitLocked(self: *Inkling2Adapter) !*inkling2_vit_native.Inkling2VitNative {
    if (self.extra.vit) |v| return v;
    var idx = try native_st.buildIndex(self.allocator, self.model_path);
    defer idx.deinit();
    var pool = native_st.FdPool.init(self.allocator);
    defer pool.deinit();
    const vit = try inkling2_vit_native.Inkling2VitNative.load(
        self.allocator,
        &self.runner.rt,
        &idx,
        &pool,
        self.runner.cfg.vision,
    );
    self.extra.vit = vit;
    return vit;
}

fn visionInspectNative(raw: *anyopaque, image: generation.VisionImage) anyerror!generation.VisionImageInfo {
    const self: *Inkling2Adapter = @ptrCast(@alignCast(raw));
    const geom = switch (image) {
        .path => |path| try inkling2_preprocess.inspectImageFile(self.allocator, path),
        .bytes => |bytes| try inkling2_preprocess.inspectImageBytes(bytes),
    };
    return .{ .block = geom.grid_thw, .n_pads = geom.n_image_pad };
}

fn visionProcessNative(raw: *anyopaque, image: generation.VisionImage) anyerror!generation.VisionImageOut {
    const self: *Inkling2Adapter = @ptrCast(@alignCast(raw));
    self.lock();
    defer self.unlock();
    const vit = try ensureVitLocked(self);
    const file_bytes: ?[]u8 = switch (image) {
        .path => |path| try inkling2_preprocess.readFileBytes(self.allocator, path),
        .bytes => null,
    };
    defer if (file_bytes) |b| self.allocator.free(b);
    const bytes = file_bytes orelse image.bytes;
    var pp = try inkling2_preprocess.preprocessImageBytesCpu(self.allocator, bytes);
    defer pp.deinit(self.allocator);
    const merge: usize = @intCast(self.runner.cfg.vision.adapter_merge_size);
    const gh: usize = @as(usize, @intCast(pp.grid_thw[1])) * merge;
    const gw: usize = @as(usize, @intCast(pp.grid_thw[2])) * merge;
    const feats_f32 = try vit.forward(pp.pixels_f32, gh, gw);
    defer self.allocator.free(feats_f32);
    const h_text: i32 = @intCast(self.runner.cfg.hidden_size);
    const features = try HostTensor.fromData(self.allocator, f32, feats_f32, &.{ @intCast(pp.n_image_pad), h_text });
    errdefer features.deinit();
    return .{ .features = features, .block = pp.grid_thw, .n_pads = pp.n_image_pad, .identity = std.hash.Wyhash.hash(0, bytes) | 1 };
}

fn visionPrefillNative(raw: *anyopaque, ids: []const u32, vision: generation.VisionData) anyerror!HostTensor {
    const self: *Inkling2Adapter = @ptrCast(@alignCast(raw));
    // Lock ordering: acquire `gpu_lock` outside `self.mu` to match `vision_prompt.processImages`.
    const vis_f32: []f32 = blk_vis: {
        gpu_lock.lock();
        defer gpu_lock.unlock();
        break :blk_vis try self.allocator.dupe(f32, try vision.features.dataSlice(f32));
    };
    defer self.allocator.free(vis_f32);

    const vocab: usize = @intCast(self.runner.cfg.unpadded_vocab_size);
    const logits_f32 = try self.allocator.alloc(f32, vocab);
    defer self.allocator.free(logits_f32);
    {
        self.lock();
        defer self.unlock();
        try self.runner.reset();
        _ = try self.runner.forwardTokensWithVision(ids, self.runner.cfg.image_token_id, vis_f32, logits_f32);
    }
    return HostTensor.fromData(self.allocator, f32, logits_f32, &.{ 1, 1, @intCast(vocab) });
}

pub fn load(
    allocator: std.mem.Allocator,
    model_path: []const u8,
    io: std.Io,
) !generation.ModelVTable {
    const cfg_path = try std.fs.path.join(allocator, &.{ model_path, "config.json" });
    defer allocator.free(cfg_path);
    const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, allocator, .limited(8 * 1024 * 1024));
    defer allocator.free(cfg_bytes);
    const runner = try native_runner_mod.Inkling2NativeRunner.init(allocator, cfg_bytes, model_path);
    errdefer runner.deinit();
    const vision_available = try hasVisionTower(allocator, model_path);
    const vision_ops: ?generation.VisionOps = if (vision_available) .{
        .image_token_id = runner.cfg.image_token_id,
        .block_format = .inkling2,
        .inspectImage = &visionInspectNative,
        .processImage = &visionProcessNative,
        .prefill = &visionPrefillNative,
    } else null;
    std.log.info("[inkling2] Native Metal mode loaded (allocated={d} MiB, budget={d} MiB, native_vit={})", .{
        runner.rt.allocatedBytes() >> 20,
        runner.rt.budgetBytes() >> 20,
        vision_available,
    });
    return Inkling2Adapter.createVTable(
        allocator,
        runner,
        model_path,
        .{},
        vision_ops,
        .{
            .num_layers = runner.cfg.num_hidden_layers,
            .num_kv_heads = runner.cfg.num_key_value_heads,
            .head_dim = runner.cfg.head_dim,
            .vocab_size = runner.cfg.unpadded_vocab_size,
            .hidden_size = runner.cfg.hidden_size,
            .max_position_embeddings = 131_072,
            .compress_ratios = &.{},
        },
    );
}
