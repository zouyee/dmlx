// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

const std = @import("std");
const c = @import("mlx").c;
const array_mod = @import("mlx").array;
const ops = @import("mlx").ops;
const safetensors_reader = @import("mlx").safetensors_reader;
const qwen38_vit = @import("../../vision/qwen38_vit.zig");
const qwen38_preprocess = @import("../../vision/qwen38_preprocess.zig");
const config_mod = @import("config.zig");
const thinker_mod = @import("thinker.zig");

const Array = array_mod.Array;
const EagerContext = ops.EagerContext;
const VisionEncoderConfig = config_mod.VisionEncoderConfig;
const loadRequired = thinker_mod.loadRequired;

pub const EncodedImage = struct {
    embeds: Array, // [n_image_pad, out_hidden_size]
    deepstack: [3]Array, // 3 x [n_image_pad, out_hidden_size]
    n_image_pad: usize,
    grid_thw_merge: [3]i32,

    pub fn deinit(self: *EncodedImage) void {
        self.embeds.deinit();
        for (&self.deepstack) |*d| d.deinit();
    }

    pub fn clone(self: *const EncodedImage) !EncodedImage {
        var embeds_handle = c.c.mlx_array_new();
        errdefer _ = c.c.mlx_array_free(embeds_handle);
        try c.check(c.c.mlx_array_set(&embeds_handle, self.embeds.inner));
        var deepstack: [3]Array = undefined;
        var built: usize = 0;
        errdefer for (deepstack[0..built]) |array| array.deinit();
        for (self.deepstack, 0..) |array, index| {
            var handle = c.c.mlx_array_new();
            errdefer _ = c.c.mlx_array_free(handle);
            try c.check(c.c.mlx_array_set(&handle, array.inner));
            deepstack[index] = Array.fromHandle(handle);
            built += 1;
        }
        return .{
            .embeds = Array.fromHandle(embeds_handle),
            .deepstack = deepstack,
            .n_image_pad = self.n_image_pad,
            .grid_thw_merge = self.grid_thw_merge,
        };
    }
};

/// Qwen3-Omni Vision Tower (27-layer ViT + 3 DeepStack mergers at layers 8, 16, 24).
/// Reuses `qwen38_vit.Qwen38Vit` and `qwen38_preprocess` directly.
pub const VisionTower = struct {
    allocator: std.mem.Allocator,
    ctx: EagerContext,
    cfg: VisionEncoderConfig,
    weights: std.StringHashMap(Array),
    vit: qwen38_vit.Qwen38Vit,
    deepstack_mergers: [3]qwen38_vit.Qwen38Vit.DeepstackMerger,

    pub fn load(
        allocator: std.mem.Allocator,
        ctx: EagerContext,
        index: *safetensors_reader.TensorIndex,
        cfg: VisionEncoderConfig,
    ) !VisionTower {
        var weights = std.StringHashMap(Array).init(allocator);
        errdefer {
            var it = weights.iterator();
            while (it.next()) |e| {
                allocator.free(e.key_ptr.*);
                e.value_ptr.deinit();
            }
            weights.deinit();
        }

        // Load all `thinker.vision_tower.*` tensors stripping `"thinker."` so
        // `Qwen38Vit.init` matches `"vision_tower.*"` directly.
        const fixed_keys = [_][]const u8{
            "vision_tower.patch_embed.proj.weight",
            "vision_tower.patch_embed.proj.bias",
            "vision_tower.pos_embed.weight",
            "vision_tower.merger.norm.weight",
            "vision_tower.merger.norm.bias",
            "vision_tower.merger.linear_fc1.weight",
            "vision_tower.merger.linear_fc1.bias",
            "vision_tower.merger.linear_fc2.weight",
            "vision_tower.merger.linear_fc2.bias",
        };
        for (fixed_keys) |k| _ = try loadIntoMap(allocator, index, &weights, k);

        var buf: [256]u8 = undefined;
        const blk_suffixes = [_][]const u8{
            "norm1.weight",          "norm1.bias",
            "attn.qkv.weight",       "attn.qkv.bias",
            "attn.proj.weight",      "attn.proj.bias",
            "norm2.weight",          "norm2.bias",
            "mlp.linear_fc1.weight", "mlp.linear_fc1.bias",
            "mlp.linear_fc2.weight", "mlp.linear_fc2.bias",
        };
        for (0..cfg.depth) |bi| {
            for (blk_suffixes) |suf| {
                const k = try std.fmt.bufPrint(&buf, "vision_tower.blocks.{d}.{s}", .{ bi, suf });
                _ = try loadIntoMap(allocator, index, &weights, k);
            }
        }

        const ds_suffixes = [_][]const u8{
            "norm.weight",       "norm.bias",
            "linear_fc1.weight", "linear_fc1.bias",
            "linear_fc2.weight", "linear_fc2.bias",
        };
        var ds_mergers: [3]qwen38_vit.Qwen38Vit.DeepstackMerger = undefined;
        for (0..3) |di| {
            var arrs: [6]Array = undefined;
            for (ds_suffixes, 0..) |suf, si| {
                const k = try std.fmt.bufPrint(&buf, "vision_tower.deepstack_merger_list.{d}.{s}", .{ di, suf });
                arrs[si] = try loadIntoMap(allocator, index, &weights, k);
            }
            ds_mergers[di] = .{
                .norm_w = arrs[0],
                .norm_b = arrs[1],
                .fc1_w = arrs[2],
                .fc1_b = arrs[3],
                .fc2_w = arrs[4],
                .fc2_b = arrs[5],
            };
        }

        const pos_w = weights.get("vision_tower.pos_embed.weight").?;
        const vit_cfg = qwen38_vit.Qwen38VitConfig{
            .depth = cfg.depth,
            .hidden = @intCast(cfg.hidden_size),
            .heads = 16,
            .intermediate = @intCast(cfg.intermediate_size),
            .patch = @intCast(cfg.patch_size),
            .temporal_patch = 2,
            .merge = @intCast(cfg.spatial_merge_size),
            .out_hidden = @intCast(cfg.out_hidden_size),
            .num_pos = pos_w.shape()[0],
            .in_ch = 3,
        };
        var vit = try qwen38_vit.Qwen38Vit.init(allocator, ctx, vit_cfg, &weights);
        // Disable mx.compile on Omni VisionTower: Realtime binds a per-turn/per-session
        // GPU stream via bindStream(), whereas mx.compile bakes the initial stream handle.
        vit.compile_enabled = false;

        return .{
            .allocator = allocator,
            .ctx = ctx,
            .cfg = cfg,
            .weights = weights,
            .vit = vit,
            .deepstack_mergers = ds_mergers,
        };
    }

    pub fn deinit(self: *VisionTower) void {
        self.vit.deinit();
        var it = self.weights.iterator();
        while (it.next()) |e| {
            self.allocator.free(e.key_ptr.*);
            e.value_ptr.deinit();
        }
        self.weights.deinit();
    }

    /// Encode raw JPEG/PNG bytes into visual tokens + 3 DeepStack residual tensors.
    pub fn encodeImageBytes(self: *VisionTower, image_bytes: []const u8, max_pixels: ?i64) !EncodedImage {
        qwen38_preprocess.setMaxPixelsOverride(max_pixels);
        defer qwen38_preprocess.setMaxPixelsOverride(null);

        var prep = try qwen38_preprocess.preprocessImageBytes(self.allocator, self.ctx, image_bytes);
        defer prep.deinit();

        const out = try self.vit.forwardWithDeepstack(
            prep.pixels,
            prep.grid_thw[0],
            prep.grid_thw[1],
            prep.grid_thw[2],
            self.cfg.deepstack_visual_indexes,
            self.deepstack_mergers,
        );
        // Materialize ViT outputs before Thinker prefill so 27-layer ViT intermediates
        // are released instead of overlapping with 48-layer Thinker prefill buffers.
        try out.merged.eval();
        for (out.deepstack) |ds| try ds.eval();
        return .{
            .embeds = out.merged,
            .deepstack = out.deepstack,
            .n_image_pad = prep.n_image_pad,
            .grid_thw_merge = .{
                prep.grid_thw[0],
                @divExact(prep.grid_thw[1], 2),
                @divExact(prep.grid_thw[2], 2),
            },
        };
    }
};

fn loadIntoMap(
    allocator: std.mem.Allocator,
    index: *safetensors_reader.TensorIndex,
    map: *std.StringHashMap(Array),
    short_key: []const u8,
) !Array {
    var full_buf: [280]u8 = undefined;
    const full_key = try std.fmt.bufPrint(&full_buf, "thinker.{s}", .{short_key});
    var arr = try loadRequired(index, full_key);
    errdefer arr.deinit();
    const owned_key = try allocator.dupe(u8, short_key);
    errdefer allocator.free(owned_key);
    try map.put(owned_key, arr);
    return arr;
}
