// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

const std = @import("std");
const image_common = @import("image_common.zig");

pub const patch_size: usize = 20;
pub const merge_size: usize = 2;
pub const cell_size: usize = patch_size * merge_size;
pub const patch_width: usize = 3 * patch_size * patch_size;
pub const max_image_tokens: usize = 1024;

fn compositeAlpha(color: u8, alpha: u8, background: u8) u8 {
    return @intCast((@as(u32, color) * alpha + @as(u32, background) * (255 - alpha) + 127) / 255);
}

fn validateTokenCount(rows: usize, cols: usize) !usize {
    if (rows == 0 or cols == 0) return error.InvalidImageDimensions;
    const tokens = std.math.mul(usize, rows, cols) catch return error.ImageTooLarge;
    if (tokens > max_image_tokens) return error.ImageTooLarge;
    return tokens;
}

fn validateImageDimensions(w: usize, h: usize) !void {
    if (w == 0 or h == 0) return error.InvalidImageDimensions;
    const rows = (h + cell_size - 1) / cell_size;
    const cols = (w + cell_size - 1) / cell_size;
    _ = try validateTokenCount(rows, cols);
}

pub const CpuPreprocessOut = struct {
    pixels_f32: []f32,
    n_patches: usize,
    grid_thw: [3]i32,
    n_image_pad: usize,

    pub fn deinit(self: *CpuPreprocessOut, allocator: std.mem.Allocator) void {
        allocator.free(self.pixels_f32);
    }
};

fn preprocessRgbaCpu(allocator: std.mem.Allocator, rgba: []const u8, h: usize, w: usize) !CpuPreprocessOut {
    if (h == 0 or w == 0 or rgba.len != h * w * 4) return error.InvalidImageDimensions;
    const rows = (h + cell_size - 1) / cell_size;
    const cols = (w + cell_size - 1) / cell_size;
    const tokens = try validateTokenCount(rows, cols);
    const n_patches = std.math.mul(usize, tokens, merge_size * merge_size) catch return error.ImageTooLarge;
    const value_count = std.math.mul(usize, n_patches, patch_width) catch return error.ImageTooLarge;
    const flat = try allocator.alloc(f32, value_count);
    errdefer allocator.free(flat);

    var patch_row: usize = 0;
    for (0..rows) |tr| {
        for (0..cols) |tc| {
            for (0..merge_size) |my| {
                for (0..merge_size) |mx| {
                    const dst = flat[patch_row * patch_width ..][0..patch_width];
                    for (0..patch_size) |py| {
                        for (0..patch_size) |px| {
                            const y = tr * cell_size + my * patch_size + py;
                            const x = tc * cell_size + mx * patch_size + px;
                            for (0..3) |ch| {
                                var raw: f32 = -1.0;
                                if (y < h and x < w) {
                                    const at = (y * w + x) * 4;
                                    const alpha = rgba[at + 3];
                                    const background: u8 = if ((y / 8 + x / 8) % 2 == 0) 204 else 153;
                                    raw = @floatFromInt(compositeAlpha(rgba[at + ch], alpha, background));
                                }
                                dst[(py * patch_size + px) * 3 + ch] = (raw * @as(f32, 0.00392156862745098) - 0.5) / 0.5;
                            }
                        }
                    }
                    patch_row += 1;
                }
            }
        }
    }

    return .{
        .pixels_f32 = flat,
        .n_patches = n_patches,
        .grid_thw = .{ 1, @intCast(rows), @intCast(cols) },
        .n_image_pad = tokens,
    };
}

pub fn preprocessImageBytesCpu(allocator: std.mem.Allocator, bytes: []const u8) !CpuPreprocessOut {
    const dims = try image_common.readImageDimensions(bytes);
    try validateImageDimensions(dims.width, dims.height);
    var dec = try image_common.decodeRgbaBytes(bytes);
    defer dec.deinit();
    return preprocessRgbaCpu(allocator, dec.pixels, dec.height, dec.width);
}

pub const ImageGeometry = struct {
    grid_thw: [3]i32,
    n_image_pad: usize,
};

/// Header-only image inspection: reads dimensions without decoding pixels.
pub fn inspectImageBytes(bytes: []const u8) !ImageGeometry {
    const dims = try image_common.readImageDimensions(bytes);
    const rows = (dims.height + cell_size - 1) / cell_size;
    const cols = (dims.width + cell_size - 1) / cell_size;
    const tokens = try validateTokenCount(rows, cols);
    return .{
        .grid_thw = .{ 1, @intCast(rows), @intCast(cols) },
        .n_image_pad = tokens,
    };
}

pub fn inspectImageFile(allocator: std.mem.Allocator, path: []const u8) !ImageGeometry {
    const bytes = try image_common.readFileBytes(allocator, path);
    defer allocator.free(bytes);
    return inspectImageBytes(bytes);
}

test "Inkling2 preprocess: padding, token geometry, and merge order" {
    const allocator = std.testing.allocator;

    const rgba = try allocator.alloc(u8, 41 * 4);
    defer allocator.free(rgba);
    @memset(rgba, 0);
    for (0..41) |x| rgba[x * 4 + 3] = 255;
    rgba[40 * 4] = 255;
    rgba[40 * 4 + 1] = 255;
    rgba[40 * 4 + 2] = 255;
    var out = try preprocessRgbaCpu(allocator, rgba, 1, 41);
    defer out.deinit(allocator);
    try std.testing.expectEqual([3]i32{ 1, 1, 2 }, out.grid_thw);
    try std.testing.expectEqual(@as(usize, 2), out.n_image_pad);
    try std.testing.expectEqual(@as(usize, 8), out.n_patches);
    const values = out.pixels_f32;
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), values[0], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), values[4 * patch_width], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, (-1.0 - 127.5) / 127.5), values[4 * patch_width + 3], 1e-3);

    const quadrants = try allocator.alloc(u8, 40 * 40 * 4);
    defer allocator.free(quadrants);
    for (0..40) |y| for (0..40) |x| {
        const at = (y * 40 + x) * 4;
        const value: u8 = if (y < 20 and x < 20) 10 else if (y < 20) 20 else if (x < 20) 30 else 40;
        quadrants[at] = value;
        quadrants[at + 1] = value;
        quadrants[at + 2] = value;
        quadrants[at + 3] = 255;
    };
    var merged = try preprocessRgbaCpu(allocator, quadrants, 40, 40);
    defer merged.deinit(allocator);
    const merged_values = merged.pixels_f32;
    for ([_]f32{ 10, 20, 30, 40 }, 0..) |raw, i| {
        try std.testing.expectApproxEqAbs((raw / 255.0 - 0.5) / 0.5, merged_values[i * patch_width], 2e-3);
    }
}

test "Inkling2 preprocess: alpha rounding and token budget" {
    try std.testing.expectEqual(@as(u8, (100 * 128 + 153 * 127 + 127) / 255), compositeAlpha(100, 128, 153));
    try std.testing.expectEqual(@as(u8, 204), compositeAlpha(10, 0, 204));
    try std.testing.expectEqual(@as(usize, 1024), try validateTokenCount(32, 32));
    try std.testing.expectError(error.ImageTooLarge, validateTokenCount(33, 32));
    try std.testing.expectError(error.ImageTooLarge, validateImageDimensions(40 * 33, 40 * 32));
}

test "Inkling2 preprocess: bytes match header inspection" {
    const allocator = std.testing.allocator;
    const path = "tests/fixtures/qwen38_test_64x96.png";
    const bytes = try image_common.readFileBytes(allocator, path);
    defer allocator.free(bytes);
    var from_bytes = try preprocessImageBytesCpu(allocator, bytes);
    defer from_bytes.deinit(allocator);
    try std.testing.expectEqual([3]i32{ 1, 2, 3 }, from_bytes.grid_thw);
    try std.testing.expectEqual(@as(usize, 6), from_bytes.n_image_pad);

    const geom = try inspectImageBytes(bytes);
    try std.testing.expectEqual(from_bytes.grid_thw, geom.grid_thw);
    try std.testing.expectEqual(from_bytes.n_image_pad, geom.n_image_pad);
}
