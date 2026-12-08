//! Zig bindings for `ane_split.{h,m}`.

// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

const q38_nv = @import("qwen38_verify.zig");
const c = @import("mlx").c;

pub const min_rows: i32 = 512;
pub const max_rows: i32 = 1280;
pub const hidden: i32 = 5120;
pub const intermediate: i32 = 17408;

pub const AneSplit = opaque {};

pub extern "c" fn ane_split_create(
    gate: [*]const q38_nv.Qwen38Q4View,
    up: [*]const q38_nv.Qwen38Q4View,
    down: [*]const q38_nv.Qwen38Q4View,
    layers: c_int,
    mil: [*]const u8,
    mil_len: usize,
) ?*AneSplit;
pub extern "c" fn ane_split_destroy(s: ?*AneSplit) void;
pub extern "c" fn ane_split_prepare(s: *AneSplit, layer: c_int, set: c_int, command_buffer: *anyopaque) c_int;
pub extern "c" fn ane_split_pack(s: *AneSplit, half: c_int, x: *const anyopaque, x_bytes: usize, rows: c_int, command_buffer: *anyopaque) c_int;
pub extern "c" fn ane_split_queue(s: *AneSplit, half: c_int, set: c_int, rows: c_int) c_int;
pub extern "c" fn ane_split_encode_wait(s: *AneSplit, half: c_int, command_buffer: *anyopaque) c_int;
pub extern "c" fn ane_split_failed(s: *AneSplit) c_int;
pub extern "c" fn ane_split_output(s: *AneSplit, half: c_int, bytes: *usize) *anyopaque;
pub extern "c" fn ane_split_tx(s: *AneSplit, half: c_int, bytes: *usize) *anyopaque;

/// MLX GPU stream access (src/metal_infer/mlx_gpu_stream.cpp).
extern "c" fn dmlx_mlx_gpu_command_buffer(index: c_int) *anyopaque;
extern "c" fn dmlx_mlx_gpu_commit(index: c_int) void;

fn streamIndex(stream: c.c.mlx_stream) c_int {
    var index: c_int = 0;
    _ = c.c.mlx_stream_get_index(&index, stream);
    return index;
}

pub fn commandBuffer(stream: c.c.mlx_stream) *anyopaque {
    return dmlx_mlx_gpu_command_buffer(streamIndex(stream));
}

pub fn commit(stream: c.c.mlx_stream) void {
    dmlx_mlx_gpu_commit(streamIndex(stream));
}
