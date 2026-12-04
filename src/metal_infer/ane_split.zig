//! Zig bindings for `ane_split.{h,m}`.
const q38_nv = @import("qwen38_verify.zig");

pub const rows: i32 = 1024;
pub const gpu_channels: i32 = 512;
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
pub extern "c" fn ane_split_prepare(s: *AneSplit, layer: c_int, set: c_int) c_int;
pub extern "c" fn ane_split_submit(s: *AneSplit, half: c_int, set: c_int, x: *const anyopaque, x_bytes: usize, rows: c_int) c_int;
pub extern "c" fn ane_split_wait(s: *AneSplit, half: c_int) c_int;
pub extern "c" fn ane_split_output(s: *AneSplit, half: c_int, bytes: *usize) *anyopaque;
pub extern "c" fn ane_split_tx(s: *AneSplit, half: c_int, bytes: *usize) *anyopaque;
