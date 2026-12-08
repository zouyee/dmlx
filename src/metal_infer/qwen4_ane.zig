//! Zig bindings for `qwen4_ane.{h,m}` — Qwen4 GDN `in_proj_all` ([12352, 2048]) on ANE.

// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

const verify = @import("qwen38_verify.zig");

pub const Qwen4Ane = opaque {};
pub const Qwen4AneSh = opaque {};

pub const hidden: usize = 2048;
pub const out_dim: usize = 12352;
pub const sh_gu: usize = 1056;
pub const sh_inter: usize = 512;
pub const min_rows: usize = 512;
pub const row_step: usize = 640;
pub const functions: usize = 4;
pub const max_rows: usize = min_rows + (functions - 1) * row_step; // 2432

pub extern "c" fn qwen4_ane_create(
    projs: [*]const verify.Qwen38Q4View,
    n_layers: c_int,
    mil: [*]const u8,
    mil_len: usize,
) ?*Qwen4Ane;
pub extern "c" fn qwen4_ane_create_dims(
    projs: [*]const verify.Qwen38Q4View,
    n_layers: c_int,
    in_dim: u32,
    out_dim: u32,
    proc_prefix: [*:0]const u8,
    mil: [*]const u8,
    mil_len: usize,
) ?*Qwen4Ane;
pub extern "c" fn qwen4_ane_destroy(s: ?*Qwen4Ane) void;
pub extern "c" fn qwen4_ane_prepare(s: *Qwen4Ane, gdn_idx: c_int, set: c_int, command_buffer: *anyopaque) c_int;
pub extern "c" fn qwen4_ane_pack(s: *Qwen4Ane, half: c_int, x: *const anyopaque, x_bytes: usize, rows: c_int, command_buffer: *anyopaque) c_int;
pub extern "c" fn qwen4_ane_queue(s: *Qwen4Ane, half: c_int, set: c_int, rows: c_int) c_int;
pub extern "c" fn qwen4_ane_encode_wait(s: *Qwen4Ane, half: c_int, command_buffer: *anyopaque) c_int;
pub extern "c" fn qwen4_ane_failed(s: *Qwen4Ane) c_int;
pub extern "c" fn qwen4_ane_output(s: *Qwen4Ane, half: c_int, bytes: *usize) *anyopaque;

pub extern "c" fn qwen4_ane_sh_create(
    gu: [*]const verify.Qwen38Q4View,
    down: [*]const verify.Qwen38Q4View,
    n_layers: c_int,
    mil: [*]const u8,
    mil_len: usize,
) ?*Qwen4AneSh;
pub extern "c" fn qwen4_ane_sh_destroy(s: ?*Qwen4AneSh) void;
pub extern "c" fn qwen4_ane_sh_prepare(s: *Qwen4AneSh, layer: c_int, set: c_int, command_buffer: *anyopaque) c_int;
pub extern "c" fn qwen4_ane_sh_pack(s: *Qwen4AneSh, half: c_int, x: *const anyopaque, x_bytes: usize, rows: c_int, command_buffer: *anyopaque) c_int;
pub extern "c" fn qwen4_ane_sh_queue(s: *Qwen4AneSh, half: c_int, set: c_int, rows: c_int) c_int;
pub extern "c" fn qwen4_ane_sh_encode_wait(s: *Qwen4AneSh, half: c_int, command_buffer: *anyopaque) c_int;
pub extern "c" fn qwen4_ane_sh_failed(s: *Qwen4AneSh) c_int;
pub extern "c" fn qwen4_ane_sh_output(s: *Qwen4AneSh, half: c_int, bytes: *usize) *anyopaque;
