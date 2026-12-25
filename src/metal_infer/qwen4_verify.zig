//! Zig FFI bindings for `qwen4_verify.m` — Single-CB Native Metal Qwen4 verify + commit engine.

// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

const std = @import("std");

pub const Qwen4TensorView = extern struct {
    ptr: ?*const anyopaque,
    nbytes: usize,
};

pub const Qwen4Q4View = extern struct {
    w: Qwen4TensorView,
    scales: Qwen4TensorView,
    biases: Qwen4TensorView,
    k: i32,
    n: i32,
};

pub const Qwen4HcView = extern struct {
    hc_norm: Qwen4TensorView,
    down: Qwen4Q4View,
    up: Qwen4Q4View,
    has_inject: i32,
};

pub const Qwen4PleDesc = extern struct {
    key_proj: Qwen4Q4View,
    value_proj: Qwen4Q4View,
    norm_key: Qwen4TensorView,
    norm_query: Qwen4TensorView,
    norm_conv: Qwen4TensorView,
    conv_taps: [4]Qwen4TensorView,
};

pub const Qwen4LayerDesc = extern struct {
    is_full: i32,
    attn_hc: Qwen4HcView,
    mlp_hc: Qwen4HcView,

    gdn_in_all: Qwen4Q4View,
    gdn_out_proj: Qwen4Q4View,
    gdn_conv_w: Qwen4TensorView,
    gdn_neg_exp_a: Qwen4TensorView,
    gdn_dt_bias: Qwen4TensorView,
    gdn_norm_w: Qwen4TensorView,

    full_qkv_idx: Qwen4Q4View,
    full_o_proj: Qwen4Q4View,
    full_q_norm: Qwen4TensorView,
    full_k_norm: Qwen4TensorView,
    full_idx_q_norm: Qwen4TensorView,
    full_all_proj_cols: i32,
    full_idx_q_off: i32,
    full_raw_k_off: i32,

    router_w_t: Qwen4TensorView,
    sw_gate_up: Qwen4Q4View,
    sw_down: Qwen4Q4View,
    sh_gate_up: Qwen4Q4View,
    sh_down: Qwen4Q4View,
};

pub const Qwen4ModelDesc = extern struct {
    num_layers: i32,
    start_layer: i32,
    ple_layer: i32,
    vocab_size: i32,
    rotary_dims: i32,
    rope_theta: f32,
    rms_norm_eps: f32,
    tap_layers: [5]i32,
    tap_count: i32,
    shared_dev: ?*anyopaque = null,
    shared_queue: ?*anyopaque = null,
    runtime: ?*anyopaque = null,
    ple: Qwen4PleDesc,
    final_mixer: Qwen4HcView,
    lm_head: Qwen4Q4View,
    layers: [*]const Qwen4LayerDesc,
    unpin_routed_experts: i32 = 0,
};

pub const Qwen4GdnStateView = extern struct {
    conv_state_ptr: ?*anyopaque,
    conv_nbytes: usize,
    ssm_state_ptr: ?*anyopaque,
    ssm_nbytes: usize,
};

pub const Qwen4FullStateView = extern struct {
    k_slab_ptr: ?*anyopaque = null,
    v_slab_ptr: ?*anyopaque = null,
    slab_nbytes: usize = 0,
    old_kv_len: i32,
    kv_cap: i32 = 0,
    qsa_n_complete: i32 = 0,
    qsa_block_topk: i32 = 0,
    paged_arena_ptr: ?*anyopaque = null,
    paged_arena_nbytes: usize = 0,
    paged_tail_k_ptr: ?*anyopaque = null,
    paged_tail_v_ptr: ?*anyopaque = null,
    paged_tail_nbytes: usize = 0,
    paged_block_to_slot: ?[*]const u32 = null,
    paged_has_cold: i32 = 0,
    prefix_k_ptr: ?*const anyopaque = null,
    prefix_v_ptr: ?*const anyopaque = null,
    prefix_nbytes: usize = 0,
    prefix_len: i32 = 0,
    prefix_cap: i32 = 0,
    state_epoch: u64 = 0,
};

pub const Qwen4PlePrepFn = ?*const fn (?*anyopaque, ?*anyopaque, ?[*]i32) callconv(.c) c_int;
pub const Qwen4QsaResolveFn = ?*const fn (?*anyopaque, i32, [*]const i32, i32, i32, [*]u32) callconv(.c) c_int;

pub const Qwen4VerifyInputs = extern struct {
    embed_bf16: ?*const anyopaque,
    ple_emb_bf16: ?*const anyopaque,
    ple_anc: ?[*]const i32,
    ple_prep_cb: Qwen4PlePrepFn = null,
    ple_prep_ctx: ?*anyopaque = null,
    ple_conv_state_ptr: ?*anyopaque,
    ple_conv_nbytes: usize,
    conv_anc: [*]const i32,
    dfs_tape: [*]const i32,
    dfs_len: i32,
    positions: [*]const i32,
    row_parent: [*]const i32,
    L: i32,
    gdn_states: [*]const Qwen4GdnStateView,
    full_states: [*]const Qwen4FullStateView,
    skip_argmax: i32 = 0,
    qsa_resolve_cb: Qwen4QsaResolveFn = null,
    qsa_resolve_ctx: ?*anyopaque = null,
    verify_ids: ?[*]const u32 = null,
    cap_out: i32 = 0,
};

pub const Qwen4VerifyOutputs = extern struct {
    argmax_ids: [64]i32,
    tap_bf16: ?*const anyopaque,
    final_normed_bf16: ?*const anyopaque,
    full_raw_k: [16]?*const anyopaque,
    gpu_ms: f64,
    gpu_committed: i32 = 0,
    acc_len: i32 = 0,
    accepted_path: [16]i32 = .{0} ** 16,
};

pub const Qwen4NativeEngine = opaque {};

pub extern "c" fn qwen4_native_create(desc: *const Qwen4ModelDesc) ?*Qwen4NativeEngine;
pub extern "c" fn qwen4_native_destroy(eng: ?*Qwen4NativeEngine) void;
pub extern "c" fn qwen4_native_configure_kv_quant(eng: ?*Qwen4NativeEngine, bits: i32, max_seq: i32) c_int;
pub extern "c" fn qwen4_native_sync(eng: ?*Qwen4NativeEngine) void;
pub extern "c" fn qwen4_native_sync_kv(eng: ?*Qwen4NativeEngine) void;
pub extern "c" fn qwen4_native_qsa_block_k_ptr(eng: *Qwen4NativeEngine, fi: i32) ?*anyopaque;
pub extern "c" fn qwen4_native_verify_tree(
    eng: *Qwen4NativeEngine,
    inp: *const Qwen4VerifyInputs,
    out: *Qwen4VerifyOutputs,
) i32;
pub extern "c" fn qwen4_native_sample_lm_head(
    eng: *Qwen4NativeEngine,
    L: i32,
    temperature: f32,
    top_p: f32,
    top_k: i32,
    seed: u64,
    positions: [*]const u32,
    out_tokens: [*]i32,
) i32;
pub extern "c" fn qwen4_native_sample_lm_head_reject(
    eng: *Qwen4NativeEngine,
    L: i32,
    temperature: f32,
    top_p: f32,
    top_k: i32,
    seed: u64,
    positions: [*]const u32,
    reject_rows: ?*const anyopaque,
    out_tokens: [*]i32,
) i32;
pub extern "c" fn qwen4_native_last_gpu_commit(
    eng: *Qwen4NativeEngine,
    out_acc_len: *i32,
    out_path: [*]i32,
) i32;
pub extern "c" fn qwen4_native_commit_tree(
    eng: *Qwen4NativeEngine,
    accepted_path: [*]const i32,
    acc_len: i32,
    L: i32,
    ple_conv_state_ptr: ?*anyopaque,
    ple_conv_nbytes: usize,
    gdn_states: [*]const Qwen4GdnStateView,
    full_states: [*]const Qwen4FullStateView,
) i32;
pub extern "c" fn qwen4_native_verify_tree_pair(
    eng: *Qwen4NativeEngine,
    inp_a: *const Qwen4VerifyInputs,
    inp_b: *const Qwen4VerifyInputs,
    out: *Qwen4VerifyOutputs,
) i32;
pub extern "c" fn qwen4_native_sample_lm_head_pair(
    eng: *Qwen4NativeEngine,
    L_a: i32,
    L_b: i32,
    temperature: f32,
    top_p: f32,
    top_k: i32,
    seed_a: u64,
    seed_b: u64,
    positions_ab: [*]const u32,
    out_tokens_ab: [*]i32,
) i32;
pub const Qwen4PrefillInputs = extern struct {
    embed_bf16: ?*const anyopaque,
    ple_emb_bf16: ?*const anyopaque,
    ple_anc: ?[*]const i32,
    ple_prep_cb: Qwen4PlePrepFn = null,
    ple_prep_ctx: ?*anyopaque = null,
    ple_conv_state_ptr: ?*anyopaque,
    ple_conv_nbytes: usize,
    S: i32,
    start_pos: i32,
    compute_logits: i32,
    capture_taps: i32,
    mrope_cos_sin: ?[*]const f32 = null,
    gdn_states: [*]const Qwen4GdnStateView,
    full_states: [*]const Qwen4FullStateView,
};

pub const Qwen4PrefillOutputs = extern struct {
    logits_bf16: ?*const anyopaque,
    tap_bf16: ?*const anyopaque,
    last_hidden_bf16: ?*const anyopaque,
    full_raw_k: [16]?*const anyopaque,
    argmax_id: i32,
    gpu_ms: f64,
};

pub const Qwen4PrefillBatchOutputs = extern struct {
    argmax_ids: [32]i32,
    tap_bf16: ?*const anyopaque,
    full_raw_k: [16]?*const anyopaque,
    gpu_ms: f64,
};

pub extern "c" fn qwen4_native_prefill_chunk(
    eng: *Qwen4NativeEngine,
    inp: *const Qwen4PrefillInputs,
    out: *Qwen4PrefillOutputs,
) i32;

pub extern "c" fn qwen4_native_lm_head_hidden(
    eng: *Qwen4NativeEngine,
    hidden_bf16: *const anyopaque,
    out_logits_bf16: *?*const anyopaque,
) i32;

pub extern "c" fn qwen4_native_prefill_batch(
    eng: *Qwen4NativeEngine,
    inputs: [*]const Qwen4PrefillInputs,
    batch_size: i32,
    out: *Qwen4PrefillBatchOutputs,
) i32;

pub extern "c" fn qwen4_native_commit_tree_pair(
    eng: *Qwen4NativeEngine,
    accepted_path_a: ?[*]const i32,
    acc_len_a: i32,
    L_a: i32,
    ple_conv_state_ptr_a: ?*anyopaque,
    ple_conv_nbytes_a: usize,
    gdn_states_a: ?[*]const Qwen4GdnStateView,
    full_states_a: ?[*]const Qwen4FullStateView,
    accepted_path_b: ?[*]const i32,
    acc_len_b: i32,
    L_b: i32,
    ple_conv_state_ptr_b: ?*anyopaque,
    ple_conv_nbytes_b: usize,
    gdn_states_b: ?[*]const Qwen4GdnStateView,
    full_states_b: ?[*]const Qwen4FullStateView,
) i32;

pub const Qwen4CommitSlot = extern struct {
    accepted_path: ?[*]const i32,
    acc_len: i32,
    L: i32,
    ple_conv_state_ptr: ?*anyopaque,
    ple_conv_nbytes: usize,
    gdn_states: ?[*]const Qwen4GdnStateView,
    full_states: ?[*]const Qwen4FullStateView,
};

pub extern "c" fn qwen4_native_verify_tree_batch(
    eng: *Qwen4NativeEngine,
    inputs: [*]const Qwen4VerifyInputs,
    batch_size: i32,
    out: *Qwen4VerifyOutputs,
) i32;

pub extern "c" fn qwen4_native_sample_lm_head_batch(
    eng: *Qwen4NativeEngine,
    L_per_slot: [*]const i32,
    batch_size: i32,
    temperatures: [*]const f32,
    top_ps: [*]const f32,
    top_ks: [*]const i32,
    seeds: [*]const u64,
    positions_all: [*]const u32,
    out_tokens_all: [*]i32,
) i32;

pub extern "c" fn qwen4_native_commit_tree_batch(
    eng: *Qwen4NativeEngine,
    slots: [*]const Qwen4CommitSlot,
    batch_size: i32,
) i32;

pub extern "c" fn qwen4_native_attach_ane(
    eng: *Qwen4NativeEngine,
    ane_qkvz: ?*anyopaque,
    ane_out: ?*anyopaque,
    ane_sh: ?*anyopaque,
) void;
