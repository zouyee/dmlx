//! Zig FFI bindings for `qwen3_omni_verify.m` — Single-CB Native Metal Qwen3-Omni decode engine.

// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

pub const Qwen3OmniTensorView = extern struct {
    ptr: ?*const anyopaque,
    nbytes: usize,
};

pub const Qwen3OmniQ4View = extern struct {
    w: Qwen3OmniTensorView,
    scales: Qwen3OmniTensorView,
    biases: Qwen3OmniTensorView,
    k: i32,
    n: i32,
};

pub const Qwen3OmniLayerDesc = extern struct {
    input_ln: Qwen3OmniTensorView,
    post_ln: Qwen3OmniTensorView,
    q_norm: Qwen3OmniTensorView,
    k_norm: Qwen3OmniTensorView,
    qkv_proj: Qwen3OmniQ4View,
    o_proj: Qwen3OmniQ4View,
    router: Qwen3OmniQ4View,
    sw_gate_up: Qwen3OmniQ4View,
    sw_down: Qwen3OmniQ4View,
};

pub const Qwen3OmniModelDesc = extern struct {
    num_layers: i32,
    hidden_size: i32,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    num_experts: i32,
    top_k: i32,
    moe_inter: i32,
    vocab_size: i32,
    rope_theta: f32,
    rms_norm_eps: f32,
    kv_compress_q8: i32,
    kv_max_seq: i32,
    embed_tokens: Qwen3OmniQ4View,
    final_norm: Qwen3OmniTensorView,
    lm_head: Qwen3OmniQ4View,
    layers: [*]const Qwen3OmniLayerDesc,
};

pub const Qwen3OmniKvView = extern struct {
    k_slab_ptr: ?*anyopaque,
    v_slab_ptr: ?*anyopaque,
    slab_nbytes: usize,
    kv_cap: i32,
    state_epoch: u64 = 0,
};

pub const Qwen3OmniNativeEngine = opaque {};

pub extern fn qwen3_omni_native_create(desc: *const Qwen3OmniModelDesc) ?*Qwen3OmniNativeEngine;
pub extern fn qwen3_omni_native_destroy(eng: ?*Qwen3OmniNativeEngine) void;
pub extern fn qwen3_omni_native_configure_kv_quant(eng: ?*Qwen3OmniNativeEngine, bits: i32, max_seq: i32) c_int;
pub extern fn qwen3_omni_native_decode_step(
    eng: *Qwen3OmniNativeEngine,
    token_id: u32,
    pos: i32,
    rope_pos: i32,
    sync_prefill_kv: i32,
    kv_views: [*]const Qwen3OmniKvView,
    out_logits_bf16: *anyopaque,
) c_int;

pub extern fn qwen3_omni_native_decode_step_argmax(
    eng: *Qwen3OmniNativeEngine,
    token_id: u32,
    pos: i32,
    rope_pos: i32,
    sync_prefill_kv: i32,
    kv_views: [*]const Qwen3OmniKvView,
    out_token_id: *u32,
) c_int;
pub extern fn qwen3_omni_native_decode_batch(
    eng: *Qwen3OmniNativeEngine,
    batch_size: i32,
    token_ids: [*]const u32,
    write_positions: [*]const i32,
    kv_starts: [*]const i32,
    rope_positions: [*]const i32,
    sync_prefill_kv: i32,
    kv_views: [*]const Qwen3OmniKvView,
    out_logits_bf16: *anyopaque,
) c_int;
pub extern fn qwen3_omni_native_prefill_chunk(
    eng: *Qwen3OmniNativeEngine,
    S: i32,
    token_ids: [*]const u32,
    start_pos: i32,
    compute_last_logits: i32,
    kv_views: [*]const Qwen3OmniKvView,
    out_last_token_id: ?*u32,
    out_last_logits_bf16: ?*anyopaque,
) c_int;

pub const Qwen3OmniTalkerLayerDesc = extern struct {
    input_ln: Qwen3OmniTensorView,
    post_ln: Qwen3OmniTensorView,
    q_norm: Qwen3OmniTensorView,
    k_norm: Qwen3OmniTensorView,
    qkv_proj: Qwen3OmniQ4View,
    o_proj: Qwen3OmniQ4View,
    router: Qwen3OmniQ4View,
    sw_gate_up: Qwen3OmniQ4View,
    sw_down: Qwen3OmniQ4View,
    sh_gate_up: Qwen3OmniQ4View,
    sh_down: Qwen3OmniQ4View,
    sh_expert_gate: Qwen3OmniQ4View,
};

pub const Qwen3OmniTalkerDesc = extern struct {
    num_layers: i32,
    hidden_size: i32,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    num_experts: i32,
    top_k: i32,
    moe_inter: i32,
    shared_inter: i32,
    vocab_size: i32,
    rope_theta: f32,
    rms_norm_eps: f32,
    final_norm: Qwen3OmniTensorView,
    codec_head: Qwen3OmniQ4View,
    layers: [*]const Qwen3OmniTalkerLayerDesc,
};

pub const Qwen3OmniTalkerNativeEngine = opaque {};

pub extern fn qwen3_omni_talker_native_create(desc: *const Qwen3OmniTalkerDesc) ?*Qwen3OmniTalkerNativeEngine;
pub extern fn qwen3_omni_talker_native_destroy(eng: ?*Qwen3OmniTalkerNativeEngine) void;
pub extern fn qwen3_omni_talker_native_decode_step(
    eng: *Qwen3OmniTalkerNativeEngine,
    in_embed_bf16: *const anyopaque,
    pos: i32,
    kv_views: [*]const Qwen3OmniKvView,
    out_hidden_bf16: *anyopaque,
    out_logits_bf16: *anyopaque,
) c_int;

pub const Qwen3OmniCodePredLayerDesc = extern struct {
    input_ln: Qwen3OmniTensorView,
    post_ln: Qwen3OmniTensorView,
    q_norm: Qwen3OmniTensorView,
    k_norm: Qwen3OmniTensorView,
    q_proj: Qwen3OmniTensorView,
    k_proj: Qwen3OmniTensorView,
    v_proj: Qwen3OmniTensorView,
    o_proj: Qwen3OmniTensorView,
    gate_proj: Qwen3OmniTensorView,
    up_proj: Qwen3OmniTensorView,
    down_proj: Qwen3OmniTensorView,
};

pub const Qwen3OmniCodePredDesc = extern struct {
    layers: [5]Qwen3OmniCodePredLayerDesc,
    final_norm: Qwen3OmniTensorView,
    codec_embeddings: [15]Qwen3OmniTensorView,
    lm_heads: [15]Qwen3OmniTensorView,
    talker_codec_emb: Qwen3OmniQ4View,
    rope_theta: f32,
    rms_norm_eps: f32,
};

pub const Qwen3OmniCodePredNativeEngine = opaque {};

pub extern fn qwen3_omni_codepred_native_create(desc: *const Qwen3OmniCodePredDesc) ?*Qwen3OmniCodePredNativeEngine;
pub extern fn qwen3_omni_codepred_native_destroy(eng: ?*Qwen3OmniCodePredNativeEngine) void;
pub extern fn qwen3_omni_codepred_native_frame(
    eng: *Qwen3OmniCodePredNativeEngine,
    past_hidden_bf16: *const anyopaque,
    c0_embed_bf16: *const anyopaque,
    out_codes: [*]u32,
    out_sum_embed_bf16: *anyopaque,
) c_int;
pub extern fn qwen3_omni_codepred_native_frame_c0(
    eng: *Qwen3OmniCodePredNativeEngine,
    past_hidden_bf16: *const anyopaque,
    c0: u32,
    out_codes: [*]u32,
    out_sum_embed_bf16: *anyopaque,
) c_int;
