// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0

pub const TensorView = extern struct {
    ptr: ?*const anyopaque,
    nbytes: usize,
};

pub const Q4View = extern struct {
    w: TensorView,
    scales: TensorView,
    biases: TensorView,
    k: i32,
    n: i32,
};

pub const LinearView = extern struct {
    projection: Q4View,
    bias: TensorView,
};

pub const ConvView = extern struct {
    weight: TensorView,
    bias: TensorView,
    kernel: i32,
    dilation: i32,
    stride: i32,
    groups: i32,
};

pub const TransConvView = extern struct {
    weight: TensorView,
    bias: TensorView,
    kernel: i32,
    stride: i32,
};

pub const SnakeView = extern struct {
    exp_alpha: TensorView,
    inv_exp_beta: TensorView,
};

pub const TransformerLayerView = extern struct {
    input_ln: TensorView,
    post_ln: TensorView,
    q_proj: Q4View,
    k_proj: Q4View,
    v_proj: Q4View,
    o_proj: Q4View,
    attn_scale: TensorView,
    gate_proj: Q4View,
    up_proj: Q4View,
    down_proj: Q4View,
    mlp_scale: TensorView,
};

pub const UpsampleView = extern struct {
    transconv: TransConvView,
    dwconv: ConvView,
    norm_w: TensorView,
    norm_b: TensorView,
    pwconv1: LinearView,
    pwconv2: LinearView,
    gamma: TensorView,
};

pub const ResidualView = extern struct {
    act1: SnakeView,
    conv1: ConvView,
    act2: SnakeView,
    conv2: ConvView,
};

pub const DecoderBlockView = extern struct {
    snake: SnakeView,
    transconv: TransConvView,
    residual: [3]ResidualView,
};

pub const ModelView = extern struct {
    num_layers: i32,
    hidden_size: i32,
    num_heads: i32,
    head_dim: i32,
    intermediate_size: i32,
    sliding_window: i32,
    rope_theta: f32,
    rms_norm_eps: f32,
    code_embedding: Q4View,
    layers: [8]TransformerLayerView,
    pre_norm: TensorView,
    upsample: [2]UpsampleView,
    dec_in: ConvView,
    dec_blocks: [4]DecoderBlockView,
    dec_snake: SnakeView,
    dec_out: ConvView,
};

pub const NativeEngine = opaque {};

pub extern fn c2w_native_create(model: *const ModelView) ?*NativeEngine;
pub extern fn c2w_native_destroy(engine: ?*NativeEngine) void;
pub extern fn c2w_native_reset(engine: *NativeEngine) void;
pub extern fn c2w_native_decode(
    engine: *NativeEngine,
    frames: [*]const u32,
    frame_count: i32,
    out_pcm: *anyopaque,
) c_int;
