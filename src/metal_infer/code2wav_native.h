// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0

#ifndef DMLX_CODE2WAV_NATIVE_H
#define DMLX_CODE2WAV_NATIVE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const void *ptr;
    size_t nbytes;
} C2WTensorView;

typedef struct {
    C2WTensorView w;
    C2WTensorView scales;
    C2WTensorView biases;
    int32_t k;
    int32_t n;
} C2WQ4View;

typedef struct {
    C2WQ4View projection;
    C2WTensorView bias;
} C2WLinearView;

typedef struct {
    C2WTensorView weight;
    C2WTensorView bias;
    int32_t kernel;
    int32_t dilation;
    int32_t stride;
    int32_t groups;
} C2WConvView;

typedef struct {
    C2WTensorView weight;
    C2WTensorView bias;
    int32_t kernel;
    int32_t stride;
} C2WTransConvView;

typedef struct {
    C2WTensorView exp_alpha;
    C2WTensorView inv_exp_beta;
} C2WSnakeView;

typedef struct {
    C2WTensorView input_ln;
    C2WTensorView post_ln;
    C2WQ4View q_proj;
    C2WQ4View k_proj;
    C2WQ4View v_proj;
    C2WQ4View o_proj;
    C2WTensorView attn_scale;
    C2WQ4View gate_proj;
    C2WQ4View up_proj;
    C2WQ4View down_proj;
    C2WTensorView mlp_scale;
} C2WTransformerLayerView;

typedef struct {
    C2WTransConvView transconv;
    C2WConvView dwconv;
    C2WTensorView norm_w;
    C2WTensorView norm_b;
    C2WLinearView pwconv1;
    C2WLinearView pwconv2;
    C2WTensorView gamma;
} C2WUpsampleView;

typedef struct {
    C2WSnakeView act1;
    C2WConvView conv1;
    C2WSnakeView act2;
    C2WConvView conv2;
} C2WResidualView;

typedef struct {
    C2WSnakeView snake;
    C2WTransConvView transconv;
    C2WResidualView residual[3];
} C2WDecoderBlockView;

typedef struct {
    int32_t num_layers;
    int32_t hidden_size;
    int32_t num_heads;
    int32_t head_dim;
    int32_t intermediate_size;
    int32_t sliding_window;
    float rope_theta;
    float rms_norm_eps;
    C2WQ4View code_embedding;
    C2WTransformerLayerView layers[8];
    C2WTensorView pre_norm;
    C2WUpsampleView upsample[2];
    C2WConvView dec_in;
    C2WDecoderBlockView dec_blocks[4];
    C2WSnakeView dec_snake;
    C2WConvView dec_out;
} C2WModelView;

typedef struct C2WNativeEngine C2WNativeEngine;

C2WNativeEngine *c2w_native_create(const C2WModelView *model);
void c2w_native_destroy(C2WNativeEngine *engine);
void c2w_native_reset(C2WNativeEngine *engine);
int c2w_native_decode(
    C2WNativeEngine *engine,
    const uint32_t *frames,
    int32_t frame_count,
    float *out_pcm
);

#ifdef __cplusplus
}
#endif
#endif
