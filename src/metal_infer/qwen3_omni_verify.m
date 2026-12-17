// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdlib.h>
#include <string.h>
#include "metal_common.h"
#include "qwen3_omni_verify.h"
#include "qwen3_omni_verify_kernels.h"

#define OMNI_MAX_LAYERS 64
#define OMNI_MAX_BATCH 8

typedef struct {
    DmlxBufSlice input_ln;
    DmlxBufSlice post_ln;
    DmlxBufSlice q_norm;
    DmlxBufSlice k_norm;
    DmlxQ4Buf qkv_proj;
    DmlxQ4Buf o_proj;
    DmlxQ4Buf router;
    DmlxQ4Buf sw_gate_up;
    DmlxQ4Buf sw_down;
} OmniLayerMetal;

struct Qwen3OmniNativeEngine {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    id<MTLResidencySet> rset API_AVAILABLE(macos(15.0));

    id<MTLComputePipelineState> p_embed_q4;
    id<MTLComputePipelineState> p_rmsnorm;
    id<MTLComputePipelineState> p_q4_gemv;
    id<MTLComputePipelineState> p_qk_norm_rope_kvwrite;
    id<MTLComputePipelineState> p_gqa_decode_attn;
    id<MTLComputePipelineState> p_rmsnorm_router_q4_topk8;
    id<MTLComputePipelineState> p_moe_gu_swiglu_q4;
    id<MTLComputePipelineState> p_moe_down_combine_q4;
    id<MTLComputePipelineState> p_qk_norm_rope_kvwrite_q8;
    id<MTLComputePipelineState> p_gqa_decode_attn_q8;
    id<MTLComputePipelineState> p_embed_q4_batch;
    id<MTLComputePipelineState> p_rmsnorm_batch;
    id<MTLComputePipelineState> p_q4_gemv_batch;
    id<MTLComputePipelineState> p_qk_norm_rope_kvwrite_batch;
    id<MTLComputePipelineState> p_gqa_decode_attn_batch;
    id<MTLComputePipelineState> p_rmsnorm_router_q4_topk8_batch;
    id<MTLComputePipelineState> p_moe_gu_swiglu_q4_batch;
    id<MTLComputePipelineState> p_moe_down_combine_q4_batch;

    int32_t num_layers;
    int32_t vocab_size;
    float rope_theta;
    float rms_norm_eps;

    DmlxQ4Buf embed_tokens;
    DmlxBufSlice final_norm;
    DmlxQ4Buf lm_head;
    OmniLayerMetal layers[OMNI_MAX_LAYERS];

    id<MTLBuffer> b_h;
    id<MTLBuffer> b_normed;
    id<MTLBuffer> b_qkv;
    id<MTLBuffer> b_q_rope;
    id<MTLBuffer> b_attn_out;
    id<MTLBuffer> b_top_idx;
    id<MTLBuffer> b_top_w;
    id<MTLBuffer> b_moe_mid;
    id<MTLBuffer> b_logits;
    id<MTLBuffer> b_batch_toks;
    id<MTLBuffer> b_batch_pos;
    id<MTLBuffer> b_batch_kv_start;
    id<MTLBuffer> b_batch_rope;

    DmlxCachedBufSlice kv_k_cache[OMNI_MAX_LAYERS];
    DmlxCachedBufSlice kv_v_cache[OMNI_MAX_LAYERS];

    DmlxKvQ8Bank kv_q8;
};

static inline DmlxQ4Buf wrap_omni_q4(id<MTLDevice> dev, Qwen3OmniQ4View v, NSMutableArray *res) {
    return dmlx_wrap_q4(dev,
                        v.w.ptr, v.w.nbytes,
                        v.scales.ptr, v.scales.nbytes,
                        v.biases.ptr, v.biases.nbytes,
                        v.k, v.n, res);
}

Qwen3OmniNativeEngine *qwen3_omni_native_create(const Qwen3OmniModelDesc *desc) {
    if (!desc || desc->num_layers <= 0 || desc->num_layers > OMNI_MAX_LAYERS) return NULL;
    if (desc->hidden_size != 2048 || desc->num_heads != 32 || desc->num_kv_heads != 4 ||
        desc->head_dim != 128 || desc->num_experts != 128 || desc->top_k != 8 ||
        desc->moe_inter != 768) {
        return NULL;
    }

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return NULL;
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) return NULL;

        id<MTLLibrary> lib = dmlx_compile_library(dev, kQwen3OmniVerifyMetalSource, YES, 0, "qwen3_omni");
        if (!lib) return NULL;

        Qwen3OmniNativeEngine *eng = (Qwen3OmniNativeEngine *)calloc(1, sizeof(Qwen3OmniNativeEngine));
        if (!eng) return NULL;

        eng->dev = dev;
        eng->queue = queue;
        eng->lib = lib;
        eng->num_layers = desc->num_layers;
        eng->vocab_size = desc->vocab_size;
        eng->rope_theta = desc->rope_theta;
        eng->rms_norm_eps = desc->rms_norm_eps;

        eng->p_embed_q4                = dmlx_make_pso(dev, lib, "omni_embed_q4", "qwen3_omni");
        eng->p_rmsnorm                 = dmlx_make_pso(dev, lib, "omni_rmsnorm", "qwen3_omni");
        eng->p_q4_gemv                 = dmlx_make_pso(dev, lib, "omni_q4_gemv", "qwen3_omni");
        eng->p_qk_norm_rope_kvwrite    = dmlx_make_pso(dev, lib, "omni_qk_norm_rope_kvwrite", "qwen3_omni");
        eng->p_gqa_decode_attn         = dmlx_make_pso(dev, lib, "omni_gqa_decode_attn", "qwen3_omni");
        eng->p_rmsnorm_router_q4_topk8 = dmlx_make_pso(dev, lib, "omni_rmsnorm_router_q4_topk8", "qwen3_omni");
        eng->p_moe_gu_swiglu_q4        = dmlx_make_pso(dev, lib, "omni_moe_gu_swiglu_q4", "qwen3_omni");
        eng->p_moe_down_combine_q4     = dmlx_make_pso(dev, lib, "omni_moe_down_combine_q4", "qwen3_omni");
        eng->p_qk_norm_rope_kvwrite_q8 = dmlx_make_pso(dev, lib, "omni_qk_norm_rope_kvwrite_q8", "qwen3_omni");
        eng->p_gqa_decode_attn_q8      = dmlx_make_pso(dev, lib, "omni_gqa_decode_attn_q8", "qwen3_omni");
        eng->p_embed_q4_batch                = dmlx_make_pso(dev, lib, "omni_embed_q4_batch", "qwen3_omni");
        eng->p_rmsnorm_batch                 = dmlx_make_pso(dev, lib, "omni_rmsnorm_batch", "qwen3_omni");
        eng->p_q4_gemv_batch                 = dmlx_make_pso(dev, lib, "omni_q4_gemv_batch", "qwen3_omni");
        eng->p_qk_norm_rope_kvwrite_batch    = dmlx_make_pso(dev, lib, "omni_qk_norm_rope_kvwrite_batch", "qwen3_omni");
        eng->p_gqa_decode_attn_batch         = dmlx_make_pso(dev, lib, "omni_gqa_decode_attn_batch", "qwen3_omni");
        eng->p_rmsnorm_router_q4_topk8_batch = dmlx_make_pso(dev, lib, "omni_rmsnorm_router_q4_topk8_batch", "qwen3_omni");
        eng->p_moe_gu_swiglu_q4_batch        = dmlx_make_pso(dev, lib, "omni_moe_gu_swiglu_q4_batch", "qwen3_omni");
        eng->p_moe_down_combine_q4_batch     = dmlx_make_pso(dev, lib, "omni_moe_down_combine_q4_batch", "qwen3_omni");

        if (!eng->p_embed_q4 || !eng->p_rmsnorm || !eng->p_q4_gemv ||
            !eng->p_qk_norm_rope_kvwrite || !eng->p_gqa_decode_attn ||
            !eng->p_rmsnorm_router_q4_topk8 || !eng->p_moe_gu_swiglu_q4 ||
            !eng->p_moe_down_combine_q4 ||
            !eng->p_qk_norm_rope_kvwrite_q8 || !eng->p_gqa_decode_attn_q8 ||
            !eng->p_embed_q4_batch || !eng->p_rmsnorm_batch || !eng->p_q4_gemv_batch ||
            !eng->p_qk_norm_rope_kvwrite_batch || !eng->p_gqa_decode_attn_batch ||
            !eng->p_rmsnorm_router_q4_topk8_batch || !eng->p_moe_gu_swiglu_q4_batch ||
            !eng->p_moe_down_combine_q4_batch) {
            qwen3_omni_native_destroy(eng);
            return NULL;
        }

        NSMutableArray *res = [NSMutableArray arrayWithCapacity:(NSUInteger)(desc->num_layers * 20 + 16)];
        eng->embed_tokens = wrap_omni_q4(dev, desc->embed_tokens, res);
        eng->final_norm   = dmlx_wrap_ptr(dev, desc->final_norm.ptr, desc->final_norm.nbytes, res);
        eng->lm_head      = wrap_omni_q4(dev, desc->lm_head, res);

        for (int i = 0; i < desc->num_layers; ++i) {
            const Qwen3OmniLayerDesc *ld = &desc->layers[i];
            OmniLayerMetal *ml = &eng->layers[i];
            ml->input_ln   = dmlx_wrap_ptr(dev, ld->input_ln.ptr, ld->input_ln.nbytes, res);
            ml->post_ln    = dmlx_wrap_ptr(dev, ld->post_ln.ptr, ld->post_ln.nbytes, res);
            ml->q_norm     = dmlx_wrap_ptr(dev, ld->q_norm.ptr, ld->q_norm.nbytes, res);
            ml->k_norm     = dmlx_wrap_ptr(dev, ld->k_norm.ptr, ld->k_norm.nbytes, res);
            ml->qkv_proj   = wrap_omni_q4(dev, ld->qkv_proj, res);
            ml->o_proj     = wrap_omni_q4(dev, ld->o_proj, res);
            ml->router     = wrap_omni_q4(dev, ld->router, res);
            ml->sw_gate_up = wrap_omni_q4(dev, ld->sw_gate_up, res);
            ml->sw_down    = wrap_omni_q4(dev, ld->sw_down, res);
        }

        eng->b_h        = dmlx_alloc_shared_buf(dev, OMNI_MAX_BATCH * 2048 * 2, res);
        eng->b_normed   = dmlx_alloc_shared_buf(dev, OMNI_MAX_BATCH * 2048 * 2, res);
        eng->b_qkv      = dmlx_alloc_shared_buf(dev, OMNI_MAX_BATCH * 5120 * 2, res);
        eng->b_q_rope   = dmlx_alloc_shared_buf(dev, OMNI_MAX_BATCH * 4096 * 2, res);
        eng->b_attn_out = dmlx_alloc_shared_buf(dev, OMNI_MAX_BATCH * 4096 * 2, res);
        eng->b_top_idx  = dmlx_alloc_shared_buf(dev, OMNI_MAX_BATCH * 8 * sizeof(uint32_t), res);
        eng->b_top_w    = dmlx_alloc_shared_buf(dev, OMNI_MAX_BATCH * 8 * sizeof(float), res);
        eng->b_moe_mid  = dmlx_alloc_shared_buf(dev, OMNI_MAX_BATCH * 8 * 768 * 2, res);
        eng->b_logits   = dmlx_alloc_shared_buf(dev, (size_t)OMNI_MAX_BATCH * (size_t)desc->vocab_size * 2, res);
        eng->b_batch_toks     = dmlx_alloc_shared_buf(dev, OMNI_MAX_BATCH * sizeof(uint32_t), res);
        eng->b_batch_pos      = dmlx_alloc_shared_buf(dev, OMNI_MAX_BATCH * sizeof(int32_t), res);
        eng->b_batch_kv_start = dmlx_alloc_shared_buf(dev, OMNI_MAX_BATCH * sizeof(int32_t), res);
        eng->b_batch_rope     = dmlx_alloc_shared_buf(dev, OMNI_MAX_BATCH * sizeof(int32_t), res);

        if (desc->kv_compress_q8 != 0) {
            if (dmlx_kv_q8_bank_init(&eng->kv_q8, dev, lib, res,
                                     desc->num_layers, 4, 128, desc->kv_max_seq,
                                     1, "qwen3_omni") != 0) {
                qwen3_omni_native_destroy(eng);
                return NULL;
            }
        }

        if (@available(macOS 15.0, *)) {
            eng->rset = dmlx_create_residency_set(dev, res, queue, "qwen3_omni");
        }

        return eng;
    }
}

void qwen3_omni_native_destroy(Qwen3OmniNativeEngine *eng) {
    if (!eng) return;
    @autoreleasepool {
        if (@available(macOS 15.0, *)) {
            dmlx_destroy_residency_set(eng->queue, eng->rset);
            eng->rset = nil;
        }
        eng->dev = nil;
        eng->queue = nil;
        eng->lib = nil;
        eng->p_embed_q4 = nil;
        eng->p_rmsnorm = nil;
        eng->p_q4_gemv = nil;
        eng->p_qk_norm_rope_kvwrite = nil;
        eng->p_gqa_decode_attn = nil;
        eng->p_rmsnorm_router_q4_topk8 = nil;
        eng->p_moe_gu_swiglu_q4 = nil;
        eng->p_moe_down_combine_q4 = nil;
        eng->p_qk_norm_rope_kvwrite_q8 = nil;
        eng->p_gqa_decode_attn_q8 = nil;
        eng->p_embed_q4_batch = nil;
        eng->p_rmsnorm_batch = nil;
        eng->p_q4_gemv_batch = nil;
        eng->p_qk_norm_rope_kvwrite_batch = nil;
        eng->p_gqa_decode_attn_batch = nil;
        eng->p_rmsnorm_router_q4_topk8_batch = nil;
        eng->p_moe_gu_swiglu_q4_batch = nil;
        eng->p_moe_down_combine_q4_batch = nil;
        dmlx_kv_q8_bank_destroy(&eng->kv_q8);
        eng->b_h = nil;
        eng->b_normed = nil;
        eng->b_qkv = nil;
        eng->b_q_rope = nil;
        eng->b_attn_out = nil;
        eng->b_top_idx = nil;
        eng->b_top_w = nil;
        eng->b_moe_mid = nil;
        eng->b_logits = nil;
        eng->b_batch_toks = nil;
        eng->b_batch_pos = nil;
        eng->b_batch_kv_start = nil;
        eng->b_batch_rope = nil;
        eng->embed_tokens.w.buf = nil;
        eng->embed_tokens.scales.buf = nil;
        eng->embed_tokens.biases.buf = nil;
        eng->final_norm.buf = nil;
        eng->lm_head.w.buf = nil;
        eng->lm_head.scales.buf = nil;
        eng->lm_head.biases.buf = nil;
        for (int i = 0; i < eng->num_layers; ++i) {
            OmniLayerMetal *ml = &eng->layers[i];
            ml->input_ln.buf = nil;
            ml->post_ln.buf = nil;
            ml->q_norm.buf = nil;
            ml->k_norm.buf = nil;
            ml->qkv_proj.w.buf = nil; ml->qkv_proj.scales.buf = nil; ml->qkv_proj.biases.buf = nil;
            ml->o_proj.w.buf = nil; ml->o_proj.scales.buf = nil; ml->o_proj.biases.buf = nil;
            ml->router.w.buf = nil; ml->router.scales.buf = nil; ml->router.biases.buf = nil;
            ml->sw_gate_up.w.buf = nil; ml->sw_gate_up.scales.buf = nil; ml->sw_gate_up.biases.buf = nil;
            ml->sw_down.w.buf = nil; ml->sw_down.scales.buf = nil; ml->sw_down.biases.buf = nil;
            eng->kv_k_cache[i].slice.buf = nil;
            eng->kv_v_cache[i].slice.buf = nil;
        }
        free(eng);
    }
}

int qwen3_omni_native_decode_step(
    Qwen3OmniNativeEngine *eng,
    uint32_t token_id,
    int32_t pos,
    int32_t rope_pos,
    int32_t sync_prefill_kv,
    const Qwen3OmniKvView *kv_views,
    void *out_logits_bf16
) {
    if (!eng || !kv_views || !out_logits_bf16 || pos < 0) return -1;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (!cb) return -2;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return -3;

        DmlxEncoderCache ec;
        dmlx_enc_cache_reset(&ec);

        dmlx_enc_set_pso(enc, &ec, eng->p_embed_q4);
        dmlx_enc_set_buf(enc, &ec, eng->embed_tokens.w.buf, eng->embed_tokens.w.offset, 0);
        dmlx_enc_set_buf(enc, &ec, eng->embed_tokens.scales.buf, eng->embed_tokens.scales.offset, 1);
        dmlx_enc_set_buf(enc, &ec, eng->embed_tokens.biases.buf, eng->embed_tokens.biases.offset, 2);
        dmlx_enc_set_buf(enc, &ec, eng->b_h, 0, 3);
        dmlx_enc_set_bytes(enc, &ec, &token_id, sizeof(uint32_t), 4);
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        const uint32_t u_pos = (uint32_t)pos;
        const uint32_t kv_len = (uint32_t)(pos + 1);
        const float eps = eng->rms_norm_eps;
        const float rope_theta = eng->rope_theta;
        const uint32_t k2048 = 2048u;
        const uint32_t k4096 = 4096u;
        const uint32_t n5120 = 5120u;
        const uint32_t n2048 = 2048u;
        const uint32_t add0 = 0u;
        const uint32_t add1 = 1u;

        for (int i = 0; i < eng->num_layers; ++i) {
            const OmniLayerMetal *ml = &eng->layers[i];
            const Qwen3OmniKvView *kv = &kv_views[i];
            const DmlxBufSlice k_sl = dmlx_wrap_cached(eng->dev, &eng->kv_k_cache[i], kv->k_slab_ptr, kv->slab_nbytes);
            const DmlxBufSlice v_sl = dmlx_wrap_cached(eng->dev, &eng->kv_v_cache[i], kv->v_slab_ptr, kv->slab_nbytes);
            const uint32_t kv_cap = (uint32_t)kv->kv_cap;

            dmlx_enc_set_pso(enc, &ec, eng->p_rmsnorm);
            dmlx_enc_set_buf(enc, &ec, eng->b_h, 0, 0);
            dmlx_enc_set_buf(enc, &ec, ml->input_ln.buf, ml->input_ln.offset, 1);
            dmlx_enc_set_buf(enc, &ec, eng->b_normed, 0, 2);
            dmlx_enc_set_bytes(enc, &ec, &eps, sizeof(float), 3);
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            dmlx_enc_set_pso(enc, &ec, eng->p_q4_gemv);
            dmlx_enc_set_buf(enc, &ec, eng->b_normed, 0, 0);
            dmlx_enc_set_buf(enc, &ec, ml->qkv_proj.w.buf, ml->qkv_proj.w.offset, 1);
            dmlx_enc_set_buf(enc, &ec, ml->qkv_proj.scales.buf, ml->qkv_proj.scales.offset, 2);
            dmlx_enc_set_buf(enc, &ec, ml->qkv_proj.biases.buf, ml->qkv_proj.biases.offset, 3);
            dmlx_enc_set_buf(enc, &ec, eng->b_qkv, 0, 4);
            dmlx_enc_set_bytes(enc, &ec, &k2048, sizeof(uint32_t), 5);
            dmlx_enc_set_bytes(enc, &ec, &n5120, sizeof(uint32_t), 6);
            dmlx_enc_set_bytes(enc, &ec, &add0, sizeof(uint32_t), 7);
            [enc dispatchThreadgroups:MTLSizeMake(640, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            if (eng->kv_q8.enabled && pos < eng->kv_q8.max_seq) {
                const uint32_t q8_cap = (uint32_t)eng->kv_q8.max_seq;
                DmlxKvQ8Layer *q8l = &eng->kv_q8.layers[i];
                dmlx_kv_q8_bank_sync_layer(&eng->kv_q8, enc, &ec, i,
                                           k_sl, v_sl, k_sl, v_sl,
                                           kv->k_slab_ptr, NULL,
                                           kv_cap, 0u, kv_cap, pos, sync_prefill_kv);
                q8l->synced_len = pos + 1;

                dmlx_enc_set_pso(enc, &ec, eng->p_qk_norm_rope_kvwrite_q8);
                dmlx_enc_set_buf(enc, &ec, eng->b_qkv, 0, 0);
                dmlx_enc_set_buf(enc, &ec, ml->q_norm.buf, ml->q_norm.offset, 1);
                dmlx_enc_set_buf(enc, &ec, ml->k_norm.buf, ml->k_norm.offset, 2);
                dmlx_enc_set_buf(enc, &ec, eng->b_q_rope, 0, 3);
                dmlx_enc_set_buf(enc, &ec, q8l->k_q8, 0, 4);
                dmlx_enc_set_buf(enc, &ec, q8l->k_sc, 0, 5);
                dmlx_enc_set_buf(enc, &ec, q8l->v_q8, 0, 6);
                dmlx_enc_set_buf(enc, &ec, q8l->v_sc, 0, 7);
                dmlx_enc_set_bytes(enc, &ec, &u_pos, sizeof(uint32_t), 8);
                dmlx_enc_set_bytes(enc, &ec, &q8_cap, sizeof(uint32_t), 9);
                dmlx_enc_set_bytes(enc, &ec, &rope_theta, sizeof(float), 10);
                dmlx_enc_set_bytes(enc, &ec, &eps, sizeof(float), 11);
                dmlx_enc_set_bytes(enc, &ec, &rope_pos, sizeof(int32_t), 12);
                [enc dispatchThreadgroups:MTLSizeMake(36, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                dmlx_enc_set_pso(enc, &ec, eng->p_gqa_decode_attn_q8);
                dmlx_enc_set_buf(enc, &ec, eng->b_q_rope, 0, 0);
                dmlx_enc_set_buf(enc, &ec, q8l->k_q8, 0, 1);
                dmlx_enc_set_buf(enc, &ec, q8l->k_sc, 0, 2);
                dmlx_enc_set_buf(enc, &ec, q8l->v_q8, 0, 3);
                dmlx_enc_set_buf(enc, &ec, q8l->v_sc, 0, 4);
                dmlx_enc_set_buf(enc, &ec, eng->b_attn_out, 0, 5);
                dmlx_enc_set_bytes(enc, &ec, &kv_len, sizeof(uint32_t), 6);
                dmlx_enc_set_bytes(enc, &ec, &q8_cap, sizeof(uint32_t), 7);
                [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                dmlx_enc_set_pso(enc, &ec, eng->p_qk_norm_rope_kvwrite);
                dmlx_enc_set_buf(enc, &ec, eng->b_qkv, 0, 0);
                dmlx_enc_set_buf(enc, &ec, ml->q_norm.buf, ml->q_norm.offset, 1);
                dmlx_enc_set_buf(enc, &ec, ml->k_norm.buf, ml->k_norm.offset, 2);
                dmlx_enc_set_buf(enc, &ec, eng->b_q_rope, 0, 3);
                dmlx_enc_set_buf(enc, &ec, k_sl.buf, k_sl.offset, 4);
                dmlx_enc_set_buf(enc, &ec, v_sl.buf, v_sl.offset, 5);
                dmlx_enc_set_bytes(enc, &ec, &u_pos, sizeof(uint32_t), 6);
                dmlx_enc_set_bytes(enc, &ec, &kv_cap, sizeof(uint32_t), 7);
                dmlx_enc_set_bytes(enc, &ec, &rope_theta, sizeof(float), 8);
                dmlx_enc_set_bytes(enc, &ec, &eps, sizeof(float), 9);
                dmlx_enc_set_bytes(enc, &ec, &rope_pos, sizeof(int32_t), 10);
                [enc dispatchThreadgroups:MTLSizeMake(36, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                dmlx_enc_set_pso(enc, &ec, eng->p_gqa_decode_attn);
                dmlx_enc_set_buf(enc, &ec, eng->b_q_rope, 0, 0);
                dmlx_enc_set_buf(enc, &ec, k_sl.buf, k_sl.offset, 1);
                dmlx_enc_set_buf(enc, &ec, v_sl.buf, v_sl.offset, 2);
                dmlx_enc_set_buf(enc, &ec, eng->b_attn_out, 0, 3);
                dmlx_enc_set_bytes(enc, &ec, &kv_len, sizeof(uint32_t), 4);
                dmlx_enc_set_bytes(enc, &ec, &kv_cap, sizeof(uint32_t), 5);
                [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            dmlx_enc_set_pso(enc, &ec, eng->p_q4_gemv);
            dmlx_enc_set_buf(enc, &ec, eng->b_attn_out, 0, 0);
            dmlx_enc_set_buf(enc, &ec, ml->o_proj.w.buf, ml->o_proj.w.offset, 1);
            dmlx_enc_set_buf(enc, &ec, ml->o_proj.scales.buf, ml->o_proj.scales.offset, 2);
            dmlx_enc_set_buf(enc, &ec, ml->o_proj.biases.buf, ml->o_proj.biases.offset, 3);
            dmlx_enc_set_buf(enc, &ec, eng->b_h, 0, 4);
            dmlx_enc_set_bytes(enc, &ec, &k4096, sizeof(uint32_t), 5);
            dmlx_enc_set_bytes(enc, &ec, &n2048, sizeof(uint32_t), 6);
            dmlx_enc_set_bytes(enc, &ec, &add1, sizeof(uint32_t), 7);
            [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            dmlx_enc_set_pso(enc, &ec, eng->p_rmsnorm_router_q4_topk8);
            dmlx_enc_set_buf(enc, &ec, eng->b_h, 0, 0);
            dmlx_enc_set_buf(enc, &ec, ml->post_ln.buf, ml->post_ln.offset, 1);
            dmlx_enc_set_buf(enc, &ec, eng->b_normed, 0, 2);
            dmlx_enc_set_buf(enc, &ec, ml->router.w.buf, ml->router.w.offset, 3);
            dmlx_enc_set_buf(enc, &ec, ml->router.scales.buf, ml->router.scales.offset, 4);
            dmlx_enc_set_buf(enc, &ec, ml->router.biases.buf, ml->router.biases.offset, 5);
            dmlx_enc_set_buf(enc, &ec, eng->b_top_idx, 0, 6);
            dmlx_enc_set_buf(enc, &ec, eng->b_top_w, 0, 7);
            dmlx_enc_set_bytes(enc, &ec, &eps, sizeof(float), 8);
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            dmlx_enc_set_pso(enc, &ec, eng->p_moe_gu_swiglu_q4);
            dmlx_enc_set_buf(enc, &ec, eng->b_normed, 0, 0);
            dmlx_enc_set_buf(enc, &ec, eng->b_top_idx, 0, 1);
            dmlx_enc_set_buf(enc, &ec, ml->sw_gate_up.w.buf, ml->sw_gate_up.w.offset, 2);
            dmlx_enc_set_buf(enc, &ec, ml->sw_gate_up.scales.buf, ml->sw_gate_up.scales.offset, 3);
            dmlx_enc_set_buf(enc, &ec, ml->sw_gate_up.biases.buf, ml->sw_gate_up.biases.offset, 4);
            dmlx_enc_set_buf(enc, &ec, eng->b_moe_mid, 0, 5);
            [enc dispatchThreadgroups:MTLSizeMake(96, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            dmlx_enc_set_pso(enc, &ec, eng->p_moe_down_combine_q4);
            dmlx_enc_set_buf(enc, &ec, eng->b_moe_mid, 0, 0);
            dmlx_enc_set_buf(enc, &ec, eng->b_top_idx, 0, 1);
            dmlx_enc_set_buf(enc, &ec, eng->b_top_w, 0, 2);
            dmlx_enc_set_buf(enc, &ec, ml->sw_down.w.buf, ml->sw_down.w.offset, 3);
            dmlx_enc_set_buf(enc, &ec, ml->sw_down.scales.buf, ml->sw_down.scales.offset, 4);
            dmlx_enc_set_buf(enc, &ec, ml->sw_down.biases.buf, ml->sw_down.biases.offset, 5);
            dmlx_enc_set_buf(enc, &ec, eng->b_h, 0, 6);
            [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        dmlx_enc_set_pso(enc, &ec, eng->p_rmsnorm);
        dmlx_enc_set_buf(enc, &ec, eng->b_h, 0, 0);
        dmlx_enc_set_buf(enc, &ec, eng->final_norm.buf, eng->final_norm.offset, 1);
        dmlx_enc_set_buf(enc, &ec, eng->b_normed, 0, 2);
        dmlx_enc_set_bytes(enc, &ec, &eps, sizeof(float), 3);
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        const uint32_t n_vocab = (uint32_t)eng->vocab_size;
        const NSUInteger vocab_tgs = (NSUInteger)((n_vocab + 7u) / 8u);
        dmlx_enc_set_pso(enc, &ec, eng->p_q4_gemv);
        dmlx_enc_set_buf(enc, &ec, eng->b_normed, 0, 0);
        dmlx_enc_set_buf(enc, &ec, eng->lm_head.w.buf, eng->lm_head.w.offset, 1);
        dmlx_enc_set_buf(enc, &ec, eng->lm_head.scales.buf, eng->lm_head.scales.offset, 2);
        dmlx_enc_set_buf(enc, &ec, eng->lm_head.biases.buf, eng->lm_head.biases.offset, 3);
        dmlx_enc_set_buf(enc, &ec, eng->b_logits, 0, 4);
        dmlx_enc_set_bytes(enc, &ec, &k2048, sizeof(uint32_t), 5);
        dmlx_enc_set_bytes(enc, &ec, &n_vocab, sizeof(uint32_t), 6);
        dmlx_enc_set_bytes(enc, &ec, &add0, sizeof(uint32_t), 7);
        [enc dispatchThreadgroups:MTLSizeMake(vocab_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];

        const int rc = dmlx_commit_and_wait(cb, "qwen3_omni_decode");
        if (rc != 0) return rc;

        memcpy(out_logits_bf16, [eng->b_logits contents], (size_t)eng->vocab_size * 2u);
        return 0;
    }
}

int qwen3_omni_native_decode_batch(
    Qwen3OmniNativeEngine *eng,
    int32_t batch_size,
    const uint32_t *token_ids,
    const int32_t *write_positions,
    const int32_t *kv_starts,
    const int32_t *rope_positions,
    int32_t sync_prefill_kv,
    const Qwen3OmniKvView *kv_views,
    void *out_logits_bf16
) {
    if (!eng || !token_ids || !write_positions || !kv_starts || !rope_positions || !kv_views || !out_logits_bf16) return -1;
    if (batch_size < 1 || batch_size > OMNI_MAX_BATCH) return -1;
    if (batch_size == 1 && kv_starts[0] == 0) {
        return qwen3_omni_native_decode_step(
            eng, token_ids[0], write_positions[0], rope_positions[0],
            sync_prefill_kv, kv_views, out_logits_bf16);
    }

    @autoreleasepool {
        const uint32_t B = (uint32_t)batch_size;
        memcpy([eng->b_batch_toks contents], token_ids, (size_t)B * sizeof(uint32_t));
        memcpy([eng->b_batch_pos contents], write_positions, (size_t)B * sizeof(int32_t));
        memcpy([eng->b_batch_kv_start contents], kv_starts, (size_t)B * sizeof(int32_t));
        memcpy([eng->b_batch_rope contents], rope_positions, (size_t)B * sizeof(int32_t));

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (!cb) return -2;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return -3;

        DmlxEncoderCache ec;
        dmlx_enc_cache_reset(&ec);

        dmlx_enc_set_pso(enc, &ec, eng->p_embed_q4_batch);
        dmlx_enc_set_buf(enc, &ec, eng->embed_tokens.w.buf, eng->embed_tokens.w.offset, 0);
        dmlx_enc_set_buf(enc, &ec, eng->embed_tokens.scales.buf, eng->embed_tokens.scales.offset, 1);
        dmlx_enc_set_buf(enc, &ec, eng->embed_tokens.biases.buf, eng->embed_tokens.biases.offset, 2);
        dmlx_enc_set_buf(enc, &ec, eng->b_h, 0, 3);
        dmlx_enc_set_buf(enc, &ec, eng->b_batch_toks, 0, 4);
        [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        const float eps = eng->rms_norm_eps;
        const float rope_theta = eng->rope_theta;
        const uint32_t qkv_prm[4] = { 2048u, 5120u, 0u, B };
        const uint32_t o_prm[4]   = { 4096u, 2048u, 1u, B };
        const uint32_t lm_prm[4]  = { 2048u, (uint32_t)eng->vocab_size, 0u, B };

        for (int i = 0; i < eng->num_layers; ++i) {
            const OmniLayerMetal *ml = &eng->layers[i];
            const Qwen3OmniKvView *kv = &kv_views[i];
            const DmlxBufSlice k_sl = dmlx_wrap_cached(eng->dev, &eng->kv_k_cache[i], kv->k_slab_ptr, kv->slab_nbytes);
            const DmlxBufSlice v_sl = dmlx_wrap_cached(eng->dev, &eng->kv_v_cache[i], kv->v_slab_ptr, kv->slab_nbytes);
            const uint32_t kv_cap = (uint32_t)kv->kv_cap;

            dmlx_enc_set_pso(enc, &ec, eng->p_rmsnorm_batch);
            dmlx_enc_set_buf(enc, &ec, eng->b_h, 0, 0);
            dmlx_enc_set_buf(enc, &ec, ml->input_ln.buf, ml->input_ln.offset, 1);
            dmlx_enc_set_buf(enc, &ec, eng->b_normed, 0, 2);
            dmlx_enc_set_bytes(enc, &ec, &eps, sizeof(float), 3);
            [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            dmlx_enc_set_pso(enc, &ec, eng->p_q4_gemv_batch);
            dmlx_enc_set_buf(enc, &ec, eng->b_normed, 0, 0);
            dmlx_enc_set_buf(enc, &ec, ml->qkv_proj.w.buf, ml->qkv_proj.w.offset, 1);
            dmlx_enc_set_buf(enc, &ec, ml->qkv_proj.scales.buf, ml->qkv_proj.scales.offset, 2);
            dmlx_enc_set_buf(enc, &ec, ml->qkv_proj.biases.buf, ml->qkv_proj.biases.offset, 3);
            dmlx_enc_set_buf(enc, &ec, eng->b_qkv, 0, 4);
            dmlx_enc_set_bytes(enc, &ec, qkv_prm, sizeof(qkv_prm), 5);
            [enc dispatchThreadgroups:MTLSizeMake(640, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            dmlx_enc_set_pso(enc, &ec, eng->p_qk_norm_rope_kvwrite_batch);
            dmlx_enc_set_buf(enc, &ec, eng->b_qkv, 0, 0);
            dmlx_enc_set_buf(enc, &ec, ml->q_norm.buf, ml->q_norm.offset, 1);
            dmlx_enc_set_buf(enc, &ec, ml->k_norm.buf, ml->k_norm.offset, 2);
            dmlx_enc_set_buf(enc, &ec, eng->b_q_rope, 0, 3);
            dmlx_enc_set_buf(enc, &ec, k_sl.buf, k_sl.offset, 4);
            dmlx_enc_set_buf(enc, &ec, v_sl.buf, v_sl.offset, 5);
            dmlx_enc_set_buf(enc, &ec, eng->b_batch_pos, 0, 6);
            dmlx_enc_set_buf(enc, &ec, eng->b_batch_rope, 0, 7);
            dmlx_enc_set_bytes(enc, &ec, &kv_cap, sizeof(uint32_t), 8);
            dmlx_enc_set_bytes(enc, &ec, &rope_theta, sizeof(float), 9);
            dmlx_enc_set_bytes(enc, &ec, &eps, sizeof(float), 10);
            [enc dispatchThreadgroups:MTLSizeMake(36, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            dmlx_enc_set_pso(enc, &ec, eng->p_gqa_decode_attn_batch);
            dmlx_enc_set_buf(enc, &ec, eng->b_q_rope, 0, 0);
            dmlx_enc_set_buf(enc, &ec, k_sl.buf, k_sl.offset, 1);
            dmlx_enc_set_buf(enc, &ec, v_sl.buf, v_sl.offset, 2);
            dmlx_enc_set_buf(enc, &ec, eng->b_attn_out, 0, 3);
            dmlx_enc_set_buf(enc, &ec, eng->b_batch_pos, 0, 4);
            dmlx_enc_set_buf(enc, &ec, eng->b_batch_kv_start, 0, 5);
            dmlx_enc_set_bytes(enc, &ec, &kv_cap, sizeof(uint32_t), 6);
            [enc dispatchThreadgroups:MTLSizeMake(32, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            dmlx_enc_set_pso(enc, &ec, eng->p_q4_gemv_batch);
            dmlx_enc_set_buf(enc, &ec, eng->b_attn_out, 0, 0);
            dmlx_enc_set_buf(enc, &ec, ml->o_proj.w.buf, ml->o_proj.w.offset, 1);
            dmlx_enc_set_buf(enc, &ec, ml->o_proj.scales.buf, ml->o_proj.scales.offset, 2);
            dmlx_enc_set_buf(enc, &ec, ml->o_proj.biases.buf, ml->o_proj.biases.offset, 3);
            dmlx_enc_set_buf(enc, &ec, eng->b_h, 0, 4);
            dmlx_enc_set_bytes(enc, &ec, o_prm, sizeof(o_prm), 5);
            [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            dmlx_enc_set_pso(enc, &ec, eng->p_rmsnorm_router_q4_topk8_batch);
            dmlx_enc_set_buf(enc, &ec, eng->b_h, 0, 0);
            dmlx_enc_set_buf(enc, &ec, ml->post_ln.buf, ml->post_ln.offset, 1);
            dmlx_enc_set_buf(enc, &ec, eng->b_normed, 0, 2);
            dmlx_enc_set_buf(enc, &ec, ml->router.w.buf, ml->router.w.offset, 3);
            dmlx_enc_set_buf(enc, &ec, ml->router.scales.buf, ml->router.scales.offset, 4);
            dmlx_enc_set_buf(enc, &ec, ml->router.biases.buf, ml->router.biases.offset, 5);
            dmlx_enc_set_buf(enc, &ec, eng->b_top_idx, 0, 6);
            dmlx_enc_set_buf(enc, &ec, eng->b_top_w, 0, 7);
            dmlx_enc_set_bytes(enc, &ec, &eps, sizeof(float), 8);
            [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            dmlx_enc_set_pso(enc, &ec, eng->p_moe_gu_swiglu_q4_batch);
            dmlx_enc_set_buf(enc, &ec, eng->b_normed, 0, 0);
            dmlx_enc_set_buf(enc, &ec, eng->b_top_idx, 0, 1);
            dmlx_enc_set_buf(enc, &ec, ml->sw_gate_up.w.buf, ml->sw_gate_up.w.offset, 2);
            dmlx_enc_set_buf(enc, &ec, ml->sw_gate_up.scales.buf, ml->sw_gate_up.scales.offset, 3);
            dmlx_enc_set_buf(enc, &ec, ml->sw_gate_up.biases.buf, ml->sw_gate_up.biases.offset, 4);
            dmlx_enc_set_buf(enc, &ec, eng->b_moe_mid, 0, 5);
            [enc dispatchThreadgroups:MTLSizeMake(96, 8, B) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            dmlx_enc_set_pso(enc, &ec, eng->p_moe_down_combine_q4_batch);
            dmlx_enc_set_buf(enc, &ec, eng->b_moe_mid, 0, 0);
            dmlx_enc_set_buf(enc, &ec, eng->b_top_idx, 0, 1);
            dmlx_enc_set_buf(enc, &ec, eng->b_top_w, 0, 2);
            dmlx_enc_set_buf(enc, &ec, ml->sw_down.w.buf, ml->sw_down.w.offset, 3);
            dmlx_enc_set_buf(enc, &ec, ml->sw_down.scales.buf, ml->sw_down.scales.offset, 4);
            dmlx_enc_set_buf(enc, &ec, ml->sw_down.biases.buf, ml->sw_down.biases.offset, 5);
            dmlx_enc_set_buf(enc, &ec, eng->b_h, 0, 6);
            [enc dispatchThreadgroups:MTLSizeMake(256, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        dmlx_enc_set_pso(enc, &ec, eng->p_rmsnorm_batch);
        dmlx_enc_set_buf(enc, &ec, eng->b_h, 0, 0);
        dmlx_enc_set_buf(enc, &ec, eng->final_norm.buf, eng->final_norm.offset, 1);
        dmlx_enc_set_buf(enc, &ec, eng->b_normed, 0, 2);
        dmlx_enc_set_bytes(enc, &ec, &eps, sizeof(float), 3);
        [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        const NSUInteger vocab_tgs = (NSUInteger)(((uint32_t)eng->vocab_size + 7u) / 8u);
        dmlx_enc_set_pso(enc, &ec, eng->p_q4_gemv_batch);
        dmlx_enc_set_buf(enc, &ec, eng->b_normed, 0, 0);
        dmlx_enc_set_buf(enc, &ec, eng->lm_head.w.buf, eng->lm_head.w.offset, 1);
        dmlx_enc_set_buf(enc, &ec, eng->lm_head.scales.buf, eng->lm_head.scales.offset, 2);
        dmlx_enc_set_buf(enc, &ec, eng->lm_head.biases.buf, eng->lm_head.biases.offset, 3);
        dmlx_enc_set_buf(enc, &ec, eng->b_logits, 0, 4);
        dmlx_enc_set_bytes(enc, &ec, lm_prm, sizeof(lm_prm), 5);
        [enc dispatchThreadgroups:MTLSizeMake(vocab_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];

        const int rc = dmlx_commit_and_wait(cb, "qwen3_omni_decode_batch");
        if (rc != 0) return rc;

        memcpy(out_logits_bf16, [eng->b_logits contents], (size_t)B * (size_t)eng->vocab_size * 2u);
        return 0;
    }
}
