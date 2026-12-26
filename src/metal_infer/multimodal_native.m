// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "multimodal_native.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "shaders.h"

struct DmlxMmCtx {
    DmlxMetalRuntime *rt;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLBuffer> dummy_buf;
    id<MTLComputePipelineState> pso_gemm;
    id<MTLComputePipelineState> pso_layernorm;
    id<MTLComputePipelineState> pso_rmsnorm;
    id<MTLComputePipelineState> pso_act;
    id<MTLComputePipelineState> pso_swiglu;
    id<MTLComputePipelineState> pso_geglu;
    id<MTLComputePipelineState> pso_add;
    id<MTLComputePipelineState> pso_mul_add_vec;
    id<MTLComputePipelineState> pso_rope_2d;
    id<MTLComputePipelineState> pso_rope_2d_split;
    id<MTLComputePipelineState> pso_rope_interleaved;
    id<MTLComputePipelineState> pso_split_qkv;
    id<MTLComputePipelineState> pso_mha;
    id<MTLComputePipelineState> pso_conv2d;
    id<MTLComputePipelineState> pso_f32_bf16;
    id<MTLComputePipelineState> pso_bf16_f32;
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> enc;
};

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "[multimodal_native] missing function %s\n", name.UTF8String);
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "[multimodal_native] pso %s failed: %s\n", name.UTF8String, err.localizedDescription.UTF8String);
    }
    return pso;
}

DmlxMmCtx *dmlx_mm_ctx_create(DmlxMetalRuntime *rt) {
    if (!rt) return NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)dmlx_rt_device(rt);
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)dmlx_rt_queue(rt);
        if (!dev || !queue) return NULL;

        NSError *err = nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.fastMathEnabled = YES;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:dmlx_shader_multimodal_native()] options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "[multimodal_native] Metal compile failed: %s\n", err.localizedDescription.UTF8String);
            return NULL;
        }

        DmlxMmCtx *ctx = (DmlxMmCtx *)calloc(1, sizeof(DmlxMmCtx));
        if (!ctx) return NULL;
        ctx->rt = rt;
        ctx->dev = dev;
        ctx->queue = queue;
        ctx->dummy_buf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        ctx->pso_gemm      = make_pso(dev, lib, @"mm_gemm_tiled");
        ctx->pso_layernorm = make_pso(dev, lib, @"mm_layernorm");
        ctx->pso_rmsnorm   = make_pso(dev, lib, @"mm_rmsnorm");
        ctx->pso_act       = make_pso(dev, lib, @"mm_act");
        ctx->pso_swiglu    = make_pso(dev, lib, @"mm_swiglu");
        ctx->pso_geglu     = make_pso(dev, lib, @"mm_geglu");
        ctx->pso_add       = make_pso(dev, lib, @"mm_add");
        ctx->pso_mul_add_vec = make_pso(dev, lib, @"mm_mul_add_vec");
        ctx->pso_rope_2d   = make_pso(dev, lib, @"mm_rope_2d");
        ctx->pso_rope_2d_split = make_pso(dev, lib, @"mm_rope_2d_split");
        ctx->pso_rope_interleaved = make_pso(dev, lib, @"mm_rope_interleaved");
        ctx->pso_split_qkv = make_pso(dev, lib, @"mm_split_qkv");
        ctx->pso_mha       = make_pso(dev, lib, @"mm_mha");
        ctx->pso_conv2d    = make_pso(dev, lib, @"mm_conv2d_s2p1_gelu");
        ctx->pso_f32_bf16  = make_pso(dev, lib, @"mm_cast_f32_to_bf16");
        ctx->pso_bf16_f32  = make_pso(dev, lib, @"mm_cast_bf16_to_f32");

        if (!ctx->pso_gemm || !ctx->pso_layernorm || !ctx->pso_rmsnorm || !ctx->pso_act ||
            !ctx->pso_swiglu || !ctx->pso_geglu || !ctx->pso_add || !ctx->pso_rope_2d ||
            !ctx->pso_rope_2d_split || !ctx->pso_split_qkv ||
            !ctx->pso_mha || !ctx->pso_conv2d || !ctx->pso_f32_bf16 || !ctx->pso_bf16_f32) {
            dmlx_mm_ctx_destroy(ctx);
            return NULL;
        }
        return ctx;
    }
}

void dmlx_mm_ctx_destroy(DmlxMmCtx *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        if (ctx->enc) { [ctx->enc endEncoding]; ctx->enc = nil; }
        ctx->cb = nil;
        ctx->pso_gemm = nil;
        ctx->pso_layernorm = nil;
        ctx->pso_rmsnorm = nil;
        ctx->pso_act = nil;
        ctx->pso_swiglu = nil;
        ctx->pso_geglu = nil;
        ctx->pso_add = nil;
        ctx->pso_mul_add_vec = nil;
        ctx->pso_rope_2d = nil;
        ctx->pso_rope_2d_split = nil;
        ctx->pso_rope_interleaved = nil;
        ctx->pso_split_qkv = nil;
        ctx->pso_mha = nil;
        ctx->pso_conv2d = nil;
        ctx->pso_f32_bf16 = nil;
        ctx->pso_bf16_f32 = nil;
        ctx->dummy_buf = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

static inline id<MTLBuffer> mtl_of(const DmlxBuf *b, id<MTLBuffer> fallback) {
    return (b && b->mtl_buf) ? (__bridge id<MTLBuffer>)b->mtl_buf : fallback;
}

int dmlx_mm_begin(DmlxMmCtx *ctx) {
    if (!ctx) return -1;
    if (ctx->enc) return 0;
    ctx->cb = [ctx->queue commandBufferWithUnretainedReferences];
    if (!ctx->cb) return -2;
    ctx->enc = [ctx->cb computeCommandEncoder];
    if (!ctx->enc) {
        ctx->cb = nil;
        return -3;
    }
    return 0;
}

int dmlx_mm_commit_and_wait(DmlxMmCtx *ctx) {
    if (!ctx || !ctx->cb) return -1;
    if (ctx->enc) {
        [ctx->enc endEncoding];
        ctx->enc = nil;
    }
    [ctx->cb commit];
    [ctx->cb waitUntilCompleted];
    int status = (ctx->cb.status == MTLCommandBufferStatusCompleted) ? 0 : -2;
    ctx->cb = nil;
    return status;
}

int dmlx_mm_gemm(
    DmlxMmCtx *ctx,
    const DmlxBuf *x_f32,
    const DmlxBuf *w,
    const DmlxBuf *bias_opt,
    DmlxBuf *out_f32,
    int32_t M, int32_t N, int32_t K,
    int32_t w_is_bf16, int32_t add_residual
) {
    if (!ctx || !ctx->enc || !x_f32 || !w || !out_f32 || M <= 0 || N <= 0 || K <= 0) return -1;
    struct { int32_t M, N, K, has_bias, w_is_bf16, add_res; } p = {
        M, N, K, (bias_opt && bias_opt->mtl_buf) ? 1 : 0, w_is_bf16 ? 1 : 0, add_residual ? 1 : 0
    };
    [ctx->enc setComputePipelineState:ctx->pso_gemm];
    [ctx->enc setBuffer:mtl_of(x_f32, ctx->dummy_buf) offset:0 atIndex:0];
    [ctx->enc setBuffer:mtl_of(w, ctx->dummy_buf) offset:0 atIndex:1];
    [ctx->enc setBuffer:mtl_of(bias_opt, ctx->dummy_buf) offset:0 atIndex:2];
    [ctx->enc setBuffer:mtl_of(out_f32, ctx->dummy_buf) offset:0 atIndex:3];
    [ctx->enc setBytes:&p length:sizeof(p) atIndex:4];
    MTLSize tg = MTLSizeMake((N + 31) / 32, (M + 31) / 32, 1);
    [ctx->enc dispatchThreadgroups:tg threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return 0;
}

int dmlx_mm_layernorm(
    DmlxMmCtx *ctx,
    const DmlxBuf *x_f32, const DmlxBuf *w, const DmlxBuf *b_opt, DmlxBuf *out_f32,
    int32_t M, int32_t D, float eps, int32_t wb_is_bf16
) {
    if (!ctx || !ctx->enc || !x_f32 || !w || !out_f32 || M <= 0 || D <= 0) return -1;
    struct { int32_t M, D; float eps; int32_t wb_is_bf16, has_bias, centered; } p = {
        M, D, eps, wb_is_bf16 ? 1 : 0, (b_opt && b_opt->mtl_buf) ? 1 : 0, 0
    };
    [ctx->enc setComputePipelineState:ctx->pso_layernorm];
    [ctx->enc setBuffer:mtl_of(x_f32, ctx->dummy_buf) offset:0 atIndex:0];
    [ctx->enc setBuffer:mtl_of(w, ctx->dummy_buf) offset:0 atIndex:1];
    [ctx->enc setBuffer:mtl_of(b_opt, ctx->dummy_buf) offset:0 atIndex:2];
    [ctx->enc setBuffer:mtl_of(out_f32, ctx->dummy_buf) offset:0 atIndex:3];
    [ctx->enc setBytes:&p length:sizeof(p) atIndex:4];
    [ctx->enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 0;
}

int dmlx_mm_rmsnorm(
    DmlxMmCtx *ctx,
    const DmlxBuf *x_f32, const DmlxBuf *w, DmlxBuf *out_f32,
    int32_t M, int32_t D, float eps, int32_t w_is_bf16, int32_t centered
) {
    if (!ctx || !ctx->enc || !x_f32 || !out_f32 || M <= 0 || D <= 0) return -1;
    // Reuse `has_bias` slot as `has_weight` for mm_rmsnorm (0 => scaleless RMSNorm).
    struct { int32_t M, D; float eps; int32_t wb_is_bf16, has_bias, centered; } p = {
        M, D, eps, w_is_bf16 ? 1 : 0, (w && w->mtl_buf) ? 1 : 0, centered ? 1 : 0
    };
    [ctx->enc setComputePipelineState:ctx->pso_rmsnorm];
    [ctx->enc setBuffer:mtl_of(x_f32, ctx->dummy_buf) offset:0 atIndex:0];
    [ctx->enc setBuffer:mtl_of(w, ctx->dummy_buf) offset:0 atIndex:1];
    [ctx->enc setBuffer:mtl_of(out_f32, ctx->dummy_buf) offset:0 atIndex:2];
    [ctx->enc setBytes:&p length:sizeof(p) atIndex:3];
    [ctx->enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 0;
}

int dmlx_mm_act(DmlxMmCtx *ctx, const DmlxBuf *x_f32, DmlxBuf *out_f32, int32_t count, int32_t kind) {
    if (!ctx || !ctx->enc || !x_f32 || !out_f32 || count <= 0) return -1;
    [ctx->enc setComputePipelineState:ctx->pso_act];
    [ctx->enc setBuffer:mtl_of(x_f32, ctx->dummy_buf) offset:0 atIndex:0];
    [ctx->enc setBuffer:mtl_of(out_f32, ctx->dummy_buf) offset:0 atIndex:1];
    [ctx->enc setBytes:&count length:sizeof(count) atIndex:2];
    [ctx->enc setBytes:&kind length:sizeof(kind) atIndex:3];
    [ctx->enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 0;
}

int dmlx_mm_swiglu(DmlxMmCtx *ctx, const DmlxBuf *gate_f32, const DmlxBuf *up_f32, DmlxBuf *out_f32, int32_t count) {
    if (!ctx || !ctx->enc || !gate_f32 || !up_f32 || !out_f32 || count <= 0) return -1;
    [ctx->enc setComputePipelineState:ctx->pso_swiglu];
    [ctx->enc setBuffer:mtl_of(gate_f32, ctx->dummy_buf) offset:0 atIndex:0];
    [ctx->enc setBuffer:mtl_of(up_f32, ctx->dummy_buf) offset:0 atIndex:1];
    [ctx->enc setBuffer:mtl_of(out_f32, ctx->dummy_buf) offset:0 atIndex:2];
    [ctx->enc setBytes:&count length:sizeof(count) atIndex:3];
    [ctx->enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 0;
}

int dmlx_mm_geglu(DmlxMmCtx *ctx, const DmlxBuf *gate_f32, const DmlxBuf *up_f32, DmlxBuf *out_f32, int32_t count) {
    if (!ctx || !ctx->enc || !gate_f32 || !up_f32 || !out_f32 || count <= 0) return -1;
    [ctx->enc setComputePipelineState:ctx->pso_geglu];
    [ctx->enc setBuffer:mtl_of(gate_f32, ctx->dummy_buf) offset:0 atIndex:0];
    [ctx->enc setBuffer:mtl_of(up_f32, ctx->dummy_buf) offset:0 atIndex:1];
    [ctx->enc setBuffer:mtl_of(out_f32, ctx->dummy_buf) offset:0 atIndex:2];
    [ctx->enc setBytes:&count length:sizeof(count) atIndex:3];
    [ctx->enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 0;
}

int dmlx_mm_add(DmlxMmCtx *ctx, const DmlxBuf *a_f32, const DmlxBuf *b_f32, DmlxBuf *out_f32, int32_t count) {
    if (!ctx || !ctx->enc || !a_f32 || !b_f32 || !out_f32 || count <= 0) return -1;
    [ctx->enc setComputePipelineState:ctx->pso_add];
    [ctx->enc setBuffer:mtl_of(a_f32, ctx->dummy_buf) offset:0 atIndex:0];
    [ctx->enc setBuffer:mtl_of(b_f32, ctx->dummy_buf) offset:0 atIndex:1];
    [ctx->enc setBuffer:mtl_of(out_f32, ctx->dummy_buf) offset:0 atIndex:2];
    [ctx->enc setBytes:&count length:sizeof(count) atIndex:3];
    [ctx->enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 0;
}

int dmlx_mm_mul_add_vec(
    DmlxMmCtx *ctx, const DmlxBuf *x_f32, const DmlxBuf *scale_vec, DmlxBuf *out_f32,
    int32_t M, int32_t D, int32_t scale_is_bf16
) {
    if (!ctx || !ctx->enc || !x_f32 || !scale_vec || !out_f32 || M <= 0 || D <= 0) return -1;
    struct { int32_t M, D, scale_is_bf16; } p = { M, D, scale_is_bf16 ? 1 : 0 };
    [ctx->enc setComputePipelineState:ctx->pso_mul_add_vec];
    [ctx->enc setBuffer:mtl_of(x_f32, ctx->dummy_buf) offset:0 atIndex:0];
    [ctx->enc setBuffer:mtl_of(scale_vec, ctx->dummy_buf) offset:0 atIndex:1];
    [ctx->enc setBuffer:mtl_of(out_f32, ctx->dummy_buf) offset:0 atIndex:2];
    [ctx->enc setBytes:&p length:sizeof(p) atIndex:3];
    [ctx->enc dispatchThreads:MTLSizeMake(D, M, 1) threadsPerThreadgroup:MTLSizeMake(MIN(64, D), MIN(4, M), 1)];
    return 0;
}

int dmlx_mm_rope_2d(
    DmlxMmCtx *ctx, DmlxBuf *x_f32, const DmlxBuf *cos_f32, const DmlxBuf *sin_f32,
    int32_t N, int32_t num_heads, int32_t head_dim
) {
    if (!ctx || !ctx->enc || !x_f32 || !cos_f32 || !sin_f32 || N <= 0 || num_heads <= 0 || head_dim <= 0) return -1;
    struct { int32_t N, num_heads, head_dim; } p = { N, num_heads, head_dim };
    [ctx->enc setComputePipelineState:ctx->pso_rope_2d];
    [ctx->enc setBuffer:mtl_of(x_f32, ctx->dummy_buf) offset:0 atIndex:0];
    [ctx->enc setBuffer:mtl_of(cos_f32, ctx->dummy_buf) offset:0 atIndex:1];
    [ctx->enc setBuffer:mtl_of(sin_f32, ctx->dummy_buf) offset:0 atIndex:2];
    [ctx->enc setBytes:&p length:sizeof(p) atIndex:3];
    MTLSize grid = MTLSizeMake(head_dim / 2, num_heads, N);
    [ctx->enc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(MIN(32, head_dim / 2), MIN(8, num_heads), 1)];
    return 0;
}

int dmlx_mm_rope_2d_split(
    DmlxMmCtx *ctx, DmlxBuf *x_f32, const DmlxBuf *cos_f32, const DmlxBuf *sin_f32,
    int32_t N, int32_t num_heads, int32_t head_dim
) {
    if (!ctx || !ctx->enc || !x_f32 || !cos_f32 || !sin_f32 || N <= 0 || num_heads <= 0 || head_dim <= 0 || (head_dim & 3) != 0) return -1;
    struct { int32_t N, num_heads, head_dim; } p = { N, num_heads, head_dim };
    [ctx->enc setComputePipelineState:ctx->pso_rope_2d_split];
    [ctx->enc setBuffer:mtl_of(x_f32, ctx->dummy_buf) offset:0 atIndex:0];
    [ctx->enc setBuffer:mtl_of(cos_f32, ctx->dummy_buf) offset:0 atIndex:1];
    [ctx->enc setBuffer:mtl_of(sin_f32, ctx->dummy_buf) offset:0 atIndex:2];
    [ctx->enc setBytes:&p length:sizeof(p) atIndex:3];
    MTLSize grid = MTLSizeMake(head_dim / 2, num_heads, N);
    [ctx->enc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(MIN(32, head_dim / 2), MIN(8, num_heads), 1)];
    return 0;
}

int dmlx_mm_rope_interleaved(
    DmlxMmCtx *ctx, DmlxBuf *x_f32, const DmlxBuf *cos_f32, const DmlxBuf *sin_f32,
    int32_t N, int32_t num_heads, int32_t head_dim
) {
    if (!ctx || !ctx->enc || !x_f32 || !cos_f32 || !sin_f32 || N <= 0 || num_heads <= 0 || head_dim <= 0) return -1;
    struct { int32_t N, num_heads, head_dim; } p = { N, num_heads, head_dim };
    [ctx->enc setComputePipelineState:ctx->pso_rope_interleaved];
    [ctx->enc setBuffer:mtl_of(x_f32, ctx->dummy_buf) offset:0 atIndex:0];
    [ctx->enc setBuffer:mtl_of(cos_f32, ctx->dummy_buf) offset:0 atIndex:1];
    [ctx->enc setBuffer:mtl_of(sin_f32, ctx->dummy_buf) offset:0 atIndex:2];
    [ctx->enc setBytes:&p length:sizeof(p) atIndex:3];
    MTLSize grid = MTLSizeMake(head_dim / 2, num_heads, N);
    [ctx->enc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(MIN(32, head_dim / 2), MIN(8, num_heads), 1)];
    return 0;
}

int dmlx_mm_split_qkv(
    DmlxMmCtx *ctx, const DmlxBuf *qkv_f32, DmlxBuf *q_f32, DmlxBuf *k_f32, DmlxBuf *v_f32,
    int32_t N, int32_t num_heads, int32_t head_dim
) {
    if (!ctx || !ctx->enc || !qkv_f32 || !q_f32 || !k_f32 || !v_f32 || N <= 0) return -1;
    struct { int32_t N, num_heads, head_dim; } p = { N, num_heads, head_dim };
    [ctx->enc setComputePipelineState:ctx->pso_split_qkv];
    [ctx->enc setBuffer:mtl_of(qkv_f32, ctx->dummy_buf) offset:0 atIndex:0];
    [ctx->enc setBuffer:mtl_of(q_f32, ctx->dummy_buf) offset:0 atIndex:1];
    [ctx->enc setBuffer:mtl_of(k_f32, ctx->dummy_buf) offset:0 atIndex:2];
    [ctx->enc setBuffer:mtl_of(v_f32, ctx->dummy_buf) offset:0 atIndex:3];
    [ctx->enc setBytes:&p length:sizeof(p) atIndex:4];
    MTLSize grid = MTLSizeMake(num_heads * head_dim, N, 1);
    [ctx->enc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    return 0;
}

int dmlx_mm_mha(
    DmlxMmCtx *ctx,
    const DmlxBuf *q_f32, const DmlxBuf *k_f32, const DmlxBuf *v_f32, DmlxBuf *out_f32,
    int32_t N, int32_t num_heads, int32_t num_kv_heads, int32_t head_dim,
    float scale, int32_t block_size, const DmlxBuf *cu_seqlens_opt, int32_t num_spans
) {
    if (!ctx || !ctx->enc || !q_f32 || !k_f32 || !v_f32 || !out_f32 || N <= 0 || head_dim > 128) return -1;
    struct { int32_t N, num_heads, num_kv_heads, head_dim; float scale; int32_t block_size, num_spans; } p = {
        N, num_heads, num_kv_heads, head_dim, scale, block_size, (cu_seqlens_opt && num_spans > 0) ? num_spans : 0
    };
    [ctx->enc setComputePipelineState:ctx->pso_mha];
    [ctx->enc setBuffer:mtl_of(q_f32, ctx->dummy_buf) offset:0 atIndex:0];
    [ctx->enc setBuffer:mtl_of(k_f32, ctx->dummy_buf) offset:0 atIndex:1];
    [ctx->enc setBuffer:mtl_of(v_f32, ctx->dummy_buf) offset:0 atIndex:2];
    [ctx->enc setBuffer:mtl_of(out_f32, ctx->dummy_buf) offset:0 atIndex:3];
    [ctx->enc setBuffer:mtl_of(cu_seqlens_opt, ctx->dummy_buf) offset:0 atIndex:4];
    [ctx->enc setBytes:&p length:sizeof(p) atIndex:5];
    [ctx->enc dispatchThreadgroups:MTLSizeMake(num_heads, N, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    return 0;
}

int dmlx_mm_conv2d_s2p1_gelu(
    DmlxMmCtx *ctx,
    const DmlxBuf *in_f32, const DmlxBuf *w, const DmlxBuf *b, DmlxBuf *out_f32,
    int32_t B, int32_t Hin, int32_t Win, int32_t Cin, int32_t Cout, int32_t wb_is_bf16
) {
    if (!ctx || !ctx->enc || !in_f32 || !w || !b || !out_f32 || B <= 0 || Hin <= 0 || Win <= 0) return -1;
    int32_t Hout = (Hin - 1) / 2 + 1;
    int32_t Wout = (Win - 1) / 2 + 1;
    struct { int32_t B, Hin, Win, Hout, Wout, Cin, Cout, wb_is_bf16; } p = {
        B, Hin, Win, Hout, Wout, Cin, Cout, wb_is_bf16 ? 1 : 0
    };
    [ctx->enc setComputePipelineState:ctx->pso_conv2d];
    [ctx->enc setBuffer:mtl_of(in_f32, ctx->dummy_buf) offset:0 atIndex:0];
    [ctx->enc setBuffer:mtl_of(w, ctx->dummy_buf) offset:0 atIndex:1];
    [ctx->enc setBuffer:mtl_of(b, ctx->dummy_buf) offset:0 atIndex:2];
    [ctx->enc setBuffer:mtl_of(out_f32, ctx->dummy_buf) offset:0 atIndex:3];
    [ctx->enc setBytes:&p length:sizeof(p) atIndex:4];
    MTLSize grid = MTLSizeMake(Cout, Wout, B * Hout);
    [ctx->enc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(MIN(32, Cout), MIN(8, Wout), 1)];
    return 0;
}

int dmlx_mm_cast_f32_to_bf16(DmlxMmCtx *ctx, const DmlxBuf *in_f32, DmlxBuf *out_bf16, int32_t count) {
    if (!ctx || !ctx->enc || !in_f32 || !out_bf16 || count <= 0) return -1;
    [ctx->enc setComputePipelineState:ctx->pso_f32_bf16];
    [ctx->enc setBuffer:mtl_of(in_f32, ctx->dummy_buf) offset:0 atIndex:0];
    [ctx->enc setBuffer:mtl_of(out_bf16, ctx->dummy_buf) offset:0 atIndex:1];
    [ctx->enc setBytes:&count length:sizeof(count) atIndex:2];
    [ctx->enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 0;
}

int dmlx_mm_cast_bf16_to_f32(DmlxMmCtx *ctx, const DmlxBuf *in_bf16, DmlxBuf *out_f32, int32_t count) {
    if (!ctx || !ctx->enc || !in_bf16 || !out_f32 || count <= 0) return -1;
    [ctx->enc setComputePipelineState:ctx->pso_bf16_f32];
    [ctx->enc setBuffer:mtl_of(in_bf16, ctx->dummy_buf) offset:0 atIndex:0];
    [ctx->enc setBuffer:mtl_of(out_f32, ctx->dummy_buf) offset:0 atIndex:1];
    [ctx->enc setBytes:&count length:sizeof(count) atIndex:2];
    [ctx->enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 0;
}
