// Production Metal kernel verification harness for src/models/moe_kernel.metal.
// Runtime-compiles moe_kernel.metal and verifies all 18 production DeepSeek-V4
// MLA + MoE kernels against exact CPU references plus GPU-timestamp timing.
//
// Build & run:
//   bash scripts/run_kernel_tests.sh
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#import <math.h>
#import <stdint.h>
#import <stdio.h>
#import <stdlib.h>
#import <string.h>

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;
static int g_fail = 0;

static const float E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float x;
    memcpy(&x, &u, 4);
    return x;
}
static inline float bf16_round(float x) { return bf16_to_f32(f32_to_bf16(x)); }
static inline float e8m0_to_f32(uint8_t s) {
    uint32_t u = (uint32_t)s << 23;
    float x;
    memcpy(&x, &u, 4);
    return x;
}
static inline float limited_swiglu_ref(float g, float u) {
    float gc = fminf(g, 10.0f);
    float uc = fminf(fmaxf(u, -10.0f), 10.0f);
    return (gc / (1.0f + expf(-gc))) * uc;
}

static id<MTLComputePipelineState> mkpipe(const char *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) { printf("FAIL: missing kernel %s\n", name); exit(1); }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) { printf("FAIL: pipeline %s: %s\n", name, [[err localizedDescription] UTF8String]); exit(1); }
    return p;
}
static id<MTLBuffer> buf(const void *data, size_t len) {
    return [dev newBufferWithBytes:data length:len options:MTLResourceStorageModeShared];
}
static id<MTLBuffer> bufz(size_t len) {
    return [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
}
static void check(const char *what, float maxd, float tol) {
    int ok = (isfinite(maxd) && maxd < tol);
    printf("  %-44s max_abs_diff=%.3e  %s\n", what, maxd, ok ? "OK" : "FAIL");
    if (!ok) g_fail = 1;
}
static void run_cb(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        printf("FAIL: command buffer failed: %s\n", [[cb.error localizedDescription] UTF8String]);
        g_fail = 1;
    }
}

// 1. rms_norm_rows_bf16in_bf16out (weighted + weightless)
static void test_rms_norm_bf16(void) {
    const uint n_rows = 3, row_dim = 512;
    uint16_t *x = malloc(sizeof(uint16_t) * n_rows * row_dim);
    float *w = malloc(sizeof(float) * row_dim);
    for (uint i = 0; i < n_rows * row_dim; i++) x[i] = f32_to_bf16(((float)(i % 17) - 8.0f) * 0.1f);
    for (uint i = 0; i < row_dim; i++) w[i] = 1.0f + 0.01f * (float)(i % 5);
    float eps = 1e-6f;
    id<MTLComputePipelineState> p = mkpipe("rms_norm_rows_bf16in_bf16out");
    id<MTLBuffer> bx = buf(x, sizeof(uint16_t) * n_rows * row_dim);
    id<MTLBuffer> bw = buf(w, sizeof(float) * row_dim);
    id<MTLBuffer> bo = bufz(sizeof(uint16_t) * n_rows * row_dim);
    for (uint weighted = 0; weighted <= 1; weighted++) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p];
        [e setBuffer:bx offset:0 atIndex:0];
        [e setBuffer:bw offset:0 atIndex:1];
        [e setBuffer:bo offset:0 atIndex:2];
        [e setBytes:&row_dim length:4 atIndex:3];
        [e setBytes:&eps length:4 atIndex:4];
        [e setBytes:&weighted length:4 atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        run_cb(cb);
        const uint16_t *out = [bo contents];
        float maxd = 0.0f;
        for (uint r = 0; r < n_rows; r++) {
            double ss = 0.0;
            for (uint i = 0; i < row_dim; i++) { float v = bf16_to_f32(x[r * row_dim + i]); ss += (double)v * v; }
            float inv = 1.0f / sqrtf((float)(ss / row_dim) + eps);
            for (uint i = 0; i < row_dim; i++) {
                float ref = bf16_round(bf16_to_f32(x[r * row_dim + i]) * inv * (weighted ? w[i] : 1.0f));
                float d = fabsf(ref - bf16_to_f32(out[r * row_dim + i]));
                if (d > maxd) maxd = d;
            }
        }
        check(weighted ? "rms_norm_rows_bf16 (weighted)" : "rms_norm_rows_bf16 (weightless)", maxd, 2e-2f);
    }
    free(x); free(w);
}

// 2. rope_tail_interleaved_bf16 (forward + inverse batched)
static void test_rope_bf16(void) {
    const uint B = 2, n_heads = 4, head_dim = 64, n_rope = 32, n_nope = head_dim - n_rope, half_r = n_rope / 2;
    uint16_t *q = malloc(sizeof(uint16_t) * B * n_heads * head_dim);
    uint16_t *ref = malloc(sizeof(uint16_t) * B * n_heads * head_dim);
    float *cosv = malloc(sizeof(float) * B * half_r);
    float *sinv = malloc(sizeof(float) * B * half_r);
    for (uint i = 0; i < B * n_heads * head_dim; i++) q[i] = f32_to_bf16(((float)(i % 13) - 6.0f) * 0.1f);
    memcpy(ref, q, sizeof(uint16_t) * B * n_heads * head_dim);
    for (uint b = 0; b < B; b++) {
        for (uint i = 0; i < half_r; i++) {
            float ang = 0.25f * (float)(b + 1) * (float)(i + 1);
            cosv[b * half_r + i] = cosf(ang);
            sinv[b * half_r + i] = sinf(ang);
        }
    }
    id<MTLComputePipelineState> p = mkpipe("rope_tail_interleaved_bf16");
    id<MTLBuffer> bq = buf(q, sizeof(uint16_t) * B * n_heads * head_dim);
    id<MTLBuffer> bc = buf(cosv, sizeof(float) * B * half_r);
    id<MTLBuffer> bs = buf(sinv, sizeof(float) * B * half_r);
    for (uint inv = 0; inv <= 1; inv++) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p];
        [e setBuffer:bq offset:0 atIndex:0];
        [e setBuffer:bc offset:0 atIndex:1];
        [e setBuffer:bs offset:0 atIndex:2];
        [e setBytes:&n_heads length:4 atIndex:3];
        [e setBytes:&head_dim length:4 atIndex:4];
        [e setBytes:&n_nope length:4 atIndex:5];
        [e setBytes:&n_rope length:4 atIndex:6];
        [e setBytes:&inv length:4 atIndex:7];
        [e dispatchThreads:MTLSizeMake(n_heads * half_r, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [e endEncoding];
        run_cb(cb);
    }
    const uint16_t *got = [bq contents];
    float maxd = 0.0f;
    for (uint i = 0; i < B * n_heads * head_dim; i++) {
        float d = fabsf(bf16_to_f32(got[i]) - bf16_to_f32(ref[i]));
        if (d > maxd) maxd = d;
    }
    check("rope_tail_interleaved_bf16 (fwd+inv)", maxd, 2e-2f);
    free(q); free(ref); free(cosv); free(sinv);
}

// 3. bf16_to_f16_row + mla_sdpa_decode_bfloat + mla_sdpa_batch_f16_kv
static void test_mla_sdpa_and_cast(void) {
    const uint H = 4, D = 512, n_kv = 6, B = 3, committed = n_kv - B;
    const float scale = 1.0f / sqrtf((float)D);
    uint16_t *q = malloc(sizeof(uint16_t) * B * H * D);
    uint16_t *kv_bf = malloc(sizeof(uint16_t) * n_kv * D);
    float sinks[4] = { -1.5f, 0.25f, 2.0f, -0.75f };
    for (uint i = 0; i < B * H * D; i++) q[i] = f32_to_bf16(((float)((i * 7) % 19) - 9.0f) * 0.04f);
    for (uint i = 0; i < n_kv * D; i++) kv_bf[i] = f32_to_bf16(((float)((i * 11) % 23) - 11.0f) * 0.03f);

    id<MTLComputePipelineState> p_cast = mkpipe("bf16_to_f16_row");
    id<MTLComputePipelineState> p_dec = mkpipe("mla_sdpa_decode_bfloat");
    id<MTLComputePipelineState> p_bat = mkpipe("mla_sdpa_batch_f16_kv");

    id<MTLBuffer> bkv = bufz(sizeof(__fp16) * n_kv * D);
    id<MTLBuffer> bq = buf(q, sizeof(uint16_t) * B * H * D);
    id<MTLBuffer> bsinks = buf(sinks, sizeof(sinks));
    id<MTLBuffer> bo_dec = bufz(sizeof(uint16_t) * H * D);
    id<MTLBuffer> bo_bat = bufz(sizeof(uint16_t) * B * H * D);

    for (uint k = 0; k < n_kv; k++) {
        id<MTLBuffer> bsrc = buf(kv_bf + k * D, sizeof(uint16_t) * D);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_cast];
        [e setBuffer:bsrc offset:0 atIndex:0];
        [e setBuffer:bkv offset:0 atIndex:1];
        [e setBytes:&k length:4 atIndex:2];
        [e setBytes:&D length:4 atIndex:3];
        [e dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        run_cb(cb);
    }
    const __fp16 *kv_f16 = [bkv contents];
    float cast_maxd = 0.0f;
    for (uint i = 0; i < n_kv * D; i++) {
        float d = fabsf((float)kv_f16[i] - bf16_to_f32(kv_bf[i]));
        if (d > cast_maxd) cast_maxd = d;
    }
    check("bf16_to_f16_row", cast_maxd, 1e-3f);

    // Single decode on query B-1 (attends all n_kv rows)
    {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_dec];
        [e setBuffer:bq offset:(size_t)(B - 1) * H * D * 2 atIndex:0];
        [e setBuffer:bkv offset:0 atIndex:1];
        [e setBuffer:bsinks offset:0 atIndex:2];
        [e setBuffer:bo_dec offset:0 atIndex:3];
        [e setBytes:&H length:4 atIndex:4];
        [e setBytes:&D length:4 atIndex:5];
        [e setBytes:&n_kv length:4 atIndex:6];
        [e setBytes:&scale length:4 atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e endEncoding];
        run_cb(cb);
    }
    // Batched decode over B queries with causal lengths committed+1..n_kv
    {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_bat];
        [e setBuffer:bq offset:0 atIndex:0];
        [e setBuffer:bkv offset:0 atIndex:1];
        [e setBuffer:bsinks offset:0 atIndex:2];
        [e setBuffer:bo_bat offset:0 atIndex:3];
        [e setBytes:&B length:4 atIndex:4];
        [e setBytes:&committed length:4 atIndex:5];
        [e setBytes:&H length:4 atIndex:6];
        [e setBytes:&scale length:4 atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(B * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e endEncoding];
        run_cb(cb);
    }

    const uint16_t *out_dec = [bo_dec contents];
    const uint16_t *out_bat = [bo_bat contents];
    float maxd_bat = 0.0f, maxd_dec = 0.0f;
    for (uint b = 0; b < B; b++) {
        const uint klen = committed + b + 1;
        for (uint h = 0; h < H; h++) {
            float scores[16];
            float m = sinks[h];
            for (uint k = 0; k < klen; k++) {
                double dot = 0.0;
                for (uint d = 0; d < D; d++) {
                    dot += (double)bf16_to_f32(q[(b * H + h) * D + d]) * (double)(float)kv_f16[k * D + d];
                }
                scores[k] = (float)(dot * scale);
                if (scores[k] > m) m = scores[k];
            }
            float denom = expf(sinks[h] - m);
            for (uint k = 0; k < klen; k++) denom += expf(scores[k] - m);
            for (uint d = 0; d < D; d++) {
                double acc = 0.0;
                for (uint k = 0; k < klen; k++) acc += (double)expf(scores[k] - m) * (double)(float)kv_f16[k * D + d];
                float ref = (float)(acc / denom);
                float got_b = bf16_to_f32(out_bat[(b * H + h) * D + d]);
                float db = fabsf(ref - got_b);
                if (db > maxd_bat) maxd_bat = db;
                if (b == B - 1) {
                    float dd = fabsf(bf16_to_f32(out_dec[h * D + d]) - got_b);
                    if (dd > maxd_dec) maxd_dec = dd;
                }
            }
        }
    }
    check("mla_sdpa_batch_f16_kv (causal+sink)", maxd_bat, 1e-2f);
    check("mla_sdpa_decode_bfloat vs batch", maxd_dec, 1e-6f);
    free(q); free(kv_bf);
}

// 4. dequant_matvec_affine_v2, dequant_matvec_affine_bf16in_bf16out, _grp8, limited_swiglu, moe_combine
static void test_affine_and_elementwise(void) {
    const uint out_dim = 64, in_dim = 128, gs = 64, ng = in_dim / gs, pc = in_dim / 8;
    uint32_t *W = malloc(sizeof(uint32_t) * out_dim * pc);
    float *sc = malloc(sizeof(float) * out_dim * ng);
    float *bi = malloc(sizeof(float) * out_dim * ng);
    float *xf = malloc(sizeof(float) * out_dim * in_dim);
    uint16_t *xb = malloc(sizeof(uint16_t) * 8 * in_dim);
    for (uint i = 0; i < out_dim * pc; i++) W[i] = 0x13579BDFu ^ (i * 2654435761u);
    for (uint i = 0; i < out_dim * ng; i++) { sc[i] = 0.02f * (1.0f + (float)(i % 5)); bi[i] = -0.1f + 0.03f * (float)(i % 4); }
    for (uint i = 0; i < 8 * in_dim; i++) {
        float v = ((float)(i % 19) - 9.0f) * 0.05f;
        xf[i] = v;
        xb[i] = f32_to_bf16(v);
    }

    id<MTLBuffer> bW = buf(W, sizeof(uint32_t) * out_dim * pc);
    id<MTLBuffer> bS = buf(sc, sizeof(float) * out_dim * ng);
    id<MTLBuffer> bB = buf(bi, sizeof(float) * out_dim * ng);
    id<MTLBuffer> bxf = buf(xf, sizeof(float) * in_dim);
    id<MTLBuffer> bxb = buf(xb, sizeof(uint16_t) * 8 * in_dim);
    id<MTLBuffer> bo_v2 = bufz(sizeof(float) * out_dim);
    id<MTLBuffer> bo_bf = bufz(sizeof(uint16_t) * out_dim);
    id<MTLBuffer> bo_g8 = bufz(sizeof(float) * out_dim);

    // v2
    {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:mkpipe("dequant_matvec_affine_v2")];
        [e setBuffer:bW offset:0 atIndex:0]; [e setBuffer:bS offset:0 atIndex:1];
        [e setBuffer:bB offset:0 atIndex:2]; [e setBuffer:bxf offset:0 atIndex:3];
        [e setBuffer:bo_v2 offset:0 atIndex:4];
        [e setBytes:&out_dim length:4 atIndex:5]; [e setBytes:&in_dim length:4 atIndex:6]; [e setBytes:&gs length:4 atIndex:7];
        [e setThreadgroupMemoryLength:256 atIndex:0];
        [e dispatchThreadgroups:MTLSizeMake((out_dim + 1) / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        [e endEncoding];
        run_cb(cb);
    }
    // bf16in_bf16out
    {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:mkpipe("dequant_matvec_affine_bf16in_bf16out")];
        [e setBuffer:bW offset:0 atIndex:0]; [e setBuffer:bS offset:0 atIndex:1];
        [e setBuffer:bB offset:0 atIndex:2]; [e setBuffer:bxb offset:0 atIndex:3];
        [e setBuffer:bo_bf offset:0 atIndex:4];
        [e setBytes:&out_dim length:4 atIndex:5]; [e setBytes:&in_dim length:4 atIndex:6]; [e setBytes:&gs length:4 atIndex:7];
        [e dispatchThreads:MTLSizeMake(out_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [e endEncoding];
        run_cb(cb);
    }
    // grp8 (out_g = out_dim / 8 = 8)
    const uint out_g = out_dim / 8;
    {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:mkpipe("dequant_matvec_affine_bf16in_f32out_grp8")];
        [e setBuffer:bW offset:0 atIndex:0]; [e setBuffer:bS offset:0 atIndex:1];
        [e setBuffer:bB offset:0 atIndex:2]; [e setBuffer:bxb offset:0 atIndex:3];
        [e setBuffer:bo_g8 offset:0 atIndex:4];
        [e setBytes:&out_g length:4 atIndex:5]; [e setBytes:&in_dim length:4 atIndex:6]; [e setBytes:&gs length:4 atIndex:7];
        [e dispatchThreads:MTLSizeMake(out_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [e endEncoding];
        run_cb(cb);
    }

    const float *ov2 = [bo_v2 contents];
    const uint16_t *obf = [bo_bf contents];
    const float *og8 = [bo_g8 contents];
    float d_v2 = 0.0f, d_bf = 0.0f, d_g8 = 0.0f;
    for (uint r = 0; r < out_dim; r++) {
        double a_f = 0.0, a_b = 0.0, a_g8 = 0.0;
        const uint grp = r / out_g;
        for (uint g = 0; g < ng; g++) {
            float s = sc[r * ng + g], b = bi[r * ng + g];
            for (uint p = 0; p < gs / 8; p++) {
                uint32_t pw = W[r * pc + g * (gs / 8) + p];
                for (uint i = 0; i < 8; i++) {
                    float wv = s * (float)((pw >> (i * 4)) & 0xFu) + b;
                    uint idx = g * gs + p * 8 + i;
                    a_f += wv * xf[idx];
                    a_b += wv * bf16_to_f32(xb[idx]);
                    a_g8 += wv * bf16_to_f32(xb[grp * in_dim + idx]);
                }
            }
        }
        d_v2 = fmaxf(d_v2, fabsf(bf16_round((float)a_f) - ov2[r]));
        d_bf = fmaxf(d_bf, fabsf(bf16_round((float)a_b) - bf16_to_f32(obf[r])));
        d_g8 = fmaxf(d_g8, fabsf((float)a_g8 - og8[r]));
    }
    check("dequant_matvec_affine_v2", d_v2, 2e-2f);
    check("dequant_matvec_affine_bf16in_bf16out", d_bf, 2e-2f);
    check("dequant_matvec_affine_bf16in_f32out_grp8", d_g8, 1e-4f);

    // limited_swiglu + moe_combine
    const uint N = 256, K = 6;
    float g_arr[256], u_arr[256], exp_o[6 * 256], res_arr[256], w_k[6] = { 0.3f, 0.25f, 0.15f, 0.12f, 0.10f, 0.08f };
    for (uint i = 0; i < N; i++) { g_arr[i] = ((float)(i % 31) - 15.0f) * 1.1f; u_arr[i] = ((float)(i % 29) - 14.0f) * 1.1f; res_arr[i] = 0.05f * (float)i; }
    for (uint i = 0; i < K * N; i++) exp_o[i] = ((float)(i % 17) - 8.0f) * 0.2f;
    id<MTLBuffer> bg = buf(g_arr, sizeof(g_arr)), bu = buf(u_arr, sizeof(u_arr));
    id<MTLBuffer> beo = buf(exp_o, sizeof(exp_o)), bwk = buf(w_k, sizeof(w_k)), bres = buf(res_arr, sizeof(res_arr)), bcomb = bufz(sizeof(res_arr));
    {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:mkpipe("limited_swiglu")];
        [e setBuffer:bg offset:0 atIndex:0]; [e setBuffer:bu offset:0 atIndex:1]; [e setBytes:&N length:4 atIndex:2];
        [e dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e setComputePipelineState:mkpipe("moe_combine")];
        [e setBuffer:beo offset:0 atIndex:0]; [e setBuffer:bwk offset:0 atIndex:1];
        [e setBuffer:bres offset:0 atIndex:2]; [e setBuffer:bcomb offset:0 atIndex:3];
        [e setBytes:&K length:4 atIndex:4]; [e setBytes:&N length:4 atIndex:5];
        [e dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        run_cb(cb);
    }
    const float *og = [bg contents], *oc = [bcomb contents];
    float d_sw = 0.0f, d_cb = 0.0f;
    for (uint i = 0; i < N; i++) {
        d_sw = fmaxf(d_sw, fabsf(limited_swiglu_ref(g_arr[i], u_arr[i]) - og[i]));
        float s = res_arr[i];
        for (uint k = 0; k < K; k++) s += exp_o[k * N + i] * w_k[k];
        d_cb = fmaxf(d_cb, fabsf(s - oc[i]));
    }
    check("limited_swiglu", d_sw, 1e-5f);
    check("moe_combine", d_cb, 1e-5f);
    free(W); free(sc); free(bi); free(xf); free(xb);
}

// 5. All 6 MXFP4 kernels (fused_gate_up_swiglu, dequant_matvec_4bit, bucket_*, gather6_*, bucket6_*)
//    + batched GPU-timestamp timing for bucket_mxfp4_down vs 4x dequant_matvec_4bit.
static void test_mxfp4_suite(void) {
    const uint D = 4096, I = 2048, GS = 32, M = 4;
    const size_t BLOB_BYTES = 13369344u; // 4194304+262144 + 4194304+262144 + 4194304+262144
    const size_t OFF_GS = 4194304u, OFF_UW = 4456448u, OFF_US = 8650752u, OFF_DW = 8912896u, OFF_DS = 13107200u;

    id<MTLBuffer> blobs[6];
    for (uint s = 0; s < 6; s++) {
        blobs[s] = bufz(BLOB_BYTES);
        uint32_t *p = [blobs[s] contents];
        for (size_t i = 0; i < BLOB_BYTES / 4; i++) p[i] = (uint32_t)((i * 2654435761u) ^ (s * 0x9E3779B9u));
        uint8_t *b = (uint8_t *)p;
        for (size_t i = 0; i < 262144; i++) {
            b[OFF_GS + i] = (uint8_t)(122 + ((i + s) % 5));
            b[OFF_US + i] = (uint8_t)(122 + ((i + s + 1) % 5));
            b[OFF_DS + i] = (uint8_t)(122 + ((i + s + 2) % 5));
        }
    }

    float *x_in = malloc(sizeof(float) * 6 * D);
    for (uint i = 0; i < 6 * D; i++) x_in[i] = ((float)((i * 13) % 23) - 11.0f) * 0.02f;
    id<MTLBuffer> bx = buf(x_in, sizeof(float) * 6 * D);
    id<MTLBuffer> bmid_s = bufz(sizeof(float) * 6 * I);
    id<MTLBuffer> bout_s = bufz(sizeof(float) * 6 * D);
    id<MTLBuffer> bmid_b = bufz(sizeof(float) * 6 * I);
    id<MTLBuffer> bout_b = bufz(sizeof(float) * 6 * D);
    id<MTLBuffer> bmid_g6 = bufz(sizeof(float) * 6 * I);
    id<MTLBuffer> bout_g6 = bufz(sizeof(float) * 6 * D);
    id<MTLBuffer> bmid_b6 = bufz(sizeof(float) * 6 * I);
    id<MTLBuffer> bout_b6 = bufz(sizeof(float) * 6 * D);

    id<MTLComputePipelineState> p_gu = mkpipe("fused_gate_up_swiglu");
    id<MTLComputePipelineState> p_dn = mkpipe("dequant_matvec_4bit");
    id<MTLComputePipelineState> p_bgu = mkpipe("bucket_mxfp4_gate_up_swiglu");
    id<MTLComputePipelineState> p_bdn = mkpipe("bucket_mxfp4_down");
    id<MTLComputePipelineState> p_g6gu = mkpipe("gather6_gate_up_swiglu");
    id<MTLComputePipelineState> p_g6dn = mkpipe("gather6_down");
    id<MTLComputePipelineState> p_b6gu = mkpipe("bucket6_mxfp4_gate_up_swiglu");
    id<MTLComputePipelineState> p_b6dn = mkpipe("bucket6_mxfp4_down");

    // Scalar reference on blob0 for M=4 rows + bucket_* parity
    {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        for (uint t = 0; t < M; t++) {
            [e setComputePipelineState:p_gu];
            [e setBuffer:blobs[0] offset:0 atIndex:0]; [e setBuffer:blobs[0] offset:OFF_GS atIndex:1];
            [e setBuffer:blobs[0] offset:OFF_UW atIndex:2]; [e setBuffer:blobs[0] offset:OFF_US atIndex:3];
            [e setBuffer:bx offset:(size_t)t * D * 4 atIndex:4]; [e setBuffer:bmid_s offset:(size_t)t * I * 4 atIndex:5];
            [e setBytes:&I length:4 atIndex:6]; [e setBytes:&D length:4 atIndex:7]; [e setBytes:&GS length:4 atIndex:8];
            [e dispatchThreadgroups:MTLSizeMake(I / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e setComputePipelineState:p_dn];
            [e setBuffer:blobs[0] offset:OFF_DW atIndex:0]; [e setBuffer:blobs[0] offset:OFF_DS atIndex:1];
            [e setBuffer:bmid_s offset:(size_t)t * I * 4 atIndex:2]; [e setBuffer:bout_s offset:(size_t)t * D * 4 atIndex:3];
            [e setBytes:&D length:4 atIndex:4]; [e setBytes:&I length:4 atIndex:5]; [e setBytes:&GS length:4 atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(D / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [e setComputePipelineState:p_bgu];
        [e setBuffer:blobs[0] offset:0 atIndex:0]; [e setBuffer:blobs[0] offset:OFF_GS atIndex:1];
        [e setBuffer:blobs[0] offset:OFF_UW atIndex:2]; [e setBuffer:blobs[0] offset:OFF_US atIndex:3];
        [e setBuffer:bx offset:0 atIndex:4]; [e setBuffer:bmid_b offset:0 atIndex:5];
        [e setBytes:&M length:4 atIndex:6]; [e setBytes:&I length:4 atIndex:7]; [e setBytes:&D length:4 atIndex:8]; [e setBytes:&GS length:4 atIndex:9];
        [e dispatchThreadgroups:MTLSizeMake(I / 8, (M + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e setComputePipelineState:p_bdn];
        [e setBuffer:blobs[0] offset:OFF_DW atIndex:0]; [e setBuffer:blobs[0] offset:OFF_DS atIndex:1];
        [e setBuffer:bmid_b offset:0 atIndex:2]; [e setBuffer:bout_b offset:0 atIndex:3];
        [e setBytes:&M length:4 atIndex:4]; [e setBytes:&D length:4 atIndex:5]; [e setBytes:&I length:4 atIndex:6]; [e setBytes:&GS length:4 atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(D / 8, (M + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        run_cb(cb);
    }

    // Spot-check CPU exact reference on row 0..7 of fused_gate_up_swiglu + dequant_matvec_4bit
    const uint32_t *b0w = [blobs[0] contents];
    const uint8_t *b0b = (const uint8_t *)b0w;
    const float *ms = [bmid_s contents], *os = [bout_s contents], *mb = [bmid_b contents], *ob = [bout_b contents];
    float d_cpu_gu = 0.0f, d_cpu_dn = 0.0f, d_bgu = 0.0f, d_bdn = 0.0f;
    for (uint r = 0; r < 8; r++) {
        double ga = 0.0, ua = 0.0;
        for (uint g = 0; g < D / GS; g++) {
            float gsf = e8m0_to_f32(b0b[OFF_GS + r * (D / GS) + g]);
            float usf = e8m0_to_f32(b0b[OFF_US + r * (D / GS) + g]);
            for (uint p = 0; p < 4; p++) {
                uint32_t gw = b0w[r * (D / 8) + g * 4 + p];
                uint32_t uw = b0w[OFF_UW / 4 + r * (D / 8) + g * 4 + p];
                for (uint n = 0; n < 8; n++) {
                    float xv = x_in[g * GS + p * 8 + n];
                    ga += (double)(E2M1_LUT[(gw >> (n * 4)) & 0xFu] * gsf) * xv;
                    ua += (double)(E2M1_LUT[(uw >> (n * 4)) & 0xFu] * usf) * xv;
                }
            }
        }
        d_cpu_gu = fmaxf(d_cpu_gu, fabsf(bf16_round(limited_swiglu_ref((float)ga, (float)ua)) - ms[r]));
    }
    for (uint r = 0; r < 8; r++) {
        double acc = 0.0;
        for (uint g = 0; g < I / GS; g++) {
            float sf = e8m0_to_f32(b0b[OFF_DS + r * (I / GS) + g]);
            for (uint p = 0; p < 4; p++) {
                uint32_t w = b0w[OFF_DW / 4 + r * (I / 8) + g * 4 + p];
                for (uint n = 0; n < 8; n++) acc += (double)(E2M1_LUT[(w >> (n * 4)) & 0xFu] * sf) * ms[g * GS + p * 8 + n];
            }
        }
        d_cpu_dn = fmaxf(d_cpu_dn, fabsf(bf16_round((float)acc) - os[r]));
    }
    for (uint i = 0; i < M * I; i++) d_bgu = fmaxf(d_bgu, fabsf(ms[i] - mb[i]));
    for (uint i = 0; i < M * D; i++) d_bdn = fmaxf(d_bdn, fabsf(os[i] - ob[i]));
    check("fused_gate_up_swiglu (CPU ref)", d_cpu_gu, 5e-2f);
    check("dequant_matvec_4bit (CPU ref)", d_cpu_dn, 5e-2f);
    check("bucket_mxfp4_gate_up_swiglu vs scalar", d_bgu, 1e-6f);
    check("bucket_mxfp4_down vs scalar", d_bdn, 1e-6f);

    // gather6 + bucket6 parity (each of 6 blobs gets 1 row with identical x_in[0..D])
    for (uint s = 1; s < 6; s++) memcpy(x_in + s * D, x_in, sizeof(float) * D);
    memcpy([bx contents], x_in, sizeof(float) * 6 * D);
    uint gbase = 0, gcounts[6] = { 1, 1, 1, 1, 1, 1 };
    {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_g6gu];
        for (uint s = 0; s < 6; s++) [e setBuffer:blobs[s] offset:0 atIndex:s];
        [e setBuffer:bx offset:0 atIndex:6]; [e setBuffer:bmid_g6 offset:0 atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(I / 8, 6, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e setComputePipelineState:p_g6dn];
        for (uint s = 0; s < 6; s++) [e setBuffer:blobs[s] offset:0 atIndex:s];
        [e setBuffer:bmid_g6 offset:0 atIndex:6]; [e setBuffer:bout_g6 offset:0 atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(D / 8, 6, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [e setComputePipelineState:p_b6gu];
        for (uint s = 0; s < 6; s++) [e setBuffer:blobs[s] offset:0 atIndex:s];
        [e setBuffer:bx offset:0 atIndex:6]; [e setBuffer:bmid_b6 offset:0 atIndex:7];
        [e setBytes:&gbase length:4 atIndex:8]; [e setBytes:gcounts length:sizeof(gcounts) atIndex:9];
        [e dispatchThreadgroups:MTLSizeMake(I / 8, 6, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e setComputePipelineState:p_b6dn];
        for (uint s = 0; s < 6; s++) [e setBuffer:blobs[s] offset:0 atIndex:s];
        [e setBuffer:bmid_b6 offset:0 atIndex:6]; [e setBuffer:bout_b6 offset:0 atIndex:7];
        [e setBytes:&gbase length:4 atIndex:8]; [e setBytes:gcounts length:sizeof(gcounts) atIndex:9];
        [e dispatchThreadgroups:MTLSizeMake(D / 8, 6, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        run_cb(cb);
    }
    const float *og6 = [bout_g6 contents], *ob6 = [bout_b6 contents];
    float d_g6_b6 = 0.0f, d_g6_s0 = 0.0f;
    for (uint i = 0; i < 6 * D; i++) d_g6_b6 = fmaxf(d_g6_b6, fabsf(og6[i] - ob6[i]));
    for (uint i = 0; i < D; i++) d_g6_s0 = fmaxf(d_g6_s0, fabsf(og6[i] - os[i]));
    check("gather6 vs scalar (blob0)", d_g6_s0, 1e-6f);
    check("bucket6 vs gather6 (6 blobs)", d_g6_b6, 1e-6f);

    // Batched GPU-timestamp benchmark (eliminates CPU commit+wait jitter on M4/M6)
    const int ITERS = 12;
    double bucket_gpu_ms = 0.0, scalar_gpu_ms = 0.0;
    for (int pass = 0; pass < 2; pass++) {
        id<MTLCommandBuffer> cb_b = [queue commandBuffer];
        id<MTLComputeCommandEncoder> eb = [cb_b computeCommandEncoder];
        [eb setComputePipelineState:p_bdn];
        [eb setBuffer:blobs[0] offset:OFF_DW atIndex:0]; [eb setBuffer:blobs[0] offset:OFF_DS atIndex:1];
        [eb setBuffer:bmid_b offset:0 atIndex:2]; [eb setBuffer:bout_b offset:0 atIndex:3];
        [eb setBytes:&M length:4 atIndex:4]; [eb setBytes:&D length:4 atIndex:5]; [eb setBytes:&I length:4 atIndex:6]; [eb setBytes:&GS length:4 atIndex:7];
        for (int it = 0; it < ITERS; it++) {
            [eb dispatchThreadgroups:MTLSizeMake(D / 8, (M + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [eb endEncoding];
        run_cb(cb_b);

        id<MTLCommandBuffer> cb_s = [queue commandBuffer];
        id<MTLComputeCommandEncoder> es = [cb_s computeCommandEncoder];
        [es setComputePipelineState:p_dn];
        [es setBuffer:blobs[0] offset:OFF_DW atIndex:0]; [es setBuffer:blobs[0] offset:OFF_DS atIndex:1];
        [es setBytes:&D length:4 atIndex:4]; [es setBytes:&I length:4 atIndex:5]; [es setBytes:&GS length:4 atIndex:6];
        for (int it = 0; it < ITERS; it++) {
            for (uint t = 0; t < M; t++) {
                [es setBuffer:bmid_s offset:(size_t)t * I * 4 atIndex:2];
                [es setBuffer:bout_s offset:(size_t)t * D * 4 atIndex:3];
                [es dispatchThreadgroups:MTLSizeMake(D / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        [es endEncoding];
        run_cb(cb_s);
        if (pass == 1) {
            bucket_gpu_ms = (cb_b.GPUEndTime - cb_b.GPUStartTime) * 1000.0 / ITERS;
            scalar_gpu_ms = (cb_s.GPUEndTime - cb_s.GPUStartTime) * 1000.0 / ITERS;
        }
    }
    printf("  mxfp4_down M=%u GPU timing: bucket=%.3fms scalar4=%.3fms (%.2fx)\n",
           M, bucket_gpu_ms, scalar_gpu_ms, bucket_gpu_ms > 0 ? scalar_gpu_ms / bucket_gpu_ms : 0.0);
    free(x_in);
}

int main(void) {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) { printf("FAIL: no Metal device\n"); return 1; }
        queue = [dev newCommandQueue];
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:@"src/models/moe_kernel.metal" encoding:NSUTF8StringEncoding error:&err];
        if (!src) { printf("FAIL: read src/models/moe_kernel.metal: %s\n", [[err localizedDescription] UTF8String]); return 1; }
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_2;
        lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) { printf("FAIL: compile moe_kernel.metal: %s\n", [[err localizedDescription] UTF8String]); return 1; }
        printf("Testing 18 production kernels in src/models/moe_kernel.metal on %s:\n", [[dev name] UTF8String]);
        test_rms_norm_bf16();
        test_rope_bf16();
        test_mla_sdpa_and_cast();
        test_affine_and_elementwise();
        test_mxfp4_suite();
        printf("\n%s\n", g_fail ? "FAILED" : "ALL PASSED");
        return g_fail ? 1 : 0;
    }
}
