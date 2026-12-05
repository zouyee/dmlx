#ifndef DMLX_DFLASH2_NATIVE_KERNELS_H
#define DMLX_DFLASH2_NATIVE_KERNELS_H

// Single-MTLCommandBuffer native Metal kernels for Qwen3.8 DFlash2 5-layer
// block-parallel speculative drafter (Apple Silicon Metal 3.2).
static const char kDFlash2NativeMSL[] = R"MSL(
#include <metal_stdlib>
using namespace metal;
typedef bfloat bfloat16_t;

// ============================================================
// 1. Standard RMSNorm (no +1 offset! Matches DFlash2 nn.RMSNorm)
//    Optional row_offset so final norm reads rows 1..7 directly.
// ============================================================
kernel void df2_rmsnorm(
    const device bfloat16_t* x_in  [[buffer(0)]],
    const device float* w          [[buffer(1)]],
    device bfloat16_t* normed      [[buffer(2)]],
    constant uint* params          [[buffer(3)]], // [H, eps_bits, row_offset]
    uint t                         [[thread_index_in_threadgroup]],
    uint row                       [[threadgroup_position_in_grid]]
) {
    const uint H = params[0];
    const float eps = as_type<float>(params[1]);
    const uint row_off = params[2];
    const device bfloat16_t* xd = x_in + ulong(row + row_off) * ulong(H);
    device bfloat16_t* nd = normed + ulong(row) * ulong(H);

    float vals[8];
    float local = 0.0f;
    uint k = 0;
    for (uint idx = t; idx < H; idx += 1024) {
        float v = float(xd[idx]);
        vals[k++] = v;
        local += v * v;
    }
    local = simd_sum(local);
    threadgroup float red[32];
    const uint lane = t % 32;
    const uint wid = t / 32;
    if (lane == 0) red[wid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float s2 = red[lane];
        s2 = simd_sum(s2);
        if (lane == 0) red[0] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(H) + eps);
    k = 0;
    for (uint idx = t; idx < H; idx += 1024) {
        nd[idx] = bfloat16_t((vals[k++] * inv) * w[idx]);
    }
}

// ============================================================
// 2. Vectorized uint4 (128-bit) MMA QMM kernels (4-bit affine, GS=64, M <= 8)
// ============================================================
#define DF2_MMA_STEP(ACC, WQ, SC, BS, XA0, XA1, XB0, XB1) do { \
    _Pragma("unroll") \
    for (int g = 0; g < 4; ++g) { \
        const int lo = g >> 1; \
        const int hi = 2 + (g >> 1); \
        const uint qv = ((g & 1) == 0) \
            ? ((WQ[lo] & 0xFFFFu) | (WQ[hi] << 16)) \
            : ((WQ[lo] >> 16) | (WQ[hi] & 0xFFFF0000u)); \
        _Pragma("unroll") \
        for (int i = 0; i < 4; ++i) { \
            const int f = g * 4 + i; \
            const uint pr = ((qv >> (4 * i)) & 0x000F000Fu) | 0x64006400u; \
            const half2 hv = as_type<half2>(pr) - half2(1024.0h); \
            simdgroup_matrix<float, 8, 8> ma, mb; \
            ma.thread_elements()[0] = fma(float(hv.x), SC, BS); \
            ma.thread_elements()[1] = fma(float(hv.y), SC, BS); \
            mb.thread_elements()[0] = float((f < 8) ? XA0[f & 7] : XB0[f & 7]); \
            mb.thread_elements()[1] = float((f < 8) ? XA1[f & 7] : XB1[f & 7]); \
            simdgroup_multiply_accumulate(ACC, ma, mb, ACC); \
        } \
    } \
} while (0)

template <int K, int WK, typename OutT>
inline void df2_mma_bn32_impl(
    const device bfloat16_t* x,
    const device uint* w_q,
    const device bfloat16_t* scales,
    const device bfloat16_t* biases,
    device OutT* y,
    threadgroup float2* part,
    int M, int out_stride, int n_off, int out_off,
    uint sgid, uint lane, uint tgx
) {
    constexpr int BK = 128, GS = 64, TN = 4, BN = 32;
    constexpr long ROW_BYTES = long(K) / 2;
    constexpr int GROUPS = K / GS;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long w_col = long(n_off) + long(tgx) * BN;
    const long y_col = long(out_off) + long(tgx) * BN;
    const bool r0 = int(fn_) < M;
    const bool r1 = int(fn_) + 1 < M;
    const device uchar* wl = (const device uchar*)w_q + (w_col + long(fm)) * ROW_BYTES + 8 * fn_;
    const device bfloat16_t* x0 = x + min(int(fn_), M - 1) * K + 16 * fm;
    const device bfloat16_t* x1 = x + min(int(fn_) + 1, M - 1) * K + 16 * fm;

    simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc2 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc3 = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (w_col + long(fm)) * GROUPS + g_off;

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<bfloat16_t, 8> xa0 = *((const device vec<bfloat16_t, 8>*)(x0 + k));
        const vec<bfloat16_t, 8> xb0 = *((const device vec<bfloat16_t, 8>*)(x0 + k + 8));
        const vec<bfloat16_t, 8> xa1 = *((const device vec<bfloat16_t, 8>*)(x1 + k));
        const vec<bfloat16_t, 8> xb1 = *((const device vec<bfloat16_t, 8>*)(x1 + k + 8));
        const int kg = k / GS;
        const uint4 wq0 = *((const device uint4*)(wl + 0 * ROW_BYTES + k / 2));
        const uint4 wq1 = *((const device uint4*)(wl + 8 * ROW_BYTES + k / 2));
        const uint4 wq2 = *((const device uint4*)(wl + 16 * ROW_BYTES + k / 2));
        const uint4 wq3 = *((const device uint4*)(wl + 24 * ROW_BYTES + k / 2));
        const float sc0 = float(scales[sb_base + 0 * GROUPS + kg]);
        const float bs0 = float(biases[sb_base + 0 * GROUPS + kg]);
        const float sc1 = float(scales[sb_base + 8 * GROUPS + kg]);
        const float bs1 = float(biases[sb_base + 8 * GROUPS + kg]);
        const float sc2 = float(scales[sb_base + 16 * GROUPS + kg]);
        const float bs2 = float(biases[sb_base + 16 * GROUPS + kg]);
        const float sc3 = float(scales[sb_base + 24 * GROUPS + kg]);
        const float bs3 = float(biases[sb_base + 24 * GROUPS + kg]);
        DF2_MMA_STEP(acc0, wq0, sc0, bs0, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP(acc1, wq1, sc1, bs1, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP(acc2, wq2, sc2, bs2, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP(acc3, wq3, sc3, bs3, xa0, xa1, xb0, xb1);
    }
    if (sgid > 0) {
        part[((int(sgid) - 1) * TN + 0) * 32 + int(lane)] = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 1) * 32 + int(lane)] = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 2) * 32 + int(lane)] = float2(acc2.thread_elements()[0], acc2.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 3) * 32 + int(lane)] = float2(acc3.thread_elements()[0], acc3.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float2 t0 = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        float2 t1 = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
        float2 t2 = float2(acc2.thread_elements()[0], acc2.thread_elements()[1]);
        float2 t3 = float2(acc3.thread_elements()[0], acc3.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            t0 += part[(wk * TN + 0) * 32 + int(lane)];
            t1 += part[(wk * TN + 1) * 32 + int(lane)];
            t2 += part[(wk * TN + 2) * 32 + int(lane)];
            t3 += part[(wk * TN + 3) * 32 + int(lane)];
        }
        if (r0) {
            y[long(fn_) * long(out_stride) + y_col +  0 + long(fm)] = OutT(t0.x);
            y[long(fn_) * long(out_stride) + y_col +  8 + long(fm)] = OutT(t1.x);
            y[long(fn_) * long(out_stride) + y_col + 16 + long(fm)] = OutT(t2.x);
            y[long(fn_) * long(out_stride) + y_col + 24 + long(fm)] = OutT(t3.x);
        }
        if (r1) {
            y[(long(fn_) + 1) * long(out_stride) + y_col +  0 + long(fm)] = OutT(t0.y);
            y[(long(fn_) + 1) * long(out_stride) + y_col +  8 + long(fm)] = OutT(t1.y);
            y[(long(fn_) + 1) * long(out_stride) + y_col + 16 + long(fm)] = OutT(t2.y);
            y[(long(fn_) + 1) * long(out_stride) + y_col + 24 + long(fm)] = OutT(t3.y);
        }
    }
}

kernel void df2_qmm_k5120(
    const device bfloat16_t* x      [[buffer(0)]],
    const device uint* w_q          [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]],
    const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y            [[buffer(4)]],
    constant int* dims              [[buffer(5)]], // [M, out_stride, n_off, out_off]
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint tgx                        [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[15 * 4 * 32];
    df2_mma_bn32_impl<5120, 16, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_k5120_f32(
    const device bfloat16_t* x      [[buffer(0)]],
    const device uint* w_q          [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]],
    const device bfloat16_t* biases [[buffer(3)]],
    device float* y                 [[buffer(4)]],
    constant int* dims              [[buffer(5)]], // [M, out_stride, n_off, out_off]
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint tgx                        [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[7 * 4 * 32];
    df2_mma_bn32_impl<5120, 8, float>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_k17408(
    const device bfloat16_t* x      [[buffer(0)]],
    const device uint* w_q          [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]],
    const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y            [[buffer(4)]],
    constant int* dims              [[buffer(5)]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint tgx                        [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[15 * 4 * 32];
    df2_mma_bn32_impl<17408, 16, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_k25600(
    const device bfloat16_t* x      [[buffer(0)]],
    const device uint* w_q          [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]],
    const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y            [[buffer(4)]],
    constant int* dims              [[buffer(5)]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint tgx                        [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[15 * 4 * 32];
    df2_mma_bn32_impl<25600, 16, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_k2048(
    const device bfloat16_t* x      [[buffer(0)]],
    const device uint* w_q          [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]],
    const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y            [[buffer(4)]],
    constant int* dims              [[buffer(5)]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint tgx                        [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[7 * 4 * 32];
    df2_mma_bn32_impl<2048, 8, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_k2048_f32(
    const device bfloat16_t* x      [[buffer(0)]],
    const device uint* w_q          [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]],
    const device bfloat16_t* biases [[buffer(3)]],
    device float* y                 [[buffer(4)]],
    constant int* dims              [[buffer(5)]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint tgx                        [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[7 * 4 * 32];
    df2_mma_bn32_impl<2048, 8, float>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_k6144(
    const device bfloat16_t* x      [[buffer(0)]],
    const device uint* w_q          [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]],
    const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y            [[buffer(4)]],
    constant int* dims              [[buffer(5)]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint tgx                        [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[15 * 4 * 32];
    df2_mma_bn32_impl<6144, 16, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_k10240(
    const device bfloat16_t* x      [[buffer(0)]],
    const device uint* w_q          [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]],
    const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y            [[buffer(4)]],
    constant int* dims              [[buffer(5)]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint tgx                        [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[15 * 4 * 32];
    df2_mma_bn32_impl<10240, 16, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

// ============================================================
// 2b. Vectorized 8-bit Affine MMA QMM + SwiGLU (GS=64, M <= 8, Qwen4 DFlash2)
// ============================================================
#define DF2_MMA_STEP_Q8(ACC, WLO, WHI, SC, BS, XA0, XA1, XB0, XB1) do { \
    _Pragma("unroll") \
    for (int g = 0; g < 4; ++g) { \
        const uint ql = WLO[g]; \
        const uint qh = WHI[g]; \
        _Pragma("unroll") \
        for (int i = 0; i < 4; ++i) { \
            const int f = g * 4 + i; \
            const float vx = float((ql >> (8 * i)) & 0xFFu); \
            const float vy = float((qh >> (8 * i)) & 0xFFu); \
            simdgroup_matrix<float, 8, 8> ma, mb; \
            ma.thread_elements()[0] = fma(vx, SC, BS); \
            ma.thread_elements()[1] = fma(vy, SC, BS); \
            mb.thread_elements()[0] = float((f < 8) ? XA0[f & 7] : XB0[f & 7]); \
            mb.thread_elements()[1] = float((f < 8) ? XA1[f & 7] : XB1[f & 7]); \
            simdgroup_multiply_accumulate(ACC, ma, mb, ACC); \
        } \
    } \
} while (0)

template <int K, int WK, typename OutT>
inline void df2_mma_bn32_q8_impl(
    const device bfloat16_t* x,
    const device uint* w_q,
    const device bfloat16_t* scales,
    const device bfloat16_t* biases,
    device OutT* y,
    threadgroup float2* part,
    int M, int out_stride, int n_off, int out_off,
    uint sgid, uint lane, uint tgx
) {
    constexpr int BK = 128, GS = 64, TN = 4, BN = 32;
    constexpr long ROW_BYTES = long(K);
    constexpr int GROUPS = K / GS;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long w_col = long(n_off) + long(tgx) * BN;
    const long y_col = long(out_off) + long(tgx) * BN;
    const bool r0 = int(fn_) < M;
    const bool r1 = int(fn_) + 1 < M;
    const device uchar* wl = (const device uchar*)w_q + (w_col + long(fm)) * ROW_BYTES + 16 * fn_;
    const device bfloat16_t* x0 = x + min(int(fn_), M - 1) * K + 16 * fm;
    const device bfloat16_t* x1 = x + min(int(fn_) + 1, M - 1) * K + 16 * fm;

    simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc2 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc3 = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (w_col + long(fm)) * GROUPS + g_off;

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<bfloat16_t, 8> xa0 = *((const device vec<bfloat16_t, 8>*)(x0 + k));
        const vec<bfloat16_t, 8> xb0 = *((const device vec<bfloat16_t, 8>*)(x0 + k + 8));
        const vec<bfloat16_t, 8> xa1 = *((const device vec<bfloat16_t, 8>*)(x1 + k));
        const vec<bfloat16_t, 8> xb1 = *((const device vec<bfloat16_t, 8>*)(x1 + k + 8));
        const int kg = k / GS;
        const uint4 w0l = *((const device uint4*)(wl + 0 * ROW_BYTES + k));
        const uint4 w0h = *((const device uint4*)(wl + 0 * ROW_BYTES + k + 16));
        const uint4 w1l = *((const device uint4*)(wl + 8 * ROW_BYTES + k));
        const uint4 w1h = *((const device uint4*)(wl + 8 * ROW_BYTES + k + 16));
        const uint4 w2l = *((const device uint4*)(wl + 16 * ROW_BYTES + k));
        const uint4 w2h = *((const device uint4*)(wl + 16 * ROW_BYTES + k + 16));
        const uint4 w3l = *((const device uint4*)(wl + 24 * ROW_BYTES + k));
        const uint4 w3h = *((const device uint4*)(wl + 24 * ROW_BYTES + k + 16));
        const float sc0 = float(scales[sb_base + 0 * GROUPS + kg]);
        const float bs0 = float(biases[sb_base + 0 * GROUPS + kg]);
        const float sc1 = float(scales[sb_base + 8 * GROUPS + kg]);
        const float bs1 = float(biases[sb_base + 8 * GROUPS + kg]);
        const float sc2 = float(scales[sb_base + 16 * GROUPS + kg]);
        const float bs2 = float(biases[sb_base + 16 * GROUPS + kg]);
        const float sc3 = float(scales[sb_base + 24 * GROUPS + kg]);
        const float bs3 = float(biases[sb_base + 24 * GROUPS + kg]);
        DF2_MMA_STEP_Q8(acc0, w0l, w0h, sc0, bs0, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP_Q8(acc1, w1l, w1h, sc1, bs1, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP_Q8(acc2, w2l, w2h, sc2, bs2, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP_Q8(acc3, w3l, w3h, sc3, bs3, xa0, xa1, xb0, xb1);
    }
    if (sgid > 0) {
        part[((int(sgid) - 1) * TN + 0) * 32 + int(lane)] = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 1) * 32 + int(lane)] = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 2) * 32 + int(lane)] = float2(acc2.thread_elements()[0], acc2.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 3) * 32 + int(lane)] = float2(acc3.thread_elements()[0], acc3.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float2 t0 = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        float2 t1 = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
        float2 t2 = float2(acc2.thread_elements()[0], acc2.thread_elements()[1]);
        float2 t3 = float2(acc3.thread_elements()[0], acc3.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            t0 += part[(wk * TN + 0) * 32 + int(lane)];
            t1 += part[(wk * TN + 1) * 32 + int(lane)];
            t2 += part[(wk * TN + 2) * 32 + int(lane)];
            t3 += part[(wk * TN + 3) * 32 + int(lane)];
        }
        if (r0) {
            y[long(fn_) * long(out_stride) + y_col +  0 + long(fm)] = OutT(t0.x);
            y[long(fn_) * long(out_stride) + y_col +  8 + long(fm)] = OutT(t1.x);
            y[long(fn_) * long(out_stride) + y_col + 16 + long(fm)] = OutT(t2.x);
            y[long(fn_) * long(out_stride) + y_col + 24 + long(fm)] = OutT(t3.x);
        }
        if (r1) {
            y[(long(fn_) + 1) * long(out_stride) + y_col +  0 + long(fm)] = OutT(t0.y);
            y[(long(fn_) + 1) * long(out_stride) + y_col +  8 + long(fm)] = OutT(t1.y);
            y[(long(fn_) + 1) * long(out_stride) + y_col + 16 + long(fm)] = OutT(t2.y);
            y[(long(fn_) + 1) * long(out_stride) + y_col + 24 + long(fm)] = OutT(t3.y);
        }
    }
}

kernel void df2_qmm_q8_k2048(
    const device bfloat16_t* x [[buffer(0)]], const device uint* w_q [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]], const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y [[buffer(4)]], constant int* dims [[buffer(5)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[7 * 4 * 32];
    df2_mma_bn32_q8_impl<2048, 8, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_q8_k2048_f32(
    const device bfloat16_t* x [[buffer(0)]], const device uint* w_q [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]], const device bfloat16_t* biases [[buffer(3)]],
    device float* y [[buffer(4)]], constant int* dims [[buffer(5)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[7 * 4 * 32];
    df2_mma_bn32_q8_impl<2048, 8, float>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_q8_k6144(
    const device bfloat16_t* x [[buffer(0)]], const device uint* w_q [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]], const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y [[buffer(4)]], constant int* dims [[buffer(5)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[15 * 4 * 32];
    df2_mma_bn32_q8_impl<6144, 16, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_q8_k10240(
    const device bfloat16_t* x [[buffer(0)]], const device uint* w_q [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]], const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y [[buffer(4)]], constant int* dims [[buffer(5)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[15 * 4 * 32];
    df2_mma_bn32_q8_impl<10240, 16, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_swiglu_q8_k2048(
    const device bfloat16_t* x      [[buffer(0)]],
    const device uint* gw_q         [[buffer(1)]],
    const device bfloat16_t* gs     [[buffer(2)]],
    const device bfloat16_t* gb     [[buffer(3)]],
    const device uint* uw_q         [[buffer(4)]],
    const device bfloat16_t* us     [[buffer(5)]],
    const device bfloat16_t* ub     [[buffer(6)]],
    device bfloat16_t* y            [[buffer(7)]],
    constant int* dims              [[buffer(8)]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint tgx                        [[threadgroup_position_in_grid]]
) {
    constexpr int K = 2048, WK = 4, BK = 128, GS = 64, TN = 2, BN = 16;
    constexpr long ROW_BYTES = long(K);
    constexpr int GROUPS = K / GS;
    const int M = dims[0], N = dims[1];
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long y_col = long(tgx) * BN;
    const bool r0 = int(fn_) < M;
    const bool r1 = int(fn_) + 1 < M;
    const device uchar* gwl = (const device uchar*)gw_q + (y_col + long(fm)) * ROW_BYTES + 16 * fn_;
    const device uchar* uwl = (const device uchar*)uw_q + (y_col + long(fm)) * ROW_BYTES + 16 * fn_;
    const device bfloat16_t* x0 = x + min(int(fn_), M - 1) * K + 16 * fm;
    const device bfloat16_t* x1 = x + min(int(fn_) + 1, M - 1) * K + 16 * fm;

    simdgroup_matrix<float, 8, 8> gacc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> gacc1 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> uacc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> uacc1 = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (y_col + long(fm)) * GROUPS + g_off;

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<bfloat16_t, 8> xa0 = *((const device vec<bfloat16_t, 8>*)(x0 + k));
        const vec<bfloat16_t, 8> xb0 = *((const device vec<bfloat16_t, 8>*)(x0 + k + 8));
        const vec<bfloat16_t, 8> xa1 = *((const device vec<bfloat16_t, 8>*)(x1 + k));
        const vec<bfloat16_t, 8> xb1 = *((const device vec<bfloat16_t, 8>*)(x1 + k + 8));
        const int kg = k / GS;
        const uint4 gw0l = *((const device uint4*)(gwl + 0 * ROW_BYTES + k));
        const uint4 gw0h = *((const device uint4*)(gwl + 0 * ROW_BYTES + k + 16));
        const uint4 gw1l = *((const device uint4*)(gwl + 8 * ROW_BYTES + k));
        const uint4 gw1h = *((const device uint4*)(gwl + 8 * ROW_BYTES + k + 16));
        const uint4 uw0l = *((const device uint4*)(uwl + 0 * ROW_BYTES + k));
        const uint4 uw0h = *((const device uint4*)(uwl + 0 * ROW_BYTES + k + 16));
        const uint4 uw1l = *((const device uint4*)(uwl + 8 * ROW_BYTES + k));
        const uint4 uw1h = *((const device uint4*)(uwl + 8 * ROW_BYTES + k + 16));
        const float gsc0 = float(gs[sb_base + 0 * GROUPS + kg]);
        const float gbs0 = float(gb[sb_base + 0 * GROUPS + kg]);
        const float gsc1 = float(gs[sb_base + 8 * GROUPS + kg]);
        const float gbs1 = float(gb[sb_base + 8 * GROUPS + kg]);
        const float usc0 = float(us[sb_base + 0 * GROUPS + kg]);
        const float ubs0 = float(ub[sb_base + 0 * GROUPS + kg]);
        const float usc1 = float(us[sb_base + 8 * GROUPS + kg]);
        const float ubs1 = float(ub[sb_base + 8 * GROUPS + kg]);
        DF2_MMA_STEP_Q8(gacc0, gw0l, gw0h, gsc0, gbs0, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP_Q8(gacc1, gw1l, gw1h, gsc1, gbs1, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP_Q8(uacc0, uw0l, uw0h, usc0, ubs0, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP_Q8(uacc1, uw1l, uw1h, usc1, ubs1, xa0, xa1, xb0, xb1);
    }
    threadgroup float2 gpart[3 * 2 * 32];
    threadgroup float2 upart[3 * 2 * 32];
    if (sgid > 0) {
        gpart[((int(sgid) - 1) * TN + 0) * 32 + int(lane)] = float2(gacc0.thread_elements()[0], gacc0.thread_elements()[1]);
        gpart[((int(sgid) - 1) * TN + 1) * 32 + int(lane)] = float2(gacc1.thread_elements()[0], gacc1.thread_elements()[1]);
        upart[((int(sgid) - 1) * TN + 0) * 32 + int(lane)] = float2(uacc0.thread_elements()[0], uacc0.thread_elements()[1]);
        upart[((int(sgid) - 1) * TN + 1) * 32 + int(lane)] = float2(uacc1.thread_elements()[0], uacc1.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float2 gt0 = float2(gacc0.thread_elements()[0], gacc0.thread_elements()[1]);
        float2 gt1 = float2(gacc1.thread_elements()[0], gacc1.thread_elements()[1]);
        float2 ut0 = float2(uacc0.thread_elements()[0], uacc0.thread_elements()[1]);
        float2 ut1 = float2(uacc1.thread_elements()[0], uacc1.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            gt0 += gpart[(wk * TN + 0) * 32 + int(lane)];
            gt1 += gpart[(wk * TN + 1) * 32 + int(lane)];
            ut0 += upart[(wk * TN + 0) * 32 + int(lane)];
            ut1 += upart[(wk * TN + 1) * 32 + int(lane)];
        }
        float2 o0 = (gt0 / (1.0f + exp(-gt0))) * ut0;
        float2 o1 = (gt1 / (1.0f + exp(-gt1))) * ut1;
        if (r0) { y[long(fn_) * N + y_col + 0 + long(fm)] = bfloat16_t(o0.x); y[long(fn_) * N + y_col + 8 + long(fm)] = bfloat16_t(o1.x); }
        if (r1) { y[(long(fn_) + 1) * N + y_col + 0 + long(fm)] = bfloat16_t(o0.y); y[(long(fn_) + 1) * N + y_col + 8 + long(fm)] = bfloat16_t(o1.y); }
    }
}

// BN=16, WK=16 for o_proj (K=4096, N=5120)
kernel void df2_qmm_k4096(
    const device bfloat16_t* x      [[buffer(0)]],
    const device uint* w_q          [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]],
    const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y            [[buffer(4)]],
    constant int* dims              [[buffer(5)]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint tgx                        [[threadgroup_position_in_grid]]
) {
    constexpr int K = 4096, WK = 16, BK = 128, GS = 64, TN = 2, BN = 16;
    constexpr long ROW_BYTES = long(K) / 2;
    constexpr int GROUPS = K / GS;
    const int M = dims[0], N = dims[1];
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long y_col = long(tgx) * BN;
    const bool r0 = int(fn_) < M;
    const bool r1 = int(fn_) + 1 < M;
    const device uchar* wl = (const device uchar*)w_q + (y_col + long(fm)) * ROW_BYTES + 8 * fn_;
    const device bfloat16_t* x0 = x + min(int(fn_), M - 1) * K + 16 * fm;
    const device bfloat16_t* x1 = x + min(int(fn_) + 1, M - 1) * K + 16 * fm;

    simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (y_col + long(fm)) * GROUPS + g_off;

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<bfloat16_t, 8> xa0 = *((const device vec<bfloat16_t, 8>*)(x0 + k));
        const vec<bfloat16_t, 8> xb0 = *((const device vec<bfloat16_t, 8>*)(x0 + k + 8));
        const vec<bfloat16_t, 8> xa1 = *((const device vec<bfloat16_t, 8>*)(x1 + k));
        const vec<bfloat16_t, 8> xb1 = *((const device vec<bfloat16_t, 8>*)(x1 + k + 8));
        const int kg = k / GS;
        const uint4 wq0 = *((const device uint4*)(wl + 0 * ROW_BYTES + k / 2));
        const uint4 wq1 = *((const device uint4*)(wl + 8 * ROW_BYTES + k / 2));
        const float sc0 = float(scales[sb_base + 0 * GROUPS + kg]);
        const float bs0 = float(biases[sb_base + 0 * GROUPS + kg]);
        const float sc1 = float(scales[sb_base + 8 * GROUPS + kg]);
        const float bs1 = float(biases[sb_base + 8 * GROUPS + kg]);
        DF2_MMA_STEP(acc0, wq0, sc0, bs0, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP(acc1, wq1, sc1, bs1, xa0, xa1, xb0, xb1);
    }
    threadgroup float2 part[15 * 2 * 32];
    if (sgid > 0) {
        part[((int(sgid) - 1) * TN + 0) * 32 + int(lane)] = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 1) * 32 + int(lane)] = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float2 t0 = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        float2 t1 = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            t0 += part[(wk * TN + 0) * 32 + int(lane)];
            t1 += part[(wk * TN + 1) * 32 + int(lane)];
        }
        if (r0) { y[long(fn_) * N + y_col + 0 + long(fm)] = bfloat16_t(t0.x); y[long(fn_) * N + y_col + 8 + long(fm)] = bfloat16_t(t1.x); }
        if (r1) { y[(long(fn_) + 1) * N + y_col + 0 + long(fm)] = bfloat16_t(t0.y); y[(long(fn_) + 1) * N + y_col + 8 + long(fm)] = bfloat16_t(t1.y); }
    }
}

// Fused SwiGLU: silu(x @ gate^T) * (x @ up^T), BN=16, WK=8, K=5120
kernel void df2_swiglu_k5120(
    const device bfloat16_t* x      [[buffer(0)]],
    const device uint* gw_q         [[buffer(1)]],
    const device bfloat16_t* gs     [[buffer(2)]],
    const device bfloat16_t* gb     [[buffer(3)]],
    const device uint* uw_q         [[buffer(4)]],
    const device bfloat16_t* us     [[buffer(5)]],
    const device bfloat16_t* ub     [[buffer(6)]],
    device bfloat16_t* y            [[buffer(7)]],
    constant int* dims              [[buffer(8)]], // [M, N]
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint tgx                        [[threadgroup_position_in_grid]]
) {
    constexpr int K = 5120, WK = 8, BK = 128, GS = 64, TN = 2, BN = 16;
    constexpr long ROW_BYTES = long(K) / 2;
    constexpr int GROUPS = K / GS;
    const int M = dims[0], N = dims[1];
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long y_col = long(tgx) * BN;
    const bool r0 = int(fn_) < M;
    const bool r1 = int(fn_) + 1 < M;
    const device uchar* gwl = (const device uchar*)gw_q + (y_col + long(fm)) * ROW_BYTES + 8 * fn_;
    const device uchar* uwl = (const device uchar*)uw_q + (y_col + long(fm)) * ROW_BYTES + 8 * fn_;
    const device bfloat16_t* x0 = x + min(int(fn_), M - 1) * K + 16 * fm;
    const device bfloat16_t* x1 = x + min(int(fn_) + 1, M - 1) * K + 16 * fm;

    simdgroup_matrix<float, 8, 8> gacc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> gacc1 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> uacc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> uacc1 = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (y_col + long(fm)) * GROUPS + g_off;

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<bfloat16_t, 8> xa0 = *((const device vec<bfloat16_t, 8>*)(x0 + k));
        const vec<bfloat16_t, 8> xb0 = *((const device vec<bfloat16_t, 8>*)(x0 + k + 8));
        const vec<bfloat16_t, 8> xa1 = *((const device vec<bfloat16_t, 8>*)(x1 + k));
        const vec<bfloat16_t, 8> xb1 = *((const device vec<bfloat16_t, 8>*)(x1 + k + 8));
        const int kg = k / GS;
        const uint4 gwq0 = *((const device uint4*)(gwl + 0 * ROW_BYTES + k / 2));
        const uint4 gwq1 = *((const device uint4*)(gwl + 8 * ROW_BYTES + k / 2));
        const uint4 uwq0 = *((const device uint4*)(uwl + 0 * ROW_BYTES + k / 2));
        const uint4 uwq1 = *((const device uint4*)(uwl + 8 * ROW_BYTES + k / 2));
        const float gsc0 = float(gs[sb_base + 0 * GROUPS + kg]);
        const float gbs0 = float(gb[sb_base + 0 * GROUPS + kg]);
        const float gsc1 = float(gs[sb_base + 8 * GROUPS + kg]);
        const float gbs1 = float(gb[sb_base + 8 * GROUPS + kg]);
        const float usc0 = float(us[sb_base + 0 * GROUPS + kg]);
        const float ubs0 = float(ub[sb_base + 0 * GROUPS + kg]);
        const float usc1 = float(us[sb_base + 8 * GROUPS + kg]);
        const float ubs1 = float(ub[sb_base + 8 * GROUPS + kg]);
        DF2_MMA_STEP(gacc0, gwq0, gsc0, gbs0, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP(gacc1, gwq1, gsc1, gbs1, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP(uacc0, uwq0, usc0, ubs0, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP(uacc1, uwq1, usc1, ubs1, xa0, xa1, xb0, xb1);
    }
    threadgroup float2 gpart[7 * 2 * 32];
    threadgroup float2 upart[7 * 2 * 32];
    if (sgid > 0) {
        gpart[((int(sgid) - 1) * TN + 0) * 32 + int(lane)] = float2(gacc0.thread_elements()[0], gacc0.thread_elements()[1]);
        gpart[((int(sgid) - 1) * TN + 1) * 32 + int(lane)] = float2(gacc1.thread_elements()[0], gacc1.thread_elements()[1]);
        upart[((int(sgid) - 1) * TN + 0) * 32 + int(lane)] = float2(uacc0.thread_elements()[0], uacc0.thread_elements()[1]);
        upart[((int(sgid) - 1) * TN + 1) * 32 + int(lane)] = float2(uacc1.thread_elements()[0], uacc1.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float2 gt0 = float2(gacc0.thread_elements()[0], gacc0.thread_elements()[1]);
        float2 gt1 = float2(gacc1.thread_elements()[0], gacc1.thread_elements()[1]);
        float2 ut0 = float2(uacc0.thread_elements()[0], uacc0.thread_elements()[1]);
        float2 ut1 = float2(uacc1.thread_elements()[0], uacc1.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            gt0 += gpart[(wk * TN + 0) * 32 + int(lane)];
            gt1 += gpart[(wk * TN + 1) * 32 + int(lane)];
            ut0 += upart[(wk * TN + 0) * 32 + int(lane)];
            ut1 += upart[(wk * TN + 1) * 32 + int(lane)];
        }
        float2 o0 = (gt0 / (1.0f + exp(-gt0))) * ut0;
        float2 o1 = (gt1 / (1.0f + exp(-gt1))) * ut1;
        if (r0) { y[long(fn_) * N + y_col + 0 + long(fm)] = bfloat16_t(o0.x); y[long(fn_) * N + y_col + 8 + long(fm)] = bfloat16_t(o1.x); }
        if (r1) { y[(long(fn_) + 1) * N + y_col + 0 + long(fm)] = bfloat16_t(o0.y); y[(long(fn_) + 1) * N + y_col + 8 + long(fm)] = bfloat16_t(o1.y); }
    }
}

// Fused SwiGLU: silu(x @ gate^T) * (x @ up^T), BN=16, WK=4, K=2048 (Qwen4 DFlash2)
kernel void df2_swiglu_k2048(
    const device bfloat16_t* x      [[buffer(0)]],
    const device uint* gw_q         [[buffer(1)]],
    const device bfloat16_t* gs     [[buffer(2)]],
    const device bfloat16_t* gb     [[buffer(3)]],
    const device uint* uw_q         [[buffer(4)]],
    const device bfloat16_t* us     [[buffer(5)]],
    const device bfloat16_t* ub     [[buffer(6)]],
    device bfloat16_t* y            [[buffer(7)]],
    constant int* dims              [[buffer(8)]], // [M, N]
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint tgx                        [[threadgroup_position_in_grid]]
) {
    constexpr int K = 2048, WK = 4, BK = 128, GS = 64, TN = 2, BN = 16;
    constexpr long ROW_BYTES = long(K) / 2;
    constexpr int GROUPS = K / GS;
    const int M = dims[0], N = dims[1];
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long y_col = long(tgx) * BN;
    const bool r0 = int(fn_) < M;
    const bool r1 = int(fn_) + 1 < M;
    const device uchar* gwl = (const device uchar*)gw_q + (y_col + long(fm)) * ROW_BYTES + 8 * fn_;
    const device uchar* uwl = (const device uchar*)uw_q + (y_col + long(fm)) * ROW_BYTES + 8 * fn_;
    const device bfloat16_t* x0 = x + min(int(fn_), M - 1) * K + 16 * fm;
    const device bfloat16_t* x1 = x + min(int(fn_) + 1, M - 1) * K + 16 * fm;

    simdgroup_matrix<float, 8, 8> gacc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> gacc1 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> uacc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> uacc1 = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (y_col + long(fm)) * GROUPS + g_off;

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<bfloat16_t, 8> xa0 = *((const device vec<bfloat16_t, 8>*)(x0 + k));
        const vec<bfloat16_t, 8> xb0 = *((const device vec<bfloat16_t, 8>*)(x0 + k + 8));
        const vec<bfloat16_t, 8> xa1 = *((const device vec<bfloat16_t, 8>*)(x1 + k));
        const vec<bfloat16_t, 8> xb1 = *((const device vec<bfloat16_t, 8>*)(x1 + k + 8));
        const int kg = k / GS;
        const uint4 gwq0 = *((const device uint4*)(gwl + 0 * ROW_BYTES + k / 2));
        const uint4 gwq1 = *((const device uint4*)(gwl + 8 * ROW_BYTES + k / 2));
        const uint4 uwq0 = *((const device uint4*)(uwl + 0 * ROW_BYTES + k / 2));
        const uint4 uwq1 = *((const device uint4*)(uwl + 8 * ROW_BYTES + k / 2));
        const float gsc0 = float(gs[sb_base + 0 * GROUPS + kg]);
        const float gbs0 = float(gb[sb_base + 0 * GROUPS + kg]);
        const float gsc1 = float(gs[sb_base + 8 * GROUPS + kg]);
        const float gbs1 = float(gb[sb_base + 8 * GROUPS + kg]);
        const float usc0 = float(us[sb_base + 0 * GROUPS + kg]);
        const float ubs0 = float(ub[sb_base + 0 * GROUPS + kg]);
        const float usc1 = float(us[sb_base + 8 * GROUPS + kg]);
        const float ubs1 = float(ub[sb_base + 8 * GROUPS + kg]);
        DF2_MMA_STEP(gacc0, gwq0, gsc0, gbs0, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP(gacc1, gwq1, gsc1, gbs1, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP(uacc0, uwq0, usc0, ubs0, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP(uacc1, uwq1, usc1, ubs1, xa0, xa1, xb0, xb1);
    }
    threadgroup float2 gpart[3 * 2 * 32];
    threadgroup float2 upart[3 * 2 * 32];
    if (sgid > 0) {
        gpart[((int(sgid) - 1) * TN + 0) * 32 + int(lane)] = float2(gacc0.thread_elements()[0], gacc0.thread_elements()[1]);
        gpart[((int(sgid) - 1) * TN + 1) * 32 + int(lane)] = float2(gacc1.thread_elements()[0], gacc1.thread_elements()[1]);
        upart[((int(sgid) - 1) * TN + 0) * 32 + int(lane)] = float2(uacc0.thread_elements()[0], uacc0.thread_elements()[1]);
        upart[((int(sgid) - 1) * TN + 1) * 32 + int(lane)] = float2(uacc1.thread_elements()[0], uacc1.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float2 gt0 = float2(gacc0.thread_elements()[0], gacc0.thread_elements()[1]);
        float2 gt1 = float2(gacc1.thread_elements()[0], gacc1.thread_elements()[1]);
        float2 ut0 = float2(uacc0.thread_elements()[0], uacc0.thread_elements()[1]);
        float2 ut1 = float2(uacc1.thread_elements()[0], uacc1.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            gt0 += gpart[(wk * TN + 0) * 32 + int(lane)];
            gt1 += gpart[(wk * TN + 1) * 32 + int(lane)];
            ut0 += upart[(wk * TN + 0) * 32 + int(lane)];
            ut1 += upart[(wk * TN + 1) * 32 + int(lane)];
        }
        float2 o0 = (gt0 / (1.0f + exp(-gt0))) * ut0;
        float2 o1 = (gt1 / (1.0f + exp(-gt1))) * ut1;
        if (r0) { y[long(fn_) * N + y_col + 0 + long(fm)] = bfloat16_t(o0.x); y[long(fn_) * N + y_col + 8 + long(fm)] = bfloat16_t(o1.x); }
        if (r1) { y[(long(fn_) + 1) * N + y_col + 0 + long(fm)] = bfloat16_t(o0.y); y[(long(fn_) + 1) * N + y_col + 8 + long(fm)] = bfloat16_t(o1.y); }
    }
}

// ============================================================
// 3. Two-Tap Grouped Dynamic Causal Conv (prepare + finish_add)
// ============================================================
kernel void df2_conv_prepare(
    const device bfloat16_t* x    [[buffer(0)]], // [L, H]
    const device bfloat16_t* dyn  [[buffer(1)]], // [L, 2*KS*G]
    const device bfloat16_t* base [[buffer(2)]], // [2, KS, H]
    device bfloat16_t* out        [[buffer(3)]], // [L, H]
    constant uint* params         [[buffer(4)]], // [L, H, KS, GS, G]
    uint2 gid                     [[thread_position_in_grid]]
) {
    const uint h = gid.x;
    const uint t = gid.y;
    const uint L = params[0];
    const uint H = params[1];
    const uint KS = params[2];
    const uint GS = params[3];
    const uint G = params[4];
    if (h >= H || t >= L) return;
    const uint g = h / GS;
    const uint dyn_base = t * (2u * KS * G); // SET_IDX = 0
    float acc = 0.0f;
    for (uint o = 0; o < KS; ++o) {
        if (t >= o) {
            bfloat16_t bv = base[o * H + h];
            bfloat16_t dv = dyn[dyn_base + o * G + g];
            bfloat16_t xv = x[(t - o) * H + h];
            bfloat16_t kv = bfloat16_t(float(bv) + float(dv));
            acc += float(bfloat16_t(float(kv) * float(xv)));
        }
    }
    out[t * H + h] = bfloat16_t(acc);
}

kernel void df2_conv_finish_add(
    const device bfloat16_t* x    [[buffer(0)]], // [L, H]
    const device bfloat16_t* dyn  [[buffer(1)]], // [L, 2*KS*G]
    const device bfloat16_t* base [[buffer(2)]], // [2, KS, H]
    device bfloat16_t* res        [[buffer(3)]], // [L, H] in-place residual add
    constant uint* params         [[buffer(4)]], // [L, H, KS, GS, G]
    uint2 gid                     [[thread_position_in_grid]]
) {
    const uint h = gid.x;
    const uint t = gid.y;
    const uint L = params[0];
    const uint H = params[1];
    const uint KS = params[2];
    const uint GS = params[3];
    const uint G = params[4];
    if (h >= H || t >= L) return;
    const uint g = h / GS;
    const uint dyn_base = t * (2u * KS * G) + KS * G; // SET_IDX = 1
    const uint base_off = KS * H + h;
    float acc = 0.0f;
    for (uint o = 0; o < KS; ++o) {
        if (t >= o) {
            bfloat16_t bv = base[base_off + o * H];
            bfloat16_t dv = dyn[dyn_base + o * G + g];
            bfloat16_t xv = x[(t - o) * H + h];
            bfloat16_t kv = bfloat16_t(float(bv) + float(dv));
            acc += float(bfloat16_t(float(kv) * float(xv)));
        }
    }
    const uint idx = t * H + h;
    res[idx] = bfloat16_t(float(res[idx]) + float(bfloat16_t(acc)));
}

// ============================================================
// 4. Per-Head RMSNorm + Full NeoX RoPE (hd = 128, 128 threads/TG)
// ============================================================
// 4a. Observe-decode fused K norm+RoPE + V scatter directly into circular ring
//     Grid: (nkv=8, k, 1), TG: (128, 1, 1)
kernel void df2_observe_kv_write(
    const device bfloat16_t* kc   [[buffer(0)]], // [k, nkv * 128]
    const device bfloat16_t* vc   [[buffer(1)]], // [k, nkv * 128]
    const device float* k_norm    [[buffer(2)]], // [128]
    device bfloat16_t* ring_k     [[buffer(3)]], // [nkv, capacity, 128]
    device bfloat16_t* ring_v     [[buffer(4)]], // [nkv, capacity, 128]
    constant uint* params         [[buffer(5)]], // [nkv, fed_start_lo, ring_slots, capacity, eps_bits, theta_bits]
    uint d                        [[thread_index_in_threadgroup]],
    uint2 tgid                    [[threadgroup_position_in_grid]]
) {
    const uint h = tgid.x;
    const uint t = tgid.y;
    const uint nkv = params[0];
    const uint fed_start = params[1];
    const uint ring_slots = params[2];
    const uint capacity = params[3];
    const float eps = as_type<float>(params[4]);
    const float theta = as_type<float>(params[5]);

    const uint in_idx = (t * nkv + h) * 128u + d;
    const float kv = float(kc[in_idx]);
    float ss = simd_sum(kv * kv);
    threadgroup float red[4];
    const uint lane = d & 31u;
    const uint sg = d >> 5u;
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_ss = red[0] + red[1] + red[2] + red[3];
    const float inv = rsqrt(total_ss / 128.0f + eps);
    float normed = (kv * inv) * k_norm[d];

    threadgroup float s_norm[128];
    s_norm[d] = normed;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint abs_pos = fed_start + t;
    const uint slot = abs_pos % ring_slots;
    const uint half_d = d & 63u;
    const float inv_freq = pow(theta, -float(2u * half_d) / 128.0f);
    const float ang = float(abs_pos) * inv_freq;
    const float cs = cos(ang);
    const float sn = sin(ang);
    float x0 = s_norm[half_d];
    float x1 = s_norm[half_d + 64u];
    float out_k = (d < 64u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);

    const ulong out_idx = (ulong(h) * ulong(capacity) + ulong(slot)) * 128ul + ulong(d);
    ring_k[out_idx] = bfloat16_t(out_k);
    ring_v[out_idx] = vc[in_idx];
}

// 4b. In-place per-head RMSNorm + NeoX RoPE for block Q ([L, 32, 128]) or K ([L, 8, 128])
//     Grid: (n_heads, L, 1), TG: (128, 1, 1)
kernel void df2_qk_norm_rope(
    device bfloat16_t* buf        [[buffer(0)]], // [L, n_heads * 128]
    const device float* norm_w    [[buffer(1)]], // [128]
    constant uint* params         [[buffer(2)]], // [n_heads, q_off, eps_bits, theta_bits]
    uint d                        [[thread_index_in_threadgroup]],
    uint2 tgid                    [[threadgroup_position_in_grid]]
) {
    const uint h = tgid.x;
    const uint t = tgid.y;
    const uint n_heads = params[0];
    const uint q_off = params[1];
    const float eps = as_type<float>(params[2]);
    const float theta = as_type<float>(params[3]);

    const uint idx = (t * n_heads + h) * 128u + d;
    const float v = float(buf[idx]);
    float ss = simd_sum(v * v);
    threadgroup float red[4];
    const uint lane = d & 31u;
    const uint sg = d >> 5u;
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total_ss = red[0] + red[1] + red[2] + red[3];
    const float inv = rsqrt(total_ss / 128.0f + eps);

    threadgroup float s_norm[128];
    s_norm[d] = (v * inv) * norm_w[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_d = d & 63u;
    const float inv_freq = pow(theta, -float(2u * half_d) / 128.0f);
    const float ang = float(q_off + t) * inv_freq;
    const float cs = cos(ang);
    const float sn = sin(ang);
    const float x0 = s_norm[half_d];
    const float x1 = s_norm[half_d + 64u];
    const float rot = (d < 64u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
    buf[idx] = bfloat16_t(rot);
}

// ============================================================
// 5. Zero-Copy Ring SDPA (GQA-4: 32 Q heads, 8 KV heads, hd=128, non-causal)
//    Hardware simdgroup_matrix BK=32 FlashAttention:
//    Grid: (N_SPLITS, nkv=8, 1), TG: (256, 1, 1) = 4 Q heads x 2 simdgroups (64 dims each)
//    Loads each ring_K/V tile ONCE for all 8 query rows x 4 Q heads (32x reuse!).
// ============================================================
kernel void df2_ring_sdpa_partial(
    const device bfloat16_t* Q       [[buffer(0)]], // [8, 32, 128] (row stride = 4096)
    const device bfloat16_t* ring_K  [[buffer(1)]], // [8, capacity, 128]
    const device bfloat16_t* ring_V  [[buffer(2)]], // [8, capacity, 128]
    const device bfloat16_t* blk_K   [[buffer(3)]], // [8, 8, 128] (row stride = 1024)
    const device bfloat16_t* blk_V   [[buffer(4)]], // [8, 8, 128] (row stride = 1024)
    device float* partial_O          [[buffer(5)]], // [N_SPLITS, 32, 8, 128]
    device float* partial_M          [[buffer(6)]], // [N_SPLITS, 32, 8]
    device float* partial_L          [[buffer(7)]], // [N_SPLITS, 32, 8]
    device bfloat16_t* direct_O      [[buffer(8)]], // [8, 32, 128]
    constant uint* params            [[buffer(9)]], // [L=8, ctx_len, capacity, n_splits, scale_bits]
    uint tid                         [[thread_index_in_threadgroup]], // 0..255
    uint2 tgid                       [[threadgroup_position_in_grid]] // (split, kv_h)
) {
    constexpr int D = 128, BK = 32, SS = 32, PS = 32;
    const int split_id = int(tgid.x);
    const int q_local = int(tid / 64u); // 0..3
    const int ltid = int(tid % 64u);    // 0..63
    const int sg = ltid / 32;           // 0..1 (owns 64 dims of D=128)
    const int lane = ltid % 32;         // 0..31

    const int ctx_len = int(params[1]);
    const int capacity = int(params[2]);
    const int n_splits = int(params[3]);
    const float scale = as_type<float>(params[4]);
    const int nh = int(params[5]);
    const int nkv = int(params[6]);
    const int q_h = int(tgid.y) * 4 + q_local;
    const int kv_h = q_h / (nh / nkv);

    const int per_split = (ctx_len + n_splits - 1) / n_splits;
    const int t_begin = split_id * per_split;
    const int t_end = min(t_begin + per_split, ctx_len);
    const bool do_blk = (split_id == n_splits - 1);

    threadgroup float Sp[4 * 2 * 8 * SS];
    threadgroup bfloat16_t P[4 * 8 * PS];
    threadgroup float st_m[4 * 8], st_l[4 * 8], st_a[4 * 8];

    // Load Q[0..7, q_h, sg*64 .. sg*64+63] into 8 simdgroup_matrices (stride = nh*128)
    const device bfloat16_t* qp = Q + q_h * D + sg * 64;
    simdgroup_matrix<bfloat16_t, 8, 8> qa[8];
    #pragma unroll
    for (int dk = 0; dk < 8; ++dk) simdgroup_load(qa[dk], qp + dk * 8, nh * D);

    const device bfloat16_t* kh = ring_K + ulong(kv_h) * ulong(capacity) * ulong(D) + sg * 64;
    const device bfloat16_t* vh = ring_V + ulong(kv_h) * ulong(capacity) * ulong(D) + sg * 64;

    simdgroup_matrix<float, 8, 8> o[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = simdgroup_matrix<float, 8, 8>(0.0f);
    if (ltid < 8) { st_m[q_local * 8 + ltid] = -INFINITY; st_l[q_local * 8 + ltid] = 0.0f; }
    short qid = short(lane / 4);
    short fm = (qid & 4) + short((lane / 2) % 4);
    const int max_ts = max(0, ctx_len - 8);

    // Phase A: ring_K / ring_V [t_begin .. t_end)
    for (int t0 = t_begin; t0 < t_end; t0 += BK) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int ts = min(t0 + c * 8, max_ts);
            simdgroup_matrix<float, 8, 8> s = simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                simdgroup_matrix<bfloat16_t, 8, 8> kb;
                simdgroup_load(kb, kh + ulong(ts) * ulong(D) + dk * 8, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s, qa[dk], kb, s);
            }
            simdgroup_store(s, Sp + (q_local * 2 + sg) * (8 * SS) + c * 8, SS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            int r = ltid / 8;         // 0..7
            int cp = (ltid % 8) * 4;  // 0,4,8,12,16,20,24,28
            float sv[4];
            float rmax = -INFINITY;
            const int spb = q_local * (2 * 8 * SS) + r * SS;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int col = cp + e;
                int c = col / 8;
                int base = t0 + c * 8;
                int key = min(base, max_ts) + (col - c * 8);
                bool ok = (key >= base && key < t_end);
                float val = Sp[spb + col] + Sp[spb + 8 * SS + col];
                sv[e] = ok ? (val * scale) : -INFINITY;
                rmax = max(rmax, sv[e]);
            }
            for (int off = 1; off < 8; off <<= 1) rmax = max(rmax, simd_shuffle_xor(rmax, ushort(off)));
            float m_old = st_m[q_local * 8 + r];
            float m_new = max(m_old, rmax);
            float rsum = 0.0f;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float p = (m_new == -INFINITY) ? 0.0f : exp(sv[e] - m_new);
                rsum += p;
                P[(q_local * 8 + r) * PS + cp + e] = bfloat16_t(p);
            }
            for (int off = 1; off < 8; off <<= 1) rsum += simd_shuffle_xor(rsum, ushort(off));
            if ((ltid % 8) == 0) {
                float alpha = (m_new == -INFINITY) ? 1.0f : exp(m_old - m_new);
                st_a[q_local * 8 + r] = alpha;
                st_l[q_local * 8 + r] = st_l[q_local * 8 + r] * alpha + rsum;
                st_m[q_local * 8 + r] = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float alpha = st_a[q_local * 8 + fm];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            o[j].thread_elements()[0] *= alpha;
            o[j].thread_elements()[1] *= alpha;
        }
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            simdgroup_matrix<bfloat16_t, 8, 8> pa;
            simdgroup_load(pa, P + q_local * (8 * PS) + kt * 8, PS);
            int ts = min(t0 + kt * 8, max_ts);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                simdgroup_matrix<bfloat16_t, 8, 8> vb;
                simdgroup_load(vb, vh + ulong(ts) * ulong(D) + j * 8, D);
                simdgroup_multiply_accumulate(o[j], pa, vb, o[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase B: blk_K / blk_V [0..8) (only on last split, 1 single 8x8 tile!)
    if (do_blk) {
        const device bfloat16_t* bkh = blk_K + kv_h * D + sg * 64;
        const device bfloat16_t* bvh = blk_V + kv_h * D + sg * 64;
        simdgroup_matrix<float, 8, 8> s = simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            simdgroup_matrix<bfloat16_t, 8, 8> kb;
            simdgroup_load(kb, bkh + dk * 8, nkv * D, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s, qa[dk], kb, s);
        }
        simdgroup_store(s, Sp + (q_local * 2 + sg) * (8 * SS), SS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            int r = ltid / 8;
            int cp = (ltid % 8) * 4;
            float sv[4];
            float rmax = -INFINITY;
            const int spb = q_local * (2 * 8 * SS) + r * SS;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int col = cp + e;
                bool ok = (col < 8);
                float val = ok ? (Sp[spb + col] + Sp[spb + 8 * SS + col]) : 0.0f;
                sv[e] = ok ? (val * scale) : -INFINITY;
                rmax = max(rmax, sv[e]);
            }
            for (int off = 1; off < 8; off <<= 1) rmax = max(rmax, simd_shuffle_xor(rmax, ushort(off)));
            float m_old = st_m[q_local * 8 + r];
            float m_new = max(m_old, rmax);
            float rsum = 0.0f;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float p = (m_new == -INFINITY) ? 0.0f : exp(sv[e] - m_new);
                rsum += p;
                P[(q_local * 8 + r) * PS + cp + e] = bfloat16_t(p);
            }
            for (int off = 1; off < 8; off <<= 1) rsum += simd_shuffle_xor(rsum, ushort(off));
            if ((ltid % 8) == 0) {
                float alpha = (m_new == -INFINITY) ? 1.0f : exp(m_old - m_new);
                st_a[q_local * 8 + r] = alpha;
                st_l[q_local * 8 + r] = st_l[q_local * 8 + r] * alpha + rsum;
                st_m[q_local * 8 + r] = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float alpha = st_a[q_local * 8 + fm];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            o[j].thread_elements()[0] *= alpha;
            o[j].thread_elements()[1] *= alpha;
        }
        simdgroup_matrix<bfloat16_t, 8, 8> pa;
        simdgroup_load(pa, P + q_local * (8 * PS), PS);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            simdgroup_matrix<bfloat16_t, 8, 8> vb;
            simdgroup_load(vb, bvh + j * 8, nkv * D);
            simdgroup_multiply_accumulate(o[j], pa, vb, o[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (n_splits == 1) {
        float inv_l = 1.0f / max(st_l[q_local * 8 + fm], 1e-20f);
        device float* tmp_o = partial_O + ulong(q_h) * 8ul * ulong(D) + sg * 64;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            o[j].thread_elements()[0] *= inv_l;
            o[j].thread_elements()[1] *= inv_l;
            simdgroup_store(o[j], tmp_o + j * 8, D);
        }
        threadgroup_barrier(mem_flags::mem_device);
        // Copy [8, 128] f32 -> direct_O[r, q_h, d] bf16
        for (int idx = ltid; idx < 8 * D; idx += 64) {
            int r = idx / D;
            int d = idx % D;
            direct_O[(ulong(r) * ulong(nh) + ulong(q_h)) * ulong(D) + ulong(d)] = bfloat16_t(partial_O[(ulong(q_h) * 8ul + ulong(r)) * ulong(D) + ulong(d)]);
        }
    } else {
        device float* ob = partial_O + ulong(split_id * nh + q_h) * 8ul * ulong(D) + sg * 64;
        #pragma unroll
        for (int j = 0; j < 8; ++j) simdgroup_store(o[j], ob + j * 8, D);
        if (ltid < 8) {
            const ulong ml_idx = ulong(split_id * nh + q_h) * 8ul + ulong(ltid);
            partial_M[ml_idx] = st_m[q_local * 8 + ltid];
            partial_L[ml_idx] = st_l[q_local * 8 + ltid];
        }
    }
}

// Reduce splits into direct_O [8, nh, 128]
// Grid: (nh, 8, 1), TG: (128, 1, 1)
kernel void df2_ring_sdpa_reduce(
    const device float* partial_O    [[buffer(0)]], // [N_SPLITS, nh, 8, 128]
    const device float* partial_M    [[buffer(1)]], // [N_SPLITS, nh, 8]
    const device float* partial_L    [[buffer(2)]], // [N_SPLITS, nh, 8]
    device bfloat16_t* direct_O      [[buffer(3)]], // [8, nh, 128]
    constant uint* params            [[buffer(4)]], // [n_splits, nh]
    uint d                           [[thread_index_in_threadgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    const uint q_h = tgid.x;
    const uint q_row = tgid.y;
    const uint n_splits = params[0];
    const uint nh = params[1];

    float m_max = -INFINITY;
    for (uint s = 0; s < n_splits; ++s) {
        m_max = max(m_max, partial_M[(ulong(s) * ulong(nh) + ulong(q_h)) * 8ul + ulong(q_row)]);
    }
    float l_sum = 0.0f;
    float o_sum = 0.0f;
    for (uint s = 0; s < n_splits; ++s) {
        const ulong ml_idx = (ulong(s) * ulong(nh) + ulong(q_h)) * 8ul + ulong(q_row);
        float ms = partial_M[ml_idx];
        float ls = partial_L[ml_idx];
        if (ls > 0.0f) {
            float w = exp(ms - m_max);
            l_sum += ls * w;
            o_sum += partial_O[ml_idx * 128ul + ulong(d)] * w;
        }
    }
    float res = (l_sum > 0.0f) ? (o_sum / l_sum) : 0.0f;
    direct_O[(ulong(q_row) * ulong(nh) + ulong(q_h)) * 128ul + ulong(d)] = bfloat16_t(res);
}

// ============================================================
// 6. Top-K + Optional Unary Softcap (matches df2_topk_source exactly)
//    Grid: (1, P, 1), TG: (256, 1, 1)
// ============================================================
kernel void df2_topk(
    const device bfloat16_t* logits [[buffer(0)]], // [P, V]
    device int* out_ids             [[buffer(1)]], // [P, K]
    device float* out_vals          [[buffer(2)]], // [P, K]
    constant uint* params           [[buffer(3)]], // [V, K, vsplit, vgap, softcap_bits, softcap_after]
    uint tid                        [[thread_index_in_threadgroup]],
    uint2 tgid                      [[threadgroup_position_in_grid]]
) {
    const uint p = tgid.y;
    const int V = int(params[0]);
    const int K = int(params[1]);
    const int VSPLIT = int(params[2]);
    const int VGAP = int(params[3]);
    const float cap = as_type<float>(params[4]);
    const uint softcap_after = params[5];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;

    float tv[32];
    int ti[32];
    for (int j = 0; j < K; ++j) { tv[j] = -INFINITY; ti[j] = -1; }
    float min_v = -INFINITY;
    int min_i = -1;
    int min_j = 0;
    const ulong row_off = ulong(p) * ulong(V);
    for (int idx = int(tid); idx < V; idx += 256) {
        float v = float(logits[row_off + ulong(idx)]);
        if (v > min_v || (v == min_v && idx > min_i)) {
            tv[min_j] = v;
            ti[min_j] = idx;
            float mv = tv[0];
            int mi = ti[0];
            int mj = 0;
            for (int j = 1; j < K; ++j) {
                if (tv[j] < mv || (tv[j] == mv && ti[j] < mi)) {
                    mv = tv[j]; mi = ti[j]; mj = j;
                }
            }
            min_v = mv; min_i = mi; min_j = mj;
        }
    }
    for (int i = 1; i < K; ++i) {
        float kv = tv[i];
        int ki = ti[i];
        int j = i - 1;
        while (j >= 0 && (tv[j] < kv || (tv[j] == kv && ti[j] < ki))) {
            tv[j + 1] = tv[j];
            ti[j + 1] = ti[j];
            --j;
        }
        tv[j + 1] = kv;
        ti[j + 1] = ki;
    }
    threadgroup float sm_v[8];
    threadgroup int sm_i[8];
    threadgroup int sm_owner[8];
    int ptr = 0;
    for (int r = 0; r < K; ++r) {
        float cv = (ptr < K) ? tv[ptr] : -INFINITY;
        int ci = (ptr < K) ? ti[ptr] : -1;
        int co = int(tid);
        for (uint off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(cv, off);
            int oi = simd_shuffle_down(ci, off);
            int oo = simd_shuffle_down(co, off);
            if (ov > cv || (ov == cv && oi > ci)) { cv = ov; ci = oi; co = oo; }
        }
        if (lane == 0) {
            sm_v[sg] = cv;
            sm_i[sg] = ci;
            sm_owner[sg] = co;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bv = sm_v[0];
        int bi = sm_i[0];
        int bo = sm_owner[0];
        for (int s = 1; s < 8; ++s) {
            if (sm_v[s] > bv || (sm_v[s] == bv && sm_i[s] > bi)) {
                bv = sm_v[s]; bi = sm_i[s]; bo = sm_owner[s];
            }
        }
        if (int(tid) == bo) { ptr += 1; }
        if (tid == 0) {
            int out_id = (VSPLIT > 0 && bi >= VSPLIT) ? (bi + VGAP) : bi;
            float out_v = (cap > 0.0f && softcap_after == 0u) ? (cap * tanh(bv / cap)) : bv;
            out_ids[p * uint(K) + uint(K - 1 - r)] = out_id;
            out_vals[p * uint(K) + uint(K - 1 - r)] = out_v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================
// 7. 2-Stage 16-Shard Parallel Top-K (K <= 16)
// ============================================================
kernel void df2_topk_shard(
    const device bfloat16_t* logits [[buffer(0)]],
    device int* part_ids            [[buffer(1)]],
    device float* part_vals         [[buffer(2)]],
    constant uint* params           [[buffer(3)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint2 tgid                      [[threadgroup_position_in_grid]]
) {
    constexpr uint SHARDS = 16;
    const uint shard = tgid.x;
    const uint p = tgid.y;
    const int V = int(params[0]);
    const int K = int(params[1]);
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;

    const int chunk = (V + int(SHARDS) - 1) / int(SHARDS);
    const int start = int(shard) * chunk;
    const int end = min(start + chunk, V);

    float tv[16];
    int ti[16];
    for (int j = 0; j < K; ++j) { tv[j] = -INFINITY; ti[j] = -1; }
    float min_v = -INFINITY;
    int min_i = -1;
    int min_j = 0;
    const ulong row_off = ulong(p) * ulong(V);
    for (int idx = start + int(tid); idx < end; idx += 256) {
        float v = float(logits[row_off + ulong(idx)]);
        if (v > min_v || (v == min_v && idx > min_i)) {
            tv[min_j] = v;
            ti[min_j] = idx;
            float mv = tv[0];
            int mi = ti[0];
            int mj = 0;
            for (int j = 1; j < K; ++j) {
                if (tv[j] < mv || (tv[j] == mv && ti[j] < mi)) {
                    mv = tv[j]; mi = ti[j]; mj = j;
                }
            }
            min_v = mv; min_i = mi; min_j = mj;
        }
    }
    for (int i = 1; i < K; ++i) {
        float kv = tv[i];
        int ki = ti[i];
        int j = i - 1;
        while (j >= 0 && (tv[j] < kv || (tv[j] == kv && ti[j] < ki))) {
            tv[j + 1] = tv[j];
            ti[j + 1] = ti[j];
            --j;
        }
        tv[j + 1] = kv;
        ti[j + 1] = ki;
    }
    threadgroup float sm_v[8];
    threadgroup int sm_i[8];
    threadgroup int sm_owner[8];
    int ptr = 0;
    const uint out_base = (p * SHARDS + shard) * uint(K);
    for (int r = 0; r < K; ++r) {
        float cv = (ptr < K) ? tv[ptr] : -INFINITY;
        int ci = (ptr < K) ? ti[ptr] : -1;
        int co = int(tid);
        for (uint off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(cv, off);
            int oi = simd_shuffle_down(ci, off);
            int oo = simd_shuffle_down(co, off);
            if (ov > cv || (ov == cv && oi > ci)) { cv = ov; ci = oi; co = oo; }
        }
        if (lane == 0) {
            sm_v[sg] = cv;
            sm_i[sg] = ci;
            sm_owner[sg] = co;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bv = sm_v[0];
        int bi = sm_i[0];
        int bo = sm_owner[0];
        for (int s = 1; s < 8; ++s) {
            if (sm_v[s] > bv || (sm_v[s] == bv && sm_i[s] > bi)) {
                bv = sm_v[s]; bi = sm_i[s]; bo = sm_owner[s];
            }
        }
        if (int(tid) == bo) { ptr += 1; }
        if (tid == 0) {
            part_ids[out_base + uint(r)] = bi;
            part_vals[out_base + uint(r)] = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void df2_topk_merge(
    const device int* part_ids      [[buffer(0)]],
    const device float* part_vals   [[buffer(1)]],
    device int* out_ids             [[buffer(2)]],
    device float* out_vals          [[buffer(3)]],
    constant uint* params           [[buffer(4)]],
    uint lane                       [[thread_index_in_threadgroup]],
    uint2 tgid                      [[threadgroup_position_in_grid]]
) {
    constexpr uint SHARDS = 16;
    const uint p = tgid.y;
    const int K = int(params[1]);
    const int VSPLIT = int(params[2]);
    const int VGAP = int(params[3]);
    const float cap = as_type<float>(params[4]);
    const uint softcap_after = params[5];

    const uint base = (p * SHARDS + lane) * uint(K);
    int ptr = 0;
    for (int r = 0; r < K; ++r) {
        float cv = (lane < SHARDS && ptr < K) ? part_vals[base + uint(ptr)] : -INFINITY;
        int ci = (lane < SHARDS && ptr < K) ? part_ids[base + uint(ptr)] : -1;
        int co = int(lane);
        for (uint off = 8; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(cv, off);
            int oi = simd_shuffle_down(ci, off);
            int oo = simd_shuffle_down(co, off);
            if (ov > cv || (ov == cv && oi > ci)) { cv = ov; ci = oi; co = oo; }
        }
        int winner = simd_broadcast(co, 0);
        if (int(lane) == winner) { ptr += 1; }
        if (lane == 0) {
            int out_id = (VSPLIT > 0 && ci >= VSPLIT) ? (ci + VGAP) : ci;
            float out_v = (cap > 0.0f && softcap_after == 0u) ? (cap * tanh(cv / cap)) : cv;
            out_ids[p * uint(K) + uint(K - 1 - r)] = out_id;
            out_vals[p * uint(K) + uint(K - 1 - r)] = out_v;
        }
    }
}

)MSL";

#endif // DMLX_DFLASH2_NATIVE_KERNELS_H
