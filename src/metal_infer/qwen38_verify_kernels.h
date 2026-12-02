#ifndef DMLX_QWEN38_VERIFY_KERNELS_H
#define DMLX_QWEN38_VERIFY_KERNELS_H

static const char kQwen38VerifyMSL[] = R"MSL(
#include <metal_stdlib>
using namespace metal;
typedef bfloat bfloat16_t;

// ============================================================
// 1. Initial RMSNorm on buf_h (L <= 8, H = 5120, 1024 threads/row)
//    (embed rows are gathered on CPU in ~3 us, avoiding a 2.54 GB MTLBuffer!)
// ============================================================
kernel void q38_embed_rmsnorm(
    const device bfloat16_t* h_in  [[buffer(0)]],
    const device float* w          [[buffer(1)]],
    device bfloat16_t* normed      [[buffer(2)]],
    constant uint* params          [[buffer(3)]], // [H, eps_bits]
    uint t                         [[thread_index_in_threadgroup]],
    uint row                       [[threadgroup_position_in_grid]]
) {
    const uint H = params[0];
    const float eps = as_type<float>(params[1]);
    const device bfloat16_t* hd = h_in + ulong(row) * ulong(H);
    device bfloat16_t* nd = normed + ulong(row) * ulong(H);

    float vals[8];
    float local = 0.0f;
    uint k = 0;
    for (uint idx = t; idx < H; idx += 1024) {
        float v = float(hd[idx]);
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
// 2. Multi-row fused add + RMSNorm (L <= 8, H = 5120, 1024 threads/row)
// ============================================================
kernel void q38_add_rmsnorm(
    device bfloat16_t* h           [[buffer(0)]], // in-place h += branch
    const device bfloat16_t* branch[[buffer(1)]],
    const device float* w          [[buffer(2)]],
    device bfloat16_t* normed      [[buffer(3)]],
    constant uint* params          [[buffer(4)]], // [H, eps_bits]
    uint t                         [[thread_index_in_threadgroup]],
    uint row                       [[threadgroup_position_in_grid]]
) {
    const uint H = params[0];
    const float eps = as_type<float>(params[1]);
    device bfloat16_t* hp = h + ulong(row) * ulong(H);
    const device bfloat16_t* bp = branch + ulong(row) * ulong(H);
    device bfloat16_t* np = normed + ulong(row) * ulong(H);

    float vals[8];
    float local = 0.0f;
    uint k = 0;
    for (uint idx = t; idx < H; idx += 1024) {
        bfloat16_t r = bfloat16_t(float(hp[idx]) + float(bp[idx]));
        hp[idx] = r;
        float v = float(r);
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
        np[idx] = bfloat16_t((vals[k++] * inv) * w[idx]);
    }
}

// Copy h [L, H] into tap_out [L, 5*H] at slot (0..4)
kernel void q38_copy_tap(
    const device bfloat16_t* h   [[buffer(0)]],
    device bfloat16_t* tap       [[buffer(1)]],
    constant uint* params        [[buffer(2)]], // [H, slot]
    uint2 gid                    [[thread_position_in_grid]]
) {
    const uint H = params[0];
    const uint slot = params[1];
    if (gid.x < H) {
        tap[ulong(gid.y) * ulong(5 * H) + ulong(slot * H) + gid.x] = h[ulong(gid.y) * ulong(H) + gid.x];
    }
}

// ============================================================
// 3. Vectorized uint4 (128-bit) MMA QMM kernels (4-bit affine, GS=64, M <= 8)
//    BN=32, WK=8 (256 threads/TG) for all N%32==0 projections (incl. lm_head)
//    BN=16, WK=4 (128 threads/TG) for N=48 (gdn_a/b) and fused SwiGLU (gate+up)
// ============================================================
#define Q38_MMA_STEP(ACC, WQ, SC0, BS0, SC1, BS1, XA0, XA1, XB0, XB1) do { \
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
            ma.thread_elements()[0] = fma(float(hv.x), SC0, BS0); \
            ma.thread_elements()[1] = fma(float(hv.y), SC1, BS1); \
            mb.thread_elements()[0] = float((f < 8) ? XA0[f & 7] : XB0[f & 7]); \
            mb.thread_elements()[1] = float((f < 8) ? XA1[f & 7] : XB1[f & 7]); \
            simdgroup_multiply_accumulate(ACC, ma, mb, ACC); \
        } \
    } \
} while (0)

template <int K, int WK>
inline void q38_mma_bn32_impl(
    const device bfloat16_t* x,
    const device uint* w_q,
    const device bfloat16_t* scales,
    const device bfloat16_t* biases,
    device bfloat16_t* y,
    threadgroup float2* part,
    int M, int N,
    uint sgid, uint lane, uint tgx
) {
    constexpr int BK = 128, GS = 64, TN = 4, BN = 32;
    constexpr long ROW_BYTES = long(K) / 2;
    constexpr int GROUPS = K / GS;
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
    simdgroup_matrix<float, 8, 8> acc2 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc3 = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off0 = int(fn_) / 4;
    const int g_off1 = (int(fn_) + 1) / 4;

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<bfloat16_t, 8> xa0 = *((const device vec<bfloat16_t, 8>*)(x0 + k));
        const vec<bfloat16_t, 8> xb0 = *((const device vec<bfloat16_t, 8>*)(x0 + k + 8));
        const vec<bfloat16_t, 8> xa1 = *((const device vec<bfloat16_t, 8>*)(x1 + k));
        const vec<bfloat16_t, 8> xb1 = *((const device vec<bfloat16_t, 8>*)(x1 + k + 8));
        const int kg = k / GS;
        {
            const uint4 wq0 = *((const device uint4*)(wl + 0 * ROW_BYTES + k / 2));
            const float sc0_0 = float(scales[(y_col + long(fm) + 0) * GROUPS + kg + g_off0]);
            const float bs0_0 = float(biases[(y_col + long(fm) + 0) * GROUPS + kg + g_off0]);
            const float sc0_1 = float(scales[(y_col + long(fm) + 0) * GROUPS + kg + g_off1]);
            const float bs0_1 = float(biases[(y_col + long(fm) + 0) * GROUPS + kg + g_off1]);
            Q38_MMA_STEP(acc0, wq0, sc0_0, bs0_0, sc0_1, bs0_1, xa0, xa1, xb0, xb1);
        }
        {
            const uint4 wq1 = *((const device uint4*)(wl + 8 * ROW_BYTES + k / 2));
            const float sc1_0 = float(scales[(y_col + long(fm) + 8) * GROUPS + kg + g_off0]);
            const float bs1_0 = float(biases[(y_col + long(fm) + 8) * GROUPS + kg + g_off0]);
            const float sc1_1 = float(scales[(y_col + long(fm) + 8) * GROUPS + kg + g_off1]);
            const float bs1_1 = float(biases[(y_col + long(fm) + 8) * GROUPS + kg + g_off1]);
            Q38_MMA_STEP(acc1, wq1, sc1_0, bs1_0, sc1_1, bs1_1, xa0, xa1, xb0, xb1);
        }
        {
            const uint4 wq2 = *((const device uint4*)(wl + 16 * ROW_BYTES + k / 2));
            const float sc2_0 = float(scales[(y_col + long(fm) + 16) * GROUPS + kg + g_off0]);
            const float bs2_0 = float(biases[(y_col + long(fm) + 16) * GROUPS + kg + g_off0]);
            const float sc2_1 = float(scales[(y_col + long(fm) + 16) * GROUPS + kg + g_off1]);
            const float bs2_1 = float(biases[(y_col + long(fm) + 16) * GROUPS + kg + g_off1]);
            Q38_MMA_STEP(acc2, wq2, sc2_0, bs2_0, sc2_1, bs2_1, xa0, xa1, xb0, xb1);
        }
        {
            const uint4 wq3 = *((const device uint4*)(wl + 24 * ROW_BYTES + k / 2));
            const float sc3_0 = float(scales[(y_col + long(fm) + 24) * GROUPS + kg + g_off0]);
            const float bs3_0 = float(biases[(y_col + long(fm) + 24) * GROUPS + kg + g_off0]);
            const float sc3_1 = float(scales[(y_col + long(fm) + 24) * GROUPS + kg + g_off1]);
            const float bs3_1 = float(biases[(y_col + long(fm) + 24) * GROUPS + kg + g_off1]);
            Q38_MMA_STEP(acc3, wq3, sc3_0, bs3_0, sc3_1, bs3_1, xa0, xa1, xb0, xb1);
        }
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
            y[long(fn_) * N + y_col +  0 + long(fm)] = bfloat16_t(t0.x);
            y[long(fn_) * N + y_col +  8 + long(fm)] = bfloat16_t(t1.x);
            y[long(fn_) * N + y_col + 16 + long(fm)] = bfloat16_t(t2.x);
            y[long(fn_) * N + y_col + 24 + long(fm)] = bfloat16_t(t3.x);
        }
        if (r1) {
            y[(long(fn_) + 1) * N + y_col +  0 + long(fm)] = bfloat16_t(t0.y);
            y[(long(fn_) + 1) * N + y_col +  8 + long(fm)] = bfloat16_t(t1.y);
            y[(long(fn_) + 1) * N + y_col + 16 + long(fm)] = bfloat16_t(t2.y);
            y[(long(fn_) + 1) * N + y_col + 24 + long(fm)] = bfloat16_t(t3.y);
        }
    }
}

kernel void q38_qmm_sg8_ct2_k5120(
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
    q38_mma_bn32_impl<5120, 16>(x, w_q, scales, biases, y, part, dims[0], dims[2], sgid, lane, tgx);
}

kernel void q38_qmm_sg8_ct2_k6144(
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
    constexpr int K = 6144, WK = 16, BK = 128, GS = 64, TN = 2, BN = 16;
    constexpr long ROW_BYTES = long(K) / 2;
    constexpr int GROUPS = K / GS;
    const int M = dims[0], N = dims[2];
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
    const int g_off0 = int(fn_) / 4;
    const int g_off1 = (int(fn_) + 1) / 4;

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<bfloat16_t, 8> xa0 = *((const device vec<bfloat16_t, 8>*)(x0 + k));
        const vec<bfloat16_t, 8> xb0 = *((const device vec<bfloat16_t, 8>*)(x0 + k + 8));
        const vec<bfloat16_t, 8> xa1 = *((const device vec<bfloat16_t, 8>*)(x1 + k));
        const vec<bfloat16_t, 8> xb1 = *((const device vec<bfloat16_t, 8>*)(x1 + k + 8));
        const int kg = k / GS;
        const uint4 wq0 = *((const device uint4*)(wl + 0 * ROW_BYTES + k / 2));
        const uint4 wq1 = *((const device uint4*)(wl + 8 * ROW_BYTES + k / 2));
        const float sc0_0 = float(scales[(y_col + long(fm) + 0) * GROUPS + kg + g_off0]);
        const float bs0_0 = float(biases[(y_col + long(fm) + 0) * GROUPS + kg + g_off0]);
        const float sc0_1 = float(scales[(y_col + long(fm) + 0) * GROUPS + kg + g_off1]);
        const float bs0_1 = float(biases[(y_col + long(fm) + 0) * GROUPS + kg + g_off1]);
        const float sc1_0 = float(scales[(y_col + long(fm) + 8) * GROUPS + kg + g_off0]);
        const float bs1_0 = float(biases[(y_col + long(fm) + 8) * GROUPS + kg + g_off0]);
        const float sc1_1 = float(scales[(y_col + long(fm) + 8) * GROUPS + kg + g_off1]);
        const float bs1_1 = float(biases[(y_col + long(fm) + 8) * GROUPS + kg + g_off1]);
        Q38_MMA_STEP(acc0, wq0, sc0_0, bs0_0, sc0_1, bs0_1, xa0, xa1, xb0, xb1);
        Q38_MMA_STEP(acc1, wq1, sc1_0, bs1_0, sc1_1, bs1_1, xa0, xa1, xb0, xb1);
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

kernel void q38_qmm_sg8_ct2_k17408(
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
    q38_mma_bn32_impl<17408, 16>(x, w_q, scales, biases, y, part, dims[0], dims[2], sgid, lane, tgx);
}

// BN=16, WK=4 for N=48 (gdn_a, gdn_b)
kernel void q38_qmm_sg8_ct1(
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
    constexpr int K = 5120, WK = 4, BK = 128, GS = 64, TN = 2, BN = 16;
    constexpr long ROW_BYTES = long(K) / 2;
    constexpr int GROUPS = K / GS;
    const int M = dims[0], N = dims[2];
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
    const int g_off0 = int(fn_) / 4;
    const int g_off1 = (int(fn_) + 1) / 4;

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<bfloat16_t, 8> xa0 = *((const device vec<bfloat16_t, 8>*)(x0 + k));
        const vec<bfloat16_t, 8> xb0 = *((const device vec<bfloat16_t, 8>*)(x0 + k + 8));
        const vec<bfloat16_t, 8> xa1 = *((const device vec<bfloat16_t, 8>*)(x1 + k));
        const vec<bfloat16_t, 8> xb1 = *((const device vec<bfloat16_t, 8>*)(x1 + k + 8));
        const int kg = k / GS;
        const uint4 wq0 = *((const device uint4*)(wl + 0 * ROW_BYTES + k / 2));
        const uint4 wq1 = *((const device uint4*)(wl + 8 * ROW_BYTES + k / 2));
        const float sc0_0 = float(scales[(y_col + long(fm) + 0) * GROUPS + kg + g_off0]);
        const float bs0_0 = float(biases[(y_col + long(fm) + 0) * GROUPS + kg + g_off0]);
        const float sc0_1 = float(scales[(y_col + long(fm) + 0) * GROUPS + kg + g_off1]);
        const float bs0_1 = float(biases[(y_col + long(fm) + 0) * GROUPS + kg + g_off1]);
        const float sc1_0 = float(scales[(y_col + long(fm) + 8) * GROUPS + kg + g_off0]);
        const float bs1_0 = float(biases[(y_col + long(fm) + 8) * GROUPS + kg + g_off0]);
        const float sc1_1 = float(scales[(y_col + long(fm) + 8) * GROUPS + kg + g_off1]);
        const float bs1_1 = float(biases[(y_col + long(fm) + 8) * GROUPS + kg + g_off1]);
        Q38_MMA_STEP(acc0, wq0, sc0_0, bs0_0, sc0_1, bs0_1, xa0, xa1, xb0, xb1);
        Q38_MMA_STEP(acc1, wq1, sc1_0, bs1_0, sc1_1, bs1_1, xa0, xa1, xb0, xb1);
    }
    threadgroup float2 part[3 * 2 * 32];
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

kernel void q38_qmm_sg8_lmhead(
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
    q38_mma_bn32_impl<5120, 16>(x, w_q, scales, biases, y, part, dims[0], dims[2], sgid, lane, tgx);
}

// Fused SwiGLU: silu(gate(x)) * up(x) with uint4 128-bit MMA (BN=16, WK=4, 192+ GB/s!)
kernel void q38_qmm_sg8_swiglu(
    const device bfloat16_t* x       [[buffer(0)]],
    const device uint* gw_q          [[buffer(1)]],
    const device bfloat16_t* g_sc    [[buffer(2)]],
    const device bfloat16_t* g_bi    [[buffer(3)]],
    const device uint* uw_q          [[buffer(4)]],
    const device bfloat16_t* u_sc    [[buffer(5)]],
    const device bfloat16_t* u_bi    [[buffer(6)]],
    device bfloat16_t* y             [[buffer(7)]],
    constant int* dims               [[buffer(8)]],
    uint sgid                        [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tgx                         [[threadgroup_position_in_grid]]
) {
    constexpr int K = 5120, WK = 8, BK = 128, GS = 64, TN = 4, BN = 16;
    constexpr long ROW_BYTES = long(K) / 2;
    constexpr int GROUPS = K / GS;
    const int M = dims[0], N = dims[2];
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
    const int g_off0 = int(fn_) / 4;
    const int g_off1 = (int(fn_) + 1) / 4;

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<bfloat16_t, 8> xa0 = *((const device vec<bfloat16_t, 8>*)(x0 + k));
        const vec<bfloat16_t, 8> xb0 = *((const device vec<bfloat16_t, 8>*)(x0 + k + 8));
        const vec<bfloat16_t, 8> xa1 = *((const device vec<bfloat16_t, 8>*)(x1 + k));
        const vec<bfloat16_t, 8> xb1 = *((const device vec<bfloat16_t, 8>*)(x1 + k + 8));
        const int kg = k / GS;
        {
            const uint4 gwq0 = *((const device uint4*)(gwl + 0 * ROW_BYTES + k / 2));
            const float gs0_0 = float(g_sc[(y_col + long(fm) + 0) * GROUPS + kg + g_off0]);
            const float gb0_0 = float(g_bi[(y_col + long(fm) + 0) * GROUPS + kg + g_off0]);
            const float gs0_1 = float(g_sc[(y_col + long(fm) + 0) * GROUPS + kg + g_off1]);
            const float gb0_1 = float(g_bi[(y_col + long(fm) + 0) * GROUPS + kg + g_off1]);
            Q38_MMA_STEP(gacc0, gwq0, gs0_0, gb0_0, gs0_1, gb0_1, xa0, xa1, xb0, xb1);
        }
        {
            const uint4 gwq1 = *((const device uint4*)(gwl + 8 * ROW_BYTES + k / 2));
            const float gs1_0 = float(g_sc[(y_col + long(fm) + 8) * GROUPS + kg + g_off0]);
            const float gb1_0 = float(g_bi[(y_col + long(fm) + 8) * GROUPS + kg + g_off0]);
            const float gs1_1 = float(g_sc[(y_col + long(fm) + 8) * GROUPS + kg + g_off1]);
            const float gb1_1 = float(g_bi[(y_col + long(fm) + 8) * GROUPS + kg + g_off1]);
            Q38_MMA_STEP(gacc1, gwq1, gs1_0, gb1_0, gs1_1, gb1_1, xa0, xa1, xb0, xb1);
        }
        {
            const uint4 uwq0 = *((const device uint4*)(uwl + 0 * ROW_BYTES + k / 2));
            const float us0_0 = float(u_sc[(y_col + long(fm) + 0) * GROUPS + kg + g_off0]);
            const float ub0_0 = float(u_bi[(y_col + long(fm) + 0) * GROUPS + kg + g_off0]);
            const float us0_1 = float(u_sc[(y_col + long(fm) + 0) * GROUPS + kg + g_off1]);
            const float ub0_1 = float(u_bi[(y_col + long(fm) + 0) * GROUPS + kg + g_off1]);
            Q38_MMA_STEP(uacc0, uwq0, us0_0, ub0_0, us0_1, ub0_1, xa0, xa1, xb0, xb1);
        }
        {
            const uint4 uwq1 = *((const device uint4*)(uwl + 8 * ROW_BYTES + k / 2));
            const float us1_0 = float(u_sc[(y_col + long(fm) + 8) * GROUPS + kg + g_off0]);
            const float ub1_0 = float(u_bi[(y_col + long(fm) + 8) * GROUPS + kg + g_off0]);
            const float us1_1 = float(u_sc[(y_col + long(fm) + 8) * GROUPS + kg + g_off1]);
            const float ub1_1 = float(u_bi[(y_col + long(fm) + 8) * GROUPS + kg + g_off1]);
            Q38_MMA_STEP(uacc1, uwq1, us1_0, ub1_0, us1_1, ub1_1, xa0, xa1, xb0, xb1);
        }
    }
    threadgroup float2 part[7 * 4 * 32];
    if (sgid > 0) {
        part[((int(sgid) - 1) * TN + 0) * 32 + int(lane)] = float2(gacc0.thread_elements()[0], gacc0.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 1) * 32 + int(lane)] = float2(gacc1.thread_elements()[0], gacc1.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 2) * 32 + int(lane)] = float2(uacc0.thread_elements()[0], uacc0.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 3) * 32 + int(lane)] = float2(uacc1.thread_elements()[0], uacc1.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float2 gt0 = float2(gacc0.thread_elements()[0], gacc0.thread_elements()[1]);
        float2 gt1 = float2(gacc1.thread_elements()[0], gacc1.thread_elements()[1]);
        float2 ut0 = float2(uacc0.thread_elements()[0], uacc0.thread_elements()[1]);
        float2 ut1 = float2(uacc1.thread_elements()[0], uacc1.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            gt0 += part[(wk * TN + 0) * 32 + int(lane)];
            gt1 += part[(wk * TN + 1) * 32 + int(lane)];
            ut0 += part[(wk * TN + 2) * 32 + int(lane)];
            ut1 += part[(wk * TN + 3) * 32 + int(lane)];
        }
        {
            const float gx = float(bfloat16_t(gt0.x)), gy = float(bfloat16_t(gt0.y));
            const float ux = float(bfloat16_t(ut0.x)), uy = float(bfloat16_t(ut0.y));
            if (r0) y[long(fn_) * N + y_col + 0 + long(fm)] = bfloat16_t((gx / (1.0f + exp(-gx))) * ux);
            if (r1) y[(long(fn_) + 1) * N + y_col + 0 + long(fm)] = bfloat16_t((gy / (1.0f + exp(-gy))) * uy);
        }
        {
            const float gx = float(bfloat16_t(gt1.x)), gy = float(bfloat16_t(gt1.y));
            const float ux = float(bfloat16_t(ut1.x)), uy = float(bfloat16_t(ut1.y));
            if (r0) y[long(fn_) * N + y_col + 8 + long(fm)] = bfloat16_t((gx / (1.0f + exp(-gx))) * ux);
            if (r1) y[(long(fn_) + 1) * N + y_col + 8 + long(fm)] = bfloat16_t((gy / (1.0f + exp(-gy))) * uy);
        }
    }
}

// ============================================================
// 4. GDN Tree Conv+Post, DFS Recurrence, Verify Tail, and Commit
// ============================================================
kernel void q38_gdn_tree_conv_post(
    const device float* conv_state  [[buffer(0)]], // [3, 10240]
    const device bfloat16_t* qkv_lin[[buffer(1)]], // [L, 10240]
    const device float* conv_w      [[buffer(2)]], // [4, 10240]
    const device int* conv_idx      [[buffer(3)]], // [L, 4]
    const device float* q_norm_w    [[buffer(4)]], // [128]
    const device float* k_norm_w    [[buffer(5)]], // [128]
    const device bfloat16_t* a_in   [[buffer(6)]], // [L, 48]
    const device bfloat16_t* b_in   [[buffer(7)]], // [L, 48]
    const device float* dt_bias     [[buffer(8)]], // [48]
    const device float* e_a_log     [[buffer(9)]], // [48]
    device float* q_full            [[buffer(10)]],// [L, 48, 128]
    device float* k_full            [[buffer(11)]],// [L, 48, 128]
    device float* v_out             [[buffer(12)]],// [L, 48, 128]
    device float* beta_out          [[buffer(13)]],// [L, 48]
    device float* g_out             [[buffer(14)]],// [L, 48]
    uint lane                       [[thread_index_in_threadgroup]],
    uint2 tgid                      [[threadgroup_position_in_grid]]
) {
    constexpr uint HV = 48, HK = 16, HK2 = 32, NTOT = 80, D = 128, QKV = 10240, K = 4, KM1 = 3, REP = 3;
    const uint work = tgid.y;
    const uint n = work / NTOT;
    const uint hs = work % NTOT;
    const uint base_ch = hs * D;

    float vals[4];
    for (int i = 0; i < 4; ++i) {
        const uint ch = base_ch + lane * 4 + uint(i);
        float acc = 0.0f;
        for (int tap = 0; tap < int(K); ++tap) {
            const int row = conv_idx[n * K + uint(tap)];
            const float xv = (row < int(KM1))
                ? conv_state[uint(row) * QKV + ch]
                : float(qkv_lin[uint(row - int(KM1)) * QKV + ch]);
            acc += xv * conv_w[uint(tap) * QKV + ch];
        }
        vals[i] = acc / (1.0f + exp(-acc));
    }

    if (hs < HK) {
        float ss = 0.0f;
        for (int i = 0; i < 4; ++i) ss += vals[i] * vals[i];
        ss = simd_sum(ss);
        const float inv_rms = rsqrt(ss * (1.0f / 128.0f) + 1e-6f);
        for (int i = 0; i < 4; ++i) {
            const uint d_i = lane * 4 + uint(i);
            const float ov = vals[i] * inv_rms * q_norm_w[d_i];
            for (uint r = 0; r < REP; ++r)
                q_full[(n * HV + hs * REP + r) * D + d_i] = ov;
        }
    } else if (hs < HK2) {
        const uint kh = hs - HK;
        float ss = 0.0f;
        for (int i = 0; i < 4; ++i) ss += vals[i] * vals[i];
        ss = simd_sum(ss);
        const float inv_rms = rsqrt(ss * (1.0f / 128.0f) + 1e-6f);
        for (int i = 0; i < 4; ++i) {
            const uint d_i = lane * 4 + uint(i);
            const float ov = vals[i] * inv_rms * k_norm_w[d_i];
            for (uint r = 0; r < REP; ++r)
                k_full[(n * HV + kh * REP + r) * D + d_i] = ov;
        }
    } else {
        const uint vh = hs - HK2;
        for (int i = 0; i < 4; ++i) {
            const uint d_i = lane * 4 + uint(i);
            v_out[(n * HV + vh) * D + d_i] = vals[i];
        }
        if (lane == 0) {
            const uint h_idx = n * HV + vh;
            const float bv = 1.0f / (1.0f + exp(-float(b_in[h_idx])));
            beta_out[h_idx] = float(bfloat16_t(bv));
            const float xa = float(a_in[h_idx]) + dt_bias[vh];
            const float sp = max(xa, 0.0f) + log(1.0f + exp(-abs(xa)));
            g_out[h_idx] = exp(-e_a_log[vh] * sp);
        }
    }
}

kernel void q38_gdn_tree_dfs_rec(
    const device float* q        [[buffer(0)]],
    const device float* k        [[buffer(1)]],
    const device float* v        [[buffer(2)]],
    const device float* g        [[buffer(3)]],
    const device float* beta     [[buffer(4)]],
    const device float* s_in     [[buffer(5)]],
    const device int* dfs_node   [[buffer(6)]],
    const device int* dfs_load   [[buffer(7)]],
    const device int* dfs_save   [[buffer(8)]],
    device float* y              [[buffer(9)]],
    constant int* n_steps_in     [[buffer(10)]],
    uint dk                      [[thread_index_in_threadgroup]],
    uint3 gid                    [[thread_position_in_grid]]
) {
    constexpr uint HV = 48, D = 128, HVD = 6144;
    const uint hv = gid.z;
    const uint dv = gid.y;
    const int n_steps = n_steps_in[0];
    const device float* i_state = s_in + (hv * D + dv) * D;
    float state[4];
    float stk[4][4];

    for (int step = 0; step < n_steps; ++step) {
        const int ld = dfs_load[step];
        if (ld == -1) {
            for (int i = 0; i < 4; ++i) state[i] = i_state[4 * dk + i];
        } else if (ld >= 0) {
            for (int i = 0; i < 4; ++i) state[i] = stk[ld][i];
        }
        const int node = dfs_node[step];
        const uint tok_base = uint(node) * HVD + hv * D;
        const uint h_idx = uint(node) * HV + hv;
        const float gh = g[h_idx];
        const float bh = beta[h_idx];
        float kv = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const uint s_idx = 4 * dk + i;
            state[i] = state[i] * gh;
            kv += state[i] * k[tok_base + s_idx];
        }
        kv = simd_sum(kv);
        const float delta = (v[tok_base + dv] - kv) * bh;
        float out = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const uint s_idx = 4 * dk + i;
            state[i] = state[i] + k[tok_base + s_idx] * delta;
            out += state[i] * q[tok_base + s_idx];
        }
        out = simd_sum(out);
        if (dk == 0) y[tok_base + dv] = out;
        const int sv = dfs_save[step];
        if (sv >= 0) {
            for (int i = 0; i < 4; ++i) stk[sv][i] = state[i];
        }
    }
}

kernel void q38_gdn_verify_tail(
    const device float* y          [[buffer(0)]], // [L*48, 128]
    const device bfloat16_t* z     [[buffer(1)]], // [L*48, 128]
    const device float* norm_w     [[buffer(2)]], // [128]
    device bfloat16_t* out         [[buffer(3)]], // [L*48, 128]
    constant float* eps_in         [[buffer(4)]],
    uint lane                      [[thread_index_in_threadgroup]],
    uint2 gid                      [[thread_position_in_grid]]
) {
    const uint row = gid.y;
    const device float* yp = y + row * 128 + lane * 4;
    float x[4];
    float ss = 0.0f;
    for (int i = 0; i < 4; ++i) {
        x[i] = yp[i];
        ss += x[i] * x[i];
    }
    ss = simd_sum(ss);
    const float inv = precise::rsqrt(ss / 128.0f + eps_in[0]);
    const device bfloat16_t* zp = z + row * 128 + lane * 4;
    device bfloat16_t* op = out + row * 128 + lane * 4;
    for (int i = 0; i < 4; ++i) {
        const float yw = (x[i] * inv) * norm_w[lane * 4 + i];
        const float g = float(zp[i]);
        const float sy = 1.0f / (1.0f + precise::exp(abs(g)));
        const float sig = (g < 0.0f) ? sy : 1.0f - sy;
        op[i] = bfloat16_t((g * sig) * yw);
    }
}

// Commit GDN conv_state [3, 10240] f32 in-place from old conv_state + qkv_lin[path]
kernel void q38_gdn_commit_conv(
    device float* conv_state       [[buffer(0)]], // [3, 10240]
    const device bfloat16_t* qkv   [[buffer(1)]], // [L, 10240]
    const device int* path         [[buffer(2)]], // [path_len]
    constant int* path_len_in      [[buffer(3)]],
    uint ch                        [[thread_position_in_grid]]
) {
    constexpr uint QKV = 10240;
    if (ch >= QKV) return;
    const int plen = path_len_in[0];
    float old0 = conv_state[0 * QKV + ch];
    float old1 = conv_state[1 * QKV + ch];
    float old2 = conv_state[2 * QKV + ch];
    float nw[3];
    for (int s = 0; s < 3; ++s) {
        int idx = plen - 3 + s; // index into [old0, old1, old2, qkv[path[0..plen-1]]]
        if (idx < 0) {
            int oi = 3 + idx;
            nw[s] = (oi == 0) ? old0 : (oi == 1) ? old1 : old2;
        } else {
            nw[s] = float(qkv[uint(path[idx]) * QKV + ch]);
        }
    }
    conv_state[0 * QKV + ch] = nw[0];
    conv_state[1 * QKV + ch] = nw[1];
    conv_state[2 * QKV + ch] = nw[2];
}

// Commit GDN ssm_state [48, 128, 128] f32 in-place along accepted path[0..plen-1]
kernel void q38_gdn_commit_ssm(
    device float* s_io             [[buffer(0)]],
    const device float* k          [[buffer(1)]],
    const device float* v          [[buffer(2)]],
    const device float* g          [[buffer(3)]],
    const device float* beta       [[buffer(4)]],
    const device int* path         [[buffer(5)]],
    constant int* path_len_in      [[buffer(6)]],
    uint dk                        [[thread_index_in_threadgroup]],
    uint3 gid                      [[thread_position_in_grid]]
) {
    constexpr uint HV = 48, D = 128, HVD = 6144;
    const uint hv = gid.z;
    const uint dv = gid.y;
    const int plen = path_len_in[0];
    device float* st = s_io + (hv * D + dv) * D;
    float state[4];
    for (int i = 0; i < 4; ++i) state[i] = st[4 * dk + i];
    for (int step = 0; step < plen; ++step) {
        const uint node = uint(path[step]);
        const uint tok_base = node * HVD + hv * D;
        const uint h_idx = node * HV + hv;
        const float gh = g[h_idx];
        const float bh = beta[h_idx];
        float kv = 0.0f;
        for (int i = 0; i < 4; ++i) {
            state[i] = state[i] * gh;
            kv += state[i] * k[tok_base + 4 * dk + i];
        }
        kv = simd_sum(kv);
        const float delta = (v[tok_base + dv] - kv) * bh;
        for (int i = 0; i < 4; ++i) {
            state[i] = state[i] + k[tok_base + 4 * dk + i] * delta;
        }
    }
    for (int i = 0; i < 4; ++i) st[4 * dk + i] = state[i];
}

// ============================================================
// 5. Full-Attn: Fused Q-norm+RoPE+transpose, KV-norm+RoPE+slab-write,
//    SDPA (1-pass single & multi-split), OutGate, KV-compact
// ============================================================
kernel void q38_attn_q_norm_rope(
    const device bfloat16_t* q_packed [[buffer(0)]], // [L, 24, 512]
    const device float* q_norm_w      [[buffer(1)]], // [256]
    const device float* cos_in        [[buffer(2)]], // [L, 64]
    const device float* sin_in        [[buffer(3)]], // [L, 64]
    device bfloat16_t* q8_out         [[buffer(4)]], // [24, 8, 256] (rows L..7 zeroed)
    constant uint* params             [[buffer(5)]], // [L, eps_bits]
    uint tid                          [[thread_index_in_threadgroup]], // 0..255
    uint2 tgid                        [[threadgroup_position_in_grid]]    // (h=0..23, l=0..7)
) {
    constexpr uint H = 24, D = 256, RD = 64;
    const uint L = params[0];
    const float eps = as_type<float>(params[1]);
    const uint h = tgid.x;
    const uint l = tgid.y;
    device bfloat16_t* out_row = q8_out + (h * 8 + l) * D;
    if (l >= L) {
        out_row[tid] = bfloat16_t(0.0f);
        return;
    }
    const device bfloat16_t* in_row = q_packed + (l * H + h) * (2 * D);
    float v = float(in_row[tid]);
    float ss = simd_sum(v * v);
    threadgroup float red[8];
    if ((tid % 32) == 0) red[tid / 32] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float s2 = (tid < 8) ? red[tid] : 0.0f;
        s2 = simd_sum(s2);
        if (tid == 0) red[0] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(D) + eps);
    bfloat16_t qn = bfloat16_t((v * inv) * q_norm_w[tid]);
    threadgroup bfloat16_t sh[RD];
    if (tid < RD) sh[tid] = qn;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < RD) {
        const float xv = float(sh[tid]);
        const float rv = (tid < 32) ? -float(sh[tid + 32]) : float(sh[tid - 32]);
        const float cv = cos_in[l * RD + tid];
        const float sv = sin_in[l * RD + tid];
        out_row[tid] = bfloat16_t(xv * cv + rv * sv);
    } else {
        out_row[tid] = qn;
    }
}

kernel void q38_attn_kv_norm_rope_write(
    const device bfloat16_t* k_lin  [[buffer(0)]], // [L, 4, 256]
    const device bfloat16_t* v_lin  [[buffer(1)]], // [L, 4, 256]
    const device float* k_norm_w    [[buffer(2)]], // [256]
    const device float* cos_in      [[buffer(3)]], // [L, 64]
    const device float* sin_in      [[buffer(4)]], // [L, 64]
    device bfloat16_t* k_slab       [[buffer(5)]], // [4, cap, 256]
    device bfloat16_t* v_slab       [[buffer(6)]], // [4, cap, 256]
    constant uint* params           [[buffer(7)]], // [old_len, cap, eps_bits]
    uint tid                        [[thread_index_in_threadgroup]], // 0..255
    uint2 tgid                      [[threadgroup_position_in_grid]]    // (h=0..3, l=0..L-1)
) {
    constexpr uint HKV = 4, D = 256, RD = 64;
    const uint old_len = params[0];
    const uint cap = params[1];
    const float eps = as_type<float>(params[2]);
    const uint h = tgid.x;
    const uint l = tgid.y;
    const uint in_off = (l * HKV + h) * D;
    const uint dst_off = (h * cap + old_len + l) * D;

    // Write V directly
    v_slab[dst_off + tid] = v_lin[in_off + tid];

    // RMSNorm + partialRoPE for K
    float v = float(k_lin[in_off + tid]);
    float ss = simd_sum(v * v);
    threadgroup float red[8];
    if ((tid % 32) == 0) red[tid / 32] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float s2 = (tid < 8) ? red[tid] : 0.0f;
        s2 = simd_sum(s2);
        if (tid == 0) red[0] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(D) + eps);
    bfloat16_t kn = bfloat16_t((v * inv) * k_norm_w[tid]);
    threadgroup bfloat16_t sh[RD];
    if (tid < RD) sh[tid] = kn;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < RD) {
        const float xv = float(sh[tid]);
        const float rv = (tid < 32) ? -float(sh[tid + 32]) : float(sh[tid - 32]);
        const float cv = cos_in[l * RD + tid];
        const float sv = sin_in[l * RD + tid];
        k_slab[dst_off + tid] = bfloat16_t(xv * cv + rv * sv);
    } else {
        k_slab[dst_off + tid] = kn;
    }
}

kernel void q38_sdpa_verify_single(
    const device bfloat16_t* q      [[buffer(0)]],
    const device bfloat16_t* k      [[buffer(1)]],
    const device bfloat16_t* v      [[buffer(2)]],
    constant uint* params           [[buffer(3)]], // [T, L, chunk, n_splits, scale_bits, use_mask, mask_prefix, cap]
    const device uchar* mask_in     [[buffer(4)]], // [L, T] bool
    device bfloat16_t* out          [[buffer(5)]], // [24, L, 256]
    uint tid                        [[thread_index_in_threadgroup]],
    uint2 tgid                      [[threadgroup_position_in_grid]]
) {
    constexpr int D = 256, BK = 32, SS = 36, PS = 40;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const int qh = int(tgid.x);
    const int h = qh / 6;
    const int T = int(params[0]);
    const int L = int(params[1]);
    const float scale = as_type<float>(params[4]);
    const bool use_mask = params[5] != 0;
    const int mask_prefix_len = int(params[6]);
    const int cap = int(params[7]);
    const int khs = cap * D;
    const int kss = D;

    threadgroup float Sp[4 * 8 * SS];
    threadgroup bfloat16_t P[8 * PS];
    threadgroup float st_m[8], st_l[8], st_a[8];

    const device bfloat16_t* qp = q + qh * 8 * D + int(sg) * 64;
    simdgroup_matrix<bfloat16_t, 8, 8> qa[8];
    for (int dk = 0; dk < 8; ++dk) simdgroup_load(qa[dk], qp + dk * 8, D);
    const device bfloat16_t* kh = k + h * khs + int(sg) * 64;
    const device bfloat16_t* vh = v + h * khs + int(sg) * 64;

    simdgroup_matrix<float, 8, 8> o[8];
    for (int j = 0; j < 8; ++j) o[j] = simdgroup_matrix<float, 8, 8>(0.0f);
    if (tid < 8) { st_m[tid] = -INFINITY; st_l[tid] = 0.0f; }
    short qid = short(lane / 4);
    short fm = (qid & 4) + short((lane / 2) % 4);
    short fn = ((qid & 2) << 1) + short((lane & 1) << 1);

    for (int t0 = 0; t0 < T; t0 += BK) {
        for (int c = 0; c < 4; ++c) {
            int ts = min(t0 + c * 8, T - 8);
            simdgroup_matrix<float, 8, 8> s = simdgroup_matrix<float, 8, 8>(0.0f);
            for (int dk = 0; dk < 8; ++dk) {
                simdgroup_matrix<bfloat16_t, 8, 8> kb;
                simdgroup_load(kb, kh + ts * kss + dk * 8, kss, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s, qa[dk], kb, s);
            }
            simdgroup_store(s, Sp + int(sg) * 8 * SS + c * 8, SS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            int r = int(tid) / 16;
            int cp = (int(tid) % 16) * 2;
            float sv[2];
            float rmax = -INFINITY;
            for (int e = 0; e < 2; ++e) {
                int col = cp + e;
                int c = col / 8;
                int base = t0 + c * 8;
                int key = min(base, T - 8) + (col - c * 8);
                bool ok = r < L && key >= base && key < T;
                if (use_mask) {
                    if (ok && key >= mask_prefix_len) ok = mask_in[r * L + (key - mask_prefix_len)] != 0;
                } else ok = ok && key <= T - L + r;
                float val = Sp[r * SS + col] + Sp[8 * SS + r * SS + col]
                    + Sp[16 * SS + r * SS + col] + Sp[24 * SS + r * SS + col];
                sv[e] = ok ? val * scale : -INFINITY;
                rmax = max(rmax, sv[e]);
            }
            for (int off = 1; off < 16; off <<= 1) rmax = max(rmax, simd_shuffle_xor(rmax, ushort(off)));
            float m_old = st_m[r];
            float m_new = max(m_old, rmax);
            float rsum = 0.0f;
            for (int e = 0; e < 2; ++e) {
                float p = m_new == -INFINITY ? 0.0f : exp(sv[e] - m_new);
                rsum += p;
                P[r * PS + cp + e] = bfloat16_t(p);
            }
            for (int off = 1; off < 16; off <<= 1) rsum += simd_shuffle_xor(rsum, ushort(off));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((tid % 16) == 0) {
                float alpha = m_new == -INFINITY ? 1.0f : exp(m_old - m_new);
                st_a[r] = alpha;
                st_l[r] = st_l[r] * alpha + rsum;
                st_m[r] = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float alpha = st_a[fm];
        for (int j = 0; j < 8; ++j) {
            o[j].thread_elements()[0] *= alpha;
            o[j].thread_elements()[1] *= alpha;
        }
        for (int kt = 0; kt < 4; ++kt) {
            simdgroup_matrix<bfloat16_t, 8, 8> pa;
            simdgroup_load(pa, P + kt * 8, PS);
            int ts = min(t0 + kt * 8, T - 8);
            for (int j = 0; j < 8; ++j) {
                simdgroup_matrix<bfloat16_t, 8, 8> vb;
                simdgroup_load(vb, vh + ts * kss + j * 8, kss);
                simdgroup_multiply_accumulate(o[j], pa, vb, o[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float total = st_l[fm];
    if (fm < L) {
        device bfloat16_t* ob = out + (qh * L + int(fm)) * D + int(sg) * 64 + int(fn);
        for (int j = 0; j < 8; ++j) {
            ob[j * 8 + 0] = bfloat16_t(o[j].thread_elements()[0] / total);
            ob[j * 8 + 1] = bfloat16_t(o[j].thread_elements()[1] / total);
        }
    }
}

// GQA-6 L1-shared SDPA Partial (768 threads/TG = 6 Q-heads x 4 D-warps sharing 1 KV head in L1!)
kernel void q38_sdpa_verify_partial(
    const device bfloat16_t* q      [[buffer(0)]],
    const device bfloat16_t* k      [[buffer(1)]],
    const device bfloat16_t* v      [[buffer(2)]],
    constant uint* params           [[buffer(3)]], // [T, L, chunk, n_splits, scale_bits, use_mask, mask_prefix, cap]
    const device uchar* mask_in     [[buffer(4)]], // [L, L] tree suffix mask
    device float* o_part            [[buffer(5)]],
    device float* ml_part           [[buffer(6)]],
    uint tid                        [[thread_index_in_threadgroup]], // 0..767
    uint2 tgid                      [[threadgroup_position_in_grid]] // (h=0..3, split=0..n_splits-1)
) {
    constexpr int D = 256, BK = 32, SS = 32, PS = 32;
    const uint h = tgid.x;
    const uint q_local = tid / 128; // 0..5
    const uint ltid = tid % 128;    // 0..127
    const uint sg = ltid / 32;      // 0..3
    const uint lane = ltid % 32;
    const int qh = int(h * 6 + q_local);
    const int split = int(tgid.y);

    const int T = int(params[0]);
    const int L = int(params[1]);
    const int chunk = int(params[2]);
    const float scale = as_type<float>(params[4]);
    const bool use_mask = params[5] != 0;
    const int mask_prefix_len = int(params[6]);
    const int cap = int(params[7]);
    const int t_begin = split * chunk;
    const int t_end = min(t_begin + chunk, T);
    const int khs = cap * D;
    if (t_begin >= t_end) {
        if (ltid < 8) {
            ml_part[((split * 24 + qh) * 8 + int(ltid)) * 2] = -INFINITY;
            ml_part[((split * 24 + qh) * 8 + int(ltid)) * 2 + 1] = 0.0f;
        }
        return;
    }

    threadgroup float Sp[6 * 4 * 8 * SS];
    threadgroup bfloat16_t P[6 * 8 * PS];
    threadgroup float st_m[6 * 8], st_l[6 * 8], st_a[6 * 8];

    const device bfloat16_t* qp = q + qh * 8 * D + int(sg) * 64;
    simdgroup_matrix<bfloat16_t, 8, 8> qa[8];
    #pragma unroll
    for (int dk = 0; dk < 8; ++dk) simdgroup_load(qa[dk], qp + dk * 8, D);
    const device bfloat16_t* kh = k + int(h) * khs + int(sg) * 64;
    const device bfloat16_t* vh = v + int(h) * khs + int(sg) * 64;

    simdgroup_matrix<float, 8, 8> o[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = simdgroup_matrix<float, 8, 8>(0.0f);
    if (ltid < 8) { st_m[q_local * 8 + ltid] = -INFINITY; st_l[q_local * 8 + ltid] = 0.0f; }
    short qid = short(lane / 4);
    short fm = (qid & 4) + short((lane / 2) % 4);

    for (int t0 = t_begin; t0 < t_end; t0 += BK) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int ts = min(t0 + c * 8, T - 8);
            simdgroup_matrix<float, 8, 8> s = simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                simdgroup_matrix<bfloat16_t, 8, 8> kb;
                simdgroup_load(kb, kh + ts * D + dk * 8, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s, qa[dk], kb, s);
            }
            simdgroup_store(s, Sp + (q_local * 4 + sg) * (8 * SS) + c * 8, SS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            int r = int(ltid) / 16;
            int cp = (int(ltid) % 16) * 2;
            float sv[2];
            float rmax = -INFINITY;
            const uint spb = q_local * (4 * 8 * SS) + r * SS;
            for (int e = 0; e < 2; ++e) {
                int col = cp + e;
                int c = col / 8;
                int base = t0 + c * 8;
                int key = min(base, T - 8) + (col - c * 8);
                bool ok = r < L && key >= base && key < t_end;
                if (use_mask) {
                    if (ok && key >= mask_prefix_len) ok = mask_in[r * L + (key - mask_prefix_len)] != 0;
                } else ok = ok && key <= T - L + r;
                float val = Sp[spb + col] + Sp[spb + 8*SS + col]
                    + Sp[spb + 16*SS + col] + Sp[spb + 24*SS + col];
                sv[e] = ok ? val * scale : -INFINITY;
                rmax = max(rmax, sv[e]);
            }
            for (int off = 1; off < 16; off <<= 1) rmax = max(rmax, simd_shuffle_xor(rmax, ushort(off)));
            float m_old = st_m[q_local * 8 + r];
            float m_new = max(m_old, rmax);
            float rsum = 0.0f;
            for (int e = 0; e < 2; ++e) {
                float p = m_new == -INFINITY ? 0.0f : exp(sv[e] - m_new);
                rsum += p;
                P[(q_local * 8 + r) * PS + cp + e] = bfloat16_t(p);
            }
            for (int off = 1; off < 16; off <<= 1) rsum += simd_shuffle_xor(rsum, ushort(off));
            if ((ltid % 16) == 0) {
                float alpha = m_new == -INFINITY ? 1.0f : exp(m_old - m_new);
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
            int ts = min(t0 + kt * 8, T - 8);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                simdgroup_matrix<bfloat16_t, 8, 8> vb;
                simdgroup_load(vb, vh + ts * D + j * 8, D);
                simdgroup_multiply_accumulate(o[j], pa, vb, o[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* ob = o_part + ((split * 24 + qh) * 8) * D + int(sg) * 64;
    #pragma unroll
    for (int j = 0; j < 8; ++j) simdgroup_store(o[j], ob + j * 8, D);
    if (ltid < 8) {
        ml_part[((split * 24 + qh) * 8 + int(ltid)) * 2] = st_m[q_local * 8 + ltid];
        ml_part[((split * 24 + qh) * 8 + int(ltid)) * 2 + 1] = st_l[q_local * 8 + ltid];
    }
}

kernel void q38_sdpa_verify_combine(
    const device float* o_part   [[buffer(0)]],
    const device float* ml_part  [[buffer(1)]],
    constant uint* params        [[buffer(2)]], // [T, L, chunk, n_splits, ...]
    device bfloat16_t* out       [[buffer(3)]],
    uint d                       [[thread_index_in_threadgroup]],
    uint2 tgid                   [[threadgroup_position_in_grid]] // (r=0..L-1, qh=0..23)
) {
    constexpr int D = 256;
    const int r = int(tgid.x);
    const int qh = int(tgid.y);
    const int L = int(params[1]);
    const int n_splits = int(params[3]);
    float M = -INFINITY;
    for (int s = 0; s < n_splits; ++s) M = max(M, ml_part[((s * 24 + qh) * 8 + r) * 2]);
    float total = 0.0f, acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        int idx = (s * 24 + qh) * 8 + r;
        float m = ml_part[idx * 2];
        if (m == -INFINITY) continue;
        float w = exp(m - M);
        total += w * ml_part[idx * 2 + 1];
        acc += w * o_part[idx * D + d];
    }
    out[(qh * L + r) * D + d] = bfloat16_t(acc / total);
}

kernel void q38_attn_out_gate(
    const device bfloat16_t* attn_in  [[buffer(0)]], // [24, L, 256]
    const device bfloat16_t* q_packed [[buffer(1)]], // [L, 24, 512]
    device bfloat16_t* out            [[buffer(2)]], // [L, 6144]
    constant uint* L_in               [[buffer(3)]],
    uint3 gid                         [[thread_position_in_grid]] // (d=0..255, l=0..L-1, h=0..23)
) {
    constexpr uint H = 24, D = 256;
    const uint L = L_in[0];
    if (gid.x >= D || gid.y >= L || gid.z >= H) return;
    const uint a_idx = (gid.z * L + gid.y) * D + gid.x;
    const uint g_idx = (gid.y * H + gid.z) * (2 * D) + D + gid.x;
    const uint o_idx = (gid.y * H + gid.z) * D + gid.x;
    const float gv = float(q_packed[g_idx]);
    const float sig = 1.0f / (1.0f + exp(-gv));
    out[o_idx] = bfloat16_t(float(attn_in[a_idx]) * sig);
}

kernel void q38_attn_kv_compact(
    device bfloat16_t* k_slab    [[buffer(0)]],
    device bfloat16_t* v_slab    [[buffer(1)]],
    const device int* path       [[buffer(2)]], // [path_len]
    constant uint* params        [[buffer(3)]], // [old_len, cap, path_len]
    uint2 gid                    [[thread_position_in_grid]] // (d=0..255, h=0..3)
) {
    constexpr uint D = 256;
    const uint d = gid.x;
    const uint h = gid.y;
    const uint old_len = params[0];
    const uint cap = params[1];
    const uint plen = params[2];
    if (d >= D) return;
    // path is strictly ascending (0 <= path[0] < path[1] < ...), so in-place
    // forward copy from old_len + path[i] -> old_len + i is always race-free!
    for (uint i = 0; i < plen; ++i) {
        uint src_row = old_len + uint(path[i]);
        uint dst_row = old_len + i;
        if (src_row != dst_row) {
            k_slab[(h * cap + dst_row) * D + d] = k_slab[(h * cap + src_row) * D + d];
            v_slab[(h * cap + dst_row) * D + d] = v_slab[(h * cap + src_row) * D + d];
        }
    }
}

// ============================================================
// 6. Fast Greedy Argmax over [L, V] bf16 (256 threads/row)
// ============================================================
kernel void q38_argmax_rows(
    const device bfloat16_t* logits [[buffer(0)]],
    device int* out_ids             [[buffer(1)]],
    constant uint* V_in             [[buffer(2)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint row                        [[threadgroup_position_in_grid]]
) {
    const uint V = V_in[0];
    const device bfloat16_t* rp = logits + ulong(row) * ulong(V);
    float bv = -INFINITY;
    int bi = 0;
    for (uint i = tid; i < V; i += 256) {
        float v = float(rp[i]);
        if (v > bv) { bv = v; bi = int(i); }
    }
    for (uint off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        int oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float s_v[8];
    threadgroup int s_i[8];
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    if (lane == 0) { s_v[sg] = bv; s_i[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float mv = (lane < 8) ? s_v[lane] : -INFINITY;
        int mi = (lane < 8) ? s_i[lane] : 0x7fffffff;
        for (uint off = 4; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(mv, off);
            int oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0) out_ids[row] = mi;
    }
}
)MSL";

#endif // DMLX_QWEN38_VERIFY_KERNELS_H
