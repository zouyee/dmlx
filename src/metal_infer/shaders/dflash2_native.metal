// Preamble is prepended by dmlx_compile_library() from metal_kernels_common.h.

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
    const uint row_off = params[2] & 0xFFFFu;
    const uint out_is_f16 = (params[2] >> 16u) & 1u;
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
    if (out_is_f16 != 0u) {
        device half* ndh = ((device half*)normed) + ulong(row) * ulong(H);
        for (uint idx = t; idx < H; idx += 1024) {
            ndh[idx] = half((vals[k++] * inv) * w[idx]);
        }
    } else {
        for (uint idx = t; idx < H; idx += 1024) {
            nd[idx] = bfloat16_t((vals[k++] * inv) * w[idx]);
        }
    }
}

// ============================================================
// 2. Vectorized uint4 (128-bit) MMA QMM kernels (4-bit affine, GS=64, M <= 8)
// ============================================================
#define DF2_CVT_HALF8(DST, SRC) \
    half DST[8]; \
    _Pragma("unroll") \
    for (int _ci = 0; _ci < 8; ++_ci) DST[_ci] = half((SRC)[_ci])

#define DF2_MMA_STEP_H(ACC, WQ, SC, BS, XA0, XA1, XB0, XB1) do { \
    const half2 _sc = half2(half(SC)); \
    const half2 _bs = half2(half(BS)); \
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
            const half2 dv = fma(hv, _sc, _bs); \
            simdgroup_matrix<half, 8, 8> ma, mb; \
            ma.thread_elements()[0] = dv.x; \
            ma.thread_elements()[1] = dv.y; \
            mb.thread_elements()[0] = (f < 8) ? XA0[f & 7] : XB0[f & 7]; \
            mb.thread_elements()[1] = (f < 8) ? XA1[f & 7] : XB1[f & 7]; \
            simdgroup_multiply_accumulate(ACC, ma, mb, ACC); \
        } \
    } \
} while (0)

// Dequantizes 4-bit weights ONCE and reuses across both slot A and slot B in M=16 pair kernels.
#define DF2_MMA_STEP_PAIR_H(ACCA, ACCB, WQ, SC, BS, XA0, XA1, XB0, XB1, YA0, YA1, YB0, YB1) do { \
    const half2 _sc = half2(half(SC)); \
    const half2 _bs = half2(half(BS)); \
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
            const half2 dv = fma(hv, _sc, _bs); \
            simdgroup_matrix<half, 8, 8> ma, mba, mbb; \
            ma.thread_elements()[0] = dv.x; \
            ma.thread_elements()[1] = dv.y; \
            mba.thread_elements()[0] = (f < 8) ? XA0[f & 7] : XB0[f & 7]; \
            mba.thread_elements()[1] = (f < 8) ? XA1[f & 7] : XB1[f & 7]; \
            simdgroup_multiply_accumulate(ACCA, ma, mba, ACCA); \
            mbb.thread_elements()[0] = (f < 8) ? YA0[f & 7] : YB0[f & 7]; \
            mbb.thread_elements()[1] = (f < 8) ? YA1[f & 7] : YB1[f & 7]; \
            simdgroup_multiply_accumulate(ACCB, ma, mbb, ACCB); \
        } \
    } \
} while (0)

#define DF2_MMA_STEP(ACC, WQ, SC, BS, XA0, XA1, XB0, XB1) do { \
    const half2 _sc = half2(half(SC)); \
    const half2 _bs = half2(half(BS)); \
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
            const half2 dv = fma(hv, _sc, _bs); \
            simdgroup_matrix<half, 8, 8> ma, mb; \
            ma.thread_elements()[0] = dv.x; \
            ma.thread_elements()[1] = dv.y; \
            mb.thread_elements()[0] = half((f < 8) ? XA0[f & 7] : XB0[f & 7]); \
            mb.thread_elements()[1] = half((f < 8) ? XA1[f & 7] : XB1[f & 7]); \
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
        const vec<bfloat16_t, 8> xa0_bf = *((const device vec<bfloat16_t, 8>*)(x0 + k));
        const vec<bfloat16_t, 8> xb0_bf = *((const device vec<bfloat16_t, 8>*)(x0 + k + 8));
        const vec<bfloat16_t, 8> xa1_bf = *((const device vec<bfloat16_t, 8>*)(x1 + k));
        const vec<bfloat16_t, 8> xb1_bf = *((const device vec<bfloat16_t, 8>*)(x1 + k + 8));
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
        DF2_CVT_HALF8(xa0, xa0_bf);
        DF2_CVT_HALF8(xb0, xb0_bf);
        DF2_CVT_HALF8(xa1, xa1_bf);
        DF2_CVT_HALF8(xb1, xb1_bf);
        DF2_MMA_STEP_H(acc0, wq0, sc0, bs0, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP_H(acc1, wq1, sc1, bs1, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP_H(acc2, wq2, sc2, bs2, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP_H(acc3, wq3, sc3, bs3, xa0, xa1, xb0, xb1);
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
    threadgroup float2 part[7 * 4 * 32];
    df2_mma_bn32_impl<5120, 8, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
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
    threadgroup float2 part[7 * 4 * 32];
    df2_mma_bn32_impl<17408, 8, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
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
    threadgroup float2 part[7 * 4 * 32];
    df2_mma_bn32_impl<25600, 8, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

// Fused Q+K+V Q4 MMA projection for K=5120 (BN=32, WK=8, 7 KB TG mem)
kernel void df2_qkv_qmm_k5120(
    const device bfloat16_t* x       [[buffer(0)]],
    const device uint* wq            [[buffer(1)]],
    const device bfloat16_t* sq      [[buffer(2)]],
    const device bfloat16_t* bq      [[buffer(3)]],
    const device uint* wk            [[buffer(4)]],
    const device bfloat16_t* sk      [[buffer(5)]],
    const device bfloat16_t* bk      [[buffer(6)]],
    const device uint* wv            [[buffer(7)]],
    const device bfloat16_t* sv      [[buffer(8)]],
    const device bfloat16_t* bv      [[buffer(9)]],
    device bfloat16_t* yq            [[buffer(10)]],
    device bfloat16_t* yk            [[buffer(11)]],
    device bfloat16_t* yv            [[buffer(12)]],
    constant int* dims               [[buffer(13)]], // [M, q_dim, kv_dim]
    uint sgid                        [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tgx                         [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[7 * 4 * 32];
    const int M = dims[0];
    const int q_dim = dims[1];
    const int kv_dim = dims[2];
    const uint q_tgs = uint(q_dim >> 5);
    const uint kv_tgs = uint(kv_dim >> 5);
    if (tgx < q_tgs) {
        df2_mma_bn32_impl<5120, 8, bfloat16_t>(x, wq, sq, bq, yq, part, M, q_dim, 0, 0, sgid, lane, tgx);
    } else if (tgx < q_tgs + kv_tgs) {
        df2_mma_bn32_impl<5120, 8, bfloat16_t>(x, wk, sk, bk, yk, part, M, kv_dim, 0, 0, sgid, lane, tgx - q_tgs);
    } else {
        df2_mma_bn32_impl<5120, 8, bfloat16_t>(x, wv, sv, bv, yv, part, M, kv_dim, 0, 0, sgid, lane, tgx - q_tgs - kv_tgs);
    }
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

// Zero-barrier, zero-TG-mem N-split K=2048 Q4 QMM for large-N DFlash2 lm_head (4 sg x 16 cols/sg = 64 cols/TG).
kernel void df2_qmm_k2048_nsplit(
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
    constexpr int K = 2048, BK = 128, GS = 64;
    constexpr long ROW_BYTES = long(K) / 2;
    constexpr int GROUPS = K / GS;
    const int M = dims[0], out_stride = dims[1], n_off = dims[2], out_off = dims[3];
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long w_col = long(n_off) + long(tgx) * 64 + long(sgid) * 16;
    const long y_col = long(out_off) + long(tgx) * 64 + long(sgid) * 16;
    const bool r0 = int(fn_) < M;
    const bool r1 = int(fn_) + 1 < M;
    const device uchar* wl = (const device uchar*)w_q + (w_col + long(fm)) * ROW_BYTES + 8 * fn_;
    const device bfloat16_t* x0 = x + min(int(fn_), M - 1) * K + 16 * fm;
    const device bfloat16_t* x1 = x + min(int(fn_) + 1, M - 1) * K + 16 * fm;

    simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (w_col + long(fm)) * GROUPS + g_off;

    for (int k = 0; k < K; k += BK) {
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
    if (r0) {
        y[long(fn_) * long(out_stride) + y_col + 0 + long(fm)] = bfloat16_t(acc0.thread_elements()[0]);
        y[long(fn_) * long(out_stride) + y_col + 8 + long(fm)] = bfloat16_t(acc1.thread_elements()[0]);
    }
    if (r1) {
        y[(long(fn_) + 1) * long(out_stride) + y_col + 0 + long(fm)] = bfloat16_t(acc0.thread_elements()[1]);
        y[(long(fn_) + 1) * long(out_stride) + y_col + 8 + long(fm)] = bfloat16_t(acc1.thread_elements()[1]);
    }
}

// Zero-barrier, zero-TG-mem N-split Q4 lm_head for Inkling-2-Mini DFlash2 (K=2304, 4 sg x 16 cols/sg = 64 cols/TG).
kernel void df2_qmm_k2304_nsplit(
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
    constexpr int K = 2304, BK = 128, GS = 64;
    constexpr long ROW_BYTES = long(K) / 2;
    constexpr int GROUPS = K / GS;
    const int M = dims[0], out_stride = dims[1], n_off = dims[2], out_off = dims[3];
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long w_col = long(n_off) + long(tgx) * 64 + long(sgid) * 16;
    const long y_col = long(out_off) + long(tgx) * 64 + long(sgid) * 16;
    const bool r0 = int(fn_) < M;
    const bool r1 = int(fn_) + 1 < M;
    const device uchar* wl = (const device uchar*)w_q + (w_col + long(fm)) * ROW_BYTES + 8 * fn_;
    const device bfloat16_t* x0 = x + min(int(fn_), M - 1) * K + 16 * fm;
    const device bfloat16_t* x1 = x + min(int(fn_) + 1, M - 1) * K + 16 * fm;

    simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (w_col + long(fm)) * GROUPS + g_off;

    for (int k = 0; k < K; k += BK) {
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
    if (r0) {
        y[long(fn_) * long(out_stride) + y_col + 0 + long(fm)] = bfloat16_t(acc0.thread_elements()[0]);
        y[long(fn_) * long(out_stride) + y_col + 8 + long(fm)] = bfloat16_t(acc1.thread_elements()[0]);
    }
    if (r1) {
        y[(long(fn_) + 1) * long(out_stride) + y_col + 0 + long(fm)] = bfloat16_t(acc0.thread_elements()[1]);
        y[(long(fn_) + 1) * long(out_stride) + y_col + 8 + long(fm)] = bfloat16_t(acc1.thread_elements()[1]);
    }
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

kernel void df2_qmm_k2304(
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
    threadgroup float2 part[8 * 4 * 32];
    df2_mma_bn32_impl<2304, 9, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_k2304_f32(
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
    threadgroup float2 part[8 * 4 * 32];
    df2_mma_bn32_impl<2304, 9, float>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_k6912(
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
    threadgroup float2 part[8 * 4 * 32];
    df2_mma_bn32_impl<6912, 9, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_k9216(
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
    threadgroup float2 part[8 * 4 * 32];
    df2_mma_bn32_impl<9216, 9, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

// Weight-shared M<=16 (pair 8+8) 4-bit affine MMA QMM: BN=16 (2 N-tiles x 2 M-tiles = 4 accs).
// Reads weights ONCE for both slot A (rows 0..7) and slot B (rows 8..15), bit-exact with M<=8.
template <int K, int WK, typename OutT>
inline void df2_mma_bn16_m16_impl(
    const device bfloat16_t* x,
    const device uint* w_q,
    const device bfloat16_t* scales,
    const device bfloat16_t* biases,
    device OutT* y,
    threadgroup float2* part,
    int M, int out_stride, int n_off, int out_off,
    uint sgid, uint lane, uint tgx
) {
    constexpr int BK = 128, GS = 64, BN = 16;
    constexpr long ROW_BYTES = long(K) / 2;
    constexpr int GROUPS = K / GS;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long w_col = long(n_off) + long(tgx) * BN;
    const long y_col = long(out_off) + long(tgx) * BN;
    const int ra0 = int(fn_), ra1 = int(fn_) + 1;
    const int rb0 = int(fn_) + 8, rb1 = int(fn_) + 9;
    const device uchar* wl = (const device uchar*)w_q + (w_col + long(fm)) * ROW_BYTES + 8 * fn_;
    const device bfloat16_t* x0a = x + min(ra0, M - 1) * K + 16 * fm;
    const device bfloat16_t* x1a = x + min(ra1, M - 1) * K + 16 * fm;
    const device bfloat16_t* x0b = x + min(rb0, M - 1) * K + 16 * fm;
    const device bfloat16_t* x1b = x + min(rb1, M - 1) * K + 16 * fm;

    simdgroup_matrix<float, 8, 8> acc0a = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1a = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc0b = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1b = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (w_col + long(fm)) * GROUPS + g_off;

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<bfloat16_t, 8> xa0_bf = *((const device vec<bfloat16_t, 8>*)(x0a + k));
        const vec<bfloat16_t, 8> xb0_bf = *((const device vec<bfloat16_t, 8>*)(x0a + k + 8));
        const vec<bfloat16_t, 8> xa1_bf = *((const device vec<bfloat16_t, 8>*)(x1a + k));
        const vec<bfloat16_t, 8> xb1_bf = *((const device vec<bfloat16_t, 8>*)(x1a + k + 8));
        const vec<bfloat16_t, 8> ya0_bf = *((const device vec<bfloat16_t, 8>*)(x0b + k));
        const vec<bfloat16_t, 8> yb0_bf = *((const device vec<bfloat16_t, 8>*)(x0b + k + 8));
        const vec<bfloat16_t, 8> ya1_bf = *((const device vec<bfloat16_t, 8>*)(x1b + k));
        const vec<bfloat16_t, 8> yb1_bf = *((const device vec<bfloat16_t, 8>*)(x1b + k + 8));
        const int kg = k / GS;
        const uint4 wq0 = *((const device uint4*)(wl + 0 * ROW_BYTES + k / 2));
        const uint4 wq1 = *((const device uint4*)(wl + 8 * ROW_BYTES + k / 2));
        const float sc0 = float(scales[sb_base + 0 * GROUPS + kg]);
        const float bs0 = float(biases[sb_base + 0 * GROUPS + kg]);
        const float sc1 = float(scales[sb_base + 8 * GROUPS + kg]);
        const float bs1 = float(biases[sb_base + 8 * GROUPS + kg]);
        DF2_CVT_HALF8(xa0, xa0_bf);
        DF2_CVT_HALF8(xb0, xb0_bf);
        DF2_CVT_HALF8(xa1, xa1_bf);
        DF2_CVT_HALF8(xb1, xb1_bf);
        DF2_CVT_HALF8(ya0, ya0_bf);
        DF2_CVT_HALF8(yb0, yb0_bf);
        DF2_CVT_HALF8(ya1, ya1_bf);
        DF2_CVT_HALF8(yb1, yb1_bf);
        DF2_MMA_STEP_PAIR_H(acc0a, acc0b, wq0, sc0, bs0, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
        DF2_MMA_STEP_PAIR_H(acc1a, acc1b, wq1, sc1, bs1, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
    }
    if (sgid > 0) {
        part[((int(sgid) - 1) * 4 + 0) * 32 + int(lane)] = float2(acc0a.thread_elements()[0], acc0a.thread_elements()[1]);
        part[((int(sgid) - 1) * 4 + 1) * 32 + int(lane)] = float2(acc1a.thread_elements()[0], acc1a.thread_elements()[1]);
        part[((int(sgid) - 1) * 4 + 2) * 32 + int(lane)] = float2(acc0b.thread_elements()[0], acc0b.thread_elements()[1]);
        part[((int(sgid) - 1) * 4 + 3) * 32 + int(lane)] = float2(acc1b.thread_elements()[0], acc1b.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float2 t0a = float2(acc0a.thread_elements()[0], acc0a.thread_elements()[1]);
        float2 t1a = float2(acc1a.thread_elements()[0], acc1a.thread_elements()[1]);
        float2 t0b = float2(acc0b.thread_elements()[0], acc0b.thread_elements()[1]);
        float2 t1b = float2(acc1b.thread_elements()[0], acc1b.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            t0a += part[(wk * 4 + 0) * 32 + int(lane)];
            t1a += part[(wk * 4 + 1) * 32 + int(lane)];
            t0b += part[(wk * 4 + 2) * 32 + int(lane)];
            t1b += part[(wk * 4 + 3) * 32 + int(lane)];
        }
        if (ra0 < M) { y[long(ra0) * long(out_stride) + y_col + 0 + long(fm)] = OutT(t0a.x); y[long(ra0) * long(out_stride) + y_col + 8 + long(fm)] = OutT(t1a.x); }
        if (ra1 < M) { y[long(ra1) * long(out_stride) + y_col + 0 + long(fm)] = OutT(t0a.y); y[long(ra1) * long(out_stride) + y_col + 8 + long(fm)] = OutT(t1a.y); }
        if (rb0 < M) { y[long(rb0) * long(out_stride) + y_col + 0 + long(fm)] = OutT(t0b.x); y[long(rb0) * long(out_stride) + y_col + 8 + long(fm)] = OutT(t1b.x); }
        if (rb1 < M) { y[long(rb1) * long(out_stride) + y_col + 0 + long(fm)] = OutT(t0b.y); y[long(rb1) * long(out_stride) + y_col + 8 + long(fm)] = OutT(t1b.y); }
    }
}

kernel void df2_qmm_k2048_m16(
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
    df2_mma_bn16_m16_impl<2048, 8, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

// Fused Q+K+V Q4 MMA projection for K=2048, M<=8 (BN=32, WK=8)
kernel void df2_qkv_qmm_k2048(
    const device bfloat16_t* x       [[buffer(0)]],
    const device uint* wq            [[buffer(1)]],
    const device bfloat16_t* sq      [[buffer(2)]],
    const device bfloat16_t* bq      [[buffer(3)]],
    const device uint* wk            [[buffer(4)]],
    const device bfloat16_t* sk      [[buffer(5)]],
    const device bfloat16_t* bk      [[buffer(6)]],
    const device uint* wv            [[buffer(7)]],
    const device bfloat16_t* sv      [[buffer(8)]],
    const device bfloat16_t* bv      [[buffer(9)]],
    device bfloat16_t* yq            [[buffer(10)]],
    device bfloat16_t* yk            [[buffer(11)]],
    device bfloat16_t* yv            [[buffer(12)]],
    constant int* dims               [[buffer(13)]], // [M, q_dim, kv_dim]
    uint sgid                        [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tgx                         [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[7 * 4 * 32];
    const int M = dims[0];
    const int q_dim = dims[1];
    const int kv_dim = dims[2];
    const uint q_tgs = uint(q_dim >> 5);
    const uint kv_tgs = uint(kv_dim >> 5);
    if (tgx < q_tgs) {
        df2_mma_bn32_impl<2048, 8, bfloat16_t>(x, wq, sq, bq, yq, part, M, q_dim, 0, 0, sgid, lane, tgx);
    } else if (tgx < q_tgs + kv_tgs) {
        df2_mma_bn32_impl<2048, 8, bfloat16_t>(x, wk, sk, bk, yk, part, M, kv_dim, 0, 0, sgid, lane, tgx - q_tgs);
    } else {
        df2_mma_bn32_impl<2048, 8, bfloat16_t>(x, wv, sv, bv, yv, part, M, kv_dim, 0, 0, sgid, lane, tgx - q_tgs - kv_tgs);
    }
}

// Fused Q+K+V Q4 MMA projection for K=2048, M<=16 pair (BN=16, WK=8)
kernel void df2_qkv_qmm_k2048_m16(
    const device bfloat16_t* x       [[buffer(0)]],
    const device uint* wq            [[buffer(1)]],
    const device bfloat16_t* sq      [[buffer(2)]],
    const device bfloat16_t* bq      [[buffer(3)]],
    const device uint* wk            [[buffer(4)]],
    const device bfloat16_t* sk      [[buffer(5)]],
    const device bfloat16_t* bk      [[buffer(6)]],
    const device uint* wv            [[buffer(7)]],
    const device bfloat16_t* sv      [[buffer(8)]],
    const device bfloat16_t* bv      [[buffer(9)]],
    device bfloat16_t* yq            [[buffer(10)]],
    device bfloat16_t* yk            [[buffer(11)]],
    device bfloat16_t* yv            [[buffer(12)]],
    constant int* dims               [[buffer(13)]], // [M, q_dim, kv_dim]
    uint sgid                        [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tgx                         [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[7 * 4 * 32];
    const int M = dims[0];
    const int q_dim = dims[1];
    const int kv_dim = dims[2];
    const uint q_tgs = uint(q_dim >> 4);
    const uint kv_tgs = uint(kv_dim >> 4);
    if (tgx < q_tgs) {
        df2_mma_bn16_m16_impl<2048, 8, bfloat16_t>(x, wq, sq, bq, yq, part, M, q_dim, 0, 0, sgid, lane, tgx);
    } else if (tgx < q_tgs + kv_tgs) {
        df2_mma_bn16_m16_impl<2048, 8, bfloat16_t>(x, wk, sk, bk, yk, part, M, kv_dim, 0, 0, sgid, lane, tgx - q_tgs);
    } else {
        df2_mma_bn16_m16_impl<2048, 8, bfloat16_t>(x, wv, sv, bv, yv, part, M, kv_dim, 0, 0, sgid, lane, tgx - q_tgs - kv_tgs);
    }
}

kernel void df2_qmm_k6144_m16(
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
    df2_mma_bn16_m16_impl<6144, 16, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_k5120_m16(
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
    df2_mma_bn16_m16_impl<5120, 8, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qkv_qmm_k5120_m16(
    const device bfloat16_t* x  [[buffer(0)]],
    const device uint* wq       [[buffer(1)]],
    const device bfloat16_t* sq [[buffer(2)]],
    const device bfloat16_t* bq [[buffer(3)]],
    const device uint* wk       [[buffer(4)]],
    const device bfloat16_t* sk [[buffer(5)]],
    const device bfloat16_t* bk [[buffer(6)]],
    const device uint* wv       [[buffer(7)]],
    const device bfloat16_t* sv [[buffer(8)]],
    const device bfloat16_t* bv [[buffer(9)]],
    device bfloat16_t* yq       [[buffer(10)]],
    device bfloat16_t* yk       [[buffer(11)]],
    device bfloat16_t* yv       [[buffer(12)]],
    constant int* dims          [[buffer(13)]], // [M, q_dim, kv_dim]
    uint sgid                   [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint tgx                    [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[7 * 4 * 32];
    const int M = dims[0];
    const int q_dim = dims[1];
    const int kv_dim = dims[2];
    const uint q_tgs = uint(q_dim / 16);
    const uint kv_tgs = uint(kv_dim / 16);
    if (tgx < q_tgs) {
        df2_mma_bn16_m16_impl<5120, 8, bfloat16_t>(x, wq, sq, bq, yq, part, M, q_dim, 0, 0, sgid, lane, tgx);
    } else if (tgx < q_tgs + kv_tgs) {
        df2_mma_bn16_m16_impl<5120, 8, bfloat16_t>(x, wk, sk, bk, yk, part, M, kv_dim, 0, 0, sgid, lane, tgx - q_tgs);
    } else {
        df2_mma_bn16_m16_impl<5120, 8, bfloat16_t>(x, wv, sv, bv, yv, part, M, kv_dim, 0, 0, sgid, lane, tgx - q_tgs - kv_tgs);
    }
}

kernel void df2_qmm_k4096_m16(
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
    df2_mma_bn16_m16_impl<4096, 8, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_k17408_m16(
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
    df2_mma_bn16_m16_impl<17408, 8, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

// Muse Glimmer 1.5 DFlash2 (H=6656, I=19968, 5*H=33280, block_size=16)
kernel void df2_qmm_k6656(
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
    df2_mma_bn32_impl<6656, 8, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_k6656_f32(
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
    df2_mma_bn32_impl<6656, 8, float>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_k33280(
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
    df2_mma_bn32_impl<33280, 8, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_k6656_m16(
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
    df2_mma_bn16_m16_impl<6656, 8, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_k6656_m16_f32(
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
    df2_mma_bn16_m16_impl<6656, 8, float>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qkv_qmm_k6656_m16(
    const device bfloat16_t* x  [[buffer(0)]],
    const device uint* wq       [[buffer(1)]],
    const device bfloat16_t* sq [[buffer(2)]],
    const device bfloat16_t* bq [[buffer(3)]],
    const device uint* wk       [[buffer(4)]],
    const device bfloat16_t* sk [[buffer(5)]],
    const device bfloat16_t* bk [[buffer(6)]],
    const device uint* wv       [[buffer(7)]],
    const device bfloat16_t* sv [[buffer(8)]],
    const device bfloat16_t* bv [[buffer(9)]],
    device bfloat16_t* yq       [[buffer(10)]],
    device bfloat16_t* yk       [[buffer(11)]],
    device bfloat16_t* yv       [[buffer(12)]],
    constant int* dims          [[buffer(13)]],
    uint sgid                   [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint tgx                    [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[7 * 4 * 32];
    const int M = dims[0];
    const int q_dim = dims[1];
    const int kv_dim = dims[2];
    const uint q_tgs = uint(q_dim / 16);
    const uint kv_tgs = uint(kv_dim / 16);
    if (tgx < q_tgs) {
        df2_mma_bn16_m16_impl<6656, 8, bfloat16_t>(x, wq, sq, bq, yq, part, M, q_dim, 0, 0, sgid, lane, tgx);
    } else if (tgx < q_tgs + kv_tgs) {
        df2_mma_bn16_m16_impl<6656, 8, bfloat16_t>(x, wk, sk, bk, yk, part, M, kv_dim, 0, 0, sgid, lane, tgx - q_tgs);
    } else {
        df2_mma_bn16_m16_impl<6656, 8, bfloat16_t>(x, wv, sv, bv, yv, part, M, kv_dim, 0, 0, sgid, lane, tgx - q_tgs - kv_tgs);
    }
}

kernel void df2_qmm_k19968_m16(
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
    df2_mma_bn16_m16_impl<19968, 8, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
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
            simdgroup_matrix<bfloat16_t, 8, 8> ma, mb; \
            ma.thread_elements()[0] = bfloat16_t(fma(vx, SC, BS)); \
            ma.thread_elements()[1] = bfloat16_t(fma(vy, SC, BS)); \
            mb.thread_elements()[0] = (f < 8) ? XA0[f & 7] : XB0[f & 7]; \
            mb.thread_elements()[1] = (f < 8) ? XA1[f & 7] : XB1[f & 7]; \
            simdgroup_multiply_accumulate(ACC, ma, mb, ACC); \
        } \
    } \
} while (0)

// Dequantizes Q8 weights ONCE in bfloat16_t and reuses across both row-blocks (A: 0..7, B: 8..15).
#define DF2_MMA_STEP_Q8_PAIR(ACCA, ACCB, WLO, WHI, SC, BS, XA0, XA1, XB0, XB1, YA0, YA1, YB0, YB1) do { \
    _Pragma("unroll") \
    for (int g = 0; g < 4; ++g) { \
        const uint ql = WLO[g]; \
        const uint qh = WHI[g]; \
        _Pragma("unroll") \
        for (int i = 0; i < 4; ++i) { \
            const int f = g * 4 + i; \
            const float vx = float((ql >> (8 * i)) & 0xFFu); \
            const float vy = float((qh >> (8 * i)) & 0xFFu); \
            simdgroup_matrix<bfloat16_t, 8, 8> ma, mba, mbb; \
            ma.thread_elements()[0] = bfloat16_t(fma(vx, SC, BS)); \
            ma.thread_elements()[1] = bfloat16_t(fma(vy, SC, BS)); \
            mba.thread_elements()[0] = (f < 8) ? XA0[f & 7] : XB0[f & 7]; \
            mba.thread_elements()[1] = (f < 8) ? XA1[f & 7] : XB1[f & 7]; \
            simdgroup_multiply_accumulate(ACCA, ma, mba, ACCA); \
            mbb.thread_elements()[0] = (f < 8) ? YA0[f & 7] : YB0[f & 7]; \
            mbb.thread_elements()[1] = (f < 8) ? YA1[f & 7] : YB1[f & 7]; \
            simdgroup_multiply_accumulate(ACCB, ma, mbb, ACCB); \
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

kernel void df2_qkv_qmm_q8_k2048(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* wq [[buffer(1)]], const device bfloat16_t* sq [[buffer(2)]], const device bfloat16_t* bq [[buffer(3)]],
    const device uint* wk [[buffer(4)]], const device bfloat16_t* sk [[buffer(5)]], const device bfloat16_t* bk [[buffer(6)]],
    const device uint* wv [[buffer(7)]], const device bfloat16_t* sv [[buffer(8)]], const device bfloat16_t* bv [[buffer(9)]],
    device bfloat16_t* yq [[buffer(10)]], device bfloat16_t* yk [[buffer(11)]], device bfloat16_t* yv [[buffer(12)]],
    constant int* dims [[buffer(13)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[7 * 4 * 32];
    const int M = dims[0];
    const int q_dim = dims[1];
    const int kv_dim = dims[2];
    const uint q_tgs = uint(q_dim >> 5);
    const uint kv_tgs = uint(kv_dim >> 5);
    if (tgx < q_tgs) {
        df2_mma_bn32_q8_impl<2048, 8, bfloat16_t>(x, wq, sq, bq, yq, part, M, q_dim, 0, 0, sgid, lane, tgx);
    } else if (tgx < q_tgs + kv_tgs) {
        df2_mma_bn32_q8_impl<2048, 8, bfloat16_t>(x, wk, sk, bk, yk, part, M, kv_dim, 0, 0, sgid, lane, tgx - q_tgs);
    } else {
        df2_mma_bn32_q8_impl<2048, 8, bfloat16_t>(x, wv, sv, bv, yv, part, M, kv_dim, 0, 0, sgid, lane, tgx - q_tgs - kv_tgs);
    }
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

template <int K, int WK>
inline void df2_swiglu_q8_impl(
    const device bfloat16_t* x,
    const device uint* gw_q,
    const device bfloat16_t* gs,
    const device bfloat16_t* gb,
    const device uint* uw_q,
    const device bfloat16_t* us,
    const device bfloat16_t* ub,
    device bfloat16_t* y,
    threadgroup float2* gpart,
    threadgroup float2* upart,
    int M, int N,
    uint sgid, uint lane, uint tgx
) {
    constexpr int BK = 128, GS = 64, TN = 2, BN = 16;
    constexpr long ROW_BYTES = long(K);
    constexpr int GROUPS = K / GS;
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

kernel void df2_swiglu_q8_k2048(
    const device bfloat16_t* x [[buffer(0)]], const device uint* gw_q [[buffer(1)]],
    const device bfloat16_t* gs [[buffer(2)]], const device bfloat16_t* gb [[buffer(3)]],
    const device uint* uw_q [[buffer(4)]], const device bfloat16_t* us [[buffer(5)]],
    const device bfloat16_t* ub [[buffer(6)]], device bfloat16_t* y [[buffer(7)]],
    constant int* dims [[buffer(8)]], uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 gpart[3 * 2 * 32];
    threadgroup float2 upart[3 * 2 * 32];
    df2_swiglu_q8_impl<2048, 4>(x, gw_q, gs, gb, uw_q, us, ub, y, gpart, upart, dims[0], dims[1], sgid, lane, tgx);
}

kernel void df2_qmm_q8_k2304(
    const device bfloat16_t* x [[buffer(0)]], const device uint* w_q [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]], const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y [[buffer(4)]], constant int* dims [[buffer(5)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[8 * 4 * 32];
    df2_mma_bn32_q8_impl<2304, 9, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_q8_k2304_f32(
    const device bfloat16_t* x [[buffer(0)]], const device uint* w_q [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]], const device bfloat16_t* biases [[buffer(3)]],
    device float* y [[buffer(4)]], constant int* dims [[buffer(5)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[8 * 4 * 32];
    df2_mma_bn32_q8_impl<2304, 9, float>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_q8_k4096(
    const device bfloat16_t* x [[buffer(0)]], const device uint* w_q [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]], const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y [[buffer(4)]], constant int* dims [[buffer(5)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[7 * 4 * 32];
    df2_mma_bn32_q8_impl<4096, 8, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_q8_k6912(
    const device bfloat16_t* x [[buffer(0)]], const device uint* w_q [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]], const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y [[buffer(4)]], constant int* dims [[buffer(5)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[8 * 4 * 32];
    df2_mma_bn32_q8_impl<6912, 9, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_q8_k9216(
    const device bfloat16_t* x [[buffer(0)]], const device uint* w_q [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]], const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y [[buffer(4)]], constant int* dims [[buffer(5)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[8 * 4 * 32];
    df2_mma_bn32_q8_impl<9216, 9, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_swiglu_q8_k2304(
    const device bfloat16_t* x [[buffer(0)]], const device uint* gw_q [[buffer(1)]],
    const device bfloat16_t* gs [[buffer(2)]], const device bfloat16_t* gb [[buffer(3)]],
    const device uint* uw_q [[buffer(4)]], const device bfloat16_t* us [[buffer(5)]],
    const device bfloat16_t* ub [[buffer(6)]], device bfloat16_t* y [[buffer(7)]],
    constant int* dims [[buffer(8)]], uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 gpart[5 * 2 * 32];
    threadgroup float2 upart[5 * 2 * 32];
    df2_swiglu_q8_impl<2304, 6>(x, gw_q, gs, gb, uw_q, us, ub, y, gpart, upart, dims[0], dims[1], sgid, lane, tgx);
}

// Weight-shared M<=16 (pair 8+8) Q8 QMM: BN=16 (2 N-tiles x 2 M-tiles = 4 accs).
template <int K, int WK, typename OutT>
inline void df2_mma_bn16_q8_m16_impl(
    const device bfloat16_t* x,
    const device uint* w_q,
    const device bfloat16_t* scales,
    const device bfloat16_t* biases,
    device OutT* y,
    threadgroup float2* part,
    int M, int out_stride, int n_off, int out_off,
    uint sgid, uint lane, uint tgx
) {
    constexpr int BK = 128, GS = 64, BN = 16;
    constexpr long ROW_BYTES = long(K);
    constexpr int GROUPS = K / GS;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long w_col = long(n_off) + long(tgx) * BN;
    const long y_col = long(out_off) + long(tgx) * BN;
    const int ra0 = int(fn_), ra1 = int(fn_) + 1;
    const int rb0 = int(fn_) + 8, rb1 = int(fn_) + 9;
    const device uchar* wl = (const device uchar*)w_q + (w_col + long(fm)) * ROW_BYTES + 16 * fn_;
    const device bfloat16_t* x0a = x + min(ra0, M - 1) * K + 16 * fm;
    const device bfloat16_t* x1a = x + min(ra1, M - 1) * K + 16 * fm;
    const device bfloat16_t* x0b = x + min(rb0, M - 1) * K + 16 * fm;
    const device bfloat16_t* x1b = x + min(rb1, M - 1) * K + 16 * fm;

    simdgroup_matrix<float, 8, 8> acc0a = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1a = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc0b = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1b = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (w_col + long(fm)) * GROUPS + g_off;

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<bfloat16_t, 8> xa0 = *((const device vec<bfloat16_t, 8>*)(x0a + k));
        const vec<bfloat16_t, 8> xb0 = *((const device vec<bfloat16_t, 8>*)(x0a + k + 8));
        const vec<bfloat16_t, 8> xa1 = *((const device vec<bfloat16_t, 8>*)(x1a + k));
        const vec<bfloat16_t, 8> xb1 = *((const device vec<bfloat16_t, 8>*)(x1a + k + 8));
        const vec<bfloat16_t, 8> ya0 = *((const device vec<bfloat16_t, 8>*)(x0b + k));
        const vec<bfloat16_t, 8> yb0 = *((const device vec<bfloat16_t, 8>*)(x0b + k + 8));
        const vec<bfloat16_t, 8> ya1 = *((const device vec<bfloat16_t, 8>*)(x1b + k));
        const vec<bfloat16_t, 8> yb1 = *((const device vec<bfloat16_t, 8>*)(x1b + k + 8));
        const int kg = k / GS;
        const uint4 w0l = *((const device uint4*)(wl + 0 * ROW_BYTES + k));
        const uint4 w0h = *((const device uint4*)(wl + 0 * ROW_BYTES + k + 16));
        const uint4 w1l = *((const device uint4*)(wl + 8 * ROW_BYTES + k));
        const uint4 w1h = *((const device uint4*)(wl + 8 * ROW_BYTES + k + 16));
        const float sc0 = float(scales[sb_base + 0 * GROUPS + kg]);
        const float bs0 = float(biases[sb_base + 0 * GROUPS + kg]);
        const float sc1 = float(scales[sb_base + 8 * GROUPS + kg]);
        const float bs1 = float(biases[sb_base + 8 * GROUPS + kg]);
        DF2_MMA_STEP_Q8_PAIR(acc0a, acc0b, w0l, w0h, sc0, bs0, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
        DF2_MMA_STEP_Q8_PAIR(acc1a, acc1b, w1l, w1h, sc1, bs1, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
    }
    if (sgid > 0) {
        part[((int(sgid) - 1) * 4 + 0) * 32 + int(lane)] = float2(acc0a.thread_elements()[0], acc0a.thread_elements()[1]);
        part[((int(sgid) - 1) * 4 + 1) * 32 + int(lane)] = float2(acc1a.thread_elements()[0], acc1a.thread_elements()[1]);
        part[((int(sgid) - 1) * 4 + 2) * 32 + int(lane)] = float2(acc0b.thread_elements()[0], acc0b.thread_elements()[1]);
        part[((int(sgid) - 1) * 4 + 3) * 32 + int(lane)] = float2(acc1b.thread_elements()[0], acc1b.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float2 t0a = float2(acc0a.thread_elements()[0], acc0a.thread_elements()[1]);
        float2 t1a = float2(acc1a.thread_elements()[0], acc1a.thread_elements()[1]);
        float2 t0b = float2(acc0b.thread_elements()[0], acc0b.thread_elements()[1]);
        float2 t1b = float2(acc1b.thread_elements()[0], acc1b.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            t0a += part[(wk * 4 + 0) * 32 + int(lane)];
            t1a += part[(wk * 4 + 1) * 32 + int(lane)];
            t0b += part[(wk * 4 + 2) * 32 + int(lane)];
            t1b += part[(wk * 4 + 3) * 32 + int(lane)];
        }
        if (ra0 < M) { y[long(ra0) * long(out_stride) + y_col + 0 + long(fm)] = OutT(t0a.x); y[long(ra0) * long(out_stride) + y_col + 8 + long(fm)] = OutT(t1a.x); }
        if (ra1 < M) { y[long(ra1) * long(out_stride) + y_col + 0 + long(fm)] = OutT(t0a.y); y[long(ra1) * long(out_stride) + y_col + 8 + long(fm)] = OutT(t1a.y); }
        if (rb0 < M) { y[long(rb0) * long(out_stride) + y_col + 0 + long(fm)] = OutT(t0b.x); y[long(rb0) * long(out_stride) + y_col + 8 + long(fm)] = OutT(t1b.x); }
        if (rb1 < M) { y[long(rb1) * long(out_stride) + y_col + 0 + long(fm)] = OutT(t0b.y); y[long(rb1) * long(out_stride) + y_col + 8 + long(fm)] = OutT(t1b.y); }
    }
}

kernel void df2_qmm_k2304_m16(
    const device bfloat16_t* x [[buffer(0)]], const device uint* w_q [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]], const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y [[buffer(4)]], constant int* dims [[buffer(5)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[8 * 4 * 32];
    df2_mma_bn16_m16_impl<2304, 9, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_q8_k2048_m16(
    const device bfloat16_t* x [[buffer(0)]], const device uint* w_q [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]], const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y [[buffer(4)]], constant int* dims [[buffer(5)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[7 * 4 * 32];
    df2_mma_bn16_q8_m16_impl<2048, 8, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qkv_qmm_q8_k2048_m16(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* wq [[buffer(1)]], const device bfloat16_t* sq [[buffer(2)]], const device bfloat16_t* bq [[buffer(3)]],
    const device uint* wk [[buffer(4)]], const device bfloat16_t* sk [[buffer(5)]], const device bfloat16_t* bk [[buffer(6)]],
    const device uint* wv [[buffer(7)]], const device bfloat16_t* sv [[buffer(8)]], const device bfloat16_t* bv [[buffer(9)]],
    device bfloat16_t* yq [[buffer(10)]], device bfloat16_t* yk [[buffer(11)]], device bfloat16_t* yv [[buffer(12)]],
    constant int* dims [[buffer(13)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[7 * 4 * 32];
    const int M = dims[0];
    const int q_dim = dims[1];
    const int kv_dim = dims[2];
    const uint q_tgs = uint(q_dim >> 4);
    const uint kv_tgs = uint(kv_dim >> 4);
    if (tgx < q_tgs) {
        df2_mma_bn16_q8_m16_impl<2048, 8, bfloat16_t>(x, wq, sq, bq, yq, part, M, q_dim, 0, 0, sgid, lane, tgx);
    } else if (tgx < q_tgs + kv_tgs) {
        df2_mma_bn16_q8_m16_impl<2048, 8, bfloat16_t>(x, wk, sk, bk, yk, part, M, kv_dim, 0, 0, sgid, lane, tgx - q_tgs);
    } else {
        df2_mma_bn16_q8_m16_impl<2048, 8, bfloat16_t>(x, wv, sv, bv, yv, part, M, kv_dim, 0, 0, sgid, lane, tgx - q_tgs - kv_tgs);
    }
}

kernel void df2_qmm_q8_k6144_m16(
    const device bfloat16_t* x [[buffer(0)]], const device uint* w_q [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]], const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y [[buffer(4)]], constant int* dims [[buffer(5)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[15 * 4 * 32];
    df2_mma_bn16_q8_m16_impl<6144, 16, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_q8_k2304_m16(
    const device bfloat16_t* x [[buffer(0)]], const device uint* w_q [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]], const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y [[buffer(4)]], constant int* dims [[buffer(5)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[8 * 4 * 32];
    df2_mma_bn16_q8_m16_impl<2304, 9, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qkv_qmm_q8_k2304_m16(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* wq [[buffer(1)]], const device bfloat16_t* sq [[buffer(2)]], const device bfloat16_t* bq [[buffer(3)]],
    const device uint* wk [[buffer(4)]], const device bfloat16_t* sk [[buffer(5)]], const device bfloat16_t* bk [[buffer(6)]],
    const device uint* wv [[buffer(7)]], const device bfloat16_t* sv [[buffer(8)]], const device bfloat16_t* bv [[buffer(9)]],
    device bfloat16_t* yq [[buffer(10)]], device bfloat16_t* yk [[buffer(11)]], device bfloat16_t* yv [[buffer(12)]],
    constant int* dims [[buffer(13)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[8 * 4 * 32];
    const int M = dims[0];
    const int q_dim = dims[1];
    const int kv_dim = dims[2];
    const uint q_tgs = uint(q_dim >> 4);
    const uint kv_tgs = uint(kv_dim >> 4);
    if (tgx < q_tgs) {
        df2_mma_bn16_q8_m16_impl<2304, 9, bfloat16_t>(x, wq, sq, bq, yq, part, M, q_dim, 0, 0, sgid, lane, tgx);
    } else if (tgx < q_tgs + kv_tgs) {
        df2_mma_bn16_q8_m16_impl<2304, 9, bfloat16_t>(x, wk, sk, bk, yk, part, M, kv_dim, 0, 0, sgid, lane, tgx - q_tgs);
    } else {
        df2_mma_bn16_q8_m16_impl<2304, 9, bfloat16_t>(x, wv, sv, bv, yv, part, M, kv_dim, 0, 0, sgid, lane, tgx - q_tgs - kv_tgs);
    }
}

kernel void df2_qmm_q8_k4096_m16(
    const device bfloat16_t* x [[buffer(0)]], const device uint* w_q [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]], const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y [[buffer(4)]], constant int* dims [[buffer(5)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[8 * 4 * 32];
    df2_mma_bn16_q8_m16_impl<4096, 9, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_q8_k6912_m16(
    const device bfloat16_t* x [[buffer(0)]], const device uint* w_q [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]], const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y [[buffer(4)]], constant int* dims [[buffer(5)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[8 * 4 * 32];
    df2_mma_bn16_q8_m16_impl<6912, 9, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

// Muse Glimmer 1.5 Q8 DFlash2 (H=6656, I=19968, 5*H=33280, block_size=16, WK=8)
kernel void df2_qmm_q8_k6656(
    const device bfloat16_t* x [[buffer(0)]], const device uint* w_q [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]], const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y [[buffer(4)]], constant int* dims [[buffer(5)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[7 * 4 * 32];
    df2_mma_bn32_q8_impl<6656, 8, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_q8_k6656_f32(
    const device bfloat16_t* x [[buffer(0)]], const device uint* w_q [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]], const device bfloat16_t* biases [[buffer(3)]],
    device float* y [[buffer(4)]], constant int* dims [[buffer(5)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[7 * 4 * 32];
    df2_mma_bn32_q8_impl<6656, 8, float>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_q8_k33280(
    const device bfloat16_t* x [[buffer(0)]], const device uint* w_q [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]], const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y [[buffer(4)]], constant int* dims [[buffer(5)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[7 * 4 * 32];
    df2_mma_bn32_q8_impl<33280, 8, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_q8_k6656_m16(
    const device bfloat16_t* x [[buffer(0)]], const device uint* w_q [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]], const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y [[buffer(4)]], constant int* dims [[buffer(5)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[7 * 4 * 32];
    df2_mma_bn16_q8_m16_impl<6656, 8, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_q8_k6656_m16_f32(
    const device bfloat16_t* x [[buffer(0)]], const device uint* w_q [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]], const device bfloat16_t* biases [[buffer(3)]],
    device float* y [[buffer(4)]], constant int* dims [[buffer(5)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[7 * 4 * 32];
    df2_mma_bn16_q8_m16_impl<6656, 8, float>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qkv_qmm_q8_k6656_m16(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* wq [[buffer(1)]], const device bfloat16_t* sq [[buffer(2)]], const device bfloat16_t* bq [[buffer(3)]],
    const device uint* wk [[buffer(4)]], const device bfloat16_t* sk [[buffer(5)]], const device bfloat16_t* bk [[buffer(6)]],
    const device uint* wv [[buffer(7)]], const device bfloat16_t* sv [[buffer(8)]], const device bfloat16_t* bv [[buffer(9)]],
    device bfloat16_t* yq [[buffer(10)]], device bfloat16_t* yk [[buffer(11)]], device bfloat16_t* yv [[buffer(12)]],
    constant int* dims [[buffer(13)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[7 * 4 * 32];
    const int M = dims[0], q_dim = dims[1], kv_dim = dims[2];
    const uint q_tgs = uint(q_dim / 16), kv_tgs = uint(kv_dim / 16);
    if (tgx < q_tgs) {
        df2_mma_bn16_q8_m16_impl<6656, 8, bfloat16_t>(x, wq, sq, bq, yq, part, M, q_dim, 0, 0, sgid, lane, tgx);
    } else if (tgx < q_tgs + kv_tgs) {
        df2_mma_bn16_q8_m16_impl<6656, 8, bfloat16_t>(x, wk, sk, bk, yk, part, M, kv_dim, 0, 0, sgid, lane, tgx - q_tgs);
    } else {
        df2_mma_bn16_q8_m16_impl<6656, 8, bfloat16_t>(x, wv, sv, bv, yv, part, M, kv_dim, 0, 0, sgid, lane, tgx - q_tgs - kv_tgs);
    }
}

kernel void df2_qmm_q8_k4096_wk8_m16(
    const device bfloat16_t* x [[buffer(0)]], const device uint* w_q [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]], const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y [[buffer(4)]], constant int* dims [[buffer(5)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[7 * 4 * 32];
    df2_mma_bn16_q8_m16_impl<4096, 8, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

kernel void df2_qmm_q8_k19968_m16(
    const device bfloat16_t* x [[buffer(0)]], const device uint* w_q [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]], const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y [[buffer(4)]], constant int* dims [[buffer(5)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[7 * 4 * 32];
    df2_mma_bn16_q8_m16_impl<19968, 8, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
}

template <int K, int WK>
inline void df2_swiglu_q8_m16_impl(
    const device bfloat16_t* x, const device uint* gw_q,
    const device bfloat16_t* gs, const device bfloat16_t* gb,
    const device uint* uw_q, const device bfloat16_t* us,
    const device bfloat16_t* ub, device bfloat16_t* y,
    threadgroup float2* gpart, threadgroup float2* upart,
    int M, int N, uint sgid, uint lane, uint tgx
) {
    constexpr int BK = 128, GS = 64, BN = 8;
    constexpr long ROW_BYTES = long(K);
    constexpr int GROUPS = K / GS;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long y_col = long(tgx) * BN;
    const int ra0 = int(fn_), ra1 = int(fn_) + 1;
    const int rb0 = int(fn_) + 8, rb1 = int(fn_) + 9;
    const device uchar* gwl = (const device uchar*)gw_q + (y_col + long(fm)) * ROW_BYTES + 16 * fn_;
    const device uchar* uwl = (const device uchar*)uw_q + (y_col + long(fm)) * ROW_BYTES + 16 * fn_;
    const device bfloat16_t* x0a = x + min(ra0, M - 1) * K + 16 * fm;
    const device bfloat16_t* x1a = x + min(ra1, M - 1) * K + 16 * fm;
    const device bfloat16_t* x0b = x + min(rb0, M - 1) * K + 16 * fm;
    const device bfloat16_t* x1b = x + min(rb1, M - 1) * K + 16 * fm;

    simdgroup_matrix<float, 8, 8> ga = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> gb_ = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> ua = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> ub_ = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (y_col + long(fm)) * GROUPS + g_off;

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<bfloat16_t, 8> xa0 = *((const device vec<bfloat16_t, 8>*)(x0a + k));
        const vec<bfloat16_t, 8> xb0 = *((const device vec<bfloat16_t, 8>*)(x0a + k + 8));
        const vec<bfloat16_t, 8> xa1 = *((const device vec<bfloat16_t, 8>*)(x1a + k));
        const vec<bfloat16_t, 8> xb1 = *((const device vec<bfloat16_t, 8>*)(x1a + k + 8));
        const vec<bfloat16_t, 8> ya0 = *((const device vec<bfloat16_t, 8>*)(x0b + k));
        const vec<bfloat16_t, 8> yb0 = *((const device vec<bfloat16_t, 8>*)(x0b + k + 8));
        const vec<bfloat16_t, 8> ya1 = *((const device vec<bfloat16_t, 8>*)(x1b + k));
        const vec<bfloat16_t, 8> yb1 = *((const device vec<bfloat16_t, 8>*)(x1b + k + 8));
        const int kg = k / GS;
        const uint4 gwl0 = *((const device uint4*)(gwl + k));
        const uint4 gwh0 = *((const device uint4*)(gwl + k + 16));
        const uint4 uwl0 = *((const device uint4*)(uwl + k));
        const uint4 uwh0 = *((const device uint4*)(uwl + k + 16));
        const float gsc = float(gs[sb_base + kg]);
        const float gbs = float(gb[sb_base + kg]);
        const float usc = float(us[sb_base + kg]);
        const float ubs = float(ub[sb_base + kg]);
        DF2_MMA_STEP_Q8_PAIR(ga, gb_, gwl0, gwh0, gsc, gbs, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
        DF2_MMA_STEP_Q8_PAIR(ua, ub_, uwl0, uwh0, usc, ubs, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
    }
    if (sgid > 0) {
        gpart[((int(sgid) - 1) * 2 + 0) * 32 + int(lane)] = float2(ga.thread_elements()[0], ga.thread_elements()[1]);
        gpart[((int(sgid) - 1) * 2 + 1) * 32 + int(lane)] = float2(gb_.thread_elements()[0], gb_.thread_elements()[1]);
        upart[((int(sgid) - 1) * 2 + 0) * 32 + int(lane)] = float2(ua.thread_elements()[0], ua.thread_elements()[1]);
        upart[((int(sgid) - 1) * 2 + 1) * 32 + int(lane)] = float2(ub_.thread_elements()[0], ub_.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float2 gta = float2(ga.thread_elements()[0], ga.thread_elements()[1]);
        float2 gtb = float2(gb_.thread_elements()[0], gb_.thread_elements()[1]);
        float2 uta = float2(ua.thread_elements()[0], ua.thread_elements()[1]);
        float2 utb = float2(ub_.thread_elements()[0], ub_.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            gta += gpart[(wk * 2 + 0) * 32 + int(lane)];
            gtb += gpart[(wk * 2 + 1) * 32 + int(lane)];
            uta += upart[(wk * 2 + 0) * 32 + int(lane)];
            utb += upart[(wk * 2 + 1) * 32 + int(lane)];
        }
        float2 oa = (gta / (1.0f + exp(-gta))) * uta;
        float2 ob = (gtb / (1.0f + exp(-gtb))) * utb;
        if (ra0 < M) y[long(ra0) * N + y_col + long(fm)] = bfloat16_t(oa.x);
        if (ra1 < M) y[long(ra1) * N + y_col + long(fm)] = bfloat16_t(oa.y);
        if (rb0 < M) y[long(rb0) * N + y_col + long(fm)] = bfloat16_t(ob.x);
        if (rb1 < M) y[long(rb1) * N + y_col + long(fm)] = bfloat16_t(ob.y);
    }
}

kernel void df2_swiglu_q8_k6656_m16(
    const device bfloat16_t* x [[buffer(0)]], const device uint* gw_q [[buffer(1)]],
    const device bfloat16_t* gs [[buffer(2)]], const device bfloat16_t* gb [[buffer(3)]],
    const device uint* uw_q [[buffer(4)]], const device bfloat16_t* us [[buffer(5)]],
    const device bfloat16_t* ub [[buffer(6)]], device bfloat16_t* y [[buffer(7)]],
    constant int* dims [[buffer(8)]], uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 gpart[7 * 2 * 32];
    threadgroup float2 upart[7 * 2 * 32];
    df2_swiglu_q8_m16_impl<6656, 8>(x, gw_q, gs, gb, uw_q, us, ub, y, gpart, upart, dims[0], dims[1], sgid, lane, tgx);
}

kernel void df2_swiglu_q8_k2048_m16(
    const device bfloat16_t* x [[buffer(0)]], const device uint* gw_q [[buffer(1)]],
    const device bfloat16_t* gs [[buffer(2)]], const device bfloat16_t* gb [[buffer(3)]],
    const device uint* uw_q [[buffer(4)]], const device bfloat16_t* us [[buffer(5)]],
    const device bfloat16_t* ub [[buffer(6)]], device bfloat16_t* y [[buffer(7)]],
    constant int* dims [[buffer(8)]], uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    threadgroup float2 gpart[3 * 2 * 32];
    threadgroup float2 upart[3 * 2 * 32];
    df2_swiglu_q8_m16_impl<2048, 4>(x, gw_q, gs, gb, uw_q, us, ub, y, gpart, upart, dims[0], dims[1], sgid, lane, tgx);
}

kernel void df2_swiglu_q8_k2304_m16(
    const device bfloat16_t* x [[buffer(0)]], const device uint* gw_q [[buffer(1)]],
    const device bfloat16_t* gs [[buffer(2)]], const device bfloat16_t* gb [[buffer(3)]],
    const device uint* uw_q [[buffer(4)]], const device bfloat16_t* us [[buffer(5)]],
    const device bfloat16_t* ub [[buffer(6)]], device bfloat16_t* y [[buffer(7)]],
    constant int* dims [[buffer(8)]], uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tgx [[threadgroup_position_in_grid]]
) {
    constexpr int K = 2304, WK = 6, BK = 128, GS = 64, BN = 8;
    constexpr long ROW_BYTES = long(K);
    constexpr int GROUPS = K / GS;
    const int M = dims[0];
    const int N = dims[1];
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long y_col = long(tgx) * BN;
    const int ra0 = int(fn_), ra1 = int(fn_) + 1;
    const int rb0 = int(fn_) + 8, rb1 = int(fn_) + 9;
    const device uchar* gwl = (const device uchar*)gw_q + (y_col + long(fm)) * ROW_BYTES + 16 * fn_;
    const device uchar* uwl = (const device uchar*)uw_q + (y_col + long(fm)) * ROW_BYTES + 16 * fn_;
    const device bfloat16_t* x0a = x + min(ra0, M - 1) * K + 16 * fm;
    const device bfloat16_t* x1a = x + min(ra1, M - 1) * K + 16 * fm;
    const device bfloat16_t* x0b = x + min(rb0, M - 1) * K + 16 * fm;
    const device bfloat16_t* x1b = x + min(rb1, M - 1) * K + 16 * fm;

    simdgroup_matrix<float, 8, 8> ga = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> gb_ = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> ua = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> ub_ = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (y_col + long(fm)) * GROUPS + g_off;

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<bfloat16_t, 8> xa0 = *((const device vec<bfloat16_t, 8>*)(x0a + k));
        const vec<bfloat16_t, 8> xb0 = *((const device vec<bfloat16_t, 8>*)(x0a + k + 8));
        const vec<bfloat16_t, 8> xa1 = *((const device vec<bfloat16_t, 8>*)(x1a + k));
        const vec<bfloat16_t, 8> xb1 = *((const device vec<bfloat16_t, 8>*)(x1a + k + 8));
        const vec<bfloat16_t, 8> ya0 = *((const device vec<bfloat16_t, 8>*)(x0b + k));
        const vec<bfloat16_t, 8> yb0 = *((const device vec<bfloat16_t, 8>*)(x0b + k + 8));
        const vec<bfloat16_t, 8> ya1 = *((const device vec<bfloat16_t, 8>*)(x1b + k));
        const vec<bfloat16_t, 8> yb1 = *((const device vec<bfloat16_t, 8>*)(x1b + k + 8));
        const int kg = k / GS;
        const uint4 gwl0 = *((const device uint4*)(gwl + k));
        const uint4 gwh0 = *((const device uint4*)(gwl + k + 16));
        const uint4 uwl0 = *((const device uint4*)(uwl + k));
        const uint4 uwh0 = *((const device uint4*)(uwl + k + 16));
        const float gsc = float(gs[sb_base + kg]);
        const float gbs = float(gb[sb_base + kg]);
        const float usc = float(us[sb_base + kg]);
        const float ubs = float(ub[sb_base + kg]);
        DF2_MMA_STEP_Q8_PAIR(ga, gb_, gwl0, gwh0, gsc, gbs, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
        DF2_MMA_STEP_Q8_PAIR(ua, ub_, uwl0, uwh0, usc, ubs, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
    }
    threadgroup float2 gpart[(WK - 1) * 2 * 32];
    threadgroup float2 upart[(WK - 1) * 2 * 32];
    if (sgid > 0) {
        gpart[((int(sgid) - 1) * 2 + 0) * 32 + int(lane)] = float2(ga.thread_elements()[0], ga.thread_elements()[1]);
        gpart[((int(sgid) - 1) * 2 + 1) * 32 + int(lane)] = float2(gb_.thread_elements()[0], gb_.thread_elements()[1]);
        upart[((int(sgid) - 1) * 2 + 0) * 32 + int(lane)] = float2(ua.thread_elements()[0], ua.thread_elements()[1]);
        upart[((int(sgid) - 1) * 2 + 1) * 32 + int(lane)] = float2(ub_.thread_elements()[0], ub_.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float2 gta = float2(ga.thread_elements()[0], ga.thread_elements()[1]);
        float2 gtb = float2(gb_.thread_elements()[0], gb_.thread_elements()[1]);
        float2 uta = float2(ua.thread_elements()[0], ua.thread_elements()[1]);
        float2 utb = float2(ub_.thread_elements()[0], ub_.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            gta += gpart[(wk * 2 + 0) * 32 + int(lane)];
            gtb += gpart[(wk * 2 + 1) * 32 + int(lane)];
            uta += upart[(wk * 2 + 0) * 32 + int(lane)];
            utb += upart[(wk * 2 + 1) * 32 + int(lane)];
        }
        float2 oa = (gta / (1.0f + exp(-gta))) * uta;
        float2 ob = (gtb / (1.0f + exp(-gtb))) * utb;
        if (ra0 < M) y[long(ra0) * N + y_col + long(fm)] = bfloat16_t(oa.x);
        if (ra1 < M) y[long(ra1) * N + y_col + long(fm)] = bfloat16_t(oa.y);
        if (rb0 < M) y[long(rb0) * N + y_col + long(fm)] = bfloat16_t(ob.x);
        if (rb1 < M) y[long(rb1) * N + y_col + long(fm)] = bfloat16_t(ob.y);
    }
}

// BN=16, WK=16 for o_proj (K=4096, N=5120)
kernel void df2_qmm_k4096(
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
    threadgroup float2 part[7 * 4 * 32];
    df2_mma_bn32_impl<4096, 8, bfloat16_t>(x, w_q, scales, biases, y, part, dims[0], dims[1], dims[2], dims[3], sgid, lane, tgx);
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
        const vec<bfloat16_t, 8> xa0_bf = *((const device vec<bfloat16_t, 8>*)(x0 + k));
        const vec<bfloat16_t, 8> xb0_bf = *((const device vec<bfloat16_t, 8>*)(x0 + k + 8));
        const vec<bfloat16_t, 8> xa1_bf = *((const device vec<bfloat16_t, 8>*)(x1 + k));
        const vec<bfloat16_t, 8> xb1_bf = *((const device vec<bfloat16_t, 8>*)(x1 + k + 8));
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
        DF2_CVT_HALF8(xa0, xa0_bf);
        DF2_CVT_HALF8(xb0, xb0_bf);
        DF2_CVT_HALF8(xa1, xa1_bf);
        DF2_CVT_HALF8(xb1, xb1_bf);
        DF2_MMA_STEP_H(gacc0, gwq0, gsc0, gbs0, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP_H(gacc1, gwq1, gsc1, gbs1, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP_H(uacc0, uwq0, usc0, ubs0, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP_H(uacc1, uwq1, usc1, ubs1, xa0, xa1, xb0, xb1);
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
        const vec<bfloat16_t, 8> xa0_bf = *((const device vec<bfloat16_t, 8>*)(x0 + k));
        const vec<bfloat16_t, 8> xb0_bf = *((const device vec<bfloat16_t, 8>*)(x0 + k + 8));
        const vec<bfloat16_t, 8> xa1_bf = *((const device vec<bfloat16_t, 8>*)(x1 + k));
        const vec<bfloat16_t, 8> xb1_bf = *((const device vec<bfloat16_t, 8>*)(x1 + k + 8));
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
        DF2_CVT_HALF8(xa0, xa0_bf);
        DF2_CVT_HALF8(xb0, xb0_bf);
        DF2_CVT_HALF8(xa1, xa1_bf);
        DF2_CVT_HALF8(xb1, xb1_bf);
        DF2_MMA_STEP_H(gacc0, gwq0, gsc0, gbs0, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP_H(gacc1, gwq1, gsc1, gbs1, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP_H(uacc0, uwq0, usc0, ubs0, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP_H(uacc1, uwq1, usc1, ubs1, xa0, xa1, xb0, xb1);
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

// Weight-shared M<=16 (pair 8+8) Fused SwiGLU: BN=8 (1 N-tile x 2 M-tiles x gate+up = 4 accs), WK=4, K=2048.
kernel void df2_swiglu_k2048_m16(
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
    constexpr int K = 2048, WK = 4, BK = 128, GS = 64, BN = 8;
    constexpr long ROW_BYTES = long(K) / 2;
    constexpr int GROUPS = K / GS;
    const int M = dims[0], N = dims[1];
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long y_col = long(tgx) * BN;
    const int ra0 = int(fn_), ra1 = int(fn_) + 1;
    const int rb0 = int(fn_) + 8, rb1 = int(fn_) + 9;
    const device uchar* gwl = (const device uchar*)gw_q + (y_col + long(fm)) * ROW_BYTES + 8 * fn_;
    const device uchar* uwl = (const device uchar*)uw_q + (y_col + long(fm)) * ROW_BYTES + 8 * fn_;
    const device bfloat16_t* x0a = x + min(ra0, M - 1) * K + 16 * fm;
    const device bfloat16_t* x1a = x + min(ra1, M - 1) * K + 16 * fm;
    const device bfloat16_t* x0b = x + min(rb0, M - 1) * K + 16 * fm;
    const device bfloat16_t* x1b = x + min(rb1, M - 1) * K + 16 * fm;

    simdgroup_matrix<float, 8, 8> ga = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> ua = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> gb_acc = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> ub_acc = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (y_col + long(fm)) * GROUPS + g_off;

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<bfloat16_t, 8> xa0_bf = *((const device vec<bfloat16_t, 8>*)(x0a + k));
        const vec<bfloat16_t, 8> xb0_bf = *((const device vec<bfloat16_t, 8>*)(x0a + k + 8));
        const vec<bfloat16_t, 8> xa1_bf = *((const device vec<bfloat16_t, 8>*)(x1a + k));
        const vec<bfloat16_t, 8> xb1_bf = *((const device vec<bfloat16_t, 8>*)(x1a + k + 8));
        const vec<bfloat16_t, 8> ya0_bf = *((const device vec<bfloat16_t, 8>*)(x0b + k));
        const vec<bfloat16_t, 8> yb0_bf = *((const device vec<bfloat16_t, 8>*)(x0b + k + 8));
        const vec<bfloat16_t, 8> ya1_bf = *((const device vec<bfloat16_t, 8>*)(x1b + k));
        const vec<bfloat16_t, 8> yb1_bf = *((const device vec<bfloat16_t, 8>*)(x1b + k + 8));
        const int kg = k / GS;
        const uint4 gwq0 = *((const device uint4*)(gwl + k / 2));
        const uint4 uwq0 = *((const device uint4*)(uwl + k / 2));
        const float gsc0 = float(gs[sb_base + kg]);
        const float gbs0 = float(gb[sb_base + kg]);
        const float usc0 = float(us[sb_base + kg]);
        const float ubs0 = float(ub[sb_base + kg]);
        DF2_CVT_HALF8(xa0, xa0_bf);
        DF2_CVT_HALF8(xb0, xb0_bf);
        DF2_CVT_HALF8(xa1, xa1_bf);
        DF2_CVT_HALF8(xb1, xb1_bf);
        DF2_CVT_HALF8(ya0, ya0_bf);
        DF2_CVT_HALF8(yb0, yb0_bf);
        DF2_CVT_HALF8(ya1, ya1_bf);
        DF2_CVT_HALF8(yb1, yb1_bf);
        DF2_MMA_STEP_PAIR_H(ga, gb_acc, gwq0, gsc0, gbs0, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
        DF2_MMA_STEP_PAIR_H(ua, ub_acc, uwq0, usc0, ubs0, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
    }
    threadgroup float2 gpart[3 * 2 * 32];
    threadgroup float2 upart[3 * 2 * 32];
    if (sgid > 0) {
        gpart[((int(sgid) - 1) * 2 + 0) * 32 + int(lane)] = float2(ga.thread_elements()[0], ga.thread_elements()[1]);
        gpart[((int(sgid) - 1) * 2 + 1) * 32 + int(lane)] = float2(gb_acc.thread_elements()[0], gb_acc.thread_elements()[1]);
        upart[((int(sgid) - 1) * 2 + 0) * 32 + int(lane)] = float2(ua.thread_elements()[0], ua.thread_elements()[1]);
        upart[((int(sgid) - 1) * 2 + 1) * 32 + int(lane)] = float2(ub_acc.thread_elements()[0], ub_acc.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float2 gta = float2(ga.thread_elements()[0], ga.thread_elements()[1]);
        float2 gtb = float2(gb_acc.thread_elements()[0], gb_acc.thread_elements()[1]);
        float2 uta = float2(ua.thread_elements()[0], ua.thread_elements()[1]);
        float2 utb = float2(ub_acc.thread_elements()[0], ub_acc.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            gta += gpart[(wk * 2 + 0) * 32 + int(lane)];
            gtb += gpart[(wk * 2 + 1) * 32 + int(lane)];
            uta += upart[(wk * 2 + 0) * 32 + int(lane)];
            utb += upart[(wk * 2 + 1) * 32 + int(lane)];
        }
        float2 oa = (gta / (1.0f + exp(-gta))) * uta;
        float2 ob = (gtb / (1.0f + exp(-gtb))) * utb;
        if (ra0 < M) y[long(ra0) * N + y_col + long(fm)] = bfloat16_t(oa.x);
        if (ra1 < M) y[long(ra1) * N + y_col + long(fm)] = bfloat16_t(oa.y);
        if (rb0 < M) y[long(rb0) * N + y_col + long(fm)] = bfloat16_t(ob.x);
        if (rb1 < M) y[long(rb1) * N + y_col + long(fm)] = bfloat16_t(ob.y);
    }
}

// Weight-shared M<=16 Fused SwiGLU template: BN=8, WK=8
template <int K, int WK>
inline void df2_swiglu_m16_impl(
    const device bfloat16_t* x,
    const device uint* gw_q,
    const device bfloat16_t* gs,
    const device bfloat16_t* gb,
    const device uint* uw_q,
    const device bfloat16_t* us,
    const device bfloat16_t* ub,
    device bfloat16_t* y,
    threadgroup float2* gpart,
    threadgroup float2* upart,
    int M, int N,
    uint sgid, uint lane, uint tgx
) {
    constexpr int BK = 128, GS = 64, BN = 8;
    constexpr long ROW_BYTES = long(K) / 2;
    constexpr int GROUPS = K / GS;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long y_col = long(tgx) * BN;
    const int ra0 = int(fn_), ra1 = int(fn_) + 1;
    const int rb0 = int(fn_) + 8, rb1 = int(fn_) + 9;
    const device uchar* gwl = (const device uchar*)gw_q + (y_col + long(fm)) * ROW_BYTES + 8 * fn_;
    const device uchar* uwl = (const device uchar*)uw_q + (y_col + long(fm)) * ROW_BYTES + 8 * fn_;
    const device bfloat16_t* x0a = x + min(ra0, M - 1) * K + 16 * fm;
    const device bfloat16_t* x1a = x + min(ra1, M - 1) * K + 16 * fm;
    const device bfloat16_t* x0b = x + min(rb0, M - 1) * K + 16 * fm;
    const device bfloat16_t* x1b = x + min(rb1, M - 1) * K + 16 * fm;

    simdgroup_matrix<float, 8, 8> ga = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> ua = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> gb_acc = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> ub_acc = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (y_col + long(fm)) * GROUPS + g_off;

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<bfloat16_t, 8> xa0_bf = *((const device vec<bfloat16_t, 8>*)(x0a + k));
        const vec<bfloat16_t, 8> xb0_bf = *((const device vec<bfloat16_t, 8>*)(x0a + k + 8));
        const vec<bfloat16_t, 8> xa1_bf = *((const device vec<bfloat16_t, 8>*)(x1a + k));
        const vec<bfloat16_t, 8> xb1_bf = *((const device vec<bfloat16_t, 8>*)(x1a + k + 8));
        const vec<bfloat16_t, 8> ya0_bf = *((const device vec<bfloat16_t, 8>*)(x0b + k));
        const vec<bfloat16_t, 8> yb0_bf = *((const device vec<bfloat16_t, 8>*)(x0b + k + 8));
        const vec<bfloat16_t, 8> ya1_bf = *((const device vec<bfloat16_t, 8>*)(x1b + k));
        const vec<bfloat16_t, 8> yb1_bf = *((const device vec<bfloat16_t, 8>*)(x1b + k + 8));
        const int kg = k / GS;
        const uint4 gwq0 = *((const device uint4*)(gwl + k / 2));
        const uint4 uwq0 = *((const device uint4*)(uwl + k / 2));
        const float gsc0 = float(gs[sb_base + kg]);
        const float gbs0 = float(gb[sb_base + kg]);
        const float usc0 = float(us[sb_base + kg]);
        const float ubs0 = float(ub[sb_base + kg]);
        DF2_CVT_HALF8(xa0, xa0_bf);
        DF2_CVT_HALF8(xb0, xb0_bf);
        DF2_CVT_HALF8(xa1, xa1_bf);
        DF2_CVT_HALF8(xb1, xb1_bf);
        DF2_CVT_HALF8(ya0, ya0_bf);
        DF2_CVT_HALF8(yb0, yb0_bf);
        DF2_CVT_HALF8(ya1, ya1_bf);
        DF2_CVT_HALF8(yb1, yb1_bf);
        DF2_MMA_STEP_PAIR_H(ga, gb_acc, gwq0, gsc0, gbs0, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
        DF2_MMA_STEP_PAIR_H(ua, ub_acc, uwq0, usc0, ubs0, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
    }
    if (sgid > 0) {
        gpart[((int(sgid) - 1) * 2 + 0) * 32 + int(lane)] = float2(ga.thread_elements()[0], ga.thread_elements()[1]);
        gpart[((int(sgid) - 1) * 2 + 1) * 32 + int(lane)] = float2(gb_acc.thread_elements()[0], gb_acc.thread_elements()[1]);
        upart[((int(sgid) - 1) * 2 + 0) * 32 + int(lane)] = float2(ua.thread_elements()[0], ua.thread_elements()[1]);
        upart[((int(sgid) - 1) * 2 + 1) * 32 + int(lane)] = float2(ub_acc.thread_elements()[0], ub_acc.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float2 gta = float2(ga.thread_elements()[0], ga.thread_elements()[1]);
        float2 gtb = float2(gb_acc.thread_elements()[0], gb_acc.thread_elements()[1]);
        float2 uta = float2(ua.thread_elements()[0], ua.thread_elements()[1]);
        float2 utb = float2(ub_acc.thread_elements()[0], ub_acc.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            gta += gpart[(wk * 2 + 0) * 32 + int(lane)];
            gtb += gpart[(wk * 2 + 1) * 32 + int(lane)];
            uta += upart[(wk * 2 + 0) * 32 + int(lane)];
            utb += upart[(wk * 2 + 1) * 32 + int(lane)];
        }
        float2 oa = (gta / (1.0f + exp(-gta))) * uta;
        float2 ob = (gtb / (1.0f + exp(-gtb))) * utb;
        if (ra0 < M) y[long(ra0) * N + y_col + long(fm)] = bfloat16_t(oa.x);
        if (ra1 < M) y[long(ra1) * N + y_col + long(fm)] = bfloat16_t(oa.y);
        if (rb0 < M) y[long(rb0) * N + y_col + long(fm)] = bfloat16_t(ob.x);
        if (rb1 < M) y[long(rb1) * N + y_col + long(fm)] = bfloat16_t(ob.y);
    }
}

kernel void df2_swiglu_k5120_m16(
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
    threadgroup float2 gpart[7 * 2 * 32];
    threadgroup float2 upart[7 * 2 * 32];
    df2_swiglu_m16_impl<5120, 8>(x, gw_q, gs, gb, uw_q, us, ub, y, gpart, upart, dims[0], dims[1], sgid, lane, tgx);
}

kernel void df2_swiglu_k6656_m16(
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
    threadgroup float2 gpart[7 * 2 * 32];
    threadgroup float2 upart[7 * 2 * 32];
    df2_swiglu_m16_impl<6656, 8>(x, gw_q, gs, gb, uw_q, us, ub, y, gpart, upart, dims[0], dims[1], sgid, lane, tgx);
}

// Fused SwiGLU: silu(x @ gate^T) * (x @ up^T), BN=16, WK=6, K=2304 (Inkling-2-Mini DFlash2)
kernel void df2_swiglu_k2304(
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
    constexpr int K = 2304, WK = 6, BK = 128, GS = 64, TN = 2, BN = 16;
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
        const vec<bfloat16_t, 8> xa0_bf = *((const device vec<bfloat16_t, 8>*)(x0 + k));
        const vec<bfloat16_t, 8> xb0_bf = *((const device vec<bfloat16_t, 8>*)(x0 + k + 8));
        const vec<bfloat16_t, 8> xa1_bf = *((const device vec<bfloat16_t, 8>*)(x1 + k));
        const vec<bfloat16_t, 8> xb1_bf = *((const device vec<bfloat16_t, 8>*)(x1 + k + 8));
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
        DF2_CVT_HALF8(xa0, xa0_bf);
        DF2_CVT_HALF8(xb0, xb0_bf);
        DF2_CVT_HALF8(xa1, xa1_bf);
        DF2_CVT_HALF8(xb1, xb1_bf);
        DF2_MMA_STEP_H(gacc0, gwq0, gsc0, gbs0, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP_H(gacc1, gwq1, gsc1, gbs1, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP_H(uacc0, uwq0, usc0, ubs0, xa0, xa1, xb0, xb1);
        DF2_MMA_STEP_H(uacc1, uwq1, usc1, ubs1, xa0, xa1, xb0, xb1);
    }
    threadgroup float2 gpart[5 * 2 * 32];
    threadgroup float2 upart[5 * 2 * 32];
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
    const device bfloat16_t* x    [[buffer(0)]], // [S*L, H]
    const device bfloat16_t* dyn  [[buffer(1)]], // [S*L, 2*KS*G]
    const device bfloat16_t* base [[buffer(2)]], // [2, KS, H]
    device bfloat16_t* out        [[buffer(3)]], // [S*L, H]
    constant uint* params         [[buffer(4)]], // [L, H, KS, GS, G]
    uint3 gid                     [[thread_position_in_grid]]
) {
    const uint h = gid.x;
    const uint t = gid.y;
    const uint slot = gid.z;
    const uint L = params[0];
    const uint H = params[1];
    const uint KS = params[2];
    const uint GS = params[3];
    const uint G = params[4] & 0xFFFFu;
    const uint out_is_f16 = (params[4] >> 16u) & 1u;
    const uint in_is_f16 = (params[4] >> 17u) & 1u;
    if (h >= H || t >= L) return;
    const uint g = h / GS;
    const uint row_off = slot * L;
    const uint dyn_base = (row_off + t) * (2u * KS * G); // SET_IDX = 0
    float acc = 0.0f;
    for (uint o = 0; o < KS; ++o) {
        if (t >= o) {
            bfloat16_t bv = base[o * H + h];
            bfloat16_t dv = dyn[dyn_base + o * G + g];
            const float xv = (in_is_f16 != 0u)
                ? float(((const device half*)x)[(row_off + t - o) * H + h])
                : float(x[(row_off + t - o) * H + h]);
            bfloat16_t kv = bfloat16_t(float(bv) + float(dv));
            acc += float(bfloat16_t(float(kv) * xv));
        }
    }
    if (out_is_f16 != 0u) {
        ((device half*)out)[(row_off + t) * H + h] = half(acc);
    } else {
        out[(row_off + t) * H + h] = bfloat16_t(acc);
    }
}

kernel void df2_conv_finish_add(
    const device bfloat16_t* x    [[buffer(0)]], // [S*L, H]
    const device bfloat16_t* dyn  [[buffer(1)]], // [S*L, 2*KS*G]
    const device bfloat16_t* base [[buffer(2)]], // [2, KS, H]
    device bfloat16_t* res        [[buffer(3)]], // [S*L, H] in-place residual add
    constant uint* params         [[buffer(4)]], // [L, H, KS, GS, G]
    uint3 gid                     [[thread_position_in_grid]]
) {
    const uint h = gid.x;
    const uint t = gid.y;
    const uint slot = gid.z;
    const uint L = params[0];
    const uint H = params[1];
    const uint KS = params[2];
    const uint GS = params[3];
    const uint G = params[4];
    if (h >= H || t >= L) return;
    const uint g = h / GS;
    const uint row_off = slot * L;
    const uint dyn_base = (row_off + t) * (2u * KS * G) + KS * G; // SET_IDX = 1
    const uint base_off = KS * H + h;
    float acc = 0.0f;
    for (uint o = 0; o < KS; ++o) {
        if (t >= o) {
            bfloat16_t bv = base[base_off + o * H];
            bfloat16_t dv = dyn[dyn_base + o * G + g];
            bfloat16_t xv = x[(row_off + t - o) * H + h];
            bfloat16_t kv = bfloat16_t(float(bv) + float(dv));
            acc += float(bfloat16_t(float(kv) * float(xv)));
        }
    }
    const uint idx = (row_off + t) * H + h;
    res[idx] = bfloat16_t(float(res[idx]) + float(bfloat16_t(acc)));
}

// Fused conv_finish_add + RMSNorm (Grid: (1, L, slots), TG: (1024, 1, 1)).
// Eliminates 10 full GPU barriers & buf_h DRAM round-trips per 5-layer DFlash2 draft.
kernel void df2_conv_finish_add_rmsnorm(
    const device bfloat16_t* x    [[buffer(0)]], // [S*L, H]
    const device bfloat16_t* dyn  [[buffer(1)]], // [S*L, 2*KS*G]
    const device bfloat16_t* base [[buffer(2)]], // [2, KS, H]
    device bfloat16_t* res        [[buffer(3)]], // [S*L, H] in-place residual add
    const device float* w         [[buffer(4)]], // [H] rmsnorm weight
    device bfloat16_t* normed     [[buffer(5)]], // [S*(L-row_skip), H]
    constant uint* params         [[buffer(6)]], // [L, H, KS, GS, G, eps_bits, row_skip]
    uint tid                      [[thread_index_in_threadgroup]],
    uint3 tgid                    [[threadgroup_position_in_grid]]
) {
    const uint t = tgid.y;
    const uint slot = tgid.z;
    const uint L = params[0];
    const uint H = params[1];
    const uint KS = params[2];
    const uint GS = params[3];
    const uint G = params[4];
    const float eps = as_type<float>(params[5]);
    const uint row_skip = params[6] & 0xFFFFu;
    const uint out_is_f16 = (params[6] >> 16u) & 1u;
    if (t >= L) return;

    const uint row_off = slot * L;
    const uint dyn_base = (row_off + t) * (2u * KS * G) + KS * G;
    float vals[8];
    float local = 0.0f;
    uint k = 0;
    for (uint h = tid; h < H; h += 1024u) {
        const uint g = h / GS;
        const uint base_off = KS * H + h;
        float acc = 0.0f;
        for (uint o = 0; o < KS; ++o) {
            if (t >= o) {
                bfloat16_t bv = base[base_off + o * H];
                bfloat16_t dv = dyn[dyn_base + o * G + g];
                bfloat16_t xv = x[(row_off + t - o) * H + h];
                bfloat16_t kv = bfloat16_t(float(bv) + float(dv));
                acc += float(bfloat16_t(float(kv) * float(xv)));
            }
        }
        const uint idx = (row_off + t) * H + h;
        bfloat16_t nv = bfloat16_t(float(res[idx]) + float(bfloat16_t(acc)));
        res[idx] = nv;
        float fv = float(nv);
        vals[k++] = fv;
        local += fv * fv;
    }
    if (t < row_skip) return;

    local = simd_sum(local);
    threadgroup float red[32];
    const uint lane = tid & 31u;
    const uint wid = tid >> 5u;
    if (lane == 0u) red[wid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        float s2 = red[lane];
        s2 = simd_sum(s2);
        if (lane == 0u) red[0] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(H) + eps);
    const ulong out_row = ulong(slot * (L - row_skip) + (t - row_skip));
    if (out_is_f16 != 0u) {
        device half* ndh = ((device half*)normed) + out_row * ulong(H);
        k = 0;
        for (uint h = tid; h < H; h += 1024u) {
            ndh[h] = half((vals[k++] * inv) * w[h]);
        }
    } else {
        device bfloat16_t* nd = normed + out_row * ulong(H);
        k = 0;
        for (uint h = tid; h < H; h += 1024u) {
            nd[h] = bfloat16_t((vals[k++] * inv) * w[h]);
        }
    }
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
    const uint write_start = params[6];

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
    const uint slot = (write_start + t) % ring_slots;
    const uint half_d = d & 63u;
    const float inv_freq = precise::pow(theta, -float(2u * half_d) / 128.0f);
    const float ang = float(abs_pos) * inv_freq;
    const float cs = precise::cos(ang);
    const float sn = precise::sin(ang);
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
    const float inv_freq = precise::pow(theta, -float(2u * half_d) / 128.0f);
    const float ang = float(q_off + t) * inv_freq;
    const float cs = precise::cos(ang);
    const float sn = precise::sin(ang);
    const float x0 = s_norm[half_d];
    const float x1 = s_norm[half_d + 64u];
    const float rot = (d < 64u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
    buf[idx] = bfloat16_t(rot);
}

// Fused Q + K per-head RMSNorm + NeoX RoPE across 1 or 2 slots in one dispatch.
// Grid: (nh + nkv, L, n_slots), TG: (128, 1, 1)
kernel void df2_qk_norm_rope_fused(
    device bfloat16_t* q_buf      [[buffer(0)]],
    device bfloat16_t* k_buf      [[buffer(1)]],
    const device float* q_norm_w  [[buffer(2)]],
    const device float* k_norm_w  [[buffer(3)]],
    constant uint* params         [[buffer(4)]], // [nh, nkv, L, q_off_a, q_off_b, eps_bits, theta_bits]
    uint d                        [[thread_index_in_threadgroup]],
    uint3 tgid                    [[threadgroup_position_in_grid]]
) {
    const uint nh = params[0];
    const uint nkv = params[1];
    const uint L = params[2];
    const uint q_off = (tgid.z == 0u) ? params[3] : params[4];
    const float eps = as_type<float>(params[5]);
    const float theta = as_type<float>(params[6]);

    const bool is_q = (tgid.x < nh);
    const uint h = is_q ? tgid.x : (tgid.x - nh);
    const uint n_heads = is_q ? nh : nkv;
    const uint t = tgid.y;
    const uint row = tgid.z * L + t;
    device bfloat16_t* buf = is_q ? q_buf : k_buf;
    const device float* norm_w = is_q ? q_norm_w : k_norm_w;

    const uint idx = (row * n_heads + h) * 128u + d;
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
    const float inv_freq = precise::pow(theta, -float(2u * half_d) / 128.0f);
    const float ang = float(q_off + t) * inv_freq;
    const float cs = precise::cos(ang);
    const float sn = precise::sin(ang);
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

    // Phase A: ring_K / ring_V [t_begin .. t_end) (2 barriers/tile + 2-way K/V load hoisting)
    for (int t0 = t_begin; t0 < t_end; t0 += BK) {
        const bool is_fast = (t0 + BK <= t_end);
        #pragma unroll
        for (int c = 0; c < 4; c += 2) {
            int ts0 = is_fast ? (t0 + c * 8) : min(t0 + c * 8, max_ts);
            int ts1 = is_fast ? (t0 + (c + 1) * 8) : min(t0 + (c + 1) * 8, max_ts);
            simdgroup_matrix<float, 8, 8> s0 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> s1 = simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                simdgroup_matrix<bfloat16_t, 8, 8> kb0, kb1;
                simdgroup_load(kb0, kh + ulong(ts0) * ulong(D) + dk * 8, D, ulong2(0, 0), true);
                simdgroup_load(kb1, kh + ulong(ts1) * ulong(D) + dk * 8, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s0, qa[dk], kb0, s0);
                simdgroup_multiply_accumulate(s1, qa[dk], kb1, s1);
            }
            simdgroup_store(s0, Sp + (q_local * 2 + sg) * (8 * SS) + c * 8, SS);
            simdgroup_store(s1, Sp + (q_local * 2 + sg) * (8 * SS) + (c + 1) * 8, SS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            int r = ltid / 8;         // 0..7
            int cp = (ltid % 8) * 4;  // 0,4,8,12,16,20,24,28
            float sv[4];
            float rmax = -INFINITY;
            const int spb = q_local * (2 * 8 * SS) + r * SS;
            if (is_fast) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    int col = cp + e;
                    float val = Sp[spb + col] + Sp[spb + 8 * SS + col];
                    sv[e] = val * scale;
                    rmax = max(rmax, sv[e]);
                }
            } else {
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
            int ts = is_fast ? (t0 + kt * 8) : min(t0 + kt * 8, max_ts);
            #pragma unroll
            for (int j = 0; j < 8; j += 2) {
                simdgroup_matrix<bfloat16_t, 8, 8> vb0, vb1;
                simdgroup_load(vb0, vh + ulong(ts) * ulong(D) + j * 8, D);
                simdgroup_load(vb1, vh + ulong(ts) * ulong(D) + (j + 1) * 8, D);
                simdgroup_multiply_accumulate(o[j], pa, vb0, o[j]);
                simdgroup_multiply_accumulate(o[j + 1], pa, vb1, o[j + 1]);
            }
        }
    }

    // Phase B: blk_K / blk_V [0..L) in 8-key tiles (L=8 -> 1 tile; L=16 -> 2 tiles)
    if (do_blk) {
        const int blk_len = int(params[0]);
        for (int blk_base = 0; blk_base < blk_len; blk_base += 8) {
            const device bfloat16_t* bkh = blk_K + ulong(blk_base) * ulong(nkv * D) + kv_h * D + sg * 64;
            const device bfloat16_t* bvh = blk_V + ulong(blk_base) * ulong(nkv * D) + kv_h * D + sg * 64;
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
                const uint is_causal = params[7] & 1u;
                const int valid_cols = min(8, blk_len - blk_base);
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    int col = cp + e;
                    bool ok = (col < valid_cols) && (is_causal == 0u || (blk_base + col) <= r);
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
            if (blk_base + 8 < blk_len) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (n_splits == 1) {
        if (int(fm) < int(params[0])) {
            const float inv_l = 1.0f / max(st_l[q_local * 8 + fm], 1e-20f);
            const uint qid = lane >> 2;
            const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
            const ulong row_stride = ulong(nh) * ulong(D);
            const ulong dst_off = ulong(fm) * row_stride + ulong(q_h) * ulong(D) + ulong(sg * 64 + fn_);
            if ((params[7] & 2u) != 0u) {
                device half* dst_h = ((device half*)direct_O) + dst_off;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dst_h[j * 8] = half(o[j].thread_elements()[0] * inv_l);
                    dst_h[j * 8 + 1] = half(o[j].thread_elements()[1] * inv_l);
                }
            } else {
                device bfloat16_t* dst_row = direct_O + dst_off;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float v0 = o[j].thread_elements()[0] * inv_l;
                    const float v1 = o[j].thread_elements()[1] * inv_l;
                    dst_row[j * 8] = bfloat16_t(v0);
                    dst_row[j * 8 + 1] = bfloat16_t(v1);
                }
            }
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
    const uint nh = params[1] & 0xFFFFu;
    const uint out_is_f16 = (params[1] >> 16u) & 1u;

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
    const ulong out_idx = (ulong(q_row) * ulong(nh) + ulong(q_h)) * 128ul + ulong(d);
    if (out_is_f16 != 0u) {
        ((device half*)direct_O)[out_idx] = half(res);
    } else {
        direct_O[out_idx] = bfloat16_t(res);
    }
}

// ============================================================
// 5b. Head-Dim 256 Attention & RoPE Kernels (e.g. Gemma 4 DFlash2)
// ============================================================
kernel void df2_observe_kv_write_hd256(
    const device bfloat16_t* kc   [[buffer(0)]], // [k, nkv * 256]
    const device bfloat16_t* vc   [[buffer(1)]], // [k, nkv * 256]
    const device float* k_norm    [[buffer(2)]], // [256]
    device bfloat16_t* ring_k     [[buffer(3)]], // [nkv, capacity, 256]
    device bfloat16_t* ring_v     [[buffer(4)]], // [nkv, capacity, 256]
    constant uint* params         [[buffer(5)]], // [nkv, fed_start_lo, ring_slots, capacity, eps_bits, theta_bits, write_start]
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
    const uint write_start = params[6];

    const uint in_idx = (t * nkv + h) * 256u + d;
    const float kv = float(kc[in_idx]);
    float ss = simd_sum(kv * kv);
    threadgroup float red[8];
    const uint lane = d & 31u;
    const uint sg = d >> 5u;
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_ss = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    const float inv = rsqrt(total_ss / 256.0f + eps);

    threadgroup float s_norm[256];
    s_norm[d] = (kv * inv) * k_norm[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint abs_pos = fed_start + t;
    const uint slot = (write_start + t) % ring_slots;
    const uint half_d = d & 127u;
    const float inv_freq = precise::pow(theta, -float(2u * half_d) / 256.0f);
    const float ang = float(abs_pos) * inv_freq;
    const float cs = precise::cos(ang);
    const float sn = precise::sin(ang);
    const float x0 = s_norm[half_d];
    const float x1 = s_norm[half_d + 128u];
    const float out_k = (d < 128u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);

    const ulong out_idx = (ulong(h) * ulong(capacity) + ulong(slot)) * 256ul + ulong(d);
    ring_k[out_idx] = bfloat16_t(out_k);
    ring_v[out_idx] = vc[in_idx];
}

kernel void df2_qk_norm_rope_hd256(
    device bfloat16_t* buf        [[buffer(0)]],
    const device float* norm_w    [[buffer(1)]],
    constant uint* params         [[buffer(2)]],
    uint d                        [[thread_index_in_threadgroup]],
    uint2 tgid                    [[threadgroup_position_in_grid]]
) {
    const uint h = tgid.x;
    const uint t = tgid.y;
    const uint n_heads = params[0];
    const uint q_off = params[1];
    const float eps = as_type<float>(params[2]);
    const float theta = as_type<float>(params[3]);

    const uint idx = (t * n_heads + h) * 256u + d;
    const float v = float(buf[idx]);
    float ss = simd_sum(v * v);
    threadgroup float red[8];
    const uint lane = d & 31u;
    const uint sg = d >> 5u;
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total_ss = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    const float inv = rsqrt(total_ss / 256.0f + eps);

    threadgroup float s_norm[256];
    s_norm[d] = (v * inv) * norm_w[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_d = d & 127u;
    const float inv_freq = precise::pow(theta, -float(2u * half_d) / 256.0f);
    const float ang = float(q_off + t) * inv_freq;
    const float cs = precise::cos(ang);
    const float sn = precise::sin(ang);
    const float x0 = s_norm[half_d];
    const float x1 = s_norm[half_d + 128u];
    const float rot = (d < 128u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
    buf[idx] = bfloat16_t(rot);
}

kernel void df2_qk_norm_rope_fused_hd256(
    device bfloat16_t* q_buf      [[buffer(0)]],
    device bfloat16_t* k_buf      [[buffer(1)]],
    const device float* q_norm_w  [[buffer(2)]],
    const device float* k_norm_w  [[buffer(3)]],
    constant uint* params         [[buffer(4)]],
    uint d                        [[thread_index_in_threadgroup]],
    uint3 tgid                    [[threadgroup_position_in_grid]]
) {
    const uint nh = params[0];
    const uint nkv = params[1];
    const uint L = params[2];
    const uint q_off = (tgid.z == 0u) ? params[3] : params[4];
    const float eps = as_type<float>(params[5]);
    const float theta = as_type<float>(params[6]);

    const bool is_q = (tgid.x < nh);
    const uint h = is_q ? tgid.x : (tgid.x - nh);
    const uint n_heads = is_q ? nh : nkv;
    const uint t = tgid.y;
    const uint row = tgid.z * L + t;
    device bfloat16_t* buf = is_q ? q_buf : k_buf;
    const device float* norm_w = is_q ? q_norm_w : k_norm_w;

    const uint idx = (row * n_heads + h) * 256u + d;
    const float v = float(buf[idx]);
    float ss = simd_sum(v * v);
    threadgroup float red[8];
    const uint lane = d & 31u;
    const uint sg = d >> 5u;
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total_ss = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    const float inv = rsqrt(total_ss / 256.0f + eps);

    threadgroup float s_norm[256];
    s_norm[d] = (v * inv) * norm_w[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_d = d & 127u;
    const float inv_freq = precise::pow(theta, -float(2u * half_d) / 256.0f);
    const float ang = float(q_off + t) * inv_freq;
    const float cs = precise::cos(ang);
    const float sn = precise::sin(ang);
    const float x0 = s_norm[half_d];
    const float x1 = s_norm[half_d + 128u];
    const float rot = (d < 128u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
    buf[idx] = bfloat16_t(rot);
}

// Zero-Copy Ring SDPA for head_dim=256:
// Grid: (N_SPLITS, nh / 2, 1), TG: (256, 1, 1) = 2 Q heads x 4 simdgroups (64 dims each).
kernel void df2_ring_sdpa_partial_hd256(
    const device bfloat16_t* Q       [[buffer(0)]], // [8, nh, 256]
    const device bfloat16_t* ring_K  [[buffer(1)]], // [nkv, capacity, 256]
    const device bfloat16_t* ring_V  [[buffer(2)]], // [nkv, capacity, 256]
    const device bfloat16_t* blk_K   [[buffer(3)]], // [L, nkv, 256]
    const device bfloat16_t* blk_V   [[buffer(4)]], // [L, nkv, 256]
    device float* partial_O          [[buffer(5)]], // [N_SPLITS, nh, 8, 256]
    device float* partial_M          [[buffer(6)]], // [N_SPLITS, nh, 8]
    device float* partial_L          [[buffer(7)]], // [N_SPLITS, nh, 8]
    device bfloat16_t* direct_O      [[buffer(8)]], // [8, nh, 256]
    constant uint* params            [[buffer(9)]], // [L, ctx_len, capacity, n_splits, scale_bits, nh, nkv, flags]
    uint tid                         [[thread_index_in_threadgroup]], // 0..255
    uint2 tgid                       [[threadgroup_position_in_grid]] // (split, q_pair)
) {
    constexpr int D = 256, BK = 32, SS = 32, PS = 32;
    const int split_id = int(tgid.x);
    const int q_local = int(tid >> 7u); // 0..1
    const int ltid = int(tid & 127u);   // 0..127
    const int sg = ltid >> 5;           // 0..3 (owns 64 dims of D=256)
    const int lane = ltid & 31;         // 0..31

    const int ctx_len = int(params[1]);
    const int capacity = int(params[2]);
    const int n_splits = int(params[3]);
    const float scale = as_type<float>(params[4]);
    const int nh = int(params[5]);
    const int nkv = int(params[6]);
    const int q_h = int(tgid.y) * 2 + q_local;
    const int kv_h = q_h / (nh / nkv);

    const int per_split = (ctx_len + n_splits - 1) / n_splits;
    const int t_begin = split_id * per_split;
    const int t_end = min(t_begin + per_split, ctx_len);
    const bool do_blk = (split_id == n_splits - 1);

    threadgroup float Sp[2 * 4 * 8 * SS];
    threadgroup bfloat16_t P[2 * 8 * PS];
    threadgroup float st_m[2 * 8], st_l[2 * 8], st_a[2 * 8];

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

    for (int t0 = t_begin; t0 < t_end; t0 += BK) {
        const bool is_fast = (t0 + BK <= t_end);
        #pragma unroll
        for (int c = 0; c < 4; c += 2) {
            int ts0 = is_fast ? (t0 + c * 8) : min(t0 + c * 8, max_ts);
            int ts1 = is_fast ? (t0 + (c + 1) * 8) : min(t0 + (c + 1) * 8, max_ts);
            simdgroup_matrix<float, 8, 8> s0 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> s1 = simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                simdgroup_matrix<bfloat16_t, 8, 8> kb0, kb1;
                simdgroup_load(kb0, kh + ulong(ts0) * ulong(D) + dk * 8, D, ulong2(0, 0), true);
                simdgroup_load(kb1, kh + ulong(ts1) * ulong(D) + dk * 8, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s0, qa[dk], kb0, s0);
                simdgroup_multiply_accumulate(s1, qa[dk], kb1, s1);
            }
            simdgroup_store(s0, Sp + (q_local * 4 + sg) * (8 * SS) + c * 8, SS);
            simdgroup_store(s1, Sp + (q_local * 4 + sg) * (8 * SS) + (c + 1) * 8, SS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            int r = ltid >> 4;         // 0..7
            int cp = (ltid & 15) * 2;  // 0,2,...,30
            float sv[2];
            float rmax = -INFINITY;
            const int spb = q_local * (4 * 8 * SS) + r * SS;
            if (is_fast) {
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    int col = cp + e;
                    float val = Sp[spb + 0 * 8 * SS + col] + Sp[spb + 1 * 8 * SS + col] +
                                Sp[spb + 2 * 8 * SS + col] + Sp[spb + 3 * 8 * SS + col];
                    sv[e] = val * scale;
                    rmax = max(rmax, sv[e]);
                }
            } else {
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    int col = cp + e;
                    int c = col / 8;
                    int base = t0 + c * 8;
                    int key = min(base, max_ts) + (col - c * 8);
                    bool ok = (key >= base && key < t_end);
                    float val = Sp[spb + 0 * 8 * SS + col] + Sp[spb + 1 * 8 * SS + col] +
                                Sp[spb + 2 * 8 * SS + col] + Sp[spb + 3 * 8 * SS + col];
                    sv[e] = ok ? (val * scale) : -INFINITY;
                    rmax = max(rmax, sv[e]);
                }
            }
            for (int off = 1; off < 16; off <<= 1) rmax = max(rmax, simd_shuffle_xor(rmax, ushort(off)));
            float m_old = st_m[q_local * 8 + r];
            float m_new = max(m_old, rmax);
            float rsum = 0.0f;
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                float p = (m_new == -INFINITY) ? 0.0f : exp(sv[e] - m_new);
                rsum += p;
                P[(q_local * 8 + r) * PS + cp + e] = bfloat16_t(p);
            }
            for (int off = 1; off < 16; off <<= 1) rsum += simd_shuffle_xor(rsum, ushort(off));
            if ((ltid & 15) == 0) {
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
            int ts = is_fast ? (t0 + kt * 8) : min(t0 + kt * 8, max_ts);
            #pragma unroll
            for (int j = 0; j < 8; j += 2) {
                simdgroup_matrix<bfloat16_t, 8, 8> vb0, vb1;
                simdgroup_load(vb0, vh + ulong(ts) * ulong(D) + j * 8, D);
                simdgroup_load(vb1, vh + ulong(ts) * ulong(D) + (j + 1) * 8, D);
                simdgroup_multiply_accumulate(o[j], pa, vb0, o[j]);
                simdgroup_multiply_accumulate(o[j + 1], pa, vb1, o[j + 1]);
            }
        }
    }

    if (do_blk) {
        const int blk_len = int(params[0]);
        for (int blk_base = 0; blk_base < blk_len; blk_base += 8) {
            const device bfloat16_t* bkh = blk_K + ulong(blk_base) * ulong(nkv * D) + kv_h * D + sg * 64;
            const device bfloat16_t* bvh = blk_V + ulong(blk_base) * ulong(nkv * D) + kv_h * D + sg * 64;
            simdgroup_matrix<float, 8, 8> s = simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                simdgroup_matrix<bfloat16_t, 8, 8> kb;
                simdgroup_load(kb, bkh + dk * 8, nkv * D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s, qa[dk], kb, s);
            }
            simdgroup_store(s, Sp + (q_local * 4 + sg) * (8 * SS), SS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                int r = ltid >> 4;
                int cp = (ltid & 15) * 2;
                float sv[2];
                float rmax = -INFINITY;
                const int spb = q_local * (4 * 8 * SS) + r * SS;
                const uint is_causal = params[7] & 1u;
                const int valid_cols = min(8, blk_len - blk_base);
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    int col = cp + e;
                    bool ok = (col < valid_cols) && (is_causal == 0u || (blk_base + col) <= r);
                    float val = ok ? (Sp[spb + 0 * 8 * SS + col] + Sp[spb + 1 * 8 * SS + col] +
                                      Sp[spb + 2 * 8 * SS + col] + Sp[spb + 3 * 8 * SS + col]) : 0.0f;
                    sv[e] = ok ? (val * scale) : -INFINITY;
                    rmax = max(rmax, sv[e]);
                }
                for (int off = 1; off < 16; off <<= 1) rmax = max(rmax, simd_shuffle_xor(rmax, ushort(off)));
                float m_old = st_m[q_local * 8 + r];
                float m_new = max(m_old, rmax);
                float rsum = 0.0f;
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float p = (m_new == -INFINITY) ? 0.0f : exp(sv[e] - m_new);
                    rsum += p;
                    P[(q_local * 8 + r) * PS + cp + e] = bfloat16_t(p);
                }
                for (int off = 1; off < 16; off <<= 1) rsum += simd_shuffle_xor(rsum, ushort(off));
                if ((ltid & 15) == 0) {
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
            if (blk_base + 8 < blk_len) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (n_splits == 1) {
        if (int(fm) < int(params[0])) {
            const float inv_l = 1.0f / max(st_l[q_local * 8 + fm], 1e-20f);
            const uint qid_l = lane >> 2;
            const uint fn_ = ((qid_l & 2) << 1) | ((lane & 1) << 1);
            const ulong row_stride = ulong(nh) * ulong(D);
            const ulong dst_off = ulong(fm) * row_stride + ulong(q_h) * ulong(D) + ulong(sg * 64 + fn_);
            if ((params[7] & 2u) != 0u) {
                device half* dst_h = ((device half*)direct_O) + dst_off;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dst_h[j * 8] = half(o[j].thread_elements()[0] * inv_l);
                    dst_h[j * 8 + 1] = half(o[j].thread_elements()[1] * inv_l);
                }
            } else {
                device bfloat16_t* dst_row = direct_O + dst_off;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dst_row[j * 8] = bfloat16_t(o[j].thread_elements()[0] * inv_l);
                    dst_row[j * 8 + 1] = bfloat16_t(o[j].thread_elements()[1] * inv_l);
                }
            }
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

kernel void df2_ring_sdpa_reduce_hd256(
    const device float* partial_O    [[buffer(0)]],
    const device float* partial_M    [[buffer(1)]],
    const device float* partial_L    [[buffer(2)]],
    device bfloat16_t* direct_O      [[buffer(3)]],
    constant uint* params            [[buffer(4)]],
    uint d                           [[thread_index_in_threadgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    const uint q_h = tgid.x;
    const uint q_row = tgid.y;
    const uint n_splits = params[0];
    const uint nh = params[1] & 0xFFFFu;
    const uint out_is_f16 = (params[1] >> 16u) & 1u;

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
            o_sum += partial_O[ml_idx * 256ul + ulong(d)] * w;
        }
    }
    float res = (l_sum > 0.0f) ? (o_sum / l_sum) : 0.0f;
    const ulong out_idx = (ulong(q_row) * ulong(nh) + ulong(q_h)) * 256ul + ulong(d);
    if (out_is_f16 != 0u) {
        ((device half*)direct_O)[out_idx] = half(res);
    } else {
        direct_O[out_idx] = bfloat16_t(res);
    }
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
    constexpr uint SHARDS = 32;
    const uint shard = tgid.x;
    const uint p = tgid.y;
    const int V = int(params[0]);
    const int K = int(params[1]);
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;

    const int chunk = (V + int(SHARDS) - 1) / int(SHARDS);
    const int start = int(shard) * chunk;
    const int end = min(start + chunk, V);

    float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY;
    int i0 = -1, i1 = -1, i2 = -1, i3 = -1;
    const ulong row_off = ulong(p) * ulong(V);
    for (int idx = start + int(tid); idx < end; idx += 256) {
        const float v = float(logits[row_off + ulong(idx)]);
        if (v > v3 || (v == v3 && idx > i3)) {
            if (v > v0 || (v == v0 && idx > i0)) {
                v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = idx;
            } else if (v > v1 || (v == v1 && idx > i1)) {
                v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v; i1 = idx;
            } else if (v > v2 || (v == v2 && idx > i2)) {
                v3 = v2; i3 = i2; v2 = v; i2 = idx;
            } else {
                v3 = v; i3 = idx;
            }
        }
    }
    threadgroup float sm_v[8];
    threadgroup int sm_i[8];
    threadgroup int sm_owner[8];
    const uint out_base = (p * SHARDS + shard) * uint(K);
    for (int r = 0; r < K; ++r) {
        float cv = v0;
        int ci = i0;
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
        #pragma unroll
        for (int s = 1; s < 8; ++s) {
            if (sm_v[s] > bv || (sm_v[s] == bv && sm_i[s] > bi)) {
                bv = sm_v[s]; bi = sm_i[s]; bo = sm_owner[s];
            }
        }
        if (int(tid) == bo) {
            v0 = v1; i0 = i1; v1 = v2; i1 = i2; v2 = v3; i2 = i3; v3 = -INFINITY; i3 = -1;
        }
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
    constexpr uint SHARDS = 32;
    const uint p = tgid.y;
    const int K = int(params[1]);
    const int VSPLIT = int(params[2]);
    const int VGAP = int(params[3]);
    const float cap = as_type<float>(params[4]);
    const uint softcap_after = params[5];

    const uint base = (p * SHARDS + lane) * uint(K);
    int ptr = 0;
    for (int r = 0; r < K; ++r) {
        float cv = (ptr < K) ? part_vals[base + uint(ptr)] : -INFINITY;
        int ci = (ptr < K) ? part_ids[base + uint(ptr)] : -1;
        int co = int(lane);
        for (uint off = 16; off > 0; off >>= 1) {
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

// ============================================================
// 8. DSpine Native Single-CB Bridge + Exact-Sender Table Kernels
// ============================================================

// Fused residual add + RMSNorm: dst[row] += addend[row], out_normed[row] = rmsnorm(dst[row], norm_w)
// Grid: (L, 1, 1), TG: (256, 1, 1)
kernel void dspine_add_residual(
    device bfloat16_t* dst          [[buffer(0)]],
    const device bfloat16_t* addend [[buffer(1)]],
    const device float* norm_w      [[buffer(2)]],
    device bfloat16_t* out_normed   [[buffer(3)]],
    constant uint* params           [[buffer(4)]], // [H, eps_bits]
    uint tid                        [[thread_index_in_threadgroup]],
    uint tgid                       [[threadgroup_position_in_grid]]
) {
    const uint H = params[0];
    const uint H4 = H >> 2;
    const float eps = as_type<float>(params[1]);
    device vec<bfloat16_t, 4>* dst4 = (device vec<bfloat16_t, 4>*)(dst + ulong(tgid) * ulong(H));
    const device vec<bfloat16_t, 4>* add4 = (const device vec<bfloat16_t, 4>*)(addend + ulong(tgid) * ulong(H));
    const device float4* nw4 = (const device float4*)norm_w;
    device vec<bfloat16_t, 4>* out4 = (device vec<bfloat16_t, 4>*)(out_normed + ulong(tgid) * ulong(H));
    // H <= 8192 => H4 / 256 <= 8 iterations per thread.
    float4 vals[8];
    float ss = 0.0f;
    uint k = 0;
    for (uint i = tid; i < H4; i += 256u) {
        vec<bfloat16_t, 4> rv = vec<bfloat16_t, 4>(float4(dst4[i]) + float4(add4[i]));
        dst4[i] = rv;
        float4 fv = float4(rv);
        vals[k++] = fv;
        float4 sq = fv * fv;
        ss += (sq.x + sq.y) + (sq.z + sq.w);
    }
    ss = simd_sum(ss);
    threadgroup float sh[8];
    if ((tid & 31u) == 0u) sh[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float s2 = (tid < 8u) ? sh[tid] : 0.0f;
        s2 = simd_sum(s2);
        if (tid == 0u) sh[0] = rsqrt(s2 / float(H) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sh[0];
    k = 0;
    for (uint i = tid; i < H4; i += 256u) {
        out4[i] = vec<bfloat16_t, 4>((vals[k++] * inv) * nw4[i]);
    }
}

// Hardware BF16 simdgroup_matrix<bfloat, 8, 8> GEMM: Y[M, N] = X[M, K] @ W[N, K]^T
// Tile: BM=8, BN=32, BK=32 (4 simdgroups x 8 cols = 32 cols/TG, shared x_sh[8x32] = 512B).
// Grid: (ceil(N/32), ceil(M/8), 1), TG: (128, 1, 1)
kernel void dspine_bf16_gemm(
    const device bfloat16_t* X [[buffer(0)]],
    const device bfloat16_t* W [[buffer(1)]],
    device bfloat16_t* Y       [[buffer(2)]],
    constant uint* params      [[buffer(3)]], // [M, K, N]
    uint tid                   [[thread_index_in_threadgroup]],
    uint2 tgid                 [[threadgroup_position_in_grid]]
) {
    const uint M = params[0];
    const uint K = params[1];
    const uint N = params[2];
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint n0 = tgid.x * 32u + sg * 8u;
    const uint m0 = tgid.y * 8u;
    if (m0 >= M) return;
    const uint m_cnt = min(8u, M - m0);
    const bool n_valid = (n0 + 8u <= N);

    threadgroup bfloat x_sh[8 * 32];
    threadgroup float y_sh[4][64];

    simdgroup_matrix<float, 8, 8> acc = simdgroup_matrix<float, 8, 8>(0.0f);
    const device bfloat* w_sg = (const device bfloat*)(W + ulong(min(n0, N - 8u)) * ulong(K));

    // Each of 128 threads loads 2 bfloat elements of the [8, 32] X tile per BK=32 step.
    const uint xr = tid >> 4u;        // 0..7
    const uint xc = (tid & 15u) << 1u; // 0, 2, ..., 30
    const bool xr_ok = (xr < m_cnt);

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        if (xr_ok) {
            const device bfloat* xp = (const device bfloat*)(X + ulong(m0 + xr) * ulong(K) + ulong(k0 + xc));
            x_sh[xr * 32u + xc] = xp[0];
            x_sh[xr * 32u + xc + 1u] = xp[1];
        } else {
            x_sh[xr * 32u + xc] = bfloat(0.0f);
            x_sh[xr * 32u + xc + 1u] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (n_valid) {
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_matrix<bfloat, 8, 8> ma, mb;
                simdgroup_load(ma, x_sh + kk, 32);
                simdgroup_load(mb, w_sg + ulong(k0 + kk), K, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (n_valid) {
        simdgroup_store(acc, y_sh[sg], 8);
        #pragma unroll
        for (uint e = 0u; e < 2u; ++e) {
            const uint idx = lane + e * 32u; // 0..63
            const uint r = idx >> 3u;
            const uint c = idx & 7u;
            if (r < m_cnt) {
                Y[ulong(m0 + r) * ulong(N) + ulong(n0 + c)] = bfloat16_t(y_sh[sg][idx]);
            }
        }
    }
}

kernel void dspine_prep_read(
    const device bfloat16_t* h_in   [[buffer(0)]],
    const device bfloat16_t* res_in [[buffer(1)]],
    device bfloat16_t* raw_out      [[buffer(2)]],
    device bfloat16_t* norm_out     [[buffer(3)]],
    device float* rms_out           [[buffer(4)]],
    constant uint* params           [[buffer(5)]], // [H]
    uint tid                        [[thread_index_in_threadgroup]],
    uint tgid                       [[threadgroup_position_in_grid]]
) {
    const uint H = params[0];
    const uint H4 = H >> 2;
    const device vec<bfloat16_t, 4>* h4 = (const device vec<bfloat16_t, 4>*)(h_in + ulong(tgid) * ulong(H));
    const device vec<bfloat16_t, 4>* r4 = (const device vec<bfloat16_t, 4>*)(res_in + ulong(tgid) * ulong(H));
    device vec<bfloat16_t, 4>* raw4 = (device vec<bfloat16_t, 4>*)(raw_out + ulong(tgid) * ulong(H));
    device vec<bfloat16_t, 4>* nrm4 = (device vec<bfloat16_t, 4>*)(norm_out + ulong(tgid) * ulong(H));
    // H <= 8192 => H4 / 256 <= 8 iterations per thread.
    float4 vals[8];
    float ss = 0.0f;
    uint k = 0;
    for (uint i = tid; i < H4; i += 256u) {
        vec<bfloat16_t, 4> rv = vec<bfloat16_t, 4>(float4(h4[i]) + float4(r4[i]));
        raw4[i] = rv;
        float4 fv = float4(rv);
        vals[k++] = fv;
        float4 sq = fv * fv;
        ss += (sq.x + sq.y) + (sq.z + sq.w);
    }
    ss = simd_sum(ss);
    threadgroup float sh[8];
    if ((tid & 31u) == 0u) sh[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float s2 = (tid < 8u) ? sh[tid] : 0.0f;
        s2 = simd_sum(s2);
        if (tid == 0u) sh[0] = sqrt(max(s2 / float(H), 1.17549435e-38f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = sh[0];
    if (tid == 0u) rms_out[tgid] = r;
    const float inv = 1.0f / (r + 1e-6f);
    k = 0;
    for (uint i = tid; i < H4; i += 256u) {
        nrm4[i] = vec<bfloat16_t, 4>(vals[k++] * inv);
    }
}

kernel void dspine_norm_codes(
    const device bfloat16_t* proj_in  [[buffer(0)]],
    const device bfloat16_t* codebook [[buffer(1)]],
    device bfloat16_t* codes_out      [[buffer(2)]],
    constant uint* params             [[buffer(3)]], // [C, anchor_id]
    uint tid                          [[thread_index_in_threadgroup]],
    uint tgid                         [[threadgroup_position_in_grid]]
) {
    const uint C = params[0];
    const uint anchor_id = params[1];
    const ulong base = ulong(tgid) * ulong(C);
    if (tgid == 0u) {
        const float sc = sqrt(float(C));
        const ulong cb_base = ulong(anchor_id) * ulong(C);
        for (uint i = tid; i < C; i += 256u) {
            codes_out[i] = bfloat16_t(float(codebook[cb_base + i]) * sc);
        }
        return;
    }
    float ss = 0.0f;
    for (uint i = tid; i < C; i += 256u) {
        float fv = float(proj_in[base + i]);
        ss += fv * fv;
    }
    ss = simd_sum(ss);
    threadgroup float sh[8];
    if ((tid & 31u) == 0u) sh[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float s2 = (tid < 8u) ? sh[tid] : 0.0f;
        s2 = simd_sum(s2);
        if (tid == 0u) sh[0] = sqrt(float(C)) / (sqrt(s2) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = sh[0];
    for (uint i = tid; i < C; i += 256u) {
        codes_out[base + i] = bfloat16_t(float(proj_in[base + i]) * sc);
    }
}

kernel void dspine_feat_msg(
    const device bfloat16_t* packed_in [[buffer(0)]],
    const device float* bias_in        [[buffer(1)]],
    device bfloat16_t* msg_out         [[buffer(2)]],
    constant uint* params              [[buffer(3)]], // [R]
    uint2 gid                          [[thread_position_in_grid]]
) {
    const uint R = params[0];
    if (gid.x >= R) return;
    const uint R3 = 3u * R;
    const uint j = gid.y;
    const float q = float(packed_in[(j + 1u) * R3 + gid.x]);
    const float pg = float(packed_in[j * R3 + R + gid.x]);
    const float pv = float(packed_in[j * R3 + 2u * R + gid.x]);
    const float g = 1.0f / (1.0f + exp(-(q + pg + bias_in[gid.x])));
    msg_out[j * R + gid.x] = bfloat16_t(g * pv);
}

kernel void dspine_feat_finish(
    const device bfloat16_t* raw_in   [[buffer(0)]],
    const device bfloat16_t* delta_in [[buffer(1)]],
    const device float* rms_in        [[buffer(2)]],
    const device float* norm_w        [[buffer(3)]],
    device bfloat16_t* out_h          [[buffer(4)]],
    device bfloat16_t* out_normed     [[buffer(5)]],
    constant uint* params             [[buffer(6)]], // [H, eps_bits]
    uint tid                          [[thread_index_in_threadgroup]],
    uint tgid                         [[threadgroup_position_in_grid]]
) {
    const uint H = params[0];
    const uint H4 = H >> 2;
    const float eps = as_type<float>(params[1]);
    const float r = rms_in[tgid];
    const device vec<bfloat16_t, 4>* raw4 = (const device vec<bfloat16_t, 4>*)(raw_in + ulong(tgid) * ulong(H));
    const device vec<bfloat16_t, 4>* del4 = (tgid > 0u) ? (const device vec<bfloat16_t, 4>*)(delta_in + ulong(tgid - 1u) * ulong(H)) : raw4;
    const device float4* nw4 = (const device float4*)norm_w;
    device vec<bfloat16_t, 4>* oh4 = (device vec<bfloat16_t, 4>*)(out_h + ulong(tgid) * ulong(H));
    device vec<bfloat16_t, 4>* on4 = (device vec<bfloat16_t, 4>*)(out_normed + ulong(tgid) * ulong(H));
    // H <= 8192 => H4 / 256 <= 8 iterations per thread.
    float4 vals[8];
    float ss = 0.0f;
    uint k = 0;
    for (uint i = tid; i < H4; i += 256u) {
        float4 v = float4(raw4[i]);
        if (tgid > 0u) {
            v = float4(vec<bfloat16_t, 4>(fma(float4(del4[i]), float4(r), v)));
        }
        oh4[i] = vec<bfloat16_t, 4>(v);
        vals[k++] = v;
        float4 sq = v * v;
        ss += (sq.x + sq.y) + (sq.z + sq.w);
    }
    ss = simd_sum(ss);
    threadgroup float sh[8];
    if ((tid & 31u) == 0u) sh[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float s2 = (tid < 8u) ? sh[tid] : 0.0f;
        s2 = simd_sum(s2);
        if (tid == 0u) sh[0] = rsqrt(s2 / float(H) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sh[0];
    k = 0;
    for (uint i = tid; i < H4; i += 256u) {
        on4[i] = vec<bfloat16_t, 4>((vals[k++] * inv) * nw4[i]);
    }
}

kernel void dspine_gather_codes(
    const device int* cand_ids        [[buffer(0)]],
    const device bfloat16_t* codebook [[buffer(1)]],
    device bfloat16_t* e_out          [[buffer(2)]],
    constant uint* params             [[buffer(3)]], // [C, K, S]
    uint2 gid                         [[thread_position_in_grid]]
) {
    const uint C = params[0];
    const uint K = params[1];
    const uint S = params[2];
    if (gid.x >= C) return;
    const uint p = gid.y / S;
    const uint s = gid.y % S;
    const uint tok = uint(cand_ids[p * K + (K - S + s)]);
    const float sc = sqrt(float(C));
    e_out[ulong(gid.y) * ulong(C) + gid.x] = bfloat16_t(float(codebook[ulong(tok) * ulong(C) + gid.x]) * sc);
}

kernel void dspine_table_gate(
    const device bfloat16_t* packed_last [[buffer(0)]],
    const device bfloat16_t* tsv_in      [[buffer(1)]],
    const device float* bias_in          [[buffer(2)]],
    device bfloat16_t* msg_out           [[buffer(3)]],
    constant uint* params                [[buffer(4)]], // [R, S]
    uint2 gid                            [[thread_position_in_grid]]
) {
    const uint R = params[0];
    const uint S = params[1];
    if (gid.x >= R) return;
    const uint p = gid.y / S;
    const uint row = p + 2u;
    const float q = float(packed_last[row * (3u * R) + gid.x]);
    const float pg = float(tsv_in[gid.y * (2u * R) + gid.x]);
    const float pv = float(tsv_in[gid.y * (2u * R) + R + gid.x]);
    const float g = 1.0f / (1.0f + exp(-(q + pg + bias_in[gid.x])));
    msg_out[gid.y * R + gid.x] = bfloat16_t(g * pv);
}

kernel void dspine_table_norm(
    const device bfloat16_t* raw_in   [[buffer(0)]],
    const device float* rms_in        [[buffer(1)]],
    const device bfloat16_t* delta_in [[buffer(2)]],
    const device float* final_norm_w  [[buffer(3)]],
    device bfloat16_t* xn_out         [[buffer(4)]],
    constant uint* params             [[buffer(5)]], // [H, S, eps_bits]
    uint tid                          [[thread_index_in_threadgroup]],
    uint tgid                         [[threadgroup_position_in_grid]]
) {
    const uint H = params[0];
    const uint H4 = H >> 2;
    const uint S = params[1];
    const float eps = as_type<float>(params[2]);
    const uint p = tgid / S;
    const uint row = p + 2u;
    const float r = rms_in[row];
    const device vec<bfloat16_t, 4>* raw4 = (const device vec<bfloat16_t, 4>*)(raw_in + ulong(row) * ulong(H));
    const device vec<bfloat16_t, 4>* del4 = (const device vec<bfloat16_t, 4>*)(delta_in + ulong(tgid) * ulong(H));
    const device float4* nw4 = (const device float4*)final_norm_w;
    device vec<bfloat16_t, 4>* out4 = (device vec<bfloat16_t, 4>*)(xn_out + ulong(tgid) * ulong(H));
    // H <= 8192 => H4 / 256 <= 8 iterations per thread.
    float4 vals[8];
    float ss = 0.0f;
    uint k = 0;
    for (uint i = tid; i < H4; i += 256u) {
        float4 v = float4(vec<bfloat16_t, 4>(fma(float4(del4[i]), float4(r), float4(raw4[i]))));
        vals[k++] = v;
        float4 sq = v * v;
        ss += (sq.x + sq.y) + (sq.z + sq.w);
    }
    ss = simd_sum(ss);
    threadgroup float sh[8];
    if ((tid & 31u) == 0u) sh[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float s2 = (tid < 8u) ? sh[tid] : 0.0f;
        s2 = simd_sum(s2);
        if (tid == 0u) sh[0] = rsqrt(s2 / float(H) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sh[0];
    k = 0;
    for (uint i = tid; i < H4; i += 256u) {
        out4[i] = vec<bfloat16_t, 4>((vals[k++] * inv) * nw4[i]);
    }
}

// Coalesced S=6 exact-sender Q4 lm_head scorer:
// Loads each lm_head[tok] row ONCE and scores all S=6 senders simultaneously!
// Grid: (K=16, Pm1=6, 1), TG: (128, 1, 1)
kernel void dspine_table_score_q4(
    const device bfloat16_t* xn_in     [[buffer(0)]], // [Pm1*S, H]
    const device int* cand_ids         [[buffer(1)]], // [P, K]
    const device uint32_t* lm_w        [[buffer(2)]], // [V, H/8]
    const device bfloat16_t* lm_scales [[buffer(3)]], // [V, H/64]
    const device bfloat16_t* lm_biases [[buffer(4)]], // [V, H/64]
    device float* table_out            [[buffer(5)]], // [Pm1*S, K]
    constant uint* params              [[buffer(6)]], // [H, K, S]
    uint tid                           [[thread_index_in_threadgroup]],
    uint2 tgid                         [[threadgroup_position_in_grid]]
) {
    const uint H = params[0];
    const uint K = params[1];
    const uint S = params[2]; // <= 6
    const uint k_idx = tgid.x;
    const uint p = tgid.y;
    const uint tok = uint(cand_ids[(p + 1u) * K + k_idx]);

    const ulong w_base = ulong(tok) * ulong(H >> 3);
    const ulong sb_base = ulong(tok) * ulong(H >> 6);
    const device bfloat16_t* x_p = xn_in + ulong(p * S) * ulong(H);

    float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint words = H >> 3; // 640
    for (uint wi = tid; wi < words; wi += 128u) {
        const uint g = wi >> 3;
        const float sc = float(lm_scales[sb_base + g]);
        const float bi = float(lm_biases[sb_base + g]);
        const uint32_t pack = lm_w[w_base + wi];
        const uint h0 = wi << 3;
        float wv[8];
        #pragma unroll
        for (uint b = 0; b < 8u; ++b) {
            wv[b] = float((pack >> (b * 4u)) & 0xFu) * sc + bi;
        }
        #pragma unroll
        for (uint s = 0; s < 6u; ++s) {
            if (s < S) {
                const device bfloat4* xs4 = (const device bfloat4*)(x_p + ulong(s) * ulong(H) + h0);
                const float4 x0 = float4(xs4[0]);
                const float4 x1 = float4(xs4[1]);
                acc[s] = fma(x0.x, wv[0], acc[s]);
                acc[s] = fma(x0.y, wv[1], acc[s]);
                acc[s] = fma(x0.z, wv[2], acc[s]);
                acc[s] = fma(x0.w, wv[3], acc[s]);
                acc[s] = fma(x1.x, wv[4], acc[s]);
                acc[s] = fma(x1.y, wv[5], acc[s]);
                acc[s] = fma(x1.z, wv[6], acc[s]);
                acc[s] = fma(x1.w, wv[7], acc[s]);
            }
        }
    }
    threadgroup float sh[4][6];
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    #pragma unroll
    for (uint s = 0; s < 6u; ++s) {
        float v = simd_sum(acc[s]);
        if (lane == 0u) sh[sg][s] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < S) {
        float tot = sh[0][tid] + sh[1][tid] + sh[2][tid] + sh[3][tid];
        table_out[ulong(p * S + tid) * ulong(K) + ulong(k_idx)] = tot;
    }
}

// ---------------------------------------------------------------------------
// I5: GPU-Side Tap Gather & Embed Gather (eliminates host memcpy/dequant)
// ---------------------------------------------------------------------------

// Gathers k accepted tap rows on GPU: dst[r, c] = tap_src[acc_path[r], c].
// Grid: ((row_elems/4 + 255)/256, k, 1), TG: (256, 1, 1)
kernel void df2_gather_tap_rows(
    const device bfloat16_t* tap_src [[buffer(0)]],
    const device int* acc_path       [[buffer(1)]],
    device bfloat16_t* dst           [[buffer(2)]],
    constant uint* params            [[buffer(3)]], // [row_elems, k, tap_rows_total]
    uint2 gid                        [[thread_position_in_grid]]
) {
    const uint row_elems = params[0];
    const uint row_vecs = row_elems >> 2u;
    const uint row = gid.y;
    const uint vidx = gid.x;
    if (row >= params[1] || vidx >= row_vecs) return;
    const int src_row = acc_path[row];
    if (src_row < 0 || uint(src_row) >= params[2]) return;
    const device vec<bfloat16_t, 4>* src4 = (const device vec<bfloat16_t, 4>*)(tap_src + ulong(uint(src_row)) * ulong(row_elems));
    device vec<bfloat16_t, 4>* dst4 = (device vec<bfloat16_t, 4>*)(dst + ulong(row) * ulong(row_elems));
    dst4[vidx] = src4[vidx];
}

// Gathers [L, H] bf16 embeddings on GPU with optional scalar embed_scale.
// Grid: ((H/4 + 255)/256, L, 1), TG: (256, 1, 1)
kernel void df2_gather_embed_bf16(
    const device bfloat16_t* embed_src [[buffer(0)]],
    const device uint* block_ids       [[buffer(1)]],
    device bfloat16_t* dst             [[buffer(2)]],
    constant uint* params              [[buffer(3)]], // [H, L, vocab, scale_bits]
    uint2 gid                          [[thread_position_in_grid]]
) {
    const uint H = params[0];
    const uint H4 = H >> 2u;
    const uint row = gid.y;
    const uint vidx = gid.x;
    if (row >= params[1] || vidx >= H4) return;
    const uint tid = block_ids[row];
    if (tid >= params[2]) return;
    const float scale = as_type<float>(params[3]);
    const device vec<bfloat16_t, 4>* src4 = (const device vec<bfloat16_t, 4>*)(embed_src + ulong(tid) * ulong(H));
    device vec<bfloat16_t, 4>* dst4 = (device vec<bfloat16_t, 4>*)(dst + ulong(row) * ulong(H));
    vec<bfloat16_t, 4> v = src4[vidx];
    if (scale != 0.0f && scale != 1.0f) {
        v = vec<bfloat16_t, 4>(float4(v) * scale);
    }
    dst4[vidx] = v;
}

// Gathers & dequantizes [L, H] embeddings directly from affine Q4_G64 lm_head on GPU.
// Grid: ((H/8 + 255)/256, L, 1), TG: (256, 1, 1)
kernel void df2_gather_embed_q4(
    const device uint* w_q           [[buffer(0)]],
    const device bfloat16_t* scales  [[buffer(1)]],
    const device bfloat16_t* biases  [[buffer(2)]],
    const device uint* block_ids     [[buffer(3)]],
    device bfloat16_t* dst           [[buffer(4)]],
    constant uint* params            [[buffer(5)]], // [H, L, vocab, scale_bits]
    uint2 gid                        [[thread_position_in_grid]]
) {
    const uint H = params[0];
    const uint words = H >> 3u;
    const uint row = gid.y;
    const uint wi = gid.x;
    if (row >= params[1] || wi >= words) return;
    const uint tid = block_ids[row];
    if (tid >= params[2]) return;
    const float raw_s = as_type<float>(params[3]);
    const float esc = (raw_s == 0.0f) ? 1.0f : raw_s;
    const uint g = wi >> 3u;
    const uint groups = H >> 6u;
    const float sc = float(scales[ulong(tid) * ulong(groups) + g]);
    const float bi = float(biases[ulong(tid) * ulong(groups) + g]);
    const uint w = w_q[ulong(tid) * ulong(words) + wi];
    device bfloat16_t* out = dst + ulong(row) * ulong(H) + (wi << 3u);
    #pragma unroll
    for (uint nib = 0u; nib < 8u; ++nib) {
        float v = fma(float((w >> (nib * 4u)) & 0xFu), sc, bi) * esc;
        out[nib] = bfloat16_t(v);
    }
}


