// Preamble is prepended by dmlx_compile_library() from metal_kernels_common.h.

// 1. RMSNorm + residual add + tap copy
kernel void q38_embed_rmsnorm(
    const device bfloat16_t* h_in  [[buffer(0)]],
    const device float* w          [[buffer(1)]],
    device half* normed            [[buffer(2)]],
    constant uint* params          [[buffer(3)]],
    uint t                         [[thread_index_in_threadgroup]],
    uint row                       [[threadgroup_position_in_grid]]
) {
    const uint H = params[0];
    const float eps = as_type<float>(params[1]);
    const device bfloat16_t* hd = h_in + ulong(row) * ulong(H);
    device half* nd = normed + ulong(row) * ulong(H);
    float vals[8];
    float local = 0.0f;
    uint k = 0;
    for (uint idx = t; idx < H; idx += 1024u) {
        float v = float(hd[idx]);
        vals[k++] = v;
        local += v * v;
    }
    local = simd_sum(local);
    threadgroup float red[32];
    const uint lane = t & 31u, wid = t >> 5u;
    if (lane == 0u) red[wid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        float s2 = simd_sum(red[lane]);
        if (lane == 0u) red[0] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(H) + eps);
    k = 0;
    for (uint idx = t; idx < H; idx += 1024u) {
        nd[idx] = half(bfloat16_t((vals[k++] * inv) * w[idx]));
    }
}

template <typename OutT>
kernel void q38_add_rmsnorm_tpl(
    device bfloat16_t* h            [[buffer(0)]],
    const device bfloat16_t* branch [[buffer(1)]],
    const device float* w           [[buffer(2)]],
    device OutT* normed             [[buffer(3)]],
    constant uint* params           [[buffer(4)]],
    uint t                          [[thread_index_in_threadgroup]],
    uint row                        [[threadgroup_position_in_grid]]
) {
    const uint H = params[0];
    const uint H4 = H >> 2u;
    const float eps = as_type<float>(params[1]);
    device vec<bfloat16_t, 4>* hp4 = (device vec<bfloat16_t, 4>*)(h + ulong(row) * ulong(H));
    const device vec<bfloat16_t, 4>* bp4 = (const device vec<bfloat16_t, 4>*)(branch + ulong(row) * ulong(H));
    const device float4* wp4 = (const device float4*)w;
    device vec<OutT, 4>* np4 = (device vec<OutT, 4>*)(normed + ulong(row) * ulong(H));

    float4 vals[5];
    float local = 0.0f;
    uint k = 0;
    for (uint idx = t; idx < H4; idx += 256u) {
        vec<bfloat16_t, 4> rv = vec<bfloat16_t, 4>(float4(hp4[idx]) + float4(bp4[idx]));
        hp4[idx] = rv;
        float4 fv = float4(rv);
        vals[k++] = fv;
        float4 sq = fv * fv;
        local += (sq.x + sq.y) + (sq.z + sq.w);
    }
    local = simd_sum(local);
    threadgroup float red[8];
    const uint lane = t & 31u, wid = t >> 5u;
    if (lane == 0u) red[wid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        float s2 = simd_sum((lane < 8u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(H) + eps);
    k = 0;
    for (uint idx = t; idx < H4; idx += 256u) {
        np4[idx] = vec<OutT, 4>(vec<bfloat16_t, 4>((vals[k++] * inv) * wp4[idx]));
    }
}

template [[host_name("q38_add_rmsnorm")]] kernel void q38_add_rmsnorm_tpl<half>(
    device bfloat16_t*, const device bfloat16_t*, const device float*, device half*, constant uint*, uint, uint);
template [[host_name("q38_add_rmsnorm_bf16")]] kernel void q38_add_rmsnorm_tpl<bfloat16_t>(
    device bfloat16_t*, const device bfloat16_t*, const device float*, device bfloat16_t*, constant uint*, uint, uint);

kernel void q38_copy_tap(
    const device bfloat16_t* h [[buffer(0)]],
    device bfloat16_t* tap     [[buffer(1)]],
    constant uint* params      [[buffer(2)]],
    uint2 gid                  [[thread_position_in_grid]]
) {
    dmlx_copy_tap_impl<bfloat16_t, bfloat16_t>(h, tap, params[0], params[1], 5u, gid);
}

// 2. Vectorized Q4_G64 MMA QMM + Fused SwiGLU (unified over K, WK, MT, NT)
// Uses DMLX_Q4_HALF_MMA_STEP_M16 to dequantize each weight tile once per pair of M-strips.
template <int K, int WK, int MT, int NT>
kernel void q38_qmm_mma_tpl(
    const device half* x            [[buffer(0)]],
    const device uint* w_q          [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]],
    const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y            [[buffer(4)]],
    constant int* dims              [[buffer(5)]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint tgx                        [[threadgroup_position_in_grid]]
) {
    constexpr int TN = MT * NT;
    threadgroup float2 part[(WK - 1) * TN * 32];
    if (MT == 1 && NT == 4) {
        dmlx_q4_mma_bn32_impl<half, bfloat16_t, K, WK, false>(
            x, (const device uchar*)w_q, scales, biases, y, part,
            dims[0], K, dims[2], 0, 0, dims[2], sgid, lane, tgx, 0u);
        return;
    }
    constexpr int BK = 128, GS = 64, BN = NT * 8;
    constexpr long ROW_BYTES = long(K) / 2;
    constexpr int GROUPS = K / GS;
    const int M = dims[0], N = dims[2];
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long y_col = long(tgx) * BN;
    const device uchar* wl = (const device uchar*)w_q + (y_col + long(fm)) * ROW_BYTES + 8 * fn_;
    const device half* x_base = x + 16 * fm;
    const int g_off = int(fn_) >> 2;
    const long sb_base = (y_col + long(fm)) * GROUPS + g_off;

    simdgroup_matrix<float, 8, 8> acc[MT][NT];
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int n = 0; n < NT; ++n) acc[m][n] = simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const int kg = k / GS;
        uint4 wq[NT];
        half sc[NT], bs[NT];
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            wq[n] = *((const device uint4*)(wl + long(n * 8) * ROW_BYTES + k / 2));
            sc[n] = half(scales[sb_base + long(n * 8) * GROUPS + kg]);
            bs[n] = half(biases[sb_base + long(n * 8) * GROUPS + kg]);
        }
        #pragma unroll
        for (int m = 0; m + 1 < MT; m += 2) {
            const int ra0 = min(int(fn_) + m * 8, M - 1);
            const int ra1 = min(int(fn_) + m * 8 + 1, M - 1);
            const int rb0 = min(int(fn_) + (m + 1) * 8, M - 1);
            const int rb1 = min(int(fn_) + (m + 1) * 8 + 1, M - 1);
            const vec<half, 8> xa0 = *((const device vec<half, 8>*)(x_base + long(ra0) * K + k));
            const vec<half, 8> xb0 = *((const device vec<half, 8>*)(x_base + long(ra0) * K + k + 8));
            const vec<half, 8> xa1 = *((const device vec<half, 8>*)(x_base + long(ra1) * K + k));
            const vec<half, 8> xb1 = *((const device vec<half, 8>*)(x_base + long(ra1) * K + k + 8));
            const vec<half, 8> ya0 = *((const device vec<half, 8>*)(x_base + long(rb0) * K + k));
            const vec<half, 8> yb0 = *((const device vec<half, 8>*)(x_base + long(rb0) * K + k + 8));
            const vec<half, 8> ya1 = *((const device vec<half, 8>*)(x_base + long(rb1) * K + k));
            const vec<half, 8> yb1 = *((const device vec<half, 8>*)(x_base + long(rb1) * K + k + 8));
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                DMLX_Q4_HALF_MMA_STEP_M16(acc[m][n], acc[m + 1][n], wq[n], sc[n], bs[n], xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
            }
        }
        if ((MT & 1) != 0) {
            constexpr int m = MT - 1;
            const int r0 = min(int(fn_) + m * 8, M - 1);
            const int r1 = min(int(fn_) + m * 8 + 1, M - 1);
            const vec<half, 8> xa0 = *((const device vec<half, 8>*)(x_base + long(r0) * K + k));
            const vec<half, 8> xb0 = *((const device vec<half, 8>*)(x_base + long(r0) * K + k + 8));
            const vec<half, 8> xa1 = *((const device vec<half, 8>*)(x_base + long(r1) * K + k));
            const vec<half, 8> xb1 = *((const device vec<half, 8>*)(x_base + long(r1) * K + k + 8));
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                DMLX_Q4_HALF_MMA_STEP(acc[m][n], wq[n], sc[n], bs[n], xa0, xa1, xb0, xb1);
            }
        }
    }
    if (sgid > 0) {
        const int base = (int(sgid) - 1) * TN;
        #pragma unroll
        for (int m = 0; m < MT; ++m)
            #pragma unroll
            for (int n = 0; n < NT; ++n)
                part[(base + m * NT + n) * 32 + int(lane)] = float2(acc[m][n].thread_elements()[0], acc[m][n].thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int rm = int(fn_) + m * 8;
            const bool ok0 = rm < M, ok1 = (rm + 1) < M;
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                float2 t = float2(acc[m][n].thread_elements()[0], acc[m][n].thread_elements()[1]);
                #pragma unroll
                for (int wk = 0; wk < WK - 1; ++wk) t += part[(wk * TN + m * NT + n) * 32 + int(lane)];
                if (ok0) y[long(rm) * N + y_col + long(n * 8) + long(fm)] = bfloat16_t(t.x);
                if (ok1) y[long(rm + 1) * N + y_col + long(n * 8) + long(fm)] = bfloat16_t(t.y);
            }
        }
    }
}

#define Q38_INST_QMM(NAME, K, WK, MT, NT) \
    template [[host_name(#NAME)]] kernel void q38_qmm_mma_tpl<K, WK, MT, NT>( \
        const device half*, const device uint*, const device bfloat16_t*, \
        const device bfloat16_t*, device bfloat16_t*, constant int*, uint, uint, uint)

Q38_INST_QMM(q38_qmm_sg8_ct2_k5120,   5120, 8, 1, 4);
Q38_INST_QMM(q38_qmm_sg8_ct2_k6144,   6144, 8, 1, 4);
Q38_INST_QMM(q38_qmm_sg8_ct2_k17408, 17408, 8, 1, 4);
Q38_INST_QMM(q38_qmm_sg8_ct1,         5120, 4, 1, 2);
Q38_INST_QMM(q38_qmm_sg16_ct2_k5120,  5120, 8, 2, 4);
Q38_INST_QMM(q38_qmm_sg16_ct2_k6144,  6144, 8, 2, 4);
Q38_INST_QMM(q38_qmm_sg16_ct2_k17408,17408, 8, 2, 4);
Q38_INST_QMM(q38_qmm_sg16_ct1,        5120, 4, 2, 2);
Q38_INST_QMM(q38_qmm_sg32_k5120,      5120, 8, 4, 2);
Q38_INST_QMM(q38_qmm_sg32_k6144,      6144, 8, 4, 2);
Q38_INST_QMM(q38_qmm_sg32_k17408,    17408, 8, 4, 2);
Q38_INST_QMM(q38_qmm_sg40_k5120,      5120, 8, 5, 1);
Q38_INST_QMM(q38_qmm_sg40_k6144,      6144, 8, 5, 1);
Q38_INST_QMM(q38_qmm_sg40_k17408,    17408, 8, 5, 1);
#undef Q38_INST_QMM

// Distinct wrapper for q38_qmm_sg8_lmhead (same geometry as sg8_ct2_k5120).
kernel void q38_qmm_sg8_lmhead(
    const device half* x            [[buffer(0)]],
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
    dmlx_q4_mma_bn32_impl<half, bfloat16_t, 5120, 8, false>(
        x, (const device uchar*)w_q, scales, biases, y, part,
        dims[0], 5120, dims[2], 0, 0, dims[2], sgid, lane, tgx, 0u);
}

template <int MT, int NT, int WK>
kernel void q38_qmm_swiglu_tpl(
    const device half* x          [[buffer(0)]],
    const device uint* gw_q       [[buffer(1)]],
    const device bfloat16_t* g_sc [[buffer(2)]],
    const device bfloat16_t* g_bi [[buffer(3)]],
    const device uint* uw_q       [[buffer(4)]],
    const device bfloat16_t* u_sc [[buffer(5)]],
    const device bfloat16_t* u_bi [[buffer(6)]],
    device half* y                [[buffer(7)]],
    constant int* dims            [[buffer(8)]],
    uint sgid                     [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint tgx                      [[threadgroup_position_in_grid]]
) {
    constexpr int K = 5120, BK = 128, GS = 64, BN = NT * 8, TN = MT * NT * 2;
    constexpr long ROW_BYTES = long(K) / 2;
    constexpr int GROUPS = K / GS;
    const int M = dims[0], N = dims[2];
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long y_col = long(tgx) * BN;
    const device uchar* gwl = (const device uchar*)gw_q + (y_col + long(fm)) * ROW_BYTES + 8 * fn_;
    const device uchar* uwl = (const device uchar*)uw_q + (y_col + long(fm)) * ROW_BYTES + 8 * fn_;
    const device half* x_base = x + 16 * fm;
    const int g_off = int(fn_) >> 2;
    const long sb_base = (y_col + long(fm)) * GROUPS + g_off;

    simdgroup_matrix<float, 8, 8> gacc[MT][NT], uacc[MT][NT];
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            gacc[m][n] = simdgroup_matrix<float, 8, 8>(0.0f);
            uacc[m][n] = simdgroup_matrix<float, 8, 8>(0.0f);
        }

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const int kg = k / GS;
        uint4 gwq[NT], uwq[NT];
        half gs[NT], gb[NT], us[NT], ub[NT];
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            gwq[n] = *((const device uint4*)(gwl + long(n * 8) * ROW_BYTES + k / 2));
            uwq[n] = *((const device uint4*)(uwl + long(n * 8) * ROW_BYTES + k / 2));
            gs[n] = half(g_sc[sb_base + long(n * 8) * GROUPS + kg]);
            gb[n] = half(g_bi[sb_base + long(n * 8) * GROUPS + kg]);
            us[n] = half(u_sc[sb_base + long(n * 8) * GROUPS + kg]);
            ub[n] = half(u_bi[sb_base + long(n * 8) * GROUPS + kg]);
        }
        #pragma unroll
        for (int m = 0; m + 1 < MT; m += 2) {
            const int ra0 = min(int(fn_) + m * 8, M - 1);
            const int ra1 = min(int(fn_) + m * 8 + 1, M - 1);
            const int rb0 = min(int(fn_) + (m + 1) * 8, M - 1);
            const int rb1 = min(int(fn_) + (m + 1) * 8 + 1, M - 1);
            const vec<half, 8> xa0 = *((const device vec<half, 8>*)(x_base + long(ra0) * K + k));
            const vec<half, 8> xb0 = *((const device vec<half, 8>*)(x_base + long(ra0) * K + k + 8));
            const vec<half, 8> xa1 = *((const device vec<half, 8>*)(x_base + long(ra1) * K + k));
            const vec<half, 8> xb1 = *((const device vec<half, 8>*)(x_base + long(ra1) * K + k + 8));
            const vec<half, 8> ya0 = *((const device vec<half, 8>*)(x_base + long(rb0) * K + k));
            const vec<half, 8> yb0 = *((const device vec<half, 8>*)(x_base + long(rb0) * K + k + 8));
            const vec<half, 8> ya1 = *((const device vec<half, 8>*)(x_base + long(rb1) * K + k));
            const vec<half, 8> yb1 = *((const device vec<half, 8>*)(x_base + long(rb1) * K + k + 8));
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                DMLX_Q4_HALF_MMA_STEP_M16(gacc[m][n], gacc[m + 1][n], gwq[n], gs[n], gb[n], xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
                DMLX_Q4_HALF_MMA_STEP_M16(uacc[m][n], uacc[m + 1][n], uwq[n], us[n], ub[n], xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
            }
        }
        if ((MT & 1) != 0) {
            constexpr int m = MT - 1;
            const int r0 = min(int(fn_) + m * 8, M - 1);
            const int r1 = min(int(fn_) + m * 8 + 1, M - 1);
            const vec<half, 8> xa0 = *((const device vec<half, 8>*)(x_base + long(r0) * K + k));
            const vec<half, 8> xb0 = *((const device vec<half, 8>*)(x_base + long(r0) * K + k + 8));
            const vec<half, 8> xa1 = *((const device vec<half, 8>*)(x_base + long(r1) * K + k));
            const vec<half, 8> xb1 = *((const device vec<half, 8>*)(x_base + long(r1) * K + k + 8));
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                DMLX_Q4_HALF_MMA_STEP(gacc[m][n], gwq[n], gs[n], gb[n], xa0, xa1, xb0, xb1);
                DMLX_Q4_HALF_MMA_STEP(uacc[m][n], uwq[n], us[n], ub[n], xa0, xa1, xb0, xb1);
            }
        }
    }
    threadgroup float2 part[(WK - 1) * TN * 32];
    if (sgid > 0) {
        const int base = (int(sgid) - 1) * TN;
        #pragma unroll
        for (int m = 0; m < MT; ++m)
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int idx = (m * NT + n) * 2;
                part[(base + idx + 0) * 32 + int(lane)] = float2(gacc[m][n].thread_elements()[0], gacc[m][n].thread_elements()[1]);
                part[(base + idx + 1) * 32 + int(lane)] = float2(uacc[m][n].thread_elements()[0], uacc[m][n].thread_elements()[1]);
            }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int rm = int(fn_) + m * 8;
            const bool ok0 = rm < M, ok1 = (rm + 1) < M;
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int idx = (m * NT + n) * 2;
                float2 gt = float2(gacc[m][n].thread_elements()[0], gacc[m][n].thread_elements()[1]);
                float2 ut = float2(uacc[m][n].thread_elements()[0], uacc[m][n].thread_elements()[1]);
                #pragma unroll
                for (int wk = 0; wk < WK - 1; ++wk) {
                    gt += part[(wk * TN + idx + 0) * 32 + int(lane)];
                    ut += part[(wk * TN + idx + 1) * 32 + int(lane)];
                }
                const float gx = float(bfloat16_t(gt.x)), gy = float(bfloat16_t(gt.y));
                const float ux = float(bfloat16_t(ut.x)), uy = float(bfloat16_t(ut.y));
                if (ok0) y[long(rm) * N + y_col + long(n * 8) + long(fm)] = half(bfloat16_t((gx / (1.0f + exp(-gx))) * ux));
                if (ok1) y[long(rm + 1) * N + y_col + long(n * 8) + long(fm)] = half(bfloat16_t((gy / (1.0f + exp(-gy))) * uy));
            }
        }
    }
}

#define Q38_INST_SWIGLU(NAME, MT, NT, WK) \
    template [[host_name(#NAME)]] kernel void q38_qmm_swiglu_tpl<MT, NT, WK>( \
        const device half*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, \
        const device uint*, const device bfloat16_t*, const device bfloat16_t*, \
        device half*, constant int*, uint, uint, uint)

Q38_INST_SWIGLU(q38_qmm_sg8_swiglu,  1, 2, 8);
Q38_INST_SWIGLU(q38_qmm_sg16_swiglu, 2, 2, 8);
Q38_INST_SWIGLU(q38_qmm_sg32_swiglu, 4, 1, 4);
Q38_INST_SWIGLU(q38_qmm_sg40_swiglu, 5, 1, 4);
#undef Q38_INST_SWIGLU

// 3. GDN Conv+Post, DFS Recurrence, Verify Tail, and Commit
inline void q38_gdn_conv_post_store(
    float4 acc, uint n, uint hs, uint lane,
    const device float* q_norm_w, const device float* k_norm_w,
    const device bfloat16_t* a_in, const device bfloat16_t* b_in,
    const device float* dt_bias, const device float* e_a_log,
    device float* q_full, device float* k_full, device float* v_out,
    device float* beta_out, device float* g_out
) {
    constexpr uint HV = 48, HK = 16, HK2 = 32, D = 128;
    const float4 vals = acc / (float4(1.0f) + exp(-acc));
    if (hs < HK) {
        const float4 sq = vals * vals;
        const float inv_rms = rsqrt(simd_sum((sq.x + sq.y) + (sq.z + sq.w)) * (1.0f / 128.0f) + 1e-6f);
        *((device float4*)(q_full + (n * HK + hs) * D + lane * 4u)) = vals * inv_rms * *((const device float4*)(q_norm_w + lane * 4u));
    } else if (hs < HK2) {
        const uint kh = hs - HK;
        const float4 sq = vals * vals;
        const float inv_rms = rsqrt(simd_sum((sq.x + sq.y) + (sq.z + sq.w)) * (1.0f / 128.0f) + 1e-6f);
        *((device float4*)(k_full + (n * HK + kh) * D + lane * 4u)) = vals * inv_rms * *((const device float4*)(k_norm_w + lane * 4u));
    } else {
        const uint vh = hs - HK2;
        *((device float4*)(v_out + (n * HV + vh) * D + lane * 4u)) = vals;
        if (lane == 0u) {
            const uint h_idx = n * HV + vh;
            beta_out[h_idx] = float(bfloat16_t(1.0f / (1.0f + exp(-float(b_in[h_idx])))));
            const float xa = float(a_in[h_idx]) + dt_bias[vh];
            const float sp = max(xa, 0.0f) + log(1.0f + exp(-abs(xa)));
            g_out[h_idx] = exp(-e_a_log[vh] * sp);
        }
    }
}

kernel void q38_gdn_tree_conv_post(
    const device float* conv_state  [[buffer(0)]],
    const device bfloat16_t* qkv_lin[[buffer(1)]],
    const device float* conv_w      [[buffer(2)]],
    const device int* conv_idx      [[buffer(3)]],
    const device float* q_norm_w    [[buffer(4)]],
    const device float* k_norm_w    [[buffer(5)]],
    const device bfloat16_t* a_in   [[buffer(6)]],
    const device bfloat16_t* b_in   [[buffer(7)]],
    const device float* dt_bias     [[buffer(8)]],
    const device float* e_a_log     [[buffer(9)]],
    device float* q_full            [[buffer(10)]],
    device float* k_full            [[buffer(11)]],
    device float* v_out             [[buffer(12)]],
    device float* beta_out          [[buffer(13)]],
    device float* g_out             [[buffer(14)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint2 tgid                      [[threadgroup_position_in_grid]]
) {
    constexpr uint NTOT = 80, D = 128, QKV = 10240;
    const uint lane = tid & 31u;
    const uint work = tgid.y * 4u + (tid >> 5);
    const uint n = work / NTOT, hs = work % NTOT;
    const uint ch0 = hs * D + lane * 4u;
    float4 acc = float4(0.0f);
    #pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        const int row = conv_idx[n * 4u + uint(tap)];
        const float4 xv = (row < 3)
            ? *((const device float4*)(conv_state + uint(row) * QKV + ch0))
            : float4(*((const device vec<bfloat16_t, 4>*)(qkv_lin + uint(row - 3) * QKV + ch0)));
        acc = fma(xv, *((const device float4*)(conv_w + uint(tap) * QKV + ch0)), acc);
    }
    q38_gdn_conv_post_store(acc, n, hs, lane, q_norm_w, k_norm_w, a_in, b_in, dt_bias, e_a_log, q_full, k_full, v_out, beta_out, g_out);
}

kernel void q38_gdn_prefill_conv_post(
    const device float* conv_state  [[buffer(0)]],
    const device bfloat16_t* qkv_lin[[buffer(1)]],
    const device float* conv_w      [[buffer(2)]],
    const device float* q_norm_w    [[buffer(3)]],
    const device float* k_norm_w    [[buffer(4)]],
    const device bfloat16_t* a_in   [[buffer(5)]],
    const device bfloat16_t* b_in   [[buffer(6)]],
    const device float* dt_bias     [[buffer(7)]],
    const device float* e_a_log     [[buffer(8)]],
    device float* q_full            [[buffer(9)]],
    device float* k_full            [[buffer(10)]],
    device float* v_out             [[buffer(11)]],
    device float* beta_out          [[buffer(12)]],
    device float* g_out             [[buffer(13)]],
    constant uint* S_in             [[buffer(14)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint2 tgid                      [[threadgroup_position_in_grid]]
) {
    constexpr uint NTOT = 80, D = 128, QKV = 10240;
    const uint lane = tid & 31u;
    const uint work = tgid.y * 4u + (tid >> 5);
    const uint n = work / NTOT;
    if (n >= S_in[0]) return;
    const uint hs = work % NTOT;
    const uint ch0 = hs * D + lane * 4u;
    float4 acc = float4(0.0f);
    #pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        const int src_row = int(n) + tap;
        const float4 xv = (src_row < 3)
            ? *((const device float4*)(conv_state + uint(src_row) * QKV + ch0))
            : float4(*((const device vec<bfloat16_t, 4>*)(qkv_lin + uint(src_row - 3) * QKV + ch0)));
        acc = fma(xv, *((const device float4*)(conv_w + uint(tap) * QKV + ch0)), acc);
    }
    q38_gdn_conv_post_store(acc, n, hs, lane, q_norm_w, k_norm_w, a_in, b_in, dt_bias, e_a_log, q_full, k_full, v_out, beta_out, g_out);
}

inline void q38_gdn_dfs_loop(
    float4 base_state, int n_steps, uint hv, uint hk, uint dv, uint dk,
    const device float* q, const device float* k, const device float* v,
    const device float* g, const device float* beta,
    const device int* dfs_node, const device int* dfs_load, const device int* dfs_save,
    device float* y
) {
    constexpr uint HV = 48, D = 128, HVD = 6144, HKD = 2048;
    float4 state = float4(0.0f);
    float4 stk[4];
    for (int step = 0; step < n_steps; ++step) {
        const int ld = dfs_load[step];
        if (ld == -1) state = base_state;
        else if (ld >= 0) state = stk[ld];
        const uint node = uint(dfs_node[step]);
        const uint tok_base = node * HVD + hv * D;
        const uint qk_base = node * HKD + hk * D;
        const uint h_idx = node * HV + hv;
        const float4 k4 = *((const device float4*)(k + qk_base + 4u * dk));
        const float4 q4 = *((const device float4*)(q + qk_base + 4u * dk));
        state *= g[h_idx];
        const float4 prod_k = state * k4;
        const float kv = simd_sum((prod_k.x + prod_k.y) + (prod_k.z + prod_k.w));
        state = fma(k4, float4((v[tok_base + dv] - kv) * beta[h_idx]), state);
        const float4 prod_q = state * q4;
        const float out = simd_sum((prod_q.x + prod_q.y) + (prod_q.z + prod_q.w));
        if (dk == 0u) y[tok_base + dv] = out;
        const int sv = dfs_save[step];
        if (sv >= 0) stk[sv] = state;
    }
}

kernel void q38_gdn_tree_dfs_rec(
    const device float* q         [[buffer(0)]],
    const device float* k         [[buffer(1)]],
    const device float* v         [[buffer(2)]],
    const device float* g         [[buffer(3)]],
    const device float* beta      [[buffer(4)]],
    const device bfloat16_t* s_in [[buffer(5)]],
    const device int* dfs_node    [[buffer(6)]],
    const device int* dfs_load    [[buffer(7)]],
    const device int* dfs_save    [[buffer(8)]],
    device float* y               [[buffer(9)]],
    constant int* n_steps_in      [[buffer(10)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint3 tgid                    [[threadgroup_position_in_grid]]
) {
    constexpr uint D = 128;
    const uint hv = tgid.z, hk = hv / 3u, dv = tgid.y * 4u + (tid >> 5), dk = tid & 31u;
    const device vec<bfloat16_t, 4>* i_state = (const device vec<bfloat16_t, 4>*)(s_in + (hv * D + dv) * D);
    q38_gdn_dfs_loop(float4(i_state[dk]), n_steps_in[0], hv, hk, dv, dk, q, k, v, g, beta, dfs_node, dfs_load, dfs_save, y);
}

kernel void q38_gdn_tree_dfs_rec_fused(
    const device float* q         [[buffer(0)]],
    const device float* k         [[buffer(1)]],
    const device float* v         [[buffer(2)]],
    const device float* g         [[buffer(3)]],
    const device float* beta      [[buffer(4)]],
    device bfloat16_t* s_io       [[buffer(5)]],
    const device int* dfs_node    [[buffer(6)]],
    const device int* dfs_load    [[buffer(7)]],
    const device int* dfs_save    [[buffer(8)]],
    device float* y               [[buffer(9)]],
    constant int* n_steps_in      [[buffer(10)]],
    const device float* prev_k    [[buffer(11)]],
    const device float* prev_v    [[buffer(12)]],
    const device float* prev_g    [[buffer(13)]],
    const device float* prev_beta [[buffer(14)]],
    const device int* prev_path   [[buffer(15)]],
    constant int* prev_plen_in    [[buffer(16)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint3 tgid                    [[threadgroup_position_in_grid]]
) {
    constexpr uint HV = 48, D = 128, HVD = 6144, HKD = 2048;
    const uint hv = tgid.z, hk = hv / 3u, dv = tgid.y * 4u + (tid >> 5), dk = tid & 31u;
    device vec<bfloat16_t, 4>* i_state = (device vec<bfloat16_t, 4>*)(s_io + (hv * D + dv) * D);
    float4 base_state = float4(i_state[dk]);
    const int prev_plen = prev_plen_in[0];
    if (prev_plen > 0) {
        for (int step = 0; step < prev_plen; ++step) {
            const uint node = uint(prev_path[step]);
            const uint tok_base = node * HVD + hv * D;
            const uint qk_base = node * HKD + hk * D;
            const uint h_idx = node * HV + hv;
            const float4 k4 = *((const device float4*)(prev_k + qk_base + 4u * dk));
            base_state *= prev_g[h_idx];
            const float4 prod_k = base_state * k4;
            const float kv = simd_sum((prod_k.x + prod_k.y) + (prod_k.z + prod_k.w));
            base_state = fma(k4, float4((prev_v[tok_base + dv] - kv) * prev_beta[h_idx]), base_state);
        }
        i_state[dk] = vec<bfloat16_t, 4>(base_state);
    }
    q38_gdn_dfs_loop(base_state, n_steps_in[0], hv, hk, dv, dk, q, k, v, g, beta, dfs_node, dfs_load, dfs_save, y);
}

kernel void q38_gdn_verify_tail(
    const device float* y      [[buffer(0)]],
    const device bfloat16_t* z [[buffer(1)]],
    const device float* norm_w [[buffer(2)]],
    device half* out           [[buffer(3)]],
    constant float* eps_in     [[buffer(4)]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint2 tgid                 [[threadgroup_position_in_grid]]
) {
    const uint lane = tid & 31u;
    const uint row = tgid.y * 4u + (tid >> 5);
    const float4 x = *((const device float4*)(y + row * 128u + lane * 4u));
    const float4 sq = x * x;
    const float inv = precise::rsqrt(simd_sum((sq.x + sq.y) + (sq.z + sq.w)) / 128.0f + eps_in[0]);
    const float4 yw = (x * inv) * *((const device float4*)(norm_w + lane * 4u));
    const float4 g = float4(*((const device vec<bfloat16_t, 4>*)(z + row * 128u + lane * 4u)));
    const float4 sy = 1.0f / (1.0f + precise::exp(abs(g)));
    const float4 sig = select(1.0f - sy, sy, g < 0.0f);
    *((device half4*)(out + row * 128u + lane * 4u)) = half4(vec<bfloat16_t, 4>((g * sig) * yw));
}

inline void q38_gdn_commit_conv_impl(device float* conv_state, const device bfloat16_t* qkv, const device int* path, int plen, uint ch) {
    constexpr uint QKV = 10240;
    if (ch >= QKV) return;
    float old0 = conv_state[0 * QKV + ch], old1 = conv_state[1 * QKV + ch], old2 = conv_state[2 * QKV + ch];
    float nw[3];
    for (int s = 0; s < 3; ++s) {
        int idx = plen - 3 + s;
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

kernel void q38_gdn_commit_conv(
    device float* conv_state     [[buffer(0)]],
    const device bfloat16_t* qkv [[buffer(1)]],
    const device int* path       [[buffer(2)]],
    constant int* path_len_in    [[buffer(3)]],
    uint ch                      [[thread_position_in_grid]]
) {
    q38_gdn_commit_conv_impl(conv_state, qkv, path, path_len_in[0], ch);
}

kernel void q38_gdn_commit_conv_gpu(
    device float* conv_state     [[buffer(0)]],
    const device bfloat16_t* qkv [[buffer(1)]],
    const device int* path       [[buffer(2)]],
    const device uint* acc_meta  [[buffer(3)]],
    uint ch                      [[thread_position_in_grid]]
) {
    q38_gdn_commit_conv_impl(conv_state, qkv, path, int(acc_meta[0]), ch);
}

kernel void q38_gdn_commit_ssm(
    device bfloat16_t* s_io   [[buffer(0)]],
    const device float* k     [[buffer(1)]],
    const device float* v     [[buffer(2)]],
    const device float* g     [[buffer(3)]],
    const device float* beta  [[buffer(4)]],
    const device int* path    [[buffer(5)]],
    constant int* path_len_in [[buffer(6)]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint3 tgid                [[threadgroup_position_in_grid]]
) {
    constexpr uint HV = 48, D = 128, HVD = 6144, HKD = 2048;
    const uint hv = tgid.z, hk = hv / 3u, dv = tgid.y * 4u + (tid >> 5), dk = tid & 31u;
    const int plen = path_len_in[0];
    device vec<bfloat16_t, 4>* st = (device vec<bfloat16_t, 4>*)(s_io + (hv * D + dv) * D);
    float4 state = float4(st[dk]);
    for (int step = 0; step < plen; ++step) {
        const uint node = uint(path[step]);
        const uint tok_base = node * HVD + hv * D;
        const uint qk_base = node * HKD + hk * D;
        const uint h_idx = node * HV + hv;
        const float4 k4 = *((const device float4*)(k + qk_base + 4u * dk));
        state *= g[h_idx];
        const float4 prod_k = state * k4;
        const float kv = simd_sum((prod_k.x + prod_k.y) + (prod_k.z + prod_k.w));
        state = fma(k4, float4((v[tok_base + dv] - kv) * beta[h_idx]), state);
    }
    st[dk] = vec<bfloat16_t, 4>(state);
}

kernel void q38_gdn_prefill_update_conv(
    device float* conv_state        [[buffer(0)]],
    const device bfloat16_t* qkv_lin[[buffer(1)]],
    constant uint* params           [[buffer(2)]],
    device float* cp_conv_out       [[buffer(3)]],
    uint gid                        [[thread_position_in_grid]]
) {
    constexpr uint QKV = 10240;
    if (gid >= QKV) return;
    const uint S = params[0], cp_row = params[1];
    float nv[3];
    for (uint j = 0u; j < 3u; ++j) {
        const int idx = int(S) - 3 + int(j);
        nv[j] = (idx < 0) ? conv_state[uint(idx + 3) * QKV + gid] : float(qkv_lin[uint(idx) * QKV + gid]);
    }
    if (cp_row >= 3u) {
        cp_conv_out[0u * QKV + gid] = float(qkv_lin[(cp_row - 3u) * QKV + gid]);
        cp_conv_out[1u * QKV + gid] = float(qkv_lin[(cp_row - 2u) * QKV + gid]);
        cp_conv_out[2u * QKV + gid] = float(qkv_lin[(cp_row - 1u) * QKV + gid]);
    }
    conv_state[0u * QKV + gid] = nv[0];
    conv_state[1u * QKV + gid] = nv[1];
    conv_state[2u * QKV + gid] = nv[2];
}

kernel void q38_gdn_prefill_rec(
    const device float* q    [[buffer(0)]],
    const device float* k    [[buffer(1)]],
    const device float* v    [[buffer(2)]],
    const device float* g    [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    device bfloat16_t* s_io  [[buffer(5)]],
    device float* y          [[buffer(6)]],
    constant uint* S_in      [[buffer(7)]],
    uint tid                 [[thread_index_in_threadgroup]],
    uint3 tgid               [[threadgroup_position_in_grid]]
) {
    constexpr uint HV = 48, D = 128, HVD = 6144, HKD = 2048;
    const uint hv = tgid.z, hk = hv / 3u, dv = tgid.y * 4u + (tid >> 5), dk = tid & 31u;
    const uint S = S_in[0];
    device vec<bfloat16_t, 4>* s_row = (device vec<bfloat16_t, 4>*)(s_io + (hv * D + dv) * D);
    float4 state = float4(s_row[dk]);
    for (uint s = 0u; s < S; ++s) {
        const uint tok_base = s * HVD + hv * D;
        const uint qk_base = s * HKD + hk * D;
        const uint h_idx = s * HV + hv;
        const float4 k4 = *((const device float4*)(k + qk_base + 4u * dk));
        const float4 q4 = *((const device float4*)(q + qk_base + 4u * dk));
        state *= g[h_idx];
        const float4 prod_k = state * k4;
        const float kv = simd_sum((prod_k.x + prod_k.y) + (prod_k.z + prod_k.w));
        state = fma(k4, float4((v[tok_base + dv] - kv) * beta[h_idx]), state);
        const float4 prod_q = state * q4;
        const float out_val = simd_sum((prod_q.x + prod_q.y) + (prod_q.z + prod_q.w));
        if (dk == 0u) y[tok_base + dv] = out_val;
    }
    s_row[dk] = vec<bfloat16_t, 4>(state);
}

kernel void q38_gdn_prefill_pipe(
    const device float* q     [[buffer(0)]], // [S, 16, 128]
    const device float* k     [[buffer(1)]], // [S, 16, 128]
    const device float* v     [[buffer(2)]], // [S, 48, 128]
    const device float* g     [[buffer(3)]], // [S, 48]
    const device float* beta  [[buffer(4)]], // [S, 48]
    device bfloat16_t* s_io   [[buffer(5)]], // [48, 128, 128] bf16 (in-place)
    device float* y           [[buffer(6)]], // [S, 48, 128]
    constant uint* params     [[buffer(7)]], // [S, cp_row]
    device bfloat16_t* cp_s_out [[buffer(8)]], // [48, 128, 128] bf16 (valid when cp_row > 0)
    uint tid                  [[thread_index_in_threadgroup]],
    uint2 tgid                [[threadgroup_position_in_grid]] // (dv_blk=0..7, hv=0..47)
) {
    constexpr uint TB = 12u, DB = 16u, D = 128u, HK = 16u, HV = 48u;
    const uint S = params[0];
    const uint cp_row = params[1];
    const uint hv = tgid.y;
    const uint hk = hv / 3u;
    const uint dv0 = tgid.x * DB;
    const uint rg = tid >> 3u;   // 0..15
    const uint seg = tid & 7u;   // 0..7

    threadgroup float k_s[TB][D];
    threadgroup float q_s[TB][D];
    threadgroup float v_s[TB][DB];
    threadgroup float g_s[TB];
    threadgroup float b_s[TB];

    device vec<bfloat16_t, 4>* s_row = (device vec<bfloat16_t, 4>*)(s_io + (size_t)(hv * D + dv0 + rg) * D);
    float4 st[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) st[i] = float4(s_row[seg + 8u * i]);

    const device float* k_base = k + hk * D;
    const device float* q_base = q + hk * D;
    const device float* v_base = v + hv * D + dv0;
    device float* y_base = y + hv * D + dv0;
    constexpr size_t krow = (size_t)HK * D;
    constexpr size_t vrow = (size_t)HV * D;

    for (uint t0 = 0u; t0 < S; t0 += TB) {
        const uint tt = min(TB, S - t0);
        for (uint j = 0u; j < 3u; ++j) {
            const uint p = tid + j * 128u;
            if (p < tt * 32u) {
                const uint r = p >> 5u;
                const uint c4 = p & 31u;
                const size_t off = (size_t)(t0 + r) * krow + 4u * c4;
                *(threadgroup float4*)(&k_s[r][4u * c4]) = *(const device float4*)(k_base + off);
                *(threadgroup float4*)(&q_s[r][4u * c4]) = *(const device float4*)(q_base + off);
            }
        }
        if (tid < tt * 4u) {
            const uint r = tid >> 2u;
            const uint c4 = tid & 3u;
            *(threadgroup float4*)(&v_s[r][4u * c4]) = *(const device float4*)(v_base + (size_t)(t0 + r) * vrow + 4u * c4);
        }
        if (tid < tt) {
            g_s[tid] = g[(size_t)(t0 + tid) * HV + hv];
            b_s[tid] = beta[(size_t)(t0 + tid) * HV + hv];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0u; t < tt; ++t) {
            const float gc = g_s[t];
            const float bc = b_s[t];
            const float vc = v_s[t][rg];
            float4 kc[4];
            float2 a2 = float2(0.0f);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                kc[i] = *(const threadgroup float4*)(&k_s[t][4u * (seg + 8u * i)]);
                st[i] *= gc;
                a2 = fma(st[i].xy, kc[i].xy, a2);
                a2 = fma(st[i].zw, kc[i].zw, a2);
            }
            float p = a2.x + a2.y;
            p += simd_shuffle_xor(p, 4u);
            p += simd_shuffle_xor(p, 2u);
            p += simd_shuffle_xor(p, 1u);
            const float delta = (vc - p) * bc;
            float2 o2 = float2(0.0f);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const float4 qc = *(const threadgroup float4*)(&q_s[t][4u * (seg + 8u * i)]);
                st[i] = fma(kc[i], float4(delta), st[i]);
                o2 = fma(st[i].xy, qc.xy, o2);
                o2 = fma(st[i].zw, qc.zw, o2);
            }
            float o = o2.x + o2.y;
            o += simd_shuffle_xor(o, 4u);
            o += simd_shuffle_xor(o, 2u);
            o += simd_shuffle_xor(o, 1u);
            if (seg == 0u) y_base[(size_t)(t0 + t) * vrow + rg] = o;
            if (cp_row > 0u && t0 + t + 1u == cp_row) {
                device vec<bfloat16_t, 4>* cp_p = (device vec<bfloat16_t, 4>*)(cp_s_out + (size_t)(hv * D + dv0 + rg) * D);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) cp_p[seg + 8u * i] = vec<bfloat16_t, 4>(st[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) s_row[seg + 8u * i] = vec<bfloat16_t, 4>(st[i]);
}



// 4. Full-Attn: Q/KV Norm+RoPE, SDPA Verify (single/partial/paged/q8), Prefill SDPA, Compaction
inline bfloat16_t q38_norm_partial_rope_hd256(
    float v, const device float* norm_w, const device float* cos_row, const device float* sin_row,
    float eps, uint tid, threadgroup float* red, threadgroup bfloat16_t* sh
) {
    constexpr uint D = 256, RD = 64;
    float ss = simd_sum(v * v);
    if ((tid & 31u) == 0u) red[tid >> 5u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float s2 = simd_sum((tid < 8u) ? red[tid] : 0.0f);
        if (tid == 0u) red[0] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(D) + eps);
    bfloat16_t qn = bfloat16_t((v * inv) * norm_w[tid]);
    if (tid < RD) sh[tid] = qn;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < RD) {
        const float xv = float(sh[tid]);
        const float rv = (tid < 32u) ? -float(sh[tid + 32u]) : float(sh[tid - 32u]);
        return bfloat16_t(xv * cos_row[tid] + rv * sin_row[tid]);
    }
    return qn;
}

template <bool TRANSPOSED_L8, bool DO_WHT>
kernel void q38_q_norm_rope_tpl(
    const device bfloat16_t* q_packed [[buffer(0)]],
    const device float* q_norm_w      [[buffer(1)]],
    const device float* cos_in        [[buffer(2)]],
    const device float* sin_in        [[buffer(3)]],
    device bfloat16_t* q_out          [[buffer(4)]],
    constant uint* params             [[buffer(5)]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint2 tgid                        [[threadgroup_position_in_grid]]
) {
    constexpr uint H = 24, D = 256, RD = 64;
    const uint L = params[0];
    const float eps = as_type<float>(params[1]);
    const uint h = tgid.x, l = tgid.y;
    if (!TRANSPOSED_L8 && (l >= L || h >= H)) return;
    device bfloat16_t* out_row = TRANSPOSED_L8 ? (q_out + (h * 8u + l) * D) : (q_out + (l * H + h) * D);
    if (TRANSPOSED_L8 && l >= L) { out_row[tid] = bfloat16_t(0.0f); return; }
    const device bfloat16_t* in_row = q_packed + (l * H + h) * (2u * D);
    threadgroup float red[8];
    threadgroup bfloat16_t sh[RD];
    bfloat16_t qrot = q38_norm_partial_rope_hd256(float(in_row[tid]), q_norm_w, cos_in + l * RD, sin_in + l * RD, eps, tid, red, sh);
    if (DO_WHT) {
        threadgroup float wbuf[256];
        wbuf[tid] = float(qrot);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dmlx_wht256_tg(wbuf, tid);
        out_row[tid] = bfloat16_t(wbuf[tid]);
    } else {
        out_row[tid] = qrot;
    }
}

template [[host_name("q38_attn_q_norm_rope")]] kernel void q38_q_norm_rope_tpl<true, false>(
    const device bfloat16_t*, const device float*, const device float*, const device float*, device bfloat16_t*, constant uint*, uint, uint2);
template [[host_name("q38_attn_q_norm_rope_wht")]] kernel void q38_q_norm_rope_tpl<true, true>(
    const device bfloat16_t*, const device float*, const device float*, const device float*, device bfloat16_t*, constant uint*, uint, uint2);
template [[host_name("q38_prefill_q_norm_rope")]] kernel void q38_q_norm_rope_tpl<false, false>(
    const device bfloat16_t*, const device float*, const device float*, const device float*, device bfloat16_t*, constant uint*, uint, uint2);

template <uint TAG>
kernel void q38_kv_norm_rope_write_bf16_tpl(
    const device bfloat16_t* k_lin [[buffer(0)]],
    const device bfloat16_t* v_lin [[buffer(1)]],
    const device float* k_norm_w   [[buffer(2)]],
    const device float* cos_in     [[buffer(3)]],
    const device float* sin_in     [[buffer(4)]],
    device bfloat16_t* k_slab      [[buffer(5)]],
    device bfloat16_t* v_slab      [[buffer(6)]],
    constant uint* params          [[buffer(7)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]]
) {
    constexpr uint HKV = 4, D = 256, RD = 64;
    const uint old_len = params[0], cap = params[1];
    const float eps = as_type<float>(params[2]);
    const uint h = tgid.x, l = tgid.y;
    const uint in_off = (l * HKV + h) * D;
    const uint dst_off = (h * cap + old_len + l) * D;
    v_slab[dst_off + tid] = v_lin[in_off + tid];
    threadgroup float red[8];
    threadgroup bfloat16_t sh[RD];
    k_slab[dst_off + tid] = q38_norm_partial_rope_hd256(float(k_lin[in_off + tid]), k_norm_w, cos_in + l * RD, sin_in + l * RD, eps, tid, red, sh);
}

template [[host_name("q38_attn_kv_norm_rope_write")]] kernel void q38_kv_norm_rope_write_bf16_tpl<0u>(
    const device bfloat16_t*, const device bfloat16_t*, const device float*, const device float*, const device float*, device bfloat16_t*, device bfloat16_t*, constant uint*, uint, uint2);
template [[host_name("q38_attn_kv_norm_rope_write_paged")]] kernel void q38_kv_norm_rope_write_bf16_tpl<1u>(
    const device bfloat16_t*, const device bfloat16_t*, const device float*, const device float*, const device float*, device bfloat16_t*, device bfloat16_t*, constant uint*, uint, uint2);

kernel void q38_attn_kv_norm_rope_write_q8(
    const device bfloat16_t* k_lin [[buffer(0)]],
    const device bfloat16_t* v_lin [[buffer(1)]],
    const device float* k_norm_w   [[buffer(2)]],
    const device float* cos_in     [[buffer(3)]],
    const device float* sin_in     [[buffer(4)]],
    device bfloat16_t* k_slab      [[buffer(5)]],
    device bfloat16_t* v_slab      [[buffer(6)]],
    device char* k_q8              [[buffer(7)]],
    device half* k_sc              [[buffer(8)]],
    device char* v_q8              [[buffer(9)]],
    device half* v_sc              [[buffer(10)]],
    constant uint* params          [[buffer(11)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]]
) {
    constexpr uint HKV = 4, D = 256, RD = 64;
    const uint bf16_old = params[0], bf16_cap = params[1];
    const float eps = as_type<float>(params[2]);
    const uint q8_old = params[3], q8_cap = params[4];
    const uint h = tgid.x, l = tgid.y;
    const uint in_off = (l * HKV + h) * D;
    const size_t bf16_dst = ((size_t)h * (size_t)bf16_cap + (size_t)(bf16_old + l)) * D;
    const size_t q8_dst = ((size_t)h * (size_t)q8_cap + (size_t)(q8_old + l)) * D;
    const size_t sc_dst = (size_t)h * (size_t)q8_cap + (size_t)(q8_old + l);

    const bfloat16_t v_val = v_lin[in_off + tid];
    v_slab[bf16_dst + tid] = v_val;
    threadgroup float red[8];
    threadgroup bfloat16_t sh[RD];
    const bfloat16_t krot_bf = q38_norm_partial_rope_hd256(float(k_lin[in_off + tid]), k_norm_w, cos_in + l * RD, sin_in + l * RD, eps, tid, red, sh);
    k_slab[bf16_dst + tid] = krot_bf;

    threadgroup float wbuf[256];
    wbuf[tid] = float(krot_bf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dmlx_wht256_tg(wbuf, tid);
    const float k_scale = max(dmlx_tg_absmax256(wbuf[tid], red, tid) / 127.0f, 1e-6f);
    k_q8[q8_dst + tid] = char(clamp(rint(wbuf[tid] / k_scale), -127.0f, 127.0f));
    if (tid == 0u) k_sc[sc_dst] = half(k_scale);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    wbuf[tid] = float(v_val);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dmlx_wht256_tg(wbuf, tid);
    const float v_scale = max(dmlx_tg_absmax256(wbuf[tid], red, tid) / 127.0f, 1e-6f);
    v_q8[q8_dst + tid] = char(clamp(rint(wbuf[tid] / v_scale), -127.0f, 127.0f));
    if (tid == 0u) v_sc[sc_dst] = half(v_scale);
}

// Unified FlashAttention verify softmax step (shared across single, partial, and paged partial).
template <int SS, int PS>
inline void q38_sdpa_tile_softmax(
    threadgroup float* Sp, threadgroup bfloat16_t* P,
    threadgroup float* st_m, threadgroup float* st_l, threadgroup float* st_a,
    uint q_local, uint ltid, int r, int cp, float sv0, float sv1
) {
    float rmax = max(sv0, sv1);
    for (int off = 1; off < 16; off <<= 1) rmax = max(rmax, simd_shuffle_xor(rmax, ushort(off)));
    const uint mr = q_local * 8u + uint(r);
    float m_old = st_m[mr];
    float m_new = max(m_old, rmax);
    float p0 = (m_new == -INFINITY) ? 0.0f : exp(sv0 - m_new);
    float p1 = (m_new == -INFINITY) ? 0.0f : exp(sv1 - m_new);
    P[mr * PS + cp + 0] = bfloat16_t(p0);
    P[mr * PS + cp + 1] = bfloat16_t(p1);
    float rsum = p0 + p1;
    for (int off = 1; off < 16; off <<= 1) rsum += simd_shuffle_xor(rsum, ushort(off));
    if ((ltid & 15u) == 0u) {
        float alpha = (m_new == -INFINITY) ? 1.0f : exp(m_old - m_new);
        st_a[mr] = alpha;
        st_l[mr] = st_l[mr] * alpha + rsum;
        st_m[mr] = m_new;
    }
}

template <int QG, int SS, int PS>
struct Q38SdpaTg {
    float Sp[QG * 4 * 8 * SS];
    bfloat16_t P[QG * 8 * PS];
    float st_m[QG * 8];
    float st_l[QG * 8];
    float st_a[QG * 8];
};

template <bool IS_SPLIT>
inline void q38_sdpa_verify_dense_impl(
    const device bfloat16_t* q, const device bfloat16_t* k, const device bfloat16_t* v,
    constant uint* params, const device uchar* mask_in,
    device half* out, const device bfloat16_t* q_pack,
    device float* o_part, device float* ml_part,
    const device bfloat16_t* pk, const device bfloat16_t* pv,
    threadgroup Q38SdpaTg<IS_SPLIT ? 6 : 1, IS_SPLIT ? 32 : 36, IS_SPLIT ? 32 : 40>& tg,
    uint tid, uint2 tgid
) {
    constexpr int D = 256, BK = 32;
    constexpr int SS = IS_SPLIT ? 32 : 36;
    constexpr int PS = IS_SPLIT ? 32 : 40;
    const uint q_local = IS_SPLIT ? (tid / 128u) : 0u;
    const uint ltid = IS_SPLIT ? (tid % 128u) : tid;
    const uint sg = ltid >> 5u;
    const uint lane = ltid & 31u;
    const int h = IS_SPLIT ? int(tgid.x) : (int(tgid.x) / 6);
    const int qh = IS_SPLIT ? int(tgid.x * 6u + q_local) : int(tgid.x);
    const int split = IS_SPLIT ? int(tgid.y) : 0;

    const int T = int(params[0]), L = int(params[1]), chunk = int(params[2]);
    const float scale = as_type<float>(params[4]);
    const bool use_mask = params[5] != 0u;
    const int mask_prefix_len = int(params[6]), cap = int(params[7]);
    const int prefix_len = int(params[8]), prefix_cap = int(params[9]);
    const int t_begin = IS_SPLIT ? (split * chunk) : 0;
    const int t_end = IS_SPLIT ? min(t_begin + chunk, T) : T;
    const int khs = cap * D, pkhs = prefix_cap * D, tail_T = T - prefix_len;
    if (IS_SPLIT && t_begin >= t_end) {
        if (ltid < 8u) {
            ml_part[((split * 24 + qh) * 8 + int(ltid)) * 2] = -INFINITY;
            ml_part[((split * 24 + qh) * 8 + int(ltid)) * 2 + 1] = 0.0f;
        }
        return;
    }

    threadgroup float* Sp = tg.Sp;
    threadgroup bfloat16_t* P = tg.P;
    threadgroup float* st_m = tg.st_m;
    threadgroup float* st_l = tg.st_l;
    threadgroup float* st_a = tg.st_a;

    const device bfloat16_t* qp = q + qh * 8 * D + int(sg) * 64;
    simdgroup_matrix<bfloat16_t, 8, 8> qa[8];
    #pragma unroll
    for (int dk = 0; dk < 8; ++dk) simdgroup_load(qa[dk], qp + dk * 8, D);
    const device bfloat16_t* kh = k + h * khs + int(sg) * 64;
    const device bfloat16_t* vh = v + h * khs + int(sg) * 64;
    const device bfloat16_t* pkh = pk + h * pkhs + int(sg) * 64;
    const device bfloat16_t* pvh = pv + h * pkhs + int(sg) * 64;

    simdgroup_matrix<float, 8, 8> o[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = simdgroup_matrix<float, 8, 8>(0.0f);
    if (ltid < 8u) { st_m[q_local * 8u + ltid] = -INFINITY; st_l[q_local * 8u + ltid] = 0.0f; }
    short qid = short(lane >> 2u);
    short fm = (qid & 4) + short((lane >> 1u) & 3u);
    short fn = ((qid & 2) << 1) + short((lane & 1u) << 1);
    const int fast_limit = min(t_end, use_mask ? mask_prefix_len : (T - L));

    for (int t0 = t_begin; t0 < t_end; t0 += BK) {
        const bool is_fast = (t0 + BK <= fast_limit);
        const bool in_prefix = (t0 < prefix_len);
        const device bfloat16_t* kh_seg = in_prefix ? pkh : kh;
        const device bfloat16_t* vh_seg = in_prefix ? pvh : vh;
        const int seg_off = in_prefix ? 0 : prefix_len;
        const int seg_T = in_prefix ? prefix_len : tail_T;
        #pragma unroll
        for (int c = 0; c < 4; c += 2) {
            int ts0 = is_fast ? (t0 - seg_off + c * 8) : max(0, min(t0 - seg_off + c * 8, seg_T - 8));
            int ts1 = is_fast ? (t0 - seg_off + (c + 1) * 8) : max(0, min(t0 - seg_off + (c + 1) * 8, seg_T - 8));
            simdgroup_matrix<float, 8, 8> s0 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> s1 = simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                simdgroup_matrix<bfloat16_t, 8, 8> kb0, kb1;
                simdgroup_load(kb0, kh_seg + ts0 * D + dk * 8, D, ulong2(0, 0), true);
                simdgroup_load(kb1, kh_seg + ts1 * D + dk * 8, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s0, qa[dk], kb0, s0);
                simdgroup_multiply_accumulate(s1, qa[dk], kb1, s1);
            }
            simdgroup_store(s0, Sp + (q_local * 4u + sg) * (8 * SS) + c * 8, SS);
            simdgroup_store(s1, Sp + (q_local * 4u + sg) * (8 * SS) + (c + 1) * 8, SS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            int r = int(ltid) >> 4, cp = (int(ltid) & 15) * 2;
            const uint spb = q_local * (4 * 8 * SS) + uint(r) * SS;
            float sv[2];
            if (is_fast) {
                const bool ok = (r < L);
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    int col = cp + e;
                    float val = Sp[spb + col] + Sp[spb + 8 * SS + col] + Sp[spb + 16 * SS + col] + Sp[spb + 24 * SS + col];
                    sv[e] = ok ? (val * scale) : -INFINITY;
                }
            } else {
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    int col = cp + e, c = col >> 3, base = t0 + c * 8;
                    int key = seg_off + max(0, min(base - seg_off, seg_T - 8)) + (col & 7);
                    bool ok = r < L && key >= base && key < t_end;
                    if (use_mask) { if (ok && key >= mask_prefix_len) ok = mask_in[r * L + (key - mask_prefix_len)] != 0; }
                    else ok = ok && key <= T - L + r;
                    float val = Sp[spb + col] + Sp[spb + 8 * SS + col] + Sp[spb + 16 * SS + col] + Sp[spb + 24 * SS + col];
                    sv[e] = ok ? (val * scale) : -INFINITY;
                }
            }
            q38_sdpa_tile_softmax<SS, PS>(Sp, P, st_m, st_l, st_a, q_local, ltid, r, cp, sv[0], sv[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float alpha = st_a[q_local * 8u + uint(fm)];
        #pragma unroll
        for (int j = 0; j < 8; ++j) { o[j].thread_elements()[0] *= alpha; o[j].thread_elements()[1] *= alpha; }
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            simdgroup_matrix<bfloat16_t, 8, 8> pa;
            simdgroup_load(pa, P + q_local * (8 * PS) + kt * 8, PS);
            int ts = is_fast ? (t0 - seg_off + kt * 8) : max(0, min(t0 - seg_off + kt * 8, seg_T - 8));
            #pragma unroll
            for (int j = 0; j < 8; j += 2) {
                simdgroup_matrix<bfloat16_t, 8, 8> vb0, vb1;
                simdgroup_load(vb0, vh_seg + ts * D + j * 8, D);
                simdgroup_load(vb1, vh_seg + ts * D + (j + 1) * 8, D);
                simdgroup_multiply_accumulate(o[j], pa, vb0, o[j]);
                simdgroup_multiply_accumulate(o[j + 1], pa, vb1, o[j + 1]);
            }
        }
    }
    if (IS_SPLIT) {
        device float* ob = o_part + ((split * 24 + qh) * 8) * D + int(sg) * 64;
        #pragma unroll
        for (int j = 0; j < 8; ++j) simdgroup_store(o[j], ob + j * 8, D);
        if (ltid < 8u) {
            ml_part[((split * 24 + qh) * 8 + int(ltid)) * 2] = st_m[q_local * 8u + ltid];
            ml_part[((split * 24 + qh) * 8 + int(ltid)) * 2 + 1] = st_l[q_local * 8u + ltid];
        }
    } else if (fm < L) {
        const float total = st_l[fm];
        const uint col_base = uint(sg) * 64u + uint(fn);
        const device bfloat16_t* gb = q_pack + (uint(fm) * 24u + uint(qh)) * 512u + 256u + col_base;
        device half* ob = out + (uint(fm) * 24u + uint(qh)) * 256u + col_base;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float av0 = float(bfloat16_t(o[j].thread_elements()[0] / total));
            const float av1 = float(bfloat16_t(o[j].thread_elements()[1] / total));
            ob[j * 8 + 0] = half(bfloat16_t(av0 * (1.0f / (1.0f + exp(-float(gb[j * 8 + 0]))))));
            ob[j * 8 + 1] = half(bfloat16_t(av1 * (1.0f / (1.0f + exp(-float(gb[j * 8 + 1]))))));
        }
    }
}

kernel void q38_sdpa_verify_single(
    const device bfloat16_t* q      [[buffer(0)]],
    const device bfloat16_t* k      [[buffer(1)]],
    const device bfloat16_t* v      [[buffer(2)]],
    constant uint* params           [[buffer(3)]],
    const device uchar* mask_in     [[buffer(4)]],
    device half* out                [[buffer(5)]],
    const device bfloat16_t* q_pack [[buffer(6)]],
    const device bfloat16_t* pk     [[buffer(7)]],
    const device bfloat16_t* pv     [[buffer(8)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint2 tgid                      [[threadgroup_position_in_grid]]
) {
    threadgroup Q38SdpaTg<1, 36, 40> tg;
    q38_sdpa_verify_dense_impl<false>(q, k, v, params, mask_in, out, q_pack, nullptr, nullptr, pk, pv, tg, tid, tgid);
}

kernel void q38_sdpa_verify_partial(
    const device bfloat16_t* q  [[buffer(0)]],
    const device bfloat16_t* k  [[buffer(1)]],
    const device bfloat16_t* v  [[buffer(2)]],
    constant uint* params       [[buffer(3)]],
    const device uchar* mask_in [[buffer(4)]],
    device float* o_part        [[buffer(5)]],
    device float* ml_part       [[buffer(6)]],
    const device bfloat16_t* pk [[buffer(7)]],
    const device bfloat16_t* pv [[buffer(8)]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint2 tgid                  [[threadgroup_position_in_grid]]
) {
    threadgroup Q38SdpaTg<6, 32, 32> tg;
    q38_sdpa_verify_dense_impl<true>(q, k, v, params, mask_in, nullptr, nullptr, o_part, ml_part, pk, pv, tg, tid, tgid);
}

kernel void q38_sdpa_verify_partial_paged(
    const device bfloat16_t* q      [[buffer(0)]],
    const device bfloat16_t* arena  [[buffer(1)]],
    const device bfloat16_t* tail_k [[buffer(2)]],
    const device bfloat16_t* tail_v [[buffer(3)]],
    const device int* active_slots  [[buffer(4)]],
    constant uint* params           [[buffer(5)]],
    const device uchar* mask_in     [[buffer(6)]],
    device float* o_part            [[buffer(7)]],
    device float* ml_part           [[buffer(8)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint2 tgid                      [[threadgroup_position_in_grid]]
) {
    constexpr int D = 256, SS = 32, PS = 32;
    constexpr ulong SLOT_ELEMS = 16384ul, V_OFF = 8192ul, HEAD_BLK = 2048ul, TAIL_HEAD = 4096ul;
    const uint h = tgid.x, q_local = tid / 128u, ltid = tid % 128u, sg = ltid >> 5u, lane = ltid & 31u;
    const int qh = int(h * 6u + q_local), split = int(tgid.y);
    const int num_active = int(params[0]), L = int(params[1]), chunk_blocks = int(params[2]);
    const float scale = as_type<float>(params[4]);
    const bool use_mask = params[5] != 0u;
    const int tail_len = int(params[6]), total_chunks = int(params[7]), tail_total = tail_len + L;
    const int c_begin = split * chunk_blocks, c_end = min(c_begin + chunk_blocks, total_chunks);
    if (c_begin >= c_end) {
        if (ltid < 8u) {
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
    const ulong head_k_off = ulong(h) * HEAD_BLK + ulong(sg) * 64ul;
    const ulong head_v_off = V_OFF + head_k_off;
    const device bfloat16_t* tk_h = tail_k + ulong(h) * TAIL_HEAD + ulong(sg) * 64ul;
    const device bfloat16_t* tv_h = tail_v + ulong(h) * TAIL_HEAD + ulong(sg) * 64ul;

    simdgroup_matrix<float, 8, 8> o[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = simdgroup_matrix<float, 8, 8>(0.0f);
    if (ltid < 8u) { st_m[q_local * 8u + ltid] = -INFINITY; st_l[q_local * 8u + ltid] = 0.0f; }
    short qid = short(lane >> 2u);
    short fm = (qid & 4) + short((lane >> 1u) & 3u);

    for (int c0 = c_begin; c0 < c_end; c0 += 4) {
        const bool is_fast = (c0 + 4 <= min(c_end, num_active));
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int ci = c0 + c;
            simdgroup_matrix<float, 8, 8> s = simdgroup_matrix<float, 8, 8>(0.0f);
            if (ci < c_end) {
                const device bfloat16_t* kp = (ci < num_active)
                    ? (arena + ulong(uint(active_slots[ci])) * SLOT_ELEMS + head_k_off)
                    : (tk_h + ulong((ci - num_active) * 8) * ulong(D));
                #pragma unroll
                for (int dk = 0; dk < 8; ++dk) {
                    simdgroup_matrix<bfloat16_t, 8, 8> kb;
                    simdgroup_load(kb, kp + dk * 8, D, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s, qa[dk], kb, s);
                }
            }
            simdgroup_store(s, Sp + (q_local * 4u + sg) * (8 * SS) + c * 8, SS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            int r = int(ltid) >> 4, cp = (int(ltid) & 15) * 2;
            const uint spb = q_local * (4 * 8 * SS) + uint(r) * SS;
            float sv[2];
            if (is_fast) {
                const bool ok = (r < L);
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    int col = cp + e;
                    float val = Sp[spb + col] + Sp[spb + 8 * SS + col] + Sp[spb + 16 * SS + col] + Sp[spb + 24 * SS + col];
                    sv[e] = ok ? (val * scale) : -INFINITY;
                }
            } else {
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    int col = cp + e, ci = c0 + (col >> 3), tok = col & 7;
                    bool ok = (r < L) && (ci < c_end);
                    if (ok && ci >= num_active) {
                        int key_tail = (ci - num_active) * 8 + tok;
                        ok = (key_tail < tail_total);
                        if (ok && key_tail >= tail_len) {
                            int q_col = key_tail - tail_len;
                            ok = use_mask ? (mask_in[r * L + q_col] != 0) : (q_col <= r);
                        }
                    }
                    float val = Sp[spb + col] + Sp[spb + 8 * SS + col] + Sp[spb + 16 * SS + col] + Sp[spb + 24 * SS + col];
                    sv[e] = ok ? (val * scale) : -INFINITY;
                }
            }
            q38_sdpa_tile_softmax<SS, PS>(Sp, P, st_m, st_l, st_a, q_local, ltid, r, cp, sv[0], sv[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float alpha = st_a[q_local * 8u + uint(fm)];
        #pragma unroll
        for (int j = 0; j < 8; ++j) { o[j].thread_elements()[0] *= alpha; o[j].thread_elements()[1] *= alpha; }
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int ci = c0 + kt;
            if (ci >= c_end) continue;
            simdgroup_matrix<bfloat16_t, 8, 8> pa;
            simdgroup_load(pa, P + q_local * (8 * PS) + kt * 8, PS);
            const device bfloat16_t* vp = (ci < num_active)
                ? (arena + ulong(uint(active_slots[ci])) * SLOT_ELEMS + head_v_off)
                : (tv_h + ulong((ci - num_active) * 8) * ulong(D));
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                simdgroup_matrix<bfloat16_t, 8, 8> vb;
                simdgroup_load(vb, vp + j * 8, D);
                simdgroup_multiply_accumulate(o[j], pa, vb, o[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* ob = o_part + ((split * 24 + qh) * 8) * D + int(sg) * 64;
    #pragma unroll
    for (int j = 0; j < 8; ++j) simdgroup_store(o[j], ob + j * 8, D);
    if (ltid < 8u) {
        ml_part[((split * 24 + qh) * 8 + int(ltid)) * 2] = st_m[q_local * 8u + ltid];
        ml_part[((split * 24 + qh) * 8 + int(ltid)) * 2 + 1] = st_l[q_local * 8u + ltid];
    }
}

kernel void q38_sdpa_verify_combine(
    const device float* o_part      [[buffer(0)]],
    const device float* ml_part     [[buffer(1)]],
    constant uint* params           [[buffer(2)]],
    device half* out                [[buffer(3)]],
    const device bfloat16_t* q_pack [[buffer(4)]],
    uint d                          [[thread_index_in_threadgroup]],
    uint2 tgid                      [[threadgroup_position_in_grid]]
) {
    constexpr int D = 256;
    const int r = int(tgid.x), qh = int(tgid.y), n_splits = int(params[3]);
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
    const float av = float(bfloat16_t(acc / total));
    const float gv = float(q_pack[(uint(r) * 24u + uint(qh)) * 512u + 256u + d]);
    out[(uint(r) * 24u + uint(qh)) * 256u + d] = half(bfloat16_t(av * (1.0f / (1.0f + exp(-gv)))));
}

kernel void q38_sdpa_verify_q8(
    const device bfloat16_t* q      [[buffer(0)]],
    const device char* k_q8         [[buffer(1)]],
    const device half* k_sc         [[buffer(2)]],
    const device char* v_q8         [[buffer(3)]],
    const device half* v_sc         [[buffer(4)]],
    constant uint* params           [[buffer(5)]],
    const device uchar* mask_in     [[buffer(6)]],
    device half* out                [[buffer(7)]],
    const device bfloat16_t* q_pack [[buffer(8)]],
    uint3 tid3                      [[thread_position_in_threadgroup]],
    uint3 tgid                      [[threadgroup_position_in_grid]]
) {
    threadgroup DmlxSdpaQ8Tg tg;
    const uint qh = tgid.x, l = tgid.y;
    const uint T = params[0], L = params[1], mask_prefix = params[2], q8_cap = params[3];
    dmlx_sdpa_verify_q8_hd256_impl<false, half>(
        q + (qh * 8u + l) * 256u, k_q8, k_sc, v_q8, v_sc,
        q_pack + (l * 24u + qh) * 512u + 256u, mask_in, 0ul,
        out + (l * 24u + qh) * 256u, tg,
        qh / 6u, min(mask_prefix, T), T, mask_prefix, l, L, q8_cap, as_type<float>(params[4]), tid3.x);
}

template <int BM>
kernel void q38_prefill_sdpa_gate_tpl(
    const device bfloat16_t* q_in     [[buffer(0)]],
    const device bfloat16_t* k_slab   [[buffer(1)]],
    const device bfloat16_t* v_slab   [[buffer(2)]],
    const device bfloat16_t* q_packed [[buffer(3)]],
    device half* out                  [[buffer(4)]],
    constant uint* params             [[buffer(5)]],
    const device bfloat16_t* pk_slab  [[buffer(6)]],
    const device bfloat16_t* pv_slab  [[buffer(7)]],
    uint3 tid3                        [[thread_position_in_threadgroup]],
    uint3 tgid                        [[threadgroup_position_in_grid]]
) {
    const uint d = tid3.x, sg = d >> 5u, lane = d & 31u, hk = tgid.x;
    const uint s0 = tgid.y * uint(BM);
    const uint S = params[0], old_kv_len = params[1], kv_cap = params[2], prefix_len = params[3], prefix_cap = params[4];
    if (s0 >= S || hk >= 4u) return;
    const bool has_s1 = (BM == 2) && (s0 + 1u < S);
    const uint s1 = has_s1 ? (s0 + 1u) : s0;
    const uint h0 = hk * 6u;

    float qd[BM][6], acc[BM][6];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        const uint sm = (m == 0) ? s0 : s1;
        #pragma unroll
        for (uint q = 0u; q < 6u; ++q) {
            qd[m][q] = float(q_in[(sm * 24u + h0 + q) * 256u + d]) * 0.0625f;
            acc[m][q] = 0.0f;
        }
    }

    const device bfloat16_t* k_base = k_slab + (size_t)hk * kv_cap * 256u;
    const device bfloat16_t* v_base = v_slab + (size_t)hk * kv_cap * 256u;
    const device bfloat16_t* pk_base = pk_slab + (size_t)hk * prefix_cap * 256u;
    const device bfloat16_t* pv_base = pv_slab + (size_t)hk * prefix_cap * 256u;
    const uint clen0 = old_kv_len + s0 + 1u;

    threadgroup float4 sh[BM][6][8];
    threadgroup float4 tg_p[BM][6];
    threadgroup float tg_a[BM][6], tg_l[BM][6];
    float m_sg[BM], l_sg[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) { m_sg[m] = -1e38f; l_sg[m] = 0.0f; }

    uint pos = 0u;
    for (; pos + 4u <= clen0; pos += 4u) {
        const float k0 = float(dmlx_kv_row(pk_base, k_base, prefix_len, pos + 0u, 256u)[d]);
        const float k1 = float(dmlx_kv_row(pk_base, k_base, prefix_len, pos + 1u, 256u)[d]);
        const float k2 = float(dmlx_kv_row(pk_base, k_base, prefix_len, pos + 2u, 256u)[d]);
        const float k3 = float(dmlx_kv_row(pk_base, k_base, prefix_len, pos + 3u, 256u)[d]);
        #pragma unroll
        for (int m = 0; m < BM; ++m)
            #pragma unroll
            for (uint q = 0u; q < 6u; ++q) {
                float4 p4 = float4(simd_sum(qd[m][q] * k0), simd_sum(qd[m][q] * k1), simd_sum(qd[m][q] * k2), simd_sum(qd[m][q] * k3));
                if (lane == 0u) sh[m][q][sg] = p4;
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 6u) {
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                float4 v4 = (lane < 8u) ? sh[m][sg][lane] : float4(0.0f);
                float4 sc4 = float4(simd_sum(v4.x), simd_sum(v4.y), simd_sum(v4.z), simd_sum(v4.w));
                if (lane == 0u) {
                    float mn = max(m_sg[m], max(max(sc4.x, sc4.y), max(sc4.z, sc4.w)));
                    float a = exp(m_sg[m] - mn);
                    float4 e4 = exp(sc4 - mn);
                    m_sg[m] = mn;
                    l_sg[m] = l_sg[m] * a + (e4.x + e4.y + e4.z + e4.w);
                    tg_a[m][sg] = a; tg_p[m][sg] = e4;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float vv0 = float(dmlx_kv_row(pv_base, v_base, prefix_len, pos + 0u, 256u)[d]);
        const float vv1 = float(dmlx_kv_row(pv_base, v_base, prefix_len, pos + 1u, 256u)[d]);
        const float vv2 = float(dmlx_kv_row(pv_base, v_base, prefix_len, pos + 2u, 256u)[d]);
        const float vv3 = float(dmlx_kv_row(pv_base, v_base, prefix_len, pos + 3u, 256u)[d]);
        #pragma unroll
        for (int m = 0; m < BM; ++m)
            #pragma unroll
            for (uint q = 0u; q < 6u; ++q) {
                const float4 e4 = tg_p[m][q];
                acc[m][q] = acc[m][q] * tg_a[m][q] + e4.x * vv0 + e4.y * vv1 + e4.z * vv2 + e4.w * vv3;
            }
    }
    for (; pos < clen0; ++pos) {
        const float k0 = float(dmlx_kv_row(pk_base, k_base, prefix_len, pos, 256u)[d]);
        #pragma unroll
        for (int m = 0; m < BM; ++m)
            #pragma unroll
            for (uint q = 0u; q < 6u; ++q) {
                float ps = simd_sum(qd[m][q] * k0);
                if (lane == 0u) sh[m][q][sg].x = ps;
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 6u) {
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                float sc = simd_sum((lane < 8u) ? sh[m][sg][lane].x : 0.0f);
                if (lane == 0u) {
                    float mn = max(m_sg[m], sc);
                    float a = exp(m_sg[m] - mn), e0 = exp(sc - mn);
                    m_sg[m] = mn; l_sg[m] = l_sg[m] * a + e0;
                    tg_a[m][sg] = a; tg_p[m][sg].x = e0;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float vv0 = float(dmlx_kv_row(pv_base, v_base, prefix_len, pos, 256u)[d]);
        #pragma unroll
        for (int m = 0; m < BM; ++m)
            #pragma unroll
            for (uint q = 0u; q < 6u; ++q) acc[m][q] = acc[m][q] * tg_a[m][q] + tg_p[m][q].x * vv0;
    }
    if (BM == 2 && has_s1) {
        const float k0 = float(dmlx_kv_row(pk_base, k_base, prefix_len, clen0, 256u)[d]);
        #pragma unroll
        for (uint q = 0u; q < 6u; ++q) {
            float ps = simd_sum(qd[BM - 1][q] * k0);
            if (lane == 0u) sh[BM - 1][q][sg].x = ps;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 6u) {
            float sc = simd_sum((lane < 8u) ? sh[BM - 1][sg][lane].x : 0.0f);
            if (lane == 0u) {
                float mn = max(m_sg[BM - 1], sc);
                float a = exp(m_sg[BM - 1] - mn), e0 = exp(sc - mn);
                m_sg[BM - 1] = mn; l_sg[BM - 1] = l_sg[BM - 1] * a + e0;
                tg_a[BM - 1][sg] = a; tg_p[BM - 1][sg].x = e0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float vv0 = float(dmlx_kv_row(pv_base, v_base, prefix_len, clen0, 256u)[d]);
        #pragma unroll
        for (uint q = 0u; q < 6u; ++q) acc[BM - 1][q] = acc[BM - 1][q] * tg_a[BM - 1][q] + tg_p[BM - 1][q].x * vv0;
    }

    if (sg < 6u && lane == 0u) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) tg_l[m][sg] = l_sg[m];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint q = 0u; q < 6u; ++q) {
        const uint h = h0 + q;
        const float av0 = float(bfloat16_t(acc[0][q] / tg_l[0][q]));
        const float gv0 = float(q_packed[(s0 * 24u + h) * 512u + 256u + d]);
        out[(s0 * 24u + h) * 256u + d] = half(bfloat16_t(av0 * (1.0f / (1.0f + exp(-gv0)))));
        if (BM == 2 && has_s1) {
            const float av1 = float(bfloat16_t(acc[BM - 1][q] / tg_l[BM - 1][q]));
            const float gv1 = float(q_packed[(s1 * 24u + h) * 512u + 256u + d]);
            out[(s1 * 24u + h) * 256u + d] = half(bfloat16_t(av1 * (1.0f / (1.0f + exp(-gv1)))));
        }
    }
}

template [[host_name("q38_prefill_sdpa_gate")]] kernel void q38_prefill_sdpa_gate_tpl<1>(
    const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
    const device bfloat16_t*, device half*, constant uint*,
    const device bfloat16_t*, const device bfloat16_t*, uint3, uint3);
template [[host_name("q38_prefill_sdpa_gate_bm2")]] kernel void q38_prefill_sdpa_gate_tpl<2>(
    const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
    const device bfloat16_t*, device half*, constant uint*,
    const device bfloat16_t*, const device bfloat16_t*, uint3, uint3);

kernel void q38_qmm_tile32_half(
    const device half* x          [[buffer(0)]],
    const device uchar* w         [[buffer(1)]],
    const device bfloat16_t* sc   [[buffer(2)]],
    const device bfloat16_t* bs   [[buffer(3)]],
    device bfloat16_t* out        [[buffer(4)]],
    constant uint* params         [[buffer(5)]], // [M, K, N]
    uint3 tid3                    [[thread_position_in_threadgroup]],
    uint3 tgid                    [[threadgroup_position_in_grid]])
{
    const uint M = params[0];
    const uint K = params[1];
    const uint N = params[2];
    const uint tid = tid3.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn_ = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    const uint m_base = tgid.y * 32u;
    const uint r0a = m_base + fn_;
    const uint r1a = m_base + fn_ + 1u;
    const uint r0b = m_base + 8u + fn_;
    const uint r1b = m_base + 8u + fn_ + 1u;
    const uint r0c = m_base + 16u + fn_;
    const uint r1c = m_base + 16u + fn_ + 1u;
    const uint r0d = m_base + 24u + fn_;
    const uint r1d = m_base + 24u + fn_ + 1u;
    const uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    const device half* x0a = x + (size_t)min(r0a, M - 1u) * K + kx;
    const device half* x1a = x + (size_t)min(r1a, M - 1u) * K + kx;
    const device half* x0b = x + (size_t)min(r0b, M - 1u) * K + kx;
    const device half* x1b = x + (size_t)min(r1b, M - 1u) * K + kx;
    const device half* x0c = x + (size_t)min(r0c, M - 1u) * K + kx;
    const device half* x1c = x + (size_t)min(r1c, M - 1u) * K + kx;
    const device half* x0d = x + (size_t)min(r0d, M - 1u) * K + kx;
    const device half* x1d = x + (size_t)min(r1d, M - 1u) * K + kx;

    const int groups = int(K >> 6u);
    const int per = groups >> 2;
    const long row_bytes = (long)(K >> 1u);
    const int g_begin = int(sg) * per;
    const long nbase = (long)tgid.x * 16;
    const long r0_row = nbase + (long)fm;

    float2 out0a = float2(0.0f), out1a = float2(0.0f);
    float2 out0b = float2(0.0f), out1b = float2(0.0f);
    float2 out0c = float2(0.0f), out1c = float2(0.0f);
    float2 out0d = float2(0.0f), out1d = float2(0.0f);
    for (int g = g_begin; g < g_begin + per; ++g) {
        simdgroup_matrix<float, 8, 8> acc0a = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1a = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc0b = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1b = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc0c = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1c = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc0d = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1d = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsuma = float2(0.0f), xsumb = float2(0.0f);
        float2 xsumc = float2(0.0f), xsumd = float2(0.0f);
        const device uchar* w0 = w + r0_row * row_bytes + (long)g * 32;
        const device uchar* w1 = w0 + 8 * row_bytes;
        for (int qd = 0; qd < 2; ++qd) {
            const int kq = g * 64 + qd * 32;
            const vec<bfloat16_t, 4> vaa = vec<bfloat16_t, 4>(*((const device half4*)(x0a + kq)));
            const vec<bfloat16_t, 4> vba = vec<bfloat16_t, 4>(*((const device half4*)(x1a + kq)));
            const vec<bfloat16_t, 4> vab = vec<bfloat16_t, 4>(*((const device half4*)(x0b + kq)));
            const vec<bfloat16_t, 4> vbb = vec<bfloat16_t, 4>(*((const device half4*)(x1b + kq)));
            const vec<bfloat16_t, 4> vac = vec<bfloat16_t, 4>(*((const device half4*)(x0c + kq)));
            const vec<bfloat16_t, 4> vbc = vec<bfloat16_t, 4>(*((const device half4*)(x1c + kq)));
            const vec<bfloat16_t, 4> vad = vec<bfloat16_t, 4>(*((const device half4*)(x0d + kq)));
            const vec<bfloat16_t, 4> vbd = vec<bfloat16_t, 4>(*((const device half4*)(x1d + kq)));
            xsuma += float2(float(vaa[0]) + float(vaa[1]) + float(vaa[2]) + float(vaa[3]),
                            float(vba[0]) + float(vba[1]) + float(vba[2]) + float(vba[3]));
            xsumb += float2(float(vab[0]) + float(vab[1]) + float(vab[2]) + float(vab[3]),
                            float(vbb[0]) + float(vbb[1]) + float(vbb[2]) + float(vbb[3]));
            xsumc += float2(float(vac[0]) + float(vac[1]) + float(vac[2]) + float(vac[3]),
                            float(vbc[0]) + float(vbc[1]) + float(vbc[2]) + float(vbc[3]));
            xsumd += float2(float(vad[0]) + float(vad[1]) + float(vad[2]) + float(vad[3]),
                            float(vbd[0]) + float(vbd[1]) + float(vbd[2]) + float(vbd[3]));
            const uint wd0 = ((const device uint*)(w0 + qd * 16))[fn_ >> 1u];
            const uint wd1 = ((const device uint*)(w1 + qd * 16))[fn_ >> 1u];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                simdgroup_matrix<bfloat16_t, 8, 8> ma0, ma1, mb;
                uint pr0 = ((wd0 >> (j * 4)) & 0x000F000Fu) | 0x43004300u;
                ma0.thread_elements()[0] = as_type<bfloat16_t>(ushort(pr0));
                ma0.thread_elements()[1] = as_type<bfloat16_t>(ushort(pr0 >> 16));
                uint pr1 = ((wd1 >> (j * 4)) & 0x000F000Fu) | 0x43004300u;
                ma1.thread_elements()[0] = as_type<bfloat16_t>(ushort(pr1));
                ma1.thread_elements()[1] = as_type<bfloat16_t>(ushort(pr1 >> 16));

                mb.thread_elements()[0] = vaa[j]; mb.thread_elements()[1] = vba[j];
                simdgroup_multiply_accumulate(acc0a, ma0, mb, acc0a);
                simdgroup_multiply_accumulate(acc1a, ma1, mb, acc1a);

                mb.thread_elements()[0] = vab[j]; mb.thread_elements()[1] = vbb[j];
                simdgroup_multiply_accumulate(acc0b, ma0, mb, acc0b);
                simdgroup_multiply_accumulate(acc1b, ma1, mb, acc1b);

                mb.thread_elements()[0] = vac[j]; mb.thread_elements()[1] = vbc[j];
                simdgroup_multiply_accumulate(acc0c, ma0, mb, acc0c);
                simdgroup_multiply_accumulate(acc1c, ma1, mb, acc1c);

                mb.thread_elements()[0] = vad[j]; mb.thread_elements()[1] = vbd[j];
                simdgroup_multiply_accumulate(acc0d, ma0, mb, acc0d);
                simdgroup_multiply_accumulate(acc1d, ma1, mb, acc1d);
            }
        }
        xsuma += float2(simd_shuffle_xor(xsuma.x, 2), simd_shuffle_xor(xsuma.y, 2));
        xsuma += float2(simd_shuffle_xor(xsuma.x, 4), simd_shuffle_xor(xsuma.y, 4));
        xsuma += float2(simd_shuffle_xor(xsuma.x, 16), simd_shuffle_xor(xsuma.y, 16));
        xsumb += float2(simd_shuffle_xor(xsumb.x, 2), simd_shuffle_xor(xsumb.y, 2));
        xsumb += float2(simd_shuffle_xor(xsumb.x, 4), simd_shuffle_xor(xsumb.y, 4));
        xsumb += float2(simd_shuffle_xor(xsumb.x, 16), simd_shuffle_xor(xsumb.y, 16));
        xsumc += float2(simd_shuffle_xor(xsumc.x, 2), simd_shuffle_xor(xsumc.y, 2));
        xsumc += float2(simd_shuffle_xor(xsumc.x, 4), simd_shuffle_xor(xsumc.y, 4));
        xsumc += float2(simd_shuffle_xor(xsumc.x, 16), simd_shuffle_xor(xsumc.y, 16));
        xsumd += float2(simd_shuffle_xor(xsumd.x, 2), simd_shuffle_xor(xsumd.y, 2));
        xsumd += float2(simd_shuffle_xor(xsumd.x, 4), simd_shuffle_xor(xsumd.y, 4));
        xsumd += float2(simd_shuffle_xor(xsumd.x, 16), simd_shuffle_xor(xsumd.y, 16));
        {
            const float s = float(sc[(r0_row + 0) * groups + g]);
            const float b = float(bs[(r0_row + 0) * groups + g]);
            const float c = b - 128.0f * s;
            out0a += s * float2(acc0a.thread_elements()[0], acc0a.thread_elements()[1]) + c * xsuma;
            out0b += s * float2(acc0b.thread_elements()[0], acc0b.thread_elements()[1]) + c * xsumb;
            out0c += s * float2(acc0c.thread_elements()[0], acc0c.thread_elements()[1]) + c * xsumc;
            out0d += s * float2(acc0d.thread_elements()[0], acc0d.thread_elements()[1]) + c * xsumd;
        }
        {
            const float s = float(sc[(r0_row + 8) * groups + g]);
            const float b = float(bs[(r0_row + 8) * groups + g]);
            const float c = b - 128.0f * s;
            out1a += s * float2(acc1a.thread_elements()[0], acc1a.thread_elements()[1]) + c * xsuma;
            out1b += s * float2(acc1b.thread_elements()[0], acc1b.thread_elements()[1]) + c * xsumb;
            out1c += s * float2(acc1c.thread_elements()[0], acc1c.thread_elements()[1]) + c * xsumc;
            out1d += s * float2(acc1d.thread_elements()[0], acc1d.thread_elements()[1]) + c * xsumd;
        }
    }
    threadgroup float2 part[8 * 4 * 32];
    part[(0u * 4u + sg) * 32u + lane] = out0a;
    part[(1u * 4u + sg) * 32u + lane] = out1a;
    part[(2u * 4u + sg) * 32u + lane] = out0b;
    part[(3u * 4u + sg) * 32u + lane] = out1b;
    part[(4u * 4u + sg) * 32u + lane] = out0c;
    part[(5u * 4u + sg) * 32u + lane] = out1c;
    part[(6u * 4u + sg) * 32u + lane] = out0d;
    part[(7u * 4u + sg) * 32u + lane] = out1d;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const long n0 = nbase + (long)fm;
        #pragma unroll
        for (uint ci = 0u; ci < 2u; ++ci) {
            const uint ba = ci * 128u + lane;
            const float2 ta = part[ba] + part[ba + 32u] + part[ba + 64u] + part[ba + 96u];
            if (r0a < M) out[(size_t)r0a * N + (size_t)(n0 + (long)ci * 8)] = bfloat16_t(ta.x);
            if (r1a < M) out[(size_t)r1a * N + (size_t)(n0 + (long)ci * 8)] = bfloat16_t(ta.y);
            const uint bb = (ci + 2u) * 128u + lane;
            const float2 tb = part[bb] + part[bb + 32u] + part[bb + 64u] + part[bb + 96u];
            if (r0b < M) out[(size_t)r0b * N + (size_t)(n0 + (long)ci * 8)] = bfloat16_t(tb.x);
            if (r1b < M) out[(size_t)r1b * N + (size_t)(n0 + (long)ci * 8)] = bfloat16_t(tb.y);
            const uint bc = (ci + 4u) * 128u + lane;
            const float2 tc = part[bc] + part[bc + 32u] + part[bc + 64u] + part[bc + 96u];
            if (r0c < M) out[(size_t)r0c * N + (size_t)(n0 + (long)ci * 8)] = bfloat16_t(tc.x);
            if (r1c < M) out[(size_t)r1c * N + (size_t)(n0 + (long)ci * 8)] = bfloat16_t(tc.y);
            const uint bd = (ci + 6u) * 128u + lane;
            const float2 td = part[bd] + part[bd + 32u] + part[bd + 64u] + part[bd + 96u];
            if (r0d < M) out[(size_t)r0d * N + (size_t)(n0 + (long)ci * 8)] = bfloat16_t(td.x);
            if (r1d < M) out[(size_t)r1d * N + (size_t)(n0 + (long)ci * 8)] = bfloat16_t(td.y);
        }
    }
}

kernel void q38_silu_mul_to_half(
    const device bfloat16_t* gate [[buffer(0)]],
    const device bfloat16_t* up   [[buffer(1)]],
    device half* out              [[buffer(2)]],
    constant uint* total_in       [[buffer(3)]],
    uint gid                      [[thread_position_in_grid]])
{
    const uint total4 = total_in[0] >> 2u;
    if (gid >= total4) return;
    const float4 g = float4(((const device vec<bfloat16_t, 4>*)gate)[gid]);
    const float4 u = float4(((const device vec<bfloat16_t, 4>*)up)[gid]);
    const float4 s = g / (float4(1.0f) + exp(-g));
    ((device half4*)out)[gid] = half4(vec<bfloat16_t, 4>(s * u));
}



// 5. ANE FFN Join, Tap Copy, KV Compaction, and GPU-Chained Accept
kernel void q38_ane_join_add_rmsnorm(
    const device half* y             [[buffer(0)]],
    const device half* tx            [[buffer(1)]],
    device bfloat16_t* h_io          [[buffer(2)]],
    const device float* w            [[buffer(3)]],
    device half* normed_out          [[buffer(4)]],
    constant uint* params            [[buffer(5)]],
    const device bfloat16_t* gpu_ffn [[buffer(6)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint r                           [[threadgroup_position_in_grid]]
) {
    const float eps = as_type<float>(params[0]);
    const uint do_norm = params[1], has_gpu = params[2];
    const size_t y_stride = (size_t)(params[3] ? params[3] : 1280u);
    const float scale = float(y[5120u * y_stride + r]) * float(tx[r]);
    const size_t row_base = (size_t)r * 5120u;
    float vals[20];
    float local = 0.0f;
    for (uint j = 0u; j < 20u; ++j) {
        const uint col = tid + 256u * j;
        const float raw = float(y[(size_t)col * y_stride + r]) * scale +
                          (has_gpu ? float(gpu_ffn[row_base + col]) : 0.0f);
        const bfloat16_t rv = bfloat16_t(float(h_io[row_base + col]) + float(bfloat16_t(raw)));
        h_io[row_base + col] = rv;
        const float fv = float(rv);
        vals[j] = fv;
        local += fv * fv;
    }
    if (do_norm == 0u) return;
    local = simd_sum(local);
    threadgroup float red[8];
    if ((tid & 31u) == 0u) red[tid >> 5u] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float s2 = simd_sum((tid < 8u) ? red[tid] : 0.0f);
        if (tid == 0u) red[0] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] * (1.0f / 5120.0f) + eps);
    for (uint j = 0u; j < 20u; ++j) {
        const uint col = tid + 256u * j;
        normed_out[row_base + col] = half(bfloat16_t((vals[j] * inv) * w[col]));
    }
}

kernel void q38_ane_tap_copy(
    const device bfloat16_t* h_in [[buffer(0)]],
    device bfloat16_t* tap_out    [[buffer(1)]],
    constant uint* params         [[buffer(2)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint r                        [[threadgroup_position_in_grid]]
) {
    const size_t src_base = (size_t)r * 5120u;
    const size_t dst_base = (size_t)(params[0] + r) * 25600u + (size_t)params[1] * 5120u;
    for (uint j = 0u; j < 20u; ++j) {
        const uint c = tid + 256u * j;
        tap_out[dst_base + c] = h_in[src_base + c];
    }
}

kernel void q38_attn_kv_compact(
    device bfloat16_t* k_slab [[buffer(0)]],
    device bfloat16_t* v_slab [[buffer(1)]],
    const device int* path    [[buffer(2)]],
    constant uint* params     [[buffer(3)]],
    uint2 gid                 [[thread_position_in_grid]]
) {
    dmlx_kv_compact_bf16_impl<256u, false>(k_slab, v_slab, path, params[0], params[1], params[2], gid.y, gid.x);
}

kernel void q38_attn_kv_compact_gpu(
    device bfloat16_t* k_slab   [[buffer(0)]],
    device bfloat16_t* v_slab   [[buffer(1)]],
    const device int* path      [[buffer(2)]],
    constant uint* params       [[buffer(3)]],
    const device uint* acc_meta [[buffer(4)]],
    uint2 gid                   [[thread_position_in_grid]]
) {
    if (acc_meta[1] != 0u) return;
    dmlx_kv_compact_bf16_impl<256u, false>(k_slab, v_slab, path, params[0], params[1], acc_meta[0], gid.y, gid.x);
}

kernel void q38_tree_accept_gpu(
    const device int* argmax_ids  [[buffer(0)]],
    const device uint* verify_ids [[buffer(1)]],
    const device int* parents     [[buffer(2)]],
    device int* acc_path          [[buffer(3)]],
    device int* deferred_path     [[buffer(4)]],
    device uint* acc_meta         [[buffer(5)]],
    constant uint* params         [[buffer(6)]],
    uint tid                      [[thread_position_in_grid]]
) {
    dmlx_tree_accept_gpu_impl<true>(argmax_ids, verify_ids, parents, acc_path, deferred_path, acc_meta, params[0], params[1], tid);
}
