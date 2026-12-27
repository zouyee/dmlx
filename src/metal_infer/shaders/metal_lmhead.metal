#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float dmlx_lmh_post_val(float v, bool round_bf16, float softcap) {
    if (round_bf16) v = float(bfloat16_t(v));
    if (softcap > 0.0f) v = softcap * tanh(v / softcap);
    return v;
}

template <typename InT, int WK, bool M16>
kernel void dmlx_lmhead_q4_g64_argmax_tpl(
    const device InT* x             [[buffer(0)]],
    const device uint* w_q          [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]],
    const device bfloat16_t* biases [[buffer(3)]],
    device float* out_vals          [[buffer(4)]],
    device uint* out_idxs           [[buffer(5)]],
    constant uint* params           [[buffer(6)]], // [M_all, K, V, n_tgs, round_bf16]
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint2 tgid                      [[threadgroup_position_in_grid]]
) {
    constexpr int BK = 128, GS = 64, TN = 4, BN = M16 ? 16 : 32, MAX_M = M16 ? 16 : 8;
    const int M_all = int(params[0]);
    const int K = int(params[1]);
    const int V = int(params[2]);
    const uint n_tgs = params[3];
    const bool round_bf16 = (params[4] != 0u);
    const long ROW_BYTES = long(K) >> 1;
    const int GROUPS = K / GS;

    const int m_base = int(tgid.y) * MAX_M;
    const int M = min(M_all - m_base, MAX_M);
    if (M <= 0) return;
    x += long(m_base) * long(K);

    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long loc_col = long(tgid.x) * BN;
    const bool r0 = int(fn_) < M;
    const bool r1 = int(fn_) + 1 < M;
    const bool r0_hi = 8 + int(fn_) < M;
    const bool r1_hi = 8 + int(fn_) + 1 < M;

    const long c0 = min(loc_col +  0 + long(fm), long(V - 1));
    const long c1 = min(loc_col +  8 + long(fm), long(V - 1));
    const long c2 = min(loc_col + 16 + long(fm), long(V - 1));
    const long c3 = min(loc_col + 24 + long(fm), long(V - 1));

    const device uchar* wb = (const device uchar*)w_q + 8 * fn_;
    const device InT* x0 = x + long(min(int(fn_), M - 1)) * long(K) + 16 * fm;
    const device InT* x1 = x + long(min(int(fn_) + 1, M - 1)) * long(K) + 16 * fm;
    const device InT* x0_hi = x + long(min(8 + int(fn_), M - 1)) * long(K) + 16 * fm;
    const device InT* x1_hi = x + long(min(8 + int(fn_) + 1, M - 1)) * long(K) + 16 * fm;

    simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc2 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc3 = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<half, 8> xa0 = dmlx_load_h8(x0 + k);
        const vec<half, 8> xb0 = dmlx_load_h8(x0 + k + 8);
        const vec<half, 8> xa1 = dmlx_load_h8(x1 + k);
        const vec<half, 8> xb1 = dmlx_load_h8(x1 + k + 8);
        const int kg = k / GS;
        const long k2 = long(k) >> 1;
        const uint4 wq0 = *((const device uint4*)(wb + c0 * ROW_BYTES + k2));
        const uint4 wq1 = *((const device uint4*)(wb + c1 * ROW_BYTES + k2));
        const half sc0 = half(scales[c0 * GROUPS + g_off + kg]);
        const half bs0 = half(biases[c0 * GROUPS + g_off + kg]);
        const half sc1 = half(scales[c1 * GROUPS + g_off + kg]);
        const half bs1 = half(biases[c1 * GROUPS + g_off + kg]);
        if (M16) {
            const vec<half, 8> xa0_hi = dmlx_load_h8(x0_hi + k);
            const vec<half, 8> xb0_hi = dmlx_load_h8(x0_hi + k + 8);
            const vec<half, 8> xa1_hi = dmlx_load_h8(x1_hi + k);
            const vec<half, 8> xb1_hi = dmlx_load_h8(x1_hi + k + 8);
            DMLX_Q4_HALF_MMA_STEP_M16(acc0, acc2, wq0, sc0, bs0, xa0, xa1, xb0, xb1, xa0_hi, xa1_hi, xb0_hi, xb1_hi);
            DMLX_Q4_HALF_MMA_STEP_M16(acc1, acc3, wq1, sc1, bs1, xa0, xa1, xb0, xb1, xa0_hi, xa1_hi, xb0_hi, xb1_hi);
        } else {
            const uint4 wq2 = *((const device uint4*)(wb + c2 * ROW_BYTES + k2));
            const uint4 wq3 = *((const device uint4*)(wb + c3 * ROW_BYTES + k2));
            const half sc2 = half(scales[c2 * GROUPS + g_off + kg]);
            const half bs2 = half(biases[c2 * GROUPS + g_off + kg]);
            const half sc3 = half(scales[c3 * GROUPS + g_off + kg]);
            const half bs3 = half(biases[c3 * GROUPS + g_off + kg]);
            DMLX_Q4_HALF_MMA_STEP(acc0, wq0, sc0, bs0, xa0, xa1, xb0, xb1);
            DMLX_Q4_HALF_MMA_STEP(acc1, wq1, sc1, bs1, xa0, xa1, xb0, xb1);
            DMLX_Q4_HALF_MMA_STEP(acc2, wq2, sc2, bs2, xa0, xa1, xb0, xb1);
            DMLX_Q4_HALF_MMA_STEP(acc3, wq3, sc3, bs3, xa0, xa1, xb0, xb1);
        }
    }

    threadgroup float2 part[(WK - 1) * TN * 32];
    threadgroup float tg_v[MAX_M * 8];
    threadgroup uint tg_i[MAX_M * 8];
    if (sgid > 0u) {
        part[((int(sgid) - 1) * TN + 0) * 32 + int(lane)] = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 1) * 32 + int(lane)] = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 2) * 32 + int(lane)] = float2(acc2.thread_elements()[0], acc2.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 3) * 32 + int(lane)] = float2(acc3.thread_elements()[0], acc3.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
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
        const long y0 = loc_col +  0 + long(fm);
        const long y1 = loc_col +  8 + long(fm);
        const long y2 = loc_col + 16 + long(fm);
        const long y3 = loc_col + 24 + long(fm);
        if (M16) {
            if (r0) {
                float bv = -INFINITY; uint bi = 0u;
                if (y0 < V) { float v = round_bf16 ? float(bfloat16_t(t0.x)) : t0.x; if (v > bv) { bv = v; bi = uint(y0); } }
                if (y1 < V) { float v = round_bf16 ? float(bfloat16_t(t1.x)) : t1.x; if (v > bv) { bv = v; bi = uint(y1); } }
                tg_v[fn_ * 8u + fm] = bv; tg_i[fn_ * 8u + fm] = bi;
            }
            if (r1) {
                float bv = -INFINITY; uint bi = 0u;
                if (y0 < V) { float v = round_bf16 ? float(bfloat16_t(t0.y)) : t0.y; if (v > bv) { bv = v; bi = uint(y0); } }
                if (y1 < V) { float v = round_bf16 ? float(bfloat16_t(t1.y)) : t1.y; if (v > bv) { bv = v; bi = uint(y1); } }
                tg_v[(fn_ + 1u) * 8u + fm] = bv; tg_i[(fn_ + 1u) * 8u + fm] = bi;
            }
            if (r0_hi) {
                float bv = -INFINITY; uint bi = 0u;
                if (y0 < V) { float v = round_bf16 ? float(bfloat16_t(t2.x)) : t2.x; if (v > bv) { bv = v; bi = uint(y0); } }
                if (y1 < V) { float v = round_bf16 ? float(bfloat16_t(t3.x)) : t3.x; if (v > bv) { bv = v; bi = uint(y1); } }
                tg_v[(8u + fn_) * 8u + fm] = bv; tg_i[(8u + fn_) * 8u + fm] = bi;
            }
            if (r1_hi) {
                float bv = -INFINITY; uint bi = 0u;
                if (y0 < V) { float v = round_bf16 ? float(bfloat16_t(t2.y)) : t2.y; if (v > bv) { bv = v; bi = uint(y0); } }
                if (y1 < V) { float v = round_bf16 ? float(bfloat16_t(t3.y)) : t3.y; if (v > bv) { bv = v; bi = uint(y1); } }
                tg_v[(9u + fn_) * 8u + fm] = bv; tg_i[(9u + fn_) * 8u + fm] = bi;
            }
        } else {
            if (r0) {
                float bv = -INFINITY; uint bi = 0u;
                if (y0 < V) { float v = round_bf16 ? float(bfloat16_t(t0.x)) : t0.x; if (v > bv) { bv = v; bi = uint(y0); } }
                if (y1 < V) { float v = round_bf16 ? float(bfloat16_t(t1.x)) : t1.x; if (v > bv) { bv = v; bi = uint(y1); } }
                if (y2 < V) { float v = round_bf16 ? float(bfloat16_t(t2.x)) : t2.x; if (v > bv) { bv = v; bi = uint(y2); } }
                if (y3 < V) { float v = round_bf16 ? float(bfloat16_t(t3.x)) : t3.x; if (v > bv) { bv = v; bi = uint(y3); } }
                tg_v[fn_ * 8u + fm] = bv; tg_i[fn_ * 8u + fm] = bi;
            }
            if (r1) {
                float bv = -INFINITY; uint bi = 0u;
                if (y0 < V) { float v = round_bf16 ? float(bfloat16_t(t0.y)) : t0.y; if (v > bv) { bv = v; bi = uint(y0); } }
                if (y1 < V) { float v = round_bf16 ? float(bfloat16_t(t1.y)) : t1.y; if (v > bv) { bv = v; bi = uint(y1); } }
                if (y2 < V) { float v = round_bf16 ? float(bfloat16_t(t2.y)) : t2.y; if (v > bv) { bv = v; bi = uint(y2); } }
                if (y3 < V) { float v = round_bf16 ? float(bfloat16_t(t3.y)) : t3.y; if (v > bv) { bv = v; bi = uint(y3); } }
                tg_v[(fn_ + 1u) * 8u + fm] = bv; tg_i[(fn_ + 1u) * 8u + fm] = bi;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < uint(M)) {
            float bv = -INFINITY;
            uint bi = 0u;
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                const float v = tg_v[lane * 8u + c];
                const uint idx = tg_i[lane * 8u + c];
                if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
            }
            const uint out_off = uint(m_base + int(lane)) * n_tgs + tgid.x;
            out_vals[out_off] = bv;
            out_idxs[out_off] = bi;
        }
    }
}

template [[host_name("dmlx_lmhead_q4_g64_argmax_f16_wk8")]]
kernel void dmlx_lmhead_q4_g64_argmax_tpl<half, 8, false>(const device half*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, device float*, device uint*, constant uint*, uint, uint, uint2);
template [[host_name("dmlx_lmhead_q4_g64_argmax_bf16_wk8")]]
kernel void dmlx_lmhead_q4_g64_argmax_tpl<bfloat16_t, 8, false>(const device bfloat16_t*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, device float*, device uint*, constant uint*, uint, uint, uint2);
template [[host_name("dmlx_lmhead_q4_g64_argmax_f16_wk6")]]
kernel void dmlx_lmhead_q4_g64_argmax_tpl<half, 6, false>(const device half*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, device float*, device uint*, constant uint*, uint, uint, uint2);
template [[host_name("dmlx_lmhead_q4_g64_argmax_bf16_wk6")]]
kernel void dmlx_lmhead_q4_g64_argmax_tpl<bfloat16_t, 6, false>(const device bfloat16_t*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, device float*, device uint*, constant uint*, uint, uint, uint2);
template [[host_name("dmlx_lmhead_q4_g64_argmax_m16_f16_wk8")]]
kernel void dmlx_lmhead_q4_g64_argmax_tpl<half, 8, true>(const device half*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, device float*, device uint*, constant uint*, uint, uint, uint2);
template [[host_name("dmlx_lmhead_q4_g64_argmax_m16_bf16_wk8")]]
kernel void dmlx_lmhead_q4_g64_argmax_tpl<bfloat16_t, 8, true>(const device bfloat16_t*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, device float*, device uint*, constant uint*, uint, uint, uint2);
template [[host_name("dmlx_lmhead_q4_g64_argmax_m16_f16_wk6")]]
kernel void dmlx_lmhead_q4_g64_argmax_tpl<half, 6, true>(const device half*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, device float*, device uint*, constant uint*, uint, uint, uint2);
template [[host_name("dmlx_lmhead_q4_g64_argmax_m16_bf16_wk6")]]
kernel void dmlx_lmhead_q4_g64_argmax_tpl<bfloat16_t, 6, true>(const device bfloat16_t*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, device float*, device uint*, constant uint*, uint, uint, uint2);

kernel void dmlx_lmhead_argmax_reduce_n(
    const device float* in_vals [[buffer(0)]],
    const device uint* in_idxs  [[buffer(1)]],
    device int* out_argmax      [[buffer(2)]],
    constant uint& n_tgs        [[buffer(3)]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sgid                   [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint row                    [[threadgroup_position_in_grid]]
) {
    const uint base = row * n_tgs;
    float bv = -INFINITY;
    uint bi = 0u;
    for (uint i = tid; i < n_tgs; i += 256u) {
        const float v = in_vals[base + i];
        const uint idx = in_idxs[base + i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(bv, off);
        const uint oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8];
    threadgroup uint si[8];
    if (lane == 0u) { sv[sgid] = bv; si[sgid] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fbv = sv[0];
        uint fbi = si[0];
        #pragma unroll
        for (uint s = 1u; s < 8u; ++s) {
            if (sv[s] > fbv || (sv[s] == fbv && si[s] < fbi)) { fbv = sv[s]; fbi = si[s]; }
        }
        out_argmax[row] = int(fbi);
    }
}

// Fused Q4_G64 LM-head + optional softcap + per-shard Top-K (K <= 32) for M <= 8 (BN=32) or M <= 16 (BN=16).
template <typename InT, int WK, bool M16>
kernel void dmlx_lmhead_q4_g64_topk_tpl(
    const device InT* x             [[buffer(0)]],
    const device uint* w_q          [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]],
    const device bfloat16_t* biases [[buffer(3)]],
    device float* out_vals          [[buffer(4)]],
    device int* out_idxs            [[buffer(5)]],
    constant uint* params           [[buffer(6)]], // [M, K, V, n_shards, shard_k, round_bf16, softcap_bits]
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint shard                      [[threadgroup_position_in_grid]]
) {
    constexpr int BK = 128, GS = 64, TN = 4, BN = M16 ? 16 : 32, MAX_M = M16 ? 16 : 8;
    const int M = min(int(params[0]), MAX_M);
    const int K = int(params[1]);
    const int V = int(params[2]);
    const uint n_shards = params[3];
    const uint shard_k = clamp(params[4], 1u, 32u);
    const bool round_bf16 = (params[5] != 0u);
    const float softcap = as_type<float>(params[6]);
    if (M <= 0) return;

    const long ROW_BYTES = long(K) >> 1;
    const int GROUPS = K / GS;
    const uint n_tiles = (uint(V) + uint(BN) - 1u) / uint(BN);

    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const bool r0 = int(fn_) < M;
    const bool r1 = int(fn_) + 1 < M;
    const bool r0_hi = 8 + int(fn_) < M;
    const bool r1_hi = 8 + int(fn_) + 1 < M;
    const int g_off = int(fn_) >> 2;

    const device uchar* wb = (const device uchar*)w_q + 8 * fn_;
    const device InT* x0 = x + long(min(int(fn_), M - 1)) * long(K) + 16 * fm;
    const device InT* x1 = x + long(min(int(fn_) + 1, M - 1)) * long(K) + 16 * fm;
    const device InT* x0_hi = x + long(min(8 + int(fn_), M - 1)) * long(K) + 16 * fm;
    const device InT* x1_hi = x + long(min(8 + int(fn_) + 1, M - 1)) * long(K) + 16 * fm;

    threadgroup float2 part[(WK - 1) * TN * 32];
    threadgroup float tg_tile_v[MAX_M * BN];
    threadgroup float tg_top_v[MAX_M * 32];
    threadgroup int tg_top_i[MAX_M * 32];

    float min_v = -INFINITY;
    int min_i = 0x7fffffff;
    uint min_slot = 0u;
    if (sgid == 0u && lane < uint(M)) {
        for (uint k = 0u; k < shard_k; ++k) {
            tg_top_v[lane * 32u + k] = -INFINITY;
            tg_top_i[lane * 32u + k] = 0x7fffffff;
        }
    }

    for (uint tile = shard; tile < n_tiles; tile += n_shards) {
        const long loc_col = long(tile) * BN;
        const long c0 = min(loc_col +  0 + long(fm), long(V - 1));
        const long c1 = min(loc_col +  8 + long(fm), long(V - 1));
        const long c2 = min(loc_col + 16 + long(fm), long(V - 1));
        const long c3 = min(loc_col + 24 + long(fm), long(V - 1));

        simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc2 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc3 = simdgroup_matrix<float, 8, 8>(0.0f);

        for (int k = int(sgid) * BK; k < K; k += WK * BK) {
            const vec<half, 8> xa0 = dmlx_load_h8(x0 + k);
            const vec<half, 8> xb0 = dmlx_load_h8(x0 + k + 8);
            const vec<half, 8> xa1 = dmlx_load_h8(x1 + k);
            const vec<half, 8> xb1 = dmlx_load_h8(x1 + k + 8);
            const int kg = k / GS;
            const long k2 = long(k) >> 1;
            const uint4 wq0 = *((const device uint4*)(wb + c0 * ROW_BYTES + k2));
            const uint4 wq1 = *((const device uint4*)(wb + c1 * ROW_BYTES + k2));
            const half sc0 = half(scales[c0 * GROUPS + g_off + kg]);
            const half bs0 = half(biases[c0 * GROUPS + g_off + kg]);
            const half sc1 = half(scales[c1 * GROUPS + g_off + kg]);
            const half bs1 = half(biases[c1 * GROUPS + g_off + kg]);
            if (M16) {
                const vec<half, 8> xa0_hi = dmlx_load_h8(x0_hi + k);
                const vec<half, 8> xb0_hi = dmlx_load_h8(x0_hi + k + 8);
                const vec<half, 8> xa1_hi = dmlx_load_h8(x1_hi + k);
                const vec<half, 8> xb1_hi = dmlx_load_h8(x1_hi + k + 8);
                DMLX_Q4_HALF_MMA_STEP_M16(acc0, acc2, wq0, sc0, bs0, xa0, xa1, xb0, xb1, xa0_hi, xa1_hi, xb0_hi, xb1_hi);
                DMLX_Q4_HALF_MMA_STEP_M16(acc1, acc3, wq1, sc1, bs1, xa0, xa1, xb0, xb1, xa0_hi, xa1_hi, xb0_hi, xb1_hi);
            } else {
                const uint4 wq2 = *((const device uint4*)(wb + c2 * ROW_BYTES + k2));
                const uint4 wq3 = *((const device uint4*)(wb + c3 * ROW_BYTES + k2));
                const half sc2 = half(scales[c2 * GROUPS + g_off + kg]);
                const half bs2 = half(biases[c2 * GROUPS + g_off + kg]);
                const half sc3 = half(scales[c3 * GROUPS + g_off + kg]);
                const half bs3 = half(biases[c3 * GROUPS + g_off + kg]);
                DMLX_Q4_HALF_MMA_STEP(acc0, wq0, sc0, bs0, xa0, xa1, xb0, xb1);
                DMLX_Q4_HALF_MMA_STEP(acc1, wq1, sc1, bs1, xa0, xa1, xb0, xb1);
                DMLX_Q4_HALF_MMA_STEP(acc2, wq2, sc2, bs2, xa0, xa1, xb0, xb1);
                DMLX_Q4_HALF_MMA_STEP(acc3, wq3, sc3, bs3, xa0, xa1, xb0, xb1);
            }
        }

        if (sgid > 0u) {
            part[((int(sgid) - 1) * TN + 0) * 32 + int(lane)] = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
            part[((int(sgid) - 1) * TN + 1) * 32 + int(lane)] = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
            part[((int(sgid) - 1) * TN + 2) * 32 + int(lane)] = float2(acc2.thread_elements()[0], acc2.thread_elements()[1]);
            part[((int(sgid) - 1) * TN + 3) * 32 + int(lane)] = float2(acc3.thread_elements()[0], acc3.thread_elements()[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid == 0u) {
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
            if (M16) {
                if (r0) {
                    tg_tile_v[fn_ * 16u + 0u + fm] = dmlx_lmh_post_val(t0.x, round_bf16, softcap);
                    tg_tile_v[fn_ * 16u + 8u + fm] = dmlx_lmh_post_val(t1.x, round_bf16, softcap);
                }
                if (r1) {
                    tg_tile_v[(fn_ + 1u) * 16u + 0u + fm] = dmlx_lmh_post_val(t0.y, round_bf16, softcap);
                    tg_tile_v[(fn_ + 1u) * 16u + 8u + fm] = dmlx_lmh_post_val(t1.y, round_bf16, softcap);
                }
                if (r0_hi) {
                    tg_tile_v[(8u + fn_) * 16u + 0u + fm] = dmlx_lmh_post_val(t2.x, round_bf16, softcap);
                    tg_tile_v[(8u + fn_) * 16u + 8u + fm] = dmlx_lmh_post_val(t3.x, round_bf16, softcap);
                }
                if (r1_hi) {
                    tg_tile_v[(9u + fn_) * 16u + 0u + fm] = dmlx_lmh_post_val(t2.y, round_bf16, softcap);
                    tg_tile_v[(9u + fn_) * 16u + 8u + fm] = dmlx_lmh_post_val(t3.y, round_bf16, softcap);
                }
            } else {
                if (r0) {
                    tg_tile_v[fn_ * 32u +  0u + fm] = dmlx_lmh_post_val(t0.x, round_bf16, softcap);
                    tg_tile_v[fn_ * 32u +  8u + fm] = dmlx_lmh_post_val(t1.x, round_bf16, softcap);
                    tg_tile_v[fn_ * 32u + 16u + fm] = dmlx_lmh_post_val(t2.x, round_bf16, softcap);
                    tg_tile_v[fn_ * 32u + 24u + fm] = dmlx_lmh_post_val(t3.x, round_bf16, softcap);
                }
                if (r1) {
                    tg_tile_v[(fn_ + 1u) * 32u +  0u + fm] = dmlx_lmh_post_val(t0.y, round_bf16, softcap);
                    tg_tile_v[(fn_ + 1u) * 32u +  8u + fm] = dmlx_lmh_post_val(t1.y, round_bf16, softcap);
                    tg_tile_v[(fn_ + 1u) * 32u + 16u + fm] = dmlx_lmh_post_val(t2.y, round_bf16, softcap);
                    tg_tile_v[(fn_ + 1u) * 32u + 24u + fm] = dmlx_lmh_post_val(t3.y, round_bf16, softcap);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < uint(M)) {
                const uint tbase = lane * uint(BN);
                const uint rbase = lane * 32u;
                for (uint c = 0u; c < uint(BN); ++c) {
                    const uint col = uint(loc_col) + c;
                    if (col >= uint(V)) break;
                    const float v = tg_tile_v[tbase + c];
                    const int ci = int(col);
                    if (v > min_v || (v == min_v && ci < min_i)) {
                        tg_top_v[rbase + min_slot] = v;
                        tg_top_i[rbase + min_slot] = ci;
                        float wv = tg_top_v[rbase];
                        int wi = tg_top_i[rbase];
                        uint ws = 0u;
                        for (uint k = 1u; k < shard_k; ++k) {
                            const float kv = tg_top_v[rbase + k];
                            const int ki = tg_top_i[rbase + k];
                            if (kv < wv || (kv == wv && ki > wi)) { wv = kv; wi = ki; ws = k; }
                        }
                        min_v = wv; min_i = wi; min_slot = ws;
                    }
                }
            }
        }
        if (tile + n_shards < n_tiles) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sgid == 0u && lane < uint(M)) {
        const ulong dst_base = (ulong(lane) * ulong(n_shards) + ulong(shard)) * ulong(shard_k);
        const uint rbase = lane * 32u;
        for (uint k = 0u; k < shard_k; ++k) {
            out_vals[dst_base + k] = tg_top_v[rbase + k];
            out_idxs[dst_base + k] = tg_top_i[rbase + k];
        }
    }
}

template [[host_name("dmlx_lmhead_q4_g64_topk_m8_f16_wk8")]]
kernel void dmlx_lmhead_q4_g64_topk_tpl<half, 8, false>(const device half*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, device float*, device int*, constant uint*, uint, uint, uint);
template [[host_name("dmlx_lmhead_q4_g64_topk_m8_bf16_wk8")]]
kernel void dmlx_lmhead_q4_g64_topk_tpl<bfloat16_t, 8, false>(const device bfloat16_t*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, device float*, device int*, constant uint*, uint, uint, uint);
template [[host_name("dmlx_lmhead_q4_g64_topk_m8_f16_wk6")]]
kernel void dmlx_lmhead_q4_g64_topk_tpl<half, 6, false>(const device half*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, device float*, device int*, constant uint*, uint, uint, uint);
template [[host_name("dmlx_lmhead_q4_g64_topk_m8_bf16_wk6")]]
kernel void dmlx_lmhead_q4_g64_topk_tpl<bfloat16_t, 6, false>(const device bfloat16_t*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, device float*, device int*, constant uint*, uint, uint, uint);
template [[host_name("dmlx_lmhead_q4_g64_topk_m16_f16_wk8")]]
kernel void dmlx_lmhead_q4_g64_topk_tpl<half, 8, true>(const device half*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, device float*, device int*, constant uint*, uint, uint, uint);
template [[host_name("dmlx_lmhead_q4_g64_topk_m16_bf16_wk8")]]
kernel void dmlx_lmhead_q4_g64_topk_tpl<bfloat16_t, 8, true>(const device bfloat16_t*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, device float*, device int*, constant uint*, uint, uint, uint);
template [[host_name("dmlx_lmhead_q4_g64_topk_m16_f16_wk6")]]
kernel void dmlx_lmhead_q4_g64_topk_tpl<half, 6, true>(const device half*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, device float*, device int*, constant uint*, uint, uint, uint);
template [[host_name("dmlx_lmhead_q4_g64_topk_m16_bf16_wk6")]]
kernel void dmlx_lmhead_q4_g64_topk_tpl<bfloat16_t, 6, true>(const device bfloat16_t*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, device float*, device int*, constant uint*, uint, uint, uint);

// =========================================================================
// Byte-Aligned 4+4 Bit-Plane Lossless Pruning for Q8_G64 LM-Head Argmax
//
// Each uint8 weight q = (q_hi << 4) | q_lo (group_size = 64) is split into
// two 4-bit packed planes: w_hi[V, K/8] and w_lo[V, K/8].
// Phase 1 reads ONLY w_hi (50% weight DRAM), computes exact per-token bounds
// [min_logit, max_logit] from signed group sums of x, and finds global
// threshold tau = max_v(min_logit[v]).
// Phase 2 reads w_lo ONLY for surviving tokens with max_logit >= tau (typically
// < 5% of vocab), yielding 100% exact greedy argmax with ~47% DRAM reduction.
// =========================================================================

template <typename InT>
kernel void dmlx_lmhead_q8_bp_phase1_tpl(
    const device InT* x             [[buffer(0)]],
    const device uint* w_hi         [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]],
    const device bfloat16_t* biases [[buffer(3)]],
    device float* out_hi_dot        [[buffer(4)]],
    device float* out_max_bound     [[buffer(5)]],
    device float* out_tau_parts     [[buffer(6)]],
    constant uint* params           [[buffer(7)]], // [0]=L, [1]=K, [2]=V, [3]=n_tgs
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint2 tgid                      [[threadgroup_position_in_grid]]
) {
    threadgroup float tg_x_pos[256];
    threadgroup float tg_x_neg[256];
    threadgroup float tg_x_sum[256];
    threadgroup float tg_tau[8];
    const uint K = params[1];
    const uint V = params[2];
    const uint n_tgs = params[3];
    const uint row = tgid.y;
    const uint n_groups = K >> 6;
    const uint kw = K >> 3;
    const uint tid = sgid * 32u + lane;

    const device InT* xr = x + (ulong)row * (ulong)K;
    for (uint g = tid; g < n_groups; g += 256u) {
        float xp = 0.0f;
        float xn = 0.0f;
        const device InT* xg = xr + (ulong)(g << 6);
        for (uint k = 0; k < 64u; ++k) {
            float xv = float(xg[k]);
            if (xv >= 0.0f) xp += xv;
            else xn += xv;
        }
        tg_x_pos[g] = xp;
        tg_x_neg[g] = xn;
        tg_x_sum[g] = xp + xn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint v_base = tgid.x * 32u + sgid * 4u;
    float best_min = -INFINITY;

    for (uint r = 0; r < 4u; ++r) {
        const uint v = v_base + r;
        if (v >= V) continue;

        const device uint* wv = w_hi + (ulong)v * (ulong)kw;
        const device bfloat16_t* sv = scales + (ulong)v * (ulong)n_groups;
        const device bfloat16_t* bv = biases + (ulong)v * (ulong)n_groups;

        float acc_hi = 0.0f;
        float acc_lo_min = 0.0f;
        float acc_lo_max = 0.0f;

        for (uint g = 0; g < n_groups; ++g) {
            const float sc = float(sv[g]);
            const float bs = float(bv[g]);
            const uint k0 = (g << 6) + (lane << 1);
            const uint word = wv[(g << 3) + (lane >> 2)];
            const uint shift = (lane & 3u) * 8u;
            const uint q0 = (word >> shift) & 0xFu;
            const uint q1 = (word >> (shift + 4u)) & 0xFu;
            const float x0 = float(xr[k0]);
            const float x1 = float(xr[k0 + 1u]);
            acc_hi += (x0 * float(q0) + x1 * float(q1)) * (16.0f * sc);
            if (lane == 0u) {
                acc_hi += bs * tg_x_sum[g];
                const float xp = tg_x_pos[g];
                const float xn = tg_x_neg[g];
                if (sc >= 0.0f) {
                    acc_lo_min += 15.0f * sc * xn;
                    acc_lo_max += 15.0f * sc * xp;
                } else {
                    acc_lo_min += 15.0f * sc * xp;
                    acc_lo_max += 15.0f * sc * xn;
                }
            }
        }
        acc_hi = simd_sum(acc_hi);
        if (lane == 0u) {
            const float eps = 1e-4f * (fabs(acc_hi) + fabs(acc_lo_max) + fabs(acc_lo_min) + 1.0f);
            const float min_b = acc_hi + acc_lo_min - eps;
            const float max_b = acc_hi + acc_lo_max + eps;
            const ulong out_idx = (ulong)row * (ulong)V + (ulong)v;
            out_hi_dot[out_idx] = acc_hi;
            out_max_bound[out_idx] = max_b;
            if (min_b > best_min) best_min = min_b;
        }
    }

    if (lane == 0u) tg_tau[sgid] = best_min;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && lane == 0u) {
        float m = tg_tau[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (tg_tau[s] > m) m = tg_tau[s];
        }
        out_tau_parts[(ulong)row * (ulong)n_tgs + (ulong)tgid.x] = m;
    }
}

template [[host_name("dmlx_lmhead_q8_bp_phase1_f16")]]
kernel void dmlx_lmhead_q8_bp_phase1_tpl<half>(const device half*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, device float*, device float*, device float*, constant uint*, uint, uint, uint2);
template [[host_name("dmlx_lmhead_q8_bp_phase1_bf16")]]
kernel void dmlx_lmhead_q8_bp_phase1_tpl<bfloat16_t>(const device bfloat16_t*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, device float*, device float*, device float*, constant uint*, uint, uint, uint2);

kernel void dmlx_lmhead_q8_bp_tau_reduce(
    const device float* tau_parts    [[buffer(0)]],
    device float* out_tau            [[buffer(1)]],
    device atomic_uint* out_surv     [[buffer(2)]],
    constant uint& n_tgs             [[buffer(3)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup float sv[8];
    const device float* row_p = tau_parts + (ulong)row * (ulong)n_tgs;
    float best = -INFINITY;
    for (uint i = tid; i < n_tgs; i += 256u) best = max(best, row_p[i]);
    best = simd_max(best);
    if ((tid & 31u) == 0u) sv[tid >> 5u] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m0 = max(max(sv[0], sv[1]), max(sv[2], sv[3]));
        float m1 = max(max(sv[4], sv[5]), max(sv[6], sv[7]));
        out_tau[row] = max(m0, m1);
        atomic_store_explicit(&out_surv[row], 0u, memory_order_relaxed);
    }
}

template <typename InT>
kernel void dmlx_lmhead_q8_bp_phase2_tpl(
    const device InT* x             [[buffer(0)]],
    const device uint* w_lo         [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]],
    const device float* hi_dot      [[buffer(3)]],
    const device float* max_bound   [[buffer(4)]],
    const device float* tau_buf     [[buffer(5)]],
    device float* out_pv            [[buffer(6)]],
    device uint* out_pi             [[buffer(7)]],
    device atomic_uint* out_surv    [[buffer(8)]],
    constant uint* params           [[buffer(9)]], // [0]=L, [1]=K, [2]=V, [3]=n_tgs, [4]=round_bf16_cmp
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint2 tgid                      [[threadgroup_position_in_grid]]
) {
    threadgroup float tg_v[8];
    threadgroup uint tg_i[8];
    const uint K = params[1];
    const uint V = params[2];
    const uint n_tgs = params[3];
    const bool round_bf16 = (params[4] != 0u);
    const uint row = tgid.y;
    const uint n_groups = K >> 6;
    const uint kw = K >> 3;
    const float tau = tau_buf[row];

    const device InT* xr = x + (ulong)row * (ulong)K;
    const uint v_base = tgid.x * 32u + sgid * 4u;

    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    uint local_surv = 0u;

    for (uint r = 0; r < 4u; ++r) {
        const uint v = v_base + r;
        if (v >= V) continue;
        const ulong idx = (ulong)row * (ulong)V + (ulong)v;
        if (max_bound[idx] < tau) continue;

        if (lane == 0u) local_surv += 1u;

        const device uint* wv = w_lo + (ulong)v * (ulong)kw;
        const device bfloat16_t* sv = scales + (ulong)v * (ulong)n_groups;
        float acc_lo = 0.0f;
        for (uint g = 0; g < n_groups; ++g) {
            const float sc = float(sv[g]);
            const uint k0 = (g << 6) + (lane << 1);
            const uint word = wv[(g << 3) + (lane >> 2)];
            const uint shift = (lane & 3u) * 8u;
            const uint q0 = (word >> shift) & 0xFu;
            const uint q1 = (word >> (shift + 4u)) & 0xFu;
            acc_lo += (float(xr[k0]) * float(q0) + float(xr[k0 + 1u]) * float(q1)) * sc;
        }
        acc_lo = simd_sum(acc_lo);
        if (lane == 0u) {
            float full_v = hi_dot[idx] + acc_lo;
            if (round_bf16) full_v = float(bfloat16_t(full_v));
            if (full_v > best_v || (full_v == best_v && v < best_i)) {
                best_v = full_v;
                best_i = v;
            }
        }
    }

    if (lane == 0u) {
        tg_v[sgid] = best_v;
        tg_i[sgid] = best_i;
        if (local_surv > 0u) {
            atomic_fetch_add_explicit(&out_surv[row], local_surv, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && lane == 0u) {
        float bv = tg_v[0];
        uint bi = tg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (tg_v[s] > bv || (tg_v[s] == bv && tg_i[s] < bi)) { bv = tg_v[s]; bi = tg_i[s]; }
        }
        const ulong out_slot = (ulong)row * (ulong)n_tgs + (ulong)tgid.x;
        out_pv[out_slot] = bv;
        out_pi[out_slot] = bi;
    }
}

template [[host_name("dmlx_lmhead_q8_bp_phase2_f16")]]
kernel void dmlx_lmhead_q8_bp_phase2_tpl<half>(const device half*, const device uint*, const device bfloat16_t*, const device float*, const device float*, const device float*, device float*, device uint*, device atomic_uint*, constant uint*, uint, uint, uint2);
template [[host_name("dmlx_lmhead_q8_bp_phase2_bf16")]]
kernel void dmlx_lmhead_q8_bp_phase2_tpl<bfloat16_t>(const device bfloat16_t*, const device uint*, const device bfloat16_t*, const device float*, const device float*, const device float*, device float*, device uint*, device atomic_uint*, constant uint*, uint, uint, uint2);
