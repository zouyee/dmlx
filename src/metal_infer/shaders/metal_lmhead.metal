#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float dmlx_lmh_post_val(float v, bool round_bf16, float softcap, float inv_softcap) {
    if (round_bf16) v = float(bfloat16_t(v));
    if (softcap > 0.0f) v = softcap * tanh(v * inv_softcap);
    return v;
}

inline void dmlx_lmh_cand(thread float& bv, thread uint& bi, float v, long col, int V, bool round_bf16) {
    if (col < V) {
        if (round_bf16) v = float(bfloat16_t(v));
        if (v > bv) { bv = v; bi = uint(col); }
    }
}

// Shared Q4_G64 MMA tile dot + cross-SG reduction onto sgid==0 (M <= 8 BN=32 or M <= 16 BN=16).
template <typename InT, int WK, bool M16>
static inline void dmlx_lmhead_q4_tile_reduce(
    const device InT* x, const device uchar* wb,
    const device bfloat16_t* scales, const device bfloat16_t* biases,
    threadgroup float2* part,
    int M, int K, int V, long loc_col,
    uint sgid, uint lane, uint fm, uint fn_,
    thread float2 t_out[4]
) {
    constexpr int BK = 128, GS = 64, TN = 4;
    const long ROW_BYTES = long(K) >> 1;
    const int GROUPS = K / GS;
    const int g_off = int(fn_) >> 2;

    const long c0 = min(loc_col +  0 + long(fm), long(V - 1));
    const long c1 = min(loc_col +  8 + long(fm), long(V - 1));
    const long c2 = min(loc_col + 16 + long(fm), long(V - 1));
    const long c3 = min(loc_col + 24 + long(fm), long(V - 1));

    const device InT* x0 = x + long(min(int(fn_), M - 1)) * long(K) + 16 * fm;
    const device InT* x1 = x + long(min(int(fn_) + 1, M - 1)) * long(K) + 16 * fm;
    const device InT* x0_hi = x + long(min(8 + int(fn_), M - 1)) * long(K) + 16 * fm;
    const device InT* x1_hi = x + long(min(8 + int(fn_) + 1, M - 1)) * long(K) + 16 * fm;

    simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc2 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc3 = simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<half, 8> xa0 = dmlx_load_h8(x0 + k), xb0 = dmlx_load_h8(x0 + k + 8);
        const vec<half, 8> xa1 = dmlx_load_h8(x1 + k), xb1 = dmlx_load_h8(x1 + k + 8);
        const int kg = k / GS;
        const long k2 = long(k) >> 1;
        const uint4 wq0 = *((const device uint4*)(wb + c0 * ROW_BYTES + k2));
        const uint4 wq1 = *((const device uint4*)(wb + c1 * ROW_BYTES + k2));
        const half sc0 = half(scales[c0 * GROUPS + g_off + kg]), bs0 = half(biases[c0 * GROUPS + g_off + kg]);
        const half sc1 = half(scales[c1 * GROUPS + g_off + kg]), bs1 = half(biases[c1 * GROUPS + g_off + kg]);
        if (M16) {
            const vec<half, 8> xa0_hi = dmlx_load_h8(x0_hi + k), xb0_hi = dmlx_load_h8(x0_hi + k + 8);
            const vec<half, 8> xa1_hi = dmlx_load_h8(x1_hi + k), xb1_hi = dmlx_load_h8(x1_hi + k + 8);
            DMLX_Q4_HALF_MMA_STEP_M16(acc0, acc2, wq0, sc0, bs0, xa0, xa1, xb0, xb1, xa0_hi, xa1_hi, xb0_hi, xb1_hi);
            DMLX_Q4_HALF_MMA_STEP_M16(acc1, acc3, wq1, sc1, bs1, xa0, xa1, xb0, xb1, xa0_hi, xa1_hi, xb0_hi, xb1_hi);
        } else {
            const uint4 wq2 = *((const device uint4*)(wb + c2 * ROW_BYTES + k2));
            const uint4 wq3 = *((const device uint4*)(wb + c3 * ROW_BYTES + k2));
            const half sc2 = half(scales[c2 * GROUPS + g_off + kg]), bs2 = half(biases[c2 * GROUPS + g_off + kg]);
            const half sc3 = half(scales[c3 * GROUPS + g_off + kg]), bs3 = half(biases[c3 * GROUPS + g_off + kg]);
            DMLX_Q4_HALF_MMA_STEP(acc0, wq0, sc0, bs0, xa0, xa1, xb0, xb1);
            DMLX_Q4_HALF_MMA_STEP(acc1, wq1, sc1, bs1, xa0, xa1, xb0, xb1);
            DMLX_Q4_HALF_MMA_STEP(acc2, wq2, sc2, bs2, xa0, xa1, xb0, xb1);
            DMLX_Q4_HALF_MMA_STEP(acc3, wq3, sc3, bs3, xa0, xa1, xb0, xb1);
        }
    }

    if (sgid > 0u) {
        const int pb = (int(sgid) - 1) * TN;
        part[(pb + 0) * 32 + int(lane)] = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        part[(pb + 1) * 32 + int(lane)] = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
        part[(pb + 2) * 32 + int(lane)] = float2(acc2.thread_elements()[0], acc2.thread_elements()[1]);
        part[(pb + 3) * 32 + int(lane)] = float2(acc3.thread_elements()[0], acc3.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        t_out[0] = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        t_out[1] = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
        t_out[2] = float2(acc2.thread_elements()[0], acc2.thread_elements()[1]);
        t_out[3] = float2(acc3.thread_elements()[0], acc3.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) t_out[n] += part[(wk * TN + n) * 32 + int(lane)];
        }
    }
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
    constexpr int TN = 4, BN = M16 ? 16 : 32, MAX_M = M16 ? 16 : 8;
    const int M_all = int(params[0]), K = int(params[1]), V = int(params[2]);
    const uint n_tgs = params[3];
    const bool round_bf16 = (params[4] != 0u);

    const int m_base = int(tgid.y) * MAX_M;
    const int M = min(M_all - m_base, MAX_M);
    if (M <= 0) return;

    const uint fm = dmlx_mma_fm(lane), fn_ = dmlx_mma_fn(lane);
    const long loc_col = long(tgid.x) * BN;

    threadgroup float2 part[(WK - 1) * TN * 32];
    threadgroup float tg_v[MAX_M * 8];
    threadgroup uint tg_i[MAX_M * 8];
    float2 t[4];
    dmlx_lmhead_q4_tile_reduce<InT, WK, M16>(
        x + long(m_base) * long(K), (const device uchar*)w_q + 8 * fn_, scales, biases,
        part, M, K, V, loc_col, sgid, lane, fm, fn_, t);

    if (sgid == 0u) {
        const long y0 = loc_col + 0 + long(fm), y1 = loc_col + 8 + long(fm);
        if (M16) {
            const uint rows[4] = { fn_, fn_ + 1u, 8u + fn_, 9u + fn_ };
            const float2 vs[4] = { float2(t[0].x, t[1].x), float2(t[0].y, t[1].y), float2(t[2].x, t[3].x), float2(t[2].y, t[3].y) };
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (int(rows[r]) < M) {
                    float bv = -INFINITY; uint bi = 0u;
                    dmlx_lmh_cand(bv, bi, vs[r].x, y0, V, round_bf16);
                    dmlx_lmh_cand(bv, bi, vs[r].y, y1, V, round_bf16);
                    tg_v[rows[r] * 8u + fm] = bv; tg_i[rows[r] * 8u + fm] = bi;
                }
            }
        } else {
            const long y2 = loc_col + 16 + long(fm), y3 = loc_col + 24 + long(fm);
            const uint rows[2] = { fn_, fn_ + 1u };
            const float4 vs[2] = { float4(t[0].x, t[1].x, t[2].x, t[3].x), float4(t[0].y, t[1].y, t[2].y, t[3].y) };
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (int(rows[r]) < M) {
                    float bv = -INFINITY; uint bi = 0u;
                    dmlx_lmh_cand(bv, bi, vs[r].x, y0, V, round_bf16);
                    dmlx_lmh_cand(bv, bi, vs[r].y, y1, V, round_bf16);
                    dmlx_lmh_cand(bv, bi, vs[r].z, y2, V, round_bf16);
                    dmlx_lmh_cand(bv, bi, vs[r].w, y3, V, round_bf16);
                    tg_v[rows[r] * 8u + fm] = bv; tg_i[rows[r] * 8u + fm] = bi;
                }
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

#define DMLX_INST_LMH_ARGMAX(NAME, INTYPE, WK, M16) \
template [[host_name(NAME)]] \
kernel void dmlx_lmhead_q4_g64_argmax_tpl<INTYPE, WK, M16>( \
    const device INTYPE*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, \
    device float*, device uint*, constant uint*, uint, uint, uint2);

DMLX_INST_LMH_ARGMAX("dmlx_lmhead_q4_g64_argmax_f16_wk8",     half,       8, false)
DMLX_INST_LMH_ARGMAX("dmlx_lmhead_q4_g64_argmax_bf16_wk8",    bfloat16_t, 8, false)
DMLX_INST_LMH_ARGMAX("dmlx_lmhead_q4_g64_argmax_f16_wk6",     half,       6, false)
DMLX_INST_LMH_ARGMAX("dmlx_lmhead_q4_g64_argmax_bf16_wk6",    bfloat16_t, 6, false)
DMLX_INST_LMH_ARGMAX("dmlx_lmhead_q4_g64_argmax_m16_f16_wk8", half,       8, true)
DMLX_INST_LMH_ARGMAX("dmlx_lmhead_q4_g64_argmax_m16_bf16_wk8",bfloat16_t, 8, true)
DMLX_INST_LMH_ARGMAX("dmlx_lmhead_q4_g64_argmax_m16_f16_wk6", half,       6, true)
DMLX_INST_LMH_ARGMAX("dmlx_lmhead_q4_g64_argmax_m16_bf16_wk6",bfloat16_t, 6, true)
#undef DMLX_INST_LMH_ARGMAX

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
        const float ov = simd_shuffle_xor(bv, off);
        const uint oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8];
    threadgroup uint si[8];
    if (lane == 0u) { sv[sgid] = bv; si[sgid] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float fbv = (lane < 8u) ? sv[lane] : -INFINITY;
        uint fbi = (lane < 8u) ? si[lane] : 0u;
        for (ushort off = 4; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(fbv, off);
            const uint oi = simd_shuffle_xor(fbi, off);
            if (ov > fbv || (ov == fbv && oi < fbi)) { fbv = ov; fbi = oi; }
        }
        if (lane == 0u) out_argmax[row] = int(fbi);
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
    constexpr int TN = 4, BN = M16 ? 16 : 32, MAX_M = M16 ? 16 : 8;
    const int M = min(int(params[0]), MAX_M), K = int(params[1]), V = int(params[2]);
    const uint n_shards = params[3], shard_k = clamp(params[4], 1u, 32u);
    const bool round_bf16 = (params[5] != 0u);
    const float softcap = as_type<float>(params[6]);
    const float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    if (M <= 0) return;

    const uint n_tiles = (uint(V) + uint(BN) - 1u) / uint(BN);
    const uint fm = dmlx_mma_fm(lane), fn_ = dmlx_mma_fn(lane);
    const device uchar* wb = (const device uchar*)w_q + 8 * fn_;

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
        float2 t[4];
        dmlx_lmhead_q4_tile_reduce<InT, WK, M16>(
            x, wb, scales, biases, part, M, K, V, loc_col, sgid, lane, fm, fn_, t);

        if (sgid == 0u) {
            if (M16) {
                const uint rows[4] = { fn_, fn_ + 1u, 8u + fn_, 9u + fn_ };
                const float2 vs[4] = { float2(t[0].x, t[1].x), float2(t[0].y, t[1].y), float2(t[2].x, t[3].x), float2(t[2].y, t[3].y) };
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (int(rows[r]) < M) {
                        tg_tile_v[rows[r] * 16u + 0u + fm] = dmlx_lmh_post_val(vs[r].x, round_bf16, softcap, inv_softcap);
                        tg_tile_v[rows[r] * 16u + 8u + fm] = dmlx_lmh_post_val(vs[r].y, round_bf16, softcap, inv_softcap);
                    }
                }
            } else {
                const uint rows[2] = { fn_, fn_ + 1u };
                const float4 vs[2] = { float4(t[0].x, t[1].x, t[2].x, t[3].x), float4(t[0].y, t[1].y, t[2].y, t[3].y) };
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    if (int(rows[r]) < M) {
                        tg_tile_v[rows[r] * 32u +  0u + fm] = dmlx_lmh_post_val(vs[r].x, round_bf16, softcap, inv_softcap);
                        tg_tile_v[rows[r] * 32u +  8u + fm] = dmlx_lmh_post_val(vs[r].y, round_bf16, softcap, inv_softcap);
                        tg_tile_v[rows[r] * 32u + 16u + fm] = dmlx_lmh_post_val(vs[r].z, round_bf16, softcap, inv_softcap);
                        tg_tile_v[rows[r] * 32u + 24u + fm] = dmlx_lmh_post_val(vs[r].w, round_bf16, softcap, inv_softcap);
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < uint(M)) {
                const uint tbase = lane * uint(BN), rbase = lane * 32u;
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

#define DMLX_INST_LMH_TOPK(NAME, INTYPE, WK, M16) \
template [[host_name(NAME)]] \
kernel void dmlx_lmhead_q4_g64_topk_tpl<INTYPE, WK, M16>( \
    const device INTYPE*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, \
    device float*, device int*, constant uint*, uint, uint, uint);

DMLX_INST_LMH_TOPK("dmlx_lmhead_q4_g64_topk_m8_f16_wk8",  half,       8, false)
DMLX_INST_LMH_TOPK("dmlx_lmhead_q4_g64_topk_m8_bf16_wk8", bfloat16_t, 8, false)
DMLX_INST_LMH_TOPK("dmlx_lmhead_q4_g64_topk_m8_f16_wk6",  half,       6, false)
DMLX_INST_LMH_TOPK("dmlx_lmhead_q4_g64_topk_m8_bf16_wk6", bfloat16_t, 6, false)
DMLX_INST_LMH_TOPK("dmlx_lmhead_q4_g64_topk_m16_f16_wk8", half,       8, true)
DMLX_INST_LMH_TOPK("dmlx_lmhead_q4_g64_topk_m16_bf16_wk8",bfloat16_t, 8, true)
DMLX_INST_LMH_TOPK("dmlx_lmhead_q4_g64_topk_m16_f16_wk6", half,       6, true)
DMLX_INST_LMH_TOPK("dmlx_lmhead_q4_g64_topk_m16_bf16_wk6",bfloat16_t, 6, true)
#undef DMLX_INST_LMH_TOPK
