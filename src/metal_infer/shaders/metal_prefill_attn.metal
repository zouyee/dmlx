#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct DmlxPrefillAttnParams {
    uint S;
    uint old_kv_len;
    uint kv_cap;
    uint prefix_len;
    uint prefix_cap;
    uint n_heads;
    uint n_kv_heads;
    uint gqa_ratio;
    uint sliding_window;
    uint gate_row_stride;
    uint gate_head_stride;
    uint gate_head_offset;
    float scale_log2;
    uint has_bidir;
    uint q_blocks_per_tg;
    uint k_eq_v;
};

template <uint HD, bool KV_IS_Q8>
static inline bfloat4 dmlx_prefill_load_kv4(
    const device void *slab_raw,
    const device void *pslab_raw,
    const device void *meta_raw,
    const device void *pmeta_raw,
    uint hk, uint jp, uint c4, bool is_ring,
    constant DmlxPrefillAttnParams &p
) {
    const bool in_pfx = (jp < p.prefix_len);
    const uint slot = is_ring ? (jp % p.kv_cap) : (in_pfx ? jp : (jp - p.prefix_len));
    const uint cap = in_pfx ? p.prefix_cap : p.kv_cap;
    if (KV_IS_Q8) {
        const device uchar *qb = (const device uchar *)(in_pfx ? pslab_raw : slab_raw) + (ulong)hk * (ulong)cap * (ulong)HD;
        const device bfloat2 *mb = (const device bfloat2 *)(in_pfx ? pmeta_raw : meta_raw) + (ulong)hk * (ulong)cap * (ulong)(HD >> 5u);
        const uchar4 q = *((const device uchar4 *)(qb + (ulong)slot * (ulong)HD + c4));
        const bfloat2 sb = mb[(ulong)slot * (ulong)(HD >> 5u) + (c4 >> 5u)];
        const float sc = float(sb.x), bi = float(sb.y);
        return bfloat4(
            bfloat(float(q[0]) * sc + bi), bfloat(float(q[1]) * sc + bi),
            bfloat(float(q[2]) * sc + bi), bfloat(float(q[3]) * sc + bi));
    }
    const device bfloat *bb = (const device bfloat *)(in_pfx ? pslab_raw : slab_raw) + (ulong)hk * (ulong)cap * (ulong)HD;
    return *((const device bfloat4 *)(bb + (ulong)slot * (ulong)HD + c4));
}

// Unified causal GQA FlashAttention MMA kernel (BQ=8, BK=16, BF16 MMA for both Q@K and P@V).
// HD <= 256: 1 simdgroup/Q-head with dual ks/vs TG buffers.
// HD == 512: 2 simdgroups/Q-head across 256-dim halves reusing one kv_s TG buffer (20.25 KB TG).
template <uint HD, typename OutT, bool HAS_GATE, bool KV_IS_Q8>
kernel void dmlx_prefill_causal_sdpa_mma_tpl(
    const device bfloat *q_in     [[buffer(0)]],
    const device void   *k_slab   [[buffer(1)]],
    const device void   *v_slab   [[buffer(2)]],
    const device void   *pk_slab  [[buffer(3)]],
    const device void   *pv_slab  [[buffer(4)]],
    const device bfloat *gate_in  [[buffer(5)]],
    device OutT         *out      [[buffer(6)]],
    constant DmlxPrefillAttnParams &p [[buffer(7)]],
    const device int    *bidir_ids [[buffer(8)]],
    const device void   *k_meta   [[buffer(9)]],
    const device void   *v_meta   [[buffer(10)]],
    const device void   *pk_meta  [[buffer(11)]],
    const device void   *pv_meta  [[buffer(12)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr bool SPLIT_D = (HD == 512u);
    constexpr uint BQ = 8u;
    constexpr uint BK = 16u;
    constexpr uint DF = SPLIT_D ? 32u : (HD / 8u);
    constexpr uint KT = BK / 8u;
    constexpr uint LDK = HD + 8u;
    constexpr uint V4_PER_ROW = HD >> 2u;
    constexpr uint TOTAL_V4 = BK * V4_PER_ROW;

    threadgroup bfloat ks[BK * LDK];
    threadgroup bfloat vs[SPLIT_D ? 1u : (BK * LDK)];
    threadgroup float2 s_red[SPLIT_D ? 4u : 1u][SPLIT_D ? 2u : 1u][SPLIT_D ? 2u : 1u][SPLIT_D ? 32u : 1u];

    const uint heads_per_tg = min(p.gqa_ratio, SPLIT_D ? 4u : 8u);
    const uint head_groups = SPLIT_D ? ((p.gqa_ratio + 3u) / 4u) : ((p.gqa_ratio + 7u) / 8u);
    const uint q_blocks = SPLIT_D ? 1u : max(p.q_blocks_per_tg, 1u);
    const uint nt = heads_per_tg * (SPLIT_D ? 64u : (q_blocks * 32u));

    const uint hk = tgid.x / head_groups;
    const uint grp = tgid.x % head_groups;
    const uint row0_tg = tgid.y * q_blocks * BQ;
    if (row0_tg >= p.S || hk >= p.n_kv_heads) return;

    const uint local_h = SPLIT_D ? (sg >> 1u) : (sg % heads_per_tg);
    const uint sg_half = SPLIT_D ? (sg & 1u) : 0u;
    const uint q_blk = SPLIT_D ? 0u : (sg / heads_per_tg);
    const uint row0 = row0_tg + q_blk * BQ;
    const uint d_off = sg_half * 256u;
    const uint h = hk * p.gqa_ratio + grp * heads_per_tg + local_h;
    const bool head_ok = (h < (hk + 1u) * p.gqa_ratio) && (h < p.n_heads);
    const uint h_clamped = min(h, p.n_heads - 1u);

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    const uint row = row0 + fm;
    const bool row_ok = (row < p.S) && head_ok;
    const uint r_clamped = min(row, p.S - 1u);
    const uint qpos = p.old_kv_len + row;

    const device bfloat *qrow = q_in + ((ulong)r_clamped * (ulong)p.n_heads + (ulong)h_clamped) * (ulong)HD + d_off + fn;
    bfloat2 q_reg[DF];
    simdgroup_matrix<float, 8, 8> of[DF];
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < DF; ++d) {
        q_reg[d] = row_ok ? *((const device bfloat2 *)(qrow + d * 8u)) : bfloat2(bfloat(0.0f));
        of[d] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m = -INFINITY;
    float l = 0.0f;

    const uint first_qpos = p.old_kv_len + row0_tg;
    const uint last_row = min(row0_tg + q_blocks * BQ, p.S) - 1u;
    uint jend = p.old_kv_len + last_row + 1u;
    if (p.has_bidir != 0u) {
        const int last_g = bidir_ids[last_row];
        if (last_g >= 0) {
            uint kr = last_row + 1u;
            while (kr < p.S && bidir_ids[kr] == last_g) ++kr;
            jend = p.old_kv_len + kr;
        }
    }
    const int q_bidir = (p.has_bidir != 0u && row_ok) ? bidir_ids[row] : -1;
    const uint jstart = (p.sliding_window > 0u && first_qpos >= p.sliding_window)
        ? ((first_qpos + 1u - p.sliding_window) & ~15u)
        : 0u;
    const bool is_ring = (p.sliding_window > 0u && p.prefix_len == 0u && p.old_kv_len + p.S > p.kv_cap);

    for (uint j0 = jstart; j0 < jend; j0 += BK) {
        for (uint i = tid; i < TOTAL_V4; i += nt) {
            const uint r = i / V4_PER_ROW;
            const uint c4 = (i % V4_PER_ROW) * 4u;
            const uint jp = j0 + r;
            const bfloat4 kv4 = (jp < jend)
                ? dmlx_prefill_load_kv4<HD, KV_IS_Q8>(k_slab, pk_slab, k_meta, pk_meta, hk, jp, c4, is_ring, p)
                : bfloat4(bfloat(0.0f));
            *((threadgroup bfloat4 *)(ks + r * LDK + c4)) = kv4;
            if (!SPLIT_D) {
                const bfloat4 vv4 = (jp < jend)
                    ? dmlx_prefill_load_kv4<HD, KV_IS_Q8>(v_slab, pv_slab, v_meta, pv_meta, hk, jp, c4, is_ring, p)
                    : bfloat4(bfloat(0.0f));
                *((threadgroup bfloat4 *)(vs + r * LDK + c4)) = vv4;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> sf[KT];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) sf[t] = simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma clang loop unroll(full)
        for (uint d = 0u; d < DF; ++d) {
            simdgroup_matrix<bfloat, 8, 8> qb;
            qb.thread_elements()[0] = q_reg[d][0];
            qb.thread_elements()[1] = q_reg[d][1];
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < KT; ++t) {
                simdgroup_matrix<bfloat, 8, 8> kb;
                simdgroup_load(kb, ks + (t * 8u) * LDK + d_off + d * 8u, LDK, ulong2(0), true);
                simdgroup_multiply_accumulate(sf[t], qb, kb, sf[t]);
            }
        }

        if (SPLIT_D) {
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < KT; ++t) {
                s_red[local_h][sg_half][t][lane] = float2(sf[t].thread_elements()[0], sf[t].thread_elements()[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float tmax = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) {
            const float2 sum_t = SPLIT_D
                ? (s_red[local_h][0][t][lane] + s_red[local_h][1][t][lane])
                : float2(sf[t].thread_elements()[0], sf[t].thread_elements()[1]);
            const float raw_s[2] = { sum_t.x, sum_t.y };
            #pragma clang loop unroll(full)
            for (uint e = 0u; e < 2u; ++e) {
                const uint kp = j0 + t * 8u + fn + e;
                bool mask_ok = (kp <= qpos);
                if (!mask_ok && q_bidir >= 0 && kp >= p.old_kv_len && kp < p.old_kv_len + p.S) {
                    mask_ok = (bidir_ids[kp - p.old_kv_len] == q_bidir);
                }
                const bool win_ok = (p.sliding_window == 0u) ||
                    ((kp + p.sliding_window > qpos) && (qpos + p.sliding_window > kp));
                const float s = (row_ok && mask_ok && win_ok) ? (raw_s[e] * p.scale_log2) : -INFINITY;
                sf[t].thread_elements()[e] = s;
                tmax = max(tmax, s);
            }
        }
        tmax = max(tmax, simd_shuffle_xor(tmax, 1));
        tmax = max(tmax, simd_shuffle_xor(tmax, 8));
        const float nm = max(m, tmax);
        const bool valid_m = (nm > -1e30f);
        const float f = valid_m ? fast::exp2(m - nm) : 0.0f;
        float psum = 0.0f;
        simdgroup_matrix<bfloat, 8, 8> pb[KT];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) {
            #pragma clang loop unroll(full)
            for (uint e = 0u; e < 2u; ++e) {
                const float pv = valid_m ? fast::exp2(sf[t].thread_elements()[e] - nm) : 0.0f;
                pb[t].thread_elements()[e] = bfloat(pv);
                psum += pv;
            }
        }
        psum += simd_shuffle_xor(psum, 1);
        psum += simd_shuffle_xor(psum, 8);
        m = nm;
        l = l * f + psum;
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < DF; ++d) {
            of[d].thread_elements()[0] *= f;
            of[d].thread_elements()[1] *= f;
        }

        if (SPLIT_D && p.k_eq_v == 0u) {
            for (uint i = tid; i < TOTAL_V4; i += nt) {
                const uint r = i / V4_PER_ROW;
                const uint c4 = (i % V4_PER_ROW) * 4u;
                const uint jp = j0 + r;
                const bfloat4 vv4 = (jp < jend)
                    ? dmlx_prefill_load_kv4<HD, KV_IS_Q8>(v_slab, pv_slab, v_meta, pv_meta, hk, jp, c4, is_ring, p)
                    : bfloat4(bfloat(0.0f));
                *((threadgroup bfloat4 *)(ks + r * LDK + c4)) = vv4;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const threadgroup bfloat *v_stage = SPLIT_D ? ks : vs;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) {
            #pragma clang loop unroll(full)
            for (uint d = 0u; d < DF; ++d) {
                simdgroup_matrix<bfloat, 8, 8> vb;
                simdgroup_load(vb, v_stage + (t * 8u) * LDK + d_off + d * 8u, LDK);
                simdgroup_multiply_accumulate(of[d], pb[t], vb, of[d]);
            }
        }
        if (j0 + BK < jend) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_ok) {
        const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
        device OutT *orow = out + ((ulong)row * (ulong)p.n_heads + (ulong)h) * (ulong)HD + d_off + fn;
        if (HAS_GATE) {
            const ulong g_base = (ulong)row * (ulong)p.gate_row_stride
                               + (ulong)h * (ulong)p.gate_head_stride
                               + (ulong)p.gate_head_offset + d_off + fn;
            #pragma clang loop unroll(full)
            for (uint d = 0u; d < DF; ++d) {
                const float a0 = float(bfloat(of[d].thread_elements()[0] * inv));
                const float a1 = float(bfloat(of[d].thread_elements()[1] * inv));
                const float g0 = float(gate_in[g_base + d * 8u + 0u]);
                const float g1 = float(gate_in[g_base + d * 8u + 1u]);
                const float gs0 = float(bfloat(1.0f / (1.0f + exp(-g0))));
                const float gs1 = float(bfloat(1.0f / (1.0f + exp(-g1))));
                orow[d * 8u + 0u] = OutT(bfloat(a0 * gs0));
                orow[d * 8u + 1u] = OutT(bfloat(a1 * gs1));
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint d = 0u; d < DF; ++d) {
                orow[d * 8u + 0u] = OutT(of[d].thread_elements()[0] * inv);
                orow[d * 8u + 1u] = OutT(of[d].thread_elements()[1] * inv);
            }
        }
    }
}

#define INST_PREFILL_ATTN(NAME, HD, OUT_T, HAS_GATE, KV_Q8) \
    template [[host_name(#NAME)]] kernel void dmlx_prefill_causal_sdpa_mma_tpl<HD, OUT_T, HAS_GATE, KV_Q8>( \
        const device bfloat*, const device void*, const device void*, const device void*, const device void*, \
        const device bfloat*, device OUT_T*, constant DmlxPrefillAttnParams&, const device int*, \
        const device void*, const device void*, const device void*, const device void*, uint, uint, uint, uint2)

#if !defined(DMLX_PREFILL_ATTN_HD) || DMLX_PREFILL_ATTN_HD == 128
INST_PREFILL_ATTN(dmlx_prefill_attn_hd128_bf16,         128u, bfloat, false, false);
INST_PREFILL_ATTN(dmlx_prefill_attn_hd128_bf16_gate,    128u, bfloat, true,  false);
INST_PREFILL_ATTN(dmlx_prefill_attn_hd128_f16,          128u, half,   false, false);
INST_PREFILL_ATTN(dmlx_prefill_attn_hd128_f16_gate,     128u, half,   true,  false);
INST_PREFILL_ATTN(dmlx_prefill_attn_hd128_bf16_q8,      128u, bfloat, false, true);
INST_PREFILL_ATTN(dmlx_prefill_attn_hd128_bf16_gate_q8, 128u, bfloat, true,  true);
INST_PREFILL_ATTN(dmlx_prefill_attn_hd128_f16_q8,       128u, half,   false, true);
INST_PREFILL_ATTN(dmlx_prefill_attn_hd128_f16_gate_q8,  128u, half,   true,  true);
#endif
#if !defined(DMLX_PREFILL_ATTN_HD) || DMLX_PREFILL_ATTN_HD == 256
INST_PREFILL_ATTN(dmlx_prefill_attn_hd256_bf16,         256u, bfloat, false, false);
INST_PREFILL_ATTN(dmlx_prefill_attn_hd256_bf16_gate,    256u, bfloat, true,  false);
INST_PREFILL_ATTN(dmlx_prefill_attn_hd256_f16,          256u, half,   false, false);
INST_PREFILL_ATTN(dmlx_prefill_attn_hd256_f16_gate,     256u, half,   true,  false);
INST_PREFILL_ATTN(dmlx_prefill_attn_hd256_bf16_q8,      256u, bfloat, false, true);
INST_PREFILL_ATTN(dmlx_prefill_attn_hd256_bf16_gate_q8, 256u, bfloat, true,  true);
INST_PREFILL_ATTN(dmlx_prefill_attn_hd256_f16_q8,       256u, half,   false, true);
INST_PREFILL_ATTN(dmlx_prefill_attn_hd256_f16_gate_q8,  256u, half,   true,  true);
#endif
#if !defined(DMLX_PREFILL_ATTN_HD) || DMLX_PREFILL_ATTN_HD == 512
INST_PREFILL_ATTN(dmlx_prefill_attn_hd512_bf16,         512u, bfloat, false, false);
INST_PREFILL_ATTN(dmlx_prefill_attn_hd512_bf16_gate,    512u, bfloat, true,  false);
INST_PREFILL_ATTN(dmlx_prefill_attn_hd512_f16,          512u, half,   false, false);
INST_PREFILL_ATTN(dmlx_prefill_attn_hd512_f16_gate,     512u, half,   true,  false);
INST_PREFILL_ATTN(dmlx_prefill_attn_hd512_bf16_q8,      512u, bfloat, false, true);
INST_PREFILL_ATTN(dmlx_prefill_attn_hd512_bf16_gate_q8, 512u, bfloat, true,  true);
INST_PREFILL_ATTN(dmlx_prefill_attn_hd512_f16_q8,       512u, half,   false, true);
INST_PREFILL_ATTN(dmlx_prefill_attn_hd512_f16_gate_q8,  512u, half,   true,  true);
#endif
#undef INST_PREFILL_ATTN
