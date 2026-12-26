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
};

// Shared causal GQA FlashAttention MMA kernel (BQ=8, BK=16, FP32 MMA).
// 1 simdgroup per Q head; gqa_ratio simdgroups cooperate to load K/V tiles for 1 KV head.
// When KV_IS_Q8 == true, k_slab/v_slab are uchar Q8_GS32 payloads and pk_slab/pv_slab
// carry bfloat2 (scale, bias) metadata per 32-element group (0 MB staging buffer).
// Grid: (n_kv_heads, ceil(S / 8), 1), TG: (gqa_ratio * 32, 1, 1).
template <uint HD, typename OutT, bool HAS_GATE, bool KV_IS_Q8>
static inline void dmlx_prefill_causal_sdpa_mma_impl(
    const device bfloat *q_in,
    const device void   *k_slab_raw,
    const device void   *v_slab_raw,
    const device void   *pk_slab_raw,
    const device void   *pv_slab_raw,
    const device bfloat *gate_in,
    device OutT         *out,
    constant DmlxPrefillAttnParams &p,
    const device int    *bidir_ids,
    const device void   *k_meta_raw,
    const device void   *v_meta_raw,
    const device void   *pk_meta_raw,
    const device void   *pv_meta_raw,
    threadgroup bfloat  *ks,
    threadgroup bfloat  *vs,
    uint tid,
    uint sg,
    uint lane,
    uint2 tgid
) {
    constexpr uint BQ = 8u;
    constexpr uint BK = 16u;
    constexpr uint DF = HD / 8u;
    constexpr uint KT = BK / 8u;
    constexpr uint LDK = HD + 8u;
    constexpr uint TOTAL_V4 = BK * (HD / 4u);
    const uint sg_per_tg = min(p.gqa_ratio, 8u);
    const uint sg_groups = (p.gqa_ratio + 7u) / 8u;
    const uint nt = sg_per_tg * 32u;

    const uint hk = tgid.x / sg_groups;
    const uint grp = tgid.x % sg_groups;
    const uint row0 = tgid.y * BQ;
    if (row0 >= p.S || hk >= p.n_kv_heads) return;

    const uint h = hk * p.gqa_ratio + grp * sg_per_tg + sg;
    const bool head_ok = (h < (hk + 1u) * p.gqa_ratio) && (h < p.n_heads);
    const uint h_clamped = min(h, p.n_heads - 1u);
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    const uint row = row0 + fm;
    const bool row_ok = (row < p.S) && head_ok;
    const uint r_clamped = min(row, p.S - 1u);
    const uint qpos = p.old_kv_len + row;

    const device bfloat *qrow = q_in + ((ulong)r_clamped * (ulong)p.n_heads + (ulong)h_clamped) * (ulong)HD + fn;
    bfloat2 q_reg[DF];
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < DF; ++d) {
        q_reg[d] = row_ok ? *((const device bfloat2 *)(qrow + d * 8u)) : bfloat2(bfloat(0.0f));
    }
    simdgroup_matrix<float, 8, 8> of[DF];
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < DF; ++d) {
        of[d] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m = -INFINITY;
    float l = 0.0f;

    const device bfloat *k_base = (const device bfloat *)k_slab_raw + (ulong)hk * (ulong)p.kv_cap * (ulong)HD;
    const device bfloat *v_base = (const device bfloat *)v_slab_raw + (ulong)hk * (ulong)p.kv_cap * (ulong)HD;
    const device bfloat *pk_base = (const device bfloat *)pk_slab_raw + (ulong)hk * (ulong)p.prefix_cap * (ulong)HD;
    const device bfloat *pv_base = (const device bfloat *)pv_slab_raw + (ulong)hk * (ulong)p.prefix_cap * (ulong)HD;
    const device uchar *kq_base = (const device uchar *)k_slab_raw + (ulong)hk * (ulong)p.kv_cap * (ulong)HD;
    const device uchar *vq_base = (const device uchar *)v_slab_raw + (ulong)hk * (ulong)p.kv_cap * (ulong)HD;
    const device uchar *pkq_base = (const device uchar *)pk_slab_raw + (ulong)hk * (ulong)p.prefix_cap * (ulong)HD;
    const device uchar *pvq_base = (const device uchar *)pv_slab_raw + (ulong)hk * (ulong)p.prefix_cap * (ulong)HD;
    const device bfloat2 *km_base = (const device bfloat2 *)k_meta_raw + (ulong)hk * (ulong)p.kv_cap * (ulong)(HD >> 5u);
    const device bfloat2 *vm_base = (const device bfloat2 *)v_meta_raw + (ulong)hk * (ulong)p.kv_cap * (ulong)(HD >> 5u);
    const device bfloat2 *pkm_base = (const device bfloat2 *)pk_meta_raw + (ulong)hk * (ulong)p.prefix_cap * (ulong)(HD >> 5u);
    const device bfloat2 *pvm_base = (const device bfloat2 *)pv_meta_raw + (ulong)hk * (ulong)p.prefix_cap * (ulong)(HD >> 5u);

    const uint first_qpos = p.old_kv_len + row0;
    const uint last_row = min(row0 + BQ, p.S) - 1u;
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
            const uint r = i / (HD / 4u);
            const uint c4 = (i % (HD / 4u)) * 4u;
            const uint jp = j0 + r;
            bfloat4 kv4 = bfloat4(bfloat(0.0f));
            bfloat4 vv4 = bfloat4(bfloat(0.0f));
            if (jp < jend) {
                if (KV_IS_Q8) {
                    const bool in_pfx = (jp < p.prefix_len);
                    const device uchar *kb_q = in_pfx ? pkq_base : kq_base;
                    const device uchar *vb_q = in_pfx ? pvq_base : vq_base;
                    const device bfloat2 *kmb = in_pfx ? pkm_base : km_base;
                    const device bfloat2 *vmb = in_pfx ? pvm_base : vm_base;
                    const uint slot = is_ring ? (jp % p.kv_cap) : (in_pfx ? jp : (jp - p.prefix_len));
                    const ulong el_off = (ulong)slot * (ulong)HD + c4;
                    const ulong sb_off = (ulong)slot * (ulong)(HD >> 5u) + (c4 >> 5u);
                    const uchar4 kq = *((const device uchar4 *)(kb_q + el_off));
                    const uchar4 vq = *((const device uchar4 *)(vb_q + el_off));
                    const bfloat2 ksb = kmb[sb_off];
                    const bfloat2 vsb = vmb[sb_off];
                    const float ks_s = float(ksb.x), ks_b = float(ksb.y);
                    const float vs_s = float(vsb.x), vs_b = float(vsb.y);
                    kv4 = bfloat4(
                        bfloat(float(kq[0]) * ks_s + ks_b),
                        bfloat(float(kq[1]) * ks_s + ks_b),
                        bfloat(float(kq[2]) * ks_s + ks_b),
                        bfloat(float(kq[3]) * ks_s + ks_b));
                    vv4 = bfloat4(
                        bfloat(float(vq[0]) * vs_s + vs_b),
                        bfloat(float(vq[1]) * vs_s + vs_b),
                        bfloat(float(vq[2]) * vs_s + vs_b),
                        bfloat(float(vq[3]) * vs_s + vs_b));
                } else {
                    const bool in_pfx = (jp < p.prefix_len);
                    const device bfloat *kb = in_pfx ? pk_base : k_base;
                    const device bfloat *vb = in_pfx ? pv_base : v_base;
                    const uint slot = is_ring ? (jp % p.kv_cap) : (in_pfx ? jp : (jp - p.prefix_len));
                    const ulong koff = (ulong)slot * (ulong)HD + c4;
                    kv4 = *((const device bfloat4 *)(kb + koff));
                    vv4 = *((const device bfloat4 *)(vb + koff));
                }
            }
            *((threadgroup bfloat4 *)(ks + r * LDK + c4)) = kv4;
            *((threadgroup bfloat4 *)(vs + r * LDK + c4)) = vv4;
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
                const uint krow = t * 8u + fn;
                const uint kcol = d * 8u + fm;
                kb.thread_elements()[0] = ks[(krow + 0u) * LDK + kcol];
                kb.thread_elements()[1] = ks[(krow + 1u) * LDK + kcol];
                simdgroup_multiply_accumulate(sf[t], qb, kb, sf[t]);
            }
        }

        float tmax = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) {
            #pragma clang loop unroll(full)
            for (uint e = 0u; e < 2u; ++e) {
                const uint kp = j0 + t * 8u + fn + e;
                bool mask_ok = (kp <= qpos);
                if (!mask_ok && q_bidir >= 0 && kp >= p.old_kv_len && kp < p.old_kv_len + p.S) {
                    mask_ok = (bidir_ids[kp - p.old_kv_len] == q_bidir);
                }
                const bool win_ok = (p.sliding_window == 0u) ||
                    ((kp + p.sliding_window > qpos) && (qpos + p.sliding_window > kp));
                const float s = (row_ok && mask_ok && win_ok)
                    ? (sf[t].thread_elements()[e] * p.scale_log2)
                    : -INFINITY;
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
        simdgroup_matrix<float, 8, 8> pf[KT];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) {
            #pragma clang loop unroll(full)
            for (uint e = 0u; e < 2u; ++e) {
                const float pv = valid_m ? fast::exp2(sf[t].thread_elements()[e] - nm) : 0.0f;
                pf[t].thread_elements()[e] = pv;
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
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) {
            #pragma clang loop unroll(full)
            for (uint d = 0u; d < DF; ++d) {
                simdgroup_matrix<float, 8, 8> vf;
                const bfloat2 vv = *((const threadgroup bfloat2 *)(vs + (t * 8u + fm) * LDK + d * 8u + fn));
                vf.thread_elements()[0] = float(vv[0]);
                vf.thread_elements()[1] = float(vv[1]);
                simdgroup_multiply_accumulate(of[d], pf[t], vf, of[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_ok) {
        const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
        device OutT *orow = out + ((ulong)row * (ulong)p.n_heads + (ulong)h) * (ulong)HD + fn;
        if (HAS_GATE) {
            const ulong g_base = (ulong)row * (ulong)p.gate_row_stride
                               + (ulong)h * (ulong)p.gate_head_stride
                               + (ulong)p.gate_head_offset + fn;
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

// Split-head causal GQA FlashAttention MMA kernel for HD=512.
// Uses 2 simdgroups per Q head (each holds DF_HALF=32 accumulators, zero spill)
// and reuses one shared kv_s[16 * 520] buffer across K and V phases (20.25 KB TG total).
template <typename OutT, bool HAS_GATE, bool KV_IS_Q8>
static inline void dmlx_prefill_causal_sdpa_mma_hd512_impl(
    const device bfloat *q_in,
    const device void   *k_slab_raw,
    const device void   *v_slab_raw,
    const device void   *pk_slab_raw,
    const device void   *pv_slab_raw,
    const device bfloat *gate_in,
    device OutT         *out,
    constant DmlxPrefillAttnParams &p,
    const device int    *bidir_ids,
    const device void   *k_meta_raw,
    const device void   *v_meta_raw,
    const device void   *pk_meta_raw,
    const device void   *pv_meta_raw,
    threadgroup bfloat  *kv_s,
    threadgroup float2  s_red[4][2][2][32],
    uint tid,
    uint sg,
    uint lane,
    uint2 tgid
) {
    constexpr uint HD = 512u;
    constexpr uint BQ = 8u;
    constexpr uint BK = 16u;
    constexpr uint DF_HALF = 32u;
    constexpr uint KT = BK / 8u;
    constexpr uint LDK = HD + 8u;
    constexpr uint TOTAL_V4 = BK * (HD / 4u);

    const uint heads_per_tg = min(p.gqa_ratio, 4u);
    const uint head_groups = (p.gqa_ratio + 3u) / 4u;
    const uint nt = heads_per_tg * 2u * 32u;

    const uint hk = tgid.x / head_groups;
    const uint grp = tgid.x % head_groups;
    const uint row0 = tgid.y * BQ;
    if (row0 >= p.S || hk >= p.n_kv_heads) return;

    const uint local_h = sg >> 1u;
    const uint sg_half = sg & 1u;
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
    bfloat2 q_reg[DF_HALF];
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < DF_HALF; ++d) {
        q_reg[d] = row_ok ? *((const device bfloat2 *)(qrow + d * 8u)) : bfloat2(bfloat(0.0f));
    }
    simdgroup_matrix<float, 8, 8> of[DF_HALF];
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < DF_HALF; ++d) {
        of[d] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m = -INFINITY;
    float l = 0.0f;

    const device bfloat *k_base = (const device bfloat *)k_slab_raw + (ulong)hk * (ulong)p.kv_cap * (ulong)HD;
    const device bfloat *v_base = (const device bfloat *)v_slab_raw + (ulong)hk * (ulong)p.kv_cap * (ulong)HD;
    const device bfloat *pk_base = (const device bfloat *)pk_slab_raw + (ulong)hk * (ulong)p.prefix_cap * (ulong)HD;
    const device bfloat *pv_base = (const device bfloat *)pv_slab_raw + (ulong)hk * (ulong)p.prefix_cap * (ulong)HD;
    const device uchar *kq_base = (const device uchar *)k_slab_raw + (ulong)hk * (ulong)p.kv_cap * (ulong)HD;
    const device uchar *vq_base = (const device uchar *)v_slab_raw + (ulong)hk * (ulong)p.kv_cap * (ulong)HD;
    const device uchar *pkq_base = (const device uchar *)pk_slab_raw + (ulong)hk * (ulong)p.prefix_cap * (ulong)HD;
    const device uchar *pvq_base = (const device uchar *)pv_slab_raw + (ulong)hk * (ulong)p.prefix_cap * (ulong)HD;
    const device bfloat2 *km_base = (const device bfloat2 *)k_meta_raw + (ulong)hk * (ulong)p.kv_cap * (ulong)(HD >> 5u);
    const device bfloat2 *vm_base = (const device bfloat2 *)v_meta_raw + (ulong)hk * (ulong)p.kv_cap * (ulong)(HD >> 5u);
    const device bfloat2 *pkm_base = (const device bfloat2 *)pk_meta_raw + (ulong)hk * (ulong)p.prefix_cap * (ulong)(HD >> 5u);
    const device bfloat2 *pvm_base = (const device bfloat2 *)pv_meta_raw + (ulong)hk * (ulong)p.prefix_cap * (ulong)(HD >> 5u);

    const uint first_qpos = p.old_kv_len + row0;
    const uint last_row = min(row0 + BQ, p.S) - 1u;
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
            const uint r = i >> 7u;
            const uint c4 = (i & 127u) << 2u;
            const uint jp = j0 + r;
            bfloat4 kv4 = bfloat4(bfloat(0.0f));
            if (jp < jend) {
                if (KV_IS_Q8) {
                    const bool in_pfx = (jp < p.prefix_len);
                    const device uchar *kb_q = in_pfx ? pkq_base : kq_base;
                    const device bfloat2 *kmb = in_pfx ? pkm_base : km_base;
                    const uint slot = is_ring ? (jp % p.kv_cap) : (in_pfx ? jp : (jp - p.prefix_len));
                    const ulong el_off = (ulong)slot * (ulong)HD + c4;
                    const ulong sb_off = (ulong)slot * (ulong)(HD >> 5u) + (c4 >> 5u);
                    const uchar4 kq = *((const device uchar4 *)(kb_q + el_off));
                    const bfloat2 ksb = kmb[sb_off];
                    const float ks_s = float(ksb.x), ks_b = float(ksb.y);
                    kv4 = bfloat4(
                        bfloat(float(kq[0]) * ks_s + ks_b),
                        bfloat(float(kq[1]) * ks_s + ks_b),
                        bfloat(float(kq[2]) * ks_s + ks_b),
                        bfloat(float(kq[3]) * ks_s + ks_b));
                } else {
                    const bool in_pfx = (jp < p.prefix_len);
                    const device bfloat *kb = in_pfx ? pk_base : k_base;
                    const uint slot = is_ring ? (jp % p.kv_cap) : (in_pfx ? jp : (jp - p.prefix_len));
                    kv4 = *((const device bfloat4 *)(kb + (ulong)slot * (ulong)HD + c4));
                }
            }
            *((threadgroup bfloat4 *)(kv_s + r * LDK + c4)) = kv4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> sf[KT];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) sf[t] = simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma clang loop unroll(full)
        for (uint d = 0u; d < DF_HALF; ++d) {
            simdgroup_matrix<bfloat, 8, 8> qb;
            qb.thread_elements()[0] = q_reg[d][0];
            qb.thread_elements()[1] = q_reg[d][1];
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < KT; ++t) {
                simdgroup_matrix<bfloat, 8, 8> kb;
                const uint krow = t * 8u + fn;
                const uint kcol = d_off + d * 8u + fm;
                kb.thread_elements()[0] = kv_s[(krow + 0u) * LDK + kcol];
                kb.thread_elements()[1] = kv_s[(krow + 1u) * LDK + kcol];
                simdgroup_multiply_accumulate(sf[t], qb, kb, sf[t]);
            }
        }

        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) {
            s_red[local_h][sg_half][t][lane] = float2(sf[t].thread_elements()[0], sf[t].thread_elements()[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tmax = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) {
            const float2 sum_t = s_red[local_h][0][t][lane] + s_red[local_h][1][t][lane];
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
        simdgroup_matrix<float, 8, 8> pf[KT];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) {
            #pragma clang loop unroll(full)
            for (uint e = 0u; e < 2u; ++e) {
                const float pv = valid_m ? fast::exp2(sf[t].thread_elements()[e] - nm) : 0.0f;
                pf[t].thread_elements()[e] = pv;
                psum += pv;
            }
        }
        psum += simd_shuffle_xor(psum, 1);
        psum += simd_shuffle_xor(psum, 8);
        m = nm;
        l = l * f + psum;
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < DF_HALF; ++d) {
            of[d].thread_elements()[0] *= f;
            of[d].thread_elements()[1] *= f;
        }

        for (uint i = tid; i < TOTAL_V4; i += nt) {
            const uint r = i >> 7u;
            const uint c4 = (i & 127u) << 2u;
            const uint jp = j0 + r;
            bfloat4 vv4 = bfloat4(bfloat(0.0f));
            if (jp < jend) {
                if (KV_IS_Q8) {
                    const bool in_pfx = (jp < p.prefix_len);
                    const device uchar *vb_q = in_pfx ? pvq_base : vq_base;
                    const device bfloat2 *vmb = in_pfx ? pvm_base : vm_base;
                    const uint slot = is_ring ? (jp % p.kv_cap) : (in_pfx ? jp : (jp - p.prefix_len));
                    const ulong el_off = (ulong)slot * (ulong)HD + c4;
                    const ulong sb_off = (ulong)slot * (ulong)(HD >> 5u) + (c4 >> 5u);
                    const uchar4 vq = *((const device uchar4 *)(vb_q + el_off));
                    const bfloat2 vsb = vmb[sb_off];
                    const float vs_s = float(vsb.x), vs_b = float(vsb.y);
                    vv4 = bfloat4(
                        bfloat(float(vq[0]) * vs_s + vs_b),
                        bfloat(float(vq[1]) * vs_s + vs_b),
                        bfloat(float(vq[2]) * vs_s + vs_b),
                        bfloat(float(vq[3]) * vs_s + vs_b));
                } else {
                    const bool in_pfx = (jp < p.prefix_len);
                    const device bfloat *vb = in_pfx ? pv_base : v_base;
                    const uint slot = is_ring ? (jp % p.kv_cap) : (in_pfx ? jp : (jp - p.prefix_len));
                    vv4 = *((const device bfloat4 *)(vb + (ulong)slot * (ulong)HD + c4));
                }
            }
            *((threadgroup bfloat4 *)(kv_s + r * LDK + c4)) = vv4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) {
            #pragma clang loop unroll(full)
            for (uint d = 0u; d < DF_HALF; ++d) {
                simdgroup_matrix<float, 8, 8> vf;
                const bfloat2 vv = *((const threadgroup bfloat2 *)(kv_s + (t * 8u + fm) * LDK + d_off + d * 8u + fn));
                vf.thread_elements()[0] = float(vv[0]);
                vf.thread_elements()[1] = float(vv[1]);
                simdgroup_multiply_accumulate(of[d], pf[t], vf, of[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_ok) {
        const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
        device OutT *orow = out + ((ulong)row * (ulong)p.n_heads + (ulong)h) * (ulong)HD + d_off + fn;
        if (HAS_GATE) {
            const ulong g_base = (ulong)row * (ulong)p.gate_row_stride
                               + (ulong)h * (ulong)p.gate_head_stride
                               + (ulong)p.gate_head_offset + d_off + fn;
            #pragma clang loop unroll(full)
            for (uint d = 0u; d < DF_HALF; ++d) {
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
            for (uint d = 0u; d < DF_HALF; ++d) {
                orow[d * 8u + 0u] = OutT(of[d].thread_elements()[0] * inv);
                orow[d * 8u + 1u] = OutT(of[d].thread_elements()[1] * inv);
            }
        }
    }
}

#define DEFINE_PREFILL_ATTN_KERNEL(NAME, HD, OUT_T, HAS_GATE, KV_Q8)                 \
kernel void NAME(                                                                    \
    const device bfloat *q_in     [[buffer(0)]],                                     \
    const device void   *k_slab   [[buffer(1)]],                                     \
    const device void   *v_slab   [[buffer(2)]],                                     \
    const device void   *pk_slab  [[buffer(3)]],                                     \
    const device void   *pv_slab  [[buffer(4)]],                                     \
    const device bfloat *gate_in  [[buffer(5)]],                                     \
    device OUT_T        *out      [[buffer(6)]],                                     \
    constant DmlxPrefillAttnParams &p [[buffer(7)]],                                 \
    const device int    *bidir_ids [[buffer(8)]],                                    \
    const device void   *k_meta   [[buffer(9)]],                                     \
    const device void   *v_meta   [[buffer(10)]],                                    \
    const device void   *pk_meta  [[buffer(11)]],                                    \
    const device void   *pv_meta  [[buffer(12)]],                                    \
    uint tid  [[thread_index_in_threadgroup]],                                       \
    uint sg   [[simdgroup_index_in_threadgroup]],                                    \
    uint lane [[thread_index_in_simdgroup]],                                         \
    uint2 tgid [[threadgroup_position_in_grid]]                                      \
) {                                                                                  \
    threadgroup bfloat ks[16u * (HD + 8u)];                                          \
    threadgroup bfloat vs[16u * (HD + 8u)];                                          \
    dmlx_prefill_causal_sdpa_mma_impl<HD, OUT_T, HAS_GATE, KV_Q8>(                   \
        q_in, k_slab, v_slab, pk_slab, pv_slab, gate_in, out, p, bidir_ids,          \
        k_meta, v_meta, pk_meta, pv_meta, ks, vs, tid, sg, lane, tgid);              \
}

#define DEFINE_PREFILL_ATTN_HD512_KERNEL(NAME, OUT_T, HAS_GATE, KV_Q8)               \
kernel void NAME(                                                                    \
    const device bfloat *q_in     [[buffer(0)]],                                     \
    const device void   *k_slab   [[buffer(1)]],                                     \
    const device void   *v_slab   [[buffer(2)]],                                     \
    const device void   *pk_slab  [[buffer(3)]],                                     \
    const device void   *pv_slab  [[buffer(4)]],                                     \
    const device bfloat *gate_in  [[buffer(5)]],                                     \
    device OUT_T        *out      [[buffer(6)]],                                     \
    constant DmlxPrefillAttnParams &p [[buffer(7)]],                                 \
    const device int    *bidir_ids [[buffer(8)]],                                    \
    const device void   *k_meta   [[buffer(9)]],                                     \
    const device void   *v_meta   [[buffer(10)]],                                    \
    const device void   *pk_meta  [[buffer(11)]],                                    \
    const device void   *pv_meta  [[buffer(12)]],                                    \
    uint tid  [[thread_index_in_threadgroup]],                                       \
    uint sg   [[simdgroup_index_in_threadgroup]],                                    \
    uint lane [[thread_index_in_simdgroup]],                                         \
    uint2 tgid [[threadgroup_position_in_grid]]                                      \
) {                                                                                  \
    threadgroup bfloat kv_s[16u * 520u];                                             \
    threadgroup float2 s_red[4][2][2][32];                                           \
    dmlx_prefill_causal_sdpa_mma_hd512_impl<OUT_T, HAS_GATE, KV_Q8>(                 \
        q_in, k_slab, v_slab, pk_slab, pv_slab, gate_in, out, p, bidir_ids,          \
        k_meta, v_meta, pk_meta, pv_meta, kv_s, s_red, tid, sg, lane, tgid);         \
}

DEFINE_PREFILL_ATTN_KERNEL(dmlx_prefill_attn_hd128_bf16,         128u, bfloat, false, false)
DEFINE_PREFILL_ATTN_KERNEL(dmlx_prefill_attn_hd128_bf16_gate,    128u, bfloat, true,  false)
DEFINE_PREFILL_ATTN_KERNEL(dmlx_prefill_attn_hd128_f16,          128u, half,   false, false)
DEFINE_PREFILL_ATTN_KERNEL(dmlx_prefill_attn_hd128_f16_gate,     128u, half,   true,  false)
DEFINE_PREFILL_ATTN_KERNEL(dmlx_prefill_attn_hd256_bf16,         256u, bfloat, false, false)
DEFINE_PREFILL_ATTN_KERNEL(dmlx_prefill_attn_hd256_bf16_gate,    256u, bfloat, true,  false)
DEFINE_PREFILL_ATTN_KERNEL(dmlx_prefill_attn_hd256_f16,          256u, half,   false, false)
DEFINE_PREFILL_ATTN_KERNEL(dmlx_prefill_attn_hd256_f16_gate,     256u, half,   true,  false)
DEFINE_PREFILL_ATTN_HD512_KERNEL(dmlx_prefill_attn_hd512_bf16,      bfloat, false, false)
DEFINE_PREFILL_ATTN_HD512_KERNEL(dmlx_prefill_attn_hd512_bf16_gate, bfloat, true,  false)
DEFINE_PREFILL_ATTN_HD512_KERNEL(dmlx_prefill_attn_hd512_f16,       half,   false, false)
DEFINE_PREFILL_ATTN_HD512_KERNEL(dmlx_prefill_attn_hd512_f16_gate,  half,   true,  false)

DEFINE_PREFILL_ATTN_KERNEL(dmlx_prefill_attn_hd128_bf16_q8,      128u, bfloat, false, true)
DEFINE_PREFILL_ATTN_KERNEL(dmlx_prefill_attn_hd128_bf16_gate_q8, 128u, bfloat, true,  true)
DEFINE_PREFILL_ATTN_KERNEL(dmlx_prefill_attn_hd128_f16_q8,       128u, half,   false, true)
DEFINE_PREFILL_ATTN_KERNEL(dmlx_prefill_attn_hd128_f16_gate_q8,  128u, half,   true,  true)
DEFINE_PREFILL_ATTN_KERNEL(dmlx_prefill_attn_hd256_bf16_q8,      256u, bfloat, false, true)
DEFINE_PREFILL_ATTN_KERNEL(dmlx_prefill_attn_hd256_bf16_gate_q8, 256u, bfloat, true,  true)
DEFINE_PREFILL_ATTN_KERNEL(dmlx_prefill_attn_hd256_f16_q8,       256u, half,   false, true)
DEFINE_PREFILL_ATTN_KERNEL(dmlx_prefill_attn_hd256_f16_gate_q8,  256u, half,   true,  true)
DEFINE_PREFILL_ATTN_HD512_KERNEL(dmlx_prefill_attn_hd512_bf16_q8,      bfloat, false, true)
DEFINE_PREFILL_ATTN_HD512_KERNEL(dmlx_prefill_attn_hd512_bf16_gate_q8, bfloat, true,  true)
DEFINE_PREFILL_ATTN_HD512_KERNEL(dmlx_prefill_attn_hd512_f16_q8,       half,   false, true)
DEFINE_PREFILL_ATTN_HD512_KERNEL(dmlx_prefill_attn_hd512_f16_gate_q8,  half,   true,  true)
