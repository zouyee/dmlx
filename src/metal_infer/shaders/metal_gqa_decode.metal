struct DmlxGqaDecodeParams {
    uint kv_len;
    uint kv_cap;
    uint n_splits;
    uint gqa_group;
    float scale_log2;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// Unified FlashDecoding Split-K core for BF16 and Hadamard+INT8 KV (HD in {128, 256}).
// Each simdgroup owns one Q head and cooperatively stages 1 KV row/barrier, cutting KV DRAM bandwidth by gqa_group.
template <uint HD, bool IS_Q8, typename StageT>
static inline void dmlx_gqa_decode_split_impl(
    const device bfloat* q_in,
    const device void* k_raw,
    const device half* k_sc,
    const device void* v_raw,
    const device half* v_sc,
    device float4* split_out,
    device float2* split_ml,
    device bfloat* attn_out,
    constant DmlxGqaDecodeParams& prm,
    threadgroup StageT ks[8][HD >> 2u],
    threadgroup StageT vs[8][HD >> 2u],
    uint tid,
    uint kh,
    uint sp
) {
    constexpr uint V4 = HD >> 7u;       // 1 for hd=128, 2 for hd=256
    constexpr uint STRIDE4 = HD >> 2u;  // 32 for hd=128, 64 for hd=256
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint G = prm.gqa_group;
    const uint qh = kh * G + sg;
    const uint kv_len = prm.kv_len;
    const uint kv_cap = prm.kv_cap;
    const uint n_splits = prm.n_splits;

    const uint chunk = (kv_len + n_splits - 1u) / n_splits;
    const uint t_start = sp * chunk;
    const uint t_end = min(kv_len, t_start + chunk);

    const device bfloat4* q4 = (const device bfloat4*)(q_in + qh * HD);
    float4 qv[V4], acc[V4];
    #pragma unroll
    for (uint v = 0u; v < V4; ++v) {
        qv[v] = float4(q4[lane + v * 32u]) * prm.scale_log2;
        acc[v] = float4(0.0f);
    }

    const device bfloat4* kb_head = (const device bfloat4*)((const device bfloat*)k_raw + (size_t)kh * (size_t)kv_cap * HD);
    const device bfloat4* vb_head = (const device bfloat4*)((const device bfloat*)v_raw + (size_t)kh * (size_t)kv_cap * HD);
    const device char4* kq_head = (const device char4*)((const device char*)k_raw + (size_t)kh * (size_t)kv_cap * HD);
    const device char4* vq_head = (const device char4*)((const device char*)v_raw + (size_t)kh * (size_t)kv_cap * HD);
    const device half* k_sc_h = IS_Q8 ? (k_sc + (size_t)kh * (size_t)kv_cap) : nullptr;
    const device half* v_sc_h = IS_Q8 ? (v_sc + (size_t)kh * (size_t)kv_cap) : nullptr;

    float m = -1e38f;
    float l = 0.0f;

    for (uint t0 = t_start; t0 < t_end; t0 += G) {
        const uint t = t0 + sg;
        if (t < t_end) {
            const size_t off = (size_t)t * STRIDE4 + lane;
            const float ksv = IS_Q8 ? float(k_sc_h[t]) : 1.0f;
            const float vsv = IS_Q8 ? float(v_sc_h[t]) : 1.0f;
            #pragma unroll
            for (uint v = 0u; v < V4; ++v) {
                const uint idx = lane + v * 32u;
                const float4 kf = IS_Q8 ? (float4(kq_head[off + v * 32u]) * ksv) : float4(kb_head[off + v * 32u]);
                const float4 vf = IS_Q8 ? (float4(vq_head[off + v * 32u]) * vsv) : float4(vb_head[off + v * 32u]);
                ks[sg][idx] = StageT(kf);
                vs[sg][idx] = StageT(vf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_valid = min(G, t_end - t0);
        for (uint j = 0u; j < n_valid; ++j) {
            float dp = 0.0f;
            #pragma unroll
            for (uint v = 0u; v < V4; ++v) dp += dot(qv[v], float4(ks[j][lane + v * 32u]));
            const float score = simd_sum(dp);
            const float m_new = max(m, score);
            const float alpha = metal::fast::exp2(m - m_new);
            const float p = metal::fast::exp2(score - m_new);
            l = l * alpha + p;
            #pragma unroll
            for (uint v = 0u; v < V4; ++v) acc[v] = fma(float4(p), float4(vs[j][lane + v * 32u]), acc[v] * alpha);
            m = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!IS_Q8 && n_splits == 1u) {
        device bfloat4* o4 = (device bfloat4*)(attn_out + qh * HD);
        const float inv_l = 1.0f / l;
        #pragma unroll
        for (uint v = 0u; v < V4; ++v) o4[lane + v * 32u] = bfloat4(acc[v] * inv_l);
    } else {
        const uint out_idx = qh * n_splits + sp;
        #pragma unroll
        for (uint v = 0u; v < V4; ++v) split_out[out_idx * STRIDE4 + lane + v * 32u] = acc[v];
        if (lane == 0u) split_ml[out_idx] = float2(m, l);
    }
}

template <uint HD>
kernel void dmlx_gqa_decode_bf16_split_tpl(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* k_slab [[buffer(1)]],
    const device bfloat* v_slab [[buffer(2)]],
    device float4* split_out [[buffer(3)]],
    device float2* split_ml [[buffer(4)]],
    device bfloat* attn_out [[buffer(5)]],
    constant DmlxGqaDecodeParams& prm [[buffer(6)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    if (HD == 128u) {
        threadgroup float4 ks[8][HD >> 2u], vs[8][HD >> 2u];
        dmlx_gqa_decode_split_impl<HD, false, float4>(q_in, k_slab, nullptr, v_slab, nullptr, split_out, split_ml, attn_out, prm, ks, vs, tid3.x, tgid.x, tgid.y);
    } else {
        threadgroup half4 ks[8][HD >> 2u], vs[8][HD >> 2u];
        dmlx_gqa_decode_split_impl<HD, false, half4>(q_in, k_slab, nullptr, v_slab, nullptr, split_out, split_ml, attn_out, prm, ks, vs, tid3.x, tgid.x, tgid.y);
    }
}

kernel void dmlx_gqa_decode_q8_split_hd128(
    const device bfloat* q_in [[buffer(0)]],
    const device char* k_q8 [[buffer(1)]],
    const device half* k_sc [[buffer(2)]],
    const device char* v_q8 [[buffer(3)]],
    const device half* v_sc [[buffer(4)]],
    device float4* split_out [[buffer(5)]],
    device float2* split_ml [[buffer(6)]],
    constant DmlxGqaDecodeParams& prm [[buffer(7)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    threadgroup float4 ks[8][32], vs[8][32];
    dmlx_gqa_decode_split_impl<128u, true, float4>(q_in, k_q8, k_sc, v_q8, v_sc, split_out, split_ml, nullptr, prm, ks, vs, tid3.x, tgid.x, tgid.y);
}

template <uint HD, bool IS_Q8>
kernel void dmlx_gqa_decode_combine_tpl(
    const device float4* split_out [[buffer(0)]],
    const device float2* split_ml [[buffer(1)]],
    device bfloat* attn_out [[buffer(2)]],
    constant uint& n_splits [[buffer(3)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    constexpr uint V4 = HD >> 7u;
    constexpr uint STRIDE4 = HD >> 2u;
    const uint tid = tid3.x;
    const uint qh = tgid.x;
    const uint base = qh * n_splits;

    threadgroup float out_buf[IS_Q8 ? HD : 1u];
    if (!IS_Q8 || tid < 32u) {
        float gm = -1e38f;
        for (uint s = 0u; s < n_splits; ++s) {
            const float2 ml = split_ml[base + s];
            if (ml.y > 0.0f) gm = max(gm, ml.x);
        }
        float gl = 0.0f;
        float4 gacc[V4];
        #pragma unroll
        for (uint v = 0u; v < V4; ++v) gacc[v] = float4(0.0f);
        for (uint s = 0u; s < n_splits; ++s) {
            const float2 ml = split_ml[base + s];
            if (ml.y > 0.0f) {
                const float w = metal::fast::exp2(ml.x - gm);
                gl += ml.y * w;
                #pragma unroll
                for (uint v = 0u; v < V4; ++v) gacc[v] = fma(split_out[(base + s) * STRIDE4 + tid + v * 32u], float4(w), gacc[v]);
            }
        }
        const float inv_l = 1.0f / gl;
        if (IS_Q8) {
            const float4 o = gacc[0] * inv_l;
            out_buf[tid * 4u + 0u] = o.x; out_buf[tid * 4u + 1u] = o.y;
            out_buf[tid * 4u + 2u] = o.z; out_buf[tid * 4u + 3u] = o.w;
        } else {
            device bfloat4* o4 = (device bfloat4*)(attn_out + qh * HD);
            #pragma unroll
            for (uint v = 0u; v < V4; ++v) o4[tid + v * 32u] = bfloat4(gacc[v] * inv_l);
        }
    }
    if (IS_Q8) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dmlx_wht128_tg(out_buf, tid);
        attn_out[qh * HD + tid] = bfloat(out_buf[tid]);
    }
}

template [[host_name("dmlx_gqa_decode_bf16_split_hd128")]]
kernel void dmlx_gqa_decode_bf16_split_tpl<128u>(const device bfloat*, const device bfloat*, const device bfloat*, device float4*, device float2*, device bfloat*, constant DmlxGqaDecodeParams&, uint3, uint3);
template [[host_name("dmlx_gqa_decode_bf16_split_hd256")]]
kernel void dmlx_gqa_decode_bf16_split_tpl<256u>(const device bfloat*, const device bfloat*, const device bfloat*, device float4*, device float2*, device bfloat*, constant DmlxGqaDecodeParams&, uint3, uint3);

template [[host_name("dmlx_gqa_decode_bf16_combine_hd128")]]
kernel void dmlx_gqa_decode_combine_tpl<128u, false>(const device float4*, const device float2*, device bfloat*, constant uint&, uint3, uint3);
template [[host_name("dmlx_gqa_decode_q8_combine_hd128")]]
kernel void dmlx_gqa_decode_combine_tpl<128u, true>(const device float4*, const device float2*, device bfloat*, constant uint&, uint3, uint3);
template [[host_name("dmlx_gqa_decode_bf16_combine_hd256")]]
kernel void dmlx_gqa_decode_combine_tpl<256u, false>(const device float4*, const device float2*, device bfloat*, constant uint&, uint3, uint3);
