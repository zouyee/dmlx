// Preamble (metal_stdlib, dmlx_kv_row, dmlx_sigmoid, dmlx_tg_sum, MMA coords)
// is prepended by dmlx_compile_library() from metal_kernels_common.h.

// ---------------------------------------------------------------------------
// 1. HyperConnection RMSNorm / Combine
// ---------------------------------------------------------------------------
kernel void q4_hc_combine_rmsnorm(
    const device bfloat* h [[buffer(0)]],
    const device bfloat* branch [[buffer(1)]],
    const device bfloat* inj [[buffer(2)]],
    const device bfloat* w [[buffer(3)]],
    device bfloat* h_out [[buffer(4)]],
    device bfloat* normed_out [[buffer(5)]],
    constant uint& S [[buffer(6)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint grp = tgid.y;
    const uint s = tgid.z;
    if (s >= S) return;
    const uint base4 = ((s * 4u + grp) * 2048u) >> 2u;
    const uint br4 = (s * 2048u) >> 2u;
    const uint wbase4 = (grp * 2048u) >> 2u;
    const device bfloat4* h4 = (const device bfloat4*)h;
    const device bfloat4* b4 = (const device bfloat4*)branch;
    const device bfloat4* w4 = (const device bfloat4*)w;
    device bfloat4* ho4 = (device bfloat4*)h_out;
    device bfloat4* no4 = (device bfloat4*)normed_out;
    const float inj_c = float(inj[s * 4u + grp]);
    float sum_sq = 0.0f;
    float4 vals[2];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) {
        const uint idx = tid + i * 256u;
        const bfloat4 hv = h4[base4 + idx];
        const bfloat4 bv = b4[br4 + idx];
        bfloat4 ho;
        #pragma unroll
        for (uint k = 0; k < 4u; ++k) {
            bfloat sc = bfloat(float(bv[k]) * inj_c);
            ho[k] = bfloat(float(hv[k]) + float(sc));
            float v = float(ho[k]);
            vals[i][k] = v;
            sum_sq += v * v;
        }
        ho4[base4 + idx] = ho;
    }
    sum_sq = simd_sum(sum_sq);
    threadgroup float shared[8];
    if ((tid & 31u) == 0u) shared[tid >> 5u] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float v = (tid < 8u) ? shared[tid] : 0.0f;
        v = simd_sum(v);
        if (tid == 0u) shared[0] = rsqrt(v / 2048.0f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = shared[0];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) {
        const uint idx = tid + i * 256u;
        const bfloat4 wv = w4[wbase4 + idx];
        bfloat4 no;
        #pragma unroll
        for (uint k = 0; k < 4u; ++k) {
            bfloat n = bfloat(vals[i][k] * inv_rms);
            no[k] = bfloat(float(n) * float(wv[k]));
        }
        no4[base4 + idx] = no;
    }
}

kernel void q4_moe_hc_combine_rmsnorm(
    const device bfloat* h [[buffer(0)]],
    const device bfloat* d_out [[buffer(1)]],
    const device float* weights_f32 [[buffer(2)]],
    const device bfloat* sh_out [[buffer(3)]],
    const device bfloat* sh_gus [[buffer(4)]],
    const device bfloat* inj [[buffer(5)]],
    const device bfloat* w [[buffer(6)]],
    device bfloat* h_out [[buffer(7)]],
    device bfloat* normed_out [[buffer(8)]],
    constant uint& S_packed [[buffer(9)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint S = S_packed & 0xFFFFu;
    const bool sh_pregated = (S_packed >> 16u) != 0u;
    const uint tid = tid3.x;
    const uint grp = tgid.y;
    const uint s = tgid.z;
    if (s >= S) return;
    const uint base4 = ((s * 4u + grp) * 2048u) >> 2u;
    const uint br4 = (s * 2048u) >> 2u;
    const uint wbase4 = (grp * 2048u) >> 2u;
    const device bfloat4* h4 = (const device bfloat4*)h;
    const device bfloat4* d4 = (const device bfloat4*)d_out;
    const device bfloat4* sh4 = (const device bfloat4*)sh_out;
    const device bfloat4* w4 = (const device bfloat4*)w;
    device bfloat4* ho4 = (device bfloat4*)h_out;
    device bfloat4* no4 = (device bfloat4*)normed_out;
    const float inj_c = float(inj[s * 4u + grp]);
    const float seg = sh_pregated ? 1.0f : float(bfloat(1.0f / (1.0f + exp(-float(sh_gus[s * 1056u + 1024u])))));
    float tw[8];
    #pragma unroll
    for (uint e = 0u; e < 8u; ++e) tw[e] = weights_f32[s * 8u + e];
    float sum_sq = 0.0f;
    float4 vals[2];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) {
        const uint idx = tid + i * 256u;
        const bfloat4 hv = h4[base4 + idx];
        const bfloat4 shv = sh4[br4 + idx];
        float4 acc = float4(0.0f);
        #pragma unroll
        for (uint e = 0u; e < 8u; ++e) {
            const bfloat4 dv = d4[(s * 8u + e) * 512u + idx];
            acc += float4(float(dv[0]), float(dv[1]), float(dv[2]), float(dv[3])) * tw[e];
        }
        bfloat4 ho;
        #pragma unroll
        for (uint k = 0; k < 4u; ++k) {
            bfloat sh_g = bfloat(float(shv[k]) * seg);
            bfloat bv_k = bfloat(float(bfloat(acc[k])) + float(sh_g));
            bfloat sc = bfloat(float(bv_k) * inj_c);
            ho[k] = bfloat(float(hv[k]) + float(sc));
            float v = float(ho[k]);
            vals[i][k] = v;
            sum_sq += v * v;
        }
        ho4[base4 + idx] = ho;
    }
    sum_sq = simd_sum(sum_sq);
    threadgroup float shared[8];
    if ((tid & 31u) == 0u) shared[tid >> 5u] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float v = (tid < 8u) ? shared[tid] : 0.0f;
        v = simd_sum(v);
        if (tid == 0u) shared[0] = rsqrt(v / 2048.0f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = shared[0];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) {
        const uint idx = tid + i * 256u;
        const bfloat4 wv = w4[wbase4 + idx];
        bfloat4 no;
        #pragma unroll
        for (uint k = 0; k < 4u; ++k) {
            bfloat n = bfloat(vals[i][k] * inv_rms);
            no[k] = bfloat(float(n) * float(wv[k]));
        }
        no4[base4 + idx] = no;
    }
}


// ---------------------------------------------------------------------------
// 2. HyperConnection Down+Act (MT=1,2,4) + Up (MT=1,2,4) + Post/GateMix
// ---------------------------------------------------------------------------
template <int MT>
kernel void q4_hc_down_act_tpl(
    const device bfloat* x [[buffer(0)]],
    const device uchar* w [[buffer(1)]],
    const device bfloat* sc [[buffer(2)]],
    const device bfloat* bs [[buffer(3)]],
    device bfloat* act_low [[buffer(4)]],
    device bfloat* inj [[buffer(5)]],
    constant uint& S [[buffer(6)]],
    constant uint& has_inject [[buffer(7)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x, sg = tid >> 5u, lane = tid & 31u;
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn_ = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    const uint m_base = tgid.y * uint(MT * 8);
    uint rows[MT * 2];
    const device bfloat* xp[MT * 2];
    const uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        rows[2 * m + 0] = m_base + uint(m * 8) + fn_;
        rows[2 * m + 1] = m_base + uint(m * 8) + fn_ + 1u;
        xp[2 * m + 0] = x + (size_t)min(rows[2 * m + 0], S - 1u) * 8192u + kx;
        xp[2 * m + 1] = x + (size_t)min(rows[2 * m + 1], S - 1u) * 8192u + kx;
    }

    const long col = (long)tgid.x * 8 + (long)fm;
    const int g_begin = int(sg) * 16;
    const uint lane_w = fn_ >> 1u;
    const device uchar* w_col = w + col * 4096;
    const device bfloat* sc_col = sc + col * 128;
    const device bfloat* bs_col = bs + col * 128;

    float2 out_v[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) out_v[m] = float2(0.0f);

    uint wd0 = ((const device uint*)(w_col + (long)g_begin * 32))[lane_w];
    uint wd1 = ((const device uint*)(w_col + (long)g_begin * 32 + 16))[lane_w];
    float s = float(sc_col[g_begin]);
    float b = float(bs_col[g_begin]);

    for (int g = g_begin; g < g_begin + 16; ++g) {
        uint n_wd0 = wd0, n_wd1 = wd1;
        float n_s = s, n_b = b;
        if (g + 1 < g_begin + 16) {
            const device uchar* nwb = w_col + (long)(g + 1) * 32;
            n_wd0 = ((const device uint*)nwb)[lane_w];
            n_wd1 = ((const device uint*)(nwb + 16))[lane_w];
            n_s = float(sc_col[g + 1]);
            n_b = float(bs_col[g + 1]);
        }
        simdgroup_matrix<float, 8, 8> acc[MT];
        float2 xsum[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) { acc[m] = simdgroup_matrix<float, 8, 8>(0.0f); xsum[m] = float2(0.0f); }
        #pragma unroll
        for (int qd = 0; qd < 2; ++qd) {
            const int kq = g * 64 + qd * 32;
            bfloat4 vx[MT * 2];
            #pragma unroll
            for (int i = 0; i < MT * 2; ++i) vx[i] = *((const device bfloat4*)(xp[i] + kq));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                xsum[m] += float2(float(vx[2*m][0]) + float(vx[2*m][1]) + float(vx[2*m][2]) + float(vx[2*m][3]),
                                  float(vx[2*m+1][0]) + float(vx[2*m+1][1]) + float(vx[2*m+1][2]) + float(vx[2*m+1][3]));
            }
            const uint wd = (qd == 0) ? wd0 : wd1;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint pr = ((wd >> (j * 4)) & 0x000F000Fu) | 0x43004300u;
                simdgroup_matrix<bfloat, 8, 8> ma;
                ma.thread_elements()[0] = as_type<bfloat>(ushort(pr));
                ma.thread_elements()[1] = as_type<bfloat>(ushort(pr >> 16));
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    simdgroup_matrix<bfloat, 8, 8> mb;
                    mb.thread_elements()[0] = vx[2*m][j];
                    mb.thread_elements()[1] = vx[2*m+1][j];
                    simdgroup_multiply_accumulate(acc[m], ma, mb, acc[m]);
                }
            }
        }
        const float c_off = b - 128.0f * s;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            xsum[m] += float2(simd_shuffle_xor(xsum[m].x, 2), simd_shuffle_xor(xsum[m].y, 2));
            xsum[m] += float2(simd_shuffle_xor(xsum[m].x, 4), simd_shuffle_xor(xsum[m].y, 4));
            xsum[m] += float2(simd_shuffle_xor(xsum[m].x, 16), simd_shuffle_xor(xsum[m].y, 16));
            out_v[m] += s * float2(acc[m].thread_elements()[0], acc[m].thread_elements()[1]) + c_off * xsum[m];
        }
        wd0 = n_wd0; wd1 = n_wd1; s = n_s; b = n_b;
    }

    const long lim = has_inject ? 260 : 256;
    if (MT == 1) {
        threadgroup float2 part[8 * 32];
        part[sg * 32u + lane] = out_v[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && col < lim) {
            float2 t = float2(0.0f);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) t += part[i * 32u + lane];
            const float vals[2] = { t.x, t.y };
            #pragma unroll
            for (uint ri = 0u; ri < 2u; ++ri) {
                if (rows[ri] < S) {
                    float xs = float(bfloat(float(bfloat(vals[ri])) * 0.25f));
                    if (col < 256) act_low[rows[ri] * 256u + (uint)col] = bfloat(xs / (1.0f + exp(-xs)));
                    else inj[rows[ri] * 4u + (uint)(col - 256)] = bfloat(float(bfloat(1.0f / (1.0f + exp(-xs)))) * 2.0f);
                }
            }
        }
    } else {
        threadgroup float4 part[8 * 32];
        #pragma unroll
        for (int h_idx = 0; h_idx < MT / 2; ++h_idx) {
            if (h_idx > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            part[sg * 32u + lane] = float4(out_v[h_idx * 2].x, out_v[h_idx * 2].y,
                                           out_v[h_idx * 2 + 1].x, out_v[h_idx * 2 + 1].y);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u && col < lim) {
                float4 t = float4(0.0f);
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) t += part[i * 32u + lane];
                const float vals[4] = { t.x, t.y, t.z, t.w };
                #pragma unroll
                for (uint ri = 0u; ri < 4u; ++ri) {
                    const uint r = rows[h_idx * 4 + ri];
                    if (r < S) {
                        float xs = float(bfloat(float(bfloat(vals[ri])) * 0.25f));
                        if (col < 256) act_low[r * 256u + (uint)col] = bfloat(xs / (1.0f + exp(-xs)));
                        else inj[r * 4u + (uint)(col - 256)] = bfloat(float(bfloat(1.0f / (1.0f + exp(-xs)))) * 2.0f);
                    }
                }
            }
        }
    }
}

template [[host_name("q4_hc_down_act_sg8")]] kernel void q4_hc_down_act_tpl<1>(
    const device bfloat*, const device uchar*, const device bfloat*, const device bfloat*,
    device bfloat*, device bfloat*, constant uint&, constant uint&, uint3, uint3);
template [[host_name("q4_hc_down_act_m16")]] kernel void q4_hc_down_act_tpl<2>(
    const device bfloat*, const device uchar*, const device bfloat*, const device bfloat*,
    device bfloat*, device bfloat*, constant uint&, constant uint&, uint3, uint3);
template [[host_name("q4_hc_down_act_m32")]] kernel void q4_hc_down_act_tpl<4>(
    const device bfloat*, const device uchar*, const device bfloat*, const device bfloat*,
    device bfloat*, device bfloat*, constant uint&, constant uint&, uint3, uint3);

template <int MT>
kernel void q4_hc_up_tpl(
    const device bfloat* x [[buffer(0)]],
    const device uchar* w [[buffer(1)]],
    const device bfloat* sc [[buffer(2)]],
    const device bfloat* bs [[buffer(3)]],
    const device bfloat* normed [[buffer(4)]],
    device bfloat* mixed [[buffer(5)]],
    constant uint& S [[buffer(6)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x, sg = tid >> 5u, lane = tid & 31u;
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn_ = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    const uint m_base = tgid.y * uint(MT * 8);
    uint rows[MT * 2];
    const device bfloat* xp[MT * 2];
    const uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        rows[2 * m + 0] = m_base + uint(m * 8) + fn_;
        rows[2 * m + 1] = m_base + uint(m * 8) + fn_ + 1u;
        xp[2 * m + 0] = x + (size_t)min(rows[2 * m + 0], S - 1u) * 256u + kx;
        xp[2 * m + 1] = x + (size_t)min(rows[2 * m + 1], S - 1u) * 256u + kx;
    }

    const uint d = tgid.x * 8u + fm;
    const long row = (long)sg * 2048 + (long)d;
    const uint lane_w = fn_ >> 1u;
    const device uchar* w_row = w + row * 128;
    const bfloat4 sc4 = *((const device bfloat4*)(sc + row * 4));
    const bfloat4 bs4 = *((const device bfloat4*)(bs + row * 4));
    float2 out_v[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) out_v[m] = float2(0.0f);

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        simdgroup_matrix<float, 8, 8> acc[MT];
        float2 xsum[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) { acc[m] = simdgroup_matrix<float, 8, 8>(0.0f); xsum[m] = float2(0.0f); }
        #pragma unroll
        for (int qd = 0; qd < 2; ++qd) {
            const int kq = g * 64 + qd * 32;
            bfloat4 vx[MT * 2];
            #pragma unroll
            for (int i = 0; i < MT * 2; ++i) vx[i] = *((const device bfloat4*)(xp[i] + kq));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                xsum[m] += float2(float(vx[2*m][0]) + float(vx[2*m][1]) + float(vx[2*m][2]) + float(vx[2*m][3]),
                                  float(vx[2*m+1][0]) + float(vx[2*m+1][1]) + float(vx[2*m+1][2]) + float(vx[2*m+1][3]));
            }
            const uint wd = ((const device uint*)(w_row + (long)g * 32 + qd * 16))[lane_w];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint pr = ((wd >> (j * 4)) & 0x000F000Fu) | 0x43004300u;
                simdgroup_matrix<bfloat, 8, 8> ma;
                ma.thread_elements()[0] = as_type<bfloat>(ushort(pr));
                ma.thread_elements()[1] = as_type<bfloat>(ushort(pr >> 16));
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    simdgroup_matrix<bfloat, 8, 8> mb;
                    mb.thread_elements()[0] = vx[2*m][j];
                    mb.thread_elements()[1] = vx[2*m+1][j];
                    simdgroup_multiply_accumulate(acc[m], ma, mb, acc[m]);
                }
            }
        }
        const float s = float(sc4[g]), b = float(bs4[g]), c_off = b - 128.0f * s;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            xsum[m] += float2(simd_shuffle_xor(xsum[m].x, 2), simd_shuffle_xor(xsum[m].y, 2));
            xsum[m] += float2(simd_shuffle_xor(xsum[m].x, 4), simd_shuffle_xor(xsum[m].y, 4));
            xsum[m] += float2(simd_shuffle_xor(xsum[m].x, 16), simd_shuffle_xor(xsum[m].y, 16));
            out_v[m] += s * float2(acc[m].thread_elements()[0], acc[m].thread_elements()[1]) + c_off * xsum[m];
        }
    }

    if (MT == 1) {
        float v0 = 0.0f, v1 = 0.0f;
        if (rows[0] < S) v0 = float(bfloat(float(bfloat(1.0f / (1.0f + exp(-float(bfloat(out_v[0].x)))))) * float(normed[(rows[0] * 4u + sg) * 2048u + d])));
        if (rows[1] < S) v1 = float(bfloat(float(bfloat(1.0f / (1.0f + exp(-float(bfloat(out_v[0].y)))))) * float(normed[(rows[1] * 4u + sg) * 2048u + d])));
        threadgroup float2 part[4 * 32];
        part[sg * 32u + lane] = float2(v0, v1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float2 sum = part[lane] + part[32u + lane] + part[64u + lane] + part[96u + lane];
            if (rows[0] < S) mixed[rows[0] * 2048u + d] = bfloat(sum.x * 0.25f);
            if (rows[1] < S) mixed[rows[1] * 2048u + d] = bfloat(sum.y * 0.25f);
        }
    } else {
        threadgroup float4 part[4 * 32];
        #pragma unroll
        for (int h_idx = 0; h_idx < MT / 2; ++h_idx) {
            if (h_idx > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            const float vals[4] = { out_v[h_idx * 2].x, out_v[h_idx * 2].y, out_v[h_idx * 2 + 1].x, out_v[h_idx * 2 + 1].y };
            const uint r0 = rows[h_idx * 4 + 0], r1 = rows[h_idx * 4 + 1], r2 = rows[h_idx * 4 + 2], r3 = rows[h_idx * 4 + 3];
            float4 v = float4(0.0f);
            if (r0 < S) v.x = float(bfloat(float(bfloat(1.0f / (1.0f + exp(-float(bfloat(vals[0])))))) * float(normed[(r0 * 4u + sg) * 2048u + d])));
            if (r1 < S) v.y = float(bfloat(float(bfloat(1.0f / (1.0f + exp(-float(bfloat(vals[1])))))) * float(normed[(r1 * 4u + sg) * 2048u + d])));
            if (r2 < S) v.z = float(bfloat(float(bfloat(1.0f / (1.0f + exp(-float(bfloat(vals[2])))))) * float(normed[(r2 * 4u + sg) * 2048u + d])));
            if (r3 < S) v.w = float(bfloat(float(bfloat(1.0f / (1.0f + exp(-float(bfloat(vals[3])))))) * float(normed[(r3 * 4u + sg) * 2048u + d])));
            part[sg * 32u + lane] = v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float4 sum = part[lane] + part[32u + lane] + part[64u + lane] + part[96u + lane];
                if (r0 < S) mixed[r0 * 2048u + d] = bfloat(sum.x * 0.25f);
                if (r1 < S) mixed[r1 * 2048u + d] = bfloat(sum.y * 0.25f);
                if (r2 < S) mixed[r2 * 2048u + d] = bfloat(sum.z * 0.25f);
                if (r3 < S) mixed[r3 * 2048u + d] = bfloat(sum.w * 0.25f);
            }
        }
    }
}

template [[host_name("q4_hc_up_f32")]] kernel void q4_hc_up_tpl<1>(
    const device bfloat*, const device uchar*, const device bfloat*, const device bfloat*,
    const device bfloat*, device bfloat*, constant uint&, uint3, uint3);
template [[host_name("q4_hc_up_m16")]] kernel void q4_hc_up_tpl<2>(
    const device bfloat*, const device uchar*, const device bfloat*, const device bfloat*,
    const device bfloat*, device bfloat*, constant uint&, uint3, uint3);
template [[host_name("q4_hc_up_m32")]] kernel void q4_hc_up_tpl<4>(
    const device bfloat*, const device uchar*, const device bfloat*, const device bfloat*,
    const device bfloat*, device bfloat*, constant uint&, uint3, uint3);

kernel void q4_hc_down_act_post(
    const device bfloat* raw [[buffer(0)]],
    device bfloat* act_low [[buffer(1)]],
    device bfloat* inj [[buffer(2)]],
    constant uint& S [[buffer(3)]],
    constant uint& has_inject [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint col = gid.x, row = gid.y, lim = has_inject ? 260u : 256u;
    if (col >= lim || row >= S) return;
    const float xs = float(bfloat(float(raw[(size_t)row * (size_t)lim + col]) * 0.25f));
    if (col < 256u) act_low[(size_t)row * 256u + col] = bfloat(xs / (1.0f + exp(-xs)));
    else inj[(size_t)row * 4u + (col - 256u)] = bfloat(float(bfloat(1.0f / (1.0f + exp(-xs)))) * 2.0f);
}

kernel void q4_hc_gate_mix(
    const device bfloat* up_out [[buffer(0)]],
    const device bfloat* normed [[buffer(1)]],
    device bfloat* mixed [[buffer(2)]],
    constant uint& S [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d = gid.x, s = gid.y;
    if (d >= 2048u || s >= S) return;
    float acc = 0.0f;
    for (uint c = 0u; c < 4u; ++c) {
        uint idx = (s * 4u + c) * 2048u + d;
        bfloat g = bfloat(1.0f / (1.0f + exp(-float(up_out[idx]))));
        acc += float(bfloat(float(g) * float(normed[idx])));
    }
    mixed[s * 2048u + d] = bfloat(acc * 0.25f);
}

// 3a. 1-row Q4 g64 QMV for S == 1 decode (4 simdgroups/TG, 4 cols/SG = 16 cols/TG)
// Shares each 8-element x load across 4 output columns to saturate DRAM bandwidth.
// ---------------------------------------------------------------------------
kernel void q4_qmv_1row(
    const device bfloat* x [[buffer(0)]],
    const device uchar* w [[buffer(1)]],
    const device bfloat* sc [[buffer(2)]],
    const device bfloat* bs [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint sg = tid3.x >> 5u;
    const uint lane = tid3.x & 31u;
    const uint col_base = tgid.x * 16u + sg * 4u;
    if (col_base >= N) return;

    const uint num_groups = K >> 6u;
    const uint row_words = K >> 3u;
    const uint g_off = lane >> 3u;
    const uint w_in_g = lane & 7u;

    const uint c0 = col_base;
    const uint c1 = min(col_base + 1u, N - 1u);
    const uint c2 = min(col_base + 2u, N - 1u);
    const uint c3 = min(col_base + 3u, N - 1u);

    const device uint* w0 = (const device uint*)w + (size_t)c0 * row_words;
    const device uint* w1 = (const device uint*)w + (size_t)c1 * row_words;
    const device uint* w2 = (const device uint*)w + (size_t)c2 * row_words;
    const device uint* w3 = (const device uint*)w + (size_t)c3 * row_words;

    const device bfloat* sc0 = sc + (size_t)c0 * num_groups;
    const device bfloat* sc1 = sc + (size_t)c1 * num_groups;
    const device bfloat* sc2 = sc + (size_t)c2 * num_groups;
    const device bfloat* sc3 = sc + (size_t)c3 * num_groups;

    const device bfloat* bs0 = bs + (size_t)c0 * num_groups;
    const device bfloat* bs1 = bs + (size_t)c1 * num_groups;
    const device bfloat* bs2 = bs + (size_t)c2 * num_groups;
    const device bfloat* bs3 = bs + (size_t)c3 * num_groups;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint g = g_off; g < num_groups; g += 4u) {
        const size_t wi = (size_t)g * 8u + w_in_g;
        const device bfloat4* xp = (const device bfloat4*)(x + (size_t)g * 64u + (size_t)w_in_g * 8u);
        const bfloat4 x0 = xp[0];
        const bfloat4 x1 = xp[1];
        const float a0 = float(x0[0]), a1 = float(x0[1]), a2 = float(x0[2]), a3 = float(x0[3]);
        const float a4 = float(x1[0]), a5 = float(x1[1]), a6 = float(x1[2]), a7 = float(x1[3]);
        const float xsum = (a0 + a1) + (a2 + a3) + (a4 + a5) + (a6 + a7);

        #define Q4_DOT8(wd) ( \
            float((wd) & 0xFu) * a0 + float(((wd) >> 4u) & 0xFu) * a1 + \
            float(((wd) >> 8u) & 0xFu) * a2 + float(((wd) >> 12u) & 0xFu) * a3 + \
            float(((wd) >> 16u) & 0xFu) * a4 + float(((wd) >> 20u) & 0xFu) * a5 + \
            float(((wd) >> 24u) & 0xFu) * a6 + float(((wd) >> 28u) & 0xFu) * a7)

        const uint d0 = w0[wi];
        const uint d1 = w1[wi];
        const uint d2 = w2[wi];
        const uint d3 = w3[wi];
        acc0 += float(sc0[g]) * Q4_DOT8(d0) + float(bs0[g]) * xsum;
        acc1 += float(sc1[g]) * Q4_DOT8(d1) + float(bs1[g]) * xsum;
        acc2 += float(sc2[g]) * Q4_DOT8(d2) + float(bs2[g]) * xsum;
        acc3 += float(sc3[g]) * Q4_DOT8(d3) + float(bs3[g]) * xsum;
        #undef Q4_DOT8
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (lane == 0u) {
        out[c0] = bfloat(acc0);
        if (col_base + 1u < N) out[c1] = bfloat(acc1);
        if (col_base + 2u < N) out[c2] = bfloat(acc2);
        if (col_base + 3u < N) out[c3] = bfloat(acc3);
    }
}



// 3. Generic Q4 BF16 QMM tiles (unified over NT, NC, grid axis mapping)
template <int NT, int NC, bool SWAP_XY, bool ZERO_M>
kernel void q4_qmm_tile_tpl(
    const device bfloat* x [[buffer(0)]],
    const device uchar* w [[buffer(1)]],
    const device bfloat* sc [[buffer(2)]],
    const device bfloat* bs [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant uint& M [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    threadgroup float2 part[NT * NC * 4 * 32];
    const uint m_base = ZERO_M ? 0u : ((SWAP_XY ? tgid.x : tgid.y) * uint(NT * 8));
    const long n_base = (long)(SWAP_XY ? tgid.y : tgid.x) * (long)(NC * 8);
    dmlx_q4_bf16_qmm_tile_impl<NT, NC, 4>(x, w, sc, bs, out, M, K, N, m_base, n_base, tid3.x, part);
}

template [[host_name("q4_sg8_qmm_ct2_nsg8")]] kernel void q4_qmm_tile_tpl<1, 2, false, false>(
    const device bfloat*, const device uchar*, const device bfloat*, const device bfloat*,
    device bfloat*, constant uint&, constant uint&, constant uint&, uint3, uint3);
template [[host_name("q4_qmm_tile16")]] kernel void q4_qmm_tile_tpl<2, 2, false, false>(
    const device bfloat*, const device uchar*, const device bfloat*, const device bfloat*,
    device bfloat*, constant uint&, constant uint&, constant uint&, uint3, uint3);
template [[host_name("q4_qmm_tile32")]] kernel void q4_qmm_tile_tpl<4, 2, true, false>(
    const device bfloat*, const device uchar*, const device bfloat*, const device bfloat*,
    device bfloat*, constant uint&, constant uint&, constant uint&, uint3, uint3);
template [[host_name("q4_qmm_tile40")]] kernel void q4_qmm_tile_tpl<5, 1, true, true>(
    const device bfloat*, const device uchar*, const device bfloat*, const device bfloat*,
    device bfloat*, constant uint&, constant uint&, constant uint&, uint3, uint3);

// ---------------------------------------------------------------------------
// 4. GDN Tree Front + Wide Tree/Chain Scans + OutGate + Conv Commit
// ---------------------------------------------------------------------------
kernel void q4_gdn_conv_silu_norm_tree(
    const device bfloat* prev_conv [[buffer(0)]],
    const device bfloat* in_all [[buffer(1)]],
    const device float* conv_w [[buffer(2)]],
    const device int* conv_anc [[buffer(3)]],
    device float* q_out [[buffer(4)]],
    device float* k_out [[buffer(5)]],
    device float* v_out [[buffer(6)]],
    constant uint& S [[buffer(7)]],
    const device float* neg_exp_a [[buffer(8)]],
    const device float* dt_bias [[buffer(9)]],
    device float2* bg_out [[buffer(10)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint d = tid3.x;
    const uint h = tgid.y;
    const uint t = tgid.z;
    if (t >= S) return;
    if (d == 0u) {
        bfloat b_sig = bfloat(1.0f / (1.0f + exp(-float(in_all[t * 12352u + 12320u + h]))));
        float ap = float(in_all[t * 12352u + 12288u + h]) + dt_bias[h];
        float sp_v = (ap > 20.0f) ? ap : log(1.0f + exp(ap));
        bg_out[t * 32u + h] = float2(float(b_sig), exp(neg_exp_a[h] * sp_v));
    }
    const uint v_ch = 4096u + h * 128u + d;
    const uint qk_ch = (h < 16u) ? (h * 128u + d) : (2048u + (h - 16u) * 128u + d);
    float acc_v = 0.0f;
    float acc_qk = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        int a = conv_anc[t * 4u + j];
        float xv = (a < 0) ? float(prev_conv[(3 + a) * 8192 + v_ch]) : float(in_all[a * 12352 + v_ch]);
        float xqk = (a < 0) ? float(prev_conv[(3 + a) * 8192 + qk_ch]) : float(in_all[a * 12352 + qk_ch]);
        acc_v += xv * conv_w[j * 8192u + v_ch];
        acc_qk += xqk * conv_w[j * 8192u + qk_ch];
    }
    float xvf = float(bfloat(acc_v));
    v_out[(t * 32u + h) * 128u + d] = float(bfloat(xvf / (1.0f + exp(-xvf))));
    float xqkf = float(bfloat(acc_qk));
    float val = float(bfloat(xqkf / (1.0f + exp(-xqkf))));
    float ssq = simd_sum(val * val);
    threadgroup float shared[4];
    if ((d & 31u) == 0u) shared[d >> 5u] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < 32u) {
        float v = (d < 4u) ? shared[d] : 0.0f;
        v = simd_sum(v);
        if (d == 0u) shared[0] = rsqrt(v / 128.0f + (1e-6f / 128.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bfloat rn = bfloat(val * shared[0]);
    if (h < 16u) {
        bfloat sc = bfloat(1.0f / 128.0f);
        q_out[(t * 16u + h) * 128u + d] = float(bfloat(float(rn) * float(sc)));
    } else {
        bfloat sc = bfloat(0.0883883476f);
        k_out[(t * 16u + (h - 16u)) * 128u + d] = float(bfloat(float(rn) * float(sc)));
    }
}



inline float4 q4_gdn_step(
    float4 s, uint t, uint h, uint hk, uint dv, uint lane,
    const device float* q, const device float* k, const device float* v,
    const device float2* bg_in, device float* y, bool write_y
) {
    const device float4* k4 = (const device float4*)(k + (t * 16u + hk) * 128u);
    const float2 bg = bg_in[t * 32u + h];
    s *= bg.y;
    const float4 kv4 = k4[lane];
    const float kv = simd_sum(dot(s, kv4));
    s += kv4 * ((v[(t * 32u + h) * 128u + dv] - kv) * bg.x);
    if (write_y) {
        const device float4* q4 = (const device float4*)(q + (t * 16u + hk) * 128u);
        const float yv = simd_sum(dot(s, q4[lane]));
        if (lane == 0u) y[(t * 32u + h) * 128u + dv] = yv;
    }
    return s;
}

inline float4 q4_gdn_prev_commit(
    device bfloat4* srow, uint h, uint hk, uint dv, uint lane,
    const device float* prev_k, const device float* prev_v,
    const device float2* prev_bg, const device int* prev_acc_path, uint prev_acc_len
) {
    float4 s = float4(srow[lane]);
    if (prev_acc_len > 0u) {
        for (uint j = 0u; j < prev_acc_len; ++j) {
            s = q4_gdn_step(s, (uint)prev_acc_path[j], h, hk, dv, lane, nullptr, prev_k, prev_v, prev_bg, nullptr, false);
        }
        srow[lane] = bfloat4(s);
    }
    return s;
}

inline void q4_gdn_tree_run(
    float4 s, uint TL, uint h, uint hk, uint dv, uint lane,
    const device float* q, const device float* k, const device float* v,
    const device float2* bg_in, const device int* dfs_tape, device float* y
) {
    float4 stk[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
    int sp = 0;
    for (uint step = 0u; step < TL; ++step) {
        const int op = dfs_tape[step];
        if (op >= 0) {
            s = q4_gdn_step(s, (uint)op, h, hk, dv, lane, q, k, v, bg_in, y, true);
        } else if (op == -1) {
            stk[min(sp, 3)] = s;
            sp++;
        } else if (op == -2) {
            s = stk[clamp(sp - 1, 0, 3)];
        } else {
            sp--;
            s = stk[clamp(sp, 0, 3)];
        }
    }
}

kernel void q4_gdn_wide_tree(
    const device float* q [[buffer(0)]], const device float* k [[buffer(1)]],
    const device float* v [[buffer(2)]], const device float2* bg_in [[buffer(3)]],
    const device bfloat* s_in [[buffer(4)]], const device int* dfs_tape [[buffer(5)]],
    device float* y [[buffer(6)]], constant uint& TL [[buffer(7)]], uint3 gid [[thread_position_in_grid]])
{
    const uint lane = gid.x, dv = gid.y, h = gid.z, hk = h >> 1u;
    float4 s = float4(((const device bfloat4*)(s_in + (h * 128u + dv) * 128u))[lane]);
    q4_gdn_tree_run(s, TL, h, hk, dv, lane, q, k, v, bg_in, dfs_tape, y);
}

kernel void q4_gdn_wide_tree_fused(
    const device float* q [[buffer(0)]], const device float* k [[buffer(1)]],
    const device float* v [[buffer(2)]], const device float2* bg_in [[buffer(3)]],
    device bfloat* s_io [[buffer(4)]], const device int* dfs_tape [[buffer(5)]],
    device float* y [[buffer(6)]], constant uint& TL [[buffer(7)]],
    const device float* prev_k [[buffer(8)]], const device float* prev_v [[buffer(9)]],
    const device float2* prev_bg [[buffer(10)]], const device int* prev_acc_path [[buffer(11)]],
    constant uint& prev_acc_len [[buffer(12)]], uint3 gid [[thread_position_in_grid]])
{
    const uint lane = gid.x, dv = gid.y, h = gid.z, hk = h >> 1u;
    device bfloat4* srow = (device bfloat4*)(s_io + (h * 128u + dv) * 128u);
    float4 s = q4_gdn_prev_commit(srow, h, hk, dv, lane, prev_k, prev_v, prev_bg, prev_acc_path, prev_acc_len);
    q4_gdn_tree_run(s, TL, h, hk, dv, lane, q, k, v, bg_in, dfs_tape, y);
}

template <bool INPLACE>
kernel void q4_gdn_wide_chain_tpl(
    const device float* q [[buffer(0)]], const device float* k [[buffer(1)]],
    const device float* v [[buffer(2)]], const device float2* bg_in [[buffer(3)]],
    device bfloat* s_io [[buffer(4)]], device float* y [[buffer(5)]],
    constant uint& S [[buffer(6)]], uint3 gid [[thread_position_in_grid]])
{
    const uint lane = gid.x, dv = gid.y, h = gid.z, hk = h >> 1u;
    device bfloat4* srow = (device bfloat4*)(s_io + (h * 128u + dv) * 128u);
    float4 s = float4(srow[lane]);
    for (uint t = 0u; t < S; ++t) s = q4_gdn_step(s, t, h, hk, dv, lane, q, k, v, bg_in, y, true);
    if (INPLACE) srow[lane] = bfloat4(s);
}

template [[host_name("q4_gdn_wide_chain")]] kernel void q4_gdn_wide_chain_tpl<false>(
    const device float*, const device float*, const device float*, const device float2*,
    device bfloat*, device float*, constant uint&, uint3);
template [[host_name("q4_gdn_wide_chain_inplace")]] kernel void q4_gdn_wide_chain_tpl<true>(
    const device float*, const device float*, const device float*, const device float2*,
    device bfloat*, device float*, constant uint&, uint3);

kernel void q4_gdn_wide_chain_fused(
    const device float* q [[buffer(0)]], const device float* k [[buffer(1)]],
    const device float* v [[buffer(2)]], const device float2* bg_in [[buffer(3)]],
    device bfloat* s_io [[buffer(4)]], device float* y [[buffer(5)]], constant uint& S [[buffer(6)]],
    const device float* prev_k [[buffer(7)]], const device float* prev_v [[buffer(8)]],
    const device float2* prev_bg [[buffer(9)]], const device int* prev_acc_path [[buffer(10)]],
    constant uint& prev_acc_len [[buffer(11)]], uint3 gid [[thread_position_in_grid]])
{
    const uint lane = gid.x, dv = gid.y, h = gid.z, hk = h >> 1u;
    device bfloat4* srow = (device bfloat4*)(s_io + (h * 128u + dv) * 128u);
    float4 s = q4_gdn_prev_commit(srow, h, hk, dv, lane, prev_k, prev_v, prev_bg, prev_acc_path, prev_acc_len);
    for (uint t = 0u; t < S; ++t) s = q4_gdn_step(s, t, h, hk, dv, lane, q, k, v, bg_in, y, true);
}

kernel void q4_gdn_commit_ssm_bg(
    const device float* k [[buffer(0)]], const device float* v [[buffer(1)]],
    const device float2* bg_in [[buffer(2)]], device bfloat* s_io [[buffer(3)]],
    const device int* acc_path [[buffer(4)]], constant uint& acc_len [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint lane = gid.x, dv = gid.y, h = gid.z, hk = h >> 1u;
    device bfloat4* srow = (device bfloat4*)(s_io + (h * 128u + dv) * 128u);
    q4_gdn_prev_commit(srow, h, hk, dv, lane, k, v, bg_in, acc_path, acc_len);
}

kernel void q4_gdn_out_gate(
    const device float* y_f32 [[buffer(0)]],
    const device bfloat* in_all [[buffer(1)]],
    const device bfloat* norm_w [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& S [[buffer(4)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint d = tid3.x;
    const uint h = tgid.y;
    const uint t = tgid.z;
    if (t >= S) return;
    const uint idx = (t * 32u + h) * 128u + d;
    float yf = float(bfloat(y_f32[idx]));
    float ssq = simd_sum(yf * yf);
    threadgroup float shared[4];
    if ((d & 31u) == 0u) shared[d >> 5u] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < 32u) {
        float v = (d < 4u) ? shared[d] : 0.0f;
        v = simd_sum(v);
        if (d == 0u) shared[0] = rsqrt(v / 128.0f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float yn = float(bfloat(float(bfloat(yf * shared[0])) * float(norm_w[d])));
    float zf = float(in_all[t * 12352u + 8192u + h * 128u + d]);
    float zg = 1.0f / (1.0f + exp(-zf));
    out[idx] = bfloat(yn * zg);
}



template <uint K_TAPS, uint IN_STRIDE, bool IS_CHAIN>
inline void q4_commit_conv_impl(
    device bfloat* conv_io, const device bfloat* src_buf,
    const device int* acc_path, uint len, uint ch
) {
    if (ch >= 8192u) return;
    bfloat nv[K_TAPS];
    for (uint r = 0u; r < K_TAPS; ++r) {
        if (IS_CHAIN) {
            int src = int(len) - int(K_TAPS) + int(r);
            nv[r] = (src < 0) ? conv_io[(uint)(int(K_TAPS) + src) * 8192u + ch]
                              : src_buf[(uint)src * IN_STRIDE + ch];
        } else {
            uint idx = len + r;
            nv[r] = (idx < K_TAPS) ? conv_io[idx * 8192u + ch]
                                   : src_buf[(uint)acc_path[idx - K_TAPS] * IN_STRIDE + ch];
        }
    }
    for (uint r = 0u; r < K_TAPS; ++r) conv_io[r * 8192u + ch] = nv[r];
}

template <uint K_TAPS, uint IN_STRIDE>
kernel void q4_commit_conv_path_tpl(
    device bfloat* conv_io [[buffer(0)]], const device bfloat* src [[buffer(1)]],
    const device int* acc_path [[buffer(2)]], constant uint& acc_len [[buffer(3)]],
    uint ch [[thread_position_in_grid]])
{ q4_commit_conv_impl<K_TAPS, IN_STRIDE, false>(conv_io, src, acc_path, acc_len, ch); }

template <uint K_TAPS, uint IN_STRIDE>
kernel void q4_commit_conv_chain_tpl(
    device bfloat* conv_io [[buffer(0)]], const device bfloat* src [[buffer(1)]],
    constant uint& S [[buffer(2)]], uint ch [[thread_position_in_grid]])
{ q4_commit_conv_impl<K_TAPS, IN_STRIDE, true>(conv_io, src, nullptr, S, ch); }

template <uint K_TAPS, uint IN_STRIDE>
kernel void q4_commit_conv_gpu_tpl(
    device bfloat* conv_io [[buffer(0)]], const device bfloat* src [[buffer(1)]],
    const device int* acc_path [[buffer(2)]], const device uint* acc_meta [[buffer(3)]],
    uint ch [[thread_position_in_grid]])
{ q4_commit_conv_impl<K_TAPS, IN_STRIDE, false>(conv_io, src, acc_path, acc_meta[0], ch); }

template [[host_name("q4_gdn_commit_conv")]] kernel void q4_commit_conv_path_tpl<3u, 12352u>(
    device bfloat*, const device bfloat*, const device int*, constant uint&, uint);
template [[host_name("q4_ple_commit_conv")]] kernel void q4_commit_conv_path_tpl<9u, 8192u>(
    device bfloat*, const device bfloat*, const device int*, constant uint&, uint);
template [[host_name("q4_gdn_commit_conv_chain")]] kernel void q4_commit_conv_chain_tpl<3u, 12352u>(
    device bfloat*, const device bfloat*, constant uint&, uint);
template [[host_name("q4_ple_commit_conv_chain")]] kernel void q4_commit_conv_chain_tpl<9u, 8192u>(
    device bfloat*, const device bfloat*, constant uint&, uint);
template [[host_name("q4_gdn_commit_conv_gpu")]] kernel void q4_commit_conv_gpu_tpl<3u, 12352u>(
    device bfloat*, const device bfloat*, const device int*, const device uint*, uint);
template [[host_name("q4_ple_commit_conv_gpu")]] kernel void q4_commit_conv_gpu_tpl<9u, 8192u>(
    device bfloat*, const device bfloat*, const device int*, const device uint*, uint);

// ---------------------------------------------------------------------------
// 5. FullAttn QKV Norm + RoPE + KV Write + Tree/Prefill/Split SDPA + QSA
// ---------------------------------------------------------------------------
static inline const device bfloat* q4_kv_row(
    const device bfloat* pk_base, const device bfloat* tk_base, uint prefix_len, uint pos)
{ return dmlx_kv_row(pk_base, tk_base, prefix_len, pos, 256u); }

template <uint HD, bool IS_MROPE>
inline float q4_norm_rope_head_impl(
    float val, float nw, uint d, float pos_val, float rope_theta,
    const device float* mrope_row, threadgroup float* shared, threadgroup float* rbuf
) {
    constexpr uint NSG = HD / 32u;
    float ssq = simd_sum(val * val);
    if ((d & 31u) == 0u) shared[d >> 5u] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < 32u) {
        float v = simd_sum((d < NSG) ? shared[d] : 0.0f);
        if (d == 0u) shared[0] = rsqrt(v / float(HD) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float nv = float(bfloat(val * shared[0] * nw));
    if (d < 64u) rbuf[d] = nv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < 64u) {
        const uint pair = d & 31u;
        float cs, sn;
        if (IS_MROPE) {
            cs = mrope_row[pair];
            sn = mrope_row[32u + pair];
        } else {
            const float ang = pos_val * pow(rope_theta, -2.0f * float(pair) / 64.0f);
            cs = cos(ang); sn = sin(ang);
        }
        const float x0 = rbuf[pair], x1 = rbuf[pair + 32u];
        nv = (d < 32u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
    }
    return nv;
}

kernel void q4_full_qkv_norm_rope_kvwrite(
    const device bfloat* all_proj [[buffer(0)]], const device bfloat* q_norm_w [[buffer(1)]],
    const device bfloat* k_norm_w [[buffer(2)]], const device int* positions [[buffer(3)]],
    device bfloat* q_out [[buffer(4)]], device bfloat* k_slab [[buffer(5)]],
    device bfloat* v_slab [[buffer(6)]], device bfloat* raw_k_out [[buffer(7)]],
    constant uint& S [[buffer(8)]], constant uint& old_kv_len [[buffer(9)]],
    constant uint& kv_cap [[buffer(10)]], constant uint& all_proj_cols [[buffer(11)]],
    constant uint& raw_k_off [[buffer(12)]], constant float& rope_theta [[buffer(13)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint d = tid3.x, blk = tgid.x, s = tgid.y;
    if (s >= S) return;
    const uint row_base = s * all_proj_cols;
    const bool is_q = (blk < 16u);
    const uint h = is_q ? blk : (blk - 16u);
    const uint src_off = is_q ? (row_base + h * 512u + d) : (row_base + 8192u + h * 256u + d);
    threadgroup float shared[8], rbuf[64];
    const float nv = q4_norm_rope_head_impl<256u, false>(
        float(all_proj[src_off]), is_q ? float(q_norm_w[d]) : float(k_norm_w[d]),
        d, float(positions[s]), rope_theta, nullptr, shared, rbuf);
    if (is_q) {
        q_out[(s * 16u + h) * 256u + d] = bfloat(nv);
    } else {
        const size_t dst = ((size_t)h * kv_cap + (size_t)(old_kv_len + s)) * 256u + d;
        k_slab[dst] = bfloat(nv);
        v_slab[dst] = all_proj[row_base + 8704u + h * 256u + d];
        if (h == 0u && d < 128u) raw_k_out[s * 128u + d] = all_proj[row_base + raw_k_off + d];
    }
}

kernel void q4_full_qkv_norm_mrope_kvwrite(
    const device bfloat* all_proj [[buffer(0)]], const device bfloat* q_norm_w [[buffer(1)]],
    const device bfloat* k_norm_w [[buffer(2)]], const device float* mrope_cs [[buffer(3)]],
    device bfloat* q_out [[buffer(4)]], device bfloat* k_slab [[buffer(5)]],
    device bfloat* v_slab [[buffer(6)]], device bfloat* raw_k_out [[buffer(7)]],
    constant uint& S [[buffer(8)]], constant uint& old_kv_len [[buffer(9)]],
    constant uint& kv_cap [[buffer(10)]], constant uint& all_proj_cols [[buffer(11)]],
    constant uint& raw_k_off [[buffer(12)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint d = tid3.x, blk = tgid.x, s = tgid.y;
    if (s >= S) return;
    const uint row_base = s * all_proj_cols;
    const bool is_q = (blk < 16u);
    const uint h = is_q ? blk : (blk - 16u);
    const uint src_off = is_q ? (row_base + h * 512u + d) : (row_base + 8192u + h * 256u + d);
    threadgroup float shared[8], rbuf[64];
    const float nv = q4_norm_rope_head_impl<256u, true>(
        float(all_proj[src_off]), is_q ? float(q_norm_w[d]) : float(k_norm_w[d]),
        d, 0.0f, 0.0f, mrope_cs + s * 64u, shared, rbuf);
    if (is_q) {
        q_out[(s * 16u + h) * 256u + d] = bfloat(nv);
    } else {
        const size_t dst = ((size_t)h * kv_cap + (size_t)(old_kv_len + s)) * 256u + d;
        k_slab[dst] = bfloat(nv);
        v_slab[dst] = all_proj[row_base + 8704u + h * 256u + d];
        if (h == 0u && d < 128u) raw_k_out[s * 128u + d] = all_proj[row_base + raw_k_off + d];
    }
}

// Paged Hadamard-Q8 QKV norm+RoPE+WHT write: outputs Hadamard-rotated Q, writes
// Hadamard-rotated K/V into tail_k_rot/tail_v_rot (at `prefix_tail + s`), spatial
// BF16 K/V into staging `k_stage/v_stage` for 16-tok sealing, and `raw_k_out`.
kernel void q4_full_qkv_norm_rope_tail_hq8(
    const device bfloat* all_proj [[buffer(0)]], const device bfloat* q_norm_w [[buffer(1)]],
    const device bfloat* k_norm_w [[buffer(2)]], const device int* positions [[buffer(3)]],
    device bfloat* q_out [[buffer(4)]], device bfloat* tail_k_rot [[buffer(5)]],
    device bfloat* tail_v_rot [[buffer(6)]], device bfloat* raw_k_out [[buffer(7)]],
    device bfloat* k_stage [[buffer(8)]], device bfloat* v_stage [[buffer(9)]],
    constant uint* params [[buffer(10)]], constant float& rope_theta [[buffer(11)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint d = tid3.x, blk = tgid.x, s = tgid.y, S = params[0];
    if (s >= S) return;
    const uint prefix_tail = params[1], all_proj_cols = params[2], raw_k_off = params[3], write_tail = params[4];
    const uint row_base = s * all_proj_cols;
    const bool is_q = (blk < 16u);
    const uint h = is_q ? blk : (blk - 16u);
    const uint src_off = is_q ? (row_base + h * 512u + d) : (row_base + 8192u + h * 256u + d);
    threadgroup float shared[8], rbuf[64], wbuf[256];
    const float nv = q4_norm_rope_head_impl<256u, false>(
        float(all_proj[src_off]), is_q ? float(q_norm_w[d]) : float(k_norm_w[d]),
        d, float(positions[s]), rope_theta, nullptr, shared, rbuf);
    wbuf[d] = float(bfloat(nv));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dmlx_wht256_tg(wbuf, d);
    if (is_q) {
        q_out[(s * 16u + h) * 256u + d] = bfloat(wbuf[d]);
    } else {
        const bfloat v_val = all_proj[row_base + 8704u + h * 256u + d];
        const size_t st_dst = ((size_t)(prefix_tail + s) * 2u + (size_t)h) * 256u + d;
        k_stage[st_dst] = bfloat(nv);
        v_stage[st_dst] = v_val;
        if (h == 0u && d < 128u) raw_k_out[s * 128u + d] = all_proj[row_base + raw_k_off + d];
        if (write_tail != 0u) {
            const size_t t_dst = ((size_t)(prefix_tail + s) * 2u + (size_t)h) * 256u + d;
            tail_k_rot[t_dst] = bfloat(wbuf[d]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            wbuf[d] = float(v_val);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            dmlx_wht256_tg(wbuf, d);
            tail_v_rot[t_dst] = bfloat(wbuf[d]);
        }
    }
}

// Copy `count` rows [src_row0 .. src_row0 + count) -> [dst_row0 .. dst_row0 + count)
// between per-layer tail buffers and chunk staging buffers (each row = 2 kv_heads x 256 bf16).
// Grid: (2, count, 1), TG: (256, 1, 1).
kernel void q4_paged_tail_copy(
    const device bfloat* src_k [[buffer(0)]], const device bfloat* src_v [[buffer(1)]],
    device bfloat* dst_k [[buffer(2)]], device bfloat* dst_v [[buffer(3)]],
    constant uint* params [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    const uint h = tgid.x, r = tgid.y;
    const uint count = params[0], src_row0 = params[1], dst_row0 = params[2];
    if (h >= 2u || r >= count) return;
    const size_t s_off = ((size_t)(src_row0 + r) * 2u + (size_t)h) * 256u + tid;
    const size_t d_off = ((size_t)(dst_row0 + r) * 2u + (size_t)h) * 256u + tid;
    dst_k[d_off] = src_k[s_off];
    dst_v[d_off] = src_v[s_off];
}

// Gather accepted tree verify rows `acc_path[0..acc_len]` from stage into `dst[dst_row0..]`.
// Grid: (2, acc_len, 1), TG: (256, 1, 1).
kernel void q4_paged_tail_gather(
    const device bfloat* src_k [[buffer(0)]], const device bfloat* src_v [[buffer(1)]],
    device bfloat* dst_k [[buffer(2)]], device bfloat* dst_v [[buffer(3)]],
    const device int* acc_path [[buffer(4)]],
    constant uint* params [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    const uint h = tgid.x, i = tgid.y;
    const uint acc_len = params[0], src_base = params[1], dst_row0 = params[2];
    if (h >= 2u || i >= acc_len) return;
    const uint src_r = src_base + uint(acc_path[i]);
    const size_t s_off = ((size_t)src_r * 2u + (size_t)h) * 256u + tid;
    const size_t d_off = ((size_t)(dst_row0 + i) * 2u + (size_t)h) * 256u + tid;
    dst_k[d_off] = src_k[s_off];
    dst_v[d_off] = src_v[s_off];
}

// Promote `count` (<16) trailing rows from head-major BF16 k_slab/v_slab into paged
// tail buffers: spatial at [0..count), Hadamard-rotated at [rot_row0..rot_row0+count).
// Grid: (2, count, 1), TG: (256, 1, 1).
kernel void q4_paged_promote_tail(
    const device bfloat* k_slab [[buffer(0)]], const device bfloat* v_slab [[buffer(1)]],
    device bfloat* tail_k [[buffer(2)]], device bfloat* tail_v [[buffer(3)]],
    constant uint* params [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    const uint h = tgid.x, r = tgid.y;
    const uint base_row = params[0], count = params[1], kv_cap = params[2], rot_row0 = params[3];
    if (h >= 2u || r >= count) return;
    const size_t s_off = ((size_t)h * (size_t)kv_cap + (size_t)(base_row + r)) * 256u + tid;
    const size_t d_sp = ((size_t)r * 2u + (size_t)h) * 256u + tid;
    const size_t d_rot = ((size_t)(rot_row0 + r) * 2u + (size_t)h) * 256u + tid;
    const bfloat kv = k_slab[s_off];
    const bfloat vv = v_slab[s_off];
    tail_k[d_sp] = kv;
    tail_v[d_sp] = vv;
    threadgroup float wbuf[256];
    wbuf[tid] = float(kv);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dmlx_wht256_tg(wbuf, tid);
    tail_k[d_rot] = bfloat(wbuf[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    wbuf[tid] = float(vv);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dmlx_wht256_tg(wbuf, tid);
    tail_v[d_rot] = bfloat(wbuf[tid]);
}

// GPU QSA Block Builder (replaces CPU appendQsaRawK): reduces 4 raw_k rows -> RMSNorm * knorm -> block_k.
// Grid: (n_new_blocks, 1, 1), TG: (128, 1, 1).
kernel void q4_qsa_build_blocks(
    const device bfloat* raw_k [[buffer(0)]],
    const device float* pending_k [[buffer(1)]],
    const device float* knorm_f32 [[buffer(2)]],
    device bfloat* block_k [[buffer(3)]],
    constant uint* params [[buffer(4)]],
    constant float& rms_eps [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    const uint bi = tgid;
    const uint n_new = params[0], prev_pend = params[1], prev_ncomp = params[2], cap = params[3];
    if (bi >= n_new) return;
    const uint dst_blk = prev_ncomp + bi;
    if (dst_blk >= cap) return;
    float sum = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint g = bi * 4u + j;
        const float v = (g < prev_pend)
            ? pending_k[g * 128u + tid]
            : float(raw_k[(g - prev_pend) * 128u + tid]);
        sum += v;
    }
    const float m = sum * 0.25f;
    threadgroup float red[4];
    const float sq = simd_sum(m * m);
    if ((tid & 31u) == 0u) red[tid >> 5u] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_sq = red[0] + red[1] + red[2] + red[3];
    const float inv_rms = rsqrt(tot_sq * 0.0078125f + rms_eps);
    block_k[(size_t)dst_blk * 128u + tid] = bfloat(m * inv_rms * knorm_f32[tid]);
}

// Persist trailing 0..3 raw_k rows into pending_k[0..3, 128] after q4_qsa_build_blocks.
// Grid: (1, 1, 1), TG: (128, 1, 1).
kernel void q4_qsa_save_pending(
    const device bfloat* raw_k [[buffer(0)]],
    device float* pending_k [[buffer(1)]],
    constant uint* params [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint n_rows = params[0], prev_pend = params[1];
    const uint total = prev_pend + n_rows;
    const uint n_new = total >> 2u;
    const uint new_pend = total & 3u;
    if (n_new == 0u) {
        for (uint r = 0u; r < n_rows; ++r) {
            pending_k[(prev_pend + r) * 128u + tid] = float(raw_k[r * 128u + tid]);
        }
    } else {
        const uint start_r = n_new * 4u - prev_pend;
        for (uint r = 0u; r < new_pend; ++r) {
            pending_k[r * 128u + tid] = float(raw_k[(start_r + r) * 128u + tid]);
        }
    }
}

// Build 2-level B=64 QSA Super-Boxes (center, radius) in BF16 for >64K (256K-1M) selection.
// Grid: (n_dirty_supers, 1, 1), TG: (128, 1, 1).
kernel void q4_qsa_build_super_boxes(
    const device bfloat* block_k [[buffer(0)]],
    device bfloat* super_cr [[buffer(1)]],
    constant uint* params [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    const uint start_sup = params[0], n_sup = params[1], n_complete = params[2];
    if (tgid >= n_sup) return;
    const uint s_idx = start_sup + tgid;
    const uint b0 = s_idx * 64u;
    const uint b1 = min(b0 + 64u, n_complete);
    if (b0 >= b1) return;
    float mn = 1e38f, mx = -1e38f;
    for (uint b = b0; b < b1; ++b) {
        const float v = float(block_k[(size_t)b * 128u + tid]);
        mn = min(mn, v);
        mx = max(mx, v);
    }
    const float c = 0.5f * (mx + mn);
    const float r = 0.5f * (mx - mn) + 1e-4f;
    super_cr[((size_t)s_idx * 2u + 0u) * 128u + tid] = bfloat(c);
    super_cr[((size_t)s_idx * 2u + 1u) * 128u + tid] = bfloat(r);
}

// Stage 1 (>64K): Score Super-Boxes with exact ReLU upper bound sum_{h=0..3} max(0, q*c + |q|*r).
// Grid: ((n_super + 7) / 8, 1, 1), TG: (256, 1, 1).
kernel void q4_qsa_super_scores(
    const device float* q_idx [[buffer(0)]],
    const device bfloat* super_cr [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint& n_super [[buffer(3)]],
    constant uint& S [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    const uint sg = tid >> 5u, lane = tid & 31u;
    const uint sb = tgid * 8u + sg;
    if (sb >= n_super) return;
    const device bfloat4* c4 = (const device bfloat4*)(super_cr + ((size_t)sb * 2u + 0u) * 128u + lane * 4u);
    const device bfloat4* r4 = (const device bfloat4*)(super_cr + ((size_t)sb * 2u + 1u) * 128u + lane * 4u);
    const float4 cv = float4(c4[0]);
    const float4 rv = float4(r4[0]);
    for (uint s = 0u; s < S; ++s) {
        float total = 0.0f;
        const device float4* qs4 = (const device float4*)(q_idx + (size_t)s * 512u + lane * 4u);
        #pragma unroll
        for (uint h = 0u; h < 4u; ++h) {
            const float4 qv = qs4[h * 32u];
            const float ub = simd_sum(dot(qv, cv) + dot(abs(qv), rv));
            if (ub > 0.0f) total += ub;
        }
        if (lane == 0u) scores[(size_t)s * (size_t)n_super + (size_t)sb] = total * 0.0883883476f;
    }
}

// Stage 2 (>64K): Score candidate QSA blocks from Top-M Super-Boxes (`n_cand = M_sup * 64 <= 8192`).
// Grid: ((n_cand + 7) / 8, S, 1), TG: (256, 1, 1).
kernel void q4_qsa_block_scores_cand(
    const device float* q_idx [[buffer(0)]],
    const device bfloat* block_k [[buffer(1)]],
    const device int* top_supers [[buffer(2)]],
    device float* scores [[buffer(3)]],
    constant uint* params [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    const uint sg = tid >> 5u, lane = tid & 31u;
    const uint ci = tgid.x * 8u + sg;
    const uint s = tgid.y;
    const uint n_complete = params[0], m_sup = params[1], S = params[2];
    const uint n_cand = m_sup * 64u;
    if (s >= S || ci >= n_cand) return;
    const uint sup_id = uint(top_supers[(size_t)s * (size_t)m_sup + (ci >> 6u)]);
    const uint blk = sup_id * 64u + (ci & 63u);
    if (blk >= n_complete) {
        if (lane == 0u) scores[(size_t)s * (size_t)n_cand + (size_t)ci] = -1e30f;
        return;
    }
    const device bfloat4* bk4 = (const device bfloat4*)(block_k + (size_t)blk * 128u + lane * 4u);
    const float4 kv = float4(bk4[0]);
    const device float4* qs4 = (const device float4*)(q_idx + (size_t)s * 512u + lane * 4u);
    float total = 0.0f;
    #pragma unroll
    for (uint h = 0u; h < 4u; ++h) {
        const float d = simd_sum(dot(qs4[h * 32u], kv));
        if (d > 0.0f) total += d;
    }
    if (lane == 0u) scores[(size_t)s * (size_t)n_cand + (size_t)ci] = total * 0.0883883476f;
}

// Remap local candidate indices `0..n_cand-1` in `top_blocks` back to global QSA block IDs `0..n_complete-1`.
// Grid: (1, S, 1), TG: (256, 1, 1).
kernel void q4_qsa_remap_cand_blocks(
    const device int* top_supers [[buffer(0)]],
    device int* top_blocks [[buffer(1)]],
    constant uint* params [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    const uint s = tgid.y;
    const uint m_sup = params[0], block_topk = params[1], S = params[2];
    if (s >= S) return;
    for (uint bi = tid; bi < block_topk; bi += 256u) {
        const uint local_ci = uint(top_blocks[(size_t)s * (size_t)block_topk + (size_t)bi]);
        const uint sup_id = uint(top_supers[(size_t)s * (size_t)m_sup + (local_ci >> 6u)]);
        top_blocks[(size_t)s * (size_t)block_topk + (size_t)bi] = int(sup_id * 64u + (local_ci & 63u));
    }
}

kernel void q4_qsa_norm_rope(
    const device bfloat* all_proj [[buffer(0)]], const device bfloat* q_norm_w [[buffer(1)]],
    device float* q_idx_out [[buffer(2)]], constant uint& S [[buffer(3)]],
    constant uint& old_kv_len [[buffer(4)]], constant uint& all_proj_cols [[buffer(5)]],
    constant uint& idx_q_off [[buffer(6)]], constant float& rope_theta [[buffer(7)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint d = tid3.x, h = tgid.x, s = tgid.y;
    if (s >= S || h >= 4u) return;
    threadgroup float shared[4], rbuf[64];
    const float nv = q4_norm_rope_head_impl<128u, false>(
        float(all_proj[s * all_proj_cols + idx_q_off + h * 128u + d]), float(q_norm_w[d]),
        d, float(old_kv_len + s), rope_theta, nullptr, shared, rbuf);
    q_idx_out[(s * 4u + h) * 128u + d] = float(bfloat(nv));
}

kernel void q4_qsa_norm_mrope(
    const device bfloat* all_proj [[buffer(0)]], const device bfloat* q_norm_w [[buffer(1)]],
    const device float* mrope_cs [[buffer(2)]], device float* q_idx_out [[buffer(3)]],
    constant uint& S [[buffer(4)]], constant uint& all_proj_cols [[buffer(5)]],
    constant uint& idx_q_off [[buffer(6)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint d = tid3.x, h = tgid.x, s = tgid.y;
    if (s >= S || h >= 4u) return;
    threadgroup float shared[4], rbuf[64];
    const float nv = q4_norm_rope_head_impl<128u, true>(
        float(all_proj[s * all_proj_cols + idx_q_off + h * 128u + d]), float(q_norm_w[d]),
        d, 0.0f, 0.0f, mrope_cs + s * 64u, shared, rbuf);
    q_idx_out[(s * 4u + h) * 128u + d] = float(bfloat(nv));
}

struct Q4FullSdpaTg {
    float4 shared4[8][8];
    float4 tg_p4[8];
    float tg_alpha[8];
    float tg_l[8];
};

inline void q4_sdpa_4tok_update(
    const thread float* qd, thread float* acc,
    float k0, float k1, float k2, float k3, float v0, float v1, float v2, float v3,
    thread float& m_sg, thread float& l_sg, threadgroup Q4FullSdpaTg& tg, uint sg, uint lane
) {
    #pragma unroll
    for (uint q = 0u; q < 8u; ++q) {
        float4 p4 = float4(simd_sum(qd[q] * k0), simd_sum(qd[q] * k1), simd_sum(qd[q] * k2), simd_sum(qd[q] * k3));
        if (lane == 0u) tg.shared4[q][sg] = p4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        float4 v = (lane < 8u) ? tg.shared4[sg][lane] : float4(0.0f);
        float4 sc4 = float4(simd_sum(v.x), simd_sum(v.y), simd_sum(v.z), simd_sum(v.w));
        if (lane == 0u) {
            float m_new = max(m_sg, max(max(sc4.x, sc4.y), max(sc4.z, sc4.w)));
            float alpha = exp(m_sg - m_new);
            float4 p4 = exp(sc4 - m_new);
            l_sg = l_sg * alpha + (p4.x + p4.y + p4.z + p4.w);
            m_sg = m_new;
            tg.tg_alpha[sg] = alpha;
            tg.tg_p4[sg] = p4;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint q = 0u; q < 8u; ++q) {
        float4 p4 = tg.tg_p4[q];
        acc[q] = acc[q] * tg.tg_alpha[q] + p4.x * v0 + p4.y * v1 + p4.z * v2 + p4.w * v3;
    }
}

inline void q4_sdpa_1tok_update(
    const thread float* qd, thread float* acc, float k0, float v0,
    thread float& m_sg, thread float& l_sg, threadgroup Q4FullSdpaTg& tg, uint sg, uint lane
) {
    #pragma unroll
    for (uint q = 0u; q < 8u; ++q) {
        float psum = simd_sum(qd[q] * k0);
        if (lane == 0u) tg.shared4[q][sg].x = psum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        float score = simd_sum((lane < 8u) ? tg.shared4[sg][lane].x : 0.0f);
        if (lane == 0u) {
            float m_new = max(m_sg, score);
            float alpha = exp(m_sg - m_new);
            float p = exp(score - m_new);
            l_sg = l_sg * alpha + p;
            m_sg = m_new;
            tg.tg_alpha[sg] = alpha;
            tg.tg_p4[sg].x = p;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint q = 0u; q < 8u; ++q) acc[q] = acc[q] * tg.tg_alpha[q] + tg.tg_p4[q].x * v0;
}

inline void q4_sdpa_gate_store(
    const thread float* acc, float l_sg, threadgroup Q4FullSdpaTg& tg,
    const device bfloat* all_proj, device bfloat* out,
    uint s, uint all_proj_cols, uint h0, uint d, uint sg, uint lane
) {
    if (lane == 0u) tg.tg_l[sg] = l_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint q = 0u; q < 8u; ++q) {
        const uint h = h0 + q;
        bfloat a_val = bfloat(acc[q] / tg.tg_l[q]);
        bfloat gs = bfloat(1.0f / (1.0f + exp(-float(all_proj[s * all_proj_cols + h * 512u + 256u + d]))));
        out[(s * 16u + h) * 256u + d] = bfloat(float(a_val) * float(gs));
    }
}

inline ulong q4_build_anc_mask(const device int* row_parent, uint s) {
    ulong anc_mask = 0ul;
    int cur = int(s);
    for (uint step = 0u; step < 64u && cur >= 0; ++step) {
        anc_mask |= (1ul << uint(cur));
        cur = row_parent[cur];
    }
    return anc_mask;
}

kernel void q4_full_tree_sdpa_gate(
    const device bfloat* q_in [[buffer(0)]], const device bfloat* k_slab [[buffer(1)]],
    const device bfloat* v_slab [[buffer(2)]], const device bfloat* all_proj [[buffer(3)]],
    const device int* row_parent [[buffer(4)]], device bfloat* out [[buffer(5)]],
    constant uint& S [[buffer(6)]], constant uint& old_kv_len [[buffer(7)]],
    constant uint& kv_cap [[buffer(8)]], constant uint& all_proj_cols [[buffer(9)]],
    const device bfloat* prefix_k_slab [[buffer(10)]], const device bfloat* prefix_v_slab [[buffer(11)]],
    constant uint& prefix_len [[buffer(12)]], constant uint& prefix_cap [[buffer(13)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint d = tid3.x, sg = d >> 5u, lane = d & 31u, hk = tgid.x, s = tgid.y;
    if (s >= S || hk >= 2u) return;
    const uint h0 = hk * 8u;
    float qd[8], acc[8];
    #pragma unroll
    for (uint q = 0u; q < 8u; ++q) { qd[q] = float(q_in[(s * 16u + h0 + q) * 256u + d]) * 0.0625f; acc[q] = 0.0f; }
    const ulong anc_mask = q4_build_anc_mask(row_parent, s);
    const device bfloat* k_base = k_slab + (size_t)hk * kv_cap * 256u;
    const device bfloat* v_base = v_slab + (size_t)hk * kv_cap * 256u;
    const device bfloat* pk_base = prefix_k_slab + (size_t)hk * prefix_cap * 256u;
    const device bfloat* pv_base = prefix_v_slab + (size_t)hk * prefix_cap * 256u;
    threadgroup Q4FullSdpaTg tg;
    float m_sg = -1e38f, l_sg = 0.0f;
    uint pos = 0u;
    for (; pos + 4u <= old_kv_len; pos += 4u) {
        q4_sdpa_4tok_update(qd, acc,
            float(q4_kv_row(pk_base, k_base, prefix_len, pos + 0u)[d]),
            float(q4_kv_row(pk_base, k_base, prefix_len, pos + 1u)[d]),
            float(q4_kv_row(pk_base, k_base, prefix_len, pos + 2u)[d]),
            float(q4_kv_row(pk_base, k_base, prefix_len, pos + 3u)[d]),
            float(q4_kv_row(pv_base, v_base, prefix_len, pos + 0u)[d]),
            float(q4_kv_row(pv_base, v_base, prefix_len, pos + 1u)[d]),
            float(q4_kv_row(pv_base, v_base, prefix_len, pos + 2u)[d]),
            float(q4_kv_row(pv_base, v_base, prefix_len, pos + 3u)[d]),
            m_sg, l_sg, tg, sg, lane);
    }
    for (; pos < old_kv_len + S; ++pos) {
        if (pos >= old_kv_len && ((anc_mask & (1ul << (pos - old_kv_len))) == 0ul)) continue;
        q4_sdpa_1tok_update(qd, acc,
            float(q4_kv_row(pk_base, k_base, prefix_len, pos)[d]),
            float(q4_kv_row(pv_base, v_base, prefix_len, pos)[d]),
            m_sg, l_sg, tg, sg, lane);
    }
    q4_sdpa_gate_store(acc, l_sg, tg, all_proj, out, s, all_proj_cols, h0, d, sg, lane);
}

kernel void q4_full_prefill_sdpa_gate(
    const device bfloat* q_in [[buffer(0)]], const device bfloat* k_slab [[buffer(1)]],
    const device bfloat* v_slab [[buffer(2)]], const device bfloat* all_proj [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant uint& S [[buffer(5)]],
    constant uint& old_kv_len [[buffer(6)]], constant uint& kv_cap [[buffer(7)]],
    constant uint& all_proj_cols [[buffer(8)]],
    const device bfloat* prefix_k_slab [[buffer(9)]], const device bfloat* prefix_v_slab [[buffer(10)]],
    constant uint& prefix_len [[buffer(11)]], constant uint& prefix_cap [[buffer(12)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint d = tid3.x, sg = d >> 5u, lane = d & 31u, hk = tgid.x, s = tgid.y;
    if (s >= S || hk >= 2u) return;
    const uint h0 = hk * 8u;
    float qd[8], acc[8];
    #pragma unroll
    for (uint q = 0u; q < 8u; ++q) { qd[q] = float(q_in[(s * 16u + h0 + q) * 256u + d]) * 0.0625f; acc[q] = 0.0f; }
    const device bfloat* k_base = k_slab + (size_t)hk * kv_cap * 256u;
    const device bfloat* v_base = v_slab + (size_t)hk * kv_cap * 256u;
    const device bfloat* pk_base = prefix_k_slab + (size_t)hk * prefix_cap * 256u;
    const device bfloat* pv_base = prefix_v_slab + (size_t)hk * prefix_cap * 256u;
    const uint causal_len = old_kv_len + s + 1u;
    threadgroup Q4FullSdpaTg tg;
    float m_sg = -1e38f, l_sg = 0.0f;
    uint pos = 0u;
    for (; pos + 4u <= causal_len; pos += 4u) {
        q4_sdpa_4tok_update(qd, acc,
            float(q4_kv_row(pk_base, k_base, prefix_len, pos + 0u)[d]),
            float(q4_kv_row(pk_base, k_base, prefix_len, pos + 1u)[d]),
            float(q4_kv_row(pk_base, k_base, prefix_len, pos + 2u)[d]),
            float(q4_kv_row(pk_base, k_base, prefix_len, pos + 3u)[d]),
            float(q4_kv_row(pv_base, v_base, prefix_len, pos + 0u)[d]),
            float(q4_kv_row(pv_base, v_base, prefix_len, pos + 1u)[d]),
            float(q4_kv_row(pv_base, v_base, prefix_len, pos + 2u)[d]),
            float(q4_kv_row(pv_base, v_base, prefix_len, pos + 3u)[d]),
            m_sg, l_sg, tg, sg, lane);
    }
    for (; pos < causal_len; ++pos) {
        q4_sdpa_1tok_update(qd, acc,
            float(q4_kv_row(pk_base, k_base, prefix_len, pos)[d]),
            float(q4_kv_row(pv_base, v_base, prefix_len, pos)[d]),
            m_sg, l_sg, tg, sg, lane);
    }
    q4_sdpa_gate_store(acc, l_sg, tg, all_proj, out, s, all_proj_cols, h0, d, sg, lane);
}

// QSA Stage 2: Score complete blocks [S, n_complete] = sum_{h=0..3} relu(dot(q_idx[s,h], block_k[b])) / sqrt(128)
// Reads block_k[b] ONCE and scores all S tokens in registers (8x less block_k traffic).
kernel void q4_qsa_block_scores(
    const device float* q_idx [[buffer(0)]],
    const device bfloat* block_k [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint& n_complete [[buffer(3)]],
    constant uint& S [[buffer(4)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint b = tgid.x * 8u + sg;
    if (b >= n_complete) return;

    const device bfloat4* bk4 = (const device bfloat4*)(block_k + (size_t)b * 128u + lane * 4u);
    const float4 kv = float4(bk4[0]);

    for (uint s = 0u; s < S; ++s) {
        float total = 0.0f;
        const device float4* qs4 = (const device float4*)(q_idx + (size_t)s * 512u + lane * 4u);
        #pragma unroll
        for (uint h = 0u; h < 4u; ++h) {
            const float4 qv = qs4[h * 32u];
            float d = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
            d = simd_sum(d);
            if (d > 0.0f) total += d;
        }
        if (lane == 0u) {
            scores[(size_t)s * (size_t)n_complete + (size_t)b] = total * 0.0883883476f; // 1/sqrt(128)
        }
    }
}

kernel void q4_qsa_topk_blocks(
    const device float* scores [[buffer(0)]],
    device int* top_blocks [[buffer(1)]],
    constant uint& n_complete [[buffer(2)]],
    constant uint& block_topk [[buffer(3)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    threadgroup DmlxRadixTopkScratch sc;
    dmlx_radix_topk_blocks_impl(scores, top_blocks, n_complete, block_topk, tid3.x, tgid.y, sc);
}

// Shared zero-barrier bfloat4 split-K online softmax update helpers (2 Q-heads/SG).
inline void q4_split_4tok_softmax(
    const thread float* sc0, const thread float* sc1,
    thread float& m0, thread float& l0, thread float& m1, thread float& l1,
    thread float& alpha0, thread float4& p0, thread float& alpha1, thread float4& p1
) {
    const float mn0 = max(m0, max(max(sc0[0], sc0[1]), max(sc0[2], sc0[3])));
    alpha0 = exp(m0 - mn0);
    p0 = float4(exp(sc0[0] - mn0), exp(sc0[1] - mn0), exp(sc0[2] - mn0), exp(sc0[3] - mn0));
    l0 = l0 * alpha0 + (p0.x + p0.y + p0.z + p0.w);
    m0 = mn0;

    const float mn1 = max(m1, max(max(sc1[0], sc1[1]), max(sc1[2], sc1[3])));
    alpha1 = exp(m1 - mn1);
    p1 = float4(exp(sc1[0] - mn1), exp(sc1[1] - mn1), exp(sc1[2] - mn1), exp(sc1[3] - mn1));
    l1 = l1 * alpha1 + (p1.x + p1.y + p1.z + p1.w);
    m1 = mn1;
}

inline void q4_split_1tok_update(
    float4 q0a, float4 q0b, float4 q1a, float4 q1b,
    const device bfloat* krow, const device bfloat* vrow, uint d0,
    thread float& m0, thread float& l0, thread float& m1, thread float& l1,
    thread float4& acc0a, thread float4& acc0b, thread float4& acc1a, thread float4& acc1b
) {
    const device bfloat4* kp = (const device bfloat4*)(krow + d0);
    const float4 ka = float4(kp[0]), kb = float4(kp[1]);
    const float s0 = simd_sum(dot(q0a, ka) + dot(q0b, kb));
    const float s1 = simd_sum(dot(q1a, ka) + dot(q1b, kb));
    const float mn0 = max(m0, s0);
    const float alpha0 = exp(m0 - mn0), p0 = exp(s0 - mn0);
    l0 = l0 * alpha0 + p0; m0 = mn0;
    const float mn1 = max(m1, s1);
    const float alpha1 = exp(m1 - mn1), p1 = exp(s1 - mn1);
    l1 = l1 * alpha1 + p1; m1 = mn1;
    const device bfloat4* vp = (const device bfloat4*)(vrow + d0);
    const float4 va = float4(vp[0]), vb = float4(vp[1]);
    acc0a = fma(p0, va, acc0a * alpha0); acc0b = fma(p0, vb, acc0b * alpha0);
    acc1a = fma(p1, va, acc1a * alpha1); acc1b = fma(p1, vb, acc1b * alpha1);
}

inline void q4_split_store(
    device float* part_o, device float2* part_ml, uint s, uint h_a, uint h_b, uint sp, uint d0, uint lane,
    float m0, float l0, float m1, float l1, float4 acc0a, float4 acc0b, float4 acc1a, float4 acc1b
) {
    const size_t slot_a = ((size_t)s * 16u + (size_t)h_a) * 8u + (size_t)sp;
    const size_t slot_b = ((size_t)s * 16u + (size_t)h_b) * 8u + (size_t)sp;
    if (lane == 0u) { part_ml[slot_a] = float2(m0, l0); part_ml[slot_b] = float2(m1, l1); }
    device float4* oa = (device float4*)(part_o + slot_a * 256u + d0);
    device float4* ob = (device float4*)(part_o + slot_b * 256u + d0);
    oa[0] = acc0a; oa[1] = acc0b; ob[0] = acc1a; ob[1] = acc1b;
}

inline void q4_paged_hq8_4tok_step(
    float4 q0a, float4 q0b, float4 q1a, float4 q1b,
    const device char* k_blk, const device char* v_blk,
    const device half* block_scales, size_t sc_base, uint t0, uint hk, uint d0,
    thread float& m0, thread float& l0, thread float& m1, thread float& l1,
    thread float4& acc0a, thread float4& acc0b, thread float4& acc1a, thread float4& acc1b
) {
    float sc0[4], sc1[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint t = t0 + j;
        const float ksc = float(block_scales[sc_base + (size_t)t * 2u + hk]);
        const device char4* kp = (const device char4*)(k_blk + (size_t)(t * 2u + hk) * 256u + d0);
        const float4 ka = float4(kp[0]), kb = float4(kp[1]);
        sc0[j] = simd_sum(dot(q0a, ka) + dot(q0b, kb)) * ksc;
        sc1[j] = simd_sum(dot(q1a, ka) + dot(q1b, kb)) * ksc;
    }
    float alpha0, alpha1; float4 p0, p1;
    q4_split_4tok_softmax(sc0, sc1, m0, l0, m1, l1, alpha0, p0, alpha1, p1);
    acc0a *= alpha0; acc0b *= alpha0; acc1a *= alpha1; acc1b *= alpha1;
    const float p0a[4] = { p0.x, p0.y, p0.z, p0.w }, p1a[4] = { p1.x, p1.y, p1.z, p1.w };
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint t = t0 + j;
        const float vsc = float(block_scales[sc_base + (16u + (size_t)t) * 2u + hk]);
        const device char4* vp = (const device char4*)(v_blk + (size_t)(t * 2u + hk) * 256u + d0);
        const float4 va = float4(vp[0]), vb = float4(vp[1]);
        acc0a = fma(p0a[j] * vsc, va, acc0a); acc0b = fma(p0a[j] * vsc, vb, acc0b);
        acc1a = fma(p1a[j] * vsc, va, acc1a); acc1b = fma(p1a[j] * vsc, vb, acc1b);
    }
}

kernel void q4_full_qsa_tree_sdpa_split(
    const device bfloat* q_in [[buffer(0)]], const device bfloat* k_slab [[buffer(1)]],
    const device bfloat* v_slab [[buffer(2)]], const device int* row_parent [[buffer(3)]],
    const device int* top_blocks [[buffer(4)]], device float* part_o [[buffer(5)]],
    device float2* part_ml [[buffer(6)]], constant uint& S [[buffer(7)]],
    constant uint& old_kv_len [[buffer(8)]], constant uint& kv_cap [[buffer(9)]],
    constant uint& n_complete [[buffer(10)]], constant uint& block_topk [[buffer(11)]],
    const device bfloat* prefix_k_slab [[buffer(12)]], const device bfloat* prefix_v_slab [[buffer(13)]],
    constant uint& prefix_len [[buffer(14)]], constant uint& prefix_cap [[buffer(15)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint sg = tid3.x >> 5u, lane = tid3.x & 31u, d0 = lane * 8u;
    const uint hk = tgid.x, s = tgid.y, sp = tgid.z;
    if (s >= S || hk >= 2u || sp >= 8u) return;
    const uint h_a = hk * 8u + sg * 2u, h_b = h_a + 1u;
    const device bfloat4* qa_ptr = (const device bfloat4*)(q_in + (s * 16u + h_a) * 256u + d0);
    const device bfloat4* qb_ptr = (const device bfloat4*)(q_in + (s * 16u + h_b) * 256u + d0);
    const float4 q0a = float4(qa_ptr[0]) * 0.0625f, q0b = float4(qa_ptr[1]) * 0.0625f;
    const float4 q1a = float4(qb_ptr[0]) * 0.0625f, q1b = float4(qb_ptr[1]) * 0.0625f;
    float4 acc0a = float4(0.0f), acc0b = float4(0.0f), acc1a = float4(0.0f), acc1b = float4(0.0f);
    const device bfloat* k_base = k_slab + (size_t)hk * kv_cap * 256u;
    const device bfloat* v_base = v_slab + (size_t)hk * kv_cap * 256u;
    const device bfloat* pk_base = prefix_k_slab + (size_t)hk * prefix_cap * 256u;
    const device bfloat* pv_base = prefix_v_slab + (size_t)hk * prefix_cap * 256u;
    const device int* tb = top_blocks + (size_t)s * (size_t)block_topk;
    const bool no_pref = (prefix_len == 0u);
    float m0 = -1e38f, l0 = 0.0f, m1 = -1e38f, l1 = 0.0f;

    const uint b_start = (sp * block_topk) >> 3u, b_end = ((sp + 1u) * block_topk) >> 3u;
    for (uint bi = b_start; bi < b_end; ++bi) {
        const uint pos = (uint)tb[bi] * 4u;
        float sc0[4], sc1[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const device bfloat* krow = no_pref ? (k_base + (size_t)(pos + j) * 256u) : q4_kv_row(pk_base, k_base, prefix_len, pos + j);
            const device bfloat4* kp = (const device bfloat4*)(krow + d0);
            float4 ka = float4(kp[0]), kb = float4(kp[1]);
            sc0[j] = simd_sum(dot(q0a, ka) + dot(q0b, kb));
            sc1[j] = simd_sum(dot(q1a, ka) + dot(q1b, kb));
        }
        float alpha0, alpha1; float4 p0, p1;
        q4_split_4tok_softmax(sc0, sc1, m0, l0, m1, l1, alpha0, p0, alpha1, p1);
        acc0a *= alpha0; acc0b *= alpha0; acc1a *= alpha1; acc1b *= alpha1;
        float p0a[4] = { p0.x, p0.y, p0.z, p0.w }, p1a[4] = { p1.x, p1.y, p1.z, p1.w };
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const device bfloat* vrow = no_pref ? (v_base + (size_t)(pos + j) * 256u) : q4_kv_row(pv_base, v_base, prefix_len, pos + j);
            const device bfloat4* vp = (const device bfloat4*)(vrow + d0);
            float4 va = float4(vp[0]), vb = float4(vp[1]);
            acc0a = fma(p0a[j], va, acc0a); acc0b = fma(p0a[j], vb, acc0b);
            acc1a = fma(p1a[j], va, acc1a); acc1b = fma(p1a[j], vb, acc1b);
        }
    }
    if (sp == 7u) {
        const ulong anc_mask = q4_build_anc_mask(row_parent, s);
        for (uint pos = n_complete * 4u; pos < old_kv_len + S; ++pos) {
            if (pos >= old_kv_len && ((anc_mask & (1ul << (pos - old_kv_len))) == 0ul)) continue;
            const device bfloat* krow = no_pref ? (k_base + (size_t)pos * 256u) : q4_kv_row(pk_base, k_base, prefix_len, pos);
            const device bfloat* vrow = no_pref ? (v_base + (size_t)pos * 256u) : q4_kv_row(pv_base, v_base, prefix_len, pos);
            q4_split_1tok_update(q0a, q0b, q1a, q1b, krow, vrow, d0, m0, l0, m1, l1, acc0a, acc0b, acc1a, acc1b);
        }
    }
    q4_split_store(part_o, part_ml, s, h_a, h_b, sp, d0, lane, m0, l0, m1, l1, acc0a, acc0b, acc1a, acc1b);
}

kernel void q4_full_dense_tree_sdpa_split(
    const device bfloat* q_in [[buffer(0)]], const device bfloat* k_slab [[buffer(1)]],
    const device bfloat* v_slab [[buffer(2)]], const device int* row_parent [[buffer(3)]],
    device float* part_o [[buffer(4)]], device float2* part_ml [[buffer(5)]],
    constant uint& S [[buffer(6)]], constant uint& old_kv_len [[buffer(7)]],
    constant uint& kv_cap [[buffer(8)]],
    const device bfloat* prefix_k_slab [[buffer(9)]], const device bfloat* prefix_v_slab [[buffer(10)]],
    constant uint& prefix_len [[buffer(11)]], constant uint& prefix_cap [[buffer(12)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint sg = tid3.x >> 5u, lane = tid3.x & 31u, d0 = lane * 8u;
    const uint hk = tgid.x, s = tgid.y, sp = tgid.z;
    if (s >= S || hk >= 2u || sp >= 8u) return;
    const uint h_a = hk * 8u + sg * 2u, h_b = h_a + 1u;
    const device bfloat4* qa_ptr = (const device bfloat4*)(q_in + (s * 16u + h_a) * 256u + d0);
    const device bfloat4* qb_ptr = (const device bfloat4*)(q_in + (s * 16u + h_b) * 256u + d0);
    const float4 q0a = float4(qa_ptr[0]) * 0.0625f, q0b = float4(qa_ptr[1]) * 0.0625f;
    const float4 q1a = float4(qb_ptr[0]) * 0.0625f, q1b = float4(qb_ptr[1]) * 0.0625f;
    float4 acc0a = float4(0.0f), acc0b = float4(0.0f), acc1a = float4(0.0f), acc1b = float4(0.0f);
    const device bfloat* k_base = k_slab + (size_t)hk * kv_cap * 256u;
    const device bfloat* v_base = v_slab + (size_t)hk * kv_cap * 256u;
    const device bfloat* pk_base = prefix_k_slab + (size_t)hk * prefix_cap * 256u;
    const device bfloat* pv_base = prefix_v_slab + (size_t)hk * prefix_cap * 256u;
    float m0 = -1e38f, l0 = 0.0f, m1 = -1e38f, l1 = 0.0f;

    const uint p_start = (sp * old_kv_len) >> 3u, p_end = ((sp + 1u) * old_kv_len) >> 3u;
    uint pos = p_start;
    for (; pos + 4u <= p_end; pos += 4u) {
        float sc0[4], sc1[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const device bfloat4* kp = (const device bfloat4*)(q4_kv_row(pk_base, k_base, prefix_len, pos + j) + d0);
            float4 ka = float4(kp[0]), kb = float4(kp[1]);
            sc0[j] = simd_sum(dot(q0a, ka) + dot(q0b, kb));
            sc1[j] = simd_sum(dot(q1a, ka) + dot(q1b, kb));
        }
        float alpha0, alpha1; float4 p0, p1;
        q4_split_4tok_softmax(sc0, sc1, m0, l0, m1, l1, alpha0, p0, alpha1, p1);
        acc0a *= alpha0; acc0b *= alpha0; acc1a *= alpha1; acc1b *= alpha1;
        float p0a[4] = { p0.x, p0.y, p0.z, p0.w }, p1a[4] = { p1.x, p1.y, p1.z, p1.w };
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const device bfloat4* vp = (const device bfloat4*)(q4_kv_row(pv_base, v_base, prefix_len, pos + j) + d0);
            float4 va = float4(vp[0]), vb = float4(vp[1]);
            acc0a = fma(p0a[j], va, acc0a); acc0b = fma(p0a[j], vb, acc0b);
            acc1a = fma(p1a[j], va, acc1a); acc1b = fma(p1a[j], vb, acc1b);
        }
    }
    for (; pos < p_end; ++pos) {
        q4_split_1tok_update(q0a, q0b, q1a, q1b,
            q4_kv_row(pk_base, k_base, prefix_len, pos), q4_kv_row(pv_base, v_base, prefix_len, pos),
            d0, m0, l0, m1, l1, acc0a, acc0b, acc1a, acc1b);
    }
    if (sp == 7u) {
        const ulong anc_mask = q4_build_anc_mask(row_parent, s);
        for (uint tpos = old_kv_len; tpos < old_kv_len + S; ++tpos) {
            if ((anc_mask & (1ul << (tpos - old_kv_len))) == 0ul) continue;
            q4_split_1tok_update(q0a, q0b, q1a, q1b,
                q4_kv_row(pk_base, k_base, prefix_len, tpos), q4_kv_row(pv_base, v_base, prefix_len, tpos),
                d0, m0, l0, m1, l1, acc0a, acc0b, acc1a, acc1b);
        }
    }
    q4_split_store(part_o, part_ml, s, h_a, h_b, sp, d0, lane, m0, l0, m1, l1, acc0a, acc0b, acc1a, acc1b);
}

// Unified Split-K (NSPLIT=8) Paged Hadamard-Q8 SDPA for Qwen4 (dense or QSA sparse,
// causal prefill or tree verify) directly reading PagedKvStore 16 KiB-aligned chunks.
// Grid: (2 kv_heads, S, 8 splits), TG: (128, 1, 1).
kernel void q4_full_sdpa_split_paged_hq8(
    const device bfloat* q_rot [[buffer(0)]],
    const device DmlxKvChunkPtr* chunks [[buffer(1)]],
    const device uint* slot_table [[buffer(2)]],
    const device half* block_scales [[buffer(3)]],
    const device bfloat* tail_k_rot [[buffer(4)]],
    const device bfloat* tail_v_rot [[buffer(5)]],
    const device int* row_parent [[buffer(6)]],
    const device int* top_blocks [[buffer(7)]],
    device float* part_o [[buffer(8)]],
    device float2* part_ml [[buffer(9)]],
    constant uint* params [[buffer(10)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint sg = tid3.x >> 5u, lane = tid3.x & 31u, d0 = lane * 8u;
    const uint hk = tgid.x, s = tgid.y, sp = tgid.z;
    const uint S = params[0], n_phys_blocks = params[1], block_topk = params[2];
    const uint is_sparse = params[3], is_tree = params[4], tail_len = params[5];
    if (s >= S || hk >= 2u || sp >= 8u) return;

    const uint h_a = hk * 8u + sg * 2u, h_b = h_a + 1u;
    const device bfloat4* qa_ptr = (const device bfloat4*)(q_rot + (s * 16u + h_a) * 256u + d0);
    const device bfloat4* qb_ptr = (const device bfloat4*)(q_rot + (s * 16u + h_b) * 256u + d0);
    const float4 q0a = float4(qa_ptr[0]) * 0.0625f, q0b = float4(qa_ptr[1]) * 0.0625f;
    const float4 q1a = float4(qb_ptr[0]) * 0.0625f, q1b = float4(qb_ptr[1]) * 0.0625f;
    float4 acc0a = float4(0.0f), acc0b = float4(0.0f), acc1a = float4(0.0f), acc1b = float4(0.0f);
    float m0 = -1e38f, l0 = 0.0f, m1 = -1e38f, l1 = 0.0f;

    if (is_sparse != 0u) {
        const device int* tb = top_blocks + (size_t)s * (size_t)block_topk;
        const uint b_start = (sp * block_topk) >> 3u, b_end = ((sp + 1u) * block_topk) >> 3u;
        for (uint bi = b_start; bi < b_end; ++bi) {
            const uint qsa_blk = uint(tb[bi]);
            const uint pblk = qsa_blk >> 2u;
            if (pblk >= n_phys_blocks) continue;
            const uint phys_slot = slot_table[pblk];
            if (phys_slot == 0xFFFFFFFFu) continue;
            const device uchar* slot_base = chunks[phys_slot >> 6u].data + (size_t)(phys_slot & 63u) * 16384u;
            q4_paged_hq8_4tok_step(q0a, q0b, q1a, q1b,
                (const device char*)slot_base, (const device char*)(slot_base + 8192u),
                block_scales, (size_t)pblk * 64u, (qsa_blk & 3u) * 4u, hk, d0,
                m0, l0, m1, l1, acc0a, acc0b, acc1a, acc1b);
        }
    } else {
        const uint b_start = (sp * n_phys_blocks) >> 3u, b_end = ((sp + 1u) * n_phys_blocks) >> 3u;
        for (uint pblk = b_start; pblk < b_end; ++pblk) {
            const uint phys_slot = slot_table[pblk];
            if (phys_slot == 0xFFFFFFFFu) continue;
            const device uchar* slot_base = chunks[phys_slot >> 6u].data + (size_t)(phys_slot & 63u) * 16384u;
            const device char* k_blk = (const device char*)slot_base;
            const device char* v_blk = (const device char*)(slot_base + 8192u);
            const size_t sc_base = (size_t)pblk * 64u;
            for (uint sub = 0u; sub < 4u; ++sub) {
                q4_paged_hq8_4tok_step(q0a, q0b, q1a, q1b, k_blk, v_blk, block_scales, sc_base, sub * 4u, hk, d0,
                    m0, l0, m1, l1, acc0a, acc0b, acc1a, acc1b);
            }
        }
    }
    if (sp == 7u) {
        const ulong anc_mask = (is_tree != 0u) ? q4_build_anc_mask(row_parent, s) : 0ul;
        const uint total_tail = tail_len + S;
        for (uint ti = 0u; ti < total_tail; ++ti) {
            if (ti >= tail_len) {
                const uint r = ti - tail_len;
                if (is_tree != 0u) {
                    if ((anc_mask & (1ul << r)) == 0ul) continue;
                } else if (r > s) {
                    continue;
                }
            }
            const size_t t_off = ((size_t)ti * 2u + (size_t)hk) * 256u;
            q4_split_1tok_update(q0a, q0b, q1a, q1b, tail_k_rot + t_off, tail_v_rot + t_off, d0, m0, l0, m1, l1, acc0a, acc0b, acc1a, acc1b);
        }
    }
    q4_split_store(part_o, part_ml, s, h_a, h_b, sp, d0, lane, m0, l0, m1, l1, acc0a, acc0b, acc1a, acc1b);
}

// ---------------------------------------------------------------------------
// Two-stage Top-K (K <= 64) + Top-P + Keyed Gumbel-Max sampler (Qwen4-only)
// ---------------------------------------------------------------------------
inline bool dmlx_topk_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

inline void dmlx_radix256_find_cut(
    const threadgroup atomic_uint* hist,
    uint need, uint tid, uint lane, uint sg,
    threadgroup uint* sg_tot, threadgroup uint* out_cut_bin, threadgroup uint* out_above
) {
    const uint rev_bin = 255u - tid;
    const uint cnt = atomic_load_explicit(&hist[rev_bin], memory_order_relaxed);
    const uint sg_inc = simd_prefix_inclusive_sum(cnt);
    if (lane == 31u) sg_tot[sg] = sg_inc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint t = (lane < 8u) ? sg_tot[lane] : 0u;
        const uint exc = simd_prefix_exclusive_sum(t);
        if (lane < 8u) sg_tot[lane] = exc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint inc = sg_tot[sg] + sg_inc;
    const uint exc = inc - cnt;
    if (cnt > 0u && exc < need && inc >= need) {
        *out_cut_bin = rev_bin;
        *out_above = exc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void dmlx_sample_topk64_s1(
    const device bfloat* logits [[buffer(0)]],
    device float* cand_val [[buffer(1)]],
    device int* cand_id [[buffer(2)]],
    constant uint& V [[buffer(3)]],
    constant uint& K [[buffer(4)]],
    constant uint& B [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x, lane = tid & 31u, sg = tid >> 5u, blk = tgid.x, row = tgid.y;
    ushort keys[16];
    const uint block_base = blk * 4096u;
    const size_t row_base = (size_t)row * (size_t)V;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint col4 = block_base + ((uint)i * 256u + tid) * 4u;
        if (col4 + 3u < V) {
            const bfloat4 bv = *((const device bfloat4*)(logits + row_base + (size_t)col4));
            keys[i * 4 + 0] = dmlx_bf16_to_sort_key(bv[0]);
            keys[i * 4 + 1] = dmlx_bf16_to_sort_key(bv[1]);
            keys[i * 4 + 2] = dmlx_bf16_to_sort_key(bv[2]);
            keys[i * 4 + 3] = dmlx_bf16_to_sort_key(bv[3]);
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint col = col4 + (uint)j;
                keys[i * 4 + j] = (col < V) ? dmlx_bf16_to_sort_key(logits[row_base + (size_t)col]) : 0x0000u;
            }
        }
    }
    threadgroup atomic_uint hist[256], out_cursor;
    threadgroup uint sg_tot[8], cut_hi, above_hi, cut_lo, above_lo;
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    if (tid == 0u) { cut_hi = 0u; above_hi = 0u; cut_lo = 0u; above_lo = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint col4 = block_base + ((uint)i * 256u + tid) * 4u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (col4 + (uint)j < V) atomic_fetch_add_explicit(&hist[keys[i * 4 + j] >> 8u], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dmlx_radix256_find_cut(hist, K, tid, lane, sg, sg_tot, &cut_hi, &above_hi);
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint target_hi = cut_hi;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint col4 = block_base + ((uint)i * 256u + tid) * 4u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const ushort kv = keys[i * 4 + j];
            if (col4 + (uint)j < V && (uint(kv) >> 8u) == target_hi)
                atomic_fetch_add_explicit(&hist[kv & 0xFFu], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rem_k = (K > above_hi) ? (K - above_hi) : 0u;
    if (rem_k > 0u) dmlx_radix256_find_cut(hist, rem_k, tid, lane, sg, sg_tot, &cut_lo, &above_lo);

    const ushort cut_key = ushort((target_hi << 8u) | cut_lo);
    const size_t out_base = ((size_t)row * (size_t)B + (size_t)blk) * (size_t)K;
    if (tid == 0u) atomic_store_explicit(&out_cursor, 0u, memory_order_relaxed);
    if (tid < K) { cand_val[out_base + tid] = -INFINITY; cand_id[out_base + tid] = 0x7fffffff; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint col4 = block_base + ((uint)i * 256u + tid) * 4u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint col = col4 + (uint)j;
            if (col < V && keys[i * 4 + j] > cut_key) {
                const uint dst = atomic_fetch_add_explicit(&out_cursor, 1u, memory_order_relaxed);
                if (dst < K) {
                    cand_val[out_base + dst] = float(logits[row_base + (size_t)col]);
                    cand_id[out_base + dst] = (int)col;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint eq_written = min(atomic_load_explicit(&out_cursor, memory_order_relaxed), K);
    uint eq_left = (K > eq_written) ? (K - eq_written) : 0u;
    for (int i = 0; i < 4 && eq_left > 0u; ++i) {
        const uint col4 = block_base + ((uint)i * 256u + tid) * 4u;
        uint c_eq = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) if (col4 + (uint)j < V && keys[i * 4 + j] == cut_key) c_eq++;
        const uint sg_inc = simd_prefix_inclusive_sum(c_eq);
        if (lane == 31u) sg_tot[sg] = sg_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint t = (lane < 8u) ? sg_tot[lane] : 0u;
            const uint exc = simd_prefix_exclusive_sum(t);
            if (lane < 8u) sg_tot[lane] = exc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pos = sg_tot[sg] + (sg_inc - c_eq);
        if (c_eq > 0u && pos < eq_left) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint col = col4 + (uint)j;
                if (col < V && keys[i * 4 + j] == cut_key && pos < eq_left) {
                    cand_val[out_base + eq_written + pos] = float(logits[row_base + (size_t)col]);
                    cand_id[out_base + eq_written + pos] = (int)col;
                    pos++;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 255u) sg_tot[0] = sg_tot[7] + sg_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint used = min(sg_tot[0], eq_left);
        eq_written += used;
        eq_left -= used;
    }
}

struct Q4SampleTopk64S2Scratch {
    atomic_uint hist[256];
    atomic_uint out_cursor;
    uint sg_tot[8];
    uint cut_hi;
    uint above_hi;
    uint cut_lo;
    uint above_lo;
    float top_val[64];
    int top_id[64];
};

template <bool WITH_REJECT>
inline void q4_sample_topk64_s2_impl(
    const device float* cand_val, const device int* cand_id, const device uint* positions,
    device int* out_ids, uint N, uint K, float inv_temp, float top_p, ulong seed,
    constant DmlxRejectRow* rej, uint tid, uint row,
    threadgroup Q4SampleTopk64S2Scratch& sc
) {
    const uint lane = tid & 31u, sg = tid >> 5u;
    float vals[16]; int ids[16]; ushort keys[16];
    const size_t in_base = (size_t)row * (size_t)N;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint col = (uint)i * 256u + tid;
        if (col < N) {
            const float v = cand_val[in_base + col];
            const int id = cand_id[in_base + col];
            vals[i] = v; ids[i] = id;
            keys[i] = (id != 0x7fffffff) ? dmlx_bf16_to_sort_key(bfloat(v)) : 0x0000u;
        } else {
            vals[i] = -INFINITY; ids[i] = 0x7fffffff; keys[i] = 0x0000u;
        }
    }
    atomic_store_explicit(&sc.hist[tid], 0u, memory_order_relaxed);
    if (tid == 0u) { sc.cut_hi = 0u; sc.above_hi = 0u; sc.cut_lo = 0u; sc.above_lo = 0u; atomic_store_explicit(&sc.out_cursor, 0u, memory_order_relaxed); }
    if (tid < 64u) { sc.top_val[tid] = -INFINITY; sc.top_id[tid] = 0x7fffffff; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int i = 0; i < 16; ++i) if (ids[i] != 0x7fffffff) atomic_fetch_add_explicit(&sc.hist[keys[i] >> 8u], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dmlx_radix256_find_cut(sc.hist, K, tid, lane, sg, sc.sg_tot, &sc.cut_hi, &sc.above_hi);
    atomic_store_explicit(&sc.hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint target_hi = sc.cut_hi;
    #pragma unroll
    for (int i = 0; i < 16; ++i) if (ids[i] != 0x7fffffff && (uint(keys[i]) >> 8u) == target_hi) atomic_fetch_add_explicit(&sc.hist[keys[i] & 0xFFu], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rem_k = (K > sc.above_hi) ? (K - sc.above_hi) : 0u;
    if (rem_k > 0u) dmlx_radix256_find_cut(sc.hist, rem_k, tid, lane, sg, sc.sg_tot, &sc.cut_lo, &sc.above_lo);

    const ushort cut_key = ushort((target_hi << 8u) | sc.cut_lo);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (ids[i] != 0x7fffffff && keys[i] > cut_key) {
            const uint dst = atomic_fetch_add_explicit(&sc.out_cursor, 1u, memory_order_relaxed);
            if (dst < K) { sc.top_val[dst] = vals[i]; sc.top_id[dst] = ids[i]; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint eq_written = min(atomic_load_explicit(&sc.out_cursor, memory_order_relaxed), K);
    uint eq_left = (K > eq_written) ? (K - eq_written) : 0u;
    for (int i = 0; i < 16 && eq_left > 0u; ++i) {
        const uint c_eq = (ids[i] != 0x7fffffff && keys[i] == cut_key) ? 1u : 0u;
        const uint sg_inc = simd_prefix_inclusive_sum(c_eq);
        if (lane == 31u) sc.sg_tot[sg] = sg_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint t = (lane < 8u) ? sc.sg_tot[lane] : 0u;
            const uint exc = simd_prefix_exclusive_sum(t);
            if (lane < 8u) sc.sg_tot[lane] = exc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pos = sc.sg_tot[sg] + (sg_inc - c_eq);
        if (c_eq != 0u && pos < eq_left) { sc.top_val[eq_written + pos] = vals[i]; sc.top_id[eq_written + pos] = ids[i]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 255u) sc.sg_tot[0] = sc.sg_tot[7] + sg_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint used = min(sc.sg_tot[0], eq_left);
        eq_written += used; eq_left -= used;
    }
    if (tid == 0u) {
        for (uint i = 1u; i < K; ++i) {
            const float kv = sc.top_val[i]; const int ki = sc.top_id[i]; uint j = i;
            while (j > 0u && dmlx_topk_better(kv, ki, sc.top_val[j - 1u], sc.top_id[j - 1u])) {
                sc.top_val[j] = sc.top_val[j - 1u]; sc.top_id[j] = sc.top_id[j - 1u]; j--;
            }
            sc.top_val[j] = kv; sc.top_id[j] = ki;
        }
        float scaled[64], lp[64]; bool keep[64];
        float max_s = -INFINITY;
        for (uint j = 0u; j < K; ++j) { const float s = sc.top_val[j] * inv_temp; scaled[j] = s; if (s > max_s) max_s = s; }
        float sum_e = 0.0f;
        for (uint j = 0u; j < K; ++j) sum_e += exp(scaled[j] - max_s);
        const float lse = max_s + log(sum_e);
        float prev_cum = 0.0f, nuc_max = -INFINITY;
        for (uint j = 0u; j < K; ++j) {
            lp[j] = scaled[j] - lse;
            const float p = exp(lp[j]);
            const bool k_flag = (top_p < 1.0f) ? (prev_cum <= top_p) : true;
            keep[j] = k_flag;
            if (k_flag && lp[j] > nuc_max) nuc_max = lp[j];
            prev_cum += p;
        }
        float nuc_sum = 0.0f;
        for (uint j = 0u; j < K; ++j) if (keep[j]) nuc_sum += exp(lp[j] - nuc_max);
        const float nuc_lse = nuc_max + log(nuc_sum);
        if (WITH_REJECT && rej[row].active != 0u) {
            int kept_id[64]; float kept_prob[64]; uint M = 0u;
            for (uint j = 0u; j < K; ++j) {
                if (keep[j]) { kept_id[M] = sc.top_id[j]; kept_prob[M] = exp(lp[j] - nuc_lse); M++; }
            }
            out_ids[row] = dmlx_reject_sample_from_topk(kept_id, kept_prob, M, rej[row]);
            return;
        }
        const uint pos = positions[row];
        float best_s = -INFINITY; int best_tok = sc.top_id[0];
        for (uint j = 0u; j < K; ++j) {
            if (keep[j]) {
                const float nlp = lp[j] - nuc_lse;
                if (nlp > -1e30f) {
                    const int tok = sc.top_id[j];
                    const float g = nlp + dmlx_keyed_gumbel(seed, pos, uint(tok));
                    if (g > best_s) { best_s = g; best_tok = tok; }
                }
            }
        }
        out_ids[row] = best_tok;
    }
}

kernel void dmlx_sample_topk64_s2_keyed(
    const device float* cand_val [[buffer(0)]], const device int* cand_id [[buffer(1)]],
    const device uint* positions [[buffer(2)]], device int* out_ids [[buffer(3)]],
    constant uint& N [[buffer(4)]], constant uint& K [[buffer(5)]],
    constant float& inv_temp [[buffer(6)]], constant float& top_p [[buffer(7)]],
    constant ulong& seed [[buffer(8)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    threadgroup Q4SampleTopk64S2Scratch sc;
    q4_sample_topk64_s2_impl<false>(cand_val, cand_id, positions, out_ids, N, K, inv_temp, top_p, seed, nullptr, tid3.x, tgid.y, sc);
}

kernel void dmlx_sample_topk64_s2_reject(
    const device float* cand_val [[buffer(0)]], const device int* cand_id [[buffer(1)]],
    const device uint* positions [[buffer(2)]], device int* out_ids [[buffer(3)]],
    constant uint& N [[buffer(4)]], constant uint& K [[buffer(5)]],
    constant float& inv_temp [[buffer(6)]], constant float& top_p [[buffer(7)]],
    constant ulong& seed [[buffer(8)]], constant DmlxRejectRow* rej [[buffer(9)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    threadgroup Q4SampleTopk64S2Scratch sc;
    q4_sample_topk64_s2_impl<true>(cand_val, cand_id, positions, out_ids, N, K, inv_temp, top_p, seed, rej, tid3.x, tgid.y, sc);
}

// Hardware FP32 MMA BQ=8 x BK=16 dense split-K tree SDPA for Qwen4 verify (S <= 8, old_kv >= 256).
// All 8 GQA heads (8 simdgroups = 256 threads) x all S<=8 verify rows share ONE cooperative K/V read,
// cutting 2K KV traffic by up to 32x vs scalar per-row q4_full_dense_tree_sdpa_split.
// Grid: (2 kv_heads, 8 splits, 1), TG: (256, 1, 1). Writes exact same part_o / part_ml layout.
kernel void q4_full_dense_tree_sdpa_split_mma(
    const device bfloat* q_in         [[buffer(0)]], // [S, 16, 256]
    const device bfloat* k_slab       [[buffer(1)]], // [2, kv_cap, 256]
    const device bfloat* v_slab       [[buffer(2)]], // [2, kv_cap, 256]
    const device int* row_parent      [[buffer(3)]], // [S]
    device float* part_o              [[buffer(4)]], // [S, 16, 8, 256]
    device float2* part_ml            [[buffer(5)]], // [S, 16, 8]
    constant uint& S                  [[buffer(6)]],
    constant uint& old_kv_len         [[buffer(7)]],
    constant uint& kv_cap             [[buffer(8)]],
    const device bfloat* prefix_k_slab[[buffer(9)]],
    const device bfloat* prefix_v_slab[[buffer(10)]],
    constant uint& prefix_len         [[buffer(11)]],
    constant uint& prefix_cap         [[buffer(12)]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]],
    uint2 tgid                        [[threadgroup_position_in_grid]])
{
    constexpr uint BK = 16u;
    constexpr uint HD = 256u;
    constexpr uint DF = HD / 8u;   // 32
    constexpr uint KT = BK / 8u;   // 2
    constexpr uint LDK = HD + 8u;  // 264
    constexpr uint NT = 256u;
    constexpr uint NV = (BK * (HD / 4u) + NT - 1u) / NT; // 4

    threadgroup bfloat ks[BK * LDK];
    threadgroup bfloat vs[BK * LDK];

    const uint hk = tgid.x;
    const uint sp = tgid.y;
    if (hk >= 2u || sp >= 16u) return;

    const uint h = hk * 8u + sg;
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    const bool row_ok = (fm < S);
    const uint r_clamped = min(fm, S - 1u);

    uint anc_mask = 0u;
    if (sp == 15u && row_ok) {
        int cur = int(fm);
        for (uint step = 0u; step < 8u && cur >= 0; ++step) {
            anc_mask |= (1u << uint(cur));
            cur = row_parent[cur];
        }
    }

    const device bfloat* qrow = q_in + (ulong(r_clamped) * 16u + ulong(h)) * ulong(HD) + fn;
    simdgroup_matrix<float, 8, 8> of[DF];
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < DF; ++d) {
        of[d] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m = -INFINITY;
    float l = 0.0f;

    const device bfloat* k_base = k_slab + ulong(hk) * ulong(kv_cap) * ulong(HD);
    const device bfloat* v_base = v_slab + ulong(hk) * ulong(kv_cap) * ulong(HD);
    const device bfloat* pk_base = prefix_k_slab + ulong(hk) * ulong(prefix_cap) * ulong(HD);
    const device bfloat* pv_base = prefix_v_slab + ulong(hk) * ulong(prefix_cap) * ulong(HD);

    const uint j_start = (sp * old_kv_len) >> 4u;
    const uint j_end = (sp == 15u) ? (old_kv_len + S) : (((sp + 1u) * old_kv_len) >> 4u);
    const float scale = 0.0625f * M_LOG2E_F;

    bfloat4 kpre[NV];
    bfloat4 vpre[NV];
    #pragma clang loop unroll(full)
    for (uint n = 0u; n < NV; ++n) {
        const uint i = tid + n * NT;
        const uint j = j_start + (i / (HD / 4u));
        const bool ok = (i < BK * (HD / 4u)) && (j < j_end);
        const uint col = i % (HD / 4u);
        kpre[n] = ok ? ((const device bfloat4*)q4_kv_row(pk_base, k_base, prefix_len, j))[col] : bfloat4(0);
        vpre[n] = ok ? ((const device bfloat4*)q4_kv_row(pv_base, v_base, prefix_len, j))[col] : bfloat4(0);
    }

    for (uint j0 = j_start; j0 < j_end; j0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < NV; ++n) {
            const uint i = tid + n * NT;
            if (i < BK * (HD / 4u)) {
                const uint row_k = i / (HD / 4u);
                const uint col4 = (i % (HD / 4u)) * 4u;
                *((threadgroup bfloat4*)(ks + row_k * LDK + col4)) = kpre[n];
                *((threadgroup bfloat4*)(vs + row_k * LDK + col4)) = vpre[n];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint jnext = j0 + BK;
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < NV; ++n) {
            const uint i = tid + n * NT;
            const uint j = jnext + (i / (HD / 4u));
            const bool ok = (i < BK * (HD / 4u)) && (j < j_end);
            const uint col = i % (HD / 4u);
            kpre[n] = ok ? ((const device bfloat4*)q4_kv_row(pk_base, k_base, prefix_len, j))[col] : bfloat4(0);
            vpre[n] = ok ? ((const device bfloat4*)q4_kv_row(pv_base, v_base, prefix_len, j))[col] : bfloat4(0);
        }

        simdgroup_matrix<float, 8, 8> sf[KT];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) sf[t] = simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < DF; ++d) {
            simdgroup_matrix<float, 8, 8> qf;
            const bfloat2 qv = *((const device bfloat2*)(qrow + d * 8u));
            qf.thread_elements()[0] = row_ok ? float(qv[0]) : 0.0f;
            qf.thread_elements()[1] = row_ok ? float(qv[1]) : 0.0f;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < KT; ++t) {
                simdgroup_matrix<float, 8, 8> kf;
                const threadgroup bfloat* kp = ks + (t * 8u + fn) * LDK + d * 8u + fm;
                kf.thread_elements()[0] = float(kp[0]);
                kf.thread_elements()[1] = float(kp[LDK]);
                simdgroup_multiply_accumulate(sf[t], qf, kf, sf[t]);
            }
        }

        const bool all_old = (j0 + BK <= old_kv_len) && (j0 + BK <= j_end);
        float tmax = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) {
            #pragma clang loop unroll(full)
            for (uint e = 0u; e < 2u; ++e) {
                const uint kpos = j0 + t * 8u + fn + e;
                bool vis = row_ok && (kpos < j_end);
                if (vis && !all_old && kpos >= old_kv_len) {
                    vis = ((anc_mask & (1u << (kpos - old_kv_len))) != 0u);
                }
                const float v = vis ? sf[t].thread_elements()[e] * scale : -INFINITY;
                sf[t].thread_elements()[e] = v;
                tmax = max(tmax, v);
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
                const float p = valid_m ? fast::exp2(sf[t].thread_elements()[e] - nm) : 0.0f;
                pf[t].thread_elements()[e] = p;
                psum += p;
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
                const bfloat2 vv = *((const threadgroup bfloat2*)(vs + (t * 8u + fm) * LDK + d * 8u + fn));
                vf.thread_elements()[0] = float(vv[0]);
                vf.thread_elements()[1] = float(vv[1]);
                simdgroup_multiply_accumulate(of[d], pf[t], vf, of[d]);
            }
        }
    }

    if (row_ok) {
        const size_t slot = ((size_t)fm * 16u + (size_t)h) * 16u + (size_t)sp;
        if (fn == 0u) {
            part_ml[slot] = float2((m > -1e30f) ? (m * M_LN2_F) : -1e38f, l);
        }
        device float* op = part_o + slot * 256u + fn;
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < DF; ++d) {
            op[d * 8u]      = of[d].thread_elements()[0];
            op[d * 8u + 1u] = of[d].thread_elements()[1];
        }
    }
}



template <uint NSPLIT, bool INV_WHT>
kernel void q4_merge_gate_tpl(
    const device float* part_o [[buffer(0)]], const device float2* part_ml [[buffer(1)]],
    const device bfloat* all_proj [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant uint& S [[buffer(4)]], constant uint& all_proj_cols [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint d = tid3.x, h = tgid.x, s = tgid.y;
    if (s >= S || h >= 16u) return;
    const size_t base_slot = ((size_t)s * 16u + (size_t)h) * NSPLIT;
    float m_max = -1e38f;
    float2 ml[NSPLIT];
    #pragma unroll
    for (uint sp = 0u; sp < NSPLIT; ++sp) { ml[sp] = part_ml[base_slot + sp]; if (ml[sp].x > m_max) m_max = ml[sp].x; }
    float l_tot = 0.0f, o_tot = 0.0f;
    #pragma unroll
    for (uint sp = 0u; sp < NSPLIT; ++sp) {
        const float w = (ml[sp].y > 0.0f) ? exp(ml[sp].x - m_max) : 0.0f;
        l_tot += ml[sp].y * w;
        o_tot += part_o[(base_slot + sp) * 256u + d] * w;
    }
    float a_f = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    if (INV_WHT) {
        threadgroup float wbuf[256];
        wbuf[d] = a_f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dmlx_wht256_tg(wbuf, d);
        a_f = wbuf[d];
    }
    bfloat a_val = bfloat(a_f);
    bfloat gs = bfloat(1.0f / (1.0f + exp(-float(all_proj[s * all_proj_cols + h * 512u + 256u + d]))));
    out[(s * 16u + h) * 256u + d] = bfloat(float(a_val) * float(gs));
}

template [[host_name("q4_full_qsa_tree_sdpa_merge_gate")]] kernel void q4_merge_gate_tpl<8u, false>(
    const device float*, const device float2*, const device bfloat*, device bfloat*, constant uint&, constant uint&, uint3, uint3);
template [[host_name("q4_full_qsa_tree_sdpa_merge_gate_16")]] kernel void q4_merge_gate_tpl<16u, false>(
    const device float*, const device float2*, const device bfloat*, device bfloat*, constant uint&, constant uint&, uint3, uint3);
template [[host_name("q4_full_qsa_tree_sdpa_merge_gate_hq8")]] kernel void q4_merge_gate_tpl<8u, true>(
    const device float*, const device float2*, const device bfloat*, device bfloat*, constant uint&, constant uint&, uint3, uint3);

kernel void q4_kv_compact(
    device bfloat* k_slab [[buffer(0)]], device bfloat* v_slab [[buffer(1)]],
    const device int* acc_path [[buffer(2)]], constant uint& old_kv_len [[buffer(3)]],
    constant uint& kv_cap [[buffer(4)]], constant uint& acc_len [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{ dmlx_kv_compact_bf16_impl<256u, true>(k_slab, v_slab, acc_path, old_kv_len, kv_cap, acc_len, tgid.x, tid3.x); }

kernel void q4_kv_compact_gpu(
    device bfloat* k_slab [[buffer(0)]], device bfloat* v_slab [[buffer(1)]],
    const device int* acc_path [[buffer(2)]], constant uint& old_kv_len [[buffer(3)]],
    constant uint& kv_cap [[buffer(4)]], const device uint* acc_meta [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    if (acc_meta[1] != 0u) return;
    dmlx_kv_compact_bf16_impl<256u, true>(k_slab, v_slab, acc_path, old_kv_len, kv_cap, acc_meta[0], tgid.x, tid3.x);
}

// ---------------------------------------------------------------------------
// 6. MoE: Router BF16 GEMM (M8/M16/M32) + TopK8+Pack + QMV + SG8 + Prefill
// ---------------------------------------------------------------------------
template <uint MT, uint NT, uint NSG>
kernel void q4_router_gemm_tpl(
    const device bfloat* x [[buffer(0)]], const device bfloat* w_t [[buffer(1)]],
    device bfloat* logits [[buffer(2)]], constant uint& S [[buffer(3)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    constexpr uint K_PER_SG = 2048u / NSG;
    const uint tid = tid3.x, sg = tid >> 5u;
    const uint col0 = tgid.x * (NT * 8u);
    const uint m_base = tgid.y * (MT * 8u);
    const uint k_begin = sg * K_PER_SG;
    simdgroup_matrix<float, 8, 8> acc[MT][NT];
    bool has_m[MT];
    #pragma unroll
    for (uint m = 0u; m < MT; ++m) {
        has_m[m] = (m_base + m * 8u) < S;
        #pragma unroll
        for (uint n = 0u; n < NT; ++n) acc[m][n] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint k = k_begin; k < k_begin + K_PER_SG; k += 8u) {
        simdgroup_matrix<bfloat, 8, 8> ma[NT];
        #pragma unroll
        for (uint n = 0u; n < NT; ++n) simdgroup_load(ma[n], w_t + (col0 + n * 8u) * 2048u + k, 2048u);
        #pragma unroll
        for (uint m = 0u; m < MT; ++m) {
            if (MT == 1u || has_m[m]) {
                simdgroup_matrix<bfloat, 8, 8> mb;
                simdgroup_load(mb, x + (size_t)(m_base + m * 8u) * 2048u + k, 2048u, ulong2(0, 0), true);
                #pragma unroll
                for (uint n = 0u; n < NT; ++n) simdgroup_multiply_accumulate(acc[m][n], ma[n], mb, acc[m][n]);
            }
        }
    }
    threadgroup float tg_part[NSG * NT * 64u];
    #pragma unroll
    for (uint m = 0u; m < MT; ++m) {
        if (MT > 1u && !has_m[m]) break;
        if (m > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint n = 0u; n < NT; ++n) simdgroup_store(acc[m][n], &tg_part[(sg * NT + n) * 64u], 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < NT * 64u) {
            const uint tile = tid >> 6u, lt = tid & 63u, r = lt >> 3u, c = lt & 7u;
            const uint row = m_base + m * 8u + c;
            if (row < S) {
                float sum = 0.0f;
                #pragma unroll
                for (uint s_i = 0u; s_i < NSG; ++s_i) sum += tg_part[(s_i * NT + tile) * 64u + lt];
                logits[(size_t)row * 256u + col0 + tile * 8u + r] = bfloat(sum);
            }
        }
    }
}

template [[host_name("q4_router_gemm")]] kernel void q4_router_gemm_tpl<1u, 2u, 4u>(
    const device bfloat*, const device bfloat*, device bfloat*, constant uint&, uint3, uint3);
template [[host_name("q4_router_gemm_m16")]] kernel void q4_router_gemm_tpl<2u, 2u, 4u>(
    const device bfloat*, const device bfloat*, device bfloat*, constant uint&, uint3, uint3);
template [[host_name("q4_router_gemm_m32")]] kernel void q4_router_gemm_tpl<4u, 1u, 8u>(
    const device bfloat*, const device bfloat*, device bfloat*, constant uint&, uint3, uint3);

kernel void q4_router_topk8_pack(
    const device bfloat* logits [[buffer(0)]],
    device float* top_w [[buffer(1)]],
    device uint* u_experts [[buffer(2)]],
    device uint* u_masks [[buffer(3)]],
    device uint* u_slots [[buffer(4)]],
    constant uint& S [[buffer(5)]],
    device uint* indirect_args [[buffer(6)]],
    uint tid [[thread_position_in_threadgroup]])
{
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint total_pairs = S * 8u;
    threadgroup uint tg_idx[64];
    if (sg < S) {
        float vals[8];
        uint idxs[8];
        for (uint i = 0; i < 8; ++i) {
            uint idx = lane + i * 32u;
            vals[i] = float(logits[sg * 256u + idx]);
            idxs[i] = idx;
        }
        float top_v[8];
        uint top_i[8];
        for (uint k = 0; k < 8; ++k) {
            float lmax = -1e38f;
            uint lpos = 0;
            for (uint i = 0; i < 8; ++i) {
                if (vals[i] > lmax) { lmax = vals[i]; lpos = i; }
            }
            float gmax = simd_max(lmax);
            uint cand = (lmax == gmax) ? idxs[lpos] : 0xFFFFFFFFu;
            uint winner = simd_min(cand);
            top_v[k] = gmax;
            top_i[k] = winner;
            if (idxs[lpos] == winner) vals[lpos] = -1e38f;
        }
        float e = (lane < 8u) ? exp(top_v[lane] - top_v[0]) : 0.0f;
        float denom = simd_sum(e);
        if (lane < 8u) {
            tg_idx[sg * 8u + lane] = top_i[lane];
            top_w[sg * 8u + lane] = e / denom;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint mask = 0u;
    uint slots = 0u;
    for (uint i = 0u; i < total_pairs; ++i) {
        if (tg_idx[i] == tid) {
            uint t = i >> 3u;
            uint k = i & 7u;
            mask |= (1u << t);
            slots |= (k << (4u * t));
        }
    }
    const uint cnt = popcount(mask);
    const uint is_mma = (cnt >= 3u) ? 1u : 0u;
    const uint is_qmv = (cnt == 1u || cnt == 2u) ? 1u : 0u;
    const uint mma_sg_pos = simd_prefix_exclusive_sum(is_mma);
    const uint mma_sg_sum = simd_sum(is_mma);
    const uint qmv_sg_pos = simd_prefix_exclusive_sum(is_qmv);
    const uint qmv_sg_sum = simd_sum(is_qmv);
    threadgroup uint tg_mma_sums[8], tg_mma_off[8];
    threadgroup uint tg_qmv_sums[8], tg_qmv_off[8];
    threadgroup uint tg_mma_tot, tg_qmv_tot;
    if (lane == 0u) {
        tg_mma_sums[sg] = mma_sg_sum;
        tg_qmv_sums[sg] = qmv_sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint vm = (lane < 8u) ? tg_mma_sums[lane] : 0u;
        uint om = simd_prefix_exclusive_sum(vm);
        uint tm = simd_sum(vm);
        uint vq = (lane < 8u) ? tg_qmv_sums[lane] : 0u;
        uint oq = simd_prefix_exclusive_sum(vq);
        uint tq = simd_sum(vq);
        if (lane < 8u) {
            tg_mma_off[lane] = om;
            tg_qmv_off[lane] = oq;
        }
        if (lane == 0u) {
            tg_mma_tot = tm;
            tg_qmv_tot = tq;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_mma) {
        uint pos = tg_mma_off[sg] + mma_sg_pos;
        u_experts[pos] = tid;
        u_masks[pos] = mask;
        u_slots[pos] = slots;
    } else if (is_qmv) {
        uint pos = tg_mma_tot + tg_qmv_off[sg] + qmv_sg_pos;
        u_experts[pos] = tid;
        u_masks[pos] = mask;
        u_slots[pos] = slots;
    }
    if (tid == 0u) {
        indirect_args[0] = 16u; indirect_args[1] = tg_mma_tot; indirect_args[2] = 1u;
        indirect_args[3] = 32u; indirect_args[4] = tg_mma_tot; indirect_args[5] = 1u;
        indirect_args[6] = 32u; indirect_args[7] = tg_qmv_tot; indirect_args[8] = 1u;
        indirect_args[9] = 64u; indirect_args[10] = tg_qmv_tot; indirect_args[11] = 1u;
    }
}

static inline void q4_unpack_u2_f4(uint2 wd, thread float4 &q0, thread float4 &q1, thread float4 &q2, thread float4 &q3) {
    const half2 h0a = as_type<half2>((wd.x & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h0b = as_type<half2>(((wd.x >> 4) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h0c = as_type<half2>(((wd.x >> 8) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h0d = as_type<half2>(((wd.x >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h1a = as_type<half2>((wd.y & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h1b = as_type<half2>(((wd.y >> 4) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h1c = as_type<half2>(((wd.y >> 8) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h1d = as_type<half2>(((wd.y >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    q0 = float4(h0a.x, h0b.x, h0c.x, h0d.x);
    q1 = float4(h0a.y, h0b.y, h0c.y, h0d.y);
    q2 = float4(h1a.x, h1b.x, h1c.x, h1d.x);
    q3 = float4(h1a.y, h1b.y, h1c.y, h1d.y);
}



inline void q4_moe_gu_qmv_impl(
    const device bfloat* x, uint e, uint t0, uint t1, bool has1, uint os0, uint os1,
    const device uchar* w_gu, const device bfloat* sc_gu, const device bfloat* bs_gu,
    device bfloat* mid, uint tgx, uint sg, uint lane
) {
    const device bfloat* xr0 = x + (size_t)t0 * 2048u;
    const device bfloat* xr1 = x + (size_t)t1 * 2048u;
    const long ng_base = (long)tgx * 16 + (long)sg * 4;
    const uint gl = lane >> 2u, sub = lane & 3u;
    float ag0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, au0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ag1[4] = {0.0f, 0.0f, 0.0f, 0.0f}, au1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const long rg0 = (long)e * 1024 + ng_base, ru0 = rg0 + 512;
    for (uint it = 0u; it < 4u; ++it) {
        const uint g = it * 8u + gl, k0 = g * 64u + sub * 16u;
        const float4 a0 = float4(*((const device bfloat4*)(xr0 + k0 + 0u)));
        const float4 a1 = float4(*((const device bfloat4*)(xr0 + k0 + 4u)));
        const float4 a2 = float4(*((const device bfloat4*)(xr0 + k0 + 8u)));
        const float4 a3 = float4(*((const device bfloat4*)(xr0 + k0 + 12u)));
        const float xs0 = (a0[0] + a0[1] + a0[2] + a0[3]) + (a1[0] + a1[1] + a1[2] + a1[3])
                        + (a2[0] + a2[1] + a2[2] + a2[3]) + (a3[0] + a3[1] + a3[2] + a3[3]);
        float4 b0 = float4(0.0f), b1 = float4(0.0f), b2 = float4(0.0f), b3 = float4(0.0f);
        float xs1 = 0.0f;
        if (has1) {
            b0 = float4(*((const device bfloat4*)(xr1 + k0 + 0u)));
            b1 = float4(*((const device bfloat4*)(xr1 + k0 + 4u)));
            b2 = float4(*((const device bfloat4*)(xr1 + k0 + 8u)));
            b3 = float4(*((const device bfloat4*)(xr1 + k0 + 12u)));
            xs1 = (b0[0] + b0[1] + b0[2] + b0[3]) + (b1[0] + b1[1] + b1[2] + b1[3])
                + (b2[0] + b2[1] + b2[2] + b2[3]) + (b3[0] + b3[1] + b3[2] + b3[3]);
        }
        const long woff = (long)g * 32 + (long)sub * 8;
        uint2 wdg[4], wdu[4];
        float scg[4], big[4], scu[4], biu[4];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const long rg = rg0 + (long)r, ru = ru0 + (long)r;
            wdg[r] = *((const device uint2*)(w_gu + rg * 1024 + woff));
            wdu[r] = *((const device uint2*)(w_gu + ru * 1024 + woff));
            scg[r] = float(sc_gu[rg * 32 + g]); big[r] = float(bs_gu[rg * 32 + g]);
            scu[r] = float(sc_gu[ru * 32 + g]); biu[r] = float(bs_gu[ru * 32 + g]);
        }
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            float4 q0, q1, q2, q3;
            q4_unpack_u2_f4(wdg[r], q0, q1, q2, q3);
            ag0[r] += (dot(q0, a0) + dot(q1, a1) + dot(q2, a2) + dot(q3, a3)) * scg[r] + xs0 * big[r];
            if (has1) ag1[r] += (dot(q0, b0) + dot(q1, b1) + dot(q2, b2) + dot(q3, b3)) * scg[r] + xs1 * big[r];
            q4_unpack_u2_f4(wdu[r], q0, q1, q2, q3);
            au0[r] += (dot(q0, a0) + dot(q1, a1) + dot(q2, a2) + dot(q3, a3)) * scu[r] + xs0 * biu[r];
            if (has1) au1[r] += (dot(q0, b0) + dot(q1, b1) + dot(q2, b2) + dot(q3, b3)) * scu[r] + xs1 * biu[r];
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        float sg0 = simd_sum(ag0[r]), su0 = simd_sum(au0[r]);
        if (lane == 0u) mid[(size_t)os0 * 512u + (size_t)(ng_base + (long)r)] = bfloat(float(bfloat(sg0 / (1.0f + exp(-sg0)))) * float(bfloat(su0)));
        if (has1) {
            float sg1 = simd_sum(ag1[r]), su1 = simd_sum(au1[r]);
            if (lane == 0u) mid[(size_t)os1 * 512u + (size_t)(ng_base + (long)r)] = bfloat(float(bfloat(sg1 / (1.0f + exp(-sg1)))) * float(bfloat(su1)));
        }
    }
}

inline void q4_moe_down_qmv_impl(
    const device bfloat* mid, uint e, uint os0, uint os1, bool has1,
    const device uchar* w_d, const device bfloat* sc_d, const device bfloat* bs_d,
    device bfloat* d_out, uint tgx, uint sg, uint lane
) {
    const device bfloat* xr0 = mid + (size_t)os0 * 512u;
    const device bfloat* xr1 = mid + (size_t)os1 * 512u;
    const uint g = lane >> 2u, sub = lane & 3u, k0 = g * 64u + sub * 16u;
    const float4 a0 = float4(*((const device bfloat4*)(xr0 + k0 + 0u)));
    const float4 a1 = float4(*((const device bfloat4*)(xr0 + k0 + 4u)));
    const float4 a2 = float4(*((const device bfloat4*)(xr0 + k0 + 8u)));
    const float4 a3 = float4(*((const device bfloat4*)(xr0 + k0 + 12u)));
    const float xs0 = (a0[0] + a0[1] + a0[2] + a0[3]) + (a1[0] + a1[1] + a1[2] + a1[3])
                    + (a2[0] + a2[1] + a2[2] + a2[3]) + (a3[0] + a3[1] + a3[2] + a3[3]);
    float4 b0 = float4(0.0f), b1 = float4(0.0f), b2 = float4(0.0f), b3 = float4(0.0f);
    float xs1 = 0.0f;
    if (has1) {
        b0 = float4(*((const device bfloat4*)(xr1 + k0 + 0u)));
        b1 = float4(*((const device bfloat4*)(xr1 + k0 + 4u)));
        b2 = float4(*((const device bfloat4*)(xr1 + k0 + 8u)));
        b3 = float4(*((const device bfloat4*)(xr1 + k0 + 12u)));
        xs1 = (b0[0] + b0[1] + b0[2] + b0[3]) + (b1[0] + b1[1] + b1[2] + b1[3])
            + (b2[0] + b2[1] + b2[2] + b2[3]) + (b3[0] + b3[1] + b3[2] + b3[3]);
    }
    const long n_base = (long)tgx * 32 + (long)sg * 8;
    const long woff = (long)lane * 8;
    #pragma unroll
    for (uint blk = 0u; blk < 8u; blk += 4u) {
        uint2 wds[4];
        float scs[4], bis[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const long row = (long)e * 2048 + n_base + (long)(blk + j);
            wds[j] = *((const device uint2*)(w_d + row * 256 + woff));
            scs[j] = float(sc_d[row * 8 + g]); bis[j] = float(bs_d[row * 8 + g]);
        }
        float v0[4], v1[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            float4 q0, q1, q2, q3;
            q4_unpack_u2_f4(wds[j], q0, q1, q2, q3);
            v0[j] = (dot(q0, a0) + dot(q1, a1) + dot(q2, a2) + dot(q3, a3)) * scs[j] + xs0 * bis[j];
            if (has1) v1[j] = (dot(q0, b0) + dot(q1, b1) + dot(q2, b2) + dot(q3, b3)) * scs[j] + xs1 * bis[j];
        }
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const float s0 = simd_sum(v0[j]);
            if (lane == 0u) d_out[(size_t)os0 * 2048u + (size_t)(n_base + (long)(blk + j))] = bfloat(s0);
            if (has1) {
                const float s1 = simd_sum(v1[j]);
                if (lane == 0u) d_out[(size_t)os1 * 2048u + (size_t)(n_base + (long)(blk + j))] = bfloat(s1);
            }
        }
    }
}

kernel void q4_moe_gu_qmv(
    const device bfloat* x [[buffer(0)]], const device uint* u_experts [[buffer(1)]],
    const device uint* u_masks [[buffer(2)]], const device uint* u_slots [[buffer(3)]],
    const device uchar* w_gu [[buffer(4)]], const device bfloat* sc_gu [[buffer(5)]],
    const device bfloat* bs_gu [[buffer(6)]], device bfloat* mid [[buffer(7)]],
    const device uint* indirect_args [[buffer(8)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint u = indirect_args[1] + tgid.y, m = u_masks[u], sl = u_slots[u];
    const uint t0 = ctz(m), m2 = m & (m - 1u);
    const bool has1 = (m2 != 0u);
    const uint t1 = has1 ? ctz(m2) : t0;
    const uint os0 = t0 * 8u + ((sl >> (4u * t0)) & 7u), os1 = t1 * 8u + ((sl >> (4u * t1)) & 7u);
    q4_moe_gu_qmv_impl(x, u_experts[u], t0, t1, has1, os0, os1, w_gu, sc_gu, bs_gu, mid, tgid.x, tid3.x >> 5u, tid3.x & 31u);
}

kernel void q4_moe_down_qmv(
    const device bfloat* mid [[buffer(0)]], const device uint* u_experts [[buffer(1)]],
    const device uint* u_masks [[buffer(2)]], const device uint* u_slots [[buffer(3)]],
    const device uchar* w_d [[buffer(4)]], const device bfloat* sc_d [[buffer(5)]],
    const device bfloat* bs_d [[buffer(6)]], device bfloat* d_out [[buffer(7)]],
    const device uint* indirect_args [[buffer(8)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint u = indirect_args[1] + tgid.y, m = u_masks[u], sl = u_slots[u];
    const uint t0 = ctz(m), m2 = m & (m - 1u);
    const bool has1 = (m2 != 0u);
    const uint t1 = has1 ? ctz(m2) : t0;
    const uint os0 = t0 * 8u + ((sl >> (4u * t0)) & 7u), os1 = t1 * 8u + ((sl >> (4u * t1)) & 7u);
    q4_moe_down_qmv_impl(mid, u_experts[u], os0, os1, has1, w_d, sc_d, bs_d, d_out, tgid.x, tid3.x >> 5u, tid3.x & 31u);
}

kernel void q4_moe_gu_qmv_prefill(
    const device bfloat* x [[buffer(0)]], const device uint* u_work_exp [[buffer(1)]],
    const device uint* u_work_off [[buffer(2)]], const device uint* u_work_cnt [[buffer(3)]],
    const device ushort* u_pairs [[buffer(4)]], const device uchar* w_gu [[buffer(5)]],
    const device bfloat* sc_gu [[buffer(6)]], const device bfloat* bs_gu [[buffer(7)]],
    device bfloat* mid [[buffer(8)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint u = tgid.y, off = u_work_off[u];
    const uint os0 = uint(u_pairs[off]);
    const bool has1 = (u_work_cnt[u] > 1u);
    const uint os1 = has1 ? uint(u_pairs[off + 1u]) : os0;
    q4_moe_gu_qmv_impl(x, u_work_exp[u], os0 >> 3u, os1 >> 3u, has1, os0, os1, w_gu, sc_gu, bs_gu, mid, tgid.x, tid3.x >> 5u, tid3.x & 31u);
}

kernel void q4_moe_down_qmv_prefill(
    const device bfloat* mid [[buffer(0)]], const device uint* u_work_exp [[buffer(1)]],
    const device uint* u_work_off [[buffer(2)]], const device uint* u_work_cnt [[buffer(3)]],
    const device ushort* u_pairs [[buffer(4)]], const device uchar* w_d [[buffer(5)]],
    const device bfloat* sc_d [[buffer(6)]], const device bfloat* bs_d [[buffer(7)]],
    device bfloat* d_out [[buffer(8)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint u = tgid.y, off = u_work_off[u];
    const uint os0 = uint(u_pairs[off]);
    const bool has1 = (u_work_cnt[u] > 1u);
    const uint os1 = has1 ? uint(u_pairs[off + 1u]) : os0;
    q4_moe_down_qmv_impl(mid, u_work_exp[u], os0, os1, has1, w_d, sc_d, bs_d, d_out, tgid.x, tid3.x >> 5u, tid3.x & 31u);
}

template <bool LOWREG>
kernel void q4_moe_gu_swiglu_sg8_tpl(
    const device bfloat* x [[buffer(0)]], const device uint* u_experts [[buffer(1)]],
    const device uint* u_masks [[buffer(2)]], const device uint* u_slots [[buffer(3)]],
    const device uchar* w_gu [[buffer(4)]], const device bfloat* sc_gu [[buffer(5)]],
    const device bfloat* bs_gu [[buffer(6)]], device bfloat* mid [[buffer(7)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x, u = tgid.y, e = u_experts[u];
    if (e == 0xFFFFFFFFu) return;
    const uint sg = tid >> 5u, lane = tid & 31u;
    threadgroup uint tg_toks[8], tg_oslots[8], tg_cnt[1];
    if (tid == 0u) {
        uint m = u_masks[u], sl = u_slots[u], cnt = 0u;
        while (m) {
            uint t = ctz(m); m &= (m - 1u);
            tg_toks[cnt] = t;
            tg_oslots[cnt] = t * 8u + ((sl >> (4u * t)) & 7u);
            cnt++;
        }
        tg_cnt[0] = cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint cnt = tg_cnt[0];
    if (cnt == 0u) return;
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn_ = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    const bool r0 = fn_ < cnt, r1 = (fn_ + 1u) < cnt;
    const uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    const device bfloat* x0 = x + (size_t)tg_toks[min(fn_, cnt - 1u)] * 2048u + kx;
    const device bfloat* x1 = x + (size_t)tg_toks[min(fn_ + 1u, cnt - 1u)] * 2048u + kx;
    const long ng0 = (long)tgid.x * 32 + (long)sg * 8 + (long)fm;
    const long row_g0 = (long)e * 1024 + ng0, row_u0 = row_g0 + 512;
    float2 out_g0 = float2(0.0f), out_u0 = float2(0.0f);

    if (LOWREG) {
        for (int pass = 0; pass < 2; ++pass) {
            const long row = (pass == 0) ? row_g0 : row_u0;
            float2 acc_out = float2(0.0f);
            for (int g = 0; g < 32; ++g) {
                simdgroup_matrix<float, 8, 8> acc = simdgroup_matrix<float, 8, 8>(0.0f);
                float2 xsum = float2(0.0f);
                const device uchar* wr = w_gu + row * 1024 + (long)g * 32;
                for (int qd = 0; qd < 2; ++qd) {
                    const int kq = g * 64 + qd * 32;
                    const bfloat4 va = *((const device bfloat4*)(x0 + kq));
                    const bfloat4 vb = *((const device bfloat4*)(x1 + kq));
                    xsum += float2(float(va[0]) + float(va[1]) + float(va[2]) + float(va[3]),
                                   float(vb[0]) + float(vb[1]) + float(vb[2]) + float(vb[3]));
                    const uint wd = ((const device uint*)(wr + qd * 16))[fn_ >> 1u];
                    for (int j = 0; j < 4; ++j) {
                        simdgroup_matrix<bfloat, 8, 8> ma, mb;
                        mb.thread_elements()[0] = va[j]; mb.thread_elements()[1] = vb[j];
                        uint pr = ((wd >> (j * 4)) & 0x000F000Fu) | 0x43004300u;
                        ma.thread_elements()[0] = as_type<bfloat>(ushort(pr));
                        ma.thread_elements()[1] = as_type<bfloat>(ushort(pr >> 16));
                        simdgroup_multiply_accumulate(acc, ma, mb, acc);
                    }
                }
                xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
                xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
                xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
                const float sc = float(sc_gu[row * 32 + g]), bi = float(bs_gu[row * 32 + g]);
                acc_out += sc * float2(acc.thread_elements()[0], acc.thread_elements()[1]) + (bi - 128.0f * sc) * xsum;
            }
            if (pass == 0) out_g0 = acc_out; else out_u0 = acc_out;
        }
    } else {
        for (int g = 0; g < 32; ++g) {
            const device uchar* wg0 = w_gu + row_g0 * 1024 + (long)g * 32;
            const device uchar* wu0 = w_gu + row_u0 * 1024 + (long)g * 32;
            const int kq0 = g * 64;
            const bfloat4 va0 = *((const device bfloat4*)(x0 + kq0));
            const bfloat4 vb0 = *((const device bfloat4*)(x1 + kq0));
            const bfloat4 va1 = *((const device bfloat4*)(x0 + kq0 + 32));
            const bfloat4 vb1 = *((const device bfloat4*)(x1 + kq0 + 32));
            const uint wdg_0 = ((const device uint*)wg0)[fn_ >> 1u];
            const uint wdu_0 = ((const device uint*)wu0)[fn_ >> 1u];
            const uint wdg_1 = ((const device uint*)(wg0 + 16))[fn_ >> 1u];
            const uint wdu_1 = ((const device uint*)(wu0 + 16))[fn_ >> 1u];
            const float sc_g = float(sc_gu[row_g0 * 32 + g]), bi_g = float(bs_gu[row_g0 * 32 + g]);
            const float sc_u = float(sc_gu[row_u0 * 32 + g]), bi_u = float(bs_gu[row_u0 * 32 + g]);
            simdgroup_matrix<float, 8, 8> acc_g0 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> acc_u0 = simdgroup_matrix<float, 8, 8>(0.0f);
            float2 xsum = float2(float(va0[0]) + float(va0[1]) + float(va0[2]) + float(va0[3]),
                                 float(vb0[0]) + float(vb0[1]) + float(vb0[2]) + float(vb0[3]));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                simdgroup_matrix<bfloat, 8, 8> ma, mb;
                mb.thread_elements()[0] = va0[j]; mb.thread_elements()[1] = vb0[j];
                uint pr = ((wdg_0 >> (j * 4)) & 0x000F000Fu) | 0x43004300u;
                ma.thread_elements()[0] = as_type<bfloat>(ushort(pr)); ma.thread_elements()[1] = as_type<bfloat>(ushort(pr >> 16));
                simdgroup_multiply_accumulate(acc_g0, ma, mb, acc_g0);
                pr = ((wdu_0 >> (j * 4)) & 0x000F000Fu) | 0x43004300u;
                ma.thread_elements()[0] = as_type<bfloat>(ushort(pr)); ma.thread_elements()[1] = as_type<bfloat>(ushort(pr >> 16));
                simdgroup_multiply_accumulate(acc_u0, ma, mb, acc_u0);
            }
            xsum += float2(float(va1[0]) + float(va1[1]) + float(va1[2]) + float(va1[3]),
                           float(vb1[0]) + float(vb1[1]) + float(vb1[2]) + float(vb1[3]));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                simdgroup_matrix<bfloat, 8, 8> ma, mb;
                mb.thread_elements()[0] = va1[j]; mb.thread_elements()[1] = vb1[j];
                uint pr = ((wdg_1 >> (j * 4)) & 0x000F000Fu) | 0x43004300u;
                ma.thread_elements()[0] = as_type<bfloat>(ushort(pr)); ma.thread_elements()[1] = as_type<bfloat>(ushort(pr >> 16));
                simdgroup_multiply_accumulate(acc_g0, ma, mb, acc_g0);
                pr = ((wdu_1 >> (j * 4)) & 0x000F000Fu) | 0x43004300u;
                ma.thread_elements()[0] = as_type<bfloat>(ushort(pr)); ma.thread_elements()[1] = as_type<bfloat>(ushort(pr >> 16));
                simdgroup_multiply_accumulate(acc_u0, ma, mb, acc_u0);
            }
            xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
            xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
            xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
            out_g0 += sc_g * float2(acc_g0.thread_elements()[0], acc_g0.thread_elements()[1]) + (bi_g - 128.0f * sc_g) * xsum;
            out_u0 += sc_u * float2(acc_u0.thread_elements()[0], acc_u0.thread_elements()[1]) + (bi_u - 128.0f * sc_u) * xsum;
        }
    }
    const size_t n_col = (size_t)ng0;
    if (r0) mid[(size_t)tg_oslots[fn_] * 512u + n_col] = bfloat(float(bfloat(out_g0.x / (1.0f + exp(-out_g0.x)))) * float(bfloat(out_u0.x)));
    if (r1) mid[(size_t)tg_oslots[fn_ + 1u] * 512u + n_col] = bfloat(float(bfloat(out_g0.y / (1.0f + exp(-out_g0.y)))) * float(bfloat(out_u0.y)));
}

template [[host_name("q4_moe_gu_swiglu_sg8")]] kernel void q4_moe_gu_swiglu_sg8_tpl<false>(
    const device bfloat*, const device uint*, const device uint*, const device uint*,
    const device uchar*, const device bfloat*, const device bfloat*, device bfloat*, uint3, uint3);
template [[host_name("q4_moe_gu_swiglu_sg8_lowreg")]] kernel void q4_moe_gu_swiglu_sg8_tpl<true>(
    const device bfloat*, const device uint*, const device uint*, const device uint*,
    const device uchar*, const device bfloat*, const device bfloat*, device bfloat*, uint3, uint3);

template <bool LOWREG>
kernel void q4_moe_down_sg8_tpl(
    const device bfloat* mid [[buffer(0)]], const device uint* u_experts [[buffer(1)]],
    const device uint* u_masks [[buffer(2)]], const device uint* u_slots [[buffer(3)]],
    const device uchar* w_d [[buffer(4)]], const device bfloat* sc_d [[buffer(5)]],
    const device bfloat* bs_d [[buffer(6)]], device bfloat* d_out [[buffer(7)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x, u = tgid.y, e = u_experts[u];
    if (e == 0xFFFFFFFFu) return;
    const uint sg = tid >> 5u, lane = tid & 31u;
    threadgroup uint tg_oslots[8], tg_cnt[1];
    if (tid == 0u) {
        uint m = u_masks[u], sl = u_slots[u], cnt = 0u;
        while (m) {
            uint t = ctz(m); m &= (m - 1u);
            tg_oslots[cnt] = t * 8u + ((sl >> (4u * t)) & 7u);
            cnt++;
        }
        tg_cnt[0] = cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint cnt = tg_cnt[0];
    if (cnt == 0u) return;
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn_ = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    const bool r0 = fn_ < cnt, r1 = (fn_ + 1u) < cnt;
    const uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    const device bfloat* x0 = mid + (size_t)tg_oslots[min(fn_, cnt - 1u)] * 512u + kx;
    const device bfloat* x1 = mid + (size_t)tg_oslots[min(fn_ + 1u, cnt - 1u)] * 512u + kx;
    const long nbase = (long)tgid.x * 64 + (long)sg * 16;
    const long n0 = nbase + (long)fm;

    if (LOWREG) {
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            const long row = (long)e * 2048 + n0 + (long)half_idx * 8;
            float2 out_v = float2(0.0f);
            for (int g = 0; g < 8; ++g) {
                simdgroup_matrix<float, 8, 8> acc = simdgroup_matrix<float, 8, 8>(0.0f);
                float2 xsum = float2(0.0f);
                const device uchar* wr = w_d + row * 256 + (long)g * 32;
                for (int qd = 0; qd < 2; ++qd) {
                    const int kq = g * 64 + qd * 32;
                    const bfloat4 va = *((const device bfloat4*)(x0 + kq));
                    const bfloat4 vb = *((const device bfloat4*)(x1 + kq));
                    xsum += float2(float(va[0]) + float(va[1]) + float(va[2]) + float(va[3]),
                                   float(vb[0]) + float(vb[1]) + float(vb[2]) + float(vb[3]));
                    const uint wd = ((const device uint*)(wr + qd * 16))[fn_ >> 1u];
                    for (int j = 0; j < 4; ++j) {
                        simdgroup_matrix<bfloat, 8, 8> ma, mb;
                        mb.thread_elements()[0] = va[j]; mb.thread_elements()[1] = vb[j];
                        uint pr = ((wd >> (j * 4)) & 0x000F000Fu) | 0x43004300u;
                        ma.thread_elements()[0] = as_type<bfloat>(ushort(pr)); ma.thread_elements()[1] = as_type<bfloat>(ushort(pr >> 16));
                        simdgroup_multiply_accumulate(acc, ma, mb, acc);
                    }
                }
                xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
                xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
                xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
                const float sc = float(sc_d[row * 8 + g]), bi = float(bs_d[row * 8 + g]);
                out_v += sc * float2(acc.thread_elements()[0], acc.thread_elements()[1]) + (bi - 128.0f * sc) * xsum;
            }
            const size_t col = (size_t)(n0 + (long)half_idx * 8);
            if (r0) d_out[(size_t)tg_oslots[fn_] * 2048u + col] = bfloat(out_v.x);
            if (r1) d_out[(size_t)tg_oslots[fn_ + 1u] * 2048u + col] = bfloat(out_v.y);
        }
    } else {
        float2 out0 = float2(0.0f), out1 = float2(0.0f);
        const long r0_row = (long)e * 2048 + n0;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);
            float2 xsum = float2(0.0f);
            const device uchar* w0 = w_d + r0_row * 256 + (long)g * 32;
            const device uchar* w1 = w0 + 8 * 256;
            for (int qd = 0; qd < 2; ++qd) {
                const int kq = g * 64 + qd * 32;
                const bfloat4 va = *((const device bfloat4*)(x0 + kq));
                const bfloat4 vb = *((const device bfloat4*)(x1 + kq));
                xsum += float2(float(va[0]) + float(va[1]) + float(va[2]) + float(va[3]),
                               float(vb[0]) + float(vb[1]) + float(vb[2]) + float(vb[3]));
                const uint wd0 = ((const device uint*)(w0 + qd * 16))[fn_ >> 1u];
                const uint wd1 = ((const device uint*)(w1 + qd * 16))[fn_ >> 1u];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    simdgroup_matrix<bfloat, 8, 8> ma, mb;
                    mb.thread_elements()[0] = va[j]; mb.thread_elements()[1] = vb[j];
                    uint pr = ((wd0 >> (j * 4)) & 0x000F000Fu) | 0x43004300u;
                    ma.thread_elements()[0] = as_type<bfloat>(ushort(pr)); ma.thread_elements()[1] = as_type<bfloat>(ushort(pr >> 16));
                    simdgroup_multiply_accumulate(acc0, ma, mb, acc0);
                    pr = ((wd1 >> (j * 4)) & 0x000F000Fu) | 0x43004300u;
                    ma.thread_elements()[0] = as_type<bfloat>(ushort(pr)); ma.thread_elements()[1] = as_type<bfloat>(ushort(pr >> 16));
                    simdgroup_multiply_accumulate(acc1, ma, mb, acc1);
                }
            }
            xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
            xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
            xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
            const float sc0 = float(sc_d[(r0_row + 0) * 8 + g]), bi0 = float(bs_d[(r0_row + 0) * 8 + g]);
            const float sc1 = float(sc_d[(r0_row + 8) * 8 + g]), bi1 = float(bs_d[(r0_row + 8) * 8 + g]);
            out0 += sc0 * float2(acc0.thread_elements()[0], acc0.thread_elements()[1]) + (bi0 - 128.0f * sc0) * xsum;
            out1 += sc1 * float2(acc1.thread_elements()[0], acc1.thread_elements()[1]) + (bi1 - 128.0f * sc1) * xsum;
        }
        if (r0) { d_out[(size_t)tg_oslots[fn_] * 2048u + (size_t)n0] = bfloat(out0.x); d_out[(size_t)tg_oslots[fn_] * 2048u + (size_t)(n0 + 8)] = bfloat(out1.x); }
        if (r1) { d_out[(size_t)tg_oslots[fn_ + 1u] * 2048u + (size_t)n0] = bfloat(out0.y); d_out[(size_t)tg_oslots[fn_ + 1u] * 2048u + (size_t)(n0 + 8)] = bfloat(out1.y); }
    }
}

template [[host_name("q4_moe_down_sg8")]] kernel void q4_moe_down_sg8_tpl<false>(
    const device bfloat*, const device uint*, const device uint*, const device uint*,
    const device uchar*, const device bfloat*, const device bfloat*, device bfloat*, uint3, uint3);
template [[host_name("q4_moe_down_sg8_lowreg")]] kernel void q4_moe_down_sg8_tpl<true>(
    const device bfloat*, const device uint*, const device uint*, const device uint*,
    const device uchar*, const device bfloat*, const device bfloat*, device bfloat*, uint3, uint3);

// Prefill MoE BM=16 kernels instantiated from metal_common.metal
template [[host_name("q4_moe_gu_swiglu_prefill")]] kernel void dmlx_moe_gu_swiglu_prefill_tpl<ushort, 512u>(
    const device bfloat*, const device uint*, const device uint*, const device uint*,
    const device ushort*, const device uchar*, const device bfloat*, const device bfloat*,
    device bfloat*, uint3, uint3);
template [[host_name("q4_moe_down_prefill")]] kernel void dmlx_moe_down_prefill_tpl<ushort, 512u>(
    const device bfloat*, const device uint*, const device uint*, const device uint*,
    const device ushort*, const device uchar*, const device bfloat*, const device bfloat*,
    device bfloat*, uint3, uint3);

kernel void q4_router_topk8_pack_prefill(
    const device bfloat* logits [[buffer(0)]],
    device float* top_w [[buffer(1)]],
    device uint* u_work_exp [[buffer(2)]],
    device uint* u_work_off [[buffer(3)]],
    device uint* u_work_cnt [[buffer(4)]],
    device ushort* u_pairs [[buffer(5)]],
    constant uint& S [[buffer(6)]],
    device uint* indirect_args [[buffer(7)]],
    constant uint& tile_bm [[buffer(8)]],
    uint tid [[thread_position_in_threadgroup]])
{
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint total_pairs = S * 8u;
    threadgroup uchar tg_exp[19456];

    for (uint s = sg; s < S; s += 8u) {
        float vals[8];
        uint idxs[8];
        for (uint i = 0u; i < 8u; ++i) {
            uint idx = lane + i * 32u;
            vals[i] = float(logits[s * 256u + idx]);
            idxs[i] = idx;
        }
        float top_v[8];
        uint top_i[8];
        for (uint k = 0u; k < 8u; ++k) {
            float lmax = -1e38f;
            uint lpos = 0u;
            for (uint i = 0u; i < 8u; ++i) {
                if (vals[i] > lmax) { lmax = vals[i]; lpos = i; }
            }
            float gmax = simd_max(lmax);
            uint cand = (lmax == gmax) ? idxs[lpos] : 0xFFFFFFFFu;
            uint winner = simd_min(cand);
            top_v[k] = gmax;
            top_i[k] = winner;
            if (idxs[lpos] == winner) vals[lpos] = -1e38f;
        }
        float e = (lane < 8u) ? exp(top_v[lane] - top_v[0]) : 0.0f;
        float denom = simd_sum(e);
        if (lane < 8u) {
            tg_exp[s * 8u + lane] = uchar(top_i[lane]);
            top_w[s * 8u + lane] = e / denom;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup atomic_uint tg_acnt[256];
    atomic_store_explicit(&tg_acnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total_pairs; i += 256u) {
        atomic_fetch_add_explicit(&tg_acnt[uint(tg_exp[i])], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cnt = atomic_load_explicit(&tg_acnt[tid], memory_order_relaxed);
    uint n_qmv = (cnt == 1u || cnt == 2u) ? 1u : 0u;
    uint bm = (tile_bm > 0u) ? tile_bm : 8u;
    uint n_mma = (cnt >= 3u) ? ((cnt + bm - 1u) / bm) : 0u;

    uint sg_p_pos = simd_prefix_exclusive_sum(cnt);
    uint sg_p_sum = simd_sum(cnt);
    uint sg_q_pos = simd_prefix_exclusive_sum(n_qmv);
    uint sg_q_sum = simd_sum(n_qmv);
    uint sg_w_pos = simd_prefix_exclusive_sum(n_mma);
    uint sg_w_sum = simd_sum(n_mma);

    threadgroup uint tg_psums[8], tg_poff[8];
    threadgroup uint tg_qsums[8], tg_qoff[8];
    threadgroup uint tg_wsums[8], tg_woff[8];
    threadgroup uint tg_tot_qmv, tg_tot_mma;
    if (lane == 0u) {
        tg_psums[sg] = sg_p_sum;
        tg_qsums[sg] = sg_q_sum;
        tg_wsums[sg] = sg_w_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint pv = (lane < 8u) ? tg_psums[lane] : 0u;
        uint poff = simd_prefix_exclusive_sum(pv);
        uint qv = (lane < 8u) ? tg_qsums[lane] : 0u;
        uint qoff = simd_prefix_exclusive_sum(qv);
        uint qtot = simd_sum(qv);
        uint wv = (lane < 8u) ? tg_wsums[lane] : 0u;
        uint woff = simd_prefix_exclusive_sum(wv);
        uint wtot = simd_sum(wv);
        if (lane < 8u) {
            tg_poff[lane] = poff;
            tg_qoff[lane] = qoff;
            tg_woff[lane] = woff;
        }
        if (lane == 0u) {
            tg_tot_qmv = qtot;
            tg_tot_mma = wtot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint p_base = tg_poff[sg] + sg_p_pos;
    atomic_store_explicit(&tg_acnt[tid], p_base, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total_pairs; i += 256u) {
        uint e_id = uint(tg_exp[i]);
        uint dst = atomic_fetch_add_explicit(&tg_acnt[e_id], 1u, memory_order_relaxed);
        u_pairs[dst] = ushort(i);
    }

    if (cnt > 0u) {
        if (n_qmv > 0u) {
            uint q_idx = tg_qoff[sg] + sg_q_pos;
            u_work_exp[q_idx] = tid;
            u_work_off[q_idx] = p_base;
            u_work_cnt[q_idx] = cnt;
        } else {
            uint w_base = 256u + tg_woff[sg] + sg_w_pos;
            for (uint w = 0u; w < n_mma; ++w) {
                u_work_exp[w_base + w] = tid;
                u_work_off[w_base + w] = p_base + w * bm;
                u_work_cnt[w_base + w] = min(bm, cnt - w * bm);
            }
        }
    }
    if (tid == 0u) {
        indirect_args[0] = 16u; indirect_args[1] = tg_tot_mma; indirect_args[2] = 1u;
        indirect_args[3] = 32u; indirect_args[4] = tg_tot_mma; indirect_args[5] = 1u;
        indirect_args[6] = 32u; indirect_args[7] = tg_tot_qmv; indirect_args[8] = 1u;
        indirect_args[9] = 64u; indirect_args[10] = tg_tot_qmv; indirect_args[11] = 1u;
    }
}


kernel void q4_swiglu_split_sh(
    const device bfloat* gu [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant uint& S [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint s = gid.y;
    if (d >= 512u || s >= S) return;
    float g = float(gu[s * 1056u + d]);
    bfloat ga = bfloat(g / (1.0f + exp(-g)));
    out[s * 512u + d] = bfloat(float(ga) * float(gu[s * 1056u + 512u + d]));
}

// ---------------------------------------------------------------------------
// 7. Tap Copy + Fused LM Head + Argmax (NSG=4, CT=4)
// ---------------------------------------------------------------------------


// ---------------------------------------------------------------------------
// 7. Tap Copy + Native LM Head Logits (M8/M16 persistent half2 bias-trick MMA)
// ---------------------------------------------------------------------------
kernel void q4_copy_tap(
    const device bfloat* src [[buffer(0)]], device bfloat* tap_out [[buffer(1)]],
    constant uint& S [[buffer(2)]], constant uint& tap_slot [[buffer(3)]],
    constant uint& tap_count [[buffer(4)]], uint2 gid [[thread_position_in_grid]])
{
    if (gid.y >= S) return;
    dmlx_copy_tap_impl<bfloat, bfloat>(src, tap_out, 2048u, tap_slot, tap_count, gid);
}

template <bool IS_M16>
kernel void q4_lm_head_logits_tpl(
    const device bfloat* x [[buffer(0)]], const device uchar* w [[buffer(1)]],
    const device bfloat* sc [[buffer(2)]], const device bfloat* bs [[buffer(3)]],
    device bfloat* out_logits [[buffer(4)]], constant uint& S [[buffer(5)]],
    constant uint& V [[buffer(6)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x, sg = tid >> 5u, lane = tid & 31u;
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn_ = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    const uint m_base = tgid.x * (IS_M16 ? 16u : 8u);
    const uint row0 = m_base + fn_, row1 = row0 + 1u;
    const bool r0 = row0 < S, r1 = row1 < S;
    const long nbase = (long)tgid.y * (IS_M16 ? 32 : 64) + (long)sg * (IS_M16 ? 8 : 16);
    const long r0_row = nbase + (long)fm;
    if (r0_row >= (long)V) return;

    const uint g_off = fn_ >> 2u, w_lane_off = fn_ * 2u;
    const device uint* w0 = (const device uint*)w + (size_t)r0_row * 256u + w_lane_off;
    const device bfloat* s0 = sc + (size_t)r0_row * 32u + g_off;
    const device bfloat* b0 = bs + (size_t)r0_row * 32u + g_off;
    const device bfloat* x0 = x + (size_t)min(row0, S - 1u) * 2048u + fm * 16u;
    const device bfloat* x1 = x + (size_t)min(row1, S - 1u) * 2048u + fm * 16u;

    simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);

    if (IS_M16) {
        const uint row0b = row0 + 8u, row1b = row0b + 1u;
        const bool r0b = row0b < S, r1b = row1b < S;
        const device bfloat* x0b = x + (size_t)min(row0b, S - 1u) * 2048u + fm * 16u;
        const device bfloat* x1b = x + (size_t)min(row1b, S - 1u) * 2048u + fm * 16u;
        for (uint k = 0u; k < 2048u; k += 128u) {
            const uint kw = k >> 3u, kg = k >> 6u;
            const vec<half, 8> xa0 = dmlx_load_h8(x0 + k), xb0 = dmlx_load_h8(x0 + k + 8u);
            const vec<half, 8> xa1 = dmlx_load_h8(x1 + k), xb1 = dmlx_load_h8(x1 + k + 8u);
            const vec<half, 8> ya0 = dmlx_load_h8(x0b + k), yb0 = dmlx_load_h8(x0b + k + 8u);
            const vec<half, 8> ya1 = dmlx_load_h8(x1b + k), yb1 = dmlx_load_h8(x1b + k + 8u);
            const uint4 wq0 = *((const device uint4*)(w0 + kw));
            DMLX_Q4_HALF_MMA_STEP_M16(acc0, acc1, wq0, half(s0[kg]), half(b0[kg]), xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
        }
        if (r0) out_logits[(size_t)row0 * (size_t)V + (size_t)r0_row] = bfloat(acc0.thread_elements()[0]);
        if (r1) out_logits[(size_t)row1 * (size_t)V + (size_t)r0_row] = bfloat(acc0.thread_elements()[1]);
        if (r0b) out_logits[(size_t)row0b * (size_t)V + (size_t)r0_row] = bfloat(acc1.thread_elements()[0]);
        if (r1b) out_logits[(size_t)row1b * (size_t)V + (size_t)r0_row] = bfloat(acc1.thread_elements()[1]);
    } else {
        const long r1_row = min(r0_row + 8, (long)V - 1);
        const device uint* w1 = (const device uint*)w + (size_t)r1_row * 256u + w_lane_off;
        const device bfloat* s1 = sc + (size_t)r1_row * 32u + g_off;
        const device bfloat* b1 = bs + (size_t)r1_row * 32u + g_off;
        for (uint k = 0u; k < 2048u; k += 128u) {
            const uint kw = k >> 3u, kg = k >> 6u;
            const vec<half, 8> xa0 = dmlx_load_h8(x0 + k), xb0 = dmlx_load_h8(x0 + k + 8u);
            const vec<half, 8> xa1 = dmlx_load_h8(x1 + k), xb1 = dmlx_load_h8(x1 + k + 8u);
            const uint4 wq0 = *((const device uint4*)(w0 + kw));
            const uint4 wq1 = *((const device uint4*)(w1 + kw));
            DMLX_Q4_HALF_MMA_STEP(acc0, wq0, half(s0[kg]), half(b0[kg]), xa0, xa1, xb0, xb1);
            DMLX_Q4_HALF_MMA_STEP(acc1, wq1, half(s1[kg]), half(b1[kg]), xa0, xa1, xb0, xb1);
        }
        if (r0) out_logits[(size_t)row0 * (size_t)V + (size_t)r0_row] = bfloat(acc0.thread_elements()[0]);
        if (r1) out_logits[(size_t)row1 * (size_t)V + (size_t)r0_row] = bfloat(acc0.thread_elements()[1]);
        if (r0_row + 8 < (long)V) {
            if (r0) out_logits[(size_t)row0 * (size_t)V + (size_t)(r0_row + 8)] = bfloat(acc1.thread_elements()[0]);
            if (r1) out_logits[(size_t)row1 * (size_t)V + (size_t)(r0_row + 8)] = bfloat(acc1.thread_elements()[1]);
        }
    }
}

template [[host_name("q4_lm_head_logits")]] kernel void q4_lm_head_logits_tpl<false>(
    const device bfloat*, const device uchar*, const device bfloat*, const device bfloat*,
    device bfloat*, constant uint&, constant uint&, uint3, uint3);
template [[host_name("q4_lm_head_logits_m16")]] kernel void q4_lm_head_logits_tpl<true>(
    const device bfloat*, const device uchar*, const device bfloat*, const device bfloat*,
    device bfloat*, constant uint&, constant uint&, uint3, uint3);

// 8. Embed Tile + PLE Layer 1 (Gate + Conv + Add + RMSNorm + Commit)
// ---------------------------------------------------------------------------
kernel void q4_tile_embed_rmsnorm(
    const device bfloat* emb [[buffer(0)]],
    const device bfloat* hc_norm_w [[buffer(1)]],
    device bfloat* h_out [[buffer(2)]],
    device bfloat* normed_out [[buffer(3)]],
    constant uint& S [[buffer(4)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint grp = tgid.y;
    const uint s = tgid.z;
    if (s >= S) return;
    const uint dst_base = (s * 4u + grp) * 2048u;
    const uint src_base = s * 2048u;
    const uint wbase = grp * 2048u;
    float sum_sq = 0.0f;
    float vals[8];
    for (uint i = 0u; i < 8u; ++i) {
        uint idx = tid + i * 256u;
        bfloat e = emb[src_base + idx];
        h_out[dst_base + idx] = e;
        float v = float(e);
        vals[i] = v;
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    threadgroup float shared[8];
    if ((tid & 31u) == 0u) shared[tid >> 5u] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float v = (tid < 8u) ? shared[tid] : 0.0f;
        v = simd_sum(v);
        if (tid == 0u) shared[0] = rsqrt(v / 2048.0f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = shared[0];
    for (uint i = 0u; i < 8u; ++i) {
        uint idx = tid + i * 256u;
        bfloat n = bfloat(vals[i] * inv_rms);
        normed_out[dst_base + idx] = bfloat(float(n) * float(hc_norm_w[wbase + idx]));
    }
}

kernel void q4_ple_gate_c_in(
    const device bfloat* key_raw [[buffer(0)]],
    const device bfloat* h [[buffer(1)]],
    const device bfloat* val [[buffer(2)]],
    const device bfloat* norm_key [[buffer(3)]],
    const device bfloat* norm_query [[buffer(4)]],
    const device bfloat* norm_conv [[buffer(5)]],
    device bfloat* gated_out [[buffer(6)]],
    device bfloat* c_in_out [[buffer(7)]],
    constant uint& S [[buffer(8)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint grp = tgid.y;
    const uint s = tgid.z;
    if (s >= S) return;
    const uint base = (s * 4u + grp) * 2048u;
    const uint wbase = grp * 2048u;

    float ksq = 0.0f, qsq = 0.0f;
    float kv[8], qv[8];
    for (uint i = 0u; i < 8u; ++i) {
        uint idx = tid + i * 256u;
        float k = float(key_raw[base + idx]);
        float q = float(h[base + idx]);
        kv[i] = k; qv[i] = q;
        ksq += k * k; qsq += q * q;
    }
    ksq = simd_sum(ksq);
    qsq = simd_sum(qsq);
    threadgroup float sk[8], sq[8], s_dp[8], s_gsq[8], s_out[4];
    if ((tid & 31u) == 0u) { sk[tid >> 5u] = ksq; sq[tid >> 5u] = qsq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float vk = simd_sum((tid < 8u) ? sk[tid] : 0.0f);
        float vq = simd_sum((tid < 8u) ? sq[tid] : 0.0f);
        if (tid == 0u) {
            s_out[0] = rsqrt(vk / 2048.0f + 1e-6f);
            s_out[1] = rsqrt(vq / 2048.0f + 1e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ik = s_out[0], iq = s_out[1];
    float dp = 0.0f;
    for (uint i = 0u; i < 8u; ++i) {
        uint idx = tid + i * 256u;
        bfloat kn = bfloat(float(bfloat(kv[i] * ik)) * float(norm_key[wbase + idx]));
        bfloat qn = bfloat(float(bfloat(qv[i] * iq)) * float(norm_query[wbase + idx]));
        dp += float(kn) * float(qn);
    }
    dp = simd_sum(dp);
    if ((tid & 31u) == 0u) s_dp[tid >> 5u] = dp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float vd = simd_sum((tid < 8u) ? s_dp[tid] : 0.0f);
        if (tid == 0u) {
            float sc = vd * 0.0220970869f; // 1 / sqrt(2048)
            float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
            float sr = sgn * sqrt(max(fabs(sc), 1e-6f));
            s_out[2] = float(bfloat(1.0f / (1.0f + exp(-sr))));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gate = s_out[2];
    float gsq = 0.0f;
    float gv[8];
    for (uint i = 0u; i < 8u; ++i) {
        uint idx = tid + i * 256u;
        bfloat g = bfloat(gate * float(val[s * 2048u + idx]));
        gated_out[base + idx] = g;
        float gf = float(g);
        gv[i] = gf;
        gsq += gf * gf;
    }
    gsq = simd_sum(gsq);
    if ((tid & 31u) == 0u) s_gsq[tid >> 5u] = gsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float vg = simd_sum((tid < 8u) ? s_gsq[tid] : 0.0f);
        if (tid == 0u) s_out[3] = rsqrt(vg / 2048.0f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ig = s_out[3];
    for (uint i = 0u; i < 8u; ++i) {
        uint idx = tid + i * 256u;
        bfloat cn = bfloat(gv[i] * ig);
        c_in_out[base + idx] = bfloat(float(cn) * float(norm_conv[wbase + idx]));
    }
}

kernel void q4_ple_conv_add_rmsnorm(
    const device bfloat* h [[buffer(0)]],
    const device bfloat* gated [[buffer(1)]],
    const device bfloat* prev_conv [[buffer(2)]],
    const device bfloat* c_in [[buffer(3)]],
    const device bfloat* tap0 [[buffer(4)]],
    const device bfloat* tap1 [[buffer(5)]],
    const device bfloat* tap2 [[buffer(6)]],
    const device bfloat* tap3 [[buffer(7)]],
    const device int* ple_anc [[buffer(8)]],
    const device bfloat* next_hc_norm [[buffer(9)]],
    device bfloat* h_out [[buffer(10)]],
    device bfloat* normed_out [[buffer(11)]],
    constant uint& S [[buffer(12)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint grp = tgid.y;
    const uint s = tgid.z;
    if (s >= S) return;
    const uint base = (s * 4u + grp) * 2048u;
    const uint wbase = grp * 2048u;
    const int a0 = ple_anc[s * 4u + 0u];
    const int a1 = ple_anc[s * 4u + 1u];
    const int a2 = ple_anc[s * 4u + 2u];
    const int a3 = ple_anc[s * 4u + 3u];
    float sum_sq = 0.0f;
    float vals[8];
    for (uint i = 0u; i < 8u; ++i) {
        uint idx = tid + i * 256u;
        uint ch = wbase + idx;
        float x0 = (a0 < 9) ? float(prev_conv[(uint)a0 * 8192u + ch]) : float(c_in[(uint)(a0 - 9) * 8192u + ch]);
        float x1 = (a1 < 9) ? float(prev_conv[(uint)a1 * 8192u + ch]) : float(c_in[(uint)(a1 - 9) * 8192u + ch]);
        float x2 = (a2 < 9) ? float(prev_conv[(uint)a2 * 8192u + ch]) : float(c_in[(uint)(a2 - 9) * 8192u + ch]);
        float x3 = (a3 < 9) ? float(prev_conv[(uint)a3 * 8192u + ch]) : float(c_in[(uint)(a3 - 9) * 8192u + ch]);
        float co = x0 * float(tap0[ch]) + x1 * float(tap1[ch]) + x2 * float(tap2[ch]) + x3 * float(tap3[ch]);
        float cof = float(bfloat(co));
        bfloat ca = bfloat(cof / (1.0f + exp(-cof)));
        bfloat po = bfloat(float(gated[base + idx]) + float(ca));
        bfloat ho = bfloat(float(h[base + idx]) + float(po));
        h_out[base + idx] = ho;
        float v = float(ho);
        vals[i] = v;
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    threadgroup float shared[8];
    if ((tid & 31u) == 0u) shared[tid >> 5u] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float v = simd_sum((tid < 8u) ? shared[tid] : 0.0f);
        if (tid == 0u) shared[0] = rsqrt(v / 2048.0f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = shared[0];
    for (uint i = 0u; i < 8u; ++i) {
        uint idx = tid + i * 256u;
        bfloat n = bfloat(vals[i] * inv_rms);
        normed_out[base + idx] = bfloat(float(n) * float(next_hc_norm[wbase + idx]));
    }
}



// Shared ANE unpack + GPU-chained tree accept from metal_common.metal
template [[host_name("q4_ane_unpack_bf16")]] kernel void dmlx_ane_unpack_bf16_tpl<0u>(
    const device half*, device bfloat*, constant uint*, uint2, uint2);

kernel void q4_tree_accept_gpu(
    const device int* argmax_ids [[buffer(0)]], const device uint* verify_ids [[buffer(1)]],
    const device int* row_parent [[buffer(2)]], device int* acc_path [[buffer(3)]],
    device int* deferred_acc_path [[buffer(4)]], device uint* acc_meta [[buffer(5)]],
    constant uint& S [[buffer(6)]], constant uint& cap_out [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{ dmlx_tree_accept_gpu_impl<true>(argmax_ids, verify_ids, row_parent, acc_path, deferred_acc_path, acc_meta, S, cap_out, tid); }
