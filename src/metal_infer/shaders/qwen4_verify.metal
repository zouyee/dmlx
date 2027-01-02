// Preamble (metal_stdlib, dmlx_kv_row, dmlx_sigmoid, dmlx_tg_sum, MMA coords)
// is prepended by dmlx_compile_library() from metal_kernels_common.h.

// ---------------------------------------------------------------------------
// 1. HyperConnection RMSNorm / Combine
// ---------------------------------------------------------------------------
static inline void q4_hc_rmsnorm_write(
    const thread float4 vals[2], float sum_sq,
    const device bfloat4* w4, device bfloat4* no4,
    uint base4, uint wbase4, uint tid, threadgroup float* shared)
{
    const float inv_rms = dmlx_tg_rmsnorm_inv256(sum_sq, 1.0f / 2048.0f, 1e-6f, shared, tid);
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        const uint idx = tid + i * 256u;
        const bfloat4 wv = w4[wbase4 + idx];
        bfloat4 no;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) no[k] = bfloat(float(bfloat(vals[i][k] * inv_rms)) * float(wv[k]));
        no4[base4 + idx] = no;
    }
}

kernel void q4_hc_combine_rmsnorm(
    const device bfloat* h [[buffer(0)]], const device bfloat* branch [[buffer(1)]],
    const device bfloat* inj [[buffer(2)]], const device bfloat* w [[buffer(3)]],
    device bfloat* h_out [[buffer(4)]], device bfloat* normed_out [[buffer(5)]],
    constant uint& S [[buffer(6)]], uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x, grp = tgid.y, s = tgid.z;
    if (s >= S) return;
    const uint base4 = ((s * 4u + grp) * 2048u) >> 2u, br4 = (s * 2048u) >> 2u, wbase4 = (grp * 2048u) >> 2u;
    const device bfloat4* h4 = (const device bfloat4*)h;
    const device bfloat4* b4 = (const device bfloat4*)branch;
    device bfloat4* ho4 = (device bfloat4*)h_out;
    const float inj_c = float(inj[s * 4u + grp]);
    float sum_sq = 0.0f;
    float4 vals[2];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        const uint idx = tid + i * 256u;
        const bfloat4 hv = h4[base4 + idx], bv = b4[br4 + idx];
        bfloat4 ho;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            ho[k] = bfloat(float(hv[k]) + float(bfloat(float(bv[k]) * inj_c)));
            const float v = float(ho[k]);
            vals[i][k] = v;
            sum_sq += v * v;
        }
        ho4[base4 + idx] = ho;
    }
    threadgroup float shared[8];
    q4_hc_rmsnorm_write(vals, sum_sq, (const device bfloat4*)w, (device bfloat4*)normed_out, base4, wbase4, tid, shared);
}

kernel void q4_moe_hc_combine_rmsnorm(
    const device bfloat* h [[buffer(0)]], const device bfloat* d_out [[buffer(1)]],
    const device float* weights_f32 [[buffer(2)]], const device bfloat* sh_out [[buffer(3)]],
    const device bfloat* sh_gus [[buffer(4)]], const device bfloat* inj [[buffer(5)]],
    const device bfloat* w [[buffer(6)]], device bfloat* h_out [[buffer(7)]],
    device bfloat* normed_out [[buffer(8)]], constant uint& S_packed [[buffer(9)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint S = S_packed & 0xFFFFu;
    const bool sh_pregated = (S_packed >> 16u) != 0u;
    const uint tid = tid3.x, grp = tgid.y, s = tgid.z;
    if (s >= S) return;
    const uint base4 = ((s * 4u + grp) * 2048u) >> 2u, br4 = (s * 2048u) >> 2u, wbase4 = (grp * 2048u) >> 2u;
    const device bfloat4* h4 = (const device bfloat4*)h;
    const device bfloat4* d4 = (const device bfloat4*)d_out;
    const device bfloat4* sh4 = (const device bfloat4*)sh_out;
    device bfloat4* ho4 = (device bfloat4*)h_out;
    const float inj_c = float(inj[s * 4u + grp]);
    const float seg = sh_pregated ? 1.0f : float(bfloat(1.0f / (1.0f + exp(-float(sh_gus[s * 1056u + 1024u])))));
    float tw[8];
    #pragma unroll
    for (uint e = 0u; e < 8u; ++e) tw[e] = weights_f32[s * 8u + e];
    float sum_sq = 0.0f;
    float4 vals[2];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        const uint idx = tid + i * 256u;
        const bfloat4 hv = h4[base4 + idx], shv = sh4[br4 + idx];
        float4 acc = float4(0.0f);
        #pragma unroll
        for (uint e = 0u; e < 8u; ++e) acc += float4(d4[(s * 8u + e) * 512u + idx]) * tw[e];
        bfloat4 ho;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const bfloat bv_k = bfloat(float(bfloat(acc[k])) + float(bfloat(float(shv[k]) * seg)));
            ho[k] = bfloat(float(hv[k]) + float(bfloat(float(bv_k) * inj_c)));
            const float v = float(ho[k]);
            vals[i][k] = v;
            sum_sq += v * v;
        }
        ho4[base4 + idx] = ho;
    }
    threadgroup float shared[8];
    q4_hc_rmsnorm_write(vals, sum_sq, (const device bfloat4*)w, (device bfloat4*)normed_out, base4, wbase4, tid, shared);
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
    const uint fm = dmlx_mma_fm(lane), fn_ = dmlx_mma_fn(lane);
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
    float s = float(sc_col[g_begin]), b = float(bs_col[g_begin]);

    for (int g = g_begin; g < g_begin + 16; ++g) {
        uint n_wd0 = wd0, n_wd1 = wd1;
        float n_s = s, n_b = b;
        if (g + 1 < g_begin + 16) {
            const device uchar* nwb = w_col + (long)(g + 1) * 32;
            n_wd0 = ((const device uint*)nwb)[lane_w];
            n_wd1 = ((const device uint*)(nwb + 16))[lane_w];
            n_s = float(sc_col[g + 1]); n_b = float(bs_col[g + 1]);
        }
        simdgroup_matrix<float, 8, 8> acc[MT][1];
        float2 xsum[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) { acc[m][0] = simdgroup_matrix<float, 8, 8>(0.0f); xsum[m] = float2(0.0f); }
        #pragma unroll
        for (int qd = 0; qd < 2; ++qd) {
            const int kq = g * 64 + qd * 32;
            const uint wd_arr[1] = { (qd == 0) ? wd0 : wd1 };
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                dmlx_q4_bf16_mma_step<1>(
                    *((const device bfloat4*)(xp[2 * m] + kq)),
                    *((const device bfloat4*)(xp[2 * m + 1] + kq)),
                    wd_arr, acc[m], xsum[m]);
            }
        }
        const float c_off = b - 128.0f * s;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            out_v[m] += s * float2(acc[m][0].thread_elements()[0], acc[m][0].thread_elements()[1]) + c_off * dmlx_mma_xsum_reduce(xsum[m]);
        }
        wd0 = n_wd0; wd1 = n_wd1; s = n_s; b = n_b;
    }

    const long lim = has_inject ? 260 : 256;
    threadgroup float2 part[8 * 32];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        part[sg * 32u + lane] = out_v[m];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && col < lim) {
            float2 t = float2(0.0f);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) t += part[i * 32u + lane];
            const float vals[2] = { t.x, t.y };
            #pragma unroll
            for (uint ri = 0u; ri < 2u; ++ri) {
                const uint r = rows[m * 2 + ri];
                if (r < S) {
                    const float xs = float(bfloat(float(bfloat(vals[ri])) * 0.25f));
                    if (col < 256) act_low[r * 256u + (uint)col] = bfloat(xs / (1.0f + exp(-xs)));
                    else inj[r * 4u + (uint)(col - 256)] = bfloat(float(bfloat(1.0f / (1.0f + exp(-xs)))) * 2.0f);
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
    const uint fm = dmlx_mma_fm(lane), fn_ = dmlx_mma_fn(lane);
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
        simdgroup_matrix<float, 8, 8> acc[MT][1];
        float2 xsum[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) { acc[m][0] = simdgroup_matrix<float, 8, 8>(0.0f); xsum[m] = float2(0.0f); }
        #pragma unroll
        for (int qd = 0; qd < 2; ++qd) {
            const int kq = g * 64 + qd * 32;
            const uint wd_arr[1] = { ((const device uint*)(w_row + (long)g * 32 + qd * 16))[lane_w] };
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                dmlx_q4_bf16_mma_step<1>(
                    *((const device bfloat4*)(xp[2 * m] + kq)),
                    *((const device bfloat4*)(xp[2 * m + 1] + kq)),
                    wd_arr, acc[m], xsum[m]);
            }
        }
        const float s = float(sc4[g]), c_off = float(bs4[g]) - 128.0f * s;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            out_v[m] += s * float2(acc[m][0].thread_elements()[0], acc[m][0].thread_elements()[1]) + c_off * dmlx_mma_xsum_reduce(xsum[m]);
        }
    }

    threadgroup float2 part[4 * 32];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint r0 = rows[m * 2 + 0], r1 = rows[m * 2 + 1];
        float v0 = 0.0f, v1 = 0.0f;
        if (r0 < S) v0 = float(bfloat(float(bfloat(1.0f / (1.0f + exp(-float(bfloat(out_v[m].x)))))) * float(normed[(r0 * 4u + sg) * 2048u + d])));
        if (r1 < S) v1 = float(bfloat(float(bfloat(1.0f / (1.0f + exp(-float(bfloat(out_v[m].y)))))) * float(normed[(r1 * 4u + sg) * 2048u + d])));
        part[sg * 32u + lane] = float2(v0, v1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float2 sum = part[lane] + part[32u + lane] + part[64u + lane] + part[96u + lane];
            if (r0 < S) mixed[r0 * 2048u + d] = bfloat(sum.x * 0.25f);
            if (r1 < S) mixed[r1 * 2048u + d] = bfloat(sum.y * 0.25f);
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
    const uint g_off = lane >> 1u;
    const uint half_in_g = lane & 1u;

    const uint c0 = col_base;
    const uint c1 = min(col_base + 1u, N - 1u);
    const uint c2 = min(col_base + 2u, N - 1u);
    const uint c3 = min(col_base + 3u, N - 1u);

    const device uint4* w0 = (const device uint4*)w + (size_t)c0 * (row_words >> 2u);
    const device uint4* w1 = (const device uint4*)w + (size_t)c1 * (row_words >> 2u);
    const device uint4* w2 = (const device uint4*)w + (size_t)c2 * (row_words >> 2u);
    const device uint4* w3 = (const device uint4*)w + (size_t)c3 * (row_words >> 2u);

    const device bfloat* sc0 = sc + (size_t)c0 * num_groups;
    const device bfloat* sc1 = sc + (size_t)c1 * num_groups;
    const device bfloat* sc2 = sc + (size_t)c2 * num_groups;
    const device bfloat* sc3 = sc + (size_t)c3 * num_groups;

    const device bfloat* bs0 = bs + (size_t)c0 * num_groups;
    const device bfloat* bs1 = bs + (size_t)c1 * num_groups;
    const device bfloat* bs2 = bs + (size_t)c2 * num_groups;
    const device bfloat* bs3 = bs + (size_t)c3 * num_groups;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint g = g_off; g < num_groups; g += 16u) {
        const size_t wi = (size_t)g * 2u + half_in_g;
        const device bfloat4* xp = (const device bfloat4*)(x + (size_t)g * 64u + (size_t)half_in_g * 32u);
        const float4 a0 = float4(xp[0]), a1 = float4(xp[1]), a2 = float4(xp[2]), a3 = float4(xp[3]);
        const float4 a4 = float4(xp[4]), a5 = float4(xp[5]), a6 = float4(xp[6]), a7 = float4(xp[7]);
        const float4 xs = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
        const float xsum = (xs.x + xs.y) + (xs.z + xs.w);

        acc0 += float(sc0[g]) * dmlx_q4_dot32_half2(w0[wi], a0, a1, a2, a3, a4, a5, a6, a7) + float(bs0[g]) * xsum;
        acc1 += float(sc1[g]) * dmlx_q4_dot32_half2(w1[wi], a0, a1, a2, a3, a4, a5, a6, a7) + float(bs1[g]) * xsum;
        acc2 += float(sc2[g]) * dmlx_q4_dot32_half2(w2[wi], a0, a1, a2, a3, a4, a5, a6, a7) + float(bs2[g]) * xsum;
        acc3 += float(sc3[g]) * dmlx_q4_dot32_half2(w3[wi], a0, a1, a2, a3, a4, a5, a6, a7) + float(bs3[g]) * xsum;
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
        const int p_idx = clamp(3 + a, 0, 2);
        float xv = (a < 0) ? float(prev_conv[(uint)p_idx * 8192u + v_ch]) : float(in_all[(uint)a * 12352u + v_ch]);
        float xqk = (a < 0) ? float(prev_conv[(uint)p_idx * 8192u + qk_ch]) : float(in_all[(uint)a * 12352u + qk_ch]);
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
            const int pj = prev_acc_path[j];
            if (pj < 0) continue;
            s = q4_gdn_step(s, (uint)pj, h, hk, dv, lane, nullptr, prev_k, prev_v, prev_bg, nullptr, false);
        }
        // Round through BF16 to match the persisted state so fused commit stays
        // bit-exact with separate q4_gdn_commit_ssm_bg + q4_gdn_wide_tree.
        const bfloat4 s_bf = bfloat4(s);
        srow[lane] = s_bf;
        s = float4(s_bf);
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



template <uint K_TAPS, uint IN_STRIDE>
kernel void q4_commit_conv_chain_tpl(
    device bfloat* conv_io [[buffer(0)]], const device bfloat* src [[buffer(1)]],
    constant uint& S [[buffer(2)]], uint ch [[thread_position_in_grid]])
{
    if (ch >= 8192u) return;
    bfloat nv[K_TAPS];
    for (uint r = 0u; r < K_TAPS; ++r) {
        int pos = int(S) - int(K_TAPS) + int(r);
        nv[r] = (pos < 0) ? conv_io[uint(int(K_TAPS) + pos) * 8192u + ch]
                          : src[uint(pos) * IN_STRIDE + ch];
    }
    for (uint r = 0u; r < K_TAPS; ++r) conv_io[r * 8192u + ch] = nv[r];
}

template [[host_name("q4_gdn_commit_conv_chain")]] kernel void q4_commit_conv_chain_tpl<3u, 12352u>(
    device bfloat*, const device bfloat*, constant uint&, uint);
template [[host_name("q4_ple_commit_conv_chain")]] kernel void q4_commit_conv_chain_tpl<9u, 8192u>(
    device bfloat*, const device bfloat*, constant uint&, uint);

// ---------------------------------------------------------------------------
// 5. FullAttn QKV Norm + RoPE + KV Write + Tree/Prefill/Split SDPA + QSA
// ---------------------------------------------------------------------------
static inline const device bfloat* q4_kv_row(
    const device bfloat* pk_base, const device bfloat* tk_base, uint prefix_len, uint pos)
{ return dmlx_kv_row(pk_base, tk_base, prefix_len, pos, 256u); }

template <uint HD>
inline float q4_norm_rope_head_impl(
    float val, float nw, uint d,
    const device float* rope_row, threadgroup float* shared, threadgroup float* rbuf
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
        const float cs = rope_row[pair];
        const float sn = rope_row[32u + pair];
        const float x0 = rbuf[pair], x1 = rbuf[pair + 32u];
        nv = (d < 32u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
    }
    return nv;
}

kernel void q4_full_qkv_norm_rope_kvwrite(
    const device bfloat* all_proj [[buffer(0)]], const device bfloat* q_norm_w [[buffer(1)]],
    const device bfloat* k_norm_w [[buffer(2)]], const device float* rope_cs [[buffer(3)]],
    device bfloat* q_out [[buffer(4)]], device bfloat* k_slab [[buffer(5)]],
    device bfloat* v_slab [[buffer(6)]], device bfloat* raw_k_out [[buffer(7)]],
    constant uint& S [[buffer(8)]], constant uint& old_kv_len [[buffer(9)]],
    constant uint& kv_cap [[buffer(10)]], constant uint& all_proj_cols [[buffer(11)]],
    constant uint& raw_k_off [[buffer(12)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint d = tid3.x, blk = tgid.x, s = tgid.y;
    if (s >= S) return;
    threadgroup float shared[8], rbuf[64];
    const uint row_base = s * all_proj_cols;
    const bool is_q = (blk < 16u);
    const uint h = is_q ? blk : (blk - 16u);
    const uint src_off = is_q ? (row_base + h * 512u + d) : (row_base + 8192u + h * 256u + d);
    const float nv = q4_norm_rope_head_impl<256u>(
        float(all_proj[src_off]), is_q ? float(q_norm_w[d]) : float(k_norm_w[d]),
        d, rope_cs + s * 64u, shared, rbuf);
    if (is_q) {
        q_out[(s * 16u + h) * 256u + d] = bfloat(nv);
    } else {
        const size_t dst = ((size_t)h * kv_cap + (size_t)(old_kv_len + s)) * 256u + d;
        k_slab[dst] = bfloat(nv);
        v_slab[dst] = all_proj[row_base + 8704u + h * 256u + d];
        if (h == 0u && d < 128u) raw_k_out[s * 128u + d] = all_proj[row_base + raw_k_off + d];
    }
}

// Online Q8_GS32 QKV norm + RoPE + K/V slab write for non-0 concurrent slots.
// Grid: (18, S, 1), TG: (256, 1, 1).
kernel void q4_full_qkv_norm_rope_kvwrite_q8(
    const device bfloat* all_proj [[buffer(0)]], const device bfloat* q_norm_w [[buffer(1)]],
    const device bfloat* k_norm_w [[buffer(2)]], const device float* rope_cs [[buffer(3)]],
    device bfloat* q_out [[buffer(4)]], device uchar* k_data [[buffer(5)]],
    device bfloat2* k_meta [[buffer(6)]], device uchar* v_data [[buffer(7)]],
    device bfloat2* v_meta [[buffer(8)]], device bfloat* raw_k_out [[buffer(9)]],
    constant uint* params [[buffer(10)]], // [S, old_kv_len, kv_cap, all_proj_cols, raw_k_off]
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint d = tid3.x, blk = tgid.x, s = tgid.y, S = params[0];
    if (s >= S) return;
    const uint old_kv_len = params[1], kv_cap = params[2], all_proj_cols = params[3], raw_k_off = params[4];
    threadgroup float shared[8], rbuf[64];
    const uint row_base = s * all_proj_cols;
    const bool is_q = (blk < 16u);
    const uint h = is_q ? blk : (blk - 16u);
    const uint src_off = is_q ? (row_base + h * 512u + d) : (row_base + 8192u + h * 256u + d);
    const float nv = q4_norm_rope_head_impl<256u>(
        float(all_proj[src_off]), is_q ? float(q_norm_w[d]) : float(k_norm_w[d]),
        d, rope_cs + s * 64u, shared, rbuf);
    if (is_q) {
        q_out[(s * 16u + h) * 256u + d] = bfloat(nv);
    } else {
        const size_t sidx = (size_t)h * (size_t)kv_cap + (size_t)(old_kv_len + s);
        const uint sg = d >> 5u, lane = d & 31u;
        const float klo = simd_min(nv), khi = simd_max(nv);
        const float ksc = (khi > klo) ? ((khi - klo) / 255.0f) : 0.0f;
        const float kinv = (ksc > 0.0f) ? (1.0f / ksc) : 0.0f;
        k_data[sidx * 256u + d] = uchar(clamp(int(rint((nv - klo) * kinv)), 0, 255));
        if (lane == 0u) k_meta[sidx * 8u + sg] = bfloat2(bfloat(ksc), bfloat(klo));

        const float vv = float(all_proj[row_base + 8704u + h * 256u + d]);
        const float vlo = simd_min(vv), vhi = simd_max(vv);
        const float vsc = (vhi > vlo) ? ((vhi - vlo) / 255.0f) : 0.0f;
        const float vinv = (vsc > 0.0f) ? (1.0f / vsc) : 0.0f;
        v_data[sidx * 256u + d] = uchar(clamp(int(rint((vv - vlo) * vinv)), 0, 255));
        if (lane == 0u) v_meta[sidx * 8u + sg] = bfloat2(bfloat(vsc), bfloat(vlo));
        if (h == 0u && d < 128u) raw_k_out[s * 128u + d] = all_proj[row_base + raw_k_off + d];
    }
}

// Paged Hadamard-Q8 QKV norm+RoPE+WHT write: outputs Hadamard-rotated Q, writes
// Hadamard-rotated K/V into tail_k_rot/tail_v_rot (at `prefix_tail + s`), spatial
// BF16 K/V into staging `k_stage/v_stage` for 16-tok sealing, and `raw_k_out`.
kernel void q4_full_qkv_norm_rope_tail_hq8(
    const device bfloat* all_proj [[buffer(0)]], const device bfloat* q_norm_w [[buffer(1)]],
    const device bfloat* k_norm_w [[buffer(2)]], const device float* rope_cs [[buffer(3)]],
    device bfloat* q_out [[buffer(4)]], device bfloat* tail_k_rot [[buffer(5)]],
    device bfloat* tail_v_rot [[buffer(6)]], device bfloat* raw_k_out [[buffer(7)]],
    device bfloat* k_stage [[buffer(8)]], device bfloat* v_stage [[buffer(9)]],
    constant uint* params [[buffer(10)]],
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
    const float nv = q4_norm_rope_head_impl<256u>(
        float(all_proj[src_off]), is_q ? float(q_norm_w[d]) : float(k_norm_w[d]),
        d, rope_cs + s * 64u, shared, rbuf);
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

// GPU QSA Block Builder (replaces CPU appendQsaRawK): reduces 4 raw_k rows ->
// BF16 mean -> RMSNorm * knorm -> 64-dim split-half RoPE at pos = dst_blk * 4.
// Grid: (n_new_blocks, 1, 1), TG: (128, 1, 1).
kernel void q4_qsa_build_blocks(
    const device bfloat* raw_k [[buffer(0)]],
    const device float* pending_k [[buffer(1)]],
    const device float* knorm_f32 [[buffer(2)]],
    device bfloat* block_k [[buffer(3)]],
    constant uint* params [[buffer(4)]],
    constant float& rms_eps [[buffer(5)]],
    const device float* rope_cs [[buffer(6)]],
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
    const float m = float(bfloat(sum * 0.25f));
    threadgroup float red[4], rbuf[64];
    const float sq = simd_sum(m * m);
    if ((tid & 31u) == 0u) red[tid >> 5u] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_sq = red[0] + red[1] + red[2] + red[3];
    const float inv_rms = rsqrt(tot_sq * 0.0078125f + rms_eps);
    float nv = float(bfloat(m * inv_rms * knorm_f32[tid]));
    if (tid < 64u) rbuf[tid] = nv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint pair = tid & 31u;
        const device float* rope_row = rope_cs + (size_t)bi * 64u;
        const float cs = rope_row[pair];
        const float sn = rope_row[32u + pair];
        const float x0 = rbuf[pair], x1 = rbuf[pair + 32u];
        nv = (tid < 32u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
    }
    block_k[(size_t)dst_blk * 128u + tid] = bfloat(nv);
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

// Stage 2 (>64K): Score candidate QSA blocks from Top-M Super-Boxes (`n_cand = M_sup * 64 <= 16384`).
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
    const uint n_complete = params[0], m_sup = params[1], S = params[2], n_super = params[3];
    const uint n_cand = m_sup * 64u;
    if (s >= S || ci >= n_cand) return;
    const int raw_sup = top_supers[(size_t)s * (size_t)m_sup + (ci >> 6u)];
    if (raw_sup < 0 || uint(raw_sup) >= n_super) {
        if (lane == 0u) scores[(size_t)s * (size_t)n_cand + (size_t)ci] = -1e30f;
        return;
    }
    const uint blk = uint(raw_sup) * 64u + (ci & 63u);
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
    const uint m_sup = params[0], block_topk = params[1], S = params[2], n_super = params[3];
    if (s >= S) return;
    for (uint bi = tid; bi < block_topk; bi += 256u) {
        const int raw_ci = top_blocks[(size_t)s * (size_t)block_topk + (size_t)bi];
        if (raw_ci < 0) continue;
        const uint local_ci = uint(raw_ci);
        const uint sup_slot = local_ci >> 6u;
        if (sup_slot >= m_sup) {
            top_blocks[(size_t)s * (size_t)block_topk + (size_t)bi] = -1;
            continue;
        }
        const int raw_sup = top_supers[(size_t)s * (size_t)m_sup + sup_slot];
        if (raw_sup < 0 || uint(raw_sup) >= n_super) {
            top_blocks[(size_t)s * (size_t)block_topk + (size_t)bi] = -1;
            continue;
        }
        top_blocks[(size_t)s * (size_t)block_topk + (size_t)bi] = int(uint(raw_sup) * 64u + (local_ci & 63u));
    }
}

kernel void q4_qsa_norm_rope(
    const device bfloat* all_proj [[buffer(0)]], const device bfloat* q_norm_w [[buffer(1)]],
    const device float* rope_cs [[buffer(2)]], device float* q_idx_out [[buffer(3)]],
    constant uint& S [[buffer(4)]], constant uint& all_proj_cols [[buffer(5)]],
    constant uint& idx_q_off [[buffer(6)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint d = tid3.x, h = tgid.x, s = tgid.y;
    if (s >= S || h >= 4u) return;
    threadgroup float shared[4], rbuf[64];
    const float nv = q4_norm_rope_head_impl<128u>(
        float(all_proj[s * all_proj_cols + idx_q_off + h * 128u + d]), float(q_norm_w[d]),
        d, rope_cs + s * 64u, shared, rbuf);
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
        const float lq = tg.tg_l[q];
        bfloat a_val = bfloat((lq > 0.0f) ? (acc[q] / lq) : 0.0f);
        bfloat gs = bfloat(1.0f / (1.0f + exp(-float(all_proj[s * all_proj_cols + h * 512u + 256u + d]))));
        out[(s * 16u + h) * 256u + d] = bfloat(float(a_val) * float(gs));
    }
}

inline ulong q4_build_anc_mask(const device int* row_parent, uint s, uint S = 64u) {
    ulong anc_mask = 0ul;
    const uint max_s = min(S, 64u);
    int cur = int(s);
    for (uint step = 0u; step < 64u && cur >= 0 && uint(cur) < max_s; ++step) {
        anc_mask |= (1ul << uint(cur));
        cur = row_parent[cur];
    }
    return anc_mask;
}

template <bool IS_TREE>
static inline void q4_full_sdpa_gate_impl(
    const device bfloat* q_in, const device bfloat* k_slab, const device bfloat* v_slab,
    const device bfloat* all_proj, const device int* row_parent, device bfloat* out,
    uint S, uint old_kv_len, uint kv_cap, uint all_proj_cols,
    const device bfloat* prefix_k_slab, const device bfloat* prefix_v_slab,
    uint prefix_len, uint prefix_cap, threadgroup Q4FullSdpaTg& tg, uint d, uint hk, uint s)
{
    if (s >= S || hk >= 2u) return;
    const uint sg = d >> 5u, lane = d & 31u, h0 = hk * 8u;
    float qd[8], acc[8];
    #pragma unroll
    for (uint q = 0u; q < 8u; ++q) { qd[q] = float(q_in[(s * 16u + h0 + q) * 256u + d]) * 0.0625f; acc[q] = 0.0f; }
    const ulong anc_mask = IS_TREE ? q4_build_anc_mask(row_parent, s) : 0ul;
    const device bfloat* k_base = k_slab + (size_t)hk * kv_cap * 256u;
    const device bfloat* v_base = v_slab + (size_t)hk * kv_cap * 256u;
    const device bfloat* pk_base = prefix_k_slab + (size_t)hk * prefix_cap * 256u;
    const device bfloat* pv_base = prefix_v_slab + (size_t)hk * prefix_cap * 256u;
    const uint dense_end = IS_TREE ? old_kv_len : (old_kv_len + s + 1u);
    const uint tail_end = IS_TREE ? (old_kv_len + S) : dense_end;
    float m_sg = -1e38f, l_sg = 0.0f;
    uint pos = 0u;
    for (; pos + 4u <= dense_end; pos += 4u) {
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
    for (; pos < tail_end; ++pos) {
        if (IS_TREE && pos >= old_kv_len && ((anc_mask & (1ul << (pos - old_kv_len))) == 0ul)) continue;
        q4_sdpa_1tok_update(qd, acc,
            float(q4_kv_row(pk_base, k_base, prefix_len, pos)[d]),
            float(q4_kv_row(pv_base, v_base, prefix_len, pos)[d]),
            m_sg, l_sg, tg, sg, lane);
    }
    q4_sdpa_gate_store(acc, l_sg, tg, all_proj, out, s, all_proj_cols, h0, d, sg, lane);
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
    threadgroup Q4FullSdpaTg tg;
    q4_full_sdpa_gate_impl<true>(q_in, k_slab, v_slab, all_proj, row_parent, out, S, old_kv_len, kv_cap, all_proj_cols, prefix_k_slab, prefix_v_slab, prefix_len, prefix_cap, tg, tid3.x, tgid.x, tgid.y);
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
    threadgroup Q4FullSdpaTg tg;
    q4_full_sdpa_gate_impl<false>(q_in, k_slab, v_slab, all_proj, nullptr, out, S, old_kv_len, kv_cap, all_proj_cols, prefix_k_slab, prefix_v_slab, prefix_len, prefix_cap, tg, tid3.x, tgid.x, tgid.y);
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

// Packs per-row 4-token QSA top_blocks [S, btopk] into deduplicated 16-token paged block IDs
// [ceil(S/32), p_max] per 32-row tile in round-robin rank order so every row in the tile
// receives its highest-ranked blocks before any row's tail blocks. Supports up to 65,536
// paged blocks (1M tokens). Grid: (ceil(S / 32), 1, 1), TG: (256, 1, 1).
kernel void q4_qsa_pack_tile_pblks(
    const device int* top_b [[buffer(0)]],
    device int* out_pblks [[buffer(1)]],
    constant uint4& params [[buffer(2)]], // [S, btopk, n_phys_blocks, p_max]
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    const uint S = params.x;
    const uint btopk = params.y;
    const uint n_phys_blocks = params.z;
    const uint p_max = params.w;
    const uint tile = tgid;
    const uint row0 = tile * 32u;
    if (row0 >= S || p_max == 0u) return;

    threadgroup atomic_uint seen[2048];
    threadgroup atomic_uint out_cnt;
    threadgroup uint tg_done;

    const uint n_words = min((n_phys_blocks + 31u) >> 5u, 2048u);
    for (uint w = tid; w < n_words; w += 256u) {
        atomic_store_explicit(&seen[w], 0u, memory_order_relaxed);
    }
    if (tid == 0u) {
        atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
        tg_done = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r_loc = tid >> 5u;
    const uint s_loc = tid & 31u;
    const uint rows_in_tile = min(32u, S - row0);
    device int* out_row = out_pblks + (size_t)tile * (size_t)p_max;

    for (uint r_base = 0u; r_base < btopk; r_base += 8u) {
        const uint r = r_base + r_loc;
        if (r < btopk && s_loc < rows_in_tile) {
            const int raw = top_b[(size_t)(row0 + s_loc) * (size_t)btopk + (size_t)r];
            if (raw >= 0) {
                const uint pblk = uint(raw) >> 2u;
                if (pblk < n_phys_blocks && pblk < 65536u) {
                    const uint mask = 1u << (pblk & 31u);
                    const uint prev = atomic_fetch_or_explicit(&seen[pblk >> 5u], mask, memory_order_relaxed);
                    if ((prev & mask) == 0u) {
                        const uint dst = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                        if (dst < p_max) {
                            out_row[dst] = int(pblk);
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u && atomic_load_explicit(&out_cnt, memory_order_relaxed) >= p_max) {
            tg_done = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_done != 0u) break;
    }

    const uint final_cnt = min(atomic_load_explicit(&out_cnt, memory_order_relaxed), p_max);
    for (uint i = final_cnt + tid; i < p_max; i += 256u) {
        out_row[i] = -1;
    }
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

inline void q4_split_4tok_bf16_step(
    float4 q0a, float4 q0b, float4 q1a, float4 q1b,
    const device bfloat* pk_base, const device bfloat* k_base,
    const device bfloat* pv_base, const device bfloat* v_base,
    uint prefix_len, uint pos, uint d0,
    thread float& m0, thread float& l0, thread float& m1, thread float& l1,
    thread float4& acc0a, thread float4& acc0b, thread float4& acc1a, thread float4& acc1b)
{
    const bool no_pref = (prefix_len == 0u);
    float sc0[4], sc1[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const device bfloat* krow = no_pref ? (k_base + (size_t)(pos + j) * 256u) : q4_kv_row(pk_base, k_base, prefix_len, pos + j);
        const device bfloat4* kp = (const device bfloat4*)(krow + d0);
        const float4 ka = float4(kp[0]), kb = float4(kp[1]);
        sc0[j] = simd_sum(dot(q0a, ka) + dot(q0b, kb));
        sc1[j] = simd_sum(dot(q1a, ka) + dot(q1b, kb));
    }
    float alpha0, alpha1; float4 p0, p1;
    q4_split_4tok_softmax(sc0, sc1, m0, l0, m1, l1, alpha0, p0, alpha1, p1);
    acc0a *= alpha0; acc0b *= alpha0; acc1a *= alpha1; acc1b *= alpha1;
    const float p0a[4] = { p0.x, p0.y, p0.z, p0.w }, p1a[4] = { p1.x, p1.y, p1.z, p1.w };
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const device bfloat* vrow = no_pref ? (v_base + (size_t)(pos + j) * 256u) : q4_kv_row(pv_base, v_base, prefix_len, pos + j);
        const device bfloat4* vp = (const device bfloat4*)(vrow + d0);
        const float4 va = float4(vp[0]), vb = float4(vp[1]);
        acc0a = fma(p0a[j], va, acc0a); acc0b = fma(p0a[j], vb, acc0b);
        acc1a = fma(p1a[j], va, acc1a); acc1b = fma(p1a[j], vb, acc1b);
    }
}

template <bool IS_SPARSE>
static inline void q4_full_tree_sdpa_split_impl(
    const device bfloat* q_in, const device bfloat* k_slab, const device bfloat* v_slab,
    const device int* row_parent, const device int* top_blocks,
    device float* part_o, device float2* part_ml,
    uint S, uint old_kv_len, uint kv_cap, uint n_complete, uint block_topk,
    const device bfloat* prefix_k_slab, const device bfloat* prefix_v_slab,
    uint prefix_len, uint prefix_cap, uint3 tid3, uint3 tgid)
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

    if (IS_SPARSE) {
        const device int* tb = top_blocks + (size_t)s * (size_t)block_topk;
        const uint b_start = (sp * block_topk) >> 3u, b_end = ((sp + 1u) * block_topk) >> 3u;
        for (uint bi = b_start; bi < b_end; ++bi) {
            const int blk_id = tb[bi];
            if (blk_id < 0 || uint(blk_id) >= n_complete) continue;
            q4_split_4tok_bf16_step(q0a, q0b, q1a, q1b, pk_base, k_base, pv_base, v_base, prefix_len, uint(blk_id) * 4u, d0,
                m0, l0, m1, l1, acc0a, acc0b, acc1a, acc1b);
        }
    } else {
        const uint p_start = (sp * old_kv_len) >> 3u, p_end = ((sp + 1u) * old_kv_len) >> 3u;
        uint pos = p_start;
        for (; pos + 4u <= p_end; pos += 4u) {
            q4_split_4tok_bf16_step(q0a, q0b, q1a, q1b, pk_base, k_base, pv_base, v_base, prefix_len, pos, d0,
                m0, l0, m1, l1, acc0a, acc0b, acc1a, acc1b);
        }
        for (; pos < p_end; ++pos) {
            q4_split_1tok_update(q0a, q0b, q1a, q1b, q4_kv_row(pk_base, k_base, prefix_len, pos), q4_kv_row(pv_base, v_base, prefix_len, pos),
                d0, m0, l0, m1, l1, acc0a, acc0b, acc1a, acc1b);
        }
    }
    if (sp == 7u) {
        const ulong anc_mask = q4_build_anc_mask(row_parent, s);
        const uint tail_start = IS_SPARSE ? (n_complete * 4u) : old_kv_len;
        for (uint pos = tail_start; pos < old_kv_len + S; ++pos) {
            if (pos >= old_kv_len && ((anc_mask & (1ul << (pos - old_kv_len))) == 0ul)) continue;
            q4_split_1tok_update(q0a, q0b, q1a, q1b, q4_kv_row(pk_base, k_base, prefix_len, pos), q4_kv_row(pv_base, v_base, prefix_len, pos),
                d0, m0, l0, m1, l1, acc0a, acc0b, acc1a, acc1b);
        }
    }
    q4_split_store(part_o, part_ml, s, h_a, h_b, sp, d0, lane, m0, l0, m1, l1, acc0a, acc0b, acc1a, acc1b);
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
    q4_full_tree_sdpa_split_impl<true>(q_in, k_slab, v_slab, row_parent, top_blocks, part_o, part_ml, S, old_kv_len, kv_cap, n_complete, block_topk, prefix_k_slab, prefix_v_slab, prefix_len, prefix_cap, tid3, tgid);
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
    q4_full_tree_sdpa_split_impl<false>(q_in, k_slab, v_slab, row_parent, nullptr, part_o, part_ml, S, old_kv_len, kv_cap, 0u, 0u, prefix_k_slab, prefix_v_slab, prefix_len, prefix_cap, tid3, tgid);
}

// Q8_GS32 Split-K dense tree/causal SDPA (2 Q-heads/SG, 8 splits, reuses `q4_full_qsa_tree_sdpa_merge_gate`).
// Grid: (2, S, 8), TG: (128, 1, 1).
kernel void q4_full_dense_tree_sdpa_split_q8(
    const device bfloat* q_in [[buffer(0)]],
    const device uchar* k_data [[buffer(1)]], const device bfloat2* k_meta [[buffer(2)]],
    const device uchar* v_data [[buffer(3)]], const device bfloat2* v_meta [[buffer(4)]],
    const device int* row_parent [[buffer(5)]],
    device float* part_o [[buffer(6)]], device float2* part_ml [[buffer(7)]],
    constant uint* params [[buffer(8)]], // [S, old_kv_len, kv_cap, is_tree]
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint S = params[0], old_kv_len = params[1], kv_cap = params[2], is_tree = params[3];
    const uint sg = tid3.x >> 5u, lane = tid3.x & 31u, d0 = lane * 8u, grp = lane >> 2u;
    const uint hk = tgid.x, s = tgid.y, sp = tgid.z;
    if (s >= S || hk >= 2u || sp >= 8u) return;
    const uint h_a = hk * 8u + sg * 2u, h_b = h_a + 1u;
    const device bfloat4* qa_ptr = (const device bfloat4*)(q_in + (s * 16u + h_a) * 256u + d0);
    const device bfloat4* qb_ptr = (const device bfloat4*)(q_in + (s * 16u + h_b) * 256u + d0);
    const float4 q0a = float4(qa_ptr[0]) * 0.0625f, q0b = float4(qa_ptr[1]) * 0.0625f;
    const float4 q1a = float4(qb_ptr[0]) * 0.0625f, q1b = float4(qb_ptr[1]) * 0.0625f;
    float4 acc0a = float4(0.0f), acc0b = float4(0.0f), acc1a = float4(0.0f), acc1b = float4(0.0f);
    float m0 = -1e38f, l0 = 0.0f, m1 = -1e38f, l1 = 0.0f;
    const size_t hbase = (size_t)hk * (size_t)kv_cap;

    const uint p_start = (sp * old_kv_len) >> 3u, p_end = ((sp + 1u) * old_kv_len) >> 3u;
    for (uint pos = p_start; pos < p_end; ++pos) {
        const size_t sidx = hbase + (size_t)pos;
        const bfloat2 km = k_meta[sidx * 8u + grp];
        const float ksc = float(km.x), klo = float(km.y);
        const device uchar4* kp = (const device uchar4*)(k_data + sidx * 256u + d0);
        const float4 ka = fma(float4(kp[0]), ksc, klo), kb = fma(float4(kp[1]), ksc, klo);
        const float s0 = simd_sum(dot(q0a, ka) + dot(q0b, kb));
        const float s1 = simd_sum(dot(q1a, ka) + dot(q1b, kb));
        const float mn0 = max(m0, s0), alpha0 = exp(m0 - mn0), p0 = exp(s0 - mn0);
        l0 = l0 * alpha0 + p0; m0 = mn0;
        const float mn1 = max(m1, s1), alpha1 = exp(m1 - mn1), p1 = exp(s1 - mn1);
        l1 = l1 * alpha1 + p1; m1 = mn1;
        const bfloat2 vm = v_meta[sidx * 8u + grp];
        const float vsc = float(vm.x), vlo = float(vm.y);
        const device uchar4* vp = (const device uchar4*)(v_data + sidx * 256u + d0);
        const float4 va = fma(float4(vp[0]), vsc, vlo), vb = fma(float4(vp[1]), vsc, vlo);
        acc0a = fma(p0, va, acc0a * alpha0); acc0b = fma(p0, vb, acc0b * alpha0);
        acc1a = fma(p1, va, acc1a * alpha1); acc1b = fma(p1, vb, acc1b * alpha1);
    }
    if (sp == 7u) {
        const ulong anc_mask = (is_tree != 0u) ? q4_build_anc_mask(row_parent, s) : 0ul;
        const uint tail_end = (is_tree != 0u) ? (old_kv_len + S) : (old_kv_len + s + 1u);
        for (uint pos = old_kv_len; pos < tail_end; ++pos) {
            if (is_tree != 0u && ((anc_mask & (1ul << (pos - old_kv_len))) == 0ul)) continue;
            const size_t sidx = hbase + (size_t)pos;
            const bfloat2 km = k_meta[sidx * 8u + grp];
            const float ksc = float(km.x), klo = float(km.y);
            const device uchar4* kp = (const device uchar4*)(k_data + sidx * 256u + d0);
            const float4 ka = fma(float4(kp[0]), ksc, klo), kb = fma(float4(kp[1]), ksc, klo);
            const float s0 = simd_sum(dot(q0a, ka) + dot(q0b, kb));
            const float s1 = simd_sum(dot(q1a, ka) + dot(q1b, kb));
            const float mn0 = max(m0, s0), alpha0 = exp(m0 - mn0), p0 = exp(s0 - mn0);
            l0 = l0 * alpha0 + p0; m0 = mn0;
            const float mn1 = max(m1, s1), alpha1 = exp(m1 - mn1), p1 = exp(s1 - mn1);
            l1 = l1 * alpha1 + p1; m1 = mn1;
            const bfloat2 vm = v_meta[sidx * 8u + grp];
            const float vsc = float(vm.x), vlo = float(vm.y);
            const device uchar4* vp = (const device uchar4*)(v_data + sidx * 256u + d0);
            const float4 va = fma(float4(vp[0]), vsc, vlo), vb = fma(float4(vp[1]), vsc, vlo);
            acc0a = fma(p0, va, acc0a * alpha0); acc0b = fma(p0, vb, acc0b * alpha0);
            acc1a = fma(p1, va, acc1a * alpha1); acc1b = fma(p1, vb, acc1b * alpha1);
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

static inline uint q4_radix256_eq_offset(
    uint c_eq, uint tid, uint lane, uint sg,
    threadgroup uint* sg_tot, thread uint& eq_written, thread uint& eq_left,
    thread uint& out_pos
) {
    const uint sg_inc = simd_prefix_inclusive_sum(c_eq);
    if (lane == 31u) sg_tot[sg] = sg_inc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint t = (lane < 8u) ? sg_tot[lane] : 0u;
        const uint exc = simd_prefix_exclusive_sum(t);
        if (lane < 8u) sg_tot[lane] = exc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out_pos = sg_tot[sg] + (sg_inc - c_eq);
    const uint cur_written = eq_written;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 255u) sg_tot[0] = sg_tot[7] + sg_inc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint used = min(sg_tot[0], eq_left);
    eq_written += used;
    eq_left -= used;
    return cur_written;
}

static inline ushort q4_radix256_find_cut16(
    const thread ushort keys[16],
    const thread bool valid[16],
    uint K, uint tid, uint lane, uint sg,
    threadgroup atomic_uint* hist, threadgroup uint* sg_tot,
    threadgroup uint* cut_hi, threadgroup uint* above_hi,
    threadgroup uint* cut_lo, threadgroup uint* above_lo
) {
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    if (tid == 0u) { *cut_hi = 0u; *above_hi = 0u; *cut_lo = 0u; *above_lo = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int i = 0; i < 16; ++i)
        if (valid[i]) atomic_fetch_add_explicit(&hist[keys[i] >> 8u], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dmlx_radix256_find_cut(hist, K, tid, lane, sg, sg_tot, cut_hi, above_hi);
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint target_hi = *cut_hi;
    #pragma unroll
    for (int i = 0; i < 16; ++i)
        if (valid[i] && (uint(keys[i]) >> 8u) == target_hi)
            atomic_fetch_add_explicit(&hist[keys[i] & 0xFFu], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rem_k = (K > *above_hi) ? (K - *above_hi) : 0u;
    if (rem_k > 0u) dmlx_radix256_find_cut(hist, rem_k, tid, lane, sg, sg_tot, cut_lo, above_lo);
    return ushort((target_hi << 8u) | *cut_lo);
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
    bool valid[16];
    const uint block_base = blk * 4096u;
    const size_t row_base = (size_t)row * (size_t)V;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint col4 = block_base + ((uint)i * 256u + tid) * 4u;
        if (col4 + 3u < V) {
            const bfloat4 bv = *((const device bfloat4*)(logits + row_base + (size_t)col4));
            #pragma unroll
            for (int j = 0; j < 4; ++j) { keys[i * 4 + j] = dmlx_bf16_to_sort_key(bv[j]); valid[i * 4 + j] = true; }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint col = col4 + (uint)j;
                valid[i * 4 + j] = (col < V);
                keys[i * 4 + j] = (col < V) ? dmlx_bf16_to_sort_key(logits[row_base + (size_t)col]) : 0x0000u;
            }
        }
    }
    threadgroup atomic_uint hist[256], out_cursor;
    threadgroup uint sg_tot[8], cut_hi, above_hi, cut_lo, above_lo;
    const ushort cut_key = q4_radix256_find_cut16(keys, valid, K, tid, lane, sg, hist, sg_tot, &cut_hi, &above_hi, &cut_lo, &above_lo);

    const size_t out_base = ((size_t)row * (size_t)B + (size_t)blk) * (size_t)K;
    if (tid == 0u) atomic_store_explicit(&out_cursor, 0u, memory_order_relaxed);
    if (tid < K) { cand_val[out_base + tid] = -INFINITY; cand_id[out_base + tid] = 0x7fffffff; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint col4 = block_base + ((uint)i * 256u + tid) * 4u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (valid[i * 4 + j] && keys[i * 4 + j] > cut_key) {
                const uint dst = atomic_fetch_add_explicit(&out_cursor, 1u, memory_order_relaxed);
                if (dst < K) {
                    const uint col = col4 + (uint)j;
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
        for (int j = 0; j < 4; ++j) if (valid[i * 4 + j] && keys[i * 4 + j] == cut_key) c_eq++;
        const uint cur_left = eq_left;
        uint pos = 0u;
        const uint cur_written = q4_radix256_eq_offset(c_eq, tid, lane, sg, sg_tot, eq_written, eq_left, pos);
        if (c_eq > 0u && pos < cur_left) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (valid[i * 4 + j] && keys[i * 4 + j] == cut_key && pos < cur_left) {
                    const uint col = col4 + (uint)j;
                    cand_val[out_base + cur_written + pos] = float(logits[row_base + (size_t)col]);
                    cand_id[out_base + cur_written + pos] = (int)col;
                    pos++;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
    float vals[16]; int ids[16]; ushort keys[16]; bool valid[16];
    const size_t in_base = (size_t)row * (size_t)N;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint col = (uint)i * 256u + tid;
        if (col < N) {
            const float v = cand_val[in_base + col];
            const int id = cand_id[in_base + col];
            vals[i] = v; ids[i] = id; valid[i] = (id != 0x7fffffff);
            keys[i] = valid[i] ? dmlx_bf16_to_sort_key(bfloat(v)) : 0x0000u;
        } else {
            vals[i] = -INFINITY; ids[i] = 0x7fffffff; valid[i] = false; keys[i] = 0x0000u;
        }
    }
    if (tid == 0u) atomic_store_explicit(&sc.out_cursor, 0u, memory_order_relaxed);
    if (tid < 64u) { sc.top_val[tid] = -INFINITY; sc.top_id[tid] = 0x7fffffff; }
    const ushort cut_key = q4_radix256_find_cut16(keys, valid, K, tid, lane, sg, sc.hist, sc.sg_tot, &sc.cut_hi, &sc.above_hi, &sc.cut_lo, &sc.above_lo);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (valid[i] && keys[i] > cut_key) {
            const uint dst = atomic_fetch_add_explicit(&sc.out_cursor, 1u, memory_order_relaxed);
            if (dst < K) { sc.top_val[dst] = vals[i]; sc.top_id[dst] = ids[i]; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint eq_written = min(atomic_load_explicit(&sc.out_cursor, memory_order_relaxed), K);
    uint eq_left = (K > eq_written) ? (K - eq_written) : 0u;
    for (int i = 0; i < 16 && eq_left > 0u; ++i) {
        const uint c_eq = (valid[i] && keys[i] == cut_key) ? 1u : 0u;
        const uint cur_left = eq_left;
        uint pos = 0u;
        const uint cur_written = q4_radix256_eq_offset(c_eq, tid, lane, sg, sc.sg_tot, eq_written, eq_left, pos);
        if (c_eq != 0u && pos < cur_left) { sc.top_val[cur_written + pos] = vals[i]; sc.top_id[cur_written + pos] = ids[i]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
// Uses SD=2 (DF_SLICE=16, 4 Q-heads/TG, inline L1 Q streaming) to eliminate Apple GPU register spills.
// Grid: (4 = 2 kv_heads * 2 head_groups, 16 splits, 1), TG: (256, 1, 1). Writes exact same part_o / part_ml layout.
kernel void q4_full_dense_tree_sdpa_split_mma(
    const device bfloat* q_in         [[buffer(0)]], // [S, 16, 256]
    const device bfloat* k_slab       [[buffer(1)]], // [2, kv_cap, 256]
    const device bfloat* v_slab       [[buffer(2)]], // [2, kv_cap, 256]
    const device int* row_parent      [[buffer(3)]], // [S]
    device float* part_o              [[buffer(4)]], // [S, 16, 16, 256]
    device float2* part_ml            [[buffer(5)]], // [S, 16, 16]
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
    constexpr uint SD = 2u;
    constexpr uint D_SLICE = HD / SD;     // 128
    constexpr uint DF_SLICE = D_SLICE / 8u; // 16
    constexpr uint KT = BK / 8u;          // 2
    constexpr uint LDK = HD + 8u;         // 264
    constexpr uint NT = 256u;
    constexpr uint V4_PER_ROW = HD / 4u;  // 64
    constexpr uint TOTAL_V4 = BK * V4_PER_ROW; // 1024

    threadgroup bfloat ks[BK * LDK];
    threadgroup bfloat vs[BK * LDK];
    threadgroup float2 s_red[4][SD][KT][32];

    const uint hk = tgid.x >> 1u;
    const uint grp = tgid.x & 1u;
    const uint sp = tgid.y;
    if (hk >= 2u || sp >= 16u) return;

    const uint local_h = sg >> 1u;
    const uint sg_d = sg & 1u;
    const uint d_off = sg_d * D_SLICE;
    const uint h = hk * 8u + grp * 4u + local_h;
    const uint fm = dmlx_mma_fm(lane);
    const uint fn = dmlx_mma_fn(lane);
    const bool row_ok = (fm < S);
    const uint r_clamped = min(fm, S - 1u);

    uint anc_mask = 0u;
    if (sp == 15u && row_ok) {
        const uint max_s = min(S, 8u);
        int cur = int(fm);
        for (uint step = 0u; step < 8u && cur >= 0 && uint(cur) < max_s; ++step) {
            anc_mask |= (1u << uint(cur));
            cur = row_parent[cur];
        }
    }

    const device bfloat* qrow = q_in + (ulong(r_clamped) * 16u + ulong(h)) * ulong(HD) + d_off + fn;
    simdgroup_matrix<float, 8, 8> of[DF_SLICE];
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < DF_SLICE; ++d) {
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

    for (uint j0 = j_start; j0 < j_end; j0 += BK) {
        for (uint i = tid; i < TOTAL_V4; i += NT) {
            const uint row_k = i >> 6u;
            const uint col = i & 63u;
            const uint j = j0 + row_k;
            const bool ok = (j < j_end);
            *((threadgroup bfloat4*)(ks + row_k * LDK + col * 4u)) =
                ok ? ((const device bfloat4*)q4_kv_row(pk_base, k_base, prefix_len, j))[col] : bfloat4(0);
            *((threadgroup bfloat4*)(vs + row_k * LDK + col * 4u)) =
                ok ? ((const device bfloat4*)q4_kv_row(pv_base, v_base, prefix_len, j))[col] : bfloat4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> sf[KT];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) sf[t] = simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < DF_SLICE; ++d) {
            simdgroup_matrix<bfloat, 8, 8> mq;
            const bfloat2 q2 = row_ok ? *((const device bfloat2*)(qrow + d * 8u)) : bfloat2(bfloat(0.0f));
            mq.thread_elements()[0] = q2.x;
            mq.thread_elements()[1] = q2.y;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < KT; ++t) {
                simdgroup_matrix<bfloat, 8, 8> mk;
                simdgroup_load(mk, ks + t * 8u * LDK + d_off + d * 8u, LDK, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(sf[t], mq, mk, sf[t]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) {
            s_red[local_h][sg_d][t][lane] = float2(sf[t].thread_elements()[0], sf[t].thread_elements()[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool all_old = (j0 + BK <= old_kv_len) && (j0 + BK <= j_end);
        float tmax = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) {
            const float2 sum_t = s_red[local_h][0][t][lane] + s_red[local_h][1][t][lane];
            const float raw_s[2] = { sum_t.x, sum_t.y };
            #pragma clang loop unroll(full)
            for (uint e = 0u; e < 2u; ++e) {
                const uint kpos = j0 + t * 8u + fn + e;
                bool vis = row_ok && (kpos < j_end);
                if (vis && !all_old && kpos >= old_kv_len) {
                    vis = ((anc_mask & (1u << (kpos - old_kv_len))) != 0u);
                }
                const float v = vis ? raw_s[e] * scale : -INFINITY;
                sf[t].thread_elements()[e] = v;
                tmax = max(tmax, v);
            }
        }
        simdgroup_matrix<bfloat, 8, 8> pb[KT];
        dmlx_mma_online_softmax_rescale_8x8<KT, DF_SLICE>(sf, tmax, m, l, pb, of);
        dmlx_mma_pv_8x8<KT, DF_SLICE, LDK>(pb, vs + d_off, of);
        if (j0 + BK < j_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_ok) {
        const size_t slot = ((size_t)fm * 16u + (size_t)h) * 16u + (size_t)sp;
        if (sg_d == 0u && fn == 0u) {
            part_ml[slot] = float2((m > -1e30f) ? (m * M_LN2_F) : -1e38f, l);
        }
        device float* op = part_o + slot * 256u + d_off + fn;
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < DF_SLICE; ++d) {
            op[d * 8u]      = of[d].thread_elements()[0];
            op[d * 8u + 1u] = of[d].thread_elements()[1];
        }
    }
}



template <uint NSPLIT>
kernel void q4_merge_gate_tpl(
    const device float* part_o [[buffer(0)]], const device float2* part_ml [[buffer(1)]],
    const device bfloat* all_proj [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant uint& S [[buffer(4)]], constant uint& all_proj_cols [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint d = tid3.x, h = tgid.x, s = tgid.y;
    if (s >= S || h >= 16u) return;
    const size_t base_slot = ((size_t)s * 16u + (size_t)h) * NSPLIT;
    const float a_f = dmlx_splitk_merge_elem<NSPLIT, false>(part_o, part_ml, base_slot, 256u, d);
    const bfloat a_val = bfloat(a_f);
    const bfloat gs = bfloat(1.0f / (1.0f + exp(-float(all_proj[s * all_proj_cols + h * 512u + 256u + d]))));
    out[(s * 16u + h) * 256u + d] = bfloat(float(a_val) * float(gs));
}

template [[host_name("q4_full_qsa_tree_sdpa_merge_gate")]] kernel void q4_merge_gate_tpl<8u>(
    const device float*, const device float2*, const device bfloat*, device bfloat*, constant uint&, constant uint&, uint3, uint3);
template [[host_name("q4_full_qsa_tree_sdpa_merge_gate_16")]] kernel void q4_merge_gate_tpl<16u>(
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

// Grid: (2, 1, 1), TG: (256, 1, 1).
kernel void q4_kv_compact_q8(
    device uchar* k_data [[buffer(0)]], device uint* k_meta [[buffer(1)]],
    device uchar* v_data [[buffer(2)]], device uint* v_meta [[buffer(3)]],
    const device int* acc_path [[buffer(4)]], constant uint* params [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    threadgroup uchar tg_d[32u * 256u];
    threadgroup uint tg_m[32u * 8u];
    dmlx_kv_compact_q8_impl<32u>(k_data, k_meta, v_data, v_meta, acc_path, params[0], params[1], params[2], tgid.x, tid3.x, tg_d, tg_m);
}

kernel void q4_kv_compact_q8_gpu(
    device uchar* k_data [[buffer(0)]], device uint* k_meta [[buffer(1)]],
    device uchar* v_data [[buffer(2)]], device uint* v_meta [[buffer(3)]],
    const device int* acc_path [[buffer(4)]], constant uint* params [[buffer(5)]],
    const device uint* acc_meta [[buffer(6)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    threadgroup uchar tg_d[32u * 256u];
    threadgroup uint tg_m[32u * 8u];
    if (acc_meta[1] != 0u) return;
    dmlx_kv_compact_q8_impl<32u>(k_data, k_meta, v_data, v_meta, acc_path, params[0], params[1], acc_meta[0], tgid.x, tid3.x, tg_d, tg_m);
}

// ---------------------------------------------------------------------------
// 6. MoE: Router FP32-output GEMM (M8/M16/M32) + TopK8+Pack + QMV + SG8 + Prefill
// ---------------------------------------------------------------------------
template <uint MT, uint NT, uint NSG>
kernel void q4_router_gemm_tpl(
    const device bfloat* x [[buffer(0)]], const device bfloat* w_t [[buffer(1)]],
    device float* logits [[buffer(2)]], constant uint& S [[buffer(3)]],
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
                logits[(size_t)row * 256u + col0 + tile * 8u + r] = sum;
            }
        }
    }
}

template [[host_name("q4_router_gemm")]] kernel void q4_router_gemm_tpl<1u, 2u, 4u>(
    const device bfloat*, const device bfloat*, device float*, constant uint&, uint3, uint3);
template [[host_name("q4_router_gemm_m16")]] kernel void q4_router_gemm_tpl<2u, 2u, 4u>(
    const device bfloat*, const device bfloat*, device float*, constant uint&, uint3, uint3);
template [[host_name("q4_router_gemm_m32")]] kernel void q4_router_gemm_tpl<4u, 1u, 8u>(
    const device bfloat*, const device bfloat*, device float*, constant uint&, uint3, uint3);

template <typename IdxT>
static inline void q4_router_row_topk8(
    const device float* logits, device float* top_w, threadgroup IdxT* tg_out, uint row, uint lane
) {
    float vals[8];
    uint idxs[8];
    for (uint i = 0u; i < 8u; ++i) {
        const uint idx = lane + i * 32u;
        vals[i] = logits[(size_t)row * 256u + idx];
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
        const float gmax = simd_max(lmax);
        const uint winner = simd_min((lmax == gmax) ? idxs[lpos] : 0xFFFFFFFFu);
        top_v[k] = gmax;
        top_i[k] = winner;
        if (idxs[lpos] == winner) vals[lpos] = -1e38f;
    }
    const float e = (lane < 8u) ? exp(top_v[lane] - top_v[0]) : 0.0f;
    const float denom = simd_sum(e);
    if (lane < 8u) {
        tg_out[row * 8u + lane] = IdxT(top_i[lane]);
        top_w[row * 8u + lane] = e / denom;
    }
}

static inline uint q4_sg8_scan_u32(
    uint v, uint sg, uint lane,
    threadgroup uint* tg_sums, threadgroup uint* tg_off, threadgroup uint& tg_tot
) {
    const uint pos = simd_prefix_exclusive_sum(v);
    const uint s = simd_sum(v);
    if (lane == 0u) tg_sums[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint sv = (lane < 8u) ? tg_sums[lane] : 0u;
        const uint off = simd_prefix_exclusive_sum(sv);
        const uint tot = simd_sum(sv);
        if (lane < 8u) tg_off[lane] = off;
        if (lane == 0u) tg_tot = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tg_off[sg] + pos;
}

kernel void q4_router_topk8_pack(
    const device float* logits [[buffer(0)]],
    device float* top_w [[buffer(1)]],
    device uint* u_experts [[buffer(2)]],
    device uint* u_masks [[buffer(3)]],
    device uint* u_slots [[buffer(4)]],
    constant uint& S [[buffer(5)]],
    device uint* indirect_args [[buffer(6)]],
    uint tid [[thread_position_in_threadgroup]])
{
    const uint sg = tid >> 5u, lane = tid & 31u, total_pairs = S * 8u;
    threadgroup uint tg_idx[64];
    if (sg < S) q4_router_row_topk8(logits, top_w, tg_idx, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint mask = 0u, slots = 0u;
    for (uint i = 0u; i < total_pairs; ++i) {
        if (tg_idx[i] == tid) {
            const uint t = i >> 3u, k = i & 7u;
            mask |= (1u << t);
            slots |= (k << (4u * t));
        }
    }
    const uint cnt = popcount(mask);
    const uint is_mma = (cnt >= 3u) ? 1u : 0u;
    const uint is_qmv = (cnt == 1u || cnt == 2u) ? 1u : 0u;
    threadgroup uint tg_s[8], tg_o[8], tg_mma_tot, tg_qmv_tot;
    const uint mma_pos = q4_sg8_scan_u32(is_mma, sg, lane, tg_s, tg_o, tg_mma_tot);
    const uint qmv_pos = q4_sg8_scan_u32(is_qmv, sg, lane, tg_s, tg_o, tg_qmv_tot);
    if (is_mma || is_qmv) {
        const uint pos = is_mma ? mma_pos : (tg_mma_tot + qmv_pos);
        u_experts[pos] = tid; u_masks[pos] = mask; u_slots[pos] = slots;
    }
    if (tid == 0u) {
        indirect_args[0] = 16u; indirect_args[1] = tg_mma_tot; indirect_args[2] = 1u;
        indirect_args[3] = 32u; indirect_args[4] = tg_mma_tot; indirect_args[5] = 1u;
        indirect_args[6] = 32u; indirect_args[7] = tg_qmv_tot; indirect_args[8] = 1u;
        indirect_args[9] = 64u; indirect_args[10] = tg_qmv_tot; indirect_args[11] = 1u;
    }
}

// Zero-replay speculative router pack (S <= 8) for StreamingMoE: checks every active
// expert against the persistent per-layer resident slot map. On 100% resident hit,
// emits normal `indirect_args` and `trace_cnt` so MoE + downstream layers run in the
// same CB with zero CPU sync. On any miss, records `spec_status[0] = layer`, saves
// `indirect_args` into `indirect_saved`, and zeroes `indirect_args` + downstream
// `gate_args[gate_after .. spec_status[1])` so the CB exits cleanly with zero replay.
kernel void q4_router_topk8_pack_stream_spec(
    const device float* logits [[buffer(0)]],
    device float* top_w [[buffer(1)]],
    device uint* u_experts [[buffer(2)]],
    device uint* u_masks [[buffer(3)]],
    device uint* u_slots [[buffer(4)]],
    device uint* indirect_args [[buffer(5)]],
    device uint* indirect_saved [[buffer(6)]],
    const device uint* resident_map [[buffer(7)]],
    device uint* gate_args [[buffer(8)]],
    device uint* spec_status [[buffer(9)]],
    device uchar* trace_cnt [[buffer(10)]],
    constant uint4& params [[buffer(11)]],
    uint tid [[thread_position_in_threadgroup]])
{
    const uint S = params.x;
    const uint layer = params.y;
    const uint gate_after = params.z;
    const uint sg = tid >> 5u, lane = tid & 31u, total_pairs = S * 8u;
    threadgroup uint tg_idx[64];
    if (sg < S) q4_router_row_topk8(logits, top_w, tg_idx, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint mask = 0u, slots = 0u;
    for (uint i = 0u; i < total_pairs; ++i) {
        if (tg_idx[i] == tid) {
            const uint t = i >> 3u, k = i & 7u;
            mask |= (1u << t);
            slots |= (k << (4u * t));
        }
    }
    const uint cnt = popcount(mask);
    trace_cnt[tid] = uchar(min(cnt, 255u));
    const uint is_mma = (cnt >= 3u) ? 1u : 0u;
    const uint is_qmv = (cnt == 1u || cnt == 2u) ? 1u : 0u;
    const uint is_miss = (cnt > 0u && resident_map[tid] == 0xFFFFFFFFu) ? 1u : 0u;

    threadgroup uint tg_s[8], tg_o[8], tg_mma_tot, tg_qmv_tot, tg_miss_tot;
    const uint mma_pos = q4_sg8_scan_u32(is_mma, sg, lane, tg_s, tg_o, tg_mma_tot);
    const uint qmv_pos = q4_sg8_scan_u32(is_qmv, sg, lane, tg_s, tg_o, tg_qmv_tot);
    (void)q4_sg8_scan_u32(is_miss, sg, lane, tg_s, tg_o, tg_miss_tot);

    if (is_mma || is_qmv) {
        const uint pos = is_mma ? mma_pos : (tg_mma_tot + qmv_pos);
        u_experts[pos] = tid; u_masks[pos] = mask; u_slots[pos] = slots;
    }

    if (tg_miss_tot == 0u) {
        if (tid == 0u) {
            indirect_args[0] = 16u; indirect_args[1] = tg_mma_tot; indirect_args[2] = 1u;
            indirect_args[3] = 32u; indirect_args[4] = tg_mma_tot; indirect_args[5] = 1u;
            indirect_args[6] = 32u; indirect_args[7] = tg_qmv_tot; indirect_args[8] = 1u;
            indirect_args[9] = 64u; indirect_args[10] = tg_qmv_tot; indirect_args[11] = 1u;
        }
    } else {
        if (tid == 0u) {
            indirect_saved[0] = 16u; indirect_saved[1] = tg_mma_tot; indirect_saved[2] = 1u;
            indirect_saved[3] = 32u; indirect_saved[4] = tg_mma_tot; indirect_saved[5] = 1u;
            indirect_saved[6] = 32u; indirect_saved[7] = tg_qmv_tot; indirect_saved[8] = 1u;
            indirect_saved[9] = 64u; indirect_saved[10] = tg_qmv_tot; indirect_saved[11] = 1u;
            for (uint i = 0u; i < 12u; ++i) indirect_args[i] = 0u;
        }
        dmlx_stream_gate_abort(gate_args, spec_status, layer, gate_after, tid, 256u);
    }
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
    float ag0[4] = {0, 0, 0, 0}, au0[4] = {0, 0, 0, 0}, ag1[4] = {0, 0, 0, 0}, au1[4] = {0, 0, 0, 0};
    const long rg0 = (long)e * 1024 + ng_base, ru0 = rg0 + 512;
    for (uint it = 0u; it < 4u; ++it) {
        const uint g = it * 8u + gl, k0 = g * 64u + sub * 16u;
        const device bfloat4* x4a = (const device bfloat4*)(xr0 + k0);
        const float4 a0 = float4(x4a[0]), a1 = float4(x4a[1]), a2 = float4(x4a[2]), a3 = float4(x4a[3]);
        const float4 sa = a0 + a1 + a2 + a3;
        const float xs0 = (sa.x + sa.y) + (sa.z + sa.w);
        float4 b0 = float4(0.0f), b1 = float4(0.0f), b2 = float4(0.0f), b3 = float4(0.0f);
        float xs1 = 0.0f;
        if (has1) {
            const device bfloat4* x4b = (const device bfloat4*)(xr1 + k0);
            b0 = float4(x4b[0]); b1 = float4(x4b[1]); b2 = float4(x4b[2]); b3 = float4(x4b[3]);
            const float4 sb = b0 + b1 + b2 + b3;
            xs1 = (sb.x + sb.y) + (sb.z + sb.w);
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
            ag0[r] += dmlx_q4_dot16_half2(wdg[r], a0, a1, a2, a3) * scg[r] + xs0 * big[r];
            au0[r] += dmlx_q4_dot16_half2(wdu[r], a0, a1, a2, a3) * scu[r] + xs0 * biu[r];
            if (has1) {
                ag1[r] += dmlx_q4_dot16_half2(wdg[r], b0, b1, b2, b3) * scg[r] + xs1 * big[r];
                au1[r] += dmlx_q4_dot16_half2(wdu[r], b0, b1, b2, b3) * scu[r] + xs1 * biu[r];
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const float sg0 = simd_sum(ag0[r]), su0 = simd_sum(au0[r]);
        if (lane == 0u) mid[(size_t)os0 * 512u + (size_t)(ng_base + (long)r)] = bfloat(float(bfloat(sg0 / (1.0f + exp(-sg0)))) * float(bfloat(su0)));
        if (has1) {
            const float sg1 = simd_sum(ag1[r]), su1 = simd_sum(au1[r]);
            if (lane == 0u) mid[(size_t)os1 * 512u + (size_t)(ng_base + (long)r)] = bfloat(float(bfloat(sg1 / (1.0f + exp(-sg1)))) * float(bfloat(su1)));
        }
    }
}

inline void q4_moe_down_qmv_impl(
    const device bfloat* mid, uint e, uint os0, uint os1, bool has1,
    const device uchar* w_d, const device bfloat* sc_d, const device bfloat* bs_d,
    device bfloat* d_out, uint tgx, uint sg, uint lane
) {
    const uint g = lane >> 2u, sub = lane & 3u, k0 = g * 64u + sub * 16u;
    const device bfloat4* x4a = (const device bfloat4*)(mid + (size_t)os0 * 512u + k0);
    const float4 a0 = float4(x4a[0]), a1 = float4(x4a[1]), a2 = float4(x4a[2]), a3 = float4(x4a[3]);
    const float4 sa = a0 + a1 + a2 + a3;
    const float xs0 = (sa.x + sa.y) + (sa.z + sa.w);
    float4 b0 = float4(0.0f), b1 = float4(0.0f), b2 = float4(0.0f), b3 = float4(0.0f);
    float xs1 = 0.0f;
    if (has1) {
        const device bfloat4* x4b = (const device bfloat4*)(mid + (size_t)os1 * 512u + k0);
        b0 = float4(x4b[0]); b1 = float4(x4b[1]); b2 = float4(x4b[2]); b3 = float4(x4b[3]);
        const float4 sb = b0 + b1 + b2 + b3;
        xs1 = (sb.x + sb.y) + (sb.z + sb.w);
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
            v0[j] = dmlx_q4_dot16_half2(wds[j], a0, a1, a2, a3) * scs[j] + xs0 * bis[j];
            if (has1) v1[j] = dmlx_q4_dot16_half2(wds[j], b0, b1, b2, b3) * scs[j] + xs1 * bis[j];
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

template <int NR>
static inline void q4_bf16_mma_dot_rows(
    const device bfloat* x0, const device bfloat* x1,
    const device uchar* w_base, const device bfloat* sc_base, const device bfloat* bs_base,
    const thread long r_idx[NR], int n_groups, uint fn_,
    thread float2 out_v[NR]
) {
    const long row_bytes = long(n_groups) * 32;
    #pragma unroll
    for (int i = 0; i < NR; ++i) out_v[i] = float2(0.0f);
    for (int g = 0; g < n_groups; ++g) {
        simdgroup_matrix<float, 8, 8> acc[NR];
        #pragma unroll
        for (int i = 0; i < NR; ++i) acc[i] = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(0.0f);
        for (int qd = 0; qd < 2; ++qd) {
            const int kq = g * 64 + qd * 32;
            uint wd[NR];
            #pragma unroll
            for (int i = 0; i < NR; ++i)
                wd[i] = ((const device uint*)(w_base + r_idx[i] * row_bytes + (long)g * 32 + qd * 16))[fn_ >> 1u];
            dmlx_q4_bf16_mma_step<NR>(*((const device bfloat4*)(x0 + kq)), *((const device bfloat4*)(x1 + kq)), wd, acc, xsum);
        }
        xsum = dmlx_mma_xsum_reduce(xsum);
        #pragma unroll
        for (int i = 0; i < NR; ++i) {
            const float sc = float(sc_base[r_idx[i] * n_groups + g]), bi = float(bs_base[r_idx[i] * n_groups + g]);
            out_v[i] += sc * float2(acc[i].thread_elements()[0], acc[i].thread_elements()[1]) + (bi - 128.0f * sc) * xsum;
        }
    }
}

static inline uint q4_unpack_mask_slots(
    uint m, uint sl, uint tid,
    threadgroup uint* tg_toks, threadgroup uint* tg_oslots, threadgroup uint* tg_cnt
) {
    if (tid == 0u) {
        uint cnt = 0u;
        while (m) {
            const uint t = ctz(m); m &= (m - 1u);
            if (tg_toks != nullptr) tg_toks[cnt] = t;
            tg_oslots[cnt] = t * 8u + ((sl >> (4u * t)) & 7u);
            cnt++;
        }
        tg_cnt[0] = cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tg_cnt[0];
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
    const uint cnt = q4_unpack_mask_slots(u_masks[u], u_slots[u], tid, tg_toks, tg_oslots, tg_cnt);
    if (cnt == 0u) return;
    const uint fm = dmlx_mma_fm(lane), fn_ = dmlx_mma_fn(lane);
    const bool r0 = fn_ < cnt, r1 = (fn_ + 1u) < cnt;
    const uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    const device bfloat* x0 = x + (size_t)tg_toks[min(fn_, cnt - 1u)] * 2048u + kx;
    const device bfloat* x1 = x + (size_t)tg_toks[min(fn_ + 1u, cnt - 1u)] * 2048u + kx;
    const long ng0 = (long)tgid.x * 32 + (long)sg * 8 + (long)fm;
    const long row_g0 = (long)e * 1024 + ng0, row_u0 = row_g0 + 512;
    float2 out_v[2];
    if (LOWREG) {
        const long rg[1] = { row_g0 }, ru[1] = { row_u0 };
        q4_bf16_mma_dot_rows<1>(x0, x1, w_gu, sc_gu, bs_gu, rg, 32, fn_, &out_v[0]);
        q4_bf16_mma_dot_rows<1>(x0, x1, w_gu, sc_gu, bs_gu, ru, 32, fn_, &out_v[1]);
    } else {
        const long rr[2] = { row_g0, row_u0 };
        q4_bf16_mma_dot_rows<2>(x0, x1, w_gu, sc_gu, bs_gu, rr, 32, fn_, out_v);
    }
    const size_t n_col = (size_t)ng0;
    if (r0) mid[(size_t)tg_oslots[fn_] * 512u + n_col] = bfloat(float(bfloat(out_v[0].x / (1.0f + exp(-out_v[0].x)))) * float(bfloat(out_v[1].x)));
    if (r1) mid[(size_t)tg_oslots[fn_ + 1u] * 512u + n_col] = bfloat(float(bfloat(out_v[0].y / (1.0f + exp(-out_v[0].y)))) * float(bfloat(out_v[1].y)));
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
    const uint cnt = q4_unpack_mask_slots(u_masks[u], u_slots[u], tid, nullptr, tg_oslots, tg_cnt);
    if (cnt == 0u) return;
    const uint fm = dmlx_mma_fm(lane), fn_ = dmlx_mma_fn(lane);
    const bool r0 = fn_ < cnt, r1 = (fn_ + 1u) < cnt;
    const uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    const device bfloat* x0 = mid + (size_t)tg_oslots[min(fn_, cnt - 1u)] * 512u + kx;
    const device bfloat* x1 = mid + (size_t)tg_oslots[min(fn_ + 1u, cnt - 1u)] * 512u + kx;
    const long n0 = (long)tgid.x * 64 + (long)sg * 16 + (long)fm;
    const long r0_row = (long)e * 2048 + n0;
    float2 out_v[2];
    if (LOWREG) {
        const long r_a[1] = { r0_row }, r_b[1] = { r0_row + 8 };
        q4_bf16_mma_dot_rows<1>(x0, x1, w_d, sc_d, bs_d, r_a, 8, fn_, &out_v[0]);
        q4_bf16_mma_dot_rows<1>(x0, x1, w_d, sc_d, bs_d, r_b, 8, fn_, &out_v[1]);
    } else {
        const long rr[2] = { r0_row, r0_row + 8 };
        q4_bf16_mma_dot_rows<2>(x0, x1, w_d, sc_d, bs_d, rr, 8, fn_, out_v);
    }
    if (r0) { d_out[(size_t)tg_oslots[fn_] * 2048u + (size_t)n0] = bfloat(out_v[0].x); d_out[(size_t)tg_oslots[fn_] * 2048u + (size_t)(n0 + 8)] = bfloat(out_v[1].x); }
    if (r1) { d_out[(size_t)tg_oslots[fn_ + 1u] * 2048u + (size_t)n0] = bfloat(out_v[0].y); d_out[(size_t)tg_oslots[fn_ + 1u] * 2048u + (size_t)(n0 + 8)] = bfloat(out_v[1].y); }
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
    const device float* logits [[buffer(0)]],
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

    for (uint s = sg; s < S; s += 8u) q4_router_row_topk8(logits, top_w, tg_exp, s, lane);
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

    threadgroup uint tg_s[8], tg_o[8], tg_tot_p, tg_tot_qmv, tg_tot_mma;
    const uint p_base = q4_sg8_scan_u32(cnt, sg, lane, tg_s, tg_o, tg_tot_p);
    const uint q_idx = q4_sg8_scan_u32(n_qmv, sg, lane, tg_s, tg_o, tg_tot_qmv);
    const uint w_off = q4_sg8_scan_u32(n_mma, sg, lane, tg_s, tg_o, tg_tot_mma);

    atomic_store_explicit(&tg_acnt[tid], p_base, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total_pairs; i += 256u) {
        const uint dst = atomic_fetch_add_explicit(&tg_acnt[uint(tg_exp[i])], 1u, memory_order_relaxed);
        u_pairs[dst] = ushort(i);
    }

    if (cnt > 0u) {
        if (n_qmv > 0u) {
            u_work_exp[q_idx] = tid; u_work_off[q_idx] = p_base; u_work_cnt[q_idx] = cnt;
        } else {
            const uint w_base = 256u + w_off;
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


// LES 2.0 cross-layer lookahead router histogram: tallies top-8 expert hit counts
// across all S rows into a 1 KiB shared buffer (`out_counts[256]`) for CPU frequency ranking.
kernel void q4_router_topk8_counts(
    const device float* logits [[buffer(0)]],
    device uint* out_counts [[buffer(1)]],
    constant uint& S [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup atomic_uint tg_acnt[256];
    dmlx_router_topk_counts_impl<float, 256u, 8u>(logits, out_counts, tg_acnt, S, tid);
}

// Contiguous per-expert offsets inside LrfuExpertCache DMA slab (H=2048, I=512, gs=64).
constant uint Q4_STREAM_GU_W_OFF  = 0u;
constant uint Q4_STREAM_GU_SC_OFF = 1048576u;
constant uint Q4_STREAM_GU_BS_OFF = 1114112u;
constant uint Q4_STREAM_DN_W_OFF  = 1179648u;
constant uint Q4_STREAM_DN_SC_OFF = 1703936u;
constant uint Q4_STREAM_DN_BS_OFF = 1736704u;

kernel void q4_moe_gu_qmv_stream(
    const device bfloat* x [[buffer(0)]], const device uint* u_experts [[buffer(1)]],
    const device uint* u_masks [[buffer(2)]], const device uint* u_slots [[buffer(3)]],
    const device uchar* slab [[buffer(4)]], const device uint* slot_map [[buffer(5)]],
    device bfloat* mid [[buffer(6)]], const device uint* indirect_args [[buffer(7)]],
    constant uint& slot_stride [[buffer(8)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint u = indirect_args[1] + tgid.y;
    const uint e = u_experts[u];
    if (e >= 256u) return;
    const uint slot = slot_map[e];
    if (slot == 0xFFFFFFFFu) return;
    const device uchar* base = slab + (size_t)slot * (size_t)slot_stride;
    const uint m = u_masks[u], sl = u_slots[u];
    const uint t0 = ctz(m), m2 = m & (m - 1u);
    const bool has1 = (m2 != 0u);
    const uint t1 = has1 ? ctz(m2) : t0;
    const uint os0 = t0 * 8u + ((sl >> (4u * t0)) & 7u), os1 = t1 * 8u + ((sl >> (4u * t1)) & 7u);
    q4_moe_gu_qmv_impl(
        x, 0u, t0, t1, has1, os0, os1,
        base + Q4_STREAM_GU_W_OFF,
        (const device bfloat*)(base + Q4_STREAM_GU_SC_OFF),
        (const device bfloat*)(base + Q4_STREAM_GU_BS_OFF),
        mid, tgid.x, tid3.x >> 5u, tid3.x & 31u);
}

kernel void q4_moe_down_qmv_stream(
    const device bfloat* mid [[buffer(0)]], const device uint* u_experts [[buffer(1)]],
    const device uint* u_masks [[buffer(2)]], const device uint* u_slots [[buffer(3)]],
    const device uchar* slab [[buffer(4)]], const device uint* slot_map [[buffer(5)]],
    device bfloat* d_out [[buffer(6)]], const device uint* indirect_args [[buffer(7)]],
    constant uint& slot_stride [[buffer(8)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint u = indirect_args[1] + tgid.y;
    const uint e = u_experts[u];
    if (e >= 256u) return;
    const uint slot = slot_map[e];
    if (slot == 0xFFFFFFFFu) return;
    const device uchar* base = slab + (size_t)slot * (size_t)slot_stride;
    const uint m = u_masks[u], sl = u_slots[u];
    const uint t0 = ctz(m), m2 = m & (m - 1u);
    const bool has1 = (m2 != 0u);
    const uint t1 = has1 ? ctz(m2) : t0;
    const uint os0 = t0 * 8u + ((sl >> (4u * t0)) & 7u), os1 = t1 * 8u + ((sl >> (4u * t1)) & 7u);
    q4_moe_down_qmv_impl(
        mid, 0u, os0, os1, has1,
        base + Q4_STREAM_DN_W_OFF,
        (const device bfloat*)(base + Q4_STREAM_DN_SC_OFF),
        (const device bfloat*)(base + Q4_STREAM_DN_BS_OFF),
        d_out, tgid.x, tid3.x >> 5u, tid3.x & 31u);
}

kernel void q4_moe_gu_swiglu_sg8_stream(
    const device bfloat* x [[buffer(0)]], const device uint* u_experts [[buffer(1)]],
    const device uint* u_masks [[buffer(2)]], const device uint* u_slots [[buffer(3)]],
    const device uchar* slab [[buffer(4)]], const device uint* slot_map [[buffer(5)]],
    device bfloat* mid [[buffer(6)]], constant uint& slot_stride [[buffer(7)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x, u = tgid.y, e = u_experts[u];
    if (e >= 256u) return;
    const uint slot = slot_map[e];
    if (slot == 0xFFFFFFFFu) return;
    const device uchar* base = slab + (size_t)slot * (size_t)slot_stride;
    const device uchar* w_gu = base + Q4_STREAM_GU_W_OFF;
    const device bfloat* sc_gu = (const device bfloat*)(base + Q4_STREAM_GU_SC_OFF);
    const device bfloat* bs_gu = (const device bfloat*)(base + Q4_STREAM_GU_BS_OFF);
    const uint sg = tid >> 5u, lane = tid & 31u;
    threadgroup uint tg_toks[8], tg_oslots[8], tg_cnt[1];
    const uint cnt = q4_unpack_mask_slots(u_masks[u], u_slots[u], tid, tg_toks, tg_oslots, tg_cnt);
    if (cnt == 0u) return;
    const uint fm = dmlx_mma_fm(lane), fn_ = dmlx_mma_fn(lane);
    const bool r0 = fn_ < cnt, r1 = (fn_ + 1u) < cnt;
    const uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    const device bfloat* x0 = x + (size_t)tg_toks[min(fn_, cnt - 1u)] * 2048u + kx;
    const device bfloat* x1 = x + (size_t)tg_toks[min(fn_ + 1u, cnt - 1u)] * 2048u + kx;
    const long ng0 = (long)tgid.x * 32 + (long)sg * 8 + (long)fm;
    const long rr[2] = { ng0, ng0 + 512 };
    float2 out_v[2];
    q4_bf16_mma_dot_rows<2>(x0, x1, w_gu, sc_gu, bs_gu, rr, 32, fn_, out_v);
    const size_t n_col = (size_t)ng0;
    if (r0) mid[(size_t)tg_oslots[fn_] * 512u + n_col] = bfloat(float(bfloat(out_v[0].x / (1.0f + exp(-out_v[0].x)))) * float(bfloat(out_v[1].x)));
    if (r1) mid[(size_t)tg_oslots[fn_ + 1u] * 512u + n_col] = bfloat(float(bfloat(out_v[0].y / (1.0f + exp(-out_v[0].y)))) * float(bfloat(out_v[1].y)));
}

kernel void q4_moe_down_sg8_stream(
    const device bfloat* mid [[buffer(0)]], const device uint* u_experts [[buffer(1)]],
    const device uint* u_masks [[buffer(2)]], const device uint* u_slots [[buffer(3)]],
    const device uchar* slab [[buffer(4)]], const device uint* slot_map [[buffer(5)]],
    device bfloat* d_out [[buffer(6)]], constant uint& slot_stride [[buffer(7)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x, u = tgid.y, e = u_experts[u];
    if (e >= 256u) return;
    const uint slot = slot_map[e];
    if (slot == 0xFFFFFFFFu) return;
    const device uchar* base = slab + (size_t)slot * (size_t)slot_stride;
    const device uchar* w_d = base + Q4_STREAM_DN_W_OFF;
    const device bfloat* sc_d = (const device bfloat*)(base + Q4_STREAM_DN_SC_OFF);
    const device bfloat* bs_d = (const device bfloat*)(base + Q4_STREAM_DN_BS_OFF);
    const uint sg = tid >> 5u, lane = tid & 31u;
    threadgroup uint tg_oslots[8], tg_cnt[1];
    const uint cnt = q4_unpack_mask_slots(u_masks[u], u_slots[u], tid, nullptr, tg_oslots, tg_cnt);
    if (cnt == 0u) return;
    const uint fm = dmlx_mma_fm(lane), fn_ = dmlx_mma_fn(lane);
    const bool r0 = fn_ < cnt, r1 = (fn_ + 1u) < cnt;
    const uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    const device bfloat* x0 = mid + (size_t)tg_oslots[min(fn_, cnt - 1u)] * 512u + kx;
    const device bfloat* x1 = mid + (size_t)tg_oslots[min(fn_ + 1u, cnt - 1u)] * 512u + kx;
    const long n0 = (long)tgid.x * 64 + (long)sg * 16 + (long)fm;
    const long rr[2] = { n0, n0 + 8 };
    float2 out_v[2];
    q4_bf16_mma_dot_rows<2>(x0, x1, w_d, sc_d, bs_d, rr, 8, fn_, out_v);
    if (r0) { d_out[(size_t)tg_oslots[fn_] * 2048u + (size_t)n0] = bfloat(out_v[0].x); d_out[(size_t)tg_oslots[fn_] * 2048u + (size_t)(n0 + 8)] = bfloat(out_v[1].x); }
    if (r1) { d_out[(size_t)tg_oslots[fn_ + 1u] * 2048u + (size_t)n0] = bfloat(out_v[0].y); d_out[(size_t)tg_oslots[fn_ + 1u] * 2048u + (size_t)(n0 + 8)] = bfloat(out_v[1].y); }
}

kernel void q4_moe_gu_qmv_prefill_stream(
    const device bfloat* x [[buffer(0)]], const device uint* u_work_exp [[buffer(1)]],
    const device uint* u_work_off [[buffer(2)]], const device uint* u_work_cnt [[buffer(3)]],
    const device ushort* u_pairs [[buffer(4)]], const device uchar* slab [[buffer(5)]],
    const device uint* slot_map [[buffer(6)]], device bfloat* mid [[buffer(7)]],
    constant uint& slot_stride [[buffer(8)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint u = tgid.y, e = u_work_exp[u];
    if (e >= 256u) return;
    const uint slot = slot_map[e];
    if (slot == 0xFFFFFFFFu) return;
    const device uchar* base = slab + (size_t)slot * (size_t)slot_stride;
    const uint off = u_work_off[u];
    const uint os0 = uint(u_pairs[off]);
    const bool has1 = (u_work_cnt[u] > 1u);
    const uint os1 = has1 ? uint(u_pairs[off + 1u]) : os0;
    q4_moe_gu_qmv_impl(
        x, 0u, os0 >> 3u, os1 >> 3u, has1, os0, os1,
        base + Q4_STREAM_GU_W_OFF,
        (const device bfloat*)(base + Q4_STREAM_GU_SC_OFF),
        (const device bfloat*)(base + Q4_STREAM_GU_BS_OFF),
        mid, tgid.x, tid3.x >> 5u, tid3.x & 31u);
}

kernel void q4_moe_down_qmv_prefill_stream(
    const device bfloat* mid [[buffer(0)]], const device uint* u_work_exp [[buffer(1)]],
    const device uint* u_work_off [[buffer(2)]], const device uint* u_work_cnt [[buffer(3)]],
    const device ushort* u_pairs [[buffer(4)]], const device uchar* slab [[buffer(5)]],
    const device uint* slot_map [[buffer(6)]], device bfloat* d_out [[buffer(7)]],
    constant uint& slot_stride [[buffer(8)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint u = tgid.y, e = u_work_exp[u];
    if (e >= 256u) return;
    const uint slot = slot_map[e];
    if (slot == 0xFFFFFFFFu) return;
    const device uchar* base = slab + (size_t)slot * (size_t)slot_stride;
    const uint off = u_work_off[u];
    const uint os0 = uint(u_pairs[off]);
    const bool has1 = (u_work_cnt[u] > 1u);
    const uint os1 = has1 ? uint(u_pairs[off + 1u]) : os0;
    q4_moe_down_qmv_impl(
        mid, 0u, os0, os1, has1,
        base + Q4_STREAM_DN_W_OFF,
        (const device bfloat*)(base + Q4_STREAM_DN_SC_OFF),
        (const device bfloat*)(base + Q4_STREAM_DN_BS_OFF),
        d_out, tgid.x, tid3.x >> 5u, tid3.x & 31u);
}

kernel void q4_moe_gu_swiglu_prefill_stream(
    const device bfloat* x [[buffer(0)]], const device uint* u_work_exp [[buffer(1)]],
    const device uint* u_work_off [[buffer(2)]], const device uint* u_work_cnt [[buffer(3)]],
    const device ushort* u_pairs [[buffer(4)]], const device uchar* slab [[buffer(5)]],
    const device uint* slot_map [[buffer(6)]], device bfloat* mid [[buffer(7)]],
    constant uint& slot_stride [[buffer(8)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x, u = tgid.y, e = u_work_exp[u], off = u_work_off[u], cnt = min(u_work_cnt[u], 16u);
    if (cnt == 0u || e >= 256u) return;
    const uint slot = slot_map[e];
    if (slot == 0xFFFFFFFFu) return;
    const device uchar* base = slab + (size_t)slot * (size_t)slot_stride;
    const device uchar* w_gu = base + Q4_STREAM_GU_W_OFF;
    const device bfloat* sc_gu = (const device bfloat*)(base + Q4_STREAM_GU_SC_OFF);
    const device bfloat* bs_gu = (const device bfloat*)(base + Q4_STREAM_GU_BS_OFF);

    const uint sg = tid >> 5u, lane = tid & 31u;
    threadgroup uint tg_toks[16], tg_oslots[16];
    if (tid < cnt) { const uint pair = uint(u_pairs[off + tid]); tg_toks[tid] = pair >> 3u; tg_oslots[tid] = pair; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint fm = dmlx_mma_fm(lane), fn_ = dmlx_mma_fn(lane);
    const bool has_b1 = cnt > 8u;
    const uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    const device bfloat* x0 = x + (size_t)tg_toks[min(fn_, cnt - 1u)] * 2048u + kx;
    const device bfloat* x1 = x + (size_t)tg_toks[min(fn_ + 1u, cnt - 1u)] * 2048u + kx;
    const device bfloat* x2 = x + (size_t)tg_toks[min(fn_ + 8u, cnt - 1u)] * 2048u + kx;
    const device bfloat* x3 = x + (size_t)tg_toks[min(fn_ + 9u, cnt - 1u)] * 2048u + kx;

    const long ng0 = (long)tgid.x * 32 + (long)sg * 8 + (long)fm;
    const long row_g0 = ng0, row_u0 = ng0 + 512;
    float2 out_g0 = float2(0.0f), out_u0 = float2(0.0f), out_g1 = float2(0.0f), out_u1 = float2(0.0f);
    for (int g = 0; g < 32; ++g) {
        dmlx_moe_prefill_mma16_group(
            x0, x1, x2, x3, w_gu + row_g0 * 1024 + (long)g * 32, w_gu + row_u0 * 1024 + (long)g * 32,
            float(sc_gu[row_g0 * 32 + g]), float(bs_gu[row_g0 * 32 + g]),
            float(sc_gu[row_u0 * 32 + g]), float(bs_gu[row_u0 * 32 + g]),
            g, fn_, has_b1, out_g0, out_u0, out_g1, out_u1);
    }
    const size_t n_col = (size_t)ng0;
    const uint rows[4] = { fn_, fn_ + 1u, fn_ + 8u, fn_ + 9u };
    const float gs[4] = { out_g0.x, out_g0.y, out_g1.x, out_g1.y };
    const float us[4] = { out_u0.x, out_u0.y, out_u1.x, out_u1.y };
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (rows[i] < cnt) {
            const bfloat ga = bfloat(gs[i] / (1.0f + exp(-gs[i])));
            mid[(size_t)tg_oslots[rows[i]] * 512u + n_col] = bfloat(float(ga) * float(bfloat(us[i])));
        }
    }
}

kernel void q4_moe_down_prefill_stream(
    const device bfloat* mid [[buffer(0)]], const device uint* u_work_exp [[buffer(1)]],
    const device uint* u_work_off [[buffer(2)]], const device uint* u_work_cnt [[buffer(3)]],
    const device ushort* u_pairs [[buffer(4)]], const device uchar* slab [[buffer(5)]],
    const device uint* slot_map [[buffer(6)]], device bfloat* d_out [[buffer(7)]],
    constant uint& slot_stride [[buffer(8)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x, u = tgid.y, e = u_work_exp[u], off = u_work_off[u], cnt = min(u_work_cnt[u], 16u);
    if (cnt == 0u || e >= 256u) return;
    const uint slot = slot_map[e];
    if (slot == 0xFFFFFFFFu) return;
    const device uchar* base = slab + (size_t)slot * (size_t)slot_stride;
    const device uchar* w_d = base + Q4_STREAM_DN_W_OFF;
    const device bfloat* sc_d = (const device bfloat*)(base + Q4_STREAM_DN_SC_OFF);
    const device bfloat* bs_d = (const device bfloat*)(base + Q4_STREAM_DN_BS_OFF);

    const uint sg = tid >> 5u, lane = tid & 31u;
    threadgroup uint tg_oslots[16];
    if (tid < cnt) tg_oslots[tid] = uint(u_pairs[off + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint fm = dmlx_mma_fm(lane), fn_ = dmlx_mma_fn(lane);
    const bool has_b1 = cnt > 8u;
    const uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    const device bfloat* x0 = mid + (size_t)tg_oslots[min(fn_, cnt - 1u)] * 512u + kx;
    const device bfloat* x1 = mid + (size_t)tg_oslots[min(fn_ + 1u, cnt - 1u)] * 512u + kx;
    const device bfloat* x2 = mid + (size_t)tg_oslots[min(fn_ + 8u, cnt - 1u)] * 512u + kx;
    const device bfloat* x3 = mid + (size_t)tg_oslots[min(fn_ + 9u, cnt - 1u)] * 512u + kx;

    const long nbase = (long)tgid.x * 64 + (long)sg * 16;
    const long r0_row = nbase + (long)fm;
    float2 out0 = float2(0.0f), out1 = float2(0.0f), out2 = float2(0.0f), out3 = float2(0.0f);
    for (int g = 0; g < 8; ++g) {
        const device uchar* w0 = w_d + r0_row * 256 + (long)g * 32;
        dmlx_moe_prefill_mma16_group(
            x0, x1, x2, x3, w0, w0 + 8 * 256,
            float(sc_d[(r0_row + 0) * 8 + g]), float(bs_d[(r0_row + 0) * 8 + g]),
            float(sc_d[(r0_row + 8) * 8 + g]), float(bs_d[(r0_row + 8) * 8 + g]),
            g, fn_, has_b1, out0, out1, out2, out3);
    }
    const size_t n0 = (size_t)(nbase + (long)fm);
    const uint rows[4] = { fn_, fn_ + 1u, fn_ + 8u, fn_ + 9u };
    const float v0[4] = { out0.x, out0.y, out2.x, out2.y };
    const float v1[4] = { out1.x, out1.y, out3.x, out3.y };
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (rows[i] < cnt) {
            d_out[(size_t)tg_oslots[rows[i]] * 2048u + n0] = bfloat(v0[i]);
            d_out[(size_t)tg_oslots[rows[i]] * 2048u + n0 + 8u] = bfloat(v1[i]);
        }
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
    const uint fm = dmlx_mma_fm(lane), fn_ = dmlx_mma_fn(lane);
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
    threadgroup float shared[8];
    const float inv_rms = dmlx_tg_rmsnorm_inv256(sum_sq, 1.0f / 2048.0f, 1e-6f, shared, tid);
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
        const uint idx = tid + i * 256u;
        const float k = float(key_raw[base + idx]), q = float(h[base + idx]);
        kv[i] = k; qv[i] = q;
        ksq += k * k; qsq += q * q;
    }
    threadgroup float2 sh2[8];
    const uint lane = tid & 31u, sg = tid >> 5u;
    const float2 kq_sg = float2(simd_sum(ksq), simd_sum(qsq));
    if (lane == 0u) sh2[sg] = kq_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float2 v = (lane < 8u) ? sh2[lane] : float2(0.0f);
        const float2 s2 = float2(simd_sum(v.x), simd_sum(v.y));
        if (lane == 0u) sh2[0] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ik = rsqrt(sh2[0].x * (1.0f / 2048.0f) + 1e-6f);
    const float iq = rsqrt(sh2[0].y * (1.0f / 2048.0f) + 1e-6f);
    float dp = 0.0f;
    for (uint i = 0u; i < 8u; ++i) {
        const uint idx = tid + i * 256u;
        const bfloat kn = bfloat(float(bfloat(kv[i] * ik)) * float(norm_key[wbase + idx]));
        const bfloat qn = bfloat(float(bfloat(qv[i] * iq)) * float(norm_query[wbase + idx]));
        dp += float(kn) * float(qn);
    }
    threadgroup float sh[8];
    const float sc = dmlx_tg_sum256(dp, sh, tid) * 0.0220970869f; // 1 / sqrt(2048)
    const float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
    const float gate = float(bfloat(1.0f / (1.0f + exp(-(sgn * sqrt(max(fabs(sc), 1e-6f)))))));
    float gsq = 0.0f;
    float gv[8];
    for (uint i = 0u; i < 8u; ++i) {
        const uint idx = tid + i * 256u;
        const bfloat g = bfloat(gate * float(val[s * 2048u + idx]));
        gated_out[base + idx] = g;
        const float gf = float(g);
        gv[i] = gf;
        gsq += gf * gf;
    }
    const float ig = dmlx_tg_rmsnorm_inv256(gsq, 1.0f / 2048.0f, 1e-6f, sh, tid);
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
    const int a0 = max(ple_anc[s * 4u + 0u], 0);
    const int a1 = max(ple_anc[s * 4u + 1u], 0);
    const int a2 = max(ple_anc[s * 4u + 2u], 0);
    const int a3 = max(ple_anc[s * 4u + 3u], 0);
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
    threadgroup float shared[8];
    const float inv_rms = dmlx_tg_rmsnorm_inv256(sum_sq, 1.0f / 2048.0f, 1e-6f, shared, tid);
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
