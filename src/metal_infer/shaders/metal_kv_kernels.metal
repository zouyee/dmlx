
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310)
#include <metal_simdgroup_matrix>
#endif

#ifndef DMLX_KV_PAGED_ONLY
// ---------------------------------------------------------------------------
// Generic KV Write: BF16 (linear or sliding-window ring buffer)
// Grid: (n_kv_heads, n_tokens, 1), TG: (n_kv_heads, 1, 1)
// ---------------------------------------------------------------------------
kernel void dmlx_kv_write_bf16(
    device const float *k_buf    [[buffer(0)]],
    device const float *v_buf    [[buffer(1)]],
    device bfloat *k_cache       [[buffer(2)]],
    device bfloat *v_cache       [[buffer(3)]],
    constant int &n_kv_heads     [[buffer(4)]],
    constant int &head_dim       [[buffer(5)]],
    constant int &kv_cap         [[buffer(6)]],
    constant int &start_pos      [[buffer(7)]],
    constant int &is_sliding     [[buffer(8)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    int kvh = int(gid.x);
    int t_idx = int(gid.y);
    if (kvh >= n_kv_heads) return;
    int pos = start_pos + t_idx;
    int slot = is_sliding ? (pos % kv_cap) : pos;
    device const float *kh = k_buf + ((size_t)t_idx * (size_t)n_kv_heads + (size_t)kvh) * (size_t)head_dim;
    device const float *vh = v_buf + ((size_t)t_idx * (size_t)n_kv_heads + (size_t)kvh) * (size_t)head_dim;
    device bfloat *kc = k_cache + ((size_t)kvh * (size_t)kv_cap + (size_t)slot) * (size_t)head_dim;
    device bfloat *vc = v_cache + ((size_t)kvh * (size_t)kv_cap + (size_t)slot) * (size_t)head_dim;
    for (int d = 0; d < head_dim; ++d) {
        kc[d] = bfloat(kh[d]);
        vc[d] = bfloat(vh[d]);
    }
}

// ---------------------------------------------------------------------------
// Generic KV Write: Q4_GS32 / Q8_GS32 (hd % 32 == 0)
// ---------------------------------------------------------------------------
template <uint BITS>
static inline void dmlx_kv_write_gs32_impl(
    device const float *k_buf,
    device const float *v_buf,
    device void *k_dst_raw,
    device bfloat2 *k_sb,
    device void *v_dst_raw,
    device bfloat2 *v_sb,
    int n_kv_heads,
    int head_dim,
    int kv_cap,
    int start_pos,
    int is_sliding,
    uint2 gid)
{
    const int kvh = int(gid.x);
    const int t_idx = int(gid.y);
    if (kvh >= n_kv_heads) return;
    const int pos = start_pos + t_idx;
    const int slot = is_sliding ? (pos % kv_cap) : pos;
    device const float *kh = k_buf + ((size_t)t_idx * (size_t)n_kv_heads + (size_t)kvh) * (size_t)head_dim;
    device const float *vh = v_buf + ((size_t)t_idx * (size_t)n_kv_heads + (size_t)kvh) * (size_t)head_dim;

    const int n_groups = head_dim >> 5;
    const size_t sb_base = ((size_t)kvh * (size_t)kv_cap + (size_t)slot) * (size_t)n_groups;
    const size_t q_base = (BITS == 4u) ? (sb_base * 4u) : (((size_t)kvh * (size_t)kv_cap + (size_t)slot) * (size_t)head_dim);
    constexpr float QMAX = (BITS == 4u) ? 15.0f : 255.0f;
    constexpr int QMAX_I = (BITS == 4u) ? 15 : 255;
    device uint *k_u32 = (device uint *)k_dst_raw;
    device uint *v_u32 = (device uint *)v_dst_raw;
    device uchar *k_u8 = (device uchar *)k_dst_raw;
    device uchar *v_u8 = (device uchar *)v_dst_raw;

    for (int g = 0; g < n_groups; ++g) {
        const int d0 = g << 5;
        float kmin = kh[d0], kmax = kh[d0], vmin = vh[d0], vmax = vh[d0];
        for (int j = 1; j < 32; ++j) {
            kmin = min(kmin, kh[d0 + j]); kmax = max(kmax, kh[d0 + j]);
            vmin = min(vmin, vh[d0 + j]); vmax = max(vmax, vh[d0 + j]);
        }
        const float kscale = (kmax > kmin) ? ((kmax - kmin) / QMAX) : 0.0f;
        const float kinv = (kscale > 0.0f) ? (1.0f / kscale) : 0.0f;
        const float vscale = (vmax > vmin) ? ((vmax - vmin) / QMAX) : 0.0f;
        const float vinv = (vscale > 0.0f) ? (1.0f / vscale) : 0.0f;
        k_sb[sb_base + (size_t)g] = bfloat2(bfloat(kscale), bfloat(kmin));
        v_sb[sb_base + (size_t)g] = bfloat2(bfloat(vscale), bfloat(vmin));
        if (BITS == 4u) {
            for (int w = 0; w < 4; ++w) {
                uint kw = 0u, vw = 0u;
                for (int b = 0; b < 8; ++b) {
                    const int idx = d0 + w * 8 + b;
                    kw |= uint(clamp(int(rint((kh[idx] - kmin) * kinv)), 0, QMAX_I)) << uint(b * 4);
                    vw |= uint(clamp(int(rint((vh[idx] - vmin) * vinv)), 0, QMAX_I)) << uint(b * 4);
                }
                k_u32[q_base + (size_t)(g * 4 + w)] = kw;
                v_u32[q_base + (size_t)(g * 4 + w)] = vw;
            }
        } else {
            for (int j = 0; j < 32; ++j) {
                k_u8[q_base + (size_t)(d0 + j)] = uchar(clamp(int(rint((kh[d0 + j] - kmin) * kinv)), 0, QMAX_I));
                v_u8[q_base + (size_t)(d0 + j)] = uchar(clamp(int(rint((vh[d0 + j] - vmin) * vinv)), 0, QMAX_I));
            }
        }
    }
}

kernel void dmlx_kv_write_q4_gs32(
    device const float *k_buf [[buffer(0)]], device const float *v_buf [[buffer(1)]],
    device uint *k_q4 [[buffer(2)]], device bfloat2 *k_sb [[buffer(3)]],
    device uint *v_q4 [[buffer(4)]], device bfloat2 *v_sb [[buffer(5)]],
    constant int &n_kv_heads [[buffer(6)]], constant int &head_dim [[buffer(7)]],
    constant int &kv_cap [[buffer(8)]], constant int &start_pos [[buffer(9)]],
    constant int &is_sliding [[buffer(10)]], uint2 gid [[thread_position_in_grid]])
{
    dmlx_kv_write_gs32_impl<4u>(k_buf, v_buf, k_q4, k_sb, v_q4, v_sb, n_kv_heads, head_dim, kv_cap, start_pos, is_sliding, gid);
}

kernel void dmlx_kv_write_q8_gs32(
    device const float *k_buf [[buffer(0)]], device const float *v_buf [[buffer(1)]],
    device uchar *k_q8 [[buffer(2)]], device bfloat2 *k_sb [[buffer(3)]],
    device uchar *v_q8 [[buffer(4)]], device bfloat2 *v_sb [[buffer(5)]],
    constant int &n_kv_heads [[buffer(6)]], constant int &head_dim [[buffer(7)]],
    constant int &kv_cap [[buffer(8)]], constant int &start_pos [[buffer(9)]],
    constant int &is_sliding [[buffer(10)]], uint2 gid [[thread_position_in_grid]])
{
    dmlx_kv_write_gs32_impl<8u>(k_buf, v_buf, k_q8, k_sb, v_q8, v_sb, n_kv_heads, head_dim, kv_cap, start_pos, is_sliding, gid);
}

// ---------------------------------------------------------------------------
// Unified Split-K FlashDecoding Stage 1 (FMT: 0=BF16, 1=Q4_GS32, 2=Q8_GS32;
// IS_TREE: causal prefix + bitmask tree verification). Preserves exact FP32 exp().
// ---------------------------------------------------------------------------
static inline float4 dmlx_kv_q4_nib4(uint w, uint sh, float sc, float bi) {
    return fma(float4(
        float((w >> (sh + 0u))  & 0xFu),
        float((w >> (sh + 4u))  & 0xFu),
        float((w >> (sh + 8u))  & 0xFu),
        float((w >> (sh + 12u)) & 0xFu)), sc, bi);
}

template <int FMT, bool IS_TREE>
static inline void dmlx_kv_flash_split_core(
    device const float *q_buf,
    device const void *k_data_raw,
    device const bfloat2 *k_sb,
    device const void *v_data_raw,
    device const bfloat2 *v_sb,
    device float *part_o,
    device float2 *part_ml,
    device const uint *tree_masks,
    device const int *depths,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int kv_cap,
    int start_pos,
    int is_sliding,
    int sliding_window,
    int L,
    float attn_scale,
    uint3 tgid,
    uint lane)
{
    const int h = int(tgid.x);
    const int t_idx = int(tgid.y);
    const int sp = int(tgid.z);
    if (h >= n_heads || sp >= 8 || (IS_TREE && t_idx >= L)) return;

    const int q_pos = start_pos + (IS_TREE ? depths[t_idx] : t_idx);
    const int k_begin = is_sliding ? max(0, q_pos - sliding_window + 1) : 0;
    const int k_end = IS_TREE ? (start_pos + L) : (q_pos + 1);
    const int k_len = k_end - k_begin;
    const int chunk = (k_len + 7) >> 3;
    const int s_begin = k_begin + sp * chunk;
    const int s_end = min(k_end, s_begin + chunk);

    const size_t part_slot = ((size_t)t_idx * (size_t)n_heads + (size_t)h) * 8u + (size_t)sp;
    device float *po = part_o + part_slot * (size_t)head_dim;
    const int n_groups = head_dim >> 5;
    if (head_dim <= 0 || head_dim > 512) return;
    if (FMT != 0 && (n_groups <= 0 || n_groups > 16)) return;

    const bool use_vec4 = (head_dim == 128 || head_dim == 256 || head_dim == 512);
    if (s_begin >= s_end) {
        if (lane == 0u) part_ml[part_slot] = float2(-1e38f, 0.0f);
        if (use_vec4) {
            const int v_per_lane = head_dim >> 7;
            device float4 *po4 = (device float4 *)(po + int(lane) * (v_per_lane * 4));
            po4[0] = float4(0.0f);
            if (v_per_lane >= 2) po4[1] = float4(0.0f);
            if (v_per_lane == 4) { po4[2] = float4(0.0f); po4[3] = float4(0.0f); }
        } else {
            for (int d = int(lane); d < head_dim; d += 32) po[d] = 0.0f;
        }
        return;
    }

    const int kvh = h / (n_heads / n_kv_heads);
    const uint mask = IS_TREE ? tree_masks[t_idx] : 0u;
    const size_t head_slot_base = (size_t)kvh * (size_t)kv_cap;
    device const bfloat *k_bf16 = (device const bfloat *)k_data_raw;
    device const bfloat *v_bf16 = (device const bfloat *)v_data_raw;
    device const uint *k_q4 = (device const uint *)k_data_raw;
    device const uint *v_q4 = (device const uint *)v_data_raw;
    device const uchar *k_q8 = (device const uchar *)k_data_raw;
    device const uchar *v_q8 = (device const uchar *)v_data_raw;

    if (use_vec4) {
        const int v_per_lane = head_dim >> 7;
        const int d0 = int(lane) * (v_per_lane * 4);
        const int g = d0 >> 5;
        const int word_base = g * 4 + ((d0 & 31) >> 3);
        const uint nib_off = uint((d0 & 7) << 2);
        device const float4 *qh4 = (device const float4 *)(q_buf + ((size_t)t_idx * (size_t)n_heads + (size_t)h) * (size_t)head_dim + d0);
        const float4 q0 = qh4[0] * attn_scale;
        const float4 q1 = (v_per_lane >= 2) ? (qh4[1] * attn_scale) : float4(0.0f);
        const float4 q2 = (v_per_lane == 4) ? (qh4[2] * attn_scale) : float4(0.0f);
        const float4 q3 = (v_per_lane == 4) ? (qh4[3] * attn_scale) : float4(0.0f);
        float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

        float m_i = -1e38f;
        float l_i = 0.0f;
        for (int kp = s_begin; kp < s_end; ++kp) {
            if (IS_TREE && kp >= start_pos) {
                if (((mask >> uint(kp - start_pos)) & 1u) == 0u) continue;
            }
            const int slot = is_sliding ? (kp % kv_cap) : kp;
            const size_t sidx = head_slot_base + (size_t)slot;
            float dot_p;
            if (FMT == 0) {
                const size_t el_off = sidx * (size_t)head_dim + (size_t)d0;
                device const bfloat4 *kc4 = (device const bfloat4 *)(k_bf16 + el_off);
                dot_p = dot(q0, float4(kc4[0]));
                if (v_per_lane >= 2) dot_p += dot(q1, float4(kc4[1]));
                if (v_per_lane == 4) dot_p += dot(q2, float4(kc4[2])) + dot(q3, float4(kc4[3]));
            } else if (FMT == 1) {
                const size_t sb_row = sidx * (size_t)n_groups;
                const size_t q4_row = sb_row * 4u + (size_t)word_base;
                const bfloat2 ksb = k_sb[sb_row + (size_t)g];
                const float ks = float(ksb.x), kb = float(ksb.y);
                const uint kw0 = k_q4[q4_row];
                dot_p = dot(q0, dmlx_kv_q4_nib4(kw0, nib_off, ks, kb));
                if (v_per_lane >= 2) dot_p += dot(q1, dmlx_kv_q4_nib4(kw0, 16u, ks, kb));
                if (v_per_lane == 4) {
                    const uint kw1 = k_q4[q4_row + 1u];
                    dot_p += dot(q2, dmlx_kv_q4_nib4(kw1, 0u, ks, kb)) + dot(q3, dmlx_kv_q4_nib4(kw1, 16u, ks, kb));
                }
            } else {
                const size_t sb_idx = sidx * (size_t)n_groups + (size_t)g;
                const size_t q8_off = sidx * (size_t)head_dim + (size_t)d0;
                const bfloat2 ksb = k_sb[sb_idx];
                const float ks = float(ksb.x), kb = float(ksb.y);
                device const uchar4 *kc4 = (device const uchar4 *)(k_q8 + q8_off);
                dot_p = dot(q0, fma(float4(kc4[0]), ks, kb));
                if (v_per_lane >= 2) dot_p += dot(q1, fma(float4(kc4[1]), ks, kb));
                if (v_per_lane == 4) dot_p += dot(q2, fma(float4(kc4[2]), ks, kb)) + dot(q3, fma(float4(kc4[3]), ks, kb));
            }
            const float sc = simd_sum(dot_p);
            const float m_new = max(m_i, sc);
            const float alpha = exp(m_i - m_new);
            const float pv = exp(sc - m_new);
            l_i = l_i * alpha + pv;
            if (FMT == 0) {
                const size_t el_off = sidx * (size_t)head_dim + (size_t)d0;
                device const bfloat4 *vc4 = (device const bfloat4 *)(v_bf16 + el_off);
                o0 = fma(float4(pv), float4(vc4[0]), o0 * alpha);
                if (v_per_lane >= 2) o1 = fma(float4(pv), float4(vc4[1]), o1 * alpha);
                if (v_per_lane == 4) {
                    o2 = fma(float4(pv), float4(vc4[2]), o2 * alpha);
                    o3 = fma(float4(pv), float4(vc4[3]), o3 * alpha);
                }
            } else if (FMT == 1) {
                const size_t sb_row = sidx * (size_t)n_groups;
                const size_t q4_row = sb_row * 4u + (size_t)word_base;
                const bfloat2 vsb = v_sb[sb_row + (size_t)g];
                const float vs = float(vsb.x), vb = float(vsb.y);
                const uint vw0 = v_q4[q4_row];
                o0 = fma(float4(pv), dmlx_kv_q4_nib4(vw0, nib_off, vs, vb), o0 * alpha);
                if (v_per_lane >= 2) o1 = fma(float4(pv), dmlx_kv_q4_nib4(vw0, 16u, vs, vb), o1 * alpha);
                if (v_per_lane == 4) {
                    const uint vw1 = v_q4[q4_row + 1u];
                    o2 = fma(float4(pv), dmlx_kv_q4_nib4(vw1, 0u, vs, vb), o2 * alpha);
                    o3 = fma(float4(pv), dmlx_kv_q4_nib4(vw1, 16u, vs, vb), o3 * alpha);
                }
            } else {
                const size_t sb_idx = sidx * (size_t)n_groups + (size_t)g;
                const size_t q8_off = sidx * (size_t)head_dim + (size_t)d0;
                const bfloat2 vsb = v_sb[sb_idx];
                const float vs = float(vsb.x), vb = float(vsb.y);
                device const uchar4 *vc4 = (device const uchar4 *)(v_q8 + q8_off);
                o0 = fma(float4(pv), fma(float4(vc4[0]), vs, vb), o0 * alpha);
                if (v_per_lane >= 2) o1 = fma(float4(pv), fma(float4(vc4[1]), vs, vb), o1 * alpha);
                if (v_per_lane == 4) {
                    o2 = fma(float4(pv), fma(float4(vc4[2]), vs, vb), o2 * alpha);
                    o3 = fma(float4(pv), fma(float4(vc4[3]), vs, vb), o3 * alpha);
                }
            }
            m_i = m_new;
        }
        if (lane == 0u) part_ml[part_slot] = float2(m_i, l_i);
        device float4 *po4 = (device float4 *)(po + d0);
        po4[0] = o0;
        if (v_per_lane >= 2) po4[1] = o1;
        if (v_per_lane == 4) { po4[2] = o2; po4[3] = o3; }
        return;
    }

    device const float *qh = q_buf + ((size_t)t_idx * (size_t)n_heads + (size_t)h) * (size_t)head_dim;
    const uint word_idx = lane >> 3u;
    const uint nib_shift = (lane & 7u) << 2u;
    float q_reg[16];
    float o_reg[16];
    const int n_iter = (FMT == 0) ? ((head_dim - int(lane) + 31) >> 5) : n_groups;
    for (int r = 0; r < n_iter; ++r) {
        q_reg[r] = qh[(r << 5) + int(lane)] * attn_scale;
        o_reg[r] = 0.0f;
    }

    float m_i = -1e38f;
    float l_i = 0.0f;
    for (int kp = s_begin; kp < s_end; ++kp) {
        if (IS_TREE && kp >= start_pos) {
            if (((mask >> uint(kp - start_pos)) & 1u) == 0u) continue;
        }
        const int slot = is_sliding ? (kp % kv_cap) : kp;
        const size_t sidx = head_slot_base + (size_t)slot;
        const size_t sb_off = sidx * (size_t)n_groups;
        float dot_p = 0.0f;
        for (int r = 0; r < n_iter; ++r) {
            const int d = (r << 5) + int(lane);
            float kf;
            if (FMT == 0) {
                kf = float(k_bf16[sidx * (size_t)head_dim + (size_t)d]);
            } else if (FMT == 1) {
                const bfloat2 ksb = k_sb[sb_off + (size_t)r];
                const uint kw = k_q4[sb_off * 4u + (size_t)(r * 4) + word_idx];
                kf = float((kw >> nib_shift) & 0xFu) * float(ksb.x) + float(ksb.y);
            } else {
                const bfloat2 ksb = k_sb[sb_off + (size_t)r];
                kf = float(k_q8[sidx * (size_t)head_dim + (size_t)d]) * float(ksb.x) + float(ksb.y);
            }
            dot_p += q_reg[r] * kf;
        }
        const float sc = simd_sum(dot_p);
        const float m_new = max(m_i, sc);
        const float alpha = exp(m_i - m_new);
        const float pv = exp(sc - m_new);
        l_i = l_i * alpha + pv;
        for (int r = 0; r < n_iter; ++r) {
            const int d = (r << 5) + int(lane);
            float vf;
            if (FMT == 0) {
                vf = float(v_bf16[sidx * (size_t)head_dim + (size_t)d]);
            } else if (FMT == 1) {
                const bfloat2 vsb = v_sb[sb_off + (size_t)r];
                const uint vw = v_q4[sb_off * 4u + (size_t)(r * 4) + word_idx];
                vf = float((vw >> nib_shift) & 0xFu) * float(vsb.x) + float(vsb.y);
            } else {
                const bfloat2 vsb = v_sb[sb_off + (size_t)r];
                vf = float(v_q8[sidx * (size_t)head_dim + (size_t)d]) * float(vsb.x) + float(vsb.y);
            }
            o_reg[r] = o_reg[r] * alpha + pv * vf;
        }
        m_i = m_new;
    }
    if (lane == 0u) part_ml[part_slot] = float2(m_i, l_i);
    for (int r = 0; r < n_iter; ++r) po[(r << 5) + int(lane)] = o_reg[r];
}

kernel void dmlx_kv_flash_split_bf16(
    device const float *q_buf [[buffer(0)]], device const bfloat *k_cache [[buffer(1)]],
    device const bfloat *v_cache [[buffer(2)]], device float *part_o [[buffer(3)]],
    device float2 *part_ml [[buffer(4)]], constant int &n_heads [[buffer(5)]],
    constant int &n_kv_heads [[buffer(6)]], constant int &head_dim [[buffer(7)]],
    constant int &kv_cap [[buffer(8)]], constant int &start_pos [[buffer(9)]],
    constant int &is_sliding [[buffer(10)]], constant int &sliding_window [[buffer(11)]],
    constant float &attn_scale [[buffer(12)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    dmlx_kv_flash_split_core<0, false>(q_buf, k_cache, nullptr, v_cache, nullptr, part_o, part_ml,
        nullptr, nullptr, n_heads, n_kv_heads, head_dim, kv_cap, start_pos, is_sliding, sliding_window, 0, attn_scale, tgid, lane);
}

kernel void dmlx_kv_flash_split_q4_gs32(
    device const float *q_buf [[buffer(0)]], device const uint *k_q4 [[buffer(1)]],
    device const bfloat2 *k_sb [[buffer(2)]], device const uint *v_q4 [[buffer(3)]],
    device const bfloat2 *v_sb [[buffer(4)]], device float *part_o [[buffer(5)]],
    device float2 *part_ml [[buffer(6)]], constant int &n_heads [[buffer(7)]],
    constant int &n_kv_heads [[buffer(8)]], constant int &head_dim [[buffer(9)]],
    constant int &kv_cap [[buffer(10)]], constant int &start_pos [[buffer(11)]],
    constant int &is_sliding [[buffer(12)]], constant int &sliding_window [[buffer(13)]],
    constant float &attn_scale [[buffer(14)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    dmlx_kv_flash_split_core<1, false>(q_buf, k_q4, k_sb, v_q4, v_sb, part_o, part_ml,
        nullptr, nullptr, n_heads, n_kv_heads, head_dim, kv_cap, start_pos, is_sliding, sliding_window, 0, attn_scale, tgid, lane);
}

kernel void dmlx_kv_flash_split_q8_gs32(
    device const float *q_buf [[buffer(0)]], device const uchar *k_q8 [[buffer(1)]],
    device const bfloat2 *k_sb [[buffer(2)]], device const uchar *v_q8 [[buffer(3)]],
    device const bfloat2 *v_sb [[buffer(4)]], device float *part_o [[buffer(5)]],
    device float2 *part_ml [[buffer(6)]], constant int &n_heads [[buffer(7)]],
    constant int &n_kv_heads [[buffer(8)]], constant int &head_dim [[buffer(9)]],
    constant int &kv_cap [[buffer(10)]], constant int &start_pos [[buffer(11)]],
    constant int &is_sliding [[buffer(12)]], constant int &sliding_window [[buffer(13)]],
    constant float &attn_scale [[buffer(14)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    dmlx_kv_flash_split_core<2, false>(q_buf, k_q8, k_sb, v_q8, v_sb, part_o, part_ml,
        nullptr, nullptr, n_heads, n_kv_heads, head_dim, kv_cap, start_pos, is_sliding, sliding_window, 0, attn_scale, tgid, lane);
}

// ---------------------------------------------------------------------------
// Shared Tree-Masked Split-K FlashDecoding (HD in {128, 256, 512}, BF16/Q8/Q4,
// K==V, sliding ring window, causal & branched tree masks) + Split-K Merge.
// ---------------------------------------------------------------------------
struct DmlxKvTreeFlashParams {
    int n_heads;
    int n_kv_heads;
    int head_dim;
    int kv_cap;
    int start_pos;
    int is_sliding;
    int sliding_window;
    int L;
    int kv_fmt; // 0=BF16, 1=Q4_GS32, 2=Q8_GS32
    float attn_scale;
    int n_splits;
    int is_tree;
    int out_is_f16;
};

kernel void dmlx_kv_flash_merge(
    device const float *part_o   [[buffer(0)]],
    device const float2 *part_ml [[buffer(1)]],
    device void *out_raw         [[buffer(2)]],
    constant int &n_heads        [[buffer(3)]],
    constant int &head_dim       [[buffer(4)]],
    constant int &out_is_f16     [[buffer(5)]],
    constant int &n_splits       [[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint d                       [[thread_index_in_threadgroup]])
{
    const int h = int(tgid.x);
    const int t = int(tgid.y);
    if (h >= n_heads || int(d) >= head_dim) return;
    const size_t base = ((size_t)t * (size_t)n_heads + (size_t)h) * (size_t)n_splits;
    const float res = dmlx_splitk_merge_dyn_elem(part_o, part_ml, base, n_splits, head_dim, d);
    const size_t out_idx = ((size_t)t * (size_t)n_heads + (size_t)h) * (size_t)head_dim + (size_t)d;
    if (out_is_f16 != 0) {
        ((device half *)out_raw)[out_idx] = half(res);
    } else {
        ((device bfloat *)out_raw)[out_idx] = bfloat(res);
    }
}

template <uint Q_PER_SG, uint V4>
static inline void dmlx_kv_tree_flash_accum_step(
    int kp,
    const thread float4 kv_r[V4],
    const thread float4 vv_r[V4],
    const thread bool valid[Q_PER_SG],
    const thread int k_beg[Q_PER_SG],
    const thread int q_pos[Q_PER_SG],
    const thread uint mask[Q_PER_SG],
    const thread float4 qv[Q_PER_SG][V4],
    thread float4 ov[Q_PER_SG][V4],
    thread float mv[Q_PER_SG],
    thread float lv[Q_PER_SG],
    constant DmlxKvTreeFlashParams &p
) {
    #pragma unroll
    for (uint qi = 0u; qi < Q_PER_SG; ++qi) {
        if (valid[qi] && kp >= k_beg[qi] &&
            (kp < p.start_pos || (p.is_tree ? (((mask[qi] >> uint(kp - p.start_pos)) & 1u) != 0u) : (kp <= q_pos[qi])))) {
            float dp = 0.0f;
            #pragma unroll
            for (uint v = 0u; v < V4; ++v) dp += dot(qv[qi][v], kv_r[v]);
            const float sc = simd_sum(dp);
            const float mn = max(mv[qi], sc);
            const float al = fast::exp2(mv[qi] - mn);
            const float pv = fast::exp2(sc - mn);
            lv[qi] = lv[qi] * al + pv;
            #pragma unroll
            for (uint v = 0u; v < V4; ++v) ov[qi][v] = fma(float4(pv), vv_r[v], ov[qi][v] * al);
            mv[qi] = mn;
        }
    }
}

template <uint HD, uint Q_PER_SG, uint V4>
static inline void dmlx_kv_tree_flash_store_epilogue(
    const thread bool valid[Q_PER_SG],
    const thread int t_idx[Q_PER_SG],
    const thread int h_idx[Q_PER_SG],
    const thread float4 ov[Q_PER_SG][V4],
    const thread float mv[Q_PER_SG],
    const thread float lv[Q_PER_SG],
    int sp, uint d0, uint lane,
    constant DmlxKvTreeFlashParams &p,
    device float *part_o,
    device float2 *part_ml,
    device void *attn_out
) {
    #pragma unroll
    for (uint qi = 0u; qi < Q_PER_SG; ++qi) {
        if (!valid[qi]) continue;
        if (p.n_splits == 1) {
            const float inv = (lv[qi] > 0.0f) ? (1.0f / lv[qi]) : 0.0f;
            const size_t base = ((size_t)t_idx[qi] * (size_t)p.n_heads + (size_t)h_idx[qi]) * HD + d0;
            if (p.out_is_f16 != 0) {
                device half4 *o4 = (device half4 *)((device half *)attn_out + base);
                #pragma unroll
                for (uint v = 0u; v < V4; ++v) o4[v] = half4(ov[qi][v] * inv);
            } else {
                device bfloat4 *o4 = (device bfloat4 *)((device bfloat *)attn_out + base);
                #pragma unroll
                for (uint v = 0u; v < V4; ++v) o4[v] = bfloat4(ov[qi][v] * inv);
            }
        } else {
            const size_t ps = ((size_t)t_idx[qi] * (size_t)p.n_heads + (size_t)h_idx[qi]) * (size_t)p.n_splits + (size_t)sp;
            if (lane == 0u) part_ml[ps] = float2(mv[qi] > -1e30f ? (mv[qi] * 0.6931471805599453f) : -1e38f, lv[qi]);
            device float4 *po4 = (device float4 *)(part_o + ps * HD + d0);
            #pragma unroll
            for (uint v = 0u; v < V4; ++v) po4[v] = ov[qi][v];
        }
    }
}

// Register-resident direct-L1 Tree FlashDecoding (0 B TG, 0 barriers, early-exit idle SGs).
// Supports HD in {128, 256, 512}, FMT in {0=BF16, 2=Q8_GS32}, K==V, sliding window, and tree masks.
template <uint HD, int FMT, bool K_EQ_V>
kernel void dmlx_kv_tree_flash_direct_tpl(
    device const float *q_buf              [[buffer(0)]],
    device const void *k_data_raw          [[buffer(1)]],
    device const bfloat2 *k_meta           [[buffer(2)]],
    device const void *v_data_raw          [[buffer(3)]],
    device const bfloat2 *v_meta           [[buffer(4)]],
    device float *part_o                   [[buffer(5)]],
    device float2 *part_ml                 [[buffer(6)]],
    device const uint *tree_masks          [[buffer(7)]],
    device const int *depths               [[buffer(8)]],
    constant DmlxKvTreeFlashParams &p      [[buffer(9)]],
    device void *attn_out                  [[buffer(10)]],
    uint3 tgid                             [[threadgroup_position_in_grid]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    constexpr uint Q_PER_SG = (HD == 512u) ? 1u : 2u;
    constexpr uint V4 = HD >> 7u;
    constexpr uint GROUPS_PER_ROW = HD >> 5u;

    const int kvh = int(tgid.x), q_grp = int(tgid.y), sp = int(tgid.z);
    if (kvh >= p.n_kv_heads || sp >= p.n_splits) return;
    const int gqa = p.n_heads / p.n_kv_heads, total_q = gqa * p.L;
    const int first_q = q_grp * int(8u * Q_PER_SG) + int(sg * Q_PER_SG);
    if (first_q >= total_q) return;

    const int tg_k_begin = p.is_sliding ? max(0, p.start_pos - p.sliding_window + 1) : 0;
    const int tg_k_end = p.start_pos + p.L;
    const int chunk = (tg_k_end - tg_k_begin + p.n_splits - 1) / p.n_splits;
    const int s_begin = tg_k_begin + sp * chunk;
    const int s_end = min(tg_k_end, s_begin + chunk);
    const uint d0 = lane * (V4 * 4u);
    const uint lg_idx = d0 >> 5u;

    bool valid[Q_PER_SG];
    int t_idx[Q_PER_SG], h_idx[Q_PER_SG], q_pos[Q_PER_SG], k_beg[Q_PER_SG];
    uint mask[Q_PER_SG];
    float4 qv[Q_PER_SG][V4], ov[Q_PER_SG][V4];
    float mv[Q_PER_SG], lv[Q_PER_SG];
    const float scale_log2 = p.attn_scale * 1.4426950408889634f;
    #pragma unroll
    for (uint qi = 0u; qi < Q_PER_SG; ++qi) {
        const int q_idx = first_q + int(qi);
        valid[qi] = (q_idx < total_q);
        t_idx[qi] = valid[qi] ? (q_idx / gqa) : 0;
        h_idx[qi] = valid[qi] ? (kvh * gqa + (q_idx % gqa)) : 0;
        q_pos[qi] = valid[qi] ? (p.start_pos + (p.is_tree ? depths[t_idx[qi]] : t_idx[qi])) : 0;
        k_beg[qi] = p.is_sliding ? max(0, q_pos[qi] - p.sliding_window + 1) : 0;
        mask[qi] = (valid[qi] && p.is_tree) ? tree_masks[t_idx[qi]] : 0u;
        mv[qi] = -1e38f;
        lv[qi] = 0.0f;
        device const float4 *qh = (device const float4 *)(q_buf + ((size_t)t_idx[qi] * (size_t)p.n_heads + (size_t)h_idx[qi]) * HD + d0);
        #pragma unroll
        for (uint v = 0u; v < V4; ++v) {
            qv[qi][v] = valid[qi] ? (qh[v] * scale_log2) : float4(0.0f);
            ov[qi][v] = float4(0.0f);
        }
    }

    const bool same_kv = K_EQ_V || ((k_data_raw == v_data_raw) && (FMT == 0 || k_meta == v_meta));
    const size_t head_slot_base = (size_t)kvh * (size_t)p.kv_cap;
    device const bfloat *k_bf16 = (device const bfloat *)k_data_raw;
    device const bfloat *v_bf16 = (device const bfloat *)v_data_raw;
    device const uchar *k_q8 = (device const uchar *)k_data_raw;
    device const uchar *v_q8 = (device const uchar *)v_data_raw;

    for (int kp = s_begin; kp < s_end; ++kp) {
        const int slot = p.is_sliding ? (kp % p.kv_cap) : kp;
        const size_t sidx = head_slot_base + (size_t)slot;
        const size_t el = sidx * HD + (size_t)d0;
        float4 kv_r[V4], vv_r[V4];
        if (FMT == 0) {
            device const bfloat4 *kp4 = (device const bfloat4 *)(k_bf16 + el);
            device const bfloat4 *vp4 = (device const bfloat4 *)(v_bf16 + el);
            #pragma unroll
            for (uint v = 0u; v < V4; ++v) kv_r[v] = float4(kp4[v]);
            #pragma unroll
            for (uint v = 0u; v < V4; ++v) vv_r[v] = same_kv ? kv_r[v] : float4(vp4[v]);
        } else {
            const size_t sb = sidx * GROUPS_PER_ROW + (size_t)lg_idx;
            const bfloat2 ksb = k_meta[sb];
            const float ksc = float(ksb.x), kbi = float(ksb.y);
            device const uchar4 *kp4 = (device const uchar4 *)(k_q8 + el);
            #pragma unroll
            for (uint v = 0u; v < V4; ++v) kv_r[v] = fma(float4(kp4[v]), ksc, kbi);
            if (same_kv) {
                #pragma unroll
                for (uint v = 0u; v < V4; ++v) vv_r[v] = kv_r[v];
            } else {
                const bfloat2 vsb = v_meta[sb];
                const float vsc = float(vsb.x), vbi = float(vsb.y);
                device const uchar4 *vp4 = (device const uchar4 *)(v_q8 + el);
                #pragma unroll
                for (uint v = 0u; v < V4; ++v) vv_r[v] = fma(float4(vp4[v]), vsc, vbi);
            }
        }
        dmlx_kv_tree_flash_accum_step<Q_PER_SG, V4>(kp, kv_r, vv_r, valid, k_beg, q_pos, mask, qv, ov, mv, lv, p);
    }
    dmlx_kv_tree_flash_store_epilogue<HD, Q_PER_SG, V4>(valid, t_idx, h_idx, ov, mv, lv, sp, d0, lane, p, part_o, part_ml, attn_out);
}

// Cooperative TG-staged Tree FlashDecoding for HD=512 (BK=4, 8 KiB when K_EQ_V, 16 KiB otherwise).
template <uint HD, int FMT, bool K_EQ_V>
kernel void dmlx_kv_tree_flash_staged_tpl(
    device const float *q_buf              [[buffer(0)]],
    device const void *k_data_raw          [[buffer(1)]],
    device const bfloat2 *k_meta           [[buffer(2)]],
    device const void *v_data_raw          [[buffer(3)]],
    device const bfloat2 *v_meta           [[buffer(4)]],
    device float *part_o                   [[buffer(5)]],
    device float2 *part_ml                 [[buffer(6)]],
    device const uint *tree_masks          [[buffer(7)]],
    device const int *depths               [[buffer(8)]],
    constant DmlxKvTreeFlashParams &p      [[buffer(9)]],
    device void *attn_out                  [[buffer(10)]],
    uint3 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    constexpr uint Q_PER_SG = (HD == 512u) ? 1u : 2u;
    constexpr uint BK = 4u;
    constexpr uint V4 = HD >> 7u;
    constexpr uint GROUPS_PER_ROW = HD >> 5u;

    const int kvh = int(tgid.x), q_grp = int(tgid.y), sp = int(tgid.z);
    if (kvh >= p.n_kv_heads || sp >= p.n_splits) return;

    const int gqa = p.n_heads / p.n_kv_heads;
    const int total_q = gqa * p.L;
    const int tg_k_begin = p.is_sliding ? max(0, p.start_pos - p.sliding_window + 1) : 0;
    const int tg_k_end = p.start_pos + p.L;
    const int chunk = (tg_k_end - tg_k_begin + p.n_splits - 1) / p.n_splits;
    const int s_begin = tg_k_begin + sp * chunk;
    const int s_end = min(tg_k_end, s_begin + chunk);
    const uint d0 = lane * (V4 * 4u);

    bool valid[Q_PER_SG];
    int t_idx[Q_PER_SG], h_idx[Q_PER_SG], q_pos[Q_PER_SG], k_beg[Q_PER_SG];
    uint mask[Q_PER_SG];
    float4 qv[Q_PER_SG][V4], ov[Q_PER_SG][V4];
    float mv[Q_PER_SG], lv[Q_PER_SG];

    const float scale_log2 = p.attn_scale * 1.4426950408889634f;
    #pragma unroll
    for (uint qi = 0u; qi < Q_PER_SG; ++qi) {
        const int q_idx = q_grp * int(8u * Q_PER_SG) + int(sg * Q_PER_SG + qi);
        valid[qi] = (q_idx < total_q);
        t_idx[qi] = valid[qi] ? (q_idx / gqa) : 0;
        h_idx[qi] = valid[qi] ? (kvh * gqa + (q_idx % gqa)) : 0;
        q_pos[qi] = valid[qi] ? (p.start_pos + (p.is_tree ? depths[t_idx[qi]] : t_idx[qi])) : 0;
        k_beg[qi] = p.is_sliding ? max(0, q_pos[qi] - p.sliding_window + 1) : 0;
        mask[qi] = (valid[qi] && p.is_tree) ? tree_masks[t_idx[qi]] : 0u;
        mv[qi] = -1e38f;
        lv[qi] = 0.0f;
        device const float4 *qh = (device const float4 *)(q_buf + ((size_t)t_idx[qi] * (size_t)p.n_heads + (size_t)h_idx[qi]) * HD + d0);
        #pragma unroll
        for (uint v = 0u; v < V4; ++v) {
            qv[qi][v] = valid[qi] ? (qh[v] * scale_log2) : float4(0.0f);
            ov[qi][v] = float4(0.0f);
        }
    }

    threadgroup float ks[BK * HD];
    threadgroup float vs[K_EQ_V ? 1u : (BK * HD)];

    const size_t head_slot_base = (size_t)kvh * (size_t)p.kv_cap;
    device const bfloat *k_bf16 = (device const bfloat *)k_data_raw;
    device const bfloat *v_bf16 = (device const bfloat *)v_data_raw;
    device const uchar *k_q8 = (device const uchar *)k_data_raw;
    device const uchar *v_q8 = (device const uchar *)v_data_raw;
    constexpr uint V4_PER_ROW = HD >> 2u;
    constexpr uint LB_SHIFT = (HD == 256u) ? 6u : 7u;
    constexpr int LB_STRIDE = (HD == 256u) ? 4 : 2;
    const int lb_base = int(tid >> LB_SHIFT);
    const uint ld_off = (tid & (V4_PER_ROW - 1u)) << 2u;
    const uint lg_idx = ld_off >> 5u;

    for (int kp0 = s_begin; kp0 < s_end; kp0 += int(BK)) {
        const int bk = min(int(BK), s_end - kp0);
        #pragma unroll
        for (int lb_idx = lb_base; lb_idx < int(BK); lb_idx += LB_STRIDE) {
            if (lb_idx < bk) {
                const int kp = kp0 + lb_idx;
                const int slot = p.is_sliding ? (kp % p.kv_cap) : kp;
                const size_t sidx = head_slot_base + (size_t)slot;
                const size_t el = sidx * HD + (size_t)ld_off;
                threadgroup float4 *kdst = (threadgroup float4 *)(ks + (uint)lb_idx * HD + ld_off);
                if (FMT == 0) {
                    *kdst = float4(*((device const bfloat4 *)(k_bf16 + el)));
                    if (!K_EQ_V) *((threadgroup float4 *)(vs + (uint)lb_idx * HD + ld_off)) = float4(*((device const bfloat4 *)(v_bf16 + el)));
                } else {
                    const size_t sb = sidx * GROUPS_PER_ROW + (size_t)lg_idx;
                    const bfloat2 ksb = k_meta[sb];
                    *kdst = fma(float4(*((device const uchar4 *)(k_q8 + el))), float(ksb.x), float(ksb.y));
                    if (!K_EQ_V) {
                        const bfloat2 vsb = v_meta[sb];
                        *((threadgroup float4 *)(vs + (uint)lb_idx * HD + ld_off)) = fma(float4(*((device const uchar4 *)(v_q8 + el))), float(vsb.x), float(vsb.y));
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int b = 0; b < bk; ++b) {
            const int kp = kp0 + b;
            const threadgroup float4 *kt = (const threadgroup float4 *)(ks + (uint)b * HD + d0);
            const threadgroup float4 *vt = K_EQ_V ? kt : (const threadgroup float4 *)(vs + (uint)b * HD + d0);
            float4 kv_r[V4], vv_r[V4];
            #pragma unroll
            for (uint v = 0u; v < V4; ++v) {
                kv_r[v] = kt[v];
                vv_r[v] = K_EQ_V ? kv_r[v] : vt[v];
            }
            dmlx_kv_tree_flash_accum_step<Q_PER_SG, V4>(kp, kv_r, vv_r, valid, k_beg, q_pos, mask, qv, ov, mv, lv, p);
        }
        if (kp0 + int(BK) < s_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    dmlx_kv_tree_flash_store_epilogue<HD, Q_PER_SG, V4>(valid, t_idx, h_idx, ov, mv, lv, sp, d0, lane, p, part_o, part_ml, attn_out);
}

#define DMLX_INST_TREE_FLASH_DIRECT(NAME, HD, FMT, KEQV) \
    template [[host_name(#NAME)]] kernel void dmlx_kv_tree_flash_direct_tpl<HD, FMT, KEQV>( \
        device const float *, device const void *, device const bfloat2 *, device const void *, device const bfloat2 *, \
        device float *, device float2 *, device const uint *, device const int *, constant DmlxKvTreeFlashParams &, \
        device void *, uint3, uint, uint);

DMLX_INST_TREE_FLASH_DIRECT(dmlx_kv_tree_flash_split_bf16_hd128,      128u, 0, false)
DMLX_INST_TREE_FLASH_DIRECT(dmlx_kv_tree_flash_split_q8_hd128,        128u, 2, false)
DMLX_INST_TREE_FLASH_DIRECT(dmlx_kv_tree_flash_split_bf16_hd256,      256u, 0, false)
DMLX_INST_TREE_FLASH_DIRECT(dmlx_kv_tree_flash_split_q8_hd256,        256u, 2, false)
// Measured on M4 Pro (GQA=8, HD=512): Direct-L1 wins BF16 K==V (1.05-1.29x, 0 B TG),
// while cooperative BK=4 TG staging wins Q8_GS32 (avoids 8x dequant amplification) and BF16 K!=V L=1.
DMLX_INST_TREE_FLASH_DIRECT(dmlx_kv_tree_flash_split_bf16_hd512_keqv, 512u, 0, true)
#undef DMLX_INST_TREE_FLASH_DIRECT

#define DMLX_INST_TREE_FLASH_STAGED(NAME, HD, FMT, KEQV) \
    template [[host_name(#NAME)]] kernel void dmlx_kv_tree_flash_staged_tpl<HD, FMT, KEQV>( \
        device const float *, device const void *, device const bfloat2 *, device const void *, device const bfloat2 *, \
        device float *, device float2 *, device const uint *, device const int *, constant DmlxKvTreeFlashParams &, \
        device void *, uint3, uint, uint, uint);

DMLX_INST_TREE_FLASH_STAGED(dmlx_kv_tree_flash_split_bf16_hd512,      512u, 0, false)
DMLX_INST_TREE_FLASH_STAGED(dmlx_kv_tree_flash_split_q8_hd512,        512u, 2, false)
DMLX_INST_TREE_FLASH_STAGED(dmlx_kv_tree_flash_split_q8_hd512_keqv,   512u, 2, true)
#undef DMLX_INST_TREE_FLASH_STAGED

// Generic tree-masked Split-K FlashDecoding fallback for arbitrary head_dim <= 512 and Q4_GS32.
template <int FMT>
kernel void dmlx_kv_tree_flash_generic_tpl(
    device const float *q_buf              [[buffer(0)]],
    device const void *k_data_raw          [[buffer(1)]],
    device const bfloat2 *k_meta           [[buffer(2)]],
    device const void *v_data_raw          [[buffer(3)]],
    device const bfloat2 *v_meta           [[buffer(4)]],
    device float *part_o                   [[buffer(5)]],
    device float2 *part_ml                 [[buffer(6)]],
    device const uint *tree_masks          [[buffer(7)]],
    device const int *depths               [[buffer(8)]],
    constant DmlxKvTreeFlashParams &p      [[buffer(9)]],
    uint3 tgid                             [[threadgroup_position_in_grid]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    dmlx_kv_flash_split_core<FMT, true>(q_buf, k_data_raw, k_meta, v_data_raw, v_meta, part_o, part_ml,
        tree_masks, depths, p.n_heads, p.n_kv_heads, p.head_dim, p.kv_cap, p.start_pos, p.is_sliding, p.sliding_window, p.L, p.attn_scale, tgid, lane);
}

template [[host_name("dmlx_kv_tree_flash_split_bf16")]]
kernel void dmlx_kv_tree_flash_generic_tpl<0>(
    device const float *, device const void *, device const bfloat2 *, device const void *, device const bfloat2 *,
    device float *, device float2 *, device const uint *, device const int *, constant DmlxKvTreeFlashParams &, uint3, uint);
template [[host_name("dmlx_kv_tree_flash_split_q4")]]
kernel void dmlx_kv_tree_flash_generic_tpl<1>(
    device const float *, device const void *, device const bfloat2 *, device const void *, device const bfloat2 *,
    device float *, device float2 *, device const uint *, device const int *, constant DmlxKvTreeFlashParams &, uint3, uint);
template [[host_name("dmlx_kv_tree_flash_split_q8")]]
kernel void dmlx_kv_tree_flash_generic_tpl<2>(
    device const float *, device const void *, device const bfloat2 *, device const void *, device const bfloat2 *,
    device float *, device float2 *, device const uint *, device const int *, constant DmlxKvTreeFlashParams &, uint3, uint);

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310)
// Hardware FP32 MMA Split-K Tree FlashDecoding for HD in {128, 256, 512} (BF16/Q8_GS32).
// Uses 1 SG/head for HD in {128, 256} and 2 SGs/head across 256-dim halves for HD=512.
template <uint HD>
kernel void dmlx_kv_tree_sdpa_split_mma_tpl(
    device const float *q_buf              [[buffer(0)]],
    device const void *k_data_raw          [[buffer(1)]],
    device const bfloat2 *k_meta           [[buffer(2)]],
    device const void *v_data_raw          [[buffer(3)]],
    device const bfloat2 *v_meta           [[buffer(4)]],
    device float *part_o                   [[buffer(5)]],
    device float2 *part_ml                 [[buffer(6)]],
    device const uint *tree_masks          [[buffer(7)]],
    device const int *depths               [[buffer(8)]],
    constant DmlxKvTreeFlashParams &p      [[buffer(9)]],
    uint3 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    constexpr uint SD = (HD == 512u) ? 4u : ((HD == 256u) ? 2u : 1u);
    constexpr bool SPLIT_D = (SD > 1u);
    constexpr bool SEPARATE_V = (HD <= 256u);
    constexpr uint BK = 16u;
    constexpr uint D_SLICE = HD / SD;
    constexpr uint DF_SLICE = D_SLICE >> 3u;
    constexpr uint KT = 2u;
    constexpr uint LDK = HD + 8u;
    constexpr uint V4_PER_ROW = HD >> 2u;
    constexpr uint V4_SHIFT = (HD == 128u) ? 5u : ((HD == 512u) ? 7u : 6u);
    constexpr uint TOTAL_V4 = BK * V4_PER_ROW;
    constexpr uint GROUPS_PER_ROW = HD >> 5u;
    constexpr uint MAX_H_TG = 8u / SD;

    const uint gqa = uint(p.n_heads / p.n_kv_heads);
    const uint heads_per_tg = min(gqa, MAX_H_TG);
    const uint head_groups = (gqa + MAX_H_TG - 1u) / MAX_H_TG;
    const uint nt = heads_per_tg * SD * 32u;

    const uint kvh = tgid.x / head_groups;
    const uint grp = tgid.x % head_groups;
    const uint row0 = tgid.y * 8u;
    const uint sp = tgid.z;
    if (kvh >= uint(p.n_kv_heads) || int(row0) >= p.L || int(sp) >= p.n_splits) return;

    const uint local_h = sg / SD;
    const uint sg_d = sg % SD;
    const uint d_off = sg_d * D_SLICE;
    const uint h = kvh * gqa + grp * heads_per_tg + local_h;
    const bool head_ok = (h < (kvh + 1u) * gqa) && (int(h) < p.n_heads);
    const uint h_clamped = min(h, uint(p.n_heads - 1));
    const uint fm = dmlx_mma_fm(lane);
    const uint fn = dmlx_mma_fn(lane);
    const uint row = row0 + fm;
    const bool row_ok = (int(row) < p.L) && head_ok;
    const uint r_clamped = min(row, uint(p.L - 1));

    const int q_pos = p.start_pos + (p.is_tree ? depths[r_clamped] : int(r_clamped));
    const int k_beg = p.is_sliding ? max(0, q_pos - p.sliding_window + 1) : 0;
    const uint mask = p.is_tree ? tree_masks[r_clamped] : 0u;

    const int tg_k_begin = p.is_sliding ? max(0, p.start_pos - p.sliding_window + 1) : 0;
    const int tg_k_end = p.start_pos + p.L;
    const int chunk = (tg_k_end - tg_k_begin + p.n_splits - 1) / p.n_splits;
    const int s_begin = tg_k_begin + int(sp) * chunk;
    const int s_end = min(tg_k_end, s_begin + chunk);

    // Stream Q inline from L1 (0 q_reg regs) with DF_SLICE=16 across all HD to avoid Apple GPU register spills.
    device const float *qrow = q_buf + ((size_t)r_clamped * (size_t)p.n_heads + (size_t)h_clamped) * HD + d_off + fn;
    simdgroup_matrix<float, 8, 8> of[DF_SLICE];
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < DF_SLICE; ++d) of[d] = simdgroup_matrix<float, 8, 8>(0.0f);
    float m = -1e38f;
    float l = 0.0f;

    threadgroup bfloat ks[BK * LDK];
    threadgroup bfloat vs[SEPARATE_V ? (BK * LDK) : 1u];
    threadgroup float2 s_red[SPLIT_D ? MAX_H_TG : 1u][SD][2][32];

    const bool k_eq_v = (k_data_raw == v_data_raw) && (p.kv_fmt == 0 || k_meta == v_meta);
    const size_t head_slot_base = (size_t)kvh * (size_t)p.kv_cap;
    device const bfloat *k_bf16 = (device const bfloat *)k_data_raw;
    device const bfloat *v_bf16 = (device const bfloat *)v_data_raw;
    device const uchar *k_q8 = (device const uchar *)k_data_raw;
    device const uchar *v_q8 = (device const uchar *)v_data_raw;
    const float scale_log2 = p.attn_scale * 1.4426950408889634f;

    for (int j0 = s_begin; j0 < s_end; j0 += int(BK)) {
        for (uint i = tid; i < TOTAL_V4; i += nt) {
            const uint r = i >> V4_SHIFT;
            const uint c4 = (i & (V4_PER_ROW - 1u)) << 2u;
            const int kp = j0 + int(r);
            bfloat4 kv4 = bfloat4(bfloat(0.0f));
            bfloat4 vv4 = bfloat4(bfloat(0.0f));
            if (kp < s_end) {
                const int slot = p.is_sliding ? (kp % p.kv_cap) : kp;
                const size_t sidx = head_slot_base + (size_t)slot;
                const size_t el = sidx * HD + (size_t)c4;
                if (p.kv_fmt == 0) {
                    kv4 = *((device const bfloat4 *)(k_bf16 + el));
                    if (SEPARATE_V && !k_eq_v) vv4 = *((device const bfloat4 *)(v_bf16 + el));
                } else {
                    const size_t sb = sidx * GROUPS_PER_ROW + (size_t)(c4 >> 5u);
                    const bfloat2 ksb = k_meta[sb];
                    const uchar4 kq = *((device const uchar4 *)(k_q8 + el));
                    kv4 = bfloat4(float4(kq) * float(ksb.x) + float(ksb.y));
                    if (SEPARATE_V && !k_eq_v) {
                        const bfloat2 vsb = v_meta[sb];
                        const uchar4 vq = *((device const uchar4 *)(v_q8 + el));
                        vv4 = bfloat4(float4(vq) * float(vsb.x) + float(vsb.y));
                    }
                }
            }
            *((threadgroup bfloat4 *)(ks + r * LDK + c4)) = kv4;
            if (SEPARATE_V && !k_eq_v) *((threadgroup bfloat4 *)(vs + r * LDK + c4)) = vv4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> sf[KT];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) sf[t] = simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < DF_SLICE; ++d) {
            simdgroup_matrix<bfloat, 8, 8> mq;
            mq.thread_elements()[0] = row_ok ? bfloat(qrow[d * 8u]) : bfloat(0.0f);
            mq.thread_elements()[1] = row_ok ? bfloat(qrow[d * 8u + 1u]) : bfloat(0.0f);
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < KT; ++t) {
                simdgroup_matrix<bfloat, 8, 8> mk;
                simdgroup_load(mk, ks + t * 8u * LDK + d_off + d * 8u, LDK, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(sf[t], mq, mk, sf[t]);
            }
        }
        if (SPLIT_D) {
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < KT; ++t) {
                s_red[local_h][sg_d][t][lane] = float2(sf[t].thread_elements()[0], sf[t].thread_elements()[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float tmax = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) {
            float2 sum_t = float2(sf[t].thread_elements()[0], sf[t].thread_elements()[1]);
            if (SD == 2u) {
                sum_t = s_red[local_h][0][t][lane] + s_red[local_h][1][t][lane];
            } else if (SD == 4u) {
                sum_t = s_red[local_h][0][t][lane] + s_red[local_h][1][t][lane]
                      + s_red[local_h][2][t][lane] + s_red[local_h][3][t][lane];
            }
            const float raw_s[2] = { sum_t.x, sum_t.y };
            #pragma clang loop unroll(full)
            for (uint e = 0u; e < 2u; ++e) {
                const int kp = j0 + int(t * 8u + fn + e);
                const bool vis = row_ok && (kp < s_end) && (kp >= k_beg) &&
                    (kp < p.start_pos || (p.is_tree ? (((mask >> uint(kp - p.start_pos)) & 1u) != 0u) : (kp <= q_pos)));
                const float s = vis ? (raw_s[e] * scale_log2) : -INFINITY;
                sf[t].thread_elements()[e] = s;
                tmax = max(tmax, s);
            }
        }
        simdgroup_matrix<bfloat, 8, 8> pb[KT];
        dmlx_mma_online_softmax_rescale_8x8<KT, DF_SLICE>(sf, tmax, m, l, pb, of);
        if (!SEPARATE_V && !k_eq_v) {
            for (uint i = tid; i < TOTAL_V4; i += nt) {
                const uint r = i >> V4_SHIFT;
                const uint c4 = (i & (V4_PER_ROW - 1u)) << 2u;
                const int kp = j0 + int(r);
                bfloat4 vv4 = bfloat4(bfloat(0.0f));
                if (kp < s_end) {
                    const int slot = p.is_sliding ? (kp % p.kv_cap) : kp;
                    const size_t sidx = head_slot_base + (size_t)slot;
                    const size_t el = sidx * HD + (size_t)c4;
                    if (p.kv_fmt == 0) {
                        vv4 = *((device const bfloat4 *)(v_bf16 + el));
                    } else {
                        const size_t sb = sidx * GROUPS_PER_ROW + (size_t)(c4 >> 5u);
                        const bfloat2 vsb = v_meta[sb];
                        const uchar4 vq = *((device const uchar4 *)(v_q8 + el));
                        vv4 = bfloat4(float4(vq) * float(vsb.x) + float(vsb.y));
                    }
                }
                *((threadgroup bfloat4 *)(ks + r * LDK + c4)) = vv4;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const threadgroup bfloat *v_stage = (!SEPARATE_V || k_eq_v) ? ks : vs;
        dmlx_mma_pv_8x8<KT, DF_SLICE, LDK>(pb, v_stage + d_off, of);
        if (j0 + int(BK) < s_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_ok) {
        const size_t ps = ((size_t)row * (size_t)p.n_heads + (size_t)h) * (size_t)p.n_splits + (size_t)sp;
        if ((!SPLIT_D || sg_d == 0u) && fn == 0u) {
            part_ml[ps] = float2(m > -1e30f ? (m * 0.6931471805599453f) : -1e38f, l);
        }
        device float *po = part_o + ps * HD + d_off + fn;
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < DF_SLICE; ++d) {
            po[d * 8u + 0u] = of[d].thread_elements()[0];
            po[d * 8u + 1u] = of[d].thread_elements()[1];
        }
    }
}

template [[host_name("dmlx_kv_tree_sdpa_split_mma_hd128")]]
kernel void dmlx_kv_tree_sdpa_split_mma_tpl<128u>(
    device const float *, device const void *, device const bfloat2 *, device const void *, device const bfloat2 *,
    device float *, device float2 *, device const uint *, device const int *, constant DmlxKvTreeFlashParams &,
    uint3, uint, uint, uint);
template [[host_name("dmlx_kv_tree_sdpa_split_mma_hd256")]]
kernel void dmlx_kv_tree_sdpa_split_mma_tpl<256u>(
    device const float *, device const void *, device const bfloat2 *, device const void *, device const bfloat2 *,
    device float *, device float2 *, device const uint *, device const int *, constant DmlxKvTreeFlashParams &,
    uint3, uint, uint, uint);
template [[host_name("dmlx_kv_tree_sdpa_split_mma_hd512")]]
kernel void dmlx_kv_tree_sdpa_split_mma_tpl<512u>(
    device const float *, device const void *, device const bfloat2 *, device const void *, device const bfloat2 *,
    device float *, device float2 *, device const uint *, device const int *, constant DmlxKvTreeFlashParams &,
    uint3, uint, uint, uint);
#endif // __METAL_VERSION__ >= 310

struct DmlxCompactDenseKvParams {
    int n_kv_heads;
    int head_dim;
    int kv_cap;
    int start_pos;
    int is_sliding;
    int acc_len;
    int kv_fmt; // 0=BF16, 1=Q4_GS32, 2=Q8_GS32
};

template <typename ElemT>
static inline void dmlx_compact_plane_tpl(
    device ElemT *buf,
    device uint *meta_u32,
    threadgroup ElemT *tg_buf,
    threadgroup uint *tg_meta,
    device const int *acc_path,
    size_t head_slot_base,
    int row_stride,
    int n_groups,
    int start_pos,
    int kv_cap,
    int is_sliding,
    int acc_len,
    uint d,
    bool do_data,
    bool do_meta,
    uint meta_col)
{
    const int n = min(max(acc_len, 0), 16);
    if (kv_cap <= 0 || n <= 0) return;
    for (int i = 0; i < n; ++i) {
        const int src_p = start_pos + acc_path[i];
        const bool ok = (src_p >= 0) && (is_sliding != 0 || src_p < kv_cap);
        const size_t s_idx = head_slot_base + (size_t)(ok ? (is_sliding ? (src_p % kv_cap) : src_p) : 0);
        if (do_data) tg_buf[(size_t)i * (size_t)row_stride + (size_t)d] = ok ? buf[s_idx * (size_t)row_stride + (size_t)d] : ElemT(0);
        if (do_meta) tg_meta[(size_t)i * (size_t)n_groups + (size_t)meta_col] = ok ? meta_u32[s_idx * (size_t)n_groups + (size_t)meta_col] : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (int i = 0; i < n; ++i) {
        const int dst_p = start_pos + i;
        if (dst_p < 0 || (!is_sliding && dst_p >= kv_cap)) continue;
        const size_t d_idx = head_slot_base + (size_t)(is_sliding ? (dst_p % kv_cap) : dst_p);
        if (do_data) buf[d_idx * (size_t)row_stride + (size_t)d] = tg_buf[(size_t)i * (size_t)row_stride + (size_t)d];
        if (do_meta) meta_u32[d_idx * (size_t)n_groups + (size_t)meta_col] = tg_meta[(size_t)i * (size_t)n_groups + (size_t)meta_col];
    }
}

// Stage one KV plane at a time through threadgroup memory (17 KB total for hd<=512)
// so tree compaction uses zero thread-local arrays and avoids Metal AIR bfloat2
// dynamic-array stack-spill miscompilations across barriers on Q8/Q4 metadata.
inline void dmlx_kv_compact_dense_body(
    device void *k_data_raw,
    device bfloat2 *k_meta,
    device void *v_data_raw,
    device bfloat2 *v_meta,
    device const int *acc_path,
    constant DmlxCompactDenseKvParams &p,
    int acc_len,
    uint kvh,
    uint d,
    threadgroup uint *tg_u32,
    threadgroup uint *tg_meta)
{
    if (int(kvh) >= p.n_kv_heads || acc_len <= 0 || p.head_dim > 512) return;
    const size_t head_slot_base = (size_t)kvh * (size_t)p.kv_cap;
    const int n_groups = p.head_dim >> 5;
    const bool valid_d = (int(d) < p.head_dim);

    for (int plane = 0; plane < 2; ++plane) {
        device void *data_raw = (plane == 0) ? k_data_raw : v_data_raw;
        device uint *meta_u32 = (device uint *)((plane == 0) ? k_meta : v_meta);
        if (p.kv_fmt == 0) {
            dmlx_compact_plane_tpl((device ushort *)data_raw, meta_u32, (threadgroup ushort *)tg_u32, tg_meta,
                acc_path, head_slot_base, p.head_dim, n_groups, p.start_pos, p.kv_cap, p.is_sliding, acc_len, d, valid_d, false, 0u);
        } else if (p.kv_fmt == 2) {
            dmlx_compact_plane_tpl((device uchar *)data_raw, meta_u32, (threadgroup uchar *)tg_u32, tg_meta,
                acc_path, head_slot_base, p.head_dim, n_groups, p.start_pos, p.kv_cap, p.is_sliding, acc_len, d, valid_d, valid_d && ((d & 31u) == 0u), d >> 5u);
        } else {
            const int n_words = p.head_dim >> 3;
            dmlx_compact_plane_tpl((device uint *)data_raw, meta_u32, tg_u32, tg_meta,
                acc_path, head_slot_base, n_words, n_groups, p.start_pos, p.kv_cap, p.is_sliding, acc_len, d, int(d) < n_words, int(d) < n_groups, d);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Hazard-free tree KV compaction on GPU (BF16 / Q4_GS32 / Q8_GS32).
// Grid: (n_kv_heads, 1, 1), TG: (head_dim, 1, 1).
kernel void dmlx_kv_compact_dense(
    device void *k_data_raw              [[buffer(0)]],
    device bfloat2 *k_meta               [[buffer(1)]],
    device void *v_data_raw              [[buffer(2)]],
    device bfloat2 *v_meta               [[buffer(3)]],
    device const int *acc_path           [[buffer(4)]],
    constant DmlxCompactDenseKvParams &p [[buffer(5)]],
    uint kvh                             [[threadgroup_position_in_grid]],
    uint d                               [[thread_index_in_threadgroup]])
{
    threadgroup uint tg_u32[16 * 256];
    threadgroup uint tg_meta[16 * 16];
    dmlx_kv_compact_dense_body(k_data_raw, k_meta, v_data_raw, v_meta, acc_path, p, min(p.acc_len, 16), kvh, d, tg_u32, tg_meta);
}

// Single-CB GPU-chained tree KV compaction (early-exits when acc_meta[1] != 0 sequential).
kernel void dmlx_kv_compact_dense_gpu(
    device void *k_data_raw              [[buffer(0)]],
    device bfloat2 *k_meta               [[buffer(1)]],
    device void *v_data_raw              [[buffer(2)]],
    device bfloat2 *v_meta               [[buffer(3)]],
    device const int *acc_path           [[buffer(4)]],
    constant DmlxCompactDenseKvParams &p [[buffer(5)]],
    device const uint *acc_meta          [[buffer(6)]], // [0]=acc_len, [1]=is_seq
    uint kvh                             [[threadgroup_position_in_grid]],
    uint d                               [[thread_index_in_threadgroup]])
{
    if (acc_meta[1] != 0u) return;
    threadgroup uint tg_u32[16 * 256];
    threadgroup uint tg_meta[16 * 16];
    dmlx_kv_compact_dense_body(k_data_raw, k_meta, v_data_raw, v_meta, acc_path, p, min(int(acc_meta[0]), 16), kvh, d, tg_u32, tg_meta);
}
#endif // !DMLX_KV_PAGED_ONLY

#ifndef DMLX_KV_DENSE_ONLY
// Unified Block-Paged Hadamard-Q8 KV + DC-Box + Super-Box Kernels (BLOCK=16)

struct DmlxKvSealParams {
    uint start_block;
    uint n_blocks;
    uint block_cap;
    uint n_kv_heads;
    uint slot_bytes;
    uint v_byte_off;
    uint has_v;
    uint src_is_bf16;
    uint write_dc_box;
    uint src_layout_head_major;
    uint src_cap;
    uint src_token_off;
    uint rope_dim;
    uint use_block_id_table;
};

struct DmlxKvSuperBoxParams {
    uint start_super;
    uint n_supers;
    uint n_blocks;
    uint n_kv_heads;
    uint stride;
    uint use_block_id_table;
};

struct DmlxKvDcScoreParams {
    uint S;
    uint n_heads;
    uint n_kv_heads;
    uint n_eval;
    uint use_cand;
    uint block_cap;
    float attn_scale;
    uint q_group_rows;
    uint total_q_rows;
    uint pin_sink_hi;
    uint pin_local_lo;
    uint use_block_id_table;
};

struct DmlxKvPagedSdpaParams {
    uint S;
    uint n_heads;
    uint n_kv_heads;
    uint n_blocks;
    uint block_topk;
    uint slot_bytes;
    uint v_byte_off;
    uint has_v;
    uint tail_len;
    uint tail_cap;
    uint is_sparse;
    uint is_tree;
    float attn_scale;
    uint n_splits;
};

struct DmlxKvPagedPrefillMmaParams {
    uint S;
    uint n_heads;
    uint n_kv_heads;
    uint gqa_ratio;
    uint n_blocks;
    uint n_iter_blocks;
    uint is_sparse;
    uint slot_bytes;
    uint v_byte_off;
    uint has_v;
    uint tail_len;
    uint tail_cap;
    uint gate_row_stride;
    uint gate_head_stride;
    uint gate_head_offset;
    uint q_blocks_per_tg;
    float scale_log2;
    uint sparse_q_rows;
};

static inline void dmlx_kv_wht_dispatch(uint HD, threadgroup float *buf, uint tid) {
    if (HD == 128u) dmlx_wht128_tg(buf, tid);
    else if (HD == 256u) dmlx_wht256_tg(buf, tid);
    else dmlx_wht512_tg(buf, tid);
}

static inline float dmlx_kv_absmax_dispatch(uint HD, float v0, float v1, threadgroup float *red, uint tid) {
    if (HD == 128u) return dmlx_tg_absmax128(v0, red, tid);
    if (HD == 256u) return dmlx_tg_absmax256(v0, red, tid);
    return dmlx_tg_absmax512(v0, v1, red, tid);
}

template <uint HD>
static inline void dmlx_kv_emit_dcbox(
    float mn0, float mx0, float mn1, float mx1,
    size_t box_id, device uchar *box_data, device half2 *box_meta,
    threadgroup float *red, uint tid)
{
    const float c0 = 0.5f * (mx0 + mn0), r0 = 0.5f * (mx0 - mn0);
    const float c1 = (HD == 512u) ? (0.5f * (mx1 + mn1)) : 0.0f;
    const float r1 = (HD == 512u) ? (0.5f * (mx1 - mn1)) : 0.0f;
    const half cs_h = half(max(dmlx_kv_absmax_dispatch(HD, c0, c1, red, tid) / 127.0f, 1e-6f));
    const float cs = max(float(cs_h), 1e-6f);
    const char cq0 = char(clamp(rint(c0 / cs), -127.0f, 127.0f));
    const char cq1 = (HD == 512u) ? char(clamp(rint(c1 / cs), -127.0f, 127.0f)) : char(0);

    const float pad0 = r0 + abs(c0 - float(cq0) * cs) + 1e-5f;
    const float pad1 = (HD == 512u) ? (r1 + abs(c1 - float(cq1) * cs) + 1e-5f) : 0.0f;
    // Inflate r_scale by 1.004x before half conversion so quantized radius stays a strict upper bound.
    const half rs_h = half(max(dmlx_kv_absmax_dispatch(HD, pad0, pad1, red, tid) / 255.0f, 1e-6f) * 1.004f);
    const float rs = max(float(rs_h), 1e-6f);

    device char *c_dst = (device char *)(box_data + box_id * (size_t)(2u * HD));
    device uchar *r_dst = box_data + box_id * (size_t)(2u * HD) + (size_t)HD;
    c_dst[tid] = cq0;
    r_dst[tid] = uchar(clamp(ceil(pad0 / rs), 0.0f, 255.0f));
    if (HD == 512u) {
        c_dst[tid + 256u] = cq1;
        r_dst[tid + 256u] = uchar(clamp(ceil(pad1 / rs), 0.0f, 255.0f));
    }
    if (tid == 0u) box_meta[box_id] = half2(cs_h, rs_h);
}

// Rotate [S, n_heads, HD] BF16/F32 vectors into Hadamard domain (BF16 out).
// Grid: (n_heads, S, 1), TG: (HD == 512 ? 256 : HD, 1, 1).
template <uint HD>
kernel void dmlx_kv_wht_rows_tpl(
    const device void *src          [[buffer(0)]],
    device bfloat *dst              [[buffer(1)]],
    constant uint &n_heads          [[buffer(2)]],
    constant uint &S                [[buffer(3)]],
    constant uint &src_is_bf16      [[buffer(4)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint2 tgid                      [[threadgroup_position_in_grid]])
{
    const uint h = tgid.x;
    const uint s = tgid.y;
    if (h >= n_heads || s >= S) return;
    threadgroup float wbuf[HD];
    const size_t off = ((size_t)s * (size_t)n_heads + (size_t)h) * (size_t)HD;
    const device bfloat *sb = (const device bfloat *)src;
    const device float *sf = (const device float *)src;
    wbuf[tid] = (src_is_bf16 != 0u) ? float(sb[off + tid]) : sf[off + tid];
    if (HD == 512u) wbuf[tid + 256u] = (src_is_bf16 != 0u) ? float(sb[off + tid + 256u]) : sf[off + tid + 256u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dmlx_kv_wht_dispatch(HD, wbuf, tid);
    dst[off + tid] = bfloat(wbuf[tid]);
    if (HD == 512u) dst[off + tid + 256u] = bfloat(wbuf[tid + 256u]);
}

// Seal N complete 16-token blocks into 16 KiB-aligned UMA chunk slots in Hadamard-Q8
// format and emit strict-upper-bound INT8 DC-Box (center, radius) per (block, kv_head).
// Grid: (n_kv_heads, n_blocks, 1), TG: (HD == 512 ? 256 : HD, 1, 1).
template <uint HD>
kernel void dmlx_kv_seal_block_hq8_tpl(
    const device void *k_src              [[buffer(0)]],
    const device void *v_src              [[buffer(1)]],
    const device DmlxKvChunkPtr *chunks   [[buffer(2)]],
    const device uint *slot_table         [[buffer(3)]],
    device half *block_scales             [[buffer(4)]],
    device uchar *dc_data                 [[buffer(5)]],
    device half2 *dc_meta                 [[buffer(6)]],
    constant DmlxKvSealParams &p          [[buffer(7)]],
    const device uint *block_id_table     [[buffer(8)]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint2 tgid                            [[threadgroup_position_in_grid]])
{
    const uint hk = tgid.x;
    const uint bi_rel = tgid.y;
    if (hk >= p.n_kv_heads || bi_rel >= p.n_blocks) return;

    const uint blk = p.start_block + bi_rel;
    if (blk >= p.block_cap) return;
    const uint phys_slot = slot_table[blk];
    if (phys_slot == 0xFFFFFFFFu) return;

    const uint chunk_id = phys_slot >> 6u;
    const uint local_slot = phys_slot & 63u;
    if (chunk_id >= 4096u || chunks[chunk_id].data == nullptr) return;
    device uchar *slot_base = chunks[chunk_id].data + (size_t)local_slot * (size_t)p.slot_bytes;
    device char *k_dst_base = (device char *)slot_base;
    device char *v_dst_base = (device char *)(slot_base + (size_t)p.v_byte_off);

    const uint planes = (p.has_v != 0u) ? 2u : 1u;
    const size_t sc_blk_base = (size_t)phys_slot * (size_t)planes * 16u * (size_t)p.n_kv_heads;

    threadgroup float wbuf[HD];
    threadgroup float red[8];

    float kmin0 = 1e38f, kmax0 = -1e38f;
    float kmin1 = 1e38f, kmax1 = -1e38f;

    const device bfloat *k_bf16 = (const device bfloat *)k_src;
    const device float *k_f32 = (const device float *)k_src;
    const device bfloat *v_bf16 = (const device bfloat *)v_src;
    const device float *v_f32 = (const device float *)v_src;

    for (uint t = 0u; t < 16u; ++t) {
        const uint tok = p.src_token_off + bi_rel * 16u + t;
        const size_t row_off = (p.src_layout_head_major != 0u)
            ? (((size_t)hk * (size_t)p.src_cap + (size_t)tok) * (size_t)HD)
            : (((size_t)tok * (size_t)p.n_kv_heads + (size_t)hk) * (size_t)HD);

        if (HD == 512u) {
            wbuf[tid] = (p.src_is_bf16 != 0u) ? float(k_bf16[row_off + tid]) : k_f32[row_off + tid];
            wbuf[tid + 256u] = (p.src_is_bf16 != 0u) ? float(k_bf16[row_off + tid + 256u]) : k_f32[row_off + tid + 256u];
        } else {
            wbuf[tid] = (p.src_is_bf16 != 0u) ? float(k_bf16[row_off + tid]) : k_f32[row_off + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dmlx_kv_wht_dispatch(HD, wbuf, tid);

        const float kv0 = wbuf[tid];
        const float kv1 = (HD == 512u) ? wbuf[tid + 256u] : 0.0f;
        const float raw_ksc = max(dmlx_kv_absmax_dispatch(HD, kv0, kv1, red, tid) / 127.0f, 1e-6f);
        const float ksc = float(half(raw_ksc));
        const float inv_ksc = (ksc > 0.0f) ? (1.0f / ksc) : 0.0f;

        const size_t tok_dst = ((size_t)t * (size_t)p.n_kv_heads + (size_t)hk) * (size_t)HD;
        const char q0 = char(clamp(rint(kv0 * inv_ksc), -127.0f, 127.0f));
        k_dst_base[tok_dst + tid] = q0;
        const float dq0 = float(q0) * ksc;
        kmin0 = min(kmin0, min(kv0, dq0));
        kmax0 = max(kmax0, max(kv0, dq0));

        if (HD == 512u) {
            const char q1 = char(clamp(rint(kv1 * inv_ksc), -127.0f, 127.0f));
            k_dst_base[tok_dst + tid + 256u] = q1;
            const float dq1 = float(q1) * ksc;
            kmin1 = min(kmin1, min(kv1, dq1));
            kmax1 = max(kmax1, max(kv1, dq1));
        }
        if (tid == 0u) {
            block_scales[sc_blk_base + (size_t)t * (size_t)p.n_kv_heads + (size_t)hk] = half(ksc);
        }

        if (p.has_v != 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (HD == 512u) {
                wbuf[tid] = (p.src_is_bf16 != 0u) ? float(v_bf16[row_off + tid]) : v_f32[row_off + tid];
                wbuf[tid + 256u] = (p.src_is_bf16 != 0u) ? float(v_bf16[row_off + tid + 256u]) : v_f32[row_off + tid + 256u];
            } else {
                wbuf[tid] = (p.src_is_bf16 != 0u) ? float(v_bf16[row_off + tid]) : v_f32[row_off + tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            dmlx_kv_wht_dispatch(HD, wbuf, tid);

            const float vv0 = wbuf[tid];
            const float vv1 = (HD == 512u) ? wbuf[tid + 256u] : 0.0f;
            const float raw_vsc = max(dmlx_kv_absmax_dispatch(HD, vv0, vv1, red, tid) / 127.0f, 1e-6f);
            const float vsc = float(half(raw_vsc));
            const float inv_vsc = (vsc > 0.0f) ? (1.0f / vsc) : 0.0f;
            v_dst_base[tok_dst + tid] = char(clamp(rint(vv0 * inv_vsc), -127.0f, 127.0f));
            if (HD == 512u) {
                v_dst_base[tok_dst + tid + 256u] = char(clamp(rint(vv1 * inv_vsc), -127.0f, 127.0f));
            }
            if (tid == 0u) {
                block_scales[sc_blk_base + (16u + (size_t)t) * (size_t)p.n_kv_heads + (size_t)hk] = half(vsc);
            }
        } else if (p.rope_dim > 0u && hk == 0u && tid < p.rope_dim) {
            device bfloat *rope_dst = (device bfloat *)(slot_base + (size_t)(16u * HD));
            const size_t r_src = (size_t)tok * (size_t)p.rope_dim + (size_t)tid;
            rope_dst[(size_t)t * (size_t)p.rope_dim + (size_t)tid] =
                (p.src_is_bf16 != 0u) ? v_bf16[r_src] : bfloat(v_f32[r_src]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.write_dc_box != 0u) {
        const uint dc_blk = (p.use_block_id_table != 0u) ? block_id_table[blk] : blk;
        if (dc_blk != 0xFFFFFFFFu) {
            dmlx_kv_emit_dcbox<HD>(kmin0, kmax0, kmin1, kmax1,
                (size_t)dc_blk * (size_t)p.n_kv_heads + (size_t)hk, dc_data, dc_meta, red, tid);
        }
    }
}

// Reduce `stride` (default 64) child DC-Boxes into 1 coarse Super-Box preserving exact upper bound.
// Grid: (n_kv_heads, n_supers, 1), TG: (HD == 512 ? 256 : HD, 1, 1).
template <uint HD>
kernel void dmlx_kv_build_super_box_tpl(
    const device uchar *dc_data          [[buffer(0)]],
    const device half2 *dc_meta          [[buffer(1)]],
    device uchar *super_data             [[buffer(2)]],
    device half2 *super_meta             [[buffer(3)]],
    constant DmlxKvSuperBoxParams &p     [[buffer(4)]],
    const device uint *block_id_table    [[buffer(5)]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint2 tgid                           [[threadgroup_position_in_grid]])
{
    const uint hk = tgid.x;
    const uint s_rel = tgid.y;
    if (hk >= p.n_kv_heads || s_rel >= p.n_supers) return;

    const uint s_idx = p.start_super + s_rel;
    const uint b_begin = s_idx * p.stride;
    const uint b_end = min(b_begin + p.stride, p.n_blocks);
    if (b_begin >= b_end) return;

    threadgroup float red[8];
    float mn0 = 1e38f, mx0 = -1e38f;
    float mn1 = 1e38f, mx1 = -1e38f;

    for (uint b = b_begin; b < b_end; ++b) {
        const uint dc_b = (p.use_block_id_table != 0u) ? block_id_table[b] : b;
        if (dc_b == 0xFFFFFFFFu) continue;
        const size_t bid = (size_t)dc_b * (size_t)p.n_kv_heads + (size_t)hk;
        const half2 sc = dc_meta[bid];
        const float cs = float(sc.x);
        const float rs = float(sc.y);
        const device char *cp = (const device char *)(dc_data + bid * (size_t)(2u * HD));
        const device uchar *rp = dc_data + bid * (size_t)(2u * HD) + (size_t)HD;
        const float c0 = float(cp[tid]) * cs;
        const float r0 = float(rp[tid]) * rs;
        mn0 = min(mn0, c0 - r0);
        mx0 = max(mx0, c0 + r0);
        if (HD == 512u) {
            const float c1 = float(cp[tid + 256u]) * cs;
            const float r1 = float(rp[tid + 256u]) * rs;
            mn1 = min(mn1, c1 - r1);
            mx1 = max(mx1, c1 + r1);
        }
    }

    dmlx_kv_emit_dcbox<HD>(mn0, mx0, mn1, mx1,
        (size_t)s_idx * (size_t)p.n_kv_heads + (size_t)hk, super_data, super_meta, red, tid);
}

// Score blocks (or Super-Boxes) using exact DC-Box upper bound max_{r in qgroup, qh}(q*c + |q|*r).
// Grid: use_cand==0 -> ((n_eval + 7) / 8, 1, 1); use_cand!=0 -> ((n_eval + 7) / 8, S, 1). TG: (256, 1, 1).
template <uint HD>
kernel void dmlx_kv_dcbox_score_blocks_tpl(
    const device bfloat *q_rot           [[buffer(0)]],
    const device uchar *dc_data          [[buffer(1)]],
    const device half2 *dc_meta          [[buffer(2)]],
    const device uint *cand_blocks       [[buffer(3)]],
    device float *scores                 [[buffer(4)]],
    constant DmlxKvDcScoreParams &p      [[buffer(5)]],
    const device uint *block_id_table    [[buffer(6)]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint2 tgid                           [[threadgroup_position_in_grid]])
{
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint ci = tgid.x * 8u + sg;
    if (ci >= p.n_eval) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    constexpr uint V4 = HD >> 7u;
    const uint d0 = lane * (V4 * 4u);
    const uint qgr = max(p.q_group_rows, 1u);
    const uint total_q = (qgr > 1u) ? p.total_q_rows : p.S;

    // Dense / Stage-1 Super-Box scan (use_cand == 0): hoist DC-Box (c, r) loads
    // outside the S loop so multi-row verify/prefill reuses each box in registers.
    if (p.use_cand == 0u) {
        if (ci >= p.block_cap) {
            if (lane == 0u) {
                for (uint s = 0u; s < p.S; ++s) scores[(size_t)s * (size_t)p.n_eval + (size_t)ci] = -INFINITY;
            }
            return;
        }
        if (ci < p.pin_sink_hi || ci >= p.pin_local_lo) {
            if (lane == 0u) {
                for (uint s = 0u; s < p.S; ++s) scores[(size_t)s * (size_t)p.n_eval + (size_t)ci] = 1e30f;
            }
            return;
        }
        const uint dc_blk = (p.use_block_id_table != 0u) ? block_id_table[ci] : ci;
        if (dc_blk == 0xFFFFFFFFu) {
            if (lane == 0u) {
                for (uint s = 0u; s < p.S; ++s) scores[(size_t)s * (size_t)p.n_eval + (size_t)ci] = -INFINITY;
            }
            return;
        }
        for (uint s_base = 0u; s_base < p.S; s_base += 16u) {
            const uint s_cnt = min(16u, p.S - s_base);
            float best_s[16];
            for (uint si = 0u; si < s_cnt; ++si) best_s[si] = -1e38f;
            for (uint hk = 0u; hk < p.n_kv_heads; ++hk) {
                const size_t bid = (size_t)dc_blk * (size_t)p.n_kv_heads + (size_t)hk;
                const half2 sc = dc_meta[bid];
                const float cs = float(sc.x), rs = float(sc.y);
                const device char4 *cp = (const device char4 *)(dc_data + bid * (size_t)(2u * HD) + d0);
                const device uchar4 *rp = (const device uchar4 *)(dc_data + bid * (size_t)(2u * HD) + HD + d0);
                const float4 c0 = float4(cp[0]) * cs, r0 = float4(rp[0]) * rs;
                const float4 c1 = (V4 >= 2u) ? (float4(cp[1]) * cs) : float4(0.0f);
                const float4 r1 = (V4 >= 2u) ? (float4(rp[1]) * rs) : float4(0.0f);
                const float4 c2 = (V4 == 4u) ? (float4(cp[2]) * cs) : float4(0.0f);
                const float4 r2 = (V4 == 4u) ? (float4(rp[2]) * rs) : float4(0.0f);
                const float4 c3 = (V4 == 4u) ? (float4(cp[3]) * cs) : float4(0.0f);
                const float4 r3 = (V4 == 4u) ? (float4(rp[3]) * rs) : float4(0.0f);
                for (uint si = 0u; si < s_cnt; ++si) {
                    const uint r_beg = (s_base + si) * qgr;
                    const uint r_end = min(total_q, r_beg + qgr);
                    for (uint r = r_beg; r < r_end; ++r) {
                        for (uint gi = 0u; gi < gqa; ++gi) {
                            const uint qh = hk * gqa + gi;
                            const device bfloat4 *qp = (const device bfloat4 *)(q_rot + ((size_t)r * (size_t)p.n_heads + (size_t)qh) * (size_t)HD + d0);
                            const float4 q0 = float4(qp[0]);
                            float acc = dot(q0, c0) + dot(abs(q0), r0);
                            float q2_sum = dot(q0, q0);
                            if (V4 >= 2u) {
                                const float4 q1 = float4(qp[1]);
                                acc += dot(q1, c1) + dot(abs(q1), r1);
                                q2_sum += dot(q1, q1);
                            }
                            if (V4 == 4u) {
                                const float4 q2 = float4(qp[2]);
                                const float4 q3 = float4(qp[3]);
                                acc += dot(q2, c2) + dot(abs(q2), r2) + dot(q3, c3) + dot(abs(q3), r3);
                                q2_sum += dot(q2, q2) + dot(q3, q3);
                            }
                            const float inv_qn = rsqrt(max(simd_sum(q2_sum), float(HD)));
                            best_s[si] = max(best_s[si], simd_sum(acc) * inv_qn);
                        }
                    }
                }
            }
            if (lane == 0u) {
                for (uint si = 0u; si < s_cnt; ++si) {
                    scores[(size_t)(s_base + si) * (size_t)p.n_eval + (size_t)ci] = best_s[si];
                }
            }
        }
        return;
    }

    const uint s = tgid.y;
    if (s >= p.S) return;
    const uint blk = cand_blocks[(size_t)s * (size_t)p.n_eval + (size_t)ci];
    if (blk == 0xFFFFFFFFu || blk >= p.block_cap) {
        if (lane == 0u) scores[(size_t)s * (size_t)p.n_eval + (size_t)ci] = -INFINITY;
        return;
    }
    if (blk < p.pin_sink_hi || blk >= p.pin_local_lo) {
        if (lane == 0u) scores[(size_t)s * (size_t)p.n_eval + (size_t)ci] = 1e30f;
        return;
    }
    const uint dc_blk = (p.use_block_id_table != 0u) ? block_id_table[blk] : blk;
    if (dc_blk == 0xFFFFFFFFu) {
        if (lane == 0u) scores[(size_t)s * (size_t)p.n_eval + (size_t)ci] = -INFINITY;
        return;
    }
    const uint r_beg = s * qgr;
    const uint r_end = min(total_q, r_beg + qgr);
    float best_score = -1e38f;
    for (uint hk = 0u; hk < p.n_kv_heads; ++hk) {
        const size_t bid = (size_t)dc_blk * (size_t)p.n_kv_heads + (size_t)hk;
        const half2 sc = dc_meta[bid];
        const float cs = float(sc.x), rs = float(sc.y);
        const device char4 *cp = (const device char4 *)(dc_data + bid * (size_t)(2u * HD) + d0);
        const device uchar4 *rp = (const device uchar4 *)(dc_data + bid * (size_t)(2u * HD) + HD + d0);
        const float4 c0 = float4(cp[0]) * cs, r0 = float4(rp[0]) * rs;
        const float4 c1 = (V4 >= 2u) ? (float4(cp[1]) * cs) : float4(0.0f);
        const float4 r1 = (V4 >= 2u) ? (float4(rp[1]) * rs) : float4(0.0f);
        const float4 c2 = (V4 == 4u) ? (float4(cp[2]) * cs) : float4(0.0f);
        const float4 r2 = (V4 == 4u) ? (float4(rp[2]) * rs) : float4(0.0f);
        const float4 c3 = (V4 == 4u) ? (float4(cp[3]) * cs) : float4(0.0f);
        const float4 r3 = (V4 == 4u) ? (float4(rp[3]) * rs) : float4(0.0f);

        for (uint r = r_beg; r < r_end; ++r) {
            for (uint gi = 0u; gi < gqa; ++gi) {
                const uint qh = hk * gqa + gi;
                const device bfloat4 *qp = (const device bfloat4 *)(q_rot + ((size_t)r * (size_t)p.n_heads + (size_t)qh) * (size_t)HD + d0);
                const float4 q0 = float4(qp[0]);
                float acc = dot(q0, c0) + dot(abs(q0), r0);
                float q2_sum = dot(q0, q0);
                if (V4 >= 2u) {
                    const float4 q1 = float4(qp[1]);
                    acc += dot(q1, c1) + dot(abs(q1), r1);
                    q2_sum += dot(q1, q1);
                }
                if (V4 == 4u) {
                    const float4 q2 = float4(qp[2]);
                    const float4 q3 = float4(qp[3]);
                    acc += dot(q2, c2) + dot(abs(q2), r2) + dot(q3, c3) + dot(abs(q3), r3);
                    q2_sum += dot(q2, q2) + dot(q3, q3);
                }
                const float inv_qn = rsqrt(max(simd_sum(q2_sum), float(HD)));
                best_score = max(best_score, simd_sum(acc) * inv_qn);
            }
        }
    }
    if (lane == 0u) scores[(size_t)s * (size_t)p.n_eval + (size_t)ci] = best_score;
}

// Cooperative TG burst load + block-level online softmax for N_TOKS (4 for QSA sub-block, 16 for full block).
template <uint HD, uint N_TOKS, uint V4, uint STRIDE16>
static inline void dmlx_kv_paged_sdpa_hq8_tg_step(
    const device char *k_blk,
    const device char *v_blk,
    const device half *block_scales,
    size_t sc_blk_base,
    uint sub_t0,
    uint hk,
    uint n_kv_heads,
    uint has_v,
    uint tid,
    uint nt,
    uint lane,
    float4 q0,
    float4 q1,
    threadgroup uint4 (*ks_tg)[STRIDE16],
    threadgroup uint4 (*vs_tg)[STRIDE16],
    threadgroup half *ksc_tg,
    threadgroup half *vsc_tg,
    thread float &m_i,
    thread float &l_i,
    thread float4 &o0,
    thread float4 &o1
) {
    constexpr uint PLANE_U4 = N_TOKS * STRIDE16;
    const uint total_u4 = (has_v != 0u) ? (2u * PLANE_U4) : PLANE_U4;
    for (uint idx = tid; idx < total_u4; idx += nt) {
        const bool is_v = (idx >= PLANE_U4);
        const uint loc = is_v ? (idx - PLANE_U4) : idx;
        const uint j = loc / STRIDE16;
        const uint c16 = loc % STRIDE16;
        const size_t tok_off = ((size_t)(sub_t0 + j) * (size_t)n_kv_heads + (size_t)hk) * (size_t)HD + (c16 << 4u);
        if (!is_v) {
            ks_tg[j][c16] = *((const device uint4 *)(k_blk + tok_off));
        } else {
            vs_tg[j][c16] = *((const device uint4 *)(v_blk + tok_off));
        }
    }
    if (tid < N_TOKS) {
        const uint t = sub_t0 + tid;
        const half ks_h = block_scales[sc_blk_base + (size_t)t * (size_t)n_kv_heads + (size_t)hk];
        ksc_tg[tid] = ks_h;
        vsc_tg[tid] = (has_v != 0u)
            ? block_scales[sc_blk_base + (16u + (size_t)t) * (size_t)n_kv_heads + (size_t)hk]
            : ks_h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sc_arr[N_TOKS];
    float bmax = -1e38f;
    #pragma unroll
    for (uint j = 0u; j < N_TOKS; ++j) {
        float dot_p;
        if (V4 == 1u) {
            const uint kw = ((const threadgroup uint *)ks_tg[j])[lane];
            dot_p = dot(q0, float4(as_type<char4>(kw)));
        } else {
            const uint2 kw = ((const threadgroup uint2 *)ks_tg[j])[lane];
            dot_p = dot(q0, float4(as_type<char4>(kw.x))) + dot(q1, float4(as_type<char4>(kw.y)));
        }
        const float sc = simd_sum(dot_p) * float(ksc_tg[j]);
        sc_arr[j] = sc;
        bmax = max(bmax, sc);
    }
    const float m_new = max(m_i, bmax);
    const float alpha = fast::exp2(m_i - m_new);
    o0 *= alpha;
    if (V4 >= 2u) o1 *= alpha;
    l_i *= alpha;
    m_i = m_new;
    #pragma unroll
    for (uint j = 0u; j < N_TOKS; ++j) {
        const float pv = fast::exp2(sc_arr[j] - m_new);
        l_i += pv;
        const float pvs = pv * float(vsc_tg[j]);
        const threadgroup uint4 *v_row = (has_v != 0u) ? vs_tg[j] : ks_tg[j];
        if (V4 == 1u) {
            const uint vw = ((const threadgroup uint *)v_row)[lane];
            o0 = fma(float4(pvs), float4(as_type<char4>(vw)), o0);
        } else {
            const uint2 vw = ((const threadgroup uint2 *)v_row)[lane];
            o0 = fma(float4(pvs), float4(as_type<char4>(vw.x)), o0);
            o1 = fma(float4(pvs), float4(as_type<char4>(vw.y)), o1);
        }
    }
}

// Dynamic Split-K (n_splits in [1..32]) Paged Hadamard-Q8 FlashDecoding SDPA reading
// 16 KiB-aligned chunks with cooperative 8-token burst staging (2-4 KiB TG for HD <= 256).
// Output partial accumulators remain in Hadamard domain until merged once per head.
// Grid: (n_kv_heads, S, n_splits), TG: (32, gqa, 1) when gqa <= 16 (also supports legacy (n_heads, S, n_splits) / (32, 1, 1)).
template <uint HD>
kernel void dmlx_kv_paged_sdpa_split_hq8_tpl(
    const device bfloat *q_rot            [[buffer(0)]],
    const device DmlxKvChunkPtr *chunks   [[buffer(1)]],
    const device uint *slot_table         [[buffer(2)]],
    const device half *block_scales       [[buffer(3)]],
    const device int *top_blocks          [[buffer(4)]],
    const device bfloat *tail_k_rot       [[buffer(5)]],
    const device bfloat *tail_v_rot       [[buffer(6)]],
    const device int *row_parent          [[buffer(7)]],
    device float *part_o                  [[buffer(8)]],
    device float2 *part_ml                [[buffer(9)]],
    constant DmlxKvPagedSdpaParams &p     [[buffer(10)]],
    uint3 tgid                            [[threadgroup_position_in_grid]],
    uint3 tid3                            [[thread_position_in_threadgroup]],
    uint3 tg_dim                          [[threads_per_threadgroup]])
{
    const uint n_splits = min(max(p.n_splits, 1u), 32u);
    const uint s = tgid.y;
    const uint sp = tgid.z;
    if (s >= p.S || sp >= n_splits) return;

    const uint h = tgid.x * tg_dim.y + tid3.y;
    const uint lane = tid3.x;
    const bool head_ok = (h < p.n_heads);
    const uint h_clamped = min(h, p.n_heads - 1u);

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint hk = h_clamped / gqa;
    constexpr uint V4 = HD >> 7u;
    constexpr uint STRIDE16 = HD >> 4u;
    constexpr bool CAN_TG_STAGE = (HD <= 256u);
    const uint d0 = lane * (V4 * 4u);

    threadgroup uint4 ks_tg[CAN_TG_STAGE ? 16u : 1u][CAN_TG_STAGE ? STRIDE16 : 1u];
    threadgroup uint4 vs_tg[CAN_TG_STAGE ? 16u : 1u][CAN_TG_STAGE ? STRIDE16 : 1u];
    threadgroup half ksc_tg[CAN_TG_STAGE ? 16u : 1u];
    threadgroup half vsc_tg[CAN_TG_STAGE ? 16u : 1u];

    const device bfloat4 *qp = (const device bfloat4 *)(q_rot + ((size_t)s * (size_t)p.n_heads + (size_t)h_clamped) * (size_t)HD + d0);
    const float sc_log2 = p.attn_scale * M_LOG2E_F;
    const float4 q0 = float4(qp[0]) * sc_log2;
    const float4 q1 = (V4 >= 2u) ? (float4(qp[1]) * sc_log2) : float4(0.0f);
    const float4 q2 = (V4 == 4u) ? (float4(qp[2]) * sc_log2) : float4(0.0f);
    const float4 q3 = (V4 == 4u) ? (float4(qp[3]) * sc_log2) : float4(0.0f);

    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
    float m_i = -1e38f;
    float l_i = 0.0f;

    const uint total_blks = (p.is_sparse != 0u) ? p.block_topk : p.n_blocks;
    const uint b_start = (sp * total_blks) / n_splits;
    const uint b_end = ((sp + 1u) * total_blks) / n_splits;
    const uint planes = (p.has_v != 0u) ? 2u : 1u;
    const bool use_tg = CAN_TG_STAGE && (tg_dim.y > 1u);
    const uint tid = tid3.y * 32u + lane;
    const uint nt = tg_dim.y * 32u;

    for (uint bi = b_start; bi < b_end; ++bi) {
        uint blk = bi;
        uint sub_t0 = 0u;
        if (p.is_sparse != 0u) {
            const int raw_blk = top_blocks[(size_t)s * (size_t)p.block_topk + (size_t)bi];
            if (raw_blk < 0) continue;
            const uint raw_u = uint(raw_blk);
            if (p.is_sparse == 2u) {
                blk = raw_u >> 2u;
                sub_t0 = (raw_u & 3u) << 2u;
            } else {
                blk = raw_u;
            }
        }
        if (blk >= p.n_blocks) continue;
        const uint phys_slot = slot_table[blk];
        if (phys_slot == 0xFFFFFFFFu) continue;
        const uint chunk_id = phys_slot >> 6u;
        if (chunk_id >= 4096u || chunks[chunk_id].data == nullptr) continue;
        const device uchar *slot_base = chunks[chunk_id].data + (size_t)(phys_slot & 63u) * (size_t)p.slot_bytes;
        const device char *k_blk = (const device char *)slot_base;
        const device char *v_blk = (p.has_v != 0u) ? (const device char *)(slot_base + (size_t)p.v_byte_off) : k_blk;
        const size_t sc_blk_base = (size_t)phys_slot * (size_t)planes * 16u * (size_t)p.n_kv_heads;

        if (use_tg) {
            if (p.is_sparse == 2u) {
                dmlx_kv_paged_sdpa_hq8_tg_step<HD, 4u, V4, CAN_TG_STAGE ? STRIDE16 : 1u>(
                    k_blk, v_blk, block_scales, sc_blk_base, sub_t0, hk, p.n_kv_heads, p.has_v,
                    tid, nt, lane, q0, q1, ks_tg, vs_tg, ksc_tg, vsc_tg, m_i, l_i, o0, o1);
            } else {
                dmlx_kv_paged_sdpa_hq8_tg_step<HD, 16u, V4, CAN_TG_STAGE ? STRIDE16 : 1u>(
                    k_blk, v_blk, block_scales, sc_blk_base, 0u, hk, p.n_kv_heads, p.has_v,
                    tid, nt, lane, q0, q1, ks_tg, vs_tg, ksc_tg, vsc_tg, m_i, l_i, o0, o1);
            }
            if (bi + 1u < b_end) threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            const uint n_toks = (p.is_sparse == 2u) ? 4u : 16u;
            for (uint j = 0u; j < n_toks; ++j) {
                const uint t = sub_t0 + j;
                const size_t tok_off = ((size_t)t * (size_t)p.n_kv_heads + (size_t)hk) * (size_t)HD + d0;
                const float ksc = float(block_scales[sc_blk_base + (size_t)t * (size_t)p.n_kv_heads + (size_t)hk]);
                const device char4 *kp = (const device char4 *)(k_blk + tok_off);
                float dot_p = dot(q0, float4(kp[0]));
                if (V4 >= 2u) dot_p += dot(q1, float4(kp[1]));
                if (V4 == 4u) dot_p += dot(q2, float4(kp[2])) + dot(q3, float4(kp[3]));
                const float sc = simd_sum(dot_p) * ksc;

                const float m_new = max(m_i, sc);
                const float alpha = fast::exp2(m_i - m_new);
                const float pv = fast::exp2(sc - m_new);
                l_i = l_i * alpha + pv;
                m_i = m_new;

                const float vsc = (p.has_v != 0u)
                    ? float(block_scales[sc_blk_base + (16u + (size_t)t) * (size_t)p.n_kv_heads + (size_t)hk])
                    : ksc;
                const float pvs = pv * vsc;
                const device char4 *vp = (const device char4 *)(v_blk + tok_off);
                o0 = fma(float4(pvs), float4(vp[0]), o0 * alpha);
                if (V4 >= 2u) o1 = fma(float4(pvs), float4(vp[1]), o1 * alpha);
                if (V4 == 4u) {
                    o2 = fma(float4(pvs), float4(vp[2]), o2 * alpha);
                    o3 = fma(float4(pvs), float4(vp[3]), o3 * alpha);
                }
            }
        }
    }

    if (sp + 1u == n_splits && p.tail_cap > 0u && (p.tail_len + p.S) > 0u) {
        ulong anc_mask = 0ul;
        // `p.is_tree` encodes `1 + tree_row_off` when non-zero so Mode B tree verification
        // can split speculative tree rows across sub-batches without losing `row_parent` indexing.
        const uint tree_row_off = (p.is_tree != 0u) ? (p.is_tree - 1u) : 0u;
        const uint total_rows = tree_row_off + p.S;
        const uint max_s = min(total_rows, 64u);
        if (p.is_tree != 0u) {
            int cur = int(tree_row_off + s);
            for (uint st = 0u; st < 16u && cur >= 0 && uint(cur) < max_s; ++st) {
                anc_mask |= (1ul << uint(cur));
                cur = row_parent[cur];
            }
        }
        const uint total_tail = min(p.tail_len + total_rows, p.tail_cap);
        for (uint ti = 0u; ti < total_tail; ++ti) {
            if (ti >= p.tail_len) {
                const uint r = ti - p.tail_len;
                if (p.is_tree != 0u) {
                    if (r >= 64u || (anc_mask & (1ul << r)) == 0ul) continue;
                } else if (r > s) {
                    continue;
                }
            }
            const size_t t_off = ((size_t)ti * (size_t)p.n_kv_heads + (size_t)hk) * (size_t)HD + d0;
            const device bfloat4 *kp = (const device bfloat4 *)(tail_k_rot + t_off);
            float dot_p = dot(q0, float4(kp[0]));
            if (V4 >= 2u) dot_p += dot(q1, float4(kp[1]));
            if (V4 == 4u) dot_p += dot(q2, float4(kp[2])) + dot(q3, float4(kp[3]));
            const float sc = simd_sum(dot_p);

            const float m_new = max(m_i, sc);
            const float alpha = fast::exp2(m_i - m_new);
            const float pv = fast::exp2(sc - m_new);
            l_i = l_i * alpha + pv;
            m_i = m_new;

            const device bfloat4 *vp = (const device bfloat4 *)(((p.has_v != 0u) ? tail_v_rot : tail_k_rot) + t_off);
            o0 = fma(float4(pv), float4(vp[0]), o0 * alpha);
            if (V4 >= 2u) o1 = fma(float4(pv), float4(vp[1]), o1 * alpha);
            if (V4 == 4u) {
                o2 = fma(float4(pv), float4(vp[2]), o2 * alpha);
                o3 = fma(float4(pv), float4(vp[3]), o3 * alpha);
            }
        }
    }

    if (!head_ok) return;
    const size_t part_slot = ((size_t)s * (size_t)p.n_heads + (size_t)h) * (size_t)n_splits + (size_t)sp;
    if (lane == 0u) part_ml[part_slot] = float2(m_i, l_i);
    device float4 *po4 = (device float4 *)(part_o + part_slot * (size_t)HD + d0);
    po4[0] = o0;
    if (V4 >= 2u) po4[1] = o1;
    if (V4 == 4u) {
        po4[2] = o2;
        po4[3] = o3;
    }
}

// Merge dynamic `n_splits` (1..32) Split-K Hadamard-domain partial outputs (with optional per-head sink logit) and apply ONE inverse FWHT per head.
template <uint HD>
static inline void dmlx_kv_paged_sdpa_merge_wht_impl(
    const device float *part_o,
    const device float2 *part_ml,
    uint n_heads,
    uint n_splits_in,
    uint h,
    uint s,
    uint tid,
    threadgroup float *wbuf,
    float sink_logit = -1e38f)
{
    const uint ns = min(max(n_splits_in, 1u), 32u);
    const size_t base_slot = ((size_t)s * (size_t)n_heads + (size_t)h) * (size_t)ns;
    const bool has_sink = (sink_logit > -1e20f);
    const float sink_log2 = has_sink ? (sink_logit * M_LOG2E_F) : -1e38f;
    float m_max = sink_log2;
    for (uint sp = 0u; sp < ns; ++sp) {
        const float2 ml = part_ml[base_slot + sp];
        if (ml.y > 0.0f) m_max = max(m_max, ml.x);
    }
    float w[32];
    float l_sum = has_sink ? fast::exp2(sink_log2 - m_max) : 0.0f;
    for (uint sp = 0u; sp < ns; ++sp) {
        const float2 ml = part_ml[base_slot + sp];
        const float wi = (ml.y > 0.0f) ? fast::exp2(ml.x - m_max) : 0.0f;
        w[sp] = wi;
        l_sum += ml.y * wi;
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint sp = 0u; sp < ns; ++sp) {
        const size_t po_off = (base_slot + sp) * (size_t)HD;
        acc0 += w[sp] * part_o[po_off + tid];
        if (HD == 512u) acc1 += w[sp] * part_o[po_off + tid + 256u];
    }
    wbuf[tid] = acc0 * inv_l;
    if (HD == 512u) wbuf[tid + 256u] = acc1 * inv_l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dmlx_kv_wht_dispatch(HD, wbuf, tid);
}

// Grid: (n_heads, S, 1), TG: (HD == 512 ? 256 : HD, 1, 1).
template <uint HD, typename OutT = bfloat>
kernel void dmlx_kv_paged_sdpa_merge_hq8_tpl(
    const device float *part_o            [[buffer(0)]],
    const device float2 *part_ml          [[buffer(1)]],
    device OutT *out                      [[buffer(2)]],
    constant uint &n_heads                [[buffer(3)]],
    constant uint &S                      [[buffer(4)]],
    constant uint &n_splits               [[buffer(5)]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint2 tgid                            [[threadgroup_position_in_grid]])
{
    const uint h = tgid.x;
    const uint s = tgid.y;
    if (h >= n_heads || s >= S) return;

    threadgroup float wbuf[HD];
    dmlx_kv_paged_sdpa_merge_wht_impl<HD>(part_o, part_ml, n_heads, n_splits, h, s, tid, wbuf);

    const size_t out_off = ((size_t)s * (size_t)n_heads + (size_t)h) * (size_t)HD;
    out[out_off + tid] = OutT(wbuf[tid]);
    if (HD == 512u) out[out_off + tid + 256u] = OutT(wbuf[tid + 256u]);
}

// Per-head softmax sink variant (used by DeepSeek-V4 MLA) merging `sinks[h]` into denominator.
// Grid: (n_heads, S, 1), TG: (HD == 512 ? 256 : HD, 1, 1).
template <uint HD>
kernel void dmlx_kv_paged_sdpa_merge_sink_hq8_tpl(
    const device float *part_o            [[buffer(0)]],
    const device float2 *part_ml          [[buffer(1)]],
    device bfloat *out_bf16               [[buffer(2)]],
    const device float *sinks             [[buffer(3)]],
    constant uint &n_heads                [[buffer(4)]],
    constant uint &S                      [[buffer(5)]],
    constant uint &n_splits               [[buffer(6)]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint2 tgid                            [[threadgroup_position_in_grid]])
{
    const uint h = tgid.x;
    const uint s = tgid.y;
    if (h >= n_heads || s >= S) return;

    threadgroup float wbuf[HD];
    dmlx_kv_paged_sdpa_merge_wht_impl<HD>(part_o, part_ml, n_heads, n_splits, h, s, tid, wbuf, sinks[h]);

    const size_t out_off = ((size_t)s * (size_t)n_heads + (size_t)h) * (size_t)HD;
    out_bf16[out_off + tid] = bfloat(wbuf[tid]);
    if (HD == 512u) out_bf16[out_off + tid + 256u] = bfloat(wbuf[tid + 256u]);
}

// Gated output variant (half or bfloat): applies BF16-rounded sigmoid(gate_buf[...]) * bfloat(wbuf).
// Grid: (n_heads, S, 1), TG: (HD == 512 ? 256 : HD, 1, 1).
template <uint HD, typename OutT>
kernel void dmlx_kv_paged_sdpa_merge_gated_hq8_tpl(
    const device float *part_o            [[buffer(0)]],
    const device float2 *part_ml          [[buffer(1)]],
    device OutT *out                      [[buffer(2)]],
    const device bfloat *gate_buf         [[buffer(3)]],
    constant uint *params                 [[buffer(4)]], // [n_heads, S, gate_row_stride, gate_head_stride, gate_head_off, n_splits]
    uint tid                              [[thread_index_in_threadgroup]],
    uint2 tgid                            [[threadgroup_position_in_grid]])
{
    const uint n_heads = params[0], S = params[1];
    const uint h = tgid.x, s = tgid.y;
    if (h >= n_heads || s >= S) return;

    threadgroup float wbuf[HD];
    dmlx_kv_paged_sdpa_merge_wht_impl<HD>(part_o, part_ml, n_heads, params[5], h, s, tid, wbuf);

    const size_t out_off = ((size_t)s * (size_t)n_heads + (size_t)h) * (size_t)HD;
    const size_t g_off = (size_t)s * (size_t)params[2] + (size_t)h * (size_t)params[3] + (size_t)params[4];
    const float av0 = float(bfloat(wbuf[tid]));
    const float gs0 = float(bfloat(1.0f / (1.0f + exp(-float(gate_buf[g_off + tid])))));
    out[out_off + tid] = OutT(bfloat(av0 * gs0));
    if (HD == 512u) {
        const float av1 = float(bfloat(wbuf[tid + 256u]));
        const float gs1 = float(bfloat(1.0f / (1.0f + exp(-float(gate_buf[g_off + tid + 256u])))));
        out[out_off + tid + 256u] = OutT(bfloat(av1 * gs1));
    }
}

// Copy `count` token-major rows [count, n_kv_heads, HD] bf16 between tail/stage buffers.
// Grid: (n_kv_heads, count, 1), TG: (min(HD, 256), 1, 1).
kernel void dmlx_kv_paged_tail_copy(
    const device bfloat *src_k       [[buffer(0)]],
    const device bfloat *src_v       [[buffer(1)]],
    device bfloat *dst_k             [[buffer(2)]],
    device bfloat *dst_v             [[buffer(3)]],
    constant uint *params            [[buffer(4)]], // [count, src_row0, dst_row0, n_kv_heads, head_dim, has_v]
    uint tid                         [[thread_index_in_threadgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]])
{
    const uint count = params[0], src_row0 = params[1], dst_row0 = params[2];
    const uint n_kv_heads = params[3], HD = params[4], has_v = params[5];
    const uint hk = tgid.x, i = tgid.y;
    if (hk >= n_kv_heads || i >= count) return;
    const size_t s_off = ((size_t)(src_row0 + i) * (size_t)n_kv_heads + (size_t)hk) * (size_t)HD;
    const size_t d_off = ((size_t)(dst_row0 + i) * (size_t)n_kv_heads + (size_t)hk) * (size_t)HD;
    for (uint d = tid; d < HD; d += 256u) {
        dst_k[d_off + d] = src_k[s_off + d];
        if (has_v != 0u) dst_v[d_off + d] = src_v[s_off + d];
    }
}

// Gather `acc_len` accepted tree rows from token-major [src_base + acc_path[i]] to [dst_row0 + i].
// Grid: (n_kv_heads, acc_len, 1), TG: (min(HD, 256), 1, 1).
kernel void dmlx_kv_paged_tail_gather(
    const device bfloat *src_k       [[buffer(0)]],
    const device bfloat *src_v       [[buffer(1)]],
    device bfloat *dst_k             [[buffer(2)]],
    device bfloat *dst_v             [[buffer(3)]],
    const device int *acc_path       [[buffer(4)]],
    constant uint *params            [[buffer(5)]], // [acc_len, src_base, dst_row0, n_kv_heads, head_dim, has_v]
    uint tid                         [[thread_index_in_threadgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]])
{
    const uint acc_len = params[0], src_base = params[1], dst_row0 = params[2];
    const uint n_kv_heads = params[3], HD = params[4], has_v = params[5];
    const uint hk = tgid.x, i = tgid.y;
    if (hk >= n_kv_heads || i >= acc_len) return;
    const int r = acc_path[i];
    if (r < 0) return;
    const size_t s_off = ((size_t)(src_base + uint(r)) * (size_t)n_kv_heads + (size_t)hk) * (size_t)HD;
    const size_t d_off = ((size_t)(dst_row0 + i) * (size_t)n_kv_heads + (size_t)hk) * (size_t)HD;
    for (uint d = tid; d < HD; d += 256u) {
        dst_k[d_off + d] = src_k[s_off + d];
        if (has_v != 0u) dst_v[d_off + d] = src_v[s_off + d];
    }
}

// Promote `tail_len` (< 16) head-major BF16 slab rows [n_kv_heads, kv_cap, HD]
// into token-major PagedKvLayer tail buffers (spatial [0..tail_len) + WHT-rotated [rot_row0..)).
// Grid: (n_kv_heads, tail_len, 1), TG: (HD == 512 ? 256 : HD, 1, 1).
template <uint HD>
kernel void dmlx_kv_paged_promote_tail_tpl(
    const device bfloat *k_slab      [[buffer(0)]],
    const device bfloat *v_slab      [[buffer(1)]],
    device bfloat *tail_k            [[buffer(2)]],
    device bfloat *tail_v            [[buffer(3)]],
    constant uint *params            [[buffer(4)]], // [start_tok, tail_len, kv_cap, rot_row0, n_kv_heads]
    uint tid                         [[thread_index_in_threadgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]])
{
    const uint start_tok = params[0], tail_len = params[1], kv_cap = params[2];
    const uint rot_row0 = params[3], n_kv_heads = params[4];
    const uint hk = tgid.x, i = tgid.y;
    if (hk >= n_kv_heads || i >= tail_len) return;
    const size_t s_off = ((size_t)hk * (size_t)kv_cap + (size_t)(start_tok + i)) * (size_t)HD;
    const size_t d_sp  = ((size_t)i * (size_t)n_kv_heads + (size_t)hk) * (size_t)HD;
    const size_t d_rot = ((size_t)(rot_row0 + i) * (size_t)n_kv_heads + (size_t)hk) * (size_t)HD;

    threadgroup float wbuf[HD];
    const bfloat k0 = k_slab[s_off + tid];
    tail_k[d_sp + tid] = k0;
    wbuf[tid] = float(k0);
    if (HD == 512u) {
        const bfloat k1 = k_slab[s_off + tid + 256u];
        tail_k[d_sp + tid + 256u] = k1;
        wbuf[tid + 256u] = float(k1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dmlx_kv_wht_dispatch(HD, wbuf, tid);
    tail_k[d_rot + tid] = bfloat(wbuf[tid]);
    if (HD == 512u) tail_k[d_rot + tid + 256u] = bfloat(wbuf[tid + 256u]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bfloat v0 = v_slab[s_off + tid];
    tail_v[d_sp + tid] = v0;
    wbuf[tid] = float(v0);
    if (HD == 512u) {
        const bfloat v1 = v_slab[s_off + tid + 256u];
        tail_v[d_sp + tid + 256u] = v1;
        wbuf[tid + 256u] = float(v1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dmlx_kv_wht_dispatch(HD, wbuf, tid);
    tail_v[d_rot + tid] = bfloat(wbuf[tid]);
    if (HD == 512u) tail_v[d_rot + tid + 256u] = bfloat(wbuf[tid + 256u]);
}

// Generic 4-pass MSB radix Top-K selector for Hadamard DC-Box / Super-Box scores.
// Grid: (1, S, 1), TG: (256, 1, 1).
kernel void dmlx_kv_topk_blocks(
    const device float *scores       [[buffer(0)]],
    device int *top_idx              [[buffer(1)]],
    constant uint &n_eval            [[buffer(2)]],
    constant uint &k_out             [[buffer(3)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]])
{
    threadgroup DmlxRadixTopkScratch sc;
    dmlx_radix_topk_blocks_impl(scores, top_idx, n_eval, k_out, tid, tgid.y, sc);
}

// Expand Top-M Super-Box indices per row `s` into child physical block IDs [s, 0..m_sup*64).
// Grid: ((m_sup * 64 + 255) / 256, S, 1), TG: (256, 1, 1).
kernel void dmlx_kv_expand_super_cands(
    const device int *top_supers     [[buffer(0)]],
    device uint *cand_blocks         [[buffer(1)]],
    constant uint *params            [[buffer(2)]], // [m_sup, n_blocks, n_supers, S]
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint m_sup = params[0], n_blocks = params[1], n_supers = params[2], S = params[3];
    const uint n_cand = m_sup * 64u;
    const uint ci = gid.x, s = gid.y;
    if (ci >= n_cand || s >= S) return;
    const int raw_sup = top_supers[(size_t)s * (size_t)m_sup + (size_t)(ci >> 6u)];
    const size_t out_idx = (size_t)s * (size_t)n_cand + (size_t)ci;
    if (raw_sup < 0 || uint(raw_sup) >= n_supers) {
        cand_blocks[out_idx] = 0xFFFFFFFFu;
        return;
    }
    const uint blk = uint(raw_sup) * 64u + (ci & 63u);
    cand_blocks[out_idx] = (blk < n_blocks) ? blk : 0xFFFFFFFFu;
}

// Remap local candidate indices in `top_idx[S, k_out]` back to global block IDs via `cand_blocks[S, n_cand]`.
// Grid: (1, S, 1), TG: (256, 1, 1).
kernel void dmlx_kv_remap_cand_blocks(
    const device uint *cand_blocks   [[buffer(0)]],
    device int *top_idx              [[buffer(1)]],
    constant uint *params            [[buffer(2)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]])
{
    const uint s = tgid.y;
    const uint k_out = params[0], S = params[1], n_cand = params[2];
    if (s >= S) return;
    const size_t base = (size_t)s * (size_t)k_out;
    const size_t cbase = (size_t)s * (size_t)n_cand;
    for (uint i = tid; i < k_out; i += 256u) {
        const int loc = top_idx[base + i];
        top_idx[base + i] = (loc >= 0 && uint(loc) < n_cand) ? int(cand_blocks[cbase + uint(loc)]) : -1;
    }
}

struct DmlxKvPagedPrefillMmaSplitParams {
    uint S;
    uint n_heads;
    uint n_kv_heads;
    uint gqa_ratio;
    uint n_blocks;
    uint n_iter_blocks;
    uint is_sparse;
    uint slot_bytes;
    uint v_byte_off;
    uint has_v;
    uint tail_len;
    uint tail_cap;
    uint q_blocks_per_tg;
    float scale_log2;
    uint sparse_q_rows;
    uint n_splits;
    uint is_tree;
};

// Shared tiled Paged Hadamard-Q8 MMA tile loop for both 1-split prefill and Split-K
// short-increment prefill / tree-masked speculative verify (BQ=8, BK=16).
// Streams Q from L1 (0 q_reg regs) and uses SD=4 (DF=16) for Split-K HD=512 to stay
// below Apple M4's register-occupancy cliff.
template <uint HD, bool SPLIT_K>
static inline void dmlx_kv_paged_prefill_mma_core(
    const device bfloat *q_rot,
    const device DmlxKvChunkPtr *chunks,
    const device uint *slot_table,
    const device half *block_scales,
    const device int *top_blocks,
    const device bfloat *tail_k_rot,
    const device bfloat *tail_v_rot,
    const device int *row_parent,
    uint S, uint n_heads, uint n_kv_heads, uint gqa_ratio,
    uint n_blocks, uint n_iter_blocks, uint is_sparse,
    uint slot_bytes, uint v_byte_off, uint has_v,
    uint tail_len, uint tail_cap, uint q_blocks_per_tg,
    float scale_log2, uint sparse_q_rows, uint n_splits, uint is_tree,
    uint tid, uint sg, uint lane, uint3 tgid,
    threadgroup bfloat *ks,
    threadgroup bfloat *vs,
    threadgroup float2 (*s_red)[(HD == 512u) ? (SPLIT_K ? 4u : 2u) : 1u][2][32],
    thread simdgroup_matrix<float, 8, 8> of[(HD == 512u) ? (SPLIT_K ? 16u : 32u) : (HD / 8u)],
    thread float &m,
    thread float &l,
    thread bool &row_ok,
    thread uint &row,
    thread uint &h,
    thread uint &d_off,
    thread uint &fn,
    thread uint &local_h,
    thread uint &sg_half
) {
    constexpr uint SD = (HD == 512u) ? (SPLIT_K ? 4u : 2u) : 1u;
    constexpr bool SPLIT_D = (SD > 1u);
    constexpr uint BQ = 8u;
    constexpr uint BK = 16u;
    constexpr uint D_SLICE = HD / SD;
    constexpr uint DF = D_SLICE >> 3u;
    constexpr uint KT = BK / 8u;
    constexpr uint LDK = HD + 8u;
    constexpr uint V4_PER_ROW = HD >> 2u;
    constexpr uint TOTAL_V4 = BK * V4_PER_ROW;
    constexpr uint MAX_H_TG = 8u / SD;

    const uint heads_per_tg = min(gqa_ratio, MAX_H_TG);
    const uint head_groups = (gqa_ratio + MAX_H_TG - 1u) / MAX_H_TG;
    const uint q_blocks = SPLIT_D ? 1u : max(q_blocks_per_tg, 1u);
    const uint nt = heads_per_tg * (SPLIT_D ? (SD * 32u) : (q_blocks * 32u));

    const uint hk = tgid.x / head_groups;
    const uint grp = tgid.x % head_groups;
    const uint row0_tg = tgid.y * q_blocks * BQ;
    const uint sp = SPLIT_K ? tgid.z : 0u;
    row_ok = false;
    row = 0u;
    h = 0u;
    d_off = 0u;
    fn = dmlx_mma_fn(lane);
    local_h = SPLIT_D ? (sg / SD) : (sg % heads_per_tg);
    sg_half = SPLIT_D ? (sg % SD) : 0u;
    m = -1e38f;
    l = 0.0f;
    if (row0_tg >= S || hk >= n_kv_heads || (SPLIT_K && sp >= n_splits)) return;

    const uint q_blk = SPLIT_D ? 0u : (sg / heads_per_tg);
    const uint row0 = row0_tg + q_blk * BQ;
    d_off = sg_half * D_SLICE;
    h = hk * gqa_ratio + grp * heads_per_tg + local_h;
    const bool head_ok = (h < (hk + 1u) * gqa_ratio) && (h < n_heads);
    const uint h_clamped = min(h, n_heads - 1u);

    const uint fm = dmlx_mma_fm(lane);
    row = row0 + fm;
    row_ok = (row < S) && head_ok;
    const uint r_clamped = min(row, S - 1u);
    const bool full_q_block = (row0 + BQ <= S) && head_ok;
    const uint q_row_stride = n_heads * HD;
    const device bfloat *q_mat_base = q_rot + ((ulong)row0 * (ulong)n_heads + (ulong)h_clamped) * (ulong)HD + d_off;
    const device bfloat *qrow = q_rot + ((ulong)r_clamped * (ulong)n_heads + (ulong)h_clamped) * (ulong)HD + d_off + fn;
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < DF; ++d) {
        of[d] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    ulong anc_mask = 0ul;
    const uint tree_row_off = (SPLIT_K && is_tree != 0u) ? (is_tree - 1u) : 0u;
    if (SPLIT_K && is_tree != 0u && row_ok) {
        const uint max_s = min(tree_row_off + S, 64u);
        int cur = int(tree_row_off + row);
        for (uint st = 0u; st < 16u && cur >= 0 && uint(cur) < max_s; ++st) {
            anc_mask |= (1ul << uint(cur));
            cur = row_parent[cur];
        }
    }

    const uint last_row = min(row0_tg + q_blocks * BQ, S) - 1u;
    const uint tail_rows = (SPLIT_K && is_tree != 0u) ? (tree_row_off + S) : (last_row + 1u);
    const uint tail_end = (tail_cap > 0u) ? min(tail_len + tail_rows, tail_cap) : 0u;
    const uint n_tail_tiles = (tail_end + BK - 1u) / BK;
    const uint total_tiles = n_iter_blocks + n_tail_tiles;
    const uint tiles_per_split = SPLIT_K ? ((total_tiles + n_splits - 1u) / n_splits) : total_tiles;
    const uint tile_beg = SPLIT_K ? (sp * tiles_per_split) : 0u;
    const uint tile_end = SPLIT_K ? min(total_tiles, tile_beg + tiles_per_split) : total_tiles;
    const uint planes = (has_v != 0u) ? 2u : 1u;
    const bool separate_v = (!SPLIT_D && has_v != 0u);
    const threadgroup bfloat *v_stage = separate_v ? vs : ks;

    for (uint tile_idx = tile_beg; tile_idx < tile_end; ++tile_idx) {
        const bool is_tail = (tile_idx >= n_iter_blocks);
        const device char *v_blk_ptr = nullptr;
        size_t sc_blk_base = 0u;
        uint ti0 = 0u;

        if (!is_tail) {
            uint blk = tile_idx;
            if (is_sparse != 0u) {
                const size_t tb_base = (sparse_q_rows > 0u)
                    ? ((size_t)(row0_tg / sparse_q_rows) * (size_t)n_iter_blocks)
                    : 0u;
                const int raw_blk = top_blocks[tb_base + (size_t)tile_idx];
                if (raw_blk < 0) continue;
                blk = uint(raw_blk);
            }
            if (blk >= n_blocks) continue;
            const uint phys_slot = slot_table[blk];
            if (phys_slot == 0xFFFFFFFFu) continue;
            const uint chunk_id = phys_slot >> 6u;
            if (chunk_id >= 4096u || chunks[chunk_id].data == nullptr) continue;
            const device uchar *slot_base = chunks[chunk_id].data + (size_t)(phys_slot & 63u) * (size_t)slot_bytes;
            const device char *k_blk = (const device char *)slot_base;
            v_blk_ptr = (has_v != 0u) ? (const device char *)(slot_base + (size_t)v_byte_off) : k_blk;
            sc_blk_base = (size_t)phys_slot * (size_t)planes * 16u * (size_t)n_kv_heads;

            for (uint i = tid; i < TOTAL_V4; i += nt) {
                const uint r = i / V4_PER_ROW;
                const uint c4 = (i % V4_PER_ROW) * 4u;
                const size_t tok_off = ((size_t)r * (size_t)n_kv_heads + (size_t)hk) * (size_t)HD + c4;
                const float ksc = float(block_scales[sc_blk_base + (size_t)r * (size_t)n_kv_heads + (size_t)hk]);
                const char4 kq = *((const device char4 *)(k_blk + tok_off));
                *((threadgroup bfloat4 *)(ks + r * LDK + c4)) = bfloat4(float4(kq) * ksc);
                if (separate_v) {
                    const float vsc = float(block_scales[sc_blk_base + (16u + (size_t)r) * (size_t)n_kv_heads + (size_t)hk]);
                    const char4 vq = *((const device char4 *)(v_blk_ptr + tok_off));
                    *((threadgroup bfloat4 *)(vs + r * LDK + c4)) = bfloat4(float4(vq) * vsc);
                }
            }
        } else {
            ti0 = (tile_idx - n_iter_blocks) * BK;
            for (uint i = tid; i < TOTAL_V4; i += nt) {
                const uint r = i / V4_PER_ROW;
                const uint c4 = (i % V4_PER_ROW) * 4u;
                const uint ti = ti0 + r;
                const size_t t_off = ((size_t)ti * (size_t)n_kv_heads + (size_t)hk) * (size_t)HD + c4;
                *((threadgroup bfloat4 *)(ks + r * LDK + c4)) = (ti < tail_end)
                    ? *((const device bfloat4 *)(tail_k_rot + t_off))
                    : bfloat4(bfloat(0.0f));
                if (separate_v) {
                    *((threadgroup bfloat4 *)(vs + r * LDK + c4)) = (ti < tail_end)
                        ? *((const device bfloat4 *)(tail_v_rot + t_off))
                        : bfloat4(bfloat(0.0f));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> sf[KT];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) sf[t] = simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < DF; ++d) {
            simdgroup_matrix<bfloat, 8, 8> mq;
            if (full_q_block) {
                simdgroup_load(mq, q_mat_base + d * 8u, q_row_stride);
            } else {
                const bfloat2 q2 = row_ok ? *((const device bfloat2 *)(qrow + d * 8u)) : bfloat2(bfloat(0.0f));
                mq.thread_elements()[0] = q2.x;
                mq.thread_elements()[1] = q2.y;
            }
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < KT; ++t) {
                simdgroup_matrix<bfloat, 8, 8> mk;
                simdgroup_load(mk, ks + t * 8u * LDK + d_off + d * 8u, LDK, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(sf[t], mq, mk, sf[t]);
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
            float2 sum_t = float2(sf[t].thread_elements()[0], sf[t].thread_elements()[1]);
            if (SD == 2u) {
                sum_t = s_red[local_h][0][t][lane] + s_red[local_h][1][t][lane];
            } else if (SD == 4u) {
                sum_t = s_red[local_h][0][t][lane] + s_red[local_h][1][t][lane]
                      + s_red[local_h][2][t][lane] + s_red[local_h][3][t][lane];
            }
            const float raw_s[2] = { sum_t.x, sum_t.y };
            #pragma clang loop unroll(full)
            for (uint e = 0u; e < 2u; ++e) {
                bool ok = row_ok;
                if (is_tail) {
                    const uint kp = ti0 + t * 8u + fn + e;
                    if (kp >= tail_end) {
                        ok = false;
                    } else if (kp >= tail_len) {
                        const uint r = kp - tail_len;
                        if (SPLIT_K && is_tree != 0u) {
                            ok = ok && (r < 64u) && ((anc_mask & (1ul << r)) != 0ul);
                        } else {
                            ok = ok && (r <= row);
                        }
                    }
                }
                const float s = ok ? (raw_s[e] * scale_log2) : -INFINITY;
                sf[t].thread_elements()[e] = s;
                tmax = max(tmax, s);
            }
        }
        simdgroup_matrix<bfloat, 8, 8> pb[KT];
        dmlx_mma_online_softmax_rescale_8x8<KT, DF>(sf, tmax, m, l, pb, of);

        if (SPLIT_D && has_v != 0u) {
            for (uint i = tid; i < TOTAL_V4; i += nt) {
                const uint r = i / V4_PER_ROW;
                const uint c4 = (i % V4_PER_ROW) * 4u;
                if (!is_tail) {
                    const size_t tok_off = ((size_t)r * (size_t)n_kv_heads + (size_t)hk) * (size_t)HD + c4;
                    const float vsc = float(block_scales[sc_blk_base + (16u + (size_t)r) * (size_t)n_kv_heads + (size_t)hk]);
                    const char4 vq = *((const device char4 *)(v_blk_ptr + tok_off));
                    *((threadgroup bfloat4 *)(ks + r * LDK + c4)) = bfloat4(float4(vq) * vsc);
                } else {
                    const uint ti = ti0 + r;
                    const size_t t_off = ((size_t)ti * (size_t)n_kv_heads + (size_t)hk) * (size_t)HD + c4;
                    *((threadgroup bfloat4 *)(ks + r * LDK + c4)) = (ti < tail_end)
                        ? *((const device bfloat4 *)(tail_v_rot + t_off))
                        : bfloat4(bfloat(0.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        dmlx_mma_pv_8x8<KT, DF, LDK>(pb, v_stage + d_off, of);
        if (tile_idx + 1u < tile_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Tiled Paged Hadamard-Q8 Causal FlashAttention MMA (BQ=8, BK=16 = PagedKvStore block).
// Dequantizes 16-token HQ8 blocks directly into ks/vs TG tiles, runs BF16 MMA for both
// Q@K^T and P@V in the Hadamard domain, then applies an in-register + 2-shuffle inverse
// FWHT directly on `of[DF]` with zero Split-K DRAM traffic and zero extra merge dispatch.
template <uint HD, typename OutT, bool HAS_GATE>
kernel void dmlx_kv_paged_prefill_mma_tpl(
    const device bfloat *q_rot            [[buffer(0)]],
    const device DmlxKvChunkPtr *chunks   [[buffer(1)]],
    const device uint *slot_table         [[buffer(2)]],
    const device half *block_scales       [[buffer(3)]],
    const device int *top_blocks          [[buffer(4)]],
    const device bfloat *tail_k_rot       [[buffer(5)]],
    const device bfloat *tail_v_rot       [[buffer(6)]],
    const device bfloat *gate_in          [[buffer(7)]],
    device OutT *out                      [[buffer(8)]],
    constant DmlxKvPagedPrefillMmaParams &p [[buffer(9)]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]],
    uint2 tgid                            [[threadgroup_position_in_grid]])
{
    constexpr uint SD = (HD == 512u) ? 2u : 1u;
    constexpr bool SPLIT_D = (SD > 1u);
    constexpr uint BK = 16u;
    constexpr uint DF = (HD / SD) >> 3u;
    constexpr uint LDK = HD + 8u;
    constexpr float INV_SQRT_HD = (HD == 128u) ? 0.08838834764831845f
                                : ((HD == 256u) ? 0.0625f : 0.04419417382415922f);

    threadgroup bfloat ks[BK * LDK];
    threadgroup bfloat vs[SPLIT_D ? 1u : (BK * LDK)];
    threadgroup float2 s_red[SPLIT_D ? 4u : 1u][SD][2][32];

    simdgroup_matrix<float, 8, 8> of[DF];
    float m, l;
    bool row_ok;
    uint row, h, d_off, fn, local_h, sg_half;
    dmlx_kv_paged_prefill_mma_core<HD, false>(
        q_rot, chunks, slot_table, block_scales, top_blocks, tail_k_rot, tail_v_rot, nullptr,
        p.S, p.n_heads, p.n_kv_heads, p.gqa_ratio, p.n_blocks, p.n_iter_blocks, p.is_sparse,
        p.slot_bytes, p.v_byte_off, p.has_v, p.tail_len, p.tail_cap, p.q_blocks_per_tg,
        p.scale_log2, p.sparse_q_rows, 1u, 0u,
        tid, sg, lane, uint3(tgid.x, tgid.y, 0u),
        ks, vs, s_red, of, m, l, row_ok, row, h, d_off, fn, local_h, sg_half);

    // In-place inverse FWHT across all 32 lanes (stride=1 in-thread, stride=2/4 via
    // simd_shuffle_xor(1/8), strides 8..HD/2 in-register across `of[0..DF-1]`).
    const float inv = (l > 0.0f) ? (INV_SQRT_HD / l) : 0.0f;
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < DF; ++d) {
        const float a = of[d].thread_elements()[0] * inv;
        const float b = of[d].thread_elements()[1] * inv;
        of[d].thread_elements()[0] = a + b;
        of[d].thread_elements()[1] = a - b;
    }
    const bool hi2 = ((lane & 1u) != 0u);
    const bool hi4 = ((lane & 8u) != 0u);
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < DF; ++d) {
        float x0 = of[d].thread_elements()[0];
        float x1 = of[d].thread_elements()[1];
        const float p0 = simd_shuffle_xor(x0, 1);
        const float p1 = simd_shuffle_xor(x1, 1);
        x0 = hi2 ? (p0 - x0) : (x0 + p0);
        x1 = hi2 ? (p1 - x1) : (x1 + p1);
        const float q0 = simd_shuffle_xor(x0, 8);
        const float q1 = simd_shuffle_xor(x1, 8);
        of[d].thread_elements()[0] = hi4 ? (q0 - x0) : (x0 + q0);
        of[d].thread_elements()[1] = hi4 ? (q1 - x1) : (x1 + q1);
    }
    #pragma clang loop unroll(full)
    for (uint sd = 1u; sd < DF; sd <<= 1u) {
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < DF; ++d) {
            if ((d & sd) == 0u) {
                const uint dp = d | sd;
                const float a0 = of[d].thread_elements()[0], b0 = of[dp].thread_elements()[0];
                of[d].thread_elements()[0] = a0 + b0;
                of[dp].thread_elements()[0] = a0 - b0;
                const float a1 = of[d].thread_elements()[1], b1 = of[dp].thread_elements()[1];
                of[d].thread_elements()[1] = a1 + b1;
                of[dp].thread_elements()[1] = a1 - b1;
            }
        }
    }
    if (SPLIT_D) {
        #pragma clang loop unroll(full)
        for (uint d0 = 0u; d0 < DF; d0 += 2u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            s_red[local_h][sg_half][0][lane] = float2(of[d0].thread_elements()[0], of[d0].thread_elements()[1]);
            s_red[local_h][sg_half][1][lane] = float2(of[d0 + 1u].thread_elements()[0], of[d0 + 1u].thread_elements()[1]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float2 p0 = s_red[local_h][sg_half ^ 1u][0][lane];
            const float2 p1 = s_red[local_h][sg_half ^ 1u][1][lane];
            const float s00 = of[d0].thread_elements()[0], s01 = of[d0].thread_elements()[1];
            const float s10 = of[d0 + 1u].thread_elements()[0], s11 = of[d0 + 1u].thread_elements()[1];
            of[d0].thread_elements()[0] = (sg_half == 0u) ? (s00 + p0.x) : (p0.x - s00);
            of[d0].thread_elements()[1] = (sg_half == 0u) ? (s01 + p0.y) : (p0.y - s01);
            of[d0 + 1u].thread_elements()[0] = (sg_half == 0u) ? (s10 + p1.x) : (p1.x - s10);
            of[d0 + 1u].thread_elements()[1] = (sg_half == 0u) ? (s11 + p1.y) : (p1.y - s11);
        }
    }

    if (row_ok) {
        device OutT *orow = out + ((ulong)row * (ulong)p.n_heads + (ulong)h) * (ulong)HD + d_off + fn;
        if (HAS_GATE) {
            const ulong g_base = (ulong)row * (ulong)p.gate_row_stride
                               + (ulong)h * (ulong)p.gate_head_stride
                               + (ulong)p.gate_head_offset + d_off + fn;
            #pragma clang loop unroll(full)
            for (uint d = 0u; d < DF; ++d) {
                const float a0 = float(bfloat(of[d].thread_elements()[0]));
                const float a1 = float(bfloat(of[d].thread_elements()[1]));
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
                orow[d * 8u + 0u] = OutT(of[d].thread_elements()[0]);
                orow[d * 8u + 1u] = OutT(of[d].thread_elements()[1]);
            }
        }
    }
}

// Split-K Hadamard-Q8 MMA for short-increment long-context prefill (S=4..64) and
// tree-masked speculative verify (L=4..16). Emits Hadamard-domain partials directly
// into `part_o` / `part_ml` for existing `dmlx_kv_paged_sdpa_merge*_hq8_*` kernels.
template <uint HD>
kernel void dmlx_kv_paged_prefill_mma_split_tpl(
    const device bfloat *q_rot                   [[buffer(0)]],
    const device DmlxKvChunkPtr *chunks          [[buffer(1)]],
    const device uint *slot_table                [[buffer(2)]],
    const device half *block_scales              [[buffer(3)]],
    const device int *top_blocks                 [[buffer(4)]],
    const device bfloat *tail_k_rot              [[buffer(5)]],
    const device bfloat *tail_v_rot              [[buffer(6)]],
    const device int *row_parent                 [[buffer(7)]],
    device float *part_o                         [[buffer(8)]],
    device float2 *part_ml                       [[buffer(9)]],
    constant DmlxKvPagedPrefillMmaSplitParams &p [[buffer(10)]],
    uint tid                                     [[thread_index_in_threadgroup]],
    uint sg                                      [[simdgroup_index_in_threadgroup]],
    uint lane                                    [[thread_index_in_simdgroup]],
    uint3 tgid                                   [[threadgroup_position_in_grid]])
{
    constexpr uint SD = (HD == 512u) ? 4u : 1u;
    constexpr bool SPLIT_D = (SD > 1u);
    constexpr uint BK = 16u;
    constexpr uint DF = (HD / SD) >> 3u;
    constexpr uint LDK = HD + 8u;

    threadgroup bfloat ks[BK * LDK];
    threadgroup bfloat vs[SPLIT_D ? 1u : (BK * LDK)];
    threadgroup float2 s_red[SPLIT_D ? 2u : 1u][SD][2][32];

    simdgroup_matrix<float, 8, 8> of[DF];
    float m, l;
    bool row_ok;
    uint row, h, d_off, fn, local_h, sg_half;
    dmlx_kv_paged_prefill_mma_core<HD, true>(
        q_rot, chunks, slot_table, block_scales, top_blocks, tail_k_rot, tail_v_rot, row_parent,
        p.S, p.n_heads, p.n_kv_heads, p.gqa_ratio, p.n_blocks, p.n_iter_blocks, p.is_sparse,
        p.slot_bytes, p.v_byte_off, p.has_v, p.tail_len, p.tail_cap, p.q_blocks_per_tg,
        p.scale_log2, p.sparse_q_rows, p.n_splits, p.is_tree,
        tid, sg, lane, tgid,
        ks, vs, s_red, of, m, l, row_ok, row, h, d_off, fn, local_h, sg_half);

    if (row_ok) {
        const size_t ps = ((size_t)row * (size_t)p.n_heads + (size_t)h) * (size_t)p.n_splits + (size_t)tgid.z;
        if ((!SPLIT_D || sg_half == 0u) && fn == 0u) {
            part_ml[ps] = float2(m, l);
        }
        device float *po = part_o + ps * (size_t)HD + d_off + fn;
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < DF; ++d) {
            po[d * 8u + 0u] = of[d].thread_elements()[0];
            po[d * 8u + 1u] = of[d].thread_elements()[1];
        }
    }
}

#define INST_PAGED_PREFILL_MMA(NAME, HD, OUT_T, HAS_GATE) \
    template [[host_name(#NAME)]] kernel void dmlx_kv_paged_prefill_mma_tpl<HD, OUT_T, HAS_GATE>( \
        const device bfloat*, const device DmlxKvChunkPtr*, const device uint*, const device half*, \
        const device int*, const device bfloat*, const device bfloat*, const device bfloat*, \
        device OUT_T*, constant DmlxKvPagedPrefillMmaParams&, uint, uint, uint, uint2)
#define INST_PAGED_PREFILL_MMA_SPLIT(NAME, HD) \
    template [[host_name(#NAME)]] kernel void dmlx_kv_paged_prefill_mma_split_tpl<HD>( \
        const device bfloat*, const device DmlxKvChunkPtr*, const device uint*, const device half*, \
        const device int*, const device bfloat*, const device bfloat*, const device int*, \
        device float*, device float2*, constant DmlxKvPagedPrefillMmaSplitParams&, uint, uint, uint, uint3)

#if !defined(DMLX_KV_PAGED_HD) || DMLX_KV_PAGED_HD == 128
template [[host_name("dmlx_kv_wht_rows_128")]] kernel void dmlx_kv_wht_rows_tpl<128u>(const device void*, device bfloat*, constant uint&, constant uint&, constant uint&, uint, uint2);
template [[host_name("dmlx_kv_seal_block_hq8_128")]] kernel void dmlx_kv_seal_block_hq8_tpl<128u>(const device void*, const device void*, const device DmlxKvChunkPtr*, const device uint*, device half*, device uchar*, device half2*, constant DmlxKvSealParams&, const device uint*, uint, uint2);
template [[host_name("dmlx_kv_build_super_box_128")]] kernel void dmlx_kv_build_super_box_tpl<128u>(const device uchar*, const device half2*, device uchar*, device half2*, constant DmlxKvSuperBoxParams&, const device uint*, uint, uint2);
template [[host_name("dmlx_kv_dcbox_score_blocks_128")]] kernel void dmlx_kv_dcbox_score_blocks_tpl<128u>(const device bfloat*, const device uchar*, const device half2*, const device uint*, device float*, constant DmlxKvDcScoreParams&, const device uint*, uint, uint2);
template [[host_name("dmlx_kv_paged_sdpa_split_hq8_128")]] kernel void dmlx_kv_paged_sdpa_split_hq8_tpl<128u>(const device bfloat*, const device DmlxKvChunkPtr*, const device uint*, const device half*, const device int*, const device bfloat*, const device bfloat*, const device int*, device float*, device float2*, constant DmlxKvPagedSdpaParams&, uint3, uint3, uint3);
template [[host_name("dmlx_kv_paged_sdpa_merge_hq8_128")]] kernel void dmlx_kv_paged_sdpa_merge_hq8_tpl<128u, bfloat>(const device float*, const device float2*, device bfloat*, constant uint&, constant uint&, constant uint&, uint, uint2);
template [[host_name("dmlx_kv_paged_sdpa_merge_f16_hq8_128")]] kernel void dmlx_kv_paged_sdpa_merge_hq8_tpl<128u, half>(const device float*, const device float2*, device half*, constant uint&, constant uint&, constant uint&, uint, uint2);
template [[host_name("dmlx_kv_paged_sdpa_merge_sink_hq8_128")]] kernel void dmlx_kv_paged_sdpa_merge_sink_hq8_tpl<128u>(const device float*, const device float2*, device bfloat*, const device float*, constant uint&, constant uint&, constant uint&, uint, uint2);
template [[host_name("dmlx_kv_paged_sdpa_merge_gated_f16_hq8_128")]] kernel void dmlx_kv_paged_sdpa_merge_gated_hq8_tpl<128u, half>(const device float*, const device float2*, device half*, const device bfloat*, constant uint*, uint, uint2);
template [[host_name("dmlx_kv_paged_sdpa_merge_gated_bf16_hq8_128")]] kernel void dmlx_kv_paged_sdpa_merge_gated_hq8_tpl<128u, bfloat>(const device float*, const device float2*, device bfloat*, const device bfloat*, constant uint*, uint, uint2);
template [[host_name("dmlx_kv_paged_promote_tail_128")]] kernel void dmlx_kv_paged_promote_tail_tpl<128u>(const device bfloat*, const device bfloat*, device bfloat*, device bfloat*, constant uint*, uint, uint2);
INST_PAGED_PREFILL_MMA(dmlx_kv_paged_prefill_mma_bf16_128,      128u, bfloat, false);
INST_PAGED_PREFILL_MMA(dmlx_kv_paged_prefill_mma_f16_128,       128u, half,   false);
INST_PAGED_PREFILL_MMA(dmlx_kv_paged_prefill_mma_bf16_gate_128, 128u, bfloat, true);
INST_PAGED_PREFILL_MMA(dmlx_kv_paged_prefill_mma_f16_gate_128,  128u, half,   true);
INST_PAGED_PREFILL_MMA_SPLIT(dmlx_kv_paged_prefill_mma_split_128, 128u);
#endif

#if !defined(DMLX_KV_PAGED_HD) || DMLX_KV_PAGED_HD == 256
template [[host_name("dmlx_kv_wht_rows_256")]] kernel void dmlx_kv_wht_rows_tpl<256u>(const device void*, device bfloat*, constant uint&, constant uint&, constant uint&, uint, uint2);
template [[host_name("dmlx_kv_seal_block_hq8_256")]] kernel void dmlx_kv_seal_block_hq8_tpl<256u>(const device void*, const device void*, const device DmlxKvChunkPtr*, const device uint*, device half*, device uchar*, device half2*, constant DmlxKvSealParams&, const device uint*, uint, uint2);
template [[host_name("dmlx_kv_build_super_box_256")]] kernel void dmlx_kv_build_super_box_tpl<256u>(const device uchar*, const device half2*, device uchar*, device half2*, constant DmlxKvSuperBoxParams&, const device uint*, uint, uint2);
template [[host_name("dmlx_kv_dcbox_score_blocks_256")]] kernel void dmlx_kv_dcbox_score_blocks_tpl<256u>(const device bfloat*, const device uchar*, const device half2*, const device uint*, device float*, constant DmlxKvDcScoreParams&, const device uint*, uint, uint2);
template [[host_name("dmlx_kv_paged_sdpa_split_hq8_256")]] kernel void dmlx_kv_paged_sdpa_split_hq8_tpl<256u>(const device bfloat*, const device DmlxKvChunkPtr*, const device uint*, const device half*, const device int*, const device bfloat*, const device bfloat*, const device int*, device float*, device float2*, constant DmlxKvPagedSdpaParams&, uint3, uint3, uint3);
template [[host_name("dmlx_kv_paged_sdpa_merge_hq8_256")]] kernel void dmlx_kv_paged_sdpa_merge_hq8_tpl<256u, bfloat>(const device float*, const device float2*, device bfloat*, constant uint&, constant uint&, constant uint&, uint, uint2);
template [[host_name("dmlx_kv_paged_sdpa_merge_f16_hq8_256")]] kernel void dmlx_kv_paged_sdpa_merge_hq8_tpl<256u, half>(const device float*, const device float2*, device half*, constant uint&, constant uint&, constant uint&, uint, uint2);
template [[host_name("dmlx_kv_paged_sdpa_merge_sink_hq8_256")]] kernel void dmlx_kv_paged_sdpa_merge_sink_hq8_tpl<256u>(const device float*, const device float2*, device bfloat*, const device float*, constant uint&, constant uint&, constant uint&, uint, uint2);
template [[host_name("dmlx_kv_paged_sdpa_merge_gated_f16_hq8_256")]] kernel void dmlx_kv_paged_sdpa_merge_gated_hq8_tpl<256u, half>(const device float*, const device float2*, device half*, const device bfloat*, constant uint*, uint, uint2);
template [[host_name("dmlx_kv_paged_sdpa_merge_gated_bf16_hq8_256")]] kernel void dmlx_kv_paged_sdpa_merge_gated_hq8_tpl<256u, bfloat>(const device float*, const device float2*, device bfloat*, const device bfloat*, constant uint*, uint, uint2);
template [[host_name("dmlx_kv_paged_promote_tail_256")]] kernel void dmlx_kv_paged_promote_tail_tpl<256u>(const device bfloat*, const device bfloat*, device bfloat*, device bfloat*, constant uint*, uint, uint2);
INST_PAGED_PREFILL_MMA(dmlx_kv_paged_prefill_mma_bf16_256,      256u, bfloat, false);
INST_PAGED_PREFILL_MMA(dmlx_kv_paged_prefill_mma_f16_256,       256u, half,   false);
INST_PAGED_PREFILL_MMA(dmlx_kv_paged_prefill_mma_bf16_gate_256, 256u, bfloat, true);
INST_PAGED_PREFILL_MMA(dmlx_kv_paged_prefill_mma_f16_gate_256,  256u, half,   true);
INST_PAGED_PREFILL_MMA_SPLIT(dmlx_kv_paged_prefill_mma_split_256, 256u);
#endif

#if !defined(DMLX_KV_PAGED_HD) || DMLX_KV_PAGED_HD == 512
template [[host_name("dmlx_kv_wht_rows_512")]] kernel void dmlx_kv_wht_rows_tpl<512u>(const device void*, device bfloat*, constant uint&, constant uint&, constant uint&, uint, uint2);
template [[host_name("dmlx_kv_seal_block_hq8_512")]] kernel void dmlx_kv_seal_block_hq8_tpl<512u>(const device void*, const device void*, const device DmlxKvChunkPtr*, const device uint*, device half*, device uchar*, device half2*, constant DmlxKvSealParams&, const device uint*, uint, uint2);
template [[host_name("dmlx_kv_build_super_box_512")]] kernel void dmlx_kv_build_super_box_tpl<512u>(const device uchar*, const device half2*, device uchar*, device half2*, constant DmlxKvSuperBoxParams&, const device uint*, uint, uint2);
template [[host_name("dmlx_kv_dcbox_score_blocks_512")]] kernel void dmlx_kv_dcbox_score_blocks_tpl<512u>(const device bfloat*, const device uchar*, const device half2*, const device uint*, device float*, constant DmlxKvDcScoreParams&, const device uint*, uint, uint2);
template [[host_name("dmlx_kv_paged_sdpa_split_hq8_512")]] kernel void dmlx_kv_paged_sdpa_split_hq8_tpl<512u>(const device bfloat*, const device DmlxKvChunkPtr*, const device uint*, const device half*, const device int*, const device bfloat*, const device bfloat*, const device int*, device float*, device float2*, constant DmlxKvPagedSdpaParams&, uint3, uint3, uint3);
template [[host_name("dmlx_kv_paged_sdpa_merge_hq8_512")]] kernel void dmlx_kv_paged_sdpa_merge_hq8_tpl<512u, bfloat>(const device float*, const device float2*, device bfloat*, constant uint&, constant uint&, constant uint&, uint, uint2);
template [[host_name("dmlx_kv_paged_sdpa_merge_f16_hq8_512")]] kernel void dmlx_kv_paged_sdpa_merge_hq8_tpl<512u, half>(const device float*, const device float2*, device half*, constant uint&, constant uint&, constant uint&, uint, uint2);
template [[host_name("dmlx_kv_paged_sdpa_merge_sink_hq8_512")]] kernel void dmlx_kv_paged_sdpa_merge_sink_hq8_tpl<512u>(const device float*, const device float2*, device bfloat*, const device float*, constant uint&, constant uint&, constant uint&, uint, uint2);
template [[host_name("dmlx_kv_paged_sdpa_merge_gated_f16_hq8_512")]] kernel void dmlx_kv_paged_sdpa_merge_gated_hq8_tpl<512u, half>(const device float*, const device float2*, device half*, const device bfloat*, constant uint*, uint, uint2);
template [[host_name("dmlx_kv_paged_sdpa_merge_gated_bf16_hq8_512")]] kernel void dmlx_kv_paged_sdpa_merge_gated_hq8_tpl<512u, bfloat>(const device float*, const device float2*, device bfloat*, const device bfloat*, constant uint*, uint, uint2);
template [[host_name("dmlx_kv_paged_promote_tail_512")]] kernel void dmlx_kv_paged_promote_tail_tpl<512u>(const device bfloat*, const device bfloat*, device bfloat*, device bfloat*, constant uint*, uint, uint2);
INST_PAGED_PREFILL_MMA(dmlx_kv_paged_prefill_mma_bf16_512,      512u, bfloat, false);
INST_PAGED_PREFILL_MMA(dmlx_kv_paged_prefill_mma_f16_512,       512u, half,   false);
INST_PAGED_PREFILL_MMA(dmlx_kv_paged_prefill_mma_bf16_gate_512, 512u, bfloat, true);
INST_PAGED_PREFILL_MMA(dmlx_kv_paged_prefill_mma_f16_gate_512,  512u, half,   true);
INST_PAGED_PREFILL_MMA_SPLIT(dmlx_kv_paged_prefill_mma_split_512, 512u);
#endif
#endif // !DMLX_KV_DENSE_ONLY

