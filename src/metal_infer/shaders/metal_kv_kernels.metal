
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
// Generic KV Write: Q4_GS32 (20B per 32 dims = 3.2x smaller than BF16, hd % 32 == 0)
// ---------------------------------------------------------------------------
kernel void dmlx_kv_write_q4_gs32(
    device const float *k_buf    [[buffer(0)]],
    device const float *v_buf    [[buffer(1)]],
    device uint *k_q4            [[buffer(2)]],
    device bfloat2 *k_sb         [[buffer(3)]],
    device uint *v_q4            [[buffer(4)]],
    device bfloat2 *v_sb         [[buffer(5)]],
    constant int &n_kv_heads     [[buffer(6)]],
    constant int &head_dim       [[buffer(7)]],
    constant int &kv_cap         [[buffer(8)]],
    constant int &start_pos      [[buffer(9)]],
    constant int &is_sliding     [[buffer(10)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    int kvh = int(gid.x);
    int t_idx = int(gid.y);
    if (kvh >= n_kv_heads) return;
    int pos = start_pos + t_idx;
    int slot = is_sliding ? (pos % kv_cap) : pos;
    device const float *kh = k_buf + ((size_t)t_idx * (size_t)n_kv_heads + (size_t)kvh) * (size_t)head_dim;
    device const float *vh = v_buf + ((size_t)t_idx * (size_t)n_kv_heads + (size_t)kvh) * (size_t)head_dim;

    const int n_groups = head_dim >> 5;
    const size_t sb_base = ((size_t)kvh * (size_t)kv_cap + (size_t)slot) * (size_t)n_groups;
    const size_t q4_base = sb_base * 4u;
    for (int g = 0; g < n_groups; ++g) {
        const int d0 = g << 5;
        float kmin = kh[d0], kmax = kh[d0];
        float vmin = vh[d0], vmax = vh[d0];
        for (int j = 1; j < 32; ++j) {
            kmin = min(kmin, kh[d0 + j]);
            kmax = max(kmax, kh[d0 + j]);
            vmin = min(vmin, vh[d0 + j]);
            vmax = max(vmax, vh[d0 + j]);
        }
        float kscale = (kmax > kmin) ? ((kmax - kmin) / 15.0f) : 0.0f;
        float kinv = (kscale > 0.0f) ? (1.0f / kscale) : 0.0f;
        float vscale = (vmax > vmin) ? ((vmax - vmin) / 15.0f) : 0.0f;
        float vinv = (vscale > 0.0f) ? (1.0f / vscale) : 0.0f;
        k_sb[sb_base + (size_t)g] = bfloat2(bfloat(kscale), bfloat(kmin));
        v_sb[sb_base + (size_t)g] = bfloat2(bfloat(vscale), bfloat(vmin));
        for (int w = 0; w < 4; ++w) {
            uint kw = 0u;
            uint vw = 0u;
            for (int b = 0; b < 8; ++b) {
                int idx = d0 + w * 8 + b;
                uint qk = uint(clamp(int(rint((kh[idx] - kmin) * kinv)), 0, 15));
                uint qv = uint(clamp(int(rint((vh[idx] - vmin) * vinv)), 0, 15));
                kw |= (qk << uint(b * 4));
                vw |= (qv << uint(b * 4));
            }
            k_q4[q4_base + (size_t)(g * 4 + w)] = kw;
            v_q4[q4_base + (size_t)(g * 4 + w)] = vw;
        }
    }
}

// ---------------------------------------------------------------------------
// Generic KV Write: Q8_GS32 (36B per 32 dims = 1.78x smaller than BF16, hd % 32 == 0)
// Virtually lossless 8-bit affine quantization per 32-dim group.
// ---------------------------------------------------------------------------
kernel void dmlx_kv_write_q8_gs32(
    device const float *k_buf    [[buffer(0)]],
    device const float *v_buf    [[buffer(1)]],
    device uchar *k_q8           [[buffer(2)]],
    device bfloat2 *k_sb         [[buffer(3)]],
    device uchar *v_q8           [[buffer(4)]],
    device bfloat2 *v_sb         [[buffer(5)]],
    constant int &n_kv_heads     [[buffer(6)]],
    constant int &head_dim       [[buffer(7)]],
    constant int &kv_cap         [[buffer(8)]],
    constant int &start_pos      [[buffer(9)]],
    constant int &is_sliding     [[buffer(10)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    int kvh = int(gid.x);
    int t_idx = int(gid.y);
    if (kvh >= n_kv_heads) return;
    int pos = start_pos + t_idx;
    int slot = is_sliding ? (pos % kv_cap) : pos;
    device const float *kh = k_buf + ((size_t)t_idx * (size_t)n_kv_heads + (size_t)kvh) * (size_t)head_dim;
    device const float *vh = v_buf + ((size_t)t_idx * (size_t)n_kv_heads + (size_t)kvh) * (size_t)head_dim;

    const int n_groups = head_dim >> 5;
    const size_t sb_base = ((size_t)kvh * (size_t)kv_cap + (size_t)slot) * (size_t)n_groups;
    const size_t q8_base = ((size_t)kvh * (size_t)kv_cap + (size_t)slot) * (size_t)head_dim;
    for (int g = 0; g < n_groups; ++g) {
        const int d0 = g << 5;
        float kmin = kh[d0], kmax = kh[d0];
        float vmin = vh[d0], vmax = vh[d0];
        for (int j = 1; j < 32; ++j) {
            kmin = min(kmin, kh[d0 + j]);
            kmax = max(kmax, kh[d0 + j]);
            vmin = min(vmin, vh[d0 + j]);
            vmax = max(vmax, vh[d0 + j]);
        }
        float kscale = (kmax > kmin) ? ((kmax - kmin) / 255.0f) : 0.0f;
        float kinv = (kscale > 0.0f) ? (1.0f / kscale) : 0.0f;
        float vscale = (vmax > vmin) ? ((vmax - vmin) / 255.0f) : 0.0f;
        float vinv = (vscale > 0.0f) ? (1.0f / vscale) : 0.0f;
        k_sb[sb_base + (size_t)g] = bfloat2(bfloat(kscale), bfloat(kmin));
        v_sb[sb_base + (size_t)g] = bfloat2(bfloat(vscale), bfloat(vmin));
        for (int j = 0; j < 32; ++j) {
            k_q8[q8_base + (size_t)(d0 + j)] = uchar(clamp(int(rint((kh[d0 + j] - kmin) * kinv)), 0, 255));
            v_q8[q8_base + (size_t)(d0 + j)] = uchar(clamp(int(rint((vh[d0 + j] - vmin) * vinv)), 0, 255));
        }
    }
}

// ---------------------------------------------------------------------------
// Generic KV Dequant: Q8_GS32 -> BF16 staging slab [n_kv_heads, dst_cap, hd]
// Enables shared Simdgroup MMA FlashAttention (`metal_prefill_attn`) during
// prefill even when persistent KV storage uses Q8_GS32 quantization.
// Grid: (total_len, n_kv_heads, 1), TG: (head_dim, 1, 1).
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// FlashDecoding Stage 1: BF16 Vectorized bfloat4 (head_dim in {128, 256, 512})
// ---------------------------------------------------------------------------
kernel void dmlx_kv_flash_split_bf16_vec4(
    device const float *q_buf    [[buffer(0)]],
    device const bfloat *k_cache [[buffer(1)]],
    device const bfloat *v_cache [[buffer(2)]],
    device float *part_o         [[buffer(3)]],
    device float2 *part_ml       [[buffer(4)]],
    constant int &n_heads        [[buffer(5)]],
    constant int &n_kv_heads     [[buffer(6)]],
    constant int &head_dim       [[buffer(7)]],
    constant int &kv_cap         [[buffer(8)]],
    constant int &start_pos      [[buffer(9)]],
    constant int &is_sliding     [[buffer(10)]],
    constant int &sliding_window [[buffer(11)]],
    constant float &attn_scale   [[buffer(12)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    const int h = int(tgid.x);
    const int t_idx = int(tgid.y);
    const int sp = int(tgid.z);
    if (h >= n_heads || sp >= 8) return;

    const int q_pos = start_pos + t_idx;
    const int k_begin = is_sliding ? max(0, q_pos - sliding_window + 1) : 0;
    const int k_end = q_pos + 1;
    const int k_len = k_end - k_begin;
    const int chunk = (k_len + 7) >> 3;
    const int s_begin = k_begin + sp * chunk;
    const int s_end = min(k_end, s_begin + chunk);

    const size_t part_slot = ((size_t)t_idx * (size_t)n_heads + (size_t)h) * 8u + (size_t)sp;
    device float *po = part_o + part_slot * (size_t)head_dim;
    const int v_per_lane = head_dim >> 7;
    const int d0 = int(lane) * (v_per_lane * 4);

    if (s_begin >= s_end) {
        if (lane == 0u) part_ml[part_slot] = float2(-1e38f, 0.0f);
        device float4 *po4 = (device float4 *)(po + d0);
        po4[0] = float4(0.0f);
        if (v_per_lane >= 2) po4[1] = float4(0.0f);
        if (v_per_lane == 4) {
            po4[2] = float4(0.0f);
            po4[3] = float4(0.0f);
        }
        return;
    }

    const int kvh = h / (n_heads / n_kv_heads);
    device const float4 *qh4 = (device const float4 *)(q_buf + ((size_t)t_idx * (size_t)n_heads + (size_t)h) * (size_t)head_dim + d0);
    device const bfloat *k_base = k_cache + (size_t)kvh * (size_t)kv_cap * (size_t)head_dim;
    device const bfloat *v_base = v_cache + (size_t)kvh * (size_t)kv_cap * (size_t)head_dim;

    float4 q0 = qh4[0] * attn_scale;
    float4 q1 = (v_per_lane >= 2) ? (qh4[1] * attn_scale) : float4(0.0f);
    float4 q2 = (v_per_lane == 4) ? (qh4[2] * attn_scale) : float4(0.0f);
    float4 q3 = (v_per_lane == 4) ? (qh4[3] * attn_scale) : float4(0.0f);
    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    float4 o2 = float4(0.0f);
    float4 o3 = float4(0.0f);

    float m_i = -1e38f;
    float l_i = 0.0f;
    for (int kp = s_begin; kp < s_end; ++kp) {
        const int slot = is_sliding ? (kp % kv_cap) : kp;
        device const bfloat4 *kc4 = (device const bfloat4 *)(k_base + (size_t)slot * (size_t)head_dim + d0);
        device const bfloat4 *vc4 = (device const bfloat4 *)(v_base + (size_t)slot * (size_t)head_dim + d0);

        float dot_p = dot(q0, float4(kc4[0]));
        if (v_per_lane >= 2) dot_p += dot(q1, float4(kc4[1]));
        if (v_per_lane == 4) {
            dot_p += dot(q2, float4(kc4[2])) + dot(q3, float4(kc4[3]));
        }
        const float sc = simd_sum(dot_p);
        const float m_new = max(m_i, sc);
        const float alpha = exp(m_i - m_new);
        const float p = exp(sc - m_new);
        l_i = l_i * alpha + p;
        o0 = o0 * alpha + p * float4(vc4[0]);
        if (v_per_lane >= 2) o1 = o1 * alpha + p * float4(vc4[1]);
        if (v_per_lane == 4) {
            o2 = o2 * alpha + p * float4(vc4[2]);
            o3 = o3 * alpha + p * float4(vc4[3]);
        }
        m_i = m_new;
    }

    if (lane == 0u) part_ml[part_slot] = float2(m_i, l_i);
    device float4 *po4 = (device float4 *)(po + d0);
    po4[0] = o0;
    if (v_per_lane >= 2) po4[1] = o1;
    if (v_per_lane == 4) {
        po4[2] = o2;
        po4[3] = o3;
    }
}

// ---------------------------------------------------------------------------
// FlashDecoding Stage 1: BF16 General (head_dim <= 512)
// ---------------------------------------------------------------------------
kernel void dmlx_kv_flash_split_bf16(
    device const float *q_buf    [[buffer(0)]],
    device const bfloat *k_cache [[buffer(1)]],
    device const bfloat *v_cache [[buffer(2)]],
    device float *part_o         [[buffer(3)]],
    device float2 *part_ml       [[buffer(4)]],
    constant int &n_heads        [[buffer(5)]],
    constant int &n_kv_heads     [[buffer(6)]],
    constant int &head_dim       [[buffer(7)]],
    constant int &kv_cap         [[buffer(8)]],
    constant int &start_pos      [[buffer(9)]],
    constant int &is_sliding     [[buffer(10)]],
    constant int &sliding_window [[buffer(11)]],
    constant float &attn_scale   [[buffer(12)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    const int h = int(tgid.x);
    const int t_idx = int(tgid.y);
    const int sp = int(tgid.z);
    if (h >= n_heads || sp >= 8) return;

    const int q_pos = start_pos + t_idx;
    const int k_begin = is_sliding ? max(0, q_pos - sliding_window + 1) : 0;
    const int k_end = q_pos + 1;
    const int k_len = k_end - k_begin;
    const int chunk = (k_len + 7) >> 3;
    const int s_begin = k_begin + sp * chunk;
    const int s_end = min(k_end, s_begin + chunk);

    const size_t part_slot = ((size_t)t_idx * (size_t)n_heads + (size_t)h) * 8u + (size_t)sp;
    device float *po = part_o + part_slot * (size_t)head_dim;
    if (head_dim <= 0 || head_dim > 512) return;

    if (s_begin >= s_end) {
        if (lane == 0u) part_ml[part_slot] = float2(-1e38f, 0.0f);
        for (int d = int(lane); d < head_dim; d += 32) po[d] = 0.0f;
        return;
    }

    const int kvh = h / (n_heads / n_kv_heads);
    device const float *qh = q_buf + ((size_t)t_idx * (size_t)n_heads + (size_t)h) * (size_t)head_dim;
    device const bfloat *k_base = k_cache + (size_t)kvh * (size_t)kv_cap * (size_t)head_dim;
    device const bfloat *v_base = v_cache + (size_t)kvh * (size_t)kv_cap * (size_t)head_dim;

    float q_reg[16];
    float o_reg[16];
    int n_reg = 0;
    for (int d = int(lane); d < head_dim; d += 32) {
        q_reg[n_reg] = qh[d] * attn_scale;
        o_reg[n_reg] = 0.0f;
        ++n_reg;
    }

    float m_i = -1e38f;
    float l_i = 0.0f;
    for (int kp = s_begin; kp < s_end; ++kp) {
        const int slot = is_sliding ? (kp % kv_cap) : kp;
        device const bfloat *kc = k_base + (size_t)slot * (size_t)head_dim;
        device const bfloat *vc = v_base + (size_t)slot * (size_t)head_dim;

        float dot_p = 0.0f;
        int r = 0;
        for (int d = int(lane); d < head_dim; d += 32, ++r) {
            dot_p += q_reg[r] * float(kc[d]);
        }
        const float sc = simd_sum(dot_p);
        const float m_new = max(m_i, sc);
        const float alpha = exp(m_i - m_new);
        const float p = exp(sc - m_new);
        l_i = l_i * alpha + p;
        r = 0;
        for (int d = int(lane); d < head_dim; d += 32, ++r) {
            o_reg[r] = o_reg[r] * alpha + p * float(vc[d]);
        }
        m_i = m_new;
    }

    if (lane == 0u) part_ml[part_slot] = float2(m_i, l_i);
    int r = 0;
    for (int d = int(lane); d < head_dim; d += 32, ++r) {
        po[d] = o_reg[r];
    }
}

// ---------------------------------------------------------------------------
// FlashDecoding Stage 1: Fused Q4_GS32 in-register dequantization (hd % 32 == 0)
// ---------------------------------------------------------------------------
kernel void dmlx_kv_flash_split_q4_gs32(
    device const float *q_buf    [[buffer(0)]],
    device const uint *k_q4      [[buffer(1)]],
    device const bfloat2 *k_sb   [[buffer(2)]],
    device const uint *v_q4      [[buffer(3)]],
    device const bfloat2 *v_sb   [[buffer(4)]],
    device float *part_o         [[buffer(5)]],
    device float2 *part_ml       [[buffer(6)]],
    constant int &n_heads        [[buffer(7)]],
    constant int &n_kv_heads     [[buffer(8)]],
    constant int &head_dim       [[buffer(9)]],
    constant int &kv_cap         [[buffer(10)]],
    constant int &start_pos      [[buffer(11)]],
    constant int &is_sliding     [[buffer(12)]],
    constant int &sliding_window [[buffer(13)]],
    constant float &attn_scale   [[buffer(14)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    const int h = int(tgid.x);
    const int t_idx = int(tgid.y);
    const int sp = int(tgid.z);
    if (h >= n_heads || sp >= 8) return;

    const int q_pos = start_pos + t_idx;
    const int k_begin = is_sliding ? max(0, q_pos - sliding_window + 1) : 0;
    const int k_end = q_pos + 1;
    const int k_len = k_end - k_begin;
    const int chunk = (k_len + 7) >> 3;
    const int s_begin = k_begin + sp * chunk;
    const int s_end = min(k_end, s_begin + chunk);

    const size_t part_slot = ((size_t)t_idx * (size_t)n_heads + (size_t)h) * 8u + (size_t)sp;
    device float *po = part_o + part_slot * (size_t)head_dim;
    const int n_groups = head_dim >> 5;
    if (n_groups <= 0 || n_groups > 16) return;

    if (s_begin >= s_end) {
        if (lane == 0u) part_ml[part_slot] = float2(-1e38f, 0.0f);
        for (int g = 0; g < n_groups; ++g) po[(g << 5) + int(lane)] = 0.0f;
        return;
    }

    const int kvh = h / (n_heads / n_kv_heads);
    const size_t kv_head_sb = (size_t)kvh * (size_t)kv_cap * (size_t)n_groups;

    // Register-resident vectorized Q4_GS32 path for hd in {128, 256, 512}: avoids
    // dynamic-indexed q_reg[16]/o_reg[16] thread-local stack spills.
    if (head_dim == 128 || head_dim == 256 || head_dim == 512) {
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
            const int slot = is_sliding ? (kp % kv_cap) : kp;
            const size_t sb_row = kv_head_sb + (size_t)slot * (size_t)n_groups;
            const size_t q4_row = sb_row * 4u + (size_t)word_base;
            const bfloat2 ksb = k_sb[sb_row + (size_t)g];
            const float ks = float(ksb.x), kb = float(ksb.y);
            const uint kw0 = k_q4[q4_row];
            const float4 kf0 = float4(
                float((kw0 >> (nib_off + 0u))  & 0xFu),
                float((kw0 >> (nib_off + 4u))  & 0xFu),
                float((kw0 >> (nib_off + 8u))  & 0xFu),
                float((kw0 >> (nib_off + 12u)) & 0xFu));
            float dot_p = dot(q0, fma(kf0, ks, kb));
            if (v_per_lane >= 2) {
                const float4 kf1 = float4(
                    float((kw0 >> 16u) & 0xFu), float((kw0 >> 20u) & 0xFu),
                    float((kw0 >> 24u) & 0xFu), float((kw0 >> 28u) & 0xFu));
                dot_p += dot(q1, fma(kf1, ks, kb));
            }
            if (v_per_lane == 4) {
                const uint kw1 = k_q4[q4_row + 1u];
                const float4 kf2 = float4(
                    float((kw1 >> 0u)  & 0xFu), float((kw1 >> 4u)  & 0xFu),
                    float((kw1 >> 8u)  & 0xFu), float((kw1 >> 12u) & 0xFu));
                const float4 kf3 = float4(
                    float((kw1 >> 16u) & 0xFu), float((kw1 >> 20u) & 0xFu),
                    float((kw1 >> 24u) & 0xFu), float((kw1 >> 28u) & 0xFu));
                dot_p += dot(q2, fma(kf2, ks, kb)) + dot(q3, fma(kf3, ks, kb));
            }
            const float sc = simd_sum(dot_p);
            const float m_new = max(m_i, sc);
            const float alpha = exp(m_i - m_new);
            const float pv = exp(sc - m_new);
            l_i = l_i * alpha + pv;

            const bfloat2 vsb = v_sb[sb_row + (size_t)g];
            const float vs = float(vsb.x), vb = float(vsb.y);
            const uint vw0 = v_q4[q4_row];
            const float4 vf0 = float4(
                float((vw0 >> (nib_off + 0u))  & 0xFu),
                float((vw0 >> (nib_off + 4u))  & 0xFu),
                float((vw0 >> (nib_off + 8u))  & 0xFu),
                float((vw0 >> (nib_off + 12u)) & 0xFu));
            o0 = fma(float4(pv), fma(vf0, vs, vb), o0 * alpha);
            if (v_per_lane >= 2) {
                const float4 vf1 = float4(
                    float((vw0 >> 16u) & 0xFu), float((vw0 >> 20u) & 0xFu),
                    float((vw0 >> 24u) & 0xFu), float((vw0 >> 28u) & 0xFu));
                o1 = fma(float4(pv), fma(vf1, vs, vb), o1 * alpha);
            }
            if (v_per_lane == 4) {
                const uint vw1 = v_q4[q4_row + 1u];
                const float4 vf2 = float4(
                    float((vw1 >> 0u)  & 0xFu), float((vw1 >> 4u)  & 0xFu),
                    float((vw1 >> 8u)  & 0xFu), float((vw1 >> 12u) & 0xFu));
                const float4 vf3 = float4(
                    float((vw1 >> 16u) & 0xFu), float((vw1 >> 20u) & 0xFu),
                    float((vw1 >> 24u) & 0xFu), float((vw1 >> 28u) & 0xFu));
                o2 = fma(float4(pv), fma(vf2, vs, vb), o2 * alpha);
                o3 = fma(float4(pv), fma(vf3, vs, vb), o3 * alpha);
            }
            m_i = m_new;
        }
        if (lane == 0u) part_ml[part_slot] = float2(m_i, l_i);
        device float4 *po4 = (device float4 *)(po + d0);
        po4[0] = o0;
        if (v_per_lane >= 2) po4[1] = o1;
        if (v_per_lane == 4) {
            po4[2] = o2;
            po4[3] = o3;
        }
        return;
    }

    device const float *qh = q_buf + ((size_t)t_idx * (size_t)n_heads + (size_t)h) * (size_t)head_dim;
    const uint word_idx = lane >> 3u;
    const uint nib_shift = (lane & 7u) << 2u;

    float q_reg[16];
    float o_reg[16];
    for (int g = 0; g < n_groups; ++g) {
        q_reg[g] = qh[(g << 5) + int(lane)] * attn_scale;
        o_reg[g] = 0.0f;
    }

    float m_i = -1e38f;
    float l_i = 0.0f;
    for (int kp = s_begin; kp < s_end; ++kp) {
        const int slot = is_sliding ? (kp % kv_cap) : kp;
        const size_t sb_off = kv_head_sb + (size_t)slot * (size_t)n_groups;
        const size_t q4_off = sb_off * 4u;
        float dot_p = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
            const bfloat2 ksb = k_sb[sb_off + (size_t)g];
            const uint kw = k_q4[q4_off + (size_t)(g * 4) + word_idx];
            const float kf = float((kw >> nib_shift) & 0xFu) * float(ksb.x) + float(ksb.y);
            dot_p += q_reg[g] * kf;
        }
        const float sc = simd_sum(dot_p);
        const float m_new = max(m_i, sc);
        const float alpha = exp(m_i - m_new);
        const float p = exp(sc - m_new);
        l_i = l_i * alpha + p;
        for (int g = 0; g < n_groups; ++g) {
            const bfloat2 vsb = v_sb[sb_off + (size_t)g];
            const uint vw = v_q4[q4_off + (size_t)(g * 4) + word_idx];
            const float vf = float((vw >> nib_shift) & 0xFu) * float(vsb.x) + float(vsb.y);
            o_reg[g] = o_reg[g] * alpha + p * vf;
        }
        m_i = m_new;
    }

    if (lane == 0u) part_ml[part_slot] = float2(m_i, l_i);
    for (int g = 0; g < n_groups; ++g) po[(g << 5) + int(lane)] = o_reg[g];
}

// ---------------------------------------------------------------------------
// FlashDecoding Stage 1: Fused Q8_GS32 in-register dequantization (hd % 32 == 0)
// ---------------------------------------------------------------------------
kernel void dmlx_kv_flash_split_q8_gs32(
    device const float *q_buf    [[buffer(0)]],
    device const uchar *k_q8     [[buffer(1)]],
    device const bfloat2 *k_sb   [[buffer(2)]],
    device const uchar *v_q8     [[buffer(3)]],
    device const bfloat2 *v_sb   [[buffer(4)]],
    device float *part_o         [[buffer(5)]],
    device float2 *part_ml       [[buffer(6)]],
    constant int &n_heads        [[buffer(7)]],
    constant int &n_kv_heads     [[buffer(8)]],
    constant int &head_dim       [[buffer(9)]],
    constant int &kv_cap         [[buffer(10)]],
    constant int &start_pos      [[buffer(11)]],
    constant int &is_sliding     [[buffer(12)]],
    constant int &sliding_window [[buffer(13)]],
    constant float &attn_scale   [[buffer(14)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    const int h = int(tgid.x);
    const int t_idx = int(tgid.y);
    const int sp = int(tgid.z);
    if (h >= n_heads || sp >= 8) return;

    const int q_pos = start_pos + t_idx;
    const int k_begin = is_sliding ? max(0, q_pos - sliding_window + 1) : 0;
    const int k_end = q_pos + 1;
    const int k_len = k_end - k_begin;
    const int chunk = (k_len + 7) >> 3;
    const int s_begin = k_begin + sp * chunk;
    const int s_end = min(k_end, s_begin + chunk);

    const size_t part_slot = ((size_t)t_idx * (size_t)n_heads + (size_t)h) * 8u + (size_t)sp;
    device float *po = part_o + part_slot * (size_t)head_dim;
    const int n_groups = head_dim >> 5;
    if (n_groups <= 0 || n_groups > 16) return;

    if (s_begin >= s_end) {
        if (lane == 0u) part_ml[part_slot] = float2(-1e38f, 0.0f);
        for (int g = 0; g < n_groups; ++g) po[(g << 5) + int(lane)] = 0.0f;
        return;
    }

    const int kvh = h / (n_heads / n_kv_heads);
    const size_t kv_head_sb = (size_t)kvh * (size_t)kv_cap * (size_t)n_groups;
    const size_t kv_head_q8 = (size_t)kvh * (size_t)kv_cap * (size_t)head_dim;

    if (head_dim == 128 || head_dim == 256 || head_dim == 512) {
        const int v_per_lane = head_dim >> 7;
        const int d0 = int(lane) * (v_per_lane * 4);
        const int g = d0 >> 5;
        device const float4 *qh4 = (device const float4 *)(q_buf + ((size_t)t_idx * (size_t)n_heads + (size_t)h) * (size_t)head_dim + d0);
        const float4 q0 = qh4[0] * attn_scale;
        const float4 q1 = (v_per_lane >= 2) ? (qh4[1] * attn_scale) : float4(0.0f);
        const float4 q2 = (v_per_lane == 4) ? (qh4[2] * attn_scale) : float4(0.0f);
        const float4 q3 = (v_per_lane == 4) ? (qh4[3] * attn_scale) : float4(0.0f);
        float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

        float m_i = -1e38f;
        float l_i = 0.0f;
        for (int kp = s_begin; kp < s_end; ++kp) {
            const int slot = is_sliding ? (kp % kv_cap) : kp;
            const size_t sb_idx = kv_head_sb + (size_t)slot * (size_t)n_groups + (size_t)g;
            const size_t q8_off = kv_head_q8 + (size_t)slot * (size_t)head_dim + (size_t)d0;
            const bfloat2 ksb = k_sb[sb_idx];
            const float ks = float(ksb.x), kb = float(ksb.y);
            device const uchar4 *kc4 = (device const uchar4 *)(k_q8 + q8_off);
            float dot_p = dot(q0, fma(float4(kc4[0]), ks, kb));
            if (v_per_lane >= 2) dot_p += dot(q1, fma(float4(kc4[1]), ks, kb));
            if (v_per_lane == 4) {
                dot_p += dot(q2, fma(float4(kc4[2]), ks, kb)) + dot(q3, fma(float4(kc4[3]), ks, kb));
            }
            const float sc = simd_sum(dot_p);
            const float m_new = max(m_i, sc);
            const float alpha = exp(m_i - m_new);
            const float pv = exp(sc - m_new);
            l_i = l_i * alpha + pv;
            const bfloat2 vsb = v_sb[sb_idx];
            const float vs = float(vsb.x), vb = float(vsb.y);
            device const uchar4 *vc4 = (device const uchar4 *)(v_q8 + q8_off);
            o0 = fma(float4(pv), fma(float4(vc4[0]), vs, vb), o0 * alpha);
            if (v_per_lane >= 2) o1 = fma(float4(pv), fma(float4(vc4[1]), vs, vb), o1 * alpha);
            if (v_per_lane == 4) {
                o2 = fma(float4(pv), fma(float4(vc4[2]), vs, vb), o2 * alpha);
                o3 = fma(float4(pv), fma(float4(vc4[3]), vs, vb), o3 * alpha);
            }
            m_i = m_new;
        }
        if (lane == 0u) part_ml[part_slot] = float2(m_i, l_i);
        device float4 *po4 = (device float4 *)(po + d0);
        po4[0] = o0;
        if (v_per_lane >= 2) po4[1] = o1;
        if (v_per_lane == 4) {
            po4[2] = o2;
            po4[3] = o3;
        }
        return;
    }

    device const float *qh = q_buf + ((size_t)t_idx * (size_t)n_heads + (size_t)h) * (size_t)head_dim;

    float q_reg[16];
    float o_reg[16];
    for (int g = 0; g < n_groups; ++g) {
        q_reg[g] = qh[(g << 5) + int(lane)] * attn_scale;
        o_reg[g] = 0.0f;
    }

    float m_i = -1e38f;
    float l_i = 0.0f;
    for (int kp = s_begin; kp < s_end; ++kp) {
        const int slot = is_sliding ? (kp % kv_cap) : kp;
        const size_t sb_off = kv_head_sb + (size_t)slot * (size_t)n_groups;
        const size_t q8_off = kv_head_q8 + (size_t)slot * (size_t)head_dim;
        float dot_p = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
            const bfloat2 ksb = k_sb[sb_off + (size_t)g];
            const uchar kq = k_q8[q8_off + (size_t)((g << 5) + int(lane))];
            const float kf = float(kq) * float(ksb.x) + float(ksb.y);
            dot_p += q_reg[g] * kf;
        }
        const float sc = simd_sum(dot_p);
        const float m_new = max(m_i, sc);
        const float alpha = exp(m_i - m_new);
        const float p = exp(sc - m_new);
        l_i = l_i * alpha + p;
        for (int g = 0; g < n_groups; ++g) {
            const bfloat2 vsb = v_sb[sb_off + (size_t)g];
            const uchar vq = v_q8[q8_off + (size_t)((g << 5) + int(lane))];
            const float vf = float(vq) * float(vsb.x) + float(vsb.y);
            o_reg[g] = o_reg[g] * alpha + p * vf;
        }
        m_i = m_new;
    }

    if (lane == 0u) part_ml[part_slot] = float2(m_i, l_i);
    for (int g = 0; g < n_groups; ++g) po[(g << 5) + int(lane)] = o_reg[g];
}

// Unified Block-Paged Hadamard-Q8 KV + DC-Box + Super-Box Kernels (BLOCK=16)

struct DmlxKvSealParams {
    uint start_block;
    uint n_blocks;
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
};

struct DmlxKvSuperBoxParams {
    uint start_super;
    uint n_supers;
    uint n_blocks;
    uint n_kv_heads;
    uint stride;
};

struct DmlxKvDcScoreParams {
    uint S;
    uint n_heads;
    uint n_kv_heads;
    uint n_eval;
    uint use_cand;
    float attn_scale;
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
    uint tid                              [[thread_index_in_threadgroup]],
    uint2 tgid                            [[threadgroup_position_in_grid]])
{
    const uint hk = tgid.x;
    const uint bi_rel = tgid.y;
    if (hk >= p.n_kv_heads || bi_rel >= p.n_blocks) return;

    const uint blk = p.start_block + bi_rel;
    const uint phys_slot = slot_table[blk];
    if (phys_slot == 0xFFFFFFFFu) return;

    const uint chunk_id = phys_slot >> 6u;
    const uint local_slot = phys_slot & 63u;
    device uchar *slot_base = chunks[chunk_id].data + (size_t)local_slot * (size_t)p.slot_bytes;
    device char *k_dst_base = (device char *)slot_base;
    device char *v_dst_base = (device char *)(slot_base + (size_t)p.v_byte_off);

    const uint planes = (p.has_v != 0u) ? 2u : 1u;
    const size_t sc_blk_base = (size_t)blk * (size_t)planes * 16u * (size_t)p.n_kv_heads;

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
        const float c0 = 0.5f * (kmax0 + kmin0);
        const float r0 = 0.5f * (kmax0 - kmin0);
        const float c1 = (HD == 512u) ? (0.5f * (kmax1 + kmin1)) : 0.0f;
        const float r1 = (HD == 512u) ? (0.5f * (kmax1 - kmin1)) : 0.0f;

        const float raw_cs = max(dmlx_kv_absmax_dispatch(HD, c0, c1, red, tid) / 127.0f, 1e-6f);
        const half cs_h = half(raw_cs);
        const float cs = max(float(cs_h), 1e-6f);
        const char cq0 = char(clamp(rint(c0 / cs), -127.0f, 127.0f));
        const char cq1 = (HD == 512u) ? char(clamp(rint(c1 / cs), -127.0f, 127.0f)) : char(0);

        const float pad0 = r0 + abs(c0 - float(cq0) * cs) + 1e-5f;
        const float pad1 = (HD == 512u) ? (r1 + abs(c1 - float(cq1) * cs) + 1e-5f) : 0.0f;
        // Inflate r_scale by 1.004x before half conversion so quantized radius stays a strict upper bound.
        const float raw_rs = max(dmlx_kv_absmax_dispatch(HD, pad0, pad1, red, tid) / 255.0f, 1e-6f) * 1.004f;
        const half rs_h = half(raw_rs);
        const float rs = max(float(rs_h), 1e-6f);
        const uchar rq0 = uchar(clamp(ceil(pad0 / rs), 0.0f, 255.0f));
        const uchar rq1 = (HD == 512u) ? uchar(clamp(ceil(pad1 / rs), 0.0f, 255.0f)) : uchar(0);

        const size_t box_id = (size_t)blk * (size_t)p.n_kv_heads + (size_t)hk;
        device char *c_dst = (device char *)(dc_data + box_id * (size_t)(2u * HD));
        device uchar *r_dst = dc_data + box_id * (size_t)(2u * HD) + (size_t)HD;
        c_dst[tid] = cq0;
        r_dst[tid] = rq0;
        if (HD == 512u) {
            c_dst[tid + 256u] = cq1;
            r_dst[tid + 256u] = rq1;
        }
        if (tid == 0u) dc_meta[box_id] = half2(cs_h, rs_h);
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
        const size_t bid = (size_t)b * (size_t)p.n_kv_heads + (size_t)hk;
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

    const float c0 = 0.5f * (mx0 + mn0), r0 = 0.5f * (mx0 - mn0);
    const float c1 = (HD == 512u) ? (0.5f * (mx1 + mn1)) : 0.0f;
    const float r1 = (HD == 512u) ? (0.5f * (mx1 - mn1)) : 0.0f;
    const half cs_h = half(max(dmlx_kv_absmax_dispatch(HD, c0, c1, red, tid) / 127.0f, 1e-6f));
    const float cs = max(float(cs_h), 1e-6f);
    const char cq0 = char(clamp(rint(c0 / cs), -127.0f, 127.0f));
    const char cq1 = (HD == 512u) ? char(clamp(rint(c1 / cs), -127.0f, 127.0f)) : char(0);

    const float pad0 = r0 + abs(c0 - float(cq0) * cs) + 1e-5f;
    const float pad1 = (HD == 512u) ? (r1 + abs(c1 - float(cq1) * cs) + 1e-5f) : 0.0f;
    const half rs_h = half(max(dmlx_kv_absmax_dispatch(HD, pad0, pad1, red, tid) / 255.0f, 1e-6f) * 1.004f);
    const float rs = max(float(rs_h), 1e-6f);

    const size_t sid = (size_t)s_idx * (size_t)p.n_kv_heads + (size_t)hk;
    device char *sc_dst = (device char *)(super_data + sid * (size_t)(2u * HD));
    device uchar *sr_dst = super_data + sid * (size_t)(2u * HD) + (size_t)HD;
    sc_dst[tid] = cq0;
    sr_dst[tid] = uchar(clamp(ceil(pad0 / rs), 0.0f, 255.0f));
    if (HD == 512u) {
        sc_dst[tid + 256u] = cq1;
        sr_dst[tid + 256u] = uchar(clamp(ceil(pad1 / rs), 0.0f, 255.0f));
    }
    if (tid == 0u) super_meta[sid] = half2(cs_h, rs_h);
}

// Score blocks (or Super-Boxes) using exact DC-Box upper bound max_{qh}(q*c + |q|*r).
// Grid: ((n_eval + 7) / 8, 1, 1), TG: (256, 1, 1) -> 8 SGs, 1 block/SG.
template <uint HD>
kernel void dmlx_kv_dcbox_score_blocks_tpl(
    const device bfloat *q_rot           [[buffer(0)]],
    const device uchar *dc_data          [[buffer(1)]],
    const device half2 *dc_meta          [[buffer(2)]],
    const device uint *cand_blocks       [[buffer(3)]],
    device float *scores                 [[buffer(4)]],
    constant DmlxKvDcScoreParams &p      [[buffer(5)]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint tgid                            [[threadgroup_position_in_grid]])
{
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint ci = tgid * 8u + sg;
    if (ci >= p.n_eval) return;

    const uint blk = (p.use_cand != 0u) ? cand_blocks[ci] : ci;
    const uint gqa = p.n_heads / p.n_kv_heads;
    constexpr uint V4 = HD >> 7u;
    const uint d0 = lane * (V4 * 4u);

    for (uint s = 0u; s < p.S; ++s) {
        float best_score = -1e38f;
        for (uint hk = 0u; hk < p.n_kv_heads; ++hk) {
            const size_t bid = (size_t)blk * (size_t)p.n_kv_heads + (size_t)hk;
            const half2 sc = dc_meta[bid];
            const float cs = float(sc.x), rs = float(sc.y);
            const device char4 *cp = (const device char4 *)(dc_data + bid * (size_t)(2u * HD) + d0);
            const device uchar4 *rp = (const device uchar4 *)(dc_data + bid * (size_t)(2u * HD) + HD + d0);
            float4 c0 = float4(cp[0]) * cs, r0 = float4(rp[0]) * rs;
            float4 c1 = (V4 >= 2u) ? (float4(cp[1]) * cs) : float4(0.0f);
            float4 r1 = (V4 >= 2u) ? (float4(rp[1]) * rs) : float4(0.0f);
            float4 c2 = (V4 == 4u) ? (float4(cp[2]) * cs) : float4(0.0f);
            float4 r2 = (V4 == 4u) ? (float4(rp[2]) * rs) : float4(0.0f);
            float4 c3 = (V4 == 4u) ? (float4(cp[3]) * cs) : float4(0.0f);
            float4 r3 = (V4 == 4u) ? (float4(rp[3]) * rs) : float4(0.0f);

            for (uint gi = 0u; gi < gqa; ++gi) {
                const uint qh = hk * gqa + gi;
                const device bfloat4 *qp = (const device bfloat4 *)(q_rot + ((size_t)s * (size_t)p.n_heads + (size_t)qh) * (size_t)HD + d0);
                const float4 q0 = float4(qp[0]);
                float acc = dot(q0, c0) + dot(abs(q0), r0);
                if (V4 >= 2u) {
                    const float4 q1 = float4(qp[1]);
                    acc += dot(q1, c1) + dot(abs(q1), r1);
                }
                if (V4 == 4u) {
                    const float4 q2 = float4(qp[2]);
                    const float4 q3 = float4(qp[3]);
                    acc += dot(q2, c2) + dot(abs(q2), r2) + dot(q3, c3) + dot(abs(q3), r3);
                }
                const float ub = simd_sum(acc) * p.attn_scale;
                best_score = max(best_score, ub);
            }
        }
        if (lane == 0u) scores[(size_t)s * (size_t)p.n_eval + (size_t)ci] = best_score;
    }
}

// Split-K (NSPLIT=8) Paged Hadamard-Q8 FlashDecoding SDPA reading 16 KiB-aligned chunks.
// Output partial accumulators remain in Hadamard domain until merged once per head.
// Grid: (n_heads, S, 8), TG: (32, 1, 1).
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
    uint lane                             [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint s = tgid.y;
    const uint sp = tgid.z;
    if (h >= p.n_heads || s >= p.S || sp >= 8u) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint hk = h / gqa;
    constexpr uint V4 = HD >> 7u;
    const uint d0 = lane * (V4 * 4u);

    const device bfloat4 *qp = (const device bfloat4 *)(q_rot + ((size_t)s * (size_t)p.n_heads + (size_t)h) * (size_t)HD + d0);
    const float4 q0 = float4(qp[0]) * p.attn_scale;
    const float4 q1 = (V4 >= 2u) ? (float4(qp[1]) * p.attn_scale) : float4(0.0f);
    const float4 q2 = (V4 == 4u) ? (float4(qp[2]) * p.attn_scale) : float4(0.0f);
    const float4 q3 = (V4 == 4u) ? (float4(qp[3]) * p.attn_scale) : float4(0.0f);

    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
    float m_i = -1e38f;
    float l_i = 0.0f;

    const uint total_blks = (p.is_sparse != 0u) ? p.block_topk : p.n_blocks;
    const uint b_start = (sp * total_blks) >> 3u;
    const uint b_end = ((sp + 1u) * total_blks) >> 3u;
    const uint planes = (p.has_v != 0u) ? 2u : 1u;

    for (uint bi = b_start; bi < b_end; ++bi) {
        const uint blk = (p.is_sparse != 0u) ? uint(top_blocks[(size_t)s * (size_t)p.block_topk + (size_t)bi]) : bi;
        const uint phys_slot = slot_table[blk];
        if (phys_slot == 0xFFFFFFFFu) continue;
        const device uchar *slot_base = chunks[phys_slot >> 6u].data + (size_t)(phys_slot & 63u) * (size_t)p.slot_bytes;
        const device char *k_blk = (const device char *)slot_base;
        const device char *v_blk = (p.has_v != 0u) ? (const device char *)(slot_base + (size_t)p.v_byte_off) : k_blk;
        const size_t sc_blk_base = (size_t)blk * (size_t)planes * 16u * (size_t)p.n_kv_heads;

        for (uint t = 0u; t < 16u; ++t) {
            const size_t tok_off = ((size_t)t * (size_t)p.n_kv_heads + (size_t)hk) * (size_t)HD + d0;
            const float ksc = float(block_scales[sc_blk_base + (size_t)t * (size_t)p.n_kv_heads + (size_t)hk]);
            const device char4 *kp = (const device char4 *)(k_blk + tok_off);
            float dot_p = dot(q0, float4(kp[0]));
            if (V4 >= 2u) dot_p += dot(q1, float4(kp[1]));
            if (V4 == 4u) dot_p += dot(q2, float4(kp[2])) + dot(q3, float4(kp[3]));
            const float sc = simd_sum(dot_p) * ksc;

            const float m_new = max(m_i, sc);
            const float alpha = exp(m_i - m_new);
            const float pv = exp(sc - m_new);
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

    if (sp == 7u && (p.tail_len + p.S) > 0u) {
        ulong anc_mask = 0ul;
        if (p.is_tree != 0u) {
            int cur = int(s);
            for (uint st = 0u; st < 16u && cur >= 0; ++st) {
                anc_mask |= (1ul << uint(cur));
                cur = row_parent[cur];
            }
        }
        const uint total_tail = p.tail_len + p.S;
        for (uint ti = 0u; ti < total_tail; ++ti) {
            if (ti >= p.tail_len) {
                const uint r = ti - p.tail_len;
                if (p.is_tree != 0u) {
                    if ((anc_mask & (1ul << r)) == 0ul) continue;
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
            const float alpha = exp(m_i - m_new);
            const float pv = exp(sc - m_new);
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

    const size_t part_slot = ((size_t)s * (size_t)p.n_heads + (size_t)h) * 8u + (size_t)sp;
    if (lane == 0u) part_ml[part_slot] = float2(m_i, l_i);
    device float4 *po4 = (device float4 *)(part_o + part_slot * (size_t)HD + d0);
    po4[0] = o0;
    if (V4 >= 2u) po4[1] = o1;
    if (V4 == 4u) {
        po4[2] = o2;
        po4[3] = o3;
    }
}

// Merge 8 Split-K Hadamard-domain partial outputs and apply ONE inverse FWHT per head.
// Grid: (n_heads, S, 1), TG: (HD == 512 ? 256 : HD, 1, 1).
template <uint HD>
kernel void dmlx_kv_paged_sdpa_merge_hq8_tpl(
    const device float *part_o            [[buffer(0)]],
    const device float2 *part_ml          [[buffer(1)]],
    device bfloat *out_bf16               [[buffer(2)]],
    constant uint &n_heads                [[buffer(3)]],
    constant uint &S                      [[buffer(4)]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint2 tgid                            [[threadgroup_position_in_grid]])
{
    const uint h = tgid.x;
    const uint s = tgid.y;
    if (h >= n_heads || s >= S) return;

    const size_t base_slot = ((size_t)s * (size_t)n_heads + (size_t)h) * 8u;
    float m_max = -1e38f;
    float w[8];
    float l_tot = 0.0f;
    #pragma unroll
    for (uint sp = 0u; sp < 8u; ++sp) m_max = max(m_max, part_ml[base_slot + sp].x);
    #pragma unroll
    for (uint sp = 0u; sp < 8u; ++sp) {
        const float2 ml = part_ml[base_slot + sp];
        const float wi = (ml.y > 0.0f) ? exp(ml.x - m_max) : 0.0f;
        w[sp] = wi;
        l_tot += ml.y * wi;
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

    threadgroup float wbuf[HD];
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (uint sp = 0u; sp < 8u; ++sp) {
        const size_t po_off = (base_slot + sp) * (size_t)HD;
        acc0 += w[sp] * part_o[po_off + tid];
        if (HD == 512u) acc1 += w[sp] * part_o[po_off + tid + 256u];
    }
    wbuf[tid] = acc0 * inv_l;
    if (HD == 512u) wbuf[tid + 256u] = acc1 * inv_l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dmlx_kv_wht_dispatch(HD, wbuf, tid);

    const size_t out_off = ((size_t)s * (size_t)n_heads + (size_t)h) * (size_t)HD;
    out_bf16[out_off + tid] = bfloat(wbuf[tid]);
    if (HD == 512u) out_bf16[out_off + tid + 256u] = bfloat(wbuf[tid + 256u]);
}

// Generic 4-pass MSB radix Top-K selector for Hadamard DC-Box / Super-Box scores.
// Grid: (1, S, 1), TG: (256, 1, 1).
static inline uint dmlx_kv_float_to_ord(float v) {
    const uint u = as_type<uint>(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

kernel void dmlx_kv_topk_blocks(
    const device float *scores       [[buffer(0)]],
    device int *top_idx              [[buffer(1)]],
    constant uint &n_eval            [[buffer(2)]],
    constant uint &k_out             [[buffer(3)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]])
{
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    const uint s = tgid.y;
    const size_t base = (size_t)s * (size_t)n_eval;

    threadgroup atomic_uint hist[256];
    threadgroup uint sg_cnt[8], sg_off[8];
    threadgroup uint tg_prefix, tg_rem, tg_written;

    if (tid == 0u) { tg_prefix = 0u; tg_rem = k_out; tg_written = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int p = 0; p < 4; ++p) {
        const uint shift = uint(24 - p * 8);
        const uint mask = (p == 0) ? 0u : (0xFFFFFFFFu << (shift + 8u));
        const uint pref = tg_prefix;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = tid; b < n_eval; b += 256u) {
            const uint k = dmlx_kv_float_to_ord(scores[base + b]);
            if ((k & mask) == pref) {
                atomic_fetch_add_explicit(&hist[(k >> shift) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint rev_bin = 255u - tid;
        const uint cnt = atomic_load_explicit(&hist[rev_bin], memory_order_relaxed);
        const uint sg_exc = simd_prefix_exclusive_sum(cnt);
        const uint sg_sum = simd_sum(cnt);
        if (lane == 0u) sg_cnt[sg] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint v = (lane < 8u) ? sg_cnt[lane] : 0u;
            const uint off = simd_prefix_exclusive_sum(v);
            if (lane < 8u) sg_off[lane] = off;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint above = sg_off[sg] + sg_exc;
        const uint rem = tg_rem;
        if (above < rem && above + cnt >= rem) {
            tg_prefix = pref | (rev_bin << shift);
            tg_rem = rem - above;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint thresh_key = tg_prefix;
    const size_t out_base = (size_t)s * (size_t)k_out;
    for (int pass = 0; pass < 2; ++pass) {
        if (tg_written >= k_out) break;
        for (uint chunk = 0u; chunk < n_eval; chunk += 256u) {
            const uint base_pos = tg_written;
            if (base_pos >= k_out) break;
            const uint b = chunk + tid;
            bool match = false;
            if (b < n_eval) {
                const uint k = dmlx_kv_float_to_ord(scores[base + b]);
                match = (pass == 0) ? (k > thresh_key) : (k == thresh_key);
            }
            const uint m = match ? 1u : 0u;
            const uint sg_rank = simd_prefix_exclusive_sum(m);
            const uint sg_tot = simd_sum(m);
            if (lane == 0u) sg_cnt[sg] = sg_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const uint c = (lane < 8u) ? sg_cnt[lane] : 0u;
                const uint pref = simd_prefix_exclusive_sum(c);
                const uint tot = simd_sum(c);
                if (lane < 8u) sg_off[lane] = pref;
                if (lane == 0u) tg_written = base_pos + tot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (match) {
                const uint idx = base_pos + sg_off[sg] + sg_rank;
                if (idx < k_out) top_idx[out_base + idx] = int(b);
            }
        }
    }
}

// Expand Top-M Super-Box indices (row 0) into child physical block IDs [0..m_sup*64).
// Grid: ((m_sup * 64 + 255) / 256, 1, 1), TG: (256, 1, 1).
kernel void dmlx_kv_expand_super_cands(
    const device int *top_supers     [[buffer(0)]],
    device uint *cand_blocks         [[buffer(1)]],
    constant uint *params            [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]])
{
    const uint m_sup = params[0], n_blocks = params[1];
    const uint n_cand = m_sup * 64u;
    if (gid >= n_cand) return;
    const uint sup_id = uint(top_supers[gid >> 6u]);
    const uint blk = sup_id * 64u + (gid & 63u);
    cand_blocks[gid] = (blk < n_blocks) ? blk : 0u;
}

// Remap local candidate indices in `top_idx[S, k_out]` back to global block IDs via `cand_blocks`.
// Grid: (1, S, 1), TG: (256, 1, 1).
kernel void dmlx_kv_remap_cand_blocks(
    const device uint *cand_blocks   [[buffer(0)]],
    device int *top_idx              [[buffer(1)]],
    constant uint *params            [[buffer(2)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]])
{
    const uint s = tgid.y;
    const uint k_out = params[0], S = params[1];
    if (s >= S) return;
    const size_t base = (size_t)s * (size_t)k_out;
    for (uint i = tid; i < k_out; i += 256u) {
        top_idx[base + i] = int(cand_blocks[uint(top_idx[base + i])]);
    }
}

template [[host_name("dmlx_kv_wht_rows_128")]] kernel void dmlx_kv_wht_rows_tpl<128u>(const device void*, device bfloat*, constant uint&, constant uint&, constant uint&, uint, uint2);
template [[host_name("dmlx_kv_wht_rows_256")]] kernel void dmlx_kv_wht_rows_tpl<256u>(const device void*, device bfloat*, constant uint&, constant uint&, constant uint&, uint, uint2);
template [[host_name("dmlx_kv_wht_rows_512")]] kernel void dmlx_kv_wht_rows_tpl<512u>(const device void*, device bfloat*, constant uint&, constant uint&, constant uint&, uint, uint2);

template [[host_name("dmlx_kv_seal_block_hq8_128")]] kernel void dmlx_kv_seal_block_hq8_tpl<128u>(const device void*, const device void*, const device DmlxKvChunkPtr*, const device uint*, device half*, device uchar*, device half2*, constant DmlxKvSealParams&, uint, uint2);
template [[host_name("dmlx_kv_seal_block_hq8_256")]] kernel void dmlx_kv_seal_block_hq8_tpl<256u>(const device void*, const device void*, const device DmlxKvChunkPtr*, const device uint*, device half*, device uchar*, device half2*, constant DmlxKvSealParams&, uint, uint2);
template [[host_name("dmlx_kv_seal_block_hq8_512")]] kernel void dmlx_kv_seal_block_hq8_tpl<512u>(const device void*, const device void*, const device DmlxKvChunkPtr*, const device uint*, device half*, device uchar*, device half2*, constant DmlxKvSealParams&, uint, uint2);

template [[host_name("dmlx_kv_build_super_box_128")]] kernel void dmlx_kv_build_super_box_tpl<128u>(const device uchar*, const device half2*, device uchar*, device half2*, constant DmlxKvSuperBoxParams&, uint, uint2);
template [[host_name("dmlx_kv_build_super_box_256")]] kernel void dmlx_kv_build_super_box_tpl<256u>(const device uchar*, const device half2*, device uchar*, device half2*, constant DmlxKvSuperBoxParams&, uint, uint2);
template [[host_name("dmlx_kv_build_super_box_512")]] kernel void dmlx_kv_build_super_box_tpl<512u>(const device uchar*, const device half2*, device uchar*, device half2*, constant DmlxKvSuperBoxParams&, uint, uint2);

template [[host_name("dmlx_kv_dcbox_score_blocks_128")]] kernel void dmlx_kv_dcbox_score_blocks_tpl<128u>(const device bfloat*, const device uchar*, const device half2*, const device uint*, device float*, constant DmlxKvDcScoreParams&, uint, uint);
template [[host_name("dmlx_kv_dcbox_score_blocks_256")]] kernel void dmlx_kv_dcbox_score_blocks_tpl<256u>(const device bfloat*, const device uchar*, const device half2*, const device uint*, device float*, constant DmlxKvDcScoreParams&, uint, uint);
template [[host_name("dmlx_kv_dcbox_score_blocks_512")]] kernel void dmlx_kv_dcbox_score_blocks_tpl<512u>(const device bfloat*, const device uchar*, const device half2*, const device uint*, device float*, constant DmlxKvDcScoreParams&, uint, uint);

template [[host_name("dmlx_kv_paged_sdpa_split_hq8_128")]] kernel void dmlx_kv_paged_sdpa_split_hq8_tpl<128u>(const device bfloat*, const device DmlxKvChunkPtr*, const device uint*, const device half*, const device int*, const device bfloat*, const device bfloat*, const device int*, device float*, device float2*, constant DmlxKvPagedSdpaParams&, uint3, uint);
template [[host_name("dmlx_kv_paged_sdpa_split_hq8_256")]] kernel void dmlx_kv_paged_sdpa_split_hq8_tpl<256u>(const device bfloat*, const device DmlxKvChunkPtr*, const device uint*, const device half*, const device int*, const device bfloat*, const device bfloat*, const device int*, device float*, device float2*, constant DmlxKvPagedSdpaParams&, uint3, uint);
template [[host_name("dmlx_kv_paged_sdpa_split_hq8_512")]] kernel void dmlx_kv_paged_sdpa_split_hq8_tpl<512u>(const device bfloat*, const device DmlxKvChunkPtr*, const device uint*, const device half*, const device int*, const device bfloat*, const device bfloat*, const device int*, device float*, device float2*, constant DmlxKvPagedSdpaParams&, uint3, uint);

template [[host_name("dmlx_kv_paged_sdpa_merge_hq8_128")]] kernel void dmlx_kv_paged_sdpa_merge_hq8_tpl<128u>(const device float*, const device float2*, device bfloat*, constant uint&, constant uint&, uint, uint2);
template [[host_name("dmlx_kv_paged_sdpa_merge_hq8_256")]] kernel void dmlx_kv_paged_sdpa_merge_hq8_tpl<256u>(const device float*, const device float2*, device bfloat*, constant uint&, constant uint&, uint, uint2);
template [[host_name("dmlx_kv_paged_sdpa_merge_hq8_512")]] kernel void dmlx_kv_paged_sdpa_merge_hq8_tpl<512u>(const device float*, const device float2*, device bfloat*, constant uint&, constant uint&, uint, uint2);

