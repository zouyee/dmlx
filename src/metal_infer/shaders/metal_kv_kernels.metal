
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
kernel void dmlx_kv_dequant_q8_to_bf16(
    device const uchar *k_q8     [[buffer(0)]],
    device const bfloat2 *k_sb   [[buffer(1)]],
    device const uchar *v_q8     [[buffer(2)]],
    device const bfloat2 *v_sb   [[buffer(3)]],
    device bfloat *k_dst         [[buffer(4)]],
    device bfloat *v_dst         [[buffer(5)]],
    constant int &head_dim       [[buffer(6)]],
    constant int &src_cap        [[buffer(7)]],
    constant int &dst_cap        [[buffer(8)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]])
{
    const int pos = int(tgid.x);
    const int kvh = int(tgid.y);
    const int d = int(tid);
    if (d >= head_dim) return;
    const int n_groups = head_dim >> 5;
    const int g = d >> 5;
    const size_t src_sb = ((size_t)kvh * (size_t)src_cap + (size_t)pos) * (size_t)n_groups + (size_t)g;
    const size_t src_el = ((size_t)kvh * (size_t)src_cap + (size_t)pos) * (size_t)head_dim + (size_t)d;
    const size_t dst_el = ((size_t)kvh * (size_t)dst_cap + (size_t)pos) * (size_t)head_dim + (size_t)d;
    const bfloat2 ksb = k_sb[src_sb];
    const bfloat2 vsb = v_sb[src_sb];
    k_dst[dst_el] = bfloat(float(k_q8[src_el]) * float(ksb.x) + float(ksb.y));
    v_dst[dst_el] = bfloat(float(v_q8[src_el]) * float(vsb.x) + float(vsb.y));
}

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

