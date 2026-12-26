
struct G4PostNormParams {
    int H;
    float eps;
    float layer_scalar;
    int branch_is_f32;
    int next_is_f16;
    int write_next;
    int tap_slot;
    int tap_count;
    int write_tap_bf16;
    int write_tap_f32;
    int tap_row_off;
    int _pad;
};

struct G4AnePostNormParams {
    int H;
    float eps;
    float layer_scalar;
    uint ane_stride;
    int has_tail;
    int next_is_f16;
    int write_next;
    int tap_slot;
    int tap_count;
    int write_tap_bf16;
    int tap_row_off;
    int _pad;
};

struct G4QkNormRopeParams {
    int nh;
    int nkv;
    int hd;
    int rot_pairs;
    float eps;
    float rope_theta;
    int raw_is_f32;
    int write_q_f32;
    int write_q_bf16;
    int n_tokens;
};

struct G4TreeSdpaParams {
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
};

struct G4CommitKvParams {
    int n_kv_heads;
    int head_dim;
    int kv_cap;
    int start_pos;
    int is_sliding;
    int acc_len;
    int kv_fmt; // 0=BF16, 1=Q4_GS32, 2=Q8_GS32
};

kernel void g4_embed_lookup_q4(
    device const uint *token_ids  [[buffer(0)]],
    device const uint *w_q4       [[buffer(1)]],
    device const bfloat *scales   [[buffer(2)]],
    device const bfloat *biases   [[buffer(3)]],
    device float *out_h           [[buffer(4)]],
    constant int &H               [[buffer(5)]],
    constant float &embed_scale   [[buffer(6)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    const int d = int(gid.x);
    const int t = int(gid.y);
    if (d >= H) return;
    const uint tid = token_ids[t];
    const size_t w_words = (size_t)(H >> 3);
    const size_t g_cnt = (size_t)(H >> 6);
    const uint word = w_q4[(size_t)tid * w_words + (size_t)(d >> 3)];
    const uint nib = (word >> uint((d & 7) * 4)) & 0xFu;
    const size_t sb_idx = (size_t)tid * g_cnt + (size_t)(d >> 6);
    const float v = (float(nib) * float(scales[sb_idx]) + float(biases[sb_idx])) * embed_scale;
    out_h[(size_t)t * (size_t)H + (size_t)d] = v;
}

kernel void g4_embed_lookup_bf16(
    device const uint *token_ids  [[buffer(0)]],
    device const bfloat *w_bf16   [[buffer(1)]],
    device float *out_h           [[buffer(2)]],
    constant int &H               [[buffer(3)]],
    constant float &embed_scale   [[buffer(4)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    const int d = int(gid.x);
    const int t = int(gid.y);
    if (d >= H) return;
    const uint tid = token_ids[t];
    out_h[(size_t)t * (size_t)H + (size_t)d] = float(w_bf16[(size_t)tid * (size_t)H + (size_t)d]) * embed_scale;
}

kernel void g4_embed_lookup_f32(
    device const uint *token_ids  [[buffer(0)]],
    device const float *w_f32     [[buffer(1)]],
    device float *out_h           [[buffer(2)]],
    constant int &H               [[buffer(3)]],
    constant float &embed_scale   [[buffer(4)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    const int d = int(gid.x);
    const int t = int(gid.y);
    if (d >= H) return;
    const uint tid = token_ids[t];
    out_h[(size_t)t * (size_t)H + (size_t)d] = w_f32[(size_t)tid * (size_t)H + (size_t)d] * embed_scale;
}

kernel void g4_rmsnorm_f32_to_16(
    device const float *x_in      [[buffer(0)]],
    device const float *w_in      [[buffer(1)]],
    device void *out_raw          [[buffer(2)]],
    constant int &H               [[buffer(3)]],
    constant float &eps           [[buffer(4)]],
    constant int &out_is_f16      [[buffer(5)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint tgs                      [[threads_per_threadgroup]])
{
    device const float *xr = x_in + (size_t)row * (size_t)H;
    float ss = 0.0f;
    for (int i = int(tid); i < H; i += int(tgs)) {
        const float v = xr[i];
        ss += v * v;
    }
    threadgroup float red[33];
    const float total_ss = dmlx_tg_sum(ss, red, tid & 31u, tid >> 5u, tgs >> 5u);
    const float inv = rsqrt(total_ss / float(H) + eps);
    if (out_is_f16 != 0) {
        device half *yr = (device half *)out_raw + (size_t)row * (size_t)H;
        for (int i = int(tid); i < H; i += int(tgs)) yr[i] = half(xr[i] * inv * w_in[i]);
    } else {
        device bfloat *yr = (device bfloat *)out_raw + (size_t)row * (size_t)H;
        for (int i = int(tid); i < H; i += int(tgs)) yr[i] = bfloat(xr[i] * inv * w_in[i]);
    }
}

kernel void g4_post_norm_res_scale_next_norm(
    device const void *branch_raw [[buffer(0)]],
    device const float *post_w    [[buffer(1)]],
    device float *h_buf           [[buffer(2)]],
    device const float *next_w    [[buffer(3)]],
    device void *next_out_raw     [[buffer(4)]],
    device bfloat *tap_bf16       [[buffer(5)]],
    device float *tap_f32         [[buffer(6)]],
    constant G4PostNormParams &p  [[buffer(7)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint tgs                      [[threads_per_threadgroup]])
{
    const int H = p.H;
    device const float *bf = (device const float *)branch_raw + (size_t)row * (size_t)H;
    device const bfloat *bb = (device const bfloat *)branch_raw + (size_t)row * (size_t)H;
    device float *hr = h_buf + (size_t)row * (size_t)H;

    float ss = 0.0f;
    for (int i = int(tid); i < H; i += int(tgs)) {
        const float v = (p.branch_is_f32 != 0) ? bf[i] : float(bb[i]);
        ss += v * v;
    }
    threadgroup float red[33];
    const float total_ss = dmlx_tg_sum(ss, red, tid & 31u, tid >> 5u, tgs >> 5u);
    const float inv_post = rsqrt(total_ss / float(H) + p.eps);

    const size_t tap_base = ((size_t)(int(row) + p.tap_row_off) * (size_t)max(p.tap_count, 1) + (size_t)max(p.tap_slot, 0)) * (size_t)H;
    float ss_next = 0.0f;
    for (int i = int(tid); i < H; i += int(tgs)) {
        const float br = (p.branch_is_f32 != 0) ? bf[i] : float(bb[i]);
        const float nv = (hr[i] + br * inv_post * post_w[i]) * p.layer_scalar;
        hr[i] = nv;
        if (p.write_tap_bf16 != 0) tap_bf16[tap_base + (size_t)i] = bfloat(nv);
        if (p.write_tap_f32 != 0) tap_f32[tap_base + (size_t)i] = nv;
        ss_next += nv * nv;
    }
    if (p.write_next != 0) {
        const float total_next = dmlx_tg_sum(ss_next, red, tid & 31u, tid >> 5u, tgs >> 5u);
        const float inv_next = rsqrt(total_next / float(H) + p.eps);
        if (p.next_is_f16 != 0) {
            device half *nr = (device half *)next_out_raw + (size_t)row * (size_t)H;
            for (int i = int(tid); i < H; i += int(tgs)) nr[i] = half(hr[i] * inv_next * next_w[i]);
        } else {
            device bfloat *nr = (device bfloat *)next_out_raw + (size_t)row * (size_t)H;
            for (int i = int(tid); i < H; i += int(tgs)) nr[i] = bfloat(hr[i] * inv_next * next_w[i]);
        }
    }
}

kernel void g4_ane_combine_post_norm(
    device const half *ane_y       [[buffer(0)]],
    device const half *ane_tx      [[buffer(1)]],
    device const bfloat *tail_bf16 [[buffer(2)]],
    device const float *post_w     [[buffer(3)]],
    device float *h_buf            [[buffer(4)]],
    device const float *next_w     [[buffer(5)]],
    device void *next_out_raw      [[buffer(6)]],
    device bfloat *tap_bf16        [[buffer(7)]],
    constant G4AnePostNormParams &p [[buffer(8)]],
    uint row                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint tgs                       [[threads_per_threadgroup]])
{
    const int H = p.H;
    const float scale = float(ane_tx[row]) * float(ane_y[(size_t)H * (size_t)p.ane_stride + (size_t)row]);
    device const bfloat *tr = tail_bf16 + (size_t)row * (size_t)H;
    device float *hr = h_buf + (size_t)row * (size_t)H;

    float ss = 0.0f;
    for (int i = int(tid); i < H; i += int(tgs)) {
        float v = float(ane_y[(size_t)i * (size_t)p.ane_stride + (size_t)row]) * scale;
        if (p.has_tail != 0) v += float(tr[i]);
        ss += v * v;
    }
    threadgroup float red[33];
    const float total_ss = dmlx_tg_sum(ss, red, tid & 31u, tid >> 5u, tgs >> 5u);
    const float inv_post = rsqrt(total_ss / float(H) + p.eps);

    const size_t tap_base = ((size_t)(int(row) + p.tap_row_off) * (size_t)max(p.tap_count, 1) + (size_t)max(p.tap_slot, 0)) * (size_t)H;
    float ss_next = 0.0f;
    for (int i = int(tid); i < H; i += int(tgs)) {
        float v = float(ane_y[(size_t)i * (size_t)p.ane_stride + (size_t)row]) * scale;
        if (p.has_tail != 0) v += float(tr[i]);
        const float nv = (hr[i] + v * inv_post * post_w[i]) * p.layer_scalar;
        hr[i] = nv;
        if (p.write_tap_bf16 != 0) tap_bf16[tap_base + (size_t)i] = bfloat(nv);
        ss_next += nv * nv;
    }
    if (p.write_next != 0) {
        const float total_next = dmlx_tg_sum(ss_next, red, tid & 31u, tid >> 5u, tgs >> 5u);
        const float inv_next = rsqrt(total_next / float(H) + p.eps);
        if (p.next_is_f16 != 0) {
            device half *nr = (device half *)next_out_raw + (size_t)row * (size_t)H;
            for (int i = int(tid); i < H; i += int(tgs)) nr[i] = half(hr[i] * inv_next * next_w[i]);
        } else {
            device bfloat *nr = (device bfloat *)next_out_raw + (size_t)row * (size_t)H;
            for (int i = int(tid); i < H; i += int(tgs)) nr[i] = bfloat(hr[i] * inv_next * next_w[i]);
        }
    }
}

// Fused Q-norm + RoPE, K-norm + RoPE, scaleless V-norm (supports k_eq_v + Proportional RoPE).
// Grid: (nh + 2*nkv, T, 1), TG: (head_dim, 1, 1) (256 or 512).
kernel void g4_qk_norm_rope_v_norm(
    device const void *q_raw        [[buffer(0)]],
    device const void *k_raw        [[buffer(1)]],
    device const void *v_raw        [[buffer(2)]],
    device const float *q_norm_w    [[buffer(3)]],
    device const float *k_norm_w    [[buffer(4)]],
    device float *q_f32             [[buffer(5)]],
    device bfloat *q_bf16           [[buffer(6)]],
    device float *k_f32             [[buffer(7)]],
    device float *v_f32             [[buffer(8)]],
    device const int *pos_buf       [[buffer(9)]],
    constant G4QkNormRopeParams &p  [[buffer(10)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint d                          [[thread_index_in_threadgroup]],
    uint2 tgs                       [[threads_per_threadgroup]])
{
    const int kind_idx = int(tgid.x);
    const int t = int(tgid.y);
    const int hd = p.hd;
    if (int(d) >= hd || t >= p.n_tokens) return;

    const bool is_q = (kind_idx < p.nh);
    const bool is_k = (!is_q && kind_idx < p.nh + p.nkv);
    const int h = is_q ? kind_idx : (is_k ? (kind_idx - p.nh) : (kind_idx - p.nh - p.nkv));
    const int n_h = is_q ? p.nh : p.nkv;
    const size_t el = ((size_t)t * (size_t)n_h + (size_t)h) * (size_t)hd + (size_t)d;

    device const void *src = is_q ? q_raw : (is_k ? k_raw : v_raw);
    const float v = (p.raw_is_f32 != 0)
        ? ((device const float *)src)[el]
        : float(((device const bfloat *)src)[el]);

    threadgroup float red[33];
    const float total_ss = dmlx_tg_sum(v * v, red, d & 31u, d >> 5u, tgs.x >> 5u);
    const float inv = rsqrt(total_ss / float(hd) + p.eps);

    if (!is_q && !is_k) {
        v_f32[el] = v * inv;
        return;
    }

    const float w = is_q ? q_norm_w[d] : k_norm_w[d];
    threadgroup float s_norm[512];
    s_norm[d] = v * inv * w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int half_d = hd >> 1;
    const int di = int(d);
    float out_v = s_norm[d];
    if (di < p.rot_pairs || (di >= half_d && di < half_d + p.rot_pairs)) {
        const int pair = (di < half_d) ? di : (di - half_d);
        const float inv_freq = metal::precise::pow(p.rope_theta, -float(2 * pair) / float(hd));
        const float ang = float(pos_buf[t]) * inv_freq;
        const float cs = metal::precise::cos(ang);
        const float sn = metal::precise::sin(ang);
        const float x0 = s_norm[pair];
        const float x1 = s_norm[pair + half_d];
        out_v = (di < half_d) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
    }

    if (is_q) {
        if (p.write_q_f32 != 0) q_f32[el] = out_v;
        if (p.write_q_bf16 != 0) q_bf16[el] = bfloat(out_v);
    } else {
        k_f32[el] = out_v;
    }
}

kernel void g4_geglu_ew(
    device const void *gate_raw [[buffer(0)]],
    device const void *up_raw   [[buffer(1)]],
    device void *out_raw        [[buffer(2)]],
    constant int &count         [[buffer(3)]],
    constant int &in_is_f32     [[buffer(4)]],
    constant int &out_is_f16    [[buffer(5)]],
    uint gid                    [[thread_position_in_grid]])
{
    if (int(gid) >= count) return;
    const float g = (in_is_f32 != 0) ? ((device const float *)gate_raw)[gid] : float(((device const bfloat *)gate_raw)[gid]);
    const float u = (in_is_f32 != 0) ? ((device const float *)up_raw)[gid] : float(((device const bfloat *)up_raw)[gid]);
    const float c = clamp(0.7978845608028654f * (g + 0.044715f * g * g * g), -15.0f, 15.0f);
    const float res = (0.5f * g * (1.0f + tanh(c))) * u;
    if (out_is_f16 != 0) {
        ((device half *)out_raw)[gid] = half(res);
    } else {
        ((device bfloat *)out_raw)[gid] = bfloat(res);
    }
}

kernel void g4_flash_merge(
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
    float m_max = -1e38f;
    for (int s = 0; s < n_splits; ++s) {
        const float2 ml = part_ml[base + (size_t)s];
        if (ml.y > 0.0f) m_max = max(m_max, ml.x);
    }
    float l_sum = 0.0f;
    float o_sum = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float2 ml = part_ml[base + (size_t)s];
        if (ml.y > 0.0f) {
            const float w = exp(ml.x - m_max);
            l_sum += ml.y * w;
            o_sum += part_o[(base + (size_t)s) * (size_t)head_dim + (size_t)d] * w;
        }
    }
    const float res = (l_sum > 0.0f) ? (o_sum / l_sum) : 0.0f;
    const size_t out_idx = ((size_t)t * (size_t)n_heads + (size_t)h) * (size_t)head_dim + (size_t)d;
    if (out_is_f16 != 0) {
        ((device half *)out_raw)[out_idx] = half(res);
    } else {
        ((device bfloat *)out_raw)[out_idx] = bfloat(res);
    }
}

// KV-shared Split-K FlashDecoding for hd=256 (sliding attention, BF16/Q8_GS32).
// 8 simdgroups x 2 queries = 16 (head, row) queries share 1 cooperative DRAM load
// of BK=4 KV tokens staged in threadgroup memory (16x KV bandwidth reduction).
// Grid: (n_kv_heads, ceil(gqa * L / 16), n_splits), TG: (256, 1, 1).
kernel void g4_tree_flash_split_shared_hd256(
    device const float *q_buf      [[buffer(0)]],
    device const void *k_data_raw  [[buffer(1)]],
    device const bfloat2 *k_meta   [[buffer(2)]],
    device const void *v_data_raw  [[buffer(3)]],
    device const bfloat2 *v_meta   [[buffer(4)]],
    device float *part_o           [[buffer(5)]],
    device float2 *part_ml         [[buffer(6)]],
    device const uint *tree_masks  [[buffer(7)]],
    device const int *depths       [[buffer(8)]],
    constant G4TreeSdpaParams &p   [[buffer(9)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    const int kvh = int(tgid.x);
    const int q_grp = int(tgid.y);
    const int sp = int(tgid.z);
    if (kvh >= p.n_kv_heads || sp >= p.n_splits) return;

    const int gqa = p.n_heads / p.n_kv_heads;
    const int total_q = gqa * p.L;
    const int q_idx_a = q_grp * 16 + int(sg) * 2;
    const int q_idx_b = q_idx_a + 1;
    const bool valid_a = (q_idx_a < total_q);
    const bool valid_b = (q_idx_b < total_q);

    const int t_a = valid_a ? (q_idx_a / gqa) : 0;
    const int h_a = valid_a ? (kvh * gqa + (q_idx_a % gqa)) : 0;
    const int t_b = valid_b ? (q_idx_b / gqa) : 0;
    const int h_b = valid_b ? (kvh * gqa + (q_idx_b % gqa)) : 0;

    const int q_pos_a = valid_a ? (p.start_pos + (p.is_tree ? depths[t_a] : t_a)) : 0;
    const int q_pos_b = valid_b ? (p.start_pos + (p.is_tree ? depths[t_b] : t_b)) : 0;
    const int k_beg_a = p.is_sliding ? max(0, q_pos_a - p.sliding_window + 1) : 0;
    const int k_beg_b = p.is_sliding ? max(0, q_pos_b - p.sliding_window + 1) : 0;
    const uint mask_a = (valid_a && p.is_tree) ? tree_masks[t_a] : 0u;
    const uint mask_b = (valid_b && p.is_tree) ? tree_masks[t_b] : 0u;

    const int tg_k_begin = p.is_sliding ? max(0, p.start_pos - p.sliding_window + 1) : 0;
    const int tg_k_end = p.start_pos + p.L;
    const int k_len = tg_k_end - tg_k_begin;
    const int chunk = (k_len + p.n_splits - 1) / p.n_splits;
    const int s_begin = tg_k_begin + sp * chunk;
    const int s_end = min(tg_k_end, s_begin + chunk);

    const int d0 = int(lane) * 8;
    float4 qa0 = float4(0.0f), qa1 = float4(0.0f);
    float4 qb0 = float4(0.0f), qb1 = float4(0.0f);
    if (valid_a) {
        device const float4 *qha = (device const float4 *)(q_buf + ((size_t)t_a * (size_t)p.n_heads + (size_t)h_a) * 256u + d0);
        qa0 = qha[0] * p.attn_scale;
        qa1 = qha[1] * p.attn_scale;
    }
    if (valid_b) {
        device const float4 *qhb = (device const float4 *)(q_buf + ((size_t)t_b * (size_t)p.n_heads + (size_t)h_b) * 256u + d0);
        qb0 = qhb[0] * p.attn_scale;
        qb1 = qhb[1] * p.attn_scale;
    }

    float4 oa0 = float4(0.0f), oa1 = float4(0.0f);
    float4 ob0 = float4(0.0f), ob1 = float4(0.0f);
    float ma = -1e38f, la = 0.0f;
    float mb = -1e38f, lb = 0.0f;

    threadgroup float ks[4 * 256];
    threadgroup float vs[4 * 256];

    const size_t head_slot_base = (size_t)kvh * (size_t)p.kv_cap;
    device const bfloat *k_bf16 = (device const bfloat *)k_data_raw;
    device const bfloat *v_bf16 = (device const bfloat *)v_data_raw;
    device const uchar *k_q8 = (device const uchar *)k_data_raw;
    device const uchar *v_q8 = (device const uchar *)v_data_raw;
    const int g_tid = int(tid >> 5u);

    for (int kp0 = s_begin; kp0 < s_end; kp0 += 4) {
        const int bk = min(4, s_end - kp0);
        if (p.kv_fmt == 0) {
            for (int b = 0; b < bk; ++b) {
                const int kp = kp0 + b;
                const int slot = p.is_sliding ? (kp % p.kv_cap) : kp;
                const size_t el = (head_slot_base + (size_t)slot) * 256u + (size_t)tid;
                ks[b * 256 + int(tid)] = float(k_bf16[el]);
                vs[b * 256 + int(tid)] = float(v_bf16[el]);
            }
        } else {
            for (int b = 0; b < bk; ++b) {
                const int kp = kp0 + b;
                const int slot = p.is_sliding ? (kp % p.kv_cap) : kp;
                const size_t sidx = head_slot_base + (size_t)slot;
                const size_t sb = sidx * 8u + (size_t)g_tid;
                const size_t el = sidx * 256u + (size_t)tid;
                const bfloat2 ksb = k_meta[sb];
                const bfloat2 vsb = v_meta[sb];
                ks[b * 256 + int(tid)] = fma(float(k_q8[el]), float(ksb.x), float(ksb.y));
                vs[b * 256 + int(tid)] = fma(float(v_q8[el]), float(vsb.x), float(vsb.y));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int b = 0; b < bk; ++b) {
            const int kp = kp0 + b;
            const threadgroup float4 *kt = (const threadgroup float4 *)(ks + b * 256 + d0);
            const threadgroup float4 *vt = (const threadgroup float4 *)(vs + b * 256 + d0);
            const float4 k0 = kt[0], k1 = kt[1];
            const float4 v0 = vt[0], v1 = vt[1];

            if (valid_a && kp >= k_beg_a && (kp < p.start_pos || (p.is_tree ? (((mask_a >> uint(kp - p.start_pos)) & 1u) != 0u) : (kp <= q_pos_a)))) {
                const float sc = simd_sum(dot(qa0, k0) + dot(qa1, k1));
                const float mn = max(ma, sc);
                const float al = exp(ma - mn);
                const float pv = exp(sc - mn);
                la = la * al + pv;
                oa0 = fma(float4(pv), v0, oa0 * al);
                oa1 = fma(float4(pv), v1, oa1 * al);
                ma = mn;
            }
            if (valid_b && kp >= k_beg_b && (kp < p.start_pos || (p.is_tree ? (((mask_b >> uint(kp - p.start_pos)) & 1u) != 0u) : (kp <= q_pos_b)))) {
                const float sc = simd_sum(dot(qb0, k0) + dot(qb1, k1));
                const float mn = max(mb, sc);
                const float al = exp(mb - mn);
                const float pv = exp(sc - mn);
                lb = lb * al + pv;
                ob0 = fma(float4(pv), v0, ob0 * al);
                ob1 = fma(float4(pv), v1, ob1 * al);
                mb = mn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_a) {
        const size_t ps = ((size_t)t_a * (size_t)p.n_heads + (size_t)h_a) * (size_t)p.n_splits + (size_t)sp;
        if (lane == 0u) part_ml[ps] = float2(ma, la);
        device float4 *po4 = (device float4 *)(part_o + ps * 256u + d0);
        po4[0] = oa0;
        po4[1] = oa1;
    }
    if (valid_b) {
        const size_t ps = ((size_t)t_b * (size_t)p.n_heads + (size_t)h_b) * (size_t)p.n_splits + (size_t)sp;
        if (lane == 0u) part_ml[ps] = float2(mb, lb);
        device float4 *po4 = (device float4 *)(part_o + ps * 256u + d0);
        po4[0] = ob0;
        po4[1] = ob1;
    }
}

// KV-shared Split-K FlashDecoding for hd=512 (full attention, BF16/Q8_GS32).
// 8 simdgroups x 1 query = 8 (head, row) queries share 1 cooperative DRAM load
// of BK=2 KV tokens staged in threadgroup memory (8x KV bandwidth reduction, zero spills).
// Grid: (n_kv_heads, ceil(gqa * L / 8), n_splits), TG: (256, 1, 1).
kernel void g4_tree_flash_split_shared_hd512(
    device const float *q_buf      [[buffer(0)]],
    device const void *k_data_raw  [[buffer(1)]],
    device const bfloat2 *k_meta   [[buffer(2)]],
    device const void *v_data_raw  [[buffer(3)]],
    device const bfloat2 *v_meta   [[buffer(4)]],
    device float *part_o           [[buffer(5)]],
    device float2 *part_ml         [[buffer(6)]],
    device const uint *tree_masks  [[buffer(7)]],
    device const int *depths       [[buffer(8)]],
    constant G4TreeSdpaParams &p   [[buffer(9)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    const int kvh = int(tgid.x);
    const int q_grp = int(tgid.y);
    const int sp = int(tgid.z);
    if (kvh >= p.n_kv_heads || sp >= p.n_splits) return;

    const int gqa = p.n_heads / p.n_kv_heads;
    const int total_q = gqa * p.L;
    const int q_idx = q_grp * 8 + int(sg);
    const bool valid = (q_idx < total_q);

    const int t_idx = valid ? (q_idx / gqa) : 0;
    const int h = valid ? (kvh * gqa + (q_idx % gqa)) : 0;
    const int q_pos = valid ? (p.start_pos + (p.is_tree ? depths[t_idx] : t_idx)) : 0;
    const int k_beg = p.is_sliding ? max(0, q_pos - p.sliding_window + 1) : 0;
    const uint mask = (valid && p.is_tree) ? tree_masks[t_idx] : 0u;

    const int tg_k_begin = p.is_sliding ? max(0, p.start_pos - p.sliding_window + 1) : 0;
    const int tg_k_end = p.start_pos + p.L;
    const int k_len = tg_k_end - tg_k_begin;
    const int chunk = (k_len + p.n_splits - 1) / p.n_splits;
    const int s_begin = tg_k_begin + sp * chunk;
    const int s_end = min(tg_k_end, s_begin + chunk);

    const int d0 = int(lane) * 16;
    float4 q0 = float4(0.0f), q1 = float4(0.0f), q2 = float4(0.0f), q3 = float4(0.0f);
    if (valid) {
        device const float4 *qh = (device const float4 *)(q_buf + ((size_t)t_idx * (size_t)p.n_heads + (size_t)h) * 512u + d0);
        q0 = qh[0] * p.attn_scale;
        q1 = qh[1] * p.attn_scale;
        q2 = qh[2] * p.attn_scale;
        q3 = qh[3] * p.attn_scale;
    }

    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
    float m_i = -1e38f, l_i = 0.0f;

    threadgroup float ks[2 * 512];
    threadgroup float vs[2 * 512];

    const size_t head_slot_base = (size_t)kvh * (size_t)p.kv_cap;
    device const bfloat *k_bf16 = (device const bfloat *)k_data_raw;
    device const bfloat *v_bf16 = (device const bfloat *)v_data_raw;
    device const uchar *k_q8 = (device const uchar *)k_data_raw;
    device const uchar *v_q8 = (device const uchar *)v_data_raw;

    const int lb_idx = int(tid >> 7u);          // 0 or 1
    const int ld_off = int((tid & 127u) << 2u); // 0, 4, ..., 508
    const int lg_idx = ld_off >> 5;             // 0..15

    for (int kp0 = s_begin; kp0 < s_end; kp0 += 2) {
        const int bk = min(2, s_end - kp0);
        if (lb_idx < bk) {
            const int kp = kp0 + lb_idx;
            const int slot = p.is_sliding ? (kp % p.kv_cap) : kp;
            const size_t sidx = head_slot_base + (size_t)slot;
            const size_t el = sidx * 512u + (size_t)ld_off;
            threadgroup float4 *kdst = (threadgroup float4 *)(ks + lb_idx * 512 + ld_off);
            threadgroup float4 *vdst = (threadgroup float4 *)(vs + lb_idx * 512 + ld_off);
            if (p.kv_fmt == 0) {
                *kdst = float4(*((device const bfloat4 *)(k_bf16 + el)));
                *vdst = float4(*((device const bfloat4 *)(v_bf16 + el)));
            } else {
                const size_t sb = sidx * 16u + (size_t)lg_idx;
                const bfloat2 ksb = k_meta[sb];
                const bfloat2 vsb = v_meta[sb];
                *kdst = fma(float4(*((device const uchar4 *)(k_q8 + el))), float(ksb.x), float(ksb.y));
                *vdst = fma(float4(*((device const uchar4 *)(v_q8 + el))), float(vsb.x), float(vsb.y));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid) {
            for (int b = 0; b < bk; ++b) {
                const int kp = kp0 + b;
                if (kp < k_beg) continue;
                if (kp >= p.start_pos) {
                    if (p.is_tree) {
                        if (((mask >> uint(kp - p.start_pos)) & 1u) == 0u) continue;
                    } else if (kp > q_pos) {
                        continue;
                    }
                }
                const threadgroup float4 *kt = (const threadgroup float4 *)(ks + b * 512 + d0);
                const threadgroup float4 *vt = (const threadgroup float4 *)(vs + b * 512 + d0);
                const float dot_p = dot(q0, kt[0]) + dot(q1, kt[1]) + dot(q2, kt[2]) + dot(q3, kt[3]);
                const float sc = simd_sum(dot_p);
                const float mn = max(m_i, sc);
                const float al = exp(m_i - mn);
                const float pv = exp(sc - mn);
                l_i = l_i * al + pv;
                o0 = fma(float4(pv), vt[0], o0 * al);
                o1 = fma(float4(pv), vt[1], o1 * al);
                o2 = fma(float4(pv), vt[2], o2 * al);
                o3 = fma(float4(pv), vt[3], o3 * al);
                m_i = mn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid) {
        const size_t ps = ((size_t)t_idx * (size_t)p.n_heads + (size_t)h) * (size_t)p.n_splits + (size_t)sp;
        if (lane == 0u) part_ml[ps] = float2(m_i, l_i);
        device float4 *po4 = (device float4 *)(part_o + ps * 512u + d0);
        po4[0] = o0;
        po4[1] = o1;
        po4[2] = o2;
        po4[3] = o3;
    }
}

// Hardware MMA Split-K FlashDecoding for hd=256 (n_tokens <= 16, k_len >= 128, BF16/Q8_GS32).
// BK=16 with register-preloaded Q and bfloat->float MMA for QK^T; all GQA heads x 8 query rows
// share 1 cooperative K/V load per 16 KV tokens (16x fewer DRAM reads & 16x fewer barriers).
// Grid: (n_kv_heads * ceil(gqa/8), ceil(L/8), n_splits), TG: (min(gqa, 8) * 32, 1, 1).
kernel void g4_tree_sdpa_split_mma_hd256(
    device const float *q_buf      [[buffer(0)]],
    device const void *k_data_raw  [[buffer(1)]],
    device const bfloat2 *k_meta   [[buffer(2)]],
    device const void *v_data_raw  [[buffer(3)]],
    device const bfloat2 *v_meta   [[buffer(4)]],
    device float *part_o           [[buffer(5)]],
    device float2 *part_ml         [[buffer(6)]],
    device const uint *tree_masks  [[buffer(7)]],
    device const int *depths       [[buffer(8)]],
    constant G4TreeSdpaParams &p   [[buffer(9)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    constexpr uint BK = 16u;
    constexpr uint HD = 256u;
    constexpr uint DF = 32u;
    constexpr uint KT = 2u;
    constexpr uint LDK = 264u;
    constexpr uint TOTAL_V4 = BK * 64u;

    const uint gqa = uint(p.n_heads / p.n_kv_heads);
    const uint sg_per_tg = min(gqa, 8u);
    const uint sg_groups = (gqa + 7u) / 8u;
    const uint nt = sg_per_tg * 32u;
    const uint kvh = tgid.x / sg_groups;
    const uint grp = tgid.x % sg_groups;
    const uint row0 = tgid.y * 8u;
    const uint sp = tgid.z;
    if (kvh >= uint(p.n_kv_heads) || int(row0) >= p.L || int(sp) >= p.n_splits) return;

    const uint h = kvh * gqa + grp * sg_per_tg + sg;
    const bool head_ok = (h < (kvh + 1u) * gqa) && (int(h) < p.n_heads);
    const uint h_clamped = min(h, uint(p.n_heads - 1));
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    const uint row = row0 + fm;
    const bool row_ok = (int(row) < p.L) && head_ok;
    const uint r_clamped = min(row, uint(p.L - 1));

    const int q_pos = p.start_pos + (p.is_tree ? depths[r_clamped] : int(r_clamped));
    const int k_beg = p.is_sliding ? max(0, q_pos - p.sliding_window + 1) : 0;
    const uint mask = p.is_tree ? tree_masks[r_clamped] : 0u;

    const int tg_k_begin = p.is_sliding ? max(0, p.start_pos - p.sliding_window + 1) : 0;
    const int tg_k_end = p.start_pos + p.L;
    const int k_len = tg_k_end - tg_k_begin;
    const int chunk = (k_len + p.n_splits - 1) / p.n_splits;
    const int s_begin = tg_k_begin + int(sp) * chunk;
    const int s_end = min(tg_k_end, s_begin + chunk);

    device const float *qrow = q_buf + ((size_t)r_clamped * (size_t)p.n_heads + (size_t)h_clamped) * 256u + fn;
    bfloat2 q_reg[DF];
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < DF; ++d) {
        q_reg[d] = row_ok ? bfloat2(bfloat(qrow[d * 8u]), bfloat(qrow[d * 8u + 1u])) : bfloat2(bfloat(0.0f));
    }

    simdgroup_matrix<float, 8, 8> of[DF];
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < DF; ++d) of[d] = simdgroup_matrix<float, 8, 8>(0.0f);
    float m = -1e38f;
    float l = 0.0f;

    threadgroup bfloat ks[BK * LDK];
    threadgroup bfloat vs[BK * LDK];

    const size_t head_slot_base = (size_t)kvh * (size_t)p.kv_cap;
    device const bfloat *k_bf16 = (device const bfloat *)k_data_raw;
    device const bfloat *v_bf16 = (device const bfloat *)v_data_raw;
    device const uchar *k_q8 = (device const uchar *)k_data_raw;
    device const uchar *v_q8 = (device const uchar *)v_data_raw;
    const float scale_log2 = p.attn_scale * 1.4426950408889634f;

    for (int j0 = s_begin; j0 < s_end; j0 += int(BK)) {
        for (uint i = tid; i < TOTAL_V4; i += nt) {
            const uint r = i >> 6u;
            const uint c4 = (i & 63u) << 2u;
            const int kp = j0 + int(r);
            bfloat4 kv4 = bfloat4(bfloat(0.0f));
            bfloat4 vv4 = bfloat4(bfloat(0.0f));
            if (kp < s_end) {
                const int slot = p.is_sliding ? (kp % p.kv_cap) : kp;
                const size_t sidx = head_slot_base + (size_t)slot;
                const size_t el = sidx * 256u + (size_t)c4;
                if (p.kv_fmt == 0) {
                    kv4 = *((device const bfloat4 *)(k_bf16 + el));
                    vv4 = *((device const bfloat4 *)(v_bf16 + el));
                } else {
                    const size_t sb = sidx * 8u + (size_t)(c4 >> 5u);
                    const bfloat2 ksb = k_meta[sb];
                    const bfloat2 vsb = v_meta[sb];
                    const uchar4 kq = *((device const uchar4 *)(k_q8 + el));
                    const uchar4 vq = *((device const uchar4 *)(v_q8 + el));
                    const float ks_s = float(ksb.x), ks_b = float(ksb.y);
                    const float vs_s = float(vsb.x), vs_b = float(vsb.y);
                    kv4 = bfloat4(bfloat(float(kq[0])*ks_s+ks_b), bfloat(float(kq[1])*ks_s+ks_b),
                                  bfloat(float(kq[2])*ks_s+ks_b), bfloat(float(kq[3])*ks_s+ks_b));
                    vv4 = bfloat4(bfloat(float(vq[0])*vs_s+vs_b), bfloat(float(vq[1])*vs_s+vs_b),
                                  bfloat(float(vq[2])*vs_s+vs_b), bfloat(float(vq[3])*vs_s+vs_b));
                }
            }
            *((threadgroup bfloat4 *)(ks + r * LDK + c4)) = kv4;
            *((threadgroup bfloat4 *)(vs + r * LDK + c4)) = vv4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> sf[KT];
        sf[0] = simdgroup_matrix<float, 8, 8>(0.0f);
        sf[1] = simdgroup_matrix<float, 8, 8>(0.0f);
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
                const int kp = j0 + int(t * 8u + fn + e);
                const bool vis = row_ok && (kp < s_end) && (kp >= k_beg) &&
                    (kp < p.start_pos || (p.is_tree ? (((mask >> uint(kp - p.start_pos)) & 1u) != 0u) : (kp <= q_pos)));
                const float s = vis ? (sf[t].thread_elements()[e] * scale_log2) : -INFINITY;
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
        const size_t ps = ((size_t)row * (size_t)p.n_heads + (size_t)h) * (size_t)p.n_splits + (size_t)sp;
        if (fn == 0u) part_ml[ps] = float2(m > -1e30f ? (m * 0.6931471805599453f) : -1e38f, l);
        device float *po = part_o + ps * 256u + fn;
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < DF; ++d) {
            po[d * 8u + 0u] = of[d].thread_elements()[0];
            po[d * 8u + 1u] = of[d].thread_elements()[1];
        }
    }
}

// Hardware MMA Split-K FlashDecoding for hd=512 (n_tokens <= 16, k_len >= 128, BF16/Q8_GS32).
// 8 simdgroups = 4 Q heads x 2 head_dim halves x 8 query rows (32 queries share 1 K/V load).
// Grid: (n_kv_heads * ceil(gqa/4), ceil(L/8), n_splits), TG: (min(gqa, 4) * 2 * 32, 1, 1).
kernel void g4_tree_sdpa_split_mma_hd512(
    device const float *q_buf      [[buffer(0)]],
    device const void *k_data_raw  [[buffer(1)]],
    device const bfloat2 *k_meta   [[buffer(2)]],
    device const void *v_data_raw  [[buffer(3)]],
    device const bfloat2 *v_meta   [[buffer(4)]],
    device float *part_o           [[buffer(5)]],
    device float2 *part_ml         [[buffer(6)]],
    device const uint *tree_masks  [[buffer(7)]],
    device const int *depths       [[buffer(8)]],
    constant G4TreeSdpaParams &p   [[buffer(9)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    constexpr uint BK = 16u;
    constexpr uint HD = 512u;
    constexpr uint DF_HALF = 32u;
    constexpr uint KT = 2u;
    constexpr uint LDK = 520u;
    constexpr uint TOTAL_V4 = BK * 128u;

    const uint gqa = uint(p.n_heads / p.n_kv_heads);
    const uint heads_per_tg = min(gqa, 4u);
    const uint head_groups = (gqa + 3u) / 4u;
    const uint nt = heads_per_tg * 2u * 32u;

    const uint kvh = tgid.x / head_groups;
    const uint grp = tgid.x % head_groups;
    const uint row0 = tgid.y * 8u;
    const uint sp = tgid.z;
    if (kvh >= uint(p.n_kv_heads) || int(row0) >= p.L || int(sp) >= p.n_splits) return;

    const uint local_h = sg >> 1u;
    const uint sg_half = sg & 1u;
    const uint d_off = sg_half * 256u;
    const uint h = kvh * gqa + grp * heads_per_tg + local_h;
    const bool head_ok = (h < (kvh + 1u) * gqa) && (int(h) < p.n_heads);
    const uint h_clamped = min(h, uint(p.n_heads - 1));
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    const uint row = row0 + fm;
    const bool row_ok = (int(row) < p.L) && head_ok;
    const uint r_clamped = min(row, uint(p.L - 1));

    const int q_pos = p.start_pos + (p.is_tree ? depths[r_clamped] : int(r_clamped));
    const int k_beg = p.is_sliding ? max(0, q_pos - p.sliding_window + 1) : 0;
    const uint mask = p.is_tree ? tree_masks[r_clamped] : 0u;

    const int tg_k_begin = p.is_sliding ? max(0, p.start_pos - p.sliding_window + 1) : 0;
    const int tg_k_end = p.start_pos + p.L;
    const int k_len = tg_k_end - tg_k_begin;
    const int chunk = (k_len + p.n_splits - 1) / p.n_splits;
    const int s_begin = tg_k_begin + int(sp) * chunk;
    const int s_end = min(tg_k_end, s_begin + chunk);

    device const float *qrow = q_buf + ((size_t)r_clamped * (size_t)p.n_heads + (size_t)h_clamped) * 512u + d_off + fn;
    bfloat2 q_reg[DF_HALF];
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < DF_HALF; ++d) {
        q_reg[d] = row_ok ? bfloat2(bfloat(qrow[d * 8u]), bfloat(qrow[d * 8u + 1u])) : bfloat2(bfloat(0.0f));
    }

    simdgroup_matrix<float, 8, 8> of[DF_HALF];
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < DF_HALF; ++d) of[d] = simdgroup_matrix<float, 8, 8>(0.0f);
    float m = -1e38f;
    float l = 0.0f;

    threadgroup bfloat kv_s[BK * LDK];
    threadgroup float2 s_red[4][2][2][32];

    const size_t head_slot_base = (size_t)kvh * (size_t)p.kv_cap;
    device const bfloat *k_bf16 = (device const bfloat *)k_data_raw;
    device const bfloat *v_bf16 = (device const bfloat *)v_data_raw;
    device const uchar *k_q8 = (device const uchar *)k_data_raw;
    device const uchar *v_q8 = (device const uchar *)v_data_raw;
    const float scale_log2 = p.attn_scale * 1.4426950408889634f;

    for (int j0 = s_begin; j0 < s_end; j0 += int(BK)) {
        for (uint i = tid; i < TOTAL_V4; i += nt) {
            const uint r = i >> 7u;
            const uint c4 = (i & 127u) << 2u;
            const int kp = j0 + int(r);
            bfloat4 kv4 = bfloat4(bfloat(0.0f));
            if (kp < s_end) {
                const int slot = p.is_sliding ? (kp % p.kv_cap) : kp;
                const size_t sidx = head_slot_base + (size_t)slot;
                const size_t el = sidx * 512u + (size_t)c4;
                if (p.kv_fmt == 0) {
                    kv4 = *((device const bfloat4 *)(k_bf16 + el));
                } else {
                    const size_t sb = sidx * 16u + (size_t)(c4 >> 5u);
                    const bfloat2 ksb = k_meta[sb];
                    const uchar4 kq = *((device const uchar4 *)(k_q8 + el));
                    const float ks_s = float(ksb.x), ks_b = float(ksb.y);
                    kv4 = bfloat4(bfloat(float(kq[0])*ks_s+ks_b), bfloat(float(kq[1])*ks_s+ks_b),
                                  bfloat(float(kq[2])*ks_s+ks_b), bfloat(float(kq[3])*ks_s+ks_b));
                }
            }
            *((threadgroup bfloat4 *)(kv_s + r * LDK + c4)) = kv4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> sf[KT];
        sf[0] = simdgroup_matrix<float, 8, 8>(0.0f);
        sf[1] = simdgroup_matrix<float, 8, 8>(0.0f);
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
        s_red[local_h][sg_half][0][lane] = float2(sf[0].thread_elements()[0], sf[0].thread_elements()[1]);
        s_red[local_h][sg_half][1][lane] = float2(sf[1].thread_elements()[0], sf[1].thread_elements()[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tmax = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) {
            const float2 sum_t = s_red[local_h][0][t][lane] + s_red[local_h][1][t][lane];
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
            const int kp = j0 + int(r);
            bfloat4 vv4 = bfloat4(bfloat(0.0f));
            if (kp < s_end) {
                const int slot = p.is_sliding ? (kp % p.kv_cap) : kp;
                const size_t sidx = head_slot_base + (size_t)slot;
                const size_t el = sidx * 512u + (size_t)c4;
                if (p.kv_fmt == 0) {
                    vv4 = *((device const bfloat4 *)(v_bf16 + el));
                } else {
                    const size_t sb = sidx * 16u + (size_t)(c4 >> 5u);
                    const bfloat2 vsb = v_meta[sb];
                    const uchar4 vq = *((device const uchar4 *)(v_q8 + el));
                    const float vs_s = float(vsb.x), vs_b = float(vsb.y);
                    vv4 = bfloat4(bfloat(float(vq[0])*vs_s+vs_b), bfloat(float(vq[1])*vs_s+vs_b),
                                  bfloat(float(vq[2])*vs_s+vs_b), bfloat(float(vq[3])*vs_s+vs_b));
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
        const size_t ps = ((size_t)row * (size_t)p.n_heads + (size_t)h) * (size_t)p.n_splits + (size_t)sp;
        if (sg_half == 0u && fn == 0u) part_ml[ps] = float2(m > -1e30f ? (m * 0.6931471805599453f) : -1e38f, l);
        device float *po = part_o + ps * 512u + d_off + fn;
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < DF_HALF; ++d) {
            po[d * 8u + 0u] = of[d].thread_elements()[0];
            po[d * 8u + 1u] = of[d].thread_elements()[1];
        }
    }
}

// Branched tree FlashDecoding Stage 1 (supports BF16, Q4_GS32, Q8_GS32 and hd <= 512).
kernel void g4_tree_flash_split(
    device const float *q_buf      [[buffer(0)]],
    device const void *k_data_raw  [[buffer(1)]],
    device const bfloat2 *k_meta   [[buffer(2)]],
    device const void *v_data_raw  [[buffer(3)]],
    device const bfloat2 *v_meta   [[buffer(4)]],
    device float *part_o           [[buffer(5)]],
    device float2 *part_ml         [[buffer(6)]],
    device const uint *tree_masks  [[buffer(7)]],
    device const int *depths       [[buffer(8)]],
    constant G4TreeSdpaParams &p   [[buffer(9)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    const int h = int(tgid.x);
    const int t_idx = int(tgid.y);
    const int sp = int(tgid.z);
    if (h >= p.n_heads || t_idx >= p.L || sp >= 8) return;

    const int q_pos = p.start_pos + depths[t_idx];
    const int k_begin = p.is_sliding ? max(0, q_pos - p.sliding_window + 1) : 0;
    const int k_end = p.start_pos + p.L;
    const int k_len = k_end - k_begin;
    const int chunk = (k_len + 7) >> 3;
    const int s_begin = k_begin + sp * chunk;
    const int s_end = min(k_end, s_begin + chunk);

    const size_t part_slot = ((size_t)t_idx * (size_t)p.n_heads + (size_t)h) * 8u + (size_t)sp;
    device float *po = part_o + part_slot * (size_t)p.head_dim;
    const int n_groups = p.head_dim >> 5;

    if (s_begin >= s_end) {
        if (lane == 0u) part_ml[part_slot] = float2(-1e38f, 0.0f);
        for (int g = 0; g < n_groups; ++g) po[(g << 5) + int(lane)] = 0.0f;
        return;
    }

    const int kvh = h / (p.n_heads / p.n_kv_heads);
    const uint mask = tree_masks[t_idx];
    const size_t head_slot_base = (size_t)kvh * (size_t)p.kv_cap;
    device const bfloat *k_bf16 = (device const bfloat *)k_data_raw;
    device const bfloat *v_bf16 = (device const bfloat *)v_data_raw;
    device const uchar *k_q8 = (device const uchar *)k_data_raw;
    device const uchar *v_q8 = (device const uchar *)v_data_raw;
    device const uint *k_q4 = (device const uint *)k_data_raw;
    device const uint *v_q4 = (device const uint *)v_data_raw;

    // Register-resident vec4 fast path for hd in {128, 256, 512} (BF16 and Q8_GS32).
    // Avoids dynamic-bound array stack spilling and reads one (scale, bias) per lane.
    if ((p.kv_fmt == 0 || p.kv_fmt == 2) && (p.head_dim == 128 || p.head_dim == 256 || p.head_dim == 512)) {
        const int v_per_lane = p.head_dim >> 7;
        const int d0 = int(lane) * (v_per_lane * 4);
        const int g = d0 >> 5;
        device const float4 *qh4 = (device const float4 *)(q_buf + ((size_t)t_idx * (size_t)p.n_heads + (size_t)h) * (size_t)p.head_dim + d0);
        const float4 q0 = qh4[0] * p.attn_scale;
        const float4 q1 = (v_per_lane >= 2) ? (qh4[1] * p.attn_scale) : float4(0.0f);
        const float4 q2 = (v_per_lane == 4) ? (qh4[2] * p.attn_scale) : float4(0.0f);
        const float4 q3 = (v_per_lane == 4) ? (qh4[3] * p.attn_scale) : float4(0.0f);
        float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

        float m_i = -1e38f;
        float l_i = 0.0f;
        if (p.kv_fmt == 0) {
            for (int kp = s_begin; kp < s_end; ++kp) {
                if (kp >= p.start_pos) {
                    const uint bit = uint(kp - p.start_pos);
                    if (((mask >> bit) & 1u) == 0u) continue;
                }
                const int slot = p.is_sliding ? (kp % p.kv_cap) : kp;
                const size_t el_off = (head_slot_base + (size_t)slot) * (size_t)p.head_dim + (size_t)d0;
                device const bfloat4 *kc4 = (device const bfloat4 *)(k_bf16 + el_off);
                float dot_p = dot(q0, float4(kc4[0]));
                if (v_per_lane >= 2) dot_p += dot(q1, float4(kc4[1]));
                if (v_per_lane == 4) {
                    dot_p += dot(q2, float4(kc4[2])) + dot(q3, float4(kc4[3]));
                }
                const float sc = simd_sum(dot_p);
                const float m_new = max(m_i, sc);
                const float alpha = exp(m_i - m_new);
                const float pv = exp(sc - m_new);
                l_i = l_i * alpha + pv;
                device const bfloat4 *vc4 = (device const bfloat4 *)(v_bf16 + el_off);
                o0 = fma(float4(pv), float4(vc4[0]), o0 * alpha);
                if (v_per_lane >= 2) o1 = fma(float4(pv), float4(vc4[1]), o1 * alpha);
                if (v_per_lane == 4) {
                    o2 = fma(float4(pv), float4(vc4[2]), o2 * alpha);
                    o3 = fma(float4(pv), float4(vc4[3]), o3 * alpha);
                }
                m_i = m_new;
            }
        } else {
            for (int kp = s_begin; kp < s_end; ++kp) {
                if (kp >= p.start_pos) {
                    const uint bit = uint(kp - p.start_pos);
                    if (((mask >> bit) & 1u) == 0u) continue;
                }
                const int slot = p.is_sliding ? (kp % p.kv_cap) : kp;
                const size_t slot_idx = head_slot_base + (size_t)slot;
                const size_t sb_idx = slot_idx * (size_t)n_groups + (size_t)g;
                const size_t q8_off = slot_idx * (size_t)p.head_dim + (size_t)d0;
                const bfloat2 ksb = k_meta[sb_idx];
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
                const bfloat2 vsb = v_meta[sb_idx];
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

    device const float *qh = q_buf + ((size_t)t_idx * (size_t)p.n_heads + (size_t)h) * (size_t)p.head_dim;

    float q_reg[16];
    float o_reg[16];
    for (int g = 0; g < n_groups; ++g) {
        q_reg[g] = qh[(g << 5) + int(lane)] * p.attn_scale;
        o_reg[g] = 0.0f;
    }

    const uint word_idx = lane >> 3u;
    const uint nib_shift = (lane & 7u) << 2u;

    float m_i = -1e38f;
    float l_i = 0.0f;
    for (int kp = s_begin; kp < s_end; ++kp) {
        if (kp >= p.start_pos) {
            const uint bit = uint(kp - p.start_pos);
            if (((mask >> bit) & 1u) == 0u) continue;
        }
        const int slot = p.is_sliding ? (kp % p.kv_cap) : kp;
        const size_t slot_idx = head_slot_base + (size_t)slot;
        float dot_p = 0.0f;
        if (p.kv_fmt == 0) {
            device const bfloat *kc = k_bf16 + slot_idx * (size_t)p.head_dim;
            for (int g = 0; g < n_groups; ++g) dot_p += q_reg[g] * float(kc[(g << 5) + int(lane)]);
        } else if (p.kv_fmt == 2) {
            const size_t sb_off = slot_idx * (size_t)n_groups;
            const size_t q8_off = slot_idx * (size_t)p.head_dim;
            for (int g = 0; g < n_groups; ++g) {
                const bfloat2 ksb = k_meta[sb_off + (size_t)g];
                const float kf = float(k_q8[q8_off + (size_t)((g << 5) + int(lane))]) * float(ksb.x) + float(ksb.y);
                dot_p += q_reg[g] * kf;
            }
        } else {
            const size_t sb_off = slot_idx * (size_t)n_groups;
            const size_t q4_off = sb_off * 4u;
            for (int g = 0; g < n_groups; ++g) {
                const bfloat2 ksb = k_meta[sb_off + (size_t)g];
                const uint kw = k_q4[q4_off + (size_t)(g * 4) + word_idx];
                const float kf = float((kw >> nib_shift) & 0xFu) * float(ksb.x) + float(ksb.y);
                dot_p += q_reg[g] * kf;
            }
        }
        const float sc = simd_sum(dot_p);
        const float m_new = max(m_i, sc);
        const float alpha = exp(m_i - m_new);
        const float pv = exp(sc - m_new);
        l_i = l_i * alpha + pv;
        if (p.kv_fmt == 0) {
            device const bfloat *vc = v_bf16 + slot_idx * (size_t)p.head_dim;
            for (int g = 0; g < n_groups; ++g) o_reg[g] = o_reg[g] * alpha + pv * float(vc[(g << 5) + int(lane)]);
        } else if (p.kv_fmt == 2) {
            const size_t sb_off = slot_idx * (size_t)n_groups;
            const size_t q8_off = slot_idx * (size_t)p.head_dim;
            for (int g = 0; g < n_groups; ++g) {
                const bfloat2 vsb = v_meta[sb_off + (size_t)g];
                const float vf = float(v_q8[q8_off + (size_t)((g << 5) + int(lane))]) * float(vsb.x) + float(vsb.y);
                o_reg[g] = o_reg[g] * alpha + pv * vf;
            }
        } else {
            const size_t sb_off = slot_idx * (size_t)n_groups;
            const size_t q4_off = sb_off * 4u;
            for (int g = 0; g < n_groups; ++g) {
                const bfloat2 vsb = v_meta[sb_off + (size_t)g];
                const uint vw = v_q4[q4_off + (size_t)(g * 4) + word_idx];
                const float vf = float((vw >> nib_shift) & 0xFu) * float(vsb.x) + float(vsb.y);
                o_reg[g] = o_reg[g] * alpha + pv * vf;
            }
        }
        m_i = m_new;
    }

    if (lane == 0u) part_ml[part_slot] = float2(m_i, l_i);
    for (int g = 0; g < n_groups; ++g) po[(g << 5) + int(lane)] = o_reg[g];
}

// Stage one KV plane at a time through threadgroup memory (17 KB total for hd<=512)
// so tree compaction uses zero thread-local arrays and avoids Metal AIR bfloat2
// dynamic-array stack-spill miscompilations across barriers on Q8/Q4 metadata.
inline void g4_commit_tree_kv_body(
    device void *k_data_raw,
    device bfloat2 *k_meta,
    device void *v_data_raw,
    device bfloat2 *v_meta,
    device const int *acc_path,
    constant G4CommitKvParams &p,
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
    threadgroup ushort *tg_u16 = (threadgroup ushort *)tg_u32;
    threadgroup uchar *tg_u8 = (threadgroup uchar *)tg_u32;

    for (int plane = 0; plane < 2; ++plane) {
        device void *data_raw = (plane == 0) ? k_data_raw : v_data_raw;
        device uint *meta_u32 = (device uint *)((plane == 0) ? k_meta : v_meta);

        if (p.kv_fmt == 0) {
            device ushort *buf = (device ushort *)data_raw;
            if (valid_d) {
                for (int i = 0; i < acc_len; ++i) {
                    const int src_p = p.start_pos + acc_path[i];
                    const int s_slot = p.is_sliding ? (src_p % p.kv_cap) : src_p;
                    tg_u16[(size_t)i * (size_t)p.head_dim + (size_t)d] =
                        buf[(head_slot_base + (size_t)s_slot) * (size_t)p.head_dim + (size_t)d];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
            if (valid_d) {
                for (int i = 0; i < acc_len; ++i) {
                    const int dst_p = p.start_pos + i;
                    const int d_slot = p.is_sliding ? (dst_p % p.kv_cap) : dst_p;
                    buf[(head_slot_base + (size_t)d_slot) * (size_t)p.head_dim + (size_t)d] =
                        tg_u16[(size_t)i * (size_t)p.head_dim + (size_t)d];
                }
            }
        } else if (p.kv_fmt == 2) {
            device uchar *buf = (device uchar *)data_raw;
            const bool do_meta = valid_d && ((d & 31u) == 0u);
            const int g = int(d >> 5u);
            if (valid_d) {
                for (int i = 0; i < acc_len; ++i) {
                    const int src_p = p.start_pos + acc_path[i];
                    const int s_slot = p.is_sliding ? (src_p % p.kv_cap) : src_p;
                    const size_t s_idx = head_slot_base + (size_t)s_slot;
                    tg_u8[(size_t)i * (size_t)p.head_dim + (size_t)d] =
                        buf[s_idx * (size_t)p.head_dim + (size_t)d];
                    if (do_meta) {
                        tg_meta[(size_t)i * (size_t)n_groups + (size_t)g] =
                            meta_u32[s_idx * (size_t)n_groups + (size_t)g];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
            if (valid_d) {
                for (int i = 0; i < acc_len; ++i) {
                    const int dst_p = p.start_pos + i;
                    const int d_slot = p.is_sliding ? (dst_p % p.kv_cap) : dst_p;
                    const size_t d_idx = head_slot_base + (size_t)d_slot;
                    buf[d_idx * (size_t)p.head_dim + (size_t)d] =
                        tg_u8[(size_t)i * (size_t)p.head_dim + (size_t)d];
                    if (do_meta) {
                        meta_u32[d_idx * (size_t)n_groups + (size_t)g] =
                            tg_meta[(size_t)i * (size_t)n_groups + (size_t)g];
                    }
                }
            }
        } else {
            const int n_words = p.head_dim >> 3;
            device uint *buf = (device uint *)data_raw;
            const bool do_word = (int(d) < n_words);
            const bool do_meta = (int(d) < n_groups);
            for (int i = 0; i < acc_len; ++i) {
                const int src_p = p.start_pos + acc_path[i];
                const int s_slot = p.is_sliding ? (src_p % p.kv_cap) : src_p;
                const size_t s_idx = head_slot_base + (size_t)s_slot;
                if (do_word) {
                    tg_u32[(size_t)i * (size_t)n_words + (size_t)d] =
                        buf[s_idx * (size_t)n_words + (size_t)d];
                }
                if (do_meta) {
                    tg_meta[(size_t)i * (size_t)n_groups + (size_t)d] =
                        meta_u32[s_idx * (size_t)n_groups + (size_t)d];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
            for (int i = 0; i < acc_len; ++i) {
                const int dst_p = p.start_pos + i;
                const int d_slot = p.is_sliding ? (dst_p % p.kv_cap) : dst_p;
                const size_t d_idx = head_slot_base + (size_t)d_slot;
                if (do_word) {
                    buf[d_idx * (size_t)n_words + (size_t)d] =
                        tg_u32[(size_t)i * (size_t)n_words + (size_t)d];
                }
                if (do_meta) {
                    meta_u32[d_idx * (size_t)n_groups + (size_t)d] =
                        tg_meta[(size_t)i * (size_t)n_groups + (size_t)d];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Hazard-free tree KV compaction on GPU (BF16 / Q4_GS32 / Q8_GS32).
// Grid: (n_kv_heads, 1, 1), TG: (head_dim, 1, 1).
kernel void g4_commit_tree_kv(
    device void *k_data_raw       [[buffer(0)]],
    device bfloat2 *k_meta        [[buffer(1)]],
    device void *v_data_raw       [[buffer(2)]],
    device bfloat2 *v_meta        [[buffer(3)]],
    device const int *acc_path    [[buffer(4)]],
    constant G4CommitKvParams &p  [[buffer(5)]],
    uint kvh                      [[threadgroup_position_in_grid]],
    uint d                        [[thread_index_in_threadgroup]])
{
    threadgroup uint tg_u32[16 * 256];
    threadgroup uint tg_meta[16 * 16];
    g4_commit_tree_kv_body(k_data_raw, k_meta, v_data_raw, v_meta, acc_path, p, min(p.acc_len, 16), kvh, d, tg_u32, tg_meta);
}

// Single-CB GPU-chained tree KV compaction (early-exits when acc_meta[1] != 0 sequential).
kernel void g4_commit_tree_kv_gpu(
    device void *k_data_raw       [[buffer(0)]],
    device bfloat2 *k_meta        [[buffer(1)]],
    device void *v_data_raw       [[buffer(2)]],
    device bfloat2 *v_meta        [[buffer(3)]],
    device const int *acc_path    [[buffer(4)]],
    constant G4CommitKvParams &p  [[buffer(5)]],
    device const uint *acc_meta   [[buffer(6)]], // [0]=acc_len, [1]=is_seq
    uint kvh                      [[threadgroup_position_in_grid]],
    uint d                        [[thread_index_in_threadgroup]])
{
    if (acc_meta[1] != 0u) return;
    threadgroup uint tg_u32[16 * 256];
    threadgroup uint tg_meta[16 * 16];
    g4_commit_tree_kv_body(k_data_raw, k_meta, v_data_raw, v_meta, acc_path, p, min(int(acc_meta[0]), 16), kvh, d, tg_u32, tg_meta);
}

kernel void g4_logit_softcap_f32(
    device float *logits     [[buffer(0)]],
    constant int &count      [[buffer(1)]],
    constant float &cap      [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]])
{
    if (int(gid) >= count) return;
    logits[gid] = cap * tanh(logits[gid] / cap);
}

kernel void g4_f32_linear(
    device const void *x_raw [[buffer(0)]],
    device const float *w    [[buffer(1)]],
    device void *y_raw       [[buffer(2)]],
    constant int &M          [[buffer(3)]],
    constant int &N          [[buffer(4)]],
    constant int &K          [[buffer(5)]],
    constant int &x_is_f16   [[buffer(6)]],
    constant int &y_is_f32   [[buffer(7)]],
    uint2 gid                [[thread_position_in_grid]])
{
    const int n = int(gid.x);
    const int m = int(gid.y);
    if (n >= N || m >= M) return;
    device const float *wr = w + (size_t)n * (size_t)K;
    float acc = 0.0f;
    if (x_is_f16 != 0) {
        device const half *xr = (device const half *)x_raw + (size_t)m * (size_t)K;
        for (int k = 0; k < K; ++k) acc += float(xr[k]) * wr[k];
    } else {
        device const bfloat *xr = (device const bfloat *)x_raw + (size_t)m * (size_t)K;
        for (int k = 0; k < K; ++k) acc += float(xr[k]) * wr[k];
    }
    const size_t y_idx = (size_t)m * (size_t)N + (size_t)n;
    if (y_is_f32 != 0) {
        ((device float *)y_raw)[y_idx] = acc;
    } else {
        ((device bfloat *)y_raw)[y_idx] = bfloat(acc);
    }
}

