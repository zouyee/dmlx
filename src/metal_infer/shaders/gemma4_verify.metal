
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
    int kv_write_fmt; // 0=f32 scratch, 1=BF16 direct KV, 2=Q8_GS32 direct KV
    int kv_cap;
    int kv_start_pos;
    int is_sliding;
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
    int out_is_f16;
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
    constant int *hv              [[buffer(5)]], // [H, V]
    constant float &embed_scale   [[buffer(6)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    const int H = hv[0];
    const int V = hv[1];
    const int d = int(gid.x);
    const int t = int(gid.y);
    if (d >= H || V <= 0) return;
    const uint tid = min(token_ids[t], uint(V - 1));
    out_h[(size_t)t * (size_t)H + (size_t)d] = dmlx_q4_g64_embed_val(w_q4, scales, biases, tid, uint(d), uint(H)) * embed_scale;
}

template <typename T>
kernel void g4_embed_lookup_tpl(
    device const uint *token_ids  [[buffer(0)]],
    device const T *w             [[buffer(1)]],
    device float *out_h           [[buffer(2)]],
    constant int *hv              [[buffer(3)]], // [H, V]
    constant float &embed_scale   [[buffer(4)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    const int H = hv[0];
    const int V = hv[1];
    const int d = int(gid.x);
    const int t = int(gid.y);
    if (d >= H || V <= 0) return;
    const uint tid = min(token_ids[t], uint(V - 1));
    out_h[(size_t)t * (size_t)H + (size_t)d] = float(w[(size_t)tid * (size_t)H + (size_t)d]) * embed_scale;
}

template [[host_name("g4_embed_lookup_bf16")]]
kernel void g4_embed_lookup_tpl<bfloat>(device const uint *, device const bfloat *, device float *, constant int *, constant float &, uint2);
template [[host_name("g4_embed_lookup_f32")]]
kernel void g4_embed_lookup_tpl<float>(device const uint *, device const float *, device float *, constant int *, constant float &, uint2);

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

template <bool IS_ANE>
static inline void g4_post_norm_next_impl(
    device const void *branch_raw,
    device const half *ane_y,
    device const half *ane_tx,
    device const bfloat *tail_bf16,
    device const float *post_w,
    device float *h_buf,
    device const float *next_w,
    device void *next_out_raw,
    device bfloat *tap_bf16,
    device float *tap_f32,
    int H, float eps, float layer_scalar,
    int branch_is_f32, uint ane_stride, int has_tail,
    int next_is_f16, int write_next,
    int tap_slot, int tap_count, int write_tap_bf16, int write_tap_f32, int tap_row_off,
    threadgroup float *red,
    uint row, uint tid, uint tgs)
{
    device const float *bf = (device const float *)branch_raw + (size_t)row * (size_t)H;
    device const bfloat *bb = (device const bfloat *)branch_raw + (size_t)row * (size_t)H;
    device const bfloat *tr = IS_ANE ? (tail_bf16 + (size_t)row * (size_t)H) : nullptr;
    device float *hr = h_buf + (size_t)row * (size_t)H;
    const float ane_scale = IS_ANE
        ? (float(ane_tx[row]) * float(ane_y[(size_t)H * (size_t)ane_stride + (size_t)row]))
        : 0.0f;

    float ss = 0.0f;
    for (int i = int(tid); i < H; i += int(tgs)) {
        float v = IS_ANE
            ? (float(ane_y[(size_t)i * (size_t)ane_stride + (size_t)row]) * ane_scale + ((has_tail != 0) ? float(tr[i]) : 0.0f))
            : ((branch_is_f32 != 0) ? bf[i] : float(bb[i]));
        ss += v * v;
    }
    const float inv_post = rsqrt(dmlx_tg_sum(ss, red, tid & 31u, tid >> 5u, tgs >> 5u) / float(H) + eps);

    const size_t tap_base = ((size_t)(int(row) + tap_row_off) * (size_t)max(tap_count, 1) + (size_t)max(tap_slot, 0)) * (size_t)H;
    float ss_next = 0.0f;
    for (int i = int(tid); i < H; i += int(tgs)) {
        const float br = IS_ANE
            ? (float(ane_y[(size_t)i * (size_t)ane_stride + (size_t)row]) * ane_scale + ((has_tail != 0) ? float(tr[i]) : 0.0f))
            : ((branch_is_f32 != 0) ? bf[i] : float(bb[i]));
        const float nv = (hr[i] + br * inv_post * post_w[i]) * layer_scalar;
        hr[i] = nv;
        if (write_tap_bf16 != 0) tap_bf16[tap_base + (size_t)i] = bfloat(nv);
        if (!IS_ANE && write_tap_f32 != 0) tap_f32[tap_base + (size_t)i] = nv;
        ss_next += nv * nv;
    }
    if (write_next != 0) {
        const float inv_next = rsqrt(dmlx_tg_sum(ss_next, red, tid & 31u, tid >> 5u, tgs >> 5u) / float(H) + eps);
        if (next_is_f16 != 0) {
            device half *nr = (device half *)next_out_raw + (size_t)row * (size_t)H;
            for (int i = int(tid); i < H; i += int(tgs)) nr[i] = half(hr[i] * inv_next * next_w[i]);
        } else {
            device bfloat *nr = (device bfloat *)next_out_raw + (size_t)row * (size_t)H;
            for (int i = int(tid); i < H; i += int(tgs)) nr[i] = bfloat(hr[i] * inv_next * next_w[i]);
        }
    }
}

kernel void g4_post_norm_res_scale_next_norm(
    device const void *branch_raw [[buffer(0)]], device const float *post_w [[buffer(1)]],
    device float *h_buf [[buffer(2)]], device const float *next_w [[buffer(3)]],
    device void *next_out_raw [[buffer(4)]], device bfloat *tap_bf16 [[buffer(5)]],
    device float *tap_f32 [[buffer(6)]], constant G4PostNormParams &p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]])
{
    threadgroup float red[33];
    g4_post_norm_next_impl<false>(branch_raw, nullptr, nullptr, nullptr, post_w, h_buf, next_w, next_out_raw,
        tap_bf16, tap_f32, p.H, p.eps, p.layer_scalar, p.branch_is_f32, 0u, 0,
        p.next_is_f16, p.write_next, p.tap_slot, p.tap_count, p.write_tap_bf16, p.write_tap_f32, p.tap_row_off,
        red, row, tid, tgs);
}

kernel void g4_ane_combine_post_norm(
    device const half *ane_y [[buffer(0)]], device const half *ane_tx [[buffer(1)]],
    device const bfloat *tail_bf16 [[buffer(2)]], device const float *post_w [[buffer(3)]],
    device float *h_buf [[buffer(4)]], device const float *next_w [[buffer(5)]],
    device void *next_out_raw [[buffer(6)]], device bfloat *tap_bf16 [[buffer(7)]],
    constant G4AnePostNormParams &p [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]])
{
    threadgroup float red[33];
    g4_post_norm_next_impl<true>(nullptr, ane_y, ane_tx, tail_bf16, post_w, h_buf, next_w, next_out_raw,
        tap_bf16, nullptr, p.H, p.eps, p.layer_scalar, 0, p.ane_stride, p.has_tail,
        p.next_is_f16, p.write_next, p.tap_slot, p.tap_count, p.write_tap_bf16, 0, p.tap_row_off,
        red, row, tid, tgs);
}

static inline void g4_write_kv_lane(
    float val,
    size_t el,
    int h,
    int t,
    uint d,
    constant G4QkNormRopeParams &p,
    device float *f32_scratch,
    device void *kv_data,
    device bfloat2 *kv_meta)
{
    if (p.kv_write_fmt == 0) {
        f32_scratch[el] = val;
        return;
    }
    const int pos = p.kv_start_pos + t;
    const int slot = (p.is_sliding != 0) ? (pos % p.kv_cap) : pos;
    const size_t sidx = (size_t)h * (size_t)p.kv_cap + (size_t)slot;
    if (p.kv_write_fmt == 1) {
        ((device bfloat *)kv_data)[sidx * (size_t)p.hd + (size_t)d] = bfloat(val);
        return;
    }
    const float lo = simd_min(val);
    const float hi = simd_max(val);
    const float sc = (hi > lo) ? ((hi - lo) / 255.0f) : 0.0f;
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    ((device uchar *)kv_data)[sidx * (size_t)p.hd + (size_t)d] =
        uchar(clamp(int(rint((val - lo) * inv_sc)), 0, 255));
    if ((d & 31u) == 0u) {
        kv_meta[sidx * (size_t)(p.hd >> 5) + (size_t)(d >> 5u)] = bfloat2(bfloat(sc), bfloat(lo));
    }
}

// Fused Q-norm + RoPE, K-norm + RoPE + KV write, scaleless V-norm + KV write.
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
    device void *kv_k_data          [[buffer(11)]],
    device bfloat2 *kv_k_meta       [[buffer(12)]],
    device void *kv_v_data          [[buffer(13)]],
    device bfloat2 *kv_v_meta       [[buffer(14)]],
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
        g4_write_kv_lane(v * inv, el, h, t, d, p, v_f32, kv_v_data, kv_v_meta);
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
        g4_write_kv_lane(out_v, el, h, t, d, p, k_f32, kv_k_data, kv_k_meta);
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
    const float res = dmlx_gelu_tanh(g) * u;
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
    const float res = dmlx_splitk_merge_dyn_elem(part_o, part_ml, base, n_splits, head_dim, d);
    const size_t out_idx = ((size_t)t * (size_t)n_heads + (size_t)h) * (size_t)head_dim + (size_t)d;
    if (out_is_f16 != 0) {
        ((device half *)out_raw)[out_idx] = half(res);
    } else {
        ((device bfloat *)out_raw)[out_idx] = bfloat(res);
    }
}

// Unified KV-shared Split-K FlashDecoding for hd in {256, 512} (BF16/Q8_GS32).
// Preserves full FP32 staging in threadgroup memory so Q8_GS32 KV never truncates to BF16.
// Both hd=256 and hd=512 stage BK=4 rows (8 KB / 16 KB TG) to halve barrier frequency on hd=512 global layers.
template <uint Q_PER_SG, uint V4>
static inline void g4_tree_flash_accum_step(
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
    constant G4TreeSdpaParams &p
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
static inline void g4_tree_flash_store_epilogue(
    const thread bool valid[Q_PER_SG],
    const thread int t_idx[Q_PER_SG],
    const thread int h_idx[Q_PER_SG],
    const thread float4 ov[Q_PER_SG][V4],
    const thread float mv[Q_PER_SG],
    const thread float lv[Q_PER_SG],
    int sp, uint d0, uint lane,
    constant G4TreeSdpaParams &p,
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

// HD=256 (low GQA=2): direct device L1 reads with 0 B TG, 0 barriers, and early-exit idle SGs.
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
    device void *attn_out          [[buffer(10)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    constexpr uint HD = 256u, Q_PER_SG = 2u, V4 = 2u, GROUPS_PER_ROW = 8u;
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
    const uint d0 = lane * 8u, lg_idx = d0 >> 5u;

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

    const bool same_kv = (k_data_raw == v_data_raw) && (p.kv_fmt == 0 || k_meta == v_meta);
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
        if (p.kv_fmt == 0) {
            device const bfloat4 *kp4 = (device const bfloat4 *)(k_bf16 + el);
            device const bfloat4 *vp4 = (device const bfloat4 *)(v_bf16 + el);
            kv_r[0] = float4(kp4[0]); kv_r[1] = float4(kp4[1]);
            vv_r[0] = same_kv ? kv_r[0] : float4(vp4[0]);
            vv_r[1] = same_kv ? kv_r[1] : float4(vp4[1]);
        } else {
            const size_t sb = sidx * GROUPS_PER_ROW + (size_t)lg_idx;
            const bfloat2 ksb = k_meta[sb];
            const float ksc = float(ksb.x), kbi = float(ksb.y);
            device const uchar4 *kp4 = (device const uchar4 *)(k_q8 + el);
            kv_r[0] = fma(float4(kp4[0]), ksc, kbi);
            kv_r[1] = fma(float4(kp4[1]), ksc, kbi);
            if (same_kv) {
                vv_r[0] = kv_r[0]; vv_r[1] = kv_r[1];
            } else {
                const bfloat2 vsb = v_meta[sb];
                const float vsc = float(vsb.x), vbi = float(vsb.y);
                device const uchar4 *vp4 = (device const uchar4 *)(v_q8 + el);
                vv_r[0] = fma(float4(vp4[0]), vsc, vbi);
                vv_r[1] = fma(float4(vp4[1]), vsc, vbi);
            }
        }
        g4_tree_flash_accum_step<Q_PER_SG, V4>(kp, kv_r, vv_r, valid, k_beg, q_pos, mask, qv, ov, mv, lv, p);
    }
    g4_tree_flash_store_epilogue<HD, Q_PER_SG, V4>(valid, t_idx, h_idx, ov, mv, lv, sp, d0, lane, p, part_o, part_ml, attn_out);
}

// HD=512 (GQA=8): cooperative dequantized TG staging across 8 SGs; K_EQ_V=true drops vs (8 KiB TG, 50% bandwidth).
template <uint HD, bool K_EQ_V>
kernel void g4_tree_flash_split_shared_tpl(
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
    device void *attn_out          [[buffer(10)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    constexpr uint Q_PER_SG = (HD == 256u) ? 2u : 1u;
    constexpr uint BK = 4u;
    constexpr uint V4 = HD >> 7u;
    constexpr uint GROUPS_PER_ROW = HD >> 5u;

    const int kvh = int(tgid.x), q_grp = int(tgid.y), sp = int(tgid.z);
    if (kvh >= p.n_kv_heads || sp >= p.n_splits) return;

    const int gqa = p.n_heads / p.n_kv_heads;
    const int total_q = gqa * p.L;
    const int tg_k_begin = p.is_sliding ? max(0, p.start_pos - p.sliding_window + 1) : 0;
    const int tg_k_end = p.start_pos + p.L;
    const int k_len = tg_k_end - tg_k_begin;
    const int chunk = (k_len + p.n_splits - 1) / p.n_splits;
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
                if (p.kv_fmt == 0) {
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
            g4_tree_flash_accum_step<Q_PER_SG, V4>(kp, kv_r, vv_r, valid, k_beg, q_pos, mask, qv, ov, mv, lv, p);
        }
        if (kp0 + int(BK) < s_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    g4_tree_flash_store_epilogue<HD, Q_PER_SG, V4>(valid, t_idx, h_idx, ov, mv, lv, sp, d0, lane, p, part_o, part_ml, attn_out);
}

template [[host_name("g4_tree_flash_split_shared_hd512")]]
kernel void g4_tree_flash_split_shared_tpl<512u, false>(
    device const float *, device const void *, device const bfloat2 *, device const void *, device const bfloat2 *,
    device float *, device float2 *, device const uint *, device const int *, constant G4TreeSdpaParams &,
    device void *, uint3, uint, uint, uint);

template [[host_name("g4_tree_flash_split_shared_hd512_keqv")]]
kernel void g4_tree_flash_split_shared_tpl<512u, true>(
    device const float *, device const void *, device const bfloat2 *, device const void *, device const bfloat2 *,
    device float *, device float2 *, device const uint *, device const int *, constant G4TreeSdpaParams &,
    device void *, uint3, uint, uint, uint);

// Hardware MMA Split-K FlashDecoding for hd=256 (1 SG/head, dual K+V TG buffers)
// and hd=512 (2 SGs/head across 256-dim halves, shared single K/V TG buffer).
template <uint HD>
kernel void g4_tree_sdpa_split_mma_tpl(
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
    constexpr bool SPLIT_D = (HD == 512u);
    constexpr uint BK = 16u;
    constexpr uint DF_SLICE = 32u;
    constexpr uint KT = 2u;
    constexpr uint LDK = HD + 8u;
    constexpr uint V4_PER_ROW = HD >> 2u;
    constexpr uint V4_SHIFT = SPLIT_D ? 7u : 6u;
    constexpr uint TOTAL_V4 = BK * V4_PER_ROW;
    constexpr uint GROUPS_PER_ROW = HD >> 5u;
    constexpr uint MAX_H_TG = SPLIT_D ? 4u : 8u;

    const uint gqa = uint(p.n_heads / p.n_kv_heads);
    const uint heads_per_tg = min(gqa, MAX_H_TG);
    const uint head_groups = (gqa + MAX_H_TG - 1u) / MAX_H_TG;
    const uint nt = heads_per_tg * (SPLIT_D ? 2u : 1u) * 32u;

    const uint kvh = tgid.x / head_groups;
    const uint grp = tgid.x % head_groups;
    const uint row0 = tgid.y * 8u;
    const uint sp = tgid.z;
    if (kvh >= uint(p.n_kv_heads) || int(row0) >= p.L || int(sp) >= p.n_splits) return;

    const uint local_h = SPLIT_D ? (sg >> 1u) : sg;
    const uint sg_half = SPLIT_D ? (sg & 1u) : 0u;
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

    device const float *qrow = q_buf + ((size_t)r_clamped * (size_t)p.n_heads + (size_t)h_clamped) * HD + d_off + fn;
    bfloat2 q_reg[DF_SLICE];
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < DF_SLICE; ++d) {
        q_reg[d] = row_ok ? bfloat2(bfloat(qrow[d * 8u]), bfloat(qrow[d * 8u + 1u])) : bfloat2(bfloat(0.0f));
    }

    simdgroup_matrix<float, 8, 8> of[DF_SLICE];
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < DF_SLICE; ++d) of[d] = simdgroup_matrix<float, 8, 8>(0.0f);
    float m = -1e38f;
    float l = 0.0f;

    threadgroup bfloat ks[BK * LDK];
    threadgroup bfloat vs[SPLIT_D ? 1u : (BK * LDK)];
    threadgroup float2 s_red[SPLIT_D ? 4u : 1u][2][2][32];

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
                    if (!SPLIT_D) vv4 = *((device const bfloat4 *)(v_bf16 + el));
                } else {
                    const size_t sb = sidx * GROUPS_PER_ROW + (size_t)(c4 >> 5u);
                    const bfloat2 ksb = k_meta[sb];
                    const uchar4 kq = *((device const uchar4 *)(k_q8 + el));
                    const float ks_s = float(ksb.x), ks_b = float(ksb.y);
                    kv4 = bfloat4(bfloat(float(kq[0])*ks_s+ks_b), bfloat(float(kq[1])*ks_s+ks_b),
                                  bfloat(float(kq[2])*ks_s+ks_b), bfloat(float(kq[3])*ks_s+ks_b));
                    if (!SPLIT_D) {
                        const bfloat2 vsb = v_meta[sb];
                        const uchar4 vq = *((device const uchar4 *)(v_q8 + el));
                        const float vs_s = float(vsb.x), vs_b = float(vsb.y);
                        vv4 = bfloat4(bfloat(float(vq[0])*vs_s+vs_b), bfloat(float(vq[1])*vs_s+vs_b),
                                      bfloat(float(vq[2])*vs_s+vs_b), bfloat(float(vq[3])*vs_s+vs_b));
                    }
                }
            }
            *((threadgroup bfloat4 *)(ks + r * LDK + c4)) = kv4;
            if (!SPLIT_D) *((threadgroup bfloat4 *)(vs + r * LDK + c4)) = vv4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> sf[KT];
        sf[0] = simdgroup_matrix<float, 8, 8>(0.0f);
        sf[1] = simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < DF_SLICE; ++d) {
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
            s_red[local_h][sg_half][0][lane] = float2(sf[0].thread_elements()[0], sf[0].thread_elements()[1]);
            s_red[local_h][sg_half][1][lane] = float2(sf[1].thread_elements()[0], sf[1].thread_elements()[1]);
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
        for (uint d = 0u; d < DF_SLICE; ++d) {
            of[d].thread_elements()[0] *= f;
            of[d].thread_elements()[1] *= f;
        }
        const bool k_eq_v = (k_data_raw == v_data_raw) && (p.kv_fmt == 0 || k_meta == v_meta);
        if (SPLIT_D && !k_eq_v) {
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
                        const float vs_s = float(vsb.x), vs_b = float(vsb.y);
                        vv4 = bfloat4(bfloat(float(vq[0])*vs_s+vs_b), bfloat(float(vq[1])*vs_s+vs_b),
                                      bfloat(float(vq[2])*vs_s+vs_b), bfloat(float(vq[3])*vs_s+vs_b));
                    }
                }
                *((threadgroup bfloat4 *)(ks + r * LDK + c4)) = vv4;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const threadgroup bfloat *v_stage = SPLIT_D ? ks : vs;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) {
            #pragma clang loop unroll(full)
            for (uint d = 0u; d < DF_SLICE; ++d) {
                simdgroup_matrix<bfloat, 8, 8> vb;
                simdgroup_load(vb, v_stage + (t * 8u) * LDK + d_off + d * 8u, LDK);
                simdgroup_multiply_accumulate(of[d], pb[t], vb, of[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_ok) {
        const size_t ps = ((size_t)row * (size_t)p.n_heads + (size_t)h) * (size_t)p.n_splits + (size_t)sp;
        if ((!SPLIT_D || sg_half == 0u) && fn == 0u) {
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

template [[host_name("g4_tree_sdpa_split_mma_hd256")]]
kernel void g4_tree_sdpa_split_mma_tpl<256u>(
    device const float *, device const void *, device const bfloat2 *, device const void *, device const bfloat2 *,
    device float *, device float2 *, device const uint *, device const int *, constant G4TreeSdpaParams &,
    uint3, uint, uint, uint);

template [[host_name("g4_tree_sdpa_split_mma_hd512")]]
kernel void g4_tree_sdpa_split_mma_tpl<512u>(
    device const float *, device const void *, device const bfloat2 *, device const void *, device const bfloat2 *,
    device float *, device float2 *, device const uint *, device const int *, constant G4TreeSdpaParams &,
    uint3, uint, uint, uint);

// Branched tree FlashDecoding Stage 1 (delegates to shared dmlx_kv_flash_split_core).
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
    if (p.kv_fmt == 0) {
        dmlx_kv_flash_split_core<0, true>(q_buf, k_data_raw, k_meta, v_data_raw, v_meta, part_o, part_ml,
            tree_masks, depths, p.n_heads, p.n_kv_heads, p.head_dim, p.kv_cap, p.start_pos, p.is_sliding, p.sliding_window, p.L, p.attn_scale, tgid, lane);
    } else if (p.kv_fmt == 2) {
        dmlx_kv_flash_split_core<2, true>(q_buf, k_data_raw, k_meta, v_data_raw, v_meta, part_o, part_ml,
            tree_masks, depths, p.n_heads, p.n_kv_heads, p.head_dim, p.kv_cap, p.start_pos, p.is_sliding, p.sliding_window, p.L, p.attn_scale, tgid, lane);
    } else {
        dmlx_kv_flash_split_core<1, true>(q_buf, k_data_raw, k_meta, v_data_raw, v_meta, part_o, part_ml,
            tree_masks, depths, p.n_heads, p.n_kv_heads, p.head_dim, p.kv_cap, p.start_pos, p.is_sliding, p.sliding_window, p.L, p.attn_scale, tgid, lane);
    }
}

template <typename ElemT>
static inline void g4_compact_plane_tpl(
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

    for (int plane = 0; plane < 2; ++plane) {
        device void *data_raw = (plane == 0) ? k_data_raw : v_data_raw;
        device uint *meta_u32 = (device uint *)((plane == 0) ? k_meta : v_meta);
        if (p.kv_fmt == 0) {
            g4_compact_plane_tpl((device ushort *)data_raw, meta_u32, (threadgroup ushort *)tg_u32, tg_meta,
                acc_path, head_slot_base, p.head_dim, n_groups, p.start_pos, p.kv_cap, p.is_sliding, acc_len, d, valid_d, false, 0u);
        } else if (p.kv_fmt == 2) {
            g4_compact_plane_tpl((device uchar *)data_raw, meta_u32, (threadgroup uchar *)tg_u32, tg_meta,
                acc_path, head_slot_base, p.head_dim, n_groups, p.start_pos, p.kv_cap, p.is_sliding, acc_len, d, valid_d, valid_d && ((d & 31u) == 0u), d >> 5u);
        } else {
            const int n_words = p.head_dim >> 3;
            g4_compact_plane_tpl((device uint *)data_raw, meta_u32, tg_u32, tg_meta,
                acc_path, head_slot_base, n_words, n_groups, p.start_pos, p.kv_cap, p.is_sliding, acc_len, d, int(d) < n_words, int(d) < n_groups, d);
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

