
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
    const float inv = dmlx_tg_rmsnorm_inv(ss, uint(H), eps, red, tid, tgs);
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
    const float inv_post = dmlx_tg_rmsnorm_inv(ss, uint(H), eps, red, tid, tgs);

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
        const float inv_next = dmlx_tg_rmsnorm_inv(ss_next, uint(H), eps, red, tid, tgs);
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
    if (p.kv_write_fmt == 3) {
        // Token-major BF16 staging into PagedKvStore tail/stage: [kv_start_pos + t, nkv, hd].
        const size_t dst_el = ((size_t)(p.kv_start_pos + t) * (size_t)p.nkv + (size_t)h) * (size_t)p.hd + (size_t)d;
        ((device bfloat *)kv_data)[dst_el] = bfloat(val);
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

