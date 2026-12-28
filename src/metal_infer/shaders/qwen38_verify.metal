// Preamble is prepended by dmlx_compile_library() from metal_kernels_common.h.

// 1. RMSNorm + residual add + tap copy
kernel void q38_embed_rmsnorm(
    const device bfloat16_t* h_in  [[buffer(0)]],
    const device float* w          [[buffer(1)]],
    device half* normed            [[buffer(2)]],
    constant uint* params          [[buffer(3)]],
    uint t                         [[thread_index_in_threadgroup]],
    uint row                       [[threadgroup_position_in_grid]]
) {
    const uint H = params[0];
    const float eps = as_type<float>(params[1]);
    const device bfloat16_t* hd = h_in + ulong(row) * ulong(H);
    device half* nd = normed + ulong(row) * ulong(H);
    float vals[8];
    float local = 0.0f;
    uint k = 0;
    for (uint idx = t; idx < H; idx += 1024u) {
        float v = float(hd[idx]);
        vals[k++] = v;
        local += v * v;
    }
    local = simd_sum(local);
    threadgroup float red[32];
    const uint lane = t & 31u, wid = t >> 5u;
    if (lane == 0u) red[wid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        float s2 = simd_sum(red[lane]);
        if (lane == 0u) red[0] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(H) + eps);
    k = 0;
    for (uint idx = t; idx < H; idx += 1024u) {
        nd[idx] = half(bfloat16_t((vals[k++] * inv) * w[idx]));
    }
}

template <typename OutT>
kernel void q38_add_rmsnorm_tpl(
    device bfloat16_t* h            [[buffer(0)]],
    const device bfloat16_t* branch [[buffer(1)]],
    const device float* w           [[buffer(2)]],
    device OutT* normed             [[buffer(3)]],
    constant uint* params           [[buffer(4)]],
    uint t                          [[thread_index_in_threadgroup]],
    uint row                        [[threadgroup_position_in_grid]]
) {
    const uint H = params[0];
    const uint H4 = H >> 2u;
    const float eps = as_type<float>(params[1]);
    device vec<bfloat16_t, 4>* hp4 = (device vec<bfloat16_t, 4>*)(h + ulong(row) * ulong(H));
    const device vec<bfloat16_t, 4>* bp4 = (const device vec<bfloat16_t, 4>*)(branch + ulong(row) * ulong(H));
    const device float4* wp4 = (const device float4*)w;
    device vec<OutT, 4>* np4 = (device vec<OutT, 4>*)(normed + ulong(row) * ulong(H));

    float4 vals[5];
    float local = 0.0f;
    uint k = 0;
    for (uint idx = t; idx < H4; idx += 256u) {
        vec<bfloat16_t, 4> rv = vec<bfloat16_t, 4>(float4(hp4[idx]) + float4(bp4[idx]));
        hp4[idx] = rv;
        float4 fv = float4(rv);
        vals[k++] = fv;
        float4 sq = fv * fv;
        local += (sq.x + sq.y) + (sq.z + sq.w);
    }
    threadgroup float red[8];
    const float inv = dmlx_tg_rmsnorm_inv256(local, 1.0f / float(H), eps, red, t);
    k = 0;
    for (uint idx = t; idx < H4; idx += 256u) {
        np4[idx] = vec<OutT, 4>(vec<bfloat16_t, 4>((vals[k++] * inv) * wp4[idx]));
    }
}

template [[host_name("q38_add_rmsnorm")]] kernel void q38_add_rmsnorm_tpl<half>(
    device bfloat16_t*, const device bfloat16_t*, const device float*, device half*, constant uint*, uint, uint);
template [[host_name("q38_add_rmsnorm_bf16")]] kernel void q38_add_rmsnorm_tpl<bfloat16_t>(
    device bfloat16_t*, const device bfloat16_t*, const device float*, device bfloat16_t*, constant uint*, uint, uint);

kernel void q38_copy_tap(
    const device bfloat16_t* h [[buffer(0)]],
    device bfloat16_t* tap     [[buffer(1)]],
    constant uint* params      [[buffer(2)]],
    uint2 gid                  [[thread_position_in_grid]]
) {
    dmlx_copy_tap_impl<bfloat16_t, bfloat16_t>(h, tap, params[0], params[1], 5u, gid);
}

// 2. Vectorized Q4_G64 MMA QMM + Fused SwiGLU (unified over K, WK, MT, NT)
// Uses DMLX_Q4_HALF_MMA_STEP_M16 to dequantize each weight tile once per pair of M-strips.
template <int K, int WK, int MT, int NT>
kernel void q38_qmm_mma_tpl(
    const device half* x            [[buffer(0)]],
    const device uint* w_q          [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]],
    const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y            [[buffer(4)]],
    constant int* dims              [[buffer(5)]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint tgx                        [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[(WK - 1) * MT * NT * 32];
    dmlx_qmm_mma_tile_impl<half, bfloat16_t, K, WK, MT, NT, false, false>(
        x, (const device uchar*)w_q, scales, biases, y, part,
        dims[0], K, dims[2], 0, 0, dims[2], sgid, lane, tgx, 0u);
}

#define Q38_INST_QMM(NAME, K, WK, MT, NT) \
    template [[host_name(#NAME)]] kernel void q38_qmm_mma_tpl<K, WK, MT, NT>( \
        const device half*, const device uint*, const device bfloat16_t*, \
        const device bfloat16_t*, device bfloat16_t*, constant int*, uint, uint, uint)

Q38_INST_QMM(q38_qmm_sg8_ct2_k5120,   5120, 8, 1, 4);
Q38_INST_QMM(q38_qmm_sg8_ct2_k6144,   6144, 8, 1, 4);
Q38_INST_QMM(q38_qmm_sg8_ct2_k17408, 17408, 8, 1, 4);
Q38_INST_QMM(q38_qmm_sg8_ct1,         5120, 4, 1, 2);
Q38_INST_QMM(q38_qmm_sg16_ct2_k5120,  5120, 8, 2, 4);
Q38_INST_QMM(q38_qmm_sg16_ct2_k6144,  6144, 8, 2, 4);
Q38_INST_QMM(q38_qmm_sg16_ct2_k17408,17408, 8, 2, 4);
Q38_INST_QMM(q38_qmm_sg16_ct1,        5120, 4, 2, 2);
Q38_INST_QMM(q38_qmm_sg32_k5120,      5120, 8, 4, 2);
Q38_INST_QMM(q38_qmm_sg32_k6144,      6144, 8, 4, 2);
Q38_INST_QMM(q38_qmm_sg32_k17408,    17408, 8, 4, 2);
Q38_INST_QMM(q38_qmm_sg40_k5120,      5120, 8, 5, 1);
Q38_INST_QMM(q38_qmm_sg40_k6144,      6144, 8, 5, 1);
Q38_INST_QMM(q38_qmm_sg40_k17408,    17408, 8, 5, 1);
#undef Q38_INST_QMM

template <int MT, int NT, int WK>
kernel void q38_qmm_swiglu_tpl(
    const device half* x          [[buffer(0)]],
    const device uint* gw_q       [[buffer(1)]],
    const device bfloat16_t* g_sc [[buffer(2)]],
    const device bfloat16_t* g_bi [[buffer(3)]],
    const device uint* uw_q       [[buffer(4)]],
    const device bfloat16_t* u_sc [[buffer(5)]],
    const device bfloat16_t* u_bi [[buffer(6)]],
    device half* y                [[buffer(7)]],
    constant int* dims            [[buffer(8)]],
    uint sgid                     [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint tgx                      [[threadgroup_position_in_grid]]
) {
    threadgroup float2 gpart[(WK - 1) * MT * NT * 32];
    threadgroup float2 upart[(WK - 1) * MT * NT * 32];
    dmlx_swiglu_mma_tile_impl<half, half, 5120, WK, MT, NT, false, true>(
        x, (const device uchar*)gw_q, g_sc, g_bi, (const device uchar*)uw_q, u_sc, u_bi,
        y, gpart, upart, dims[0], dims[2], 5120, sgid, lane, tgx);
}

#define Q38_INST_SWIGLU(NAME, MT, NT, WK) \
    template [[host_name(#NAME)]] kernel void q38_qmm_swiglu_tpl<MT, NT, WK>( \
        const device half*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, \
        const device uint*, const device bfloat16_t*, const device bfloat16_t*, \
        device half*, constant int*, uint, uint, uint)

Q38_INST_SWIGLU(q38_qmm_sg8_swiglu,  1, 2, 8);
Q38_INST_SWIGLU(q38_qmm_sg16_swiglu, 2, 2, 8);
Q38_INST_SWIGLU(q38_qmm_sg32_swiglu, 4, 1, 4);
Q38_INST_SWIGLU(q38_qmm_sg40_swiglu, 5, 1, 4);
#undef Q38_INST_SWIGLU

// 3. GDN Conv+Post, DFS Recurrence, Verify Tail, and Commit
inline void q38_gdn_conv_post_store(
    float4 acc, uint n, uint hs, uint lane,
    const device float* q_norm_w, const device float* k_norm_w,
    const device bfloat16_t* a_in, const device bfloat16_t* b_in,
    const device float* dt_bias, const device float* e_a_log,
    device float* q_full, device float* k_full, device float* v_out,
    device float* beta_out, device float* g_out
) {
    constexpr uint HV = 48, HK = 16, HK2 = 32, D = 128;
    const float4 vals = acc / (float4(1.0f) + exp(-acc));
    if (hs < HK) {
        const float4 sq = vals * vals;
        const float inv_rms = rsqrt(simd_sum((sq.x + sq.y) + (sq.z + sq.w)) * (1.0f / 128.0f) + 1e-6f);
        *((device float4*)(q_full + (n * HK + hs) * D + lane * 4u)) = vals * inv_rms * *((const device float4*)(q_norm_w + lane * 4u));
    } else if (hs < HK2) {
        const uint kh = hs - HK;
        const float4 sq = vals * vals;
        const float inv_rms = rsqrt(simd_sum((sq.x + sq.y) + (sq.z + sq.w)) * (1.0f / 128.0f) + 1e-6f);
        *((device float4*)(k_full + (n * HK + kh) * D + lane * 4u)) = vals * inv_rms * *((const device float4*)(k_norm_w + lane * 4u));
    } else {
        const uint vh = hs - HK2;
        *((device float4*)(v_out + (n * HV + vh) * D + lane * 4u)) = vals;
        if (lane == 0u) {
            const uint h_idx = n * HV + vh;
            beta_out[h_idx] = float(bfloat16_t(1.0f / (1.0f + exp(-float(b_in[h_idx])))));
            const float xa = float(a_in[h_idx]) + dt_bias[vh];
            const float sp = max(xa, 0.0f) + log(1.0f + exp(-abs(xa)));
            g_out[h_idx] = exp(-e_a_log[vh] * sp);
        }
    }
}

kernel void q38_gdn_tree_conv_post(
    const device float* conv_state  [[buffer(0)]],
    const device bfloat16_t* qkv_lin[[buffer(1)]],
    const device float* conv_w      [[buffer(2)]],
    const device int* conv_idx      [[buffer(3)]],
    const device float* q_norm_w    [[buffer(4)]],
    const device float* k_norm_w    [[buffer(5)]],
    const device bfloat16_t* a_in   [[buffer(6)]],
    const device bfloat16_t* b_in   [[buffer(7)]],
    const device float* dt_bias     [[buffer(8)]],
    const device float* e_a_log     [[buffer(9)]],
    device float* q_full            [[buffer(10)]],
    device float* k_full            [[buffer(11)]],
    device float* v_out             [[buffer(12)]],
    device float* beta_out          [[buffer(13)]],
    device float* g_out             [[buffer(14)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint2 tgid                      [[threadgroup_position_in_grid]]
) {
    constexpr uint NTOT = 80, D = 128, QKV = 10240;
    const uint lane = tid & 31u;
    const uint work = tgid.y * 4u + (tid >> 5);
    const uint n = work / NTOT, hs = work % NTOT;
    const uint ch0 = hs * D + lane * 4u;
    float4 acc = float4(0.0f);
    #pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        const int row = max(conv_idx[n * 4u + uint(tap)], 0);
        const float4 xv = (row < 3)
            ? *((const device float4*)(conv_state + uint(row) * QKV + ch0))
            : float4(*((const device vec<bfloat16_t, 4>*)(qkv_lin + uint(row - 3) * QKV + ch0)));
        acc = fma(xv, *((const device float4*)(conv_w + uint(tap) * QKV + ch0)), acc);
    }
    q38_gdn_conv_post_store(acc, n, hs, lane, q_norm_w, k_norm_w, a_in, b_in, dt_bias, e_a_log, q_full, k_full, v_out, beta_out, g_out);
}

kernel void q38_gdn_prefill_conv_post(
    const device float* conv_state  [[buffer(0)]],
    const device bfloat16_t* qkv_lin[[buffer(1)]],
    const device float* conv_w      [[buffer(2)]],
    const device float* q_norm_w    [[buffer(3)]],
    const device float* k_norm_w    [[buffer(4)]],
    const device bfloat16_t* a_in   [[buffer(5)]],
    const device bfloat16_t* b_in   [[buffer(6)]],
    const device float* dt_bias     [[buffer(7)]],
    const device float* e_a_log     [[buffer(8)]],
    device float* q_full            [[buffer(9)]],
    device float* k_full            [[buffer(10)]],
    device float* v_out             [[buffer(11)]],
    device float* beta_out          [[buffer(12)]],
    device float* g_out             [[buffer(13)]],
    constant uint* S_in             [[buffer(14)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint2 tgid                      [[threadgroup_position_in_grid]]
) {
    constexpr uint NTOT = 80, D = 128, QKV = 10240;
    const uint lane = tid & 31u;
    const uint work = tgid.y * 4u + (tid >> 5);
    const uint n = work / NTOT;
    if (n >= S_in[0]) return;
    const uint hs = work % NTOT;
    const uint ch0 = hs * D + lane * 4u;
    float4 acc = float4(0.0f);
    #pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        const int src_row = int(n) + tap;
        const float4 xv = (src_row < 3)
            ? *((const device float4*)(conv_state + uint(src_row) * QKV + ch0))
            : float4(*((const device vec<bfloat16_t, 4>*)(qkv_lin + uint(src_row - 3) * QKV + ch0)));
        acc = fma(xv, *((const device float4*)(conv_w + uint(tap) * QKV + ch0)), acc);
    }
    q38_gdn_conv_post_store(acc, n, hs, lane, q_norm_w, k_norm_w, a_in, b_in, dt_bias, e_a_log, q_full, k_full, v_out, beta_out, g_out);
}

inline void q38_gdn_dfs_loop(
    float4 base_state, int n_steps, uint hv, uint hk, uint dv, uint dk,
    const device float* q, const device float* k, const device float* v,
    const device float* g, const device float* beta,
    const device int* dfs_node, const device int* dfs_load, const device int* dfs_save,
    device float* y
) {
    constexpr uint HV = 48, D = 128, HVD = 6144, HKD = 2048;
    float4 state = float4(0.0f);
    float4 stk[4];
    for (int step = 0; step < n_steps; ++step) {
        const int ld = dfs_load[step];
        if (ld == -1) state = base_state;
        else if (ld >= 0 && ld < 4) state = stk[ld];
        const int raw_node = dfs_node[step];
        if (raw_node < 0) continue;
        const uint node = uint(raw_node);
        const uint tok_base = node * HVD + hv * D;
        const uint qk_base = node * HKD + hk * D;
        const uint h_idx = node * HV + hv;
        const float4 k4 = *((const device float4*)(k + qk_base + 4u * dk));
        const float4 q4 = *((const device float4*)(q + qk_base + 4u * dk));
        state *= g[h_idx];
        const float4 prod_k = state * k4;
        const float kv = simd_sum((prod_k.x + prod_k.y) + (prod_k.z + prod_k.w));
        state = fma(k4, float4((v[tok_base + dv] - kv) * beta[h_idx]), state);
        const float4 prod_q = state * q4;
        const float out = simd_sum((prod_q.x + prod_q.y) + (prod_q.z + prod_q.w));
        if (dk == 0u) y[tok_base + dv] = out;
        const int sv = dfs_save[step];
        if (sv >= 0 && sv < 4) stk[sv] = state;
    }
}

kernel void q38_gdn_tree_dfs_rec(
    const device float* q         [[buffer(0)]],
    const device float* k         [[buffer(1)]],
    const device float* v         [[buffer(2)]],
    const device float* g         [[buffer(3)]],
    const device float* beta      [[buffer(4)]],
    const device bfloat16_t* s_in [[buffer(5)]],
    const device int* dfs_node    [[buffer(6)]],
    const device int* dfs_load    [[buffer(7)]],
    const device int* dfs_save    [[buffer(8)]],
    device float* y               [[buffer(9)]],
    constant int* n_steps_in      [[buffer(10)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint3 tgid                    [[threadgroup_position_in_grid]]
) {
    constexpr uint D = 128;
    const uint hv = tgid.z, hk = hv / 3u, dv = tgid.y * 4u + (tid >> 5), dk = tid & 31u;
    const device vec<bfloat16_t, 4>* i_state = (const device vec<bfloat16_t, 4>*)(s_in + (hv * D + dv) * D);
    q38_gdn_dfs_loop(float4(i_state[dk]), n_steps_in[0], hv, hk, dv, dk, q, k, v, g, beta, dfs_node, dfs_load, dfs_save, y);
}

static inline float4 q38_gdn_ssm_advance(
    float4 state, const device float* k, const device float* v,
    const device float* g, const device float* beta, const device int* path,
    int plen, uint hv, uint hk, uint dv, uint dk
) {
    constexpr uint HV = 48, D = 128, HVD = 6144, HKD = 2048;
    for (int step = 0; step < plen; ++step) {
        const int raw_node = path[step];
        if (raw_node < 0) continue;
        const uint node = uint(raw_node);
        const uint tok_base = node * HVD + hv * D;
        const uint qk_base = node * HKD + hk * D;
        const uint h_idx = node * HV + hv;
        const float4 k4 = *((const device float4*)(k + qk_base + 4u * dk));
        state *= g[h_idx];
        const float4 prod_k = state * k4;
        const float kv = simd_sum((prod_k.x + prod_k.y) + (prod_k.z + prod_k.w));
        state = fma(k4, float4((v[tok_base + dv] - kv) * beta[h_idx]), state);
    }
    return state;
}

kernel void q38_gdn_tree_dfs_rec_fused(
    const device float* q         [[buffer(0)]],
    const device float* k         [[buffer(1)]],
    const device float* v         [[buffer(2)]],
    const device float* g         [[buffer(3)]],
    const device float* beta      [[buffer(4)]],
    device bfloat16_t* s_io       [[buffer(5)]],
    const device int* dfs_node    [[buffer(6)]],
    const device int* dfs_load    [[buffer(7)]],
    const device int* dfs_save    [[buffer(8)]],
    device float* y               [[buffer(9)]],
    constant int* n_steps_in      [[buffer(10)]],
    const device float* prev_k    [[buffer(11)]],
    const device float* prev_v    [[buffer(12)]],
    const device float* prev_g    [[buffer(13)]],
    const device float* prev_beta [[buffer(14)]],
    const device int* prev_path   [[buffer(15)]],
    constant int* prev_plen_in    [[buffer(16)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint3 tgid                    [[threadgroup_position_in_grid]]
) {
    constexpr uint D = 128;
    const uint hv = tgid.z, hk = hv / 3u, dv = tgid.y * 4u + (tid >> 5), dk = tid & 31u;
    device vec<bfloat16_t, 4>* i_state = (device vec<bfloat16_t, 4>*)(s_io + (hv * D + dv) * D);
    float4 base_state = float4(i_state[dk]);
    const int prev_plen = prev_plen_in[0];
    if (prev_plen > 0) {
        base_state = q38_gdn_ssm_advance(base_state, prev_k, prev_v, prev_g, prev_beta, prev_path, prev_plen, hv, hk, dv, dk);
        i_state[dk] = vec<bfloat16_t, 4>(base_state);
    }
    q38_gdn_dfs_loop(base_state, n_steps_in[0], hv, hk, dv, dk, q, k, v, g, beta, dfs_node, dfs_load, dfs_save, y);
}

kernel void q38_gdn_verify_tail(
    const device float* y      [[buffer(0)]],
    const device bfloat16_t* z [[buffer(1)]],
    const device float* norm_w [[buffer(2)]],
    device half* out           [[buffer(3)]],
    constant float* eps_in     [[buffer(4)]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint2 tgid                 [[threadgroup_position_in_grid]]
) {
    const uint lane = tid & 31u;
    const uint row = tgid.y * 4u + (tid >> 5);
    const float4 x = *((const device float4*)(y + row * 128u + lane * 4u));
    const float4 sq = x * x;
    const float inv = precise::rsqrt(simd_sum((sq.x + sq.y) + (sq.z + sq.w)) / 128.0f + eps_in[0]);
    const float4 yw = (x * inv) * *((const device float4*)(norm_w + lane * 4u));
    const float4 g = float4(*((const device vec<bfloat16_t, 4>*)(z + row * 128u + lane * 4u)));
    const float4 sy = 1.0f / (1.0f + precise::exp(abs(g)));
    const float4 sig = select(1.0f - sy, sy, g < 0.0f);
    *((device half4*)(out + row * 128u + lane * 4u)) = half4(vec<bfloat16_t, 4>((g * sig) * yw));
}

inline void q38_gdn_commit_conv_impl(device float* conv_state, const device bfloat16_t* qkv, const device int* path, int plen, uint ch) {
    constexpr uint QKV = 10240;
    if (ch >= QKV) return;
    float old0 = conv_state[0 * QKV + ch], old1 = conv_state[1 * QKV + ch], old2 = conv_state[2 * QKV + ch];
    float nw[3];
    for (int s = 0; s < 3; ++s) {
        int idx = plen - 3 + s;
        if (idx < 0) {
            int oi = 3 + idx;
            nw[s] = (oi == 0) ? old0 : (oi == 1) ? old1 : old2;
        } else {
            nw[s] = float(qkv[uint(path[idx]) * QKV + ch]);
        }
    }
    conv_state[0 * QKV + ch] = nw[0];
    conv_state[1 * QKV + ch] = nw[1];
    conv_state[2 * QKV + ch] = nw[2];
}

kernel void q38_gdn_commit_conv(
    device float* conv_state     [[buffer(0)]],
    const device bfloat16_t* qkv [[buffer(1)]],
    const device int* path       [[buffer(2)]],
    constant int* path_len_in    [[buffer(3)]],
    uint ch                      [[thread_position_in_grid]]
) {
    q38_gdn_commit_conv_impl(conv_state, qkv, path, path_len_in[0], ch);
}

kernel void q38_gdn_commit_conv_gpu(
    device float* conv_state     [[buffer(0)]],
    const device bfloat16_t* qkv [[buffer(1)]],
    const device int* path       [[buffer(2)]],
    const device uint* acc_meta  [[buffer(3)]],
    uint ch                      [[thread_position_in_grid]]
) {
    q38_gdn_commit_conv_impl(conv_state, qkv, path, int(acc_meta[0]), ch);
}

kernel void q38_gdn_commit_ssm(
    device bfloat16_t* s_io   [[buffer(0)]],
    const device float* k     [[buffer(1)]],
    const device float* v     [[buffer(2)]],
    const device float* g     [[buffer(3)]],
    const device float* beta  [[buffer(4)]],
    const device int* path    [[buffer(5)]],
    constant int* path_len_in [[buffer(6)]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint3 tgid                [[threadgroup_position_in_grid]]
) {
    constexpr uint D = 128;
    const uint hv = tgid.z, hk = hv / 3u, dv = tgid.y * 4u + (tid >> 5), dk = tid & 31u;
    device vec<bfloat16_t, 4>* st = (device vec<bfloat16_t, 4>*)(s_io + (hv * D + dv) * D);
    st[dk] = vec<bfloat16_t, 4>(q38_gdn_ssm_advance(float4(st[dk]), k, v, g, beta, path, path_len_in[0], hv, hk, dv, dk));
}

kernel void q38_gdn_prefill_update_conv(
    device float* conv_state        [[buffer(0)]],
    const device bfloat16_t* qkv_lin[[buffer(1)]],
    constant uint* params           [[buffer(2)]],
    device float* cp_conv_out       [[buffer(3)]],
    uint gid                        [[thread_position_in_grid]]
) {
    constexpr uint QKV = 10240;
    if (gid >= QKV) return;
    const uint S = params[0], cp_row = params[1];
    float nv[3];
    for (uint j = 0u; j < 3u; ++j) {
        const int idx = int(S) - 3 + int(j);
        nv[j] = (idx < 0) ? conv_state[uint(idx + 3) * QKV + gid] : float(qkv_lin[uint(idx) * QKV + gid]);
    }
    if (cp_row >= 3u) {
        cp_conv_out[0u * QKV + gid] = float(qkv_lin[(cp_row - 3u) * QKV + gid]);
        cp_conv_out[1u * QKV + gid] = float(qkv_lin[(cp_row - 2u) * QKV + gid]);
        cp_conv_out[2u * QKV + gid] = float(qkv_lin[(cp_row - 1u) * QKV + gid]);
    }
    conv_state[0u * QKV + gid] = nv[0];
    conv_state[1u * QKV + gid] = nv[1];
    conv_state[2u * QKV + gid] = nv[2];
}

kernel void q38_gdn_prefill_rec(
    const device float* q    [[buffer(0)]],
    const device float* k    [[buffer(1)]],
    const device float* v    [[buffer(2)]],
    const device float* g    [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    device bfloat16_t* s_io  [[buffer(5)]],
    device float* y          [[buffer(6)]],
    constant uint* S_in      [[buffer(7)]],
    uint tid                 [[thread_index_in_threadgroup]],
    uint3 tgid               [[threadgroup_position_in_grid]]
) {
    constexpr uint HV = 48, D = 128, HVD = 6144, HKD = 2048;
    const uint hv = tgid.z, hk = hv / 3u, dv = tgid.y * 4u + (tid >> 5), dk = tid & 31u;
    const uint S = S_in[0];
    device vec<bfloat16_t, 4>* s_row = (device vec<bfloat16_t, 4>*)(s_io + (hv * D + dv) * D);
    float4 state = float4(s_row[dk]);
    for (uint s = 0u; s < S; ++s) {
        const uint tok_base = s * HVD + hv * D;
        const uint qk_base = s * HKD + hk * D;
        const uint h_idx = s * HV + hv;
        const float4 k4 = *((const device float4*)(k + qk_base + 4u * dk));
        const float4 q4 = *((const device float4*)(q + qk_base + 4u * dk));
        state *= g[h_idx];
        const float4 prod_k = state * k4;
        const float kv = simd_sum((prod_k.x + prod_k.y) + (prod_k.z + prod_k.w));
        state = fma(k4, float4((v[tok_base + dv] - kv) * beta[h_idx]), state);
        const float4 prod_q = state * q4;
        const float out_val = simd_sum((prod_q.x + prod_q.y) + (prod_q.z + prod_q.w));
        if (dk == 0u) y[tok_base + dv] = out_val;
    }
    s_row[dk] = vec<bfloat16_t, 4>(state);
}

kernel void q38_gdn_prefill_pipe(
    const device float* q     [[buffer(0)]], // [S, 16, 128]
    const device float* k     [[buffer(1)]], // [S, 16, 128]
    const device float* v     [[buffer(2)]], // [S, 48, 128]
    const device float* g     [[buffer(3)]], // [S, 48]
    const device float* beta  [[buffer(4)]], // [S, 48]
    device bfloat16_t* s_io   [[buffer(5)]], // [48, 128, 128] bf16 (in-place)
    device float* y           [[buffer(6)]], // [S, 48, 128]
    constant uint* params     [[buffer(7)]], // [S, cp_row]
    device bfloat16_t* cp_s_out [[buffer(8)]], // [48, 128, 128] bf16 (valid when cp_row > 0)
    uint tid                  [[thread_index_in_threadgroup]],
    uint2 tgid                [[threadgroup_position_in_grid]] // (dv_blk=0..7, hv=0..47)
) {
    constexpr uint TB = 12u, DB = 16u, D = 128u, HK = 16u, HV = 48u;
    const uint S = params[0];
    const uint cp_row = params[1];
    const uint hv = tgid.y;
    const uint hk = hv / 3u;
    const uint dv0 = tgid.x * DB;
    const uint rg = tid >> 3u;   // 0..15
    const uint seg = tid & 7u;   // 0..7

    threadgroup float k_s[TB][D];
    threadgroup float q_s[TB][D];
    threadgroup float v_s[TB][DB];
    threadgroup float g_s[TB];
    threadgroup float b_s[TB];

    device vec<bfloat16_t, 4>* s_row = (device vec<bfloat16_t, 4>*)(s_io + (size_t)(hv * D + dv0 + rg) * D);
    float4 st[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) st[i] = float4(s_row[seg + 8u * i]);

    const device float* k_base = k + hk * D;
    const device float* q_base = q + hk * D;
    const device float* v_base = v + hv * D + dv0;
    device float* y_base = y + hv * D + dv0;
    constexpr size_t krow = (size_t)HK * D;
    constexpr size_t vrow = (size_t)HV * D;

    for (uint t0 = 0u; t0 < S; t0 += TB) {
        const uint tt = min(TB, S - t0);
        for (uint j = 0u; j < 3u; ++j) {
            const uint p = tid + j * 128u;
            if (p < tt * 32u) {
                const uint r = p >> 5u;
                const uint c4 = p & 31u;
                const size_t off = (size_t)(t0 + r) * krow + 4u * c4;
                *(threadgroup float4*)(&k_s[r][4u * c4]) = *(const device float4*)(k_base + off);
                *(threadgroup float4*)(&q_s[r][4u * c4]) = *(const device float4*)(q_base + off);
            }
        }
        if (tid < tt * 4u) {
            const uint r = tid >> 2u;
            const uint c4 = tid & 3u;
            *(threadgroup float4*)(&v_s[r][4u * c4]) = *(const device float4*)(v_base + (size_t)(t0 + r) * vrow + 4u * c4);
        }
        if (tid < tt) {
            g_s[tid] = g[(size_t)(t0 + tid) * HV + hv];
            b_s[tid] = beta[(size_t)(t0 + tid) * HV + hv];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0u; t < tt; ++t) {
            const float gc = g_s[t];
            const float bc = b_s[t];
            const float vc = v_s[t][rg];
            float4 kc[4];
            float2 a2 = float2(0.0f);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                kc[i] = *(const threadgroup float4*)(&k_s[t][4u * (seg + 8u * i)]);
                st[i] *= gc;
                a2 = fma(st[i].xy, kc[i].xy, a2);
                a2 = fma(st[i].zw, kc[i].zw, a2);
            }
            float p = a2.x + a2.y;
            p += simd_shuffle_xor(p, 4u);
            p += simd_shuffle_xor(p, 2u);
            p += simd_shuffle_xor(p, 1u);
            const float delta = (vc - p) * bc;
            float2 o2 = float2(0.0f);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const float4 qc = *(const threadgroup float4*)(&q_s[t][4u * (seg + 8u * i)]);
                st[i] = fma(kc[i], float4(delta), st[i]);
                o2 = fma(st[i].xy, qc.xy, o2);
                o2 = fma(st[i].zw, qc.zw, o2);
            }
            float o = o2.x + o2.y;
            o += simd_shuffle_xor(o, 4u);
            o += simd_shuffle_xor(o, 2u);
            o += simd_shuffle_xor(o, 1u);
            if (seg == 0u) y_base[(size_t)(t0 + t) * vrow + rg] = o;
            if (cp_row > 0u && t0 + t + 1u == cp_row) {
                device vec<bfloat16_t, 4>* cp_p = (device vec<bfloat16_t, 4>*)(cp_s_out + (size_t)(hv * D + dv0 + rg) * D);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) cp_p[seg + 8u * i] = vec<bfloat16_t, 4>(st[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) s_row[seg + 8u * i] = vec<bfloat16_t, 4>(st[i]);
}



// 4. Full-Attn: Q/KV Norm+RoPE, SDPA Verify (single/partial/paged/q8), Prefill SDPA, Compaction
inline bfloat16_t q38_norm_partial_rope_hd256(
    float v, const device float* norm_w, const device float* cos_row, const device float* sin_row,
    float eps, uint tid, threadgroup float* red, threadgroup bfloat16_t* sh
) {
    constexpr uint RD = 64;
    const float inv = dmlx_tg_rmsnorm_inv256(v * v, 1.0f / 256.0f, eps, red, tid);
    bfloat16_t qn = bfloat16_t((v * inv) * norm_w[tid]);
    if (tid < RD) sh[tid] = qn;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < RD) {
        const float xv = float(sh[tid]);
        const float rv = (tid < 32u) ? -float(sh[tid + 32u]) : float(sh[tid - 32u]);
        return bfloat16_t(xv * cos_row[tid] + rv * sin_row[tid]);
    }
    return qn;
}

template <bool TRANSPOSED_L8, bool DO_WHT>
kernel void q38_q_norm_rope_tpl(
    const device bfloat16_t* q_packed [[buffer(0)]],
    const device float* q_norm_w      [[buffer(1)]],
    const device float* cos_in        [[buffer(2)]],
    const device float* sin_in        [[buffer(3)]],
    device bfloat16_t* q_out          [[buffer(4)]],
    constant uint* params             [[buffer(5)]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint2 tgid                        [[threadgroup_position_in_grid]]
) {
    constexpr uint H = 24, D = 256, RD = 64;
    const uint L = params[0];
    const float eps = as_type<float>(params[1]);
    const uint h = tgid.x, l = tgid.y;
    if (!TRANSPOSED_L8 && (l >= L || h >= H)) return;
    device bfloat16_t* out_row = TRANSPOSED_L8 ? (q_out + (h * 8u + l) * D) : (q_out + (l * H + h) * D);
    if (TRANSPOSED_L8 && l >= L) { out_row[tid] = bfloat16_t(0.0f); return; }
    const device bfloat16_t* in_row = q_packed + (l * H + h) * (2u * D);
    threadgroup float red[8];
    threadgroup bfloat16_t sh[RD];
    bfloat16_t qrot = q38_norm_partial_rope_hd256(float(in_row[tid]), q_norm_w, cos_in + l * RD, sin_in + l * RD, eps, tid, red, sh);
    if (DO_WHT) {
        threadgroup float wbuf[256];
        wbuf[tid] = float(qrot);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dmlx_wht256_tg(wbuf, tid);
        out_row[tid] = bfloat16_t(wbuf[tid]);
    } else {
        out_row[tid] = qrot;
    }
}

template [[host_name("q38_attn_q_norm_rope")]] kernel void q38_q_norm_rope_tpl<true, false>(
    const device bfloat16_t*, const device float*, const device float*, const device float*, device bfloat16_t*, constant uint*, uint, uint2);
template [[host_name("q38_attn_q_norm_rope_wht")]] kernel void q38_q_norm_rope_tpl<true, true>(
    const device bfloat16_t*, const device float*, const device float*, const device float*, device bfloat16_t*, constant uint*, uint, uint2);
template [[host_name("q38_prefill_q_norm_rope")]] kernel void q38_q_norm_rope_tpl<false, false>(
    const device bfloat16_t*, const device float*, const device float*, const device float*, device bfloat16_t*, constant uint*, uint, uint2);

template <uint TAG>
kernel void q38_kv_norm_rope_write_bf16_tpl(
    const device bfloat16_t* k_lin [[buffer(0)]],
    const device bfloat16_t* v_lin [[buffer(1)]],
    const device float* k_norm_w   [[buffer(2)]],
    const device float* cos_in     [[buffer(3)]],
    const device float* sin_in     [[buffer(4)]],
    device bfloat16_t* k_slab      [[buffer(5)]],
    device bfloat16_t* v_slab      [[buffer(6)]],
    constant uint* params          [[buffer(7)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]]
) {
    constexpr uint HKV = 4, D = 256, RD = 64;
    const uint old_len = params[0], cap = params[1];
    const float eps = as_type<float>(params[2]);
    const uint h = tgid.x, l = tgid.y;
    const uint in_off = (l * HKV + h) * D;
    const size_t dst_off = ((size_t)h * (size_t)cap + (size_t)(old_len + l)) * D;
    v_slab[dst_off + tid] = v_lin[in_off + tid];
    threadgroup float red[8];
    threadgroup bfloat16_t sh[RD];
    k_slab[dst_off + tid] = q38_norm_partial_rope_hd256(float(k_lin[in_off + tid]), k_norm_w, cos_in + l * RD, sin_in + l * RD, eps, tid, red, sh);
}

template [[host_name("q38_attn_kv_norm_rope_write")]] kernel void q38_kv_norm_rope_write_bf16_tpl<0u>(
    const device bfloat16_t*, const device bfloat16_t*, const device float*, const device float*, const device float*, device bfloat16_t*, device bfloat16_t*, constant uint*, uint, uint2);

kernel void q38_attn_kv_norm_rope_write_q8(
    const device bfloat16_t* k_lin [[buffer(0)]],
    const device bfloat16_t* v_lin [[buffer(1)]],
    const device float* k_norm_w   [[buffer(2)]],
    const device float* cos_in     [[buffer(3)]],
    const device float* sin_in     [[buffer(4)]],
    device bfloat16_t* k_slab      [[buffer(5)]],
    device bfloat16_t* v_slab      [[buffer(6)]],
    device char* k_q8              [[buffer(7)]],
    device half* k_sc              [[buffer(8)]],
    device char* v_q8              [[buffer(9)]],
    device half* v_sc              [[buffer(10)]],
    constant uint* params          [[buffer(11)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]]
) {
    constexpr uint HKV = 4, D = 256, RD = 64;
    const uint bf16_old = params[0], bf16_cap = params[1];
    const float eps = as_type<float>(params[2]);
    const uint q8_old = params[3], q8_cap = params[4];
    const uint h = tgid.x, l = tgid.y;
    const uint in_off = (l * HKV + h) * D;
    const size_t bf16_dst = ((size_t)h * (size_t)bf16_cap + (size_t)(bf16_old + l)) * D;
    const size_t q8_dst = ((size_t)h * (size_t)q8_cap + (size_t)(q8_old + l)) * D;
    const size_t sc_dst = (size_t)h * (size_t)q8_cap + (size_t)(q8_old + l);

    const bfloat16_t v_val = v_lin[in_off + tid];
    v_slab[bf16_dst + tid] = v_val;
    threadgroup float red[8];
    threadgroup bfloat16_t sh[RD];
    const bfloat16_t krot_bf = q38_norm_partial_rope_hd256(float(k_lin[in_off + tid]), k_norm_w, cos_in + l * RD, sin_in + l * RD, eps, tid, red, sh);
    k_slab[bf16_dst + tid] = krot_bf;

    threadgroup float wbuf[256];
    wbuf[tid] = float(krot_bf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dmlx_wht256_tg(wbuf, tid);
    const float k_scale = max(dmlx_tg_absmax256(wbuf[tid], red, tid) / 127.0f, 1e-6f);
    k_q8[q8_dst + tid] = char(clamp(rint(wbuf[tid] / k_scale), -127.0f, 127.0f));
    if (tid == 0u) k_sc[sc_dst] = half(k_scale);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    wbuf[tid] = float(v_val);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dmlx_wht256_tg(wbuf, tid);
    const float v_scale = max(dmlx_tg_absmax256(wbuf[tid], red, tid) / 127.0f, 1e-6f);
    v_q8[q8_dst + tid] = char(clamp(rint(wbuf[tid] / v_scale), -127.0f, 127.0f));
    if (tid == 0u) v_sc[sc_dst] = half(v_scale);
}

// Unified FlashAttention verify softmax step (shared across single, partial, and paged partial).
template <int SS, int PS>
inline void q38_sdpa_tile_softmax(
    threadgroup float* Sp, threadgroup bfloat16_t* P,
    threadgroup float* st_m, threadgroup float* st_l, threadgroup float* st_a,
    uint q_local, uint ltid, int r, int cp, float sv0, float sv1
) {
    float rmax = max(sv0, sv1);
    for (int off = 1; off < 16; off <<= 1) rmax = max(rmax, simd_shuffle_xor(rmax, ushort(off)));
    const uint mr = q_local * 8u + uint(r);
    float m_old = st_m[mr];
    float m_new = max(m_old, rmax);
    float p0 = (m_new == -INFINITY) ? 0.0f : exp(sv0 - m_new);
    float p1 = (m_new == -INFINITY) ? 0.0f : exp(sv1 - m_new);
    P[mr * PS + cp + 0] = bfloat16_t(p0);
    P[mr * PS + cp + 1] = bfloat16_t(p1);
    float rsum = p0 + p1;
    for (int off = 1; off < 16; off <<= 1) rsum += simd_shuffle_xor(rsum, ushort(off));
    if ((ltid & 15u) == 0u) {
        float alpha = (m_new == -INFINITY) ? 1.0f : exp(m_old - m_new);
        st_a[mr] = alpha;
        st_l[mr] = st_l[mr] * alpha + rsum;
        st_m[mr] = m_new;
    }
}

template <int QG, int SS, int PS>
struct Q38SdpaTg {
    float Sp[QG * 4 * 8 * SS];
    bfloat16_t P[QG * 8 * PS];
    float st_m[QG * 8];
    float st_l[QG * 8];
    float st_a[QG * 8];
};

template <bool IS_SPLIT>
inline void q38_sdpa_verify_dense_impl(
    const device bfloat16_t* q, const device bfloat16_t* k, const device bfloat16_t* v,
    constant uint* params, const device uchar* mask_in,
    device half* out, const device bfloat16_t* q_pack,
    device float* o_part, device float* ml_part,
    const device bfloat16_t* pk, const device bfloat16_t* pv,
    threadgroup Q38SdpaTg<IS_SPLIT ? 6 : 1, IS_SPLIT ? 32 : 36, IS_SPLIT ? 32 : 40>& tg,
    uint tid, uint2 tgid
) {
    constexpr int D = 256, BK = 32;
    constexpr int SS = IS_SPLIT ? 32 : 36;
    constexpr int PS = IS_SPLIT ? 32 : 40;
    const uint q_local = IS_SPLIT ? (tid / 128u) : 0u;
    const uint ltid = IS_SPLIT ? (tid % 128u) : tid;
    const uint sg = ltid >> 5u;
    const uint lane = ltid & 31u;
    const int h = IS_SPLIT ? int(tgid.x) : (int(tgid.x) / 6);
    const int qh = IS_SPLIT ? int(tgid.x * 6u + q_local) : int(tgid.x);
    const int split = IS_SPLIT ? int(tgid.y) : 0;

    const int T = int(params[0]), L = int(params[1]), chunk = int(params[2]);
    const float scale = as_type<float>(params[4]);
    const bool use_mask = params[5] != 0u;
    const int mask_prefix_len = int(params[6]), cap = int(params[7]);
    const int prefix_len = int(params[8]), prefix_cap = int(params[9]);
    const int t_begin = IS_SPLIT ? (split * chunk) : 0;
    const int t_end = IS_SPLIT ? min(t_begin + chunk, T) : T;
    const size_t khs = (size_t)cap * D, pkhs = (size_t)prefix_cap * D;
    const int tail_T = T - prefix_len;
    if (IS_SPLIT && t_begin >= t_end) {
        if (ltid < 8u) {
            ml_part[((split * 24 + qh) * 8 + int(ltid)) * 2] = -INFINITY;
            ml_part[((split * 24 + qh) * 8 + int(ltid)) * 2 + 1] = 0.0f;
        }
        return;
    }

    threadgroup float* Sp = tg.Sp;
    threadgroup bfloat16_t* P = tg.P;
    threadgroup float* st_m = tg.st_m;
    threadgroup float* st_l = tg.st_l;
    threadgroup float* st_a = tg.st_a;

    const device bfloat16_t* qp = q + qh * 8 * D + int(sg) * 64;
    simdgroup_matrix<bfloat16_t, 8, 8> qa[8];
    #pragma unroll
    for (int dk = 0; dk < 8; ++dk) simdgroup_load(qa[dk], qp + dk * 8, D);
    const device bfloat16_t* kh = k + (size_t)h * khs + int(sg) * 64;
    const device bfloat16_t* vh = v + (size_t)h * khs + int(sg) * 64;
    const device bfloat16_t* pkh = pk + (size_t)h * pkhs + int(sg) * 64;
    const device bfloat16_t* pvh = pv + (size_t)h * pkhs + int(sg) * 64;

    simdgroup_matrix<float, 8, 8> o[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = simdgroup_matrix<float, 8, 8>(0.0f);
    if (ltid < 8u) { st_m[q_local * 8u + ltid] = -INFINITY; st_l[q_local * 8u + ltid] = 0.0f; }
    short qid = short(lane >> 2u);
    short fm = (qid & 4) + short((lane >> 1u) & 3u);
    short fn = ((qid & 2) << 1) + short((lane & 1u) << 1);
    const int fast_limit = min(t_end, use_mask ? mask_prefix_len : (T - L));

    for (int t0 = t_begin; t0 < t_end; ) {
        const bool in_prefix = (t0 < prefix_len);
        const int seg_end = in_prefix ? min(t_end, prefix_len) : t_end;
        const int step = min(BK, seg_end - t0);
        const bool is_fast = (step == BK) && (t0 + BK <= fast_limit);
        const device bfloat16_t* kh_seg = in_prefix ? pkh : kh;
        const device bfloat16_t* vh_seg = in_prefix ? pvh : vh;
        const int seg_off = in_prefix ? 0 : prefix_len;
        const int seg_T = in_prefix ? prefix_len : tail_T;
        #pragma unroll
        for (int c = 0; c < 4; c += 2) {
            int ts0 = is_fast ? (t0 - seg_off + c * 8) : max(0, min(t0 - seg_off + c * 8, seg_T - 8));
            int ts1 = is_fast ? (t0 - seg_off + (c + 1) * 8) : max(0, min(t0 - seg_off + (c + 1) * 8, seg_T - 8));
            simdgroup_matrix<float, 8, 8> s0 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> s1 = simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                simdgroup_matrix<bfloat16_t, 8, 8> kb0, kb1;
                simdgroup_load(kb0, kh_seg + (size_t)ts0 * D + dk * 8, D, ulong2(0, 0), true);
                simdgroup_load(kb1, kh_seg + (size_t)ts1 * D + dk * 8, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s0, qa[dk], kb0, s0);
                simdgroup_multiply_accumulate(s1, qa[dk], kb1, s1);
            }
            simdgroup_store(s0, Sp + (q_local * 4u + sg) * (8 * SS) + c * 8, SS);
            simdgroup_store(s1, Sp + (q_local * 4u + sg) * (8 * SS) + (c + 1) * 8, SS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            int r = int(ltid) >> 4, cp = (int(ltid) & 15) * 2;
            const uint spb = q_local * (4 * 8 * SS) + uint(r) * SS;
            float sv[2];
            if (is_fast) {
                const bool ok = (r < L);
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    int col = cp + e;
                    float val = Sp[spb + col] + Sp[spb + 8 * SS + col] + Sp[spb + 16 * SS + col] + Sp[spb + 24 * SS + col];
                    sv[e] = ok ? (val * scale) : -INFINITY;
                }
            } else {
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    int col = cp + e, c = col >> 3, base = t0 + c * 8;
                    int key = seg_off + max(0, min(base - seg_off, seg_T - 8)) + (col & 7);
                    bool ok = r < L && key >= base && key < seg_end;
                    if (use_mask) { if (ok && key >= mask_prefix_len) ok = mask_in[r * L + (key - mask_prefix_len)] != 0; }
                    else ok = ok && key <= T - L + r;
                    float val = Sp[spb + col] + Sp[spb + 8 * SS + col] + Sp[spb + 16 * SS + col] + Sp[spb + 24 * SS + col];
                    sv[e] = ok ? (val * scale) : -INFINITY;
                }
            }
            q38_sdpa_tile_softmax<SS, PS>(Sp, P, st_m, st_l, st_a, q_local, ltid, r, cp, sv[0], sv[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float alpha = st_a[q_local * 8u + uint(fm)];
        #pragma unroll
        for (int j = 0; j < 8; ++j) { o[j].thread_elements()[0] *= alpha; o[j].thread_elements()[1] *= alpha; }
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            simdgroup_matrix<bfloat16_t, 8, 8> pa;
            simdgroup_load(pa, P + q_local * (8 * PS) + kt * 8, PS);
            int ts = is_fast ? (t0 - seg_off + kt * 8) : max(0, min(t0 - seg_off + kt * 8, seg_T - 8));
            #pragma unroll
            for (int j = 0; j < 8; j += 2) {
                simdgroup_matrix<bfloat16_t, 8, 8> vb0, vb1;
                simdgroup_load(vb0, vh_seg + (size_t)ts * D + j * 8, D);
                simdgroup_load(vb1, vh_seg + (size_t)ts * D + (j + 1) * 8, D);
                simdgroup_multiply_accumulate(o[j], pa, vb0, o[j]);
                simdgroup_multiply_accumulate(o[j + 1], pa, vb1, o[j + 1]);
            }
        }
        t0 += step;
    }
    if (IS_SPLIT) {
        device float* ob = o_part + ((split * 24 + qh) * 8) * D + int(sg) * 64;
        #pragma unroll
        for (int j = 0; j < 8; ++j) simdgroup_store(o[j], ob + j * 8, D);
        if (ltid < 8u) {
            ml_part[((split * 24 + qh) * 8 + int(ltid)) * 2] = st_m[q_local * 8u + ltid];
            ml_part[((split * 24 + qh) * 8 + int(ltid)) * 2 + 1] = st_l[q_local * 8u + ltid];
        }
    } else if (fm < L) {
        const float total = st_l[fm];
        const uint col_base = uint(sg) * 64u + uint(fn);
        const device bfloat16_t* gb = q_pack + (uint(fm) * 24u + uint(qh)) * 512u + 256u + col_base;
        device half* ob = out + (uint(fm) * 24u + uint(qh)) * 256u + col_base;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float av0 = float(bfloat16_t(o[j].thread_elements()[0] / total));
            const float av1 = float(bfloat16_t(o[j].thread_elements()[1] / total));
            ob[j * 8 + 0] = half(bfloat16_t(av0 * (1.0f / (1.0f + exp(-float(gb[j * 8 + 0]))))));
            ob[j * 8 + 1] = half(bfloat16_t(av1 * (1.0f / (1.0f + exp(-float(gb[j * 8 + 1]))))));
        }
    }
}

kernel void q38_sdpa_verify_single(
    const device bfloat16_t* q      [[buffer(0)]],
    const device bfloat16_t* k      [[buffer(1)]],
    const device bfloat16_t* v      [[buffer(2)]],
    constant uint* params           [[buffer(3)]],
    const device uchar* mask_in     [[buffer(4)]],
    device half* out                [[buffer(5)]],
    const device bfloat16_t* q_pack [[buffer(6)]],
    const device bfloat16_t* pk     [[buffer(7)]],
    const device bfloat16_t* pv     [[buffer(8)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint2 tgid                      [[threadgroup_position_in_grid]]
) {
    threadgroup Q38SdpaTg<1, 36, 40> tg;
    q38_sdpa_verify_dense_impl<false>(q, k, v, params, mask_in, out, q_pack, nullptr, nullptr, pk, pv, tg, tid, tgid);
}

kernel void q38_sdpa_verify_partial(
    const device bfloat16_t* q  [[buffer(0)]],
    const device bfloat16_t* k  [[buffer(1)]],
    const device bfloat16_t* v  [[buffer(2)]],
    constant uint* params       [[buffer(3)]],
    const device uchar* mask_in [[buffer(4)]],
    device float* o_part        [[buffer(5)]],
    device float* ml_part       [[buffer(6)]],
    const device bfloat16_t* pk [[buffer(7)]],
    const device bfloat16_t* pv [[buffer(8)]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint2 tgid                  [[threadgroup_position_in_grid]]
) {
    threadgroup Q38SdpaTg<6, 32, 32> tg;
    q38_sdpa_verify_dense_impl<true>(q, k, v, params, mask_in, nullptr, nullptr, o_part, ml_part, pk, pv, tg, tid, tgid);
}

kernel void q38_sdpa_verify_combine(
    const device float* o_part      [[buffer(0)]],
    const device float* ml_part     [[buffer(1)]],
    constant uint* params           [[buffer(2)]],
    device half* out                [[buffer(3)]],
    const device bfloat16_t* q_pack [[buffer(4)]],
    uint d                          [[thread_index_in_threadgroup]],
    uint2 tgid                      [[threadgroup_position_in_grid]]
) {
    constexpr int D = 256;
    const int r = int(tgid.x), qh = int(tgid.y), n_splits = int(params[3]);
    float M = -INFINITY;
    for (int s = 0; s < n_splits; ++s) M = max(M, ml_part[((s * 24 + qh) * 8 + r) * 2]);
    float total = 0.0f, acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        int idx = (s * 24 + qh) * 8 + r;
        float m = ml_part[idx * 2];
        if (m == -INFINITY) continue;
        float w = exp(m - M);
        total += w * ml_part[idx * 2 + 1];
        acc += w * o_part[idx * D + d];
    }
    const float av = float(bfloat16_t(acc / total));
    const float gv = float(q_pack[(uint(r) * 24u + uint(qh)) * 512u + 256u + d]);
    out[(uint(r) * 24u + uint(qh)) * 256u + d] = half(bfloat16_t(av * (1.0f / (1.0f + exp(-gv)))));
}

kernel void q38_sdpa_verify_q8(
    const device bfloat16_t* q      [[buffer(0)]],
    const device char* k_q8         [[buffer(1)]],
    const device half* k_sc         [[buffer(2)]],
    const device char* v_q8         [[buffer(3)]],
    const device half* v_sc         [[buffer(4)]],
    constant uint* params           [[buffer(5)]],
    const device uchar* mask_in     [[buffer(6)]],
    device half* out                [[buffer(7)]],
    const device bfloat16_t* q_pack [[buffer(8)]],
    uint3 tid3                      [[thread_position_in_threadgroup]],
    uint3 tgid                      [[threadgroup_position_in_grid]]
) {
    threadgroup DmlxSdpaQ8Tg tg;
    const uint qh = tgid.x, l = tgid.y;
    const uint T = params[0], L = params[1], mask_prefix = params[2], q8_cap = params[3];
    dmlx_sdpa_verify_q8_hd256_impl<false, half>(
        q + (qh * 8u + l) * 256u, k_q8, k_sc, v_q8, v_sc,
        q_pack + (l * 24u + qh) * 512u + 256u, mask_in, 0ul,
        out + (l * 24u + qh) * 256u, tg,
        qh / 6u, min(mask_prefix, T), T, mask_prefix, l, L, q8_cap, as_type<float>(params[4]), tid3.x);
}

kernel void q38_qmm_tile32_half(
    const device half* x          [[buffer(0)]],
    const device uchar* w         [[buffer(1)]],
    const device bfloat16_t* sc   [[buffer(2)]],
    const device bfloat16_t* bs   [[buffer(3)]],
    device bfloat16_t* out        [[buffer(4)]],
    constant uint* params         [[buffer(5)]], // [M, K, N]
    uint3 tid3                    [[thread_position_in_threadgroup]],
    uint3 tgid                    [[threadgroup_position_in_grid]])
{
    threadgroup float2 part[8 * 4 * 32];
    dmlx_q4_bf16_qmm_tile_impl<4, 2, 4, half, bfloat16_t, false>(
        x, w, sc, bs, out, params[0], params[1], params[2],
        tgid.y * 32u, (long)tgid.x * 16, tid3.x, part);
}

kernel void q38_silu_mul_to_half(
    const device bfloat16_t* gate [[buffer(0)]],
    const device bfloat16_t* up   [[buffer(1)]],
    device half* out              [[buffer(2)]],
    constant uint* total_in       [[buffer(3)]],
    uint gid                      [[thread_position_in_grid]])
{
    const uint total4 = total_in[0] >> 2u;
    if (gid >= total4) return;
    const float4 g = float4(((const device vec<bfloat16_t, 4>*)gate)[gid]);
    const float4 u = float4(((const device vec<bfloat16_t, 4>*)up)[gid]);
    const float4 s = g / (float4(1.0f) + exp(-g));
    ((device half4*)out)[gid] = half4(vec<bfloat16_t, 4>(s * u));
}



// 5. ANE FFN Join, Tap Copy, KV Compaction, and GPU-Chained Accept
kernel void q38_ane_join_add_rmsnorm(
    const device half* y             [[buffer(0)]],
    const device half* tx            [[buffer(1)]],
    device bfloat16_t* h_io          [[buffer(2)]],
    const device float* w            [[buffer(3)]],
    device half* normed_out          [[buffer(4)]],
    constant uint* params            [[buffer(5)]],
    const device bfloat16_t* gpu_ffn [[buffer(6)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint r                           [[threadgroup_position_in_grid]]
) {
    const float eps = as_type<float>(params[0]);
    const uint do_norm = params[1], has_gpu = params[2];
    const size_t y_stride = (size_t)(params[3] ? params[3] : 1280u);
    const float scale = float(y[5120u * y_stride + r]) * float(tx[r]);
    const size_t row_base = (size_t)r * 5120u;
    float vals[20];
    float local = 0.0f;
    for (uint j = 0u; j < 20u; ++j) {
        const uint col = tid + 256u * j;
        const float raw = float(y[(size_t)col * y_stride + r]) * scale +
                          (has_gpu ? float(gpu_ffn[row_base + col]) : 0.0f);
        const bfloat16_t rv = bfloat16_t(float(h_io[row_base + col]) + float(bfloat16_t(raw)));
        h_io[row_base + col] = rv;
        const float fv = float(rv);
        vals[j] = fv;
        local += fv * fv;
    }
    if (do_norm == 0u) return;
    threadgroup float red[8];
    const float inv = dmlx_tg_rmsnorm_inv256(local, 1.0f / 5120.0f, eps, red, tid);
    for (uint j = 0u; j < 20u; ++j) {
        const uint col = tid + 256u * j;
        normed_out[row_base + col] = half(bfloat16_t((vals[j] * inv) * w[col]));
    }
}

kernel void q38_ane_tap_copy(
    const device bfloat16_t* h_in [[buffer(0)]],
    device bfloat16_t* tap_out    [[buffer(1)]],
    constant uint* params         [[buffer(2)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint r                        [[threadgroup_position_in_grid]]
) {
    const size_t src_base = (size_t)r * 5120u;
    const size_t dst_base = (size_t)(params[0] + r) * 25600u + (size_t)params[1] * 5120u;
    for (uint j = 0u; j < 20u; ++j) {
        const uint c = tid + 256u * j;
        tap_out[dst_base + c] = h_in[src_base + c];
    }
}

kernel void q38_attn_kv_compact(
    device bfloat16_t* k_slab [[buffer(0)]],
    device bfloat16_t* v_slab [[buffer(1)]],
    const device int* path    [[buffer(2)]],
    constant uint* params     [[buffer(3)]],
    uint2 gid                 [[thread_position_in_grid]]
) {
    dmlx_kv_compact_bf16_impl<256u, false>(k_slab, v_slab, path, params[0], params[1], params[2], gid.y, gid.x);
}

kernel void q38_attn_kv_compact_gpu(
    device bfloat16_t* k_slab   [[buffer(0)]],
    device bfloat16_t* v_slab   [[buffer(1)]],
    const device int* path      [[buffer(2)]],
    constant uint* params       [[buffer(3)]],
    const device uint* acc_meta [[buffer(4)]],
    uint2 gid                   [[thread_position_in_grid]]
) {
    if (acc_meta[1] != 0u) return;
    dmlx_kv_compact_bf16_impl<256u, false>(k_slab, v_slab, path, params[0], params[1], acc_meta[0], gid.y, gid.x);
}

kernel void q38_tree_accept_gpu(
    const device int* argmax_ids  [[buffer(0)]],
    const device uint* verify_ids [[buffer(1)]],
    const device int* parents     [[buffer(2)]],
    device int* acc_path          [[buffer(3)]],
    device int* deferred_path     [[buffer(4)]],
    device uint* acc_meta         [[buffer(5)]],
    constant uint* params         [[buffer(6)]],
    uint tid                      [[thread_position_in_grid]]
) {
    dmlx_tree_accept_gpu_impl<true>(argmax_ids, verify_ids, parents, acc_path, deferred_path, acc_meta, params[0], params[1], tid);
}
