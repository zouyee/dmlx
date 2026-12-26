// ---------------------------------------------------------------------------
// GPU Token Embedding Lookup + Scaleless RMSNorm (zero-MLX token-ID entry)
// ---------------------------------------------------------------------------
kernel void muse_embed_rms_f32(
    device const uint *token_ids [[buffer(0)]],
    device const float *embed_w  [[buffer(1)]],
    device float *out            [[buffer(2)]],
    constant int &H              [[buffer(3)]],
    constant int &V              [[buffer(4)]],
    constant float &eps          [[buffer(5)]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]],
    uint t_idx                   [[threadgroup_position_in_grid]])
{
    threadgroup float red[33];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    const uint nsg = tg_size >> 5u;
    const int id = min(int(token_ids[t_idx]), V - 1);
    device const float *er = embed_w + (size_t)id * (size_t)H;
    device float *orow = out + (size_t)t_idx * (size_t)H;

    float sum_sq = 0.0f;
    for (int i = int(tid); i < H; i += int(tg_size)) {
        float v = er[i];
        sum_sq += v * v;
    }
    float total = dmlx_tg_sum(sum_sq, red, lane, sg, nsg);
    float inv_rms = rsqrt(total / float(H) + eps);
    for (int i = int(tid); i < H; i += int(tg_size)) {
        orow[i] = er[i] * inv_rms;
    }
}

kernel void muse_embed_rms_bf16(
    device const uint *token_ids [[buffer(0)]],
    device const bfloat *embed_w [[buffer(1)]],
    device float *out            [[buffer(2)]],
    constant int &H              [[buffer(3)]],
    constant int &V              [[buffer(4)]],
    constant float &eps          [[buffer(5)]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]],
    uint t_idx                   [[threadgroup_position_in_grid]])
{
    threadgroup float red[33];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    const uint nsg = tg_size >> 5u;
    const int id = min(int(token_ids[t_idx]), V - 1);
    device const bfloat *er = embed_w + (size_t)id * (size_t)H;
    device float *orow = out + (size_t)t_idx * (size_t)H;

    float sum_sq = 0.0f;
    for (int i = int(tid); i < H; i += int(tg_size)) {
        float v = float(er[i]);
        sum_sq += v * v;
    }
    float total = dmlx_tg_sum(sum_sq, red, lane, sg, nsg);
    float inv_rms = rsqrt(total / float(H) + eps);
    for (int i = int(tid); i < H; i += int(tg_size)) {
        orow[i] = float(er[i]) * inv_rms;
    }
}

kernel void muse_embed_rms_q4(
    device const uint *token_ids [[buffer(0)]],
    device const uint *w_q4      [[buffer(1)]],
    device const bfloat *scales  [[buffer(2)]],
    device const bfloat *biases  [[buffer(3)]],
    device float *out            [[buffer(4)]],
    constant int &H              [[buffer(5)]],
    constant int &V              [[buffer(6)]],
    constant int &group_size     [[buffer(7)]],
    constant float &eps          [[buffer(8)]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]],
    uint t_idx                   [[threadgroup_position_in_grid]])
{
    threadgroup float red[33];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    const uint nsg = tg_size >> 5u;
    const int id = min(int(token_ids[t_idx]), V - 1);
    const int packed_h = H >> 3;
    const int groups_h = H / group_size;
    device const uint *wr = w_q4 + (size_t)id * (size_t)packed_h;
    device const bfloat *sr = scales + (size_t)id * (size_t)groups_h;
    device const bfloat *br = biases + (size_t)id * (size_t)groups_h;
    device float *orow = out + (size_t)t_idx * (size_t)H;

    float sum_sq = 0.0f;
    for (int i = int(tid); i < H; i += int(tg_size)) {
        uint word = wr[i >> 3];
        float q = float((word >> ((i & 7) * 4)) & 0xFu);
        int g = i / group_size;
        float v = q * float(sr[g]) + float(br[g]);
        orow[i] = v;
        sum_sq += v * v;
    }
    float total = dmlx_tg_sum(sum_sq, red, lane, sg, nsg);
    float inv_rms = rsqrt(total / float(H) + eps);
    for (int i = int(tid); i < H; i += int(tg_size)) {
        orow[i] *= inv_rms;
    }
}

// Dual-output centered RMSNorm: writes both FP32 (for reference F32 linears)
// and BF16 (for bandwidth-saturated Q4/BF16 GEMV & simdgroup MMA).
kernel void muse_centered_rms_norm(
    device const float *x   [[buffer(0)]],
    device const float *w   [[buffer(1)]],
    device float *out_f32   [[buffer(2)]],
    device bfloat *out_bf16 [[buffer(3)]],
    constant int &H         [[buffer(4)]],
    constant float &eps     [[buffer(5)]],
    constant int &out_f16   [[buffer(6)]],
    uint tid                [[thread_index_in_threadgroup]],
    uint tg_size            [[threads_per_threadgroup]],
    uint t_idx              [[threadgroup_position_in_grid]])
{
    threadgroup float red[33];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    const uint nsg = tg_size >> 5u;
    device const float *xr = x + (size_t)t_idx * (size_t)H;
    device float *of = out_f32 + (size_t)t_idx * (size_t)H;
    device bfloat *ob = out_bf16 + (size_t)t_idx * (size_t)H;
    device half *oh = (device half *)ob;

    float sum_sq = 0.0f;
    for (int i = int(tid); i < H; i += int(tg_size)) {
        float v = xr[i];
        sum_sq += v * v;
    }
    float total = dmlx_tg_sum(sum_sq, red, lane, sg, nsg);
    float inv_rms = rsqrt(total / float(H) + eps);
    if (out_f16 != 0) {
        for (int i = int(tid); i < H; i += int(tg_size)) {
            float val = xr[i] * inv_rms * (1.0f + w[i]);
            oh[i] = half(val);
        }
    } else {
        for (int i = int(tid); i < H; i += int(tg_size)) {
            float val = xr[i] * inv_rms * (1.0f + w[i]);
            of[i] = val;
            ob[i] = bfloat(val);
        }
    }
}

// Fused PostNorm + ResidualAdd + NextSublayerNorm (`addRmsResidualRms` pattern
// from splash MuseGlimmerTarget): computes
//   h_new = res + rms_norm(x, 1 + w_post, post_eps)
//   out   = rms_norm(h_new, next_centered ? (1 + w_next) : w_next, next_eps)
// in ONE dispatch, cutting 52-layer norm dispatches from 209 -> 105.
kernel void muse_post_norm_add_next_norm(
    device const float *res    [[buffer(0)]],
    device const float *x      [[buffer(1)]],
    device const float *w_post [[buffer(2)]],
    device const float *w_next [[buffer(3)]],
    device float *h_out        [[buffer(4)]],
    device float *norm_f32     [[buffer(5)]],
    device bfloat *norm_bf16   [[buffer(6)]],
    constant int &H            [[buffer(7)]],
    constant float &post_eps   [[buffer(8)]],
    constant float &next_eps   [[buffer(9)]],
    constant int &next_cent    [[buffer(10)]],
    constant int &out_f16      [[buffer(11)]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]],
    uint t_idx                 [[threadgroup_position_in_grid]])
{
    threadgroup float red[33];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    const uint nsg = tg_size >> 5u;
    const size_t row_off = (size_t)t_idx * (size_t)H;
    device const float *rr = res + row_off;
    device const float *xr = x + row_off;
    device float *ho = h_out + row_off;
    device float *nf = norm_f32 + row_off;
    device bfloat *nb = norm_bf16 + row_off;
    device half *nh = (device half *)nb;

    const int H4 = H >> 2;
    device const float4 *rr4 = (device const float4 *)rr;
    device const float4 *xr4 = (device const float4 *)xr;
    device const float4 *wp4 = (device const float4 *)w_post;
    device const float4 *wn4 = (device const float4 *)w_next;
    device float4 *ho4 = (device float4 *)ho;
    device float4 *nf4 = (device float4 *)nf;
    device half4 *nh4 = (device half4 *)nh;

    float sum_post = 0.0f;
    if ((H & 3) == 0) {
        for (int i = int(tid); i < H4; i += int(tg_size)) {
            float4 v = xr4[i];
            sum_post += dot(v, v);
        }
    } else {
        for (int i = int(tid); i < H; i += int(tg_size)) {
            float v = xr[i];
            sum_post += v * v;
        }
    }
    float inv_post = rsqrt(dmlx_tg_sum(sum_post, red, lane, sg, nsg) / float(H) + post_eps);

    float sum_next = 0.0f;
    if ((H & 3) == 0) {
        for (int i = int(tid); i < H4; i += int(tg_size)) {
            float4 hn = rr4[i] + xr4[i] * inv_post * (float4(1.0f) + wp4[i]);
            ho4[i] = hn;
            sum_next += dot(hn, hn);
        }
    } else {
        for (int i = int(tid); i < H; i += int(tg_size)) {
            float hn = rr[i] + xr[i] * inv_post * (1.0f + w_post[i]);
            ho[i] = hn;
            sum_next += hn * hn;
        }
    }
    float inv_next = rsqrt(dmlx_tg_sum(sum_next, red, lane, sg, nsg) / float(H) + next_eps);

    if (out_f16 != 0) {
        if ((H & 3) == 0) {
            const float c_add = next_cent ? 1.0f : 0.0f;
            for (int i = int(tid); i < H4; i += int(tg_size)) {
                float4 val = ho4[i] * inv_next * (float4(c_add) + wn4[i]);
                nh4[i] = half4(val);
            }
        } else {
            for (int i = int(tid); i < H; i += int(tg_size)) {
                float scale = next_cent ? (1.0f + w_next[i]) : w_next[i];
                float val = ho[i] * inv_next * scale;
                nh[i] = half(val);
            }
        }
    } else if ((H & 3) == 0) {
        const float c_add = next_cent ? 1.0f : 0.0f;
        for (int i = int(tid); i < H4; i += int(tg_size)) {
            float4 val = ho4[i] * inv_next * (float4(c_add) + wn4[i]);
            nf4[i] = val;
            int base = i << 2;
            nb[base + 0] = bfloat(val.x);
            nb[base + 1] = bfloat(val.y);
            nb[base + 2] = bfloat(val.z);
            nb[base + 3] = bfloat(val.w);
        }
    } else {
        for (int i = int(tid); i < H; i += int(tg_size)) {
            float scale = next_cent ? (1.0f + w_next[i]) : w_next[i];
            float val = ho[i] * inv_next * scale;
            nf[i] = val;
            nb[i] = bfloat(val);
        }
    }
}

// Fused ANE FFN output unpack (transposed [H+1, y_stride] fp16 * tx * hscale)
// + optional GPU tail FFN channel sum + post_feedforward_layernorm + residual add
// + next layer input_ln (or final_norm).
kernel void muse_ane_join_post_ffn_add_next_norm(
    device const float *res     [[buffer(0)]],
    device const half *ane_y    [[buffer(1)]],
    device const half *ane_tx   [[buffer(2)]],
    device const float *w_post  [[buffer(3)]],
    device const float *w_next  [[buffer(4)]],
    device float *h_out         [[buffer(5)]],
    device float *norm_f32      [[buffer(6)]],
    device bfloat *norm_bf16    [[buffer(7)]],
    constant int &H             [[buffer(8)]],
    constant uint &y_stride     [[buffer(9)]],
    constant float &post_eps    [[buffer(10)]],
    constant float &next_eps    [[buffer(11)]],
    constant int &next_cent     [[buffer(12)]],
    constant int &out_f16       [[buffer(13)]],
    device const float *gpu_ffn [[buffer(14)]],
    constant int &has_gpu_ffn   [[buffer(15)]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]],
    uint t_idx                  [[threadgroup_position_in_grid]])
{
    threadgroup float red[33];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    const uint nsg = tg_size >> 5u;
    const size_t row_off = (size_t)t_idx * (size_t)H;
    device const float *rr = res + row_off;
    device const float *gf = gpu_ffn + row_off;
    device float *ho = h_out + row_off;
    device float *nf = norm_f32 + row_off;
    device bfloat *nb = norm_bf16 + row_off;
    device half *nh = (device half *)nb;

    const float ane_scale = float(ane_tx[t_idx]) * float(ane_y[(size_t)H * (size_t)y_stride + (size_t)t_idx]);

    float sum_post = 0.0f;
    for (int i = int(tid); i < H; i += int(tg_size)) {
        float v = float(ane_y[(size_t)i * (size_t)y_stride + (size_t)t_idx]) * ane_scale +
                  (has_gpu_ffn ? gf[i] : 0.0f);
        sum_post += v * v;
    }
    float inv_post = rsqrt(dmlx_tg_sum(sum_post, red, lane, sg, nsg) / float(H) + post_eps);

    float sum_next = 0.0f;
    for (int i = int(tid); i < H; i += int(tg_size)) {
        float xv = float(ane_y[(size_t)i * (size_t)y_stride + (size_t)t_idx]) * ane_scale +
                   (has_gpu_ffn ? gf[i] : 0.0f);
        float hn = rr[i] + xv * inv_post * (1.0f + w_post[i]);
        ho[i] = hn;
        sum_next += hn * hn;
    }
    float inv_next = rsqrt(dmlx_tg_sum(sum_next, red, lane, sg, nsg) / float(H) + next_eps);

    if (out_f16 != 0) {
        for (int i = int(tid); i < H; i += int(tg_size)) {
            float scale = next_cent ? (1.0f + w_next[i]) : w_next[i];
            nh[i] = half(ho[i] * inv_next * scale);
        }
    } else {
        for (int i = int(tid); i < H; i += int(tg_size)) {
            float scale = next_cent ? (1.0f + w_next[i]) : w_next[i];
            float val = ho[i] * inv_next * scale;
            nf[i] = val;
            nb[i] = bfloat(val);
        }
    }
}

// ---------------------------------------------------------------------------
// Dense FP32 GEMV (toy/reference fallback, 4 simdgroups = 4 rows/TG)
// ---------------------------------------------------------------------------
kernel void muse_f32_matvec(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *out     [[buffer(2)]],
    constant int &K       [[buffer(3)]],
    constant int &N       [[buffer(4)]],
    uint2 tgid            [[threadgroup_position_in_grid]],
    uint tid              [[thread_index_in_threadgroup]])
{
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const int row = int(tgid.x * 4u + sg);
    const int t_idx = int(tgid.y);
    if (row >= N) return;
    device const float *xr = x + (size_t)t_idx * (size_t)K;
    device const float *wr = w + (size_t)row * (size_t)K;
    float acc = 0.0f;
    for (int k = int(lane); k < K; k += 32) {
        acc += xr[k] * wr[k];
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        out[(size_t)t_idx * (size_t)N + (size_t)row] = total;
    }
}

// ---------------------------------------------------------------------------
// Dense BF16 GEMV (T == 1 or K % 32 != 0): 4 simdgroups = 4 rows/TG, bfloat4
// ---------------------------------------------------------------------------
kernel void muse_bf16_gemv(
    device const bfloat *x [[buffer(0)]],
    device const bfloat *w [[buffer(1)]],
    device float *out      [[buffer(2)]],
    constant int &K        [[buffer(3)]],
    constant int &N        [[buffer(4)]],
    uint2 tgid             [[threadgroup_position_in_grid]],
    uint tid               [[thread_index_in_threadgroup]])
{
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const int row = int(tgid.x * 4u + sg);
    const int t_idx = int(tgid.y);
    if (row >= N) return;
    device const bfloat *xr = x + (size_t)t_idx * (size_t)K;
    device const bfloat *wr = w + (size_t)row * (size_t)K;
    float acc = 0.0f;
    if ((K & 3) == 0) {
        const int k4 = K >> 2;
        device const bfloat4 *x4 = (device const bfloat4 *)xr;
        device const bfloat4 *w4 = (device const bfloat4 *)wr;
        for (int i = int(lane); i < k4; i += 32) {
            acc += dot(float4(x4[i]), float4(w4[i]));
        }
    } else {
        for (int k = int(lane); k < K; k += 32) {
            acc += float(xr[k]) * float(wr[k]);
        }
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        out[(size_t)t_idx * (size_t)N + (size_t)row] = total;
    }
}

// ---------------------------------------------------------------------------
// Fused Single-Dispatch BF16 Q+K+V+Gate GEMV (T == 1): 4x fewer dispatches
// and shared L1 residency of `x` across all 4 attention projections.
// ---------------------------------------------------------------------------
kernel void muse_bf16_qkvg_gemv(
    device const bfloat *x    [[buffer(0)]],
    device const bfloat *wq   [[buffer(1)]],
    device const bfloat *wk   [[buffer(2)]],
    device const bfloat *wv   [[buffer(3)]],
    device const bfloat *wg   [[buffer(4)]],
    device float *out_q       [[buffer(5)]],
    device float *out_k       [[buffer(6)]],
    device float *out_v       [[buffer(7)]],
    device float *out_g       [[buffer(8)]],
    constant int &K           [[buffer(9)]],
    constant int &Nq          [[buffer(10)]],
    constant int &Nk          [[buffer(11)]],
    uint tgid_x               [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]])
{
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const int gid_row = int(tgid_x * 4u + sg);
    const int total_rows = 2 * Nq + 2 * Nk;
    if (gid_row >= total_rows) return;

    device const bfloat *wr;
    device float *dst;
    int local_row;
    if (gid_row < Nq) {
        local_row = gid_row;
        wr = wq + (size_t)local_row * (size_t)K;
        dst = out_q;
    } else if (gid_row < Nq + Nk) {
        local_row = gid_row - Nq;
        wr = wk + (size_t)local_row * (size_t)K;
        dst = out_k;
    } else if (gid_row < Nq + 2 * Nk) {
        local_row = gid_row - Nq - Nk;
        wr = wv + (size_t)local_row * (size_t)K;
        dst = out_v;
    } else {
        local_row = gid_row - Nq - 2 * Nk;
        wr = wg + (size_t)local_row * (size_t)K;
        dst = out_g;
    }

    float acc = 0.0f;
    if ((K & 3) == 0) {
        const int k4 = K >> 2;
        device const bfloat4 *x4 = (device const bfloat4 *)x;
        device const bfloat4 *w4 = (device const bfloat4 *)wr;
        for (int i = int(lane); i < k4; i += 32) {
            acc += dot(float4(x4[i]), float4(w4[i]));
        }
    } else {
        for (int k = int(lane); k < K; k += 32) {
            acc += float(x[k]) * float(wr[k]);
        }
    }
    float total = simd_sum(acc);
    if (lane == 0u) dst[local_row] = total;
}

// ---------------------------------------------------------------------------
// Fused BF16 MLP Gate + Up + SwiGLU GEMV (T == 1): reads `x` ONCE,
// eliminates both [1, I] intermediate writes and the separate SwiGLU dispatch.
// ---------------------------------------------------------------------------
kernel void muse_bf16_gate_up_swiglu_gemv(
    device const bfloat *x      [[buffer(0)]],
    device const bfloat *w_gate [[buffer(1)]],
    device const bfloat *w_up   [[buffer(2)]],
    device float *out_f32       [[buffer(3)]],
    device bfloat *out_bf16     [[buffer(4)]],
    constant int &K             [[buffer(5)]],
    constant int &N             [[buffer(6)]],
    uint tgid_x                 [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]])
{
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const int row = int(tgid_x * 4u + sg);
    if (row >= N) return;

    device const bfloat *wg = w_gate + (size_t)row * (size_t)K;
    device const bfloat *wu = w_up + (size_t)row * (size_t)K;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if ((K & 3) == 0) {
        const int k4 = K >> 2;
        device const bfloat4 *x4 = (device const bfloat4 *)x;
        device const bfloat4 *wg4 = (device const bfloat4 *)wg;
        device const bfloat4 *wu4 = (device const bfloat4 *)wu;
        for (int i = int(lane); i < k4; i += 32) {
            float4 xv = float4(x4[i]);
            acc_g += dot(xv, float4(wg4[i]));
            acc_u += dot(xv, float4(wu4[i]));
        }
    } else {
        for (int k = int(lane); k < K; k += 32) {
            float xv = float(x[k]);
            acc_g += xv * float(wg[k]);
            acc_u += xv * float(wu[k]);
        }
    }
    float g = simd_sum(acc_g);
    float u = simd_sum(acc_u);
    if (lane == 0u) {
        float val = dmlx_silu(g) * u;
        out_f32[row] = val;
        out_bf16[row] = bfloat(val);
    }
}

// ---------------------------------------------------------------------------
// Dense BF16 Simdgroup MMA (2 <= T <= 16, K % 32 == 0):
// Grid: (ceil(N/8), ceil(T/8), 1), TG: (128, 1, 1) (4 simdgroups split K).
// ---------------------------------------------------------------------------
kernel void muse_bf16_mma_sg4(
    device const bfloat *x [[buffer(0)]],
    device const bfloat *w [[buffer(1)]],
    device float *out      [[buffer(2)]],
    constant int &K        [[buffer(3)]],
    constant int &N        [[buffer(4)]],
    constant int &T        [[buffer(5)]],
    uint2 tgid             [[threadgroup_position_in_grid]],
    uint tid               [[thread_index_in_threadgroup]])
{
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint fm = dmlx_mma_fm(lane);
    const uint fn_ = dmlx_mma_fn(lane);

    const int col = int(tgid.x * 8u + fm);
    const int col_safe = min(col, N - 1);
    const int row0 = int(tgid.y * 8u + fn_);
    const int row1 = row0 + 1;
    const int r0_safe = min(row0, T - 1);
    const int r1_safe = min(row1, T - 1);

    device const bfloat *x0 = x + (size_t)r0_safe * (size_t)K + (size_t)(fm * 4u);
    device const bfloat *x1 = x + (size_t)r1_safe * (size_t)K + (size_t)(fm * 4u);
    device const bfloat *wr = w + (size_t)col_safe * (size_t)K + (size_t)(fn_ * 4u);

    simdgroup_matrix<float, 8, 8> acc = simdgroup_matrix<float, 8, 8>(0.0f);
    const int n_blocks = K >> 5;
    for (int b = int(sg); b < n_blocks; b += 4) {
        const size_t kb = (size_t)b * 32u;
        const bfloat4 va = *((device const bfloat4 *)(x0 + kb));
        const bfloat4 vb = *((device const bfloat4 *)(x1 + kb));
        const bfloat4 wa = *((device const bfloat4 *)(wr + kb));
        const bfloat4 wb = *((device const bfloat4 *)(wr + kb + 4u));
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            simdgroup_matrix<bfloat, 8, 8> ma, mb;
            ma.thread_elements()[0] = wa[j];
            ma.thread_elements()[1] = wb[j];
            mb.thread_elements()[0] = va[j];
            mb.thread_elements()[1] = vb[j];
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
    }

    threadgroup float2 part[4 * 32];
    part[sg * 32u + lane] = float2(acc.thread_elements()[0], acc.thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && col < N) {
        float2 tot = part[lane] + part[32u + lane] + part[64u + lane] + part[96u + lane];
        if (row0 < T) out[(size_t)row0 * (size_t)N + (size_t)col] = tot.x;
        if (row1 < T) out[(size_t)row1 * (size_t)N + (size_t)col] = tot.y;
    }
}

// Fast 16-nibble (uint2) Q4 dot product within a single 64-elem group:
// 1x scale/bias load per 16 weights + branchless half2 0x64006400u dequant.
static inline float muse_q4_dot16(
    const uint2 w2,
    device const bfloat4 *x4,
    const float sc,
    const float bi
) {
    const float4 x0 = float4(x4[0]);
    const float4 x1 = float4(x4[1]);
    const float4 x2 = float4(x4[2]);
    const float4 x3 = float4(x4[3]);
    const uint w0 = w2.x;
    const uint w1 = w2.y;
    const float4 q0 = float4(float(w0 & 0xFu), float((w0 >> 4) & 0xFu), float((w0 >> 8) & 0xFu), float((w0 >> 12) & 0xFu));
    const float4 q1 = float4(float((w0 >> 16) & 0xFu), float((w0 >> 20) & 0xFu), float((w0 >> 24) & 0xFu), float((w0 >> 28) & 0xFu));
    const float4 q2 = float4(float(w1 & 0xFu), float((w1 >> 4) & 0xFu), float((w1 >> 8) & 0xFu), float((w1 >> 12) & 0xFu));
    const float4 q3 = float4(float((w1 >> 16) & 0xFu), float((w1 >> 20) & 0xFu), float((w1 >> 24) & 0xFu), float((w1 >> 28) & 0xFu));
    const float dp = dot(x0, q0) + dot(x1, q1) + dot(x2, q2) + dot(x3, q3);
    const float4 xs = x0 + x1 + x2 + x3;
    const float xsum = xs.x + xs.y + xs.z + xs.w;
    return dp * sc + xsum * bi;
}

// ---------------------------------------------------------------------------
// Q4 Affine GEMV (T == 1 or general group_size): 4 simdgroups = 4 rows/TG,
// 64-bit uint2 coalesced nibble loads (1x scale/bias per 16 weights for gs=64).
// ---------------------------------------------------------------------------
kernel void muse_q4_gemv_bf16(
    device const bfloat *x       [[buffer(0)]],
    device const uint *w_q4      [[buffer(1)]],
    device const bfloat *scales  [[buffer(2)]],
    device const bfloat *biases  [[buffer(3)]],
    device float *out            [[buffer(4)]],
    constant int &K              [[buffer(5)]],
    constant int &N              [[buffer(6)]],
    constant int &group_size     [[buffer(7)]],
    constant int &group_shift    [[buffer(8)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]])
{
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const int row = int(tgid.x * 4u + sg);
    const int t_idx = int(tgid.y);
    if (row >= N) return;

    const int packed_k = K >> 3;
    const int groups_k = (group_shift >= 0) ? (K >> group_shift) : (K / group_size);
    device const bfloat4 *x4 = (device const bfloat4 *)(x + (size_t)t_idx * (size_t)K);
    device const uint *wr = w_q4 + (size_t)row * (size_t)packed_k;
    device const bfloat *sr = scales + (size_t)row * (size_t)groups_k;
    device const bfloat *br = biases + (size_t)row * (size_t)groups_k;

    float acc = 0.0f;
    if (group_shift >= 4 && (packed_k & 1) == 0) {
        const int packed2 = packed_k >> 1;
        device const uint2 *wr2 = (device const uint2 *)wr;
        for (int pk2 = int(lane); pk2 < packed2; pk2 += 32) {
            const int g = (pk2 << 4) >> group_shift;
            acc += muse_q4_dot16(wr2[pk2], x4 + pk2 * 4, float(sr[g]), float(br[g]));
        }
    } else {
        for (int pk = int(lane); pk < packed_k; pk += 32) {
            const uint word = wr[pk];
            const int k_base = pk << 3;
            const int g = (group_shift >= 0) ? (k_base >> group_shift) : (k_base / group_size);
            const float sc = float(sr[g]);
            const float bi = float(br[g]);
            const float4 xa = float4(x4[pk * 2]);
            const float4 xb = float4(x4[pk * 2 + 1]);
            const float4 qa = float4(
                float((word)       & 0xFu),
                float((word >> 4)  & 0xFu),
                float((word >> 8)  & 0xFu),
                float((word >> 12) & 0xFu));
            const float4 qb = float4(
                float((word >> 16) & 0xFu),
                float((word >> 20) & 0xFu),
                float((word >> 24) & 0xFu),
                float((word >> 28) & 0xFu));
            acc += (dot(xa, qa) + dot(xb, qb)) * sc + (xa.x + xa.y + xa.z + xa.w + xb.x + xb.y + xb.z + xb.w) * bi;
        }
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        out[(size_t)t_idx * (size_t)N + (size_t)row] = total;
    }
}

// ---------------------------------------------------------------------------
// 3-bit MLX Affine Unpack & GEMV / MMA Kernels (3 uint32 words = 32 elems).
// Enables mixed-precision 3-bit MLP + 4-bit Attn (~11.8 GB vs ~18.5 GB on 30B)
// so 24 GB Macs run 30B dense models fully resident.
// ---------------------------------------------------------------------------
inline uint muse_q3_get(uint w0, uint w1, uint w2, int idx) {
    if (idx < 10) return (w0 >> (idx * 3)) & 7u;
    if (idx == 10) return ((w0 >> 30) & 3u) | ((w1 & 1u) << 2);
    if (idx < 21) return (w1 >> (1 + (idx - 11) * 3)) & 7u;
    if (idx == 21) return ((w1 >> 31) & 1u) | ((w2 & 3u) << 1);
    return (w2 >> (2 + (idx - 22) * 3)) & 7u;
}

template <typename TAct4>
inline float muse_q3_dot32(uint w0, uint w1, uint w2, device const TAct4 *x4, float sc, float bi) {
    const float4 x0 = float4(x4[0]), x1 = float4(x4[1]), x2 = float4(x4[2]), x3 = float4(x4[3]);
    const float4 x4v = float4(x4[4]), x5 = float4(x4[5]), x6 = float4(x4[6]), x7 = float4(x4[7]);
    float d = 0.0f;
    d += dot(x0,  float4(float((w0      )&7u), float((w0 >>  3)&7u), float((w0 >>  6)&7u), float((w0 >>  9)&7u)));
    d += dot(x1,  float4(float((w0 >> 12)&7u), float((w0 >> 15)&7u), float((w0 >> 18)&7u), float((w0 >> 21)&7u)));
    d += dot(x2,  float4(float((w0 >> 24)&7u), float((w0 >> 27)&7u),
                         float(((w0 >> 30)&3u) | ((w1 & 1u) << 2)), float((w1 >>  1)&7u)));
    d += dot(x3,  float4(float((w1 >>  4)&7u), float((w1 >>  7)&7u), float((w1 >> 10)&7u), float((w1 >> 13)&7u)));
    d += dot(x4v, float4(float((w1 >> 16)&7u), float((w1 >> 19)&7u), float((w1 >> 22)&7u), float((w1 >> 25)&7u)));
    d += dot(x5,  float4(float((w1 >> 28)&7u), float(((w1 >> 31)&1u) | ((w2 & 3u) << 1)),
                         float((w2 >>  2)&7u), float((w2 >>  5)&7u)));
    d += dot(x6,  float4(float((w2 >>  8)&7u), float((w2 >> 11)&7u), float((w2 >> 14)&7u), float((w2 >> 17)&7u)));
    d += dot(x7,  float4(float((w2 >> 20)&7u), float((w2 >> 23)&7u), float((w2 >> 26)&7u), float((w2 >> 29)&7u)));
    const float4 s = x0 + x1 + x2 + x3 + x4v + x5 + x6 + x7;
    return d * sc + (s.x + s.y + s.z + s.w) * bi;
}

kernel void muse_q3_gemv(
    device const ushort *x_raw   [[buffer(0)]],
    device const uint *w_q3      [[buffer(1)]],
    device const bfloat *scales  [[buffer(2)]],
    device const bfloat *biases  [[buffer(3)]],
    device float *out            [[buffer(4)]],
    constant int &K              [[buffer(5)]],
    constant int &N              [[buffer(6)]],
    constant int &group_size     [[buffer(7)]],
    constant int &group_shift    [[buffer(8)]],
    constant int &x_is_f16       [[buffer(9)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]])
{
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const int row = int(tgid.x * 4u + sg);
    const int t_idx = int(tgid.y);
    if (row >= N) return;

    const int blocks32 = K >> 5;
    const int packed_k = blocks32 * 3;
    const int groups_k = (group_shift >= 0) ? (K >> group_shift) : (K / group_size);
    device const uint *wr = w_q3 + (size_t)row * (size_t)packed_k;
    device const bfloat *sr = scales + (size_t)row * (size_t)groups_k;
    device const bfloat *br = biases + (size_t)row * (size_t)groups_k;
    const size_t x_off = (size_t)t_idx * (size_t)K;

    float acc = 0.0f;
    if (x_is_f16) {
        device const half4 *x4 = (device const half4 *)((device const half *)x_raw + x_off);
        for (int b32 = int(lane); b32 < blocks32; b32 += 32) {
            const int g = (group_shift >= 0) ? ((b32 << 5) >> group_shift) : ((b32 << 5) / group_size);
            const int woff = b32 * 3;
            acc += muse_q3_dot32<half4>(wr[woff], wr[woff + 1], wr[woff + 2], x4 + b32 * 8, float(sr[g]), float(br[g]));
        }
    } else {
        device const bfloat4 *x4 = (device const bfloat4 *)((device const bfloat *)x_raw + x_off);
        for (int b32 = int(lane); b32 < blocks32; b32 += 32) {
            const int g = (group_shift >= 0) ? ((b32 << 5) >> group_shift) : ((b32 << 5) / group_size);
            const int woff = b32 * 3;
            acc += muse_q3_dot32<bfloat4>(wr[woff], wr[woff + 1], wr[woff + 2], x4 + b32 * 8, float(sr[g]), float(br[g]));
        }
    }
    const float total = simd_sum(acc);
    if (lane == 0u) {
        out[(size_t)t_idx * (size_t)N + (size_t)row] = total;
    }
}

kernel void muse_q3_mma_sg4(
    device const ushort *x_raw   [[buffer(0)]],
    device const uint *w_q3      [[buffer(1)]],
    device const bfloat *scales  [[buffer(2)]],
    device const bfloat *biases  [[buffer(3)]],
    device float *out            [[buffer(4)]],
    constant int &K              [[buffer(5)]],
    constant int &N              [[buffer(6)]],
    constant int &T              [[buffer(7)]],
    constant int &x_is_f16       [[buffer(8)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]])
{
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint fm = dmlx_mma_fm(lane);
    const uint fn_ = dmlx_mma_fn(lane);

    const int col = int(tgid.x * 8u + fm);
    const int col_safe = min(col, N - 1);
    const int row0 = int(tgid.y * 8u + fn_);
    const int row1 = row0 + 1;
    const int r0_safe = min(row0, T - 1);
    const int r1_safe = min(row1, T - 1);

    const size_t kx = (size_t)(fm * 4u);
    const int groups_k = K >> 6;
    const int packed_k = (K >> 5) * 3;
    device const uint *w_row = w_q3 + (size_t)col_safe * (size_t)packed_k;
    device const bfloat *s_row = scales + (size_t)col_safe * (size_t)groups_k;
    device const bfloat *b_row = biases + (size_t)col_safe * (size_t)groups_k;

    float2 out_v = float2(0.0f);
    for (int g = int(sg); g < groups_k; g += 4) {
        simdgroup_matrix<float, 8, 8> acc = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(0.0f);
        const int wbase = g * 6;
        #pragma unroll
        for (int qd = 0; qd < 2; ++qd) {
            const size_t kq = (size_t)g * 64u + (size_t)qd * 32u;
            bfloat4 va, vb;
            if (x_is_f16) {
                const half4 ha = *((device const half4 *)((device const half *)x_raw + (size_t)r0_safe * (size_t)K + kx + kq));
                const half4 hb = *((device const half4 *)((device const half *)x_raw + (size_t)r1_safe * (size_t)K + kx + kq));
                va = bfloat4(float4(ha));
                vb = bfloat4(float4(hb));
            } else {
                va = *((device const bfloat4 *)((device const bfloat *)x_raw + (size_t)r0_safe * (size_t)K + kx + kq));
                vb = *((device const bfloat4 *)((device const bfloat *)x_raw + (size_t)r1_safe * (size_t)K + kx + kq));
            }
            xsum += float2(
                float(va[0]) + float(va[1]) + float(va[2]) + float(va[3]),
                float(vb[0]) + float(vb[1]) + float(vb[2]) + float(vb[3]));
            const uint w0 = w_row[wbase + qd * 3 + 0];
            const uint w1 = w_row[wbase + qd * 3 + 1];
            const uint w2 = w_row[wbase + qd * 3 + 2];
            const int k0 = int(fn_) * 4;
            const int k1 = k0 + 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float q0 = float(muse_q3_get(w0, w1, w2, k0 + j));
                const float q1 = float(muse_q3_get(w0, w1, w2, k1 + j));
                simdgroup_matrix<bfloat, 8, 8> ma, mb;
                ma.thread_elements()[0] = bfloat(q0);
                ma.thread_elements()[1] = bfloat(q1);
                mb.thread_elements()[0] = va[j];
                mb.thread_elements()[1] = vb[j];
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
        }
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
        const float s = float(s_row[g]);
        const float b = float(b_row[g]);
        out_v += s * float2(acc.thread_elements()[0], acc.thread_elements()[1]) + b * xsum;
    }

    threadgroup float2 part[4 * 32];
    part[sg * 32u + lane] = out_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && col < N) {
        float2 tot = part[lane] + part[32u + lane] + part[64u + lane] + part[96u + lane];
        if (row0 < T) out[(size_t)row0 * (size_t)N + (size_t)col] = tot.x;
        if (row1 < T) out[(size_t)row1 * (size_t)N + (size_t)col] = tot.y;
    }
}

// ---------------------------------------------------------------------------
// Fused Single-Dispatch Q4 Q+K+V+Gate GEMV (T == 1): 4x fewer dispatches and
// shared L1 residency of `x` across all 4 attention projections for 30B Q4.
// ---------------------------------------------------------------------------
kernel void muse_q4_qkvg_gemv(
    device const bfloat *x       [[buffer(0)]],
    device const uint *wq        [[buffer(1)]],
    device const bfloat *sq      [[buffer(2)]],
    device const bfloat *bq      [[buffer(3)]],
    device const uint *wk        [[buffer(4)]],
    device const bfloat *sk      [[buffer(5)]],
    device const bfloat *bk      [[buffer(6)]],
    device const uint *wv        [[buffer(7)]],
    device const bfloat *sv      [[buffer(8)]],
    device const bfloat *bv      [[buffer(9)]],
    device const uint *wg        [[buffer(10)]],
    device const bfloat *sg_buf  [[buffer(11)]],
    device const bfloat *bg_buf  [[buffer(12)]],
    device float *out_q          [[buffer(13)]],
    device float *out_k          [[buffer(14)]],
    device float *out_v          [[buffer(15)]],
    device float *out_g          [[buffer(16)]],
    constant int &K              [[buffer(17)]],
    constant int &Nq             [[buffer(18)]],
    constant int &Nk             [[buffer(19)]],
    constant int &group_size     [[buffer(20)]],
    constant int &group_shift    [[buffer(21)]],
    uint tgid_x                  [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]])
{
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const int gid_row = int(tgid_x * 4u + sg);
    const int total_rows = 2 * Nq + 2 * Nk;
    if (gid_row >= total_rows) return;

    const int packed_k = K >> 3;
    const int groups_k = (group_shift >= 0) ? (K >> group_shift) : (K / group_size);
    device const uint *wr;
    device const bfloat *sr;
    device const bfloat *br;
    device float *dst;
    int local_row;
    if (gid_row < Nq) {
        local_row = gid_row;
        wr = wq + (size_t)local_row * (size_t)packed_k;
        sr = sq + (size_t)local_row * (size_t)groups_k;
        br = bq + (size_t)local_row * (size_t)groups_k;
        dst = out_q;
    } else if (gid_row < Nq + Nk) {
        local_row = gid_row - Nq;
        wr = wk + (size_t)local_row * (size_t)packed_k;
        sr = sk + (size_t)local_row * (size_t)groups_k;
        br = bk + (size_t)local_row * (size_t)groups_k;
        dst = out_k;
    } else if (gid_row < Nq + 2 * Nk) {
        local_row = gid_row - Nq - Nk;
        wr = wv + (size_t)local_row * (size_t)packed_k;
        sr = sv + (size_t)local_row * (size_t)groups_k;
        br = bv + (size_t)local_row * (size_t)groups_k;
        dst = out_v;
    } else {
        local_row = gid_row - Nq - 2 * Nk;
        wr = wg + (size_t)local_row * (size_t)packed_k;
        sr = sg_buf + (size_t)local_row * (size_t)groups_k;
        br = bg_buf + (size_t)local_row * (size_t)groups_k;
        dst = out_g;
    }

    device const bfloat4 *x4 = (device const bfloat4 *)x;
    float acc = 0.0f;
    if (group_shift >= 4 && (packed_k & 1) == 0) {
        const int packed2 = packed_k >> 1;
        device const uint2 *wr2 = (device const uint2 *)wr;
        for (int pk2 = int(lane); pk2 < packed2; pk2 += 32) {
            const int g = (pk2 << 4) >> group_shift;
            acc += muse_q4_dot16(wr2[pk2], x4 + pk2 * 4, float(sr[g]), float(br[g]));
        }
    } else {
        for (int pk = int(lane); pk < packed_k; pk += 32) {
            const uint word = wr[pk];
            const int k_base = pk << 3;
            const int g = (group_shift >= 0) ? (k_base >> group_shift) : (k_base / group_size);
            const float sc = float(sr[g]);
            const float bi = float(br[g]);
            const float4 xa = float4(x4[pk * 2]);
            const float4 xb = float4(x4[pk * 2 + 1]);
            const float4 qa = float4(
                float((word)       & 0xFu),
                float((word >> 4)  & 0xFu),
                float((word >> 8)  & 0xFu),
                float((word >> 12) & 0xFu));
            const float4 qb = float4(
                float((word >> 16) & 0xFu),
                float((word >> 20) & 0xFu),
                float((word >> 24) & 0xFu),
                float((word >> 28) & 0xFu));
            acc += (dot(xa, qa) + dot(xb, qb)) * sc + (xa.x + xa.y + xa.z + xa.w + xb.x + xb.y + xb.z + xb.w) * bi;
        }
    }
    float total = simd_sum(acc);
    if (lane == 0u) dst[local_row] = total;
}

// ---------------------------------------------------------------------------
// Fused Q4 MLP Gate + Up + SwiGLU GEMV (T == 1): reads `x` ONCE per row.
// ---------------------------------------------------------------------------
kernel void muse_q4_gate_up_swiglu_gemv(
    device const bfloat *x        [[buffer(0)]],
    device const uint *wg_q4      [[buffer(1)]],
    device const bfloat *sg_buf   [[buffer(2)]],
    device const bfloat *bg_buf   [[buffer(3)]],
    device const uint *wu_q4      [[buffer(4)]],
    device const bfloat *su_buf   [[buffer(5)]],
    device const bfloat *bu_buf   [[buffer(6)]],
    device float *out_f32         [[buffer(7)]],
    device bfloat *out_bf16       [[buffer(8)]],
    constant int &K               [[buffer(9)]],
    constant int &N               [[buffer(10)]],
    constant int &group_size      [[buffer(11)]],
    constant int &group_shift     [[buffer(12)]],
    uint tgid_x                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const int row = int(tgid_x * 4u + sg);
    if (row >= N) return;

    const int packed_k = K >> 3;
    const int groups_k = (group_shift >= 0) ? (K >> group_shift) : (K / group_size);
    device const bfloat4 *x4 = (device const bfloat4 *)x;
    device const uint *wgr = wg_q4 + (size_t)row * (size_t)packed_k;
    device const bfloat *sgr = sg_buf + (size_t)row * (size_t)groups_k;
    device const bfloat *bgr = bg_buf + (size_t)row * (size_t)groups_k;
    device const uint *wur = wu_q4 + (size_t)row * (size_t)packed_k;
    device const bfloat *sur = su_buf + (size_t)row * (size_t)groups_k;
    device const bfloat *bur = bu_buf + (size_t)row * (size_t)groups_k;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (group_shift >= 4 && (packed_k & 1) == 0) {
        const int packed2 = packed_k >> 1;
        device const uint2 *wgr2 = (device const uint2 *)wgr;
        device const uint2 *wur2 = (device const uint2 *)wur;
        for (int pk2 = int(lane); pk2 < packed2; pk2 += 32) {
            const int g = (pk2 << 4) >> group_shift;
            const float4 x0 = float4(x4[pk2 * 4 + 0]);
            const float4 x1 = float4(x4[pk2 * 4 + 1]);
            const float4 x2 = float4(x4[pk2 * 4 + 2]);
            const float4 x3 = float4(x4[pk2 * 4 + 3]);
            const float4 xs = x0 + x1 + x2 + x3;
            const float xsum = xs.x + xs.y + xs.z + xs.w;

            const uint2 wg2 = wgr2[pk2];
            const float dpg =
                dot(x0, float4(float(wg2.x & 0xFu), float((wg2.x >> 4) & 0xFu), float((wg2.x >> 8) & 0xFu), float((wg2.x >> 12) & 0xFu))) +
                dot(x1, float4(float((wg2.x >> 16) & 0xFu), float((wg2.x >> 20) & 0xFu), float((wg2.x >> 24) & 0xFu), float((wg2.x >> 28) & 0xFu))) +
                dot(x2, float4(float(wg2.y & 0xFu), float((wg2.y >> 4) & 0xFu), float((wg2.y >> 8) & 0xFu), float((wg2.y >> 12) & 0xFu))) +
                dot(x3, float4(float((wg2.y >> 16) & 0xFu), float((wg2.y >> 20) & 0xFu), float((wg2.y >> 24) & 0xFu), float((wg2.y >> 28) & 0xFu)));
            acc_g += dpg * float(sgr[g]) + xsum * float(bgr[g]);

            const uint2 wu2 = wur2[pk2];
            const float dpu =
                dot(x0, float4(float(wu2.x & 0xFu), float((wu2.x >> 4) & 0xFu), float((wu2.x >> 8) & 0xFu), float((wu2.x >> 12) & 0xFu))) +
                dot(x1, float4(float((wu2.x >> 16) & 0xFu), float((wu2.x >> 20) & 0xFu), float((wu2.x >> 24) & 0xFu), float((wu2.x >> 28) & 0xFu))) +
                dot(x2, float4(float(wu2.y & 0xFu), float((wu2.y >> 4) & 0xFu), float((wu2.y >> 8) & 0xFu), float((wu2.y >> 12) & 0xFu))) +
                dot(x3, float4(float((wu2.y >> 16) & 0xFu), float((wu2.y >> 20) & 0xFu), float((wu2.y >> 24) & 0xFu), float((wu2.y >> 28) & 0xFu)));
            acc_u += dpu * float(sur[g]) + xsum * float(bur[g]);
        }
    } else {
        for (int pk = int(lane); pk < packed_k; pk += 32) {
            const int k_base = pk << 3;
            const int g = (group_shift >= 0) ? (k_base >> group_shift) : (k_base / group_size);
            const float4 xa = float4(x4[pk * 2]);
            const float4 xb = float4(x4[pk * 2 + 1]);
            const float xsum = xa.x + xa.y + xa.z + xa.w + xb.x + xb.y + xb.z + xb.w;

            const uint wg = wgr[pk];
            const float4 qga = float4(float(wg & 0xFu), float((wg >> 4) & 0xFu), float((wg >> 8) & 0xFu), float((wg >> 12) & 0xFu));
            const float4 qgb = float4(float((wg >> 16) & 0xFu), float((wg >> 20) & 0xFu), float((wg >> 24) & 0xFu), float((wg >> 28) & 0xFu));
            acc_g += (dot(xa, qga) + dot(xb, qgb)) * float(sgr[g]) + xsum * float(bgr[g]);

            const uint wu = wur[pk];
            const float4 qua = float4(float(wu & 0xFu), float((wu >> 4) & 0xFu), float((wu >> 8) & 0xFu), float((wu >> 12) & 0xFu));
            const float4 qub = float4(float((wu >> 16) & 0xFu), float((wu >> 20) & 0xFu), float((wu >> 24) & 0xFu), float((wu >> 28) & 0xFu));
            acc_u += (dot(xa, qua) + dot(xb, qub)) * float(sur[g]) + xsum * float(bur[g]);
        }
    }
    float gv = simd_sum(acc_g);
    float uv = simd_sum(acc_u);
    if (lane == 0u) {
        float val = dmlx_silu(gv) * uv;
        out_f32[row] = val;
        out_bf16[row] = bfloat(val);
    }
}

// ---------------------------------------------------------------------------
// Q4 Affine Simdgroup MMA (2 <= T <= 16, K % 64 == 0, group_size == 64):
// Grid: (ceil(N/8), ceil(T/8), 1), TG: (128, 1, 1) (4 simdgroups split groups).
// Uses Apple Silicon 0x43004300u bf16-magic nibble dequant + 8x8 MMA.
// ---------------------------------------------------------------------------
kernel void muse_q4_mma_sg4(
    device const bfloat *x       [[buffer(0)]],
    device const uchar *w_bytes  [[buffer(1)]],
    device const bfloat *scales  [[buffer(2)]],
    device const bfloat *biases  [[buffer(3)]],
    device float *out            [[buffer(4)]],
    constant int &K              [[buffer(5)]],
    constant int &N              [[buffer(6)]],
    constant int &T              [[buffer(7)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]])
{
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint fm = dmlx_mma_fm(lane);
    const uint fn_ = dmlx_mma_fn(lane);

    const int col = int(tgid.x * 8u + fm);
    const int col_safe = min(col, N - 1);
    const int row0 = int(tgid.y * 8u + fn_);
    const int row1 = row0 + 1;
    const int r0_safe = min(row0, T - 1);
    const int r1_safe = min(row1, T - 1);

    const size_t kx = (size_t)(fm * 4u);
    device const bfloat *x0 = x + (size_t)r0_safe * (size_t)K + kx;
    device const bfloat *x1 = x + (size_t)r1_safe * (size_t)K + kx;
    const int groups_k = K >> 6;
    device const uchar *w_row = w_bytes + (size_t)col_safe * (size_t)(K >> 1);
    device const bfloat *s_row = scales + (size_t)col_safe * (size_t)groups_k;
    device const bfloat *b_row = biases + (size_t)col_safe * (size_t)groups_k;

    float2 out_v = float2(0.0f);
    for (int g = int(sg); g < groups_k; g += 4) {
        simdgroup_matrix<float, 8, 8> acc = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(0.0f);
        device const uchar *wb = w_row + (size_t)g * 32u;
        #pragma unroll
        for (int qd = 0; qd < 2; ++qd) {
            const size_t kq = (size_t)g * 64u + (size_t)qd * 32u;
            const bfloat4 va = *((device const bfloat4 *)(x0 + kq));
            const bfloat4 vb = *((device const bfloat4 *)(x1 + kq));
            xsum += float2(
                float(va[0]) + float(va[1]) + float(va[2]) + float(va[3]),
                float(vb[0]) + float(vb[1]) + float(vb[2]) + float(vb[3]));
            const uint wd = ((device const uint *)(wb + (size_t)qd * 16u))[fn_ >> 1u];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint pr = ((wd >> (j * 4)) & 0x000F000Fu) | 0x43004300u;
                simdgroup_matrix<bfloat, 8, 8> ma, mb;
                ma.thread_elements()[0] = as_type<bfloat>(ushort(pr));
                ma.thread_elements()[1] = as_type<bfloat>(ushort(pr >> 16));
                mb.thread_elements()[0] = va[j];
                mb.thread_elements()[1] = vb[j];
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
        }
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
        const float s = float(s_row[g]);
        const float b = float(b_row[g]);
        out_v += s * float2(acc.thread_elements()[0], acc.thread_elements()[1]) + (b - 128.0f * s) * xsum;
    }

    threadgroup float2 part[4 * 32];
    part[sg * 32u + lane] = out_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && col < N) {
        float2 tot = part[lane] + part[32u + lane] + part[64u + lane] + part[96u + lane];
        if (row0 < T) out[(size_t)row0 * (size_t)N + (size_t)col] = tot.x;
        if (row1 < T) out[(size_t)row1 * (size_t)N + (size_t)col] = tot.y;
    }
}

// ---------------------------------------------------------------------------
// Wide uint4 (128-bit) Q4 g64 MMA verify kernel: BN=32, WK=8, BK=128
// 4x activation reuse per TG, zero per-group shuffle overhead.
// Handles arbitrary K % 128 == 0, N % 32 == 0, T = 2..16 (via tgid.y).
// ---------------------------------------------------------------------------
#define MUSE_MMA_STEP_H(ACC, WQ, SC, BS, XA0, XA1, XB0, XB1) do { \
    const half2 _sc = half2(half(SC)); \
    const half2 _bs = half2(half(BS)); \
    _Pragma("unroll") \
    for (int g = 0; g < 4; ++g) { \
        const int lo = g >> 1; \
        const int hi = 2 + (g >> 1); \
        const uint qv = ((g & 1) == 0) \
            ? ((WQ[lo] & 0xFFFFu) | (WQ[hi] << 16)) \
            : ((WQ[lo] >> 16) | (WQ[hi] & 0xFFFF0000u)); \
        _Pragma("unroll") \
        for (int i = 0; i < 4; ++i) { \
            const int f = g * 4 + i; \
            const uint pr = ((qv >> (4 * i)) & 0x000F000Fu) | 0x64006400u; \
            const half2 hv = as_type<half2>(pr) - half2(1024.0h); \
            const half2 dv = fma(hv, _sc, _bs); \
            simdgroup_matrix<half, 8, 8> ma, mb; \
            ma.thread_elements()[0] = dv.x; \
            ma.thread_elements()[1] = dv.y; \
            mb.thread_elements()[0] = (f < 8) ? XA0[f & 7] : XB0[f & 7]; \
            mb.thread_elements()[1] = (f < 8) ? XA1[f & 7] : XB1[f & 7]; \
            simdgroup_multiply_accumulate(ACC, ma, mb, ACC); \
        } \
    } \
} while (0)

#define MUSE_MMA_STEP_H_M16(ACCA, ACCB, WQ, SC, BS, XA0, XA1, XB0, XB1, YA0, YA1, YB0, YB1) do { \
    const half2 _sc = half2(half(SC)); \
    const half2 _bs = half2(half(BS)); \
    _Pragma("unroll") \
    for (int g = 0; g < 4; ++g) { \
        const int lo = g >> 1; \
        const int hi = 2 + (g >> 1); \
        const uint qv = ((g & 1) == 0) \
            ? ((WQ[lo] & 0xFFFFu) | (WQ[hi] << 16)) \
            : ((WQ[lo] >> 16) | (WQ[hi] & 0xFFFF0000u)); \
        _Pragma("unroll") \
        for (int i = 0; i < 4; ++i) { \
            const int f = g * 4 + i; \
            const uint pr = ((qv >> (4 * i)) & 0x000F000Fu) | 0x64006400u; \
            const half2 hv = as_type<half2>(pr) - half2(1024.0h); \
            const half2 dv = fma(hv, _sc, _bs); \
            simdgroup_matrix<half, 8, 8> ma, mba, mbb; \
            ma.thread_elements()[0] = dv.x; \
            ma.thread_elements()[1] = dv.y; \
            mba.thread_elements()[0] = (f < 8) ? XA0[f & 7] : XB0[f & 7]; \
            mba.thread_elements()[1] = (f < 8) ? XA1[f & 7] : XB1[f & 7]; \
            mbb.thread_elements()[0] = (f < 8) ? YA0[f & 7] : YB0[f & 7]; \
            mbb.thread_elements()[1] = (f < 8) ? YA1[f & 7] : YB1[f & 7]; \
            simdgroup_multiply_accumulate(ACCA, ma, mba, ACCA); \
            simdgroup_multiply_accumulate(ACCB, ma, mbb, ACCB); \
        } \
    } \
} while (0)

template <int K>
inline void muse_q4_mma_bn16_m16_impl(
    device const half *x,
    device const uchar *w_bytes,
    device const bfloat *scales,
    device const bfloat *biases,
    device float *out,
    threadgroup float2 *part,
    int N,
    int T,
    uint sgid,
    uint lane,
    uint tgx)
{
    constexpr int BK = 128, WK = 8, TN = 4, BN = 16;
    constexpr long row_bytes = long(K) >> 1;
    constexpr int groups = K >> 6;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long col = long(tgx) * BN;
    const int r0a = int(fn_);
    const int r1a = r0a + 1;
    const int r0b = r0a + 8;
    const int r1b = r0b + 1;
    const device uchar *wl = w_bytes + (col + long(fm)) * row_bytes + 8 * fn_;
    const device half *x0a = x + long(min(r0a, T - 1)) * long(K) + 16 * fm;
    const device half *x1a = x + long(min(r1a, T - 1)) * long(K) + 16 * fm;
    const device half *x0b = x + long(min(r0b, T - 1)) * long(K) + 16 * fm;
    const device half *x1b = x + long(min(r1b, T - 1)) * long(K) + 16 * fm;

    simdgroup_matrix<float, 8, 8> acc0a = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1a = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc0b = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1b = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (col + long(fm)) * long(groups) + long(g_off);

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<half, 8> xa0 = *((const device vec<half, 8> *)(x0a + k));
        const vec<half, 8> xb0 = *((const device vec<half, 8> *)(x0a + k + 8));
        const vec<half, 8> xa1 = *((const device vec<half, 8> *)(x1a + k));
        const vec<half, 8> xb1 = *((const device vec<half, 8> *)(x1a + k + 8));
        const vec<half, 8> ya0 = *((const device vec<half, 8> *)(x0b + k));
        const vec<half, 8> yb0 = *((const device vec<half, 8> *)(x0b + k + 8));
        const vec<half, 8> ya1 = *((const device vec<half, 8> *)(x1b + k));
        const vec<half, 8> yb1 = *((const device vec<half, 8> *)(x1b + k + 8));
        const int kg = k >> 6;
        const uint4 wq0 = *((const device uint4 *)(wl + 0 * row_bytes + (k >> 1)));
        const uint4 wq1 = *((const device uint4 *)(wl + 8 * row_bytes + (k >> 1)));
        const half sc0 = half(scales[sb_base + 0 * long(groups) + kg]);
        const half bs0 = half(biases[sb_base + 0 * long(groups) + kg]);
        const half sc1 = half(scales[sb_base + 8 * long(groups) + kg]);
        const half bs1 = half(biases[sb_base + 8 * long(groups) + kg]);
        MUSE_MMA_STEP_H_M16(acc0a, acc0b, wq0, sc0, bs0, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
        MUSE_MMA_STEP_H_M16(acc1a, acc1b, wq1, sc1, bs1, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
    }

    if (sgid > 0) {
        const int base = (int(sgid) - 1) * TN;
        part[(base + 0) * 32 + int(lane)] = float2(acc0a.thread_elements()[0], acc0a.thread_elements()[1]);
        part[(base + 1) * 32 + int(lane)] = float2(acc1a.thread_elements()[0], acc1a.thread_elements()[1]);
        part[(base + 2) * 32 + int(lane)] = float2(acc0b.thread_elements()[0], acc0b.thread_elements()[1]);
        part[(base + 3) * 32 + int(lane)] = float2(acc1b.thread_elements()[0], acc1b.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float2 t0a = float2(acc0a.thread_elements()[0], acc0a.thread_elements()[1]);
        float2 t1a = float2(acc1a.thread_elements()[0], acc1a.thread_elements()[1]);
        float2 t0b = float2(acc0b.thread_elements()[0], acc0b.thread_elements()[1]);
        float2 t1b = float2(acc1b.thread_elements()[0], acc1b.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            t0a += part[(wk * TN + 0) * 32 + int(lane)];
            t1a += part[(wk * TN + 1) * 32 + int(lane)];
            t0b += part[(wk * TN + 2) * 32 + int(lane)];
            t1b += part[(wk * TN + 3) * 32 + int(lane)];
        }
        if (r0a < T) {
            out[long(r0a) * long(N) + col + 0 + long(fm)] = t0a.x;
            out[long(r0a) * long(N) + col + 8 + long(fm)] = t1a.x;
        }
        if (r1a < T) {
            out[long(r1a) * long(N) + col + 0 + long(fm)] = t0a.y;
            out[long(r1a) * long(N) + col + 8 + long(fm)] = t1a.y;
        }
        if (r0b < T) {
            out[long(r0b) * long(N) + col + 0 + long(fm)] = t0b.x;
            out[long(r0b) * long(N) + col + 8 + long(fm)] = t1b.x;
        }
        if (r1b < T) {
            out[long(r1b) * long(N) + col + 0 + long(fm)] = t0b.y;
            out[long(r1b) * long(N) + col + 8 + long(fm)] = t1b.y;
        }
    }
}

kernel void muse_q4_mma_bn32_m16_k6656_argmax(
    device const half *x         [[buffer(0)]],
    device const uchar *w_bytes  [[buffer(1)]],
    device const bfloat *scales  [[buffer(2)]],
    device const bfloat *biases  [[buffer(3)]],
    device float *out_val        [[buffer(4)]],
    device int *out_idx          [[buffer(5)]],
    constant int &N              [[buffer(6)]],
    constant int &T              [[buffer(7)]],
    uint sgid                    [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint tgx                     [[threadgroup_position_in_grid]])
{
    constexpr int K = 6656, BK = 128, WK = 8, TN = 4, BN = 16;
    constexpr long row_bytes = long(K) >> 1;
    constexpr int groups = K >> 6;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long col = long(tgx) * BN;
    const int r0a = int(fn_);
    const int r1a = r0a + 1;
    const int r0b = r0a + 8;
    const int r1b = r0b + 1;
    const device uchar *wl = w_bytes + (col + long(fm)) * row_bytes + 8 * fn_;
    const device half *x0a = x + long(min(r0a, T - 1)) * long(K) + 16 * fm;
    const device half *x1a = x + long(min(r1a, T - 1)) * long(K) + 16 * fm;
    const device half *x0b = x + long(min(r0b, T - 1)) * long(K) + 16 * fm;
    const device half *x1b = x + long(min(r1b, T - 1)) * long(K) + 16 * fm;

    simdgroup_matrix<float, 8, 8> acc0a = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1a = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc0b = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1b = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (col + long(fm)) * long(groups) + long(g_off);

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<half, 8> xa0 = *((const device vec<half, 8> *)(x0a + k));
        const vec<half, 8> xb0 = *((const device vec<half, 8> *)(x0a + k + 8));
        const vec<half, 8> xa1 = *((const device vec<half, 8> *)(x1a + k));
        const vec<half, 8> xb1 = *((const device vec<half, 8> *)(x1a + k + 8));
        const vec<half, 8> ya0 = *((const device vec<half, 8> *)(x0b + k));
        const vec<half, 8> yb0 = *((const device vec<half, 8> *)(x0b + k + 8));
        const vec<half, 8> ya1 = *((const device vec<half, 8> *)(x1b + k));
        const vec<half, 8> yb1 = *((const device vec<half, 8> *)(x1b + k + 8));
        const int kg = k >> 6;
        const uint4 wq0 = *((const device uint4 *)(wl + 0 * row_bytes + (k >> 1)));
        const uint4 wq1 = *((const device uint4 *)(wl + 8 * row_bytes + (k >> 1)));
        const half sc0 = half(scales[sb_base + 0 * long(groups) + kg]);
        const half bs0 = half(biases[sb_base + 0 * long(groups) + kg]);
        const half sc1 = half(scales[sb_base + 8 * long(groups) + kg]);
        const half bs1 = half(biases[sb_base + 8 * long(groups) + kg]);
        MUSE_MMA_STEP_H_M16(acc0a, acc0b, wq0, sc0, bs0, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
        MUSE_MMA_STEP_H_M16(acc1a, acc1b, wq1, sc1, bs1, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
    }

    threadgroup float2 part[7 * 4 * 32];
    threadgroup float sh_v[16][8];
    threadgroup int sh_i[16][8];
    if (sgid > 0) {
        const int base = (int(sgid) - 1) * TN;
        part[(base + 0) * 32 + int(lane)] = float2(acc0a.thread_elements()[0], acc0a.thread_elements()[1]);
        part[(base + 1) * 32 + int(lane)] = float2(acc1a.thread_elements()[0], acc1a.thread_elements()[1]);
        part[(base + 2) * 32 + int(lane)] = float2(acc0b.thread_elements()[0], acc0b.thread_elements()[1]);
        part[(base + 3) * 32 + int(lane)] = float2(acc1b.thread_elements()[0], acc1b.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float2 t0a = float2(acc0a.thread_elements()[0], acc0a.thread_elements()[1]);
        float2 t1a = float2(acc1a.thread_elements()[0], acc1a.thread_elements()[1]);
        float2 t0b = float2(acc0b.thread_elements()[0], acc0b.thread_elements()[1]);
        float2 t1b = float2(acc1b.thread_elements()[0], acc1b.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            t0a += part[(wk * TN + 0) * 32 + int(lane)];
            t1a += part[(wk * TN + 1) * 32 + int(lane)];
            t0b += part[(wk * TN + 2) * 32 + int(lane)];
            t1b += part[(wk * TN + 3) * 32 + int(lane)];
        }
        const int c0 = int(col + long(fm));
        {
            float bv = t0a.x; int bi = c0;
            if (t1a.x > bv) { bv = t1a.x; bi = c0 + 8; }
            sh_v[r0a][fm] = bv; sh_i[r0a][fm] = bi;
        }
        {
            float bv = t0a.y; int bi = c0;
            if (t1a.y > bv) { bv = t1a.y; bi = c0 + 8; }
            sh_v[r1a][fm] = bv; sh_i[r1a][fm] = bi;
        }
        {
            float bv = t0b.x; int bi = c0;
            if (t1b.x > bv) { bv = t1b.x; bi = c0 + 8; }
            sh_v[r0b][fm] = bv; sh_i[r0b][fm] = bi;
        }
        {
            float bv = t0b.y; int bi = c0;
            if (t1b.y > bv) { bv = t1b.y; bi = c0 + 8; }
            sh_v[r1b][fm] = bv; sh_i[r1b][fm] = bi;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 16u && int(lane) < T) {
            float mv = sh_v[lane][0];
            int mi = sh_i[lane][0];
            #pragma unroll
            for (int j = 1; j < 8; ++j) {
                float v = sh_v[lane][j];
                int idx = sh_i[lane][j];
                if (v > mv || (v == mv && idx < mi)) {
                    mv = v;
                    mi = idx;
                }
            }
            const int n_tgs = N >> 4;
            out_val[(size_t)lane * (size_t)n_tgs + (size_t)tgx] = mv;
            out_idx[(size_t)lane * (size_t)n_tgs + (size_t)tgx] = mi;
        }
    }
}

kernel void muse_q4_mma_bn32_m16_k6656(
    device const half *x [[buffer(0)]], device const uchar *w_bytes [[buffer(1)]],
    device const bfloat *scales [[buffer(2)]], device const bfloat *biases [[buffer(3)]],
    device float *out [[buffer(4)]], constant int &K [[buffer(5)]],
    constant int &N [[buffer(6)]], constant int &T [[buffer(7)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tgx [[threadgroup_position_in_grid]])
{
    (void)K;
    threadgroup float2 part[7 * 4 * 32];
    muse_q4_mma_bn16_m16_impl<6656>(x, w_bytes, scales, biases, out, part, N, T, sgid, lane, tgx);
}

kernel void muse_q4_mma_bn32_m16_k19968(
    device const half *x [[buffer(0)]], device const uchar *w_bytes [[buffer(1)]],
    device const bfloat *scales [[buffer(2)]], device const bfloat *biases [[buffer(3)]],
    device float *out [[buffer(4)]], constant int &K [[buffer(5)]],
    constant int &N [[buffer(6)]], constant int &T [[buffer(7)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tgx [[threadgroup_position_in_grid]])
{
    (void)K;
    threadgroup float2 part[7 * 4 * 32];
    muse_q4_mma_bn16_m16_impl<19968>(x, w_bytes, scales, biases, out, part, N, T, sgid, lane, tgx);
}

kernel void muse_q4_mma_bn32_m16_k4096(
    device const half *x [[buffer(0)]], device const uchar *w_bytes [[buffer(1)]],
    device const bfloat *scales [[buffer(2)]], device const bfloat *biases [[buffer(3)]],
    device float *out [[buffer(4)]], constant int &K [[buffer(5)]],
    constant int &N [[buffer(6)]], constant int &T [[buffer(7)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tgx [[threadgroup_position_in_grid]])
{
    (void)K;
    threadgroup float2 part[7 * 4 * 32];
    muse_q4_mma_bn16_m16_impl<4096>(x, w_bytes, scales, biases, out, part, N, T, sgid, lane, tgx);
}

template <int K>
inline void muse_q4_mma_bn32_sg8_impl(
    device const half *x,
    device const uchar *w_bytes,
    device const bfloat *scales,
    device const bfloat *biases,
    device float *out,
    threadgroup float2 *part,
    int N,
    int T,
    uint sgid,
    uint lane,
    uint2 tgid)
{
    constexpr int BK = 128, WK = 8, TN = 4, BN = 32;
    constexpr long row_bytes = long(K) >> 1;
    constexpr int groups = K >> 6;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long col = long(tgid.x) * BN;
    const int r0 = int(tgid.y) * 8 + int(fn_);
    const int r1 = r0 + 1;
    const device uchar *wl = w_bytes + (col + long(fm)) * row_bytes + 8 * fn_;
    const device half *x0 = x + long(min(r0, T - 1)) * long(K) + 16 * fm;
    const device half *x1 = x + long(min(r1, T - 1)) * long(K) + 16 * fm;

    simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc2 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc3 = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (col + long(fm)) * long(groups) + long(g_off);

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<half, 8> xa0 = *((const device vec<half, 8> *)(x0 + k));
        const vec<half, 8> xb0 = *((const device vec<half, 8> *)(x0 + k + 8));
        const vec<half, 8> xa1 = *((const device vec<half, 8> *)(x1 + k));
        const vec<half, 8> xb1 = *((const device vec<half, 8> *)(x1 + k + 8));
        const int kg = k >> 6;
        const uint4 wq0 = *((const device uint4 *)(wl + 0 * row_bytes + (k >> 1)));
        const uint4 wq1 = *((const device uint4 *)(wl + 8 * row_bytes + (k >> 1)));
        const uint4 wq2 = *((const device uint4 *)(wl + 16 * row_bytes + (k >> 1)));
        const uint4 wq3 = *((const device uint4 *)(wl + 24 * row_bytes + (k >> 1)));
        const half sc0 = half(scales[sb_base + 0 * long(groups) + kg]);
        const half bs0 = half(biases[sb_base + 0 * long(groups) + kg]);
        const half sc1 = half(scales[sb_base + 8 * long(groups) + kg]);
        const half bs1 = half(biases[sb_base + 8 * long(groups) + kg]);
        const half sc2 = half(scales[sb_base + 16 * long(groups) + kg]);
        const half bs2 = half(biases[sb_base + 16 * long(groups) + kg]);
        const half sc3 = half(scales[sb_base + 24 * long(groups) + kg]);
        const half bs3 = half(biases[sb_base + 24 * long(groups) + kg]);
        MUSE_MMA_STEP_H(acc0, wq0, sc0, bs0, xa0, xa1, xb0, xb1);
        MUSE_MMA_STEP_H(acc1, wq1, sc1, bs1, xa0, xa1, xb0, xb1);
        MUSE_MMA_STEP_H(acc2, wq2, sc2, bs2, xa0, xa1, xb0, xb1);
        MUSE_MMA_STEP_H(acc3, wq3, sc3, bs3, xa0, xa1, xb0, xb1);
    }

    if (sgid > 0) {
        part[((int(sgid) - 1) * TN + 0) * 32 + int(lane)] = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 1) * 32 + int(lane)] = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 2) * 32 + int(lane)] = float2(acc2.thread_elements()[0], acc2.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 3) * 32 + int(lane)] = float2(acc3.thread_elements()[0], acc3.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float2 t0 = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        float2 t1 = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
        float2 t2 = float2(acc2.thread_elements()[0], acc2.thread_elements()[1]);
        float2 t3 = float2(acc3.thread_elements()[0], acc3.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            t0 += part[(wk * TN + 0) * 32 + int(lane)];
            t1 += part[(wk * TN + 1) * 32 + int(lane)];
            t2 += part[(wk * TN + 2) * 32 + int(lane)];
            t3 += part[(wk * TN + 3) * 32 + int(lane)];
        }
        if (r0 < T) {
            out[long(r0) * long(N) + col +  0 + long(fm)] = t0.x;
            out[long(r0) * long(N) + col +  8 + long(fm)] = t1.x;
            out[long(r0) * long(N) + col + 16 + long(fm)] = t2.x;
            out[long(r0) * long(N) + col + 24 + long(fm)] = t3.x;
        }
        if (r1 < T) {
            out[long(r1) * long(N) + col +  0 + long(fm)] = t0.y;
            out[long(r1) * long(N) + col +  8 + long(fm)] = t1.y;
            out[long(r1) * long(N) + col + 16 + long(fm)] = t2.y;
            out[long(r1) * long(N) + col + 24 + long(fm)] = t3.y;
        }
    }
}

// ---------------------------------------------------------------------------
// Fused Q4 MMA lm_head + per-TG top-1 argmax (K=6656, BN=16, WK=8, T<=8):
// 2 live accumulators/SG (matching u4_m8 224 GB/s register footprint) over V/16 partials.
// ---------------------------------------------------------------------------
kernel void muse_q4_mma_bn32_sg8_k6656_argmax(
    device const half *x         [[buffer(0)]],
    device const uchar *w_bytes  [[buffer(1)]],
    device const bfloat *scales  [[buffer(2)]],
    device const bfloat *biases  [[buffer(3)]],
    device float *out_val        [[buffer(4)]],
    device int *out_idx          [[buffer(5)]],
    constant int &N              [[buffer(6)]],
    constant int &T              [[buffer(7)]],
    uint sgid                    [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint2 tgid                   [[threadgroup_position_in_grid]])
{
    constexpr int K = 6656, BK = 128, WK = 8, TN = 2, BN = 16;
    constexpr long row_bytes = long(K) >> 1;
    constexpr int groups = K >> 6;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long col = long(tgid.x) * BN;
    const int r0 = int(tgid.y) * 8 + int(fn_);
    const int r1 = r0 + 1;
    const device uchar *wl = w_bytes + (col + long(fm)) * row_bytes + 8 * fn_;
    const device half *x0 = x + long(min(r0, T - 1)) * long(K) + 16 * fm;
    const device half *x1 = x + long(min(r1, T - 1)) * long(K) + 16 * fm;

    simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (col + long(fm)) * long(groups) + long(g_off);

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<half, 8> xa0 = *((const device vec<half, 8> *)(x0 + k));
        const vec<half, 8> xb0 = *((const device vec<half, 8> *)(x0 + k + 8));
        const vec<half, 8> xa1 = *((const device vec<half, 8> *)(x1 + k));
        const vec<half, 8> xb1 = *((const device vec<half, 8> *)(x1 + k + 8));
        const int kg = k >> 6;
        const uint4 wq0 = *((const device uint4 *)(wl + 0 * row_bytes + (k >> 1)));
        const uint4 wq1 = *((const device uint4 *)(wl + 8 * row_bytes + (k >> 1)));
        const half sc0 = half(scales[sb_base + 0 * long(groups) + kg]);
        const half bs0 = half(biases[sb_base + 0 * long(groups) + kg]);
        const half sc1 = half(scales[sb_base + 8 * long(groups) + kg]);
        const half bs1 = half(biases[sb_base + 8 * long(groups) + kg]);
        MUSE_MMA_STEP_H(acc0, wq0, sc0, bs0, xa0, xa1, xb0, xb1);
        MUSE_MMA_STEP_H(acc1, wq1, sc1, bs1, xa0, xa1, xb0, xb1);
    }

    threadgroup float2 part[7 * 2 * 32];
    if (sgid > 0) {
        part[((int(sgid) - 1) * TN + 0) * 32 + int(lane)] = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 1) * 32 + int(lane)] = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float2 t0 = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        float2 t1 = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            t0 += part[(wk * TN + 0) * 32 + int(lane)];
            t1 += part[(wk * TN + 1) * 32 + int(lane)];
        }
        const int c0 = int(col + long(fm));
        float bv0 = t0.x; int bi0 = c0;
        if (t1.x > bv0) { bv0 = t1.x; bi0 = c0 + 8; }
        float bv1 = t0.y; int bi1 = c0;
        if (t1.y > bv1) { bv1 = t1.y; bi1 = c0 + 8; }

        threadgroup float sh_v[8][8];
        threadgroup int sh_i[8][8];
        sh_v[fn_][fm] = bv0;
        sh_i[fn_][fm] = bi0;
        sh_v[fn_ + 1][fm] = bv1;
        sh_i[fn_ + 1][fm] = bi1;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 8u) {
            const int row = int(tgid.y) * 8 + int(lane);
            if (row < T) {
                float mv = sh_v[lane][0];
                int mi = sh_i[lane][0];
                #pragma unroll
                for (int j = 1; j < 8; ++j) {
                    float v = sh_v[lane][j];
                    int idx = sh_i[lane][j];
                    if (v > mv || (v == mv && idx < mi)) {
                        mv = v;
                        mi = idx;
                    }
                }
                const int n_tgs = N >> 4;
                out_val[(size_t)row * (size_t)n_tgs + (size_t)tgid.x] = mv;
                out_idx[(size_t)row * (size_t)n_tgs + (size_t)tgid.x] = mi;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fused Single-Dispatch Q4 g64 MMA Q+K+V+Gate (BN=16, WK=8, TN=2, T=2..8, F16 act).
// Eliminates 3 dispatches/layer and 16-TG tail stalls on k_proj/v_proj while
// sharing x across all 4 attention projections at the 231 GB/s BN=16 footprint.
// ---------------------------------------------------------------------------
kernel void muse_q4_g64_u4_m8_qkvg_f16(
    device const half *x         [[buffer(0)]],
    device const uchar *wq       [[buffer(1)]],
    device const bfloat *sq      [[buffer(2)]],
    device const bfloat *bq      [[buffer(3)]],
    device const uchar *wk       [[buffer(4)]],
    device const bfloat *sk      [[buffer(5)]],
    device const bfloat *bk      [[buffer(6)]],
    device const uchar *wv       [[buffer(7)]],
    device const bfloat *sv      [[buffer(8)]],
    device const bfloat *bv      [[buffer(9)]],
    device const uchar *wg       [[buffer(10)]],
    device const bfloat *sg_buf  [[buffer(11)]],
    device const bfloat *bg_buf  [[buffer(12)]],
    device float *out_q          [[buffer(13)]],
    device float *out_k          [[buffer(14)]],
    device float *out_v          [[buffer(15)]],
    device float *out_g          [[buffer(16)]],
    constant int &K              [[buffer(17)]],
    constant int &Nq             [[buffer(18)]],
    constant int &Nk             [[buffer(19)]],
    constant int &T              [[buffer(20)]],
    uint sgid                    [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint2 tgid                   [[threadgroup_position_in_grid]])
{
    constexpr int BK = 128, WK = 8, TN = 2, BN = 16;
    const int gcol = int(tgid.x) * BN;
    device const uchar *w_bytes;
    device const bfloat *scales;
    device const bfloat *biases;
    device float *out;
    int local_col;
    int out_N;
    if (gcol < Nq) {
        local_col = gcol;
        out_N = Nq;
        w_bytes = wq; scales = sq; biases = bq; out = out_q;
    } else if (gcol < Nq + Nk) {
        local_col = gcol - Nq;
        out_N = Nk;
        w_bytes = wk; scales = sk; biases = bk; out = out_k;
    } else if (gcol < Nq + 2 * Nk) {
        local_col = gcol - Nq - Nk;
        out_N = Nk;
        w_bytes = wv; scales = sv; biases = bv; out = out_v;
    } else {
        local_col = gcol - Nq - 2 * Nk;
        out_N = Nq;
        w_bytes = wg; scales = sg_buf; biases = bg_buf; out = out_g;
    }

    const long row_bytes = long(K) >> 1;
    const int groups = K >> 6;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const int r0 = int(fn_);
    const int r1 = r0 + 1;
    const device uchar *wl = w_bytes + (long(local_col) + long(fm)) * row_bytes + 8 * fn_;
    const device half *x0 = x + long(min(r0, T - 1)) * long(K) + 16 * fm;
    const device half *x1 = x + long(min(r1, T - 1)) * long(K) + 16 * fm;

    simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (long(local_col) + long(fm)) * long(groups) + long(g_off);

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<half, 8> xa0 = *((const device vec<half, 8> *)(x0 + k));
        const vec<half, 8> xb0 = *((const device vec<half, 8> *)(x0 + k + 8));
        const vec<half, 8> xa1 = *((const device vec<half, 8> *)(x1 + k));
        const vec<half, 8> xb1 = *((const device vec<half, 8> *)(x1 + k + 8));
        const int kg = k >> 6;
        const uint4 wq0 = *((const device uint4 *)(wl + 0 * row_bytes + (k >> 1)));
        const uint4 wq1 = *((const device uint4 *)(wl + 8 * row_bytes + (k >> 1)));
        const half sc0 = half(scales[sb_base + 0 * long(groups) + kg]);
        const half bs0 = half(biases[sb_base + 0 * long(groups) + kg]);
        const half sc1 = half(scales[sb_base + 8 * long(groups) + kg]);
        const half bs1 = half(biases[sb_base + 8 * long(groups) + kg]);
        MUSE_MMA_STEP_H(acc0, wq0, sc0, bs0, xa0, xa1, xb0, xb1);
        MUSE_MMA_STEP_H(acc1, wq1, sc1, bs1, xa0, xa1, xb0, xb1);
    }

    threadgroup float2 part[7 * 2 * 32];
    if (sgid > 0) {
        part[((int(sgid) - 1) * TN + 0) * 32 + int(lane)] = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 1) * 32 + int(lane)] = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float2 t0 = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        float2 t1 = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            t0 += part[(wk * TN + 0) * 32 + int(lane)];
            t1 += part[(wk * TN + 1) * 32 + int(lane)];
        }
        if (r0 < T) {
            out[long(r0) * long(out_N) + long(local_col) + 0 + long(fm)] = t0.x;
            out[long(r0) * long(out_N) + long(local_col) + 8 + long(fm)] = t1.x;
        }
        if (r1 < T) {
            out[long(r1) * long(out_N) + long(local_col) + 0 + long(fm)] = t0.y;
            out[long(r1) * long(out_N) + long(local_col) + 8 + long(fm)] = t1.y;
        }
    }
}

kernel void muse_argmax_reduce_n(
    device const float *part_val [[buffer(0)]],
    device const int *part_idx   [[buffer(1)]],
    device int *out_argmax       [[buffer(2)]],
    constant int &n_parts        [[buffer(3)]],
    uint tgid_x                  [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]])
{
    const size_t base = (size_t)tgid_x * (size_t)n_parts;
    float best_v = -1e38f;
    int best_i = 0;
    for (int i = int(tid); i < n_parts; i += 256) {
        float v = part_val[base + (size_t)i];
        int idx = part_idx[base + (size_t)i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    threadgroup float sh_v[256];
    threadgroup int sh_i[256];
    sh_v[tid] = best_v;
    sh_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float ov = sh_v[tid + s];
            int oi = sh_i[tid + s];
            if (ov > sh_v[tid] || (ov == sh_v[tid] && oi < sh_i[tid])) {
                sh_v[tid] = ov;
                sh_i[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) out_argmax[tgid_x] = sh_i[0];
}

kernel void muse_q4_mma_bn32_sg8_k6656(
    device const half *x [[buffer(0)]], device const uchar *w_bytes [[buffer(1)]],
    device const bfloat *scales [[buffer(2)]], device const bfloat *biases [[buffer(3)]],
    device float *out [[buffer(4)]], constant int &K [[buffer(5)]],
    constant int &N [[buffer(6)]], constant int &T [[buffer(7)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    (void)K;
    threadgroup float2 part[7 * 4 * 32];
    muse_q4_mma_bn32_sg8_impl<6656>(x, w_bytes, scales, biases, out, part, N, T, sgid, lane, tgid);
}

kernel void muse_q4_mma_bn32_sg8_k19968(
    device const half *x [[buffer(0)]], device const uchar *w_bytes [[buffer(1)]],
    device const bfloat *scales [[buffer(2)]], device const bfloat *biases [[buffer(3)]],
    device float *out [[buffer(4)]], constant int &K [[buffer(5)]],
    constant int &N [[buffer(6)]], constant int &T [[buffer(7)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    (void)K;
    threadgroup float2 part[7 * 4 * 32];
    muse_q4_mma_bn32_sg8_impl<19968>(x, w_bytes, scales, biases, out, part, N, T, sgid, lane, tgid);
}

kernel void muse_q4_mma_bn32_sg8_k4096(
    device const half *x [[buffer(0)]], device const uchar *w_bytes [[buffer(1)]],
    device const bfloat *scales [[buffer(2)]], device const bfloat *biases [[buffer(3)]],
    device float *out [[buffer(4)]], constant int &K [[buffer(5)]],
    constant int &N [[buffer(6)]], constant int &T [[buffer(7)]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    (void)K;
    threadgroup float2 part[7 * 4 * 32];
    muse_q4_mma_bn32_sg8_impl<4096>(x, w_bytes, scales, biases, out, part, N, T, sgid, lane, tgid);
}

kernel void muse_q4_mma_bn32_sg8(
    device const half *x         [[buffer(0)]],
    device const uchar *w_bytes  [[buffer(1)]],
    device const bfloat *scales  [[buffer(2)]],
    device const bfloat *biases  [[buffer(3)]],
    device float *out            [[buffer(4)]],
    constant int &K              [[buffer(5)]],
    constant int &N              [[buffer(6)]],
    constant int &T              [[buffer(7)]],
    uint sgid                    [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint2 tgid                   [[threadgroup_position_in_grid]])
{
    constexpr int BK = 128, WK = 8, TN = 4, BN = 32;
    const long row_bytes = long(K) >> 1;
    const int groups = K >> 6;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long col = long(tgid.x) * BN;
    const int r0 = int(tgid.y) * 8 + int(fn_);
    const int r1 = r0 + 1;
    const device uchar *wl = w_bytes + (col + long(fm)) * row_bytes + 8 * fn_;
    const device half *x0 = x + long(min(r0, T - 1)) * long(K) + 16 * fm;
    const device half *x1 = x + long(min(r1, T - 1)) * long(K) + 16 * fm;

    simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc2 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc3 = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (col + long(fm)) * long(groups) + long(g_off);

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<half, 8> xa0 = *((const device vec<half, 8> *)(x0 + k));
        const vec<half, 8> xb0 = *((const device vec<half, 8> *)(x0 + k + 8));
        const vec<half, 8> xa1 = *((const device vec<half, 8> *)(x1 + k));
        const vec<half, 8> xb1 = *((const device vec<half, 8> *)(x1 + k + 8));
        const int kg = k >> 6;
        const uint4 wq0 = *((const device uint4 *)(wl + 0 * row_bytes + (k >> 1)));
        const uint4 wq1 = *((const device uint4 *)(wl + 8 * row_bytes + (k >> 1)));
        const uint4 wq2 = *((const device uint4 *)(wl + 16 * row_bytes + (k >> 1)));
        const uint4 wq3 = *((const device uint4 *)(wl + 24 * row_bytes + (k >> 1)));
        const float sc0 = float(scales[sb_base + 0 * long(groups) + kg]);
        const float bs0 = float(biases[sb_base + 0 * long(groups) + kg]);
        const float sc1 = float(scales[sb_base + 8 * long(groups) + kg]);
        const float bs1 = float(biases[sb_base + 8 * long(groups) + kg]);
        const float sc2 = float(scales[sb_base + 16 * long(groups) + kg]);
        const float bs2 = float(biases[sb_base + 16 * long(groups) + kg]);
        const float sc3 = float(scales[sb_base + 24 * long(groups) + kg]);
        const float bs3 = float(biases[sb_base + 24 * long(groups) + kg]);
        MUSE_MMA_STEP_H(acc0, wq0, sc0, bs0, xa0, xa1, xb0, xb1);
        MUSE_MMA_STEP_H(acc1, wq1, sc1, bs1, xa0, xa1, xb0, xb1);
        MUSE_MMA_STEP_H(acc2, wq2, sc2, bs2, xa0, xa1, xb0, xb1);
        MUSE_MMA_STEP_H(acc3, wq3, sc3, bs3, xa0, xa1, xb0, xb1);
    }

    threadgroup float2 part[(WK - 1) * TN * 32];
    if (sgid > 0) {
        part[((int(sgid) - 1) * TN + 0) * 32 + int(lane)] = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 1) * 32 + int(lane)] = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 2) * 32 + int(lane)] = float2(acc2.thread_elements()[0], acc2.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 3) * 32 + int(lane)] = float2(acc3.thread_elements()[0], acc3.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float2 t0 = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        float2 t1 = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
        float2 t2 = float2(acc2.thread_elements()[0], acc2.thread_elements()[1]);
        float2 t3 = float2(acc3.thread_elements()[0], acc3.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            t0 += part[(wk * TN + 0) * 32 + int(lane)];
            t1 += part[(wk * TN + 1) * 32 + int(lane)];
            t2 += part[(wk * TN + 2) * 32 + int(lane)];
            t3 += part[(wk * TN + 3) * 32 + int(lane)];
        }
        if (r0 < T) {
            out[long(r0) * long(N) + col +  0 + long(fm)] = t0.x;
            out[long(r0) * long(N) + col +  8 + long(fm)] = t1.x;
            out[long(r0) * long(N) + col + 16 + long(fm)] = t2.x;
            out[long(r0) * long(N) + col + 24 + long(fm)] = t3.x;
        }
        if (r1 < T) {
            out[long(r1) * long(N) + col +  0 + long(fm)] = t0.y;
            out[long(r1) * long(N) + col +  8 + long(fm)] = t1.y;
            out[long(r1) * long(N) + col + 16 + long(fm)] = t2.y;
            out[long(r1) * long(N) + col + 24 + long(fm)] = t3.y;
        }
    }
}

struct MuseTreeMeta {
    uint enabled;
    uint n_sub;
    uint depth[16];
    uint mask[16];
};

// ---------------------------------------------------------------------------
// Scaleless FP32 QK-Norm + Q * qk_scale_factor + optional NeoX RoPE + BF16 KV write.
// Parallelized: 1 simdgroup (32 threads) per (head, token) with exp2 RoPE frequencies.
// ---------------------------------------------------------------------------
kernel void muse_qk_norm_rope_kv_bf16(
    device float *q_buf          [[buffer(0)]],
    device float *k_buf          [[buffer(1)]],
    device const float *v_buf    [[buffer(2)]],
    device bfloat *k_cache       [[buffer(3)]],
    device bfloat *v_cache       [[buffer(4)]],
    constant int &n_heads        [[buffer(5)]],
    constant int &n_kv_heads     [[buffer(6)]],
    constant int &head_dim       [[buffer(7)]],
    constant int &kv_cap         [[buffer(8)]],
    constant int &start_pos      [[buffer(9)]],
    constant int &is_sliding     [[buffer(10)]],
    constant int &sliding_window [[buffer(11)]],
    constant float &rope_theta   [[buffer(12)]],
    constant float &eps          [[buffer(13)]],
    constant float &qk_scale     [[buffer(14)]],
    device bfloat *q_bf16        [[buffer(15)]],
    constant MuseTreeMeta &tree  [[buffer(16)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    const int h = int(tgid.x);
    const int t_idx = int(tgid.y);
    const int total_h = n_heads + n_kv_heads;
    if (h >= total_h) return;

    const int half_d = head_dim >> 1;
    const int kv_pos = start_pos + t_idx;
    const int pos = start_pos + ((tree.enabled & 1u) != 0u ? int(tree.depth[t_idx]) : t_idx);
    const bool write_qb = ((tree.enabled & 2u) == 0u);
    const float inv_log_theta = (rope_theta > 0.0f) ? (-log2(rope_theta) / float(head_dim)) : 0.0f;

    if (h < n_heads) {
        const size_t q_off = ((size_t)t_idx * (size_t)n_heads + (size_t)h) * (size_t)head_dim;
        device float *qh = q_buf + q_off;
        device bfloat *qb = q_bf16 + q_off;
        float sum_sq = 0.0f;
        for (int d = int(lane); d < head_dim; d += 32) {
            float v = qh[d];
            sum_sq += v * v;
        }
        float inv_rms = rsqrt(simd_sum(sum_sq) / float(head_dim) + eps) * qk_scale;
        if (rope_theta > 0.0f) {
            for (int d = int(lane); d < half_d; d += 32) {
                float freq = float(pos) * exp2(float(2 * d) * inv_log_theta);
                float c = cos(freq);
                float s = sin(freq);
                float x0 = qh[d] * inv_rms;
                float x1 = qh[d + half_d] * inv_rms;
                float r0 = x0 * c - x1 * s;
                float r1 = x1 * c + x0 * s;
                qh[d] = r0;
                qh[d + half_d] = r1;
                if (write_qb) {
                    qb[d] = bfloat(r0);
                    qb[d + half_d] = bfloat(r1);
                }
            }
        } else {
            for (int d = int(lane); d < head_dim; d += 32) {
                float r = qh[d] * inv_rms;
                qh[d] = r;
                if (write_qb) qb[d] = bfloat(r);
            }
        }
    } else {
        const int kvh = h - n_heads;
        device float *kh = k_buf + ((size_t)t_idx * (size_t)n_kv_heads + (size_t)kvh) * (size_t)head_dim;
        device const float *vh = v_buf + ((size_t)t_idx * (size_t)n_kv_heads + (size_t)kvh) * (size_t)head_dim;
        float sum_sq = 0.0f;
        for (int d = int(lane); d < head_dim; d += 32) {
            float v = kh[d];
            sum_sq += v * v;
        }
        float inv_rms = rsqrt(simd_sum(sum_sq) / float(head_dim) + eps);
        const int slot = is_sliding ? (kv_pos % kv_cap) : kv_pos;
        device bfloat *kc = k_cache + ((size_t)kvh * (size_t)kv_cap + (size_t)slot) * (size_t)head_dim;
        device bfloat *vc = v_cache + ((size_t)kvh * (size_t)kv_cap + (size_t)slot) * (size_t)head_dim;
        if (rope_theta > 0.0f) {
            for (int d = int(lane); d < half_d; d += 32) {
                float freq = float(pos) * exp2(float(2 * d) * inv_log_theta);
                float c = cos(freq);
                float s = sin(freq);
                float x0 = kh[d] * inv_rms;
                float x1 = kh[d + half_d] * inv_rms;
                float r0 = x0 * c - x1 * s;
                float r1 = x1 * c + x0 * s;
                kh[d] = r0;
                kh[d + half_d] = r1;
                kc[d] = bfloat(r0);
                kc[d + half_d] = bfloat(r1);
                vc[d] = bfloat(vh[d]);
                vc[d + half_d] = bfloat(vh[d + half_d]);
            }
        } else {
            for (int d = int(lane); d < head_dim; d += 32) {
                float r = kh[d] * inv_rms;
                kh[d] = r;
                kc[d] = bfloat(r);
                vc[d] = bfloat(vh[d]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fused QK-Norm + Q * qk_scale + optional RoPE + Q4_GS32 KV quantize/write
// for full-attention layers (head_dim % 32 == 0). Each 32-dim group packs into
// 4x uint32 (16B) + bfloat2 (scale, min) (4B) = 20B vs 64B BF16 (3.2x smaller).
// ---------------------------------------------------------------------------
kernel void muse_qk_norm_rope_kv_q4_gs32(
    device float *q_buf          [[buffer(0)]],
    device float *k_buf          [[buffer(1)]],
    device const float *v_buf    [[buffer(2)]],
    device uint *k_q4            [[buffer(3)]],
    device bfloat2 *k_sb         [[buffer(4)]],
    device uint *v_q4            [[buffer(5)]],
    device bfloat2 *v_sb         [[buffer(6)]],
    constant int &n_heads        [[buffer(7)]],
    constant int &n_kv_heads     [[buffer(8)]],
    constant int &head_dim       [[buffer(9)]],
    constant int &kv_cap         [[buffer(10)]],
    constant int &start_pos      [[buffer(11)]],
    constant float &rope_theta   [[buffer(12)]],
    constant float &eps          [[buffer(13)]],
    constant float &qk_scale     [[buffer(14)]],
    device bfloat *q_bf16        [[buffer(15)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    int h = int(gid.x);
    int t_idx = int(gid.y);
    int total_h = n_heads + n_kv_heads;
    if (h >= total_h) return;

    int half_d = head_dim >> 1;
    int pos = start_pos + t_idx;

    if (h < n_heads) {
        const size_t q_off = ((size_t)t_idx * (size_t)n_heads + (size_t)h) * (size_t)head_dim;
        device float *qh = q_buf + q_off;
        device bfloat *qb = q_bf16 + q_off;
        float sum_sq = 0.0f;
        for (int d = 0; d < head_dim; ++d) sum_sq += qh[d] * qh[d];
        float inv_rms = rsqrt(sum_sq / float(head_dim) + eps) * qk_scale;
        for (int d = 0; d < head_dim; ++d) qh[d] *= inv_rms;
        if (rope_theta > 0.0f) {
            for (int d = 0; d < half_d; ++d) {
                float freq = float(pos) / pow(rope_theta, float(2 * d) / float(head_dim));
                float c = cos(freq);
                float s = sin(freq);
                float x0 = qh[d];
                float x1 = qh[d + half_d];
                float r0 = x0 * c - x1 * s;
                float r1 = x1 * c + x0 * s;
                qh[d] = r0;
                qh[d + half_d] = r1;
                qb[d] = bfloat(r0);
                qb[d + half_d] = bfloat(r1);
            }
        } else {
            for (int d = 0; d < head_dim; ++d) qb[d] = bfloat(qh[d]);
        }
    } else {
        int kvh = h - n_heads;
        device float *kh = k_buf + ((size_t)t_idx * (size_t)n_kv_heads + (size_t)kvh) * (size_t)head_dim;
        device const float *vh = v_buf + ((size_t)t_idx * (size_t)n_kv_heads + (size_t)kvh) * (size_t)head_dim;
        float sum_sq = 0.0f;
        for (int d = 0; d < head_dim; ++d) sum_sq += kh[d] * kh[d];
        float inv_rms = rsqrt(sum_sq / float(head_dim) + eps);
        for (int d = 0; d < head_dim; ++d) kh[d] *= inv_rms;
        if (rope_theta > 0.0f) {
            for (int d = 0; d < half_d; ++d) {
                float freq = float(pos) / pow(rope_theta, float(2 * d) / float(head_dim));
                float c = cos(freq);
                float s = sin(freq);
                float x0 = kh[d];
                float x1 = kh[d + half_d];
                kh[d] = x0 * c - x1 * s;
                kh[d + half_d] = x1 * c + x0 * s;
            }
        }

        const int n_groups = head_dim >> 5;
        const size_t sb_base = ((size_t)kvh * (size_t)kv_cap + (size_t)pos) * (size_t)n_groups;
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
}

// ---------------------------------------------------------------------------
// Scaleless QK-Norm + Q * qk_scale + optional NeoX RoPE (no KV write; paired
// with generic `dmlx_kv_encode_write` for Q8_GS32 and future `DmlxKvFormat`s).
// ---------------------------------------------------------------------------
kernel void muse_qk_norm_rope_only(
    device float *q_buf          [[buffer(0)]],
    device float *k_buf          [[buffer(1)]],
    constant int &n_heads        [[buffer(2)]],
    constant int &n_kv_heads     [[buffer(3)]],
    constant int &head_dim       [[buffer(4)]],
    constant int &start_pos      [[buffer(5)]],
    constant float &rope_theta   [[buffer(6)]],
    constant float &eps          [[buffer(7)]],
    constant float &qk_scale     [[buffer(8)]],
    device bfloat *q_bf16        [[buffer(9)]],
    constant MuseTreeMeta &tree  [[buffer(10)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    const int h = int(tgid.x);
    const int t_idx = int(tgid.y);
    const int total_h = n_heads + n_kv_heads;
    if (h >= total_h) return;
    const int half_d = head_dim >> 1;
    const int pos = start_pos + ((tree.enabled & 1u) != 0u ? int(tree.depth[t_idx]) : t_idx);
    const bool write_qb = ((tree.enabled & 2u) == 0u);
    const float inv_log_theta = (rope_theta > 0.0f) ? (-log2(rope_theta) / float(head_dim)) : 0.0f;
    if (h < n_heads) {
        const size_t q_off = ((size_t)t_idx * (size_t)n_heads + (size_t)h) * (size_t)head_dim;
        device float *vec = q_buf + q_off;
        device bfloat *qb = q_bf16 + q_off;
        float sum_sq = 0.0f;
        for (int d = int(lane); d < head_dim; d += 32) {
            float v = vec[d];
            sum_sq += v * v;
        }
        float inv_rms = rsqrt(simd_sum(sum_sq) / float(head_dim) + eps) * qk_scale;
        if (rope_theta > 0.0f) {
            for (int d = int(lane); d < half_d; d += 32) {
                float freq = float(pos) * exp2(float(2 * d) * inv_log_theta);
                float c = cos(freq);
                float s = sin(freq);
                float x0 = vec[d] * inv_rms;
                float x1 = vec[d + half_d] * inv_rms;
                float r0 = x0 * c - x1 * s;
                float r1 = x1 * c + x0 * s;
                vec[d] = r0;
                vec[d + half_d] = r1;
                if (write_qb) {
                    qb[d] = bfloat(r0);
                    qb[d + half_d] = bfloat(r1);
                }
            }
        } else {
            for (int d = int(lane); d < head_dim; d += 32) {
                float r = vec[d] * inv_rms;
                vec[d] = r;
                if (write_qb) qb[d] = bfloat(r);
            }
        }
    } else {
        device float *vec = k_buf + ((size_t)t_idx * (size_t)n_kv_heads + (size_t)(h - n_heads)) * (size_t)head_dim;
        float sum_sq = 0.0f;
        for (int d = int(lane); d < head_dim; d += 32) {
            float v = vec[d];
            sum_sq += v * v;
        }
        float inv_rms = rsqrt(simd_sum(sum_sq) / float(head_dim) + eps);
        if (rope_theta > 0.0f) {
            for (int d = int(lane); d < half_d; d += 32) {
                float freq = float(pos) * exp2(float(2 * d) * inv_log_theta);
                float c = cos(freq);
                float s = sin(freq);
                float x0 = vec[d] * inv_rms;
                float x1 = vec[d + half_d] * inv_rms;
                vec[d] = x0 * c - x1 * s;
                vec[d + half_d] = x1 * c + x0 * s;
            }
        } else {
            for (int d = int(lane); d < head_dim; d += 32) {
                vec[d] *= inv_rms;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Single-pass fused BF16 SDPA + sigmoid attention gate for head_dim == 128
// (4 simdgroups = 128 threads, 4 GQA query heads per TG sharing every K/V load
// in registers): 4x fewer KV loads and 4x fewer TGs at 2 KB TG memory while
// keeping 4-way K-parallelism and bit-identical per-head FP32 math across n_sub.
// ---------------------------------------------------------------------------
kernel void muse_sdpa_single_gate_bf16_hd128(
    device const float *q_buf    [[buffer(0)]],
    device const bfloat *k_cache [[buffer(1)]],
    device const bfloat *v_cache [[buffer(2)]],
    device const float *gate_buf [[buffer(3)]],
    device float *out_f32        [[buffer(4)]],
    device bfloat *out_bf16      [[buffer(5)]],
    constant int &n_heads        [[buffer(6)]],
    constant int &n_kv_heads     [[buffer(7)]],
    constant int &kv_cap         [[buffer(8)]],
    constant int &start_pos      [[buffer(9)]],
    constant int &is_sliding     [[buffer(10)]],
    constant int &sliding_window [[buffer(11)]],
    constant float &attn_scale   [[buffer(12)]],
    constant int &out_f16        [[buffer(13)]],
    constant MuseTreeMeta &tree  [[buffer(14)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]])
{
    const int h0 = int(tgid.x) * 4;
    const int t_idx = int(tgid.y);
    if (h0 >= n_heads) return;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;

    const bool use_tree = ((tree.enabled & 1u) != 0u);
    const int q_pos = start_pos + (use_tree ? int(tree.depth[t_idx]) : t_idx);
    const int kv_start = is_sliding ? max(0, q_pos - sliding_window + 1) : 0;
    const int kv_end = use_tree ? (start_pos + int(tree.n_sub)) : (start_pos + t_idx + 1);
    const uint row_mask = use_tree ? tree.mask[t_idx] : 0u;
    const int kvh = (h0 * n_kv_heads) / n_heads;

    const size_t q_base = ((size_t)t_idx * (size_t)n_heads + (size_t)h0) * 128u;
    const float4 qv0 = ((device const float4 *)(q_buf + q_base + 0u * 128u))[lane];
    const float4 qv1 = ((device const float4 *)(q_buf + q_base + 1u * 128u))[lane];
    const float4 qv2 = ((device const float4 *)(q_buf + q_base + 2u * 128u))[lane];
    const float4 qv3 = ((device const float4 *)(q_buf + q_base + 3u * 128u))[lane];
    const size_t kv_head_base = (size_t)kvh * (size_t)kv_cap * 128u;

    const float scale_log2 = attn_scale * 1.4426950408889634f;
    float m0 = -1e38f, l0 = 0.0f; float4 o0 = float4(0.0f);
    float m1 = -1e38f, l1 = 0.0f; float4 o1 = float4(0.0f);
    float m2 = -1e38f, l2 = 0.0f; float4 o2 = float4(0.0f);
    float m3 = -1e38f, l3 = 0.0f; float4 o3 = float4(0.0f);

    for (int kp = kv_start + int(sg); kp < kv_end; kp += 4) {
        if (use_tree && kp >= start_pos) {
            const uint local_j = uint(kp - start_pos);
            if (((row_mask >> local_j) & 1u) == 0u) continue;
        }
        const int slot = is_sliding ? (kp % kv_cap) : kp;
        const size_t kv_off = kv_head_base + (size_t)slot * 128u;
        const float4 kv = float4(((device const bfloat4 *)(k_cache + kv_off))[lane]);
        const float4 vv = float4(((device const bfloat4 *)(v_cache + kv_off))[lane]);

        {
            const float sc = simd_sum(dot(qv0, kv)) * scale_log2;
            const float mn = max(m0, sc);
            const float al = metal::fast::exp2(m0 - mn);
            const float p = metal::fast::exp2(sc - mn);
            m0 = mn; l0 = l0 * al + p; o0 = fma(vv, float4(p), o0 * al);
        }
        {
            const float sc = simd_sum(dot(qv1, kv)) * scale_log2;
            const float mn = max(m1, sc);
            const float al = metal::fast::exp2(m1 - mn);
            const float p = metal::fast::exp2(sc - mn);
            m1 = mn; l1 = l1 * al + p; o1 = fma(vv, float4(p), o1 * al);
        }
        {
            const float sc = simd_sum(dot(qv2, kv)) * scale_log2;
            const float mn = max(m2, sc);
            const float al = metal::fast::exp2(m2 - mn);
            const float p = metal::fast::exp2(sc - mn);
            m2 = mn; l2 = l2 * al + p; o2 = fma(vv, float4(p), o2 * al);
        }
        {
            const float sc = simd_sum(dot(qv3, kv)) * scale_log2;
            const float mn = max(m3, sc);
            const float al = metal::fast::exp2(m3 - mn);
            const float p = metal::fast::exp2(sc - mn);
            m3 = mn; l3 = l3 * al + p; o3 = fma(vv, float4(p), o3 * al);
        }
    }

    threadgroup float sh_m[4];
    threadgroup float sh_l[4];
    threadgroup float4 sh_o[4 * 32];
    const float ms[4] = { m0, m1, m2, m3 };
    const float ls[4] = { l0, l1, l2, l3 };
    const float4 os[4] = { o0, o1, o2, o3 };
    #pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        if (qi > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            sh_m[sg] = ms[qi];
            sh_l[sg] = ls[qi];
        }
        sh_o[sg * 32u + lane] = os[qi];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float m_max = -1e38f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (sh_l[s] > 0.0f && sh_m[s] > m_max) m_max = sh_m[s];
            }
            float l_tot = 0.0f;
            float4 o_tot = float4(0.0f);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (sh_l[s] > 0.0f) {
                    float w = metal::fast::exp2(sh_m[s] - m_max);
                    l_tot += sh_l[s] * w;
                    o_tot += sh_o[(uint)s * 32u + lane] * w;
                }
            }
            const size_t q_off = q_base + (size_t)qi * 128u;
            const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            const float4 gv = ((device const float4 *)(gate_buf + q_off))[lane];
            const float4 gate_s = float4(dmlx_sigmoid(gv.x), dmlx_sigmoid(gv.y), dmlx_sigmoid(gv.z), dmlx_sigmoid(gv.w));
            const float4 val = (o_tot * inv_l) * gate_s;
            if (out_f16 != 0) {
                ((device half4 *)(out_bf16 + q_off))[lane] = half4(val);
            } else {
                ((device float4 *)(out_f32 + q_off))[lane] = val;
                device bfloat *ob = out_bf16 + q_off + lane * 4u;
                ob[0] = bfloat(val.x);
                ob[1] = bfloat(val.y);
                ob[2] = bfloat(val.z);
                ob[3] = bfloat(val.w);
            }
        }
    }
}

// Single-pass fused Q8_GS32 SDPA + sigmoid gate for head_dim == 128 (4 sg = 128t, 4 GQA heads/TG).
kernel void muse_sdpa_single_gate_q8_hd128(
    device const float *q_buf    [[buffer(0)]],
    device const uchar *k_q8     [[buffer(1)]],
    device const bfloat2 *k_sb   [[buffer(2)]],
    device const uchar *v_q8     [[buffer(3)]],
    device const bfloat2 *v_sb   [[buffer(4)]],
    device const float *gate_buf [[buffer(5)]],
    device float *out_f32        [[buffer(6)]],
    device bfloat *out_bf16      [[buffer(7)]],
    constant int &n_heads        [[buffer(8)]],
    constant int &n_kv_heads     [[buffer(9)]],
    constant int &kv_cap         [[buffer(10)]],
    constant int &start_pos      [[buffer(11)]],
    constant float &attn_scale   [[buffer(12)]],
    constant int &out_f16        [[buffer(13)]],
    constant MuseTreeMeta &tree  [[buffer(14)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]])
{
    const int h0 = int(tgid.x) * 4;
    const int t_idx = int(tgid.y);
    if (h0 >= n_heads) return;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint g = lane >> 3u;

    const bool use_tree = ((tree.enabled & 1u) != 0u);
    const int kv_end = use_tree ? (start_pos + int(tree.n_sub)) : (start_pos + t_idx + 1);
    const uint row_mask = use_tree ? tree.mask[t_idx] : 0u;
    const int kvh = (h0 * n_kv_heads) / n_heads;

    const size_t q_base = ((size_t)t_idx * (size_t)n_heads + (size_t)h0) * 128u;
    const float4 qv0 = ((device const float4 *)(q_buf + q_base + 0u * 128u))[lane];
    const float4 qv1 = ((device const float4 *)(q_buf + q_base + 1u * 128u))[lane];
    const float4 qv2 = ((device const float4 *)(q_buf + q_base + 2u * 128u))[lane];
    const float4 qv3 = ((device const float4 *)(q_buf + q_base + 3u * 128u))[lane];
    const size_t q8_head_base = (size_t)kvh * (size_t)kv_cap * 128u;
    const size_t sb_head_base = (size_t)kvh * (size_t)kv_cap * 4u;

    const float scale_log2 = attn_scale * 1.4426950408889634f;
    float m0 = -1e38f, l0 = 0.0f; float4 o0 = float4(0.0f);
    float m1 = -1e38f, l1 = 0.0f; float4 o1 = float4(0.0f);
    float m2 = -1e38f, l2 = 0.0f; float4 o2 = float4(0.0f);
    float m3 = -1e38f, l3 = 0.0f; float4 o3 = float4(0.0f);

    for (int kp = int(sg); kp < kv_end; kp += 4) {
        if (use_tree && kp >= start_pos) {
            const uint local_j = uint(kp - start_pos);
            if (((row_mask >> local_j) & 1u) == 0u) continue;
        }
        const size_t q8_off = q8_head_base + (size_t)kp * 128u;
        const size_t sb_off = sb_head_base + (size_t)kp * 4u + (size_t)g;
        const uchar4 kq = ((device const uchar4 *)(k_q8 + q8_off))[lane];
        const bfloat2 ksb = k_sb[sb_off];
        const float4 kv = float4(kq) * float(ksb.x) + float(ksb.y);
        const uchar4 vq = ((device const uchar4 *)(v_q8 + q8_off))[lane];
        const bfloat2 vsb = v_sb[sb_off];
        const float4 vv = float4(vq) * float(vsb.x) + float(vsb.y);

        {
            const float sc = simd_sum(dot(qv0, kv)) * scale_log2;
            const float mn = max(m0, sc);
            const float al = metal::fast::exp2(m0 - mn);
            const float p = metal::fast::exp2(sc - mn);
            m0 = mn; l0 = l0 * al + p; o0 = fma(vv, float4(p), o0 * al);
        }
        {
            const float sc = simd_sum(dot(qv1, kv)) * scale_log2;
            const float mn = max(m1, sc);
            const float al = metal::fast::exp2(m1 - mn);
            const float p = metal::fast::exp2(sc - mn);
            m1 = mn; l1 = l1 * al + p; o1 = fma(vv, float4(p), o1 * al);
        }
        {
            const float sc = simd_sum(dot(qv2, kv)) * scale_log2;
            const float mn = max(m2, sc);
            const float al = metal::fast::exp2(m2 - mn);
            const float p = metal::fast::exp2(sc - mn);
            m2 = mn; l2 = l2 * al + p; o2 = fma(vv, float4(p), o2 * al);
        }
        {
            const float sc = simd_sum(dot(qv3, kv)) * scale_log2;
            const float mn = max(m3, sc);
            const float al = metal::fast::exp2(m3 - mn);
            const float p = metal::fast::exp2(sc - mn);
            m3 = mn; l3 = l3 * al + p; o3 = fma(vv, float4(p), o3 * al);
        }
    }

    threadgroup float sh_m[4];
    threadgroup float sh_l[4];
    threadgroup float4 sh_o[4 * 32];
    const float ms[4] = { m0, m1, m2, m3 };
    const float ls[4] = { l0, l1, l2, l3 };
    const float4 os[4] = { o0, o1, o2, o3 };
    #pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        if (qi > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            sh_m[sg] = ms[qi];
            sh_l[sg] = ls[qi];
        }
        sh_o[sg * 32u + lane] = os[qi];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float m_max = -1e38f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (sh_l[s] > 0.0f && sh_m[s] > m_max) m_max = sh_m[s];
            }
            float l_tot = 0.0f;
            float4 o_tot = float4(0.0f);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (sh_l[s] > 0.0f) {
                    float w = metal::fast::exp2(sh_m[s] - m_max);
                    l_tot += sh_l[s] * w;
                    o_tot += sh_o[(uint)s * 32u + lane] * w;
                }
            }
            const size_t q_off = q_base + (size_t)qi * 128u;
            const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            const float4 gv = ((device const float4 *)(gate_buf + q_off))[lane];
            const float4 gate_s = float4(dmlx_sigmoid(gv.x), dmlx_sigmoid(gv.y), dmlx_sigmoid(gv.z), dmlx_sigmoid(gv.w));
            const float4 val = (o_tot * inv_l) * gate_s;
            if (out_f16 != 0) {
                ((device half4 *)(out_bf16 + q_off))[lane] = half4(val);
            } else {
                ((device float4 *)(out_f32 + q_off))[lane] = val;
                device bfloat *ob = out_bf16 + q_off + lane * 4u;
                ob[0] = bfloat(val.x);
                ob[1] = bfloat(val.y);
                ob[2] = bfloat(val.z);
                ob[3] = bfloat(val.w);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Split-K Tree-Aware FlashDecoding Stage 1 (head_dim == 128, 4 GQA heads/TG x 8 splits).
// Shares each Q8/BF16 KV load across 4 GQA heads and parallelizes prefix [0..start_pos)
// across 8 splits; split 7 also attends to masked tree suffix [start_pos..start_pos+n_sub).
// Output feeds directly into `muse_flash_decode_merge_gate` (part_ml stored in base e).
// Grid: (n_heads / 4, n_sub, 8), TG: (128, 1, 1) (4 simdgroups stride within each split).
// ---------------------------------------------------------------------------
kernel void muse_sdpa_split_tree_q8_hd128(
    device const float *q_buf    [[buffer(0)]],
    device const uchar *k_q8     [[buffer(1)]],
    device const bfloat2 *k_sb   [[buffer(2)]],
    device const uchar *v_q8     [[buffer(3)]],
    device const bfloat2 *v_sb   [[buffer(4)]],
    device float *part_o         [[buffer(5)]],
    device float2 *part_ml       [[buffer(6)]],
    constant int &n_heads        [[buffer(7)]],
    constant int &n_kv_heads     [[buffer(8)]],
    constant int &kv_cap         [[buffer(9)]],
    constant int &start_pos      [[buffer(10)]],
    constant float &attn_scale   [[buffer(11)]],
    constant MuseTreeMeta &tree  [[buffer(12)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]])
{
    const int h0 = int(tgid.x) * 4;
    const int t_idx = int(tgid.y);
    const int sp = int(tgid.z);
    if (h0 >= n_heads || sp >= 8) return;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint g = lane >> 3u;

    const bool use_tree = ((tree.enabled & 1u) != 0u);
    const int kv_end = use_tree ? (start_pos + int(tree.n_sub)) : (start_pos + t_idx + 1);
    const uint row_mask = use_tree ? tree.mask[t_idx] : 0u;
    const int chunk = (kv_end + 7) >> 3;
    const int s_begin = sp * chunk;
    const int s_end = min(kv_end, s_begin + chunk);

    const int kvh = (h0 * n_kv_heads) / n_heads;
    const size_t q_base = ((size_t)t_idx * (size_t)n_heads + (size_t)h0) * 128u;
    const float4 qv0 = ((device const float4 *)(q_buf + q_base + 0u * 128u))[lane];
    const float4 qv1 = ((device const float4 *)(q_buf + q_base + 1u * 128u))[lane];
    const float4 qv2 = ((device const float4 *)(q_buf + q_base + 2u * 128u))[lane];
    const float4 qv3 = ((device const float4 *)(q_buf + q_base + 3u * 128u))[lane];
    const size_t q8_head_base = (size_t)kvh * (size_t)kv_cap * 128u;
    const size_t sb_head_base = (size_t)kvh * (size_t)kv_cap * 4u;

    const float scale_log2 = attn_scale * 1.4426950408889634f;
    float m0 = -1e38f, l0 = 0.0f; float4 o0 = float4(0.0f);
    float m1 = -1e38f, l1 = 0.0f; float4 o1 = float4(0.0f);
    float m2 = -1e38f, l2 = 0.0f; float4 o2 = float4(0.0f);
    float m3 = -1e38f, l3 = 0.0f; float4 o3 = float4(0.0f);

    for (int kp = s_begin + int(sg); kp < s_end; kp += 4) {
        if (use_tree && kp >= start_pos) {
            const uint local_j = uint(kp - start_pos);
            if (((row_mask >> local_j) & 1u) == 0u) continue;
        }
        const size_t q8_off = q8_head_base + (size_t)kp * 128u;
        const size_t sb_off = sb_head_base + (size_t)kp * 4u + (size_t)g;
        const uchar4 kq = ((device const uchar4 *)(k_q8 + q8_off))[lane];
        const bfloat2 ksb = k_sb[sb_off];
        const float4 kv = float4(kq) * float(ksb.x) + float(ksb.y);
        const uchar4 vq = ((device const uchar4 *)(v_q8 + q8_off))[lane];
        const bfloat2 vsb = v_sb[sb_off];
        const float4 vv = float4(vq) * float(vsb.x) + float(vsb.y);
        {
            const float sc = simd_sum(dot(qv0, kv)) * scale_log2;
            const float mn = max(m0, sc);
            const float al = metal::fast::exp2(m0 - mn);
            const float p = metal::fast::exp2(sc - mn);
            m0 = mn; l0 = l0 * al + p; o0 = fma(vv, float4(p), o0 * al);
        }
        {
            const float sc = simd_sum(dot(qv1, kv)) * scale_log2;
            const float mn = max(m1, sc);
            const float al = metal::fast::exp2(m1 - mn);
            const float p = metal::fast::exp2(sc - mn);
            m1 = mn; l1 = l1 * al + p; o1 = fma(vv, float4(p), o1 * al);
        }
        {
            const float sc = simd_sum(dot(qv2, kv)) * scale_log2;
            const float mn = max(m2, sc);
            const float al = metal::fast::exp2(m2 - mn);
            const float p = metal::fast::exp2(sc - mn);
            m2 = mn; l2 = l2 * al + p; o2 = fma(vv, float4(p), o2 * al);
        }
        {
            const float sc = simd_sum(dot(qv3, kv)) * scale_log2;
            const float mn = max(m3, sc);
            const float al = metal::fast::exp2(m3 - mn);
            const float p = metal::fast::exp2(sc - mn);
            m3 = mn; l3 = l3 * al + p; o3 = fma(vv, float4(p), o3 * al);
        }
    }

    threadgroup float sh_m[4];
    threadgroup float sh_l[4];
    threadgroup float4 sh_o[4 * 32];
    const float ms[4] = { m0, m1, m2, m3 };
    const float ls[4] = { l0, l1, l2, l3 };
    const float4 os[4] = { o0, o1, o2, o3 };
    #pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        if (qi > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            sh_m[sg] = ms[qi];
            sh_l[sg] = ls[qi];
        }
        sh_o[sg * 32u + lane] = os[qi];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float m_max = -1e38f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (sh_l[s] > 0.0f && sh_m[s] > m_max) m_max = sh_m[s];
            }
            float l_tot = 0.0f;
            float4 o_tot = float4(0.0f);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (sh_l[s] > 0.0f) {
                    const float w = metal::fast::exp2(sh_m[s] - m_max);
                    l_tot += sh_l[s] * w;
                    o_tot += sh_o[(uint)s * 32u + lane] * w;
                }
            }
            const size_t part_slot = ((size_t)t_idx * (size_t)n_heads + (size_t)(h0 + qi)) * 8u + (size_t)sp;
            if (lane == 0u) {
                part_ml[part_slot] = (l_tot > 0.0f) ? float2(m_max * 0.6931471805599453f, l_tot) : float2(-1e38f, 0.0f);
            }
            ((device float4 *)(part_o + part_slot * 128u))[lane] = o_tot;
        }
    }
}

kernel void muse_sdpa_split_tree_bf16_hd128(
    device const float *q_buf    [[buffer(0)]],
    device const bfloat *k_cache [[buffer(1)]],
    device const bfloat *v_cache [[buffer(2)]],
    device float *part_o         [[buffer(3)]],
    device float2 *part_ml       [[buffer(4)]],
    constant int &n_heads        [[buffer(5)]],
    constant int &n_kv_heads     [[buffer(6)]],
    constant int &kv_cap         [[buffer(7)]],
    constant int &start_pos      [[buffer(8)]],
    constant float &attn_scale   [[buffer(9)]],
    constant MuseTreeMeta &tree  [[buffer(10)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]])
{
    const int h0 = int(tgid.x) * 4;
    const int t_idx = int(tgid.y);
    const int sp = int(tgid.z);
    if (h0 >= n_heads || sp >= 8) return;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;

    const bool use_tree = ((tree.enabled & 1u) != 0u);
    const int kv_end = use_tree ? (start_pos + int(tree.n_sub)) : (start_pos + t_idx + 1);
    const uint row_mask = use_tree ? tree.mask[t_idx] : 0u;
    const int chunk = (kv_end + 7) >> 3;
    const int s_begin = sp * chunk;
    const int s_end = min(kv_end, s_begin + chunk);

    const int kvh = (h0 * n_kv_heads) / n_heads;
    const size_t q_base = ((size_t)t_idx * (size_t)n_heads + (size_t)h0) * 128u;
    const float4 qv0 = ((device const float4 *)(q_buf + q_base + 0u * 128u))[lane];
    const float4 qv1 = ((device const float4 *)(q_buf + q_base + 1u * 128u))[lane];
    const float4 qv2 = ((device const float4 *)(q_buf + q_base + 2u * 128u))[lane];
    const float4 qv3 = ((device const float4 *)(q_buf + q_base + 3u * 128u))[lane];
    device const bfloat *k_base = k_cache + (size_t)kvh * (size_t)kv_cap * 128u;
    device const bfloat *v_base = v_cache + (size_t)kvh * (size_t)kv_cap * 128u;

    const float scale_log2 = attn_scale * 1.4426950408889634f;
    float m0 = -1e38f, l0 = 0.0f; float4 o0 = float4(0.0f);
    float m1 = -1e38f, l1 = 0.0f; float4 o1 = float4(0.0f);
    float m2 = -1e38f, l2 = 0.0f; float4 o2 = float4(0.0f);
    float m3 = -1e38f, l3 = 0.0f; float4 o3 = float4(0.0f);

    for (int kp = s_begin + int(sg); kp < s_end; kp += 4) {
        if (use_tree && kp >= start_pos) {
            const uint local_j = uint(kp - start_pos);
            if (((row_mask >> local_j) & 1u) == 0u) continue;
        }
        const float4 kv = float4(((device const bfloat4 *)(k_base + (size_t)kp * 128u))[lane]);
        const float4 vv = float4(((device const bfloat4 *)(v_base + (size_t)kp * 128u))[lane]);
        {
            const float sc = simd_sum(dot(qv0, kv)) * scale_log2;
            const float mn = max(m0, sc);
            const float al = metal::fast::exp2(m0 - mn);
            const float p = metal::fast::exp2(sc - mn);
            m0 = mn; l0 = l0 * al + p; o0 = fma(vv, float4(p), o0 * al);
        }
        {
            const float sc = simd_sum(dot(qv1, kv)) * scale_log2;
            const float mn = max(m1, sc);
            const float al = metal::fast::exp2(m1 - mn);
            const float p = metal::fast::exp2(sc - mn);
            m1 = mn; l1 = l1 * al + p; o1 = fma(vv, float4(p), o1 * al);
        }
        {
            const float sc = simd_sum(dot(qv2, kv)) * scale_log2;
            const float mn = max(m2, sc);
            const float al = metal::fast::exp2(m2 - mn);
            const float p = metal::fast::exp2(sc - mn);
            m2 = mn; l2 = l2 * al + p; o2 = fma(vv, float4(p), o2 * al);
        }
        {
            const float sc = simd_sum(dot(qv3, kv)) * scale_log2;
            const float mn = max(m3, sc);
            const float al = metal::fast::exp2(m3 - mn);
            const float p = metal::fast::exp2(sc - mn);
            m3 = mn; l3 = l3 * al + p; o3 = fma(vv, float4(p), o3 * al);
        }
    }

    threadgroup float sh_m[4];
    threadgroup float sh_l[4];
    threadgroup float4 sh_o[4 * 32];
    const float ms[4] = { m0, m1, m2, m3 };
    const float ls[4] = { l0, l1, l2, l3 };
    const float4 os[4] = { o0, o1, o2, o3 };
    #pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        if (qi > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            sh_m[sg] = ms[qi];
            sh_l[sg] = ls[qi];
        }
        sh_o[sg * 32u + lane] = os[qi];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float m_max = -1e38f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (sh_l[s] > 0.0f && sh_m[s] > m_max) m_max = sh_m[s];
            }
            float l_tot = 0.0f;
            float4 o_tot = float4(0.0f);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (sh_l[s] > 0.0f) {
                    const float w = metal::fast::exp2(sh_m[s] - m_max);
                    l_tot += sh_l[s] * w;
                    o_tot += sh_o[(uint)s * 32u + lane] * w;
                }
            }
            const size_t part_slot = ((size_t)t_idx * (size_t)n_heads + (size_t)(h0 + qi)) * 8u + (size_t)sp;
            if (lane == 0u) {
                part_ml[part_slot] = (l_tot > 0.0f) ? float2(m_max * 0.6931471805599453f, l_tot) : float2(-1e38f, 0.0f);
            }
            ((device float4 *)(part_o + part_slot * 128u))[lane] = o_tot;
        }
    }
}

// ---------------------------------------------------------------------------
// FlashDecoding Stage 2: Merge 8 splits + fused sigmoid attention gate,
// writing both FP32 and BF16 outputs for downstream O-projection.
// ---------------------------------------------------------------------------
kernel void muse_flash_decode_merge_gate(
    device const float *part_o   [[buffer(0)]],
    device const float2 *part_ml [[buffer(1)]],
    device const float *gate_buf [[buffer(2)]],
    device float *out_f32        [[buffer(3)]],
    device bfloat *out_bf16      [[buffer(4)]],
    constant int &n_heads        [[buffer(5)]],
    constant int &head_dim       [[buffer(6)]],
    constant int &out_f16        [[buffer(7)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    const int h = int(tgid.x);
    const int t_idx = int(tgid.y);
    if (h >= n_heads) return;

    const size_t base_slot = ((size_t)t_idx * (size_t)n_heads + (size_t)h) * 8u;
    float m_arr[8];
    float l_arr[8];
    float m_max = -1e38f;
    #pragma unroll
    for (int sp = 0; sp < 8; ++sp) {
        float2 ml = part_ml[base_slot + (size_t)sp];
        m_arr[sp] = ml.x;
        l_arr[sp] = ml.y;
        if (ml.y > 0.0f && ml.x > m_max) m_max = ml.x;
    }
    float w_arr[8];
    float l_tot = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < 8; ++sp) {
        w_arr[sp] = (l_arr[sp] > 0.0f) ? exp(m_arr[sp] - m_max) : 0.0f;
        l_tot += l_arr[sp] * w_arr[sp];
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

    const size_t out_off = ((size_t)t_idx * (size_t)n_heads + (size_t)h) * (size_t)head_dim;
    device const float *gh = gate_buf + out_off;
    device float *of = out_f32 + out_off;
    device bfloat *ob = out_bf16 + out_off;
    device half *oh = (device half *)ob;

    for (int d = int(lane); d < head_dim; d += 32) {
        float acc = 0.0f;
        #pragma unroll
        for (int sp = 0; sp < 8; ++sp) {
            if (w_arr[sp] > 0.0f) {
                acc += part_o[(base_slot + (size_t)sp) * (size_t)head_dim + (size_t)d] * w_arr[sp];
            }
        }
        const float val = (acc * inv_l) * dmlx_sigmoid(gh[d]);
        of[d] = val;
        if (out_f16 != 0) oh[d] = half(val);
        else ob[d] = bfloat(val);
    }
}

kernel void muse_swiglu(
    device const float *gate [[buffer(0)]],
    device const float *up   [[buffer(1)]],
    device float *out_f32    [[buffer(2)]],
    device bfloat *out_bf16  [[buffer(3)]],
    constant int &total      [[buffer(4)]],
    constant int &out_f16    [[buffer(5)]],
    uint gid                 [[thread_position_in_grid]])
{
    int idx = int(gid);
    if (idx >= total) return;
    float val = dmlx_silu(gate[idx]) * up[idx];
    if (out_f16 != 0) {
        ((device half *)out_bf16)[idx] = half(val);
    } else {
        out_f32[idx] = val;
        out_bf16[idx] = bfloat(val);
    }
}

kernel void muse_logit_tail(
    device float *logits     [[buffer(0)]],
    constant int &total      [[buffer(1)]],
    constant float &out_mult [[buffer(2)]],
    constant float &softcap  [[buffer(3)]],
    uint gid                 [[thread_position_in_grid]])
{
    int idx = int(gid);
    if (idx >= total) return;
    float v = logits[idx] * out_mult;
    if (softcap > 0.0f) {
        v = tanh(v / softcap) * softcap;
    }
    logits[idx] = v;
}

kernel void muse_copy_tap(
    device const float *src [[buffer(0)]],
    device float *dst       [[buffer(1)]],
    constant int &H         [[buffer(2)]],
    constant int &tap_count [[buffer(3)]],
    constant int &tap_slot  [[buffer(4)]],
    uint2 gid               [[thread_position_in_grid]])
{
    int d = int(gid.x);
    int t_idx = int(gid.y);
    if (d >= H) return;
    dst[((size_t)t_idx * (size_t)tap_count + (size_t)tap_slot) * (size_t)H + (size_t)d] =
        src[(size_t)t_idx * (size_t)H + (size_t)d];
}

kernel void muse_copy_tap_bf16(
    device const float *src [[buffer(0)]],
    device bfloat16_t *dst  [[buffer(1)]],
    constant int &H         [[buffer(2)]],
    constant int &tap_count [[buffer(3)]],
    constant int &tap_slot  [[buffer(4)]],
    constant int &row_off   [[buffer(5)]],
    uint2 gid               [[thread_position_in_grid]])
{
    int d = int(gid.x);
    int t_idx = int(gid.y);
    if (d >= H) return;
    dst[((size_t)(row_off + t_idx) * (size_t)tap_count + (size_t)tap_slot) * (size_t)H + (size_t)d] =
        bfloat16_t(src[(size_t)t_idx * (size_t)H + (size_t)d]);
}
struct MuseKvCompactParams {
    int start_pos;
    int kv_cap;
    int is_sliding;
    int head_dim;
    int acc_len;
    int path[16];
};

// Threadgroup-staged KV compaction for branched tree accept (zero ring-wrap aliasing).
kernel void muse_kv_compact_bf16(
    device bfloat *k_cache              [[buffer(0)]],
    device bfloat *v_cache              [[buffer(1)]],
    constant MuseKvCompactParams &p     [[buffer(2)]],
    uint tgid_x                         [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]])
{
    const int kvh = int(tgid_x);
    const int hd = p.head_dim;
    threadgroup bfloat sh_k[16 * 128];
    threadgroup bfloat sh_v[16 * 128];
    const size_t head_base = (size_t)kvh * (size_t)p.kv_cap * (size_t)hd;
    if (hd <= 128) {
        for (int i = 0; i < p.acc_len; ++i) {
            const int src_pos = p.start_pos + p.path[i];
            const int src_slot = p.is_sliding ? (src_pos % p.kv_cap) : src_pos;
            if (int(tid) < hd) {
                sh_k[i * 128 + int(tid)] = k_cache[head_base + (size_t)src_slot * (size_t)hd + tid];
                sh_v[i * 128 + int(tid)] = v_cache[head_base + (size_t)src_slot * (size_t)hd + tid];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < p.acc_len; ++i) {
            const int dst_pos = p.start_pos + i;
            const int dst_slot = p.is_sliding ? (dst_pos % p.kv_cap) : dst_pos;
            if (int(tid) < hd) {
                k_cache[head_base + (size_t)dst_slot * (size_t)hd + tid] = sh_k[i * 128 + int(tid)];
                v_cache[head_base + (size_t)dst_slot * (size_t)hd + tid] = sh_v[i * 128 + int(tid)];
            }
        }
    }
}

kernel void muse_kv_compact_q8_gs32(
    device uchar *k_q8                  [[buffer(0)]],
    device bfloat2 *k_sb                [[buffer(1)]],
    device uchar *v_q8                  [[buffer(2)]],
    device bfloat2 *v_sb                [[buffer(3)]],
    constant MuseKvCompactParams &p     [[buffer(4)]],
    uint tgid_x                         [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]])
{
    const int kvh = int(tgid_x);
    const int hd = p.head_dim;
    const int n_groups = hd >> 5;
    threadgroup uchar sh_k[16 * 128];
    threadgroup uchar sh_v[16 * 128];
    threadgroup bfloat2 sh_ksb[16 * 4];
    threadgroup bfloat2 sh_vsb[16 * 4];
    const size_t q8_base = (size_t)kvh * (size_t)p.kv_cap * (size_t)hd;
    const size_t sb_base = (size_t)kvh * (size_t)p.kv_cap * (size_t)n_groups;
    if (hd <= 128 && n_groups <= 4) {
        for (int i = 0; i < p.acc_len; ++i) {
            const int src_pos = p.start_pos + p.path[i];
            if (int(tid) < hd) {
                sh_k[i * 128 + int(tid)] = k_q8[q8_base + (size_t)src_pos * (size_t)hd + tid];
                sh_v[i * 128 + int(tid)] = v_q8[q8_base + (size_t)src_pos * (size_t)hd + tid];
            }
            if (int(tid) < n_groups) {
                sh_ksb[i * 4 + int(tid)] = k_sb[sb_base + (size_t)src_pos * (size_t)n_groups + tid];
                sh_vsb[i * 4 + int(tid)] = v_sb[sb_base + (size_t)src_pos * (size_t)n_groups + tid];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < p.acc_len; ++i) {
            const int dst_pos = p.start_pos + i;
            if (int(tid) < hd) {
                k_q8[q8_base + (size_t)dst_pos * (size_t)hd + tid] = sh_k[i * 128 + int(tid)];
                v_q8[q8_base + (size_t)dst_pos * (size_t)hd + tid] = sh_v[i * 128 + int(tid)];
            }
            if (int(tid) < n_groups) {
                k_sb[sb_base + (size_t)dst_pos * (size_t)n_groups + tid] = sh_ksb[i * 4 + int(tid)];
                v_sb[sb_base + (size_t)dst_pos * (size_t)n_groups + tid] = sh_vsb[i * 4 + int(tid)];
            }
        }
    }
}

struct MuseKvCompactGpuParams {
    int start_pos;
    int kv_cap;
    int is_sliding;
    int head_dim;
};

// Single-CB GPU-chained KV compaction (BF16). Early-exits when acc_meta[1] != 0 (sequential path).
kernel void muse_kv_compact_bf16_gpu(
    device bfloat *k_cache              [[buffer(0)]],
    device bfloat *v_cache              [[buffer(1)]],
    device const int *acc_path          [[buffer(2)]],
    device const uint *acc_meta         [[buffer(3)]], // [0]=acc_len, [1]=is_seq
    constant MuseKvCompactGpuParams &p  [[buffer(4)]],
    uint tgid_x                         [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]])
{
    if (acc_meta[1] != 0u) return;
    const int acc_len = min(int(acc_meta[0]), 16);
    if (acc_len <= 0) return;
    const int kvh = int(tgid_x);
    const int hd = p.head_dim;
    threadgroup bfloat sh_k[16 * 128];
    threadgroup bfloat sh_v[16 * 128];
    const size_t head_base = (size_t)kvh * (size_t)p.kv_cap * (size_t)hd;
    if (hd <= 128) {
        for (int i = 0; i < acc_len; ++i) {
            const int src_pos = p.start_pos + acc_path[i];
            const int src_slot = p.is_sliding ? (src_pos % p.kv_cap) : src_pos;
            if (int(tid) < hd) {
                sh_k[i * 128 + int(tid)] = k_cache[head_base + (size_t)src_slot * (size_t)hd + tid];
                sh_v[i * 128 + int(tid)] = v_cache[head_base + (size_t)src_slot * (size_t)hd + tid];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < acc_len; ++i) {
            const int dst_pos = p.start_pos + i;
            const int dst_slot = p.is_sliding ? (dst_pos % p.kv_cap) : dst_pos;
            if (int(tid) < hd) {
                k_cache[head_base + (size_t)dst_slot * (size_t)hd + tid] = sh_k[i * 128 + int(tid)];
                v_cache[head_base + (size_t)dst_slot * (size_t)hd + tid] = sh_v[i * 128 + int(tid)];
            }
        }
    }
}

// Single-CB GPU-chained KV compaction (Q8_GS32). Early-exits when acc_meta[1] != 0 (sequential path).
kernel void muse_kv_compact_q8_gs32_gpu(
    device uchar *k_q8                  [[buffer(0)]],
    device bfloat2 *k_sb                [[buffer(1)]],
    device uchar *v_q8                  [[buffer(2)]],
    device bfloat2 *v_sb                [[buffer(3)]],
    device const int *acc_path          [[buffer(4)]],
    device const uint *acc_meta         [[buffer(5)]], // [0]=acc_len, [1]=is_seq
    constant MuseKvCompactGpuParams &p  [[buffer(6)]],
    uint tgid_x                         [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]])
{
    if (acc_meta[1] != 0u) return;
    const int acc_len = min(int(acc_meta[0]), 16);
    if (acc_len <= 0) return;
    const int kvh = int(tgid_x);
    const int hd = p.head_dim;
    const int n_groups = hd >> 5;
    threadgroup uchar sh_k[16 * 128];
    threadgroup uchar sh_v[16 * 128];
    threadgroup bfloat2 sh_ksb[16 * 4];
    threadgroup bfloat2 sh_vsb[16 * 4];
    const size_t q8_base = (size_t)kvh * (size_t)p.kv_cap * (size_t)hd;
    const size_t sb_base = (size_t)kvh * (size_t)p.kv_cap * (size_t)n_groups;
    if (hd <= 128 && n_groups <= 4) {
        for (int i = 0; i < acc_len; ++i) {
            const int src_pos = p.start_pos + acc_path[i];
            if (int(tid) < hd) {
                sh_k[i * 128 + int(tid)] = k_q8[q8_base + (size_t)src_pos * (size_t)hd + tid];
                sh_v[i * 128 + int(tid)] = v_q8[q8_base + (size_t)src_pos * (size_t)hd + tid];
            }
            if (int(tid) < n_groups) {
                sh_ksb[i * 4 + int(tid)] = k_sb[sb_base + (size_t)src_pos * (size_t)n_groups + tid];
                sh_vsb[i * 4 + int(tid)] = v_sb[sb_base + (size_t)src_pos * (size_t)n_groups + tid];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < acc_len; ++i) {
            const int dst_pos = p.start_pos + i;
            if (int(tid) < hd) {
                k_q8[q8_base + (size_t)dst_pos * (size_t)hd + tid] = sh_k[i * 128 + int(tid)];
                v_q8[q8_base + (size_t)dst_pos * (size_t)hd + tid] = sh_v[i * 128 + int(tid)];
            }
            if (int(tid) < n_groups) {
                k_sb[sb_base + (size_t)dst_pos * (size_t)n_groups + tid] = sh_ksb[i * 4 + int(tid)];
                v_sb[sb_base + (size_t)dst_pos * (size_t)n_groups + tid] = sh_vsb[i * 4 + int(tid)];
            }
        }
    }
}
