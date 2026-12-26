// Preamble (metal_stdlib, dmlx_sigmoid, dmlx_silu, dmlx_tg_sum) is prepended
// by dmlx_compile_library() from metal_kernels_common.h.

// 1. Q4 Embedding lookup: dequantize row `token_id` of [V, 2048] Q4 (gs=64) -> h[2048] bf16.
// Grid: (1, 1, 1), TG: (256, 1, 1) -- each thread decodes 1 uint32 (8 nibbles).
kernel void omni_embed_q4(
    const device uint* w [[buffer(0)]],
    const device bfloat* scales [[buffer(1)]],
    const device bfloat* biases [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& token_id [[buffer(4)]],
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    const uint tid = tid3.x;
    const uint g = tid >> 3u;
    const uint word = w[(size_t)token_id * 256u + tid];
    const float sc = float(scales[(size_t)token_id * 32u + g]);
    const float bi = float(biases[(size_t)token_id * 32u + g]);
    const uint base = tid * 8u;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const float q = float((word >> (i * 4u)) & 0xFu);
        out[base + i] = bfloat(q * sc + bi);
    }
}

// 2. RMSNorm for H=2048: 1 TG of 256 threads (each thread handles 2 x bfloat4 = 8 elems).
kernel void omni_rmsnorm(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    const uint tid = tid3.x;
    const device bfloat4* x4 = (const device bfloat4*)x;
    const device bfloat4* w4 = (const device bfloat4*)w;
    device bfloat4* o4 = (device bfloat4*)out;
    const bfloat4 a0 = x4[tid];
    const bfloat4 a1 = x4[tid + 256u];
    float4 f0 = float4(a0);
    float4 f1 = float4(a1);
    float sum_sq = dot(f0, f0) + dot(f1, f1);
    sum_sq = simd_sum(sum_sq);
    threadgroup float shared[8];
    if ((tid & 31u) == 0u) shared[tid >> 5u] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float v = (tid < 8u) ? shared[tid] : 0.0f;
        v = simd_sum(v);
        if (tid == 0u) shared[0] = rsqrt(v / 2048.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = shared[0];
    o4[tid]        = bfloat4(float4(bfloat4(f0 * inv_rms)) * float4(w4[tid]));
    o4[tid + 256u] = bfloat4(float4(bfloat4(f1 * inv_rms)) * float4(w4[tid + 256u]));
}

// 3. General Q4 GEMV for S=1: K multiple of 512 (2048 or 4096), N multiple of 8.
// Grid: (N/8, 1, 1), TG: (128, 1, 1) (4 simdgroups x 2 output rows = 8 rows/TG).
// If add_res != 0, adds into `out` (residual connection).
kernel void omni_q4_gemv(
    const device bfloat* x [[buffer(0)]],
    const device uchar* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& add_res [[buffer(7)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint row0 = tgid.x * 8u + sg * 2u;
    if (row0 >= N) return;

    const uint num_groups = K >> 6u;
    const uint n_iters = num_groups >> 3u;
    const size_t row_bytes = (size_t)(K >> 1u);
    const uint gl = lane >> 2u;
    const uint sub = lane & 3u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint it = 0u; it < n_iters; ++it) {
        const uint g = it * 8u + gl;
        const uint k0 = g * 64u + sub * 16u;
        const bfloat4 a0 = *((const device bfloat4*)(x + k0 + 0u));
        const bfloat4 a1 = *((const device bfloat4*)(x + k0 + 4u));
        const bfloat4 a2 = *((const device bfloat4*)(x + k0 + 8u));
        const bfloat4 a3 = *((const device bfloat4*)(x + k0 + 12u));
        const float xs = (float(a0[0]) + float(a0[1]) + float(a0[2]) + float(a0[3]))
                       + (float(a1[0]) + float(a1[1]) + float(a1[2]) + float(a1[3]))
                       + (float(a2[0]) + float(a2[1]) + float(a2[2]) + float(a2[3]))
                       + (float(a3[0]) + float(a3[1]) + float(a3[2]) + float(a3[3]));
        const size_t woff = (size_t)g * 32u + (size_t)sub * 8u;

        {
            const uint2 wd = *((const device uint2*)(w + (size_t)row0 * row_bytes + woff));
            const float sc = float(scales[(size_t)row0 * num_groups + g]);
            const float bi = float(biases[(size_t)row0 * num_groups + g]);
            float d = float((wd.x >> 0) & 0xFu) * float(a0[0]) + float((wd.x >> 4) & 0xFu) * float(a0[1])
                    + float((wd.x >> 8) & 0xFu) * float(a0[2]) + float((wd.x >> 12) & 0xFu) * float(a0[3])
                    + float((wd.x >> 16) & 0xFu) * float(a1[0]) + float((wd.x >> 20) & 0xFu) * float(a1[1])
                    + float((wd.x >> 24) & 0xFu) * float(a1[2]) + float((wd.x >> 28) & 0xFu) * float(a1[3])
                    + float((wd.y >> 0) & 0xFu) * float(a2[0]) + float((wd.y >> 4) & 0xFu) * float(a2[1])
                    + float((wd.y >> 8) & 0xFu) * float(a2[2]) + float((wd.y >> 12) & 0xFu) * float(a2[3])
                    + float((wd.y >> 16) & 0xFu) * float(a3[0]) + float((wd.y >> 20) & 0xFu) * float(a3[1])
                    + float((wd.y >> 24) & 0xFu) * float(a3[2]) + float((wd.y >> 28) & 0xFu) * float(a3[3]);
            acc0 += d * sc + xs * bi;
        }
        {
            const size_t r1 = (size_t)(row0 + 1u);
            const uint2 wd = *((const device uint2*)(w + r1 * row_bytes + woff));
            const float sc = float(scales[r1 * num_groups + g]);
            const float bi = float(biases[r1 * num_groups + g]);
            float d = float((wd.x >> 0) & 0xFu) * float(a0[0]) + float((wd.x >> 4) & 0xFu) * float(a0[1])
                    + float((wd.x >> 8) & 0xFu) * float(a0[2]) + float((wd.x >> 12) & 0xFu) * float(a0[3])
                    + float((wd.x >> 16) & 0xFu) * float(a1[0]) + float((wd.x >> 20) & 0xFu) * float(a1[1])
                    + float((wd.x >> 24) & 0xFu) * float(a1[2]) + float((wd.x >> 28) & 0xFu) * float(a1[3])
                    + float((wd.y >> 0) & 0xFu) * float(a2[0]) + float((wd.y >> 4) & 0xFu) * float(a2[1])
                    + float((wd.y >> 8) & 0xFu) * float(a2[2]) + float((wd.y >> 12) & 0xFu) * float(a2[3])
                    + float((wd.y >> 16) & 0xFu) * float(a3[0]) + float((wd.y >> 20) & 0xFu) * float(a3[1])
                    + float((wd.y >> 24) & 0xFu) * float(a3[2]) + float((wd.y >> 28) & 0xFu) * float(a3[3]);
            acc1 += d * sc + xs * bi;
        }
    }
    const float s0 = simd_sum(acc0);
    const float s1 = simd_sum(acc1);
    if (lane == 0u) {
        if (add_res != 0u) {
            out[row0]      = bfloat(float(out[row0]) + s0);
            out[row0 + 1u] = bfloat(float(out[row0 + 1u]) + s1);
        } else {
            out[row0]      = bfloat(s0);
            out[row0 + 1u] = bfloat(s1);
        }
    }
}

// 4. QK-Norm + non-traditional RoPE (half-split i, i+64) + KV slab write.
// Grid: (36, 1, 1), TG: (128, 1, 1).
kernel void omni_qk_norm_rope_kvwrite(
    const device bfloat* qkv [[buffer(0)]],
    const device bfloat* q_norm [[buffer(1)]],
    const device bfloat* k_norm [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device bfloat* k_slab [[buffer(4)]],
    device bfloat* v_slab [[buffer(5)]],
    constant uint& pos [[buffer(6)]],
    constant uint& kv_cap [[buffer(7)]],
    constant float& rope_theta [[buffer(8)]],
    constant float& eps [[buffer(9)]],
    constant int& rope_pos [[buffer(10)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const bool is_q = (tgid.x < 32u);
    const uint head = is_q ? tgid.x : (tgid.x - 32u);
    const float raw = is_q ? float(qkv[head * 128u + tid]) : float(qkv[4096u + head * 128u + tid]);

    float sq = simd_sum(raw * raw);
    threadgroup float red[4];
    if ((tid & 31u) == 0u) red[tid >> 5u] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = red[0] + red[1] + red[2] + red[3];
    float inv_rms = rsqrt(tot / 128.0f + eps);
    float nw = is_q ? float(q_norm[tid]) : float(k_norm[tid]);
    float normed = float(bfloat(float(bfloat(raw * inv_rms)) * nw));

    threadgroup float buf[128];
    buf[tid] = normed;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pair_idx = tid & 63u;
    const float inv_freq = metal::precise::pow(rope_theta, -2.0f * float(pair_idx) / 128.0f);
    const float angle = float(rope_pos) * inv_freq;
    const float c = metal::precise::cos(angle);
    const float s = metal::precise::sin(angle);
    const float x0 = buf[pair_idx];
    const float x1 = buf[pair_idx + 64u];
    const float rot = (tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);

    if (is_q) {
        q_out[head * 128u + tid] = bfloat(rot);
    } else {
        const size_t kv_off = ((size_t)head * (size_t)kv_cap + (size_t)pos) * 128u + (size_t)tid;
        k_slab[kv_off] = bfloat(rot);
        v_slab[kv_off] = qkv[4608u + head * 128u + tid];
    }
}

// 5. GQA Decode Attention: 32 Q heads / 4 KV heads (group=8), head_dim=128.
// Grid: (32, 1, 1), TG: (128, 1, 1) = 4 simdgroups cooperating over kv_len.
kernel void omni_gqa_decode_attn(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* k_slab [[buffer(1)]],
    const device bfloat* v_slab [[buffer(2)]],
    device bfloat* attn_out [[buffer(3)]],
    constant uint& kv_len [[buffer(4)]],
    constant uint& kv_cap [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint qh = tgid.x;
    const uint kh = qh >> 3u;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const float scale = 0.08838834764831845f;

    const device bfloat4* q4_ptr = (const device bfloat4*)(q_in + qh * 128u);
    const float4 qv = float4(q4_ptr[lane]);

    const device bfloat4* k_head = (const device bfloat4*)(k_slab + (size_t)kh * (size_t)kv_cap * 128u);
    const device bfloat4* v_head = (const device bfloat4*)(v_slab + (size_t)kh * (size_t)kv_cap * 128u);

    float m = -1e38f;
    float l = 0.0f;
    float4 acc = float4(0.0f);

    for (uint t = sg; t < kv_len; t += 4u) {
        const size_t off = (size_t)t * 32u + lane;
        const float4 kv = float4(k_head[off]);
        const float score = simd_sum(dot(qv, kv)) * scale;
        const float m_new = max(m, score);
        const float alpha = metal::precise::exp(m - m_new);
        const float p = metal::precise::exp(score - m_new);
        l = l * alpha + p;
        acc = acc * alpha + p * float4(v_head[off]);
        m = m_new;
    }

    threadgroup float m_sg[4];
    threadgroup float l_sg[4];
    threadgroup float4 acc_sg[4][32];
    if (lane == 0u) {
        m_sg[sg] = m;
        l_sg[sg] = l;
    }
    acc_sg[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(m_sg[0], m_sg[1]), max(m_sg[2], m_sg[3]));
        float w0 = (l_sg[0] > 0.0f) ? metal::precise::exp(m_sg[0] - gm) : 0.0f;
        float w1 = (l_sg[1] > 0.0f) ? metal::precise::exp(m_sg[1] - gm) : 0.0f;
        float w2 = (l_sg[2] > 0.0f) ? metal::precise::exp(m_sg[2] - gm) : 0.0f;
        float w3 = (l_sg[3] > 0.0f) ? metal::precise::exp(m_sg[3] - gm) : 0.0f;
        float gl = l_sg[0] * w0 + l_sg[1] * w1 + l_sg[2] * w2 + l_sg[3] * w3;
        float4 gacc = acc_sg[0][lane] * w0 + acc_sg[1][lane] * w1 + acc_sg[2][lane] * w2 + acc_sg[3][lane] * w3;
        ((device bfloat4*)(attn_out + qh * 128u))[lane] = bfloat4(gacc / gl);
    }
}

// 6. Fused post_attention_layernorm (H=2048) + Q4 Router GEMV [128, 2048] + Top-8 + Softmax.
// Grid: (1, 1, 1), TG: (256, 1, 1) (8 simdgroups x 16 experts = 128 experts).
kernel void omni_rmsnorm_router_q4_topk8(
    const device bfloat* h [[buffer(0)]],
    const device bfloat* ln_w [[buffer(1)]],
    device bfloat* normed_out [[buffer(2)]],
    const device uchar* w [[buffer(3)]],
    const device bfloat* scales [[buffer(4)]],
    const device bfloat* biases [[buffer(5)]],
    device uint* top_idx [[buffer(6)]],
    device float* top_w [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    const uint tid = tid3.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;

    const device bfloat4* h4 = (const device bfloat4*)h;
    const device bfloat4* w4 = (const device bfloat4*)ln_w;
    device bfloat4* o4 = (device bfloat4*)normed_out;
    const float4 f0 = float4(h4[tid]);
    const float4 f1 = float4(h4[tid + 256u]);
    float sum_sq = simd_sum(dot(f0, f0) + dot(f1, f1));
    threadgroup float shared[8];
    if (lane == 0u) shared[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float v = (tid < 8u) ? shared[tid] : 0.0f;
        v = simd_sum(v);
        if (tid == 0u) shared[0] = rsqrt(v / 2048.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = shared[0];

    threadgroup bfloat tg_x[2048];
    threadgroup bfloat4* tgx4 = (threadgroup bfloat4*)tg_x;
    const bfloat4 n0 = bfloat4(float4(bfloat4(f0 * inv_rms)) * float4(w4[tid]));
    const bfloat4 n1 = bfloat4(float4(bfloat4(f1 * inv_rms)) * float4(w4[tid + 256u]));
    o4[tid]        = n0;
    o4[tid + 256u] = n1;
    tgx4[tid]        = n0;
    tgx4[tid + 256u] = n1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint gl = lane >> 2u;
    const uint sub = lane & 3u;
    bfloat4 xa0[4], xa1[4], xa2[4], xa3[4];
    float xsum[4];
    #pragma unroll
    for (uint it = 0u; it < 4u; ++it) {
        const uint k0 = (it * 8u + gl) * 64u + sub * 16u;
        xa0[it] = *((const threadgroup bfloat4*)(tg_x + k0 + 0u));
        xa1[it] = *((const threadgroup bfloat4*)(tg_x + k0 + 4u));
        xa2[it] = *((const threadgroup bfloat4*)(tg_x + k0 + 8u));
        xa3[it] = *((const threadgroup bfloat4*)(tg_x + k0 + 12u));
        xsum[it] = (float(xa0[it][0]) + float(xa0[it][1]) + float(xa0[it][2]) + float(xa0[it][3]))
                 + (float(xa1[it][0]) + float(xa1[it][1]) + float(xa1[it][2]) + float(xa1[it][3]))
                 + (float(xa2[it][0]) + float(xa2[it][1]) + float(xa2[it][2]) + float(xa2[it][3]))
                 + (float(xa3[it][0]) + float(xa3[it][1]) + float(xa3[it][2]) + float(xa3[it][3]));
    }

    threadgroup float tg_logits[128];
    for (uint r = sg; r < 128u; r += 8u) {
        float acc = 0.0f;
        #pragma unroll
        for (uint it = 0u; it < 4u; ++it) {
            const uint g = it * 8u + gl;
            const size_t woff = (size_t)r * 1024u + (size_t)g * 32u + (size_t)sub * 8u;
            const uint2 wd = *((const device uint2*)(w + woff));
            const float sc = float(scales[(size_t)r * 32u + g]);
            const float bi = float(biases[(size_t)r * 32u + g]);
            float d = float((wd.x >> 0) & 0xFu) * float(xa0[it][0]) + float((wd.x >> 4) & 0xFu) * float(xa0[it][1])
                    + float((wd.x >> 8) & 0xFu) * float(xa0[it][2]) + float((wd.x >> 12) & 0xFu) * float(xa0[it][3])
                    + float((wd.x >> 16) & 0xFu) * float(xa1[it][0]) + float((wd.x >> 20) & 0xFu) * float(xa1[it][1])
                    + float((wd.x >> 24) & 0xFu) * float(xa1[it][2]) + float((wd.x >> 28) & 0xFu) * float(xa1[it][3])
                    + float((wd.y >> 0) & 0xFu) * float(xa2[it][0]) + float((wd.y >> 4) & 0xFu) * float(xa2[it][1])
                    + float((wd.y >> 8) & 0xFu) * float(xa2[it][2]) + float((wd.y >> 12) & 0xFu) * float(xa2[it][3])
                    + float((wd.y >> 16) & 0xFu) * float(xa3[it][0]) + float((wd.y >> 20) & 0xFu) * float(xa3[it][1])
                    + float((wd.y >> 24) & 0xFu) * float(xa3[it][2]) + float((wd.y >> 28) & 0xFu) * float(xa3[it][3]);
            acc += d * sc + xsum[it] * bi;
        }
        float val = simd_sum(acc);
        if (lane == 0u) tg_logits[r] = float(bfloat(val));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float vals[4];
        uint idxs[4];
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uint idx = lane + i * 32u;
            vals[i] = tg_logits[idx];
            idxs[i] = idx;
        }
        float top_v[8];
        uint top_i[8];
        for (uint k = 0u; k < 8u; ++k) {
            float lmax = -1e38f;
            uint lpos = 0u;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                if (vals[i] > lmax) { lmax = vals[i]; lpos = i; }
            }
            float gmax = simd_max(lmax);
            uint cand = (lmax == gmax) ? idxs[lpos] : 0xFFFFFFFFu;
            uint winner = simd_min(cand);
            top_v[k] = gmax;
            top_i[k] = winner;
            if (idxs[lpos] == winner) vals[lpos] = -1e38f;
        }
        float e = (lane < 8u) ? metal::precise::exp(top_v[lane] - top_v[0]) : 0.0f;
        float denom = simd_sum(e);
        if (lane < 8u) {
            top_idx[lane] = top_i[lane];
            top_w[lane] = e / denom;
        }
    }
}

// 7. Fused Q4 MoE Gate+Up+SwiGLU for S=1: [128, 1536, 2048] Q4 -> moe_mid[8, 768] bf16.
// Grid: (96, 8, 1), TG: (128, 1, 1).
kernel void omni_moe_gu_swiglu_q4(
    const device bfloat* x [[buffer(0)]],
    const device uint* top_idx [[buffer(1)]],
    const device uchar* w_gu [[buffer(2)]],
    const device bfloat* sc_gu [[buffer(3)]],
    const device bfloat* bs_gu [[buffer(4)]],
    device bfloat* mid [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint slot = tgid.y;
    const uint e = top_idx[slot];
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint col_base = tgid.x * 8u + sg * 2u;
    const uint gl = lane >> 2u;
    const uint sub = lane & 3u;

    float ag[2] = {0.0f, 0.0f};
    float au[2] = {0.0f, 0.0f};
    for (uint it = 0u; it < 4u; ++it) {
        const uint g = it * 8u + gl;
        const uint k0 = g * 64u + sub * 16u;
        const bfloat4 a0 = *((const device bfloat4*)(x + k0 + 0u));
        const bfloat4 a1 = *((const device bfloat4*)(x + k0 + 4u));
        const bfloat4 a2 = *((const device bfloat4*)(x + k0 + 8u));
        const bfloat4 a3 = *((const device bfloat4*)(x + k0 + 12u));
        const float xs = (float(a0[0]) + float(a0[1]) + float(a0[2]) + float(a0[3]))
                       + (float(a1[0]) + float(a1[1]) + float(a1[2]) + float(a1[3]))
                       + (float(a2[0]) + float(a2[1]) + float(a2[2]) + float(a2[3]))
                       + (float(a3[0]) + float(a3[1]) + float(a3[2]) + float(a3[3]));
        const size_t woff = (size_t)g * 32u + (size_t)sub * 8u;
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const size_t rg = (size_t)e * 1536u + (size_t)(col_base + r);
            const size_t ru = rg + 768u;
            {
                const uint2 wd = *((const device uint2*)(w_gu + rg * 1024u + woff));
                const float sc = float(sc_gu[rg * 32u + g]);
                const float bi = float(bs_gu[rg * 32u + g]);
                float d = float((wd.x >> 0) & 0xFu) * float(a0[0]) + float((wd.x >> 4) & 0xFu) * float(a0[1])
                        + float((wd.x >> 8) & 0xFu) * float(a0[2]) + float((wd.x >> 12) & 0xFu) * float(a0[3])
                        + float((wd.x >> 16) & 0xFu) * float(a1[0]) + float((wd.x >> 20) & 0xFu) * float(a1[1])
                        + float((wd.x >> 24) & 0xFu) * float(a1[2]) + float((wd.x >> 28) & 0xFu) * float(a1[3])
                        + float((wd.y >> 0) & 0xFu) * float(a2[0]) + float((wd.y >> 4) & 0xFu) * float(a2[1])
                        + float((wd.y >> 8) & 0xFu) * float(a2[2]) + float((wd.y >> 12) & 0xFu) * float(a2[3])
                        + float((wd.y >> 16) & 0xFu) * float(a3[0]) + float((wd.y >> 20) & 0xFu) * float(a3[1])
                        + float((wd.y >> 24) & 0xFu) * float(a3[2]) + float((wd.y >> 28) & 0xFu) * float(a3[3]);
                ag[r] += d * sc + xs * bi;
            }
            {
                const uint2 wd = *((const device uint2*)(w_gu + ru * 1024u + woff));
                const float sc = float(sc_gu[ru * 32u + g]);
                const float bi = float(bs_gu[ru * 32u + g]);
                float d = float((wd.x >> 0) & 0xFu) * float(a0[0]) + float((wd.x >> 4) & 0xFu) * float(a0[1])
                        + float((wd.x >> 8) & 0xFu) * float(a0[2]) + float((wd.x >> 12) & 0xFu) * float(a0[3])
                        + float((wd.x >> 16) & 0xFu) * float(a1[0]) + float((wd.x >> 20) & 0xFu) * float(a1[1])
                        + float((wd.x >> 24) & 0xFu) * float(a1[2]) + float((wd.x >> 28) & 0xFu) * float(a1[3])
                        + float((wd.y >> 0) & 0xFu) * float(a2[0]) + float((wd.y >> 4) & 0xFu) * float(a2[1])
                        + float((wd.y >> 8) & 0xFu) * float(a2[2]) + float((wd.y >> 12) & 0xFu) * float(a2[3])
                        + float((wd.y >> 16) & 0xFu) * float(a3[0]) + float((wd.y >> 20) & 0xFu) * float(a3[1])
                        + float((wd.y >> 24) & 0xFu) * float(a3[2]) + float((wd.y >> 28) & 0xFu) * float(a3[3]);
                au[r] += d * sc + xs * bi;
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const float sg_v = simd_sum(ag[r]);
        const float su_v = simd_sum(au[r]);
        if (lane == 0u) {
            const bfloat ga = bfloat(sg_v / (1.0f + metal::precise::exp(-sg_v)));
            mid[(size_t)slot * 768u + (size_t)(col_base + r)] = bfloat(float(ga) * float(bfloat(su_v)));
        }
    }
}

// 8. Fused Q4 MoE Down + Weighted Combine + Residual Add into h[2048] bf16.
// K = 768 (12 groups of 64 = 24 halves of 32 elems).
// Grid: (256, 1, 1), TG: (128, 1, 1).
kernel void omni_moe_down_combine_q4(
    const device bfloat* mid [[buffer(0)]],
    const device uint* top_idx [[buffer(1)]],
    const device float* top_w [[buffer(2)]],
    const device uchar* w_d [[buffer(3)]],
    const device bfloat* sc_d [[buffer(4)]],
    const device bfloat* bs_d [[buffer(5)]],
    device bfloat* h_io [[buffer(6)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint col0 = tgid.x * 8u + sg * 2u;
    const bool active = (lane < 24u);
    const uint g = lane >> 1u;
    const uint half_i = lane & 1u;
    const uint k0 = g * 64u + half_i * 32u;
    const size_t woff = (size_t)g * 32u + (size_t)half_i * 16u;

    float total0 = 0.0f;
    float total1 = 0.0f;
    for (uint slot = 0u; slot < 8u; ++slot) {
        const uint e = top_idx[slot];
        const float w_slot = top_w[slot];
        float p0 = 0.0f;
        float p1 = 0.0f;
        if (active) {
            const device bfloat* xr = mid + (size_t)slot * 768u + k0;
            const bfloat4 a0 = *((const device bfloat4*)(xr + 0u));
            const bfloat4 a1 = *((const device bfloat4*)(xr + 4u));
            const bfloat4 a2 = *((const device bfloat4*)(xr + 8u));
            const bfloat4 a3 = *((const device bfloat4*)(xr + 12u));
            const bfloat4 a4 = *((const device bfloat4*)(xr + 16u));
            const bfloat4 a5 = *((const device bfloat4*)(xr + 20u));
            const bfloat4 a6 = *((const device bfloat4*)(xr + 24u));
            const bfloat4 a7 = *((const device bfloat4*)(xr + 28u));
            const float xs = (float(a0[0]) + float(a0[1]) + float(a0[2]) + float(a0[3]))
                           + (float(a1[0]) + float(a1[1]) + float(a1[2]) + float(a1[3]))
                           + (float(a2[0]) + float(a2[1]) + float(a2[2]) + float(a2[3]))
                           + (float(a3[0]) + float(a3[1]) + float(a3[2]) + float(a3[3]))
                           + (float(a4[0]) + float(a4[1]) + float(a4[2]) + float(a4[3]))
                           + (float(a5[0]) + float(a5[1]) + float(a5[2]) + float(a5[3]))
                           + (float(a6[0]) + float(a6[1]) + float(a6[2]) + float(a6[3]))
                           + (float(a7[0]) + float(a7[1]) + float(a7[2]) + float(a7[3]));

            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                const size_t row = (size_t)e * 2048u + (size_t)(col0 + r);
                const uint4 wd = *((const device uint4*)(w_d + row * 384u + woff));
                const float sc = float(sc_d[row * 12u + g]);
                const float bi = float(bs_d[row * 12u + g]);
                float d = float((wd.x >> 0) & 0xFu) * float(a0[0]) + float((wd.x >> 4) & 0xFu) * float(a0[1])
                        + float((wd.x >> 8) & 0xFu) * float(a0[2]) + float((wd.x >> 12) & 0xFu) * float(a0[3])
                        + float((wd.x >> 16) & 0xFu) * float(a1[0]) + float((wd.x >> 20) & 0xFu) * float(a1[1])
                        + float((wd.x >> 24) & 0xFu) * float(a1[2]) + float((wd.x >> 28) & 0xFu) * float(a1[3])
                        + float((wd.y >> 0) & 0xFu) * float(a2[0]) + float((wd.y >> 4) & 0xFu) * float(a2[1])
                        + float((wd.y >> 8) & 0xFu) * float(a2[2]) + float((wd.y >> 12) & 0xFu) * float(a2[3])
                        + float((wd.y >> 16) & 0xFu) * float(a3[0]) + float((wd.y >> 20) & 0xFu) * float(a3[1])
                        + float((wd.y >> 24) & 0xFu) * float(a3[2]) + float((wd.y >> 28) & 0xFu) * float(a3[3])
                        + float((wd.z >> 0) & 0xFu) * float(a4[0]) + float((wd.z >> 4) & 0xFu) * float(a4[1])
                        + float((wd.z >> 8) & 0xFu) * float(a4[2]) + float((wd.z >> 12) & 0xFu) * float(a4[3])
                        + float((wd.z >> 16) & 0xFu) * float(a5[0]) + float((wd.z >> 20) & 0xFu) * float(a5[1])
                        + float((wd.z >> 24) & 0xFu) * float(a5[2]) + float((wd.z >> 28) & 0xFu) * float(a5[3])
                        + float((wd.w >> 0) & 0xFu) * float(a6[0]) + float((wd.w >> 4) & 0xFu) * float(a6[1])
                        + float((wd.w >> 8) & 0xFu) * float(a6[2]) + float((wd.w >> 12) & 0xFu) * float(a6[3])
                        + float((wd.w >> 16) & 0xFu) * float(a7[0]) + float((wd.w >> 20) & 0xFu) * float(a7[1])
                        + float((wd.w >> 24) & 0xFu) * float(a7[2]) + float((wd.w >> 28) & 0xFu) * float(a7[3]);
                if (r == 0u) p0 = d * sc + xs * bi;
                else         p1 = d * sc + xs * bi;
            }
        }
        const float v0 = simd_sum(p0);
        const float v1 = simd_sum(p1);
        total0 += float(bfloat(v0)) * w_slot;
        total1 += float(bfloat(v1)) * w_slot;
    }
    if (lane == 0u) {
        h_io[col0]      = bfloat(float(h_io[col0]) + float(bfloat(total0)));
        h_io[col0 + 1u] = bfloat(float(h_io[col0 + 1u]) + float(bfloat(total1)));
    }
}

// Orthogonal 128-point Walsh-Hadamard + INT8 KV Cache Compression (49.2% smaller).
// Reuses dmlx_wht128_tg, dmlx_tg_absmax128, and dmlx_kv_bf16_to_hadamard_q8_128
// from metal_kernels_common.h.

// H2. QK-Norm + RoPE + Orthogonal Hadamard Rotation + INT8 KV Write.
// Grid: (36, 1, 1), TG: (128, 1, 1).
kernel void omni_qk_norm_rope_kvwrite_q8(
    const device bfloat* qkv [[buffer(0)]],
    const device bfloat* q_norm [[buffer(1)]],
    const device bfloat* k_norm [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device char* k_q8 [[buffer(4)]],
    device half* k_sc [[buffer(5)]],
    device char* v_q8 [[buffer(6)]],
    device half* v_sc [[buffer(7)]],
    constant uint& pos [[buffer(8)]],
    constant uint& q8_cap [[buffer(9)]],
    constant float& rope_theta [[buffer(10)]],
    constant float& eps [[buffer(11)]],
    constant int& rope_pos [[buffer(12)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const bool is_q = (tgid.x < 32u);
    const uint head = is_q ? tgid.x : (tgid.x - 32u);
    const float raw = is_q ? float(qkv[head * 128u + tid]) : float(qkv[4096u + head * 128u + tid]);

    float sq = simd_sum(raw * raw);
    threadgroup float red[4];
    if ((tid & 31u) == 0u) red[tid >> 5u] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = red[0] + red[1] + red[2] + red[3];
    float inv_rms = rsqrt(tot / 128.0f + eps);
    float nw = is_q ? float(q_norm[tid]) : float(k_norm[tid]);
    float normed = float(bfloat(float(bfloat(raw * inv_rms)) * nw));

    threadgroup float buf[128];
    buf[tid] = normed;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pair_idx = tid & 63u;
    const float inv_freq = metal::precise::pow(rope_theta, -2.0f * float(pair_idx) / 128.0f);
    const float angle = float(rope_pos) * inv_freq;
    const float c = metal::precise::cos(angle);
    const float s = metal::precise::sin(angle);
    const float x0 = buf[pair_idx];
    const float x1 = buf[pair_idx + 64u];
    const float rot = (tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    buf[tid] = rot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dmlx_wht128_tg(buf, tid);

    if (is_q) {
        q_out[head * 128u + tid] = bfloat(buf[tid]);
    } else {
        const size_t kv_off = ((size_t)head * (size_t)q8_cap + (size_t)pos) * 128u + (size_t)tid;
        const size_t sc_off = (size_t)head * (size_t)q8_cap + (size_t)pos;

        const float k_scale = max(dmlx_tg_absmax128(buf[tid], red, tid) / 127.0f, 1e-6f);
        k_q8[kv_off] = char(clamp(rint(buf[tid] / k_scale), -127.0f, 127.0f));
        if (tid == 0u) k_sc[sc_off] = half(k_scale);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        buf[tid] = float(qkv[4608u + head * 128u + tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dmlx_wht128_tg(buf, tid);
        const float v_scale = max(dmlx_tg_absmax128(buf[tid], red, tid) / 127.0f, 1e-6f);
        v_q8[kv_off] = char(clamp(rint(buf[tid] / v_scale), -127.0f, 127.0f));
        if (tid == 0u) v_sc[sc_off] = half(v_scale);
    }
}

// H3. GQA Decode Attention over Hadamard+INT8 KV slabs + single inverse WHT on output.
// Grid: (32, 1, 1), TG: (128, 1, 1).
kernel void omni_gqa_decode_attn_q8(
    const device bfloat* q_in [[buffer(0)]],
    const device char* k_q8 [[buffer(1)]],
    const device half* k_sc [[buffer(2)]],
    const device char* v_q8 [[buffer(3)]],
    const device half* v_sc [[buffer(4)]],
    device bfloat* attn_out [[buffer(5)]],
    constant uint& kv_len [[buffer(6)]],
    constant uint& q8_cap [[buffer(7)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint qh = tgid.x;
    const uint kh = qh >> 3u;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const float scale = 0.08838834764831845f;

    const device bfloat4* q4_ptr = (const device bfloat4*)(q_in + qh * 128u);
    const float4 qv = float4(q4_ptr[lane]);

    const device char4* k_head = (const device char4*)(k_q8 + (size_t)kh * (size_t)q8_cap * 128u);
    const device char4* v_head = (const device char4*)(v_q8 + (size_t)kh * (size_t)q8_cap * 128u);
    const device half* k_sc_head = k_sc + (size_t)kh * (size_t)q8_cap;
    const device half* v_sc_head = v_sc + (size_t)kh * (size_t)q8_cap;

    float m = -1e38f;
    float l = 0.0f;
    float4 acc = float4(0.0f);

    for (uint t = sg; t < kv_len; t += 4u) {
        const size_t off = (size_t)t * 32u + lane;
        const float ks = float(k_sc_head[t]);
        const float vs = float(v_sc_head[t]);
        const float4 kv = float4(k_head[off]) * ks;
        const float score = simd_sum(dot(qv, kv)) * scale;
        const float m_new = max(m, score);
        const float alpha = metal::precise::exp(m - m_new);
        const float p = metal::precise::exp(score - m_new);
        l = l * alpha + p;
        acc = acc * alpha + (p * vs) * float4(v_head[off]);
        m = m_new;
    }

    threadgroup float m_sg[4];
    threadgroup float l_sg[4];
    threadgroup float4 acc_sg[4][32];
    if (lane == 0u) {
        m_sg[sg] = m;
        l_sg[sg] = l;
    }
    acc_sg[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float out_buf[128];
    if (sg == 0u) {
        float gm = max(max(m_sg[0], m_sg[1]), max(m_sg[2], m_sg[3]));
        float w0 = (l_sg[0] > 0.0f) ? metal::precise::exp(m_sg[0] - gm) : 0.0f;
        float w1 = (l_sg[1] > 0.0f) ? metal::precise::exp(m_sg[1] - gm) : 0.0f;
        float w2 = (l_sg[2] > 0.0f) ? metal::precise::exp(m_sg[2] - gm) : 0.0f;
        float w3 = (l_sg[3] > 0.0f) ? metal::precise::exp(m_sg[3] - gm) : 0.0f;
        float gl = l_sg[0] * w0 + l_sg[1] * w1 + l_sg[2] * w2 + l_sg[3] * w3;
        float4 gacc = (acc_sg[0][lane] * w0 + acc_sg[1][lane] * w1 + acc_sg[2][lane] * w2 + acc_sg[3][lane] * w3) / gl;
        out_buf[lane * 4u + 0u] = gacc.x;
        out_buf[lane * 4u + 1u] = gacc.y;
        out_buf[lane * 4u + 2u] = gacc.z;
        out_buf[lane * 4u + 3u] = gacc.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    dmlx_wht128_tg(out_buf, tid);
    attn_out[qh * 128u + tid] = bfloat(out_buf[tid]);
}

// ---------------------------------------------------------------------------
// Concurrent Batched Decode Kernels (B in 1..8, weight-sharing Q4 GEMV)
// Enables full single-CB Native Metal continuous batching for BatchKVCache.
// ---------------------------------------------------------------------------

// B1. Batched Q4 Embedding lookup: Grid (1, B, 1), TG (256, 1, 1).
kernel void omni_embed_q4_batch(
    const device uint* w [[buffer(0)]],
    const device bfloat* scales [[buffer(1)]],
    const device bfloat* biases [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    const device uint* token_ids [[buffer(4)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint b = tgid.y;
    const uint token_id = token_ids[b];
    const uint g = tid >> 3u;
    const uint word = w[(size_t)token_id * 256u + tid];
    const float sc = float(scales[(size_t)token_id * 32u + g]);
    const float bi = float(biases[(size_t)token_id * 32u + g]);
    const size_t base = (size_t)b * 2048u + (size_t)tid * 8u;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const float q = float((word >> (i * 4u)) & 0xFu);
        out[base + i] = bfloat(q * sc + bi);
    }
}

// B2. Batched RMSNorm (H=2048): Grid (1, B, 1), TG (256, 1, 1).
kernel void omni_rmsnorm_batch(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint b = tgid.y;
    const device bfloat4* x4 = (const device bfloat4*)(x + (size_t)b * 2048u);
    const device bfloat4* w4 = (const device bfloat4*)w;
    device bfloat4* o4 = (device bfloat4*)(out + (size_t)b * 2048u);
    const float4 f0 = float4(x4[tid]);
    const float4 f1 = float4(x4[tid + 256u]);
    float sum_sq = simd_sum(dot(f0, f0) + dot(f1, f1));
    threadgroup float shared[8];
    if ((tid & 31u) == 0u) shared[tid >> 5u] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float v = (tid < 8u) ? shared[tid] : 0.0f;
        v = simd_sum(v);
        if (tid == 0u) shared[0] = rsqrt(v / 2048.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = shared[0];
    o4[tid]        = bfloat4(float4(bfloat4(f0 * inv_rms)) * float4(w4[tid]));
    o4[tid + 256u] = bfloat4(float4(bfloat4(f1 * inv_rms)) * float4(w4[tid + 256u]));
}

// B3. Weight-sharing Batched Q4 GEMV (B <= 8): reads Q4 weights ONCE across all B rows!
// Grid: (N/8, 1, 1), TG: (128, 1, 1).
kernel void omni_q4_gemv_batch(
    const device bfloat* x [[buffer(0)]],
    const device uchar* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant uint* params [[buffer(5)]], // [K, N, add_res, B]
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint K = params[0];
    const uint N = params[1];
    const uint add_res = params[2];
    const uint B = params[3];
    const uint b0 = tgid.y * 8u;
    if (b0 >= B) return;
    const uint b_cnt = min(8u, B - b0);
    const uint row0 = tgid.x * 8u + sg * 2u;
    if (row0 >= N) return;

    const uint num_groups = K >> 6u;
    const uint n_iters = num_groups >> 3u;
    const size_t row_bytes = (size_t)(K >> 1u);
    const uint gl = lane >> 2u;
    const uint sub = lane & 3u;

    float acc0[8] = {0,0,0,0,0,0,0,0};
    float acc1[8] = {0,0,0,0,0,0,0,0};

    for (uint it = 0u; it < n_iters; ++it) {
        const uint g = it * 8u + gl;
        const uint k0 = g * 64u + sub * 16u;
        const size_t woff = (size_t)g * 32u + (size_t)sub * 8u;

        // Load Q4 weights ONCE for both rows and reuse across all B sequences.
        const uint2 wd0 = *((const device uint2*)(w + (size_t)row0 * row_bytes + woff));
        const float sc0 = float(scales[(size_t)row0 * num_groups + g]);
        const float bi0 = float(biases[(size_t)row0 * num_groups + g]);

        const size_t r1 = (size_t)(row0 + 1u);
        const uint2 wd1 = *((const device uint2*)(w + r1 * row_bytes + woff));
        const float sc1 = float(scales[r1 * num_groups + g]);
        const float bi1 = float(biases[r1 * num_groups + g]);

        for (uint b = 0u; b < b_cnt; ++b) {
            const device bfloat* xb = x + (size_t)(b0 + b) * K + k0;
            const bfloat4 a0 = *((const device bfloat4*)(xb + 0u));
            const bfloat4 a1 = *((const device bfloat4*)(xb + 4u));
            const bfloat4 a2 = *((const device bfloat4*)(xb + 8u));
            const bfloat4 a3 = *((const device bfloat4*)(xb + 12u));
            const float xs = (float(a0[0]) + float(a0[1]) + float(a0[2]) + float(a0[3]))
                           + (float(a1[0]) + float(a1[1]) + float(a1[2]) + float(a1[3]))
                           + (float(a2[0]) + float(a2[1]) + float(a2[2]) + float(a2[3]))
                           + (float(a3[0]) + float(a3[1]) + float(a3[2]) + float(a3[3]));
            const float d0 = float((wd0.x >> 0) & 0xFu) * float(a0[0]) + float((wd0.x >> 4) & 0xFu) * float(a0[1])
                           + float((wd0.x >> 8) & 0xFu) * float(a0[2]) + float((wd0.x >> 12) & 0xFu) * float(a0[3])
                           + float((wd0.x >> 16) & 0xFu) * float(a1[0]) + float((wd0.x >> 20) & 0xFu) * float(a1[1])
                           + float((wd0.x >> 24) & 0xFu) * float(a1[2]) + float((wd0.x >> 28) & 0xFu) * float(a1[3])
                           + float((wd0.y >> 0) & 0xFu) * float(a2[0]) + float((wd0.y >> 4) & 0xFu) * float(a2[1])
                           + float((wd0.y >> 8) & 0xFu) * float(a2[2]) + float((wd0.y >> 12) & 0xFu) * float(a2[3])
                           + float((wd0.y >> 16) & 0xFu) * float(a3[0]) + float((wd0.y >> 20) & 0xFu) * float(a3[1])
                           + float((wd0.y >> 24) & 0xFu) * float(a3[2]) + float((wd0.y >> 28) & 0xFu) * float(a3[3]);
            const float d1 = float((wd1.x >> 0) & 0xFu) * float(a0[0]) + float((wd1.x >> 4) & 0xFu) * float(a0[1])
                           + float((wd1.x >> 8) & 0xFu) * float(a0[2]) + float((wd1.x >> 12) & 0xFu) * float(a0[3])
                           + float((wd1.x >> 16) & 0xFu) * float(a1[0]) + float((wd1.x >> 20) & 0xFu) * float(a1[1])
                           + float((wd1.x >> 24) & 0xFu) * float(a1[2]) + float((wd1.x >> 28) & 0xFu) * float(a1[3])
                           + float((wd1.y >> 0) & 0xFu) * float(a2[0]) + float((wd1.y >> 4) & 0xFu) * float(a2[1])
                           + float((wd1.y >> 8) & 0xFu) * float(a2[2]) + float((wd1.y >> 12) & 0xFu) * float(a2[3])
                           + float((wd1.y >> 16) & 0xFu) * float(a3[0]) + float((wd1.y >> 20) & 0xFu) * float(a3[1])
                           + float((wd1.y >> 24) & 0xFu) * float(a3[2]) + float((wd1.y >> 28) & 0xFu) * float(a3[3]);
            acc0[b] += d0 * sc0 + xs * bi0;
            acc1[b] += d1 * sc1 + xs * bi1;
        }
    }
    for (uint b = 0u; b < b_cnt; ++b) {
        const float s0 = simd_sum(acc0[b]);
        const float s1 = simd_sum(acc1[b]);
        if (lane == 0u) {
            device bfloat* ob = out + (size_t)(b0 + b) * N;
            if (add_res != 0u) {
                ob[row0]      = bfloat(float(ob[row0]) + s0);
                ob[row0 + 1u] = bfloat(float(ob[row0 + 1u]) + s1);
            } else {
                ob[row0]      = bfloat(s0);
                ob[row0 + 1u] = bfloat(s1);
            }
        }
    }
}

// B4. Batched QK-Norm + RoPE + BatchKVCache [B, 4, kv_cap, 128] write.
// Grid: (36, B, 1), TG: (128, 1, 1).
kernel void omni_qk_norm_rope_kvwrite_batch(
    const device bfloat* qkv [[buffer(0)]],
    const device bfloat* q_norm [[buffer(1)]],
    const device bfloat* k_norm [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device bfloat* k_slab [[buffer(4)]],
    device bfloat* v_slab [[buffer(5)]],
    const device int* positions [[buffer(6)]],
    const device int* rope_positions [[buffer(7)]],
    constant uint& kv_cap [[buffer(8)]],
    constant float& rope_theta [[buffer(9)]],
    constant float& eps [[buffer(10)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint b = tgid.y;
    const bool is_q = (tgid.x < 32u);
    const uint head = is_q ? tgid.x : (tgid.x - 32u);
    const device bfloat* qkv_b = qkv + (size_t)b * 5120u;
    const float raw = is_q ? float(qkv_b[head * 128u + tid]) : float(qkv_b[4096u + head * 128u + tid]);

    float sq = simd_sum(raw * raw);
    threadgroup float red[4];
    if ((tid & 31u) == 0u) red[tid >> 5u] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = red[0] + red[1] + red[2] + red[3];
    float inv_rms = rsqrt(tot / 128.0f + eps);
    float nw = is_q ? float(q_norm[tid]) : float(k_norm[tid]);
    float normed = float(bfloat(float(bfloat(raw * inv_rms)) * nw));

    threadgroup float buf[128];
    buf[tid] = normed;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pair_idx = tid & 63u;
    const float inv_freq = metal::precise::pow(rope_theta, -2.0f * float(pair_idx) / 128.0f);
    const float angle = float(rope_positions[b]) * inv_freq;
    const float c = metal::precise::cos(angle);
    const float s = metal::precise::sin(angle);
    const float x0 = buf[pair_idx];
    const float x1 = buf[pair_idx + 64u];
    const float rot = (tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);

    if (is_q) {
        q_out[(size_t)b * 4096u + head * 128u + tid] = bfloat(rot);
    } else {
        const uint pos = (uint)positions[b];
        const size_t kv_off = (((size_t)b * 4u + (size_t)head) * (size_t)kv_cap + (size_t)pos) * 128u + (size_t)tid;
        k_slab[kv_off] = bfloat(rot);
        v_slab[kv_off] = qkv_b[4608u + head * 128u + tid];
    }
}

// B5. Batched GQA Decode Attention over BatchKVCache [B, 4, kv_cap, 128].
// Respects per-sequence left-padding `kv_starts[b]` up to `write_positions[b] + 1`.
// Grid: (32, B, 1), TG: (128, 1, 1).
kernel void omni_gqa_decode_attn_batch(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* k_slab [[buffer(1)]],
    const device bfloat* v_slab [[buffer(2)]],
    device bfloat* attn_out [[buffer(3)]],
    const device int* write_positions [[buffer(4)]],
    const device int* kv_starts [[buffer(5)]],
    constant uint& kv_cap [[buffer(6)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint qh = tgid.x;
    const uint b = tgid.y;
    const uint kh = qh >> 3u;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint kv_start = (uint)kv_starts[b];
    const uint kv_end = (uint)(write_positions[b] + 1);
    const float scale = 0.08838834764831845f;

    const device bfloat4* q4_ptr = (const device bfloat4*)(q_in + (size_t)b * 4096u + qh * 128u);
    const float4 qv = float4(q4_ptr[lane]);

    const size_t head_base = ((size_t)b * 4u + (size_t)kh) * (size_t)kv_cap * 128u;
    const device bfloat4* k_head = (const device bfloat4*)(k_slab + head_base);
    const device bfloat4* v_head = (const device bfloat4*)(v_slab + head_base);

    float m = -1e38f;
    float l = 0.0f;
    float4 acc = float4(0.0f);

    for (uint t = kv_start + sg; t < kv_end; t += 4u) {
        const size_t off = (size_t)t * 32u + lane;
        const float4 kv = float4(k_head[off]);
        const float score = simd_sum(dot(qv, kv)) * scale;
        const float m_new = max(m, score);
        const float alpha = metal::precise::exp(m - m_new);
        const float p = metal::precise::exp(score - m_new);
        l = l * alpha + p;
        acc = acc * alpha + p * float4(v_head[off]);
        m = m_new;
    }

    threadgroup float m_sg[4];
    threadgroup float l_sg[4];
    threadgroup float4 acc_sg[4][32];
    if (lane == 0u) {
        m_sg[sg] = m;
        l_sg[sg] = l;
    }
    acc_sg[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(m_sg[0], m_sg[1]), max(m_sg[2], m_sg[3]));
        float w0 = (l_sg[0] > 0.0f) ? metal::precise::exp(m_sg[0] - gm) : 0.0f;
        float w1 = (l_sg[1] > 0.0f) ? metal::precise::exp(m_sg[1] - gm) : 0.0f;
        float w2 = (l_sg[2] > 0.0f) ? metal::precise::exp(m_sg[2] - gm) : 0.0f;
        float w3 = (l_sg[3] > 0.0f) ? metal::precise::exp(m_sg[3] - gm) : 0.0f;
        float gl = l_sg[0] * w0 + l_sg[1] * w1 + l_sg[2] * w2 + l_sg[3] * w3;
        float4 gacc = acc_sg[0][lane] * w0 + acc_sg[1][lane] * w1 + acc_sg[2][lane] * w2 + acc_sg[3][lane] * w3;
        ((device bfloat4*)(attn_out + (size_t)b * 4096u + qh * 128u))[lane] = bfloat4(gacc / gl);
    }
}

// B4c. Single-sequence causal prefill (S in 1..8): QK-norm + RoPE + KV write into seq-0 [4, kv_cap, 128].
kernel void omni_qk_norm_rope_kvwrite_causal(
    const device bfloat* qkv [[buffer(0)]],
    const device bfloat* q_norm [[buffer(1)]],
    const device bfloat* k_norm [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device bfloat* k_slab [[buffer(4)]],
    device bfloat* v_slab [[buffer(5)]],
    const device int* positions [[buffer(6)]],
    const device int* rope_positions [[buffer(7)]],
    constant uint& kv_cap [[buffer(8)]],
    constant float& rope_theta [[buffer(9)]],
    constant float& eps [[buffer(10)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint b = tgid.y;
    const bool is_q = (tgid.x < 32u);
    const uint head = is_q ? tgid.x : (tgid.x - 32u);
    const device bfloat* qkv_b = qkv + (size_t)b * 5120u;
    const float raw = is_q ? float(qkv_b[head * 128u + tid]) : float(qkv_b[4096u + head * 128u + tid]);

    float sq = simd_sum(raw * raw);
    threadgroup float red[4];
    if ((tid & 31u) == 0u) red[tid >> 5u] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = red[0] + red[1] + red[2] + red[3];
    float inv_rms = rsqrt(tot / 128.0f + eps);
    float nw = is_q ? float(q_norm[tid]) : float(k_norm[tid]);
    float normed = float(bfloat(float(bfloat(raw * inv_rms)) * nw));

    threadgroup float buf[128];
    buf[tid] = normed;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pair_idx = tid & 63u;
    const float inv_freq = metal::precise::pow(rope_theta, -2.0f * float(pair_idx) / 128.0f);
    const float angle = float(rope_positions[b]) * inv_freq;
    const float c = metal::precise::cos(angle);
    const float s = metal::precise::sin(angle);
    const float x0 = buf[pair_idx];
    const float x1 = buf[pair_idx + 64u];
    const float rot = (tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);

    if (is_q) {
        q_out[(size_t)b * 4096u + head * 128u + tid] = bfloat(rot);
    } else {
        const uint pos = (uint)positions[b];
        const size_t kv_off = ((size_t)head * (size_t)kv_cap + (size_t)pos) * 128u + (size_t)tid;
        k_slab[kv_off] = bfloat(rot);
        v_slab[kv_off] = qkv_b[4608u + head * 128u + tid];
    }
}

// B5c. Single-sequence causal GQA attention (S in 1..8) over seq-0 [4, kv_cap, 128].
kernel void omni_gqa_causal_attn(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* k_slab [[buffer(1)]],
    const device bfloat* v_slab [[buffer(2)]],
    device bfloat* attn_out [[buffer(3)]],
    const device int* write_positions [[buffer(4)]],
    constant uint& kv_cap [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint qh = tgid.x;
    const uint b = tgid.y;
    const uint kh = qh >> 3u;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint kv_end = (uint)(write_positions[b] + 1);
    const float scale = 0.08838834764831845f;

    const device bfloat4* q4_ptr = (const device bfloat4*)(q_in + (size_t)b * 4096u + qh * 128u);
    const float4 qv = float4(q4_ptr[lane]);

    const size_t head_base = (size_t)kh * (size_t)kv_cap * 128u;
    const device bfloat4* k_head = (const device bfloat4*)(k_slab + head_base);
    const device bfloat4* v_head = (const device bfloat4*)(v_slab + head_base);

    float m = -1e38f;
    float l = 0.0f;
    float4 acc = float4(0.0f);

    for (uint t = sg; t < kv_end; t += 4u) {
        const size_t off = (size_t)t * 32u + lane;
        const float4 kv = float4(k_head[off]);
        const float score = simd_sum(dot(qv, kv)) * scale;
        const float m_new = max(m, score);
        const float alpha = metal::precise::exp(m - m_new);
        const float p = metal::precise::exp(score - m_new);
        l = l * alpha + p;
        acc = acc * alpha + p * float4(v_head[off]);
        m = m_new;
    }

    threadgroup float m_sg[4];
    threadgroup float l_sg[4];
    threadgroup float4 acc_sg[4][32];
    if (lane == 0u) {
        m_sg[sg] = m;
        l_sg[sg] = l;
    }
    acc_sg[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(m_sg[0], m_sg[1]), max(m_sg[2], m_sg[3]));
        float w0 = (l_sg[0] > 0.0f) ? metal::precise::exp(m_sg[0] - gm) : 0.0f;
        float w1 = (l_sg[1] > 0.0f) ? metal::precise::exp(m_sg[1] - gm) : 0.0f;
        float w2 = (l_sg[2] > 0.0f) ? metal::precise::exp(m_sg[2] - gm) : 0.0f;
        float w3 = (l_sg[3] > 0.0f) ? metal::precise::exp(m_sg[3] - gm) : 0.0f;
        float gl = l_sg[0] * w0 + l_sg[1] * w1 + l_sg[2] * w2 + l_sg[3] * w3;
        float4 gacc = acc_sg[0][lane] * w0 + acc_sg[1][lane] * w1 + acc_sg[2][lane] * w2 + acc_sg[3][lane] * w3;
        ((device bfloat4*)(attn_out + (size_t)b * 4096u + qh * 128u))[lane] = bfloat4(gacc / gl);
    }
}

// B5a. Batched BF16 -> Hadamard+INT8 KV conversion for BatchKVCache [B, 4, bf16_cap, 128].
// Grid: (4, max_write_pos, B), TG: (128, 1, 1).
kernel void omni_bf16_to_q8_batch(
    const device bfloat* k_bf16 [[buffer(0)]],
    const device bfloat* v_bf16 [[buffer(1)]],
    device char* k_q8 [[buffer(2)]],
    device half* k_sc [[buffer(3)]],
    device char* v_q8 [[buffer(4)]],
    device half* v_sc [[buffer(5)]],
    const device int* write_positions [[buffer(6)]],
    const device int* kv_starts [[buffer(7)]],
    constant uint* caps [[buffer(8)]], // [bf16_cap, q8_cap]
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint kh = tgid.x;
    const uint t = tgid.y;
    const uint b = tgid.z;
    const uint kv_start = (uint)kv_starts[b];
    const uint kv_end = (uint)write_positions[b];
    if (t < kv_start || t >= kv_end) return;

    const uint bf16_cap = caps[0];
    const uint q8_cap = caps[1];
    const size_t src_off = (((size_t)b * 4u + (size_t)kh) * (size_t)bf16_cap + (size_t)t) * 128u + (size_t)tid;
    const size_t dst_off = (((size_t)b * 4u + (size_t)kh) * (size_t)q8_cap + (size_t)t) * 128u + (size_t)tid;
    const size_t sc_off  = ((size_t)b * 4u + (size_t)kh) * (size_t)q8_cap + (size_t)t;

    threadgroup float buf[128];
    threadgroup float red[4];

    buf[tid] = float(k_bf16[src_off]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dmlx_wht128_tg(buf, tid);
    const float ks = max(dmlx_tg_absmax128(buf[tid], red, tid) / 127.0f, 1e-6f);
    k_q8[dst_off] = char(clamp(rint(buf[tid] / ks), -127.0f, 127.0f));
    if (tid == 0u) k_sc[sc_off] = half(ks);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    buf[tid] = float(v_bf16[src_off]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dmlx_wht128_tg(buf, tid);
    const float vs = max(dmlx_tg_absmax128(buf[tid], red, tid) / 127.0f, 1e-6f);
    v_q8[dst_off] = char(clamp(rint(buf[tid] / vs), -127.0f, 127.0f));
    if (tid == 0u) v_sc[sc_off] = half(vs);
}

// B5b. Batched QK-Norm + RoPE + WHT128 + dual BF16/Q8 KV write.
// Writes both BF16 slab (for BatchKVCache merge/filter compatibility) and Q8 slab.
// Grid: (36, B, 1), TG: (128, 1, 1).
kernel void omni_qk_norm_rope_kvwrite_batch_q8(
    const device bfloat* qkv [[buffer(0)]],
    const device bfloat* q_norm [[buffer(1)]],
    const device bfloat* k_norm [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device bfloat* k_slab [[buffer(4)]],
    device bfloat* v_slab [[buffer(5)]],
    device char* k_q8 [[buffer(6)]],
    device half* k_sc [[buffer(7)]],
    device char* v_q8 [[buffer(8)]],
    device half* v_sc [[buffer(9)]],
    const device int* positions [[buffer(10)]],
    const device int* rope_positions [[buffer(11)]],
    constant uint* caps [[buffer(12)]], // [bf16_cap, q8_cap]
    constant float& rope_theta [[buffer(13)]],
    constant float& eps [[buffer(14)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint b = tgid.y;
    const bool is_q = (tgid.x < 32u);
    const uint head = is_q ? tgid.x : (tgid.x - 32u);
    const device bfloat* qkv_b = qkv + (size_t)b * 5120u;
    const float raw = is_q ? float(qkv_b[head * 128u + tid]) : float(qkv_b[4096u + head * 128u + tid]);

    float sq = simd_sum(raw * raw);
    threadgroup float red[4];
    if ((tid & 31u) == 0u) red[tid >> 5u] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + eps);
    float nw = is_q ? float(q_norm[tid]) : float(k_norm[tid]);
    float normed = float(bfloat(float(bfloat(raw * inv_rms)) * nw));

    threadgroup float buf[128];
    buf[tid] = normed;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pair_idx = tid & 63u;
    const float inv_freq = metal::precise::pow(rope_theta, -2.0f * float(pair_idx) / 128.0f);
    const float angle = float(rope_positions[b]) * inv_freq;
    const float c = metal::precise::cos(angle);
    const float s = metal::precise::sin(angle);
    const float x0 = buf[pair_idx];
    const float x1 = buf[pair_idx + 64u];
    const float rot = (tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!is_q) {
        const uint pos = (uint)positions[b];
        const size_t bf_off = (((size_t)b * 4u + (size_t)head) * (size_t)caps[0] + (size_t)pos) * 128u + (size_t)tid;
        k_slab[bf_off] = bfloat(rot);
        v_slab[bf_off] = qkv_b[4608u + head * 128u + tid];
    }

    buf[tid] = rot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dmlx_wht128_tg(buf, tid);

    if (is_q) {
        q_out[(size_t)b * 4096u + head * 128u + tid] = bfloat(buf[tid]);
    } else {
        const uint pos = (uint)positions[b];
        const uint q8_cap = caps[1];
        const size_t q8_off = (((size_t)b * 4u + (size_t)head) * (size_t)q8_cap + (size_t)pos) * 128u + (size_t)tid;
        const size_t sc_off = ((size_t)b * 4u + (size_t)head) * (size_t)q8_cap + (size_t)pos;

        const float ks = max(dmlx_tg_absmax128(buf[tid], red, tid) / 127.0f, 1e-6f);
        k_q8[q8_off] = char(clamp(rint(buf[tid] / ks), -127.0f, 127.0f));
        if (tid == 0u) k_sc[sc_off] = half(ks);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        buf[tid] = float(qkv_b[4608u + head * 128u + tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dmlx_wht128_tg(buf, tid);
        const float vs = max(dmlx_tg_absmax128(buf[tid], red, tid) / 127.0f, 1e-6f);
        v_q8[q8_off] = char(clamp(rint(buf[tid] / vs), -127.0f, 127.0f));
        if (tid == 0u) v_sc[sc_off] = half(vs);
    }
}

// B5c. Batched GQA Decode Attention over Hadamard+INT8 KV slabs [B, 4, q8_cap, 128].
// Grid: (32, B, 1), TG: (128, 1, 1).
kernel void omni_gqa_decode_attn_batch_q8(
    const device bfloat* q_in [[buffer(0)]],
    const device char* k_q8 [[buffer(1)]],
    const device half* k_sc [[buffer(2)]],
    const device char* v_q8 [[buffer(3)]],
    const device half* v_sc [[buffer(4)]],
    device bfloat* attn_out [[buffer(5)]],
    const device int* write_positions [[buffer(6)]],
    const device int* kv_starts [[buffer(7)]],
    constant uint& q8_cap [[buffer(8)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint qh = tgid.x;
    const uint b = tgid.y;
    const uint kh = qh >> 3u;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint kv_start = (uint)kv_starts[b];
    const uint kv_end = (uint)(write_positions[b] + 1);
    const float scale = 0.08838834764831845f;

    const float4 qv = float4(((const device bfloat4*)(q_in + (size_t)b * 4096u + qh * 128u))[lane]);
    const size_t head_base = ((size_t)b * 4u + (size_t)kh) * (size_t)q8_cap;
    const device char4* k_head = (const device char4*)(k_q8 + head_base * 128u);
    const device char4* v_head = (const device char4*)(v_q8 + head_base * 128u);
    const device half* k_sc_head = k_sc + head_base;
    const device half* v_sc_head = v_sc + head_base;

    float m = -1e38f;
    float l = 0.0f;
    float4 acc = float4(0.0f);

    for (uint t = kv_start + sg; t < kv_end; t += 4u) {
        const size_t off = (size_t)t * 32u + lane;
        const float ks = float(k_sc_head[t]);
        const float vs = float(v_sc_head[t]);
        const float4 kv = float4(k_head[off]) * ks;
        const float score = simd_sum(dot(qv, kv)) * scale;
        const float m_new = max(m, score);
        const float alpha = metal::precise::exp(m - m_new);
        const float p = metal::precise::exp(score - m_new);
        l = l * alpha + p;
        acc = acc * alpha + (p * vs) * float4(v_head[off]);
        m = m_new;
    }

    threadgroup float m_sg[4], l_sg[4];
    threadgroup float4 acc_sg[4][32];
    if (lane == 0u) { m_sg[sg] = m; l_sg[sg] = l; }
    acc_sg[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float out_buf[128];
    if (sg == 0u) {
        float gm = max(max(m_sg[0], m_sg[1]), max(m_sg[2], m_sg[3]));
        float w0 = (l_sg[0] > 0.0f) ? metal::precise::exp(m_sg[0] - gm) : 0.0f;
        float w1 = (l_sg[1] > 0.0f) ? metal::precise::exp(m_sg[1] - gm) : 0.0f;
        float w2 = (l_sg[2] > 0.0f) ? metal::precise::exp(m_sg[2] - gm) : 0.0f;
        float w3 = (l_sg[3] > 0.0f) ? metal::precise::exp(m_sg[3] - gm) : 0.0f;
        float gl = l_sg[0] * w0 + l_sg[1] * w1 + l_sg[2] * w2 + l_sg[3] * w3;
        float4 gacc = (acc_sg[0][lane] * w0 + acc_sg[1][lane] * w1 + acc_sg[2][lane] * w2 + acc_sg[3][lane] * w3) / gl;
        out_buf[lane * 4u + 0u] = gacc.x;
        out_buf[lane * 4u + 1u] = gacc.y;
        out_buf[lane * 4u + 2u] = gacc.z;
        out_buf[lane * 4u + 3u] = gacc.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    dmlx_wht128_tg(out_buf, tid);
    attn_out[(size_t)b * 4096u + qh * 128u + tid] = bfloat(out_buf[tid]);
}

// B6. Batched post_attention_layernorm + Q4 Router + Top-8 + Softmax: Grid (1, B, 1), TG (256, 1, 1).
kernel void omni_rmsnorm_router_q4_topk8_batch(
    const device bfloat* h [[buffer(0)]],
    const device bfloat* ln_w [[buffer(1)]],
    device bfloat* normed_out [[buffer(2)]],
    const device uchar* w [[buffer(3)]],
    const device bfloat* scales [[buffer(4)]],
    const device bfloat* biases [[buffer(5)]],
    device uint* top_idx [[buffer(6)]],
    device float* top_w [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint b = tgid.y;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;

    const device bfloat4* h4 = (const device bfloat4*)(h + (size_t)b * 2048u);
    const device bfloat4* w4 = (const device bfloat4*)ln_w;
    device bfloat4* o4 = (device bfloat4*)(normed_out + (size_t)b * 2048u);
    const float4 f0 = float4(h4[tid]);
    const float4 f1 = float4(h4[tid + 256u]);
    float sum_sq = simd_sum(dot(f0, f0) + dot(f1, f1));
    threadgroup float shared[8];
    if (lane == 0u) shared[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float v = (tid < 8u) ? shared[tid] : 0.0f;
        v = simd_sum(v);
        if (tid == 0u) shared[0] = rsqrt(v / 2048.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = shared[0];

    threadgroup bfloat tg_x[2048];
    threadgroup bfloat4* tgx4 = (threadgroup bfloat4*)tg_x;
    const bfloat4 n0 = bfloat4(float4(bfloat4(f0 * inv_rms)) * float4(w4[tid]));
    const bfloat4 n1 = bfloat4(float4(bfloat4(f1 * inv_rms)) * float4(w4[tid + 256u]));
    o4[tid]        = n0;
    o4[tid + 256u] = n1;
    tgx4[tid]        = n0;
    tgx4[tid + 256u] = n1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint gl = lane >> 2u;
    const uint sub = lane & 3u;
    bfloat4 xa0[4], xa1[4], xa2[4], xa3[4];
    float xsum[4];
    #pragma unroll
    for (uint it = 0u; it < 4u; ++it) {
        const uint k0 = (it * 8u + gl) * 64u + sub * 16u;
        xa0[it] = *((const threadgroup bfloat4*)(tg_x + k0 + 0u));
        xa1[it] = *((const threadgroup bfloat4*)(tg_x + k0 + 4u));
        xa2[it] = *((const threadgroup bfloat4*)(tg_x + k0 + 8u));
        xa3[it] = *((const threadgroup bfloat4*)(tg_x + k0 + 12u));
        xsum[it] = (float(xa0[it][0]) + float(xa0[it][1]) + float(xa0[it][2]) + float(xa0[it][3]))
                 + (float(xa1[it][0]) + float(xa1[it][1]) + float(xa1[it][2]) + float(xa1[it][3]))
                 + (float(xa2[it][0]) + float(xa2[it][1]) + float(xa2[it][2]) + float(xa2[it][3]))
                 + (float(xa3[it][0]) + float(xa3[it][1]) + float(xa3[it][2]) + float(xa3[it][3]));
    }

    threadgroup float tg_logits[128];
    for (uint r = sg; r < 128u; r += 8u) {
        float acc = 0.0f;
        #pragma unroll
        for (uint it = 0u; it < 4u; ++it) {
            const uint g = it * 8u + gl;
            const size_t woff = (size_t)r * 1024u + (size_t)g * 32u + (size_t)sub * 8u;
            const uint2 wd = *((const device uint2*)(w + woff));
            const float sc = float(scales[(size_t)r * 32u + g]);
            const float bi = float(biases[(size_t)r * 32u + g]);
            float d = float((wd.x >> 0) & 0xFu) * float(xa0[it][0]) + float((wd.x >> 4) & 0xFu) * float(xa0[it][1])
                    + float((wd.x >> 8) & 0xFu) * float(xa0[it][2]) + float((wd.x >> 12) & 0xFu) * float(xa0[it][3])
                    + float((wd.x >> 16) & 0xFu) * float(xa1[it][0]) + float((wd.x >> 20) & 0xFu) * float(xa1[it][1])
                    + float((wd.x >> 24) & 0xFu) * float(xa1[it][2]) + float((wd.x >> 28) & 0xFu) * float(xa1[it][3])
                    + float((wd.y >> 0) & 0xFu) * float(xa2[it][0]) + float((wd.y >> 4) & 0xFu) * float(xa2[it][1])
                    + float((wd.y >> 8) & 0xFu) * float(xa2[it][2]) + float((wd.y >> 12) & 0xFu) * float(xa2[it][3])
                    + float((wd.y >> 16) & 0xFu) * float(xa3[it][0]) + float((wd.y >> 20) & 0xFu) * float(xa3[it][1])
                    + float((wd.y >> 24) & 0xFu) * float(xa3[it][2]) + float((wd.y >> 28) & 0xFu) * float(xa3[it][3]);
            acc += d * sc + xsum[it] * bi;
        }
        const float sum_r = simd_sum(acc);
        if (lane == 0u) tg_logits[r] = float(bfloat(sum_r));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float max_l = tg_logits[0];
        for (uint e = 1u; e < 128u; ++e) max_l = max(max_l, tg_logits[e]);
        float probs[128];
        float sum_p = 0.0f;
        for (uint e = 0u; e < 128u; ++e) {
            probs[e] = metal::precise::exp(tg_logits[e] - max_l);
            sum_p += probs[e];
        }
        const float inv_p = 1.0f / sum_p;
        for (uint e = 0u; e < 128u; ++e) probs[e] *= inv_p;

        float top_sum = 0.0f;
        float vals[8];
        uint idxs[8];
        for (uint k = 0u; k < 8u; ++k) {
            uint best_i = 0u;
            float best_v = -1.0f;
            for (uint e = 0u; e < 128u; ++e) {
                if (probs[e] > best_v) {
                    best_v = probs[e];
                    best_i = e;
                }
            }
            idxs[k] = best_i;
            vals[k] = best_v;
            top_sum += best_v;
            probs[best_i] = -2.0f;
        }
        const float inv_top = 1.0f / top_sum;
        for (uint k = 0u; k < 8u; ++k) {
            top_idx[b * 8u + k] = idxs[k];
            top_w[b * 8u + k] = vals[k] * inv_top;
        }
    }
}

// B7. Batched Q4 MoE Gate+Up+SwiGLU: Grid (96, 8, B), TG (128, 1, 1).
kernel void omni_moe_gu_swiglu_q4_batch(
    const device bfloat* x [[buffer(0)]],
    const device uint* top_idx [[buffer(1)]],
    const device uchar* w_gu [[buffer(2)]],
    const device bfloat* sc_gu [[buffer(3)]],
    const device bfloat* bs_gu [[buffer(4)]],
    device bfloat* mid [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint slot = tgid.y;
    const uint b = tgid.z;
    const uint e = top_idx[b * 8u + slot];
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint col_base = tgid.x * 8u + sg * 2u;
    const uint gl = lane >> 2u;
    const uint sub = lane & 3u;
    const device bfloat* xb = x + (size_t)b * 2048u;

    float ag[2] = {0.0f, 0.0f};
    float au[2] = {0.0f, 0.0f};
    for (uint it = 0u; it < 4u; ++it) {
        const uint g = it * 8u + gl;
        const uint k0 = g * 64u + sub * 16u;
        const bfloat4 a0 = *((const device bfloat4*)(xb + k0 + 0u));
        const bfloat4 a1 = *((const device bfloat4*)(xb + k0 + 4u));
        const bfloat4 a2 = *((const device bfloat4*)(xb + k0 + 8u));
        const bfloat4 a3 = *((const device bfloat4*)(xb + k0 + 12u));
        const float xs = (float(a0[0]) + float(a0[1]) + float(a0[2]) + float(a0[3]))
                       + (float(a1[0]) + float(a1[1]) + float(a1[2]) + float(a1[3]))
                       + (float(a2[0]) + float(a2[1]) + float(a2[2]) + float(a2[3]))
                       + (float(a3[0]) + float(a3[1]) + float(a3[2]) + float(a3[3]));
        const size_t woff = (size_t)g * 32u + (size_t)sub * 8u;
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const size_t rg = (size_t)e * 1536u + (size_t)(col_base + r);
            const size_t ru = rg + 768u;
            {
                const uint2 wd = *((const device uint2*)(w_gu + rg * 1024u + woff));
                const float sc = float(sc_gu[rg * 32u + g]);
                const float bi = float(bs_gu[rg * 32u + g]);
                float d = float((wd.x >> 0) & 0xFu) * float(a0[0]) + float((wd.x >> 4) & 0xFu) * float(a0[1])
                        + float((wd.x >> 8) & 0xFu) * float(a0[2]) + float((wd.x >> 12) & 0xFu) * float(a0[3])
                        + float((wd.x >> 16) & 0xFu) * float(a1[0]) + float((wd.x >> 20) & 0xFu) * float(a1[1])
                        + float((wd.x >> 24) & 0xFu) * float(a1[2]) + float((wd.x >> 28) & 0xFu) * float(a1[3])
                        + float((wd.y >> 0) & 0xFu) * float(a2[0]) + float((wd.y >> 4) & 0xFu) * float(a2[1])
                        + float((wd.y >> 8) & 0xFu) * float(a2[2]) + float((wd.y >> 12) & 0xFu) * float(a2[3])
                        + float((wd.y >> 16) & 0xFu) * float(a3[0]) + float((wd.y >> 20) & 0xFu) * float(a3[1])
                        + float((wd.y >> 24) & 0xFu) * float(a3[2]) + float((wd.y >> 28) & 0xFu) * float(a3[3]);
                ag[r] += d * sc + xs * bi;
            }
            {
                const uint2 wd = *((const device uint2*)(w_gu + ru * 1024u + woff));
                const float sc = float(sc_gu[ru * 32u + g]);
                const float bi = float(bs_gu[ru * 32u + g]);
                float d = float((wd.x >> 0) & 0xFu) * float(a0[0]) + float((wd.x >> 4) & 0xFu) * float(a0[1])
                        + float((wd.x >> 8) & 0xFu) * float(a0[2]) + float((wd.x >> 12) & 0xFu) * float(a0[3])
                        + float((wd.x >> 16) & 0xFu) * float(a1[0]) + float((wd.x >> 20) & 0xFu) * float(a1[1])
                        + float((wd.x >> 24) & 0xFu) * float(a1[2]) + float((wd.x >> 28) & 0xFu) * float(a1[3])
                        + float((wd.y >> 0) & 0xFu) * float(a2[0]) + float((wd.y >> 4) & 0xFu) * float(a2[1])
                        + float((wd.y >> 8) & 0xFu) * float(a2[2]) + float((wd.y >> 12) & 0xFu) * float(a2[3])
                        + float((wd.y >> 16) & 0xFu) * float(a3[0]) + float((wd.y >> 20) & 0xFu) * float(a3[1])
                        + float((wd.y >> 24) & 0xFu) * float(a3[2]) + float((wd.y >> 28) & 0xFu) * float(a3[3]);
                au[r] += d * sc + xs * bi;
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const float sg_v = simd_sum(ag[r]);
        const float su_v = simd_sum(au[r]);
        if (lane == 0u) {
            const bfloat ga = bfloat(sg_v / (1.0f + metal::precise::exp(-sg_v)));
            mid[((size_t)b * 8u + (size_t)slot) * 768u + (size_t)(col_base + r)] = bfloat(float(ga) * float(bfloat(su_v)));
        }
    }
}

// B8. Batched Q4 MoE Down + Weighted Combine + Residual Add: Grid (256, B, 1), TG (128, 1, 1).
kernel void omni_moe_down_combine_q4_batch(
    const device bfloat* mid [[buffer(0)]],
    const device uint* top_idx [[buffer(1)]],
    const device float* top_w [[buffer(2)]],
    const device uchar* w_d [[buffer(3)]],
    const device bfloat* sc_d [[buffer(4)]],
    const device bfloat* bs_d [[buffer(5)]],
    device bfloat* h_io [[buffer(6)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint b = tgid.y;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint col0 = tgid.x * 8u + sg * 2u;
    const bool active = (lane < 24u);
    const uint g = lane >> 1u;
    const uint half_i = lane & 1u;
    const uint k0 = g * 64u + half_i * 32u;
    const size_t woff = (size_t)g * 32u + (size_t)half_i * 16u;

    float total0 = 0.0f;
    float total1 = 0.0f;
    for (uint slot = 0u; slot < 8u; ++slot) {
        const uint e = top_idx[b * 8u + slot];
        const float w_slot = top_w[b * 8u + slot];
        float p0 = 0.0f;
        float p1 = 0.0f;
        if (active) {
            const device bfloat* xr = mid + ((size_t)b * 8u + (size_t)slot) * 768u + k0;
            const bfloat4 a0 = *((const device bfloat4*)(xr + 0u));
            const bfloat4 a1 = *((const device bfloat4*)(xr + 4u));
            const bfloat4 a2 = *((const device bfloat4*)(xr + 8u));
            const bfloat4 a3 = *((const device bfloat4*)(xr + 12u));
            const bfloat4 a4 = *((const device bfloat4*)(xr + 16u));
            const bfloat4 a5 = *((const device bfloat4*)(xr + 20u));
            const bfloat4 a6 = *((const device bfloat4*)(xr + 24u));
            const bfloat4 a7 = *((const device bfloat4*)(xr + 28u));
            const float xs = (float(a0[0]) + float(a0[1]) + float(a0[2]) + float(a0[3]))
                           + (float(a1[0]) + float(a1[1]) + float(a1[2]) + float(a1[3]))
                           + (float(a2[0]) + float(a2[1]) + float(a2[2]) + float(a2[3]))
                           + (float(a3[0]) + float(a3[1]) + float(a3[2]) + float(a3[3]))
                           + (float(a4[0]) + float(a4[1]) + float(a4[2]) + float(a4[3]))
                           + (float(a5[0]) + float(a5[1]) + float(a5[2]) + float(a5[3]))
                           + (float(a6[0]) + float(a6[1]) + float(a6[2]) + float(a6[3]))
                           + (float(a7[0]) + float(a7[1]) + float(a7[2]) + float(a7[3]));

            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                const size_t row = (size_t)e * 2048u + (size_t)(col0 + r);
                const uint4 wd = *((const device uint4*)(w_d + row * 384u + woff));
                const float sc = float(sc_d[row * 12u + g]);
                const float bi = float(bs_d[row * 12u + g]);
                float d = float((wd.x >> 0) & 0xFu) * float(a0[0]) + float((wd.x >> 4) & 0xFu) * float(a0[1])
                        + float((wd.x >> 8) & 0xFu) * float(a0[2]) + float((wd.x >> 12) & 0xFu) * float(a0[3])
                        + float((wd.x >> 16) & 0xFu) * float(a1[0]) + float((wd.x >> 20) & 0xFu) * float(a1[1])
                        + float((wd.x >> 24) & 0xFu) * float(a1[2]) + float((wd.x >> 28) & 0xFu) * float(a1[3])
                        + float((wd.y >> 0) & 0xFu) * float(a2[0]) + float((wd.y >> 4) & 0xFu) * float(a2[1])
                        + float((wd.y >> 8) & 0xFu) * float(a2[2]) + float((wd.y >> 12) & 0xFu) * float(a2[3])
                        + float((wd.y >> 16) & 0xFu) * float(a3[0]) + float((wd.y >> 20) & 0xFu) * float(a3[1])
                        + float((wd.y >> 24) & 0xFu) * float(a3[2]) + float((wd.y >> 28) & 0xFu) * float(a3[3])
                        + float((wd.z >> 0) & 0xFu) * float(a4[0]) + float((wd.z >> 4) & 0xFu) * float(a4[1])
                        + float((wd.z >> 8) & 0xFu) * float(a4[2]) + float((wd.z >> 12) & 0xFu) * float(a4[3])
                        + float((wd.z >> 16) & 0xFu) * float(a5[0]) + float((wd.z >> 20) & 0xFu) * float(a5[1])
                        + float((wd.z >> 24) & 0xFu) * float(a5[2]) + float((wd.z >> 28) & 0xFu) * float(a5[3])
                        + float((wd.w >> 0) & 0xFu) * float(a6[0]) + float((wd.w >> 4) & 0xFu) * float(a6[1])
                        + float((wd.w >> 8) & 0xFu) * float(a6[2]) + float((wd.w >> 12) & 0xFu) * float(a6[3])
                        + float((wd.w >> 16) & 0xFu) * float(a7[0]) + float((wd.w >> 20) & 0xFu) * float(a7[1])
                        + float((wd.w >> 24) & 0xFu) * float(a7[2]) + float((wd.w >> 28) & 0xFu) * float(a7[3]);
                if (r == 0u) p0 = d * sc + xs * bi;
                else         p1 = d * sc + xs * bi;
            }
        }
        const float v0 = simd_sum(p0);
        const float v1 = simd_sum(p1);
        total0 += float(bfloat(v0)) * w_slot;
        total1 += float(bfloat(v1)) * w_slot;
    }
    if (lane == 0u) {
        device bfloat* hb = h_io + (size_t)b * 2048u;
        hb[col0]      = bfloat(float(hb[col0]) + float(bfloat(total0)));
        hb[col0 + 1u] = bfloat(float(hb[col0 + 1u]) + float(bfloat(total1)));
    }
}

// ---------------------------------------------------------------------------
// Talker 20-layer Single-CB Native Metal Kernels (H=1024, 16Q/2KV, Top-6 MoE + Shared)
// Reuses omni_q4_gemv for qkv_proj [2560,1024], o_proj [1024,2048], codec_head [3072,1024].
// ---------------------------------------------------------------------------

// T1. RMSNorm for H=1024: Grid (1, 1, 1), TG (256, 1, 1) (each thread handles bfloat4).
kernel void talker_rmsnorm(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    const uint tid = tid3.x;
    const device bfloat4* x4 = (const device bfloat4*)x;
    const device bfloat4* w4 = (const device bfloat4*)w;
    device bfloat4* o4 = (device bfloat4*)out;
    const float4 f0 = float4(x4[tid]);
    float sum_sq = simd_sum(dot(f0, f0));
    threadgroup float shared[8];
    if ((tid & 31u) == 0u) shared[tid >> 5u] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float v = (tid < 8u) ? shared[tid] : 0.0f;
        v = simd_sum(v);
        if (tid == 0u) shared[0] = rsqrt(v / 1024.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = shared[0];
    o4[tid] = bfloat4(float4(bfloat4(f0 * inv_rms)) * float4(w4[tid]));
}

// T2. Talker QK-Norm + RoPE + KV slab write (16 Q heads, 2 KV heads, head_dim=128).
// Grid: (18, 1, 1), TG: (128, 1, 1).
kernel void talker_qk_norm_rope_kvwrite(
    const device bfloat* qkv [[buffer(0)]], // [2560]: Q[2048] | K[256] | V[256]
    const device bfloat* q_norm [[buffer(1)]],
    const device bfloat* k_norm [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device bfloat* k_slab [[buffer(4)]],
    device bfloat* v_slab [[buffer(5)]],
    constant uint& pos [[buffer(6)]],
    constant uint& kv_cap [[buffer(7)]],
    constant float& rope_theta [[buffer(8)]],
    constant float& eps [[buffer(9)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const bool is_q = (tgid.x < 16u);
    const uint head = is_q ? tgid.x : (tgid.x - 16u);
    const float raw = is_q ? float(qkv[head * 128u + tid]) : float(qkv[2048u + head * 128u + tid]);

    float sq = simd_sum(raw * raw);
    threadgroup float red[4];
    if ((tid & 31u) == 0u) red[tid >> 5u] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = red[0] + red[1] + red[2] + red[3];
    float inv_rms = rsqrt(tot / 128.0f + eps);
    float nw = is_q ? float(q_norm[tid]) : float(k_norm[tid]);
    float normed = float(bfloat(float(bfloat(raw * inv_rms)) * nw));

    threadgroup float buf[128];
    buf[tid] = normed;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pair_idx = tid & 63u;
    const float inv_freq = metal::precise::pow(rope_theta, -2.0f * float(pair_idx) / 128.0f);
    const float angle = float(pos) * inv_freq;
    const float c = metal::precise::cos(angle);
    const float s = metal::precise::sin(angle);
    const float x0 = buf[pair_idx];
    const float x1 = buf[pair_idx + 64u];
    const float rot = (tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);

    if (is_q) {
        q_out[head * 128u + tid] = bfloat(rot);
    } else {
        const size_t kv_off = ((size_t)head * (size_t)kv_cap + (size_t)pos) * 128u + (size_t)tid;
        k_slab[kv_off] = bfloat(rot);
        v_slab[kv_off] = qkv[2304u + head * 128u + tid];
    }
}

// T3. Talker Fused post_attention_layernorm (H=1024) + Q4 Router [128,1024] Top-6 + Shared Expert Gate [1,1024].
// Grid: (1, 1, 1), TG: (256, 1, 1).
kernel void talker_rmsnorm_router_q4_topk6(
    const device bfloat* h [[buffer(0)]],
    const device bfloat* ln_w [[buffer(1)]],
    device bfloat* normed_out [[buffer(2)]],
    const device uchar* w [[buffer(3)]],
    const device bfloat* scales [[buffer(4)]],
    const device bfloat* biases [[buffer(5)]],
    const device uchar* sh_g_w [[buffer(6)]],
    const device bfloat* sh_g_sc [[buffer(7)]],
    const device bfloat* sh_g_bi [[buffer(8)]],
    device uint* top_idx [[buffer(9)]],
    device float* top_w [[buffer(10)]],
    device float* sh_gate_out [[buffer(11)]],
    constant float& eps [[buffer(12)]],
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    const uint tid = tid3.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;

    const device bfloat4* h4 = (const device bfloat4*)h;
    const device bfloat4* w4 = (const device bfloat4*)ln_w;
    device bfloat4* o4 = (device bfloat4*)normed_out;
    const float4 f0 = float4(h4[tid]);
    float sum_sq = simd_sum(dot(f0, f0));
    threadgroup float shared[8];
    if (lane == 0u) shared[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float v = (tid < 8u) ? shared[tid] : 0.0f;
        v = simd_sum(v);
        if (tid == 0u) shared[0] = rsqrt(v / 1024.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = shared[0];

    threadgroup bfloat tg_x[1024];
    const bfloat4 n0 = bfloat4(float4(bfloat4(f0 * inv_rms)) * float4(w4[tid]));
    o4[tid] = n0;
    ((threadgroup bfloat4*)tg_x)[tid] = n0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // K=1024 -> 16 groups of 64 -> 2 iterations of 8 groups per simdgroup (lane = gl*4 + sub).
    const uint gl = lane >> 2u;
    const uint sub = lane & 3u;
    bfloat4 xa0[2], xa1[2], xa2[2], xa3[2];
    float xsum[2];
    #pragma unroll
    for (uint it = 0u; it < 2u; ++it) {
        const uint k0 = (it * 8u + gl) * 64u + sub * 16u;
        xa0[it] = *((const threadgroup bfloat4*)(tg_x + k0 + 0u));
        xa1[it] = *((const threadgroup bfloat4*)(tg_x + k0 + 4u));
        xa2[it] = *((const threadgroup bfloat4*)(tg_x + k0 + 8u));
        xa3[it] = *((const threadgroup bfloat4*)(tg_x + k0 + 12u));
        xsum[it] = (float(xa0[it][0]) + float(xa0[it][1]) + float(xa0[it][2]) + float(xa0[it][3]))
                 + (float(xa1[it][0]) + float(xa1[it][1]) + float(xa1[it][2]) + float(xa1[it][3]))
                 + (float(xa2[it][0]) + float(xa2[it][1]) + float(xa2[it][2]) + float(xa2[it][3]))
                 + (float(xa3[it][0]) + float(xa3[it][1]) + float(xa3[it][2]) + float(xa3[it][3]));
    }

    // Shared expert scalar gate (sg == 0 computes row 0 of sh_g_w [1, 1024])
    if (sg == 0u) {
        float sh_acc = 0.0f;
        #pragma unroll
        for (uint it = 0u; it < 2u; ++it) {
            const uint g = it * 8u + gl;
            const size_t woff = (size_t)g * 32u + (size_t)sub * 8u;
            const uint2 wd = *((const device uint2*)(sh_g_w + woff));
            const float sc = float(sh_g_sc[g]);
            const float bi = float(sh_g_bi[g]);
            float d = float((wd.x >> 0) & 0xFu) * float(xa0[it][0]) + float((wd.x >> 4) & 0xFu) * float(xa0[it][1])
                    + float((wd.x >> 8) & 0xFu) * float(xa0[it][2]) + float((wd.x >> 12) & 0xFu) * float(xa0[it][3])
                    + float((wd.x >> 16) & 0xFu) * float(xa1[it][0]) + float((wd.x >> 20) & 0xFu) * float(xa1[it][1])
                    + float((wd.x >> 24) & 0xFu) * float(xa1[it][2]) + float((wd.x >> 28) & 0xFu) * float(xa1[it][3])
                    + float((wd.y >> 0) & 0xFu) * float(xa2[it][0]) + float((wd.y >> 4) & 0xFu) * float(xa2[it][1])
                    + float((wd.y >> 8) & 0xFu) * float(xa2[it][2]) + float((wd.y >> 12) & 0xFu) * float(xa2[it][3])
                    + float((wd.y >> 16) & 0xFu) * float(xa3[it][0]) + float((wd.y >> 20) & 0xFu) * float(xa3[it][1])
                    + float((wd.y >> 24) & 0xFu) * float(xa3[it][2]) + float((wd.y >> 28) & 0xFu) * float(xa3[it][3]);
            sh_acc += d * sc + xsum[it] * bi;
        }
        const float sh_sum = simd_sum(sh_acc);
        if (lane == 0u) {
            const float gv = float(bfloat(sh_sum));
            sh_gate_out[0] = float(bfloat(1.0f / (1.0f + metal::precise::exp(-gv))));
        }
    }

    threadgroup float tg_logits[128];
    for (uint r = sg; r < 128u; r += 8u) {
        float acc = 0.0f;
        #pragma unroll
        for (uint it = 0u; it < 2u; ++it) {
            const uint g = it * 8u + gl;
            const size_t woff = (size_t)r * 512u + (size_t)g * 32u + (size_t)sub * 8u;
            const uint2 wd = *((const device uint2*)(w + woff));
            const float sc = float(scales[(size_t)r * 16u + g]);
            const float bi = float(biases[(size_t)r * 16u + g]);
            float d = float((wd.x >> 0) & 0xFu) * float(xa0[it][0]) + float((wd.x >> 4) & 0xFu) * float(xa0[it][1])
                    + float((wd.x >> 8) & 0xFu) * float(xa0[it][2]) + float((wd.x >> 12) & 0xFu) * float(xa0[it][3])
                    + float((wd.x >> 16) & 0xFu) * float(xa1[it][0]) + float((wd.x >> 20) & 0xFu) * float(xa1[it][1])
                    + float((wd.x >> 24) & 0xFu) * float(xa1[it][2]) + float((wd.x >> 28) & 0xFu) * float(xa1[it][3])
                    + float((wd.y >> 0) & 0xFu) * float(xa2[it][0]) + float((wd.y >> 4) & 0xFu) * float(xa2[it][1])
                    + float((wd.y >> 8) & 0xFu) * float(xa2[it][2]) + float((wd.y >> 12) & 0xFu) * float(xa2[it][3])
                    + float((wd.y >> 16) & 0xFu) * float(xa3[it][0]) + float((wd.y >> 20) & 0xFu) * float(xa3[it][1])
                    + float((wd.y >> 24) & 0xFu) * float(xa3[it][2]) + float((wd.y >> 28) & 0xFu) * float(xa3[it][3]);
            acc += d * sc + xsum[it] * bi;
        }
        const float sum_r = simd_sum(acc);
        if (lane == 0u) tg_logits[r] = float(bfloat(sum_r));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float max_l = tg_logits[0];
        for (uint e = 1u; e < 128u; ++e) max_l = max(max_l, tg_logits[e]);
        float probs[128];
        float sum_p = 0.0f;
        for (uint e = 0u; e < 128u; ++e) {
            probs[e] = metal::precise::exp(tg_logits[e] - max_l);
            sum_p += probs[e];
        }
        const float inv_p = 1.0f / sum_p;
        for (uint e = 0u; e < 128u; ++e) probs[e] *= inv_p;

        float top_sum = 0.0f;
        float vals[6];
        uint idxs[6];
        for (uint k = 0u; k < 6u; ++k) {
            uint best_i = 0u;
            float best_v = -1.0f;
            for (uint e = 0u; e < 128u; ++e) {
                if (probs[e] > best_v) {
                    best_v = probs[e];
                    best_i = e;
                }
            }
            idxs[k] = best_i;
            vals[k] = best_v;
            top_sum += best_v;
            probs[best_i] = -2.0f;
        }
        const float inv_top = 1.0f / top_sum;
        for (uint k = 0u; k < 6u; ++k) {
            top_idx[k] = idxs[k];
            top_w[k] = vals[k] * inv_top;
        }
    }
}

// T4. Talker Routed MoE Gate+Up+SwiGLU: [128, 768, 1024] Q4 -> mid[6, 384] bf16.
// Grid: (48, 6, 1), TG: (128, 1, 1).
kernel void talker_moe_gu_swiglu_q4(
    const device bfloat* x [[buffer(0)]],
    const device uint* top_idx [[buffer(1)]],
    const device uchar* w_gu [[buffer(2)]],
    const device bfloat* sc_gu [[buffer(3)]],
    const device bfloat* bs_gu [[buffer(4)]],
    device bfloat* mid [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint slot = tgid.y;
    const uint e = top_idx[slot];
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint col_base = tgid.x * 8u + sg * 2u;
    const uint gl = lane >> 2u;
    const uint sub = lane & 3u;

    float ag[2] = {0.0f, 0.0f};
    float au[2] = {0.0f, 0.0f};
    for (uint it = 0u; it < 2u; ++it) {
        const uint g = it * 8u + gl;
        const uint k0 = g * 64u + sub * 16u;
        const bfloat4 a0 = *((const device bfloat4*)(x + k0 + 0u));
        const bfloat4 a1 = *((const device bfloat4*)(x + k0 + 4u));
        const bfloat4 a2 = *((const device bfloat4*)(x + k0 + 8u));
        const bfloat4 a3 = *((const device bfloat4*)(x + k0 + 12u));
        const float xs = (float(a0[0]) + float(a0[1]) + float(a0[2]) + float(a0[3]))
                       + (float(a1[0]) + float(a1[1]) + float(a1[2]) + float(a1[3]))
                       + (float(a2[0]) + float(a2[1]) + float(a2[2]) + float(a2[3]))
                       + (float(a3[0]) + float(a3[1]) + float(a3[2]) + float(a3[3]));
        const size_t woff = (size_t)g * 32u + (size_t)sub * 8u;
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const size_t rg = (size_t)e * 768u + (size_t)(col_base + r);
            const size_t ru = rg + 384u;
            {
                const uint2 wd = *((const device uint2*)(w_gu + rg * 512u + woff));
                const float sc = float(sc_gu[rg * 16u + g]);
                const float bi = float(bs_gu[rg * 16u + g]);
                float d = float((wd.x >> 0) & 0xFu) * float(a0[0]) + float((wd.x >> 4) & 0xFu) * float(a0[1])
                        + float((wd.x >> 8) & 0xFu) * float(a0[2]) + float((wd.x >> 12) & 0xFu) * float(a0[3])
                        + float((wd.x >> 16) & 0xFu) * float(a1[0]) + float((wd.x >> 20) & 0xFu) * float(a1[1])
                        + float((wd.x >> 24) & 0xFu) * float(a1[2]) + float((wd.x >> 28) & 0xFu) * float(a1[3])
                        + float((wd.y >> 0) & 0xFu) * float(a2[0]) + float((wd.y >> 4) & 0xFu) * float(a2[1])
                        + float((wd.y >> 8) & 0xFu) * float(a2[2]) + float((wd.y >> 12) & 0xFu) * float(a2[3])
                        + float((wd.y >> 16) & 0xFu) * float(a3[0]) + float((wd.y >> 20) & 0xFu) * float(a3[1])
                        + float((wd.y >> 24) & 0xFu) * float(a3[2]) + float((wd.y >> 28) & 0xFu) * float(a3[3]);
                ag[r] += d * sc + xs * bi;
            }
            {
                const uint2 wd = *((const device uint2*)(w_gu + ru * 512u + woff));
                const float sc = float(sc_gu[ru * 16u + g]);
                const float bi = float(bs_gu[ru * 16u + g]);
                float d = float((wd.x >> 0) & 0xFu) * float(a0[0]) + float((wd.x >> 4) & 0xFu) * float(a0[1])
                        + float((wd.x >> 8) & 0xFu) * float(a0[2]) + float((wd.x >> 12) & 0xFu) * float(a0[3])
                        + float((wd.x >> 16) & 0xFu) * float(a1[0]) + float((wd.x >> 20) & 0xFu) * float(a1[1])
                        + float((wd.x >> 24) & 0xFu) * float(a1[2]) + float((wd.x >> 28) & 0xFu) * float(a1[3])
                        + float((wd.y >> 0) & 0xFu) * float(a2[0]) + float((wd.y >> 4) & 0xFu) * float(a2[1])
                        + float((wd.y >> 8) & 0xFu) * float(a2[2]) + float((wd.y >> 12) & 0xFu) * float(a2[3])
                        + float((wd.y >> 16) & 0xFu) * float(a3[0]) + float((wd.y >> 20) & 0xFu) * float(a3[1])
                        + float((wd.y >> 24) & 0xFu) * float(a3[2]) + float((wd.y >> 28) & 0xFu) * float(a3[3]);
                au[r] += d * sc + xs * bi;
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const float sg_v = simd_sum(ag[r]);
        const float su_v = simd_sum(au[r]);
        if (lane == 0u) {
            const bfloat ga = bfloat(sg_v / (1.0f + metal::precise::exp(-sg_v)));
            mid[(size_t)slot * 384u + (size_t)(col_base + r)] = bfloat(float(ga) * float(bfloat(su_v)));
        }
    }
}

// T5. Talker Shared Expert Gate+Up+SwiGLU: [1536, 1024] Q4 -> sh_mid[768] bf16.
// Grid: (96, 1, 1), TG: (128, 1, 1).
kernel void talker_shared_gu_swiglu_q4(
    const device bfloat* x [[buffer(0)]],
    const device uchar* w_gu [[buffer(1)]],
    const device bfloat* sc_gu [[buffer(2)]],
    const device bfloat* bs_gu [[buffer(3)]],
    device bfloat* sh_mid [[buffer(4)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint col_base = tgid.x * 8u + sg * 2u;
    const uint gl = lane >> 2u;
    const uint sub = lane & 3u;

    float ag[2] = {0.0f, 0.0f};
    float au[2] = {0.0f, 0.0f};
    for (uint it = 0u; it < 2u; ++it) {
        const uint g = it * 8u + gl;
        const uint k0 = g * 64u + sub * 16u;
        const bfloat4 a0 = *((const device bfloat4*)(x + k0 + 0u));
        const bfloat4 a1 = *((const device bfloat4*)(x + k0 + 4u));
        const bfloat4 a2 = *((const device bfloat4*)(x + k0 + 8u));
        const bfloat4 a3 = *((const device bfloat4*)(x + k0 + 12u));
        const float xs = (float(a0[0]) + float(a0[1]) + float(a0[2]) + float(a0[3]))
                       + (float(a1[0]) + float(a1[1]) + float(a1[2]) + float(a1[3]))
                       + (float(a2[0]) + float(a2[1]) + float(a2[2]) + float(a2[3]))
                       + (float(a3[0]) + float(a3[1]) + float(a3[2]) + float(a3[3]));
        const size_t woff = (size_t)g * 32u + (size_t)sub * 8u;
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const size_t rg = (size_t)(col_base + r);
            const size_t ru = rg + 768u;
            {
                const uint2 wd = *((const device uint2*)(w_gu + rg * 512u + woff));
                const float sc = float(sc_gu[rg * 16u + g]);
                const float bi = float(bs_gu[rg * 16u + g]);
                float d = float((wd.x >> 0) & 0xFu) * float(a0[0]) + float((wd.x >> 4) & 0xFu) * float(a0[1])
                        + float((wd.x >> 8) & 0xFu) * float(a0[2]) + float((wd.x >> 12) & 0xFu) * float(a0[3])
                        + float((wd.x >> 16) & 0xFu) * float(a1[0]) + float((wd.x >> 20) & 0xFu) * float(a1[1])
                        + float((wd.x >> 24) & 0xFu) * float(a1[2]) + float((wd.x >> 28) & 0xFu) * float(a1[3])
                        + float((wd.y >> 0) & 0xFu) * float(a2[0]) + float((wd.y >> 4) & 0xFu) * float(a2[1])
                        + float((wd.y >> 8) & 0xFu) * float(a2[2]) + float((wd.y >> 12) & 0xFu) * float(a2[3])
                        + float((wd.y >> 16) & 0xFu) * float(a3[0]) + float((wd.y >> 20) & 0xFu) * float(a3[1])
                        + float((wd.y >> 24) & 0xFu) * float(a3[2]) + float((wd.y >> 28) & 0xFu) * float(a3[3]);
                ag[r] += d * sc + xs * bi;
            }
            {
                const uint2 wd = *((const device uint2*)(w_gu + ru * 512u + woff));
                const float sc = float(sc_gu[ru * 16u + g]);
                const float bi = float(bs_gu[ru * 16u + g]);
                float d = float((wd.x >> 0) & 0xFu) * float(a0[0]) + float((wd.x >> 4) & 0xFu) * float(a0[1])
                        + float((wd.x >> 8) & 0xFu) * float(a0[2]) + float((wd.x >> 12) & 0xFu) * float(a0[3])
                        + float((wd.x >> 16) & 0xFu) * float(a1[0]) + float((wd.x >> 20) & 0xFu) * float(a1[1])
                        + float((wd.x >> 24) & 0xFu) * float(a1[2]) + float((wd.x >> 28) & 0xFu) * float(a1[3])
                        + float((wd.y >> 0) & 0xFu) * float(a2[0]) + float((wd.y >> 4) & 0xFu) * float(a2[1])
                        + float((wd.y >> 8) & 0xFu) * float(a2[2]) + float((wd.y >> 12) & 0xFu) * float(a2[3])
                        + float((wd.y >> 16) & 0xFu) * float(a3[0]) + float((wd.y >> 20) & 0xFu) * float(a3[1])
                        + float((wd.y >> 24) & 0xFu) * float(a3[2]) + float((wd.y >> 28) & 0xFu) * float(a3[3]);
                au[r] += d * sc + xs * bi;
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const float sg_v = simd_sum(ag[r]);
        const float su_v = simd_sum(au[r]);
        if (lane == 0u) {
            const bfloat ga = bfloat(sg_v / (1.0f + metal::precise::exp(-sg_v)));
            sh_mid[col_base + r] = bfloat(float(ga) * float(bfloat(su_v)));
        }
    }
}

// T6. Talker Fused Routed MoE Down (6 experts, K=384) + Gated Shared Down (K=768) + Residual Add into h[1024].
// Grid: (128, 1, 1), TG: (128, 1, 1).
kernel void talker_moe_shared_down_combine_q4(
    const device bfloat* mid [[buffer(0)]],        // [6, 384]
    const device uint* top_idx [[buffer(1)]],      // [6]
    const device float* top_w [[buffer(2)]],       // [6]
    const device uchar* w_d [[buffer(3)]],         // [128, 1024, 384/2]
    const device bfloat* sc_d [[buffer(4)]],       // [128, 1024, 6]
    const device bfloat* bs_d [[buffer(5)]],       // [128, 1024, 6]
    const device bfloat* sh_mid [[buffer(6)]],     // [768]
    const device float* sh_gate [[buffer(7)]],     // [1]
    const device uchar* sh_w_d [[buffer(8)]],      // [1024, 768/2]
    const device bfloat* sh_sc_d [[buffer(9)]],    // [1024, 12]
    const device bfloat* sh_bs_d [[buffer(10)]],   // [1024, 12]
    device bfloat* h_io [[buffer(11)]],            // [1024]
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint col0 = tgid.x * 8u + sg * 2u;

    // Part A: 6 routed experts (K=384 = 6 groups of 64 = 12 halves of 32 elems -> lanes 0..11)
    const bool act_r = (lane < 12u);
    const uint gr = lane >> 1u;
    const uint hr = lane & 1u;
    const uint k0r = gr * 64u + hr * 32u;
    const size_t woff_r = (size_t)gr * 32u + (size_t)hr * 16u;

    float total0 = 0.0f;
    float total1 = 0.0f;
    for (uint slot = 0u; slot < 6u; ++slot) {
        const uint e = top_idx[slot];
        const float w_slot = top_w[slot];
        float p0 = 0.0f, p1 = 0.0f;
        if (act_r) {
            const device bfloat* xr = mid + (size_t)slot * 384u + k0r;
            const bfloat4 a0 = *((const device bfloat4*)(xr + 0u));
            const bfloat4 a1 = *((const device bfloat4*)(xr + 4u));
            const bfloat4 a2 = *((const device bfloat4*)(xr + 8u));
            const bfloat4 a3 = *((const device bfloat4*)(xr + 12u));
            const bfloat4 a4 = *((const device bfloat4*)(xr + 16u));
            const bfloat4 a5 = *((const device bfloat4*)(xr + 20u));
            const bfloat4 a6 = *((const device bfloat4*)(xr + 24u));
            const bfloat4 a7 = *((const device bfloat4*)(xr + 28u));
            const float xs = (float(a0[0]) + float(a0[1]) + float(a0[2]) + float(a0[3]))
                           + (float(a1[0]) + float(a1[1]) + float(a1[2]) + float(a1[3]))
                           + (float(a2[0]) + float(a2[1]) + float(a2[2]) + float(a2[3]))
                           + (float(a3[0]) + float(a3[1]) + float(a3[2]) + float(a3[3]))
                           + (float(a4[0]) + float(a4[1]) + float(a4[2]) + float(a4[3]))
                           + (float(a5[0]) + float(a5[1]) + float(a5[2]) + float(a5[3]))
                           + (float(a6[0]) + float(a6[1]) + float(a6[2]) + float(a6[3]))
                           + (float(a7[0]) + float(a7[1]) + float(a7[2]) + float(a7[3]));
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                const size_t row = (size_t)e * 1024u + (size_t)(col0 + r);
                const uint4 wd = *((const device uint4*)(w_d + row * 192u + woff_r));
                const float sc = float(sc_d[row * 6u + gr]);
                const float bi = float(bs_d[row * 6u + gr]);
                float d = float((wd.x >> 0) & 0xFu) * float(a0[0]) + float((wd.x >> 4) & 0xFu) * float(a0[1])
                        + float((wd.x >> 8) & 0xFu) * float(a0[2]) + float((wd.x >> 12) & 0xFu) * float(a0[3])
                        + float((wd.x >> 16) & 0xFu) * float(a1[0]) + float((wd.x >> 20) & 0xFu) * float(a1[1])
                        + float((wd.x >> 24) & 0xFu) * float(a1[2]) + float((wd.x >> 28) & 0xFu) * float(a1[3])
                        + float((wd.y >> 0) & 0xFu) * float(a2[0]) + float((wd.y >> 4) & 0xFu) * float(a2[1])
                        + float((wd.y >> 8) & 0xFu) * float(a2[2]) + float((wd.y >> 12) & 0xFu) * float(a2[3])
                        + float((wd.y >> 16) & 0xFu) * float(a3[0]) + float((wd.y >> 20) & 0xFu) * float(a3[1])
                        + float((wd.y >> 24) & 0xFu) * float(a3[2]) + float((wd.y >> 28) & 0xFu) * float(a3[3])
                        + float((wd.z >> 0) & 0xFu) * float(a4[0]) + float((wd.z >> 4) & 0xFu) * float(a4[1])
                        + float((wd.z >> 8) & 0xFu) * float(a4[2]) + float((wd.z >> 12) & 0xFu) * float(a4[3])
                        + float((wd.z >> 16) & 0xFu) * float(a5[0]) + float((wd.z >> 20) & 0xFu) * float(a5[1])
                        + float((wd.z >> 24) & 0xFu) * float(a5[2]) + float((wd.z >> 28) & 0xFu) * float(a5[3])
                        + float((wd.w >> 0) & 0xFu) * float(a6[0]) + float((wd.w >> 4) & 0xFu) * float(a6[1])
                        + float((wd.w >> 8) & 0xFu) * float(a6[2]) + float((wd.w >> 12) & 0xFu) * float(a6[3])
                        + float((wd.w >> 16) & 0xFu) * float(a7[0]) + float((wd.w >> 20) & 0xFu) * float(a7[1])
                        + float((wd.w >> 24) & 0xFu) * float(a7[2]) + float((wd.w >> 28) & 0xFu) * float(a7[3]);
                if (r == 0u) p0 = d * sc + xs * bi;
                else         p1 = d * sc + xs * bi;
            }
        }
        total0 += float(bfloat(simd_sum(p0))) * w_slot;
        total1 += float(bfloat(simd_sum(p1))) * w_slot;
    }

    // Part B: Shared expert down (K=768 = 12 groups of 64 = 24 halves -> lanes 0..23)
    const bool act_s = (lane < 24u);
    const uint gs = lane >> 1u;
    const uint hs = lane & 1u;
    const uint k0s = gs * 64u + hs * 32u;
    const size_t woff_s = (size_t)gs * 32u + (size_t)hs * 16u;
    float sp0 = 0.0f, sp1 = 0.0f;
    if (act_s) {
        const device bfloat* xs_ptr = sh_mid + k0s;
        const bfloat4 a0 = *((const device bfloat4*)(xs_ptr + 0u));
        const bfloat4 a1 = *((const device bfloat4*)(xs_ptr + 4u));
        const bfloat4 a2 = *((const device bfloat4*)(xs_ptr + 8u));
        const bfloat4 a3 = *((const device bfloat4*)(xs_ptr + 12u));
        const bfloat4 a4 = *((const device bfloat4*)(xs_ptr + 16u));
        const bfloat4 a5 = *((const device bfloat4*)(xs_ptr + 20u));
        const bfloat4 a6 = *((const device bfloat4*)(xs_ptr + 24u));
        const bfloat4 a7 = *((const device bfloat4*)(xs_ptr + 28u));
        const float xs = (float(a0[0]) + float(a0[1]) + float(a0[2]) + float(a0[3]))
                       + (float(a1[0]) + float(a1[1]) + float(a1[2]) + float(a1[3]))
                       + (float(a2[0]) + float(a2[1]) + float(a2[2]) + float(a2[3]))
                       + (float(a3[0]) + float(a3[1]) + float(a3[2]) + float(a3[3]))
                       + (float(a4[0]) + float(a4[1]) + float(a4[2]) + float(a4[3]))
                       + (float(a5[0]) + float(a5[1]) + float(a5[2]) + float(a5[3]))
                       + (float(a6[0]) + float(a6[1]) + float(a6[2]) + float(a6[3]))
                       + (float(a7[0]) + float(a7[1]) + float(a7[2]) + float(a7[3]));
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const size_t row = (size_t)(col0 + r);
            const uint4 wd = *((const device uint4*)(sh_w_d + row * 384u + woff_s));
            const float sc = float(sh_sc_d[row * 12u + gs]);
            const float bi = float(sh_bs_d[row * 12u + gs]);
            float d = float((wd.x >> 0) & 0xFu) * float(a0[0]) + float((wd.x >> 4) & 0xFu) * float(a0[1])
                    + float((wd.x >> 8) & 0xFu) * float(a0[2]) + float((wd.x >> 12) & 0xFu) * float(a0[3])
                    + float((wd.x >> 16) & 0xFu) * float(a1[0]) + float((wd.x >> 20) & 0xFu) * float(a1[1])
                    + float((wd.x >> 24) & 0xFu) * float(a1[2]) + float((wd.x >> 28) & 0xFu) * float(a1[3])
                    + float((wd.y >> 0) & 0xFu) * float(a2[0]) + float((wd.y >> 4) & 0xFu) * float(a2[1])
                    + float((wd.y >> 8) & 0xFu) * float(a2[2]) + float((wd.y >> 12) & 0xFu) * float(a2[3])
                    + float((wd.y >> 16) & 0xFu) * float(a3[0]) + float((wd.y >> 20) & 0xFu) * float(a3[1])
                    + float((wd.y >> 24) & 0xFu) * float(a3[2]) + float((wd.y >> 28) & 0xFu) * float(a3[3])
                    + float((wd.z >> 0) & 0xFu) * float(a4[0]) + float((wd.z >> 4) & 0xFu) * float(a4[1])
                    + float((wd.z >> 8) & 0xFu) * float(a4[2]) + float((wd.z >> 12) & 0xFu) * float(a4[3])
                    + float((wd.z >> 16) & 0xFu) * float(a5[0]) + float((wd.z >> 20) & 0xFu) * float(a5[1])
                    + float((wd.z >> 24) & 0xFu) * float(a5[2]) + float((wd.z >> 28) & 0xFu) * float(a5[3])
                    + float((wd.w >> 0) & 0xFu) * float(a6[0]) + float((wd.w >> 4) & 0xFu) * float(a6[1])
                    + float((wd.w >> 8) & 0xFu) * float(a6[2]) + float((wd.w >> 12) & 0xFu) * float(a6[3])
                    + float((wd.w >> 16) & 0xFu) * float(a7[0]) + float((wd.w >> 20) & 0xFu) * float(a7[1])
                    + float((wd.w >> 24) & 0xFu) * float(a7[2]) + float((wd.w >> 28) & 0xFu) * float(a7[3]);
            if (r == 0u) sp0 = d * sc + xs * bi;
            else         sp1 = d * sc + xs * bi;
        }
    }
    const float sh_v0 = float(bfloat(simd_sum(sp0))) * sh_gate[0];
    const float sh_v1 = float(bfloat(simd_sum(sp1))) * sh_gate[0];
    if (lane == 0u) {
        h_io[col0]      = bfloat(float(h_io[col0]) + float(bfloat(total0)) + float(bfloat(sh_v0)));
        h_io[col0 + 1u] = bfloat(float(h_io[col0 + 1u]) + float(bfloat(total1)) + float(bfloat(sh_v1)));
    }
}

// ---------------------------------------------------------------------------
// CodePredictor 5-layer Dense BF16 Single-CB Native Metal Kernels
// Runs all 16 autoregressive steps (pos 0..15) + 15 argmax + residual embedding
// accumulation for ONE 16-codebook audio frame inside ONE MTLCommandBuffer!
// ---------------------------------------------------------------------------

// CP1. Dense BF16 GEMV: out[N] = W[N, K] @ x[K] (+ out if add_res != 0).
// K multiple of 128 (1024, 2048, 3072), N multiple of 8.
// Grid: (N/8, 1, 1), TG: (128, 1, 1) (4 simdgroups x 2 rows = 8 rows/TG).
kernel void cp_bf16_gemv(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint* params [[buffer(3)]], // [K, N, add_res]
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint K = params[0];
    const uint N = params[1];
    const uint add_res = params[2];
    const uint row0 = tgid.x * 8u + sg * 2u;
    if (row0 >= N) return;

    const uint k4 = K >> 2u;
    const device bfloat4* x4 = (const device bfloat4*)x;
    const device bfloat4* w0 = (const device bfloat4*)(w + (size_t)row0 * K);
    const device bfloat4* w1 = (const device bfloat4*)(w + (size_t)(row0 + 1u) * K);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        const float4 xv = float4(x4[i]);
        acc0 += dot(xv, float4(w0[i]));
        acc1 += dot(xv, float4(w1[i]));
    }
    const float s0 = simd_sum(acc0);
    const float s1 = simd_sum(acc1);
    if (lane == 0u) {
        if (add_res != 0u) {
            out[row0]      = bfloat(float(out[row0]) + s0);
            out[row0 + 1u] = bfloat(float(out[row0 + 1u]) + s1);
        } else {
            out[row0]      = bfloat(s0);
            out[row0 + 1u] = bfloat(s1);
        }
    }
}

// CP1b. Fused Q+K+V BF16 GEMV for CodePredictor (K=1024, Q=2048, K=1024, V=1024).
// Grid: (512, 1, 1), TG: (128, 1, 1). Eliminates 2 barriers per layer (160/frame).
kernel void cp_bf16_qkv_gemv(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* wq [[buffer(1)]],
    const device bfloat* wk [[buffer(2)]],
    const device bfloat* wv [[buffer(3)]],
    device bfloat* out_q [[buffer(4)]],
    device bfloat* out_k [[buffer(5)]],
    device bfloat* out_v [[buffer(6)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const device bfloat* w;
    device bfloat* out;
    uint row0;
    if (tgid.x < 256u) {
        w = wq;
        out = out_q;
        row0 = tgid.x * 8u + sg * 2u;
    } else if (tgid.x < 384u) {
        w = wk;
        out = out_k;
        row0 = (tgid.x - 256u) * 8u + sg * 2u;
    } else {
        w = wv;
        out = out_v;
        row0 = (tgid.x - 384u) * 8u + sg * 2u;
    }

    const device bfloat4* x4 = (const device bfloat4*)x;
    const device bfloat4* w0 = (const device bfloat4*)(w + (size_t)row0 * 1024u);
    const device bfloat4* w1 = (const device bfloat4*)(w + (size_t)(row0 + 1u) * 1024u);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    #pragma unroll
    for (uint i = lane; i < 256u; i += 32u) {
        const float4 xv = float4(x4[i]);
        acc0 += dot(xv, float4(w0[i]));
        acc1 += dot(xv, float4(w1[i]));
    }
    const float s0 = simd_sum(acc0);
    const float s1 = simd_sum(acc1);
    if (lane == 0u) {
        out[row0]      = bfloat(s0);
        out[row0 + 1u] = bfloat(s1);
    }
}

// CP1c. Fused Gate+Up+SwiGLU BF16 GEMV for CodePredictor (K=1024, N=3072).
// Grid: (384, 1, 1), TG: (128, 1, 1). Reads x once, eliminates 2 barriers + b_gate/b_up DRAM traffic.
kernel void cp_bf16_gate_up_swiglu(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w_gate [[buffer(1)]],
    const device bfloat* w_up [[buffer(2)]],
    device bfloat* out_mid [[buffer(3)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint row0 = tgid.x * 8u + sg * 2u;

    const device bfloat4* x4 = (const device bfloat4*)x;
    const device bfloat4* g0 = (const device bfloat4*)(w_gate + (size_t)row0 * 1024u);
    const device bfloat4* g1 = (const device bfloat4*)(w_gate + (size_t)(row0 + 1u) * 1024u);
    const device bfloat4* u0 = (const device bfloat4*)(w_up + (size_t)row0 * 1024u);
    const device bfloat4* u1 = (const device bfloat4*)(w_up + (size_t)(row0 + 1u) * 1024u);

    float ag0 = 0.0f, ag1 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f;
    #pragma unroll
    for (uint i = lane; i < 256u; i += 32u) {
        const float4 xv = float4(x4[i]);
        ag0 += dot(xv, float4(g0[i]));
        ag1 += dot(xv, float4(g1[i]));
        au0 += dot(xv, float4(u0[i]));
        au1 += dot(xv, float4(u1[i]));
    }
    const float sg0 = simd_sum(ag0);
    const float sg1 = simd_sum(ag1);
    const float su0 = simd_sum(au0);
    const float su1 = simd_sum(au1);
    if (lane == 0u) {
        const bfloat ga0 = bfloat(sg0 / (1.0f + metal::precise::exp(-sg0)));
        const bfloat ga1 = bfloat(sg1 / (1.0f + metal::precise::exp(-sg1)));
        out_mid[row0]      = bfloat(float(ga0) * float(bfloat(su0)));
        out_mid[row0 + 1u] = bfloat(float(ga1) * float(bfloat(su1)));
    }
}

// CP1d. Group-64 affine Q4 GEMV for CodePredictor with 128-bit uint4 coalesced loads.
// Halves CodePredictor DRAM traffic again: 1.23 GB -> 0.63 GB/frame (M4 Pro roof 2.3ms).
// Each lane processes 32 elements (1 half-group = 1 uint4 = 16 bytes).
// K multiple of 1024 (1024=1 iter, 2048=2 iters, 3072=3 iters), N multiple of 8.
// Grid: (N/8, 1, 1), TG: (128, 1, 1).
kernel void cp_q4_gemv(
    const device bfloat* x [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant uint* params [[buffer(5)]], // [K, N, add_res]
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint K = params[0];
    const uint N = params[1];
    const uint add_res = params[2];
    const uint row0 = tgid.x * 8u + sg * 2u;
    if (row0 >= N) return;

    const uint num_groups = K >> 6u;
    const uint row_u32 = K >> 3u;
    const uint n_iters = K >> 10u; // 1 for 1024, 2 for 2048, 3 for 3072

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint it = 0u; it < n_iters; ++it) {
        const uint hg = it * 32u + lane;
        const uint g = hg >> 1u;
        const uint h = hg & 1u;
        const uint k0 = hg * 32u;
        const size_t woff = (size_t)hg * 4u;

        const device bfloat4* x4 = (const device bfloat4*)(x + k0);
        const float4 a0 = float4(x4[0]); const float4 a1 = float4(x4[1]);
        const float4 a2 = float4(x4[2]); const float4 a3 = float4(x4[3]);
        const float4 a4 = float4(x4[4]); const float4 a5 = float4(x4[5]);
        const float4 a6 = float4(x4[6]); const float4 a7 = float4(x4[7]);
        const float4 s4 = (a0 + a1) + (a2 + a3) + (a4 + a5) + (a6 + a7);
        const float xs = (s4[0] + s4[1]) + (s4[2] + s4[3]);

        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const size_t row = (size_t)(row0 + r);
            const uint4 wd = *((const device uint4*)(w + row * row_u32 + woff));
            const float sc = float(scales[row * num_groups + g]);
            const float bi = float(biases[row * num_groups + g]);
            const float d =
                  float((wd.x >> 0) & 0xFu) * a0[0] + float((wd.x >> 4) & 0xFu) * a0[1]
                + float((wd.x >> 8) & 0xFu) * a0[2] + float((wd.x >> 12) & 0xFu) * a0[3]
                + float((wd.x >> 16) & 0xFu) * a1[0] + float((wd.x >> 20) & 0xFu) * a1[1]
                + float((wd.x >> 24) & 0xFu) * a1[2] + float((wd.x >> 28) & 0xFu) * a1[3]
                + float((wd.y >> 0) & 0xFu) * a2[0] + float((wd.y >> 4) & 0xFu) * a2[1]
                + float((wd.y >> 8) & 0xFu) * a2[2] + float((wd.y >> 12) & 0xFu) * a2[3]
                + float((wd.y >> 16) & 0xFu) * a3[0] + float((wd.y >> 20) & 0xFu) * a3[1]
                + float((wd.y >> 24) & 0xFu) * a3[2] + float((wd.y >> 28) & 0xFu) * a3[3]
                + float((wd.z >> 0) & 0xFu) * a4[0] + float((wd.z >> 4) & 0xFu) * a4[1]
                + float((wd.z >> 8) & 0xFu) * a4[2] + float((wd.z >> 12) & 0xFu) * a4[3]
                + float((wd.z >> 16) & 0xFu) * a5[0] + float((wd.z >> 20) & 0xFu) * a5[1]
                + float((wd.z >> 24) & 0xFu) * a5[2] + float((wd.z >> 28) & 0xFu) * a5[3]
                + float((wd.w >> 0) & 0xFu) * a6[0] + float((wd.w >> 4) & 0xFu) * a6[1]
                + float((wd.w >> 8) & 0xFu) * a6[2] + float((wd.w >> 12) & 0xFu) * a6[3]
                + float((wd.w >> 16) & 0xFu) * a7[0] + float((wd.w >> 20) & 0xFu) * a7[1]
                + float((wd.w >> 24) & 0xFu) * a7[2] + float((wd.w >> 28) & 0xFu) * a7[3];
            if (r == 0u) acc0 += d * sc + xs * bi;
            else         acc1 += d * sc + xs * bi;
        }
    }
    const float s0 = simd_sum(acc0);
    const float s1 = simd_sum(acc1);
    if (lane == 0u) {
        if (add_res != 0u) {
            out[row0]      = bfloat(float(out[row0]) + s0);
            out[row0 + 1u] = bfloat(float(out[row0 + 1u]) + s1);
        } else {
            out[row0]      = bfloat(s0);
            out[row0 + 1u] = bfloat(s1);
        }
    }
}

// CP1e. Fused Q+K+V group-64 affine Q4 GEMV (K=1024 -> 1 single uint4 load per lane, zero loop!).
// Grid: (512, 1, 1), TG: (128, 1, 1).
kernel void cp_q4_qkv_gemv(
    const device bfloat* x [[buffer(0)]],
    const device uint* wq [[buffer(1)]],
    const device bfloat* sq [[buffer(2)]],
    const device bfloat* bq [[buffer(3)]],
    const device uint* wk [[buffer(4)]],
    const device bfloat* sk [[buffer(5)]],
    const device bfloat* bk [[buffer(6)]],
    const device uint* wv [[buffer(7)]],
    const device bfloat* sv [[buffer(8)]],
    const device bfloat* bv [[buffer(9)]],
    device bfloat* out_q [[buffer(10)]],
    device bfloat* out_k [[buffer(11)]],
    device bfloat* out_v [[buffer(12)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const device uint* w;
    const device bfloat* sc_tbl;
    const device bfloat* bs_tbl;
    device bfloat* out;
    uint row0;
    if (tgid.x < 256u) {
        w = wq; sc_tbl = sq; bs_tbl = bq; out = out_q;
        row0 = tgid.x * 8u + sg * 2u;
    } else if (tgid.x < 384u) {
        w = wk; sc_tbl = sk; bs_tbl = bk; out = out_k;
        row0 = (tgid.x - 256u) * 8u + sg * 2u;
    } else {
        w = wv; sc_tbl = sv; bs_tbl = bv; out = out_v;
        row0 = (tgid.x - 384u) * 8u + sg * 2u;
    }

    const uint g = lane >> 1u;
    const size_t woff = (size_t)lane * 4u;
    const device bfloat4* x4 = (const device bfloat4*)(x + lane * 32u);
    const float4 a0 = float4(x4[0]); const float4 a1 = float4(x4[1]);
    const float4 a2 = float4(x4[2]); const float4 a3 = float4(x4[3]);
    const float4 a4 = float4(x4[4]); const float4 a5 = float4(x4[5]);
    const float4 a6 = float4(x4[6]); const float4 a7 = float4(x4[7]);
    const float4 s4 = (a0 + a1) + (a2 + a3) + (a4 + a5) + (a6 + a7);
    const float xs = (s4[0] + s4[1]) + (s4[2] + s4[3]);

    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const size_t row = (size_t)(row0 + r);
        const uint4 wd = *((const device uint4*)(w + row * 128u + woff));
        const float sc = float(sc_tbl[row * 16u + g]);
        const float bi = float(bs_tbl[row * 16u + g]);
        const float d =
              float((wd.x >> 0) & 0xFu) * a0[0] + float((wd.x >> 4) & 0xFu) * a0[1]
            + float((wd.x >> 8) & 0xFu) * a0[2] + float((wd.x >> 12) & 0xFu) * a0[3]
            + float((wd.x >> 16) & 0xFu) * a1[0] + float((wd.x >> 20) & 0xFu) * a1[1]
            + float((wd.x >> 24) & 0xFu) * a1[2] + float((wd.x >> 28) & 0xFu) * a1[3]
            + float((wd.y >> 0) & 0xFu) * a2[0] + float((wd.y >> 4) & 0xFu) * a2[1]
            + float((wd.y >> 8) & 0xFu) * a2[2] + float((wd.y >> 12) & 0xFu) * a2[3]
            + float((wd.y >> 16) & 0xFu) * a3[0] + float((wd.y >> 20) & 0xFu) * a3[1]
            + float((wd.y >> 24) & 0xFu) * a3[2] + float((wd.y >> 28) & 0xFu) * a3[3]
            + float((wd.z >> 0) & 0xFu) * a4[0] + float((wd.z >> 4) & 0xFu) * a4[1]
            + float((wd.z >> 8) & 0xFu) * a4[2] + float((wd.z >> 12) & 0xFu) * a4[3]
            + float((wd.z >> 16) & 0xFu) * a5[0] + float((wd.z >> 20) & 0xFu) * a5[1]
            + float((wd.z >> 24) & 0xFu) * a5[2] + float((wd.z >> 28) & 0xFu) * a5[3]
            + float((wd.w >> 0) & 0xFu) * a6[0] + float((wd.w >> 4) & 0xFu) * a6[1]
            + float((wd.w >> 8) & 0xFu) * a6[2] + float((wd.w >> 12) & 0xFu) * a6[3]
            + float((wd.w >> 16) & 0xFu) * a7[0] + float((wd.w >> 20) & 0xFu) * a7[1]
            + float((wd.w >> 24) & 0xFu) * a7[2] + float((wd.w >> 28) & 0xFu) * a7[3];
        if (r == 0u) acc0 = d * sc + xs * bi;
        else         acc1 = d * sc + xs * bi;
    }
    const float s0 = simd_sum(acc0);
    const float s1 = simd_sum(acc1);
    if (lane == 0u) {
        out[row0]      = bfloat(s0);
        out[row0 + 1u] = bfloat(s1);
    }
}

// CP1f. Fused Gate+Up+SwiGLU group-64 affine Q4 GEMV (K=1024 -> zero loop!).
// Grid: (384, 1, 1), TG: (128, 1, 1).
kernel void cp_q4_gate_up_swiglu(
    const device bfloat* x [[buffer(0)]],
    const device uint* w_gate [[buffer(1)]],
    const device bfloat* s_gate [[buffer(2)]],
    const device bfloat* b_gate [[buffer(3)]],
    const device uint* w_up [[buffer(4)]],
    const device bfloat* s_up [[buffer(5)]],
    const device bfloat* b_up [[buffer(6)]],
    device bfloat* out_mid [[buffer(7)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint row0 = tgid.x * 8u + sg * 2u;

    const uint g = lane >> 1u;
    const size_t woff = (size_t)lane * 4u;
    const device bfloat4* x4 = (const device bfloat4*)(x + lane * 32u);
    const float4 a0 = float4(x4[0]); const float4 a1 = float4(x4[1]);
    const float4 a2 = float4(x4[2]); const float4 a3 = float4(x4[3]);
    const float4 a4 = float4(x4[4]); const float4 a5 = float4(x4[5]);
    const float4 a6 = float4(x4[6]); const float4 a7 = float4(x4[7]);
    const float4 s4 = (a0 + a1) + (a2 + a3) + (a4 + a5) + (a6 + a7);
    const float xs = (s4[0] + s4[1]) + (s4[2] + s4[3]);

    float ag0 = 0.0f, ag1 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f;
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const size_t row = (size_t)(row0 + r);
        const uint4 wg = *((const device uint4*)(w_gate + row * 128u + woff));
        const float scg = float(s_gate[row * 16u + g]);
        const float big = float(b_gate[row * 16u + g]);
        const float dg =
              float((wg.x >> 0) & 0xFu) * a0[0] + float((wg.x >> 4) & 0xFu) * a0[1]
            + float((wg.x >> 8) & 0xFu) * a0[2] + float((wg.x >> 12) & 0xFu) * a0[3]
            + float((wg.x >> 16) & 0xFu) * a1[0] + float((wg.x >> 20) & 0xFu) * a1[1]
            + float((wg.x >> 24) & 0xFu) * a1[2] + float((wg.x >> 28) & 0xFu) * a1[3]
            + float((wg.y >> 0) & 0xFu) * a2[0] + float((wg.y >> 4) & 0xFu) * a2[1]
            + float((wg.y >> 8) & 0xFu) * a2[2] + float((wg.y >> 12) & 0xFu) * a2[3]
            + float((wg.y >> 16) & 0xFu) * a3[0] + float((wg.y >> 20) & 0xFu) * a3[1]
            + float((wg.y >> 24) & 0xFu) * a3[2] + float((wg.y >> 28) & 0xFu) * a3[3]
            + float((wg.z >> 0) & 0xFu) * a4[0] + float((wg.z >> 4) & 0xFu) * a4[1]
            + float((wg.z >> 8) & 0xFu) * a4[2] + float((wg.z >> 12) & 0xFu) * a4[3]
            + float((wg.z >> 16) & 0xFu) * a5[0] + float((wg.z >> 20) & 0xFu) * a5[1]
            + float((wg.z >> 24) & 0xFu) * a5[2] + float((wg.z >> 28) & 0xFu) * a5[3]
            + float((wg.w >> 0) & 0xFu) * a6[0] + float((wg.w >> 4) & 0xFu) * a6[1]
            + float((wg.w >> 8) & 0xFu) * a6[2] + float((wg.w >> 12) & 0xFu) * a6[3]
            + float((wg.w >> 16) & 0xFu) * a7[0] + float((wg.w >> 20) & 0xFu) * a7[1]
            + float((wg.w >> 24) & 0xFu) * a7[2] + float((wg.w >> 28) & 0xFu) * a7[3];

        const uint4 wu = *((const device uint4*)(w_up + row * 128u + woff));
        const float scu = float(s_up[row * 16u + g]);
        const float biu = float(b_up[row * 16u + g]);
        const float du =
              float((wu.x >> 0) & 0xFu) * a0[0] + float((wu.x >> 4) & 0xFu) * a0[1]
            + float((wu.x >> 8) & 0xFu) * a0[2] + float((wu.x >> 12) & 0xFu) * a0[3]
            + float((wu.x >> 16) & 0xFu) * a1[0] + float((wu.x >> 20) & 0xFu) * a1[1]
            + float((wu.x >> 24) & 0xFu) * a1[2] + float((wu.x >> 28) & 0xFu) * a1[3]
            + float((wu.y >> 0) & 0xFu) * a2[0] + float((wu.y >> 4) & 0xFu) * a2[1]
            + float((wu.y >> 8) & 0xFu) * a2[2] + float((wu.y >> 12) & 0xFu) * a2[3]
            + float((wu.y >> 16) & 0xFu) * a3[0] + float((wu.y >> 20) & 0xFu) * a3[1]
            + float((wu.y >> 24) & 0xFu) * a3[2] + float((wu.y >> 28) & 0xFu) * a3[3]
            + float((wu.z >> 0) & 0xFu) * a4[0] + float((wu.z >> 4) & 0xFu) * a4[1]
            + float((wu.z >> 8) & 0xFu) * a4[2] + float((wu.z >> 12) & 0xFu) * a4[3]
            + float((wu.z >> 16) & 0xFu) * a5[0] + float((wu.z >> 20) & 0xFu) * a5[1]
            + float((wu.z >> 24) & 0xFu) * a5[2] + float((wu.z >> 28) & 0xFu) * a5[3]
            + float((wu.w >> 0) & 0xFu) * a6[0] + float((wu.w >> 4) & 0xFu) * a6[1]
            + float((wu.w >> 8) & 0xFu) * a6[2] + float((wu.w >> 12) & 0xFu) * a6[3]
            + float((wu.w >> 16) & 0xFu) * a7[0] + float((wu.w >> 20) & 0xFu) * a7[1]
            + float((wu.w >> 24) & 0xFu) * a7[2] + float((wu.w >> 28) & 0xFu) * a7[3];

        if (r == 0u) { ag0 = dg * scg + xs * big; au0 = du * scu + xs * biu; }
        else         { ag1 = dg * scg + xs * big; au1 = du * scu + xs * biu; }
    }
    const float sg0 = simd_sum(ag0);
    const float sg1 = simd_sum(ag1);
    const float su0 = simd_sum(au0);
    const float su1 = simd_sum(au1);
    if (lane == 0u) {
        const bfloat ga0 = bfloat(sg0 / (1.0f + metal::precise::exp(-sg0)));
        const bfloat ga1 = bfloat(sg1 / (1.0f + metal::precise::exp(-sg1)));
        out_mid[row0]      = bfloat(float(ga0) * float(bfloat(su0)));
        out_mid[row0 + 1u] = bfloat(float(ga1) * float(bfloat(su1)));
    }
}

// CP2. CodePredictor QK-Norm + RoPE + KV write (16 Q heads, 8 KV heads, head_dim=128, kv_cap=32).
// Grid: (24, 1, 1), TG: (128, 1, 1).
kernel void cp_qk_norm_rope_kvwrite(
    const device bfloat* q_in [[buffer(0)]],   // [2048]
    const device bfloat* k_in [[buffer(1)]],   // [1024]
    const device bfloat* v_in [[buffer(2)]],   // [1024]
    const device bfloat* q_norm [[buffer(3)]], // [128]
    const device bfloat* k_norm [[buffer(4)]], // [128]
    device bfloat* q_out [[buffer(5)]],        // [2048]
    device bfloat* k_slab [[buffer(6)]],       // [8, 32, 128]
    device bfloat* v_slab [[buffer(7)]],       // [8, 32, 128]
    constant uint& pos [[buffer(8)]],
    constant float& rope_theta [[buffer(9)]],
    constant float& eps [[buffer(10)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const bool is_q = (tgid.x < 16u);
    const uint head = is_q ? tgid.x : (tgid.x - 16u);
    const float raw = is_q ? float(q_in[head * 128u + tid]) : float(k_in[head * 128u + tid]);

    float sq = simd_sum(raw * raw);
    threadgroup float red[4];
    if ((tid & 31u) == 0u) red[tid >> 5u] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + eps);
    float nw = is_q ? float(q_norm[tid]) : float(k_norm[tid]);
    float normed = float(bfloat(float(bfloat(raw * inv_rms)) * nw));

    threadgroup float buf[128];
    buf[tid] = normed;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pair_idx = tid & 63u;
    const float inv_freq = metal::precise::pow(rope_theta, -2.0f * float(pair_idx) / 128.0f);
    const float angle = float(pos) * inv_freq;
    const float c = metal::precise::cos(angle);
    const float s = metal::precise::sin(angle);
    const float x0 = buf[pair_idx];
    const float x1 = buf[pair_idx + 64u];
    const float rot = (tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);

    if (is_q) {
        q_out[head * 128u + tid] = bfloat(rot);
    } else {
        const size_t kv_off = ((size_t)head * 32u + (size_t)pos) * 128u + (size_t)tid;
        k_slab[kv_off] = bfloat(rot);
        v_slab[kv_off] = v_in[head * 128u + tid];
    }
}

// CP3. CodePredictor GQA-2 Attention (16 Q / 8 KV, head_dim=128, kv_cap=32, kv_len <= 17).
// Grid: (16, 1, 1), TG: (128, 1, 1).
kernel void cp_gqa2_attn(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* k_slab [[buffer(1)]],
    const device bfloat* v_slab [[buffer(2)]],
    device bfloat* attn_out [[buffer(3)]],
    constant uint& kv_len [[buffer(4)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint qh = tgid.x;
    const uint kh = qh >> 1u;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const float scale = 0.08838834764831845f;

    const float4 qv = float4(((const device bfloat4*)(q_in + qh * 128u))[lane]);
    const device bfloat4* k_head = (const device bfloat4*)(k_slab + (size_t)kh * 32u * 128u);
    const device bfloat4* v_head = (const device bfloat4*)(v_slab + (size_t)kh * 32u * 128u);

    float m = -1e38f;
    float l = 0.0f;
    float4 acc = float4(0.0f);
    for (uint t = sg; t < kv_len; t += 4u) {
        const size_t off = (size_t)t * 32u + lane;
        const float score = simd_sum(dot(qv, float4(k_head[off]))) * scale;
        const float m_new = max(m, score);
        const float alpha = metal::precise::exp(m - m_new);
        const float p = metal::precise::exp(score - m_new);
        l = l * alpha + p;
        acc = acc * alpha + p * float4(v_head[off]);
        m = m_new;
    }

    threadgroup float m_sg[4], l_sg[4];
    threadgroup float4 acc_sg[4][32];
    if (lane == 0u) { m_sg[sg] = m; l_sg[sg] = l; }
    acc_sg[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(m_sg[0], m_sg[1]), max(m_sg[2], m_sg[3]));
        float w0 = (l_sg[0] > 0.0f) ? metal::precise::exp(m_sg[0] - gm) : 0.0f;
        float w1 = (l_sg[1] > 0.0f) ? metal::precise::exp(m_sg[1] - gm) : 0.0f;
        float w2 = (l_sg[2] > 0.0f) ? metal::precise::exp(m_sg[2] - gm) : 0.0f;
        float w3 = (l_sg[3] > 0.0f) ? metal::precise::exp(m_sg[3] - gm) : 0.0f;
        float gl = l_sg[0] * w0 + l_sg[1] * w1 + l_sg[2] * w2 + l_sg[3] * w3;
        float4 gacc = acc_sg[0][lane] * w0 + acc_sg[1][lane] * w1 + acc_sg[2][lane] * w2 + acc_sg[3][lane] * w3;
        ((device bfloat4*)(attn_out + qh * 128u))[lane] = bfloat4(gacc / gl);
    }
}

// CP4. SwiGLU for CodePredictor intermediate_size=3072: Grid (12, 1, 1), TG (256, 1, 1).
kernel void cp_swiglu(
    const device bfloat* gate [[buffer(0)]],
    const device bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint idx = tgid.x * 256u + tid3.x;
    const float g = float(gate[idx]);
    const float u = float(up[idx]);
    const bfloat ga = bfloat(g / (1.0f + metal::precise::exp(-g)));
    out[idx] = bfloat(float(ga) * u);
}

// CP5. Greedy argmax over logits[2048] + lookup codec_embedding[tok, 1024] -> next b_h[1024] & accumulate sum_embed[1024].
// Grid: (1, 1, 1), TG: (256, 1, 1).
kernel void cp_argmax_embed_accum(
    const device bfloat* logits [[buffer(0)]],   // [2048]
    const device bfloat* emb_tbl [[buffer(1)]],  // [2048, 1024]
    device uint* out_codes [[buffer(2)]],        // [15]
    device bfloat* next_h [[buffer(3)]],         // [1024]
    device bfloat* sum_embed [[buffer(4)]],      // [1024]
    constant uint& step [[buffer(5)]],           // 0..14
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    const uint tid = tid3.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;

    float best_v = -1e38f;
    uint best_i = 0u;
    for (uint i = tid; i < 2048u; i += 256u) {
        const float v = float(logits[i]);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    for (uint off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_down(best_v, off);
        const uint oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    threadgroup float sm_v[8];
    threadgroup uint sm_i[8];
    if (lane == 0u) { sm_v[sg] = best_v; sm_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gv = sm_v[0];
        uint gi = sm_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sm_v[s] > gv || (sm_v[s] == gv && sm_i[s] < gi)) { gv = sm_v[s]; gi = sm_i[s]; }
        }
        sm_i[0] = gi;
        out_codes[step] = gi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tok = sm_i[0];
    const device bfloat4* e4 = (const device bfloat4*)(emb_tbl + (size_t)tok * 1024u);
    device bfloat4* nh4 = (device bfloat4*)next_h;
    device bfloat4* se4 = (device bfloat4*)sum_embed;
    const bfloat4 ev = e4[tid];
    nh4[tid] = ev;
    se4[tid] = bfloat4(float4(se4[tid]) + float4(ev));
}

// A1. Greedy argmax over BF16 logits[vocab_size] -> out_tok[0].
// Grid: (1, 1, 1), TG: (256, 1, 1).
kernel void omni_argmax_bf16(
    const device bfloat* logits [[buffer(0)]],
    device uint* out_tok [[buffer(1)]],
    constant uint& vocab_size [[buffer(2)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint b = tgid.y;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const device bfloat* row = logits + (size_t)b * (size_t)vocab_size;

    float best_v = -1e38f;
    uint best_i = 0u;
    for (uint i = tid; i < vocab_size; i += 256u) {
        const float v = float(row[i]);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    for (uint off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_down(best_v, off);
        const uint oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    threadgroup float sm_v[8];
    threadgroup uint sm_i[8];
    if (lane == 0u) { sm_v[sg] = best_v; sm_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gv = sm_v[0];
        uint gi = sm_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sm_v[s] > gv || (sm_v[s] == gv && sm_i[s] < gi)) { gv = sm_v[s]; gi = sm_i[s]; }
        }
        out_tok[b] = gi;
    }
}

// CP0. Q4 codec_embedding[c0] lookup (H=1024, gs=64 -> 16 groups, 128 u32 words) -> writes both b_h and b_sum_embed.
// Grid: (1, 1, 1), TG: (128, 1, 1).
kernel void cp_embed_c0_q4(
    const device uint* w [[buffer(0)]],
    const device bfloat* scales [[buffer(1)]],
    const device bfloat* biases [[buffer(2)]],
    device bfloat* out_h [[buffer(3)]],
    device bfloat* out_sum [[buffer(4)]],
    constant uint& c0 [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    const uint tid = tid3.x; // 0..127 (each thread unpacks 8 nibbles = 8 bf16)
    const uint g = tid >> 3u; // 0..15
    const uint word = w[(size_t)c0 * 128u + tid];
    const float sc = float(scales[(size_t)c0 * 16u + g]);
    const float bi = float(biases[(size_t)c0 * 16u + g]);
    const uint base = tid * 8u;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const bfloat v = bfloat(float((word >> (k * 4u)) & 0xFu) * sc + bi);
        out_h[base + k] = v;
        out_sum[base + k] = v;
    }
}

// Wide-Chunk Prefill Kernels (S <= 2432):
// Parallel Expert-Grouped BM=16 Zero-Barrier Q4 MoE MMA + Deterministic Reduce
// (Causal GQA FlashAttention is served by shared metal_prefill_attn.)

// P2. Parallel 256-thread MoE expert grouping + indirect dispatch builder (E=128, topk=8, BM=16).
// Grid: (1, 1, 1), TG: (256, 1, 1).
kernel void omni_moe_pack_prefill(
    const device uint* top_idx [[buffer(0)]],
    device uint* u_work_exp [[buffer(1)]],
    device uint* u_work_off [[buffer(2)]],
    device uint* u_work_cnt [[buffer(3)]],
    device uint* u_pairs [[buffer(4)]],
    device uint* indirect_args [[buffer(5)]],
    constant uint& S [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint total_pairs = S * 8u;
    threadgroup atomic_uint tg_acnt[128];
    threadgroup atomic_uint tg_aoff[128];
    if (tid < 128u) {
        atomic_store_explicit(&tg_acnt[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total_pairs; i += 256u) {
        const uint e = top_idx[i] & 127u;
        atomic_fetch_add_explicit(&tg_acnt[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint p_off = 0u;
        uint n_tiles = 0u;
        for (uint e = 0u; e < 128u; ++e) {
            const uint cnt = atomic_load_explicit(&tg_acnt[e], memory_order_relaxed);
            atomic_store_explicit(&tg_aoff[e], p_off, memory_order_relaxed);
            for (uint pos = 0u; pos < cnt; pos += 16u) {
                u_work_exp[n_tiles] = e;
                u_work_off[n_tiles] = p_off + pos;
                u_work_cnt[n_tiles] = min(16u, cnt - pos);
                n_tiles++;
            }
            p_off += cnt;
        }
        // indirect_args[0..2] for gu_swiglu (768/32 = 24), [3..5] for down (2048/64 = 32)
        indirect_args[0] = 24u;
        indirect_args[1] = n_tiles;
        indirect_args[2] = 1u;
        indirect_args[3] = 32u;
        indirect_args[4] = n_tiles;
        indirect_args[5] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total_pairs; i += 256u) {
        const uint e = top_idx[i] & 127u;
        const uint pos = atomic_fetch_add_explicit(&tg_aoff[e], 1u, memory_order_relaxed);
        u_pairs[pos] = i;
    }
}

// P3. BM=16 Zero-Barrier FP16 MMA Q4 MoE Gate+Up+SwiGLU (K=2048, I=768, gs=64).
// Grid (indirect): (24, n_tiles, 1), TG: (128, 1, 1).
kernel void omni_moe_gu_swiglu_prefill(
    const device bfloat* x [[buffer(0)]],
    const device uint* u_work_exp [[buffer(1)]],
    const device uint* u_work_off [[buffer(2)]],
    const device uint* u_work_cnt [[buffer(3)]],
    const device uint* u_pairs [[buffer(4)]],
    const device uchar* w_gu [[buffer(5)]],
    const device bfloat* sc_gu [[buffer(6)]],
    const device bfloat* bs_gu [[buffer(7)]],
    device bfloat* mid [[buffer(8)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint u = tgid.y;
    const uint e = u_work_exp[u];
    const uint off = u_work_off[u];
    const uint cnt = u_work_cnt[u];
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    threadgroup uint tg_toks[16];
    threadgroup uint tg_oslots[16];
    if (tid < cnt) {
        const uint pair = u_pairs[off + tid];
        tg_toks[tid] = pair >> 3u;
        tg_oslots[tid] = pair;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn_ = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    const bool r0 = fn_ < cnt;
    const bool r1 = (fn_ + 1u) < cnt;
    const bool has_b1 = cnt > 8u;
    const bool r2 = (fn_ + 8u) < cnt;
    const bool r3 = (fn_ + 9u) < cnt;
    const uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    const device bfloat* x0 = x + (size_t)tg_toks[min(fn_, cnt - 1u)] * 2048u + kx;
    const device bfloat* x1 = x + (size_t)tg_toks[min(fn_ + 1u, cnt - 1u)] * 2048u + kx;
    const device bfloat* x2 = x + (size_t)tg_toks[min(fn_ + 8u, cnt - 1u)] * 2048u + kx;
    const device bfloat* x3 = x + (size_t)tg_toks[min(fn_ + 9u, cnt - 1u)] * 2048u + kx;

    const long ng0 = (long)tgid.x * 32 + (long)sg * 8 + (long)fm;
    const long row_g0 = (long)e * 1536 + ng0;
    const long row_u0 = row_g0 + 768;
    float2 out_g0 = float2(0.0f), out_u0 = float2(0.0f);
    float2 out_g1 = float2(0.0f), out_u1 = float2(0.0f);

    for (int g = 0; g < 32; ++g) {
        simdgroup_matrix<float, 8, 8> acc_g0 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_u0 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_g1 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_u1 = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum0 = float2(0.0f);
        float2 xsum1 = float2(0.0f);
        const device uchar* wg0 = w_gu + row_g0 * 1024 + (long)g * 32;
        const device uchar* wu0 = w_gu + row_u0 * 1024 + (long)g * 32;
        for (int qd = 0; qd < 2; ++qd) {
            const int kq = g * 64 + qd * 32;
            const bfloat4 va = *((const device bfloat4*)(x0 + kq));
            const bfloat4 vb = *((const device bfloat4*)(x1 + kq));
            const half4 ha = half4(half(va[0]), half(va[1]), half(va[2]), half(va[3]));
            const half4 hb = half4(half(vb[0]), half(vb[1]), half(vb[2]), half(vb[3]));
            xsum0 += float2(float(ha[0]) + float(ha[1]) + float(ha[2]) + float(ha[3]),
                            float(hb[0]) + float(hb[1]) + float(hb[2]) + float(hb[3]));
            half4 hc, hd;
            if (has_b1) {
                const bfloat4 vc = *((const device bfloat4*)(x2 + kq));
                const bfloat4 vd = *((const device bfloat4*)(x3 + kq));
                hc = half4(half(vc[0]), half(vc[1]), half(vc[2]), half(vc[3]));
                hd = half4(half(vd[0]), half(vd[1]), half(vd[2]), half(vd[3]));
                xsum1 += float2(float(hc[0]) + float(hc[1]) + float(hc[2]) + float(hc[3]),
                                float(hd[0]) + float(hd[1]) + float(hd[2]) + float(hd[3]));
            }
            const uint wdg0 = ((const device uint*)(wg0 + qd * 16))[fn_ >> 1u];
            const uint wdu0 = ((const device uint*)(wu0 + qd * 16))[fn_ >> 1u];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                simdgroup_matrix<half, 8, 8> ma_g, ma_u, mb0;
                mb0.thread_elements()[0] = ha[j];
                mb0.thread_elements()[1] = hb[j];
                uint pr = ((wdg0 >> (j * 4)) & 0x000F000Fu) | 0x64006400u;
                ma_g.thread_elements()[0] = as_type<half>(ushort(pr));
                ma_g.thread_elements()[1] = as_type<half>(ushort(pr >> 16));
                simdgroup_multiply_accumulate(acc_g0, ma_g, mb0, acc_g0);
                pr = ((wdu0 >> (j * 4)) & 0x000F000Fu) | 0x64006400u;
                ma_u.thread_elements()[0] = as_type<half>(ushort(pr));
                ma_u.thread_elements()[1] = as_type<half>(ushort(pr >> 16));
                simdgroup_multiply_accumulate(acc_u0, ma_u, mb0, acc_u0);
                if (has_b1) {
                    simdgroup_matrix<half, 8, 8> mb1;
                    mb1.thread_elements()[0] = hc[j];
                    mb1.thread_elements()[1] = hd[j];
                    simdgroup_multiply_accumulate(acc_g1, ma_g, mb1, acc_g1);
                    simdgroup_multiply_accumulate(acc_u1, ma_u, mb1, acc_u1);
                }
            }
        }
        xsum0 += float2(simd_shuffle_xor(xsum0.x, 2), simd_shuffle_xor(xsum0.y, 2));
        xsum0 += float2(simd_shuffle_xor(xsum0.x, 4), simd_shuffle_xor(xsum0.y, 4));
        xsum0 += float2(simd_shuffle_xor(xsum0.x, 16), simd_shuffle_xor(xsum0.y, 16));
        const float sc_g = float(sc_gu[row_g0 * 32 + g]);
        const float bi_g = float(bs_gu[row_g0 * 32 + g]) - 1024.0f * sc_g;
        const float sc_u = float(sc_gu[row_u0 * 32 + g]);
        const float bi_u = float(bs_gu[row_u0 * 32 + g]) - 1024.0f * sc_u;
        out_g0 += sc_g * float2(acc_g0.thread_elements()[0], acc_g0.thread_elements()[1]) + bi_g * xsum0;
        out_u0 += sc_u * float2(acc_u0.thread_elements()[0], acc_u0.thread_elements()[1]) + bi_u * xsum0;
        if (has_b1) {
            xsum1 += float2(simd_shuffle_xor(xsum1.x, 2), simd_shuffle_xor(xsum1.y, 2));
            xsum1 += float2(simd_shuffle_xor(xsum1.x, 4), simd_shuffle_xor(xsum1.y, 4));
            xsum1 += float2(simd_shuffle_xor(xsum1.x, 16), simd_shuffle_xor(xsum1.y, 16));
            out_g1 += sc_g * float2(acc_g1.thread_elements()[0], acc_g1.thread_elements()[1]) + bi_g * xsum1;
            out_u1 += sc_u * float2(acc_u1.thread_elements()[0], acc_u1.thread_elements()[1]) + bi_u * xsum1;
        }
    }
    const size_t n_col = (size_t)ng0;
    if (r0) {
        bfloat ga = bfloat(out_g0.x / (1.0f + exp(-out_g0.x)));
        mid[(size_t)tg_oslots[fn_] * 768u + n_col] = bfloat(float(ga) * float(bfloat(out_u0.x)));
    }
    if (r1) {
        bfloat ga = bfloat(out_g0.y / (1.0f + exp(-out_g0.y)));
        mid[(size_t)tg_oslots[fn_ + 1u] * 768u + n_col] = bfloat(float(ga) * float(bfloat(out_u0.y)));
    }
    if (r2) {
        bfloat ga = bfloat(out_g1.x / (1.0f + exp(-out_g1.x)));
        mid[(size_t)tg_oslots[fn_ + 8u] * 768u + n_col] = bfloat(float(ga) * float(bfloat(out_u1.x)));
    }
    if (r3) {
        bfloat ga = bfloat(out_g1.y / (1.0f + exp(-out_g1.y)));
        mid[(size_t)tg_oslots[fn_ + 9u] * 768u + n_col] = bfloat(float(ga) * float(bfloat(out_u1.y)));
    }
}

// P4. BM=16 Zero-Barrier FP16 MMA Q4 MoE Down (K=768, N=2048, gs=64 -> 12 groups).
// Grid (indirect): (32, n_tiles, 1), TG: (128, 1, 1).
kernel void omni_moe_down_prefill(
    const device bfloat* mid [[buffer(0)]],
    const device uint* u_work_exp [[buffer(1)]],
    const device uint* u_work_off [[buffer(2)]],
    const device uint* u_work_cnt [[buffer(3)]],
    const device uint* u_pairs [[buffer(4)]],
    const device uchar* w_d [[buffer(5)]],
    const device bfloat* sc_d [[buffer(6)]],
    const device bfloat* bs_d [[buffer(7)]],
    device bfloat* d_out [[buffer(8)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint u = tgid.y;
    const uint e = u_work_exp[u];
    const uint off = u_work_off[u];
    const uint cnt = u_work_cnt[u];
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    threadgroup uint tg_oslots[16];
    if (tid < cnt) {
        tg_oslots[tid] = u_pairs[off + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn_ = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    const bool r0 = fn_ < cnt;
    const bool r1 = (fn_ + 1u) < cnt;
    const bool has_b1 = cnt > 8u;
    const bool r2 = (fn_ + 8u) < cnt;
    const bool r3 = (fn_ + 9u) < cnt;
    const uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    const device bfloat* x0 = mid + (size_t)tg_oslots[min(fn_, cnt - 1u)] * 768u + kx;
    const device bfloat* x1 = mid + (size_t)tg_oslots[min(fn_ + 1u, cnt - 1u)] * 768u + kx;
    const device bfloat* x2 = mid + (size_t)tg_oslots[min(fn_ + 8u, cnt - 1u)] * 768u + kx;
    const device bfloat* x3 = mid + (size_t)tg_oslots[min(fn_ + 9u, cnt - 1u)] * 768u + kx;

    const long nbase = (long)tgid.x * 64 + (long)sg * 16;
    float2 out0 = float2(0.0f), out1 = float2(0.0f);
    float2 out2 = float2(0.0f), out3 = float2(0.0f);

    for (int g = 0; g < 12; ++g) {
        simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc2 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc3 = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum0 = float2(0.0f);
        float2 xsum1 = float2(0.0f);
        const long r0_row = (long)e * 2048 + nbase + (long)fm;
        const device uchar* w0 = w_d + r0_row * 384 + (long)g * 32;
        const device uchar* w1 = w0 + 8 * 384;
        for (int qd = 0; qd < 2; ++qd) {
            const int kq = g * 64 + qd * 32;
            const bfloat4 va = *((const device bfloat4*)(x0 + kq));
            const bfloat4 vb = *((const device bfloat4*)(x1 + kq));
            const half4 ha = half4(half(va[0]), half(va[1]), half(va[2]), half(va[3]));
            const half4 hb = half4(half(vb[0]), half(vb[1]), half(vb[2]), half(vb[3]));
            xsum0 += float2(float(ha[0]) + float(ha[1]) + float(ha[2]) + float(ha[3]),
                            float(hb[0]) + float(hb[1]) + float(hb[2]) + float(hb[3]));
            half4 hc, hd;
            if (has_b1) {
                const bfloat4 vc = *((const device bfloat4*)(x2 + kq));
                const bfloat4 vd = *((const device bfloat4*)(x3 + kq));
                hc = half4(half(vc[0]), half(vc[1]), half(vc[2]), half(vc[3]));
                hd = half4(half(vd[0]), half(vd[1]), half(vd[2]), half(vd[3]));
                xsum1 += float2(float(hc[0]) + float(hc[1]) + float(hc[2]) + float(hc[3]),
                                float(hd[0]) + float(hd[1]) + float(hd[2]) + float(hd[3]));
            }
            const uint wd0 = ((const device uint*)(w0 + qd * 16))[fn_ >> 1u];
            const uint wd1 = ((const device uint*)(w1 + qd * 16))[fn_ >> 1u];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                simdgroup_matrix<half, 8, 8> ma0, ma1, mb0;
                mb0.thread_elements()[0] = ha[j];
                mb0.thread_elements()[1] = hb[j];
                uint pr = ((wd0 >> (j * 4)) & 0x000F000Fu) | 0x64006400u;
                ma0.thread_elements()[0] = as_type<half>(ushort(pr));
                ma0.thread_elements()[1] = as_type<half>(ushort(pr >> 16));
                simdgroup_multiply_accumulate(acc0, ma0, mb0, acc0);
                pr = ((wd1 >> (j * 4)) & 0x000F000Fu) | 0x64006400u;
                ma1.thread_elements()[0] = as_type<half>(ushort(pr));
                ma1.thread_elements()[1] = as_type<half>(ushort(pr >> 16));
                simdgroup_multiply_accumulate(acc1, ma1, mb0, acc1);
                if (has_b1) {
                    simdgroup_matrix<half, 8, 8> mb1;
                    mb1.thread_elements()[0] = hc[j];
                    mb1.thread_elements()[1] = hd[j];
                    simdgroup_multiply_accumulate(acc2, ma0, mb1, acc2);
                    simdgroup_multiply_accumulate(acc3, ma1, mb1, acc3);
                }
            }
        }
        xsum0 += float2(simd_shuffle_xor(xsum0.x, 2), simd_shuffle_xor(xsum0.y, 2));
        xsum0 += float2(simd_shuffle_xor(xsum0.x, 4), simd_shuffle_xor(xsum0.y, 4));
        xsum0 += float2(simd_shuffle_xor(xsum0.x, 16), simd_shuffle_xor(xsum0.y, 16));
        const float sc0 = float(sc_d[(r0_row + 0) * 12 + g]);
        const float bi0 = float(bs_d[(r0_row + 0) * 12 + g]) - 1024.0f * sc0;
        const float sc1 = float(sc_d[(r0_row + 8) * 12 + g]);
        const float bi1 = float(bs_d[(r0_row + 8) * 12 + g]) - 1024.0f * sc1;
        out0 += sc0 * float2(acc0.thread_elements()[0], acc0.thread_elements()[1]) + bi0 * xsum0;
        out1 += sc1 * float2(acc1.thread_elements()[0], acc1.thread_elements()[1]) + bi1 * xsum0;
        if (has_b1) {
            xsum1 += float2(simd_shuffle_xor(xsum1.x, 2), simd_shuffle_xor(xsum1.y, 2));
            xsum1 += float2(simd_shuffle_xor(xsum1.x, 4), simd_shuffle_xor(xsum1.y, 4));
            xsum1 += float2(simd_shuffle_xor(xsum1.x, 16), simd_shuffle_xor(xsum1.y, 16));
            out2 += sc0 * float2(acc2.thread_elements()[0], acc2.thread_elements()[1]) + bi0 * xsum1;
            out3 += sc1 * float2(acc3.thread_elements()[0], acc3.thread_elements()[1]) + bi1 * xsum1;
        }
    }
    const long n0 = nbase + (long)fm;
    if (r0) {
        d_out[(size_t)tg_oslots[fn_] * 2048u + (size_t)n0] = bfloat(out0.x);
        d_out[(size_t)tg_oslots[fn_] * 2048u + (size_t)(n0 + 8)] = bfloat(out1.x);
    }
    if (r1) {
        d_out[(size_t)tg_oslots[fn_ + 1u] * 2048u + (size_t)n0] = bfloat(out0.y);
        d_out[(size_t)tg_oslots[fn_ + 1u] * 2048u + (size_t)(n0 + 8)] = bfloat(out1.y);
    }
    if (r2) {
        d_out[(size_t)tg_oslots[fn_ + 8u] * 2048u + (size_t)n0] = bfloat(out2.x);
        d_out[(size_t)tg_oslots[fn_ + 8u] * 2048u + (size_t)(n0 + 8)] = bfloat(out3.x);
    }
    if (r3) {
        d_out[(size_t)tg_oslots[fn_ + 9u] * 2048u + (size_t)n0] = bfloat(out2.y);
        d_out[(size_t)tg_oslots[fn_ + 9u] * 2048u + (size_t)(n0 + 8)] = bfloat(out3.y);
    }
}

// P5. Deterministic 4-wide MoE weighted reduce + residual add into h_io [S, 2048] bf16.
// Grid: (2, S, 1), TG: (256, 1, 1) => 512 threads x 4 elems = 2048 cols.
kernel void omni_moe_reduce_add_prefill(
    const device bfloat* d_out [[buffer(0)]],
    const device float* top_w [[buffer(1)]],
    device bfloat* h_io [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c4 = gid.x;
    const uint tok = gid.y;
    if (c4 >= 512u) return;
    const size_t h_off = (size_t)tok * 512u + (size_t)c4;
    device bfloat4* hp = (device bfloat4*)h_io;
    float4 acc = float4(hp[h_off]);
    const device bfloat4* dp = (const device bfloat4*)d_out;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint p = tok * 8u + k;
        acc += float4(dp[(size_t)p * 512u + (size_t)c4]) * top_w[p];
    }
    hp[h_off] = bfloat4(acc);
}

// P6. 4-wide BF16 residual add: dst[i] += src[i].
kernel void omni_add_bf16_inplace(
    device bfloat4* dst [[buffer(0)]],
    const device bfloat4* src [[buffer(1)]],
    constant uint& count4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < count4) {
        dst[gid] = bfloat4(float4(dst[gid]) + float4(src[gid]));
    }
}

// P7. 4-wide BF16 buffer copy: dst[i] = src[i].
kernel void omni_copy_bf16(
    const device bfloat4* src [[buffer(0)]],
    device bfloat4* dst [[buffer(1)]],
    constant uint& count4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < count4) {
        dst[gid] = src[gid];
    }
}

// P8. Single-sequence causal prefill with explicit 3D MRoPE cos/sin [S, 64] table.
// Grid: (36, B, 1), TG: (128, 1, 1).
kernel void omni_qk_norm_rope_kvwrite_mrope(
    const device bfloat* qkv [[buffer(0)]],
    const device bfloat* q_norm [[buffer(1)]],
    const device bfloat* k_norm [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device bfloat* k_slab [[buffer(4)]],
    device bfloat* v_slab [[buffer(5)]],
    const device int* positions [[buffer(6)]],
    const device float* mrope_cos [[buffer(7)]],
    const device float* mrope_sin [[buffer(8)]],
    constant uint& kv_cap [[buffer(9)]],
    constant float& eps [[buffer(10)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint b = tgid.y;
    const bool is_q = (tgid.x < 32u);
    const uint head = is_q ? tgid.x : (tgid.x - 32u);
    const device bfloat* qkv_b = qkv + (size_t)b * 5120u;
    const float raw = is_q ? float(qkv_b[head * 128u + tid]) : float(qkv_b[4096u + head * 128u + tid]);

    float sq = simd_sum(raw * raw);
    threadgroup float red[4];
    if ((tid & 31u) == 0u) red[tid >> 5u] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = red[0] + red[1] + red[2] + red[3];
    float inv_rms = rsqrt(tot / 128.0f + eps);
    float nw = is_q ? float(q_norm[tid]) : float(k_norm[tid]);
    float normed = float(bfloat(float(bfloat(raw * inv_rms)) * nw));

    threadgroup float buf[128];
    buf[tid] = normed;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pair_idx = tid & 63u;
    const float c = mrope_cos[(size_t)b * 64u + pair_idx];
    const float s = mrope_sin[(size_t)b * 64u + pair_idx];
    const float x0 = buf[pair_idx];
    const float x1 = buf[pair_idx + 64u];
    const float rot = (tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);

    if (is_q) {
        q_out[(size_t)b * 4096u + head * 128u + tid] = bfloat(rot);
    } else {
        const uint pos = (uint)positions[b];
        const size_t kv_off = ((size_t)head * (size_t)kv_cap + (size_t)pos) * 128u + (size_t)tid;
        k_slab[kv_off] = bfloat(rot);
        v_slab[kv_off] = qkv_b[4608u + head * 128u + tid];
    }
}

// P9. In-place BF16 bias add + optional SiLU activation for TalkerResizeMlp.
// Grid: ((N + 255) / 256, B, 1), TG: (256, 1, 1).
kernel void omni_bias_act_bf16(
    device bfloat* x [[buffer(0)]],
    const device bfloat* bias [[buffer(1)]],
    constant uint* params [[buffer(2)]], // [N, B, has_bias, apply_silu]
    uint2 gid [[thread_position_in_grid]])
{
    const uint N = params[0];
    const uint B = params[1];
    const uint has_bias = params[2];
    const uint apply_silu = params[3];
    const uint col = gid.x;
    const uint row = gid.y;
    if (col >= N || row >= B) return;
    const size_t off = (size_t)row * (size_t)N + (size_t)col;
    float v = float(x[off]);
    if (has_bias != 0u) {
        v = float(bfloat(v + float(bias[col])));
    }
    if (apply_silu != 0u) {
        v = v / (1.0f + metal::precise::exp(-v));
    }
    x[off] = bfloat(v);
}

// ---------------------------------------------------------------------------
// Talker 20-layer Batched Causal Prefill Kernels (S >= 1, H=1024, 16Q/2KV)
// ---------------------------------------------------------------------------

// TP1. Batched Talker RMSNorm (H=1024): Grid (1, B, 1), TG (256, 1, 1).
kernel void talker_rmsnorm_batch(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint b = tgid.y;
    const device bfloat4* x4 = (const device bfloat4*)(x + (size_t)b * 1024u);
    const device bfloat4* w4 = (const device bfloat4*)w;
    device bfloat4* o4 = (device bfloat4*)(out + (size_t)b * 1024u);
    const float4 f0 = float4(x4[tid]);
    float sum_sq = simd_sum(dot(f0, f0));
    threadgroup float shared[8];
    if ((tid & 31u) == 0u) shared[tid >> 5u] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float v = (tid < 8u) ? shared[tid] : 0.0f;
        v = simd_sum(v);
        if (tid == 0u) shared[0] = rsqrt(v / 1024.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = shared[0];
    o4[tid] = bfloat4(float4(bfloat4(f0 * inv_rms)) * float4(w4[tid]));
}

// TP2. Batched Talker QK-Norm + RoPE + Causal KV write (16 Q, 2 KV, head_dim=128).
// Grid: (18, B, 1), TG: (128, 1, 1).
kernel void talker_qk_norm_rope_kvwrite_causal(
    const device bfloat* qkv [[buffer(0)]],
    const device bfloat* q_norm [[buffer(1)]],
    const device bfloat* k_norm [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device bfloat* k_slab [[buffer(4)]],
    device bfloat* v_slab [[buffer(5)]],
    constant uint& start_pos [[buffer(6)]],
    constant uint& kv_cap [[buffer(7)]],
    constant float& rope_theta [[buffer(8)]],
    constant float& eps [[buffer(9)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint b = tgid.y;
    const uint pos = start_pos + b;
    const bool is_q = (tgid.x < 16u);
    const uint head = is_q ? tgid.x : (tgid.x - 16u);
    const device bfloat* qkv_b = qkv + (size_t)b * 2560u;
    const float raw = is_q ? float(qkv_b[head * 128u + tid]) : float(qkv_b[2048u + head * 128u + tid]);

    float sq = simd_sum(raw * raw);
    threadgroup float red[4];
    if ((tid & 31u) == 0u) red[tid >> 5u] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = red[0] + red[1] + red[2] + red[3];
    float inv_rms = rsqrt(tot / 128.0f + eps);
    float nw = is_q ? float(q_norm[tid]) : float(k_norm[tid]);
    float normed = float(bfloat(float(bfloat(raw * inv_rms)) * nw));

    threadgroup float buf[128];
    buf[tid] = normed;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pair_idx = tid & 63u;
    const float inv_freq = metal::precise::pow(rope_theta, -2.0f * float(pair_idx) / 128.0f);
    const float angle = float(pos) * inv_freq;
    const float c = metal::precise::cos(angle);
    const float s = metal::precise::sin(angle);
    const float x0 = buf[pair_idx];
    const float x1 = buf[pair_idx + 64u];
    const float rot = (tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);

    if (is_q) {
        q_out[(size_t)b * 2048u + head * 128u + tid] = bfloat(rot);
    } else {
        const size_t kv_off = ((size_t)head * (size_t)kv_cap + (size_t)pos) * 128u + (size_t)tid;
        k_slab[kv_off] = bfloat(rot);
        v_slab[kv_off] = qkv_b[2304u + head * 128u + tid];
    }
}

// TP3. Batched Talker Causal GQA Attention (16 Q / 2 KV, group=8, head_dim=128).
// Grid: (16, B, 1), TG: (128, 1, 1).
kernel void talker_gqa_causal_attn(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* k_slab [[buffer(1)]],
    const device bfloat* v_slab [[buffer(2)]],
    device bfloat* attn_out [[buffer(3)]],
    constant uint& start_pos [[buffer(4)]],
    constant uint& kv_cap [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint qh = tgid.x;
    const uint b = tgid.y;
    const uint kh = qh >> 3u;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint kv_end = start_pos + b + 1u;
    const float scale = 0.08838834764831845f;

    const device bfloat4* q4_ptr = (const device bfloat4*)(q_in + (size_t)b * 2048u + qh * 128u);
    const float4 qv = float4(q4_ptr[lane]);

    const size_t head_base = (size_t)kh * (size_t)kv_cap * 128u;
    const device bfloat4* k_head = (const device bfloat4*)(k_slab + head_base);
    const device bfloat4* v_head = (const device bfloat4*)(v_slab + head_base);

    float m = -1e38f;
    float l = 0.0f;
    float4 acc = float4(0.0f);

    for (uint t = sg; t < kv_end; t += 4u) {
        const size_t off = (size_t)t * 32u + lane;
        const float4 kv = float4(k_head[off]);
        const float score = simd_sum(dot(qv, kv)) * scale;
        const float m_new = max(m, score);
        const float alpha = metal::precise::exp(m - m_new);
        const float p = metal::precise::exp(score - m_new);
        l = l * alpha + p;
        acc = acc * alpha + p * float4(v_head[off]);
        m = m_new;
    }

    threadgroup float m_sg[4];
    threadgroup float l_sg[4];
    threadgroup float4 acc_sg[4][32];
    if (lane == 0u) {
        m_sg[sg] = m;
        l_sg[sg] = l;
    }
    acc_sg[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(m_sg[0], m_sg[1]), max(m_sg[2], m_sg[3]));
        float w0 = (l_sg[0] > 0.0f) ? metal::precise::exp(m_sg[0] - gm) : 0.0f;
        float w1 = (l_sg[1] > 0.0f) ? metal::precise::exp(m_sg[1] - gm) : 0.0f;
        float w2 = (l_sg[2] > 0.0f) ? metal::precise::exp(m_sg[2] - gm) : 0.0f;
        float w3 = (l_sg[3] > 0.0f) ? metal::precise::exp(m_sg[3] - gm) : 0.0f;
        float gl = l_sg[0] * w0 + l_sg[1] * w1 + l_sg[2] * w2 + l_sg[3] * w3;
        float4 gacc = acc_sg[0][lane] * w0 + acc_sg[1][lane] * w1 + acc_sg[2][lane] * w2 + acc_sg[3][lane] * w3;
        ((device bfloat4*)(attn_out + (size_t)b * 2048u + qh * 128u))[lane] = bfloat4(gacc / gl);
    }
}

// TP4. Batched Talker post_attention_layernorm + Q4 Router Top-6 + Shared Gate.
// Grid: (1, B, 1), TG: (256, 1, 1).
kernel void talker_rmsnorm_router_q4_topk6_batch(
    const device bfloat* h [[buffer(0)]],
    const device bfloat* ln_w [[buffer(1)]],
    device bfloat* normed_out [[buffer(2)]],
    const device uchar* w [[buffer(3)]],
    const device bfloat* scales [[buffer(4)]],
    const device bfloat* biases [[buffer(5)]],
    const device uchar* sh_g_w [[buffer(6)]],
    const device bfloat* sh_g_sc [[buffer(7)]],
    const device bfloat* sh_g_bi [[buffer(8)]],
    device uint* top_idx [[buffer(9)]],
    device float* top_w [[buffer(10)]],
    device float* sh_gate_out [[buffer(11)]],
    constant float& eps [[buffer(12)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint b = tgid.y;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;

    const device bfloat4* h4 = (const device bfloat4*)(h + (size_t)b * 1024u);
    const device bfloat4* w4 = (const device bfloat4*)ln_w;
    device bfloat4* o4 = (device bfloat4*)(normed_out + (size_t)b * 1024u);
    const float4 f0 = float4(h4[tid]);
    float sum_sq = simd_sum(dot(f0, f0));
    threadgroup float shared[8];
    if (lane == 0u) shared[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float v = (tid < 8u) ? shared[tid] : 0.0f;
        v = simd_sum(v);
        if (tid == 0u) shared[0] = rsqrt(v / 1024.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = shared[0];

    threadgroup bfloat tg_x[1024];
    const bfloat4 n0 = bfloat4(float4(bfloat4(f0 * inv_rms)) * float4(w4[tid]));
    o4[tid] = n0;
    ((threadgroup bfloat4*)tg_x)[tid] = n0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint gl = lane >> 2u;
    const uint sub = lane & 3u;
    bfloat4 xa0[2], xa1[2], xa2[2], xa3[2];
    float xsum[2];
    #pragma unroll
    for (uint it = 0u; it < 2u; ++it) {
        const uint k0 = (it * 8u + gl) * 64u + sub * 16u;
        xa0[it] = *((const threadgroup bfloat4*)(tg_x + k0 + 0u));
        xa1[it] = *((const threadgroup bfloat4*)(tg_x + k0 + 4u));
        xa2[it] = *((const threadgroup bfloat4*)(tg_x + k0 + 8u));
        xa3[it] = *((const threadgroup bfloat4*)(tg_x + k0 + 12u));
        xsum[it] = (float(xa0[it][0]) + float(xa0[it][1]) + float(xa0[it][2]) + float(xa0[it][3]))
                 + (float(xa1[it][0]) + float(xa1[it][1]) + float(xa1[it][2]) + float(xa1[it][3]))
                 + (float(xa2[it][0]) + float(xa2[it][1]) + float(xa2[it][2]) + float(xa2[it][3]))
                 + (float(xa3[it][0]) + float(xa3[it][1]) + float(xa3[it][2]) + float(xa3[it][3]));
    }

    if (sg == 0u) {
        float sh_acc = 0.0f;
        #pragma unroll
        for (uint it = 0u; it < 2u; ++it) {
            const uint g = it * 8u + gl;
            const size_t woff = (size_t)g * 32u + (size_t)sub * 8u;
            const uint2 wd = *((const device uint2*)(sh_g_w + woff));
            const float sc = float(sh_g_sc[g]);
            const float bi = float(sh_g_bi[g]);
            float d = float((wd.x >> 0) & 0xFu) * float(xa0[it][0]) + float((wd.x >> 4) & 0xFu) * float(xa0[it][1])
                    + float((wd.x >> 8) & 0xFu) * float(xa0[it][2]) + float((wd.x >> 12) & 0xFu) * float(xa0[it][3])
                    + float((wd.x >> 16) & 0xFu) * float(xa1[it][0]) + float((wd.x >> 20) & 0xFu) * float(xa1[it][1])
                    + float((wd.x >> 24) & 0xFu) * float(xa1[it][2]) + float((wd.x >> 28) & 0xFu) * float(xa1[it][3])
                    + float((wd.y >> 0) & 0xFu) * float(xa2[it][0]) + float((wd.y >> 4) & 0xFu) * float(xa2[it][1])
                    + float((wd.y >> 8) & 0xFu) * float(xa2[it][2]) + float((wd.y >> 12) & 0xFu) * float(xa2[it][3])
                    + float((wd.y >> 16) & 0xFu) * float(xa3[it][0]) + float((wd.y >> 20) & 0xFu) * float(xa3[it][1])
                    + float((wd.y >> 24) & 0xFu) * float(xa3[it][2]) + float((wd.y >> 28) & 0xFu) * float(xa3[it][3]);
            sh_acc += d * sc + xsum[it] * bi;
        }
        const float sh_sum = simd_sum(sh_acc);
        if (lane == 0u) {
            const float gv = float(bfloat(sh_sum));
            sh_gate_out[b] = float(bfloat(1.0f / (1.0f + metal::precise::exp(-gv))));
        }
    }

    threadgroup float tg_logits[128];
    for (uint r = sg; r < 128u; r += 8u) {
        float acc = 0.0f;
        #pragma unroll
        for (uint it = 0u; it < 2u; ++it) {
            const uint g = it * 8u + gl;
            const size_t woff = (size_t)r * 512u + (size_t)g * 32u + (size_t)sub * 8u;
            const uint2 wd = *((const device uint2*)(w + woff));
            const float sc = float(scales[(size_t)r * 16u + g]);
            const float bi = float(biases[(size_t)r * 16u + g]);
            float d = float((wd.x >> 0) & 0xFu) * float(xa0[it][0]) + float((wd.x >> 4) & 0xFu) * float(xa0[it][1])
                    + float((wd.x >> 8) & 0xFu) * float(xa0[it][2]) + float((wd.x >> 12) & 0xFu) * float(xa0[it][3])
                    + float((wd.x >> 16) & 0xFu) * float(xa1[it][0]) + float((wd.x >> 20) & 0xFu) * float(xa1[it][1])
                    + float((wd.x >> 24) & 0xFu) * float(xa1[it][2]) + float((wd.x >> 28) & 0xFu) * float(xa1[it][3])
                    + float((wd.y >> 0) & 0xFu) * float(xa2[it][0]) + float((wd.y >> 4) & 0xFu) * float(xa2[it][1])
                    + float((wd.y >> 8) & 0xFu) * float(xa2[it][2]) + float((wd.y >> 12) & 0xFu) * float(xa2[it][3])
                    + float((wd.y >> 16) & 0xFu) * float(xa3[it][0]) + float((wd.y >> 20) & 0xFu) * float(xa3[it][1])
                    + float((wd.y >> 24) & 0xFu) * float(xa3[it][2]) + float((wd.y >> 28) & 0xFu) * float(xa3[it][3]);
            acc += d * sc + xsum[it] * bi;
        }
        const float sum_r = simd_sum(acc);
        if (lane == 0u) tg_logits[r] = float(bfloat(sum_r));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float max_l = tg_logits[0];
        for (uint e = 1u; e < 128u; ++e) max_l = max(max_l, tg_logits[e]);
        float probs[128];
        float sum_p = 0.0f;
        for (uint e = 0u; e < 128u; ++e) {
            probs[e] = metal::precise::exp(tg_logits[e] - max_l);
            sum_p += probs[e];
        }
        const float inv_p = 1.0f / sum_p;
        for (uint e = 0u; e < 128u; ++e) probs[e] *= inv_p;

        float top_sum = 0.0f;
        float vals[6];
        uint idxs[6];
        for (uint k = 0u; k < 6u; ++k) {
            uint best_i = 0u;
            float best_v = -1.0f;
            for (uint e = 0u; e < 128u; ++e) {
                if (probs[e] > best_v) {
                    best_v = probs[e];
                    best_i = e;
                }
            }
            idxs[k] = best_i;
            vals[k] = best_v;
            top_sum += best_v;
            probs[best_i] = -2.0f;
        }
        const float inv_top = 1.0f / top_sum;
        for (uint k = 0u; k < 6u; ++k) {
            top_idx[(size_t)b * 6u + k] = idxs[k];
            top_w[(size_t)b * 6u + k] = vals[k] * inv_top;
        }
    }
}

// TP5. Batched Talker Routed MoE Gate+Up+SwiGLU: Grid (48, 6, B), TG (128, 1, 1).
kernel void talker_moe_gu_swiglu_q4_batch(
    const device bfloat* x [[buffer(0)]],
    const device uint* top_idx [[buffer(1)]],
    const device uchar* w_gu [[buffer(2)]],
    const device bfloat* sc_gu [[buffer(3)]],
    const device bfloat* bs_gu [[buffer(4)]],
    device bfloat* mid [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint slot = tgid.y;
    const uint b = tgid.z;
    const uint e = top_idx[(size_t)b * 6u + slot];
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint col_base = tgid.x * 8u + sg * 2u;
    const uint gl = lane >> 2u;
    const uint sub = lane & 3u;
    const device bfloat* xb = x + (size_t)b * 1024u;

    float ag[2] = {0.0f, 0.0f};
    float au[2] = {0.0f, 0.0f};
    for (uint it = 0u; it < 2u; ++it) {
        const uint g = it * 8u + gl;
        const uint k0 = g * 64u + sub * 16u;
        const bfloat4 a0 = *((const device bfloat4*)(xb + k0 + 0u));
        const bfloat4 a1 = *((const device bfloat4*)(xb + k0 + 4u));
        const bfloat4 a2 = *((const device bfloat4*)(xb + k0 + 8u));
        const bfloat4 a3 = *((const device bfloat4*)(xb + k0 + 12u));
        const float xs = (float(a0[0]) + float(a0[1]) + float(a0[2]) + float(a0[3]))
                       + (float(a1[0]) + float(a1[1]) + float(a1[2]) + float(a1[3]))
                       + (float(a2[0]) + float(a2[1]) + float(a2[2]) + float(a2[3]))
                       + (float(a3[0]) + float(a3[1]) + float(a3[2]) + float(a3[3]));
        const size_t woff = (size_t)g * 32u + (size_t)sub * 8u;
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const size_t rg = (size_t)e * 768u + (size_t)(col_base + r);
            const size_t ru = rg + 384u;
            {
                const uint2 wd = *((const device uint2*)(w_gu + rg * 512u + woff));
                const float sc = float(sc_gu[rg * 16u + g]);
                const float bi = float(bs_gu[rg * 16u + g]);
                float d = float((wd.x >> 0) & 0xFu) * float(a0[0]) + float((wd.x >> 4) & 0xFu) * float(a0[1])
                        + float((wd.x >> 8) & 0xFu) * float(a0[2]) + float((wd.x >> 12) & 0xFu) * float(a0[3])
                        + float((wd.x >> 16) & 0xFu) * float(a1[0]) + float((wd.x >> 20) & 0xFu) * float(a1[1])
                        + float((wd.x >> 24) & 0xFu) * float(a1[2]) + float((wd.x >> 28) & 0xFu) * float(a1[3])
                        + float((wd.y >> 0) & 0xFu) * float(a2[0]) + float((wd.y >> 4) & 0xFu) * float(a2[1])
                        + float((wd.y >> 8) & 0xFu) * float(a2[2]) + float((wd.y >> 12) & 0xFu) * float(a2[3])
                        + float((wd.y >> 16) & 0xFu) * float(a3[0]) + float((wd.y >> 20) & 0xFu) * float(a3[1])
                        + float((wd.y >> 24) & 0xFu) * float(a3[2]) + float((wd.y >> 28) & 0xFu) * float(a3[3]);
                ag[r] += d * sc + xs * bi;
            }
            {
                const uint2 wd = *((const device uint2*)(w_gu + ru * 512u + woff));
                const float sc = float(sc_gu[ru * 16u + g]);
                const float bi = float(bs_gu[ru * 16u + g]);
                float d = float((wd.x >> 0) & 0xFu) * float(a0[0]) + float((wd.x >> 4) & 0xFu) * float(a0[1])
                        + float((wd.x >> 8) & 0xFu) * float(a0[2]) + float((wd.x >> 12) & 0xFu) * float(a0[3])
                        + float((wd.x >> 16) & 0xFu) * float(a1[0]) + float((wd.x >> 20) & 0xFu) * float(a1[1])
                        + float((wd.x >> 24) & 0xFu) * float(a1[2]) + float((wd.x >> 28) & 0xFu) * float(a1[3])
                        + float((wd.y >> 0) & 0xFu) * float(a2[0]) + float((wd.y >> 4) & 0xFu) * float(a2[1])
                        + float((wd.y >> 8) & 0xFu) * float(a2[2]) + float((wd.y >> 12) & 0xFu) * float(a2[3])
                        + float((wd.y >> 16) & 0xFu) * float(a3[0]) + float((wd.y >> 20) & 0xFu) * float(a3[1])
                        + float((wd.y >> 24) & 0xFu) * float(a3[2]) + float((wd.y >> 28) & 0xFu) * float(a3[3]);
                au[r] += d * sc + xs * bi;
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const float sg_v = simd_sum(ag[r]);
        const float su_v = simd_sum(au[r]);
        if (lane == 0u) {
            const bfloat ga = bfloat(sg_v / (1.0f + metal::precise::exp(-sg_v)));
            mid[((size_t)b * 6u + (size_t)slot) * 384u + (size_t)(col_base + r)] = bfloat(float(ga) * float(bfloat(su_v)));
        }
    }
}

// TP6. Batched Talker Shared Expert Gate+Up+SwiGLU: Grid (96, B, 1), TG (128, 1, 1).
kernel void talker_shared_gu_swiglu_q4_batch(
    const device bfloat* x [[buffer(0)]],
    const device uchar* w_gu [[buffer(1)]],
    const device bfloat* sc_gu [[buffer(2)]],
    const device bfloat* bs_gu [[buffer(3)]],
    device bfloat* sh_mid [[buffer(4)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint b = tgid.y;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint col_base = tgid.x * 8u + sg * 2u;
    const uint gl = lane >> 2u;
    const uint sub = lane & 3u;
    const device bfloat* xb = x + (size_t)b * 1024u;

    float ag[2] = {0.0f, 0.0f};
    float au[2] = {0.0f, 0.0f};
    for (uint it = 0u; it < 2u; ++it) {
        const uint g = it * 8u + gl;
        const uint k0 = g * 64u + sub * 16u;
        const bfloat4 a0 = *((const device bfloat4*)(xb + k0 + 0u));
        const bfloat4 a1 = *((const device bfloat4*)(xb + k0 + 4u));
        const bfloat4 a2 = *((const device bfloat4*)(xb + k0 + 8u));
        const bfloat4 a3 = *((const device bfloat4*)(xb + k0 + 12u));
        const float xs = (float(a0[0]) + float(a0[1]) + float(a0[2]) + float(a0[3]))
                       + (float(a1[0]) + float(a1[1]) + float(a1[2]) + float(a1[3]))
                       + (float(a2[0]) + float(a2[1]) + float(a2[2]) + float(a2[3]))
                       + (float(a3[0]) + float(a3[1]) + float(a3[2]) + float(a3[3]));
        const size_t woff = (size_t)g * 32u + (size_t)sub * 8u;
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const size_t rg = (size_t)(col_base + r);
            const size_t ru = rg + 768u;
            {
                const uint2 wd = *((const device uint2*)(w_gu + rg * 512u + woff));
                const float sc = float(sc_gu[rg * 16u + g]);
                const float bi = float(bs_gu[rg * 16u + g]);
                float d = float((wd.x >> 0) & 0xFu) * float(a0[0]) + float((wd.x >> 4) & 0xFu) * float(a0[1])
                        + float((wd.x >> 8) & 0xFu) * float(a0[2]) + float((wd.x >> 12) & 0xFu) * float(a0[3])
                        + float((wd.x >> 16) & 0xFu) * float(a1[0]) + float((wd.x >> 20) & 0xFu) * float(a1[1])
                        + float((wd.x >> 24) & 0xFu) * float(a1[2]) + float((wd.x >> 28) & 0xFu) * float(a1[3])
                        + float((wd.y >> 0) & 0xFu) * float(a2[0]) + float((wd.y >> 4) & 0xFu) * float(a2[1])
                        + float((wd.y >> 8) & 0xFu) * float(a2[2]) + float((wd.y >> 12) & 0xFu) * float(a2[3])
                        + float((wd.y >> 16) & 0xFu) * float(a3[0]) + float((wd.y >> 20) & 0xFu) * float(a3[1])
                        + float((wd.y >> 24) & 0xFu) * float(a3[2]) + float((wd.y >> 28) & 0xFu) * float(a3[3]);
                ag[r] += d * sc + xs * bi;
            }
            {
                const uint2 wd = *((const device uint2*)(w_gu + ru * 512u + woff));
                const float sc = float(sc_gu[ru * 16u + g]);
                const float bi = float(bs_gu[ru * 16u + g]);
                float d = float((wd.x >> 0) & 0xFu) * float(a0[0]) + float((wd.x >> 4) & 0xFu) * float(a0[1])
                        + float((wd.x >> 8) & 0xFu) * float(a0[2]) + float((wd.x >> 12) & 0xFu) * float(a0[3])
                        + float((wd.x >> 16) & 0xFu) * float(a1[0]) + float((wd.x >> 20) & 0xFu) * float(a1[1])
                        + float((wd.x >> 24) & 0xFu) * float(a1[2]) + float((wd.x >> 28) & 0xFu) * float(a1[3])
                        + float((wd.y >> 0) & 0xFu) * float(a2[0]) + float((wd.y >> 4) & 0xFu) * float(a2[1])
                        + float((wd.y >> 8) & 0xFu) * float(a2[2]) + float((wd.y >> 12) & 0xFu) * float(a2[3])
                        + float((wd.y >> 16) & 0xFu) * float(a3[0]) + float((wd.y >> 20) & 0xFu) * float(a3[1])
                        + float((wd.y >> 24) & 0xFu) * float(a3[2]) + float((wd.y >> 28) & 0xFu) * float(a3[3]);
                au[r] += d * sc + xs * bi;
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const float sg_v = simd_sum(ag[r]);
        const float su_v = simd_sum(au[r]);
        if (lane == 0u) {
            const bfloat ga = bfloat(sg_v / (1.0f + metal::precise::exp(-sg_v)));
            sh_mid[(size_t)b * 768u + (size_t)(col_base + r)] = bfloat(float(ga) * float(bfloat(su_v)));
        }
    }
}

// TP7. Batched Talker MoE Down + Shared Down + Residual Add into h_io [B, 1024].
// Grid: (128, B, 1), TG: (128, 1, 1).
kernel void talker_moe_shared_down_combine_q4_batch(
    const device bfloat* mid [[buffer(0)]],
    const device uint* top_idx [[buffer(1)]],
    const device float* top_w [[buffer(2)]],
    const device uchar* w_d [[buffer(3)]],
    const device bfloat* sc_d [[buffer(4)]],
    const device bfloat* bs_d [[buffer(5)]],
    const device bfloat* sh_mid [[buffer(6)]],
    const device float* sh_gate [[buffer(7)]],
    const device uchar* sh_w_d [[buffer(8)]],
    const device bfloat* sh_sc_d [[buffer(9)]],
    const device bfloat* sh_bs_d [[buffer(10)]],
    device bfloat* h_io [[buffer(11)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint b = tgid.y;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint col0 = tgid.x * 8u + sg * 2u;

    const bool act_r = (lane < 12u);
    const uint gr = lane >> 1u;
    const uint hr = lane & 1u;
    const uint k0r = gr * 64u + hr * 32u;
    const size_t woff_r = (size_t)gr * 32u + (size_t)hr * 16u;

    float total0 = 0.0f;
    float total1 = 0.0f;
    for (uint slot = 0u; slot < 6u; ++slot) {
        const uint e = top_idx[(size_t)b * 6u + slot];
        const float w_slot = top_w[(size_t)b * 6u + slot];
        float p0 = 0.0f, p1 = 0.0f;
        if (act_r) {
            const device bfloat* xr = mid + ((size_t)b * 6u + (size_t)slot) * 384u + k0r;
            const bfloat4 a0 = *((const device bfloat4*)(xr + 0u));
            const bfloat4 a1 = *((const device bfloat4*)(xr + 4u));
            const bfloat4 a2 = *((const device bfloat4*)(xr + 8u));
            const bfloat4 a3 = *((const device bfloat4*)(xr + 12u));
            const bfloat4 a4 = *((const device bfloat4*)(xr + 16u));
            const bfloat4 a5 = *((const device bfloat4*)(xr + 20u));
            const bfloat4 a6 = *((const device bfloat4*)(xr + 24u));
            const bfloat4 a7 = *((const device bfloat4*)(xr + 28u));
            const float xs = (float(a0[0]) + float(a0[1]) + float(a0[2]) + float(a0[3]))
                           + (float(a1[0]) + float(a1[1]) + float(a1[2]) + float(a1[3]))
                           + (float(a2[0]) + float(a2[1]) + float(a2[2]) + float(a2[3]))
                           + (float(a3[0]) + float(a3[1]) + float(a3[2]) + float(a3[3]))
                           + (float(a4[0]) + float(a4[1]) + float(a4[2]) + float(a4[3]))
                           + (float(a5[0]) + float(a5[1]) + float(a5[2]) + float(a5[3]))
                           + (float(a6[0]) + float(a6[1]) + float(a6[2]) + float(a6[3]))
                           + (float(a7[0]) + float(a7[1]) + float(a7[2]) + float(a7[3]));
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                const size_t row = (size_t)e * 1024u + (size_t)(col0 + r);
                const uint4 wd = *((const device uint4*)(w_d + row * 192u + woff_r));
                const float sc = float(sc_d[row * 6u + gr]);
                const float bi = float(bs_d[row * 6u + gr]);
                float d = float((wd.x >> 0) & 0xFu) * float(a0[0]) + float((wd.x >> 4) & 0xFu) * float(a0[1])
                        + float((wd.x >> 8) & 0xFu) * float(a0[2]) + float((wd.x >> 12) & 0xFu) * float(a0[3])
                        + float((wd.x >> 16) & 0xFu) * float(a1[0]) + float((wd.x >> 20) & 0xFu) * float(a1[1])
                        + float((wd.x >> 24) & 0xFu) * float(a1[2]) + float((wd.x >> 28) & 0xFu) * float(a1[3])
                        + float((wd.y >> 0) & 0xFu) * float(a2[0]) + float((wd.y >> 4) & 0xFu) * float(a2[1])
                        + float((wd.y >> 8) & 0xFu) * float(a2[2]) + float((wd.y >> 12) & 0xFu) * float(a2[3])
                        + float((wd.y >> 16) & 0xFu) * float(a3[0]) + float((wd.y >> 20) & 0xFu) * float(a3[1])
                        + float((wd.y >> 24) & 0xFu) * float(a3[2]) + float((wd.y >> 28) & 0xFu) * float(a3[3])
                        + float((wd.z >> 0) & 0xFu) * float(a4[0]) + float((wd.z >> 4) & 0xFu) * float(a4[1])
                        + float((wd.z >> 8) & 0xFu) * float(a4[2]) + float((wd.z >> 12) & 0xFu) * float(a4[3])
                        + float((wd.z >> 16) & 0xFu) * float(a5[0]) + float((wd.z >> 20) & 0xFu) * float(a5[1])
                        + float((wd.z >> 24) & 0xFu) * float(a5[2]) + float((wd.z >> 28) & 0xFu) * float(a5[3])
                        + float((wd.w >> 0) & 0xFu) * float(a6[0]) + float((wd.w >> 4) & 0xFu) * float(a6[1])
                        + float((wd.w >> 8) & 0xFu) * float(a6[2]) + float((wd.w >> 12) & 0xFu) * float(a6[3])
                        + float((wd.w >> 16) & 0xFu) * float(a7[0]) + float((wd.w >> 20) & 0xFu) * float(a7[1])
                        + float((wd.w >> 24) & 0xFu) * float(a7[2]) + float((wd.w >> 28) & 0xFu) * float(a7[3]);
                if (r == 0u) p0 = d * sc + xs * bi;
                else         p1 = d * sc + xs * bi;
            }
        }
        total0 += float(bfloat(simd_sum(p0))) * w_slot;
        total1 += float(bfloat(simd_sum(p1))) * w_slot;
    }

    const bool act_s = (lane < 24u);
    const uint gs = lane >> 1u;
    const uint hs = lane & 1u;
    const uint k0s = gs * 64u + hs * 32u;
    const size_t woff_s = (size_t)gs * 32u + (size_t)hs * 16u;
    float sp0 = 0.0f, sp1 = 0.0f;
    if (act_s) {
        const device bfloat* xs_ptr = sh_mid + (size_t)b * 768u + k0s;
        const bfloat4 a0 = *((const device bfloat4*)(xs_ptr + 0u));
        const bfloat4 a1 = *((const device bfloat4*)(xs_ptr + 4u));
        const bfloat4 a2 = *((const device bfloat4*)(xs_ptr + 8u));
        const bfloat4 a3 = *((const device bfloat4*)(xs_ptr + 12u));
        const bfloat4 a4 = *((const device bfloat4*)(xs_ptr + 16u));
        const bfloat4 a5 = *((const device bfloat4*)(xs_ptr + 20u));
        const bfloat4 a6 = *((const device bfloat4*)(xs_ptr + 24u));
        const bfloat4 a7 = *((const device bfloat4*)(xs_ptr + 28u));
        const float xs = (float(a0[0]) + float(a0[1]) + float(a0[2]) + float(a0[3]))
                       + (float(a1[0]) + float(a1[1]) + float(a1[2]) + float(a1[3]))
                       + (float(a2[0]) + float(a2[1]) + float(a2[2]) + float(a2[3]))
                       + (float(a3[0]) + float(a3[1]) + float(a3[2]) + float(a3[3]))
                       + (float(a4[0]) + float(a4[1]) + float(a4[2]) + float(a4[3]))
                       + (float(a5[0]) + float(a5[1]) + float(a5[2]) + float(a5[3]))
                       + (float(a6[0]) + float(a6[1]) + float(a6[2]) + float(a6[3]))
                       + (float(a7[0]) + float(a7[1]) + float(a7[2]) + float(a7[3]));
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const size_t row = (size_t)(col0 + r);
            const uint4 wd = *((const device uint4*)(sh_w_d + row * 384u + woff_s));
            const float sc = float(sh_sc_d[row * 12u + gs]);
            const float bi = float(sh_bs_d[row * 12u + gs]);
            float d = float((wd.x >> 0) & 0xFu) * float(a0[0]) + float((wd.x >> 4) & 0xFu) * float(a0[1])
                    + float((wd.x >> 8) & 0xFu) * float(a0[2]) + float((wd.x >> 12) & 0xFu) * float(a0[3])
                    + float((wd.x >> 16) & 0xFu) * float(a1[0]) + float((wd.x >> 20) & 0xFu) * float(a1[1])
                    + float((wd.x >> 24) & 0xFu) * float(a1[2]) + float((wd.x >> 28) & 0xFu) * float(a1[3])
                    + float((wd.y >> 0) & 0xFu) * float(a2[0]) + float((wd.y >> 4) & 0xFu) * float(a2[1])
                    + float((wd.y >> 8) & 0xFu) * float(a2[2]) + float((wd.y >> 12) & 0xFu) * float(a2[3])
                    + float((wd.y >> 16) & 0xFu) * float(a3[0]) + float((wd.y >> 20) & 0xFu) * float(a3[1])
                    + float((wd.y >> 24) & 0xFu) * float(a3[2]) + float((wd.y >> 28) & 0xFu) * float(a3[3])
                    + float((wd.z >> 0) & 0xFu) * float(a4[0]) + float((wd.z >> 4) & 0xFu) * float(a4[1])
                    + float((wd.z >> 8) & 0xFu) * float(a4[2]) + float((wd.z >> 12) & 0xFu) * float(a4[3])
                    + float((wd.z >> 16) & 0xFu) * float(a5[0]) + float((wd.z >> 20) & 0xFu) * float(a5[1])
                    + float((wd.z >> 24) & 0xFu) * float(a5[2]) + float((wd.z >> 28) & 0xFu) * float(a5[3])
                    + float((wd.w >> 0) & 0xFu) * float(a6[0]) + float((wd.w >> 4) & 0xFu) * float(a6[1])
                    + float((wd.w >> 8) & 0xFu) * float(a6[2]) + float((wd.w >> 12) & 0xFu) * float(a6[3])
                    + float((wd.w >> 16) & 0xFu) * float(a7[0]) + float((wd.w >> 20) & 0xFu) * float(a7[1])
                    + float((wd.w >> 24) & 0xFu) * float(a7[2]) + float((wd.w >> 28) & 0xFu) * float(a7[3]);
            if (r == 0u) sp0 = d * sc + xs * bi;
            else         sp1 = d * sc + xs * bi;
        }
    }
    const float sh_v0 = float(bfloat(simd_sum(sp0))) * sh_gate[b];
    const float sh_v1 = float(bfloat(simd_sum(sp1))) * sh_gate[b];
    if (lane == 0u) {
        device bfloat* hb = h_io + (size_t)b * 1024u;
        hb[col0]      = bfloat(float(hb[col0]) + float(bfloat(total0)) + float(bfloat(sh_v0)));
        hb[col0 + 1u] = bfloat(float(hb[col0 + 1u]) + float(bfloat(total1)) + float(bfloat(sh_v1)));
    }
}
