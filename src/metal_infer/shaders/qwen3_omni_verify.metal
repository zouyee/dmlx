// Preamble (metal_stdlib, dmlx_sigmoid, dmlx_silu, dmlx_tg_sum, dmlx_wht128_tg,
// dmlx_tg_absmax128, dmlx_moe_*_prefill_tpl) is prepended by dmlx_compile_library().

static inline float omni_sum4(float4 v) { return (v.x + v.y) + (v.z + v.w); }

// ---------------------------------------------------------------------------
// 1. Embedding & RMSNorm (Thinker H=2048 & Talker H=1024, single & batched)
// ---------------------------------------------------------------------------
inline void omni_embed_q4_impl(
    const device uint* w, const device bfloat* scales, const device bfloat* biases,
    device bfloat* out, uint token_id, uint tid
) {
    const uint g = tid >> 3u;
    const uint word = w[(size_t)token_id * 256u + tid];
    const float sc = float(scales[(size_t)token_id * 32u + g]);
    const float bi = float(biases[(size_t)token_id * 32u + g]);
    const uint base = tid * 8u;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) out[base + i] = bfloat(float((word >> (i * 4u)) & 0xFu) * sc + bi);
}

kernel void omni_embed_q4(
    const device uint* w [[buffer(0)]], const device bfloat* scales [[buffer(1)]],
    const device bfloat* biases [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant uint& token_id [[buffer(4)]], uint3 tid3 [[thread_position_in_threadgroup]])
{
    omni_embed_q4_impl(w, scales, biases, out, token_id, tid3.x);
}

kernel void omni_embed_q4_batch(
    const device uint* w [[buffer(0)]], const device bfloat* scales [[buffer(1)]],
    const device bfloat* biases [[buffer(2)]], device bfloat* out [[buffer(3)]],
    const device uint* token_ids [[buffer(4)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    omni_embed_q4_impl(w, scales, biases, out + (size_t)tgid.y * 2048u, token_ids[tgid.y], tid3.x);
}

template <uint H, bool BATCHED>
kernel void omni_rmsnorm_tpl(
    const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]], constant float& eps [[buffer(3)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const size_t row_off = BATCHED ? ((size_t)tgid.y * H) : 0u;
    const device bfloat4* x4 = (const device bfloat4*)(x + row_off);
    const device bfloat4* w4 = (const device bfloat4*)w;
    device bfloat4* o4 = (device bfloat4*)(out + row_off);
    const float4 f0 = float4(x4[tid]);
    const float4 f1 = (H == 2048u) ? float4(x4[tid + 256u]) : float4(0.0f);
    threadgroup float shared[8];
    const float inv_rms = dmlx_tg_rmsnorm_inv256((H == 2048u) ? (dot(f0, f0) + dot(f1, f1)) : dot(f0, f0), 1.0f / float(H), eps, shared, tid);
    o4[tid] = bfloat4(float4(bfloat4(f0 * inv_rms)) * float4(w4[tid]));
    if (H == 2048u) o4[tid + 256u] = bfloat4(float4(bfloat4(f1 * inv_rms)) * float4(w4[tid + 256u]));
}

template [[host_name("omni_rmsnorm")]]
kernel void omni_rmsnorm_tpl<2048u, false>(const device bfloat*, const device bfloat*, device bfloat*, constant float&, uint3, uint3);
template [[host_name("omni_rmsnorm_batch")]]
kernel void omni_rmsnorm_tpl<2048u, true>(const device bfloat*, const device bfloat*, device bfloat*, constant float&, uint3, uint3);
template [[host_name("talker_rmsnorm")]]
kernel void omni_rmsnorm_tpl<1024u, false>(const device bfloat*, const device bfloat*, device bfloat*, constant float&, uint3, uint3);
template [[host_name("talker_rmsnorm_batch")]]
kernel void omni_rmsnorm_tpl<1024u, true>(const device bfloat*, const device bfloat*, device bfloat*, constant float&, uint3, uint3);

// ---------------------------------------------------------------------------
// 2. General Q4 GEMV (single & weight-sharing B<=8 batched)
// ---------------------------------------------------------------------------
template <bool BATCH>
inline void omni_q4_gemv_impl(
    const device bfloat* x, const device uchar* w, const device bfloat* scales, const device bfloat* biases,
    device bfloat* out, uint K, uint N, uint add_res, uint B, uint tid, uint3 tgid
) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    const uint b0 = BATCH ? (tgid.y * 8u) : 0u;
    if (BATCH && b0 >= B) return;
    const uint b_cnt = BATCH ? min(8u, B - b0) : 1u;
    const uint row0 = tgid.x * 8u + sg * 2u;
    if (row0 >= N) return;

    const uint num_groups = K >> 6u;
    const uint n_iters = num_groups >> 3u;
    const size_t row_bytes = (size_t)(K >> 1u);
    const uint gl = lane >> 2u, sub = lane & 3u;

    float acc0[8] = {0,0,0,0,0,0,0,0}, acc1[8] = {0,0,0,0,0,0,0,0};
    for (uint it = 0u; it < n_iters; ++it) {
        const uint g = it * 8u + gl;
        const uint k0 = g * 64u + sub * 16u;
        const size_t woff = (size_t)g * 32u + (size_t)sub * 8u;
        const uint2 wd0 = *((const device uint2*)(w + (size_t)row0 * row_bytes + woff));
        const float sc0 = float(scales[(size_t)row0 * num_groups + g]);
        const float bi0 = float(biases[(size_t)row0 * num_groups + g]);
        const size_t r1 = (size_t)(row0 + 1u);
        const uint2 wd1 = *((const device uint2*)(w + r1 * row_bytes + woff));
        const float sc1 = float(scales[r1 * num_groups + g]);
        const float bi1 = float(biases[r1 * num_groups + g]);
        for (uint b = 0u; b < b_cnt; ++b) {
            const device bfloat4* xb = (const device bfloat4*)(x + (size_t)(b0 + b) * K + k0);
            const float4 a0 = float4(xb[0]), a1 = float4(xb[1]), a2 = float4(xb[2]), a3 = float4(xb[3]);
            const float xs = omni_sum4((a0 + a1) + (a2 + a3));
            acc0[b] += dmlx_q4_dot16_half2(wd0, a0, a1, a2, a3) * sc0 + xs * bi0;
            acc1[b] += dmlx_q4_dot16_half2(wd1, a0, a1, a2, a3) * sc1 + xs * bi1;
        }
    }
    for (uint b = 0u; b < b_cnt; ++b) {
        const float s0 = simd_sum(acc0[b]), s1 = simd_sum(acc1[b]);
        if (lane == 0u) {
            device bfloat* ob = out + (size_t)(b0 + b) * N;
            if (add_res != 0u) {
                ob[row0] = bfloat(float(ob[row0]) + s0);
                ob[row0 + 1u] = bfloat(float(ob[row0 + 1u]) + s1);
            } else {
                ob[row0] = bfloat(s0);
                ob[row0 + 1u] = bfloat(s1);
            }
        }
    }
}

kernel void omni_q4_gemv(
    const device bfloat* x [[buffer(0)]], const device uchar* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant uint& K [[buffer(5)]],
    constant uint& N [[buffer(6)]], constant uint& add_res [[buffer(7)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    omni_q4_gemv_impl<false>(x, w, scales, biases, out, K, N, add_res, 1u, tid3.x, tgid);
}

kernel void omni_q4_gemv_batch(
    const device bfloat* x [[buffer(0)]], const device uchar* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant uint* params [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    omni_q4_gemv_impl<true>(x, w, scales, biases, out, params[0], params[1], params[2], params[3], tid3.x, tgid);
}

// ---------------------------------------------------------------------------
// 3. Unified QK-Norm + RoPE / MRoPE + BF16/Paged-HQ8 KV Write
// ---------------------------------------------------------------------------
struct OmniQkTg { float red[4]; float buf[128]; };

inline void omni_qk_norm_rope_impl(
    const device bfloat* q_src, const device bfloat* k_src, const device bfloat* v_src,
    const device bfloat* q_norm, const device bfloat* k_norm,
    device bfloat* q_out,
    device bfloat* k_slab, device bfloat* v_slab,
    threadgroup OmniQkTg& tg,
    bool is_q, uint head, size_t bf_kv_off,
    float cos_v, float sin_v, float eps, uint tid
) {
    const float raw = float(is_q ? q_src[tid] : k_src[tid]);
    const float sq = simd_sum(raw * raw);
    if ((tid & 31u) == 0u) tg.red[tid >> 5u] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = rsqrt((tg.red[0] + tg.red[1] + tg.red[2] + tg.red[3]) / 128.0f + eps);
    const float nw = float(is_q ? q_norm[tid] : k_norm[tid]);
    tg.buf[tid] = float(bfloat(float(bfloat(raw * inv_rms)) * nw));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pair_idx = tid & 63u;
    const float x0 = tg.buf[pair_idx], x1 = tg.buf[pair_idx + 64u];
    const float rot = (tid < 64u) ? (x0 * cos_v - x1 * sin_v) : (x1 * cos_v + x0 * sin_v);

    if (is_q) {
        q_out[head * 128u + tid] = bfloat(rot);
    } else {
        k_slab[bf_kv_off + tid] = bfloat(rot);
        v_slab[bf_kv_off + tid] = v_src[tid];
    }
}

static inline float2 omni_rope_cs(int rope_pos, const device ulong* rope_turns, uint tid) {
    const uint abs_p = (rope_pos < 0) ? uint(-rope_pos) : uint(rope_pos);
    const float ang = dmlx_rope_angle_q64(abs_p, rope_turns[tid & 63u]);
    float c;
    const float s = metal::precise::sincos(ang, c);
    return (rope_pos < 0) ? float2(c, -s) : float2(c, s);
}

kernel void omni_qk_norm_rope_kvwrite(
    const device bfloat* qkv [[buffer(0)]], const device bfloat* q_norm [[buffer(1)]],
    const device bfloat* k_norm [[buffer(2)]], device bfloat* q_out [[buffer(3)]],
    device bfloat* k_slab [[buffer(4)]], device bfloat* v_slab [[buffer(5)]],
    constant uint& pos [[buffer(6)]], constant uint& kv_cap [[buffer(7)]],
    const device ulong* rope_turns [[buffer(8)]], constant float& eps [[buffer(9)]],
    constant int& rope_pos [[buffer(10)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    threadgroup OmniQkTg tg;
    const bool is_q = (tgid.x < 32u);
    const uint head = is_q ? tgid.x : (tgid.x - 32u);
    const float2 cs = omni_rope_cs(rope_pos, rope_turns, tid3.x);
    const size_t kv_off = ((size_t)head * (size_t)kv_cap + (size_t)pos) * 128u;
    omni_qk_norm_rope_impl(qkv + head * 128u, qkv + 4096u + head * 128u, qkv + 4608u + head * 128u,
        q_norm, k_norm, q_out, k_slab, v_slab,
        tg, is_q, head, kv_off, cs.x, cs.y, eps, tid3.x);
}

// QK-Norm + RoPE + WHT128 for PagedKvStore: outputs WHT-rotated Q `[B, 32, 128]`
// plus both spatial (`tail_{k,v}` at `dst_row0 + b`) and WHT-rotated (`tail_{k,v}_rot`
// at `rot_row0 + b`) token-major `[rows, 4, 128]` BF16 rows.
// Grid: (36, B, 1), TG: (128, 1, 1).
kernel void omni_qk_norm_rope_tail_hq8(
    const device bfloat* qkv [[buffer(0)]], const device bfloat* q_norm [[buffer(1)]],
    const device bfloat* k_norm [[buffer(2)]], device bfloat* q_out [[buffer(3)]],
    device bfloat* tail_k [[buffer(4)]], device bfloat* tail_v [[buffer(5)]],
    device bfloat* tail_k_rot [[buffer(6)]], device bfloat* tail_v_rot [[buffer(7)]],
    constant uint* params [[buffer(8)]], // [dst_row0, rot_row0, rope_pos_start_bits, rope_theta_bits, eps_bits]
    const device ulong* rope_turns [[buffer(9)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    threadgroup OmniQkTg tg;
    const uint tid = tid3.x;
    const uint b = tgid.y;
    const bool is_q = (tgid.x < 32u);
    const uint head = is_q ? tgid.x : (tgid.x - 32u);
    const device bfloat* qkv_b = qkv + (size_t)b * 5120u;
    const device bfloat* q_src = qkv_b + (size_t)head * 128u;
    const device bfloat* k_src = qkv_b + 4096u + (size_t)head * 128u;
    const device bfloat* v_src = qkv_b + 4608u + (size_t)head * 128u;

    const float eps = as_type<float>(params[4]);
    const float raw = float(is_q ? q_src[tid] : k_src[tid]);
    const float sq = simd_sum(raw * raw);
    if ((tid & 31u) == 0u) tg.red[tid >> 5u] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = rsqrt((tg.red[0] + tg.red[1] + tg.red[2] + tg.red[3]) / 128.0f + eps);
    const float nw = float(is_q ? q_norm[tid] : k_norm[tid]);
    tg.buf[tid] = float(bfloat(float(bfloat(raw * inv_rms)) * nw));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float2 cs = omni_rope_cs(int(params[2]) + int(b), rope_turns, tid);
    const uint pair_idx = tid & 63u;
    const float x0 = tg.buf[pair_idx], x1 = tg.buf[pair_idx + 64u];
    const float rot = (tid < 64u) ? (x0 * cs.x - x1 * cs.y) : (x1 * cs.x + x0 * cs.y);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_q) {
        tg.buf[tid] = rot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dmlx_wht128_tg(tg.buf, tid);
        q_out[(size_t)b * 4096u + (size_t)head * 128u + tid] = bfloat(tg.buf[tid]);
    } else {
        const size_t sp_off = ((size_t)(params[0] + b) * 4u + (size_t)head) * 128u + tid;
        const size_t rt_off = ((size_t)(params[1] + b) * 4u + (size_t)head) * 128u + tid;
        const bfloat kr = bfloat(rot);
        tail_k[sp_off] = kr;
        tg.buf[tid] = float(kr);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dmlx_wht128_tg(tg.buf, tid);
        tail_k_rot[rt_off] = bfloat(tg.buf[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bfloat vv = v_src[tid];
        tail_v[sp_off] = vv;
        tg.buf[tid] = float(vv);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dmlx_wht128_tg(tg.buf, tid);
        tail_v_rot[rt_off] = bfloat(tg.buf[tid]);
    }
}

template <bool PER_SEQ_KV>
kernel void omni_qk_norm_rope_kvwrite_multi_tpl(
    const device bfloat* qkv [[buffer(0)]], const device bfloat* q_norm [[buffer(1)]],
    const device bfloat* k_norm [[buffer(2)]], device bfloat* q_out [[buffer(3)]],
    device bfloat* k_slab [[buffer(4)]], device bfloat* v_slab [[buffer(5)]],
    const device int* positions [[buffer(6)]], const device int* rope_positions [[buffer(7)]],
    constant uint& kv_cap [[buffer(8)]], const device ulong* rope_turns [[buffer(9)]],
    constant float& eps [[buffer(10)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    threadgroup OmniQkTg tg;
    const uint b = tgid.y;
    const bool is_q = (tgid.x < 32u);
    const uint head = is_q ? tgid.x : (tgid.x - 32u);
    const device bfloat* qkv_b = qkv + (size_t)b * 5120u;
    const float2 cs = omni_rope_cs(rope_positions[b], rope_turns, tid3.x);
    const size_t h_idx = PER_SEQ_KV ? ((size_t)b * 4u + (size_t)head) : (size_t)head;
    const size_t kv_off = (h_idx * (size_t)kv_cap + (size_t)(uint)positions[b]) * 128u;
    omni_qk_norm_rope_impl(qkv_b + head * 128u, qkv_b + 4096u + head * 128u, qkv_b + 4608u + head * 128u,
        q_norm, k_norm, q_out + (size_t)b * 4096u, k_slab, v_slab,
        tg, is_q, head, kv_off, cs.x, cs.y, eps, tid3.x);
}

template [[host_name("omni_qk_norm_rope_kvwrite_batch")]]
kernel void omni_qk_norm_rope_kvwrite_multi_tpl<true>(const device bfloat*, const device bfloat*, const device bfloat*, device bfloat*, device bfloat*, device bfloat*, const device int*, const device int*, constant uint&, const device ulong*, constant float&, uint3, uint3);
template [[host_name("omni_qk_norm_rope_kvwrite_causal")]]
kernel void omni_qk_norm_rope_kvwrite_multi_tpl<false>(const device bfloat*, const device bfloat*, const device bfloat*, device bfloat*, device bfloat*, device bfloat*, const device int*, const device int*, constant uint&, const device ulong*, constant float&, uint3, uint3);

kernel void omni_qk_norm_rope_kvwrite_mrope(
    const device bfloat* qkv [[buffer(0)]], const device bfloat* q_norm [[buffer(1)]],
    const device bfloat* k_norm [[buffer(2)]], device bfloat* q_out [[buffer(3)]],
    device bfloat* k_slab [[buffer(4)]], device bfloat* v_slab [[buffer(5)]],
    const device int* positions [[buffer(6)]], const device float* mrope_cos [[buffer(7)]],
    const device float* mrope_sin [[buffer(8)]], constant uint& kv_cap [[buffer(9)]],
    constant float& eps [[buffer(10)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    threadgroup OmniQkTg tg;
    const uint b = tgid.y;
    const bool is_q = (tgid.x < 32u);
    const uint head = is_q ? tgid.x : (tgid.x - 32u);
    const device bfloat* qkv_b = qkv + (size_t)b * 5120u;
    const uint pair_idx = tid3.x & 63u;
    const size_t kv_off = ((size_t)head * (size_t)kv_cap + (size_t)(uint)positions[b]) * 128u;
    omni_qk_norm_rope_impl(qkv_b + head * 128u, qkv_b + 4096u + head * 128u, qkv_b + 4608u + head * 128u,
        q_norm, k_norm, q_out + (size_t)b * 4096u, k_slab, v_slab,
        tg, is_q, head, kv_off, mrope_cos[(size_t)b * 64u + pair_idx], mrope_sin[(size_t)b * 64u + pair_idx], eps, tid3.x);
}

template <bool CAUSAL>
kernel void talker_qk_norm_rope_kvwrite_tpl(
    const device bfloat* qkv [[buffer(0)]], const device bfloat* q_norm [[buffer(1)]],
    const device bfloat* k_norm [[buffer(2)]], device bfloat* q_out [[buffer(3)]],
    device bfloat* k_slab [[buffer(4)]], device bfloat* v_slab [[buffer(5)]],
    constant uint& base_pos [[buffer(6)]], constant uint& kv_cap [[buffer(7)]],
    const device ulong* rope_turns [[buffer(8)]], constant float& eps [[buffer(9)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    threadgroup OmniQkTg tg;
    const uint b = CAUSAL ? tgid.y : 0u;
    const uint pos = base_pos + b;
    const bool is_q = (tgid.x < 16u);
    const uint head = is_q ? tgid.x : (tgid.x - 16u);
    const device bfloat* qkv_b = qkv + (size_t)b * 2560u;
    const float2 cs = omni_rope_cs(int(pos), rope_turns, tid3.x);
    const size_t kv_off = ((size_t)head * (size_t)kv_cap + (size_t)pos) * 128u;
    omni_qk_norm_rope_impl(qkv_b + head * 128u, qkv_b + 2048u + head * 128u, qkv_b + 2304u + head * 128u,
        q_norm, k_norm, q_out + (size_t)b * 2048u, k_slab, v_slab,
        tg, is_q, head, kv_off, cs.x, cs.y, eps, tid3.x);
}

template [[host_name("talker_qk_norm_rope_kvwrite")]]
kernel void talker_qk_norm_rope_kvwrite_tpl<false>(const device bfloat*, const device bfloat*, const device bfloat*, device bfloat*, device bfloat*, device bfloat*, constant uint&, constant uint&, const device ulong*, constant float&, uint3, uint3);
template [[host_name("talker_qk_norm_rope_kvwrite_causal")]]
kernel void talker_qk_norm_rope_kvwrite_tpl<true>(const device bfloat*, const device bfloat*, const device bfloat*, device bfloat*, device bfloat*, device bfloat*, constant uint&, constant uint&, const device ulong*, constant float&, uint3, uint3);

kernel void cp_qk_norm_rope_kvwrite(
    const device bfloat* q_in [[buffer(0)]], const device bfloat* k_in [[buffer(1)]],
    const device bfloat* v_in [[buffer(2)]], const device bfloat* q_norm [[buffer(3)]],
    const device bfloat* k_norm [[buffer(4)]], device bfloat* q_out [[buffer(5)]],
    device bfloat* k_slab [[buffer(6)]], device bfloat* v_slab [[buffer(7)]],
    constant uint& pos [[buffer(8)]], const device ulong* rope_turns [[buffer(9)]],
    constant float& eps [[buffer(10)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    threadgroup OmniQkTg tg;
    const bool is_q = (tgid.x < 16u);
    const uint head = is_q ? tgid.x : (tgid.x - 16u);
    const float2 cs = omni_rope_cs(int(pos), rope_turns, tid3.x);
    const size_t kv_off = ((size_t)head * 32u + (size_t)pos) * 128u;
    omni_qk_norm_rope_impl(q_in + head * 128u, k_in + head * 128u, v_in + head * 128u,
        q_norm, k_norm, q_out, k_slab, v_slab,
        tg, is_q, head, kv_off, cs.x, cs.y, eps, tid3.x);
}

// ---------------------------------------------------------------------------
// 4. Unified BF16 GQA Attention (Thinker/Talker/CP, single/batch/causal)
// ---------------------------------------------------------------------------
struct OmniAttnTg { float m_sg[4]; float l_sg[4]; float4 acc_sg[4][32]; };

inline void omni_gqa_attn_impl(
    const device bfloat* q_vec,
    const device bfloat* k_head,
    const device bfloat* v_head,
    device bfloat* out_vec,
    threadgroup OmniAttnTg& tg,
    uint kv_start, uint kv_end, uint tid
) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    const float4 qv = float4(((const device bfloat4*)q_vec)[lane]) * 0.08838834764831845f;
    const device bfloat4* k_bf = (const device bfloat4*)k_head;
    const device bfloat4* v_bf = (const device bfloat4*)v_head;

    float m = -1e38f, l = 0.0f;
    float4 acc = float4(0.0f);
    for (uint t = kv_start + sg; t < kv_end; t += 4u) {
        const size_t off = (size_t)t * 32u + lane;
        const float score = simd_sum(dot(qv, float4(k_bf[off])));
        const float m_new = max(m, score);
        const float alpha = exp(m - m_new);
        const float p = exp(score - m_new);
        l = l * alpha + p;
        acc = acc * alpha + p * float4(v_bf[off]);
        m = m_new;
    }

    if (lane == 0u) { tg.m_sg[sg] = m; tg.l_sg[sg] = l; }
    tg.acc_sg[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float gm = max(max(tg.m_sg[0], tg.m_sg[1]), max(tg.m_sg[2], tg.m_sg[3]));
        const float w0 = (tg.l_sg[0] > 0.0f) ? exp(tg.m_sg[0] - gm) : 0.0f;
        const float w1 = (tg.l_sg[1] > 0.0f) ? exp(tg.m_sg[1] - gm) : 0.0f;
        const float w2 = (tg.l_sg[2] > 0.0f) ? exp(tg.m_sg[2] - gm) : 0.0f;
        const float w3 = (tg.l_sg[3] > 0.0f) ? exp(tg.m_sg[3] - gm) : 0.0f;
        const float gl = tg.l_sg[0] * w0 + tg.l_sg[1] * w1 + tg.l_sg[2] * w2 + tg.l_sg[3] * w3;
        const float inv_gl = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        const float4 gacc = (tg.acc_sg[0][lane] * w0 + tg.acc_sg[1][lane] * w1
                           + tg.acc_sg[2][lane] * w2 + tg.acc_sg[3][lane] * w3) * inv_gl;
        ((device bfloat4*)out_vec)[lane] = bfloat4(gacc);
    }
}

kernel void omni_gqa_decode_attn(
    const device bfloat* q_in [[buffer(0)]], const device bfloat* k_slab [[buffer(1)]],
    const device bfloat* v_slab [[buffer(2)]], device bfloat* attn_out [[buffer(3)]],
    constant uint& kv_len [[buffer(4)]], constant uint& kv_cap [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    threadgroup OmniAttnTg tg;
    const size_t hb = (size_t)(tgid.x >> 3u) * (size_t)kv_cap * 128u;
    omni_gqa_attn_impl(q_in + tgid.x * 128u, k_slab + hb, v_slab + hb,
        attn_out + tgid.x * 128u, tg, 0u, kv_len, tid3.x);
}

kernel void omni_gqa_decode_attn_batch(
    const device bfloat* q_in [[buffer(0)]], const device bfloat* k_slab [[buffer(1)]],
    const device bfloat* v_slab [[buffer(2)]], device bfloat* attn_out [[buffer(3)]],
    const device int* write_positions [[buffer(4)]], const device int* kv_starts [[buffer(5)]],
    constant uint& kv_cap [[buffer(6)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    threadgroup OmniAttnTg tg;
    const uint b = tgid.y;
    const size_t hb = ((size_t)b * 4u + (size_t)(tgid.x >> 3u)) * (size_t)kv_cap * 128u;
    const size_t qoff = (size_t)b * 4096u + tgid.x * 128u;
    omni_gqa_attn_impl(q_in + qoff, k_slab + hb, v_slab + hb,
        attn_out + qoff, tg, (uint)kv_starts[b], (uint)(write_positions[b] + 1), tid3.x);
}

kernel void omni_gqa_causal_attn(
    const device bfloat* q_in [[buffer(0)]], const device bfloat* k_slab [[buffer(1)]],
    const device bfloat* v_slab [[buffer(2)]], device bfloat* attn_out [[buffer(3)]],
    const device int* write_positions [[buffer(4)]], constant uint& kv_cap [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    threadgroup OmniAttnTg tg;
    const uint b = tgid.y;
    const size_t hb = (size_t)(tgid.x >> 3u) * (size_t)kv_cap * 128u;
    const size_t qoff = (size_t)b * 4096u + tgid.x * 128u;
    omni_gqa_attn_impl(q_in + qoff, k_slab + hb, v_slab + hb,
        attn_out + qoff, tg, 0u, (uint)(write_positions[b] + 1), tid3.x);
}

kernel void talker_gqa_causal_attn(
    const device bfloat* q_in [[buffer(0)]], const device bfloat* k_slab [[buffer(1)]],
    const device bfloat* v_slab [[buffer(2)]], device bfloat* attn_out [[buffer(3)]],
    constant uint& start_pos [[buffer(4)]], constant uint& kv_cap [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    threadgroup OmniAttnTg tg;
    const uint b = tgid.y;
    const size_t hb = (size_t)(tgid.x >> 3u) * (size_t)kv_cap * 128u;
    const size_t qoff = (size_t)b * 2048u + tgid.x * 128u;
    omni_gqa_attn_impl(q_in + qoff, k_slab + hb, v_slab + hb,
        attn_out + qoff, tg, 0u, start_pos + b + 1u, tid3.x);
}

kernel void cp_gqa2_attn(
    const device bfloat* q_in [[buffer(0)]], const device bfloat* k_slab [[buffer(1)]],
    const device bfloat* v_slab [[buffer(2)]], device bfloat* attn_out [[buffer(3)]],
    constant uint& kv_len [[buffer(4)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    threadgroup OmniAttnTg tg;
    const size_t hb = (size_t)(tgid.x >> 1u) * 32u * 128u;
    omni_gqa_attn_impl(q_in + tgid.x * 128u, k_slab + hb, v_slab + hb,
        attn_out + tgid.x * 128u, tg, 0u, kv_len, tid3.x);
}

// ---------------------------------------------------------------------------
// 5. Unified RMSNorm + Q4 Router Top-K + Optional Shared Gate (4 variants)
// ---------------------------------------------------------------------------
template <uint H, uint TOPK, bool HAS_SHARED_GATE, bool BATCHED>
inline void omni_router_impl(
    const device bfloat* h, const device bfloat* ln_w, device bfloat* normed_out,
    const device uchar* w, const device bfloat* scales, const device bfloat* biases,
    const device uchar* sh_g_w, const device bfloat* sh_g_sc, const device bfloat* sh_g_bi,
    device uint* top_idx, device float* top_w, device float* sh_gate_out,
    threadgroup float* shared, threadgroup bfloat* tg_x, threadgroup float* tg_logits,
    float eps, uint tid, uint b
) {
    constexpr uint NIT = H >> 9u; // 4 for H=2048, 2 for H=1024
    constexpr uint NGRP = H >> 6u;
    constexpr size_t RBYTES = H >> 1u;
    const uint sg = tid >> 5u, lane = tid & 31u;
    const size_t row_off = BATCHED ? ((size_t)b * H) : 0u;
    const device bfloat4* h4 = (const device bfloat4*)(h + row_off);
    const device bfloat4* w4 = (const device bfloat4*)ln_w;
    device bfloat4* o4 = (device bfloat4*)(normed_out + row_off);
    const float4 f0 = float4(h4[tid]);
    const float4 f1 = (H == 2048u) ? float4(h4[tid + 256u]) : float4(0.0f);
    const float inv_rms = dmlx_tg_rmsnorm_inv256((H == 2048u) ? (dot(f0, f0) + dot(f1, f1)) : dot(f0, f0), 1.0f / float(H), eps, shared, tid);

    threadgroup bfloat4* tgx4 = (threadgroup bfloat4*)tg_x;
    const bfloat4 n0 = bfloat4(float4(bfloat4(f0 * inv_rms)) * float4(w4[tid]));
    o4[tid] = n0; tgx4[tid] = n0;
    if (H == 2048u) {
        const bfloat4 n1 = bfloat4(float4(bfloat4(f1 * inv_rms)) * float4(w4[tid + 256u]));
        o4[tid + 256u] = n1; tgx4[tid + 256u] = n1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint gl = lane >> 2u, sub = lane & 3u;
    float4 xa0[NIT], xa1[NIT], xa2[NIT], xa3[NIT];
    float xsum[NIT];
    #pragma unroll
    for (uint it = 0u; it < NIT; ++it) {
        const threadgroup bfloat4* tp = (const threadgroup bfloat4*)(tg_x + (it * 8u + gl) * 64u + sub * 16u);
        xa0[it] = float4(tp[0]); xa1[it] = float4(tp[1]); xa2[it] = float4(tp[2]); xa3[it] = float4(tp[3]);
        xsum[it] = omni_sum4((xa0[it] + xa1[it]) + (xa2[it] + xa3[it]));
    }

    if (HAS_SHARED_GATE && sg == 0u) {
        float sh_acc = 0.0f;
        #pragma unroll
        for (uint it = 0u; it < NIT; ++it) {
            const uint g = it * 8u + gl;
            const uint2 wd = *((const device uint2*)(sh_g_w + (size_t)g * 32u + (size_t)sub * 8u));
            sh_acc += dmlx_q4_dot16_half2(wd, xa0[it], xa1[it], xa2[it], xa3[it]) * float(sh_g_sc[g]) + xsum[it] * float(sh_g_bi[g]);
        }
        const float sh_sum = simd_sum(sh_acc);
        if (lane == 0u) {
            const float gv = float(bfloat(sh_sum));
            sh_gate_out[BATCHED ? b : 0u] = float(bfloat(1.0f / (1.0f + exp(-gv))));
        }
    }

    for (uint r = sg; r < 128u; r += 8u) {
        float acc = 0.0f;
        #pragma unroll
        for (uint it = 0u; it < NIT; ++it) {
            const uint g = it * 8u + gl;
            const uint2 wd = *((const device uint2*)(w + (size_t)r * RBYTES + (size_t)g * 32u + (size_t)sub * 8u));
            acc += dmlx_q4_dot16_half2(wd, xa0[it], xa1[it], xa2[it], xa3[it]) * float(scales[(size_t)r * NGRP + g])
                 + xsum[it] * float(biases[(size_t)r * NGRP + g]);
        }
        const float val = simd_sum(acc);
        if (lane == 0u) tg_logits[r] = float(bfloat(val));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float vals[4];
        uint idxs[4];
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) { idxs[i] = lane + i * 32u; vals[i] = tg_logits[idxs[i]]; }
        float top_v[TOPK];
        uint top_i[TOPK];
        for (uint k = 0u; k < TOPK; ++k) {
            float lmax = -1e38f; uint lpos = 0u;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) { if (vals[i] > lmax) { lmax = vals[i]; lpos = i; } }
            const float gmax = simd_max(lmax);
            const uint winner = simd_min((lmax == gmax) ? idxs[lpos] : 0xFFFFFFFFu);
            top_v[k] = gmax; top_i[k] = winner;
            if (idxs[lpos] == winner) vals[lpos] = -1e38f;
        }
        const float e = (lane < TOPK) ? exp(top_v[lane] - top_v[0]) : 0.0f;
        const float denom = simd_sum(e);
        if (lane < TOPK) {
            const size_t dst = (BATCHED ? ((size_t)b * TOPK) : 0u) + lane;
            top_idx[dst] = top_i[lane];
            top_w[dst] = e / denom;
        }
    }
}

template <bool BATCHED>
kernel void omni_rmsnorm_router_q4_topk8_tpl(
    const device bfloat* h [[buffer(0)]], const device bfloat* ln_w [[buffer(1)]],
    device bfloat* normed_out [[buffer(2)]], const device uchar* w [[buffer(3)]],
    const device bfloat* scales [[buffer(4)]], const device bfloat* biases [[buffer(5)]],
    device uint* top_idx [[buffer(6)]], device float* top_w [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    threadgroup float shared[8], tg_logits[128];
    threadgroup bfloat tg_x[2048];
    omni_router_impl<2048u, 8u, false, BATCHED>(h, ln_w, normed_out, w, scales, biases,
        nullptr, nullptr, nullptr, top_idx, top_w, nullptr, shared, tg_x, tg_logits, eps, tid3.x, tgid.y);
}

template [[host_name("omni_rmsnorm_router_q4_topk8")]]
kernel void omni_rmsnorm_router_q4_topk8_tpl<false>(const device bfloat*, const device bfloat*, device bfloat*, const device uchar*, const device bfloat*, const device bfloat*, device uint*, device float*, constant float&, uint3, uint3);
template [[host_name("omni_rmsnorm_router_q4_topk8_batch")]]
kernel void omni_rmsnorm_router_q4_topk8_tpl<true>(const device bfloat*, const device bfloat*, device bfloat*, const device uchar*, const device bfloat*, const device bfloat*, device uint*, device float*, constant float&, uint3, uint3);

template <bool BATCHED>
kernel void talker_rmsnorm_router_q4_topk6_tpl(
    const device bfloat* h [[buffer(0)]], const device bfloat* ln_w [[buffer(1)]],
    device bfloat* normed_out [[buffer(2)]], const device uchar* w [[buffer(3)]],
    const device bfloat* scales [[buffer(4)]], const device bfloat* biases [[buffer(5)]],
    const device uchar* sh_g_w [[buffer(6)]], const device bfloat* sh_g_sc [[buffer(7)]],
    const device bfloat* sh_g_bi [[buffer(8)]], device uint* top_idx [[buffer(9)]],
    device float* top_w [[buffer(10)]], device float* sh_gate_out [[buffer(11)]],
    constant float& eps [[buffer(12)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    threadgroup float shared[8], tg_logits[128];
    threadgroup bfloat tg_x[1024];
    omni_router_impl<1024u, 6u, true, BATCHED>(h, ln_w, normed_out, w, scales, biases,
        sh_g_w, sh_g_sc, sh_g_bi, top_idx, top_w, sh_gate_out, shared, tg_x, tg_logits, eps, tid3.x, tgid.y);
}

template [[host_name("talker_rmsnorm_router_q4_topk6")]]
kernel void talker_rmsnorm_router_q4_topk6_tpl<false>(const device bfloat*, const device bfloat*, device bfloat*, const device uchar*, const device bfloat*, const device bfloat*, const device uchar*, const device bfloat*, const device bfloat*, device uint*, device float*, device float*, constant float&, uint3, uint3);
template [[host_name("talker_rmsnorm_router_q4_topk6_batch")]]
kernel void talker_rmsnorm_router_q4_topk6_tpl<true>(const device bfloat*, const device bfloat*, device bfloat*, const device uchar*, const device bfloat*, const device bfloat*, const device uchar*, const device bfloat*, const device bfloat*, device uint*, device float*, device float*, constant float&, uint3, uint3);

// ---------------------------------------------------------------------------
// 6. Unified MoE Gate+Up+SwiGLU (6 variants) & Down+Combine (4 variants)
// ---------------------------------------------------------------------------
template <uint H, uint INTER, uint TOPK, bool ROUTED, bool BATCHED, bool SINGLE_SLOT = false>
inline void omni_moe_gu_impl(
    const device bfloat* x, const device uint* top_idx,
    const device uchar* w_gu, const device bfloat* sc_gu, const device bfloat* bs_gu,
    device bfloat* mid, uint tid, uint3 tgid
) {
    constexpr uint NIT = H >> 9u;
    constexpr uint NGRP = H >> 6u;
    constexpr size_t RBYTES = H >> 1u;
    const uint b = BATCHED ? (ROUTED ? tgid.z : tgid.y) : 0u;
    const uint slot = ROUTED ? tgid.y : 0u;
    const uint e = (ROUTED && !SINGLE_SLOT) ? top_idx[(size_t)b * TOPK + slot] : 0u;
    const uint sg = tid >> 5u, lane = tid & 31u;
    const uint col_base = tgid.x * 8u + sg * 2u;
    const uint gl = lane >> 2u, sub = lane & 3u;
    const device bfloat* xb = x + (size_t)b * H;

    float ag[2] = {0.0f, 0.0f}, au[2] = {0.0f, 0.0f};
    for (uint it = 0u; it < NIT; ++it) {
        const uint g = it * 8u + gl;
        const device bfloat4* xp = (const device bfloat4*)(xb + g * 64u + sub * 16u);
        const float4 a0 = float4(xp[0]), a1 = float4(xp[1]), a2 = float4(xp[2]), a3 = float4(xp[3]);
        const float xs = omni_sum4((a0 + a1) + (a2 + a3));
        const size_t woff = (size_t)g * 32u + (size_t)sub * 8u;
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const size_t rg = ((ROUTED && !SINGLE_SLOT) ? ((size_t)e * (2u * INTER)) : 0u) + (size_t)(col_base + r);
            const size_t ru = rg + INTER;
            const uint2 wdg = *((const device uint2*)(w_gu + rg * RBYTES + woff));
            const uint2 wdu = *((const device uint2*)(w_gu + ru * RBYTES + woff));
            ag[r] += dmlx_q4_dot16_half2(wdg, a0, a1, a2, a3) * float(sc_gu[rg * NGRP + g]) + xs * float(bs_gu[rg * NGRP + g]);
            au[r] += dmlx_q4_dot16_half2(wdu, a0, a1, a2, a3) * float(sc_gu[ru * NGRP + g]) + xs * float(bs_gu[ru * NGRP + g]);
        }
    }
    const size_t out_row = ROUTED ? ((size_t)b * TOPK + slot) : (size_t)b;
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const float sg_v = simd_sum(ag[r]), su_v = simd_sum(au[r]);
        if (lane == 0u) {
            const bfloat ga = bfloat(dmlx_silu(sg_v));
            mid[out_row * INTER + (size_t)(col_base + r)] = bfloat(float(ga) * float(bfloat(su_v)));
        }
    }
}

template <uint H, uint INTER, uint TOPK, bool BATCHED>
kernel void omni_moe_gu_routed_tpl(
    const device bfloat* x [[buffer(0)]], const device uint* top_idx [[buffer(1)]],
    const device uchar* w_gu [[buffer(2)]], const device bfloat* sc_gu [[buffer(3)]],
    const device bfloat* bs_gu [[buffer(4)]], device bfloat* mid [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    omni_moe_gu_impl<H, INTER, TOPK, true, BATCHED>(x, top_idx, w_gu, sc_gu, bs_gu, mid, tid3.x, tgid);
}

template <bool BATCHED>
kernel void talker_shared_gu_tpl(
    const device bfloat* x [[buffer(0)]], const device uchar* w_gu [[buffer(1)]],
    const device bfloat* sc_gu [[buffer(2)]], const device bfloat* bs_gu [[buffer(3)]],
    device bfloat* sh_mid [[buffer(4)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    omni_moe_gu_impl<1024u, 768u, 1u, false, BATCHED>(x, nullptr, w_gu, sc_gu, bs_gu, sh_mid, tid3.x, tgid);
}

template [[host_name("omni_moe_gu_swiglu_q4")]]
kernel void omni_moe_gu_routed_tpl<2048u, 768u, 8u, false>(const device bfloat*, const device uint*, const device uchar*, const device bfloat*, const device bfloat*, device bfloat*, uint3, uint3);
template [[host_name("omni_moe_gu_swiglu_q4_batch")]]
kernel void omni_moe_gu_routed_tpl<2048u, 768u, 8u, true>(const device bfloat*, const device uint*, const device uchar*, const device bfloat*, const device bfloat*, device bfloat*, uint3, uint3);
template [[host_name("talker_moe_gu_swiglu_q4")]]
kernel void omni_moe_gu_routed_tpl<1024u, 384u, 6u, false>(const device bfloat*, const device uint*, const device uchar*, const device bfloat*, const device bfloat*, device bfloat*, uint3, uint3);
template [[host_name("talker_moe_gu_swiglu_q4_batch")]]
kernel void omni_moe_gu_routed_tpl<1024u, 384u, 6u, true>(const device bfloat*, const device uint*, const device uchar*, const device bfloat*, const device bfloat*, device bfloat*, uint3, uint3);
template [[host_name("talker_shared_gu_swiglu_q4")]]
kernel void talker_shared_gu_tpl<false>(const device bfloat*, const device uchar*, const device bfloat*, const device bfloat*, device bfloat*, uint3, uint3);
template [[host_name("talker_shared_gu_swiglu_q4_batch")]]
kernel void talker_shared_gu_tpl<true>(const device bfloat*, const device uchar*, const device bfloat*, const device bfloat*, device bfloat*, uint3, uint3);

template <uint K_IN>
inline float2 omni_q4_down_pair32(
    const device bfloat* x_row, const device uchar* w_d,
    const device bfloat* sc_d, const device bfloat* bs_d,
    size_t row0, uint lane
) {
    constexpr uint NGRP = K_IN >> 6u;
    constexpr uint NLANE = K_IN >> 5u;
    constexpr size_t RBYTES = K_IN >> 1u;
    float p0 = 0.0f, p1 = 0.0f;
    if (lane < NLANE) {
        const uint g = lane >> 1u, hi = lane & 1u;
        const device bfloat4* xp = (const device bfloat4*)(x_row + g * 64u + hi * 32u);
        const float4 a0 = float4(xp[0]), a1 = float4(xp[1]), a2 = float4(xp[2]), a3 = float4(xp[3]);
        const float4 a4 = float4(xp[4]), a5 = float4(xp[5]), a6 = float4(xp[6]), a7 = float4(xp[7]);
        const float xs = omni_sum4((a0 + a1) + (a2 + a3) + (a4 + a5) + (a6 + a7));
        const size_t woff = (size_t)g * 32u + (size_t)hi * 16u;
        const uint4 wd0 = *((const device uint4*)(w_d + row0 * RBYTES + woff));
        const uint4 wd1 = *((const device uint4*)(w_d + (row0 + 1u) * RBYTES + woff));
        p0 = dmlx_q4_dot32_half2(wd0, a0, a1, a2, a3, a4, a5, a6, a7) * float(sc_d[row0 * NGRP + g]) + xs * float(bs_d[row0 * NGRP + g]);
        p1 = dmlx_q4_dot32_half2(wd1, a0, a1, a2, a3, a4, a5, a6, a7) * float(sc_d[(row0 + 1u) * NGRP + g]) + xs * float(bs_d[(row0 + 1u) * NGRP + g]);
    }
    return float2(simd_sum(p0), simd_sum(p1));
}

template <bool BATCHED>
kernel void omni_moe_down_combine_q4_tpl(
    const device bfloat* mid [[buffer(0)]], const device uint* top_idx [[buffer(1)]],
    const device float* top_w [[buffer(2)]], const device uchar* w_d [[buffer(3)]],
    const device bfloat* sc_d [[buffer(4)]], const device bfloat* bs_d [[buffer(5)]],
    device bfloat* h_io [[buffer(6)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint b = BATCHED ? tgid.y : 0u;
    const uint sg = tid3.x >> 5u, lane = tid3.x & 31u;
    const uint col0 = tgid.x * 8u + sg * 2u;
    float2 total = float2(0.0f);
    for (uint slot = 0u; slot < 8u; ++slot) {
        const size_t si = (size_t)b * 8u + slot;
        const float2 v = omni_q4_down_pair32<768u>(mid + si * 768u, w_d, sc_d, bs_d, (size_t)top_idx[si] * 2048u + col0, lane);
        total += float2(float(bfloat(v.x)), float(bfloat(v.y))) * top_w[si];
    }
    if (lane == 0u) {
        device bfloat* hb = h_io + (size_t)b * 2048u;
        hb[col0] = bfloat(float(hb[col0]) + float(bfloat(total.x)));
        hb[col0 + 1u] = bfloat(float(hb[col0 + 1u]) + float(bfloat(total.y)));
    }
}

template [[host_name("omni_moe_down_combine_q4")]]
kernel void omni_moe_down_combine_q4_tpl<false>(const device bfloat*, const device uint*, const device float*, const device uchar*, const device bfloat*, const device bfloat*, device bfloat*, uint3, uint3);
template [[host_name("omni_moe_down_combine_q4_batch")]]
kernel void omni_moe_down_combine_q4_tpl<true>(const device bfloat*, const device uint*, const device float*, const device uchar*, const device bfloat*, const device bfloat*, device bfloat*, uint3, uint3);

template <bool BATCHED>
kernel void talker_moe_shared_down_combine_q4_tpl(
    const device bfloat* mid [[buffer(0)]], const device uint* top_idx [[buffer(1)]],
    const device float* top_w [[buffer(2)]], const device uchar* w_d [[buffer(3)]],
    const device bfloat* sc_d [[buffer(4)]], const device bfloat* bs_d [[buffer(5)]],
    const device bfloat* sh_mid [[buffer(6)]], const device float* sh_gate [[buffer(7)]],
    const device uchar* sh_w_d [[buffer(8)]], const device bfloat* sh_sc_d [[buffer(9)]],
    const device bfloat* sh_bs_d [[buffer(10)]], device bfloat* h_io [[buffer(11)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint b = BATCHED ? tgid.y : 0u;
    const uint sg = tid3.x >> 5u, lane = tid3.x & 31u;
    const uint col0 = tgid.x * 8u + sg * 2u;
    float2 total = float2(0.0f);
    for (uint slot = 0u; slot < 6u; ++slot) {
        const size_t si = (size_t)b * 6u + slot;
        const float2 v = omni_q4_down_pair32<384u>(mid + si * 384u, w_d, sc_d, bs_d, (size_t)top_idx[si] * 1024u + col0, lane);
        total += float2(float(bfloat(v.x)), float(bfloat(v.y))) * top_w[si];
    }
    const float2 sv = omni_q4_down_pair32<768u>(sh_mid + (size_t)b * 768u, sh_w_d, sh_sc_d, sh_bs_d, col0, lane);
    const float sg_w = sh_gate[b];
    if (lane == 0u) {
        device bfloat* hb = h_io + (size_t)b * 1024u;
        hb[col0] = bfloat(float(hb[col0]) + float(bfloat(total.x)) + float(bfloat(float(bfloat(sv.x)) * sg_w)));
        hb[col0 + 1u] = bfloat(float(hb[col0 + 1u]) + float(bfloat(total.y)) + float(bfloat(float(bfloat(sv.y)) * sg_w)));
    }
}

template [[host_name("talker_moe_shared_down_combine_q4")]]
kernel void talker_moe_shared_down_combine_q4_tpl<false>(const device bfloat*, const device uint*, const device float*, const device uchar*, const device bfloat*, const device bfloat*, const device bfloat*, const device float*, const device uchar*, const device bfloat*, const device bfloat*, device bfloat*, uint3, uint3);
template [[host_name("talker_moe_shared_down_combine_q4_batch")]]
kernel void talker_moe_shared_down_combine_q4_tpl<true>(const device bfloat*, const device uint*, const device float*, const device uchar*, const device bfloat*, const device bfloat*, const device bfloat*, const device float*, const device uchar*, const device bfloat*, const device bfloat*, device bfloat*, uint3, uint3);

// ---------------------------------------------------------------------------
// 7. CodePredictor Q4 Kernels & Utility Kernels
// ---------------------------------------------------------------------------
kernel void cp_q4_gemv(
    const device bfloat* x [[buffer(0)]], const device uint* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant uint* params [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint sg = tid3.x >> 5u, lane = tid3.x & 31u;
    const uint K = params[0], N = params[1], add_res = params[2];
    const uint row0 = tgid.x * 8u + sg * 2u;
    if (row0 >= N) return;
    const uint num_groups = K >> 6u, row_u32 = K >> 3u, n_iters = K >> 10u;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint it = 0u; it < n_iters; ++it) {
        const uint hg = it * 32u + lane, g = hg >> 1u;
        const device bfloat4* x4 = (const device bfloat4*)(x + hg * 32u);
        const float4 a0 = float4(x4[0]), a1 = float4(x4[1]), a2 = float4(x4[2]), a3 = float4(x4[3]);
        const float4 a4 = float4(x4[4]), a5 = float4(x4[5]), a6 = float4(x4[6]), a7 = float4(x4[7]);
        const float xs = omni_sum4((a0 + a1) + (a2 + a3) + (a4 + a5) + (a6 + a7));
        const size_t woff = (size_t)hg * 4u;
        const uint4 wd0 = *((const device uint4*)(w + (size_t)row0 * row_u32 + woff));
        const uint4 wd1 = *((const device uint4*)(w + (size_t)(row0 + 1u) * row_u32 + woff));
        acc0 += dmlx_q4_dot32_half2(wd0, a0, a1, a2, a3, a4, a5, a6, a7) * float(scales[(size_t)row0 * num_groups + g]) + xs * float(biases[(size_t)row0 * num_groups + g]);
        acc1 += dmlx_q4_dot32_half2(wd1, a0, a1, a2, a3, a4, a5, a6, a7) * float(scales[(size_t)(row0 + 1u) * num_groups + g]) + xs * float(biases[(size_t)(row0 + 1u) * num_groups + g]);
    }
    const float s0 = simd_sum(acc0), s1 = simd_sum(acc1);
    if (lane == 0u) {
        if (add_res != 0u) { out[row0] = bfloat(float(out[row0]) + s0); out[row0 + 1u] = bfloat(float(out[row0 + 1u]) + s1); }
        else               { out[row0] = bfloat(s0); out[row0 + 1u] = bfloat(s1); }
    }
}

kernel void cp_q4_qkv_gemv(
    const device bfloat* x [[buffer(0)]],
    const device uint* wq [[buffer(1)]], const device bfloat* sq [[buffer(2)]], const device bfloat* bq [[buffer(3)]],
    const device uint* wk [[buffer(4)]], const device bfloat* sk [[buffer(5)]], const device bfloat* bk [[buffer(6)]],
    const device uint* wv [[buffer(7)]], const device bfloat* sv [[buffer(8)]], const device bfloat* bv [[buffer(9)]],
    device bfloat* out_q [[buffer(10)]], device bfloat* out_k [[buffer(11)]], device bfloat* out_v [[buffer(12)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint sg = tid3.x >> 5u, lane = tid3.x & 31u;
    const device uint* w; const device bfloat* sc_tbl; const device bfloat* bs_tbl; device bfloat* out; uint row0;
    if (tgid.x < 256u)      { w = wq; sc_tbl = sq; bs_tbl = bq; out = out_q; row0 = tgid.x * 8u + sg * 2u; }
    else if (tgid.x < 384u) { w = wk; sc_tbl = sk; bs_tbl = bk; out = out_k; row0 = (tgid.x - 256u) * 8u + sg * 2u; }
    else                    { w = wv; sc_tbl = sv; bs_tbl = bv; out = out_v; row0 = (tgid.x - 384u) * 8u + sg * 2u; }
    const uint g = lane >> 1u;
    const size_t woff = (size_t)lane * 4u;
    const device bfloat4* x4 = (const device bfloat4*)(x + lane * 32u);
    const float4 a0 = float4(x4[0]), a1 = float4(x4[1]), a2 = float4(x4[2]), a3 = float4(x4[3]);
    const float4 a4 = float4(x4[4]), a5 = float4(x4[5]), a6 = float4(x4[6]), a7 = float4(x4[7]);
    const float xs = omni_sum4((a0 + a1) + (a2 + a3) + (a4 + a5) + (a6 + a7));
    const uint4 wd0 = *((const device uint4*)(w + (size_t)row0 * 128u + woff));
    const uint4 wd1 = *((const device uint4*)(w + (size_t)(row0 + 1u) * 128u + woff));
    const float s0 = simd_sum(dmlx_q4_dot32_half2(wd0, a0, a1, a2, a3, a4, a5, a6, a7) * float(sc_tbl[(size_t)row0 * 16u + g]) + xs * float(bs_tbl[(size_t)row0 * 16u + g]));
    const float s1 = simd_sum(dmlx_q4_dot32_half2(wd1, a0, a1, a2, a3, a4, a5, a6, a7) * float(sc_tbl[(size_t)(row0 + 1u) * 16u + g]) + xs * float(bs_tbl[(size_t)(row0 + 1u) * 16u + g]));
    if (lane == 0u) { out[row0] = bfloat(s0); out[row0 + 1u] = bfloat(s1); }
}

kernel void cp_q4_gate_up_swiglu(
    const device bfloat* x [[buffer(0)]],
    const device uint* w_gate [[buffer(1)]], const device bfloat* s_gate [[buffer(2)]], const device bfloat* b_gate [[buffer(3)]],
    const device uint* w_up [[buffer(4)]], const device bfloat* s_up [[buffer(5)]], const device bfloat* b_up [[buffer(6)]],
    device bfloat* out_mid [[buffer(7)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint sg = tid3.x >> 5u, lane = tid3.x & 31u;
    const uint row0 = tgid.x * 8u + sg * 2u;
    const uint g = lane >> 1u;
    const size_t woff = (size_t)lane * 4u;
    const device bfloat4* x4 = (const device bfloat4*)(x + lane * 32u);
    const float4 a0 = float4(x4[0]), a1 = float4(x4[1]), a2 = float4(x4[2]), a3 = float4(x4[3]);
    const float4 a4 = float4(x4[4]), a5 = float4(x4[5]), a6 = float4(x4[6]), a7 = float4(x4[7]);
    const float xs = omni_sum4((a0 + a1) + (a2 + a3) + (a4 + a5) + (a6 + a7));
    float ag[2], au[2];
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const size_t row = (size_t)(row0 + r);
        const uint4 wg = *((const device uint4*)(w_gate + row * 128u + woff));
        const uint4 wu = *((const device uint4*)(w_up + row * 128u + woff));
        ag[r] = dmlx_q4_dot32_half2(wg, a0, a1, a2, a3, a4, a5, a6, a7) * float(s_gate[row * 16u + g]) + xs * float(b_gate[row * 16u + g]);
        au[r] = dmlx_q4_dot32_half2(wu, a0, a1, a2, a3, a4, a5, a6, a7) * float(s_up[row * 16u + g]) + xs * float(b_up[row * 16u + g]);
    }
    const float sg0 = simd_sum(ag[0]), sg1 = simd_sum(ag[1]), su0 = simd_sum(au[0]), su1 = simd_sum(au[1]);
    if (lane == 0u) {
        out_mid[row0] = bfloat(float(bfloat(dmlx_silu(sg0))) * float(bfloat(su0)));
        out_mid[row0 + 1u] = bfloat(float(bfloat(dmlx_silu(sg1))) * float(bfloat(su1)));
    }
}

inline uint omni_argmax_row_tg(
    const device bfloat* row, uint vocab_size, uint tid,
    threadgroup float* sm_v, threadgroup int* sm_i
) {
    float best_v = -1e38f; int best_i = 0;
    for (uint i = tid; i < vocab_size; i += 256u) {
        const float v = float(row[i]);
        if (v > best_v || (v == best_v && int(i) < best_i)) { best_v = v; best_i = int(i); }
    }
    float gv; int gi;
    dmlx_tg_argmax256(best_v, best_i, tid, sm_v, sm_i, gv, gi);
    return uint(gi);
}

kernel void cp_argmax_embed_accum(
    const device bfloat* logits [[buffer(0)]], const device bfloat* emb_tbl [[buffer(1)]],
    device uint* out_codes [[buffer(2)]], device bfloat* next_h [[buffer(3)]],
    device bfloat* sum_embed [[buffer(4)]], constant uint& step [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    threadgroup float sm_v[8];
    threadgroup int sm_i[8];
    const uint tok = omni_argmax_row_tg(logits, 2048u, tid3.x, sm_v, sm_i);
    if (tid3.x == 0u) out_codes[step] = tok;
    const bfloat4 ev = ((const device bfloat4*)(emb_tbl + (size_t)tok * 1024u))[tid3.x];
    ((device bfloat4*)next_h)[tid3.x] = ev;
    device bfloat4* se4 = (device bfloat4*)sum_embed;
    se4[tid3.x] = bfloat4(float4(se4[tid3.x]) + float4(ev));
}

kernel void omni_argmax_bf16(
    const device bfloat* logits [[buffer(0)]], device uint* out_tok [[buffer(1)]],
    constant uint& vocab_size [[buffer(2)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]])
{
    threadgroup float sm_v[8];
    threadgroup int sm_i[8];
    const uint tok = omni_argmax_row_tg(logits + (size_t)tgid.y * (size_t)vocab_size, vocab_size, tid3.x, sm_v, sm_i);
    if (tid3.x == 0u) out_tok[tgid.y] = tok;
}

kernel void cp_embed_c0_q4(
    const device uint* w [[buffer(0)]], const device bfloat* scales [[buffer(1)]],
    const device bfloat* biases [[buffer(2)]], device bfloat* out_h [[buffer(3)]],
    device bfloat* out_sum [[buffer(4)]], constant uint& c0 [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    const uint tid = tid3.x, g = tid >> 3u;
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

// ---------------------------------------------------------------------------
// 8. Wide-Chunk Prefill MoE Kernels (gu_swiglu & down instantiate metal_common)
// ---------------------------------------------------------------------------
kernel void omni_moe_pack_prefill(
    const device uint* top_idx [[buffer(0)]], device uint* u_work_exp [[buffer(1)]],
    device uint* u_work_off [[buffer(2)]], device uint* u_work_cnt [[buffer(3)]],
    device uint* u_pairs [[buffer(4)]], device uint* indirect_args [[buffer(5)]],
    constant uint& S [[buffer(6)]], constant uint& tile_bm [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint total_pairs = S * 8u;
    const uint bm = (tile_bm > 0u) ? tile_bm : 16u;
    threadgroup atomic_uint tg_acnt[128], tg_aoff[128];
    if (tid < 128u) atomic_store_explicit(&tg_acnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < total_pairs; i += 256u) atomic_fetch_add_explicit(&tg_acnt[top_idx[i] & 127u], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint p_off = 0u, n_tiles = 0u;
        for (uint e = 0u; e < 128u; ++e) {
            const uint cnt = atomic_load_explicit(&tg_acnt[e], memory_order_relaxed);
            atomic_store_explicit(&tg_aoff[e], p_off, memory_order_relaxed);
            for (uint pos = 0u; pos < cnt; pos += bm) {
                u_work_exp[n_tiles] = e;
                u_work_off[n_tiles] = p_off + pos;
                u_work_cnt[n_tiles] = min(bm, cnt - pos);
                n_tiles++;
            }
            p_off += cnt;
        }
        indirect_args[0] = 24u; indirect_args[1] = n_tiles; indirect_args[2] = 1u;
        indirect_args[3] = 32u; indirect_args[4] = n_tiles; indirect_args[5] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < total_pairs; i += 256u) {
        u_pairs[atomic_fetch_add_explicit(&tg_aoff[top_idx[i] & 127u], 1u, memory_order_relaxed)] = i;
    }
}

template [[host_name("omni_moe_gu_swiglu_prefill")]]
kernel void dmlx_moe_gu_swiglu_prefill_tpl<uint, 768u>(
    const device bfloat*, const device uint*, const device uint*, const device uint*,
    const device uint*, const device uchar*, const device bfloat*, const device bfloat*,
    device bfloat*, uint3, uint3);

template [[host_name("omni_moe_down_prefill")]]
kernel void dmlx_moe_down_prefill_tpl<uint, 768u>(
    const device bfloat*, const device uint*, const device uint*, const device uint*,
    const device uint*, const device uchar*, const device bfloat*, const device bfloat*,
    device bfloat*, uint3, uint3);

kernel void omni_moe_reduce_add_prefill(
    const device bfloat* d_out [[buffer(0)]], const device float* top_w [[buffer(1)]],
    device bfloat* h_io [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= 512u) return;
    const size_t h_off = (size_t)gid.y * 512u + (size_t)gid.x;
    device bfloat4* hp = (device bfloat4*)h_io;
    const device bfloat4* dp = (const device bfloat4*)d_out;
    float4 acc = float4(hp[h_off]);
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint p = gid.y * 8u + k;
        acc += float4(dp[(size_t)p * 512u + (size_t)gid.x]) * top_w[p];
    }
    hp[h_off] = bfloat4(acc);
}

kernel void omni_add_bf16_inplace(
    device bfloat4* dst [[buffer(0)]], const device bfloat4* src [[buffer(1)]],
    constant uint& count4 [[buffer(2)]], uint gid [[thread_position_in_grid]])
{
    if (gid < count4) dst[gid] = bfloat4(float4(dst[gid]) + float4(src[gid]));
}

kernel void omni_copy_bf16(
    const device bfloat4* src [[buffer(0)]], device bfloat4* dst [[buffer(1)]],
    constant uint& count4 [[buffer(2)]], uint gid [[thread_position_in_grid]])
{
    if (gid < count4) dst[gid] = src[gid];
}

kernel void omni_bias_act_bf16(
    device bfloat* x [[buffer(0)]], const device bfloat* bias [[buffer(1)]],
    constant uint* params [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    const uint N = params[0], B = params[1];
    if (gid.x >= N || gid.y >= B) return;
    const size_t off = (size_t)gid.y * (size_t)N + (size_t)gid.x;
    float v = float(x[off]);
    if (params[2] != 0u) v = float(bfloat(v + float(bias[gid.x])));
    if (params[3] != 0u) v = dmlx_silu(v);
    x[off] = bfloat(v);
}

// ---------------------------------------------------------------------------
// 9. StreamingMoE Thinker Kernels (H=2048, INTER=768, E=128, top-8, gs=64)
// ---------------------------------------------------------------------------
constant uint OMNI_STREAM_GU_W_OFF  = 0u;
constant uint OMNI_STREAM_GU_SC_OFF = 1572864u;
constant uint OMNI_STREAM_GU_BS_OFF = 1671168u;
constant uint OMNI_STREAM_DN_W_OFF  = 1769472u;
constant uint OMNI_STREAM_DN_SC_OFF = 2555904u;
constant uint OMNI_STREAM_DN_BS_OFF = 2605056u;

kernel void omni_router_spec_check(
    const device uint* top_idx       [[buffer(0)]],
    const device uint* resident_map  [[buffer(1)]],
    device uint* gate_args           [[buffer(2)]],
    device uint* spec_status         [[buffer(3)]],
    device uchar* trace_cnt          [[buffer(4)]],
    constant uint4& params           [[buffer(5)]], // [B, layer, gate_after, 0]
    uint tid                         [[thread_index_in_threadgroup]]
) {
    const uint B = params.x, layer = params.y, gate_after = params.z;
    const uint total = B * 8u;
    threadgroup atomic_uint tg_cnt[128];
    threadgroup uint tg_any_miss;
    if (tid < 128u) atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < total; i += 256u) {
        const uint e = top_idx[i];
        if (e < 128u) atomic_fetch_add_explicit(&tg_cnt[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint any_miss = 0u;
        for (uint e = 0u; e < 128u; ++e) {
            const uint c = atomic_load_explicit(&tg_cnt[e], memory_order_relaxed);
            trace_cnt[e] = uchar(min(c, 255u));
            if (c > 0u && resident_map[e] == 0xFFFFFFFFu) any_miss = 1u;
        }
        tg_any_miss = any_miss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_any_miss != 0u) {
        dmlx_stream_gate_abort(gate_args, spec_status, layer, gate_after, tid, 256u);
    }
}

kernel void omni_la_router_topk8_counts(
    const device bfloat* logits [[buffer(0)]],
    device uint* out_counts     [[buffer(1)]],
    constant uint& S            [[buffer(2)]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint tg_acnt[128];
    dmlx_router_topk_counts_impl<bfloat, 128u, 8u>(logits, out_counts, tg_acnt, S, tid);
}

template <bool BATCHED>
kernel void omni_moe_gu_swiglu_q4_stream_tpl(
    const device bfloat* x [[buffer(0)]], const device uint* top_idx [[buffer(1)]],
    const device uchar* slab [[buffer(2)]], const device uint* slot_map [[buffer(3)]],
    device bfloat* mid [[buffer(4)]], constant uint& slot_stride [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint b = BATCHED ? tgid.z : 0u;
    const uint e = top_idx[(size_t)b * 8u + tgid.y];
    if (e >= 128u) return;
    const uint slot = slot_map[e];
    if (slot == 0xFFFFFFFFu) return;
    const device uchar* base = slab + (size_t)slot * (size_t)slot_stride;
    omni_moe_gu_impl<2048u, 768u, 8u, true, BATCHED, true>(
        x, top_idx,
        base + OMNI_STREAM_GU_W_OFF,
        (const device bfloat*)(base + OMNI_STREAM_GU_SC_OFF),
        (const device bfloat*)(base + OMNI_STREAM_GU_BS_OFF),
        mid, tid3.x, tgid);
}

template [[host_name("omni_moe_gu_swiglu_q4_stream")]]
kernel void omni_moe_gu_swiglu_q4_stream_tpl<false>(const device bfloat*, const device uint*, const device uchar*, const device uint*, device bfloat*, constant uint&, uint3, uint3);
template [[host_name("omni_moe_gu_swiglu_q4_batch_stream")]]
kernel void omni_moe_gu_swiglu_q4_stream_tpl<true>(const device bfloat*, const device uint*, const device uchar*, const device uint*, device bfloat*, constant uint&, uint3, uint3);

template <bool BATCHED>
kernel void omni_moe_down_pair_q4_stream_tpl(
    const device bfloat* mid [[buffer(0)]], const device uint* top_idx [[buffer(1)]],
    const device uchar* slab [[buffer(2)]], const device uint* slot_map [[buffer(3)]],
    device bfloat* pair_out [[buffer(4)]], constant uint& slot_stride [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint b = BATCHED ? tgid.z : 0u;
    const uint si = b * 8u + tgid.y;
    const uint e = top_idx[si];
    if (e >= 128u) return;
    const uint slot = slot_map[e];
    if (slot == 0xFFFFFFFFu) return;
    const device uchar* base = slab + (size_t)slot * (size_t)slot_stride;
    const uint sg = tid3.x >> 5u, lane = tid3.x & 31u;
    const uint col0 = tgid.x * 8u + sg * 2u;
    const float2 v = omni_q4_down_pair32<768u>(
        mid + (size_t)si * 768u,
        base + OMNI_STREAM_DN_W_OFF,
        (const device bfloat*)(base + OMNI_STREAM_DN_SC_OFF),
        (const device bfloat*)(base + OMNI_STREAM_DN_BS_OFF),
        col0, lane);
    if (lane == 0u) {
        device bfloat* dst = pair_out + (size_t)si * 2048u;
        dst[col0] = bfloat(v.x);
        dst[col0 + 1u] = bfloat(v.y);
    }
}

template [[host_name("omni_moe_down_pair_q4_stream")]]
kernel void omni_moe_down_pair_q4_stream_tpl<false>(const device bfloat*, const device uint*, const device uchar*, const device uint*, device bfloat*, constant uint&, uint3, uint3);
template [[host_name("omni_moe_down_pair_q4_batch_stream")]]
kernel void omni_moe_down_pair_q4_stream_tpl<true>(const device bfloat*, const device uint*, const device uchar*, const device uint*, device bfloat*, constant uint&, uint3, uint3);

template <bool BATCHED>
kernel void omni_moe_combine_q4_stream_tpl(
    const device bfloat* pair_out [[buffer(0)]], const device float* top_w [[buffer(1)]],
    device bfloat* h_io [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= 2048u) return;
    const uint b = BATCHED ? gid.y : 0u;
    float total = 0.0f;
    for (uint slot = 0u; slot < 8u; ++slot) {
        const size_t si = (size_t)b * 8u + slot;
        total += float(pair_out[si * 2048u + gid.x]) * top_w[si];
    }
    device bfloat* hb = h_io + (size_t)b * 2048u;
    hb[gid.x] = bfloat(float(hb[gid.x]) + float(bfloat(total)));
}

template [[host_name("omni_moe_combine_q4_stream")]]
kernel void omni_moe_combine_q4_stream_tpl<false>(const device bfloat*, const device float*, device bfloat*, uint2);
template [[host_name("omni_moe_combine_q4_batch_stream")]]
kernel void omni_moe_combine_q4_stream_tpl<true>(const device bfloat*, const device float*, device bfloat*, uint2);

template <bool BATCHED>
kernel void omni_moe_down_combine_q4_stream_spec_tpl(
    const device bfloat* mid [[buffer(0)]], const device uint* top_idx [[buffer(1)]],
    const device float* top_w [[buffer(2)]], const device uchar* slab [[buffer(3)]],
    const device uint* resident_map [[buffer(4)]], device bfloat* h_io [[buffer(5)]],
    constant uint& slot_stride [[buffer(6)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint b = BATCHED ? tgid.y : 0u;
    const uint sg = tid3.x >> 5u, lane = tid3.x & 31u;
    const uint col0 = tgid.x * 8u + sg * 2u;
    float2 total = float2(0.0f);
    for (uint slot = 0u; slot < 8u; ++slot) {
        const size_t si = (size_t)b * 8u + slot;
        const uint e = top_idx[si];
        if (e >= 128u) return;
        const uint s = resident_map[e];
        if (s == 0xFFFFFFFFu) return;
        const device uchar* base = slab + (size_t)s * (size_t)slot_stride;
        const float2 v = omni_q4_down_pair32<768u>(
            mid + si * 768u,
            base + OMNI_STREAM_DN_W_OFF,
            (const device bfloat*)(base + OMNI_STREAM_DN_SC_OFF),
            (const device bfloat*)(base + OMNI_STREAM_DN_BS_OFF),
            col0, lane);
        total += float2(float(bfloat(v.x)), float(bfloat(v.y))) * top_w[si];
    }
    if (lane == 0u) {
        device bfloat* hb = h_io + (size_t)b * 2048u;
        hb[col0] = bfloat(float(hb[col0]) + float(bfloat(total.x)));
        hb[col0 + 1u] = bfloat(float(hb[col0 + 1u]) + float(bfloat(total.y)));
    }
}

template [[host_name("omni_moe_down_combine_q4_stream_spec")]]
kernel void omni_moe_down_combine_q4_stream_spec_tpl<false>(const device bfloat*, const device uint*, const device float*, const device uchar*, const device uint*, device bfloat*, constant uint&, uint3, uint3);
template [[host_name("omni_moe_down_combine_q4_batch_stream_spec")]]
kernel void omni_moe_down_combine_q4_stream_spec_tpl<true>(const device bfloat*, const device uint*, const device float*, const device uchar*, const device uint*, device bfloat*, constant uint&, uint3, uint3);

kernel void omni_moe_gu_swiglu_prefill_stream(
    const device bfloat* x [[buffer(0)]], const device uint* u_work_exp [[buffer(1)]],
    const device uint* u_work_off [[buffer(2)]], const device uint* u_work_cnt [[buffer(3)]],
    const device uint* u_pairs [[buffer(4)]], const device uchar* slab [[buffer(5)]],
    const device uint* slot_map [[buffer(6)]], device bfloat* mid [[buffer(7)]],
    constant uint& slot_stride [[buffer(8)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint tid = tid3.x, u = tgid.y, e = u_work_exp[u], off = u_work_off[u], cnt = min(u_work_cnt[u], 16u);
    if (cnt == 0u || e >= 128u) return;
    const uint slot = slot_map[e];
    if (slot == 0xFFFFFFFFu) return;
    const device uchar* base = slab + (size_t)slot * (size_t)slot_stride;
    const device uchar* w_gu = base + OMNI_STREAM_GU_W_OFF;
    const device bfloat* sc_gu = (const device bfloat*)(base + OMNI_STREAM_GU_SC_OFF);
    const device bfloat* bs_gu = (const device bfloat*)(base + OMNI_STREAM_GU_BS_OFF);

    const uint sg = tid >> 5u, lane = tid & 31u;
    threadgroup uint tg_toks[16], tg_oslots[16];
    if (tid < cnt) { const uint pair = u_pairs[off + tid]; tg_toks[tid] = pair >> 3u; tg_oslots[tid] = pair; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint fm = dmlx_mma_fm(lane), fn_ = dmlx_mma_fn(lane);
    const bool has_b1 = cnt > 8u;
    const uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    const device bfloat* x0 = x + (size_t)tg_toks[min(fn_, cnt - 1u)] * 2048u + kx;
    const device bfloat* x1 = x + (size_t)tg_toks[min(fn_ + 1u, cnt - 1u)] * 2048u + kx;
    const device bfloat* x2 = x + (size_t)tg_toks[min(fn_ + 8u, cnt - 1u)] * 2048u + kx;
    const device bfloat* x3 = x + (size_t)tg_toks[min(fn_ + 9u, cnt - 1u)] * 2048u + kx;

    const long ng0 = (long)tgid.x * 32 + (long)sg * 8 + (long)fm;
    const long row_g0 = ng0, row_u0 = row_g0 + 768;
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
            mid[(size_t)tg_oslots[rows[i]] * 768u + n_col] = bfloat(float(ga) * float(bfloat(us[i])));
        }
    }
}

kernel void omni_moe_down_prefill_stream(
    const device bfloat* mid [[buffer(0)]], const device uint* u_work_exp [[buffer(1)]],
    const device uint* u_work_off [[buffer(2)]], const device uint* u_work_cnt [[buffer(3)]],
    const device uint* u_pairs [[buffer(4)]], const device uchar* slab [[buffer(5)]],
    const device uint* slot_map [[buffer(6)]], device bfloat* d_out [[buffer(7)]],
    constant uint& slot_stride [[buffer(8)]],
    uint3 tid3 [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint tid = tid3.x, u = tgid.y, e = u_work_exp[u], off = u_work_off[u], cnt = min(u_work_cnt[u], 16u);
    if (cnt == 0u || e >= 128u) return;
    const uint slot = slot_map[e];
    if (slot == 0xFFFFFFFFu) return;
    const device uchar* base = slab + (size_t)slot * (size_t)slot_stride;
    const device uchar* w_d = base + OMNI_STREAM_DN_W_OFF;
    const device bfloat* sc_d = (const device bfloat*)(base + OMNI_STREAM_DN_SC_OFF);
    const device bfloat* bs_d = (const device bfloat*)(base + OMNI_STREAM_DN_BS_OFF);

    const uint sg = tid >> 5u, lane = tid & 31u;
    threadgroup uint tg_oslots[16];
    if (tid < cnt) tg_oslots[tid] = u_pairs[off + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint fm = dmlx_mma_fm(lane), fn_ = dmlx_mma_fn(lane);
    const bool has_b1 = cnt > 8u;
    const uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    const device bfloat* x0 = mid + (size_t)tg_oslots[min(fn_, cnt - 1u)] * 768u + kx;
    const device bfloat* x1 = mid + (size_t)tg_oslots[min(fn_ + 1u, cnt - 1u)] * 768u + kx;
    const device bfloat* x2 = mid + (size_t)tg_oslots[min(fn_ + 8u, cnt - 1u)] * 768u + kx;
    const device bfloat* x3 = mid + (size_t)tg_oslots[min(fn_ + 9u, cnt - 1u)] * 768u + kx;

    const long nbase = (long)tgid.x * 64 + (long)sg * 16;
    const long r0_row = nbase + (long)fm;
    float2 out0 = float2(0.0f), out1 = float2(0.0f), out2 = float2(0.0f), out3 = float2(0.0f);
    for (int g = 0; g < 12; ++g) {
        const device uchar* w0 = w_d + r0_row * 384 + (long)g * 32;
        dmlx_moe_prefill_mma16_group(
            x0, x1, x2, x3, w0, w0 + 8 * 384,
            float(sc_d[(r0_row + 0) * 12 + g]), float(bs_d[(r0_row + 0) * 12 + g]),
            float(sc_d[(r0_row + 8) * 12 + g]), float(bs_d[(r0_row + 8) * 12 + g]),
            g, fn_, has_b1, out0, out1, out2, out3);
    }
    const long n0 = nbase + (long)fm;
    const uint rows[4] = { fn_, fn_ + 1u, fn_ + 8u, fn_ + 9u };
    const float v0[4] = { out0.x, out0.y, out2.x, out2.y };
    const float v1[4] = { out1.x, out1.y, out3.x, out3.y };
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (rows[i] < cnt) {
            device bfloat* dst = d_out + (size_t)tg_oslots[rows[i]] * 2048u;
            dst[n0] = bfloat(v0[i]);
            dst[n0 + 8] = bfloat(v1[i]);
        }
    }
}
