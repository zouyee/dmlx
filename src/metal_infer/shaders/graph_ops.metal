// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

// Preamble (metal_stdlib, dmlx_tg_sum256, dmlx_tg_rmsnorm_inv256, dmlx_tg_argmax256,
// dmlx_silu, dmlx_gelu_tanh) is prepended by compileLibrary(prepend_common=true).
// Shared pure-Zig DmlxGraphEngine Transformer primitives (ASCII-only).

static inline float graph_apply_act(float g, uint is_geglu) {
    return (is_geglu != 0u) ? dmlx_gelu_tanh(g) : dmlx_silu(g);
}

// Branchless half2 nibble unpack (0x64006400u trick -> 8 floats) for affine Q4_G64 dot products.
static inline void graph_q4_unpack8(uint w, float sc, float bs, thread float4& lo, thread float4& hi) {
    const half2 sc2 = half2(sc), bs2 = half2(bs);
    const half2 h0 = fma(as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bs2);
    const half2 h1 = fma(as_type<half2>(((w >> 4) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bs2);
    const half2 h2 = fma(as_type<half2>(((w >> 8) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bs2);
    const half2 h3 = fma(as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bs2);
    lo = float4(h0.x, h1.x, h2.x, h3.x);
    hi = float4(h0.y, h1.y, h2.y, h3.y);
}

struct GraphEmbedParams { uint S, H, V; float scale; };

kernel void graph_embed_bf16(
    const device uint* tok_ids     [[buffer(0)]],
    const device bfloat16_t* emb   [[buffer(1)]],
    device bfloat16_t* out         [[buffer(2)]],
    constant GraphEmbedParams& p   [[buffer(3)]],
    uint2 gid                      [[thread_position_in_grid]]
) {
    if (gid.x >= p.H || gid.y >= p.S) return;
    const uint tid = min(tok_ids[gid.y], p.V - 1u);
    out[(ulong)gid.y * p.H + gid.x] = bfloat16_t(float(emb[(ulong)tid * p.H + gid.x]) * p.scale);
}

kernel void graph_embed_q4_g64(
    const device uint* tok_ids       [[buffer(0)]],
    const device uint* w_q           [[buffer(1)]],
    const device bfloat16_t* scales  [[buffer(2)]],
    const device bfloat16_t* biases  [[buffer(3)]],
    device bfloat16_t* out           [[buffer(4)]],
    constant GraphEmbedParams& p     [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    if (gid.x >= p.H || gid.y >= p.S) return;
    const uint tid = min(tok_ids[gid.y], p.V - 1u), d = gid.x;
    out[(ulong)gid.y * p.H + d] = bfloat16_t(dmlx_q4_g64_embed_val(w_q, scales, biases, tid, d, p.H) * p.scale);
}

struct GraphRmsParams { uint S, H; float eps; uint unit_offset; };

kernel void graph_rmsnorm_bf16(
    const device bfloat16_t* x   [[buffer(0)]],
    const device float* w        [[buffer(1)]],
    device bfloat16_t* out       [[buffer(2)]],
    constant GraphRmsParams& p   [[buffer(3)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    if (row >= p.S) return;
    threadgroup float tg_ss[8];
    const device bfloat16_t* xr = x + (ulong)row * p.H;
    device bfloat16_t* yr = out + (ulong)row * p.H;
    float ss = 0.0f;
    for (uint d = tid; d < p.H; d += 256u) { const float v = float(xr[d]); ss += v * v; }
    const float inv_rms = dmlx_tg_rmsnorm_inv256(ss, 1.0f / float(p.H), p.eps, tg_ss, tid);
    const float bias = (p.unit_offset != 0u) ? 1.0f : 0.0f;
    for (uint d = tid; d < p.H; d += 256u) yr[d] = bfloat16_t(float(xr[d]) * inv_rms * (w[d] + bias));
}

struct GraphRopeKvParams {
    uint S, pos_start, n_heads, n_kv_heads, head_dim, rope_dim, kv_cap;
    uint has_q_norm, has_k_norm, unit_offset, k_eq_v, kv_format, is_sliding, stage_row_off;
    float eps, rope_theta;
};

// Writes one FP32 vector from `vec[0..hd]` into `metal_kv_cache.KvLayer` binary layout
// (`kv_format`: 0=BF16, 1=Q4_GS32, 2=Q8_GS32, 3=PagedKvStore token-major BF16 stage/tail).
static inline void graph_write_kv_slot(
    const threadgroup float* vec,
    device uchar* data_raw,
    device bfloat2* meta_raw,
    uint h,
    uint slot,
    uint kv_cap,
    uint hd,
    uint kv_format,
    uint tid
) {
    if (kv_format == 3u) {
        device bfloat16_t* dst = reinterpret_cast<device bfloat16_t*>(data_raw) + ((ulong)slot * (ulong)kv_cap + (ulong)h) * (ulong)hd;
        for (uint d = tid; d < hd; d += 256u) dst[d] = bfloat16_t(vec[d]);
        return;
    }
    const ulong sidx = (ulong)h * (ulong)kv_cap + (ulong)slot;
    if (kv_format == 0u) {
        device bfloat16_t* dst = reinterpret_cast<device bfloat16_t*>(data_raw) + sidx * (ulong)hd;
        for (uint d = tid; d < hd; d += 256u) dst[d] = bfloat16_t(vec[d]);
        return;
    }
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint n_groups = hd >> 5u;
    const float qmax = (kv_format == 1u) ? 15.0f : 255.0f;
    const int qmax_i = (kv_format == 1u) ? 15 : 255;
    const ulong sb_base = sidx * (ulong)n_groups;
    for (uint g = sg; g < n_groups; g += 8u) {
        const uint d = (g << 5u) + lane;
        const float val = vec[d];
        const float vmin = simd_min(val);
        const float vmax = simd_max(val);
        const float scale = (vmax > vmin) ? ((vmax - vmin) / qmax) : 0.0f;
        const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        if (lane == 0u) meta_raw[sb_base + g] = bfloat2(bfloat(scale), bfloat(vmin));
        const uint q = uint(clamp(int(rint((val - vmin) * inv)), 0, qmax_i));
        if (kv_format == 2u) {
            data_raw[sidx * (ulong)hd + d] = uchar(q);
        } else {
            uint w = q << ((lane & 7u) << 2u);
            w |= simd_shuffle_xor(w, 1u);
            w |= simd_shuffle_xor(w, 2u);
            w |= simd_shuffle_xor(w, 4u);
            if ((lane & 7u) == 0u) {
                reinterpret_cast<device uint*>(data_raw)[sb_base * 4ul + (ulong)g * 4ul + (lane >> 3u)] = w;
            }
        }
    }
}

// Grid: (n_heads + n_kv_heads, S, 1), TG: (256, 1, 1).
kernel void graph_qk_norm_rope_kv_write_bf16(
    device bfloat16_t* q_buf         [[buffer(0)]],
    device bfloat16_t* k_buf         [[buffer(1)]],
    const device bfloat16_t* v_buf   [[buffer(2)]],
    const device float* q_norm_w     [[buffer(3)]],
    const device float* k_norm_w     [[buffer(4)]],
    device uchar* k_data             [[buffer(5)]],
    device bfloat2* k_meta           [[buffer(6)]],
    device uchar* v_data             [[buffer(7)]],
    device bfloat2* v_meta           [[buffer(8)]],
    constant GraphRopeKvParams& p    [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    const uint h_idx = tgid.x, s = tgid.y;
    if (s >= p.S) return;
    const bool is_q = (h_idx < p.n_heads);
    const uint h = is_q ? h_idx : (h_idx - p.n_heads);
    if (!is_q && h >= p.n_kv_heads) return;

    const uint hd = p.head_dim, pos = p.pos_start + s;
    const uint slot = (p.kv_format == 3u) ? (p.stage_row_off + s) : ((p.is_sliding != 0u) ? (pos % p.kv_cap) : pos);
    const uint kv_stride = (p.kv_format == 3u) ? p.n_kv_heads : p.kv_cap;
    const float w_bias = (p.unit_offset != 0u) ? 1.0f : 0.0f;
    threadgroup float tg_vec[512], tg_ss[8];

    const ulong base_off = (ulong)s * ((is_q ? p.n_heads : p.n_kv_heads) * hd) + (ulong)h * hd;
    device bfloat16_t* vec_ptr = (is_q ? q_buf : k_buf) + base_off;
    for (uint d = tid; d < hd; d += 256u) tg_vec[d] = float(vec_ptr[d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!is_q && p.k_eq_v != 0u) {
        graph_write_kv_slot(tg_vec, v_data, v_meta, h, slot, kv_stride, hd, p.kv_format, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (is_q ? (p.has_q_norm != 0u) : (p.has_k_norm != 0u)) {
        float ss = 0.0f;
        for (uint d = tid; d < hd; d += 256u) ss += tg_vec[d] * tg_vec[d];
        const float inv = dmlx_tg_rmsnorm_inv256(ss, 1.0f / float(hd), p.eps, tg_ss, tid);
        const device float* nw = is_q ? q_norm_w : k_norm_w;
        for (uint d = tid; d < hd; d += 256u) tg_vec[d] = tg_vec[d] * inv * (nw[d] + w_bias);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.rope_dim >= 2u) {
        const uint half_r = p.rope_dim >> 1;
        const float neg_log2_theta_over_r = -2.0f * log2(p.rope_theta) / float(p.rope_dim);
        for (uint i = tid; i < half_r; i += 256u) {
            const float ang = float(pos) * fast::exp2(float(i) * neg_log2_theta_over_r);
            float c;
            const float sn = sincos(ang, c);
            const float x0 = tg_vec[i], x1 = tg_vec[i + half_r];
            tg_vec[i] = x0 * c - x1 * sn;
            tg_vec[i + half_r] = x0 * sn + x1 * c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (is_q) {
        for (uint d = tid; d < hd; d += 256u) vec_ptr[d] = bfloat16_t(tg_vec[d]);
    } else {
        graph_write_kv_slot(tg_vec, k_data, k_meta, h, slot, kv_stride, hd, p.kv_format, tid);
        if (p.k_eq_v == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const device bfloat16_t* vp = v_buf + base_off;
            for (uint d = tid; d < hd; d += 256u) tg_vec[d] = float(vp[d]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            graph_write_kv_slot(tg_vec, v_data, v_meta, h, slot, kv_stride, hd, p.kv_format, tid);
        }
    }
}

struct GraphAttnParams {
    uint S, old_kv_len, kv_cap, n_heads, n_kv_heads, head_dim, sliding_window, kv_format, is_sliding, _pad0;
    float scale;
};

// General exact causal GQA attention for arbitrary head_dim <= 512 supporting
// `metal_kv_cache.KvLayer` formats (0=BF16, 1=Q4_GS32, 2=Q8_GS32) and ring sliding window.
kernel void graph_gqa_causal_attn_bf16(
    const device bfloat16_t* q_buf  [[buffer(0)]],
    const device uchar* k_data      [[buffer(1)]],
    const device bfloat2* k_meta    [[buffer(2)]],
    const device uchar* v_data      [[buffer(3)]],
    const device bfloat2* v_meta    [[buffer(4)]],
    device bfloat16_t* out_buf      [[buffer(5)]],
    constant GraphAttnParams& p     [[buffer(6)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x, s = tgid.y;
    if (h >= p.n_heads || s >= p.S) return;

    const uint hd = p.head_dim, kv_h = h / (p.n_heads / p.n_kv_heads);
    const uint kv_end = p.old_kv_len + s + 1u;
    const uint kv_start = (p.sliding_window > 0u && kv_end > p.sliding_window) ? (kv_end - p.sliding_window) : 0u;
    const device bfloat16_t* q_row = q_buf + ((ulong)s * p.n_heads + h) * hd;
    const ulong head_slot_base = (ulong)kv_h * (ulong)p.kv_cap;
    const device bfloat16_t* k_bf16 = reinterpret_cast<const device bfloat16_t*>(k_data);
    const device bfloat16_t* v_bf16 = reinterpret_cast<const device bfloat16_t*>(v_data);
    const device uint* k_q4 = reinterpret_cast<const device uint*>(k_data);
    const device uint* v_q4 = reinterpret_cast<const device uint*>(v_data);
    const uint n_groups = hd >> 5u;
    const uint word_idx = lane >> 3u;
    const uint nib_shift = (lane & 7u) << 2u;
    const float sc_log2 = p.scale * M_LOG2E_F;

    float q_reg[16], o_reg[16];
    const uint n_iter = (hd + 31u) >> 5u;
    for (uint r = 0u; r < n_iter; ++r) {
        const uint d = (r << 5u) + lane;
        q_reg[r] = (d < hd) ? (float(q_row[d]) * sc_log2) : 0.0f;
        o_reg[r] = 0.0f;
    }
    float m_i = -INFINITY, l_i = 0.0f;
    for (uint t = kv_start; t < kv_end; ++t) {
        const uint slot = (p.is_sliding != 0u) ? (t % p.kv_cap) : t;
        const ulong sidx = head_slot_base + (ulong)slot;
        const ulong sb_off = sidx * (ulong)n_groups;
        float dot_p = 0.0f;
        for (uint r = 0u; r < n_iter; ++r) {
            const uint d = (r << 5u) + lane;
            if (d < hd) {
                float kf;
                if (p.kv_format == 0u) {
                    kf = float(k_bf16[sidx * (ulong)hd + d]);
                } else if (p.kv_format == 1u) {
                    const bfloat2 ksb = k_meta[sb_off + r];
                    const uint kw = k_q4[sb_off * 4ul + (ulong)r * 4ul + word_idx];
                    kf = float((kw >> nib_shift) & 0xFu) * float(ksb.x) + float(ksb.y);
                } else {
                    const bfloat2 ksb = k_meta[sb_off + r];
                    kf = float(k_data[sidx * (ulong)hd + d]) * float(ksb.x) + float(ksb.y);
                }
                dot_p += q_reg[r] * kf;
            }
        }
        const float score = simd_sum(dot_p);
        const float m_new = max(m_i, score);
        const float alpha = fast::exp2(m_i - m_new);
        const float prob = fast::exp2(score - m_new);
        l_i = l_i * alpha + prob;
        m_i = m_new;
        for (uint r = 0u; r < n_iter; ++r) {
            const uint d = (r << 5u) + lane;
            if (d < hd) {
                float vf;
                if (p.kv_format == 0u) {
                    vf = float(v_bf16[sidx * (ulong)hd + d]);
                } else if (p.kv_format == 1u) {
                    const bfloat2 vsb = v_meta[sb_off + r];
                    const uint vw = v_q4[sb_off * 4ul + (ulong)r * 4ul + word_idx];
                    vf = float((vw >> nib_shift) & 0xFu) * float(vsb.x) + float(vsb.y);
                } else {
                    const bfloat2 vsb = v_meta[sb_off + r];
                    vf = float(v_data[sidx * (ulong)hd + d]) * float(vsb.x) + float(vsb.y);
                }
                o_reg[r] = o_reg[r] * alpha + prob * vf;
            }
        }
    }
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    device bfloat16_t* out_row = out_buf + ((ulong)s * p.n_heads + h) * hd;
    for (uint r = 0u; r < n_iter; ++r) {
        const uint d = (r << 5u) + lane;
        if (d < hd) out_row[d] = bfloat16_t(o_reg[r] * inv_l);
    }
}

struct GraphActParams { uint total, is_geglu; };

kernel void graph_gated_act_bf16(
    const device bfloat16_t* gate [[buffer(0)]],
    const device bfloat16_t* up   [[buffer(1)]],
    device bfloat16_t* out        [[buffer(2)]],
    constant GraphActParams& p    [[buffer(3)]],
    uint gid                      [[thread_position_in_grid]]
) {
    if (gid < p.total) out[gid] = bfloat16_t(graph_apply_act(float(gate[gid]), p.is_geglu) * float(up[gid]));
}

struct GraphResParams { uint total; float scale; };

kernel void graph_residual_add_bf16(
    device bfloat16_t* x         [[buffer(0)]],
    const device bfloat16_t* y   [[buffer(1)]],
    constant GraphResParams& p   [[buffer(2)]],
    uint gid                     [[thread_position_in_grid]]
) {
    if (gid < p.total) x[gid] = bfloat16_t(float(x[gid]) + p.scale * float(y[gid]));
}

kernel void graph_scale_inplace_bf16(
    device bfloat16_t* x         [[buffer(0)]],
    constant GraphResParams& p   [[buffer(1)]],
    uint gid                     [[thread_position_in_grid]]
) {
    if (gid < p.total) x[gid] = bfloat16_t(float(x[gid]) * p.scale);
}

struct GraphGemmParams { uint M, N, K, w_is_f32; };

kernel void graph_dense_gemm_bf16(
    const device bfloat16_t* x   [[buffer(0)]],
    const device uchar* w_raw    [[buffer(1)]],
    device bfloat16_t* y         [[buffer(2)]],
    constant GraphGemmParams& p  [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    if (tgid.x >= p.N || tgid.y >= p.M) return;
    const device bfloat16_t* xr = x + (ulong)tgid.y * p.K;
    float acc = 0.0f;
    if (p.w_is_f32 != 0u) {
        const device float* wr = reinterpret_cast<const device float*>(w_raw) + (ulong)tgid.x * p.K;
        for (uint k = lane; k < p.K; k += 32u) acc += float(xr[k]) * wr[k];
    } else {
        const device bfloat16_t* wr = reinterpret_cast<const device bfloat16_t*>(w_raw) + (ulong)tgid.x * p.K;
        for (uint k = lane; k < p.K; k += 32u) acc += float(xr[k]) * float(wr[k]);
    }
    acc = simd_sum(acc);
    if (lane == 0u) y[(ulong)tgid.y * p.N + tgid.x] = bfloat16_t(acc);
}

struct GraphArgmaxParams { uint M, V; };

kernel void graph_argmax_bf16(
    const device bfloat16_t* logits [[buffer(0)]],
    device int* out_ids             [[buffer(1)]],
    constant GraphArgmaxParams& p   [[buffer(2)]],
    uint row                        [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    if (row >= p.M) return;
    const device bfloat16_t* lr = logits + (ulong)row * p.V;
    float bv = -INFINITY;
    int bi = 0x7FFFFFFF;
    for (uint v = tid; v < p.V; v += 256u) {
        const float val = float(lr[v]);
        if (val > bv || (val == bv && int(v) < bi)) { bv = val; bi = int(v); }
    }
    threadgroup float sv[8];
    threadgroup int si[8];
    float gv; int gi;
    dmlx_tg_argmax256(bv, bi, tid, sv, si, gv, gi);
    if (tid == 0u) out_ids[row] = gi;
}

// ----------------------------------------------------------------------------
// Declarative Generic MoE Kernels (Single-CB GPU Routing + Expert Bucketing)
// ----------------------------------------------------------------------------
struct GraphMoeRouteParams {
    uint S, E, top_k, router_kind, norm_topk_prob, has_bias, has_per_expert_scale;
    float route_scale;
};

kernel void graph_moe_route_topk_bf16(
    const device bfloat16_t* logits         [[buffer(0)]],
    const device float* router_bias         [[buffer(1)]],
    const device float* per_expert_scale    [[buffer(2)]],
    device uint* out_ids                    [[buffer(3)]],
    device float* out_weights               [[buffer(4)]],
    constant GraphMoeRouteParams& p         [[buffer(5)]],
    uint row                                [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]]
) {
    if (row >= p.S || p.E == 0u || p.E > 512u || p.top_k == 0u || p.top_k > 16u) return;
    threadgroup float tg_raw[512], tg_rank[512], tg_red[8];
    threadgroup uint tg_used[512];
    const device bfloat16_t* lr = logits + (ulong)row * p.E;
    const uint sgid = tid >> 5u, lane = tid & 31u;

    for (uint e = tid; e < p.E; e += 256u) {
        const float lv = float(lr[e]), bv = (p.has_bias != 0u) ? router_bias[e] : 0.0f;
        if (p.router_kind == 2u) {
            const float sig = 1.0f / (1.0f + exp(-lv));
            tg_raw[e] = sig; tg_rank[e] = sig + bv;
        } else {
            tg_raw[e] = lv + bv; tg_rank[e] = lv + bv;
        }
        tg_used[e] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.router_kind == 0u) {
        float lmax = -INFINITY;
        for (uint e = tid; e < p.E; e += 256u) lmax = max(lmax, tg_raw[e]);
        lmax = simd_max(lmax);
        if (lane == 0u) tg_red[sgid] = lmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            const float m = simd_max((lane < 8u) ? tg_red[lane] : -INFINITY);
            if (lane == 0u) tg_red[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float row_max = tg_red[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float lsum = 0.0f;
        for (uint e = tid; e < p.E; e += 256u) { const float w = exp(tg_raw[e] - row_max); tg_raw[e] = w; lsum += w; }
        const float s = dmlx_tg_sum256(lsum, tg_red, tid);
        const float inv_sum = (s > 0.0f) ? (1.0f / s) : 0.0f;
        for (uint e = tid; e < p.E; e += 256u) { const float prob = tg_raw[e] * inv_sum; tg_raw[e] = prob; tg_rank[e] = prob; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup int tg_i[8];
    threadgroup uint sel_id[16];
    threadgroup float sel_w[16];
    for (uint k = 0u; k < p.top_k; ++k) {
        float lv = -INFINITY; int li = 0x7FFFFFFF;
        for (uint e = tid; e < p.E; e += 256u) {
            if (tg_used[e] == 0u && tg_rank[e] > lv) { lv = tg_rank[e]; li = int(e); }
        }
        float gv; int gi;
        dmlx_tg_argmax256(lv, li, tid, tg_red, tg_i, gv, gi);
        if (tid == 0u) {
            const uint best_e = uint(max(gi, 0));
            tg_used[best_e] = 1u; sel_id[k] = best_e; sel_w[k] = tg_raw[best_e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        if (p.router_kind == 1u) {
            float m = -INFINITY, s = 0.0f;
            for (uint k = 0u; k < p.top_k; ++k) m = max(m, sel_w[k]);
            for (uint k = 0u; k < p.top_k; ++k) { sel_w[k] = exp(sel_w[k] - m); s += sel_w[k]; }
            const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
            for (uint k = 0u; k < p.top_k; ++k) sel_w[k] *= inv;
        } else if (p.norm_topk_prob != 0u) {
            float s = 0.0f;
            for (uint k = 0u; k < p.top_k; ++k) s += sel_w[k];
            const float inv = 1.0f / (s + 1e-20f);
            for (uint k = 0u; k < p.top_k; ++k) sel_w[k] *= inv;
        }
        const ulong base = (ulong)row * p.top_k;
        for (uint k = 0u; k < p.top_k; ++k) {
            const uint eid = sel_id[k];
            float w = sel_w[k] * p.route_scale;
            if (p.has_per_expert_scale != 0u) w *= per_expert_scale[eid];
            out_ids[base + k] = eid; out_weights[base + k] = w;
        }
    }
}

struct GraphMoePackParams { uint S, E, top_k, inter_dim, hidden_dim, _pad0; };

kernel void graph_moe_bucket_pack(
    const device uint* topk_ids     [[buffer(0)]],
    device uint* work_experts       [[buffer(1)]],
    device uint* work_offsets       [[buffer(2)]],
    device uint* work_counts        [[buffer(3)]],
    device uint* work_pairs         [[buffer(4)]],
    device uint* indirect_gu        [[buffer(5)]],
    device uint* indirect_dn        [[buffer(6)]],
    constant GraphMoePackParams& p  [[buffer(7)]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    if (p.E == 0u || p.E > 512u) return;
    threadgroup atomic_uint tg_cnt[512], tg_cur[512];
    threadgroup uint tg_off[512];

    for (uint e = tid; e < p.E; e += 256u) {
        atomic_store_explicit(&tg_cnt[e], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_cur[e], 0u, memory_order_relaxed);
        tg_off[e] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total = p.S * p.top_k;
    for (uint i = tid; i < total; i += 256u) {
        atomic_fetch_add_explicit(&tg_cnt[min(topk_ids[i], p.E - 1u)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint n_active = 0u, running = 0u;
        for (uint e = 0u; e < p.E; ++e) {
            const uint c = atomic_load_explicit(&tg_cnt[e], memory_order_relaxed);
            if (c > 0u) {
                work_experts[n_active] = e; work_offsets[n_active] = running; work_counts[n_active] = c;
                tg_off[e] = running; running += c; n_active += 1u;
            }
        }
        indirect_gu[0] = (p.inter_dim + 7u) >> 3; indirect_gu[1] = n_active; indirect_gu[2] = 1u;
        indirect_dn[0] = (p.hidden_dim + 7u) >> 3; indirect_dn[1] = n_active; indirect_dn[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += 256u) {
        const uint eid = min(topk_ids[i], p.E - 1u);
        const uint pos = tg_off[eid] + atomic_fetch_add_explicit(&tg_cur[eid], 1u, memory_order_relaxed);
        const uint tok = i / p.top_k;
        work_pairs[pos] = (tok << 8u) | (i - tok * p.top_k);
    }
}

struct GraphMoeSpecPackParams { uint S, E, top_k, inter_dim, hidden_dim, layer, gate_after, _pad0; };

kernel void graph_moe_bucket_pack_stream_spec(
    const device uint* topk_ids         [[buffer(0)]],
    device uint* work_experts           [[buffer(1)]],
    device uint* work_offsets           [[buffer(2)]],
    device uint* work_counts            [[buffer(3)]],
    device uint* work_pairs             [[buffer(4)]],
    device uint* indirect_gu            [[buffer(5)]],
    device uint* indirect_dn            [[buffer(6)]],
    device uint* indirect_saved         [[buffer(7)]],
    const device uint* resident_map     [[buffer(8)]],
    device uint* gate_args              [[buffer(9)]],
    device uint* spec_status            [[buffer(10)]],
    device uchar* trace_cnt             [[buffer(11)]],
    constant GraphMoeSpecPackParams& p  [[buffer(12)]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    if (p.E == 0u || p.E > 512u) return;
    threadgroup atomic_uint tg_cnt[512], tg_cur[512];
    threadgroup uint tg_off[512];
    threadgroup uint tg_any_miss;

    for (uint e = tid; e < p.E; e += 256u) {
        atomic_store_explicit(&tg_cnt[e], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_cur[e], 0u, memory_order_relaxed);
        tg_off[e] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total = p.S * p.top_k;
    for (uint i = tid; i < total; i += 256u) {
        atomic_fetch_add_explicit(&tg_cnt[min(topk_ids[i], p.E - 1u)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint n_active = 0u, running = 0u, any_miss = 0u;
        for (uint e = 0u; e < p.E; ++e) {
            const uint c = atomic_load_explicit(&tg_cnt[e], memory_order_relaxed);
            trace_cnt[e] = uchar(min(c, 255u));
            if (c > 0u) {
                work_experts[n_active] = e; work_offsets[n_active] = running; work_counts[n_active] = c;
                tg_off[e] = running; running += c; n_active += 1u;
                if (resident_map[e] == 0xFFFFFFFFu) any_miss = 1u;
            }
        }
        tg_any_miss = any_miss;
        const uint gu_gx = (p.inter_dim + 7u) >> 3;
        const uint dn_gx = (p.hidden_dim + 7u) >> 3;
        if (any_miss == 0u) {
            indirect_gu[0] = gu_gx; indirect_gu[1] = n_active; indirect_gu[2] = 1u;
            indirect_dn[0] = dn_gx; indirect_dn[1] = n_active; indirect_dn[2] = 1u;
        } else {
            indirect_saved[0] = gu_gx; indirect_saved[1] = n_active; indirect_saved[2] = 1u;
            indirect_saved[3] = dn_gx; indirect_saved[4] = n_active; indirect_saved[5] = 1u;
            indirect_gu[0] = 0u; indirect_gu[1] = 0u; indirect_gu[2] = 0u;
            indirect_dn[0] = 0u; indirect_dn[1] = 0u; indirect_dn[2] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += 256u) {
        const uint eid = min(topk_ids[i], p.E - 1u);
        const uint pos = tg_off[eid] + atomic_fetch_add_explicit(&tg_cur[eid], 1u, memory_order_relaxed);
        const uint tok = i / p.top_k;
        work_pairs[pos] = (tok << 8u) | (i - tok * p.top_k);
    }

    if (tg_any_miss != 0u) {
        dmlx_stream_gate_abort(gate_args, spec_status, p.layer, p.gate_after, tid, 256u);
    }
}

struct GraphMoeGemmParams { uint N, K, top_k, flag, w_is_f32, _pad; };
struct GraphMoeStreamGemmParams {
    uint N, K, top_k, flag;
    uint slot_stride, w0_off, sc0_off, bs0_off;
    uint w1_off, sc1_off, bs1_off, _pad;
};

// Unified Q4_G64 (vectorized bfloat4 + half2 nibble unpack) and dense BF16/F32 expert gate+up+act.
template <bool IS_Q4, bool SINGLE_EXPERT>
static inline void graph_moe_gate_up_impl(
    const device bfloat16_t* x,
    const device uchar* gate_raw, const device bfloat16_t* gate_s, const device bfloat16_t* gate_b,
    const device uchar* up_raw, const device bfloat16_t* up_s, const device bfloat16_t* up_b,
    const device uint* work_experts, const device uint* work_offsets,
    const device uint* work_counts, const device uint* work_pairs,
    device bfloat16_t* moe_mid, constant GraphMoeGemmParams& p, uint2 tgid, uint tid
) {
    const uint row = tgid.x * 8u + (tid >> 5u), lane = tid & 31u;
    if (row >= p.N) return;
    const uint eid = work_experts[tgid.y], off = work_offsets[tgid.y], cnt = work_counts[tgid.y];
    const ulong row_global = SINGLE_EXPERT ? (ulong)row : ((ulong)eid * p.N + row);

    for (uint p0 = 0u; p0 < cnt; p0 += 4u) {
        const uint m_cnt = min(4u, cnt - p0);
        uint toks[4]; float ag[4] = {0, 0, 0, 0}, au[4] = {0, 0, 0, 0};
        for (uint m = 0u; m < m_cnt; ++m) toks[m] = work_pairs[off + p0 + m] >> 8u;

        if (IS_Q4) {
            const uint kw = p.K >> 3, ng = p.K >> 6;
            const device uint* gw = reinterpret_cast<const device uint*>(gate_raw) + row_global * kw;
            const device uint* uw = reinterpret_cast<const device uint*>(up_raw) + row_global * kw;
            const device bfloat16_t* gs = gate_s + row_global * ng, *gb = gate_b + row_global * ng;
            const device bfloat16_t* us = up_s + row_global * ng, *ub = up_b + row_global * ng;
            for (uint wi = lane; wi < kw; wi += 32u) {
                const uint g = wi >> 3;
                float4 glo, ghi, ulo, uhi;
                graph_q4_unpack8(gw[wi], float(gs[g]), float(gb[g]), glo, ghi);
                graph_q4_unpack8(uw[wi], float(us[g]), float(ub[g]), ulo, uhi);
                const ulong col_base = (ulong)(wi << 3);
                for (uint m = 0u; m < m_cnt; ++m) {
                    const device bfloat4* xr4 = (const device bfloat4*)(x + (ulong)toks[m] * p.K + col_base);
                    const float4 x0 = float4(xr4[0]), x1 = float4(xr4[1]);
                    ag[m] += dot(x0, glo) + dot(x1, ghi);
                    au[m] += dot(x0, ulo) + dot(x1, uhi);
                }
            }
        } else if (p.w_is_f32 != 0u) {
            const device float* gw = reinterpret_cast<const device float*>(gate_raw) + row_global * p.K;
            const device float* uw = reinterpret_cast<const device float*>(up_raw) + row_global * p.K;
            for (uint k = lane; k < p.K; k += 32u) {
                const float gval = gw[k], uval = uw[k];
                for (uint m = 0u; m < m_cnt; ++m) {
                    const float xv = float(x[(ulong)toks[m] * p.K + k]);
                    ag[m] += xv * gval; au[m] += xv * uval;
                }
            }
        } else {
            const device bfloat16_t* gw = reinterpret_cast<const device bfloat16_t*>(gate_raw) + row_global * p.K;
            const device bfloat16_t* uw = reinterpret_cast<const device bfloat16_t*>(up_raw) + row_global * p.K;
            for (uint k = lane; k < p.K; k += 32u) {
                const float gval = float(gw[k]), uval = float(uw[k]);
                for (uint m = 0u; m < m_cnt; ++m) {
                    const float xv = float(x[(ulong)toks[m] * p.K + k]);
                    ag[m] += xv * gval; au[m] += xv * uval;
                }
            }
        }
        for (uint m = 0u; m < m_cnt; ++m) {
            const float gv = simd_sum(ag[m]), uv = simd_sum(au[m]);
            if (lane == 0u) moe_mid[(ulong)(off + p0 + m) * p.N + row] = bfloat16_t(graph_apply_act(gv, p.flag) * uv);
        }
    }
}

template <bool IS_Q4, bool SINGLE_EXPERT>
static inline void graph_moe_down_impl(
    const device bfloat16_t* moe_mid,
    const device uchar* down_raw, const device bfloat16_t* down_s, const device bfloat16_t* down_b,
    const device uint* work_experts, const device uint* work_offsets,
    const device uint* work_counts, const device uint* work_pairs,
    device bfloat16_t* moe_out, constant GraphMoeGemmParams& p, uint2 tgid, uint tid
) {
    const uint row = tgid.x * 8u + (tid >> 5u), lane = tid & 31u;
    if (row >= p.N) return;
    const uint eid = work_experts[tgid.y], off = work_offsets[tgid.y], cnt = work_counts[tgid.y];
    const ulong row_global = SINGLE_EXPERT ? (ulong)row : ((ulong)eid * p.N + row);

    for (uint p0 = 0u; p0 < cnt; p0 += 4u) {
        const uint m_cnt = min(4u, cnt - p0);
        float acc[4] = {0, 0, 0, 0};

        if (IS_Q4) {
            const uint kw = p.K >> 3, ng = p.K >> 6;
            const device uint* dw = reinterpret_cast<const device uint*>(down_raw) + row_global * kw;
            const device bfloat16_t* ds = down_s + row_global * ng, *db = down_b + row_global * ng;
            for (uint wi = lane; wi < kw; wi += 32u) {
                const uint g = wi >> 3;
                float4 wlo, whi;
                graph_q4_unpack8(dw[wi], float(ds[g]), float(db[g]), wlo, whi);
                const ulong col_base = (ulong)(wi << 3);
                for (uint m = 0u; m < m_cnt; ++m) {
                    const device bfloat4* xr4 = (const device bfloat4*)(moe_mid + (ulong)(off + p0 + m) * p.K + col_base);
                    acc[m] += dot(float4(xr4[0]), wlo) + dot(float4(xr4[1]), whi);
                }
            }
        } else if (p.flag != 0u) {
            const device float* dw = reinterpret_cast<const device float*>(down_raw) + row_global * p.K;
            for (uint k = lane; k < p.K; k += 32u) {
                const float wv = dw[k];
                for (uint m = 0u; m < m_cnt; ++m) acc[m] += float(moe_mid[(ulong)(off + p0 + m) * p.K + k]) * wv;
            }
        } else {
            const device bfloat16_t* dw = reinterpret_cast<const device bfloat16_t*>(down_raw) + row_global * p.K;
            for (uint k = lane; k < p.K; k += 32u) {
                const float wv = float(dw[k]);
                for (uint m = 0u; m < m_cnt; ++m) acc[m] += float(moe_mid[(ulong)(off + p0 + m) * p.K + k]) * wv;
            }
        }
        for (uint m = 0u; m < m_cnt; ++m) {
            const float val = simd_sum(acc[m]);
            if (lane == 0u) {
                const uint pair = work_pairs[off + p0 + m];
                moe_out[(ulong)((pair >> 8u) * p.top_k + (pair & 0xFFu)) * p.N + row] = bfloat16_t(val);
            }
        }
    }
}

kernel void graph_moe_gate_up_act_q4_g64(
    const device bfloat16_t* x [[buffer(0)]], const device uint* gate_w [[buffer(1)]],
    const device bfloat16_t* gate_s [[buffer(2)]], const device bfloat16_t* gate_b [[buffer(3)]],
    const device uint* up_w [[buffer(4)]], const device bfloat16_t* up_s [[buffer(5)]],
    const device bfloat16_t* up_b [[buffer(6)]], const device uint* work_experts [[buffer(7)]],
    const device uint* work_offsets [[buffer(8)]], const device uint* work_counts [[buffer(9)]],
    const device uint* work_pairs [[buffer(10)]], device bfloat16_t* moe_mid [[buffer(11)]],
    constant GraphMoeGemmParams& p [[buffer(12)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    graph_moe_gate_up_impl<true, false>(x, reinterpret_cast<const device uchar*>(gate_w), gate_s, gate_b,
        reinterpret_cast<const device uchar*>(up_w), up_s, up_b, work_experts, work_offsets, work_counts, work_pairs, moe_mid, p, tgid, tid);
}

kernel void graph_moe_gate_up_act_q4_g64_stream(
    const device bfloat16_t* x [[buffer(0)]], const device uchar* slab [[buffer(1)]],
    const device uint* slot_map [[buffer(2)]], const device uint* work_experts [[buffer(3)]],
    const device uint* work_offsets [[buffer(4)]], const device uint* work_counts [[buffer(5)]],
    const device uint* work_pairs [[buffer(6)]], device bfloat16_t* moe_mid [[buffer(7)]],
    constant GraphMoeStreamGemmParams& sp [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    const uint eid = work_experts[tgid.y];
    const uint slot = slot_map[eid];
    if (slot == 0xFFFFFFFFu) return;
    const device uchar* base = slab + (ulong)slot * (ulong)sp.slot_stride;
    const uint row = tgid.x * 8u + (tid >> 5u), lane = tid & 31u;
    if (row >= sp.N) return;
    const uint off = work_offsets[tgid.y], cnt = work_counts[tgid.y];
    const uint kw = sp.K >> 3, ng = sp.K >> 6;
    const device uint* gw = reinterpret_cast<const device uint*>(base + sp.w0_off) + (ulong)row * kw;
    const device uint* uw = reinterpret_cast<const device uint*>(base + sp.w1_off) + (ulong)row * kw;
    const device bfloat16_t* gs = reinterpret_cast<const device bfloat16_t*>(base + sp.sc0_off) + (ulong)row * ng;
    const device bfloat16_t* gb = reinterpret_cast<const device bfloat16_t*>(base + sp.bs0_off) + (ulong)row * ng;
    const device bfloat16_t* us = reinterpret_cast<const device bfloat16_t*>(base + sp.sc1_off) + (ulong)row * ng;
    const device bfloat16_t* ub = reinterpret_cast<const device bfloat16_t*>(base + sp.bs1_off) + (ulong)row * ng;
    for (uint p0 = 0u; p0 < cnt; p0 += 4u) {
        const uint m_cnt = min(4u, cnt - p0);
        uint toks[4]; float ag[4] = {0, 0, 0, 0}, au[4] = {0, 0, 0, 0};
        for (uint m = 0u; m < m_cnt; ++m) toks[m] = work_pairs[off + p0 + m] >> 8u;
        for (uint wi = lane; wi < kw; wi += 32u) {
            const uint g = wi >> 3;
            float4 glo, ghi, ulo, uhi;
            graph_q4_unpack8(gw[wi], float(gs[g]), float(gb[g]), glo, ghi);
            graph_q4_unpack8(uw[wi], float(us[g]), float(ub[g]), ulo, uhi);
            const ulong col_base = (ulong)(wi << 3);
            for (uint m = 0u; m < m_cnt; ++m) {
                const device bfloat4* xr4 = (const device bfloat4*)(x + (ulong)toks[m] * sp.K + col_base);
                const float4 x0 = float4(xr4[0]), x1 = float4(xr4[1]);
                ag[m] += dot(x0, glo) + dot(x1, ghi);
                au[m] += dot(x0, ulo) + dot(x1, uhi);
            }
        }
        for (uint m = 0u; m < m_cnt; ++m) {
            const float gv = simd_sum(ag[m]), uv = simd_sum(au[m]);
            if (lane == 0u) moe_mid[(ulong)(off + p0 + m) * sp.N + row] = bfloat16_t(graph_apply_act(gv, sp.flag) * uv);
        }
    }
}

kernel void graph_moe_gate_up_act_bf16(
    const device bfloat16_t* x [[buffer(0)]], const device uchar* gate_raw [[buffer(1)]],
    const device uchar* up_raw [[buffer(2)]], const device uint* work_experts [[buffer(3)]],
    const device uint* work_offsets [[buffer(4)]], const device uint* work_counts [[buffer(5)]],
    const device uint* work_pairs [[buffer(6)]], device bfloat16_t* moe_mid [[buffer(7)]],
    constant GraphMoeGemmParams& p [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    graph_moe_gate_up_impl<false, false>(x, gate_raw, nullptr, nullptr, up_raw, nullptr, nullptr,
        work_experts, work_offsets, work_counts, work_pairs, moe_mid, p, tgid, tid);
}

kernel void graph_moe_down_q4_g64(
    const device bfloat16_t* moe_mid [[buffer(0)]], const device uint* down_w [[buffer(1)]],
    const device bfloat16_t* down_s [[buffer(2)]], const device bfloat16_t* down_b [[buffer(3)]],
    const device uint* work_experts [[buffer(4)]], const device uint* work_offsets [[buffer(5)]],
    const device uint* work_counts [[buffer(6)]], const device uint* work_pairs [[buffer(7)]],
    device bfloat16_t* moe_out [[buffer(8)]], constant GraphMoeGemmParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    graph_moe_down_impl<true, false>(moe_mid, reinterpret_cast<const device uchar*>(down_w), down_s, down_b,
        work_experts, work_offsets, work_counts, work_pairs, moe_out, p, tgid, tid);
}

kernel void graph_moe_down_q4_g64_stream(
    const device bfloat16_t* moe_mid [[buffer(0)]], const device uchar* slab [[buffer(1)]],
    const device uint* slot_map [[buffer(2)]], const device uint* work_experts [[buffer(3)]],
    const device uint* work_offsets [[buffer(4)]], const device uint* work_counts [[buffer(5)]],
    const device uint* work_pairs [[buffer(6)]], device bfloat16_t* moe_out [[buffer(7)]],
    constant GraphMoeStreamGemmParams& sp [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    const uint eid = work_experts[tgid.y];
    const uint slot = slot_map[eid];
    if (slot == 0xFFFFFFFFu) return;
    const device uchar* base = slab + (ulong)slot * (ulong)sp.slot_stride;
    const uint row = tgid.x * 8u + (tid >> 5u), lane = tid & 31u;
    if (row >= sp.N) return;
    const uint off = work_offsets[tgid.y], cnt = work_counts[tgid.y];
    const uint kw = sp.K >> 3, ng = sp.K >> 6;
    const device uint* dw = reinterpret_cast<const device uint*>(base + sp.w0_off) + (ulong)row * kw;
    const device bfloat16_t* ds = reinterpret_cast<const device bfloat16_t*>(base + sp.sc0_off) + (ulong)row * ng;
    const device bfloat16_t* db = reinterpret_cast<const device bfloat16_t*>(base + sp.bs0_off) + (ulong)row * ng;
    for (uint p0 = 0u; p0 < cnt; p0 += 4u) {
        const uint m_cnt = min(4u, cnt - p0);
        float acc[4] = {0, 0, 0, 0};
        for (uint wi = lane; wi < kw; wi += 32u) {
            const uint g = wi >> 3;
            float4 wlo, whi;
            graph_q4_unpack8(dw[wi], float(ds[g]), float(db[g]), wlo, whi);
            const ulong col_base = (ulong)(wi << 3);
            for (uint m = 0u; m < m_cnt; ++m) {
                const device bfloat4* xr4 = (const device bfloat4*)(moe_mid + (ulong)(off + p0 + m) * sp.K + col_base);
                acc[m] += dot(float4(xr4[0]), wlo) + dot(float4(xr4[1]), whi);
            }
        }
        for (uint m = 0u; m < m_cnt; ++m) {
            const float val = simd_sum(acc[m]);
            if (lane == 0u) {
                const uint pair = work_pairs[off + p0 + m];
                moe_out[(ulong)((pair >> 8u) * sp.top_k + (pair & 0xFFu)) * sp.N + row] = bfloat16_t(val);
            }
        }
    }
}

kernel void graph_moe_down_bf16(
    const device bfloat16_t* moe_mid [[buffer(0)]], const device uchar* down_raw [[buffer(1)]],
    const device uint* work_experts [[buffer(2)]], const device uint* work_offsets [[buffer(3)]],
    const device uint* work_counts [[buffer(4)]], const device uint* work_pairs [[buffer(5)]],
    device bfloat16_t* moe_out [[buffer(6)]], constant GraphMoeGemmParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    graph_moe_down_impl<false, false>(moe_mid, down_raw, nullptr, nullptr,
        work_experts, work_offsets, work_counts, work_pairs, moe_out, p, tgid, tid);
}

struct GraphMoeReduceParams { uint S, H, top_k, has_shared, has_shared_gate, _pad; };

kernel void graph_moe_weighted_reduce_bf16(
    const device bfloat16_t* moe_out        [[buffer(0)]],
    const device float* topk_weights        [[buffer(1)]],
    const device bfloat16_t* shared_out     [[buffer(2)]],
    const device bfloat16_t* shared_gate    [[buffer(3)]],
    device bfloat16_t* out                  [[buffer(4)]],
    constant GraphMoeReduceParams& p        [[buffer(5)]],
    uint2 gid                               [[thread_position_in_grid]]
) {
    if (gid.x >= p.H || gid.y >= p.S) return;
    float sum = 0.0f;
    const ulong w_base = (ulong)gid.y * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        sum += topk_weights[w_base + k] * float(moe_out[(w_base + k) * p.H + gid.x]);
    }
    if (p.has_shared != 0u) {
        const float sg = (p.has_shared_gate != 0u) ? (1.0f / (1.0f + exp(-float(shared_gate[gid.y])))) : 1.0f;
        sum += sg * float(shared_out[(ulong)gid.y * p.H + gid.x]);
    }
    out[(ulong)gid.y * p.H + gid.x] = bfloat16_t(sum);
}
