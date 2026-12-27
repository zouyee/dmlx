// Preamble is prepended by dmlx_compile_library() from metal_kernels_common.h.
constant constexpr int MAX_L = 16;
constant constexpr uint PF_MAX_L = 2432u;

// ============================================================
// 1. Norms & Tap Copy (H = 2304, 576 threads = 18 simdgroups, 4 ch/thread)
// ============================================================
template <typename InT, bool FAST_RSQRT = false>
static inline float ink2_rms_load_inv4(
    const device InT* xp, uint H, float eps,
    threadgroup float* red, uint lid, thread float v[4]
) {
    float acc = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        v[i] = float(xp[i]);
        acc += v[i] * v[i];
    }
    const float ms = dmlx_tg_sum(acc, red, lid & 31u, lid >> 5, (H / 4u + 31u) / 32u) / float(H) + eps;
    return FAST_RSQRT ? rsqrt(ms) : metal::precise::rsqrt(ms);
}

kernel void ink2_embed_norm(
    const device bfloat16_t* x_in  [[buffer(0)]],
    const device bfloat16_t* w     [[buffer(1)]],
    device bfloat16_t* h_out       [[buffer(2)]],
    constant uint* params          [[buffer(3)]], // [H, eps_bits]
    uint lid                       [[thread_index_in_threadgroup]],
    uint row                       [[threadgroup_position_in_grid]]
) {
    const uint H = params[0], c0 = lid * 4u;
    threadgroup float red[33];
    float v[4];
    const float inv = ink2_rms_load_inv4(x_in + ulong(row) * ulong(H) + c0, H, as_type<float>(params[1]), red, lid, v);
    device bfloat16_t* yp = h_out + ulong(row) * ulong(H) + c0;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) yp[i] = bfloat16_t(float(w[c0 + i]) * (v[i] * inv));
}

template <typename InT>
kernel void ink2_unweighted_rmsnorm_tpl(
    const device InT* x_in         [[buffer(0)]],
    device float* out_f32          [[buffer(1)]],
    constant uint* params          [[buffer(2)]], // [H, eps_bits]
    uint lid                       [[thread_index_in_threadgroup]],
    uint row                       [[threadgroup_position_in_grid]]
) {
    const uint H = params[0], c0 = lid * 4u;
    threadgroup float red[33];
    float v[4];
    const float inv = ink2_rms_load_inv4(x_in + ulong(row) * ulong(H) + c0, H, as_type<float>(params[1]), red, lid, v);
    device float* yp = out_f32 + ulong(row) * ulong(H) + c0;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) yp[i] = v[i] * inv;
}

template [[host_name("ink2_unweighted_rmsnorm_bf16")]]
kernel void ink2_unweighted_rmsnorm_tpl<bfloat16_t>(const device bfloat16_t*, device float*, constant uint*, uint, uint);
template [[host_name("ink2_unweighted_rmsnorm_f32")]]
kernel void ink2_unweighted_rmsnorm_tpl<float>(const device float*, device float*, constant uint*, uint, uint);

kernel void ink2_weighted_rmsnorm_bf16_to_half(
    const device bfloat16_t* x_in  [[buffer(0)]],
    const device float* w          [[buffer(1)]],
    device half* out_half          [[buffer(2)]],
    constant uint* params          [[buffer(3)]], // [H, eps_bits]
    uint lid                       [[thread_index_in_threadgroup]],
    uint row                       [[threadgroup_position_in_grid]]
) {
    const uint H = params[0], c0 = lid * 4u;
    threadgroup float red[33];
    float v[4];
    const float inv = ink2_rms_load_inv4(x_in + ulong(row) * ulong(H) + c0, H, as_type<float>(params[1]), red, lid, v);
    device half* yp = out_half + ulong(row) * ulong(H) + c0;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) yp[i] = half(bfloat16_t(w[c0 + i] * (v[i] * inv)));
}

template <typename WT, bool ALWAYS_WRITE_BF16>
kernel void ink2_weighted_rmsnorm_f32_tpl(
    const device float* x_in       [[buffer(0)]],
    const device WT* w             [[buffer(1)]],
    device half* out_half          [[buffer(2)]],
    device bfloat16_t* out_bf16    [[buffer(3)]],
    constant uint* params          [[buffer(4)]], // [H, eps_bits, write_bf16]
    uint lid                       [[thread_index_in_threadgroup]],
    uint row                       [[threadgroup_position_in_grid]]
) {
    const uint H = params[0], c0 = lid * 4u;
    const bool write_bf16 = ALWAYS_WRITE_BF16 || (params[2] != 0u);
    threadgroup float red[33];
    float v[4];
    const float inv = ink2_rms_load_inv4(x_in + ulong(row) * ulong(H) + c0, H, as_type<float>(params[1]), red, lid, v);
    device half* yh = out_half + ulong(row) * ulong(H) + c0;
    device bfloat16_t* yb = out_bf16 + ulong(row) * ulong(H) + c0;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        const bfloat16_t bv = bfloat16_t(float(w[c0 + i]) * (v[i] * inv));
        yh[i] = half(bv);
        if (write_bf16) yb[i] = bv;
    }
}

template [[host_name("ink2_weighted_rmsnorm_f32")]]
kernel void ink2_weighted_rmsnorm_f32_tpl<float, false>(const device float*, const device float*, device half*, device bfloat16_t*, constant uint*, uint, uint);
template [[host_name("ink2_final_norm_bf16")]]
kernel void ink2_weighted_rmsnorm_f32_tpl<bfloat16_t, true>(const device float*, const device bfloat16_t*, device half*, device bfloat16_t*, constant uint*, uint, uint);

// Weighted RMSNorm on 3 QKV f32 streams [3, STRIDE_L, H] -> [3, STRIDE_L, H] half in 1 dispatch
template <uint STRIDE_L, bool FAST_RSQRT>
kernel void ink2_weighted_rmsnorm_f32_qkv_tpl(
    const device float* x_in       [[buffer(0)]],
    const device float* w0         [[buffer(1)]],
    const device float* w1         [[buffer(2)]],
    const device float* w2         [[buffer(3)]],
    device half* out_half          [[buffer(4)]],
    constant uint* params          [[buffer(5)]], // [H, eps_bits]
    uint lid                       [[thread_index_in_threadgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]] // (row, s)
) {
    const uint H = params[0], s = tgid.y, c0 = lid * 4u;
    const ulong off = (ulong(s) * ulong(STRIDE_L) + ulong(tgid.x)) * ulong(H) + c0;
    threadgroup float red[33];
    float v[4];
    const float inv = ink2_rms_load_inv4<float, FAST_RSQRT>(x_in + off, H, as_type<float>(params[1]), red, lid, v);
    const device float* w = (s == 0u) ? w0 : ((s == 1u) ? w1 : w2);
    device half* yh = out_half + off;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) yh[i] = half(bfloat16_t(w[c0 + i] * (v[i] * inv)));
}

template [[host_name("ink2_weighted_rmsnorm_f32_qkv")]]
kernel void ink2_weighted_rmsnorm_f32_qkv_tpl<uint(MAX_L), false>(const device float*, const device float*, const device float*, const device float*, device half*, constant uint*, uint, uint2);
template [[host_name("ink2_pf_weighted_rmsnorm_f32_qkv")]]
kernel void ink2_weighted_rmsnorm_f32_qkv_tpl<PF_MAX_L, true>(const device float*, const device float*, const device float*, const device float*, device half*, constant uint*, uint, uint2);

kernel void ink2_copy_tap(
    const device bfloat16_t* h     [[buffer(0)]],
    device bfloat16_t* tap         [[buffer(1)]],
    constant uint* params          [[buffer(2)]], // [H, num_taps, slot]
    uint2 gid                      [[thread_position_in_grid]]
) {
    dmlx_copy_tap_impl(h, tap, params[0], params[2], params[1], gid);
}

template <typename T>
kernel void ink2_copy_tpl(
    const device T* src            [[buffer(0)]],
    device T* dst                  [[buffer(1)]],
    constant uint* count           [[buffer(2)]],
    uint gid                       [[thread_position_in_grid]]
) {
    if (gid < count[0]) dst[gid] = src[gid];
}

template [[host_name("ink2_copy_f32")]]
kernel void ink2_copy_tpl<float>(const device float*, device float*, constant uint*, uint);
template [[host_name("ink2_copy_bf16")]]
kernel void ink2_copy_tpl<bfloat16_t>(const device bfloat16_t*, device bfloat16_t*, constant uint*, uint);

// ============================================================
// 2. Depth Attention (AttnRes): NB blocks [NB, STRIDE_L, H] + partial [STRIDE_L, H]
//    x queries [Q, H] -> out [Q, STRIDE_L, H] f32.
// ============================================================
template <uint STRIDE_L, bool FAST_MATH>
kernel void ink2_depth_attention_tpl(
    const device float* blocks     [[buffer(0)]],
    const device float* partial    [[buffer(1)]],
    const device float* qry        [[buffer(2)]],
    device float* out              [[buffer(3)]],
    constant uint* params          [[buffer(4)]], // [H, NB, Q, qscale_bits]
    uint lid                       [[thread_index_in_threadgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]]
) {
    const uint H = params[0], NB = params[1], Q = params[2];
    const float qscale = as_type<float>(params[3]);
    const uint NS = NB + 1u, NSG = H / 128u;
    const uint lane = lid & 31u, sg = lid >> 5, row = tgid.y, c0 = lid * 4u;

    threadgroup float red[4 * 8 * 18];
    float4 s[8];
    for (uint j = 0; j < NB; ++j) {
        s[j] = *((const device float4*)(blocks + (ulong(j) * ulong(STRIDE_L) + ulong(row)) * ulong(H) + c0));
    }
    s[NB] = *((const device float4*)(partial + ulong(row) * ulong(H) + c0));

    for (uint q = 0; q < Q; ++q) {
        const float4 v = *((const device float4*)(qry + ulong(q) * ulong(H) + c0)) * qscale;
        for (uint j = 0; j < NS; ++j) {
            const float d = simd_sum(dot(s[j], v));
            if (lane == 0u) red[(q * NS + j) * NSG + sg] = d;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint q = 0; q < Q; ++q) {
        float sc[8];
        float mx = -INFINITY;
        for (uint j = 0; j < NS; ++j) {
            float a = 0.0f;
            for (uint g = 0; g < NSG; ++g) a += red[(q * NS + j) * NSG + g];
            sc[j] = a;
            mx = max(mx, a);
        }
        float nrm = 0.0f;
        for (uint j = 0; j < NS; ++j) {
            sc[j] = FAST_MATH ? metal::fast::exp(sc[j] - mx) : metal::precise::exp(sc[j] - mx);
            nrm += sc[j];
        }
        const float inv_nrm = FAST_MATH ? (1.0f / nrm) : 0.0f;
        float4 o = float4(0.0f);
        for (uint j = 0; j < NS; ++j) {
            const float wj = FAST_MATH ? (sc[j] * inv_nrm) : metal::precise::divide(sc[j], nrm);
            o = fma(float4(wj), s[j], o);
        }
        *((device float4*)(out + (ulong(q) * ulong(STRIDE_L) + ulong(row)) * ulong(H) + c0)) = o;
    }
}

template [[host_name("ink2_depth_attention")]]
kernel void ink2_depth_attention_tpl<uint(MAX_L), false>(const device float*, const device float*, const device float*, device float*, constant uint*, uint, uint2);
template [[host_name("ink2_pf_depth_attention")]]
kernel void ink2_depth_attention_tpl<PF_MAX_L, true>(const device float*, const device float*, const device float*, device float*, constant uint*, uint, uint2);

// ============================================================
// 3. Message Gates: Join -> Down (bf16 [G,R,2H]) -> Fused Mix+Norm
// ============================================================
template <uint STRIDE_L>
kernel void ink2_gate_join_tpl(
    const device float* hid        [[buffer(0)]],
    const device float* msg        [[buffer(1)]],
    device bfloat16_t* jn          [[buffer(2)]],
    constant uint* params          [[buffer(3)]], // [H, hb_multi, moff, eps_bits]
    uint lid                       [[thread_index_in_threadgroup]],
    uint3 tgid                     [[threadgroup_position_in_grid]] // (0, row, g)
) {
    const uint H = params[0], hb_multi = params[1], moff = params[2];
    const float eps = as_type<float>(params[3]);
    const uint row = tgid.y, g = tgid.z, c0 = lid * 4u;
    threadgroup float red[33];
    float hv[4], mv[4];
    const float ih = ink2_rms_load_inv4(hid + (ulong(hb_multi ? g : 0u) * ulong(STRIDE_L) + ulong(row)) * ulong(H) + c0, H, eps, red, lid, hv);
    const float im = ink2_rms_load_inv4(msg + (ulong(moff + g) * ulong(STRIDE_L) + ulong(row)) * ulong(H) + c0, H, eps, red, lid, mv);
    device bfloat16_t* dst = jn + (ulong(g) * ulong(STRIDE_L) + ulong(row)) * ulong(2u * H) + c0;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        dst[i] = bfloat16_t(hv[i] * ih);
        dst[H + i] = bfloat16_t(mv[i] * im);
    }
}

template [[host_name("ink2_gate_join")]]
kernel void ink2_gate_join_tpl<uint(MAX_L)>(const device float*, const device float*, device bfloat16_t*, constant uint*, uint, uint3);
template [[host_name("ink2_pf_gate_join")]]
kernel void ink2_gate_join_tpl<PF_MAX_L>(const device float*, const device float*, device bfloat16_t*, constant uint*, uint, uint3);

inline float4 ink2_bf4_to_f4(ulong raw) {
    const vec<bfloat16_t, 4> v = as_type<vec<bfloat16_t, 4>>(raw);
    return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}

template <uint STRIDE_L, uint MR>
static inline void ink2_gate_down_2r_impl(
    const device bfloat16_t* jn, const device bfloat16_t* dw, device float* pf,
    uint K, uint R, uint g, uint r0, uint l0, uint lt,
    uint tid, uint lane, uint sg, threadgroup float* red
) {
    const uint r1 = min(r0 + 1u, R - 1u);
    const device bfloat16_t* wr0 = dw + (ulong(g) * ulong(R) + ulong(r0)) * ulong(K);
    const device bfloat16_t* wr1 = dw + (ulong(g) * ulong(R) + ulong(r1)) * ulong(K);
    const device bfloat16_t* jg = jn + (ulong(g) * ulong(STRIDE_L) + ulong(l0)) * ulong(K);
    const device bfloat16_t* xp[MR];
    float a[MR], b[MR];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < MR; ++i) {
        xp[i] = jg + ulong(min(i, lt - 1u)) * ulong(K);
        a[i] = 0.0f; b[i] = 0.0f;
    }
    for (uint k = tid * 8u; k < K; k += 192u * 8u) {
        const ulong2 rw0 = *((const device ulong2*)(wr0 + k));
        const ulong2 rw1 = *((const device ulong2*)(wr1 + k));
        const float4 w0a = ink2_bf4_to_f4(rw0.x), w0b = ink2_bf4_to_f4(rw0.y);
        const float4 w1a = ink2_bf4_to_f4(rw1.x), w1b = ink2_bf4_to_f4(rw1.y);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < MR; ++i) {
            const ulong2 rx = *((const device ulong2*)(xp[i] + k));
            const float4 xa = ink2_bf4_to_f4(rx.x), xb = ink2_bf4_to_f4(rx.y);
            a[i] += dot(w0a, xa) + dot(w0b, xb);
            b[i] += dot(w1a, xa) + dot(w1b, xb);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < MR; ++i) { a[i] = simd_sum(a[i]); b[i] = simd_sum(b[i]); }
    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < MR; ++i) { red[sg * 16u + i] = a[i]; red[sg * 16u + 8u + i] = b[i]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < lt) {
        float ta = 0.0f, tb = 0.0f;
        #pragma unroll
        for (uint s = 0; s < 6u; ++s) { ta += red[s * 16u + tid]; tb += red[s * 16u + 8u + tid]; }
        const ulong row_base = (ulong(g) * ulong(STRIDE_L) + ulong(l0 + tid)) * ulong(R);
        pf[row_base + ulong(r0)] = ta;
        if (r0 + 1u < R) pf[row_base + ulong(r1)] = tb;
    }
}

// jn [G, MAX_L, 2*H] bf16 x dw [G, R, 2*H] bf16 -> pf [G, MAX_L, R] f32
kernel void ink2_gate_down(
    const device bfloat16_t* jn    [[buffer(0)]],
    const device bfloat16_t* dw    [[buffer(1)]],
    device float* pf               [[buffer(2)]],
    constant uint* params          [[buffer(3)]], // [H, R, L]
    uint tid                       [[thread_index_in_threadgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]] // (r_blk, g)
) {
    const uint K = 2u * params[0], R = params[1], L = params[2], g = tgid.y;
    const uint lane = tid & 31u, sg = tid >> 5;
    threadgroup float red[6 * 16];
    if (L <= 4u) {
        ink2_gate_down_2r_impl<uint(MAX_L), 4u>(jn, dw, pf, K, R, g, tgid.x * 2u, 0u, L, tid, lane, sg, red);
        return;
    }
    if (L <= 8u) {
        ink2_gate_down_2r_impl<uint(MAX_L), 8u>(jn, dw, pf, K, R, g, tgid.x * 2u, 0u, L, tid, lane, sg, red);
        return;
    }
    const uint r = tgid.x;
    const device bfloat16_t* wr = dw + (ulong(g) * ulong(R) + ulong(r)) * ulong(K);
    const device bfloat16_t* jg = jn + ulong(g) * ulong(MAX_L) * ulong(K);
    const device bfloat16_t* xp[16];
    float a[16];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 16u; ++i) { xp[i] = jg + ulong(min(i, L - 1u)) * ulong(K); a[i] = 0.0f; }
    for (uint k = tid * 8u; k < K; k += 192u * 8u) {
        const ulong2 rw = *((const device ulong2*)(wr + k));
        const float4 wa = ink2_bf4_to_f4(rw.x), wb = ink2_bf4_to_f4(rw.y);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 16u; ++i) {
            const ulong2 rx = *((const device ulong2*)(xp[i] + k));
            a[i] += dot(wa, ink2_bf4_to_f4(rx.x)) + dot(wb, ink2_bf4_to_f4(rx.y));
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 16u; ++i) a[i] = simd_sum(a[i]);
    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 16u; ++i) red[sg * 16u + i] = a[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < L) {
        float tot = 0.0f;
        #pragma unroll
        for (uint s = 0; s < 6u; ++s) tot += red[s * 16u + tid];
        pf[(ulong(g) * ulong(MAX_L) + ulong(tid)) * ulong(R) + ulong(r)] = tot;
    }
}

// 100% coalesced gate_mix: 16 lanes/channel read R=64 (16 x float4 = 256 contiguous bytes)
// ONCE across all L rows!
// Grid: (H/8 = 288, G), TG: (128, 1, 1) (4 simdgroups = 8 channels/TG).
kernel void ink2_gate_mix_norm(
    const device float* pf         [[buffer(0)]],
    const device float* gw         [[buffer(1)]],
    const device float* hid        [[buffer(2)]],
    const device float* msg        [[buffer(3)]],
    device float* out_f32          [[buffer(4)]],
    constant uint* params          [[buffer(5)]], // [H, R=64, hb_multi, moff, L]
    uint lid                       [[thread_index_in_threadgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]] // (blk, g)
) {
    const uint H = params[0];
    const uint R = params[1];
    const uint hb_multi = params[2];
    const uint moff = params[3];
    const uint L = params[4];
    const uint g = tgid.y;
    const uint sub = lid >> 4;       // 0..7 (8 channels/TG)
    const uint k4 = lid & 15u;       // 0..15 (16 x float4 = 64)
    const uint c = tgid.x * 8u + sub;

    threadgroup float tg_pf[MAX_L * 64];
    const uint total_pf = L * R;
    for (uint idx = lid; idx < total_pf; idx += 128u) {
        const uint r = idx / R;
        const uint k = idx % R;
        tg_pf[idx] = pf[(ulong(g) * ulong(MAX_L) + ulong(r)) * ulong(R) + k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (c >= H) return;
    const device float4* wf4 = (const device float4*)(gw + (ulong(g) * ulong(2u * H) + ulong(c)) * ulong(R));
    const device float4* wm4 = (const device float4*)(gw + (ulong(g) * ulong(2u * H) + ulong(H + c)) * ulong(R));
    const float4 wf_v = (k4 * 4u < R) ? wf4[k4] : float4(0.0f);
    const float4 wm_v = (k4 * 4u < R) ? wm4[k4] : float4(0.0f);

    const ulong h_g = ulong(hb_multi ? g : 0u) * ulong(MAX_L);
    const ulong m_g = ulong(moff + g) * ulong(MAX_L);
    const ulong o_g = ulong(g) * ulong(MAX_L);

    for (uint l = 0; l < L; ++l) {
        const uint base = l * R + k4 * 4u;
        const float4 pv = (k4 * 4u < R)
            ? float4(tg_pf[base], tg_pf[base + 1u], tg_pf[base + 2u], tg_pf[base + 3u])
            : float4(0.0f);
        float fa = dot(pv, wf_v);
        float ma = dot(pv, wm_v);
        fa += simd_shuffle_xor(fa, 8u); ma += simd_shuffle_xor(ma, 8u);
        fa += simd_shuffle_xor(fa, 4u); ma += simd_shuffle_xor(ma, 4u);
        fa += simd_shuffle_xor(fa, 2u); ma += simd_shuffle_xor(ma, 2u);
        fa += simd_shuffle_xor(fa, 1u); ma += simd_shuffle_xor(ma, 1u);
        if (k4 == 0u) {
            const float f = metal::precise::tanh(fa);
            const float m = metal::precise::tanh(ma);
            const float hv = hid[(h_g + ulong(l)) * ulong(H) + c];
            const float mv = msg[(m_g + ulong(l)) * ulong(H) + c];
            out_f32[(o_g + ulong(l)) * ulong(H) + c] = (1.0f - f) * hv + m * mv;
        }
    }
}

// ============================================================
// 4. Vectorized uint4 (128-bit) MMA QMM (4-bit affine, GS=64)
//    Delegates to dmlx_q4_mma_bn32_impl / dmlx_q4_mma_bn16_m16_impl in metal_common.metal.
// ============================================================
template <uint TAG>
kernel void ink2_qmm_in_proj_k2304_tpl(
    const device half* x_q           [[buffer(0)]],
    const device half* x_k           [[buffer(1)]],
    const device half* x_v           [[buffer(2)]],
    const device uint* w_q           [[buffer(3)]],
    const device bfloat16_t* scales  [[buffer(4)]],
    const device bfloat16_t* biases  [[buffer(5)]],
    device bfloat16_t* y_qrg         [[buffer(6)]],
    device bfloat16_t* y_k           [[buffer(7)]],
    device bfloat16_t* y_v           [[buffer(8)]],
    constant int* params             [[buffer(9)]], // [M, qrg_rows, k_rows, v_rows, tgs_q, tgs_k]
    uint sgid                        [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[(6 - 1) * 4 * 32];
    const int M = params[0], qrg_rows = params[1], k_rows = params[2], v_rows = params[3];
    const uint tgs_q = uint(params[4]), tgs_k = uint(params[5]), tgx = tgid.x;
    const device uchar* wb = (const device uchar*)w_q;
    if (tgx < tgs_q) {
        dmlx_q4_mma_bn32_impl<half, bfloat16_t, 2304, 6, true>(x_q, wb, scales, biases, y_qrg, part, M, 2304, qrg_rows, 0, 0, qrg_rows, sgid, lane, tgx, tgid.y);
    } else if (tgx < tgs_q + tgs_k) {
        dmlx_q4_mma_bn32_impl<half, bfloat16_t, 2304, 6, true>(x_k, wb, scales, biases, y_k, part, M, 2304, k_rows, qrg_rows, 0, k_rows, sgid, lane, tgx - tgs_q, tgid.y);
    } else {
        dmlx_q4_mma_bn32_impl<half, bfloat16_t, 2304, 6, true>(x_v, wb, scales, biases, y_v, part, M, 2304, v_rows, qrg_rows + k_rows, 0, v_rows, sgid, lane, tgx - tgs_q - tgs_k, tgid.y);
    }
}

template [[host_name("ink2_qmm_in_proj_k2304")]]
kernel void ink2_qmm_in_proj_k2304_tpl<0u>(const device half*, const device half*, const device half*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*, device bfloat16_t*, device bfloat16_t*, constant int*, uint, uint, uint2);
template [[host_name("ink2_pf_qmm_in_proj_k2304")]]
kernel void ink2_qmm_in_proj_k2304_tpl<1u>(const device half*, const device half*, const device half*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*, device bfloat16_t*, device bfloat16_t*, constant int*, uint, uint, uint2);

template <uint TAG>
kernel void ink2_qmm_bn32_k3072_tpl(
    const device half* x             [[buffer(0)]],
    const device uint* w_q           [[buffer(1)]],
    const device bfloat16_t* scales  [[buffer(2)]],
    const device bfloat16_t* biases  [[buffer(3)]],
    device bfloat16_t* y             [[buffer(4)]],
    constant int* params             [[buffer(5)]], // [M, N, w_row_off, y_col_off, y_stride]
    uint sgid                        [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[(8 - 1) * 4 * 32];
    dmlx_q4_mma_bn32_impl<half, bfloat16_t, 3072, 8, true>(
        x, (const device uchar*)w_q, scales, biases, y, part,
        params[0], 3072, params[1], params[2], params[3], params[4], sgid, lane, tgid.x, tgid.y);
}

template [[host_name("ink2_qmm_bn32_k3072")]]
kernel void ink2_qmm_bn32_k3072_tpl<0u>(const device half*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*, constant int*, uint, uint, uint2);
template [[host_name("ink2_pf_qmm_bn32_k3072")]]
kernel void ink2_qmm_bn32_k3072_tpl<1u>(const device half*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*, constant int*, uint, uint, uint2);

kernel void ink2_qmm_in_proj_k2304_m16(
    const device half* x_q           [[buffer(0)]],
    const device half* x_k           [[buffer(1)]],
    const device half* x_v           [[buffer(2)]],
    const device uint* w_q           [[buffer(3)]],
    const device bfloat16_t* scales  [[buffer(4)]],
    const device bfloat16_t* biases  [[buffer(5)]],
    device bfloat16_t* y_qrg         [[buffer(6)]],
    device bfloat16_t* y_k           [[buffer(7)]],
    device bfloat16_t* y_v           [[buffer(8)]],
    constant int* params             [[buffer(9)]],
    uint sgid                        [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tgx                         [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[(6 - 1) * 4 * 32];
    const int M = params[0], qrg_rows = params[1], k_rows = params[2], v_rows = params[3];
    const uint tgs_q = uint(params[4]), tgs_k = uint(params[5]);
    const device uchar* wb = (const device uchar*)w_q;
    if (tgx < tgs_q) {
        dmlx_q4_mma_bn16_m16_impl<half, bfloat16_t, 2304, 6, true>(x_q, wb, scales, biases, y_qrg, part, M, qrg_rows, 0, 0, qrg_rows, sgid, lane, tgx);
    } else if (tgx < tgs_q + tgs_k) {
        dmlx_q4_mma_bn16_m16_impl<half, bfloat16_t, 2304, 6, true>(x_k, wb, scales, biases, y_k, part, M, k_rows, qrg_rows, 0, k_rows, sgid, lane, tgx - tgs_q);
    } else {
        dmlx_q4_mma_bn16_m16_impl<half, bfloat16_t, 2304, 6, true>(x_v, wb, scales, biases, y_v, part, M, v_rows, qrg_rows + k_rows, 0, v_rows, sgid, lane, tgx - tgs_q - tgs_k);
    }
}

kernel void ink2_qmm_bn16_k3072_m16(
    const device half* x             [[buffer(0)]],
    const device uint* w_q           [[buffer(1)]],
    const device bfloat16_t* scales  [[buffer(2)]],
    const device bfloat16_t* biases  [[buffer(3)]],
    device bfloat16_t* y             [[buffer(4)]],
    constant int* params             [[buffer(5)]],
    uint sgid                        [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tgx                         [[threadgroup_position_in_grid]]
) {
    threadgroup float2 part[(8 - 1) * 4 * 32];
    dmlx_q4_mma_bn16_m16_impl<half, bfloat16_t, 3072, 8, true>(
        x, (const device uchar*)w_q, scales, biases, y, part,
        params[0], params[1], params[2], params[3], params[4], sgid, lane, tgx);
}

static inline float ink2_softcap_bf16(float x, float inv_cap, float cap) {
    return metal::precise::tanh(float(bfloat16_t(x)) * inv_cap) * cap;
}

// Fused lm_head QMM (K=2304, WK=6) + softcap tanh(x / cap) * cap -> f32 [M, V_unpadded]
template <bool IS_M16>
kernel void ink2_qmm_lmhead_softcap_tpl(
    const device half* x             [[buffer(0)]],
    const device uint* w_q           [[buffer(1)]],
    const device bfloat16_t* scales  [[buffer(2)]],
    const device bfloat16_t* biases  [[buffer(3)]],
    device float* y_f32              [[buffer(4)]],
    constant uint* params            [[buffer(5)]], // [M, V_unpadded, cap_bits]
    uint sgid                        [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint2 tgid                       [[threadgroup_position_in_grid]]
) {
    constexpr int K = 2304, WK = 6, BK = 128, GS = 64;
    constexpr long ROW_BYTES = long(K) / 2;
    constexpr int GROUPS = K / GS;
    const int M_all = int(params[0]), V = int(params[1]);
    const float cap = as_type<float>(params[2]), inv_cap = 1.0f / cap;
    const int m_base = IS_M16 ? 0 : (int(tgid.y) * 8);
    const int M = IS_M16 ? M_all : min(M_all - m_base, 8);
    if (M <= 0) return;
    x += long(m_base) * long(K);
    y_f32 += long(m_base) * long(V);

    const uint fm = dmlx_mma_fm(lane), fn_ = dmlx_mma_fn(lane);
    const long loc_col = long(tgid.x) * (IS_M16 ? 16 : 32);
    const device uchar* wb = (const device uchar*)w_q + 8 * fn_;
    const int g_off = int(fn_) >> 2;
    const int ra0 = int(fn_), ra1 = int(fn_) + 1;
    const device half* x0a = x + min(ra0, M - 1) * K + 16 * fm;
    const device half* x1a = x + min(ra1, M - 1) * K + 16 * fm;

    simdgroup_matrix<float, 8, 8> acc[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = simdgroup_matrix<float, 8, 8>(0.0f);

    if (!IS_M16) {
        const long c[4] = {
            min(loc_col + 0 + long(fm), long(V - 1)), min(loc_col + 8 + long(fm), long(V - 1)),
            min(loc_col + 16 + long(fm), long(V - 1)), min(loc_col + 24 + long(fm), long(V - 1))
        };
        for (int k = int(sgid) * BK; k < K; k += WK * BK) {
            const vec<half, 8> xa0 = dmlx_load_h8(x0a + k), xb0 = dmlx_load_h8(x0a + k + 8);
            const vec<half, 8> xa1 = dmlx_load_h8(x1a + k), xb1 = dmlx_load_h8(x1a + k + 8);
            const int kg = k / GS;
            const long k2 = long(k) / 2;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint4 wq = *((const device uint4*)(wb + c[n] * ROW_BYTES + k2));
                DMLX_Q4_HALF_MMA_STEP(acc[n], wq, scales[c[n] * GROUPS + g_off + kg], biases[c[n] * GROUPS + g_off + kg], xa0, xa1, xb0, xb1);
            }
        }
    } else {
        const int rb0 = int(fn_) + 8, rb1 = int(fn_) + 9;
        const device half* x0b = x + min(rb0, M - 1) * K + 16 * fm;
        const device half* x1b = x + min(rb1, M - 1) * K + 16 * fm;
        const long c0 = min(loc_col + 0 + long(fm), long(V - 1));
        const long c1 = min(loc_col + 8 + long(fm), long(V - 1));
        for (int k = int(sgid) * BK; k < K; k += WK * BK) {
            const vec<half, 8> xa0 = dmlx_load_h8(x0a + k), xb0 = dmlx_load_h8(x0a + k + 8);
            const vec<half, 8> xa1 = dmlx_load_h8(x1a + k), xb1 = dmlx_load_h8(x1a + k + 8);
            const vec<half, 8> ya0 = dmlx_load_h8(x0b + k), yb0 = dmlx_load_h8(x0b + k + 8);
            const vec<half, 8> ya1 = dmlx_load_h8(x1b + k), yb1 = dmlx_load_h8(x1b + k + 8);
            const int kg = k / GS;
            const long k2 = long(k) / 2;
            const uint4 wq0 = *((const device uint4*)(wb + c0 * ROW_BYTES + k2));
            const uint4 wq1 = *((const device uint4*)(wb + c1 * ROW_BYTES + k2));
            DMLX_Q4_HALF_MMA_STEP_M16(acc[0], acc[2], wq0, scales[c0 * GROUPS + g_off + kg], biases[c0 * GROUPS + g_off + kg], xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
            DMLX_Q4_HALF_MMA_STEP_M16(acc[1], acc[3], wq1, scales[c1 * GROUPS + g_off + kg], biases[c1 * GROUPS + g_off + kg], xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
        }
    }

    threadgroup float2 part[(WK - 1) * 4 * 32];
    if (sgid > 0u) {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            part[((int(sgid) - 1) * 4 + i) * 32 + int(lane)] = float2(acc[i].thread_elements()[0], acc[i].thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float2 t[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            t[i] = float2(acc[i].thread_elements()[0], acc[i].thread_elements()[1]);
            #pragma unroll
            for (int wk = 0; wk < WK - 1; ++wk) t[i] += part[(wk * 4 + i) * 32 + int(lane)];
        }
        if (!IS_M16) {
            if (ra0 < M) {
                const long base = long(ra0) * long(V);
                #pragma unroll
                for (int n = 0; n < 4; ++n) { const long y = loc_col + n * 8 + long(fm); if (y < V) y_f32[base + y] = ink2_softcap_bf16(t[n].x, inv_cap, cap); }
            }
            if (ra1 < M) {
                const long base = long(ra1) * long(V);
                #pragma unroll
                for (int n = 0; n < 4; ++n) { const long y = loc_col + n * 8 + long(fm); if (y < V) y_f32[base + y] = ink2_softcap_bf16(t[n].y, inv_cap, cap); }
            }
        } else {
            const long y0 = loc_col + long(fm), y1 = loc_col + 8 + long(fm);
            const int rows[4] = { ra0, ra1, int(fn_) + 8, int(fn_) + 9 };
            const float2 vals[4] = { float2(t[0].x, t[1].x), float2(t[0].y, t[1].y), float2(t[2].x, t[3].x), float2(t[2].y, t[3].y) };
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (rows[r] < M) {
                    const long base = long(rows[r]) * long(V);
                    if (y0 < V) y_f32[base + y0] = ink2_softcap_bf16(vals[r].x, inv_cap, cap);
                    if (y1 < V) y_f32[base + y1] = ink2_softcap_bf16(vals[r].y, inv_cap, cap);
                }
            }
        }
    }
}

template [[host_name("ink2_qmm_lmhead_softcap")]]
kernel void ink2_qmm_lmhead_softcap_tpl<false>(const device half*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, device float*, constant uint*, uint, uint, uint2);
template [[host_name("ink2_qmm_lmhead_softcap_m16")]]
kernel void ink2_qmm_lmhead_softcap_tpl<true>(const device half*, const device uint*, const device bfloat16_t*, const device bfloat16_t*, device float*, constant uint*, uint, uint, uint2);

// ============================================================
// 5. Tree Short Convolutions (K = 4, static & dynamic)
// ============================================================
static inline bfloat16_t ink2_sconv_static_val(
    const device bfloat16_t* x, const device bfloat16_t* st, const device bfloat16_t* w,
    const device int* idx, uint C, uint x_col_off, uint x_stride, uint has_state, uint ch, uint l
) {
    const bfloat16_t xv = x[ulong(l) * ulong(x_stride) + ulong(x_col_off) + ch];
    float acc = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 4u; ++k) {
        const uint wi = uint(idx[l * 4u + k]);
        const bfloat16_t wv = (wi < 3u)
            ? (has_state ? st[ulong(wi) * ulong(C) + ch] : bfloat16_t(0.0f))
            : x[ulong(wi - 3u) * ulong(x_stride) + ulong(x_col_off) + ch];
        acc += float(wv) * float(w[ulong(ch) * 4u + k]);
    }
    return bfloat16_t((float(bfloat16_t(acc)) + float(xv)) * (1.0f / metal::sqrt(5.0f)));
}

kernel void ink2_tree_sconv_static(
    const device bfloat16_t* x     [[buffer(0)]],
    const device bfloat16_t* st    [[buffer(1)]],
    const device bfloat16_t* w     [[buffer(2)]],
    const device int* idx          [[buffer(3)]],
    device bfloat16_t* out         [[buffer(4)]],
    constant uint* params          [[buffer(5)]], // [C, x_col_off, x_stride, has_state]
    uint2 gid                      [[thread_position_in_grid]]
) {
    const uint C = params[0];
    if (gid.x >= C) return;
    out[ulong(gid.y) * ulong(C) + gid.x] = ink2_sconv_static_val(x, st, w, idx, C, params[1], params[2], params[3], gid.x, gid.y);
}

kernel void ink2_copy_slice_bf16(
    const device bfloat16_t* src   [[buffer(0)]],
    device bfloat16_t* dst         [[buffer(1)]],
    constant uint* params          [[buffer(2)]], // [C, src_col_off, src_stride]
    uint2 gid                      [[thread_position_in_grid]]
) {
    const uint C = params[0];
    if (gid.x < C) {
        dst[ulong(gid.y) * ulong(C) + gid.x] = src[ulong(gid.y) * ulong(params[2]) + ulong(params[1]) + gid.x];
    }
}

kernel void ink2_tree_sconv_dynamic(
    const device bfloat16_t* x     [[buffer(0)]],
    const device bfloat16_t* dyn   [[buffer(1)]],
    const device bfloat16_t* st    [[buffer(2)]],
    const device float* sw         [[buffer(3)]],
    const device int* idx          [[buffer(4)]],
    device bfloat16_t* out         [[buffer(5)]],
    constant uint* params          [[buffer(6)]], // [C, heads, dyn_col_off, dyn_stride, has_state]
    uint2 gid                      [[thread_position_in_grid]]
) {
    const uint C = params[0], heads = params[1], dyn_col_off = params[2], dyn_stride = params[3], has_state = params[4];
    const uint ch = gid.x, l = gid.y;
    if (ch >= C) return;
    const uint head = ch / (C / heads);
    const bfloat16_t xv = x[ulong(l) * ulong(C) + ch];
    float sum = 0.0f;
    #pragma unroll
    for (uint lag = 0; lag < 4u; ++lag) {
        const uint wi = uint(idx[l * 4u + (3u - lag)]);
        const bfloat16_t wv = (wi < 3u)
            ? (has_state ? st[ulong(wi) * ulong(C) + ch] : bfloat16_t(0.0f))
            : x[ulong(wi - 3u) * ulong(C) + ch];
        const float dw = float(dyn[ulong(l) * ulong(dyn_stride) + ulong(dyn_col_off) + head * 4u + lag]);
        sum += float(wv) * (sw[ulong(lag) * ulong(C) + ch] + dw);
    }
    out[ulong(l) * ulong(C) + ch] = bfloat16_t((sum + float(xv)) * (1.0f / metal::sqrt(9.0f)));
}

kernel void ink2_post_attn_conv_res(
    const device bfloat16_t* x     [[buffer(0)]],
    const device bfloat16_t* st    [[buffer(1)]],
    const device bfloat16_t* w     [[buffer(2)]],
    const device bfloat16_t* hid   [[buffer(3)]],
    const device int* idx          [[buffer(4)]],
    device float* out_res          [[buffer(5)]],
    constant uint* params          [[buffer(6)]], // [H, has_res, has_state]
    uint2 gid                      [[thread_position_in_grid]]
) {
    const uint H = params[0], ch = gid.x, l = gid.y;
    if (ch >= H) return;
    const float y = float(ink2_sconv_static_val(x, st, w, idx, H, 0u, H, params[2], ch, l));
    out_res[ulong(l) * ulong(H) + ch] = params[1] ? (float(hid[ulong(l) * ulong(H) + ch]) + y) : y;
}

// ============================================================
// 6. Attention Prep: Q/K/R L2-clip (+tau) + V unweighted RMSNorm
//    Grid: (NH + 2*NKV = 40, L), TG: HD = 128
// ============================================================
kernel void ink2_attn_prep(
    const device bfloat16_t* qrg   [[buffer(0)]], // [L, qrg_stride] (q at 0, r at NH*HD)
    const device bfloat16_t* kc    [[buffer(1)]], // [L, NKV*HD]
    const device bfloat16_t* vc    [[buffer(2)]], // [L, NKV*HD]
    const device bfloat16_t* qs    [[buffer(3)]], // [NH*HD]
    const device bfloat16_t* rs    [[buffer(4)]], // [NH*DREL]
    const device float* tau_buf    [[buffer(5)]], // [L] f32
    device float* Q_out            [[buffer(6)]], // [NH, L, HD] f32
    device bfloat16_t* TK_out      [[buffer(7)]], // [NKV, L, HD] bf16
    device bfloat16_t* TV_out      [[buffer(8)]], // [NKV, L, HD] bf16
    device float* REL_out          [[buffer(9)]], // [L, NH, DREL] f32
    constant uint* params          [[buffer(10)]],// [NH, NKV, HD, DREL, L, qrg_stride, has_tau, qkb, rlb, epb]
    uint t                         [[thread_index_in_threadgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]] // (g, l)
) {
    const uint NH = params[0];
    const uint NKV = params[1];
    const uint HD = params[2];
    const uint DREL = params[3];
    const uint L = params[4];
    const uint qrg_stride = params[5];
    const uint has_tau = params[6];
    const float qk_thr = as_type<float>(params[7]);
    const float rel_thr = as_type<float>(params[8]);
    const float eps = as_type<float>(params[9]);

    const uint g = tgid.x;
    const uint l = tgid.y;
    const uint lane = t & 31u;
    const uint sg = t >> 5;
    const float tau = has_tau ? tau_buf[l] : 1.0f;
    threadgroup float part[4]; // HD=128 => 4 simdgroups

    if (g < NH) {
        const uint i = g * HD + t;
        const float x = float(qrg[ulong(l) * ulong(qrg_stride) + i]) * float(qs[i]);
        const float s = simd_sum(x * x);
        if (lane == 0u) part[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float n2 = part[0] + part[1] + part[2] + part[3];
        const float f = metal::min(qk_thr / (metal::sqrt(n2) + 1e-6f), 1.0f);
        float qv = float(bfloat16_t(x * f));
        if (has_tau) qv *= tau;
        Q_out[(ulong(g) * ulong(L) + ulong(l)) * ulong(HD) + t] = qv;

        if (t < DREL) {
            const ulong rp = ulong(l) * ulong(qrg_stride) + ulong(NH * HD) + ulong(g * DREL);
            float r2 = 0.0f;
            for (uint j = 0; j < DREL; ++j) {
                const float v = float(qrg[rp + j]) * float(rs[g * DREL + j]);
                r2 += v * v;
            }
            const float rf = metal::min(rel_thr / (metal::sqrt(r2) + 1e-6f), 1.0f);
            const float mine = float(qrg[rp + t]) * float(rs[g * DREL + t]);
            float rv = float(bfloat16_t(mine * rf));
            if (has_tau) rv *= tau;
            REL_out[(ulong(l) * ulong(NH) + ulong(g)) * ulong(DREL) + t] = rv;
        }
    } else {
        const bool is_v = g >= NH + NKV;
        const uint h = g - NH - (is_v ? NKV : 0u);
        const uint ch = h * HD + t;
        const float y = float(is_v ? vc[ulong(l) * ulong(NKV * HD) + ch] : kc[ulong(l) * ulong(NKV * HD) + ch]);
        const float s = simd_sum(y * y);
        if (lane == 0u) part[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float n2 = part[0] + part[1] + part[2] + part[3];
        const ulong at = (ulong(h) * ulong(L) + ulong(l)) * ulong(HD) + t;
        if (is_v) {
            TV_out[at] = bfloat16_t(y * metal::rsqrt(n2 / float(HD) + eps));
        } else {
            TK_out[at] = bfloat16_t(y * metal::min(qk_thr / (metal::sqrt(n2) + 1e-6f), 1.0f));
        }
    }
}

// ============================================================
// 7. Relative Tree SDPA + Output Sigmoid Gate -> [L, NH*HD] half
// ============================================================
static inline float4 ink2_to_f4(vec<bfloat16_t, 4> v) {
    return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}
static inline float4 ink2_to_f4(float4 v) { return v; }
static inline void ink2_store_sm(threadgroup vec<bfloat16_t, 4>* dst, vec<bfloat16_t, 4> v) { *dst = v; }
static inline void ink2_store_sm(threadgroup vec<bfloat16_t, 4>* dst, float4 v) {
    *dst = vec<bfloat16_t, 4>(bfloat16_t(v.x), bfloat16_t(v.y), bfloat16_t(v.z), bfloat16_t(v.w));
}
static inline void ink2_store_sm(threadgroup float4* dst, float4 v) { *dst = v; }
static inline void ink2_store_sm(threadgroup float4* dst, vec<bfloat16_t, 4> v) { *dst = ink2_to_f4(v); }

static inline void ink2_sdpa_online_step(
    float4 q, float rel, float4 kv, float4 vv, float b, bool with_bias, uint is_local,
    thread float& m, thread float& l, thread float4& o
) {
    float bias = with_bias ? simd_sum(rel * b) : 0.0f;
    if (with_bias && is_local) bias = float(bfloat16_t(bias));
    const float score = simd_sum(dot(q, kv)) + bias;
    const float nm = metal::max(m, score);
    const float f = fast::exp(m - nm);
    const float es = fast::exp(score - nm);
    m = nm;
    l = l * f + es;
    o = o * f + es * vv;
}

static inline void ink2_sdpa_gate_store4(
    float4 acc, float den, uint is_local,
    const device bfloat16_t* QRG, device half* O_half,
    uint r, uint h, uint NH, uint HD, uint qrg_stride, uint gate_off, uint lane
) {
    const ulong o_base = (ulong(r) * ulong(NH) + ulong(h)) * ulong(HD) + lane * 4u;
    const ulong g_base = ulong(r) * ulong(qrg_stride) + ulong(gate_off) + ulong(h) * ulong(HD) + lane * 4u;
    const float4 v4 = (den == 0.0f) ? acc : (acc / den);
    const float vals[4] = { v4.x, v4.y, v4.z, v4.w };
    #pragma unroll
    for (uint e = 0u; e < 4u; ++e) {
        float val = vals[e];
        if (is_local) val = float(bfloat16_t(val));
        O_half[o_base + e] = half(bfloat16_t(val * dmlx_sigmoid(float(QRG[g_base + e]))));
    }
}

template <uint GQA>
static inline void ink2_sdpa_tree_tail(
    const device bfloat16_t* TK, const device bfloat16_t* TV, const device bfloat16_t* RJ,
    const device uint* tree_prm, uint kvh, uint L, uint HD, uint DREL, uint R,
    uint anc_mask, uint depth_r, uint window, uint is_local,
    uint k_start, uint k_step, uint lane,
    const thread float4* q, const thread float* rel,
    thread float* m, thread float* l, thread float4* o
) {
    const device bfloat16_t* tkp = TK + ulong(kvh) * ulong(L) * ulong(HD) + lane * 4u;
    const device bfloat16_t* tvp = TV + ulong(kvh) * ulong(L) * ulong(HD) + lane * 4u;
    for (uint k = k_start; k < L; k += k_step) {
        if (((anc_mask >> k) & 1u) == 0u) continue;
        const uint dist = depth_r - tree_prm[k];
        if (window > 0u && dist >= window) continue;
        const float4 kf = ink2_to_f4(*((const device vec<bfloat16_t, 4>*)(tkp + ulong(k) * ulong(HD))));
        const float4 vf = ink2_to_f4(*((const device vec<bfloat16_t, 4>*)(tvp + ulong(k) * ulong(HD))));
        const float b = (lane < DREL && dist < R) ? float(RJ[ulong(lane) * ulong(R) + dist]) : 0.0f;
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {
            ink2_sdpa_online_step(q[g], rel[g], kf, vf, b, true, is_local, m[g], l[g], o[g]);
        }
    }
}

kernel void ink2_rel_tree_sdpa(
    const device float* Q          [[buffer(0)]],
    const device float* REL        [[buffer(1)]],
    const device bfloat16_t* CK    [[buffer(2)]],
    const device bfloat16_t* CV    [[buffer(3)]],
    const device bfloat16_t* TK    [[buffer(4)]],
    const device bfloat16_t* TV    [[buffer(5)]],
    const device bfloat16_t* RJ    [[buffer(6)]],
    const device bfloat16_t* QRG   [[buffer(7)]],
    const device uint* tree_prm    [[buffer(8)]],
    device half* O_half            [[buffer(9)]],
    constant uint* params          [[buffer(10)]],
    const device bfloat16_t* PK    [[buffer(11)]],
    const device bfloat16_t* PV    [[buffer(12)]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]]
) {
    constexpr uint NSG = 8u, U = 4u;
    const uint NH = params[0], NKV = params[1], HD = params[2], DREL = params[3], R = params[4];
    const uint L = params[5], cap = params[6], cache_start = params[7], offset = params[8];
    const uint window = params[9], qrg_stride = params[10], gate_off = params[11], sink_off = params[12];
    const float scale = as_type<float>(params[13]);
    const uint is_local = params[14], prefix_len = params[15], prefix_cap = params[16];

    const uint h = tgid.x, r = tgid.y, kvh = h / (NH / NKV);
    const uint depth_r = tree_prm[r], anc_mask = tree_prm[MAX_L + r], pos_r = offset + depth_r;
    const uint key_from = (window > 0u && pos_r + 1u > window) ? (pos_r + 1u - window) : 0u;
    const uint comm_start = key_from < offset ? (key_from - cache_start) : 0u;
    const uint n_comm = key_from < offset ? (offset - key_from) : 0u;

    const device float* qp = Q + (ulong(h) * ulong(L) + ulong(r)) * ulong(HD) + lane * 4u;
    float4 q[1] = { float4(qp[0], qp[1], qp[2], qp[3]) * scale };
    float rel[1] = { lane < DREL ? REL[(ulong(r) * ulong(NH) + ulong(h)) * ulong(DREL) + lane] : 0.0f };
    float m[1] = { (sg == 0u) ? float(QRG[ulong(r) * ulong(qrg_stride) + ulong(sink_off) + h]) : -FLT_MAX };
    float l[1] = { (sg == 0u) ? 1.0f : 0.0f };
    float4 o[1] = { float4(0.0f) };

    const device bfloat16_t* ckp = CK + ulong(kvh) * ulong(cap) * ulong(HD) + lane * 4u;
    const device bfloat16_t* cvp = CV + ulong(kvh) * ulong(cap) * ulong(HD) + lane * 4u;
    const device bfloat16_t* pkp = PK + ulong(kvh) * ulong(prefix_cap) * ulong(HD) + lane * 4u;
    const device bfloat16_t* pvp = PV + ulong(kvh) * ulong(prefix_cap) * ulong(HD) + lane * 4u;
    for (uint i0 = sg; i0 < n_comm; i0 += NSG * U) {
        float4 kr[U], vr[U];
        float br[U];
        #pragma unroll
        for (uint u = 0; u < U; ++u) {
            const uint i = min(i0 + NSG * u, n_comm - 1u);
            const uint idx = comm_start + i, dist = pos_r - (key_from + i);
            kr[u] = ink2_to_f4(*((const device vec<bfloat16_t, 4>*)dmlx_kv_row(pkp, ckp, prefix_len, idx, HD)));
            vr[u] = ink2_to_f4(*((const device vec<bfloat16_t, 4>*)dmlx_kv_row(pvp, cvp, prefix_len, idx, HD)));
            br[u] = (lane < DREL && dist < R) ? float(RJ[ulong(lane) * ulong(R) + dist]) : 0.0f;
        }
        #pragma unroll
        for (uint u = 0; u < U; ++u) {
            if (i0 + NSG * u >= n_comm) break;
            ink2_sdpa_online_step(q[0], rel[0], kr[u], vr[u], br[u], true, is_local, m[0], l[0], o[0]);
        }
    }
    ink2_sdpa_tree_tail<1u>(TK, TV, RJ, tree_prm, kvh, L, HD, DREL, R, anc_mask, depth_r, window, is_local, sg, NSG, lane, q, rel, m, l, o);

    threadgroup float tm[NSG], tl[NSG], tf[NSG];
    threadgroup float4 to[NSG][32];
    if (lane == 0u) { tm[sg] = m[0]; tl[sg] = l[0]; }
    to[sg][lane] = o[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float mine = lane < NSG ? tm[lane] : -FLT_MAX;
        const float max_m = simd_max(mine);
        const float factor = lane < NSG ? fast::exp(mine - max_m) : 0.0f;
        const float den = simd_sum(lane < NSG ? tl[lane] * factor : 0.0f);
        if (lane < NSG) tf[lane] = factor;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float4 acc = float4(0.0f);
        #pragma unroll
        for (uint s = 0; s < NSG; ++s) acc += to[s][lane] * tf[s];
        ink2_sdpa_gate_store4(acc, den, is_local, QRG, O_half, r, h, NH, HD, qrg_stride, gate_off, lane);
    }
}

// Unified GQA-3 relative tree SDPA (non-split NSG=8/U=4 and split-K NSG=4/U=2).
template <bool IS_SPLIT, uint NSG, uint U>
static inline void ink2_rel_tree_sdpa_gqa3_impl(
    const device float* Q, const device float* REL,
    const device bfloat16_t* CK, const device bfloat16_t* CV,
    const device bfloat16_t* TK, const device bfloat16_t* TV,
    const device bfloat16_t* RJ, const device bfloat16_t* QRG,
    const device uint* tree_prm,
    device half* O_half, device float* part_m, device float* part_l, device float* part_o,
    constant uint* params, const device bfloat16_t* PK, const device bfloat16_t* PV,
    threadgroup float* tm, threadgroup float* tl, threadgroup float* tf, threadgroup float4* to,
    uint sg, uint lane, uint kvh, uint r, uint sp
) {
    constexpr uint GQA = 3u;
    const uint NH = params[0], HD = params[2], DREL = params[3], R = params[4];
    const uint L = params[5], cap = params[6], cache_start = params[7], offset = params[8];
    const uint window = params[9], qrg_stride = params[10], gate_off = params[11], sink_off = params[12];
    const float scale = as_type<float>(params[13]);
    const uint is_local = params[14];
    const uint n_splits = IS_SPLIT ? params[15] : 1u;
    const uint prefix_len = params[IS_SPLIT ? 16 : 15];
    const uint prefix_cap = params[IS_SPLIT ? 17 : 16];

    const uint h0 = kvh * GQA;
    const uint depth_r = tree_prm[r], anc_mask = tree_prm[MAX_L + r], pos_r = offset + depth_r;
    const uint key_from = (window > 0u && pos_r + 1u > window) ? (pos_r + 1u - window) : 0u;
    const uint comm_start = key_from < offset ? (key_from - cache_start) : 0u;
    const uint n_comm = key_from < offset ? (offset - key_from) : 0u;
    const uint chunk = IS_SPLIT ? ((n_comm + n_splits - 1u) / n_splits) : n_comm;
    const uint c_beg = IS_SPLIT ? (sp * chunk) : 0u;
    const uint c_end = IS_SPLIT ? min(c_beg + chunk, n_comm) : n_comm;

    float4 q[GQA], o[GQA];
    float rel[GQA], m[GQA], l[GQA];
    #pragma unroll
    for (uint g = 0u; g < GQA; ++g) {
        const uint h = h0 + g;
        const device float* qp = Q + (ulong(h) * ulong(L) + ulong(r)) * ulong(HD) + lane * 4u;
        q[g] = float4(qp[0], qp[1], qp[2], qp[3]) * scale;
        o[g] = float4(0.0f);
        rel[g] = lane < DREL ? REL[(ulong(r) * ulong(NH) + ulong(h)) * ulong(DREL) + lane] : 0.0f;
        const bool is_sink_owner = (!IS_SPLIT || sp == 0u) && (sg == 0u);
        m[g] = is_sink_owner ? float(QRG[ulong(r) * ulong(qrg_stride) + ulong(sink_off) + h]) : -FLT_MAX;
        l[g] = is_sink_owner ? 1.0f : 0.0f;
    }

    const device bfloat16_t* ckp = CK + ulong(kvh) * ulong(cap) * ulong(HD) + lane * 4u;
    const device bfloat16_t* cvp = CV + ulong(kvh) * ulong(cap) * ulong(HD) + lane * 4u;
    const device bfloat16_t* pkp = PK + ulong(kvh) * ulong(prefix_cap) * ulong(HD) + lane * 4u;
    const device bfloat16_t* pvp = PV + ulong(kvh) * ulong(prefix_cap) * ulong(HD) + lane * 4u;
    const uint near_pos = (pos_r + 1u > R) ? (pos_r + 1u - R) : 0u;
    const uint n_far = (near_pos > key_from) ? min(near_pos - key_from, n_comm) : 0u;
    const uint far_end = min(c_end, n_far);

    uint i0 = c_beg + sg;
    for (; i0 + NSG * (U - 1u) < far_end; i0 += NSG * U) {
        float4 kr[U], vr[U];
        #pragma unroll
        for (uint u = 0u; u < U; ++u) {
            const uint idx = comm_start + i0 + NSG * u;
            kr[u] = ink2_to_f4(*((const device vec<bfloat16_t, 4>*)dmlx_kv_row(pkp, ckp, prefix_len, idx, HD)));
            vr[u] = ink2_to_f4(*((const device vec<bfloat16_t, 4>*)dmlx_kv_row(pvp, cvp, prefix_len, idx, HD)));
        }
        #pragma unroll
        for (uint u = 0u; u < U; ++u) {
            #pragma unroll
            for (uint g = 0u; g < GQA; ++g)
                ink2_sdpa_online_step(q[g], rel[g], kr[u], vr[u], 0.0f, false, is_local, m[g], l[g], o[g]);
        }
    }
    for (; i0 < c_end; i0 += NSG) {
        const uint idx = comm_start + i0, dist = pos_r - (key_from + i0);
        const float4 kf = ink2_to_f4(*((const device vec<bfloat16_t, 4>*)dmlx_kv_row(pkp, ckp, prefix_len, idx, HD)));
        const float4 vf = ink2_to_f4(*((const device vec<bfloat16_t, 4>*)dmlx_kv_row(pvp, cvp, prefix_len, idx, HD)));
        const float b = (lane < DREL && dist < R) ? float(RJ[ulong(lane) * ulong(R) + dist]) : 0.0f;
        #pragma unroll
        for (uint g = 0u; g < GQA; ++g)
            ink2_sdpa_online_step(q[g], rel[g], kf, vf, b, dist < R, is_local, m[g], l[g], o[g]);
    }

    if (!IS_SPLIT || sp == 0u) {
        ink2_sdpa_tree_tail<GQA>(TK, TV, RJ, tree_prm, kvh, L, HD, DREL, R, anc_mask, depth_r, window, is_local, sg, NSG, lane, q, rel, m, l, o);
    }

    #pragma unroll
    for (uint g = 0u; g < GQA; ++g) {
        if (lane == 0u) { tm[sg] = m[g]; tl[sg] = l[g]; }
        to[sg * 32u + lane] = o[g];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float mine = lane < NSG ? tm[lane] : -FLT_MAX;
            const float max_m = simd_max(mine);
            const float lval = lane < NSG ? tl[lane] : 0.0f;
            const float factor = (lane < NSG && (!IS_SPLIT || lval > 0.0f)) ? fast::exp(mine - max_m) : 0.0f;
            const float den = simd_sum(lval * factor);
            if (lane < NSG) tf[lane] = factor;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float4 acc = float4(0.0f);
            #pragma unroll
            for (uint s = 0u; s < NSG; ++s) acc += to[s * 32u + lane] * tf[s];
            const uint h = h0 + g;
            if (!IS_SPLIT) {
                ink2_sdpa_gate_store4(acc, den, is_local, QRG, O_half, r, h, NH, HD, qrg_stride, gate_off, lane);
            } else {
                const ulong pidx = (ulong(r) * ulong(NH) + ulong(h)) * ulong(n_splits) + ulong(sp);
                if (lane == 0u) { part_m[pidx] = (den > 0.0f) ? max_m : -FLT_MAX; part_l[pidx] = den; }
                device float* po = part_o + pidx * ulong(HD) + lane * 4u;
                po[0] = acc.x; po[1] = acc.y; po[2] = acc.z; po[3] = acc.w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void ink2_rel_tree_sdpa_gqa3(
    const device float* Q          [[buffer(0)]],
    const device float* REL        [[buffer(1)]],
    const device bfloat16_t* CK    [[buffer(2)]],
    const device bfloat16_t* CV    [[buffer(3)]],
    const device bfloat16_t* TK    [[buffer(4)]],
    const device bfloat16_t* TV    [[buffer(5)]],
    const device bfloat16_t* RJ    [[buffer(6)]],
    const device bfloat16_t* QRG   [[buffer(7)]],
    const device uint* tree_prm    [[buffer(8)]],
    device half* O_half            [[buffer(9)]],
    constant uint* params          [[buffer(10)]],
    const device bfloat16_t* PK    [[buffer(11)]],
    const device bfloat16_t* PV    [[buffer(12)]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]]
) {
    threadgroup float tm[8], tl[8], tf[8];
    threadgroup float4 to[8 * 32];
    ink2_rel_tree_sdpa_gqa3_impl<false, 8u, 4u>(
        Q, REL, CK, CV, TK, TV, RJ, QRG, tree_prm, O_half, nullptr, nullptr, nullptr,
        params, PK, PV, tm, tl, tf, to, sg, lane, tgid.x, tgid.y, 0u);
}

kernel void ink2_rel_tree_sdpa_gqa3_split(
    const device float* Q          [[buffer(0)]],
    const device float* REL        [[buffer(1)]],
    const device bfloat16_t* CK    [[buffer(2)]],
    const device bfloat16_t* CV    [[buffer(3)]],
    const device bfloat16_t* TK    [[buffer(4)]],
    const device bfloat16_t* TV    [[buffer(5)]],
    const device bfloat16_t* RJ    [[buffer(6)]],
    const device bfloat16_t* QRG   [[buffer(7)]],
    const device uint* tree_prm    [[buffer(8)]],
    device float* part_m           [[buffer(9)]],
    device float* part_l           [[buffer(10)]],
    device float* part_o           [[buffer(11)]],
    constant uint* params          [[buffer(12)]],
    const device bfloat16_t* PK    [[buffer(13)]],
    const device bfloat16_t* PV    [[buffer(14)]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint3 tgid                     [[threadgroup_position_in_grid]]
) {
    threadgroup float tm[4], tl[4], tf[4];
    threadgroup float4 to[4 * 32];
    ink2_rel_tree_sdpa_gqa3_impl<true, 4u, 2u>(
        Q, REL, CK, CV, TK, TV, RJ, QRG, tree_prm, nullptr, part_m, part_l, part_o,
        params, PK, PV, tm, tl, tf, to, sg, lane, tgid.y, tgid.x, tgid.z);
}

// Unified cooperative L-token split-K SDPA (GQA=3, HD=128) for BF16 and affine8_g64 KV.
template <bool IS_AFFINE8, typename SmT>
static inline void ink2_rel_tree_sdpa_coop_split_impl(
    const device float* Q, const device float* REL,
    const device bfloat16_t* CK_bf, const device bfloat16_t* CV_bf,
    const device uchar* CK_u8, const device bfloat16_t* CK_sc, const device bfloat16_t* CK_bi,
    const device uchar* CV_u8, const device bfloat16_t* CV_sc, const device bfloat16_t* CV_bi,
    const device bfloat16_t* TK, const device bfloat16_t* TV,
    const device bfloat16_t* RJ, const device bfloat16_t* QRG,
    const device uint* tree_prm,
    device float* part_m, device float* part_l, device float* part_o,
    constant uint* params, const device bfloat16_t* PK, const device bfloat16_t* PV,
    threadgroup SmT* K_sm, threadgroup SmT* V_sm,
    uint sg, uint lane, uint3 tgid
) {
    constexpr uint GQA = 3u, BK = 8u;
    const uint NH = params[0], HD = IS_AFFINE8 ? 128u : params[2], DREL = params[3], R = params[4];
    const uint L = params[5], cap = params[6], cache_start = params[7], offset = params[8];
    const uint window = params[9], qrg_stride = params[10], sink_off = params[12];
    const float scale = as_type<float>(params[13]);
    const uint is_local = params[14], n_splits = params[15];
    const uint prefix_len = IS_AFFINE8 ? 0u : params[16];
    const uint prefix_cap = IS_AFFINE8 ? 0u : params[17];

    const uint r = sg, kvh = tgid.y, sp = tgid.z, h0 = kvh * GQA, grp = lane >> 4u;
    const uint depth_r = tree_prm[r], anc_mask = tree_prm[MAX_L + r], pos_r = offset + depth_r;
    const uint key_from_r = (window > 0u && pos_r + 1u > window) ? (pos_r + 1u - window) : 0u;
    const uint min_key_from = (window > 0u && offset + 1u > window) ? (offset + 1u - window) : 0u;
    const uint max_key_from = (window > 0u && offset + L > window) ? (offset + L - window) : 0u;
    const uint comm_start = min_key_from < offset ? (min_key_from - cache_start) : 0u;
    const uint n_union = min_key_from < offset ? (offset - min_key_from) : 0u;
    const uint n_far_all = (offset > R && offset - R > min_key_from) ? (offset - R - min_key_from) : 0u;
    const uint chunk = (n_union + n_splits - 1u) / n_splits;
    const uint c_beg = sp * chunk, c_end = min(c_beg + chunk, n_union);

    float4 q[GQA], o[GQA];
    float rel[GQA], m[GQA], l[GQA];
    #pragma unroll
    for (uint g = 0u; g < GQA; ++g) {
        const uint h = h0 + g;
        const device float* qp = Q + (ulong(h) * ulong(L) + ulong(r)) * ulong(HD) + lane * 4u;
        q[g] = float4(qp[0], qp[1], qp[2], qp[3]) * scale;
        o[g] = float4(0.0f);
        rel[g] = lane < DREL ? REL[(ulong(r) * ulong(NH) + ulong(h)) * ulong(DREL) + lane] : 0.0f;
        m[g] = (sp == 0u) ? float(QRG[ulong(r) * ulong(qrg_stride) + ulong(sink_off) + h]) : -FLT_MAX;
        l[g] = (sp == 0u) ? 1.0f : 0.0f;
    }

    const device bfloat16_t* ckp = IS_AFFINE8 ? nullptr : (CK_bf + ulong(kvh) * ulong(cap) * ulong(HD) + lane * 4u);
    const device bfloat16_t* cvp = IS_AFFINE8 ? nullptr : (CV_bf + ulong(kvh) * ulong(cap) * ulong(HD) + lane * 4u);
    const device bfloat16_t* pkp = IS_AFFINE8 ? nullptr : (PK + ulong(kvh) * ulong(prefix_cap) * ulong(HD) + lane * 4u);
    const device bfloat16_t* pvp = IS_AFFINE8 ? nullptr : (PV + ulong(kvh) * ulong(prefix_cap) * ulong(HD) + lane * 4u);
    const device uchar4* ck4 = IS_AFFINE8 ? ((const device uchar4*)(CK_u8 + ulong(kvh) * ulong(cap) * 128ul)) : nullptr;
    const device uchar4* cv4 = IS_AFFINE8 ? ((const device uchar4*)(CV_u8 + ulong(kvh) * ulong(cap) * 128ul)) : nullptr;
    const device bfloat16_t* cks = IS_AFFINE8 ? (CK_sc + ulong(kvh) * ulong(cap) * 2ul) : nullptr;
    const device bfloat16_t* ckb = IS_AFFINE8 ? (CK_bi + ulong(kvh) * ulong(cap) * 2ul) : nullptr;
    const device bfloat16_t* cvs = IS_AFFINE8 ? (CV_sc + ulong(kvh) * ulong(cap) * 2ul) : nullptr;
    const device bfloat16_t* cvb = IS_AFFINE8 ? (CV_bi + ulong(kvh) * ulong(cap) * 2ul) : nullptr;

    for (uint t0 = c_beg; t0 < c_end; t0 += BK) {
        const uint cnt = min(BK, c_end - t0);
        for (uint u = sg; u < cnt; u += L) {
            const uint idx = comm_start + t0 + u;
            if (IS_AFFINE8) {
                const ulong off = ulong(idx) * 32ul + lane, sbo = ulong(idx) * 2ul + grp;
                ink2_store_sm(&K_sm[u * 32u + lane], float4(ck4[off]) * float(cks[sbo]) + float(ckb[sbo]));
                ink2_store_sm(&V_sm[u * 32u + lane], float4(cv4[off]) * float(cvs[sbo]) + float(cvb[sbo]));
            } else {
                ink2_store_sm(&K_sm[u * 32u + lane], *((const device vec<bfloat16_t, 4>*)dmlx_kv_row(pkp, ckp, prefix_len, idx, HD)));
                ink2_store_sm(&V_sm[u * 32u + lane], *((const device vec<bfloat16_t, 4>*)dmlx_kv_row(pvp, cvp, prefix_len, idx, HD)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool tile_all_fast = (min_key_from + t0 >= max_key_from) && (t0 + cnt <= n_far_all);
        if (tile_all_fast) {
            for (uint u = 0u; u < cnt; ++u) {
                const float4 kf = ink2_to_f4(K_sm[u * 32u + lane]);
                const float4 vf = ink2_to_f4(V_sm[u * 32u + lane]);
                #pragma unroll
                for (uint g = 0u; g < GQA; ++g)
                    ink2_sdpa_online_step(q[g], rel[g], kf, vf, 0.0f, false, is_local, m[g], l[g], o[g]);
            }
        } else {
            for (uint u = 0u; u < cnt; ++u) {
                const uint key_pos = min_key_from + t0 + u;
                if (key_pos < key_from_r) continue;
                const uint dist = pos_r - key_pos;
                const float4 kf = ink2_to_f4(K_sm[u * 32u + lane]);
                const float4 vf = ink2_to_f4(V_sm[u * 32u + lane]);
                const float b = (lane < DREL && dist < R) ? float(RJ[ulong(lane) * ulong(R) + dist]) : 0.0f;
                #pragma unroll
                for (uint g = 0u; g < GQA; ++g)
                    ink2_sdpa_online_step(q[g], rel[g], kf, vf, b, dist < R, is_local, m[g], l[g], o[g]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sp == 0u) {
        ink2_sdpa_tree_tail<GQA>(TK, TV, RJ, tree_prm, kvh, L, HD, DREL, R, anc_mask, depth_r, window, is_local, 0u, 1u, lane, q, rel, m, l, o);
    }

    #pragma unroll
    for (uint g = 0u; g < GQA; ++g) {
        const uint h = h0 + g;
        const ulong pidx = (ulong(r) * ulong(NH) + ulong(h)) * ulong(n_splits) + ulong(sp);
        if (lane == 0u) { part_m[pidx] = (l[g] > 0.0f) ? m[g] : -FLT_MAX; part_l[pidx] = l[g]; }
        device float* po = part_o + pidx * ulong(HD) + lane * 4u;
        po[0] = o[g].x; po[1] = o[g].y; po[2] = o[g].z; po[3] = o[g].w;
    }
}

kernel void ink2_rel_tree_sdpa_gqa3_coop_split(
    const device float* Q          [[buffer(0)]],
    const device float* REL        [[buffer(1)]],
    const device bfloat16_t* CK    [[buffer(2)]],
    const device bfloat16_t* CV    [[buffer(3)]],
    const device bfloat16_t* TK    [[buffer(4)]],
    const device bfloat16_t* TV    [[buffer(5)]],
    const device bfloat16_t* RJ    [[buffer(6)]],
    const device bfloat16_t* QRG   [[buffer(7)]],
    const device uint* tree_prm    [[buffer(8)]],
    device float* part_m           [[buffer(9)]],
    device float* part_l           [[buffer(10)]],
    device float* part_o           [[buffer(11)]],
    constant uint* params          [[buffer(12)]],
    const device bfloat16_t* PK    [[buffer(13)]],
    const device bfloat16_t* PV    [[buffer(14)]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint3 tgid                     [[threadgroup_position_in_grid]]
) {
    threadgroup vec<bfloat16_t, 4> K_sm[8u * 32u];
    threadgroup vec<bfloat16_t, 4> V_sm[8u * 32u];
    ink2_rel_tree_sdpa_coop_split_impl<false>(
        Q, REL, CK, CV, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        TK, TV, RJ, QRG, tree_prm, part_m, part_l, part_o, params, PK, PV, K_sm, V_sm, sg, lane, tgid);
}

// Hardware FP32 MMA cooperative split-K tree SDPA for Inkling2 GQA=3, HD=128, L<=8.
// Grid: (1, NKV, n_splits), TG: (96, 1, 1) -- 3 simdgroups (sg=0..2 -> GQA heads h0+sg),
// each computing all L<=8 tree nodes simultaneously via BQ=8 x BK=16 FP32 MMA.
kernel void ink2_rel_tree_sdpa_gqa3_coop_split_mma(
    const device float* Q          [[buffer(0)]],  // [NH, L, HD] f32
    const device float* REL        [[buffer(1)]],  // [L, NH, DREL] f32
    const device bfloat16_t* CK    [[buffer(2)]],  // [NKV, cap, HD] bf16
    const device bfloat16_t* CV    [[buffer(3)]],  // [NKV, cap, HD] bf16
    const device bfloat16_t* TK    [[buffer(4)]],  // [NKV, L, HD] bf16
    const device bfloat16_t* TV    [[buffer(5)]],  // [NKV, L, HD] bf16
    const device bfloat16_t* RJ    [[buffer(6)]],  // [DREL, R] bf16
    const device bfloat16_t* QRG   [[buffer(7)]],  // [L, qrg_stride] bf16
    const device uint* tree_prm    [[buffer(8)]],  // [2*MAX_L]: depth[0..7], anc_mask[8..15]
    device float* part_m           [[buffer(9)]],  // [L, NH, n_splits] f32
    device float* part_l           [[buffer(10)]], // [L, NH, n_splits] f32
    device float* part_o           [[buffer(11)]], // [L, NH, n_splits, HD] f32
    constant uint* params          [[buffer(12)]], // [0..14 same as gqa3, 15: n_splits, 16: prefix_len, 17: prefix_cap]
    const device bfloat16_t* PK    [[buffer(13)]], // [NKV, prefix_cap, HD] bf16
    const device bfloat16_t* PV    [[buffer(14)]], // [NKV, prefix_cap, HD] bf16
    uint tid                       [[thread_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint3 tgid                     [[threadgroup_position_in_grid]]
) {
    constexpr uint MAX_L_MMA = 16u;
    constexpr uint GQA = 3u;
    constexpr uint HD = 128u;
    constexpr uint DF = HD / 8u;   // 16
    constexpr uint BK = 16u;
    constexpr uint KT = BK / 8u;   // 2
    constexpr uint LDK = HD + 8u;  // 136
    constexpr uint NT = 96u;
    constexpr uint NV = (BK * (HD / 4u) + NT - 1u) / NT; // 6

    const uint NH = params[0];
    const uint DREL = params[3];
    const uint R = params[4];
    const uint L = params[5];
    const uint cap = params[6];
    const uint cache_start = params[7];
    const uint offset = params[8];
    const uint window = params[9];
    const uint qrg_stride = params[10];
    const uint sink_off = params[12];
    const float scale = as_type<float>(params[13]);
    const uint is_local = params[14];
    const uint n_splits = params[15];
    const uint prefix_len = params[16];
    const uint prefix_cap = params[17];

    const uint kvh = tgid.y;
    const uint sp = tgid.z;
    const uint h = kvh * GQA + sg;

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    const bool row_ok = (fm < L);
    const uint r_clamped = min(fm, L - 1u);

    const uint depth_r = tree_prm[r_clamped];
    const uint anc_mask = tree_prm[MAX_L_MMA + r_clamped];
    const uint pos_r = offset + depth_r;
    const uint key_from_r = (window > 0u && pos_r + 1u > window) ? (pos_r + 1u - window) : 0u;

    const uint min_key_from = (window > 0u && offset + 1u > window) ? (offset + 1u - window) : 0u;
    const uint max_key_from = (window > 0u && offset + L > window) ? (offset + L - window) : 0u;
    const uint comm_start = min_key_from < offset ? (min_key_from - cache_start) : 0u;
    const uint n_union = min_key_from < offset ? (offset - min_key_from) : 0u;
    const uint n_far_all = (offset > R && offset - R > min_key_from) ? (offset - R - min_key_from) : 0u;

    const uint chunk = (n_union + n_splits - 1u) / n_splits;
    const uint c_beg = sp * chunk;
    const uint c_end = min(c_beg + chunk, n_union);

    const float q_scale = scale * M_LOG2E_F;
    const device float* qrow = Q + (ulong(h) * ulong(L) + ulong(r_clamped)) * ulong(HD) + fn;
    simdgroup_matrix<float, 8, 8> qf[DF];
    simdgroup_matrix<float, 8, 8> of[DF];
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < DF; ++d) {
        qf[d].thread_elements()[0] = q_scale * qrow[d * 8u];
        qf[d].thread_elements()[1] = q_scale * qrow[d * 8u + 1u];
        of[d] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float m;
    float l;
    if (sp == 0u) {
        m = float(QRG[ulong(r_clamped) * ulong(qrg_stride) + ulong(sink_off) + h]) * M_LOG2E_F;
        l = 1.0f;
    } else {
        m = -INFINITY;
        l = 0.0f;
    }

    threadgroup bfloat16_t K_sm[BK * LDK];
    threadgroup bfloat16_t V_sm[BK * LDK];
    const device bfloat16_t* ckp = CK + ulong(kvh) * ulong(cap) * ulong(HD);
    const device bfloat16_t* cvp = CV + ulong(kvh) * ulong(cap) * ulong(HD);
    const device bfloat16_t* pkp = PK + ulong(kvh) * ulong(prefix_cap) * ulong(HD);
    const device bfloat16_t* pvp = PV + ulong(kvh) * ulong(prefix_cap) * ulong(HD);

    // Software-pipelined prefetch of the first BK=16 K/V tile.
    vec<bfloat16_t, 4> kpre[NV];
    vec<bfloat16_t, 4> vpre[NV];
    if (c_beg < c_end) {
        const uint cnt0 = min(BK, c_end - c_beg);
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < NV; ++n) {
            const uint i = tid + n * NT;
            const uint row = i >> 5u;
            const uint col = i & 31u;
            if (row < cnt0) {
                const uint idx = comm_start + c_beg + row;
                kpre[n] = ((const device vec<bfloat16_t, 4>*)dmlx_kv_row(pkp, ckp, prefix_len, idx, HD))[col];
                vpre[n] = ((const device vec<bfloat16_t, 4>*)dmlx_kv_row(pvp, cvp, prefix_len, idx, HD))[col];
            } else {
                kpre[n] = vec<bfloat16_t, 4>(0);
                vpre[n] = vec<bfloat16_t, 4>(0);
            }
        }
    }

    for (uint t0 = c_beg; t0 < c_end; t0 += BK) {
        const uint cnt = min(BK, c_end - t0);
        const uint next_t0 = t0 + BK;
        const bool has_next = (next_t0 < c_end);
        const uint next_cnt = has_next ? min(BK, c_end - next_t0) : 0u;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < NV; ++n) {
            const uint i = tid + n * NT;
            const uint row = i >> 5u;
            const uint col = i & 31u;
            if (row < BK) {
                *((threadgroup vec<bfloat16_t, 4>*)(K_sm + row * LDK + col * 4u)) = kpre[n];
                *((threadgroup vec<bfloat16_t, 4>*)(V_sm + row * LDK + col * 4u)) = vpre[n];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Issue next tile DRAM loads while ALU executes current tile MMA.
        if (has_next) {
            #pragma clang loop unroll(full)
            for (uint n = 0u; n < NV; ++n) {
                const uint i = tid + n * NT;
                const uint row = i >> 5u;
                const uint col = i & 31u;
                if (row < next_cnt) {
                    const uint idx = comm_start + next_t0 + row;
                    kpre[n] = ((const device vec<bfloat16_t, 4>*)dmlx_kv_row(pkp, ckp, prefix_len, idx, HD))[col];
                    vpre[n] = ((const device vec<bfloat16_t, 4>*)dmlx_kv_row(pvp, cvp, prefix_len, idx, HD))[col];
                } else {
                    kpre[n] = vec<bfloat16_t, 4>(0);
                    vpre[n] = vec<bfloat16_t, 4>(0);
                }
            }
        }

        simdgroup_matrix<float, 8, 8> sf[KT];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) sf[t] = simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma clang loop unroll(full)
        for (uint d = 0u; d < DF; ++d) {
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < KT; ++t) {
                simdgroup_matrix<float, 8, 8> kf;
                kf.thread_elements()[0] = float(K_sm[(t * 8u + fn) * LDK + d * 8u + fm]);
                kf.thread_elements()[1] = float(K_sm[(t * 8u + fn + 1u) * LDK + d * 8u + fm]);
                simdgroup_multiply_accumulate(sf[t], qf[d], kf, sf[t]);
            }
        }

        const bool tile_all_fast = (cnt == BK) && (min_key_from + t0 >= max_key_from) && (t0 + cnt <= n_far_all);
        if (!tile_all_fast) {
            const device float* rel_p = REL + (ulong(r_clamped) * ulong(NH) + ulong(h)) * ulong(DREL);
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < KT; ++t) {
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 2u; ++c) {
                    const uint u = t * 8u + fn + c;
                    if (u >= cnt) {
                        sf[t].thread_elements()[c] = -INFINITY;
                    } else {
                        const uint key_pos = min_key_from + t0 + u;
                        if (key_pos < key_from_r) {
                            sf[t].thread_elements()[c] = -INFINITY;
                        } else {
                            const uint dist = pos_r - key_pos;
                            if (dist < R) {
                                float bias = 0.0f;
                                for (uint dr = 0u; dr < DREL; ++dr) {
                                    bias += rel_p[dr] * float(RJ[ulong(dr) * ulong(R) + dist]);
                                }
                                if (is_local) bias = float(bfloat16_t(bias));
                                sf[t].thread_elements()[c] += bias * M_LOG2E_F;
                            }
                        }
                    }
                }
            }
        }

        float tile_m = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) {
            tile_m = max(tile_m, max(sf[t].thread_elements()[0], sf[t].thread_elements()[1]));
        }
        tile_m = max(tile_m, simd_shuffle_xor(tile_m, 1u));
        tile_m = max(tile_m, simd_shuffle_xor(tile_m, 8u));

        const float nm = max(m, tile_m);
        const float f = (nm > -1e30f && m > -1e30f) ? exp2(m - nm) : 0.0f;
        float tile_l = 0.0f;
        simdgroup_matrix<float, 8, 8> pf[KT];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < KT; ++t) {
            const float p0 = (nm > -1e30f) ? exp2(sf[t].thread_elements()[0] - nm) : 0.0f;
            const float p1 = (nm > -1e30f) ? exp2(sf[t].thread_elements()[1] - nm) : 0.0f;
            pf[t].thread_elements()[0] = p0;
            pf[t].thread_elements()[1] = p1;
            tile_l += p0 + p1;
        }
        tile_l += simd_shuffle_xor(tile_l, 1u);
        tile_l += simd_shuffle_xor(tile_l, 8u);
        m = nm;
        l = l * f + tile_l;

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
                const vec<bfloat16_t, 2> vv = *((const threadgroup vec<bfloat16_t, 2>*)(V_sm + (t * 8u + fm) * LDK + d * 8u + fn));
                vf.thread_elements()[0] = float(vv[0]);
                vf.thread_elements()[1] = float(vv[1]);
                simdgroup_multiply_accumulate(of[d], pf[t], vf, of[d]);
            }
        }
    }

    // Tree self/ancestor tokens (L <= 8) processed on split 0 via single 8x8 MMA tile.
    if (sp == 0u) {
        const device bfloat16_t* tkp = TK + ulong(kvh) * ulong(L) * ulong(HD);
        const device bfloat16_t* tvp = TV + ulong(kvh) * ulong(L) * ulong(HD);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 8u * (HD / 4u); i += NT) {
            const uint row = i >> 5u;
            const uint col = i & 31u;
            if (row < L) {
                *((threadgroup vec<bfloat16_t, 4>*)(K_sm + row * LDK + col * 4u)) =
                    ((const device vec<bfloat16_t, 4>*)(tkp + ulong(row) * ulong(HD)))[col];
                *((threadgroup vec<bfloat16_t, 4>*)(V_sm + row * LDK + col * 4u)) =
                    ((const device vec<bfloat16_t, 4>*)(tvp + ulong(row) * ulong(HD)))[col];
            } else {
                *((threadgroup vec<bfloat16_t, 4>*)(K_sm + row * LDK + col * 4u)) = vec<bfloat16_t, 4>(0);
                *((threadgroup vec<bfloat16_t, 4>*)(V_sm + row * LDK + col * 4u)) = vec<bfloat16_t, 4>(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> sf = simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < DF; ++d) {
            simdgroup_matrix<float, 8, 8> kf;
            kf.thread_elements()[0] = float(K_sm[fn * LDK + d * 8u + fm]);
            kf.thread_elements()[1] = float(K_sm[(fn + 1u) * LDK + d * 8u + fm]);
            simdgroup_multiply_accumulate(sf, qf[d], kf, sf);
        }

        const device float* rel_p = REL + (ulong(r_clamped) * ulong(NH) + ulong(h)) * ulong(DREL);
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 2u; ++c) {
            const uint k = fn + c;
            if (k >= L || ((anc_mask >> k) & 1u) == 0u) {
                sf.thread_elements()[c] = -INFINITY;
            } else {
                const uint depth_k = tree_prm[k];
                const uint dist = depth_r - depth_k;
                if (window > 0u && dist >= window) {
                    sf.thread_elements()[c] = -INFINITY;
                } else if (dist < R) {
                    float bias = 0.0f;
                    for (uint dr = 0u; dr < DREL; ++dr) {
                        bias += rel_p[dr] * float(RJ[ulong(dr) * ulong(R) + dist]);
                    }
                    if (is_local) bias = float(bfloat16_t(bias));
                    sf.thread_elements()[c] += bias * M_LOG2E_F;
                }
            }
        }

        float tile_m = max(sf.thread_elements()[0], sf.thread_elements()[1]);
        tile_m = max(tile_m, simd_shuffle_xor(tile_m, 1u));
        tile_m = max(tile_m, simd_shuffle_xor(tile_m, 8u));
        const float nm = max(m, tile_m);
        const float f = (nm > -1e30f && m > -1e30f) ? exp2(m - nm) : 0.0f;
        simdgroup_matrix<float, 8, 8> pf;
        const float p0 = (nm > -1e30f) ? exp2(sf.thread_elements()[0] - nm) : 0.0f;
        const float p1 = (nm > -1e30f) ? exp2(sf.thread_elements()[1] - nm) : 0.0f;
        pf.thread_elements()[0] = p0;
        pf.thread_elements()[1] = p1;
        float tile_l = p0 + p1;
        tile_l += simd_shuffle_xor(tile_l, 1u);
        tile_l += simd_shuffle_xor(tile_l, 8u);
        m = nm;
        l = l * f + tile_l;

        #pragma clang loop unroll(full)
        for (uint d = 0u; d < DF; ++d) {
            of[d].thread_elements()[0] *= f;
            of[d].thread_elements()[1] *= f;
            simdgroup_matrix<float, 8, 8> vf;
            const vec<bfloat16_t, 2> vv = *((const threadgroup vec<bfloat16_t, 2>*)(V_sm + fm * LDK + d * 8u + fn));
            vf.thread_elements()[0] = float(vv[0]);
            vf.thread_elements()[1] = float(vv[1]);
            simdgroup_multiply_accumulate(of[d], pf, vf, of[d]);
        }
    }

    if (row_ok) {
        const ulong pidx = (ulong(fm) * ulong(NH) + ulong(h)) * ulong(n_splits) + ulong(sp);
        if (fn == 0u) {
            part_m[pidx] = (l > 0.0f && m > -1e30f) ? (m * M_LN2_F) : -FLT_MAX;
            part_l[pidx] = l;
        }
        device float* po = part_o + pidx * ulong(HD) + fn;
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < DF; ++d) {
            po[d * 8u]      = of[d].thread_elements()[0];
            po[d * 8u + 1u] = of[d].thread_elements()[1];
        }
    }
}

// Grid: (NH, L, 1), TG: (32, 1, 1)
kernel void ink2_rel_tree_sdpa_combine(
    const device float* part_m     [[buffer(0)]],
    const device float* part_l     [[buffer(1)]],
    const device float* part_o     [[buffer(2)]],
    const device bfloat16_t* QRG   [[buffer(3)]],
    device half* O_half            [[buffer(4)]],
    constant uint* params          [[buffer(5)]], // [NH, HD, qrg_stride, gate_off, is_local, n_splits]
    uint lane                      [[thread_index_in_simdgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]]
) {
    constexpr uint EPT = 4u;
    const uint NH = params[0];
    const uint HD = params[1];
    const uint qrg_stride = params[2];
    const uint gate_off = params[3];
    const uint is_local = params[4];
    const uint n_splits = params[5];
    const uint h = tgid.x;
    const uint r = tgid.y;

    const ulong base = (ulong(r) * ulong(NH) + ulong(h)) * ulong(n_splits);
    const float m_sp = (lane < n_splits) ? part_m[base + lane] : -FLT_MAX;
    const float l_sp = (lane < n_splits) ? part_l[base + lane] : 0.0f;
    const float max_m = simd_max(m_sp);
    const float f_sp = (lane < n_splits && l_sp > 0.0f) ? fast::exp(m_sp - max_m) : 0.0f;
    const float den = simd_sum(l_sp * f_sp);

    float4 acc = float4(0.0f);
    for (uint sp = 0; sp < n_splits; ++sp) {
        const float f = simd_broadcast(f_sp, sp);
        if (f > 0.0f) {
            const device float* po = part_o + (base + ulong(sp)) * ulong(HD) + lane * EPT;
            acc += f * float4(po[0], po[1], po[2], po[3]);
        }
    }
    ink2_sdpa_gate_store4(acc, den, is_local, QRG, O_half, r, h, NH, HD, qrg_stride, gate_off, lane);
}

// ============================================================
// 8. MoE Router GEMM (reads [128, H] ONCE across all L rows, 32 TGs!) + TopK + Plan
// ============================================================
// Zero-spill register-unrolled router GEMM: TG=96 (3 SGs, H=2304 => 6 exact iters of 384).
// L<=8 dispatches 64 TGs (2 experts/TG sharing x); L>8 dispatches 128 TGs (1 expert/TG).
kernel void ink2_moe_router_gemm(
    const device half* x           [[buffer(0)]], // [L, H] half
    const device float* rw_mat     [[buffer(1)]], // [128, H] f32
    device float* logits_out       [[buffer(2)]], // [L, 128] f32
    constant uint* params          [[buffer(3)]], // [H, L]
    uint tid                       [[thread_index_in_threadgroup]],
    uint tgx                       [[threadgroup_position_in_grid]]
) {
    const uint H = params[0];
    const uint L = params[1];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    threadgroup float red[3 * 16];

    if (L <= 4u) {
        const uint e0 = tgx * 2u;
        const uint e1 = e0 + 1u;
        const device float* wr0 = rw_mat + ulong(e0) * ulong(H);
        const device float* wr1 = rw_mat + ulong(e1) * ulong(H);
        const device half* xp0 = x + ulong(0u) * ulong(H);
        const device half* xp1 = x + ulong(min(1u, L - 1u)) * ulong(H);
        const device half* xp2 = x + ulong(min(2u, L - 1u)) * ulong(H);
        const device half* xp3 = x + ulong(min(3u, L - 1u)) * ulong(H);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        for (uint k = tid * 4u; k < H; k += 96u * 4u) {
            const float4 w0 = *((const device float4*)(wr0 + k));
            const float4 w1 = *((const device float4*)(wr1 + k));
            const float4 x0 = float4(*((const device half4*)(xp0 + k)));
            const float4 x1 = float4(*((const device half4*)(xp1 + k)));
            const float4 x2 = float4(*((const device half4*)(xp2 + k)));
            const float4 x3 = float4(*((const device half4*)(xp3 + k)));
            a0 += dot(x0, w0); b0 += dot(x0, w1);
            a1 += dot(x1, w0); b1 += dot(x1, w1);
            a2 += dot(x2, w0); b2 += dot(x2, w1);
            a3 += dot(x3, w0); b3 += dot(x3, w1);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        b0 = simd_sum(b0); b1 = simd_sum(b1); b2 = simd_sum(b2); b3 = simd_sum(b3);
        if (lane == 0u) {
            red[sg * 16u + 0u] = a0; red[sg * 16u + 1u] = a1; red[sg * 16u + 2u] = a2; red[sg * 16u + 3u] = a3;
            red[sg * 16u + 8u] = b0; red[sg * 16u + 9u] = b1; red[sg * 16u + 10u] = b2; red[sg * 16u + 11u] = b3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < L) {
            const float ta = red[tid] + red[16u + tid] + red[32u + tid];
            const float tb = red[8u + tid] + red[24u + tid] + red[40u + tid];
            logits_out[ulong(tid) * 128ul + ulong(e0)] = ta;
            logits_out[ulong(tid) * 128ul + ulong(e1)] = tb;
        }
        return;
    }

    if (L <= 8u) {
        const uint e0 = tgx * 2u;
        const uint e1 = e0 + 1u;
        const device float* wr0 = rw_mat + ulong(e0) * ulong(H);
        const device float* wr1 = rw_mat + ulong(e1) * ulong(H);
        const device half* xp0 = x + ulong(0u) * ulong(H);
        const device half* xp1 = x + ulong(1u) * ulong(H);
        const device half* xp2 = x + ulong(2u) * ulong(H);
        const device half* xp3 = x + ulong(3u) * ulong(H);
        const device half* xp4 = x + ulong(4u) * ulong(H);
        const device half* xp5 = x + ulong(min(5u, L - 1u)) * ulong(H);
        const device half* xp6 = x + ulong(min(6u, L - 1u)) * ulong(H);
        const device half* xp7 = x + ulong(min(7u, L - 1u)) * ulong(H);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
        for (uint k = tid * 4u; k < H; k += 96u * 4u) {
            const float4 w0 = *((const device float4*)(wr0 + k));
            const float4 w1 = *((const device float4*)(wr1 + k));
            #define INK2_RT_ACC(XP, A, B) do { \
                const float4 _xv = float4(*((const device half4*)((XP) + k))); \
                (A) += dot(_xv, w0); (B) += dot(_xv, w1); \
            } while (0)
            INK2_RT_ACC(xp0, a0, b0); INK2_RT_ACC(xp1, a1, b1);
            INK2_RT_ACC(xp2, a2, b2); INK2_RT_ACC(xp3, a3, b3);
            INK2_RT_ACC(xp4, a4, b4); INK2_RT_ACC(xp5, a5, b5);
            INK2_RT_ACC(xp6, a6, b6); INK2_RT_ACC(xp7, a7, b7);
            #undef INK2_RT_ACC
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
        b0 = simd_sum(b0); b1 = simd_sum(b1); b2 = simd_sum(b2); b3 = simd_sum(b3);
        b4 = simd_sum(b4); b5 = simd_sum(b5); b6 = simd_sum(b6); b7 = simd_sum(b7);
        if (lane == 0u) {
            red[sg * 16u + 0u] = a0; red[sg * 16u + 1u] = a1; red[sg * 16u + 2u] = a2; red[sg * 16u + 3u] = a3;
            red[sg * 16u + 4u] = a4; red[sg * 16u + 5u] = a5; red[sg * 16u + 6u] = a6; red[sg * 16u + 7u] = a7;
            red[sg * 16u + 8u] = b0; red[sg * 16u + 9u] = b1; red[sg * 16u + 10u] = b2; red[sg * 16u + 11u] = b3;
            red[sg * 16u + 12u] = b4; red[sg * 16u + 13u] = b5; red[sg * 16u + 14u] = b6; red[sg * 16u + 15u] = b7;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < L) {
            const float ta = red[tid] + red[16u + tid] + red[32u + tid];
            const float tb = red[8u + tid] + red[24u + tid] + red[40u + tid];
            logits_out[ulong(tid) * 128ul + ulong(e0)] = ta;
            logits_out[ulong(tid) * 128ul + ulong(e1)] = tb;
        }
        return;
    }

    const uint e = tgx;
    const device float* wr = rw_mat + ulong(e) * ulong(H);
    const device half* xp0 = x + ulong(0u) * ulong(H);
    const device half* xp1 = x + ulong(1u) * ulong(H);
    const device half* xp2 = x + ulong(2u) * ulong(H);
    const device half* xp3 = x + ulong(3u) * ulong(H);
    const device half* xp4 = x + ulong(4u) * ulong(H);
    const device half* xp5 = x + ulong(5u) * ulong(H);
    const device half* xp6 = x + ulong(6u) * ulong(H);
    const device half* xp7 = x + ulong(7u) * ulong(H);
    const device half* xp8 = x + ulong(8u) * ulong(H);
    const device half* xp9 = x + ulong(min(9u, L - 1u)) * ulong(H);
    const device half* xp10 = x + ulong(min(10u, L - 1u)) * ulong(H);
    const device half* xp11 = x + ulong(min(11u, L - 1u)) * ulong(H);
    const device half* xp12 = x + ulong(min(12u, L - 1u)) * ulong(H);
    const device half* xp13 = x + ulong(min(13u, L - 1u)) * ulong(H);
    const device half* xp14 = x + ulong(min(14u, L - 1u)) * ulong(H);
    const device half* xp15 = x + ulong(min(15u, L - 1u)) * ulong(H);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;
    for (uint k = tid * 4u; k < H; k += 96u * 4u) {
        const float4 wv = *((const device float4*)(wr + k));
        #define INK2_RT16(XP, A) do { (A) += dot(float4(*((const device half4*)((XP) + k))), wv); } while (0)
        INK2_RT16(xp0, a0); INK2_RT16(xp1, a1); INK2_RT16(xp2, a2); INK2_RT16(xp3, a3);
        INK2_RT16(xp4, a4); INK2_RT16(xp5, a5); INK2_RT16(xp6, a6); INK2_RT16(xp7, a7);
        INK2_RT16(xp8, a8); INK2_RT16(xp9, a9); INK2_RT16(xp10, a10); INK2_RT16(xp11, a11);
        INK2_RT16(xp12, a12); INK2_RT16(xp13, a13); INK2_RT16(xp14, a14); INK2_RT16(xp15, a15);
        #undef INK2_RT16
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
    a8 = simd_sum(a8); a9 = simd_sum(a9); a10 = simd_sum(a10); a11 = simd_sum(a11);
    a12 = simd_sum(a12); a13 = simd_sum(a13); a14 = simd_sum(a14); a15 = simd_sum(a15);
    if (lane == 0u) {
        red[sg * 16u + 0u] = a0; red[sg * 16u + 1u] = a1; red[sg * 16u + 2u] = a2; red[sg * 16u + 3u] = a3;
        red[sg * 16u + 4u] = a4; red[sg * 16u + 5u] = a5; red[sg * 16u + 6u] = a6; red[sg * 16u + 7u] = a7;
        red[sg * 16u + 8u] = a8; red[sg * 16u + 9u] = a9; red[sg * 16u + 10u] = a10; red[sg * 16u + 11u] = a11;
        red[sg * 16u + 12u] = a12; red[sg * 16u + 13u] = a13; red[sg * 16u + 14u] = a14; red[sg * 16u + 15u] = a15;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < L) {
        logits_out[ulong(tid) * 128ul + ulong(e)] = red[tid] + red[16u + tid] + red[32u + tid];
    }
}

static inline void ink2_router_topk_rows(
    const device float* logits_in, const device float* rbias,
    device uint* eids_out, device float* rw_out,
    threadgroup uint8_t* s_eids, threadgroup atomic_int* cnt,
    uint n_rows, uint TOPK, float route_scale, uint sg, uint lane
) {
    for (uint row = sg; row < n_rows; row += 8u) {
        float sig[4], bia[4];
        bool taken[4] = {false, false, false, false};
        const device float* row_lg = logits_in + row * 128u;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; ++j) {
            const uint e = lane + j * 32u;
            const float s = dmlx_sigmoid(row_lg[e]);
            sig[j] = s;
            bia[j] = s + rbias[e];
        }
        uint chosen_e[8];
        float chosen_s[8];
        float sum = 0.0f;
        for (uint k = 0; k < TOPK; ++k) {
            float v = -INFINITY, sv = 0.0f;
            uint idx = 128u;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4u; ++j) {
                if (!taken[j]) {
                    const uint e = lane + j * 32u;
                    const float bv = bia[j];
                    if (bv > v || (bv == v && e < idx)) { v = bv; idx = e; sv = sig[j]; }
                }
            }
            for (ushort o = 16u; o > 0u; o >>= 1) {
                const float ov = simd_shuffle_down(v, o);
                const uint oi = simd_shuffle_down(idx, o);
                const float os = simd_shuffle_down(sv, o);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; sv = os; }
            }
            const uint win = simd_broadcast(idx, 0);
            const float win_s = simd_broadcast(sv, 0);
            if ((win & 31u) == lane) taken[win >> 5] = true;
            if (lane == 0u) { chosen_e[k] = win; chosen_s[k] = win_s; sum += win_s; }
        }
        if (lane == 0u) {
            const float inv_denom = route_scale / (sum + 1e-20f);
            for (uint k = 0; k < TOPK; ++k) {
                const uint p = row * TOPK + k, e = chosen_e[k];
                eids_out[p] = e;
                s_eids[p] = uint8_t(e);
                rw_out[p] = chosen_s[k] * inv_denom;
                atomic_fetch_add_explicit(&cnt[e], 1, memory_order_relaxed);
            }
        }
    }
}

// Parallel simd-local TopK selection (1 simdgroup per token row, ZERO barriers in TopK!)
// + Expert Grouping Plan in 1 TG of 256 threads (8 simdgroups = MAX_L)
kernel void ink2_moe_router_topk_plan(
    const device float* logits_in  [[buffer(0)]],
    const device float* rbias      [[buffer(1)]],
    device uint* eids_out          [[buffer(2)]],
    device float* rw_out           [[buffer(3)]],
    device int* rowmap             [[buffer(4)]],
    device int* active_meta        [[buffer(5)]],
    constant uint* params          [[buffer(6)]], // [L, E=128, topk=8, route_scale_bits, tgx_up, tgx_down]
    device uint* indirect_args     [[buffer(7)]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    const uint L = params[0], E = params[1], TOPK = params[2];
    const float route_scale = as_type<float>(params[3]);
    const uint lane = tid & 31u, sg = tid >> 5;

    threadgroup uint8_t s_eids[MAX_L * 8];
    threadgroup atomic_int cnt[128];
    threadgroup int off[129];

    if (tid < 128u) atomic_store_explicit(&cnt[tid], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ink2_router_topk_rows(logits_in, rbias, eids_out, rw_out, s_eids, cnt, L, TOPK, route_scale, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint P = L * TOPK;
    threadgroup int sg_c[4];
    threadgroup int sg_na[4];
    if (E == 128u) {
        int c_e = 0, act_e = 0, o_sg = 0, na_sg = 0;
        if (tid < 128u) {
            c_e = atomic_load_explicit(&cnt[tid], memory_order_relaxed);
            act_e = (c_e > 0) ? 1 : 0;
            o_sg = simd_prefix_exclusive_sum(c_e);
            na_sg = simd_prefix_exclusive_sum(act_e);
            const int tot_c = simd_sum(c_e);
            const int tot_na = simd_sum(act_e);
            if (lane == 0u) {
                sg_c[sg] = tot_c;
                sg_na[sg] = tot_na;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {
            int base_o = 0, base_na = 0;
            if (sg > 0u) { base_o += sg_c[0]; base_na += sg_na[0]; }
            if (sg > 1u) { base_o += sg_c[1]; base_na += sg_na[1]; }
            if (sg > 2u) { base_o += sg_c[2]; base_na += sg_na[2]; }
            const int o_e = base_o + o_sg;
            const int na_e = base_na + na_sg;
            off[tid] = o_e;
            if (c_e > 0) {
                active_meta[1 + na_e * 3 + 0] = int(tid);
                active_meta[1 + na_e * 3 + 1] = o_e;
                active_meta[1 + na_e * 3 + 2] = o_e + c_e;
            }
        }
        if (tid == 0u) {
            const int tot_o = sg_c[0] + sg_c[1] + sg_c[2] + sg_c[3];
            const int tot_na = sg_na[0] + sg_na[1] + sg_na[2] + sg_na[3];
            off[128] = tot_o;
            active_meta[0] = tot_na;
            indirect_args[0] = params[4];
            indirect_args[1] = uint(tot_na);
            indirect_args[2] = 1u;
            indirect_args[3] = params[5];
            indirect_args[4] = uint(tot_na);
            indirect_args[5] = 1u;
        }
    } else if (tid == 0u) {
        int o = 0;
        int na = 0;
        for (int e = 0; e < int(E); ++e) {
            off[e] = o;
            const int n = atomic_load_explicit(&cnt[e], memory_order_relaxed);
            if (n > 0) {
                active_meta[1 + na * 3 + 0] = e;
                active_meta[1 + na * 3 + 1] = o;
                active_meta[1 + na * 3 + 2] = o + n;
                na++;
                o += n;
            }
        }
        off[E] = o;
        active_meta[0] = na;
        indirect_args[0] = params[4];
        indirect_args[1] = uint(na);
        indirect_args[2] = 1u;
        indirect_args[3] = params[5];
        indirect_args[4] = uint(na);
        indirect_args[5] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < P) {
        const uint e = s_eids[tid];
        int rank = 0;
        for (uint q = 0; q < tid; ++q) {
            if (s_eids[q] == e) rank++;
        }
        rowmap[off[e] + rank] = int(tid);
    }
}

// ============================================================
// 9. Grouped-by-Expert NVFP4 MoE (GS=16): Gate/Up + SwiGLU & Down
// ============================================================
static inline void ink2_nvfp4_fill_lut_1k(threadgroup half2* lut, uint tid, uint nt) {
    for (uint i = tid; i < 256u; i += nt) {
        const uint t = (i & 0x0Fu) | ((i & 0xF0u) << 12);
        lut[i] = as_type<half2>(((t & 0x70007u) << 9) | ((t & 0x80008u) << 12)) * 1024.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline float ink2_nv_scale_lut(uint8_t b) {
    // Pairs with 1KB lut[256] (which stores E2M1 * 2^-4): scale = E4M3 * 2^4 -> exact E2M1 * E4M3.
    return float(as_type<half>(ushort((b & 0x7fu) << 7))) * 4096.0f;
}

static inline half ink2_swi_softcap_h(float gv, float uv, float gcap, float ucap) {
    return half(bfloat16_t((metal::precise::tanh(gv / gcap) * gcap * dmlx_sigmoid(gv)) *
                           (metal::precise::tanh(uv / ucap) * ucap)));
}

static inline void ink2_swi_softcap_store2(
    device half* act, int pos, int I, int row0,
    float a0, float a1, float a2, float a3, float inv, float gcap, float ucap
) {
    device half* dst = act + ulong(pos) * ulong(I) + ulong(row0 >> 1);
    dst[0] = ink2_swi_softcap_h(float(bfloat16_t(a0 * inv)), float(bfloat16_t(a1 * inv)), gcap, ucap);
    dst[1] = ink2_swi_softcap_h(float(bfloat16_t(a2 * inv)), float(bfloat16_t(a3 * inv)), gcap, ucap);
}

static inline void ink2_bf16_store4(
    device bfloat16_t* pair_out, int pair, int N, int row0,
    float a0, float a1, float a2, float a3, float inv
) {
    device bfloat16_t* dst = pair_out + ulong(pair) * ulong(N) + ulong(row0);
    dst[0] = bfloat16_t(a0 * inv); dst[1] = bfloat16_t(a1 * inv);
    dst[2] = bfloat16_t(a2 * inv); dst[3] = bfloat16_t(a3 * inv);
}

// Reads-first, 1KB LUT + float2 vectorized NVFP4 grouped-MoE tile (reaches 221-231 GB/s vs 56 GB/s scalar).
template <int K, int V, int LW, typename TA>
static inline void ink2_nvfp4_tile_lut(
    const device TA* x,
    const thread int* src_rows,
    const device uint32_t* wr,
    const device uint8_t* sr,
    int KW, int KG, uint lane,
    const threadgroup half2* lut,
    thread float acc[V][4]
) {
    constexpr int NW = LW / 8;
    #pragma clang loop unroll(full)
    for (int v = 0; v < V; ++v)
        #pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) acc[v][r] = 0.0f;

    for (int k0 = int(lane) * LW; k0 < K; k0 += 32 * LW) {
        float2 xv[V][8];
        #pragma clang loop unroll(full)
        for (int v = 0; v < V; ++v) {
            const device vec<TA, 4>* xp = (const device vec<TA, 4>*)(x + ulong(src_rows[v]) * ulong(K) + k0);
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2 * NW; ++i) {
                const float4 xf = float4(xp[i]);
                xv[v][2 * i + 0] = float2(xf[0], xf[1]);
                xv[v][2 * i + 1] = float2(xf[2], xf[3]);
            }
        }
        uint2 qw[4];
        float scv[4];
        #pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            qw[r] = (NW == 1)
                ? uint2(wr[r * KW + (k0 >> 3)], 0u)
                : *((const device uint2*)(wr + r * KW + (k0 >> 3)));
            scv[r] = ink2_nv_scale_lut(sr[r * KG + (k0 >> 4)]);
        }
        #pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            const uint qx = qw[r].x;
            const float2 w0 = float2(lut[qx & 0xFFu]);
            const float2 w1 = float2(lut[(qx >> 8) & 0xFFu]);
            const float2 w2 = float2(lut[(qx >> 16) & 0xFFu]);
            const float2 w3 = float2(lut[(qx >> 24) & 0xFFu]);
            const float s = scv[r];
            if (NW == 2) {
                const uint qy = qw[r].y;
                const float2 w4 = float2(lut[qy & 0xFFu]);
                const float2 w5 = float2(lut[(qy >> 8) & 0xFFu]);
                const float2 w6 = float2(lut[(qy >> 16) & 0xFFu]);
                const float2 w7 = float2(lut[(qy >> 24) & 0xFFu]);
                #pragma clang loop unroll(full)
                for (int v = 0; v < V; ++v) {
                    const float2 d = fma(xv[v][0], w0, fma(xv[v][1], w1, fma(xv[v][2], w2, fma(xv[v][3], w3,
                                     fma(xv[v][4], w4, fma(xv[v][5], w5, fma(xv[v][6], w6, xv[v][7] * w7)))))));
                    acc[v][r] = fma(s, d.x + d.y, acc[v][r]);
                }
            } else {
                #pragma clang loop unroll(full)
                for (int v = 0; v < V; ++v) {
                    const float2 d = fma(xv[v][0], w0, fma(xv[v][1], w1, fma(xv[v][2], w2, xv[v][3] * w3)));
                    acc[v][r] = fma(s, d.x + d.y, acc[v][r]);
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for (int v = 0; v < V; ++v) {
        acc[v][0] = simd_sum(acc[v][0]);
        acc[v][1] = simd_sum(acc[v][1]);
        acc[v][2] = simd_sum(acc[v][2]);
        acc[v][3] = simd_sum(acc[v][3]);
    }
}

template <int V>
static inline void ink2_nvfp4_gu_step(
    const device bfloat16_t* x, const thread int* src,
    const device uint32_t* wr, const device uint8_t* sr,
    uint lane, const threadgroup half2* lut,
    device half* act, int pos, int take, int row0, float inv, float gcap, float ucap
) {
    float acc[V][4];
    ink2_nvfp4_tile_lut<2304, V, 16>(x, src, wr, sr, 2304 / 8, 2304 / 16, lane, lut, acc);
    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (int v = 0; v < V; ++v) {
            if (v < take) ink2_swi_softcap_store2(act, pos + v, 1152, row0, acc[v][0], acc[v][1], acc[v][2], acc[v][3], inv, gcap, ucap);
        }
    }
}

template <int V>
static inline void ink2_nvfp4_down_step(
    const device half* act, const thread int* src, const thread int* dst_p,
    const device uint32_t* wr, const device uint8_t* sr,
    uint lane, const threadgroup half2* lut,
    device bfloat16_t* pair_out, int take, int row0, float inv
) {
    float acc[V][4];
    ink2_nvfp4_tile_lut<1152, V, 8>(act, src, wr, sr, 1152 / 8, 1152 / 16, lane, lut, acc);
    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (int v = 0; v < V; ++v) {
            if (v < take) ink2_bf16_store4(pair_out, dst_p[v], 2304, row0, acc[v][0], acc[v][1], acc[v][2], acc[v][3], inv);
        }
    }
}

// Grouped NVFP4 gate_up (K=2304, N2=2304) -> act [P, 1152] half.
kernel void ink2_moe_nvfp4_gate_up(
    const device bfloat16_t* x     [[buffer(0)]],
    const device uint32_t* w       [[buffer(1)]],
    const device uint8_t* sc       [[buffer(2)]],
    const device float* gs         [[buffer(3)]],
    const device int* rowmap       [[buffer(4)]],
    const device int* active_meta  [[buffer(5)]],
    device half* act               [[buffer(6)]],
    constant uint* params          [[buffer(7)]], // [K, N2, topk, gcap_bits, ucap_bits]
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]]
) {
    const int t = int(tgid.y);
    if (t >= active_meta[0]) return;
    threadgroup half2 lut[256];
    ink2_nvfp4_fill_lut_1k(lut, sg * 32u + lane, 128u);

    const int expert = active_meta[1 + t * 3 + 0];
    const int beg = active_meta[1 + t * 3 + 1];
    const int end = active_meta[1 + t * 3 + 2];
    const int TOPK = int(params[2]);
    const float gcap = as_type<float>(params[3]), ucap = as_type<float>(params[4]);
    const int row0 = int(tgid.x) * 16 + int(sg) * 4;
    const float inv = gs[expert] / 2688.0f;
    const device uint32_t* wr = w + (ulong(expert) * 2304ul + ulong(row0)) * (2304ul / 8ul);
    const device uint8_t* sr = sc + (ulong(expert) * 2304ul + ulong(row0)) * (2304ul / 16ul);

    for (int pos = beg; pos < end; ) {
        const int rem = end - pos, take = min(rem, 4);
        int src[4];
        #pragma clang loop unroll(full)
        for (int v = 0; v < 4; ++v) src[v] = rowmap[min(pos + v, end - 1)] / TOPK;
        if (rem == 1) ink2_nvfp4_gu_step<1>(x, src, wr, sr, lane, lut, act, pos, 1, row0, inv, gcap, ucap);
        else if (rem == 2) ink2_nvfp4_gu_step<2>(x, src, wr, sr, lane, lut, act, pos, 2, row0, inv, gcap, ucap);
        else ink2_nvfp4_gu_step<4>(x, src, wr, sr, lane, lut, act, pos, take, row0, inv, gcap, ucap);
        pos += take;
    }
}

// Grouped NVFP4 down (K=1152, N=2304).
kernel void ink2_moe_nvfp4_down(
    const device half* act         [[buffer(0)]],
    const device uint32_t* w       [[buffer(1)]],
    const device uint8_t* sc       [[buffer(2)]],
    const device float* gs         [[buffer(3)]],
    const device int* rowmap       [[buffer(4)]],
    const device int* active_meta  [[buffer(5)]],
    device bfloat16_t* pair_out    [[buffer(6)]],
    constant uint* params          [[buffer(7)]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]]
) {
    const int t = int(tgid.y);
    if (t >= active_meta[0]) return;
    threadgroup half2 lut[256];
    ink2_nvfp4_fill_lut_1k(lut, sg * 32u + lane, 128u);

    const int expert = active_meta[1 + t * 3 + 0];
    const int beg = active_meta[1 + t * 3 + 1];
    const int end = active_meta[1 + t * 3 + 2];
    const int row0 = int(tgid.x) * 16 + int(sg) * 4;
    const float inv = gs[expert] / 2688.0f;
    const device uint32_t* wr = w + (ulong(expert) * 2304ul + ulong(row0)) * (1152ul / 8ul);
    const device uint8_t* sr = sc + (ulong(expert) * 2304ul + ulong(row0)) * (1152ul / 16ul);

    for (int pos = beg; pos < end; ) {
        const int rem = end - pos, take = min(rem, 4);
        int src[4], dst_p[4];
        #pragma clang loop unroll(full)
        for (int v = 0; v < 4; ++v) { const int p = min(pos + v, end - 1); src[v] = p; dst_p[v] = rowmap[p]; }
        if (rem == 1) ink2_nvfp4_down_step<1>(act, src, dst_p, wr, sr, lane, lut, pair_out, 1, row0, inv);
        else if (rem == 2) ink2_nvfp4_down_step<2>(act, src, dst_p, wr, sr, lane, lut, pair_out, 2, row0, inv);
        else ink2_nvfp4_down_step<4>(act, src, dst_p, wr, sr, lane, lut, pair_out, take, row0, inv);
        pos += take;
    }
}

static inline float ink2_mx_fp8(uint8_t b) {
    const ushort v = b & 127u;
    const ushort u = (v << 7) | (((v + 1u) >> 7) << 14) | (ushort((b >> 7) & 1u) << 15);
    return float(as_type<half>(u)) * 256.0f;
}

static inline float ink2_mx_e8m0(uint8_t b) {
    return as_type<float>(b == 0u ? 0x400000u : (b == 0xFFu ? 0x7FC00000u : uint(b) << 23));
}

template <int K, int V, typename TA>
static inline void ink2_mxfp8_tile(
    const device TA* x,
    const thread int* src_rows,
    const device uint8_t* wr,
    const device uint8_t* sr,
    int KG, uint lane,
    thread float acc[V][4]
) {
    #pragma clang loop unroll(full)
    for (int v = 0; v < V; ++v)
        #pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) acc[v][r] = 0.0f;

    for (int k0 = int(lane) * 8; k0 < K; k0 += 256) {
        const int kg = k0 >> 5;
        uint2 wq[4];
        float sc[4];
        #pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            wq[r] = *((const device uint2*)(wr + ulong(r) * ulong(K) + k0));
            sc[r] = ink2_mx_e8m0(sr[r * KG + kg]);
        }
        #pragma clang loop unroll(full)
        for (int v = 0; v < V; ++v) {
            const device vec<TA, 4>* xp = (const device vec<TA, 4>*)(x + ulong(src_rows[v]) * ulong(K) + k0);
            const float4 x0 = float4(xp[0]);
            const float4 x1 = float4(xp[1]);
            #pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                const uint lo = wq[r].x;
                const uint hi = wq[r].y;
                const float4 w0 = float4(ink2_mx_fp8(lo & 0xFFu), ink2_mx_fp8((lo >> 8) & 0xFFu),
                                         ink2_mx_fp8((lo >> 16) & 0xFFu), ink2_mx_fp8(lo >> 24));
                const float4 w1 = float4(ink2_mx_fp8(hi & 0xFFu), ink2_mx_fp8((hi >> 8) & 0xFFu),
                                         ink2_mx_fp8((hi >> 16) & 0xFFu), ink2_mx_fp8(hi >> 24));
                acc[v][r] = fma(sc[r], dot(x0, w0) + dot(x1, w1), acc[v][r]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (int v = 0; v < V; ++v) {
        acc[v][0] = simd_sum(acc[v][0]);
        acc[v][1] = simd_sum(acc[v][1]);
        acc[v][2] = simd_sum(acc[v][2]);
        acc[v][3] = simd_sum(acc[v][3]);
    }
}

template <int V>
static inline void ink2_mxfp8_gu_step(
    const device bfloat16_t* x, const thread int* src,
    const device uint8_t* wr, const device uint8_t* sr,
    uint lane, device half* act, int pos, int take, int I, int row0, float gcap, float ucap
) {
    float acc[V][4];
    ink2_mxfp8_tile<2304, V>(x, src, wr, sr, 2304 / 32, lane, acc);
    if (lane == 0u) {
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            if (v < take) ink2_swi_softcap_store2(act, pos + v, I, row0, acc[v][0], acc[v][1], acc[v][2], acc[v][3], 1.0f, gcap, ucap);
        }
    }
}

template <int V>
static inline void ink2_mxfp8_down_step(
    const device half* act, const thread int* src, const thread int* dst_p,
    const device uint8_t* wr, const device uint8_t* sr,
    uint lane, device bfloat16_t* pair_out, int take, int N, int row0
) {
    float acc[V][4];
    ink2_mxfp8_tile<1152, V>(act, src, wr, sr, 1152 / 32, lane, acc);
    if (lane == 0u) {
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            if (v < take) ink2_bf16_store4(pair_out, dst_p[v], N, row0, acc[v][0], acc[v][1], acc[v][2], acc[v][3], 1.0f);
        }
    }
}

kernel void ink2_moe_mxfp8_gate_up(
    const device bfloat16_t* x     [[buffer(0)]],
    const device uint8_t* w        [[buffer(1)]],
    const device uint8_t* sc       [[buffer(2)]],
    const device int* rowmap       [[buffer(3)]],
    const device int* active_meta  [[buffer(4)]],
    device half* act               [[buffer(5)]],
    constant uint* params          [[buffer(6)]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]]
) {
    const int t = int(tgid.y);
    if (t >= active_meta[0]) return;
    const int expert = active_meta[1 + t * 3 + 0], beg = active_meta[1 + t * 3 + 1], end = active_meta[1 + t * 3 + 2];
    const int N2 = int(params[1]), TOPK = int(params[2]), I = N2 >> 1;
    const float gcap = as_type<float>(params[3]), ucap = as_type<float>(params[4]);
    const int row0 = int(tgid.x) * 8 + int(sg) * 4;
    const device uint8_t* wr = w + (ulong(expert) * ulong(N2) + ulong(row0)) * 2304ul;
    const device uint8_t* sr = sc + (ulong(expert) * ulong(N2) + ulong(row0)) * (2304ul / 32ul);

    for (int pos = beg; pos < end; ) {
        const int nv = end - pos, take = min(nv, 4);
        int src[4];
        #pragma unroll
        for (int v = 0; v < 4; ++v) src[v] = rowmap[min(pos + v, end - 1)] / TOPK;
        if (nv == 1) ink2_mxfp8_gu_step<1>(x, src, wr, sr, lane, act, pos, 1, I, row0, gcap, ucap);
        else if (nv == 2) ink2_mxfp8_gu_step<2>(x, src, wr, sr, lane, act, pos, 2, I, row0, gcap, ucap);
        else ink2_mxfp8_gu_step<4>(x, src, wr, sr, lane, act, pos, take, I, row0, gcap, ucap);
        pos += take;
    }
}

kernel void ink2_moe_mxfp8_down(
    const device half* act         [[buffer(0)]],
    const device uint8_t* w        [[buffer(1)]],
    const device uint8_t* sc       [[buffer(2)]],
    const device int* rowmap       [[buffer(3)]],
    const device int* active_meta  [[buffer(4)]],
    device bfloat16_t* pair_out    [[buffer(5)]],
    constant uint* params          [[buffer(6)]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]]
) {
    const int t = int(tgid.y);
    if (t >= active_meta[0]) return;
    const int expert = active_meta[1 + t * 3 + 0], beg = active_meta[1 + t * 3 + 1], end = active_meta[1 + t * 3 + 2];
    const int N = int(params[1]), row0 = int(tgid.x) * 8 + int(sg) * 4;
    const device uint8_t* wr = w + (ulong(expert) * ulong(N) + ulong(row0)) * 1152ul;
    const device uint8_t* sr = sc + (ulong(expert) * ulong(N) + ulong(row0)) * (1152ul / 32ul);

    for (int pos = beg; pos < end; ) {
        const int nv = end - pos, take = min(nv, 4);
        int src[4], dst_p[4];
        #pragma unroll
        for (int v = 0; v < 4; ++v) { const int p = min(pos + v, end - 1); src[v] = p; dst_p[v] = rowmap[p]; }
        if (nv == 1) ink2_mxfp8_down_step<1>(act, src, dst_p, wr, sr, lane, pair_out, 1, N, row0);
        else if (nv == 2) ink2_mxfp8_down_step<2>(act, src, dst_p, wr, sr, lane, pair_out, 2, N, row0);
        else ink2_mxfp8_down_step<4>(act, src, dst_p, wr, sr, lane, pair_out, take, N, row0);
        pos += take;
    }
}

// Weighted sum of TOPK expert outputs -> tape conv_in[3] [L, H] bf16
kernel void ink2_moe_reduce(
    const device bfloat16_t* pair_out [[buffer(0)]], // [L*8, H] bf16
    const device float* rw            [[buffer(1)]], // [L*8] f32
    device bfloat16_t* expert_out     [[buffer(2)]], // [L, H] bf16
    constant uint* params             [[buffer(3)]], // [H, topk]
    uint2 gid                         [[thread_position_in_grid]] // (ch, l)
) {
    const uint H = params[0];
    const uint TOPK = params[1];
    const uint ch = gid.x;
    const uint l = gid.y;
    if (ch >= H) return;
    float tot = 0.0f;
    for (uint k = 0; k < TOPK; ++k) {
        const uint p = l * TOPK + k;
        tot += float(pair_out[ulong(p) * ulong(H) + ch]) * rw[p];
    }
    expert_out[ulong(l) * ulong(H) + ch] = bfloat16_t(tot);
}

kernel void ink2_pf_moe_reduce_vec4(
    const device vec<bfloat16_t, 4>* pair_out [[buffer(0)]],
    const device float* rw                    [[buffer(1)]],
    device vec<bfloat16_t, 4>* expert_out     [[buffer(2)]],
    constant uint* params                     [[buffer(3)]], // [H/4, topk]
    uint2 gid                                 [[thread_position_in_grid]]
) {
    const uint H4 = params[0];
    const uint TOPK = params[1];
    const uint c4 = gid.x;
    const uint l = gid.y;
    if (c4 >= H4) return;
    float4 tot = float4(0.0f);
    #pragma unroll
    for (uint k = 0; k < TOPK; ++k) {
        const uint p = l * TOPK + k;
        tot = fma(float4(pair_out[ulong(p) * ulong(H4) + c4]), float4(rw[p]), tot);
    }
    expert_out[ulong(l) * ulong(H4) + c4] = vec<bfloat16_t, 4>(
        bfloat16_t(tot.x), bfloat16_t(tot.y), bfloat16_t(tot.z), bfloat16_t(tot.w));
}

// Fused MoE weighted reduce + post-MLP static conv + residual add for one slot.
// Eliminates 52 dispatches, 52 barriers, and 52 [L, H] intermediate round-trips per verify step.
kernel void ink2_moe_reduce_post_mlp_conv(
    const device bfloat16_t* pair_out [[buffer(0)]], // [sL * TOPK, H] bf16 (slice for this slot)
    const device float* rw            [[buffer(1)]], // [sL * TOPK] f32
    const device bfloat16_t* st       [[buffer(2)]], // [3, H] bf16
    const device bfloat16_t* w        [[buffer(3)]], // [H, 4] bf16
    const device float* res           [[buffer(4)]], // [sL, H] f32
    const device int* idx             [[buffer(5)]], // [sL * 4] i32
    device bfloat16_t* conv_tape_out  [[buffer(6)]], // [sL, H] bf16 (for commit_conv)
    device bfloat16_t* out_h          [[buffer(7)]], // [sL, H] bf16
    constant uint* params             [[buffer(8)]], // [H, topk, sL, has_state]
    uint ch                           [[thread_position_in_grid]]
) {
    const uint H = params[0];
    const uint TOPK = params[1];
    const uint sL = params[2];
    const uint has_state = params[3];
    if (ch >= H) return;

    bfloat16_t e_out[MAX_L];
    for (uint l = 0u; l < sL; ++l) {
        float tot = 0.0f;
        for (uint k = 0u; k < TOPK; ++k) {
            const uint p = l * TOPK + k;
            tot += float(pair_out[ulong(p) * ulong(H) + ch]) * rw[p];
        }
        const bfloat16_t ev = bfloat16_t(tot);
        e_out[l] = ev;
        conv_tape_out[ulong(l) * ulong(H) + ch] = ev;
    }

    const float inv_denom = 1.0f / metal::sqrt(5.0f);
    const float w0 = float(w[ulong(ch) * 4u + 0u]);
    const float w1 = float(w[ulong(ch) * 4u + 1u]);
    const float w2 = float(w[ulong(ch) * 4u + 2u]);
    const float w3 = float(w[ulong(ch) * 4u + 3u]);
    const bfloat16_t s0 = has_state ? st[0u * ulong(H) + ch] : bfloat16_t(0.0f);
    const bfloat16_t s1 = has_state ? st[1u * ulong(H) + ch] : bfloat16_t(0.0f);
    const bfloat16_t s2 = has_state ? st[2u * ulong(H) + ch] : bfloat16_t(0.0f);

    for (uint l = 0u; l < sL; ++l) {
        const uint wi0 = uint(idx[l * 4u + 0u]);
        const uint wi1 = uint(idx[l * 4u + 1u]);
        const uint wi2 = uint(idx[l * 4u + 2u]);
        const uint wi3 = uint(idx[l * 4u + 3u]);
        const bfloat16_t v0 = (wi0 == 0u) ? s0 : ((wi0 == 1u) ? s1 : ((wi0 == 2u) ? s2 : e_out[wi0 - 3u]));
        const bfloat16_t v1 = (wi1 == 0u) ? s0 : ((wi1 == 1u) ? s1 : ((wi1 == 2u) ? s2 : e_out[wi1 - 3u]));
        const bfloat16_t v2 = (wi2 == 0u) ? s0 : ((wi2 == 1u) ? s1 : ((wi2 == 2u) ? s2 : e_out[wi2 - 3u]));
        const bfloat16_t v3 = (wi3 == 0u) ? s0 : ((wi3 == 1u) ? s1 : ((wi3 == 2u) ? s2 : e_out[wi3 - 3u]));
        const float acc = float(v0) * w0 + float(v1) * w1 + float(v2) * w2 + float(v3) * w3;
        const float conv = float(bfloat16_t(acc));
        const float post = float(bfloat16_t((conv + float(e_out[l])) * inv_denom));
        out_h[ulong(l) * ulong(H) + ch] = bfloat16_t(res[ulong(l) * ulong(H) + ch] + post);
    }
}

kernel void ink2_post_mlp_conv_res(
    const device bfloat16_t* x     [[buffer(0)]],
    const device bfloat16_t* st    [[buffer(1)]],
    const device bfloat16_t* w     [[buffer(2)]],
    const device float* res        [[buffer(3)]],
    const device int* idx          [[buffer(4)]],
    device bfloat16_t* out_h       [[buffer(5)]],
    constant uint* params          [[buffer(6)]], // [H, has_state]
    uint2 gid                      [[thread_position_in_grid]]
) {
    const uint H = params[0], ch = gid.x, l = gid.y;
    if (ch >= H) return;
    const float post = float(ink2_sconv_static_val(x, st, w, idx, H, 0u, H, params[1], ch, l));
    out_h[ulong(l) * ulong(H) + ch] = bfloat16_t(res[ulong(l) * ulong(H) + ch] + post);
}

// ============================================================
// 10. Tree Commit Kernels (Conv State + KV Slab Append)
// ============================================================
template <bool USE_PATH>
static inline void ink2_commit_conv_impl(
    device bfloat16_t* st, const device bfloat16_t* xin, const device int* path,
    uint C, uint plen, uint has_state, uint col_off, uint row_stride, uint ch
) {
    if (ch >= C) return;
    const bfloat16_t old0 = has_state ? st[0u * C + ch] : bfloat16_t(0.0f);
    const bfloat16_t old1 = has_state ? st[1u * C + ch] : bfloat16_t(0.0f);
    const bfloat16_t old2 = has_state ? st[2u * C + ch] : bfloat16_t(0.0f);
    const uint total = 3u + plen;
    bfloat16_t nst[3];
    #pragma unroll
    for (uint t = 0u; t < 3u; ++t) {
        const uint pos = total - 3u + t;
        if (pos == 0u) nst[t] = old0;
        else if (pos == 1u) nst[t] = old1;
        else if (pos == 2u) nst[t] = old2;
        else {
            const uint src_row = USE_PATH ? uint(path[pos - 3u]) : (pos - 3u);
            nst[t] = xin[ulong(src_row) * ulong(row_stride) + ulong(col_off) + ch];
        }
    }
    st[0u * C + ch] = nst[0]; st[1u * C + ch] = nst[1]; st[2u * C + ch] = nst[2];
}

static inline void ink2_commit_kv_impl(
    device bfloat16_t* k_slab, device bfloat16_t* v_slab,
    const device bfloat16_t* tk, const device bfloat16_t* tv, const device int* path,
    uint HD, uint L, uint cap, uint old_len, uint plen, uint2 gid
) {
    const uint d = gid.x, h = gid.y;
    if (d >= HD) return;
    for (uint i = 0u; i < plen; ++i) {
        const ulong dst_off = (ulong(h) * ulong(cap) + ulong(old_len + i)) * ulong(HD) + d;
        const ulong src_off = (ulong(h) * ulong(L) + ulong(uint(path[i]))) * ulong(HD) + d;
        k_slab[dst_off] = tk[src_off];
        v_slab[dst_off] = tv[src_off];
    }
}

kernel void ink2_commit_conv(
    device bfloat16_t* st          [[buffer(0)]],
    const device bfloat16_t* xin   [[buffer(1)]],
    const device int* path         [[buffer(2)]],
    constant uint* params          [[buffer(3)]], // [C, path_len]
    uint ch                        [[thread_position_in_grid]]
) {
    ink2_commit_conv_impl<true>(st, xin, path, params[0], params[1], 1u, 0u, params[0], ch);
}

kernel void ink2_commit_kv(
    device bfloat16_t* k_slab      [[buffer(0)]],
    device bfloat16_t* v_slab      [[buffer(1)]],
    const device bfloat16_t* tk    [[buffer(2)]],
    const device bfloat16_t* tv    [[buffer(3)]],
    const device int* path         [[buffer(4)]],
    constant uint* params          [[buffer(5)]], // [HD, L, cap, old_len, path_len]
    uint2 gid                      [[thread_position_in_grid]]
) {
    ink2_commit_kv_impl(k_slab, v_slab, tk, tv, path, params[0], params[1], params[2], params[3], params[4], gid);
}

// Greedy argmax and top-K keyed Gumbel-Max samplers are provided by metal_kernels_common.h.

// Short-prefill gate_down (6 SGs = 192t, 2 rank rows/TG, 128-bit ulong2).
kernel void ink2_pf_gate_down(
    const device bfloat16_t* jn    [[buffer(0)]],
    const device bfloat16_t* dw    [[buffer(1)]],
    device float* pf               [[buffer(2)]],
    constant uint* params          [[buffer(3)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint3 tgid                     [[threadgroup_position_in_grid]]
) {
    threadgroup float red[6 * 16];
    const uint l0 = tgid.z * 8u;
    ink2_gate_down_2r_impl<PF_MAX_L, 8u>(
        jn, dw, pf, 2u * params[0], params[1], tgid.y, tgid.x * 2u, l0, min(8u, params[2] - l0),
        tid, tid & 31u, tid >> 5, red);
}

kernel void ink2_pf_gate_mix_norm(
    const device float* pf         [[buffer(0)]],
    const device float* gw         [[buffer(1)]],
    const device float* hid        [[buffer(2)]],
    const device float* msg        [[buffer(3)]],
    device float* out_f32          [[buffer(4)]],
    constant uint* params          [[buffer(5)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint3 tgid                     [[threadgroup_position_in_grid]]
) {
    constexpr uint R_STRIDE = 72u; // 64 + 8 padding
    const uint H = params[0];
    const uint R = params[1];
    const uint hb_multi = params[2];
    const uint moff = params[3];
    const uint L = params[4];
    const uint c0 = tgid.x * 32u;
    const uint g = tgid.y;
    const uint l0 = tgid.z * 32u;
    const uint lt = (l0 < L) ? min(32u, L - l0) : 0u;
    if (lt == 0u || c0 >= H) return;

    const uint sg_m = (sg >> 1u) * 16u;
    const uint sg_n = (sg & 1u) * 16u;
    const uint lane = tid & 31u;

    threadgroup half As[32u * R_STRIDE];
    threadgroup half Bf[32u * R_STRIDE];
    threadgroup half Bm[32u * R_STRIDE];

    // 128 threads cooperatively load 32 x 64 (2048 elems -> 16 per thread = 4 x float4).
    const uint row = tid >> 2u;          // 0..31
    const uint col_base = (tid & 3u) * 16u; // 0, 16, 32, 48

    threadgroup half* a_dst = As + row * R_STRIDE + col_base;
    if (row < lt && col_base < R) {
        const device float4* p4 = (const device float4*)(pf + (ulong(g) * ulong(PF_MAX_L) + ulong(l0 + row)) * ulong(R) + col_base);
        #pragma unroll
        for (uint v = 0u; v < 4u; ++v) {
            *((threadgroup half4*)(a_dst + v * 4u)) = (col_base + v * 4u < R) ? half4(p4[v]) : half4(0.0h);
        }
    } else {
        #pragma unroll
        for (uint v = 0u; v < 4u; ++v) *((threadgroup half4*)(a_dst + v * 4u)) = half4(0.0h);
    }

    const uint c = c0 + row;
    threadgroup half* bf_dst = Bf + row * R_STRIDE + col_base;
    threadgroup half* bm_dst = Bm + row * R_STRIDE + col_base;
    if (c < H && col_base < R) {
        const device float4* wf4 = (const device float4*)(gw + (ulong(g) * ulong(2u * H) + ulong(c)) * ulong(R) + col_base);
        const device float4* wm4 = (const device float4*)(gw + (ulong(g) * ulong(2u * H) + ulong(H + c)) * ulong(R) + col_base);
        #pragma unroll
        for (uint v = 0u; v < 4u; ++v) {
            *((threadgroup half4*)(bf_dst + v * 4u)) = (col_base + v * 4u < R) ? half4(wf4[v]) : half4(0.0h);
            *((threadgroup half4*)(bm_dst + v * 4u)) = (col_base + v * 4u < R) ? half4(wm4[v]) : half4(0.0h);
        }
    } else {
        #pragma unroll
        for (uint v = 0u; v < 4u; ++v) {
            *((threadgroup half4*)(bf_dst + v * 4u)) = half4(0.0h);
            *((threadgroup half4*)(bm_dst + v * 4u)) = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> acc_f[2][2];
    simdgroup_matrix<float, 8, 8> acc_m[2][2];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            acc_f[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
            acc_m[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    #pragma unroll
    for (uint kk = 0u; kk < 64u; kk += 8u) {
        simdgroup_matrix<half, 8, 8> ma[2], mbf[2], mbm[2];
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            simdgroup_load(ma[i], As + (sg_m + i * 8u) * R_STRIDE + kk, R_STRIDE, ulong2(0, 0), false);
        }
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_load(mbf[j], Bf + (sg_n + j * 8u) * R_STRIDE + kk, R_STRIDE, ulong2(0, 0), true);
            simdgroup_load(mbm[j], Bm + (sg_n + j * 8u) * R_STRIDE + kk, R_STRIDE, ulong2(0, 0), true);
        }
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                simdgroup_multiply_accumulate(acc_f[i][j], ma[i], mbf[j], acc_f[i][j]);
                simdgroup_multiply_accumulate(acc_m[i][j], ma[i], mbm[j], acc_m[i][j]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong h_g = ulong(hb_multi ? g : 0u) * ulong(PF_MAX_L);
    const ulong m_g = ulong(moff + g) * ulong(PF_MAX_L);
    const ulong o_g = ulong(g) * ulong(PF_MAX_L);
    threadgroup float* sf = (threadgroup float*)As + sg * 64u;
    threadgroup float* sm = (threadgroup float*)Bf + sg * 64u;
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(acc_f[i][j], sf, 8u);
            simdgroup_store(acc_m[i][j], sm, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64u; idx += 32u) {
                const uint lr = sg_m + i * 8u + (idx >> 3u);
                const uint cc = c0 + sg_n + j * 8u + (idx & 7u);
                if (lr < lt && cc < H) {
                    const float f = metal::fast::tanh(sf[idx]);
                    const float m = metal::fast::tanh(sm[idx]);
                    const float hv = hid[(h_g + ulong(l0 + lr)) * ulong(H) + cc];
                    const float mv = msg[(m_g + ulong(l0 + lr)) * ulong(H) + cc];
                    out_f32[(o_g + ulong(l0 + lr)) * ulong(H) + cc] = (1.0f - f) * hv + m * mv;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Hardware MMA BQ=16 x BK=16 two-segment + chunk-KV causal SDPA with fused sigmoid output gate.
// Grid: ((S+15)/16, NKV=8, 1), TG: (192, 1, 1) (6 simdgroups = GQA=3 x RB=2, ~15 KB TG mem).
inline vec<bfloat16_t, 4> ink2_pf_load_a8_vec4(
    const device uchar* q_base,
    const device bfloat16_t* sc_base,
    const device bfloat16_t* bi_base,
    uint row,
    uint col
) {
    const ulong off = ulong(row) * 128ul + ulong(col) * 4ul;
    const uint grp = col >> 4u; // 64 elems per group -> col 0..15 => grp 0, 16..31 => grp 1
    const ulong sbo = ulong(row) * 2ul + ulong(grp);
    const float sc = float(sc_base[sbo]);
    const float bi = float(bi_base[sbo]);
    const uchar4 q = *((const device uchar4*)(q_base + off));
    return vec<bfloat16_t, 4>(
        bfloat16_t(float(q.x) * sc + bi),
        bfloat16_t(float(q.y) * sc + bi),
        bfloat16_t(float(q.z) * sc + bi),
        bfloat16_t(float(q.w) * sc + bi)
    );
}

template <bool IS_AFFINE8>
inline void ink2_pf_rel_block_sdpa_impl(
    const device float* Q,
    const device float* REL,
    const device void* CK_raw,
    const device void* CV_raw,
    const device bfloat16_t* TK,
    const device bfloat16_t* TV,
    const device bfloat16_t* RJ,
    const device bfloat16_t* QRG,
    device half* O_half,
    constant uint* params,
    const device bfloat16_t* PK,
    const device bfloat16_t* PV,
    const device bfloat16_t* KS,
    const device bfloat16_t* KB,
    const device bfloat16_t* VS,
    const device bfloat16_t* VB,
    threadgroup half* ks,
    threadgroup half* vs,
    threadgroup float* pws,
    threadgroup float* xsh,
    uint tid,
    uint sg,
    uint lane,
    uint2 tgid
) {
    constexpr uint G = 3u;
    constexpr uint RB = 2u;
    constexpr uint NSG = G * RB; // 6
    constexpr uint BQ = RB * 8u; // 16
    constexpr uint BK = 16u;
    constexpr uint HD = 128u;
    constexpr uint DF = HD / 8u; // 16
    constexpr uint KT = BK / 8u; // 2
    constexpr uint LDK = HD + 8u; // 136
    constexpr uint NT = NSG * 32u; // 192
    constexpr uint NV = (BK * (HD / 4u) + NT - 1u) / NT; // 3
    constexpr uint DREL = 16u;
    constexpr uint RF = DREL / 8u; // 2
    constexpr uint PWC = BQ + BK; // 32
    constexpr uint LDP = PWC;
    constexpr uint NP = (DREL * PWC + NT - 1u) / NT; // 3
    constexpr uint LDX = (KT + 1u) * 8u; // 24

    float ppre[NP];

    const uint NH = params[0];
    const int R = int(params[4]);
    const int L = int(params[5]);
    const uint cap = params[6];
    const int cache_start = int(params[7]);
    const int offset = int(params[8]);
    const int window = int(params[9]);
    const uint qrg_stride = params[10];
    const uint gate_off = params[11];
    const uint sink_off = params[12];
    const float scale = as_type<float>(params[13]) * M_LOG2E_F;
    const uint is_local = params[14];
    const uint prefix_len = params[15];
    const uint prefix_cap = params[16];

    const uint qb = tgid.x;
    const uint kvh = tgid.y;
    const uint h = kvh * G + sg / RB;

    const int row0 = int(qb * BQ);
    const uint qid = lane / 4u;
    const int fm = int((qid & 4u) + ((lane / 2u) % 4u));
    const int fn = int((qid & 2u) * 2u + (lane % 2u) * 2u);
    const int row = row0 + int(sg % RB) * 8 + fm;
    const bool row_ok = row < L;
    const int r_clamped = min(row, L - 1);
    const int qpos = offset + row;

    simdgroup_matrix<half, 8, 8> qh[DF];
    simdgroup_matrix<float, 8, 8> of[DF];
    {
        const device float* qrow = Q + (ulong(h) * ulong(L) + ulong(r_clamped)) * ulong(HD) + fn;
        #pragma clang loop unroll(full)
        for (uint d = 0; d < DF; ++d) {
            qh[d].thread_elements()[0] = row_ok ? half(qrow[d * 8u]) : half(0.0h);
            qh[d].thread_elements()[1] = row_ok ? half(qrow[d * 8u + 1u]) : half(0.0h);
            of[d] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    float m = row_ok ? M_LOG2E_F * float(QRG[ulong(r_clamped) * ulong(qrg_stride) + ulong(sink_off) + h]) : 0.0f;
    float l = 1.0f;

    simdgroup_matrix<float, 8, 8> rf[RF];
    {
        const device float* rrow = REL + (ulong(r_clamped) * ulong(NH) + ulong(h)) * ulong(DREL) + fn;
        #pragma clang loop unroll(full)
        for (uint d = 0; d < RF; ++d) {
            rf[d].thread_elements()[0] = rrow[d * 8u];
            rf[d].thread_elements()[1] = rrow[d * 8u + 1u];
        }
    }

    const int last_row = min(row0 + int(BQ), L) - 1;
    const int min_kpos = (window > 0 && offset + row0 + 1 > window) ? max(cache_start, offset + row0 + 1 - window) : cache_start;
    const int kstart = min_kpos;
    const int comm_start = min_kpos - cache_start;
    const int n_comm = max(0, offset - min_kpos);
    const int tk_start = max(0, min_kpos - offset);
    const int S_tot = n_comm + (L - tk_start);
    const int jend = min(S_tot, offset + last_row - kstart + 1);
    const int jbeg = 0;

    const device bfloat16_t* ckp = IS_AFFINE8 ? nullptr : ((const device bfloat16_t*)CK_raw + ulong(kvh) * ulong(cap) * ulong(HD));
    const device bfloat16_t* cvp = IS_AFFINE8 ? nullptr : ((const device bfloat16_t*)CV_raw + ulong(kvh) * ulong(cap) * ulong(HD));
    const device uchar* ckp_q = IS_AFFINE8 ? ((const device uchar*)CK_raw + ulong(kvh) * ulong(cap) * ulong(HD)) : nullptr;
    const device uchar* cvp_q = IS_AFFINE8 ? ((const device uchar*)CV_raw + ulong(kvh) * ulong(cap) * ulong(HD)) : nullptr;
    const device bfloat16_t* ksp = IS_AFFINE8 ? (KS + ulong(kvh) * ulong(cap) * 2ul) : nullptr;
    const device bfloat16_t* kbp = IS_AFFINE8 ? (KB + ulong(kvh) * ulong(cap) * 2ul) : nullptr;
    const device bfloat16_t* vsp = IS_AFFINE8 ? (VS + ulong(kvh) * ulong(cap) * 2ul) : nullptr;
    const device bfloat16_t* vbp = IS_AFFINE8 ? (VB + ulong(kvh) * ulong(cap) * 2ul) : nullptr;
    const device bfloat16_t* pkp = PK + ulong(kvh) * ulong(prefix_cap) * ulong(HD);
    const device bfloat16_t* pvp = PV + ulong(kvh) * ulong(prefix_cap) * ulong(HD);
    const device bfloat16_t* tkp = TK + ulong(kvh) * ulong(L) * ulong(HD);
    const device bfloat16_t* tvp = TV + ulong(kvh) * ulong(L) * ulong(HD);

    const int sg_row0 = row0 + int(sg % RB) * 8;
    threadgroup float* xs = xsh + sg * 8u * LDX;

    #define PF_LOAD_KV(JVAL, COL) \
        ((JVAL) < n_comm \
            ? (IS_AFFINE8 \
                ? ink2_pf_load_a8_vec4(ckp_q, ksp, kbp, uint(comm_start + (JVAL)), (COL)) \
                : ((const device vec<bfloat16_t, 4>*)dmlx_kv_row(pkp, ckp, prefix_len, uint(comm_start + (JVAL)), HD))[COL]) \
            : ((const device vec<bfloat16_t, 4>*)(tkp + ulong(tk_start + (JVAL) - n_comm) * ulong(HD)))[COL])
    #define PF_LOAD_VV(JVAL, COL) \
        ((JVAL) < n_comm \
            ? (IS_AFFINE8 \
                ? ink2_pf_load_a8_vec4(cvp_q, vsp, vbp, uint(comm_start + (JVAL)), (COL)) \
                : ((const device vec<bfloat16_t, 4>*)dmlx_kv_row(pvp, cvp, prefix_len, uint(comm_start + (JVAL)), HD))[COL]) \
            : ((const device vec<bfloat16_t, 4>*)(tvp + ulong(tk_start + (JVAL) - n_comm) * ulong(HD)))[COL])
    #define PF_LOADP(JN) { \
        const int cb = offset + row0 - (kstart + (JN)) - int(BK) + 1; \
        for (uint n = 0; n < NP; ++n) { \
            const uint i = tid + n * NT; \
            const int dd = cb + int(i % PWC); \
            ppre[n] = (i < DREL * PWC && dd >= 0 && dd < R) ? float(RJ[ulong(i / PWC) * ulong(R) + ulong(dd)]) : 0.0f; \
        } \
    }

    vec<bfloat16_t, 4> kpre[NV];
    vec<bfloat16_t, 4> vpre[NV];
    #pragma clang loop unroll(full)
    for (uint n = 0; n < NV; ++n) {
        const uint i = tid + n * NT;
        const int j = jbeg + int(i / (HD / 4u));
        const bool ok = i < BK * (HD / 4u) && j < jend;
        const uint col = i % (HD / 4u);
        kpre[n] = ok ? PF_LOAD_KV(j, col) : vec<bfloat16_t, 4>(0);
        vpre[n] = ok ? PF_LOAD_VV(j, col) : vec<bfloat16_t, 4>(0);
    }

    const int far_last = offset + row0 - kstart - int(BK) + 1 - R;
    const int jmid = (far_last < jbeg) ? jbeg : min(jend, jbeg + ((far_last - jbeg) / int(BK) + 1) * int(BK));
    PF_LOADP(jmid);

    for (int phase = 0; phase < 2; ++phase) {
        const int jb = (phase == 0) ? jbeg : jmid;
        const int je = (phase == 0) ? jmid : jend;
        const bool near_tile = (phase == 1);
        for (int j0 = jb; j0 < je; j0 += int(BK)) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint n = 0; n < NV; ++n) {
                const uint i = tid + n * NT;
                if (i < BK * (HD / 4u)) {
                    const uint r = i / (HD / 4u);
                    const uint c = (i % (HD / 4u)) * 4u;
                    *((threadgroup vec<half, 4>*)(ks + r * LDK + c)) = vec<half, 4>(kpre[n]);
                    *((threadgroup vec<half, 4>*)(vs + r * LDK + c)) = vec<half, 4>(vpre[n]);
                }
            }
            if (near_tile) {
                #pragma clang loop unroll(full)
                for (uint n = 0; n < NP; ++n) {
                    const uint i = tid + n * NT;
                    if (i < DREL * PWC) pws[(i / PWC) * LDP + (i % PWC)] = ppre[n];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint n = 0; n < NV; ++n) {
                const uint i = tid + n * NT;
                const int j = j0 + int(BK) + int(i / (HD / 4u));
                const bool ok = i < BK * (HD / 4u) && j < jend;
                const uint col = i % (HD / 4u);
                kpre[n] = ok ? PF_LOAD_KV(j, col) : vec<bfloat16_t, 4>(0);
                vpre[n] = ok ? PF_LOAD_VV(j, col) : vec<bfloat16_t, 4>(0);
            }
            if (near_tile) PF_LOADP(j0 + int(BK));

            simdgroup_matrix<float, 8, 8> sf[KT];
            #pragma clang loop unroll(full)
            for (uint t = 0; t < KT; ++t) sf[t] = simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint d = 0; d < DF; ++d) {
                #pragma clang loop unroll(full)
                for (uint t = 0; t < KT; ++t) {
                    simdgroup_matrix<half, 8, 8> kh;
                    const threadgroup half* kp = ks + (t * 8u + uint(fn)) * LDK + d * 8u + uint(fm);
                    kh.thread_elements()[0] = kp[0];
                    kh.thread_elements()[1] = kp[LDK];
                    simdgroup_multiply_accumulate(sf[t], qh[d], kh, sf[t]);
                }
            }

            float tmax = -INFINITY;
            const int dist0 = qpos - (kstart + j0 + fn);
            const int dbase = offset + sg_row0 - (kstart + j0) - int(BK) + 1;
            const bool near = near_tile && dbase < R;
            simdgroup_matrix<float, 8, 8> xf[KT + 1u];
            if (near) {
                #pragma clang loop unroll(full)
                for (uint ct = 0; ct <= KT; ++ct) {
                    xf[ct] = simdgroup_matrix<float, 8, 8>(0.0f);
                    #pragma clang loop unroll(full)
                    for (uint d = 0; d < RF; ++d) {
                        simdgroup_matrix<float, 8, 8> pw;
                        simdgroup_load(pw, pws + d * 8u * LDP + (sg % RB) * 8u + ct * 8u, LDP);
                        simdgroup_multiply_accumulate(xf[ct], rf[d], pw, xf[ct]);
                    }
                    if (is_local) {
                        xf[ct].thread_elements()[0] = float(bfloat16_t(xf[ct].thread_elements()[0]));
                        xf[ct].thread_elements()[1] = float(bfloat16_t(xf[ct].thread_elements()[1]));
                    }
                    simdgroup_store(xf[ct], xs + ct * 8u, LDX);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }

            const bool full = (row0 + offset - (kstart + j0 + int(BK) - 1) >= 0) &&
                              (window <= 0 || last_row + offset - (kstart + j0) < window) &&
                              (j0 + int(BK) <= S_tot);
            #pragma clang loop unroll(full)
            for (uint t = 0; t < KT; ++t) {
                #pragma clang loop unroll(full)
                for (uint e = 0; e < 2u; ++e) {
                    const int dist = dist0 - int(t * 8u + e);
                    const bool vis = full || (row_ok && dist >= 0 && (window <= 0 || dist < window) && (j0 + int(t * 8u) + fn + int(e) < S_tot));
                    const float bias = near ? xs[uint(fm) * LDX + uint(fm) + BK - 1u - (t * 8u + uint(fn) + e)] : 0.0f;
                    const float v = vis ? sf[t].thread_elements()[e] * scale + M_LOG2E_F * bias : -INFINITY;
                    sf[t].thread_elements()[e] = v;
                    tmax = max(tmax, v);
                }
            }
            tmax = max(tmax, simd_shuffle_xor(tmax, 1));
            tmax = max(tmax, simd_shuffle_xor(tmax, 8));
            const float nm = max(m, tmax);
            const float f = fast::exp2(m - nm);
            float psum = 0.0f;
            simdgroup_matrix<half, 8, 8> ph[KT];
            #pragma clang loop unroll(full)
            for (uint t = 0; t < KT; ++t) {
                #pragma clang loop unroll(full)
                for (uint e = 0; e < 2u; ++e) {
                    const float p = fast::exp2(sf[t].thread_elements()[e] - nm);
                    ph[t].thread_elements()[e] = half(p);
                    psum += p;
                }
            }
            psum += simd_shuffle_xor(psum, 1);
            psum += simd_shuffle_xor(psum, 8);
            m = nm;
            l = l * f + psum;
            #pragma clang loop unroll(full)
            for (uint d = 0; d < DF; ++d) {
                of[d].thread_elements()[0] *= f;
                of[d].thread_elements()[1] *= f;
            }
            #pragma clang loop unroll(full)
            for (uint t = 0; t < KT; ++t) {
                #pragma clang loop unroll(full)
                for (uint d = 0; d < DF; ++d) {
                    simdgroup_matrix<half, 8, 8> vh;
                    const vec<half, 2> vv = *((const threadgroup vec<half, 2>*)(vs + (t * 8u + uint(fm)) * LDK + d * 8u + uint(fn)));
                    vh.thread_elements()[0] = vv[0];
                    vh.thread_elements()[1] = vv[1];
                    simdgroup_multiply_accumulate(of[d], ph[t], vh, of[d]);
                }
            }
        }
    }
    #undef PF_LOAD_KV
    #undef PF_LOAD_VV
    #undef PF_LOADP

    if (row_ok) {
        const float inv = 1.0f / l;
        const ulong g_base = ulong(row) * ulong(qrg_stride) + ulong(gate_off) + ulong(h) * ulong(HD) + ulong(fn);
        device half* orow = O_half + (ulong(row) * ulong(NH) + ulong(h)) * ulong(HD) + ulong(fn);
        #pragma clang loop unroll(full)
        for (uint d = 0; d < DF; ++d) {
            float v0 = of[d].thread_elements()[0] * inv;
            float v1 = of[d].thread_elements()[1] * inv;
            if (is_local) { v0 = float(bfloat16_t(v0)); v1 = float(bfloat16_t(v1)); }
            const float g0 = dmlx_sigmoid(float(QRG[g_base + d * 8u]));
            const float g1 = dmlx_sigmoid(float(QRG[g_base + d * 8u + 1u]));
            orow[d * 8u]      = half(bfloat16_t(v0 * g0));
            orow[d * 8u + 1u] = half(bfloat16_t(v1 * g1));
        }
    }
}

kernel void ink2_pf_rel_block_sdpa(
    const device float* Q          [[buffer(0)]],
    const device float* REL        [[buffer(1)]],
    const device bfloat16_t* CK    [[buffer(2)]],
    const device bfloat16_t* CV    [[buffer(3)]],
    const device bfloat16_t* TK    [[buffer(4)]],
    const device bfloat16_t* TV    [[buffer(5)]],
    const device bfloat16_t* RJ    [[buffer(6)]],
    const device bfloat16_t* QRG   [[buffer(7)]],
    device half* O_half            [[buffer(8)]],
    constant uint* params          [[buffer(9)]],
    const device bfloat16_t* PK    [[buffer(10)]],
    const device bfloat16_t* PV    [[buffer(11)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]]
) {
    threadgroup half ks[16u * 136u];
    threadgroup half vs[16u * 136u];
    threadgroup float pws[16u * 32u];
    threadgroup float xsh[6u * 8u * 24u];
    ink2_pf_rel_block_sdpa_impl<false>(
        Q, REL, CK, CV, TK, TV, RJ, QRG, O_half, params, PK, PV,
        nullptr, nullptr, nullptr, nullptr, ks, vs, pws, xsh, tid, sg, lane, tgid);
}

kernel void ink2_pf_rel_block_sdpa_affine8_g64(
    const device float* Q          [[buffer(0)]],
    const device float* REL        [[buffer(1)]],
    const device uchar* CK         [[buffer(2)]],
    const device uchar* CV         [[buffer(3)]],
    const device bfloat16_t* TK    [[buffer(4)]],
    const device bfloat16_t* TV    [[buffer(5)]],
    const device bfloat16_t* RJ    [[buffer(6)]],
    const device bfloat16_t* QRG   [[buffer(7)]],
    device half* O_half            [[buffer(8)]],
    constant uint* params          [[buffer(9)]],
    const device bfloat16_t* KS    [[buffer(10)]],
    const device bfloat16_t* KB    [[buffer(11)]],
    const device bfloat16_t* VS    [[buffer(12)]],
    const device bfloat16_t* VB    [[buffer(13)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]]
) {
    threadgroup half ks[16u * 136u];
    threadgroup half vs[16u * 136u];
    threadgroup float pws[16u * 32u];
    threadgroup float xsh[6u * 8u * 24u];
    ink2_pf_rel_block_sdpa_impl<true>(
        Q, REL, CK, CV, TK, TV, RJ, QRG, O_half, params, nullptr, nullptr,
        KS, KB, VS, VB, ks, vs, pws, xsh, tid, sg, lane, tgid);
}

kernel void ink2_pf_moe_router_gemm(
    const device half* x           [[buffer(0)]],
    const device float* rw_mat     [[buffer(1)]],
    device float* logits_out       [[buffer(2)]],
    constant uint* params          [[buffer(3)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]]
) {
    constexpr uint A_STRIDE = 40u;
    constexpr uint B_STRIDE = 40u;
    const uint H = params[0];
    const uint S = params[1];
    const uint m0 = tgid.y * 64u;
    const uint n0 = tgid.x * 64u;
    if (m0 >= S || n0 >= 128u) return;

    const uint sg_m = (sg >> 1u) * 32u;
    const uint sg_n = (sg & 1u) * 32u;
    const uint lane = tid & 31u;

    threadgroup half As[64u * A_STRIDE];
    threadgroup half Bs[64u * B_STRIDE];

    simdgroup_matrix<float, 8, 8> acc[4][4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint row = tid >> 1u;
    const uint col_base = (tid & 1u) * 16u;
    const uint gm = m0 + row;
    const uint gn = n0 + row;

    for (uint k0 = 0u; k0 < H; k0 += 32u) {
        threadgroup half* a_dst = As + row * A_STRIDE + col_base;
        if (gm < S) {
            const device half4* src4 = (const device half4*)(x + ulong(gm) * ulong(H) + k0 + col_base);
            #pragma unroll
            for (uint v = 0u; v < 4u; ++v) *((threadgroup half4*)(a_dst + v * 4u)) = src4[v];
        } else {
            #pragma unroll
            for (uint v = 0u; v < 4u; ++v) *((threadgroup half4*)(a_dst + v * 4u)) = half4(0.0h);
        }

        threadgroup half* b_dst = Bs + row * B_STRIDE + col_base;
        const device float4* w4 = (const device float4*)(rw_mat + ulong(gn) * ulong(H) + k0 + col_base);
        #pragma unroll
        for (uint v = 0u; v < 4u; ++v) *((threadgroup half4*)(b_dst + v * 4u)) = half4(w4[v]);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> ma[4];
            simdgroup_matrix<half, 8, 8> mb[4];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                simdgroup_load(ma[i], As + (sg_m + i * 8u) * A_STRIDE + kk, A_STRIDE, ulong2(0, 0), false);
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_load(mb[j], Bs + (sg_n + j * 8u) * B_STRIDE + kk, B_STRIDE, ulong2(0, 0), true);
            }
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* stage = (threadgroup float*)As + sg * 64u;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_store(acc[i][j], stage, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64u; idx += 32u) {
                const uint r = m0 + sg_m + i * 8u + (idx >> 3u);
                const uint c = n0 + sg_n + j * 8u + (idx & 7u);
                if (r < S) logits_out[ulong(r) * 128ul + c] = stage[idx];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void ink2_pf_moe_router_topk_plan(
    const device float* logits_in  [[buffer(0)]],
    const device float* rbias      [[buffer(1)]],
    device uint* eids_out          [[buffer(2)]],
    device float* rw_out           [[buffer(3)]],
    device int* rowmap             [[buffer(4)]],
    device int* active_meta        [[buffer(5)]],
    constant uint* params          [[buffer(6)]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    const uint S = params[0];
    const uint E = params[1];
    const uint TOPK = params[2];
    const float route_scale = as_type<float>(params[3]);
    const int tile_bm = int(params[4]);
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;

    threadgroup uint8_t s_eids[PF_MAX_L * 8];
    threadgroup atomic_int cnt[128];
    threadgroup atomic_int aoff[128];

    if (tid < 128u) {
        atomic_store_explicit(&cnt[tid], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ink2_router_topk_rows(logits_in, rbias, eids_out, rw_out, s_eids, cnt, S, TOPK, route_scale, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint P = S * TOPK;
    if (tid == 0u) {
        int o = 0;
        int na = 0;
        for (int e = 0; e < int(E); ++e) {
            atomic_store_explicit(&aoff[e], o, memory_order_relaxed);
            const int n = atomic_load_explicit(&cnt[e], memory_order_relaxed);
            for (int pos = 0; pos < n; pos += tile_bm) {
                active_meta[1 + na * 3 + 0] = e;
                active_meta[1 + na * 3 + 1] = o + pos;
                active_meta[1 + na * 3 + 2] = o + min(pos + tile_bm, n);
                na++;
            }
            o += n;
        }
        active_meta[0] = na;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (S < 64u) {
        if (tid == 0u) {
            for (uint p = 0u; p < P; ++p) {
                const uint e = s_eids[p];
                const int pos = atomic_fetch_add_explicit(&aoff[e], 1, memory_order_relaxed);
                rowmap[pos] = int(p);
            }
        }
    } else {
        for (uint p = tid; p < P; p += 256u) {
            const uint e = s_eids[p];
            const int pos = atomic_fetch_add_explicit(&aoff[e], 1, memory_order_relaxed);
            rowmap[pos] = int(p);
        }
    }
}

kernel void ink2_pf_moe_gather(
    const device bfloat16_t* x     [[buffer(0)]],
    const device int* rowmap       [[buffer(1)]],
    device half* xs                [[buffer(2)]],
    constant uint* params          [[buffer(3)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]]
) {
    const uint K = params[0];
    const uint TOPK = params[1];
    const uint p = tgid.y;
    const uint src_row = uint(rowmap[p]) / TOPK;
    const device bfloat16_t* src = x + ulong(src_row) * ulong(K);
    device half* dst = xs + ulong(p) * ulong(K);
    const uint k = tid * 8u;
    if (k + 7u < K) {
        const device vec<bfloat16_t, 4>* sp = (const device vec<bfloat16_t, 4>*)(src + k);
        device half4* dp = (device half4*)(dst + k);
        dp[0] = half4(float4(sp[0]));
        dp[1] = half4(float4(sp[1]));
    }
}

static inline void ink2_nvfp4_fill_lut(threadgroup half2* lut, uint tid, uint nt) {
    for (uint i = tid; i < 256u; i += nt) {
        const uint t = (i & 0x0Fu) | ((i & 0xF0u) << 12);
        lut[i] = as_type<half2>(((t & 0x70007u) << 9) | ((t & 0x80008u) << 12)) * 256.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline half ink2_nv_scale_16k(uint8_t b) {
    return as_type<half>(ushort((b & 127u) << 7)) * 16384.0h;
}

static inline void ink2_nv_fp4x8(uint q, half sc16k, threadgroup half* dst) {
    const ushort ql = ushort(q);
    const ushort qh = ushort(q >> 16);
    const ushort4 lo = ushort4(
        ((ql << 9) & 0x0E00u) | ((ql << 12) & 0x8000u),
        ((ql << 5) & 0x0E00u) | ((ql << 8) & 0x8000u),
        ((ql << 1) & 0x0E00u) | ((ql << 4) & 0x8000u),
        ((ql >> 3) & 0x0E00u) | (ql & 0x8000u));
    const ushort4 hi = ushort4(
        ((qh << 9) & 0x0E00u) | ((qh << 12) & 0x8000u),
        ((qh << 5) & 0x0E00u) | ((qh << 8) & 0x8000u),
        ((qh << 1) & 0x0E00u) | ((qh << 4) & 0x8000u),
        ((qh >> 3) & 0x0E00u) | (qh & 0x8000u));
    *((threadgroup half4*)dst) = as_type<half4>(lo) * sc16k;
    *((threadgroup half4*)(dst + 4)) = as_type<half4>(hi) * sc16k;
}

template <int M8, int TN, int BK, int LD, int SW>
static inline void ink2_wide_mma(
    const threadgroup half* As, const threadgroup half* Bs,
    int sm, int sn, thread simdgroup_matrix<float, 8, 8>* acc
) {
    #pragma clang loop unroll(full)
    for (int kk = 0; kk < BK / 8; ++kk) {
        simdgroup_matrix<half, 8, 8> bf[TN];
        #pragma clang loop unroll(full)
        for (int j = 0; j < TN; ++j)
            simdgroup_load(bf[j], Bs + (sn * SW + j * 8) * LD + kk * 8, LD, ulong2(0, 0), true);
        #pragma clang loop unroll(full)
        for (int i = 0; i < M8; ++i) {
            simdgroup_matrix<half, 8, 8> af;
            simdgroup_load(af, As + (sm * 32 + i * 8) * LD + kk * 8, LD);
            #pragma clang loop unroll(full)
            for (int j = 0; j < TN; ++j)
                simdgroup_multiply_accumulate(acc[i * TN + j], af, bf[j], acc[i * TN + j]);
        }
    }
}

// BM=64, BN=64, SW=32, BK=32, PAD=0 (LD=32): 8 KB TG total (4 TG/CU occupancy).
template <int BM, int BN, int SW, int BK, int K, int N>
static inline void ink2_wide_tile_contig(
    const device half* a, const device uint32_t* w, const device uint8_t* s,
    int expert, int n0, int nrows, int begin,
    threadgroup half* As, threadgroup half* Bs,
    uint tid, uint sg, thread simdgroup_matrix<float, 8, 8>* acc
) {
    constexpr int LD = BK;
    constexpr int SGN = BN / SW;
    constexpr int TN = SW / 8;
    constexpr int NT = (BM / 32) * SGN * 32;
    constexpr int BW = BK * BN / NT / 8;
    constexpr int AV = BM * BK / NT;
    const int sm = int(sg) / SGN;
    const int sn = int(sg) % SGN;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4 * TN; ++i) acc[i] = simdgroup_matrix<float, 8, 8>(0.0f);
    constexpr int K_SPLIT = NT / BN;
    const int bc = int(tid) / K_SPLIT;
    const int bk = (int(tid) % K_SPLIT) * BW * 8;
    const device uint32_t* wrow = w + (size_t(expert) * N + n0 + bc) * (K / 8) + bk / 8;
    const device uint8_t* srow = s + (size_t(expert) * N + n0 + bc) * (K / 16) + bk / 16;
    const int ar = int(tid) * AV / BK;
    const int ac = (int(tid) * AV) % BK;
    const int src = (ar < nrows) ? (begin + ar) : -1;
    const device half* ap = a + size_t(max(src, 0)) * K + ac;
    half4 av[AV / 4];
    uint q[BW];
    uint8_t sb[(BW + 1) / 2];
    if (src >= 0) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < AV / 4; ++i) av[i] = ((const device half4*)ap)[i];
    }
    if (BW == 2) {
        const uint2 q2 = *((const device uint2*)wrow);
        q[0] = q2.x; q[1] = q2.y;
    } else {
        #pragma clang loop unroll(full)
        for (int i = 0; i < BW; ++i) q[i] = wrow[i];
    }
    #pragma clang loop unroll(full)
    for (int i = 0; i < (BW + 1) / 2; ++i) sb[i] = srow[i];
    if (src < 0) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < AV / 4; ++i) *((threadgroup half4*)(As + ar * LD + ac + 4 * i)) = half4(0.0h);
    }
    const int arows = min(nrows - sm * 32, 32);
    const int n_m8 = (arows + 7) >> 3;
    for (int k0 = 0; k0 < K; k0 += BK) {
        if (k0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (src >= 0) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < AV / 4; ++i) *((threadgroup half4*)(As + ar * LD + ac + 4 * i)) = av[i];
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < BW; i += 2) {
            const half sc16k = ink2_nv_scale_16k(sb[i / 2]);
            ink2_nv_fp4x8(q[i], sc16k, Bs + bc * LD + bk + i * 8);
            if (i + 1 < BW) ink2_nv_fp4x8(q[i + 1], sc16k, Bs + bc * LD + bk + (i + 1) * 8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int kn = k0 + BK;
        if (kn < K) {
            if (src >= 0) {
                #pragma clang loop unroll(full)
                for (int i = 0; i < AV / 4; ++i) av[i] = ((const device half4*)(ap + kn))[i];
            }
            if (BW == 2) {
                const uint2 q2 = *((const device uint2*)(wrow + kn / 8));
                q[0] = q2.x; q[1] = q2.y;
            } else {
                #pragma clang loop unroll(full)
                for (int i = 0; i < BW; ++i) q[i] = wrow[kn / 8 + i];
            }
            #pragma clang loop unroll(full)
            for (int i = 0; i < (BW + 1) / 2; ++i) sb[i] = srow[kn / 16 + i];
        }
        if (arows <= 0) continue;
        if (n_m8 >= 4) ink2_wide_mma<4, TN, BK, LD, SW>(As, Bs, sm, sn, acc);
        else if (n_m8 == 3) ink2_wide_mma<3, TN, BK, LD, SW>(As, Bs, sm, sn, acc);
        else if (n_m8 == 2) ink2_wide_mma<2, TN, BK, LD, SW>(As, Bs, sm, sn, acc);
        else ink2_wide_mma<1, TN, BK, LD, SW>(As, Bs, sm, sn, acc);
    }
}

template [[host_name("ink2_ane_unpack_bf16")]]
kernel void dmlx_ane_unpack_bf16_tpl<1u>(const device half*, device bfloat*, constant uint*, uint2, uint2);

kernel void ink2_pf_zero_f32(
    device float4* buf             [[buffer(0)]],
    constant uint& count4          [[buffer(1)]],
    uint gid                       [[thread_position_in_grid]]
) {
    if (gid < count4) buf[gid] = float4(0.0f);
}

kernel void ink2_pf_f32_to_bf16(
    const device float4* src       [[buffer(0)]],
    device vec<bfloat16_t, 4>* dst [[buffer(1)]],
    constant uint& count4          [[buffer(2)]],
    uint gid                       [[thread_position_in_grid]]
) {
    if (gid < count4) {
        const float4 v = src[gid];
        dst[gid] = vec<bfloat16_t, 4>(bfloat16_t(v.x), bfloat16_t(v.y), bfloat16_t(v.z), bfloat16_t(v.w));
    }
}

static inline void ink2_wide_up_epilogue(
    const thread simdgroup_matrix<float, 8, 8>* acc,
    device half* act, int begin, int end, int n0, float gscale, float gcap, float ucap,
    uint sg, uint lane
) {
    constexpr int BN = 64, SW = 32, N = 2304;
    const float inv_gcap = 1.0f / gcap, inv_ucap = 1.0f / ucap;
    const int fm = int(dmlx_mma_fm(lane)), fn = int(dmlx_mma_fn(lane));
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        const int pos = begin + (int(sg) / (BN / SW)) * 32 + i * 8 + fm;
        if (pos >= end) continue;
        #pragma clang loop unroll(full)
        for (int j = 0; j < SW / 8; ++j) {
            const float gv = acc[i * (SW / 8) + j].thread_elements()[0] * gscale;
            const float uv = acc[i * (SW / 8) + j].thread_elements()[1] * gscale;
            const float gc = metal::fast::tanh(gv * inv_gcap) * gcap;
            const float uc = metal::fast::tanh(uv * inv_ucap) * ucap;
            const int col = n0 + (int(sg) % (BN / SW)) * SW + j * 8 + fn;
            act[size_t(pos) * (N / 2) + col / 2] = half(gc * dmlx_sigmoid(gv) * uc);
        }
    }
}

static inline void ink2_wide_down_epilogue(
    const thread simdgroup_matrix<float, 8, 8>* acc,
    const device int* rowmap, const device float* rw, device atomic<float>* out_f32,
    int begin, int end, int n0, float gscale, uint sg, uint lane
) {
    constexpr int BN = 64, SW = 32, N = 2304, TOPK = 8;
    const int fm = int(dmlx_mma_fm(lane)), fn = int(dmlx_mma_fn(lane));
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        const int pos = begin + (int(sg) / (BN / SW)) * 32 + i * 8 + fm;
        if (pos >= end) continue;
        const int pair = rowmap[pos];
        const float w_r = rw[pair] * gscale;
        device atomic<float>* y = out_f32 + size_t(pair / TOPK) * N + n0 + (int(sg) % (BN / SW)) * SW + fn;
        #pragma clang loop unroll(full)
        for (int j = 0; j < SW / 8; ++j) {
            atomic_fetch_add_explicit(y + j * 8,     acc[i * (SW / 8) + j].thread_elements()[0] * w_r, memory_order_relaxed);
            atomic_fetch_add_explicit(y + j * 8 + 1, acc[i * (SW / 8) + j].thread_elements()[1] * w_r, memory_order_relaxed);
        }
    }
}

kernel void ink2_pf_moe_nvfp4_wide_up(
    const device half* xs          [[buffer(0)]],
    const device uint32_t* w       [[buffer(1)]],
    const device uint8_t* sc       [[buffer(2)]],
    const device float* gs         [[buffer(3)]],
    const device int* active_meta  [[buffer(4)]],
    device half* act               [[buffer(5)]],
    constant uint* params          [[buffer(6)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]]
) {
    const int t = int(tgid.y);
    if (t >= active_meta[0]) return;
    const int expert = active_meta[1 + t * 3 + 0], begin = active_meta[1 + t * 3 + 1], end = active_meta[1 + t * 3 + 2];
    const int n0 = int(tgid.x) * 64;
    threadgroup half As[64 * 32], Bs[64 * 32];
    simdgroup_matrix<float, 8, 8> acc[16];
    ink2_wide_tile_contig<64, 64, 32, 32, 2304, 2304>(xs, w, sc, expert, n0, end - begin, begin, As, Bs, tid, sg, acc);
    ink2_wide_up_epilogue(acc, act, begin, end, n0, gs[expert] * (256.0f / 2688.0f), as_type<float>(params[3]), as_type<float>(params[4]), sg, lane);
}

kernel void ink2_pf_moe_nvfp4_wide_down(
    const device half* act         [[buffer(0)]],
    const device uint32_t* w       [[buffer(1)]],
    const device uint8_t* sc       [[buffer(2)]],
    const device float* gs         [[buffer(3)]],
    const device int* rowmap       [[buffer(4)]],
    const device int* active_meta  [[buffer(5)]],
    const device float* rw         [[buffer(6)]],
    device atomic<float>* out_f32  [[buffer(7)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]]
) {
    const int t = int(tgid.y);
    if (t >= active_meta[0]) return;
    const int expert = active_meta[1 + t * 3 + 0], begin = active_meta[1 + t * 3 + 1], end = active_meta[1 + t * 3 + 2];
    const int n0 = int(tgid.x) * 64;
    threadgroup half As[64 * 32], Bs[64 * 32];
    simdgroup_matrix<float, 8, 8> acc[16];
    ink2_wide_tile_contig<64, 64, 32, 32, 1152, 2304>(act, w, sc, expert, n0, end - begin, begin, As, Bs, tid, sg, acc);
    ink2_wide_down_epilogue(acc, rowmap, rw, out_f32, begin, end, n0, gs[expert] * (256.0f / 2688.0f), sg, lane);
}

static inline half ink2_mx_fp8_raw_h(uint8_t b) {
    const ushort v = b & 127u;
    const ushort u = (v << 7) | (((v + 1u) >> 7) << 14) | (ushort((b >> 7) & 1u) << 15);
    return as_type<half>(u);
}

static inline void ink2_mx_fp8x16(uint4 q4, float sc, threadgroup half* dst) {
    const half sc256 = half(sc * 256.0f);
    const uint w0 = q4.x, w1 = q4.y, w2 = q4.z, w3 = q4.w;
    *((threadgroup half4*)(dst + 0)) = half4(
        ink2_mx_fp8_raw_h(w0 & 0xFFu), ink2_mx_fp8_raw_h((w0 >> 8) & 0xFFu),
        ink2_mx_fp8_raw_h((w0 >> 16) & 0xFFu), ink2_mx_fp8_raw_h(w0 >> 24)) * sc256;
    *((threadgroup half4*)(dst + 4)) = half4(
        ink2_mx_fp8_raw_h(w1 & 0xFFu), ink2_mx_fp8_raw_h((w1 >> 8) & 0xFFu),
        ink2_mx_fp8_raw_h((w1 >> 16) & 0xFFu), ink2_mx_fp8_raw_h(w1 >> 24)) * sc256;
    *((threadgroup half4*)(dst + 8)) = half4(
        ink2_mx_fp8_raw_h(w2 & 0xFFu), ink2_mx_fp8_raw_h((w2 >> 8) & 0xFFu),
        ink2_mx_fp8_raw_h((w2 >> 16) & 0xFFu), ink2_mx_fp8_raw_h(w2 >> 24)) * sc256;
    *((threadgroup half4*)(dst + 12)) = half4(
        ink2_mx_fp8_raw_h(w3 & 0xFFu), ink2_mx_fp8_raw_h((w3 >> 8) & 0xFFu),
        ink2_mx_fp8_raw_h((w3 >> 16) & 0xFFu), ink2_mx_fp8_raw_h(w3 >> 24)) * sc256;
}

template <int BM, int BN, int SW, int BK, int K, int N>
static inline void ink2_wide_tile_mxfp8(
    const device half* a, const device uint8_t* w, const device uint8_t* s,
    int expert, int n0, int nrows, int begin,
    threadgroup half* As, threadgroup half* Bs,
    uint tid, uint sg, thread simdgroup_matrix<float, 8, 8>* acc
) {
    constexpr int LD = BK;
    constexpr int SGN = BN / SW;
    constexpr int TN = SW / 8;
    constexpr int NT = (BM / 32) * SGN * 32;
    constexpr int AV = BM * BK / NT;
    const int sm = int(sg) / SGN;
    const int sn = int(sg) % SGN;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4 * TN; ++i) acc[i] = simdgroup_matrix<float, 8, 8>(0.0f);
    constexpr int K_SPLIT = NT / BN; // 2 (each thread handles 16 FP8 bytes)
    const int bc = int(tid) / K_SPLIT;
    const int bk = (int(tid) % K_SPLIT) * 16;
    const device uint8_t* wrow = w + (size_t(expert) * N + n0 + bc) * K + bk;
    const device uint8_t* srow = s + (size_t(expert) * N + n0 + bc) * (K / 32);
    const int ar = int(tid) * AV / BK;
    const int ac = (int(tid) * AV) % BK;
    const int src = (ar < nrows) ? (begin + ar) : -1;
    const device half* ap = a + size_t(max(src, 0)) * K + ac;
    half4 av[AV / 4];
    uint4 q4;
    uint8_t sb;
    if (src >= 0) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < AV / 4; ++i) av[i] = ((const device half4*)ap)[i];
    } else {
        #pragma clang loop unroll(full)
        for (int i = 0; i < AV / 4; ++i) *((threadgroup half4*)(As + ar * LD + ac + 4 * i)) = half4(0.0h);
    }
    q4 = *((const device uint4*)wrow);
    sb = srow[0];
    const int arows = min(nrows - sm * 32, 32);
    const int n_m8 = (arows + 7) >> 3;
    for (int k0 = 0; k0 < K; k0 += BK) {
        if (k0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (src >= 0) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < AV / 4; ++i) *((threadgroup half4*)(As + ar * LD + ac + 4 * i)) = av[i];
        }
        ink2_mx_fp8x16(q4, ink2_mx_e8m0(sb), Bs + bc * LD + bk);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int kn = k0 + BK;
        if (kn < K) {
            if (src >= 0) {
                #pragma clang loop unroll(full)
                for (int i = 0; i < AV / 4; ++i) av[i] = ((const device half4*)(ap + kn))[i];
            }
            q4 = *((const device uint4*)(wrow + kn));
            sb = srow[kn >> 5];
        }
        if (arows <= 0) continue;
        if (n_m8 >= 4) ink2_wide_mma<4, TN, BK, LD, SW>(As, Bs, sm, sn, acc);
        else if (n_m8 == 3) ink2_wide_mma<3, TN, BK, LD, SW>(As, Bs, sm, sn, acc);
        else if (n_m8 == 2) ink2_wide_mma<2, TN, BK, LD, SW>(As, Bs, sm, sn, acc);
        else ink2_wide_mma<1, TN, BK, LD, SW>(As, Bs, sm, sn, acc);
    }
}

kernel void ink2_pf_moe_mxfp8_wide_up(
    const device half* xs          [[buffer(0)]],
    const device uint8_t* w        [[buffer(1)]],
    const device uint8_t* sc       [[buffer(2)]],
    const device int* active_meta  [[buffer(3)]],
    device half* act               [[buffer(4)]],
    constant uint* params          [[buffer(5)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]]
) {
    const int t = int(tgid.y);
    if (t >= active_meta[0]) return;
    const int expert = active_meta[1 + t * 3 + 0], begin = active_meta[1 + t * 3 + 1], end = active_meta[1 + t * 3 + 2];
    const int n0 = int(tgid.x) * 64;
    threadgroup half As[64 * 32], Bs[64 * 32];
    simdgroup_matrix<float, 8, 8> acc[16];
    ink2_wide_tile_mxfp8<64, 64, 32, 32, 2304, 2304>(xs, w, sc, expert, n0, end - begin, begin, As, Bs, tid, sg, acc);
    ink2_wide_up_epilogue(acc, act, begin, end, n0, 1.0f, as_type<float>(params[3]), as_type<float>(params[4]), sg, lane);
}

kernel void ink2_pf_moe_mxfp8_wide_down(
    const device half* act         [[buffer(0)]],
    const device uint8_t* w        [[buffer(1)]],
    const device uint8_t* sc       [[buffer(2)]],
    const device int* rowmap       [[buffer(3)]],
    const device int* active_meta  [[buffer(4)]],
    const device float* rw         [[buffer(5)]],
    device atomic<float>* out_f32  [[buffer(6)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]]
) {
    const int t = int(tgid.y);
    if (t >= active_meta[0]) return;
    const int expert = active_meta[1 + t * 3 + 0], begin = active_meta[1 + t * 3 + 1], end = active_meta[1 + t * 3 + 2];
    const int n0 = int(tgid.x) * 64;
    threadgroup half As[64 * 32], Bs[64 * 32];
    simdgroup_matrix<float, 8, 8> acc[16];
    ink2_wide_tile_mxfp8<64, 64, 32, 32, 1152, 2304>(act, w, sc, expert, n0, end - begin, begin, As, Bs, tid, sg, acc);
    ink2_wide_down_epilogue(acc, rowmap, rw, out_f32, begin, end, n0, 1.0f, sg, lane);
}

template <int RB, int K, int N>
static inline void ink2_nvfp4_mma_rows(
    const device half* xs,
    const device uint32_t* w,
    const device uint8_t* s,
    int expert, int row0, uint lane,
    const threadgroup half2* lut,
    thread simdgroup_matrix<float, 8, 8>* acc
) {
    constexpr int KW = K / 8;
    constexpr int KG = K / 16;
    const int fm = int(((lane / 4u) & 4u) + (lane / 2u) % 4u);
    const int fn = int(((lane / 4u) & 2u) * 2u + (lane % 2u) * 2u);
    const device uint32_t* wr = w + (ulong(expert) * ulong(N) + ulong(row0 + fm)) * ulong(KW);
    const device uint32_t* sr = (const device uint32_t*)(s + (ulong(expert) * ulong(N) + ulong(row0 + fm)) * ulong(KG));
    const uint sh = 4u * uint(fn);
    #pragma clang loop unroll(full)
    for (int b = 0; b < RB; ++b) acc[b] = simdgroup_matrix<float, 8, 8>(0.0f);
    for (int c = 0; c < K / 64; ++c) {
        uint4 q0[RB], q1[RB];
        uint sw[RB];
        #pragma clang loop unroll(full)
        for (int b = 0; b < RB; ++b) {
            q0[b] = *((const device uint4*)(wr + b * 8 * KW + c * 8));
            q1[b] = *((const device uint4*)(wr + b * 8 * KW + c * 8 + 4));
            sw[b] = sr[b * 8 * (KG / 4) + c];
        }
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) {
            simdgroup_matrix<half, 8, 8> bm;
            simdgroup_load(bm, xs + c * 64 + j * 8, K, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (int b = 0; b < RB; ++b) {
                const uint word = j < 4 ? q0[b][j] : q1[b][j - 4];
                const half sc = as_type<half>(ushort(((sw[b] >> (8 * (j / 2))) & 0x7fu) << 7));
                const half2 wv = lut[(word >> sh) & 0xFFu] * sc;
                simdgroup_matrix<half, 8, 8> am;
                am.thread_elements()[0] = wv.x;
                am.thread_elements()[1] = wv.y;
                simdgroup_multiply_accumulate(acc[b], am, bm, acc[b]);
            }
        }
    }
}

kernel void ink2_pf_moe_nvfp4_gate_up(
    const device bfloat16_t* x     [[buffer(0)]],
    const device half* xs          [[buffer(1)]],
    const device uint32_t* w       [[buffer(2)]],
    const device uint8_t* sc       [[buffer(3)]],
    const device float* gs         [[buffer(4)]],
    const device int* rowmap       [[buffer(5)]],
    const device int* active_meta  [[buffer(6)]],
    device half* act               [[buffer(7)]],
    constant uint* params          [[buffer(8)]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]]
) {
    const int num_tiles = active_meta[0];
    const int t = int(tgid.y);
    if (t >= num_tiles) return;

    const int expert = active_meta[1 + t * 3 + 0];
    const int beg = active_meta[1 + t * 3 + 1];
    const int end = active_meta[1 + t * 3 + 2];
    const int cnt = end - beg;

    constexpr int K = 2304;
    constexpr int N2 = 2304;
    constexpr int I = N2 >> 1;
    const int TOPK = int(params[2]);
    const float gcap = as_type<float>(params[3]);
    const float ucap = as_type<float>(params[4]);

    threadgroup half2 lut[256];
    if (cnt >= 5) {
        if (tgid.x >= uint(N2 / 128)) return;
        ink2_nvfp4_fill_lut(lut, sg * 32u + lane, 128u);
        const int row0 = (int(tgid.x) * 4 + int(sg)) * 32;
        simdgroup_matrix<float, 8, 8> acc[4];
        ink2_nvfp4_mma_rows<4, K, N2>(xs + ulong(beg) * ulong(K), w, sc, expert, row0, lane, lut, acc);
        const float inv = gs[expert] / 2688.0f * 16384.0f;
        const int fm = int(((lane / 4u) & 4u) + (lane / 2u) % 4u);
        const int fn = int(((lane / 4u) & 2u) * 2u + (lane % 2u) * 2u);
        #pragma clang loop unroll(full)
        for (int b = 0; b < 4; ++b) {
            const float2 mine = float2(acc[b].thread_elements()[0], acc[b].thread_elements()[1]);
            const float2 other = simd_shuffle_xor(mine, 2);
            if ((fm & 1) == 0) {
                #pragma clang loop unroll(full)
                for (int e = 0; e < 2; ++e) {
                    if (fn + e < cnt) {
                        const float gv = float(bfloat16_t(mine[e] * inv));
                        const float uv = float(bfloat16_t(other[e] * inv));
                        act[ulong(beg + fn + e) * ulong(I) + ulong((row0 + b * 8 + fm) >> 1)] = ink2_swi_softcap_h(gv, uv, gcap, ucap);
                    }
                }
            }
        }
        return;
    }

    ink2_nvfp4_fill_lut_1k(lut, sg * 32u + lane, 128u);
    const int row0 = int(tgid.x) * 16 + int(sg) * 4;
    const float inv = gs[expert] / 2688.0f;
    const device uint32_t* wr = w + (ulong(expert) * 2304ul + ulong(row0)) * (2304ul / 8ul);
    const device uint8_t* sr = sc + (ulong(expert) * 2304ul + ulong(row0)) * (2304ul / 16ul);
    int src[4];
    #pragma unroll
    for (int v = 0; v < 4; ++v) src[v] = rowmap[min(beg + v, end - 1)] / TOPK;
    if (cnt == 1) ink2_nvfp4_gu_step<1>(x, src, wr, sr, lane, lut, act, beg, 1, row0, inv, gcap, ucap);
    else if (cnt == 2) ink2_nvfp4_gu_step<2>(x, src, wr, sr, lane, lut, act, beg, 2, row0, inv, gcap, ucap);
    else if (cnt == 3) ink2_nvfp4_gu_step<3>(x, src, wr, sr, lane, lut, act, beg, 3, row0, inv, gcap, ucap);
    else ink2_nvfp4_gu_step<4>(x, src, wr, sr, lane, lut, act, beg, 4, row0, inv, gcap, ucap);
}

kernel void ink2_pf_moe_nvfp4_down(
    const device half* act         [[buffer(0)]],
    const device uint32_t* w       [[buffer(1)]],
    const device uint8_t* sc       [[buffer(2)]],
    const device float* gs         [[buffer(3)]],
    const device int* rowmap       [[buffer(4)]],
    const device int* active_meta  [[buffer(5)]],
    device bfloat16_t* pair_out    [[buffer(6)]],
    constant uint* params          [[buffer(7)]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]]
) {
    const int t = int(tgid.y);
    if (t >= active_meta[0]) return;
    const int expert = active_meta[1 + t * 3 + 0], beg = active_meta[1 + t * 3 + 1], end = active_meta[1 + t * 3 + 2];
    const int cnt = end - beg;
    constexpr int K = 1152, N = 2304;

    threadgroup half2 lut[256];
    if (cnt >= 5) {
        if (tgid.x >= uint(N / 128)) return;
        ink2_nvfp4_fill_lut(lut, sg * 32u + lane, 128u);
        const int row0 = (int(tgid.x) * 4 + int(sg)) * 32;
        simdgroup_matrix<float, 8, 8> acc[4];
        ink2_nvfp4_mma_rows<4, K, N>(act + ulong(beg) * ulong(K), w, sc, expert, row0, lane, lut, acc);
        const float inv = gs[expert] / 2688.0f * 16384.0f;
        const int fm = int(dmlx_mma_fm(lane)), fn = int(dmlx_mma_fn(lane));
        #pragma clang loop unroll(full)
        for (int e = 0; e < 2; ++e) {
            if (fn + e < cnt) {
                const int pair = rowmap[beg + fn + e];
                #pragma clang loop unroll(full)
                for (int b = 0; b < 4; ++b)
                    pair_out[ulong(pair) * ulong(N) + ulong(row0 + b * 8 + fm)] = bfloat16_t(acc[b].thread_elements()[e] * inv);
            }
        }
        return;
    }

    ink2_nvfp4_fill_lut_1k(lut, sg * 32u + lane, 128u);
    const int row0 = int(tgid.x) * 16 + int(sg) * 4;
    const float inv = gs[expert] / 2688.0f;
    const device uint32_t* wr = w + (ulong(expert) * ulong(N) + ulong(row0)) * ulong(K / 8);
    const device uint8_t* sr = sc + (ulong(expert) * ulong(N) + ulong(row0)) * ulong(K / 16);
    int src[4], dst_p[4];
    #pragma unroll
    for (int v = 0; v < 4; ++v) { const int p = min(beg + v, end - 1); src[v] = p; dst_p[v] = rowmap[p]; }
    if (cnt == 1) ink2_nvfp4_down_step<1>(act, src, dst_p, wr, sr, lane, lut, pair_out, 1, row0, inv);
    else if (cnt == 2) ink2_nvfp4_down_step<2>(act, src, dst_p, wr, sr, lane, lut, pair_out, 2, row0, inv);
    else if (cnt == 3) ink2_nvfp4_down_step<3>(act, src, dst_p, wr, sr, lane, lut, pair_out, 3, row0, inv);
    else ink2_nvfp4_down_step<4>(act, src, dst_p, wr, sr, lane, lut, pair_out, 4, row0, inv);
}

kernel void ink2_pf_commit_conv(
    device bfloat16_t* st          [[buffer(0)]],
    const device bfloat16_t* xin   [[buffer(1)]],
    constant uint* params          [[buffer(2)]],
    uint ch                        [[thread_position_in_grid]]
) {
    ink2_commit_conv_impl<false>(st, xin, nullptr, params[0], params[1], params[2], params[3], params[4], ch);
}

kernel void ink2_pf_commit_kv(
    device bfloat16_t* k_slab      [[buffer(0)]],
    device bfloat16_t* v_slab      [[buffer(1)]],
    const device bfloat16_t* tk    [[buffer(2)]],
    const device bfloat16_t* tv    [[buffer(3)]],
    constant uint* params          [[buffer(4)]],
    uint3 gid                      [[thread_position_in_grid]]
) {
    const uint HD = params[0];
    const uint S = params[1];
    const uint cap = params[2];
    const uint old_len = params[3];
    const uint d = gid.x;
    const uint h = gid.y;
    const uint i = gid.z;
    if (d >= HD || i >= S) return;
    const ulong dst_off = (ulong(h) * ulong(cap) + ulong(old_len + i)) * ulong(HD) + d;
    const ulong src_off = (ulong(h) * ulong(S) + ulong(i)) * ulong(HD) + d;
    k_slab[dst_off] = tk[src_off];
    v_slab[dst_off] = tv[src_off];
}

static inline void ink2_sdpa_single_merge_tree_store(
    float g_mc, float g_lc, float4 co, float4 qs, float rel,
    const device bfloat16_t* TK, const device bfloat16_t* TV,
    const device bfloat16_t* RJ, const device bfloat16_t* QRG,
    const device uint* tree_prm, device half* O_half,
    uint NH, uint kvh, uint h, uint r, uint L, uint DREL, uint R,
    uint anc_mask, uint depth_r, uint window, uint qrg_stride, uint gate_off, uint sink_off,
    uint is_local, uint lane
) {
    float m[1] = { float(QRG[ulong(r) * ulong(qrg_stride) + ulong(sink_off) + h]) };
    float l[1] = { 1.0f };
    float4 o[1] = { float4(0.0f) };
    if (g_lc > 0.0f) {
        const float nm = metal::max(m[0], g_mc);
        const float f0 = fast::exp(m[0] - nm), f1 = fast::exp(g_mc - nm);
        m[0] = nm; l[0] = l[0] * f0 + g_lc * f1; o[0] = o[0] * f0 + co * f1;
    }
    float4 q_arr[1] = { qs };
    float r_arr[1] = { rel };
    ink2_sdpa_tree_tail<1u>(TK, TV, RJ, tree_prm, kvh, L, 128u, DREL, R, anc_mask, depth_r, window, is_local, 0u, 1u, lane, q_arr, r_arr, m, l, o);
    ink2_sdpa_gate_store4(o[0], l[0], is_local, QRG, O_half, r, h, NH, 128u, qrg_stride, gate_off, lane);
}

// Orthogonal 128-pt Walsh-Hadamard + INT8 KV Cache Compression (DMLX_KV_Q8=1)
kernel void ink2_rel_tree_sdpa_q8(
    const device float* Q          [[buffer(0)]],
    const device float* REL        [[buffer(1)]],
    const device char* CK_Q8       [[buffer(2)]],
    const device half* CK_SC       [[buffer(3)]],
    const device char* CV_Q8       [[buffer(4)]],
    const device half* CV_SC       [[buffer(5)]],
    const device bfloat16_t* TK    [[buffer(6)]],
    const device bfloat16_t* TV    [[buffer(7)]],
    const device bfloat16_t* RJ    [[buffer(8)]],
    const device bfloat16_t* QRG   [[buffer(9)]],
    const device uint* tree_prm    [[buffer(10)]],
    device half* O_half            [[buffer(11)]],
    constant uint* params          [[buffer(12)]],
    uint3 tid3                     [[thread_position_in_threadgroup]],
    uint3 tgid                     [[threadgroup_position_in_grid]]
) {
    const uint tid = tid3.x, sg = tid >> 5u, lane = tid & 31u;
    const uint NH = params[0], NKV = params[1], DREL = params[3], R = params[4];
    const uint L = params[5], q8_cap = params[6], cache_start = params[7], offset = params[8];
    const uint window = params[9], qrg_stride = params[10], gate_off = params[11], sink_off = params[12];
    const float scale = as_type<float>(params[13]);
    const uint is_local = params[14];
    const uint h = tgid.x, r = tgid.y, kvh = h / (NH / NKV);
    const uint depth_r = tree_prm[r], anc_mask = tree_prm[MAX_L + r], pos_r = offset + depth_r;
    const uint key_from = (window > 0u && pos_r + 1u > window) ? (pos_r + 1u - window) : 0u;
    const uint comm_start = key_from < offset ? (key_from - cache_start) : 0u;
    const uint n_comm = key_from < offset ? (offset - key_from) : 0u;

    const device float* qp = Q + (ulong(h) * ulong(L) + ulong(r)) * 128ul;
    threadgroup float q_wht[128];
    q_wht[tid] = qp[tid] * scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dmlx_wht128_tg(q_wht, tid);

    const float4 qw = float4(q_wht[lane * 4u], q_wht[lane * 4u + 1u], q_wht[lane * 4u + 2u], q_wht[lane * 4u + 3u]);
    const float4 qs = float4(qp[lane * 4u], qp[lane * 4u + 1u], qp[lane * 4u + 2u], qp[lane * 4u + 3u]) * scale;
    const float rel = (lane < DREL) ? REL[(ulong(r) * ulong(NH) + ulong(h)) * ulong(DREL) + lane] : 0.0f;

    float m_c = -FLT_MAX, l_c = 0.0f;
    float4 o_c = float4(0.0f);
    const device char4* ck4 = (const device char4*)(CK_Q8 + (ulong(kvh) * ulong(q8_cap)) * 128ul);
    const device char4* cv4 = (const device char4*)(CV_Q8 + (ulong(kvh) * ulong(q8_cap)) * 128ul);
    const device half* cks = CK_SC + ulong(kvh) * ulong(q8_cap);
    const device half* cvs = CV_SC + ulong(kvh) * ulong(q8_cap);
    for (uint i = sg; i < n_comm; i += 4u) {
        const uint idx = comm_start + i, dist = pos_r - (key_from + i);
        const ulong off = ulong(idx) * 32ul + lane;
        const float b = (lane < DREL && dist < R) ? float(RJ[ulong(lane) * ulong(R) + dist]) : 0.0f;
        ink2_sdpa_online_step(qw, rel, float4(ck4[off]) * float(cks[idx]), float4(cv4[off]) * float(cvs[idx]), b, true, is_local, m_c, l_c, o_c);
    }

    threadgroup float tm[4], tl[4], comm_out[128], g_mc, g_lc;
    threadgroup float4 to[4][32];
    if (lane == 0u) { tm[sg] = m_c; tl[sg] = l_c; }
    to[sg][lane] = o_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float gm = max(max(tm[0], tm[1]), max(tm[2], tm[3]));
        const float w0 = (tl[0] > 0.0f) ? fast::exp(tm[0] - gm) : 0.0f;
        const float w1 = (tl[1] > 0.0f) ? fast::exp(tm[1] - gm) : 0.0f;
        const float w2 = (tl[2] > 0.0f) ? fast::exp(tm[2] - gm) : 0.0f;
        const float w3 = (tl[3] > 0.0f) ? fast::exp(tm[3] - gm) : 0.0f;
        const float4 go = to[0][lane] * w0 + to[1][lane] * w1 + to[2][lane] * w2 + to[3][lane] * w3;
        comm_out[lane * 4u + 0u] = go.x; comm_out[lane * 4u + 1u] = go.y;
        comm_out[lane * 4u + 2u] = go.z; comm_out[lane * 4u + 3u] = go.w;
        if (lane == 0u) { g_mc = gm; g_lc = tl[0] * w0 + tl[1] * w1 + tl[2] * w2 + tl[3] * w3; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dmlx_wht128_tg(comm_out, tid);

    if (sg == 0u) {
        const float4 co = float4(comm_out[lane * 4u], comm_out[lane * 4u + 1u], comm_out[lane * 4u + 2u], comm_out[lane * 4u + 3u]);
        ink2_sdpa_single_merge_tree_store(
            g_mc, g_lc, co, qs, rel, TK, TV, RJ, QRG, tree_prm, O_half,
            NH, kvh, h, r, L, DREL, R, anc_mask, depth_r, window, qrg_stride, gate_off, sink_off, is_local, lane);
    }
}

// Direct MLX affine8_g64 global KV attention + commit kernels (head_dim=128, group_size=64).
kernel void ink2_rel_tree_sdpa_affine8_g64(
    const device float* Q          [[buffer(0)]],
    const device float* REL        [[buffer(1)]],
    const device uchar* CK_U8      [[buffer(2)]],
    const device bfloat16_t* CK_SC [[buffer(3)]],
    const device bfloat16_t* CK_BI [[buffer(4)]],
    const device uchar* CV_U8      [[buffer(5)]],
    const device bfloat16_t* CV_SC [[buffer(6)]],
    const device bfloat16_t* CV_BI [[buffer(7)]],
    const device bfloat16_t* TK    [[buffer(8)]],
    const device bfloat16_t* TV    [[buffer(9)]],
    const device bfloat16_t* RJ    [[buffer(10)]],
    const device bfloat16_t* QRG   [[buffer(11)]],
    const device uint* tree_prm    [[buffer(12)]],
    device half* O_half            [[buffer(13)]],
    constant uint* params          [[buffer(14)]],
    uint3 tid3                     [[thread_position_in_threadgroup]],
    uint3 tgid                     [[threadgroup_position_in_grid]]
) {
    const uint tid = tid3.x, sg = tid >> 5u, lane = tid & 31u, grp = lane >> 4u;
    const uint NH = params[0], NKV = params[1], DREL = params[3], R = params[4];
    const uint L = params[5], cap = params[6], cache_start = params[7], offset = params[8];
    const uint window = params[9], qrg_stride = params[10], gate_off = params[11], sink_off = params[12];
    const float scale = as_type<float>(params[13]);
    const uint is_local = params[14];
    const uint h = tgid.x, r = tgid.y, kvh = h / (NH / NKV);
    const uint depth_r = tree_prm[r], anc_mask = tree_prm[MAX_L + r], pos_r = offset + depth_r;
    const uint key_from = (window > 0u && pos_r + 1u > window) ? (pos_r + 1u - window) : 0u;
    const uint comm_start = key_from < offset ? (key_from - cache_start) : 0u;
    const uint n_comm = key_from < offset ? (offset - key_from) : 0u;

    const device float* qp = Q + (ulong(h) * ulong(L) + ulong(r)) * 128ul;
    const float4 qs = float4(qp[lane * 4u], qp[lane * 4u + 1u], qp[lane * 4u + 2u], qp[lane * 4u + 3u]) * scale;
    const float rel = (lane < DREL) ? REL[(ulong(r) * ulong(NH) + ulong(h)) * ulong(DREL) + lane] : 0.0f;

    float m_c = -FLT_MAX, l_c = 0.0f;
    float4 o_c = float4(0.0f);
    const device uchar4* ck4 = (const device uchar4*)(CK_U8 + (ulong(kvh) * ulong(cap)) * 128ul);
    const device uchar4* cv4 = (const device uchar4*)(CV_U8 + (ulong(kvh) * ulong(cap)) * 128ul);
    const device bfloat16_t* cks = CK_SC + (ulong(kvh) * ulong(cap)) * 2ul;
    const device bfloat16_t* ckb = CK_BI + (ulong(kvh) * ulong(cap)) * 2ul;
    const device bfloat16_t* cvs = CV_SC + (ulong(kvh) * ulong(cap)) * 2ul;
    const device bfloat16_t* cvb = CV_BI + (ulong(kvh) * ulong(cap)) * 2ul;
    for (uint i = sg; i < n_comm; i += 4u) {
        const uint idx = comm_start + i, dist = pos_r - (key_from + i);
        const ulong off = ulong(idx) * 32ul + lane, sbo = ulong(idx) * 2ul + grp;
        const float b = (lane < DREL && dist < R) ? float(RJ[ulong(lane) * ulong(R) + dist]) : 0.0f;
        ink2_sdpa_online_step(qs, rel, float4(ck4[off]) * float(cks[sbo]) + float(ckb[sbo]),
                              float4(cv4[off]) * float(cvs[sbo]) + float(cvb[sbo]), b, true, is_local, m_c, l_c, o_c);
    }

    threadgroup float tm[4], tl[4];
    threadgroup float4 to[4][32];
    if (lane == 0u) { tm[sg] = m_c; tl[sg] = l_c; }
    to[sg][lane] = o_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float gm = max(max(tm[0], tm[1]), max(tm[2], tm[3]));
        const float w0 = (tl[0] > 0.0f) ? fast::exp(tm[0] - gm) : 0.0f;
        const float w1 = (tl[1] > 0.0f) ? fast::exp(tm[1] - gm) : 0.0f;
        const float w2 = (tl[2] > 0.0f) ? fast::exp(tm[2] - gm) : 0.0f;
        const float w3 = (tl[3] > 0.0f) ? fast::exp(tm[3] - gm) : 0.0f;
        const float gl = tl[0] * w0 + tl[1] * w1 + tl[2] * w2 + tl[3] * w3;
        const float4 go = to[0][lane] * w0 + to[1][lane] * w1 + to[2][lane] * w2 + to[3][lane] * w3;
        ink2_sdpa_single_merge_tree_store(
            gm, gl, go, qs, rel, TK, TV, RJ, QRG, tree_prm, O_half,
            NH, kvh, h, r, L, DREL, R, anc_mask, depth_r, window, qrg_stride, gate_off, sink_off, is_local, lane);
    }
}

kernel void ink2_rel_tree_sdpa_affine8_g64_coop_split(
    const device float* Q          [[buffer(0)]],
    const device float* REL        [[buffer(1)]],
    const device uchar* CK_U8      [[buffer(2)]],
    const device bfloat16_t* CK_SC [[buffer(3)]],
    const device bfloat16_t* CK_BI [[buffer(4)]],
    const device uchar* CV_U8      [[buffer(5)]],
    const device bfloat16_t* CV_SC [[buffer(6)]],
    const device bfloat16_t* CV_BI [[buffer(7)]],
    const device bfloat16_t* TK    [[buffer(8)]],
    const device bfloat16_t* TV    [[buffer(9)]],
    const device bfloat16_t* RJ    [[buffer(10)]],
    const device bfloat16_t* QRG   [[buffer(11)]],
    const device uint* tree_prm    [[buffer(12)]],
    device float* part_m           [[buffer(13)]],
    device float* part_l           [[buffer(14)]],
    device float* part_o           [[buffer(15)]],
    constant uint* params          [[buffer(16)]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint3 tgid                     [[threadgroup_position_in_grid]]
) {
    threadgroup float4 K_sm[8u * 32u];
    threadgroup float4 V_sm[8u * 32u];
    ink2_rel_tree_sdpa_coop_split_impl<true>(
        Q, REL, nullptr, nullptr, CK_U8, CK_SC, CK_BI, CV_U8, CV_SC, CV_BI,
        TK, TV, RJ, QRG, tree_prm, part_m, part_l, part_o, params, nullptr, nullptr, K_sm, V_sm, sg, lane, tgid);
}

static inline void ink2_quant_affine8_g64_row(
    device uchar* k_slab, device bfloat16_t* k_scales, device bfloat16_t* k_biases,
    device uchar* v_slab, device bfloat16_t* v_scales, device bfloat16_t* v_biases,
    const device bfloat16_t* tk, const device bfloat16_t* tv,
    uint HD, uint src_stride, uint cap, uint h, uint grp, uint src_row, uint dst_row,
    uint tid, threadgroup float* smin_k, threadgroup float* smax_k,
    threadgroup float* smin_v, threadgroup float* smax_v
) {
    const uint d = grp * 64u + tid, sg = tid >> 5u, lane = tid & 31u;
    const ulong src_off = (ulong(h) * ulong(src_stride) + ulong(src_row)) * ulong(HD) + d;
    const float kv = float(tk[src_off]), vv = float(tv[src_off]);
    const float lkmin = simd_min(kv), lkmax = simd_max(kv);
    const float lvmin = simd_min(vv), lvmax = simd_max(vv);
    if (lane == 0u) { smin_k[sg] = lkmin; smax_k[sg] = lkmax; smin_v[sg] = lvmin; smax_v[sg] = lvmax; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float kmin = metal::min(smin_k[0], smin_k[1]), kmax = metal::max(smax_k[0], smax_k[1]);
    const float vmin = metal::min(smin_v[0], smin_v[1]), vmax = metal::max(smax_v[0], smax_v[1]);
    const float ksc = (kmax > kmin) ? ((kmax - kmin) / 255.0f) : 0.0f;
    const float vsc = (vmax > vmin) ? ((vmax - vmin) / 255.0f) : 0.0f;
    const ulong dst_off = (ulong(h) * ulong(cap) + ulong(dst_row)) * ulong(HD) + d;
    k_slab[dst_off] = uchar(clamp(int(rint((kv - kmin) * ((ksc > 0.0f) ? (1.0f / ksc) : 0.0f))), 0, 255));
    v_slab[dst_off] = uchar(clamp(int(rint((vv - vmin) * ((vsc > 0.0f) ? (1.0f / vsc) : 0.0f))), 0, 255));
    if (tid == 0u) {
        const ulong sbo = (ulong(h) * ulong(cap) + ulong(dst_row)) * 2ul + grp;
        k_scales[sbo] = bfloat16_t(ksc); k_biases[sbo] = bfloat16_t(kmin);
        v_scales[sbo] = bfloat16_t(vsc); v_biases[sbo] = bfloat16_t(vmin);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void ink2_commit_kv_affine8_g64(
    device uchar* k_slab           [[buffer(0)]],
    device bfloat16_t* k_scales    [[buffer(1)]],
    device bfloat16_t* k_biases    [[buffer(2)]],
    device uchar* v_slab           [[buffer(3)]],
    device bfloat16_t* v_scales    [[buffer(4)]],
    device bfloat16_t* v_biases    [[buffer(5)]],
    const device bfloat16_t* tk    [[buffer(6)]],
    const device bfloat16_t* tv    [[buffer(7)]],
    const device int* path         [[buffer(8)]],
    constant uint* params          [[buffer(9)]], // [HD, L, cap, old_len, plen]
    uint tid                       [[thread_index_in_threadgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]]
) {
    threadgroup float smin_k[2], smax_k[2], smin_v[2], smax_v[2];
    for (uint i = 0u; i < params[4]; ++i) {
        ink2_quant_affine8_g64_row(k_slab, k_scales, k_biases, v_slab, v_scales, v_biases, tk, tv,
            params[0], params[1], params[2], tgid.y, tgid.x, uint(path[i]), params[3] + i, tid, smin_k, smax_k, smin_v, smax_v);
    }
}

kernel void ink2_pf_commit_kv_affine8_g64(
    device uchar* k_slab           [[buffer(0)]],
    device bfloat16_t* k_scales    [[buffer(1)]],
    device bfloat16_t* k_biases    [[buffer(2)]],
    device uchar* v_slab           [[buffer(3)]],
    device bfloat16_t* v_scales    [[buffer(4)]],
    device bfloat16_t* v_biases    [[buffer(5)]],
    const device bfloat16_t* tk    [[buffer(6)]],
    const device bfloat16_t* tv    [[buffer(7)]],
    constant uint* params          [[buffer(8)]], // [HD, S, cap, old_len]
    uint tid                       [[thread_index_in_threadgroup]],
    uint3 tgid                     [[threadgroup_position_in_grid]]
) {
    threadgroup float smin_k[2], smax_k[2], smin_v[2], smax_v[2];
    ink2_quant_affine8_g64_row(k_slab, k_scales, k_biases, v_slab, v_scales, v_biases, tk, tv,
        params[0], params[1], params[2], tgid.y, tgid.x, tgid.z, params[3] + tgid.z, tid, smin_k, smax_k, smin_v, smax_v);
}

// Single-CB GPU-chained greedy accept + conv/KV commit
kernel void ink2_tree_accept_gpu(
    const device int* argmax_ids   [[buffer(0)]],
    const device uint* verify_ids  [[buffer(1)]],
    const device int* parents      [[buffer(2)]],
    device int* acc_path           [[buffer(3)]],
    device uint* acc_meta          [[buffer(4)]],
    constant uint* params          [[buffer(5)]],
    uint tid                       [[thread_position_in_grid]])
{
    dmlx_tree_accept_gpu_impl<false>(argmax_ids, verify_ids, parents, acc_path, nullptr, acc_meta, params[0], params[1], tid);
}

kernel void ink2_commit_conv_gpu(
    device bfloat16_t* st          [[buffer(0)]],
    const device bfloat16_t* xin   [[buffer(1)]],
    const device int* path         [[buffer(2)]],
    constant uint& C               [[buffer(3)]],
    const device uint* acc_meta    [[buffer(4)]],
    uint ch                        [[thread_position_in_grid]])
{
    ink2_commit_conv_impl<true>(st, xin, path, C, acc_meta[0], 1u, 0u, C, ch);
}

kernel void ink2_commit_kv_gpu(
    device bfloat16_t* k_slab      [[buffer(0)]],
    device bfloat16_t* v_slab      [[buffer(1)]],
    const device bfloat16_t* tk    [[buffer(2)]],
    const device bfloat16_t* tv    [[buffer(3)]],
    const device int* path         [[buffer(4)]],
    constant uint* params          [[buffer(5)]],
    const device uint* acc_meta    [[buffer(6)]],
    uint2 gid                      [[thread_position_in_grid]])
{
    ink2_commit_kv_impl(k_slab, v_slab, tk, tv, path, params[0], params[1], params[2], params[3], acc_meta[0], gid);
}

kernel void ink2_commit_kv_affine8_g64_gpu(
    device uchar* k_slab           [[buffer(0)]],
    device bfloat16_t* k_scales    [[buffer(1)]],
    device bfloat16_t* k_biases    [[buffer(2)]],
    device uchar* v_slab           [[buffer(3)]],
    device bfloat16_t* v_scales    [[buffer(4)]],
    device bfloat16_t* v_biases    [[buffer(5)]],
    const device bfloat16_t* tk    [[buffer(6)]],
    const device bfloat16_t* tv    [[buffer(7)]],
    const device int* path         [[buffer(8)]],
    constant uint* params          [[buffer(9)]],
    const device uint* acc_meta    [[buffer(10)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint2 tgid                     [[threadgroup_position_in_grid]])
{
    threadgroup float smin_k[2], smax_k[2], smin_v[2], smax_v[2];
    const uint plen = acc_meta[0];
    for (uint i = 0u; i < plen; ++i) {
        ink2_quant_affine8_g64_row(k_slab, k_scales, k_biases, v_slab, v_scales, v_biases, tk, tv,
            params[0], params[1], params[2], tgid.y, tgid.x, uint(path[i]), params[3] + i, tid, smin_k, smax_k, smin_v, smax_v);
    }
}
