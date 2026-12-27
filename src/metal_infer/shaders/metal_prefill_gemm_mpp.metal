#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

struct DmlxQmmParams {
    uint M, N, K, out_is_f32, y_stride, w_row_off, y_col_off, w_k_stride;
};

struct DmlxSplitKParams {
    uint M, N, K, split_k, out_is_f32, y_stride, w_row_off, y_col_off, w_k_stride, _pad;
};

struct DmlxSwiGluParamsMpp {
    uint M, N, K, out_is_f16;
};

struct DmlxGatherQmmParamsMpp {
    uint num_tiles, N, K, out_is_f32;
};

struct DmlxGatherGatedParamsMpp {
    uint num_tiles, N, K, act_kind, out_is_f16, is_stacked_gu, _pad0, _pad1;
};

struct DmlxGatherIndParamsMpp {
    uint N, K, act_kind, out_is_f16, is_stacked_gu, src_shift, pair_is_u16, out_is_f32;
};

struct DmlxExpertTileMpp {
    uint expert_id, row_start, row_count, _pad;
};

static inline float dmlx_mpp_gelu_tanh(float x) {
    const float c = clamp(0.7978845608028654f * (x + 0.044715f * x * x * x), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + tanh(c));
}

static inline float dmlx_mpp_gated_act(float gv, float uv, bool is_geglu) {
    return (is_geglu ? dmlx_mpp_gelu_tanh(gv) : (gv / (1.0f + exp(-gv)))) * uv;
}

static inline void dmlx_mpp_dequant_q4_8_half(uint w, half2 sc2, half2 bi2, threadgroup half4 *dst) {
    const uint p0 = (w & 0x000Fu) | ((w << 12) & 0x000F0000u) | 0x64006400u;
    const uint w1 = w >> 8;
    const uint p1 = (w1 & 0x000Fu) | ((w1 << 12) & 0x000F0000u) | 0x64006400u;
    const uint w2 = w >> 16;
    const uint p2 = (w2 & 0x000Fu) | ((w2 << 12) & 0x000F0000u) | 0x64006400u;
    const uint w3 = w >> 24;
    const uint p3 = (w3 & 0x000Fu) | ((w3 << 12) & 0x000F0000u) | 0x64006400u;
    dst[0] = half4(fma(as_type<half2>(p0) - half2(1024.0h), sc2, bi2), fma(as_type<half2>(p1) - half2(1024.0h), sc2, bi2));
    dst[1] = half4(fma(as_type<half2>(p2) - half2(1024.0h), sc2, bi2), fma(as_type<half2>(p3) - half2(1024.0h), sc2, bi2));
}

static inline void dmlx_mpp_dequant_q4_32_half(const uint4 wv, half sc, half bi, threadgroup half4 *dst) {
    const half2 sc2 = half2(sc), bi2 = half2(bi);
    #pragma unroll
    for (int i = 0; i < 4; ++i) dmlx_mpp_dequant_q4_8_half(wv[i], sc2, bi2, dst + 2 * i);
}

static inline void dmlx_mpp_dequant_q4_16_half(const uint2 wv, half sc, half bi, threadgroup half4 *dst) {
    const half2 sc2 = half2(sc), bi2 = half2(bi);
    dmlx_mpp_dequant_q4_8_half(wv.x, sc2, bi2, dst);
    dmlx_mpp_dequant_q4_8_half(wv.y, sc2, bi2, dst + 2);
}

static inline void dmlx_mpp_dequant_q4_16_bf16(const uint2 wv, float sc, float bi, threadgroup bfloat4 *dst) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint w = (i == 0) ? wv.x : wv.y;
        dst[2 * i + 0] = bfloat4(
            bfloat(fma(float(w & 0xFu), sc, bi)), bfloat(fma(float((w >> 4) & 0xFu), sc, bi)),
            bfloat(fma(float((w >> 8) & 0xFu), sc, bi)), bfloat(fma(float((w >> 12) & 0xFu), sc, bi)));
        dst[2 * i + 1] = bfloat4(
            bfloat(fma(float((w >> 16) & 0xFu), sc, bi)), bfloat(fma(float((w >> 20) & 0xFu), sc, bi)),
            bfloat(fma(float((w >> 24) & 0xFu), sc, bi)), bfloat(fma(float((w >> 28) & 0xFu), sc, bi)));
    }
}

static inline void dmlx_mpp_zero_half4_8(threadgroup half4 *dst) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = half4(0.0h);
}

static inline void dmlx_mpp_stage_bf16_32_to_half(
    const device bfloat *x_row, bool a_ok, threadgroup half4 *ad
) {
    if (a_ok) {
        const device bfloat4 *xs = (const device bfloat4 *)x_row;
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            const bfloat4 tv = xs[v];
            ad[v] = half4(half(tv[0]), half(tv[1]), half(tv[2]), half(tv[3]));
        }
    } else {
        dmlx_mpp_zero_half4_8(ad);
    }
}

template <typename CoopT>
static inline void dmlx_mpp_store_qmm(
    thread CoopT &acc, device void *Y_raw,
    uint m0, uint n0, uint M, uint N, uint y_stride, uint y_col_off, bool out_f32
) {
    if (out_f32) {
        device float *Yf = (device float *)Y_raw;
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const uint rm = m0 + uint(idx[1]), cn = n0 + uint(idx[0]);
            if (rm < M && cn < N) Yf[(size_t)rm * y_stride + (y_col_off + cn)] = acc[i];
        }
    } else {
        device bfloat *Yb = (device bfloat *)Y_raw;
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const uint rm = m0 + uint(idx[1]), cn = n0 + uint(idx[0]);
            if (rm < M && cn < N) Yb[(size_t)rm * y_stride + (y_col_off + cn)] = bfloat(acc[i]);
        }
    }
}

template <typename OutT>
static inline void dmlx_prefill_gemm_bf16_mpp_impl(
    device bfloat *X, device bfloat *W, device OutT *Y, constant DmlxQmmParams &p, uint2 tgid
) {
    const int m0 = int(tgid.y) * 32, n0 = int(tgid.x) * 32;
    if (m0 >= int(p.M) || n0 >= int(p.N)) return;

    using Shape = dextents<int, 2>;
    tensor<device bfloat, Shape, tensor_inline> tX(X, Shape(int(p.K), int(p.M)), array<int, 2>{1, int(p.K)});
    tensor<device bfloat, Shape, tensor_inline> tW(W, Shape(int(p.K), int(p.N)), array<int, 2>{1, int(p.K)});
    tensor<device OutT,   Shape, tensor_inline> tY(Y, Shape(int(p.N), int(p.M)), array<int, 2>{1, int(p.N)});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(32, 32, int(dynamic_extent), false, true, false);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto lhs = tX.slice(0, m0);
    auto rhs = tW.slice(0, n0);
    auto out = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(lhs)>, remove_addrspace_t<decltype(rhs)>, float>();
    op.run(lhs, rhs, out);
    if constexpr (is_same_v<OutT, float>) {
        auto dst = tY.slice(n0, m0);
        out.store(dst);
    } else {
        #pragma unroll
        for (ushort i = 0; i < out.get_capacity(); ++i) {
            if (!out.is_valid_element(i)) continue;
            auto idx = out.get_multidimensional_index(i);
            const int rm = m0 + idx[1], cn = n0 + idx[0];
            if (rm < int(p.M) && cn < int(p.N)) Y[(size_t)rm * p.N + cn] = OutT(out[i]);
        }
    }
}

kernel void dmlx_prefill_gemm_bf16_mpp_f32(
    device bfloat *X [[buffer(0)]], device bfloat *W [[buffer(1)]], device float *Y [[buffer(2)]],
    constant DmlxQmmParams &p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]
) { dmlx_prefill_gemm_bf16_mpp_impl<float>(X, W, Y, p, tgid); }

kernel void dmlx_prefill_gemm_bf16_mpp_bf16(
    device bfloat *X [[buffer(0)]], device bfloat *W [[buffer(1)]], device bfloat *Y [[buffer(2)]],
    constant DmlxQmmParams &p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]
) { dmlx_prefill_gemm_bf16_mpp_impl<bfloat>(X, W, Y, p, tgid); }

// Shared SG1 (zero threadgroup_barrier) BK=32 double-buffered Q4_G64 K-loop.
template <typename InT, int BM, bool FULL_M, typename OpT, typename TbT, typename AccT>
static inline void dmlx_mpp_sg1_kloop(
    device InT *X, uint M, uint m0, uint K, uint n_steps, bool n_ok,
    device const uint *wr_base, device const bfloat *sc_base, device const bfloat *bi_base,
    threadgroup half4 *bd0, threadgroup half4 *bd1,
    thread OpT &op, thread TbT &tB0, thread TbT &tB1, thread AccT &acc
) {
    constexpr int BK = 32;
    using Shape = dextents<int, 2>;
    tensor<device InT, Shape, tensor_inline> tX(X, Shape(int(K), int(M)), array<int, 2>{1, int(K)});
    auto tA = tensor(X + (size_t)m0 * K, dextents<int, 2>{int(K), BM}, array<int, 2>{1, int(K)});

    uint4 wv_cur = uint4(0u);
    half sc_cur = half(0.0h), bi_cur = half(0.0h);
    uint cur_g = 0u;
    if (n_ok) {
        wv_cur = *((device const uint4 *)wr_base);
        sc_cur = half(sc_base[0]);
        bi_cur = half(bi_base[0]);
    }
    for (uint step = 0u; step < n_steps; ++step) {
        threadgroup half4 *bd_cur = (step & 1u) ? bd1 : bd0;
        if (n_ok) dmlx_mpp_dequant_q4_32_half(wv_cur, sc_cur, bi_cur, bd_cur);
        else dmlx_mpp_zero_half4_8(bd_cur);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint nxt = step + 1u;
        if (nxt < n_steps && n_ok) {
            const uint gn = nxt >> 1u;
            wv_cur = *((device const uint4 *)(wr_base + gn * 8u + (nxt & 1u) * 4u));
            if (gn != cur_g) { sc_cur = half(sc_base[gn]); bi_cur = half(bi_base[gn]); cur_g = gn; }
        }
        if constexpr (FULL_M) {
            auto sa = tA.template slice<BK, BM>(int(step * BK), 0);
            if (step & 1u) op.run(sa, tB1, acc); else op.run(sa, tB0, acc);
        } else {
            auto sa = tX.slice(int(step * BK), int(m0));
            if (step & 1u) op.run(sa, tB1, acc); else op.run(sa, tB0, acc);
        }
    }
}

template <typename InT, int BM>
static inline void dmlx_prefill_gemm_q4_g64_sg1_mpp_impl(
    device InT *X, device const uint *W_q, device const bfloat *scales, device const bfloat *biases,
    device void *Y, constant DmlxQmmParams &p, threadgroup half *Bs_raw, uint2 tgid, uint tid
) {
    constexpr int BN_TG = 64, BN_SG = 32, BK = 32;
    const uint sg = tid >> 5u, lane = tid & 31u;
    const uint m0 = tgid.y * (uint)BM, n_local = tgid.x * BN_TG + sg * BN_SG, K = p.K;
    if (m0 >= p.M || n_local >= p.N) return;

    const uint w_k = p.w_k_stride ? p.w_k_stride : K;
    const uint G = w_k >> 6u, KW = w_k >> 3u, n_steps = K >> 5u;
    const bool full_m = (m0 + (uint)BM <= p.M) || ((p.out_is_f32 & 2u) != 0u);

    threadgroup half *b0_ptr = Bs_raw + (sg * 2u + 0u) * (BN_SG * BK);
    threadgroup half *b1_ptr = Bs_raw + (sg * 2u + 1u) * (BN_SG * BK);
    using Shape = dextents<int, 2>;
    tensor<threadgroup half, Shape, tensor_inline> bt0(b0_ptr, Shape(BK, BN_SG), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> bt1(b1_ptr, Shape(BK, BN_SG), array<int, 2>{1, BK});
    auto tB0 = bt0.template slice<BK, BN_SG>(0, 0);
    auto tB1 = bt1.template slice<BK, BN_SG>(0, 0);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN_SG, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<1>> op;
    auto tA_init = tensor(X + (size_t)m0 * K, dextents<int, 2>{int(K), BM}, array<int, 2>{1, int(K)});
    auto a0 = tA_init.template slice<BK, BM>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(tB0)>, float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint n_col = n_local + lane;
    const bool n_ok = n_col < p.N;
    const uint n_row = p.w_row_off + n_col;
    device const uint *wr_base = W_q + (size_t)n_row * KW;
    device const bfloat *sc_base = scales + (size_t)n_row * G;
    device const bfloat *bi_base = biases + (size_t)n_row * G;
    threadgroup half4 *bd0 = (threadgroup half4 *)(b0_ptr + lane * BK);
    threadgroup half4 *bd1 = (threadgroup half4 *)(b1_ptr + lane * BK);

    if (full_m) dmlx_mpp_sg1_kloop<InT, BM, true>(X, p.M, m0, K, n_steps, n_ok, wr_base, sc_base, bi_base, bd0, bd1, op, tB0, tB1, acc);
    else        dmlx_mpp_sg1_kloop<InT, BM, false>(X, p.M, m0, K, n_steps, n_ok, wr_base, sc_base, bi_base, bd0, bd1, op, tB0, tB1, acc);

    dmlx_mpp_store_qmm(acc, Y, m0, n_local, p.M, p.N, p.y_stride ? p.y_stride : p.N, p.y_col_off, (p.out_is_f32 & 1u) != 0u);
}

#define DMLX_DEFINE_Q4_SG1_MPP(SUFFIX, INTYPE, BM) \
kernel void dmlx_prefill_gemm_q4_g64_##SUFFIX##_m##BM( \
    device INTYPE *X [[buffer(0)]], device const uint *W_q [[buffer(1)]], \
    device const bfloat *scales [[buffer(2)]], device const bfloat *biases [[buffer(3)]], \
    device void *Y [[buffer(4)]], constant DmlxQmmParams &p [[buffer(5)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]] \
) { \
    threadgroup half Bs[4 * 32 * 32]; \
    dmlx_prefill_gemm_q4_g64_sg1_mpp_impl<INTYPE, BM>(X, W_q, scales, biases, Y, p, Bs, tgid, tid); \
}

DMLX_DEFINE_Q4_SG1_MPP(f16_mpp, half, 16)
DMLX_DEFINE_Q4_SG1_MPP(f16_mpp, half, 32)
DMLX_DEFINE_Q4_SG1_MPP(f16_mpp, half, 48)
DMLX_DEFINE_Q4_SG1_MPP(bf16_mpp, bfloat, 16)
DMLX_DEFINE_Q4_SG1_MPP(bf16_mpp, bfloat, 32)
DMLX_DEFINE_Q4_SG1_MPP(bf16_mpp, bfloat, 48)
#undef DMLX_DEFINE_Q4_SG1_MPP

// Fused Qwen4 Hyper-Connection up_proj + sigmoid gate + 4-stream mix (zero threadgroup_barrier).
kernel void dmlx_prefill_hc_up_mix_q4_g64_mpp(
    device bfloat *X [[buffer(0)]], device const uint *W_q [[buffer(1)]],
    device const bfloat *scales [[buffer(2)]], device const bfloat *biases [[buffer(3)]],
    device const bfloat *normed [[buffer(4)]], device bfloat *Y [[buffer(5)]],
    constant DmlxQmmParams &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 32, BN_SG = 32, BK = 32;
    const uint sg = tid >> 5u, lane = tid & 31u, hidden = p.N >> 2u;
    const uint m0 = tgid.y * BM, col0 = (tgid.x * 2u + sg) * 8u, K = p.K;
    if (m0 >= p.M || col0 >= hidden) return;

    const uint G = K >> 6u, KW = K >> 3u, n_steps = K >> 5u;
    const bool full_m = (m0 + BM <= p.M) || ((p.out_is_f32 & 2u) != 0u);

    threadgroup half Bs_raw[4 * BN_SG * BK];
    threadgroup half *b0_ptr = Bs_raw + (sg * 2u + 0u) * (BN_SG * BK);
    threadgroup half *b1_ptr = Bs_raw + (sg * 2u + 1u) * (BN_SG * BK);
    using Shape = dextents<int, 2>;
    tensor<threadgroup half, Shape, tensor_inline> bt0(b0_ptr, Shape(BK, BN_SG), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> bt1(b1_ptr, Shape(BK, BN_SG), array<int, 2>{1, BK});
    auto tB0 = bt0.template slice<BK, BN_SG>(0, 0);
    auto tB1 = bt1.template slice<BK, BN_SG>(0, 0);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN_SG, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<1>> op;
    auto tA_init = tensor(X + (size_t)m0 * K, dextents<int, 2>{int(K), BM}, array<int, 2>{1, int(K)});
    auto a0 = tA_init.template slice<BK, BM>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(tB0)>, float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint lc = lane & 7u, n_row = (lane >> 3u) * hidden + col0 + lc;
    const bool n_ok = (col0 + lc) < hidden;
    device const uint *wr_base = W_q + (size_t)n_row * KW;
    device const bfloat *sc_base = scales + (size_t)n_row * G;
    device const bfloat *bi_base = biases + (size_t)n_row * G;
    threadgroup half4 *bd0 = (threadgroup half4 *)(b0_ptr + lane * BK);
    threadgroup half4 *bd1 = (threadgroup half4 *)(b1_ptr + lane * BK);

    if (full_m) dmlx_mpp_sg1_kloop<bfloat, BM, true>(X, p.M, m0, K, n_steps, n_ok, wr_base, sc_base, bi_base, bd0, bd1, op, tB0, tB1, acc);
    else        dmlx_mpp_sg1_kloop<bfloat, BM, false>(X, p.M, m0, K, n_steps, n_ok, wr_base, sc_base, bi_base, bd0, bd1, op, tB0, tB1, acc);

    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup bfloat *gates = (threadgroup bfloat *)b0_ptr;
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        gates[uint(idx[1]) * 32u + uint(idx[0])] = bfloat(acc[i]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint total_items = min((uint)BM, p.M - m0) * 8u;
    for (uint i = lane; i < total_items; i += 32u) {
        const uint r = i >> 3u, c = i & 7u, rm = m0 + r, d = col0 + c;
        if (d < hidden) {
            float sum = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                const float g_val = float(gates[r * 32u + s * 8u + c]);
                const bfloat sig = bfloat(1.0f / (1.0f + exp(-g_val)));
                sum += float(bfloat(float(sig) * float(normed[(size_t)(rm * 4u + s) * hidden + d])));
            }
            Y[(size_t)rm * hidden + d] = bfloat(sum * 0.25f);
        }
    }
}

// Unified 2-SG weight-shared Metal 4 MPP Q4_G64 GEMM (BN=32, BK=32, BM in {48, 64}, BF16 or FP16 stage).
template <typename InT, typename StageT, int BM, bool ALLOW_F32_OUT>
static inline void dmlx_prefill_gemm_q4_g64_sg2_mpp_impl(
    device InT *X, device const uint *W_q, device const bfloat *scales, device const bfloat *biases,
    device void *Y_raw, constant DmlxQmmParams &p, threadgroup StageT *Bs, uint2 tgid, uint tid
) {
    constexpr int BN = 32, BK = 32;
    const uint m0 = tgid.y * (uint)BM, n0 = tgid.x * (uint)BN;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint K = p.K, w_k = p.w_k_stride ? p.w_k_stride : K;
    const uint G = w_k >> 6u, KW = w_k >> 3u, n_steps = K >> 5u;
    using Shape = dextents<int, 2>;
    tensor<threadgroup StageT, Shape, tensor_inline> bt0(Bs, Shape(BK, BN), array<int, 2>{1, BK});
    tensor<threadgroup StageT, Shape, tensor_inline> bt1(Bs + BN * BK, Shape(BK, BN), array<int, 2>{1, BK});
    auto tB0 = bt0.template slice<BK, BN>(0, 0);
    auto tB1 = bt1.template slice<BK, BN>(0, 0);
    auto tA = tensor(X + (size_t)m0 * K, dextents<int, 2>{int(K), BM}, array<int, 2>{1, int(K)});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<2>> op;
    auto a0 = tA.template slice<BK, BM>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(tB0)>, float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint wr = tid >> 1u, wh = tid & 1u, n_col = n0 + wr;
    const bool n_ok = n_col < p.N;
    const uint n_row = p.w_row_off + n_col;
    device const uint *wr_base = n_ok ? (W_q + (size_t)n_row * KW) : W_q;
    device const bfloat *sc_base = n_ok ? (scales + (size_t)n_row * G) : scales;
    device const bfloat *bi_base = n_ok ? (biases + (size_t)n_row * G) : biases;
    using Stage4 = vec<StageT, 4>;
    threadgroup Stage4 *bd0 = (threadgroup Stage4 *)(Bs + wr * BK + wh * 16u);
    threadgroup Stage4 *bd1 = (threadgroup Stage4 *)(Bs + BN * BK + wr * BK + wh * 16u);

    uint2 wv = uint2(0u);
    float sc = 0.0f, bi = 0.0f;
    uint cur_g = 0u;
    if (n_ok) {
        wv = *((device const uint2 *)(wr_base + wh * 2u));
        sc = float(sc_base[0]); bi = float(bi_base[0]);
    }
    for (uint s = 0u; s < n_steps; ++s) {
        threadgroup Stage4 *bd_cur = (s & 1u) ? bd1 : bd0;
        if (n_ok) {
            if constexpr (is_same_v<StageT, half>) dmlx_mpp_dequant_q4_16_half(wv, half(sc), half(bi), bd_cur);
            else dmlx_mpp_dequant_q4_16_bf16(wv, sc, bi, bd_cur);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) bd_cur[i] = Stage4(StageT(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint nxt = s + 1u;
        if (nxt < n_steps && n_ok) {
            const uint gn = nxt >> 1u;
            wv = *((device const uint2 *)(wr_base + gn * 8u + (nxt & 1u) * 4u + wh * 2u));
            if (gn != cur_g) { sc = float(sc_base[gn]); bi = float(bi_base[gn]); cur_g = gn; }
        }
        auto sa = tA.template slice<BK, BM>(int(s * BK), 0);
        if (s & 1u) op.run(sa, tB1, acc); else op.run(sa, tB0, acc);
    }

    dmlx_mpp_store_qmm(acc, Y_raw, m0, n0, p.M, p.N, p.y_stride ? p.y_stride : p.N, p.y_col_off, ALLOW_F32_OUT && ((p.out_is_f32 & 1u) != 0u));
}

kernel void dmlx_prefill_gemm_q4_g64_sg2_48x32_bf16(
    device bfloat *X [[buffer(0)]], device const uint *W_q [[buffer(1)]],
    device const bfloat *scales [[buffer(2)]], device const bfloat *biases [[buffer(3)]],
    device bfloat *Y [[buffer(4)]], constant DmlxQmmParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat Bs[2 * 32 * 32];
    dmlx_prefill_gemm_q4_g64_sg2_mpp_impl<bfloat, bfloat, 48, false>(X, W_q, scales, biases, Y, p, Bs, tgid, tid);
}

kernel void dmlx_prefill_gemm_q4_g64_sg2_64x32_bf16(
    device bfloat *X [[buffer(0)]], device const uint *W_q [[buffer(1)]],
    device const bfloat *scales [[buffer(2)]], device const bfloat *biases [[buffer(3)]],
    device bfloat *Y [[buffer(4)]], constant DmlxQmmParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat Bs[2 * 32 * 32];
    dmlx_prefill_gemm_q4_g64_sg2_mpp_impl<bfloat, bfloat, 64, false>(X, W_q, scales, biases, Y, p, Bs, tgid, tid);
}

kernel void dmlx_prefill_gemm_q4_g64_sg2_64x32_f16(
    device half *X [[buffer(0)]], device const uint *W_q [[buffer(1)]],
    device const bfloat *scales [[buffer(2)]], device const bfloat *biases [[buffer(3)]],
    device void *Y_raw [[buffer(4)]], constant DmlxQmmParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half Bs[2 * 32 * 32];
    dmlx_prefill_gemm_q4_g64_sg2_mpp_impl<half, half, 64, true>(X, W_q, scales, biases, Y_raw, p, Bs, tgid, tid);
}

// Shared 4-SG BK=64 double-buffered Q4_G64 K-loop for sg4_64x64 (BM=64) and mpp_splitk (BM=32).
template <typename InT, int BM, bool FULL_M, typename OpT, typename TbT, typename AccT>
static inline void dmlx_mpp_sg4_kloop(
    device InT *X, uint M, uint m0, uint K, uint g_start, uint steps, bool n_ok,
    device const uint *wr_base, device const bfloat *sc_base, device const bfloat *bi_base,
    threadgroup half4 *bd0, threadgroup half4 *bd1,
    thread OpT &op, thread TbT &tB0, thread TbT &tB1, thread AccT &acc
) {
    constexpr int BK = 64;
    using Shape = dextents<int, 2>;
    tensor<device InT, Shape, tensor_inline> tX(X, Shape(int(K), int(M)), array<int, 2>{1, int(K)});
    auto tA = tensor(X + (size_t)m0 * K, dextents<int, 2>{int(K), BM}, array<int, 2>{1, int(K)});

    if (n_ok) dmlx_mpp_dequant_q4_32_half(*((device const uint4 *)(wr_base + g_start * 8u)), half(sc_base[g_start]), half(bi_base[g_start]), bd0);
    else dmlx_mpp_zero_half4_8(bd0);

    for (uint s = 0u; s < steps; ++s) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint sn = s + 1u;
        if (sn < steps) {
            const uint gn = g_start + sn;
            threadgroup half4 *bd_nxt = (sn & 1u) ? bd1 : bd0;
            if (n_ok) dmlx_mpp_dequant_q4_32_half(*((device const uint4 *)(wr_base + gn * 8u)), half(sc_base[gn]), half(bi_base[gn]), bd_nxt);
            else dmlx_mpp_zero_half4_8(bd_nxt);
        }
        if constexpr (FULL_M) {
            auto sa = tA.template slice<BK, BM>(int((g_start + s) * 64u), 0);
            if (s & 1u) op.run(sa, tB1, acc); else op.run(sa, tB0, acc);
        } else {
            auto sa = tX.slice(int((g_start + s) * 64u), int(m0));
            if (s & 1u) op.run(sa, tB1, acc); else op.run(sa, tB0, acc);
        }
    }
}

template <typename InT, int BM, bool IS_SPLITK>
static inline void dmlx_prefill_gemm_q4_g64_sg4_impl(
    device InT *X, device const uint *W_q, device const bfloat *scales, device const bfloat *biases,
    device void *Y_raw, uint M, uint N, uint K, uint split_k, uint out_is_f32, uint y_stride,
    uint w_row_off, uint y_col_off, uint w_k_stride, threadgroup half *Bs_raw, uint3 tgid, uint tid
) {
    constexpr int BN = 64, BK = 64;
    const uint m0 = tgid.y * BM, n0 = tgid.x * BN, sk = IS_SPLITK ? tgid.z : 0u;
    if (m0 >= M || n0 >= N || (IS_SPLITK && sk >= split_k)) return;

    const uint w_k = w_k_stride ? w_k_stride : K;
    const uint G = K >> 6u, GW = w_k >> 6u, KW = w_k >> 3u;
    const uint g_per_sk = IS_SPLITK ? ((G + split_k - 1u) / split_k) : G;
    const uint g_start = IS_SPLITK ? (sk * g_per_sk) : 0u;
    const uint g_end = IS_SPLITK ? min(G, g_start + g_per_sk) : G;
    const bool full_m = (m0 + BM <= M) || ((out_is_f32 & 2u) != 0u);

    using Shape = dextents<int, 2>;
    tensor<threadgroup half, Shape, tensor_inline> bt0(Bs_raw, Shape(BK, BN), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> bt1(Bs_raw + BN * BK, Shape(BK, BN), array<int, 2>{1, BK});
    auto tB0 = bt0.template slice<BK, BN>(0, 0), tB1 = bt1.template slice<BK, BN>(0, 0);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA_init = tensor(X + (size_t)m0 * K, dextents<int, 2>{int(K), BM}, array<int, 2>{1, int(K)});
    auto a0 = tA_init.template slice<BK, BM>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(tB0)>, float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    if (g_start < g_end) {
        const uint r = tid >> 1u, c = (tid & 1u) * 32u, n_col = n0 + r;
        const bool n_ok = n_col < N;
        const uint n_row = w_row_off + n_col;
        device const uint *wr_base = n_ok ? (W_q + (size_t)n_row * KW + (c >> 3u)) : W_q;
        device const bfloat *sc_base = n_ok ? (scales + (size_t)n_row * GW) : scales;
        device const bfloat *bi_base = n_ok ? (biases + (size_t)n_row * GW) : biases;
        threadgroup half4 *bd0 = (threadgroup half4 *)(Bs_raw + r * BK + c);
        threadgroup half4 *bd1 = (threadgroup half4 *)(Bs_raw + BN * BK + r * BK + c);
        const uint steps = g_end - g_start;
        if (full_m) dmlx_mpp_sg4_kloop<InT, BM, true>(X, M, m0, K, g_start, steps, n_ok, wr_base, sc_base, bi_base, bd0, bd1, op, tB0, tB1, acc);
        else        dmlx_mpp_sg4_kloop<InT, BM, false>(X, M, m0, K, g_start, steps, n_ok, wr_base, sc_base, bi_base, bd0, bd1, op, tB0, tB1, acc);
    }

    if constexpr (IS_SPLITK) {
        dmlx_mpp_store_qmm(acc, ((device float *)Y_raw) + (size_t)sk * (size_t)M * (size_t)N, m0, n0, M, N, N, 0u, true);
    } else {
        dmlx_mpp_store_qmm(acc, Y_raw, m0, n0, M, N, y_stride ? y_stride : N, y_col_off, (out_is_f32 & 1u) != 0u);
    }
}

#define DMLX_DEFINE_SG4_MPP(NAME, INTYPE) \
kernel void NAME( \
    device INTYPE *X [[buffer(0)]], device const uint *W_q [[buffer(1)]], \
    device const bfloat *scales [[buffer(2)]], device const bfloat *biases [[buffer(3)]], \
    device void *Y [[buffer(4)]], constant DmlxQmmParams &p [[buffer(5)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]] \
) { \
    threadgroup half Bs[2 * 64 * 64]; \
    dmlx_prefill_gemm_q4_g64_sg4_impl<INTYPE, 64, false>(X, W_q, scales, biases, Y, p.M, p.N, p.K, 1u, p.out_is_f32, p.y_stride, p.w_row_off, p.y_col_off, p.w_k_stride, Bs, uint3(tgid.x, tgid.y, 0u), tid); \
}

#define DMLX_DEFINE_SPLITK_MPP(NAME, INTYPE) \
kernel void NAME( \
    device INTYPE *X [[buffer(0)]], device const uint *W_q [[buffer(1)]], \
    device const bfloat *scales [[buffer(2)]], device const bfloat *biases [[buffer(3)]], \
    device float *partials [[buffer(4)]], constant DmlxSplitKParams &p [[buffer(5)]], \
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]] \
) { \
    threadgroup half Bs[2 * 64 * 64]; \
    dmlx_prefill_gemm_q4_g64_sg4_impl<INTYPE, 32, true>(X, W_q, scales, biases, partials, p.M, p.N, p.K, p.split_k, p.out_is_f32, p.y_stride, p.w_row_off, p.y_col_off, p.w_k_stride, Bs, tgid, tid); \
}

DMLX_DEFINE_SG4_MPP(dmlx_prefill_gemm_q4_g64_sg4_64x64_f16,  half)
DMLX_DEFINE_SG4_MPP(dmlx_prefill_gemm_q4_g64_sg4_64x64_bf16, bfloat)
DMLX_DEFINE_SPLITK_MPP(dmlx_prefill_gemm_q4_g64_mpp_splitk_f16,  half)
DMLX_DEFINE_SPLITK_MPP(dmlx_prefill_gemm_q4_g64_mpp_splitk_bf16, bfloat)
#undef DMLX_DEFINE_SG4_MPP
#undef DMLX_DEFINE_SPLITK_MPP

kernel void dmlx_prefill_gemm_splitk_reduce(
    device const float *partials [[buffer(0)]], device void *Y_raw [[buffer(1)]],
    constant DmlxSplitKParams &p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]
) {
    if (gid.y >= p.M || gid.x >= p.N) return;
    const size_t plane = (size_t)p.M * p.N, elem = (size_t)gid.y * p.N + gid.x;
    float acc = 0.0f;
    for (uint sk = 0u; sk < p.split_k; ++sk) acc += partials[(size_t)sk * plane + elem];
    const uint y_stride = p.y_stride ? p.y_stride : p.N;
    const size_t dst = (size_t)gid.y * y_stride + (p.y_col_off + gid.x);
    if ((p.out_is_f32 & 1u) != 0u) ((device float *)Y_raw)[dst] = acc;
    else ((device bfloat *)Y_raw)[dst] = bfloat(acc);
}

template <typename InT, bool FULL_M, typename OpT, typename TbT, typename AccT>
static inline void dmlx_mpp_gated_kloop(
    device InT *X, uint M, uint m0, uint K, uint G, bool n_ok,
    device const uint *wr_base, device const bfloat *sc_base, device const bfloat *bi_base,
    threadgroup half4 *bd0, threadgroup half4 *bd1,
    thread OpT &op, thread TbT &tBg0, thread TbT &tBu0, thread TbT &tBg1, thread TbT &tBu1,
    thread AccT &acc_g, thread AccT &acc_u
) {
    constexpr int BM = 64, BK = 64;
    using Shape = dextents<int, 2>;
    tensor<device InT, Shape, tensor_inline> tX(X, Shape(int(K), int(M)), array<int, 2>{1, int(K)});
    auto tA = tensor(X + (size_t)m0 * K, dextents<int, 2>{int(K), BM}, array<int, 2>{1, int(K)});

    if (n_ok) dmlx_mpp_dequant_q4_32_half(*((device const uint4 *)wr_base), half(sc_base[0]), half(bi_base[0]), bd0);
    else dmlx_mpp_zero_half4_8(bd0);

    for (uint g = 0u; g < G; ++g) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint gn = g + 1u;
        if (gn < G) {
            threadgroup half4 *bd_nxt = (gn & 1u) ? bd1 : bd0;
            if (n_ok) dmlx_mpp_dequant_q4_32_half(*((device const uint4 *)(wr_base + gn * 8u)), half(sc_base[gn]), half(bi_base[gn]), bd_nxt);
            else dmlx_mpp_zero_half4_8(bd_nxt);
        }
        if constexpr (FULL_M) {
            auto sa = tA.template slice<BK, BM>(int(g * 64u), 0);
            if (g & 1u) { op.run(sa, tBg1, acc_g); op.run(sa, tBu1, acc_u); }
            else        { op.run(sa, tBg0, acc_g); op.run(sa, tBu0, acc_u); }
        } else {
            auto sa = tX.slice(int(g * 64u), int(m0));
            if (g & 1u) { op.run(sa, tBg1, acc_g); op.run(sa, tBu1, acc_u); }
            else        { op.run(sa, tBg0, acc_g); op.run(sa, tBu0, acc_u); }
        }
    }
}

template <typename InT, bool IS_GEGLU>
static inline void dmlx_prefill_gated_q4_g64_sg4_mpp_impl(
    device InT *X,
    device const uint *GW_q, device const bfloat *GS, device const bfloat *GB,
    device const uint *UW_q, device const bfloat *US, device const bfloat *UB,
    device void *Y_raw, constant DmlxSwiGluParamsMpp &p, threadgroup half *Bs_raw, uint2 tgid, uint tid
) {
    constexpr int BM = 64, BN = 32, BK = 64;
    const uint m0 = tgid.y * BM, n0 = tgid.x * BN;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint K = p.K, G = K >> 6u, KW = K >> 3u;
    const bool full_m = (m0 + BM <= p.M);

    threadgroup half *bg0 = Bs_raw + 0 * (BN * BK), *bu0 = Bs_raw + 1 * (BN * BK);
    threadgroup half *bg1 = Bs_raw + 2 * (BN * BK), *bu1 = Bs_raw + 3 * (BN * BK);
    using Shape = dextents<int, 2>;
    tensor<threadgroup half, Shape, tensor_inline> tg0(bg0, Shape(BK, BN), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> tu0(bu0, Shape(BK, BN), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> tg1(bg1, Shape(BK, BN), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> tu1(bu1, Shape(BK, BN), array<int, 2>{1, BK});
    auto tBg0 = tg0.template slice<BK, BN>(0, 0), tBu0 = tu0.template slice<BK, BN>(0, 0);
    auto tBg1 = tg1.template slice<BK, BN>(0, 0), tBu1 = tu1.template slice<BK, BN>(0, 0);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA_init = tensor(X + (size_t)m0 * K, dextents<int, 2>{int(K), BM}, array<int, 2>{1, int(K)});
    auto a0 = tA_init.template slice<BK, BM>(0, 0);
    auto acc_g = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(tBg0)>, float>();
    auto acc_u = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(tBu0)>, float>();
    #pragma unroll
    for (ushort i = 0; i < acc_g.get_capacity(); ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

    const uint is_up = tid >> 6u, rem = tid & 63u, r = rem >> 1u, c = (rem & 1u) * 32u, n_col = n0 + r;
    const bool n_ok = n_col < p.N;
    device const uint *wr_base = n_ok ? ((is_up ? UW_q : GW_q) + (size_t)n_col * KW + (c >> 3u)) : GW_q;
    device const bfloat *sc_base = n_ok ? ((is_up ? US : GS) + (size_t)n_col * G) : GS;
    device const bfloat *bi_base = n_ok ? ((is_up ? UB : GB) + (size_t)n_col * G) : GB;
    threadgroup half4 *bd0 = (threadgroup half4 *)((is_up ? bu0 : bg0) + r * BK + c);
    threadgroup half4 *bd1 = (threadgroup half4 *)((is_up ? bu1 : bg1) + r * BK + c);

    if (full_m) dmlx_mpp_gated_kloop<InT, true>(X, p.M, m0, K, G, n_ok, wr_base, sc_base, bi_base, bd0, bd1, op, tBg0, tBu0, tBg1, tBu1, acc_g, acc_u);
    else        dmlx_mpp_gated_kloop<InT, false>(X, p.M, m0, K, G, n_ok, wr_base, sc_base, bi_base, bd0, bd1, op, tBg0, tBu0, tBg1, tBu1, acc_g, acc_u);

    #pragma unroll
    for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        const uint row = m0 + uint(idx[1]), col = n0 + uint(idx[0]);
        if (row < p.M && col < p.N) {
            const float out_v = dmlx_mpp_gated_act(acc_g[i], acc_u[i], IS_GEGLU);
            if (p.out_is_f16 != 0u) ((device half *)Y_raw)[(size_t)row * p.N + col] = half(out_v);
            else ((device bfloat *)Y_raw)[(size_t)row * p.N + col] = bfloat(out_v);
        }
    }
}

#define DMLX_DEFINE_GATED_MPP(NAME, INTYPE, IS_GEGLU) \
kernel void NAME( \
    device INTYPE *X [[buffer(0)]], \
    device const uint *GW_q [[buffer(1)]], device const bfloat *GS [[buffer(2)]], device const bfloat *GB [[buffer(3)]], \
    device const uint *UW_q [[buffer(4)]], device const bfloat *US [[buffer(5)]], device const bfloat *UB [[buffer(6)]], \
    device void *Y_raw [[buffer(7)]], constant DmlxSwiGluParamsMpp &p [[buffer(8)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]] \
) { \
    threadgroup half Bs[4 * 32 * 64]; \
    dmlx_prefill_gated_q4_g64_sg4_mpp_impl<INTYPE, IS_GEGLU>(X, GW_q, GS, GB, UW_q, US, UB, Y_raw, p, Bs, tgid, tid); \
}

DMLX_DEFINE_GATED_MPP(dmlx_prefill_swiglu_q4_g64_sg4_mpp_f16,  half,   false)
DMLX_DEFINE_GATED_MPP(dmlx_prefill_swiglu_q4_g64_sg4_mpp_bf16, bfloat, false)
DMLX_DEFINE_GATED_MPP(dmlx_prefill_geglu_q4_g64_sg4_mpp_f16,   half,   true)
DMLX_DEFINE_GATED_MPP(dmlx_prefill_geglu_q4_g64_sg4_mpp_bf16,  bfloat, true)
#undef DMLX_DEFINE_GATED_MPP

static inline void dmlx_gather_qmm_q4_g64_mpp_core(
    const device bfloat *X, const device uint *W_q,
    const device bfloat *scales, const device bfloat *biases,
    device void *Y_raw, uint expert_id, uint rcnt, uint N, uint K, bool out_f32,
    threadgroup uint *tg_src, threadgroup uint *tg_dst,
    threadgroup half *As, threadgroup half *Bs,
    uint n0, uint tid
) {
    constexpr int BM = 64, BN = 64, BK = 64;
    const uint G = K >> 6u, KW = K >> 3u;
    const size_t exp_w_off = (size_t)expert_id * N * KW;
    const size_t exp_sb_off = (size_t)expert_id * N * G;

    using Shape = dextents<int, 2>;
    tensor<threadgroup half, Shape, tensor_inline> at(As, Shape(BK, BM), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> bt0(Bs, Shape(BK, BN), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> bt1(Bs + BN * BK, Shape(BK, BN), array<int, 2>{1, BK});
    auto tA = at.template slice<BK, BM>(0, 0), tB0 = bt0.template slice<BK, BN>(0, 0), tB1 = bt1.template slice<BK, BN>(0, 0);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tA)>, remove_addrspace_t<decltype(tB0)>, float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint r = tid >> 1u, c = (tid & 1u) * 32u, n_col = n0 + r;
    const bool n_ok = n_col < N;
    device const uint *wr_base = n_ok ? (W_q + exp_w_off + (size_t)n_col * KW + (c >> 3u)) : W_q;
    device const bfloat *sc_base = n_ok ? (scales + exp_sb_off + (size_t)n_col * G) : scales;
    device const bfloat *bi_base = n_ok ? (biases + exp_sb_off + (size_t)n_col * G) : biases;
    threadgroup half4 *bd0 = (threadgroup half4 *)(Bs + r * BK + c);
    threadgroup half4 *bd1 = (threadgroup half4 *)(Bs + BN * BK + r * BK + c);

    if (n_ok) dmlx_mpp_dequant_q4_32_half(*((device const uint4 *)wr_base), half(sc_base[0]), half(bi_base[0]), bd0);
    else dmlx_mpp_zero_half4_8(bd0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint src_r = tg_src[r];
    const bool a_ok = r < rcnt;
    threadgroup half4 *ad = (threadgroup half4 *)(As + r * BK + c);

    for (uint g = 0u; g < G; ++g) {
        dmlx_mpp_stage_bf16_32_to_half(X + (size_t)src_r * K + g * 64u + c, a_ok, ad);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint gn = g + 1u;
        if (gn < G) {
            threadgroup half4 *bd_nxt = (gn & 1u) ? bd1 : bd0;
            if (n_ok) dmlx_mpp_dequant_q4_32_half(*((device const uint4 *)(wr_base + gn * 8u)), half(sc_base[gn]), half(bi_base[gn]), bd_nxt);
            else dmlx_mpp_zero_half4_8(bd_nxt);
        }
        if (g & 1u) op.run(tA, tB1, acc); else op.run(tA, tB0, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const uint lr = uint(idx[1]), col = n0 + uint(idx[0]);
        if (lr < rcnt && col < N) {
            const size_t dst = (size_t)tg_dst[lr] * N + col;
            if (out_f32) ((device float *)Y_raw)[dst] = acc[i];
            else ((device bfloat *)Y_raw)[dst] = bfloat(acc[i]);
        }
    }
}

static inline void dmlx_gather_gated_qmm_q4_g64_mpp_core(
    const device bfloat *X,
    const device uint *GW_q, const device bfloat *GS, const device bfloat *GB,
    const device uint *UW_q, const device bfloat *US, const device bfloat *UB,
    device void *Y_raw, uint expert_id, uint rcnt, uint N, uint K,
    bool is_geglu, bool out_f16, bool is_stacked_gu,
    threadgroup uint *tg_src, threadgroup uint *tg_dst,
    threadgroup half *As, threadgroup half *Bs,
    uint n0, uint tid
) {
    constexpr int BM = 64, BN = 32, BK = 64;
    const uint G = K >> 6u, KW = K >> 3u;
    const uint exp_rows = is_stacked_gu ? (2u * N) : N;
    const size_t exp_w_off = (size_t)expert_id * exp_rows * KW;
    const size_t exp_sb_off = (size_t)expert_id * exp_rows * G;

    threadgroup half *bg0 = Bs + 0 * (BN * BK), *bu0 = Bs + 1 * (BN * BK);
    threadgroup half *bg1 = Bs + 2 * (BN * BK), *bu1 = Bs + 3 * (BN * BK);
    using Shape = dextents<int, 2>;
    tensor<threadgroup half, Shape, tensor_inline> at(As, Shape(BK, BM), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> tg0(bg0, Shape(BK, BN), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> tu0(bu0, Shape(BK, BN), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> tg1(bg1, Shape(BK, BN), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> tu1(bu1, Shape(BK, BN), array<int, 2>{1, BK});
    auto tA = at.template slice<BK, BM>(0, 0);
    auto tBg0 = tg0.template slice<BK, BN>(0, 0), tBu0 = tu0.template slice<BK, BN>(0, 0);
    auto tBg1 = tg1.template slice<BK, BN>(0, 0), tBu1 = tu1.template slice<BK, BN>(0, 0);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto acc_g = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tA)>, remove_addrspace_t<decltype(tBg0)>, float>();
    auto acc_u = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tA)>, remove_addrspace_t<decltype(tBu0)>, float>();
    #pragma unroll
    for (ushort i = 0; i < acc_g.get_capacity(); ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

    const uint is_up = tid >> 6u, rem = tid & 63u, rb = rem >> 1u, cb = (rem & 1u) * 32u, n_col = n0 + rb;
    const bool n_ok = n_col < N;
    const uint row_in_exp = (is_up && is_stacked_gu) ? (N + n_col) : n_col;
    const device uint *w_src = (is_up && !is_stacked_gu) ? UW_q : GW_q;
    const device bfloat *s_src = (is_up && !is_stacked_gu) ? US : GS;
    const device bfloat *b_src = (is_up && !is_stacked_gu) ? UB : GB;
    device const uint *wr_base = n_ok ? (w_src + exp_w_off + (size_t)row_in_exp * KW + (cb >> 3u)) : GW_q;
    device const bfloat *sc_base = n_ok ? (s_src + exp_sb_off + (size_t)row_in_exp * G) : GS;
    device const bfloat *bi_base = n_ok ? (b_src + exp_sb_off + (size_t)row_in_exp * G) : GB;
    threadgroup half4 *bd0 = (threadgroup half4 *)((is_up ? bu0 : bg0) + rb * BK + cb);
    threadgroup half4 *bd1 = (threadgroup half4 *)((is_up ? bu1 : bg1) + rb * BK + cb);

    if (n_ok) dmlx_mpp_dequant_q4_32_half(*((device const uint4 *)wr_base), half(sc_base[0]), half(bi_base[0]), bd0);
    else dmlx_mpp_zero_half4_8(bd0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ra = tid >> 1u, ca = (tid & 1u) * 32u, src_r = tg_src[ra];
    const bool a_ok = ra < rcnt;
    threadgroup half4 *ad = (threadgroup half4 *)(As + ra * BK + ca);

    for (uint g = 0u; g < G; ++g) {
        dmlx_mpp_stage_bf16_32_to_half(X + (size_t)src_r * K + g * 64u + ca, a_ok, ad);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint gn = g + 1u;
        if (gn < G) {
            threadgroup half4 *bd_nxt = (gn & 1u) ? bd1 : bd0;
            if (n_ok) dmlx_mpp_dequant_q4_32_half(*((device const uint4 *)(wr_base + gn * 8u)), half(sc_base[gn]), half(bi_base[gn]), bd_nxt);
            else dmlx_mpp_zero_half4_8(bd_nxt);
        }
        if (g & 1u) { op.run(tA, tBg1, acc_g); op.run(tA, tBu1, acc_u); }
        else        { op.run(tA, tBg0, acc_g); op.run(tA, tBu0, acc_u); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
        if (!acc_g.is_valid_element(i)) continue;
        auto idx = acc_g.get_multidimensional_index(i);
        const uint lr = uint(idx[1]), col = n0 + uint(idx[0]);
        if (lr < rcnt && col < N) {
            const size_t dst = (size_t)tg_dst[lr] * N + col;
            const float out_v = dmlx_mpp_gated_act(acc_g[i], acc_u[i], is_geglu);
            if (out_f16) ((device half *)Y_raw)[dst] = half(out_v);
            else ((device bfloat *)Y_raw)[dst] = bfloat(out_v);
        }
    }
}

kernel void dmlx_prefill_gather_qmm_q4_g64_mpp(
    const device bfloat *X [[buffer(0)]], const device uint *W_q [[buffer(1)]],
    const device bfloat *scales [[buffer(2)]], const device bfloat *biases [[buffer(3)]],
    const device DmlxExpertTileMpp *tiles [[buffer(4)]],
    const device uint *sorted_src_rows [[buffer(5)]], const device uint *sorted_dst_rows [[buffer(6)]],
    device void *Y_raw [[buffer(7)]], constant DmlxGatherQmmParamsMpp &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    if (tgid.y >= p.num_tiles) return;
    const DmlxExpertTileMpp tile = tiles[tgid.y];
    const uint n0 = tgid.x * 64u, rcnt = min(tile.row_count, 64u);
    if (n0 >= p.N || rcnt == 0u) return;
    threadgroup half As[64 * 64], Bs[2 * 64 * 64];
    threadgroup uint tg_src[64], tg_dst[64];
    if (tid < 64u) {
        tg_src[tid] = (tid < rcnt) ? sorted_src_rows[tile.row_start + tid] : 0u;
        tg_dst[tid] = (tid < rcnt) ? sorted_dst_rows[tile.row_start + tid] : 0u;
    }
    dmlx_gather_qmm_q4_g64_mpp_core(X, W_q, scales, biases, Y_raw, tile.expert_id, rcnt, p.N, p.K, p.out_is_f32 != 0u, tg_src, tg_dst, As, Bs, n0, tid);
}

kernel void dmlx_prefill_gather_gated_qmm_q4_g64_mpp(
    const device bfloat *X [[buffer(0)]],
    const device uint *GW_q [[buffer(1)]], const device bfloat *GS [[buffer(2)]], const device bfloat *GB [[buffer(3)]],
    const device uint *UW_q [[buffer(4)]], const device bfloat *US [[buffer(5)]], const device bfloat *UB [[buffer(6)]],
    const device DmlxExpertTileMpp *tiles [[buffer(7)]],
    const device uint *sorted_src_rows [[buffer(8)]], const device uint *sorted_dst_rows [[buffer(9)]],
    device void *Y_raw [[buffer(10)]], constant DmlxGatherGatedParamsMpp &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    if (tgid.y >= p.num_tiles) return;
    const DmlxExpertTileMpp tile = tiles[tgid.y];
    const uint n0 = tgid.x * 32u, rcnt = min(tile.row_count, 64u);
    if (n0 >= p.N || rcnt == 0u) return;
    threadgroup half As[64 * 64], Bs[4 * 32 * 64];
    threadgroup uint tg_src[64], tg_dst[64];
    if (tid < 64u) {
        tg_src[tid] = (tid < rcnt) ? sorted_src_rows[tile.row_start + tid] : 0u;
        tg_dst[tid] = (tid < rcnt) ? sorted_dst_rows[tile.row_start + tid] : 0u;
    }
    dmlx_gather_gated_qmm_q4_g64_mpp_core(X, GW_q, GS, GB, UW_q, US, UB, Y_raw, tile.expert_id, rcnt, p.N, p.K, p.act_kind != 0u, p.out_is_f16 != 0u, p.is_stacked_gu != 0u, tg_src, tg_dst, As, Bs, n0, tid);
}

kernel void dmlx_prefill_gather_ind_q4_g64_mpp(
    const device bfloat *X [[buffer(0)]], const device uint *W_q [[buffer(1)]],
    const device bfloat *scales [[buffer(2)]], const device bfloat *biases [[buffer(3)]],
    const device uint *work_exp [[buffer(4)]], const device uint *work_off [[buffer(5)]],
    const device uint *work_cnt [[buffer(6)]], const device void *pairs_raw [[buffer(7)]],
    device void *Y_raw [[buffer(8)]], constant DmlxGatherIndParamsMpp &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    const uint u = tgid.y, expert_id = work_exp[u], off = work_off[u], rcnt = min(work_cnt[u], 64u);
    const uint n0 = tgid.x * 64u;
    if (n0 >= p.N || rcnt == 0u) return;
    threadgroup half As[64 * 64], Bs[2 * 64 * 64];
    threadgroup uint tg_src[64], tg_dst[64];
    if (tid < 64u) {
        if (tid < rcnt) {
            const uint pair = p.pair_is_u16 ? uint(((const device ushort *)pairs_raw)[off + tid]) : ((const device uint *)pairs_raw)[off + tid];
            tg_src[tid] = pair >> p.src_shift;
            tg_dst[tid] = pair;
        } else {
            tg_src[tid] = 0u;
            tg_dst[tid] = 0u;
        }
    }
    dmlx_gather_qmm_q4_g64_mpp_core(X, W_q, scales, biases, Y_raw, expert_id, rcnt, p.N, p.K, p.out_is_f32 != 0u, tg_src, tg_dst, As, Bs, n0, tid);
}

kernel void dmlx_prefill_gather_gated_ind_q4_g64_mpp(
    const device bfloat *X [[buffer(0)]],
    const device uint *GW_q [[buffer(1)]], const device bfloat *GS [[buffer(2)]], const device bfloat *GB [[buffer(3)]],
    const device uint *UW_q [[buffer(4)]], const device bfloat *US [[buffer(5)]], const device bfloat *UB [[buffer(6)]],
    const device uint *work_exp [[buffer(7)]], const device uint *work_off [[buffer(8)]],
    const device uint *work_cnt [[buffer(9)]], const device void *pairs_raw [[buffer(10)]],
    device void *Y_raw [[buffer(11)]], constant DmlxGatherIndParamsMpp &p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    const uint u = tgid.y, expert_id = work_exp[u], off = work_off[u], rcnt = min(work_cnt[u], 64u);
    const uint n0 = tgid.x * 32u;
    if (n0 >= p.N || rcnt == 0u) return;
    threadgroup half As[64 * 64], Bs[4 * 32 * 64];
    threadgroup uint tg_src[64], tg_dst[64];
    if (tid < 64u) {
        if (tid < rcnt) {
            const uint pair = p.pair_is_u16 ? uint(((const device ushort *)pairs_raw)[off + tid]) : ((const device uint *)pairs_raw)[off + tid];
            tg_src[tid] = pair >> p.src_shift;
            tg_dst[tid] = pair;
        } else {
            tg_src[tid] = 0u;
            tg_dst[tid] = 0u;
        }
    }
    dmlx_gather_gated_qmm_q4_g64_mpp_core(X, GW_q, GS, GB, UW_q, US, UB, Y_raw, expert_id, rcnt, p.N, p.K, p.act_kind != 0u, p.out_is_f16 != 0u, p.is_stacked_gu != 0u, tg_src, tg_dst, As, Bs, n0, tid);
}
