#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

struct DmlxQmmParams {
    uint M;
    uint N;
    uint K;
    uint out_is_f32;
    uint y_stride;
    uint w_row_off;
    uint y_col_off;
    uint w_k_stride;
};

template <typename OutT>
static inline void dmlx_prefill_gemm_bf16_mpp_impl(
    device bfloat *X,
    device bfloat *W,
    device OutT   *Y,
    constant DmlxQmmParams &p,
    uint2 tgid
) {
    const int m0 = int(tgid.y) * 32;
    const int n0 = int(tgid.x) * 32;
    if (m0 >= int(p.M) || n0 >= int(p.N)) return;

    using Shape = dextents<int, 2>;
    tensor<device bfloat, Shape, tensor_inline> tX(X, Shape(int(p.K), int(p.M)), array<int, 2>{1, int(p.K)});
    tensor<device bfloat, Shape, tensor_inline> tW(W, Shape(int(p.K), int(p.N)), array<int, 2>{1, int(p.K)});
    tensor<device OutT,   Shape, tensor_inline> tY(Y, Shape(int(p.N), int(p.M)), array<int, 2>{1, int(p.N)});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 32, int(dynamic_extent),
        /* transpose_left = */ false,
        /* transpose_right = */ true,
        /* relaxed_precision = */ false
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto lhs = tX.slice(0, m0);
    auto rhs = tW.slice(0, n0);
    auto out = op.template get_destination_cooperative_tensor<decltype(lhs), decltype(rhs), float>();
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
    device bfloat *X          [[buffer(0)]],
    device bfloat *W          [[buffer(1)]],
    device float  *Y          [[buffer(2)]],
    constant DmlxQmmParams &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    dmlx_prefill_gemm_bf16_mpp_impl<float>(X, W, Y, p, tgid);
}

kernel void dmlx_prefill_gemm_bf16_mpp_bf16(
    device bfloat *X          [[buffer(0)]],
    device bfloat *W          [[buffer(1)]],
    device bfloat *Y          [[buffer(2)]],
    constant DmlxQmmParams &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    dmlx_prefill_gemm_bf16_mpp_impl<bfloat>(X, W, Y, p, tgid);
}

// Metal 4 MPP Q4_G64 Prefill GEMM (zero threadgroup_barrier, execution_simdgroups<1>):
// 2 simdgroups (64 threads) per TG -> 64x64 output tile (each SG owns 64x32 independently).
// Each SG has a private double-buffered half stage Bs[2][32*32] (4 KB/SG, 8 KB/TG total).
// Input X (bfloat or half) is read directly as a device tensor without TG staging.
// Golden-ratio K-step start spreads L2 cache pressure on X across column tiles.
static inline void dmlx_mpp_dequant_q4_32_half(
    const uint4 wv,
    const half sc,
    const half bi,
    threadgroup half4 *dst
) {
    const half2 sc2 = half2(sc);
    const half2 bi2 = half2(bi);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint w = wv[i];
        const uint p0 = (w & 0x000Fu) | ((w << 12) & 0x000F0000u) | 0x64006400u;
        const uint w1 = w >> 8;
        const uint p1 = (w1 & 0x000Fu) | ((w1 << 12) & 0x000F0000u) | 0x64006400u;
        const uint w2 = w >> 16;
        const uint p2 = (w2 & 0x000Fu) | ((w2 << 12) & 0x000F0000u) | 0x64006400u;
        const uint w3 = w >> 24;
        const uint p3 = (w3 & 0x000Fu) | ((w3 << 12) & 0x000F0000u) | 0x64006400u;
        dst[2 * i + 0] = half4(
            fma(as_type<half2>(p0) - half2(1024.0h), sc2, bi2),
            fma(as_type<half2>(p1) - half2(1024.0h), sc2, bi2));
        dst[2 * i + 1] = half4(
            fma(as_type<half2>(p2) - half2(1024.0h), sc2, bi2),
            fma(as_type<half2>(p3) - half2(1024.0h), sc2, bi2));
    }
}

template <typename InT, int BM>
static inline void dmlx_prefill_gemm_q4_g64_sg1_mpp_impl(
    device InT *X,
    device const uint *W_q,
    device const bfloat *scales,
    device const bfloat *biases,
    device void *Y,
    constant DmlxQmmParams &p,
    threadgroup half *Bs_raw,
    uint2 tgid,
    uint tid
) {
    constexpr int BN_TG = 64, BN_SG = 32, BK = 32;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint m0 = tgid.y * (uint)BM;
    const uint n_local = tgid.x * BN_TG + sg * BN_SG;
    const uint K = p.K;
    if (m0 >= p.M || n_local >= p.N) return;

    const uint w_k = p.w_k_stride ? p.w_k_stride : K;
    const uint G = w_k >> 6u;
    const uint KW = w_k >> 3u;
    const uint n_steps = K >> 5u;
    const bool full_m = (m0 + (uint)BM <= p.M) || ((p.out_is_f32 & 2u) != 0u);

    threadgroup half *b0_ptr = Bs_raw + (sg * 2u + 0u) * (BN_SG * BK);
    threadgroup half *b1_ptr = Bs_raw + (sg * 2u + 1u) * (BN_SG * BK);

    using Shape = dextents<int, 2>;
    tensor<device InT, Shape, tensor_inline> tX(X, Shape(int(K), int(p.M)), array<int, 2>{1, int(K)});
    tensor<threadgroup half, Shape, tensor_inline> bt0(b0_ptr, Shape(BK, BN_SG), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> bt1(b1_ptr, Shape(BK, BN_SG), array<int, 2>{1, BK});
    auto tB0 = bt0.template slice<BK, BN_SG>(0, 0);
    auto tB1 = bt1.template slice<BK, BN_SG>(0, 0);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN_SG, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<1>> op;

    auto tA_init = tensor(X + (size_t)m0 * K, dextents<int, 2>{int(K), BM}, array<int, 2>{1, int(K)});
    auto a0 = tA_init.template slice<BK, BM>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tB0), float>();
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

    // Preload step 0 payload & metadata; dequant happens inside the loop so DRAM loads overlap op.run().
    uint4 wv_cur = uint4(0u);
    half sc_cur = half(0.0h), bi_cur = half(0.0h);
    uint cur_g = 0u;
    if (n_ok) {
        wv_cur = *((device const uint4 *)wr_base);
        sc_cur = half(sc_base[0]);
        bi_cur = half(bi_base[0]);
    }

    if (full_m) {
        auto tA = tensor(X + (size_t)m0 * K, dextents<int, 2>{int(K), BM}, array<int, 2>{1, int(K)});
        for (uint step = 0; step < n_steps; ++step) {
            threadgroup half4 *bd_cur = (step & 1u) ? bd1 : bd0;
            if (n_ok) {
                dmlx_mpp_dequant_q4_32_half(wv_cur, sc_cur, bi_cur, bd_cur);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) bd_cur[i] = half4(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint nxt = step + 1u;
            if (nxt < n_steps && n_ok) {
                const uint gn = nxt >> 1u;
                wv_cur = *((device const uint4 *)(wr_base + gn * 8u + (nxt & 1u) * 4u));
                if (gn != cur_g) {
                    sc_cur = half(sc_base[gn]);
                    bi_cur = half(bi_base[gn]);
                    cur_g = gn;
                }
            }
            auto sa = tA.template slice<BK, BM>(int(step * BK), 0);
            if (step & 1u) op.run(sa, tB1, acc);
            else op.run(sa, tB0, acc);
        }
    } else {
        for (uint step = 0; step < n_steps; ++step) {
            threadgroup half4 *bd_cur = (step & 1u) ? bd1 : bd0;
            if (n_ok) {
                dmlx_mpp_dequant_q4_32_half(wv_cur, sc_cur, bi_cur, bd_cur);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) bd_cur[i] = half4(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint nxt = step + 1u;
            if (nxt < n_steps && n_ok) {
                const uint gn = nxt >> 1u;
                wv_cur = *((device const uint4 *)(wr_base + gn * 8u + (nxt & 1u) * 4u));
                if (gn != cur_g) {
                    sc_cur = half(sc_base[gn]);
                    bi_cur = half(bi_base[gn]);
                    cur_g = gn;
                }
            }
            auto sa = tX.slice(int(step * BK), int(m0));
            if (step & 1u) op.run(sa, tB1, acc);
            else op.run(sa, tB0, acc);
        }
    }

    const uint y_stride = p.y_stride ? p.y_stride : p.N;
    if ((p.out_is_f32 & 1u) != 0u) {
        device float *Yf = (device float *)Y;
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const uint rm = m0 + idx[1], cn = n_local + idx[0];
            if (rm < p.M && cn < p.N) Yf[(size_t)rm * y_stride + (p.y_col_off + cn)] = acc[i];
        }
    } else {
        device bfloat *Yb = (device bfloat *)Y;
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const uint rm = m0 + idx[1], cn = n_local + idx[0];
            if (rm < p.M && cn < p.N) Yb[(size_t)rm * y_stride + (p.y_col_off + cn)] = bfloat(acc[i]);
        }
    }
}

// Fused Qwen4 Hyper-Connection up_proj + sigmoid gate + 4-stream mix (zero threadgroup_barrier):
// Each SG computes 32 rows x 32 cols = 4 streams x 8 hidden cols, parks BF16 gates into its
// private stage (no [M, 8192] DRAM roundtrip), and writes mixed [M, 2048] directly.
kernel void dmlx_prefill_hc_up_mix_q4_g64_mpp(
    device bfloat *X             [[buffer(0)]],
    device const uint *W_q       [[buffer(1)]],
    device const bfloat *scales  [[buffer(2)]],
    device const bfloat *biases  [[buffer(3)]],
    device const bfloat *normed  [[buffer(4)]],
    device bfloat *Y             [[buffer(5)]],
    constant DmlxQmmParams &p    [[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 32, BN_SG = 32, BK = 32;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint hidden = p.N >> 2u;
    const uint m0 = tgid.y * BM;
    const uint col0 = (tgid.x * 2u + sg) * 8u;
    const uint K = p.K;
    if (m0 >= p.M || col0 >= hidden) return;

    const uint G = K >> 6u;
    const uint KW = K >> 3u;
    const uint n_steps = K >> 5u;
    const bool full_m = (m0 + BM <= p.M) || ((p.out_is_f32 & 2u) != 0u);

    threadgroup half Bs_raw[4 * BN_SG * BK];
    threadgroup half *b0_ptr = Bs_raw + (sg * 2u + 0u) * (BN_SG * BK);
    threadgroup half *b1_ptr = Bs_raw + (sg * 2u + 1u) * (BN_SG * BK);

    using Shape = dextents<int, 2>;
    tensor<device bfloat, Shape, tensor_inline> tX(X, Shape(int(K), int(p.M)), array<int, 2>{1, int(K)});
    tensor<threadgroup half, Shape, tensor_inline> bt0(b0_ptr, Shape(BK, BN_SG), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> bt1(b1_ptr, Shape(BK, BN_SG), array<int, 2>{1, BK});
    auto tB0 = bt0.template slice<BK, BN_SG>(0, 0);
    auto tB1 = bt1.template slice<BK, BN_SG>(0, 0);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN_SG, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<1>> op;

    auto tA_init = tensor(X + (size_t)m0 * K, dextents<int, 2>{int(K), BM}, array<int, 2>{1, int(K)});
    auto a0 = tA_init.template slice<BK, BM>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tB0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint st = lane >> 3u;
    const uint lc = lane & 7u;
    const uint n_row = st * hidden + col0 + lc;
    const bool n_ok = (col0 + lc) < hidden;
    device const uint *wr_base = W_q + (size_t)n_row * KW;
    device const bfloat *sc_base = scales + (size_t)n_row * G;
    device const bfloat *bi_base = biases + (size_t)n_row * G;
    threadgroup half4 *bd0 = (threadgroup half4 *)(b0_ptr + lane * BK);
    threadgroup half4 *bd1 = (threadgroup half4 *)(b1_ptr + lane * BK);

    uint4 wv_cur = uint4(0u);
    half sc_cur = half(0.0h), bi_cur = half(0.0h);
    uint cur_g = 0u;
    if (n_ok) {
        wv_cur = *((device const uint4 *)wr_base);
        sc_cur = half(sc_base[0]);
        bi_cur = half(bi_base[0]);
    }

    if (full_m) {
        auto tA = tensor(X + (size_t)m0 * K, dextents<int, 2>{int(K), BM}, array<int, 2>{1, int(K)});
        for (uint step = 0; step < n_steps; ++step) {
            threadgroup half4 *bd_cur = (step & 1u) ? bd1 : bd0;
            if (n_ok) {
                dmlx_mpp_dequant_q4_32_half(wv_cur, sc_cur, bi_cur, bd_cur);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) bd_cur[i] = half4(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint nxt = step + 1u;
            if (nxt < n_steps && n_ok) {
                const uint gn = nxt >> 1u;
                wv_cur = *((device const uint4 *)(wr_base + gn * 8u + (nxt & 1u) * 4u));
                if (gn != cur_g) {
                    sc_cur = half(sc_base[gn]);
                    bi_cur = half(bi_base[gn]);
                    cur_g = gn;
                }
            }
            auto sa = tA.template slice<BK, BM>(int(step * BK), 0);
            if (step & 1u) op.run(sa, tB1, acc);
            else op.run(sa, tB0, acc);
        }
    } else {
        for (uint step = 0; step < n_steps; ++step) {
            threadgroup half4 *bd_cur = (step & 1u) ? bd1 : bd0;
            if (n_ok) {
                dmlx_mpp_dequant_q4_32_half(wv_cur, sc_cur, bi_cur, bd_cur);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) bd_cur[i] = half4(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint nxt = step + 1u;
            if (nxt < n_steps && n_ok) {
                const uint gn = nxt >> 1u;
                wv_cur = *((device const uint4 *)(wr_base + gn * 8u + (nxt & 1u) * 4u));
                if (gn != cur_g) {
                    sc_cur = half(sc_base[gn]);
                    bi_cur = half(bi_base[gn]);
                    cur_g = gn;
                }
            }
            auto sa = tX.slice(int(step * BK), int(m0));
            if (step & 1u) op.run(sa, tB1, acc);
            else op.run(sa, tB0, acc);
        }
    }

    // Reuse private stage (2048 halves = 4 KB) to park 32x32 BF16 gates and fuse sigmoid * normed mix.
    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup bfloat *gates = (threadgroup bfloat *)b0_ptr;
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        gates[uint(idx[1]) * 32u + uint(idx[0])] = bfloat(acc[i]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint rows_live = min((uint)BM, p.M - m0);
    const uint total_items = rows_live * 8u;
    for (uint i = lane; i < total_items; i += 32u) {
        const uint r = i >> 3u;
        const uint c = i & 7u;
        const uint rm = m0 + r;
        const uint d = col0 + c;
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

static inline void dmlx_mpp_dequant_q4_16_bf16(
    const uint2 wv,
    const float sc,
    const float bi,
    threadgroup bfloat4 *dst
) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint w = (i == 0) ? wv.x : wv.y;
        dst[2 * i + 0] = bfloat4(
            bfloat(fma(float(w & 0xFu), sc, bi)),
            bfloat(fma(float((w >> 4) & 0xFu), sc, bi)),
            bfloat(fma(float((w >> 8) & 0xFu), sc, bi)),
            bfloat(fma(float((w >> 12) & 0xFu), sc, bi)));
        dst[2 * i + 1] = bfloat4(
            bfloat(fma(float((w >> 16) & 0xFu), sc, bi)),
            bfloat(fma(float((w >> 20) & 0xFu), sc, bi)),
            bfloat(fma(float((w >> 24) & 0xFu), sc, bi)),
            bfloat(fma(float((w >> 28) & 0xFu), sc, bi)));
    }
}

// 2-SG weight-shared Metal 4 MPP Q4_G64 BF16 GEMM (BN=32, BK=32, BM in {48, 64}):
// reads each weight tile once across up to BM rows with pure BF16 dequant precision.
// Caller guarantees X has padded headroom for ceil(M / BM) * BM rows.
template <int BM>
static inline void dmlx_prefill_gemm_q4_g64_sg2_bf16_impl(
    device bfloat *X,
    device const uint *W_q,
    device const bfloat *scales,
    device const bfloat *biases,
    device bfloat *Y,
    constant DmlxQmmParams &p,
    threadgroup bfloat *Bs,
    uint2 tgid,
    uint tid
) {
    constexpr int BN = 32;
    constexpr int BK = 32;
    const uint m0 = tgid.y * (uint)BM;
    const uint n0 = tgid.x * (uint)BN;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint K = p.K;
    const uint w_k = p.w_k_stride ? p.w_k_stride : K;
    const uint G = w_k >> 6u;
    const uint KW = w_k >> 3u;
    const uint n_steps = K >> 5u;

    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt0(
        Bs, dextents<int, 2>{BK, BN}, array<int, 2>{1, BK});
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt1(
        Bs + BN * BK, dextents<int, 2>{BK, BN}, array<int, 2>{1, BK});
    auto tB0 = bt0.template slice<BK, BN>(0, 0);
    auto tB1 = bt1.template slice<BK, BN>(0, 0);
    auto tA = tensor(X + (size_t)m0 * K, dextents<int, 2>{int(K), BM}, array<int, 2>{1, int(K)});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<2>> op;
    auto a0 = tA.template slice<BK, BM>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tB0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint wr = tid >> 1u;
    const uint wh = tid & 1u;
    const uint n_col = n0 + wr;
    const bool n_ok = (n_col < p.N);
    const uint n_row = p.w_row_off + n_col;
    device const uint *wr_base = n_ok ? (W_q + (size_t)n_row * KW) : W_q;
    device const bfloat *sc_base = n_ok ? (scales + (size_t)n_row * G) : scales;
    device const bfloat *bi_base = n_ok ? (biases + (size_t)n_row * G) : biases;
    threadgroup bfloat4 *bd0 = (threadgroup bfloat4 *)(Bs + wr * BK + wh * 16u);
    threadgroup bfloat4 *bd1 = (threadgroup bfloat4 *)(Bs + BN * BK + wr * BK + wh * 16u);

    uint2 wv = uint2(0u);
    float sc = 0.0f;
    float bi = 0.0f;
    uint cur_g = 0u;
    if (n_ok) {
        wv = *((device const uint2 *)(wr_base + wh * 2u));
        sc = float(sc_base[0]);
        bi = float(bi_base[0]);
    }
    for (uint s = 0u; s < n_steps; ++s) {
        threadgroup bfloat4 *bd_cur = (s & 1u) ? bd1 : bd0;
        if (n_ok) {
            dmlx_mpp_dequant_q4_16_bf16(wv, sc, bi, bd_cur);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) bd_cur[i] = bfloat4(bfloat(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint nxt = s + 1u;
        if (nxt < n_steps && n_ok) {
            const uint gn = nxt >> 1u;
            wv = *((device const uint2 *)(wr_base + gn * 8u + (nxt & 1u) * 4u + wh * 2u));
            if (gn != cur_g) {
                sc = float(sc_base[gn]);
                bi = float(bi_base[gn]);
                cur_g = gn;
            }
        }
        auto sa = tA.template slice<BK, BM>(int(s * BK), 0);
        if (s & 1u) op.run(sa, tB1, acc);
        else op.run(sa, tB0, acc);
    }

    const uint y_stride = p.y_stride ? p.y_stride : p.N;
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const uint row = m0 + uint(idx[1]);
        const uint col = n0 + uint(idx[0]);
        if (row < p.M && col < p.N) {
            Y[(size_t)row * y_stride + (p.y_col_off + col)] = bfloat(acc[i]);
        }
    }
}

kernel void dmlx_prefill_gemm_q4_g64_sg2_48x32_bf16(
    device bfloat *X             [[buffer(0)]],
    device const uint *W_q       [[buffer(1)]],
    device const bfloat *scales  [[buffer(2)]],
    device const bfloat *biases  [[buffer(3)]],
    device bfloat *Y             [[buffer(4)]],
    constant DmlxQmmParams &p    [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat Bs[2 * 32 * 32];
    dmlx_prefill_gemm_q4_g64_sg2_bf16_impl<48>(X, W_q, scales, biases, Y, p, Bs, tgid, tid);
}

kernel void dmlx_prefill_gemm_q4_g64_sg2_64x32_bf16(
    device bfloat *X             [[buffer(0)]],
    device const uint *W_q       [[buffer(1)]],
    device const bfloat *scales  [[buffer(2)]],
    device const bfloat *biases  [[buffer(3)]],
    device bfloat *Y             [[buffer(4)]],
    constant DmlxQmmParams &p    [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat Bs[2 * 32 * 32];
    dmlx_prefill_gemm_q4_g64_sg2_bf16_impl<64>(X, W_q, scales, biases, Y, p, Bs, tgid, tid);
}

static inline void dmlx_mpp_dequant_q4_16_half(
    const uint2 wv,
    const half sc,
    const half bi,
    threadgroup half4 *dst
) {
    const half2 sc2 = half2(sc), bi2 = half2(bi);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint w = (i == 0) ? wv.x : wv.y;
        const uint p0 = (w & 0x000Fu) | ((w << 12) & 0x000F0000u) | 0x64006400u;
        const uint w1 = w >> 8;
        const uint p1 = (w1 & 0x000Fu) | ((w1 << 12) & 0x000F0000u) | 0x64006400u;
        const uint w2 = w >> 16;
        const uint p2 = (w2 & 0x000Fu) | ((w2 << 12) & 0x000F0000u) | 0x64006400u;
        const uint w3 = w >> 24;
        const uint p3 = (w3 & 0x000Fu) | ((w3 << 12) & 0x000F0000u) | 0x64006400u;
        dst[2 * i + 0] = half4(
            fma(as_type<half2>(p0) - half2(1024.0h), sc2, bi2),
            fma(as_type<half2>(p1) - half2(1024.0h), sc2, bi2));
        dst[2 * i + 1] = half4(
            fma(as_type<half2>(p2) - half2(1024.0h), sc2, bi2),
            fma(as_type<half2>(p3) - half2(1024.0h), sc2, bi2));
    }
}

// 2-SG weight-shared Metal 4 MPP Q4_G64 FP16 GEMM (BM=64, BN=32, BK=32):
// avoids SG1 BM=64 register spills while covering M=49..64 in a single weight-read pass.
kernel void dmlx_prefill_gemm_q4_g64_sg2_64x32_f16(
    device half *X               [[buffer(0)]],
    device const uint *W_q       [[buffer(1)]],
    device const bfloat *scales  [[buffer(2)]],
    device const bfloat *biases  [[buffer(3)]],
    device void *Y_raw           [[buffer(4)]],
    constant DmlxQmmParams &p    [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 64, BN = 32, BK = 32;
    const uint m0 = tgid.y * (uint)BM;
    const uint n0 = tgid.x * (uint)BN;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint K = p.K, w_k = p.w_k_stride ? p.w_k_stride : K;
    const uint G = w_k >> 6u, KW = w_k >> 3u, n_steps = K >> 5u;
    threadgroup half Bs[2 * BN * BK];
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(Bs, dextents<int, 2>{BK, BN}, array<int, 2>{1, BK});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt1(Bs + BN * BK, dextents<int, 2>{BK, BN}, array<int, 2>{1, BK});
    auto tB0 = bt0.template slice<BK, BN>(0, 0);
    auto tB1 = bt1.template slice<BK, BN>(0, 0);
    auto tA = tensor(X + (size_t)m0 * K, dextents<int, 2>{int(K), BM}, array<int, 2>{1, int(K)});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<2>> op;
    auto a0 = tA.template slice<BK, BM>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tB0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint wr = tid >> 1u, wh = tid & 1u;
    const uint n_col = n0 + wr;
    const bool n_ok = (n_col < p.N);
    const uint n_row = p.w_row_off + n_col;
    device const uint *wr_base = n_ok ? (W_q + (size_t)n_row * KW) : W_q;
    device const bfloat *sc_base = n_ok ? (scales + (size_t)n_row * G) : scales;
    device const bfloat *bi_base = n_ok ? (biases + (size_t)n_row * G) : biases;
    threadgroup half4 *bd0 = (threadgroup half4 *)(Bs + wr * BK + wh * 16u);
    threadgroup half4 *bd1 = (threadgroup half4 *)(Bs + BN * BK + wr * BK + wh * 16u);

    uint2 wv = uint2(0u);
    half sc = half(0.0h), bi = half(0.0h);
    uint cur_g = 0u;
    if (n_ok) {
        wv = *((device const uint2 *)(wr_base + wh * 2u));
        sc = half(sc_base[0]);
        bi = half(bi_base[0]);
    }
    for (uint s = 0u; s < n_steps; ++s) {
        threadgroup half4 *bd_cur = (s & 1u) ? bd1 : bd0;
        if (n_ok) {
            dmlx_mpp_dequant_q4_16_half(wv, sc, bi, bd_cur);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) bd_cur[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint nxt = s + 1u;
        if (nxt < n_steps && n_ok) {
            const uint gn = nxt >> 1u;
            wv = *((device const uint2 *)(wr_base + gn * 8u + (nxt & 1u) * 4u + wh * 2u));
            if (gn != cur_g) {
                sc = half(sc_base[gn]);
                bi = half(bi_base[gn]);
                cur_g = gn;
            }
        }
        auto sa = tA.template slice<BK, BM>(int(s * BK), 0);
        if (s & 1u) op.run(sa, tB1, acc);
        else op.run(sa, tB0, acc);
    }

    const uint y_stride = p.y_stride ? p.y_stride : p.N;
    if ((p.out_is_f32 & 1u) != 0u) {
        device float *Yf = (device float *)Y_raw;
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const uint row = m0 + uint(idx[1]), col = n0 + uint(idx[0]);
            if (row < p.M && col < p.N) Yf[(size_t)row * y_stride + (p.y_col_off + col)] = acc[i];
        }
    } else {
        device bfloat *Yb = (device bfloat *)Y_raw;
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const uint row = m0 + uint(idx[1]), col = n0 + uint(idx[0]);
            if (row < p.M && col < p.N) Yb[(size_t)row * y_stride + (p.y_col_off + col)] = bfloat(acc[i]);
        }
    }
}

#define DMLX_DEFINE_Q4_SG1_MPP(SUFFIX, INTYPE, BM) \
kernel void dmlx_prefill_gemm_q4_g64_##SUFFIX##_m##BM( \
    device INTYPE *X             [[buffer(0)]], \
    device const uint *W_q       [[buffer(1)]], \
    device const bfloat *scales  [[buffer(2)]], \
    device const bfloat *biases  [[buffer(3)]], \
    device void *Y               [[buffer(4)]], \
    constant DmlxQmmParams &p    [[buffer(5)]], \
    uint2 tgid                   [[threadgroup_position_in_grid]], \
    uint tid                     [[thread_index_in_threadgroup]] \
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

// 4-SG Metal 4 MPP Q4_G64 Prefill GEMM (BM=64, BN=64, BK=64, 128 threads/TG, 16 KB double-buffered Bs).
// For long prefill (M >= 128), BM=64 cuts weight DRAM reads by 25% vs SG1 BM=48 and BK=64 halves
// K-loop iterations with branchless half2 nibble dequantization (zero scalar integer conversions).
template <typename InT>
static inline void dmlx_prefill_gemm_q4_g64_sg4_64x64_impl(
    device InT *X,
    device const uint *W_q,
    device const bfloat *scales,
    device const bfloat *biases,
    device void *Y_raw,
    constant DmlxQmmParams &p,
    threadgroup half *Bs_raw,
    uint2 tgid,
    uint tid
) {
    constexpr int BM = 64, BN = 64, BK = 64;
    const uint m0 = tgid.y * (uint)BM;
    const uint n0 = tgid.x * (uint)BN;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint K = p.K;
    const uint w_k = p.w_k_stride ? p.w_k_stride : K;
    const uint G = K >> 6u;
    const uint GW = w_k >> 6u;
    const uint KW = w_k >> 3u;
    const bool full_m = (m0 + (uint)BM <= p.M) || ((p.out_is_f32 & 2u) != 0u);

    threadgroup half *b0_ptr = Bs_raw;
    threadgroup half *b1_ptr = Bs_raw + BN * BK;

    using Shape = dextents<int, 2>;
    tensor<device InT, Shape, tensor_inline> tX(X, Shape(int(K), int(p.M)), array<int, 2>{1, int(K)});
    tensor<threadgroup half, Shape, tensor_inline> bt0(b0_ptr, Shape(BK, BN), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> bt1(b1_ptr, Shape(BK, BN), array<int, 2>{1, BK});
    auto tB0 = bt0.template slice<BK, BN>(0, 0);
    auto tB1 = bt1.template slice<BK, BN>(0, 0);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA_init = tensor(X + (size_t)m0 * K, dextents<int, 2>{int(K), BM}, array<int, 2>{1, int(K)});
    auto a0 = tA_init.template slice<BK, BM>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tB0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint r = tid >> 1u;
    const uint half_c = tid & 1u;
    const uint c = half_c * 32u;
    const uint n_col = n0 + r;
    const bool n_ok = n_col < p.N;
    const uint n_row = p.w_row_off + n_col;
    device const uint *wr_base = n_ok ? (W_q + (size_t)n_row * KW + (c >> 3u)) : W_q;
    device const bfloat *sc_base = n_ok ? (scales + (size_t)n_row * GW) : scales;
    device const bfloat *bi_base = n_ok ? (biases + (size_t)n_row * GW) : biases;
    threadgroup half4 *bd0 = (threadgroup half4 *)(b0_ptr + r * BK + c);
    threadgroup half4 *bd1 = (threadgroup half4 *)(b1_ptr + r * BK + c);

    // Preload group 0 into Bs[0]
    if (n_ok) {
        const uint4 wv = *((device const uint4 *)wr_base);
        dmlx_mpp_dequant_q4_32_half(wv, half(sc_base[0]), half(bi_base[0]), bd0);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) bd0[i] = half4(0.0h);
    }

    if (full_m) {
        auto tA = tensor(X + (size_t)m0 * K, dextents<int, 2>{int(K), BM}, array<int, 2>{1, int(K)});
        for (uint g = 0u; g < G; ++g) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint gn = g + 1u;
            if (gn < G) {
                threadgroup half4 *bd_nxt = (gn & 1u) ? bd1 : bd0;
                if (n_ok) {
                    const uint4 wv = *((device const uint4 *)(wr_base + gn * 8u));
                    dmlx_mpp_dequant_q4_32_half(wv, half(sc_base[gn]), half(bi_base[gn]), bd_nxt);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) bd_nxt[i] = half4(0.0h);
                }
            }
            auto sa = tA.template slice<BK, BM>(int(g * 64u), 0);
            if (g & 1u) op.run(sa, tB1, acc);
            else op.run(sa, tB0, acc);
        }
    } else {
        for (uint g = 0u; g < G; ++g) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint gn = g + 1u;
            if (gn < G) {
                threadgroup half4 *bd_nxt = (gn & 1u) ? bd1 : bd0;
                if (n_ok) {
                    const uint4 wv = *((device const uint4 *)(wr_base + gn * 8u));
                    dmlx_mpp_dequant_q4_32_half(wv, half(sc_base[gn]), half(bi_base[gn]), bd_nxt);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) bd_nxt[i] = half4(0.0h);
                }
            }
            auto sa = tX.slice(int(g * 64u), int(m0));
            if (g & 1u) op.run(sa, tB1, acc);
            else op.run(sa, tB0, acc);
        }
    }

    const uint y_stride = p.y_stride ? p.y_stride : p.N;
    if ((p.out_is_f32 & 1u) != 0u) {
        device float *Yf = (device float *)Y_raw;
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const uint row = m0 + uint(idx[1]), col = n0 + uint(idx[0]);
            if (row < p.M && col < p.N) Yf[(size_t)row * y_stride + (p.y_col_off + col)] = acc[i];
        }
    } else {
        device bfloat *Yb = (device bfloat *)Y_raw;
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const uint row = m0 + uint(idx[1]), col = n0 + uint(idx[0]);
            if (row < p.M && col < p.N) Yb[(size_t)row * y_stride + (p.y_col_off + col)] = bfloat(acc[i]);
        }
    }
}

kernel void dmlx_prefill_gemm_q4_g64_sg4_64x64_f16(
    device half *X               [[buffer(0)]],
    device const uint *W_q       [[buffer(1)]],
    device const bfloat *scales  [[buffer(2)]],
    device const bfloat *biases  [[buffer(3)]],
    device void *Y               [[buffer(4)]],
    constant DmlxQmmParams &p    [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    threadgroup half Bs[2 * 64 * 64];
    dmlx_prefill_gemm_q4_g64_sg4_64x64_impl<half>(X, W_q, scales, biases, Y, p, Bs, tgid, tid);
}

kernel void dmlx_prefill_gemm_q4_g64_sg4_64x64_bf16(
    device bfloat *X             [[buffer(0)]],
    device const uint *W_q       [[buffer(1)]],
    device const bfloat *scales  [[buffer(2)]],
    device const bfloat *biases  [[buffer(3)]],
    device void *Y               [[buffer(4)]],
    constant DmlxQmmParams &p    [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    threadgroup half Bs[2 * 64 * 64];
    dmlx_prefill_gemm_q4_g64_sg4_64x64_impl<bfloat>(X, W_q, scales, biases, Y, p, Bs, tgid, tid);
}

// ---------------------------------------------------------------------------
// I3: Metal 4 MPP Split-K (SK in 2..4) Q4_G64 GEMM for K > 4096 (M=17..96)
// Eliminates wave quantization when N/64 * M/32 < GPU core count.
// ---------------------------------------------------------------------------
struct DmlxSplitKParams {
    uint M;
    uint N;
    uint K;
    uint split_k;
    uint out_is_f32;
    uint y_stride;
    uint w_row_off;
    uint y_col_off;
    uint w_k_stride;
    uint _pad;
};

template <typename InT>
static inline void dmlx_prefill_gemm_q4_g64_mpp_splitk_impl(
    device InT *X,
    device const uint *W_q,
    device const bfloat *scales,
    device const bfloat *biases,
    device float *partials,
    constant DmlxSplitKParams &p,
    threadgroup half *Bs_raw,
    uint3 tgid,
    uint tid
) {
    constexpr int BM = 32, BN = 64, BK = 64;
    const uint m0 = tgid.y * (uint)BM;
    const uint n0 = tgid.x * (uint)BN;
    const uint sk = tgid.z;
    if (m0 >= p.M || n0 >= p.N || sk >= p.split_k) return;

    const uint K = p.K;
    const uint w_k = p.w_k_stride ? p.w_k_stride : K;
    const uint G = K >> 6u;
    const uint GW = w_k >> 6u;
    const uint KW = w_k >> 3u;
    const uint g_per_sk = (G + p.split_k - 1u) / p.split_k;
    const uint g_start = sk * g_per_sk;
    const uint g_end = min(G, g_start + g_per_sk);
    const bool full_m = (m0 + (uint)BM <= p.M) || ((p.out_is_f32 & 2u) != 0u);

    threadgroup half *b0_ptr = Bs_raw;
    threadgroup half *b1_ptr = Bs_raw + BN * BK;

    using Shape = dextents<int, 2>;
    tensor<device InT, Shape, tensor_inline> tX(X, Shape(int(K), int(p.M)), array<int, 2>{1, int(K)});
    tensor<threadgroup half, Shape, tensor_inline> bt0(b0_ptr, Shape(BK, BN), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> bt1(b1_ptr, Shape(BK, BN), array<int, 2>{1, BK});
    auto tB0 = bt0.template slice<BK, BN>(0, 0);
    auto tB1 = bt1.template slice<BK, BN>(0, 0);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA_init = tensor(X + (size_t)m0 * K, dextents<int, 2>{int(K), BM}, array<int, 2>{1, int(K)});
    auto a0 = tA_init.template slice<BK, BM>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tB0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    if (g_start < g_end) {
        const uint r = tid >> 1u;
        const uint half_c = tid & 1u;
        const uint c = half_c * 32u;
        const uint n_col = n0 + r;
        const bool n_ok = n_col < p.N;
        const uint n_row = p.w_row_off + n_col;
        device const uint *wr_base = n_ok ? (W_q + (size_t)n_row * KW + (c >> 3u)) : W_q;
        device const bfloat *sc_base = n_ok ? (scales + (size_t)n_row * GW) : scales;
        device const bfloat *bi_base = n_ok ? (biases + (size_t)n_row * GW) : biases;
        threadgroup half4 *bd0 = (threadgroup half4 *)(b0_ptr + r * BK + c);
        threadgroup half4 *bd1 = (threadgroup half4 *)(b1_ptr + r * BK + c);

        if (n_ok) {
            const uint4 wv = *((device const uint4 *)(wr_base + g_start * 8u));
            dmlx_mpp_dequant_q4_32_half(wv, half(sc_base[g_start]), half(bi_base[g_start]), bd0);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) bd0[i] = half4(0.0h);
        }

        const uint steps = g_end - g_start;
        if (full_m) {
            auto tA = tensor(X + (size_t)m0 * K, dextents<int, 2>{int(K), BM}, array<int, 2>{1, int(K)});
            for (uint s = 0u; s < steps; ++s) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint sn = s + 1u;
                if (sn < steps) {
                    const uint gn = g_start + sn;
                    threadgroup half4 *bd_nxt = (sn & 1u) ? bd1 : bd0;
                    if (n_ok) {
                        const uint4 wv = *((device const uint4 *)(wr_base + gn * 8u));
                        dmlx_mpp_dequant_q4_32_half(wv, half(sc_base[gn]), half(bi_base[gn]), bd_nxt);
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) bd_nxt[i] = half4(0.0h);
                    }
                }
                auto sa = tA.template slice<BK, BM>(int((g_start + s) * 64u), 0);
                if (s & 1u) op.run(sa, tB1, acc);
                else op.run(sa, tB0, acc);
            }
        } else {
            for (uint s = 0u; s < steps; ++s) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint sn = s + 1u;
                if (sn < steps) {
                    const uint gn = g_start + sn;
                    threadgroup half4 *bd_nxt = (sn & 1u) ? bd1 : bd0;
                    if (n_ok) {
                        const uint4 wv = *((device const uint4 *)(wr_base + gn * 8u));
                        dmlx_mpp_dequant_q4_32_half(wv, half(sc_base[gn]), half(bi_base[gn]), bd_nxt);
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) bd_nxt[i] = half4(0.0h);
                    }
                }
                auto sa = tX.slice(int((g_start + s) * 64u), int(m0));
                if (s & 1u) op.run(sa, tB1, acc);
                else op.run(sa, tB0, acc);
            }
        }
    }

    const size_t slice_off = (size_t)sk * (size_t)p.M * (size_t)p.N;
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const uint row = m0 + uint(idx[1]), col = n0 + uint(idx[0]);
        if (row < p.M && col < p.N) partials[slice_off + (size_t)row * p.N + col] = acc[i];
    }
}

kernel void dmlx_prefill_gemm_q4_g64_mpp_splitk_f16(
    device half *X                [[buffer(0)]],
    device const uint *W_q        [[buffer(1)]],
    device const bfloat *scales   [[buffer(2)]],
    device const bfloat *biases   [[buffer(3)]],
    device float *partials        [[buffer(4)]],
    constant DmlxSplitKParams &p  [[buffer(5)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    threadgroup half Bs[2 * 64 * 64];
    dmlx_prefill_gemm_q4_g64_mpp_splitk_impl<half>(X, W_q, scales, biases, partials, p, Bs, tgid, tid);
}

kernel void dmlx_prefill_gemm_q4_g64_mpp_splitk_bf16(
    device bfloat *X              [[buffer(0)]],
    device const uint *W_q        [[buffer(1)]],
    device const bfloat *scales   [[buffer(2)]],
    device const bfloat *biases   [[buffer(3)]],
    device float *partials        [[buffer(4)]],
    constant DmlxSplitKParams &p  [[buffer(5)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    threadgroup half Bs[2 * 64 * 64];
    dmlx_prefill_gemm_q4_g64_mpp_splitk_impl<bfloat>(X, W_q, scales, biases, partials, p, Bs, tgid, tid);
}

kernel void dmlx_prefill_gemm_splitk_reduce(
    device const float *partials [[buffer(0)]],
    device void *Y_raw           [[buffer(1)]],
    constant DmlxSplitKParams &p [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    const uint col = gid.x;
    const uint row = gid.y;
    if (row >= p.M || col >= p.N) return;
    const size_t plane = (size_t)p.M * (size_t)p.N;
    const size_t elem = (size_t)row * p.N + col;
    float acc = 0.0f;
    for (uint sk = 0u; sk < p.split_k; ++sk) {
        acc += partials[(size_t)sk * plane + elem];
    }
    const uint y_stride = p.y_stride ? p.y_stride : p.N;
    if ((p.out_is_f32 & 1u) != 0u) {
        ((device float *)Y_raw)[(size_t)row * y_stride + (p.y_col_off + col)] = acc;
    } else {
        ((device bfloat *)Y_raw)[(size_t)row * y_stride + (p.y_col_off + col)] = bfloat(acc);
    }
}

// ---------------------------------------------------------------------------
// I3: Dense Fused Gated MLP (SwiGLU / GeGLU) Metal 4 MPP for M > 96
// Reads X directly via device tensor (zero As TG staging) and computes Gate+Up
// in registers (BM=64, BN=32, BK=64, 4 SGs, 16 KB double-buffered Bg+Bu).
// ---------------------------------------------------------------------------
struct DmlxSwiGluParamsMpp {
    uint M;
    uint N;
    uint K;
    uint out_is_f16;
};

static inline float dmlx_mpp_gelu_tanh(float x) {
    const float c = clamp(0.7978845608028654f * (x + 0.044715f * x * x * x), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + tanh(c));
}

template <typename InT, bool IS_GEGLU>
static inline void dmlx_prefill_gated_q4_g64_sg4_mpp_impl(
    device InT *X,
    device const uint *GW_q,
    device const bfloat *GS,
    device const bfloat *GB,
    device const uint *UW_q,
    device const bfloat *US,
    device const bfloat *UB,
    device void *Y_raw,
    constant DmlxSwiGluParamsMpp &p,
    threadgroup half *Bs_raw,
    uint2 tgid,
    uint tid
) {
    constexpr int BM = 64, BN = 32, BK = 64;
    const uint m0 = tgid.y * (uint)BM;
    const uint n0 = tgid.x * (uint)BN;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint K = p.K;
    const uint G = K >> 6u;
    const uint KW = K >> 3u;
    const bool full_m = (m0 + (uint)BM <= p.M);

    // 4 slabs of 32*64 halves (4 KB each = 16 KB total): [bg0, bu0, bg1, bu1]
    threadgroup half *bg0 = Bs_raw + 0 * (BN * BK);
    threadgroup half *bu0 = Bs_raw + 1 * (BN * BK);
    threadgroup half *bg1 = Bs_raw + 2 * (BN * BK);
    threadgroup half *bu1 = Bs_raw + 3 * (BN * BK);

    using Shape = dextents<int, 2>;
    tensor<device InT, Shape, tensor_inline> tX(X, Shape(int(K), int(p.M)), array<int, 2>{1, int(K)});
    tensor<threadgroup half, Shape, tensor_inline> tg0(bg0, Shape(BK, BN), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> tu0(bu0, Shape(BK, BN), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> tg1(bg1, Shape(BK, BN), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> tu1(bu1, Shape(BK, BN), array<int, 2>{1, BK});
    auto tBg0 = tg0.template slice<BK, BN>(0, 0);
    auto tBu0 = tu0.template slice<BK, BN>(0, 0);
    auto tBg1 = tg1.template slice<BK, BN>(0, 0);
    auto tBu1 = tu1.template slice<BK, BN>(0, 0);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA_init = tensor(X + (size_t)m0 * K, dextents<int, 2>{int(K), BM}, array<int, 2>{1, int(K)});
    auto a0 = tA_init.template slice<BK, BM>(0, 0);
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tBg0), float>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tBu0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
        acc_g[i] = 0.0f;
        acc_u[i] = 0.0f;
    }

    // 128 threads cover 32 rows x 2 matrices (gate/up) x 2 K-halves (32 elems each) = 128 chunks of 32 elems!
    const uint is_up = tid >> 6u;
    const uint rem = tid & 63u;
    const uint r = rem >> 1u;
    const uint c = (rem & 1u) * 32u;
    const uint n_col = n0 + r;
    const bool n_ok = n_col < p.N;
    device const uint *wr_base = n_ok ? ((is_up ? UW_q : GW_q) + (size_t)n_col * KW + (c >> 3u)) : GW_q;
    device const bfloat *sc_base = n_ok ? ((is_up ? US : GS) + (size_t)n_col * G) : GS;
    device const bfloat *bi_base = n_ok ? ((is_up ? UB : GB) + (size_t)n_col * G) : GB;
    threadgroup half4 *bd0 = (threadgroup half4 *)((is_up ? bu0 : bg0) + r * BK + c);
    threadgroup half4 *bd1 = (threadgroup half4 *)((is_up ? bu1 : bg1) + r * BK + c);

    if (n_ok) {
        const uint4 wv = *((device const uint4 *)wr_base);
        dmlx_mpp_dequant_q4_32_half(wv, half(sc_base[0]), half(bi_base[0]), bd0);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) bd0[i] = half4(0.0h);
    }

    if (full_m) {
        auto tA = tensor(X + (size_t)m0 * K, dextents<int, 2>{int(K), BM}, array<int, 2>{1, int(K)});
        for (uint g = 0u; g < G; ++g) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint gn = g + 1u;
            if (gn < G) {
                threadgroup half4 *bd_nxt = (gn & 1u) ? bd1 : bd0;
                if (n_ok) {
                    const uint4 wv = *((device const uint4 *)(wr_base + gn * 8u));
                    dmlx_mpp_dequant_q4_32_half(wv, half(sc_base[gn]), half(bi_base[gn]), bd_nxt);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) bd_nxt[i] = half4(0.0h);
                }
            }
            auto sa = tA.template slice<BK, BM>(int(g * 64u), 0);
            if (g & 1u) {
                op.run(sa, tBg1, acc_g);
                op.run(sa, tBu1, acc_u);
            } else {
                op.run(sa, tBg0, acc_g);
                op.run(sa, tBu0, acc_u);
            }
        }
    } else {
        for (uint g = 0u; g < G; ++g) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint gn = g + 1u;
            if (gn < G) {
                threadgroup half4 *bd_nxt = (gn & 1u) ? bd1 : bd0;
                if (n_ok) {
                    const uint4 wv = *((device const uint4 *)(wr_base + gn * 8u));
                    dmlx_mpp_dequant_q4_32_half(wv, half(sc_base[gn]), half(bi_base[gn]), bd_nxt);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) bd_nxt[i] = half4(0.0h);
                }
            }
            auto sa = tX.slice(int(g * 64u), int(m0));
            if (g & 1u) {
                op.run(sa, tBg1, acc_g);
                op.run(sa, tBu1, acc_u);
            } else {
                op.run(sa, tBg0, acc_g);
                op.run(sa, tBu0, acc_u);
            }
        }
    }

    if (p.out_is_f16 != 0u) {
        device half *Yh = (device half *)Y_raw;
        #pragma unroll
        for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
            if (!acc_g.is_valid_element(i)) continue;
            auto idx = acc_g.get_multidimensional_index(i);
            const uint row = m0 + uint(idx[1]), col = n0 + uint(idx[0]);
            if (row < p.M && col < p.N) {
                const float gv = acc_g[i];
                const float act = IS_GEGLU ? dmlx_mpp_gelu_tanh(gv) : (gv / (1.0f + exp(-gv)));
                Yh[(size_t)row * p.N + col] = half(act * acc_u[i]);
            }
        }
    } else {
        device bfloat *Yb = (device bfloat *)Y_raw;
        #pragma unroll
        for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
            if (!acc_g.is_valid_element(i)) continue;
            auto idx = acc_g.get_multidimensional_index(i);
            const uint row = m0 + uint(idx[1]), col = n0 + uint(idx[0]);
            if (row < p.M && col < p.N) {
                const float gv = acc_g[i];
                const float act = IS_GEGLU ? dmlx_mpp_gelu_tanh(gv) : (gv / (1.0f + exp(-gv)));
                Yb[(size_t)row * p.N + col] = bfloat(act * acc_u[i]);
            }
        }
    }
}

#define DMLX_DEFINE_GATED_MPP(NAME, INTYPE, IS_GEGLU) \
kernel void NAME( \
    device INTYPE *X                 [[buffer(0)]], \
    device const uint *GW_q          [[buffer(1)]], \
    device const bfloat *GS          [[buffer(2)]], \
    device const bfloat *GB          [[buffer(3)]], \
    device const uint *UW_q          [[buffer(4)]], \
    device const bfloat *US          [[buffer(5)]], \
    device const bfloat *UB          [[buffer(6)]], \
    device void *Y_raw               [[buffer(7)]], \
    constant DmlxSwiGluParamsMpp &p  [[buffer(8)]], \
    uint2 tgid                       [[threadgroup_position_in_grid]], \
    uint tid                         [[thread_index_in_threadgroup]] \
) { \
    threadgroup half Bs[4 * 32 * 64]; \
    dmlx_prefill_gated_q4_g64_sg4_mpp_impl<INTYPE, IS_GEGLU>(X, GW_q, GS, GB, UW_q, US, UB, Y_raw, p, Bs, tgid, tid); \
}

DMLX_DEFINE_GATED_MPP(dmlx_prefill_swiglu_q4_g64_sg4_mpp_f16,  half,   false)
DMLX_DEFINE_GATED_MPP(dmlx_prefill_swiglu_q4_g64_sg4_mpp_bf16, bfloat, false)
DMLX_DEFINE_GATED_MPP(dmlx_prefill_geglu_q4_g64_sg4_mpp_f16,   half,   true)
DMLX_DEFINE_GATED_MPP(dmlx_prefill_geglu_q4_g64_sg4_mpp_bf16,  bfloat, true)
#undef DMLX_DEFINE_GATED_MPP

// ---------------------------------------------------------------------------
// I3: Grouped MoE Q4_G64 GEMM + Fused SwiGLU/GeGLU Epilogue in Metal 4 MPP
// Double-buffered BK=64 weight staging with hardware MPP tensor ops (M5/M6 NAX ready).
// ---------------------------------------------------------------------------
struct DmlxGatherQmmParamsMpp {
    uint num_tiles;
    uint N;
    uint K;
    uint out_is_f32;
};

struct DmlxGatherGatedParamsMpp {
    uint num_tiles;
    uint N;           // intermediate_size per half (gate and up each have N rows per expert)
    uint K;
    uint act_kind;    // 0 = SwiGLU, 1 = GeGLU
    uint out_is_f16;
    uint is_stacked_gu; // 1 = W_gate holds [E, 2*N, K] stacked [gate; up]; 0 = separate UW/US/UB
    uint _pad0;
    uint _pad1;
};

struct DmlxExpertTileMpp {
    uint expert_id;
    uint row_start;
    uint row_count; // 1..64
    uint _pad;
};

kernel void dmlx_prefill_gather_qmm_q4_g64_mpp(
    const device bfloat *X                  [[buffer(0)]],
    const device uint *W_q                  [[buffer(1)]],
    const device bfloat *scales             [[buffer(2)]],
    const device bfloat *biases             [[buffer(3)]],
    const device DmlxExpertTileMpp *tiles   [[buffer(4)]],
    const device uint *sorted_src_rows      [[buffer(5)]],
    const device uint *sorted_dst_rows      [[buffer(6)]],
    device void *Y_raw                      [[buffer(7)]],
    constant DmlxGatherQmmParamsMpp &p      [[buffer(8)]],
    uint2 tgid                              [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]]
) {
    if (tgid.y >= p.num_tiles) return;
    const DmlxExpertTileMpp tile = tiles[tgid.y];
    constexpr int BM = 64, BN = 64, BK = 64;
    const uint n0 = tgid.x * (uint)BN;
    if (n0 >= p.N || tile.row_count == 0u) return;

    const uint K = p.K;
    const uint G = K >> 6u;
    const uint KW = K >> 3u;
    const size_t exp_w_off = (size_t)tile.expert_id * (size_t)p.N * KW;
    const size_t exp_sb_off = (size_t)tile.expert_id * (size_t)p.N * G;

    threadgroup half As[BM * BK];
    threadgroup half Bs[2 * BN * BK];
    threadgroup uint tg_src[BM];
    if (tid < (uint)BM) {
        tg_src[tid] = (tid < tile.row_count) ? sorted_src_rows[tile.row_start + tid] : 0u;
    }

    using Shape = dextents<int, 2>;
    tensor<threadgroup half, Shape, tensor_inline> at(As, Shape(BK, BM), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> bt0(Bs, Shape(BK, BN), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> bt1(Bs + BN * BK, Shape(BK, BN), array<int, 2>{1, BK});
    auto tA = at.template slice<BK, BM>(0, 0);
    auto tB0 = bt0.template slice<BK, BN>(0, 0);
    auto tB1 = bt1.template slice<BK, BN>(0, 0);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint r = tid >> 1u;
    const uint c = (tid & 1u) * 32u;
    const uint n_col = n0 + r;
    const bool n_ok = n_col < p.N;
    device const uint *wr_base = n_ok ? (W_q + exp_w_off + (size_t)n_col * KW + (c >> 3u)) : W_q;
    device const bfloat *sc_base = n_ok ? (scales + exp_sb_off + (size_t)n_col * G) : scales;
    device const bfloat *bi_base = n_ok ? (biases + exp_sb_off + (size_t)n_col * G) : biases;
    threadgroup half4 *bd0 = (threadgroup half4 *)(Bs + r * BK + c);
    threadgroup half4 *bd1 = (threadgroup half4 *)(Bs + BN * BK + r * BK + c);

    if (n_ok) {
        const uint4 wv = *((device const uint4 *)wr_base);
        dmlx_mpp_dequant_q4_32_half(wv, half(sc_base[0]), half(bi_base[0]), bd0);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) bd0[i] = half4(0.0h);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint src_r = tg_src[r];
    const bool a_ok = r < tile.row_count;
    threadgroup half4 *ad = (threadgroup half4 *)(As + r * BK + c);

    for (uint g = 0u; g < G; ++g) {
        if (a_ok) {
            const device bfloat4 *xs = (const device bfloat4 *)(X + (size_t)src_r * K + g * 64u + c);
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const bfloat4 tv = xs[v];
                ad[v] = half4(half(tv[0]), half(tv[1]), half(tv[2]), half(tv[3]));
            }
        } else {
            #pragma unroll
            for (int v = 0; v < 8; ++v) ad[v] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint gn = g + 1u;
        if (gn < G) {
            threadgroup half4 *bd_nxt = (gn & 1u) ? bd1 : bd0;
            if (n_ok) {
                const uint4 wv = *((device const uint4 *)(wr_base + gn * 8u));
                dmlx_mpp_dequant_q4_32_half(wv, half(sc_base[gn]), half(bi_base[gn]), bd_nxt);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) bd_nxt[i] = half4(0.0h);
            }
        }
        if (g & 1u) op.run(tA, tB1, acc);
        else op.run(tA, tB0, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.out_is_f32 != 0u) {
        device float *Yf = (device float *)Y_raw;
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const uint lr = uint(idx[1]), col = n0 + uint(idx[0]);
            if (lr < tile.row_count && col < p.N) {
                const uint dr = sorted_dst_rows[tile.row_start + lr];
                Yf[(size_t)dr * p.N + col] = acc[i];
            }
        }
    } else {
        device bfloat *Yb = (device bfloat *)Y_raw;
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const uint lr = uint(idx[1]), col = n0 + uint(idx[0]);
            if (lr < tile.row_count && col < p.N) {
                const uint dr = sorted_dst_rows[tile.row_start + lr];
                Yb[(size_t)dr * p.N + col] = bfloat(acc[i]);
            }
        }
    }
}

kernel void dmlx_prefill_gather_gated_qmm_q4_g64_mpp(
    const device bfloat *X                  [[buffer(0)]],
    const device uint *GW_q                 [[buffer(1)]],
    const device bfloat *GS                 [[buffer(2)]],
    const device bfloat *GB                 [[buffer(3)]],
    const device uint *UW_q                 [[buffer(4)]],
    const device bfloat *US                 [[buffer(5)]],
    const device bfloat *UB                 [[buffer(6)]],
    const device DmlxExpertTileMpp *tiles   [[buffer(7)]],
    const device uint *sorted_src_rows      [[buffer(8)]],
    const device uint *sorted_dst_rows      [[buffer(9)]],
    device void *Y_raw                      [[buffer(10)]],
    constant DmlxGatherGatedParamsMpp &p    [[buffer(11)]],
    uint2 tgid                              [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]]
) {
    if (tgid.y >= p.num_tiles) return;
    const DmlxExpertTileMpp tile = tiles[tgid.y];
    constexpr int BM = 64, BN = 32, BK = 64;
    const uint n0 = tgid.x * (uint)BN;
    if (n0 >= p.N || tile.row_count == 0u) return;

    const uint K = p.K;
    const uint G = K >> 6u;
    const uint KW = K >> 3u;
    const uint exp_rows = p.is_stacked_gu ? (2u * p.N) : p.N;
    const size_t exp_w_off = (size_t)tile.expert_id * (size_t)exp_rows * KW;
    const size_t exp_sb_off = (size_t)tile.expert_id * (size_t)exp_rows * G;

    threadgroup half As[BM * BK];
    threadgroup half Bs[4 * BN * BK];
    threadgroup uint tg_src[BM];
    if (tid < (uint)BM) {
        tg_src[tid] = (tid < tile.row_count) ? sorted_src_rows[tile.row_start + tid] : 0u;
    }

    threadgroup half *bg0 = Bs + 0 * (BN * BK);
    threadgroup half *bu0 = Bs + 1 * (BN * BK);
    threadgroup half *bg1 = Bs + 2 * (BN * BK);
    threadgroup half *bu1 = Bs + 3 * (BN * BK);

    using Shape = dextents<int, 2>;
    tensor<threadgroup half, Shape, tensor_inline> at(As, Shape(BK, BM), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> tg0(bg0, Shape(BK, BN), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> tu0(bu0, Shape(BK, BN), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> tg1(bg1, Shape(BK, BN), array<int, 2>{1, BK});
    tensor<threadgroup half, Shape, tensor_inline> tu1(bu1, Shape(BK, BN), array<int, 2>{1, BK});
    auto tA = at.template slice<BK, BM>(0, 0);
    auto tBg0 = tg0.template slice<BK, BN>(0, 0);
    auto tBu0 = tu0.template slice<BK, BN>(0, 0);
    auto tBg1 = tg1.template slice<BK, BN>(0, 0);
    auto tBu1 = tu1.template slice<BK, BN>(0, 0);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBg0), float>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBu0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
        acc_g[i] = 0.0f;
        acc_u[i] = 0.0f;
    }

    const uint is_up = tid >> 6u;
    const uint rem = tid & 63u;
    const uint rb = rem >> 1u;
    const uint cb = (rem & 1u) * 32u;
    const uint n_col = n0 + rb;
    const bool n_ok = n_col < p.N;
    const uint row_in_exp = (is_up && p.is_stacked_gu) ? (p.N + n_col) : n_col;
    const device uint *w_src = (is_up && !p.is_stacked_gu) ? UW_q : GW_q;
    const device bfloat *s_src = (is_up && !p.is_stacked_gu) ? US : GS;
    const device bfloat *b_src = (is_up && !p.is_stacked_gu) ? UB : GB;
    device const uint *wr_base = n_ok ? (w_src + exp_w_off + (size_t)row_in_exp * KW + (cb >> 3u)) : GW_q;
    device const bfloat *sc_base = n_ok ? (s_src + exp_sb_off + (size_t)row_in_exp * G) : GS;
    device const bfloat *bi_base = n_ok ? (b_src + exp_sb_off + (size_t)row_in_exp * G) : GB;
    threadgroup half4 *bd0 = (threadgroup half4 *)((is_up ? bu0 : bg0) + rb * BK + cb);
    threadgroup half4 *bd1 = (threadgroup half4 *)((is_up ? bu1 : bg1) + rb * BK + cb);

    if (n_ok) {
        const uint4 wv = *((device const uint4 *)wr_base);
        dmlx_mpp_dequant_q4_32_half(wv, half(sc_base[0]), half(bi_base[0]), bd0);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) bd0[i] = half4(0.0h);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint ra = tid >> 1u;
    const uint ca = (tid & 1u) * 32u;
    const uint src_r = tg_src[ra];
    const bool a_ok = ra < tile.row_count;
    threadgroup half4 *ad = (threadgroup half4 *)(As + ra * BK + ca);

    for (uint g = 0u; g < G; ++g) {
        if (a_ok) {
            const device bfloat4 *xs = (const device bfloat4 *)(X + (size_t)src_r * K + g * 64u + ca);
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const bfloat4 tv = xs[v];
                ad[v] = half4(half(tv[0]), half(tv[1]), half(tv[2]), half(tv[3]));
            }
        } else {
            #pragma unroll
            for (int v = 0; v < 8; ++v) ad[v] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint gn = g + 1u;
        if (gn < G) {
            threadgroup half4 *bd_nxt = (gn & 1u) ? bd1 : bd0;
            if (n_ok) {
                const uint4 wv = *((device const uint4 *)(wr_base + gn * 8u));
                dmlx_mpp_dequant_q4_32_half(wv, half(sc_base[gn]), half(bi_base[gn]), bd_nxt);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) bd_nxt[i] = half4(0.0h);
            }
        }
        if (g & 1u) {
            op.run(tA, tBg1, acc_g);
            op.run(tA, tBu1, acc_u);
        } else {
            op.run(tA, tBg0, acc_g);
            op.run(tA, tBu0, acc_u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool is_geglu = (p.act_kind != 0u);
    if (p.out_is_f16 != 0u) {
        device half *Yh = (device half *)Y_raw;
        #pragma unroll
        for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
            if (!acc_g.is_valid_element(i)) continue;
            auto idx = acc_g.get_multidimensional_index(i);
            const uint lr = uint(idx[1]), col = n0 + uint(idx[0]);
            if (lr < tile.row_count && col < p.N) {
                const uint dr = sorted_dst_rows[tile.row_start + lr];
                const float gv = acc_g[i];
                const float act = is_geglu ? dmlx_mpp_gelu_tanh(gv) : (gv / (1.0f + exp(-gv)));
                Yh[(size_t)dr * p.N + col] = half(act * acc_u[i]);
            }
        }
    } else {
        device bfloat *Yb = (device bfloat *)Y_raw;
        #pragma unroll
        for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
            if (!acc_g.is_valid_element(i)) continue;
            auto idx = acc_g.get_multidimensional_index(i);
            const uint lr = uint(idx[1]), col = n0 + uint(idx[0]);
            if (lr < tile.row_count && col < p.N) {
                const uint dr = sorted_dst_rows[tile.row_start + lr];
                const float gv = acc_g[i];
                const float act = is_geglu ? dmlx_mpp_gelu_tanh(gv) : (gv / (1.0f + exp(-gv)));
                Yb[(size_t)dr * p.N + col] = bfloat(act * acc_u[i]);
            }
        }
    }
}
