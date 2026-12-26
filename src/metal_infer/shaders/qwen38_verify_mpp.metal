#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct MppQ4Params { uint M, K, N; };

// Zero-repack Q4 -> threadgroup half Bs[64*64] (8 KB) + Metal 4.0 matmul2d (6.0 TFLOPS on M4 Pro).
// A must be padded with at least 64 extra rows to keep tA.slice<64, 64> in-bounds on tail tiles.
kernel void q38_qmm_mpp_bm64_bn64(
    device const half *A         [[buffer(0)]],
    device const uint *w_q       [[buffer(1)]],
    device const bfloat *scales  [[buffer(2)]],
    device const bfloat *biases  [[buffer(3)]],
    device bfloat *Y             [[buffer(4)]],
    constant MppQ4Params &p      [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 64, BN = 64, BK = 64;
    const uint m0 = tgid.y * BM, n0 = tgid.x * BN, K = p.K;
    const uint G = K / 64u, KW = K / 8u;

    threadgroup half Bs[2][BN * BK];

    auto tA = tensor(const_cast<device half *>(A + (size_t)m0 * K),
                     dextents<int, 2>{int(K), BM}, array<int, 2>{1, int(K)});
    auto tB0 = tensor(Bs[0], dextents<int, 2>{BK, BN}, array<int, 2>{1, BK});
    auto tB1 = tensor(Bs[1], dextents<int, 2>{BK, BN}, array<int, 2>{1, BK});

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto a0 = tA.slice<BK, BM>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a0), decltype(tB0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint r = tid >> 1;
    const uint c = (tid & 1u) * 32u;
    const uint n_row = n0 + r;
    const bool n_ok = n_row < p.N;
    device const uint *wr_base = w_q + (size_t)n_row * KW + (c >> 3);
    device const bfloat *sc_base = scales + (size_t)n_row * G;
    device const bfloat *bi_base = biases + (size_t)n_row * G;
    threadgroup half4 *bd0 = (threadgroup half4 *)(Bs[0] + r * BK + c);
    threadgroup half4 *bd1 = (threadgroup half4 *)(Bs[1] + r * BK + c);

    // Preload g = 0 into Bs[0] using branchless half2 nibble unpack
    if (n_ok) {
        const uint4 wv = *((device const uint4 *)(wr_base));
        const half2 sc2 = half2(half(sc_base[0]));
        const half2 bi2 = half2(half(bi_base[0]));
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
            bd0[2 * i + 0] = half4(
                fma(as_type<half2>(p0) - half2(1024.0h), sc2, bi2),
                fma(as_type<half2>(p1) - half2(1024.0h), sc2, bi2));
            bd0[2 * i + 1] = half4(
                fma(as_type<half2>(p2) - half2(1024.0h), sc2, bi2),
                fma(as_type<half2>(p3) - half2(1024.0h), sc2, bi2));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) bd0[i] = half4(0.0h);
    }

    for (uint g = 0; g < G; ++g) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint gn = g + 1u;
        if (gn < G) {
            threadgroup half4 *bd_nxt = (gn & 1u) ? bd1 : bd0;
            if (n_ok) {
                const uint4 wv = *((device const uint4 *)(wr_base + gn * 8u));
                const half2 sc2 = half2(half(sc_base[gn]));
                const half2 bi2 = half2(half(bi_base[gn]));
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
                    bd_nxt[2 * i + 0] = half4(
                        fma(as_type<half2>(p0) - half2(1024.0h), sc2, bi2),
                        fma(as_type<half2>(p1) - half2(1024.0h), sc2, bi2));
                    bd_nxt[2 * i + 1] = half4(
                        fma(as_type<half2>(p2) - half2(1024.0h), sc2, bi2),
                        fma(as_type<half2>(p3) - half2(1024.0h), sc2, bi2));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) bd_nxt[i] = half4(0.0h);
            }
        }
        auto sa = tA.slice<BK, BM>(int(g * 64u), 0);
        if (g & 1u) {
            op.run(sa, tB1, acc);
        } else {
            op.run(sa, tB0, acc);
        }
    }

    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const uint rm = m0 + idx[1], cn = n0 + idx[0];
        if (rm < p.M && cn < p.N) Y[(size_t)rm * p.N + cn] = bfloat(acc[i]);
    }
}
