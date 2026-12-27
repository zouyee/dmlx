#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// 64x64 output tile, 4 simdgroups (2x2), each simdgroup computes 32x32 (4x4 of 8x8 FP32 accumulators).
// BK = 32 with +8 padding in threadgroup memory to eliminate 32-bank conflicts.
constant uint DMLX_BM = 64;
constant uint DMLX_BN = 64;
constant uint DMLX_BK = 32;
constant uint DMLX_A_STRIDE = 40; // BK + 8
constant uint DMLX_B_STRIDE = 40; // BK + 8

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

static inline void dmlx_dequant_q4_word_to_half(uint word, half2 sc2, half2 bi2, threadgroup half *dst) {
    const uint p0 = (word & 0x000Fu) | ((word << 12) & 0x000F0000u) | 0x64006400u;
    const uint w1 = word >> 8;
    const uint p1 = (w1 & 0x000Fu) | ((w1 << 12) & 0x000F0000u) | 0x64006400u;
    const uint w2 = word >> 16;
    const uint p2 = (w2 & 0x000Fu) | ((w2 << 12) & 0x000F0000u) | 0x64006400u;
    const uint w3 = word >> 24;
    const uint p3 = (w3 & 0x000Fu) | ((w3 << 12) & 0x000F0000u) | 0x64006400u;
    *((threadgroup half2 *)(dst + 0)) = fma(as_type<half2>(p0) - half2(1024.0h), sc2, bi2);
    *((threadgroup half2 *)(dst + 2)) = fma(as_type<half2>(p1) - half2(1024.0h), sc2, bi2);
    *((threadgroup half2 *)(dst + 4)) = fma(as_type<half2>(p2) - half2(1024.0h), sc2, bi2);
    *((threadgroup half2 *)(dst + 6)) = fma(as_type<half2>(p3) - half2(1024.0h), sc2, bi2);
}

// Y[M, N] = X[M, K] @ dequant(W_q4[N, K/8], S[N, K/64], B[N, K/64])^T
// Threadgroup: 128 threads (4 simdgroups). Grid: (ceil(N/64), ceil(M/64), 1).
template <typename InT, typename InVec4>
static inline void dmlx_prefill_qmm_q4_g64_impl(
    const device InT    *X,
    const device uint   *W,
    const device bfloat *S,
    const device bfloat *B,
    device void         *Y_raw,
    constant DmlxQmmParams &p,
    threadgroup half    *As,
    threadgroup half    *Bs,
    uint3 tgid,
    uint tid,
    uint sg
) {
    const uint m0 = tgid.y * DMLX_BM;
    const uint n0 = tgid.x * DMLX_BN;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint sg_m = (sg >> 1) * 32;
    const uint sg_n = (sg & 1) * 32;

    simdgroup_matrix<float, 8, 8> acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint k_words_in = p.K >> 3;
    const uint w_k = p.w_k_stride ? p.w_k_stride : p.K;
    const uint k_words = w_k >> 3;
    const uint k_groups = w_k >> 6;

    const uint a_row = tid >> 1;
    const uint a_col_base = (tid & 1) * 16;

    const uint b_row = tid >> 1;
    const uint b_word_off = (tid & 1) * 2;

    for (uint k0 = 0; k0 < p.K; k0 += DMLX_BK) {
        // Load A tile [64, 32] as half
        const uint gm = m0 + a_row;
        threadgroup half *a_dst = As + a_row * DMLX_A_STRIDE + a_col_base;
        if (gm < p.M && (k0 + a_col_base + 16) <= p.K) {
            const device InVec4 *src4 = (const device InVec4 *)(X + (ulong)gm * p.K + k0 + a_col_base);
            #pragma unroll
            for (uint v = 0; v < 4; ++v) {
                InVec4 tmp = src4[v];
                *((threadgroup half4 *)(a_dst + v * 4)) = half4(half(tmp[0]), half(tmp[1]), half(tmp[2]), half(tmp[3]));
            }
        } else {
            #pragma unroll
            for (uint c = 0; c < 16; ++c) {
                uint gk = k0 + a_col_base + c;
                a_dst[c] = (gm < p.M && gk < p.K) ? half(X[(ulong)gm * p.K + gk]) : half(0.0h);
            }
        }

        // Load & dequantize B tile [64, 32] from affine Q4 g64 into half
        const uint gn = n0 + b_row;
        threadgroup half *b_dst = Bs + b_row * DMLX_B_STRIDE + b_word_off * 8;
        if (gn < p.N) {
            const uint g = k0 >> 6;
            const half2 sc2 = half2(half(S[(ulong)gn * k_groups + g]));
            const half2 bi2 = half2(half(B[(ulong)gn * k_groups + g]));
            const uint w_base = (k0 >> 3) + b_word_off;
            const uint2 w2 = (w_base + 1 < k_words_in)
                ? *((const device uint2 *)(W + (ulong)gn * k_words + w_base))
                : uint2((w_base < k_words_in) ? W[(ulong)gn * k_words + w_base] : 0u, 0u);
            dmlx_dequant_q4_word_to_half(w2.x, sc2, bi2, b_dst + 0);
            dmlx_dequant_q4_word_to_half(w2.y, sc2, bi2, b_dst + 8);
        } else {
            #pragma unroll
            for (uint v = 0; v < 4; ++v) *((threadgroup half4 *)(b_dst + v * 4)) = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute 32x32 += As[sg_m..+32, 0..32] @ Bs[sg_n..+32, 0..32]^T using FP16 hardware MMA
        #pragma unroll
        for (uint kk = 0; kk < DMLX_BK; kk += 8) {
            simdgroup_matrix<half, 8, 8> ma[4];
            simdgroup_matrix<half, 8, 8> mb[4];
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                simdgroup_load(ma[i], As + (sg_m + i * 8) * DMLX_A_STRIDE + kk, DMLX_A_STRIDE, ulong2(0, 0), false);
            }
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(mb[j], Bs + (sg_n + j * 8) * DMLX_B_STRIDE + kk, DMLX_B_STRIDE, ulong2(0, 0), true);
            }
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse As (2560 bf16 = 5120 bytes) as 4 x 8x8 float scratch (1024 bytes total) to store
    // safely with arbitrary M/N boundary clipping.
    threadgroup float *stage = (threadgroup float *)As + sg * 64;
    const uint y_stride = p.y_stride ? p.y_stride : p.N;
    if (p.out_is_f32) {
        device float *Y = (device float *)Y_raw;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(acc[i][j], stage, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const uint lane = tid & 31;
                for (uint idx = lane; idx < 64; idx += 32) {
                    const uint r = m0 + sg_m + i * 8 + (idx >> 3);
                    const uint c = n0 + sg_n + j * 8 + (idx & 7);
                    if (r < p.M && c < p.N) {
                        Y[(ulong)r * y_stride + c] = stage[idx];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        device bfloat *Y = (device bfloat *)Y_raw;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(acc[i][j], stage, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const uint lane = tid & 31;
                for (uint idx = lane; idx < 64; idx += 32) {
                    const uint r = m0 + sg_m + i * 8 + (idx >> 3);
                    const uint c = n0 + sg_n + j * 8 + (idx & 7);
                    if (r < p.M && c < p.N) {
                        Y[(ulong)r * y_stride + c] = bfloat(stage[idx]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void dmlx_prefill_qmm_q4_g64(
    const device bfloat *X      [[buffer(0)]],
    const device uint   *W      [[buffer(1)]],
    const device bfloat *S      [[buffer(2)]],
    const device bfloat *B      [[buffer(3)]],
    device void         *Y_raw  [[buffer(4)]],
    constant DmlxQmmParams &p   [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[DMLX_BM * DMLX_A_STRIDE];
    threadgroup half Bs[DMLX_BN * DMLX_B_STRIDE];
    dmlx_prefill_qmm_q4_g64_impl<bfloat, bfloat4>(X, W, S, B, Y_raw, p, As, Bs, tgid, tid, sg);
}

kernel void dmlx_prefill_qmm_q4_g64_f16(
    const device half   *X      [[buffer(0)]],
    const device uint   *W      [[buffer(1)]],
    const device bfloat *S      [[buffer(2)]],
    const device bfloat *B      [[buffer(3)]],
    device void         *Y_raw  [[buffer(4)]],
    constant DmlxQmmParams &p   [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[DMLX_BM * DMLX_A_STRIDE];
    threadgroup half Bs[DMLX_BN * DMLX_B_STRIDE];
    dmlx_prefill_qmm_q4_g64_impl<half, half4>(X, W, S, B, Y_raw, p, As, Bs, tgid, tid, sg);
}

// Dense BF16 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T
kernel void dmlx_prefill_gemm_bf16(
    const device bfloat *X      [[buffer(0)]],
    const device bfloat *W      [[buffer(1)]],
    device void         *Y_raw  [[buffer(2)]],
    constant DmlxQmmParams &p   [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tgid.y * DMLX_BM;
    const uint n0 = tgid.x * DMLX_BN;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint sg_m = (sg >> 1) * 32;
    const uint sg_n = (sg & 1) * 32;

    threadgroup half As[DMLX_BM * DMLX_A_STRIDE];
    threadgroup half Bs[DMLX_BN * DMLX_B_STRIDE];

    simdgroup_matrix<float, 8, 8> acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint row = tid >> 1;
    const uint col_base = (tid & 1) * 16;

    for (uint k0 = 0; k0 < p.K; k0 += DMLX_BK) {
        const uint gm = m0 + row;
        threadgroup half *a_dst = As + row * DMLX_A_STRIDE + col_base;
        if (gm < p.M && ((p.K & 3u) == 0u) && (k0 + col_base + 16) <= p.K) {
            const device bfloat4 *src4 = (const device bfloat4 *)(X + (ulong)gm * p.K + k0 + col_base);
            #pragma unroll
            for (uint v = 0; v < 4; ++v) {
                bfloat4 tmp = src4[v];
                *((threadgroup half4 *)(a_dst + v * 4)) = half4(half(tmp[0]), half(tmp[1]), half(tmp[2]), half(tmp[3]));
            }
        } else {
            #pragma unroll
            for (uint c = 0; c < 16; ++c) {
                uint gk = k0 + col_base + c;
                a_dst[c] = (gm < p.M && gk < p.K) ? half(X[(ulong)gm * p.K + gk]) : half(0.0h);
            }
        }

        const uint gn = n0 + row;
        threadgroup half *b_dst = Bs + row * DMLX_B_STRIDE + col_base;
        if (gn < p.N && ((p.K & 3u) == 0u) && (k0 + col_base + 16) <= p.K) {
            const device bfloat4 *src4 = (const device bfloat4 *)(W + (ulong)gn * p.K + k0 + col_base);
            #pragma unroll
            for (uint v = 0; v < 4; ++v) {
                bfloat4 tmp = src4[v];
                *((threadgroup half4 *)(b_dst + v * 4)) = half4(half(tmp[0]), half(tmp[1]), half(tmp[2]), half(tmp[3]));
            }
        } else {
            #pragma unroll
            for (uint c = 0; c < 16; ++c) {
                uint gk = k0 + col_base + c;
                b_dst[c] = (gn < p.N && gk < p.K) ? half(W[(ulong)gn * p.K + gk]) : half(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < DMLX_BK; kk += 8) {
            simdgroup_matrix<half, 8, 8> ma[4];
            simdgroup_matrix<half, 8, 8> mb[4];
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                simdgroup_load(ma[i], As + (sg_m + i * 8) * DMLX_A_STRIDE + kk, DMLX_A_STRIDE, ulong2(0, 0), false);
            }
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(mb[j], Bs + (sg_n + j * 8) * DMLX_B_STRIDE + kk, DMLX_B_STRIDE, ulong2(0, 0), true);
            }
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *stage = (threadgroup float *)As + sg * 64;
    if (p.out_is_f32) {
        device float *Y = (device float *)Y_raw;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(acc[i][j], stage, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const uint lane = tid & 31;
                for (uint idx = lane; idx < 64; idx += 32) {
                    const uint r = m0 + sg_m + i * 8 + (idx >> 3);
                    const uint c = n0 + sg_n + j * 8 + (idx & 7);
                    if (r < p.M && c < p.N) Y[(ulong)r * p.N + c] = stage[idx];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        device bfloat *Y = (device bfloat *)Y_raw;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(acc[i][j], stage, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const uint lane = tid & 31;
                for (uint idx = lane; idx < 64; idx += 32) {
                    const uint r = m0 + sg_m + i * 8 + (idx >> 3);
                    const uint c = n0 + sg_n + j * 8 + (idx & 7);
                    if (r < p.M && c < p.N) Y[(ulong)r * p.N + c] = bfloat(stage[idx]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

struct DmlxGatherQmmParams {
    uint num_tiles;
    uint N;
    uint K;
    uint out_is_f32;
};

struct DmlxExpertTile {
    uint expert_id;
    uint row_start;
    uint row_count; // 1..64
    uint _pad;
};

// Grouped MoE Q4 Prefill GEMM:
// Each threadgroup (tgid.y = tile_idx, tgid.x = n_tile) computes rows [row_start..row_start+row_count)
// using sorted_src_rows[r] to gather X[src_row, :] and writing Y[dst_row, :] (indexed by sorted_dst_rows[r]).
kernel void dmlx_prefill_gather_qmm_q4_g64(
    const device bfloat *X               [[buffer(0)]],
    const device uint   *W               [[buffer(1)]],
    const device bfloat *S               [[buffer(2)]],
    const device bfloat *B               [[buffer(3)]],
    const device DmlxExpertTile *tiles   [[buffer(4)]],
    const device uint   *sorted_src_rows [[buffer(5)]],
    const device uint   *sorted_dst_rows [[buffer(6)]],
    device void         *Y_raw           [[buffer(7)]],
    constant DmlxGatherQmmParams &p      [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    if (tgid.y >= p.num_tiles) return;
    const DmlxExpertTile tile = tiles[tgid.y];
    const uint n0 = tgid.x * DMLX_BN;
    if (n0 >= p.N || tile.row_count == 0) return;

    const uint sg_m = (sg >> 1) * 32;
    const uint sg_n = (sg & 1) * 32;

    threadgroup bfloat As[DMLX_BM * DMLX_A_STRIDE];
    threadgroup bfloat Bs[DMLX_BN * DMLX_B_STRIDE];

    simdgroup_matrix<float, 8, 8> acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint k_words = p.K >> 3;
    const uint k_groups = p.K >> 6;
    const ulong exp_w_off = (ulong)tile.expert_id * p.N * k_words;
    const ulong exp_sb_off = (ulong)tile.expert_id * p.N * k_groups;

    const uint a_row = tid >> 1;
    const uint a_col_base = (tid & 1) * 16;
    const uint b_row = tid >> 1;
    const uint b_word_off = (tid & 1) * 2;
    const uint src_row = (a_row < tile.row_count) ? sorted_src_rows[tile.row_start + a_row] : 0u;

    for (uint k0 = 0; k0 < p.K; k0 += DMLX_BK) {
        threadgroup bfloat *a_dst = As + a_row * DMLX_A_STRIDE + a_col_base;
        if (a_row < tile.row_count && (k0 + a_col_base + 16) <= p.K) {
            const device bfloat4 *src4 = (const device bfloat4 *)(X + (ulong)src_row * p.K + k0 + a_col_base);
            #pragma unroll
            for (uint v = 0; v < 4; ++v) {
                bfloat4 tmp = src4[v];
                a_dst[v * 4 + 0] = tmp[0];
                a_dst[v * 4 + 1] = tmp[1];
                a_dst[v * 4 + 2] = tmp[2];
                a_dst[v * 4 + 3] = tmp[3];
            }
        } else {
            #pragma unroll
            for (uint c = 0; c < 16; ++c) {
                uint gk = k0 + a_col_base + c;
                a_dst[c] = (a_row < tile.row_count && gk < p.K) ? X[(ulong)src_row * p.K + gk] : bfloat(0.0f);
            }
        }

        const uint gn = n0 + b_row;
        threadgroup bfloat *b_dst = Bs + b_row * DMLX_B_STRIDE + b_word_off * 8;
        if (gn < p.N) {
            const uint g = k0 >> 6;
            const float sc = float(S[exp_sb_off + (ulong)gn * k_groups + g]);
            const float bi = float(B[exp_sb_off + (ulong)gn * k_groups + g]);
            const uint w_base = (k0 >> 3) + b_word_off;
            #pragma unroll
            for (uint wi = 0; wi < 2; ++wi) {
                uint word = (w_base + wi < k_words) ? W[exp_w_off + (ulong)gn * k_words + w_base + wi] : 0u;
                #pragma unroll
                for (uint nib = 0; nib < 8; ++nib) {
                    float q = float((word >> (nib * 4)) & 0xFu);
                    b_dst[wi * 8 + nib] = bfloat(q * sc + bi);
                }
            }
        } else {
            #pragma unroll
            for (uint c = 0; c < 16; ++c) b_dst[c] = bfloat(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < DMLX_BK; kk += 8) {
            simdgroup_matrix<bfloat, 8, 8> ma[4];
            simdgroup_matrix<bfloat, 8, 8> mb[4];
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                simdgroup_load(ma[i], As + (sg_m + i * 8) * DMLX_A_STRIDE + kk, DMLX_A_STRIDE, ulong2(0, 0), false);
            }
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(mb[j], Bs + (sg_n + j * 8) * DMLX_B_STRIDE + kk, DMLX_B_STRIDE, ulong2(0, 0), true);
            }
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *stage = (threadgroup float *)As + sg * 64;
    if (p.out_is_f32) {
        device float *Y = (device float *)Y_raw;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(acc[i][j], stage, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const uint lane = tid & 31;
                for (uint idx = lane; idx < 64; idx += 32) {
                    const uint lr = sg_m + i * 8 + (idx >> 3);
                    const uint c = n0 + sg_n + j * 8 + (idx & 7);
                    if (lr < tile.row_count && c < p.N) {
                        const uint dr = sorted_dst_rows[tile.row_start + lr];
                        Y[(ulong)dr * p.N + c] = stage[idx];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        device bfloat *Y = (device bfloat *)Y_raw;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(acc[i][j], stage, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const uint lane = tid & 31;
                for (uint idx = lane; idx < 64; idx += 32) {
                    const uint lr = sg_m + i * 8 + (idx >> 3);
                    const uint c = n0 + sg_n + j * 8 + (idx & 7);
                    if (lr < tile.row_count && c < p.N) {
                        const uint dr = sorted_dst_rows[tile.row_start + lr];
                        Y[(ulong)dr * p.N + c] = bfloat(stage[idx]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}
// Deferred-scale Q4_G64 simdgroup_matrix QMM (BN=32, BK=64, WK=8, 256 threads/TG).
// Avoids per-nibble FP dequant on Apple Silicon by mapping q in 0..15 directly to
// 16.0 + q via integer bit-insert (0x4C00 for half, 0x4180 for bfloat) and applying
// scale/bias once per 64-element group using in-register x_sum across fm lanes.
template <typename InT>
static inline void dmlx_ds_unpack_pair(uint2 wq, uint t, thread simdgroup_matrix<InT, 8, 8> &ma);

template <>
inline void dmlx_ds_unpack_pair<half>(uint2 wq, uint t, thread simdgroup_matrix<half, 8, 8> &ma) {
    const uint sh = t * 4u;
    const uint bits = 0x4C004C00u | (((wq.x >> sh) & 0xFu) << 6u) | (((wq.y >> sh) & 0xFu) << 22u);
    const half2 v = as_type<half2>(bits);
    ma.thread_elements()[0] = v.x;
    ma.thread_elements()[1] = v.y;
}

template <>
inline void dmlx_ds_unpack_pair<bfloat>(uint2 wq, uint t, thread simdgroup_matrix<bfloat, 8, 8> &ma) {
    const uint sh = t * 4u;
    const uint bits = 0x41804180u | (((wq.x >> sh) & 0xFu) << 3u) | (((wq.y >> sh) & 0xFu) << 19u);
    const bfloat2 v = as_type<bfloat2>(bits);
    ma.thread_elements()[0] = v.x;
    ma.thread_elements()[1] = v.y;
}

template <typename InT>
static inline float2 dmlx_ds_xsum64(vec<InT, 8> xv0, vec<InT, 8> xv1) {
    float s0 = (float(xv0[0]) + float(xv0[1])) + (float(xv0[2]) + float(xv0[3]))
             + (float(xv0[4]) + float(xv0[5])) + (float(xv0[6]) + float(xv0[7]));
    float s1 = (float(xv1[0]) + float(xv1[1])) + (float(xv1[2]) + float(xv1[3]))
             + (float(xv1[4]) + float(xv1[5])) + (float(xv1[6]) + float(xv1[7]));
    // fm occupies lane bits {1, 2, 4}; xor masks 2, 4, 16 sum all 8 fm lanes at fixed fn_.
    s0 += simd_shuffle_xor(s0, 2u);
    s0 += simd_shuffle_xor(s0, 4u);
    s0 += simd_shuffle_xor(s0, 16u);
    s1 += simd_shuffle_xor(s1, 2u);
    s1 += simd_shuffle_xor(s1, 4u);
    s1 += simd_shuffle_xor(s1, 16u);
    return float2(s0, s1);
}

static inline void dmlx_ds_store_row_pair(
    device void *Y_raw,
    uint out_is_f32,
    uint y_stride,
    uint y_col_off,
    uint M,
    uint N,
    uint r0,
    uint r1,
    uint col0,
    uint fm,
    float2 t0,
    float2 t1,
    float2 t2,
    float2 t3
) {
    const uint c0 = col0 +  0u + fm;
    const uint c1 = col0 +  8u + fm;
    const uint c2 = col0 + 16u + fm;
    const uint c3 = col0 + 24u + fm;
    if ((out_is_f32 & 1u) != 0u) {
        device float *Yf = (device float *)Y_raw;
        if (r0 < M) {
            const size_t base = (size_t)r0 * y_stride + y_col_off;
            if (c0 < N) Yf[base + c0] = t0.x;
            if (c1 < N) Yf[base + c1] = t1.x;
            if (c2 < N) Yf[base + c2] = t2.x;
            if (c3 < N) Yf[base + c3] = t3.x;
        }
        if (r1 < M) {
            const size_t base = (size_t)r1 * y_stride + y_col_off;
            if (c0 < N) Yf[base + c0] = t0.y;
            if (c1 < N) Yf[base + c1] = t1.y;
            if (c2 < N) Yf[base + c2] = t2.y;
            if (c3 < N) Yf[base + c3] = t3.y;
        }
    } else {
        device bfloat *Yb = (device bfloat *)Y_raw;
        if (r0 < M) {
            const size_t base = (size_t)r0 * y_stride + y_col_off;
            if (c0 < N) Yb[base + c0] = bfloat(t0.x);
            if (c1 < N) Yb[base + c1] = bfloat(t1.x);
            if (c2 < N) Yb[base + c2] = bfloat(t2.x);
            if (c3 < N) Yb[base + c3] = bfloat(t3.x);
        }
        if (r1 < M) {
            const size_t base = (size_t)r1 * y_stride + y_col_off;
            if (c0 < N) Yb[base + c0] = bfloat(t0.y);
            if (c1 < N) Yb[base + c1] = bfloat(t1.y);
            if (c2 < N) Yb[base + c2] = bfloat(t2.y);
            if (c3 < N) Yb[base + c3] = bfloat(t3.y);
        }
    }
}

template <typename InT>
static inline void dmlx_qmm_q4_g64_ds_m8_impl(
    const device InT    *X,
    const device uint   *W_q,
    const device bfloat *scales,
    const device bfloat *biases,
    device void         *Y_raw,
    constant DmlxQmmParams &p,
    threadgroup float2  *part,
    uint2 tgid,
    uint sgid,
    uint lane
) {
    constexpr uint BN = 32u, WK = 8u;
    const uint col0 = tgid.x * BN;
    const uint m0 = tgid.y * 8u;
    if (col0 >= p.N || m0 >= p.M) return;

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn_ = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);

    const uint r0 = m0 + fn_;
    const uint r1 = r0 + 1u;
    const uint r0_safe = min(r0, p.M - 1u);
    const uint r1_safe = min(r1, p.M - 1u);

    const uint n_last = p.N - 1u;
    const uint c0 = min(col0 +  0u + fm, n_last) + p.w_row_off;
    const uint c1 = min(col0 +  8u + fm, n_last) + p.w_row_off;
    const uint c2 = min(col0 + 16u + fm, n_last) + p.w_row_off;
    const uint c3 = min(col0 + 24u + fm, n_last) + p.w_row_off;

    const uint w_k = p.w_k_stride ? p.w_k_stride : p.K;
    const uint KW = w_k >> 3u;
    const uint G_w = w_k >> 6u;
    const uint G  = p.K >> 6u;
    const device uint *w0 = W_q + (size_t)c0 * KW + fn_;
    const device uint *w1 = W_q + (size_t)c1 * KW + fn_;
    const device uint *w2 = W_q + (size_t)c2 * KW + fn_;
    const device uint *w3 = W_q + (size_t)c3 * KW + fn_;
    const device bfloat *s0 = scales + (size_t)c0 * G_w;
    const device bfloat *b0 = biases + (size_t)c0 * G_w;
    const device bfloat *s1 = scales + (size_t)c1 * G_w;
    const device bfloat *b1 = biases + (size_t)c1 * G_w;
    const device bfloat *s2 = scales + (size_t)c2 * G_w;
    const device bfloat *b2 = biases + (size_t)c2 * G_w;
    const device bfloat *s3 = scales + (size_t)c3 * G_w;
    const device bfloat *b3 = biases + (size_t)c3 * G_w;

    const device InT *x0_base = X + (size_t)r0_safe * p.K + fm * 8u;
    const device InT *x1_base = X + (size_t)r1_safe * p.K + fm * 8u;

    float2 out0 = float2(0.0f);
    float2 out1 = float2(0.0f);
    float2 out2 = float2(0.0f);
    float2 out3 = float2(0.0f);

    for (uint g = sgid; g < G; g += WK) {
        const vec<InT, 8> xv0 = *((const device vec<InT, 8> *)(x0_base + g * 64u));
        const vec<InT, 8> xv1 = *((const device vec<InT, 8> *)(x1_base + g * 64u));
        const uint2 wq0 = *((const device uint2 *)(w0 + g * 8u));
        const uint2 wq1 = *((const device uint2 *)(w1 + g * 8u));
        const uint2 wq2 = *((const device uint2 *)(w2 + g * 8u));
        const uint2 wq3 = *((const device uint2 *)(w3 + g * 8u));
        const float sc0 = float(s0[g]), bi0 = float(b0[g]);
        const float sc1 = float(s1[g]), bi1 = float(b1[g]);
        const float sc2 = float(s2[g]), bi2 = float(b2[g]);
        const float sc3 = float(s3[g]), bi3 = float(b3[g]);

        const float2 xsum = dmlx_ds_xsum64<InT>(xv0, xv1);

        simdgroup_matrix<float, 8, 8> d0 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> d1 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> d2 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> d3 = simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint t = 0u; t < 8u; ++t) {
            simdgroup_matrix<InT, 8, 8> mb, ma0, ma1, ma2, ma3;
            mb.thread_elements()[0] = xv0[t];
            mb.thread_elements()[1] = xv1[t];
            dmlx_ds_unpack_pair<InT>(wq0, t, ma0);
            dmlx_ds_unpack_pair<InT>(wq1, t, ma1);
            dmlx_ds_unpack_pair<InT>(wq2, t, ma2);
            dmlx_ds_unpack_pair<InT>(wq3, t, ma3);
            simdgroup_multiply_accumulate(d0, ma0, mb, d0);
            simdgroup_multiply_accumulate(d1, ma1, mb, d1);
            simdgroup_multiply_accumulate(d2, ma2, mb, d2);
            simdgroup_multiply_accumulate(d3, ma3, mb, d3);
        }

        out0 = fma(float2(d0.thread_elements()[0], d0.thread_elements()[1]), sc0,
                   fma(xsum, fma(-16.0f, sc0, bi0), out0));
        out1 = fma(float2(d1.thread_elements()[0], d1.thread_elements()[1]), sc1,
                   fma(xsum, fma(-16.0f, sc1, bi1), out1));
        out2 = fma(float2(d2.thread_elements()[0], d2.thread_elements()[1]), sc2,
                   fma(xsum, fma(-16.0f, sc2, bi2), out2));
        out3 = fma(float2(d3.thread_elements()[0], d3.thread_elements()[1]), sc3,
                   fma(xsum, fma(-16.0f, sc3, bi3), out3));
    }

    if (sgid > 0u) {
        const uint base = (sgid - 1u) * 4u;
        part[(base + 0u) * 32u + lane] = out0;
        part[(base + 1u) * 32u + lane] = out1;
        part[(base + 2u) * 32u + lane] = out2;
        part[(base + 3u) * 32u + lane] = out3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        #pragma unroll
        for (uint wk = 0u; wk < WK - 1u; ++wk) {
            out0 += part[(wk * 4u + 0u) * 32u + lane];
            out1 += part[(wk * 4u + 1u) * 32u + lane];
            out2 += part[(wk * 4u + 2u) * 32u + lane];
            out3 += part[(wk * 4u + 3u) * 32u + lane];
        }
        const uint y_stride = p.y_stride ? p.y_stride : p.N;
        dmlx_ds_store_row_pair(
            Y_raw, p.out_is_f32, y_stride, p.y_col_off, p.M, p.N,
            r0, r1, col0, fm, out0, out1, out2, out3);
    }
}

template <typename InT>
static inline void dmlx_ds_m16_col(
    thread float2 &out_a,
    thread float2 &out_b,
    uint2 wq,
    float sc,
    float bi,
    vec<InT, 8> xa0,
    vec<InT, 8> xa1,
    vec<InT, 8> xb0,
    vec<InT, 8> xb1,
    float2 xsum_a,
    float2 xsum_b
) {
    simdgroup_matrix<float, 8, 8> da = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> db = simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint t = 0u; t < 8u; ++t) {
        simdgroup_matrix<InT, 8, 8> ma, mba, mbb;
        dmlx_ds_unpack_pair<InT>(wq, t, ma);
        mba.thread_elements()[0] = xa0[t];
        mba.thread_elements()[1] = xa1[t];
        mbb.thread_elements()[0] = xb0[t];
        mbb.thread_elements()[1] = xb1[t];
        simdgroup_multiply_accumulate(da, ma, mba, da);
        simdgroup_multiply_accumulate(db, ma, mbb, db);
    }
    const float badj = fma(-16.0f, sc, bi);
    out_a = fma(float2(da.thread_elements()[0], da.thread_elements()[1]), sc, fma(xsum_a, badj, out_a));
    out_b = fma(float2(db.thread_elements()[0], db.thread_elements()[1]), sc, fma(xsum_b, badj, out_b));
}

template <typename InT>
static inline void dmlx_qmm_q4_g64_ds_m16_impl(
    const device InT    *X,
    const device uint   *W_q,
    const device bfloat *scales,
    const device bfloat *biases,
    device void         *Y_raw,
    constant DmlxQmmParams &p,
    threadgroup float2  *part,
    uint2 tgid,
    uint sgid,
    uint lane
) {
    constexpr uint BN = 32u, WK = 8u;
    const uint col0 = tgid.x * BN;
    const uint m0 = tgid.y * 16u;
    if (col0 >= p.N || m0 >= p.M) return;

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn_ = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);

    const uint r0a = m0 + fn_;
    const uint r1a = r0a + 1u;
    const uint r0b = r0a + 8u;
    const uint r1b = r0b + 1u;
    const uint r0a_s = min(r0a, p.M - 1u);
    const uint r1a_s = min(r1a, p.M - 1u);
    const uint r0b_s = min(r0b, p.M - 1u);
    const uint r1b_s = min(r1b, p.M - 1u);

    const uint n_last = p.N - 1u;
    const uint c0 = min(col0 +  0u + fm, n_last) + p.w_row_off;
    const uint c1 = min(col0 +  8u + fm, n_last) + p.w_row_off;
    const uint c2 = min(col0 + 16u + fm, n_last) + p.w_row_off;
    const uint c3 = min(col0 + 24u + fm, n_last) + p.w_row_off;

    const uint w_k = p.w_k_stride ? p.w_k_stride : p.K;
    const uint KW = w_k >> 3u;
    const uint G_w = w_k >> 6u;
    const uint G  = p.K >> 6u;
    const device uint *w0 = W_q + (size_t)c0 * KW + fn_;
    const device uint *w1 = W_q + (size_t)c1 * KW + fn_;
    const device uint *w2 = W_q + (size_t)c2 * KW + fn_;
    const device uint *w3 = W_q + (size_t)c3 * KW + fn_;
    const device bfloat *s0 = scales + (size_t)c0 * G_w;
    const device bfloat *b0 = biases + (size_t)c0 * G_w;
    const device bfloat *s1 = scales + (size_t)c1 * G_w;
    const device bfloat *b1 = biases + (size_t)c1 * G_w;
    const device bfloat *s2 = scales + (size_t)c2 * G_w;
    const device bfloat *b2 = biases + (size_t)c2 * G_w;
    const device bfloat *s3 = scales + (size_t)c3 * G_w;
    const device bfloat *b3 = biases + (size_t)c3 * G_w;

    const device InT *x0a_base = X + (size_t)r0a_s * p.K + fm * 8u;
    const device InT *x1a_base = X + (size_t)r1a_s * p.K + fm * 8u;
    const device InT *x0b_base = X + (size_t)r0b_s * p.K + fm * 8u;
    const device InT *x1b_base = X + (size_t)r1b_s * p.K + fm * 8u;

    float2 out0a = float2(0.0f), out1a = float2(0.0f), out2a = float2(0.0f), out3a = float2(0.0f);
    float2 out0b = float2(0.0f), out1b = float2(0.0f), out2b = float2(0.0f), out3b = float2(0.0f);

    for (uint g = sgid; g < G; g += WK) {
        const vec<InT, 8> xa0 = *((const device vec<InT, 8> *)(x0a_base + g * 64u));
        const vec<InT, 8> xa1 = *((const device vec<InT, 8> *)(x1a_base + g * 64u));
        const vec<InT, 8> xb0 = *((const device vec<InT, 8> *)(x0b_base + g * 64u));
        const vec<InT, 8> xb1 = *((const device vec<InT, 8> *)(x1b_base + g * 64u));
        const uint2 wq0 = *((const device uint2 *)(w0 + g * 8u));
        const uint2 wq1 = *((const device uint2 *)(w1 + g * 8u));
        const uint2 wq2 = *((const device uint2 *)(w2 + g * 8u));
        const uint2 wq3 = *((const device uint2 *)(w3 + g * 8u));
        const float sc0 = float(s0[g]), bi0 = float(b0[g]);
        const float sc1 = float(s1[g]), bi1 = float(b1[g]);
        const float sc2 = float(s2[g]), bi2 = float(b2[g]);
        const float sc3 = float(s3[g]), bi3 = float(b3[g]);

        const float2 xsum_a = dmlx_ds_xsum64<InT>(xa0, xa1);
        const float2 xsum_b = dmlx_ds_xsum64<InT>(xb0, xb1);

        dmlx_ds_m16_col<InT>(out0a, out0b, wq0, sc0, bi0, xa0, xa1, xb0, xb1, xsum_a, xsum_b);
        dmlx_ds_m16_col<InT>(out1a, out1b, wq1, sc1, bi1, xa0, xa1, xb0, xb1, xsum_a, xsum_b);
        dmlx_ds_m16_col<InT>(out2a, out2b, wq2, sc2, bi2, xa0, xa1, xb0, xb1, xsum_a, xsum_b);
        dmlx_ds_m16_col<InT>(out3a, out3b, wq3, sc3, bi3, xa0, xa1, xb0, xb1, xsum_a, xsum_b);
    }

    const uint y_stride = p.y_stride ? p.y_stride : p.N;
    // Two-phase reduction keeps TG memory at 7 KB (4 concurrent TGs/core on Apple Silicon).
    if (sgid > 0u) {
        const uint base = (sgid - 1u) * 4u;
        part[(base + 0u) * 32u + lane] = out0a;
        part[(base + 1u) * 32u + lane] = out1a;
        part[(base + 2u) * 32u + lane] = out2a;
        part[(base + 3u) * 32u + lane] = out3a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        #pragma unroll
        for (uint wk = 0u; wk < WK - 1u; ++wk) {
            out0a += part[(wk * 4u + 0u) * 32u + lane];
            out1a += part[(wk * 4u + 1u) * 32u + lane];
            out2a += part[(wk * 4u + 2u) * 32u + lane];
            out3a += part[(wk * 4u + 3u) * 32u + lane];
        }
        dmlx_ds_store_row_pair(
            Y_raw, p.out_is_f32, y_stride, p.y_col_off, p.M, p.N,
            r0a, r1a, col0, fm, out0a, out1a, out2a, out3a);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid > 0u) {
        const uint base = (sgid - 1u) * 4u;
        part[(base + 0u) * 32u + lane] = out0b;
        part[(base + 1u) * 32u + lane] = out1b;
        part[(base + 2u) * 32u + lane] = out2b;
        part[(base + 3u) * 32u + lane] = out3b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        #pragma unroll
        for (uint wk = 0u; wk < WK - 1u; ++wk) {
            out0b += part[(wk * 4u + 0u) * 32u + lane];
            out1b += part[(wk * 4u + 1u) * 32u + lane];
            out2b += part[(wk * 4u + 2u) * 32u + lane];
            out3b += part[(wk * 4u + 3u) * 32u + lane];
        }
        dmlx_ds_store_row_pair(
            Y_raw, p.out_is_f32, y_stride, p.y_col_off, p.M, p.N,
            r0b, r1b, col0, fm, out0b, out1b, out2b, out3b);
    }
}

kernel void dmlx_qmm_q4_g64_ds_m8_f16(
    const device half   *X      [[buffer(0)]],
    const device uint   *W_q    [[buffer(1)]],
    const device bfloat *scales [[buffer(2)]],
    const device bfloat *biases [[buffer(3)]],
    device void         *Y_raw  [[buffer(4)]],
    constant DmlxQmmParams &p   [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    threadgroup float2 part[7 * 4 * 32];
    dmlx_qmm_q4_g64_ds_m8_impl<half>(X, W_q, scales, biases, Y_raw, p, part, tgid, sgid, lane);
}

kernel void dmlx_qmm_q4_g64_ds_m8_bf16(
    const device bfloat *X      [[buffer(0)]],
    const device uint   *W_q    [[buffer(1)]],
    const device bfloat *scales [[buffer(2)]],
    const device bfloat *biases [[buffer(3)]],
    device void         *Y_raw  [[buffer(4)]],
    constant DmlxQmmParams &p   [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    threadgroup float2 part[7 * 4 * 32];
    dmlx_qmm_q4_g64_ds_m8_impl<bfloat>(X, W_q, scales, biases, Y_raw, p, part, tgid, sgid, lane);
}

kernel void dmlx_qmm_q4_g64_ds_m16_f16(
    const device half   *X      [[buffer(0)]],
    const device uint   *W_q    [[buffer(1)]],
    const device bfloat *scales [[buffer(2)]],
    const device bfloat *biases [[buffer(3)]],
    device void         *Y_raw  [[buffer(4)]],
    constant DmlxQmmParams &p   [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    threadgroup float2 part[7 * 4 * 32];
    dmlx_qmm_q4_g64_ds_m16_impl<half>(X, W_q, scales, biases, Y_raw, p, part, tgid, sgid, lane);
}

kernel void dmlx_qmm_q4_g64_ds_m16_bf16(
    const device bfloat *X      [[buffer(0)]],
    const device uint   *W_q    [[buffer(1)]],
    const device bfloat *scales [[buffer(2)]],
    const device bfloat *biases [[buffer(3)]],
    device void         *Y_raw  [[buffer(4)]],
    constant DmlxQmmParams &p   [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    threadgroup float2 part[7 * 4 * 32];
    dmlx_qmm_q4_g64_ds_m16_impl<bfloat>(X, W_q, scales, biases, Y_raw, p, part, tgid, sgid, lane);
}
template <typename InT>
static inline vec<half, 8> dmlx_load_half8(const device InT *src);

template <>
inline vec<half, 8> dmlx_load_half8<half>(const device half *src) {
    return *((const device vec<half, 8> *)src);
}

template <>
inline vec<half, 8> dmlx_load_half8<bfloat>(const device bfloat *src) {
    const vec<bfloat, 8> v = *((const device vec<bfloat, 8> *)src);
    return vec<half, 8>(
        half(v[0]), half(v[1]), half(v[2]), half(v[3]),
        half(v[4]), half(v[5]), half(v[6]), half(v[7]));
}

// Persistent hardware MMA accumulator step for BK=128 uint4 Q4_G64 (M<=8).
// Processing one output column per macro keeps register pressure minimal and avoids
// touching ACC.thread_elements() inside the K-loop (preventing stack spills).
#define DMLX_U4_MMA_STEP_M8(ACC, WQ, SC, BS, XA0, XA1, XB0, XB1) do { \
    const half2 _sc = half2(SC); \
    const half2 _bs = half2(BS); \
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

#define DMLX_U4_MMA_STEP_M16(ACCA, ACCB, WQ, SC, BS, XA0, XA1, XB0, XB1, YA0, YA1, YB0, YB1) do { \
    const half2 _sc = half2(SC); \
    const half2 _bs = half2(BS); \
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

static inline void dmlx_ds_store_row_pair2(
    device void *Y_raw,
    uint out_is_f32,
    uint y_stride,
    uint y_col_off,
    uint M,
    uint N,
    uint r0,
    uint r1,
    uint c0,
    uint c1,
    float2 t0,
    float2 t1
) {
    if ((out_is_f32 & 1u) != 0u) {
        device float *Yf = (device float *)Y_raw;
        if (r0 < M) {
            const size_t base = (size_t)r0 * y_stride + y_col_off;
            if (c0 < N) Yf[base + c0] = t0.x;
            if (c1 < N) Yf[base + c1] = t1.x;
        }
        if (r1 < M) {
            const size_t base = (size_t)r1 * y_stride + y_col_off;
            if (c0 < N) Yf[base + c0] = t0.y;
            if (c1 < N) Yf[base + c1] = t1.y;
        }
    } else {
        device bfloat *Yb = (device bfloat *)Y_raw;
        if (r0 < M) {
            const size_t base = (size_t)r0 * y_stride + y_col_off;
            if (c0 < N) Yb[base + c0] = bfloat(t0.x);
            if (c1 < N) Yb[base + c1] = bfloat(t1.x);
        }
        if (r1 < M) {
            const size_t base = (size_t)r1 * y_stride + y_col_off;
            if (c0 < N) Yb[base + c0] = bfloat(t0.y);
            if (c1 < N) Yb[base + c1] = bfloat(t1.y);
        }
    }
}

// Strided-K WK={6,8} (192/256 threads/TG), BN=16 (2 cols/SG, 3.5KB TG mem) Q4 QMM for M=1..8.
// Templatized across GS in {32, 64, 128} with reads-first K-loop software prefetching so
// DRAM loads overlap hardware MMA execution.
template <typename InT, uint WK, uint GS>
static inline void dmlx_qmm_q4_gs_u4_m8_impl(
    const device InT    *X,
    const device uint   *W_q,
    const device bfloat *scales,
    const device bfloat *biases,
    device void         *Y_raw,
    constant DmlxQmmParams &p,
    threadgroup float2  *part,
    uint2 tgid,
    uint sgid,
    uint lane
) {
    constexpr uint BN = 16u;
    constexpr uint GS_SHIFT = (GS == 32u) ? 5u : ((GS == 64u) ? 6u : 7u);
    const uint col0 = tgid.x * BN;
    const uint m0 = tgid.y * 8u;
    if (col0 >= p.N || m0 >= p.M) return;

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn_ = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    const uint r0 = m0 + fn_, r1 = r0 + 1u;
    const uint r0_s = min(r0, p.M - 1u), r1_s = min(r1, p.M - 1u);

    const uint n_last = p.N - 1u;
    const uint c0_l = col0 + 0u + fm;
    const uint c1_l = col0 + 8u + fm;
    const uint c0 = min(c0_l, n_last) + p.w_row_off;
    const uint c1 = min(c1_l, n_last) + p.w_row_off;

    const uint K = p.K, w_k = p.w_k_stride ? p.w_k_stride : K;
    const uint KW = w_k >> 3u, G = w_k >> GS_SHIFT;
    const uint g_off = (GS == 32u) ? (fn_ >> 1u) : ((GS == 64u) ? (fn_ >> 2u) : 0u);
    const uint w_lane_off = fn_ * 2u;
    const device uint *w0 = W_q + (size_t)c0 * KW + w_lane_off;
    const device uint *w1 = W_q + (size_t)c1 * KW + w_lane_off;
    const device bfloat *s0 = scales + (size_t)c0 * G + g_off, *b0 = biases + (size_t)c0 * G + g_off;
    const device bfloat *s1 = scales + (size_t)c1 * G + g_off, *b1 = biases + (size_t)c1 * G + g_off;

    const device InT *x0 = X + (size_t)r0_s * K + fm * 16u;
    const device InT *x1 = X + (size_t)r1_s * K + fm * 16u;

    simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);

    const uint k_step = WK * 128u;
    uint k = sgid * 128u;
    if (k < K) {
        const uint kw0 = k >> 3u, kg0 = k >> GS_SHIFT;
        vec<half, 8> xa0 = dmlx_load_half8<InT>(x0 + k);
        vec<half, 8> xb0 = dmlx_load_half8<InT>(x0 + k + 8u);
        vec<half, 8> xa1 = dmlx_load_half8<InT>(x1 + k);
        vec<half, 8> xb1 = dmlx_load_half8<InT>(x1 + k + 8u);
        uint4 wq0 = *((const device uint4 *)(w0 + kw0));
        uint4 wq1 = *((const device uint4 *)(w1 + kw0));
        half sc0 = half(s0[kg0]), bs0 = half(b0[kg0]);
        half sc1 = half(s1[kg0]), bs1 = half(b1[kg0]);
        for (;;) {
            const uint kn = k + k_step;
            vec<half, 8> n_xa0, n_xb0, n_xa1, n_xb1;
            uint4 n_wq0, n_wq1;
            half n_sc0 = 0.0h, n_bs0 = 0.0h, n_sc1 = 0.0h, n_bs1 = 0.0h;
            if (kn < K) {
                const uint kwn = kn >> 3u, kgn = kn >> GS_SHIFT;
                n_xa0 = dmlx_load_half8<InT>(x0 + kn);
                n_xb0 = dmlx_load_half8<InT>(x0 + kn + 8u);
                n_xa1 = dmlx_load_half8<InT>(x1 + kn);
                n_xb1 = dmlx_load_half8<InT>(x1 + kn + 8u);
                n_wq0 = *((const device uint4 *)(w0 + kwn));
                n_wq1 = *((const device uint4 *)(w1 + kwn));
                n_sc0 = half(s0[kgn]);
                n_bs0 = half(b0[kgn]);
                n_sc1 = half(s1[kgn]);
                n_bs1 = half(b1[kgn]);
            }
            DMLX_U4_MMA_STEP_M8(acc0, wq0, sc0, bs0, xa0, xa1, xb0, xb1);
            DMLX_U4_MMA_STEP_M8(acc1, wq1, sc1, bs1, xa0, xa1, xb0, xb1);
            if (kn >= K) break;
            k = kn;
            xa0 = n_xa0; xb0 = n_xb0; xa1 = n_xa1; xb1 = n_xb1;
            wq0 = n_wq0; wq1 = n_wq1;
            sc0 = n_sc0; bs0 = n_bs0; sc1 = n_sc1; bs1 = n_bs1;
        }
    }

    if (sgid > 0u) {
        const uint base = (sgid - 1u) * 2u;
        part[(base + 0u) * 32u + lane] = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        part[(base + 1u) * 32u + lane] = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float2 a0 = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        float2 a1 = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
        #pragma unroll
        for (uint wk = 0u; wk < WK - 1u; ++wk) {
            a0 += part[(wk * 2u + 0u) * 32u + lane];
            a1 += part[(wk * 2u + 1u) * 32u + lane];
        }
        const uint y_stride = p.y_stride ? p.y_stride : p.N;
        dmlx_ds_store_row_pair2(
            Y_raw, p.out_is_f32, y_stride, p.y_col_off, p.M, p.N,
            r0, r1, c0_l, c1_l, a0, a1);
    }
}

// Strided-K WK={6,8} (192/256 threads/TG), BN=8 (2 accumulators, single dequant across 16 rows) Q4 QMM.
// Templatized across GS in {32, 64, 128} with reads-first K-loop prefetching.
template <typename InT, uint WK, uint GS>
static inline void dmlx_qmm_q4_gs_u4_m16_impl(
    const device InT    *X,
    const device uint   *W_q,
    const device bfloat *scales,
    const device bfloat *biases,
    device void         *Y_raw,
    constant DmlxQmmParams &p,
    threadgroup float2  *part,
    uint2 tgid,
    uint sgid,
    uint lane
) {
    constexpr uint BN = 8u;
    constexpr uint GS_SHIFT = (GS == 32u) ? 5u : ((GS == 64u) ? 6u : 7u);
    const uint col0 = tgid.x * BN;
    const uint m0 = tgid.y * 16u;
    if (col0 >= p.N || m0 >= p.M) return;

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn_ = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    const uint r0a = m0 + fn_, r1a = r0a + 1u;
    const uint r0b = r0a + 8u, r1b = r0b + 1u;
    const uint r0a_s = min(r0a, p.M - 1u), r1a_s = min(r1a, p.M - 1u);
    const uint r0b_s = min(r0b, p.M - 1u), r1b_s = min(r1b, p.M - 1u);

    const uint c_l = col0 + fm;
    const uint c = min(c_l, p.N - 1u) + p.w_row_off;

    const uint K = p.K, w_k = p.w_k_stride ? p.w_k_stride : K;
    const uint KW = w_k >> 3u, G = w_k >> GS_SHIFT;
    const uint g_off = (GS == 32u) ? (fn_ >> 1u) : ((GS == 64u) ? (fn_ >> 2u) : 0u);
    const uint w_lane_off = fn_ * 2u;
    const device uint *w0 = W_q + (size_t)c * KW + w_lane_off;
    const device bfloat *s0 = scales + (size_t)c * G + g_off, *b0 = biases + (size_t)c * G + g_off;

    const device InT *x0a = X + (size_t)r0a_s * K + fm * 16u;
    const device InT *x1a = X + (size_t)r1a_s * K + fm * 16u;
    const device InT *x0b = X + (size_t)r0b_s * K + fm * 16u;
    const device InT *x1b = X + (size_t)r1b_s * K + fm * 16u;

    simdgroup_matrix<float, 8, 8> acca = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> accb = simdgroup_matrix<float, 8, 8>(0.0f);

    const uint k_step = WK * 128u;
    uint k = sgid * 128u;
    if (k < K) {
        const uint kw0 = k >> 3u, kg0 = k >> GS_SHIFT;
        uint4 wq = *((const device uint4 *)(w0 + kw0));
        half sc = half(s0[kg0]), bs = half(b0[kg0]);
        vec<half, 8> xa0 = dmlx_load_half8<InT>(x0a + k);
        vec<half, 8> xb0 = dmlx_load_half8<InT>(x0a + k + 8u);
        vec<half, 8> xa1 = dmlx_load_half8<InT>(x1a + k);
        vec<half, 8> xb1 = dmlx_load_half8<InT>(x1a + k + 8u);
        vec<half, 8> ya0 = dmlx_load_half8<InT>(x0b + k);
        vec<half, 8> yb0 = dmlx_load_half8<InT>(x0b + k + 8u);
        vec<half, 8> ya1 = dmlx_load_half8<InT>(x1b + k);
        vec<half, 8> yb1 = dmlx_load_half8<InT>(x1b + k + 8u);
        for (;;) {
            const uint kn = k + k_step;
            uint4 n_wq;
            half n_sc = 0.0h, n_bs = 0.0h;
            vec<half, 8> n_xa0, n_xb0, n_xa1, n_xb1, n_ya0, n_yb0, n_ya1, n_yb1;
            if (kn < K) {
                const uint kwn = kn >> 3u, kgn = kn >> GS_SHIFT;
                n_wq = *((const device uint4 *)(w0 + kwn));
                n_sc = half(s0[kgn]);
                n_bs = half(b0[kgn]);
                n_xa0 = dmlx_load_half8<InT>(x0a + kn);
                n_xb0 = dmlx_load_half8<InT>(x0a + kn + 8u);
                n_xa1 = dmlx_load_half8<InT>(x1a + kn);
                n_xb1 = dmlx_load_half8<InT>(x1a + kn + 8u);
                n_ya0 = dmlx_load_half8<InT>(x0b + kn);
                n_yb0 = dmlx_load_half8<InT>(x0b + kn + 8u);
                n_ya1 = dmlx_load_half8<InT>(x1b + kn);
                n_yb1 = dmlx_load_half8<InT>(x1b + kn + 8u);
            }
            DMLX_U4_MMA_STEP_M16(acca, accb, wq, sc, bs, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
            if (kn >= K) break;
            k = kn;
            wq = n_wq; sc = n_sc; bs = n_bs;
            xa0 = n_xa0; xb0 = n_xb0; xa1 = n_xa1; xb1 = n_xb1;
            ya0 = n_ya0; yb0 = n_yb0; ya1 = n_ya1; yb1 = n_yb1;
        }
    }

    if (sgid > 0u) {
        const uint base = (sgid - 1u) * 2u;
        part[(base + 0u) * 32u + lane] = float2(acca.thread_elements()[0], acca.thread_elements()[1]);
        part[(base + 1u) * 32u + lane] = float2(accb.thread_elements()[0], accb.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float2 ta = float2(acca.thread_elements()[0], acca.thread_elements()[1]);
        float2 tb = float2(accb.thread_elements()[0], accb.thread_elements()[1]);
        #pragma unroll
        for (uint wk = 0u; wk < WK - 1u; ++wk) {
            ta += part[(wk * 2u + 0u) * 32u + lane];
            tb += part[(wk * 2u + 1u) * 32u + lane];
        }
        if (c_l < p.N) {
            const uint y_stride = p.y_stride ? p.y_stride : p.N;
            if ((p.out_is_f32 & 1u) != 0u) {
                device float *Yf = (device float *)Y_raw;
                if (r0a < p.M) Yf[(size_t)r0a * y_stride + p.y_col_off + c_l] = ta.x;
                if (r1a < p.M) Yf[(size_t)r1a * y_stride + p.y_col_off + c_l] = ta.y;
                if (r0b < p.M) Yf[(size_t)r0b * y_stride + p.y_col_off + c_l] = tb.x;
                if (r1b < p.M) Yf[(size_t)r1b * y_stride + p.y_col_off + c_l] = tb.y;
            } else {
                device bfloat *Yb = (device bfloat *)Y_raw;
                if (r0a < p.M) Yb[(size_t)r0a * y_stride + p.y_col_off + c_l] = bfloat(ta.x);
                if (r1a < p.M) Yb[(size_t)r1a * y_stride + p.y_col_off + c_l] = bfloat(ta.y);
                if (r0b < p.M) Yb[(size_t)r0b * y_stride + p.y_col_off + c_l] = bfloat(tb.x);
                if (r1b < p.M) Yb[(size_t)r1b * y_stride + p.y_col_off + c_l] = bfloat(tb.y);
            }
        }
    }
}

struct DmlxSwiGluParams {
    uint M;
    uint N;
    uint K;
    uint out_is_f16;
};

static inline float2 dmlx_gelu_tanh2(float2 x) {
    const float2 c = clamp(0.7978845608028654f * (x + 0.044715f * x * x * x), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + tanh(c));
}

// Shared fused Q4_G64 SwiGLU / GeGLU for M=1..8 (BN=8, WK={6,8}, 192/256t, 3.5KB TG).
// Matching u4_m8's 2-accumulator / 3.5KB TG footprint with reads-first scale/bias loads eliminates
// register pressure and lifts dense gated MLP toward the 226+ GB/s DRAM ceiling.
template <typename InT, bool IS_GEGLU, uint WK>
static inline void dmlx_swiglu_q4_g64_u4_m8_impl(
    const device InT    *X,
    const device uint   *GW_q,
    const device bfloat *GS,
    const device bfloat *GB,
    const device uint   *UW_q,
    const device bfloat *US,
    const device bfloat *UB,
    device void         *Y_raw,
    constant DmlxSwiGluParams &p,
    threadgroup float2  *part,
    uint2 tgid,
    uint sgid,
    uint lane
) {
    constexpr uint BN = 8u;
    const uint col0 = tgid.x * BN;
    const uint m0 = tgid.y * 8u;
    if (col0 >= p.N || m0 >= p.M) return;

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn_ = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    const uint r0 = m0 + fn_, r1 = r0 + 1u;
    const uint r0_s = min(r0, p.M - 1u), r1_s = min(r1, p.M - 1u);

    const uint c0_l = col0 + fm;
    const uint c0 = min(c0_l, p.N - 1u);

    const uint K = p.K, KW = K >> 3u, G = K >> 6u;
    const uint g_off = fn_ >> 2u;
    const uint w_lane_off = fn_ * 2u;
    const device uint *gw0 = GW_q + (size_t)c0 * KW + w_lane_off;
    const device uint *uw0 = UW_q + (size_t)c0 * KW + w_lane_off;
    const device bfloat *gs0 = GS + (size_t)c0 * G + g_off, *gb0 = GB + (size_t)c0 * G + g_off;
    const device bfloat *us0 = US + (size_t)c0 * G + g_off, *ub0 = UB + (size_t)c0 * G + g_off;

    const device InT *x0 = X + (size_t)r0_s * K + fm * 16u;
    const device InT *x1 = X + (size_t)r1_s * K + fm * 16u;

    simdgroup_matrix<float, 8, 8> g0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> u0 = simdgroup_matrix<float, 8, 8>(0.0f);
    uint k = sgid * 128u;
    if (k < K) {
        uint kw = k >> 3u, kg = k >> 6u;
        uint4 gwq0 = *((const device uint4 *)(gw0 + kw));
        uint4 uwq0 = *((const device uint4 *)(uw0 + kw));
        half gsc0 = half(gs0[kg]), gbs0 = half(gb0[kg]);
        half usc0 = half(us0[kg]), ubs0 = half(ub0[kg]);
        for (; k < K; k += WK * 128u) {
            const vec<half, 8> xa0 = dmlx_load_half8<InT>(x0 + k);
            const vec<half, 8> xb0 = dmlx_load_half8<InT>(x0 + k + 8u);
            const vec<half, 8> xa1 = dmlx_load_half8<InT>(x1 + k);
            const vec<half, 8> xb1 = dmlx_load_half8<InT>(x1 + k + 8u);
            const uint kn = k + WK * 128u;
            uint4 n_gwq0 = gwq0, n_uwq0 = uwq0;
            half n_gsc0 = gsc0, n_gbs0 = gbs0, n_usc0 = usc0, n_ubs0 = ubs0;
            if (kn < K) {
                const uint kwn = kn >> 3u, kgn = kn >> 6u;
                n_gwq0 = *((const device uint4 *)(gw0 + kwn));
                n_uwq0 = *((const device uint4 *)(uw0 + kwn));
                n_gsc0 = half(gs0[kgn]); n_gbs0 = half(gb0[kgn]);
                n_usc0 = half(us0[kgn]); n_ubs0 = half(ub0[kgn]);
            }
            DMLX_U4_MMA_STEP_M8(g0, gwq0, gsc0, gbs0, xa0, xa1, xb0, xb1);
            DMLX_U4_MMA_STEP_M8(u0, uwq0, usc0, ubs0, xa0, xa1, xb0, xb1);
            gwq0 = n_gwq0; uwq0 = n_uwq0;
            gsc0 = n_gsc0; gbs0 = n_gbs0; usc0 = n_usc0; ubs0 = n_ubs0;
        }
    }

    if (sgid > 0u) {
        const uint base = (sgid - 1u) * 2u;
        part[(base + 0u) * 32u + lane] = float2(g0.thread_elements()[0], g0.thread_elements()[1]);
        part[(base + 1u) * 32u + lane] = float2(u0.thread_elements()[0], u0.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float2 gt0 = float2(g0.thread_elements()[0], g0.thread_elements()[1]);
        float2 ut0 = float2(u0.thread_elements()[0], u0.thread_elements()[1]);
        #pragma unroll
        for (uint wk = 0u; wk < WK - 1u; ++wk) {
            gt0 += part[(wk * 2u + 0u) * 32u + lane];
            ut0 += part[(wk * 2u + 1u) * 32u + lane];
        }
        const float2 o0 = (IS_GEGLU ? dmlx_gelu_tanh2(gt0) : (gt0 / (1.0f + exp(-gt0)))) * ut0;
        if (c0_l < p.N) {
            if (p.out_is_f16 != 0u) {
                device half *Yh = (device half *)Y_raw;
                if (r0 < p.M) Yh[(size_t)r0 * p.N + c0_l] = half(o0.x);
                if (r1 < p.M) Yh[(size_t)r1 * p.N + c0_l] = half(o0.y);
            } else {
                device bfloat *Yb = (device bfloat *)Y_raw;
                if (r0 < p.M) Yb[(size_t)r0 * p.N + c0_l] = bfloat(o0.x);
                if (r1 < p.M) Yb[(size_t)r1 * p.N + c0_l] = bfloat(o0.y);
            }
        }
    }
}

// Shared fused Q4_G64 SwiGLU / GeGLU for M=9..16 (BN=8, WK={6,8}, 192/256t, 4 accumulators, single dequant).
template <typename InT, bool IS_GEGLU, uint WK>
static inline void dmlx_swiglu_q4_g64_u4_m16_impl(
    const device InT    *X,
    const device uint   *GW_q,
    const device bfloat *GS,
    const device bfloat *GB,
    const device uint   *UW_q,
    const device bfloat *US,
    const device bfloat *UB,
    device void         *Y_raw,
    constant DmlxSwiGluParams &p,
    threadgroup float2  *part,
    uint2 tgid,
    uint sgid,
    uint lane
) {
    constexpr uint BN = 8u;
    const uint col0 = tgid.x * BN;
    const uint m0 = tgid.y * 16u;
    if (col0 >= p.N || m0 >= p.M) return;

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn_ = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    const uint r0a = m0 + fn_, r1a = r0a + 1u;
    const uint r0b = r0a + 8u, r1b = r0b + 1u;
    const uint r0a_s = min(r0a, p.M - 1u), r1a_s = min(r1a, p.M - 1u);
    const uint r0b_s = min(r0b, p.M - 1u), r1b_s = min(r1b, p.M - 1u);

    const uint c_l = col0 + fm;
    const uint c = min(c_l, p.N - 1u);

    const uint K = p.K, KW = K >> 3u, G = K >> 6u;
    const uint g_off = fn_ >> 2u;
    const uint w_lane_off = fn_ * 2u;
    const device uint *gw = GW_q + (size_t)c * KW + w_lane_off;
    const device uint *uw = UW_q + (size_t)c * KW + w_lane_off;
    const device bfloat *gs = GS + (size_t)c * G + g_off, *gb = GB + (size_t)c * G + g_off;
    const device bfloat *us = US + (size_t)c * G + g_off, *ub = UB + (size_t)c * G + g_off;

    const device InT *x0a = X + (size_t)r0a_s * K + fm * 16u;
    const device InT *x1a = X + (size_t)r1a_s * K + fm * 16u;
    const device InT *x0b = X + (size_t)r0b_s * K + fm * 16u;
    const device InT *x1b = X + (size_t)r1b_s * K + fm * 16u;

    simdgroup_matrix<float, 8, 8> ga = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> ua = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> gb_m = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> ub_m = simdgroup_matrix<float, 8, 8>(0.0f);
    uint k = sgid * 128u;
    if (k < K) {
        uint kw = k >> 3u, kg = k >> 6u;
        uint4 gwq = *((const device uint4 *)(gw + kw));
        uint4 uwq = *((const device uint4 *)(uw + kw));
        half gsc = half(gs[kg]), gbs = half(gb[kg]);
        half usc = half(us[kg]), ubs = half(ub[kg]);
        for (; k < K; k += WK * 128u) {
            const vec<half, 8> xa0 = dmlx_load_half8<InT>(x0a + k);
            const vec<half, 8> xb0 = dmlx_load_half8<InT>(x0a + k + 8u);
            const vec<half, 8> xa1 = dmlx_load_half8<InT>(x1a + k);
            const vec<half, 8> xb1 = dmlx_load_half8<InT>(x1a + k + 8u);
            const vec<half, 8> ya0 = dmlx_load_half8<InT>(x0b + k);
            const vec<half, 8> yb0 = dmlx_load_half8<InT>(x0b + k + 8u);
            const vec<half, 8> ya1 = dmlx_load_half8<InT>(x1b + k);
            const vec<half, 8> yb1 = dmlx_load_half8<InT>(x1b + k + 8u);
            const uint kn = k + WK * 128u;
            uint4 n_gwq = gwq, n_uwq = uwq;
            half n_gsc = gsc, n_gbs = gbs, n_usc = usc, n_ubs = ubs;
            if (kn < K) {
                const uint kwn = kn >> 3u, kgn = kn >> 6u;
                n_gwq = *((const device uint4 *)(gw + kwn));
                n_uwq = *((const device uint4 *)(uw + kwn));
                n_gsc = half(gs[kgn]); n_gbs = half(gb[kgn]);
                n_usc = half(us[kgn]); n_ubs = half(ub[kgn]);
            }
            DMLX_U4_MMA_STEP_M16(ga, gb_m, gwq, gsc, gbs, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
            DMLX_U4_MMA_STEP_M16(ua, ub_m, uwq, usc, ubs, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
            gwq = n_gwq; uwq = n_uwq;
            gsc = n_gsc; gbs = n_gbs; usc = n_usc; ubs = n_ubs;
        }
    }

    if (sgid > 0u) {
        const uint base = (sgid - 1u) * 4u;
        part[(base + 0u) * 32u + lane] = float2(ga.thread_elements()[0], ga.thread_elements()[1]);
        part[(base + 1u) * 32u + lane] = float2(ua.thread_elements()[0], ua.thread_elements()[1]);
        part[(base + 2u) * 32u + lane] = float2(gb_m.thread_elements()[0], gb_m.thread_elements()[1]);
        part[(base + 3u) * 32u + lane] = float2(ub_m.thread_elements()[0], ub_m.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float2 gta = float2(ga.thread_elements()[0], ga.thread_elements()[1]);
        float2 uta = float2(ua.thread_elements()[0], ua.thread_elements()[1]);
        float2 gtb = float2(gb_m.thread_elements()[0], gb_m.thread_elements()[1]);
        float2 utb = float2(ub_m.thread_elements()[0], ub_m.thread_elements()[1]);
        #pragma unroll
        for (uint wk = 0u; wk < WK - 1u; ++wk) {
            gta += part[(wk * 4u + 0u) * 32u + lane];
            uta += part[(wk * 4u + 1u) * 32u + lane];
            gtb += part[(wk * 4u + 2u) * 32u + lane];
            utb += part[(wk * 4u + 3u) * 32u + lane];
        }
        const float2 oa = (IS_GEGLU ? dmlx_gelu_tanh2(gta) : (gta / (1.0f + exp(-gta)))) * uta;
        const float2 ob = (IS_GEGLU ? dmlx_gelu_tanh2(gtb) : (gtb / (1.0f + exp(-gtb)))) * utb;
        if (c_l < p.N) {
            if (p.out_is_f16 != 0u) {
                device half *Yh = (device half *)Y_raw;
                if (r0a < p.M) Yh[(size_t)r0a * p.N + c_l] = half(oa.x);
                if (r1a < p.M) Yh[(size_t)r1a * p.N + c_l] = half(oa.y);
                if (r0b < p.M) Yh[(size_t)r0b * p.N + c_l] = half(ob.x);
                if (r1b < p.M) Yh[(size_t)r1b * p.N + c_l] = half(ob.y);
            } else {
                device bfloat *Yb = (device bfloat *)Y_raw;
                if (r0a < p.M) Yb[(size_t)r0a * p.N + c_l] = bfloat(oa.x);
                if (r1a < p.M) Yb[(size_t)r1a * p.N + c_l] = bfloat(oa.y);
                if (r0b < p.M) Yb[(size_t)r0b * p.N + c_l] = bfloat(ob.x);
                if (r1b < p.M) Yb[(size_t)r1b * p.N + c_l] = bfloat(ob.y);
            }
        }
    }
}

#define DMLX_DEFINE_GATED_U4(NAME, INTYPE, IMPL, IS_GEGLU, WK_VAL, ACC_CNT) \
kernel void NAME( \
    const device INTYPE *X      [[buffer(0)]], \
    const device uint   *GW_q   [[buffer(1)]], \
    const device bfloat *GS     [[buffer(2)]], \
    const device bfloat *GB     [[buffer(3)]], \
    const device uint   *UW_q   [[buffer(4)]], \
    const device bfloat *US     [[buffer(5)]], \
    const device bfloat *UB     [[buffer(6)]], \
    device void         *Y_raw  [[buffer(7)]], \
    constant DmlxSwiGluParams &p [[buffer(8)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint sgid  [[simdgroup_index_in_threadgroup]], \
    uint lane  [[thread_index_in_simdgroup]] \
) { \
    threadgroup float2 part[(WK_VAL - 1) * ACC_CNT * 32]; \
    IMPL<INTYPE, IS_GEGLU, WK_VAL>(X, GW_q, GS, GB, UW_q, US, UB, Y_raw, p, part, tgid, sgid, lane); \
}

DMLX_DEFINE_GATED_U4(dmlx_swiglu_q4_g64_u4_m8_f16,       half,   dmlx_swiglu_q4_g64_u4_m8_impl,  false, 8u, 2)
DMLX_DEFINE_GATED_U4(dmlx_swiglu_q4_g64_u4_m8_bf16,      bfloat, dmlx_swiglu_q4_g64_u4_m8_impl,  false, 8u, 2)
DMLX_DEFINE_GATED_U4(dmlx_swiglu_q4_g64_u4_m8_wk6_f16,   half,   dmlx_swiglu_q4_g64_u4_m8_impl,  false, 6u, 2)
DMLX_DEFINE_GATED_U4(dmlx_swiglu_q4_g64_u4_m8_wk6_bf16,  bfloat, dmlx_swiglu_q4_g64_u4_m8_impl,  false, 6u, 2)
DMLX_DEFINE_GATED_U4(dmlx_swiglu_q4_g64_u4_m16_f16,      half,   dmlx_swiglu_q4_g64_u4_m16_impl, false, 8u, 4)
DMLX_DEFINE_GATED_U4(dmlx_swiglu_q4_g64_u4_m16_bf16,     bfloat, dmlx_swiglu_q4_g64_u4_m16_impl, false, 8u, 4)
DMLX_DEFINE_GATED_U4(dmlx_swiglu_q4_g64_u4_m16_wk6_f16,  half,   dmlx_swiglu_q4_g64_u4_m16_impl, false, 6u, 4)
DMLX_DEFINE_GATED_U4(dmlx_swiglu_q4_g64_u4_m16_wk6_bf16, bfloat, dmlx_swiglu_q4_g64_u4_m16_impl, false, 6u, 4)
DMLX_DEFINE_GATED_U4(dmlx_geglu_q4_g64_u4_m8_f16,        half,   dmlx_swiglu_q4_g64_u4_m8_impl,  true,  8u, 2)
DMLX_DEFINE_GATED_U4(dmlx_geglu_q4_g64_u4_m8_bf16,       bfloat, dmlx_swiglu_q4_g64_u4_m8_impl,  true,  8u, 2)
DMLX_DEFINE_GATED_U4(dmlx_geglu_q4_g64_u4_m8_wk6_f16,    half,   dmlx_swiglu_q4_g64_u4_m8_impl,  true,  6u, 2)
DMLX_DEFINE_GATED_U4(dmlx_geglu_q4_g64_u4_m8_wk6_bf16,   bfloat, dmlx_swiglu_q4_g64_u4_m8_impl,  true,  6u, 2)
DMLX_DEFINE_GATED_U4(dmlx_geglu_q4_g64_u4_m16_f16,       half,   dmlx_swiglu_q4_g64_u4_m16_impl, true,  8u, 4)
DMLX_DEFINE_GATED_U4(dmlx_geglu_q4_g64_u4_m16_bf16,      bfloat, dmlx_swiglu_q4_g64_u4_m16_impl, true,  8u, 4)
DMLX_DEFINE_GATED_U4(dmlx_geglu_q4_g64_u4_m16_wk6_f16,   half,   dmlx_swiglu_q4_g64_u4_m16_impl, true,  6u, 4)
DMLX_DEFINE_GATED_U4(dmlx_geglu_q4_g64_u4_m16_wk6_bf16,  bfloat, dmlx_swiglu_q4_g64_u4_m16_impl, true,  6u, 4)
#undef DMLX_DEFINE_GATED_U4
#undef DMLX_U4_MMA_STEP_M8
#undef DMLX_U4_MMA_STEP_M16

#define DMLX_DEFINE_QMM_U4(NAME, INTYPE, IMPL, WK_VAL, GS_VAL) \
kernel void NAME( \
    const device INTYPE *X      [[buffer(0)]], \
    const device uint   *W_q    [[buffer(1)]], \
    const device bfloat *scales [[buffer(2)]], \
    const device bfloat *biases [[buffer(3)]], \
    device void         *Y_raw  [[buffer(4)]], \
    constant DmlxQmmParams &p   [[buffer(5)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint sgid  [[simdgroup_index_in_threadgroup]], \
    uint lane  [[thread_index_in_simdgroup]] \
) { \
    threadgroup float2 part[(WK_VAL - 1) * 2 * 32]; \
    IMPL<INTYPE, WK_VAL, GS_VAL>(X, W_q, scales, biases, Y_raw, p, part, tgid, sgid, lane); \
}

DMLX_DEFINE_QMM_U4(dmlx_qmm_q4_g64_u4_m8_f16,        half,   dmlx_qmm_q4_gs_u4_m8_impl,  8u, 64u)
DMLX_DEFINE_QMM_U4(dmlx_qmm_q4_g64_u4_m8_bf16,       bfloat, dmlx_qmm_q4_gs_u4_m8_impl,  8u, 64u)
DMLX_DEFINE_QMM_U4(dmlx_qmm_q4_g64_u4_m8_wk6_f16,    half,   dmlx_qmm_q4_gs_u4_m8_impl,  6u, 64u)
DMLX_DEFINE_QMM_U4(dmlx_qmm_q4_g64_u4_m8_wk6_bf16,   bfloat, dmlx_qmm_q4_gs_u4_m8_impl,  6u, 64u)
DMLX_DEFINE_QMM_U4(dmlx_qmm_q4_g64_u4_m16_f16,       half,   dmlx_qmm_q4_gs_u4_m16_impl, 8u, 64u)
DMLX_DEFINE_QMM_U4(dmlx_qmm_q4_g64_u4_m16_bf16,      bfloat, dmlx_qmm_q4_gs_u4_m16_impl, 8u, 64u)
DMLX_DEFINE_QMM_U4(dmlx_qmm_q4_g64_u4_m16_wk6_f16,   half,   dmlx_qmm_q4_gs_u4_m16_impl, 6u, 64u)
DMLX_DEFINE_QMM_U4(dmlx_qmm_q4_g64_u4_m16_wk6_bf16,  bfloat, dmlx_qmm_q4_gs_u4_m16_impl, 6u, 64u)
DMLX_DEFINE_QMM_U4(dmlx_qmm_q4_gs32_u4_m8_f16,       half,   dmlx_qmm_q4_gs_u4_m8_impl,  8u, 32u)
DMLX_DEFINE_QMM_U4(dmlx_qmm_q4_gs32_u4_m8_bf16,      bfloat, dmlx_qmm_q4_gs_u4_m8_impl,  8u, 32u)
DMLX_DEFINE_QMM_U4(dmlx_qmm_q4_gs32_u4_m16_f16,      half,   dmlx_qmm_q4_gs_u4_m16_impl, 8u, 32u)
DMLX_DEFINE_QMM_U4(dmlx_qmm_q4_gs32_u4_m16_bf16,     bfloat, dmlx_qmm_q4_gs_u4_m16_impl, 8u, 32u)
DMLX_DEFINE_QMM_U4(dmlx_qmm_q4_gs128_u4_m8_f16,      half,   dmlx_qmm_q4_gs_u4_m8_impl,  8u, 128u)
DMLX_DEFINE_QMM_U4(dmlx_qmm_q4_gs128_u4_m8_bf16,     bfloat, dmlx_qmm_q4_gs_u4_m8_impl,  8u, 128u)
DMLX_DEFINE_QMM_U4(dmlx_qmm_q4_gs128_u4_m16_f16,     half,   dmlx_qmm_q4_gs_u4_m16_impl, 8u, 128u)
DMLX_DEFINE_QMM_U4(dmlx_qmm_q4_gs128_u4_m16_bf16,    bfloat, dmlx_qmm_q4_gs_u4_m16_impl, 8u, 128u)
#undef DMLX_DEFINE_QMM_U4
