// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

#ifndef DMLX_METAL_PREFILL_GEMM_KERNELS_H
#define DMLX_METAL_PREFILL_GEMM_KERNELS_H

static const char *const kDmlxPrefillGemmMSL = R"MSL(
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

    const uint k_words = p.K >> 3;
    const uint k_groups = p.K >> 6;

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
            const uint2 w2 = (w_base + 1 < k_words)
                ? *((const device uint2 *)(W + (ulong)gn * k_words + w_base))
                : uint2((w_base < k_words) ? W[(ulong)gn * k_words + w_base] : 0u, 0u);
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
)MSL";

// Metal 4 MPP (MetalPerformancePrimitives) dense BF16 Prefill GEMM.
// Empirically 1.11x-1.27x faster than hand-written simdgroup_matrix on M4 Pro
// (and automatically uses NAX on M5/M6) while keeping native bfloat inputs.
static const char *const kDmlxPrefillGemmMppMSL = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

struct DmlxQmmParams {
    uint M;
    uint N;
    uint K;
    uint out_is_f32;
    uint y_stride;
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

template <typename InT>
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
    constexpr int BM = 32, BN_TG = 64, BN_SG = 32, BK = 32;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint m0 = tgid.y * BM;
    const uint n0 = tgid.x * BN_TG + sg * BN_SG;
    const uint K = p.K;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint G = K >> 6u;
    const uint KW = K >> 3u;
    const uint n_steps = K >> 5u;
    const bool full_m = (m0 + BM <= p.M) || ((p.out_is_f32 & 2u) != 0u);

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

    const uint n_row = n0 + lane;
    const bool n_ok = n_row < p.N;
    device const uint *wr_base = W_q + (size_t)n_row * KW;
    device const bfloat *sc_base = scales + (size_t)n_row * G;
    device const bfloat *bi_base = biases + (size_t)n_row * G;
    threadgroup half4 *bd0 = (threadgroup half4 *)(b0_ptr + lane * BK);
    threadgroup half4 *bd1 = (threadgroup half4 *)(b1_ptr + lane * BK);

    // Spread starting K-step across column tiles to avoid L2 lockstep misses on X.
    const uint tile_id = tgid.x * 2u + sg;
    const uint step_first = (n_steps > 1u) ? (uint((ulong((tile_id * 40503u) & 0xFFFFu) * n_steps) >> 16u)) : 0u;

    // Preload step_first payload & metadata; dequant happens inside the loop so DRAM loads overlap op.run().
    uint4 wv_cur = uint4(0u);
    half sc_cur = half(0.0h), bi_cur = half(0.0h);
    uint cur_g = step_first >> 1u;
    if (n_ok) {
        wv_cur = *((device const uint4 *)(wr_base + cur_g * 8u + (step_first & 1u) * 4u));
        sc_cur = half(sc_base[cur_g]);
        bi_cur = half(bi_base[cur_g]);
    }

    if (full_m) {
        auto tA = tensor(X + (size_t)m0 * K, dextents<int, 2>{int(K), BM}, array<int, 2>{1, int(K)});
        for (uint iter = 0; iter < n_steps; ++iter) {
            threadgroup half4 *bd_cur = (iter & 1u) ? bd1 : bd0;
            if (n_ok) {
                dmlx_mpp_dequant_q4_32_half(wv_cur, sc_cur, bi_cur, bd_cur);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) bd_cur[i] = half4(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint step = (step_first + iter < n_steps) ? (step_first + iter) : (step_first + iter - n_steps);
            const uint next_iter = iter + 1u;
            if (next_iter < n_steps && n_ok) {
                const uint nxt = (step_first + next_iter < n_steps) ? (step_first + next_iter) : (step_first + next_iter - n_steps);
                const uint gn = nxt >> 1u;
                wv_cur = *((device const uint4 *)(wr_base + gn * 8u + (nxt & 1u) * 4u));
                if (gn != cur_g) {
                    sc_cur = half(sc_base[gn]);
                    bi_cur = half(bi_base[gn]);
                    cur_g = gn;
                }
            }
            auto sa = tA.template slice<BK, BM>(int(step * BK), 0);
            if (iter & 1u) op.run(sa, tB1, acc);
            else op.run(sa, tB0, acc);
        }
    } else {
        for (uint iter = 0; iter < n_steps; ++iter) {
            threadgroup half4 *bd_cur = (iter & 1u) ? bd1 : bd0;
            if (n_ok) {
                dmlx_mpp_dequant_q4_32_half(wv_cur, sc_cur, bi_cur, bd_cur);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) bd_cur[i] = half4(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint step = (step_first + iter < n_steps) ? (step_first + iter) : (step_first + iter - n_steps);
            const uint next_iter = iter + 1u;
            if (next_iter < n_steps && n_ok) {
                const uint nxt = (step_first + next_iter < n_steps) ? (step_first + next_iter) : (step_first + next_iter - n_steps);
                const uint gn = nxt >> 1u;
                wv_cur = *((device const uint4 *)(wr_base + gn * 8u + (nxt & 1u) * 4u));
                if (gn != cur_g) {
                    sc_cur = half(sc_base[gn]);
                    bi_cur = half(bi_base[gn]);
                    cur_g = gn;
                }
            }
            auto sa = tX.slice(int(step * BK), int(m0));
            if (iter & 1u) op.run(sa, tB1, acc);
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
            const uint rm = m0 + idx[1], cn = n0 + idx[0];
            if (rm < p.M && cn < p.N) Yf[(size_t)rm * y_stride + cn] = acc[i];
        }
    } else {
        device bfloat *Yb = (device bfloat *)Y;
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            const uint rm = m0 + idx[1], cn = n0 + idx[0];
            if (rm < p.M && cn < p.N) Yb[(size_t)rm * y_stride + cn] = bfloat(acc[i]);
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
    const uint G = K >> 6u;
    const uint KW = K >> 3u;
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
    const uint n_row = n0 + wr;
    const bool n_ok = (n_row < p.N);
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
            Y[(size_t)row * y_stride + col] = bfloat(acc[i]);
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

kernel void dmlx_prefill_gemm_q4_g64_f16_mpp(
    device half *X               [[buffer(0)]],
    device const uint *W_q       [[buffer(1)]],
    device const bfloat *scales  [[buffer(2)]],
    device const bfloat *biases  [[buffer(3)]],
    device void *Y               [[buffer(4)]],
    constant DmlxQmmParams &p    [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    threadgroup half Bs[4 * 32 * 32];
    dmlx_prefill_gemm_q4_g64_sg1_mpp_impl<half>(X, W_q, scales, biases, Y, p, Bs, tgid, tid);
}

kernel void dmlx_prefill_gemm_q4_g64_bf16_mpp(
    device bfloat *X             [[buffer(0)]],
    device const uint *W_q       [[buffer(1)]],
    device const bfloat *scales  [[buffer(2)]],
    device const bfloat *biases  [[buffer(3)]],
    device void *Y               [[buffer(4)]],
    constant DmlxQmmParams &p    [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    threadgroup half Bs[4 * 32 * 32];
    dmlx_prefill_gemm_q4_g64_sg1_mpp_impl<bfloat>(X, W_q, scales, biases, Y, p, Bs, tgid, tid);
}
)MSL";

#endif // DMLX_METAL_PREFILL_GEMM_KERNELS_H
