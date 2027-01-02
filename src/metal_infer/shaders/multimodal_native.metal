#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

static inline float mm_erf_approx(float x) {
    float a = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float y = 1.0f - poly * exp(-a * a);
    return x >= 0.0f ? y : -y;
}

static inline float mm_gelu_exact(float x) {
    return 0.5f * x * (1.0f + mm_erf_approx(x * 0.7071067811865475f));
}

static inline float mm_gelu_tanh(float x) {
    float c = clamp(0.7978845608028654f * (x + 0.044715f * x * x * x), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + tanh(c));
}

static inline float mm_silu(float x) {
    if (x >= 0.0f) return x / (1.0f + exp(-x));
    float ex = exp(clamp(x, -80.0f, 0.0f));
    return x * ex / (1.0f + ex);
}

// 32x32 tiled simdgroup GEMM: Y[M, N] = X[M, K] @ W[N, K]^T (+ bias) (+ Y if add_res)
// 4 simdgroups (128 threads), arranged 2x2; each simdgroup computes a 16x16 tile (2x2 of 8x8).
struct GemmParams {
    int32_t M;
    int32_t N;
    int32_t K;
    int32_t has_bias;
    int32_t w_is_bf16;
    int32_t add_res;
};

static inline void mm_mma_step(
    thread simdgroup_float8x8 acc[2][2],
    simdgroup_float8x8 a0, simdgroup_float8x8 a1,
    simdgroup_float8x8 b0, simdgroup_float8x8 b1
) {
    simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
    simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
    simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
    simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
}

static inline void mm_mma_tg_k16(
    thread simdgroup_float8x8 acc[2][2],
    threadgroup const float As[32][17],
    threadgroup const float Bs[16][33],
    uint sg_r, uint sg_c
) {
    #pragma unroll
    for (uint kk = 0; kk < 16; kk += 8) {
        simdgroup_float8x8 a0, a1, b0, b1;
        simdgroup_load(a0, &As[sg_r + 0][kk], 17);
        simdgroup_load(a1, &As[sg_r + 8][kk], 17);
        simdgroup_load(b0, &Bs[kk][sg_c + 0], 33);
        simdgroup_load(b1, &Bs[kk][sg_c + 8], 33);
        mm_mma_step(acc, a0, a1, b0, b1);
    }
}

// Direct register-to-device epilogue (avoids 4.2 KiB tg.Cs staging and final barrier).
static inline void mm_reg_epilogue(
    thread simdgroup_float8x8 acc[2][2],
    device const uchar* Braw,
    device float* Y,
    constant GemmParams& p,
    int32_t bm, int32_t bn,
    uint sg_r, uint sg_c, uint lane
) {
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    device const bfloat* Bbf = (device const bfloat*)Braw;
    device const float*  Bf  = (device const float*)Braw;
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        const int32_t gm = bm + int32_t(sg_r + i * 8u + fm);
        if (gm >= p.M) continue;
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            const int32_t gn0 = bn + int32_t(sg_c + j * 8u + fn);
            #pragma unroll
            for (uint e = 0u; e < 2u; ++e) {
                const int32_t gn = gn0 + int32_t(e);
                if (gn < p.N) {
                    float v = acc[i][j].thread_elements()[e];
                    if (p.has_bias) v += p.w_is_bf16 ? float(Bbf[gn]) : Bf[gn];
                    const size_t yidx = (size_t)gm * (size_t)p.N + (size_t)gn;
                    if (p.add_res) v += Y[yidx];
                    Y[yidx] = v;
                }
            }
        }
    }
}

static inline void mm_mma_direct_k16(
    thread simdgroup_float8x8 acc[2][2],
    device const float* X,
    device const float* Wf,
    device const bfloat* Wbf,
    int32_t bm, int32_t bn, int32_t K, int32_t k_main,
    int32_t w_is_bf16, uint sg_r, uint sg_c
) {
    if (!w_is_bf16) {
        for (int32_t k0 = 0; k0 < k_main; k0 += 16) {
            #pragma unroll
            for (uint kk = 0; kk < 16; kk += 8) {
                simdgroup_float8x8 a0, a1, b0, b1;
                simdgroup_load(a0, X + (size_t)(bm + sg_r + 0) * K + k0 + kk, (ulong)K);
                simdgroup_load(a1, X + (size_t)(bm + sg_r + 8) * K + k0 + kk, (ulong)K);
                simdgroup_load(b0, Wf + (size_t)(bn + sg_c + 0) * K + k0 + kk, (ulong)K, ulong2(0), true);
                simdgroup_load(b1, Wf + (size_t)(bn + sg_c + 8) * K + k0 + kk, (ulong)K, ulong2(0), true);
                mm_mma_step(acc, a0, a1, b0, b1);
            }
        }
    }
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310)
    else {
        for (int32_t k0 = 0; k0 < k_main; k0 += 16) {
            #pragma unroll
            for (uint kk = 0; kk < 16; kk += 8) {
                simdgroup_float8x8 a0, a1, b0, b1;
                simdgroup_matrix<bfloat, 8, 8> kb0, kb1;
                simdgroup_load(a0, X + (size_t)(bm + sg_r + 0) * K + k0 + kk, (ulong)K);
                simdgroup_load(a1, X + (size_t)(bm + sg_r + 8) * K + k0 + kk, (ulong)K);
                simdgroup_load(kb0, Wbf + (size_t)(bn + sg_c + 0) * K + k0 + kk, (ulong)K, ulong2(0), true);
                simdgroup_load(kb1, Wbf + (size_t)(bn + sg_c + 8) * K + k0 + kk, (ulong)K, ulong2(0), true);
                b0.thread_elements()[0] = float(kb0.thread_elements()[0]);
                b0.thread_elements()[1] = float(kb0.thread_elements()[1]);
                b1.thread_elements()[0] = float(kb1.thread_elements()[0]);
                b1.thread_elements()[1] = float(kb1.thread_elements()[1]);
                mm_mma_step(acc, a0, a1, b0, b1);
            }
        }
    }
#endif
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310)
// 0 B static threadgroup memory, 0 barriers fast path for aligned (M%32==0, N%32==0, K%16==0).
// Keeps full on-chip SRAM available for L1/registers under M3+ Dynamic Caching.
kernel void mm_gemm_interior(
    device const float*   X    [[buffer(0)]],
    device const uchar*   Wraw [[buffer(1)]],
    device const uchar*   Braw [[buffer(2)]],
    device float*         Y    [[buffer(3)]],
    constant GemmParams&  p    [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  sgid                 [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]]
) {
    const int32_t bm = int32_t(tgid.y) * 32;
    const int32_t bn = int32_t(tgid.x) * 32;
    const uint sg_r = (sgid >> 1) * 16;
    const uint sg_c = (sgid & 1) * 16;

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    mm_mma_direct_k16(acc, X, (device const float*)Wraw, (device const bfloat*)Wraw,
        bm, bn, p.K, p.K, p.w_is_bf16, sg_r, sg_c);
    mm_reg_epilogue(acc, Braw, Y, p, bm, bn, sg_r, sg_c, lane);
}
#endif

kernel void mm_gemm_tiled(
    device const float*   X    [[buffer(0)]],
    device const uchar*   Wraw [[buffer(1)]],
    device const uchar*   Braw [[buffer(2)]],
    device float*         Y    [[buffer(3)]],
    constant GemmParams&  p    [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  sgid                 [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]]
) {
    const int32_t bm = int32_t(tgid.y) * 32;
    const int32_t bn = int32_t(tgid.x) * 32;

    threadgroup float As[32][17];
    threadgroup float Bs[16][33];

    const uint sg_r = (sgid >> 1) * 16;
    const uint sg_c = (sgid & 1) * 16;

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const bfloat* Wbf = (device const bfloat*)Wraw;
    device const float*  Wf  = (device const float*)Wraw;
    const bool interior = (bm + 32 <= p.M) && (bn + 32 <= p.N);
    int32_t k0 = 0;

    if (interior
#if !(defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310))
        && !p.w_is_bf16
#endif
    ) {
        const int32_t k_main = p.K & ~15;
        mm_mma_direct_k16(acc, X, Wf, Wbf, bm, bn, p.K, k_main, p.w_is_bf16, sg_r, sg_c);
        k0 = k_main;
    }

    // Edge tiles and odd-K tail fallback.
    for (; k0 < p.K; k0 += 16) {
        for (uint idx = tid; idx < 32 * 16; idx += 128) {
            uint r = idx >> 4, c = idx & 15;
            int32_t gm = bm + int32_t(r), gn = bn + int32_t(r), gk = k0 + int32_t(c);
            As[r][c] = (gm < p.M && gk < p.K) ? X[(size_t)gm * p.K + gk] : 0.0f;
            Bs[c][r] = (gn < p.N && gk < p.K)
                ? (p.w_is_bf16 ? float(Wbf[(size_t)gn * p.K + gk]) : Wf[(size_t)gn * p.K + gk])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm_mma_tg_k16(acc, As, Bs, sg_r, sg_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    mm_reg_epilogue(acc, Braw, Y, p, bm, bn, sg_r, sg_c, lane);
}

struct NormParams {
    int32_t M;
    int32_t D;
    float   eps;
    int32_t wb_is_bf16;
    int32_t has_bias;
    int32_t centered;
};

kernel void mm_layernorm(
    device const float*  X    [[buffer(0)]],
    device const uchar*  Wraw [[buffer(1)]],
    device const uchar*  Braw [[buffer(2)]],
    device float*        Y    [[buffer(3)]],
    constant NormParams& p    [[buffer(4)]],
    uint row                  [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint tgs                  [[threads_per_threadgroup]]
) {
    if (int32_t(row) >= p.M) return;
    device const float* xr = X + (size_t)row * p.D;
    device float*       yr = Y + (size_t)row * p.D;

    float sum = 0.0f;
    for (int32_t i = int32_t(tid); i < p.D; i += int32_t(tgs)) sum += xr[i];
    const uint n_sg = (tgs + 31u) >> 5u;
    threadgroup float red[8];
    float sg_val = simd_sum(sum);
    if ((tid & 31u) == 0u) red[tid >> 5u] = sg_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float tot = simd_sum((tid < n_sg) ? red[tid] : 0.0f);
        if (tid == 0u) red[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = red[0] / float(p.D);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float var = 0.0f;
    for (int32_t i = int32_t(tid); i < p.D; i += int32_t(tgs)) {
        float d = xr[i] - mean;
        var += d * d;
    }
    sg_val = simd_sum(var);
    if ((tid & 31u) == 0u) red[tid >> 5u] = sg_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float tot = simd_sum((tid < n_sg) ? red[tid] : 0.0f);
        if (tid == 0u) red[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = rsqrt(red[0] / float(p.D) + p.eps);

    device const bfloat* Wbf = (device const bfloat*)Wraw;
    device const float*  Wf  = (device const float*)Wraw;
    device const bfloat* Bbf = (device const bfloat*)Braw;
    device const float*  Bf  = (device const float*)Braw;

    for (int32_t i = int32_t(tid); i < p.D; i += int32_t(tgs)) {
        float w = p.wb_is_bf16 ? float(Wbf[i]) : Wf[i];
        float b = p.has_bias ? (p.wb_is_bf16 ? float(Bbf[i]) : Bf[i]) : 0.0f;
        yr[i] = (xr[i] - mean) * inv_std * w + b;
    }
}

kernel void mm_rmsnorm(
    device const float*  X    [[buffer(0)]],
    device const uchar*  Wraw [[buffer(1)]],
    device float*        Y    [[buffer(2)]],
    constant NormParams& p    [[buffer(3)]],
    uint row                  [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint tgs                  [[threads_per_threadgroup]]
) {
    if (int32_t(row) >= p.M) return;
    device const float* xr = X + (size_t)row * p.D;
    device float*       yr = Y + (size_t)row * p.D;

    float sq = 0.0f;
    for (int32_t i = int32_t(tid); i < p.D; i += int32_t(tgs)) sq += xr[i] * xr[i];
    const uint n_sg = (tgs + 31u) >> 5u;
    threadgroup float red[8];
    float sg_sq = simd_sum(sq);
    if ((tid & 31u) == 0u) red[tid >> 5u] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float tot = simd_sum((tid < n_sg) ? red[tid] : 0.0f);
        if (tid == 0u) red[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt(red[0] / float(p.D) + p.eps);

    device const bfloat* Wbf = (device const bfloat*)Wraw;
    device const float*  Wf  = (device const float*)Wraw;

    for (int32_t i = int32_t(tid); i < p.D; i += int32_t(tgs)) {
        float w = 1.0f;
        if (p.has_bias) {
            w = p.wb_is_bf16 ? float(Wbf[i]) : Wf[i];
            if (p.centered) w += 1.0f;
        }
        yr[i] = xr[i] * inv_rms * w;
    }
}

kernel void mm_act(
    device const float* X [[buffer(0)]],
    device float*       Y [[buffer(1)]],
    constant int32_t& count [[buffer(2)]],
    constant int32_t& kind  [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (int32_t(gid) >= count) return;
    float x = X[gid];
    if (kind == 0) Y[gid] = mm_gelu_exact(x);
    else if (kind == 1) Y[gid] = mm_gelu_tanh(x);
    else Y[gid] = mm_silu(x);
}

kernel void mm_geglu(
    device const float* G [[buffer(0)]],
    device const float* U [[buffer(1)]],
    device float*       Y [[buffer(2)]],
    constant int32_t& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (int32_t(gid) >= count) return;
    Y[gid] = mm_gelu_tanh(G[gid]) * U[gid];
}

kernel void mm_add(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float*       Y [[buffer(2)]],
    constant int32_t& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (int32_t(gid) >= count) return;
    Y[gid] = A[gid] + B[gid];
}

struct MulAddParams {
    int32_t M;
    int32_t D;
    int32_t scale_is_bf16;
};

kernel void mm_mul_add_vec(
    device const float*   X    [[buffer(0)]],
    device const uchar*   Sraw [[buffer(1)]],
    device float*         Y    [[buffer(2)]],
    constant MulAddParams& p   [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int32_t d = int32_t(gid.x);
    int32_t m = int32_t(gid.y);
    if (d >= p.D || m >= p.M) return;
    float s = p.scale_is_bf16 ? float(((device const bfloat*)Sraw)[d]) : ((device const float*)Sraw)[d];
    size_t idx = (size_t)m * p.D + d;
    Y[idx] += X[idx] * s;
}

struct Rope2dParams {
    int32_t N;
    int32_t num_heads;
    int32_t head_dim;
};

kernel void mm_rope_2d(
    device float*          X   [[buffer(0)]],
    device const float*    Cos [[buffer(1)]],
    device const float*    Sin [[buffer(2)]],
    constant Rope2dParams& p   [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    int32_t half_d = p.head_dim >> 1;
    int32_t d = int32_t(gid.x);
    int32_t h = int32_t(gid.y);
    int32_t n = int32_t(gid.z);
    if (d >= half_d || h >= p.num_heads || n >= p.N) return;
    size_t base = ((size_t)n * p.num_heads + h) * p.head_dim;
    float c = Cos[(size_t)n * half_d + d];
    float s = Sin[(size_t)n * half_d + d];
    float x0 = X[base + d];
    float x1 = X[base + d + half_d];
    X[base + d]          = x0 * c - x1 * s;
    X[base + d + half_d] = x1 * c + x0 * s;
}

kernel void mm_rope_2d_split(
    device float*          X   [[buffer(0)]],
    device const float*    Cos [[buffer(1)]],
    device const float*    Sin [[buffer(2)]],
    constant Rope2dParams& p   [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    int32_t half_d = p.head_dim >> 1;
    int32_t q = half_d >> 1;
    int32_t d = int32_t(gid.x);
    int32_t h = int32_t(gid.y);
    int32_t n = int32_t(gid.z);
    if (d >= half_d || h >= p.num_heads || n >= p.N) return;
    int32_t part = d / q;
    int32_t k = d - part * q;
    size_t base = ((size_t)n * p.num_heads + h) * p.head_dim + (size_t)part * (size_t)half_d + (size_t)k;
    float c = Cos[(size_t)n * half_d + d];
    float s = Sin[(size_t)n * half_d + d];
    float x0 = X[base];
    float x1 = X[base + q];
    X[base]     = x0 * c - x1 * s;
    X[base + q] = x1 * c + x0 * s;
}

kernel void mm_rope_interleaved(
    device float*          X   [[buffer(0)]],
    device const float*    Cos [[buffer(1)]],
    device const float*    Sin [[buffer(2)]],
    constant Rope2dParams& p   [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    int32_t half_d = p.head_dim >> 1;
    int32_t pair = int32_t(gid.x);
    int32_t h = int32_t(gid.y);
    int32_t n = int32_t(gid.z);
    if (pair >= half_d || h >= p.num_heads || n >= p.N) return;
    int32_t d = pair * 2;
    size_t base = ((size_t)n * p.num_heads + h) * p.head_dim + d;
    size_t coff = (size_t)n * p.head_dim + d;
    float c = Cos[coff];
    float s = Sin[coff];
    float x0 = X[base];
    float x1 = X[base + 1];
    X[base]     = x0 * c - x1 * s;
    X[base + 1] = x1 * c + x0 * s;
}

kernel void mm_split_qkv(
    device const float*    QKV [[buffer(0)]],
    device float*          Q   [[buffer(1)]],
    device float*          K   [[buffer(2)]],
    device float*          V   [[buffer(3)]],
    constant Rope2dParams& p   [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int32_t hd_tot = p.num_heads * p.head_dim;
    int32_t d = int32_t(gid.x);
    int32_t n = int32_t(gid.y);
    if (d >= hd_tot || n >= p.N) return;
    size_t src = (size_t)n * (size_t)(3 * hd_tot);
    size_t dst = (size_t)n * (size_t)hd_tot + d;
    Q[dst] = QKV[src + d];
    K[dst] = QKV[src + hd_tot + d];
    V[dst] = QKV[src + 2 * hd_tot + d];
}

struct MhaParams {
    int32_t N;
    int32_t num_heads;
    int32_t num_kv_heads;
    int32_t head_dim;
    float   scale;
    int32_t block_size;
    int32_t num_spans;
};

// One simdgroup (32 threads) per (query_pos n, head h); online softmax over keys in span.
kernel void mm_mha(
    device const float*   Q  [[buffer(0)]],
    device const float*   K  [[buffer(1)]],
    device const float*   V  [[buffer(2)]],
    device float*         O  [[buffer(3)]],
    device const int32_t* cu [[buffer(4)]],
    constant MhaParams&   p  [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint  lane               [[thread_index_in_simdgroup]]
) {
    int32_t h = int32_t(tgid.x);
    int32_t n = int32_t(tgid.y);
    if (h >= p.num_heads || n >= p.N) return;

    int32_t k_start = 0;
    int32_t k_end = p.N;
    if (p.num_spans > 0) {
        for (int32_t s = 0; s < p.num_spans; ++s) {
            int32_t a = clamp(cu[s], 0, p.N);
            int32_t b = clamp(cu[s + 1], a, p.N);
            if (n >= a && n < b) {
                k_start = a;
                k_end = b;
                break;
            }
        }
    } else if (p.block_size > 0) {
        int32_t blk = n / p.block_size;
        k_start = blk * p.block_size;
        k_end = min(k_start + p.block_size, p.N);
    }

    int32_t kvh = (h * p.num_kv_heads) / p.num_heads;
    device const float* q_ptr = Q + ((size_t)n * p.num_heads + h) * p.head_dim;

    // Support head_dim up to 128 (<= 4 floats per lane in 32-lane simdgroup)
    float qv[4] = {0, 0, 0, 0};
    float ov[4] = {0, 0, 0, 0};
    int32_t n_iters = (p.head_dim + 31) / 32;
    for (int32_t it = 0; it < n_iters; ++it) {
        int32_t d = int32_t(lane) + it * 32;
        if (d < p.head_dim) qv[it] = q_ptr[d];
    }

    float m_i = -1e38f;
    float l_i = 0.0f;

    for (int32_t kn = k_start; kn < k_end; ++kn) {
        device const float* k_ptr = K + ((size_t)kn * p.num_kv_heads + kvh) * p.head_dim;
        float dot = 0.0f;
        for (int32_t it = 0; it < n_iters; ++it) {
            int32_t d = int32_t(lane) + it * 32;
            if (d < p.head_dim) dot += qv[it] * k_ptr[d];
        }
        dot = simd_sum(dot) * p.scale;

        float m_new = max(m_i, dot);
        float alpha = exp(m_i - m_new);
        float beta  = exp(dot - m_new);
        l_i = l_i * alpha + beta;

        device const float* v_ptr = V + ((size_t)kn * p.num_kv_heads + kvh) * p.head_dim;
        for (int32_t it = 0; it < n_iters; ++it) {
            int32_t d = int32_t(lane) + it * 32;
            float vv = (d < p.head_dim) ? v_ptr[d] : 0.0f;
            ov[it] = ov[it] * alpha + beta * vv;
        }
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    device float* o_ptr = O + ((size_t)n * p.num_heads + h) * p.head_dim;
    for (int32_t it = 0; it < n_iters; ++it) {
        int32_t d = int32_t(lane) + it * 32;
        if (d < p.head_dim) o_ptr[d] = ov[it] * inv_l;
    }
}

struct Conv2dParams {
    int32_t B;
    int32_t Hin;
    int32_t Win;
    int32_t Hout;
    int32_t Wout;
    int32_t Cin;
    int32_t Cout;
    int32_t wb_is_bf16;
};

kernel void mm_conv2d_s2p1_gelu(
    device const float*    In   [[buffer(0)]],
    device const uchar*    Wraw [[buffer(1)]],
    device const uchar*    Braw [[buffer(2)]],
    device float*          Out  [[buffer(3)]],
    constant Conv2dParams& p    [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    int32_t co = int32_t(gid.x);
    int32_t wo = int32_t(gid.y);
    int32_t bh = int32_t(gid.z);
    if (co >= p.Cout || wo >= p.Wout || bh >= p.B * p.Hout) return;
    int32_t b = bh / p.Hout;
    int32_t ho = bh - b * p.Hout;

    device const bfloat* Wbf = (device const bfloat*)Wraw;
    device const float*  Wf  = (device const float*)Wraw;
    device const bfloat* Bbf = (device const bfloat*)Braw;
    device const float*  Bf  = (device const float*)Braw;

    float acc = p.wb_is_bf16 ? float(Bbf[co]) : Bf[co];
    size_t w_co_base = (size_t)co * 9 * p.Cin;
    for (int32_t kh = 0; kh < 3; ++kh) {
        int32_t hi = ho * 2 - 1 + kh;
        if (hi < 0 || hi >= p.Hin) continue;
        for (int32_t kw = 0; kw < 3; ++kw) {
            int32_t wi = wo * 2 - 1 + kw;
            if (wi < 0 || wi >= p.Win) continue;
            size_t in_base = (((size_t)b * p.Hin + hi) * p.Win + wi) * p.Cin;
            size_t w_base  = w_co_base + ((size_t)kh * 3 + kw) * p.Cin;
            for (int32_t ci = 0; ci < p.Cin; ++ci) {
                float wv = p.wb_is_bf16 ? float(Wbf[w_base + ci]) : Wf[w_base + ci];
                acc += In[in_base + ci] * wv;
            }
        }
    }
    size_t out_idx = (((size_t)b * p.Hout + ho) * p.Wout + wo) * p.Cout + co;
    Out[out_idx] = mm_gelu_exact(acc);
}
