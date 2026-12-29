// Prepended with `metal_common.metal` at library compile time.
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

// Direct register-to-device store for 4x4 8x8 MMA accumulators (eliminates 32 barriers/SG).
static inline void dmlx_mma_store_32x32(
    thread simdgroup_matrix<float, 8, 8> acc[4][4],
    device void *Y_raw,
    uint out_is_f32,
    uint m0, uint n0, uint sg_m, uint sg_n,
    uint M, uint N, uint y_stride,
    uint lane)
{
    const uint fm = dmlx_mma_fm(lane);
    const uint fn = dmlx_mma_fn(lane);
    device float *Yf = (device float *)Y_raw;
    device bfloat *Yb = (device bfloat *)Y_raw;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint r = m0 + sg_m + i * 8u + fm;
        if (r < M) {
            const ulong row_base = (ulong)r * y_stride;
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uint c = n0 + sg_n + j * 8u + fn;
                const float v0 = acc[i][j].thread_elements()[0];
                const float v1 = acc[i][j].thread_elements()[1];
                if (out_is_f32) {
                    if (c < N) Yf[row_base + c] = v0;
                    if (c + 1u < N) Yf[row_base + c + 1u] = v1;
                } else {
                    if (c < N) Yb[row_base + c] = bfloat(v0);
                    if (c + 1u < N) Yb[row_base + c + 1u] = bfloat(v1);
                }
            }
        }
    }
}

template <typename InT, typename InVec4>
static inline void dmlx_stage_mat_64x32_half(
    const device InT *src, uint rows, uint K, uint row0, uint k0, uint row, uint col_base,
    threadgroup half *dst, uint stride
) {
    const uint gr = row0 + row;
    threadgroup half *d = dst + row * stride + col_base;
    if (gr < rows && ((K & 3u) == 0u) && (k0 + col_base + 16u) <= K) {
        const device InVec4 *s4 = (const device InVec4 *)(src + (ulong)gr * K + k0 + col_base);
        #pragma unroll
        for (uint v = 0; v < 4; ++v) {
            const InVec4 tmp = s4[v];
            *((threadgroup half4 *)(d + v * 4u)) = half4(half(tmp[0]), half(tmp[1]), half(tmp[2]), half(tmp[3]));
        }
    } else {
        #pragma unroll
        for (uint c = 0; c < 16u; ++c) {
            const uint gk = k0 + col_base + c;
            d[c] = (gr < rows && gk < K) ? half(src[(ulong)gr * K + gk]) : half(0.0h);
        }
    }
}

static inline void dmlx_stage_q4_64x32_half(
    const device uint *W, const device bfloat *S, const device bfloat *B,
    uint N, uint k_words_in, uint k_words, uint k_groups, uint n0, uint k0, uint row, uint word_off,
    threadgroup half *dst
) {
    const uint gn = n0 + row;
    threadgroup half *b_dst = dst + row * DMLX_B_STRIDE + word_off * 8u;
    if (gn < N) {
        const uint g = k0 >> 6;
        const half2 sc2 = half2(half(S[(ulong)gn * k_groups + g]));
        const half2 bi2 = half2(half(B[(ulong)gn * k_groups + g]));
        const uint w_base = (k0 >> 3) + word_off;
        const uint2 w2 = (w_base + 1u < k_words_in)
            ? *((const device uint2 *)(W + (ulong)gn * k_words + w_base))
            : uint2((w_base < k_words_in) ? W[(ulong)gn * k_words + w_base] : 0u, 0u);
        dmlx_dequant_q4_word_to_half(w2.x, sc2, bi2, b_dst + 0);
        dmlx_dequant_q4_word_to_half(w2.y, sc2, bi2, b_dst + 8);
    } else {
        #pragma unroll
        for (uint v = 0; v < 4; ++v) *((threadgroup half4 *)(b_dst + v * 4u)) = half4(0.0h);
    }
}

// Double-buffered 64x64x32 FP16 MMA GEMM (20.5 KB TG, 1 barrier per K-tile).
// IS_Q4=true: affine Q4 g64 weights; IS_Q4=false: dense BF16 weights.
template <bool IS_Q4, typename InT, typename InVec4>
static inline void dmlx_prefill_mma64_impl(
    const device InT    *X,
    const device void   *W_raw,
    const device bfloat *S,
    const device bfloat *B,
    device void         *Y_raw,
    constant DmlxQmmParams &p,
    threadgroup half    *As_raw,
    threadgroup half    *Bs_raw,
    uint3 tgid, uint tid, uint sg
) {
    const uint m0 = tgid.y * DMLX_BM;
    const uint n0 = tgid.x * DMLX_BN;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint sg_m = (sg >> 1) * 32u;
    const uint sg_n = (sg & 1) * 32u;
    constexpr uint A_TILE = DMLX_BM * DMLX_A_STRIDE;
    constexpr uint B_TILE = DMLX_BN * DMLX_B_STRIDE;

    simdgroup_matrix<float, 8, 8> acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

    const uint k_words_in = p.K >> 3;
    const uint w_k = p.w_k_stride ? p.w_k_stride : p.K;
    const uint k_words = w_k >> 3;
    const uint k_groups = w_k >> 6;
    const uint row = tid >> 1;
    const uint col_base = (tid & 1) * 16u;
    const uint word_off = (tid & 1) * 2u;
    const device uint *Wq = (const device uint *)W_raw;
    const device bfloat *Wb = (const device bfloat *)W_raw;

    const uint n_tiles = (p.K + DMLX_BK - 1u) / DMLX_BK;
    const bool direct_x = (sizeof(InT) == 2 && !is_same<InT, bfloat>::value) && (m0 + DMLX_BM <= p.M) && ((p.K & 31u) == 0u);
    if (n_tiles > 0u) {
        if (!direct_x) dmlx_stage_mat_64x32_half<InT, InVec4>(X, p.M, p.K, m0, 0u, row, col_base, As_raw, DMLX_A_STRIDE);
        if (IS_Q4) dmlx_stage_q4_64x32_half(Wq, S, B, p.N, k_words_in, k_words, k_groups, n0, 0u, row, word_off, Bs_raw);
        else       dmlx_stage_mat_64x32_half<bfloat, bfloat4>(Wb, p.N, p.K, n0, 0u, row, col_base, Bs_raw, DMLX_B_STRIDE);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint t = 0u; t < n_tiles; ++t) {
        const uint cur = t & 1u;
        const uint nxt = cur ^ 1u;
        threadgroup half *As_cur = As_raw + cur * A_TILE;
        threadgroup half *Bs_cur = Bs_raw + cur * B_TILE;
        if (t + 1u < n_tiles) {
            const uint kn = (t + 1u) * DMLX_BK;
            if (!direct_x) dmlx_stage_mat_64x32_half<InT, InVec4>(X, p.M, p.K, m0, kn, row, col_base, As_raw + nxt * A_TILE, DMLX_A_STRIDE);
            if (IS_Q4) dmlx_stage_q4_64x32_half(Wq, S, B, p.N, k_words_in, k_words, k_groups, n0, kn, row, word_off, Bs_raw + nxt * B_TILE);
            else       dmlx_stage_mat_64x32_half<bfloat, bfloat4>(Wb, p.N, p.K, n0, kn, row, col_base, Bs_raw + nxt * B_TILE, DMLX_B_STRIDE);
        }
        const uint k0 = t * DMLX_BK;
        #pragma unroll
        for (uint kk = 0; kk < DMLX_BK; kk += 8) {
            simdgroup_matrix<half, 8, 8> ma[4], mb[4];
            if (direct_x) {
                #pragma unroll
                for (uint i = 0; i < 4; ++i)
                    simdgroup_load(ma[i], (const device half *)X + ulong(m0 + sg_m + i * 8u) * ulong(p.K) + k0 + kk, p.K, ulong2(0, 0), false);
            } else {
                #pragma unroll
                for (uint i = 0; i < 4; ++i)
                    simdgroup_load(ma[i], As_cur + (sg_m + i * 8u) * DMLX_A_STRIDE + kk, DMLX_A_STRIDE, ulong2(0, 0), false);
            }
            #pragma unroll
            for (uint j = 0; j < 4; ++j)
                simdgroup_load(mb[j], Bs_cur + (sg_n + j * 8u) * DMLX_B_STRIDE + kk, DMLX_B_STRIDE, ulong2(0, 0), true);
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
        }
        if (t + 1u < n_tiles) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    dmlx_mma_store_32x32(acc, Y_raw, p.out_is_f32, m0, n0, sg_m, sg_n, p.M, p.N, (IS_Q4 && p.y_stride) ? p.y_stride : p.N, tid & 31u);
}

kernel void dmlx_prefill_qmm_q4_g64(
    const device bfloat *X [[buffer(0)]], const device uint *W [[buffer(1)]],
    const device bfloat *S [[buffer(2)]], const device bfloat *B [[buffer(3)]],
    device void *Y_raw [[buffer(4)]], constant DmlxQmmParams &p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[2 * DMLX_BM * DMLX_A_STRIDE];
    threadgroup half Bs[2 * DMLX_BN * DMLX_B_STRIDE];
    dmlx_prefill_mma64_impl<true, bfloat, bfloat4>(X, W, S, B, Y_raw, p, As, Bs, tgid, tid, sg);
}

kernel void dmlx_prefill_qmm_q4_g64_f16(
    const device half *X [[buffer(0)]], const device uint *W [[buffer(1)]],
    const device bfloat *S [[buffer(2)]], const device bfloat *B [[buffer(3)]],
    device void *Y_raw [[buffer(4)]], constant DmlxQmmParams &p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[2 * DMLX_BM * DMLX_A_STRIDE];
    threadgroup half Bs[2 * DMLX_BN * DMLX_B_STRIDE];
    dmlx_prefill_mma64_impl<true, half, half4>(X, W, S, B, Y_raw, p, As, Bs, tgid, tid, sg);
}

kernel void dmlx_prefill_gemm_bf16(
    const device bfloat *X [[buffer(0)]], const device bfloat *W [[buffer(1)]],
    device void *Y_raw [[buffer(2)]], constant DmlxQmmParams &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[2 * DMLX_BM * DMLX_A_STRIDE];
    threadgroup half Bs[2 * DMLX_BN * DMLX_B_STRIDE];
    dmlx_prefill_mma64_impl<false, bfloat, bfloat4>(X, W, nullptr, nullptr, Y_raw, p, As, Bs, tgid, tid, sg);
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

static inline void dmlx_ds_store_row_pair_n(
    device void *Y_raw, uint out_is_f32, uint y_stride, uint y_col_off, uint M, uint N,
    uint r0, uint r1, uint c0, uint c1, uint c2, uint c3,
    float2 t0, float2 t1, float2 t2, float2 t3, bool four_cols)
{
    const uint rows[2] = { r0, r1 };
    for (uint ri = 0u; ri < 2u; ++ri) {
        const uint r = rows[ri];
        if (r >= M) continue;
        const size_t base = (size_t)r * y_stride + y_col_off;
        const float v0 = (ri == 0u) ? t0.x : t0.y;
        const float v1 = (ri == 0u) ? t1.x : t1.y;
        const float v2 = (ri == 0u) ? t2.x : t2.y;
        const float v3 = (ri == 0u) ? t3.x : t3.y;
        if ((out_is_f32 & 1u) != 0u) {
            device float *Yf = (device float *)Y_raw;
            if (c0 < N) Yf[base + c0] = v0;
            if (c1 < N) Yf[base + c1] = v1;
            if (four_cols && c2 < N) Yf[base + c2] = v2;
            if (four_cols && c3 < N) Yf[base + c3] = v3;
        } else {
            device bfloat *Yb = (device bfloat *)Y_raw;
            if (c0 < N) Yb[base + c0] = bfloat(v0);
            if (c1 < N) Yb[base + c1] = bfloat(v1);
            if (four_cols && c2 < N) Yb[base + c2] = bfloat(v2);
            if (four_cols && c3 < N) Yb[base + c3] = bfloat(v3);
        }
    }
}

static inline void dmlx_ds_reduce_store4(
    threadgroup float2 *part, uint sgid, uint lane,
    device void *Y_raw, constant DmlxQmmParams &p,
    uint r0, uint r1, uint col0, uint fm,
    float2 o0, float2 o1, float2 o2, float2 o3)
{
    if (sgid > 0u) {
        const uint base = (sgid - 1u) * 4u;
        part[(base + 0u) * 32u + lane] = o0;
        part[(base + 1u) * 32u + lane] = o1;
        part[(base + 2u) * 32u + lane] = o2;
        part[(base + 3u) * 32u + lane] = o3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        #pragma unroll
        for (uint wk = 0u; wk < 7u; ++wk) {
            o0 += part[(wk * 4u + 0u) * 32u + lane];
            o1 += part[(wk * 4u + 1u) * 32u + lane];
            o2 += part[(wk * 4u + 2u) * 32u + lane];
            o3 += part[(wk * 4u + 3u) * 32u + lane];
        }
        dmlx_ds_store_row_pair_n(Y_raw, p.out_is_f32, p.y_stride ? p.y_stride : p.N, p.y_col_off, p.M, p.N,
            r0, r1, col0 + fm, col0 + 8u + fm, col0 + 16u + fm, col0 + 24u + fm, o0, o1, o2, o3, true);
    }
}

template <typename InT, bool IS_M16>
static inline void dmlx_ds_col_step(
    thread float2 &out_a, thread float2 &out_b,
    uint2 wq, float sc, float bi,
    vec<InT, 8> xa0, vec<InT, 8> xa1, vec<InT, 8> xb0, vec<InT, 8> xb1,
    float2 xsum_a, float2 xsum_b)
{
    simdgroup_matrix<float, 8, 8> da = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> db = simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint t = 0u; t < 8u; ++t) {
        simdgroup_matrix<InT, 8, 8> ma, mba;
        dmlx_ds_unpack_pair<InT>(wq, t, ma);
        mba.thread_elements()[0] = xa0[t];
        mba.thread_elements()[1] = xa1[t];
        simdgroup_multiply_accumulate(da, ma, mba, da);
        if (IS_M16) {
            simdgroup_matrix<InT, 8, 8> mbb;
            mbb.thread_elements()[0] = xb0[t];
            mbb.thread_elements()[1] = xb1[t];
            simdgroup_multiply_accumulate(db, ma, mbb, db);
        }
    }
    const float badj = fma(-16.0f, sc, bi);
    out_a = fma(float2(da.thread_elements()[0], da.thread_elements()[1]), sc, fma(xsum_a, badj, out_a));
    if (IS_M16) {
        out_b = fma(float2(db.thread_elements()[0], db.thread_elements()[1]), sc, fma(xsum_b, badj, out_b));
    }
}

template <typename InT, bool IS_M16>
static inline void dmlx_qmm_q4_g64_ds_impl(
    const device InT *X, const device uint *W_q,
    const device bfloat *scales, const device bfloat *biases,
    device void *Y_raw, constant DmlxQmmParams &p,
    threadgroup float2 *part, uint2 tgid, uint sgid, uint lane)
{
    constexpr uint BN = 32u, WK = 8u;
    const uint col0 = tgid.x * BN;
    const uint m0 = tgid.y * (IS_M16 ? 16u : 8u);
    if (col0 >= p.N || m0 >= p.M) return;

    const uint fm = dmlx_mma_fm(lane), fn_ = dmlx_mma_fn(lane);
    const uint r0a = m0 + fn_, r1a = r0a + 1u;
    const uint r0b = r0a + 8u, r1b = r0b + 1u;
    const uint n_last = p.N - 1u;
    const uint c0 = min(col0 +  0u + fm, n_last) + p.w_row_off;
    const uint c1 = min(col0 +  8u + fm, n_last) + p.w_row_off;
    const uint c2 = min(col0 + 16u + fm, n_last) + p.w_row_off;
    const uint c3 = min(col0 + 24u + fm, n_last) + p.w_row_off;

    const uint w_k = p.w_k_stride ? p.w_k_stride : p.K;
    const uint KW = w_k >> 3u, G_w = w_k >> 6u, G = p.K >> 6u;
    const device uint *w0 = W_q + (size_t)c0 * KW + fn_, *w1 = W_q + (size_t)c1 * KW + fn_;
    const device uint *w2 = W_q + (size_t)c2 * KW + fn_, *w3 = W_q + (size_t)c3 * KW + fn_;
    const device bfloat *s0 = scales + (size_t)c0 * G_w, *b0 = biases + (size_t)c0 * G_w;
    const device bfloat *s1 = scales + (size_t)c1 * G_w, *b1 = biases + (size_t)c1 * G_w;
    const device bfloat *s2 = scales + (size_t)c2 * G_w, *b2 = biases + (size_t)c2 * G_w;
    const device bfloat *s3 = scales + (size_t)c3 * G_w, *b3 = biases + (size_t)c3 * G_w;

    const device InT *x0a = X + (size_t)min(r0a, p.M - 1u) * p.K + fm * 8u;
    const device InT *x1a = X + (size_t)min(r1a, p.M - 1u) * p.K + fm * 8u;
    const device InT *x0b = IS_M16 ? (X + (size_t)min(r0b, p.M - 1u) * p.K + fm * 8u) : x0a;
    const device InT *x1b = IS_M16 ? (X + (size_t)min(r1b, p.M - 1u) * p.K + fm * 8u) : x1a;

    float2 o0a = float2(0.0f), o1a = float2(0.0f), o2a = float2(0.0f), o3a = float2(0.0f);
    float2 o0b = float2(0.0f), o1b = float2(0.0f), o2b = float2(0.0f), o3b = float2(0.0f);

    for (uint g = sgid; g < G; g += WK) {
        const vec<InT, 8> xa0 = *((const device vec<InT, 8> *)(x0a + g * 64u));
        const vec<InT, 8> xa1 = *((const device vec<InT, 8> *)(x1a + g * 64u));
        const vec<InT, 8> xb0 = IS_M16 ? *((const device vec<InT, 8> *)(x0b + g * 64u)) : xa0;
        const vec<InT, 8> xb1 = IS_M16 ? *((const device vec<InT, 8> *)(x1b + g * 64u)) : xa1;
        const uint2 wq0 = *((const device uint2 *)(w0 + g * 8u));
        const uint2 wq1 = *((const device uint2 *)(w1 + g * 8u));
        const uint2 wq2 = *((const device uint2 *)(w2 + g * 8u));
        const uint2 wq3 = *((const device uint2 *)(w3 + g * 8u));
        const float2 xsa = dmlx_ds_xsum64<InT>(xa0, xa1);
        const float2 xsb = IS_M16 ? dmlx_ds_xsum64<InT>(xb0, xb1) : float2(0.0f);
        dmlx_ds_col_step<InT, IS_M16>(o0a, o0b, wq0, float(s0[g]), float(b0[g]), xa0, xa1, xb0, xb1, xsa, xsb);
        dmlx_ds_col_step<InT, IS_M16>(o1a, o1b, wq1, float(s1[g]), float(b1[g]), xa0, xa1, xb0, xb1, xsa, xsb);
        dmlx_ds_col_step<InT, IS_M16>(o2a, o2b, wq2, float(s2[g]), float(b2[g]), xa0, xa1, xb0, xb1, xsa, xsb);
        dmlx_ds_col_step<InT, IS_M16>(o3a, o3b, wq3, float(s3[g]), float(b3[g]), xa0, xa1, xb0, xb1, xsa, xsb);
    }

    dmlx_ds_reduce_store4(part, sgid, lane, Y_raw, p, r0a, r1a, col0, fm, o0a, o1a, o2a, o3a);
    if (IS_M16) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dmlx_ds_reduce_store4(part, sgid, lane, Y_raw, p, r0b, r1b, col0, fm, o0b, o1b, o2b, o3b);
    }
}

#define DMLX_DEFINE_DS_QMM(NAME, INTYPE, IS_M16) \
kernel void NAME( \
    const device INTYPE *X [[buffer(0)]], const device uint *W_q [[buffer(1)]], \
    const device bfloat *scales [[buffer(2)]], const device bfloat *biases [[buffer(3)]], \
    device void *Y_raw [[buffer(4)]], constant DmlxQmmParams &p [[buffer(5)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup float2 part[7 * 4 * 32]; \
    dmlx_qmm_q4_g64_ds_impl<INTYPE, IS_M16>(X, W_q, scales, biases, Y_raw, p, part, tgid, sgid, lane); \
}

DMLX_DEFINE_DS_QMM(dmlx_qmm_q4_g64_ds_m8_f16,   half,   false)
DMLX_DEFINE_DS_QMM(dmlx_qmm_q4_g64_ds_m8_bf16,  bfloat, false)
DMLX_DEFINE_DS_QMM(dmlx_qmm_q4_g64_ds_m16_f16,  half,   true)
DMLX_DEFINE_DS_QMM(dmlx_qmm_q4_g64_ds_m16_bf16, bfloat, true)
#undef DMLX_DEFINE_DS_QMM

// Strided-K WK={6,8} (192/256 threads/TG) Q4_G64 QMM for M<=8 (BN=16) and M<=16 (BN=8) with reads-first K-loop prefetching.
template <typename InT, uint WK, bool IS_M16>
static inline void dmlx_qmm_q4_g64_u4_impl(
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
    constexpr uint BN = IS_M16 ? 8u : 16u;
    const uint col0 = tgid.x * BN;
    const uint m0 = tgid.y * (IS_M16 ? 16u : 8u);
    if (col0 >= p.N || m0 >= p.M) return;

    const uint fm = dmlx_mma_fm(lane), fn_ = dmlx_mma_fn(lane);
    const uint r0a = m0 + fn_, r1a = r0a + 1u;
    const uint r0b = r0a + 8u, r1b = r0b + 1u;
    const uint c0_l = col0 + fm;
    const uint c1_l = col0 + 8u + fm;
    const uint c0 = min(c0_l, p.N - 1u) + p.w_row_off;
    const uint c1 = min(c1_l, p.N - 1u) + p.w_row_off;

    const uint K = p.K, w_k = p.w_k_stride ? p.w_k_stride : K;
    const uint KW = w_k >> 3u, G = w_k >> 6u;
    const uint g_off = fn_ >> 2u;
    const uint w_lane_off = fn_ * 2u;
    const device uint *w0 = W_q + (size_t)c0 * KW + w_lane_off;
    const device uint *w1 = W_q + (size_t)c1 * KW + w_lane_off;
    const device bfloat *s0 = scales + (size_t)c0 * G + g_off, *b0 = biases + (size_t)c0 * G + g_off;
    const device bfloat *s1 = scales + (size_t)c1 * G + g_off, *b1 = biases + (size_t)c1 * G + g_off;

    const device InT *x0a = X + (size_t)min(r0a, p.M - 1u) * K + fm * 16u;
    const device InT *x1a = X + (size_t)min(r1a, p.M - 1u) * K + fm * 16u;
    const device InT *x0b = IS_M16 ? (X + (size_t)min(r0b, p.M - 1u) * K + fm * 16u) : x0a;
    const device InT *x1b = IS_M16 ? (X + (size_t)min(r1b, p.M - 1u) * K + fm * 16u) : x1a;

    simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);

    const uint k_step = WK * 128u;
    uint k = sgid * 128u;
    if (k < K) {
        const uint kw0 = k >> 3u, kg0 = k >> 6u;
        vec<half, 8> xa0 = dmlx_load_h8(x0a + k), xb0 = dmlx_load_h8(x0a + k + 8u);
        vec<half, 8> xa1 = dmlx_load_h8(x1a + k), xb1 = dmlx_load_h8(x1a + k + 8u);
        vec<half, 8> ya0, yb0, ya1, yb1;
        if (IS_M16) {
            ya0 = dmlx_load_h8(x0b + k); yb0 = dmlx_load_h8(x0b + k + 8u);
            ya1 = dmlx_load_h8(x1b + k); yb1 = dmlx_load_h8(x1b + k + 8u);
        }
        uint4 wq0 = *((const device uint4 *)(w0 + kw0));
        uint4 wq1 = IS_M16 ? uint4(0u) : *((const device uint4 *)(w1 + kw0));
        half sc0 = half(s0[kg0]), bs0 = half(b0[kg0]);
        half sc1 = IS_M16 ? 0.0h : half(s1[kg0]), bs1 = IS_M16 ? 0.0h : half(b1[kg0]);
        for (;;) {
            const uint kn = k + k_step;
            vec<half, 8> n_xa0, n_xb0, n_xa1, n_xb1, n_ya0, n_yb0, n_ya1, n_yb1;
            uint4 n_wq0, n_wq1;
            half n_sc0 = 0.0h, n_bs0 = 0.0h, n_sc1 = 0.0h, n_bs1 = 0.0h;
            if (kn < K) {
                const uint kwn = kn >> 3u, kgn = kn >> 6u;
                n_xa0 = dmlx_load_h8(x0a + kn); n_xb0 = dmlx_load_h8(x0a + kn + 8u);
                n_xa1 = dmlx_load_h8(x1a + kn); n_xb1 = dmlx_load_h8(x1a + kn + 8u);
                if (IS_M16) {
                    n_ya0 = dmlx_load_h8(x0b + kn); n_yb0 = dmlx_load_h8(x0b + kn + 8u);
                    n_ya1 = dmlx_load_h8(x1b + kn); n_yb1 = dmlx_load_h8(x1b + kn + 8u);
                }
                n_wq0 = *((const device uint4 *)(w0 + kwn));
                n_sc0 = half(s0[kgn]); n_bs0 = half(b0[kgn]);
                if (!IS_M16) {
                    n_wq1 = *((const device uint4 *)(w1 + kwn));
                    n_sc1 = half(s1[kgn]); n_bs1 = half(b1[kgn]);
                }
            }
            if (IS_M16) {
                DMLX_Q4_HALF_MMA_STEP_M16(acc0, acc1, wq0, sc0, bs0, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
            } else {
                DMLX_Q4_HALF_MMA_STEP(acc0, wq0, sc0, bs0, xa0, xa1, xb0, xb1);
                DMLX_Q4_HALF_MMA_STEP(acc1, wq1, sc1, bs1, xa0, xa1, xb0, xb1);
            }
            if (kn >= K) break;
            k = kn;
            xa0 = n_xa0; xb0 = n_xb0; xa1 = n_xa1; xb1 = n_xb1;
            if (IS_M16) { ya0 = n_ya0; yb0 = n_yb0; ya1 = n_ya1; yb1 = n_yb1; }
            wq0 = n_wq0; sc0 = n_sc0; bs0 = n_bs0;
            if (!IS_M16) { wq1 = n_wq1; sc1 = n_sc1; bs1 = n_bs1; }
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
        if (!IS_M16) {
            dmlx_ds_store_row_pair_n(Y_raw, p.out_is_f32, p.y_stride ? p.y_stride : p.N, p.y_col_off, p.M, p.N,
                r0a, r1a, c0_l, c1_l, 0u, 0u, a0, a1, float2(0.0f), float2(0.0f), false);
        } else if (c0_l < p.N) {
            const uint y_stride = p.y_stride ? p.y_stride : p.N;
            if ((p.out_is_f32 & 1u) != 0u) {
                device float *Yf = (device float *)Y_raw;
                if (r0a < p.M) Yf[(size_t)r0a * y_stride + p.y_col_off + c0_l] = a0.x;
                if (r1a < p.M) Yf[(size_t)r1a * y_stride + p.y_col_off + c0_l] = a0.y;
                if (r0b < p.M) Yf[(size_t)r0b * y_stride + p.y_col_off + c0_l] = a1.x;
                if (r1b < p.M) Yf[(size_t)r1b * y_stride + p.y_col_off + c0_l] = a1.y;
            } else {
                device bfloat *Yb = (device bfloat *)Y_raw;
                if (r0a < p.M) Yb[(size_t)r0a * y_stride + p.y_col_off + c0_l] = bfloat(a0.x);
                if (r1a < p.M) Yb[(size_t)r1a * y_stride + p.y_col_off + c0_l] = bfloat(a0.y);
                if (r0b < p.M) Yb[(size_t)r0b * y_stride + p.y_col_off + c0_l] = bfloat(a1.x);
                if (r1b < p.M) Yb[(size_t)r1b * y_stride + p.y_col_off + c0_l] = bfloat(a1.y);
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

// Unified fused Q4_G64 SwiGLU / GeGLU for M<=8 (IS_M16=false) and M=9..16 (IS_M16=true).
template <typename InT, bool IS_GEGLU, uint WK, bool IS_M16>
static inline void dmlx_swiglu_q4_g64_u4_impl(
    const device InT *X,
    const device uint *GW_q, const device bfloat *GS, const device bfloat *GB,
    const device uint *UW_q, const device bfloat *US, const device bfloat *UB,
    device void *Y_raw, constant DmlxSwiGluParams &p,
    threadgroup float2 *part, uint2 tgid, uint sgid, uint lane)
{
    constexpr uint BN = 8u;
    constexpr uint ACC_CNT = IS_M16 ? 4u : 2u;
    const uint col0 = tgid.x * BN;
    const uint m0 = tgid.y * (IS_M16 ? 16u : 8u);
    if (col0 >= p.N || m0 >= p.M) return;

    const uint fm = dmlx_mma_fm(lane), fn_ = dmlx_mma_fn(lane);
    const uint r0a = m0 + fn_, r1a = r0a + 1u;
    const uint r0b = r0a + 8u, r1b = r0b + 1u;
    const uint c_l = col0 + fm;
    const uint c = min(c_l, p.N - 1u);

    const uint K = p.K, KW = K >> 3u, G = K >> 6u;
    const uint g_off = fn_ >> 2u, w_lane_off = fn_ * 2u;
    const device uint *gw = GW_q + (size_t)c * KW + w_lane_off;
    const device uint *uw = UW_q + (size_t)c * KW + w_lane_off;
    const device bfloat *gs = GS + (size_t)c * G + g_off, *gb = GB + (size_t)c * G + g_off;
    const device bfloat *us = US + (size_t)c * G + g_off, *ub = UB + (size_t)c * G + g_off;

    const device InT *x0a = X + (size_t)min(r0a, p.M - 1u) * K + fm * 16u;
    const device InT *x1a = X + (size_t)min(r1a, p.M - 1u) * K + fm * 16u;
    const device InT *x0b = IS_M16 ? (X + (size_t)min(r0b, p.M - 1u) * K + fm * 16u) : x0a;
    const device InT *x1b = IS_M16 ? (X + (size_t)min(r1b, p.M - 1u) * K + fm * 16u) : x1a;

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
            const vec<half, 8> xa0 = dmlx_load_h8(x0a + k), xb0 = dmlx_load_h8(x0a + k + 8u);
            const vec<half, 8> xa1 = dmlx_load_h8(x1a + k), xb1 = dmlx_load_h8(x1a + k + 8u);
            vec<half, 8> ya0, yb0, ya1, yb1;
            if (IS_M16) {
                ya0 = dmlx_load_h8(x0b + k); yb0 = dmlx_load_h8(x0b + k + 8u);
                ya1 = dmlx_load_h8(x1b + k); yb1 = dmlx_load_h8(x1b + k + 8u);
            }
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
            if (IS_M16) {
                DMLX_Q4_HALF_MMA_STEP_M16(ga, gb_m, gwq, gsc, gbs, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
                DMLX_Q4_HALF_MMA_STEP_M16(ua, ub_m, uwq, usc, ubs, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
            } else {
                DMLX_Q4_HALF_MMA_STEP(ga, gwq, gsc, gbs, xa0, xa1, xb0, xb1);
                DMLX_Q4_HALF_MMA_STEP(ua, uwq, usc, ubs, xa0, xa1, xb0, xb1);
            }
            gwq = n_gwq; uwq = n_uwq;
            gsc = n_gsc; gbs = n_gbs; usc = n_usc; ubs = n_ubs;
        }
    }

    if (sgid > 0u) {
        const uint base = (sgid - 1u) * ACC_CNT;
        part[(base + 0u) * 32u + lane] = float2(ga.thread_elements()[0], ga.thread_elements()[1]);
        part[(base + 1u) * 32u + lane] = float2(ua.thread_elements()[0], ua.thread_elements()[1]);
        if (IS_M16) {
            part[(base + 2u) * 32u + lane] = float2(gb_m.thread_elements()[0], gb_m.thread_elements()[1]);
            part[(base + 3u) * 32u + lane] = float2(ub_m.thread_elements()[0], ub_m.thread_elements()[1]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float2 gta = float2(ga.thread_elements()[0], ga.thread_elements()[1]);
        float2 uta = float2(ua.thread_elements()[0], ua.thread_elements()[1]);
        float2 gtb = IS_M16 ? float2(gb_m.thread_elements()[0], gb_m.thread_elements()[1]) : float2(0.0f);
        float2 utb = IS_M16 ? float2(ub_m.thread_elements()[0], ub_m.thread_elements()[1]) : float2(0.0f);
        #pragma unroll
        for (uint wk = 0u; wk < WK - 1u; ++wk) {
            gta += part[(wk * ACC_CNT + 0u) * 32u + lane];
            uta += part[(wk * ACC_CNT + 1u) * 32u + lane];
            if (IS_M16) {
                gtb += part[(wk * ACC_CNT + 2u) * 32u + lane];
                utb += part[(wk * ACC_CNT + 3u) * 32u + lane];
            }
        }
        const float2 oa = (IS_GEGLU ? dmlx_gelu_tanh2(gta) : (gta / (1.0f + exp(-gta)))) * uta;
        const float2 ob = IS_M16 ? ((IS_GEGLU ? dmlx_gelu_tanh2(gtb) : (gtb / (1.0f + exp(-gtb)))) * utb) : float2(0.0f);
        if (c_l < p.N) {
            if (p.out_is_f16 != 0u) {
                device half *Yh = (device half *)Y_raw;
                if (r0a < p.M) Yh[(size_t)r0a * p.N + c_l] = half(oa.x);
                if (r1a < p.M) Yh[(size_t)r1a * p.N + c_l] = half(oa.y);
                if (IS_M16 && r0b < p.M) Yh[(size_t)r0b * p.N + c_l] = half(ob.x);
                if (IS_M16 && r1b < p.M) Yh[(size_t)r1b * p.N + c_l] = half(ob.y);
            } else {
                device bfloat *Yb = (device bfloat *)Y_raw;
                if (r0a < p.M) Yb[(size_t)r0a * p.N + c_l] = bfloat(oa.x);
                if (r1a < p.M) Yb[(size_t)r1a * p.N + c_l] = bfloat(oa.y);
                if (IS_M16 && r0b < p.M) Yb[(size_t)r0b * p.N + c_l] = bfloat(ob.x);
                if (IS_M16 && r1b < p.M) Yb[(size_t)r1b * p.N + c_l] = bfloat(ob.y);
            }
        }
    }
}

#define DMLX_DEFINE_GATED_U4(NAME, INTYPE, IS_GEGLU, WK_VAL, IS_M16, ACC_CNT) \
kernel void NAME( \
    const device INTYPE *X [[buffer(0)]], \
    const device uint *GW_q [[buffer(1)]], const device bfloat *GS [[buffer(2)]], const device bfloat *GB [[buffer(3)]], \
    const device uint *UW_q [[buffer(4)]], const device bfloat *US [[buffer(5)]], const device bfloat *UB [[buffer(6)]], \
    device void *Y_raw [[buffer(7)]], constant DmlxSwiGluParams &p [[buffer(8)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup float2 part[(WK_VAL - 1) * ACC_CNT * 32]; \
    dmlx_swiglu_q4_g64_u4_impl<INTYPE, IS_GEGLU, WK_VAL, IS_M16>(X, GW_q, GS, GB, UW_q, US, UB, Y_raw, p, part, tgid, sgid, lane); \
}

DMLX_DEFINE_GATED_U4(dmlx_swiglu_q4_g64_u4_m8_f16,       half,   false, 8u, false, 2)
DMLX_DEFINE_GATED_U4(dmlx_swiglu_q4_g64_u4_m8_bf16,      bfloat, false, 8u, false, 2)
DMLX_DEFINE_GATED_U4(dmlx_swiglu_q4_g64_u4_m8_wk6_f16,   half,   false, 6u, false, 2)
DMLX_DEFINE_GATED_U4(dmlx_swiglu_q4_g64_u4_m8_wk6_bf16,  bfloat, false, 6u, false, 2)
DMLX_DEFINE_GATED_U4(dmlx_swiglu_q4_g64_u4_m16_f16,      half,   false, 8u, true,  4)
DMLX_DEFINE_GATED_U4(dmlx_swiglu_q4_g64_u4_m16_bf16,     bfloat, false, 8u, true,  4)
DMLX_DEFINE_GATED_U4(dmlx_swiglu_q4_g64_u4_m16_wk6_f16,  half,   false, 6u, true,  4)
DMLX_DEFINE_GATED_U4(dmlx_swiglu_q4_g64_u4_m16_wk6_bf16, bfloat, false, 6u, true,  4)
DMLX_DEFINE_GATED_U4(dmlx_geglu_q4_g64_u4_m8_f16,        half,   true,  8u, false, 2)
DMLX_DEFINE_GATED_U4(dmlx_geglu_q4_g64_u4_m8_bf16,       bfloat, true,  8u, false, 2)
DMLX_DEFINE_GATED_U4(dmlx_geglu_q4_g64_u4_m8_wk6_f16,    half,   true,  6u, false, 2)
DMLX_DEFINE_GATED_U4(dmlx_geglu_q4_g64_u4_m8_wk6_bf16,   bfloat, true,  6u, false, 2)
DMLX_DEFINE_GATED_U4(dmlx_geglu_q4_g64_u4_m16_f16,       half,   true,  8u, true,  4)
DMLX_DEFINE_GATED_U4(dmlx_geglu_q4_g64_u4_m16_bf16,      bfloat, true,  8u, true,  4)
DMLX_DEFINE_GATED_U4(dmlx_geglu_q4_g64_u4_m16_wk6_f16,   half,   true,  6u, true,  4)
DMLX_DEFINE_GATED_U4(dmlx_geglu_q4_g64_u4_m16_wk6_bf16,  bfloat, true,  6u, true,  4)
#undef DMLX_DEFINE_GATED_U4

#define DMLX_DEFINE_QMM_U4(NAME, INTYPE, IS_M16, WK_VAL) \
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
    dmlx_qmm_q4_g64_u4_impl<INTYPE, WK_VAL, IS_M16>(X, W_q, scales, biases, Y_raw, p, part, tgid, sgid, lane); \
}

DMLX_DEFINE_QMM_U4(dmlx_qmm_q4_g64_u4_m8_f16,        half,   false, 8u)
DMLX_DEFINE_QMM_U4(dmlx_qmm_q4_g64_u4_m8_bf16,       bfloat, false, 8u)
DMLX_DEFINE_QMM_U4(dmlx_qmm_q4_g64_u4_m8_wk6_f16,    half,   false, 6u)
DMLX_DEFINE_QMM_U4(dmlx_qmm_q4_g64_u4_m8_wk6_bf16,   bfloat, false, 6u)
DMLX_DEFINE_QMM_U4(dmlx_qmm_q4_g64_u4_m16_f16,       half,   true,  8u)
DMLX_DEFINE_QMM_U4(dmlx_qmm_q4_g64_u4_m16_bf16,      bfloat, true,  8u)
DMLX_DEFINE_QMM_U4(dmlx_qmm_q4_g64_u4_m16_wk6_f16,   half,   true,  6u)
DMLX_DEFINE_QMM_U4(dmlx_qmm_q4_g64_u4_m16_wk6_bf16,  bfloat, true,  6u)
#undef DMLX_DEFINE_QMM_U4

struct DmlxGatedActParams {
    uint total;
    uint is_geglu;
    uint out_is_f16;
    uint _pad;
};

kernel void dmlx_gated_act_bf16(
    const device bfloat *gate [[buffer(0)]],
    const device bfloat *up   [[buffer(1)]],
    device void *y_raw        [[buffer(2)]],
    constant DmlxGatedActParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.total) return;
    const float g = float(gate[gid]);
    const float u = float(up[gid]);
    const float act = (p.is_geglu != 0u) ? dmlx_gelu_tanh(g) : (g / (1.0f + exp(-g)));
    const float v = act * u;
    if (p.out_is_f16 != 0u) ((device half *)y_raw)[gid] = half(v);
    else ((device bfloat *)y_raw)[gid] = bfloat(v);
}
