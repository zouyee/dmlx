#include <metal_stdlib>
using namespace metal;
typedef bfloat bfloat16_t;

// Two-segment read-only shared prefix [0, prefix_len) + private mutable tail
// [prefix_len, kv_len) row addressing. Aliases `t_base` when `prefix_len == 0`.
static inline const device bfloat16_t* dmlx_kv_row(
    const device bfloat16_t* p_base,
    const device bfloat16_t* t_base,
    uint prefix_len,
    uint idx,
    uint hd
) {
    return (idx < prefix_len)
        ? (p_base + ulong(idx) * ulong(hd))
        : (t_base + ulong(idx - prefix_len) * ulong(hd));
}

// Numerically stable sigmoid without overflow for large |v|.
static inline float dmlx_sigmoid(float v) {
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(v)));
    return v < 0.0f ? y : 1.0f - y;
}

static inline float dmlx_silu(float v) {
    return v * dmlx_sigmoid(v);
}

// Two-level simdgroup reduction across `nsg <= 32` simdgroups using `red[33]`.
static inline float dmlx_tg_sum(
    float acc,
    threadgroup float* red,
    uint lane,
    uint sg,
    uint nsg
) {
    acc = simd_sum(acc);
    if (lane == 0u) red[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < nsg) ? red[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) red[32] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = red[32];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// Apple Silicon simdgroup_matrix<T, 8, 8> lane-to-(row, col) coordinate map.
static inline uint dmlx_mma_fm(uint lane) {
    const uint qid = lane >> 2u;
    return (qid & 4u) | ((lane >> 1u) & 3u);
}

static inline uint dmlx_mma_fn(uint lane) {
    const uint qid = lane >> 2u;
    return ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
}

// Bit-exact coupled keyed Gumbel-Max PRNG matching src/engine/accept_gpu.zig.
static inline ulong dmlx_mix64(ulong x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9UL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBUL;
    return x ^ (x >> 31);
}

static inline float dmlx_keyed_gumbel(ulong seed, uint pos, uint id) {
    ulong x = dmlx_mix64(seed + 0x9E3779B97F4A7C15UL);
    x = dmlx_mix64(x ^ (ulong(pos) * 0xD1B54A32D192ED03UL));
    x = dmlx_mix64(x ^ ulong(id));
    float u = (float(uint(x >> 41)) + 0.5f) * (1.0f / 8388608.0f);
    return -log(-log(u));
}

// Shared 2-stage greedy argmax kernels (16 shards, exact smaller-index tie-break).
template <typename T>
static inline void dmlx_argmax_part_impl(
    const device T* logits,
    device float* part_val,
    device int* part_idx,
    uint V,
    uint tid,
    uint2 tgid,
    threadgroup float* s_v,
    threadgroup int* s_i
) {
    constexpr uint SHARDS = 16u;
    const uint shard = tgid.x;
    const uint row = tgid.y;
    const uint chunk = (V + SHARDS - 1u) / SHARDS;
    const uint start = shard * chunk;
    const uint end = min(start + chunk, V);
    const device T* lr = logits + ulong(row) * ulong(V);
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (uint i = start + tid; i < end; i += 256u) {
        const float v = float(lr[i]);
        const int idx = int(i);
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        int oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    if (lane == 0u) { s_v[sg] = bv; s_i[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float mv = (lane < 8u) ? s_v[lane] : -INFINITY;
        int mi = (lane < 8u) ? s_i[lane] : 0x7fffffff;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off);
            int oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) {
            part_val[row * SHARDS + shard] = mv;
            part_idx[row * SHARDS + shard] = mi;
        }
    }
}

kernel void dmlx_argmax_part_bf16(
    const device bfloat16_t* logits [[buffer(0)]],
    device float* part_val          [[buffer(1)]],
    device int* part_idx            [[buffer(2)]],
    constant uint* V_in             [[buffer(3)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint2 tgid                      [[threadgroup_position_in_grid]]
) {
    threadgroup float s_v[8];
    threadgroup int s_i[8];
    dmlx_argmax_part_impl<bfloat16_t>(logits, part_val, part_idx, V_in[0], tid, tgid, s_v, s_i);
}

kernel void dmlx_argmax_part_f32(
    const device float* logits      [[buffer(0)]],
    device float* part_val          [[buffer(1)]],
    device int* part_idx            [[buffer(2)]],
    constant uint* V_in             [[buffer(3)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint2 tgid                      [[threadgroup_position_in_grid]]
) {
    threadgroup float s_v[8];
    threadgroup int s_i[8];
    dmlx_argmax_part_impl<float>(logits, part_val, part_idx, V_in[0], tid, tgid, s_v, s_i);
}

kernel void dmlx_argmax_reduce(
    const device float* part_val    [[buffer(0)]],
    const device int* part_idx      [[buffer(1)]],
    device int* out_ids             [[buffer(2)]],
    uint lane                       [[thread_index_in_threadgroup]],
    uint row                        [[threadgroup_position_in_grid]]
) {
    constexpr uint SHARDS = 16u;
    float mv = (lane < SHARDS) ? part_val[row * SHARDS + lane] : -INFINITY;
    int mi = (lane < SHARDS) ? part_idx[row * SHARDS + lane] : 0x7fffffff;
    for (uint off = 8u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(mv, off);
        int oi = simd_shuffle_down(mi, off);
        if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
    }
    if (lane == 0u) out_ids[row] = (mi == 0x7fffffff) ? 0 : mi;
}

// Shared 2-stage top-K keyed Gumbel-Max sampler (32 shards, K <= 32).
template <typename T>
static inline void dmlx_sample_topk_part_impl(
    const device T* logits,
    device float* part_val,
    device int* part_idx,
    uint V,
    uint K_in,
    uint tid,
    uint2 tgid,
    threadgroup float* sm_v,
    threadgroup int* sm_i,
    threadgroup int* sm_owner
) {
    constexpr uint SHARDS = 32u;
    const uint K = min(K_in, 32u);
    const uint shard = tgid.x;
    const uint row = tgid.y;
    const uint chunk = (V + SHARDS - 1u) / SHARDS;
    const uint start = shard * chunk;
    const uint end = min(start + chunk, V);
    const device T* lr = logits + ulong(row) * ulong(V);
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;

    float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY;
    int i0 = 0x7fffffff, i1 = 0x7fffffff, i2 = 0x7fffffff, i3 = 0x7fffffff;
    for (uint i = start + tid; i < end; i += 256u) {
        const float v = float(lr[i]);
        const int idx = int(i);
        if (v > v3 || (v == v3 && idx < i3)) {
            if (v > v0 || (v == v0 && idx < i0)) {
                v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = idx;
            } else if (v > v1 || (v == v1 && idx < i1)) {
                v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v; i1 = idx;
            } else if (v > v2 || (v == v2 && idx < i2)) {
                v3 = v2; i3 = i2; v2 = v; i2 = idx;
            } else {
                v3 = v; i3 = idx;
            }
        }
    }

    device float* ov = part_val + (row * SHARDS + shard) * 32u;
    device int* oi = part_idx + (row * SHARDS + shard) * 32u;

    for (uint k = 0u; k < K; ++k) {
        const uint b = (k & 1u) * 8u;
        float cv = v0;
        int ci = i0;
        int co = int(tid);
        for (uint off = 16u; off > 0u; off >>= 1) {
            float xv = simd_shuffle_down(cv, off);
            int xi = simd_shuffle_down(ci, off);
            int xo = simd_shuffle_down(co, off);
            if (xv > cv || (xv == cv && xi < ci)) { cv = xv; ci = xi; co = xo; }
        }
        if (lane == 0u) { sm_v[b + sg] = cv; sm_i[b + sg] = ci; sm_owner[b + sg] = co; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bv = sm_v[b];
        int bi = sm_i[b];
        int bo = sm_owner[b];
        #pragma unroll
        for (uint s = 1u; s < 8u; ++s) {
            if (sm_v[b + s] > bv || (sm_v[b + s] == bv && sm_i[b + s] < bi)) {
                bv = sm_v[b + s]; bi = sm_i[b + s]; bo = sm_owner[b + s];
            }
        }
        if (int(tid) == bo) {
            v0 = v1; i0 = i1; v1 = v2; i1 = i2; v2 = v3; i2 = i3; v3 = -INFINITY; i3 = 0x7fffffff;
        }
        if (tid == 0u) {
            ov[k] = bv;
            oi[k] = bi;
        }
    }
}

kernel void dmlx_sample_topk_part_f32(
    const device float* logits      [[buffer(0)]],
    device float* part_val          [[buffer(1)]],
    device int* part_idx            [[buffer(2)]],
    constant uint* params           [[buffer(3)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint2 tgid                      [[threadgroup_position_in_grid]]
) {
    threadgroup float sm_v[16];
    threadgroup int sm_i[16];
    threadgroup int sm_owner[16];
    dmlx_sample_topk_part_impl<float>(logits, part_val, part_idx, params[0], params[1], tid, tgid, sm_v, sm_i, sm_owner);
}

static inline void dmlx_sample_topk_reduce_impl(
    const device float* part_val,
    const device int* part_idx,
    const device ulong* key_pos,
    device int* out_ids,
    uint K_in,
    float inv_temp,
    float top_p,
    ulong seed,
    uint row
) {
    constexpr uint SHARDS = 32u;
    const uint K = min(K_in, 32u);
    const uint pos = uint(key_pos[row]);
    const device float* pv = part_val + row * SHARDS * 32u;
    const device int* pi = part_idx + row * SHARDS * 32u;

    uint ptr[32];
    for (uint s = 0u; s < SHARDS; ++s) ptr[s] = 0u;
    float top_v[32];
    int top_i[32];
    for (uint k = 0u; k < K; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        uint bs = 0u;
        for (uint s = 0u; s < SHARDS; ++s) {
            const uint p = ptr[s];
            if (p < K) {
                const float v = pv[s * 32u + p];
                const int idx = pi[s * 32u + p];
                if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; bs = s; }
            }
        }
        top_v[k] = bv;
        top_i[k] = bi;
        ptr[bs]++;
    }
    if (top_i[0] == 0x7fffffff) { out_ids[row] = 0; return; }

    float scaled[32];
    const float mx = top_v[0] * inv_temp;
    float sum_e = 0.0f;
    for (uint k = 0u; k < K; ++k) {
        if (top_i[k] == 0x7fffffff) { scaled[k] = -INFINITY; continue; }
        scaled[k] = top_v[k] * inv_temp;
        sum_e += exp(scaled[k] - mx);
    }
    const float inv_sum = 1.0f / max(sum_e, 1e-30f);
    float cum = 0.0f;
    float best_g = -INFINITY;
    int best_tok = top_i[0];
    for (uint k = 0u; k < K; ++k) {
        if (top_i[k] == 0x7fffffff) break;
        if (k > 0u && top_p < 1.0f && cum >= top_p) break;
        const float p = exp(scaled[k] - mx) * inv_sum;
        cum += p;
        const float g = scaled[k] + dmlx_keyed_gumbel(seed, pos, uint(top_i[k]));
        if (g > best_g || (g == best_g && top_i[k] < best_tok)) {
            best_g = g;
            best_tok = top_i[k];
        }
    }
    out_ids[row] = best_tok;
}

struct DmlxRejectRow {
    uint  cand_ids[16];
    float cand_q[16];
    uint  child_idx[4];
    float child_u[4];
    float fallback_u;
    uint  num_cands;
    uint  active;
    uint  _pad;
};

// Exact lossless recursive rejection sampling without replacement over a target
// nucleus distribution (kept_id[0..M-1], kept_prob[0..M-1], sum == 1.0, M <= 64).
template <typename RejRef>
static inline int dmlx_reject_sample_from_topk_impl(
    const thread int* kept_id,
    const thread float* kept_prob,
    uint M,
    RejRef rr
) {
    if (M == 0u) return 0;
    const uint nc = min(rr.num_cands, 16u);
    if (nc == 0u || rr.child_idx[0] >= nc) {
        const float pt = rr.fallback_u;
        float cum = 0.0f;
        int last = kept_id[0];
        for (uint j = 0u; j < M; ++j) {
            if (kept_prob[j] > 0.0f) {
                last = kept_id[j];
                cum += kept_prob[j];
                if (pt < cum) return last;
            }
        }
        return last;
    }
    float p[16];
    float q[16];
    ulong in_cand_mask = 0ul;
    for (uint i = 0u; i < nc; ++i) {
        const int cid = int(rr.cand_ids[i]);
        q[i] = rr.cand_q[i];
        float pi = 0.0f;
        for (uint j = 0u; j < M; ++j) {
            if (kept_id[j] == cid && ((in_cand_mask >> j) & 1ul) == 0ul) {
                pi = kept_prob[j];
                in_cand_mask |= (1ul << j);
                break;
            }
        }
        p[i] = pi;
    }
    float outside = 0.0f;
    for (uint j = 0u; j < M; ++j) {
        if (((in_cand_mask >> j) & 1ul) == 0ul) outside += kept_prob[j];
    }
    const float out_orig = outside;
    for (uint c = 0u; c < 4u; ++c) {
        const uint ci = rr.child_idx[c];
        if (ci >= nc) break;
        if (rr.child_u[c] * q[ci] < p[ci]) {
            return int(rr.cand_ids[ci]);
        }
        float residual = outside;
        for (uint i = 0u; i < nc; ++i) residual += max(p[i] - q[i], 0.0f);
        if (!(residual > 0.0f)) break;
        const float inv_res = 1.0f / residual;
        for (uint i = 0u; i < nc; ++i) p[i] = max(p[i] - q[i], 0.0f) * inv_res;
        outside *= inv_res;
        q[ci] = 0.0f;
        float rest = 0.0f;
        for (uint i = 0u; i < nc; ++i) rest += q[i];
        if (rest > 0.0f) {
            const float inv_rest = 1.0f / rest;
            for (uint i = 0u; i < nc; ++i) q[i] *= inv_rest;
        }
    }
    float inside = 0.0f;
    for (uint i = 0u; i < nc; ++i) inside += p[i];
    const float pt = rr.fallback_u * (inside + outside);
    float cum = 0.0f;
    uint last_in = nc;
    for (uint i = 0u; i < nc; ++i) {
        if (p[i] > 0.0f) {
            last_in = i;
            cum += p[i];
            if (pt < cum) return int(rr.cand_ids[i]);
        }
    }
    if (last_in < nc && !(outside > 0.0f)) {
        return int(rr.cand_ids[last_in]);
    }
    const float o_pt = ((outside > 0.0f) ? ((pt - inside) / outside) : rr.fallback_u) * out_orig;
    float o_cum = 0.0f;
    int last_out = kept_id[0];
    for (uint j = 0u; j < M; ++j) {
        if (((in_cand_mask >> j) & 1ul) == 0ul && kept_prob[j] > 0.0f) {
            last_out = kept_id[j];
            o_cum += kept_prob[j];
            if (o_pt < o_cum) return last_out;
        }
    }
    return last_out;
}

static inline int dmlx_reject_sample_from_topk(
    const thread int* kept_id,
    const thread float* kept_prob,
    uint M,
    constant DmlxRejectRow& rr
) {
    return dmlx_reject_sample_from_topk_impl<constant DmlxRejectRow&>(kept_id, kept_prob, M, rr);
}

kernel void dmlx_sample_topk_reduce_single_reject(
    const device float* part_val    [[buffer(0)]],
    const device int* part_idx      [[buffer(1)]],
    const device ulong* key_pos     [[buffer(2)]],
    device int* out_ids             [[buffer(3)]],
    constant uint* params           [[buffer(4)]], // [K, temp_bits, top_p_bits, seed_lo, seed_hi]
    constant DmlxRejectRow* rej     [[buffer(5)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint row                        [[threadgroup_position_in_grid]]
) {
    if (tid != 0u) return;
    const float inv_temp = 1.0f / max(as_type<float>(params[1]), 1e-6f);
    const float top_p = as_type<float>(params[2]);
    const ulong seed = ulong(params[3]) | (ulong(params[4]) << 32);
    if (rej[row].active == 0u) {
        dmlx_sample_topk_reduce_impl(part_val, part_idx, key_pos, out_ids, params[0], inv_temp, top_p, seed, row);
        return;
    }
    constexpr uint SHARDS = 32u;
    const uint K = min(params[0], 32u);
    const device float* pv = part_val + row * SHARDS * 32u;
    const device int* pi = part_idx + row * SHARDS * 32u;
    uint ptr[32];
    for (uint s = 0u; s < SHARDS; ++s) ptr[s] = 0u;
    float top_v[32];
    int top_i[32];
    for (uint k = 0u; k < K; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        uint bs = 0u;
        for (uint s = 0u; s < SHARDS; ++s) {
            const uint p = ptr[s];
            if (p < K) {
                const float v = pv[s * 32u + p];
                const int idx = pi[s * 32u + p];
                if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; bs = s; }
            }
        }
        top_v[k] = bv;
        top_i[k] = bi;
        ptr[bs]++;
    }
    if (top_i[0] == 0x7fffffff) { out_ids[row] = 0; return; }
    float scaled[32];
    const float mx = top_v[0] * inv_temp;
    float sum_e = 0.0f;
    for (uint k = 0u; k < K; ++k) {
        if (top_i[k] == 0x7fffffff) { scaled[k] = -INFINITY; continue; }
        scaled[k] = top_v[k] * inv_temp;
        sum_e += exp(scaled[k] - mx);
    }
    const float inv_sum = 1.0f / max(sum_e, 1e-30f);
    int kept_id[32];
    float kept_prob[32];
    uint M = 0u;
    float cum = 0.0f;
    float kept_sum = 0.0f;
    for (uint k = 0u; k < K; ++k) {
        if (top_i[k] == 0x7fffffff) break;
        if (k > 0u && top_p < 1.0f && cum >= top_p) break;
        const float pr = exp(scaled[k] - mx) * inv_sum;
        cum += pr;
        kept_id[M] = top_i[k];
        kept_prob[M] = pr;
        kept_sum += pr;
        M++;
    }
    const float inv_kept = 1.0f / max(kept_sum, 1e-30f);
    for (uint j = 0u; j < M; ++j) kept_prob[j] *= inv_kept;
    out_ids[row] = dmlx_reject_sample_from_topk(kept_id, kept_prob, M, rej[row]);
}

kernel void dmlx_sample_topk_reduce_single(
    const device float* part_val    [[buffer(0)]],
    const device int* part_idx      [[buffer(1)]],
    const device ulong* key_pos     [[buffer(2)]],
    device int* out_ids             [[buffer(3)]],
    constant uint* params           [[buffer(4)]], // [K, temp_bits, top_p_bits, seed_lo, seed_hi]
    uint tid                        [[thread_index_in_threadgroup]],
    uint row                        [[threadgroup_position_in_grid]]
) {
    if (tid != 0u) return;
    const float inv_temp = 1.0f / max(as_type<float>(params[1]), 1e-6f);
    const ulong seed = ulong(params[3]) | (ulong(params[4]) << 32);
    dmlx_sample_topk_reduce_impl(part_val, part_idx, key_pos, out_ids, params[0], inv_temp, as_type<float>(params[2]), seed, row);
}

kernel void dmlx_sample_topk_reduce_dual(
    const device float* part_val    [[buffer(0)]],
    const device int* part_idx      [[buffer(1)]],
    const device ulong* key_pos     [[buffer(2)]],
    device int* out_ids             [[buffer(3)]],
    constant uint* params           [[buffer(4)]], // [K, temp_bits, top_p_bits, seed_a_lo, seed_a_hi, split_row, seed_b_lo, seed_b_hi]
    uint tid                        [[thread_index_in_threadgroup]],
    uint row                        [[threadgroup_position_in_grid]]
) {
    if (tid != 0u) return;
    const float inv_temp = 1.0f / max(as_type<float>(params[1]), 1e-6f);
    const ulong seed = (row < params[5])
        ? (ulong(params[3]) | (ulong(params[4]) << 32))
        : (ulong(params[6]) | (ulong(params[7]) << 32));
    dmlx_sample_topk_reduce_impl(part_val, part_idx, key_pos, out_ids, params[0], inv_temp, as_type<float>(params[2]), seed, row);
}

// Per-row heterogeneous sampling descriptor (32 bytes, matches C/Zig DmlxRowSampleParams).
struct DmlxRowSampleParams {
    float temperature;
    float top_p;
    uint  top_k;
    uint  reject_active;
    ulong seed;
    ulong key_pos;
};

// Unified heterogeneous per-row GPU Top-K + Top-P + Keyed Gumbel-Max / Rejection sampler.
// Supports arbitrary mixed greedy/sampled batches and up to 4096 shard candidates per row
// (both legacy 32-shard `dmlx_sample_topk_part_*` and fused 128-shard `dmlx_lmhead_*_topk`).
// Grid: (L, 1, 1), TG: (256, 1, 1).
kernel void dmlx_sample_topk_reduce_batch(
    const device float* part_val              [[buffer(0)]],
    const device int* part_idx                [[buffer(1)]],
    const device DmlxRowSampleParams* row_prm [[buffer(2)]],
    const device DmlxRejectRow* rej_rows      [[buffer(3)]],
    device int* out_ids                       [[buffer(4)]],
    constant uint* meta                       [[buffer(5)]], // [n_shards, shard_k, shard_stride]
    uint tid                                  [[thread_index_in_threadgroup]],
    uint sg                                   [[simdgroup_index_in_threadgroup]],
    uint lane                                 [[thread_index_in_simdgroup]],
    uint row                                  [[threadgroup_position_in_grid]]
) {
    const uint n_shards = meta[0];
    const uint shard_k = meta[1];
    const uint shard_stride = meta[2];
    const uint N = min(n_shards * shard_k, 4096u);
    const DmlxRowSampleParams rp = row_prm[row];
    const bool is_greedy = !(rp.temperature > 0.0f);
    const uint K = is_greedy ? 1u : clamp(rp.top_k == 0u ? 32u : rp.top_k, 1u, 32u);

    const ulong row_base = ulong(row) * ulong(n_shards) * ulong(shard_stride);
    float vals[16];
    int ids[16];
    float my_val = -INFINITY;
    int my_id = 0x7fffffff;
    int my_slot = -1;

    for (uint i = 0u; i < 16u; ++i) {
        const uint col = i * 256u + tid;
        if (col < N) {
            const uint sh = col / shard_k;
            const uint el = col - sh * shard_k;
            const ulong off = row_base + ulong(sh) * ulong(shard_stride) + ulong(el);
            const float v = part_val[off];
            const int id = part_idx[off];
            vals[i] = v;
            ids[i] = id;
            if (v > my_val || (v == my_val && id < my_id)) {
                my_val = v;
                my_id = id;
                my_slot = int(i);
            }
        } else {
            vals[i] = -INFINITY;
            ids[i] = 0x7fffffff;
        }
    }

    threadgroup float sg_val[8];
    threadgroup int sg_id[8];
    threadgroup int win_id_tg;
    threadgroup float top_v[32];
    threadgroup int top_i[32];

    for (uint step = 0u; step < K; ++step) {
        float v = my_val;
        int id = my_id;
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(v, off);
            const int oi = simd_shuffle_down(id, off);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (lane == 0u) { sg_val[sg] = v; sg_id[sg] = id; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float bv = (lane < 8u) ? sg_val[lane] : -INFINITY;
            int bi = (lane < 8u) ? sg_id[lane] : 0x7fffffff;
            for (ushort off = 4; off > 0; off >>= 1) {
                const float ov = simd_shuffle_down(bv, off);
                const int oi = simd_shuffle_down(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) {
                win_id_tg = bi;
                top_v[step] = bv;
                top_i[step] = bi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (win_id_tg == 0x7fffffff) {
            if (tid == 0u) {
                for (uint s2 = step + 1u; s2 < K; ++s2) {
                    top_v[s2] = -INFINITY;
                    top_i[s2] = 0x7fffffff;
                }
            }
            break;
        }
        if (my_id == win_id_tg && my_slot >= 0) {
            vals[my_slot] = -INFINITY;
            ids[my_slot] = 0x7fffffff;
            my_val = -INFINITY;
            my_id = 0x7fffffff;
            my_slot = -1;
            for (uint i = 0u; i < 16u; ++i) {
                if (vals[i] > my_val || (vals[i] == my_val && ids[i] < my_id)) {
                    my_val = vals[i];
                    my_id = ids[i];
                    my_slot = int(i);
                }
            }
        }
    }

    if (tid != 0u) return;
    if (top_i[0] == 0x7fffffff) { out_ids[row] = 0; return; }
    if (is_greedy || K == 1u) { out_ids[row] = top_i[0]; return; }

    const float inv_temp = 1.0f / max(rp.temperature, 1e-6f);
    const float top_p = (rp.top_p > 0.0f && rp.top_p <= 1.0f) ? rp.top_p : 1.0f;
    float scaled[32];
    const float mx = top_v[0] * inv_temp;
    float sum_e = 0.0f;
    for (uint k = 0u; k < K; ++k) {
        if (top_i[k] == 0x7fffffff) { scaled[k] = -INFINITY; continue; }
        scaled[k] = top_v[k] * inv_temp;
        sum_e += exp(scaled[k] - mx);
    }
    const float inv_sum = 1.0f / max(sum_e, 1e-30f);

    if (rp.reject_active != 0u && rej_rows[row].active != 0u) {
        int kept_id[32];
        float kept_prob[32];
        uint M = 0u;
        float cum = 0.0f;
        float kept_sum = 0.0f;
        for (uint k = 0u; k < K; ++k) {
            if (top_i[k] == 0x7fffffff) break;
            if (k > 0u && top_p < 1.0f && cum >= top_p) break;
            const float pr = exp(scaled[k] - mx) * inv_sum;
            cum += pr;
            kept_id[M] = top_i[k];
            kept_prob[M] = pr;
            kept_sum += pr;
            M++;
        }
        const float inv_kept = 1.0f / max(kept_sum, 1e-30f);
        for (uint j = 0u; j < M; ++j) kept_prob[j] *= inv_kept;
        out_ids[row] = dmlx_reject_sample_from_topk_impl<const device DmlxRejectRow&>(kept_id, kept_prob, M, rej_rows[row]);
        return;
    }

    float cum = 0.0f;
    float best_g = -INFINITY;
    int best_tok = top_i[0];
    const uint pos = uint(rp.key_pos);
    for (uint k = 0u; k < K; ++k) {
        if (top_i[k] == 0x7fffffff) break;
        if (k > 0u && top_p < 1.0f && cum >= top_p) break;
        const float p = exp(scaled[k] - mx) * inv_sum;
        cum += p;
        const float g = scaled[k] + dmlx_keyed_gumbel(rp.seed, pos, uint(top_i[k]));
        if (g > best_g || (g == best_g && top_i[k] < best_tok)) {
            best_g = g;
            best_tok = top_i[k];
        }
    }
    out_ids[row] = best_tok;
}

// Per-slot tree-accept descriptor for model-agnostic GPU-chained accept + KV commit.
struct DmlxTreeAcceptSlot {
    uint row_off;
    uint L;
    uint cap_out;
    uint _pad;
};

// Walks speculative tree acceptance for `num_slots` slots in parallel on GPU.
// Writes local row indices into `acc_path[slot * 16 ..]` and `{acc_len, is_seq}` into `acc_meta[slot * 2 ..]`.
// Grid: (num_slots, 1, 1), TG: (1, 1, 1).
kernel void dmlx_tree_accept_batch_gpu(
    const device int* pred_ids             [[buffer(0)]],
    const device uint* verify_ids          [[buffer(1)]],
    const device int* parents              [[buffer(2)]],
    device int* acc_path                   [[buffer(3)]],
    device uint* acc_meta                  [[buffer(4)]],
    constant DmlxTreeAcceptSlot* slots     [[buffer(5)]],
    uint slot                              [[threadgroup_position_in_grid]]
) {
    const DmlxTreeAcceptSlot s = slots[slot];
    const uint ro = s.row_off;
    const uint L = s.L;
    const uint limit = min(s.cap_out, L);
    device int* path = acc_path + slot * 16u;
    if (L == 0u || limit == 0u) {
        acc_meta[slot * 2u + 0u] = 0u;
        acc_meta[slot * 2u + 1u] = 1u;
        return;
    }
    int cur = 0;
    path[0] = 0;
    uint al = 1u;
    uint is_seq = 1u;
    uint want = uint(max(pred_ids[ro], 0));
    while (al < limit) {
        int found = -1;
        for (uint c = uint(cur) + 1u; c < L; ++c) {
            if (parents[ro + c] == cur && verify_ids[ro + c] == want) {
                found = int(c);
                break;
            }
        }
        if (found < 0) break;
        path[al] = found;
        if (uint(found) != al) is_seq = 0u;
        want = uint(max(pred_ids[ro + uint(found)], 0));
        cur = found;
        al += 1u;
    }
    acc_meta[slot * 2u + 0u] = al;
    acc_meta[slot * 2u + 1u] = is_seq;
}

inline ushort dmlx_bf16_to_sort_key(bfloat v) {
    const ushort b = as_type<ushort>(v);
    if ((b & 0x7FFFu) > 0x7F80u) return 0x0000u; // NaN sorts below -inf
    if (b == 0x8000u) return 0x8000u;            // -0.0 == +0.0 for exact id tie-break
    return (b & 0x8000u) ? ushort(~b) : ushort(b ^ 0x8000u);
}

static inline uint dmlx_float_to_ord_u32(float v) {
    const uint u = as_type<uint>(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

struct DmlxRadixTopkScratch {
    atomic_uint hist[256];
    uint sg_cnt[8];
    uint sg_off[8];
    uint tg_prefix;
    uint tg_rem;
    uint tg_written;
};

// Generic 4-pass MSB 8-bit radix Top-K selector (register-cached fast path for n <= 2048).
inline void dmlx_radix_topk_blocks_impl(
    const device float* scores,
    device int* top_idx,
    uint n_eval,
    uint k_out,
    uint tid,
    uint s,
    threadgroup DmlxRadixTopkScratch& sc
) {
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    const size_t base = (size_t)s * (size_t)n_eval;

    const bool use_reg = (n_eval <= 2048u);
    uint rkeys[8];
    uint rcnt = 0u;
    if (use_reg) {
        for (uint i = 0u; i < 8u; ++i) {
            const uint b = i * 256u + tid;
            if (b < n_eval) {
                rkeys[i] = dmlx_float_to_ord_u32(scores[base + b]);
                rcnt = i + 1u;
            }
        }
    }
    if (tid == 0u) {
        sc.tg_prefix = 0u;
        sc.tg_rem = k_out;
        sc.tg_written = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int p = 0; p < 4; ++p) {
        const uint shift = uint(24 - p * 8);
        const uint mask = (p == 0) ? 0u : (0xFFFFFFFFu << (shift + 8u));
        const uint pref = sc.tg_prefix;

        atomic_store_explicit(&sc.hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (use_reg) {
            for (uint i = 0u; i < rcnt; ++i) {
                const uint k = rkeys[i];
                if ((k & mask) == pref) {
                    atomic_fetch_add_explicit(&sc.hist[(k >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
            }
        } else {
            for (uint b = tid; b < n_eval; b += 256u) {
                const uint k = dmlx_float_to_ord_u32(scores[base + b]);
                if ((k & mask) == pref) {
                    atomic_fetch_add_explicit(&sc.hist[(k >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint rev_bin = 255u - tid;
        const uint cnt = atomic_load_explicit(&sc.hist[rev_bin], memory_order_relaxed);
        const uint sg_exc = simd_prefix_exclusive_sum(cnt);
        const uint sg_sum = simd_sum(cnt);
        if (lane == 0u) sc.sg_cnt[sg] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint v = (lane < 8u) ? sc.sg_cnt[lane] : 0u;
            const uint off = simd_prefix_exclusive_sum(v);
            if (lane < 8u) sc.sg_off[lane] = off;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint above = sc.sg_off[sg] + sg_exc;
        const uint rem = sc.tg_rem;
        if (above < rem && above + cnt >= rem) {
            sc.tg_prefix = pref | (rev_bin << shift);
            sc.tg_rem = rem - above;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint thresh_key = sc.tg_prefix;
    const size_t out_base = (size_t)s * (size_t)k_out;
    for (int pass = 0; pass < 2; ++pass) {
        if (sc.tg_written >= k_out) break;
        for (uint ci = 0u, chunk = 0u; chunk < n_eval; ++ci, chunk += 256u) {
            const uint base_pos = sc.tg_written;
            if (base_pos >= k_out) break;
            const uint b = chunk + tid;
            bool match = false;
            if (b < n_eval) {
                const uint k = use_reg ? rkeys[ci] : dmlx_float_to_ord_u32(scores[base + b]);
                match = (pass == 0) ? (k > thresh_key) : (k == thresh_key);
            }
            const uint m = match ? 1u : 0u;
            const uint sg_rank = simd_prefix_exclusive_sum(m);
            const uint sg_tot = simd_sum(m);
            if (lane == 0u) sc.sg_cnt[sg] = sg_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const uint c = (lane < 8u) ? sc.sg_cnt[lane] : 0u;
                const uint pref = simd_prefix_exclusive_sum(c);
                const uint tot = simd_sum(c);
                if (lane < 8u) sc.sg_off[lane] = pref;
                if (lane == 0u) sc.tg_written = base_pos + tot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (match) {
                const uint idx = base_pos + sc.sg_off[sg] + sg_rank;
                if (idx < k_out) top_idx[out_base + idx] = int(b);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Shared affine Q4/Q8 (group_size=64) MMA building blocks & tiled QMM template
// ---------------------------------------------------------------------------
template <typename InT>
inline vec<half, 8> dmlx_load_h8(const device InT* p) {
    return *((const device vec<half, 8>*)p);
}

template <>
inline vec<half, 8> dmlx_load_h8<bfloat16_t>(const device bfloat16_t* p) {
    const vec<bfloat16_t, 8> v = *((const device vec<bfloat16_t, 8>*)p);
    return vec<half, 8>(
        half(v[0]), half(v[1]), half(v[2]), half(v[3]),
        half(v[4]), half(v[5]), half(v[6]), half(v[7])
    );
}

// FP16 affine Q4 MMA step (half2 bias-trick dequant: nibble | 0x6400 - 1024.0h).
#define DMLX_Q4_HALF_MMA_STEP(ACC, WQ, SC, BS, XA0, XA1, XB0, XB1) do { \
    const half2 _sc = half2(half(SC)); \
    const half2 _bs = half2(half(BS)); \
    _Pragma("unroll") \
    for (int g = 0; g < 4; ++g) { \
        const int lo = g >> 1; \
        const int hi = lo + 2; \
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

#define DMLX_Q4_HALF_MMA_STEP_M16(ACCA, ACCB, WQ, SC, BS, XA0, XA1, XB0, XB1, YA0, YA1, YB0, YB1) do { \
    const half2 _sc = half2(half(SC)); \
    const half2 _bs = half2(half(BS)); \
    _Pragma("unroll") \
    for (int g = 0; g < 4; ++g) { \
        const int lo = g >> 1; \
        const int hi = lo + 2; \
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
            simdgroup_multiply_accumulate(ACCA, ma, mba, ACCA); \
            mbb.thread_elements()[0] = (f < 8) ? YA0[f & 7] : YB0[f & 7]; \
            mbb.thread_elements()[1] = (f < 8) ? YA1[f & 7] : YB1[f & 7]; \
            simdgroup_multiply_accumulate(ACCB, ma, mbb, ACCB); \
        } \
    } \
} while (0)

#define DMLX_Q8_BF16_MMA_STEP(ACC, WLO, WHI, SC, BS, XA0, XA1, XB0, XB1) do { \
    _Pragma("unroll") \
    for (int g = 0; g < 4; ++g) { \
        const uint ql = WLO[g]; \
        const uint qh = WHI[g]; \
        _Pragma("unroll") \
        for (int i = 0; i < 4; ++i) { \
            const int f = g * 4 + i; \
            const float vx = float((ql >> (8 * i)) & 0xFFu); \
            const float vy = float((qh >> (8 * i)) & 0xFFu); \
            simdgroup_matrix<bfloat, 8, 8> ma, mb; \
            ma.thread_elements()[0] = bfloat(fma(vx, SC, BS)); \
            ma.thread_elements()[1] = bfloat(fma(vy, SC, BS)); \
            mb.thread_elements()[0] = (f < 8) ? XA0[f & 7] : XB0[f & 7]; \
            mb.thread_elements()[1] = (f < 8) ? XA1[f & 7] : XB1[f & 7]; \
            simdgroup_multiply_accumulate(ACC, ma, mb, ACC); \
        } \
    } \
} while (0)

#define DMLX_Q8_BF16_MMA_STEP_M16(ACCA, ACCB, WLO, WHI, SC, BS, XA0, XA1, XB0, XB1, YA0, YA1, YB0, YB1) do { \
    _Pragma("unroll") \
    for (int g = 0; g < 4; ++g) { \
        const uint ql = WLO[g]; \
        const uint qh = WHI[g]; \
        _Pragma("unroll") \
        for (int i = 0; i < 4; ++i) { \
            const int f = g * 4 + i; \
            const float vx = float((ql >> (8 * i)) & 0xFFu); \
            const float vy = float((qh >> (8 * i)) & 0xFFu); \
            simdgroup_matrix<bfloat, 8, 8> ma, mba, mbb; \
            ma.thread_elements()[0] = bfloat(fma(vx, SC, BS)); \
            ma.thread_elements()[1] = bfloat(fma(vy, SC, BS)); \
            mba.thread_elements()[0] = (f < 8) ? XA0[f & 7] : XB0[f & 7]; \
            mba.thread_elements()[1] = (f < 8) ? XA1[f & 7] : XB1[f & 7]; \
            simdgroup_multiply_accumulate(ACCA, ma, mba, ACCA); \
            mbb.thread_elements()[0] = (f < 8) ? YA0[f & 7] : YB0[f & 7]; \
            mbb.thread_elements()[1] = (f < 8) ? YA1[f & 7] : YB1[f & 7]; \
            simdgroup_multiply_accumulate(ACCB, ma, mbb, ACCB); \
        } \
    } \
} while (0)

// Shared Q4_G64 uint4 MMA QMM tile: M <= 8 per y-tile, BN=32, WK simdgroups across K.
// Pass K_CONST == 0 to use runtime `K_rt`.
template <typename InT, typename OutT, int K_CONST, int WK, bool CLAMP_N = false>
inline void dmlx_q4_mma_bn32_impl(
    const device InT* x,
    const device uchar* w_bytes,
    const device bfloat16_t* scales,
    const device bfloat16_t* biases,
    device OutT* y,
    threadgroup float2* part,
    int M, int K_rt, int N, int w_row_off, int y_col_off, int y_stride,
    uint sgid, uint lane, uint tgx, uint tgy = 0u
) {
    constexpr int BK = 128, TN = 4, BN = 32;
    const int K = (K_CONST > 0) ? K_CONST : K_rt;
    const long row_bytes = long(K) >> 1;
    const int groups = K >> 6;
    const int m_base = int(tgy) * 8;
    const int M_tile = min(M - m_base, 8);
    if (M_tile <= 0) return;
    x += long(m_base) * long(K);
    y += long(m_base) * long(y_stride);
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long loc_col = long(tgx) * BN;
    const bool r0 = int(fn_) < M_tile;
    const bool r1 = int(fn_) + 1 < M_tile;

    const long c0 = (CLAMP_N ? min(loc_col +  0 + long(fm), long(N - 1)) : (loc_col +  0 + long(fm))) + long(w_row_off);
    const long c1 = (CLAMP_N ? min(loc_col +  8 + long(fm), long(N - 1)) : (loc_col +  8 + long(fm))) + long(w_row_off);
    const long c2 = (CLAMP_N ? min(loc_col + 16 + long(fm), long(N - 1)) : (loc_col + 16 + long(fm))) + long(w_row_off);
    const long c3 = (CLAMP_N ? min(loc_col + 24 + long(fm), long(N - 1)) : (loc_col + 24 + long(fm))) + long(w_row_off);

    const device uchar* wb = w_bytes + 8 * fn_;
    const device InT* x0 = x + long(min(int(fn_), M_tile - 1)) * long(K) + 16 * fm;
    const device InT* x1 = x + long(min(int(fn_) + 1, M_tile - 1)) * long(K) + 16 * fm;

    simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc2 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc3 = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<half, 8> xa0 = dmlx_load_h8(x0 + k);
        const vec<half, 8> xb0 = dmlx_load_h8(x0 + k + 8);
        const vec<half, 8> xa1 = dmlx_load_h8(x1 + k);
        const vec<half, 8> xb1 = dmlx_load_h8(x1 + k + 8);
        const int kg = k >> 6;
        const long k2 = long(k) >> 1;
        const uint4 wq0 = *((const device uint4*)(wb + c0 * row_bytes + k2));
        const uint4 wq1 = *((const device uint4*)(wb + c1 * row_bytes + k2));
        const uint4 wq2 = *((const device uint4*)(wb + c2 * row_bytes + k2));
        const uint4 wq3 = *((const device uint4*)(wb + c3 * row_bytes + k2));
        const half sc0 = half(scales[c0 * groups + g_off + kg]);
        const half bs0 = half(biases[c0 * groups + g_off + kg]);
        const half sc1 = half(scales[c1 * groups + g_off + kg]);
        const half bs1 = half(biases[c1 * groups + g_off + kg]);
        const half sc2 = half(scales[c2 * groups + g_off + kg]);
        const half bs2 = half(biases[c2 * groups + g_off + kg]);
        const half sc3 = half(scales[c3 * groups + g_off + kg]);
        const half bs3 = half(biases[c3 * groups + g_off + kg]);
        DMLX_Q4_HALF_MMA_STEP(acc0, wq0, sc0, bs0, xa0, xa1, xb0, xb1);
        DMLX_Q4_HALF_MMA_STEP(acc1, wq1, sc1, bs1, xa0, xa1, xb0, xb1);
        DMLX_Q4_HALF_MMA_STEP(acc2, wq2, sc2, bs2, xa0, xa1, xb0, xb1);
        DMLX_Q4_HALF_MMA_STEP(acc3, wq3, sc3, bs3, xa0, xa1, xb0, xb1);
    }
    if (sgid > 0u) {
        part[((int(sgid) - 1) * TN + 0) * 32 + int(lane)] = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 1) * 32 + int(lane)] = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 2) * 32 + int(lane)] = float2(acc2.thread_elements()[0], acc2.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 3) * 32 + int(lane)] = float2(acc3.thread_elements()[0], acc3.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float2 t0 = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        float2 t1 = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
        float2 t2 = float2(acc2.thread_elements()[0], acc2.thread_elements()[1]);
        float2 t3 = float2(acc3.thread_elements()[0], acc3.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            t0 += part[(wk * TN + 0) * 32 + int(lane)];
            t1 += part[(wk * TN + 1) * 32 + int(lane)];
            t2 += part[(wk * TN + 2) * 32 + int(lane)];
            t3 += part[(wk * TN + 3) * 32 + int(lane)];
        }
        const long y0 = loc_col +  0 + long(fm);
        const long y1 = loc_col +  8 + long(fm);
        const long y2 = loc_col + 16 + long(fm);
        const long y3 = loc_col + 24 + long(fm);
        if (r0) {
            const long base = long(fn_) * long(y_stride) + long(y_col_off);
            if (!CLAMP_N || y0 < N) y[base + y0] = OutT(t0.x);
            if (!CLAMP_N || y1 < N) y[base + y1] = OutT(t1.x);
            if (!CLAMP_N || y2 < N) y[base + y2] = OutT(t2.x);
            if (!CLAMP_N || y3 < N) y[base + y3] = OutT(t3.x);
        }
        if (r1) {
            const long base = (long(fn_) + 1) * long(y_stride) + long(y_col_off);
            if (!CLAMP_N || y0 < N) y[base + y0] = OutT(t0.y);
            if (!CLAMP_N || y1 < N) y[base + y1] = OutT(t1.y);
            if (!CLAMP_N || y2 < N) y[base + y2] = OutT(t2.y);
            if (!CLAMP_N || y3 < N) y[base + y3] = OutT(t3.y);
        }
    }
}

// Shared Q4_G64 uint4 weight-shared M <= 16 MMA QMM tile: BN=16, 2 N-tiles x 2 M-tiles.
// Pass K_CONST == 0 to use runtime `K_rt`.
template <typename InT, typename OutT, int K_CONST, int WK, bool CLAMP_N = false>
inline void dmlx_q4_mma_bn16_m16_impl(
    const device InT* x,
    const device uchar* w_bytes,
    const device bfloat16_t* scales,
    const device bfloat16_t* biases,
    device OutT* y,
    threadgroup float2* part,
    int M, int N, int w_row_off, int y_col_off, int y_stride,
    uint sgid, uint lane, uint tgx, int K_rt = 0
) {
    constexpr int BK = 128, BN = 16;
    const int K = (K_CONST > 0) ? K_CONST : K_rt;
    const long row_bytes = long(K) >> 1;
    const int groups = K >> 6;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long loc_col = long(tgx) * BN;
    const int ra0 = int(fn_), ra1 = int(fn_) + 1;
    const int rb0 = int(fn_) + 8, rb1 = int(fn_) + 9;

    const long c0 = (CLAMP_N ? min(loc_col + 0 + long(fm), long(N - 1)) : (loc_col + 0 + long(fm))) + long(w_row_off);
    const long c1 = (CLAMP_N ? min(loc_col + 8 + long(fm), long(N - 1)) : (loc_col + 8 + long(fm))) + long(w_row_off);

    const device uchar* wb = w_bytes + 8 * fn_;
    const device InT* x0a = x + long(min(ra0, M - 1)) * long(K) + 16 * fm;
    const device InT* x1a = x + long(min(ra1, M - 1)) * long(K) + 16 * fm;
    const device InT* x0b = x + long(min(rb0, M - 1)) * long(K) + 16 * fm;
    const device InT* x1b = x + long(min(rb1, M - 1)) * long(K) + 16 * fm;

    simdgroup_matrix<float, 8, 8> acc0a = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1a = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc0b = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1b = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<half, 8> xa0 = dmlx_load_h8(x0a + k);
        const vec<half, 8> xb0 = dmlx_load_h8(x0a + k + 8);
        const vec<half, 8> xa1 = dmlx_load_h8(x1a + k);
        const vec<half, 8> xb1 = dmlx_load_h8(x1a + k + 8);
        const vec<half, 8> ya0 = dmlx_load_h8(x0b + k);
        const vec<half, 8> yb0 = dmlx_load_h8(x0b + k + 8);
        const vec<half, 8> ya1 = dmlx_load_h8(x1b + k);
        const vec<half, 8> yb1 = dmlx_load_h8(x1b + k + 8);
        const int kg = k >> 6;
        const long k2 = long(k) >> 1;
        const uint4 wq0 = *((const device uint4*)(wb + c0 * row_bytes + k2));
        const uint4 wq1 = *((const device uint4*)(wb + c1 * row_bytes + k2));
        const half sc0 = half(scales[c0 * groups + g_off + kg]);
        const half bs0 = half(biases[c0 * groups + g_off + kg]);
        const half sc1 = half(scales[c1 * groups + g_off + kg]);
        const half bs1 = half(biases[c1 * groups + g_off + kg]);
        DMLX_Q4_HALF_MMA_STEP_M16(acc0a, acc0b, wq0, sc0, bs0, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
        DMLX_Q4_HALF_MMA_STEP_M16(acc1a, acc1b, wq1, sc1, bs1, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
    }
    if (sgid > 0u) {
        part[((int(sgid) - 1) * 4 + 0) * 32 + int(lane)] = float2(acc0a.thread_elements()[0], acc0a.thread_elements()[1]);
        part[((int(sgid) - 1) * 4 + 1) * 32 + int(lane)] = float2(acc1a.thread_elements()[0], acc1a.thread_elements()[1]);
        part[((int(sgid) - 1) * 4 + 2) * 32 + int(lane)] = float2(acc0b.thread_elements()[0], acc0b.thread_elements()[1]);
        part[((int(sgid) - 1) * 4 + 3) * 32 + int(lane)] = float2(acc1b.thread_elements()[0], acc1b.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float2 t0a = float2(acc0a.thread_elements()[0], acc0a.thread_elements()[1]);
        float2 t1a = float2(acc1a.thread_elements()[0], acc1a.thread_elements()[1]);
        float2 t0b = float2(acc0b.thread_elements()[0], acc0b.thread_elements()[1]);
        float2 t1b = float2(acc1b.thread_elements()[0], acc1b.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            t0a += part[(wk * 4 + 0) * 32 + int(lane)];
            t1a += part[(wk * 4 + 1) * 32 + int(lane)];
            t0b += part[(wk * 4 + 2) * 32 + int(lane)];
            t1b += part[(wk * 4 + 3) * 32 + int(lane)];
        }
        const long y0 = loc_col + 0 + long(fm);
        const long y1 = loc_col + 8 + long(fm);
        if (ra0 < M) {
            const long base = long(ra0) * long(y_stride) + long(y_col_off);
            if (!CLAMP_N || y0 < N) y[base + y0] = OutT(t0a.x);
            if (!CLAMP_N || y1 < N) y[base + y1] = OutT(t1a.x);
        }
        if (ra1 < M) {
            const long base = long(ra1) * long(y_stride) + long(y_col_off);
            if (!CLAMP_N || y0 < N) y[base + y0] = OutT(t0a.y);
            if (!CLAMP_N || y1 < N) y[base + y1] = OutT(t1a.y);
        }
        if (rb0 < M) {
            const long base = long(rb0) * long(y_stride) + long(y_col_off);
            if (!CLAMP_N || y0 < N) y[base + y0] = OutT(t0b.x);
            if (!CLAMP_N || y1 < N) y[base + y1] = OutT(t1b.x);
        }
        if (rb1 < M) {
            const long base = long(rb1) * long(y_stride) + long(y_col_off);
            if (!CLAMP_N || y0 < N) y[base + y0] = OutT(t0b.y);
            if (!CLAMP_N || y1 < N) y[base + y1] = OutT(t1b.y);
        }
    }
}

// Shared Q8_G64 BF16 MMA QMM tile: M <= 8, BN=32, WK simdgroups across runtime K.
template <int WK, typename OutT>
inline void dmlx_q8_mma_bn32_impl(
    const device bfloat* x,
    const device uchar* w_bytes,
    const device bfloat* scales,
    const device bfloat* biases,
    device OutT* y,
    threadgroup float2* part,
    int M, int K, int out_stride, int n_off, int out_off,
    uint sgid, uint lane, uint tgx
) {
    constexpr int BK = 128, TN = 4, BN = 32;
    const long row_bytes = long(K);
    const int groups = K >> 6;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long w_col = long(n_off) + long(tgx) * BN;
    const long y_col = long(out_off) + long(tgx) * BN;
    const bool r0 = int(fn_) < M;
    const bool r1 = int(fn_) + 1 < M;
    const device uchar* wl = w_bytes + (w_col + long(fm)) * row_bytes + 16 * int(fn_);
    const device bfloat* x0 = x + long(min(int(fn_), M - 1)) * long(K) + 16 * int(fm);
    const device bfloat* x1 = x + long(min(int(fn_) + 1, M - 1)) * long(K) + 16 * int(fm);

    simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc2 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc3 = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (w_col + long(fm)) * groups + g_off;

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<bfloat, 8> xa0 = *((const device vec<bfloat, 8>*)(x0 + k));
        const vec<bfloat, 8> xb0 = *((const device vec<bfloat, 8>*)(x0 + k + 8));
        const vec<bfloat, 8> xa1 = *((const device vec<bfloat, 8>*)(x1 + k));
        const vec<bfloat, 8> xb1 = *((const device vec<bfloat, 8>*)(x1 + k + 8));
        const int kg = k >> 6;
        const uint4 w0l = *((const device uint4*)(wl + 0 * row_bytes + k));
        const uint4 w0h = *((const device uint4*)(wl + 0 * row_bytes + k + 16));
        const uint4 w1l = *((const device uint4*)(wl + 8 * row_bytes + k));
        const uint4 w1h = *((const device uint4*)(wl + 8 * row_bytes + k + 16));
        const uint4 w2l = *((const device uint4*)(wl + 16 * row_bytes + k));
        const uint4 w2h = *((const device uint4*)(wl + 16 * row_bytes + k + 16));
        const uint4 w3l = *((const device uint4*)(wl + 24 * row_bytes + k));
        const uint4 w3h = *((const device uint4*)(wl + 24 * row_bytes + k + 16));
        const float sc0 = float(scales[sb_base + 0 * groups + kg]);
        const float bs0 = float(biases[sb_base + 0 * groups + kg]);
        const float sc1 = float(scales[sb_base + 8 * groups + kg]);
        const float bs1 = float(biases[sb_base + 8 * groups + kg]);
        const float sc2 = float(scales[sb_base + 16 * groups + kg]);
        const float bs2 = float(biases[sb_base + 16 * groups + kg]);
        const float sc3 = float(scales[sb_base + 24 * groups + kg]);
        const float bs3 = float(biases[sb_base + 24 * groups + kg]);
        DMLX_Q8_BF16_MMA_STEP(acc0, w0l, w0h, sc0, bs0, xa0, xa1, xb0, xb1);
        DMLX_Q8_BF16_MMA_STEP(acc1, w1l, w1h, sc1, bs1, xa0, xa1, xb0, xb1);
        DMLX_Q8_BF16_MMA_STEP(acc2, w2l, w2h, sc2, bs2, xa0, xa1, xb0, xb1);
        DMLX_Q8_BF16_MMA_STEP(acc3, w3l, w3h, sc3, bs3, xa0, xa1, xb0, xb1);
    }
    if (sgid > 0u) {
        part[((int(sgid) - 1) * TN + 0) * 32 + int(lane)] = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 1) * 32 + int(lane)] = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 2) * 32 + int(lane)] = float2(acc2.thread_elements()[0], acc2.thread_elements()[1]);
        part[((int(sgid) - 1) * TN + 3) * 32 + int(lane)] = float2(acc3.thread_elements()[0], acc3.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float2 t0 = float2(acc0.thread_elements()[0], acc0.thread_elements()[1]);
        float2 t1 = float2(acc1.thread_elements()[0], acc1.thread_elements()[1]);
        float2 t2 = float2(acc2.thread_elements()[0], acc2.thread_elements()[1]);
        float2 t3 = float2(acc3.thread_elements()[0], acc3.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            t0 += part[(wk * TN + 0) * 32 + int(lane)];
            t1 += part[(wk * TN + 1) * 32 + int(lane)];
            t2 += part[(wk * TN + 2) * 32 + int(lane)];
            t3 += part[(wk * TN + 3) * 32 + int(lane)];
        }
        if (r0) {
            const long base = long(fn_) * long(out_stride) + y_col + long(fm);
            y[base +  0] = OutT(t0.x); y[base +  8] = OutT(t1.x);
            y[base + 16] = OutT(t2.x); y[base + 24] = OutT(t3.x);
        }
        if (r1) {
            const long base = (long(fn_) + 1) * long(out_stride) + y_col + long(fm);
            y[base +  0] = OutT(t0.y); y[base +  8] = OutT(t1.y);
            y[base + 16] = OutT(t2.y); y[base + 24] = OutT(t3.y);
        }
    }
}

// Shared Q8_G64 BF16 MMA QMM tile: M <= 16, BN=16, WK simdgroups across runtime K.
template <int WK, typename OutT>
inline void dmlx_q8_mma_bn16_m16_impl(
    const device bfloat* x,
    const device uchar* w_bytes,
    const device bfloat* scales,
    const device bfloat* biases,
    device OutT* y,
    threadgroup float2* part,
    int M, int K, int out_stride, int n_off, int out_off,
    uint sgid, uint lane, uint tgx
) {
    constexpr int BK = 128, BN = 16;
    const long row_bytes = long(K);
    const int groups = K >> 6;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long w_col = long(n_off) + long(tgx) * BN;
    const long y_col = long(out_off) + long(tgx) * BN;
    const int ra0 = int(fn_), ra1 = int(fn_) + 1;
    const int rb0 = int(fn_) + 8, rb1 = int(fn_) + 9;
    const device uchar* wl = w_bytes + (w_col + long(fm)) * row_bytes + 16 * int(fn_);
    const device bfloat* x0a = x + long(min(ra0, M - 1)) * long(K) + 16 * int(fm);
    const device bfloat* x1a = x + long(min(ra1, M - 1)) * long(K) + 16 * int(fm);
    const device bfloat* x0b = x + long(min(rb0, M - 1)) * long(K) + 16 * int(fm);
    const device bfloat* x1b = x + long(min(rb1, M - 1)) * long(K) + 16 * int(fm);

    simdgroup_matrix<float, 8, 8> acc0a = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1a = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc0b = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1b = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (w_col + long(fm)) * groups + g_off;

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const vec<bfloat, 8> xa0 = *((const device vec<bfloat, 8>*)(x0a + k));
        const vec<bfloat, 8> xb0 = *((const device vec<bfloat, 8>*)(x0a + k + 8));
        const vec<bfloat, 8> xa1 = *((const device vec<bfloat, 8>*)(x1a + k));
        const vec<bfloat, 8> xb1 = *((const device vec<bfloat, 8>*)(x1a + k + 8));
        const vec<bfloat, 8> ya0 = *((const device vec<bfloat, 8>*)(x0b + k));
        const vec<bfloat, 8> yb0 = *((const device vec<bfloat, 8>*)(x0b + k + 8));
        const vec<bfloat, 8> ya1 = *((const device vec<bfloat, 8>*)(x1b + k));
        const vec<bfloat, 8> yb1 = *((const device vec<bfloat, 8>*)(x1b + k + 8));
        const int kg = k >> 6;
        const uint4 w0l = *((const device uint4*)(wl + 0 * row_bytes + k));
        const uint4 w0h = *((const device uint4*)(wl + 0 * row_bytes + k + 16));
        const uint4 w1l = *((const device uint4*)(wl + 8 * row_bytes + k));
        const uint4 w1h = *((const device uint4*)(wl + 8 * row_bytes + k + 16));
        const float sc0 = float(scales[sb_base + 0 * groups + kg]);
        const float bs0 = float(biases[sb_base + 0 * groups + kg]);
        const float sc1 = float(scales[sb_base + 8 * groups + kg]);
        const float bs1 = float(biases[sb_base + 8 * groups + kg]);
        DMLX_Q8_BF16_MMA_STEP_M16(acc0a, acc0b, w0l, w0h, sc0, bs0, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
        DMLX_Q8_BF16_MMA_STEP_M16(acc1a, acc1b, w1l, w1h, sc1, bs1, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
    }
    if (sgid > 0u) {
        part[((int(sgid) - 1) * 4 + 0) * 32 + int(lane)] = float2(acc0a.thread_elements()[0], acc0a.thread_elements()[1]);
        part[((int(sgid) - 1) * 4 + 1) * 32 + int(lane)] = float2(acc1a.thread_elements()[0], acc1a.thread_elements()[1]);
        part[((int(sgid) - 1) * 4 + 2) * 32 + int(lane)] = float2(acc0b.thread_elements()[0], acc0b.thread_elements()[1]);
        part[((int(sgid) - 1) * 4 + 3) * 32 + int(lane)] = float2(acc1b.thread_elements()[0], acc1b.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float2 t0a = float2(acc0a.thread_elements()[0], acc0a.thread_elements()[1]);
        float2 t1a = float2(acc1a.thread_elements()[0], acc1a.thread_elements()[1]);
        float2 t0b = float2(acc0b.thread_elements()[0], acc0b.thread_elements()[1]);
        float2 t1b = float2(acc1b.thread_elements()[0], acc1b.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            t0a += part[(wk * 4 + 0) * 32 + int(lane)];
            t1a += part[(wk * 4 + 1) * 32 + int(lane)];
            t0b += part[(wk * 4 + 2) * 32 + int(lane)];
            t1b += part[(wk * 4 + 3) * 32 + int(lane)];
        }
        if (ra0 < M) { y[long(ra0) * long(out_stride) + y_col + 0 + long(fm)] = OutT(t0a.x); y[long(ra0) * long(out_stride) + y_col + 8 + long(fm)] = OutT(t1a.x); }
        if (ra1 < M) { y[long(ra1) * long(out_stride) + y_col + 0 + long(fm)] = OutT(t0a.y); y[long(ra1) * long(out_stride) + y_col + 8 + long(fm)] = OutT(t1a.y); }
        if (rb0 < M) { y[long(rb0) * long(out_stride) + y_col + 0 + long(fm)] = OutT(t0b.x); y[long(rb0) * long(out_stride) + y_col + 8 + long(fm)] = OutT(t1b.x); }
        if (rb1 < M) { y[long(rb1) * long(out_stride) + y_col + 0 + long(fm)] = OutT(t0b.y); y[long(rb1) * long(out_stride) + y_col + 8 + long(fm)] = OutT(t1b.y); }
    }
}

// Shared Q4/Q8_G64 fused SwiGLU MMA (M <= 8, BN=16, WK simdgroups across runtime K).
template <int WK, bool IS_Q8>
inline void dmlx_swiglu_mma_m8_impl(
    const device bfloat* x,
    const device uchar* gw, const device bfloat* gs, const device bfloat* gb,
    const device uchar* uw, const device bfloat* us, const device bfloat* ub,
    device bfloat* y,
    threadgroup float2* gpart, threadgroup float2* upart,
    int M, int N, int K,
    uint sgid, uint lane, uint tgx
) {
    constexpr int BK = 128, TN = 2, BN = 16;
    const long row_bytes = IS_Q8 ? long(K) : (long(K) >> 1);
    const int groups = K >> 6;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long y_col = long(tgx) * BN;
    const bool r0 = int(fn_) < M;
    const bool r1 = int(fn_) + 1 < M;
    const long fn_bytes = long(IS_Q8 ? 16 : 8) * long(fn_);
    const device uchar* gwl = gw + (y_col + long(fm)) * row_bytes + fn_bytes;
    const device uchar* uwl = uw + (y_col + long(fm)) * row_bytes + fn_bytes;
    const device bfloat* x0 = x + long(min(int(fn_), M - 1)) * long(K) + 16 * int(fm);
    const device bfloat* x1 = x + long(min(int(fn_) + 1, M - 1)) * long(K) + 16 * int(fm);

    simdgroup_matrix<float, 8, 8> gacc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> gacc1 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> uacc0 = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> uacc1 = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (y_col + long(fm)) * groups + g_off;

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const int kg = k >> 6;
        const float gsc0 = float(gs[sb_base + 0 * groups + kg]), gbs0 = float(gb[sb_base + 0 * groups + kg]);
        const float gsc1 = float(gs[sb_base + 8 * groups + kg]), gbs1 = float(gb[sb_base + 8 * groups + kg]);
        const float usc0 = float(us[sb_base + 0 * groups + kg]), ubs0 = float(ub[sb_base + 0 * groups + kg]);
        const float usc1 = float(us[sb_base + 8 * groups + kg]), ubs1 = float(ub[sb_base + 8 * groups + kg]);
        if (IS_Q8) {
            const vec<bfloat, 8> xa0 = *((const device vec<bfloat, 8>*)(x0 + k));
            const vec<bfloat, 8> xb0 = *((const device vec<bfloat, 8>*)(x0 + k + 8));
            const vec<bfloat, 8> xa1 = *((const device vec<bfloat, 8>*)(x1 + k));
            const vec<bfloat, 8> xb1 = *((const device vec<bfloat, 8>*)(x1 + k + 8));
            const uint4 gw0l = *((const device uint4*)(gwl + 0 * row_bytes + k));
            const uint4 gw0h = *((const device uint4*)(gwl + 0 * row_bytes + k + 16));
            const uint4 gw1l = *((const device uint4*)(gwl + 8 * row_bytes + k));
            const uint4 gw1h = *((const device uint4*)(gwl + 8 * row_bytes + k + 16));
            const uint4 uw0l = *((const device uint4*)(uwl + 0 * row_bytes + k));
            const uint4 uw0h = *((const device uint4*)(uwl + 0 * row_bytes + k + 16));
            const uint4 uw1l = *((const device uint4*)(uwl + 8 * row_bytes + k));
            const uint4 uw1h = *((const device uint4*)(uwl + 8 * row_bytes + k + 16));
            DMLX_Q8_BF16_MMA_STEP(gacc0, gw0l, gw0h, gsc0, gbs0, xa0, xa1, xb0, xb1);
            DMLX_Q8_BF16_MMA_STEP(gacc1, gw1l, gw1h, gsc1, gbs1, xa0, xa1, xb0, xb1);
            DMLX_Q8_BF16_MMA_STEP(uacc0, uw0l, uw0h, usc0, ubs0, xa0, xa1, xb0, xb1);
            DMLX_Q8_BF16_MMA_STEP(uacc1, uw1l, uw1h, usc1, ubs1, xa0, xa1, xb0, xb1);
        } else {
            const vec<half, 8> xa0 = dmlx_load_h8(x0 + k), xb0 = dmlx_load_h8(x0 + k + 8);
            const vec<half, 8> xa1 = dmlx_load_h8(x1 + k), xb1 = dmlx_load_h8(x1 + k + 8);
            const long k2 = long(k) >> 1;
            const uint4 gwq0 = *((const device uint4*)(gwl + 0 * row_bytes + k2));
            const uint4 gwq1 = *((const device uint4*)(gwl + 8 * row_bytes + k2));
            const uint4 uwq0 = *((const device uint4*)(uwl + 0 * row_bytes + k2));
            const uint4 uwq1 = *((const device uint4*)(uwl + 8 * row_bytes + k2));
            DMLX_Q4_HALF_MMA_STEP(gacc0, gwq0, gsc0, gbs0, xa0, xa1, xb0, xb1);
            DMLX_Q4_HALF_MMA_STEP(gacc1, gwq1, gsc1, gbs1, xa0, xa1, xb0, xb1);
            DMLX_Q4_HALF_MMA_STEP(uacc0, uwq0, usc0, ubs0, xa0, xa1, xb0, xb1);
            DMLX_Q4_HALF_MMA_STEP(uacc1, uwq1, usc1, ubs1, xa0, xa1, xb0, xb1);
        }
    }
    if (sgid > 0u) {
        gpart[((int(sgid) - 1) * TN + 0) * 32 + int(lane)] = float2(gacc0.thread_elements()[0], gacc0.thread_elements()[1]);
        gpart[((int(sgid) - 1) * TN + 1) * 32 + int(lane)] = float2(gacc1.thread_elements()[0], gacc1.thread_elements()[1]);
        upart[((int(sgid) - 1) * TN + 0) * 32 + int(lane)] = float2(uacc0.thread_elements()[0], uacc0.thread_elements()[1]);
        upart[((int(sgid) - 1) * TN + 1) * 32 + int(lane)] = float2(uacc1.thread_elements()[0], uacc1.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float2 gt0 = float2(gacc0.thread_elements()[0], gacc0.thread_elements()[1]);
        float2 gt1 = float2(gacc1.thread_elements()[0], gacc1.thread_elements()[1]);
        float2 ut0 = float2(uacc0.thread_elements()[0], uacc0.thread_elements()[1]);
        float2 ut1 = float2(uacc1.thread_elements()[0], uacc1.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            gt0 += gpart[(wk * TN + 0) * 32 + int(lane)];
            gt1 += gpart[(wk * TN + 1) * 32 + int(lane)];
            ut0 += upart[(wk * TN + 0) * 32 + int(lane)];
            ut1 += upart[(wk * TN + 1) * 32 + int(lane)];
        }
        float2 o0 = (gt0 / (1.0f + exp(-gt0))) * ut0;
        float2 o1 = (gt1 / (1.0f + exp(-gt1))) * ut1;
        if (r0) { y[long(fn_) * N + y_col + 0 + long(fm)] = bfloat(o0.x); y[long(fn_) * N + y_col + 8 + long(fm)] = bfloat(o1.x); }
        if (r1) { y[(long(fn_) + 1) * N + y_col + 0 + long(fm)] = bfloat(o0.y); y[(long(fn_) + 1) * N + y_col + 8 + long(fm)] = bfloat(o1.y); }
    }
}

// Shared Q4/Q8_G64 fused SwiGLU MMA (M <= 16, BN=8, WK simdgroups across K).
// Pass K_CONST == 0 to use runtime `K_rt`.
template <int WK, bool IS_Q8, int K_CONST = 0>
inline void dmlx_swiglu_mma_m16_impl(
    const device bfloat* x,
    const device uchar* gw, const device bfloat* gs, const device bfloat* gb,
    const device uchar* uw, const device bfloat* us, const device bfloat* ub,
    device bfloat* y,
    threadgroup float2* gpart, threadgroup float2* upart,
    int M, int N, int K_rt,
    uint sgid, uint lane, uint tgx
) {
    constexpr int BK = 128, BN = 8;
    const int K = (K_CONST > 0) ? K_CONST : K_rt;
    const long row_bytes = IS_Q8 ? long(K) : (long(K) >> 1);
    const int groups = K >> 6;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn_ = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long y_col = long(tgx) * BN;
    const int ra0 = int(fn_), ra1 = int(fn_) + 1;
    const int rb0 = int(fn_) + 8, rb1 = int(fn_) + 9;
    const long fn_bytes = long(IS_Q8 ? 16 : 8) * long(fn_);
    const device uchar* gwl = gw + (y_col + long(fm)) * row_bytes + fn_bytes;
    const device uchar* uwl = uw + (y_col + long(fm)) * row_bytes + fn_bytes;
    const device bfloat* x0a = x + long(min(ra0, M - 1)) * long(K) + 16 * int(fm);
    const device bfloat* x1a = x + long(min(ra1, M - 1)) * long(K) + 16 * int(fm);
    const device bfloat* x0b = x + long(min(rb0, M - 1)) * long(K) + 16 * int(fm);
    const device bfloat* x1b = x + long(min(rb1, M - 1)) * long(K) + 16 * int(fm);

    simdgroup_matrix<float, 8, 8> ga = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> gb_acc = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> ua = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> ub_acc = simdgroup_matrix<float, 8, 8>(0.0f);
    const int g_off = int(fn_) >> 2;
    const long sb_base = (y_col + long(fm)) * groups + g_off;

    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        const int kg = k >> 6;
        const float gsc = float(gs[sb_base + kg]), gbs = float(gb[sb_base + kg]);
        const float usc = float(us[sb_base + kg]), ubs = float(ub[sb_base + kg]);
        if (IS_Q8) {
            const vec<bfloat, 8> xa0 = *((const device vec<bfloat, 8>*)(x0a + k));
            const vec<bfloat, 8> xb0 = *((const device vec<bfloat, 8>*)(x0a + k + 8));
            const vec<bfloat, 8> xa1 = *((const device vec<bfloat, 8>*)(x1a + k));
            const vec<bfloat, 8> xb1 = *((const device vec<bfloat, 8>*)(x1a + k + 8));
            const vec<bfloat, 8> ya0 = *((const device vec<bfloat, 8>*)(x0b + k));
            const vec<bfloat, 8> yb0 = *((const device vec<bfloat, 8>*)(x0b + k + 8));
            const vec<bfloat, 8> ya1 = *((const device vec<bfloat, 8>*)(x1b + k));
            const vec<bfloat, 8> yb1 = *((const device vec<bfloat, 8>*)(x1b + k + 8));
            const uint4 gwl0 = *((const device uint4*)(gwl + k));
            const uint4 gwh0 = *((const device uint4*)(gwl + k + 16));
            const uint4 uwl0 = *((const device uint4*)(uwl + k));
            const uint4 uwh0 = *((const device uint4*)(uwl + k + 16));
            DMLX_Q8_BF16_MMA_STEP_M16(ga, gb_acc, gwl0, gwh0, gsc, gbs, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
            DMLX_Q8_BF16_MMA_STEP_M16(ua, ub_acc, uwl0, uwh0, usc, ubs, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
        } else {
            const vec<half, 8> xa0 = dmlx_load_h8(x0a + k), xb0 = dmlx_load_h8(x0a + k + 8);
            const vec<half, 8> xa1 = dmlx_load_h8(x1a + k), xb1 = dmlx_load_h8(x1a + k + 8);
            const vec<half, 8> ya0 = dmlx_load_h8(x0b + k), yb0 = dmlx_load_h8(x0b + k + 8);
            const vec<half, 8> ya1 = dmlx_load_h8(x1b + k), yb1 = dmlx_load_h8(x1b + k + 8);
            const long k2 = long(k) >> 1;
            const uint4 gwq0 = *((const device uint4*)(gwl + k2));
            const uint4 uwq0 = *((const device uint4*)(uwl + k2));
            DMLX_Q4_HALF_MMA_STEP_M16(ga, gb_acc, gwq0, gsc, gbs, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
            DMLX_Q4_HALF_MMA_STEP_M16(ua, ub_acc, uwq0, usc, ubs, xa0, xa1, xb0, xb1, ya0, ya1, yb0, yb1);
        }
    }
    if (sgid > 0u) {
        gpart[((int(sgid) - 1) * 2 + 0) * 32 + int(lane)] = float2(ga.thread_elements()[0], ga.thread_elements()[1]);
        gpart[((int(sgid) - 1) * 2 + 1) * 32 + int(lane)] = float2(gb_acc.thread_elements()[0], gb_acc.thread_elements()[1]);
        upart[((int(sgid) - 1) * 2 + 0) * 32 + int(lane)] = float2(ua.thread_elements()[0], ua.thread_elements()[1]);
        upart[((int(sgid) - 1) * 2 + 1) * 32 + int(lane)] = float2(ub_acc.thread_elements()[0], ub_acc.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float2 gta = float2(ga.thread_elements()[0], ga.thread_elements()[1]);
        float2 gtb = float2(gb_acc.thread_elements()[0], gb_acc.thread_elements()[1]);
        float2 uta = float2(ua.thread_elements()[0], ua.thread_elements()[1]);
        float2 utb = float2(ub_acc.thread_elements()[0], ub_acc.thread_elements()[1]);
        #pragma unroll
        for (int wk = 0; wk < WK - 1; ++wk) {
            gta += gpart[(wk * 2 + 0) * 32 + int(lane)];
            gtb += gpart[(wk * 2 + 1) * 32 + int(lane)];
            uta += upart[(wk * 2 + 0) * 32 + int(lane)];
            utb += upart[(wk * 2 + 1) * 32 + int(lane)];
        }
        float2 oa = (gta / (1.0f + exp(-gta))) * uta;
        float2 ob = (gtb / (1.0f + exp(-gtb))) * utb;
        if (ra0 < M) y[long(ra0) * N + y_col + long(fm)] = bfloat(oa.x);
        if (ra1 < M) y[long(ra1) * N + y_col + long(fm)] = bfloat(oa.y);
        if (rb0 < M) y[long(rb0) * N + y_col + long(fm)] = bfloat(ob.x);
        if (rb1 < M) y[long(rb1) * N + y_col + long(fm)] = bfloat(ob.y);
    }
}

// Shared BM=16 zero-barrier FP16 MMA Q4 MoE prefill Gate+Up+SwiGLU (K=2048, gs=64).
template <typename PairT, uint INTER>
kernel void dmlx_moe_gu_swiglu_prefill_tpl(
    const device bfloat* x [[buffer(0)]],
    const device uint* u_work_exp [[buffer(1)]],
    const device uint* u_work_off [[buffer(2)]],
    const device uint* u_work_cnt [[buffer(3)]],
    const device PairT* u_pairs [[buffer(4)]],
    const device uchar* w_gu [[buffer(5)]],
    const device bfloat* sc_gu [[buffer(6)]],
    const device bfloat* bs_gu [[buffer(7)]],
    device bfloat* mid [[buffer(8)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint tid = tid3.x;
    const uint u = tgid.y;
    const uint e = u_work_exp[u];
    const uint off = u_work_off[u];
    const uint cnt = u_work_cnt[u];
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    threadgroup uint tg_toks[16];
    threadgroup uint tg_oslots[16];
    if (tid < cnt) {
        const uint pair = uint(u_pairs[off + tid]);
        tg_toks[tid] = pair >> 3u;
        tg_oslots[tid] = pair;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn_ = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    const bool r0 = fn_ < cnt;
    const bool r1 = (fn_ + 1u) < cnt;
    const bool has_b1 = cnt > 8u;
    const bool r2 = (fn_ + 8u) < cnt;
    const bool r3 = (fn_ + 9u) < cnt;
    const uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    const device bfloat* x0 = x + (size_t)tg_toks[min(fn_, cnt - 1u)] * 2048u + kx;
    const device bfloat* x1 = x + (size_t)tg_toks[min(fn_ + 1u, cnt - 1u)] * 2048u + kx;
    const device bfloat* x2 = x + (size_t)tg_toks[min(fn_ + 8u, cnt - 1u)] * 2048u + kx;
    const device bfloat* x3 = x + (size_t)tg_toks[min(fn_ + 9u, cnt - 1u)] * 2048u + kx;

    const long ng0 = (long)tgid.x * 32 + (long)sg * 8 + (long)fm;
    const long row_g0 = (long)e * (long)(2u * INTER) + ng0;
    const long row_u0 = row_g0 + (long)INTER;
    float2 out_g0 = float2(0.0f), out_u0 = float2(0.0f);
    float2 out_g1 = float2(0.0f), out_u1 = float2(0.0f);

    for (int g = 0; g < 32; ++g) {
        simdgroup_matrix<float, 8, 8> acc_g0 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_u0 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_g1 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_u1 = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum0 = float2(0.0f), xsum1 = float2(0.0f);
        const device uchar* wg0 = w_gu + row_g0 * 1024 + (long)g * 32;
        const device uchar* wu0 = w_gu + row_u0 * 1024 + (long)g * 32;
        for (int qd = 0; qd < 2; ++qd) {
            const int kq = g * 64 + qd * 32;
            const bfloat4 va = *((const device bfloat4*)(x0 + kq));
            const bfloat4 vb = *((const device bfloat4*)(x1 + kq));
            const half4 ha = half4(half(va[0]), half(va[1]), half(va[2]), half(va[3]));
            const half4 hb = half4(half(vb[0]), half(vb[1]), half(vb[2]), half(vb[3]));
            xsum0 += float2(float(ha[0]) + float(ha[1]) + float(ha[2]) + float(ha[3]),
                            float(hb[0]) + float(hb[1]) + float(hb[2]) + float(hb[3]));
            half4 hc, hd;
            if (has_b1) {
                const bfloat4 vc = *((const device bfloat4*)(x2 + kq));
                const bfloat4 vd = *((const device bfloat4*)(x3 + kq));
                hc = half4(half(vc[0]), half(vc[1]), half(vc[2]), half(vc[3]));
                hd = half4(half(vd[0]), half(vd[1]), half(vd[2]), half(vd[3]));
                xsum1 += float2(float(hc[0]) + float(hc[1]) + float(hc[2]) + float(hc[3]),
                                float(hd[0]) + float(hd[1]) + float(hd[2]) + float(hd[3]));
            }
            const uint wdg0 = ((const device uint*)(wg0 + qd * 16))[fn_ >> 1u];
            const uint wdu0 = ((const device uint*)(wu0 + qd * 16))[fn_ >> 1u];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                simdgroup_matrix<half, 8, 8> ma_g, ma_u, mb0;
                mb0.thread_elements()[0] = ha[j];
                mb0.thread_elements()[1] = hb[j];
                uint pr = ((wdg0 >> (j * 4)) & 0x000F000Fu) | 0x64006400u;
                ma_g.thread_elements()[0] = as_type<half>(ushort(pr));
                ma_g.thread_elements()[1] = as_type<half>(ushort(pr >> 16));
                simdgroup_multiply_accumulate(acc_g0, ma_g, mb0, acc_g0);
                pr = ((wdu0 >> (j * 4)) & 0x000F000Fu) | 0x64006400u;
                ma_u.thread_elements()[0] = as_type<half>(ushort(pr));
                ma_u.thread_elements()[1] = as_type<half>(ushort(pr >> 16));
                simdgroup_multiply_accumulate(acc_u0, ma_u, mb0, acc_u0);
                if (has_b1) {
                    simdgroup_matrix<half, 8, 8> mb1;
                    mb1.thread_elements()[0] = hc[j];
                    mb1.thread_elements()[1] = hd[j];
                    simdgroup_multiply_accumulate(acc_g1, ma_g, mb1, acc_g1);
                    simdgroup_multiply_accumulate(acc_u1, ma_u, mb1, acc_u1);
                }
            }
        }
        xsum0 += float2(simd_shuffle_xor(xsum0.x, 2), simd_shuffle_xor(xsum0.y, 2));
        xsum0 += float2(simd_shuffle_xor(xsum0.x, 4), simd_shuffle_xor(xsum0.y, 4));
        xsum0 += float2(simd_shuffle_xor(xsum0.x, 16), simd_shuffle_xor(xsum0.y, 16));
        const float sc_g = float(sc_gu[row_g0 * 32 + g]);
        const float bi_g = float(bs_gu[row_g0 * 32 + g]) - 1024.0f * sc_g;
        const float sc_u = float(sc_gu[row_u0 * 32 + g]);
        const float bi_u = float(bs_gu[row_u0 * 32 + g]) - 1024.0f * sc_u;
        out_g0 += sc_g * float2(acc_g0.thread_elements()[0], acc_g0.thread_elements()[1]) + bi_g * xsum0;
        out_u0 += sc_u * float2(acc_u0.thread_elements()[0], acc_u0.thread_elements()[1]) + bi_u * xsum0;
        if (has_b1) {
            xsum1 += float2(simd_shuffle_xor(xsum1.x, 2), simd_shuffle_xor(xsum1.y, 2));
            xsum1 += float2(simd_shuffle_xor(xsum1.x, 4), simd_shuffle_xor(xsum1.y, 4));
            xsum1 += float2(simd_shuffle_xor(xsum1.x, 16), simd_shuffle_xor(xsum1.y, 16));
            out_g1 += sc_g * float2(acc_g1.thread_elements()[0], acc_g1.thread_elements()[1]) + bi_g * xsum1;
            out_u1 += sc_u * float2(acc_u1.thread_elements()[0], acc_u1.thread_elements()[1]) + bi_u * xsum1;
        }
    }
    const size_t n_col = (size_t)ng0;
    if (r0) {
        bfloat ga = bfloat(out_g0.x / (1.0f + exp(-out_g0.x)));
        mid[(size_t)tg_oslots[fn_] * INTER + n_col] = bfloat(float(ga) * float(bfloat(out_u0.x)));
    }
    if (r1) {
        bfloat ga = bfloat(out_g0.y / (1.0f + exp(-out_g0.y)));
        mid[(size_t)tg_oslots[fn_ + 1u] * INTER + n_col] = bfloat(float(ga) * float(bfloat(out_u0.y)));
    }
    if (r2) {
        bfloat ga = bfloat(out_g1.x / (1.0f + exp(-out_g1.x)));
        mid[(size_t)tg_oslots[fn_ + 8u] * INTER + n_col] = bfloat(float(ga) * float(bfloat(out_u1.x)));
    }
    if (r3) {
        bfloat ga = bfloat(out_g1.y / (1.0f + exp(-out_g1.y)));
        mid[(size_t)tg_oslots[fn_ + 9u] * INTER + n_col] = bfloat(float(ga) * float(bfloat(out_u1.y)));
    }
}

// Shared BM=16 zero-barrier FP16 MMA Q4 MoE prefill Down (K=INTER, N=2048, gs=64).
template <typename PairT, uint INTER>
kernel void dmlx_moe_down_prefill_tpl(
    const device bfloat* mid [[buffer(0)]],
    const device uint* u_work_exp [[buffer(1)]],
    const device uint* u_work_off [[buffer(2)]],
    const device uint* u_work_cnt [[buffer(3)]],
    const device PairT* u_pairs [[buffer(4)]],
    const device uchar* w_d [[buffer(5)]],
    const device bfloat* sc_d [[buffer(6)]],
    const device bfloat* bs_d [[buffer(7)]],
    device bfloat* d_out [[buffer(8)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint tid = tid3.x;
    constexpr int GROUPS = int(INTER >> 6u);
    constexpr long ROW_BYTES = long(INTER >> 1u);
    const uint u = tgid.y;
    const uint e = u_work_exp[u];
    const uint off = u_work_off[u];
    const uint cnt = u_work_cnt[u];
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    threadgroup uint tg_oslots[16];
    if (tid < cnt) tg_oslots[tid] = uint(u_pairs[off + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn_ = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    const bool r0 = fn_ < cnt;
    const bool r1 = (fn_ + 1u) < cnt;
    const bool has_b1 = cnt > 8u;
    const bool r2 = (fn_ + 8u) < cnt;
    const bool r3 = (fn_ + 9u) < cnt;
    const uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    const device bfloat* x0 = mid + (size_t)tg_oslots[min(fn_, cnt - 1u)] * INTER + kx;
    const device bfloat* x1 = mid + (size_t)tg_oslots[min(fn_ + 1u, cnt - 1u)] * INTER + kx;
    const device bfloat* x2 = mid + (size_t)tg_oslots[min(fn_ + 8u, cnt - 1u)] * INTER + kx;
    const device bfloat* x3 = mid + (size_t)tg_oslots[min(fn_ + 9u, cnt - 1u)] * INTER + kx;

    const long nbase = (long)tgid.x * 64 + (long)sg * 16;
    float2 out0 = float2(0.0f), out1 = float2(0.0f);
    float2 out2 = float2(0.0f), out3 = float2(0.0f);

    for (int g = 0; g < GROUPS; ++g) {
        simdgroup_matrix<float, 8, 8> acc0 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc2 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc3 = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum0 = float2(0.0f), xsum1 = float2(0.0f);
        const long r0_row = (long)e * 2048 + nbase + (long)fm;
        const device uchar* w0 = w_d + r0_row * ROW_BYTES + (long)g * 32;
        const device uchar* w1 = w0 + 8 * ROW_BYTES;
        for (int qd = 0; qd < 2; ++qd) {
            const int kq = g * 64 + qd * 32;
            const bfloat4 va = *((const device bfloat4*)(x0 + kq));
            const bfloat4 vb = *((const device bfloat4*)(x1 + kq));
            const half4 ha = half4(half(va[0]), half(va[1]), half(va[2]), half(va[3]));
            const half4 hb = half4(half(vb[0]), half(vb[1]), half(vb[2]), half(vb[3]));
            xsum0 += float2(float(ha[0]) + float(ha[1]) + float(ha[2]) + float(ha[3]),
                            float(hb[0]) + float(hb[1]) + float(hb[2]) + float(hb[3]));
            half4 hc, hd;
            if (has_b1) {
                const bfloat4 vc = *((const device bfloat4*)(x2 + kq));
                const bfloat4 vd = *((const device bfloat4*)(x3 + kq));
                hc = half4(half(vc[0]), half(vc[1]), half(vc[2]), half(vc[3]));
                hd = half4(half(vd[0]), half(vd[1]), half(vd[2]), half(vd[3]));
                xsum1 += float2(float(hc[0]) + float(hc[1]) + float(hc[2]) + float(hc[3]),
                                float(hd[0]) + float(hd[1]) + float(hd[2]) + float(hd[3]));
            }
            const uint wd0 = ((const device uint*)(w0 + qd * 16))[fn_ >> 1u];
            const uint wd1 = ((const device uint*)(w1 + qd * 16))[fn_ >> 1u];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                simdgroup_matrix<half, 8, 8> ma0, ma1, mb0;
                mb0.thread_elements()[0] = ha[j];
                mb0.thread_elements()[1] = hb[j];
                uint pr = ((wd0 >> (j * 4)) & 0x000F000Fu) | 0x64006400u;
                ma0.thread_elements()[0] = as_type<half>(ushort(pr));
                ma0.thread_elements()[1] = as_type<half>(ushort(pr >> 16));
                simdgroup_multiply_accumulate(acc0, ma0, mb0, acc0);
                pr = ((wd1 >> (j * 4)) & 0x000F000Fu) | 0x64006400u;
                ma1.thread_elements()[0] = as_type<half>(ushort(pr));
                ma1.thread_elements()[1] = as_type<half>(ushort(pr >> 16));
                simdgroup_multiply_accumulate(acc1, ma1, mb0, acc1);
                if (has_b1) {
                    simdgroup_matrix<half, 8, 8> mb1;
                    mb1.thread_elements()[0] = hc[j];
                    mb1.thread_elements()[1] = hd[j];
                    simdgroup_multiply_accumulate(acc2, ma0, mb1, acc2);
                    simdgroup_multiply_accumulate(acc3, ma1, mb1, acc3);
                }
            }
        }
        xsum0 += float2(simd_shuffle_xor(xsum0.x, 2), simd_shuffle_xor(xsum0.y, 2));
        xsum0 += float2(simd_shuffle_xor(xsum0.x, 4), simd_shuffle_xor(xsum0.y, 4));
        xsum0 += float2(simd_shuffle_xor(xsum0.x, 16), simd_shuffle_xor(xsum0.y, 16));
        const float sc0 = float(sc_d[(r0_row + 0) * GROUPS + g]);
        const float bi0 = float(bs_d[(r0_row + 0) * GROUPS + g]) - 1024.0f * sc0;
        const float sc1 = float(sc_d[(r0_row + 8) * GROUPS + g]);
        const float bi1 = float(bs_d[(r0_row + 8) * GROUPS + g]) - 1024.0f * sc1;
        out0 += sc0 * float2(acc0.thread_elements()[0], acc0.thread_elements()[1]) + bi0 * xsum0;
        out1 += sc1 * float2(acc1.thread_elements()[0], acc1.thread_elements()[1]) + bi1 * xsum0;
        if (has_b1) {
            xsum1 += float2(simd_shuffle_xor(xsum1.x, 2), simd_shuffle_xor(xsum1.y, 2));
            xsum1 += float2(simd_shuffle_xor(xsum1.x, 4), simd_shuffle_xor(xsum1.y, 4));
            xsum1 += float2(simd_shuffle_xor(xsum1.x, 16), simd_shuffle_xor(xsum1.y, 16));
            out2 += sc0 * float2(acc2.thread_elements()[0], acc2.thread_elements()[1]) + bi0 * xsum1;
            out3 += sc1 * float2(acc3.thread_elements()[0], acc3.thread_elements()[1]) + bi1 * xsum1;
        }
    }
    const long n0 = nbase + (long)fm;
    if (r0) {
        d_out[(size_t)tg_oslots[fn_] * 2048u + (size_t)n0] = bfloat(out0.x);
        d_out[(size_t)tg_oslots[fn_] * 2048u + (size_t)(n0 + 8)] = bfloat(out1.x);
    }
    if (r1) {
        d_out[(size_t)tg_oslots[fn_ + 1u] * 2048u + (size_t)n0] = bfloat(out0.y);
        d_out[(size_t)tg_oslots[fn_ + 1u] * 2048u + (size_t)(n0 + 8)] = bfloat(out1.y);
    }
    if (r2) {
        d_out[(size_t)tg_oslots[fn_ + 8u] * 2048u + (size_t)n0] = bfloat(out2.x);
        d_out[(size_t)tg_oslots[fn_ + 8u] * 2048u + (size_t)(n0 + 8)] = bfloat(out3.x);
    }
    if (r3) {
        d_out[(size_t)tg_oslots[fn_ + 9u] * 2048u + (size_t)n0] = bfloat(out2.y);
        d_out[(size_t)tg_oslots[fn_ + 9u] * 2048u + (size_t)(n0 + 8)] = bfloat(out3.y);
    }
}

// Shared ANE channel-major FP16 -> row-major BF16 32x32 tiled transpose.
template <uint TAG>
kernel void dmlx_ane_unpack_bf16_tpl(
    const device half* y_ane [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant uint* prm [[buffer(2)]], // [S, out_dim, y_stride]
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const uint S = prm[0];
    const uint out_dim = prm[1];
    const uint y_stride = prm[2];
    const uint c0 = tgid.x * 32u;
    const uint r0 = tgid.y * 32u;
    const uint lane = tid2.x;
    const uint wy = tid2.y;
    threadgroup half tile[32][33];
    const uint r_in = r0 + lane;
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        const uint lc = wy + k * 8u;
        const uint c_in = c0 + lc;
        tile[lc][lane] = (c_in < out_dim && r_in < S) ? y_ane[(size_t)c_in * (size_t)y_stride + r_in] : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c_out = c0 + lane;
    if (c_out < out_dim) {
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const uint lr = wy + k * 8u;
            const uint r_out = r0 + lr;
            if (r_out < S) out[(size_t)r_out * (size_t)out_dim + c_out] = bfloat(float(tile[lane][lr]));
        }
    }
}

// Shared draft-feature tap copy: h [L, H] -> tap_out [L, n_slots * H] at `slot`.
template <typename InT, typename OutT>
inline void dmlx_copy_tap_impl(
    const device InT* h,
    device OutT* tap,
    uint H, uint slot, uint n_slots,
    uint2 gid
) {
    if (gid.x < H) {
        tap[(ulong)gid.y * (ulong)(n_slots * H) + (ulong)(slot * H) + gid.x] =
            OutT(h[(ulong)gid.y * (ulong)H + gid.x]);
    }
}

// Shared single-slot GPU-chained greedy speculative tree accept walk.
template <bool WRITE_DEFERRED>
inline void dmlx_tree_accept_gpu_impl(
    const device int* argmax_ids,
    const device uint* verify_ids,
    const device int* parents,
    device int* acc_path,
    device int* deferred_path,
    device uint* acc_meta,
    uint L, uint cap_out, uint tid
) {
    if (tid != 0u) return;
    const uint limit = min(cap_out, L);
    int cur = 0;
    acc_path[0] = 0;
    if (WRITE_DEFERRED) deferred_path[0] = 0;
    uint al = 1u;
    uint is_seq = 1u;
    uint want = uint(max(argmax_ids[0], 0));
    while (al < limit) {
        int found = -1;
        for (uint c = 1u; c < L; ++c) {
            if (parents[c] == cur && verify_ids[c] == want) {
                found = int(c);
                break;
            }
        }
        if (found < 0) break;
        acc_path[al] = found;
        if (WRITE_DEFERRED) deferred_path[al] = found;
        if (uint(found) != al) is_seq = 0u;
        want = uint(max(argmax_ids[found], 0));
        cur = found;
        al += 1u;
    }
    acc_meta[0] = al;
    if (WRITE_DEFERRED) acc_meta[1] = is_seq;
}

// Shared BF16 KV slab tree-accept compaction (ascending order, no TG scratch needed).
template <uint HD, bool BUFFER_IN_REGS>
inline void dmlx_kv_compact_bf16_impl(
    device bfloat* k_slab,
    device bfloat* v_slab,
    const device int* path,
    uint old_len, uint cap, uint plen,
    uint h, uint d
) {
    if (d >= HD) return;
    const size_t hbase = (size_t)h * (size_t)cap;
    if (BUFFER_IN_REGS) {
        bfloat rk[32], rv[32];
        for (uint j = 0u; j < plen; ++j) {
            const size_t src = (hbase + (size_t)(old_len + uint(path[j]))) * HD + d;
            rk[j] = k_slab[src];
            rv[j] = v_slab[src];
        }
        for (uint j = 0u; j < plen; ++j) {
            const size_t dst = (hbase + (size_t)(old_len + j)) * HD + d;
            k_slab[dst] = rk[j];
            v_slab[dst] = rv[j];
        }
    } else {
        for (uint i = 0u; i < plen; ++i) {
            const uint src_row = old_len + uint(path[i]);
            const uint dst_row = old_len + i;
            if (src_row != dst_row) {
                k_slab[(hbase + dst_row) * HD + d] = k_slab[(hbase + src_row) * HD + d];
                v_slab[(hbase + dst_row) * HD + d] = v_slab[(hbase + src_row) * HD + d];
            }
        }
    }
}

template <typename InT>
inline bfloat4 dmlx_load_bf4(const device InT* p) {
    return *((const device bfloat4*)p);
}

template <>
inline bfloat4 dmlx_load_bf4<half>(const device half* p) {
    return bfloat4(*((const device half4*)p));
}

// BF16/FP16 affine Q4 (group_size=64) tiled QMM: NT x 8 rows in M, NC x 8 cols in N,
// NSG simdgroups (NSG * 32 threads) split across K groups with reads-first prefetch on NT==1.
template <int NT, int NC, int NSG = 4, typename InT = bfloat, typename OutT = bfloat, bool CLAMP_N = false>
inline void dmlx_q4_bf16_qmm_tile_impl(
    const device InT* x,
    const device uchar* w,
    const device bfloat* sc,
    const device bfloat* bs,
    device OutT* out,
    uint M, uint K, uint N,
    uint m_base, long nbase,
    uint tid,
    threadgroup float2* part
) {
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn_ = ((qid & 2u) << 1u) | ((lane & 1u) << 1u);
    const uint kx = (fm >> 1u) * 8u + (fm & 1u) * 4u;
    const device InT* x_base = x + kx;

    const int groups = int(K >> 6u);
    const bool even_split = ((groups % NSG) == 0);
    const int per = groups / NSG;
    const int g_begin = even_split ? (int(sg) * per) : int(sg);
    const int g_end = even_split ? (g_begin + per) : groups;
    const int g_step = even_split ? 1 : NSG;
    const long row_bytes = (long)(K >> 1u);
    const long r0_row = nbase + (long)fm;

    float2 out_m[NT][NC];
    #pragma unroll
    for (int m = 0; m < NT; ++m) {
        #pragma unroll
        for (int c = 0; c < NC; ++c) out_m[m][c] = float2(0.0f);
    }

    if (NT == 1) {
        const uint r0 = min(m_base + fn_, M - 1u);
        const uint r1 = min(m_base + fn_ + 1u, M - 1u);
        const device InT* xr0 = x_base + (size_t)r0 * K;
        const device InT* xr1 = x_base + (size_t)r1 * K;
        const uint lane_w = fn_ >> 1u;
        uint wd0[NC], wd1[NC];
        float sv[NC], bv[NC];
        if (g_begin < g_end) {
            #pragma unroll
            for (int c = 0; c < NC; ++c) {
                const long rc = CLAMP_N ? min(r0_row + (long)c * 8, long(N - 1u)) : (r0_row + (long)c * 8);
                const device uchar* wc = w + rc * row_bytes + (long)g_begin * 32;
                wd0[c] = ((const device uint*)wc)[lane_w];
                wd1[c] = ((const device uint*)(wc + 16))[lane_w];
                sv[c] = float(sc[rc * groups + g_begin]);
                bv[c] = float(bs[rc * groups + g_begin]);
            }
        }
        for (int g = g_begin; g < g_end; g += g_step) {
            const int kq0 = g * 64;
            const bfloat4 va0 = dmlx_load_bf4(xr0 + kq0);
            const bfloat4 vb0 = dmlx_load_bf4(xr1 + kq0);
            const bfloat4 va1 = dmlx_load_bf4(xr0 + kq0 + 32);
            const bfloat4 vb1 = dmlx_load_bf4(xr1 + kq0 + 32);
            uint n_wd0[NC], n_wd1[NC];
            float n_sv[NC], n_bv[NC];
            const int gn = g + g_step;
            if (gn < g_end) {
                #pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const long rc = CLAMP_N ? min(r0_row + (long)c * 8, long(N - 1u)) : (r0_row + (long)c * 8);
                    const device uchar* wnc = w + rc * row_bytes + (long)gn * 32;
                    n_wd0[c] = ((const device uint*)wnc)[lane_w];
                    n_wd1[c] = ((const device uint*)(wnc + 16))[lane_w];
                    n_sv[c] = float(sc[rc * groups + gn]);
                    n_bv[c] = float(bs[rc * groups + gn]);
                }
            }
            simdgroup_matrix<float, 8, 8> acc[NC];
            #pragma unroll
            for (int c = 0; c < NC; ++c) acc[c] = simdgroup_matrix<float, 8, 8>(0.0f);
            float2 xsum = float2(float(va0[0]) + float(va0[1]) + float(va0[2]) + float(va0[3]),
                                 float(vb0[0]) + float(vb0[1]) + float(vb0[2]) + float(vb0[3]));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                simdgroup_matrix<bfloat, 8, 8> mb;
                mb.thread_elements()[0] = va0[j];
                mb.thread_elements()[1] = vb0[j];
                #pragma unroll
                for (int c = 0; c < NC; ++c) {
                    simdgroup_matrix<bfloat, 8, 8> ma;
                    const uint pr = ((wd0[c] >> (j * 4)) & 0x000F000Fu) | 0x43004300u;
                    ma.thread_elements()[0] = as_type<bfloat>(ushort(pr));
                    ma.thread_elements()[1] = as_type<bfloat>(ushort(pr >> 16));
                    simdgroup_multiply_accumulate(acc[c], ma, mb, acc[c]);
                }
            }
            xsum += float2(float(va1[0]) + float(va1[1]) + float(va1[2]) + float(va1[3]),
                           float(vb1[0]) + float(vb1[1]) + float(vb1[2]) + float(vb1[3]));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                simdgroup_matrix<bfloat, 8, 8> mb;
                mb.thread_elements()[0] = va1[j];
                mb.thread_elements()[1] = vb1[j];
                #pragma unroll
                for (int c = 0; c < NC; ++c) {
                    simdgroup_matrix<bfloat, 8, 8> ma;
                    const uint pr = ((wd1[c] >> (j * 4)) & 0x000F000Fu) | 0x43004300u;
                    ma.thread_elements()[0] = as_type<bfloat>(ushort(pr));
                    ma.thread_elements()[1] = as_type<bfloat>(ushort(pr >> 16));
                    simdgroup_multiply_accumulate(acc[c], ma, mb, acc[c]);
                }
            }
            xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
            xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
            xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
            #pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float c_off = bv[c] - 128.0f * sv[c];
                out_m[0][c] += sv[c] * float2(acc[c].thread_elements()[0], acc[c].thread_elements()[1]) + c_off * xsum;
                wd0[c] = n_wd0[c]; wd1[c] = n_wd1[c]; sv[c] = n_sv[c]; bv[c] = n_bv[c];
            }
        }
    } else {
        for (int g = g_begin; g < g_end; g += g_step) {
            simdgroup_matrix<float, 8, 8> acc[NT][NC];
            float2 xsum[NT];
            #pragma unroll
            for (int m = 0; m < NT; ++m) {
                xsum[m] = float2(0.0f);
                #pragma unroll
                for (int c = 0; c < NC; ++c) acc[m][c] = simdgroup_matrix<float, 8, 8>(0.0f);
            }
            for (int qd = 0; qd < 2; ++qd) {
                const int kq = g * 64 + qd * 32;
                uint wd[NC];
                #pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const long rc = CLAMP_N ? min(r0_row + (long)c * 8, long(N - 1u)) : (r0_row + (long)c * 8);
                    wd[c] = ((const device uint*)(w + rc * row_bytes + (long)g * 32 + qd * 16))[fn_ >> 1u];
                }
                #pragma unroll
                for (int m = 0; m < NT; ++m) {
                    const uint r0 = min(m_base + (uint)m * 8u + fn_, M - 1u);
                    const uint r1 = min(m_base + (uint)m * 8u + fn_ + 1u, M - 1u);
                    const bfloat4 va = dmlx_load_bf4(x_base + (size_t)r0 * K + kq);
                    const bfloat4 vb = dmlx_load_bf4(x_base + (size_t)r1 * K + kq);
                    xsum[m] += float2(float(va[0]) + float(va[1]) + float(va[2]) + float(va[3]),
                                      float(vb[0]) + float(vb[1]) + float(vb[2]) + float(vb[3]));
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        simdgroup_matrix<bfloat, 8, 8> mb;
                        mb.thread_elements()[0] = va[j];
                        mb.thread_elements()[1] = vb[j];
                        #pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            simdgroup_matrix<bfloat, 8, 8> ma;
                            const uint pr = ((wd[c] >> (j * 4)) & 0x000F000Fu) | 0x43004300u;
                            ma.thread_elements()[0] = as_type<bfloat>(ushort(pr));
                            ma.thread_elements()[1] = as_type<bfloat>(ushort(pr >> 16));
                            simdgroup_multiply_accumulate(acc[m][c], ma, mb, acc[m][c]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < NT; ++m) {
                xsum[m] += float2(simd_shuffle_xor(xsum[m].x, 2), simd_shuffle_xor(xsum[m].y, 2));
                xsum[m] += float2(simd_shuffle_xor(xsum[m].x, 4), simd_shuffle_xor(xsum[m].y, 4));
                xsum[m] += float2(simd_shuffle_xor(xsum[m].x, 16), simd_shuffle_xor(xsum[m].y, 16));
            }
            #pragma unroll
            for (int c = 0; c < NC; ++c) {
                const long rc = CLAMP_N ? min(r0_row + (long)c * 8, long(N - 1u)) : (r0_row + (long)c * 8);
                const float s = float(sc[rc * groups + g]);
                const float b = float(bs[rc * groups + g]);
                const float c_off = b - 128.0f * s;
                #pragma unroll
                for (int m = 0; m < NT; ++m) {
                    out_m[m][c] += s * float2(acc[m][c].thread_elements()[0], acc[m][c].thread_elements()[1]) + c_off * xsum[m];
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < NT; ++m) {
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            part[(((uint)m * (uint)NC + (uint)c) * (uint)NSG + sg) * 32u + lane] = out_m[m][c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const long n0 = nbase + (long)fm;
        #pragma unroll
        for (int m = 0; m < NT; ++m) {
            const uint r0 = m_base + (uint)m * 8u + fn_;
            const uint r1 = r0 + 1u;
            #pragma unroll
            for (int c = 0; c < NC; ++c) {
                const long nc = n0 + (long)c * 8;
                if (CLAMP_N && nc >= (long)N) continue;
                const uint ba = ((uint)m * (uint)NC + (uint)c) * ((uint)NSG * 32u) + lane;
                float2 t = float2(0.0f);
                #pragma unroll
                for (uint s = 0u; s < (uint)NSG; ++s) t += part[ba + s * 32u];
                if (r0 < M) out[(size_t)r0 * N + (size_t)nc] = OutT(t.x);
                if (r1 < M) out[(size_t)r1 * N + (size_t)nc] = OutT(t.y);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Orthogonal Walsh-Hadamard Transform + INT8 KV Cache Compression Primitives
// Shared across all Native Metal FullAttn engines (head_dim = 128 and 256).
// Because H is symmetric orthogonal (H^T H = I), <H q, H k> = <q, k> and
// sum_t p_t (H v_t) = H (sum_t p_t v_t), requiring only one inverse WHT per
// attention output head while cutting KV memory and bandwidth by ~49.2%.
// ---------------------------------------------------------------------------
static inline void dmlx_wht128_tg(threadgroup float* buf, uint tid) {
    float v = buf[tid];
    #pragma unroll
    for (uint stride = 1u; stride <= 16u; stride <<= 1u) {
        const float b = simd_shuffle_xor(v, ushort(stride));
        v = ((tid & stride) == 0u) ? (v + b) : (b - v);
    }
    buf[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const float b = buf[tid ^ 32u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = ((tid & 32u) == 0u) ? (v + b) : (b - v);
        buf[tid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    {
        const float b = buf[tid ^ 64u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = ((tid & 64u) == 0u) ? (v + b) : (b - v);
        buf[tid] = v * 0.08838834764831845f; // 1 / sqrt(128)
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline void dmlx_wht256_tg(threadgroup float* buf, uint tid) {
    float v = buf[tid];
    #pragma unroll
    for (uint stride = 1u; stride <= 16u; stride <<= 1u) {
        const float b = simd_shuffle_xor(v, ushort(stride));
        v = ((tid & stride) == 0u) ? (v + b) : (b - v);
    }
    buf[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint stride = 32u; stride <= 64u; stride <<= 1u) {
        const float b = buf[tid ^ stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = ((tid & stride) == 0u) ? (v + b) : (b - v);
        buf[tid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    {
        const float b = buf[tid ^ 128u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = ((tid & 128u) == 0u) ? (v + b) : (b - v);
        buf[tid] = v * 0.0625f; // 1 / sqrt(256)
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline float dmlx_tg_absmax128(float v, threadgroup float* red, uint tid) {
    const float m = simd_max(abs(v));
    if ((tid & 31u) == 0u) red[tid >> 5u] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return max(max(red[0], red[1]), max(red[2], red[3]));
}

static inline float dmlx_tg_absmax256(float v, threadgroup float* red, uint tid) {
    const float m = simd_max(abs(v));
    if ((tid & 31u) == 0u) red[tid >> 5u] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float m0 = max(max(red[0], red[1]), max(red[2], red[3]));
    const float m1 = max(max(red[4], red[5]), max(red[6], red[7]));
    return max(m0, m1);
}

// 512-point normalized FWHT (1/sqrt(512)) executed by 256 threads (2 elements/thread).
static inline void dmlx_wht512_tg(threadgroup float* buf, uint tid) {
    // Pass 0..7 on lower half [0..256) and upper half [256..512) sequentially via 256 threads,
    // then butterfly stride=256 and scale by 1/sqrt(512) = 0.04419417382415922f.
    #pragma unroll
    for (uint half_i = 0u; half_i < 2u; ++half_i) {
        const uint base = half_i * 256u;
        float v = buf[base + tid];
        #pragma unroll
        for (uint stride = 1u; stride <= 16u; stride <<= 1u) {
            const float b = simd_shuffle_xor(v, ushort(stride));
            v = ((tid & stride) == 0u) ? (v + b) : (b - v);
        }
        buf[base + tid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint stride = 32u; stride <= 128u; stride <<= 1u) {
            const float b = buf[base + (tid ^ stride)];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            v = ((tid & stride) == 0u) ? (v + b) : (b - v);
            buf[base + tid] = v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const float lo = buf[tid];
    const float hi = buf[256u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    buf[tid] = (lo + hi) * 0.04419417382415922f;
    buf[256u + tid] = (lo - hi) * 0.04419417382415922f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline float dmlx_tg_absmax512(float v0, float v1, threadgroup float* red, uint tid) {
    return dmlx_tg_absmax256(max(abs(v0), abs(v1)), red, tid);
}

struct DmlxKvChunkPtr {
    device uchar* data;
};

// Convert BF16 KV [start_pos .. start_pos + grid.y) -> Hadamard+INT8 KV slabs.
// Supports both contiguous (prefix_len == 0) and two-segment (prefix + active) layouts.
// Grid: (num_kv_heads, n_tokens, 1), TG: (HD, 1, 1).
template <uint HD>
kernel void dmlx_kv_bf16_to_hadamard_q8_tpl(
    const device bfloat* k_bf16 [[buffer(0)]],
    const device bfloat* v_bf16 [[buffer(1)]],
    const device bfloat* pk_bf16 [[buffer(2)]],
    const device bfloat* pv_bf16 [[buffer(3)]],
    device char* k_q8 [[buffer(4)]],
    device half* k_sc [[buffer(5)]],
    device char* v_q8 [[buffer(6)]],
    device half* v_sc [[buffer(7)]],
    constant uint* params [[buffer(8)]], // [bf16_cap, q8_cap, prefix_len, prefix_cap, start_pos]
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint kh = tgid.x;
    const uint bf16_cap = params[0];
    const uint q8_cap = params[1];
    const uint prefix_len = params[2];
    const uint prefix_cap = params[3];
    const uint t = params[4] + tgid.y;

    const bool in_prefix = (t < prefix_len);
    const uint src_t = in_prefix ? t : (t - prefix_len);
    const uint src_cap = in_prefix ? prefix_cap : bf16_cap;
    const size_t src_off = ((size_t)kh * (size_t)src_cap + (size_t)src_t) * HD + (size_t)tid;
    const size_t dst_off = ((size_t)kh * (size_t)q8_cap + (size_t)t) * HD + (size_t)tid;
    const size_t sc_off  = (size_t)kh * (size_t)q8_cap + (size_t)t;

    threadgroup float buf[HD];
    threadgroup float red[HD >> 5u];

    buf[tid] = float(in_prefix ? pk_bf16[src_off] : k_bf16[src_off]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (HD == 128u) dmlx_wht128_tg(buf, tid); else dmlx_wht256_tg(buf, tid);
    const float k_max = (HD == 128u) ? dmlx_tg_absmax128(buf[tid], red, tid) : dmlx_tg_absmax256(buf[tid], red, tid);
    const float k_scale = max(k_max / 127.0f, 1e-6f);
    k_q8[dst_off] = char(clamp(rint(buf[tid] / k_scale), -127.0f, 127.0f));
    if (tid == 0u) k_sc[sc_off] = half(k_scale);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    buf[tid] = float(in_prefix ? pv_bf16[src_off] : v_bf16[src_off]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (HD == 128u) dmlx_wht128_tg(buf, tid); else dmlx_wht256_tg(buf, tid);
    const float v_max = (HD == 128u) ? dmlx_tg_absmax128(buf[tid], red, tid) : dmlx_tg_absmax256(buf[tid], red, tid);
    const float v_scale = max(v_max / 127.0f, 1e-6f);
    v_q8[dst_off] = char(clamp(rint(buf[tid] / v_scale), -127.0f, 127.0f));
    if (tid == 0u) v_sc[sc_off] = half(v_scale);
}

template [[host_name("dmlx_kv_bf16_to_hadamard_q8_128")]]
kernel void dmlx_kv_bf16_to_hadamard_q8_tpl<128u>(
    const device bfloat*, const device bfloat*, const device bfloat*, const device bfloat*,
    device char*, device half*, device char*, device half*, constant uint*, uint3, uint3);

template [[host_name("dmlx_kv_bf16_to_hadamard_q8_256")]]
kernel void dmlx_kv_bf16_to_hadamard_q8_tpl<256u>(
    const device bfloat*, const device bfloat*, const device bfloat*, const device bfloat*,
    device char*, device half*, device char*, device half*, constant uint*, uint3, uint3);

// Race-free in-place tree-commit compaction for INT8 KV slabs (keep_idx[i] >= i).
// Grid: (num_kv_heads, 1, 1), TG: (HD, 1, 1).
template <uint HD>
kernel void dmlx_kv_q8_compact_tpl(
    device char* k_q8 [[buffer(0)]],
    device half* k_sc [[buffer(1)]],
    device char* v_q8 [[buffer(2)]],
    device half* v_sc [[buffer(3)]],
    const device int* keep_idx [[buffer(4)]],
    constant uint* params [[buffer(5)]], // [old_kv_len, q8_cap, n_keep]
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint kh = tgid.x;
    const uint old_len = params[0];
    const uint q8_cap = params[1];
    const uint n_keep = params[2];
    const size_t head_base = (size_t)kh * (size_t)q8_cap;
    for (uint i = 0u; i < n_keep; ++i) {
        const uint src = old_len + (uint)keep_idx[i];
        const uint dst = old_len + i;
        if (src != dst) {
            k_q8[(head_base + dst) * HD + tid] = k_q8[(head_base + src) * HD + tid];
            v_q8[(head_base + dst) * HD + tid] = v_q8[(head_base + src) * HD + tid];
            if (tid == 0u) {
                k_sc[head_base + dst] = k_sc[head_base + src];
                v_sc[head_base + dst] = v_sc[head_base + src];
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

template [[host_name("dmlx_kv_q8_compact_128")]]
kernel void dmlx_kv_q8_compact_tpl<128u>(
    device char*, device half*, device char*, device half*, const device int*, constant uint*, uint3, uint3);

template [[host_name("dmlx_kv_q8_compact_256")]]
kernel void dmlx_kv_q8_compact_tpl<256u>(
    device char*, device half*, device char*, device half*, const device int*, constant uint*, uint3, uint3);

struct DmlxSdpaQ8Tg {
    float m_sg[8];
    float l_sg[8];
    float4 a0_sg[8][32];
    float4 a1_sg[8][32];
    float out_buf[256];
};

// Shared Hadamard+INT8 HD=256 tree-verify SDPA + single inverse WHT + sigmoid output gate.
template <bool USE_BITMASK, typename OutT>
inline void dmlx_sdpa_verify_q8_hd256_impl(
    const device bfloat* q_vec,
    const device char* k_q8,
    const device half* k_sc,
    const device char* v_q8,
    const device half* v_sc,
    const device bfloat* gate_ptr,
    const device uchar* mask_in,
    ulong anc_mask,
    device OutT* out_vec,
    threadgroup DmlxSdpaQ8Tg& tg,
    uint hk, uint pfx_end, uint total_kv, uint mask_base, uint l, uint L,
    uint q8_cap, float scale, uint tid
) {
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const device bfloat4* q4 = (const device bfloat4*)q_vec;
    const float4 q0 = float4(q4[lane * 2u + 0u]) * scale;
    const float4 q1 = float4(q4[lane * 2u + 1u]) * scale;

    const device char4* k_head = (const device char4*)(k_q8 + (size_t)hk * (size_t)q8_cap * 256u);
    const device char4* v_head = (const device char4*)(v_q8 + (size_t)hk * (size_t)q8_cap * 256u);
    const device half* k_sc_h = k_sc + (size_t)hk * (size_t)q8_cap;
    const device half* v_sc_h = v_sc + (size_t)hk * (size_t)q8_cap;

    float m = -1e38f;
    float lsum = 0.0f;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);

    for (uint t = sg; t < pfx_end; t += 8u) {
        const size_t off = (size_t)t * 64u + lane * 2u;
        const float ks = float(k_sc_h[t]);
        const float vs = float(v_sc_h[t]);
        const float dp = dot(q0, float4(k_head[off])) + dot(q1, float4(k_head[off + 1u]));
        const float score = simd_sum(dp) * ks;
        const float m_new = max(m, score);
        const float alpha = exp(m - m_new);
        const float p = exp(score - m_new);
        lsum = lsum * alpha + p;
        const float pv = p * vs;
        acc0 = acc0 * alpha + pv * float4(v_head[off]);
        acc1 = acc1 * alpha + pv * float4(v_head[off + 1u]);
        m = m_new;
    }
    for (uint t = pfx_end + sg; t < total_kv; t += 8u) {
        if (USE_BITMASK) {
            if (((anc_mask >> (t - mask_base)) & 1ul) == 0ul) continue;
        } else {
            if (mask_in[l * L + (t - mask_base)] == 0u) continue;
        }
        const size_t off = (size_t)t * 64u + lane * 2u;
        const float ks = float(k_sc_h[t]);
        const float vs = float(v_sc_h[t]);
        const float dp = dot(q0, float4(k_head[off])) + dot(q1, float4(k_head[off + 1u]));
        const float score = simd_sum(dp) * ks;
        const float m_new = max(m, score);
        const float alpha = exp(m - m_new);
        const float p = exp(score - m_new);
        lsum = lsum * alpha + p;
        const float pv = p * vs;
        acc0 = acc0 * alpha + pv * float4(v_head[off]);
        acc1 = acc1 * alpha + pv * float4(v_head[off + 1u]);
        m = m_new;
    }

    if (lane == 0u) { tg.m_sg[sg] = m; tg.l_sg[sg] = lsum; }
    tg.a0_sg[sg][lane] = acc0;
    tg.a1_sg[sg][lane] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float gm = max(max(max(tg.m_sg[0], tg.m_sg[1]), max(tg.m_sg[2], tg.m_sg[3])),
                             max(max(tg.m_sg[4], tg.m_sg[5]), max(tg.m_sg[6], tg.m_sg[7])));
        float gl = 0.0f;
        float4 g0 = float4(0.0f), g1 = float4(0.0f);
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            const float w = (tg.l_sg[k] > 0.0f) ? exp(tg.m_sg[k] - gm) : 0.0f;
            gl += tg.l_sg[k] * w;
            g0 += tg.a0_sg[k][lane] * w;
            g1 += tg.a1_sg[k][lane] * w;
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        g0 *= inv_l; g1 *= inv_l;
        const uint b = lane * 8u;
        tg.out_buf[b + 0u] = g0.x; tg.out_buf[b + 1u] = g0.y; tg.out_buf[b + 2u] = g0.z; tg.out_buf[b + 3u] = g0.w;
        tg.out_buf[b + 4u] = g1.x; tg.out_buf[b + 5u] = g1.y; tg.out_buf[b + 6u] = g1.z; tg.out_buf[b + 7u] = g1.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    dmlx_wht256_tg(tg.out_buf, tid);
    const float av = float(bfloat(tg.out_buf[tid]));
    const float gv = float(gate_ptr[tid]);
    const float gs = USE_BITMASK ? float(bfloat(1.0f / (1.0f + exp(-gv)))) : (1.0f / (1.0f + exp(-gv)));
    out_vec[tid] = OutT(bfloat(av * gs));
}
