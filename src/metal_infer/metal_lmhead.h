// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

#ifndef DMLX_METAL_LMHEAD_H
#define DMLX_METAL_LMHEAD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef DMLX_ROW_SAMPLE_PARAMS_DEFINED
#define DMLX_ROW_SAMPLE_PARAMS_DEFINED
// Per-row heterogeneous GPU sampling descriptor (32 B, shared across C / Zig / MSL).
typedef struct {
    float    temperature;    // <= 0.0f -> greedy argmax for this row
    float    top_p;          // (0, 1]; <= 0 or >= 1 treated as 1.0f
    uint32_t top_k;          // 1..32 (0 -> 32)
    uint32_t reject_active;  // 0 = keyed Gumbel-Max, 1 = DmlxRejectRow rejection sampling
    uint64_t seed;           // per-row RNG seed
    uint64_t key_pos;        // per-row position key
} DmlxRowSampleParams;
#endif

typedef struct DmlxLmHead DmlxLmHead;

// Creates a shared Q4_G64 fused LM-head helper (argmax M=1..16 + fused softcap/Top-K sampling)
// on an existing MTLDevice.
DmlxLmHead *dmlx_lmhead_create_with_device(void *mtl_device);
void dmlx_lmhead_destroy(DmlxLmHead *lmh);

// Encodes fused Q4_G64 LM-head + per-TG top-1 argmax + final row reduction onto `mtl_compute_encoder`.
// Eliminates full [L, V] logit write+read traffic on greedy decode / speculative verify.
// Uses single-weight-read M=16 tiling for L > 8 (halving LM-head DRAM reads on W=16 / B>=2).
// Supports arbitrary L >= 1, K divisible by 128, and arbitrary V >= 1 (including non-multiples of 32).
// - `input_is_bf16`: 0 = half[L, K], 1 = bfloat16_t[L, K]
// - `round_bf16_cmp`: 1 = compare float(bfloat16_t(val)) for exact BF16 logit parity; 0 = raw float32
// - `is_concurrent_enc`: 1 = insert MTLBarrierScopeBuffers between stage 1 and stage 2
// Returns 0 on success, non-zero on invalid args or allocation failure.
int dmlx_lmhead_encode_argmax_q4_g64(
    DmlxLmHead *lmh,
    void *mtl_compute_encoder,
    int32_t is_concurrent_enc,
    void *x_buf,
    size_t x_off,
    int32_t input_is_bf16,
    int32_t round_bf16_cmp,
    void *w_buf,
    size_t w_off,
    void *s_buf,
    size_t s_off,
    void *b_buf,
    size_t b_off,
    void *out_argmax_buf,
    size_t out_argmax_off,
    int32_t L,
    int32_t K,
    int32_t V
);

// Encodes fused Q4_G64 LM-head + optional logit softcap + per-shard Top-K + heterogeneous
// per-row GPU sampling (`dmlx_sample_topk_reduce_batch`) onto `mtl_compute_encoder`.
// Eliminates full [L, V] logit write+read traffic on sampled verify & heterogeneous B>=2 batches.
// Supports L in 1..16, K divisible by 128, arbitrary V >= 1, and mixed greedy/sampled/reject rows.
// - `final_logit_softcap`: <= 0.0f disables softcap; > 0.0f applies `s * tanh(v / s)` in-register
// - `row_params`: array of L `DmlxRowSampleParams` (copied inline via setBytes)
// - `reject_rows`: optional array of L `DmlxRejectRow` (NULL when no row sets `reject_active`)
// Returns 0 on success, non-zero on invalid args or allocation failure.
int dmlx_lmhead_encode_sample_q4_g64(
    DmlxLmHead *lmh,
    void *mtl_compute_encoder,
    int32_t is_concurrent_enc,
    void *x_buf,
    size_t x_off,
    int32_t input_is_bf16,
    int32_t round_bf16_cmp,
    float final_logit_softcap,
    void *w_buf,
    size_t w_off,
    void *s_buf,
    size_t s_off,
    void *b_buf,
    size_t b_off,
    const DmlxRowSampleParams *row_params,
    const void *reject_rows,
    void *out_tokens_buf,
    size_t out_tokens_off,
    int32_t L,
    int32_t K,
    int32_t V
);

// Synchronous test/utility entrypoint executing fused Q4_G64 LM-head argmax on host-accessible buffers.
int dmlx_lmhead_run_argmax_q4_g64_sync(
    DmlxLmHead *lmh,
    void *mtl_queue,
    const void *x_ptr,
    int32_t input_is_bf16,
    int32_t round_bf16_cmp,
    const void *w_ptr,
    const void *s_ptr,
    const void *b_ptr,
    int32_t *out_argmax,
    int32_t L,
    int32_t K,
    int32_t V
);

// Synchronous test/utility entrypoint executing fused Q4_G64 LM-head heterogeneous sampling.
int dmlx_lmhead_run_sample_q4_g64_sync(
    DmlxLmHead *lmh,
    void *mtl_queue,
    const void *x_ptr,
    int32_t input_is_bf16,
    int32_t round_bf16_cmp,
    float final_logit_softcap,
    const void *w_ptr,
    const void *s_ptr,
    const void *b_ptr,
    const DmlxRowSampleParams *row_params,
    const void *reject_rows,
    int32_t *out_tokens,
    int32_t L,
    int32_t K,
    int32_t V
);

// Packs Q8_G64 weights `[V, K]` (uint8_t) into byte-aligned 4+4 high/low nibble planes
// (`w_hi[V, K/8]` and `w_lo[V, K/8]`) for lossless bit-plane pruned LM-head argmax.
int dmlx_lmhead_pack_q8_bitplanes(
    const uint8_t *w_q8,
    uint32_t *out_w_hi,
    uint32_t *out_w_lo,
    int32_t V,
    int32_t K
);

// Encodes lossless 2-phase 4+4 bit-plane pruned Q8_G64 LM-head argmax onto `mtl_compute_encoder`.
int dmlx_lmhead_encode_argmax_q8_bitplane(
    DmlxLmHead *lmh,
    void *mtl_compute_encoder,
    int32_t is_concurrent_enc,
    void *x_buf,
    size_t x_off,
    int32_t input_is_bf16,
    int32_t round_bf16_cmp,
    void *w_hi_buf,
    size_t w_hi_off,
    void *w_lo_buf,
    size_t w_lo_off,
    void *s_buf,
    size_t s_off,
    void *b_buf,
    size_t b_off,
    void *out_argmax_buf,
    size_t out_argmax_off,
    int32_t L,
    int32_t K,
    int32_t V
);

// Synchronous test/utility entrypoint executing lossless Q8_G64 4+4 bit-plane pruned argmax.
// Writes optional per-row survivor counts into `out_survivors[0..L)` when non-NULL.
int dmlx_lmhead_run_argmax_q8_bitplane_sync(
    DmlxLmHead *lmh,
    void *mtl_queue,
    const void *x_ptr,
    int32_t input_is_bf16,
    int32_t round_bf16_cmp,
    const uint32_t *w_hi_ptr,
    const uint32_t *w_lo_ptr,
    const void *s_ptr,
    const void *b_ptr,
    int32_t *out_argmax,
    uint32_t *out_survivors,
    int32_t L,
    int32_t K,
    int32_t V
);

#ifdef __cplusplus
}
#endif

#endif // DMLX_METAL_LMHEAD_H
