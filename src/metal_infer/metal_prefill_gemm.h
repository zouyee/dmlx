// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

#ifndef DMLX_METAL_PREFILL_GEMM_H
#define DMLX_METAL_PREFILL_GEMM_H

#include <stddef.h>
#include <stdint.h>
#include "metal_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DmlxPrefillGemm DmlxPrefillGemm;

typedef struct {
    uint32_t expert_id;
    uint32_t row_start;
    uint32_t row_count;
    uint32_t _pad;
} DmlxExpertTile;

DmlxPrefillGemm *dmlx_prefill_gemm_create(DmlxMetalRuntime *rt);
DmlxPrefillGemm *dmlx_prefill_gemm_create_with_device(void *mtl_dev, void *mtl_queue);
void dmlx_prefill_gemm_destroy(DmlxPrefillGemm *g);

// Encode into an existing MTLComputeCommandEncoder with full sub-matrix control:
// supports all M >= 1 (M=1..8 DS BM8 BN32, M=9..16 DS BM16 BN32, M=17..32 MPP BM32,
// M>=33 MPP BM48 or SG2 48x32/64x32), both BF16 (`input_is_f16=0`) and FP16 (`input_is_f16=1`)
// inputs, BF16 or FP32 outputs, explicit `y_stride` (0 => N), `w_row_off`, and `y_col_off`.
int dmlx_prefill_gemm_encode_q4_g64_ex(
    DmlxPrefillGemm *g,
    void *mtl_compute_enc,
    void *x_buf, size_t x_off,
    void *w_buf, size_t w_off,
    void *s_buf, size_t s_off,
    void *b_buf, size_t b_off,
    void *y_buf, size_t y_off,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t y_stride,
    uint32_t w_row_off,
    uint32_t y_col_off,
    int32_t input_is_f16,
    int32_t out_is_f32
);

// Same as `dmlx_prefill_gemm_encode_q4_g64_ex` with explicit weight K-row stride
// (`w_k_stride == 0` defaults to `K`), enabling zero-copy column-slice projections
// (e.g., hybrid ANE+GPU FFN `down_proj` over channels `[ane_inter..full_inter)`).
int dmlx_prefill_gemm_encode_q4_g64_kstrided(
    DmlxPrefillGemm *g,
    void *mtl_compute_enc,
    void *x_buf, size_t x_off,
    void *w_buf, size_t w_off,
    void *s_buf, size_t s_off,
    void *b_buf, size_t b_off,
    void *y_buf, size_t y_off,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t w_k_stride,
    uint32_t y_stride,
    uint32_t w_row_off,
    uint32_t y_col_off,
    int32_t input_is_f16,
    int32_t out_is_f32
);

// Fused Q4_G64 SwiGLU (silu(X @ Wg^T) * (X @ Wu^T)) for M=1..16, K % 128 == 0.
// Supports both BF16 (`input_is_f16=0`) and FP16 (`input_is_f16=1`) activations and outputs.
// Returns 0 if encoded, non-zero if unsupported (caller falls back).
int dmlx_prefill_gemm_encode_swiglu_q4_g64(
    DmlxPrefillGemm *g,
    void *mtl_compute_enc,
    void *x_buf, size_t x_off,
    void *gw_buf, size_t gw_off,
    void *gs_buf, size_t gs_off,
    void *gb_buf, size_t gb_off,
    void *uw_buf, size_t uw_off,
    void *us_buf, size_t us_off,
    void *ub_buf, size_t ub_off,
    void *y_buf, size_t y_off,
    uint32_t M, uint32_t N, uint32_t K,
    int32_t input_is_f16,
    int32_t out_is_f16
);

// Fused Q4_G64 GeGLU (gelu_tanh(X @ Wg^T) * (X @ Wu^T)) for M=1..16, K % 128 == 0.
// Supports both BF16 (`input_is_f16=0`) and FP16 (`input_is_f16=1`) activations and outputs.
// Returns 0 if encoded, non-zero if unsupported (caller falls back).
int dmlx_prefill_gemm_encode_geglu_q4_g64(
    DmlxPrefillGemm *g,
    void *mtl_compute_enc,
    void *x_buf, size_t x_off,
    void *gw_buf, size_t gw_off,
    void *gs_buf, size_t gs_off,
    void *gb_buf, size_t gb_off,
    void *uw_buf, size_t uw_off,
    void *us_buf, size_t us_off,
    void *ub_buf, size_t ub_off,
    void *y_buf, size_t y_off,
    uint32_t M, uint32_t N, uint32_t K,
    int32_t input_is_f16,
    int32_t out_is_f16
);

// Returns 1 when Metal 4 MPP staged Q4_G64 kernels (BM8..BM64) are compiled and enabled.
int dmlx_prefill_gemm_has_mpp_q4(const DmlxPrefillGemm *g);

// Encode into an existing MTLComputeCommandEncoder (for zero-overhead single-CB fusion).
int dmlx_prefill_gemm_encode_q4_g64(
    DmlxPrefillGemm *g,
    void *mtl_compute_enc,
    void *x_buf, size_t x_off,
    void *w_buf, size_t w_off,
    void *s_buf, size_t s_off,
    void *b_buf, size_t b_off,
    void *y_buf, size_t y_off,
    uint32_t M, uint32_t N, uint32_t K,
    int32_t out_is_f32
);

// Same as `dmlx_prefill_gemm_encode_q4_g64` but reads FP16 (`half`) activations X.
int dmlx_prefill_gemm_encode_q4_g64_f16(
    DmlxPrefillGemm *g,
    void *mtl_compute_enc,
    void *x_buf, size_t x_off,
    void *w_buf, size_t w_off,
    void *s_buf, size_t s_off,
    void *b_buf, size_t b_off,
    void *y_buf, size_t y_off,
    uint32_t M, uint32_t N, uint32_t K,
    int32_t out_is_f32
);

// Fused Hyper-Connection up_proj + sigmoid * normed + 4-stream mix via SG1 MPP.
// Returns 0 if encoded, non-zero if MPP PSO is unavailable (caller falls back).
int dmlx_prefill_gemm_encode_hc_up_mix_q4_g64(
    DmlxPrefillGemm *g,
    void *mtl_compute_enc,
    void *x_buf, size_t x_off,
    void *w_buf, size_t w_off,
    void *s_buf, size_t s_off,
    void *b_buf, size_t b_off,
    void *normed_buf, size_t normed_off,
    void *y_buf, size_t y_off,
    uint32_t M, uint32_t N, uint32_t K
);

int dmlx_prefill_gemm_encode_bf16(
    DmlxPrefillGemm *g,
    void *mtl_compute_enc,
    void *x_buf, size_t x_off,
    void *w_buf, size_t w_off,
    void *y_buf, size_t y_off,
    uint32_t M, uint32_t N, uint32_t K,
    int32_t out_is_f32
);

int dmlx_prefill_gemm_encode_gather_q4_g64(
    DmlxPrefillGemm *g,
    void *mtl_compute_enc,
    void *x_buf, size_t x_off,
    void *w_buf, size_t w_off,
    void *s_buf, size_t s_off,
    void *b_buf, size_t b_off,
    void *tiles_buf, size_t tiles_off,
    void *src_rows_buf, size_t src_rows_off,
    void *dst_rows_buf, size_t dst_rows_off,
    void *y_buf, size_t y_off,
    uint32_t num_tiles, uint32_t N, uint32_t K,
    int32_t out_is_f32
);

// Encode into an existing MTLComputeCommandEncoder with explicit output row stride
// (enables concurrent Metal GPU + CPU SME column-split into a shared Y[M, y_stride] buffer).
int dmlx_prefill_gemm_encode_q4_g64_strided(
    DmlxPrefillGemm *g,
    void *mtl_compute_enc,
    void *x_buf, size_t x_off,
    void *w_buf, size_t w_off,
    void *s_buf, size_t s_off,
    void *b_buf, size_t b_off,
    void *y_buf, size_t y_off,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t y_stride,
    int32_t out_is_f32
);

// Concurrent Metal GPU + CPU Accelerate (SME/AMX) column-split Q4_G64 BF16 prefill GEMM.
// Splits N along a 64-col boundary: Metal computes [0, N_gpu) asynchronously while
// CPU SME computes [N_gpu, N) directly into Y[M, N] in unified memory.
int dmlx_prefill_gemm_run_q4_g64_hybrid(
    DmlxPrefillGemm *g,
    const DmlxBuf *x,
    const DmlxBuf *w,
    const DmlxBuf *s,
    const DmlxBuf *b,
    const DmlxBuf *y,
    uint32_t M, uint32_t N, uint32_t K,
    float cpu_ratio
);

int dmlx_prefill_gemm_run_q4_g64_ex(
    DmlxPrefillGemm *g,
    const DmlxBuf *x,
    const DmlxBuf *w,
    const DmlxBuf *s,
    const DmlxBuf *b,
    const DmlxBuf *y,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t y_stride,
    uint32_t w_row_off,
    uint32_t y_col_off,
    int32_t input_is_f16,
    int32_t out_is_f32
);

// Standalone synchronous helpers (for unit tests & benchmarks).
int dmlx_prefill_gemm_run_q4_g64(
    DmlxPrefillGemm *g,
    const DmlxBuf *x,
    const DmlxBuf *w,
    const DmlxBuf *s,
    const DmlxBuf *b,
    const DmlxBuf *y,
    uint32_t M, uint32_t N, uint32_t K,
    int32_t out_is_f32
);

int dmlx_prefill_gemm_run_bf16(
    DmlxPrefillGemm *g,
    const DmlxBuf *x,
    const DmlxBuf *w,
    const DmlxBuf *y,
    uint32_t M, uint32_t N, uint32_t K,
    int32_t out_is_f32
);

// Encode Q4 GEMM with configurable group_size in {32, 64, 128} (for Q4_GS32/64/128 weights).
int dmlx_prefill_gemm_encode_q4_gs_ex(
    DmlxPrefillGemm *g,
    void *mtl_compute_enc,
    void *x_buf, size_t x_off,
    void *w_buf, size_t w_off,
    void *s_buf, size_t s_off,
    void *b_buf, size_t b_off,
    void *y_buf, size_t y_off,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t group_size,
    uint32_t y_stride,
    uint32_t w_row_off,
    uint32_t y_col_off,
    int32_t input_is_f16,
    int32_t out_is_f32
);

// Grouped MoE Q4_G64 GEMM with fused Gate+Up SwiGLU (`act_kind=0`) or GeGLU (`act_kind=1`) epilogue
// using Metal 4 MPP double-buffered BK=64 staging.
int dmlx_prefill_gemm_encode_gather_gated_q4_g64(
    DmlxPrefillGemm *g,
    void *mtl_compute_enc,
    void *x_buf, size_t x_off,
    void *gw_buf, size_t gw_off,
    void *gs_buf, size_t gs_off,
    void *gb_buf, size_t gb_off,
    void *uw_buf, size_t uw_off,
    void *us_buf, size_t us_off,
    void *ub_buf, size_t ub_off,
    void *tiles_buf, size_t tiles_off,
    void *src_rows_buf, size_t src_rows_off,
    void *dst_rows_buf, size_t dst_rows_off,
    void *y_buf, size_t y_off,
    uint32_t num_tiles, uint32_t N, uint32_t K,
    uint32_t act_kind,
    int32_t out_is_f16,
    int32_t is_stacked_gu
);

int dmlx_prefill_gemm_run_gather_q4_g64(
    DmlxPrefillGemm *g,
    const DmlxBuf *x,
    const DmlxBuf *w,
    const DmlxBuf *s,
    const DmlxBuf *b,
    const DmlxBuf *tiles,
    const DmlxBuf *src_rows,
    const DmlxBuf *dst_rows,
    const DmlxBuf *y,
    uint32_t num_tiles, uint32_t N, uint32_t K,
    int32_t out_is_f32
);

#ifdef __cplusplus
}
#endif

#endif // DMLX_METAL_PREFILL_GEMM_H
