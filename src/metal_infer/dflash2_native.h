// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

#ifndef DMLX_DFLASH2_NATIVE_H
#define DMLX_DFLASH2_NATIVE_H

#include <stddef.h>
#include <stdint.h>
#include "qwen38_verify.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    Qwen38TensorView base_kernel_bf16; // [2, KS, H] bf16
    Qwen38Q4View kernel_proj;          // [2*KS*G, H] 4-bit (1280 x 5120)
} DFlash2ConvDesc;

typedef struct {
    Qwen38TensorView input_ln_f32;     // [H] f32
    Qwen38TensorView post_attn_ln_f32; // [H] f32
    Qwen38Q4View q_proj;               // [nh*hd, H] (4096 x 5120)
    Qwen38Q4View k_proj;               // [nkv*hd, H] (1024 x 5120)
    Qwen38Q4View v_proj;               // [nkv*hd, H] (1024 x 5120)
    Qwen38Q4View o_proj;               // [H, nh*hd] (5120 x 4096)
    Qwen38TensorView q_norm_f32;       // [hd] f32
    Qwen38TensorView k_norm_f32;       // [hd] f32
    DFlash2ConvDesc attn_conv;
    DFlash2ConvDesc mlp_conv;
    Qwen38Q4View gate_proj;            // [I, H] (17408 x 5120)
    Qwen38Q4View up_proj;              // [I, H] (17408 x 5120)
    Qwen38Q4View down_proj;            // [H, I] (5120 x 17408)
} DFlash2LayerDesc;

typedef struct {
    int32_t code_size;
    int32_t rank;
    Qwen38TensorView codebook;
    Qwen38TensorView read_w[5];
    Qwen38TensorView write_w[5];
    Qwen38TensorView packed_w;
    Qwen38TensorView pg_pv_w;
    Qwen38TensorView gate_bias_f32;
} DSpineBridgeDesc;

typedef struct {
    int32_t num_layers;         // 5
    int32_t hidden_size;        // 5120
    int32_t intermediate_size;  // 17408
    int32_t num_heads;          // 32
    int32_t num_kv_heads;       // 8
    int32_t head_dim;           // 128
    int32_t vocab_size;         // 248320
    int32_t block_size;         // 8
    int32_t conv_kernel_size;   // 2
    int32_t conv_group_size;    // 16
    int32_t selector_rank;      // 256
    int32_t selector_top_k;     // 16
    int32_t vocab_split;        // 148288
    int32_t vocab_trail;        // 248000
    float rope_theta;           // 1e7
    float rms_norm_eps;         // 1e-6
    float final_logit_softcap;  // 0 or >0
    int32_t softcap_after;      // 0 or 1
    int32_t draft_bits;         // 4 (default) or 8 (Qwen4 8-bit drafter)
    int32_t is_dspine;          // 0 = DFlash2, 1 = DSpine

    Qwen38TensorView embed_bf16;       // [vocab, H] bf16 (CPU-gathered, not GPU-wrapped)
    Qwen38TensorView embed_norm_bf16;  // optional [H] bf16 RMSNorm after embed lookup (Inkling2)
    Qwen38Q4View fc;                   // [H, 5*H] (5120 x 25600)
    Qwen38TensorView hidden_norm_f32;  // [H] f32
    Qwen38TensorView norm_f32;         // [H] f32
    Qwen38Q4View lm_head;              // [vocab, H] (248320 x 5120)
    Qwen38Q4View selector_hp;          // [R, H] (256 x 5120)
    const DFlash2LayerDesc *layers;    // [num_layers]
    Qwen38NativeEngine *shared_verify_eng; // optional: reuse device/queue/lm_head MTLBuffers
    DSpineBridgeDesc dspine_bridge;
    void *runtime; // optional DmlxMetalRuntime*: reuse shared MTLDevice + MTLCommandQueue
    float embed_scale; // optional scaling applied to gathered embed_bf16 (0 or 1 = unscaled)
    int32_t embed_tied_q4; // 1 = gather & dequantize embed rows directly from lm_head Q4_G64 (0 MB extra RAM)
} DFlash2ModelDesc;

typedef struct {
    void *k_ptr;      // [nkv, capacity, hd] bf16 (mutable unified memory)
    void *v_ptr;      // [nkv, capacity, hd] bf16 (mutable unified memory)
    size_t nbytes;
} DFlash2RingLayerView;

typedef struct {
    int32_t cand_ids[15 * 64]; // [P * K] remapped token ids (supports block_size <= 16)
    float unary[15 * 64];      // [P * K] f32 (after transformUnary)
    float hp[15 * 256];        // [P * R] f32
    double gpu_ms;
} DFlash2DraftFrontOut;

typedef struct DFlash2NativeEngine DFlash2NativeEngine;

DFlash2NativeEngine *dflash2_native_create(const DFlash2ModelDesc *desc);
void dflash2_native_get_shared_ctx(DFlash2NativeEngine *eng, void **out_dev, void **out_queue);
void dflash2_native_sync(DFlash2NativeEngine *eng);
void dflash2_native_destroy(DFlash2NativeEngine *eng);

// Observe k accepted tap rows from `tap_bf16` ([L_tap, 5*H] bf16) indexed by
// `accepted_path[0..k-1]`, project through fc + hidden_norm, compute per-layer
// K (with k_norm + full NeoX RoPE at fed_start+i) and V, and scatter in-place
// into circular ring slots `(fed_start + i) % ring_slots` in ONE MTLCommandBuffer.
int dflash2_native_observe_decode(
    DFlash2NativeEngine *eng,
    const void *tap_bf16,
    int32_t tap_rows_total,
    const int32_t *accepted_path,
    int32_t k,
    int64_t fed_start,
    int32_t write_start,
    int32_t ring_slots,
    int32_t capacity,
    const DFlash2RingLayerView *rings
);

// Weight-shared single-CB pair observe_decode: packs Slot A (k_a <= 4) and
// Slot B (k_b <= 4) into ONE M=(k_a+k_b)<=8 pass through fc + hidden_norm +
// 5L k_proj/v_proj, then writes each slot's KV ring concurrently with zero sync.
int dflash2_native_observe_decode_pair(
    DFlash2NativeEngine *eng,
    const void *tap_bf16,
    int32_t tap_rows_total,
    const int32_t *accepted_path_a,
    int32_t k_a,
    int64_t fed_start_a,
    int32_t write_start_a,
    int32_t ring_slots_a,
    int32_t capacity_a,
    const DFlash2RingLayerView *rings_a,
    const int32_t *accepted_path_b,
    int32_t k_b,
    int64_t fed_start_b,
    int32_t write_start_b,
    int32_t ring_slots_b,
    int32_t capacity_b,
    const DFlash2RingLayerView *rings_b
);

typedef struct {
    const int32_t *accepted_path;
    int32_t k;
    int64_t fed_start;
    int32_t write_start;
    int32_t ring_slots;
    int32_t capacity;
    const DFlash2RingLayerView *rings;
} DFlash2ObserveSlot;

// Weight-shared single-CB N-slot observe_decode (1 <= batch_size <= 32,
// sum(slots[b].k) <= 64). Runs fc + hidden_norm + 5L k_proj/v_proj + circular
// ring scatter for all slots in ONE async retained Metal CB with zero sync.
int dflash2_native_observe_decode_batch(
    DFlash2NativeEngine *eng,
    const void *tap_bf16,
    int32_t tap_rows_total,
    const DFlash2ObserveSlot *slots,
    int32_t batch_size
);

// Bulk contiguous prefill tap observation: observes rows [start_row, start_row + count)
// directly from `tap_bf16` via zero-copy Metal wrap in ONE async MTLCommandBuffer
// (processed in 64-row concurrent tiles), eliminating per-8-token CPU sync stalls.
int dflash2_native_observe_prefill(
    DFlash2NativeEngine *eng,
    const void *tap_bf16,
    int32_t tap_rows_total,
    int32_t start_row,
    int32_t count,
    int64_t fed_start,
    int32_t write_start,
    int32_t ring_slots,
    int32_t capacity,
    const DFlash2RingLayerView *rings
);

// Run full 5-layer DFlash2 block forward (zero-copy ring SDPA) + final norm +
// lm_head (subset or full) + top-K + selector_hidden_projection in ONE
// MTLCommandBuffer. Returns host-readable cand_ids, unary, and hp for
// selectTreeBestFirstHost.
int dflash2_native_draft_front(
    DFlash2NativeEngine *eng,
    const uint32_t *block_ids, // [block_size] = [anchor, mask x (block_size-1)]
    int32_t q_off,             // ring.fed
    int32_t ctx_len,           // ring.fed (compact) or ring_slots (full window)
    int32_t capacity,
    int32_t vocab_split,       // 0 = full; 98304 or 148288 = active subset rows
    const DFlash2RingLayerView *rings,
    DFlash2DraftFrontOut *out
);

int dflash2_native_draft_front_n(
    DFlash2NativeEngine *eng,
    const uint32_t *block_ids,
    int32_t q_off,
    int32_t ctx_len,
    int32_t capacity,
    int32_t vocab_split,
    int32_t max_nodes,         // 0 = all (block_size-1); 1..(block_size-1) = cap lm_head/topk rows
    const DFlash2RingLayerView *rings,
    DFlash2DraftFrontOut *out
);

// Single-CB fused GPU observe_decode + draft_front_n: executes GPU tap gather,
// fc + hidden_norm + 5L KV ring scatter, memory barrier, GPU embed gather, and
// 5-layer DFlash2 forward + lm_head + top-K + selector_hp in ONE Metal CB.
int dflash2_native_observe_and_draft_n(
    DFlash2NativeEngine *eng,
    const void *tap_bf16,
    int32_t tap_rows_total,
    const int32_t *accepted_path,
    int32_t k,
    int64_t fed_start,
    int32_t write_start,
    int32_t ring_slots,
    const uint32_t *block_ids,
    int32_t q_off,
    int32_t ctx_len,
    int32_t capacity,
    int32_t vocab_split,
    int32_t max_nodes,
    const DFlash2RingLayerView *rings,
    DFlash2DraftFrontOut *out
);

// Weight-shared pair DFlash2 draft front (Slot A + Slot B in ONE Metal CB).
// Reads all 5 DFlash2 layers + lm_head weights ONCE for both full L=8 blocks.
int dflash2_native_draft_front_pair(
    DFlash2NativeEngine *eng,
    const uint32_t *block_ids_a,
    int32_t q_off_a,
    int32_t ctx_len_a,
    int32_t capacity_a,
    const DFlash2RingLayerView *rings_a,
    DFlash2DraftFrontOut *out_a,
    const uint32_t *block_ids_b,
    int32_t q_off_b,
    int32_t ctx_len_b,
    int32_t capacity_b,
    const DFlash2RingLayerView *rings_b,
    DFlash2DraftFrontOut *out_b,
    int32_t vocab_split,
    int32_t max_nodes
);

typedef struct {
    const uint32_t *block_ids;
    int32_t q_off;
    int32_t ctx_len;
    int32_t capacity;
    const DFlash2RingLayerView *rings;
    DFlash2DraftFrontOut *out;
} DFlash2DraftSlot;

// Single-CB N-slot DFlash2 draft front (1 <= batch_size <= 32). Encodes up to
// 8 slots per CB with concurrent M=16 pair tiles sharing L2/SLC layer weights.
int dflash2_native_draft_front_batch(
    DFlash2NativeEngine *eng,
    const DFlash2DraftSlot *slots,
    int32_t batch_size,
    int32_t vocab_split,
    int32_t max_nodes
);

typedef struct {
    int32_t cand_ids[7 * 16];
    float unary[7 * 16];
    float table[6 * 6 * 16];
    double gpu_ms;
} DSpineDraftFrontOut;

int dflash2_native_dspine_draft_front(
    DFlash2NativeEngine *eng,
    const uint32_t *block_ids,
    int32_t q_off,
    int32_t ctx_len,
    int32_t capacity,
    int32_t vocab_split,
    int32_t max_nodes,
    const DFlash2RingLayerView *rings,
    DSpineDraftFrontOut *out
);

// Weight-shared pair DSpine draft front (L_a + L_b <= 8, e.g. 4+4 in pair mode).
// Reads all 5 DSpine layers + lm_head ONCE for both slots in ONE Metal CB.
int dflash2_native_dspine_draft_front_pair(
    DFlash2NativeEngine *eng,
    const uint32_t *block_ids_a,
    int32_t q_off_a,
    int32_t ctx_len_a,
    int32_t capacity_a,
    const DFlash2RingLayerView *rings_a,
    DSpineDraftFrontOut *out_a,
    const uint32_t *block_ids_b,
    int32_t q_off_b,
    int32_t ctx_len_b,
    int32_t capacity_b,
    const DFlash2RingLayerView *rings_b,
    DSpineDraftFrontOut *out_b,
    int32_t vocab_split,
    int32_t max_nodes
);

#ifdef __cplusplus
}
#endif

#endif // DMLX_DFLASH2_NATIVE_H
