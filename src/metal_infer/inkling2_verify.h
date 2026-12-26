// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

#ifndef DMLX_INKLING2_VERIFY_H
#define DMLX_INKLING2_VERIFY_H

#include <stddef.h>
#include <stdint.h>
#include "metal_lmhead.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const void *ptr;
    size_t nbytes;
} Ink2TensorView;

typedef struct {
    Ink2TensorView w;      // packed u32 [N, K/8] (4-bit affine, gs=64)
    Ink2TensorView scales; // bf16 [N, K/64]
    Ink2TensorView biases; // bf16 [N, K/64]
    int32_t k;
    int32_t n;
} Ink2Q4View;

typedef struct {
    Ink2TensorView w;            // packed u32 [E, N, K/8] (NVFP4) or [E, N, K/4] (MXFP8)
    Ink2TensorView scales;       // u8 [E, N, K/16] (NVFP4) or [E, N, K/32] (MXFP8)
    Ink2TensorView global_scale; // f32 [E] (NVFP4 only; NULL for MXFP8)
    int32_t num_experts;
    int32_t k;
    int32_t n;
    int32_t is_mxfp8;            // 0 = NVFP4 (GS=16), 1 = MXFP8 (GS=32)
} Ink2Nvfp4ExpertsView;

typedef struct {
    Ink2TensorView down_proj; // bf16 [G, R, 2*H]
    Ink2TensorView gate_proj; // f32 [G, 2*H, R] (forget[0..H), message[H..2H))
    int32_t num_streams;      // 3 for qkv, 1 for mlp
    int32_t rank;             // 64
} Ink2MsgGateView;

typedef struct {
    int32_t is_local; // 1 = local (window=1024, static sconv), 0 = global (window=0, dynamic sconv)
    int32_t has_attn_query; // 0 on layer 0, 1 otherwise
    int32_t has_msg_gates;  // 1 on core layers [core_start..core_end)

    Ink2TensorView attn_input_query_f32; // [H] (local) or [3, H] (global) f32
    Ink2TensorView mlp_input_query_f32;  // [H] f32

    Ink2TensorView q_ln_f32; // [H] f32 (shared input_layernorm for local)
    Ink2TensorView k_ln_f32; // [H] f32
    Ink2TensorView v_ln_f32; // [H] f32
    Ink2TensorView post_attn_ln_f32; // [H] f32

    Ink2Q4View in_proj; // [N_in, H] affine 4-bit GS=64
    int32_t in_q;       // 3072
    int32_t in_r;       // 384
    int32_t in_gate;    // 3072
    int32_t in_sink;    // 24
    int32_t in_k;       // 1024
    int32_t in_k_dyn;   // 0 (local) or 32 (global)
    int32_t in_v;       // 1024
    int32_t in_v_dyn;   // 0 (local) or 32 (global)

    Ink2Q4View o_proj;  // [H, nh*hd] affine 4-bit GS=64

    Ink2TensorView rel_logits_proj_bf16; // [d_rel, rel_extent] bf16
    Ink2TensorView q_l2_clip_scale_bf16; // [nh*hd] bf16
    Ink2TensorView rel_l2_clip_scale_bf16; // [nh*d_rel] bf16

    // k_sconv / v_sconv: static [nkv*hd, 4] bf16 (local) OR dynamic [4, nkv*hd] f32 (global)
    Ink2TensorView k_sconv_w;
    Ink2TensorView v_sconv_w;

    Ink2TensorView post_attn_conv_w_bf16; // [H, 4] bf16
    Ink2TensorView post_mlp_conv_w_bf16;  // [H, 4] bf16

    Ink2TensorView router_w_f32;    // [E, H] f32
    Ink2TensorView router_bias_f32; // [E] f32

    Ink2Nvfp4ExpertsView gate_up_experts; // [E, 2*I, H] NVFP4
    Ink2Nvfp4ExpertsView down_experts;    // [E, H, I] NVFP4

    Ink2MsgGateView qkv_msg_gates; // valid when has_msg_gates
    Ink2MsgGateView mlp_msg_gate;  // valid when has_msg_gates
} Ink2LayerDesc;

typedef struct {
    int32_t num_physical_layers; // 24
    int32_t num_visits;          // 48
    int32_t core_start;          // 6
    int32_t core_end;            // 18
    int32_t num_passes;          // 3
    int32_t layers_per_block;    // 6
    int32_t hidden_size;         // 2304
    int32_t intermediate_size;   // 1152
    int32_t vocab_size;          // 201024
    int32_t unpadded_vocab_size; // 200058
    int32_t num_heads;           // 24
    int32_t num_kv_heads;        // 8
    int32_t head_dim;            // 128
    int32_t d_rel;               // 16
    int32_t rel_extent;          // 1024
    int32_t sliding_window;      // 1024
    int32_t sconv_k;             // 4
    int32_t num_experts;         // 128
    int32_t top_k;               // 8
    float rms_norm_eps;          // 1e-6
    float qk_l2_clip_threshold;  // 22.627417
    float rel_l2_clip_threshold; // 8.0
    float log_scaling_n_floor;   // 8192.0
    float log_scaling_alpha;     // 0.1
    float route_scale;           // 8.0
    float mlp_gate_softcap;      // 4.0
    float mlp_up_softcap;        // 25.0
    float final_logit_softcap;   // 30.0

    int32_t tap_visits[4]; // {5, 23, 41, 48}
    int32_t num_taps;      // 4

    Ink2TensorView embed_bf16;           // [vocab_size, H] bf16
    Ink2TensorView embed_norm_bf16;      // [H] bf16
    Ink2TensorView final_input_query_f32;// [H] f32
    Ink2TensorView final_norm_bf16;      // [H] bf16
    Ink2TensorView message_input_query_f32; // [12, 4, H] f32
    Ink2Q4View lm_head;                  // [vocab_size, H] affine 4-bit GS=64
    const Ink2LayerDesc *layers;         // [num_physical_layers]
    void *runtime;                       // optional DmlxMetalRuntime*: reuse device/queue
    int32_t unpin_routed_experts;        // non-zero => omit routed MoE experts from MTLResidencySet (low-memory mode)
} Ink2ModelDesc;

typedef struct {
    void *k_slab_ptr;   // [1, 8, cap, 128] bf16 (mutable unified memory)
    void *v_slab_ptr;   // [1, 8, cap, 128] bf16 (mutable unified memory)
    size_t slab_nbytes;
    int32_t cache_start;
    int32_t cache_len;
    int32_t cache_offset;
    int32_t cache_cap;
    void *conv_ptr[4];  // [1, 3, C] bf16 (C=1024 for 0,1; C=2304 for 2,3)
    size_t conv_nbytes[4];
    // Optional read-only shared prefix KV segment [0, prefix_len) for global visits (window == 0).
    // Private tail writes land in k_slab/v_slab at [0, cache_cap).
    const void *prefix_k_ptr; // [1, 8, prefix_cap, 128] bf16 (NULL when prefix_len == 0)
    const void *prefix_v_ptr; // [1, 8, prefix_cap, 128] bf16
    size_t prefix_nbytes;
    int32_t prefix_len;
    int32_t prefix_cap;
    // Optional MLX affine8_g64 global KV layout: k_slab/v_slab hold uchar[NKV, cap, 128]
    // and scales/biases hold bf16[NKV, cap, 2] (head_dim=128, group_size=64).
    int32_t is_affine8;
    void *k_scales_ptr;
    void *k_biases_ptr;
    void *v_scales_ptr;
    void *v_biases_ptr;
    size_t sb_nbytes;
    uint64_t state_epoch;
} Ink2VisitStateView;

typedef struct {
    const uint32_t *token_ids; // [L]
    const int32_t *parents;    // [L], parents[0] == -1
    int32_t L;                 // 1..16
    int32_t compute_argmax;    // 1 = compute greedy argmax[L] inside same CB
    const Ink2VisitStateView *visits; // [48] in logical visit order
    int32_t gpu_commit_cap_out; // >0 with (compute_argmax=1 or sample_temp>0) => fuse GPU accept + conv/KV commit
    float sample_temp;         // >0 => run GPU Top-K + Top-P + Keyed Gumbel-Max inside verify CB into argmax_ids[L]
    int32_t sample_top_k;      // 1..32 (<=0 or >32 clamps to 32)
    float sample_top_p;        // (0, 1]
    uint64_t sample_seed;      // coupled round seed matching DFlash2 draftTreeSampled
    int32_t sample_base_pos;   // anchor position; row r uses sample_base_pos + depth[r]
    const void *reject_rows;   // optional DmlxRejectRow[L] for recursive rejection sampling without replacement
} Ink2VerifyInputs;

typedef struct {
    void *logits_f32;      // [L, unpadded_vocab_size] f32 (host-readable shared MTLBuffer)
    void *hidden_bf16;     // [L, H] bf16 (final_output)
    void *tap_bf16;        // [L, num_taps * H] bf16 (concatenated on last dim)
    int32_t argmax_ids[16]; // valid when compute_argmax == 1
    double gpu_ms;
    int32_t gpu_committed;    // 1 if GPU already ran accept + conv/KV commit in verify CB
    int32_t acc_len;          // valid when gpu_committed == 1
    int32_t accepted_path[16]; // valid when gpu_committed == 1
} Ink2VerifyOutputs;

typedef struct Ink2NativeEngine Ink2NativeEngine;

Ink2NativeEngine *inkling2_native_create(const Ink2ModelDesc *desc);
void inkling2_native_sync(Ink2NativeEngine *eng);
void inkling2_native_destroy(Ink2NativeEngine *eng);
void inkling2_native_set_tap_visits(Ink2NativeEngine *eng, const int32_t *tap_visits, int32_t num_taps);

int inkling2_native_get_shared_ctx(
    Ink2NativeEngine *eng,
    void **out_device,
    void **out_queue,
    void **out_lm_w, size_t *out_lm_w_off,
    void **out_lm_s, size_t *out_lm_s_off,
    void **out_lm_b, size_t *out_lm_b_off
);

int inkling2_native_verify_tree(
    Ink2NativeEngine *eng,
    const Ink2VerifyInputs *in,
    Ink2VerifyOutputs *out
);

typedef struct {
    const uint32_t *token_ids_a; // [L_a]
    const int32_t *parents_a;    // [L_a], parents_a[0] == -1
    int32_t L_a;                 // 1..7
    const Ink2VisitStateView *visits_a; // [48]
    const uint32_t *token_ids_b; // [L_b]
    const int32_t *parents_b;    // [L_b], parents_b[0] == -1
    int32_t L_b;                 // 1..7 (L_a + L_b <= 8)
    const Ink2VisitStateView *visits_b; // [48]
    int32_t compute_argmax;      // 1 = compute greedy argmax[L_a + L_b] inside same CB
} Ink2PairVerifyInputs;

int inkling2_native_verify_tree_pair(
    Ink2NativeEngine *eng,
    const Ink2PairVerifyInputs *in,
    Ink2VerifyOutputs *out
);

typedef struct {
    const uint32_t *token_ids;         // [L]
    const int32_t *parents;            // [L], parents[0] == -1
    int32_t L;                         // 1..8
    const Ink2VisitStateView *visits;  // [48]
} Ink2BatchSlotInput;

typedef struct {
    const Ink2BatchSlotInput *slots;   // [num_slots]
    int32_t num_slots;                 // 1..4 (sum(L) <= 16)
    int32_t compute_argmax;            // 1 = compute greedy argmax[sum(L)] inside same CB
    const DmlxRowSampleParams *row_sample_params; // optional [sum(L)] per-row GPU sampling params (NULL = greedy)
} Ink2BatchVerifyInputs;

int inkling2_native_verify_tree_batch(
    Ink2NativeEngine *eng,
    const Ink2BatchVerifyInputs *in,
    Ink2VerifyOutputs *out
);

int inkling2_native_sample_logits(
    Ink2NativeEngine *eng,
    int32_t L,
    const uint64_t *key_positions,
    uint64_t seed,
    float temperature,
    float top_p,
    int32_t top_k,
    int32_t *out_ids
);

int inkling2_native_commit_tree(
    Ink2NativeEngine *eng,
    const int32_t *path,
    int32_t path_len,
    const Ink2VisitStateView *visits
);

int inkling2_native_commit_tree_pair(
    Ink2NativeEngine *eng,
    const int32_t *path_a,
    int32_t path_len_a,
    const Ink2VisitStateView *visits_a,
    const int32_t *path_b,
    int32_t path_len_b,
    const Ink2VisitStateView *visits_b
);

typedef struct {
    const int32_t *path;               // [path_len] local to this slot (0..L_s-1)
    int32_t path_len;                  // 1..L_s
    const Ink2VisitStateView *visits;  // [48]
} Ink2BatchCommitSlot;

int inkling2_native_commit_tree_batch(
    Ink2NativeEngine *eng,
    const Ink2BatchCommitSlot *slots,
    int32_t num_slots
);

typedef struct {
    const uint32_t *token_ids;        // [S]
    int32_t S;                        // 1..64
    int32_t compute_logits;           // 1 = compute last-token f32 logits + hidden
    int32_t capture_taps;             // 1 = capture [S, num_taps * H] bf16 taps
    const Ink2VisitStateView *visits; // [48] in logical visit order (updated in-place!)
    const void *vision_features_bf16; // optional [vision_count, H] bf16 spliced into image_token_id rows after embed_norm
    int32_t vision_count;             // number of vision rows in this chunk
    uint32_t image_token_id;          // token id replaced by vision_features_bf16
} Ink2PrefillInputs;

typedef struct {
    void *logits_f32;  // [unpadded_vocab_size] f32 for last token (when compute_logits == 1)
    void *hidden_bf16; // [H] bf16 for last token (when compute_logits == 1)
    void *tap_bf16;    // [S, num_taps * H] bf16 (when capture_taps == 1)
    double gpu_ms;
} Ink2PrefillOutputs;

int inkling2_native_prefill_chunk(
    Ink2NativeEngine *eng,
    const Ink2PrefillInputs *in,
    Ink2PrefillOutputs *out
);

void inkling2_native_attach_ane(Ink2NativeEngine *eng, void *ane_qrg, void *ane_out);
int inkling2_native_configure_kv_quant(Ink2NativeEngine *eng, int32_t bits, int32_t max_seq);

#ifdef __cplusplus
}
#endif

#endif // DMLX_INKLING2_VERIFY_H
