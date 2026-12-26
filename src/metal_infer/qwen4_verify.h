// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

#ifndef DMLX_QWEN4_VERIFY_H
#define DMLX_QWEN4_VERIFY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const void *ptr;
    size_t nbytes;
} Qwen4TensorView;

typedef struct {
    Qwen4TensorView w;
    Qwen4TensorView scales;
    Qwen4TensorView biases;
    int32_t k;
    int32_t n;
} Qwen4Q4View;

typedef struct {
    Qwen4TensorView hc_norm; // [8192] bf16
    Qwen4Q4View down;        // [288 or 256, 8192] Q4
    Qwen4Q4View up;          // [8192, 256] Q4
    int32_t has_inject;      // 1 for attn/mlp, 0 for final_mixer
} Qwen4HcView;

typedef struct {
    Qwen4Q4View key_proj;       // [8192, 2048] Q4
    Qwen4Q4View value_proj;     // [2048, 2048] Q4
    Qwen4TensorView norm_key;   // [8192] bf16
    Qwen4TensorView norm_query; // [8192] bf16
    Qwen4TensorView norm_conv;  // [8192] bf16
    Qwen4TensorView conv_taps[4]; // 4 x [8192] bf16
} Qwen4PleDesc;

typedef struct {
    int32_t is_full; // 0 = GDN, 1 = FullAttn
    Qwen4HcView attn_hc;
    Qwen4HcView mlp_hc;

    // GDN (is_full == 0)
    Qwen4Q4View gdn_in_all;        // [12352, 2048] Q4
    Qwen4Q4View gdn_out_proj;      // [2048, 4096] Q4
    Qwen4TensorView gdn_conv_w;    // [4, 8192] f32
    Qwen4TensorView gdn_neg_exp_a; // [32] f32
    Qwen4TensorView gdn_dt_bias;   // [32] f32
    Qwen4TensorView gdn_norm_w;    // [128] bf16

    // FullAttn (is_full == 1)
    Qwen4Q4View full_qkv_idx;      // [all_proj_cols, 2048] Q4
    Qwen4Q4View full_o_proj;       // [2048, 4096] Q4
    Qwen4TensorView full_q_norm;   // [256] bf16
    Qwen4TensorView full_k_norm;   // [256] bf16
    Qwen4TensorView full_idx_q_norm; // [128] bf16 (QSA indexer q_layernorm)
    int32_t full_all_proj_cols;    // e.g. 9792 or 9856
    int32_t full_idx_q_off;        // offset of q_idx_raw (512 cols) inside all_proj
    int32_t full_raw_k_off;        // offset of raw_k (128 cols) inside all_proj

    // MoE (all layers)
    Qwen4TensorView router_w_t;    // [256, 2048] bf16 (row-major)
    Qwen4Q4View sw_gate_up;        // [256, 1024, 2048] Q4
    Qwen4Q4View sw_down;           // [256, 2048, 512] Q4
    Qwen4Q4View sh_gate_up;        // [1056, 2048] Q4
    Qwen4Q4View sh_down;           // [2048, 512] Q4
} Qwen4LayerDesc;

typedef struct {
    int32_t num_layers;    // 40
    int32_t start_layer;   // 0
    int32_t ple_layer;     // 1 (applied before layer 1 attn_hc)
    int32_t vocab_size;    // 248320
    int32_t rotary_dims;   // 64
    float rope_theta;      // 1e7
    float rms_norm_eps;    // 1e-6
    int32_t tap_layers[5]; // layer indices where attn_hc mixed is tapped (40 = final_mixer)
    int32_t tap_count;     // 0..5
    void *shared_dev;      // optional id<MTLDevice> from dflash2_native
    void *shared_queue;    // optional id<MTLCommandQueue> from dflash2_native
    void *runtime;         // optional DmlxMetalRuntime * (reuses device/queue/single heartbeat residency set)
    Qwen4PleDesc ple;
    Qwen4HcView final_mixer;
    Qwen4Q4View lm_head;   // [vocab_size, 2048] Q4
    const Qwen4LayerDesc *layers; // [num_layers]
    int32_t unpin_routed_experts; // non-zero => omit routed MoE experts from MTLResidencySet (low-memory mode)
} Qwen4ModelDesc;

typedef struct {
    void *conv_state_ptr;  // [1, 3, 8192] bf16 (mutable)
    size_t conv_nbytes;
    void *ssm_state_ptr;   // [1, 32, 128, 128] f32 (mutable)
    size_t ssm_nbytes;
} Qwen4GdnStateView;

typedef struct {
    void *k_slab_ptr;      // [1, 2, kv_cap, 256] bf16 (mutable)
    void *v_slab_ptr;      // [1, 2, kv_cap, 256] bf16 (mutable)
    size_t slab_nbytes;
    int32_t old_kv_len;
    int32_t kv_cap;
    int32_t qsa_n_complete; // > 0 => use engine's shared b_qsa_block_k[fi] with QSA sparse SDPA
    int32_t qsa_block_topk;
    // Optional Apple-MFlashKV zero-copy 16 KiB-aligned HotPool + slot_table fields.
    void *paged_arena_ptr;       // 16 KiB-aligned HotPool arena (NULL => legacy k_slab/v_slab)
    size_t paged_arena_nbytes;
    void *paged_tail_k_ptr;      // 16 KiB-aligned [32, 2, 256] bf16 (mutable)
    void *paged_tail_v_ptr;      // 16 KiB-aligned [32, 2, 256] bf16 (mutable)
    size_t paged_tail_nbytes;
    const uint32_t *paged_block_to_slot; // [n_complete] u32 when all blocks resident (single-CB!)
    int32_t paged_has_cold;      // non-zero => invoke qsa_resolve_cb after topk to fault cold SSD blocks
    // Optional read-only shared prefix KV segment [0, prefix_len); tail writes go to k_slab/v_slab at [0, tail_cap).
    const void *prefix_k_ptr;    // [1, 2, prefix_cap, 256] bf16 (read-only, NULL when prefix_len == 0)
    const void *prefix_v_ptr;    // [1, 2, prefix_cap, 256] bf16 (read-only, NULL when prefix_len == 0)
    size_t prefix_nbytes;
    int32_t prefix_len;
    int32_t prefix_cap;
    uint64_t state_epoch;
} Qwen4FullStateView;

typedef int (*Qwen4PlePrepFn)(void *ctx, void *ple_emb_out, int32_t *ple_anc_out);
typedef int (*Qwen4QsaResolveFn)(void *ctx, int32_t full_idx, const int32_t *top_b, int32_t S, int32_t btopk, uint32_t *out_slots);

typedef struct {
    const void *embed_bf16;      // [L, 2048] bf16 (CPU-gathered)
    const void *ple_emb_bf16;    // [L, 2048] bf16 (optional if ple_prep_cb != NULL)
    const int32_t *ple_anc;      // [L, 4] i32 (optional if ple_prep_cb != NULL)
    Qwen4PlePrepFn ple_prep_cb;  // optional callback overlapped with Layer 0 GPU
    void *ple_prep_ctx;
    void *ple_conv_state_ptr;    // [1, 9, 8192] bf16 (mutable)
    size_t ple_conv_nbytes;
    const int32_t *conv_anc;     // [L, 4] i32
    const int32_t *dfs_tape;     // [dfs_len] i32
    int32_t dfs_len;
    const int32_t *positions;    // [L] i32
    const int32_t *row_parent;   // [L] i32
    int32_t L;                   // 2..64
    const Qwen4GdnStateView *gdn_states;   // [30] for layers 0..39 GDN
    const Qwen4FullStateView *full_states; // [10] for layers 0..39 FullAttn
    int32_t skip_argmax;         // non-zero on sampled verify: skip redundant lm_head argmax
    Qwen4QsaResolveFn qsa_resolve_cb;      // optional SSD cold-block resolver for paged QSA
    void *qsa_resolve_ctx;
    const uint32_t *verify_ids;            // optional [L] u32: enables single-CB GPU-chained greedy accept + commit
    int32_t cap_out;                       // max accepted tokens when verify_ids != NULL
} Qwen4VerifyInputs;

typedef struct {
    int32_t argmax_ids[64];       // [L] argmax token per verified row
    const void *tap_bf16;         // [L, tap_count * 2048] bf16 (shared Metal buf)
    const void *final_normed_bf16; // [L, 2048] bf16 post-final-mixer hidden (shared Metal buf)
    const void *full_raw_k[16];   // [L, 128] bf16 per FullAttn layer (for QSA CPU ring)
    double gpu_ms;
    int32_t gpu_committed;        // 1 if GPU already ran accept + conv/KV commit in the verify CB
    int32_t acc_len;              // valid when gpu_committed == 1
    int32_t accepted_path[32];    // valid when gpu_committed == 1 (supports W=32 copy bypass)
} Qwen4VerifyOutputs;

typedef struct Qwen4NativeEngine Qwen4NativeEngine;

Qwen4NativeEngine *qwen4_native_create(const Qwen4ModelDesc *desc);
void qwen4_native_destroy(Qwen4NativeEngine *eng);
int qwen4_native_configure_kv_quant(Qwen4NativeEngine *eng, int32_t bits, int32_t max_seq);

// Runs layers start_layer..num_layers-1 + PLE1 + final_mixer + fused lm_head + argmax
// in ONE MTLCommandBuffer + ONE MTLComputeCommandEncoder.
// Never mutates GDN conv/ssm states or PLE conv_state (only writes speculative KV slots).
int qwen4_native_verify_tree(
    Qwen4NativeEngine *eng,
    const Qwen4VerifyInputs *inp,
    Qwen4VerifyOutputs *out);

// Runs fused lm_head + exact top-k/top-p + keyed Gumbel-Max sampling directly on
// the live final_normed buffer (`b_mixed`) from the preceding `qwen4_native_verify_tree`
// call in ONE Metal CB (zero MLX ops / zero host logit transfer).
int qwen4_native_sample_lm_head(
    Qwen4NativeEngine *eng,
    int32_t L,
    float temperature,
    float top_p,
    int32_t top_k,
    uint64_t seed,
    const uint32_t *positions,
    int32_t *out_tokens);

// Same as `qwen4_native_sample_lm_head`, using exact lossless recursive rejection
// sampling without replacement over per-row `DmlxRejectRow[L]` when `reject_rows != NULL`.
int qwen4_native_sample_lm_head_reject(
    Qwen4NativeEngine *eng,
    int32_t L,
    float temperature,
    float top_p,
    int32_t top_k,
    uint64_t seed,
    const uint32_t *positions,
    const void *reject_rows,
    int32_t *out_tokens);

// Returns 1 if the preceding qwen4_native_sample_lm_head already executed GPU-chained
// accept + conv/KV commit inside the verify CB, populating out_acc_len and out_path.
int qwen4_native_last_gpu_commit(
    Qwen4NativeEngine *eng,
    int32_t *out_acc_len,
    int32_t *out_path);

// Commits the accepted path (acc_len rows from accepted_path[0..acc_len-1]) to all
// GDN conv/ssm states, PLE conv_state, and compacts FullAttn KV slabs in ONE async CB.
int qwen4_native_commit_tree(
    Qwen4NativeEngine *eng,
    const int32_t *accepted_path,
    int32_t acc_len,
    int32_t L,
    void *ple_conv_state_ptr,
    size_t ple_conv_nbytes,
    const Qwen4GdnStateView *gdn_states,
    const Qwen4FullStateView *full_states);

// Batched pair verify for two concurrent requests (L_a + L_b <= 8) in ONE Metal CB.
// Shares all dense/HC/MoE/LM-head weight reads across both slots while keeping
// PLE conv, GDN conv/SSM, and FullAttn KV caches isolated per slot.
int qwen4_native_verify_tree_pair(
    Qwen4NativeEngine *eng,
    const Qwen4VerifyInputs *inp_a,
    const Qwen4VerifyInputs *inp_b,
    Qwen4VerifyOutputs *out);

// Fused lm_head + top-k/top-p + keyed Gumbel-Max sampling for a verified pair
// (rows 0..L_a-1 use seed_a, rows L_a..L_a+L_b-1 use seed_b) in ONE Metal CB.
int qwen4_native_sample_lm_head_pair(
    Qwen4NativeEngine *eng,
    int32_t L_a,
    int32_t L_b,
    float temperature,
    float top_p,
    int32_t top_k,
    uint64_t seed_a,
    uint64_t seed_b,
    const uint32_t *positions_ab,
    int32_t *out_tokens_ab);

// Commits accepted paths for both Slot A and Slot B in ONE async Metal CB.
int qwen4_native_commit_tree_pair(
    Qwen4NativeEngine *eng,
    const int32_t *accepted_path_a,
    int32_t acc_len_a,
    int32_t L_a,
    void *ple_conv_state_ptr_a,
    size_t ple_conv_nbytes_a,
    const Qwen4GdnStateView *gdn_states_a,
    const Qwen4FullStateView *full_states_a,
    const int32_t *accepted_path_b,
    int32_t acc_len_b,
    int32_t L_b,
    void *ple_conv_state_ptr_b,
    size_t ple_conv_nbytes_b,
    const Qwen4GdnStateView *gdn_states_b,
    const Qwen4FullStateView *full_states_b);

// N-slot speculative tree verify (1 <= batch_size <= 32, sum(inputs[b].L) <= 64)
// in ONE weight-shared Metal CB. Shares every dense/HC/MoE/LM-head weight read
// across all B slots while isolating PLE conv, GDN conv/SSM, and FullAttn KV per slot.
int qwen4_native_verify_tree_batch(
    Qwen4NativeEngine *eng,
    const Qwen4VerifyInputs *inputs,
    int32_t batch_size,
    Qwen4VerifyOutputs *out);

// Fused lm_head + per-slot argmax or top-k/top-p keyed Gumbel-Max sampling for
// an N-slot verified batch in ONE Metal CB (supports mixed greedy & sampled slots).
int qwen4_native_sample_lm_head_batch(
    Qwen4NativeEngine *eng,
    const int32_t *L_per_slot,
    int32_t batch_size,
    const float *temperatures,
    const float *top_ps,
    const int32_t *top_ks,
    const uint64_t *seeds,
    const uint32_t *positions_all,
    int32_t *out_tokens_all);

typedef struct {
    const int32_t *accepted_path;
    int32_t acc_len;
    int32_t L;
    void *ple_conv_state_ptr;
    size_t ple_conv_nbytes;
    const Qwen4GdnStateView *gdn_states;
    const Qwen4FullStateView *full_states;
} Qwen4CommitSlot;

// Commits accepted paths for all B slots in ONE async concurrent Metal CB.
int qwen4_native_commit_tree_batch(
    Qwen4NativeEngine *eng,
    const Qwen4CommitSlot *slots,
    int32_t batch_size);

void qwen4_native_sync(Qwen4NativeEngine *eng);
// Waits for in-flight GPU work touching KV slabs without flushing deferred GDN SSM replay.
void qwen4_native_sync_kv(Qwen4NativeEngine *eng);
void qwen4_native_attach_ane(Qwen4NativeEngine *eng, void *ane_qkvz, void *ane_out, void *ane_sh);

// Returns CPU-writable shared pointer to QSA block_k slab [16384, 128] bf16 for FullAttn layer fi.
void *qwen4_native_qsa_block_k_ptr(Qwen4NativeEngine *eng, int32_t fi);

typedef struct {
    const void *embed_bf16;      // [S, 2048] bf16 (CPU-gathered)
    const void *ple_emb_bf16;    // [S, 2048] bf16 (optional if ple_prep_cb != NULL)
    const int32_t *ple_anc;      // [S, 4] i32 (optional if ple_prep_cb != NULL)
    Qwen4PlePrepFn ple_prep_cb;  // optional callback overlapped with Layer 0 GPU
    void *ple_prep_ctx;
    void *ple_conv_state_ptr;    // [1, 9, 8192] bf16 (mutable, updated in-place)
    size_t ple_conv_nbytes;
    int32_t S;                   // 1..64
    int32_t start_pos;           // absolute position of row 0
    int32_t compute_logits;      // 1 => full bf16 logits on row S-1; 2 => GPU 2-stage argmax only (out->argmax_id)
    int32_t capture_taps;        // non-zero => capture tap_bf16 [S, tap_count * 2048]
    const float *mrope_cos_sin;  // optional [S, 64] f32 ([cos[32], sin[32]] per row) for 3D MRoPE vision prefill
    const Qwen4GdnStateView *gdn_states;   // [30] mutable, updated in-place
    const Qwen4FullStateView *full_states; // [10] mutable, updated in-place
} Qwen4PrefillInputs;

typedef struct {
    const void *logits_bf16;      // [vocab_size] bf16 (valid when compute_logits == 1)
    const void *tap_bf16;         // [S, tap_count * 2048] bf16 (valid when capture_taps != 0)
    const void *last_hidden_bf16; // [2048] bf16 final normalized hidden of last row (valid when compute_logits != 0)
    const void *full_raw_k[16];   // [S, 128] bf16 per FullAttn layer
    int32_t argmax_id;            // valid when compute_logits == 2
    double gpu_ms;
} Qwen4PrefillOutputs;

typedef struct {
    int32_t argmax_ids[32];        // [batch_size] greedy argmax token for each slot's last row
    const void *tap_bf16;          // [sum(S_b), tap_count * 2048] bf16 (valid when capture_taps != 0)
    const void *full_raw_k[16];    // [sum(S_b), 128] bf16 per FullAttn layer
    double gpu_ms;
} Qwen4PrefillBatchOutputs;

// Full-graph Single-CB Native Metal prefill chunk (S in 1..64, total_kv <= 2048).
// Updates PLE conv_state, all 30 GDN conv/ssm states, and all 10 FullAttn KV caches in-place.
int qwen4_native_prefill_chunk(
    Qwen4NativeEngine *eng,
    const Qwen4PrefillInputs *inp,
    Qwen4PrefillOutputs *out);

// Compute full BF16 logits from a cached 2048-dim final normalized hidden vector (exact prefix cache hit for sampled decode).
int qwen4_native_lm_head_hidden(
    Qwen4NativeEngine *eng,
    const void *hidden_bf16,
    const void **out_logits_bf16);

// Weight-shared batched short prefill for 1..Q4_MAX_SLOTS prompts (sum(S_b) <= Q4_MAX_PREFILL).
// Shares all dense/HC/MoE/LM-head weight reads across all B slots while isolating
// PLE conv, GDN conv/SSM, and FullAttn KV caches per slot.
int qwen4_native_prefill_batch(
    Qwen4NativeEngine *eng,
    const Qwen4PrefillInputs *inputs,
    int32_t batch_size,
    Qwen4PrefillBatchOutputs *out);

#ifdef __cplusplus
}
#endif

#endif // DMLX_QWEN4_VERIFY_H
