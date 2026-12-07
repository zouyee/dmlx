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
    int32_t full_all_proj_cols;    // e.g. 9792 or 9856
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
    Qwen4PleDesc ple;
    Qwen4HcView final_mixer;
    Qwen4Q4View lm_head;   // [vocab_size, 2048] Q4
    const Qwen4LayerDesc *layers; // [num_layers]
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
} Qwen4FullStateView;

typedef int (*Qwen4PlePrepFn)(void *ctx, void *ple_emb_out, int32_t *ple_anc_out);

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
    int32_t L;                   // 2..8
    const Qwen4GdnStateView *gdn_states;   // [30] for layers 0..39 GDN
    const Qwen4FullStateView *full_states; // [10] for layers 0..39 FullAttn
    int32_t skip_argmax;         // non-zero on sampled verify: skip redundant lm_head argmax
} Qwen4VerifyInputs;

typedef struct {
    int32_t argmax_ids[8];        // [L] argmax token per verified row
    const void *tap_bf16;         // [L, tap_count * 2048] bf16 (shared Metal buf)
    const void *final_normed_bf16; // [L, 2048] bf16 post-final-mixer hidden (shared Metal buf)
    const void *full_raw_k[16];   // [L, 128] bf16 per FullAttn layer (for QSA CPU ring)
    double gpu_ms;
} Qwen4VerifyOutputs;

typedef struct Qwen4NativeEngine Qwen4NativeEngine;

Qwen4NativeEngine *qwen4_native_create(const Qwen4ModelDesc *desc);
void qwen4_native_destroy(Qwen4NativeEngine *eng);

// Runs layers start_layer..num_layers-1 + PLE1 + final_mixer + fused lm_head + argmax
// in ONE MTLCommandBuffer + ONE MTLComputeCommandEncoder.
// Never mutates GDN conv/ssm states or PLE conv_state (only writes speculative KV slots).
int qwen4_native_verify_tree(
    Qwen4NativeEngine *eng,
    const Qwen4VerifyInputs *inp,
    Qwen4VerifyOutputs *out);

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

void qwen4_native_sync(Qwen4NativeEngine *eng);

#ifdef __cplusplus
}
#endif

#endif // DMLX_QWEN4_VERIFY_H
