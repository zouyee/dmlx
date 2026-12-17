# New Model Adaptation Guide for `dmlx`

This guide is the standard blueprint for adapting a new LLM / VLM architecture (dense, MoE, hybrid GDN/linear-attention, MLA, or speculative drafter) in `dmlx` on Apple Silicon.

Read this together with [docs/AGENT_E2E_OPTIMIZATION.md](AGENT_E2E_OPTIMIZATION.md) before writing code.

---

## 0. Shared Primitives (Reuse First)

Before writing new model or Metal code, reuse the shared building blocks already validated across Qwen4, Qwen3.8, and Inkling-2-Mini:

| Layer | File | What It Provides |
| --- | --- | --- |
| Adapter shell | `src/models/<arch>_adapter.zig` + `src/model_registry.zig` | Keep `model_registry.zig` as a thin architecture router; put VTable/MTP adapters in a dedicated `<arch>_adapter.zig` |
| Two-segment KV | `src/models/two_seg_kv.zig` | Zero-copy read-only shared prefix KV + mutable private tail KV (`TwoSegKv`, `retainArray`, `materialize`) |
| Speculative / DFlash2 | `src/models/speculative_common.zig` | `resolveDrafterDir`, `selectVocabSplit`, `exportDFlash2Rings`, `createDFlash2NativeEngine`, `observeDFlash2Decode`, `resolveAgentPrefixBoundary` |
| Engine loops | `src/engine/engine_speculative.zig`, `src/engine/engine_pair_batch.zig` | Model-agnostic single-request chain/tree speculation and dual-request Pair-Batch execution |
| Metal host helpers | `src/metal_infer/metal_common.h` | Unified `dmlx_compile_library` (macOS 15+ `mathMode` / `fastMathEnabled`), device/queue helpers |
| MSL kernels | `src/metal_infer/metal_kernels_common.h` | Shared two-segment KV addressing, reductions, SplitMix64, Argmax & Top-K keyed Gumbel-Max samplers, `DMLX_Q4_HALF_MMA_STEP`, and `dmlx_q4_bf16_qmm_tile_impl<NT, NC>` |

---

## 1. End-to-End Bring-Up Sequence (Recommended Order)

Bring up every new model in **4 incremental, verifiable stages** — never jump to custom Metal/ANE kernels before Stage 1 passes token-for-token parity against MLX/PyTorch reference!

### Stage 1: Correctness-First MLX Reference Path
1. **Architecture detection & registry (`src/model_registry.zig`)**:
   - Inspect `config.json` (`architectures`, `model_type`, `text_config`, `quantization`, `tie_word_embeddings`).
   - Add a loader entry in `detectArchitecture` / `loadModelVTable` producing a `generation.ModelVTable`.
2. **Weight loader (`src/models/<arch>_loader.zig`)**:
   - Use `safetensors_reader` + index caching (`Loaded index from cache`).
   - Handle MLX 4-bit/8-bit affine quantized weights (`weight`, `scales`, `biases`, `group_size`, `bits`) and optional unquantized norms/biases/embeddings.
   - For huge embedding/PLE tables (e.g., Qwen4 11.5 GB PLE), prefer `pread` streaming over loading the full table into wired GPU RAM to keep RSS `< 10 GB`.
3. **Forward pass & KV cache (`src/models/<arch>.zig`)**:
   - Implement pre-allocated KV slabs (doubling capacity, in-place slice update — zero `concatenateAxis` copies in decode).
   - For hybrid linear-attention + full-attention models (e.g., Qwen3.8 / Qwen4 GDN + FullAttn), keep fixed-size recurrent/conv states for linear layers and dynamic slabs only for full-attention layers.
   - Verify **bitwise/top-1 parity** against `mlx-lm` on a 32-token greedy prompt before optimizing.

### Stage 2: Serving Protocol, Chat Template & Tool-Call Wiring
1. **Chat template & thinking parser (`src/server/chat_template.zig`, `src/server/openai.zig`)**:
   - Verify exact special token IDs (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, EOS/stop IDs) from `tokenizer_config.json`.
   - Support `DMLX_CHAT_REASONING_EFFORT=low` (and avoid forcing empty thinking by default on coding agents).
2. **Prefix caching (`src/model_registry.zig`)**:
   - Implement `snapshotState` / `restoreState` covering **all** mutable layer states (KV slabs + conv/SSM recurrent states + QSA/indexer states) using lazy cloning + a single batched `mlx_eval(vec)`.
   - Wire the **hash-keyed disk-backed 2-slot PrefixCache** (`prefix_snap` for latest turn + `sys_prefix_snap` pinned via shared `findAgentPrefixBoundary` at the 2nd-to-last `<|im_end|>` capturing system + developer prompts) plus `live_tokens` tracking for zero-copy live-state multi-turn continuation.
   - For speculative `verify` `pre_snap`, omit retaining FullAttn KV slabs (`snapshotVerifyPreState`) so KV slab `refcount` stays `1` and MLX `sliceUpdate` mutates in-place without copying hundreds of MB per round.
3. **OpenAI & Responses API compatibility (`src/server/http.zig`, `src/server/responses.zig`)**:
   - Verify both `/v1/chat/completions` (`pi`, `aider`, `cline`) and `/v1/responses` (`codex`) streaming + tool calling + `usage` fields.

### Stage 3: Speculative Decoding (MTP / DFlash2)
1. **Drafter loading & auto-discovery (`resolveDrafterDir` in `src/model_registry.zig`)**:
   - Support `--speculative-mtp <n>` auto-discovery alongside explicit override env vars (`DMLX_<ARCH>_DFLASH2_DIR`, `DMLX_<ARCH>_MTP_DIR`).
2. **Mandatory `MtpOps` contract for both greedy and sampled (`temperature > 0`)**:
   - Never ship with `.greedy_only = true` if the model will serve coding agents.
   - For tree drafters (DFlash2 / DSpine), wire `draftTreeSampled` (using shared nucleus-gated coupled Gumbel-Max `tau=1.8, noise_w=0.55, det >= max_det - 5.0`) + `verifyTreeSample` (`accept_gpu.sampleTargetRowsKeyedGpu` keyed by `anchor_pos + depth`).
   - For sparse-attention models (`kv_len > idx_budget`), implement exact per-row GPU `sparseTreeAttention` (avoiding dense O(`kv_len`) SDPA and unused dense masks during tree verify).
   - Wire `draftGreedy` (greedy GPU-chained) **and** `draftSparseBlock` (sampled sparse top-K via `sampling.sampleSparseCandidates` -> `SparseDraftSupport`, avoiding `[vocab]` CPU allocations) for chain fallback.
   - Wire `verifyLogitsNative` returning native `bfloat16` target logits and pass a sticky `skip_argmax` flag to native verify kernels on sampled rounds (reset in `mtpPrefill`, never in `mtpVerifyTree` defer) so `lm_head` is never computed twice and `CopyIndex` rounds never fall out of `tree_mode`.
   - **Adaptive draft length**: MTP chain drafting automatically uses `MtpDepthController`, and DFlash2 tree drafting automatically uses `AdaptiveDraftController` in `src/engine/engine_speculative.zig` (EMA of accepted tokens + `+2` headroom + periodic `max_nodes` probes, opt-out via `DMLX_NO_ADAPTIVE_DRAFT=1` or explicit `DMLX_DF2_TREE_NODES`) so low-acceptance prose shrinks MoE verify width while high-acceptance code stays at full depth.
   - Ensure `src/server.zig` preloads `ops_mtp.enable()` and `accept_gpu.precompileKernels()` before `acceptLoop` so Request 1 has zero drafter-init `queue_ms`.

### Stage 4: Apple Silicon Performance Engineering (Mandatory Native Metal + ANE)
Every production model + drafter in `dmlx` must follow the **Native Metal + ANE** architecture (MLX is used only for Stage 1 correctness bring-up, weight loading, and cold-path fallback — never on the steady-state decode/verify/draft hot path):

1. **Native Metal single-CB target verify & pair verify (`src/metal_infer/<arch>_verify.m`)**:
   - Fuse the entire verify pass (`L = 2..8` solo and `4 + 4 = 8` weight-shared pair) into a **single `MTLCommandBuffer`**, eliminating MLX graph/dispatch overhead.
   - Keep **one shared `MTLCommandQueue`** with zero cross-queue `MTLEvent`s (separate commit queues + events add DRAM contention and stall overhead).
   - **Q4 dense GEMMs**: Use `CT=2, NSG=4` (`16 cols/TG`, K-split) or `BN=32` `uint4` MMA for `M <= 8` (`CT=4` doubles register/TG-mem pressure; zero K-split starves 20-core occupancy). Fuse small QKV projections (`Q + K + V`) when buffer count stays compact, but never merge 4+ projections (`18+` buffers) into a single branchy verify kernel (increases register footprint and defeats concurrent encoder overlap). Keep 128-bit `vec<half, 8>` coalesced loads intact in `sg32`/`sg40` kernels (never split into `half4` or hoist 16-entry dequant arrays).
   - **Weight residency (`MTLResidencySet`)**: On macOS 15+, collect all static weight buffers into a single `MTLResidencySet`, call `commit` + `requestResidency`, attach to the shared `MTLCommandQueue`, and detach in `destroy`.
   - **Exact FP32 MMA SDPA (verify & prefill)**: For dense split-K verify (`S <= 8`, `old_kv >= 256`, e.g., `q4_full_dense_tree_sdpa_split_mma`) and prefill (`q38_prefill_sdpa_gate_mma`, `ink2_pf_rel_block_sdpa`), use software-pipelined `bfloat16_t` TG prefetch (`ks`/`vs`) + `simdgroup_matrix<float, 8, 8>` + register-only `simd_shuffle_xor`/`fast::exp2` online softmax (zero TG score round-trip; shares 1 cooperative K/V read across all GQA heads and `S` rows). Never use FP16 `simdgroup_matrix<half, 8, 8>` for `P@V` (`half(p)` rounding flips greedy tokens).
   - **MoE & mixed quantization**: Fuse `hc_combine + rmsnorm` into a single pass (`q4_moe_hc_combine_rmsnorm`), keep `q4_moe_gu_swiglu_sg8` + `q4_moe_down_sg8` saturated at DRAM BW, and use `simd_broadcast_first` in recurrent/GDN state commit kernels. For NVFP4/MXFP8 MoE (e.g., Inkling2), use `few_rows`-style 1-token-at-a-time `xv` loops (`TG=(32, 2, 1)`, `nv_pair` + `nv_scale_x`, `half` intermediate activations, per-projection `LW=16/8`) to prevent register spilling, and coalesce low-rank `[G, 2H, R]` reads across lanes (e.g., 16 lanes × `float4` per channel for `R=64`).
   - **Concurrent `commit_tree` (solo only)**: Overlap independent per-layer KV/GDN/conv commits with a concurrent Metal compute encoder on solo rounds (keep serial encoder on pair rounds where shared scratch buffers require ordering).
   - **Native single-pass lossless sampler (`<arch>_native_sample_logits`)**: For models where MLX `accept_gpu` adds multi-millisecond overhead (e.g., Inkling2 `7.1 -> 0.3 ms`), lower the coupled keyed Gumbel-Max (`temperature`, `top_p`, `top_k`) sampler directly into the native Metal verify engine. Note: verify GPU DVFS behavior on dense models (e.g., Qwen3.8) when removing all MLX queue activity during decode.
   - **Sparse/QSA attention**: Reuse `block_k` across 8 heads/rows and register-cache top-k indices (`NSPLIT=8`, not `16`). Keep fine-grained 4-token sparse block reads L1-cached and barrier-free (adding per-block `threadgroup_barrier`s on 4-token blocks regresses 8K decode by `-14%`).
   - Expose `final_normed_bf16` (shared Metal buffer) so sampled rounds can lazily run `lm_head` without re-running the backbone, and gate `p_lm_s1/s2` behind `!inp->skip_argmax`.
   - Overlap async host/pread PLE prep (`ple_prep_cb`) with Layer 0 GPU execution when PLE/disk-backed tables are present.
   - **Build-cache note**: When modifying embedded MSL headers (`src/metal_infer/*_kernels.h`), `touch` the including `.m` file so Zig's build cache reliably recompiles the kernel string.
2. **Native Metal single-CB drafter (`src/metal_infer/dflash2_native.m`)**:
   - Run `observe_decode`, `observe_decode_pair` (weight-shared single-CB), `draft_front`, and `draft_front_pair` (`M = 16` weight-shared across Slot A + Slot B, compact `M_lm <= 8` head) entirely in Native Metal with zero-copy ring SDPA.
   - Share `MTLDevice`, `MTLCommandQueue`, and `lm_head` buffers from the native verify engine via `<arch>_native_get_shared_ctx` to avoid duplicate ~230 MB `lm_head` residency and cross-queue sync stalls.
   - Fuse QKV projections (`df2_qkv_qmm_k2048` / `_m16`), QK norm + RoPE (`df2_qk_norm_rope_fused`), and 3D `gid.z` 2-slot conv prepare/finish dispatches to minimize command-encoder launch count.
   - Keep host tree selection zero-alloc with lazy bf16 codebook reads (`selectTreeBestFirstHostDirect`, SIMD `@Vector(8, f32)` dot product) instead of eagerly gathering all `P * K` candidates per round.
3. **Prefill Tiering, Metal 4.0 MPP + ANE Offload (`src/metal_infer/<arch>_ane.m`, `ane_split.m`)**:
   - **Roofline-first**: Compute the chip's decode BW lower bound (`active_weight_bytes / real_dram_bw`) and prefill FLOP/BW lower bound before tuning. See [AGENT_E2E_OPTIMIZATION.md §5](AGENT_E2E_OPTIMIZATION.md#5-first-principles-apple-silicon-performance-playbook-roofline-driven-model-agnostic) for the complete model-agnostic playbook.
   - **Short & warm-suffix tier (`S <= 512..768`)**: Route short cold prompts and `<= 128`-token warm suffixes (at any context length, including `8K–32K+`) through single-CB native Metal chunked prefill (`chunk <= 64`, e.g., `40+40` instead of `32+32+16` for `S <= 80` to eliminate an extra full weight pass) with native sparse/QSA attention enabled when `qsa_n_complete > qsa_block_topk` and exact FP32 MMA two-segment SDPA (`kv >= 128`).
   - **Long cold tier (`S > 768`)**: Route long cold prompts through two-step GPU + ANE large chunks (`1024..2560` tokens) using double-buffered Metal 4.0 `mpp::tensor_ops::matmul2d` (`BM=64, BN=64`), `BM=64` tile-aligned GPU/ANE splits, 64-row ANE alignment, serial `ane_split_prepare`, and a `>= 20s` ANE queue watchdog timeout.
   - **Why prefill-only for ANE**: Decode (`L = 1..8`) is DRAM-bandwidth bound on the same unified memory bus shared by GPU and ANE, and ANE int8 weights are 2× larger than 4-bit GPU weights — never offload small-batch decode to ANE.
   - **Loop/shared-layer bonus**: For Loop Transformers (e.g., Inkling2 physical layers `4..19` visited 2–3× per prefill), cache/reuse the requantized int8 weights across visits. Keep ANE engines resident across requests.
4. **Long-Context (2K–32K+) & Drafter Prefix Snapshots**:
   - Remove 4K caps (`mtp_serial_max_prompt >= 32768`, drafter tap/KV caches `>= 16384`), scan all prefill chunks for `<|im_end|>`/`<|end_message|>` until `!sys_snapped`, and snapshot the full drafter KV ring (e.g., 5-layer DFlash2 `ring_k/v`) inside prefix slots (`0.15 ms` memcpy restore) rather than truncated tap rows.
   - **Native Metal Hadamard + INT8 KV Compression**: Do not leave KV quantization only in the MLX graph layer (`src/kvcache/turboquant.zig`). For power-of-2 `head_dim` (`128` or `256`), implement orthogonal in-TG Walsh-Hadamard rotation (`wht128_tg` / `wht256_tg`, self-inverse $H^T = H$) + per-head-token `int8` + `half` scale inside the native Metal `qk_norm_rope_kvwrite_q8` and `gqa_decode_attn_q8` kernels (reference: `src/metal_infer/qwen3_omni_verify_kernels.h`), cutting KV memory and attention DRAM traffic by **49.2%** (`512 -> 260 B/tok/head` at `head_dim=128`) while preserving greedy parity via a single inverse WHT on the merged attention output. Toggle via `DMLX_KV_Q8=1/0`.
   - Support 8-bit or 4-bit KV slabs (`DMLX_KV_Q8=1` / `DMLX_QWEN4_KV_BITS=8` / `--kv-bits 4`) so 128K–256K contexts fit cleanly in 32–48 GB unified memory.

---

## 2. Mandatory Verification Gate Before Merging

1. **Formatting & Unit Tests**: `zig fmt --check` and `zig build test` (all pass, zero regressions).
2. **Kernel Tests** (if any `.m` / `.metal` file changed): `bash scripts/run_kernel_tests.sh`.
3. **Greedy Throughput & Prefill Parity**: `make benchmark` (2K/8K prefill + 4-case decode GMean + Peak RSS).
4. **Long-Context Dual-Needle Recall & Warm-Suffix Gate**: Verify exact recall of both `PRIMARY_KEY` (token `~10`, Half A) and `SECONDARY_KEY` (token `N - 20`, Half B) at **2K and 8K+** on both cold and warm-suffix prefix-hit requests, confirming full drafter acceptance (no ring truncation or `CopyIndex` `sg64` spikes).
5. **Coding Agent E2E Matrix**: Run `benchmarks/pi_agent_bench/run_pi_bench.py` on both `--harness pi` and `--harness codex` (`--thinking low`), verify `4/4` pass rate, multi-turn + system-prompt PrefixCache hits, and zero `503` memory-guard rejections.
