# New Model Adaptation Guide for `dmlx`

This guide is the standard blueprint for adapting a new LLM / VLM architecture (dense, MoE, hybrid GDN/linear-attention, MLA, or speculative drafter) in `dmlx` on Apple Silicon.

Read this together with [docs/AGENT_E2E_OPTIMIZATION.md](AGENT_E2E_OPTIMIZATION.md) before writing code.

---

## 0. Shared Zero-MLX Primitives (Reuse First)

`dmlx` uses **Scheme A (thin `.m`/`.metal` shared runtime + Zig high-level orchestration)** with **zero MLX dependency** on all flagship text, MoE, and multimodal paths. Before writing new model or Metal code, reuse the shared building blocks:

| Layer | File | What It Provides |
| --- | --- | --- |
| Metal runtime | `src/metal_infer/metal_runtime.{h,m,zig}` | Single shared `DmlxMetalRuntime` (`MTLDevice`, `MTLCommandQueue`, `MTLResidencySet`, RAM budget guard, 16 KiB aligned `DmlxBuf`, async blit clear, `DMLX_PREFILL_MAX_CHUNK=256`, `DMLX_MOE_PREFILL_MAX_CHUNK=2432`, `dmlx_rt_prefill_gemm64_enabled`) |
| Adaptive config | `src/runtime_config.zig` | Single source of truth for hardware-adaptive Mac unified-RAM policies: `prefillChunkSizeForMoe` (`<=18 GB -> 512`, `<44 GB -> 1152`, `>=44 GB -> 2304` symmetric `1152+1152` ANE buckets; dense `<=18 GB -> 128`, `>=24 GB -> 256`), `anePrefillEnabled` (`DMLX_ANE=0` opt-out), `metalMppPolicy` (`DMLX_METAL_MPP=0|1` Metal 4 MPP BF16 GEMM toggle), `specMaxBatchSlots`, `specBatchNodes`, `wiredLimit`, `metalTimeoutMs` |
| Shared prefill GEMM & ANE | `src/metal_infer/metal_prefill_gemm.{h,m}`, `src/metal_infer/qwen4_ane.{h,m}` | Shared `BM=64×BN=64` prefill GEMM (`dmlx_prefill_gemm_encode_q4_g64`, `_q4_g64_f16`, `_bf16`) with branchless `0x64006400u` `half2` magic-bias Q4 dequant and automatic Metal 4 MPP (`mpp::tensor_ops::matmul2d`) BF16 dispatch on macOS 26+ (`DMLX_METAL_MPP=0` opt-out); zero-MLX resident ANE offload (`qwen4_ane_pack_buf`, `_pack_buf_f16`, `_output_buf`, `_output_stride` in fp16 elements) |
| Shared prefill FlashAttention | `src/metal_infer/metal_prefill_attn.{h,m,zig}` | Shared exact FP32-MMA (`BQ=8×BK=16`) causal GQA FlashAttention (`dmlx_prefill_attn_encode`) supporting `head_dim ∈ {128, 256}`, arbitrary `gqa_ratio ∈ [1, 8]`, optional 2-segment prefix KV slab, optional output sigmoid gate, optional sliding window, and `bf16`/`f16` output; reused by Qwen4, Qwen3.8, and Qwen3-Omni |
| Shared GQA decode FlashDecoding | `src/metal_infer/metal_gqa_decode.{h,m}` | Shared KV-head-sharing Split-K FlashDecoding (`dmlx_gqa_decode_encode_bf16`, `_q8`) for `head_dim ∈ {128, 256}`, `gqa_group ∈ [1, 8]` |
| Shared fused LM-head argmax | `src/metal_infer/metal_lmhead.{h,m,zig}` | Shared `DmlxLmHead` (`dmlx_lmhead_encode_argmax_q4_g64`) fusing Q4_G64 `lm_head` + per-TG top-1 argmax + row reduction with Private scratch buffers for arbitrary `L`, `K % 128 == 0`, `V`, and `half`/`bf16` inputs; reused by Qwen3.8, Inkling-2, and Qwen3-Omni |
| Weight loader | `src/native_loader/safetensors.zig` | Zero-MLX `TensorIndex` + thread-safe `FdPool` (`F_NOCACHE`) + 4-thread parallel `preadInto` / `loadConcatAxis0Into` / `loadAsF32Into` supporting Q4 / BF16 / F32 weights |
| VTable contract | `src/generation.zig` + `src/models/<arch>/adapter.zig` + `src/model_registry.zig` | Thin router in `model_registry.zig`; every model exposes `NativeDecodeOps` (`reset`, `forward`, optional `stepSpeculative`) + `LifecycleOps` (`internal_cache = true`, `mlx_free = true`, `configureKvQuant`, `stop_tokens`) + optional `VisionOps` / `RealtimeOps` |
| Multimodal encoder | `src/metal_infer/multimodal_native.{h,m,zig}` | Shared single-CB Metal encoder (`MmContext` on `DmlxMetalRuntime`) for Vision & Audio towers: 32×32 `simdgroup_matrix` GEMM, LayerNorm/RMSNorm, overflow-safe GELU/SiLU/SwiGLU, half-split & interleaved 2D RoPE, block/`cu_seqlens` non-causal MHA, Conv2d s2p1 GELU |
| Pluggable Metal KV | `src/metal_infer/metal_kv_cache.h`, `src/metal_infer/metal_kv_kernels.h` | Format-agnostic Native Metal KV interface (`DmlxKvLayer`, `DmlxKvHadamardBank`, `DmlxKvPipelines`, `DMLX_KV_BF16`, `DMLX_KV_Q4_GS32` 3.2× smaller, `DMLX_KV_Q8_GS32` 1.78× smaller, `DMLX_KV_HADAMARD_Q8`) with fused FlashDecoding Stage 1, `dmlx_kv_dequant_q8_to_bf16` prefill FlashAttention staging, automatic `state_epoch` + `last_prefix_len` invalidation, and dynamic capacity doubling (`dmlx_kv_ensure_capacity`) |
| Native PrefixCache | `src/models/qwen4/native_prefix.zig` (pattern) | 2-slot host-memory LRU prefix store (latest turn + system prompt pinned via `findAgentPrefixBoundary`), zero IOGPU wired budget |
| Structured output | `src/server/structured_output.zig` | Unified streaming/non-streaming `StructuredSplitter` across `/v1/chat/completions`, `/v1/responses`, and `/v1/messages` |
| Speculative / DFlash2 | `src/models/common/native_speculative.zig`, `src/metal_infer/dflash2_native.{h,m,zig}`, `src/models/qwen4/native_dflash2.zig` | Model-agnostic `NativeSpecPlanner` (`DualSam` zero-weight bypass/tree grafting + `AdaptiveDraftController` + pluggable `stepTree` interface) and zero-MLX DFlash2 drafter (`initWithTargetSpec`, independent `MTLCommandQueue` overlap) |
| Metal host & MSL helpers | `src/metal_infer/metal_common.h`, `src/metal_infer/metal_kernels_common.h` | `dmlx_compile_library`, `dmlx_wrap_ptr`, `MTLResidencySet`, reductions, SplitMix64, Argmax & keyed Gumbel-Max samplers, `DMLX_Q4_HALF_MMA_STEP`, `dmlx_q4_bf16_qmm_tile_impl<NT, NC>` |

---

## 1. End-to-End Bring-Up Sequence (Zero-MLX Scheme A)

Bring up every new model in **4 incremental, verifiable stages** directly on `DmlxMetalRuntime` — do not introduce MLX dependencies on new models:

### Stage 1: Zero-MLX Runner & Toy-Tensor Correctness
1. **Architecture detection & registry (`src/model_registry.zig`)**:
   - Inspect `config.json` (`architectures`, `model_type`, `text_config`, `quantization`, `tie_word_embeddings`).
   - Register the architecture in `model_registry` and `supported_architectures`, delegating to `src/models/<arch>/adapter.zig`.
2. **Parallel zero-MLX weight loader (`src/models/<arch>/native_runner.zig`)**:
   - Open shards via `native_loader/safetensors.zig` (`buildIndex` + `FdPool`), allocate weight buffers via `DmlxMetalRuntime.allocBuf`, and load transformer layers with **4-thread parallelism** (`std.Thread.spawn`).
   - Support Q4 (`weight`/`scales`/`biases`) and, when applicable (e.g., dense norms, BF16/F32 checkpoints, toy-tensor CI), BF16/F32 weight views.
   - For huge embedding/PLE tables (e.g., Qwen4 11.5 GB PLE), stream via `pread` to keep idle RSS `< 12 GB`.
3. **Single-CB Native Metal engine (`src/metal_infer/<arch>_verify.{h,m,zig}`)**:
   - Reuse the caller's `DmlxMetalRuntime` (`dmlx_rt_device` / `dmlx_rt_queue`) instead of calling `MTLCreateSystemDefaultDevice()`.
   - Embed `DmlxKvLayer` + `DmlxKvPipelines` (`metal_kv_cache.h`) for full-attention layers (default `Q8_GS32`, supporting `Q4_GS32` and `BF16` via `LifecycleOps.configureKvQuant`); keep sliding-window and linear/GDN recurrent states fixed-size.
   - Expose `ModelVTable.native_decode` (`NativeDecodeOps`) + `LifecycleOps{ .internal_cache = true, .mlx_free = true, .configureKvQuant = ..., .stop_tokens = ... }`.
   - Add a self-contained **toy-safetensors unit test** in `native_runner.zig` (register in `src/tests.zig`) verifying deterministic forward + reset with zero external weights, then verify greedy parity against upstream reference on real weights when available.
4. **Multimodal towers (`src/vision/<arch>_vit_native.zig` / `audio_tower_native.zig`)**:
   - Build Vision / Audio encoders on `multimodal_native.zig` (`MmContext`) sharing the same `DmlxMetalRuntime`, executing the full encoder stack in one `MTLCommandBuffer`.

### Stage 2: Serving Protocol, Chat Template & Tool-Call Wiring
1. **Chat template, structured output & VTable lifecycle (`src/tokenizer/chat_template.zig`, `src/server/structured_output.zig`, `src/server/openai.zig`)**:
   - Register the template in `ChatTemplate.fromModelConfig` and declare EOS/EOT IDs on `LifecycleOps.stop_tokens` instead of adding `arch_name` branches to `src/server/state.zig`.
   - For multi-recipient or control-token outputs (e.g., Inkling2, Muse Glimmer `to=self`/`to=commentary`/`to=user`/`to=<tool>`), add a variant to `StructuredSplitter` so `/v1/chat/completions`, `/v1/responses`, and `/v1/messages` share one parser.
   - For multimodal vision models, add a `VisionBlockFormat` variant in `src/vision_prompt.zig`, enforce the model's patch budget (e.g., `MAX_VISION_PATCHES = 4096` for Muse Glimmer), and ensure template escaping preserves trusted media placeholder tokens.
   - Support unified reasoning controls (`reasoning_effort`, OpenRouter `reasoning.effort`, `chat_template_kwargs.reasoning_effort`/`reasoning_strength` via `openai.resolveReasoningEffort`) and pass `reasoning_content` through multi-turn history.
   - For full-duplex `/v1/realtime` models, implement `ModelVTable.realtime` (`RealtimeOps`) instead of adding concrete model pointers to `ServerState` or `RealtimeSession`.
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
Every production model, multimodal tower, and drafter in `dmlx` runs end-to-end on the **Zero-MLX Native Metal (`DmlxMetalRuntime`) + ANE** stack:

1. **Native Metal single-CB target verify & pair verify (`src/metal_infer/<arch>_verify.m`)**:
   - Fuse the entire verify pass (`L = 2..8` solo and `4 + 4 = 8` weight-shared pair) into a **single `MTLCommandBuffer`**, eliminating MLX graph/dispatch overhead.
   - Keep **one shared `MTLCommandQueue`** with zero cross-queue `MTLEvent`s (separate commit queues + events add DRAM contention and stall overhead).
   - **Q4 dense GEMMs**: Use `CT=2, NSG=4` (`16 cols/TG`, K-split) or `BN=32` `uint4` MMA for `M <= 8` (`CT=4` doubles register/TG-mem pressure; zero K-split starves 20-core occupancy). Fuse small QKV projections (`Q + K + V`) when buffer count stays compact, but never merge 4+ projections (`18+` buffers) into a single branchy verify kernel (increases register footprint and defeats concurrent encoder overlap). Keep 128-bit `vec<half, 8>` coalesced loads intact in `sg32`/`sg40` kernels (never split into `half4` or hoist 16-entry dequant arrays).
   - **Weight residency (`MTLResidencySet`)**: On macOS 15+, collect all static weight buffers into a single `MTLResidencySet`, call `commit` + `requestResidency`, attach to the shared `MTLCommandQueue`, and detach in `destroy`.
   - **Exact FP32 MMA SDPA (verify & prefill)**: For dense prefill causal GQA (`head_dim ∈ {128, 256}`, `gqa_ratio ∈ [1, 8]`, optional 2-segment prefix KV, optional output sigmoid gate, optional sliding window), **do not duplicate per-model FlashAttention kernels** — call the shared `dmlx_prefill_attn_encode` primitive (`src/metal_infer/metal_prefill_attn.h`). For model-specific dense split-K verify (`S <= 8`, `old_kv >= 256`, e.g., `q4_full_dense_tree_sdpa_split_mma`) or relative-bias block attention (`ink2_pf_rel_block_sdpa`), use software-pipelined `bfloat16_t` TG prefetch (`ks`/`vs`) + `simdgroup_matrix<float, 8, 8>` + register-only `simd_shuffle_xor`/`fast::exp2` online softmax (zero TG score round-trip; shares 1 cooperative K/V read across all GQA heads and `S` rows). Never use FP16 `simdgroup_matrix<half, 8, 8>` for `P@V` (`half(p)` rounding flips greedy tokens).
   - **MoE & mixed quantization**: Fuse `hc_combine + rmsnorm` into a single pass (`q4_moe_hc_combine_rmsnorm`). For Q4 multi-token speculative MoE verify (`S <= 8`), **always split sparse `cnt <= 2` experts onto QMV (`q4_moe_gu_qmv` + `q4_moe_down_qmv`) and dense `cnt >= 3` experts onto 8-row MMA (`q4_moe_gu_swiglu_sg8` + `q4_moe_down_sg8`) via 4-slot `indirect_args` (`gu_mma / dn_mma / gu_qmv / dn_qmv`)** — leaving `down` on MMA alone wastes 75–87.5% of matrix tiles on `cnt <= 2` experts (`+7%` decode loss on Qwen4). Defer extracting a shared `metal_moe_dispatch.h` until a second Q4 multi-token speculative MoE consumer lands (NVFP4/MXFP8 models like Inkling2 already specialize `nv == 1..4` QMV tiles internally).
   - **Fused Lazy GDN Fold (GDN / linear-attention models)**: Do not run `p_gdn_commit_ssm` in a separate `commit_tree` CB (`2 Reads + 1 Write` per round). Ping-pong `(k, v, bg/g/beta)` across 2 replay banks, defer the accepted-path SSM fold into the next `verify` kernel (`q4_gdn_wide_{chain,tree}_fused` / `q38_gdn_tree_dfs_rec_fused`) in registers (`1 Read + 1 Write` lower bound for both full and partial acceptance), match deferred slots by `ssm_state_ptr`, and flush any unconsumed/pending folds on `sync`, `prefill`, or double-commit.
   - **Concurrent `commit_tree` (solo only)**: Overlap independent per-layer KV/GDN/conv commits with a concurrent Metal compute encoder on solo rounds (keep serial encoder on pair rounds where shared scratch buffers require ordering).
   - **Native single-pass lossless sampler (`<arch>_native_sample_logits`)**: For models where MLX `accept_gpu` adds multi-millisecond overhead (e.g., Inkling2 `7.1 -> 0.3 ms`), lower the coupled keyed Gumbel-Max (`temperature`, `top_p`, `top_k`) sampler directly into the native Metal verify engine. Note: verify GPU DVFS behavior on dense models (e.g., Qwen3.8) when removing all MLX queue activity during decode.
   - **Sparse/QSA attention**: Reuse `block_k` across 8 heads/rows and register-cache top-k indices (`NSPLIT=8`, not `16`). Keep fine-grained 4-token sparse block reads L1-cached and barrier-free (adding per-block `threadgroup_barrier`s on 4-token blocks regresses 8K decode by `-14%`).
   - **Shared fused `lm_head` per-TG argmax (`src/metal_infer/metal_lmhead.{h,m}`)**: Do not duplicate per-model `*_qmm_lmhead_argmax` / `*_argmax_reduce_n` kernels. Call `dmlx_lmhead_encode_argmax_q4_g64` on greedy verify (`compute_argmax != 0`) to eliminate full `[L, V]` BF16/FP32 logit write+read traffic (strictly monotonic post-ops such as `tanh` softcap are omitted on greedy argmax and retained only on the `compute_argmax == 0` sampling path).
   - Expose `final_normed_bf16` (shared Metal buffer) so sampled rounds can lazily run `lm_head` without re-running the backbone, and gate `p_lm_s1/s2` behind `!inp->skip_argmax`.
   - Overlap async host/pread PLE prep (`ple_prep_cb`) with Layer 0 GPU execution when PLE/disk-backed tables are present.
   - **Shared GQA Decode FlashDecoding (`src/metal_infer/metal_gqa_decode.h` / `.m`)**: Do not hand-write per-model GQA decode attention kernels without KV head sharing or Split-K. Call `dmlx_gqa_decode_encode_bf16` (supports `head_dim ∈ {128, 256}`, `gqa_group ∈ 1..8`) or `dmlx_gqa_decode_encode_q8` (`head_dim = 128`, Hadamard+INT8 with fused inverse WHT128) so all Q heads in a GQA group share 1 cooperative KV load and saturate GPU cores at 2K–64K contexts.
   - **Deterministic small-batch MoE routing**: When a prefill MoE kernel branches between MMA and scalar/vector paths by tile size (e.g., `cnt >= 5` vs `cnt <= 4`), never scatter `rowmap` with non-deterministic `atomic_fetch_add` on small batches (`S < 64`); use deterministic ascending scatter so greedy `SELF=True` holds across runs.
   - **Build-cache note**: When modifying embedded MSL headers (`src/metal_infer/*_kernels.h`), edit/update the including `.m` file (Zig 0.16 content-hash cache ignores timestamp-only `touch`) and verify the new symbol with `strings ./zig-out/bin/dmlx | grep <symbol>`.
2. **Native Metal single-CB drafter (`src/metal_infer/dflash2_native.m`)**:
   - Run `observe_decode`, `observe_decode_pair` (weight-shared single-CB), `draft_front`, and `draft_front_pair` (`M = 16` weight-shared across Slot A + Slot B, compact `M_lm <= 8` head) entirely in Native Metal with zero-copy ring SDPA.
   - Share `MTLDevice`, `MTLCommandQueue`, and `lm_head` buffers from the native verify engine via `<arch>_native_get_shared_ctx` to avoid duplicate ~230 MB `lm_head` residency and cross-queue sync stalls.
   - Fuse QKV projections (`df2_qkv_qmm_k2048` / `_m16`), QK norm + RoPE (`df2_qk_norm_rope_fused`), and 3D `gid.z` 2-slot conv prepare/finish dispatches to minimize command-encoder launch count.
   - Keep host tree selection zero-alloc with lazy bf16 codebook reads (`selectTreeBestFirstHostDirect`, SIMD `@Vector(8, f32)` dot product) instead of eagerly gathering all `P * K` candidates per round.
3. **Prefill Tiering, Metal 4.0 MPP + ANE Offload (`src/metal_infer/<arch>_ane.m`, `ane_split.m`)**:
   - **Roofline-first**: Compute the chip's decode BW lower bound (`active_weight_bytes / real_dram_bw`) and prefill FLOP/BW lower bound before tuning. See [AGENT_E2E_OPTIMIZATION.md §5](AGENT_E2E_OPTIMIZATION.md#5-first-principles-apple-silicon-performance-playbook-roofline-driven-model-agnostic) for the complete model-agnostic playbook.
   - **Centralized hardware-adaptive chunking (`src/runtime_config.zig` + `src/metal_infer/metal_runtime.h`)**: Never hardcode per-model `PREFILL_CHUNK` or `PREFILL_GEMM64` knobs in individual runners. Call `runtime_config.prefillChunkSize()` (dense: `128` on `<=18 GB`, `256` on `>=24 GB`) or `runtime_config.prefillChunkSizeForMoe(num_experts)` (sparse MoE `num_experts >= 64`: `512` on `<=18 GB`, `1152` on `24–32 GB`, `2304` on `>=44 GB` matching symmetric `1152+1152` ANE buckets, clamped to `DMLX_MOE_PREFILL_MAX_CHUNK=2432`; override via `DMLX_PREFILL_CHUNK`), and query `dmlx_rt_prefill_gemm64_enabled()` + `runtime_config.anePrefillEnabled()`.
   - **Shared FP16 MMA prefill GEMM & mixed-quant MoE**: Route dense prefill projections (`B >= 16..48`) through `metal_prefill_gemm` (`dmlx_prefill_gemm_encode_q4_g64` / `_q4_g64_f16` / `_bf16`, `MTLMathModeFast`, `0x64006400u` `half2` dequant). For sparse MoE models with mixed quantization (e.g., Inkling-2 20 NVFP4 + 4 MXFP8 layers), provide `BM=64×BN=64, PAD=0` wide MMA kernels for **every** expert quantization format so no layer falls back to scalar decode kernels during prefill.
   - **Zero-MLX resident ANE prefill offload (`qwen4_ane.m`, `ane_split.m`)**: **Eagerly** initialize and compile resident ANE programs during runner `init()` (gated by `runtime_config.anePrefillEnabled()`) rather than lazily on the first long prompt, eliminating cold 10–20 s CoreML compile stalls from Request 1 TTFT. Overlap ANE projections with GPU work (concurrent 2-half `MTLDispatchTypeConcurrent` overlap on Qwen4/Muse Glimmer, shared-expert ANE overlapped with GPU MoE, `ane_qrg` overlapped with concurrent GPU `k/v_proj + sconv + next_messages`, `ane_out` overlapped with `commit_kv + block_append`), and always convert `DmlxAneSurf.stride` (bytes) to fp16 elements (`stride / 2`).
   - **Short & warm-suffix tier (`S <= 512..768`)**: Route short cold prompts and `<= 128`-token warm suffixes (at any context length, including `8K–32K+`) through single-CB native Metal chunked prefill with shared `dmlx_prefill_attn_encode` (exact FP32 MMA FlashAttention up to `16K` KV on Qwen4 before switching to scalar QSA split, plus Qwen3.8 and Qwen3-Omni; `ink2_pf_rel_block_sdpa` for relative-bias block attention).
   - **Why prefill-only for ANE**: Decode (`L = 1..8`) is DRAM-bandwidth bound on the same unified memory bus shared by GPU and ANE, and ANE int8 weights are 2× larger than 4-bit GPU weights — never offload small-batch decode to ANE.
   - **Loop/shared-layer bonus**: For Loop Transformers (e.g., Inkling2 physical layers `4..19` visited 2–3× per prefill), cache/reuse the requantized int8 weights across visits. Keep ANE engines resident across requests.
   - **Use default OS Metal language version**: Pass `lang_ver = 0` to `dmlx_compile_library` (never pin older `MTLLanguageVersion3_1` on macOS 26) and allocate GPU-only prefill scratch buffers with `MTLResourceStorageModePrivate`.
4. **Long-Context (2K–32K+) & Drafter Prefix Snapshots**:
   - Remove 4K caps (`mtp_serial_max_prompt >= 32768`, drafter tap/KV caches `>= 16384`), scan all prefill chunks for `<|im_end|>`/`<|end_message|>` until `!sys_snapped`, and snapshot the full drafter KV ring (e.g., 5-layer DFlash2 `ring_k/v`) inside prefix slots (`0.15 ms` memcpy restore) rather than truncated tap rows.
   - **Pluggable Native Metal KV Compression & Dynamic Growth (`metal_kv_cache.h` + `metal_kv_kernels.h`)**: Do not leave KV quantization only in the MLX graph layer or duplicate fixed-size shadow KV banks. All native engines must use `metal_kv_cache.h` (`DmlxKvLayer` for `BF16` / `Q8_GS32` / `Q4_GS32` and `DmlxKvHadamardBank` for `DMLX_KV_HADAMARD_Q8`) starting at compact capacity (`2K–4K`) and calling `dmlx_kv_ensure_capacity` / `dmlx_kv_hadamard_bank_ensure_capacity` on demand to double up to `max_position_embeddings` (updating `MTLResidencySet` on macOS 15+). When using `DmlxKvHadamardBank`, embed a monotonic `uint64_t state_epoch` inside the authoritative KV state struct (incremented in `reset()` / `clear()` / `restore()`) and pass it to `dmlx_kv_hadamard_bank_sync_layer` so cache invalidation is automatic without per-model manual `reset_kv_q8` calls. For `DMLX_KV_Q8_GS32` FullAttn prefill, stage via `dmlx_kv_dequant_q8_to_bf16` into `dmlx_prefill_attn_encode`. Resolve default KV bits via `runtime_config.defaultKvQuantBits()` (`--kv-quant` > `DMLX_KV_QUANT` > `DMLX_KV_Q8` > `q8`) and wire `LifecycleOps.configureKvQuant` so `dmlx serve` and standalone native runners share one policy source of truth.
   - **Post-Norm + Residual + Next-Norm Fusion**: For architectures with both pre- and post-sublayer RMSNorms (e.g., Muse Glimmer 1.5), fuse `post_norm + residual_add + next_sublayer_norm` (and `final_norm` on the last layer) into one dispatch (`muse_post_norm_add_next_norm`), halving norm dispatches and intermediate residual HBM traffic.
   - **Native Metal Hadamard + INT8 KV Compression**: For models using per-head-token INT8 with Walsh-Hadamard rotation (`wht128_tg` / `wht256_tg`, self-inverse $H^T = H$), see `src/metal_infer/qwen3_omni_verify_kernels.h` (`49.2%` KV reduction at `head_dim=128`, toggle via `DMLX_KV_Q8=1/0`).
   - Support 8-bit or 4-bit KV slabs (`--kv-quant q4_gs32` / `--kv-quant q8` / `DMLX_MUSE_KV_STORAGE=q4_gs32_zpf16`) so 128K–1M contexts fit cleanly in 32–48 GB unified memory.
5. **Zero-MLX Continuous Batching (`NativeBatchOps`) & Cross-Model Rollout**:
   - Wire `NativeDecodeOps.batch` (`prefillSlot`, weight-shared `prefillBatch`, `stepBatchSpeculative`, `releaseSlot`) on **every** Zero-MLX native model adapter (`Qwen4`, `Qwen3.8`, `Inkling-2`, `Qwen3-Omni`, and all future native engines) — never leave concurrent requests serialized on solo `forward`/`stepSpeculative`.
   - Share all dense/HC/MoE/LM-head weight reads across `2..4` concurrent slots in both short-prompt `prefill_batch` (contiguous last-row blit into single `lm_head`) and `verify_tree_batch` (keep `B=2` on `S<=8` `sg8`, `B=3` on `S<=15`, `B=4` on `S<=16`), and pre-warm extra batch slots at startup.
   - Any reusable kernel fusion or scheduling win validated on one model (e.g., `df2_conv_finish_add_rmsnorm`, `round_nodes=7` full `sg8` tile fill, early async `observeTap` overlap) must be propagated across all applicable Zero-MLX models in the same campaign.
6. **Shared Adaptive Calibration, Tri-Engine Offload & Low-Memory SSD MoE**:
   - **Cost-aware calibration (`NativeSpecPlanner.initWithCalibration` in `src/models/common/native_speculative.zig`)**: Embeds `NativeCalibration` directly inside `NativeSpecPlanner` so any model using `stepTree()` (Muse Glimmer 1.5, Qwen3-Omni, and future runners) automatically persists per-(hardware, model) verify cost (`c0 + c1*L` OLS fit) and acceptance priors to `~/.cache/dmlx/calibration/<hw>__<model>.json` with 2-round anti-lock probing (also wired into Qwen4, Inkling-2, and Qwen3.8).
   - **CPU Accelerate SME/AMX helper (`src/metal_infer/cpu_sme.h` + `metal_prefill_gemm.{h,m}`)**: Shared Q4_G64 dequant + `cblas_sgemm` helper (`dmlx_sme_q4_g64_gemm_cols_to_bf16`) plus concurrent Metal GPU + CPU SME column-split prefill GEMM (`dmlx_prefill_gemm_encode_q4_g64_strided`, `dmlx_prefill_gemm_run_q4_g64_hybrid`) for tri-engine prefill offload.
   - **Low-memory (16–24 GB) SSD Streaming MoE (`src/models/common/lrfu_expert_cache.zig`, `expert_pread.zig`, `expert_stream.zig`)**: Enable fixed-slot 2 MB-aligned LRFU protected cache via `DMLX_MOE_CACHE_MB` (or `cache_budget_mb`), overlapping asynchronous `submitReads`/`waitReads` for `missing` experts with Metal compute on `resident` experts in the same layer, and trimming cold prefill pages via `madvise(MADV_DONTNEED)` on Prefill -> Decode transition (`DMLX_MOE_DECODE_KEEP_SLOTS`).
   - **Vision Encoder CoreAI ANE Offload (`VitAneBackend.applyMlp` in `src/vision/vit_ane.zig`, `src/metal_infer/vit_ane.{h,m}`)**: Auto-detects Apple Silicon generation (`M1/M2 -> Mode 0`, `M3–M5 -> Mode 1`, `M6+ -> Mode 2`) via `machdep.cpu.brand_string` and compiles a fused ANE MIL 1.3 MLP subgraph (`DmlxVitAneMlp`: `fc1 + b1 -> gelu_tanh/silu -> fc2` keeping intermediate activations inside ANE SRAM, halving IOSurface round-trips and ANE dispatches vs separate `fc1`/`fc2`) shared across `QwenVitNative` and `MuseGlimmerVisionNative` (`DMLX_VIT_ANE=1`), with transparent fallback to Metal GPU (`MmContext`).

---

## 2. Mandatory Verification Gate Before Merging

1. **Formatting & Unit Tests**: `zig fmt --check` and `zig build test` (all pass, zero regressions).
2. **Kernel Tests** (if any `.m` / `.metal` file changed): `bash scripts/run_kernel_tests.sh`.
3. **Unified Zero-MLX Regression Gate**: Run `caffeinate -i python3 scripts/verify_native_matrix.py` across all local flagship models; enforces 3-round greedy determinism (`SELF=True`), 2K/8K Prefill & Decode throughput, and 8K-vs-short decode retention (`>= 0.45`).
4. **Greedy Throughput & Prefill Parity**: `make benchmark` (2K/8K prefill + 4-case decode GMean + Peak RSS).
5. **Long-Context Dual-Needle Recall & Warm-Suffix Gate**: Verify exact recall of both `PRIMARY_KEY` (token `~10`, Half A) and `SECONDARY_KEY` (token `N - 20`, Half B) at **2K and 8K+** on both cold and warm-suffix prefix-hit requests, confirming full drafter acceptance (no ring truncation or `CopyIndex` `sg64` spikes).
6. **Coding Agent E2E Matrix**: Run `benchmarks/pi_agent_bench/run_pi_bench.py` on both `--harness pi` and `--harness codex` (`--thinking low`), verify `4/4` pass rate, multi-turn + system-prompt PrefixCache hits, and zero `503` memory-guard rejections.

---

## 3. Cross-Model Capability Matrix (Flagship Zero-MLX Models)

Track every shared optimization here so new models and follow-up campaigns do not drift silently:

| Capability | Qwen4-35B-A3B | Qwen3.8-27B | Inkling-2-Mini | Muse-Glimmer-30B | Shared Source of Truth |
| --- | --- | --- | --- | --- | --- |
| Exact Prefix Cache (`>=32 tok`, multi-slot) | Yes | Yes | Yes | Yes | Per-model `native_prefix.zig` pattern |
| Wide Copy Window (`W=16`, `DualSam >= 12`) | Yes (`332 tok/s` edit) | Yes (`MAX_L=16` sg16 + FlashAttn) | Yes (`DualSam == 15`, `~180–198 tok/s` copy) | Yes | `NativeSpecPlanner.queryWideBypass` + `NativeBatchOps` `[][16]u32` |
| Coupled Keyed Gumbel-Max Sampled Drafting | Yes | DSpine independent path | Yes | Pending (greedy tree only) | `draft_tree.zig` + `verifySampledTokenKeyed` |
| BF16 GDN SSM State (FP32 inner recurrence) | Yes (30 layers) | Yes (48 layers) | N/A (no GDN) | N/A (no GDN) | `qwen4_verify.m` / `qwen38_verify.m` |
| Single-CB GPU-Chained Accept + Commit | Yes (`332 tok/s` edit) | Yes (`76.6 tok/s` code) | Yes (`60.7 tok/s` text) | Pending | `q4_tree_accept_gpu` / `q38_tree_accept_gpu` / `ink2_tree_accept_gpu` |
| Native Continuous Batching (`NativeBatchOps`) | Yes (`B<=4`) | Yes (`B<=2`) | Yes (`B<=4`) | Yes (`B<=2`) | `src/generation.zig` + `src/engine/engine_loop.zig` |

---

## 4. Verified Negative-Result Invariants (Do Not Re-Try)

Measured boundaries on Apple M4 Pro (48 GB, 273 GB/s). Keep these constraints unless hardware bandwidth or quantization bit-width changes fundamentally:

1. **Keep `B=2` pair verify at `S=8` (`3+3` nodes), not `S=10` (`4+4` nodes)**: Even with all `S=9..16` kernels rewritten to native BF16 MMA (`<=2` accumulators), `S=10` raises unique active MoE experts by ~24% for ~10% more accepted tokens, dropping Qwen4 `batch2` from `191.97` to `167.02 tok/s`. Asymmetric `4+2`/`2+4` splits (`186.14`) and `max_ch=1` pure chains (`175.94`) also lose to symmetric `3+3` with `max_ch=4`.
2. **Keep GDN SSM recurrent state in BF16 (with FP32 inner recurrence), never symmetric INT8**: Compressing Qwen4's 30-layer GDN SSM state to per-row symmetric INT8 breaks greedy `self_parity` (`0`) and drops `text_t0` from `129` to `108 tok/s`. BF16 halves DRAM traffic (`2x` smaller than FP32) with zero parity loss.
3. **Keep Inkling-2-Mini DFlash2 at Q8 (`draft_bits=8`) with `L=5, max_ch=4`**: Quantizing Inkling-2-Mini's DFlash2 drafter to Q4 drops `code_t0` by `-17%` (`72.53 -> 60.09 tok/s`).
4. **Do not use 3+1 Bit-Plane Branch-and-Bound `lm_head` on 4-bit weights**: On 4-bit Qwen4 `lm_head`, 3+1 pruning skips `99.89%` of rows (`268/248,320`) with exact parity, but unaligned 3-bit two-load/shift unpacking in the MMA inner loop costs more than the 25% bandwidth saved (`-3.8%` net). Bit-plane `lm_head` pruning only pays off on 6-bit or 8-bit `lm_head` weights.
5. **Keep `gemm64` prefill thresholds above short-prompt crossover (`S >= 128` for QMM / `S >= 256` for HC/router)**: Lowering `gemm64` or `p_full_dense_sdpa_split_mma` (`old_kv >= 256`) thresholds regresses short-prompt TTFT and decode (`-3.9%`).
6. **Keep DFlash2 `min_draft_prob` disabled on Qwen4 and Muse-Glimmer-30B (enable `0.10` only on Inkling-2-Mini)**: On Inkling-2-Mini (52 loop visits, linear MoE verify cost), `min_draft_prob=0.10` improves `text_t0` by `+1.7%–2.4%` (`parity=True`). On Muse-Glimmer-30B, `0.10` over-prunes to 1–2 tokens and drops `code_t0` from `45.44` to `21.32 tok/s` (`-53%`) and `text_t0` from `29.94` to `19.65 tok/s` (`-34%`).
