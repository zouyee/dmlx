# New Model Adaptation Guide for `dmlx`

This guide is the engineering blueprint for bringing up a new LLM / VLM architecture (dense, MoE, hybrid GDN/linear-attention, MLA, or speculative drafter) on Apple Silicon inside `dmlx`.

Read this together with [docs/AGENT_E2E_OPTIMIZATION.md](AGENT_E2E_OPTIMIZATION.md) before writing code.

---

## 0. Shared Zero-MLX Primitives (Reuse First)

`dmlx` uses **pure-Zig Metal/ANE orchestration over 4 thin Apple-framework Objective-C leaf shims (`metal_shim.m`, `ane_shim.m`, `imageio_decode.m`, `macos_tts.m`) and standalone `.metal` shaders** (`0` `.c` files, **zero MLX dependency**) across all text, MoE, multimodal, and speculative paths. Reuse the shared building blocks below before writing model-specific kernels or orchestration code:

| Layer | File(s) | What It Provides |
| --- | --- | --- |
| Thin Apple shims & shader table | `src/metal_infer/metal_shim.{h,m,zig}`, `src/metal_infer/ane_shim.{h,m,zig}`, `src/metal_infer/shaders.zig`, `src/metal_infer/shaders/*.metal` | Thin ARC C-ABI shims (`metal_shim` with single-FFI `dmlx_mtl_enc_dispatch_batch`, shared events, ICB, residency sets; `ane_shim` with multi-procedure discovery and event-driven async eval) plus 21 standalone pure-ASCII `.metal` shaders embedded via Zig `@embedFile` and checked by `zig build check-shaders` |
| Declarative graph engine & generic adapter | `src/models/common/{graph_engine,generic_runner,native_adapter,native_weights,prefix_store,unified_drafter}.zig`, `src/models/generic/adapter.zig`, `src/metal_infer/shaders/graph_ops.metal` | Zero-ObjC `ModelRecipe`/`LayerRecipe`/`CustomOpDesc` engine (`DmlxGraphEngine` + `GenericNativeRunner`) and comptime `NativeModelAdapter` (used by all 7 native adapters + standard `Llama`/`Mistral`/`Qwen2`/`Qwen3`/`Gemma2`/`Gemma3`/`GenericGguf` models in `<300` lines of Zig and `0` lines of `.m`) |
| Multi-format zero-conversion `TensorStore` | `src/native_loader/{safetensors,gguf,tensor_store}.zig` | Unified `TensorStore` + `DequantPolicy` supporting Safetensors (`BF16`/`F16`/`F32`, MLX `Q4`/`Q8`, HF `FP8 E4M3`/`E5M2`, `NVFP4 g16`, `MXFP4 g32`) and pure-Zig GGUF v2/v3 (`F32`/`F16`/`BF16`/`Q8_0`/`Q4_0`/`Q4_K`/`Q6_K`/`IQ4_NL`/`Q2_K`) via `FdPool` (`F_NOCACHE` `pread`) |
| Metal runtime, shared orchestration & binary cache | `src/metal_infer/metal_runtime.zig`, `src/metal_infer/verify_common.zig`, `src/metal_infer/metal_common.h` | Pure-Zig `DmlxMetalRuntime` (`MTLDevice`, `MTLCommandQueue`, `MTLResidencySet` heartbeat, RAM budget guard, 16 KiB aligned `DmlxBuf`, async blit clear), shared `verify_common.zig` (`BufSlice`, `Q4Buf`, `CachedBufSlice`, `ResidencyList`), `dmlx_compile_library` with `MTLBinaryArchive` disk caching under `~/.cache/dmlx` (SHA-keyed) and UTF-8 `stringWithUTF8String:` source compilation, `DMLX_PREFILL_MAX_CHUNK=256`, `DMLX_MOE_PREFILL_MAX_CHUNK=2432` |
| Adaptive hardware policy | `src/runtime_config.zig` | Single source of truth for Apple Silicon RAM, bandwidth-tier, ANE, and Metal 4 NAX/MPP policies: `detectBandwidthTier` (`.low` 100-170 GB/s base Macs cap default draft nodes at `4`; `.mid`/`.high` Pro/Max/Ultra keep `7`), `prefillChunkSizeForDevice` / `prefillChunkSizeForMoe`, `aneEnabledForModel` (disables ANE on sparse MoE `num_experts >= 64` on Apple NAX hardware; override `DMLX_ANE=0\|1`), `denseAneMinChunk` (`512` on NAX), `resolveDenseAneInter` (maximizes 2560-aligned ANE channels up to `20480`; override `DMLX_ANE_GPU_INTER`), `metalMppPolicy` (`DMLX_METAL_MPP=0\|1`), `metalAttnMppEnabled` (all `head_dim` on NAX; `head_dim >= 256` on non-NAX Metal 4; override `DMLX_METAL_ATTN_MPP=0\|1`), `L2_PREFIX_MIN_TOKENS` (`1024`), `DMLX_PREFIX_L2` / `DMLX_PREFIX_CACHE_MB` / `DMLX_PREFIX_CACHE_ENTRIES` (`0` disables L1+L2), `defaultKvQuantBits`, `specMaxBatchSlots`, `specBatchNodes`, `wiredLimit`, `metalTimeoutMs` |
| Shared Q4/BF16 GEMM & fused MLP | `src/metal_infer/metal_prefill_gemm.zig`, `src/metal_infer/shaders/metal_prefill_gemm{,_mpp}.metal` | Unified pure-Zig `DmlxPrefillGemm` covering all `M >= 1`: `M=1..8` (`BM8 BN32`), `M=9..16` (`BM16 BN32` reads-first), `M=17..32` zero-barrier SG1 double-buffered Metal 4 MPP (`BM32`), `M>=33` MPP (`BM48`/`BM64` + Split-K for `K > 4096`) + grouped MoE MPP with fused SwiGLU/GeGLU epilogue, `dmlx_prefill_gemm_encode_q4_g64_kstrided`, fused `swiglu`/`geglu`, and GPU+CPU SME hybrid column split |
| Shared prefill FlashAttention | `src/metal_infer/metal_prefill_attn.zig`, `src/metal_infer/shaders/metal_prefill_attn{,_mpp}.metal` | Unified causal GQA FlashAttention (`dmlx_prefill_attn_encode`) combining Metal 3.1 exact FP32-MMA (`BQ=8xBK=16`) and isolated Metal 4 MPP (`mpp::tensor_ops::matmul2d`, gated by `metalAttnMppEnabled`), supporting `head_dim in {128, 256, 512}`, `gqa_ratio in [1, 32]`, BF16 and native `Q8_GS32` KV (`kv_is_q8`, online threadgroup dequant), 2-segment prefix KV slab, optional output sigmoid gate, sliding window, explicit `attn_scale` (e.g. `1.0` for Gemma 4), `bidir_group_ids`, and `bf16`/`f16` output |
| Shared GQA decode FlashDecoding | `src/metal_infer/metal_gqa_decode.zig`, `src/metal_infer/shaders/metal_gqa_decode.metal` | KV-head-sharing Split-K FlashDecoding (`dmlx_gqa_decode_encode_bf16`) for `head_dim in {128, 256}`, `gqa_group in [1, 8]` |
| 2-tier single-copy KV cache | `src/metal_infer/metal_kv_cache.zig`, `src/metal_infer/paged_kv_pool.zig`, `src/metal_infer/nvme_kv_tier.zig`, `src/metal_infer/shaders/metal_kv_kernels.metal` | Tier 1 single-copy `KvLayer` (`bf16`, `q8_gs32`, `q4_gs32`, O(1) fixed-cap sliding-window ring buffers, register-resident `float4` FlashDecoding for `head_dim in {128, 256, 512}`) + Tier 2 single-copy `PagedKvStore` (16-token paged `hadamard_q8`, DC-Box + 2-level Super-Box sparse index, shared tiled/MPP SDPA, `NvmeKvTier` L2 APFS `clonefile` snapshots and Mode B cold spillover) |
| Shared fused LM-head argmax & sampler | `src/metal_infer/metal_lmhead.zig`, `src/metal_infer/shaders/metal_lmhead.metal` | `DmlxLmHead` (`dmlx_lmhead_encode_argmax_q4_g64`, `dmlx_lmhead_encode_sample_q4_g64`, `dmlx_lmhead_encode_argmax_q8_bitplane`) fusing Q4_G64 `lm_head` (`M=1..16` single weight read) + optional `final_logit_softcap` + per-shard Top-K + unified heterogeneous per-row GPU sampling (`DmlxRowSampleParams`) and lossless 4+4 byte-aligned bit-plane pruning for Q8 `lm_head` |
| Generic resident ANE FFN | `src/metal_infer/ane_split.zig` (`DmlxAneFfn`), `src/metal_infer/qwen4_ane.zig`, `src/metal_infer/shaders/{ane_split,qwen4_ane}.metal` | Pure-Zig parameterized W8A8 resident ANE gated FFN (`ane_split_create_dims_strided_act`) for any `hidden % 256 == 0 (<= 10240)` and `inter % 512 == 0 (<= 20480)`, generating MIL dynamically at init (`mil == null`), plus pure-Zig `qwen4_ane.zig` resident projection & shared-expert ANE engines over `ane_shim` + `metal_shim` |
| Multimodal encoder | `src/metal_infer/multimodal_native.zig`, `src/metal_infer/vit_ane.zig`, `src/vision/vit_ane.zig` | Single-CB pure-Zig Metal encoder (`DmlxMmCtx` on `DmlxMetalRuntime`) for Vision & Audio towers plus pure-Zig ANE ViT MLP offload (`vit_ane.zig` over `ane_shim`) |
| Speculative planning & DFlash2 | `src/models/common/native_speculative.zig`, `src/models/common/draft_tree.zig`, `src/models/common/native_calibration.zig`, `src/metal_infer/dflash2_native.zig` | Model-agnostic `NativeSpecPlanner` (`DualSam` wide copy bypass up to `W=32` / 31 drafts + `AdaptiveDraftController` + disk-persisted OLS `NativeCalibration` + `shouldPairBatch` gate), `DFlash2Config`, and pure-Zig zero-MLX `dflash2_native` (with single-CB GPU-chained `verify -> accept -> commit -> observe -> draft` and `B=1..16` + Chunked-Prefill interleaving) |
| Prefix cache & streaming MoE | `src/models/common/{prefix_slot_table,prefix_store,lrfu_expert_cache,expert_residency,streaming_moe}.zig` | Byte-budgeted LRU `PrefixStore` with system-RAM-adaptive budgets, plus `StreamingMoeExecutor` + zero-alloc `ExpertIoPool` (2 MB-aligned LRFU SSD expert cache with resident-router draft-guided async `pread` prefetch and `MADV_DONTNEED` prefill reclamation) |
| Tokenizer, chat & output protocols | `src/tokenizer/{bpe,pre_tokenizer,chat_template}.zig`, `src/tool_calling.zig`, `src/server/structured_output.zig`, `src/vision_prompt.zig`, `src/generation.zig` | `O(n log n)` min-heap BPE merge, SentencePiece/Metaspace (`\u{2581}`) + `byte_fallback` (`<0xNN>`), `StopProtocol` (`stop_tokens`, `tool_protocol` including `.inkling_channel`, `.muse_channel`, `.gemma4_channel`), unified `StructuredSplitter`, and `VisionBlockFormat` placeholder expansion |
| VTable & routing | `src/generation.zig`, `src/model_registry.zig`, `src/models/common/native_adapter.zig`, `src/models/<arch>/adapter.zig` | Single comptime `NativeModelAdapter` wrapping `NativeDecodeOps` (`reset`, `forward`, `stepSpeculative`, `stepSpeculativeSampled`, `batch`), `LifecycleOps` (`internal_cache`, `configureKvQuant`, `configureSpeculative`, `stop_protocol`), and optional `VisionOps` |

---

## 1. End-to-End Bring-Up Sequence (Pure-Zig Zero-MLX)

Choose the lightest integration tier that matches the target architecture (never write custom Metal kernels or `.m` files when an existing tier suffices):

| Tier | When to Use | Files Touched |
| --- | --- | --- |
| **Tier 1: Zero-Kernel Declarative (`DmlxGraphEngine`)** | Standard GQA/Dense Transformers (`Llama`, `Mistral`, `Qwen2`, `Qwen3`, `Gemma2`, `Gemma3`, or community `.gguf` v2/v3 checkpoints) | `src/models/generic/adapter.zig` (or `<300` lines of Zig describing `ModelRecipe` + `[]LayerRecipe` over `GenericNativeRunner` + `TensorStore` + `NativeModelAdapter`) |
| **Tier 2: Declarative + `CustomOpDesc`** | Standard Transformer backbone with 1–2 custom layer ops (e.g., custom activation, norm, or gating) | `ModelRecipe` + custom `CustomOpDesc` hook + small pure-ASCII kernel in `shaders/graph_ops.metal` |
| **Tier 3: Dedicated Pure-Zig Single-CB Engine** | Flagship architectures with custom recurrence/hybrid/MoE layouts (GDN, MLA, PLE, or custom 2-half ANE-overlapped prefill) | `src/metal_infer/<arch>_verify.zig` + `src/metal_infer/shaders/<arch>_verify.metal` + `src/models/<arch>/{config,native_runner,adapter}.zig` (`0` `.m`/`.c` files) |

Bring up every Tier 3 flagship model in **4 incremental, verifiable stages** directly on `DmlxMetalRuntime`:

### Stage 1: Tokenizer, Protocols & Toy-Tensor Native Engine
1. **Tokenizer & chat template verification first (before writing Metal)**:
   - Verify tokenizer parity against HuggingFace `AutoTokenizer` across ASCII, CJK, whitespace/newlines, code blocks, special control tokens, and byte-fallback UTF-8 sequences.
   - If the model uses SentencePiece/Metaspace (`▁`) or `byte_fallback`, wire `pre_tokenizer.zig` and `bpe.zig` directly (avoid `O(n^2)` merge scans; `bpe.zig` already uses an `O(n log n)` heap merge).
   - Register the chat template in `src/tokenizer/chat_template.zig`, tool-call parser in `src/tool_calling.zig`, and streaming/non-streaming splitter in `src/server/structured_output.zig` so `/v1/chat/completions`, `/v1/responses`, and `/v1/messages` share one implementation.
   - Declare `StopProtocol` (`stop_tokens`, `tool_protocol`, `tool_call_end_token`) in `src/models/<arch>/adapter.zig`. Include every non-terminal tool-call stop token (e.g., Muse `<|eom|>`, Gemma 4 `<|tool_response>`) so the server halts immediately after emitting a tool call instead of hallucinating tool responses. Register the adapter in `src/tests/p0_invariants_tests.zig`.
2. **Architecture detection & parallel zero-MLX weight loader (`src/models/<arch>/{config,native_runner,adapter}.zig`, `src/model_registry.zig`)**:
   - Parse `config.json` (`architectures`, `model_type`, `text_config`, `vision_config`, `quantization`, `tie_word_embeddings`, per-layer schedules, per-layer RoPE/partial rotary factors).
   - Load shards via `native_loader/safetensors.zig` (`buildIndex` + `FdPool`) into `DmlxMetalRuntime.allocBuf` using 4-thread parallel layer loading (`std.Thread.spawn`).
   - Support Q4_G64 weights (`weight`/`scales`/`biases`) and optional BF16/F32 weight views (required for toy-tensor CI tests and unquantized projections).
   - For tied embeddings (`tie_word_embeddings = true`), reuse the Q4 `embed_tokens` buffer directly as `lm_head` without duplicating memory.
   - For huge embedding/PLE tables (e.g., Qwen4 11.5 GB PLE), stream rows via `pread` to keep idle RSS low.
3. **Single-CB Native Metal engine (`src/metal_infer/<arch>_verify.zig` + `src/metal_infer/shaders/<arch>_verify.metal`)**:
   - Accept the caller's `DmlxMetalRuntime` (`dmlx_rt_device` / `dmlx_rt_queue`); never call `dmlx_mtl_create_default_device()` when a shared runtime is supplied.
   - Register every new `.metal` shader in `src/metal_infer/shaders.zig` (`all_shaders` + export getter) so `zig build check-shaders` and `p0_invariants_tests.zig` automatically validate ASCII purity and offline `xcrun metal` syntax; register any C-ABI exports in `src/metal_infer/shared_ops_exports.zig`.
   - Compile embedded MSL via `metal_shim.compileLibrary` (or `metal_kv_cache.compileLibrary`) with `stringWithUTF8String:` and pure ASCII `.metal` source.
   - Reuse `verify_common.zig`, `metal_prefill_gemm.zig`, `metal_prefill_attn.zig`, `metal_kv_cache.zig`, and `metal_lmhead.zig` instead of rewriting dense GEMM, prefill FlashAttention, KV quantization, or greedy argmax kernels.
   - Add a self-contained **toy-safetensors unit test** in `native_runner.zig` (registered in `src/tests.zig` and `src/native_tests.zig`) verifying deterministic forward + reset + KV growth with zero external weights.
4. **Multimodal towers (`src/models/<arch>/vision_native.zig` or `src/vision/`)**:
   - Build Vision / Audio encoders on `DmlxMmCtx` (`multimodal_native.zig`) sharing the runner's `DmlxMetalRuntime` in a single `MTLCommandBuffer`.
   - Load vision tower weights **lazily on the first image request** (`ensureVisionLocked`) so text-only serving pays zero extra startup time and zero idle RAM.
   - Wire `VisionBlockFormat` in `src/vision_prompt.zig` and pass `bidir_group_ids` to `dmlx_prefill_attn_encode` when the model uses bidirectional attention inside image token spans (e.g., Gemma 4).

### Stage 2: Exact Greedy Parity, Prefix Cache & Multi-Turn Serving
1. **Verify exact greedy parity (`temperature = 0.0`) vs upstream reference BEFORE tuning speed**:
   - Test at least 4 prompts: short factual, multi-line code generation (64+ tokens), thinking/reasoning mode (`enable_thinking=true`), and vision image input (when multimodal).
   - Confirm byte-for-byte identity between base decode (`--speculative-mtp 0`), speculative decode (`--speculative-mtp 7`), and reference (`mlx_vlm` / `mlx_lm` / HF). If any token diverges, log top-1/top-2 logit margin (`classify_logit_margin`) to separate genuine kernel bugs from floating-point near-ties.
2. **Host-memory `PrefixCache` (`src/models/common/prefix_slot_table.zig`)**:
   - Embed `PrefixCache(PrefixSlot, max_slots).initDefault()` inside the runner, covering **all** mutable states (full-attention KV slabs, sliding-window ring buffers, GDN/SSM recurrent states, and drafter KV rings).
   - Pin reusable system-turn checkpoints via `findSystemTurnBoundary` — **require at least one completed turn separator** so single-turn prompts are never split into `prompt + 8`.
   - **Eviction guard for large sliding-window models**: When a single snapshot exceeds `max_bytes / 2` (for example, Gemma 4 31B's 50 BF16 sliding-window layers + 10 Q8 full layers + DFlash2 ring ≈ `1,059 MiB` under a `1,536 MiB` 48 GB budget), skip saving a full-prompt snapshot that differs from a freshly stored system checkpoint by `<= 64` tokens (`sys_checkpoint > 0 && tokens.len - sys_checkpoint <= 64 && total_bytes * 2 > max_bytes`). Without this guard, saving the full prompt immediately evicts the reusable system checkpoint.
   - Save prefix snapshots off the TTFT critical path when possible (or strictly after emitting the first token).
3. **OpenAI, Responses & Anthropic API parity**:
   - Verify `/v1/chat/completions` (streaming + non-streaming + tool calls + `usage`), `/v1/responses`, `/v1/messages`, and `/metrics` (MTP/DFlash2 counters).

### Stage 3: Speculative Decoding (DFlash2 / MTP / Dual-SAM)
1. **Auto-discovery & `NativeSpecPlanner`**:
   - Wire drafter discovery in `src/model_registry.zig` (`resolveDrafterDir`) plus explicit env override (`DMLX_<ARCH>_DFLASH2_DIR` / `DMLX_<ARCH>_MTP_DIR`).
   - Embed `NativeSpecPlanner.initWithCalibration(allocator, 7, model_path)` for automatic `DualSam` zero-weight wide copy (`W = 16`, up to 15 drafts on confirmed repeat streaks `>= 12`), online `AdaptiveDraftController`, and disk-persisted OLS `NativeCalibration`.
   - Report every speculative round to `/metrics` via `metrics.addMtpRound(drafts, accepted, verify_us)` so acceptance length and verify cost are observable without guesswork.
2. **HF `speculators` DFlash2 contract (critical when adapting new RedHatAI / vLLM drafters)**:
   - `DFlash2Config.parse` supports both legacy `dflash_config` checkpoints and HF `speculators` checkpoints (`speculators_model_type == "dflash2"`, `transformer_layer_config`, `aux_hidden_state_layer_ids`).
   - Check three invariants whenever bringing up a `speculators` DFlash2 checkpoint:
     1. **1-indexed tap shift**: `aux_hidden_state_layer_ids` indexes the hidden state **entering** `layers[id]` (= post-layer output of `layers[id - 1]`). `DFlash2Config.is_speculators == true` marks this schema so post-layer tap capture shifts each ID by `-1` automatically.
     2. **Unscaled drafter embeddings**: Standalone Qwen3-backbone `speculators` drafters embed tokens with unscaled `embed_tokens.weight` (`embed_scale = 1.0`), even when the target model scales embeddings by `sqrt(H)` (e.g., Gemma 4 `sqrt(5376) = 73.32`).
     3. **Drafter logit softcap**: Set `final_logit_softcap = 0.0` on the drafter unless `config.json` explicitly specifies one (applying target `30.0` softcap to Gemma 4's drafter degraded `avg_draft` from `4.32` to `4.03`).
   - When the target has tied Q4 embeddings, set `embed_tied_q4 = 1` on `DFlash2ModelDesc` so the drafter gathers and dequantizes rows directly from `lm_head` Q4_G64 with zero extra RAM.
3. **Both greedy AND sampled (`temperature > 0`) paths**:
   - Wire `stepSpeculative` (greedy) and `stepSpeculativeSampled` (`temperature > 0`).
   - Use Coupled Keyed Gumbel-Max (`draftTreeSampled` + `verifySampledTokenKeyed`) for multi-branch tree verification (`max_children = 4`), and exact 1-hot rejection (`verifySampledChain`) for branchless linear chains (`children = 1`, e.g., Muse-Glimmer).
   - Always pass `lm_head` skip gating (`compute_argmax` vs full logits) so `lm_head` is never computed twice on sampled rounds.

### Stage 4: Apple Silicon Performance Engineering (Roofline-Driven)
Compute the chip's decode bandwidth floor (`active_weight_bytes / real_dram_bw`) and prefill FLOP/BW floor before writing custom kernels (see [AGENT_E2E_OPTIMIZATION.md §5](AGENT_E2E_OPTIMIZATION.md#5-first-principles-apple-silicon-performance-playbook-roofline-driven-model-agnostic)):

1. **Single-CB Target Verify & FP16 Normalized Activations**:
   - Fuse the entire verify pass (`L = 1..16` solo, `B = 2` pair) into **one `MTLCommandBuffer`** on one shared `MTLCommandQueue` with `MTLResidencySet` weight pinning (macOS 15+).
   - Keep residual streams (`b_h`) in FP32 when architectures rely on large residual magnitudes or softcapping (e.g., Gemma 4), and cast normalized layer activations to **FP16** (`use_f16_act = 1`, `input_is_f16 = 1` in `DmlxPrefillGemm` and `DmlxLmHead`) for Q4_G64 projections.
   - **Default to direct `device` reads + register blocking on M3+ (no default CUDA SMEM staging)**: Apple Silicon M3+ GPUs use Dynamic Caching where registers, `threadgroup` memory, and device L1 cache dynamically share one on-chip pool (unlike CUDA and M1/M2 fixed SMEM/L1 partitions). For new Metal kernels with low cross-simdgroup reuse (GEMV, routers, short Conv1D, ViT Conv2D, single-token decode GQA, read-only LUTs), start with barrier-free direct `device` reads + register tiling as the baseline; only add compact `threadgroup` staging when measured cross-simdgroup 2D reuse (large-`M` prefill GEMM, FlashAttention MMA) or mandatory inter-thread exchange (WHT, histograms, radix TopK) outweighs barrier latency and on-chip pool pressure.
   - **Never spill arrays in Metal FlashDecoding**: Declaring runtime-bounded local arrays like `float q_reg[16]; float o_reg[16];` in tree/KV FlashDecoding kernels causes LLVM/Metal to spill both arrays to thread-local stack DRAM on every KV token (+25 ms/round at `pos=160`, 10x slower at long context). Always use explicit register-resident `float4 q0..q3, o0..o3` fast paths for `head_dim in {128, 256, 512}` (exploiting that all 4/8/16 elements owned by one SIMD lane fall inside a single 32-element quant group `g = d0 >> 5`, needing only one `(scale, bias)` load per lane per KV token).
   - **Single-CB GPU-chained Accept + Commit**: Chain `verify -> tree_accept_gpu -> commit_kv/gdn` on GPU so CPU waits once per round with zero sync gap.
   - **Fused Lazy GDN Fold (GDN / linear-attention models)**: Ping-pong `(k, v, bg/g/beta)` across 2 replay banks and defer the accepted-path SSM fold into the next `verify` kernel in registers (`1 Read + 1 Write` lower bound), flushing pending folds on `sync`, `prefill`, or double-commit.
   - **MoE Multi-Token Speculative Verify (`S <= 8`)**: Split sparse `cnt <= 2` experts onto QMV (`q4_moe_gu_qmv` + `q4_moe_down_qmv`) and dense `cnt >= 3` experts onto 8-row MMA (`q4_moe_gu_swiglu_sg8` + `q4_moe_down_sg8`) via 4-slot `indirect_args`. For `S < 64` prefill MoE routing, use deterministic ascending `rowmap` scatter (never non-deterministic `atomic_fetch_add`) so greedy `SELF=True` holds.
   - **Post-Norm + Residual + Next-Norm Fusion**: On architectures with pre- and post-sublayer RMSNorms (Muse Glimmer, Gemma 4), fuse `post_norm + residual_add + next_norm` into one dispatch.
2. **ANE-First -> NAX-Overlay Hardware Isolation & 2-Half Pipelined ANE Prefill (`DmlxAneFfn` / `ane_split.zig` / `src/runtime_config.zig`)**:
   - **Single source of truth for hardware policies**: Never hardcode ANE channel splits, short-prompt thresholds, sparse-MoE ANE gating, or Metal 4 MPP/Attention toggles inside model runners. Always call `runtime_config.aneEnabledForModel(num_experts, has_nax)`, `denseAneMinChunk(base_min, has_nax)`, `resolveDenseAneInter(inter, full_when_fits)`, `metalMppEnabled()`, and `metalAttnMppEnabled(has_metal4, has_nax, head_dim)`.
   - **Lock the optimal ANE baseline BEFORE overlaying NAX/MPP**: Tune dense ANE channel split (`ANE_I`/`GPU_I`), chunking, and 2-half overlap first with `DMLX_ANE=1 DMLX_METAL_MPP=0` (`ane_mpp0`) until `ane_mpp0 >= gpu_mpp0` across `256..8K` with exact greedy parity. Never modify Metal 3.x fallback paths or distort non-NAX ANE splits to chase NAX speedups.
   - **Isolate Metal 4 NAX/MPP in dedicated compilation units**: Place all `mpp::tensor_ops::matmul2d` GEMM and FlashAttention kernels in standalone `*_mpp.metal` files (`metal_prefill_gemm_mpp.metal`, `metal_prefill_attn_mpp.metal`) gated by runtime hardware probes (`has_metal4`, `has_nax`, `head_dim`). Verify monotonic layering on both hardware classes: `gpu_mpp0 <= ane_mpp0 <= auto_default` and (on NAX) `gpu_mpp0 < gpu_mpp1_nax <= auto_default`.
   - **Hardware-class rules**:
     - Sparse MoE (`num_experts >= 64`): ANE remains active on non-NAX Macs, disabled by default on NAX Macs (`aneEnabledForModel`, overridable via `DMLX_ANE=1`) because per-layer CB splits and pack/unpack sync cost more than NAX compute.
     - Dense models on NAX: `denseAneMinChunk` raises the ANE threshold to `512` (short prompts `< 512` run pure GPU NAX), while `resolveDenseAneInter` maximizes 2560-aligned ANE channels (up to `20480`) to avoid DRAM bus contention with 4K+ attention on base-tier UMA Macs.
     - Metal 4 MPP FlashAttention: enabled for all `head_dim` on NAX; restricted to `head_dim >= 256` on non-NAX Metal 4 GPUs so `HD=128` stays on Metal 3.1 dual-buffer MMA with zero regression.
   - Initialize and compile resident ANE programs eagerly during runner `init()` (gated by `runtime_config.aneEnabledForModel`) so Request 1 never stalls 10-20s on first-use CoreML compilation.
   - Split long dense prefill chunks (e.g., `1024` = two `512`-token halves) into Half 0 and Half 1, overlapping **Half 0 ANE FFN** with **Half 1 GPU Attention + GPU FFN tail** (and next-layer weight `ane_split_prepare`). Serializing attention before ANE wastes ~40% of wall time (`151 -> 278 tok/s` on Gemma 4 31B dense GeGLU with `ANE_I=20480, GPU_I=1024`).
   - Always convert `DmlxAneSurfaceHandle.stride` (bytes) to fp16 elements (`stride / 2`).
   - Never offload small-batch decode (`L = 1..8`) to ANE: decode is DRAM-bandwidth bound on the same unified bus and ANE int8 weights are 2x larger than 4-bit GPU weights.
3. **Pluggable Native KV Quantization (`metal_kv_cache.zig`)**:
   - Wire `LifecycleOps.configureKvQuant` and resolve defaults via `runtime_config.defaultKvQuantBits()` (`--kv-quant` > `DMLX_KV_QUANT` > `q8`).
   - Start KV slabs at compact capacity (`2K-4K`) and grow on demand via `KvLayer.ensureCapacity`, updating `MTLResidencySet`.
   - For `Q8_GS32` full-attention prefill, pass `kv_is_q8 = 1` directly to `dmlx_prefill_attn_encode` (zero-staging online dequant).
4. **Native Continuous Batching (`NativeBatchOps`)**:
   - Wire `NativeDecodeOps.batch` (`prefillSlot`, `prefillBatch`, `stepBatchSpeculative`, `releaseSlot`) on every native adapter.
   - Share dense/LM-head/DFlash2 weights across concurrent slots (`B = 2..4`). For MoE models where active experts diverge across slots, gate pair batching with `NativeCalibration.shouldPairBatch` (online per-round EMA check) or bucket identical experts across slots.
5. **Low-Memory (16-24 GB) SSD Streaming MoE**:
   - Enable `LrfuExpertCache` (`DMLX_MOE_CACHE_MB`), overlapping async `pread` for missing experts with Metal compute on resident experts, using `planPrefetch` for draft-guided next-layer prefetch, and trimming prefill pages via `madvise(MADV_DONTNEED)` on prefill-to-decode transition.
6. **Unified Runtime & Profiling Controls (Mandatory on Bring-Up)**:
   - Never add model-prefixed duplicate env vars (`DMLX_<MODEL>_PROF`, `DMLX_<MODEL>_B2_NODES`, `DMLX_<MODEL>_NO_ANE`, etc.). Wire all runners and Metal engines to the unified `runtime_config` API:
     - Profiling: `DMLX_DECODE_PROF=1`, `DMLX_PREFILL_PROF=1`, `DMLX_SPEC_PROF=1` (using `verify_common.profFlushCb` to split `qkv`, `attn`, `o_proj`, `ffn`/`moe`, `lm_head` on both `B=1` and concurrent `B>=2` paths).
     - Speculative / ANE / Compute: `DMLX_SPEC_TREE_NODES`, `DMLX_SPEC_B2_NODES`, `DMLX_SPEC_B2_BUDGET`, `DMLX_SPEC_PAIR_JOINT`, `DMLX_SPEC_REJECT_SAMPLE`, `DMLX_SPEC_SAM_MIN`, `DMLX_ANE`, `DMLX_ANE_CHUNK`, `DMLX_NO_GPU_COMMIT`.
   - Capture an initial `DMLX_DECODE_PROF=1` operator baseline (target verify + drafter) during Stage 4 before tuning kernels so decode bottlenecks are separated from weight bandwidth and drafter overhead.

---

## 2. Mandatory Verification & Portability Guardrails

### P0 Guardrails (Enforced by CI & Unit Tests)
1. **Pure ASCII standalone `.metal` shaders (`src/metal_infer/shaders/*.metal`, `src/tests/p0_invariants_tests.zig`, `zig build check-shaders`)**: Every `.metal` file embedded via `src/metal_infer/shaders.zig` must contain 100% ASCII bytes (no UTF-8 em-dashes/symbols in comments) and pass `zig build check-shaders` (`xcrun metal` offline syntax check). `metal_common.h` must use `stringWithUTF8String:` (never `stringWithFormat:@"%s"`). Because `.metal` files are embedded via Zig `@embedFile`, editing any shader triggers automatic Zig recompilation with zero Clang Objective-C rebuilds.
2. **macOS 27 + Zig 0.16.0 multi-threaded test allocator rule**: Zig 0.16.0's `MachO.unwindFrameInner` self-deadlocks when a worker thread (`std.Thread.spawn` or `pthread_create`) triggers stack-trace capture under `std.testing.allocator` on macOS 27. Any unit test that allocates/frees on worker threads (such as `RealtimeSender` or 4-thread parallel weight-loading tests) **must** use:
   ```zig
   var dba: std.heap.DebugAllocator(.{ .stack_trace_frames = 0 }) = .init;
   const allocator = dba.allocator();
   // ... test body in inner scope so all defers run before deinit ...
   try std.testing.expectEqual(std.heap.Check.ok, dba.deinit());
   ```
   This keeps full leak and use-after-free checking while eliminating the unwinder deadlock.
3. **Cross-hardware bandwidth/RAM-tier test portability**: Never hardcode `48 GB Pro` defaults (`7`) when testing `NativeSpecPlanner.init(..., 7)` — assert against `planner.max_nodes` because base 16-32 GB Macs clamp `adaptiveSpecMaxDraftNodes` to `4`.
4. **Never pass `-Dtest-filter` to `zig build test`**: Filtering strips exported C symbols referenced by link units; always run full `zig build test` (or `zig build test-core` during fast inner-loop checks).
5. **Pure-Zig Metal/ANE lifetime & formatting guardrails**:
   - Never release or evict a wrapped/cached `MTLBuffer` while a `commandBufferWithUnretainedReferences` (`unretained = 1`) referencing it is still executing on the GPU; drain `pending_cb` / `pending_commit_cb` before overwriting shared input buffers or destroying the engine.
   - Pair every `+1` `metal_shim` / `ane_shim` handle with `defer shim.release(&h)` (or `deinit`), and unregister from `DmlxMetalRuntime` / `MTLResidencySet` before releasing buffers.
   - Never reuse a single stack format buffer across multi-segment MIL/code generation loops when earlier slices remain live (e.g., `ane_split.zig` `generateMil` uses explicit `i - 1` naming to avoid self-referential adds at `hs >= 3` / `ds >= 3`).

### Pre-Merge Verification Gate
1. **Formatting, Static Invariants & Full Unit Tests**: `zig fmt --check build.zig src/`, `zig build check-invariants`, `zig build test-core`, and full `zig build test` (all pass, zero hangs).
2. **Release Build**: `zig build -Doptimize=ReleaseFast`.
3. **Shader & Kernel Tests** (whenever `.m`, `.h`, `.metal`, `src/metal_infer/*.zig`, or `src/models/deepseek_v4/*.zig` changed): `zig build check-shaders`, `bash scripts/run_kernel_tests.sh`, and `bash scripts/run_mla_attention_test.sh`.
4. **Exact Greedy Parity (New Model)**: Byte-for-byte match against `mlx_vlm` / `mlx_lm` on factual, code, thinking, and vision prompts with both `--speculative-mtp 0` and `--speculative-mtp 7`.
5. **Release Natural-Stop Smoke Matrix**: `python3 scripts/verify_release_smoke.py` across all locally available flagship models (verifies clean startup, `finish_reason == "stop"`, `0 < completion_tokens < max_tokens // 2`, and non-zero `/metrics` MTP/DFlash2 telemetry).
6. **ANE-First / NAX-Overlay / Long-Context A/B & Triage Gate**: run `python3 scripts/nax_ab_bench.py --include-8k --out-dir /tmp/nax_ab` (auto-detects `nax` vs `non_nax` from `dmlx doctor`; add `--include-32k` / `--include-64k` when refreshing long-context baselines; isolates cold prefill via `--prefix-cache-mb 0 --prefix-cache-entries 0`, validates L1+L2 disable isolation, and measures 4K prefix reuse separately with `DMLX_PREFIX_L2=0`), then validate via `python3 scripts/triage_benchmark.py /tmp/nax_ab/summary.json --baseline benchmarks/results/<host_baseline>.json` (enforces `ANE_BASELINE_SLOWER`, `NAX_REGRESSES_ANE`, `AUTO_SLOWER_THAN_GPU`, `NAX_LOW_GAIN`, `LONG_CONTEXT_CLIFF`, `DECODE_CONTEXT_CLIFF`, parity, and baseline deltas; pass `--allow-tie-diff` only when explicitly downgrading verified high-similarity 1-ULP ties) and `zig build test-scripts`.
7. **Unified Zero-MLX Regression Gate & Same-Session A/B**: `caffeinate -i python3 scripts/verify_native_matrix.py` sequentially across all local flagship models (strictly one `dmlx serve` process at a time on 48 GB UMA; enforces 3-round greedy `SELF=True`, 2K/8K prefill+decode, and `8K / short >= 0.45` retention). When checking `<5%` perf deltas after refactors, run same-session back-to-back A/B comparisons to isolate OS/GPU background load.
8. **Coding Agent E2E Matrix** (for agent-target models): `make test-agents-fast` (1-task `pi` + `codex` smoke gate with `/metrics` DFlash2 acceptance & zero-unsupported-tool-call invariants) and `make test-agents` (`scripts/run_agent_e2e.py` full 4-task `pi` + `codex` suite).

---

## 3. Cross-Model Capability Matrix (Flagship & Generic Zero-MLX Models)

Track shared capabilities here so new models and optimization passes stay aligned:

| Capability | Qwen4-35B-A3B | Qwen3.8-27B | Inkling-2-Mini | Muse-Glimmer-30B | Qwen3-Omni-30B | Gemma-4-31B-IT | DeepSeek-V4-Flash | Generic / GGUF | Shared Source of Truth |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pure-Zig Metal Orchestration | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes (`DmlxGraphEngine`) | `src/metal_infer/metal_shim.{h,m,zig}`, `verify_common.zig` |
| Shared `DmlxMetalRuntime` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | `src/metal_infer/metal_runtime.zig` |
| Exact Prefix Cache (multi-slot LRU) | Yes | Yes | Yes | Yes | Yes | Yes (large-sliding guard) | Yes (atomic KV tx) | Yes (`PrefixStore`) | `src/models/common/prefix_slot_table.zig`, `prefix_store.zig` |
| 2-Tier Single-Copy KV (`BF16`/`Q8`/`Q4` + `PagedKvStore`) | Yes (`PagedKvStore` HQ8) | Yes (`PagedKvStore` HQ8) | Yes (`KvLayer` ring) | Yes (`KvLayer` ring) | Yes (`PagedKvStore` HQ8) | Yes (`KvLayer` ring) | MLA compressed KV | Yes (`KvLayer` ring) | `metal_kv_cache.zig`, `paged_kv_pool.zig` |
| Shared `DmlxPrefillGemm` (MPP + Q4_G64) | Yes | Yes | Partial (NVFP4/MXFP8) | Yes | Yes | Yes (GeGLU + k-strided) | MLA/MoE custom | Yes | `src/metal_infer/metal_prefill_gemm.zig` |
| Shared `DmlxPrefillAttn` (`hd=128/256/512`, MPP) | Yes | Yes | Rel-bias custom | Yes | Yes | Yes (`hd=256/512`, `bidir`) | MLA (`mla_attention.zig`) | Yes | `src/metal_infer/metal_prefill_attn.zig` |
| Resident ANE Prefill (`aneEnabledForModel`) | Non-NAX only | Yes (2-half SwiGLU) | Non-NAX only | Yes | No | Yes (2-half GeGLU) | No (SSD-streamed MoE) | No | `runtime_config.zig`, `ane_split.zig`, `qwen4_ane.zig` |
| Wide Copy Window (`W=16..32`, `DualSam`) | Yes (`W=32`) | Yes (`MAX_L=16`) | Yes (`DualSam==15`) | Yes | Yes | Yes (`MAX_L=16`) | No | Yes (`DualSam`) | `NativeSpecPlanner.queryWideBypass` |
| Speculative Drafter + `/metrics` Telemetry | DFlash2 (Q8) | DSpine / DFlash2 | DFlash2 (Q8) | DFlash2 (linear) | Dual-SAM | DFlash2 (`speculators`, Q4) | DSpark | Dual-SAM | `dflash2_native.zig`, `draft_tree.zig` |
| Coupled Keyed Gumbel-Max Sampled Drafting | Yes | DSpine / DFlash2 | Yes | 1-hot `verifySampledChain` | N/A | Yes | DSpark | N/A | `draft_tree.zig` + `native_speculative.zig` |
| Single-CB GPU-Chained Accept + Commit | Yes | Yes | Yes | Pending | N/A | Yes | Atomic `KvTransaction` | N/A | Per-engine `*_tree_accept_gpu` |
| Native Continuous Batching (`NativeBatchOps`) | Yes (`B<=16`) | Yes (`B<=2`) | Yes (`B<=4`) | Yes (`B<=2`, cal-gated) | Yes (`B<=2`) | Yes (`B<=2`) | Serial | Serial | `src/generation.zig`, `src/engine/engine_loop.zig` |
| Declarative `StopProtocol` & Tool Splitting | Yes | Yes | Yes (`.inkling_channel`) | Yes (`.muse_channel`) | Yes | Yes (`.gemma4_channel`) | Yes | Yes | `src/generation.zig`, `src/server/structured_output.zig` |
| Multimodal Tower (`DmlxMmCtx` + `VitAneBackend`) | No | Vision (`QwenVitNative`) | Vision (`Inkling2VitNative`) | Vision (`MuseGlimmerVision`) | Vision + Audio + Code2Wav | Vision (`Gemma4VisionNative`, lazy) | No | No | `src/metal_infer/multimodal_native.zig`, `src/vision/vit_ane.zig` |

---

## 4. Architecture Review Notes & Future Refactor Backlog

Lessons from bringing up Gemma 4 31B-IT end-to-end on the Zero-MLX stack:

### Architecture Improvements Already Landed
- **Declarative `DmlxGraphEngine` + `GenericNativeRunner` + Multi-Format `TensorStore`**: Standard GQA architectures (`LlamaForCausalLM`, `MistralForCausalLM`, `Qwen2ForCausalLM`, `Qwen3ForCausalLM`, `Gemma2ForCausalLM`, `Gemma3ForCausalLM`, and direct `.gguf` files) run in pure Zig over `shaders/graph_ops.metal`, `TensorStore` (Safetensors BF16/Q4/FP8/NVFP4/MXFP4 + GGUF v2/v3), Dual-SAM speculative planning, and `NativeModelAdapter` with zero Objective-C.
- **7/7 Native Adapter Convergence & Thin Apple Shims**: All 7 native model adapters (`qwen4`, `qwen38`, `inkling2`, `muse_glimmer`, `gemma4`, `qwen3_omni`, `deepseek_v4`) run on comptime `NativeModelAdapter` + unified `EngineLoop` with `StopProtocol` (including `.inkling_channel`, `.muse_channel`, `.gemma4_channel`); DeepSeek-V4-Flash (`models/deepseek_v4/{kv_transaction,mla_attention,moe_executor,dspark,runner,adapter}.zig`) runs in pure Zig over `metal_shim` + `StreamingMoeExecutor` (oMLX exact unmodified routing + half-life 64 LRFU + Splash elastic `floor_slots`) + `models/moe_kernel.metal` with zero `.c` files in `src/`.
- **Generalized `DmlxPrefillGemm`**: Added fused `dmlx_prefill_gemm_encode_geglu_q4_g64`, `dmlx_prefill_gemm_encode_q4_g64_kstrided` (hybrid ANE+GPU channel tail), parameterized `WK in {6, 8}` strided-K Q4 kernels (192 threads when `K % 768 == 0 && K % 1024 != 0`, eliminating 6/8-SG tail waste for `H=5376`), reads-first `M=1..16` K-loop scheduling, grouped MoE MPP with fused SwiGLU/GeGLU epilogue, Split-K MPP (`K > 4096`), and FP16 normalized activation paths.
- **Generalized `DmlxPrefillAttn` & `shaders/metal_kv_kernels.metal`**: Extended shared FlashAttention and Q8_GS32 KV FlashDecoding to `head_dim = 512`, `gqa_ratio <= 32`, explicit `attn_scale`, `bidir_group_ids`, 2-segment Q8 prefix KV, register-preloaded `bfloat2` Q with `simdgroup_matrix<bfloat, 8, 8>` -> `float` `Q @ K^T` MMA (2x MMA rate on Apple9), and register-resident `float4` accumulation (eliminating thread-local stack spills across all models using `DmlxKvPipelines`).
- **Complete Pure-Zig Metal/ANE Backend Migration (`0` `.c` files, `4` thin leaf `.m` shims)**: Migrated `metal_runtime`, `metal_kv_cache` (with standardized `KvSnapshot` bulk host snapshot/restore helpers), `ane_split` (+ `shaders/ane_split.metal`), `dflash2_native`, and all 6 single-CB flagship engines (`qwen4`, `qwen38`, `inkling2`, `muse_glimmer`, `gemma4`, `qwen3_omni`) over shared `verify_common.zig`, `metal_shim.m`, and `ane_shim.m`, removing all obsolete orchestration `.m`/`.h` files while maintaining E2E throughput parity across all flagship models.
- **Generic Dynamic-MIL `DmlxAneFfn` (`ane_split.zig`) & Pure-Zig `qwen4_ane.zig`**: Replaced fixed-shape MIL files with pure-Zig dynamic MIL generation for arbitrary `hidden % 256 == 0` / `inter % 512 == 0`, selectable `SILU` / `GEGLU`, 1-half medium-prompt (`128..255`) + 2-half pipelined (`256..2560`) chunking, channel-strided hybrid splits, and pure-Zig `qwen4_ane.zig` + standalone `shaders/{ane_split,qwen4_ane}.metal`.
- **Generalized `dflash2_native` + `DFlash2Config` + `B=1..16` / `W=32` / Chunked-Prefill**: Added arbitrary `K % 128 == 0` MPP dispatch, `hd = 256`, `embed_scale`, `embed_tied_q4`, `vocab_split`, bulk 64-row `observe_prefill`, automatic HF `speculators` schema + 1-indexed tap shift handling, `W=32` wide Dual-SAM promotion, `B=1..16` continuous batching, and Chunked-Prefill decode interleaving.
- **Unified `StopProtocol`, `StructuredSplitter`, & >48 GB `PrefixCache` Tiering**: Added `inkling_channel`, `muse_channel`, and `gemma4_channel` to the shared output/tool protocol layer, deferred prefix snapshot capture off TTFT with pre-snapshot byte-budget checks, and scaled `defaultPrefixCacheByteBudget()` up to 4096 MiB (>= 96 GB) and 8192 MiB (>= 192 GB).

### Remaining High-Leverage Refactors (Recommended Before Next Dense/VLM Bring-Up)
1. **Extract shared tree FlashDecoding kernel into `shaders/metal_kv_kernels.metal`**: Currently `g4_tree_flash_split` (Gemma 4), `q38_full_tree_sdpa`, and `q4_full_dense_tree_sdpa_split_mma` each implement a tree-masked Split-K FlashDecoding kernel. Factoring a shared `dmlx_kv_tree_flash_split_{bf16,q8}` (supporting `hd in {128, 256, 512}`, `K==V`, sliding window, and tree parent masks with register-resident `float4`) will remove ~300 lines of error-prone MSL per new model.
2. **Unify dense runner speculative loop & prefix serialization**: `qwen38`, `muse_glimmer`, and `gemma4` each duplicate ~400-500 lines of Zig glue around `NativeSpecPlanner`, `DFlash2Ring`, `stepSpeculative` / `stepSpeculativeSampled`, and `stepBatchSpeculative`. Converging all dense runners onto a shared `DenseSpecRunner` helper (parameterized by a thin backend vtable: `verifyTree`, `verifyPair`, `commitTree`, `prefillChunk`) will cut new dense model runner code by ~50%.
3. **A/B-audit legacy CUDA-style `threadgroup` staging on M3+**: Benchmark removing unnecessary `threadgroup` staging in three existing shaders (`src/models/moe_kernel.metal` 16 KB `x_shared[4096]` broadcast staging, `src/metal_infer/shaders/metal_gqa_decode.metal` 8 KB decode `ks`/`vs` staging, and `src/metal_infer/shaders/multimodal_native.metal` `mm_gemm_tiled` `As`/`Bs`/`Cs` staging) against barrier-free direct `device` reads + register blocking on Apple9/Apple10 hardware.

---

## 5. Verified Negative-Result Invariants (Do Not Re-Try)

Measured boundaries on Apple M4 Pro (48 GB, 273 GB/s). Keep these constraints unless hardware bandwidth or quantization bit-width changes fundamentally:

1. **Keep `B=2` pair verify at `S=8` (`3+3` nodes), not `S=10` (`4+4` nodes) on sparse MoE**: Even with `S=9..16` BF16 MMA kernels, `S=10` raises unique active MoE experts by ~24% for ~10% more accepted tokens, dropping Qwen4 `batch2` from `191.97` to `167.02 tok/s`. Asymmetric `4+2`/`2+4` splits (`186.14`) and `max_ch=1` chains (`175.94`) also lose to symmetric `3+3` with `max_ch=4`.
2. **Keep GDN SSM recurrent state in BF16 (with FP32 inner recurrence), never symmetric INT8**: Compressing Qwen4's 30-layer GDN SSM state to per-row symmetric INT8 breaks greedy `self_parity` (`0`) and drops `text_t0` from `129` to `108 tok/s`.
3. **Keep Inkling-2-Mini DFlash2 at Q8 (`draft_bits=8`) with `L=5, max_ch=4`**: Quantizing Inkling-2-Mini's DFlash2 drafter to Q4 drops `code_t0` by `-17%` (`72.53 -> 60.09 tok/s`).
4. **Do not use 3+1 Bit-Plane Branch-and-Bound `lm_head` on 4-bit weights**: On 4-bit Qwen4 `lm_head`, 3+1 pruning skips `99.89%` of rows with exact parity, but unaligned 3-bit two-load/shift unpacking costs more than the 25% bandwidth saved (`-3.8%` net). Bit-plane `lm_head` pruning only pays off on 6-bit or 8-bit `lm_head` weights.
5. **Keep `gemm64` prefill thresholds above short-prompt crossover (`S >= 128` for QMM / `S >= 256` for HC/router)**: Lowering `gemm64` or `p_full_dense_sdpa_split_mma` (`old_kv >= 256`) thresholds regresses short-prompt TTFT and decode (`-3.9%`).
6. **Keep DFlash2 `min_draft_prob` disabled on Qwen4 and Muse-Glimmer-30B (enable `0.10` only on Inkling-2-Mini)**: On Inkling-2-Mini, `min_draft_prob=0.10` improves `text_t0` by `+1.7%-2.4%`. On Muse-Glimmer-30B, `0.10` over-prunes to 1-2 tokens and drops `code_t0` from `45.44` to `21.32 tok/s` (`-53%`) and `text_t0` from `29.94` to `19.65 tok/s` (`-34%`).
7. **Keep Muse-Glimmer-30B linear-chain sampled verify on exact 1-hot rejection (`verifySampledChain`), not Coupled Keyed Gumbel-Max**: Coupled Keyed Gumbel-Max relies on multi-branch tree verification (`max_children = 4`) to absorb draft-vs-target logit/softcap scale mismatch. On Muse-Glimmer's branchless linear chain (`children = 1`), keyed Gumbel noise cuts `LRU code` decode from `37.56 -> 17.48 tok/s` (`T=0.7`, `-53%`).
8. **Keep Gemma 4 31B hybrid ANE+GPU split near `ANE_I=20480, GPU_I=1024` (do not shift >1K channels to GPU)**: On M4 Pro 20-core GPU (`7.74 TFLOPS` sustained on `sg4_64x64_f16`), GPU Attention + `ane_split_prepare` is already the bottleneck during 2-half ANE prefill (`2048` chunk `7,457 ms` at `GPU_I=1024`, growing linearly by `+1,310 ms` per `+2560` GPU channels: `8,765 ms` at `3584`, `10,069 ms` at `6144`, `11,424 ms` at `8704`). Keeping `ANE_I=20480, GPU_I=1024` with `MAX_ANE_PREFILL_CHUNK=2560` maximizes throughput (`254 tok/s` at 3.5K, `199 tok/s` at 14.3K).
9. **Never apply target `embed_scale = sqrt(H)` or target `final_logit_softcap` to HF `speculators` DFlash2 drafters**: Standalone Qwen3-backbone `speculators` drafters expect `embed_scale = 1.0`, `final_logit_softcap = 0.0`, and `-1`-shifted `aux_hidden_state_layer_ids`. Passing Gemma 4's `sqrt(5376)` collapses `avg_draft` from `4.32` to `0.38` (`10.6 tok/s`).
10. **Do not route `K > 4096` (`M <= 96`) to non-K-split Metal 4 MPP (`m16`/`m32`/`m48`)**: On Apple9 (20 cores), `mlp_down` (`N=5376, K=21504`) only launches `5376/64 = 84` TGs looping 672 times, collapsing non-K-split MPP `m16`/`m32`/`m48` to `3.5-3.7 TFLOPS` (`edit_t0: 88.2 -> 70.3 tok/s`). Strided-K `u4_m16` (`WK=6/8`) sustains `6.5-6.85 TFLOPS` across `M=16..96`.
11. **Keep dense 31B `B=2` pair verify at `total_budget = 6` (`M = 8` on `u4_m8_wk6`), not `12..14` (`M = 14..16` on `u4_m16_wk6`)**: On Apple9, FP16->FP32 `simdgroup_matrix` compute ceiling is ~7.1 TFLOPS, putting the bandwidth-to-compute knee right at `M = 8`. Crossing `M > 8` raises Gemma 4 verify latency from `~91 ms` to `~159 ms` (`+75%`), dropping `b2_t0` aggregate throughput from `43.0-44.3 tok/s` (`PAIR_NODES=6`) down to `37.6-39.0 tok/s` (`PAIR_NODES=12..14`).
12. **Cross-generation NAX vs ANE boundaries (Apple M6 12-core NAX + M4 Pro 20-core non-NAX)**:
    - Do not enable ANE on sparse MoE (`num_experts >= 64`) on NAX Macs (`-6.7%` at 4K on Qwen4-35B-A3B due to per-layer CB split + pack/unpack sync exceeding NAX compute).
    - Do not lower dense `denseAneMinChunk` below `512` on NAX Macs (`-9.1%` at 283t on Qwen3.8-27B; pure GPU NAX beats ANE handoff on short prompts).
    - Do not shift dense FFN channels away from max 2560-aligned ANE (`resolveDenseAneInter`) onto GPU on base-tier UMA NAX Macs (`~150 GB/s`): Q4 GPU FFN reads contend with ANE staging and 4K+ O(T²) attention on the shared bus.
    - Do not enable Metal 4 MPP FlashAttention for `head_dim == 128` on non-NAX Metal 4 GPUs: keep `metalAttnMppEnabled` restricted to `has_nax or head_dim >= 256`.
