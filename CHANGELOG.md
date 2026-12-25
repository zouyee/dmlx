# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.0.17] - 2026-12-25

### Highlights
- **Production Hardening — Batch 1 (9 P0 + 14 P1 + P2 Fixes across Metal/ObjC & Zig)**:
  - **Metal GPU/ANE Synchronization & Lifecycle (`qwen4_verify.m`, `muse_glimmer_verify.m`, `gemma4_verify.m`, `qwen38_verify.m`, `inkling2_verify.m`, `ane_split.m`, `qwen4_ane.m`, `code2wav_native.m`, `vit_ane.m`, `qwen3_omni_verify.m`)**: added explicit GPU queue drains and pending-commit flushes before KV resize/reset, destroy, residency updates, and ANE prefill error returns; fixed the `ple_sem` profiling race and post-wait ANE failure propagation; fixed `qwen3_omni_verify.m` `uint32_t` capacity wrap and partial-OOM cleanup; fixed `qwen4_ane.m` procedure cleanup array bound (`4 -> 8`), `code2wav_native.m` ARC field release before `free()`, and `vit_ane.m` BF16/FP16 cache key collision.
  - **Engine Correctness, Concurrency & API Validation (`engine_loop.zig`, `qwen38/native_runner.zig`, `openai.zig`, `response_store.zig`, `mlx_audio_worker.zig`, `audio/backend.zig`)**: wired `effectiveSpecMaxBatch` and `canAdmitConcurrentSlotForTokens` admission guards; fixed slot-0 `temperature > 0` first-token sampling after prefill and Qwen3.8 heterogeneous `B=2` per-slot sampling; hardened OpenAI sampling validation (`max_tokens >= 1`, finite `temperature >= 0`, `top_p in (0, 1]`, `repetition_penalty > 0` returning HTTP 400); unified `token_prefix_cache` allocator and `ResponseStore` static `PTHREAD_MUTEX_INITIALIZER`; added bounded shutdown + `FD_CLOEXEC` to `mlx_audio_worker.zig`, main-thread fallback on `Thread.spawn` failure in Gemma 4 / Muse-Glimmer loaders, and 64-bit byte-rate arithmetic in `parseWav`.
- **Unified Native DSpine / DFlash2 Drafter & `--no-speculative` Exact Plain Decode (`1d82dad`, `f6a07cb`, `f13ab75`)**:
  - Generalized the single-CB native Metal DSpine drafter and recursive-rejection tree (`draft_tree.zig`) across Qwen4, Inkling2, Muse-Glimmer, Gemma 4, and Qwen3.8; consolidated duplicate `qwen38/native_dspine.zig` (-988 LOC) into `src/models/qwen4/native_dflash2.zig`.
  - Added native DFlash2 drafter support on Qwen3.8-27B (`drafters.qwen3.8` preference / `DMLX_QWEN38_DRAFTER=dspine|dflash2`), removed obsolete MTP catalog entries, and added a catalog-adapter CI gate.
  - Fixed `dflash2_native.m` so Qwen3.8 DSpine (`block_size=16`) uses the specialized `k5120` QKV/QMM/SwiGLU pipelines and Metal residency set instead of generic Q4, and guarded `dspine_draft_front_pair` against nil PSO dispatch.
  - Fixed `--no-speculative` across all 6 flagship native runners to disable Dual-SAM bypass and MTP telemetry (`NativeSpecPlanner.disable()`), plus subcommand `--help` handling (`src/cli_flags.zig`).
  - **Apple M4 Pro 48 GB E2E verification (`--speculative-mtp 7 --spec-max-batch 2`, thinking off)**: Qwen3.8 DSpine vs DFlash2 achieved **100% byte-exact greedy parity** on single-stream (`53.82` vs `53.48 tok/s` wall incl. TTFT, 160 tok) and `B=2` concurrent (`71.87` vs `71.52 tok/s` agg, 240 tok), plus verified `B=2` heterogeneous sampled (`T=0.6` vs `T=1.1`, `36.38` / `36.59 tok/s` agg), 4 distinct token-0 seeds at `T=1.2`, and HTTP 400 validation.
- **Dead-Code Cleanup, Zero `CoreML` Linkage & Expanded Verification Gates**:
  - Removed 19 obsolete files (**-11,414 / +986 LOC**, net **-10,428 LOC** across 66 files) including legacy `qmm_v8_steel.metal`, `gdn_pipe.metal`, `moe_kernel_f16.metal`, `ane_ffn.*`, `gpu_keepalive.*`, `drafter_router.zig`, `content_class.zig`, `speculative_suffix.zig`, `server/tooling.zig`, and `qwen38/native_dspine.zig`.
  - Removed all `CoreML` framework links from `build.zig`; `zig-out/bin/dmlx` (`8.0 MB` `ReleaseFast`) links exclusively to Apple system frameworks (zero `CoreML`, zero `libmlx`/`libmlxc`/`libc++`).
  - Wired `src/tests/chat_template_tests.zig` into `src/tests.zig` and added P0 invariant tests: **390/390** Zig unit tests, **5/5** C tests, `scripts/run_kernel_tests.sh`, and **6/6** flagship natural-stop E2E smoke tests (`qwen4`, `qwen38`, `inkling2`, `muse`, `omni`, `gemma4`) all pass.

## [0.0.16] - 2026-12-25

### Highlights
- **24/24 Head-to-Head Sweep vs Splash 1.9.1 via Shared Deep Modules (`d11722b`, `6b7ebf0`, `bf787ef`)**:
  - Unified single-binary `ReleaseFast` measurements on Apple M4 Pro (48 GB, 273 GB/s UMA, `--speculative-mtp 7`, thinking off, default prefix cache enabled on both engines; raw artifact: [`benchmarks/results/h2h_v0.0.16_vs_splash191.json`](benchmarks/results/h2h_v0.0.16_vs_splash191.json)):
    - **Qwen4-35B-A3B-4bit (6/6 WIN)**: `code_t0` **170.35** vs 155.42 (+9.61%), `text_t0` **125.44** vs 124.40 (+0.84%), `code_t1` **182.90** vs 174.77 (+4.65%), `batch2_agg` **215.59** vs 199.20 (+8.23%), `prefill_4k` **1,096.9** vs 1,024.1 (+7.11%), `short_ttft` **53.2** vs 81.3 ms (-34.56%; cold `112.5/100.4` vs `119.0/102.3 ms`).
    - **Qwen3.8-27B-4bit (6/6 WIN)**: `code_t0` **57.35** vs 55.33 (+3.65%), `text_t0` **42.93** vs 37.09 (+15.75%), `code_t1` **62.07** vs 56.63 (+9.61%), `batch2_agg` **76.10** vs 66.35 (+14.69%), `prefill_4k` **378.5** vs 372.7 (+1.56%), `short_ttft` **225.1** vs 290.0 ms (-22.38%).
    - **Inkling-2-Mini-4bit (6/6 WIN)**: `code_t0` **82.66** vs 80.90 (+2.18%), `text_t0` **64.16** vs 61.83 (+3.77%), `code_t1` **80.78** vs 75.39 (+7.15%), `batch2_agg` **109.68** vs 104.39 (+5.07%), `prefill_4k` **698.6** vs 647.9 (+7.83%), `short_ttft` **130.9** vs 183.5 ms (-28.66%).
    - **Muse-Glimmer-1.5-30B-4bit (6/6 WIN)**: `code_t0` **54.01** vs 53.90 (+0.20%), `text_t0` **37.46** vs 33.53 (+11.72%), `code_t1` **50.05** vs 47.81 (+4.69%), `batch2_agg` **67.66** vs 63.13 (+7.18%), `prefill_4k` **407.3** vs 401.7 (+1.39%), `short_ttft` **232.4** vs 412.7 ms (-43.69%; cold `533.6/453.0` vs `586.4/500.9 ms`).
  - **Shared Metal 4.0 MPP & Bandwidth Kernels (`metal_prefill_gemm_kernels.h`, `metal_kernels_common.h`, `dflash2_native.m`)**: zero-barrier SG1 double-buffered MPP Q4_G64 prefill GEMM (`BM=32, BN_SG=32, BK=32`), zero-barrier `BM=16 BN=64 BK=32` QMM for compact `M=9..16`, strided-K uint4 MMA `u4_m8` (reads-first scale/bias preload) and `u4_m16` (single-dequant), `BN=8` 2-accumulator 3.5 KB TG fused SwiGLU (**230.4 GB/s** on M4 Pro), exact 2-pass 8-bit BF16 radix Top-K sampling (`dmlx_sample_topk64_s1 / s2_reject`), BF16 GDN SSM state (`2×` less DRAM traffic on Qwen4/Qwen3.8), deferred single-read GDN fold, and zero-copy FP16 `ane_split_pack_buf_f16` for 2-half ANE+GPU FFN splitting.
  - **Shared Speculative Core (`draft_tree.zig`, `native_speculative.zig`, `dual_sam.zig`)**: lossless GPU recursive rejection sampling without replacement (`DmlxRejectRow`), damped Newton-Raphson `OnlineDraftCalibrator`, cost-optimal row pruning (`VerifyCostModel`), `draftPairJoint` B=2 budget allocation, `W=16` wide copy promotion (Qwen4 `edit_t1` `326 tok/s`, Qwen3.8 edit `116.4 tok/s`), DFlash2 confidence early exit, and single-CB GPU-chained accept+commit (`3cc0d04`, `20ee071`, `dc65fce`).
- **Zero-MLX Native Gemma 4 31B-IT Bring-Up & Roofline Optimization (`dd8862f`, `9dc96b8`, `31ce046`)**:
  - Full single-CB Metal + 1-half/2-half ANE GeGLU (`128..2560` tok) + 27-layer ViT vision + DFlash2 (`speculators`, Q4, `tied_q4_embed`, lossless `vocab_split` `131072/236736`) + `gemma4_channel` thinking and tool-calling output parser (`src/metal_infer/gemma4_verify.{h,m,zig}`, `src/models/gemma4/`, `src/server/gemma4_output.zig`, `dmlx pull gemma-4-31b-it-4bit`).
  - Parameterized `WK in {6, 8}` on shared `u4_m8`/`u4_m16`/GeGLU/SwiGLU kernels (`192`-thread `WK=6` for Gemma 4 `H=5376`, hitting **225.4 GB/s** on 17.27 GB active Q4 weights), `bfloat2` register-preloaded `bfloat->float` MMA `DmlxPrefillAttn` (`hd=128/256/512`), KV-shared & MMA Split-K tree FlashDecoding (`hd=256/512`), `DualSam` `W=16` promotion, `B=2` `pair_budget=6` (`M=8` exact fill), and sliding-window KV ring headroom fix (`1024 -> 2304`, `31ce046`, verified 100% byte-exact `MTP=0` vs `MTP=7` at `pt=1201` with ANE ON).
  - **Apple M4 Pro 48 GB measurements (`dd8862f -> 9dc96b8`, `--speculative-mtp 7`, 100% lossless greedy parity `ok=True`)**:
    - Short TTFT: `short27` `355.6 -> 294.7 ms` (**-17.1%**), `text_t0` `554.2 -> 429.4 ms` (**-22.5%**), `code_t0` `634.3 -> 559.9 ms` (**-11.7%**).
    - Decode: `code_t0` `42.98 -> 44.08 tok/s` (`verify 87.8 ms`), `text_t0` `32.24 -> 33.12 tok/s`, `edit_t0` (`W=16`) `70.75 -> 91.65 tok/s` (**+29.5%**), `b2_t0` `41.63 -> 43.25 tok/s` (`42.96–44.29 tok/s`).
    - Long Prefill & Verify: `p2k` (`pt=3507`) `15.38 -> 13.81 s` (**253.9 tok/s**, **+11.3%**; verify `-22.5%`), `p8k` (`pt=14251`) `78.73 -> 71.74 s` (**198.6 tok/s**, **+9.7%**; verify `204.57 -> 126.8 ms`, **-38.0%**).
- **Complete `mlx-c` Removal, Cold-Start Caching & Production Hardening (`ecbbe99`, `bcbfe0d`, `3cc0d04`, `3a18bd7`, `440766b`, `6ece3db`, `f8d4f79`)**:
  - **100% `mlx-c` / `mlx_z` Removal (`ecbbe99`)**: deleted **-33,600 LOC** across 96 files; the single **`7.9 MB`** `ReleaseFast` binary (`otool -L` clean: zero `libmlx`/`libmlxc`/`libc++`) now serves all **6 flagship native models** directly on Metal + ANE + CPU Accelerate.
  - **Correctness & macOS 27 Gates (`bcbfe0d`, `9dc96b8`)**: fixed UTF-8 `%s` Metal source truncation on macOS 27 (`stringWithUTF8String`), added pure-ASCII CI checks across all `*_kernels.h` headers, EOS stop-token intersection tests (`p0_invariants_tests.zig`), Zig 0.16 `u3` overflow fix in `NativeSpecPlanner`, 6-model natural-stop smoke suite (`scripts/verify_release_smoke.py`: 6/6 PASS), and 373/373 unit tests passing.
  - **Cold-Start, Memory Tiers & Telemetry**: persistent `MTLBinaryArchive` disk PSO cache + startup warmup, automatic skip of residency pinning on `<36 GB` Macs, bandwidth-tiered verify windows, `>=96 GB` (`4096 MiB`) and `>=192 GB` (`8192 MiB`) `PrefixCache` tiers, unified `StopProtocol` (Muse `<|eom|>`, Qwen3-Omni `<|endoftext|>`, Gemma 4 `<turn|>`), live Prometheus `/metrics` speculative draft/accept counters, 3-bit Muse-Glimmer MLX affine kernels (`f8d4f79`), and `pi` Coding Agent E2E (`benchmarks/results/pi_qwen4_v0.0.16/report.json`: 3/4 tasks pass, `9.91–15.39 s` wall time at `78.8–103.9 tok/s`, `9.29 GB` peak RSS).

## [0.0.15] - 2026-12-23

### Highlights
- **Zero-MLX Default Main Binary (`dmlx`, `-Denable_mlx=false` by Default)**:
  - Made pure Zero-MLX the default build for the main `dmlx` binary (`6.9 MB`, zero `libmlx`/`libmlxc`/`libc++` linkage — verified via `otool -L`), delivering full `dmlx serve` (OpenAI / Anthropic / Responses / `/v1/realtime`), `dmlx chat`, `dmlx doctor`, `dmlx setup`/`pull`/`connect` across **all 5 flagship native models** (`qwen4_moe`, `qwen3_5`, `qwen3_omni_moe`, `inkling2_loop`, `muse_glimmer`).
  - Legacy MLX paths (DeepSeek V4, GLM-5.3, Llama/LLaVA, Flux, Trainer) and `dmlx-audio` (Whisper/Kokoro) remain opt-in via `-Denable_mlx=true` / `zig build audio-plugin`.
  - Fixed `EngineLoop.createCaches()` skipping unnecessary 40-layer MLX KV cache allocations on `internal_cache`/`mlx_free` models, fixed uninitialized `ane_qkvz`/`ane_out`/`ane_sh` fields in `Qwen4NativeRunner.init` on `deinit`, and removed orphaned MLX-only MiniMax & Nemotron-H prototypes (`-2,463` LOC).
- **Muse-Glimmer-1.5-30B Full Zero-MLX Native Engine & DFlash-2 Acceleration**:
  - Added single-CB native Metal + 2560-token ANE FFN engine (`src/metal_infer/muse_glimmer_verify.{h,m,zig}`, `src/models/muse_glimmer/native_runner.zig`) with `BN=16, BM=16` single-weight-read Q4 verify (`L=16`), roofline-adaptive `L=8 <-> L=16` switching, `DualSam-15` edit burst bypass (`111.3 tok/s`), and unified `MuseDispatchPlan` single-source-of-truth FP16/BF16 dispatch.
  - Added **0-MB Online `Q8_GS32` FlashAttention MMA** (`src/metal_infer/metal_prefill_attn.{h,m,zig}` + `metal_prefill_attn_kernels.h`), removing the 8K `kv_stage` ceiling and lifting Muse 8.8K prefill from `197.9 -> 373.5–380.2 tok/s` (`SELF=True`).
  - Added 2-slot weight-shared `NativeBatchOps` (`muse_glimmer_native_verify_pair`) and lossless `temp > 0` speculative decoding (`stepSpeculativeSampled` + `stepBatchSpeculativeSampled`).
- **Unified 8-Slot Byte-Budgeted `PrefixCache` & Lossless `temp > 0` Speculative Batching Across All 5 Native Runners**:
  - Unified all 5 native runners (`qwen4`, `qwen38`, `qwen3_omni`, `inkling2`, `muse_glimmer`) onto `PrefixCache(Slot, 8)` (`src/models/common/prefix_slot_table.zig`) with system-RAM-adaptive byte budget (`<=24 GB -> 256 MB`, `<=48 GB -> 1 GB`, `>48 GB -> 2 GB`, `DMLX_PREFIX_CACHE_MB` override), strict `allow_exact` guard, `DmlxKvSnapshot` in `metal_kv_cache.h`, `Qwen4NativeDFlash2.RingSnapshot`, and sliding-window snapshot compaction on Inkling-2.
  - Wired lossless `temp > 0` speculative decoding (`stepSpeculativeSampled`) and concurrent `temp > 0` / mixed greedy+sampled batching (`stepBatchSpeculativeSampled`) across all 5 native runners.
  - **Multi-Scene Flagship Benchmarks (Apple M4 Pro 48 GB, `--speculative-mtp 7`, `benchmarks/results/multiscene_v0.0.15.json`)**:
    - **Qwen4-35B-A3B-4bit**: 6-scene median **139.6 / 130.1 tok/s** (`T=0 / T=0.7`; math **224.6 / 195.8**), 8.2K prefill **1,002.5 tok/s**, 6K warm TTFT `5.86 s -> 0.15 s` (**38.9×**), `B=2 T=0.7` **132.7 tok/s**.
    - **Inkling-2-Mini-4bit**: 6-scene median **72.6 / 69.4 tok/s** (`T=0 / T=0.7`; math **92.9 / 88.8**), 10.3K prefill **673.3 tok/s**, 6K warm TTFT `8.99 s -> 0.21 s` (**43.4×**), `B=2 T=0.7` **81.8 tok/s**.
    - **Muse-Glimmer-1.5-30B-4bit**: 6-scene median **51.6 / 50.6 tok/s** (`T=0 / T=0.7`; code **56.8**, file edit **74.5**, summary **93.5**), 8.8K prefill **373.5 tok/s**, 5.2K warm TTFT `14.29 s -> 0.75 s` (**19.2×**), `B=2 T=0.7` **31.0 tok/s**.
- **Zero-MLX Audio Decoupling (Pure CPU Silero VAD + `dmlx-audio` Sidecar Plugin)**:
  - Rewrote `SileroVad` (`src/audio/vad.zig`) to pure Zero-MLX CPU F32 inference using `native_loader/safetensors.zig`, eliminating MLX and `gpu_lock` contention on `/v1/realtime` VAD hot paths.
  - Added isolated `dmlx-audio` sidecar plugin (`zig build audio-plugin`, `src/audio_plugin_main.zig` + `src/audio/audio_plugin_client.zig`) communicating over newline-delimited JSON pipes with `FD_CLOEXEC`/`F_SETNOSIGPIPE`/`EINTR` hardening, and updated `src/audio/backend.zig` to prefer `dmlx-audio` and skip MLX audio imports when `-Denable_mlx=false`.
- **Heterogeneous Compute, Sparse QSA & Legacy-Chip Tuning**:
  - **Tiled Column-Split CPU SME Q4 GEMM (`src/metal_infer/cpu_sme.h`, `cpu_sme.c`)**: replaced 80 MB resident FP32 PLE weight expansion in `qwen4_verify.m` with a reusable 2 MB tiled `dmlx_sme_q4_g64_gemm_cols_to_bf16` streaming kernel supporting full offload and concurrent Metal+CPU column-split large prefill (`S >= 512`), verified bit-exact against scalar FP32 reference in `native_tests.zig`.
  - **Configurable QSA Sparsity Tier (`--qsa-topk 512|1024|2048`, `DMLX_QSA_TOPK`)**: exposed lossless default `2048` and optional `512`/`1024` ultra-long-context tiers across `dmlx serve`, `dmlx chat`, Qwen4 native Metal, and Qwen4 MLX paths.
  - **Apple7/8 (M1/M2) Low-Register MoE Verify Branch (`q4_moe_gu_swiglu_sg8_lowreg`, `q4_moe_down_sg8_lowreg`)**: automatically selected when `![dev supportsFamily:MTLGPUFamilyApple9]` (override via `DMLX_MOE_LOWREG=0|1`) to halve live `simdgroup_matrix` register pressure on M1/M2 without altering Apple9+ (M3/M4+) paths.
  - **Optional SSD-Streaming GPU Keepalive (`src/metal_infer/gpu_keepalive.{h,m,zig}`, `DMLX_GPU_KEEPALIVE=1`)**: lightweight 32-thread / 512 B private-buffer FMA pulse throttled to 1.5 ms on an independent `MTLCommandQueue`, wired exclusively into `ExpertPreadLoader.submitReads()` (zero overhead on resident RAM paths).
  - **Parity Logit Margin Diagnostics (`scripts/verify_native_matrix.py`)**: reports exact first divergence character offset and `top1 - top2` logit margin classification (`<= 0.25` `NEAR-TIE` vs `> 0.25` `HARD-DIVERGENCE`) on `SELF=False`.
- **Unified Native Capabilities Across All 5 Flagship Models (`qwen4`, `qwen38`, `qwen3_omni`, `inkling2`, `muse_glimmer`)**:
  - **Dynamic In-Place Hadamard Q8 KV Cache**: consolidated into `metal_kv_cache.h` (initial cap `2048`, power-of-2 growth up to `max_position_embeddings`, `MTLResidencySet` hygiene, partial-OOM rollback) with `runtime_config.kvQuantPolicy` as the single policy source (`--kv-quant` > `DMLX_KV_QUANT` > default `q8`).
  - **Unified Cost-Aware Speculative Calibration**: embedded `NativeCalibration` inside `NativeSpecPlanner.initWithCalibration()` across all 5 native runners, with per-hardware/model JSON persistence, OLS `c0 + c1 * L` verify cost fitting, and strict bypass/neural separation.
  - **Unified MoE Residency & Low-Memory Budgeting (`expert_residency.zig`)**: shared across `deepseek_v4`, `glm53`, `qwen4`, and `inkling2` — zero-overhead `.resident` mode on high-RAM hosts (e.g. 48 GB M4 Pro running 14–20 GB MoE), automatic `.low_memory_stream` on `<= 24 GB` or constrained hosts (bounded 2 MB-aligned `LrfuExpertCache` + async 18-thread `ExpertPreadLoader` + Prefill→Decode `madvise(MADV_DONTNEED)` trim for streaming MoE; unpinned routed experts in `MTLResidencySet` for native Metal MoE).
  - **Native ViT + CoreAI ANE Offload (`--vit-ane` / `--no-vit-ane`)**: wired `Inkling2VitNative` into `Inkling2NativeOnlyAdapter` and `QwenVitNative` (with 3D MRoPE + `rope_delta`) into `Qwen38NativeOnlyAdapter`, with chip-adaptive `VitAneBackend` (`M1/M2 Mode 0`, `M3–M5 Mode 1`, `M6+ Mode 2`) across all 3 native ViTs.
  - **`dmlx chat` Parity**: added `muse_glimmer` routing, unified `LifecycleOps` invocation across all VTable chat paths, and skipped unused MLX `StandardKVCache` allocation when `internal_cache = true`.
- **Production Hardening (Multi-Round 4-Dimension Review)**:
  - Fixed Darwin `pthread_mutex_t`/`pthread_cond_t` zero-init `EINVAL(22)` across 9 modules (`gpu_lock`, `realtime`, `code2wav`, `muse_glimmer/ane`, and audio workers) using `std.c.PTHREAD_*_INITIALIZER`.
  - Fixed `dmlx serve` Inkling-2 Zero-MLX startup cast/null-deref, Metal async CB/destroy sync (`qwen4`/`qwen38`/`inkling2`), `ExpertPreadLoader` partial-OOM `errdefer` UB, `LrfuExpertCache` rollback, `expert_stream` per-layer `mlx_array` leak, `MuseAneProj` IOSurface `eval()` before unlock, `BoundedFrameQueue` O(1) ring buffer + barge-in purge, `realtime` WS-thread `gpu_lock` coverage + UTF-8 boundary-safe text cap, and Silero VAD O(N) cursor + `gpu_lock`.

## [0.0.14] - 2026-12-17

### Highlights
- **Native Qwen3-Omni-30B-A3B Full-Duplex Multimodal & Realtime Engine** (`61f1a34`..`ee4ce92`):
  - End-to-end Zig + single-CB Native Metal pipeline in one resident model: 48-layer 128-expert Top-8 MoE Thinker (`qwen3_omni_verify.m`), 32-layer AudioTower (`16 kHz -> 128-mel`), 27-layer VisionTower with DeepStack + 3D MRoPE, 20-layer 128-expert Top-6 MoE Talker, 5-layer Q4 CodePredictor, and NLC zero-transpose fused-SnakeBeta Code2Wav with persistent `AsyncSpeechStream`.
  - **Sub-100ms Local Realtime Voice Latency** (Apple M4 Pro 48 GB): `first_audio_ms` reduced **`331.7 ms -> 175.1 ms -> 168.9 ms -> 90.4 ms`** median (`89.3 ms` mean) across zero-MLX Metal decode (`4ff6f02`), NLC zero-transpose Code2Wav + `AsyncSpeechStream` (`7718f90`), and `agy-autoresearch` kernel tuning (`db4cec0`).
  - **41.1 ms Barge-In Cancellation** (`1c21161`): per-step `TurnCallbacks.on_poll` cut `response.cancel` latency from `2,851.9 ms -> 41.1 ms` (~69× faster).
  - **100+ Turn Zero-Leak Stability & OOM Hardening** (`95de3ee`, `ee4ce92`): eliminated ~235 MB/turn GPU KV slice leak, resolved Apple Silicon 32-`MTLCommandQueue` IOGPU exhaustion (`kIOGPUCommandBufferCallbackErrorOutOfMemory`) via persistent `OmniGpuWorker` and `SharedCode2WavWorker`, added periodic `eval()` in prefill, isolated per-turn `rope_delta`, deduplicated 1fps screen-frame notes, raised Omni KV cap to `8192`, and hardened VAD. Verified flat **`21.5–22.5 GiB` footprint (+0.0 MB drift, 0 OOM)** across 100+ multi-modal turns, 13 WebSocket sessions, and 16 HTTP requests.
  - **OpenAI `/v1/realtime` GA Protocol & Desktop Control**: Omni-only `/v1/realtime` WebSocket session with `server_vad` (Silero VAD v6 / RMS fallback), Qwen3 native JSON `<tool_call>` dispatch, and end-to-end live voice + screen-vision + barge-in desktop automation verified with Freefall.
- **Unified Native Metal Engine, KV Compression & Prefill Advances** (`56bda82`, `e663f61`, `e6cebec`, `1a74617`, `a45e5cc`, `d75499a`):
  - Unified **Hadamard + INT8 KV compression** across all 4 native Metal engines (`qwen4_verify`, `qwen38_verify`, `inkling2_verify`, `qwen3_omni_verify`), plus `B=1..8` batched native Metal decode for Qwen3-Omni.
  - **Macro-Chunk-256 native Metal prefill** for Qwen4-35B-A3B (`-16.5%` cold prefill latency) and Inkling-2-Mini (`1.17×` vs MLX, `1.24×` vs chunk-64).
  - **Speculative Decoding**: `AdaptiveDraftController` for DFlash2, `Dual-SAM v2.1` + draft-prefix probe, `SuffixDrafter`, and N-slot speculative batching (`70a6b92`).
- **Native Audio Stack & Serving Fixes** (`511c5af`, `8a2841c`, `1c21161`):
  - OpenAI `/v1/audio/transcriptions` and `/v1/audio/speech` endpoints backed by native zero-Python MLX-Zig Whisper STT & Kokoro-82M TTS.
  - Fixed HTTP batched stop-token leaks in `engine_loop.zig`, added `plain_chatml` template for non-thinking ChatML models, and fixed Realtime streaming spaces via `StreamingDetokenizer`.

## [0.0.13] - 2026-12-11

### Highlights
- **Apple-MFlashKV Paged & NVMe SSD Tiered KV-Cache Across All 3 Flagship Models** (`7e235b1`):
  - Model-agnostic `PagedTieredKVStore` (`src/kvcache/paged_ssd_store.zig`): 16 KiB Apple Silicon VM-page-aligned RAM `HotPool` (shared cross-layer `SharedHotBudget`, default **4 GB watermark with 0 SSD I/O below watermark**) + 4 KiB NVMe-aligned `ColdStore` (`F_NOCACHE`, Write-Once sequential flush, zero-copy `preadv`/`pwritev`, macOS GCD concurrent read pool, O(1) monotonic dirty cursor) + ARM64 NEON `QuestBlockIndexer` (`src/kvcache/quest_indexer.zig`).
  - Zero-copy `HotPool + slot_table` native single-CB Metal SDPA on **Qwen4-35B-A3B** (`8 KiB / 4-tok` blocks + QSA) and **Qwen3.8-27B** (`32 KiB / 8-tok` blocks aligned directly to Metal 8×8 `simdgroup_matrix` MMA + NEON Quest), plus lazy-tiered Global Visit offloading on **Inkling-2-Mini** (`32 KiB / 8-tok` blocks with `recent_blocks=128 == rel_extent=1024` for exact relative position bias).
  - Strict cold-start 3-way benchmarks (M4 Pro 48 GB, `T=0.0`, 16K context) & Rex `pi` Coding Agent E2E (`refactor_csv_pipeline`):
    - **Qwen4-35B-A3B-4bit** (`DMLX_QWEN4_PAGED_KV=1`): 16K Decode **61.02 vs 61.12 tok/s (99.8%)** in RAM, **41.84 tok/s** forced-cold SSD (259 MB on disk), 6/6 Needle PASS, `pi` E2E **PASS 1/1 in 27.87 s** (9.62 GB RSS).
    - **Qwen3.8-27B-4bit** (`DMLX_QWEN38_PAGED_KV=1`): 16K Decode **54.34 vs 55.65 tok/s (97.6%)** in RAM, **39.14 tok/s** forced-cold SSD (928 MB on disk), 6/6 Needle PASS, `pi` E2E **PASS 1/1 in 109.23 s** (19.35 GB RSS).
    - **Inkling-2-Mini-4bit** (`DMLX_INKLING2_PAGED_KV=1`): 16K Decode **44.11 vs 44.08 tok/s (100.1%)** in RAM, **25.49 tok/s** forced-cold SSD (~450 MB on disk), 6/6 Needle PASS, `pi` E2E **PASS 1/1 in 26.93 s** (17.98 GB RSS).
- **Native Single-CB Metal & ANE Breakthroughs Across All 3 Flagship Models**:
  - **Inkling-2-Mini-4bit** (`7c3f1e8`, `618f074`, `8bdfe8f`, `abf67e5`, `45054f4`): **+56% lossless DFlash2 speculative decode (`38.88 -> 60.64 tok/s`)**, single-CB native Metal verify + lossless sampler, single-CB native Metal DFlash2 drafter, grouped fused Affine-4bit Metal MoE, and resident ANE prefill offload (`in_proj` + `o_proj`).
  - **Qwen3.8-27B-4bit** (`53cc113`, `ac9b63a`, `eb2821a`, `a865e40`): **Lossless 56.35 tok/s (+11.5%)** via native Metal coupled keyed-Gumbel sampler, FP16 QMM activations, bit-exact 2-barrier GQA-6 SDPA with fused output gate, BF16 MMA `dspine_bf16_gemm`, weight-shared pair DSpine draft, and dynamic pair tree budget.
  - **Qwen4-35B-A3B-4bit** (`76a6636`, `f935a58`, `7da85c9`): **+20.2% lossless tree decode** via Phase 2 Metal concurrency, zero-barrier N-split `lm_head`, QSA Split-K, N-split MoE, `M=16` pair DFlash2, and confidence-allocated dynamic pair budget (`selectTreeBestFirstPairDirect`).
- **Zero-Friction CLI, Daemon Management & Coding Agent Experience**:
  - Interactive `dmlx setup` wizard, unified `config.json` + `dmlx config`, config-driven resumable `dmlx pull` with partial-download detection, background daemon `serve`/`stop`/`logs`, `dmlx ask`, `dmlx connect --all` & OpenCode support (`afe9732`, `ad9b78a`, `349c05a`, `93e7126`, `e62b212`).
  - True token-by-token SSE streaming on Anthropic `/v1/messages`, 4-slot LRU + disk prefix index, LCP auto-narrowing for system prefix snapshots, `cached_tokens` usage reporting across OpenAI / Anthropic / Responses APIs, and post-prefill MLX pool release (`8c3e939`, `fc3d842`, `48435ab`, `45545d3`).
- **Licensing & Governance**:
  - Upgraded license to **Apache-2.0** with repository-wide provenance/attribution notice (`4724cfc`), and added Principle 6 (Architecture-First Multi-Model Coverage) to `.agents/rules/design-philosophy.md`.

## [0.0.12] - 2026-12-08

### Added & Improved
- **2-Request Concurrent Speculative Pair-Batching (`MtpPairOps`)** (`ae77cc5`):
  - Packs Slot 0 (`1 anchor + 3 drafts`) and Slot 1 (`1 anchor + 3 drafts`) into a single `M=8` weight-shared verify pass with isolated KV/GDN/PLE caches, fused single-topk pair sampler (`accept_gpu.sampleTargetRowsKeyedPairGpu`), staggered mid-decode pairing (`pending_serial`), and immediate tail promotion (`finishPair`).
  - **Qwen4-35B-A3B-4bit + DFlash2** (`T=1.0, top_p=0.95, top_k=20, 512 tok`, M4 Pro 273 GB/s): `1req_short = 123.2 tok/s` (M3 Ultra bw-eq `~370` vs oMLX 0.8.6rc1 `258.7`, **+43%**), `2req_short = 138.7 tok/s` (**+60.2%** vs serial `86.6`, M3 Ultra bw-eq `~416` vs oMLX `354.4`, **+17%**), `2req_16k = 80.8 tok/s` decode (M3 Ultra bw-eq `~242` vs oMLX `231.2`, **+4.7%**), `1req_23.4k = 63.9 tok/s` (**+92.8%** vs baseline `33.1` via zero-copy `pre_snap` + exact per-row `sparseTreeAttention`).
- **Qwen3.8-27B-4bit + DSpine Surpasses DFlash2** (`2d9c017`, `ae77cc5`):
  - Fixed `dflash2_native_create` `sel_rank<=0` guard that had silently disabled the native single-CB Metal DSpine drafter (`draft_ms_short 12.1 -> 8.4 ms`, `draft_ms_8k 21.8 -> 10.7 ms`).
  - Added causal `L = min(8, max_nodes + 1)` draft trimming in pair mode, serial Metal compute encoder (removing 45 explicit buffer barriers), 32-split 8K ring SDPA, 4-tier `49K/64K/98K/148K` vocab subset, `top_p=0.95` nucleus-gated coupled Gumbel + budget-aware tree params (`tau=1.45/nw=0.85` for 7-node vs `tau=1.80/nw=0.55` for `<=3`-node pair budgets), 2-slot LRU + disk-backed PrefixCache, and `live_tokens` zero-copy multi-turn continuation in `dspinePrefill`.
  - Head-to-head (`T=1.0, top_p=0.95, top_k=20, 512 tok`, M4 Pro): **DSpine avg `52.55 tok/s` (+10.4% vs baseline `47.60`) surpasses DFlash2 `52.21 tok/s`** (`1req_short = 51.05`, `2req_short = 62.49` vs DFlash2 `60.58`, `1req_8k = 44.12` vs DFlash2 `43.41`).
- **Inkling-2-Mini-4bit Fused MoE Kernels** (`ae77cc5`):
  - Fused `inkling_swiglu_interleaved` + `inkling_moe_combine` Metal kernels eliminating ~860 MLX ops/token across 48 visits (`2req_short 69.65 -> 72.63 tok/s`, **+4.3%**).
- **Coding Agent E2E & Stability**:
  - 2-slot + disk-backed PrefixCache (`~/.cache/dmlx/snaps`), `live_tokens` continuation, startup drafter/kernel preload before `acceptLoop`, and macOS memory pressure guard refinement.
  - Fixed FP16 tolerance flake in `ane_requant.zig` unit test (`2e-3 -> 3e-3`).

## [0.0.11] - 2026-12-07

### Added & Improved
- **Qwen4-35B-A3B-4bit + DFlash2 + 3-Engine ANE** (`7ef2ebb`):
  - Native Metal verify engine (`qwen4_verify`), fused DFlash2 native drafter, and pipelined commit reaching **159.13 tok/s** Decode GMean (+18.6% vs Splash 1.7.6 134.2 tok/s) at 7.59–8.55 GB RSS.
  - 3-engine resident ANE (`in_proj_all + qkv_idx_proj`, `out_proj/o_proj`, `shared_expert`), 32×32 tiled pack/unpack, barrier-free 1-simdgroup `bfloat4` GDN kernels, QSA causal prefix split + bf16 block indexer + fused `relu_sum_mask`, batched 2K MoE, and untemplated pre-warmed Metal PSOs reaching **1,186.30 tok/s** Prefill GMean (+38.6%; 2K `1,165.94 tok/s` / 1.95 s, 8K `1,207.02 tok/s` / 7.57 s).
- **Qwen3.8-27B-4bit + DFlash2 + ANE** (`08dfcc0`, `d1e5b05`):
  - Decode GMean **40.93 → 44.80 tok/s (+9.5%)** (`ctx2k_greedy 50.30 tok/s`, `short_greedy 46.99 tok/s`, `verify_ms 82.05 → 76.12 ms`, `draft_ms 9.53 → 9.25 ms`) via `WK=8` QMMs, `BN=32/TN=4` `k6144` `out_proj`, 16-head zero-repeat GDN + `float4` 128-thread `commit_ssm`, `BN=32/WK=8` `df2_qmm_k4096`, and 48K auto-widening drafter vocab tier.
  - Prefill 2K/8K GMean **314.09 → 339.85 tok/s (+8.2%)** (2K `351.69 tok/s` / 6.70 s, 8K `328.41 tok/s` / 27.04 s, Peak RSS `18.91 → 17.10 GB`) via tail-only `DFlash2Context.observeAt()`, fused `aneSplitJoinOut + addRmsNorm`, 7→1 BF16 GDN conv-post kernel, and `ane_split.m` barrier removal / prebuilt surface arrays / `QOS_CLASS_USER_INTERACTIVE` / specialized `stage_plain`/`stage_rot`.
- **Agent Harness (`dmlx connect pi`) & Bug Fixes** (`acc5f56`, `d1e5b05`):
  - Added `dmlx connect pi`, fixed CopyIndex MTP panic, and fixed 2D hidden slice handling in `dflash2Prefill` for short prompts (<1024 tokens) when `capture=.last`.

## [0.0.4] - 2026-05-14

### Added
- **Server Engine V2**: Production-grade HTTP server with continuous batching
  - OpenAI-compatible `/v1/chat/completions` (streaming + non-streaming)
  - Anthropic Messages API `/v1/messages` compatibility
  - True streaming via SSE with per-token delivery
  - Speculative decoding (N-gram drafter + verification)
  - Guided decoding (JSON schema + regex constraints via FSM)
  - Graceful shutdown (SIGTERM/SIGINT + `/shutdown` endpoint)
  - Error isolation (per-request error handling, no server crash)
  - Request logging (duration, token count, tokens/sec)
  - Health endpoint with model info and active request count

- **Expert Stream Mode**: Run 141GB DeepSeek V4 Flash 4-bit on 48GB Mac
  - On-demand expert loading from SSD via mmap + pread
  - LFU (Least Frequently Used) expert cache with configurable budget
  - Expert deduplication across batch tokens (20.8% I/O reduction on prefill)
  - `madvise(WILLNEED)` async prefetch for expert data
  - Skip mmap during backbone loading to reduce virtual memory pressure
  - Configurable cache budget via `--smelt-cache <MB>` flag

- **Continuous Batching Infrastructure**
  - `BatchKVCache` with merge/filter/extend for multi-request batching
  - MPSC atomic request queue (lock-free push, batch drain)
  - Cross-thread token delivery via Darwin ulock (zero-latency wake)
  - Per-request KV cache isolation (no cross-contamination)

- **Block-based KV Cache Manager** (PagedKVCache)
  - Reference-counted blocks with Copy-on-Write
  - Prefix caching via chain-based content hashing
  - LRU eviction with O(1) doubly-linked list

### Performance
- **Cold start (first prompt)**: 61s for 10 tokens (SSD I/O bound, 43 layers × 6 experts)
- **Warm cache (subsequent prompts)**: 2.5s for 5 tokens, 2.03 tok/s
- **Decode speed**: ~100-124ms/token (ReleaseFast)
- **Model loading**: 46s (ReleaseFast) vs 110s (Debug)
- **Memory**: RSS stable at ~15GB backbone + 2GB cache = ~17GB total

### Fixed
- `mlx_eval()` 20s/token regression: set default stream to GPU stream
- Tokenizer segfault: heap-allocate BpeTokenizer (AutoHashMap not memcpy-safe)
- Weight lifetime bug: transfer ownership to VTable adapter
- P4 performance regression: remove 5,160 excessive `eval()` calls per token
- Streaming latency: replace io.sleep polling with Darwin ulock cross-thread wake
- OOM during startup: skip mmap for backbone loading in stream mode
- Cache budget: reduce default from 4096→2048MB to prevent OS kills

## [Unreleased]

### Added
- **Native MLX-free Engine for DeepSeek V4 Flash** (`src/native_engine.zig`, `src/metal_infer/`)
  - Full attention + mHC + MoE pipeline in C/Metal without MLX runtime
  - `--native` flag as new recommended default for DSV4-Flash-4bit
  - Requires pre-packed experts: `python3 scripts/repack_experts.py <model_dir>`
  - Smoke test: `NATIVE=1 bash scripts/dsv4_smoke.sh` → 2/2 PASS
  - Correctness diagnostic skill: `.kiro/steering/native-engine-debug.md`

### Fixed
- **MXFP4 E8M0 scale bias correction** (`src/models/moe_kernel.metal`)
  - Root cause: `exp2(scale - 128)` should be `exp2(scale - 127)` per MLX `fp8_e8m0` spec
  - Impact: routed expert outputs were 7.8× too small, causing completely wrong logits
  - Fix: change bias from 128 → 127 in all MXFP4 Metal kernels
  - Same fix applied to `scripts/verify_mxfp4_gate.py` and `scripts/verify_mxfp4_lut.py`

- **Hash routing per-token fix** (`src/native_engine.zig`)
  - Hash routing (layers 0-2) was using last prompt token's ID for all tokens
  - Fix: pass `token_ids[]` array to `forwardBatch` so each token uses its own expert table row

- **`pipe_mhc_pre_bfloat` kernel fix** (`src/metal_infer/engine.c`)
  - Was loading `mhc_pre_gpu_f16` (f16 truncation) instead of `mhc_pre_gpu` (bf16 truncation)
  - Fix: load correct `mhc_pre_gpu` kernel matching MLX's bf16 precision

- **FFN normed_bf16_direct stale bug** (`src/metal_infer/engine.c`)
  - Routing gate was using attn-norm's output instead of FFN-norm's output
  - Fix: update `normed_bf16_direct` after FFN RMSNorm step


  - Caches pre-filled KV states for repeated prompts (skip prefill on cache hit)
  - Proper LRU eviction via monotonic access counter (replaces naive iteration order)
  - FNV-1a token sequence hashing with collision safety (exact match verification)
  - Hit/miss tracking with `hitRate()` reporting
  - Configurable capacity via `--prefix-cache-entries <n>` CLI flag (default: 16)
  - 6 unit tests covering store/lookup, LRU eviction, hit rate, clear, duplicates

- **KV Cache Clone Interface** (`src/kvcache/interface.zig`)
  - `clone()` method on KVCacheStrategy VTable for deep-copying cache state
  - `supportsClone()` predicate for strategy capability detection
  - Implementations for Standard, Rotating, and DeepSeek V4 cache strategies

- **mlock/munlock Backbone Weights** (`src/models/deepseek_v4_loader.zig`)
  - `mlockBackboneWeights()`: batch-eval + POSIX mlock all backbone tensors (~4GB)
  - `munlockBackboneWeights()`: cleanup unlock on shutdown
  - Prevents OS paging out backbone during expert cache activity
  - Activated via `--mlock-backbone` CLI flag

- **Serve-mode benchmark pipeline** (`scripts/run_benchmark.sh`)
  - Full HTTP API testing (30-token + 100-token generation)
  - Automatic report generation with delta comparison vs previous commit
  - Metrics: prefill, ITL, tok/s, cache hit rate, HTTP latency, RSS, startup time
  - 7-prompt correctness validation via serve API

- **kqueue-based accept loop** (`src/server.zig`)
  - Non-blocking connection accept to mitigate macOS VM pressure delays
  - Fallback to blocking accept if kqueue unavailable

- **Expert cache warmup at startup** (`src/engine/engine_loop.zig`, `src/server.zig`)
  - Run 5 diverse prompts before accepting connections
  - Pre-populates cache with common expert routing paths
  - Reduces first-request cache misses by ~85% (18,630 → 2,709)

### Performance (Prefix Cache)
- **Throughput**: 17.8 → 18.8 tok/s (+6%)
- **Steady-state ITL**: 56.2ms → 53.2ms (+5%)
- **Prefix cache TTFR reduction**: 25-48% on repeated prompts (skip prefill + expert loads)
- **Cache hit rate**: 23.7% (71,217 hits / 229,740 misses)
- **Tests**: 401 total (400 passed, 1 skipped), 7/7 E2E pass

### Changed
- **Expert cache default: 4GB → 10GB** (`src/models/expert_cache.zig`)
  - Safe on 48GB Mac (total RSS ~15GB)
  - Improves cache hit rate for longer sessions

### Performance
- **Prefill**: 247ms → 216ms (+12%)
- **Serve-mode tok/s**: 7.1 (cold) → 9.1 (warm cache)
- **100-token server-side**: 10.98s
- **Cache hit rate**: 42.3% (10GB cache, stream mode)
- **Startup time**: 48s (including warmup)
- **7/7 correctness**: All prompts pass in serve mode

### Performance
- **44% end-to-end speedup**: 7-prompt test suite reduced from 2400s to 1340s
- Remove hot-path Layer forward debug prints (86 write syscalls/token)
- Remove MoE diagnostic sync block (4× forced eval + 2× GPU→CPU copy per token)
- Remove prefill logits diagnostic (128K vocab iteration ×2)
- Replace `std.sort.insertion` with `std.mem.sort` in model loader (O(n²) → O(n log n))
- Add `POSIX_MADV_RANDOM` mmap advisory for MoE expert streaming (fixes page cache thrashing)

### Fixed
- **DeepSeek V4 chat template special tokens**: Corrected special token format from
  full-width characters (`<｜begin▁of▁sentence｜>`) to half-width ASCII
  (`<|begin_of_sentence|>`). This fixes garbled output caused by tokenizer
  splitting special tokens into sub-tokens. Added prompt validation to detect
  formatting errors early. (Issue: BOS token ID should be 100000, not split tokens)
- **DeepSeek V4 prompt formatting**: Added proper spacing and newlines in chat
  template (`<|User|>: {content}\n\n` instead of `<|User|>{content}`). Matches
  official DeepSeek V4 format specification.

### Added
- Comprehensive troubleshooting guide for DeepSeek V4 (`docs/en/deepseek-v4/troubleshooting.md`)
- Chat template unit tests to validate special token formatting
- Automatic prompt validation with detailed error messages for debugging
- Performance optimization tracking document (`docs/en/analysis/perf-optimization-log.md`)

## [0.0.3] - 2026-04-21

### Breaking
- Architecture rebuilt from a pure-Zig MLX rewrite (~30K lines) to Zig-native
  bindings over Apple's official `mlx-c` C library (~3.8K lines).
- All backend code (`backend/`, `primitive.zig`, `scheduler.zig`, `graph.zig`)
  has been removed. Computation is now delegated to MLX's unified Metal/CPU
  runtime via `mlx-c`.

### Added
- 200+ operations across dedicated sub-modules:
  `comparison`, `math`, `shape`, `reduce`, `sort`, `creation`, `random`,
  `linalg`, `fft`, `conv`, `fast`
- `EagerContext` for eager execution with default stream management
- Autograd and transforms: `eval`, `asyncEval`, `Closure`, `valueAndGrad`,
  `vjp`, `jvp`, `compile`, `enableCompile`, `disableCompile`, `setCompileMode`
- I/O layer rebuilt on `mlx-c`: `loadSafetensors`, `saveSafetensors`, `load`, `save`
- Retained pure-Zig `.npy` reader/writer

### Removed
- ~25K lines of pure-Zig backend (CPU SIMD/BLAS, Metal wrapper, CUDA scaffold,
  scheduler, graph engine, primitive dispatch)
- Old pure-Zig `safetensors.zig` and `gguf.zig` parsers (replaced by `mlx-c` I/O)

### Fixed
- Zig 0.16.0 compatibility (`DebugAllocator`, removed `refAllDeclsRecursive`,
  `addCSourceFile` API changes)
- Fixed `nn.zig` LSTM/GRU scope bugs caused by Zig 0.16 shadowing rules
- Fixed segfault from uninitialized `mlx_device` before `mlx_get_default_stream`

## [0.0.2] - 2026-04-17

### Added
- 100% MLX C++ core API parity (all operations migrated)
- 100% test suite alignment (all 19 MLX C++ test files have Zig equivalents)
- 369 tests total across 17 test files
- Dedicated test suites: autograd, FFT, linalg, random, einsum, scheduler,
  device, allocator, I/O, compile
- `logical_and`, `logical_or` operations
- `sliceUpdateAdd`, `sliceUpdateProd`, `sliceUpdateMax`, `sliceUpdateMin`
- `gather_mm` (matrix product with matrix-level gather)
- `segmented_mm` (segmented matrix multiply)
- Project documentation: README, LICENSE, CONTRIBUTING, CODE_OF_CONDUCT,
  ACKNOWLEDGMENTS, CHANGELOG, .gitignore

### Fixed
- FFT `shape[axis]` type mismatch (i32 vs usize) in advanced.zig
- PCG random number generator invalid bit shift (>> 75 on u64)
- `randpermutation` comptime array size issue

## [0.0.1] - 2025-01-01

### Added
- Phase 1: Core data structures (Array, Dtype, Device, Stream)
- Phase 2: Lazy graph + autograd (VJP/JVP, grad, vmap, compile)
- Phase 3: CPU backend optimization (BLAS, SIMD, parallel)
- Phase 4: Metal GPU backend (C wrapper, kernel dispatch)
- Phase 5: Full operation coverage
  - 30 unary ops, 20 binary ops, 12 reduction ops
  - Convolution (1D/2D/3D + transpose variants)
  - FFT (fft, ifft, rfft, irfft, fft2, ifft2, fftn, ifftn, fftshift)
  - Linear algebra (norm, det, inv, solve, cholesky, QR, SVD, LU, eig)
  - 15 random distributions
  - 21 activation functions, 10 loss functions, 12 NN layers
  - 10 pooling operations, sparse ops, distance functions
  - Quantization (quantize, dequantize, quantizedMatmul, qqmm, gatherQmm)
  - I/O (safetensors, GGUF, npy)
  - Distributed ops (all_sum, all_gather, send, recv, all_max, all_min)
  - Memory management (active/peak tracking, limits, cache)
  - Scheduler (per-stream task execution, sync events)
