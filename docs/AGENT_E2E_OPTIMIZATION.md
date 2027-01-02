# Coding Agent End-to-End Optimization & Model Adaptation Guide

This document captures the reusable architectural patterns and engineering invariants required to achieve low-latency, high-pass-rate local coding-agent execution (`pi`, `codex`, `claude-code`, `aider`, `cline`) across **any** model adapted in `dmlx`.

Read this before adapting a new model architecture, drafter, or server path for agent workloads.

---

## 1. Sampled Speculative Decoding Contract (`temperature > 0`)

Coding agents almost always send `temperature > 0` (`sampled` decoding), not greedy (`temperature == 0`).

- **Never leave a production drafter `greedy_only = true`**: `EngineLoop` will silently fall back to plain non-speculative decoding (`~2–3×` slower on every agent turn).
- **Prefer Coupled Gumbel-Max Tree Sampling (`draftTreeSampled` + `verifyTreeSample`) over chain-only speculative sampling**:
  - Wire `MtpOps.draftTreeSampled` and `MtpOps.verifyTreeSample` (calling `accept_gpu.sampleTargetRowsKeyedGpu` with per-position keys `anchor_pos + depth`) across every DFlash2 / DSpine adapter (Qwen4, Qwen3.8 DFlash2, Qwen3.8 DSpine, Inkling-2-Mini DFlash2).
  - **Nucleus-gated Gumbel noise**: In `selectTreeBestFirstHost` / `selectTreeFromTableHost`, only add Gumbel noise to plausible nucleus candidates (`det >= max_det - 5.0`) with tuned `(tau = 1.8, noise_w = 0.55)` so heavy-tailed Gumbel draws never promote low-probability tail tokens (which target `top_p=0.95`/`top_k=20` always reject) into precious tree slots. Empirically lifts Qwen4 sampled decode `+70.6%` (`77.8 -> 132.7 tok/s` at `T=0.6`; `123.3 tok/s` at `T=1.0`, bandwidth-equivalent to `~370 tok/s` on M3 Ultra).
  - **Shared tree `CopyIndex`**: In `src/engine/engine_loop.zig`, `copy_min=6, min_avail=3` with a 2-round miss cooldown captures lossless prompt/code repetition on all models with zero drafter cost.
- **Avoid dense `[vocab]` CPU logit materialization in `draft` (chain fallback)**:
  - If the drafter natively produces top-K candidates (e.g., DFlash2 top-16/32/64), implement `MtpOps.draftSparseBlock` using `sampling.sampleSparseCandidates(...)` to emit `(tokens, SparseDraftSupport)` directly without allocating/memsetting `[vocab]` arrays per step.
  - When `draft_cand_k < req.sampler.top_k` (e.g., DFlash2 `selector_top_k=16/32` vs default `top_k=50`), pad the tail of `SparseDraftSupport` with unused valid token IDs and `logq = -inf` so the distribution is mathematically exact and `accept_gpu.computeRoundWithDraftSupport` stays on the zero-copy sparse GPU path.
- **Avoid redundant `lm_head` work & silent `tree_mode` bailouts during `verify` + `accept`**:
  - Implement `MtpOps.verifyLogitsNative` returning the target head's native `bfloat16` logits (`accept_gpu` accepts `bfloat16` directly — converting `[L, 248K]` to `float32` doubles memory bandwidth).
  - When a native Metal verify kernel computes fused `lm_head` argmax (`p_lm_s1/s2`) for greedy mode, pass a sticky `skip_argmax` flag on sampled verify rounds (reset in `mtpPrefill`, NOT in `mtpVerifyTree` defer — otherwise a `CopyIndex` round resets it and triggers `NativeVerifyArgmaxOnly`, kicking the request out of `tree_mode`!). If a greedy-only native verify engine has private `b_mixed`, return `null` early on sampled verify instead of wasting `~150ms` on `call=1`.
  - Wrap lazy MLX `lm_head.apply(...)` in `verify_qmm.arm()` / `defer verify_qmm.disarm()` for quantized 4-bit batch verify.
- **Zero-Copy KV Slabs & Sparse Tree Attention at Long Context (16K–256K)**:
  - **Never retain FullAttn `k_cache`/`v_cache` in `verify`'s `pre_snap`** (`snapshotVerifyPreState` in `src/models/qwen4.zig`): holding a second reference bumps `refcount` to 2 and forces MLX `sliceUpdate` to copy all FullAttn KV slabs (`1.34 GB/round` at 23K context!) on every speculative round. Keeping `refcount == 1` makes `sliceUpdate` mutate in-place.
  - **Exact per-row Sparse Tree Attention (`sparseTreeAttention` in `src/models/qwen4_qsa.zig`)**: For sparse-attention models (`kv_len > idx_budget`), run GPU per-row `top_b` + `qsa_gather_kv_tree` instead of dense O(`kv_len`) SDPA and skip allocating the dense `[1, 1, S, kv_len]` mask. Do **not** max-pool `top_b` across tree rows (pooling drops 16K acceptance by ~6 pts because each tree row attends to distinct blocks). Together with zero-copy `pre_snap`, this lifted Qwen4 23.4K decode by **+92.8%** (`33.1 -> 63.9 tok/s`).

- **MoE Verify-Scaling Guard & Single-CB Native Verify (e.g., Inkling-2-Mini)**: Speculative tree verify only wins when `verify(M) / E[t] < decode(M=1)`. On Inkling-2-Mini-4bit (48 logical visits × 128 experts, top-8, mixed NVFP4 layers 0–19 + MXFP8 layers 20–23), MLX graph verify paid ~7.1 ms of deferred tail evaluation inside `accept` and had to gate sampled trees behind `DMLX_INKLING_SAMPLED_TREE=1`. Lowering the entire 48-visit verify + fused `lm_head + softcap` + single-pass Coupled Gumbel-Max sampler into one native Metal command buffer (`src/metal_infer/inkling2_verify.{h,m,zig}`) eliminated the MLX tail (`accept: 7.1 -> 0.3 ms`, `commit: 0.9 -> 0.1 ms`), automatically enabling 100% lossless sampled tree decode by default (`greedy_only = false`, escape hatch `DMLX_INKLING2_NO_NATIVE_VERIFY=1`).

### 1.5. 2-Request Concurrent Speculative Pair-Batching (`MtpPairOps`)

When 2 concurrent requests arrive (simultaneously via `awaitBurst` or staggered mid-decode via `EngineLoop.pending_serial` + `tryPopPairCandidate`), serializing them leaves 50% of memory bandwidth on the table.

- **Shared `MtpPairOps` contract (`src/generation.zig`, `src/engine/engine_loop.zig`)**:
  - Pack **Slot 0 (`4` rows: 1 anchor + 3 drafts)** and **Slot 1 (`4` rows: 1 anchor + 3 drafts)** into a single **`M = 8` (`4 + 4`)** weight-shared verify pass — staying squarely on the Apple Silicon `verify_qmm.sg8` / native single-CB hardware knee (`pair_nodes=3` beats `4` and `5` by ~25% on M4 Pro).
  - Share **100% of heavy weight reads** (embeddings, hyper-connections, GDN/FullAttn input & output projections, MoE / dense MLP, final norm, `lm_head`) while isolating per-slot KV/GDN/PLE caches and DFlash2/DSpine context rings.
  - **Fused single-topk pair sampler (`accept_gpu.sampleTargetRowsKeyedPairGpu`)**: When both slots share `(temperature, top_p, top_k)`, run the vocab-wide `selectTargetSupport` top-k/top-p filter **once** on `[S_A + S_B, V]` (saving ~4ms/round) and apply each slot's independent `(seed, positions)` on the tiny `[S_i, K]` slice.
  - **Critical async staging sync**: `dflash2_native_observe_decode` stages accepted tap rows in a single shared CPU-writable `buf_tap_gather` and returns asynchronously; always call `dflash2_native_sync` between Slot A and Slot B `observe` calls (and keep an MLX `ring.observe` fallback when native drafter is inactive).
  - **Seamless tail promotion (`finishPair(promote_slot1_to_slot0)`)**: When Slot A finishes first, deliver Slot A's final response immediately, swap Slot 1's live state into Slot 0, and finish Slot B at full single-request `M=8` speed.
- **Verified M4 Pro (273 GB/s) Results (`T=1.0, top_p=0.95, top_k=20, 512 tok`)**:
  - **Qwen4-35B-A3B + DFlash2 (Native Metal single-CB verify/draft/commit + ANE prefill)**:
    - Baseline -> Phase 1 + Phase 2 Native Metal optimizations (weight-shared single-CB `dflash2_native_observe_decode_pair`, QSA `block_k` 8× reuse + top-k register cache, hoisted GDN `bh/gh`, compact `M_lm<=8` pair head, fused `q4_moe_hc_combine_rmsnorm`, solo concurrent `commit_tree`, lane-0 `simd_broadcast_first` in `q4_gdn_commit_ssm`):
      - **Composite (`1req_short` / `2req_short` / `1req_8k`)**: `105.10 -> 124.24 -> 129.85 tok/s` (**+23.5%**; `1req_short = 128.61 tok/s`, `2req_short = 154.15 tok/s` [M3 Ultra eq. `~462 tok/s` vs oMLX `354.4 tok/s`, **+30%**], `1req_8k = 106.78 tok/s`, `draft = 2.70ms`, `verify = 2.00ms`, `accept = 25.80ms`, `rss = 9.77 GB`).
      - **Long context**: `2req_16k = 80.8 tok/s` decode (M3 Ultra eq. `~242 tok/s` vs oMLX `231.2 tok/s`, **+4.7%**), `1req_23.4k = 62.9–63.9 tok/s` (**+90–93%** vs baseline `33.1`).
      - **Budget-aware DFlash2 coupled-Gumbel discovery (lossless, `margin = 5.0`, `edge_w = 0.60`)**: Wide solo trees (`max_nodes >= 5`) peak at `tau = 1.60, noise_w = 0.85` (lifting solo acceptance `41.5% -> 47.2%` and 8K `32.6% -> 35.2%`), while narrow pair trees (`max_nodes <= 4`) peak at `tau = 1.80, noise_w = 0.55` (`58.4%` exact). Do **not** change `margin = 5.0` or `edge_w = 0.60`, and do **not** port DSpine's softmax nucleus gate to DFlash2's uncalibrated `unary + bilinear` score scale.
  - **Qwen3.8-27B + DSpine vs DFlash2** (native single-CB `qwen38_native_verify_tree_pair`, zero new Metal shaders, 74.2ms/round combined for 15.5 GB dense weights):
    - **Qwen3.8-27B + DSpine** (after fixing `dflash2_native_create` `sel_rank<=0` guard that silently disabled native Metal DSpine, causal `L=min(8, max_nodes+1)` draft trimming in pair mode, 2-slot LRU tap-row PrefixCache in `dspinePrefill`, `top_p=0.95` nucleus-gated coupled Gumbel + budget-aware tree params `tau=1.45/nw=0.85` for 7-node vs `tau=1.80/nw=0.55` for `<=3`-node pair budgets, serial Metal encoder removing 45 buffer barriers, 32-split 8K ring SDPA, and 4-tier `49K/64K/98K/148K` vocab subsets): **`avg = 52.55 tok/s`** (`+10.4%` vs `47.60` baseline, **surpassing Qwen3.8-27B + DFlash2 `52.21 tok/s`**) — `1req_short = 51.05 tok/s` (`draft = 8.4ms` vs DFlash2 `8.7ms`), `2req_short = 62.49 tok/s` (**+3.2%** vs DFlash2 `60.58`, M3 Ultra eq. `~187 tok/s` on a dense 27B model), `1req_8k = 44.12 tok/s` (**+1.6%** vs DFlash2 `43.41`, `draft = 10.7ms`).
    - **Key DSpine lesson**: DSpine's exact-sender table outputs calibrated `lm_head` logits (unlike DFlash2's uncalibrated unary+bilinear sum) and relies on the full 8192 sliding window at 8K (truncating to 512 or 2048 drops 8K `E[t]` by losing attention-sink context). Gating coupled Gumbel noise to the `top_p=0.95` cumulative softmax nucleus before adding `noise_w=0.85` lifts 7-node `E[t]` across both short and 8K prompts (`+2.6–2.9 tok/s`), while `<=3`-node pair budgets maximize `E[t]` (`3.02`, 169 rounds) with wider depth-1 hedging (`tau=1.80, noise_w=0.55`).
  - **Inkling-2-Mini-4bit + DFlash2** (single-CB `inkling2_verify.m` + native lossless Coupled Gumbel-Max sampler): `greedy_short = 65.88 tok/s` (`+4.7%` vs MLX `62.90 tok/s`, `41.6 vs 44.8 ms/round`), `sampled_short = 67.68 tok/s` (`+17.6%` vs MLX `57.53 tok/s`, 100% lossless at `T=1.0, top_p=0.95, top_k=20`), `2req_short = 72.6 tok/s` (MLX batched).

---

## 2. Unified Multi-Slot Prefix Caching & SSD Wear Control for Agent System Prompts

Coding agents prepend a large static system prompt + tool schema (`pi` ~10K, `claude-code` ~10K, `codex` ~10.5–13.5K tokens) to every request:

- **Single-slot turn caches miss on every fresh session**: If an adapter only keeps one boundary for the latest turn, starting a new task overwrites/misses the shared system prompt and pays a full cold prefill (`12–35s`).
- **Unified pure-Zig multi-slot prefix stack** (converged across all 8 native runners via `src/models/common/multi_slot_prefix.zig`, `src/metal_infer/paged_kv_pool.zig`, `src/metal_infer/prefix_block_tree.zig`, `src/metal_infer/block_l2_store.zig`, and `src/models/common/state_cache.zig`):
  1. **Zero-copy shared Full-Attention KV (`PagedKvStore` + `PrefixBlockTree`)**: All concurrent batch slots (`1..N`, where `N=1` is single-slot mode over the same pool) share immutable 16-token `hadamard_q8` blocks via refcounted global block IDs, allowing `pi`, `codex`, and sub-agents to share system prefixes in RAM with zero KV duplication.
  2. **Decoupled non-FullAttn boundary state (`StateCache`), `DKQ4` compaction & system-boundary pinning**: Only recurrent/sliding/tail/drafter states (`GDN`, `Conv1d`, `SQ8`/`DKQ4` sliding windows, `<16`-token tails, `DFlash2`/`DSpine` rings) are packed via `l2_codec.BlobWriter`. When SQ8 sliding-window state exceeds `128 MiB` (e.g., Gemma-4-31B 426 MiB -> 236 MiB; Muse-Glimmer 337 MiB -> 187 MiB), `metal_kv_cache.zig` automatically compacts snapshots to symmetric Q4_GS32 (`DKQ4`, 1.8× smaller, backward-compatible restore), and `MultiSlotPrefixManager` allocates `55%` of RAM prefix budget to `StateCache`. Reusable system-turn boundaries are pinned with `FLAG_SYSTEM_BOUNDARY` (`findSystemTurnBoundary`), and `.supersede_prefix_within` stays `0` so concurrent branching slots never evict each other's shared ancestor.
  3. **Async L2 persistence, Mode B L2 reuse & 5-layer SSD wear reduction**:
     - `StateCache` runs a bounded background `AsyncDiskWriter` (`std.heap.c_allocator`, queue depth 4) so CRC32C and disk writes never stall prefill/decode; `FLAG_SYSTEM_BOUNDARY` entries are always persisted while disposable rolling saves drop cleanly under backpressure.
     - Size-aware L2 state strides (`effectiveL2StateStride`: `<1 MiB -> 0`, `1..128 MiB -> 1024`, `>=128 MiB -> 2048` tokens; override `DMLX_PREFIX_L2_STATE_STRIDE`) plus optional 2-hit admission (`DMLX_PREFIX_L2_MIN_HITS=2`) cut rolling agent L2 state writes by `85–88%` (e.g., Qwen4 `20 -> 3`, Qwen3.8 `24 -> 3`), aligning hybrid KV block writes to state milestones and flushing only active leaf boundaries during `flushL2` on shutdown.
     - `BlockL2Store` debounces `index.bin` writes to every 64 new blocks (`1024` tokens) plus `flushDirtyIndex` on shutdown, and attaches to `PagedKvStore` via `attachL2ColdBacking` so Mode B evictions of already-persisted prefix blocks incur **zero** duplicate `.kvbin` writes and cold-fetch directly from `BlockL2Store` (with `onL2DiskSlotEvicted` migrating cold blocks before slot overwrite).
     - Mode B raises its proactive spill watermark to `92%` (optional `DMLX_NVME_LAZY_WRITE=1` writes only on eviction), skips permanently pinned `sink_blocks` and active `local_blocks` during Write-Behind, and `SsdWriteGuard` persists its daily quota in a 24-byte atomic `ssd_quota.v1` file across server restarts.
  4. **Lossless server-side multi-turn continuation (`AssistantTurnCache` + `registerGeneratedTokenPrefix`)**: Even when agent clients (`pi`, `codex`) omit historical `reasoning_content` or reformat tool-call JSON on Turn `N+1`, `ResponseStore` caches the last 64 generated raw assistant bodies and `tokenizeMessages` restores `msg.raw_assistant_body` verbatim while `registerGeneratedTokenPrefix` registers `(prompt_text ++ raw_generated -> prompt_tokens ++ clean_gen_tokens)` in `token_prefix_cache`. This preserves byte-exact and token-ID-exact decode-end prefix parity across `qwen4`, `chatml`, `inkling`, `muse_glimmer`, and `gemma4` (including Gemma 4 post-tool continuation).
  5. **Live-slot zero-restore continuation & lazy save-on-evict (`multi_slot_prefix.zig`, `native_dflash2.zig`)**: Across all multi-slot native runners (`CAbiRunner` [Gemma 4, Muse Glimmer], `Qwen3.8`, `Qwen4`, `Inkling-2-Mini`, and `GenericNativeRunner`), `reset()` / `releaseSlot(0)` retains slot 0 live without syncing, compressing, or wiping GPU/recurrent/drafter state when prefix caching is active (`live.len >= 32`, `pos == live.len`, `pkv.sessionCommittedTokens(0) == live.len`, non-vision). When Turn `N+1` strictly extends slot 0 (`tokens.len > live.len`) with no longer RAM `StateCache` match (`> live.len + 16`) and `NativeDFlash2.prepareLiveContinue` confirms `ring_fed == live.len`, prefill continues directly on slot 0 with **0 bytes saved/restored** (`live-slot continuation`). On branch divergence, eviction, slot `> 0` prefill, or `deinit()`, the deferred decode-end boundary is lazily flushed into `StateCache` + `PrefixBlockTree` + `BlockL2Store`. Verified fresh-server L2 restart speedups at 24K–32K context on M4 Pro: Gemma 4 `213.5 s -> 4.61 s` (`46.3×`), Muse Glimmer `69.6 s -> 1.02 s` (`68.3×`), Qwen3.8 `124.9 s -> 3.34 s` (`37.4×`), Qwen4 `38.2 s -> 1.16 s` (`33.1×`), all with `100%` needle recall.
  6. **Uniform telemetry & startup preload**: Every runner reports hits via `RestoredBoundary.recordHitTelemetry` to `/metrics` (`dmlx_prompt_cached_tokens_total`, `dmlx_prefix_ram_hits_total`, `dmlx_prefix_l2_hits_total`) and `[RequestLog]` (`cached_tokens`, `delta_tokens`, `decode_tps`). All 3 APIs report cached tokens (`usage.prompt_tokens_details.cached_tokens`, `usage.cache_read_input_tokens`, `usage.input_tokens_details.cached_tokens`). Initialize drafters, Metal pipelines, and resident ANE programs eagerly during `init()` before accepting HTTP connections so Request 1 never stalls on first-use compilation.
- **Long-context KV sizing & Mode A sparse verify**: For hybrid GDN + Full-Attention models (Qwen4: 10 Full-Attn layers; Qwen3.8: 16 Full-Attn layers) and dense global-layer models (Muse-Glimmer, Gemma 4), `hadamard_q8` paged blocks cut Full-Attn KV by `2×` vs BF16, automatically engage zero-sync GPU DC-Box Mode A sparse decode/verify past `16K` (`DMLX_PAGED_SPARSE_VERIFY_BLOCKS=1024`, `DMLX_PAGED_SPARSE_VERIFY_TOPK=256`; set `0` to disable), and engage Mode B NVMe tiering past the configured UMA RAM budget. When running `>180K` multi-session workloads, tune `--prefix-cache-mb`, `--kv-bits 8`, `DMLX_NVME_LAZY_WRITE=1`, `DMLX_PREFIX_L2_MIN_HITS=2`, or `DMLX_PREFIX_L2_STATE_STRIDE`.

---

## 3. Reasoning Effort & Tool-Loop Discipline

- **`DMLX_CHAT_EMPTY_THINK=1` vs `DMLX_CHAT_REASONING_EFFORT=low`**:
  - Forcing empty `<think></think>` suppresses multi-step planning and drops complex coding benchmark pass rates (e.g., Qwen4 `2/4 -> 4/4` when switched to `DMLX_CHAT_REASONING_EFFORT=low`).
  - Default recommendation for local coding agents: `DMLX_CHAT_REASONING_EFFORT=low` (or harness `--thinking low`).

---

## 4. macOS Memory Guard, Page-Cache & Multi-Protocol Agent Hardening

- **Transient 503 prevention, idle chunk reclamation & `Retry-After` (`src/server/state.zig`, `src/server/http.zig`, `src/engine/engine_loop.zig`)**: Large `pread`/mmap weight files and multi-slot KV working sets can transiently trip `.critical` pressure during concurrent 2-agent decode. Before rejecting with `503`, `ServerState.reclaimAndCheckPressure()` trims idle prefix/PagedKV chunks (`PagedKvStore.reclaimEmptyChunks`) and re-samples `memory.samplePressureLevel(0.92, 0.95)`; all `429`/`503` responses include `Retry-After: 2`. Metal `.metalbin` shader caches under `~/.cache/dmlx/metal` are automatically LRU-pruned to 256 MiB / 128 files.
- **Disconnect cancellation & SSE keepalive across ALL 3 agent APIs**: OpenAI `/v1/chat/completions` (`streaming.zig`), Anthropic `/v1/messages` (`anthropic.zig`, `event: ping`), and OpenAI `/v1/responses` (`responses/mod.zig`, `: keepalive`) all run `watchDisconnect` (canceling prefill/decode immediately on client Ctrl+C/Escape) and emit 5s SSE keepalives during long cold prefills.
- **True token-by-token Anthropic `/v1/messages` streaming (`src/server/anthropic.zig`)**: `AnthropicStreamEmitter` sets `.streaming = true` on `RequestConfig`, emits `message_start` immediately (~2ms) with 5s `event: ping` keepalives during prefill, streams Qwen (`<think>...</think>`) and Inkling reasoning live as `thinking_delta`, streams prose live as `text_delta` while holding back trailing tool-call open markers (`<tool_call>`, `<|python_tag|>`, `<|tool|>`) so raw markup never leaks, and emits structured `tool_use` / `input_json_delta` blocks before `message_delta` + `message_stop`.
- **Agent message compatibility (`src/server/openai.zig`)**: Normalize `role: "developer"` to `"system"` for ChatML/model templates, and gracefully tolerate empty or malformed historical `tool_calls[].function.arguments` JSON so an agent harness can feed back a tool-parse error on Turn N+1 without triggering a 400/500 loop crash.

---

## 5. First-Principles Apple Silicon Performance Playbook (Roofline-Driven, Model-Agnostic)

Never optimize blindly by chasing competitor numbers. Every model adaptation should be diagnosed and engineered from Apple Silicon hardware rooflines first, using the same model-agnostic architectural patterns across dense, MoE, hybrid GDN/linear-attention, and Loop-Transformer architectures.

### 5.1. Roofline-First Diagnosis (Measure Hardware Bounds Before Coding)

Compute two hardware lower bounds for the target chip (e.g., M4 Pro: `273 GB/s` DRAM BW, `~220 GB/s` real Q4 streaming BW, `6.09 TFLOPS` BF16 peak):

- **Decode / Speculative Verify lower bound**:
  `T_verify_min = active_weight_bytes / real_dram_bw`
  - Example: `6.5 GB` active Q4 weights / `220 GB/s` = `29.5 ms`. When measured verify is within `1.0–1.15×` of `T_verify_min`, single-step weight bandwidth is saturated; further gains come from increasing accepted tokens per verify (`E[t]`), weight-shared pair batching (`4 + 4`), or shrinking active bytes (quantization), not micro-tuning inner loops.
- **Prefill lower bound**:
  `T_prefill_min = max(2 * active_params * S / bf16_tflops, active_weight_bytes / real_dram_bw)`
  - When measured prefill is `> 1.5×` above `T_prefill_min`, profile per-stage wall time (`embed / QKV / attn / MoE / norm / ANE / sync / restoreState`) to locate the exact bottleneck: MLX graph fallback, redundant weight reads across small chunks, unfused intermediate DRAM traffic, unaligned tile padding, or serial host/GPU sync stalls.

### 5.2. Prefill Architecture Tiers: Native Metal Single-CB vs. Two-Step Metal 4.0 MPP + ANE

Different prompt lengths sit on opposite sides of the compute/bandwidth knee and require distinct dispatch paths:

1. **Short Cold Prompts & Warm Suffixes (`S <= 512..768` tokens) -> Native Metal Single-CB Chunked Prefill (`chunk <= 64`)**:
   - Eliminates MLX graph construction, command-buffer submission overhead, and per-layer synchronization.
   - At `S <= 64`, one command buffer per chunk keeps short cold TTFT (`140–230 ms`) and warm-suffix TTFT (`45–120 ms` on 2K context) close to the weight-read roofline.
   - **Critical cold-length gate**: Never send multi-thousand-token cold prompts (`S > 768`) through `chunk = 64` native prefill on large MoE/dense models — `2048 / 64 = 32` chunks reads all weights 32× instead of 2×. Switch cold prompts above the crossover (`~768` tokens) to the two-step ANE + GPU large-chunk path (`chunk = 1024..2560`).
2. **Long Cold Prompts (`S > 768` tokens) -> Metal 4.0 MPP Double-Buffered GEMM + Tile-Aligned ANE Split**:
   - **Double-buffered Metal 4.0 `mpp::tensor_ops::matmul2d` (`BM = 64, BN = 64`)**: Double-buffer shared-memory tiles `Bs[2][64 * 64]` (16 KB, 1 threadgroup barrier per group) to hit `~6.01 TFLOPS` (`98.7%` of M4 Pro BF16 peak) on dense prefill projections (`S >= 64`).
   - **Tile-aligned ANE/GPU split**: When splitting a prefill chunk into Half A (GPU) and Half B (ANE), align Half A down to a `BM = 64` tile multiple (`na = (na / 64) * 64`) whenever naive halving wastes an extra 64-row tile (e.g., `320 + 363 = 11` tiles vs. `342 + 341 = 12` tiles, saving `8.3%` FLOPs).
   - **Apple ANE operational constraints**:
     - ANE IOSurface row counts must be multiples of 64 (64-byte alignment); pad internally and slice outputs cleanly.
     - Keep `ane_split_prepare` serial — concurrent weight staging thrashes unified DRAM bandwidth.
     - Set the ANE split queue watchdog timeout high enough to cover full multi-layer chunk wall time (`>= 20s`, never `2s`): a short watchdog falsely triggers `error.AneSplitQueue` on `> 700`-token dense chunks and permanently disables ANE offload for the rest of the process lifetime.
   - **Two-step chunking (`forwardAneTwoStepChunk`)**: Overlap ANE dense projections of Half B with GPU attention/MoE of Half A using `MTLSharedEvent` synchronization, keeping ANE engines resident across requests.
   - **Exact FP32 MMA SDPA in prefill, Split-K paged warm-suffix prefill/verify & dense split-K verify (`simdgroup_matrix<float, 8, 8>`)**:
     - Use software-pipelined `bfloat16_t` TG tiles (`ks`/`vs`) + streaming L1 `Q` (0 `qf` regs) + register-only `simd_shuffle_xor`/`fast::exp2` online softmax (zero TG score round-trip), skipping V tile loads whenever `k_eq_v != 0` in both `SPLIT_D` and non-`SPLIT_D` paths (`metal_prefill_attn.metal`). On Qwen3.8 `2k_cold` (ANE mixer) this cut `-662 ms` (`6,010 -> 5,348 ms`) and `-25.5 ms` on `2k_warm`; on Qwen4 `2k_warm_decode`, sharing 1 cooperative K/V read across all 8 GQA heads × `S <= 8` verify rows (`q4_full_dense_tree_sdpa_split_mma`, 32× less KV traffic) boosted decode by `+11.9%`.
     - **Split-K Paged Prefill & Verify-Tree MMA (`dmlx_kv_paged_prefill_mma_split_tpl<HD>`, `S = 4..64`, `n_iter_blocks >= 64`) & Non-NAX Wide-K `BM=32` MPP (`M = 17..96`)**: Short agent warm-turn deltas (`S = 4..64`) and speculative verify trees (`L = 5..8`) at `>= 1K` context under-fill GPU cores under 1-split paged MMA (`n_kv_heads * ceil(S/8)` TGs). Splitting the sealed Hadamard-Q8 block loop across GPU cores with zero-spill `SD=1/2/4` (`DF=16`) + streaming L1 `Q` + vectorized HQ8 dequant into existing `scratch.b_part_o` / `b_part_ml` (`0 B` extra scratch RAM) delivers `1.35–2.46×` kernel speedups on M4 Pro (keep `S <= 3` on scalar `dmlx_kv_paged_sdpa_split_hq8`, and route `HD=512` non-tree prefill `S >= 16, n_heads >= 16` to 1-split `BQ=32` MPP [`1.11–1.69×` faster at `12K`]). For non-NAX FP16 linear projections with `K > 4096` (`M = 17..96`), expanded `BM=32` Split-K MPP (`8 MiB` lazy slot ring) + `sg4_32x64_f16` (`bm32FillOk`: `K <= 12288` or `((M - 1) & 31) >= 16`) eliminates the `u4_m16` `2×` step at `M = 49..64` (`1.18–1.55×` per-GEMM; Gemma 4 12K `delta=51..63` warm prefill `930–951 -> 770–826 ms`, `delta=21..24` `470 -> 393–399 ms`, `verify_ms` `175.85 -> 133.81 ms`, `non_verify_ms` `14.11 -> 11.35 ms`, `decode_tps` `22.8 -> 28.4 tok/s` with 4-tier `64K/96K/144K/192K` adaptive `vocab_split`).
     - **Proven Apple M4 anti-patterns**:
       1. Never use FP16 `simdgroup_matrix<half, 8, 8>` for `P@V` (`half(p)` rounding flips greedy tokens).
       2. Never add per-block `threadgroup_barrier`s on 4-token sparse/QSA blocks (128 barriers/TG regressed Qwen4 8K decode by `-14%`; keep L1-cached barrier-free reads).
       3. Never split 128-bit `vec<half, 8>` loads into `half4` or hoist 16-entry dequant buffers in `sg32`/`sg40` QMMs (`+36–50%` regression), and never fuse 18-buffer multi-projection verify QMMs into a single branchy kernel (`-7–15%` verify regression).
     - Pin static weight buffers with `MTLResidencySet` (macOS 15+) on every native Metal verify/prefill engine, and align short-cold chunk sizes (`40+40` vs `32+32+16` for `S <= 80`) to minimize full weight passes.

### 5.3. MoE Sorted-Dispatch Fusion & Progressive `CopyIndex`

- **Sorted MoE Prefill Fusion**:
  1. Fuse `sort_prep` into a single pass computing O(N) inverse permutation, `eids`, and `source_rows` (eliminating a second radix `argsort`).
  2. Pass `lhs_indices` directly into `mlx_gather_qmm` (eliminating the `x_sorted` materialization copy).
  3. Fuse interleaved SwiGLU (`gate` + `up`) and fuse `unsort + weighted combine` into one reduction kernel to eliminate intermediate `[S * top_k, H]` DRAM round-trips.
- **Progressive `CopyIndex` Ramp-Up (`7 -> 15 -> 31 -> 63`)**:
  - Long contexts (`8K–32K+`) contain frequent accidental 6–8 token n-gram collisions. Jumping directly to `sg64` on the first match wastes a `~134 ms` verify pass when the continuation diverges.
  - Start `CopyIndex` speculative draft length at `7` and ramp `7 -> 15 -> 31 -> 63` only on consecutive full accepts (`src/engine/engine_loop.zig`).

### 5.4. Long-Context (2K–32K+) Scaling Invariants

Every new model must satisfy these five invariants to prevent silent performance collapse or accuracy corruption beyond 2K tokens:

1. **No hidden 4K caps**: Keep `mtp_serial_max_prompt >= 32768`, DSpine/DFlash2 RAM tap/KV caches `>= 16384`, and never cap native warm-suffix prefill at `2048`/`4096` (gate on *suffix length* `ids.len <= 128`, not total context length).
2. **Multi-chunk system-prompt boundary detection**: Search for `<|im_end|>` / `<|end_message|>` across **all** prefill chunks until `!sys_snapped`, not only on `pos == 0`, so `> 4K` system prompts snapshot cleanly.
3. **Two-segment zero-copy prefix KV + Native Sparse Attention in BOTH verify AND warm prefill**:
   - Keep `prefix_k/v` read-only and append `tail_k/v` in-place (`refcount == 1`).
   - Wire native sparse/QSA attention (e.g., `p_qsa_norm_rope -> p_qsa_block_scores -> p_qsa_topk_blocks -> p_full_qsa_sdpa_split -> p_full_qsa_sdpa_merge` with causal-chain `b_row_parent` and 64-bit `anc_mask` for `S <= 64`) into `native_prefill_chunk` whenever `qsa_n_complete > qsa_block_topk`, not only in `verify_tree`.
   - Avoid per-layer `raw_k` slice evals during `restoreState` on 8K–16K prefix hits; batch or defer metadata slicing so warm TTFT stays bound by the suffix prefill (`< 150 ms`).
4. **Full-window drafter KV ring snapshots in prefix slots**:
   - For multi-layer drafters (e.g., 5-layer DFlash2 with `ring_slots = 256`), snapshot the full `ring_k[L]`, `ring_v[L]`, and `ring_pos` (~2.5 MB) directly inside `MtpTapSlot` and restore via `0.15 ms` `memcpy` (`restoreDf2RingFromSlot`) rather than replaying sequential `observe_decode` CBs or saving truncated tap rows (`64/256` leaves 192 zero-filled slots when `ring.fed > 256` and collapses acceptance from `~57%` to `~20%`).
5. **Mandatory Long-Context Dual-Needle Recall Gate**:
   - Short (`<= 512`-token) parity tests do **not** catch half-split KV/RoPE parameter mismatches or recurrent-state grid bugs that only trigger when `seq_len > chunk_half`.
   - Always test **dual-needle recall** at **2K and 8K+** with `PRIMARY_KEY` near token `~10` (Half A) and `SECONDARY_KEY` near token `N - 20` (Half B), verifying exact recall of both keys on both cold and warm-prefix requests.

---

## 6. New-Model Coding-Agent Readiness Checklist

Before shipping a new model or drafter in `dmlx`:

1. **Drafter discovery & tree-depth v3 calibration**: Document and verify `--speculative-mtp 7` auto-discovery (and explicit override env vars such as `DMLX_QWEN4_DFLASH2_DIR`, `DMLX_QWEN38_DFLASH2_DIR`, `DMLX_QWEN38_MTP_DIR`), confirm branching drafters report via `observeRoundTreeWithCal(..., treeMaxDepth(parents))` so `~/.cache/dmlx/calibration/*.json` stays at `version = 3` without `0.05` floor distortion, and verify long-context draft-width caps where verify scales with width (e.g., Inkling-2 `cur_pos >= 2048` cap `4`).
2. **Verify sampled speculative engagement**: Check `/metrics` (`dmlx_mtp_rounds_total`, `dmlx_mtp_avg_accepted_drafts`, `dmlx_mtp_acceptance_rate`, `dmlx_mtp_verify_seconds_sum`) on a `temperature > 0` request — confirm no `greedy-only` fallback, Mode A async paged seal on 16-token boundaries, and no `slower than plain` bailouts.
3. **Verify multi-turn + cross-session PrefixCache hits & SSD wear bounds**: Confirm `dmlx_prefix_ram_hits_total` / `dmlx_prompt_cached_tokens_total` and `[RequestLog]` `cached_tokens`/`delta_tokens` achieve `100%` decode-end hit rates on turns 2..N (with zero-overshoot `trimSlotForPrefixSave` on early-stop turns and `shouldSavePromptEnd` skipping redundant warm-turn intermediate snapshots on heavy `>= 1 MiB` state models when `delta < 512`), verify `l2_state=true` occurs only at system boundaries / `1024–2048` token milestones (asynchronously off the hot path), and check fast warm-suffix TTFT + full drafter acceptance at **2K and 8K+** (plus Mode A sparse decode/verify at `>= 16K`).
4. **Long-context dual-needle recall gate**: Confirm exact recall of both `PRIMARY_KEY` (Half A) and `SECONDARY_KEY` (Half B) at **2K and 8K+** on both cold and warm-suffix requests.
5. **Run the reproducible E2E harness**: Run `make test-agents-fast` (smoke gate) and `make test-agents` (`scripts/run_agent_e2e.py` / `benchmarks/pi_agent_bench/run_pi_bench.py`) for both `pi` and `codex`, verifying zero server faults (`[metal-guard]`, `[metal-watchdog]`, `panic:`) and saving raw logs + `/metrics`.
