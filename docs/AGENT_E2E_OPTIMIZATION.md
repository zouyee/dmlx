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

## 2. Multi-Slot Prefix Caching for Agent System Prompts

Coding agents prepend a large static system prompt + tool schema (`pi` ~1.5K, `claude-code` ~10K, `codex` ~13.5K tokens) to every request:

- **Single-slot turn caches miss on every fresh session**: If an adapter only keeps one `prefix_snap` for the latest conversation turn, starting a new task overwrites/misses the shared system prompt and pays a full cold prefill (`12–45s`).
- **Required 2-slot + disk-backed pattern** (unified in `Qwen4VTableAdapter` & `Qwen38VTableAdapter` in `src/model_registry.zig`):
  1. `prefix_snap`: tracks the latest conversation turn (100% hit rate on multi-turn tool loops).
  2. `sys_prefix_snaps` (4-slot LRU + persistent disk index `index.txt` + `resolveAgentPrefixBoundary`): on a cold prefill, first consult `{dir}/index.txt` (`loadBestDiskSnapshot`) so even Request 1 after a server restart hits the previously learned static prefix (`700/713` in `590ms`); otherwise locate the **second-to-last `<|im_end|>`** before the user turn or automatically narrow to the exact longest common prefix (LCP) when a subsequent session diverges inside the system prompt tail (e.g., per-task temp `cwd` or timestamp). 4 LRU slots let concurrent heterogeneous agents (`pi` + `codex` + sub-agents) coexist without evicting each other (verified: `codex` 4-task request hit rate `82.6% -> 93.5%`, token reuse `81.5% -> 90.5%`, E2E effective throughput `53.5 -> 73.0 tok/s`; concurrent `pi` 2/2 + `codex` 2/2 = **4/4 PASS** with 11 live `MtpPairOps` pairs and 0 `503`s). All 3 APIs report real cached prompt tokens (`usage.prompt_tokens_details.cached_tokens`, `usage.cache_read_input_tokens`, `usage.input_tokens_details.cached_tokens`).
  3. **Batched snapshot clone/eval**: Replace per-layer `.eval()` loops in `snapshotState`/`restoreState` with lazy cloning + a single batched `mlx_eval(vec)` (saves ~70ms/restore on 64-layer models).
  4. **Zero-copy live-state continuation (`live_tokens`)**: Track exact tokens materialized in live KV/GDN/DFlash2 state across `prefill` + `commitTree` so non-thinking / `reasoning_content`-preserving multi-turn clients continue directly on live GPU state without re-prefilling the model's own reply.
  5. **Startup drafter & kernel preload BEFORE `acceptLoop`**: In `src/server.zig`, call `ops_mtp.enable()` and `accept_gpu.precompileKernels()` **before** binding/accepting HTTP connections so `/health` only reports ready once the drafter is loaded (eliminates `~760ms` of Request 1 `queue_ms` stall across all models).
- **Long-context KV sizing**: For hybrid GDN + Full-Attention models (Qwen4: 10 Full-Attn layers = 20 KB/tok bf16; Qwen3.8: 16 Full-Attn layers = 64 KB/tok bf16), 215K context fits comfortably in 48 GB RAM (`~5 GB` bf16 / `~2.7 GB` 8-bit KV on Qwen4). When running `>180K` multi-session workloads, raise `--prefix-cache-mb` or enable quantized KV (`DMLX_QWEN4_KV_BITS=8` / `--kv-bits 4`).

---

## 3. Reasoning Effort & Tool-Loop Discipline

- **`DMLX_CHAT_EMPTY_THINK=1` vs `DMLX_CHAT_REASONING_EFFORT=low`**:
  - Forcing empty `<think></think>` suppresses multi-step planning and drops complex coding benchmark pass rates (e.g., Qwen4 `2/4 -> 4/4` when switched to `DMLX_CHAT_REASONING_EFFORT=low`).
  - Default recommendation for local coding agents: `DMLX_CHAT_REASONING_EFFORT=low` (or harness `--thinking low`).

---

## 4. macOS Memory Guard, Page-Cache & Multi-Protocol Agent Hardening

- **Transient 503 prevention, post-prefill pool release & `Retry-After` (`src/server/state.zig`, `src/server/http.zig`, `src/engine/engine_loop.zig`)**: Large `pread`/mmap weight files and post-prefill MLX buffer pools (`~14.5 GB` after a 16K prefill) can transiently trip `.critical` pressure during concurrent 2-agent decode. `EngineLoop.maybeClearMlxPool` now immediately flushes the MLX buffer pool right after large Slot-A/Slot-B prefills (before decode starts), eliminating transient `.critical` 503s in concurrent `pi`+`codex` workloads (`critical_503: 1 -> 0`, Peak RSS `9.94 GB`). Before rejecting with `503`, `ServerState.reclaimAndCheckPressure()` also flushes `mlx_clear_cache()` and re-samples `memory.samplePressureLevel(0.92, 0.95)`; all `429`/`503` responses include `Retry-After: 2`.
- **Disconnect cancellation & SSE keepalive across ALL 3 agent APIs**: OpenAI `/v1/chat/completions` (`streaming.zig`), Anthropic `/v1/messages` (`anthropic.zig`, `event: ping`), and OpenAI `/v1/responses` (`responses/mod.zig`, `: keepalive`) all run `watchDisconnect` (canceling prefill/decode immediately on client Ctrl+C/Escape) and emit 5s SSE keepalives during long cold prefills.
- **True token-by-token Anthropic `/v1/messages` streaming (`src/server/anthropic.zig`)**: `AnthropicStreamEmitter` sets `.streaming = true` on `RequestConfig`, emits `message_start` immediately (~2ms) with 5s `event: ping` keepalives during prefill, streams Qwen (`<think>...</think>`) and Inkling reasoning live as `thinking_delta`, streams prose live as `text_delta` while holding back trailing tool-call open markers (`<tool_call>`, `<|python_tag|>`, `<|tool|>`) so raw markup never leaks, and emits structured `tool_use` / `input_json_delta` blocks before `message_delta` + `message_stop`.
- **Agent message compatibility (`src/server/openai.zig`)**: Normalize `role: "developer"` to `"system"` for ChatML/model templates, and gracefully tolerate empty or malformed historical `tool_calls[].function.arguments` JSON so an agent harness can feed back a tool-parse error on Turn N+1 without triggering a 400/500 loop crash.

---

## 5. New-Model Coding-Agent Readiness Checklist

Before shipping a new model or drafter in `dmlx`:

1. **Drafter discovery**: Document and verify `--speculative-mtp 7` auto-discovery (and explicit override env vars such as `DMLX_QWEN4_DFLASH2_DIR`, `DMLX_QWEN38_DFLASH2_DIR`, `DMLX_QWEN38_MTP_DIR`).
2. **Verify sampled speculative engagement**: Check server logs on a `temperature > 0` request — confirm **no** `drafter is greedy-only` fallback, `draft` `< 4ms/round`, and no `slower than plain` bailouts.
3. **Verify multi-turn + cross-session PrefixCache hits**: Confirm `[...] prefix cache HIT` on turns 2..N and `sys-prompt prefix cache HIT` on fresh task starts.
4. **Run the reproducible E2E harness** (`benchmarks/pi_agent_bench/run_pi_bench.py`) for both `--harness pi` and `--harness codex`, and save `report.json` under `artifacts/`.
