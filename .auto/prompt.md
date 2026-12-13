# Autoresearch: Comprehensively Surpass Splash Across All Models (Short & Long Context)

## Objective
Surpass Splash 1.8.0 across **all three** local model families (`Qwen4-35B-A3B-4bit`, `Inkling-2-Mini-4bit`, `Qwen3.8-27B-4bit`) on **both** Cold/Warm TTFT and Decode tok/s across short, 2K, and 8K contexts on Apple M4 Pro (48 GB, 273 GB/s), guided by first-principles Apple Silicon hardware rooflines (`docs/AGENT_E2E_OPTIMIZATION.md §5`).

### Exact Targets to Beat (Splash 1.8.0 M4 Pro Reference)
- **Qwen4**:
  - `short_cold`: `< 135.5 ms` (current `148 ms`)
  - `2k_cold`: `< 2,123 ms` (current `2,450 ms`)
  - `8k_warm`: `< 102.5 ms` (current `341 ms` — **biggest gap: ~200ms in `restoreState`!**)
  - `2k_decode`: `> 133.5 tok/s` (current `100 tok/s`)
  - Guard existing wins: `8k_cold < 8,582 ms`, `2k_warm < 126 ms`, `short_warm < 52.8 ms`, `short_decode > 175 tok/s`
- **Inkling2**:
  - `2k_cold`: `< 3,787 ms` (current `3,934 ms`)
  - `8k_cold`: `< 14,823 ms` (current `15,104 ms`)
  - `8k_warm`: `< 246.4 ms` (current `432 ms` — **big gap: ~185 ms!**)
  - `8k_decode`: `> 79.8 tok/s` (current `70.6 tok/s`)
  - Guard existing wins: `short_cold < 241.8 ms`, `short_warm < 142 ms`, `2k_warm < 227 ms`, `2k_decode > 74.6 tok/s`
- **Qwen3.8**:
  - Push `short_cold`, `2k_cold`, `2k_warm`, and `short/2k_decode` further toward M4 Pro roofline (273 GB/s, 6.09 TFLOPS).

## Metrics
- **Primary**: `surpass_score_ms` (ms, lower is better) — equal-weighted mean of `qwen4_score_ms`, `inkling2_score_ms`, `qwen38_score_ms` combining cold/warm TTFT and decode latency (`100000 / decode_tps`).
- **Secondary**: per-model `short/2k/8k` cold/warm TTFT and decode tok/s.

## How to Run
`./.auto/measure.sh` — builds `ReleaseFast` and runs `.auto/bench_all_models_surpass.py` across all 3 models with mandatory dual-needle recall checks at 2K/8K.

## Files in Scope
- `src/models/qwen4.zig`, `src/models/qwen4_qsa.zig`, `src/metal_infer/qwen4_verify.{h,m,zig}`, `src/metal_infer/qwen4_verify_kernels.h`, `src/metal_infer/qwen4_ane.{h,m,zig}`
- `src/models/inkling2.zig`, `src/models/inkling2_adapter.zig`, `src/metal_infer/inkling2_verify.{h,m,zig}`, `src/metal_infer/inkling2_verify_kernels.h`
- `src/models/qwen38.zig`, `src/metal_infer/qwen38_verify.{h,m,zig}`, `src/metal_infer/qwen38_verify_kernels.h`, `src/metal_infer/ane_split.{h,m,zig}`
- `src/model_registry.zig`, `src/engine/engine_loop.zig`, `src/metal_infer/dflash2_native.{h,m,zig}`

## Constraints
- `.auto/checks.sh` (Qwen4 8/8 tokenizer, 16/16 exact greedy oracle, >2048 QSA needle) AND 2K/8K dual-needle recall on all 3 models MUST pass on every run.
- Follow `.agents/rules/zig-style.md` (`zig fmt`, no empty `catch {}`, WHY-only comments).
- When modifying `*_kernels.h`, `touch` the including `.m` file so Zig recompiles the embedded MSL.

## High-Leverage Hypotheses Queue
1. **Qwen4 8K/16K warm TTFT (`341 -> ~100 ms`)**: Eliminate the ~200 ms `Qwen4SysPrefixSlot` `restoreState` / `raw_k` slice eval overhead (zero-copy `prefix_k/v` + lazy/batched `raw_k` & QSA `block_k` restore without re-slicing or re-evaluating 8K–16K KV tensors on every prefix hit).
2. **Inkling2 8K warm TTFT (`432 -> ~200 ms`)**: Profile & optimize `Inkling2` `restoreState` + warm-suffix prefill path at 8K (check if 8K warm suffix is falling back to MLX or doing O(N) KV copy in `restoreState` / `prefix_k/v` or `sliceUpdate`!).
3. **Inkling2 2K/8K cold TTFT (`3,934 / 15,104 -> < 3,500 / 13,500 ms`)**: Optimize Inkling2 long-context prefill (e.g., Metal 4.0 MPP or larger chunk / ANE split overlap / eliminate per-visit MLX overhead in `inkling2.zig`).
4. **Qwen4 2K cold TTFT (`2,450 -> < 2,100 ms`) & 2K decode (`100 -> > 135 tok/s`)**: Profile why Qwen4 2K cold is `2,450 ms` (chunk size / ANE split / QSA indexer overhead) and why 2K warm decode was `100 tok/s` vs 8K `123 tok/s` (check if 2K `kv_len < idx_budget` runs dense SDPA vs QSA or DFlash2 ring overhead).
5. **Qwen3.8 2K cold/warm TTFT & decode**: Apply native Metal 4.0 MPP + ANE optimizations to 2K chunks and warm-suffix prefill.
