# Autoresearch: Muse-Glimmer-1.5-30B-MLX-4bit Native Metal Decode & 2K Prefill Optimization

## Objective
Maximize `Muse-Glimmer-1.5-30B-MLX-4bit` (52-layer Dense Q4 g64, `H=6656`, `I=19968`, `NH=32`, `NKV=2`, `HD=128`, 39 sliding-window=2048 RoPE + 13 NoPE full-attention layers, gated attention, centered RMSNorm, final_logit_softcapping=20.0, 14.95 GiB resident) decode and 2K prefill throughput on Apple M4 Pro (48 GB, ~255 GB/s effective DRAM BW) while preserving exact greedy determinism (`SELF=True`).

## Hardware Roofline (M4 Pro)
- Active text weights: **14.95 GiB** (15.6 GB)
- Decode (`M=1`) DRAM-bandwidth roof: `255 GB/s / 15.6 GB ≈ 16.3–17.0 tok/s`
- Baseline Decode: **~12.5 tok/s** (~74% BW) — gap caused by 32-bit `uint` loads & repeated per-word `scale/bias` reads in `muse_q4_*_gemv`
- Baseline 2K Prefill: **~77 tok/s** (~28s for 2K tok) — gap caused by `MAX_ENGINE_PREFILL_CHUNK=16` (137 chunks re-reading 15 GB weights each!) and not using shared `metal_prefill_gemm` (`BM=64×BN=64`) / `metal_prefill_attn` (FP32-MMA FlashAttention). Target: **400–850+ tok/s** (5–11×).

## Metrics
- **Primary**: `composite_score` = `sqrt(decode_tok_s * (prefill_2k_tok_s / 10.0))` (higher is better)
- **Secondary**: `decode_tok_s`, `prefill_2k_tok_s`, `prefill_2k_ms`, `decode_2k_tok_s`, `self_parity`

## How to Run
`./.auto/measure.sh` — builds `zig build -Doptimize=ReleaseFast`, starts `dmlx serve` on an ephemeral port, benchmarks short decode (2 runs + SELF parity) and cold 2K prefill + decode, and emits `METRIC` lines.

## Files in Scope
- `src/metal_infer/muse_glimmer_verify.{h,m,zig}`
- `src/models/muse_glimmer/native_runner.zig`
- `src/metal_infer/metal_prefill_gemm.{h,m}`, `src/metal_infer/metal_prefill_attn.{h,m}` (only if extending shared primitives cleanly)

## Constraints
- Exact greedy determinism (`SELF=True`) across repeated runs.
- `.auto/checks.sh` (`zig fmt --check` + `zig build test-native-only`) must pass.
- No weight downloads, no MLX dependencies.

## Optimization Roadmap
1. **Prefill Wide-Chunk + Shared `metal_prefill_gemm` (BM=64×BN=64)**: Raise `MUSE_MAX_VERIFY_TOKENS` / `MAX_ENGINE_PREFILL_CHUNK` from `16` to `256` (matching `runtime_config.prefillChunkSize()`), allocate prefill scratch buffers cleanly, and route Q4/BF16 linear projections for `n_tokens >= 16` through `dmlx_prefill_gemm_encode_q4_g64` / `_bf16` (skipping redundant `b_norm_f32` when Q4/BF16). Expected: 2K prefill `77 -> 400–700+ tok/s`.
2. **Prefill Shared `metal_prefill_attn` (FP32-MMA FlashAttention)**: Route `n_tokens >= 16` sliding-window (`window=2048`) and full-attention (`window=0`) layers through shared `dmlx_prefill_attn_encode` (or fused BF16 prefill SDPA) instead of `dmlx_kv_encode_flash_split` 16-tok decode kernels. Note: Muse Glimmer has `NH=32, NKV=2` (`gqa_ratio=16`); check whether `metal_prefill_attn` should support `gqa_ratio=16` (e.g., 2 TGs per KV head of 8 Q heads each) so ALL future 16:1 GQA models benefit automatically!
3. **Decode Q4 GEMV Bandwidth Saturation (12.5 -> 16+ tok/s)**: Upgrade `muse_q4_gemv_bf16`, `muse_q4_qkvg_gemv`, and `muse_q4_gate_up_swiglu_gemv` to 128-bit `uint4` (or `uint2` per lane = 64-elem group aligned) coalesced loads reading `scale/bias` once per 64-elem group, 2–4 output rows per simdgroup reusing `x` in registers, and `half`/`bfloat` bit-trick nibble dequant.
4. **Decode Memory & Dispatch Reduction**: Eliminate unused `out_f32` writes on pure Q4/BF16 paths (`muse_post_norm_add_next_norm`, `muse_q4_gate_up_swiglu_gemv`, `muse_flash_decode_merge_gate`), optimize `lm_head` (`V=202048`), and tune `MTLResidencySet` / encoder dispatch count.

## What's Been Tried
(Populated automatically as runs accumulate.)
