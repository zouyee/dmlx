# Autoresearch: Beat Splash TTFT Across All Models (Qwen4, Qwen3.8, Inkling2)

## Objective
Drive Time-To-First-Token (TTFT) below `../splash` across ALL three local model families on Apple M4 Pro (48 GB, 273 GB/s):
1. `Qwen4-35B-A3B-4bit` (+ `Qwen4-35B-A3B-Dflash2`)
2. `Qwen3.8-27B-4bit` (+ `Qwen3.8-27B-4bit-mtp`)
3. `Inkling-2-Mini-4bit` (+ `Inkling-2-Mini-DFlash2`)

## Metrics
- **Primary**: `all_models_ttft_ms` (ms, lower is better) — equal-weighted mean of `qwen4_ttft_ms`, `qwen38_ttft_ms`, `inkling2_ttft_ms`.
- Per-model score = `0.30 * cold_short + 0.20 * warm_short + 0.30 * cold_512 + 0.20 * warm_512`.
- **Secondary**: per-model `cold_short_ms`, `warm_short_ms`, `cold_512_ms`, `warm_512_ms`.

## How to Run
`./.auto/measure.sh` — builds `ReleaseFast` and runs `.auto/bench_all_models_ttft.py` across all 3 models, emitting `METRIC name=value` lines.

## Files in Scope
- `src/models/qwen4.zig`, `src/metal_infer/qwen4_verify.{h,m,zig}`, `src/metal_infer/qwen4_verify_kernels.h`
- `src/models/qwen38.zig`, `src/metal_infer/qwen38_verify.{h,m,zig}`, `src/metal_infer/qwen38_verify_kernels.h`
- `src/models/inkling2.zig`, `src/models/inkling2_adapter.zig`, `src/metal_infer/inkling2_verify.{h,m,zig}`, `src/metal_infer/inkling2_verify_kernels.h`
- `src/model_registry.zig`, `src/engine/engine_loop.zig`, `src/server/` (HTTP/queue/prefill overhead)

## Constraints
- `.auto/checks.sh` (Qwen4 8/8 tokenizer parity, 16/16 exact greedy oracle, >2048 QSA needle) must pass.
- No silent fallback or broken empty outputs on any model.
- Preserve attribution headers and Zig conventions (`zig fmt`).

## Optimization Roadmap (Inspired by `../splash` Full-Graph Native Metal Prefill)
1. **Qwen4 chunked native Metal prefill (`S > 64`)**: remove the `ids.len <= 64` cap on `tryNativePrefill` by looping 64-token native chunks with `skip_lm_head = 1` on non-final chunks, eliminating MLX prefill for 512–2048+ token prompts.
2. **Inkling2 prefix cache + full-prompt logits cache in `mtpPrefill` + native Metal prefill**: wire `self.prefix` into `Inkling2VTableAdapter.mtpPrefill` (zero-copy prefix + short-prompt exact logits cache), then add `inkling2_native_prefill` reusing `inkling2_verify.m` single-CB Metal engine.
3. **Qwen3.8 full-prompt exact logits cache + native Metal prefill**: add short-prompt full-prefix + exact f32 logits cache for Qwen3.8, and add `qwen38_native_prefill` reusing `qwen38_verify.m` single-CB Metal engine (GDN + FullAttn + SwiGLU).
4. **Chunked GDN & tiled Q4 GEMM prefill**: widen `q4_qmm_tile32` / 64-row tiled GEMM and chunked GDN scan across Qwen4 & Qwen3.8 native prefill.
5. **Server / queue / tokenizer / prefix-restore overhead**: eliminate redundant `queue_wait`, MLX eval stalls, and unnecessary state copies on warm hits.
