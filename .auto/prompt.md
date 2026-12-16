# Autoresearch: Optimize `/v1/realtime` Multi-Model E2E Latency

## Objective
Minimize end-to-end `/v1/realtime` desktop-agent latency across all three local vision-language model families on Apple M4 Pro (48 GB, 273 GB/s):
- **Inkling-2-Mini-4bit** (+ DFlash2)
- **Qwen4-35B-A3B-4bit** (+ DFlash2)
- **Qwen3.8-27B-4bit** (+ default DSpine)

Workload per model: 6-turn stateful `/v1/realtime` session (Cold Vision -> Incr Text -> Incr Vision via `input_image.append` -> Barge-In Cancel -> Post-Cancel Incr -> Cached Vision Hit).

## Metrics
- **Primary**: `realtime_score_ms` (ms, lower is better) — equal-weighted mean of `ink2_rt_ms`, `q4_rt_ms`, `q38_rt_ms`, where each model score is:
  `0.20 * cold_vis_ttft + 0.30 * incr_vis_ttft + 0.25 * cached_vis_ttft + 0.15 * incr_text_ttft + 0.10 * cancel_lat`
- **Secondary**: per-model `cold_vis_ms`, `incr_vis_ms`, `cached_vis_ms`, `incr_text_ms`, `cancel_ms`, `tps`.

## How to Run
`./.auto/measure.sh` — builds `ReleaseFast` and runs `.auto/bench_realtime_all_models.py`.

## Files in Scope
- `src/server/realtime.zig`, `src/server/realtime_protocol.zig`, `src/server/websocket.zig`
- `src/vision_prompt.zig`, `src/vision/{qwen38_preprocess,inkling2_preprocess,qwen38_vit,inkling2_vit}.zig`
- `src/models/common/qwen_vision_host.zig`
- `src/models/inkling2/{adapter.zig}` & `src/models/inkling2.zig` & `src/metal_infer/inkling2_verify.{h,m,zig}`
- `src/models/qwen4/{adapter.zig}` & `src/models/qwen4.zig` & `src/metal_infer/qwen4_verify.{h,m,zig}` & `src/metal_infer/qwen4_verify_kernels.h`
- `src/models/qwen38/{adapter.zig}` & `src/models/qwen38.zig` & `src/metal_infer/qwen38_verify.{h,m,zig}` & `src/metal_infer/qwen38_verify_kernels.h`
- `src/engine/{engine_loop,engine_speculative,request_state}.zig`

## High-Leverage Ideas Backlog
1. **Qwen3.8 Native Metal 3D MRoPE Vision Prefill**: Qwen3.8 currently runs vision prefill on MLX (`cold_vis ~1115ms`, `incr_vis ~835ms`, `cached_vis ~774ms`) — by far the largest contributor to `realtime_score_ms`! Adding `mrope_cos_sin` + vision embedding splice to `qwen38_native_prefill_chunk` (just like Inkling-2 & Qwen4) can cut Qwen3.8 vision TTFT by 30-50%!
2. **Qwen3.8 Native Metal Text Append (`forwardTokensAppendAllHidden` / `dspineVisionOrAppend`)**: Check if `dspineVisionOrAppend` (when `vision == null`, `is_append == true`) hits `qwen38_native_prefill_chunk` or falls back to MLX! If it falls back to MLX (`515ms` for 40 tokens!), routing it through `qwen38_native_prefill_chunk` will cut Qwen3.8 `incr_text_ms` by 2x+!
3. **Qwen4 Native Metal Vision Prefill at `S <= 128` (single-CB 96/128-row chunk or avoiding 2x MoE weight read)**: Currently Qwen4 `tryForwardNativeVisionTapped` is gated at `ids.len <= 64` because 2x 64-token chunks read MoE weights twice. Expanding `Q4_MAX_PREFILL` or optimizing single-CB 96-token chunking could drop Qwen4 `incr_vis` from `~360ms` to `<200ms`.
4. **Qwen3.8/Qwen4 ViT Pre-warm & Eager Evaluation on Engine Idle**: Eliminate cold 250ms ViT safetensors load & lazy ViT eval on Turn 1/3 by pre-loading ViT weights on session open or running ViT `eval()` on the engine thread between turns!
5. **Barge-In Cancel Latency**: Check `engine_speculative.zig` round-boundary cancel check frequency and WebSocket 1ms sleep in `realtime.zig` (`runRealtimeResponse` currently sleeps 1ms only when no token, and polls WS after sleep; polling WS before sleep reduces cancel jitter).

## Constraints
- All 6-turn assertions (including visual accuracy, `incremental=True`, `status=cancelled`, `vcached=True`) must pass on all 3 models.
- `zig fmt --check` and syntax checks in `.auto/checks.sh` must pass.
