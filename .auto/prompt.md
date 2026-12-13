# Autoresearch: Qwen4-35B-A3B Native Metal Prefill (TTFT < 58ms) & sg16 Verify

## Objective
Beat Splash 1.8.0 and the X-post (`niklaslenz_ai`) regime on Apple M4 Pro (48 GB unified memory, 273 GB/s) using the exact same weights (`/Users/zouyee/models/Qwen4-35B-A3B-4bit` + `/Users/zouyee/models/Qwen4-35B-A3B-Dflash2`):
- **Phase A (current)**: Full-graph Single-CB Native Metal Prefill inside `Qwen4NativeEngine` (`src/metal_infer/qwen4_verify.{h,m,zig}` + `qwen4_verify_kernels.h`) — drive `short_ttft_ms` from **~322 ms → < 58.2 ms** (hardware bandwidth floor for S=48 is ~52 ms: 1.33 GB dense + ~12.0 GB ~170 active MoE experts at 273 GB/s).
- **Phase B (next)**: Native sg16 (`M=16`) verify widening reusing Phase A's tiled QMM/HC/MoE/GDN/FullAttn kernels + dynamic CopyIndex width expansion (`M=16` on repeat chains, `M=8` on normal decode) — drive `file_repeat_tok_s` from **~190 tok/s → 350–400+ tok/s** and `greedy_code_tok_s` > **180.2 tok/s**.

## Metrics
- **Primary**: `short_ttft_ms` (ms, lower is better) — median TTFT across the 6 Splash H2H short prompts (`code_lru_ttl`, `code_ts_ratelimit`, `code_refactor`, `text_https`, `text_email`, `text_essay`, 2 reps each at T=0, `max_tokens=256`).
- **Secondary**: `greedy_code_tok_s`, `greedy_text_tok_s`, `sampled_code_tok_s`, `file_repeat_tok_s`, `prefill_fwd_ms`, `rss_gb` (hard cap <= 34.0 GB).

## How to Run
`./.auto/measure.sh` — builds `dmlx` (`-Doptimize=ReleaseFast`), starts `dmlx serve --model /Users/zouyee/models/Qwen4-35B-A3B-4bit --mlx --speculative-mtp 7`, runs H2H short prompts (T=0 x2 + determinism check + T=1.0 code guard) + `file_repeat` guard, verifies native fast paths (no silent fallback), and emits `METRIC` lines.

## Files in Scope
- `src/metal_infer/qwen4_verify_kernels.h` — native Metal shaders (tiled Q4 GEMM, HC, GDN chain/tree, FullAttn causal/QSA, grouped MoE, PLE, lm_head).
- `src/metal_infer/qwen4_verify.{h,m,zig}` — `Qwen4NativeEngine` single-CB prefill & verify/commit orchestration.
- `src/models/qwen4.zig` — unified prefill routing into `Qwen4NativeEngine` (fresh + suffix + cache-restore consistent numerics) and CopyIndex / DFlash2 verify dispatch.
- `src/model_registry.zig` — `Qwen4VTableAdapter` prefill / verify / CopyIndex dynamic width.

## Off Limits
- Do NOT break 16/16 exact greedy oracle parity vs `mlx-lm` PR #2141 (`.auto/checks.sh`).
- Do NOT break greedy determinism across repeated identical prompts (all prefill paths must share unified numerics).
- Do NOT load the 11.5 GB PLE tables into GPU RAM (keep CPU `pread`).
- Do NOT exceed 34.0 GB peak RSS.

## Constraints
- `.auto/checks.sh` runs `qwen4-oracle` (8/8 tokenizer parity, 16/16 exact greedy tokens, >2048 QSA needle recall `749281`).
- Keep `zig fmt` clean on modified Zig files.

## What's Been Tried
- Roofline audit confirmed:
  - Decode M=8 verify (28.65 ms): MoE 14.05 ms (49%) is already ~83% of 273 GB/s BW roof (3.19 GB active weights). Micro-tuning exhausted; native sg16 (`M=16`) is the only step-function decode lever for repeat/CopyIndex workloads.
  - Short prefill S=48 (322.7 ms vs Splash 58.2 ms): MLX graph is 3-6x off hardware roof across every op (launch-bound). Theoretical BW floor for S=48 is ~52 ms (1.33 GB dense + ~12.0 GB ~170 experts). Single-CB full-graph native Metal prefill inside `Qwen4NativeEngine` (which already holds all 40 layers of Qwen4 weights & state views) is the direct path to ~55-75 ms TTFT.
- Previous attempt #158 (chunked M=8 native greedy prefill) failed greedy determinism because cache-restore/suffix paths diverged to MLX, and M=8 re-read weights 6x for S=48. Solution: tiled `B <= 64` native prefill (weights read ONCE per chunk) used uniformly across prefill paths.
