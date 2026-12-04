# Autoresearch: Qwen4-35B-A3B-4bit P6 Performance Optimization

## Objective
Beat ALL measured baselines on Apple M4 Pro (48 GB unified memory, 273 GB/s) using the exact same weights (`/Users/zouyee/models/Qwen4-35B-A3B-4bit` + `/Users/zouyee/models/Qwen4-35B-A3B-Dflash2`):
- **Segment 1 (current)**: Base 1-token decode throughput `decode_tok_s` > **70 tok/s** (beating `mlx-lm` PR #2141 57.9 tok/s and `splash` 1.7.6 64.3 tok/s) while driving `verify8_ms` < **20 ms** and `prefill_512_tok_s` up.
- **Segment 2 (next)**: DFlash2 client e2e throughput > **175 / 126 / 115 tok/s** on math / code / prose (beating `splash` 1.7.6 172.8 / 124.1 / 112.8 tok/s).
- **Segment 3 (final)**: Prefill 2K/8K > **950 tok/s** & warm 8K TTFT < **180 ms** (beating `splash` 917 / 915 tok/s & 210 ms), using fused GDN chunked Metal kernels + sorted MoE + conditional ANE two-step prefill (`ane_split`).

## Metrics
- **Primary**: `decode_tok_s` (tok/s, higher is better) — 64-token greedy decode after 8-step warmup.
- **Secondary**: `decode_ms` (ms/tok), `verify8_ms` (ms per 8-token DFlash2 verify+commit round), `prefill_512_tok_s` (tok/s), `rss_gb` (peak RSS in GB, hard cap ≤ 34.0 GB).

## How to Run
`./.auto/measure.sh` — builds `qwen4-oracle` (`-Doptimize=ReleaseFast`), runs `DMLX_QWEN4_BENCH=1`, emits `METRIC` lines.

## Files in Scope
- `src/models/qwen4.zig` — 40-layer Qwen4 backbone (GDN, FullAttn+QSA, 256-expert top-8 MoE, chunked prefill, verify/commit).
- `src/models/qwen4_hc.zig` — HyperConnection (4-stream mix/combine, grouped RMSNorm, QuantLinear).
- `src/models/qwen4_ple.zig` — PLE `pread` table store, depthwise conv, signed-sqrt gate.
- `src/models/qwen4_qsa.zig` — QSA sparse attention & block pooling.
- `src/models/qwen38_gdn.zig`, `src/models/qwen38_attn.zig`, `src/models/verify_qmm.zig` — reusable fused Metal kernels (parameterize cleanly without breaking Qwen3.8).
- `src/model_registry.zig` — `Qwen4VTableAdapter` (DFlash2 draft/verify/predraft, PrefixCache).
- `src/metal_infer/ane_split.{h,m,zig}` — conditional ANE two-step prefill (Segment 3).

## Off Limits
- Do NOT break 16/16 exact greedy oracle parity vs `mlx-lm` PR #2141.
- Do NOT load the 11.5 GB PLE tables into GPU RAM (keep CPU `pread`).
- Do NOT exceed 34.0 GB peak RSS (48 GB Mac hard OOM guard).
- Do NOT run multiple model processes concurrently.

## Constraints
- `.auto/checks.sh` runs `qwen4-oracle` (8/8 tokenizer parity, 16/16 exact greedy tokens vs oracle, >2048 QSA needle recall `749281`, RSS ≤ 34 GB).
- Keep `zig fmt` clean on modified files.

## What's Been Tried
- Baseline (P5 eager): pure eager MLX ops for HC, GDN (`for (0..s)` loop), Attn, MoE (`gather_qmm`), PLE (`pread` + conv), no `mx.compile`, no fused Metal kernels.
