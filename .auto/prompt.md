# Autoresearch: Surpass Splash 1.9.1 & TensorFold 1.4.9 on Qwen4-35B-A3B-4bit

## Objective
Beat Splash 1.9.1 on EVERY metric on Apple M4 Pro (48 GB, 273 GB/s) with `Qwen4-35B-A3B-4bit + DFlash2` (thinking off):
- `code_t0_tps`: > 155.42 tok/s (baseline 146.34)
- `text_t0_tps`: > 124.40 tok/s (baseline 117.51)
- `code_t1_tps`: > 174.77 tok/s (baseline 161.83)
- `batch2_agg_tps`: > 199.20 tok/s (baseline 163.60)
- `prefill_4k_tps`: > 1024.1 tok/s (baseline 1028.6)
- `short_ttft_ms`: < 81.3 ms (baseline 168.6 ms)
- `composite_tps`: > 143.13 (baseline ~118.4)

## In-Scope Files
- `src/models/qwen4/` (`native_runner.zig`, `weights.zig`, `ple.zig`, etc.)
- `src/metal_infer/` (`qwen4_verify.m`, `qwen4_verify_kernels.h`, `qwen4_ane.m`, `dflash2_native.m`, `dflash2_native.zig`, `metal_prefill_gemm.zig`, `metal_prefill_attn.zig`)
- `src/models/common/` (`native_speculative.zig`, `dflash2_native_runner.zig`)
- `src/engine/` (`engine_loop.zig`)

## Rules
- Preserve exact greedy determinism (`self_parity=1`).
- Keep pure Zero-MLX native Metal + ANE.
- Every kept commit must pass `.auto/checks.sh` (`zig fmt --check` + `zig build test-native-only`).
