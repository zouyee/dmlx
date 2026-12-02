# Autoresearch: Qwen3.8-27B-4bit + DFlash2 Comprehensive Optimization

## Objective
Optimize `dmlx`'s **Qwen3.8-27B-4bit + DFlash2** speculative decoding pipeline on Apple M4 Pro (48 GB unified memory) to **comprehensively beat all four open-source Apple Silicon inference engines** (`Splash 1.7.5`, `mlx-serve v26.11.4`, `TensorFold 1.3.5`, `oMLX v0.8.4`) across short/2k/8k contexts, greedy (`temp=0`) and sampled (`temp=0.8`), thinking off & on, with zero correctness regression and flat memory footprint.

### Measured Competitor Baselines (Same Machine, Same Checkpoint, Same Prompts)

| Engine | Core GMean (`decode_tok_s`) | `short_greedy` | `short_sampled` | `ctx2k_greedy` | `ctx2k_sampled` | `ctx8k_greedy` | `ctx8k_sampled` | `2k TTFT` | `8k TTFT` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Splash 1.7.5** (DFlash2 + Tree) | **42.26** | **49.71** | 35.03 | **51.75** | 33.95 | **40.38** | **35.38** | **7.1s** | **26.0s** |
| **mlx-serve v26.11.4** (DFlash2) | **38.15** | 43.55 | **37.45** | 43.06 | **37.21** | 30.28 | 30.17 | 16.6s | 62.5s |
| **TensorFold 1.3.5** (DFlash2 4b) | **33.55** | 37.18 | 25.76 | 43.00 | 28.82 | 35.39 | 30.76 | 18.3s | 71.5s |
| **oMLX v0.8.4** (DFlash2 4b) | **31.91** | 26.71 | 30.16 | 39.81 | 31.33 | 34.01 | 32.35 | 16.7s | 63.2s |

**Targets to beat every competitor across every dimension:**
- Primary `decode_tok_s` (4-case core geometric mean): **> 42.26 tok/s** (stretch: **> 50 tok/s**)
- `short_greedy_tok_s`: **> 49.71 tok/s**
- `short_sampled_tok_s`: **> 37.45 tok/s**
- `ctx2k_greedy_tok_s`: **> 51.75 tok/s**
- `ctx8k_sampled_tok_s`: **> 35.38 tok/s**

## Metrics
- **Primary**: `decode_tok_s` (`tok/s`, higher is better) — geometric mean of pure decode tok/s across `short_greedy`, `short_sampled`, `ctx2k_greedy`, `ctx8k_sampled`.
- **Secondary**: `short_greedy_tok_s`, `short_sampled_tok_s`, `ctx2k_greedy_tok_s`, `ctx8k_sampled_tok_s`, `short_greedy_ttft_ms`, `ctx2k_greedy_ttft_ms`, `ctx8k_sampled_ttft_ms`, `draft_ms`, `verify_ms`, `accept_ms`, `commit_ms`, `accept_pct`, `emit_per_verify`, `peak_rss_gb`.

## How to Run
`./.auto/measure.sh` — builds `zig build -Doptimize=ReleaseFast`, starts `dmlx serve` with `DMLX_QWEN38_DFLASH2_DIR`, runs `.auto/bench_qwen38_df2.py --mode core`, parses server round timings, and emits `METRIC` lines.
`./.auto/checks.sh` — runs `zig build test`, runs Metal kernel tests if any `.metal`/`.m`/`.c` changed, checks bitwise greedy exactness against `.auto/golden_greedy.json`, verifies non-degenerate outputs, and enforces `peak_rss_gb <= 34.0`.

## Files in Scope
- `src/models/qwen38_dflash2.zig` — DFlash2 drafter forward, dynamic conv, ring KV context, greedy/tree/sampled candidate selector, Metal kernels.
- `src/model_registry.zig` — `Qwen38VTableAdapter` DFlash2 wiring (`dflash2Enable`, `dflash2ComputeBlock`, `dflash2ComputeBlockLogits`, `dflash2Draft`, `dflash2Commit`, `dflash2Predraft`, `mtpDraftTree`, `mtpVerifyTree`).
- `src/engine/engine_loop.zig` — Speculative loop (`processMtpRequest`: chain, tree, copy-chain bands, `DMLX_ACCEPT_ROUND_GPU`, `DMLX_DF2_PREDRAFT`, depth controller, tree cap selector).
- `src/engine/accept_gpu.zig` — GPU-resident speculative acceptance, sparse draft support acceptance, sampled tree acceptance.
- `src/speculative.zig` — N-gram / band copy-chain drafter (`proposeBandCopy`, `copyBandCap`).
- `src/sampling.zig` — Fast top-k/top-p sampling and sparse draft support structures.
- `src/models/qwen38.zig`, `src/models/qwen38_gdn.zig`, `src/models/qwen38_attn.zig`, `src/models/qwen38_qmm_v8.zig`, `src/models/qwen38_qmm_v8_steel.metal` — Target verify/prefill hot path & verify tree attention/GDN kernels.

## Off Limits
- Do NOT break lossless speculative decoding guarantees:
  - Greedy (`temp=0`) outputs MUST remain **bitwise-identical** to plain greedy target decoding.
  - Sampled (`temp>0`) MUST obey exact speculative rejection sampling (`min(1, p(x)/q(x))` and adjusted residual `(p - q)_+ / Z`) — never approximate target logits or relax rejection thresholds!
- Do NOT modify files outside this worktree (keep main repo `/Users/zouyee/work/code/dmlx` untouched).
- Do NOT add external runtime dependencies.

## Constraints
- `zig build test` must pass.
- Greedy exactness against `.auto/golden_greedy.json` must pass.
- `peak_rss_gb <= 34.0` GB (no GPU/host memory leaks).
- Keep defaults clean: improvements must work out of the box with standard `dmlx serve --model ... --speculative-mtp 7` + `DMLX_QWEN38_DFLASH2_DIR=...` (don't hide wins behind opt-in env flags that users wouldn't set!).

## What's Been Tried
*(Updated continuously during the autoresearch loop.)*
- Pending baseline measurement (`run_experiment` #1).
