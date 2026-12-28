# dmlx

**Zero-MLX native Metal + ANE + CPU SME inference runtime for local AI agents on Apple Silicon.**

Single **`7.9 MB`** self-contained Zig binary — zero Python runtime, zero `mlx-c` / `libmlx` / `libc++` linkage across all **6 flagship native paths** — built for lossless speculative decoding (`T=0` and `T>0`), sub-second warm agent turns, and memory-bounded execution on macOS.

[![CI](https://github.com/zouyee/dmlx/actions/workflows/ci.yml/badge.svg)](https://github.com/zouyee/dmlx/actions/workflows/ci.yml)
[![macOS](https://img.shields.io/badge/platform-macOS-black?logo=apple)](https://support.apple.com/macos)
[![Apple Silicon](https://img.shields.io/badge/hardware-Apple%20Silicon-555)](https://support.apple.com/en-us/116943)
[![Zig](https://img.shields.io/badge/Zig-0.16%2B-F7A41D?logo=zig&logoColor=white)](https://ziglang.org/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

---

## 3-command quick start (Apple Silicon)

```bash
curl -fsSL https://raw.githubusercontent.com/zouyee/dmlx/main/scripts/install.sh | bash
dmlx setup        # pull flagship model + drafter & wire detected coding agents
dmlx serve -d     # start background server (auto-picks model & speculative drafter)
```

Or install via Homebrew: `brew install zouyee/tap/dmlx`.

Verify immediately:

```bash
dmlx ask "Explain unified memory briefly."
dmlx status
```

---

## Flagship scorecard (Apple M4 Pro · 48 GB · 273 GB/s)

All 6 flagship models run in one **Zero-MLX Native Metal + ANE** binary (`7.9 MB`, zero `mlx-c`). See [Head-to-Head vs Splash 1.9.1 (v0.0.16)](#head-to-head-vs-splash-191-v0016-apple-m4-pro-48-gb) and [Multi-scene benchmarks](#benchmarks) for full per-scene breakdowns and raw JSON artifacts.

| Model | Memory (RSS) | Decode (`code_t0 / text_t0 / code_t1`) | Prefill | Warm TTFT (`PrefixCache`) | Concurrent (`B=2`) |
|---|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B-4bit** + DFlash2 + ANE | ~7.6–9.3 GB *(11.5 GB PLE via CPU `pread`)* | **170.4 / 125.4 / 182.9 tok/s** *(edit `W=16` up to 326)* | **1,096.9 tok/s** *(6K)* | **0.15 s** *(6K, 38.9×)* | **215.6 tok/s** *(agg)* |
| **Inkling-2-Mini-4bit** + DFlash2 + ANE | ~18.0 GB | **82.7 / 64.2 / 80.8 tok/s** | **698.6 tok/s** *(6K)* | **0.21 s** *(6K, 43.4×)* | **109.7 tok/s** *(agg)* |
| **Qwen3.8-27B-4bit** + DSpine / DFlash2 + ANE | ~17.1–19.4 GB | **57.4 / 42.9 / 62.1 tok/s** *(edit `W=16` 116.4)* | **378.5 tok/s** *(6K)* | **0.15 s** | **76.1 tok/s** *(agg)* |
| **Muse-Glimmer-1.5-30B-4bit** + DFlash2 + ANE | ~18.5 GB *(~11.8 GB w/ 3-bit MLP)* | **54.0 / 37.5 / 50.1 tok/s** | **407.3 tok/s** *(6K)* | **0.56 s** *(5.2K, 25.6×)* | **67.7 tok/s** *(agg)* |
| **Gemma-4-31B-IT-4bit** + DFlash2 + ANE *(NEW)* | ~19.5 GB | **44.1 / 33.1 tok/s** *(edit `W=16` **91.7**)* | **253.9 / 198.6 tok/s** *(3.5K / 14.3K)* | `294.7 ms` *(short)* | **43.3 tok/s** *(43.0–44.3)* |
| **Qwen3-Omni-30B-A3B-4bit** (Native Realtime) | 21.5–22.5 GiB *(flat 100+ turns)* | **90.4 ms** median first-audio | **41.1 ms** barge-in cancel | `WS /v1/realtime` | Audio + Vision + Voice + `<tool_call>` |

> **Project status:** actively developed and regularly benchmarked across all **6 flagship native Metal + ANE paths** (`24/24` H2H win vs Splash 1.9.1 on v0.0.16; `390/390` unit tests; `6/6` natural-stop smoke pass).

---

## Why dmlx

### 1. Zero-MLX tri-engine execution (Metal + ANE + CPU SME)
- **Zero Python, zero `libmlx`:** the server, scheduler, tokenizer, Metal kernels, and ANE bridges compile into one Zig + Objective-C binary.
- **Heterogeneous offload:** long-context prefill splits dense projections / shared experts onto **Apple Neural Engine (ANE)** and **CPU Accelerate (SME)** in parallel with Metal GPU MoE / attention, with fused ANE ViT MLP support for multimodal inputs.
- **Single-CB native kernels:** fused QK-Norm/RoPE, `BN=16 BM=16` single-weight-read Q4 verify, 0-MB online Q8 FlashAttention MMA, and fused per-threadgroup `lm_head` argmax eliminate intermediate logit traffic.

### 2. Lossless speculative decoding at `T=0` and `T>0`
- **Model-specific drafters:** native Metal **DFlash2**, **DSpine**, and **MTP** drafters paired with **`DualSam-15`** zero-weight suffix bypass / tree-tail grafting.
- **Lossless sampling & batching:** supports exact target-distribution speculative verification at both greedy (`T=0`) and sampled (`T>0`) temperatures, plus 2–4 slot continuous batching (`NativeBatchOps`) and online OLS `c0 + c1·L` verify-cost calibration.

### 3. Built for long-horizon agents & full-duplex Realtime
- **One-command harness wiring:** `dmlx connect --all --apply` configures **Claude Code**, **Codex** (`/v1/responses`), **pi**, **OpenCode**, **dsh**, **aider**, and **Cline** against OpenAI Chat Completions, Responses, and Anthropic Messages APIs.
- **Unified 8-slot byte-budgeted `PrefixCache`:** all 6 native runners share `PrefixCache(Slot, 8)` with RAM-adaptive budgets (`<=24 GB -> 256 MB`, `<=48 GB -> 1 GB`, `>48 GB -> 2 GB`, `>=96 GB -> 4 GB`, `>=192 GB -> 8 GB`, `DMLX_PREFIX_CACHE_MB` override), disk-persisted snapshots (`~/.cache/dmlx/snaps/`), and startup warmup replay — cutting 5–6K multi-turn agent TTFT by **19–43×** (`0.15–0.75 s`).
- **Native `/v1/realtime`:** single-model full-duplex Audio-in + Vision-in + 24 kHz Voice-out + `<tool_call>` on Qwen3-Omni (`90.4 ms` first-audio, `41.1 ms` barge-in, 0 OOM across 100+ turns).

### 4. Memory-bounded & verifiable
- **Long-context memory compression:** 2-tier Zero-MLX KV (`KvLayer` BF16/Q8/Q4 + O(1) sliding ring for Tier 1; `PagedKvStore` 16-token Hadamard-Q8 + DC-Box/Super-Box + `F_NOCACHE` NVMe Mode B + APFS `clonefile()` L2 prefix cache for Tier 2), CPU `pread` PLE streaming (~8 GB RSS for Qwen4-35B-A3B), and automatic bounded **LRFU expert caching** on `<=24 GB` Macs.
- **Transparent benchmarks:** every headline figure links to its raw JSON artifact, discloses temperature / context / hardware, and pairs parity checks with `top1 - top2` logit margin classification (`scripts/verify_native_matrix.py`).

---

## Choose a path

| Path | Execution | Best for | Status |
|---|---|---|---|
| **Qwen4-35B-A3B-4bit** + DFlash2 + ANE + MFlashKV | Zero-MLX Metal 4.0 MPP + 3-engine ANE/SME + CPU `pread` PLE + Hadamard INT8 / SSD KV | Highest-speed local MoE (**170.4 / 182.9 tok/s** `T=0/T=1`, `B=2` **215.6 tok/s**), low RSS (`7.6–9.3 GB`), 1.1K tok/s prefill | **Flagship (v0.0.16)** |
| **Inkling-2-Mini-4bit** + DFlash2 + ANE + MFlashKV | Zero-MLX Metal + resident ANE + 8-slot `PrefixCache` + `T>0` batching | Fast local agent MoE (**82.7 / 80.8 tok/s**, **109.7 tok/s** `B=2`, **0.21 s** 6K warm TTFT) | **Flagship (v0.0.16)** |
| **Qwen3.8-27B-4bit** + DSpine / DFlash2 / MTP + ANE | Zero-MLX Metal + 2-half ANE + LoRA merge + BF16 GDN + Hadamard INT8 / SSD KV | 27B dense coding & vision (**57.4 / 62.1 tok/s**, **76.1 tok/s** `B=2`, `W=16` edit **116.4 tok/s**) | **Flagship (v0.0.16)** |
| **Muse-Glimmer-1.5-30B-4bit** + DFlash2 + ANE | Zero-MLX Metal + `BN=8` SwiGLU (`230.4 GB/s`) + 0-MB Q8 FA + 2-half ANE + 3-bit MLP | 30B dense + vision + 1M coding (**54.0 / 50.1 tok/s**, **67.7 tok/s** `B=2`, `407.3 tok/s` prefill) | **Flagship (v0.0.16)** |
| **Gemma-4-31B-IT-4bit** + DFlash2 + ANE *(NEW)* | Zero-MLX Metal (`WK=6` `H=5376`) + 2-half ANE GeGLU + 27L ViT + `vocab_split` DFlash2 | 31B dense + 256K + vision + tool calls (**44.1 tok/s** code, **91.7 tok/s** `W=16` edit, **253.9 tok/s** 3.5K prefill) | **Flagship (v0.0.16)** |
| **Qwen3-Omni-30B-A3B-4bit** | Zero-MLX single-CB Metal (Thinker + Talker + CodePredictor + NLC Code2Wav) | Local full-duplex Realtime voice + vision + desktop `<tool_call>` (**90.4 ms** first-audio) | **Flagship (v0.0.14)** |
| **DeepSeek V4 Flash** (284B MoE) | Native Metal + packed SSD-streamed experts (`NATIVE_SMELT_N=20`) | Running a 284B MoE model within a 48 GB memory budget (`1.24 tok/s`, `20.3 GiB` RSS) | **Native / memory-bounded** |

---

## Installation & daily commands

### Day-to-day CLI

```bash
dmlx ls                            # list installed & available models + drafter status
dmlx pull qwen4-35b-a3b-4bit       # downloads model + companion DFlash2 drafter automatically
dmlx pull muse-glimmer-1.5-30b-4bit # downloads 30B dense + companion DFlash2 assistant
dmlx pull inkling-2-mini-4bit      # downloads Inkling-2-Mini + companion DFlash2 drafter
dmlx pull qwen3.8-27b-4bit         # downloads 27B dense + companion DSpine drafter
dmlx serve                         # foreground serve (auto-picks model & speculative drafter)
dmlx serve -d                      # background daemon
dmlx status                        # check live server health & endpoints
dmlx logs                          # tail ~/.cache/dmlx/server.log
dmlx stop                          # gracefully shut down background server
dmlx doctor                        # hardware, Metal, runtime & model diagnostics
```

Pulled models land in `~/.cache/dmlx/models/` (override with `DMLX_MODEL_HOME`). Registered aliases:
- `qwen4-35b-a3b-4bit` (+ `qwen4-35b-a3b-dflash2`)
- `inkling-2-mini-4bit` (+ `inkling-2-mini-dflash2`)
- `muse-glimmer-1.5-30b-4bit` (+ `muse-glimmer-1.5-30b-dflash2`)
- `gemma-4-31b-it-4bit` (+ `gemma-4-31b-it-dflash2`)
- `qwen3.8-27b-4bit` (+ `qwen3.8-27b-dspine` / `qwen3.8-27b-dflash2`)
- `qwen3.8-27b-super-adapter-4bit`
- `deepseek-v4-flash-4bit`

### Connect an agent harness

`dmlx connect` detects installed coding-agent CLIs and writes their config in one step (backing up existing files first):

```bash
dmlx connect                     # list harnesses, detect installed CLIs
dmlx connect --all --apply       # wire every detected harness at once
dmlx connect claude-code --apply # merge ANTHROPIC_* env into ~/.claude/settings.json
dmlx connect codex --apply       # append [model_providers.dmlx] to ~/.codex/config.toml + write ~/.codex/dmlx.config.toml profile
dmlx connect pi --apply          # merge providers.dmlx into ~/.pi/agent/models.json
dmlx connect opencode --apply    # merge provider.dmlx into ~/.config/opencode/opencode.json
dmlx connect dsh --apply         # write dsh profile patches (web/headless/dsh-tui)
dmlx connect aider               # print OPENAI_API_BASE exports
dmlx connect cline               # print Cline provider fields
```

For **DeepSeek Harness** (`dsh`), run `DMLX_LOCAL_KEY=local dsh web` (or `dsh headless "task"`). `DMLX_LOCAL_KEY` is a credential placeholder; the served model's vision tower handles PNG/JPEG/WebP/HEIC directly.

### Install from GitHub Releases or build from source

- **Release tarball (no Zig required):** download `dmlx-*-macos-arm64.tar.gz` from [GitHub Releases](https://github.com/zouyee/dmlx/releases), unpack, and run `./dmlx/bin/dmlx version`. (Ad-hoc signed; first run may need `xattr -dr com.apple.quarantine dmlx/`.)
- **Build from source (macOS Apple Silicon + Zig 0.16+):**

```bash
brew install zig
git clone https://github.com/zouyee/dmlx.git
cd dmlx
zig build -Doptimize=ReleaseFast    # binary -> zig-out/bin/dmlx
```

No `mlx-c`, `libmlx`, or Python runtime is required — `dmlx` builds as a single self-contained native Metal + ANE binary.

### Serving specific flagship paths

```bash
# Qwen4-35B-A3B + DFlash2 + ANE (Zero-MLX default)
dmlx serve --model ~/models/Qwen4-35B-A3B-4bit --speculative-mtp 7 --port 8080

# Muse-Glimmer-1.5-30B + DFlash2 + ANE (Zero-MLX default)
dmlx serve --model ~/models/Muse-Glimmer-1.5-30B-MLX-4bit --speculative-mtp 7 --port 8080

# Inkling-2-Mini + DFlash2 + ANE (Zero-MLX default)
dmlx serve --model ~/models/Inkling-2-Mini-4bit --speculative-mtp 7 --port 8080

# Qwen3.8-27B + DSpine / DFlash2 / MTP (optional LoRA load-time merge via DMLX_LORA_ADAPTER)
dmlx serve --model ~/models/Qwen3.8-27B-4bit --speculative-mtp 7 --port 8080

# Gemma 4 31B-IT + DFlash2 + ANE GeGLU (Zero-MLX default)
dmlx serve --model ~/models/gemma-4-31b-it-4bit --speculative-mtp 7 --port 8080

# Qwen3-Omni-30B-A3B Native Realtime (WS /v1/realtime + HTTP)
dmlx serve --model ~/models/Qwen3-Omni-30B-A3B-Instruct-4bit --port 8080
```

Companion drafters in `~/.cache/dmlx/models/` or sibling directories are discovered automatically (override with `DMLX_QWEN4_DFLASH2_DIR`, `DMLX_QWEN38_DFLASH2_DIR`, `DMLX_MUSE_DFLASH2_DIR`, `DMLX_GEMMA4_DFLASH2_DIR`). Runtime toggles: `DMLX_ANE=0|1` overrides ANE offload (on Apple NAX hardware, sparse MoE models with `>= 64` experts default ANE off while dense models keep 2560-aligned hybrid ANE+NAX with `min_chunk=512`), `DMLX_METAL_MPP=0|1` toggles Metal 4 MPP prefill GEMM, `DMLX_PREFIX_L2=0` disables NVMe L2 prefix persistence, and `--prefix-cache-mb 0` / `--prefix-cache-entries 0` disables both L1 RAM and L2 NVMe prefix caching (also disabled by default in `dmlx benchmark`; pass `--keep-prefix-cache` to measure cache-hit TTFT).

### Zero-wait restarts for agent workloads

- **Disk-persisted prefix snapshots:** largest prefix snapshots are persisted under `~/.cache/dmlx/snaps/` and reloaded after restart so static system prompts and skill docs are prefilled once.
- **Startup warmup replay:** the largest chat request body (`~/.cache/dmlx/last_chat.json`, override `DMLX_PROMPT_DUMP`) is replayed with `max_tokens=1` three seconds after startup to warm snapshots before the first real turn.
- **Token-prefix-stable prompts:** consecutive requests reuse cached token IDs for shared string prefixes so KV snapshot matching hits reliably every turn.

---

## Benchmarks

Every number below is tied to a specific model, hardware host, protocol, and raw artifact. Do not compare figures across different prompt templates, thinking modes, sampling settings, or cache states. For reproducible cold prefill & NAX/ANE A/B validation, run `python3 scripts/nax_ab_bench.py --out-dir /tmp/nax_ab` followed by `python3 scripts/triage_benchmark.py --expect-nax /tmp/nax_ab/summary.json` (always disable L1 and L2 prefix caches via `--prefix-cache-mb 0 --prefix-cache-entries 0` / `DMLX_PREFIX_L2=0` when measuring cold prefill).

### Head-to-Head vs Splash 1.9.1 (v0.0.16, Apple M4 Pro 48 GB)

Single unified Zero-MLX `ReleaseFast` binary (`7.9 MB`, `--speculative-mtp 7`, thinking off, default prefix cache enabled on both engines, `max_tokens=256` on decode scenes, ~6K prompt on `prefill_4k`, `short_ttft` averaged across cold + warm repeat runs). Raw JSON: [`benchmarks/results/h2h_v0.0.16_vs_splash191.json`](benchmarks/results/h2h_v0.0.16_vs_splash191.json).

| Model | `code_t0` (tok/s) | `text_t0` (tok/s) | `code_t1` (tok/s) | `batch2_agg` (tok/s) | `prefill_4k` (tok/s) | `short_ttft` (ms, lower is better) | Score |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **Qwen4-35B-A3B** | **170.35** vs 155.42 (+9.6%) | **125.44** vs 124.40 (+0.8%) | **182.90** vs 174.77 (+4.7%) | **215.59** vs 199.20 (+8.2%) | **1,096.9** vs 1,024.1 (+7.1%) | **53.2** vs 81.3 (-34.6%) | **6/6** |
| **Qwen3.8-27B** | **57.35** vs 55.33 (+3.7%) | **42.93** vs 37.09 (+15.8%) | **62.07** vs 56.63 (+9.6%) | **76.10** vs 66.35 (+14.7%) | **378.5** vs 372.7 (+1.6%) | **225.1** vs 290.0 (-22.4%) | **6/6** |
| **Inkling-2-Mini** | **82.66** vs 80.90 (+2.2%) | **64.16** vs 61.83 (+3.8%) | **80.78** vs 75.39 (+7.2%) | **109.68** vs 104.39 (+5.1%) | **698.6** vs 647.9 (+7.8%) | **130.9** vs 183.5 (-28.7%) | **6/6** |
| **Muse-Glimmer-1.5-30B** | **54.01** vs 53.90 (+0.2%) | **37.46** vs 33.53 (+11.7%) | **50.05** vs 47.81 (+4.7%) | **67.66** vs 63.13 (+7.2%) | **407.3** vs 401.7 (+1.4%) | **232.4** vs 412.7 (-43.7%) | **6/6** |

### Gemma 4 31B-IT Zero-MLX Native Bring-Up & Optimization (v0.0.16, Apple M4 Pro 48 GB)

Single-CB Metal (`WK=6` `H=5376`) + 2-half ANE GeGLU + DFlash2 (`--speculative-mtp 7`, 100% lossless greedy parity `ok=True`, `31ce046` sliding KV ring headroom verified byte-exact at `pt=1201`):

| Workload | Initial Bring-Up (`dd8862f`) | Optimized (`9dc96b8`) | Delta |
|---|---:|---:|---:|
| Short TTFT (`short27` / `text_t0` / `code_t0`) | `355.6 / 554.2 / 634.3 ms` | **`294.7 / 429.4 / 559.9 ms`** | **-17.1% / -22.5% / -11.7%** |
| Decode (`code_t0` / `text_t0` / `b2_t0`) | `42.98 / 32.24 / 41.63 tok/s` | **`44.08 / 33.12 / 43.25 tok/s`** | **+2.6% / +2.7% / +3.9%** |
| File-edit burst (`edit_t0`, Dual-SAM `W=16`) | `70.75 tok/s` (`L=8`) | **`91.65 tok/s`** (`L=16`) | **+29.5%** |
| Long prefill (`3.5K` / `14.3K`) | `228.1 / 181.0 tok/s` | **`253.9 / 198.6 tok/s`** | **+11.3% / +9.7%** (`14.3K` verify **-38.0%**) |

### Multi-scene flagship benchmarks (v0.0.15, Apple M4 Pro 48 GB)

Single-machine measurements on Apple M4 Pro (48 GB unified memory, 273 GB/s), Zero-MLX release binary (`dmlx serve --speculative-mtp 7`), `max_tokens=256` per scene, `top_p=0.95`. Harness: [`scripts/bench_multiscene.py`](scripts/bench_multiscene.py); raw JSON: [`benchmarks/results/multiscene_v0.0.15.json`](benchmarks/results/multiscene_v0.0.15.json).

| Model | `code` (`T=0 / 0.7`) | `file_edit` (`T=0 / 0.7`) | `json` (`T=0 / 0.7`) | `math` (`T=0 / 0.7`) | `summary` (`T=0 / 0.7`) | `prose` (`T=0 / 0.7`) | 6-Scene Median (`T=0 / 0.7`) | 8K+ Prefill | 5–6K Warm TTFT (`PrefixCache`) | `B=2` `T=0.7` (agg) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B-4bit** | 148.7 / 132.0 | 130.6 / 113.4 | 122.6 / 130.0 | **224.6 / 195.8** | 149.8 / 130.2 | 108.8 / 102.5 | **139.6 / 130.1 tok/s** | **1,002.5 tok/s** *(8.2K)* | `5.86 s -> 0.15 s` (**38.9×**) | **132.7 tok/s** |
| **Inkling-2-Mini-4bit** | 82.7 / 72.8 | 75.8 / 69.7 | 64.0 / 69.1 | **92.9 / 88.8** | 69.3 / 62.2 | 66.1 / 64.4 | **72.6 / 69.4 tok/s** | **673.3 tok/s** *(10.3K)* | `8.99 s -> 0.21 s` (**43.4×**) | **81.8 tok/s** |
| **Muse-Glimmer-1.5-30B-4bit** | 56.8 / 30.9 | 64.5 / **74.5** | 46.5 / 35.1 | **72.3 / 66.1** | 44.9 / **93.5** | 32.1 / 31.6 | **51.6 / 50.6 tok/s** | **373.5 tok/s** *(8.8K)* | `14.29 s -> 0.75 s` (**19.2×**) | **31.0 tok/s** |

### Qwen3-Omni-30B-A3B Native Realtime (v0.0.14, Apple M4 Pro 48 GB)

Single-machine measurements on Apple M4 Pro (48 GB), `Qwen3-Omni-30B-A3B-Instruct-4bit`, OpenAI `WS /v1/realtime` GA protocol:

| Metric | Before | v0.0.14 | Delta / Notes |
|---|---:|---:|---|
| Realtime `first_audio_ms` (median / mean) | `331.7 ms` | **`90.4 ms` / `89.3 ms`** | **3.67× faster** (`331.7 -> 175.1 -> 168.9 -> 90.4 ms`, commits `903eda3`, `4ff6f02`, `7718f90`, `db4cec0`) |
| Barge-in `response.cancel` latency | `2,851.9 ms` | **`41.1 ms`** | **69× faster** via per-step `TurnCallbacks.on_poll` (`1c21161`) |
| 100+ multi-modal turn soak memory | OOM at turn ~28 | **`21.5–22.5 GiB` (+0.0 MB drift)** | 0 OOM across 100+ turns, 13 WS sessions, 16 HTTP requests (`95de3ee`) |
| Live desktop agent E2E (1fps screen + voice) | — | **6/6 steps PASS** | `first_text ~68–82 ms`, `first_audio ~94–114 ms`, live barge-in `82.6 ms` (`ee4ce92`) |

### Apple-MFlashKV 16K paged & NVMe SSD tiered KV (v0.0.13, Apple M4 Pro 48 GB)

Cold-start 16K context (`T=0.0`, `DMLX_*_PAGED_KV=1`), 6/6 needle recall PASS, and `pi` Coding Agent E2E (`refactor_csv_pipeline`):

| Model | Baseline Native | Paged RAM (`0 SSD`) | Forced-Cold SSD | `pi` Agent E2E |
|---|---:|---:|---:|---|
| **Qwen4-35B-A3B-4bit** | `61.12 tok/s` | **`61.02 tok/s` (99.8%)** | **`41.84 tok/s`** *(259 MB SSD)* | PASS 1/1 in `27.87 s` (`9.62 GB` RSS) |
| **Qwen3.8-27B-4bit** | `55.65 tok/s` | **`54.34 tok/s` (97.6%)** | **`39.14 tok/s`** *(928 MB SSD)* | PASS 1/1 in `109.23 s` (`19.35 GB` RSS) |
| **Inkling-2-Mini-4bit** | `44.08 tok/s` | **`44.11 tok/s` (100.1%)** | **`25.49 tok/s`** *(~450 MB SSD)* | PASS 1/1 in `26.93 s` (`17.98 GB` RSS) |

<details>
<summary><strong>Historical benchmarks & DeepSeek V4 284B SSD streaming (v0.0.11–v0.0.12 & 2026-11 archive)</strong></summary>

#### Sampled speculative decoding & 2-request pair-batching (v0.0.12, M4 Pro 48 GB)

`T=1.0, top_p=0.95, top_k=20, 512 output tokens`, `--speculative-mtp 7`, `DMLX_CHAT_REASONING_EFFORT=low`:

| Model / Drafter | `1req_short` | `2req_short` (total) | Long Context | Notes |
|---|---:|---:|---:|---|
| **Qwen4-35B-A3B-4bit + DFlash2** | **123.2 tok/s** | **138.7 tok/s** | **80.8 tok/s** *(2req 16K)* · **63.9 tok/s** *(1req 23.4K)* | M3 Ultra bw-eq: `~370` / `~416` / `~242 tok/s` |
| **Qwen3.8-27B-4bit + DSpine** | **51.05 tok/s** | **62.49 tok/s** | **44.12 tok/s** *(1req 8K)* | Avg **52.55 tok/s** (+10.4% vs baseline; surpasses DFlash2 `52.21`) |
| **Qwen3.8-27B-4bit + DFlash2** | **52.65 tok/s** | **60.58 tok/s** | **43.41 tok/s** *(1req 8K)* | Avg `52.21 tok/s`; native single-CB pair verify (`74.2 ms/round`) |
| **Inkling-2-Mini-4bit** | **60.6 tok/s** | **72.6 tok/s** | — | Fused `inkling_swiglu_interleaved` + `inkling_moe_combine` (+4.3%) |

#### Qwen4-35B-A3B & Qwen3.8-27B DFlash2 + ANE (v0.0.11, M4 Pro 48 GB)

`--prefix-cache-entries 0 --prefix-cache-mb 0`, `--speculative-mtp 7`, streaming SSE:

| Model / Workload | Baseline | v0.0.11 | Delta | Peak RSS |
|---|---:|---:|---:|---:|
| **Qwen4-35B-A3B-4bit** Decode (GMean, native `qwen4_verify`) | 134.2 tok/s *(Splash 1.7.6)* | **159.13 tok/s** | **+18.6%** | 7.59–8.55 GB |
| **Qwen4-35B-A3B-4bit** Prefill 2K / 8K (3-engine ANE + QSA) | 856.21 tok/s | **1,186.30 tok/s** *(2K 1,165.9 / 8K 1,207.0)* | **+38.6%** | 7.59–8.55 GB |
| **Qwen3.8-27B-4bit** Decode (4-case GMean: short/2K/8K) | 40.93 tok/s | **44.80 tok/s** *(2K greedy 50.30 · short 46.99)* | **+9.5%** | 18.94 GB |
| **Qwen3.8-27B-4bit** Prefill 2K / 8K (2-step ANE split + fused GDN) | 314.09 tok/s | **339.85 tok/s** *(2K 351.7 / 8K 328.4)* | **+8.2%** | 17.10 GB |

#### Qwen3.8-27B-4bit MTP vs omlx-mtp (2026-11-06 archive, M4 Pro 48 GB)

Greedy, non-streaming, prefix cache disabled, interleaved A/B ([`scripts/compare_engines.py`](scripts/compare_engines.py)):

| Workload | dmlx | omlx-mtp | Difference | Source |
|---|---:|---:|---:|---|
| Non-thinking decode headline | **43.2/s** | 36.1/s | **+19.7%** | [`final_nothink_20261106.json`](artifacts/final_nothink_20261106.json) |
| Aligned thinking decode headline | **40.5/s** | 35.6/s | **+13.8%** | [`think_latch_20261106.json`](artifacts/think_latch_20261106.json) |
| Thinking, code / math | **47.1/s** / **46.6/s** | 37.7/s / 42.3/s | **+24.9%** / **+10.2%** | [`think_latch_20261106.json`](artifacts/think_latch_20261106.json) |
| Short-prompt TTFT, non-thinking | **0.28 s** | 0.91 s | **3.2× lower** | [`final_nothink_20261106.json`](artifacts/final_nothink_20261106.json) |

#### DeepSeek V4 Flash 284B SSD expert streaming (48 GB M4 Pro)

Packed experts (`python3 scripts/repack_experts.py ~/models/DeepSeek-V4-Flash-4bit`), `NATIVE_SMELT_N=20` (~5 GB non-expert + ~2 GB attn/mHC + ~11 GB SMELT cache + ~2–3 GB Metal buffers = **20.3 GiB RSS** instead of ~147 GB preload). Source: [`performance-benchmark.json`](docs/en/analysis/performance-benchmark.json):
- Standard effective completion throughput: **1.236 tok/s** (median of three 5-token HTTP requests; 100-token diagnostic `1.950 tok/s`)
- Startup to health-ready: `7.218 s` · Correctness: `7/7` end-to-end prompts PASS

</details>

---

## API & runtime boundaries

Currently exposed routes:
- `WS /v1/realtime` (OpenAI Realtime GA: full-duplex Audio-in + Vision-in + 24 kHz Voice-out + `<tool_call>` + barge-in)
- `POST /v1/chat/completions`, `POST /v1/completions`
- `POST /v1/responses` (+ `GET`/`DELETE /v1/responses/{id}`, `/v1/responses/compact`)
- `POST /v1/messages` (+ `POST /v1/messages/count_tokens`)
- `POST /v1/audio/transcriptions`, `POST /v1/audio/speech` (Whisper STT & Kokoro-82M TTS via opt-in `dmlx-audio` sidecar plugin, `zig build audio-plugin`)
- `POST /v1/tokenize`, `POST /v1/detokenize`, `POST /v1/embeddings`
- `GET /v1/models`, `GET /metrics` (Prometheus), `GET /api/status`, `GET /health`, `POST /shutdown`

Current boundaries:
- each server process loads one configured model (plus its companion speculative drafter)
- continuous batching (`B=2`–`4`, `T=0` and `T>0`) is supported on flagship Zero-MLX paths; legacy/compatibility adapters serialize requests
- registered architecture coverage is broader than the set of continuously benchmarked flagship checkpoints

---

## Build, test, and reproduce

```bash
make                 # ReleaseFast build
make test            # build + unit tests
bash scripts/run_kernel_tests.sh
bash scripts/run_mla_attention_test.sh

# Multi-scene flagship benchmark
python3 scripts/bench_multiscene.py
```

---

## Repository map

```text
src/
├── main.zig                         CLI entrypoint & serve argument dispatch
├── cli/                             daemon, interactive chat, setup & harness connectors
├── model_registry.zig               architecture detection & VTable registry
├── engine/
│   ├── engine_loop.zig              request admission, continuous batching, lifecycle
│   ├── engine_speculative.zig       single-request MTP / DFlash2 / DSpine loop
│   ├── engine_pair_batch.zig        multi-slot Pair/Quad-Batch speculative tree loop
│   ├── mtp_depth_controller.zig     online adaptive speculative draft-depth controller
│   └── prefix_cache.zig             system-prompt prefix cache & disk snapshots
├── server/                          HTTP & WebSocket endpoints (OpenAI / Responses / Anthropic / Realtime / Audio)
├── audio/                           native Mel spectrogram, Silero VAD v6, Whisper STT & Kokoro-82M TTS
├── native_loader/                   unified TensorStore (Safetensors BF16/Q4/FP8/NVFP4/MXFP4 + pure-Zig GGUF v2/v3)
├── metal_infer/
│   ├── shaders/                     20 standalone pure-ASCII `.metal` shaders embedded via `shaders.zig` (+ `models/moe_kernel.metal`)
│   ├── metal_shim.{h,m,zig}         thin ARC Metal C-ABI shim (batch dispatch, shared events, ICB, residency)
│   ├── ane_shim.{h,m,zig}           thin ARC AppleNeuralEngine C-ABI shim (IOSurface, async event eval)
│   ├── verify_common.zig            shared pure-Zig Metal orchestration helpers (`BufSlice`, `Q4Buf`, `ResidencyList`, `CachedBufSlice`)
│   ├── metal_runtime.zig            pure-Zig Zero-MLX Metal device, buffer pool, residency heartbeat & command queue runtime
│   ├── metal_kv_cache.zig           pure-Zig dynamic KV cache, `KvSnapshot` & Hadamard+INT8/Q4 KV compression
│   ├── ane_split.zig                pure-Zig dynamic-MIL resident ANE SwiGLU/GeGLU FFN engine (`DmlxAneFfn`)
│   ├── metal_prefill_attn.zig       pure-Zig 0-MB online Q8_GS32 FlashAttention MMA prefill orchestrator
│   ├── metal_prefill_gemm.zig       pure-Zig shared prefill GEMM & Metal 4 MPP/MoE orchestrator
│   ├── metal_gqa_decode.zig         pure-Zig shared GQA decode & FlashDecoding orchestrator
│   ├── metal_lmhead.zig             pure-Zig fused Q4_G64 M=1..16 / Q8 bit-plane LM-head & GPU sampler
│   ├── vit_ane.zig + qwen4_ane.zig  pure-Zig ANE ViT MLP & Qwen4 resident ANE projection engines
│   ├── qwen4_verify.zig             pure-Zig Qwen4 40-layer single-CB Metal verify & prefill engine
│   ├── muse_glimmer_verify.zig      pure-Zig Muse-Glimmer-1.5 single-CB Metal verify (`BN=16 BM=16`) & ANE prefill
│   ├── inkling2_verify.zig          pure-Zig Inkling-2-Mini single-CB Metal verify & prefill engine
│   ├── qwen38_verify.zig            pure-Zig Qwen3.8 single-CB Metal verify engine
│   ├── gemma4_verify.zig            pure-Zig Gemma 4 31B-IT single-CB Metal verify (`WK=6`), Split-K SDPA & ANE GeGLU
│   ├── qwen3_omni_verify.zig        pure-Zig Qwen3-Omni Thinker + Talker + CodePredictor + NLC Code2Wav
│   └── dflash2_native.zig           pure-Zig shared DFlash2 native Metal speculative drafter
├── models/
│   ├── common/                      DmlxGraphEngine, GenericNativeRunner, NativeModelAdapter, PrefixStore, StreamingMoeExecutor, Dual-SAM/Calibration
│   ├── generic/                     zero-ObjC declarative adapter for Llama/Mistral/Qwen2/Qwen3/Gemma2/Gemma3/GGUF
│   ├── deepseek_v4/                 pure-Zig DeepSeek-V4-Flash runner, MLA, Streaming MXFP4 MoE, atomic KV tx & DSpark drafter
│   ├── qwen4/                       Qwen4-35B-A3B Zero-MLX runner, ANE, QSA, PLE & DFlash2
│   ├── muse_glimmer/                Muse-Glimmer-1.5-30B Zero-MLX runner, vision & DFlash2
│   ├── inkling2/                    Inkling-2-Mini Zero-MLX runner & ANE prefill
│   ├── qwen38/                      Qwen3.8-27B Zero-MLX runner, ANE, DSpine/DFlash2/MTP & LoRA
│   ├── gemma4/                      Gemma 4 31B-IT Zero-MLX runner, 27L ViT vision, ANE GeGLU & DFlash2
│   └── qwen3_omni/                  Qwen3-Omni Thinker, AudioTower, VisionTower, Talker & Realtime session
├── metal_infer/                     Zero-MLX Metal/ANE/SME engines, 2-tier KV (`metal_kv_cache.zig`, `paged_kv_pool.zig`, `nvme_kv_tier.zig`), and 21 `.metal` shaders
├── tokenizer/                       BPE & streaming detokenizer
└── guided.zig                       regex and JSON-constrained decoding

scripts/                             benchmarks, parity matrix (with logit margin), conversion & profiling
benchmarks/results/                  raw multi-scene benchmark JSON artifacts
docs/                                adaptation guides, agent E2E playbook, KV memory guide & reports
```

---

## Documentation

| Document | Purpose |
|---|---|
| [Model Adaptation Guide](docs/MODEL_ADAPTATION_GUIDE.md) | Blueprint for bringing up new Zero-MLX models and drafters |
| [Agent E2E Optimization](docs/AGENT_E2E_OPTIMIZATION.md) | Coding-agent latency & prefix-cache optimization playbook |
| [KV Context & Memory Guide](docs/KV_CONTEXT_MEMORY_GUIDE.md) | 2-tier KV (`KvLayer` + `PagedKvStore`), Hadamard-Q8, and NVMe SSD tiering |
| [DeepSeek V4 benchmark report](docs/en/analysis/performance-benchmark.md) | 284B SSD-streamed MoE benchmark, protocol & telemetry |
| [Qwen3.8 MTP engineering history](HANDOFF.md) | Optimization campaign, measurement corrections & remaining limits |
| [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) | Development workflow & release history |

---

## Acknowledgments

Zero-MLX native Metal + CoreML/ANE + CPU SME runtime written in Zig (with 4 thin Objective-C Apple-framework shims: `metal_shim.m`, `ane_shim.m`, `imageio_decode.m`, `macos_tts.m`), originally bootstrapped alongside [Apple MLX](https://github.com/ml-explore/mlx).

Custom kernels and techniques include work adapted from:

- [oMLX](https://github.com/jundot/omlx)
- [MTPLX](https://github.com/youssofal/mtplx)
- [Splash](https://github.com/incoai/splash)
- [DeepSeek TileKernels](https://github.com/deepseek-ai/TileKernels)

The project icon adapts **Ziggy the Ziguana** from the
[official Zig artwork repository](https://github.com/ziglang/logo), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Ziggy artwork copyright
belongs to its original creator; the dmlx MLX-badge composition is an adaptation.

See source headers for per-kernel provenance and licenses. Adapted Apache-2.0 and MIT code retains its required attribution.

## License & Attribution

[Apache-2.0](LICENSE) — see [NOTICE](NOTICE) for mandatory attribution and Section 4(d) notice-preservation requirements.

Any reuse, porting, adaptation, or re-implementation of code, Metal kernels, or
algorithms from `dmlx` — whether by human developers or AI coding agents — **must
retain attribution to the original repository**:
`https://github.com/zouyee/dmlx`.
