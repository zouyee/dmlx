<div align="center">

<img src="docs/dmlx-icon-mark.svg" alt="dmlx" width="92" />

# dmlx

**Single `7.1 MB` native Metal 4 + ANE + CPU SME inference runtime for local AI agents on Apple Silicon.**

Zero Python runtime. Zero `mlx-c` / `libmlx` / `libc++` linkage. Built in Zig for lossless speculative decoding (`T=0` & `T>0`), sub-second warm agent turns, 200K+ memory-bounded contexts, and native full-duplex `/v1/realtime`.

[![CI](https://github.com/zouyee/dmlx/actions/workflows/ci.yml/badge.svg)](https://github.com/zouyee/dmlx/actions/workflows/ci.yml)
[![macOS Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-M1%E2%80%93M6%20NAX-black?logo=apple)](https://support.apple.com/en-us/116943)
[![Zig](https://img.shields.io/badge/Zig-0.16%2B-F7A41D?logo=zig&logoColor=white)](https://ziglang.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

[**Quick Start**](#quick-start) · [**Coding Agents**](#coding-agents) · [**Models**](#flagship-models) · [**Benchmarks**](#benchmarks) · [**Architecture**](#architecture) · [**Docs**](#documentation)

</div>

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench_h2h_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/bench_h2h_light.svg" />
    <img alt="dmlx vs Splash 1.9.1 flagship decode and batch-2 throughput" src="docs/assets/bench_h2h_light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench_nax_prefill_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/bench_nax_prefill_light.svg" />
    <img alt="Apple M6 NAX and ANE 8K cold prefill and 32K long-context scaling" src="docs/assets/bench_nax_prefill_light.svg" width="100%" />
  </picture>
</p>

---

## Quick Start

Install, pull a flagship model + companion speculative drafter, and start the local server in 3 commands:

```bash
curl -fsSL https://raw.githubusercontent.com/zouyee/dmlx/main/scripts/install.sh | bash
dmlx setup        # pull flagship model + drafter & configure detected coding agents
dmlx serve -d     # start background server (auto-selects model, drafter & hardware tier)
```

Or via Homebrew: `brew install zouyee/tap/dmlx`. Verify immediately:

```bash
dmlx ask "Explain unified memory briefly."
dmlx status       # live server health & endpoints
dmlx doctor       # Metal 4 / NAX / ANE / memory diagnostics
```

<details>
<summary><strong>Daily CLI commands, model aliases &amp; building from source</strong></summary>

```bash
dmlx ls                            # list installed & available models + drafter status
dmlx pull qwen4-35b-a3b-4bit       # pulls model + companion DFlash2 drafter automatically
dmlx pull qwen3.8-27b-4bit         # pulls 27B dense + companion DSpine drafter
dmlx pull muse-glimmer-1.5-30b-4bit
dmlx pull inkling-2-mini-4bit
dmlx pull gemma-4-31b-it-4bit
dmlx logs                          # tail ~/.cache/dmlx/server.log
dmlx stop                          # gracefully stop background daemon
```

**Build from source** (macOS Apple Silicon, Zig 0.16+, zero external ML runtime):

```bash
brew install zig
git clone https://github.com/zouyee/dmlx.git && cd dmlx
zig build -Doptimize=ReleaseFast    # binary -> zig-out/bin/dmlx (7.1 MB)
```

**Key runtime controls:**
- `DMLX_ANE=0|1` overrides ANE offload (on Apple NAX hardware, sparse MoE `>= 64` experts default ANE off while dense models use 2560-aligned ANE + NAX with `min_chunk=512`).
- `DMLX_METAL_MPP=0|1` / `DMLX_METAL_ATTN_MPP=0|1` toggles Metal 4 MPP prefill GEMM and FlashAttention.
- `--prefix-cache-mb 0 --prefix-cache-entries 0` disables both L1 RAM and L2 NVMe prefix caching (`DMLX_PREFIX_L2=0` disables L2 disk persistence only).
- `--kv-quant q8|q4|off` sets KV quantization (default `q8`; `PagedKvStore` activates above 4K tokens on Qwen4 / Qwen3.8 / Qwen3-Omni).

</details>

---

## Coding Agents

`dmlx connect` detects installed coding-agent CLIs, backs up existing settings, and configures their providers in one command:

```bash
dmlx connect --all --apply         # wire Claude Code, Codex, pi, OpenCode, dsh at once
dmlx connect claude-code --apply   # Anthropic /v1/messages -> ~/.claude/settings.json
dmlx connect codex --apply         # OpenAI /v1/responses   -> ~/.codex/config.toml + dmlx.config.toml
dmlx connect pi --apply            # OpenAI /v1/chat/completions -> ~/.pi/agent/models.json
dmlx connect opencode --apply      # ~/.config/opencode/opencode.json
dmlx connect dsh --apply           # DeepSeek Harness (web / headless / tui)
```

Real-model end-to-end coding-agent verification (**Apple M6 32 GB**, `Qwen4-35B-A3B-4bit + DFlash2`, external unit-test grading, reproducible via `make test-agents` / `make test-agents-fast`):

| Harness | API Protocol | Pass Rate | Total Wall Time | Avg / Task | Notes |
| --- | --- | :---: | ---: | ---: | --- |
| **pi** | `POST /v1/chat/completions` | **4/4 (100%)** | **88.18 s** | `22.0 s` | 8-slot L1 + NVMe L2 prefix cache; 0 tool errors |
| **codex** | `POST /v1/responses` | **4/4 (100%)** | **96.23 s** | `24.1 s` | `42.9%` DFlash2 accept rate; 0 unsupported calls |

---

## Flagship Models

All flagship paths execute inside the single `7.1 MB` native binary (Apple M4 Pro 48 GB decode/RSS; Apple M6 32 GB 8K/32K cold prefill):

| Model | Alias / Drafter | RSS | Decode (`T=0 / T=1` · `B=2`) | Cold Prefill (M6 8K / 32K) | Warm TTFT (`PrefixCache`) | Highlights |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Qwen4-35B-A3B-4bit** | `qwen4-35b-a3b-4bit` + DFlash2 | `~7.6–9.3 GB` | **170.4 / 182.9** · `215.6` | **1,250.8 / 1,045.6** tok/s | **0.10 s** (`30.0×`) | CPU `pread` PLE, 2-level Super-Box QSA, **202K recall @ 2.65 GiB RSS** |
| **Inkling-2-Mini-4bit** | `inkling-2-mini-4bit` + DFlash2 | `~18.0 GB` | **82.7 / 80.8** · `109.7` | `698.6` tok/s *(M4 6K)* | **0.21 s** (`43.4×`) | Loop-Transformer MoE, fixed O(1) sliding ring KV, vision tower |
| **Qwen3.8-27B-4bit** | `qwen3.8-27b-4bit` + DSpine / DFlash2 | `~17.1 GB` | **57.4 / 62.1** · `76.1` | **372.7 / 272.0** tok/s | **0.41 s** (`28.2×`) | 2-half ANE + NAX, single-copy `PagedKvStore`, vision & LoRA merge |
| **Muse-Glimmer-1.5-30B** | `muse-glimmer-1.5-30b-4bit` + DFlash2 | `~18.5 GB` | **54.0 / 50.1** · `67.7` | **364.3 / 299.6** tok/s | **0.25 s** (`41.5×`) | 30B dense + 1M native context + vision + 3-bit MLP option |
| **Gemma-4-31B-IT-4bit** | `gemma-4-31b-it-4bit` + DFlash2 | `~19.5 GB` | **44.1** *(edit 91.7)* · `43.3` | **254.5 / 180.3** tok/s | **0.50 s** (`28.9×`) | `HD=512` MPP FlashAttention, 2-half ANE GeGLU, 27L ViT, `vocab_split` |
| **Qwen3-Omni-30B-A3B** | Native Realtime | `21.5–22.5 GiB` | **90.4 ms** first-audio | **41.1 ms** barge-in | `WS /v1/realtime` | Audio-in + Vision-in + 24 kHz Voice-out + `<tool_call>`, 100+ turns flat RSS |
| **Generic & GGUF** | `Llama / Mistral / Qwen2-3 / Gemma2-3 / .gguf` | Model-dependent | Dual-SAM speculative | `DmlxPrefillGemm` + `KvLayer` | `PrefixStore` | Pure-Zig declarative `DmlxGraphEngine` + GGUF v2/v3 & Safetensors |
| **DeepSeek V4 Flash (284B)** | `deepseek-v4-flash-4bit` + DSpark | `20.3 GiB` | `1.24 tok/s` *(48 GB Mac)* | SSD-streamed MXFP4 MoE | Atomic KV tx | Runs a 284B MoE inside 48 GB RAM via LRFU SSD expert cache |

---

## Architecture

```mermaid
flowchart LR
    API["OpenAI / Responses / Anthropic / WS Realtime"] --> LOOP["EngineLoop · B=2..16 Batching · 8-Slot L1 + NVMe L2 PrefixCache"]
    LOOP --> SPEC["Lossless Speculative Decoding (DFlash2 · DSpine · Dual-SAM)"]
    SPEC --> EXEC["Tri-Engine Compute (Metal 4 NAX MPP · Resident ANE · CPU SME)"]
    EXEC --> KV["2-Tier Single-Copy KV (KvLayer Ring Q8/Q4 · PagedKvStore HQ8 + NVMe Mode B)"]
```

- **Pure-Zig Zero-MLX runtime (`7.1 MB`):** `190` `.zig` files, `0` `.c`/`.cpp` files, exact `4` thin Apple-framework Objective-C shims (`metal_shim.m`, `ane_shim.m`, `imageio_decode.m`, `macos_tts.m`), and `22` standalone pure-ASCII `.metal` shaders compiled with `MTLBinaryArchive` disk caching.
- **ANE-First -> NAX-Overlay hardware isolation:** every model tunes its pure ANE + Metal 3.x baseline (`ane_mpp0`) before layering isolated Metal 4 `mpp::tensor_ops::matmul2d` GEMM and FlashAttention units (`*_mpp.metal`), enforced by a 4-way monotonic triage gate (`gpu_mpp0 <= ane_mpp0 <= auto_default` and `gpu_mpp1_nax <= auto_default`).
- **Lossless speculative decoding (`T=0` & `T>0`):** native single-command-buffer verify + GPU-chained accept/commit with Coupled Keyed Gumbel-Max trees, `DualSam` wide copy bypass (`W=16..32`), and online OLS verify-cost calibration.
- **2-tier memory-bounded KV:** Tier 1 `KvLayer` provides single-copy BF16/Q8/Q4 and O(1) fixed-capacity sliding rings; Tier 2 `PagedKvStore` provides 16-token Hadamard-Q8 paging, DC-Box + 2-level Super-Box sparse retrieval, `F_NOCACHE` NVMe spillover, and APFS `clonefile()` L2 prefix snapshots.

---

## Benchmarks

Every headline figure links to its raw JSON artifact and exact host/protocol. Reproduce cold prefill & ANE/NAX layering locally with:

```bash
python3 scripts/nax_ab_bench.py --include-8k --include-32k --out-dir /tmp/nax_ab
python3 scripts/triage_benchmark.py /tmp/nax_ab/summary.json --baseline benchmarks/results/m6_nax_ab_20261229.json
```

### 1. Apple M6 (32 GB · 12-core NAX) 4-Way 8K + 32K Matrix

Zero prefix cache (`--prefix-cache-mb 0 --prefix-cache-entries 0`, L1+L2 disable check 4/4 PASS), `--no-speculative`, `T=0.0`. Raw JSON: [`benchmarks/results/m6_nax_ab_20261229.json`](benchmarks/results/m6_nax_ab_20261229.json) (`VERDICT: PASS, 0 anomalies`).

| Model | `gpu_mpp0` (8K) | `ane_mpp0` (8K) | `gpu_mpp1_nax` (8K) | **`auto_default` (1K / 4K / 8K / 32K)** | Decode (`1K -> 8K / 32K`) | 4K Prefix Cache | Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Qwen4-35B-A3B** | 600.7 | — *(NAX GPU)* | 1,252.2 | **1,315.3 / 1,312.9 / 1,250.8 / 1,045.6** | `60.9 -> 52.6 / 59.3` (`0.97×`) | `3.07s -> 0.10s` (**30.0×**) | EXACT |
| **Qwen3.8-27B** | 89.6 | 245.8 | 248.6 | **389.6 / 386.0 / 372.7 / 272.0** | `7.7 -> 7.6 / 7.2` (`0.94×`) | `11.51s -> 0.41s` (**28.2×**) | EXACT |
| **Muse-Glimmer-30B** | 86.4 | 256.0 | 230.6 | **375.4 / 383.5 / 364.3 / 299.6** | `9.2 -> 8.8 / 8.4` (`0.91×`) | `10.53s -> 0.25s` (**41.5×**) | EXACT |
| **Gemma-4-31B-IT** | 69.6 | 162.3 | 186.7 | **290.4 / 274.3 / 254.5 / 180.3** | `7.0 -> 6.9 / 6.0` (`0.86×`) | `14.45s -> 0.50s` (**28.9×**) | EXACT |

*(Non-NAX Apple M4 Pro 48 GB 8K archive: [`benchmarks/results/m4pro_ab_20261229.json`](benchmarks/results/m4pro_ab_20261229.json) — Qwen4 `1,174.0 / 1,082.5`, Muse `410.9 / 390.1`, Qwen3.8 `390.8 / 359.7`, Gemma-4 `259.6 / 228.8` tok/s at 4K/8K, 4/4 EXACT.)*

### 2. Head-to-Head vs Splash 1.9.1 (Apple M4 Pro 48 GB)

Single unified Zero-MLX `ReleaseFast` binary (`--speculative-mtp 7`, thinking off, `max_tokens=256`). Raw JSON: [`benchmarks/results/h2h_v0.0.16_vs_splash191.json`](benchmarks/results/h2h_v0.0.16_vs_splash191.json).

| Model | `code_t0` (tok/s) | `text_t0` (tok/s) | `code_t1` (tok/s) | `batch2_agg` (tok/s) | `prefill_4k` (tok/s) | `short_ttft` (ms) | Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Qwen4-35B-A3B** | **170.35** vs 155.42 (+9.6%) | **125.44** vs 124.40 (+0.8%) | **182.90** vs 174.77 (+4.7%) | **215.59** vs 199.20 (+8.2%) | **1,096.9** vs 1,024.1 (+7.1%) | **53.2** vs 81.3 (-34.6%) | **6/6** |
| **Qwen3.8-27B** | **57.35** vs 55.33 (+3.7%) | **42.93** vs 37.09 (+15.8%) | **62.07** vs 56.63 (+9.6%) | **76.10** vs 66.35 (+14.7%) | **378.5** vs 372.7 (+1.6%) | **225.1** vs 290.0 (-22.4%) | **6/6** |
| **Inkling-2-Mini** | **82.66** vs 80.90 (+2.2%) | **64.16** vs 61.83 (+3.8%) | **80.78** vs 75.39 (+7.2%) | **109.68** vs 104.39 (+5.1%) | **698.6** vs 647.9 (+7.8%) | **130.9** vs 183.5 (-28.7%) | **6/6** |
| **Muse-Glimmer-30B** | **54.01** vs 53.90 (+0.2%) | **37.46** vs 33.53 (+11.7%) | **50.05** vs 47.81 (+4.7%) | **67.66** vs 63.13 (+7.2%) | **407.3** vs 401.7 (+1.4%) | **232.4** vs 412.7 (-43.7%) | **6/6** |

### 3. Native Full-Duplex Realtime (`Qwen3-Omni-30B-A3B`, Apple M4 Pro 48 GB)

| Metric | Before | Current | Notes |
| --- | ---: | ---: | --- |
| Median `first_audio_ms` | `331.7 ms` | **`90.4 ms`** | `3.67×` faster (`WS /v1/realtime` GA) |
| Barge-in `response.cancel` | `2,851.9 ms` | **`41.1 ms`** | `69×` faster via per-step `on_poll` |
| 100+ multimodal turn soak RSS | OOM @ turn ~28 | **`21.5–22.5 GiB`** | `+0.0 MB` drift, 0 OOM across 100+ turns |

<details>
<summary><strong>Historical multi-scene, Gemma-4 bring-up, NVMe KV &amp; DeepSeek V4 284B archives</strong></summary>

#### Multi-scene flagship benchmarks (v0.0.15, M4 Pro 48 GB · [`multiscene_v0.0.15.json`](benchmarks/results/multiscene_v0.0.15.json))

| Model | `code` (`T=0/0.7`) | `file_edit` (`T=0/0.7`) | `json` (`T=0/0.7`) | `math` (`T=0/0.7`) | `summary` (`T=0/0.7`) | `prose` (`T=0/0.7`) | 6-Scene Median | 5–6K Warm TTFT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B** | 148.7 / 132.0 | 130.6 / 113.4 | 122.6 / 130.0 | **224.6 / 195.8** | 149.8 / 130.2 | 108.8 / 102.5 | **139.6 / 130.1** | `5.86s -> 0.15s` (38.9×) |
| **Inkling-2-Mini** | 82.7 / 72.8 | 75.8 / 69.7 | 64.0 / 69.1 | **92.9 / 88.8** | 69.3 / 62.2 | 66.1 / 64.4 | **72.6 / 69.4** | `8.99s -> 0.21s` (43.4×) |
| **Muse-Glimmer-30B** | 56.8 / 30.9 | 64.5 / **74.5** | 46.5 / 35.1 | **72.3 / 66.1** | 44.9 / **93.5** | 32.1 / 31.6 | **51.6 / 50.6** | `14.29s -> 0.75s` (19.2×) |

#### Gemma 4 31B-IT optimization delta (v0.0.16, M4 Pro 48 GB)

- Decode: `code_t0` **44.08 tok/s**, `text_t0` **33.12 tok/s**, `b2_t0` **43.25 tok/s**, file-edit Dual-SAM `W=16` **91.65 tok/s** (`+29.5%`)
- Prefill: `3.5K` **253.9 tok/s**, `14.3K` **198.6 tok/s** (`14.3K` verify `-38.0%`)

#### 16K Paged RAM vs Forced-Cold NVMe SSD KV (v0.0.13, M4 Pro 48 GB, 6/6 needle recall)

- **Qwen4-35B-A3B**: `61.02 tok/s` Paged RAM (`99.8%`) · `41.84 tok/s` Forced-Cold SSD (`259 MB`)
- **Qwen3.8-27B**: `54.34 tok/s` Paged RAM (`97.6%`) · `39.14 tok/s` Forced-Cold SSD (`928 MB`)
- **Inkling-2-Mini**: `44.11 tok/s` Paged RAM (`100.1%`) · `25.49 tok/s` Forced-Cold SSD (`~450 MB`)

#### DeepSeek V4 Flash 284B SSD expert streaming (48 GB M4 Pro · [`performance-benchmark.json`](docs/en/analysis/performance-benchmark.json))

- Packed experts (`scripts/repack_experts.py`), `NATIVE_SMELT_N=20`: **20.3 GiB RSS** (vs ~147 GB preload), **1.236 tok/s** effective (100-token diagnostic `1.950 tok/s`), `7.2 s` startup, `7/7` E2E PASS.

</details>

---

## APIs, Verification & Repository Layout

**Supported endpoints:** `WS /v1/realtime` · `POST /v1/chat/completions` · `POST /v1/completions` · `POST /v1/responses` (`GET`/`DELETE`/`/compact`) · `POST /v1/messages` (`/count_tokens`) · `POST /v1/audio/{transcriptions,speech}` *(opt-in `dmlx-audio`)* · `POST /v1/{tokenize,detokenize,embeddings}` · `GET /v1/models` · `GET /metrics` · `GET /health`

```bash
make                 # ReleaseFast build (zig-out/bin/dmlx)
make test            # static invariants, 22 shaders, 467 Zig tests (incl. HTTP loopback) & 28 script tests
make verify          # Metal kernel + DeepSeek V4 MLA/MoE verification suites
make test-agents-fast # 1-task live pi + codex E2E smoke gate (full 4-task: make test-agents)
```

<details>
<summary><strong>Repository map</strong></summary>

```text
src/
├── main.zig                         CLI entrypoint & serve dispatch
├── runtime_config.zig               single source of truth for RAM/BW/ANE/NAX/MPP/KV policies
├── model_registry.zig               architecture detection & comptime NativeModelAdapter registry
├── cli/                             daemon, interactive chat, setup & agent harness connectors
├── engine/                          EngineLoop, continuous batching, speculative & prefix cache
├── server/                          OpenAI Chat/Responses, Anthropic Messages, WS Realtime & Audio
├── audio/                           native Mel, Silero VAD v6, Whisper STT & Kokoro-82M TTS
├── native_loader/                   unified TensorStore (Safetensors + pure-Zig GGUF v2/v3)
├── metal_infer/
│   ├── shaders/                     21 pure-ASCII .metal shaders (+ models/moe_kernel.metal = 22 total)
│   ├── metal_shim.{h,m,zig}         thin ARC Metal C-ABI shim (batch dispatch, shared events, ICB, residency)
│   ├── ane_shim.{h,m,zig}           thin ARC AppleNeuralEngine C-ABI shim
│   ├── metal_runtime.zig            Zero-MLX Metal runtime, buffer pool, residency heartbeat & verify_common.zig
│   ├── metal_kv_cache.zig           Tier-1 single-copy KvLayer (BF16/Q8/Q4 + O(1) sliding ring)
│   ├── paged_kv_pool.zig            Tier-2 PagedKvStore (16-tok Hadamard-Q8, DC-Box/Super-Box, nvme_kv_tier.zig)
│   ├── metal_prefill_{gemm,attn}.zig shared Q4/BF16 GEMM, Metal 4 MPP GEMM & FlashAttention orchestrators
│   ├── ane_split.zig + qwen4_ane.zig dynamic-MIL resident ANE SwiGLU/GeGLU & Qwen4 ANE projection engines
│   ├── metal_lmhead.zig             fused Q4_G64 M=1..16 / Q8 bit-plane LM-head & GPU sampler
│   ├── dflash2_native.zig           shared pure-Zig DFlash2 speculative drafter
│   └── {qwen4,qwen38,inkling2,muse_glimmer,gemma4,qwen3_omni}_verify.zig
├── models/
│   ├── common/                      DmlxGraphEngine, GenericNativeRunner, NativeModelAdapter, PrefixStore, StreamingMoe
│   ├── generic/                     zero-ObjC declarative adapter (Llama/Mistral/Qwen2-3/Gemma2-3/GGUF)
│   └── {qwen4,qwen38,inkling2,muse_glimmer,gemma4,qwen3_omni,deepseek_v4}/
└── tokenizer/                       O(n log n) BPE, chat templates & streaming detokenizer

scripts/                             nax_ab_bench.py, triage_benchmark.py, run_agent_e2e.py, generate_readme_charts.py
benchmarks/results/                  raw JSON benchmark artifacts (M4 Pro, M6 NAX, H2H, multi-scene)
docs/                                adaptation guides, agent E2E playbook, KV memory guide & SVG assets
```

</details>

---

## Documentation

| Document | Purpose |
| --- | --- |
| [Model Adaptation Guide](docs/MODEL_ADAPTATION_GUIDE.md) | Blueprint for Zero-MLX models, ANE-first -> NAX-overlay isolation & 4-way gate |
| [Agent E2E Optimization](docs/AGENT_E2E_OPTIMIZATION.md) | Coding-agent latency, prefix caching & roofline optimization playbook |
| [KV Context & Memory Guide](docs/KV_CONTEXT_MEMORY_GUIDE.md) | 2-tier KV (`KvLayer` + `PagedKvStore`), Hadamard-Q8 & NVMe SSD tiering |
| [DeepSeek V4 Benchmark Report](docs/en/analysis/performance-benchmark.md) | 284B SSD-streamed MoE benchmark, protocol & telemetry |
| [Qwen3.8 MTP History](HANDOFF.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) | Engineering history, workflow & releases |

---

## Acknowledgments & License

Pure-Zig native Metal + ANE + CPU SME runtime (4 thin Objective-C Apple-framework shims: `metal_shim.m`, `ane_shim.m`, `imageio_decode.m`, `macos_tts.m`), originally bootstrapped alongside [Apple MLX](https://github.com/ml-explore/mlx). Selected kernels and techniques draw inspiration from [oMLX](https://github.com/jundot/omlx), [MTPLX](https://github.com/youssofal/mtplx), [Splash](https://github.com/incoai/splash), and [DeepSeek TileKernels](https://github.com/deepseek-ai/TileKernels). Icon adapts **Ziggy the Ziguana** from [ziglang/logo](https://github.com/ziglang/logo) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

Licensed under **[Apache-2.0](LICENSE)** — see [NOTICE](NOTICE). Any reuse, porting, adaptation, or re-implementation of code, Metal kernels, or algorithms from `dmlx` — whether by human developers or AI coding agents — **must retain attribution to `https://github.com/zouyee/dmlx`**.
