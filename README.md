# dmlx

**Agent-grade local inference on Apple Silicon.**

A Zig inference runtime for Apple Silicon, built for model-specific speculative decoding and memory-bounded local execution.

[![CI](https://github.com/zouyee/dmlx/actions/workflows/ci.yml/badge.svg)](https://github.com/zouyee/dmlx/actions/workflows/ci.yml)
[![macOS](https://img.shields.io/badge/platform-macOS-black?logo=apple)](https://support.apple.com/macos)
[![Apple Silicon](https://img.shields.io/badge/hardware-Apple%20Silicon-555)](https://support.apple.com/en-us/116943)
[![Zig](https://img.shields.io/badge/Zig-0.16%2B-F7A41D?logo=zig&logoColor=white)](https://ziglang.org/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

`dmlx` runs local language models through a Zig-controlled serving and inference stack backed by Apple MLX, custom Metal kernels, and a separate native path for SSD-streamed MoE models.

Its four flagship paths are:

- **Qwen3-Omni-30B-A3B-4bit Native Realtime** *(v0.0.14)* — single-model full-duplex Audio-in + Vision-in + 24 kHz Voice-out + `<tool_call>` engine over OpenAI `/v1/realtime` (48L MoE Thinker + 32L AudioTower + 27L DeepStack/3D-MRoPE VisionTower + 20L MoE Talker + Q4 CodePredictor + NLC zero-transpose Code2Wav in native Metal): **90.4 ms** median first-audio latency (`89.3 ms` mean), **41.1 ms** barge-in cancellation, and flat **21.5–22.5 GiB** footprint across 100+ multi-modal turns (+0.0 MB drift, 0 OOM).
- **Qwen4-35B-A3B-4bit + DFlash2 + ANE + MFlashKV** *(v0.0.11–v0.0.14)* — 40-layer hybrid GDN / FullAttn+QSA / 256-expert top-8 MoE with 11.5 GB PLE tables streamed off-GPU via 12-thread CPU `pread` (7.59–8.55 GB peak RSS), native Metal verify + fused single-CB DFlash2 (**159.13 tok/s** GMean; **138.7 tok/s** 2-req pair-batch), Macro-Chunk-256 + 3-engine ANE prefill (**1,165.9 / 1,207.0 tok/s** 2K/8K, `-16.5%` cold prefill), Hadamard+INT8 KV, and Apple-MFlashKV SSD-tiered 16K context.
- **Qwen3.8-27B-4bit + DSpine / DFlash2 / MTP + ANE + MFlashKV** *(v0.0.11–v0.0.14)* — model-specific speculative decoding (**56.35 tok/s** lossless single-CB Metal; **62.49 tok/s** 2-req DSpine pair-batch), two-step ANE split prefill (**339.85 tok/s** 2K/8K GMean at 17.10 GB RSS), Hadamard+INT8 KV, Apple-MFlashKV SSD-tiered 16K context, LoRA load-time merge, and bf16 vision with MRoPE.
- **DeepSeek V4 Flash + native expert streaming** — a 284B-parameter MoE checkpoint running within a 48GB unified-memory budget by keeping a bounded expert hot set in RAM and reading cold experts from SSD.

> **Project status:** experimental. The flagship configurations below are benchmarked and exercised regularly. Other registered model architectures are compatibility paths, not equivalent claims of production readiness.

---

## Why dmlx

### Model-aware speculative decoding

The Qwen3.8 path does more than call a generic draft model:

- a dedicated MTP head with its own cache
- GPU-chained greedy drafting with one synchronization per round
- one target forward over the proposed block
- transactional commit and rollback of target and drafter state
- online depth selection from observed round cost and conditional acceptance
- shape-routed quantized matmul kernels for verify workloads

### Models larger than unified memory

The DeepSeek V4 native path does not try to preload every routed expert. It combines:

- packed expert files with direct `pread`
- a bounded SMELT hot-expert cache
- asynchronous cold-expert loading
- native Metal kernels for attention and routed MoE execution

On a 48GB Mac, the safe default is `NATIVE_SMELT_N=20`. Full expert preload would require roughly 147GB and is intentionally unsupported on this hardware class.

### Agent-ready serving

The server is built to sit behind an agent harness, not just a chat UI:

- OpenAI Chat Completions **and** Anthropic Messages APIs (tools + streaming)
- `dmlx connect` prints or writes the harness config (Claude Code, Codex, aider, Cline)
- longest-prefix KV snapshots: multi-turn agent sessions re-use the shared prompt prefix instead of re-prefilling from scratch (~44x faster turn-2 measured)
- streaming speculative decoding: SSE clients get the same MTP speedup as batch requests
- long context validated end-to-end at 42k tokens (256k positions declared by the model config)

### An inspectable local runtime

The service, scheduler, model adapters, cache management, and performance-critical dispatch logic live in Zig. Python is used for conversion, oracle checks, and benchmark tooling, but the serving process does not require a Python runtime.

All flagship models (Qwen4-35B-A3B, Qwen3.8-27B, Muse-Glimmer-1.5-30B, Inkling-2-Mini, Qwen3-Omni-30B-A3B, and DeepSeek V4) execute on the **Zero-MLX Native Metal + ANE** runtime (`DmlxMetalRuntime`) with zero `libmlx`/`libmlxc` dependency. Legacy MLX compatibility adapters are opt-in only (`-Denable_mlx=true`).

---

## Choose a path

| Path | Execution | Best for | Status |
|---|---|---|---|
| Qwen3-Omni-30B-A3B-4bit | Zig runtime + single-CB Native Metal (Thinker + Talker + CodePredictor + NLC Code2Wav) | Local full-duplex Realtime voice + vision + desktop tool calling (`90.4 ms` first-audio, `41.1 ms` barge-in) | **Flagship / benchmarked (v0.0.14)** |
| Qwen4-35B-A3B-4bit + DFlash2 + ANE + MFlashKV | Zero-MLX Zig runtime + single-CB Native Metal + 3-engine ANE + CPU `pread` PLE + SSD KV | High-speed local MoE decode (`159.13 tok/s` GMean), low-RSS (`7.6–8.6 GB`), Macro-Chunk-256 + ANE prefill | **Flagship / benchmarked (v0.0.14)** |
| Qwen3.8-27B-4bit + DSpine / DFlash2 / MTP + ANE + MFlashKV | Zero-MLX Zig runtime + single-CB Native Metal + ANE split + SSD KV | Agent-harness serving, fast local 27B dense decode (`56.35 tok/s` single / `62.49 tok/s` pair) & 16K SSD KV | **Flagship / benchmarked (v0.0.14)** |
| Muse-Glimmer-1.5-30B-4bit + DFlash2 + ANE | Zero-MLX Zig runtime + single-CB Native Metal + concurrent 2-half ANE | High-throughput 30B dense+vision coding (`32.64 tok/s` coding, `73.77 tok/s` 2K decode, `332.38 tok/s` 2K prefill) | **Flagship / benchmarked** |
| Inkling-2-Mini-4bit + DFlash2 + ANE + MFlashKV | Zero-MLX Zig runtime + single-CB Native Metal + resident ANE + SSD KV | Fast local MoE decode (`60.64 tok/s` lossless single / `72.63 tok/s` pair) & Macro-Chunk-256 prefill | **Flagship / benchmarked (v0.0.14)** |
| DeepSeek V4 Flash | Native engine + packed SSD-streamed experts | Running a 284B MoE model under a 48GB memory budget | **Flagship / benchmarked** |
| Llama-like, Mistral, Qwen2/3, Gemma, GLM-4, Phi/Phi-3, LLaVA, GLM-5 Next | Optional `-Denable_mlx=true` compatibility adapters | Compatibility and development | **Opt-in / legacy** |
| n-gram speculation, PLD, EAGLE, DSpark and alternate Metal paths | Mixed | Kernel and decoding experiments | **Experimental** |

---

## Quick start

### One-command install (macOS, Apple Silicon)

```bash
curl -fsSL https://raw.githubusercontent.com/zouyee/dmlx/main/scripts/install.sh | bash
```

This downloads the latest [release](https://github.com/zouyee/dmlx/releases),
verifies the sha256, installs into `~/.local/share/dmlx`, and links the CLI to
`~/.local/bin/dmlx`. The release binary is self-contained (Zero-MLX native
Metal + CoreML/ANE) — nothing else to install, no Zig required.

### What runs on your Mac

Measured on an Apple M4 Pro with 48GB unified memory; see
[Benchmarks](#benchmarks) for protocols and raw artifacts.

| Model | Memory needed | Measured speed | Notes |
|---|---:|---:|---|
| Qwen3-Omni-30B-A3B-4bit (Native Realtime) | ~21.5–22.5 GiB unified memory | **90.4 ms** median first-audio · **41.1 ms** barge-in | v0.0.14 (single-model Audio+Vision+Voice over `/v1/realtime`; 100+ turn zero-leak soak) |
| Qwen4-35B-A3B-4bit + DFlash2 + ANE | ~7.59–8.55 GB server RSS (11.5 GB PLE via CPU `pread`) | **139.6 / 130.1 tok/s** 6-scene median (`T=0 / T=0.7`; math **224.6**) · **132.7 tok/s** 2-req `T=0.7` · **1,002.5 tok/s** 8K prefill · **0.15 s** 6K warm TTFT (38.9×) | v0.0.15 (`qwen4_verify` + Macro-Chunk-256 + Hadamard INT8 KV + 8-slot `PrefixCache`) |
| Qwen3.8-27B-4bit + DSpine / DFlash2 + ANE | ~17.10–19.35 GB RSS (fits in 48GB) | **56.35 tok/s** lossless single · **62.49 tok/s** 2-req DSpine · **351.7 / 328.4 tok/s** 2K/8K prefill | v0.0.15 (`qwen38_verify` + Hadamard INT8 KV + 8-slot `PrefixCache` + `T>0` pair batching) |
| Inkling-2-Mini-4bit + DFlash2 + ANE | ~17.98 GB RSS | **72.6 / 69.4 tok/s** 6-scene median (`T=0 / T=0.7`; math **92.9**) · **81.8 tok/s** 2-req `T=0.7` · **673.3 tok/s** 10K prefill · **0.21 s** 6K warm TTFT (43.4×) | v0.0.15 (`inkling2_verify` + Macro-Chunk-256 + 8-slot `PrefixCache` + `T>0` 4-slot batching) |
| Muse-Glimmer-1.5-30B-4bit + DFlash2 + ANE | ~18.5 GB RSS (14.95 GiB target + 2.6 GB Q8 drafter) | **51.6 / 50.6 tok/s** 6-scene median (`T=0 / T=0.7`; code **56.8**, file edit **74.5**, summary **93.5**) · **373.5 tok/s** 8.8K prefill · **0.75 s** 5.2K warm TTFT (19.2×) · **31.0 tok/s** 2-req `T=0.7` | v0.0.15 (`muse_glimmer_verify` + `BN=16 BM=16` single-read verify + 0-MB Q8 FlashAttention MMA + 2560-tok ANE + 8-slot `PrefixCache`) |
| DeepSeek V4 Flash 4bit (284B MoE) | ~20.3GiB RSS + SSD for cold experts | **1.24 tok/s** effective completion | 284B model under a 48GB budget via expert streaming |
| Llama / Mistral / Qwen2/3 / Gemma / GLM / Phi registry models | model-dependent | compatibility paths | see [Choose a path](#choose-a-path) |

### Models the easy way

One-command onboarding pulls the flagship model + its speculative drafter and wires every detected coding agent (`claude-code`, `codex`, `pi`, `opencode`, `dsh`):

```bash
dmlx setup                     # ensure flagship model + drafter + wire detected agents
dmlx serve -d                  # start in background (auto-picks model & drafter)
dmlx ask "Explain unified memory briefly."   # instant test against the running server
```

Day-to-day commands:

```bash
dmlx ls                        # list installed & available models + drafter status
dmlx pull qwen4-35b-a3b-4bit   # downloads model + companion DFlash2 drafter automatically
dmlx pull qwen3.8-27b-4bit     # downloads 27B dense + companion DSpine drafter automatically
dmlx serve                     # foreground serve (auto-picks model & speculative drafter)
dmlx status                    # check live server health & endpoints
dmlx logs                      # tail ~/.cache/dmlx/server.log
dmlx stop                      # gracefully shut down background server
dmlx doctor                    # hardware, Metal, runtime & model diagnostics
```

Pulled models land in `~/.cache/dmlx/models/` (override with `DMLX_MODEL_HOME`). Registered aliases: `qwen4-35b-a3b-4bit` (+ `qwen4-35b-a3b-dflash2`), `qwen3.8-27b-4bit` (+ `qwen3.8-27b-dspine` / `qwen3.8-27b-dflash2` / `qwen3.8-27b-mtp-4bit`), `qwen3.8-27b-super-adapter-4bit`, `inkling-2-mini-4bit` (+ `inkling-2-mini-dflash2`), and `deepseek-v4-flash-4bit`.

### Install from a release (no Zig required)

Download the latest `dmlx-*-macos-arm64.tar.gz` from
[GitHub Releases](https://github.com/zouyee/dmlx/releases) and unpack it:

```bash
tar -xzf dmlx-*-macos-arm64.tar.gz
./dmlx/bin/dmlx version
```

The release binary is self-contained (Zero-MLX native Metal + CoreML/ANE); nothing else
needs to be installed. The binary is ad-hoc signed, so on first run macOS may
require `xattr -dr com.apple.quarantine dmlx/` or right-click → Open.

### Install with Homebrew

```bash
brew install zouyee/tap/dmlx
```

The Homebrew tap lives in [`zouyee/homebrew-tap`](https://github.com/zouyee/homebrew-tap)
(mirrored in [`packaging/homebrew/dmlx.rb`](packaging/homebrew/dmlx.rb)) and is
updated automatically by the release workflow on every `v*` tag.

### Build from source

Requirements:

- macOS on Apple Silicon
- Zig 0.16 or newer

```bash
brew install zig

zig version
```

No `mlx-c` or Python runtime is required for the default Zero-MLX build. (To build legacy MLX compatibility adapters, pass `-Denable_mlx=true` with `mlx-c` installed.)

### Build

```bash
git clone https://github.com/zouyee/dmlx.git
cd dmlx
zig build -Doptimize=ReleaseFast
```

The binary is written to `zig-out/bin/dmlx`.

### Serve Qwen3-Omni-30B-A3B (Realtime Audio + Vision + Voice) *(new in v0.0.14)*

```bash
./zig-out/bin/dmlx serve \
  --model ~/models/Qwen3-Omni-30B-A3B-Instruct-4bit \
  --port 8080
```

- **One model, full-duplex**: serves OpenAI `WS /v1/realtime` (GA protocol) plus `POST /v1/chat/completions` and `POST /v1/responses` from a single resident 4-bit checkpoint — no separate Whisper STT or external TTS daemon required.
- **Sub-100ms native Metal pipeline**: zero-MLX Metal Thinker + Talker + Q4 CodePredictor + NLC zero-transpose Code2Wav (`90.4 ms` median first-audio latency, `41.1 ms` barge-in cancellation on Apple M4 Pro 48 GB).
- **Soak-tested for desktop agents**: persistent `OmniGpuWorker` & `SharedCode2WavWorker` eliminate Apple Silicon 32-`MTLCommandQueue` exhaustion and KV slice leaks (`21.5–22.5 GiB` flat across 100+ multi-modal turns, `8192`-token KV window, 1fps screen-frame note deduplication, native Qwen3 JSON `<tool_call>`).

### Serve Qwen4-35B-A3B with DFlash2 + ANE *(new in v0.0.9)*

```bash
export DMLX_QWEN4_DFLASH2_DIR=~/models/Qwen4-35B-A3B-Dflash2

./zig-out/bin/dmlx serve \
  --model ~/models/Qwen4-35B-A3B-4bit \
  --mlx \
  --speculative-mtp 7 \
  --port 8080
```

- **Low-RSS PLE streaming**: the 11.5 GB Per-Layer Embedding tables are read directly from disk via 12-thread CPU `pread` instead of occupying GPU RAM (~8.42 GB server peak RSS on 48GB M4 Pro).
- **Single-CB Native Metal DFlash2**: 8-bit native Metal drafter with 98K subset `lm_head`, multimodal Vision support (`mtpPrefillVision`), and warm 8K prefix cache hit at 0.237s TTFT (vs 10.49s cold). Optional `DMLX_QWEN4_KV_BITS=8` cuts QSA KV cache RAM by 46.88%.
- **ANE + GPU heterogeneous long-context prefill**: enabled by default on Apple Silicon with hardware/self-test guards and automatic GPU fallback (`DMLX_ANE=0` to disable). Offloads 30-layer GDN `in_proj_all` and 40-layer Shared Expert to ANE in parallel with GPU 256-expert routed MoE (2K 883.28 tok/s · 8K 870.86 tok/s, +13.4% vs GPU-only).

### Serve Qwen3.8-27B with MTP

The target model and MTP drafter are separate checkpoints.

```bash
export DMLX_QWEN38_MTP_DIR=~/models/Qwen3.8-27B-MTP-4bit

./zig-out/bin/dmlx serve \
  --model ~/models/Qwen3.8-27B-4bit \
  --mlx \
  --speculative-mtp 7 \
  --port 8080
```

`--speculative-mtp 7` sets the adaptive controller’s ceiling; it does not force every round to draft seven tokens.

**DFlash2 block drafter (experimental).** Instead of the sequential MTP head you can use the block-parallel [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) drafter (7 tokens per draft round, conditioned on backbone layers 5/19/33/47/61). Point `DMLX_QWEN38_DFLASH2_DIR` at the checkpoint before serving with `--speculative-mtp`:

```bash
huggingface-cli download z-lab/Qwen3.8-27B-DFlash2
DMLX_QWEN38_DFLASH2_DIR=~/.cache/huggingface/hub/models--z-lab--Qwen3.8-27B-DFlash2/snapshots/<rev> \
  ./dmlx/bin/dmlx serve --model qwen3.8-27b-4bit --speculative-mtp 7 --port 8080
```

Greedy (temperature 0) only for now; sampled drafting and vision prompts fall back or error. The drafter weights are quantized to 4-bit at load by default (`DMLX_DF2_DRAFTER_BITS=0` keeps bf16).

Measured on an M4 Pro 48 GB (temp 0, 256-token generations, `scripts/realistic_h2h.py`):

| scenario | decode tok/s | repeat-prompt TTFT |
|---|---|---|
| code generation | 33.6 | 0.15 s |
| multi-turn | 26.3 | 0.15 s |
| prose summary | 35.8 | 0.28 s |

How it works: the backbone exposes hidden-state taps at layers 5/19/33/47/61; the drafter conditions on those (projected once per committed token into a per-layer K/V ring), drafts 7 tokens in ONE parallel pass through 5 non-causal layers with two-tap dynamic convolutions, and a rank-256/top-16 candidate selector picks the block greedily. The standard draft→verify→commit path keeps outputs lossless (greedy output is bit-identical to the MTP path). Repeat prompts restore both the backbone KV snapshot and the drafter context, so the second turn skips prefill entirely. `DMLX_DF2_PREDRAFT=1` additionally builds the next block during verify (off by default — see HANDOFF.md for the measurements).

**LoRA adapters (experimental).** PEFT adapters can be merged into the quantized backbone at load time — verified with [harness-hub/Qwen3.8-27B-pi-adapted](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted) (r=32, 256 modules):

```bash
huggingface-cli download harness-hub/Qwen3.8-27B-pi-adapted
DMLX_LORA_ADAPTER=~/.cache/huggingface/hub/models--harness-hub--Qwen3.8-27B-pi-adapted/snapshots/<rev> \
  ./dmlx/bin/dmlx serve --model qwen3.8-27b-4bit --speculative-mtp 7 --port 8080
```

Each targeted linear is dequantized, merged as `W + (alpha/r)·B·A` in f32, and requantized — no runtime cost, but not bit-identical to a bf16 merge. Compatible with both MTP and DFlash2 speculative decoding.

Model-card parity for pi-adapted: serve with `DMLX_CHAT_EMPTY_THINK=1` (thinking off, as trained) and drive it over `/v1/chat/completions` (pi: `"api": "openai-completions"` in `~/.pi/agent/models.json`). Tool calls parse into structured `tool_calls` (qwen3_xml format). Verified end-to-end: the pi coding agent ran a fix-the-failing-test loop (pytest → diagnose → edit → green) against this server. Note the adapter was trained on bf16 weights; merging into a 4-bit backbone preserves behavior in our checks but Terminal-Bench scores were not reproduced. temp>0 requests bypass DFlash2 (greedy-only drafter) automatically.

MTP applies to streaming and non-streaming alike; benchmark measurements should still use non-streaming requests (SSE delivery adds overhead).

### Serve DeepSeek V4 Flash in native mode

Pack the routed experts once:

```bash
python3 scripts/repack_experts.py ~/models/DeepSeek-V4-Flash-4bit
```

Then start one server instance:

```bash
pkill -f "dmlx serve" 2>/dev/null; sleep 1

NATIVE_SMELT_N=20 ./zig-out/bin/dmlx serve \
  --model ~/models/DeepSeek-V4-Flash-4bit \
  --expert-packed-dir ~/models/DeepSeek-V4-Flash-4bit/packed_experts \
  --native \
  --port 8080
```

Do not use full expert preload on a 48GB machine. One DeepSeek V4 server already holds model weights and an expert cache; running two instances can exhaust unified memory.

### Query the server

```bash
curl http://127.0.0.1:8080/health

curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "default",
    "messages": [{"role": "user", "content": "Explain unified memory briefly."}],
    "max_tokens": 64,
    "temperature": 0,
    "stream": false
  }'
```

The server exposes OpenAI-style Chat Completions and an Anthropic-style Messages endpoint. It does not claim full compatibility with every endpoint or response field from either hosted API.

### Connect an agent harness

`dmlx connect` detects installed coding-agent CLIs and writes their config in one step (backing up existing files first):

```bash
dmlx connect                     # list harnesses, detect installed CLIs
dmlx connect --all --apply       # wire every detected harness at once
dmlx connect claude-code --apply # merge ANTHROPIC_* env into ~/.claude/settings.json
dmlx connect codex --apply       # append [model_providers.dmlx] to ~/.codex/config.toml
dmlx connect pi --apply          # merge providers.dmlx into ~/.pi/agent/models.json
dmlx connect opencode --apply    # merge provider.dmlx into ~/.config/opencode/opencode.json
dmlx connect dsh --apply         # write dsh profile patches (web/headless/dsh-tui)
dmlx connect aider               # print OPENAI_API_BASE exports
dmlx connect cline               # print Cline provider fields
```

For **DeepSeek Harness** (`dsh`), `dmlx connect dsh --apply` writes
`~/.dsh/profiles/<profile>/cordis.patch.yml` for the web, headless and
dsh-tui profiles: dmlx as a pi-ai provider, the local model as default
(with image input enabled and a 40960-token context window), and the
mutating tools enabled for the web profile. Then:

```bash
DMLX_LOCAL_KEY=local dsh web   # or: dsh headless "task"
```

`DMLX_LOCAL_KEY` is only a credential placeholder — dmlx ignores the value.
The served model's vision tower handles image input directly (PNG/JPEG via
stb_image, WebP/HEIC via a macOS ImageIO fallback). Codex uses
`wire_api = "responses"` (newer Codex releases removed the "chat"
wire API); /v1/responses supports function tools and ignores
reasoning/encrypted-content fields.

### Zero-wait restarts (agent workloads)

`dmlx serve` is restart-friendly by default:

- **Disk-persisted prefix snapshots** — the largest prefix snapshot is
  written to `~/.cache/dmlx/snaps/` (override with
  `DMLX_QWEN38_SNAP_DIR`, empty disables) and reloaded after a restart, so
  a harness's big static system prompt is prefilled once ever, not once
  per process.
- **Startup warmup replay** — the highest-token chat request body seen so
  far is kept at `~/.cache/dmlx/last_chat.json` (override with
  `DMLX_PROMPT_DUMP`, empty disables) and replayed with `max_tokens=1`
  three seconds after launch, pre-building snapshots before the first real
  turn arrives.
- **Token-prefix-stable prompts** — the server reuses cached token ids for
  the shared string prefix of consecutive requests, which is what makes
  the KV snapshot's exact-prefix match hit every turn (BPE re-tokenization
  of the full prompt is not prefix-stable).

---

## Benchmarks

Benchmark claims in this README are deliberately narrow. Each result names its model, hardware, content mode, and raw artifact. Do not compare results across different prompt templates, thinking modes, sampling settings, cache states, or metric definitions.

### Qwen3-Omni-30B-A3B Native Realtime (v0.0.14, Apple M4 Pro 48GB)

Single-machine measurements on Apple M4 Pro (48 GB unified memory, 273 GB/s), `Qwen3-Omni-30B-A3B-Instruct-4bit`, OpenAI `WS /v1/realtime` GA protocol:

| Metric | Before | v0.0.14 | Delta / Notes |
|---|---:|---:|---|
| Realtime `first_audio_ms` (median / mean) | `331.7 ms` | **`90.4 ms` / `89.3 ms`** | **3.67× faster** (`331.7 -> 175.1 -> 168.9 -> 90.4 ms`, commits `903eda3`, `4ff6f02`, `7718f90`, `db4cec0`) |
| Barge-in `response.cancel` latency | `2,851.9 ms` | **`41.1 ms`** | **69× faster** via per-step `TurnCallbacks.on_poll` (`1c21161`) |
| 100+ multi-modal turn soak memory | OOM at turn ~28 | **`21.5–22.5 GiB` (+0.0 MB drift)** | 0 OOM across 100+ turns, 13 WS sessions, 16 HTTP requests (`95de3ee`) |
| Live desktop agent E2E (Freefall 1fps + voice) | — | **6/6 steps PASS** | `first_text ~68–82 ms`, `first_audio ~94–114 ms`, live barge-in `82.6 ms` (`ee4ce92`) |

### Apple-MFlashKV 16K Paged & NVMe SSD Tiered KV (v0.0.13, Apple M4 Pro 48GB)

Cold-start 16K context (`T=0.0`, `DMLX_*_PAGED_KV=1`), 6/6 Needle recall PASS, and Rex `pi` Coding Agent E2E (`refactor_csv_pipeline`):

| Model | Baseline Native | Paged RAM (`0 SSD`) | Forced-Cold SSD | `pi` Agent E2E |
|---|---:|---:|---:|---|
| **Qwen4-35B-A3B-4bit** | `61.12 tok/s` | **`61.02 tok/s` (99.8%)** | **`41.84 tok/s`** *(259 MB SSD)* | PASS 1/1 in `27.87 s` (`9.62 GB` RSS) |
| **Qwen3.8-27B-4bit** | `55.65 tok/s` | **`54.34 tok/s` (97.6%)** | **`39.14 tok/s`** *(928 MB SSD)* | PASS 1/1 in `109.23 s` (`19.35 GB` RSS) |
| **Inkling-2-Mini-4bit** | `44.08 tok/s` | **`44.11 tok/s` (100.1%)** | **`25.49 tok/s`** *(~450 MB SSD)* | PASS 1/1 in `26.93 s` (`17.98 GB` RSS) |

### Multi-Scene Flagship Benchmarks (v0.0.15, Apple M4 Pro 48GB)

Single-machine measurements on Apple M4 Pro (48 GB unified memory, 273 GB/s), Zero-MLX default release binary (`dmlx serve --speculative-mtp 7`), `max_tokens=256` per scene, `top_p=0.95`. Harness: [`scripts/bench_multiscene.py`](scripts/bench_multiscene.py); raw JSON: [`benchmarks/results/multiscene_v0.0.15.json`](benchmarks/results/multiscene_v0.0.15.json).

| Model | `code` (`T=0 / 0.7`) | `file_edit` (`T=0 / 0.7`) | `json` (`T=0 / 0.7`) | `math` (`T=0 / 0.7`) | `summary` (`T=0 / 0.7`) | `prose` (`T=0 / 0.7`) | 6-Scene Median (`T=0 / 0.7`) | 8K+ Prefill | 5–6K Warm TTFT (`PrefixCache`) | `B=2` `T=0.7` (agg) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B-4bit** | 148.7 / 132.0 | 130.6 / 113.4 | 122.6 / 130.0 | **224.6 / 195.8** | 149.8 / 130.2 | 108.8 / 102.5 | **139.6 / 130.1 tok/s** | **1,002.5 tok/s** *(8.2K)* | `5.86 s -> 0.15 s` (**38.9×**) | **132.7 tok/s** |
| **Inkling-2-Mini-4bit** | 82.7 / 72.8 | 75.8 / 69.7 | 64.0 / 69.1 | **92.9 / 88.8** | 69.3 / 62.2 | 66.1 / 64.4 | **72.6 / 69.4 tok/s** | **673.3 tok/s** *(10.3K)* | `8.99 s -> 0.21 s` (**43.4×**) | **81.8 tok/s** |
| **Muse-Glimmer-1.5-30B-4bit** | 56.8 / 30.9 | 64.5 / **74.5** | 46.5 / 35.1 | **72.3 / 66.1** | 44.9 / **93.5** | 32.1 / 31.6 | **51.6 / 50.6 tok/s** | **373.5 tok/s** *(8.8K)* | `14.29 s -> 0.75 s` (**19.2×**) | **31.0 tok/s** |

### Sampled Speculative Decoding & 2-Request Pair-Batching (v0.0.12, Apple M4 Pro 48GB)

Single-machine measurements on Apple M4 Pro (48 GB unified memory, 273 GB/s), `T=1.0, top_p=0.95, top_k=20, 512 output tokens`, `--speculative-mtp 7`, `DMLX_CHAT_REASONING_EFFORT=low`:

| Model / Drafter | `1req_short` | `2req_short` (total) | Long Context | Notes |
|---|---:|---:|---:|---|
| **Qwen4-35B-A3B-4bit + DFlash2** | **123.2 tok/s** | **138.7 tok/s** | **80.8 tok/s** *(2req 16K decode)* · **63.9 tok/s** *(1req 23.4K)* | M3 Ultra bw-eq: `~370` / `~416` / `~242 tok/s` |
| **Qwen3.8-27B-4bit + DSpine** | **51.05 tok/s** | **62.49 tok/s** | **44.12 tok/s** *(1req 8K)* | Avg **52.55 tok/s** (+10.4% vs baseline; surpasses DFlash2 `52.21`) |
| **Qwen3.8-27B-4bit + DFlash2** | **52.65 tok/s** | **60.58 tok/s** | **43.41 tok/s** *(1req 8K)* | Avg `52.21 tok/s`; native single-CB pair verify (`74.2 ms/round`) |
| **Inkling-2-Mini-4bit** | **60.6 tok/s** | **72.6 tok/s** | — | Fused `inkling_swiglu_interleaved` + `inkling_moe_combine` (+4.3%) |

### Qwen4-35B-A3B & Qwen3.8-27B DFlash2 + ANE (v0.0.11, Apple M4 Pro 48GB)

Single-machine measurements on Apple M4 Pro (48 GB unified memory, 273 GB/s), `--prefix-cache-entries 0 --prefix-cache-mb 0`, `--speculative-mtp 7` with native DFlash2 drafters, streaming SSE:

| Model / Workload | Baseline | v0.0.11 | Delta | Peak RSS |
|---|---:|---:|---:|---:|
| **Qwen4-35B-A3B-4bit** Decode (GMean, native `qwen4_verify`) | 134.2 tok/s *(Splash 1.7.6)* | **159.13 tok/s** | **+18.6%** | 7.59–8.55 GB |
| **Qwen4-35B-A3B-4bit** Prefill 2K / 8K (3-engine ANE + QSA) | 856.21 tok/s | **1,186.30 tok/s** *(2K 1,165.9 / 8K 1,207.0)* | **+38.6%** | 7.59–8.55 GB |
| **Qwen3.8-27B-4bit** Decode (4-case GMean: short/2K/8K) | 40.93 tok/s | **44.80 tok/s** *(2K greedy 50.30 · short 46.99)* | **+9.5%** | 18.94 GB |
| **Qwen3.8-27B-4bit** Prefill 2K / 8K (2-step ANE split + fused GDN) | 314.09 tok/s | **339.85 tok/s** *(2K 351.7 / 8K 328.4)* | **+8.2%** | 17.10 GB |

*Note: Single M4 Pro host, subject to ~1–2% thermal variance; Qwen3.8 greedy prefix parity verified against golden baseline (≥292 chars exact match) and Qwen4 verified 16/16 exact greedy oracle + 8/8 tokenizer + >2048 QSA needle recall.*

### Qwen3.8-27B-4bit speculative decode

- **Hardware:** Apple M4 Pro, 48GB unified memory
- **Model:** local Qwen3.8-27B-4bit target with the same MTP drafter for both engines
- **Protocol:** greedy, non-streaming, one server at a time, prefix cache disabled or defeated, interleaved A/B
- **Metric:** streamed token-equivalent content deltas per second during decode; the protocol observed one delta per token for these engines, but SSE does not guarantee this generally

| Workload | dmlx | omlx-mtp | Difference | Source |
|---|---:|---:|---:|---|
| Non-thinking decode headline | **43.2/s** | 36.1/s | **+19.7%** | [`final_nothink_20261106.json`](artifacts/final_nothink_20261106.json) |
| Aligned thinking decode headline | **40.5/s** | 35.6/s | **+13.8%** | [`think_latch_20261106.json`](artifacts/think_latch_20261106.json) |
| Thinking, code | **47.1/s** | 37.7/s | **+24.9%** | [`think_latch_20261106.json`](artifacts/think_latch_20261106.json) |
| Thinking, math | **46.6/s** | 42.3/s | **+10.2%** | [`think_latch_20261106.json`](artifacts/think_latch_20261106.json) |
| Short-prompt TTFT, non-thinking | **0.28s** | 0.91s | **3.2× lower** | [`final_nothink_20261106.json`](artifacts/final_nothink_20261106.json) |

The headline is the arithmetic mean of the `code`, `prose`, and `math` prompt results. The intentionally predictable `count` prompt is excluded. “Aligned thinking” means both arms receive the same explicit reasoning directive; unaligned thinking outputs are not comparable because speculative acceptance depends on the text each engine generates.

The harness, prompt set, aggregation, cache controls, and metric definitions are in [`scripts/compare_engines.py`](scripts/compare_engines.py). The raw artifacts currently report engine versions as `?`; treat the figures as a recorded local result, not a portable guarantee.

Historical comparisons against `mlx-vlm` and `mlx-lm` are not used as headline claims because several earlier runs mixed decode-only rates with end-to-end rates or compared speculative and non-speculative execution. The common-basis result against `mlx-vlm` was parity, not a demonstrated win. See [`HANDOFF.md`](HANDOFF.md) for the measurement history and withdrawn conclusions.

### DeepSeek V4 Flash native path

- **Hardware:** Apple M4 Pro, 48GB
- **Configuration:** native mode, packed experts, `NATIVE_SMELT_N=20`
- **Source of truth:** [`performance-benchmark.json`](docs/en/analysis/performance-benchmark.json)

| Metric | Result |
|---|---:|
| Standard effective completion throughput | **1.236 tok/s** — median of three 5-token HTTP requests |
| Long-decode diagnostic | 1.950 tok/s — 100 tokens, excluded from the standard median |
| Startup to health-ready | 7.218s |
| Peak RSS | 21,829,861,376 bytes, about 20.3GiB |
| Correctness | Paris PASS; 7/7 end-to-end prompts PASS |

See the [human-readable report](docs/en/analysis/performance-benchmark.md) for request-level timings, telemetry coverage, configuration, and unavailable metrics. In particular, the report does **not** claim a true HTTP TTFT measurement for this run.

### Reproduce locally

```bash
# Qwen3.8 benchmark
EXTRA_SERVE_FLAGS="--speculative-mtp 7" \
  bash scripts/run_benchmark_qwen38.sh ~/models/Qwen3.8-27B-4bit

# DeepSeek V4 correctness
bash scripts/dsv4_smoke.sh
bash scripts/run_kernel_tests.sh
bash scripts/run_mla_attention_test.sh

# DeepSeek V4 standard benchmark
NATIVE_SMELT_N=20 bash scripts/run_benchmark.sh --native \
  ~/models/DeepSeek-V4-Flash-4bit
```

Benchmark numbers are hardware-, model-, prompt-, and version-specific. Please attach the raw artifact when reporting a result.

---

## How the Qwen3.8 MTP path works

```text
prompt
  │
  ├─ target prefill ───────────────► first target token
  │                                      │
  │                                 MTP head cache
  │                                      │
  └─► adaptive draft chain: d1 → d2 → … → dN
                                         │
                         one target verify over [token, d1…dN]
                                         │
                         accept longest matching prefix
                                         │
                         commit accepted state / rollback rejected state
                                         └─► next round
```

Important implementation points:

- `src/models/qwen38/mtp.zig` — MTP head, cache, chained draft body, coarse candidate head
- `src/models/qwen38/gdn.zig` — Gated DeltaNet prefill, verify, decode, and custom kernels
- `src/models/common/verify_qmm.zig` — shape-based split-K and simdgroup-matrix routing
- `src/model_registry.zig` — target/drafter adapter, prompt priming, commit, and rollback
- `src/engine/engine_loop.zig` — speculative request loop and adaptive depth controller

---

## How DeepSeek V4 fits in 48GB

The routed MoE has 256 experts per layer and activates six per token. Loading every expert for every layer would require about 147GB even in the packed format, so the native path uses a bounded working set:

```text
request
  │
  ├─ resident non-expert weights
  ├─ SMELT hot experts in unified memory
  └─ cold expert miss
       └─ async pread from packed_experts/
            └─ routed Metal kernel
```

Approximate memory budget for the tested 48GB machine:

| Component | Approximate memory |
|---|---:|
| Non-expert model weights | ~5GB |
| Attention and mHC weights | ~2GB |
| SMELT expert cache, `N=20` | ~11GB |
| Metal buffers | ~2–3GB |
| OS and other processes | ~3–5GB |

`N=20` leaves room for the OS page cache and is the recommended default. Larger hot sets can improve hit rate but approach the machine’s memory limit quickly.

---

## API and runtime boundaries

Currently exposed routes:

- `WS /v1/realtime` (OpenAI Realtime GA protocol: full-duplex Audio-in + Vision-in + 24 kHz Voice-out + `<tool_call>` + barge-in, Qwen3-Omni path)
- `POST /v1/chat/completions`
- `POST /v1/completions` (legacy raw-text completion)
- `POST /v1/responses` (+ `GET`/`DELETE /v1/responses/{id}`, `/v1/responses/compact`)
- `POST /v1/messages` (+ `POST /v1/messages/count_tokens`)
- `POST /v1/audio/transcriptions` / `POST /v1/audio/speech` (native zero-Python Whisper STT & Kokoro-82M TTS)
- `POST /v1/tokenize` / `POST /v1/detokenize` (aliases `/tokenize`, `/detokenize`)
- `POST /v1/embeddings` (last-hidden pooling, Qwen3.8 path)
- `GET /v1/models`
- `GET /metrics` (Prometheus text format, also `/v1/metrics`)
- `GET /api/status`
- `GET /health`
- `POST /shutdown`

Current boundaries:

- the HTTP service starts with one configured model
- request handling is currently serialized through the active engine path
- MTP performance measurements use non-streaming requests
- registered architecture support is broader than the set of continuously benchmarked checkpoints
- experimental speculative methods and alternate Metal paths may have no stable server entry point

These boundaries are intentional documentation, not a roadmap promise.

---

## Build, test, and benchmark

```bash
make                 # ReleaseFast build
make test            # build + unit tests
make verify          # model-backed DeepSeek V4 verification
make benchmark       # DeepSeek V4 benchmark; requires local model and packed experts
make check           # test + verify + benchmark
```

Metal changes should also run:

```bash
bash scripts/run_kernel_tests.sh
bash scripts/run_mla_attention_test.sh
```

Model-backed commands require the corresponding local checkpoints and enough unified memory. They are not part of a lightweight dependency-only test run.

---

## Repository map

```text
src/
├── main.zig                     CLI entrypoint & serve argument dispatch
├── cli/                         daemon, interactive chat, and offline CLI tools
├── bench/                       micro-benchmarks
├── dbg/                         diagnostic probes
├── dev_tests/                   oracle dumps and hardware integration tests
├── internal.zig                 lazy internal module index for dev tools
├── model_registry.zig           architecture detection & VTable registry
├── engine/
│   ├── engine_loop.zig          request admission, continuous batching, lifecycle
│   ├── engine_speculative.zig   single-request MTP / DFlash2 chain & tree loop
│   ├── mtp_depth_controller.zig online adaptive speculative draft-depth controller
│   ├── engine_pair_batch.zig    dual-request Pair-Batch speculative tree loop
│   └── prefix_cache.zig         system-prompt prefix cache & snapshots
├── server/                      HTTP & WebSocket endpoints (OpenAI / Responses / Anthropic / Realtime / Audio)
├── audio/                       native Mel spectrogram, Silero VAD v6 / RMS VAD, Whisper STT & Kokoro-82M TTS
├── metal_infer/
│   ├── metal_common.h           shared Metal device, Q4 buffer wrap, library compile & queue helpers
│   ├── ane_common.h             shared AppleNeuralEngine runtime, IOSurface & MIL loader helpers
│   ├── metal_kernels_common.h   shared MSL primitives, Hadamard+INT8 KV, Top-K/Gumbel samplers & Q4 QMM templates
│   ├── qwen3_omni_verify.{m,zig} Qwen3-Omni single-CB native Metal Thinker + Talker + CodePredictor engine
│   ├── qwen4_verify.{m,zig}     Qwen4 40-layer single-CB native Metal verify & Macro-Chunk-256 prefill engine
│   ├── qwen38_verify.{m,zig}    Qwen3.8 single-CB native Metal verify engine
│   ├── inkling2_verify.{m,zig}  Inkling-2-Mini single-CB native Metal verify & Macro-Chunk-256 prefill engine
│   ├── dflash2_native.{m,zig}   shared DFlash2 native Metal speculative drafter
│   └── engine.c                 DeepSeek V4 native Metal engine
├── models/
│   ├── common/                  shared KV, paged_kv, prefix_slot_table, qwen_vision_host, speculative & verify_qmm
│   ├── qwen3_omni/              Qwen3-Omni Thinker, AudioTower, VisionTower (DeepStack/3D-MRoPE), Talker, NLC Code2Wav & session
│   ├── qwen4.zig + qwen4/       Qwen4 serving model & ane/snapshot/moe/gdn/attn/qsa/ple/hc/adapter/loader modules
│   ├── qwen38.zig + qwen38/     Qwen3.8 serving model & ane/prefix/kernels/verify/gdn/attn/dflash2/dspine/mtp/adapter/loader
│   ├── inkling2.zig + inkling2/ Inkling-2-Mini serving model & weights/kv/ops/kernels/moe/prefix/dspark/adapter/loader
│   └── deepseek_v4.zig          DeepSeek V4, GLM-5.3, Llama model paths
├── kvcache/                     KV-cache strategies & paged SSD tiered store
├── tokenizer/                   BPE & streaming detokenizer implementations
├── guided.zig                   regex and JSON-constrained decoding
└── trainer.zig                  local training experiments

scripts/                         conversion, correctness, profiling, benchmarks
artifacts/                       raw benchmark and diagnostic outputs
docs/                            design notes, adaptation guides, and measured reports
```

---

## Documentation

| Document | Purpose |
|---|---|
| [DeepSeek V4 benchmark report](docs/en/analysis/performance-benchmark.md) | Current native benchmark, protocol, and telemetry |
| [DeepSeek MoE technical notes](docs/en/deepseek-moe/README.md) | Packed experts and native MoE execution |
| [Qwen3.8 MTP engineering history](HANDOFF.md) | Optimization campaign, measurement corrections, and remaining limits |
| [MTP framework plan](docs/analysis/mtp-framework-plan.md) | Direction for a reusable speculative-decoding framework |
| [Contributing](CONTRIBUTING.md) | Development workflow |
| [Changelog](CHANGELOG.md) | Release history |

Some files under `docs/analysis/` are engineering journals rather than current user documentation. Prefer the benchmark artifact and current source when a historical note conflicts with a measured result.

---

## Acknowledgments

Native Metal + CoreML/ANE runtime written in Zig & Objective-C, originally bootstrapped alongside [Apple MLX](https://github.com/ml-explore/mlx).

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
