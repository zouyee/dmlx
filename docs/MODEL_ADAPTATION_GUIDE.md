# New Model Adaptation Guide for `dmlx`

This guide is the standard blueprint for adapting a new LLM / VLM architecture (dense, MoE, hybrid GDN/linear-attention, MLA, or speculative drafter) in `dmlx` on Apple Silicon.

Read this together with [docs/AGENT_E2E_OPTIMIZATION.md](AGENT_E2E_OPTIMIZATION.md) before writing code.

---

## 1. End-to-End Bring-Up Sequence (Recommended Order)

Bring up every new model in **4 incremental, verifiable stages** — never jump to custom Metal/ANE kernels before Stage 1 passes token-for-token parity against MLX/PyTorch reference!

### Stage 1: Correctness-First MLX Reference Path
1. **Architecture detection & registry (`src/model_registry.zig`)**:
   - Inspect `config.json` (`architectures`, `model_type`, `text_config`, `quantization`, `tie_word_embeddings`).
   - Add a loader entry in `detectArchitecture` / `loadModelVTable` producing a `generation.ModelVTable`.
2. **Weight loader (`src/models/<arch>_loader.zig`)**:
   - Use `safetensors_reader` + index caching (`Loaded index from cache`).
   - Handle MLX 4-bit/8-bit affine quantized weights (`weight`, `scales`, `biases`, `group_size`, `bits`) and optional unquantized norms/biases/embeddings.
   - For huge embedding/PLE tables (e.g., Qwen4 11.5 GB PLE), prefer `pread` streaming over loading the full table into wired GPU RAM to keep RSS `< 10 GB`.
3. **Forward pass & KV cache (`src/models/<arch>.zig`)**:
   - Implement pre-allocated KV slabs (doubling capacity, in-place slice update — zero `concatenateAxis` copies in decode).
   - For hybrid linear-attention + full-attention models (e.g., Qwen3.8 / Qwen4 GDN + FullAttn), keep fixed-size recurrent/conv states for linear layers and dynamic slabs only for full-attention layers.
   - Verify **bitwise/top-1 parity** against `mlx-lm` on a 32-token greedy prompt before optimizing.

### Stage 2: Serving Protocol, Chat Template & Tool-Call Wiring
1. **Chat template & thinking parser (`src/server/chat_template.zig`, `src/server/openai.zig`)**:
   - Verify exact special token IDs (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, EOS/stop IDs) from `tokenizer_config.json`.
   - Support `DMLX_CHAT_REASONING_EFFORT=low` (and avoid forcing empty thinking by default on coding agents).
2. **Prefix caching (`src/model_registry.zig`)**:
   - Implement `snapshotState` / `restoreState` covering **all** mutable layer states (KV slabs + conv/SSM recurrent states + QSA/indexer states) using lazy cloning + a single batched `mlx_eval(vec)`.
   - Wire the **hash-keyed disk-backed 2-slot PrefixCache** (`prefix_snap` for latest turn + `sys_prefix_snap` pinned via shared `findAgentPrefixBoundary` at the 2nd-to-last `<|im_end|>` capturing system + developer prompts) plus `live_tokens` tracking for zero-copy live-state multi-turn continuation.
   - For speculative `verify` `pre_snap`, omit retaining FullAttn KV slabs (`snapshotVerifyPreState`) so KV slab `refcount` stays `1` and MLX `sliceUpdate` mutates in-place without copying hundreds of MB per round.
3. **OpenAI & Responses API compatibility (`src/server/http.zig`, `src/server/responses.zig`)**:
   - Verify both `/v1/chat/completions` (`pi`, `aider`, `cline`) and `/v1/responses` (`codex`) streaming + tool calling + `usage` fields.

### Stage 3: Speculative Decoding (MTP / DFlash2)
1. **Drafter loading & auto-discovery (`resolveDrafterDir` in `src/model_registry.zig`)**:
   - Support `--speculative-mtp <n>` auto-discovery alongside explicit override env vars (`DMLX_<ARCH>_DFLASH2_DIR`, `DMLX_<ARCH>_MTP_DIR`).
2. **Mandatory `MtpOps` contract for both greedy and sampled (`temperature > 0`)**:
   - Never ship with `.greedy_only = true` if the model will serve coding agents.
   - For tree drafters (DFlash2 / DSpine), wire `draftTreeSampled` (using shared nucleus-gated coupled Gumbel-Max `tau=1.8, noise_w=0.55, det >= max_det - 5.0`) + `verifyTreeSample` (`accept_gpu.sampleTargetRowsKeyedGpu` keyed by `anchor_pos + depth`).
   - For sparse-attention models (`kv_len > idx_budget`), implement exact per-row GPU `sparseTreeAttention` (avoiding dense O(`kv_len`) SDPA and unused dense masks during tree verify).
   - Wire `draftGreedy` (greedy GPU-chained) **and** `draftSparseBlock` (sampled sparse top-K via `sampling.sampleSparseCandidates` -> `SparseDraftSupport`, avoiding `[vocab]` CPU allocations) for chain fallback.
   - Wire `verifyLogitsNative` returning native `bfloat16` target logits and pass a sticky `skip_argmax` flag to native verify kernels on sampled rounds (reset in `mtpPrefill`, never in `mtpVerifyTree` defer) so `lm_head` is never computed twice and `CopyIndex` rounds never fall out of `tree_mode`.
   - Ensure `src/server.zig` preloads `ops_mtp.enable()` and `accept_gpu.precompileKernels()` before `acceptLoop` so Request 1 has zero drafter-init `queue_ms`.

### Stage 4: Apple Silicon Performance Engineering (Metal Single-CB + ANE)
1. **Native Metal single-CB verify (`src/metal_infer/<arch>_verify.m`)**:
   - Fuse the entire verify pass (`L = 2..8` tokens) into a single `MTLCommandBuffer` to eliminate MLX graph/dispatch overhead.
   - Expose `final_normed_bf16` (shared Metal buffer) so sampled rounds can lazily run `lm_head` without re-running the backbone, and gate `p_lm_s1/s2` behind `!inp->skip_argmax`.
2. **ANE offload (`src/metal_infer/<arch>_ane.m`)**:
   - Offload compute-heavy, bandwidth-friendly dense projections during prefill (e.g., GDN `in_proj_all`, shared expert, `o_proj`) to CoreML/ANE when `seq_len >= ane_min_tokens`, verifying relative RMS error (`rel_rms < 0.03`) and prefill speedup on 2K/8K prompts.
3. **KV quantization**:
   - Support 8-bit or 4-bit KV slabs (`DMLX_QWEN4_KV_BITS=8` / `--kv-bits 4`) so 128K–256K contexts fit cleanly in 32–48 GB unified memory.

---

## 2. Mandatory Verification Gate Before Merging

1. **Formatting & Unit Tests**: `zig fmt --check` and `zig build test` (all pass, zero regressions).
2. **Kernel Tests** (if any `.m` / `.metal` file changed): `bash scripts/run_kernel_tests.sh`.
3. **Greedy Throughput & Prefill Parity**: `make benchmark` (2K/8K prefill + 4-case decode GMean + Peak RSS).
4. **Coding Agent E2E Matrix**: Run `benchmarks/pi_agent_bench/run_pi_bench.py` on both `--harness pi` and `--harness codex` (`--thinking low`), verify `4/4` pass rate, multi-turn + system-prompt PrefixCache hits, and zero `503` memory-guard rejections.
