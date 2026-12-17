# Autoresearch: Qwen3-Omni-30B-A3B-Instruct-4bit Decode Throughput Optimization

## Objective
Maximize `Qwen3-Omni-30B-A3B-Instruct-4bit` (`thinker` 48-layer 128-expert Top-8 MoE, `hidden=2048`, `moe_inter=768`, 4-bit affine `group_size=64`) decode throughput (`decode_tok_s`, higher is better) on Apple M4 Pro (48 GB Unified Memory, ~273 GB/s DRAM bandwidth) while preserving **exact greedy text parity**.

## Hardware Roofline
- Active weights per decode token: 48 layers × (QKV + O + 8/128 MoE gate/up/down) ≈ **1.7 GB/token** (4-bit quantized).
- Theoretical M4 Pro memory-bandwidth ceiling: `273 GB/s / 1.7 GB ≈ 160 tok/s` (realistic Native Metal single-CB target: **110–145 tok/s**).
- Stage 1 baseline (pure eager MLX C-API): **~26.5 tok/s** (~5–6× headroom).

## Metrics
- **Primary**: `decode_tok_s` (`tok/s`, higher is better) — median of 2 consecutive runs of `dmlx chat --max-tokens 64 --temperature 0` on `/Users/zouyee/models/Qwen3-Omni-30B-A3B-Instruct-4bit`.
- **Secondary**: `total_ms`, `run1_tok_s`, `run2_tok_s`, `gen_tokens`.

## How to Run
`./.auto/measure.sh` — builds `zig build -Doptimize=ReleaseFast` and runs `.auto/bench_qwen3_omni_decode.py`.

## Files in Scope
- `src/models/qwen3_omni/{config,thinker,adapter,session,audio_tower,vision_tower,talker,code2wav}.zig`
- `src/metal_infer/` (new `qwen3_omni_verify.{h,m,zig}` + `qwen3_omni_verify_kernels.h` reusing `metal_kernels_common.h`)
- `build.zig` (if registering new Objective-C/Metal inference files)
- `src/generation.zig`, `src/kvcache.zig`, `src/cli/chat.zig` (only if needed for decode pipelining / KV cache efficiency)

## Optimization Roadmap (Ordered by Expected Impact)
1. **Wave 1 — MLX Graph Fusion (Quick Wins, 26.5 → ~55–70 tok/s)**:
   - Fuse `switch_gate` + `switch_up` into single `switch_gate_up` `QuantLinear` per layer (halves `gather_qmm` launches from 3 → 2 per layer, shares input tensor read, mirrors `src/models/qwen4/moe.zig`).
   - Fuse `q_proj` + `k_proj` + `v_proj` into single `qkv_proj` `QuantLinear` per layer (3 launches → 1 launch per layer).
   - Fuse 7-op MLX router (`astype` + `softmax` + `negative` + `argpartition` + `slice` + `takeAlongAxis` + `sum` + `divide`) into a single 1-warp Metal kernel (`router_topk8` for 128 experts, mirroring `qwen4/moe.zig`).
   - Eliminate per-step allocations & `mx.compile` / `StandardKVCache` doubling slabs + async token pipelining.
2. **Wave 2 — Native Metal Single-CB Decode Engine (~70 → ~115–145 tok/s)**:
   - Implement `src/metal_infer/qwen3_omni_verify.{h,m,zig}` reusing `metal_kernels_common.h` (`DMLX_Q4_HALF_MMA_STEP`, `MTLResidencySet`, fused QKV + QK-Norm + RoPE + GQA Flash Decode + fused 128-expert Top-8 router + `q4_moe_gu_swiglu_sg8` + `q4_moe_down_sg8` + `lm_head` argmax), executing all 48 layers in a single Metal command buffer with zero MLX dispatch overhead.
3. **Wave 3 — Talker & Realtime Path**:
   - Apply the same fused QKV / fused `switch_gate_up` / fused router optimizations to `TalkerModel` (20-layer 128-expert Top-6 MoE) so Realtime audio TTFA drops in lockstep.

## Constraints
- **Exact greedy parity**: output text prefix on the deterministic benchmark prompt must match baseline character-for-character (zero silent accuracy drift).
- `.auto/checks.sh` (`zig fmt --check src/models/qwen3_omni` + `zig build test -Dtest-filter=qwen3_omni`) must pass.
