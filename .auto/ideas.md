# Qwen4 P6 Optimization Ideas Backlog

## Segment 1: Decode (`decode_tok_s` -> > 70 tok/s, `verify8_ms` -> < 20 ms)
- [ ] **Fused GDN decode Metal kernel**: Parameterize or adapt `src/models/qwen38_gdn.zig` fused Metal kernel for Qwen4 GDN (`Hv=32, Hk=16, D=128`, `normalize_qk` with `eps/128`, `sigmoid(z)` output gate, fp32 conv1d + recurrence). Replaces ~25 MLX ops/layer × 30 layers = 750 ops/token!
- [ ] **Fused HC (`mx.compile` or Metal kernel)**: Each token runs 81 HC mixes/combines (40 attn + 40 moe + 1 final norm). Fuse `groupedRmsNorm` + `down` + `silu(x/4)` + `2*sigmoid(x/4)` + `mix` and `combine` via `mx.compile` or custom Metal kernel.
- [ ] **Fused FullAttn decode Metal kernel**: Adapt `src/models/qwen38_attn.zig` fused decode kernel for `H=16, Hkv=2, D=256, GQA=8` (with QSA sparse gather when `T > 2048`, direct full KV when `T <= 2048`).
- [ ] **Pre-allocated KV / conv / QSA ring buffers**: Eliminate `concatenateAxis` per decode step on all 10 FullAttn layers (`k_cache`, `v_cache`) and 30 GDN layers (`conv_state`) — huge allocation/copy savings!
- [ ] **Fused MoE routing + shared expert**: Combine router top-8 softmax + `gather_qmm` + sigmoid shared expert (`mx.compile` on the MoE block or fused Metal kernel).
- [ ] **Fused PLE layer**: Single-token PLE conv1d + signed-sqrt gate via `mx.compile` or Metal kernel + async `pread` prefetching next layer's PLE rows while GPU runs current layer!
- [ ] **Zero-replay `commitVerify`**: Replace `forwardTokens(ids[0..accepted])` replay on partial accept with per-step state tape rollback (for `S=8`, saves up to 7 full tokens of compute!).
- [ ] **`mx.compile` whole decode layer**: Compile GDN layer body and FullAttn layer body and MoE block with MLX `compile` to fuse elementwise ops and cut command-buffer dispatch overhead!
- [ ] **Skip `lm_head` on intermediate prefill tokens**: Already slices last token when `last_only=true`; also fuse final `HC.mix` + `lm_head`!
- [ ] **Avoid bf16->f32 casts in `argmaxLastGpu` and `mtpVerifyArgmax`**: Direct bf16 `argmaxAxis` (strictly monotonic!).

## Segment 2: DFlash2 (`dflash2_client_tok_s` -> > 175/126/115 tok/s)
- [ ] **Quantized embed gather for DFlash2**: Replace 1.02 GB `df2_embed_bf16` dequantized copy with `embed_tokens.gather(block_ids)` — saves 1 GB RAM + faster load.
- [ ] **`mtpPredraft` overlap**: Run DFlash2 draft on GPU asynchronously while host processes accept/SSE.
- [ ] **Subset vocab `lm_head` for DFlash2 draft**: Reuse `Qwen38VTableAdapter` 96K/148K vocab tiering for DFlash2 draft `lm_head` (`df2_draft_ms` 7ms -> 2.5ms!).
- [ ] **PrefixCache in `mtpPrefill`**: Restore `prefix_snap` + `df2_ctx` snapshot on `warm_8k` with DFlash2 enabled!

## Segment 3: Prefill (`prefill_2k_tok_s` & `prefill_8k_tok_s` -> > 950 tok/s, `warm_8k` -> < 180 ms)
- [ ] **Fused GDN chunked prefill Metal kernel**: Replace eager `for (0..s)` Zig loop (7,680 dispatches per 256-tok chunk!) with a single fused Metal kernel scanning all `s` steps per head in threadgroup registers! (Expected **5-10× prefill speedup** immediately!)
- [ ] **Sorted `gather_qmm` MoE prefill**: Sort `(token, expert)` pairs by expert ID before `gather_qmm` (`sorted_indices=true`) when `S >= 16`!
- [ ] **Parallel `pread` PLE prefill prefetch**: Prefetch all 40 layers' PLE rows for a 256-token chunk in parallel CPU threads while GPU runs earlier chunks.
- [ ] **ANE two-step prefill (`ane_split`)**: Port `src/metal_infer/ane_split.{h,m,zig}` to run Qwen4 dense GDN/Attn projections on ANE overlapped with GPU MoE if pure GPU prefill doesn't exceed 950 tok/s.
