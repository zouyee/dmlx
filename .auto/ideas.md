# Qwen4 P6 Optimization Ideas Backlog

## Current Splash H2H session (2026-12-11, rebuilt after accidental reset)
- [x] A/A: first cold run was ~10% slow globally; treat isolated ~2% throughput changes as noise. A/B/A same-window comparison is mandatory.
- [x] `children=3`, M=8: marginal greedy-code gain only, greedy text regressed.
- [x] Defer DFlash2 ring eval until after token 1: no TTFT gain, decode regressions; reverted.
- [x] Prefill trace: setup 0.2 ms, forward 292 ms, final eval 32 ms (medians). HC ~193 ms dominates the forward.
- [x] Short prompts skip periodic async_eval except Layer 0: no TTFT gain; reverted.
- [x] M=12 / 11 draft nodes: native verify caps at 8, MLX fallback ~45-48 tok/s sampled text; rejected.
- [x] Disable native residency set: TTFT stayed ~324 ms; reverted.
- [x] Adaptive 3/5/7-node widths (12+3N and 24+N cost models): both lost; fixed 7 nodes best.
- [x] CopyIndex copy_min=4 worse; copy_min=8 gains did not survive default-value verification.
- [x] KEEP (#137 / 0c024f6): final-row-only last-layer HC/MoE + copy_min=8: TTFT -1.52%, greedy code +1.33%.
- [x] Native 8-token chunked greedy prefill (#140-142): TTFT -2.26% only; M=8 per-chunk cost negates the win.
- [x] MoE counting-sort kernel (#143-144): ~0.85% slower than MLX argsort.
- [x] Calibrated probability tree pruning (#145-147): failed warm-up validation.
- [x] Router+softmax+counting-sort fusion (#148): neutral.
- [x] SG8 gate_up->SwiGLU->down threadgroup fusion (#149-152): code -6.5%, long ctx -10.5%; rejected.
- [x] Sync-isolated native greedy prefill (#155): TTFT -3.2%, code +0.9%, Synthwave -0.3%, geomean below threshold.
- [x] M=16 via wider draft tree (DMLX_DF2_TREE_NODES=15 smoke): MLX-fallback verify 48 ms/round, accept 28.6% (Synthwave) / 18.4% (greedy code) -> code 83.6 vs 153 tok/s. Acceptance does not scale with width on fresh code. DEAD (third strike).
- [x] CopyIndex take cap 7->15 decoupled from tree width (#156, reverted): pushes exact-repeat chains into MLX 16-row fallback; file_repeat 0.37x, Synthwave 0.68x, code 0.89x. Native 8-row chains beat MLX 16-row even at ~100% acceptance.
- [!] X-post regime (4,793 tok/s RTX 5090 file re-emit): dmlx 0c024f6 reaches ~190-200 tok/s on the file-repeat workload with E[t]=6.13/7, 73.2% acceptance, native verify 29.6 ms/round. Width-limited, not acceptance-limited. Harness guards it via `file_repeat_tok_s`/`file_repeat_speedup` + `abba_drift_pct` (A1/A2 same-binary noise floor).
- [x] Verify anatomy (DMLX_Q4_PROF @ M=8, 28.65 ms): MoE 14.05 ms (49%), gdn_qmm 3.56, full attn 3.42, HC 3.35, gdn_ssm 1.52, lm 1.42, router 1.24. All weight-bandwidth-inherent; no cheap lever. Native sg16 (single weight read, 16 rows) is the only real decode lever left; large kernel project.
- [x] Chunked native greedy prefill (#158, reverted; attempt 4895f95): chunk semantics VALIDATED (cross-chunk recall correct) via flush-before-commit ordering fix, but harness greedy determinism failed: native vs MLX prefill numerics diverge and cache layers (prefix_snap restore / live_tokens) route identical prompts through different numeric paths across reps. Any alternative prefill kernel path must be numerics-consistent with every cache-restore path. DEAD END for ~3-5% TTFT; do not retry without unified-numerics design.
- [ ] Remaining TTFT lever with clean numerics: fuse the HC chain (down+act+up+gate-mix, 193 ms of the 292 ms short-prefill forward) as UNIVERSAL MLX fast-metal kernels used by every prefill path (fresh/suffix/restore), keeping numerics path-consistent. This is what Splash's native prefill graph does.
- [!] HC 归因修正（bench_hc_prefill.zig，流式图求值，无逐段同步伪影）：生产 HC 真实成本 ≈33ms (S=48) / 61ms (S=260)，不是 193ms。HC 内部 89% 是两个 QMM（down 8192→288、up 256→8192），每个 ~200µs 属于 launch-bound（距离算力/带宽界 ~10×）；融合后的逐元素 kernel 只占 ~0.06ms。结论：整个 MLX prefill 各段均匀偏离带宽界 3-5×（MoE 亦同），单点融合只能拿到 10-20% TTFT；58ms 级别的 Splash 数字需要全图原生 prefill（大工程）。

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
