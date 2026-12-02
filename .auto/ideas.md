# Optimization Ideas Backlog — Qwen3.8-27B-4bit + DFlash2

Prioritized by expected `decode_tok_s` impact, engineering clarity, and competitor evidence from Splash, TensorFold, mlx-serve, and oMLX.

## Tier 1: High-impact, high-confidence DFlash2 structural wins

1. **Compact active ring slice & zero-copy block KV in `DFlash2Context` (`src/models/qwen38_dflash2.zig`)**
   - Currently `attentionForwardRing` concatenates ALL `capacity=2055` slots of `ring.keys[l]` & `ring.values[l]` (`42 MB` per draft step!) with `pkr`/`pvt` on EVERY round — even when `ring.fed < 100`!
   - Fix A (short/medium ctx): when `ring.fed <= ring.ring_slots`, slice only `[0..ring.fed]` (contiguous, no mask needed at all! `mask = null`!).
   - Fix B (wrapped ring, `ring.fed > ring.ring_slots`): `ring.capacity` ALREADY has `ring_slots + block_size` (8 spare slots!). Write `pkr`/`pvt` into the 8 unused slots or avoid full-ring concat via `sliceUpdate`/contiguous view.
   - Expected win: eliminates ~42 MB/round copy + cuts short-ctx draft SDPA by 10x–40x.

2. **Eliminate per-round `rows_shadow` 21 MB copy in `DFlash2Context.feedRings` (`src/models/qwen38_dflash2.zig`)**
   - `feedRings(..., update_shadow=true)` concatenates `rows_shadow` (`[1, 2047, 5120]` = 21 MB) on EVERY decode commit, even though `rowsShadow()` is only ever read after prefill (`updateDflash2Cache`)!
   - Fix: pass `update_shadow = false` on decode commits (`observeDecode` vs `observePrefill`), or keep a lightweight chunk ring and materialize only when `rowsShadow()` is called.
   - Expected win: eliminates 21 MB/round allocation+copy on `commit_ms` / `draft_ms`.

3. **Custom Metal kernel for `groupedDynamicConvolve` (`dflash_dyn_conv`, 20 calls/draft → 20 single-dispatch kernels)**
   - Currently each call builds ~25 MLX ops (`zeros`, `slice`, `concat`, `reshape`, `add`, `mul`, `add`) × 20 calls/draft = ~500 MLX graph ops!
   - Replace with `mlx_fast_metal_kernel` (like `mlx-serve/src/kernels/spec/dflash_dyn_conv.metal` and `omlx/speculative/dflash/kernels.py`), preserving exact bf16 rounding. Even fuse `convFinish + residual add` into one kernel!
   - Expected win: huge reduction in draft graph construction + kernel launch overhead (~2–5 ms/round).

4. **Custom Metal Top-16 + Fused Chained Codebook Selector (`selectGreedyGpu` AND sampled `dflash2Draft`!)**
   - Currently `selectGreedyGpu` calls `argsortAxis` over the ENTIRE `7 × 248,320` vocab (1.74M elements!) just to get top-16, then builds 7 × 15 = 105 tiny MLX ops!
   - Even worse: sampled `dflash2ComputeBlockLogits` SKIPS the DFlash2 bigram codebook selector entirely AND materializes + copies 7 × 1 MB f32 rows to CPU for 7× full-vocab host sampling!
   - Fix A (Greedy): fused `dflash_top16` Metal kernel (sharded or 256-thread SIMD per row) + single-threadgroup `dflash_select_chain` Metal kernel (reads `[P, 16]` candidates/unary + `[P, 256]` `hp` + `pcb` + `scb` + `anchor`, outputs `[P]` tokens in ONE dispatch!).
   - Fix B (Sampled `temp > 0`): use the EXACT SAME `dflash_top16` + fused `dflash_select_chain_sampled` Metal kernel (like `oMLX` `kernels.py`!) to run codebook-conditioned top-16 sampling on GPU, emitting `[P]` sampled tokens + sparse 16-entry proposal `q` distribution! Boosts BOTH sampled `E[t]` AND cuts `draft_ms` + `accept_ms` dramatically!

5. **Enable & tune Copy-Chain Band model (`DMLX_MTP_COPIES=1` + `DMLX_MTP_COPIES_BANDS=1`) and `DMLX_ACCEPT_ROUND_GPU=1` by default**
   - Both already exist in `engine_loop.zig` and `accept_gpu.zig`, gated behind opt-in env vars!
   - `copy_bands_20261125` already proved `+15.7%` to `+29.0%` on 2k/8k; `DMLX_ACCEPT_ROUND_GPU=1` already proved `-18.9%` `accept_ms` (`-4.3%` round time) with exactness verified.
   - Verify no regression on short novel prompts (adaptive trust/cooldown handles misses) and enable by default once validated.

6. **Enable & optimize DFlash2 Tree Speculation (Greedy AND Sampled, like Splash!)**
   - `dmlx` ALREADY has `DMLX_DF2_TREE=1` (greedy) with `TreeCapSelector` (adaptive tree size)!
   - Why Splash beats chain-only engines by 30–60%: verify batch `M=8` vs `M=16` on M4 Pro 4-bit qmm has nearly flat weight-load cost (~76 ms for 8 rows vs ~82–88 ms for 16 rows), while a 15-node tree captures top-2/top-4 branches and boosts `E[t]` from ~3.5 to ~5.0+!
   - Steps:
     a) Benchmark & tune `DMLX_DF2_TREE` (with fused Metal top-16 + edge scoring so tree draft overhead drops from ~20 ms to <10 ms!).
     b) Add `tree_copies` (hang n-gram copy chain onto the tree!) so we get BOTH tree branching AND copy-chain speedups!
     c) Extend tree speculation to sampled (`temp > 0`) using exact speculative tree rejection sampling (SpecInfer / Splash calibrated tree)!

## Tier 2: Draft forward & lm_head bandwidth reductions

7. **Splash-style Vocabulary Subset Head (`DraftVocabulary`) for draft `lm_head`**
   - Draft `lm_head` projects `[7, 5120] × [248320, 5120]` (~640 MB in 4-bit = ~3.6 ms/round!).
   - When the anchor and recent N tokens all lie in the common ASCII/Latin/code subset (e.g. `[0..131072]` + special tokens `[248000..248320]`), project ONLY those rows (~53% of vocab → saves ~1.7 ms/round with ZERO target output change!).
   - Must fall back transparently to full vocab whenever any recent token (e.g., CJK) is outside the subset.

8. **Fused QKV (`qkv_proj`) and Fused Gate+Up (`gate_up_proj`) + Pre-cast bf16 norms in `DFlash2`**
   - Pre-cast all 27 norm weights to bf16 once at load time (eliminates 32 `astype` ops/round).
   - Fuse `q_proj`+`k_proj`+`v_proj` (and `k_proj`+`v_proj` for `feedRings`) and `gate_proj`+`up_proj` at load time (quantized weight/scales/biases concatenated along axis 0) → cuts matmul launches nearly in half for `M=8` shapes!

9. **Predraft / Async Overlap (`DMLX_DF2_PREDRAFT=1` + Partial-Acceptance / Observe Overlap)**
   - Currently `observe(rows)` runs synchronously at commit, and `DMLX_DF2_PREDRAFT=1` is off by default and only fires on greedy 100%-accept rounds.
   - Even without full predraft: `projectContext` + `feedRings` for the verify rows can overlap asynchronously, or predraft can be tuned/enabled when acceptance rate is high!

10. **Verify-side & Prefill TTFT wins (`qwen38.zig`, `qwen38_gdn.zig`, `qwen38_attn.zig`)**
    - Check if `lm_head` during verify runs on all rows or only needed rows (already full verify batch needed for accept), check verify GDN Metal kernel overhead, check `accept_gpu.zig` lazy tail (`~16.6 ms` of `accept_ms` is verify GPU tail overlapping into accept timing), and check prefill chunk size / tap overhead on 8k TTFT.
