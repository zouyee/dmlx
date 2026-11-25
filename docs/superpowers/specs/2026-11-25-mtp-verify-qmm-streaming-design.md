# MTP verify GPU-exec spike: qmm cold-streaming headroom

Date: 2026-11-25 (second spike of the day; supersedes the host-build reading)
Status: Phase 0 complete; Phase 1 kernel-MLP engineering is the entry ticket

## Context correction

The first 2026-11-25 spike concluded "verify is host-build-bound (~70 ms GDN
graph construction)". That was wrong: the per-layer asyncEval submissions
make the build timer absorb GPU backpressure. With `DMLX_VERIFY_LAYER_SUBMIT=0`
(re-verified, `ablation_nosubmit_server.log`): verify field 67–73 → 3.6–6.5
ms, accept field 18.7 → ~91 ms. The verify forward is **GPU-bound at
~85–95 ms/round**; true host graph build is ~2–7 ms.

## Phase-0 findings (all clean-machine, binary `83f70012…` era)

1. Production qmm routing is healthy: `bench-verify-sg8` at M=8 matches the
   2026-11-19 geometry scan (gdn_qkv 0.161 ms @ 172 GB/s, etc.). Weighted
   per-round qmm total ≈ 76.6 ms ≈ the measured verify exec — **qmm is
   ~90% of verify GPU time**.
2. Fusion program is complete in the verify path: GDN in-projections grouped
   (F1, qwen38_gdn.zig:3722), MLP gate+up+silu+mul fused (F2, maybeSwiglu,
   qwen38.zig:885), attention q/kv grouped (qwen38_attn.zig:1960/2136).
   `mlpBranch` (qwen38.zig:441) is the oracle-harness path, not serving.
3. Dense bf16 reference at M=8 is only 113–191 GB/s (stock MLX gemm is poor
   at tiny M) — the 4-bit sg8 kernels already beat dense on effective bytes.
4. **Cold-cycle bench** (`bench-verify-dense`, DMLX_QMM_CYCLE=24): with 24
   rotating weight copies (L2 fully defeated), the sg8 kernels sustain
   **117–191 GB/s (avg ~170)** — statistically identical to in-situ ~176.
   The hot-loop 355 GB/s figure was an L2 artifact. Conclusion: **in-situ
   qmm is at the kernel's cold-streaming capability; there is no
   cache-residency or launch-boundary gap to reclaim.**
5. M4 Pro DRAM peak ≈ 273 GB/s; practical streaming ceiling ~85% ≈ 230.
   Current ~170 → addressable headroom ~25–30% on ~76 ms qmm ≈ **15–20
   ms/round ≈ decode +12–18%** (round ~100 ms, acceptance ~40%).

## Phase-1 goal

Raise the sg8 4-bit qmm kernel's cold streaming rate from ~170 GB/s toward
~220+ GB/s at M∈[4..8], without changing numerics (bit-exact or
distribution-oracle-verified), opt-in first (`DMLX_VERIFY_QMM_*` env
precedent), default flip only after the full six-scene ABBA gate.

## Candidate mechanisms (ranked)

1. **Memory-level parallelism in the sg8 kernel**: deeper K-tile unroll,
   more in-flight loads per thread, double-buffered weight tiles. The kernel
   is DRAM-latency-limited at M=8 (few columns → few threadgroups → limited
   outstanding loads). Increasing per-thread streaming depth is the classic
   fix. Kernel source: `getSg8Kernel` / `getSg8Group` in
   `src/models/verify_qmm.zig` (+ Metal source location TBD in
   `src/metal_infer/`).
2. **Split-K geometry for M≤8**: more threadgroups over the K axis (partial
   sums + reduction) to raise occupancy; the 2026-11-19 scan covered
   CT∈[1..4]×NSG∈{4,8} but not K-split depth.
3. Rejected: fusion grouping (done, F1/F2), cache reuse (none exists per
   round), dense fallback (slower), lm_head work (~1.3 ms).

## Measurement protocol

- Micro: `zig build run-bench-verify-sg8` and `run-bench-verify-dense`
  (cold-cycle default) per kernel iteration; gate: cold-cycle avg ≥ 200 GB/s
  on the three biggest shapes (gdn_qkv, mlp_gate, mlp_up) at M=8.
- Correctness: rel-diff ≤ ~4e-3 vs stock per shape (existing bench prints
  it), plus `zig build test`.
- Macro: six-scene sequential ABBA (accept_h2h.py, N=7 fixed), gate:
  decode median +10% per scene, finish/token counts comparable, no memory
  regression. Artifact dir: `artifacts/verify_qmm_stream_20261125/`.

## Risks

- The 170 GB/s may already be the machine's practical ceiling for this
  access pattern (4-bit packed + strided scale reads); if Phase-1 candidate
  1+2 cannot beat ~190 in the micro bench, stop (the goal's 10% gate is
  then likely unreachable and the negative result is documented).
- Kernel changes alter near-tie numerics within rel-diff tolerance — the
  distribution oracles in the test suite are the correctness gate.
