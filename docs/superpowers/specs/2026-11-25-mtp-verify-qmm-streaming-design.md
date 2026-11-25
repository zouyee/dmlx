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

## Phase-1 verdict (same day): STOP — ceiling confirmed structural

Implemented the smem-tiled sg8 variant (`buildSg8TiledSource`,
`DMLX_VERIFY_QMM_SG8_TILED=1`, commit with this doc): weights staged through
threadgroup memory with 128B-contiguous per-row reads (GPC=4 groups, 8
lanes/row, one uint4 per lane), identical fragment math and accumulation
order (rel diff 1.8e-3 vs stock, same class as plain). Also prototyped
coalesced scales+biases staging (float2 per lane) — it produced wrong
numerics (rel diff ~1.5e0, an unresolved smem/barrier miscompilation under
time pressure) and was removed; consume-side scales stay on the device path.

Cold-cycle (DMLX_QMM_CYCLE=24, production-realistic) M=8 GB/s:

| variant | range | vs plain |
| --- | --- | --- |
| plain sg8 | 172–185 | — |
| tiled (weights smem, 128B/row) | 139–164 | −13–18% |
| tiled + scale staging (numeric bug, perf only) | 132–152 | worse |

Five kernel/access structures — plain sg8 (4B strided), the 2026-11-06 mma
morphology (16B + fused scales, 157–182), tiled 128B rows, tiled+staged
scales, and the dense bf16 reference (113–191) — all converge at or below
~185 GB/s against a 262 GB/s pure-sequential ceiling. The ~175 GB/s plateau
is the machine's practical rate for this workload's access pattern; the gap
to 262 is not recoverable by kernel structure (weights+scales+outputs mixed
streaming at M≤8). The design's stop rule triggered ("cannot beat ~190 in
the micro bench, stop").

**The goal's premise (qmm bandwidth → 220+ GB/s → decode +10%) is falsified.
verify GPU exec ~85 ms/round is the DRAM-floor cost of streaming ~14 GB of
4-bit weights per round at ~175 GB/s.** Decode gains of that size require
reading fewer bytes per round (smaller verified batch / fewer rounds), not
reading them faster.

Kept: the tiled variant behind `DMLX_VERIFY_QMM_SG8_TILED=1` (default off,
documented negative experiment, same precedent as the mma morphology), the
`bench-verify-dense` cold-cycle bench, and the `bench-stream` DRAM probe.
