# Client-throughput P3 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Test whether bounded MAP-Elites search improves one real DF2 draft-qmm shape beyond the existing tuned CT=2/NSG=8 configuration and a plain grid baseline.

**Architecture:** Add a targeted, numerically checked M=8 gdn_qkv microbench that reads the existing geometry environment variables. A Python standard-library driver evaluates the eight safe CT/NSG candidates, compares grid and one-cell MAP-Elites archives, and performs interleaved final A/B measurements.

**Tech Stack:** Zig 0.16, MLX/Metal, Python 3 standard library, JSONL artifacts.

---

### Task 1: Targeted draft-qmm bench

**Files:**
- Create: `src/bench_draft_qmm.zig`
- Modify: `build.zig` beside `run-bench-verify-sg8`

- [ ] Reuse the existing quantized random-weight and `verify_qmm.maybeQmm` path for shape M=8, K=5120, N=10240, group_size=64, bits=4. Read `DMLX_VERIFY_QMM_SG8_CT` and `_NSG` through production code. Warm first, measure five batches of 50 calls, and print JSON containing `ct`, `nsg`, `median_ms`, `rel_diff`, and `shape`.

- [ ] Add `run-bench-draft-qmm` using the same mlx-z module and run-artifact pattern as `run-bench-verify-sg8`.

- [ ] Run:

```bash
zig build run-bench-draft-qmm -Doptimize=ReleaseFast
```

Expected: one JSON row with `ct=2`, `nsg=8`, positive `median_ms`, and `rel_diff < 0.01`.

### Task 2: Bounded search driver

**Files:**
- Create: `scripts/map_elites_qmm.py`
- Create: `artifacts/p3_map_elites_qmm_20261120/search.jsonl`

- [ ] Test archive replacement and legal mutations with a temporary standard-library unittest before implementation. The candidate space is exactly CT 1..4 and NSG 4/8. Invalid numerics are rejected before archive insertion.

- [ ] Implement `evaluate(ct, nsg)` by spawning `zig build run-bench-draft-qmm -Doptimize=ReleaseFast` with only the two geometry overrides and parsing its final JSON row. Record every evaluation.

- [ ] Evaluate all eight configurations as the grid baseline. Run at most 200 MAP-Elites evaluations; seed the archive with the current elite, randomly mutate one genome field, and retain only improved valid candidates for the shape cell. Include the grid best and MAP best in the final archive.

- [ ] Interleave seven final measurements of grid-best, MAP-best, and current CT=2/NSG=8. Require MAP best to beat current by at least 3% on the median of final medians and to be no worse than grid best. Otherwise stop without changing production defaults.

### Task 3: Production decision and verification

**Files:**
- Modify only if the gate passes: `src/models/verify_qmm.zig` geometry defaults
- Create: `artifacts/p3_map_elites_qmm_20261120/REPORT.md`

- [ ] If the gate passes, change only the implicated default, run `zig build -Doptimize=ReleaseFast && zig build test`, and perform the P0 short/mid client A/B. If it fails, leave production routing unchanged.

- [ ] Report grid best, MAP best, current baseline, numerical diffs, final medians, evaluation count, and whether MAP-Elites justified itself over exhaustive search. Note explicitly that one shape/one cell does not demonstrate multi-shape QD benefits.
