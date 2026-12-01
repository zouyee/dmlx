# Client-throughput P2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Determine whether local accept+commit fusion has measurable headroom, implement it only if the evidence supports the 5% client gate.

**Architecture:** Add env-gated timing around acceptance verdict and next-token/hidden selection without changing emitted tokens. Measure greedy and sampled requests; commit is already separately timed. Fuse only operations proven to cost time, preserving the existing path as fallback.

**Tech Stack:** Zig 0.16, MLX stock operations, Python standard-library A/B client.

---

### Task 1: Split accept timing

**Files:**
- Modify: `src/engine/engine_loop.zig:2477-2501,3254-3282,3450-3462`

- [ ] Add `prof_accept_verdict_ns` and `prof_accept_next_ns` accumulators. Lap the first immediately before next-token selection and the second after verify-hidden retrieval. Keep the existing total `prof_accept_ns` as their sum on the chain path, leaving the tree path unchanged.

- [ ] Under `DMLX_ACCEPT_PROF=1`, print per-round averages for verdict, next-token/hidden, total accept, and commit. Do not log token content.

- [ ] Run `zig build -Doptimize=ReleaseFast && zig build test`. Expected: exit 0 and existing tests pass.

### Task 2: Measure fusion headroom

**Files:**
- Create: `artifacts/p2_accept_fusion_20261120/greedy_server.log`
- Create: `artifacts/p2_accept_fusion_20261120/sampled_server.log`
- Create: `artifacts/p2_accept_fusion_20261120/clients.jsonl`

- [ ] Start one dmlx server with copies OFF and `DMLX_ACCEPT_PROF=1`; run two short and two 2K greedy requests using `scripts/client_ab_bench.py` request functions. Restart in the same configuration for sampled requests. Never overlap servers.

- [ ] Extract verdict/next/accept/commit averages. Expected decision rule: if commit and next-token work are below 5% of total round time and verdict is dominated by verify synchronization, do not implement fusion; record the negative gate. Otherwise prototype the smallest operation fusion behind an env flag.

### Task 3: Prototype only after a positive headroom gate

**Files:**
- Modify only the concrete accept functions implicated by Task 2; retain the old implementation and an OFF switch.

- [ ] Add a failing numerical/verdict comparison against the existing path before changing behavior, then implement the single measured fusion.

- [ ] Run the standard build/tests and P0 short/mid/long OFF/ON A/B. Require at least 5% stable short and mid client improvement and no long/correctness regression. Otherwise remove the experimental fusion and retain only the profiling evidence.

### Task 4: Report

**Files:**
- Create: `artifacts/p2_accept_fusion_20261120/REPORT.md`

- [ ] Record timing decomposition, prototype decision, correctness evidence, client deltas, and the stop/continue result. Do not claim a performance gain from dispatch-count reduction alone.
