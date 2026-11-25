# MTP new-round opt-in verify fast path: feasibility spike design

Date: 2026-11-25
Status: approved for a scoped feasibility spike; production default unchanged

## Context

The selected-row / single-sync accept work (`docs/superpowers/specs/2026-11-24-mtp-accept-single-sync-design.md`)
is implemented and correct, but the 2026-11-24/25 ABBA gate failed: six scenes
(`artifacts/accept_selected_row_20261124/abba3/REPORT.md`, source `a74010c`,
binary `18974cab…`) show accept drops of only 12.8–22.2% vs the 30% gate
(18.70 / 19.25 / 24.20 / 18.85 / 19.40 / 22.75 ms for
off/on × short/2k/8k), plus a decode regression in think-off/2k.

The synchronization attribution
(`artifacts/accept_selected_row_20261124/verify_sync_diagnostic/REPORT.md`,
source `5bf9b50`) explains why: with lazy verify, ~16.6 ms of the new path's
18.6 ms accept charge is the pending shared verify/lm_head GPU graph executing
during the first accept readback; the isolated accept graph is only ~2.0 ms.
The two earlier prescreens confirm the same ceiling from the other side:
bf16 target rows moved verify+accept 97.20 → 92.55 ms (−4.8% total), and
reused draft support moved the whole round 109.00 → 104.30 ms (−4.3%).

Conclusion already recorded in the previous spec: further accept-graph work
cannot reach the 30% gate. The only remaining lever is making the verify graph
itself faster for the new round, because the accept timer necessarily charges
the tail of verify execution. This document defines a bounded spike for that.

## Goal and non-goals

Goal: find and, if it clears the bar, implement an opt-in verify execution
path used only by the new (GPU round) accept path, worth at least **3 ms of
real critical-path time** on the new accept measurement (not a relabeling of
time between the verify and accept fields).

Non-goals:

- No TensorFold-style rewrite (`../TensorFold` remains read-only reference;
  its `nemotron_round` lacks sampled p/q, top-k/top-p filtering, `(p-q)+`
  residual, and random-key semantics).
- No merge of `main` into this branch (note for reference only: `main@2f60cc5`
  routes the dflash2 draft block through tuned verify qmm — an existence
  proof, not an input we cherry-pick here).
- No change to the default/legacy sampled path; no adoption without the full
  gate passing.
- No new lm_head pruning (already falsified:
  `artifacts/accept_selected_row_20261124/lmhead_prune_report.md`).

## Measurement contract (unchanged from the previous gate)

- Same ReleaseFast binary for all arms; `temperature 0.8, top-k 50, top-p 1.0`,
  `--speculative-mtp 7`, thinking on/off × short/2k/8k, sequential AB/BA,
  client `artifacts/accept_h2h_20261124/accept_h2h.py`.
- Old arm = legacy GPU verdict + row sampling (`DMLX_NO_ACCEPT_ROUND_GPU=1`);
  new arm = `DMLX_ACCEPT_ROUND_GPU=1`. Verify fast path, when wired, rides the
  new arm only and is additionally opt-in via `DMLX_VERIFY_FAST=1`.
- Gate: every scene's accept median drops ≥30%; output lengths / finish
  reasons / cache / termination comparable; decode within the old-arm AB/BA
  spread (1.55 tok/s); `zig build test` clean; ReleaseFast build passes.
- Verify-field-only improvements that raise old and new equally do not widen
  the relative gate by themselves; the prescreen therefore compares new-arm
  accept before/after the change (old arm stays the fixed reference).

## Phase 0 — diagnostics (no production changes)

Existing instrumentation, run at fixed depth (`DMLX_MTP_FIXED_N=7`) to remove
acceptance variance, per context bucket (short/2k/8k):

1. `DMLX_VERIFY_PROF=1` — per-section GDN verify shares (front / recur /
   states / tail), printed per request by `gdnVerifyProfReport`
   (`src/models/qwen38_gdn.zig:145`, called from `src/engine/engine_loop.zig:3523`).
   Barriers inflate absolute ms (~37% at M=3 per `scripts/verify_prof_once.sh:4`);
   read shares, not absolutes.
2. `DMLX_VERIFY_NO_RECUR=1` / `DMLX_VERIFY_NO_SALL=1` — ablation pricing of the
   GDN recurrence and the s_all state traffic without barrier distortion
   (`src/models/qwen38_gdn.zig:184,198`). Output is garbage; diagnostic only.
3. `DMLX_MTP_DEBUG=1` — verify host build vs GPU eval split ("verify split:
   build=… eval=…", `src/models/qwen38.zig:3671-3677`).
4. `DMLX_VERIFY_QMM_TALLY=1` via `scripts/verify_qmm_tally.sh` — which
   projection shapes actually reach the verify-shape kernels and which fall
   through to stock (`src/models/verify_qmm.zig`).

All raw logs go to `artifacts/verify_fastpath_20261125/` with provenance
(source sha, binary sha256, version, timestamps).

## Go / no-go

GO only if Phase 0 attributes ≥3 ms/round of new-arm critical-path time to a
mechanism we can change scoped to the new round (i.e. old-arm numbers are
either untouched or the new-arm relative gain still clears the gate).
Otherwise STOP, keep default legacy, and record the negative result.
This is deliberately stricter than "verify got faster": shared wins shrink the
denominator for both arms.

## Phase 1 — scoped fast path (only on GO)

### Flag contract

- `DMLX_VERIFY_FAST=1` enables the experimental verify graph for new rounds;
  `DMLX_NO_VERIFY_FAST=1` forces legacy and wins when both are set. Default
  off. Mirrors the existing accept flags (`DMLX_ACCEPT_ROUND_GPU` /
  `DMLX_NO_ACCEPT_ROUND_GPU`) and their test conventions.
- Scoped, not ambient: `src/engine/engine_loop.zig` sets the flag immediately
  before `mtp.verify` (chain-round call at `src/engine/engine_loop.zig:3001`)
  when the round path is the new one, and clears it with `defer` after the
  call returns. `forwardVerifyImpl` (`src/models/qwen38.zig:3505`) reads it
  only while constructing that round's graph. Tree verify, prefill, decode,
  and the legacy round never see it set.

### Candidate mechanisms, ranked by evidence already in hand

1. **Grouped verify qmm.** `maybeGroupQmm`
   (`src/models/verify_qmm.zig:1139`) already exists, is auto-gated at M≥6
   (the depth controller parks at M=7–8 on thinking content), and is
   forceable today via `DMLX_VERIFY_GROUP_SG8=1` — so candidate 1 needs no new
   kernel, only a prescreen with the force flag and, if positive, wiring under
   the scoped flag. Geometry scan
   (`artifacts/accept_selected_row_20261124/verify_qmm_geometry.log`) says
   CT=2/NSG=8 at M=8 is the best known shape (75.569 ms weighted routed qmm).
   The tally from Phase 0 names which call sites still miss it.
2. **GDN verify recurrence / states.** `prefillVerify`
   (`src/models/qwen38_gdn.zig:4310`) retains (N+1) × ~150 MB × 48 layers of
   per-step state; the NO_RECUR/NO_SALL ablations price exactly this traffic.
   Implement only if the ablation shows ≥3 ms, and only as a graph-construction
   change behind the scoped flag.
3. **Attention-layer verify fusion at M=N+1.** `src/models/qwen38_attn.zig`;
   only if 1 and 2 together under-shoot and the section shares show attention
   is the residual cost.
4. Anything that merely moves the existing barrier earlier (partial flush that
   total wall/decode does not improve) is rejected by definition.

### Correctness

The verify fast path must preserve the filtered target distribution semantics
that the round path consumes (bf16 rows, top-k before temperature scaling,
top-p, `(p-q)+` residual, random keys). Correctness is judged against the
independent CPU/distribution oracles already in the test suite
(`src/engine/accept_gpu.zig` tests), not byte-identical logits: kernel changes
legitimately change near-tie outputs, so oracles assert distribution-level
equivalence within tolerance.

### Stop conditions

- Prescreen (single-variable, new-arm-only, short context) < 3 ms → stop.
- Decode regression beyond the old-arm AB/BA spread → stop.
- Six-scene ABBA not all ≥30% → no default-path change; the branch keeps the
  fast path opt-in and the negative result is documented.

## Risks

- n=4 per cell per arm is weak statistically; mitigated by sequential AB/BA
  and median-of-rounds, but conclusions stay "gate evidence", not science.
- Verify is lazy: any flag read at graph-build time must never leak into the
  default graph; the scoped set/reset plus flag tests cover this.
- Main-line drift (e.g. `2f60cc5`) may already contain a better routing; the
  spike measures on this branch and records the delta, it does not rebase.
