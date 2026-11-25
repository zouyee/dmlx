# MTP opt-in verify fast path (feasibility spike) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Attribute the ≥16.6 ms shared verify/lm_head tail that the new accept path charges, and — only if Phase 0 shows ≥3 ms of scoped, real-path headroom — implement an opt-in verify fast path for the new round behind `DMLX_VERIFY_FAST=1`.

**Architecture:** Phase 0 is measurement-only using existing instrumentation (`DMLX_VERIFY_PROF`, `DMLX_VERIFY_NO_RECUR`, `DMLX_VERIFY_NO_SALL`, `DMLX_MTP_DEBUG`, `DMLX_VERIFY_QMM_TALLY`) at fixed depth across short/2k/8k. Phase 1 (gated by a recorded go/no-go) adds a scoped flag around the chain-round `mtp.verify` call and wires the winning candidate(s) under it; default and legacy paths are untouched.

**Tech Stack:** Zig 0.16, mlx-zig/MLX Metal ops, Zig unit tests, OpenAI-compatible serving scripts, bash A/B harnesses.

Design: `docs/superpowers/specs/2026-11-25-mtp-optin-verify-fast-path-design.md`
Prior gate evidence: `artifacts/accept_selected_row_20261124/abba3/REPORT.md`, `artifacts/accept_selected_row_20261124/verify_sync_diagnostic/REPORT.md`

---

## Phase 0 — diagnostics

### Task 1: Reproduce the clean baseline and record provenance

**Files:**
- Create: `artifacts/verify_fastpath_20261125/provenance.txt`

- [ ] **Step 1: Run the clean test suite**

```bash
cd /Users/zouyee/work/code/dmlx/.worktrees/mtp-accept-single-sync
env -u MLX_METAL_FAST_SYNCH MLX_C_PREFIX=/opt/homebrew zig build test
```

Expected: all tests pass, 0 failed (baseline at spike start: 574 passed,
6 skipped). Do NOT run `make test` — it enables MLX_METAL_FAST_SYNCH which
has pre-existing unrelated Qwen38 GDN/RMSNorm numeric failures.

- [ ] **Step 2: Build ReleaseFast and record identity**

```bash
MLX_C_PREFIX=/opt/homebrew zig build -Doptimize=ReleaseFast
shasum -a 256 zig-out/bin/dmlx
zig-out/bin/dmlx version
```

- [ ] **Step 3: Write provenance**

```bash
mkdir -p artifacts/verify_fastpath_20261125
{
  printf 'source_sha=%s\n' "$(git rev-parse HEAD)"
  printf 'binary_sha256=%s\n' "$(shasum -a 256 zig-out/bin/dmlx | cut -d' ' -f1)"
  printf 'binary_version=%s\n' "$(zig-out/bin/dmlx version 2>&1)"
  printf 'started='; date '+%Y-%m-%dT%H:%M:%S%z'
} > artifacts/verify_fastpath_20261125/provenance.txt
cat artifacts/verify_fastpath_20261125/provenance.txt
```

Expected: four lines; `source_sha` equals the current branch HEAD.

### Task 2: GDN verify section shares across the six cells (new arm)

**Files:**
- Create: `artifacts/verify_fastpath_20261125/gdn_sections_new_server.log`
- Create: `artifacts/verify_fastpath_20261125/gdn_sections_new_client.log`

- [ ] **Step 1: Start the profiling server (new arm, fixed depth N=7)**

```bash
cd /Users/zouyee/work/code/dmlx/.worktrees/mtp-accept-single-sync
env -u MLX_METAL_FAST_SYNCH -u DMLX_VERIFY_SYNC -u DMLX_MTP_DEBUG \
  DMLX_QWEN38_DFLASH2_DIR=/Users/zouyee/.cache/huggingface/hub/models--z-lab--Qwen3.8-27B-DFlash2/snapshots/50307d4c4cde6860d4eee73e2547cd786fe8e8a4 \
  DMLX_VERIFY_PROF=1 DMLX_MTP_FIXED_N=7 DMLX_ACCEPT_ROUND_GPU=1 \
  zig-out/bin/dmlx serve --model /Users/zouyee/.cache/dmlx/models/Qwen3.8-27B-4bit \
  --speculative-mtp 7 --system-mem-guard 0 --temperature 0.8 --top-k 50 --top-p 1.0 \
  --port 8520 > artifacts/verify_fastpath_20261125/gdn_sections_new_server.log 2>&1 &
```

Wait for health (`curl -fsS http://127.0.0.1:8520/health`, up to ~4 min).

- [ ] **Step 2: Run the six-cell client**

```bash
python3 artifacts/accept_h2h_20261124/accept_h2h.py 8520 prof_new \
  > artifacts/verify_fastpath_20261125/gdn_sections_new_client.log 2>&1
```

Expected: all driver requests finish with finish=length and 0 errors (the
driver prints per-cell summaries; client log mirrors abba3's client logs).

- [ ] **Step 3: Stop the server and extract section shares**

```bash
pkill -f "dmlx serve"; sleep 2
grep -c "GDN VERIFY sections" artifacts/verify_fastpath_20261125/gdn_sections_new_server.log
grep -A5 "GDN VERIFY sections" artifacts/verify_fastpath_20261125/gdn_sections_new_server.log | head -40
```

Expected: one report per request (barrier-inflated absolutes; record the
front/recur/states/tail SHARES per cell, not the ms).

### Task 3: Ablations and build/eval split (new arm, short cell sufficient)

**Files:**
- Create: `artifacts/verify_fastpath_20261125/ablation_{norecur,nosall,mtpdebug}_server.log`
- Create: `artifacts/verify_fastpath_20261125/ablation_{norecur,nosall,mtpdebug}_client.log`

- [ ] **Step 1: Price the GDN recurrence (garbage output, diagnostic only)**

Same server command as Task 2 Step 1 with `DMLX_VERIFY_NO_RECUR=1` added and
`DMLX_VERIFY_PROF=1` removed, port 8521, log `ablation_norecur_server.log`;
client as Task 2 Step 2 with label `norecur` and the client log renamed
accordingly. Then extract client decode and server round timing:

```bash
grep -E "decode|tok/s" artifacts/verify_fastpath_20261125/ablation_norecur_client.log | head
```

- [ ] **Step 2: Price the s_all state path**

Repeat Step 1 with `DMLX_VERIFY_NO_SALL=1` instead of `DMLX_VERIFY_NO_RECUR=1`,
port 8522, logs `ablation_nosall_*`.

- [ ] **Step 3: Host build vs GPU eval split**

Repeat with `DMLX_MTP_DEBUG=1` instead (keep `DMLX_VERIFY_SYNC` unset so the
split stays lazy), port 8523, logs `ablation_mtpdebug_*`; then:

```bash
grep "verify split:" artifacts/verify_fastpath_20261125/ablation_mtpdebug_server.log | head -20
```

Expected: per-request `verify split: build=Xms eval=Yms` lines; record medians
per cell.

### Task 4: Verify qmm routing tally

**Files:**
- Create: `artifacts/verify_fastpath_20261125/qmm_tally.log`

- [ ] **Step 1: Run the tally at N=7**

```bash
cd /Users/zouyee/work/code/dmlx/.worktrees/mtp-accept-single-sync
MODEL=/Users/zouyee/.cache/dmlx/models/Qwen3.8-27B-4bit N=7 \
  EXTRA_ENV="DMLX_QWEN38_DFLASH2_DIR=/Users/zouyee/.cache/huggingface/hub/models--z-lab--Qwen3.8-27B-DFlash2/snapshots/50307d4c4cde6860d4eee73e2547cd786fe8e8a4" \
  bash scripts/verify_qmm_tally.sh | tee artifacts/verify_fastpath_20261125/qmm_tally.log
```

Expected: a `verify_qmm routing tally` table naming projection shapes and
which rows are flagged `<- MISS` (M≥4 shapes still on stock kernels).

### Task 5: Go / no-go decision record

**Files:**
- Create: `artifacts/verify_fastpath_20261125/DECISION.md`

- [ ] **Step 1: Write the decision**

Summarize: per-cell GDN section shares (Task 2), ablation deltas vs the
Task-2 baseline run at matched cells (Task 3), build/eval medians (Task 3),
missed qmm shapes (Task 4). Then decide GO/NO-GO per the design doc: GO only
if ≥3 ms/round of new-arm critical-path time is attributable to a mechanism
changeable scoped to the new round. List the ranked candidate(s) with the
expected ms. This file is the Phase 1 entry ticket.

- [ ] **Step 2: Commit Phase 0 evidence**

```bash
git add artifacts/verify_fastpath_20261125 docs/superpowers/specs/2026-11-25-mtp-optin-verify-fast-path-design.md
git commit -m "bench(mtp): verify fast-path spike phase-0 attribution"
```

## Phase 1 — scoped fast path (execute only on GO)

### Task 6: Scoped verify-fast flag with precedence tests

**Files:**
- Modify: `src/models/qwen38.zig` (module-level scoped flag + env getter)
- Modify: `src/engine/engine_loop.zig:3001` (set/reset around `mtp.verify`)
- Test: `src/models/qwen38.zig` (test block near `forwardVerifyImpl` tests)

- [ ] **Step 1: Write failing flag tests**

```zig
test "verify fast path flag defaults off and respects precedence" {
    try std.testing.expect(!qwen38_mod.verifyFastPathActive());
    // DMLX_NO_VERIFY_FAST wins when both are set.
}
```

(replace `qwen38_mod` with the actual import alias used in the test file;
follow the surrounding test style. Set env via `std.posix.setenv` pattern
already used for other DMLX_* flag tests in this file, with cleanup.)

- [ ] **Step 2: Run to verify failure**

```bash
env -u MLX_METAL_FAST_SYNCH MLX_C_PREFIX=/opt/homebrew zig build test -- src.models.qwen38
```

Expected: compile error (function missing) — the failing test.

- [ ] **Step 3: Implement the flag**

In `src/models/qwen38.zig`:

```zig
var verify_fast_path_scoped: bool = false;

pub fn setVerifyFastPathScoped(v: bool) void {
    verify_fast_path_scoped = v;
}

pub fn verifyFastPathActive() bool {
    if (std.c.getenv("DMLX_NO_VERIFY_FAST") != null) return false;
    return verify_fast_path_scoped and std.c.getenv("DMLX_VERIFY_FAST") != null;
}
```

In `src/engine/engine_loop.zig`, wrap the chain-round verify call
(`const vh = mtp.verify(...)` at line 3001):

```zig
const verify_fast = qwen38_mod.verifyFastPathActive();
if (verify_fast) qwen38_mod.setVerifyFastPathScoped(true);
defer if (verify_fast) qwen38_mod.setVerifyFastPathScoped(false);
const vh = mtp.verify(self.model.ptr, vids.items) catch |err| { ... };
```

(Import the module with the alias already used in engine_loop.zig; the exact
setter call sites must bracket ONLY the chain-round `mtp.verify`, not
`mtp.verifyTree` at line 2680.)

- [ ] **Step 4: Run tests**

```bash
env -u MLX_METAL_FAST_SYNCH MLX_C_PREFIX=/opt/homebrew zig build test
```

Expected: pass, 0 failed.

- [ ] **Step 5: Commit**

```bash
git add src/models/qwen38.zig src/engine/engine_loop.zig
git commit -m "feat(mtp): scoped DMLX_VERIFY_FAST flag for new-round verify"
```

### Task 7: Candidate 1 — grouped verify qmm prescreen (no code change)

**Files:**
- Create: `artifacts/verify_fastpath_20261125/prescreen_groupqmm/` (copy
  `artifacts/accept_selected_row_20261124/draft_support_prescreen/run.sh`,
  update `EXPECTED_SHA`/`EXPECTED_VERSION` from Task 1 provenance and the
  arm envs below)

- [ ] **Step 1: New-arm AB/BA with the force flag**

New arms add `DMLX_VERIFY_FAST=1 DMLX_VERIFY_GROUP_SG8=1` to the server env;
old/reference arms keep `DMLX_NO_ACCEPT_ROUND_GPU=1`. Ports 8530–8533, labels
`new_ab1/old_ab2/old_ba1/new_ba2`. Run the prescreen driver
(`verify_sync_diagnostic/driver.py`, short sampled requests) as in
`draft_support_prescreen/run.sh`.

- [ ] **Step 2: Analyze**

```bash
python3 artifacts/verify_fastpath_20261125/prescreen_groupqmm/analyze.py
```

Expected: new-arm accept delta with grouped qmm. GO to wiring only if
≥3 ms on the new-arm accept median and decode unchanged.

### Task 8: Wire the winning candidate(s) under the scoped flag

**Files:**
- Modify: the candidate's decision point (`src/models/verify_qmm.zig:1139`
  gating for candidate 1; `src/models/qwen38_gdn.zig` `prefillVerify` for
  candidate 2) — consult `DECISION.md` for which candidate(s) earned wiring.

- [ ] **Step 1: Route the decision through `verifyFastPathActive()`**

For candidate 1: in the verify qmm call path used by `forwardVerifyImpl`,
when `verifyFastPathActive()` is true, apply the same eligibility the
`DMLX_VERIFY_GROUP_SG8=1` force flag applies today (or the tuned shape from
`verify_qmm_geometry.log`), so the fast graph groups at the measured-best
geometry without an env var. Default path byte-identical to before.

- [ ] **Step 2: Add a regression test**

Extend the existing verify-qmm / qwen38 tests: with the flag active (scoped
setter + `DMLX_VERIFY_FAST` env in the test), `forwardVerifyImpl` on the toy
model completes and the routing tally (if enabled in test) shows grouped
shapes; with the flag off, identical call takes the legacy branch.

- [ ] **Step 3: Run tests and commit**

```bash
env -u MLX_METAL_FAST_SYNCH MLX_C_PREFIX=/opt/homebrew zig build test
git add -A src
git commit -m "feat(mtp): wire grouped verify qmm under scoped fast flag"
```

### Task 9: Full six-scene ABBA gate

**Files:**
- Create: `artifacts/verify_fastpath_20261125/abba/` (four arms, same pattern
  as `artifacts/accept_selected_row_20261124/abba3/commands.log`; new arms =
  `DMLX_ACCEPT_ROUND_GPU=1 DMLX_VERIFY_FAST=1`, old arms =
  `DMLX_NO_ACCEPT_ROUND_GPU=1`)

- [ ] **Step 1: Run ABBA**

Ports 8540–8543, sequential new_ab1 → old_ab2 → old_ba1 → new_ba2, client
`artifacts/accept_h2h_20261124/accept_h2h.py`, 24 requests per arm. Record
binary sha256 + version in each arm's commands.log.

- [ ] **Step 2: Analyze per scene**

For each of the six scenes: new-arm accept median, drop vs old-arm reference,
decode delta vs old-arm AB/BA spread (1.55 tok/s), finish reasons and token
counts comparable.

- [ ] **Step 3: Gate decision**

All six scenes ≥30% accept drop AND decode within spread AND clean test/build:
write `abba/REPORT.md`, update `HANDOFF.md`, and only then consider flipping
the default (separate decision, recorded in the report). Any scene failing:
no default change; the fast path stays opt-in; report records FAIL.

### Task 10: Final evidence and docs commit

**Files:**
- Modify: `artifacts/accept_selected_row_20261124/ITERATIONS.md` (spike entry)
- Modify: `HANDOFF.md` (outcome + remaining limits)

- [ ] **Step 1: Record iterations and handoff**

- [ ] **Step 2: Commit**

```bash
git add artifacts docs HANDOFF.md
git commit -m "bench(mtp): verify fast-path spike results"
```

## Stop conditions (any point in Phase 1)

- Prescreen < 3 ms → stop, keep opt-in/legacy defaults, document negative result.
- `zig build test` red → stop and fix before any further measurement.
- Decode regression beyond 1.55 tok/s spread → stop.
- Time relabeled between verify/accept fields without total wall/decode
  improvement → reject the mechanism, do not re-measure as a win.
