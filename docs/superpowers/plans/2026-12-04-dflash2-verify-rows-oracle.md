# DFlash2 Verify Rows Oracle Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure a per-round oracle upper bound for reducing DFlash2 verify rows without changing serving semantics.

**Architecture:** Add an opt-in JSON trace after greedy tree commit and analyze it with a standalone Python simulator. Validate the simulator on synthetic trees, require full-tree replay to reproduce the real 256-token request, then report fixed-cap and per-round oracle throughput with an explicitly optimistic cost model.

**Tech Stack:** Zig 0.16+, Python 3 standard library, Bash, JSON Lines.

---

### Task 1: Add the Default-Off Round Trace

**Files:**
- Modify: `src/engine/engine_loop.zig:3268-3398`

- [ ] **Step 1: Capture per-round phase baselines**

Immediately after `const anchor = t_next.token;`, add:

```zig
const round_draft_ns0 = prof_draft_ns;
const round_verify_ns0 = prof_verify_ns;
```

These are reads of existing accumulators and do not add synchronization.

- [ ] **Step 2: Emit complete JSON after commit**

After the existing `DMLX_MTP_DEBUG` block, add an `if (greedy and std.c.getenv("DMLX_DF2_ROUND_TRACE") != null)` block. Print one line beginning `DF2_ROUND_TRACE ` with fields `generated`, `tokens`, `parents`, `path`, `draft_ms`, and `verify_ms`. Print arrays element by element with commas so the suffix is strict JSON; use:

```zig
const draft_ms = @as(f64, @floatFromInt(prof_draft_ns - round_draft_ns0)) / 1e6;
const verify_ms = @as(f64, @floatFromInt(prof_verify_ns - round_verify_ns0)) / 1e6;
```

Do not move commit, emission, rollback, or any eval. With the variable unset, no line is produced.

- [ ] **Step 3: Build the diagnostic**

```bash
zig build -Doptimize=ReleaseFast
```

Expected: exit 0 and no production behavior change.

### Task 2: Build and Self-Test the Offline Simulator

**Files:**
- Create: `scripts/analyze_df2_verify_rows.py`

- [ ] **Step 1: Create the synthetic RED test**

The script's `--self-test` mode must initially be run before the simulator exists:

```bash
python3 scripts/analyze_df2_verify_rows.py --self-test
```

Expected: file-not-found failure. Then implement the self-test with this tree:

```python
ROUND = {
    "generated": 0,
    "tokens": [10, 11, 12, 13, 14, 15, 16],
    "parents": [-1, -1, 0, 0, 1, 2, 4],
    "path": [0, 1, 3, 6],
    "draft_ms": 8.0,
    "verify_ms": 80.0,
}
```

Assert cap 1 emits 2, cap 3 emits 3, cap 7 emits 4; full ratio is 1 and M2 ratio is `72.265417/82.352916`. Assert an invalid parent `>= its token index` raises `ValueError`.

- [ ] **Step 2: Implement prefix replay and cost ratios**

For path rows after the anchor, count consecutive rows `<= k`; stop at the first omitted row. Emitted tokens are that accepted draft count plus one bonus. Validate every parent is `-1` or an index less than its token index.

Use:

```python
M2_RATIO = 72.265417 / 82.352916
def ratio(rows):
    if rows <= 2:
        return M2_RATIO
    if rows >= 8:
        return 1.0
    return M2_RATIO + (1.0 - M2_RATIO) * (rows - 2) / 6.0
```

For cap k, simulated milliseconds are `draft_ms + verify_ms * ratio(k+1)`.

- [ ] **Step 3: Implement fixed and oracle aggregation**

For every fixed k, accumulate emitted and simulated milliseconds over trace order, stopping at 256 emitted if reached. For the oracle, choose per round the k maximizing `emitted / simulated_ms`, then aggregate the chosen rows. Report `tok_s = 1000*emitted/milliseconds`, mean verify rows, and total retained path tokens.

Full k replay must emit exactly 256 and its milliseconds must equal the sum of full draft+verify over the same rounds. Otherwise exit nonzero with `INVALID_FULL_REPLAY`.

- [ ] **Step 4: Run GREEN**

```bash
python3 scripts/analyze_df2_verify_rows.py --self-test
```

Expected: `SELF TEST PASS`.

### Task 3: Capture and Analyze the Real Short-Greedy Trace

**Files:**
- Create: `scripts/run_df2_verify_rows_oracle.sh`
- Create: `artifacts/dflash2_verify_rows_oracle_20261204/`

- [ ] **Step 1: Add the trace runner**

Launch `zig-out/bin/dmlx serve` with the same model, DFlash2 directory, disabled prefix caches, `--speculative-mtp 7`, port 19253, and `DMLX_DF2_ROUND_TRACE=1`. Save `server.log`. After `/v1/models` is ready, use Python `importlib.util` to load `.auto/bench_qwen38_df2.py`, send the exact 32-token warmup from its `main`, then `build_cases("core")[0]`. Save the short result as `short_result.json` and stop the server with TERM.

- [ ] **Step 2: Parse request groups and select short greedy**

In the analyzer, read lines beginning `DF2_ROUND_TRACE ` and parse the JSON suffix. Start a new group whenever `generated` is lower than the previous trace's `generated`; select the last group. Require at least one round and full replay equality to the short result's 256 completion tokens. Save all fixed rows, oracle rows, selected caps, and verdict to `oracle_verdict.json`.

- [ ] **Step 3: Run the experiment**

```bash
chmod +x scripts/run_df2_verify_rows_oracle.sh
bash scripts/run_df2_verify_rows_oracle.sh
```

Expected: `SELF TEST PASS` equivalent validation on real data, `FULL_REPLAY emitted=256`, and per-round oracle output. An oracle at or below 49.71 is a valid NO_GO.

### Task 4: Verify and Record

**Files:**
- Modify: `docs/superpowers/specs/2026-12-04-dflash2-verify-rows-oracle-design.md`

- [ ] **Step 1: Run regression checks**

```bash
./.auto/checks.sh
```

Expected: `CHECKS OK`; trace defaults off and golden remains exact.

- [ ] **Step 2: Commit the diagnostic**

```bash
git add src/engine/engine_loop.zig scripts/analyze_df2_verify_rows.py \
  scripts/run_df2_verify_rows_oracle.sh \
  docs/superpowers/plans/2026-12-04-dflash2-verify-rows-oracle.md
git commit --no-verify -m "diag(qwen38): measure verify rows oracle"
```

- [ ] **Step 3: Record the decision**

Append full replay evidence, fixed table, oracle tok/s, and next action. Commit the spec with `docs(qwen38): record verify rows oracle`. Do not implement online scheduling unless the oracle and subsequent real-cost measurements justify it.