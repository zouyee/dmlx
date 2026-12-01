# Client-throughput P0 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Establish reproducible copies OFF/ON measurements and real Codex/pi client-side baselines before further optimization.

**Architecture:** Promote the existing standard-library SSE driver into `scripts/`, add explicit temperature and manifest output, and keep server orchestration external so only one inference process runs at a time. Use existing Codex/pi installations and disposable `/tmp` fixtures for end-to-end checks.

**Tech Stack:** Python 3 standard library, Zig ReleaseFast binary, existing Codex and pi CLIs, shell.

---

### Task 1: Durable streaming A/B driver

**Files:**
- Create: `scripts/client_ab_bench.py`
- Test: `scripts/client_ab_bench.py` self-contained compile and local invocation checks

- [ ] **Step 1: Add the driver**

Use the existing `artifacts/copies_ab_20261120/ab_driver.py` SSE logic, with this CLI contract:

```text
python3 scripts/client_ab_bench.py PORT LABEL OUTPUT_JSONL [TEMPERATURE]
```

Each measured row must contain `label`, `tag`, `seed`, `ttft`, `decode`, `chunks`, `wall`, `finish`, and SHA-256 `sha256`. Use temperature 0.8 by default and the existing short/mid-2k/long-8k prompts with seeds 4101/4202/4303. Send `stream_options: {"include_usage": true}` and retain reasoning/content ordering for the hash.

- [ ] **Step 2: Compile-check and inspect help-free invalid invocation**

Run:

```bash
python3 -m py_compile scripts/client_ab_bench.py
python3 scripts/client_ab_bench.py 2>/dev/null || test $? -ne 0
```

Expected: compilation exits 0; missing arguments fail rather than silently using a server.

- [ ] **Step 3: Run against a live server**

Run one copies-OFF server on port 8399, then:

```bash
python3 scripts/client_ab_bench.py 8399 p0-smoke artifacts/p0_measurement_20261120/smoke.jsonl 0
```

Expected: six measured JSON rows plus one warmup row; no request errors; every measured row has 256 chunks and a 64-character hash.

### Task 2: Run manifest and strict greedy copies check

**Files:**
- Create: `artifacts/p0_measurement_20261120/manifest.json`
- Create: `artifacts/p0_measurement_20261120/greedy_off.jsonl`
- Create: `artifacts/p0_measurement_20261120/greedy_on.jsonl`
- Create: `artifacts/p0_measurement_20261120/greedy_off_server.log`
- Create: `artifacts/p0_measurement_20261120/greedy_on_server.log`

- [ ] **Step 1: Record the manifest**

Use Python standard library to store the full `git rev-parse HEAD`, `sysctl vm.swapusage`, model and drafter paths, `DMLX_MTP_COPIES` semantics, and command lines. Do not include environment secrets.

- [ ] **Step 2: Run greedy OFF**

Start dmlx without `DMLX_MTP_COPIES`, with DF2 and memory guard disabled for benchmarking. Run the driver with temperature 0, then stop that server.

- [ ] **Step 3: Run greedy ON**

Start a fresh dmlx with `DMLX_MTP_COPIES=1`, keeping every other setting unchanged. Run the same driver and stop the server.

- [ ] **Step 4: Compare exact output**

Run a Python comparison over matching `tag` values. Expected: every greedy pair has equal `sha256`, `chunks=256`, and `finish="length"`; print per-cell OFF/ON decode and delta. Unequal hashes block P1 until explained.

### Task 3: Codex end-to-end baseline

**Files:**
- Create: `artifacts/p0_measurement_20261120/codex.jsonl`
- Create: `artifacts/p0_measurement_20261120/codex_last.txt`
- Create: `/tmp/dmlx_agent_baseline/` disposable fixture

- [ ] **Step 1: Create the fixture**

Create a tiny Python project containing `clamp(value, low, high)` implemented incorrectly as `return value`, plus tests for below-range, above-range, and in-range inputs. Confirm the fixture tests fail before invoking the agent.

- [ ] **Step 2: Run Codex against only the local dmlx server**

Use CLI configuration overrides rather than editing `~/.codex/config.toml`:

```bash
codex exec --skip-git-repo-check --sandbox workspace-write --ephemeral --json \
  -C /tmp/dmlx_agent_baseline \
  -c model_providers.local.base_url='"http://127.0.0.1:8399/v1"' \
  -c model_providers.local.name='"Local dmlx"' \
  -c model_providers.local.wire_api='"responses"' \
  -c model_provider='"local"' \
  'Fix clamp so all tests pass. Run the tests.'
```

Capture JSONL and final message, and measure wall time. Expected: a function-call/item sequence executes tests and the final fixture test run passes.

- [ ] **Step 3: Record results**

Store return code, wall time, tool/function-call event counts, final test result, and any error in the P0 report. Do not claim model-task success if only transport succeeded.

### Task 4: pi end-to-end baseline and P0 report

**Files:**
- Create: `artifacts/p0_measurement_20261120/pi.json`
- Create: `artifacts/p0_measurement_20261120/REPORT.md`

- [ ] **Step 1: Restore the failing fixture and run pi**

Use a separate copy of the same failing fixture. Invoke the existing local provider without editing user configuration:

```bash
pi --provider local --model qwen3.8-pi --mode json --print --no-session \
  --no-extensions --no-mcp --no-skills --no-prompt-templates \
  'Fix clamp so all tests pass. Run the tests.'
```

Capture JSON events and wall time. Expected: read/edit/bash tool activity and passing final tests. If the configured local model ID differs, use `pi --list-models` to select the existing local 27B model rather than changing global configuration.

- [ ] **Step 2: Verify no overlap and clean up processes**

Run `pgrep -fl '[d]mlx serve|[t]ensorfold serve'`; expected no output after the final server is stopped.

- [ ] **Step 3: Write the P0 report**

Include exact commit/build, machine swap, greedy hash equality, per-cell decode deltas, Codex/pi wall times, tool success, final test status, and all limitations. P0 passes only if greedy hashes match, raw artifacts are complete, and both agent channels have explicit pass/fail results. Do not proceed to P1 with an unreported failing gate.
