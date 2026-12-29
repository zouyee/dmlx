# `dmlx × pi / Codex` End-to-End Coding Agent Benchmark

Reproducible multi-turn coding-agent benchmark driving [`pi`](https://pi.dev) (`--harness pi`) or OpenAI [`codex`](https://github.com/openai/codex) (`--harness codex`) against any OpenAI-compatible local inference server (`dmlx`, `mlx_lm.server`, `ollama`, `llama-server`).

Unlike synthetic single-turn `tok/s` benchmarks, this suite measures real multi-turn agent outcomes:
- **Independent Pass Rate** — unit tests are re-run outside the agent in a clean subprocess.
- **End-to-End Wall-Clock Time** — captures prefill, PrefixCache reuse across turns, tool execution, and speculative decoding together.
- **Turns & Tool Calls** — verifies structured tool-calling stability over multi-step fix/test loops.
- **Peak Server RSS (GB)** — live-sampled from the serving process during the full run.

## Tasks (4 self-contained Python engineering tasks)

| Task ID | Description | Skills Tested |
|---|---|---|
| `bugfix_lru_cache` | Fix 3 bugs in a TTL LRU cache (`len()`, recency refresh, `capacity=0`) | `bash` test -> `read` -> `edit` -> re-verify |
| `refactor_csv_pipeline` | Fix quoted CSV parsing + implement `revenue_by_month` rollup | Cross-file reading & editing |
| `debug_circuit_breaker` | Fix retry status filter (4xx vs 5xx) & half-open state reset | State-machine debugging |
| `implement_mini_router` | Implement `MiniRouter` from `SPEC.md` (`:param`, `*wildcard`, `405` vs `404`) | Spec-driven implementation + iteration |

## Quick Start

### Automated one-command gate (recommended)

Starts an isolated `dmlx serve` on an ephemeral free port with `DMLX_CHAT_EMPTY_THINK=1`, runs both `pi` and `codex`, asserts 100% pass rate, zero `unsupported call:` errors, and minimum speculative acceptance rate from `/metrics`, then shuts down cleanly:

```bash
# Full 4-task pi + codex integration gate (default: Qwen4-35B-A3B-4bit)
make test-agents

# Fast 1-task smoke gate (bugfix_lru_cache across pi + codex)
make test-agents-fast

# Custom model or flags
python3 scripts/run_agent_e2e.py --model Qwen4-35B-A3B-4bit --harnesses pi,codex --require-all-harnesses
```

### Manual server + benchmark

1. Start `dmlx serve` (example with Qwen4-35B-A3B + DFlash2):
   ```bash
   DMLX_CHAT_EMPTY_THINK=1 \
   dmlx serve \
     --model ~/models/Qwen4-35B-A3B-4bit \
     --speculative-mtp 7 \
     --port 8080
   ```

2. Run with `pi` (isolated temporary `PI_CODING_AGENT_DIR`, never touches `~/.pi/agent/models.json`):
   ```bash
   python3 benchmarks/pi_agent_bench/run_pi_bench.py \
     --harness pi \
     --base-url http://127.0.0.1:8080/v1 \
     --model qwen4-35b-a3b-4bit \
     --label "dmlx (Qwen4-35B-A3B + DFlash2 + ANE)" \
     --server-pid "$(pgrep -f 'dmlx serve' | head -n1)"
   ```

3. Or run the exact same suite with `codex` (isolated `--ignore-user-config`, never touches `~/.codex/config.toml`):
   ```bash
   python3 benchmarks/pi_agent_bench/run_pi_bench.py \
     --harness codex \
     --base-url http://127.0.0.1:8080/v1 \
     --model qwen4-35b-a3b-4bit \
     --label "dmlx (Qwen4-35B-A3B + DFlash2 + ANE)" \
     --server-pid "$(pgrep -f 'dmlx serve' | head -n1)"
   ```

4. Compare two or more backends/harnesses side-by-side:
   ```bash
   python3 benchmarks/pi_agent_bench/run_pi_bench.py \
     --compare artifacts/pi_agent_bench_dmlx_qwen4/report.json artifacts/codex_agent_bench_dmlx_qwen4/report.json
   ```

## Connect interactively in one command

```bash
dmlx connect pi --apply && pi --provider dmlx --model qwen3.8-27b-super-adapter-4bit
dmlx connect codex --apply && codex --profile dmlx
```

## Measured Baseline (Apple M4 Pro · 48 GB, 2026-12-06)

Measured end-to-end with `run_pi_bench.py` (100% offline, independent `unittest` verification, `$0.00` API cost):

| Harness | dmlx Configuration | Pass Rate | Total Wall Time | Fastest Task | Turns · Tools | Peak RSS |
|---|---|---:|---:|---:|---:|---:|
| `pi` | Qwen3.8-27B super-adapter + MTP | **3/4 (75%)** | **183.34s** (45.8s/task) | 31.96s (`debug_circuit_breaker`) | 19 turns · 22 tools | 15.62 GB |
| `pi` | Qwen4-35B-A3B + DFlash2 + ANE | 2/4 (50%) | 425.77s (2 timeouts w/ empty-think) | **18.65s** (`refactor_csv_pipeline`) | 22 turns · 23 tools | **8.05 GB** |
| `codex` | Qwen4-35B-A3B + DFlash2 + ANE | 2/4 (50%) | 698.01s | 157.97s (`implement_mini_router`, 421K prompt tok) | 136 `command_execution` calls | **8.05 GB** |

Key takeaway:
- **`Qwen3.8-27B-super-adapter + MTP`** is the best out-of-the-box local agent default (agent-tuned for `pi`/`codex` tool loops: 4–6 clean turns per task, zero timeouts).
- **`Qwen4-35B-A3B + DFlash2 + ANE`** delivers **1.85× faster** multi-turn wall time when concise (`18.65s` vs `34.53s` on `refactor_csv_pipeline`) at nearly **half the RAM (`8.05 GB` Peak RSS)**, and sustained 136 structured `codex` tool calls over `/v1/responses` with zero parse failures.
