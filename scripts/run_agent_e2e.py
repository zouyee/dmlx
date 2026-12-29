#!/usr/bin/env python3
# Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
# SPDX-License-Identifier: Apache-2.0
"""Automated end-to-end coding-agent integration gate (`pi` + `codex`).

Starts an isolated `dmlx serve` instance on a free ephemeral port, runs
`benchmarks/pi_agent_bench/run_pi_bench.py` for the requested agent harnesses,
asserts 100% task pass rate, zero `unsupported call:` codex tool-router errors,
and minimum speculative decoding acceptance rate from `/metrics`, then cleanly
shuts down the server.

Usage:
  python3 scripts/run_agent_e2e.py --bin zig-out/bin/dmlx
  python3 scripts/run_agent_e2e.py --tasks bugfix_lru_cache --harnesses pi,codex
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent.parent
BENCH_SCRIPT = PROJECT_DIR / "benchmarks" / "pi_agent_bench" / "run_pi_bench.py"
SEARCH_DIRS = [
    Path.home() / "models",
    Path.home() / ".cache" / "dmlx" / "models",
]


def resolve_model_path(model_arg: str) -> Path | None:
    direct = Path(model_arg).expanduser()
    if direct.exists():
        return direct
    for root in SEARCH_DIRS:
        cand = root / model_arg
        if cand.exists():
            return cand
    return None


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_server_ready(base_url: str, proc: subprocess.Popen[Any], log_path: Path, timeout_s: float = 150.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:] if log_path.exists() else ""
            raise RuntimeError(f"dmlx serve exited early (rc={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"dmlx serve at {base_url} did not become ready within {timeout_s:.0f}s")


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            out[parts[0]] = float(parts[1])
        except ValueError:
            continue
    return out


def fetch_metrics(base_url: str) -> dict[str, float]:
    with urllib.request.urlopen(f"{base_url}/metrics", timeout=10.0) as resp:
        return parse_prometheus_metrics(resp.read().decode("utf-8", errors="replace"))


def compute_mtp_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    drafts = max(0.0, after.get("dmlx_mtp_drafts_total", 0.0) - before.get("dmlx_mtp_drafts_total", 0.0))
    accepted = max(
        0.0,
        after.get("dmlx_mtp_accepted_drafts_total", 0.0) - before.get("dmlx_mtp_accepted_drafts_total", 0.0),
    )
    rounds = max(0.0, after.get("dmlx_mtp_rounds_total", 0.0) - before.get("dmlx_mtp_rounds_total", 0.0))
    return {
        "drafts_total": drafts,
        "accepted_drafts_total": accepted,
        "rounds_total": rounds,
        "acceptance_rate": (accepted / drafts) if drafts > 0.0 else 0.0,
        "avg_accepted_drafts": (accepted / rounds) if rounds > 0.0 else 0.0,
    }


def count_unsupported_tool_calls(run_dir: Path) -> int:
    total = 0
    if not run_dir.is_dir():
        return 0
    for path in sorted(run_dir.glob("*.stderr.txt")):
        text = path.read_text(encoding="utf-8", errors="replace")
        total += text.count("unsupported call:")
    return total


@dataclass
class HarnessOutcome:
    harness: str
    status: str  # "PASS", "FAIL", "SKIP"
    passed: int = 0
    total: int = 0
    wall_time_s: float = 0.0
    unsupported_tool_calls: int = 0
    detail: str = ""


def evaluate_gate(
    outcomes: list[HarnessOutcome],
    mtp_delta: dict[str, float],
    speculative_enabled: bool,
    min_accept_rate: float,
    max_unsupported_calls: int = 0,
    require_all_harnesses: bool = False,
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    executed = [o for o in outcomes if o.status != "SKIP"]
    if not executed:
        errors.append("no agent harness executed (install `pi` and/or `codex` CLI)")
    for o in outcomes:
        if o.status == "SKIP":
            if require_all_harnesses:
                errors.append(f"{o.harness}: skipped ({o.detail})")
            continue
        if o.status != "PASS" or o.total == 0 or o.passed < o.total:
            errors.append(f"{o.harness}: passed {o.passed}/{o.total} ({o.detail or 'task failure'})")
        if o.unsupported_tool_calls > max_unsupported_calls:
            errors.append(
                f"{o.harness}: {o.unsupported_tool_calls} unsupported tool-call error(s) "
                f"(max allowed {max_unsupported_calls})"
            )
    if speculative_enabled and executed:
        drafts = mtp_delta.get("drafts_total", 0.0)
        rate = mtp_delta.get("acceptance_rate", 0.0)
        if drafts <= 0.0:
            errors.append("speculative decoding enabled but dmlx_mtp_drafts_total delta is 0")
        elif rate < min_accept_rate:
            errors.append(
                f"speculative acceptance_rate={rate:.4f} below threshold {min_accept_rate:.4f} "
                f"(drafts={int(drafts)}, avg_accepted={mtp_delta.get('avg_accepted_drafts', 0.0):.2f})"
            )
    return (len(errors) == 0), errors


def stop_server(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run automated pi + codex integration gate against dmlx serve.")
    ap.add_argument("--bin", default=str(PROJECT_DIR / "zig-out" / "bin" / "dmlx"), help="Path to dmlx binary")
    ap.add_argument("--model", default="Qwen4-35B-A3B-4bit", help="Model name or directory path")
    ap.add_argument("--harnesses", default="pi,codex", help="Comma-separated agent harnesses to run (pi,codex)")
    ap.add_argument("--tasks", nargs="*", default=None, help="Optional subset of task IDs (default: all 4)")
    ap.add_argument("--speculative-mtp", type=int, default=7, help="Speculative MTP depth (0 disables speculative)")
    ap.add_argument("--empty-think", action=argparse.BooleanOptionalAction, default=True, help="Set DMLX_CHAT_EMPTY_THINK=1")
    ap.add_argument("--min-accept-rate", type=float, default=0.25, help="Minimum DFlash2/MTP acceptance rate gate")
    ap.add_argument("--max-unsupported-calls", type=int, default=0, help="Max allowed `unsupported call:` stderr errors")
    ap.add_argument("--require-all-harnesses", action="store_true", help="Fail if any requested harness CLI is missing")
    ap.add_argument("--port", type=int, default=0, help="Server port (0 picks a free ephemeral port)")
    ap.add_argument("--out-dir", default=None, help="Output directory for logs and per-harness reports")
    ap.add_argument("--extra-serve-arg", action="append", default=[], help="Extra flag passed to `dmlx serve`")
    args = ap.parse_args(argv)

    bin_path = Path(args.bin)
    if not bin_path.exists():
        print(f"ERROR: dmlx binary not found at {bin_path} (run `zig build -Doptimize=ReleaseFast`)", file=sys.stderr)
        return 2

    model_path = resolve_model_path(args.model)
    if model_path is None:
        print(f"ERROR: model `{args.model}` not found under {SEARCH_DIRS}", file=sys.stderr)
        return 2

    harnesses = [h.strip() for h in args.harnesses.split(",") if h.strip()]
    if not harnesses or any(h not in ("pi", "codex") for h in harnesses):
        print(f"ERROR: invalid --harnesses `{args.harnesses}` (expected subset of pi,codex)", file=sys.stderr)
        return 2

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.out_dir) if args.out_dir else (PROJECT_DIR / "artifacts" / f"agent_e2e_{ts}")
    out_root.mkdir(parents=True, exist_ok=True)
    srv_log = out_root / "server.log"

    port = args.port if args.port > 0 else pick_free_port()
    base_url = f"http://127.0.0.1:{port}"
    model_id = model_path.name.lower()

    serve_cmd = [str(bin_path), "serve", "--model", str(model_path), "--port", str(port)]
    speculative_enabled = args.speculative_mtp > 0
    if speculative_enabled:
        serve_cmd.extend(["--speculative-mtp", str(args.speculative_mtp)])
    else:
        serve_cmd.append("--no-speculative")
    serve_cmd.extend(args.extra_serve_arg)

    serve_env = os.environ.copy()
    if args.empty_think:
        serve_env["DMLX_CHAT_EMPTY_THINK"] = "1"
    else:
        serve_env.pop("DMLX_CHAT_EMPTY_THINK", None)

    print(f"==> Starting dmlx serve on {base_url} (model={model_path.name}, mtp={args.speculative_mtp}, empty_think={args.empty_think})")
    log_fh = srv_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(serve_cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=serve_env)
    outcomes: list[HarnessOutcome] = []
    mtp_delta: dict[str, float] = {}
    try:
        wait_server_ready(base_url, proc, srv_log)
        m_before = fetch_metrics(base_url)

        for harness in harnesses:
            if shutil.which(harness) is None:
                outcomes.append(HarnessOutcome(harness=harness, status="SKIP", detail=f"`{harness}` not in PATH"))
                print(f"==> [{harness}] SKIP (`{harness}` CLI not found in PATH)")
                continue

            h_out = out_root / harness
            cmd = [
                sys.executable,
                str(BENCH_SCRIPT),
                "--harness",
                harness,
                "--base-url",
                f"{base_url}/v1",
                "--model",
                model_id,
                "--label",
                f"dmlx agent-e2e ({model_path.name}, {harness})",
                "--server-pid",
                str(proc.pid),
                "--out-dir",
                str(h_out),
            ]
            if args.tasks:
                cmd.extend(["--tasks", *args.tasks])

            res = subprocess.run(cmd, text=True)
            report_path = h_out / "report.json"
            passed = 0
            total = 0
            wall_s = 0.0
            if report_path.exists():
                rep = json.loads(report_path.read_text(encoding="utf-8"))
                summary = rep.get("summary") or {}
                passed = int(summary.get("passed", 0))
                total = int(summary.get("total", 0))
                wall_s = float(summary.get("total_wall_time_s", 0.0))
            unsup = count_unsupported_tool_calls(h_out)
            ok = (res.returncode == 0) and (total > 0) and (passed == total)
            outcomes.append(
                HarnessOutcome(
                    harness=harness,
                    status="PASS" if ok else "FAIL",
                    passed=passed,
                    total=total,
                    wall_time_s=wall_s,
                    unsupported_tool_calls=unsup,
                    detail="" if ok else f"rc={res.returncode}",
                )
            )

        m_after = fetch_metrics(base_url)
        mtp_delta = compute_mtp_delta(m_before, m_after)
    finally:
        stop_server(proc)
        log_fh.close()

    gate_ok, gate_errors = evaluate_gate(
        outcomes=outcomes,
        mtp_delta=mtp_delta,
        speculative_enabled=speculative_enabled,
        min_accept_rate=args.min_accept_rate,
        max_unsupported_calls=args.max_unsupported_calls,
        require_all_harnesses=args.require_all_harnesses,
    )

    summary_doc = {
        "verdict": "PASS" if gate_ok else "FAIL",
        "model": model_path.name,
        "speculative_mtp": args.speculative_mtp,
        "empty_think": args.empty_think,
        "mtp_delta": mtp_delta,
        "outcomes": [o.__dict__ for o in outcomes],
        "errors": gate_errors,
    }
    (out_root / "gate_summary.json").write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")

    print("\n=== Agent E2E Gate Summary ===")
    for o in outcomes:
        print(
            f"  {o.harness:6s}: {o.status:4s} {o.passed}/{o.total} "
            f"wall={o.wall_time_s:.2f}s unsupported_calls={o.unsupported_tool_calls}"
        )
    if speculative_enabled:
        print(
            f"  MTP   : accept_rate={mtp_delta.get('acceptance_rate', 0.0):.4f} "
            f"avg_accepted={mtp_delta.get('avg_accepted_drafts', 0.0):.2f} "
            f"drafts={int(mtp_delta.get('drafts_total', 0.0))} "
            f"(min_accept_rate={args.min_accept_rate:.2f})"
        )
    if gate_errors:
        for err in gate_errors:
            print(f"  FAIL  : {err}", file=sys.stderr)
    print(f"VERDICT: {'PASS' if gate_ok else 'FAIL'} (artifacts: {out_root})")
    return 0 if gate_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
