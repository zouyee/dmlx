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
import concurrent.futures
import json
import os
import re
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


SERVER_FATAL_PATTERNS: tuple[tuple[str, str], ...] = (
    ("InvalidResource", r"InvalidResource"),
    ("metal-watchdog", r"metal-watchdog"),
    ("HTTP 503", r"HTTP/1\.1 503"),
    ("NativeVerifyFailed", r"NativeVerifyFailed"),
    ("NativePrefillFailed", r"NativePrefillFailed"),
    ("Native batch decode failed", r"Native batch decode failed"),
    ("OutOfMemory", r"OutOfMemory"),
    ("ane_shim failed", r"\[ane_shim\].*failed"),
)


def parse_dmlx_serve_pids(ps_output: str, exclude_pid: int | None = None) -> list[int]:
    pids: list[int] = []
    for raw in ps_output.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if exclude_pid is not None and pid == exclude_pid:
            continue
        cmd = parts[1].strip()
        if re.match(r"^(?:\S*/)?dmlx\s+serve(?:\s|$)", cmd):
            pids.append(pid)
    return pids


def find_running_dmlx_serve_pids(exclude_pid: int | None = None) -> list[int]:
    try:
        out = subprocess.check_output(
            ["ps", "-axo", "pid=,command="],
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except Exception:
        return []
    return parse_dmlx_serve_pids(out, exclude_pid=exclude_pid)


def scan_server_log_errors(log_path: Path) -> dict[str, int]:
    if not log_path.is_file():
        return {}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    hits: dict[str, int] = {}
    for label, pattern in SERVER_FATAL_PATTERNS:
        cnt = len(re.findall(pattern, text))
        if cnt > 0:
            hits[label] = cnt
    return hits


def count_unsupported_tool_calls(run_dir: Path) -> int:
    total = 0
    if not run_dir.is_dir():
        return 0
    for pattern in ("*.stderr.txt", "*.codex.jsonl", "*.pi.jsonl"):
        for path in sorted(run_dir.glob(pattern)):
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


@dataclass
class LongCtxOutcome:
    cold_wall_s: float = 0.0
    cold_input_tokens: int = 0
    cold_in_progress: int = 0
    cold_max_sse_gap_s: float = 0.0
    cold_status: str = ""
    cold_pk_ok: bool = False
    cold_sk_ok: bool = False
    cold_text: str = ""
    warm_wall_s: float = 0.0
    warm_cached_tokens: int = 0
    warm_status: str = ""
    warm_pk_ok: bool = False
    warm_sk_ok: bool = False
    warm_text: str = ""
    l2_hits_delta: float = 0.0
    cancel_recovery_s: float = 0.0
    cancel_followup_status: str = ""
    cancel_logged: bool = False


def _stream_responses_once(
    base_url: str,
    model_id: str,
    text: str,
    max_output_tokens: int = 256,
    timeout_s: float = 420.0,
) -> dict[str, Any]:
    body = json.dumps(
        {
            "model": model_id,
            "input": text,
            "reasoning": {"effort": "none"},
            "stream": True,
            "max_output_tokens": max_output_tokens,
            "temperature": 0.0,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/responses",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    last_ev = t0
    max_gap = 0.0
    in_prog = 0
    deltas: list[str] = []
    status = ""
    usage: dict[str, Any] = {}
    cur_event: str | None = None
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            now = time.monotonic()
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if line.startswith("event: "):
                cur_event = line[7:].strip()
                max_gap = max(max_gap, now - last_ev)
                last_ev = now
                if cur_event == "response.in_progress":
                    in_prog += 1
            elif line.startswith("data: "):
                try:
                    payload = json.loads(line[6:])
                except json.JSONDecodeError:
                    continue
                if cur_event == "response.output_text.delta":
                    deltas.append(str(payload.get("delta", "")))
                elif cur_event == "response.completed":
                    robj = payload.get("response") or {}
                    status = str(robj.get("status", ""))
                    usage = robj.get("usage") or {}
    return {
        "wall_s": round(time.monotonic() - t0, 2),
        "in_progress": in_prog,
        "max_sse_gap_s": round(max_gap, 2),
        "status": status,
        "usage": usage,
        "text": "".join(deltas),
    }


def run_long_ctx_suite(
    base_url: str,
    port: int,
    model_id: str,
    target_tokens: int,
    srv_log: Path,
) -> LongCtxOutcome:
    pk = "PK-E2E-7392-ALPHA"
    sk = "SK-E2E-4816-OMEGA"
    # ~21 tokens per indexed line across 2 halves (~42 tokens per pair); varied
    # line indices avoid degenerate repetition loops on 32K+ synthetic documents.
    half_lines = max(120, target_tokens // 42)
    block1 = "".join(
        f"Telemetry entry {i:04d}: subsystem=router shard={i % 16:02d} "
        f"latency_ms={10 + (i % 9)}.{i % 10} status=ok checkpoint=nominal.\n"
        for i in range(half_lines)
    )
    block2 = "".join(
        f"Telemetry entry {half_lines + i:04d}: subsystem=router shard={(half_lines + i) % 16:02d} "
        f"latency_ms={10 + ((half_lines + i) % 9)}.{(half_lines + i) % 10} status=ok checkpoint=nominal.\n"
        for i in range(half_lines)
    )
    prompt = (
        "You are verifying long-context retrieval. Carefully scan the entire document below.\n"
        f"PRIMARY_KEY={pk}\n"
        + block1
        + f"\nSECONDARY_KEY={sk}\n"
        + block2
        + "\nReply with ONLY two lines:\nPRIMARY_KEY=<value>\nSECONDARY_KEY=<value>\n"
    )

    print(f"==> [long-ctx] Cold ~{target_tokens}-token double-needle retrieval ...")
    cold = _stream_responses_once(base_url, model_id, prompt)
    cold_usage = cold["usage"]
    cold_in = int(cold_usage.get("input_tokens", 0) or 0)

    print("==> [long-ctx] Evicting slot 0 + testing warm prefix restore ...")
    _ = _stream_responses_once(base_url, model_id, "Say hi.", max_output_tokens=16, timeout_s=60.0)
    m_pre_warm = fetch_metrics(base_url)
    warm = _stream_responses_once(base_url, model_id, prompt)
    m_post_warm = fetch_metrics(base_url)
    warm_usage = warm["usage"]
    warm_cached = int((warm_usage.get("input_tokens_details") or {}).get("cached_tokens", 0) or 0)
    l2_delta = max(
        0.0,
        m_post_warm.get("dmlx_prefix_l2_hits_total", 0.0) - m_pre_warm.get("dmlx_prefix_l2_hits_total", 0.0),
    )

    print("==> [long-ctx] Mid-prefill client disconnect cancel + recovery ...")
    cancel_payload = json.dumps(
        {
            "model": model_id,
            "input": "UNIQUE-CANCEL-E2E-8841\n" + prompt,
            "reasoning": {"effort": "none"},
            "stream": True,
            "max_output_tokens": 32,
            "temperature": 0.0,
        }
    ).encode("utf-8")
    with socket.create_connection(("127.0.0.1", port), timeout=10.0) as sock:
        hdr = (
            f"POST /v1/responses HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(cancel_payload)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("utf-8")
        sock.sendall(hdr + cancel_payload)
        time.sleep(2.5)
    t_rec = time.monotonic()
    followup = _stream_responses_once(base_url, model_id, "Reply with exactly: OK", max_output_tokens=16, timeout_s=60.0)
    rec_s = round(time.monotonic() - t_rec, 2)
    log_txt = srv_log.read_text(encoding="utf-8", errors="replace") if srv_log.is_file() else ""

    return LongCtxOutcome(
        cold_wall_s=cold["wall_s"],
        cold_input_tokens=cold_in,
        cold_in_progress=cold["in_progress"],
        cold_max_sse_gap_s=cold["max_sse_gap_s"],
        cold_status=cold["status"],
        cold_pk_ok=(pk in cold["text"]),
        cold_sk_ok=(sk in cold["text"]),
        cold_text=cold["text"][:512],
        warm_wall_s=warm["wall_s"],
        warm_cached_tokens=warm_cached,
        warm_status=warm["status"],
        warm_pk_ok=(pk in warm["text"]),
        warm_sk_ok=(sk in warm["text"]),
        warm_text=warm["text"][:512],
        l2_hits_delta=l2_delta,
        cancel_recovery_s=rec_s,
        cancel_followup_status=followup["status"],
        cancel_logged=("cancelled during prefill" in log_txt),
    )


def evaluate_gate(
    outcomes: list[HarnessOutcome],
    mtp_delta: dict[str, float],
    speculative_enabled: bool,
    min_accept_rate: float,
    max_unsupported_calls: int = 0,
    require_all_harnesses: bool = False,
    server_log_errors: dict[str, int] | None = None,
    long_ctx: LongCtxOutcome | None = None,
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    executed = [o for o in outcomes if o.status != "SKIP"]
    if not executed and long_ctx is None:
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
    if server_log_errors:
        for label, count in sorted(server_log_errors.items()):
            if count > 0:
                errors.append(f"server.log recorded {count} `{label}` error(s)")
    if long_ctx is not None:
        if long_ctx.cold_status != "completed" or not (long_ctx.cold_pk_ok and long_ctx.cold_sk_ok):
            errors.append(
                f"long-ctx cold failed (status={long_ctx.cold_status!r}, "
                f"pk_ok={long_ctx.cold_pk_ok}, sk_ok={long_ctx.cold_sk_ok})"
            )
        if long_ctx.cold_wall_s >= 8.0 and (long_ctx.cold_in_progress == 0 or long_ctx.cold_max_sse_gap_s > 10.0):
            errors.append(
                f"long-ctx keep-alive regression (in_progress={long_ctx.cold_in_progress}, "
                f"max_sse_gap={long_ctx.cold_max_sse_gap_s:.2f}s)"
            )
        if long_ctx.warm_status != "completed" or not (long_ctx.warm_pk_ok and long_ctx.warm_sk_ok):
            errors.append(
                f"long-ctx warm failed (status={long_ctx.warm_status!r}, "
                f"pk_ok={long_ctx.warm_pk_ok}, sk_ok={long_ctx.warm_sk_ok})"
            )
        if long_ctx.warm_cached_tokens <= 0:
            errors.append("long-ctx warm request reported 0 cached_tokens")
        if long_ctx.cancel_followup_status != "completed" or long_ctx.cancel_recovery_s > 25.0:
            errors.append(
                f"long-ctx cancel recovery failed (status={long_ctx.cancel_followup_status!r}, "
                f"recovery={long_ctx.cancel_recovery_s:.2f}s)"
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


def run_single_harness(
    harness: str,
    out_root: Path,
    base_url: str,
    model_id: str,
    model_name: str,
    server_pid: int,
    tasks: list[str] | None,
    task_timeout: int,
) -> HarnessOutcome:
    if shutil.which(harness) is None:
        print(f"==> [{harness}] SKIP (`{harness}` CLI not found in PATH)")
        return HarnessOutcome(harness=harness, status="SKIP", detail=f"`{harness}` not in PATH")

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
        f"dmlx agent-e2e ({model_name}, {harness})",
        "--server-pid",
        str(server_pid),
        "--out-dir",
        str(h_out),
    ]
    if task_timeout > 0:
        cmd.extend(["--task-timeout", str(task_timeout)])
    if tasks:
        cmd.extend(["--tasks", *tasks])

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
    return HarnessOutcome(
        harness=harness,
        status="PASS" if ok else "FAIL",
        passed=passed,
        total=total,
        wall_time_s=wall_s,
        unsupported_tool_calls=unsup,
        detail="" if ok else f"rc={res.returncode}",
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run automated pi + codex integration gate against dmlx serve.")
    ap.add_argument("--bin", default=str(PROJECT_DIR / "zig-out" / "bin" / "dmlx"), help="Path to dmlx binary")
    ap.add_argument("--model", default="Qwen4-35B-A3B-4bit", help="Model name or directory path")
    ap.add_argument("--harnesses", default="pi,codex", help="Comma-separated agent harnesses to run (pi,codex)")
    ap.add_argument("--concurrent", action="store_true", help="Run requested harnesses concurrently against the same server")
    ap.add_argument("--tasks", nargs="*", default=None, help="Optional subset of task IDs (default: all 4)")
    ap.add_argument("--task-timeout", type=int, default=0, help="Per-task timeout override in seconds (0 uses default 180s)")
    ap.add_argument("--speculative-mtp", type=int, default=7, help="Speculative MTP depth (0 disables speculative)")
    ap.add_argument("--empty-think", action=argparse.BooleanOptionalAction, default=True, help="Set DMLX_CHAT_EMPTY_THINK=1")
    ap.add_argument("--min-accept-rate", type=float, default=0.25, help="Minimum DFlash2/MTP acceptance rate gate")
    ap.add_argument("--max-unsupported-calls", type=int, default=0, help="Max allowed `unsupported call:` errors")
    ap.add_argument("--require-all-harnesses", action="store_true", help="Fail if any requested harness CLI is missing")
    ap.add_argument("--allow-shared-host", action="store_true", help="Allow running even if another `dmlx serve` process is active")
    ap.add_argument("--with-long-ctx", action="store_true", help="Also run long-context double-needle, warm L2 restore, and prefill cancel checks")
    ap.add_argument("--long-ctx-tokens", type=int, default=32000, help="Approximate prompt tokens for --with-long-ctx (default: 32000)")
    ap.add_argument("--port", type=int, default=0, help="Server port (0 picks a free ephemeral port)")
    ap.add_argument("--out-dir", default=None, help="Output directory for logs and per-harness reports")
    ap.add_argument("--extra-serve-arg", action="append", default=[], help="Extra flag passed to `dmlx serve`")
    args = ap.parse_args(argv)

    bin_path = Path(args.bin)
    if not bin_path.exists():
        print(f"ERROR: dmlx binary not found at {bin_path} (run `zig build -Doptimize=ReleaseFast`)", file=sys.stderr)
        return 2

    if not args.allow_shared_host:
        existing = find_running_dmlx_serve_pids()
        if existing:
            print(
                f"ERROR: detected active `dmlx serve` process(es) {existing} on this host; "
                f"stop them first or pass --allow-shared-host to override.",
                file=sys.stderr,
            )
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
    l2_dir = Path(tempfile.mkdtemp(prefix="dmlx-agent-e2e-l2-"))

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
    serve_env["DMLX_PREFIX_L2_DIR"] = str(l2_dir)
    if args.empty_think:
        serve_env["DMLX_CHAT_EMPTY_THINK"] = "1"
    else:
        serve_env.pop("DMLX_CHAT_EMPTY_THINK", None)

    mode = "concurrent" if args.concurrent else "serial"
    print(
        f"==> Starting dmlx serve on {base_url} "
        f"(model={model_path.name}, mode={mode}, mtp={args.speculative_mtp}, empty_think={args.empty_think})"
    )
    log_fh = srv_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(serve_cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=serve_env)
    outcomes: list[HarnessOutcome] = []
    mtp_delta: dict[str, float] = {}
    long_ctx_outcome: LongCtxOutcome | None = None
    try:
        wait_server_ready(base_url, proc, srv_log)
        m_before = fetch_metrics(base_url)

        if args.concurrent and len(harnesses) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(harnesses)) as ex:
                futs = [
                    ex.submit(
                        run_single_harness,
                        h,
                        out_root,
                        base_url,
                        model_id,
                        model_path.name,
                        proc.pid,
                        args.tasks,
                        args.task_timeout,
                    )
                    for h in harnesses
                ]
                outcomes = [f.result() for f in futs]
        else:
            for harness in harnesses:
                outcomes.append(
                    run_single_harness(
                        harness,
                        out_root,
                        base_url,
                        model_id,
                        model_path.name,
                        proc.pid,
                        args.tasks,
                        args.task_timeout,
                    )
                )

        if args.with_long_ctx:
            long_ctx_outcome = run_long_ctx_suite(base_url, port, model_id, args.long_ctx_tokens, srv_log)

        m_after = fetch_metrics(base_url)
        mtp_delta = compute_mtp_delta(m_before, m_after)
    finally:
        stop_server(proc)
        log_fh.close()
        shutil.rmtree(l2_dir, ignore_errors=True)

    server_log_errors = scan_server_log_errors(srv_log)
    gate_ok, gate_errors = evaluate_gate(
        outcomes=outcomes,
        mtp_delta=mtp_delta,
        speculative_enabled=speculative_enabled,
        min_accept_rate=args.min_accept_rate,
        max_unsupported_calls=args.max_unsupported_calls,
        require_all_harnesses=args.require_all_harnesses,
        server_log_errors=server_log_errors,
        long_ctx=long_ctx_outcome,
    )

    summary_doc = {
        "verdict": "PASS" if gate_ok else "FAIL",
        "mode": mode,
        "model": model_path.name,
        "speculative_mtp": args.speculative_mtp,
        "empty_think": args.empty_think,
        "mtp_delta": mtp_delta,
        "server_log_errors": server_log_errors,
        "long_ctx": long_ctx_outcome.__dict__ if long_ctx_outcome else None,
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
    if long_ctx_outcome is not None:
        print(
            f"  long  : cold={long_ctx_outcome.cold_wall_s:.2f}s ({long_ctx_outcome.cold_input_tokens} tok, "
            f"in_prog={long_ctx_outcome.cold_in_progress}, max_gap={long_ctx_outcome.cold_max_sse_gap_s:.2f}s) "
            f"warm={long_ctx_outcome.warm_wall_s:.2f}s (cached={long_ctx_outcome.warm_cached_tokens}, "
            f"l2_hits={int(long_ctx_outcome.l2_hits_delta)}) "
            f"cancel_rec={long_ctx_outcome.cancel_recovery_s:.2f}s"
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
