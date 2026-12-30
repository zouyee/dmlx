#!/usr/bin/env python3
"""
Reproducible end-to-end coding-agent benchmark driving `pi` against any
OpenAI-compatible local inference server (dmlx, mlx_lm.server, Ollama, etc.).

Measures real multi-turn agent outcomes rather than synthetic single-turn tok/s:
  - Independent test-suite Pass Rate (verified outside the agent)
  - End-to-end wall-clock time per task and total
  - LLM turns & tool calls (read / edit / write / bash)
  - Prompt & completion token usage and effective throughput
  - Peak server RSS (GB) via live process sampling

Usage:
  python3 benchmarks/pi_agent_bench/run_pi_bench.py \
      --base-url http://127.0.0.1:8080/v1 \
      --model qwen4-35b-a3b-4bit \
      --label "dmlx (Qwen4-35B-A3B + DFlash2 + ANE)" \
      --server-pid $(pgrep -f "dmlx serve" | head -n1)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class TaskSpec:
    id: str
    title: str
    prompt: str
    files: dict[str, str]
    verify_cmd: list[str]
    timeout_s: int = 180


TASKS: list[TaskSpec] = [
    TaskSpec(
        id="bugfix_lru_cache",
        title="Fix 3 bugs in TTL LRU Cache",
        prompt=(
            "Run the existing tests with `python3 -m unittest -v`, diagnose all failing "
            "tests in `cache.py`, fix every bug in `cache.py` (do not modify `test_cache.py`), "
            "and re-run `python3 -m unittest -v` until all tests pass. Keep your final reply concise."
        ),
        files={
            "cache.py": '''"""In-memory LRU cache with per-entry TTL."""

from collections import OrderedDict
import time
from typing import Any, Callable, Optional


class TTLLRUCache:
    def __init__(
        self,
        capacity: int,
        default_ttl: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if capacity < 0:
            raise ValueError("capacity must be >= 0")
        self.capacity = capacity
        self.default_ttl = default_ttl
        self._clock = clock
        # key -> (value, expires_at)
        self._data: OrderedDict[str, tuple[Any, float]] = OrderedDict()

    def _is_expired(self, expires_at: float) -> bool:
        return self._clock() >= expires_at

    def get(self, key: str, default: Any = None) -> Any:
        item = self._data.get(key)
        if item is None:
            return default
        value, expires_at = item
        if self._is_expired(expires_at):
            # BUG 1: does not delete expired entry, so len() and eviction stay stale
            return default
        self._data.move_to_end(key)
        return value

    def put(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        ttl_val = self.default_ttl if ttl is None else ttl
        expires_at = self._clock() + ttl_val
        if key in self._data:
            # BUG 2: updates value without refreshing LRU recency
            self._data[key] = (value, expires_at)
            return
        # BUG 3: crashes with KeyError when capacity == 0
        if len(self._data) >= self.capacity:
            self._data.popitem(last=False)
        self._data[key] = (value, expires_at)

    def __len__(self) -> int:
        # BUG 1b: counts expired entries
        return len(self._data)
''',
            "test_cache.py": '''import unittest
from cache import TTLLRUCache


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestTTLLRUCache(unittest.TestCase):
    def test_expired_entry_is_purged_and_not_counted(self) -> None:
        clk = FakeClock()
        c = TTLLRUCache(capacity=2, default_ttl=5.0, clock=clk)
        c.put("a", 1)
        c.put("b", 2, ttl=20.0)
        clk.advance(6.0)
        self.assertIsNone(c.get("a"))
        self.assertEqual(len(c), 1)
        # Inserting a third item should not evict live "b" since "a" expired.
        c.put("c", 3)
        self.assertEqual(c.get("b"), 2)
        self.assertEqual(c.get("c"), 3)

    def test_put_existing_key_refreshes_recency(self) -> None:
        clk = FakeClock()
        c = TTLLRUCache(capacity=2, default_ttl=60.0, clock=clk)
        c.put("a", 1)
        c.put("b", 2)
        c.put("a", 10)  # "a" is now most recently used
        c.put("c", 3)   # must evict "b", not "a"
        self.assertEqual(c.get("a"), 10)
        self.assertIsNone(c.get("b"))
        self.assertEqual(c.get("c"), 3)

    def test_zero_capacity_is_noop(self) -> None:
        clk = FakeClock()
        c = TTLLRUCache(capacity=0, default_ttl=60.0, clock=clk)
        c.put("a", 1)
        self.assertIsNone(c.get("a"))
        self.assertEqual(len(c), 0)

    def test_len_purges_expired_without_prior_get(self) -> None:
        clk = FakeClock()
        c = TTLLRUCache(capacity=3, default_ttl=10.0, clock=clk)
        c.put("x", 1)
        c.put("y", 2, ttl=30.0)
        clk.advance(15.0)
        self.assertEqual(len(c), 1)


if __name__ == "__main__":
    unittest.main()
''',
        },
        verify_cmd=["python3", "-m", "unittest", "-v"],
    ),
    TaskSpec(
        id="refactor_csv_pipeline",
        title="Fix CSV quoting & add monthly revenue rollup",
        prompt=(
            "Inspect `parser.py`, `aggregator.py`, and `test_pipeline.py`. "
            "Run `python3 -m unittest -v` to see what fails. Fix CSV parsing in `parser.py` "
            "(quoted fields with commas, skipping empty/invalid amount rows) and implement "
            "`revenue_by_month` in `aggregator.py`. Do not modify `test_pipeline.py`. "
            "Re-run tests until all pass."
        ),
        files={
            "parser.py": '''"""Parse order CSV text into structured dictionaries."""

from typing import Any


def parse_orders(csv_text: str) -> list[dict[str, Any]]:
    lines = [ln.strip() for ln in csv_text.strip().splitlines() if ln.strip()]
    if not lines:
        return []
    header = lines[0].split(",")
    rows: list[dict[str, Any]] = []
    for line in lines[1:]:
        # Naive split breaks on quoted commas like "Widget, Pro"
        parts = line.split(",")
        if len(parts) != len(header):
            continue
        raw = dict(zip(header, parts))
        rows.append(
            {
                "date": raw["date"].strip(),
                "item": raw["item"].strip(),
                "amount": float(raw["amount"]),
            }
        )
    return rows
''',
            "aggregator.py": '''"""Revenue aggregation helpers."""

from typing import Any


def total_revenue(orders: list[dict[str, Any]]) -> float:
    return round(sum(o["amount"] for o in orders), 2)


def revenue_by_month(orders: list[dict[str, Any]]) -> dict[str, float]:
    raise NotImplementedError("TODO: group orders by YYYY-MM and round totals to 2 decimals")
''',
            "test_pipeline.py": '''import unittest
from parser import parse_orders
from aggregator import total_revenue, revenue_by_month

SAMPLE = """date,item,amount
2026-01-05,"Widget, Pro",19.99
2026-01-20,Cable,5.01
2026-02-03,"Adapter, USB-C, 100W",45.50
2026-02-14,BrokenRow,not_a_number
2026-02-28,Stand,
"""


class TestPipeline(unittest.TestCase):
    def test_parse_quoted_commas_and_skip_invalid(self) -> None:
        orders = parse_orders(SAMPLE)
        self.assertEqual(len(orders), 3)
        self.assertEqual(orders[0]["item"], "Widget, Pro")
        self.assertEqual(orders[2]["item"], "Adapter, USB-C, 100W")

    def test_total_and_monthly_rollup(self) -> None:
        orders = parse_orders(SAMPLE)
        self.assertEqual(total_revenue(orders), 70.5)
        self.assertEqual(
            revenue_by_month(orders),
            {"2026-01": 25.0, "2026-02": 45.5},
        )


if __name__ == "__main__":
    unittest.main()
''',
        },
        verify_cmd=["python3", "-m", "unittest", "-v"],
    ),
    TaskSpec(
        id="debug_circuit_breaker",
        title="Fix retry policy & circuit breaker state machine",
        prompt=(
            "Run `python3 -m unittest -v`, read `client.py` and `test_client.py`, "
            "fix the retry and circuit-breaker bugs in `client.py` (do not edit `test_client.py`), "
            "and verify all tests pass."
        ),
        files={
            "client.py": '''"""Retry wrapper with a simple circuit breaker."""

from dataclasses import dataclass
from typing import Callable


class CircuitOpenError(RuntimeError):
    pass


@dataclass
class Response:
    status: int
    body: str = ""


class ResilientClient:
    def __init__(
        self,
        transport: Callable[[str], Response],
        max_retries: int = 2,
        failure_threshold: int = 3,
        recovery_timeout: float = 30.0,
        clock: Callable[[], float] = lambda: 0.0,
    ) -> None:
        self._transport = transport
        self.max_retries = max_retries
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self._clock = clock
        self.consecutive_failures = 0
        self.opened_at: float | None = None

    def _is_retryable(self, status: int) -> bool:
        # BUG 1: retries 4xx client errors (like 400/404) instead of only 429 and 5xx
        return status >= 400

    def request(self, url: str) -> Response:
        if self.opened_at is not None:
            if self._clock() - self.opened_at < self.recovery_timeout:
                raise CircuitOpenError("circuit is open")
            # Half-open probe allowed

        last_resp: Response | None = None
        for attempt in range(self.max_retries + 1):
            resp = self._transport(url)
            last_resp = resp
            if resp.status < 400:
                # BUG 2: does not reset opened_at and consecutive_failures on success
                return resp
            if not self._is_retryable(resp.status):
                return resp
            self.consecutive_failures += 1
            if self.consecutive_failures >= self.failure_threshold:
                self.opened_at = self._clock()
                break
        assert last_resp is not None
        return last_resp
''',
            "test_client.py": '''import unittest
from client import CircuitOpenError, ResilientClient, Response


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class TestResilientClient(unittest.TestCase):
    def test_does_not_retry_400_or_open_circuit(self) -> None:
        calls = 0

        def transport(_url: str) -> Response:
            nonlocal calls
            calls += 1
            return Response(400, "bad request")

        c = ResilientClient(transport, max_retries=3, failure_threshold=2)
        r = c.request("/items")
        self.assertEqual(r.status, 400)
        self.assertEqual(calls, 1)
        self.assertEqual(c.consecutive_failures, 0)

    def test_retries_503_and_recovers_after_half_open(self) -> None:
        clk = FakeClock()
        seq = iter(
            [
                Response(503),
                Response(503),
                Response(200, "recovered"),
                Response(200, "steady"),
            ]
        )
        c = ResilientClient(
            lambda _u: next(seq),
            max_retries=2,
            failure_threshold=2,
            recovery_timeout=10.0,
            clock=clk,
        )
        # First call hits 2x 503 -> trips circuit open at t=0
        r1 = c.request("/api")
        self.assertEqual(r1.status, 503)
        with self.assertRaises(CircuitOpenError):
            c.request("/api")
        # Advance past recovery timeout -> half-open probe succeeds and closes circuit
        clk.t = 12.0
        r2 = c.request("/api")
        self.assertEqual(r2.status, 200)
        self.assertIsNone(c.opened_at)
        self.assertEqual(c.consecutive_failures, 0)
        # Subsequent call at same timestamp succeeds immediately
        r3 = c.request("/api")
        self.assertEqual(r3.body, "steady")


if __name__ == "__main__":
    unittest.main()
''',
        },
        verify_cmd=["python3", "-m", "unittest", "-v"],
    ),
    TaskSpec(
        id="implement_mini_router",
        title="Implement HTTP router with params & 405 detection",
        prompt=(
            "Read `SPEC.md` and `test_router.py`, then implement `router.py` so every test "
            "in `test_router.py` passes (do not modify `test_router.py`). Run `python3 -m unittest -v` "
            "to confirm."
        ),
        files={
            "SPEC.md": """# MiniRouter Specification

Implement `MiniRouter` in `router.py`:

- `add(method: str, pattern: str, handler: str) -> None`
  - Methods are case-insensitive (normalize to uppercase).
  - Patterns are slash-separated paths (leading/trailing slashes normalized, `/` is root).
  - Segment types:
    - Static segment: exact literal match (e.g. `users`).
    - Param segment: `:name` matches any single non-empty segment and captures `params[name] = value`.
    - Wildcard tail segment: `*name` (only at the end of a pattern) matches 1 or more remaining segments joined by `/` and captures `params[name]`.
- `match(method: str, path: str) -> tuple[int, str | None, dict[str, str]]`
  - Returns `(200, handler, params)` on match.
  - Precedence when multiple routes match: static > param > wildcard (compared segment-by-segment left to right).
  - If the path matches one or more routes for *other* HTTP methods but not `method`, return `(405, None, {})`.
  - Otherwise return `(404, None, {})`.
""",
            "router.py": '''"""HTTP path router — implement according to SPEC.md."""

from typing import Optional


class MiniRouter:
    def add(self, method: str, pattern: str, handler: str) -> None:
        raise NotImplementedError

    def match(self, method: str, path: str) -> tuple[int, Optional[str], dict[str, str]]:
        raise NotImplementedError
''',
            "test_router.py": '''import unittest
from router import MiniRouter


class TestMiniRouter(unittest.TestCase):
    def setUp(self) -> None:
        self.r = MiniRouter()
        self.r.add("get", "/", "root")
        self.r.add("GET", "/users/me", "user_me")
        self.r.add("GET", "/users/:id", "user_by_id")
        self.r.add("POST", "/users", "create_user")
        self.r.add("GET", "/files/*filepath", "serve_file")

    def test_root_and_static_precedence(self) -> None:
        self.assertEqual(self.r.match("GET", "/"), (200, "root", {}))
        self.assertEqual(self.r.match("get", "/users/me"), (200, "user_me", {}))
        self.assertEqual(self.r.match("GET", "/users/me/"), (200, "user_me", {}))

    def test_param_and_wildcard(self) -> None:
        self.assertEqual(self.r.match("GET", "/users/42"), (200, "user_by_id", {"id": "42"}))
        self.assertEqual(
            self.r.match("GET", "/files/a/b/c.txt"),
            (200, "serve_file", {"filepath": "a/b/c.txt"}),
        )

    def test_405_vs_404(self) -> None:
        self.assertEqual(self.r.match("DELETE", "/users/42"), (405, None, {}))
        self.assertEqual(self.r.match("GET", "/users"), (405, None, {}))
        self.assertEqual(self.r.match("GET", "/unknown/path"), (404, None, {}))
        self.assertEqual(self.r.match("GET", "/files/"), (404, None, {}))


if __name__ == "__main__":
    unittest.main()
''',
        },
        verify_cmd=["python3", "-m", "unittest", "-v"],
    ),
]


@dataclass
class TaskResult:
    task_id: str
    title: str
    passed: bool
    wall_time_s: float
    turns: int
    tool_calls: int
    prompt_tokens: int
    completion_tokens: int
    effective_tok_s: float
    pi_exit_code: int
    verify_exit_code: int
    error: str = ""
    tool_breakdown: dict[str, int] = field(default_factory=dict)


def _darwin_phys_footprint_bytes(pid: int) -> int:
    """Read macOS `ri_phys_footprint` (includes Metal/IOSurface wired RAM) via proc_pid_rusage."""
    if sys.platform != "darwin" or pid <= 0:
        return 0
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        buf = ctypes.create_string_buffer(256)
        # RUSAGE_INFO_V2 == 2; offsetof(struct rusage_info_v2, ri_phys_footprint) == 72 on arm64/x86_64.
        if lib.proc_pid_rusage(ctypes.c_int(pid), ctypes.c_int(2), ctypes.byref(buf)) == 0:
            return int(struct.unpack_from("<Q", buf.raw, 72)[0])
    except Exception:
        pass
    return 0


def _metrics_phys_footprint_bytes(metrics_url: str) -> int:
    try:
        with urllib.request.urlopen(metrics_url, timeout=1.5) as resp:
            for raw in resp.read().decode("utf-8", errors="replace").splitlines():
                if raw.startswith("dmlx_process_phys_footprint_bytes "):
                    return int(float(raw.split()[1]))
    except Exception:
        pass
    return 0


def sample_pid_memory_bytes(pid: int | None, metrics_url: str | None = None) -> int:
    if pid:
        fp = _darwin_phys_footprint_bytes(pid)
        if fp > 0:
            return fp
        try:
            out = subprocess.check_output(
                ["ps", "-o", "rss=", "-p", str(pid)],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            if out:
                return int(out) * 1024
        except Exception:
            pass
    if metrics_url:
        return _metrics_phys_footprint_bytes(metrics_url)
    return 0


class RssSampler:
    """Background thread sampling peak physical footprint (in GB) of a target server."""

    def __init__(self, pid: int | None, interval_s: float = 0.25, metrics_url: str | None = None) -> None:
        self.pid = pid
        self.metrics_url = metrics_url
        self.interval_s = interval_s
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self.pid and not self.metrics_url:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            val = sample_pid_memory_bytes(self.pid, self.metrics_url)
            if val > self.peak_bytes:
                self.peak_bytes = val
            self._stop.wait(self.interval_s)

    def stop(self) -> float:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        return round(self.peak_bytes / (1024 ** 3), 2)


def detect_hardware() -> dict[str, str]:
    chip = platform.processor() or platform.machine()
    mem_gb = "unknown"
    if sys.platform == "darwin":
        try:
            chip = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
        except Exception:
            pass
        try:
            mem_bytes = int(
                subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
            )
            mem_gb = f"{mem_bytes // (1024 ** 3)} GB"
        except Exception:
            pass
    return {"chip": chip, "memory": mem_gb, "os": platform.platform()}


def parse_pi_json_stream(stdout_text: str) -> tuple[int, int, int, int, dict[str, int]]:
    """Parse `pi --mode json` NDJSON events into turns, tool calls, and token counts."""
    turns = 0
    tool_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    tool_breakdown: dict[str, int] = {}

    for raw_line in stdout_text.splitlines():
        line = raw_line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue

        ev_type = ev.get("type", "")
        if ev_type == "turn_end":
            turns += 1
            msg = ev.get("message") or {}
            usage = msg.get("usage") or {}
            prompt_tokens += int(usage.get("input", 0) or usage.get("promptTokens", 0) or 0)
            completion_tokens += int(
                usage.get("output", 0) or usage.get("completionTokens", 0) or 0
            )
        elif ev_type == "tool_execution_start":
            tool_calls += 1
            tname = str(ev.get("toolName") or ev.get("name") or "unknown")
            tool_breakdown[tname] = tool_breakdown.get(tname, 0) + 1
        elif ev_type == "message_end":
            msg = ev.get("message") or {}
            if msg.get("role") == "assistant" and turns == 0:
                usage = msg.get("usage") or {}
                if usage:
                    prompt_tokens += int(usage.get("input", 0) or 0)
                    completion_tokens += int(usage.get("output", 0) or 0)

    return turns, tool_calls, prompt_tokens, completion_tokens, tool_breakdown


def parse_codex_json_stream(stdout_text: str) -> tuple[int, int, int, int, dict[str, int]]:
    """Parse `codex exec --json` JSONL events into turns, tool calls, and token counts."""
    turns = 0
    tool_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    tool_breakdown: dict[str, int] = {}

    for raw_line in stdout_text.splitlines():
        line = raw_line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue

        ev_type = ev.get("type", "")
        if ev_type == "turn.completed":
            turns += 1
            usage = ev.get("usage") or {}
            prompt_tokens += int(usage.get("input_tokens", 0) or 0)
            completion_tokens += int(usage.get("output_tokens", 0) or 0)
        elif ev_type == "item.started":
            item = ev.get("item") or {}
            itype = str(item.get("type") or "")
            if itype in ("command_execution", "mcp_tool_call", "file_change", "tool_call"):
                tool_calls += 1
                tool_breakdown[itype] = tool_breakdown.get(itype, 0) + 1

    return turns, tool_calls, prompt_tokens, completion_tokens, tool_breakdown


def run_single_task(
    task: TaskSpec,
    harness: str,
    agent_dir: Path,
    base_url: str,
    model_id: str,
    thinking: str,
    raw_dir: Path,
    task_timeout_override: int = 0,
) -> TaskResult:
    timeout_s = task_timeout_override if task_timeout_override > 0 else task.timeout_s
    workdir = Path(tempfile.mkdtemp(prefix=f"{harness}-bench-{task.id}-"))
    try:
        for rel_path, content in task.files.items():
            full = workdir / rel_path
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(content, encoding="utf-8")

        env = os.environ.copy()
        if harness == "pi":
            env["PI_CODING_AGENT_DIR"] = str(agent_dir)
            env["PI_OFFLINE"] = "1"
            env["PI_TELEMETRY"] = "0"
            cmd = [
                "pi",
                "--provider",
                "bench",
                "--model",
                model_id,
                "--thinking",
                thinking,
                "--mode",
                "json",
                "--no-session",
                "--no-extensions",
                "--no-mcp",
                "--no-skills",
                "--no-context-files",
                "--offline",
                "-p",
                task.prompt,
            ]
        else:
            env["OPENAI_API_KEY"] = "dummy"
            cmd = [
                "codex",
                "exec",
                "--json",
                "--ephemeral",
                "--skip-git-repo-check",
                "--ignore-user-config",
                "--dangerously-bypass-approvals-and-sandbox",
                "-m",
                model_id,
                "-c",
                'model_provider="bench"',
                "-c",
                'model_providers.bench.name="dmlx"',
                "-c",
                f'model_providers.bench.base_url="{base_url}"',
                "-c",
                'model_providers.bench.wire_api="responses"',
                "-c",
                "model_providers.bench.stream_idle_timeout_ms=900000",
                "-c",
                "model_context_window=131072",
                task.prompt,
            ]

        t0 = time.perf_counter()
        error = ""
        try:
            proc = subprocess.run(
                cmd,
                cwd=workdir,
                env=env,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=timeout_s,
            )
            pi_rc = proc.returncode
            stdout_text = proc.stdout
            stderr_text = proc.stderr
        except subprocess.TimeoutExpired as exc:
            pi_rc = 124
            raw_out = exc.stdout or b""
            raw_err = exc.stderr or b""
            stdout_text = raw_out.decode("utf-8", errors="replace") if isinstance(raw_out, bytes) else raw_out
            stderr_text = raw_err.decode("utf-8", errors="replace") if isinstance(raw_err, bytes) else raw_err
            error = f"timeout after {timeout_s}s"
        wall_s = time.perf_counter() - t0

        (raw_dir / f"{task.id}.{harness}.jsonl").write_text(stdout_text, encoding="utf-8")
        if stderr_text:
            (raw_dir / f"{task.id}.{harness}.stderr.txt").write_text(stderr_text, encoding="utf-8")

        if harness == "pi":
            turns, tool_calls, prompt_tok, comp_tok, breakdown = parse_pi_json_stream(stdout_text)
        else:
            turns, tool_calls, prompt_tok, comp_tok, breakdown = parse_codex_json_stream(stdout_text)

        # Independent verification outside the agent.
        verify = subprocess.run(
            task.verify_cmd,
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=30,
        )
        (raw_dir / f"{task.id}.verify.txt").write_text(
            verify.stdout + "\n" + verify.stderr, encoding="utf-8"
        )
        passed = verify.returncode == 0
        eff_tps = round(comp_tok / wall_s, 2) if wall_s > 0 and comp_tok > 0 else 0.0

        return TaskResult(
            task_id=task.id,
            title=task.title,
            passed=passed,
            wall_time_s=round(wall_s, 2),
            turns=turns,
            tool_calls=tool_calls,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            effective_tok_s=eff_tps,
            pi_exit_code=pi_rc,
            verify_exit_code=verify.returncode,
            error=error,
            tool_breakdown=breakdown,
        )
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def render_scorecard(report: dict[str, Any]) -> str:
    hw = report["hardware"]
    s = report["summary"]
    harness = report.get("harness", "pi")
    title = f"dmlx × {harness} Coding Agent Benchmark"
    lines = [
        "╭──────────────────────────────────────────────────────────────────╮",
        f"│  {title:<64}│",
        "├──────────────────────────────────────────────────────────────────┤",
        f"│  Backend  : {report['label']:<52} │",
        f"│  Model    : {report['model']:<52} │",
        f"│  Hardware : {(hw['chip'] + ' · ' + hw['memory']):<52} │",
        "├──────────────────────────────────────────────────────────────────┤",
        f"│  Pass Rate     : {s['passed']}/{s['total']} ({s['pass_rate_pct']:.1f}%)"
        + " " * max(1, 39 - len(f"{s['passed']}/{s['total']} ({s['pass_rate_pct']:.1f}%)"))
        + "│",
        f"│  Total Time    : {s['total_wall_time_s']:.2f}s  (avg {s['avg_wall_time_s']:.2f}s/task)"
        + " " * max(1, 39 - len(f"{s['total_wall_time_s']:.2f}s  (avg {s['avg_wall_time_s']:.2f}s/task)"))
        + "│",
        f"│  Agent Activity: {s['total_turns']} turns · {s['total_tool_calls']} tool calls"
        + " " * max(1, 39 - len(f"{s['total_turns']} turns · {s['total_tool_calls']} tool calls"))
        + "│",
        f"│  Peak RSS      : {s['peak_rss_gb']:.2f} GB   |   API Cost: $0.00 (100% local)"
        + " " * max(1, 39 - len(f"{s['peak_rss_gb']:.2f} GB   |   API Cost: $0.00 (100% local)"))
        + "│",
        "╰──────────────────────────────────────────────────────────────────╯",
    ]
    return "\n".join(lines)


def compare_reports(paths: list[Path]) -> None:
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    print("| Harness | Backend | Model | Pass Rate | Total Wall Time | Turns | Tool Calls | Peak RSS |")
    print("|---|---|---|---:|---:|---:|---:|---:|")
    for r in reports:
        s = r["summary"]
        rss = f"{s['peak_rss_gb']:.2f} GB" if s["peak_rss_gb"] > 0 else "n/a"
        print(
            f"| `{r.get('harness', 'pi')}` | {r['label']} | `{r['model']}` | {s['passed']}/{s['total']} ({s['pass_rate_pct']:.0f}%) "
            f"| **{s['total_wall_time_s']:.2f}s** | {s['total_turns']} | {s['total_tool_calls']} | {rss} |"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Run reproducible pi/codex end-to-end coding-agent benchmarks.")
    ap.add_argument("--harness", default="pi", choices=["pi", "codex"], help="Agent harness CLI to drive")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible /v1 URL")
    ap.add_argument("--model", default="qwen4-35b-a3b-4bit", help="Model ID served by backend")
    ap.add_argument("--label", default="dmlx", help="Human-readable backend label for reports")
    ap.add_argument("--thinking", default="off", choices=["off", "minimal", "low", "medium", "high"])
    ap.add_argument("--server-pid", type=int, default=None, help="Optional server PID for Peak RSS sampling")
    ap.add_argument("--tasks", nargs="*", help="Subset of task IDs to run (default: all 4)")
    ap.add_argument("--task-timeout", type=int, default=0, help="Per-task timeout in seconds (0 uses task default 180s)")
    ap.add_argument("--out-dir", default=None, help="Output directory for report.json and raw logs")
    ap.add_argument("--compare", nargs="+", type=Path, help="Render Markdown comparison table from report.json files")
    args = ap.parse_args()

    if args.compare:
        compare_reports(args.compare)
        return 0

    if shutil.which(args.harness) is None:
        print(f"ERROR: `{args.harness}` CLI not found in PATH.", file=sys.stderr)
        return 1

    selected = TASKS
    if args.tasks:
        wanted = set(args.tasks)
        selected = [t for t in TASKS if t.id in wanted]
        if not selected:
            print(f"ERROR: No matching tasks in {args.tasks}. Available: {[t.id for t in TASKS]}", file=sys.stderr)
            return 1

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else Path("artifacts") / f"{args.harness}_agent_bench_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Isolated PI_CODING_AGENT_DIR so benchmarks never touch ~/.pi/agent/models.json.
    agent_dir = Path(tempfile.mkdtemp(prefix="pi-agent-cfg-"))
    try:
        models_cfg = {
            "providers": {
                "bench": {
                    "baseUrl": args.base_url,
                    "api": "openai-completions",
                    "apiKey": "dummy",
                    "models": [
                        {
                            "id": args.model,
                            "name": args.model,
                            "contextWindow": 131072,
                            "maxTokens": 16384,
                        }
                    ],
                }
            }
        }
        (agent_dir / "models.json").write_text(json.dumps(models_cfg, indent=2), encoding="utf-8")

        metrics_url = f"{args.base_url.rstrip('/')}/metrics" if args.base_url else None
        sampler = RssSampler(args.server_pid, metrics_url=metrics_url)
        sampler.start()
        results: list[TaskResult] = []
        for task in selected:
            print(f"==> [{args.harness}] Running [{task.id}] {task.title} ...", flush=True)
            res = run_single_task(
                task,
                args.harness,
                agent_dir,
                args.base_url,
                args.model,
                args.thinking,
                out_dir,
                task_timeout_override=args.task_timeout,
            )
            status = "PASS" if res.passed else "FAIL"
            print(
                f"    {status} | {res.wall_time_s:.2f}s | turns={res.turns} "
                f"| tools={res.tool_calls} ({res.tool_breakdown}) "
                f"| tok={res.prompt_tokens}->{res.completion_tokens}",
                flush=True,
            )
            results.append(res)
        peak_rss_gb = sampler.stop()
    finally:
        shutil.rmtree(agent_dir, ignore_errors=True)

    passed_n = sum(1 for r in results if r.passed)
    total_wall = round(sum(r.wall_time_s for r in results), 2)
    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "harness": args.harness,
        "label": args.label,
        "base_url": args.base_url,
        "model": args.model,
        "thinking": args.thinking,
        "hardware": detect_hardware(),
        "summary": {
            "passed": passed_n,
            "total": len(results),
            "pass_rate_pct": round(100.0 * passed_n / len(results), 1),
            "total_wall_time_s": total_wall,
            "avg_wall_time_s": round(total_wall / len(results), 2),
            "total_turns": sum(r.turns for r in results),
            "total_tool_calls": sum(r.tool_calls for r in results),
            "total_prompt_tokens": sum(r.prompt_tokens for r in results),
            "total_completion_tokens": sum(r.completion_tokens for r in results),
            "peak_rss_gb": peak_rss_gb,
        },
        "tasks": [asdict(r) for r in results],
    }

    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    scorecard = render_scorecard(report)
    (out_dir / "scorecard.txt").write_text(scorecard + "\n", encoding="utf-8")

    print("\n" + scorecard)
    print(f"\nReport saved to: {report_path}")
    return 0 if passed_n == len(results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
