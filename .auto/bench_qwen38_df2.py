#!/usr/bin/env python3
"""Deterministic OpenAI-compatible benchmark harness for Qwen3.8-27B-4bit + DFlash2.

Works identically across dmlx, TensorFold, mlx-serve, oMLX, and Splash.
Measures pure decode tok/s, TTFT, E2E tok/s, peak RSS, and (for dmlx) per-round
draft/verify/accept/commit breakdown from server stderr logs.
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_realistic_context(target_chars: int) -> str:
    """Build a deterministic, realistic technical context from repo files."""
    sources = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "src" / "speculative.zig",
        REPO_ROOT / "src" / "engine" / "prefix_cache.zig",
        REPO_ROOT / "src" / "engine" / "request_state.zig",
        REPO_ROOT / "src" / "engine" / "stop_matcher.zig",
        REPO_ROOT / "src" / "engine" / "content_class.zig",
    ]
    chunks: list[str] = []
    total = 0
    for p in sources:
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        header = f"\n--- FILE: {p.relative_to(REPO_ROOT)} ---\n"
        piece = header + text
        remaining = target_chars - total
        if remaining <= 0:
            break
        if len(piece) > remaining:
            chunks.append(piece[:remaining])
            total += remaining
            break
        chunks.append(piece)
        total += len(piece)
    return "".join(chunks)


def build_cases(mode: str) -> list[dict]:
    ctx_2k = _load_realistic_context(7600)   # ~2000 tokens
    ctx_8k = _load_realistic_context(31000)  # ~8000 tokens

    all_cases = [
        {
            "id": "short_greedy",
            "core": True,
            "temperature": 0.0,
            "seed": 42,
            "thinking": False,
            "max_tokens": 256,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Write a clean, self-contained Python implementation of a lock-free-style "
                        "ring buffer with overwrite-oldest semantics, batch push/pop, and type hints. "
                        "Keep explanations concise and include usage examples."
                    ),
                }
            ],
        },
        {
            "id": "short_sampled",
            "core": True,
            "temperature": 0.8,
            "seed": 42,
            "thinking": True,
            "max_tokens": 256,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Compare tree-based speculative decoding with chain-based speculative decoding "
                        "on Apple Silicon unified memory. Explain the bandwidth vs acceptance tradeoff "
                        "and when tree verification wins."
                    ),
                }
            ],
        },
        {
            "id": "ctx2k_greedy",
            "core": True,
            "temperature": 0.0,
            "seed": 42,
            "thinking": False,
            "max_tokens": 256,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Review the following repository excerpts and list the 5 most concrete "
                        "performance bottlenecks or architectural invariants you observe, citing exact "
                        "file names and symbols:\n" + ctx_2k
                    ),
                }
            ],
        },
        {
            "id": "ctx2k_sampled",
            "core": False,
            "temperature": 0.8,
            "seed": 42,
            "thinking": True,
            "max_tokens": 256,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Based on the following repository excerpts, propose a concrete refactor plan "
                        "to reduce per-round allocation overhead while preserving exact speculative "
                        "acceptance semantics:\n" + ctx_2k
                    ),
                }
            ],
        },
        {
            "id": "ctx8k_greedy",
            "core": False,
            "temperature": 0.0,
            "seed": 42,
            "thinking": False,
            "max_tokens": 256,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Summarize the key modules, data structures, and design constraints in the "
                        "following codebase excerpt as a structured engineering brief:\n" + ctx_8k
                    ),
                }
            ],
        },
        {
            "id": "ctx8k_sampled",
            "core": True,
            "temperature": 0.8,
            "seed": 42,
            "thinking": True,
            "max_tokens": 256,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Analyze the following codebase excerpt and identify the top 3 subtle edge "
                        "cases around KV cache rollback, prefix snapshots, or streaming stop detection, "
                        "explaining how to test each one:\n" + ctx_8k
                    ),
                }
            ],
        },
    ]

    if mode == "core":
        return [c for c in all_cases if c["core"]]
    return all_cases


def _tree_rss_kb(root_pid: int) -> int:
    try:
        out = subprocess.check_output(
            ["ps", "-axo", "pid=,ppid=,rss="],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return 0
    children: dict[int, list[int]] = {}
    rss_map: dict[int, int] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        try:
            pid, ppid, rss = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        rss_map[pid] = rss
        children.setdefault(ppid, []).append(pid)
    if root_pid not in rss_map:
        return 0
    total = 0
    stack = [root_pid]
    seen = set()
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        total += rss_map.get(p, 0)
        stack.extend(children.get(p, []))
    return total


class RssMonitor:
    def __init__(self, pid: int | None) -> None:
        self.pid = pid
        self.peak_kb = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self.pid:
            return
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        assert self.pid is not None
        while not self._stop.is_set():
            kb = _tree_rss_kb(self.pid)
            if kb > self.peak_kb:
                self.peak_kb = kb
            self._stop.wait(0.4)

    def stop(self) -> float:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self.pid:
            kb = _tree_rss_kb(self.pid)
            if kb > self.peak_kb:
                self.peak_kb = kb
        return self.peak_kb / (1024.0 * 1024.0)


def stream_chat_request(
    base_url: str,
    model: str,
    case: dict,
    timeout_s: float = 180.0,
    thinking_style: str = "chat_template_kwargs",
) -> dict:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    body: dict = {
        "model": model,
        "messages": case["messages"],
        "max_tokens": case["max_tokens"],
        "temperature": case["temperature"],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if case["temperature"] > 0:
        body["seed"] = case["seed"]
        body["top_p"] = 0.95
    if thinking_style == "chat_template_kwargs":
        body["chat_template_kwargs"] = {"enable_thinking": bool(case["thinking"])}
    elif thinking_style == "reasoning_effort":
        body["reasoning_effort"] = "medium" if case["thinking"] else "none"
    elif thinking_style == "both":
        body["chat_template_kwargs"] = {"enable_thinking": bool(case["thinking"])}

    payload = json.dumps(body).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    t_start = time.perf_counter()
    t_first: float | None = None
    chunks_with_delta = 0
    prompt_tokens = 0
    completion_tokens = 0
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason = None

    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=payload,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"HTTP {resp.status}: {err_body}")

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            usage = obj.get("usage")
            if isinstance(usage, dict):
                if usage.get("prompt_tokens") is not None:
                    prompt_tokens = int(usage["prompt_tokens"])
                if usage.get("completion_tokens") is not None:
                    completion_tokens = int(usage["completion_tokens"])
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                content = delta.get("content") or ""
                reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if content or reasoning:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks_with_delta += 1
                    if content:
                        text_parts.append(content)
                    if reasoning:
                        reasoning_parts.append(reasoning)
        t_end = time.perf_counter()
    finally:
        conn.close()

    if completion_tokens == 0:
        completion_tokens = chunks_with_delta
    if t_first is None:
        t_first = t_end

    ttft_ms = (t_first - t_start) * 1000.0
    decode_s = max(t_end - t_first, 1e-6)
    e2e_s = max(t_end - t_start, 1e-6)
    decode_tok_s = max(completion_tokens - 1, 1) / decode_s
    e2e_tok_s = completion_tokens / e2e_s

    return {
        "id": case["id"],
        "temperature": case["temperature"],
        "thinking": case["thinking"],
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_ms": round(ttft_ms, 1),
        "decode_s": round(decode_s, 3),
        "decode_tok_s": round(decode_tok_s, 2),
        "e2e_tok_s": round(e2e_tok_s, 2),
        "finish_reason": finish_reason,
        "text": "".join(text_parts),
        "reasoning": "".join(reasoning_parts),
    }


def parse_dmlx_log(log_path: str | None) -> dict:
    if not log_path or not os.path.exists(log_path):
        return {}
    text = Path(log_path).read_text(encoding="utf-8", errors="ignore")
    # Match: [Engine] MTP request 2: acceptance 50.1% (192/383 drafts); ms/round draft=20.4 verify=81.2 accept=24.1 commit=0.8
    pat = re.compile(
        r"MTP request (\d+): acceptance ([0-9.]+)% \((\d+)/(\d+) drafts\); "
        r"ms/round draft=([0-9.]+) verify=([0-9.]+) accept=([0-9.]+) commit=([0-9.]+)"
    )
    rows = pat.findall(text)
    if not rows:
        return {}
    # Skip warmup request (first entry if more than 1)
    used = rows[1:] if len(rows) > 1 else rows
    drafts = [float(r[4]) for r in used]
    verifies = [float(r[5]) for r in used]
    accepts = [float(r[6]) for r in used]
    commits = [float(r[7]) for r in used]
    acc_pcts = [float(r[1]) for r in used]
    # Also compute emit/v from tree or accepted/rounds if available
    tree_pat = re.compile(r"MTP tree: rounds=(\d+) nodes/round=([0-9.]+) E\[t\]=([0-9.]+)")
    tree_rows = tree_pat.findall(text)
    avg_et = 0.0
    if tree_rows:
        used_t = tree_rows[1:] if len(tree_rows) > 1 else tree_rows
        avg_et = sum(float(r[2]) for r in used_t) / len(used_t)
    else:
        # Approximate E[t] for depth 7 chain: 1 + 7 * acc_rate
        # Actually better: parse accepted / drafts * 7 + 1 as rough proxy if rounds unavailable
        avg_et = 1.0 + 7.0 * (sum(acc_pcts) / len(acc_pcts) / 100.0)
    return {
        "draft_ms": round(sum(drafts) / len(drafts), 2),
        "verify_ms": round(sum(verifies) / len(verifies), 2),
        "accept_ms": round(sum(accepts) / len(accepts), 2),
        "commit_ms": round(sum(commits) / len(commits), 2),
        "accept_pct": round(sum(acc_pcts) / len(acc_pcts), 1),
        "emit_per_verify": round(avg_et, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["core", "full"], default="core")
    ap.add_argument("--pid", type=int, default=0)
    ap.add_argument("--dmlx-log", default="")
    ap.add_argument("--thinking-style", default="chat_template_kwargs")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--emit-metrics", action="store_true")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--check-golden", default="")
    ap.add_argument("--save-golden", default="")
    args = ap.parse_args()

    cases = build_cases(args.mode)
    mon = RssMonitor(args.pid if args.pid > 0 else None)
    mon.start()

    if not args.no_warmup:
        warmup_case = {
            "id": "warmup",
            "temperature": 0.0,
            "seed": 42,
            "thinking": False,
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "Say hello in five words."}],
        }
        _ = stream_chat_request(args.url, args.model, warmup_case, thinking_style=args.thinking_style)

    results = []
    for c in cases:
        print(f"TIMING start {c['id']}", flush=True)
        r = stream_chat_request(args.url, args.model, c, thinking_style=args.thinking_style)
        print(f"TIMING end {c['id']}", flush=True)
        results.append(r)
        print(
            f"[{r['id']}] prompt={r['prompt_tokens']} comp={r['completion_tokens']} "
            f"ttft={r['ttft_ms']:.1f}ms decode={r['decode_tok_s']:.2f} tok/s "
            f"e2e={r['e2e_tok_s']:.2f} tok/s finish={r['finish_reason']}",
            file=sys.stderr,
            flush=True,
        )

    peak_rss_gb = round(mon.stop(), 2)
    by_id = {r["id"]: r for r in results}

    # Geometric mean over core 4 cases (or all cases in results)
    core_ids = ["short_greedy", "short_sampled", "ctx2k_greedy", "ctx8k_sampled"]
    core_speeds = [by_id[i]["decode_tok_s"] for i in core_ids if i in by_id and by_id[i]["decode_tok_s"] > 0]
    gmean_core = math.exp(sum(math.log(x) for x in core_speeds) / len(core_speeds)) if core_speeds else 0.0

    all_speeds = [r["decode_tok_s"] for r in results if r["decode_tok_s"] > 0]
    gmean_all = math.exp(sum(math.log(x) for x in all_speeds) / len(all_speeds)) if all_speeds else 0.0

    dmlx_stats = parse_dmlx_log(args.dmlx_log)

    summary = {
        "mode": args.mode,
        "model": args.model,
        "decode_tok_s": round(gmean_core, 2),
        "decode_all_gmean_tok_s": round(gmean_all, 2),
        "peak_rss_gb": peak_rss_gb,
        "dmlx_stats": dmlx_stats,
        "cases": results,
    }

    if args.save_golden:
        golden = {
            r["id"]: {"text": r["text"], "reasoning": r["reasoning"], "completion_tokens": r["completion_tokens"]}
            for r in results
            if r["temperature"] == 0.0
        }
        Path(args.save_golden).write_text(json.dumps(golden, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.check_golden:
        golden = json.loads(Path(args.check_golden).read_text(encoding="utf-8"))
        mismatches = []
        for cid, g in golden.items():
            if cid not in by_id:
                continue
            got = by_id[cid]["text"]
            exp = g["text"]
            if got != exp:
                # Find first divergence index
                idx = 0
                while idx < len(got) and idx < len(exp) and got[idx] == exp[idx]:
                    idx += 1
                mismatches.append(
                    f"{cid}: diverged at char {idx} (got len={len(got)}, exp len={len(exp)})\n"
                    f"  got: {got[max(0, idx-30):idx+60]!r}\n"
                    f"  exp: {exp[max(0, idx-30):idx+60]!r}"
                )
        if mismatches:
            print("GOLDEN MISMATCH:\n" + "\n".join(mismatches), file=sys.stderr)
            return 2

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.emit_metrics:
        print(f"METRIC decode_tok_s={summary['decode_tok_s']:.2f}")
        for cid in ["short_greedy", "short_sampled", "ctx2k_greedy", "ctx2k_sampled", "ctx8k_greedy", "ctx8k_sampled"]:
            if cid in by_id:
                print(f"METRIC {cid}_tok_s={by_id[cid]['decode_tok_s']:.2f}")
                print(f"METRIC {cid}_ttft_ms={by_id[cid]['ttft_ms']:.1f}")
        print(f"METRIC peak_rss_gb={peak_rss_gb:.2f}")
        for k in ["draft_ms", "verify_ms", "accept_ms", "commit_ms", "accept_pct", "emit_per_verify"]:
            if k in dmlx_stats:
                print(f"METRIC {k}={dmlx_stats[k]}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
