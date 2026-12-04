#!/usr/bin/env python3
"""Unified HTTP/SSE benchmark harness for Qwen4-35B-A3B across engines.

Measures prefill tok/s (cold/warm), client-observed decode tok/s, end-to-end
client tok/s, TTFT, ITL (p50/p95), and server RSS / system swap with an
automatic OOM guard. Uses Python stdlib only.
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def get_process_rss_gb(pid: int | None) -> float | None:
    if not pid:
        return None
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(pid)], text=True, stderr=subprocess.DEVNULL
        ).strip()
        return round(int(out) / (1024 * 1024), 3) if out else None
    except Exception:
        return None


def get_swap_used_mb() -> float | None:
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
        m = re.search(r"used\s*=\s*([0-9.]+)M", out)
        return float(m.group(1)) if m else None
    except Exception:
        return None


def make_long_text(target_tokens: int, seed_tag: str) -> str:
    # ~1.3 tokens per word on technical English prose; calibrate conservatively.
    paragraphs = [
        f"[{seed_tag}] In distributed storage systems, write-ahead logging ensures durability by appending state transitions sequentially before mutating in-place index structures. Checkpointing bounds recovery time by flushing dirty pages and recording a consistent LSN.",
        f"[{seed_tag}] Modern Apple Silicon unified memory architectures share a single physical memory controller between CPU performance cores, GPU shader arrays, and DMA engines. Bandwidth saturation occurs when concurrent readers exceed the fabric ceiling.",
        f"[{seed_tag}] Sparse attention mechanisms partition historical keys into fixed-size blocks and compute a lightweight dot-product relevance score per block. Only the highest-scoring blocks and the incomplete trailing window participate in scaled dot-product attention.",
        f"[{seed_tag}] Speculative decoding accelerates autoregressive generation by proposing multiple candidate tokens with a lightweight drafter and verifying them in parallel against the target model, rolling back recurrent and key-value states to the longest accepted prefix.",
    ]
    # Each paragraph is roughly 45 tokens.
    n_reps = max(1, target_tokens // 45)
    parts = [f"Section {i:04d}: " + paragraphs[i % len(paragraphs)] for i in range(n_reps)]
    return "\n".join(parts)


def build_scenarios() -> dict[str, dict]:
    long_2k = make_long_text(1950, "CTX2K")
    long_8k = make_long_text(7900, "CTX8K")
    long_16k = make_long_text(15800, "CTX16K")
    return {
        "short_code": {
            "category": "code",
            "max_tokens": 256,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Write a clean, self-contained Python implementation of an LRU cache "
                        "using a doubly linked list and a hash map (no OrderedDict), with "
                        "O(1) get/put and brief docstrings."
                    ),
                }
            ],
        },
        "short_math": {
            "category": "math",
            "max_tokens": 256,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Prove that for every integer n >= 1, the sum of the first n odd "
                        "positive integers equals n^2, and then compute the sum of all odd "
                        "integers between 101 and 999 inclusive. Show concise steps."
                    ),
                }
            ],
        },
        "short_prose": {
            "category": "prose",
            "max_tokens": 256,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Explain in clear, structured prose how HTTP/2 multiplexing differs "
                        "from HTTP/1.1 pipelining, and why head-of-line blocking still occurs "
                        "at the TCP layer."
                    ),
                }
            ],
        },
        "prefill_2k": {
            "category": "prefill_2k",
            "max_tokens": 64,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Read the following technical notes carefully and summarize the four "
                        "core topics in 4 short bullet points.\n\n" + long_2k
                    ),
                }
            ],
        },
        "prefill_8k": {
            "category": "prefill_8k",
            "max_tokens": 64,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Read the following technical notes carefully and summarize the four "
                        "core topics in 4 short bullet points.\n\n" + long_8k
                    ),
                }
            ],
        },
        "warm_8k": {
            "category": "warm_8k",
            "max_tokens": 64,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Read the following technical notes carefully and summarize the four "
                        "core topics in 4 short bullet points.\n\n" + long_8k
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        "- Write-ahead logging and checkpointing\n"
                        "- Unified memory bandwidth sharing\n"
                        "- Block-sparse attention scoring\n"
                        "- Speculative decoding with rollback"
                    ),
                },
                {
                    "role": "user",
                    "content": "Now give a 1-sentence synthesis connecting all four topics.",
                },
            ],
        },
        "prefill_16k": {
            "category": "prefill_16k",
            "max_tokens": 64,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Read the following technical notes carefully and list the four "
                        "topics in one sentence.\n\n" + long_16k
                    ),
                }
            ],
        },
    }


def run_sse_request(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    timeout_s: float,
) -> dict:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )

    t_start = time.perf_counter()
    t_first = None
    t_last = None
    chunk_times: list[float] = []
    usage: dict = {}
    timings: dict = {}
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason = None

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue

            now = time.perf_counter()
            if isinstance(obj.get("usage"), dict):
                usage = obj["usage"]
            if isinstance(obj.get("timings"), dict):
                timings = obj["timings"]

            choices = obj.get("choices") or []
            if choices:
                ch = choices[0]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                c_txt = delta.get("content") or ""
                r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if c_txt or r_txt:
                    if t_first is None:
                        t_first = now
                    t_last = now
                    chunk_times.append(now)
                    if c_txt:
                        content_parts.append(c_txt)
                    if r_txt:
                        reasoning_parts.append(r_txt)

    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end
    if t_last is None:
        t_last = t_end

    ttft_s = t_first - t_start
    decode_s = max(1e-9, t_last - t_first)
    total_s = max(1e-9, t_end - t_start)

    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens") or len(chunk_times)
    itls_ms = [
        (chunk_times[i] - chunk_times[i - 1]) * 1000.0
        for i in range(1, len(chunk_times))
    ]

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "chunk_count": len(chunk_times),
        "finish_reason": finish_reason,
        "ttft_s": round(ttft_s, 4),
        "decode_s": round(decode_s, 4),
        "total_s": round(total_s, 4),
        "prefill_tok_s": (
            round(prompt_tokens / ttft_s, 2) if (prompt_tokens and ttft_s > 0) else None
        ),
        "client_decode_tok_s": (
            round((completion_tokens - 1) / decode_s, 2)
            if completion_tokens > 1
            else None
        ),
        "client_e2e_tok_s": (
            round(completion_tokens / total_s, 2) if completion_tokens > 0 else None
        ),
        "itl_med_ms": round(statistics.median(itls_ms), 2) if itls_ms else None,
        "itl_p95_ms": (
            round(sorted(itls_ms)[int(0.95 * (len(itls_ms) - 1))], 2)
            if itls_ms
            else None
        ),
        "usage": usage,
        "server_timings": timings,
        "preview": ("".join(reasoning_parts)[:80] + " | " + "".join(content_parts)[:120]).strip(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine-name", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--server-pid", type=int, default=None)
    ap.add_argument("--max-rss-gb", type=float, default=35.0)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--warmup", action="store_true", default=True)
    ap.add_argument(
        "--scenarios",
        default="short_code,short_math,short_prose,prefill_2k,prefill_8k,warm_8k",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_scenarios = build_scenarios()
    chosen = [s.strip() for s in args.scenarios.split(",") if s.strip()]

    # Tiny warmup to exclude one-time shader / graph compilation from first scenario.
    if args.warmup:
        print(f"[{args.engine_name}] warmup...", flush=True)
        try:
            run_sse_request(
                args.base_url,
                args.model,
                [{"role": "user", "content": "Reply with OK."}],
                max_tokens=8,
                temperature=0.0,
                timeout_s=args.timeout,
            )
        except Exception as e:
            print(f"[{args.engine_name}] warmup failed: {e}", file=sys.stderr)
            return 1

    results: dict[str, dict] = {}
    for name in chosen:
        if name not in all_scenarios:
            print(f"Unknown scenario: {name}", file=sys.stderr)
            continue
        rss_before = get_process_rss_gb(args.server_pid)
        swap_before = get_swap_used_mb()
        if rss_before is not None and rss_before > args.max_rss_gb:
            msg = f"OOM guard tripped before {name}: RSS {rss_before:.2f} GB > {args.max_rss_gb:.2f} GB"
            print(f"[{args.engine_name}] {msg}", flush=True)
            results[name] = {"skipped": True, "reason": msg, "rss_before_gb": rss_before}
            break

        sc = all_scenarios[name]
        print(
            f"[{args.engine_name}] running {name} (rss={rss_before}GB swap={swap_before}MB)...",
            flush=True,
        )
        try:
            r = run_sse_request(
                args.base_url,
                args.model,
                sc["messages"],
                max_tokens=sc["max_tokens"],
                temperature=args.temperature,
                timeout_s=args.timeout,
            )
            r["rss_before_gb"] = rss_before
            r["rss_after_gb"] = get_process_rss_gb(args.server_pid)
            r["swap_before_mb"] = swap_before
            r["swap_after_mb"] = get_swap_used_mb()
            results[name] = r
            print(
                f"  -> ptok={r['prompt_tokens']} ctok={r['completion_tokens']} "
                f"ttft={r['ttft_s']}s prefill={r['prefill_tok_s']}tok/s "
                f"decode={r['client_decode_tok_s']}tok/s e2e={r['client_e2e_tok_s']}tok/s "
                f"itl_p50={r['itl_med_ms']}ms rss={r['rss_after_gb']}GB",
                flush=True,
            )
        except Exception as e:
            print(f"  -> ERROR in {name}: {e}", file=sys.stderr)
            results[name] = {
                "error": str(e),
                "rss_after_gb": get_process_rss_gb(args.server_pid),
                "swap_after_mb": get_swap_used_mb(),
            }

    payload = {
        "engine": args.engine_name,
        "model": args.model,
        "base_url": args.base_url,
        "temperature": args.temperature,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "results": results,
    }
    out_path = out_dir / f"{args.engine_name}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(f"[{args.engine_name}] saved -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
