#!/usr/bin/env python3
"""
Unified Zero-MLX regression gate for local flagship models.

Enforces three invariants sequentially (strictly one `dmlx serve` process at a
time to avoid unified-memory OOM):
  1. Greedy determinism (`SELF=True`): 3 consecutive short-context runs match
     byte-for-byte.
  2. Multi-length Prefill & Decode throughput (~2.5K and ~10K tokens).
  3. Long-context decode retention: `p8k_dec / short_dec >= --min-retention`
     (catches missing GQA KV sharing or missing FlashDecoding Split-K).

Usage:
  caffeinate -i python3 scripts/verify_native_matrix.py
  caffeinate -i python3 scripts/verify_native_matrix.py --models Qwen3-Omni-30B-A3B-Instruct-4bit inkling-2-mini-4bit
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

DEFAULT_MODELS = [
    "qwen4-35b-a3b-4bit",
    "qwen3.8-27b-4bit",
    "inkling-2-mini-4bit",
    "Qwen3-Omni-30B-A3B-Instruct-4bit",
    "gemma-4-31b-it-4bit",
]

SHORT_PROMPT = (
    "Write a concise C99 function that computes the CRC32 checksum of a byte buffer "
    "using the standard IEEE 802.3 polynomial 0xEDB88320, with a small test in main()."
)


def make_long_prompt(reps: int, tag: str) -> str:
    unit = (
        f"[{tag}] System telemetry record: service=dmlx-gateway shard=alpha-07 "
        "latency_p50=11.4ms latency_p99=38.2ms kv_cache_hit_ratio=0.942 "
        "active_experts=8/128 bandwidth_gbps=241.8 memory_footprint_gb=16.4. "
    )
    return (
        (unit * reps)
        + f"\n\nBased on the [{tag}] telemetry above, write a detailed 120-word engineering "
        "summary citing latency_p99, kv_cache_hit_ratio, active_experts, and bandwidth_gbps."
    )


def get_rss_gb(pid: int) -> float:
    out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
    return round(int(out) / (1024.0 * 1024.0), 2) if out else 0.0


def wait_health(proc: subprocess.Popen, port: int, timeout: float = 180.0) -> float:
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"dmlx serve exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return round(time.monotonic() - t0, 2)
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"health check timed out after {timeout}s")


def find_first_divergence(a: str, b: str) -> dict | None:
    """Return first diverging byte/char index and surrounding context between two outputs."""
    if a == b:
        return None
    n = min(len(a), len(b))
    idx = 0
    while idx < n and a[idx] == b[idx]:
        idx += 1
    ctx_start = max(0, idx - 32)
    return {
        "char_offset": idx,
        "common_prefix_tail": a[ctx_start:idx],
        "ref_snippet": a[idx : idx + 32],
        "cand_snippet": b[idx : idx + 32],
    }


def classify_logit_margin(margin: float | None, near_tie_threshold: float = 0.25) -> str:
    """Classify top1 - top2 logit margin to separate floating-point ties from kernel bugs."""
    if margin is None:
        return "UNKNOWN (no logprobs available)"
    if margin <= near_tie_threshold:
        return f"NEAR-TIE (margin={margin:.4f} <= {near_tie_threshold:.2f}, likely FP rounding flip)"
    return f"HARD-DIVERGENCE (margin={margin:.4f} > {near_tie_threshold:.2f}, investigate kernel bug)"


def call_stream(port: int, model: str, prompt: str, max_tokens: int, logprobs: bool = False) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 2
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    t_first = None
    chunks = []
    margins = []
    usage = {}
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                delta = c0.get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if t_first is None:
                        t_first = time.monotonic()
                    chunks.append(piece)
                lp = (c0.get("logprobs") or {}).get("content") or []
                if isinstance(lp, list):
                    for entry in lp:
                        if not isinstance(entry, dict):
                            continue
                        tops = entry.get("top_logprobs")
                        if not isinstance(tops, list):
                            continue
                        valid = []
                        for item in tops:
                            if not isinstance(item, dict):
                                continue
                            val = item.get("logprob")
                            if isinstance(val, (int, float)):
                                valid.append((float(val), str(item.get("token", ""))))
                        if len(valid) >= 2:
                            valid.sort(key=lambda pair: pair[0], reverse=True)
                            m = valid[0][0] - valid[1][0]
                            margins.append({
                                "token": str(entry.get("token", "")),
                                "top1": valid[0][1],
                                "top2": valid[1][1],
                                "margin": round(m, 4),
                            })
    t_end = time.monotonic()
    ptok = usage.get("prompt_tokens", 0)
    ctok = usage.get("completion_tokens", 0)
    ttft_ms = round(((t_first or t_end) - t0) * 1000.0, 1)
    dec_s = max(1e-6, t_end - (t_first or t_end))
    return {
        "ptok": ptok,
        "ctok": ctok,
        "ttft_ms": ttft_ms,
        "pf_tps": round(ptok / max(1e-6, ttft_ms / 1000.0), 1),
        "dec_tps": round(max(ctok - 1, 1) / dec_s, 1),
        "e2e_s": round(t_end - t0, 2),
        "text": "".join(chunks),
        "margins": margins,
    }


def verify_model(
    bin_path: str,
    model_dir: str,
    port: int,
    log_dir: str,
    min_retention: float,
    kv_quant: str = "",
    qsa_topk: int = 0,
) -> dict:
    name = os.path.basename(model_dir.rstrip("/"))
    extra_args = ["--no-speculative"] if "Omni" in name else []
    if kv_quant:
        extra_args += ["--kv-quant", kv_quant]
    if qsa_topk > 0:
        extra_args += ["--qsa-topk", str(qsa_topk)]
    cmd = [bin_path, "serve", "--model", model_dir, "--port", str(port)] + extra_args
    log_path = os.path.join(log_dir, f"gate_{name}.log")

    p2k_prompt = make_long_prompt(35, "B2K")
    p8k_prompt = make_long_prompt(146, "C8K")

    with open(log_path, "w") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
        try:
            ready_s = wait_health(proc, port)
            idle_rss = get_rss_gb(proc.pid)

            r0 = call_stream(port, model_dir, SHORT_PROMPT, 128, logprobs=True)
            r1 = call_stream(port, model_dir, SHORT_PROMPT, 128)
            r2 = call_stream(port, model_dir, SHORT_PROMPT, 128)
            self_match = (r0["text"] == r1["text"] == r2["text"]) and len(r0["text"]) > 0

            p2k = call_stream(port, model_dir, p2k_prompt, 128)
            p8k = call_stream(port, model_dir, p8k_prompt, 128)

            short_dec = max(r0["dec_tps"], r1["dec_tps"], r2["dec_tps"])
            retention = round(p8k["dec_tps"] / max(short_dec, 1e-6), 3)

            failures = []
            divergence = None
            if not self_match:
                if len(r0["text"]) == 0 and len(r1["text"]) == 0 and len(r2["text"]) == 0:
                    failures.append("SELF determinism failed (empty generation)")
                else:
                    div = find_first_divergence(r0["text"], r1["text"]) or find_first_divergence(r0["text"], r2["text"])
                    margin_val = None
                    if div and r0.get("margins"):
                        # Find the token covering div["char_offset"] (strict > avoids matching the preceding token).
                        acc = 0
                        for m in r0["margins"]:
                            acc += len(m["token"])
                            if acc > div["char_offset"]:
                                margin_val = m["margin"]
                                break
                    verdict = classify_logit_margin(margin_val)
                    divergence = {"diff": div, "margin": margin_val, "verdict": verdict}
                    failures.append(
                        f"SELF determinism failed (r0/r1/r2 diverged at char={div['char_offset'] if div else -1}, {verdict})"
                    )
            if p2k["ctok"] == 0 or p8k["ctok"] == 0:
                failures.append("empty generation on long context")
            if retention < min_retention:
                failures.append(
                    f"8K decode retention {retention:.2f} < {min_retention:.2f} "
                    f"({p8k['dec_tps']} vs {short_dec} tok/s)"
                )

            return {
                "model": name,
                "pass": len(failures) == 0,
                "failures": failures,
                "ready_s": ready_s,
                "idle_rss_gb": idle_rss,
                "short_dec_tps": [r0["dec_tps"], r1["dec_tps"], r2["dec_tps"]],
                "self_match": self_match,
                "divergence": divergence,
                "p2k": {k: p2k[k] for k in ("ptok", "ctok", "ttft_ms", "pf_tps", "dec_tps", "e2e_s")},
                "p8k": {k: p8k[k] for k in ("ptok", "ctok", "ttft_ms", "pf_tps", "dec_tps", "e2e_s")},
                "retention_8k_vs_short": retention,
                "log_path": log_path,
            }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            time.sleep(2.0)


def main() -> int:
    parser = argparse.ArgumentParser(description="dmlx Zero-MLX native regression gate")
    parser.add_argument("--bin", default="./zig-out/bin/dmlx")
    parser.add_argument("--models-root", default=os.path.expanduser("~/models"))
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--port", type=int, default=18096)
    parser.add_argument("--min-retention", type=float, default=0.45)
    parser.add_argument("--kv-quant", default="", help="Optional KV quantization mode (simple|q8|q4)")
    parser.add_argument("--qsa-topk", type=int, default=0, help="Optional sparse QSA topk (e.g. 512/1024/2048)")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    log_dir = tempfile.mkdtemp(prefix="dmlx_gate_")
    results = []
    all_pass = True

    for m in args.models:
        model_dir = m if os.path.isabs(m) else os.path.join(args.models_root, m)
        if not os.path.isdir(model_dir):
            print(f"[SKIP] {model_dir} not found", flush=True)
            continue
        res = verify_model(
            args.bin,
            model_dir,
            args.port,
            log_dir,
            args.min_retention,
            kv_quant=args.kv_quant,
            qsa_topk=args.qsa_topk,
        )
        results.append(res)
        status = "PASS" if res["pass"] else "FAIL"
        if not res["pass"]:
            all_pass = False
        print(
            f"[{status}] {res['model']:32s} | SELF={res['self_match']} | "
            f"short={res['short_dec_tps'][0]:5.1f} | "
            f"2K={res['p2k']['pf_tps']:6.1f}/{res['p2k']['dec_tps']:5.1f} | "
            f"8K={res['p8k']['pf_tps']:6.1f}/{res['p8k']['dec_tps']:5.1f} "
            f"(ret={res['retention_8k_vs_short']:.2f})",
            flush=True,
        )
        for fail in res["failures"]:
            print(f"       -> {fail}", flush=True)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
