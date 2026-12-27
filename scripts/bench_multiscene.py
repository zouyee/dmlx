#!/usr/bin/env python3
"""Multi-scene benchmark suite for dmlx flagship native models.

Measures 6 decode categories (code, file_edit, json, math, summary, prose) at
temp=0.0 and temp=0.7, plus 8K prefill, 5K multi-turn PrefixCache warm TTFT,
and B=2 concurrent temp=0.7 batching. Saves raw JSON for transparent reporting.
"""

import argparse
import json
import os
import statistics
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FILE_EDIT_SOURCE = """\
class TokenBucket:
    def __init__(self, rate: float, capacity: int):
        self.rate = rate
        self.capacity = capacity
        self.tokens = float(capacity)
        self.last_ts = 0.0

    def allow(self, now: float, cost: float = 1.0) -> bool:
        elapsed = max(0.0, now - self.last_ts)
        self.tokens = min(float(self.capacity), self.tokens + elapsed * self.rate)
        self.last_ts = now
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False
"""

SUMMARY_SOURCE = (
    "Apple Silicon unified memory allows the CPU, GPU, and Neural Engine (ANE) to "
    "share a single physical address space without PCIe copies. Modern local LLM "
    "engines combine 4-bit affine weight quantization, INT8 KV-cache compression, "
    "speculative block-diffusion drafting, and ANE/Metal overlap to maximize "
    "tokens per second per watt on laptop hardware. "
) * 8

SCENES = [
    (
        "code",
        "Write a complete, well-commented Python implementation of an LRU cache using "
        "a doubly linked list and hash map with get, put, and capacity eviction.",
    ),
    (
        "file_edit",
        "Refactor the following Python class to add thread safety with threading.Lock, "
        "a peek_wait_seconds(now, cost) helper, and type annotations. Output the full updated file:\n\n"
        + FILE_EDIT_SOURCE,
    ),
    (
        "json",
        "Return a valid JSON array of 8 European capital cities, each with fields: "
        "city, country, population_millions, timezone, primary_language, and founded_century. "
        "Output JSON only.",
    ),
    (
        "math",
        "Solve step by step: A reservoir is filled by pipe A in 6 hours and pipe B in 9 hours, "
        "and drained by pipe C in 18 hours. If A runs alone for 2 hours, then A, B, and C all run "
        "together until full, how many total hours does it take?",
    ),
    (
        "summary",
        "Summarize the following technical passage in 5 concise bullet points:\n\n"
        + SUMMARY_SOURCE,
    ),
    (
        "prose",
        "Write a clear, concise 3-paragraph explanation of how speculative decoding "
        "accelerates autoregressive LLM inference without altering the target output distribution.",
    ),
]


def wait_health(port: int, proc: subprocess.Popen | None = None, timeout_s: int = 180) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"dmlx server on port {port} exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(1)
    raise RuntimeError(f"dmlx server on port {port} did not become healthy within {timeout_s}s")


def stream_chat(
    port: int,
    model_name: str,
    messages: list,
    max_tokens: int,
    temperature: float,
    top_p: float = 0.95,
) -> dict:
    payload = json.dumps(
        {
            "model": model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    chunks = 0
    prompt_tokens = 0
    completion_tokens = 0
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            data = json.loads(line[6:])
            if data.get("usage"):
                prompt_tokens = data["usage"].get("prompt_tokens", prompt_tokens)
                completion_tokens = data["usage"].get("completion_tokens", completion_tokens)
            choices = data.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks += 1
    total_s = time.perf_counter() - t0
    if ttft is None:
        ttft = total_s
    toks = completion_tokens or chunks
    dec_s = max(total_s - ttft, 1e-4)
    decode_tps = (max(toks - 1, 1)) / dec_s if toks > 1 else toks / max(total_s, 1e-4)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": toks,
        "ttft_s": round(ttft, 4),
        "total_s": round(total_s, 4),
        "decode_tps": round(decode_tps, 2),
        "e2e_tps": round(toks / max(total_s, 1e-4), 2),
    }


def bench_model(bin_path: str, model_path: str, port: int, max_tokens: int) -> dict:
    model_name = Path(model_path).name
    log_path = f"/tmp/dmlx_multiscene_{model_name}.log"
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(
            [bin_path, "serve", "--model", model_path, "--speculative-mtp", "7", "--port", str(port)],
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
    try:
        wait_health(port, proc=proc)
        # Warmup
        stream_chat(port, model_name, [{"role": "user", "content": "Say ok."}], 16, 0.0)

        out = {"model": model_name, "scenes_t0": {}, "scenes_t07": {}}
        for temp_key, temp_val in [("scenes_t0", 0.0), ("scenes_t07", 0.7)]:
            tps_list = []
            for name, prompt in SCENES:
                res = stream_chat(
                    port,
                    model_name,
                    [{"role": "user", "content": prompt}],
                    max_tokens=max_tokens,
                    temperature=temp_val,
                )
                out[temp_key][name] = res
                tps_list.append(res["decode_tps"])
                print(
                    f"[{model_name}] {temp_key} {name:10s}: "
                    f"{res['decode_tps']:6.2f} tok/s (toks={res['completion_tokens']}, ttft={res['ttft_s']:.2f}s)",
                    flush=True,
                )
            out[f"median_{temp_key}"] = round(statistics.median(tps_list), 2)

        # 8K Prefill (~8192 tokens)
        pf_text = ("def worker_step(idx, val):\n    return (idx * 31 + val) % 997\n" * 325)
        pf8k = stream_chat(
            port,
            model_name,
            [{"role": "user", "content": pf_text + "\nReply with OK."}],
            max_tokens=1,
            temperature=0.0,
        )
        pf8k_tps = round(pf8k["prompt_tokens"] / max(pf8k["ttft_s"], 1e-4), 1)
        out["prefill_8k"] = {**pf8k, "prefill_tps": pf8k_tps}
        print(
            f"[{model_name}] prefill_8k: {pf8k_tps:.1f} tok/s (prompt={pf8k['prompt_tokens']}, ttft={pf8k['ttft_s']:.2f}s)",
            flush=True,
        )

        # 5K Multi-turn PrefixCache
        sys_ctx = ("def process_item(idx, val):\n    return (idx * 31 + val) % 997\n" * 240)
        t1 = stream_chat(
            port,
            model_name,
            [
                {"role": "system", "content": sys_ctx},
                {"role": "user", "content": "What is process_item(1, 2)?"},
            ],
            max_tokens=16,
            temperature=0.0,
        )
        t2 = stream_chat(
            port,
            model_name,
            [
                {"role": "system", "content": sys_ctx},
                {"role": "user", "content": "What is process_item(1, 2)?"},
                {"role": "assistant", "content": "33"},
                {"role": "user", "content": "Now compute process_item(2, 3)."},
            ],
            max_tokens=16,
            temperature=0.0,
        )
        out["prefix_5k"] = {
            "prompt_tokens": t1["prompt_tokens"],
            "cold_ttft_s": t1["ttft_s"],
            "warm_ttft_s": t2["ttft_s"],
            "speedup_x": round(t1["ttft_s"] / max(t2["ttft_s"], 1e-4), 1),
        }
        print(
            f"[{model_name}] prefix_5k: cold={t1['ttft_s']:.2f}s -> warm={t2['ttft_s']:.2f}s "
            f"({out['prefix_5k']['speedup_x']:.1f}x)",
            flush=True,
        )

        # B=2 concurrent temp=0.7
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as ex:
            f1 = ex.submit(
                stream_chat,
                port,
                model_name,
                [{"role": "user", "content": SCENES[0][1]}],
                128,
                0.7,
            )
            f2 = ex.submit(
                stream_chat,
                port,
                model_name,
                [{"role": "user", "content": SCENES[1][1]}],
                128,
                0.7,
            )
            r1, r2 = f1.result(), f2.result()
        wall = time.perf_counter() - t0
        tot_toks = r1["completion_tokens"] + r2["completion_tokens"]
        pure_dec_agg = round(r1["decode_tps"] + r2["decode_tps"], 1)
        out["b2_temp07"] = {
            "wall_s": round(wall, 3),
            "tokens": tot_toks,
            "agg_tps": round(tot_toks / max(wall, 1e-4), 1),
            "pure_dec_agg_tps": pure_dec_agg,
        }
        print(
            f"[{model_name}] b2_temp07: wall_agg={out['b2_temp07']['agg_tps']:.1f} tok/s "
            f"pure_dec_agg={pure_dec_agg:.1f} tok/s (toks={tot_toks}, wall={wall:.2f}s)",
            flush=True,
        )
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        time.sleep(2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="./zig-out/bin/dmlx")
    ap.add_argument("--out", default="benchmarks/results/multiscene_v0.0.15.json")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("models", nargs="+")
    args = ap.parse_args()

    results = []
    for idx, m in enumerate(args.models):
        results.append(bench_model(args.bin, os.path.expanduser(m), 18100 + idx, args.max_tokens))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"results": results}, f, indent=2)
    print(f"\nSaved raw results to {args.out}")


if __name__ == "__main__":
    main()
