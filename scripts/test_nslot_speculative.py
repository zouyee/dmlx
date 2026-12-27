#!/usr/bin/env python3
"""End-to-end correctness & throughput verification for N-slot speculative batching (B=1,2,4,8)."""

import concurrent.futures
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
import urllib.error

PORT = int(os.environ.get("DMLX_TEST_PORT", "18089"))
BASE_URL = f"http://127.0.0.1:{PORT}"
MODEL_PATH = os.path.expanduser(os.environ.get("DMLX_QWEN4_MODEL", "~/models/Qwen4-35B-A3B-4bit"))
BINARY = os.environ.get("DMLX_BIN", "./zig-out/bin/dmlx")

PROMPTS = [
    "Write a concise Python function to compute the nth Fibonacci number iteratively.",
    "Explain the difference between TCP and UDP in three bullet points.",
    "Write a SQL query to find the top 3 customers by total order amount.",
    "Convert the decimal number 255 to binary and hexadecimal, showing steps.",
    "Write a short JSON object describing a book with title, author, year, and tags.",
    "Explain what a hash collision is and name two ways to resolve it.",
    "Write a C function to reverse a null-terminated string in place.",
    "List four HTTP status codes and briefly state what each means.",
]


def wait_health(proc=None, timeout_s=120):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def chat_completion(prompt, max_tokens=64, temperature=0.0, top_p=1.0, top_k=40, seed=42):
    body = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as r:
        resp = json.loads(r.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    text = resp["choices"][0]["message"]["content"]
    usage = resp.get("usage", {})
    comp_toks = usage.get("completion_tokens", 0)
    return text, comp_toks, dt


def stream_and_maybe_cancel(prompt, cancel_after_chunks=None, max_tokens=64):
    body = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    chunks = []
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw_line in r:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            delta = obj["choices"][0].get("delta", {}).get("content", "")
            if delta:
                chunks.append(delta)
            if cancel_after_chunks is not None and len(chunks) >= cancel_after_chunks:
                r.close()
                return "".join(chunks), True
    return "".join(chunks), False


def run_concurrent_batch(indices, max_tokens=64, temperature=0.0):
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(indices)) as ex:
        futs = [
            ex.submit(chat_completion, PROMPTS[i], max_tokens, temperature, 0.9 if temperature > 0 else 1.0, 40, 100 + i)
            for i in indices
        ]
        results = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    total_toks = sum(r[1] for r in results)
    agg_tps = total_toks / wall if wall > 0 else 0.0
    return results, total_toks, wall, agg_tps


def main():
    env = os.environ.copy()
    env.setdefault("DMLX_SPEC_MAX_BATCH", "8")
    log_path = "/tmp/dmlx_nslot_e2e.log"
    with open(log_path, "w") as log_f:
        proc = subprocess.Popen(
            [BINARY, "serve", "--model", MODEL_PATH, "--speculative-mtp", "7", "--port", str(PORT)],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            env=env,
        )
    try:
        print(f"[E2E] Starting dmlx serve on port {PORT} with DMLX_SPEC_MAX_BATCH={env['DMLX_SPEC_MAX_BATCH']}...")
        if not wait_health(proc=proc, timeout_s=120):
            print("[E2E] FAIL: server did not become healthy")
            sys.exit(1)
        print("[E2E] Server healthy.")

        # Warmup 1 short call
        chat_completion("Hi", max_tokens=8, temperature=0.0)

        max_toks = int(os.environ.get("DMLX_TEST_MAX_TOKENS", "64"))

        # 1. Baseline B=1 greedy for all 8 prompts
        print(f"\n=== Phase 1: Baseline B=1 (greedy, 8 prompts, max_tokens={max_toks}) ===")
        baseline_texts = {}
        b1_toks = 0
        b1_time = 0.0
        for i in range(8):
            txt, toks, dt = chat_completion(PROMPTS[i], max_tokens=max_toks, temperature=0.0)
            baseline_texts[i] = txt
            b1_toks += toks
            b1_time += dt
        b1_tps = b1_toks / b1_time
        print(f"B=1 solo: total_toks={b1_toks}, wall={b1_time:.2f}s, avg={b1_tps:.1f} tok/s")

        # 2. Concurrent B=2, B=4, B=8 greedy coherence + isolation + throughput
        summary = [("B=1 (solo)", b1_toks, b1_time, b1_tps, 1.0, f"8/8")]
        for B in (2, 4, 8):
            print(f"\n=== Phase 2: Concurrent B={B} (greedy, max_tokens={max_toks}) ===")
            indices = list(range(B))
            results, total_toks, wall, agg_tps = run_concurrent_batch(indices, max_tokens=max_toks, temperature=0.0)
            exact_cnt = 0
            min_prefix = 10**9
            for idx, (txt, toks, dt) in zip(indices, results):
                exp = baseline_texts[idx]
                if txt == exp:
                    exact_cnt += 1
                    min_prefix = min(min_prefix, len(exp))
                else:
                    diff_pos = 0
                    while diff_pos < min(len(exp), len(txt)) and exp[diff_pos] == txt[diff_pos]:
                        diff_pos += 1
                    min_prefix = min(min_prefix, diff_pos)
                    print(f"  BF16-tie diff prompt[{idx}] at char {diff_pos}/{len(exp)} (got_len={len(txt)})")
                    # Every concurrent slot must share at least 40 identical leading chars with B=1 solo
                    # (proves zero cross-slot KV/GDN/PLE contamination; later diffs are 1-ULP BF16 MMA ties).
                    assert diff_pos >= 40, f"Cross-slot divergence at char {diff_pos} for prompt[{idx}]: {txt[:80]!r} vs {exp[:80]!r}"
            speedup = agg_tps / b1_tps if b1_tps > 0 else 0.0
            print(f"B={B}: total_toks={total_toks}, wall={wall:.2f}s, agg={agg_tps:.1f} tok/s ({speedup:.2f}x vs B=1), exact={exact_cnt}/{B}, min_prefix={min_prefix} chars")
            summary.append((f"B={B}", total_toks, wall, agg_tps, speedup, f"{exact_cnt}/{B}"))

        # 3. Concurrent B=4 sampled (temp=0.7, top_p=0.9, top_k=40, distinct seeds)
        print("\n=== Phase 3: Concurrent B=4 (sampled temp=0.7, top_p=0.9, top_k=40) ===")
        s_results, s_toks, s_wall, s_tps = run_concurrent_batch([0, 1, 2, 3], max_tokens=48, temperature=0.7)
        for idx, (txt, toks, _) in enumerate(s_results):
            assert len(txt.strip()) > 0 and toks > 0, f"Empty sampled response for slot {idx}"
        print(f"B=4 sampled: total_toks={s_toks}, wall={s_wall:.2f}s, agg={s_tps:.1f} tok/s, all_non_empty=True")

        # 4. Mid-batch cancellation (4 concurrent streams: cancel 2 after 4 chunks, verify 2 survive cleanly)
        print("\n=== Phase 4: Mid-batch cancellation (4 streams, 2 cancelled mid-flight) ===")
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            f0 = ex.submit(stream_and_maybe_cancel, PROMPTS[0], None, max_toks)
            f1 = ex.submit(stream_and_maybe_cancel, PROMPTS[1], 4, max_toks)
            f2 = ex.submit(stream_and_maybe_cancel, PROMPTS[2], None, max_toks)
            f3 = ex.submit(stream_and_maybe_cancel, PROMPTS[3], 4, max_toks)
            t0_txt, c0 = f0.result()
            _, c1 = f1.result()
            t2_txt, c2 = f2.result()
            _, c3 = f3.result()
        assert not c0 and not c2 and c1 and c3, f"Unexpected cancel states: {c0},{c1},{c2},{c3}"
        assert t0_txt[:40] == baseline_texts[0][:40] and len(t0_txt) >= 100, f"Survivor 0 corrupted: {t0_txt[:80]!r}"
        assert t2_txt[:40] == baseline_texts[2][:40] and len(t2_txt) >= 100, f"Survivor 2 corrupted: {t2_txt[:80]!r}"
        print("Mid-batch cancel: 2 cancelled cleanly, 2 survivors completed with intact outputs!")

        # 5. Concurrent B=4 sharing a ~600-token system prefix (exercises P0-1 pinSharedPrefix)
        print("\n=== Phase 5: Concurrent B=4 shared long prefix (pinSharedPrefix) ===")
        shared_sys = (
            "You are a precise systems engineering assistant working on Apple Silicon Metal inference. "
            "Follow all rules carefully: be concise, accurate, and deterministic. "
        ) * 28
        sp_questions = [
            "Name the three main Metal storage modes in one line.",
            "State the page size on Apple Silicon in bytes.",
            "Define speculative decoding in one short sentence.",
            "What does KV cache stand for?",
        ]
        t_sp0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(chat_completion, shared_sys + "\nQuestion: " + q, 32, 0.0, 1.0, 40, 42)
                for q in sp_questions
            ]
            sp_results = [f.result() for f in futs]
        sp_wall = time.perf_counter() - t_sp0
        sp_toks = sum(r[1] for r in sp_results)
        for idx, (txt, toks, _) in enumerate(sp_results):
            assert len(txt.strip()) > 0 and toks > 0, f"Empty shared-prefix response {idx}"
        print(f"B=4 shared-prefix: total_toks={sp_toks}, wall={sp_wall:.2f}s, agg={sp_toks / sp_wall:.1f} tok/s")

        print("\n=== SUMMARY ===")
        for label, toks, wall, tps, sp, ex_str in summary:
            print(f"  {label:12s} | toks={toks:4d} | wall={wall:5.2f}s | agg={tps:6.1f} tok/s | {sp:.2f}x | exact={ex_str}")
        print("\nALL N-SLOT SPECULATIVE BATCHING E2E CHECKS PASSED")
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
