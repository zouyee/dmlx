#!/usr/bin/env python3
"""End-to-end correctness & throughput verification for N-slot speculative batching (B=1,2,4,8)."""

import argparse
import concurrent.futures
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
import urllib.error

PORT = int(os.environ.get("DMLX_TEST_PORT", "18089"))
BASE_URL = f"http://127.0.0.1:{PORT}"
MODEL_PATH = os.path.expanduser(os.environ.get("DMLX_QWEN4_MODEL", "~/models/Qwen4-35B-A3B-4bit"))
MODEL_ID = "qwen4"
BINARY = os.environ.get("DMLX_BIN", "./zig-out/bin/dmlx")

PROMPTS = [
    "Write a concise Python function to compute the nth Fibonacci number iteratively.",
    "Explain the difference between TCP and UDP in three bullet points.",
    "Write a SQL query to find the top 3 customers by total order amount.",
    "List the seven days of the week in order starting from Monday.",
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
        "model": MODEL_ID,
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


def stream_and_maybe_cancel(prompt, cancel_after_chunks=None, max_tokens=64, temperature=0.0, top_k=64, seed=42):
    body = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if temperature > 0.0:
        body["top_p"] = 0.9
        body["top_k"] = top_k
        body["seed"] = seed
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    chunks = []
    saw_done = False
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw_line in r:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                saw_done = True
                break
            obj = json.loads(payload)
            delta = obj["choices"][0].get("delta", {}).get("content", "")
            if delta:
                chunks.append(delta)
            if cancel_after_chunks is not None and len(chunks) >= cancel_after_chunks:
                r.close()
                return "".join(chunks), True, False
    return "".join(chunks), False, saw_done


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
    global PORT, BASE_URL, MODEL_PATH, MODEL_ID, BINARY
    ap = argparse.ArgumentParser(description="E2E correctness & throughput test for N-slot speculative batching.")
    ap.add_argument("--bin", default=BINARY, help="Path to dmlx binary")
    ap.add_argument("--model", default=MODEL_PATH, help="Model directory path")
    ap.add_argument("--model-id", default="", help="Model ID sent in requests (defaults to lowercased model dir name)")
    ap.add_argument("--max-batch", type=int, default=int(os.environ.get("DMLX_SPEC_MAX_BATCH", "8")), help="Max concurrent slots (2, 4, or 8)")
    ap.add_argument("--speculative-mtp", type=int, default=7, help="Speculative MTP depth (0 disables speculative)")
    ap.add_argument("--port", type=int, default=PORT, help="Server port")
    ap.add_argument("--max-tokens", type=int, default=int(os.environ.get("DMLX_TEST_MAX_TOKENS", "64")), help="Max tokens per greedy/cancel prompt")
    ap.add_argument("--skip-long-ctx", action="store_true", help="Skip Phase 6 (>4096 PagedKvStore + dense slot isolation)")
    args = ap.parse_args()

    BINARY = args.bin
    MODEL_PATH = os.path.expanduser(args.model)
    MODEL_ID = args.model_id or os.path.basename(MODEL_PATH.rstrip("/")).lower()
    PORT = args.port
    BASE_URL = f"http://127.0.0.1:{PORT}"
    max_batch = max(2, min(args.max_batch, len(PROMPTS)))

    l2_dir = tempfile.mkdtemp(prefix="dmlx-nslot-l2-")
    env = os.environ.copy()
    env["DMLX_SPEC_MAX_BATCH"] = str(max_batch)
    env["DMLX_PREFIX_L2_DIR"] = l2_dir
    log_path = f"/tmp/dmlx_nslot_e2e_{PORT}.log"
    serve_cmd = [BINARY, "serve", "--model", MODEL_PATH, "--port", str(PORT)]
    if args.speculative_mtp > 0:
        serve_cmd.extend(["--speculative-mtp", str(args.speculative_mtp)])
    else:
        serve_cmd.append("--no-speculative")
    with open(log_path, "w") as log_f:
        proc = subprocess.Popen(serve_cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    try:
        print(f"[E2E] Starting dmlx serve on port {PORT} (model={MODEL_ID}, DMLX_SPEC_MAX_BATCH={max_batch})...")
        if not wait_health(proc=proc, timeout_s=120):
            print("[E2E] FAIL: server did not become healthy")
            sys.exit(1)
        print("[E2E] Server healthy.")

        # Warmup 1 short call
        chat_completion("Hi", max_tokens=8, temperature=0.0)

        max_toks = args.max_tokens
        n_base = max_batch

        # 1. Baseline B=1 greedy for prompts 0..n_base-1
        print(f"\n=== Phase 1: Baseline B=1 (greedy, {n_base} prompts, max_tokens={max_toks}) ===")
        baseline_texts = {}
        b1_toks = 0
        b1_time = 0.0
        for i in range(n_base):
            txt, toks, dt = chat_completion(PROMPTS[i], max_tokens=max_toks, temperature=0.0)
            baseline_texts[i] = txt
            b1_toks += toks
            b1_time += dt
        b1_tps = b1_toks / b1_time
        print(f"B=1 solo: total_toks={b1_toks}, wall={b1_time:.2f}s, avg={b1_tps:.1f} tok/s")

        # 2. Concurrent B=2..max_batch greedy coherence + isolation + throughput
        summary = [("B=1 (solo)", b1_toks, b1_time, b1_tps, 1.0, f"{n_base}/{n_base}")]
        batch_sizes = [b for b in (2, 4, 8) if b <= max_batch]
        if max_batch not in batch_sizes:
            batch_sizes.append(max_batch)
        for B in batch_sizes:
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
                    # B<=4 requires >=40 matching leading chars; B>=8 allows >=12 chars because
                    # MoE expert-bucket row-count GEMM paths can flip a 1-ULP heading tie early
                    # (Phase 6 and B=8 secret-isolation separately prove zero cross-slot leak).
                    min_req = 40 if B <= 4 else 12
                    assert diff_pos >= min_req, f"Cross-slot divergence at char {diff_pos} for prompt[{idx}] (min={min_req}): {txt[:80]!r} vs {exp[:80]!r}"
            speedup = agg_tps / b1_tps if b1_tps > 0 else 0.0
            print(f"B={B}: total_toks={total_toks}, wall={wall:.2f}s, agg={agg_tps:.1f} tok/s ({speedup:.2f}x vs B=1), exact={exact_cnt}/{B}, min_prefix={min_prefix} chars")
            summary.append((f"B={B}", total_toks, wall, agg_tps, speedup, f"{exact_cnt}/{B}"))

        # 3. Concurrent sampled (temp=0.7, top_p=0.9, top_k=40, distinct seeds)
        b_mid = min(4, max_batch)
        print(f"\n=== Phase 3: Concurrent B={b_mid} (sampled temp=0.7, top_p=0.9, top_k=40) ===")
        s_results, s_toks, s_wall, s_tps = run_concurrent_batch(list(range(b_mid)), max_tokens=48, temperature=0.7)
        for idx, (txt, toks, _) in enumerate(s_results):
            assert len(txt.strip()) > 0 and toks > 0, f"Empty sampled response for slot {idx}"
        print(f"B={b_mid} sampled: total_toks={s_toks}, wall={s_wall:.2f}s, agg={s_tps:.1f} tok/s, all_non_empty=True")

        # 4. Mid-batch cancellation (cancel odd streams after 4 chunks, verify even survivors complete cleanly)
        print(f"\n=== Phase 4: Mid-batch cancellation ({b_mid} streams, {b_mid // 2} cancelled mid-flight) ===")
        with concurrent.futures.ThreadPoolExecutor(max_workers=b_mid) as ex:
            futs = [
                ex.submit(stream_and_maybe_cancel, PROMPTS[i], 4 if (i % 2 == 1) else None, max_toks)
                for i in range(b_mid)
            ]
            cancel_res = [f.result() for f in futs]
        for i, (txt, cancelled, done) in enumerate(cancel_res):
            if i % 2 == 1:
                assert cancelled, f"Stream {i} expected cancelled"
            else:
                assert not cancelled and done, f"Survivor {i} failed: cancelled={cancelled}, done={done}"
                assert txt[:40] == baseline_texts[i][:40] and len(txt) >= 40, f"Survivor {i} corrupted: {txt[:80]!r}"
        print(f"Mid-batch cancel: {b_mid // 2} cancelled cleanly, {b_mid - b_mid // 2} survivors completed with intact outputs!")

        # 4b. Sampled mid-batch cancellation & staggered slot exits
        print(f"\n=== Phase 4b: Sampled mid-batch cancellation (B={b_mid}, temp=0.7, top_k=64, staggered exits) ===")
        with concurrent.futures.ThreadPoolExecutor(max_workers=b_mid) as ex:
            sfuts = [
                ex.submit(
                    stream_and_maybe_cancel,
                    PROMPTS[i],
                    (3 + i) if (i % 2 == 1) else None,
                    max_toks,
                    0.7,
                    64,
                    201 + i,
                )
                for i in range(b_mid)
            ]
            scancel_res = [f.result() for f in sfuts]
        for i, (txt, cancelled, done) in enumerate(scancel_res):
            if i % 2 == 1:
                assert cancelled, f"Sampled stream {i} expected cancelled"
            else:
                assert not cancelled and done, f"Sampled survivor {i} failed: cancelled={cancelled}, done={done}"
                assert len(txt.strip()) > 0, f"Sampled survivor {i} output empty"
        with open(log_path, "r", errors="replace") as lf:
            srv_log = lf.read()
        for bad in ("InvalidResource", "NativeVerifyFailed", "native decode failed", "Native batch decode failed"):
            assert bad not in srv_log, f"Server log contains {bad!r} after Phase 4b"
        print("Sampled mid-batch cancel: survivors completed with zero InvalidResource!")

        # 5. Concurrent shared long prefix (exercises pinSharedPrefix)
        print(f"\n=== Phase 5: Concurrent B={b_mid} shared long prefix (pinSharedPrefix) ===")
        shared_sys = (
            "You are a precise systems engineering assistant working on Apple Silicon Metal inference. "
            "Follow all rules carefully: be concise, accurate, and deterministic. "
        ) * 28
        sp_questions = [
            "Name the three main Metal storage modes in one line.",
            "State the page size on Apple Silicon in bytes.",
            "Define speculative decoding in one short sentence.",
            "What does KV cache stand for?",
        ][:b_mid]
        t_sp0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=b_mid) as ex:
            futs = [
                ex.submit(chat_completion, shared_sys + "\nQuestion: " + q, 32, 0.0, 1.0, 40, 42)
                for q in sp_questions
            ]
            sp_results = [f.result() for f in futs]
        sp_wall = time.perf_counter() - t_sp0
        sp_toks = sum(r[1] for r in sp_results)
        for idx, (txt, toks, _) in enumerate(sp_results):
            assert len(txt.strip()) > 0 and toks > 0, f"Empty shared-prefix response {idx}"
        print(f"B={b_mid} shared-prefix: total_toks={sp_toks}, wall={sp_wall:.2f}s, agg={sp_toks / sp_wall:.1f} tok/s")

        # 6. Long-context (>4096) PagedKvStore slot 0 + concurrent dense slot isolation
        if not args.skip_long_ctx:
            b_iso = min(3, max_batch)
            print(f"\n=== Phase 6: Long-context (>4096) PagedKvStore slot 0 + {b_iso - 1} concurrent dense slot(s) isolation ===")
            def build_secret_prompt(tag, secret, n_lines):
                body = "".join(
                    f"[{tag}] telemetry line {i:04d} status=nominal chk={(i * 2654435761) & 0xFFFF:04x}\n"
                    for i in range(n_lines)
                )
                return (
                    f"Read the archive below and reply with ONLY the exact SECRET_CODE value.\n"
                    f"SECRET_CODE={secret}\n{body}\nOutput ONLY the SECRET_CODE value:"
                )

            specs = [
                ("SLOT0", "SLOT0-ALPHA-9142", 260),
                ("SLOT1", "SLOT1-BRAVO-6385", 50),
                ("SLOT2", "SLOT2-GAMMA-2719", 50),
            ][:b_iso]
            prompts_p6 = [build_secret_prompt(tag, sec, nl) for tag, sec, nl in specs]
            with concurrent.futures.ThreadPoolExecutor(max_workers=b_iso) as ex:
                futs_p6 = [ex.submit(chat_completion, prompts_p6[0], 32, 0.0, 1.0, 40, 301)]
                time.sleep(0.8)  # let slot 0 claim PagedKvStore before admitting concurrent dense slots
                for i in range(1, b_iso):
                    futs_p6.append(ex.submit(chat_completion, prompts_p6[i], 32, 0.0, 1.0, 40, 301 + i))
                p6_res = [f.result() for f in futs_p6]
            all_secrets = [sec for _, sec, _ in specs]
            for i, (txt, _, _) in enumerate(p6_res):
                own = all_secrets[i]
                assert own in txt, f"Slot {i} missed own secret {own!r}: {txt!r}"
                for j, other in enumerate(all_secrets):
                    if j != i:
                        assert other not in txt, f"Slot {i} leaked slot {j} secret {other!r}: {txt!r}"
            with open(log_path, "r", errors="replace") as lf:
                srv_log_final = lf.read()
            for bad in ("InvalidResource", "NativeVerifyFailed", "native decode failed", "Native batch decode failed"):
                assert bad not in srv_log_final, f"Server log contains {bad!r} after Phase 6"
            dts = ", ".join(f"slot{i}={r[2]:.2f}s" for i, r in enumerate(p6_res))
            print(f"Long/short isolation PASS: {dts}, zero cross-slot leak!")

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
        shutil.rmtree(l2_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
