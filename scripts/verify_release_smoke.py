#!/usr/bin/env python3
"""Release natural-stop smoke test matrix for flagship native models.

Verifies that each locally available flagship model:
  1. Boots `dmlx serve` cleanly on the current macOS / Metal toolchain.
  2. Responds to a short chat completion with `finish_reason == "stop"` and
     `completion_tokens < max_tokens // 2` (catches missing EOS / infinite-loop
     regressions like Muse `<|eom|>` / wrong stop_tokens).
  3. Reports non-zero MTP/DFlash2 telemetry on `/metrics` when speculative
     decoding is enabled.

Usage:
  python3 scripts/verify_release_smoke.py [--models qwen4,qwen38,inkling2,muse,omni]
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

SEARCH_DIRS = [
    Path.home() / "models",
    Path.home() / ".cache" / "dmlx" / "models",
]

FLAGSHIP_MODELS = {
    "qwen4": {
        "dirs": ["Qwen4-35B-A3B-4bit"],
        "extra_args": ["--speculative-mtp", "7"],
        "expect_mtp_metrics": True,
    },
    "qwen38": {
        "dirs": ["Qwen3.8-27B-4bit"],
        "extra_args": ["--speculative-mtp", "7"],
        "expect_mtp_metrics": True,
    },
    "inkling2": {
        "dirs": ["Inkling-2-Mini-4bit"],
        "extra_args": ["--speculative-mtp", "7"],
        "expect_mtp_metrics": True,
    },
    "muse": {
        "dirs": ["Muse-Glimmer-1.5-30B-MLX-4bit", "Muse-Glimmer-1.5-30B-4bit"],
        "extra_args": ["--speculative-mtp", "7"],
        "expect_mtp_metrics": True,
    },
    "omni": {
        "dirs": ["Qwen3-Omni-30B-A3B-Instruct-4bit", "Qwen3-Omni-30B-A3B-4bit"],
        "extra_args": [],
        "expect_mtp_metrics": False,
    },
    "gemma4": {
        "dirs": ["gemma-4-31b-it-4bit"],
        "extra_args": ["--speculative-mtp", "7"],
        "expect_mtp_metrics": True,
    },
}


def resolve_model_path(candidates: list[str]) -> Path | None:
    for root in SEARCH_DIRS:
        for name in candidates:
            p = root / name
            if p.exists():
                return p
    return None


def wait_ready(base_url: str, proc: subprocess.Popen | None = None, timeout_s: float = 120.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/v1/models", timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Server at {base_url} did not become ready within {timeout_s}s")


def run_single_model(bin_path: str, key: str, spec: dict, port: int, max_tokens: int) -> tuple[bool, str]:
    model_path = resolve_model_path(spec["dirs"])
    if model_path is None:
        return True, f"SKIP (missing {spec['dirs']})"

    cmd = [bin_path, "serve", "--model", str(model_path), "--port", str(port), *spec["extra_args"]]
    t_start = time.monotonic()
    l2_dir = tempfile.TemporaryDirectory(prefix=f"dmlx-smoke-{key}-l2-")
    env = os.environ.copy()
    env["DMLX_PREFIX_L2_DIR"] = l2_dir.name
    log_file = tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env)
    base_url = f"http://127.0.0.1:{port}"
    try:
        wait_ready(base_url, proc=proc, timeout_s=150.0)
        ready_s = time.monotonic() - t_start
        payload = json.dumps(
            {
                "model": model_path.name,
                "messages": [{"role": "user", "content": "Explain what a hash table is in one short sentence."}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        with urllib.request.urlopen(f"{base_url}/metrics", timeout=10.0) as mresp:
            metrics_text = mresp.read().decode("utf-8")

        mtp_drafts = 0
        mtp_rounds = 0
        for line in metrics_text.splitlines():
            if line.startswith("dmlx_mtp_drafts_total "):
                mtp_drafts = int(line.split()[1])
            elif line.startswith("dmlx_mtp_rounds_total "):
                mtp_rounds = int(line.split()[1])

        choice = body["choices"][0]
        finish_reason = choice.get("finish_reason")
        usage = body.get("usage", {})
        comp_tokens = int(usage.get("completion_tokens", 0))
        content = (choice.get("message", {}).get("content") or "").strip().replace("\n", " ")

        # Give async binary archive flush (2s debounce) time to persist before SIGTERM.
        time.sleep(2.5)
        mtp_ok = (not spec.get("expect_mtp_metrics", False)) or (mtp_drafts > 0 and mtp_rounds > 0) or (comp_tokens <= 1)
        ok = (finish_reason == "stop") and (0 < comp_tokens < max_tokens // 2) and mtp_ok
        detail = (
            f"ready={ready_s:.1f}s finish={finish_reason} tokens={comp_tokens}/{max_tokens} "
            f"mtp_drafts={mtp_drafts} mtp_rounds={mtp_rounds} text={content[:40]!r}"
        )
        return ok, detail
    except Exception as exc:
        return False, f"ERROR: {exc}"
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        l2_dir.cleanup()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", default="zig-out/bin/dmlx")
    parser.add_argument("--models", default=",".join(FLAGSHIP_MODELS.keys()))
    parser.add_argument("--port", type=int, default=18090)
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()

    keys = [m.strip() for m in args.models.split(",") if m.strip()]
    failed = 0
    executed = 0
    for idx, key in enumerate(keys):
        if key not in FLAGSHIP_MODELS:
            print(f"[FAIL] unknown model key: {key}")
            failed += 1
            continue
        ok, detail = run_single_model(args.bin, key, FLAGSHIP_MODELS[key], args.port + idx, args.max_tokens)
        is_skip = detail.startswith("SKIP ")
        if not is_skip:
            executed += 1
        tag = "SKIP" if is_skip else ("PASS" if ok else "FAIL")
        print(f"[{tag}] {key:10s} | {detail}")
        if not ok:
            failed += 1
    if executed == 0:
        print("[FAIL] 0 models executed (all skipped)")
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
