#!/usr/bin/env python3
"""Reproducible Apple Silicon NAX / ANE / PrefixCache A/B benchmark harness.

Produces `summary.json` consumed by `scripts/triage_benchmark.py`.
Key isolation guarantees:
  - Cold prefill and greedy parity runs explicitly pass `--prefix-cache-mb 0
    --prefix-cache-entries 0` and `DMLX_PREFIX_L2=0` so neither L1 RAM nor
    cross-process L2 NVMe caches can contaminate prefill latency.
  - Verifies on `auto_default` that `--prefix-cache-mb 0 --prefix-cache-entries 0`
    actually yields `cached_tokens == 0` on repeated identical prompts and does not
    hit L2 NVMe (`prefix_disable_check`).
  - Runs 4K system-prompt prefix reuse (`prefix_4k`) in a separate L1-enabled,
    L2-disabled (`DMLX_PREFIX_L2=0`) session so cold->warm speedup measures pure
    in-process prefix reuse rather than stale disk cache from earlier runs.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

_KV_PREFIX_HIT_RE = re.compile(r"prefix cache (?:exact )?hit:\s+reused\s+(\d+)/(\d+)\s+tokens", re.IGNORECASE)


def read_kv_prefix_stats(log_path: Path) -> tuple[int, int]:
    """Return `(total_kv_reused_tokens, l2_hit_lines)` parsed from a server log.

    Ignores `[openai]` prompt-tokenization cache lines so only real KV/SSM
    prefix-cache reuse inside native runners is counted.
    """
    if not log_path.exists():
        return 0, 0
    kv_reused = 0
    l2_hits = 0
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        low = line.lower()
        if "[openai]" in low:
            continue
        if "l2 nvme prefix cache hit" in low:
            l2_hits += 1
        m = _KV_PREFIX_HIT_RE.search(line)
        if m:
            kv_reused += int(m.group(1))
    return kv_reused, l2_hits


DEFAULT_MODELS = [
    ("qwen38_27b", ["Qwen3.8-27B-4bit"], 18921),
    ("qwen4_35b_a3b", ["Qwen4-35B-A3B-4bit"], 18922),
    ("gemma4_31b", ["Gemma-4-31b-4bit", "gemma-4-31b-it-4bit"], 18923),
    ("muse_30b", ["Muse-Glimmer-1.5-30B-MLX-4bit", "Muse-Glimmer-1.5-30B-4bit"], 18924),
]


def resolve_model_dir(candidates: list[str]) -> Path:
    roots: list[Path] = []
    if env_home := os.environ.get("DMLX_MODEL_HOME"):
        roots.append(Path(env_home).expanduser())
    roots.extend([Path("~/.cache/dmlx/models").expanduser(), Path("~/models").expanduser()])
    for root in roots:
        for name in candidates:
            p = root / name
            if p.exists():
                return p
    return roots[0] / candidates[0]


def wait_ready(base_url: str, proc: subprocess.Popen, timeout_s: float = 240.0) -> float:
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/v1/models", timeout=2.0) as r:
                if r.status == 200:
                    return time.monotonic() - t0
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"server not ready within {timeout_s}s")


def stop_proc(proc: subprocess.Popen, port: int | None = None) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    if port is None:
        time.sleep(0.2)
        return
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                time.sleep(0.05)
        except OSError:
            return


def sample_rss_mb(pid: int) -> float:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True, timeout=2.0).strip()
        return round(int(out) / 1024.0, 1) if out else 0.0
    except Exception:
        return 0.0


def http_json(url: str, payload: dict, timeout_s: float = 300.0) -> tuple[dict, float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body, time.monotonic() - t0


def http_stream_decode(url: str, payload: dict, timeout_s: float = 300.0) -> dict:
    """Measure exact TTFT and pure decode throughput via SSE streaming."""
    req_payload = dict(payload)
    req_payload["stream"] = True
    req_payload["stream_options"] = {"include_usage": True}
    data = json.dumps(req_payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    first_tok_t: float | None = None
    chunks = 0
    usage: dict = {}
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body_s = line[5:].strip()
            if not body_s or body_s == "[DONE]":
                continue
            obj = json.loads(body_s)
            if isinstance(obj.get("usage"), dict) and obj["usage"]:
                usage = obj["usage"]
            choices = obj.get("choices") or []
            delta = choices[0].get("delta", {}) if choices else {}
            if delta.get("content") or delta.get("reasoning_content"):
                if first_tok_t is None:
                    first_tok_t = time.monotonic()
                chunks += 1
    t_end = time.monotonic()
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else (t_end - t0)
    gen_s = max(0.0, t_end - (first_tok_t or t_end))
    comp_toks = int(usage.get("completion_tokens") or chunks)
    decode_tok_s = round(max(comp_toks - 1, 1) / gen_s, 1) if gen_s > 0 and comp_toks > 1 else 0.0
    api_ct = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return {
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "api_cached_tokens": api_ct,
        "completion_tokens": comp_toks,
        "ttft_s": round(ttft_s, 4),
        "gen_s": round(gen_s, 4),
        "decode_tok_s": decode_tok_s,
    }


def detect_hardware_profile(bin_path: str) -> dict:
    """Auto-detect Apple Silicon chip and NAX capability via `<bin> doctor`."""
    try:
        proc = subprocess.run(
            [bin_path, "doctor"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception:
        out = ""
    chip = "unknown"
    m_chip = re.search(r"chip:\s*(.+)", out)
    if m_chip:
        chip = m_chip.group(1).strip()
    has_nax = "apple nax active" in out.lower()
    return {
        "chip": chip,
        "has_nax": has_nax,
        "hardware_class": "nax" if has_nax else "non_nax",
    }


def read_model_metadata(model_path: Path) -> dict:
    cfg_path = model_path / "config.json"
    if not cfg_path.exists():
        return {"num_experts": 1, "is_moe": False, "is_full_attn": False}
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    tc = raw.get("text_config", raw)
    num_experts = int(tc.get("num_experts") or tc.get("n_routed_experts") or 1)
    layer_types = tc.get("layer_types") or []
    n_layers = int(tc.get("num_hidden_layers") or len(layer_types) or 0)
    full_cnt = sum(1 for x in layer_types if "full" in str(x)) if layer_types else n_layers
    is_full_attn = (n_layers > 0 and full_cnt == n_layers)
    return {
        "num_experts": num_experts,
        "is_moe": num_experts > 1,
        "is_full_attn": is_full_attn,
        "num_hidden_layers": n_layers,
        "hidden_size": int(tc.get("hidden_size") or 0),
        "intermediate_size": int(tc.get("intermediate_size") or 0),
    }


def make_unique_prompt(target_tokens: int, salt: str) -> str:
    vocab = [
        "the", "system", "memory", "kernel", "matrix", "buffer", "cache", "stream",
        "vector", "scalar", "thread", "group", "layer", "model", "token", "block",
        "window", "index", "table", "graph", "queue", "frame", "clock", "cycle",
        "state", "value", "scale", "range", "limit", "check", "guard", "route",
        "input", "output", "batch", "chunk", "slice", "shape", "width", "depth",
        "speed", "power", "flush", "sync", "wait", "read", "write", "stride",
        "local", "global", "shared", "packed", "dense", "sparse", "linear", "native",
        "metal", "device", "driver", "shader", "compute", "encoder", "command", "target",
    ]
    # Reserve ~64 tokens for the unique system salt + chat template wrapper so
    # `target=1024` lands at ~990-1015 tokens (<= 1024 chunk boundary) instead of
    # spilling 27 tokens into a second full weight pass.
    n_words = max(16, int(max(32, target_tokens - 64) * 0.94))
    seed = sum((idx + 1) * ord(ch) for idx, ch in enumerate(salt))
    out = [f"Session {salt} systems note:"]
    for i in range(n_words):
        out.append(vocab[(i * 11 + seed + (i // 17) * 5) % len(vocab)])
    return " ".join(out)


def clean_env(extra_env: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    for k in (
        "DMLX_ANE",
        "DMLX_METAL_MPP",
        "DMLX_METAL_ATTN_MPP",
        "DMLX_DISABLE_MPP",
        "DMLX_ANE_GPU_INTER",
        "DMLX_PREFILL_CHUNK",
        "DMLX_PREFIX_L2",
        "DMLX_PREFIX_CACHE_MB",
        "DMLX_PREFIX_CACHE_ENTRIES",
    ):
        env.pop(k, None)
    env.update(extra_env)
    return env


def ane_enabled_in_auto(non_nax: bool, meta: dict) -> bool:
    """Mirror src/runtime_config.zig:aneEnabledForModel(num_experts, has_nax)."""
    num_experts = int(meta.get("num_experts") or 1)
    return non_nax or (num_experts < 64)


def select_ab_modes(non_nax: bool, meta: dict) -> list[tuple[str, dict[str, str]]]:
    """Order A/B modes so pure ANE (ane_mpp0) is isolated before MPP/NAX overlay."""
    modes: list[tuple[str, dict[str, str]]] = [
        ("gpu_mpp0", {"DMLX_ANE": "0", "DMLX_METAL_MPP": "0"}),
    ]
    if ane_enabled_in_auto(non_nax, meta):
        modes.append(("ane_mpp0", {"DMLX_ANE": "1", "DMLX_METAL_MPP": "0"}))
    if not non_nax:
        modes.append(("gpu_mpp1_nax", {"DMLX_ANE": "0", "DMLX_METAL_MPP": "1"}))
    modes.append(("auto_default", {}))
    return modes


def mode_prefill_targets(mode_name: str, prefill_targets: list[int], profile: str) -> list[int]:
    """Select which prefill targets run for a mode under `fast` vs `full` profile.

    Ultra-long points (>=32K) always run on `auto_default` only to avoid burning
    15+ minutes per model on slow non-NAX/non-ANE fallback paths.
    """
    if mode_name == "auto_default":
        return list(prefill_targets)
    if profile == "fast":
        if mode_name == "gpu_mpp0":
            return [1024] if 1024 in prefill_targets else prefill_targets[:1]
        return [t for t in prefill_targets if t <= 8192]
    return [t for t in prefill_targets if t < 32768]


def run_ab_for_model(
    bin_path: str,
    label: str,
    model_path: Path,
    out_dir: Path,
    port: int,
    prefill_targets: list[int],
    non_nax: bool = False,
    profile: str = "full",
) -> dict:
    if not model_path.exists():
        return {"status": "SKIP", "reason": f"missing {model_path}"}

    meta = read_model_metadata(model_path)
    modes = select_ab_modes(non_nax, meta)
    parity_prompt = (
        "Write a concise Python function `merge_intervals(intervals)` that merges overlapping "
        "closed integer intervals and explain its time complexity in two short sentences."
    )
    results: dict[str, dict] = {}
    prefix_disable_check: dict | None = None

    for mode_name, extra_env in modes:
        log_path = out_dir / f"ab_{label}_{mode_name}.log"
        # On auto_default, omit DMLX_PREFIX_L2=0 so the run proves `--prefix-cache-mb 0
        # --prefix-cache-entries 0` alone disables both L1 RAM and L2 NVMe prefix caches.
        mode_env = extra_env if mode_name == "auto_default" else {**extra_env, "DMLX_PREFIX_L2": "0"}
        env = clean_env(mode_env)
        cmd = [
            bin_path, "serve",
            "--model", str(model_path),
            "--port", str(port),
            "--no-speculative",
            "--prefix-cache-mb", "0",
            "--prefix-cache-entries", "0",
        ]
        with open(log_path, "w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
            try:
                ready_s = wait_ready(f"http://127.0.0.1:{port}", proc)
                http_json(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    {
                        "model": model_path.name,
                        "messages": [{"role": "user", "content": "Say ok"}],
                        "max_tokens": 4,
                        "temperature": 0.0,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                p_body, p_dt = http_json(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    {
                        "model": model_path.name,
                        "messages": [{"role": "user", "content": parity_prompt}],
                        "max_tokens": 96,
                        "temperature": 0.0,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                msg = p_body["choices"][0]["message"]
                parity_text = (msg.get("reasoning_content") or "") + "\n<<CONTENT>>\n" + (msg.get("content") or "")
                p_usage = p_body.get("usage", {})
                (out_dir / f"parity_{label}_{mode_name}.txt").write_text(parity_text, encoding="utf-8")

                pf_rows = []
                decode_curve: dict[str, dict] = {}
                peak_rss_mb = sample_rss_mb(proc.pid)
                cur_targets = mode_prefill_targets(mode_name, prefill_targets, profile)
                for tgt in cur_targets:
                    n_trials = 1 if (profile == "fast" or tgt >= 8192) else 2
                    fuse_decode = (mode_name == "auto_default" and tgt >= 8192)
                    req_timeout = max(300.0, float(tgt) / 15.0 + (120.0 if fuse_decode else 0.0))
                    trials = []
                    for tr in range(n_trials):
                        salt = f"ab_{label}_{mode_name}_{tgt}_t{tr}_{int(time.time())}"
                        prompt = make_unique_prompt(tgt, salt)
                        kv_before, l2_before = read_kv_prefix_stats(log_path)
                        if fuse_decode:
                            dec_row = http_stream_decode(
                                f"http://127.0.0.1:{port}/v1/chat/completions",
                                {
                                    "model": model_path.name,
                                    "messages": [
                                        {"role": "system", "content": f"Cold trial {salt}."},
                                        {"role": "user", "content": prompt + "\nList 40 prime numbers separated by spaces."},
                                    ],
                                    "max_tokens": 48,
                                    "temperature": 0.0,
                                    "chat_template_kwargs": {"enable_thinking": False},
                                },
                                timeout_s=req_timeout,
                            )
                            dt = dec_row["ttft_s"]
                            pt = dec_row["prompt_tokens"]
                            api_ct = dec_row.get("api_cached_tokens", 0)
                            decode_curve[str(tgt)] = {
                                k: v for k, v in dec_row.items() if k != "api_cached_tokens"
                            }
                        else:
                            b, dt = http_json(
                                f"http://127.0.0.1:{port}/v1/chat/completions",
                                {
                                    "model": model_path.name,
                                    "messages": [
                                        {"role": "system", "content": f"Cold trial {salt}."},
                                        {"role": "user", "content": prompt},
                                    ],
                                    "max_tokens": 1,
                                    "temperature": 0.0,
                                    "chat_template_kwargs": {"enable_thinking": False},
                                },
                                timeout_s=req_timeout,
                            )
                            usage = b.get("usage", {})
                            pt = usage.get("prompt_tokens", 0)
                            api_ct = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
                        peak_rss_mb = max(peak_rss_mb, sample_rss_mb(proc.pid))
                        kv_after, l2_after = read_kv_prefix_stats(log_path)
                        kv_reused = max(0, kv_after - kv_before)
                        l2_delta = max(0, l2_after - l2_before)
                        ct = max(api_ct, kv_reused)
                        delta = max(1, pt - ct)
                        trials.append({
                            "prompt_tokens": pt,
                            "cached_tokens": ct,
                            "api_cached_tokens": api_ct,
                            "kv_prefix_reused_tokens": kv_reused,
                            "l2_hit_lines": l2_delta,
                            "delta_tokens": delta,
                            "elapsed_s": round(dt, 4),
                            "prefill_tok_s": round(delta / dt, 1) if dt > 0 else 0.0,
                        })
                    best = max(trials, key=lambda x: x["prefill_tok_s"])
                    pf_rows.append({"target": tgt, "trials": trials, "best": best})

                # On auto_default, verify `--prefix-cache-mb 0 --prefix-cache-entries 0` truly blocks repeat reuse
                # and capture the 1K decode baseline whenever >=8K long-context targets were run.
                if mode_name == "auto_default":
                    if any(t >= 8192 for t in cur_targets):
                        d_salt = f"dec_{label}_1024_{int(time.time())}"
                        d_prompt = make_unique_prompt(1024, d_salt)
                        dec_1k = http_stream_decode(
                            f"http://127.0.0.1:{port}/v1/chat/completions",
                            {
                                "model": model_path.name,
                                "messages": [
                                    {"role": "system", "content": f"Decode scaling {d_salt}."},
                                    {"role": "user", "content": d_prompt + "\nList 40 prime numbers separated by spaces."},
                                ],
                                "max_tokens": 48,
                                "temperature": 0.0,
                                "chat_template_kwargs": {"enable_thinking": False},
                            },
                            timeout_s=300.0,
                        )
                        decode_curve = {
                            "1024": {k: v for k, v in dec_1k.items() if k != "api_cached_tokens"},
                            **decode_curve,
                        }
                        peak_rss_mb = max(peak_rss_mb, sample_rss_mb(proc.pid))
                    rep_sys = make_unique_prompt(1536, f"disable_check_{label}_{int(time.time())}")
                    kv_before, l2_before = read_kv_prefix_stats(log_path)
                    b_r1, dt_r1 = http_json(
                        f"http://127.0.0.1:{port}/v1/chat/completions",
                        {
                            "model": model_path.name,
                            "messages": [
                                {"role": "system", "content": rep_sys},
                                {"role": "user", "content": "Reply one word: one."},
                            ],
                            "max_tokens": 1,
                            "temperature": 0.0,
                            "chat_template_kwargs": {"enable_thinking": False},
                        },
                    )
                    b_r2, dt_r2 = http_json(
                        f"http://127.0.0.1:{port}/v1/chat/completions",
                        {
                            "model": model_path.name,
                            "messages": [
                                {"role": "system", "content": rep_sys},
                                {"role": "user", "content": "Reply one word: two."},
                            ],
                            "max_tokens": 1,
                            "temperature": 0.0,
                            "chat_template_kwargs": {"enable_thinking": False},
                        },
                    )
                    kv_after, l2_after = read_kv_prefix_stats(log_path)
                    pair_kv_reused = max(0, kv_after - kv_before)
                    pair_l2_hits = max(0, l2_after - l2_before)
                    _, total_l2_hits = read_kv_prefix_stats(log_path)
                    ct2 = b_r2.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", 0)
                    passed = (ct2 == 0 and pair_kv_reused == 0 and pair_l2_hits == 0 and total_l2_hits == 0)
                    prefix_disable_check = {
                        "passed": passed,
                        "first_s": round(dt_r1, 3),
                        "second_s": round(dt_r2, 3),
                        "second_cached_tokens": ct2,
                        "pair_kv_reused_tokens": pair_kv_reused,
                        "pair_l2_hit_lines": pair_l2_hits,
                        "total_l2_hit_lines": total_l2_hits,
                        "detail": (
                            f"repeat prompt api_cached={ct2}, kv_reused={pair_kv_reused}, "
                            f"pair_l2={pair_l2_hits}, total_l2={total_l2_hits}, "
                            f"first={dt_r1:.2f}s, second={dt_r2:.2f}s"
                        ),
                    }

                log_text = log_path.read_text(encoding="utf-8", errors="replace")

                key_lines = [
                    ln for ln in log_text.splitlines()
                    if any(k in ln.lower() for k in ("prefill_gemm", "metal4_mpp", "ane_i=", "hybrid ane", "prefix cache hit", "speculative"))
                ][:200]
                comp_toks = p_usage.get("completion_tokens", 0)
                results[mode_name] = {
                    "ready_s": round(ready_s, 2),
                    "peak_rss_mb": peak_rss_mb,
                    "parity_completion_tokens": comp_toks,
                    "parity_elapsed_s": round(p_dt, 3),
                    "parity_tok_s": round(comp_toks / p_dt, 1) if p_dt > 0 else 0.0,
                    "prefill": pf_rows,
                    "prefix_4k": None,
                    "key_log_lines": key_lines,
                    "log": str(log_path),
                }
                if decode_curve:
                    results[mode_name]["decode_curve"] = decode_curve
            finally:
                stop_proc(proc, port=port)

    # Separate L1-enabled, L2-disabled session on auto_default to measure pure in-process 4K prefix reuse.
    pc_log_path = out_dir / f"ab_{label}_prefix4k.log"
    pc_env = clean_env({"DMLX_PREFIX_L2": "0"})
    with open(pc_log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            [bin_path, "serve", "--model", str(model_path), "--port", str(port), "--no-speculative"],
            stdout=lf,
            stderr=subprocess.STDOUT,
            env=pc_env,
        )
        try:
            wait_ready(f"http://127.0.0.1:{port}", proc)
            shared_4k = make_unique_prompt(4096, f"pc4k_{label}_{int(time.time())}")
            b1, dt1 = http_json(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                {
                    "model": model_path.name,
                    "messages": [
                        {"role": "system", "content": shared_4k},
                        {"role": "user", "content": "Answer with one word: alpha."},
                    ],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            pc_kv_before, _ = read_kv_prefix_stats(pc_log_path)
            b2, dt2 = http_json(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                {
                    "model": model_path.name,
                    "messages": [
                        {"role": "system", "content": shared_4k},
                        {"role": "user", "content": "Answer with one word: beta."},
                    ],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            pc_kv_after, _ = read_kv_prefix_stats(pc_log_path)
            results["auto_default"]["prefix_4k"] = {
                "cold_tokens": b1.get("usage", {}).get("prompt_tokens", 0),
                "cold_s": round(dt1, 3),
                "warm_tokens": b2.get("usage", {}).get("prompt_tokens", 0),
                "warm_cached_tokens": b2.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", 0),
                "warm_kv_reused_tokens": max(0, pc_kv_after - pc_kv_before),
                "warm_s": round(dt2, 3),
                "speedup_x": round(dt1 / dt2, 2) if dt2 > 0 else 0.0,
            }
        finally:
            stop_proc(proc, port=port)

    t0_txt = (out_dir / f"parity_{label}_gpu_mpp0.txt").read_text(encoding="utf-8")
    ta_txt = (out_dir / f"parity_{label}_auto_default.txt").read_text(encoding="utf-8")
    if non_nax:
        cmp_name = "auto_default"
        cmp_txt = ta_txt
    else:
        cmp_name = "gpu_mpp1_nax"
        cmp_txt = (out_dir / f"parity_{label}_gpu_mpp1_nax.txt").read_text(encoding="utf-8")
    exact_match = (t0_txt == cmp_txt)
    sim_cmp = round(difflib.SequenceMatcher(None, t0_txt, cmp_txt).ratio(), 4)
    sim_auto = round(difflib.SequenceMatcher(None, t0_txt, ta_txt).ratio(), 4)
    diff_lines = (
        []
        if exact_match
        else list(difflib.unified_diff(t0_txt.splitlines(), cmp_txt.splitlines(), fromfile="gpu_mpp0", tofile=cmp_name, lineterm=""))[:40]
    )
    out = {
        "status": "PASS",
        "model": str(model_path),
        **meta,
        "parity_exact_match": exact_match,
        "parity_similarity": sim_cmp,
        "parity_auto_exact_match": (t0_txt == ta_txt),
        "parity_auto_similarity": sim_auto,
        "parity_diff_preview": diff_lines,
        "prefix_disable_check": prefix_disable_check,
        "modes": results,
    }
    if "ane_mpp0" in results:
        tane_txt = (out_dir / f"parity_{label}_ane_mpp0.txt").read_text(encoding="utf-8")
        out["parity_ane_exact_match"] = (t0_txt == tane_txt)
        out["parity_ane_similarity"] = round(difflib.SequenceMatcher(None, t0_txt, tane_txt).ratio(), 4)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Run reproducible ANE-first / NAX-overlay / PrefixCache A/B benchmark.")
    ap.add_argument("--bin", default="./zig-out/bin/dmlx", help="Path to dmlx binary")
    ap.add_argument("--out-dir", required=True, help="Output directory for logs and summary.json")
    ap.add_argument("--models", default="", help="Optional comma-separated subset of labels (e.g. qwen38_27b,qwen4_35b_a3b)")
    hw_grp = ap.add_mutually_exclusive_group()
    hw_grp.add_argument("--non-nax", action="store_true", help="Override auto-detection and run non-NAX 3-way comparison (gpu_mpp0 / ane_mpp0 / auto_default)")
    hw_grp.add_argument("--force-nax", action="store_true", help="Override auto-detection and run full 4-way NAX comparison (gpu_mpp0 / ane_mpp0 / gpu_mpp1_nax / auto_default)")
    ap.add_argument(
        "--profile",
        choices=("fast", "full"),
        default="full",
        help="Benchmark profile: 'fast' trims slow gpu_mpp0 4K/8K trials and runs 1 trial/target (~3.5x faster); 'full' runs full archive matrix",
    )
    ap.add_argument("--include-8k", action="store_true", help="Include 8192-token cold prefill and 1K vs 8K decode scaling points")
    ap.add_argument("--include-16k", action="store_true", help="Include 16384-token cold prefill point")
    ap.add_argument("--include-32k", action="store_true", help="Include 32768-token cold prefill and decode scaling on auto_default")
    ap.add_argument("--include-64k", action="store_true", help="Include 65536-token cold prefill and decode scaling on auto_default")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = {s.strip() for s in args.models.split(",") if s.strip()}
    prefill_targets = [256, 1024, 4096]
    if args.include_8k:
        prefill_targets.append(8192)
    if args.include_16k:
        prefill_targets.append(16384)
    if args.include_32k:
        prefill_targets.append(32768)
    if args.include_64k:
        prefill_targets.append(65536)

    hw = detect_hardware_profile(args.bin)
    non_nax = True if args.non_nax else (False if args.force_nax else (not hw["has_nax"]))
    hw_class = "non_nax" if non_nax else "nax"
    print(f"Hardware probe: chip={hw['chip']} hardware_class={hw_class} profile={args.profile} (auto_nax={hw['has_nax']})", flush=True)

    summary = {
        "host": os.uname().nodename,
        "chip": hw["chip"],
        "hardware_class": hw_class,
        "profile": args.profile,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "models": {},
    }
    any_failed = False
    for label, candidates, port in DEFAULT_MODELS:
        if selected and label not in selected:
            continue
        path = resolve_model_dir(candidates)
        print(f"=== Benchmarking {label} ({path}) ===", flush=True)
        try:
            res = run_ab_for_model(args.bin, label, path, out_dir, port, prefill_targets, non_nax=non_nax, profile=args.profile)
        except Exception as exc:
            res = {
                "status": "FAIL",
                "model": str(path),
                "error": f"{type(exc).__name__}: {exc}",
            }
        if res.get("status") == "FAIL":
            any_failed = True
        summary["models"][label] = res
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        iso = res.get("prefix_disable_check")
        disable_ok = iso.get("passed") if isinstance(iso, dict) else None
        extra_msg = f" error={res['error']}" if res.get("error") else (f" reason={res['reason']}" if res.get("reason") else "")
        print(
            f"--- {label}: status={res.get('status')} parity={res.get('parity_exact_match')} "
            f"sim={res.get('parity_similarity')} auto_sim={res.get('parity_auto_similarity')} "
            f"disable_ok={disable_ok}{extra_msg}",
            flush=True,
        )
        for mname, mdata in (res.get("modes") or {}).items():
            row_s = ", ".join(
                f"{r['best'].get('delta_tokens', 0)}t(c={r['best'].get('cached_tokens', 0)})={r['best'].get('prefill_tok_s', 0.0)}tok/s"
                for r in mdata.get("prefill", [])
                if isinstance(r.get("best"), dict)
            )
            pc = mdata.get("prefix_4k")
            pc_s = f" | prefix_4k: {pc['cold_s']}s->{pc['warm_s']}s ({pc['speedup_x']}x, api_c={pc.get('warm_cached_tokens', 0)})" if pc else ""
            dc = mdata.get("decode_curve")
            dc_s = ""
            if isinstance(dc, dict) and "1024" in dc:
                d1 = dc["1024"].get("decode_tok_s", 0.0)
                long_ks = sorted((int(k) for k in dc if k.isdigit() and int(k) >= 8192))
                if long_ks and d1:
                    parts = [f"{k//1024}K:{dc[str(k)].get('decode_tok_s', 0.0)}({dc[str(k)].get('decode_tok_s', 0.0)/d1:.2f}x)" for k in long_ks]
                    dc_s = f" | decode 1K={d1} -> {', '.join(parts)}"
            rss = mdata.get("peak_rss_mb")
            rss_s = f", rss={rss}MB" if rss else ""
            print(f"  {mname:14s} (ready={mdata.get('ready_s', 0.0)}s{rss_s}): {row_s}{pc_s}{dc_s}", flush=True)

    print(f"DONE -> {out_dir / 'summary.json'}", flush=True)
    return 1 if any_failed else 0


if __name__ == "__main__":
    sys.exit(main())
