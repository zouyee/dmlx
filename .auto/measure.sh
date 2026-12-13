#!/bin/bash
set -euo pipefail

cd /Users/zouyee/work/code/dmlx

if [ -z "${MLX_C_PREFIX:-}" ]; then
  MLX_C_PREFIX="$(brew --prefix mlx-c 2>/dev/null || true)"
  export MLX_C_PREFIX
fi

echo "TIMING start build"
zig build -Doptimize=ReleaseFast 2>&1 | tail -20
echo "TIMING end build"

echo "TIMING start benchmark"
python3 - <<'EOF'
import importlib.util, json, os, re, statistics, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path("/Users/zouyee/work/code/dmlx")
MODEL = "/Users/zouyee/models/Qwen4-35B-A3B-4bit"
PORT = 18098
BASE_URL = f"http://127.0.0.1:{PORT}"
OUT_DIR = Path("/tmp/dmlx_qwen4_prefill_auto")
LOG = OUT_DIR / "server.log"
OUT_DIR.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location("h2h", ROOT / "artifacts/qwen4_splash_h2h_20261211/h2h_bench.py")
h2h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h2h)

# Kill any lingering server on PORT
res = subprocess.run(["lsof", "-nP", f"-iTCP:{PORT}", "-sTCP:LISTEN", "-t"], capture_output=True, text=True)
for pid_s in res.stdout.split():
    try:
        os.kill(int(pid_s), 15)
    except Exception:
        pass
if res.stdout.strip():
    time.sleep(0.8)

def rss_gb(pid: int) -> float:
    r = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    return int(r.stdout.strip()) / 1048576.0 if r.stdout.strip() else 0.0

env = os.environ.copy()
env["DMLX_QWEN4_PREFILL_TRACE"] = "1"
with LOG.open("w") as lf:
    proc = subprocess.Popen(
        [str(ROOT / "zig-out/bin/dmlx"), "serve", "--model", MODEL,
         "--mlx", "--speculative-mtp", "7", "--port", str(PORT)],
        cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT,
    )

try:
    for _ in range(360):
        try:
            urllib.request.urlopen(f"{BASE_URL}/v1/models", timeout=1).close()
            break
        except Exception:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited early rc={proc.returncode}; see {LOG}")
            time.sleep(0.5)
    else:
        raise RuntimeError("server startup timeout")

    # Warmup (2 short requests to stabilize GPU clocks & caches)
    for _ in range(2):
        h2h.stream_once(BASE_URL, "qwen4", "Say hello in five words.", 0.0, 32, 1)

    runs = []
    peak_rss = rss_gb(proc.pid)
    for cat, prompts in (("code", h2h.CODE_PROMPTS), ("text", h2h.TEXT_PROMPTS)):
        for pid_name, prompt in prompts:
            for rep in range(2):
                r = h2h.stream_once(BASE_URL, "qwen4", prompt, 0.0, 256, 42 + rep)
                r.update(category=cat, prompt_id=pid_name, rep=rep)
                runs.append(r)
                peak_rss = max(peak_rss, rss_gb(proc.pid))
                print(f"T=0 {pid_name} rep{rep}: ttft={r['ttft_ms']:.1f}ms decode={r['decode_tok_s']:.1f} tok/s", flush=True)

    # Strict greedy determinism check
    for pid_name, _ in h2h.CODE_PROMPTS + h2h.TEXT_PROMPTS:
        shas = {r["text_sha1"] for r in runs if r["prompt_id"] == pid_name}
        if len(shas) != 1:
            raise RuntimeError(f"non-deterministic greedy output for {pid_name}")

    # Sampled code guard (T=1.0, top_p=0.95)
    samp = h2h.stream_once(BASE_URL, "qwen4", h2h.CODE_PROMPTS[0][1], 1.0, 256, 101)
    peak_rss = max(peak_rss, rss_gb(proc.pid))
    print(f"T=1.0 code_lru_ttl: ttft={samp['ttft_ms']:.1f}ms decode={samp['decode_tok_s']:.1f} tok/s", flush=True)

    # X-post file_repeat guard (compact 80-line version for fast turnaround)
    file_lines = ["<!DOCTYPE html>", "<html>", "<head>", "<title>Neon Scene</title>", "<style>"]
    for i in range(60):
        file_lines.append(f"    .layer-{i} {{ transform: translateY({i * 3}px); opacity: 0.{(i * 37) % 10}{i % 10}; z-index: {i}; }}")
    file_lines += ["</style>", "</head>", "<body>", "<canvas id='scene'></canvas>", "<script>"]
    for i in range(60):
        file_lines.append(f"const particle_{i} = {{ x: {(i * 13) % 800}, y: {(i * 29) % 600}, vx: 0.{i % 9}5, hue: {(i * 7) % 360} }};")
    file_lines += ["</script>", "</body>", "</html>"]
    file_prompt = (
        "Here is the current content of scene.html:\n```html\n" + "\n".join(file_lines) +
        "\n```\nChange only the title from 'Neon Scene' to 'Aurora Scene'. "
        "Output the COMPLETE updated file inside one ```html code block; do not omit or shorten anything."
    )
    frep = h2h.stream_once(BASE_URL, "qwen4", file_prompt, 0.0, 1200, 555)
    peak_rss = max(peak_rss, rss_gb(proc.pid))
    print(f"file_repeat: ttft={frep['ttft_ms']:.1f}ms decode={frep['decode_tok_s']:.1f} tok/s n={frep['completion_tokens']}", flush=True)
    if frep["completion_tokens"] < 50:
        raise RuntimeError(f"file_repeat truncated/crashed: completion_tokens={frep['completion_tokens']}")

    if peak_rss > 34.0:
        raise RuntimeError(f"RSS {peak_rss:.2f} GB exceeded 34.0 GB cap")

    log_text = LOG.read_text(errors="replace")
    for marker in ("native single-CB Metal drafter initialized", "Zero-MLX Single-CB Native Metal"):
        if marker not in log_text:
            raise RuntimeError(f"required fast path missing: {marker}")
    for bad in ("drafter is greedy-only", "slower than plain"):
        if bad in log_text:
            raise RuntimeError(f"silent fallback detected: {bad}")

    short_ttft = statistics.median([r["ttft_ms"] for r in runs])
    greedy_code = statistics.median([r["decode_tok_s"] for r in runs if r["category"] == "code"])
    greedy_text = statistics.median([r["decode_tok_s"] for r in runs if r["category"] == "text"])

    print(f"METRIC short_ttft_ms={short_ttft:.2f}")
    print(f"METRIC greedy_code_tok_s={greedy_code:.2f}")
    print(f"METRIC greedy_text_tok_s={greedy_text:.2f}")
    print(f"METRIC sampled_code_tok_s={samp['decode_tok_s']:.2f}")
    print(f"METRIC file_repeat_tok_s={frep['decode_tok_s']:.2f}")
    print(f"METRIC file_repeat_ttft_ms={frep['ttft_ms']:.2f}")
    print(f"METRIC rss_gb={peak_rss:.2f}")
finally:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
            proc.wait()
EOF
echo "TIMING end benchmark"
