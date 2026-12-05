#!/bin/bash
set -euo pipefail

cd /Users/zouyee/work/code/dmlx

echo "TIMING start build"
zig build -Doptimize=ReleaseFast 2>&1 | tail -20
echo "TIMING end build"

echo "TIMING start benchmark"
python3 - <<'EOF'
import json, os, re, subprocess, sys, time, urllib.request

MODEL = "/Users/zouyee/models/Qwen3.8-27B-4bit"
DSPINE = "/Users/zouyee/.cache/huggingface/hub/models--tencent--Qwen3.8-27B-DSpine-b16/snapshots/260a6c23070ca873ff1a5f33b7119ac3f6a245ee"
PORT = 18096
N_DRAFTS = os.environ.get("DMLX_DSPINE_N", "7")
LOG = "/tmp/dmlx_qwen38_dspine_bench.log"

subprocess.run(["pkill", "-f", f"--port {PORT}"], stderr=subprocess.DEVNULL)
time.sleep(0.5)

env = os.environ.copy()
env["DMLX_QWEN38_DSPINE_DIR"] = DSPINE
env["DMLX_MTP_FIXED_N"] = "1"
env["DMLX_WARMUP_MAX_TOKENS"] = "0"

with open(LOG, "w") as lf:
    proc = subprocess.Popen(
        ["./zig-out/bin/dmlx", "serve", "--model", MODEL,
         "--speculative-mtp", N_DRAFTS,
         "--prefix-cache-entries", "0", "--prefix-cache-mb", "0",
         "--port", str(PORT)],
        env=env, stdout=lf, stderr=subprocess.STDOUT,
    )

def get_rss_gb(pid):
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return int(out) / (1024.0 * 1024.0)
    except Exception:
        return 0.0

try:
    for _ in range(180):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=1)
            break
        except Exception:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited early rc={proc.returncode}")
            time.sleep(0.5)
    else:
        raise RuntimeError("server startup timeout")

    sys.path.insert(0, "/Users/zouyee/.gemini/antigravity-cli/brain/86b1b6d0-c585-4315-ad1b-7a6581a9897b/scratch")
    import bench_qwen38_df2 as b
    url = f"http://127.0.0.1:{PORT}"
    b.stream_chat_request(url, "qwen38", {
        "id": "warmup", "temperature": 0.0, "seed": 1, "thinking": False,
        "max_tokens": 8, "messages": [{"role": "user", "content": "Hi"}],
    }, timeout_s=180.0)

    case = [c for c in b.build_cases("core") if c["id"] == "short_greedy"][0]
    r = b.stream_chat_request(url, "qwen38", case, timeout_s=300.0)
    rss = get_rss_gb(proc.pid)
    if rss > 34.0:
        raise RuntimeError(f"OOM guard exceeded: rss={rss:.2f} GB > 34.0 GB")
    txt = r.get("text", "")
    if "class RingBuffer" not in txt and "RingBuffer" not in txt:
        raise RuntimeError(f"Correctness gate failed: unexpected output preview={txt[:160]!r}")
finally:
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except Exception:
        proc.kill()
        proc.wait()

log_text = open(LOG).read()
m_mtp = list(re.finditer(
    r"MTP request (\d+): acceptance ([0-9.]+)% \((\d+)/(\d+) drafts\); ms/round draft=([0-9.]+) verify=([0-9.]+) accept=([0-9.]+) commit=([0-9.]+)",
    log_text,
))
draft_ms = verify_ms = accept_ms = accept_pct = emit_per_round = 0.0
if m_mtp:
    last = m_mtp[-1]
    accept_pct = float(last.group(2))
    acc_n, tot_n = int(last.group(3)), int(last.group(4))
    draft_ms = float(last.group(5))
    verify_ms = float(last.group(6))
    accept_ms = float(last.group(7))
    n_d = int(N_DRAFTS)
    emit_per_round = 1.0 + (accept_pct / 100.0) * n_d

print(f"METRIC decode_tok_s={r['decode_tok_s']:.2f}")
print(f"METRIC e2e_tok_s={r['e2e_tok_s']:.2f}")
print(f"METRIC ttft_ms={r['ttft_ms']:.1f}")
print(f"METRIC draft_ms={draft_ms:.2f}")
print(f"METRIC verify_ms={verify_ms:.2f}")
print(f"METRIC accept_ms={accept_ms:.2f}")
print(f"METRIC accept_pct={accept_pct:.1f}")
print(f"METRIC emit_per_round={emit_per_round:.2f}")
print(f"METRIC rss_gb={rss:.2f}")
EOF
echo "TIMING end benchmark"
