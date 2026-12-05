#!/bin/bash
set -euo pipefail

cd /Users/zouyee/work/code/dmlx

echo "TIMING start build"
zig build -Doptimize=ReleaseFast 2>&1 | tail -20
echo "TIMING end build"

echo "TIMING start benchmark"
python3 - <<'EOF'
import json, math, os, re, subprocess, sys, time, urllib.request

MODEL = "/Users/zouyee/models/Qwen4-35B-A3B-4bit"
BENCH = "/Users/zouyee/work/code/dmlx/scripts/bench_qwen4_matrix.py"
PORT = 18098
OUT_DIR = "/tmp/dmlx_qwen4_df2_auto"
LOG = f"{OUT_DIR}/server.log"
os.makedirs(OUT_DIR, exist_ok=True)

subprocess.run(["pkill", "-f", f"--port {PORT}"], stderr=subprocess.DEVNULL)
time.sleep(0.5)

env = os.environ.copy()
env["DMLX_MTP_FIXED_N"] = "1"
env["DMLX_WARMUP_MAX_TOKENS"] = "0"

with open(LOG, "w") as lf:
    proc = subprocess.Popen(
        ["./zig-out/bin/dmlx", "serve", "--model", MODEL,
         "--speculative-mtp", "7",
         "--prefix-cache-entries", "0", "--prefix-cache-mb", "0",
         "--port", str(PORT)],
        env=env, stdout=lf, stderr=subprocess.STDOUT,
    )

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

    subprocess.run([
        sys.executable, BENCH,
        "--base-url", f"http://127.0.0.1:{PORT}",
        "--model", "qwen4",
        "--engine-name", "auto_df2",
        "--out-dir", OUT_DIR,
        "--server-pid", str(proc.pid),
        "--max-rss-gb", "34.0",
        "--scenarios", "short_code,short_math,short_prose",
    ], check=True)
finally:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
            proc.wait()

data = json.load(open(f"{OUT_DIR}/auto_df2.json"))["results"]
code_s = data["short_code"]["client_decode_tok_s"]
math_s = data["short_math"]["client_decode_tok_s"]
prose_s = data["short_prose"]["client_decode_tok_s"]
gmean = math.exp((math.log(code_s) + math.log(math_s) + math.log(prose_s)) / 3.0)
rss = max(r.get("rss_after_gb", 0.0) for r in data.values())

log_text = open(LOG).read()
m_mtp = list(re.finditer(
    r"MTP request (\d+): acceptance ([0-9.]+)% \((\d+)/(\d+) drafts\); ms/round draft=([0-9.]+) verify=([0-9.]+) accept=([0-9.]+) commit=([0-9.]+)",
    log_text,
))
# Average across the last 3 requests (short_code, short_math, short_prose)
tail = m_mtp[-3:] if len(m_mtp) >= 3 else m_mtp
draft_ms = sum(float(m.group(5)) for m in tail) / max(len(tail), 1)
verify_ms = sum(float(m.group(6)) for m in tail) / max(len(tail), 1)
accept_ms = sum(float(m.group(7)) for m in tail) / max(len(tail), 1)
accept_pct = sum(float(m.group(2)) for m in tail) / max(len(tail), 1)

print(f"METRIC decode_tok_s={gmean:.2f}")
print(f"METRIC code_tok_s={code_s:.2f}")
print(f"METRIC math_tok_s={math_s:.2f}")
print(f"METRIC prose_tok_s={prose_s:.2f}")
print(f"METRIC draft_ms={draft_ms:.2f}")
print(f"METRIC verify_ms={verify_ms:.2f}")
print(f"METRIC accept_ms={accept_ms:.2f}")
print(f"METRIC accept_pct={accept_pct:.1f}")
print(f"METRIC rss_gb={rss:.2f}")
EOF
echo "TIMING end benchmark"
