#!/usr/bin/env python3
"""Compare DFlash2 acceptance after GPU-only vs ANE-split prefill on several 8k prompts.

Usage: ane_split_acceptance.py OUT_DIR
Runs arm A (GPU) then arm B (DMLX_ANE_SPLIT=1), one server each, serially.
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".auto"))
import bench_qwen38_df2 as bench  # noqa: E402

MODEL = "/Users/zouyee/models/Qwen3.8-27B-4bit"
DF2 = "/Users/zouyee/.cache/huggingface/hub/models--z-lab--Qwen3.8-27B-DFlash2/snapshots/50307d4c4cde6860d4eee73e2547cd786fe8e8a4"
PORT = 19150
SOURCES = [
    ["src/engine/engine_loop.zig"],
    ["src/models/qwen38_gdn.zig"],
    ["src/models/qwen38_dflash2.zig"],
    ["docs/TTFT-OPTIMIZATION.md", "docs/BENCHMARK.md", "src/server/streaming.zig"],
]
QUESTION = "Summarize the main data structures in the following source and list three risky edge cases:\n"


def context(files, chars=31000):
    text = ""
    for f in files:
        text += f"\n--- FILE: {f} ---\n" + (ROOT / f).read_text(errors="ignore")
    return text[:chars]


def cases():
    out = []
    for i, files in enumerate(SOURCES):
        msg = [{"role": "user", "content": QUESTION + context(files)}]
        out.append({"id": f"p{i}_greedy", "temperature": 0.0, "seed": 42, "thinking": False, "max_tokens": 256, "messages": msg})
        for seed in (1, 2):
            out.append({"id": f"p{i}_s{seed}", "temperature": 0.8, "seed": seed, "thinking": False, "max_tokens": 256, "messages": msg})
    return out


def wait_ready(proc):
    for _ in range(480):
        if proc.poll() is not None:
            raise RuntimeError("server exited")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2).read()
            return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("server not ready")


def run_arm(arm, out_dir):
    if subprocess.run(["pgrep", "-f", "[s]erve --model"], capture_output=True).returncode == 0:
        raise RuntimeError("a server is already running")
    env = dict(os.environ, DMLX_QWEN38_DFLASH2_DIR=DF2, DMLX_WARMUP_MAX_TOKENS="0")
    if arm == "B":
        env["DMLX_ANE_SPLIT"] = "1"
    log_path = out_dir / f"server_{arm}.log"
    with open(log_path, "w") as log:
        proc = subprocess.Popen([str(ROOT / "zig-out/bin/dmlx"), "serve", "--model", MODEL, "--speculative-mtp", "7",
                                 "--prefix-cache-entries", "0", "--prefix-cache-mb", "0", "--system-mem-guard", "0",
                                 "--port", str(PORT)], stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        wait_ready(proc)
        rows = []
        for case in cases():
            r = bench.stream_chat_request(f"http://127.0.0.1:{PORT}", "m", case, timeout_s=900.0)
            rows.append({"arm": arm, "id": case["id"], "ttft_ms": r["ttft_ms"], "decode_tok_s": r["decode_tok_s"], "text": r["text"]})
            print(json.dumps({k: v for k, v in rows[-1].items() if k != "text"}), flush=True)
    finally:
        proc.terminate()
        proc.wait(timeout=60)
    acc = [(int(a), int(b)) for a, b in re.findall(r"acceptance [\d.]+% \((\d+)/(\d+) drafts\)", log_path.read_text())]
    if len(acc) != len(rows):
        raise RuntimeError(f"expected {len(rows)} acceptance lines, got {len(acc)}")
    for row, (a, b) in zip(rows, acc):
        row["accepted"], row["drafted"] = a, b
    return rows


def main():
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = run_arm("A", out_dir)
    time.sleep(30)
    rows += run_arm("B", out_dir)
    (out_dir / "rows.json").write_text(json.dumps(rows, indent=1))
    by = {(r["arm"], r["id"]): r for r in rows}
    print(f"{'case':<12} {'A acc':>7} {'B acc':>7} {'A tok/s':>8} {'B tok/s':>8} same_text")
    tot = {"A": [0, 0], "B": [0, 0]}
    for case in cases():
        a, b = by[("A", case["id"])], by[("B", case["id"])]
        for arm, r in (("A", a), ("B", b)):
            tot[arm][0] += r["accepted"]
            tot[arm][1] += r["drafted"]
        print(f"{case['id']:<12} {a['accepted'] / a['drafted']:>7.3f} {b['accepted'] / b['drafted']:>7.3f} "
              f"{a['decode_tok_s']:>8.2f} {b['decode_tok_s']:>8.2f} {a['text'] == b['text']}")
    print("total acceptance A %.4f B %.4f" % (tot["A"][0] / tot["A"][1], tot["B"][0] / tot["B"][1]))


main()
