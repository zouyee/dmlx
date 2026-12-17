#!/bin/bash
set -euo pipefail
cd /Users/zouyee/work/code/dmlx

echo "TIMING start build"
zig build -Doptimize=ReleaseFast
echo "TIMING end build"

echo "TIMING start bench"
python3 .auto/bench_qwen3_omni_decode.py
echo "TIMING end bench"
