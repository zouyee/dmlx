#!/bin/bash
set -euo pipefail

cd /Users/zouyee/work/code/dmlx

echo "TIMING start build"
zig build -Doptimize=ReleaseFast 2>&1 | tail -20
echo "TIMING end build"

echo "TIMING start benchmark"
python3 .auto/bench_all_models_surpass.py
echo "TIMING end benchmark"
