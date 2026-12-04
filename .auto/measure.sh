#!/bin/bash
set -euo pipefail

cd /Users/zouyee/work/code/dmlx

echo "TIMING start build"
zig build qwen4-oracle -Doptimize=ReleaseFast 2>&1 | tail -20
echo "TIMING end build"

echo "TIMING start benchmark"
DMLX_QWEN4_ORACLE="/Users/zouyee/.gemini/antigravity-cli/brain/86b1b6d0-c585-4315-ad1b-7a6581a9897b/scratch/qwen4_oracle.json" \
DMLX_QWEN4_BENCH=1 \
./zig-out/bin/qwen4-oracle-dump
echo "TIMING end benchmark"
