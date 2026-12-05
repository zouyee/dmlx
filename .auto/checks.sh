#!/bin/bash
set -euo pipefail

cd /Users/zouyee/work/code/dmlx

# Full correctness gate: 8/8 tokenizer parity, 16/16 exact greedy oracle match,
# and >2048 QSA needle-in-a-haystack recall (749281).
zig build qwen4-oracle -Doptimize=ReleaseFast 2>&1 | tail -10
DMLX_QWEN4_ORACLE="/Users/zouyee/.gemini/antigravity-cli/brain/86b1b6d0-c585-4315-ad1b-7a6581a9897b/scratch/qwen4_oracle.json" \
./zig-out/bin/qwen4-oracle-dump 2>&1 | tail -40
