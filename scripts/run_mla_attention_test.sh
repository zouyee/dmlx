#!/bin/bash
# Standalone test of the full MLA attention host orchestration
# (src/metal_infer/mla_attention.m) against a Python golden, in ~2s.
#
# Regenerates the golden + raw layer-0 weights, builds the harness, runs it.
# Use during S7/S8 attention development instead of the ~50s server load.
#
# Usage: bash scripts/run_mla_attention_test.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"
python3 scripts/gen_attn_golden.py "${1:-7}"
BIN="$(mktemp -t mat.XXXXXX)"
LEAVES_OBJ="$(mktemp -t mat_leaves.XXXXXX).o"
DSPARK_OBJ="$(mktemp -t mat_dspark.XXXXXX).o"
RT_OBJ="$(mktemp -t mat_rt.XXXXXX).o"
trap 'rm -f "${BIN}" "${LEAVES_OBJ}" "${DSPARK_OBJ}" "${RT_OBJ}"' EXIT
zig build-obj -O ReleaseFast -I src/metal_infer -femit-bin="${LEAVES_OBJ}" src/metal_infer/c_abi_leaves.zig
zig build-obj -O ReleaseFast -I src/metal_infer -femit-bin="${DSPARK_OBJ}" src/metal_infer/dspark_engine.zig
clang -fobjc-arc -Wno-deprecated-declarations -I src/metal_infer -c src/metal_infer/metal_runtime.m -o "${RT_OBJ}"
clang -framework Metal -framework Foundation -framework Accelerate \
    -Wno-deprecated-declarations -I src/metal_infer -x objective-c \
    scripts/mla_attention_test.m src/metal_infer/mla_attention.m \
    src/metal_infer/engine.c \
    -x none "${RT_OBJ}" "${LEAVES_OBJ}" "${DSPARK_OBJ}" -o "${BIN}"
"${BIN}"
