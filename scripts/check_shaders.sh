#!/usr/bin/env bash
# Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
# SPDX-License-Identifier: Apache-2.0
#
# Compile-time syntax & pure-ASCII validation for all standalone `.metal` shaders
# under `src/metal_infer/shaders/`. Invoked by `zig build check-shaders`.
set -euo pipefail

DIR="src/metal_infer/shaders"
TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

# 1. Pure-ASCII check on every .metal file (prevents macOS UTF-8 truncation bugs).
python3 - "$DIR" <<'PY'
import glob, sys, os
root = sys.argv[1]
files = sorted(glob.glob(os.path.join(root, "*.metal"))) + ["src/models/moe_kernel.metal"]
assert len(files) >= 20, f"expected >=20 .metal shaders, found {len(files)}"
for path in files:
    raw = open(path, "rb").read()
    for i, b in enumerate(raw):
        if b >= 0x80:
            print(f"ERROR: non-ASCII byte 0x{b:02x} at offset {i} in {path}", file=sys.stderr)
            sys.exit(1)
print(f"[check-shaders] ASCII OK ({len(files)} shaders)")
PY

if ! xcrun -sdk macosx --find metal >/dev/null 2>&1; then
    echo "[check-shaders] xcrun metal not available on this host; skipping syntax compile"
    exit 0
fi

# Detect whether the installed Metal toolchain supports -std=metal4.0.
HAS_METAL4=0
if echo "kernel void _probe(){}" | xcrun -sdk macosx metal -x metal -std=metal4.0 -fsyntax-only - >/dev/null 2>&1; then
    HAS_METAL4=1
fi

check_unit() {
    local name="$1"
    local std_ver="$2"
    shift 2
    local out="$TMPDIR/${name}.metal"
    : > "$out"
    for f in "$@"; do
        cat "$DIR/$f" >> "$out"
        printf '\n' >> "$out"
    done
    xcrun -sdk macosx metal -std="$std_ver" -Wno-unused-function -fsyntax-only "$out"
    echo "  [OK] $name ($std_ver)"
}

# Standalone units (no preamble)
check_unit "metal_common"           "metal3.2" metal_common.metal
check_unit "metal_prefill_gemm"     "metal3.2" metal_prefill_gemm.metal
check_unit "metal_prefill_attn"     "metal3.1" metal_prefill_attn.metal
check_unit "metal_gqa_decode"       "metal3.1" metal_gqa_decode.metal
check_unit "multimodal_native"      "metal3.2" multimodal_native.metal
check_unit "graph_ops"              "metal3.2" graph_ops.metal
check_unit "qwen4_ane"              "metal3.2" qwen4_ane.metal
check_unit "ane_split"              "metal3.2" ane_split.metal
xcrun -sdk macosx metal -std=metal3.1 -Wno-unused-function -fsyntax-only src/models/moe_kernel.metal
echo "  [OK] dsv4_moe_kernel (metal3.1)"

# Units prepended with metal_common
check_unit "metal_kv_kernels"       "metal3.2" metal_common.metal metal_kv_kernels.metal
check_unit "metal_lmhead"           "metal3.2" metal_common.metal metal_lmhead.metal
check_unit "code2wav_native"        "metal3.2" metal_common.metal code2wav_native.metal
check_unit "dflash2_native"         "metal3.2" metal_common.metal dflash2_native.metal
check_unit "qwen4_verify"           "metal3.2" metal_common.metal qwen4_verify.metal
check_unit "qwen4_dspine2"          "metal3.2" metal_common.metal qwen4_dspine2.metal
check_unit "qwen38_verify"          "metal3.2" metal_common.metal qwen38_verify.metal
check_unit "inkling2_verify"        "metal3.2" metal_common.metal inkling2_verify.metal
check_unit "qwen3_omni_verify"      "metal3.2" metal_common.metal qwen3_omni_verify.metal

# Units prepended with metal_common + metal_kv_kernels
check_unit "muse_glimmer_verify"    "metal3.2" metal_common.metal metal_kv_kernels.metal muse_glimmer_verify.metal
check_unit "gemma4_verify"          "metal3.2" metal_common.metal metal_kv_kernels.metal gemma4_verify.metal

# Metal 4.0 MPP units
if [[ "$HAS_METAL4" == "1" ]]; then
    check_unit "metal_prefill_gemm_mpp" "metal4.0" metal_prefill_gemm_mpp.metal
    check_unit "qwen38_verify_mpp"      "metal4.0" qwen38_verify_mpp.metal
else
    echo "  [SKIP] Metal 4.0 MPP shaders (toolchain lacks -std=metal4.0)"
fi

echo "[check-shaders] ALL SHADERS PASSED"
