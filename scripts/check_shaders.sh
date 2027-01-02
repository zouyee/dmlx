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

METAL_BIN="$(xcrun -sdk macosx --find metal 2>/dev/null || true)"
if [[ -z "$METAL_BIN" ]]; then
    echo "[check-shaders] xcrun metal not available on this host; skipping syntax compile"
    exit 0
fi

# Detect whether the installed Metal toolchain supports -std=metal4.0.
HAS_METAL4=0
if echo "kernel void _probe(){}" | "$METAL_BIN" -x metal -std=metal4.0 -fsyntax-only - >/dev/null 2>&1; then
    HAS_METAL4=1
fi

PIDS=()
NAMES=()
STDS=()

spawn_unit() {
    local name="$1"
    local std_ver="$2"
    shift 2
    local out="$TMPDIR/${name}.metal"
    local log="$TMPDIR/${name}.log"
    : > "$out"
    for f in "$@"; do
        if [[ "$f" == /* || "$f" == src/* ]]; then
            cat "$f" >> "$out"
        else
            cat "$DIR/$f" >> "$out"
        fi
        printf '\n' >> "$out"
    done
    "$METAL_BIN" -std="$std_ver" -Wno-unused-function -fsyntax-only "$out" >"$log" 2>&1 &
    PIDS+=("$!")
    NAMES+=("$name")
    STDS+=("$std_ver")
}

# Standalone units (no preamble)
spawn_unit "metal_common"           "metal3.2" metal_common.metal
printf '#define DMLX_COMMON_HELPERS_ONLY 1\n' > "$TMPDIR/helpers_only_def.metal"
spawn_unit "metal_prefill_attn"     "metal3.1" "$TMPDIR/helpers_only_def.metal" metal_common.metal metal_prefill_attn.metal
spawn_unit "multimodal_native"      "metal3.2" multimodal_native.metal
spawn_unit "qwen4_ane"              "metal3.2" qwen4_ane.metal
spawn_unit "ane_split"              "metal3.2" ane_split.metal
spawn_unit "dsv4_moe_kernel"        "metal3.1" src/models/moe_kernel.metal

# Units prepended with metal_common
spawn_unit "metal_prefill_gemm"     "metal3.2" metal_common.metal metal_prefill_gemm.metal
spawn_unit "graph_ops"              "metal3.2" metal_common.metal graph_ops.metal
spawn_unit "metal_kv_kernels"       "metal3.2" metal_common.metal metal_kv_kernels.metal
spawn_unit "metal_gqa_decode"       "metal3.2" metal_common.metal metal_gqa_decode.metal
spawn_unit "metal_lmhead"           "metal3.2" metal_common.metal metal_lmhead.metal
spawn_unit "code2wav_native"        "metal3.2" metal_common.metal code2wav_native.metal
spawn_unit "dflash2_native"         "metal3.2" metal_common.metal dflash2_native.metal
spawn_unit "qwen4_verify"           "metal3.2" metal_common.metal qwen4_verify.metal
spawn_unit "qwen4_dspine2"          "metal3.2" metal_common.metal qwen4_dspine2.metal
spawn_unit "qwen38_verify"          "metal3.2" metal_common.metal qwen38_verify.metal
spawn_unit "inkling2_verify"        "metal3.2" metal_common.metal inkling2_verify.metal
spawn_unit "qwen3_omni_verify"      "metal3.2" metal_common.metal qwen3_omni_verify.metal

# Units prepended with metal_common + metal_kv_kernels
spawn_unit "muse_glimmer_verify"    "metal3.2" metal_common.metal metal_kv_kernels.metal muse_glimmer_verify.metal
spawn_unit "gemma4_verify"          "metal3.2" metal_common.metal metal_kv_kernels.metal gemma4_verify.metal

# Metal 4.0 MPP units
if [[ "$HAS_METAL4" == "1" ]]; then
    spawn_unit "metal_prefill_gemm_mpp" "metal4.0" metal_prefill_gemm_mpp.metal
    spawn_unit "metal_prefill_attn_mpp" "metal4.0" metal_prefill_attn_mpp.metal
    spawn_unit "multimodal_native_mpp"  "metal4.0" multimodal_native_mpp.metal
    printf '#define DMLX_PAGED_ATTN_MPP 1\n' > "$TMPDIR/paged_mpp_def.metal"
    spawn_unit "metal_paged_attn_mpp"   "metal4.0" "$TMPDIR/paged_mpp_def.metal" metal_prefill_attn_mpp.metal
else
    echo "  [SKIP] Metal 4.0 MPP shaders (toolchain lacks -std=metal4.0)"
fi

FAILED=0
for i in "${!PIDS[@]}"; do
    if wait "${PIDS[$i]}"; then
        echo "  [OK] ${NAMES[$i]} (${STDS[$i]})"
    else
        echo "  [FAIL] ${NAMES[$i]} (${STDS[$i]})" >&2
        cat "$TMPDIR/${NAMES[$i]}.log" >&2
        FAILED=1
    fi
done
if [[ "$FAILED" != "0" ]]; then
    exit 1
fi

echo "[check-shaders] ALL SHADERS PASSED"
