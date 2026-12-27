#!/usr/bin/env bash
# Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
# SPDX-License-Identifier: Apache-2.0
#
# Fast static repository invariant guard (<0.2s). Invoked by
# `zig build check-invariants`, `make test`, CI, and `.git/hooks/pre-commit`.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

python3 - <<'PY'
import os
import re
import sys

errors = []

def fail(rule, detail):
    errors.append(f"[{rule}] {detail}")

# 1. Architecture boundary: 0 .c/.mm/.cpp files and exact 4 ObjC leaf shims under src/.
expected_objc = {
    "src/audio/macos_tts.m",
    "src/metal_infer/ane_shim.m",
    "src/metal_infer/metal_shim.m",
    "src/vision/imageio_decode.m",
}
found_objc = set()
forbidden_native = []
zig_files = []
metal_objc_files = []

for root, _, files in os.walk("src"):
    for fname in sorted(files):
        rel = os.path.join(root, fname).replace(os.sep, "/")
        if fname.endswith((".c", ".mm", ".cpp")):
            forbidden_native.append(rel)
        elif fname.endswith(".m"):
            found_objc.add(rel)
            if rel.startswith("src/metal_infer/"):
                metal_objc_files.append(rel)
        elif fname.endswith(".h") and rel.startswith("src/metal_infer/"):
            metal_objc_files.append(rel)
        elif fname.endswith(".zig"):
            zig_files.append(rel)

if forbidden_native:
    fail("no-c-cpp-files", f"forbidden C/C++/ObjC++ files under src/: {', '.join(sorted(forbidden_native))}")

if found_objc != expected_objc:
    extra = sorted(found_objc - expected_objc)
    missing = sorted(expected_objc - found_objc)
    fail("exact-4-objc-shims", f"expected exact 4 .m shims; extra={extra}, missing={missing}")

if os.path.exists("src/native_main.zig"):
    fail("single-cli", "src/native_main.zig must not exist (dmlx is the single native CLI)")

# Regex patterns checked on comment-stripped code (single-line and multi-line).
re_empty_catch_ml = re.compile(r"\bcatch(?:\s*\|[^|]*\|)?\s*\{\s*\}")
re_zero_pthread = re.compile(r"\bpthread_(?:mutex|cond)_t\s*=\s*\.\{\s*\}")
re_pthread_field_decl = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?:std\.c\.)?pthread_(?:mutex|cond)_t\b")
re_conn_writer = re.compile(r"\.\s*writer\s*\(")
re_raw_pread = re.compile(r"\bstd\.c\.pread\s*\(")
re_raw_pwrite = re.compile(r"\bstd\.c\.pwrite\s*\(")
re_kv_q8 = re.compile(r"\b(?:DMLX_KV_Q8|kvQ8EnvEnabled)\b")
re_objc_fmt_s = re.compile(r'stringWithFormat\s*:\s*@"[^"]*%s')

allowed_pread = {
    "src/native_loader/safetensors.zig",
    "src/metal_infer/nvme_kv_tier.zig",
}
allowed_pwrite = {
    "src/metal_infer/nvme_kv_tier.zig",
}

def strip_zig_comment(line):
    # Strip // comments outside double-quoted string literals.
    in_str = False
    esc = False
    for i, ch in enumerate(line):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "/" and i + 1 < len(line) and line[i + 1] == "/":
                return line[:i]
    return line

for rel in sorted(zig_files):
    with open(rel, "r", encoding="utf-8") as fh:
        raw_lines = fh.read().splitlines()
    stripped_lines = [strip_zig_comment(raw) for raw in raw_lines]
    full_code = "\n".join(stripped_lines)

    for m in re_empty_catch_ml.finditer(full_code):
        lineno = full_code.count("\n", 0, m.start()) + 1
        fail("no-empty-catch", f"{rel}:{lineno}: empty `catch {{}}` swallows errors silently")

    pthread_fields = set(re_pthread_field_decl.findall(full_code))
    re_pthread_field_zero = (
        re.compile(r"\.(?:" + "|".join(re.escape(f) for f in sorted(pthread_fields)) + r")\s*=\s*\.\{\s*\}")
        if pthread_fields
        else None
    )

    for lineno, code in enumerate(stripped_lines, 1):
        if re_zero_pthread.search(code) or (re_pthread_field_zero and re_pthread_field_zero.search(code)):
            fail("no-zero-pthread", f"{rel}:{lineno}: zero-initialized pthread primitive (use PTHREAD_*_INITIALIZER)")
        if rel.startswith("src/server/") and re_conn_writer.search(code):
            fail("no-nonblock-writer", f"{rel}:{lineno}: direct `.writer(` on O_NONBLOCK socket (use writeAllBlocking)")
        if rel not in allowed_pread and re_raw_pread.search(code):
            fail("no-bare-pread", f"{rel}:{lineno}: bare `std.c.pread(` (use safetensors.preadFullFd)")
        if rel not in allowed_pwrite and re_raw_pwrite.search(code):
            fail("no-bare-pwrite", f"{rel}:{lineno}: bare `std.c.pwrite(` (use nvme_kv_tier.pwriteFullFd)")
        if rel != "src/runtime_config.zig" and re_kv_q8.search(code):
            fail("single-kv-q8-config", f"{rel}:{lineno}: KV Q8 env/config must live exclusively in src/runtime_config.zig")

for rel in sorted(metal_objc_files):
    with open(rel, "r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            code = raw.split("//", 1)[0]
            if re_objc_fmt_s.search(code):
                fail("no-objc-percent-s", f"{rel}:{lineno}: avoid stringWithFormat:@\"%s\" on shader source (use stringWithUTF8String:)")

if errors:
    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)
    print(f"[check-invariants] FAILED ({len(errors)} violation(s))", file=sys.stderr)
    sys.exit(1)

print(
    f"[check-invariants] OK ({len(zig_files)} .zig files, 0 .c/.mm/.cpp, "
    f"{len(found_objc)} ObjC leaf shims, 0 violations)"
)
PY

# Verify built dmlx binary links zero libmlx/libmlxc libraries when present.
if [[ -f "zig-out/bin/dmlx" ]] && command -v otool >/dev/null 2>&1; then
    if otool -L "zig-out/bin/dmlx" | grep -qE 'libmlx'; then
        echo "ERROR: [no-libmlx] zig-out/bin/dmlx unexpectedly links libmlx/libmlxc" >&2
        exit 1
    fi
    echo "[check-invariants] Binary linkage OK (zig-out/bin/dmlx: zero libmlx)"
fi
