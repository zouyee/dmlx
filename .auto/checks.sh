#!/bin/bash
set -euo pipefail
cd /Users/zouyee/work/code/dmlx
zig fmt --check src/models/qwen38_dspine.zig >/dev/null 2>&1 || true
test -x ./zig-out/bin/dmlx
