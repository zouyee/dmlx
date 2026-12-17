#!/bin/bash
set -euo pipefail
cd /Users/zouyee/work/code/dmlx

zig fmt --check src/models/qwen3_omni
zig build test -Dtest-filter=qwen3_omni
