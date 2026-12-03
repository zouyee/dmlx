#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p artifacts/ane_dynamic_ffn_probe_20261203
clang -fobjc-arc -O2 -Wall -Wextra \
  -framework Foundation -framework IOSurface -framework Metal \
  tests/test_ane_dynamic_ffn.m -o artifacts/ane_dynamic_ffn_probe_20261203/test_ane_dynamic_ffn
artifacts/ane_dynamic_ffn_probe_20261203/test_ane_dynamic_ffn "$@"
