#!/bin/bash
# Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
# SPDX-License-Identifier: Apache-2.0
#
# Pure-Zig Metal DeepSeek-V4 MLA, KV transaction, streaming MoE, DSpark, and
# synthetic 2-layer end-to-end verification suite.
#
# Usage: bash scripts/run_mla_attention_test.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

zig build test-native-only -Dtest-filter=Dsv4KvCache
zig build test-native-only -Dtest-filter=Dsv4Mla
zig build test-native-only -Dtest-filter=Dsv4MoeExecutor
zig build test-native-only -Dtest-filter=DSpark
zig build test-native-only -Dtest-filter=Dsv4NativeRunner
echo "[run_mla_attention_test] ALL DSV4 PURE-ZIG METAL TESTS PASSED"
