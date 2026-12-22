#!/bin/bash
set -euo pipefail

zig fmt --check src/metal_infer/muse_glimmer_verify.zig src/models/muse_glimmer/native_runner.zig src/metal_infer/metal_prefill_attn.zig src/metal_infer/metal_prefill_gemm.zig
zig build test-native-only 2>&1 | tail -40
