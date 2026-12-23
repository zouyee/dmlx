#!/bin/bash
set -euo pipefail

zig fmt --check src/models/qwen4/ src/models/common/ src/metal_infer/ src/engine/
zig build test-native-only 2>&1 | tail -40
