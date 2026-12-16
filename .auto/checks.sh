#!/bin/bash
set -euo pipefail
zig fmt --check src/server/realtime.zig src/server/realtime_protocol.zig src/server/websocket.zig src/vision_prompt.zig src/tokenizer/chat_template.zig src/models/qwen4.zig src/models/qwen38.zig src/models/qwen38/adapter.zig src/models/inkling2/adapter.zig
python3 -m py_compile tools/skydive_poc/skydive_client.py scripts/test_realtime_production.py .auto/bench_realtime_all_models.py
