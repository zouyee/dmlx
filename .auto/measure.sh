#!/bin/bash
set -euo pipefail

echo "TIMING start build $(python3 -c 'import time; print(int(time.time()*1000))')"
zig build -Doptimize=ReleaseFast
echo "TIMING end build $(python3 -c 'import time; print(int(time.time()*1000))')"

echo "TIMING start benchmark $(python3 -c 'import time; print(int(time.time()*1000))')"
python3 .auto/bench_realtime_all_models.py
echo "TIMING end benchmark $(python3 -c 'import time; print(int(time.time()*1000))')"
