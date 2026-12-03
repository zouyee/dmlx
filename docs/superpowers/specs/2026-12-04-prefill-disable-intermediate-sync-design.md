# GPU-only Prefill 禁用中间 drain 设计

日期：2026-12-04
状态：待书面审阅

## 目标

验证 `DMLX_PREFILL_SYNC_EVERY=0` 是否能减少 GPU-only prefill 的 48 次中间 pipeline drain，同时保持输出、内存和峰值稳定性。只在实测有效时将默认 cadence 从 8 改为 0，不隐藏到用户必须设置的性能开关后。

## 证据与范围

- 当前每 8 个 GDN 层及最后一层调用同步；最后一层始终同步。
- 源码注释指出中间 drain 可能是历史内存问题修复后的遗留行为，需要重新测量。
- 2k TTFT 当前约 16.5s，8k 约 66s；本实验只验证一个独立小结构点，不预期单靠它达到 Splash 的 7.1s/26s。
- 不修改 QMM、GDN recurrence、chunk 调度、ANE、verify 或 tree。

## 实验设计

- A1/A2：不设置 `DMLX_PREFILL_SYNC_EVERY`，使用当前默认 8。
- B1/B2：设置 `DMLX_PREFILL_SYNC_EVERY=0`，禁用中间 drain。
- 使用同一 ReleaseFast 源码和 `.auto/measure.sh`，保存 console、server log、JSON 和 peak RSS。
- 原始产物保存到 `artifacts/prefill_disable_intermediate_sync_20261204/`。

## go/no-go

保留条件必须同时满足：

1. 2k 和 8k TTFT 中位数均至少改善 **3%**，且 2k 改善超过基线自身波动。
2. Core GMean、short/ctx2k greedy、sampled 不出现可重复回退。
3. greedy 逐字一致，sampled 精确拒绝采样不变，所有输出非退化。
4. peak RSS ≤34 GB，无内存持续增长、Metal 错误或崩溃。
5. `.auto/checks.sh` 与 `bash scripts/run_kernel_tests.sh` 成功；`make test` 无新增失败。
6. 尝试 MLA 独立回归；缺少 DeepSeek 权重时记录为阻塞，不用 Qwen 替代。

任一条件失败即恢复默认 cadence 8，不继续扫描其他 cadence。若收益不足 3%，记录 NO_GO 并转向其他 GPU-only 结构，而不是反复微调同步次数。

## 默认行为

GO 后把默认 cadence 改为 0，并保留最后一层同步；更新相关注释，说明内存峰值由端到端检查约束。NO_GO 则保持现状。
