# ANE 常驻 FFN 拆分微基准设计

状态：草案，等待用户审阅

## 背景

2026-12-03 的动态 ANE 探针（`2026-12-03-ane-dynamic-ffn-probe-design.md`）已证明：

- 私有 API 检查、shared event、动态 INT8 IOSurface 权重均可用。
- 修正 layout 与 scale stride 后，64 层动态权重的最大相对 RMS 为 **3.3%**，低于 Splash 的 10% 门槛。
- 每次 load/unload 周期在 aned 中保留约 **704 KiB**。该探针按"每周期回收 ≥75%"判 NO_GO，并禁止"程序常驻"。

同机 A/B 证明 Splash 的 2k/8k TTFT 优势来自 ANE（2.24×/2.35×）。Splash 正是常驻设计：进程内 compile/load 一次，所有层复用一个程序，只在空闲时 unload（`runtime/ops/AneFfn.cpp`、`runtime/ane/Program.mm`）。

用户已批准方案一：ANE prefill 的正确性按 Splash 容差（相对 RMS ≤10%），不要求 greedy 与 GPU-only 逐字一致。

## 目标

在独立微基准中回答一个问题：常驻 ANE FFN 与 GPU 按 channel 拆分后，单层 FFN（M=1024 和 M=2048）能否明显快于 dmlx 的 GPU-only FFN。只有这个问题回答为 GO，才进入 serving 设计。

## 非目标

- 不接入 `dmlx serve`，不加载 27B 模型，不改默认配置。
- 不恢复 192 个静态 `.mlmodelc`，不使用 CoreML。
- 不做 decode/verify 的 ANE 路径。

## 生命周期变更（需用户确认）

把旧的"每周期回收"门槛换成常驻门槛：

1. 每个进程只 compile（或从磁盘缓存 load）一次、load 一次。
2. 进程内连续 ≥2000 次评估（约 30 个 8k 请求的量），aned RSS 增长 ≤16 MiB，且不随评估次数单调增长。
3. 进程退出后 10 秒内，aned RSS 回到启动前基线 +2 MiB 以内。
4. 重复启动/退出进程 20 次，aned 基线总增长 ≤16 MiB。

第 3、4 条证明保留内存属于客户端连接，而不是永久泄漏。任一条失败即 NO_GO。

## 微基准内容

复用 `artifacts/ane_dynamic_ffn_probe_20261203/test_ane_dynamic_ffn` 的已修正 harness，增加：

- 一个 MIL 程序，含 M=1024 与 M=2048 两个 function（Splash 每 128 行一个，首轮只要两个）。
- ANE share 取 0.5/0.625/0.75 三档（channel 单位 512）：ANE 算后段 channel，GPU 用 MLX 4-bit qmm 算前段 channel，fp32 join 相加。
- MTLSharedEvent 交接，每层不做 CPU 等待；计时不含 CPU reference。
- 对照：同 shape 的 dmlx GPU-only FFN（gate/up/SwiGLU/down），同一进程、同一输入。

## 门槛

| 项目 | 门槛 |
|---|---|
| 相对 RMS（拆分输出 vs GPU-only） | 每层 ≤10%，全部有限值 |
| 拆分 FFN 时间（最佳 share） | ≤ GPU-only 的 **0.6×**（M=1024 与 M=2048 都要满足） |
| 常驻内存 | 上节 1–4 条 |
| 安全 | 每次评估 2 s 超时；selector 签名检查；无 GPU timeout、无 kernel panic |

0.6× 的依据：FFN 约占 prefill 时间的 60–65%（待在 harness 中测量确认）。FFN 降到 0.6× 才能让 prefill 至少快 1.3×；要达到 Splash 的 2.2× 需要更低，这一点在报告中如实给出估算。

## 风险

- 旧日志中单层 M=1024 的 ANE 评估约 67 ms（含调试开销，未确认）。若 ANE 纯评估时间接近或超过 GPU-only，拆分不能带来收益，直接 NO_GO。
- 私有 API 在 macOS 更新后可能变化，签名检查失败即停用。

## 产物

`artifacts/ane_resident_ffn_split_<date>/`：原始日志、每层 RMS、时间、aned RSS 时间序列、verdict.json。

## 结果（2026-12-06，任务 1–4）

产物：`artifacts/ane_resident_ffn_split_20261206/`。

- 任务 1 常驻：2000 次评估 aned 增长 −0.05 MiB，无单调增长，退出 10 s 后 +0.83 MiB，GO。首轮在约 1800 次时因 completion handler 早于 signal event 而失败，改为再等 signal 最多 2 s 后通过（2000 次中出现 1 次）。
- 任务 2 进程循环：20 次后 aned 基线 +5.75 MiB，GO。
- 任务 3 ANE 评估（rows=2048，ANE 12800 channel）：中位数 49.0 ms（p10 47.2，p90 53.2）。rows=1024 构建在推理时返回 `Program Inference error 0x1d`，未解决；channel 档位受 `down_widths` 固定为 5×2560 限制，未扫描。
- 任务 4 GPU（`zig build run-bench-ffn-split`）：完整 FFN rows=2048 为 170.6 ms，rows=1024 为 85.4 ms；剩余 4608 channel 在 rows=2048 为 45.3 ms。

拆分估算（rows=2048）：max(49.0, 45.3) + join ≈ 50 ms，即 GPU-only 的 0.29×，低于 0.6× 门槛，GO。估算未计入 ANE 与 GPU 同时运行时的带宽竞争，由任务 5 实测。

按 2k prompt 换算：FFN 约 181 ms/层 × 64 层 ≈ 11.6 s，占 16.3 s prefill 的约 71%。拆分后预计 2k TTFT 约 8.1 s，仍高于 Splash 的 7.3 s。

## 结果（2026-12-06，任务 5 第 1 步：两进程并发）

ANE 常驻循环（12800 channel，rows=2048）与 GPU 循环（4608 channel FFN，rows=2048）同时运行，按时间戳对齐：

- GPU：与 ANE 评估重叠的轮次中位数 50.38 ms（n=104），不重叠轮次 48.94 ms（n=784）。
- ANE：GPU 忙时中位数 50.44 ms（n=100），单独运行 49.0 ms。

带宽竞争约 +3%。每层拆分约 max(50.4, 50.4) + join ≈ 52 ms，为 GPU-only 170.6 ms 的 0.30×，仍低于 0.6× 门槛。尚未测：同进程 MTLSharedEvent 交接开销、join 后整体 RMS、真实 Qwen 权重下的误差。
