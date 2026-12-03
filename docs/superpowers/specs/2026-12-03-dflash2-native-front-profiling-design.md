# DFlash2 native front Metal 内部分段定位设计

日期：2026-12-03
状态：路线已获批准，书面 spec 待审阅

## 目标

在当前 `dflash2_native_draft_front` 的单 CommandBuffer native 路径内，拆分五层 forward、final norm + lm_head/selector、top-k、最终 GPU 等待和输出读回成本，确定下一轮唯一值得实施的优化方向。

本轮只在 profiling 开关开启时增加分段计时；默认服务路径必须保持现有单 CommandBuffer、同步和算法行为。交付是结构化数据和路线选择，不是 kernel 优化。

## 已有证据

`artifacts/dflash2_native_draft_profiling_20261203/profile_summary.json` 经计时分辨率修订后为稳定结果：

- 两轮各 63 个 short-greedy block，全部使用 96K 词表档。
- `native_front_ms` 两轮中位数为 8.622 和 8.519 ms，合并为 8.562 ms，差异 1.19%。
- `codebook_ms` 和 `tree_select_ms` 合计不足 0.1 ms，GPU tree selector 不是当前瓶颈。
- `native_front_ms` 与原生 `front.gpu_ms` 一致，说明主要成本位于原生函数内部。

short greedy 目标仍为 49.71 tok/s，当前基线 46.98–47.07 tok/s，粗略需要每轮约 5 ms 的可解释空间。

Splash 对照已确认：GPU codebook/tree 不优先；Q/K/V 在 `DraftCheckpoint.cpp:83-84` 加载时合并为一个 projection，可作为 forward 占主导时的参考，但不得跳过测量直接移植。

## 分段设计

### 修改范围

只允许修改 `src/metal_infer/dflash2_native.m` 的 `dflash2_native_draft_front` 诊断路径。复用 `DMLX_DF2_PROF`，不新增依赖，不修改 kernel 源、ABI、Zig 调用方或权重。

### Profiling-only CommandBuffer 边界

默认未设置 `DMLX_DF2_PROF` 时，沿用当前一次创建 encoder、一次 commit、一次 `waitUntilCompleted` 的路径，三个分段宏均不执行任何操作。

设置开关时，在以下边界结束当前 encoder、commit 并等待，再创建新的 command buffer/encoder：

1. 五层循环完成后：记录 `layers_ms`。从现有 `t0` 开始，包含 CPU embed gather 和五层完整 forward。
2. final RMSNorm、lm_head 和 selector_hidden_projection 完成后：记录 `lm_selector_ms`。
3. 两阶段 top-k 完成后：记录 `topk_ms`。

最后一次既有 commit/wait 和 `cand_ids`、`unary`、`hp` 输出 memcpy 记录为 `readback_ms`。现有 `out->gpu_ms` 继续作为 `total_ms`。输出单行：

```text
[DF2_NATIVE_STAGE_PROF] layers_ms=... lm_selector_ms=... topk_ms=... readback_ms=... total_ms=... vocab_split=...
```

中间 command buffer 也必须检查 `MTLCommandBufferStatusCompleted`；失败走现有 `-3` 错误返回，不打印伪造的完整分段。每次 flush 使用 `df2_now_ms()` 计时，默认关闭时不创建额外 command buffer、不改变提交顺序、不增加等待。

### 测量口径

profiling 模式的强制等待会破坏原生 forward 内部及跨步骤流水，因此其总时长和 tok/s 不可与正常基线直接比较。只使用分段相对结构；默认路径性能仍以 44.50–44.76 Core GMean、46.98–47.07 short greedy 为基线。

`layers_ms` 目前只是五层合计，不预先宣称 QKV、SwiGLU、SDPA 或 QMM 中哪一段占主导。如果它成为最大项，下一份优化设计必须选择可验证的结构改动，并保留进一步分项定位的余地。

## 测量流程

原始产物保存到 `artifacts/dflash2_native_front_profiling_20261203/`。

1. 记录 HEAD、分支和 diff，运行 `zig build -Doptimize=ReleaseFast`。
2. 在同一二进制、无其他 GPU benchmark 的条件下运行两次：

   ```bash
   DMLX_DF2_PROF=1 ./.auto/measure.sh
   ```

   保存 console、server log 和 JSON。Zig 主机诊断与 Metal 分段诊断同时开启，可交叉检查 `native_front_ms` 与 `total_ms`，但正式分段使用 Metal 日志。
3. 第二次后运行 `./.auto/checks.sh`，验证 greedy 逐字一致、四项输出和内存。
4. Metal 改动必须运行 `bash scripts/run_kernel_tests.sh` 和 `bash scripts/run_mla_attention_test.sh`，并保存完整日志。
5. 运行 `make test`。既有完整套件在诊断提交时为 723 pass、36 skip、8 fail；六项单独通过，两个 fusion 测试在 `DMLX_NO_QWEN38_NATIVE=1` 下通过。本轮需报告相对变化，不得声称该红色基线已转绿，也不得把新增失败归为既有问题。
6. 按 `RequestLog` 的 prompt/generated token 数校验请求映射，提取 short greedy 的 Metal 分段。两轮分别给出块数、中位数和范围，并计算合并中位数。
7. 检查所有分段非负；每轮 `layers + lm_selector + topk + readback` 与 `total` 的中位数差不得超过 0.5 ms。主机 `native_front_ms` 与 Metal `total_ms` 的中位数差也记录为诊断，但无额外硬门槛。
8. 最大分项必须两轮一致。某分项只有在相对中位数差异 >20% 且绝对差异 >0.1 ms 时才判不稳定。所有结果写入 `profile_summary.json`。

## 后续决策规则

仅在数据完整、稳定时，以合并中位数最大的分项决定下一份独立设计：

- `layers_ms` 且中位数 ≥5 ms：评估五层 forward 的结构性减重；优先对照 Splash 的 fused QKV 和 linear plan，不回到无方向几何扫描。
- `lm_selector_ms` 且中位数 ≥5 ms：评估 lm_head/selector 减重，保留 96K/148K/full 动态词表和采样正确性。
- `topk_ms` 且中位数 ≥5 ms：评估 top-k/selector 融合。
- `readback_ms` 且中位数 ≥5 ms：评估异步流水和输出读回，不改变现有 acceptance 时序。
- 最大分项不足 5 ms：停止 draft 单点优化，报告证据，不以多项微优化拼凑目标。

后续优化仍以 short greedy ≥49.71 tok/s、Core GMean 不回退、E[t] 约 4.0、greedy 逐字一致和 sampled 无退化为验收目标；这些不是本轮 profiler 的完成条件。

## 范围与停止条件

允许修改 `src/metal_infer/dflash2_native.m` 的分段诊断，并创建测量产物、汇总 JSON 和设计/计划文档。不得修改 kernel 算法、Metal ABI、模型权重、词表分档、tree/accept/commit、ANE、Splash 或 main。

若中间 command buffer 失败、greedy 改变、测试出现新增失败、请求无法映射或两轮数据不稳定，停止路线选择并报告；不得用旧 MLX 路径、缩短输出或省略检查替代。
