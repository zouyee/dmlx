# DFlash2 native draft 分项定位设计

日期：2026-12-03
状态：native 诊断范围已获批准，书面修订 spec 待审阅
替代：2026-12-03 初版 MLX block profiler 设计及其实施计划

## 目标

在当前实际使用的 DFlash2 native 路径上，拆分 `setup`、`native_front`、codebook 转换和主机 tree selection 成本，决定下一步应做 Metal 内部分段定位，还是直接针对主机侧成本设计优化。

本轮只增加 opt-in 诊断日志并采集数据，不实施性能优化，不改变 draft、verify 或 acceptance 行为。

## 基线与目标差距

服务基线为 `b22fdd9`：

- short greedy：46.98–47.07 tok/s；Splash：49.71 tok/s，差距约 5.6%。
- 四项 Core GMean：44.50–44.76 tok/s。
- draft：11.65–11.88 ms；verify：约 81.9 ms；accept：约 0.38 ms；E[t]：4.0。
- 粗略折算，达到 Splash 需要每轮减少约 5 ms。draft 是否存在这段空间必须由 native 活跃路径数据证明。

GDN group fusion、QMM 几何、tree children 和自适应深度均不在本轮重复；ANE 继续留作后续 TTFT 战线。

## 初版测量失败及根因

已按初版计划运行两轮 `DMLX_DF2_PROF=1 ./.auto/measure.sh`，四项输出、greedy 和内存检查通过，但两轮 server log 都没有 `DF2 block` 行，`profile_summary.json` 为 `measurement_error`。

根因不是日志解析器，而是测量对象错误：

- 服务日志明确显示 `Qwen3.8 DFlash2: native single-CB Metal drafter initialized`。
- 旧 `DMLX_DF2_PROF` 只覆盖 MLX `dflash2ComputeBlock`。
- 当前活跃路径为 `model_registry.zig` 的 `df2DraftTreeNative`，调用 `dflash2_native_draft_front`，随后在主机转换 codebook 并调用 `selectTreeBestFirstHost`。

不得通过 `DMLX_NO_DF2_NATIVE=1` 重跑旧路径来代替当前结构。初版原始证据保留在 `artifacts/dflash2_draft_profiling_20261203/`。

## 诊断设计

### 修改范围

只允许修改 `src/model_registry.zig` 中 `df2DraftTreeNative` 的诊断计时。复用现有 `DMLX_DF2_PROF` 开关和 `df2Now()`，不新增依赖，不修改 `src/metal_infer/`。

### 计时边界

在函数入口开始计时，并输出单行 `[DF2_NATIVE_PROF]`：

- `setup_ms`：函数入口到调用 `dflash2_native_draft_front` 前，包含 ring view 准备、block id 和 vocab split 选择。
- `native_front_ms`：Zig 侧围绕 `dflash2_native_draft_front` 的完整调用时间，包含该函数已有的 GPU 等待和输出读回。
- `front_gpu_ms`：直接记录原生函数已经返回的 `front.gpu_ms`，用于交叉检查 `native_front_ms`，不把它误当成纯 GPU kernel 时间。
- `codebook_ms`：candidate-dependent successor/predecessor codebook 收集和 bf16→f32 转换时间。
- `tree_select_ms`：`selectTreeBestFirstHost` 调用时间。
- `host_total_ms`：从函数入口到 tree 构建完成的时间；应约等于上述 setup/front/codebook/tree_select 之和，另保留日志输出前的微小未归因误差。
- `vocab_split`：本轮实际使用的动态词表档，用于解释 front 成本差异。

实现时将原来的直接 `return selectTreeBestFirstHost(...)` 改为先保存结果，再打印诊断并返回相同结果。除读取计时器和条件日志外，不改变调用顺序、同步、内存所有权或返回值。默认未设置 `DMLX_DF2_PROF` 时不取分段时间、不打印日志。

### 测量口径

该诊断不主动拆分 CommandBuffer，也不增加 GPU flush，因此比旧 profiler 更接近正常服务路径。日志输出本身仍有少量开销，性能基线仍以此前未插桩的 44.50–44.76 Core GMean 和 46.98–47.07 short greedy 为准。

`native_front_ms` 是 native forward、lm_head、selector、GPU 等待和读回的合计。本轮不声称知道其内部各段比例；若它成为最大项，下一步先设计 Metal 内部分段 profiler，而不是直接选择某个 kernel 优化。

## 测量流程

新产物保存到 `artifacts/dflash2_native_draft_profiling_20261203/`，不覆盖初版失败证据。

1. 记录 HEAD、分支和 `src/` diff；构建 `zig build -Doptimize=ReleaseFast`。
2. 在同一二进制、无其他 GPU benchmark 的条件下顺序运行两次：

   ```bash
   DMLX_DF2_PROF=1 ./.auto/measure.sh
   ```

   每次保存 console、server log 和 JSON。
3. 第二次后运行 `./.auto/checks.sh`，并运行 `zig build test-lib -Dtest-filter=DFlash2`；最后按项目要求运行 `make test`。若只复现已知的全局状态测试隔离问题，单独重跑相关测试并如实报告，不声称完整套件全绿。
4. 按顺序 `RequestLog` 和 prompt/generated token 数校验 warmup、short greedy、short sampled、ctx2k greedy、ctx8k sampled 的映射。无法唯一映射时停止解析。
5. 汇总 short greedy 的 `setup_ms`、`native_front_ms`、`codebook_ms`、`tree_select_ms` 和 `host_total_ms`：两轮各自块数、中位数、范围，以及两轮合并中位数。记录 `front_gpu_ms` 和 vocab split 分布作为诊断证据。
6. 写入 `profile_summary.json`。若块缺失、请求映射不一致、任一分段为负，或 `host_total_ms` 与四项之和的中位数差超过 0.5 ms，判为测量错误。
7. 若两轮最大分项不同，判定不稳定，不选择路线。对同一分项，只有当中位数同时满足 `abs(a-b)/max(a,b) > 0.20` 和 `abs(a-b) > 0.1 ms` 时才判定不稳定；不超过 0.1 ms 的绝对差异视为计时分辨率噪声。

## 后续决策规则

仅在数据完整且稳定时，以两轮合并中位数最大的分项决定下一步：

- `native_front_ms` 且中位数 ≥5 ms：另写 Metal 内部分段 profiler 设计，先拆 forward、lm_head/selector 和同步读回。
- `codebook_ms` 且中位数 ≥5 ms：另写 codebook 收集/转换减重设计。
- `tree_select_ms` 且中位数 ≥5 ms：另写主机 tree selection 减重设计。
- `setup_ms` 且中位数 ≥5 ms：另写 native ring/setup 减重设计。
- 最大分项不足 5 ms：停止 draft 单点路线，报告证据，不用多处微优化拼凑目标。

后续优化设计的目标仍为 short greedy ≥49.71 tok/s，同时 Core GMean 不回退、E[t] 约 4.0、greedy 逐字一致，sampled 无正确性或性能退化。这些不是本轮诊断的完成条件。

## 范围与停止条件

允许修改 `src/model_registry.zig` 的上述诊断代码，并创建测量产物、汇总 JSON 和设计/计划文档。不得修改 Metal kernel、模型权重、词表分档、tree 选择算法、accept/commit、verify、ANE 或 main。

若模型、构建依赖或 golden 缺失，或诊断本身改变 greedy 结果，停止并报告；不得缩短输出、替换场景或省略正确性检查。
