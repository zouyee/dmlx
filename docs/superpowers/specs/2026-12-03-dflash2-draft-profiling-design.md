# DFlash2 short-greedy draft 分项定位设计

日期：2026-12-03  
状态：方向已获批准，书面 spec 待审阅

## 目标

在不修改生产代码的前提下，拆分 DFlash2 greedy draft 的 `block fwd`、`lm_head`、selector 提交和同步/读回开销，确定下一轮是否值得做 draft 减重，以及应该优化哪一个组件。

本轮交付的是可信的分项数据和后续路线选择，不是性能优化本身。只有定位结果表明某个组件存在可解释的约 5 ms 级空间，才为该组件另写优化设计。

## 基线与问题

当前服务基线为 `b22fdd9`，后续 `99948da` 只修改独立 QMM benchmark，不改变服务路径：

- short greedy：46.98–47.07 tok/s；Splash：49.71 tok/s，差距约 5.6%。
- 四项 Core GMean：44.50–44.76 tok/s。
- draft：11.65–11.88 ms；verify：约 81.9 ms；accept：约 0.38 ms；E[t]：4.0。
- 粗略折算，short greedy 达到 Splash 需要每轮减少约 5 ms。把 draft 压到约 7 ms 是一个待验证的可能路线，不是本轮预设结论。

GDN group fusion 暂降级为备选：native verify 已使用 `MTLDispatchTypeConcurrent`，GDN 四个 projection 已连续并发编码，融合不会减少权重流量。自适应深度、tree children 和 QMM 几何扫描均不重复。

## 现有测量能力及口径

`src/model_registry.zig` 的 `dflash2ComputeBlock` 已支持 `DMLX_DF2_PROF=1`，输出：

- `DF2 block fwd`：block forward 后强制执行 `hidden_full.eval()` 的分段时间。
- `DF2 block lm_head`：lm_head 后强制执行 `logits.eval()` 的分段时间。
- `DF2 block select`：selector graph 提交后的时间，但此处在 `tokens_gpu.eval()` 之前，不包含完整 GPU 求值和同步。
- `DF2 block total`：包含最终 token 求值和主机读回的总时间。

因此本轮使用以下归因，不修改 profiler 或生产路径：

- `fwd`：直接使用 `DF2 block fwd`。
- `lm_head`：直接使用 `DF2 block lm_head`。
- `select_submit`：直接使用 `DF2 block select`，只代表 selector 构建/提交侧时间。
- `sync_residual = total - fwd - lm_head - select_submit`：代表 selector GPU 求值、最终同步、token 读回以及其他未归因主机开销的合计，不能称为纯 selector 时间。

profile 的强制同步会改变正常流水，故只比较分项结构，不把 profile 的 tok/s 或总时长当成正常性能结果。

## 测量流程

原始产物保存到 `artifacts/dflash2_draft_profiling_20261203/`。

1. 确认当前分支为 `autoresearch/qwen38-dflash2-20261202`，没有生产源码改动；记录 HEAD 和既有基线引用。
2. 运行 `zig build -Doptimize=ReleaseFast`，保存构建日志。
3. 在同一二进制、无其他 GPU benchmark 的条件下，顺序运行两次：

   ```bash
   DMLX_DF2_PROF=1 ./.auto/measure.sh
   ```

   每次保存完整 console、server log 和 JSON，避免 `/tmp/dmlx_auto_last_*` 被下一轮覆盖。
4. 第二次后运行 `./.auto/checks.sh`，验证四项核心输出、greedy 逐字一致性和峰值 RSS；profile 性能数值不作为通过/回退依据。
5. 按请求顺序和 `RequestLog` 的 prompt/generated token 数校验请求映射：warmup 后为 short greedy、short sampled、ctx2k greedy、ctx8k sampled。无法唯一映射时停止解析并报告，不能猜测归属。
6. 汇总 short greedy 每个 draft block 的四项时间，给出两轮各自的中位数、范围、块数，以及两轮合并中位数；同时计算 `sync_residual`，检查它非负且分项口径与总时长一致。

汇总写入 `profile_summary.json`，原始日志全部保留。若出现负 residual、缺失块或请求映射不一致，先报告测量问题，不做路线选择。若两轮的最大分项不同，或同一分项的两轮中位数满足 `abs(a-b)/max(a,b) > 0.20`，判定测量不稳定，同样不做路线选择。

## 后续决策规则

定位完成后，按实测数据选择一条路线另写设计：

- `fwd` 最大且具有约 5 ms 级可解释空间：评估低寄存器 native draft forward 或结构融合。
- `lm_head` 最大且具有该级空间：评估 draft 词表计算与 lm_head/selector 融合，保留现有 96K/148K/full 动态分档和采样正确性。
- `sync_residual` 最大且具有该级空间：先增加诊断性计时拆分 selector eval、同步和读回，再评估 lazy/predraft；不能直接假定全部是同步成本。
- 没有单一组件具备足够空间，或两轮结论不稳定：停止 draft 路线，报告证据，再重新评估 verify/其他方向，不通过多处微优化拼凑目标。

后续任何优化设计的端到端目标均为 short greedy ≥49.71 tok/s，同时 Core GMean 不回退、E[t] 保持约 4.0、greedy 逐字一致，且 sampled 场景无正确性或性能退化。这些不是本轮 profile 的完成条件。

## 范围与停止条件

本轮只允许创建测量产物、必要的汇总 JSON 以及本设计/实施计划文档；不修改 `src/` 下的生产代码，不修改模型权重、DFlash2 kernel、词表分档、accept/commit、自适应深度或 ANE，也不触碰 main。

若本地模型、构建依赖或既有 golden 缺失导致无法测量，记录具体错误并停止报告；不以其他模型、缩短输出或省略正确性检查替代既定场景。
