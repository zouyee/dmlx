# DFlash2 动态 verify rows 离线 oracle 设计

日期：2026-12-04
状态：已执行；离线 oracle NO_GO，未实现在线调度

## 目标

在不改变 serving 数值语义的前提下，判断动态削减 verify rows 是否可能让 short greedy 超过 49.71 tok/s。只测量理论上限，不直接实现在线 acceptance 拟合，不扫描端到端 tree 参数。

## 证据与路线选择

- 同机 short greedy：Splash 为 4.2 tok/cycle、47.66 tok/s；dmlx 为约 4.06 tok/cycle、46.98 tok/s。
- M8 verify 成本接近：Splash 约 82 ms，dmlx 约 79 ms。当前差距不是明显的单 kernel 性能落后。
- dmlx 每轮固定验证完整 7-node tree；Splash 会结合行成本和接受概率选择 verify rows。
- 静态 acceptance-prior tree 已 NO_GO，本轮不重复该评分，也不直接移植完整在线 Newton 拟合。

三条路线：

1. **本轮：离线 oracle。** 记录真实 tree/path，事后选择每轮最优前缀；这是最乐观上限，成本最低。
2. 直接在线 VerifyBudget。只有在 oracle 显示足够余量后才值得设计和实现。
3. 固定 cap 端到端扫描。容易过拟合且违反停止几何扫描的方向，不采用。

## Round trace

在 `src/engine/engine_loop.zig` 增加默认关闭的 `DMLX_DF2_ROUND_TRACE=1` 诊断。仅 greedy tree round 在 commit 后输出一行带 `DF2_ROUND_TRACE ` 前缀的 JSON：

```json
{
  "generated": 0,
  "tokens": [100, 101],
  "parents": [-1, 0],
  "path": [0, 1],
  "draft_ms": 8.8,
  "verify_ms": 78.7
}
```

要求：

- `tokens/parents` 是当轮实际验证的完整拓扑序 tree，不含 anchor；`path[0]=0` 是 anchor，后续 verify row 从 1 开始。
- draft/verify 时间从既有 phase accumulator 的当轮差值计算，不增加 sync、eval、command buffer 或 Metal barrier。
- 未设置环境变量时只有两次分支判断，不改变 draft、verify、accept、commit、输出或随机数。
- trace 只用于诊断运行，不以其 wall tok/s 作为性能结果。

先运行与 `.auto` 相同的 32-token warmup，再单独运行 short-greedy case，关闭 prefix cache。按 `generated` 回落划分请求，只分析第二个请求的 256-token round 序列。原始 server log 和结果 JSON 保存到 `artifacts/dflash2_verify_rows_oracle_20261204/`。

## 离线模拟

新增独立 Python 标准库脚本读取 trace。对每个 round 和每个 draft-node cap `k=1..len(tokens)`：

1. 保留 anchor 与前 k 个 tree tokens。父节点下标总小于子节点，因此该前缀是 ancestor-closed；若 trace 不满足此性质则报错。
2. 从原接受 path 的起点开始，保留连续且仍存在于前缀中的 path rows；遇到第一个被删除的 path row 即停止。发出 token 数为保留的 draft path 长度加一个 bonus。所有模拟与原 full-tree 重放都在累计 256 个输出 token 处截断最后一轮。
3. 假设同一保留 row 的 target argmax 不随 batch 行数变化。真实 serving 仍可能有近 tie 数值差异，因此这只是乐观 oracle，不是正确性证明。

成本模型使用同机 Splash 的 M2/M8 step cost 比例，仅用于乐观筛选：

```text
ratio(rows) = 1                              rows >= 8
ratio(rows) = 72.265417 / 82.352916          rows = 2
```

中间 rows 使用两点间线性插值，rows=1 也使用 M2 ratio，避免虚构更便宜的 anchor-only 成本。每轮 verify 成本为该 round 实测 full verify_ms 乘 `ratio(k+1)`，draft 成本保持实测值，accept/commit 对两臂一致且不计入相对筛选。

计算两组结果：

- **fixed-cap**：所有 rounds 使用同一个 k，报告总 emitted tokens / 总模拟耗时。
- **per-round oracle**：每轮事后选择 emitted/cost 最大的 k，再汇总；它高于任何只根据 draft 信息做决策的真实在线策略。

同时报告每个 cap 的保留 path token 数、平均 rows、模拟 tok/s，以及 full-tree 重放是否还原原始 emitted/实测 draft+verify 总量。full-tree 无法还原则 trace 无效，禁止下结论。

## go/no-go

- per-round oracle ≤49.71 tok/s：路线直接 NO_GO，不实现在线调度，不测量其他 tree 几何。
- oracle >49.71 但 fixed-cap 全部 ≤49.71：只说明可能需要在线策略；先测量 dmlx 真实小 M verify 成本，再决定是否写新设计。
- fixed-cap 或 oracle 超过门槛都不等于实际收益；只有后续真实成本、在线策略、greedy 逐字一致和完整 ABBA 通过才可保留。

诊断代码本身需通过 ReleaseFast 和 `.auto/checks.sh`。不得修改 QMM、tree 评分、accept/commit、sampled、ANE、prefill 或 main。

## 范围

允许修改 `src/engine/engine_loop.zig` 的默认关闭 trace，新增离线分析脚本、原始产物和文档。不修改生产调度，不保留任何默认开启的实验行为。本轮不是全面 Splash 验收。

## 实验结果（2026-12-04）

结论：**NO_GO**。默认关闭的 round trace 和离线分析器已保留，未修改生产调度。

- 合成样例自测通过；真实 short-greedy trace 共 **63 rounds**，full-tree 重放精确得到 **256 tokens / 193 个接受 path draft**，成本重放为 **5882.181 ms**，与逐轮 full draft+verify 总和一致。
- full-tree 模拟为 **43.5213 tok/s**；固定 cap 1–7 分别为 **22.154 / 28.632 / 32.836 / 36.517 / 39.529 / 41.735 / 43.521 tok/s**，没有任何固定 cap 改善。
- per-round 事后 oracle 平均仅 **4.825 rows**，仍保留全部 193 个接受 path draft，模拟 **5535.326 ms / 46.2484 tok/s**。即使使用真实在线策略不可能拥有的未来 path 信息，仍低于 **49.71 tok/s** 门槛。
- 该 trace 请求的端到端 decode 为 44.03 tok/s，仅用于对应本次重放，不作为默认性能基线；结论使用同一 trace 内的 full/oracle 对比和预设绝对上限。
- 未设置 trace 的 `.auto/checks.sh` 通过：`CHECKS OK: peak_rss=15.27GB, 4 cases verified`，greedy/sampled 语义未变。

原始 trace、分析日志和 `oracle_verdict.json` 保存在 `artifacts/dflash2_verify_rows_oracle_20261204/`。不进入在线 VerifyBudget 拟合，不测量其他 tree cap 或几何。