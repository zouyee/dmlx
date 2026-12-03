# DFlash2 接受率校准 greedy tree 设计

日期：2026-12-03
状态：已执行；实验 NO_GO，候选已完整撤销

## 目标

在固定 7 nodes、children=4、anchor 后 M=8 的条件下，提高 greedy tree 每轮接受 token 数，减少完整 27B verify forward 的轮数。只改变节点选择评分，不增加 verify 行数、QMM 权重流量或新 kernel。

本轮使用 Splash 已在 Qwen3.8 上验证的静态 acceptance prior，不实施在线拟合，不扫描 children、depth、nodes 或 QMM 几何。

## 当前证据与路线依据

- 当前版本已经默认启用 7-node tree；short greedy E[t]=3.46，ctx2k greedy E[t]=3.75。打开 tree 不是新的优化。
- dmlx `selectTreeBestFirstHost` 按累计 log-softmax 选择节点，frontier value 为父值加当前节点的 log probability。
- Splash 使用 `sigmoid(slope*logit(q)+intercept[position])` 估计单节点接受率，并按路径接受率选择节点。其 Qwen3.8 prior 为 slope=0.7，position intercepts 为 `[0,-0.35,-0.8,-0.75,-0.75,-0.85,-0.45]`。
- 历史五种 verify QMM 结构均收敛到约 175 GB/s，继续移植其他 QMM 数据流不是本轮方向。减少整模型 forward 轮数是更直接的杠杆。
- fused QKV 与 BN16 均已 NO_GO 并撤销，不进入本实验。

## 算法修改

在 `selectTreeBestFirstHost` 增加实验开关 `DMLX_DF2_TREE_ACCEPT_PRIOR=1`。仅当开关存在且 `temperature==0` 时启用新评分；sampled 与未设置开关的 greedy 保持现有函数和行为。

每个候选仍使用现有 `unary + tree_edge_weight * edge` 和 `transformScoreHost`，不改变 codebook、edge、top-k 或候选顺序。新评分流程为：

1. 对当前父节点的 16 个候选计算 temperature=1 的 softmax 概率 `q`。greedy 校准路径不使用现有 `tau=1.5` 的 log-softmax 温度。
2. 将 `q` clamp 到 `[1e-6,1-1e-6]`，计算：

   ```text
   feature = log(q / (1-q))
   accept = 1 / (1 + exp(-(0.7 * feature + intercept[depth-1])))
   ```

   `depth=1..7` 对应上述七个 intercept。
3. frontier value 使用累计 log acceptance：`child.value = parent.value + log(max(accept,1e-6))`。根节点 value 仍为 0，队列仍取 value 最大者。
4. 每个新节点继续按现有规则展开 top `children` 候选、生成 DFS preorder 和 positions。verify、accept、commit、rollback 不变。

本实验不包含 Splash 的 host-chain rate、child caps、在线 label 收集或 Newton 拟合。没有 host chain 时不引入其额外保留预算语义。

## 默认行为与回退

- 实验阶段：只有显式 `DMLX_DF2_TREE_ACCEPT_PRIOR=1` 的 greedy 请求启用校准评分；sampled 无条件走原路径。
- GO 后：校准评分成为 greedy 默认路径，不要求用户设置性能开关；sampled 保持原路径。
- NO_GO：完整移除校准评分和实验开关，恢复原 log-softmax 行为。
- 不修改 `DMLX_NO_DF2_TREE`、tree copies、MtpDepthController 或现有 accept 逻辑。

## 测试设计

先在现有 Zig 测试中增加校准评分的确定性用例，再实现：

- 构造两个候选，使原 log-softmax 排名与接受率校准排名不同，验证启用开关时选择校准后节点。
- 验证 position intercept 和父节点累计 acceptance 的使用顺序。
- 未设置开关及 sampled 路径保持原树和原输出。
- 现有 tree parent/topology、greedy lossless、sampled rejection 相关测试不得退化。

端到端必须保持 greedy 与 `.auto/golden_greedy.json` 逐字一致；tree 改变的是候选集合，不是 target 输出语义。

## ABBA 测量与 go/no-go

原始产物保存到 `artifacts/dflash2_accept_calibrated_tree_20261203/`。使用同一 ReleaseFast 源码和模型，按 A1/B1/B2/A2 顺序运行 `.auto/measure.sh`：

- A1/A2：不设置 `DMLX_DF2_TREE_ACCEPT_PRIOR`。
- B1/B2：设置 `DMLX_DF2_TREE_ACCEPT_PRIOR=1`。
- 保存 console、server log 和 JSON，确认 `nodes/round=7.0`，记录 short/ctx2k E[t]、Core 各项 decode 和 peak RSS。

保留必须同时满足：

1. short greedy 中位数至少提高 **0.50 tok/s**，且大于基线两轮差值绝对值。
2. short greedy E[t] 不得低于基线中位数且必须至少为 **3.60**；ctx2k E[t] 不得出现可重复回退。基线必须按请求 ID 区分 short_greedy 与 short_sampled，不能把 sampled 的 3.46 误作 greedy 基线。
3. Core GMean、short sampled、ctx2k greedy、ctx8k sampled 不得出现可重复回退；sampled E[t] 不得退化。
4. greedy 逐字一致，所有输出非退化，peak RSS ≤34 GB。
5. `.auto/checks.sh` 与 `bash scripts/run_kernel_tests.sh` 成功；`make test` 相比既有红色基线无新增失败。
6. 尝试 `bash scripts/run_mla_attention_test.sh`；若仍缺 DeepSeek-V4-Flash-4bit，记录独立 MLA 回归阻塞，不用 Qwen 替代。

任一性能或正确性门槛失败即 NO_GO，不继续扫描 slope、intercepts、children 或 nodes。若静态 prior 有效但未达到 49.71 tok/s，可保留已证明的收益，并另行评审在线 VerifyBudget 拟合；总目标仍以 short greedy >49.71 tok/s 和全面 Splash 验收为准。

## 范围

允许修改 `src/models/qwen38_dflash2.zig` 的 tree 评分和对应测试、`src/engine/engine_loop.zig` 的实验开关传递（如现有签名无法直接传递），以及测量产物和文档。不得修改 QMM、DFlash2 forward、verify kernel、accept/commit 数值语义、ANE、Splash 或 main。

## 实验结果（2026-12-03）

候选提交 `10b0290` 完成 A1/B1/B2 后，由 `53ef123` 完整撤销。B2 的 short_greedy 在字符 903 与 golden 不一致，直接触发正确性 NO_GO，因此未继续 A2、完整 `make test` 或 MLA 回归。候选 short greedy 为 45.90/46.04 tok/s，中位数相比 A1 的 46.74 下降 0.77 tok/s；short E[t] 从 4.06 降为 4.02，未体现接受率收益。sampled 路径和节点预算未改变。

独立 kernel 套件最终通过；`.auto/checks.sh` 正确性检查失败，原始日志与机器判定保存在 `artifacts/dflash2_accept_calibrated_tree_20261203/verdict.json`。不进入在线 VerifyBudget 拟合或参数扫描，后续转向 prefill/TTFT 的结构性收益。
