# Qwen3.8 大 M prefill BF16 staged QMM 微门槛设计

日期：2026-12-04
状态：已执行；微门槛 NO_GO，未接入 serving

## 目标

验证长提示 prefill 的 Q4 QMM 是否能通过“每个权重 tile 只反量化一次，在 128 行 activation 间复用”获得结构性收益。本轮只做固定 shape 独立微基准，不直接修改 serving。

固定形状为真实 `mlp_down` 的批量版本：`M=512, K=17408, N=5120, Q4/GS64`，输入和输出 BF16。M=512 由四个 128 行 tile 组成，足以触发大 M 计算复用，又避免直接用完整 8K prompt 做每次迭代。

## 已有证据

- 当前 2k/8k TTFT 约 16.5/66 秒，最终目标分别为 <7.1/<26.0 秒，缺口远大于 decode 的局部差距。
- 历史 profiling 表明长 L prefill 是计算主导，MLP 约占 barrier-inflated section time 的 55%；SDPA 在 L=4096 独立测量小于 wall 的 2%。因此本轮不再优先做 SDPA、GDN drain 或 chunk 参数。
- 小 M verify 的 staged-weight 和 Table16 均已 NO_GO，但两者的目标是 8 行以内的带宽/fragment 数据流，不能用于否定 128 行复用反量化成本的大 M tile。
- Splash 的 BF16 prefill tile 在 `runtime/metal/kernels/shared/gguf_linear.metal` 和 `kernels/common/gguf_staged_tile.h` 中使用 128 行、64 列、K-step 64、4 个 simdgroup，每个 simdgroup 负责 32 行，并用双缓冲 half stage 重叠权重加载和矩阵计算。

## 路线取舍

1. **本轮：BF16 activation + half weight stage。** 不量化 activation，主要数值风险仅是权重进入 half stage 时的一次舍入；可由 CPU 参考和后续 golden 严格约束。
2. 暂不采用：INT8 activation prefill。它可能更快，但引入新的 activation 量化语义，当前目标要求 greedy 逐字一致和 sampled 精确拒绝采样，不应与首个大 M 实验混合。
3. 不重复：ANE 动态/静态权重、prefill drain、chunk cadence 和小 M verify kernel。这些路线已有明确负面证据或属于不同瓶颈。

## 第一阶段：同进程独立微基准

### Harness 与公平计时

新增独立 benchmark harness，使用现有 MLX C/Zig API 在同一进程中支持两臂：

- A：stock MLX `quantized_matmul`，直接读取同一 Q4 codes/scales/biases。
- B：benchmark-only Metal kernel，直接读取相同 Q4 buffers；使用 MetalPerformancePrimitives `matmul2d` 和双缓冲 threadgroup half stage。

候选只在 harness 中编译和调用，不修改 `verify_qmm.zig` 的默认路由。MetalPerformancePrimitives 是系统 Metal 框架能力，不新增第三方依赖；若当前 Metal 工具链无法编译该 API，记录具体错误并停止，不以另一套标量 kernel 静默替代。

测量遵守上一轮 Table16 的计时教训：

- A1/B1/B2/A2 各在独立进程中运行，避免先测路径影响后测路径的 GPU 时钟和热态。
- 每臂使用 24 份不同 Q4 权重循环，预热完成后计时；每个权重只用于一次正式迭代，避免 L2 热权重结果被当作 prefill 冷权重能力。
- 两臂采用相同的 pending graph、async eval、最终 eval 和输出保留方式。B 臂计时必须包含 dequant、双缓冲、全部 barrier、matmul 和 BF16 写回。
- 保存原始 stdout/stderr、source HEAD 和每轮 JSON 到 `artifacts/qwen38_prefill_staged_qmm_20261204/`。

### 固定 kernel 数据流

每个 threadgroup 处理一个 `(row_tile, column_tile)`：

- 行 tile 固定 128 行，4 个 simdgroup 各负责 32 行；M=512 共 4 个行 tile。
- 列 tile 固定 64 列；N=5120 共 80 个列 tile。
- K-step 固定 64；K=17408 共 272 步。
- stage 为两份 `64×64` half 权重 tile。所有 128 个线程合作，把下一 K-step 的原始 MLX Q4 codes 按 `scale*code+bias` 反量化到另一份 stage；当前 stage 同时供四个 32 行 `matmul2d` 复用。
- 所有线程必须参与每一步 barrier，包括尾行 tile 中不拥有有效行的 simdgroup；不得在条件分支中制造 barrier 分歧。
- 最后按原行列布局写回 `[M,N]` BF16。不得通过减少有效行、列或 K 步获得收益。

本轮不扫描 32/64/128 行、列宽、K-step、split 或 simdgroup 数量。固定几何来自已有 Splash prefill 结构，只验证 dmlx 直接 MLX 权重布局下是否可行。

### 数值门槛

候选允许因 half stage 和归约顺序与 stock 不同而产生浮点差异，但不预设 serving 可接受：

- 对完整 `[512,5120]` 输出检查 NaN/Inf，报告 candidate/stock 的 max abs diff 和 RMS diff。
- 固定检查行 `{0,1,31,32,127,128,511}` 和列 `{0,1,17,255,1024,4095,5119}`，用 CPU 按 Q4 affine 定义逐元素计算参考。
- 候选相对 CPU 参考的 RMS error 不大于 stock 的 **1.25 倍**，max abs error 不大于 stock 的 **1.25 倍**；接近零时分别使用 `1e-6` 和 `1e-4` 绝对下限。
- 任一非有限输出、索引错误、tile 覆盖错误或误差门槛失败都直接 NO_GO。

第一阶段通过不等于 serving 正确性通过；后续仍必须通过 golden 和 native/eager 对照。

### 性能门槛

以独立 ABBA 两臂中位数比较：

- 候选完整 kernel 中位耗时至少下降 **20%**。
- 绝对改善量必须大于 A1/A2 的耗时差绝对值。
- 数值门槛必须同时通过。

任一条件失败即关闭路线：不接入 serving、不扫描几何、不保留永久性能 opt-in。20% 是局部结构实验门槛，不代表单靠 `mlp_down` 就能达到最终 TTFT。

## 第二阶段：通过后才设计 serving 接入

第一阶段 GO 后另写实施计划，仅把大 M prefill 的 `mlp_down` 路由到 staged kernel，decode 和小 M verify 保持原路径。接入必须显式处理 compiled MLP closure 中的 custom op 行为，不能假设 benchmark harness 可直接被 `mx.compile` 接受。

端到端保留条件：

1. ReleaseFast 和默认路径复测通过，2k/8k TTFT 中位数均至少改善 **5%**，且超过 A 臂自身波动。
2. Core GMean、四个核心 case 和 sampled 不得出现可重复回退；peak RSS ≤34 GB。
3. short/ctx2k greedy 与既有 golden 逐字一致，sampled 继续使用精确拒绝采样，输出非退化。
4. `.auto/checks.sh`、独立 kernel 套件通过；`make test` 相比既有 **723 pass / 36 skip / 8 fail** 无新增失败。
5. MLA 独立测试若仍缺 DeepSeek `model.layers.0.attn.wq_a.weight`，记录既有阻塞，不用 Qwen 替代。

GO 后才考虑默认启用；NO_GO 完整撤销 serving 改动。扩展 gate/up、GDN、attention 或 INT8 activation 需要新的独立设计。

## 范围

允许新增 benchmark harness、对应脚本、原始测量产物和文档。第一阶段不得修改 `src/models/qwen38.zig`、`src/models/verify_qmm.zig`、native verify、ANE、模型权重、Splash 或 main 工作区。

本轮即使通过也只证明一个固定大 M QMM 数据流有潜力，不宣称全面超越 Splash。最终仍须完成所有 Core/case、2k/8k TTFT、正确性、内存和回归验收。

## 实验结果（2026-12-04）

结论：**NO_GO**。benchmark、harness 脚本和固定 build target 已保留，生产模型/QMM/native verify 未修改，第二阶段未执行。

- 固定 random key 为 12345，两次独立正确性运行逐项一致：非有限输出为 0，完整输出 RMS diff **0.000125351**。
- CPU 参考：stock max/RMS error **0.000302813 / 0.000111882**，候选 **0.000221636 / 0.000081224**；候选数值门槛通过。
- A1/A2 stock：**14.324625 / 14.241922 ms**；B1/B2 候选：**14.522127 / 14.316153 ms**。
- ABBA 中位数：A **14.283273 ms**，B **14.419140 ms**，候选回退 **0.951%**，与 20% 改善门槛相反；改善量也未超过 baseline spread。
- 初次 grid 配置把 y 维误写为 `80*128`，导致越界 scale 读取和非有限输出。零 stage、packed-only、scale-only、单 buffer 等诊断已保留原始日志；修正为 y=80 后，双缓冲候选数值稳定通过，该诊断不用于性能结论。

原始产物与机器判定保存在 `artifacts/qwen38_prefill_staged_qmm_20261204/verdict.json`。按预案关闭当前直接 MLX 权重 + 固定 MPP tile 路线，不扫描其他行列/K-step，不保留 serving 性能开关。

## Splash 实际路径补充归因（2026-12-04，只读代码证据）

- 本机为 **Apple M4 Pro / 20 GPU cores / Apple9**。`runtime/ops/KernelCalibration.hpp:427-440` 明确 Apple9 的 `decodeInt8FromRows=kNever`、`.prefillInt8=false`；因此本机 Splash 的大 M GPU prefill 不走 INT8 activation tile。INT8 GPU 路径不是剩余 TTFT 差距的解释。
- `docs/performance.md` 和 `dev/benchmarks/upstream-loading.md` 说明 MLX 来源在加载时改为 GGUF 目标使用的 weight image/layout，再运行相同 kernels。已否决的 direct-MLX-codes MPP tile 不能代表 Splash 的 repacked-weight tile；两条数据流不能混为同一实验。
- Splash 默认对 dense 模型的长 prompt 启用 ANE FFN split，`--disable-ane` 才强制 GPU-only。`docs/internals.md:1691-1717` 描述 1024 行以上把 FFN 与下一半 mixer 重叠；`:1775-1779` 记录 M4 MacBook Air 上 split prefill 快 77–93%。这说明 ANE 是主要候选收益来源，但这些数字不是本机 M4 Pro 的测量。
- 原 `.auto/prompt.md` 只保存 Splash 1.7.5 的结果表，没有记录当时命令是否包含 `--disable-ane`，因此需要用同机 A/B 验证，而不能从结果表推断。

## Splash ANE 同机 A/B 实测（2026-12-04）

使用仓库内 HTTP wrapper、同一 MLX checkpoint、同一 DFlash2 和同一 `.auto/bench_qwen38_df2.py --mode core`，关闭 SSD cache，分别运行默认与 `--disable-ane`。源码为 `1.7.5-5-g150a5c52`；1.7.5 之后的五个提交只有 server recovery 和 CI/test 变化，没有模型或 Metal kernel 改动。

- 默认路径日志确认：GPU family 9 上 activation **bf16 throughout**；ANE share 为 512 行以上 **0.74**，1024 行以上 two-step **0.97**。
- 默认 TTFT：2k **7338.9 ms**，8k **27120.5 ms**，接近原基线 7.1/26.0 秒。
- `--disable-ane` TTFT：2k **16451.6 ms**，8k **63621.9 ms**；日志明确 `The GPU runs the prefill FFN alone`，GPU activation 仍为 BF16。
- ANE 带来的加速：2k **2.242× / TTFT 减少 55.39%**，8k **2.346× / 减少 57.37%**。
- dmlx 同协议 GPU-only 参考为 2k **16577.3 ms**、8k **66578.9 ms**，相对 Splash GPU-only 仅慢 **0.76% / 4.65%**。相对 Splash 默认则慢 **2.259× / 2.455×**。

结论：主要 TTFT 差距由 ANE split 解释，不是 GPU INT8，也不是 Splash repacked-weight GPU tile 本身。继续扫描 GPU prefill QMM 几何或移植同类 tile 无法解决这约 2.2–2.5 倍差距。原始 server/console/JSON、协议和机器判定保存在 `artifacts/splash_ane_ttft_20261204/`。动态 ANE 微基准既有 NO_GO 不被此次归因推翻，本轮未修改 dmlx serving。