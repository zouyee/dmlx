# Qwen3.8 native verify Table16 QMM 设计

日期：2026-12-04
状态：auto-research 既定方向内设计已确认，待实施

## 目标

为 Qwen3.8-27B-4bit + DFlash2 的 native verify 验证一种真正不同的 QMM 数据流：把最多 8 行 BF16 activation 预排成 Table16/Xᵀ fragment 布局，Q4 权重操作数直接进入 simdgroup matrix 运算，scale/bias 在固定顺序的 FP32 epilogue 中应用。

本轮先以固定的 `mlp_down: M=8, K=17408, N=5120, Q4/GS64` 做微门槛。只有微基准的收益和数值同时通过，才接入 native verify；不预设成功，不同时改其他 projection，不扫描 tile 几何。

## 已有证据与路线选择

- 正常 short-greedy 每轮 verify 约 82–86 ms，Q4 QMM 仍是主体；最终 short greedy 门槛为 >49.71 tok/s。
- staged-weight 微门槛已经完成并判 NO_GO：逐位一致，但六个冷循环大 shape 结果仅 146–152 GB/s，未进入 native 移植。结果见 `artifacts/qwen38_native_staged_qmm_20261203/gate_verdict.txt`。
- 当前 `q38_qmm_sg8_ct2_k17408` 直接从普通行主序 activation 多次装载 X，并在每个 64 输入 group 内把 scale/bias 编入权重 MMA；Table16 使用不同的 activation fragment 布局、权重操作数共享和 epilogue，不是重跑 staged threadgroup weight。
- Splash 的 Apple9 register tile 在 `runtime/metal/kernels/common/gguf_sgmatrix.h` 和 `runtime/metal/kernels/decode/linear_gguf_sgmatrix.metal` 实现了 Table16。这里只作算法参照；若复制代码，保留 Apache-2.0 归属，不引入 Splash runtime 依赖。

三条候选路线的取舍：

1. **本轮：verify Table16。** 直接针对小 M verify QMM，改动可由固定 shape 微基准先证伪。
2. 后续：prefill 大 M BF16 staged/mma tile。它对应更大的 TTFT 缺口，但小 M 的负面结果不能用于预判大 M；需要另一份独立设计，不与本轮混合。
3. 降级：GDN qkv/z/a/b 多投影融合。权重总流量不变，历史消融又表明 dispatch 不是主要热点；除非出现新数据，不优先重复。

## 第一阶段：独立固定 shape 微基准

### Harness 与基线

新增独立 Objective-C/Metal harness 和对应脚本，不修改 serving 路由。harness 可以直接使用 `kQwen38VerifyMSL` 中现有的 `q38_qmm_sg8_ct2_k17408` 作为 A 臂，B 臂 Table16 kernel 先只存在于 harness。

固定条件：

- `M=8, K=17408, N=5120, GS=64`，输出 BF16。
- 使用确定的随机 seed 生成 activation 和 Q4 codes/scales/biases。
- 24 份不同权重循环，避免同一权重热循环被误认为冷权重收益。
- A1/B1/B2/A2 顺序运行，机器上不得同时运行其他 GPU benchmark 或 dmlx server。
- 两臂采用相同的 command-buffer 创建、提交、等待和计时口径，保存完整原始日志。

### Table16 数据流

B 臂包含两个 kernel：

1. `prepare`：每次读入 `[8,K]` BF16，按 64 输入 span 写成 8 行 Xᵀ fragment 表，同时预计算每个 32 输入分段的 sums；同一 GS64 group 的两个 32 输入和共同构成 bias 项。索引公式以 Splash 的 `xt_offset`/`klogical` 为参照，但只保留 MLX affine Q4/GS64 所需部分。
2. `qmm`：直接读取现有 Q4 codes、scales、biases，不复制或重打包权重。每个 simdgroup 以固定顺序完成 32 输入 MMA chain，再在 FP32 中应用 scale/bias；输出列和行必须完整覆盖，不允许越界或尾行复用错误。

分别测量：

- **qmm-only**：表已准备，只比较两种 QMM 数据流。
- **prepare+qmm**：每次候选计时都包含 prepare 和必要 barrier，代表先以独立 prepare 接入 serving 的实际总成本。

qmm-only 不能替代 prepare+qmm 作为通过证据。不得通过把 prepare 移到计时外、减少权重轮换或省略 command-buffer 等待来放行候选。

### 数值检查

Table16 改变归约结构，因此不声称与当前 MMA 逐位一致。harness 必须：

- 对完整输出报告 candidate/current 的 `max_abs_diff`、RMS diff、NaN/Inf 和非有限元素数。
- 对固定的代表性行和列，以 CPU 参考按 Q4 affine 定义计算结果；分别计算当前 kernel 与候选的误差。
- 要求候选相对 CPU 参考的 RMS error 不大于当前 kernel 的 **1.25 倍**，`max_abs_error` 不大于当前 kernel 的 **1.25 倍**；参考误差接近零时分别使用 `1e-6` 和 `1e-4` 的绝对下限，避免除零。
- 任一非有限输出、索引失败或误差门槛失败都直接 NO_GO。

第一阶段不是 serving 正确性证明；即使微门槛通过，仍必须完成第二阶段的 native oracle 和端到端检查。

### 第一阶段性能门槛

以 ABBA 两臂中位数比较，并要求改善超过 A1/A2 自身 spread：

- qmm-only 候选中位耗时至少下降 **10%**。
- prepare+qmm 候选中位耗时至少下降 **5%**。
- 两项改善量都必须大于 A 臂对应两次测量的耗时差绝对值。

任一条件不满足即停止：不接入 native，不扫描其他 BN/WK/split/tile，不把 Table16 留作永久性能 opt-in。harness 和原始结果可作为测量证据保留。

## 第二阶段：仅接入 native mlp_down

仅在第一阶段全部通过后执行。

- 在 `qwen38_verify_kernels.h` 加入固定 shape 的 Table16 prepare 和 QMM PSO。
- 在 `qwen38_verify.m` 的每层 `mlp_down` 前编码 prepare，再以 Table16 QMM 替代当前 `encode_qmm`；两者留在现有单个 command buffer 内，只增加必要 buffer barrier，不增加 commit/wait。
- 实验期间由 `DMLX_Q38_VERIFY_MLP_DOWN_TABLE16=1` 选择 B 臂；未设置时完全走当前路径，以支持同源码 ABBA。
- Table16 activation 和 sums 只增加小型 scratch buffer，不增加第二份模型权重。所有分配、shape 和 PSO 失败必须回退当前路径并记录原因，不能半初始化。
- 第一阶段已经包含独立 prepare 成本，因此第二阶段不得假设未来会把 prepare 融入 SwiGLU；producer fusion 是另一个实验。

## 第二阶段验收与默认行为

原始产物保存到 `artifacts/qwen38_verify_table16_qmm_20261204/`。

1. ReleaseFast 构建通过；`DMLX_QWEN38_NATIVE_ORACLE=1` 下所有验证行 argmax 一致，候选 `max_dlogits`/`max_dhidden` 不劣于同场景 A 臂。
2. A1/B1/B2/A2 使用同一 ReleaseFast、模型、提示和 `.auto/measure.sh`，保存 console/server/JSON。
3. short-greedy 中位数至少提高 **0.10 tok/s**，且改善大于 A 臂自身两轮差值；Core GMean、其他三个 case、sampled 和 TTFT 不得出现可重复回退。
4. short/ctx2k greedy 与既有 golden 逐字一致，greedy E[t] 不变；sampled 继续走现有精确拒绝采样，输出非退化。
5. peak RSS ≤34 GB；`.auto/checks.sh` 和 `bash scripts/run_kernel_tests.sh` 成功。无关 bucket-down 相对性能门槛若波动，保留首次日志并在无并发 GPU 任务时原样重跑，不修改阈值。
6. `make test` 与既有 **723 pass / 36 skip / 8 fail** 基线逐项比较，任何新增失败都阻止保留。
7. 尝试 `bash scripts/run_mla_attention_test.sh`；缺少 DeepSeek `model.layers.0.attn.wq_a.weight` 时记录既有阻塞，不用 Qwen 权重替代。

全部通过才把 Table16 设为该精确 native `mlp_down` shape 的默认路径，移除实验性性能开关并用未设置环境变量的默认路径复测。NO_GO 则完整撤销 native 改动，不保留失败的 serving 分支。

## 范围与停止条件

允许修改独立 harness、对应脚本，以及仅在第一阶段通过后的 `src/metal_infer/qwen38_verify_kernels.h`、`src/metal_infer/qwen38_verify.m` 和测量文档。

明确不做：

- 不修改 Q4 权重格式、模型权重、DFlash2 forward/tree、accept/commit、词表分档或 ANE。
- 不使用 INT8 activation，不引入近似 serving 语义。
- 不扩展 lm_head、GDN、attention、gate/up 或其他 shape；扩展需要新设计。
- 不扫描几何参数，不修改 Splash 或 main 工作区，不合并 main。

本轮保留只代表一个局部 verify 数据流有效，不代表全面超越 Splash。最终仍须独立完成全部 Core/case、2k/8k TTFT、正确性、内存和回归验收。