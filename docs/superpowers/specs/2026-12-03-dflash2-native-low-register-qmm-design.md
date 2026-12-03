# DFlash2 native 低寄存器 QMM 设计

日期：2026-12-03
状态：已审阅并执行；实验 NO_GO，QMM 候选已完整撤销

## 目标

以单一 BN16 候选降低五层 native DFlash2 forward 的 QMM 寄存器和 threadgroup scratch 压力，提高占用率与短核尾部利用率。只验证低寄存器假设，不扫描 BN8/BN16/BN32、WK 或其他几何组合，不复制或融合权重。

本轮以 `df2_qmm_k4096` 的双 accumulator 结构为参照，推广到 K=5120 和 K=17408 的主 QMM。候选只有在正常路径性能、greedy、sampled、E[t] 和回归门槛全部通过时才保留。

## 已有证据

- 五层 forward 两轮共 126 个 short-greedy block 的 Metal 分段中位数为 6.803 ms，是 native front 最大分项。
- 主 `df2_mma_bn32_impl` 每线程保留 4 个 `simdgroup_matrix<float,8,8>` accumulator、4 组权重和 4 组 scale/bias；WK=16 时 reduction scratch 为 `15*4*32 float2 = 7.5 KiB`。
- 既有 `df2_qmm_k4096` 每线程只保留 2 个 accumulator、2 组权重和 2 组 scale/bias；对应 scratch 为 `15*2*32 float2 = 3.75 KiB`。
- Splash 的 Table16 register tile 是另一套输入与权重数据流，本轮不移植。fused QKV 路线已因 short-greedy 中位数 −0.225 tok/s 判 NO_GO 并撤销，不进入本轮。
- short-greedy 目标仍为至少 49.71 tok/s；本轮是局部 go/no-go，不预设单个 kernel 改动即可完成总目标。

## 正常路径主机分项诊断

新增独立环境变量 `DMLX_DF2_HOST_PROF`，只用于测量，不改变默认服务行为：

- `model_registry.zig` 在 `DMLX_DF2_PROF` 或 `DMLX_DF2_HOST_PROF` 任一存在时启用既有主机计时与 `[DF2_NATIVE_PROF]` 输出。
- Metal 的 `DMLX_DF2_PROF` 语义保持原样；仅设置 `DMLX_DF2_HOST_PROF` 时不创建额外 CommandBuffer、不 flush、不改变单 CommandBuffer 路径。
- ABBA 两轮基线和候选均设置 `DMLX_DF2_HOST_PROF=1`，使两臂获得相同日志开销和可比较的正常 `native_front_ms`。不得以 Metal 强制同步数据代替正常分项。
- host profiler 是独立诊断提交，默认关闭；QMM NO_GO 时可以保留该诊断，不作为性能功能开关或残留候选代码。

## BN16 kernel 结构

### 通用实现

新增 `df2_mma_bn16_impl<K, WK, OutT>`，沿用 `df2_qmm_k4096` 的以下结构：

- `TN=2, BN=16`，每线程两个 accumulator。
- 每个 K step 读取两组 `uint4` 权重和两组 scale/bias。
- `WK=16, BK=128, GS=64`，与待替换的 BN32 kernel 完全一致。
- reduction 使用 `part[15*2*32]`，sgid 0 按 wk 0 到 15 的既有顺序累加。
- 保留 BN32 helper 所需的 `out_stride`、`n_off`、`out_off` 参数，输出 dtype 继续支持 bf16；selector 的 f32 kernel 不在本轮修改。

新增 `df2_qmm_k5120_bn16` 和 `df2_qmm_k17408_bn16` 两个入口及对应 PSO。新增独立 `df2_enc_qmm_bn16` encoder helper，dispatch 为 `N_cur/16` 个 threadgroup，每个 threadgroup 仍为 `16*32=512` threads。原 BN32 helper 和 PSO 保留给未纳入候选的调用方。

### 替换范围

仅在 `dflash2_native_draft_front` 的五层循环内替换：

1. attention dynamic projection：K=5120。
2. Q、K、V 三个独立 projection：K=5120，权重和输出 buffer 均不融合。
3. MLP dynamic projection：K=5120。
4. down projection：K=17408。

以下路径明确保持原实现：

- o_proj 的既有 K=4096 BN16 kernel。
- 当前 fused SwiGLU。
- final norm、lm_head、selector_hidden_projection、top-k 和 readback。
- observe 的 fc/K/V、K=25600 projection。
- tree/accept/commit、词表分档、ANE、verify、Splash 和 main。

### 数值与内存约束

每个输出列继续使用相同输入、Q4 codes、scale、bias、K 维分段和 wk reduction 顺序。只允许 N 维 tiling 和并发调度变化，不得改变 QMM inner loop、fast-math、权重布局、activation dtype 或输出内容。

不增加权重或 activation buffer。每个 threadgroup 的 reduction scratch 从 7.5 KiB 降为 3.75 KiB，threadgroup 数量增加是占用率实验的一部分，不扫描其他 tile。初始化不复制权重，不增加常驻模型内存；peak RSS 仍须 ≤34 GB。

## 正确性与错误处理

- 新 PSO 创建失败时沿用既有 native 初始化失败和 MLX fallback，不保留半初始化路径。
- Metal command buffer 继续检查 `Completed`；profiling 默认关闭时保持单 CommandBuffer。
- greedy 必须与 `.auto/golden_greedy.json` 逐字一致，short/ctx2k greedy E[t] 不得改变。
- sampled 继续执行既有精确 rejection sampling，不得修改 proposal、logits、tree 或 accept。
- 新 kernel 只接受 N_cur 为 16 的整数倍的既定 shape；不满足时在初始化或编码前拒绝，不能越界写尾部。

## 测量与 go/no-go

原始产物保存到 `artifacts/dflash2_native_low_register_qmm_20261203/`。基线提交包含独立 host profiler，但不含 BN16 候选。A1/B1/B2/A2 均使用 ReleaseFast、同一模型与提示、`DMLX_DF2_HOST_PROF=1`，保存 console、server log 和 JSON。

1. 基线和候选各取 short-greedy 正常 `native_front_ms` 的合并中位数。候选必须至少下降 **0.30 ms/block**。
2. short-greedy ABBA 中位数必须至少提高 **0.15 tok/s**，且提升大于基线两轮差值的绝对值。
3. Core GMean 和 sampled 不得出现可重复回退；greedy E[t] 不得改变，sampled E[t] 不得出现可重复回退；peak RSS ≤34 GB。
4. `.auto/checks.sh` 与 `bash scripts/run_kernel_tests.sh` 必须成功，greedy 逐字一致。不得修改既有 bucket-down 性能阈值来放行候选；若该无关门槛持续不稳定，报告阻塞而不是宣称全套通过。
5. `make test` 与既有 723 pass、36 skip、8 fail 基线逐项比较，任何新增失败都阻止保留。
6. 尝试 `bash scripts/run_mla_attention_test.sh`；若仍缺 DeepSeek-V4-Flash-4bit，记录为独立 MLA 回归阻塞，不用 Qwen 模型替代。

全部满足才保留 BN16。任一性能或正确性门槛未达到时，完整撤销两个 BN16 kernel、PSO、helper 和五层调用替换，不增加 opt-in 性能开关，不继续扫其他 BN/WK。独立 host profiler 可作为默认关闭的测量基础设施保留。NO_GO 后如需继续，只能另写不同数据流的设计，例如 Table16 register tile，并重新评估成本。

## 验收边界

本轮只证明或否定“减少 accumulator 和 scratch 能提高五层 forward 性能”。即使达到局部门槛，也不宣称全面超越 Splash；最终仍需 short greedy ≥49.71 tok/s、Core GMean 不回退、E[t] 约 4.0、greedy 逐字一致和 sampled 无退化。

## 实验结果（2026-12-03）

候选提交 `61c0de9` 完成 A1/B1/B2/A2 后判定 NO_GO，并由 `8548b75` 完整撤销。基线/候选正常 `native_front` 中位数为 8.5715/8.5425 ms，仅下降 **0.029 ms**，远低于 0.30 ms 门槛。short greedy 中位数从 46.575 提高到 46.745 tok/s，但 Core GMean 和 sampled 中位数出现回退，因此不能保留。

`.auto/checks.sh` 和独立 kernel 套件通过，greedy 逐字一致，short/ctx2k greedy E[t] 保持 3.46/3.75，完整 `make test` 没有新增失败。独立 host profiler 提交 `09c5c4f` 保留，默认关闭。原始产物与判定见 `artifacts/dflash2_native_low_register_qmm_20261203/verdict.json`。
