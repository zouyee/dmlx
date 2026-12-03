# DFlash2 native fused QKV 减重设计

日期：2026-12-03
状态：已审阅并执行；实验 NO_GO，源码已完整撤销

## 目标

在五层 native DFlash2 forward 中，把每层独立的 Q、K、V 三次 Q4 projection 合并为一次 `K=5120, N=6144` projection，减少 dispatch 和重复输入读取，同时保持每个输出列的既有计算顺序。

本轮只验证路线 A：初始化时复制并拼接 Q/K/V 权重。它是有明确撤销条件的性能实验，不预设能够单独达到 49.71 tok/s，也不同期实施多指针 kernel、低寄存器 QMM 或其他几何扫描。

## 已有证据与约束

- Metal 分段两轮共 126 个 short-greedy block：`layers_ms=6.803 ms`，是 `native_front` 的最大分项；正常路径 `native_front=8.562 ms`。
- 当前每层 Q/K/V 分别为 `[4096,5120]`、`[1024,5120]`、`[1024,5120]` 的 Q4/GS64 权重，调用同一个 `df2_qmm_k5120`，`WK=16, BN=32`。
- 合并后 `N=4096+1024+1024=6144`，可被 `BN=32` 整除，现有 `df2_mma_bn32_impl<5120,16,bfloat16_t>` 不需要改变 inner loop。
- Splash 在加载时合并 Q/K/V projection，但本轮只把它作为结构参照，收益必须由 dmlx 自己测量。
- short-greedy 基线为 46.98–47.07 tok/s，目标为至少 49.71 tok/s；Core GMean、E[t]、greedy 和 sampled 正确性不得退化。
- 默认路径必须直接生效，不新增用户需要设置的性能开关。ANE、verify、tree/accept/commit、词表分档和 main 不在本轮范围内。

## 权重初始化

### 合并格式

为每个 `Df2Layer` 增加一个 `qkv_proj: Df2Q4`。初始化时分别分配连续的 weights、scales、biases Metal shared buffers，按 Q、K、V 的行顺序复制：

```text
qkv_proj.w      = [ q_proj.w      | k_proj.w      | v_proj.w      ]
qkv_proj.scales = [ q_proj.scales | k_proj.scales | v_proj.scales ]
qkv_proj.biases = [ q_proj.biases | k_proj.biases | v_proj.biases ]
```

每个源 tensor 在 `initDf2Native` 中已经 `eval()`，复制必须使用其 host view 的实际指针和精确字节数，不改变 Q4 codes、scale、bias 的位表示，也不反量化或重量化。目标布局保持行主序：

- packed weights：每行 `5120/2 = 2560` bytes，共 6144 行。
- scales/biases：每行 `(5120/64)*2 = 160` bytes，共 6144 行。

初始化只接受既定的 Q/K/V shape、Q4 和 GS64；分配、尺寸或复制前置条件失败时返回 native 初始化失败，沿用现有 MLX fallback，不保留半初始化的 fused native 路径。

原模型权重不能释放，因为 MLX fallback 和其他调用方仍拥有并使用它们。`DFlash2LayerDesc` 的 ABI 不变；fused buffers 仅由 `DFlash2NativeEngineImpl` 持有并随引擎销毁。

### 内存预算

每层新增：

- weights：`6144*5120/2 = 15 MiB`
- scales：`6144*80*2 = 0.9375 MiB`
- biases：`0.9375 MiB`
- 合计：`16.875 MiB`

五层合计 **84.375 MiB**。新的 `buf_qkv [8,6144] bf16` 为 96 KiB，与被替换的 `buf_q + buf_pk + buf_pv` 总容量相同，因此 activation 净增量为零。初始化复制耗时和 peak RSS 必须记录；peak RSS 仍不得超过 34 GB。

## Forward 数据流

### 单次 QKV projection

用一次调用替换当前三次 `df2_enc_qmm_bn32`：

```text
buf_prep [8,5120] × qkv_proj [6144,5120] -> buf_qkv [8,6144]
```

调用参数为 `M=L, N_cur=6144, out_stride=6144, n_off=0, out_off=0, wk=16`。每行的输出布局固定为：

```text
[ Q: 0..4095 | K: 4096..5119 | V: 5120..6143 ]
```

QMM 的 K 维遍历、simdgroup 累加顺序、Q4 解码和 bf16 写回保持不变。不得借融合改变 fast-math、group size、WK 或输出 dtype。

### Q/K norm 与 RoPE

`df2_qk_norm_rope` 增加行 stride 和列 offset 参数，索引从原来的紧凑 `(t*n_heads+h)*128+d` 改为：

```text
t*row_stride + col_offset + h*128 + d
```

Q 使用 `row_stride=6144, col_offset=0`；K 使用 `row_stride=6144, col_offset=4096`。两次调用共享 `buf_qkv`，仍在原位置原位更新；norm、RoPE、simd reduction 和写回顺序不变。

### Ring SDPA

`df2_ring_sdpa_partial` 显式接收 Q 和 block K/V 的行 stride。Q 从 `buf_qkv` 列 0 读取，block K/V 分别从列 4096、5120 读取；ring K/V 的既有紧凑布局和索引不变。

仅把原来的固定 `32*D`、`8*D` 行步长替换为对应参数，不改变 split 策略、softmax、scale、累加、direct output 或 reduce kernel。不得通过额外 Q/K/V activation copy 回避 stride 修改。

五层之后的 final norm、lm_head/selector、top-k、readback 和 host tree selection 保持原样。profiling 默认关闭时仍是单 CommandBuffer。

## 正确性与错误处理

- 拼接前后逐字节复制权重；任何 shape/dtype/stride 假设不成立都在初始化阶段拒绝，不在 decode 中动态修复。
- Metal command buffer 继续检查 `Completed`；既有错误返回和 MLX fallback 语义不变。
- greedy 输出必须与 `.auto/golden_greedy.json` 逐字一致，且同提示的 greedy E[t] 不改变。
- sampled 必须继续走现有精确 rejection sampling；不得修改 logits、proposal、tree 或 accept 逻辑。
- 若实现不能保持上述条件，停止实验并撤销 fused QKV，而不是放宽容差。

## 测量与 go/no-go

原始产物保存到 `artifacts/dflash2_native_fused_qkv_20261203/`。基线和候选均使用 ReleaseFast、同一模型、同一提示、无其他 GPU benchmark 的正常默认路径；profiling 数据只用于解释，不用于比较 tok/s。

1. 记录初始化复制耗时和额外内存，运行两次基线、两次候选的 short-greedy/Core ABBA 测量，保存 console、server log 和 JSON。
2. 从 server log 提取正常 `native_front_ms`。候选两轮合并中位数相对基线至少下降 **0.20 ms/block**，才达到继续保留路线的性能门槛。
3. short-greedy ABBA 中位数至少提高 **0.10 tok/s**，且提升应大于基线自身两轮差值的绝对值；否则判为噪声或收益不足。
4. Core GMean 和 sampled 不得出现可重复回退；greedy E[t] 不得改变，sampled E[t] 不得出现可重复回退；greedy 必须逐字一致，peak RSS 必须 ≤34 GB。
5. 运行 `.auto/checks.sh` 和 `bash scripts/run_kernel_tests.sh`，二者必须成功。运行 `make test`，与 723 pass、36 skip、8 fail 的既有红色基线逐项比较；任何新增失败都阻止保留。
6. 尝试 `bash scripts/run_mla_attention_test.sh`。若本机仍缺 DeepSeek-V4-Flash-4bit，记录为未执行的独立 MLA 回归，不以 Qwen 模型替代，也不声称其通过。

只有性能、正确性和回归门槛全部满足时才保留路线 A。若任一性能门槛未达到，完整撤销权重拼接、fused buffer 和 stride 改动，不增加默认关闭的残留开关，并记录 NO_GO；下一步另写低寄存器 kernel 设计，不继续扫 QKV 几何参数。

## 验收边界

本轮保留只代表 fused QKV 是有价值的局部减重，不代表“全面超越 Splash”已经完成。最终优化仍需单独达到 short greedy ≥49.71 tok/s、Core GMean 不回退、E[t] 约 4.0、greedy 逐字一致和 sampled 无退化；剩余差距决定是否需要新的低寄存器 QMM 设计。

## 实验结果（2026-12-03）

候选提交 `dfb1b73` 完成 A1/B1/B2/A2 测量后判定 NO_GO，并由 `b1b2976` 完整撤销。基线 short greedy 为 46.96/46.72 tok/s，候选为 46.39/46.84 tok/s；中位数变化为 **−0.225 tok/s**，未达到 +0.10 tok/s 门槛。Core GMean 中位数从 44.115 提升到 44.385，但不能抵消 short-greedy 和 sampled 门槛失败。

greedy 输出逐字一致，short/ctx2k greedy E[t] 分别保持 3.46/3.75，完整 `make test` 没有新增失败。独立 kernel 套件通过；`.auto/checks.sh` 内既有 bucket-down 相对性能门槛两次失败，单独正确性和 greedy 核验通过。正常路径没有 `native_front_ms` 日志，因为 `DMLX_DF2_PROF` 会同时启用 Metal 强制同步，因此未伪造该分项数据。

完整原始产物和机器判定保存在 `artifacts/dflash2_native_fused_qkv_20261203/verdict.json`。路线 A 不保留 84.375 MiB 权重复制；下一轮按既定约束转向新的低寄存器 kernel 设计，不继续扫描 fused QKV 几何参数。
