# ANE 两步流水线 FFN 微基准设计

状态：草案（用户已批准方向：按 Splash 两步流水线设计）

## 背景

`2026-12-05-ane-resident-ffn-split-design.md` 已证明常驻 ANE 程序的内存与计时可行：12800 channel、rows=2048 评估 49.0 ms，与 GPU 并发时约慢 3%。只拆 FFN（一步）时预计 2k TTFT 约 8.2 s，仍高于 Splash 的 7.3 s。

Splash（`runtime/ops/AneFfn.hpp:28-65`，`QwenTarget.cpp:157-166`）在 ≥1024 行时把 chunk 分成两半，ANE 算 97% 的 FFN channel；ANE 算一半的 FFN 时，GPU 算另一半的 mixer。同机日志：`share 0.97 in two steps from 1024 rows`，`mixer 71.3 ms a full chunk's layer`。

## 本轮要回答的问题

1. 半块（rows=1024）、ANE 占 97% channel 时，ANE 评估时间是多少？线性外推值约 32 ms（每半块）。
2. ANE 评估与 GPU 上 mixer 量级的负载同时运行时，两边各慢多少？
3. 按 1、2 的实测，两步流水线每层（2048 行）的估算是否 ≤ GPU-only 的 0.6×？

## 非目标

不接入 serving，不加载 27B 模型，不用真实权重；不做权重重量化 kernel（只计入估算项）。

## 方法

### ANE 程序

- 修正 probe 的 MIL 生成，使 rows 与 channel 可配置：
  - 查清 rows=1024 时 `Program Inference error 0x1d` 的原因并修正。
  - `down_widths` 改为按 `INTERMEDIATE` 分段（每段 ≤2560，512 对齐），不再写死 5×2560。
- 配置：rows=1024，`INTERMEDIATE=16896`（33×512，17408 的 97.1%）。
- 数值：抽样 1 层 CPU reference，相对 RMS ≤10%。

### GPU mixer 代理负载

mixer 的主体是投影 qmm。64 层中 48 层是 GDN，代理负载取 GDN 层的投影：qkv [10240,5120]、z [6144,5120]、out [5120,6144]，rows=1024。先单独计时，与 dmlx 每层 mixer 约 37 ms（半块，2048 行约 74 ms 的一半）比较，报告代理负载覆盖的比例。它不含 recurrence 与 attention 计算，带宽压力可能低于真实 mixer，结论中如实写明。

### 并发测量

沿用两进程按时间戳对齐的方法（`bench-ffn-split loop` 加 `mixer` 模式），ANE 用 `--resident`。

## 估算与门槛

每层（2048 行）两步估算：

`max(2 × ANE_半块_并发, GPU_mixer_2048 + GPU_3%_FFN + 重量化) + join`

- `GPU_mixer_2048`：dmlx 实测约 74 ms（从 2k prefill 推出）。
- `GPU_3%_FFN`：由 `bench-ffn-split` 测 512 channel。
- 重量化：未实现，按 Splash 未公开数值无法取，先记 0 并单列为风险，接入 spec 时实测。

GO 条件：估算 ≤ GPU-only 每层（约 245 ms）的 0.6×，且 RMS ≤10%。另报告"ANE 是否比 GPU mixer 短"，因为两步模式的上限由两者中较长的一方决定。

## 风险

- 代理 mixer 低估带宽竞争。
- rows=1024 的推理错误可能不只是 MIL 写死问题；若无法修复，两步路线 NO_GO，退回一步方案。
- 重量化开销未计入，可能让 GPU 一侧变长。

## 产物

`artifacts/ane_two_step_ffn_20261206/`：日志、verdict，结论追加到本 spec。

## 结果（2026-12-06）

产物：`artifacts/ane_two_step_ffn_20261206/`。

- MIL 改由 `scripts/gen_dynamic_ffn_mil.py` 生成，12800×2048 输出与原 fixture 逐字节一致；probe 的 down 分段改为按 `INTERMEDIATE` 计算。
- rows=1024 推理错误的原因是 fixture 只有 rows=2048 的形状；用生成的 MIL 后，12800×1024 正常（RMS 0.0328）。
- 数值：16896×1024 抽样 RMS 0.0329，≤10%。
- ANE 评估中位数（各 100 次）：16896×1024 为 36.04 ms，12800×1024 为 26.46 ms，16896×2048 为 66.51 ms。
- 并发：GDN 投影代理负载（rows=1024）单独 36.56 ms，与 ANE 重叠时 36.75 ms；ANE 16896×1024 在 GPU 忙时 34.36 ms。竞争可以忽略。

每层（2048 行）两步估算：ANE 2×34.4 = 68.7 ms；GPU mixer 约 74 ms + 512 channel FFN 约 5 ms（按 4352 channel 的 43.0 ms 线性外推）+ join 约 1–2 ms ≈ 81 ms。取较长的 GPU 一侧约 81 ms，为 GPU-only 约 245 ms 的 0.33×，GO。

瓶颈现在在 GPU 一侧。未计入的权重重量化（4-bit 到 int8，每层一次）会直接加在 GPU 上，接入前必须实测。

### 权重重量化

`bench-ffn-split requant 16896`：用 MLX 通用算子（反量化到 bf16、512 块稠密矩阵旋转、逐行 int8 量化）每层 gate/up/down 中位数 55.1 ms（p10 53.1，p90 56.8）。这是上限，不是可用实现：

- 若直接计入 GPU 一侧，每层约 136 ms，为 GPU-only 的 0.55×，勉强过门槛，并失去大部分收益。
- 预先量化并常驻需要 64 × 3 × 16896 × 5120 字节约 16.6 GB，加上现有约 17 GB 峰值会逼近 34 GB 上限，不采用。
- Splash 用专门的 Metal kernel（`ane_ffn_weights_gguf`）在 GPU 上提前一层生成。按带宽估算（读约 130 MB、写约 260 MB）应在 2–4 ms。

结论：两步方案成立的前提是一个融合的重量化 kernel（4-bit 反量化 + 快速 Hadamard + 逐行 int8 一次完成）。下一步先实现并计时这个 kernel，门槛为每层 ≤8 ms，数值与 MLX 参考逐元素一致（int8 差值 ≤1）。

### 融合重量化 kernel（`src/metal_infer/ane_requant.zig`）

一个 threadgroup（256 线程）处理一行：4-bit 反量化、可选的 512 块 FWHT 加符号与 1/√512、整行最大值归约、逐行 int8 量化一次完成，值保存在寄存器中，权重只读一遍。输出 `q` int8 与 `s` fp16，满足 `w ≈ q × s / 128`。只支持 MLX affine 4-bit，group size 64，列数与列偏移为 512 的倍数。

- 数值：两个单元测试与 CPU 参考比较（gate 8×5120；down 带旋转、列偏移 512、宽 1024），int8 差值 ≤1，scale 相对误差 ≤0.2%，通过。
- 计时（`bench-ffn-split fused 16896`，gate/up 各 16896 行 + down 16896 列旋转）：中位数 4.69 ms（p10 4.66，p90 4.75）。第一版两遍读权重为 11.10 ms。

门槛 ≤8 ms，GO。每层两步估算更新为 GPU 一侧约 81 + 4.7 ≈ 86 ms，为 GPU-only 约 245 ms 的 0.35×。
