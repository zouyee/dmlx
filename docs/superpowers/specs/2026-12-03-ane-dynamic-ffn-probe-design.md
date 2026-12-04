# 动态权重 ANE FFN 隔离微基准设计

日期：2026-12-03
状态：数值与动态权重检查通过；回收修复实验失败，动态 ANE 路线 NO_GO

## 目标

在不启动 dmlx serving、不加载 27B 模型、不改变默认配置的前提下，验证一个固定 shape 的 ANE FFN program 能否通过动态 INT8 surfaces 连续服务 64 层不同权重，并明确 aned 的内存增长与 unload 回收行为。

本实验只回答“动态权重架构是否可行”。它不是 TTFT 优化提交，不直接接入 GPU staging 或真实 prefill，也不恢复 `DMLX_ANE_FFN=1` 的静态模型路径。

## 必须保留的架构约束

- 禁止 192 个静态 `.mlmodelc`、逐层 `modelWithContentsOfURL` 和第二份完整模型权重。
- 只编译、加载一个 program；64 次评估都复用该 program 和同一组输出/激活 surfaces。
- 权重是每次评估可替换的输入，双缓冲交替使用；第 0、31、63 层必须能被输出证明是不同权重，而非编译期常量。
- 使用 AppleNeuralEngine 私有接口前检查类、selector 和 type encoding；接口不可用或签名变化即 NO_GO，不回退到静态 CoreML。
- 使用 Hadamard rotation 和逐行 scale 控制 W8A8 异常值，保留 ANE 中间值范围约束，不把未经处理的 Q4 直接交给 ANE。

## 微基准组成

新增独立测试 harness 和运行脚本：

- `tests/test_ane_dynamic_ffn.m`：MIL program 生成、私有 API 检查、surface 生命周期、评估与 CPU reference。
- `scripts/test_ane_dynamic_ffn.sh`：仅编译并运行该 harness，保存日志，不启动模型服务。

固定形状为 `M=1024, hidden=5120, intermediate=17408`，与 Qwen3.8 FFN 一致。首轮只实现一个固定行数 function，不扫描 shape、channel share 或输出 block。

### 数据与执行序列

1. 创建一份 MIL program 和两套权重 surfaces，记录 program 编译、load、evaluate、unload 次数。
2. 对 layer 0..63 生成确定性、低幅度的不同 Q4 风格权重和逐行 scale，交替写入两套动态 surfaces。CPU staging 仅用于架构验证，单独计时，不能冒充最终 GPU staging 性能。
3. 每层调用同一个 ANE procedure，复用激活和输出 surfaces。不得重新编译或重新加载 program。
4. 对第 0、31、63 层的前 8 行计算 CPU reference，避免全矩阵 CPU 成本掩盖 ANE 测量。比较 gate、up、SwiGLU 和 down 的输出。
5. 在第 0、16、32、48、63 层后采样进程与 aned RSS，最后 unload 并再次采样。保存编译、加载、各层评估和 unload 的独立耗时。
6. 再执行一次完整流程，以区分稳定回收与偶然波动。运行期间不得同时启动其他 ANE 工作负载。

原始日志保存到 `artifacts/ane_dynamic_ffn_probe_20261203/`，包含 MIL 元数据、API 检查、执行计数、RSS 时间序列、数值误差和分层耗时。

## 数值验收

- 三个抽样层的 gate/up/SwiGLU/down 输出均有限，无 NaN/Inf、越界或 Metal/ANE 错误。
- 相对 RMS 误差按 Splash 的 FFN 检查口径不得超过 10%，并分别报告每层误差，不能用三层平均掩盖失败。
- 输出必须随权重变化；若三层输出一致或 program 实际读取静态权重，立即判失败。
- 本微基准的近似误差只用于架构筛选，不代表允许 serving 输出近似。真实接入仍必须另行通过 greedy 逐字一致和 sampled 精确拒绝采样，任何文本或语义退化都阻止默认启用。

## 内存与稳定性验收

两次运行均需满足：

- compile=1、load=1、evaluate=64、unload=1；无额外 `.mlmodelc` 写入。
- 第 32 层到第 63 层不得呈单调 RSS 增长；最终 aned RSS 增量不得超过 **2 GiB**。
- unload 后残余增量不得超过峰值增量的 **25%**；若 RSS 受系统其他活动影响，必须保留原始时间序列并解释为不可判定，不能挑选最低值放行。
- 无 watchdog、整机重启、Metal/ANE timeout、崩溃或不可恢复错误。

内存门槛只用于微基准，不代表 27B 模型的最终 wired-memory 预算。后续真实接入仍须满足 peak RSS ≤34 GB，并为 MLX GPU wired_limit 与 ANE/IOSurface 设置统一余量。

## go/no-go 与后续边界

只有数值、执行计数、内存和稳定性全部通过，才允许编写下一阶段设计：GPU 上的 Q4→INT8 动态转换、双缓冲事件同步、GPU/ANE FFN 分工和真实 prefill 性能 ABBA。下一阶段必须重新评审性能与端到端正确性，不由本 spec 自动授权。

任一门槛失败即停止，不接入 serving，不生成静态替代实现，不继续扫描 program shape。保存 harness 和原始日志作为 NO_GO 证据；若失败涉及私有接口或 ANE 运行时，后续优先回到 GPU-only prefill，而不是反复重启 aned。

## 实验结果（2026-12-04）

测试 harness 与参考 MIL 提交为 `43647d0`。使用已知可编译的 12800×2048 FFN program 后，私有 API 检查、编译、load、128 次评估和 unload 均完成，但输出全为零，三个抽样层 RMS 均为 1.0，未通过数值门槛。两轮 aned RSS 增量很小，但 unload 后残余比例分别为 96.08% 和 95.65%，也未能满足不超过 25% 的回收门槛。

原始产物与机器判定位于 `artifacts/ane_dynamic_ffn_probe_20261203/verdict.json`。没有修改 serving、静态 ANE 源或默认配置。动态权重接入与 GPU staging 不再进入下一阶段，后续回到 GPU-only prefill 调度与流水优化。

## 恢复调试检查点（2026-12-04）

上述“输出全零”不是有效的架构否决证据：后续最小探针证明私有 API、shared event、FP16 surface 和动态 INT8 matmul 均能正确执行，完整 FFN 的全零主要由 harness 自身的布局、reference 和合成数据幅度问题造成。该检查点在 scale=4 下完整 FFN 尚有 15.14% RMS；后续修复见下一节。

已定位并修正的 harness 问题：

- `x`、`tx`、`y` 的 IOSurface 行列尺寸与 MIL 不一致；新增 `--layout` 回归门槛，旧代码按预期失败，修正后通过。
- 单个 INT8 matmul 探针的输入/输出 stride 声明错误；修正后 `--simple` 的 64 个抽样输出 RMS 为 0。
- 输出实际为 channel-major，旧 reference 按 token-major 读取；第二个输入 segment 还被错误加上 2560 的越界偏移。
- `sg/su/sd` 的物理行 stride 为 32 个 FP16，旧写入与 CPU reference 都按连续数组索引，使 ANE 只在部分 channel 读到非零 scale。修正后 512-channel SwiGLU 的 RMS 从 0.45122 降至 **0.00040436**。
- 原 gate/up scale=0.25 的合成数据使中间量化输出全部归零；当前诊断使用 scale=4，不代表真实模型权重或最终 serving 参数。

原始日志保存在同一 artifacts 目录的 `layout_red.log`、`sum_probe.log`、`simple_probe_strides_fixed.log`、`hidden_512_scale_stride_fixed.log`、`rotated_scale_stride_fixed.log` 和 `full_scale_stride_fixed.log`。64×64 FP16 加法通过，单个动态 INT8 matmul 通过；rotation 抽样 RMS 为 **0.11739209**，完整 layer 0 为 **0.15143314**，所以数值门槛仍未通过。

下一阶段只隔离 `hd` 与 down：使用旁路 program 检查中间量化，并用已验证的中间值核对 down matmul。最终重跑前还必须让 64 层使用可区分的动态权重、按实际 ANE 输出判定权重变化，并重新执行两轮 unload/RSS 验收。不得用当前 scale=4 或旁路数值结果宣称真实模型正确，不得接入 serving，不得恢复静态 `.mlmodelc` 串流。

## 数值修复与正式两轮检查（2026-12-04）

`--quantized` 旁路在 scale=4 下的 RMS 为 **0.15619024**，与完整 FFN 的 0.15143314 接近；独立 `--down` program 使用动态 FP16 `hd`、五段 INT8 down weights 和逐行 scale，512-channel 抽样 RMS 只有 **0.00051289**。因此 down matmul 与最终 scale 路径正确，误差主要来自 rotation/中间量化前的低幅度数值范围。

基于 scale=4 时 Hadamard 乘积大量落在 FP16 次正常数附近的假设，只追加了一次 scale=8 实验，没有进行幅度或几何扫描。结果为 rotation **0.02685429**、`hd` **0.03329040**、完整 layer 0 **0.03302386**，确认低幅度是误差放大的主要因素。scale=8 仅是合成微基准输入，不代表真实模型 activation 或最终 serving 参数。

正式 harness 已改为每层写入不同的 gate/up/down 权重，并逐层比较实际 ANE 输出 hash，不再用 CPU reference energy 判定动态变化。`full_scale8_dynamic64.log` 的两轮结果为：

- compile=2、load=2、evaluate=128、unload=2；第 0、31、63 层均逐层使用新权重。
- 两轮最大 RMS **0.03312644**，通过 10% 数值门槛；抽样层实际输出明显不同。
- 最大 aned RSS 增长 **0.00071716 GiB**（约 0.73 MiB），没有观察到随层数持续膨胀。
- unload 残余比例 **0.95744681**，仍触发 NO_GO；但它对应的是亚 MiB 绝对变化，当前证据不足以区分异步回收与 RSS 采样噪声，也不足以据此放宽门槛。

下一步只补内存证据：记录 baseline/peak/before/after 的绝对值和 unload 后时间序列，增加不带 CPU reference 的重复 load/evaluate/unload 循环，并在 verdict 中显式记录动态输出与单调增长标志。内存门槛尚未通过，GPU staging、serving 接入和真实模型性能实验仍未获授权。

## 重复 load/unload 内存检查（2026-12-04）

新增 `--memory` 模式：六轮、每轮 64 层不同动态权重，共 384 次评估；该模式明确写入 `numeric_checked=false`，不重复使用或伪造上一轮 RMS。每次绑定与评估增加局部 autoreleasepool，与 Splash 的 request/event 生命周期一致；同时记录 baseline、loaded、before/after unload、100/500/1000 ms 和 surface release 后的绝对 aned RSS。

`memory_six_trials.log` 每轮重新 compile：首个 baseline 为 24,112 KiB，最后 unload 1 秒后仍为 33,440 KiB，净增长 **9,328 KiB**；六轮均没有 unload 回收，机器判定 `dynamic_changed=true`、`monotonic_rss_growth=true`、`decision=NO_GO`。

`memory_single_compile.log` 只在第一轮 compile，后续五轮仅 load/evaluate/unload：首个 baseline 为 33,424 KiB，最后 unload 1 秒后为 37,680 KiB，净增长 **4,256 KiB**，约每轮保留 704 KiB。单层到第 63 层的 RSS 基本稳定或略降，但跨 load/unload 的 baseline 每轮上升；100 ms、500 ms、1 秒及释放客户端 surfaces 后均未归还。最终 verdict 为 compile=1、load=6、evaluate=384、unload=6、`dynamic_changed=true`、`max_unload_residual_1s_fraction=1.0`、NO_GO。

这证明问题不是单纯的亚 MiB 采样噪声，也不是重复 compile 缓存：当前私有 API 生命周期存在稳定的逐次 load 保留。数值通过不再足以推进架构；在找到可验证的回收方式前，禁止 GPU staging 和 serving 接入，也不得以“保持 program 常驻”绕过回收要求。下一步只测试 unload 后 purge 或重建 `_ANEModel` 是否能归还内存，并分别记录对重新加载成本的影响；若无可行修复，动态 ANE 路线保持 NO_GO。

## purge、模型重建与对照结果（2026-12-04）

为隔离 load/unload 生命周期，以下诊断每轮只评估 1 层，不做 CPU reference，verdict 均标记 `numeric_checked=false`。新增每 trial autoreleasepool，并分别记录 unload 后与 purge/模型销毁后的 recovery RSS。

- `memory_purge.log`：6 轮 unload 后调用 `purgeCompiledModel`，下一轮重新编译。每轮 RSS 仍增加约 656–752 KiB，purge 后没有任何回收；`max_recovery_residual_fraction=1.0`。重编译每次约 **3.8–3.95 秒**，既没有解决内存，也不适合作为 idle reload。
- `memory_recreate_12.log`：只编译一次，每轮销毁并重建 `_ANEModel`，复用编译缓存。后续 load 约 **6.7–8.6 ms**，第 4、9、11 轮各保留 704 KiB，其余轮次不增长；首轮 baseline 36,272 KiB，最后一轮 38,432 KiB，净增 **2,160 KiB**，`max_recovery_residual_fraction=1.0`，NO_GO。
- `memory_control_12.log`：同样的每 trial autoreleasepool、12 轮单层和单次编译，但保持同一个 `_ANEModel`。第 5、7、11 轮各保留 704 KiB，首轮 baseline 38,384 KiB，最后一轮 40,544 KiB，也净增 **2,160 KiB**，`max_recovery_residual_fraction=1.0`，NO_GO。

模型重建组与持久模型对照组的增长总量和失败门槛相同，不能把部分轮次不增长归因于模型重建。purge 无效，模型重建无可靠收益；100 ms/500 ms/1 秒延迟与客户端 surface 释放也都不能保证回收。至此，数值修复并未改变动态 ANE 的最终 NO_GO：没有满足既定回收门槛的可行生命周期，不进入 GPU staging、serving 或真实模型 ABBA，不恢复 192 个静态 `.mlmodelc`。

连续三轮内存实验分别完成噪声/时间序列检查、compile 与 load 分离、purge/recreate/control 对照，均未找到回收机制。在出现有证据的新 ANE 生命周期方案前，继续重复这些实验没有收益；其他 verify、decode 与 GPU-only prefill 路线已分别记录 NO_GO，因此当前总目标等待新路线或完成条件调整。
