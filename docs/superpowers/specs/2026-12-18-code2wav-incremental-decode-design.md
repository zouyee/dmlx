# Code2Wav 增量解码设计

日期：2026-12-18

## 背景与目标

Qwen3-Omni Realtime 当前每产出 25 个新 codec 帧，就把最多 25 个历史帧拼在前面，重新执行完整 Code2Wav，再丢弃历史帧对应的 PCM。稳态每批计算 50 帧，只输出 25 帧，重复计算约一倍。同步、异步和尾帧路径都依赖这套窗口重算。

目标：

- 每批只把新 codec 帧送入网络，不重新计算历史帧。
- 任意分块得到的 PCM 拼接后，与同一组 codes 整段一次解码的结果数值一致。
- 保留首帧低延迟、25 帧稳态异步解码和尾帧 flush 行为。
- 每条语音流的状态独立，并在流结束时完整释放。

参考实现为 `../sglang-omni` 的提交 `72bc179af`、`0c521f191` 和 `3a4e73436`，主要文件：

- `sglang_omni/models/qwen3_omni/components/code2wav.py`
- `sglang_omni/models/qwen3_omni/components/incremental_codec.py`
- `sglang_omni/models/qwen3_omni/components/codec_state_pool.py`
- `tests/unit_test/qwen3_omni/test_code2wav.py`

## 方案选择

采用每条 `SpeechStream` 自持完整增量状态、由现有 MLX 算子执行的方式。

另两个方案不满足当前取舍：只缓存 pre-transformer K/V 仍会重复计算卷积栈；直接引入固定 Ring、跨请求 slot 池和原地 Metal 状态交换会把首轮改动扩展到并发资源管理与新内核。当前 dmlx 每条 Realtime turn 创建独立 `AsyncSpeechStream`，无需先引入跨请求池。

## 模块边界

改动集中在 `src/models/qwen3_omni/code2wav.zig`，必要时只在现有测试注册文件中接入测试。

保留公开整段接口：

```zig
Code2WavModel.decodeFrames(frames) -> []f32
```

新增模型内部增量能力，由 `SpeechStream` 调用：

```zig
Code2WavModel.decodeIncremental(frames, state) -> []f32
```

`decodeIncremental` 的输入只含尚未解码的新帧，返回也只含这些帧对应的 PCM。`SpeechStream` 继续负责首批与稳态批量阈值；`AsyncSpeechStream` 继续负责后台执行和 PCM 投递顺序。调用方接口及 Realtime 回调协议不变。

整段与增量路径共享 embedding、transformer 层、ConvNeXt、decoder block 和 PCM 转换代码。差异仅由可选流状态驱动，避免两份网络实现漂移。

## 每流状态

内部 `Code2WavStreamState` 保存：

1. **pre-transformer K/V**
   - 8 层各自保存 K、V。
   - K 保存施加 RoPE 后的值。
   - 新帧 RoPE offset 使用流内绝对帧位置，不使用本批局部下标。
   - 每次只保留最新 `sliding_window - 1` 个历史位置，默认 71；本批新帧在 attention 前临时并入。
   - 每条流另存下一帧的绝对位置。

2. **因果卷积历史**
   - 两个 upsample ConvNeXt depthwise conv。
   - `decoder.0`。
   - 四个 decoder block 中三个 residual unit 的 `conv1`，共 12 个。
   - 最后的 `decoder.6`。
   - 共 16 个非空历史。kernel size 1 的 `conv2` 不需要历史。
   - 每项长度为该卷积的实际左 padding，即 `(kernel_size - 1) * dilation + 1 - stride`；dilation 导致的右侧对齐零仍按整段公式保留。

3. **转置卷积 overlap**
   - 两个 upsample transposed conv 和四个 decoder transposed conv，共 6 项。
   - 每项保存 `kernel_size - stride` 个尚未提交的输出采样位置。

状态使用 MLX `Array` 持有，所有替换遵守明确的 ownership 和 `deinit`/`errdefer`。首版用 concatenate/slice 完成状态更新，不做原地写。

## 数据流与数学语义

### 首批

首批默认只有 1 帧。冷状态的卷积历史等价于整段路径的零左 padding，转置卷积没有上一批 overlap。

首帧 transformer 仍可使用 `attention = V`，避免 Q projection 和 SDPA；但必须计算 K/V、对 K 施加位置 0 的 RoPE 并写入状态，供后续批次使用。

### pre-transformer 后续批次

每层仅对当前新帧执行 norm、QKV、attention 输出和 MLP：

1. 以本批起始绝对位置对新 Q/K 施加 RoPE。
2. attention 的 K/V 输入为保留历史与当前新帧。
3. mask 同时满足 causal 和 `query_position - key_position < sliding_window`。
4. attention 完成后，状态中只留下供下一批使用的最新 71 帧 K/V。
5. 各层顺序更新自己的状态，最终 RMSNorm 只作用于新帧。

整段 `decodeFrames` 的 pre-transformer 也使用同一 `sliding_window` 语义；长度不超过窗口时沿用无显式 mask 的 causal 路径，超过窗口时使用等价 mask。这样长序列基准与增量路径一致。

### 因果卷积

对长度为 `L` 的新激活：

1. 冷流使用零历史；后续流读取该卷积自己的历史。
2. 将历史与当前 `L` 个新激活拼接，并按 dilation 规则补右尾零。
3. 卷积只输出与当前新激活对应的 `L` 个位置。
4. 将“旧历史 + 新激活”的最后 `history_samples` 项保存为下一批历史。

SnakeBeta、LayerNorm、pointwise conv 和 residual 均逐位置计算，直接处理新批次，不需额外时间状态。

### 转置卷积

设当前输入有 `L` 个位置、stride 为 `S`、右 overlap 为 `R = kernel_size - S`：

1. 对当前输入执行不带 bias 的 transposed convolution，得到 `L*S + R` 个原始输出位置。
2. 非冷流把上一批保存的 `R` 个 overlap 加到当前原始输出的前 `R` 个位置。
3. 提交前 `L*S` 个位置，并保存原始输出的最后 `R` 个位置作为下一批 overlap。
4. 在 overlap-add 后对提交结果加一次 bias。

冷流首批同样提交 `L*S` 个位置并保存尾部。dmlx 当前这些层的 `left_pad` 为 0，因此无需额外左裁剪。最终 PCM 每帧严格对应 1920 个采样。

### 尾帧

`flush` 对不足 25 帧的剩余帧调用同一增量入口。已有状态的流直接增量解码；尚未产生首批的短流以冷状态增量解码。所有已输入帧只解码一次，flush 不引入额外上下文帧。

## 异步所有权

后台 worker 的 job 改为携带：

- 新帧的 owned copy；
- 对应流的增量状态指针；
- model 和 allocator；
- 完成后的 PCM 或错误结果。

移除 job 的历史窗口和 `skip_samples`。首帧仍在主线程同步执行，后续满 25 帧的任务在共享 worker 上执行。

同一流在上一批完成前不会启动下一批。启动下一批、尾帧 flush 和流销毁都必须先完成或回收在途任务。worker 返回前对输出求值，确保写入新状态的 MLX 依赖已完成，再把状态交还主线程。

线程启动失败时，同步 fallback 也调用同一增量入口，不能退回窗口重算而产生另一套数值路径。解码错误向现有 turn 错误路径传播；部分更新的状态随该流销毁，不继续接受后续帧。

共享 worker 的全局单任务协议保持现有范围，本次不扩展多并发请求调度。

长时间真实服务测试发现，后台 MLX Code2Wav 与原生 Metal Thinker/Talker 并发会在长回合随机触发 `kIOGPUCommandBufferCallbackErrorOutOfMemory`；同步增量通过同样长回合。为优先保证服务稳定，默认在 Realtime worker 上同步执行增量解码，`DMLX_C2W_ASYNC=1` 仅用于显式性能诊断。MLX cache 从每批清理改为每轮清理，避免无意义的 allocator 清理放大资源压力。

## 错误处理与资源

- 新状态字段默认表示空流，空历史不分配无意义的零长度数组。
- 每个新 `Array` 立即登记 `errdefer`，成功替换状态时释放旧值。
- `SpeechStream.deinit` 释放帧列表与全部增量状态。
- `AsyncSpeechStream.deinit` 先回收在途 PCM，再释放状态。
- 错误后的流不可复用；新 turn 总是创建新状态，杜绝跨 turn K/V 或卷积历史污染。
- 首版记录每流状态大小，实测 Realtime 常驻内存，确认缓存收益不会被无界历史增长抵消。

## 测试与验收

### 数值一致性

使用真实 Qwen3-Omni Code2Wav checkpoint 在 Metal 上比较整段和增量 PCM：

- 分块 `[1, 25, 25, ..., tail]`，覆盖有尾帧和无尾帧。
- 逐帧、不规则分块，以及 1 帧短流。
- 总长度跨越 72 帧滑窗，并覆盖长于多个窗口的流。
- 连续两条流交错执行，验证状态不串联。

每条结果必须满足：

- PCM 长度严格等于 `frame_count * 1920`。
- 所有样本有限且位于 `[-1, 1]`。
- 冷状态单帧和整段长度的一次增量调用必须与对应整段结果 bitwise 一致。
- 多分块结果与整段结果逐样本比较，记录 bitwise 数量、最大绝对误差及 `rtol=2e-2, atol=2e-3` 参考容差之外的样本数。Metal BF16 卷积和 attention 会随输入形状改变舍入结果，因此多分块另与旧 25 帧左上下文流式路径做同输入对照：增量路径的最大误差和参考容差外样本数均不得超过旧路径。

### 单元测试

在现有 Zig 测试体系中加入：

- K/V 绝对 RoPE 位置和滑窗 mask 的边界测试。
- 因果卷积在不同 chunk 长度、dilation 下的整段等价测试。
- 转置卷积 overlap-add、bias 只加一次和首尾块测试。
- 首帧、稳态、短流 flush、异步回收和错误后的资源释放测试。

### 构建与端到端

必须通过：

```bash
zig fmt --check build.zig src/
MLX_C_PREFIX="$(brew --prefix mlx-c)" zig build test
MLX_C_PREFIX="$(brew --prefix mlx-c)" zig build -Doptimize=ReleaseFast
```

首版不新增 Metal kernel，因此无需 kernel 专项测试。若实施中新增 kernel，再执行仓库要求的 kernel 测试。

使用相同 checkpoint 和输入做 Realtime 交错 A/B，记录：

- 每个稳态批次的 Code2Wav 耗时；
- first-audio latency；
- 尾帧完整性与播放欠载；
- 每流状态及进程常驻内存。

只有真实 Metal 测量支持时，才报告性能提升比例。

## 明确范围

本次覆盖 Qwen3-Omni Code2Wav 的单流增量解码。其他模型没有同一 Code2Wav 拓扑，不抽象到通用 KV/cache 模块。跨请求状态池、固定 Ring、原地 Metal 内核和 graph capture 留待真实测量证明状态拷贝成为瓶颈后再考虑。
