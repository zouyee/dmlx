# dmlx 新模型适配方案

更新：2026-12-06，基于 `main`。本文给出新模型从"能跑"到"性能对标"的完整流程，每个阶段都有要改的位置、验收门槛和参考模板。行号会随代码变化，以函数名为准。

相关文档：

- Qwen3.8 对标 Splash 的完整记录与未完成项：`docs/zh/analysis/qwen38-splash-gap-followup.md`
- DSV4、生成 API 与注册表：`docs/zh/analysis/03-models-and-inference.md`（§3.6）
- MTP 框架：`docs/analysis/mtp-framework-plan.md`；DSpark：`docs/analysis/dspark-integration-design.md`
- Qwen3.8 MTP 历史：`HANDOFF.md`

## 0. 先回答四个问题

开始写代码前，先根据模型的 `config.json` 和参考实现回答下面的问题。答案决定要走哪些阶段、以哪个现有模型为模板。

| 问题 | 选项 | 模板 |
|---|---|---|
| 层结构 | 标准 transformer（只有 attention + MLP） | `llama.zig` |
| | 混合结构（线性 attention / GDN / SSM + attention），需要自己管理循环状态 | `qwen38*.zig` |
| | MoE，expert 需要按需加载 | `deepseek_v4*.zig`、`inkling2*.zig` |
| 能否复用现有 loader | 是 Llama 变体（Mistral、Qwen2/3、Phi 已复用 `llamaLoader`） | 只需加注册项 |
| | 否 | 新写 `*_loader.zig` |
| 是否需要投机解码 | 不需要 | 跳过阶段 4 |
| | 需要 MTP / DFlash2 / DSpark | 阶段 4 |
| 是否需要 batched decode | 需要模型自己管理每个序列的状态 | `inkling2_adapter.zig`（目前唯一设置了 `.sequences` 的模型） |

另外要确认参考实现在哪里（mlx-lm、mlx-vlm、HF transformers），以及能不能用它导出逐层激活作为数值 oracle。没有参考实现，就无法做阶段 2 的数值验收。

## 1. 阶段 1：能加载、能出 token

### 1.1 注册架构

改 `src/model_registry.zig` 的三处：

1. `model_registry` 映射表：把 HF `architectures` 名映射到 loader。
2. `supported_architectures` 列表。
3. `getLoader` 里写死的告警字符串（现在已经漏了 Inkling2，改的时候顺手补上）。

`detectArchitecture`（`src/server/utils.zig`）从 `config.json` 读架构名，一般不用改。

### 1.2 Loader 与 `ModelVTable`

Loader 的签名是 `ModelLoader`，返回 `ModelVTable`（`src/generation.zig`）：

| 字段 | 是否必需 | 说明 |
|---|---|---|
| `forward(ctx, input, mask, caches)` | 必需 | 返回 logits |
| `deinit`、`config`、`ptr` | 必需 | `config` 是 `ModelConfig`：层数、KV 头数、head_dim、词表、hidden |
| `forwardWithHidden` | 可选 | EAGLE 需要 |
| `mtp: ?*const MtpOps` | 可选 | 投机解码，见阶段 4 |
| `vision: ?*const VisionOps` | 可选 | 图像输入 |
| `sequences: ?*const SequenceOps` | 可选 | 模型自己管理序列状态时的 batched decode |
| `embed` | 可选 | `/v1/embeddings`；不提供时 server 返回 501 |

两种 adapter 写法：

- 简单模型照 `LlamaVTableAdapter`：类型转换后直接转发，KV cache 由 engine 管理。
- 模型内部有状态（循环状态、快照、drafter）照 `Qwen38VTableAdapter`：adapter 带 mutex，cache 在模型内部，所以 `num_kv_heads` 设成 1。

### 1.3 权重加载

- 分片 checkpoint 用 `safetensors_reader.loadOrBuildIndex`（`qwen38Loader`）；单文件可以用 `llama_loader.loadFromSafetensorsPaths`。
- 量化参数：Llama 路径根据有没有 `.scales`/`.biases` 判断（bits 默认 4）；Qwen38 读顶层的 `quantization` 块，默认 `bits=4, group_size=64`。新模型要明确支持哪些格式。MLX affine 4-bit gs=64 是现在各条路径（包括 ANE、native verify）的基线。
- 没有 `lm_head.weight` 时和 embedding 共享（`llama_loader`）。
- 视觉部分按需加载（`ensureVit`）。

### 1.4 Chat template、tool call 与 thinking

| 环节 | 位置 | 注意 |
|---|---|---|
| Chat template | `src/tokenizer/chat_template.zig` 的 `ChatTemplateType` | 未知名字会静默退回 `.raw`，新格式要加 enum 分支和渲染代码 |
| Tool call 格式 | `src/tool_calling.zig` 的 `ModelFamily` / `detectFamily` | 按模型名子串匹配；`openai.zig` 里还有一处写死了 Qwen3.8 架构名 |
| `<think>` 拆分 | `src/server/streaming.zig` | 只在 `tool_family == .qwen` 时生效，其他 family 的 thinking 模型不会拆出 `reasoning_content` |
| `enable_thinking` | `src/server/openai.zig` 的 `chat_template_kwargs` | |
| 独立的输出模式 | Inkling 用 `inkling_output.zig` | |

### 1.5 阶段 1 验收

- `dmlx serve` 能启动，日志打印出识别到的架构。
- 一组固定事实题（例如首都、简单算术）的 greedy 输出正确，并且停在 stop token 上，没有泄漏控制 token。
- thinking 模型在流式输出中，`reasoning_content` 和 `content` 能正确分开。
- 同一 server 上连续发 3 次同样的请求，greedy 输出逐字相同。这一条可以抓到缓存或快照复用造成的状态污染（见 §7）。

## 2. 阶段 2：数值对齐

### 2.1 建 oracle

用参考实现对同一个 prompt 导出：每层的输入和输出 hidden、最后的 logits、greedy 输出的 token。现有例子：`src/test_qwen38_oracle_dump.zig`、`test_glm53_oracle_dump.zig`、`test_*_vision_oracle.zig`、`scripts/gen_*_golden.py`。

### 2.2 门槛

| 层级 | 门槛 |
|---|---|
| 单个算子或 kernel | 与 CPU 参考或参考实现比较，在 ulp 或相对误差容差内（参照 Splash：bf16 算子在 2 ulp 内，投影的相对误差 ≤1e-2，attention 的余弦 > 0.999） |
| 逐层 | 每层 hidden 的相对 RMS 不应随层数持续增大；出现突跳就定位到那一层 |
| 整个模型 | 下一个 token 的 top-1 与参考一致；短答案 greedy 逐字一致 |
| 投机解码 | greedy 输出与不用投机时逐字一致；sampled 用精确拒绝采样 |

dmlx 和参考实现的累加顺序不同，长文本的 greedy 不一定能做到逐字一致。拿不到逐字一致时，改用 KL 和 top-1（参照 Splash 的 `dev/benchmarks/logit_compare.py`，平均 KL 在 1e-3 量级、top-1 不变），并把这个容差写进 spec。

### 2.3 测试注册

模型文件里的测试必须同时满足两点才会运行：

1. 在 `src/tests.zig` 里 `pub const X_tests = @import(...)`。
2. 在同一文件的 `test {}` 块里写 `_ = X_tests;`。

server 子模块也一样：`src/server.zig` 的 `test {}` 块目前没有引用 `streaming`，所以 `src/server/streaming.zig` 里的测试（包括 `peerClosed`）一直没有运行；补上 `_ = streaming;` 后总数会多 2 个（已在分支上验证过，尚未提交）。加完测试后确认总数确实增加了。

## 3. 阶段 3：服务功能

按需实现，每一项都单独验收：

| 功能 | 实现位置 | 验收 |
|---|---|---|
| prefix 快照（重复 prompt 跳过 prefill） | 参照 `Qwen38ServingModel.storeSnapshot/restoreSnapshot` | 命中后 greedy 输出与未命中时逐字一致；状态必须用 `ownedCopy` 复制 |
| 分块 prefill | `forwardChunkedPrefill` | 与整段 prefill 的差异在容差内 |
| 视觉 | `VisionOps`，`src/vision/*` | 视觉 oracle |
| batched decode | `SequenceOps`，`adoptSerial` | 批量和串行输出一致 |
| embeddings | `embed` | L2 归一化后与参考一致 |

## 4. 阶段 4：投机解码

### 4.1 模型需要提供什么

| 能力 | 用途 | Qwen3.8 的实现 |
|---|---|---|
| 续接 k 个 token 的 verify forward | 所有投机方式 | `forwardVerifyImpl`、`forwardVerifyTree` |
| 按位置回滚循环状态 | 混合结构的 verify | GDN 逐位置状态 + `commit`/`rollback` |
| 指定层的 hidden tap | DFlash2 drafter 的条件输入 | `HiddenTap`，tap 层是 `dflash2_tap_layer_ids` |
| prefill 时返回 hidden | MTP / DFlash2 起步 | `MtpOps.prefill` |

`MtpOps` 必须提供 `enable`、`prefill`、`draft`、`verify`、`verifyLogits`。其他是可选的：`predraft`、`verifyHidden`、`commit`、`rollback`、`freeVerify`、`draftTree`、`draftTreeSampled` 等。engine 在 `tryMtpRequest` 里按 `model.mtp` 是否为空选路径；模型不支持时只打一条告警，然后退回普通 decode。

### 4.2 选哪种 drafter

- **MTP 头**：模型自带 MTP 权重，参照 `qwen38_mtp.zig`。
- **DFlash2**：需要外部 drafter 权重（`DMLX_QWEN38_DFLASH2_DIR`）。注意 `model_registry.zig` 里的词表子集切分写死了 Qwen 的词表大小，新模型不能直接复用。
- **DSpark**：目前只支持 Inkling2（`--dspark`）。

### 4.3 验收

- greedy 投机输出与非投机逐字一致（`.auto/checks.sh` 做的就是这件事）。
- 记录接受率、每轮 draft/verify 耗时、每轮输出的 token 数（`[Engine] MTP request ...` 日志行）。
- prefill 结束后第一轮投机的耗时不应明显高于后续轮次。如果高很多，先查 drafter 上下文是不是在第一轮才计算（Qwen3.8 已经改成在 prefill 内计算）。

## 5. 阶段 5：性能对标

### 5.1 测量方法

1. **同机、同 checkpoint、同 prompt、同协议**测对标引擎。不要直接用别人的公开数字，Qwen3.8 的原始目标表就和同机重测差了 4%。
2. **每个样本都重启 server，用 ABBA 顺序，取中位数**：`scripts/ab_ctx2k.sh BIN_A BIN_B ROUNDS OUT_DIR CASE_ID`。core 脚本受热状态影响，同一构建两次可以差约 7%，判断不了 1–4% 的改动。
3. **TTFT 和 decode 分开看。** decode 按 `(n−1)/(t_end − t_first)` 计算，首 token 发得早晚会让分数在 TTFT 和 decode 之间转移，端到端时间并没有变化。改动影响首 token 时，要用和对标引擎相同的口径。
4. **测量前确认**：只有一个 server 在跑，端口没被占，prompt 没有命中 prefix 快照。

### 5.2 先归因，再优化

1. 先拿到对标引擎的"关掉某个特性"版本。比如 Splash 的 `--disable-ane` 说明 TTFT 差距全部来自 ANE，不是 GPU kernel。
2. 读对标引擎的源码，确认它真实的结构，不要猜。几个例子：首 token 是否立即发出；drafter 上下文在哪里算；长 context 的 pipeline 是否预创建；ANE 的拆分方式。
3. 用诊断开关逐项去掉某个部分，测剩下的时间（会让输出出错，只用来拆分开销，测完撤回）。Qwen3.8 上这一步推翻过多次估算：join、CPU 同步都不是瓶颈，GPU 算 512 channel 的固定开销却很大。
4. 每项优化都要先定门槛（例如"微基准 ≤ GPU-only 的 0.6×"），达不到就记为 NO_GO 并写进 spec，避免以后重复。

### 5.3 ANE prefill 拆分是否适用

条件（与 Splash `AneFfn::unsupported` 一致）：

- 每层都是同形状的稠密 FFN。MoE 不适用：Splash 对 MoE 直接判为 "not all dense"；Qwen4-35B-A3B 就不适用。
- 权重格式是 MLX affine 4-bit gs=64（重量化 kernel 只支持这一种）。
- FFN 在 prefill 里占的时间要足够大。Qwen3.8 在 2k 时 FFN 约占 71%。

适用时，按 Qwen3.8 的做法改造：

1. 参数化引擎：`ane_split.{h,m}` 里的 hidden、intermediate、层数和 function 行数范围。
2. 用 `scripts/gen_dynamic_ffn_mil.py` 生成 MIL。现在写死了 `HIDDEN=5120` 和 `SEG=2560`，要改成参数。
3. 先跑引擎 gate：`zig build run-test-ane-split`，用真实权重，每个 function 的相对 RMS ≤10%。
4. 接入 prefill，默认关闭，然后做 ABBA。

## 6. 阶段 6：交付

- `.auto/checks.sh` 通过：greedy 逐字一致，RSS ≤34 GB。注意它的 golden 文件放在 `/tmp/dmlx_auto_golden_greedy.json`，不在仓库里；报错信息里的路径是错的。
- `zig build test` 没有新增失败（Qwen3.8 分支的基线是 3 个既有失败）。
- 改了 Metal kernel 要跑 `scripts/run_kernel_tests.sh`。
- 默认路径行为不变；新特性默认关闭，放在开关后面，直到通过质量验证（KL/top-1）。
- 每个实验都要有 spec（`docs/superpowers/specs/`），结果和 NO_GO 写回 spec，原始数据放在 `artifacts/<名字>_<日期>/`。

## 7. 已经踩过的坑

| 坑 | 后果 | 对策 |
|---|---|---|
| MLX `ops.copy` 不分配新内存，只是共用 buffer | 快照和在用缓存共用 buffer，native kernel 原地写时快照被一起改掉，重复请求的 greedy 出错 | 状态快照用 `ownedCopy`（`qwen38_gdn.zig`），并加原地修改的回归测试 |
| MLX 的 buffer 是 untracked | 自己编进 MLX command buffer 的 pass 和 MLX 的 kernel 之间没有自动顺序 | pass 前后各加一对 event signal/wait（`ane_split.m` 的 `barrier`）；command buffer 不持有资源，要自己保活 |
| `mlx::core::Event` 没有导出 | 不能直接用 MLX 的 event | 只用导出的 `metal::get_command_encoder`、`CommandEncoder::commit`（`mlx_gpu_stream.cpp`） |
| loader 按值返回模型 | config 指针、`WeightSource` 指向已经失效的栈帧 | 照 `llamaLoader` 和 `qwen38Loader` 在堆上重新指向 |
| 测试模块没有在 `test {}` 里引用 | 测试从未运行 | 加测试后确认总数增加 |
| Zig 0.16 | `std.process.args()` 没有了 | 独立程序用 `pub fn main(init: std.process.Init)`，参数用 `init.minimal.args.toSlice` |
| 未知 template 或 tool family | 静默退回，没有报错 | 适配时显式检查日志和流式输出 |
| ANE procedure ID 按函数名字典序编号 | 选错 function，RMS 明显变大 | 用 `kANEFModelProcedureNameToIDMapKey` 按名字查 |
| libdispatch 释放计数低于初始值的信号量会 trap | server 退出时崩溃 | 销毁前恢复计数 |
| 残留 server 占着端口 | 新 server 绑定失败但脚本没报错，一批 A/B 全部测成同一个进程 | `ab_ctx2k.sh` 会检查端口；kill 用 `pkill -f "[s]erve --model"` |
| 测试里重复用同一个 prompt | 命中 prefix 快照，TTFT 和 decode 都不可比 | 每个样本用不同的 prompt，或者关掉快照 |
| MLX 内部选择 kernel 的规则因版本而异 | 本地 `../mlx` 和安装版的规则不同 | 以安装版本的源码（`git show vX.Y.Z:`）为准 |

## 8. 新模型适配清单

- [ ] §0 四个问题都有答案，模板已选定，有参考实现和 oracle
- [ ] 注册三处、loader、adapter
- [ ] chat template、tool family、thinking 拆分
- [ ] 阶段 1 验收（包括同一 server 连续 3 次逐字一致）
- [ ] oracle 与逐层对齐；测试已注册并确认在运行
- [ ] 服务功能逐项验收（快照、分块、视觉、batched、embeddings）
- [ ] 投机解码：greedy 逐字一致，接受率和每轮耗时已记录
- [ ] 同机对标测量（ABBA，重启 server），归因写进 spec
- [ ] 判断 ANE 拆分是否适用；适用则过引擎 gate
- [ ] 交付检查：checks、单元测试、kernel 测试、默认路径不变、文档与原始数据齐全
