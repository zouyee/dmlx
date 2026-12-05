# Qwen3.8-27B 对比 Splash：现状、结论与后续工作

更新：2026-12-06，基于 `main` 的 `b43c9e3`。机器：M4 Pro 48 GB（Apple9 GPU），模型 `Qwen3.8-27B-4bit`（MLX affine 4-bit，gs=64）+ DFlash2 drafter。对照：Splash `150a5c52`（1.7.5 之后 5 个提交，模型与 kernel 无改动）。

本文是跟进入口。新模型适配的通用流程见 `docs/en/analysis/model-adaptation-playbook.md`。各项实验的设计、原始数字与结论写在下面列出的 spec 里，原始日志在 `artifacts/` 对应目录。

## 1. 现状

### 1.1 TTFT（prefill）

ABBA，每个样本重启 server（`scripts/ab_ctx2k.sh`）：

| 场景 | dmlx 默认（GPU） | dmlx `DMLX_ANE_SPLIT=1` | Splash 默认（ANE） | Splash `--disable-ane` |
|---|---:|---:|---:|---:|
| 2k（2178 token） | 16.79 s | **6.69 s** | 7.34 s | 16.45 s |
| 8k（8576 token） | 68.24 s | **27.07 s** | 27.12 s | 63.62 s |

- 打开 ANE：2k 比 Splash 快 8.9%（4 个样本 6600–6767 ms 全部更快），8k 持平（2 个样本）。
- 默认（ANE 关闭）仍比 Splash 默认慢 2.3–2.4 倍；两边都只用 GPU 时 dmlx 只慢 1.3% / 4.0%。差距来自 Splash 默认开启 ANE，不是 GPU 实现。
- 原始数据：`artifacts/ane_split_serving_20261206/ab_2k_v4`、`ab_8k_v4`。

### 1.2 Decode

core 脚本（`.auto/measure.sh`）最近结果：Core GMean 约 42–44.5，short sampled 约 39–40，ctx2k greedy 约 50（重启 server 测为 49.4–50.7），ctx8k sampled 约 38–39。除 short greedy 外均已领先 Splash 的同机重测值（short sampled 33.48、ctx2k 49.51、ctx8k 31.54）。

short greedy 仍落后，见第 4.2 节。

## 2. 已完成的工作（按提交）

| 提交 | 内容 |
|---|---|
| `f6fa770` | 首 token 在 prefill 采样后立即发出，不再等第一轮投机结束。short greedy TTFT 约 610 → 530 ms。decode 分数因计分口径变化下降，与 Splash 口径一致。 |
| `bfe6af1` | 修复 prefix snapshot 与在用缓存共享 buffer：MLX `copy` 不分配新内存，native kernel 原地写 GDN 状态时连带改写 snapshot，重复请求 greedy 输出错误。改为 `ownedCopy`，加回归测试。 |
| `4d8c95b` | DFlash2 drafter ring 在 prefill 内计算。ctx2k greedy decode +2.4%（ABBA 6+6，区间不重叠）。 |
| `65d0861` | ABBA 脚本端口被占时直接失败，退出时清理 server（之前一个残留 server 让一批 A/B 全部无效）。 |
| `e7acfa0` … `858cf22` | ANE 两步 prefill（`DMLX_ANE_SPLIT=1`，默认关闭），见第 3 节。 |
| `b43c9e3` | 8k 剩余差距定位到 attention，见第 4.1 节。 |

## 3. ANE 两步 prefill：设计与关键结论

详细记录：`docs/superpowers/specs/2026-12-06-ane-two-step-prefill-serving-design.md`（含每一步的 ABBA 与诊断表），以及更早的 `2026-12-05-ane-resident-ffn-split-design.md`、`2026-12-06-ane-two-step-ffn-design.md`。

### 3.1 结构

- prompt 均分成 chunk，每个最多 2560 行（`aneSplitChunkRows`，k = ⌈N/2560⌉），没有只用 GPU 的尾块。每个 chunk 分成两半，按层交替：ANE 算一半的 FFN，GPU 同时算另一半的 mixer（GDN / attention）。
- FFN 的全部 17408 channel 都在 ANE 上。GPU 只算 512 channel 时每层反而要 5.9 ms（小形状 qmm 固定开销），而 ANE 多算这 512 channel 几乎不增加时间。
- ANE 程序：一个 MIL 程序，7 个 function（512–1280 行，每 128 行一个），共用按 1280 行布置的 IOSurface。权重以 int8 surface 输入，两套轮换，提前一层准备。
- 引擎：`src/metal_infer/ane_split.{h,m,zig}`，MIL 由 `scripts/gen_dynamic_ffn_mil.py` 生成，嵌入文件 `src/metal_infer/ane_split_ffn.mil`。接入点：`src/models/qwen38.zig` 的 `forwardAneSplitPrefill` / `aneSplitChunk`。
- 交接：`src/metal_infer/mlx_gpu_stream.cpp` 只用 MLX 导出的 C++ 接口取得 GPU 流当前的 command buffer；打包与权重暂存直接编进去，用 MTLSharedEvent 在流里 signal/wait，CPU 每个 chunk 只等一次。

### 3.2 正确性与安全

- 按用户批准的方案一验收：ANE 路径不要求与 GPU 逐字一致，单层 FFN 相对 RMS ≤10%。实测各 function 0.685–0.690%，启动自检约 0.0063。
- ANE 关闭时默认路径不变，`.auto/checks.sh` greedy 逐字一致。
- 多 prompt 接受率对比（`scripts/ane_split_acceptance.py`，4 个 8k prompt × 3 请求）：总接受率 GPU 0.4218 / ANE 0.4243，没有系统性下降。
- 启动检查私有 API 签名；任一 ANE 评估失败或超过 2 s 会强制 signal 让 GPU 继续，本次 prefill 改用 GPU 重算，进程内停用 ANE。

### 3.3 过程中推翻过的判断（避免重复）

- 12-03 的"动态 ANE 输出全零、残余内存约 96%"：全零是 probe 的 layout/stride 错误；"96%"是每次 load/unload 约 704 KiB 中未回收的比例。常驻程序下内存稳定（2000 次评估 −0.05 MiB）。
- "每层约 17 ms 是 CPU 同步空泡"：改为流内事件后几乎没有提速，chunk 是 GPU 受限，那部分时间都在 GPU 上。
- "join 的跨步写很慢"：实测跳过 join 每层只省约 1 ms。
- `mlx::core::Event` / `EventImpl` 在安装版 libmlx 中没有导出，不能直接使用；`metal::get_command_encoder` 与 `CommandEncoder::commit` 是导出的。
- ANE 的 procedure ID 按函数名字典序编号，不按 MIL 中的顺序；必须用 `kANEFModelProcedureNameToIDMapKey` 按名字查。
- 重量化 kernel 的 down（带旋转）用编译期块数时输出错误，原因未查明，保留运行期块数。

## 4. 未完成的工作

### 4.1 8k prefill：attention

- 证据：跳过 16 个 attention 层的 mixer 后，8k 四个 chunk 从 6116/6347/6746/6999 ms 变为 5676/5778/5713/5716 ms，随上下文增长的部分全部来自 attention（`artifacts/ane_split_serving_20261206/diag_8k/`）。
- MLX 0.32.4 在 D=256、查询长度大于 8 时默认走不融合路径；`force_fused` 也不更快。查询 1072 行时上下文 1072/4288/8576 分别 5.5/19.8/40.0 ms（`tests/bench_sdpa_d256.cpp`），约为理论 bf16 算力的 55%。8k prefill 中 attention 合计约 2.9 s。
- 建议：写一个 D=256 的 flash 式 prefill attention kernel（Q 分块、K/V 分块循环、在线 softmax、fp32 累加，只在对角线附近的块处理 causal 掩码），**只在 `DMLX_ANE_SPLIT` 打开时启用**，以免改变 GPU-only 路径的逐字一致性。目标 1.5–1.8×，预计 8k 再省 1.0–1.3 s（约 26 s，比 Splash 快约 4%）。
- 验收：单元测试与 MLX 输出比对容差；ANE 路径 2k/8k ABBA；ANE 关闭时 `checks.sh` 不变。
- 参考：Splash 用 split-K 加固定顺序归约、int8 KV（`runtime/metal/kernels/shared/paged_attention.metal`、`common/paged_attention_tile.h`）。int8 KV 会改变数值，不建议先做。

### 4.2 Short greedy decode

- 现状：core 脚本下 dmlx 44.4–44.7 tok/s，Splash 47.66（同机重测；原目标表的 49.71 是更早的测量），落后约 6–7%。每个样本重启 server、取冷启动后第一个请求时 dmlx 只有约 41；同一 server 连续请求升到 43–45，原因未查明。Splash 没有用冷启动方式测过。
- 已排除（NO_GO，不要重复）：verify rows 事后最优 oracle 上限 46.25；verify QMM 几何扫描、fused QKV、BN16、Table16、按接受率校准的 tree。见 `docs/superpowers/specs/2026-12-03-*`、`2026-12-04-*`。
- 下一步：
  1. 用同一脚本、同样的冷启动方式对 Splash 与 dmlx 做 ABBA，确认真实差距。
  2. 查冷启动第一个请求偏慢的原因（控制器状态、kernel 冷编译或其他）。
  3. 对照 Splash 的 decode 做法：每轮一个 command（draft、tree 选择、verify、accept 都在 GPU 上，target 部分在 draft 运行时编码）、GDN tape（verify 不存逐行快照，下一步先折叠已接受路径）、GPU 上的接受判定。位置：`runtime/model/Runtime.cpp:4280-4339`、`runtime/metal/kernels/decode/gdn.metal`、`decode/sampling.metal`。

### 4.3 让 ANE 默认打开

当前默认配置的 TTFT 仍比 Splash 慢 2.3–2.4 倍。默认打开前需要：

1. 输出质量：参照 Splash 的 `dev/benchmarks/logit_compare.py`，在一组 prompt 上比较 ANE 与 GPU-only 的下一个 token KL 与 top-1（Splash 的数量级：平均 KL 约 1e-3，top-1 不变）。
2. 熔断：实测拆分是否比 GPU-only 快，否则暂停（Splash：`AneFfn.cpp` 的 breaker / `ane_ffn::Pause`）。
3. 用户开关：例如 `--disable-ane`。

### 4.4 其他已知问题

- GPU-only 路径在 prefix snapshot 命中后，sampled 请求每轮 accept 阶段 50–70 ms，decode 只有 17–26 tok/s（ANE 路径没有这个现象）。见 spec 中"接受率与分段计时"一节。
- 2k/8k TTFT 中有约 1.3 s 不在层循环内（lm_head、DFlash2 上下文投影等），两条路径相同，未细分。
- ANE 两步 prefill 只支持 Qwen3.8 的形状（hidden 5120、intermediate 17408、64 层、MLX affine 4-bit gs=64）。MoE 模型（如 Qwen4-35B-A3B）不适用，Splash 同样不支持。
- 依赖私有 AppleNeuralEngine API 与 MLX C++ 内部接口，升级 macOS 或 MLX 后要重新跑 gate 工具与 ABBA。

## 5. 测量与复现

`.auto/` 目录放的是当前在做的模型的测量脚本，`main` 上现在是 Qwen4 的版本。Qwen3.8 用的那套在提交 `b43c9e3` 里，用 `git checkout b43c9e3 -- .auto` 取回再使用，下面的命令都指这一套。

- 正确性：`./.auto/checks.sh`（greedy 逐字一致、RSS ≤34 GB）；`zig build test`（基线 740 通过，3 个既有失败：fuseGateUp、compiled fused SwiGLU、verify_qmm sg16）。
- ANE 引擎 gate：`ANE_ROWS=<512..1280> zig build run-test-ane-split -Doptimize=ReleaseFast -- ~/models/Qwen3.8-27B-4bit src/metal_infer/ane_split_ffn.mil`，期望 `ANE_SPLIT_GO`、rel RMS 约 0.69%。
- 分段计时：`DMLX_ANE_SPLIT=1 DMLX_ANE_SPLIT_PROF=1 DMLX_PREFILL_TRACE=1`。
- ABBA：`scripts/ab_ctx2k.sh BIN_A BIN_B ROUNDS OUT_DIR CASE_ID`；ANE 臂用包装脚本设置 `DMLX_ANE_SPLIT=1`。
- 注意事项：
  - 同一时刻只能有一个 server。kill 时用 `pkill -f "[s]erve --model"`；`dmlx [s]erve` 匹配不到 `/tmp/dmlx_B serve`。
  - 测 decode 时不要重复同一个 prompt：同一 server 上的重复请求会命中 prefix snapshot，TTFT 与 decode 都不可比。
  - core 脚本受热状态影响，同一构建两次可差约 7%；要判断 1–4% 的改动，用重启 server 的 ABBA 并取中位数。
