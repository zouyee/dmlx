# Qwen3.8 native verify staged-weight QMM 重验证与单算子实验设计

日期：2026-12-03  
状态：已审阅并执行；第一阶段 NO_GO，未进入 native 移植

## 背景与目标

当前基线为提交 `b22fdd9`。Qwen3.8-27B-4bit + DFlash2 的四项核心场景 decode 几何均值两次测量为 44.50 和 44.76 tok/s；short greedy 为 46.98–47.07 tok/s，仍低于 Splash 的 49.71 tok/s。下一轮停止重复几何参数扫描，也不修改 ANE，而是对 verify 的内存访问结构做一次有明确停止条件的实验。

本实验的目标不是预设 staged-weight QMM 一定成功，而是用低成本微基准重新确认它是否值得进入 native verify。只有微基准同时通过带宽和逐位一致性门槛，才移植 `mlp_down`；否则保留现状并结束该路线。

## 必须保留的历史结论

`docs/superpowers/specs/2026-11-25-mtp-verify-qmm-streaming-design.md` 已记录同一 generic tiled sg8 的负面结果：`buildSg8TiledSource` 通过 threadgroup memory 和每行 128B 连续读取 staging 权重，但冷循环只有 139–164 GB/s，低于 plain sg8 的 172–185 GB/s，因此当时已停止推广。

本轮不是把该历史失败当作新发现，也不以 native 路径可能不同为理由跳过门槛。重验证仅用于确认当前代码和当前测量环境下结论是否仍成立；若结果没有实质逆转，不重复投入 native 移植。

## 基线与证据

- 端到端基线：`artifacts/autoresearch_qwen38_20261203/final_run.json`，Core GMean 44.50 tok/s，short greedy 46.98 tok/s，峰值 RSS 17.30 GB；另一轮 Core GMean 为 44.76 tok/s，short greedy 为 47.07 tok/s。
- 结构热点：`artifacts/autoresearch_qwen38_20261203/short_profile_server.log` 中 `gdn_qmm=31.41`、`mlp_sw=42.23`、`mlp_dn=25.93`、`norm=17.36` ms。该 profile 每段强制同步，`SUM=142.78 ms` 不代表正常 verify 总时长，只用于相对比较。
- generic 实验实现：`src/models/verify_qmm.zig` 的 `buildSg8TiledSource`，默认关闭，由 `DMLX_VERIFY_QMM_SG8_TILED=1` 开启。
- native 目标：64 层共用的 `mlp_down`，形状固定为 `K=17408, N=5120`；当前实现位于 `src/metal_infer/qwen38_verify_kernels.h`，由 `src/metal_infer/qwen38_verify.m` 的 `encode_qmm` 调度。

## 方案概述

采用两阶段 go/no-go：

1. 在 generic 微基准中重测现有 tiled sg8，补充逐位一致性证明，不修改生产路由。
2. 仅在第一阶段全部通过后，为 native `mlp_down` 增加一个默认关闭的 staged-weight kernel；其余 projection、模型权重布局和默认路径保持不变。

native 实验通过独立开关 `DMLX_Q38_VERIFY_MLP_DOWN_TILED=1` 启用。未设置开关、形状不匹配、pipeline 创建失败或输入不受支持时，均使用现有 `q38_qmm_sg8_ct2_k17408`，不允许部分初始化后误入实验 kernel。

## 第一阶段：generic 微基准重验证

### 测量入口与口径

现有两个 harness 用途不同，不能混用结论：

- `zig build run-bench-verify-sg8 -Doptimize=ReleaseFast`：覆盖 M=4、6、8，输出 stock/routed 时间和相对最大误差；同权重重复调用属于热循环，只作诊断，不能作为冷带宽通过证据。
- `DMLX_QMM_CYCLE=24 zig build run-bench-verify-dense -Doptimize=ReleaseFast`：M=8，轮换 24 份不同的量化权重以削弱 L2 残留，用作冷循环带宽门槛。

分别在未设置和设置 `DMLX_VERIFY_QMM_SG8_TILED=1` 时运行，保存完整原始输出。使用同一二进制的 plain/tiled 顺序交叉复测，避免把机器漂移当成提升；当前仓库没有现成的该微基准 ABBA 脚本，不声称已有脚本自动化。

现有 `rel diff` 不能证明逐位一致。第一阶段只允许修改 `src/bench_verify_sg8.zig`，在同一进程内分别取得 plain sg8 与 tiled sg8 输出，增加两者的精确比较及不匹配计数，同时保留 stock MLX 的相对误差诊断；不得借此修改生产 kernel 或放宽比较口径。

### 第一阶段通过条件

以下条件必须同时成立：

- 冷循环 M=8 下，`gdn_qkv`、`mlp_gate`、`mlp_up` 三个大 shape 的 tiled routed 带宽各自均不低于 200 GB/s；不是只看三者平均值，也不使用热循环数值替代。
- 每个受测 shape 和 M=4、6、8 的 tiled 输出与对应 plain sg8 输出逐位一致，不匹配元素数为 0。
- 交叉复测结论一致，不能由单次离峰值决定通过。

任一条件失败即停止本路线：不进入 native 移植，不扩展其他 shape，记录原始结果并保留默认关闭状态。

## 第二阶段：仅限 native mlp_down

### 组件与数据流

- 在 `qwen38_verify_kernels.h` 增加独立的 K=17408 staged-weight kernel。打包权重通过 128B 连续读取进入 threadgroup memory，再按固定顺序消费；scales/biases 的访问不在本实验中另行重构。
- 保持 FP32 累加和明确、固定的归约顺序。generic 微基准必须与 generic plain sg8 逐位一致；native 与当前 MMA 的数值差异则由 native oracle 和端到端 greedy 逐字检查单独验收，不能把两种基线混为一谈。
- 在 `qwen38_verify.m` 创建独立 pipeline，并只在实验开关开启且 `K=17408, N=5120` 时选择它。dispatch 仍编码进现有的单个 `MTLCommandBuffer`，不增加提交、等待或强制同步。
- 直接读取现有 resident Q4 权重，不复制、不离线重打包，不增加第二份完整权重，也不改变 wired-memory 预算。

### 失败处理与回退

实验 kernel 的 Metal 编译或 pipeline 创建失败时，记录错误并禁用实验路由，回退到现有 `q38_qmm_sg8_ct2_k17408`；不得因此让未开启实验的默认路径初始化失败。实验运行中出现数值不一致、greedy 文本变化、崩溃、内存越界或性能回退，立即关闭实验开关；若代码不能同时满足正确性和性能门槛，则完整移除本实验的 native 改动，而不是保留新的默认分支。

## 验证与性能门槛

第二阶段必须依次完成：

1. `zig build -Doptimize=ReleaseFast` 通过。
2. 使用 `DMLX_QWEN38_NATIVE_ORACLE=1` 比较 native 与 MLX：所有验证行 argmax 一致；`max_dlogits`、`max_dhidden` 不劣于同场景未开启实验的 native 基线。原始日志必须保存。
3. `./.auto/measure.sh` 跑四项核心场景，随后 `./.auto/checks.sh` 通过；short greedy 和 ctx2k greedy 必须与既有 golden 逐字一致，输出不得退化，峰值 RSS 不超过 34 GB。
4. Metal 改动还需通过 `bash scripts/run_kernel_tests.sh` 和 `bash scripts/run_mla_attention_test.sh`。
5. 最终按项目要求运行 `make test`。若仅复现已知测试隔离问题，必须单独重跑相关测试并如实报告，不得声称完整套件全绿。
6. 与 `b22fdd9` 的同机测量相比，Core GMean 必须超过 44.76 tok/s，且 short greedy 不低于 47.07 tok/s；同时不能出现其他核心场景的正确性或内存回退。

只有以上条件全部通过，才考虑是否扩展到其他 projection。扩展不属于本 spec 的实施范围，需要重新评审；未达到门槛则完整回退 native 实验。

## 范围与非目标

允许修改：

- 第一阶段：`src/bench_verify_sg8.zig`。
- 第二阶段：`src/metal_infer/qwen38_verify_kernels.h`、`src/metal_infer/qwen38_verify.m`。
- 新的原始测量产物，放在 `artifacts/qwen38_native_staged_qmm_20261203/`。

明确不做：

- 不继续扫描 CT、NSG、WK、BN、tree children 等几何参数。
- 不修改 GDN fusion、DFlash2 词表分档、accept/commit 或 SDPA。
- 不修改 ANE；ANE 仍默认关闭，继续由 `DMLX_ANE_FFN=1` 显式 opt-in，留待后续 TTFT 战线。
- 不复制或重打包模型权重，不引入额外 resident 权重副本。
- 不触碰 main 工作区，不在本实验中合并到 main。

若第一阶段失败，方案 B（GDN qkv/z/a/b group fusion）只能作为后续独立设计重新评估，不在本实验中顺带实施。

## 实验结果（2026-12-03）

第一阶段已完成并判定 **NO_GO**，未进入 native `mlp_down` 移植。benchmark-only 逐位比较由提交 `99948da` 保留，生产 QMM 路由和 native verify 源码均未修改。

- `run-bench-verify-sg8` 覆盖全部 shape 和 M=4/6/8，plain 与 tiled 输出的 bf16 位模式不匹配数均为 **0**。
- 24 份轮换权重的冷循环 B1/B2 中，`gdn_qkv` 为 **151/152 GB/s**，`mlp_gate` 为 **149/150 GB/s**，`mlp_up` 为 **147/146 GB/s**。六项均低于 200 GB/s 门槛，因此即使逐位一致也不允许进入第二阶段。
- 原始 ABBA 日志、`sg8_bitwise.log` 和 `gate_verdict.txt` 保存在 `artifacts/qwen38_native_staged_qmm_20261203/`；机器判定为 `verdict=NO_GO`。
- 条件任务 4–7 均未执行，不声称 native oracle、端到端性能或 Metal 回归已经验证。staged-weight QMM 路线关闭，不重复重测同一数据流。
