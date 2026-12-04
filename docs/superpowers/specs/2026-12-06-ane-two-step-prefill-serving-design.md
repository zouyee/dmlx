# Qwen3.8 ANE 两步 prefill 接入设计

状态：草案（用户已批准方向；正确性按方案一，与 Splash 同等容差）

## 背景

微基准已全部 GO（`2026-12-05-ane-resident-ffn-split-design.md`，`2026-12-06-ane-two-step-ffn-design.md`）：常驻程序内存稳定；ANE 16896 channel、1024 行 34–36 ms；与 GPU mixer 并发竞争可忽略；融合重量化 4.69 ms/层。估算每层（2048 行）约 86 ms，GPU-only 约 245 ms，2k TTFT 约 5.7 s（未计交接与其他开销）。

## 范围

- 只用于 Qwen3.8 稠密 FFN、MLX affine 4-bit（gs=64）、`hidden=5120`、`intermediate=17408`、64 层。其他形状直接不启用。
- 只用于 prefill 中 ≥1024 行的 2048 行 chunk；更短的 chunk 与 decode/verify 不变。
- 默认关闭，`DMLX_ANE_SPLIT=1` 打开（与现有 `DMLX_ANE_FFN` 等开关一致）。旧 CoreML 路径 `DMLX_ANE_FFN` 不动、不复用。

## 组件

### 1. `src/metal_infer/ane_split.{h,m}` 与 Zig 绑定

一个进程一个引擎，持有：

- ANE 程序：由 `gen_dynamic_ffn_mil.py` 的同一套 MIL 生成逻辑（移植到 ObjC），function 覆盖 512–1024 行、每 128 行一个（5 个）；编译结果存 `$DARWIN_USER_CACHE_DIR/dmlx-ane/<hash>`。
- IOSurface：激活 `x` 两段 int8 `[2560, rows]` 与 `tx`；权重两套（gate/up 各 2 段 `[16896, 2560]`、down 7 段 `[5120, ≤2560]`、三组 fp16 scale）；输出 `y` `[5121, rows]` fp16。每个半块各一份 `x/tx/y`。
- Metal：自己的命令队列；`requant` 与 `pack` 两个 compute pipeline，输出直接写进用 `newBufferWithBytesNoCopy` 包装的 surface 内存。`requant` 复用 `ane_requant.zig` 的 kernel 源码，改为按段输出。MLX 权重用页对齐下取整加偏移的方式包装（与 `dflash2_native.m` 相同）。
- 同步：GPU `pack` 完成后用 MTLSharedEvent 信号，ANE 请求等待该值后执行并再信号；CPU 只在 join 前等待 ANE 的信号。

API（全部返回错误码，不抛异常）：

- `ane_split_create(layers[64] q4 views) -> engine | null`：检查私有 API 签名、编译/加载、分配 surface、启动验证（见安全）。
- `ane_split_prepare(layer, set)`：异步重量化该层权重到 `set`。
- `ane_split_submit(half, set, x_bf16_ptr, rows)`：打包激活并提交 ANE 评估，立即返回。
- `ane_split_wait(half) -> y_ptr, hscale_ptr, tx_ptr`：等待完成，2 s 超时。

### 2. `qwen38.zig` 的两步 prefill

打开时，prompt 按 2048 行切成 chunk，按顺序走完全部 64 层（与 `forwardChunkedPrefill` 一样逐 chunk 推进 cache，DFlash2 的 hidden tap 按 chunk 拼接）。≥1024 行的 chunk 拆成 A、B 两半（各 512–1024 行），按层交替；不足 1024 行的 chunk 走现有 GPU 路径。半块行数不是 128 的倍数时补零到下一个 function 的大小，补的行不参与 join。分块 prefill 的 attention 与整段 prefill 不逐位一致，打开 ANE 时按方案一接受；关闭时路径完全不变。

每层交替顺序：

1. 等 `prepare(l, set[l])` 完成；`mixer(A, l)` → `normed2_A`，eval；`submit(A, set[l])`。
2. 同时在 MLX 上：`mixer(B, l)` 与 `FFN_GPU(A, l)`（剩余 512 channel）；eval `normed2_B`；`submit(B, set[l])`；`prepare(l+1, set[l+1])`。
3. `wait(A)`；`join(A)`：`y × hscale × tx` 转置后加 GPU 部分与残差，得到 A 的下一层输入。
4. `mixer(A, l+1)` 与 `FFN_GPU(B, l)` 同时进行；`wait(B)`；`join(B)`。

GDN 状态与 attention KV 按 A 再 B 的顺序在同一个 cache 上推进，与分块 prefill 相同。ANE 输出零拷贝包装为 MLX 数组（`mlx_array_new_data_managed`），join 在 MLX 中完成。

第一版按上述顺序在 CPU 上同步（每半块每层一次 eval），先求正确，再看是否需要减少同步。

## 安全

照搬 Splash 的做法：

- 启动时检查私有类与 selector 的类型编码，不符即不启用。
- 启动验证：第 0 层真实权重、随机输入，对比 GPU FFN，相对 RMS ≤10% 且全部有限值，否则不启用。
- 每次 ANE 评估 2 s 超时；任一失败或输出非有限值：本次 prefill 整个用 GPU 重算，进程内停用 ANE。
- ANE 与 IOSurface 内存计入 RSS 预算。

## 验收

1. 引擎测试：真实 layer 0 权重、1024 行、真实分布的激活，拆分 FFN 与 GPU FFN 相对 RMS ≤10%。这一项同时验证 join 公式 `y × hscale × tx`，必须最先通过。
2. `.auto/checks.sh` 在 `DMLX_ANE_SPLIT` 未设置时照常通过（默认路径不变，greedy 逐字一致）。
3. 打开时：2k/8k TTFT 用 `scripts/ab_ctx2k.sh` 做 ABBA；输出不退化（短答案与 smoke 问题正确）；peak RSS ≤34 GB。
4. 门槛：2k TTFT ≤ 0.6 × GPU-only。目标是追平或超过 Splash 的 7.3 s / 27.1 s。

## 不做

一步拆分（512–1023 行）、激活旋转（若第 1 项 RMS 不过再加）、decode/verify 路径、消除每层 CPU 同步。

## 风险

- 真实激活有离群值，无旋转的逐 token int8 量化可能超出 10% 容差。对策：按 Splash 增加激活与 gate/up 权重的 Hadamard 旋转（重量化 kernel 已支持按列旋转）。
- 每层 4 次 CPU 同步打断 MLX 流水线，可能吃掉部分收益。
- 私有 API 在系统更新后变化；签名检查失败即停用。

## 进展

### 第 1 步：引擎（2026-12-06）

`src/metal_infer/ane_split.{h,m,zig}`：私有 API 签名检查、MIL 与旋转常量写入临时目录并按 SHA-256 命名、编译/加载一次；重量化与激活打包在自己的 Metal 队列上直接写进 IOSurface；权重重量化完成后用 MTLSharedEvent 通知打包，打包完成后用另一个 shared event 让 ANE 开始，CPU 只在 `wait` 时等待。

验收（`zig build run-test-ane-split -- MODEL_DIR ffn_16896_1024.mil`，`artifacts/ane_split_engine_20261206/gate.log`）：真实 layer 0 权重、1024 个真实 token 的 embedding 经 ln2 归一化作为输入，GPU 算 channel [0,512)、ANE 算其余，与完整 GPU FFN 比较：

- 相对 RMS **0.68%**，无非有限值，GO。join 公式 `y × hscale × tx` 得到确认；不需要激活旋转。
- 创建 2.9 s（含编译）；串行的 prepare + submit + wait 约 46 ms（重量化约 4.7 ms + 打包 + ANE 约 36 ms）。

### 第 2 步：接入 prefill（2026-12-06，提交 `1e7bc60`）

`DMLX_ANE_SPLIT=1` 时，`forwardTokensCoreCont` 在 capture `.all`（DFlash2 路径）、无 vision、无可恢复 snapshot 时走 `forwardAneSplitPrefill`：2048 行 chunk，≥1024 行的 chunk 两半按层交替（B 的 mixer 与 A 的 ANE 并行，A 下一层的 mixer 与 B 的 ANE 并行），短尾 chunk 走 GPU。启动自检 rel RMS 0.0066。失败时本次 prefill 改走 GPU，并在进程内停用。

ABBA（`scripts/ab_ctx2k.sh`，每个样本重启 server，A = GPU-only，B = `DMLX_ANE_SPLIT=1`；`artifacts/ane_split_serving_20261206/`）：

| 场景 | A TTFT | B TTFT | 比值 | A decode | B decode |
|---|---:|---:|---:|---:|---:|
| ctx2k greedy（4+4） | 16780 ms | **8175 ms** | 0.49× | 49.97 | 49.67 |
| ctx8k sampled（2+2） | 68384 ms | **32912 ms** | 0.48× | 36.79 | 33.66 |

- 2k/8k TTFT 都满足 ≤0.6× 门槛；Splash 为 7339 / 27121 ms，仍慢 11% / 21%。
- ANE 关闭时 `.auto/checks.sh` 通过（peak RSS 16.84 GB），默认路径不变。
- 8k sampled decode −8.5%：每轮耗时相同（verify 90.4 vs 91.5 ms），差在接受率 39.3% → 34.9%。prefill 数值变化使采样文本不同；只有一个 prompt、一个 seed，尚不能区分是文本差异还是 drafter 条件变差。ctx2k greedy 的 decode 不变。

### 接受率与分段计时（2026-12-06）

`scripts/ane_split_acceptance.py`：4 个约 8k token 的不同源码 prompt，每个 greedy 1 次 + sampled 2 个 seed，A（GPU）与 B（ANE）各一个 server（`artifacts/ane_split_serving_20261206/acceptance/`）。

- 12 个请求的总接受率 A 0.4218，B 0.4243，没有系统性下降。逐请求有升有降（greedy：0.438/0.499/0.429/0.395 对 0.401/0.532/0.488/0.395）。上一轮 8k sampled −8.5% 是单个文本的差异。
- 同一 prompt 的 sampled 请求命中 prefix snapshot。A 臂这些请求的 accept 阶段每轮 50–70 ms、draft 约 20 ms，decode 只有 17–26 tok/s；B 臂没有这个现象。这是 GPU 路径在 snapshot 命中后 sampled 的一个独立问题，与 ANE 无关，另行排查。

`DMLX_ANE_SPLIT_PROF=1`，2k prompt（2178 token）：

- 2048 行 chunk 共 6557 ms，即每层约 102 ms（估算 86 ms）。其中等待 ANE 只有 85 ms，ANE 输出拷贝 28 ms，建图约 70 ms；几乎全部时间是 GPU 一侧执行。
- GPU-only 每层（2170 行）约 250 ms（`DMLX_LAYER_PROF`：GDN 12049 ms/48，attention 3972 ms/16）。
- 总 TTFT 8966 ms = chunk 6557 + 130 行 GPU 尾块 + 约 1.3 s 层外开销（lm_head、DFlash2 ring 等，两条路径相同）。

结论：ANE 已被 GPU 一侧完全掩盖，CPU 同步与拷贝不是主要开销。剩余差距在 GPU 一侧每层比估算多约 16 ms（权重重量化与 MLX 争 GPU、激活 contiguous 与 join 的额外算子、每半块一次 eval 造成的流水线空泡），以及尾块与层外开销。

### 融合 join 与开销拆分（2026-12-06）

join 改为一个 MLX 自定义 kernel，零拷贝读 ANE 输出 surface，一次完成 `gpu + y × hscale × tx` 与转置（`aneSplitJoinOut`）。安全性：A(l) 的 join 在 `submitA(l+1)` 的 eval 中执行完，之后 ANE 才写 y[A]；B 同理。自检 rel RMS 0.0063，输出与之前一致。

2k prompt，2048 行 chunk 的计时：

| 版本 | chunk 合计 | 每层 |
|---|---:|---:|
| 拷贝 + 5 个 MLX 算子 | 6557 ms | 102 ms |
| 融合 join | 6581 ms | 103 ms |
| 融合 join，诊断：跳过下一层权重重量化（数值错误，只用于拆分开销） | 5879 ms | 92 ms |

- 融合 join 对总时间没有可测的影响（差异在噪声内），保留是因为它去掉了每半块 10 MB 的 CPU 拷贝。
- 权重重量化在与 MLX 并发时每层约 11 ms，是单独计时（4.7 ms）的两倍多，是剩余开销中最大的一项。
- 去掉重量化后每层仍有 92 ms，比 mixer + 512 channel FFN（约 75 ms）多约 17 ms，这部分是每半块一次 eval 的同步空泡与打包。

### 方案 A：流内事件交接（2026-12-06）

- `src/metal_infer/mlx_gpu_stream.cpp` 只用 MLX 导出的 C++ 接口（`metal::get_command_encoder`、`CommandEncoder::get_command_buffer/end_encoding/commit`），取得 MLX GPU 流当前的 command buffer。`mlx::core::Event` 与 `EventImpl` 没有导出，不能用。
- 打包与权重重量化直接编进 MLX 的 command buffer；MLX 的 buffer 是 untracked，所以引擎在自己的 pass 前后各加一对 signal/wait 作为顺序屏障。打包后 signal，ANE 请求等这个值；join 前在流里 wait ANE 完成。CPU 每个 chunk 只在结束时等一次。ANE 请求同时在队列中最多 96 个；超过 2 s 未完成即强制 signal 并标记失败，本次 prefill 改走 GPU。
- 重量化 kernel 改为按函数常量特化 gate/up 的块数，并在每个 512 列块外选输出段指针：单独计时 11.0 → 7.4 ms。down（带旋转）用编译期块数时输出错误（与通用版逐字节比较 98% 不同，原因未查明），保留运行期块数。
- 验证：gate 工具 rel RMS 0.675%；启动自检 0.0063；ANE 关闭时 `.auto/checks.sh` 通过；单元测试与之前相同（740 通过，3 个既有失败）。

2k prompt，2048 行 chunk：6557 ms → **6447 ms**（单次）。CPU 侧 mixer 建图 3045 ms，是 MLX `wait_for_capacity` 在 GPU 跟不上时的反压，说明 chunk 是 GPU 受限：每层约 100 ms 的 GPU 时间本身就在 GPU 上，之前估计的约 17 ms 同步空泡并不存在。下一步需要逐 kernel 的 GPU 时间来定位这 100 ms。

### 按 Splash 改写权重暂存（2026-12-06）

- 诊断（事件版本上）：跳过 join 只快 62 ms/chunk（约 1 ms/层），不是瓶颈，没有改写；跳过下一层权重重量化快 824 ms/chunk（约 12.9 ms/层）。
- 改为 Splash 的做法（`AneFfn.cpp:598-695`，`ane_ffn.metal:146-207`）：每行 int8 scale 启动时算一次（64 层共约 5 MB）；每层的 `stage` kernel 按 8 行 × 512 列分块，一个 simdgroup 一行一块，每 lane 16 个值，旋转在 lane 内 4 级加 shuffle 5 级完成，没有 barrier，也不再做整行归约。
- 单独计时 7.4 → **4.40 ms**；gate rel RMS 0.678%（scale 先存成 fp16 再取倒数，与之前差 0.003 个百分点）；启动多约 80 ms。
- 2k prompt 的 2048 行 chunk：6447 → **6156 ms**，TTFT 8.63 s。
- 修复：引擎销毁时 ANE 在途计数信号量低于初始值，libdispatch 在释放时 trap，导致 server 退出崩溃；现在等全部在途评估后恢复计数。

ABBA（提交 `a56f462`，`artifacts/ane_split_serving_20261206/ab_2k_v2`、`ab_8k_v2`）：

| 场景 | A（GPU）TTFT | B（ANE）TTFT | 比值 | Splash | A decode | B decode |
|---|---:|---:|---:|---:|---:|---:|
| ctx2k greedy（4+4） | 16669 ms | **7593 ms** | 0.46× | 7339 ms | 50.73 | 50.72 |
| ctx8k sampled（2+2） | 66190 ms | **28946 ms** | 0.44× | 27121 ms | 38.14 | 35.27 |

2k 距 Splash 3.5%，8k 距 6.7%。8k sampled 的 decode 差异与前次一样来自单个采样文本的接受率（多 prompt 对比见上文）。

### 逐项拆分与 ANE 全量接管（2026-12-06）

诊断开关逐项去掉一个部分（数值错误，只用于拆分；`artifacts/ane_split_serving_20261206/diag_v3/`），2048 行 chunk：

| 去掉的部分 | chunk | 相对完整版本 | 每层 |
|---|---:|---:|---:|
| 无（完整） | 5961–6056 ms | — | — |
| 3% GPU FFN（512 channel） | 5596 ms | −380 ms | 5.9 ms |
| 下一层权重暂存 | 5599 ms | −376 ms | 5.9 ms |
| 激活 contiguous | 6051 ms | 噪声内 | — |
| 打包 kernel | 6150 ms | 噪声内 | — |
| ANE 全部（暂存、打包、交接、join） | 5567 ms | −400 ms | 6.2 ms |
| ANE 全部 + GPU FFN（只剩 mixer） | 5055 ms | −910 ms | — |

mixer 在两步循环中每层约 79 ms（Splash 日志 71.3 ms）。512 channel 的 GPU FFN 每层 5.9 ms：小形状的 3 个 qmm 加 silu/mul 的固定开销高，远超按 channel 比例估算的 1.5 ms。

改为 ANE 计算全部 17408 channel，去掉 GPU 部分：17408×1024 ANE 评估中位数 36.6 ms（16896 时 36.0 ms），gate rel RMS 0.689%，启动自检 0.0063。chunk 5961 → **5817 ms**，2k TTFT 8.25 s（单次）。收益只有约 140 ms：ANE 每层两半约 73 ms，已与 GPU 一侧（mixer 79 ms + 暂存约 4.5 ms）相当，两边交替成为瓶颈。

ABBA（提交 `9e4189c`，`ab_2k_v3`）：ctx2k greedy，A（GPU）TTFT 中位数 16744 ms，B（ANE）**7275 ms**（0.43×），Splash 7339 ms。decode A 49.82，B 51.95。

### 多 function 与均分 chunk（2026-12-06，提交 `858cf22`）

- ANE 程序含 7 个 function（512–1280 行，每 128 行一个），共用按 1280 行布置的 surface；每个半块用能装下它的最小 function。ANE 的 procedure ID 按函数名字典序编号，不按程序中的顺序，改为用 `kANEFModelProcedureNameToIDMapKey` 按名字取 ID。
- chunk 均分：k = ⌈N/2560⌉，每个 chunk N/k 行，不再有只用 GPU 的尾块。2178 → 1 个 chunk，8576 → 4 × 2144。
- gate 工具 512/700/900/1024/1100/1280 行的 rel RMS 均为 0.685–0.690%。

ABBA（`ab_2k_v4`、`ab_8k_v4`）：

| 场景 | A（GPU）TTFT | B（ANE）TTFT | Splash | B 对 Splash |
|---|---:|---:|---:|---:|
| ctx2k greedy（4+4，B 6600–6767 ms） | 16790 ms | **6686 ms** | 7339 ms | −8.9% |
| ctx8k sampled（2+2） | 68243 ms | **27070 ms** | 27121 ms | −0.2% |

单次剖析：2k 的 2178 行 chunk 6685 ms，prefill 6853 ms；8k 的 4 个 2144 行 chunk 6367 / 6417 / 6734 / 7023 ms，prefill 27177 ms。

### 8k 剩余差距：attention（2026-12-06，暂停）

- 诊断（跳过 16 个 attention 层的 mixer，`artifacts/ane_split_serving_20261206/diag_8k/`）：8k 四个 chunk 从 6116/6347/6746/6999 ms 变为 5676/5778/5713/5716 ms，随上下文的增长全部来自 attention。
- `tests/bench_sdpa_d256.cpp`（MLX 0.32.4，H=24、HKV=4、D=256、bf16、causal）：查询 1072 行时，上下文 1072/4288/8576 分别为 5.5/19.8/40.0 ms，约 4.7 ms 每 1000 个 key；`force_fused` 不更快。0.32.4 在 D=256、查询长度大于 8 时默认走不融合路径。按此估算 8k prefill 中 attention 共约 2.9 s，1072×8576 一次约为理论 bf16 算力的 55%。
- 未做的下一步：只在 ANE 路径上启用的 D=256 flash 式 prefill attention kernel，目标 1.5–1.8×，预计 8k 再省 1.0–1.3 s。
