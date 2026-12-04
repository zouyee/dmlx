# ANE 常驻 FFN 拆分微基准实施计划

Spec：`docs/superpowers/specs/2026-12-05-ane-resident-ffn-split-design.md`（用户已批准常驻内存门槛与方案一容差）。

基础：`tests/test_ane_dynamic_ffn.m`（提交 `43647d0` 至 `04c227b`）。私有 API 检查、动态 INT8 权重与 3.3% RMS 已通过。不使用 `src/metal_infer/ane_ffn.m`，它是 CoreML 静态模型路径。

每个任务先跑一次，失败即停，不扫描额外参数。所有运行串行，开始前确认没有 `serve --model` 进程。

## 任务 1：常驻内存门槛（spec 第 1–3 条）

- 在 probe 中新增 `--resident N`：compile 一次、load 一次，按 64 组权重循环评估 N 次，不跑 CPU reference。
- 每 100 次评估记录一次 aned RSS（绝对 KiB），结束前 unload 并退出。
- 脚本记录进程启动前基线，进程退出后 1/5/10 s 的 aned RSS。
- 运行 `N=2000`。verdict：增长 ≤16 MiB、无单调增长、退出 10 s 后 ≤ 基线 +2 MiB。

## 任务 2：进程循环（spec 第 4 条）

- 脚本连续 20 次启动 `--resident 64`，每次之间等 10 s，记录每次启动前的 aned 基线。
- verdict：20 次后基线总增长 ≤16 MiB。

任务 1 或 2 失败：ANE 路线 NO_GO，停止。

## 任务 3：ANE 纯评估时间

- 让 MIL 生成接受 `--rows {1024,2048}` 与 `--channels {8704,10752,13056}`（share 0.5/0.625/0.75，512 对齐）。
- 每种组合预热 5 次后计时 50 次评估，取中位数，记录 RMS（抽样 1 层，≤10%）。

## 任务 4：GPU 对照与拆分估算

- 用现有 bench 计时 dmlx GPU-only FFN（gate/up/SwiGLU/down，K=5120，N=17408）在 M=1024/2048 的中位数，以及只算 `17408 - channels` 个 channel 的 GPU 部分。
- 拆分估算 = max(ANE(channels), GPU(剩余 channels)) + join 估计（GPU 一次 M×5120 fp32 相加）。
- 同时测一次 prefill 中 FFN 的时间占比（2k prompt，`DMLX_PREFILL_TRACE` 或现有 profile），用于换算 prefill 加速上限。

GO 条件：最佳 share 下拆分估算 ≤ GPU-only 的 0.6×，M=1024 和 M=2048 都满足。否则 NO_GO，不写重叠代码。

## 任务 5（仅当任务 4 为 GO）：真实重叠

- 用 MTLSharedEvent 在同一时间窗内运行 ANE 部分与 GPU 部分，实测墙钟时间与 RMS。
- 实测仍须满足 0.6× 门槛，才写 serving 接入 spec。

## 产物

`artifacts/ane_resident_ffn_split_<date>/`：每个任务的原始日志和 verdict.json；结论追加到 spec 末尾。
