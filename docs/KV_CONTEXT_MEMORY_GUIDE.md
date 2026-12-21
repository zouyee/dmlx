# KV Cache 量化与上下文内存选型指南

本文档汇总 `dmlx` 各主力模型在 Apple Silicon 统一内存上的 KV Cache 字节模型、实测常驻内存（RSS）曲线，以及不同上下文长度下的 `--kv-quant` 与硬件内存配置建议。

---

## 1. 默认策略与可选参数

`dmlx serve` 默认启用 `--kv-quant q8`（8-bit 量化 KV）与全局 MLX 缓冲池上限（`min(4 GiB, RAM / 8)`），在基本无损精度下显著降低长上下文内存占用并防止缓存膨胀。

| 参数 | 含义 | 适用场景 |
| --- | --- | --- |
| `--kv-quant q8`（**默认**） | 8-bit 仿射量化（`Q8_GS32` / `affine8_g64`），体积缩减 ~1.8–2×，精度与 BF16 基本无差异（`max_diff < 5e-3`） | 日常编码 Agent、16K–256K 上下文默认首选 |
| `--kv-quant q4_gs32` / `--kv-quant q4` | 4-bit 量化（`Q4_GS32` 缩减 3.2×，Muse Glimmer 走原生融合 FlashDecoding；标准模型走 4-bit 仿射） | 超长上下文（256K–1M）或 16–32 GB 内存机器 |
| `--kv-quant off` | 关闭 KV 量化（纯 BF16） | 严格数值对齐、极限短上下文基准 |

说明：
- **Qwen3.8**（16 层全注意力 × 1 KV head = `16 KB/tok`）与 **Qwen4**（10 层全注意力 × 2 KV heads = `20 KB/tok`）采用 GDN + 少量全注意力混合架构，BF16 KV 本身极轻，默认保持原生 Metal 单 CB BF16 路径（Qwen4 可通过 `DMLX_QWEN4_KV_BITS=8` 显式切换 MLX Q8）。
- **Inkling2** 与 **Muse Glimmer 1.5** 在默认 `q8` 下均走**单 CommandBuffer 原生 Metal 融合注意力与提交核**（Inkling2：`ink2_rel_tree_sdpa_affine8_g64` + `ink2_commit_kv_affine8_g64`；Muse Glimmer：[metal_kv_cache.h](file:///Users/zouyee/work/code/dmlx/src/metal_infer/metal_kv_cache.h) `DMLX_KV_Q8_GS32` / `DMLX_KV_Q4_GS32` + `dmlx_kv_ensure_capacity` 按需倍增至 1M）。

---

## 2. 各模型单 Token KV 占用与 128K / 1M 理论开销

> 公式：`KV bytes/tok = num_full_attn_layers × num_kv_heads × head_dim × 2 (K+V) × bytes_per_elem`（滑窗层与 GDN 线性层为固定常数状态，不随上下文线性增长）。

| 模型架构 | 权重体积（4-bit） | 全注意力层 × KV Heads × Head Dim | BF16 KV / tok | Q8 KV / tok | Q4_GS32 KV / tok | 128K 上下文 KV 增量 | 1M 上下文 KV 增量 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen3.8-27b-4bit` | ~15.5 GB（稠密全常驻） | 16 × 1 × 256 | `16.0 KB` | — | — | `2.0 GB` (BF16) | `16.0 GB` (BF16) |
| `qwen4-35b-a3b-4bit` | ~30 GB 磁盘 / ~9.5 GB 常驻（PLE/MoE `pread`） | 10 × 2 × 256 | `20.0 KB` | `10.6 KB` (`DMLX_QWEN4_KV_BITS=8`) | — | `2.6 GB` (BF16) | `20.0 GB` (BF16) |
| `inkling-2-mini-4bit` | ~17.5 GB（全常驻） | 全局 visits × 8 × 128 | ~`128 KB` | ~`68 KB` (`affine8_g64`, **默认**) | — | ~`8.5 GB` (Q8) | ~`68 GB` (Q8) |
| `muse-glimmer-1.5-30b-4bit` | ~17 GB（30B 稠密 4-bit） | 13 × 2 × 128（39 层滑窗常数） | `13.3 KB` | `7.5 KB` (`Q8_GS32`, **默认**) | `4.16 KB` (`Q4_GS32`) | `0.94 GB` (Q8) / `0.52 GB` (Q4) | `7.5 GB` (Q8) / `4.16 GB` (Q4) |

---

## 3. 实测 RSS 曲线（Apple M4 Pro · 48 GB，macOS 26.6）

全部数据在 48 GB M4 Pro 单进程串行实测，启用 `--speculative-mtp 7` 与 `4096 MiB` MLX cache 上限，Needle 召回均验证通过：

| 模型 | 空闲 RSS | ~1K tok | ~4K tok | ~8K tok | ~16K tok | ~32K tok | ~64K tok |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen4-35b-a3b-4bit` | `9.53 GB` | `8.49 GB` (1,064 tok) | `8.73 GB` (4,130 tok) | `9.22 GB` (8,232 tok) | `10.03 GB` (16,422 tok) | `11.70 GB` (32,802 tok) | —（QSA >32K 走分块稀疏 gather） |
| `qwen3.8-27b-4bit` | `13.51–19.17 GB` | `13.10 GB` (1,094 tok) | `13.48 GB` (4,160 tok) | `14.24 GB` (8,262 tok) | `14.34 GB` (16,452 tok) | `16.45 GB` (32,832 tok) | `19.49 GB` (65,606 tok) |
| `inkling-2-mini-4bit` (`q8`, 48 GB 上限 `266,240`) | `18.55 GB` | `17.84 GB` (1,202 tok) | `17.84 GB` (4,706 tok) | `17.84 GB` (9,394 tok) | `17.85 GB` (18,754 tok) | `17.87 GB` (37,474 tok) | `17.88 GB` (74,930 tok) |

> 注：进程 RSS 在部分短上下文点位略低于空闲值属于 macOS 统一内存工作集压缩/页回收的正常现象；长上下文下的稳定增量与第 2 节理论值吻合。

---

## 4. 典型上下文长度与硬件统一内存推荐矩阵

按 **模型常驻权重 + 目标上下文 KV + 4 GiB MLX 缓存 + 4 GiB 前缀快照 + 4–6 GiB 系统预留** 计算：

| 目标上下文 | `qwen4-35b-a3b-4bit` | `qwen3.8-27b-4bit` | `inkling-2-mini-4bit` | `muse-glimmer-1.5-30b-4bit` |
| --- | --- | --- | --- | --- |
| **16K – 32K**（日常 Coding Agent） | **24 GB+**（默认） | **32 GB+**（默认） | **32 GB+**（默认 `q8`） | **32 GB+**（默认 `q8`） |
| **64K – 128K**（中大型代码库） | **24–32 GB**（默认） | **32–48 GB**（默认） | **48 GB+**（默认 `q8`，实测 75K 稳态 `17.9 GB`） | **32–48 GB**（默认 `q8`） |
| **256K**（超长文档 / 多轮全仓） | **32–48 GB** | **48 GB+** | **48 GB**（`q8` 上限 `266K`） / **64 GB+** | **48 GB**（`q8` 或 `q4_gs32`） |
| **512K – 1M**（极限上下文） | **48–64 GB**（建议 `DMLX_QWEN4_KV_BITS=8`） | **48–64 GB** | **96–128 GB**（`q8`） | **48 GB**（`--kv-quant q4_gs32`，1M KV 仅 `4.16 GB`） |

---

## 5. 防 OOM 运行建议

1. **单机仅运行一个大模型 `dmlx serve` 实例**，避免多进程权重叠加触发 macOS 大量 swap。
2. 保留默认的 `--system-mem-guard 0.92` 与默认 `4096 MiB` MLX 缓冲上限（可通过 `--mlx-cache-limit-mb` 调低至 `2048` 进一步收紧峰值）。
3. 内存紧张时（如 32 GB 机器跑长上下文），优先使用 `--kv-quant q4_gs32`（Muse Glimmer）或 `--kv-quant q4`（标准模型），并按需调低 `--prefix-cache-mb 1024`。
