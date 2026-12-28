# KV Cache 两级架构与上下文内存选型指南

本文档汇总 `dmlx` 在 Apple Silicon 统一内存上的 2-tier Zero-MLX KV 架构、各主力模型真实配置的 KV 字节账本、Mode B NVMe 冷分层与 APFS L2 前缀缓存机制，以及不同上下文长度下的内存与参数建议。

---

## 1. 两级 KV 架构与默认参数

`dmlx serve` 默认启用 `--kv-quant q8`（单副本量化，不再维护 BF16 + Q8 双份影子库）：

- **Tier 1 — 密集 / 环形单副本（`src/metal_infer/metal_kv_cache.zig` `KvLayer`）**：
  - 覆盖短上下文与滑窗层；支持单副本 `BF16` / `Q8_GS32` / `Q4_GS32`。
  - 局部滑窗层（Gemma 4、Muse Glimmer、Inkling-2-Mini、DmlxGraphEngine）统一采用 `window + slack` 固定容量环形槽（`O(1)` 内存，不随总上下文增长）。
- **Tier 2 — 16-token 分页 Hadamard-Q8 与 NVMe 分层（`src/metal_infer/paged_kv_pool.zig` `PagedKvStore` + `src/metal_infer/nvme_kv_tier.zig`）**：
  - 覆盖 `Qwen4-35B-A3B`、`Qwen3.8-27B`、`Qwen3-Omni-30B-A3B` 的长上下文全注意力层。
  - 默认超过 `4,096` tokens（`DMLX_KV_PAGED_THRESHOLD` 可调；显式设置 `DMLX_KV_RAM_BUDGET_MB` 时阈值降为 `0`）时，自动将短上下文 BF16 slab 原地晋升至单副本 16 KiB 对齐 Hadamard-Q8 分页池并释放原 BF16 slab。
  - **Mode A（纯 UMA）**：热池按 64 块（1,024 tokens）增量扩容，无 2× 扩容峰值；空闲或临界内存压力下自动回收尾部物理块回 macOS。
  - **Mode B（NVMe 冷层）**：热池超过 85% 水位后自动启用 `F_NOCACHE` 异步写回与并发 `pread`（Qwen4/Qwen3.8 跨 GDN 层异步预取），使用 DC-Box / 2 级 Super-Box 稀疏检索 + 固定驻留 sink/local 块；启动时自动清扫已退出进程的残留 `/tmp/dmlx_kv_tier/kv_<pid>_*.kvbin`，并由 `SsdWriteGuard` 执行每日写量上限（`DMLX_SSD_DAILY_WRITE_GB`，默认 64 GiB）与磁盘剩余空间下限（`DMLX_SSD_MIN_FREE_GB`，默认 4 GiB）保护。
  - **L2 APFS 前缀缓存**：`PagedKvStore` 会话快照通过 APFS `clonefile()` O(1) 持久化至磁盘（`DMLX_PREFIX_L2_MAX_GB` 默认 8 GiB 上限；Qwen4/Qwen3.8 的 GDN 状态采用 `SQ8` 逐行 INT8 压缩，体积缩减 ~1.94× 且余弦相似度 >0.9999），并受 `--prefix-cache-mb 0` / `--prefix-cache-entries 0` / `DMLX_PREFIX_L2=0` 统一控制。

| 参数 | 含义 | 适用场景 |
| --- | --- | --- |
| `--kv-quant q8`（**默认**） | Tier 1 单副本 Q8（`Q8_GS32` / `affine8_g64`）+ Tier 2 单副本 Hadamard-Q8 分页（>4K 自动晋升） | 日常 Coding Agent、16K–256K 上下文默认首选 |
| `--kv-quant q4_gs32` / `--kv-quant q4` | Tier 1 4-bit 量化（Gemma 4 / Muse Glimmer / Generic 原生融合 FlashDecoding；Inkling-2-Mini 自动告警并钳位至 8-bit 仿射） | 超长上下文或 16–32 GB 紧凑内存 |
| `--kv-quant off` / `--kv-bits 16` | 关闭 KV 量化与分页晋升（纯 BF16） | 严格数值对照、短上下文基准 |

---

## 2. 各主力模型真实配置 KV 字节账本（256K 核算）

> 公式：`BF16 bytes/tok = full_layers × n_kv_heads × head_dim × 2 (K+V) × 2 B`（滑窗层与 GDN/DeltaNet 线性层为固定常数状态，不随总长度线性增长）。

| 模型 | 全注意力层 × KV Heads × Head Dim | BF16 / tok | 单副本 HQ8 / Q8 | 256K BF16 | 256K 单副本 Q8/HQ8 | 256K 单副本 Q4 (gs32) | 实际承载层 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen4-35b-a3b-4bit` | `10 × 2 × 256`（+30 层 GDN） | `20.0 KiB` | `10.1 KiB` (HQ8) | `5.00 GiB` | `2.52 GiB` | — | Tier 2 `PagedKvStore` + QSA Super-Box (`m_sup=256`) |
| `qwen3.8-27b-4bit` | `16 × 4 × 256`（+48 层 GDN） | `64.0 KiB` | `32.25 KiB` (HQ8) | `16.00 GiB` | `8.06 GiB` | — | Tier 2 `PagedKvStore` + DC-Box/Super-Box + L2 SQ8 |
| `qwen3-omni-30b-a3b-4bit` | `48 × 4 × 128`（48 层全注意力） | `96.0 KiB` | `48.75 KiB` (HQ8) | `24.00 GiB` | `12.19 GiB` | — | Tier 2 `PagedKvStore` + DC-Box/Super-Box + L2 |
| `inkling-2-mini-4bit` | `8 global visits × 8 × 128`（局部滑窗 O(1) 环） | `32.0 KiB` | `16.25 KiB` (`affine8`) | `8.00 GiB` | `4.06 GiB` | — | Tier 1 单副本 `affine8` + 1,536 槽 O(1) 滑窗环 |
| `gemma-4-31b-it-4bit` | `10 × 4 × 512`（50 层滑窗常数） | `40.0 KiB` | `20.1 KiB` (`Q8_GS32`) | `10.00 GiB` | `5.02 GiB` | `2.76 GiB` | Tier 1 `KvLayer`（BF16/Q8/Q4 + O(1) 滑窗环） |
| `muse-glimmer-1.5-30b-4bit` | `13 × 2 × 128`（39 层滑窗常数） | `13.0 KiB` | `6.6 KiB` (`Q8_GS32`) | `3.25 GiB` | `1.65 GiB` | `0.91 GiB` | Tier 1 `KvLayer`（BF16/Q8/Q4 + O(1) 滑窗环） |

---

## 3. 典型上下文长度与统一内存建议

| 目标上下文 | `qwen4-35b-a3b-4bit` | `qwen3.8-27b-4bit` | `inkling-2-mini-4bit` | `muse-glimmer-1.5-30b-4bit` | `gemma-4-31b-it-4bit` |
| --- | --- | --- | --- | --- | --- |
| **16K – 32K**（日常 Agent） | **24 GB+** | **32 GB+** | **32 GB+** | **32 GB+** | **32 GB+** |
| **64K – 128K**（中大型代码库） | **24–32 GB** | **32–48 GB** | **32–48 GB** | **32–48 GB** | **32–48 GB** |
| **200K – 256K**（超长文档 / 全仓） | **32–48 GB**（32 GB M6 实测 202K 双针通过，RSS 2.65 GiB） | **32 GB**（Mode B NVMe）/ **48 GB+**（纯 UMA） | **48 GB+** | **32–48 GB**（`q8` 或 `q4_gs32`） | **48 GB+**（或 32 GB `--kv-quant q4`） |

---

## 4. 7×24 防 OOM 与 SSD 治理建议

1. 单机仅运行一个大模型 `dmlx serve` 实例，保留默认 `--system-mem-guard 0.92`（临界压力且空闲时自动触发 L1 前缀缓存清理与 `PagedKvStore` 物理块回收）。
2. 如需纯冷测基准或禁用磁盘前缀缓存，传入 `--prefix-cache-mb 0` 或 `--prefix-cache-entries 0`（同时禁用 L1 与 L2 NVMe 持久化）。
3. 需调整 Mode B 热池预算或 SSD 保护阈值时，可使用 `DMLX_KV_RAM_BUDGET_MB`、`DMLX_SSD_DAILY_WRITE_GB`、`DMLX_SSD_MIN_FREE_GB` 与 `DMLX_PREFIX_L2_MAX_GB`。
