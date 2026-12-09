<div align="center">

# `qwen4_fast`

### 为你的机器原生编译的 Qwen4-35B-A3B。

一行命令即可为你的 NVIDIA 显卡或 Mac 安装原生引擎，兼顾速度与精度，并自动配置好 OpenCode。

[![Release](https://img.shields.io/github/v/release/chenwainuo/qwen4_fast?label=release&color=0ea5e9)](https://github.com/chenwainuo/qwen4_fast/releases/latest)
[![License](https://img.shields.io/badge/license-Apache%202.0-22c55e)](../../LICENSE)
[![Platforms](https://img.shields.io/badge/platforms-Linux%20%C2%B7%20Windows%20%C2%B7%20macOS-64748b)](#快速开始)
[![Live Benchmarks](https://img.shields.io/badge/benchmarks-qwen4--fast.vercel.app-0ea5e9)](https://qwen4-fast.vercel.app/#benchmarks)
[![Hugging Face Weights](https://img.shields.io/badge/weights-Hugging%20Face-f59e0b)](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast)

[快速开始](#快速开始) · [实测速度](#实测速度) · [精度与-kld](#精度与-kld) · [编程工具](#编程工具) · [硬件指南](#硬件指南) · [文档](#文档) · [English](../../README.md)

</div>

---

## 快速开始

**Linux 与 macOS（Apple Silicon Metal 3.1）：**
```bash
curl -fsSL https://raw.githubusercontent.com/chenwainuo/qwen4_fast/main/install.sh | bash
```

**Windows（PowerShell）：**
```powershell
irm https://raw.githubusercontent.com/chenwainuo/qwen4_fast/main/deploy.ps1 | iex
```

**无需 PyTorch，无需安装 CUDA Toolkit：** 自动识别显卡或 Mac 统一内存，拉取预编译原生二进制（Linux `12 MiB` / macOS `0.13 MiB` / Windows 自带 CUDA DLL 压缩包），通过 **`hf_xet` 分片直连**带全局实时 ETA 进度条将 Apache-2.0 权重下载至 **全局共享缓存 `~/.qwen4_fast/models`**（绝不重复下载），并直接启动 **OpenCode** 或内置本地网页聊天（`http://127.0.0.1:8080`）。

### 日常命令（`qwen4`）

| 命令 | 说明 |
|---|---|
| `qwen4` / `qwen4 opencode` | 秒级复用后台热引擎（`<1s`）并在项目中启动 OpenCode |
| `qwen4 chat` / `qwen4 --phone` | 打开本地浏览器聊天界面，或开启 Tailscale/局域网手机端（Bearer 令牌 + 二维码） |
| `qwen4 connect <tool>` / `qwen4 doctor` | 一键接入 Claude Code、Codex、Pi、Hermes、Cline（`--write` / `--check`）；环境自检 |
| `qwen4 update` / `qwen4 stop` | 更新脚本与预编译引擎；停止后台守护进程并释放显存 |

---

<p align="center">
  <img src="../../assets/qwen4_fast_a2a_strata.gif" alt="5 张消费级显卡同量化同机实测对比 Strata v0.2.29" width="100%" />
</p>

<p align="center">
  <img src="../../assets/qwen4_fast_gpu_bars.gif" alt="Qwen4-35B-A3B 消费级显卡解码速度对比 llama.cpp" width="100%" />
</p>

<p align="center">
  <img src="../../web/public/demos/chat_ui_artifact_split.png" alt="qwen4_fast 内置本地浏览器聊天界面" width="100%" />
</p>

---

## 实测速度

全部数据均在真实物理硬件上直接测得（单路确定性贪心 `temp=0`，**100% `0`-diff** 投机一致，统一使用 `chenwainuo/Qwen4-35B-A3B-qwen4_fast` 权重）。对比基线为同机编译运行的上游 `llama.cpp`（`aa16847` CUDA / `9ccc71b` Metal，`-fa 1`，≥16 GB 为 `-ngl 99`，12 GB 为最大可装入 `-ngl 30`）。

| 硬件 | 显存 / 内存 | 量化 | 原始 `T=1` | 平均输出 | 峰值 | 预填充 | 对比 `llama.cpp` | HE-164 `pass@1` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **RTX 5090** (`--fp4`) | 32 GB | `NVFP4` | 388 | **1,480** | 1,714 | 18,321 | **6.5×** | 90.2% |
| **RTX 5090** (`--fp6`) | 32 GB | `NVFP4+MXFP6` | 346 | **1,371** | 1,633 | 16,901 | **6.0×** | 90.9% |
| **RTX PRO 4500** (`--fp4` / `--fp6`) | 32 GB | `NVFP4` / `MXFP6` | 247 / 217 | **906** / **838** | 1,051 / 1,000 | 9,022 / 8,239 | **5.8×** / **5.4×** | 90.2% / 90.9% |
| **RTX 4090** | 24 GB | `IQ3_XXS` | 178 | **780** | 1,230 | 12,069 | **5.2×** | 90.2% |
| **RTX 5080** | 16 GB | `IQ3_XXS` | 156 | **653** | 826 | 7,403 | **4.0×** | 90.9% |
| **RTX 5070 Ti** | 16 GB | `IQ3_XXS` | 152 | **617** | 770 | 6,725 | **4.1×** | 92.1% |
| **RTX 4080** | 16 GB | `IQ3_XXS` | 151 | **615** | 780 | 6,974 | **5.5×\*** | 89.6% |
| **RTX 3090** | 24 GB | `IQ3_XXS` | 162 | **564** | 1,042 | 5,444 | **4.3×** | 90.9% |
| **RTX 5060 Ti** | 16 GB | `IQ3_XXS` | 106 | **402** | 490 | 3,543 | **4.2×** | 89.0% |
| **RTX 3080 Ti** | 12 GB | `IQ3_XXS` | 114 | **307** | 364 | 1,421 | **30.7×** | 91.5% |
| **RTX 5070** | 12 GB | `IQ3_XXS` | 65 | **221** | 274 | 1,219 | **7.0×** | 92.7% |
| **RTX 3060** | 12 GB | `IQ3_XXS` | 55 | **178** | 203 | 811 | **155×\*** | 91.5% |
| **Apple M2 Pro** *(Metal 3.1 W12/13)* | 16 GB 统一内存 | `IQ3_XXS` | **19.4** *(W13)* | **56.6** *(W12)* | **69.8** | **214.4** *(pp8192)* | **4.3×** *(6.8× Metal)* | 91.5% |

- **Apple Silicon Metal Wave 13 进展：** 裁剪草稿词表（`98K + 特殊 token 尾段`）将 `DFlash2` 草稿耗时压至 **`5.65 ms`**（GPU `5.42 ms`），`SamLookup` 后缀自动机 `T=64` 爆发验证将代码编辑接受率提升至 **`14.07×`**（`+47%`），`2×2` 预填充 `sgMMA` 达 **`214.4 tok/s`**（`pp8192`），原始 `NoSpec` 达 **`19.4 tok/s`** 且安全锁定 **`9.76 GiB`** 常驻内存上限（`10/10 0-Diff`），而原生 `llama.cpp` `-ngl 99` 在 16 GB Mac 上直接 OOM 崩溃。
- **完整 17 设备榜单**（含 `L40S`、`RTX A6000`、`RTX 4070 Ti SUPER`、`RTX 4070 Ti`、`RTX 2000 Ada`）、宿主机说明（`*`）及 `2K → 1M` 长上下文大海捞针数据见 **[`docs/BENCHMARKS.md`](../BENCHMARKS.md)** 与 **[交互式榜单](https://qwen4-fast.vercel.app/#benchmarks)**。

---

## 精度与 KLD

### 相对官方未压缩 BF16（`Qwen/Qwen4-35B-A3B`）的双轨精确 KL 散度

全量 `248,320` 词表 FP32 `KL(P_bf16 || P_quant)` 实测（**WikiText-2 raw** `4,088` 位置 & **Assistant Chat** `1,873` 仅助手输出位置）。原始 JSON：[`benchmarks/quality/kld_vs_bf16.json`](../../benchmarks/quality/kld_vs_bf16.json)。

| 量化方案 | WikiText-2 KLD | Chat KLD | Top-1 一致率 *(WT2 / Chat)* | Top-5 一致率 *(WT2 / Chat)* | 支持引擎 |
|---|---:|---:|---:|---:|---|
| **`Unsloth UD-Q4_K_M`** | **0.0612** | **0.0214** | 88.75% / **97.54%** | 99.58% / **99.95%** | `qwen4_fast_iq`（24–48 GB） |
| **`NVFP4+MXFP6` (`--fp6`)** | **0.0957** | **0.0319** | 86.30% / **96.32%** | 99.17% / **99.89%** | `qwen4_fast`（32 GB Blackwell，精确 BF16 `lm_head`） |
| **`GSQ-RCO-IQ3_XXS`** | **0.1835** | **0.0543** | 82.78% / **94.77%** | 98.02% / **99.84%** | `qwen4_fast_iq` / `qwen4_fast_metal`（12–48 GB & Mac） |

### 高难度推理、编程与工具调用实测（`1× RTX 5090`, `--fp6`）

通过本地服务 `tools/serve.py` 端到端实测。原始记录：[`benchmarks/quality/rtx5090_fp6_gpqa198_32k.json`](../../benchmarks/quality/rtx5090_fp6_gpqa198_32k.json) 与 [`benchmarks/quality/rtx5090_fp6_quality.json`](../../benchmarks/quality/rtx5090_fp6_quality.json)。

| 基准 | RTX 5090 `--fp6` | 吞吐速度 | 协议与对照说明 |
|---|---:|---:|---|
| **GPQA Diamond**（198 道研究生科学题） | **84.3%** *(167/198)* | 411 tok/s *(中位 533 · 峰值 908)* | Qwen4 官方采样（`temp=1.0, top_p=0.95, top_k=20`，`32K` 上限，`avg@1`，142 万 token）；未截断题 **91.6%**（163/178）；官方 BF16 `86.9%` 为 `64K avg@4` |
| **LiveCodeBench v6**（175 道 2025 新题） | **48.0%** *(84/175)* | 598 tok/s | `8K` 贪心上限 · Easy **43/43 (100%)** · Medium **31/52 (59.6%)** · Hard `10/80` |
| **BFCL v3 工具调用**（1,240 条提示） | **85.4%** *(1,059/1,240)* | 569 tok/s | Simple **91.8%** · Multiple **90.5%** · Parallel **85.5%** · Parallel-Multiple **81.5%** |

---

## 编程工具

**OpenCode** 为首选开箱即用体验（`qwen4 opencode` 自动初始化项目并合并 `opencode.json`）。本地守护进程原生兼容 **OpenAI `/v1/chat/completions`**、**Anthropic `/v1/messages`** 与 **OpenAI `/v1/responses`**，通过 `qwen4 connect <tool> [--write] [--check]` 无损接入：

- **OpenCode**（默认）· **Claude Code**（`/v1/messages`）· **Codex CLI**（`/v1/responses`）· **Pi** · **Hermes** · **Cline / Cursor**

---

## 硬件指南

统一权重仓库（Apache-2.0）：[`chenwainuo/Qwen4-35B-A3B-qwen4_fast`](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast)（`qwen4_fast_iq` 同时支持 `IQ4_XS` / `Q4_K` / `Q6_K` / `Q8_0` 自定义 GGUF）。

| 显存 / 内存档位 | 代表硬件 | 权重目录与引擎 | 磁盘占用 | 推荐 KV 与最大上下文 |
|---|---|---|---:|---|
| **32 GB+ Blackwell** | RTX 5090, RTX PRO 4500 | `nvfp4/`（`qwen4_fast`） | ~45 GB | `--fp6` / `--fp4` · `64K` BF16 / `512K` FP8 / **`1M`** INT4 |
| **24–48 GB NVIDIA** | RTX 3090, 4090, A6000, L40S | `iq3_xxs/`（`qwen4_fast_iq`） | ~27 GB | `64K` BF16 / `512K` INT8 / **`1M`** INT4 · 100% 专家常驻显存 |
| **16 GB NVIDIA** | RTX 5080, 5070 Ti, 4080, 4070 Ti S, 5060 Ti, 2000 Ada | `iq3_xxs/`（`qwen4_fast_iq`） | ~27 GB | `64K` INT8 / **`256K`** INT4 · 100% 专家常驻显存（`14.3 GiB`） |
| **12 GB NVIDIA** | RTX 3060, 3080 Ti, 4070 Ti, 5070 *（建议 32 GB 内存）* | `iq3_xxs/`（`qwen4_fast_iq`） | ~27 GB | `64K` INT8 / **`256K`** INT4 · 77% 热专家常驻显存（`11.6 GiB`） |
| **Apple Silicon 16 GB+** | M2 Pro 16 GB → M4 Ultra（Metal 3.1） | `iq3_xxs/`（`qwen4_fast_metal`） | ~27 GB | `16K` INT8（16 GB）/ `64K` INT8–BF16（24 GB+）· NVMe PLE + LRU |

---

## 文档

- **[完整性能与精度评测 (`docs/BENCHMARKS.md`)](../BENCHMARKS.md)**
- **[常见问题排查 (`docs/TROUBLESHOOTING.md`)](../TROUBLESHOOTING.md)**
- **[安全与隐私说明 (`docs/SAFETY.md`)](../SAFETY.md)**
- **[开发者与 Agent 指南 (`AGENTS.md`)](../../AGENTS.md)** · **[Apple Silicon Metal 架构规范 (`MAC_METAL_SPEC.md`)](../../MAC_METAL_SPEC.md)** · **[English README](../../README.md)**
