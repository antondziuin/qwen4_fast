<div align="center">

# `qwen4_fast`

> **Community Fork (`antondziuin/qwen4_fast`, branch `rtx5080-local`)** — Built on top of upstream [**`chenwainuo/qwen4_fast`**](https://github.com/chenwainuo/qwen4_fast) (`v0.3.0`, Apache-2.0 preserved). Adds 3-tier **ElasticKV (up to 1M context)**, **HybridPrefixCache**, 9 phases of bit-exact `sm_120`/CUDA engine optimizations (`100% 0-diff` parity), Windows RTX 5080 16 GB fixes, Unsloth Dynamic / [`Qwen4-35B-A3B-GDN-SAPO v1.1.1`](https://github.com/antondziuin/Qwen4-35B-A3B-GDN-SAPO) support, and one-command Hugging Face launchers (`run_v2.ps1`, `run_t16.ps1`, `tools/launch_hf.py`) with mandatory disk space checks — see **[`FORK_NOTES.md`](FORK_NOTES.md)**.

### Qwen4-35B-A3B, compiled for your machine.

One line installs a native build for your NVIDIA GPU or Mac, tuned to balance speed with quality.

[![Release](https://img.shields.io/github/v/release/chenwainuo/qwen4_fast?label=release&color=0ea5e9)](https://github.com/chenwainuo/qwen4_fast/releases/latest)
[![License](https://img.shields.io/badge/license-Apache%202.0-22c55e)](LICENSE)
[![Platforms](https://img.shields.io/badge/platforms-Linux%20%C2%B7%20Windows%20%C2%B7%20macOS-64748b)](#quickstart)
[![Live Benchmarks](https://img.shields.io/badge/benchmarks-qwen4--fast.vercel.app-0ea5e9)](https://qwen4-fast.vercel.app/#benchmarks)
[![Hugging Face Weights](https://img.shields.io/badge/weights-Hugging%20Face-f59e0b)](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast)

[Quickstart](#quickstart) · [Speed](#speed) · [Quality & KLD](#quality--kld) · [Coding Tools](#coding-tools) · [Other UIs](#use-with-strata-unsloth-studio--other-uis) · [Hardware](#hardware) · [Docs](#docs) · [中文](docs/lang/README.zh-CN.md)

</div>

---

## Quickstart

**Linux & macOS (Apple Silicon Metal 3.1):**
```bash
curl -fsSL https://raw.githubusercontent.com/chenwainuo/qwen4_fast/main/install.sh | bash
```

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/chenwainuo/qwen4_fast/main/deploy.ps1 | iex
```

**Zero PyTorch, zero CUDA Toolkit needed:** auto-detects your GPU or Mac unified memory, fetches **SHA-256 verified** prebuilt native binaries (`12 MiB` Linux fatbin, `0.13 MiB` macOS arm64 binary, or self-contained Windows zip with CUDA DLLs), downloads Apache-2.0 weights via **`hf_xet` direct chunked transfer** with a live aggregate ETA bar into a **shared `~/.qwen4_fast/models` cache** (never downloads twice), and launches **OpenCode** or the built-in browser UI (`http://127.0.0.1:8080`).

### Why `qwen4_fast`?

- **100% Bit-Exact `0`-Diff Speculation:** Native 5-layer `DFlash2` block-diffusion drafting + `SamLookup` Suffix Automaton burst editing (`14.07×` edit accept on Mac, up to `52.8×` on CUDA), plus mathematically exact speculative sampling (`temperature`, `top_p`, `top_k`, `seed`).
- **One Repo, Every Consumer Tier:** Blackwell `NVFP4+MXFP6` with bit-exact BF16 `lm_head` (`32 GB`), **4-bit `Unsloth UD-IQ4_XS`** default on `24–48 GB` cards (`100%` experts in 24 GB VRAM, `95.1%` HE-164 @ `560 tok/s` on RTX 3090), zero-spill calibrated `GSQ-RCO-IQ3_XXS` on `12–16 GB` GPUs, and Apple Silicon **Metal 3.1** with NVMe-streamed PLE + pre-warmed `1,536`-slot LRU (`16 GB+`).
- **Up to `1M` Context on a Single Card:** Native **QSA Top-2048 Sparse Attention** keeps `30/40` Gated DeltaNet layers fixed-state in FP32 and compresses the `10` KV layers (`BF16` / `FP8` / `INT8` / `INT4`) with 100% 50%-depth Needle-in-a-Haystack retrieval.
- **Built for Daily Local Coding:** `<1s` warm background daemon, localhost-only by default, persistent Bearer auth + Tailscale QR for mobile PWA, and non-destructive setup for OpenCode, Claude Code, Codex CLI, Pi, Hermes, and Cline.

### Day-2 CLI (`qwen4`)

| Command | Action |
|---|---|
| `qwen4` / `qwen4 opencode` | Boot or reuse warm local daemon (`<1s`) and launch OpenCode in your project |
| `qwen4 chat` / `qwen4 --phone` | Open built-in browser chat UI, or expose Tailscale/LAN PWA with Bearer token + QR |
| `qwen4 connect <tool>` / `qwen4 doctor` | Wire Claude Code, Codex, Pi, Hermes, or Cline (`--write` / `--check`); run health check |
| `qwen4 update` / `qwen4 stop` | Pull latest scripts & prebuilt engine binaries; stop background daemon to free VRAM |

---

<p align="center">
  <img src="assets/qwen4_fast_gpu_bars.gif" alt="Qwen4-35B-A3B Home GPU Decode Speed vs Stock llama.cpp" width="100%" />
</p>

<p align="center">
  <img src="assets/a2a_rtx3090_code_1x.gif" alt="qwen4_fast vs Strata v0.2.29 — 1.0x real-time side-by-side coding on 1x RTX 3090 (identical UD-IQ4_XS weights)" width="100%" />
</p>

<details>
<summary><b>More 1.0× real-time side-by-side comparisons (20K-token multi-file codebase debug &amp; HD MP4s)</b></summary>

- **Side-by-Side Python Code (`1× RTX 3090`, identical `UD-IQ4_XS`, `1.05 s` vs `1.81 s`):** [`assets/a2a_rtx3090_code_1x.mp4`](assets/a2a_rtx3090_code_1x.mp4) · [`assets/a2a_rtx3090_code_1x.gif`](assets/a2a_rtx3090_code_1x.gif)
- **Side-by-Side 20K Codebase Debugging (`1× RTX 3090`, identical `UD-IQ4_XS`, `20,467` cold prompt tok, `4.95 s` vs `5.81 s`):** [`assets/a2a_rtx3090_long16k_1x.mp4`](assets/a2a_rtx3090_long16k_1x.mp4) · [`assets/a2a_rtx3090_long16k_1x.gif`](assets/a2a_rtx3090_long16k_1x.gif)

</details>

---

## Speed

Directly measured on physical hardware (single-stream deterministic greedy `temp=0`, **100% `0`-diff** speculative parity vs `nospec`, identical `chenwainuo/Qwen4-35B-A3B-qwen4_fast` weights). Stock `llama.cpp` (`aa16847` CUDA / `9ccc71b` Metal) compiled and run on the exact same machine (`-fa 1`, `-ngl 99` on ≥16 GB, max fitting `-ngl 30` on 12 GB).

| Device | Memory | Quant | Raw `T=1` | Avg Out | Peak | Prefill | vs `llama.cpp` | HE-164 `pass@1` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **RTX 5090** (`--fp4`) | 32 GB | `NVFP4` | 388 | **1,480** | 1,714 | 18,321 | **6.5×** | 90.2% |
| **RTX 5090** (`--fp6`) | 32 GB | `NVFP4+MXFP6` | 346 | **1,371** | 1,633 | 16,901 | **6.0×** | 90.9% |
| **RTX PRO 4500** (`--fp4` / `--fp6`) | 32 GB | `NVFP4` / `MXFP6` | 247 / 217 | **906** / **838** | 1,051 / 1,000 | 9,022 / 8,239 | **5.8×** / **5.4×** | 90.2% / 90.9% |
| **RTX 4090** | 24 GB | `IQ3_XXS` | 178 | **780** | 1,230 | 12,069 | **5.2×** | 90.2% |
| **RTX 5080** | 16 GB | `IQ3_XXS` | 156 | **653** | 826 | 7,403 | **4.0×** | 90.9% |
| **RTX 5070 Ti** | 16 GB | `IQ3_XXS` | 152 | **617** | 770 | 6,725 | **4.1×** | 92.1% |
| **RTX 4080** | 16 GB | `IQ3_XXS` | 151 | **615** | 780 | 6,974 | **5.5×\*** | 89.6% |
| **RTX 3090** | 24 GB | `IQ3_XXS` | 162 | **564** | 1,042 | 5,444 | **4.3×** | 90.9% |
| **RTX 3090** *(4-bit default)* | 24 GB | `UD-IQ4_XS` | 153 | **560** | 667 | 2,872 | **4.3×** | **95.1%** |
| **RTX 5060 Ti** | 16 GB | `IQ3_XXS` | 106 | **402** | 490 | 3,543 | **4.2×** | 89.0% |
| **RTX 3080 Ti** | 12 GB | `IQ3_XXS` | 114 | **307** | 364 | 1,421 | **30.7×** | 91.5% |
| **RTX 5070** | 12 GB | `IQ3_XXS` | 65 | **221** | 274 | 1,219 | **7.0×** | 92.7% |
| **RTX 3060** | 12 GB | `IQ3_XXS` | 55 | **178** | 203 | 811 | **155×\*** | 91.5% |
| **Apple M2 Pro** *(Metal 3.1 W12/13)* | 16 GB Unified | `IQ3_XXS` | **19.4** *(W13)* | **56.6** *(W12)* | **69.8** | **214.4** *(pp8192)* | **4.3×** *(6.8× Metal)* | 91.5% |

- **Apple Silicon Metal Wave 13 highlights:** restricted `98K + special-tail` draft vocab cuts `DFlash2` draft to **`5.65 ms`** (`5.42 ms` GPU), `SamLookup` Suffix Automaton `T=64` burst verify lifts code-edit acceptance to **`14.07×`** (`+47%`), `2×2` prefill `sgMMA` hits **`214.4 tok/s`** (`pp2048`/`pp8192`), raw `NoSpec` reaches **`19.4 tok/s`** in a safe **`9.76 GiB`** wired ceiling (`10/10 0-Diff`), while stock `llama.cpp` `-ngl 99` OOM-crashes on 16 GB Macs.
- **Full 17-device matrix** (including `L40S`, `RTX A6000`, `RTX 4070 Ti SUPER`, `RTX 4070 Ti`, `RTX 2000 Ada`), host caveats (`*`), `2K → 1M` Needle-in-a-Haystack scaling, and raw logs: **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** · **[Live Interactive Dashboard](https://qwen4-fast.vercel.app/#benchmarks)**.

---

## Quality & KLD

### Exact Dual-Track KL Divergence vs Uncompressed Official BF16 (`Qwen/Qwen4-35B-A3B`)

Full `248,320`-vocabulary FP32 `KL(P_bf16 || P_quant)` across **WikiText-2 raw** (`4,088` positions, `ref PPL = 9.09`) and **Assistant Chat** (`1,873` assistant-only masked positions spanning coding, tool-calling, CUDA, and science, `ref PPL = 2.00`). Raw JSON: [`benchmarks/quality/kld_vs_bf16.json`](benchmarks/quality/kld_vs_bf16.json).

| Quantization | WikiText-2 KLD | Chat KLD | Top-1 Match *(WT2 / Chat)* | Top-5 Match *(WT2 / Chat)* | Engine Support |
|---|---:|---:|---:|---:|---|
| **`Unsloth UD-Q4_K_M`** | **0.0612** | **0.0214** | 88.75% / **97.54%** | 99.58% / **99.95%** | `qwen4_fast_iq` (24–48 GB) |
| **`NVFP4+MXFP6` (`--fp6`)** | **0.0957** | **0.0319** | 86.30% / **96.32%** | 99.17% / **99.89%** | `qwen4_fast` (32 GB Blackwell, exact BF16 `lm_head`) |
| **`GSQ-RCO-IQ3_XXS`** | **0.1835** | **0.0543** | 82.78% / **94.77%** | 98.02% / **99.84%** | `qwen4_fast_iq` / `qwen4_fast_metal` (12–48 GB & Mac) |

### Non-Saturated Reasoning, Coding & Tool-Calling (`1× RTX 5090`, `--fp6`)

Measured end-to-end through `tools/serve.py` (`tools/eval_quality_suite.py`). Raw receipts: [`benchmarks/quality/rtx5090_fp6_gpqa198_32k.json`](benchmarks/quality/rtx5090_fp6_gpqa198_32k.json) and [`benchmarks/quality/rtx5090_fp6_quality.json`](benchmarks/quality/rtx5090_fp6_quality.json).

| Benchmark | RTX 5090 `--fp6` | Throughput | Protocol & Reference Notes |
|---|---:|---:|---|
| **GPQA Diamond** (`198` grad science Qs) | **84.3%** *(167/198)* | 411 tok/s *(533 med · 908 peak)* | Qwen4 official sampling (`temp=1.0, top_p=0.95, top_k=20`, `32K` cap, `avg@1`, `1.42M` tok); **91.6%** (`163/178`) non-truncated; Qwen BF16 ref `86.9%` uses `64K avg@4` |
| **LiveCodeBench v6** (`175` unseen 2025) | **48.0%** *(84/175)* | 598 tok/s | `8K` greedy cap · Easy **43/43 (100%)** · Medium **31/52 (59.6%)** · Hard `10/80` |
| **BFCL v3 Tool Calling** (`1,240` prompts) | **85.4%** *(1,059/1,240)* | 569 tok/s | Simple **91.8%** · Multiple **90.5%** · Parallel **85.5%** · Parallel-Multiple **81.5%** |

---

## Coding Tools

**[OpenCode](https://opencode.ai)** is the primary one-command experience — `install.sh` / `deploy.ps1` and `qwen4 opencode` scaffold your project directory and deep-merge `opencode.json` with your exact GPU context limit and native Qwen4 `<think>` + XML tool calling.

The local daemon (`tools/serve.py`) speaks **OpenAI `/v1/chat/completions`** (with auto-compaction `context_length_exceeded` signaling), **Anthropic `/v1/messages`** (plus `/v1/messages/count_tokens`), and **OpenAI `/v1/responses`**. Connect any supported tool non-destructively with `qwen4 connect`:

```bash
qwen4 connect <tool> --write --check   # preview without --write; verify live endpoint with --check
```

| Tool | Protocol | Config Target (Non-Destructive Backup) |
|---|---|---|
| **OpenCode** *(Default)* | `/v1/chat/completions` | Project `opencode.json` (`qwen4_fast/qwen4-35b-a3b`) |
| **Claude Code** | `/v1/messages` | Project `.claude/settings.local.json` (`ANTHROPIC_BASE_URL`) |
| **Codex CLI** | `/v1/responses` | Non-clobbering `[profiles.qwen4_fast]` in `~/.codex/config.toml` |
| **Pi** | `/v1/chat/completions` | `~/.pi/agent/models.json` (`qwen4_fast` provider) |
| **Hermes** | `/v1/chat/completions` | `~/.hermes/config.yaml` (`model:` block, `.bak` backup) |
| **Cline / Cherry Studio / Open WebUI / Chatbox** | `/v1` or `/v1/messages` | Base URL `http://127.0.0.1:8080/v1`, key `local`, model `qwen4-35b-a3b` |

<details>
<summary><b>Auto-Generated <code>opencode.json</code> &amp; Mobile PWA Example</b></summary>

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "qwen4_fast/qwen4-35b-a3b",
  "provider": {
    "qwen4_fast": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "qwen4_fast (Local Qwen4-35B-A3B)",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "local" },
      "models": {
        "qwen4-35b-a3b": {
          "name": "Qwen4-35B-A3B (qwen4_fast)",
          "reasoning": true,
          "tool_call": true,
          "limit": { "context": 65536, "output": 32768 }
        }
      }
    }
  }
}
```

Run `qwen4 --phone` for an authenticated Tailscale/LAN URL + terminal QR code (Add to Home Screen on iOS/Android, or paste `/v1` into Enchanted, Pal Chat, or ChatBox).

</details>

### Use with Strata, Unsloth Studio & Other UIs

If you already have a favorite desktop or web chat app, you can point it at the local server. Nothing extra to install, and you still get the same 0-diff engine.

| Setting | Value |
|---|---|
| **Base URL** | `http://127.0.0.1:8080/v1` *(Anthropic clients: `http://127.0.0.1:8080`)* |
| **API key** | `local` *(or your `--phone` Bearer token off-localhost)* |
| **Model** | `qwen4-35b-a3b` *(auto-listed via `GET /v1/models`)* |

| App | Where to add it |
|---|---|
| **[Strata Desktop](https://github.com/Niko1221/Strata)** | Settings → Models → **Add custom connection** · Protocol **OpenAI Chat** · Reasoning format `auto` |
| **[Unsloth Studio](https://github.com/unslothai/unsloth)** | Settings → Connections → **Model Servers** · type **llama.cpp** / **vLLM** *(recommended)* or **Custom** |
| **[Cherry Studio](https://cherry-ai.com)** | Settings → Model Providers → **Add** · Provider Type **OpenAI** |
| **[Open WebUI](https://openwebui.com)** | Admin Panel → Settings → Connections → **OpenAI API** *(Docker Desktop: `host.docker.internal:8080`)* |
| **[Chatbox](https://chatboxai.app)** | Settings → Model Provider → **Add Custom Provider** · API Mode **OpenAI API Compatible** |
| Jan · AnythingLLM · LobeChat · LibreChat · Msty · Enchanted · SillyTavern | Any custom OpenAI-compatible (or Anthropic) endpoint setting |

> **Tip:** Unload or stop the app's own local model first so two engines aren't competing for VRAM. Step-by-step setup, Docker networking, and fixes: **[`docs/THIRD_PARTY_UIS.md`](docs/THIRD_PARTY_UIS.md)**.

---

## Hardware

All pre-packed weights (`nvfp4/`, `ud_iq4_xs/`, `iq3_xxs/`, `tokenizer-compat/`) live in one Apache-2.0 repo: **[`chenwainuo/Qwen4-35B-A3B-qwen4_fast`](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast)**. On 24–48 GB cards, `qwen4_fast_iq` defaults to **4-bit `Unsloth UD-IQ4_XS`** (Apache-2.0 static weights packed losslessly into `.q4iq` running 100% on our native CUDA kernels — zero Unsloth runtime) and also supports `Q4_K`, `Q6_K`, and `Q8_0` via `tools/pack_gguf_iq.py`.

| Memory Tier | Example Hardware | Track & Engine | Disk | Default KV & Max Context |
|---|---|---|---:|---|
| **32 GB+ Blackwell** | RTX 5090, RTX PRO 4500 | `nvfp4/` (`qwen4_fast`) | ~45 GB | `--fp6` *(or `--fp4`)* · `64K` BF16 / `512K` FP8 / **`1M`** INT4 |
| **24–48 GB NVIDIA** | RTX 3090, 4090, A6000, L40S | `ud_iq4_xs/` (`qwen4_fast_iq`, 4-bit default) | ~32 GB | `64K` INT8 (24 GB: `22.0 GiB`, 100% VRAM) / BF16 (48 GB) · `--track iq3_xxs` opt. |
| **16 GB NVIDIA** | RTX 5080, 5070 Ti, 4080, 4070 Ti S, 5060 Ti, 2000 Ada | `iq3_xxs/` (`qwen4_fast_iq`) | ~27 GB | `64K` INT8 / **`256K`** INT4 · 100% experts in VRAM (`14.3 GiB`) |
| **12 GB NVIDIA** | RTX 3060, 3080 Ti, 4070 Ti, 5070 *(32 GB RAM rec.)* | `iq3_xxs/` (`qwen4_fast_iq`) | ~27 GB | `64K` INT8 / **`256K`** INT4 · 77% hot experts in VRAM (`11.6 GiB`) |
| **Apple Silicon 16 GB+** | M2 Pro 16 GB → M4 Ultra (`Metal 3.1`) | `iq3_xxs/` (`qwen4_fast_metal`) | ~27 GB | `16K` INT8 (16 GB) / `64K` INT8–BF16 (24 GB+) · NVMe PLE + LRU |

> **Honest note on 8 GB GPUs:** `Qwen4-35B-A3B` packs `14–19 GiB` of MoE weights plus a `10.73 GiB` PLE n-gram table. On 8 GB VRAM, over half the experts must stream over PCIe from CPU RAM, cutting speeds dramatically — we recommend **12 GB+ NVIDIA VRAM (+ 32 GB host RAM)** or **16 GB+ Apple Silicon** for fast local decode.

---

## Docs

- **[Benchmarks & Raw Receipts (`docs/BENCHMARKS.md`)](docs/BENCHMARKS.md)** — Full 17-device matrix vs `llama.cpp`, Dual-Track KLD tables, GPQA/LCB/BFCL breakdown, `2K → 1M` Needle scaling, and Apple Silicon Wave 0→13 log.
- **[Third-Party UIs (`docs/THIRD_PARTY_UIS.md`)](docs/THIRD_PARTY_UIS.md)** — Connect Strata Desktop, Unsloth Studio, Cherry Studio, Open WebUI, Chatbox, or any OpenAI / Anthropic client to `http://127.0.0.1:8080/v1`.
- **[Troubleshooting (`docs/TROUBLESHOOTING.md`)](docs/TROUBLESHOOTING.md)** — `qwen4 doctor`, `hf_xet` downloads, CUDA runtime libs, 12 GB VRAM / WSL2 RAM tips, 16 GB Mac memory headroom, and client integration fixes.
- **[Safety & Security (`docs/SAFETY.md`)](docs/SAFETY.md)** — Localhost defaults, `--phone` Bearer auth, non-destructive config backups, weight provenance, and agentic tool execution boundaries.
- **[Agent & Developer Guide (`AGENTS.md`)](AGENTS.md)** — Engine architecture (`sm_120a`, `sm_80..120`, Metal 3.1), build commands, and strict Gate A (`0`-diff) / Gate B verification rules.
- **[Apple Silicon Metal Spec (`MAC_METAL_SPEC.md`)](MAC_METAL_SPEC.md)** · **[Engineering Report (`BENCHMARK_REPORT.md`)](BENCHMARK_REPORT.md)** · **[简体中文文档 (`docs/lang/README.zh-CN.md`)](docs/lang/README.zh-CN.md)**

---

## License

Apache 2.0 — see [LICENSE](LICENSE).
