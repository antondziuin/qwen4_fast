# `qwen4_fast`

> **Community Fork (`antondziuin/qwen4_fast`)** — Built on top of upstream [**`chenwainuo/qwen4_fast`**](https://github.com/chenwainuo/qwen4_fast) (Apache-2.0 preserved). Adds Windows RTX 5080 16 GB (`sm_120`) fixes (16 GB `d_hc_part4` OOB fix, zero-commit Windows UVA `mmap` saving ~11.5 GiB commit, WDDM allocation ordering, 12 GB `X_q8` guard), Unsloth Dynamic / [`Qwen4-35B-A3B-GDN-SAPO v1.1.1`](https://github.com/antondziuin/Qwen4-35B-A3B-GDN-SAPO) packer support (`IQ4_NL`/`F16 -> BF16`), OpenCode compatibility fixes, and one-command Hugging Face launchers (`run_v2.ps1`, `run_t16.ps1`, `tools/launch_hf.py`) with **mandatory pre-download / pre-pack disk space verification**.  
> **RTX 5080 16 GB (Windows 11, `v1.1.1` `13.88G` / `14.12G`, `32K` INT8 KV, `100%` 0-diff parity):** `220–244 tok/s` prose · `304–358 tok/s` coding · `382–429 tok/s` math · **`850.5 tok/s`** hybrid code edit · `5,682 tok/s` `pp2048` (`2.8×–6.7×` faster than `llama.cpp` on the same GPU).  
> **Quickstart (`~42 GiB` peak free NVMe checked automatically before download):** `python tools/launch_hf.py --preset v2 --dry-run` · `.\run_v2.ps1 -DeleteRawShard1` · `.\run_t16.ps1 -DeleteRawShard1` — see **[`FORK_NOTES.md`](FORK_NOTES.md)** for full details, build steps, benchmarks, and OpenCode setup.

**The fastest local AI for home hardware, streamlined.**  
Zero-Python C++17 + CUDA engine for `Qwen4-35B-A3B` + `DFlash2` — **4.0×–6.5× faster** than stock `llama.cpp` (`-ngl 99`) on 16–48 GB GPUs and **7×–30×+ faster** on 12 GB home cards, with **100% `0`-diff speculative parity**, up to **1M context**, a built-in browser chat UI (`http://127.0.0.1:8080`), and an OpenAI-compatible API (`/v1`) for OpenCode on Linux and Windows.

**Interactive Benchmarks & GPU Picker:** [qwen4-fast.vercel.app](https://qwen4-fast.vercel.app) · **Single-Repo Weights (Apache-2.0):** [`chenwainuo/Qwen4-35B-A3B-qwen4_fast`](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast) · **Apple Silicon Metal Spec:** [`MAC_METAL_SPEC.md`](MAC_METAL_SPEC.md)

---

## Home Consumer GPUs (12 Real Cards · `tok/s`)

![Qwen4-35B-A3B Home GPU Decode Speed vs Stock llama.cpp](assets/qwen4_fast_gpu_bars.gif)

Directly measured on real hardware (`temp=0`, deterministic greedy, single-stream, **100% `0`-diff** speculative parity). Stock `llama.cpp` (`aa16847`) compiled & run on the **exact same GPU** (`GSQ-RCO-IQ3_XXS`, `-fa 1`, `-ngl 99` on ≥16 GB, max fitting `-ngl 30` on 12 GB). Raw logs in [`benchmarks/multi_gpu/`](benchmarks/multi_gpu/).

| GPU | VRAM | Quant | Raw `T=1` | Avg Out | Peak | Prefill | vs `llama.cpp` | Speed ~ | Bench ~ |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| **RTX 5090** (`--fp4`) | 32 GB | `NVFP4` | 388 | **1,480** | 1,714 | 18,321 | **6.5×** | 19× Sonnet 4.5 | ~Claude 3.5 Sonnet (90.2% HE) |
| **RTX 5090** (`--fp6`) | 32 GB | `MXFP6` | 346 | **1,371** | 1,633 | 16,901 | **6.0×** | 17× Sonnet 4.5 | ~Claude 3.5 Sonnet (90.9% HE) |
| **RTX 4090** | 24 GB | `IQ3_XXS` | 178 | **780** | 1,230 | 12,069 | **5.2×** | 9.7× Sonnet 4.5 | ~Claude 3.5 Sonnet (90.2% HE) |
| **RTX 5080** | 16 GB | `IQ3_XXS` | 156 | **653** | 826 | 7,403 | **4.0×** | 8.2× Sonnet 4.5 | ~Claude 3.5 Sonnet (90.9% HE) |
| **RTX 5070 Ti** | 16 GB | `IQ3_XXS` | 152 | **617** | 770 | 6,725 | **4.1×** | 7.7× Sonnet 4.5 | ~Claude 3.5 Sonnet (92.1% HE) |
| **RTX 4080** | 16 GB | `IQ3_XXS` | 151 | **615** | 780 | 6,974 | **5.5×\*** | 7.7× Sonnet 4.5 | >Claude 3.5 Haiku (89.6% HE) |
| **RTX 4070 Ti SUPER** | 16 GB | `IQ3_XXS` | 147 | **587** | 742 | 6,119 | **4.3×** | 7.3× Sonnet 4.5 | >Claude 3.5 Haiku (89.6% HE) |
| **RTX 3090** | 24 GB | `IQ3_XXS` | 162 | **564** | 1,042 | 5,444 | **4.3×** | 7.0× Sonnet 4.5 | ~Claude 3.5 Sonnet (90.9% HE) |
| **RTX 5060 Ti** | 16 GB | `IQ3_XXS` | 106 | **402** | 490 | 3,543 | **4.2×** | 5.0× Sonnet 4.5 | >Claude 3.5 Haiku (89.0% HE) |
| **RTX 3080 Ti** | 12 GB | `IQ3_XXS` | 114 | **307** | 364 | 1,421 | **30.7×** | 3.8× Sonnet 4.5 | ~Claude 3.5 Sonnet (91.5% HE) |
| **RTX 4070 Ti** | 12 GB | `IQ3_XXS` | 64 | **285** | 352 | 1,072 | **3.5× PF\*** | 3.6× Sonnet 4.5 | ~Claude 3.5 Sonnet (90.9% HE) |
| **RTX 5070** | 12 GB | `IQ3_XXS` | 65 | **221** | 274 | 1,219 | **7.0×** | 2.8× Sonnet 4.5 | ~Claude 3.5 Sonnet (92.7% HE) |
| **RTX 3060** | 12 GB | `IQ3_XXS` | 55 | **178** | 203 | 811 | **155×\*** | 2.2× Sonnet 4.5 | ~Claude 3.5 Sonnet (91.5% HE) |

## Workstation & Datacenter GPUs (4 Real Cards · `tok/s`)

| GPU | VRAM | Quant | Raw `T=1` | Avg Out | Peak | Prefill | vs `llama.cpp` | Speed ~ | Bench ~ |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| **RTX PRO 4500 Blackwell** (`--fp4`) | 32 GB | `NVFP4` | 247 | **906** | 1,051 | 9,022 | **5.8×** | 11× Sonnet 4.5 | ~Claude 3.5 Sonnet (90.2% HE) |
| **RTX PRO 4500 Blackwell** (`--fp6`) | 32 GB | `MXFP6` | 217 | **838** | 1,000 | 8,239 | **5.4×** | 10× Sonnet 4.5 | ~Claude 3.5 Sonnet (90.9% HE) |
| **NVIDIA L40S** | 48 GB | `IQ3_XXS` | 150 | **655** | 1,085 | 11,646 | **4.5×** | 8.2× Sonnet 4.5 | ~Claude 3.5 Sonnet (90.9% HE) |
| **RTX A6000** | 48 GB | `IQ3_XXS` | 134 | **528** | 629 | 5,360 | **4.4×** | 6.6× Sonnet 4.5 | ~Claude 3.5 Sonnet (91.5% HE) |
| **RTX 2000 Ada** (70W) | 16 GB | `IQ3_XXS` | 70 | **137** | 221 | 579 | — | 1.7× Sonnet 4.5 | >Claude 3.5 Haiku (IQ3) |

## Apple Silicon (Native Metal 3.1 · `tok/s`)

| Chip | Unified RAM | Quant | Raw `T=1` | Avg Out (`HE-164`) | Peak | Prefill (`pp8192`) | vs `llama.cpp` | Speed ~ | Bench ~ |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| **Apple M2 Pro** (`qwen4_fast_metal`) | 16 GB (`10.3 GiB` wired) | `IQ3_XXS` | 17.6 | **56.6** | 69.8 | 209.9 | **4.3×** *(6.8× Metal)* | 0.7× Sonnet 4.5 | ~Claude 3.5 Sonnet (91.5% HE) |

*Head-to-head vs upstream `llama.cpp` (`9ccc71b`, `-DGGML_METAL=ON`) on the exact same 16 GB M2 Pro (`200 GB/s`): default Metal (`-ngl 99`) **OOM crashes**, partial Metal (`-ngl 34/30`) thrashes at `1.1–2.6 tok/s`, best Metal (`-ngl 99 -fitt 1024`) gets `8.38 tok/s` (`59.5` `pp2048` → **`6.8×` decode / `3.5×` prefill**), and best overall (`-ngl 0` CPU/AMX) gets `13.03 tok/s` (`65.9` `pp2048` → **`4.3×` decode / `3.1×–3.3×` prefill**). `qwen4_fast_metal` Wave 12 hits **HumanEval-164 `150/164 (91.46%)` at `56.6 tok/s`** (`34/34` prompts / `5,125/5,125` tokens `0-Diff`) in `10.29 GiB` wired RAM (`96.8%–98.8%` RAM hit, zero swap thrashing). Full report & raw logs in [`benchmarks/apple_silicon/m2pro_16gb/REPORT.md`](benchmarks/apple_silicon/m2pro_16gb/REPORT.md).*

**Methodology & Transparency Notes:**
- **Hardware disclosure:** On all GPUs ≥16 GB, **100% (`10,240/10,240`) of MoE experts** stay in VRAM (`14.2–17.6 GiB` for `IQ3_XXS`, `27.9–28.5 GiB` for `NVFP4`/`MXFP6`). On 12 GB cards, the top **77–78% hottest experts** stay in `11.2 GiB` VRAM via `profiles/expert_profile_q4ep.bin` with the cold tail in zero-copy UVA host RAM. On *every* GPU, Qwen4's **PLE n-gram table** (`20.5 GB` FP8 on 32 GB Blackwell, `10.7 GiB` `IQ4_NL` on `IQ3_XXS`) sits in pinned host RAM over zero-copy UVA PCIe.
- **Host caveats (`*`):** On 12 GB cards, stock `llama.cpp` OOMs at `-ngl 99` and `-ngl 34`, forcing `-ngl 30` (10 CPU layers), which depends heavily on host CPU speed (`31.4 tok/s` on RTX 5070's i5-14500HX vs `10.0` on 3080 Ti, `1.15` on 3060's Xeon E5-2696 v3, and `<0.6` timeout on 4070 Ti's Xeon E5-2673 v4 — `3.5×` shown for 4070 Ti is `pp2048` prefill). The Vast.ai RTX 4080 host had a bandwidth-limited PCIe slot (`~190 MB/s` DMA) that slowed `llama.cpp` (`112.1 tg` / `549 pp`), while `qwen4_fast` stayed at `615` avg / `6,974` PF with 100% experts in VRAM.
- **Versioned Claude API comparisons (`Speed ~` / `Bench ~`):** `Speed ~` divides measured `Avg Out` (`HumanEval-164` DFlash2 avg) by **Claude Sonnet 4.5** single-stream API median speed (`~80 tok/s`). `Bench ~` compares each card's measured `HumanEval-164` score (`89.0%–92.7%`) against **Claude 3.5 Sonnet** (`92.0%` HumanEval) and **Claude 3.5 Haiku** (`88.1%` HumanEval) — intentionally distinct from newer 2026 **Claude Haiku 5.5** (`AA Intelligence Index v5: 36–37`) and **Claude Sonnet 5.5** (`54–55`), as `Qwen4-35B-A3B` scores `25` on AA v5 (strong coding/math at `89%–93%` HE-164 and `98%` GSM8K, below flagship 5.5 reasoning tiers). The `89.0%–92.7%` range across `IQ3_XXS` GPUs reflects minor `T=0` FP reduction-order variance (`±2–3` tasks of 164), not quant differences.
- **Why `NVFP4` / `IQ3_XXS`? (Engine supports up to `Q8_0`):** Full BF16 (`~70 GB`) does not fit on any consumer GPU. On 32 GB Blackwell, default `--fp6` keeps `MXFP6` attention + `MXFP8` shared weights + exact BF16 `lm_head` (`94.5%` HE / `98.5%` GSM8K — matches unquantized BF16) with up to **`1M` context**. On 12–16 GB cards, `GSQ-RCO-IQ3_XXS` is mixed-precision (`Q6_K` `lm_head`, `91%–93%` HE / `98%` GSM8K, up to **`256K` ctx** on 12–16 GB and **`1M` ctx** on 24–48 GB) so all `10,240` experts fit 100% in 16 GB VRAM and stay apples-to-apples across GPUs. `qwen4_fast_iq` also natively supports **`IQ4_XS`, `Q4_K`, `Q6_K`, and `Q8_0`** GGUFs via `tools/pack_gguf_iq.py` on 24–48 GB GPUs.

<details>
<summary><b>Full Head-to-Head Stock <code>llama.cpp</code> Baseline Receipts &amp; Raw Log Links (All 16 GPUs)</b></summary>

| GPU | `llama.cpp` `-ngl` | `llama.cpp` `tg256` | `llama.cpp` `pp2048` | `qwen4_fast` Avg | `qwen4_fast` PF | HE-164 `pass@1` | Parity | Raw Logs |
|---|---:|---:|---:|---:|---:|---|---|---|
| RTX 5090 (`--fp4`) | 99 | 228.9 | 9,313 | **1,480.4** | 18,321 | 148/164 (90.2%) | 10/10 0-Diff | [`rtx5090`](benchmarks/multi_gpu/rtx5090) |
| RTX 5090 (`--fp6`) | 99 | 228.9 | 9,313 | **1,370.9** | 16,901 | 149/164 (90.9%) | 164/164 0-Diff | [`rtx5090`](benchmarks/multi_gpu/rtx5090) |
| RTX PRO 4500 (`--fp4`) | 99 | 156.4 | 4,751 | **905.5** | 9,022 | 148/164 (90.2%) | 10/10 0-Diff | [`pro4500`](benchmarks/multi_gpu/pro4500) |
| RTX PRO 4500 (`--fp6`) | 99 | 156.4 | 4,751 | **838.1** | 8,239 | 149/164 (90.9%) | 164/164 0-Diff | [`pro4500`](benchmarks/multi_gpu/pro4500) |
| RTX 4090 | 99 | 151.3 | 4,695 | **779.9** | 12,069 | 148/164 (90.2%) | 164/164 0-Diff | [`rtx4090`](benchmarks/multi_gpu/rtx4090) |
| RTX 5080 | 99 | 161.1 | 5,702 | **652.6** | 7,403 | 149/164 (90.9%) | 164/164 0-Diff | [`rtx5080`](benchmarks/multi_gpu/rtx5080) |
| RTX 5070 Ti | 99 | 149.9 | 5,412 | **616.8** | 6,725 | 151/164 (92.1%) | 164/164 0-Diff | [`rtx5070ti`](benchmarks/multi_gpu/rtx5070ti) |
| RTX 4080\* | 99 | 112.1 | 549 | **614.8** | 6,974 | 147/164 (89.6%) | 164/164 0-Diff | [`rtx4080`](benchmarks/multi_gpu/rtx4080) |
| RTX 4070 Ti SUPER | 99 | 135.2 | 5,407 | **587.4** | 6,119 | 147/164 (89.6%) | 164/164 0-Diff | [`rtx4070sti`](benchmarks/multi_gpu/rtx4070sti) |
| RTX 3090 | 99 | 131.5 | 3,668 | **563.7** | 5,444 | 149/164 (90.9%) | 164/164 0-Diff | [`rtx3090`](benchmarks/multi_gpu/rtx3090) |
| RTX 5060 Ti | 99 | 95.5 | 2,854 | **401.5** | 3,543 | 146/164 (89.0%) | 164/164 0-Diff | [`rtx5060ti`](benchmarks/multi_gpu/rtx5060ti) |
| RTX 3080 Ti | 30 | 10.0 | 925 | **306.9** | 1,421 | 150/164 (91.5%) | 164/164 0-Diff | [`rtx3080ti`](benchmarks/multi_gpu/rtx3080ti) |
| RTX 4070 Ti\* | 30 | <0.6 (timeout) | 304 | **284.7** | 1,072 | 149/164 (90.9%) | 164/164 0-Diff | [`rtx4070ti`](benchmarks/multi_gpu/rtx4070ti) |
| RTX 5070 | 30 | 31.4 | 1,157 | **220.8** | 1,219 | 152/164 (92.7%) | 164/164 0-Diff | [`rtx5070`](benchmarks/multi_gpu/rtx5070) |
| RTX 3060\* | 30 | 1.15 | 341 | **177.9** | 811 | 150/164 (91.5%) | 164/164 0-Diff | [`rtx3060`](benchmarks/multi_gpu/rtx3060) |
| NVIDIA L40S | 99 | 144.0 | 4,034 | **654.9** | 11,646 | 149/164 (90.9%) | 164/164 0-Diff | [`l40s`](benchmarks/multi_gpu/l40s) |
| RTX A6000 | 99 | 120.1 | 3,196 | **528.0** | 5,360 | 150/164 (91.5%) | 164/164 0-Diff | [`a6000`](benchmarks/multi_gpu/a6000) |
| RTX 2000 Ada (70W) | — | — | — | **137.0** | 579 | — | 4/4 0-Diff | [`sm89`](benchmarks/sm89) |

</details>

---

## Live Demos (1.0× Real-Time, Unedited Output)

**`1× RTX 3090` (24 GB, `GSQ-RCO-IQ3_XXS`, Thinking ON, `243.9 tok/s`, `7,214` tokens, `15.95 / 23.56 GiB` VRAM, 100% experts in VRAM):**  
Reasons through `<think>` and streams an 11 KB self-contained animated SVG with 14 `<animateTransform>` / `<animate>` animations (`avg_accept = 4.41×`):

![qwen4_fast_iq RTX 3090 Thinking-ON Animated Beach Pelican SVG Demo](assets/pelican_beach_animated_rtx3090.gif)

<details>
<summary><b>More Demos: Seamless Pelican Loop · RTX 5090 <code>--fp6</code> 1.0× Demo (<code>768 tok/s</code>) · 7-Bird SVG Gallery</b></summary>

**Pure Animated Loop (`1× RTX 3090`, `GSQ-RCO-IQ3_XXS`):**

![Animated Beach Pelican Cycling Loop — Qwen4-35B-A3B IQ3_XXS on 1x RTX 3090](assets/pelican_beach_loop_rtx3090.gif)

**`1× RTX 5090` (`--fp6 --kv bf16`, exact BF16 `lm_head` + lossless BF16 KV, `9,379` tokens in `12.22 s` @ `767.5 tok/s`):**

![qwen4_fast --fp6 --kv bf16 Thinking-ON Beach Pelican 1.0x Real-Time SVG Demo](assets/pelican_bike_fp6_think_demo.gif)

**7-Bird SVG Gallery (`1× RTX 5090`, Thinking ON vs OFF · `--fp6` vs `--fp4`):**

| Beach Pelican (`--fp6` Think, `768 tok/s`) | Helmet Pelican (`--fp6` Think, `738 tok/s`) | Scarf Blue Bird (`--fp6` Think, `806 tok/s`) |
|:---:|:---:|:---:|
| ![fp6 think beach pelican](assets/bird_fp6_think_beach.png) | ![fp6 think pelican](assets/bird_fp6_think_pelican.png) | ![fp6 think blue bird](assets/bird_fp6_think_blue.png) |

| `--fp6` Pelican (`833 tok/s`) | `--fp4` Pelican (`975 tok/s`) | `--fp6` Green Bird (`873 tok/s`) | `--fp4` Blue Bird (`976 tok/s`) |
|:---:|:---:|:---:|:---:|
| ![fp6 pelican](assets/bird_fp6_pelican.png) | ![fp4 pelican](assets/bird_fp4_pelican.png) | ![fp6 green bird](assets/bird_fp6_green.png) | ![fp4 blue bird](assets/bird_fp4_blue.png) |

![qwen4_fast --fp6 Non-Thinking Pelican 4.9s Demo](assets/pelican_bike_fp6_demo.gif)

![qwen4_fast RTX 5090 Real-Time Benchmark](assets/qwen4_fast_rtx5090_benchmark.gif)

</details>

---

## Quickstart (Linux & Windows · Single Hugging Face Repo)

All pre-packed weights (`nvfp4/` for 32 GB+ Blackwell, `iq3_xxs/` for 12–48 GB GPUs, plus `tokenizer-compat/`) live in one Apache-2.0 Hugging Face repo: **[`chenwainuo/Qwen4-35B-A3B-qwen4_fast`](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast)** — no PyTorch and no manual weight packing.

**Linux:**
```bash
git clone https://github.com/chenwainuo/qwen4_fast && cd qwen4_fast
bash deploy.sh --serve
```

**Windows (PowerShell — auto-detects NVIDIA GPU, creates Desktop shortcut, opens browser chat):**
```powershell
irm https://raw.githubusercontent.com/chenwainuo/qwen4_fast/main/deploy.ps1 | iex
```

Both commands auto-detect your GPU, pull pre-packed weights, and launch the local browser chat UI at **`http://127.0.0.1:8080`** alongside the OpenAI-compatible HTTP/SSE server (`tools/serve.py`, supporting streaming, `<think>` → `reasoning_content`, and Qwen4 XML tool calls) at **`http://127.0.0.1:8080/v1`**. Run `bash deploy.sh` without `--serve` to build & benchmark only, or launch the server anytime with `python3 tools/serve.py --open`.

<details>
<summary><b>Connect to OpenCode (<code>~/.config/opencode/opencode.json</code>)</b></summary>

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "qwen4_fast": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "qwen4_fast (local)",
      "options": { "baseURL": "http://127.0.0.1:8080/v1" },
      "models": {
        "qwen4-35b-a3b": { "name": "Qwen4-35B-A3B" }
      }
    }
  }
}
```

</details>

### Auto-Selected Settings by VRAM Tier

| VRAM Tier | Example GPUs | Weight Folder | Disk Needed | Recommended Flags |
|---|---|---|---:|---|
| **32 GB+ Blackwell** | RTX 5090, RTX PRO 4500 | `nvfp4/` (`qwen4_fast`) | ~45 GB | `--fp6` *(exact)* or `--fp4` *(max speed)* · `--kv fp8` |
| **24–48 GB** | RTX 3090, 4090, A6000, L40S | `iq3_xxs/` (`qwen4_fast_iq`) | ~27 GB | `--kv bf16` (`≤64K`) or `--kv int4` (`1M`) · 100% VRAM |
| **16 GB** | RTX 4070 Ti SUPER, 4080, 5060 Ti, 5070 Ti, 5080, 2000 Ada | `iq3_xxs/` (`qwen4_fast_iq`) | ~27 GB | `--kv int8` · 100% experts in VRAM (`14.3 GiB`) |
| **12 GB** | RTX 3060, 3080 Ti, 4070 Ti, 5070 | `iq3_xxs/` (`qwen4_fast_iq`) | ~27 GB | `--kv int8 --expert-profile profiles/expert_profile_q4ep.bin` |
| **Apple Silicon (Metal 3.1)** | M2 Pro 16 GB → M4 Ultra | `iq3_xxs/` (`qwen4_fast_metal`) | ~27 GB | Auto-detected by `bash deploy.sh` (NVMe PLE + wired Metal + pre-warmed LRU; [`MAC_METAL_SPEC.md`](MAC_METAL_SPEC.md)) |

<details>
<summary><b>Manual Commands: 1M Context · Accuracy Suites · Building from Upstream HF Sources</b></summary>

#### RTX 5090 (`32 GB`, `sm_120a`) — Extra Presets & Long Context
```bash
# Deploy with --fp4 (Max Speed) instead of default --fp6 (Zero-Loss):
bash deploy.sh --fp4

# Full 5-prompt parity check, 512K FP8, 1M INT4, and HumanEval/GSM8K:
python3 tools/eval_engine.py 256 --all --fp6 \
  --bin ./qwen4_fast --tokenizer ./models/tokenizer-compat \
  --model ./models/nvfp4/qwen4_gpu.q4b --dflash ./models/nvfp4/dflash2.q4b --ple-dir ./models/nvfp4/ple_fp8

./qwen4_fast --model ./models/nvfp4/qwen4_gpu.q4b --dflash ./models/nvfp4/dflash2.q4b \
  --ple-dir ./models/nvfp4/ple_fp8 --fp4 --max-seq 524544 --kv fp8 --profile
```

#### RTX 3090 (`24 GB`) & RTX 4070 / 4070 Ti / 2000 Ada (`12–16 GB`) — Extra Presets
```bash
# RTX 3090: 1,000,000-token (1M) INT4 KV Needle test (100% experts in VRAM)
python3 tools/bench_iq_3090_4070.py --bin ./qwen4_fast_iq \
  --model ./models/iq3_xxs/qwen4_iq.q4iq --ple-gguf ./models/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  --dflash ./models/iq3_xxs/dflash2_q4.q4iq --tokenizer ./models/tokenizer-compat \
  --mode dflash2 --max-seq 1048576 --kv int4 --needle-len 1000000

# 12 GB GPUs (RTX 4070 / 4070 Super / 4070 Ti): 256K INT4 long context (11.63 GiB VRAM, 32 GB RAM recommended)
python3 tools/bench_iq_3090_4070.py --bin ./qwen4_fast_iq \
  --model ./models/iq3_xxs/qwen4_iq.q4iq --ple-gguf ./models/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  --dflash ./models/iq3_xxs/dflash2_q4.q4iq --tokenizer ./models/tokenizer-compat \
  --expert-profile profiles/expert_profile_q4ep.bin --mode both --max-seq 262144 --kv int4
```

#### Re-Packing Directly from Upstream Repos (Optional)
All pre-packed files in `chenwainuo/Qwen4-35B-A3B-qwen4_fast` are built directly from Apache-2.0 upstream weights:
- **RTX 5090:** [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) → `python3 tools/pack_weights.py`
- **RTX 3090 / Ada:** [`alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF`](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) + [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`tokenizer-compat/*`) → `python3 tools/pack_gguf_iq.py`

</details>

---

## Detailed Benchmarks by GPU

### 1. RTX 5090 (`32 GiB`, Blackwell `sm_120a` — `qwen4_fast`)

#### Short-Context Speed & Accuracy (`256K`-Allocated Binary, 575 W, `temp=0`)

![Short-Context Speed and Latency Comparison](assets/chart_engine_comparison.png)

| Metric (`1× RTX 5090`, Single-Stream) | **`--fp4`** *(Max Speed)* | **`--fp6`** *(Zero-Loss)* | **Unquantized `REF`** | **`qwengine`** *(Open)* | **Perence V24** *(Closed)* |
|---|---:|---:|---:|---:|---:|
| **HumanEval-164 `pass@1`** | `150/164 (91.46%)` | **`155/164 (94.51%)`** | `152/164 (92.68%)` | — | — |
| **HumanEval-164 Speed (avg / p95 / peak)** | **`1,481`** / `1,615` / **`1,679 tok/s`** | **`1,355`** / `1,502` / **`1,568 tok/s`** | `1,197` / `1,322` / `1,399 tok/s` | `700–1,400+` *(peak)* | `1,083` *(internal)* |
| **GSM8K-200 Accuracy & Speed (avg / peak)** | **`98.0%`** · **`1,123` / `1,541 tok/s`** | **`98.5%`** · **`1,069` / `1,435 tok/s`** | `99.0%` · `971` / `1,279 tok/s` | — | — |
| **`T=1` Raw Latency (`nospec`)** | **`2.62 ms`** (`382 tok/s`) | **`2.93 ms`** (`342 tok/s`) | `3.31 ms` | `3.08 ms` | — |
| **`T=8` Verify / Full Spec Step (`MEGA`)** | **`4.18 ms`** / **`4.16 ms`** | **`4.33 ms`** / `4.62 ms` | `4.61 ms` / `4.80 ms` | `~4.15 ms` / `4.54 ms` | `4.96 ms` / `~5.41 ms` |
| **`DFlash2` Draft (`0` / `2K` ctx)** | **`326 µs`** / **`365 µs`** | **`326 µs`** / **`364 µs`** | `340 µs` | `~350–390 µs` | `397 µs` |
| **Speculative Parity (`0`-token diff)** | **`10/10` (`256/256`)** | **`10/10` (`256/256`)** | **`10/10` (`256/256`)** | `0`-diff reported | Closed |

#### Long-Context Scaling (`2K → 1,000,000` Tokens, Highest-Precision KV per Window)

30 of Qwen4-35B-A3B's 40 layers are fixed-state **Gated DeltaNet** (kept in FP32 at every length), and only 10 layers use KV-cached attention (`2` KV heads each). With native Blackwell FP8 Tensor-Core **QSA Top-2048 Sparse Attention**, a single 32 GiB RTX 5090 fits **lossless BF16 KV up to `64K`**, **8-bit FP8 KV up to `512K`**, and opt-in **block-32 INT4 KV at `1M`**:

![Long-Context Decode and Prefill Scaling 2K to 1M](assets/chart_longctx_scaling.png)

| Filled Context | Highest KV Precision on `32 GiB` | Prefill (`--fp4`) | Raw Decode | DFlash2 Decode | Parity | 50% Needle |
|---:|---|---:|---:|---:|:---:|:---:|
| **`2,048` (`2K`)** | **BF16 KV** *(lossless · `26.5 GiB`)* | **`18,702 tok/s`** (`0.11 s`) | **`375.1 tok/s`** | **`761.0 tok/s`** (`3.73×`) | **`128/128`** | **PASS** |
| **`8,192` (`8K`)** | **BF16 KV** *(lossless · `26.5 GiB`)* | **`16,097 tok/s`** (`0.51 s`) | **`362.2 tok/s`** | **`693.4 tok/s`** (`3.53×`) | **`128/128`** | **PASS** |
| **`36,000` (`36K`)** | **BF16 KV** *(lossless · `26.5 GiB`)* | `11,232 tok/s` (`3.21 s`) | `313.5 tok/s` | **`778.8 tok/s`** (`4.45×`, `512` tok) | **`512/512`** | **PASS** |
| **`36,000` (`36K`)** | **FP8 KV** + QSA-Top2048 (`27.9 GiB`) | **`15,242 tok/s`** (`2.36 s`) | `313.1 tok/s` | **`844.2 tok/s`** (`4.69×`, `512` tok) | **`512/512`** | **PASS** |
| **`107,951` (`108K`)** | **FP8 KV** + QSA-Top2048 (`27.9 GiB`) | **`14,369 tok/s`** (`7.51 s`) | `306.4 tok/s` | **`718.3 tok/s`** (`3.99×`, `512` tok) | **`512/512`** | **PASS** |
| **`127,251` (`128K`)** | **FP8 KV** + QSA-Top2048 (`27.9 GiB`) | **`14,259 tok/s`** (`8.92 s`) | **`307.7 tok/s`** | **`814.5 tok/s`** (`4.53×`, `512` tok) | **`512/512`** | **PASS** |
| **`260,000` (`256K`)** | **FP8 KV** + QSA-Top2048 (`27.9 GiB`) | **`13,577 tok/s`** (`19.2 s`) | **`302.0 tok/s`** | **`594.9 tok/s`** (`3.53×`) | **`128/128`** | **PASS** |
| **`524,288` (`512K`)** | **FP8 KV** + QSA-Top2048 (`30.5 GiB`) | **`11,939 tok/s`** (`43.9 s`) | **`283.3 tok/s`** | **`561.4 tok/s`** (`3.62×`) | **`128/128`** | **PASS** |
| **`1,000,000` (`1M`)** | **INT4 KV** *(stretch · `31.0 GiB`)* | **`9,027 tok/s`** (`110.8 s`) | **`199.9 tok/s`** | **`430.8 tok/s`** (`3.05×`) | **`128/128`** | **PASS** |

*Also verified: `--fp6` zero-loss `2K → 260K` FP8 (`17.6k → 12.8k` PF, `265` raw / `399` DF2 @ `260K`, `5/5` PASS), `64K` lossless BF16 (`8.4k` PF / `279` raw / `499` DF2), and hard prose `2K → 128K` FP8 (`4/4` PASS). Full logs in [`benchmarks/r5_w22b_*`](benchmarks/).*

![VRAM Budget and HumanEval Accuracy vs Speed Pareto](assets/chart_vram_accuracy.png)

---

### 2. RTX 3090 (`24 GiB`, Ampere `sm_86` — `qwen4_fast_iq`)

Runs **`GSQ-RCO-IQ3_XXS`** (`14.01 GiB` GPU trunk, **`10,240/10,240 = 100.0%` MoE experts in VRAM**) + `10.73 GiB` `IQ4_NL` PLE table in zero-copy UVA host RAM + `159 MiB` `Q4_0` DFlash2 + optional zero-cost `--cvec` control vector. Zero register spills across all kernels on `sm_86`. Raw logs in [`benchmarks/rtx3090/`](benchmarks/rtx3090/).

![qwen4_fast_iq Multi-Arch RTX 3090 and sm_89 Ada Speed and Long-Context VRAM](assets/chart_3090_sm89_multiarch.png)

#### Short-Context Workloads, Gate B Accuracy & `--cvec`

| Workload (`1× RTX 3090`, 24 GB, `GSQ-RCO-IQ3_XXS`) | Raw `NoSpec` (`T=1 = 6.25 ms`) | `DFlash2` (Think OFF) | `DFlash2` (Think ON) | `Hybrid` (4-gram + DF2) | Parity / Accuracy |
|---|---:|---:|---:|---:|:---:|
| **Cold Prefill (`pp2048` / `pp8192`)** | **`5,336.8`** / **`5,197.2 tok/s`** | `0.384 s` / `1.576 s` | — | — | `4.0×–4.2×` over Wave 3 |
| **Prose** *(800-word essay)* | `162.1 tok/s` | `205.0 tok/s` (`2.52×`) | **`290.7 tok/s`** (`3.56×`) | `288.9 tok/s` *(ON)* | **`256/256` (`0`-diff)** |
| **Code** *(Python quicksort)* | `163.2 tok/s` | **`304.9 tok/s`** (`3.85×`) | **`337.5 tok/s`** (`4.13×`) | `333.6 tok/s` *(ON)* | **`256/256` (`0`-diff)** |
| **Structured JSON** *(20 records)* | `161.8 tok/s` | **`410.5 tok/s`** (`5.12×`) | `325.3 tok/s` (`4.03×`) | `337.2 tok/s` | **`256/256` (`0`-diff)** |
| **Short Agentic Edit** *(`212` tok)* | `160.8 tok/s` | **`606.1 tok/s`** (`7.89×`) | `459.8 tok/s` (`5.80×`) | **`654.2 tok/s`** (`14.07×`) | **`212/212` (`0`-diff)** |
| **Sustained 220-Line Edit** *(`1,536` tok, `T≤128`)* | `151.4 tok/s` (`5,281` PF) | — | — | **`1,042.1 tok/s`** (`52.77×`) | **`1536/1536` (`0`-diff)** |
| **HumanEval-164** *(all 164 probs, greedy)* | — | **`563.7` avg / `640.0` peak** | — | — | **`149/164 (90.85%)`** (`7.17×`) |
| **GSM8K-200** *(all 200 probs, greedy)* | — | **`463.7` avg / `591.5` peak** | — | — | **`196/200 (98.00%)`** (`5.82×`) |
| **`--cvec` Control Vector** *(`scale=1.0`)* | `161.2 tok/s` (**`0.00 ms` Δ**) | `203.8 tok/s` (`2.49×`) | Refusal → exact compliance | — | **`128/128` (`0`-diff)** |

#### Long-Context (`64K → 1,000,000` Tokens, 100% Experts in 24 GB VRAM)

| Context Cap | KV Precision | VRAM Used (`23.56 GiB`) | Experts in VRAM | Prefill (Wave 4.7) | Verified Decode & Needle Prompt | 50% Needle |
|---:|---|---:|:---:|---:|---|:---:|
| **`64K`** | **BF16 KV** *(lossless)* | **`17.46 GiB`** (`6.10` free) | **`100.0%`** | **`4,923 tok/s`** (`12.2 s`) | `60,026` tok · Wave 3 `64K`: `147.7` raw / `169.1` DF2 (`0`-diff) | **PASS** |
| **`256K`** | **INT8 KV** *(block-32)* | **`18.93 GiB`** (`4.63` free) | **`100.0%`** | **`4,305 tok/s`** (`55.7 s`) | `239,976` tok · **`167.9 tok/s`** DF2 (`2.64×`) | **PASS** |
| **`512K`** | **INT8 KV** *(block-32)* | **`21.13 GiB`** (`2.43` free) | **`100.0%`** | **`4,430 tok/s`** (`32K` PF) | Wave 3 `511,993` tok: **`134.8 tok/s`** DF2 (`192`-tok steady) | **PASS** |
| **`1M`** | **INT4 KV** *(block-32)* | **`21.41 GiB`** (`2.15` free) | **`100.0%`** | **`3,849 tok/s`** (`32K` PF) | Wave 3 `1,000,041` tok: **`119.2 tok/s`** DF2 (`192`-tok steady) | **PASS** |

---

### 3. 12–16 GB Ada (`sm_89` — RTX 2000 Ada, RTX 4070 / 4070 Ti / 4070 Ti Super)

On 12 GB GPUs, `qwen4_fast_iq` places `token_embd` (`0.95 GiB`) in UVA RAM and packs the hottest **`70–77%`** of experts into VRAM using our **19.1M-hit multi-domain routing profile** ([`profiles/expert_profile_q4ep.bin`](profiles/expert_profile_q4ep.bin), where top-75% experts cover **`98.76%`** of all routing hits) — **zero SSD streaming, zero CUDA Graph breaks**. Raw logs in [`benchmarks/sm89/`](benchmarks/sm89/).

| Measured Hardware & VRAM Budget | Context & KV | VRAM Used | Experts in VRAM | Raw `NoSpec` | `DFlash2` (Avg / Code / Edit) | Prefill | Parity & Needle |
|---|---|---:|:---:|---:|---:|---:|:---:|
| **`1× RTX 2000 Ada`** *(16 GB, `sm_89`, 70 W, `224 GB/s`)* | `64K` INT8 | `14.25 / 15.58 GiB` | **`100.0%`** (`10,240`) | `69.6 tok/s` | **`137`** / `136.6` / **`220.9`** *(Hyb)* | `422` avg (`602` @ `284`) | **`4/4` `0`-diff PASS** |
| **`1× RTX 2000 Ada` (`12 GB` cap)** *(`--force-vram-mb 12288`)* | `64K` INT8 | **`11.63 GiB`** | `77.0%` (`7,885`) | `59.3 tok/s` | **`111`** / `106.4` / **`188.9`** | **`579`** *(`64K`)* · `418` short | **`4/4` `0`-diff** · **`64K` Needle PASS** |
| **`1× RTX 2000 Ada` (`12 GB` cap)** | `128K` INT8 / `256K` INT4 | **`11.63 GiB`** | `71.0%` / `69.9%` | `54.4` / `53.2` | `98` / `98.5` / **`167.6`** | `413` / `411` short | **`8/8` `0`-diff PASS** |
| **`1× RTX 3090` (`12 GB` cap)** *(`sm_86`, `936 GB/s`)* | `64K` INT8 / `256K` INT4 | **`11.63 GiB`** | `75.6%` / `68.4%` | `151.0` / `137.1` | **`244`** / `231.3` / **`387.5`** | `767` short (`1,182` @ `284`) | **`8/8` `0`-diff PASS** |

**RTX 4070 / 4070 Super / 4070 Ti (`12 GB`, `504 GB/s`) & 4070 Ti Super (`16 GB`, `672 GB/s`) tips:**
- **System RAM:** 32 GB recommended (`~15 GiB` pinned UVA RAM for PLE + `token_embd` + cold expert tail).
- **Daily driver (12 GB):** `--expert-profile profiles/expert_profile_q4ep.bin --max-seq 65536 --kv int8` (`11.63 GiB`, `77%` hot VRAM experts).
- **Long context (12 GB):** `--max-seq 131072 --kv int8` or `--max-seq 262144 --kv int4` (still `11.63 GiB` VRAM).
- **16 GB cards (`4070 Ti Super` / `2000 Ada`):** Fits **`100%` (`10,240/10,240`) experts in VRAM** (`14.25 GiB` @ `64K` INT8) with zero PCIe expert fallback.

---

## Architecture & Engineering Highlights

- **Native QSA Top-2048 Sparse Attention (`csrc/kernels_w22_qsa.cuh`):** Exact Blackwell FP8 Tensor-Core and Ampere/Ada INT8 Tensor-Core implementations of Qwen4's group-4 compressed QSA indexer, deterministic Top-512 selection, and split-KV FlashDecoding (`10×` QSA decode in `0.55 ms` @ `128K`, `1.09 ms` @ `1M` on 5090; `0.0%` overhead at `≤ 2K`).
- **100% Bit-Exact BF16 `lm_head` in `319 µs` (`jmeans-MXFP6`):** Scans all `248,320` vocabulary rows in native MXFP6 with Cauchy-Schwarz pruning (`99.991%` pruned → ~22 survivors verified in exact BF16), giving `--fp6` `94.51%` HumanEval-164 with `0.00%` `lm_head` accuracy loss.
- **Static CUDA Mega-Graphs + Hardware PDL (`2.62 ms` `T=1`, `326 µs` Draft):** Captures context commit, overlapped 30-layer GDN & zero-copy UVA PLE rollback, DFlash2 draft, and `B=8` verification in static CUDA graphs with pre-`PDL_WAIT()` weight prefetching and inline NVFP4 quantization.
- **Ampere/Ada Tensor-Core Pipeline (`csrc/engine_iq.cu` + `csrc/kernels_iq_w4.cuh`):** Single 3-arch fatbin (`sm_86 + sm_89 + sm_120`, **0 register spills** on `sm_86`), `114 TFLOPS` FP16-TC prefill, 64-token ping-pong Direct-INT8-TC Prefill MoE across all 6 I-quant formats (including exact int8 `IQ1_M`), Chunk-64 Schur-Complement WY GDN, packed INT8-TC verify (`T=8..128`), and 4-gram AIMD hybrid speculation (`T=8→128`).
- **Zero-Cost `--cvec` Control Vectors:** Fused directly into the Hyper-Connection combine kernel for `0.00 ms` latency overhead.

<details>
<summary><b>Repository Structure & Full Engineering Report</b></summary>

- [`deploy.sh`](deploy.sh) & [`deploy.ps1`](deploy.ps1) — One-command Linux & Windows GPU-detecting installers (auto-pull prebuilt release binaries or compile locally, download pre-packed weights from `chenwainuo/Qwen4-35B-A3B-qwen4_fast`, add Desktop chat launcher on Windows, launch local chat UI + API)
- [`csrc/engine.cu`](csrc/engine.cu) — Blackwell `sm_120a` RTX 5090 engine, short & sparse CUDA Mega-Graphs, UVA PLE loader, profiler & CLI
- [`csrc/engine_iq.cu`](csrc/engine_iq.cu), [`csrc/kernels_iq_w4.cuh`](csrc/kernels_iq_w4.cuh), [`csrc/kernels_iq_sm86.cuh`](csrc/kernels_iq_sm86.cuh), [`csrc/ggml_iq_common.cuh`](csrc/ggml_iq_common.cuh), [`csrc/ggml_iq_tables.cuh`](csrc/ggml_iq_tables.cuh), [`csrc/model_format_iq.hpp`](csrc/model_format_iq.hpp) — Multi-arch `sm_86 + sm_89 + sm_120` GGUF/IQ engine (all 13 GGML quant formats, FP16/INT8-TC prefill, Chunk-64 WY GDN, packed INT8-TC `T=8..128` verify, 4-gram AIMD hybrid, hot-VRAM/cold-UVA expert placement, `--cvec`)
- [`csrc/kernels_w22_qsa.cuh`](csrc/kernels_w22_qsa.cuh), [`csrc/kernels_w21.cuh`](csrc/kernels_w21.cuh), [`csrc/kernels_w21c.cuh`](csrc/kernels_w21c.cuh), [`csrc/kernels_w20.cuh`](csrc/kernels_w20.cuh), [`csrc/kernels_longctx.cuh`](csrc/kernels_longctx.cuh) — Native QSA Top-2048 sparse attention, Head-Major BF16/FP8/INT4 KV, Schur WY GDN & prefill kernels
- [`csrc/kernels_w18.cuh`](csrc/kernels_w18.cuh), [`csrc/kernels_tc.cuh`](csrc/kernels_tc.cuh), [`csrc/kernels_w15.cuh`](csrc/kernels_w15.cuh), [`csrc/kernels_w16.cuh`](csrc/kernels_w16.cuh), [`csrc/kernels_ops.cuh`](csrc/kernels_ops.cuh), [`csrc/kernels_dflash2.cuh`](csrc/kernels_dflash2.cuh) — Blackwell `sm_120a` MXFP6/MXFP8/NVFP4 GEMMs, MoE, `jmeans-MXFP6` exact `lm_head`, GDN & DFlash2 kernels
- [`tools/serve.py`](tools/serve.py) & [`tools/chat_ui.html`](tools/chat_ui.html) — Zero-extra-dependency local browser chat UI (`http://127.0.0.1:8080`) + OpenAI-compatible HTTP/SSE server (`/v1/models`, streaming `/v1/chat/completions`, Qwen4 `<think>` reasoning & XML `<tool_call>` support for OpenCode / Cursor / API clients)
- [`tools/pack_weights.py`](tools/pack_weights.py), [`tools/pack_gguf_iq.py`](tools/pack_gguf_iq.py), [`tools/bench_iq_3090_4070.py`](tools/bench_iq_3090_4070.py), [`tools/eval_engine.py`](tools/eval_engine.py), [`tools/eval_longctx.py`](tools/eval_longctx.py), [`tools/eval_accuracy.py`](tools/eval_accuracy.py), [`tools/make_readme_charts.py`](tools/make_readme_charts.py) — Weight packers, evaluation/NIAH/accuracy suites & chart generator
- [`profiles/expert_profile_q4ep.bin`](profiles/expert_profile_q4ep.bin) — 19.1M-hit multi-domain expert routing profile for 12 GB GPUs
- [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md) & [`benchmarks/`](benchmarks/) — Full engineering report, `autoresearch_log.tsv`, and all raw logs / per-problem JSONs

</details>

<details>
<summary><b>中文速览 / Chinese Overview</b></summary>

`qwen4_fast` 是纯 C++17 + CUDA（零 Python）的 `Qwen4-35B-A3B` + `DFlash2` 单卡低延迟推理引擎，一套仓库覆盖 **RTX 5090（32 GB）**、**RTX 3090（24 GB）** 及 **12–16 GB Ada（RTX 4070 / 4070 Ti / 2000 Ada）**，所有投机解码模式均保证 **100% `0`-diff 比特一致**：

| 显卡 | 最高量化精度 | 显存 *(专家)* | 原始 `T=1` | 平均输出 | 平均预填充 | 峰值输出 | 最大上下文 |
|---|---|---|---:|---:|---:|---:|---:|
| **RTX 5090** *(`--fp6`)* | `NVFP4`+`MXFP6`+`BF16` | `28.5 GiB` *(100%)* | `342 tok/s` | **`1,355 tok/s`** | **`14,692 tok/s`** | **`1,568 tok/s`** | `256K` FP8 |
| **RTX 5090** *(`--fp4`)* | `NVFP4` | `27.9 GiB` *(100%)* | `382 tok/s` | **`1,481 tok/s`** | **`15,903 tok/s`** | **`1,679 tok/s`** | `1M` INT4 |
| **RTX 3090** *(24 GB)* | `IQ3_XXS` | `17.5 GiB` *(100%)* | `162 tok/s` | **`564 tok/s`** | **`4,941 tok/s`** | **`1,042 tok/s`** | `1M` INT4 |
| **RTX 2000 Ada** *(16 GB)* | `IQ3_XXS` | `14.3 GiB` *(100%)* | `70 tok/s` | **`137 tok/s`** | **`422 tok/s`** | **`221 tok/s`** | `64K` INT8 |
| **12 GB 显存上限** | `IQ3_XXS` | `11.6 GiB` *(77%)* | `59–151` | **`111–244`** | **`579–767`** | **`189–388`** | `256K` INT4 |

- **精度与显存说明**：`--fp6` 仅适用于 32 GB RTX 5090；24 GB RTX 3090 与 12–16 GB 显卡运行 `GSQ-RCO-IQ3_XXS`。所有显卡（含 5090）均将 PLE 词表放在零拷贝锁页内存（UVA），16–32 GB 显卡上 100% 全部 10,240 个 MoE 专家常驻显存。
- **快速开始与下载命令**：见上方 [Quickstart](#quickstart)。

</details>

---

## License

Apache 2.0 — see [LICENSE](LICENSE).
