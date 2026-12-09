# `qwen4_fast` Benchmarks & Quality Receipts

Every number in this document was directly measured on physical hardware (single-stream, zero synthetic extrapolation) with raw logs and per-problem JSONs committed in [`benchmarks/`](../benchmarks/).

> **Interactive Dashboard:** [qwen4-fast.vercel.app/#benchmarks](https://qwen4-fast.vercel.app/#benchmarks)  
> **Single-Repo Weights (Apache-2.0):** [`chenwainuo/Qwen4-35B-A3B-qwen4_fast`](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast)

---

## 1. Methodology & Hardware Transparency

- **Reconciled Canonical Multi-GPU Run (`benchmarks/multi_gpu/`):** All 15 discrete NVIDIA GPUs in Section 2 (plus `RTX 2000 Ada` in `benchmarks/sm89/` and `Apple M2 Pro 16 GB` in `benchmarks/apple_silicon/m2pro_16gb/`) were measured using the exact published weights in `chenwainuo/Qwen4-35B-A3B-qwen4_fast`, the unified `tools/eval_accuracy.py` non-thinking greedy (`temp=0`) harness with `tokenizer-compat/`, and **100% `0`-diff** speculative verification (`nospec == dflash2 == hybrid`).
- **RTX 5090 Reconciliation Note:** Earlier Wave 21 RunPod ablation logs (`benchmarks/r4_final_*`, 575 W, pre-commit `09e4962` chat template) measured `155/164 (94.51%)` on `--fp6` and `150/164 (91.46%)` on `--fp4` against `152/164 (92.68%)` BF16 `REF` (see Section 7). All headline tables across `README.md`, this document, and the live dashboard standardize on the unified Dec 8 `benchmarks/multi_gpu/rtx5090` run (`149/164 = 90.9%` on `--fp6`, `148/164 = 90.2%` on `--fp4`, identical to `RTX PRO 4500 Blackwell`) so every card is evaluated under the exact same prompt template and weight pack.
- **Expert & PLE Memory Disclosure:**
  - **≥16 GB NVIDIA GPUs:** **100% (`10,240/10,240`)** of MoE experts stay resident in VRAM (`14.25–17.6 GiB` for `IQ3_XXS`, `27.88–28.52 GiB` for `NVFP4`/`MXFP6`).
  - **12 GB NVIDIA GPUs:** Top **77–78% hottest experts** stay in `11.63 GiB` VRAM via [`profiles/expert_profile_q4ep.bin`](../profiles/expert_profile_q4ep.bin) (19.1M-hit multi-domain routing profile; top 75% covers `98.76%` of routing hits); cold tail lives in zero-copy UVA host RAM.
  - **PLE n-gram table:** On every NVIDIA GPU, Qwen4's PLE table (`20.5 GB` FP8 on 32 GB Blackwell, `10.73 GiB` `IQ4_NL` on `IQ3_XXS`) sits in pinned host RAM over zero-copy UVA PCIe. On 16 GB Apple Silicon Macs, PLE and `embed_tokens` stream directly via NVMe `pread()` (`F_NOCACHE=1`) alongside a pre-warmed `1,536`-slot wired Metal LRU (`98.8%` RAM hit).
- **Host Caveats (`*`):**
  - On 12 GB cards, stock `llama.cpp` (`aa16847`) OOMs at `-ngl 99` and `-ngl 34`, forcing `-ngl 30` (10 CPU layers), which depends heavily on host CPU speed (`31.4 tok/s` on RTX 5070's i5-14500HX vs `10.0` on 3080 Ti, `1.15` on 3060's Xeon E5-2696 v3, and `<0.6` timeout on 4070 Ti's Xeon E5-2673 v4 — `3.5× PF*` compares `pp2048` prefill).
  - The Vast.ai RTX 4080 host had a bandwidth-limited PCIe slot (`~190 MB/s` DMA) that slowed `llama.cpp` (`112.1 tg256` / `549 pp2048`), while `qwen4_fast` stayed at `615` avg / `6,974` PF with 100% experts in VRAM.

---

## 2. 5-Card Apples-to-Apples vs `Strata v0.2.29` & Blackwell `Basalt v0.7.2` (`v0.3.1`)

<p align="center">
  <img src="../assets/qwen4_fast_a2a_strata.png" alt="5-Card Apples-to-Apples vs Official Strata v0.2.29 (v0.3.1)" width="100%" />
</p>

All 5 consumer GPU tiers (`8 GB`, `12 GB`, `24 GB Ampere`, `24 GB Ada`, `32 GB Blackwell`) were benchmarked on the exact same physical machine, GPU, quantization tier (`GSQ-RCO-IQ3_XXS` on 8/12 GB; `UD-IQ4_XS` on 24/32 GB), context window (`32K` on 8 GB, `64K` on 12–32 GB), and INT8 KV cache against official **`Strata v0.2.29`** (engine `0.1.77`).

- **`qwen4_fast_iq` config:** `--mode hybrid` (`DFlash2` `df_vocab=98304`, default `df_conf=0.0` + `SamLookup` Suffix Automaton burst verify up to `T=128` on 24–32 GB and `T=8` on 8–12 GB).
- **`Strata v0.2.29` config:** official `--draft dflash2 --draft-fallback none --spec 6 --draft-conf 0.35` (`106,299`-token draft head, pure neural DFlash2 capped at window 6, all default per-arch speed switches ON).

### 2.1 Official `standard-v1` Protocol (`reasoning_effort=xhigh`, `temp=1.0`, manifest `e75eff8b9fee`)

Both engines tokenized `standard-v1` identically (`48 / 4,064 / 16,358` perf tokens; `53 / 61 / 56 / 42` sanity instruction tokens). Across all 5 cards, sanity tied **`53/60` vs `53/60`** (`14` total failures across both engines: `10` `sanity-I2` strict JSON, `3` `sanity-R4` retrieval strict JSON, and `1` `sanity-R3` markdown bold wrapping `"got '**DELTA-906**'"` on RTX 4070 Strata; `0` `sanity-I1` failures and `20/20` tool calls passed on both).

| GPU (Power, Host CPU) | Quant & Ctx | Short Decode (`q4f` vs `Strata`) | Short TTFT | 4K Decode (`q4f` vs `Strata`) | 4K Prefill | 16K Decode (`q4f` vs `Strata`) | 16K Prefill | 16K Total Wall | Sanity | Raw Receipts |
|---|---|---|---|---|---|---|---|---|---|---|
| **RTX 3070 8 GB** (300 W, EPYC 7302P 16c) | `IQ3_XXS`, `32K` | **154.4** vs 128.2 (+20.5%) | **0.162s** vs 0.410s | **140.2** vs 136.1 (+3.0%) | 2,896 vs **2,924** | **142.3** vs 132.0 (+7.8%) | 2,875 vs **3,210** | 9.27s vs **8.96s** | 11/12 vs 11/12 | [`a2a_8gb_rtx3070`](../benchmarks/a2a_8gb_rtx3070_iq3xxs/) |
| **RTX 4070 12 GB** (200 W, EPYC 7F52 16c) | `IQ3_XXS`, `64K` | **231.7** vs 217.9 (+6.3%) | **0.070s** vs 0.209s | **209.7** vs 209.5 (+0.1%) | **4,207** vs 4,009 | **205.0** vs 192.4 (+6.5%) | 4,152 vs **4,433** | 6.45s vs **6.33s** | **10/12** vs 9/12 | [`a2a_12gb_rtx4070`](../benchmarks/a2a_12gb_rtx4070_iq3xxs/) |
| **RTX 3090 24 GB** (335 W, EPYC 7532 32c) | `UD-IQ4_XS`, `64K` | **380.6** vs 299.7 (+27.0%) | **0.029s** vs 0.172s | **308.8** vs 246.7 (+25.2%) | **5,913** vs 4,173 | **313.9** vs 234.0 (+34.2%) | **5,675** vs 4,931 | **4.54s** vs 5.46s | 10/12 vs **11/12** | [`a2a_rtx3090`](../benchmarks/a2a_rtx3090_ud_iq4xs/) |
| **RTX 4090 24 GB** (300 W, EPYC 9654 96c) | `UD-IQ4_XS`, `64K` | **446.8** vs 399.2 (+11.9%) | **0.019s** vs 0.100s | **362.9** vs 337.5 (+7.5%) | **11,992** vs 7,828 | **368.9** vs 342.3 (+7.8%) | **11,273** vs 9,209 | **2.84s** vs 3.28s | 11/12 vs 11/12 | [`a2a_rtx4090`](../benchmarks/a2a_rtx4090_ud_iq4xs/) |
| **RTX 5090 32 GB** (450 W, EPYC 7C13 64c) | `UD-IQ4_XS`, `64K` | 495.7 vs **496.1** (-0.1%) | **0.016s** vs 0.183s | **469.7** vs 443.6 (+5.9%) | **15,243** vs 8,893 | **443.2** vs 424.6 (+4.4%) | **14,808** vs 11,539 | **2.26s** vs 2.64s | 11/12 vs 11/12 | [`a2a_rtx5090`](../benchmarks/a2a_rtx5090_ud_iq4xs/) |

### 2.2 Cold 16-Prompt Apples-to-Apples Suite (Micro / Macro `tok/s`)

| GPU | Mode | Overall micro (macro) (`q4f` vs `Strata`) | Prose | Code | JSON | Edit | Long 8K–18K | Long Prefill | VRAM (`q4f` vs `Strata`) |
|---|---|---|---|---|---|---|---|---|---|
| **RTX 3070 8 GB** | Greedy (`t=0`) | **176.4** vs 160.6 (181.0 vs 162.0; +9.9%) | **142.3** vs 139.7 | **191.1** vs 164.5 | **190.8** vs 174.3 | **242.9** vs 193.2 | **169.7** vs 158.4 (+7.2%) | 2,702 vs **3,131** | 7,791 vs **7,169** MiB |
| **RTX 3070 8 GB** | Sample (`1.0/0.95/20`) | **167.8** vs 149.6 (172.7 vs 152.3; +12.2%) | **135.5** vs 121.1 | **181.1** vs 156.8 | **177.1** vs 165.6 | **241.8** vs 185.8 | **159.7** vs 153.4 (+4.1%) | 2,714 vs **3,155** | 7,791 vs **7,169** MiB |
| **RTX 4070 12 GB** | Greedy (`t=0`) | **271.1** vs 248.8 (281.1 vs 257.2; +9.0%) | **208.9** vs 194.1 | **293.2** vs 268.4 | **306.5** vs 274.5 | **374.1** vs 341.1 | **271.6** vs 248.6 (+9.2%) | 4,058 vs **4,213** | 11,746 vs **11,282** MiB |
| **RTX 4070 12 GB** | Sample (`1.0/0.95/20`) | **260.1** vs 235.8 (270.6 vs 246.2; +10.3%) | **198.4** vs 177.2 | **264.6** vs 234.1 | **297.3** vs 270.1 | **386.1** vs 335.8 | **268.9** vs 261.1 (+3.0%) | 4,046 vs **4,198** | 11,746 vs **11,282** MiB |
| **RTX 3090 24 GB** | Greedy (`t=0`) | **428.0** vs 313.5 (468.0 vs 321.9; +36.5%) | **310.1** vs 256.4 | **464.5** vs 316.1 | **482.7** vs 356.9 | **853.8** vs 424.7 | **404.2** vs 313.2 (+29.1%) | **5,558** vs 4,834 | 21,637 vs **21,059** MiB |
| **RTX 3090 24 GB** | Sample (`1.0/0.95/20`) | **416.9** vs 296.5 (467.9 vs 304.5; +40.6%) | **299.6** vs 242.5 | **440.5** vs 297.5 | **462.6** vs 350.7 | **973.8** vs 399.9 | **391.7** vs 293.9 (+33.3%) | **5,575** vs 4,832 | 21,637 vs **21,059** MiB |
| **RTX 4090 24 GB** | Greedy (`t=0`) | **524.7** vs 453.9 (579.9 vs 470.2; +15.6%) | **379.6** vs 344.5 | **537.2** vs 467.0 | **612.3** vs 549.9 | **1,101.6** vs 625.4 | **509.6** vs 472.5 (+7.9%) | **11,112** vs 8,912 | 21,544 vs **21,152** MiB |
| **RTX 4090 24 GB** | Sample (`1.0/0.95/20`) | **497.1** vs 419.6 (560.9 vs 438.1; +18.5%) | **370.5** vs 316.1 | **486.4** vs 420.4 | **592.2** vs 522.3 | **1,128.0** vs 595.2 | **470.2** vs 442.1 (+6.4%) | **11,065** vs 8,879 | 21,544 vs **21,152** MiB |
| **RTX 5090 32 GB** | Greedy (`t=0`) | **589.7** vs 570.2 (658.8 vs 592.6; +3.4%) | 425.4 vs **445.5** | **575.6** vs 566.2 | 661.7 vs **707.4** | **1,295.6** vs 764.5 | **604.0** vs 596.9 (+1.2%) | **14,562** vs 11,344 | 22,486 vs **21,664** MiB |
| **RTX 5090 32 GB** | Sample (`1.0/0.95/20`) | **565.4** vs 525.4 (616.3 vs 551.8; +7.6%) | **411.5** vs 400.8 | **598.2** vs 526.5 | 658.6 vs **661.7** | **1,084.1** vs 750.2 | 542.1 vs **543.9** (-0.3%) | **14,520** vs 11,419 | 22,486 vs **21,664** MiB |

### 2.3 Head-to-Head Accuracy & Long-Form Feature Build vs `Strata v0.2.29` (`temp=0.0`)

| Benchmark | Hardware & Quant | `qwen4_fast_iq` | `Strata v0.2.29` | Accuracy Δ & Wall-Clock |
|---|---|---|---|---|
| **HumanEval-164** (`enable_thinking=False`) | RTX 4070 12 GB, `IQ3_XXS` | 150/164 (91.46%) @ **464.8 tok/s** (**80.2s**) | 150/164 (91.46%) @ 368.5 tok/s (124.1s) | Exact **0.00%** tie; +26.1% decode, **1.55×** faster (`-35.4%` wall time) |
| **HumanEval-164** (`enable_thinking=False`, post-fix `0-DIFF`) | RTX 5090 450 W, `UD-IQ4_XS` | 150/164 (91.46%) @ **1,368.9 tok/s** (**26.0s**) | **151/164 (92.07%)** @ 855.3 tok/s (57.1s) | -0.61% (1 problem); +60.0% decode, **2.20×** faster (`-54.5%` wall time) |
| **GSM8K-200** (`enable_thinking=False`, post-fix `0-DIFF`) | RTX 5090 450 W, `UD-IQ4_XS` | 192/200 (96.00%) @ **711.0 tok/s** (**66.5s**) | **193/200 (96.50%)** @ 680.6 tok/s (91.9s) | -0.50% (1 problem); +4.5% decode, **1.38×** faster (`-27.6%` wall time) |
| **LiveCodeBench v6** (175 unseen 2025, `reasoning=low`, 8K cap)\* | RTX 5090 400 W\*, `UD-IQ4_XS` | 85/175 (48.57%) — Easy 43/43, Med **27/52**, Hard 15/80; 525.4 tok/s (1,336.0s) | **86/175 (49.14%)** — Easy 43/43, Med 25/52, Hard **18/80**; **547.9 tok/s** (**1,231.0s**) | -0.57% (1 problem); -4.1% tok/s, `+8.5%` wall time (1.09× slower); `qwen4_fast` hit 8K cap 67× (`empty_code: 64`) vs Strata 12× (`0`) |
| **BFCL v3** (1,240 tool calls, `reasoning=low`, 4K cap)\* | RTX 5090 400 W\*, `UD-IQ4_XS` | 1,060/1,240 (85.48%) @ **529.2 tok/s** (**423.0s**) | **1,064/1,240 (85.81%)** @ 487.8 tok/s (529.9s) | -0.33% (4 cases); +8.5% tok/s, **1.25×** faster (`-20.2%` wall time) |
| **10,240-tok 5-File Feature Build** (`enable_thinking=False`)\* | RTX 5090 400 W\*, `UD-IQ4_XS` | **17.15s** (13,026 ptok; 22,488 MiB = 22.0 GiB) | 17.19s (13,055 ptok; **21,708 MiB** = **21.2 GiB**) | Dead heat (`-0.2%` wall time); disclose 13,026 vs 13,055 ptok template diff |

*\*Provenance note: LiveCodeBench v6, BFCL v3, and the 10,240-tok feature build ran on the earlier RTX 5090 400 W host (pre-GDN/router fix; `2026-12-09T04:49Z`–`06:01Z`), whereas all RTX 4090 & RTX 5090 speed tables (2.1/2.2) and HumanEval-164 / GSM8K-200 above were re-run on the post-fix `4/4 128/128 (0-DIFF PASS)` binary.*

### 2.4 Honest Blackwell-Only Comparison: `Basalt v0.7.2` (`NVFP4`) vs `qwen4_fast` (`sm_120a` `--fp4` & `--fp6`)

<p align="center">
  <img src="../assets/chart_engine_comparison.png" alt="Basalt v0.7.2 NVFP4 vs qwen4_fast --fp4 and --fp6 on RTX 5090 575 W" width="100%" />
</p>

Measured on the exact same **RTX 5090 32 GB (575 W, AMD Ryzen 9 7945HX, PCIe Gen5 x16, `nvcc` CUDA 13.0 / `V13.0.88`)**. Raw receipts: [`benchmarks/a2a_rtx5090_nvfp4_vs_basalt/`](../benchmarks/a2a_rtx5090_nvfp4_vs_basalt/).
- **`Basalt v0.7.2`:** `resident-experts kv=int8 ple-io=ram ctx=65536 spec=8` (`10.7 GiB` PLE, `19.1 GiB` CUDA weights).
- **`qwen4_fast`:** `sm_120a` `--mode hybrid --kv fp8 --max-seq 65536` (`19.07 GiB` / `20.48 GB` FP8 PLE, `21.46 + 0.98 = 22.44 GiB` / `23.04 + 1.05 GB` trunk + DFlash2 GPU weight files).

| Metric | `Basalt v0.7.2` (`NVFP4`) | `qwen4_fast --fp4` (`NVFP4`) | `qwen4_fast --fp6` (`MXFP6` + exact BF16 `lm_head`) |
|---|---|---|---|
| **16P Cold Greedy (micro / macro)** | **727.5** / **789.1** tok/s | 669.3 / 733.2 tok/s | 634.3 / 681.2 tok/s |
| **16P Cold Sample (micro / macro)** | **708.9** / **760.5** tok/s | 626.7 / 687.0 tok/s | 599.0 / 643.6 tok/s |
| **16P Greedy Prose / Code / JSON** | **493.3** / **789.0** / **935.0** | 464.7 / 715.3 / 855.3 | 456.5 / 656.1 / 836.3 |
| **16P Greedy Edit / Sample Edit** | 1,092.6 / **1,093.5** | **1,186.1** (+8.6%) / 1,080.5 | 971.5 / 947.4 |
| **16P Greedy Long 8K–18K Decode / Prefill** | **802.1** / **34,750** | 680.4 / 15,263 | 657.8 / 14,360 |
| **`standard-v1` Short Decode / TTFT / Total** | **574.4** / 0.119s / 1.01s | 562.7 / **0.022s** (5.4×) / **0.93s** | 559.9 / **0.022s** / 0.94s |
| **`standard-v1` 4K Decode / Prefill / Total** | **588.5** / **32,784** / **0.99s** | 396.5 / 16,046 / 1.54s | 414.3 / 15,014 / 1.50s |
| **`standard-v1` 16K Decode / Prefill / Total** | **526.0** / **37,088** / **1.42s** | 403.0 / 15,004 / 2.36s | 439.2 / 14,136 / 2.32s |
| **`standard-v1` Sanity** | 9/12 | 9/12 | **10/12** |
| **10,240-tok 5-File Feature Build** | **12.14s** (13,055 ptok; **21,546 MiB** = **21.0 GiB**) | 15.45s (13,026 ptok; 26,550 MiB = 25.9 GiB) | 16.59s (13,026 ptok; 27,200 MiB = 26.6 GiB) |
| **Idle Server VRAM** | **21,256 MiB (20.8 GiB)** | 26,550 MiB (25.9 GiB) | 27,200 MiB (26.6 GiB) |

### 2.5 Mandatory A2A Methodology, Parity & Spill Disclosures

1. **Weight & PLE SHA-256 Provenance:**
   - **RTX 3070 8 GB & RTX 4070 12 GB (`GSQ-RCO-IQ3_XXS`):** Byte-identical Shard 1 SHA-256 (`6c9edd5ee7913f23...`) verified in both `qwen4_shard1_sha256.txt` and `strata_shard1_sha256.txt`. PLE Shard 2: Strata loaded `UD-Q6_K_XL-00002-of-00002.gguf` (`20.3 GiB`) vs `qwen4_fast` `ngram-IQ4_NL.gguf` (`10.73 GiB`, tying `150/164` on 4070 HumanEval-164).
   - **RTX 4090 24 GB & RTX 5090 32 GB (`UD-IQ4_XS`):** Byte-identical Shard 1 SHA-256 (`513d029c8c267ee0...`) verified in both `qwen4_shard1_sha256.txt` and `strata_shard1_sha256.txt`, packed directly from Strata's file (`pack_ud_iq4xs.log`). PLE Shard 2: both engines used `10.7 GiB` PLE tables (Strata `UD-Q4_K_XL-00002-of-00002.gguf` `10.7 GiB`; `qwen4_fast` `ngram-IQ4_NL.gguf` `10.73 GiB`).
   - **RTX 3090 24 GB (`UD-IQ4_XS`):** Both engines ran `UD-IQ4_XS` (`16.25 GiB` expert arena, `10,240/10,240` resident; `strata_cli_standard_v1_results.json` logs `trunk40-UD-IQ4_XS.gguf` SHA-256 `2d1d1cd54a20...`, EPYC 7532 32c / 335 W; separate `qwen4_shard1_sha256.txt` & `hw_info.txt` were not saved on that earlier run).
2. **Engine Configuration & Host Asymmetries:**
   - **Drafting:** `qwen4_fast_iq` ran `--mode hybrid` (`DFlash2` `df_vocab=98304`, default `df_conf=0.0` + `SamLookup` burst verify up to `T=128` on 24–32 GB / `T=8` on 8–12 GB) vs Strata `--draft dflash2 --draft-fallback none --spec 6 --draft-conf 0.35` (`106,299` draft vocab; on 12 GB Strata logs note its MTP drafter can be 3% faster on code at window 6).
   - **KV/Expert Residency & `ADAPT_FETCH`:** On ≤16 GB cards (`3070`, `4070`), Strata enabled `ADAPT_FETCH` by default (Strata logs: *"it does not give bit-for-bit the same text"*). Strata set `--kv-resident 16384` on RTX 4070 and `--kv-resident 32768` on RTX 4090 (vs `qwen4_fast`'s full `65,536` VRAM-resident INT8 KV). On RTX 3070 8 GB, `qwen4_fast` cached `3,829/10,240` (`37.4%`) experts in VRAM vs Strata's `2,825/10,240` (`27.6%`), running on a `125 GiB` RAM EPYC host (`22.96 GiB` model host-RAM buffers; `32–64 GB` host RAM recommended, not directly tested on a 32 GB consumer machine).
   - **`RLIMIT_MEMLOCK=0`:** On container-based Vast.ai hosts (`RLIMIT_MEMLOCK=0`), Strata logged that `mlock` could not lock its RAM-resident PLE table (noting up to 6% faster decode with `LimitMEMLOCK=infinity`); `qwen4_fast` registers its PLE table via `cudaHostRegister` UVA mapped RAM.
   - **Template & Reasoning Effort:** `standard-v1` tokenized identically across all engines; on `feature_20s` (`enable_thinking=False`), `qwen4_fast` tokenized to `13,026` vs Strata/Basalt `13,055` (`-29` tokens). On LiveCodeBench v6 (`reasoning=low`, 8K cap), `qwen4_fast` truncated `67/175` (`empty_code: 64`) vs Strata `12/175` (`0`) because `tools/serve.py` relies on Qwen4's Jinja template without a server-side thinking-token cap or loop guard.
3. **Gate A (`0-Diff`) & `cuobjdump`/`ptxas` Spill Audit:**
   - **Gate A:** `3/3 128/128 (0-DIFF PASS)` on RTX 3070 (`sm_86`), RTX 4070 (`sm_89`), and RTX 3090 (`sm_86`); **`4/4 128/128 (0-DIFF PASS)`** post-fix on RTX 4090 (`sm_89`, SamLookup edit `1,422.3 tok/s`, `avg_accept=16.250` tok/step = `6.61×` over `215.2 tok/s` `nospec`) and RTX 5090 (`sm_120`, SamLookup edit `1,717.0 tok/s`, `avg_accept=16.250` tok/step = `7.36×` over `233.2 tok/s` `nospec`). For `csrc/engine.cu` (`sm_120a`, unchanged), canonical `0-DIFF` receipts are in [`benchmarks/multi_gpu/rtx5090/`](../benchmarks/multi_gpu/rtx5090/) (`10/10` `--fp4`, `10/10` + `164/164` `--fp6`; `a2a_rtx5090_nvfp4_vs_basalt/` did not re-run a separate CLI Gate A test).
   - **Spill Audit:** `qwen4_fast_iq` has **`STACK: 0`, `LOCAL: 0`, `0` bytes spill stores/loads** across 100% of kernels on `sm_86` and `sm_89` ([`cuobjdump_sm89_postfix.log`](../benchmarks/a2a_rtx4090_ud_iq4xs/cuobjdump_sm89_postfix.log), [`cuobjdump_sm86_sm89_sm120_postfix.log`](../benchmarks/a2a_rtx5090_ud_iq4xs/cuobjdump_sm86_sm89_sm120_postfix.log)); on `sm_120`, **`LOCAL: 0`** with `STACK: 8–16` across `20` instantiations (`17` with `4–32 B` `ptxas` spills, [`cuobjdump_sm120_postfix.log`](../benchmarks/a2a_rtx5090_ud_iq4xs/cuobjdump_sm120_postfix.log)); on `sm_120a` (`engine.cu`), **`LOCAL: 0`** with `STACK: 8–512` across `23` instantiations (`5` with `ptxas` spills in QSA sparse attention, [`cuobjdump_sm120a_engine.log`](../benchmarks/a2a_rtx5090_ud_iq4xs/cuobjdump_sm120a_engine.log)).

---

## 3. Complete 17-Device Speed & Head-to-Head `llama.cpp` Matrix

<p align="center">
  <img src="../assets/qwen4_fast_gpu_bars.png" alt="Qwen4-35B-A3B Home GPU &amp; Apple Silicon Decode Speed Matrix" width="100%" />
</p>

### Home Consumer GPUs (12 Cards · `tok/s`)

| GPU | VRAM | Quant | Raw `T=1` | Avg Out *(HE-164)* | Peak | Prefill | `llama.cpp` `-ngl` / `tg256` / `pp2048` | Speedup | HE-164 `pass@1` | Parity | Raw Logs |
|---|---|---|---:|---:|---:|---:|---|---:|---:|:---:|---|
| **RTX 5090** (`--fp4`) | 32 GB | `NVFP4` | 388.1 | **1,480.4** | 1,713.8 | 18,321 | `99` / `228.9` / `9,313` | **6.5×** | 148/164 (90.2%) | `10/10` `0-Diff` | [`rtx5090`](../benchmarks/multi_gpu/rtx5090) |
| **RTX 5090** (`--fp6`) | 32 GB | `NVFP4+MXFP6` | 346.1 | **1,370.9** | 1,632.8 | 16,901 | `99` / `228.9` / `9,313` | **6.0×** | 149/164 (90.9%) | `164/164` `0-Diff` | [`rtx5090`](../benchmarks/multi_gpu/rtx5090) |
| **RTX 4090** | 24 GB | `IQ3_XXS` | 177.9 | **779.9** | 1,230.2 | 12,069 | `99` / `151.3` / `4,695` | **5.2×** | 148/164 (90.2%) | `164/164` `0-Diff` | [`rtx4090`](../benchmarks/multi_gpu/rtx4090) |
| **RTX 5080** | 16 GB | `IQ3_XXS` | 155.9 | **652.6** | 826.2 | 7,403 | `99` / `161.1` / `5,702` | **4.0×** | 149/164 (90.9%) | `164/164` `0-Diff` | [`rtx5080`](../benchmarks/multi_gpu/rtx5080) |
| **RTX 5070 Ti** | 16 GB | `IQ3_XXS` | 152.3 | **616.8** | 769.5 | 6,725 | `99` / `149.9` / `5,412` | **4.1×** | 151/164 (92.1%) | `164/164` `0-Diff` | [`rtx5070ti`](../benchmarks/multi_gpu/rtx5070ti) |
| **RTX 4080\*** | 16 GB | `IQ3_XXS` | 151.4 | **614.8** | 779.8 | 6,974 | `99` / `112.1` / `549` | **5.5×\*** | 147/164 (89.6%) | `164/164` `0-Diff` | [`rtx4080`](../benchmarks/multi_gpu/rtx4080) |
| **RTX 4070 Ti SUPER** | 16 GB | `IQ3_XXS` | 147.3 | **587.4** | 741.5 | 6,119 | `99` / `135.2` / `5,407` | **4.3×** | 147/164 (89.6%) | `164/164` `0-Diff` | [`rtx4070sti`](../benchmarks/multi_gpu/rtx4070sti) |
| **RTX 3090** | 24 GB | `IQ3_XXS` | 162.0 | **563.7** | 1,042.0 | 5,444 | `99` / `131.5` / `3,668` | **4.3×** | 149/164 (90.9%) | `164/164` `0-Diff` | [`rtx3090`](../benchmarks/multi_gpu/rtx3090) |
| **RTX 3090** *(4-bit)* | 24 GB | `UD-IQ4_XS` | 152.6 | **559.5** | 666.6 | 2,872 | `99` / `131.5` / `3,668` *(IQ3)* | **4.3×** | **156/164 (95.1%)** | `164/164` `0-Diff` | [`rtx3090_ud_iq4xs`](../benchmarks/multi_gpu/rtx3090_ud_iq4xs) |
| **RTX 5060 Ti** | 16 GB | `IQ3_XXS` | 106.4 | **401.5** | 490.2 | 3,543 | `99` / `95.5` / `2,854` | **4.2×** | 146/164 (89.0%) | `164/164` `0-Diff` | [`rtx5060ti`](../benchmarks/multi_gpu/rtx5060ti) |
| **RTX 3080 Ti** | 12 GB | `IQ3_XXS` | 113.7 | **306.9** | 364.1 | 1,421 | `30` / `10.0` / `925` | **30.7×** | 150/164 (91.5%) | `164/164` `0-Diff` | [`rtx3080ti`](../benchmarks/multi_gpu/rtx3080ti) |
| **RTX 4070 Ti\*** | 12 GB | `IQ3_XXS` | 64.1 | **284.7** | 352.2 | 1,072 | `30` / `<0.6` / `304` | **3.5× PF\*** | 149/164 (90.9%) | `164/164` `0-Diff` | [`rtx4070ti`](../benchmarks/multi_gpu/rtx4070ti) |
| **RTX 5070** | 12 GB | `IQ3_XXS` | 65.4 | **220.8** | 274.2 | 1,219 | `30` / `31.4` / `1,157` | **7.0×** | 152/164 (92.7%) | `164/164` `0-Diff` | [`rtx5070`](../benchmarks/multi_gpu/rtx5070) |
| **RTX 3060\*** | 12 GB | `IQ3_XXS` | 55.3 | **177.9** | 203.1 | 811 | `30` / `1.15` / `341` | **155×\*** | 150/164 (91.5%) | `164/164` `0-Diff` | [`rtx3060`](../benchmarks/multi_gpu/rtx3060) |

### Workstation & Datacenter GPUs (4 Cards · `tok/s`)

| GPU | VRAM | Quant | Raw `T=1` | Avg Out | Peak | Prefill | `llama.cpp` `-ngl` / `tg256` / `pp2048` | Speedup | HE-164 `pass@1` | Parity | Raw Logs |
|---|---|---|---:|---:|---:|---:|---|---:|---:|:---:|---|
| **RTX PRO 4500 Blackwell** (`--fp4`) | 32 GB | `NVFP4` | 246.6 | **905.5** | 1,050.7 | 9,022 | `99` / `156.4` / `4,751` | **5.8×** | 148/164 (90.2%) | `10/10` `0-Diff` | [`pro4500`](../benchmarks/multi_gpu/pro4500) |
| **RTX PRO 4500 Blackwell** (`--fp6`) | 32 GB | `NVFP4+MXFP6` | 217.4 | **838.1** | 1,000.5 | 8,239 | `99` / `156.4` / `4,751` | **5.4×** | 149/164 (90.9%) | `164/164` `0-Diff` | [`pro4500`](../benchmarks/multi_gpu/pro4500) |
| **NVIDIA L40S** | 48 GB | `IQ3_XXS` | 150.4 | **654.9** | 1,085.2 | 11,646 | `99` / `144.0` / `4,034` | **4.5×** | 149/164 (90.9%) | `164/164` `0-Diff` | [`l40s`](../benchmarks/multi_gpu/l40s) |
| **RTX A6000** | 48 GB | `IQ3_XXS` | 134.5 | **528.0** | 629.3 | 5,360 | `99` / `120.1` / `3,196` | **4.4×** | 150/164 (91.5%) | `164/164` `0-Diff` | [`a6000`](../benchmarks/multi_gpu/a6000) |
| **RTX 2000 Ada** (70 W) | 16 GB | `IQ3_XXS` | 69.6 | **137.0** | 220.9 | 579 | — | — | — | `4/4` `0-Diff` | [`sm89`](../benchmarks/sm89) |

### Apple Silicon (Native Metal 3.1 · `qwen4_fast_metal`)

| Chip | Unified RAM | Quant | Raw `NoSpec` | HE-164 Avg | Peak | Prefill (`pp8192`) | `llama.cpp` Best Metal / Overall | Speedup | HE-164 `pass@1` | Parity | Raw Logs |
|---|---|---|---:|---:|---:|---:|---|---:|---:|:---:|---|
| **Apple M2 Pro** *(Wave 12 / 13)* | 16 GB (`9.76–10.29 GiB` wired) | `IQ3_XXS` | **19.4** *(W13)* · `17.6` *(W12)* | **56.6** *(W12)* | **69.8** | **214.4** *(W13)* · `209.9` *(W12)* | `8.38` (`-fitt 1024`) / `13.03` (`-ngl 0`) | **4.3×** *(6.8× Metal)* | 150/164 (91.5%) | `34/34` + `10/10` `0-Diff` | [`m2pro_16gb`](../benchmarks/apple_silicon/m2pro_16gb/REPORT.md) |

---

## 4. Exact Dual-Track KL Divergence vs Uncompressed BF16 (`Qwen/Qwen4-35B-A3B`)

<p align="center">
  <img src="../assets/chart_vram_accuracy.png" alt="Head-to-Head Accuracy vs Strata v0.2.29 and Standalone qwen4_fast Dual-Track KLD vs BF16" width="100%" />
</p>

Standalone `qwen4_fast` fidelity measurement (`UD-Q4_K_M`, `--fp6`, `GSQ-RCO-IQ3_XXS`): teacher-forced full-vocabulary (`248,320` tokens) FP32 KL divergence `KL(P_bf16 || P_quant)`, perplexity, and Top-1 / Top-5 argmax agreement against uncompressed `Qwen/Qwen4-35B-A3B` (BF16). `UD-IQ4_XS`, `--fp4`, and Strata engine KLD were not directly measured in this file. Computed via [`tools/eval_kld.py`](../tools/eval_kld.py); raw JSON in [`benchmarks/quality/kld_vs_bf16.json`](../benchmarks/quality/kld_vs_bf16.json).

### Track A — Assistant Chat (`1,873` assistant-only masked positions · `ref PPL = 1.9962`)

Covers algorithmic Python coding + `<|thought|>`, multi-turn XML tool calling, CUDA C++ systems engineering, and graduate physics reasoning, masking out user/system prompt tokens.

| Quantization | Mean KLD | Median KLD | p99 KLD | PPL | Δ PPL | Top-1 Match | Top-5 Match |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Unsloth UD-Q4_K_M`** | **0.0214** | 0.00020 | 0.2972 | 1.9747 | `-0.0214` | **97.54%** | **99.95%** |
| **`NVFP4+MXFP6` (`--fp6`)** | **0.0319** | 0.00034 | 0.4117 | 1.9651 | `-0.0311` | **96.32%** | **99.89%** |
| **`GSQ-RCO-IQ3_XXS`** | **0.0543** | 0.00050 | 1.0166 | 1.9698 | `-0.0264` | **94.77%** | **99.84%** |

### Track B — WikiText-2 Raw (`4,088` positions = `8 × 512` test chunks · `ref PPL = 9.0927`)

| Quantization | Mean KLD | Median KLD | p99 KLD | PPL | Δ PPL | Top-1 Match | Top-5 Match |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Unsloth UD-Q4_K_M`** | **0.0612** | 0.02029 | 0.7013 | 9.1113 | `+0.0186` | **88.75%** | **99.58%** |
| **`NVFP4+MXFP6` (`--fp6`)** | **0.0957** | 0.03443 | 1.1234 | 9.1217 | `+0.0290` | **86.30%** | **99.17%** |
| **`GSQ-RCO-IQ3_XXS`** | **0.1835** | 0.06510 | 2.1279 | 9.3750 | `+0.2823` | **82.78%** | **98.02%** |

### Combined Masked Corpus (`5,961` positions · `ref PPL = 5.6466`)

| Quantization | Mean KLD | Median KLD | p99 KLD | PPL | Δ PPL | Top-1 Match | Top-5 Match |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Unsloth UD-Q4_K_M`** | **0.0487** | 0.01108 | 0.6315 | 5.6354 | `-0.0112` | **91.51%** | **99.70%** |
| **`NVFP4+MXFP6` (`--fp6`)** | **0.0756** | 0.01926 | 0.9709 | 5.6311 | `-0.0155` | **89.45%** | **99.40%** |
| **`GSQ-RCO-IQ3_XXS`** | **0.1429** | 0.03653 | 1.8834 | 5.7422 | `+0.0956` | **86.55%** | **98.59%** |

---

## 5. Non-Saturated Quality Benchmarks (`GPQA Diamond · LiveCodeBench v6 · BFCL v3`)

Evaluated end-to-end against `tools/serve.py` (`/v1/chat/completions`) using [`tools/eval_quality_suite.py`](../tools/eval_quality_suite.py) on `1× RTX 5090` (`NVFP4+MXFP6 --fp6`, greedy `temp=0`, strict `8,192`-token cap, `reasoning_effort=high` on GPQA/LCB and `low` on BFCL). Raw per-item receipts: [`benchmarks/quality/rtx5090_fp6_quality.json`](../benchmarks/quality/rtx5090_fp6_quality.json).

> **Qwen4 Official Sampled Protocol (`32K` budget, `GEN_S` speculative sampling):** Enabled by v0.3.0 exact speculative sampling (`csrc/sampling.cuh`, `temp=1.0, top_p=0.95, top_k=20`, `max_tokens=32768`, `avg@1`), flagship RTX 5090 `--fp6` jumped from `75.3%` (strict `8K` greedy cap) to **`84.34%` (`167/198`)** overall and **`91.57%` (`163/178`)** on non-truncated answers across `1,420,931` completion tokens at **`411.1 tok/s` weighted avg (`533.4 tok/s` median · `739.7 tok/s` p90 · `907.8 tok/s` peak)** (`benchmarks/quality/rtx5090_fp6_gpqa198_32k.json`). Qwen's published BF16 reference (`86.9%`) uses a `64K` `avg@4` budget (20/198 questions still hit our `32K` cap).

| Benchmark | Category / Slice | Passed / Total | Score | Avg Throughput | Total Completion Tokens | Wall Time |
|---|---|---:|---:|---:|---:|---:|
| **GPQA Diamond** | **Official 32K Sampled (`1.0/0.95/20`, `avg@1`)** | **`167 / 198`** | **84.34%** | `411.1 tok/s` *(533 med · 908 peak)* | `1,420,931` | `3,464.2 s` |
| ↳ Non-truncated | `finish="stop"` (`32K` sampled) | `163 / 178` | **91.57%** | — | — | — |
| **GPQA Diamond** | Legacy 8K greedy cap (`--fp6`) | `149 / 198` | 75.25% | `584.0 tok/s` | `617,053` | `1,064.2 s` |
| **GPQA Diamond** | *`Unsloth UD-Q4_K_M` (same 8K greedy cap)* | `158 / 198` | **79.8%** | `345 tok/s` | — | — |
| **LiveCodeBench v6** | Overall (`175` unseen 2025) | `84 / 175` | **48.0%** | `598.3 tok/s` | `764,773` | `1,322.8 s` |
| ↳ Easy / Medium / Hard | `43/43` · `31/52` · `10/80` | — | **100.0%** / **59.6%** / `12.5%` | — | — | — |
| **BFCL v3 Tool Calling** | Overall (`1,240` prompts) | `1,059 / 1,240` | **85.4%** | `569.3 tok/s` | `187,063` | `401.4 s` |
| ↳ Simple / Multiple | `367/400` · `181/200` | — | **91.75%** / **90.5%** | — | — | — |
| ↳ Parallel / Parallel-Multiple / Irrelevance | `171/200` · `163/200` · `177/240` | — | **85.5%** / **81.5%** / `73.75%` | — | — | — |

---

## 6. Long-Context Scaling (`2K → 1,000,000` Tokens · 50%-Depth Needle)

<p align="center">
  <img src="../assets/chart_longctx_scaling.png" alt="Single-Card Long-Context Scaling from 2K to 1,000,000 Tokens on RTX 5090 and RTX 3090" width="100%" />
</p>

30 of Qwen4-35B-A3B's 40 layers are fixed-state **Gated DeltaNet** (kept in FP32 at every length); only 10 layers maintain KV caches (`2` KV heads each) paired with native **QSA Top-2048 Sparse Attention**.

### RTX 5090 (`32 GiB`, Blackwell `sm_120a` · `--fp4`, Round 5 Wave 22b)

| Filled Context | KV Precision & VRAM | Prefill | Raw Decode | DFlash2 Decode | Parity (`0`-Diff) | 50% Needle |
|---:|---|---:|---:|---:|:---:|:---:|
| `2,048` (`2K`) | BF16 KV (`26.5 GiB`) | `18,702 tok/s` | `375.1 tok/s` | **761.0 tok/s** (`3.73×`) | `128/128` | PASS |
| `8,192` (`8K`) | BF16 KV (`26.5 GiB`) | `16,097 tok/s` | `362.2 tok/s` | **693.4 tok/s** (`3.53×`) | `128/128` | PASS |
| `36,000` (`36K`) | FP8 KV + QSA-Top2048 (`27.9 GiB`) | `15,242 tok/s` | `313.1 tok/s` | **844.2 tok/s** (`4.69×`) | `512/512` | PASS |
| `127,251` (`128K`) | FP8 KV + QSA-Top2048 (`27.9 GiB`) | `14,259 tok/s` | `307.7 tok/s` | **814.5 tok/s** (`4.53×`) | `512/512` | PASS |
| `260,000` (`256K`) | FP8 KV + QSA-Top2048 (`27.9 GiB`) | `13,577 tok/s` | `302.0 tok/s` | **594.9 tok/s** (`3.53×`) | `128/128` | PASS |
| `524,288` (`512K`) | FP8 KV + QSA-Top2048 (`30.5 GiB`) | `11,939 tok/s` | `283.3 tok/s` | **561.4 tok/s** (`3.62×`) | `128/128` | PASS |
| `1,000,000` (`1M`) | INT4 KV + QSA-Top2048 (`31.0 GiB`) | `9,027 tok/s` | `199.9 tok/s` | **430.8 tok/s** (`3.05×`) | `128/128` | PASS |

### RTX 3090 (`24 GiB`, `sm_86`, 100% Experts in VRAM · `qwen4_fast_iq` Wave 4.7)

| Context Cap | KV Precision | VRAM Used | Prefill | Verified Decode | 50% Needle |
|---:|---|---:|---:|---|:---:|
| `64K` | BF16 KV (lossless) | `17.46 / 23.56 GiB` | `4,923 tok/s` | `147.7` raw / `169.1` DF2 (`0`-diff) | PASS |
| `256K` | INT8 KV (block-32) | `18.93 / 23.56 GiB` | `4,305 tok/s` | `167.9 tok/s` DF2 (`2.64×` @ 240K) | PASS |
| `512K` | INT8 KV (block-32) | `21.13 / 23.56 GiB` | `4,430 tok/s` | `134.8 tok/s` DF2 (`512K` steady) | PASS |
| `1M` | INT4 KV (block-32) | `21.41 / 23.56 GiB` | `3,849 tok/s` | `119.2 tok/s` DF2 (`1,000,041` tok) | PASS |

- **RTX 3090 Short-Context Highlights (`GSQ-RCO-IQ3_XXS`, Wave 4.7):** `5,337 / 5,197 tok/s` cold `pp2048`/`pp8192`; `290.7` Prose (Think ON), `337.5` Code (Think ON), `410.5` JSON, `654.2` Short Edit (Hybrid), **`1,042.1 tok/s`** sustained 220-line Edit (`1,536/1,536` `0`-diff, `T≤128`), GSM8K-200 **`196/200 (98.0%)`** @ `463.7 tok/s`, and `--cvec` control vector at **`0.00 ms`** overhead.
- **12 GB VRAM Cap Verification (`sm_89` RTX 2000 Ada & `sm_86` RTX 3090 `--force-vram-mb 12288`):** `11.63 GiB` VRAM, `77.0%` hot experts at `64K` INT8 (`64K` Needle PASS, `12/12` `0`-diff), `71.0%` at `128K` INT8, `69.9%` at `256K` INT4.

---

## 7. Apple Silicon M2 Pro 16 GB Deep Dive (Wave 0 → Wave 13)

Full report & raw logs: [`benchmarks/apple_silicon/m2pro_16gb/REPORT.md`](../benchmarks/apple_silicon/m2pro_16gb/REPORT.md) and [`autoresearch_log.tsv`](../benchmarks/apple_silicon/m2pro_16gb/autoresearch_log.tsv).

| Wave | Key Engineering Change | `T=8` GPU | `DFlash2` Draft | Raw `T=1` | `edit` (`avg_acc`) | `pp2048`/`pp8192` | Parity |
|---|---|---:|---:|---:|---:|---:|:---:|
| **Wave 0** (`5262af3`) | Phase 1 baseline (`BT=1`/`4` `mmv`, NVMe `pread` PLE, `384`-slot LRU) | `212.71 ms` | `48.78 ms` | `8.4` | `18.4` | `28.5` | `4/4` `0-Diff` |
| **Wave 9** | Unified `BT=8` `sgMMA` + barrier race fix | `67.80 ms` | `9.10 ms` | `12.5` | `42.3` | `116.8` | `4/4` `0-Diff` |
| **Wave 11** (`b291001`) | Register-direct `thread_elements()` `sgMMA` (zero `sW`/`sOut`, `5.1 KB` `tgMem`, `maxT=1024`) + WAR race fixes + `MTLBinaryArchive` | **`62.18 ms`** | `8.21 ms` | `14.8` | `44.3` *(64K)* | `119.3` | `8/8` `0-Diff` |
| **Wave 12** (`5d61a2d`) | Pre-warmed `1,536`-slot dynamic cold-expert LRU (`96.8%–98.8%` RAM hit, `-38.5%` SSD traffic); **HE-164 `56.6 tok/s` avg (`91.5%`) / `69.8` peak** | **`62.18 ms`** | `8.21 ms` | `17.6` | **`53.1`** (`9.59`) | `206.7` / `209.9` | `34/34` `0-Diff` |
| **Wave 13** (`353a99d`) | Restricted draft vocab (`--df-vocab 98304` + special tail `248032..248095`), O(1) `SamLookup` Suffix Automaton `T=64` burst edit, `2×2` `sgmma_pf32`, safe `9.76 GiB` desktop ceiling | `62.46 ms` | **`5.65 ms`** *(`5.42 ms` GPU)* | **`19.4`** | `48.9`* (**`14.07`**) | **`214.4`** | **`10/10` `0-Diff`** |

*\*Wave 13 4-prompt board speeds (`prose 18.3`, `code 25.4`, `json 28.1`, `edit 48.9 tok/s`) were recorded under active daytime desktop load (`Chrome`/`Zoom`/`Discord`/VM open, `phys_footprint = 9.74–9.99 GiB`), while Wave 12 (`20.2 / 37.1 / 31.9 / 53.1 tok/s`, HE-164 `56.6 tok/s`) ran on a quiet overnight desktop (`10.29 GiB`).*

---

## 8. Historical RTX 5090 Gate B `REF` Ablation (Wave 21, 575 W)

To prove `jmeans-MXFP6` exact BF16 `lm_head` + `MXFP8` Shared Expert preserves zero-loss accuracy against an unquantized dense reference, Round 4 (`benchmarks/r4_final_*`, pre-`09e4962` chat template) evaluated `--fp6` and `--fp4` directly against `REF` (`--dense-bf16 --jmeans-lmhead`):

| Config (Wave 21, 575 W) | HumanEval-164 `pass@1` | HE Speed (avg / peak) | GSM8K-200 Exact | GSM8K Speed (avg / peak) | Parity |
|---|---:|---:|---:|---:|:---:|
| **Unquantized `REF`** | `152/164 (92.68%)` | `1,197 / 1,399 tok/s` | `198/200 (99.00%)` | `971 / 1,279 tok/s` | `10/10` `0-Diff` |
| **`--fp6` (`NVFP4+MXFP6` + exact BF16 `lm_head`)** | `155/164 (94.51%)` | `1,355 / 1,568 tok/s` | `197/200 (98.50%)` | `1,069 / 1,435 tok/s` | `10/10` `0-Diff` |
| **`--fp4` (`NVFP4`)** | `150/164 (91.46%)` | `1,481 / 1,679 tok/s` | `196/200 (98.00%)` | `1,123 / 1,541 tok/s` | `10/10` `0-Diff` |

Full kernel-by-kernel RTX 5090 engineering progression (Waves 14b–22b) and RTX 3090 Wave 1–4.7 breakdown live in [`BENCHMARK_REPORT.md`](../BENCHMARK_REPORT.md).

---

## 9. Reproducing Benchmarks

```bash
# Quick parity + step profile on your active hardware:
bash deploy.sh --bench

# Full 5-prompt 0-diff parity (RTX 5090):
python3 tools/eval_engine.py 256 --all --fp6 \
  --bin ./qwen4_fast --tokenizer ~/.qwen4_fast/models/tokenizer-compat \
  --model ~/.qwen4_fast/models/nvfp4/qwen4_gpu.q4b \
  --dflash ~/.qwen4_fast/models/nvfp4/dflash2.q4b \
  --ple-dir ~/.qwen4_fast/models/nvfp4/ple_fp8

# Multi-arch CUDA / Apple Silicon 4-workload + 0-diff parity bench:
python3 tools/bench_iq_3090_4070.py --bin ./qwen4_fast_iq \
  --model ~/.qwen4_fast/models/iq3_xxs/qwen4_iq.q4iq \
  --ple-gguf ~/.qwen4_fast/models/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  --dflash ~/.qwen4_fast/models/iq3_xxs/dflash2_q4.q4iq \
  --tokenizer ~/.qwen4_fast/models/tokenizer-compat --mode both --max-seq 65536 --kv int8

# Non-saturated quality suite against running local server (http://127.0.0.1:8080/v1):
python3 tools/eval_quality_suite.py --base-url http://127.0.0.1:8080/v1 \
  --label "local_run" --benchmarks gpqa,lcb,bfcl --out quality_results.json

# Exact dual-track KL Divergence vs uncompressed BF16 (requires BF16 logits dump):
python3 tools/eval_kld.py compare --meta benchmarks/quality/kld_v2.meta.json \
  --ref bf16_ref.q4lg --cand quant_cand.q4lg --out kld_out.json
```
